"""Unit tests for Paged KV-Cache, Automatic Prefix Caching, Preemption, Cancellation & C++ Hot Path."""
from __future__ import annotations

import array
import ctypes
import time

from engine.block_manager import BlockManager, compute_block_hash_py
from engine.scheduler import Scheduler
from engine.sequence import SamplingParams, Sequence, SequenceStatus
from native.loader import hash_prefix_blocks_native, is_native_available, sample_top_k_top_p_native, sample_top_k_top_p_py


def test_prefix_caching_sharing_and_lru_resurrection() -> None:
    bm = BlockManager(num_blocks=10, block_size=4, enable_prefix_caching=True)
    shared = [10, 20, 30, 40, 50, 60, 70, 80]

    s1 = Sequence(seq_id=1, prompt_token_ids=shared + [1, 2], block_size=4)
    bm.allocate(s1)
    assert s1.num_cached_tokens == 0
    assert len(s1.block_table) == 3
    assert bm.num_free_blocks == 7

    # Concurrent second request shares the first 2 full prefix blocks (8 tokens)!
    s2 = Sequence(seq_id=2, prompt_token_ids=shared + [9, 9], block_size=4)
    bm.allocate(s2)
    assert s2.num_cached_tokens == 8
    assert s2.block_table[:2] == s1.block_table[:2]
    assert bm.blocks[s1.block_table[0]].ref_count == 2
    assert bm.num_free_blocks == 6  # Only 1 new tail block allocated!

    # Deallocate both -> ref_counts hit 0, all 10 blocks are free, YET prefix hashes remain cached!
    bm.deallocate(s1)
    bm.deallocate(s2)
    assert bm.num_used_blocks == 0
    assert bm.num_free_blocks == 10

    # Third request resurrects cached prefix blocks from the LRU free pool for free!
    s3 = Sequence(seq_id=3, prompt_token_ids=shared + [7, 8], block_size=4)
    bm.allocate(s3)
    assert s3.num_cached_tokens == 8
    assert bm.prefix_hits == 4
    bm.deallocate(s3)
    assert bm.num_used_blocks == 0


def test_scheduler_preemption_and_zero_block_leak_on_cancellation() -> None:
    # Tight KV pool: only 6 blocks total (24 tokens capacity)
    bm = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=False)
    sched = Scheduler(bm, max_num_seqs=4, max_num_batched_tokens=64)

    # 3 sequences each starting with 8 tokens (2 blocks each = 6 blocks total)
    seqs = [
        Sequence(seq_id=i, prompt_token_ids=[i] * 8, sampling_params=SamplingParams(max_tokens=6), block_size=4)
        for i in range(1, 4)
    ]
    for s in seqs:
        sched.add_sequence(s)

    # Step 1: admits all 3 sequences (6/6 blocks used)
    b1 = sched.schedule()
    assert len(b1.prefill_seqs) == 3
    assert bm.num_free_blocks == 0
    sched.postprocess(b1.prefill_seqs, [99, 99, 99])

    # Step 2: every sequence now has 9 tokens -> needs a 3rd block -> MUST trigger preemption!
    b2 = sched.schedule()
    assert b2.num_preemptions >= 1
    assert sched.total_preemptions >= 1
    sched.postprocess(b2.decode_seqs, [99] * len(b2.decode_seqs))

    # Cancel one sequence mid-flight, finish the rest
    assert sched.cancel_sequence(seqs[0].seq_id) is True
    assert seqs[0].status == SequenceStatus.CANCELLED

    steps = 0
    while sched.has_pending() and steps < 50:
        b = sched.schedule()
        active = b.prefill_seqs or b.decode_seqs
        sched.postprocess(active, [42] * len(active))
        steps += 1

    assert not sched.has_pending()
    assert bm.num_used_blocks == 0  # ZERO KV block leak!
    assert bm.num_free_blocks == 6


def test_timeout_reclaims_blocks() -> None:
    bm = BlockManager(num_blocks=8, block_size=4)
    sched = Scheduler(bm, max_num_seqs=4)
    s = Sequence(seq_id=1, prompt_token_ids=[1, 2, 3, 4], sampling_params=SamplingParams(timeout_s=0.02), block_size=4)
    sched.add_sequence(s)
    b = sched.schedule()
    assert len(b.prefill_seqs) == 1
    assert bm.num_used_blocks == 1
    time.sleep(0.04)
    b2 = sched.schedule()
    assert b2.num_expired == 1
    assert s.status == SequenceStatus.TIMED_OUT
    assert bm.num_used_blocks == 0


def test_native_cpp_matches_python_bit_for_bit() -> None:
    assert is_native_available(), "Compile native/fast_ops.cpp first!"
    tokens = [(i * 37 + 13) % 150_000 for i in range(16 * 12)]
    native_hashes = hash_prefix_blocks_native(tokens, block_size=16)

    py_hashes = []
    parent = 0
    for b in range(12):
        h = compute_block_hash_py(tokens[b * 16 : (b + 1) * 16], parent)
        py_hashes.append(h)
        parent = h
    assert native_hashes == py_hashes

    # Sampler test (greedy + stochastic validity)
    logits = [float(i % 7) * 0.1 for i in range(2000)]
    logits[1337] = 12.5
    buf = array.array("f", logits)
    ptr, _ = buf.buffer_info()
    assert sample_top_k_top_p_native(ptr, len(logits), temperature=0.0, top_k=50, top_p=0.95, seed=1) == 1337
    sampled = sample_top_k_top_p_native(ptr, len(logits), temperature=0.8, top_k=5, top_p=0.9, seed=123)
    assert 0 <= sampled < len(logits)
    assert sample_top_k_top_p_py(logits, temperature=0.0) == 1337
