"""Iteration-level Continuous Batching Scheduler with Preemption, Timeouts & Cancellation."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from engine.block_manager import BlockManager
from engine.sequence import Sequence, SequenceStatus


@dataclass(slots=True)
class ScheduledBatch:
    prefill_seqs: list[Sequence]
    decode_seqs: list[Sequence]
    num_preemptions: int = 0
    num_expired: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.prefill_seqs and not self.decode_seqs


class Scheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 2048,
    ) -> None:
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens

        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

        # Telemetry
        self.total_admitted = 0
        self.total_finished = 0
        self.total_preemptions = 0
        self.total_cancelled = 0
        self.total_timed_out = 0

    def add_sequence(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def cancel_sequence(self, seq_id: int) -> bool:
        """Immediately cancel a waiting or running request and free its KV blocks."""
        for q in (self.waiting, self.running):
            for seq in list(q):
                if seq.seq_id == seq_id:
                    q.remove(seq)
                    if seq.block_table:
                        self.block_manager.deallocate(seq)
                    seq.status = SequenceStatus.CANCELLED
                    seq.finished_at = time.perf_counter()
                    self.total_cancelled += 1
                    return True
        return False

    def has_pending(self) -> bool:
        return bool(self.waiting or self.running)

    def _sweep_timeouts(self, now: float) -> int:
        expired = 0
        for q in (self.waiting, self.running):
            for seq in list(q):
                if (now - seq.created_at) > seq.sampling_params.timeout_s:
                    q.remove(seq)
                    if seq.block_table:
                        self.block_manager.deallocate(seq)
                    seq.status = SequenceStatus.TIMED_OUT
                    seq.finished_at = now
                    self.total_timed_out += 1
                    expired += 1
        return expired

    def schedule(self) -> ScheduledBatch:
        now = time.perf_counter()
        num_expired = self._sweep_timeouts(now)

        # 1. Try admitting waiting sequences for Prefill (prioritizing fast TTFT while within budget)
        prefill_seqs: list[Sequence] = []
        batched_tokens = 0
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            if not self.block_manager.can_allocate(seq):
                break
            # Compute token budget for this prompt
            needed_tokens = seq.num_prompt_tokens
            if prefill_seqs and (batched_tokens + needed_tokens > self.max_num_batched_tokens):
                break
            self.waiting.popleft()
            self.block_manager.allocate(seq)
            seq.status = SequenceStatus.RUNNING
            uncached = seq.num_prompt_tokens - seq.num_cached_tokens
            batched_tokens += max(1, uncached)
            self.running.append(seq)
            prefill_seqs.append(seq)
            self.total_admitted += 1

        if prefill_seqs:
            return ScheduledBatch(prefill_seqs=prefill_seqs, decode_seqs=[], num_expired=num_expired)

        # 2. Schedule active Decode batch (with recompute preemption if KV pool saturates)
        decode_seqs: list[Sequence] = []
        preemptions = 0
        requeue_running: list[Sequence] = []

        while self.running:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    # Preempt the newest running sequence to free KV blocks for older work
                    victim = self.running.pop()
                    self._preempt(victim)
                    preemptions += 1
                else:
                    # Even alone, sequence cannot grow — preempt itself (avoid infinite loop)
                    self._preempt(seq)
                    preemptions += 1
                    seq = None
                    break
            if seq is not None:
                self.block_manager.may_append(seq)
                decode_seqs.append(seq)
                requeue_running.append(seq)

        self.running.extend(requeue_running)
        return ScheduledBatch(
            prefill_seqs=[],
            decode_seqs=decode_seqs,
            num_preemptions=preemptions,
            num_expired=num_expired,
        )

    def _preempt(self, seq: Sequence) -> None:
        self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft(seq)
        self.total_preemptions += 1

    def postprocess(self, seqs: list[Sequence], next_token_ids: list[int]) -> list[Sequence]:
        """Append generated tokens, finalize completed sequences, and release their KV blocks."""
        now = time.perf_counter()
        finished: list[Sequence] = []
        for seq, tok_id in zip(seqs, next_token_ids):
            seq.num_computed_tokens = seq.num_tokens
            seq.append_token(tok_id, now=now)
            if seq.is_finished:
                if seq in self.running:
                    self.running.remove(seq)
                self.block_manager.deallocate(seq)
                self.total_finished += 1
                finished.append(seq)
        return finished

    def stats(self) -> dict[str, object]:
        return {
            "waiting_seqs": len(self.waiting),
            "running_seqs": len(self.running),
            "total_admitted": self.total_admitted,
            "total_finished": self.total_finished,
            "total_preemptions": self.total_preemptions,
            "total_cancelled": self.total_cancelled,
            "total_timed_out": self.total_timed_out,
            "kv_cache": self.block_manager.stats(),
        }
