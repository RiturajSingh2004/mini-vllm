# Production LLM Engine Teardown: vLLM V1 vs. SGLang vs. `mini-vllm`

> **Objective:** Before writing a single line of our own inference engine, dissect how the two dominant open-source production engines (**vLLM V1** and **SGLang**) solve memory fragmentation, scheduling bubbles, prefix reuse, and structured decoding—and explicitly trace which ideas we adopt vs. simplify in `mini-vllm`.

---

## 1. The Core Problem Both Engines Solve

In Month 2, profiling our naive eager `Qwen2.5-0.5B` decoder on an RTX 3050 revealed three systemic bottlenecks:
1. **Static KV-Cache Waste:** Pre-allocating `[batch, max_seq_len]` wastes 60–80% of VRAM on internal fragmentation because output lengths are unknown upfront.
2. **Static Batching Head-of-Line Blocking:** Short requests sit idle waiting for the longest sequence in a batch to emit `EOS`, starving GPU utilization.
3. **CPU Overhead Bubbles:** Naive Python loops spend as much time dispatching ops and scheduling on the CPU (`624.7ms`) as the GPU spends computing (`702.9ms`), capping MBU at `~17%`.

---

## 2. Subsystem Comparison: vLLM V1 vs. SGLang

| Subsystem | vLLM V1 | SGLang | `mini-vllm` (Our Engine) |
| :--- | :--- | :--- | :--- |
| **KV-Cache Layout** | Fixed-size paged blocks (`16` or `32` tokens) in a flat pre-allocated GPU pool; virtual → physical `block_table`. | Token-level or page-level paged KV pool managed by a **Radix Tree** (`RadixCache`). | Fixed-size paged blocks (`16` tokens) in a pre-allocated `[L, 2, num_blocks, block_size, H_kv, D]` GPU pool + `block_table`. |
| **Prefix Caching** | **Automatic Prefix Caching (APC):** Content-addressed chained hash `H(parent_hash, block_tokens)` → physical block ID; zero-refcount blocks stay in an **LRU eviction queue** so evicted-but-unoverwritten blocks resurrect for free. | **RadixAttention:** Stores all cached KV sequences as edges in a compressed **Radix Tree**; longest-prefix match works at arbitrary token boundaries and evicts leaves via LRU. | **vLLM-style Chained Block Hashing + LRU Resurrection** (`block_manager.py`): O(1) lookup per full 16-token block, zero-copy `ref_count` sharing across concurrent requests. |
| **Scheduler & Batching** | **Unified Chunked Prefill (Sarathi-Serve):** Treats prefill and decode identically as a single token budget (`max_num_batched_tokens`); prefills are chunked so long prompts never stall active decodes' ITL. | **Cache-Aware + Prefill/Decode Scheduling:** Prioritizes waiting requests that maximize Radix Tree prefix-cache hits (Longest Shared Prefix first) to minimize recomputation and thrashing. | **Iteration-Level Continuous Batching** with `max_num_seqs` + `max_num_batched_tokens`, prefix-hit detection on admission, and recompute preemption under KV pressure. |
| **CPU–GPU Overlap** | **Zero-Overhead Async Scheduling:** Scheduler runs in a separate core process (`EngineCore`) preparing step $t+1$ metadata *while the GPU is still executing step $t$* (zero CPU bubble between decode steps!). | **Zero-Overhead Batch Scheduler:** Prepares next-step input buffers asynchronously on a background CPU thread overlapped with current CUDA kernel execution. | **CUDA Graphs** for decode (`bs ∈ {1,2,4,8,16}`) + **C++ `-O3` hot path** for prefix hashing & top-k/top-p sampling to eliminate Python scheduling/sampling overhead. |
| **Preemption Under OOM** | Defaults to **recompute** preemption (evict newest sequence's KV blocks, re-enqueue into `waiting`); optional CPU-RAM swap. | Retracts requests back to waiting queue (recompute) when KV pool saturates. | **Recompute preemption** of the newest running request when `free_blocks == 0`, immediately returning its blocks so older requests finish without deadlock. |
| **Constrained Decoding** | Plugs in **XGrammar / Guidance** bitmasks over logits during sampling. | **Compressed Finite State Machine (Jump-Forward Decoding):** Skips deterministic JSON syntax tokens in 1 step instead of 1 decode step per punctuation character! | Out of scope for Month 3 core; explicitly accounted for in Month 6 Eval Harness design. |
| **Multi-Node Scaling** | Disaggregated Prefill/Decode (`DistServe` / `Mooncake` / `NIXL` KV transfer) + `llm-d` KV-aware router. | `sgl-router` cache-aware tree router + Mooncake / NIXL PD disaggregation. | Handled at the distributed gateway layer in **Month 5 (Go Prefix-Aware AI Gateway)**. |

---

## 3. Deep Dive: Why vLLM V1 Replaced vLLM V0's Scheduler

1. **Eliminating the Prefill-vs-Decode Split:** V0 maintained separate scheduling logic for prefill batches vs. decode batches, which caused **generation stalls** whenever a long prompt arrived (ITL spiked from `20ms` to `500ms+`). V1 adopts *Sarathi-Serve*'s insight: every request simply has `num_computed_tokens` and `num_tokens_to_schedule`, unified under one `max_num_batched_tokens` budget.
2. **Isolating Tokenizer & HTTP From the GPU Loop:** In V0, FastAPI JSON serialization, tokenization, and streaming ran in the same process as the scheduler, creating Python GIL contention (the exact event-loop blocking we proved in Month 1 Lab 1!). V1 moves the GPU scheduler into a dedicated `EngineCore` process communicating over ZeroMQ.
3. **Piecewise CUDA Graphs:** Traditional CUDA Graphs require static tensor shapes, which breaks dynamic variable-length attention. vLLM V1 splits the model at attention boundaries—capturing all linear/MLP/norm ops in CUDA Graphs while running paged FlashAttention/FlashInfer eagerly in between.

---

## 4. What We Deliberately Simplify in `mini-vllm` (And Why)

- **Attention Kernel:** Rather than writing a custom PagedAttention CUDA kernel in PTX/Triton, `mini-vllm` writes into a real pre-allocated GPU paged KV pool (`[L, 2, num_blocks, block_size, H_kv, D]`) and uses PyTorch 2.6's **GQA-native SDPA (`enable_gqa=True`)** on gathered/contiguous views for prefill and CUDA-Graph-captured decode buffers. This preserves 100% real paged memory accounting and prefix block reuse while keeping the codebase readable (~800 LoC).
- **Single-GPU Focus:** Tensor/Pipeline parallelism and PD disaggregation require multi-GPU NVLink/RDMA; we study their mechanics in papers (*DistServe*, *Mooncake*) and validate multi-replica KV-aware routing in Month 5.
