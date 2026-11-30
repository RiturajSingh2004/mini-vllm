# Months 3–4 Report: `mini-vllm` — Design, RTX 3050 Benchmarks & What I Got Wrong First

> **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4.0 GB VRAM`, SM `8.6`, `60W TDP`, `torch==2.6.0+cu124`) + AMD Ryzen 5 5600H (`g++ 13.1.0 -O3`)  
> **Model Architecture:** Exact `Qwen2.5-0.5B-Instruct` (`24` layers, `hidden=896`, `GQA 14:2`, `head_dim=64`, `vocab=151,936`, `FP16`)  
> **Cloud Spend:** **$0** (RunPod A/B/C/D comparison vs. production vLLM V1 deferred to [month4-engine-bench-runpod-plan.md](../plans/month4-engine-bench-runpod-plan.md))

---

## 1. Benchmark Results on Real Silicon (RTX 3050 4GB)

### Bench 1: Attacking Month 2's Profiler Hotspots (Fused QKV/MLP + `enable_gqa=True` + CUDA Graphs)
In Month 2, naive eager decode ran at **`32.37–35.14 ms/tok`** (`30.9 tok/s` @ `bs=1`, `~17%` MBU). Fusing projections (`7 → 4` GEMMs/layer), switching to GQA-native SDPA (`enable_gqa=True`), and capturing **CUDA Graphs** for decode buckets `{1, 2, 4, 8, 16}` delivered:

| Batch Size | Fused+GQA Eager (ms) | CUDA Graph (ms) | Graph Speedup | Aggregate Out tok/s |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `32.94 ms` | **`9.37 ms`** | **`3.52×`** | **`106.8 tok/s`** *(vs. 30.9 in Month 2!)* |
| **4** | `30.59 ms` | **`16.08 ms`** | **`1.90×`** | **`248.8 tok/s`** |
| **8** | `27.70 ms` | **`25.15 ms`** | `1.10×` | **`318.1 tok/s`** |
| **16** | `42.43 ms` | **`40.32 ms`** | `1.05×` | **`396.8 tok/s`** |

### Bench 2: Sequential (`bs=1`) vs. Continuous Batching (`bs ≤ 16`) — 48 Mixed-Length Requests
Workload: 48 concurrent requests with prompt lengths `48–192` tokens and output lengths `16–48` tokens.

| Mode | Wall Time | Out tok/s | TTFT p50 / p95 (ms) | ITL p50 / p95 / p99 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Sequential (`max_num_seqs=1`) | `17.41 s` | `97.0` | `8,641.8 / 16,425.0` | `9.32 / 9.74 / 10.15` |
| **Continuous Batching (`max_num_seqs=16`)** | **`6.36 s`** (**2.74× faster**) | **`265.5`** (**2.74×**) | **`2,613.3 / 5,162.7`** (**3.3× lower**) | `40.62 / 110.29 / 127.51` |

### Bench 3: Automatic Prefix Caching (APC) — 24 Requests Sharing a 384-Token System Prompt
Workload: 384-token shared system prompt (`24` full 16-token blocks) + 32 unique user tokens.

| Mode | Wall Time | TTFT p50 / p95 (ms) | Prefix Block Hit Rate |
| :--- | :---: | :---: | :---: |
| **APC OFF** | `3.04 s` | `1,589.6 / 2,590.8` | `0.00%` |
| **APC ON** | **`2.08 s`** (**1.46× faster**) | **`962.2 / 1,627.3`** (**1.65× faster TTFT**) | **`95.83%`** (23/24 shared blocks hit!) |

### Bench 4: Native C++ (`-O3`) vs. Pure Python Hot Path (`native/fast_ops.cpp`)
Qwen2.5's vocabulary is **151,936 tokens**. Pure-Python `O(V log V)` sorting for Top-K/Top-P sampling took **`97.72 ms`** per token — **10× slower than the entire 24-layer GPU forward pass (`9.37 ms`)!** Rewriting it in `-O3` C++ using `std::nth_element` (`O(V)` partial selection) crushed it:

| CPU Hot Path | Pure Python | Native C++ (`-O3`) | Speedup |
| :--- | :---: | :---: | :---: |
| 2,048-token Rolling Prefix Hash (128 blocks) | `470.9 µs` | **`251.1 µs`** *(incl. ctypes marshalling)* | **`1.9×`** |
| **151,936-Vocab Top-K(50) + Top-P(0.95) Sampling** | `97.72 ms` | **`1.55 ms`** | **`62.9×`** |

### Bench 5: Tight-VRAM Preemption & Mid-Stream Cancellation Stress Test
Constrained KV pool to **64 blocks** (`1,024` tokens total) across **40 requests** with **~33% mid-stream cancellations**:
- **Finished:** `26` | **Cancelled:** `14` | **Recompute Preemptions Triggered & Recovered:** `6`
- **Final `used_blocks`:** **`0 / 64`** (**ZERO KV-block leaks!**)

---

## 2. What I Got Wrong the First Time (Honest Engineering Postmortem)

1. **Why CUDA Graph Speedup Shrunk From `3.52×` (`bs=1`) to `1.05×` (`bs=16`) — The KV-Gather Copy Tax:**
   - To make PyTorch's standard SDPA work with a static CUDA Graph, `run_decode()` gathers each sequence's scattered physical KV blocks into a contiguous scratchpad (`_dec_k_buf`) inside a Python loop *before* replaying the graph.
   - At `bs=1`, CUDA Graphs eliminated ~24ms of Python launch overhead (`32.94ms → 9.37ms`). By `bs=16`, copying 16 sequences' KV caches across 24 layers every single decode step grew to ~30ms and erased the graph advantage!
   - **Why Production Engines Win Here:** vLLM and SGLang write **custom PagedAttention / FlashInfer kernels** that dereference `block_table[seq, block_idx]` *directly inside the attention kernel*—zero KV copying!

2. **Prefill-vs-Decode Interference (Generation Stalls) in Bench 2:**
   - Continuous batching boosted throughput **2.74×** and cut TTFT **3.3×**, *but* notice ITL p95 jumped from **`9.74 ms → 110.29 ms`**.
   - Why? Because our scheduler prioritizes admitting waiting prefills ahead of running decodes without chunking them—every time a batch of new prompts prefills, active decoding users freeze for ~100ms. This empirically reproduces the exact motivation behind **Sarathi-Serve's Chunked Prefill** and **DistServe's Prefill/Decode Disaggregation** (see [TEARDOWN.md](./TEARDOWN.md)).

3. **Two Real Windows Systems Traps Caught Live:**
   - **Dual-Model 4GB VRAM Pressure:** Instantiating eager and CUDA-Graph runners simultaneously nearly saturated 4GB VRAM; separating lifecycle + `torch.cuda.empty_cache()` kept peak VRAM safely under 2GB.
   - **Dynamic MinGW Runtime Dependency (`libwinpthread-1.dll`):** Compiling `fast_ops.dll` with only `-static-libgcc -static-libstdc++` failed under Python 3.12's hardened DLL loader (`ctypes.CDLL`) until we added `-static` for a truly zero-dependency standalone binary.
