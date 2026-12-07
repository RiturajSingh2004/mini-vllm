# `mini-vllm` — Mini LLM Inference Engine

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6 CUDA 12.4](https://img.shields.io/badge/PyTorch-2.6%20%2B%20CUDA%2012.4-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![C++ -O3](https://img.shields.io/badge/C%2B%2B--O3-Native%20Hot%20Path-00599C?style=flat-square&logo=cplusplus&logoColor=white)](./native/fast_ops.cpp)
[![FastAPI SSE](https://img.shields.io/badge/Server-FastAPI%20SSE-009688?style=flat-square&logo=fastapi&logoColor=white)](./engine/server.py)

A clean, readable LLM inference engine (~800 LoC core) built from first principles to mirror production **vLLM V1** / **SGLang** subsystems: **Paged KV-Cache**, **Automatic Prefix Caching (APC)** with LRU block resurrection, **iteration-level Continuous Batching**, **CUDA Graph** decode capture, **recompute preemption**, and a **`C++ -O3`** native hot-path extension (`ctypes`).

Benchmarked end-to-end on real silicon (**NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM**, Qwen2.5-0.5B-Instruct architecture: 24 layers, GQA `14:2`, `vocab=151,936`, FP16).

---

## Architecture

![System Architecture](system_architecture_diagram.png)

```text
POST /v1/completions (SSE)
        │
        ▼
  FastAPI Async Server (engine/server.py) ──► per-request asyncio.Queue
        │
        ▼
  LLMEngine & Continuous Scheduler (engine/llm_engine.py, scheduler.py)
   ├── Waiting / Running Queues + Recompute Preemption (0 block leaks)
   ├── BlockManager (engine/block_manager.py): 16-token Paged KV + APC LRU Cache
   └── Native C++ (-O3) Hot Path (native/fast_ops.cpp)
        ├── hash_prefix_blocks_c()  ──► 64-bit chained block hashing
        └── sample_top_k_top_p_c()  ──► O(V) std::nth_element over 152k vocab
        │
        ▼
  ModelRunner (engine/model_runner.py)
   ├── Pre-allocated GPU KV Pool: [L, 2, num_blocks, block_size, H_kv, D]
   ├── Fused QKV/MLP + GQA SDPA (enable_gqa=True)
   └── CUDA Graph Decode Buckets {1, 2, 4, 8, 16}
```

---

## Key Features

- **Paged KV-Cache & Automatic Prefix Caching ([`engine/block_manager.py`](./engine/block_manager.py)):** Pre-allocated physical GPU block pool (`block_size=16`) with content-addressed chained block hashing `H(parent_hash, block_tokens)`, zero-copy `ref_count` sharing, and LRU eviction/resurrection of un-overwritten blocks.
- **Iteration-Level Continuous Batching & Preemption ([`engine/scheduler.py`](./engine/scheduler.py)):** Schedules prefill and decode per iteration step under `max_num_seqs` and `max_num_batched_tokens`; gracefully preempts newest running sequences via recomputation when KV blocks saturate.
- **CUDA Graph Decode Acceleration ([`engine/model_runner.py`](./engine/model_runner.py)):** Fused QKV/MLP projections, GQA-native PyTorch SDPA (`enable_gqa=True`), and captured CUDA Graphs for decode batch sizes `{1, 2, 4, 8, 16}`.
- **Native `C++ -O3` Hot Path ([`native/fast_ops.cpp`](./native/fast_ops.cpp)):** Eliminates Python's `O(V log V)` sampling bottleneck on Qwen2.5's `151,936`-token vocabulary via `O(V)` `std::nth_element` Top-K/Top-P selection and C++ rolling prefix hashing.
- **Async SSE Streaming Server ([`engine/server.py`](./engine/server.py)):** OpenAI-style `POST /v1/completions` (streaming & non-streaming), automatic client-disconnect cancellation freeing KV blocks immediately, and live `GET /v1/stats` telemetry.

---

## Verified Benchmarks (RTX 3050 4 GB VRAM)

### 1. Fused+GQA Eager vs. CUDA Graph Decode
| Batch Size | Fused+GQA Eager | CUDA Graph | Speedup | Aggregate Out tok/s |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `32.94 ms` | **`9.37 ms`** | **`3.52×`** | **`106.8 tok/s`** |
| **4** | `30.59 ms` | **`16.08 ms`** | **`1.90×`** | **`248.8 tok/s`** |
| **8** | `27.70 ms` | **`25.15 ms`** | `1.10×` | **`318.1 tok/s`** |
| **16** | `42.43 ms` | **`40.32 ms`** | `1.05×` | **`396.8 tok/s`** |

### 2. Continuous Batching (`48` mixed-length concurrent requests)
| Mode | Wall Time | Throughput | TTFT p50 / p95 |
| :--- | :---: | :---: | :---: |
| Sequential (`max_num_seqs=1`) | `17.41 s` | `97.0 tok/s` | `8,641.8 / 16,425.0 ms` |
| **Continuous Batching (`max_num_seqs=16`)** | **`6.36 s`** | **`265.5 tok/s` (`2.74×`)** | **`2,613.3 / 5,162.7 ms` (`3.3×` lower)** |

### 3. Automatic Prefix Caching (`24` requests × `384`-token shared system prompt)
| Mode | Wall Time | TTFT p50 / p95 | Prefix Block Hit Rate |
| :--- | :---: | :---: | :---: |
| APC OFF | `3.04 s` | `1,589.6 / 2,590.8 ms` | `0.00%` |
| **APC ON** | **`2.08 s`** (`1.46×`) | **`962.2 / 1,627.3 ms` (`1.65×`)** | **`95.83%`** (`23/24` blocks) |

### 4. Native `C++ -O3` Hot Path vs. Pure Python
| Operation | Pure Python | Native `C++ -O3` | Speedup |
| :--- | :---: | :---: | :---: |
| 2,048-token Rolling Prefix Hash (128 blocks) | `470.9 µs` | **`251.1 µs`** | **`1.9×`** |
| **151,936-Vocab Top-K(50) + Top-P(0.95) Sampling** | `97.72 ms` | **`1.55 ms`** | **`62.9×`** |

### 5. Preemption & Cancellation Stress Test (`64` KV blocks, `40` requests, `33%` cancelled)
- **Finished:** `26` | **Cancelled:** `14` | **Preemptions Recovered:** `6` | **Leaked Blocks:** **`0 / 64`**

---

## Quickstart

### 1. Install Dependencies (`uv`)
```bash
uv sync
```

### 2. Compile Native `C++ -O3` Extension
```bash
# Linux / macOS
g++ -O3 -shared -fPIC -o native/fast_ops.so native/fast_ops.cpp

# Windows (MSYS2 / MinGW64)
g++ -O3 -shared -static -static-libgcc -static-libstdc++ -o native/fast_ops.dll native/fast_ops.cpp
```

### 3. Run Tests & Benchmarks
```bash
# Unit tests (Paged KV, APC LRU resurrection, preemption, timeouts, C++ bit-parity)
uv run pytest -v

# Run all 5 GPU/CPU engine benchmarks
uv run python -m bench.bench_engine
```

### 4. Start the Streaming Server
```bash
uv run uvicorn engine.server:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — liveness probe
- `GET /v1/stats` — live KV utilization, prefix hit rate, and preemption counters
- `POST /v1/completions` — OpenAI-compatible SSE streaming & non-streaming completions

---

## Deep Dives & Repository Layout

- [**`TEARDOWN.md`**](./TEARDOWN.md) — Architectural teardown comparing **vLLM V1** vs. **SGLang** vs. `mini-vllm`
- [**`WRITEUP.md`**](./WRITEUP.md) — Full benchmark tables & engineering postmortem (KV-gather copy tax, prefill-decode interference)
- `engine/` — Paged `BlockManager`, `Scheduler`, `LLMEngine`, `ModelRunner`, `Sequence`, and FastAPI SSE `server`
- `native/` — `C++ -O3` prefix hashing + `O(V)` Top-K/Top-P sampler and `ctypes` loader
- `bench/` — Reproducible GPU/CPU benchmark suite
- `runpod/` — Multi-GPU / production vLLM comparison client & scripts
- `tests/` — Pytest suite covering allocator, LRU cache, preemption, and C++ parity
