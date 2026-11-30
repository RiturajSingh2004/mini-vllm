# Months 3–4 Plan: Production Engine Teardown & Mini Inference Engine ($0 Local)

> **Goal:** Dissect how **vLLM V1** and **SGLang** solve scheduling, KV-cache memory fragmentation, and prefix reuse—then build, profile, and benchmark your own clean **Mini Inference Engine (`mini-vllm`)** directly on your **RTX 3050 (4GB VRAM)**, explicitly attacking every hotspot uncovered in Month 2.  
> **Cloud Spend:** **$0** (RunPod A/B/C/D comparison vs. full vLLM on 4090/L4 deferred to [month4-engine-bench-runpod-plan.md](../plans/month4-engine-bench-runpod-plan.md))

---

## Architecture Highlights (Fixing Every Month 2 Bottleneck)
1. **Paged KV-Cache Block Manager (`engine/block_manager.py`):** Fixed 16-token physical KV blocks, reference counting, LRU free-pool resurrection, and chained content-addressed **Automatic Prefix Caching (APC)**.
2. **Continuous Batching Scheduler (`engine/scheduler.py`):** Iteration-level scheduling (Orca / vLLM V1), token-budget enforcement, memory-pressure **preemption** (recompute), per-request timeouts, and instant KV-block reclamation on client cancellation.
3. **Optimized GPU Model Runner (`engine/model_runner.py`):**
   - **Fused `qkv_proj` + Fused `gate_up_proj`** (cuts linear GEMM launches per layer from `7 → 4`).
   - **GQA-Native SDPA (`enable_gqa=True`)** (eliminates Month 2's `aten::repeat_interleave` 17% tax!).
   - **Pre-allocated GPU Paged KV Pool** (zero dynamic `torch.cat` allocations).
   - **CUDA Graphs** for decode batch sizes (`1, 2, 4, 8, 16`).
4. **Native C++ Hot Path (`native/fast_ops.cpp`):** Profiling-verified rewrite of rolling prefix block hashing and top-k/top-p sampling in `-O3` C++ loaded via `ctypes`.
5. **Async SSE Streaming Server (`engine/server.py`):** FastAPI continuous-batching loop with live `/v1/stats`, disconnect cancellation, and timeouts.

---

## Deliverables
- [ ] [TEARDOWN.md](./TEARDOWN.md) — Deep architectural teardown: **vLLM V1 vs. SGLang vs. `mini-vllm`**.
- [ ] Full working inference engine + unit tests (`tests/test_engine.py`).
- [ ] Honest local RTX 3050 benchmarks (`bench/bench_engine.py`) + [WRITEUP.md](./WRITEUP.md) including **"What I Got Wrong the First Time"**.
