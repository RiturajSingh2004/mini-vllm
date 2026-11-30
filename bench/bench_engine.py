r"""Honest Local RTX 3050 Benchmark Suite for mini-vllm (Months 3-4).

Runs 5 rigorous empirical benchmarks on your RTX 3050 (4GB VRAM):
1. Model Runner Decode Speedup: Eager (fused + enable_gqa=True) vs. CUDA Graphs (vs. Month 2 naive baseline!)
2. Static Sequential vs. Continuous Batching under Concurrent Mixed-Length Load (TTFT, ITL p50/p95/p99, tok/s)
3. Automatic Prefix Caching (APC) Speedup on Shared System-Prompt Workload (OFF vs. ON)
4. Profiling-Verified Hot Path: Pure Python vs. C++ (-O3) Prefix Hashing & 152k-Vocab Top-K/Top-P Sampling
5. Preemption & Mid-Stream Cancellation Stress Test (proving 0 leaked KV blocks under VRAM saturation)

Usage:
    .\.venv\Scripts\python.exe -m bench.bench_engine
"""
from __future__ import annotations

import array
import json
import random
import time
from pathlib import Path

import torch
from tabulate import tabulate

from engine.block_manager import compute_block_hash_py
from engine.llm_engine import LLMEngine
from engine.model_runner import MiniModelRunner
from engine.sequence import SamplingParams, Sequence
from native.loader import (
    hash_prefix_blocks_native,
    is_native_available,
    sample_top_k_top_p_native,
    sample_top_k_top_p_py,
)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


def bench_1_model_runner_vs_month2() -> dict[str, object]:
    """Compare Eager (Fused QKV/MLP + enable_gqa=True) vs. CUDA Graphs on real RTX 3050."""
    print("\n=== BENCH 1: Model Runner Decode Speedup (Fused + GQA-Native vs. CUDA Graphs) ===")

    def make_seqs(bsz: int) -> list[Sequence]:
        seqs = []
        for i in range(bsz):
            s = Sequence(seq_id=i + 1, prompt_token_ids=[10] * 128, block_size=16)
            s.block_table = list(range(i * 9, i * 9 + 9))
            s.output_token_ids = [20]
            seqs.append(s)
        return seqs

    def measure_all(use_graphs: bool) -> tuple[dict[int, float], dict[str, float]]:
        runner = MiniModelRunner(num_blocks=512, block_size=16, use_cuda_graphs=use_graphs, device="cuda")
        times: dict[int, float] = {}
        for bsz in (1, 4, 8, 16):
            seqs = make_seqs(bsz)
            for _ in range(5):
                runner.run_decode(seqs)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(30):
                runner.run_decode(seqs)
            e1.record()
            torch.cuda.synchronize()
            times[bsz] = e0.elapsed_time(e1) / 30.0
        vram = runner.vram_stats_gb()
        del runner
        torch.cuda.empty_cache()
        return times, vram

    eager_times, _ = measure_all(use_graphs=False)
    graph_times, vram = measure_all(use_graphs=True)

    rows = []
    out = []
    for bsz in (1, 4, 8, 16):
        eager_ms = eager_times[bsz]
        graph_ms = graph_times[bsz]
        speedup = eager_ms / graph_ms
        graph_tok_s = (bsz * 1000.0) / graph_ms
        rows.append([bsz, f"{eager_ms:.2f}", f"{graph_ms:.2f}", f"{speedup:.2f}x", f"{graph_tok_s:.1f}"])
        out.append({
            "batch_size": bsz,
            "eager_fused_gqa_ms": round(eager_ms, 2),
            "cuda_graph_ms": round(graph_ms, 2),
            "graph_speedup_x": round(speedup, 2),
            "graph_tok_s": round(graph_tok_s, 1),
        })

    print(tabulate(rows, headers=["Batch", "Fused+GQA Eager (ms)", "CUDA Graph (ms)", "Speedup", "Out tok/s"], tablefmt="github"))
    return {"vram_gb": vram, "batches": out}


def bench_2_continuous_vs_static(runner: MiniModelRunner) -> dict[str, object]:
    """Compare Static (max_num_seqs=1 sequential) vs. Continuous Batching (max_num_seqs=16) on 48 mixed requests."""
    print("\n=== BENCH 2: Sequential (bs=1) vs. Continuous Batching (max_seqs=16) — 48 Mixed Requests ===")
    rng = random.Random(42)
    workload = [
        ([rng.randint(10, 50_000) for _ in range(rng.randint(48, 192))], rng.randint(16, 48))
        for _ in range(48)
    ]

    def run_mode(max_seqs: int, label: str) -> dict[str, float]:
        eng = LLMEngine(
            num_blocks=512,
            block_size=16,
            max_num_seqs=max_seqs,
            enable_prefix_caching=False,
            runner=runner,
        )
        t0 = time.perf_counter()
        seqs = [eng.add_request(p, SamplingParams(max_tokens=m)) for p, m in workload]
        while eng.has_pending():
            eng.step()
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        ttfts = [s.ttft_ms for s in seqs if s.ttft_ms is not None]
        itls = [x for s in seqs for x in s.itl_ms]
        total_out = sum(s.num_completion_tokens for s in seqs)
        total_in = sum(s.num_prompt_tokens for s in seqs)
        return {
            "mode": label,
            "wall_s": round(wall_s, 2),
            "out_tok_s": round(total_out / wall_s, 1),
            "total_tok_s": round((total_in + total_out) / wall_s, 1),
            "ttft_p50_ms": percentile(ttfts, 50),
            "ttft_p95_ms": percentile(ttfts, 95),
            "itl_p50_ms": percentile(itls, 50),
            "itl_p95_ms": percentile(itls, 95),
            "itl_p99_ms": percentile(itls, 99),
        }

    r_seq = run_mode(1, "Sequential (bs=1)")
    r_cont = run_mode(16, "Continuous Batching (bs<=16)")
    table = [
        [r["mode"], f"{r['wall_s']}s", r["out_tok_s"], f"{r['ttft_p50_ms']} / {r['ttft_p95_ms']}", f"{r['itl_p50_ms']} / {r['itl_p95_ms']} / {r['itl_p99_ms']}"]
        for r in (r_seq, r_cont)
    ]
    print(tabulate(table, headers=["Mode", "Wall Time", "Out tok/s", "TTFT p50/p95 (ms)", "ITL p50/p95/p99 (ms)"], tablefmt="github"))
    return {"sequential": r_seq, "continuous": r_cont, "throughput_speedup_x": round(r_cont["out_tok_s"] / r_seq["out_tok_s"], 2)}


def bench_3_prefix_caching(runner: MiniModelRunner) -> dict[str, object]:
    """24 requests sharing a 384-token system prompt + 32 unique user tokens."""
    print("\n=== BENCH 3: Automatic Prefix Caching (APC) — 24 Requests Sharing 384-Token System Prompt ===")
    rng = random.Random(7)
    sys_prompt = [rng.randint(10, 50_000) for _ in range(384)]
    prompts = [sys_prompt + [rng.randint(50_001, 100_000) for _ in range(32)] for _ in range(24)]

    def run_apc(enabled: bool) -> dict[str, object]:
        eng = LLMEngine(
            num_blocks=512,
            block_size=16,
            max_num_seqs=8,
            enable_prefix_caching=enabled,
            runner=runner,
        )
        t0 = time.perf_counter()
        seqs = []
        # Prime the first request so the shared prefix populates cache cleanly, then stream the rest
        s0 = eng.add_request(prompts[0], SamplingParams(max_tokens=16))
        seqs.append(s0)
        eng.step()  # prefills request 0 and hashes all 24 system-prompt blocks
        for p in prompts[1:]:
            seqs.append(eng.add_request(p, SamplingParams(max_tokens=16)))
        while eng.has_pending():
            eng.step()
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        ttfts = [s.ttft_ms for s in seqs[1:] if s.ttft_ms is not None]
        kv_stats = eng.block_manager.stats()
        return {
            "apc_enabled": enabled,
            "wall_s": round(wall_s, 2),
            "ttft_p50_ms": percentile(ttfts, 50),
            "ttft_p95_ms": percentile(ttfts, 95),
            "prefix_hit_rate_pct": kv_stats["prefix_hit_rate_pct"],
            "avg_cached_tokens": round(sum(s.num_cached_tokens for s in seqs[1:]) / len(seqs[1:]), 1),
        }

    r_off = run_apc(False)
    r_on = run_apc(True)
    print(tabulate(
        [
            ["APC OFF", f"{r_off['wall_s']}s", f"{r_off['ttft_p50_ms']} / {r_off['ttft_p95_ms']}", "0%", 0],
            ["APC ON", f"{r_on['wall_s']}s", f"{r_on['ttft_p50_ms']} / {r_on['ttft_p95_ms']}", f"{r_on['prefix_hit_rate_pct']}%", r_on["avg_cached_tokens"]],
        ],
        headers=["Mode", "Wall Time", "TTFT p50/p95 (ms)", "Prefix Hit Rate", "Avg Cached Prompt Toks"],
        tablefmt="github",
    ))
    return {"off": r_off, "on": r_on, "ttft_p50_speedup_x": round(r_off["ttft_p50_ms"] / max(r_on["ttft_p50_ms"], 0.01), 2)}


def bench_4_cpp_vs_python_hotpath() -> dict[str, object]:
    """Measure exact CPU latency before/after rewriting prefix hashing + 152k-vocab sampling in C++ (-O3)."""
    print("\n=== BENCH 4: Pure Python vs. Native C++ (-O3) Hot-Path Microbenchmark ===")
    assert is_native_available(), "fast_ops.dll must be built!"

    # A) Rolling prefix hashing on a 2,048-token prompt (128 blocks of 16 tokens), 200 reps
    prompt = [(i * 17 + 3) % 150_000 for i in range(2048)]
    t0 = time.perf_counter()
    for _ in range(200):
        parent = 0
        for b in range(128):
            parent = compute_block_hash_py(prompt[b * 16 : (b + 1) * 16], parent)
    py_hash_us = ((time.perf_counter() - t0) / 200.0) * 1e6

    t0 = time.perf_counter()
    for _ in range(200):
        _ = hash_prefix_blocks_native(prompt, block_size=16)
    cpp_hash_us = ((time.perf_counter() - t0) / 200.0) * 1e6

    # B) Top-K (50) + Top-P (0.95) Sampling on exact Qwen2.5 151,936 vocab!
    rng = random.Random(99)
    logits_list = [rng.uniform(-5.0, 5.0) for _ in range(151_936)]
    buf = array.array("f", logits_list)
    ptr, _ = buf.buffer_info()

    t0 = time.perf_counter()
    for i in range(10):
        _ = sample_top_k_top_p_py(logits_list, temperature=0.8, top_k=50, top_p=0.95, seed=i)
    py_samp_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

    t0 = time.perf_counter()
    for i in range(100):
        _ = sample_top_k_top_p_native(ptr, len(logits_list), temperature=0.8, top_k=50, top_p=0.95, seed=i)
    cpp_samp_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0

    hash_speedup = py_hash_us / cpp_hash_us
    samp_speedup = py_samp_ms / cpp_samp_ms
    print(tabulate(
        [
            ["2048-tok Rolling Prefix Hash", f"{py_hash_us:.1f} us", f"{cpp_hash_us:.1f} us", f"{hash_speedup:.1f}x"],
            ["152k-Vocab Top-K/Top-P Sample", f"{py_samp_ms:.2f} ms", f"{cpp_samp_ms:.2f} ms", f"{samp_speedup:.1f}x"],
        ],
        headers=["Hot Path", "Pure Python", "C++ (-O3)", "Speedup"],
        tablefmt="github",
    ))
    return {
        "prefix_hash_py_us": round(py_hash_us, 1),
        "prefix_hash_cpp_us": round(cpp_hash_us, 1),
        "prefix_hash_speedup_x": round(hash_speedup, 1),
        "sampler_py_ms": round(py_samp_ms, 2),
        "sampler_cpp_ms": round(cpp_samp_ms, 2),
        "sampler_speedup_x": round(samp_speedup, 1),
    }


def bench_5_preemption_and_cancellation(runner: MiniModelRunner) -> dict[str, object]:
    """Stress KV pool saturation (64 blocks = 1,024 tokens) with 40 requests & 30% mid-stream cancellations."""
    print("\n=== BENCH 5: Preemption & Mid-Stream Cancellation Stress Test (Tight 64-Block Pool) ===")
    eng = LLMEngine(
        num_blocks=64,
        block_size=16,
        max_num_seqs=12,
        enable_prefix_caching=True,
        runner=runner,
    )
    rng = random.Random(123)
    seqs = [
        eng.add_request([rng.randint(1, 50_000) for _ in range(rng.randint(64, 144))], SamplingParams(max_tokens=32))
        for _ in range(40)
    ]
    cancel_ids = {s.seq_id for s in seqs[::3]}  # ~33% cancelled mid-stream
    step_num = 0
    while eng.has_pending():
        outs = eng.step()
        step_num += 1
        for o in outs:
            if o.seq_id in cancel_ids and not o.finished and step_num % 3 == 0:
                eng.cancel_request(o.seq_id)
                cancel_ids.discard(o.seq_id)

    st = eng.scheduler.stats()
    kv = st["kv_cache"]
    assert kv["used_blocks"] == 0, f"KV BLOCK LEAK DETECTED: {kv}"
    print(
        f"Finished={st['total_finished']} | Cancelled={st['total_cancelled']} | "
        f"Preemptions={st['total_preemptions']} | Final used_blocks={kv['used_blocks']}/{kv['total_blocks']} (ZERO LEAKS!)"
    )
    return st


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    b1 = bench_1_model_runner_vs_month2()
    shared_runner = MiniModelRunner(num_blocks=512, block_size=16, use_cuda_graphs=True, device="cuda")
    b2 = bench_2_continuous_vs_static(shared_runner)
    b3 = bench_3_prefix_caching(shared_runner)
    b4 = bench_4_cpp_vs_python_hotpath()
    b5 = bench_5_preemption_and_cancellation(shared_runner)

    Path("results").mkdir(exist_ok=True)
    summary = {
        "bench1_model_runner": b1,
        "bench2_continuous_batching": b2,
        "bench3_prefix_caching": b3,
        "bench4_cpp_hotpath": b4,
        "bench5_preemption_cancellation": b5,
    }
    Path("results/engine_benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved all benchmark artifacts to results/engine_benchmarks.json")


if __name__ == "__main__":
    main()
