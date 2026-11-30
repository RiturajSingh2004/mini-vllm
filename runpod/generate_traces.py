"""Pre-generate byte-identical fixed-seed workload traces locally BEFORE renting RunPod (Month 4).

Usage:
    python runpod/generate_traces.py --out-dir runpod/traces
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def make_prompt(rng: random.Random, n_words: int, prefix: str = "") -> str:
    vocab = [
        "attention", "tensor", "kernel", "cache", "prefill", "decode", "memory", "bandwidth",
        "router", "latency", "throughput", "batch", "quantization", "roofline", "stream", "token",
    ]
    body = " ".join(rng.choices(vocab, k=n_words))
    return f"{prefix}{body}"


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="runpod/traces")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out_dir)
    rng = random.Random(args.seed)

    # 1. Mixed-length Poisson trace (200 reqs)
    mixed = []
    for i in range(200):
        plen = rng.randint(96, 768)
        glen = rng.randint(32, 160)
        mixed.append({
            "id": f"mixed-{i:03d}",
            "prompt": make_prompt(rng, plen),
            "max_tokens": glen,
            "cancel_after_tokens": 0,
            "u_interarrival": rng.random(),
        })
    write_jsonl(out / "trace_poisson_mixed.jsonl", mixed)

    # 2. Shared-prefix trace (100 reqs sharing 1,200-word system prompt)
    sys_prefix = "SHARED_SYSTEM_PROMPT_V1: " + make_prompt(rng, 1200) + " || USER: "
    shared = []
    for i in range(100):
        shared.append({
            "id": f"prefix-{i:03d}",
            "prompt": make_prompt(rng, 48, prefix=sys_prefix),
            "max_tokens": 48,
            "cancel_after_tokens": 0,
            "u_interarrival": rng.random(),
        })
    write_jsonl(out / "trace_shared_prefix.jsonl", shared)

    # 3. Cancellation churn trace (60 reqs, 30% abort after 5 tokens)
    cancels = []
    for i in range(60):
        cancels.append({
            "id": f"cancel-{i:03d}",
            "prompt": make_prompt(rng, rng.randint(128, 384)),
            "max_tokens": 64,
            "cancel_after_tokens": 5 if (i % 10) < 3 else 0,
            "u_interarrival": rng.random(),
        })
    write_jsonl(out / "trace_cancellation.jsonl", cancels)

    print(f"Generated 3 deterministic traces in {out} (mixed=200, shared=100, cancel=60)")


if __name__ == "__main__":
    main()
