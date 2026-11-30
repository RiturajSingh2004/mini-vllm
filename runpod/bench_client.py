"""Async Poisson Arrival-Rate Load Driver for Month 4 A/B/C/D Engine Benchmarks.

Compatible with:
- mini-vllm (`--api-style mini`, POST /v1/completions)
- Naive HF server (`--api-style mini`)
- Production vLLM V1 (`--api-style openai`, POST /v1/completions)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import httpx


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 2)


async def send_one(
    client: httpx.AsyncClient,
    base_url: str,
    api_style: str,
    model: str,
    item: dict[str, object],
) -> dict[str, object]:
    payload: dict[str, object] = {
        "prompt": item["prompt"],
        "max_tokens": item["max_tokens"],
        "temperature": 0.0,
        "stream": True,
    }
    if api_style == "openai":
        payload["model"] = model

    cancel_after = int(item.get("cancel_after_tokens", 0))
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    last_t: float | None = None
    itls: list[float] = []
    tokens = 0
    cancelled = False
    status = 0

    try:
        async with client.stream("POST", f"{base_url}/v1/completions", json=payload) as resp:
            status = resp.status_code
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now - t0) * 1000.0
                elif last_t is not None:
                    itls.append((now - last_t) * 1000.0)
                last_t = now
                tokens += 1
                if cancel_after > 0 and tokens >= cancel_after:
                    cancelled = True
                    break
    except Exception as exc:
        return {"id": item["id"], "ok": False, "error": str(exc), "status": status}

    return {
        "id": item["id"],
        "ok": True,
        "cancelled": cancelled,
        "tokens": tokens,
        "ttft_ms": round(ttft_ms or 0.0, 2),
        "itl_ms": [round(x, 2) for x in itls],
        "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


async def run_trace(
    base_url: str,
    api_style: str,
    model: str,
    trace_path: Path,
    rate_rps: float,
    max_duration_s: float,
    out_path: Path,
) -> None:
    items = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks: list[asyncio.Task[dict[str, object]]] = []

    t_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        for item in items:
            if (time.perf_counter() - t_start) >= max_duration_s:
                break
            tasks.append(asyncio.create_task(send_one(client, base_url, api_style, model, item)))
            u = max(1e-6, min(0.999999, float(item.get("u_interarrival", 0.5))))
            gap = -math.log(1.0 - u) / max(rate_rps, 0.01)
            await asyncio.sleep(gap)
        results = await asyncio.gather(*tasks)

    wall_s = time.perf_counter() - t_start
    ok_rows = [r for r in results if r.get("ok")]
    ttfts = [float(r["ttft_ms"]) for r in ok_rows]
    itls = [float(x) for r in ok_rows for x in r["itl_ms"]]
    total_toks = sum(int(r["tokens"]) for r in ok_rows)

    summary = {
        "trace": trace_path.name,
        "rate_rps": rate_rps,
        "sent": len(results),
        "ok": len(ok_rows),
        "wall_s": round(wall_s, 2),
        "out_tok_s": round(total_toks / max(wall_s, 0.01), 1),
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "ttft_p99_ms": percentile(ttfts, 99),
        "itl_p50_ms": percentile(itls, 50),
        "itl_p95_ms": percentile(itls, 95),
        "itl_p99_ms": percentile(itls, 99),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "requests": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--api-style", choices=["mini", "openai"], default="mini")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--trace", required=True)
    p.add_argument("--rate", type=float, default=4.0)
    p.add_argument("--max-duration", type=float, default=45.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    asyncio.run(
        run_trace(args.base_url, args.api_style, args.model, Path(args.trace), args.rate, args.max_duration, Path(args.out))
    )


if __name__ == "__main__":
    main()
