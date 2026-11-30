"""Async FastAPI SSE Streaming Server for mini-vllm.

Features:
- Continuous-batching background loop yielding tokens via per-request asyncio.Queue
- OpenAI-style POST /v1/completions with SSE streaming & non-streaming modes
- Instant client-disconnect cancellation & per-request timeouts (frees KV blocks!)
- Live GET /v1/stats exposing KV utilization, prefix-cache hit rate & preemptions
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from engine.llm_engine import LLMEngine
from engine.sequence import SamplingParams

engine: LLMEngine | None = None
_queues: dict[int, asyncio.Queue[tuple[int | None, bool]]] = {}
_loop_task: asyncio.Task[None] | None = None


def simple_tokenize(text: str) -> list[int]:
    """Deterministic lightweight word/subword hash tokenizer for local systems testing."""
    return [(abs(hash(tok)) % 150_000) + 1 for tok in text.split()] or [1]


async def _engine_step_loop() -> None:
    assert engine is not None
    while True:
        if not engine.has_pending():
            await asyncio.sleep(0.002)
            continue
        outputs = engine.step()
        for out in outputs:
            q = _queues.get(out.seq_id)
            if q is not None:
                q.put_nowait((out.token_id, out.finished))
        # Yield control to event loop so SSE flushes & new HTTP arrivals interleave smoothly
        await asyncio.sleep(0)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global engine, _loop_task
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = LLMEngine(
        num_blocks=512,
        block_size=16,
        max_num_seqs=16,
        enable_prefix_caching=True,
        use_cuda_graphs=(device == "cuda"),
        device=device,
    )
    _loop_task = asyncio.create_task(_engine_step_loop())
    try:
        yield
    finally:
        if _loop_task is not None:
            _loop_task.cancel()
            try:
                await _loop_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="mini-vllm — Month 3-4 Inference Engine", lifespan=lifespan)


class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(default=32, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    timeout_s: float = Field(default=30.0, ge=0.5, le=120.0)
    stream: bool = True


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/stats")
async def stats() -> dict[str, object]:
    assert engine is not None
    return engine.stats()


@app.post("/v1/completions")
async def completions(body: CompletionRequest, request: Request):
    assert engine is not None
    prompt_ids = simple_tokenize(body.prompt)
    params = SamplingParams(
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        timeout_s=body.timeout_s,
    )
    seq = engine.add_request(prompt_ids, params)
    q: asyncio.Queue[tuple[int | None, bool]] = asyncio.Queue()
    _queues[seq.seq_id] = q

    if not body.stream:
        toks: list[int] = []
        try:
            while True:
                tok_id, finished = await asyncio.wait_for(q.get(), timeout=body.timeout_s)
                if tok_id is not None:
                    toks.append(tok_id)
                if finished:
                    break
        except asyncio.TimeoutError:
            engine.cancel_request(seq.seq_id)
            raise HTTPException(status_code=504, detail="Request timed out")
        finally:
            _queues.pop(seq.seq_id, None)

        return {
            "seq_id": seq.seq_id,
            "prompt_tokens": seq.num_prompt_tokens,
            "cached_prompt_tokens": seq.num_cached_tokens,
            "completion_tokens": len(toks),
            "ttft_ms": round(seq.ttft_ms or 0.0, 2),
            "tokens": toks,
        }

    async def sse_gen() -> AsyncIterator[str]:
        try:
            while True:
                if await request.is_disconnected():
                    engine.cancel_request(seq.seq_id)
                    break
                try:
                    tok_id, finished = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    if seq.is_finished:
                        break
                    continue
                if tok_id is not None:
                    payload = json.dumps({"seq_id": seq.seq_id, "token_id": tok_id})
                    yield f"data: {payload}\n\n"
                if finished:
                    yield "data: [DONE]\n\n"
                    break
        except asyncio.CancelledError:
            engine.cancel_request(seq.seq_id)
            raise
        finally:
            _queues.pop(seq.seq_id, None)

    return StreamingResponse(sse_gen(), media_type="text/event-stream")
