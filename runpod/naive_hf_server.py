"""Engine A Baseline (Month 4 RunPod): Naive Sequential HuggingFace `model.generate()` Server."""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
model = None
tokenizer = None
_gpu_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    yield


app = FastAPI(title="Naive HF Baseline (Engine A)", lifespan=lifespan)


class Req(BaseModel):
    prompt: str
    max_tokens: int = 32
    temperature: float = 0.0
    stream: bool = True


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/completions")
async def completions(body: Req) -> StreamingResponse:
    async def gen() -> AsyncIterator[str]:
        async with _gpu_lock:
            inputs = tokenizer(body.prompt, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=body.max_tokens,
                    do_sample=(body.temperature > 0),
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_ids = out[0, inputs["input_ids"].shape[1] :].tolist()
        for tok_id in new_ids:
            yield f"data: {json.dumps({'token_id': tok_id})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
