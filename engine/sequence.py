"""Sequence lifecycle state and sampling parameters for mini-vllm."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    CANCELLED = auto()
    TIMED_OUT = auto()


@dataclass(slots=True)
class SamplingParams:
    max_tokens: int = 32
    temperature: float = 0.0   # 0.0 = deterministic greedy
    top_k: int = 50
    top_p: float = 0.95
    timeout_s: float = 30.0
    ignore_eos: bool = True
    eos_token_id: int = 151645


@dataclass
class Sequence:
    seq_id: int
    prompt_token_ids: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    block_size: int = 16

    status: SequenceStatus = SequenceStatus.WAITING
    output_token_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    num_computed_tokens: int = 0

    # Telemetry timestamps
    created_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    last_token_at: float | None = None
    finished_at: float | None = None
    itl_ms: list[float] = field(default_factory=list)

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_completion_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_blocks_needed(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.num_prompt_tokens

    @property
    def is_finished(self) -> bool:
        return self.status in (
            SequenceStatus.FINISHED,
            SequenceStatus.CANCELLED,
            SequenceStatus.TIMED_OUT,
        )

    def block_tokens(self, block_idx: int) -> list[int]:
        start = block_idx * self.block_size
        end = start + self.block_size
        tokens = self.all_token_ids
        return tokens[start:end]

    def append_token(self, token_id: int, now: float | None = None) -> None:
        t = now if now is not None else time.perf_counter()
        if self.first_token_at is None:
            self.first_token_at = t
        elif self.last_token_at is not None:
            self.itl_ms.append((t - self.last_token_at) * 1000.0)
        self.last_token_at = t
        self.output_token_ids.append(token_id)
        if len(self.output_token_ids) >= self.sampling_params.max_tokens:
            self.status = SequenceStatus.FINISHED
            self.finished_at = t
        elif not self.sampling_params.ignore_eos and token_id == self.sampling_params.eos_token_id:
            self.status = SequenceStatus.FINISHED
            self.finished_at = t

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_at is None:
            return None
        return (self.first_token_at - self.created_at) * 1000.0

    @property
    def e2e_ms(self) -> float | None:
        if self.finished_at is None:
            return None
        return (self.finished_at - self.created_at) * 1000.0
