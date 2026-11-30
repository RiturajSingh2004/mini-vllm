"""High-level LLMEngine combining BlockManager, Scheduler, and MiniModelRunner."""
from __future__ import annotations

from dataclasses import dataclass

from engine.block_manager import BlockManager
from engine.model_runner import MiniModelRunner, ModelConfig
from engine.scheduler import Scheduler
from engine.sequence import SamplingParams, Sequence


@dataclass(slots=True)
class StepOutput:
    seq_id: int
    token_id: int
    finished: bool


class LLMEngine:
    def __init__(
        self,
        num_blocks: int = 512,
        block_size: int = 16,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 2048,
        enable_prefix_caching: bool = True,
        use_cuda_graphs: bool = True,
        device: str = "cuda",
        cfg: ModelConfig | None = None,
        runner: MiniModelRunner | None = None,
    ) -> None:
        self.block_size = block_size
        self.block_manager = BlockManager(
            num_blocks=num_blocks,
            block_size=block_size,
            enable_prefix_caching=enable_prefix_caching,
        )
        self.scheduler = Scheduler(
            block_manager=self.block_manager,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        self.runner = runner or MiniModelRunner(
            cfg=cfg,
            num_blocks=num_blocks,
            block_size=block_size,
            use_cuda_graphs=use_cuda_graphs,
            device=device,
        )
        self._next_seq_id = 1
        self._seqs: dict[int, Sequence] = {}

    def add_request(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params or SamplingParams(),
            block_size=self.block_size,
        )
        self._next_seq_id += 1
        self._seqs[seq.seq_id] = seq
        self.scheduler.add_sequence(seq)
        return seq

    def cancel_request(self, seq_id: int) -> bool:
        return self.scheduler.cancel_sequence(seq_id)

    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        if batch.is_empty:
            return []

        if batch.prefill_seqs:
            active_seqs = batch.prefill_seqs
            next_toks = self.runner.run_prefill(active_seqs)
        else:
            active_seqs = batch.decode_seqs
            next_toks = self.runner.run_decode(active_seqs)

        self.scheduler.postprocess(active_seqs, next_toks)
        return [
            StepOutput(seq_id=s.seq_id, token_id=t, finished=s.is_finished)
            for s, t in zip(active_seqs, next_toks)
        ]

    def has_pending(self) -> bool:
        return self.scheduler.has_pending()

    def stats(self) -> dict[str, object]:
        return {
            "scheduler": self.scheduler.stats(),
            "vram": self.runner.vram_stats_gb(),
        }
