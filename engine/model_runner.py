"""Optimized GPU Model Runner for mini-vllm (Qwen2.5-0.5B Architecture on RTX 3050 4GB).

Directly fixes every hotspot uncovered in Month 2's PyTorch Profiler forensics:
1. Fused QKV projection (1 GEMM instead of 3) & Fused Gate+Up SwiGLU projection (1 GEMM instead of 2)
2. GQA-native SDPA (`enable_gqa=True`) — eliminates Month 2's 17.2% `aten::repeat_interleave` tax
3. Real pre-allocated GPU Paged KV-Cache Pool `[L, 2, num_blocks, block_size, H_kv, D]`
4. Prefix-cache-aware prefill (skips computing KV for already-cached prefix blocks!)
5. CUDA Graphs captured for decode batch buckets `{1, 2, 4, 8, 16}` (eliminates Python dispatch overhead!)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.sequence import Sequence


@dataclass(frozen=True, slots=True)
class ModelConfig:
    num_layers: int = 24
    hidden_size: int = 896
    num_q_heads: int = 14
    num_kv_heads: int = 2
    head_dim: int = 64
    intermediate_size: int = 4864
    vocab_size: int = 151936


class FusedGQADecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_q = cfg.num_q_heads
        self.n_kv = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.n_q * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.inter = cfg.intermediate_size

        # Fused projections: 4 GEMMs/layer instead of 7 (-43% kernel launches)
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * self.inter, bias=False)
        self.down_proj = nn.Linear(self.inter, cfg.hidden_size, bias=False)

    def forward_prefill(
        self,
        x: torch.Tensor,            # [1, uncached_len, hidden]
        k_hist: torch.Tensor | None,# [1, n_kv, cached_len, head_dim]
        v_hist: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, seqlen, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(1, seqlen, self.n_q, self.head_dim).transpose(1, 2)
        k_new = k.view(1, seqlen, self.n_kv, self.head_dim).transpose(1, 2)
        v_new = v.view(1, seqlen, self.n_kv, self.head_dim).transpose(1, 2)

        if k_hist is not None and v_hist is not None:
            k_full = torch.cat([k_hist, k_new], dim=2)
            v_full = torch.cat([v_hist, v_new], dim=2)
            # Causal mask for suffix attending over [cached_len + uncached_len]
            cached_len = k_hist.shape[2]
            total_len = cached_len + seqlen
            mask = torch.ones((seqlen, total_len), device=x.device, dtype=torch.bool).tril(diagonal=cached_len)
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, enable_gqa=True)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_new, v_new, is_causal=True, enable_gqa=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(1, seqlen, self.q_dim)
        h = x + self.o_proj(attn_out)
        gate, up = self.gate_up_proj(h).chunk(2, dim=-1)
        out = h + self.down_proj(F.silu(gate) * up)
        # Return new K, V in [seqlen, n_kv, head_dim] layout for paged block scatter
        return out, k_new[0].transpose(0, 1).contiguous(), v_new[0].transpose(0, 1).contiguous()

    def forward_decode_static(
        self,
        x: torch.Tensor,        # [B, 1, hidden]
        k_buf: torch.Tensor,    # [B, n_kv, max_ctx, head_dim]
        v_buf: torch.Tensor,    # [B, n_kv, max_ctx, head_dim]
        attn_mask: torch.Tensor,# [B, 1, 1, max_ctx] bool mask
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(bsz, 1, self.n_q, self.head_dim).transpose(1, 2)
        k_new = k.view(bsz, self.n_kv, self.head_dim)
        v_new = v.view(bsz, self.n_kv, self.head_dim)

        # Write newly decoded K, V into the reserved last slot (max_ctx - 1) for static graph safety
        k_buf[:, :, -1, :] = k_new
        v_buf[:, :, -1, :] = v_new

        attn_out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=attn_mask, enable_gqa=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.q_dim)
        h = x + self.o_proj(attn_out)
        gate, up = self.gate_up_proj(h).chunk(2, dim=-1)
        out = h + self.down_proj(F.silu(gate) * up)
        return out, k_new, v_new


class MiniModelRunner:
    """Owns model weights, physical GPU Paged KV pool, and captured CUDA Graphs."""

    GRAPH_BUCKETS = (1, 2, 4, 8, 16)

    def __init__(
        self,
        cfg: ModelConfig | None = None,
        num_blocks: int = 512,
        block_size: int = 16,
        max_decode_ctx: int = 512,
        use_cuda_graphs: bool = True,
        device: str = "cuda",
    ) -> None:
        self.cfg = cfg or ModelConfig()
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_decode_ctx = max_decode_ctx
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.use_cuda_graphs = use_cuda_graphs and self.device.type == "cuda"

        torch.manual_seed(42)
        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size).to(self.device, self.dtype)
        self.layers = nn.ModuleList([FusedGQADecoderLayer(self.cfg) for _ in range(self.cfg.num_layers)]).to(
            self.device, self.dtype
        )
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False).to(self.device, self.dtype)

        # Pre-allocate real physical GPU Paged KV-Cache Pool:
        # Shape: [num_layers, 2 (K/V), num_blocks, block_size, num_kv_heads, head_dim]
        self.kv_pool = torch.zeros(
            (self.cfg.num_layers, 2, num_blocks, block_size, self.cfg.num_kv_heads, self.cfg.head_dim),
            device=self.device,
            dtype=self.dtype,
        )

        # Static decode scratchpad for CUDA Graph capture (1 fixed buffer sliced per bucket B)
        max_b = max(self.GRAPH_BUCKETS)
        self._dec_ids = torch.zeros((max_b, 1), device=self.device, dtype=torch.long)
        self._dec_k_buf = torch.zeros(
            (self.cfg.num_layers, max_b, self.cfg.num_kv_heads, max_decode_ctx, self.cfg.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self._dec_v_buf = torch.zeros_like(self._dec_k_buf)
        self._dec_mask = torch.zeros((max_b, 1, 1, max_decode_ctx), device=self.device, dtype=torch.bool)
        self._dec_k_out = torch.zeros(
            (self.cfg.num_layers, max_b, self.cfg.num_kv_heads, self.cfg.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self._dec_v_out = torch.zeros_like(self._dec_k_out)
        self._dec_logits = torch.zeros((max_b, self.cfg.vocab_size), device=self.device, dtype=self.dtype)

        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        if self.use_cuda_graphs:
            self._capture_decode_graphs()

    def _run_decode_core(self, bsz: int) -> None:
        h = self.embed(self._dec_ids[:bsz])
        mask = self._dec_mask[:bsz]
        for layer_idx, layer in enumerate(self.layers):
            h, k_new, v_new = layer.forward_decode_static(
                h,
                self._dec_k_buf[layer_idx, :bsz],
                self._dec_v_buf[layer_idx, :bsz],
                mask,
            )
            self._dec_k_out[layer_idx, :bsz].copy_(k_new)
            self._dec_v_out[layer_idx, :bsz].copy_(v_new)
        self._dec_logits[:bsz].copy_(self.lm_head(h[:, 0, :]))

    @torch.inference_mode()
    def _capture_decode_graphs(self) -> None:
        self._dec_mask[:, :, :, -1] = True
        s = torch.cuda.Stream()
        for bsz in self.GRAPH_BUCKETS:
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._run_decode_core(bsz)
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_decode_core(bsz)
            self._graphs[bsz] = g
        torch.cuda.synchronize()

    def _write_seq_kv_to_pool(
        self,
        layer_idx: int,
        block_table: list[int],
        start_pos: int,
        k_new: torch.Tensor,  # [T, H_kv, D]
        v_new: torch.Tensor,
    ) -> None:
        num_new = k_new.shape[0]
        written = 0
        while written < num_new:
            pos = start_pos + written
            blk_idx = pos // self.block_size
            blk_off = pos % self.block_size
            take = min(self.block_size - blk_off, num_new - written)
            phys_id = block_table[blk_idx]
            self.kv_pool[layer_idx, 0, phys_id, blk_off : blk_off + take].copy_(k_new[written : written + take])
            self.kv_pool[layer_idx, 1, phys_id, blk_off : blk_off + take].copy_(v_new[written : written + take])
            written += take

    def _gather_seq_kv_from_pool(
        self,
        layer_idx: int,
        block_table: list[int],
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather [1, H_kv, num_tokens, D] from physical paged blocks."""
        n_full_blocks = (num_tokens + self.block_size - 1) // self.block_size
        phys_ids = torch.tensor(block_table[:n_full_blocks], device=self.device, dtype=torch.long)
        # [n_blocks, block_size, H_kv, D] -> [1, H_kv, num_tokens, D]
        k = self.kv_pool[layer_idx, 0, phys_ids].reshape(-1, self.cfg.num_kv_heads, self.cfg.head_dim)[:num_tokens]
        v = self.kv_pool[layer_idx, 1, phys_ids].reshape(-1, self.cfg.num_kv_heads, self.cfg.head_dim)[:num_tokens]
        return k.transpose(0, 1).unsqueeze(0).contiguous(), v.transpose(0, 1).unsqueeze(0).contiguous()

    @torch.inference_mode()
    def run_prefill(self, seqs: list[Sequence]) -> list[int]:
        """Prefix-cache-aware prefill: skips computing cached prefix blocks!"""
        next_tokens: list[int] = []
        for seq in seqs:
            cached = seq.num_cached_tokens
            uncached_ids = seq.prompt_token_ids[cached:]
            inp = torch.tensor([uncached_ids], device=self.device, dtype=torch.long)
            h = self.embed(inp)

            for layer_idx, layer in enumerate(self.layers):
                k_hist = v_hist = None
                if cached > 0:
                    k_hist, v_hist = self._gather_seq_kv_from_pool(layer_idx, seq.block_table, cached)
                h, k_new, v_new = layer.forward_prefill(h, k_hist, v_hist)
                self._write_seq_kv_to_pool(layer_idx, seq.block_table, cached, k_new, v_new)

            logits = self.lm_head(h[:, -1, :])  # [1, vocab]
            tok = int(torch.argmax(logits, dim=-1).item())
            next_tokens.append(tok)
        return next_tokens

    @torch.inference_mode()
    def run_decode(self, seqs: list[Sequence]) -> list[int]:
        """Batched decode step using captured CUDA Graphs (or eager fallback)."""
        bsz = len(seqs)
        bucket = next((b for b in self.GRAPH_BUCKETS if b >= bsz), bsz)

        # Populate input tokens & gather cached paged KV into static decode buffers
        last_toks = [s.all_token_ids[-1] for s in seqs]
        if bucket > bsz:
            last_toks.extend([0] * (bucket - bsz))
        self._dec_ids[:bucket, 0].copy_(torch.tensor(last_toks, device=self.device, dtype=torch.long))
        self._dec_mask[:bucket].zero_()
        self._dec_mask[:bucket, :, :, -1] = True  # current token always visible

        # Vectorized gather of paged KV blocks per active sequence
        max_hist = self.max_decode_ctx - 1
        for i, seq in enumerate(seqs):
            hist_len = min(seq.num_tokens - 1, max_hist)
            if hist_len > 0:
                n_blks = (hist_len + self.block_size - 1) // self.block_size
                phys = torch.tensor(seq.block_table[:n_blks], device=self.device, dtype=torch.long)
                # Gather all layers at once: [L, n_blks, block_size, H_kv, D] -> [L, H_kv, hist_len, D]
                k_all = self.kv_pool[:, 0, phys].reshape(self.cfg.num_layers, -1, self.cfg.num_kv_heads, self.cfg.head_dim)[
                    :, :hist_len
                ].transpose(1, 2)
                v_all = self.kv_pool[:, 1, phys].reshape(self.cfg.num_layers, -1, self.cfg.num_kv_heads, self.cfg.head_dim)[
                    :, :hist_len
                ].transpose(1, 2)
                self._dec_k_buf[:, i, :, :hist_len, :].copy_(k_all)
                self._dec_v_buf[:, i, :, :hist_len, :].copy_(v_all)
                self._dec_mask[i, 0, 0, :hist_len] = True

        # Execute 24 fused layers + lm_head via single CUDA Graph replay!
        if self.use_cuda_graphs and bucket in self._graphs:
            self._graphs[bucket].replay()
        else:
            self._run_decode_core(bucket)

        # Scatter newly computed K, V back into physical paged KV slots
        for i, seq in enumerate(seqs):
            pos = seq.num_tokens - 1
            blk_idx = pos // self.block_size
            blk_off = pos % self.block_size
            phys_id = seq.block_table[blk_idx]
            self.kv_pool[:, 0, phys_id, blk_off].copy_(self._dec_k_out[:, i])
            self.kv_pool[:, 1, phys_id, blk_off].copy_(self._dec_v_out[:, i])

        # Single batched GPU argmax -> one small D2H copy
        next_ids = torch.argmax(self._dec_logits[:bsz], dim=-1).tolist()
        return [int(t) for t in next_ids]

    def vram_stats_gb(self) -> dict[str, float]:
        kv_gb = (self.kv_pool.numel() * self.kv_pool.element_size()) / (1024**3)
        weights_gb = sum(
            p.numel() * p.element_size()
            for m in (self.embed, self.layers, self.lm_head)
            for p in m.parameters()
        ) / (1024**3)
        alloc_gb = torch.cuda.memory_allocated() / (1024**3) if self.device.type == "cuda" else 0.0
        return {
            "weights_gb": round(weights_gb, 3),
            "kv_pool_gb": round(kv_gb, 3),
            "total_allocated_gb": round(alloc_gb, 3),
        }
