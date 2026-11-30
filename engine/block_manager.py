"""vLLM-style Paged KV-Cache Block Manager with Automatic Prefix Caching (APC).

Key invariants:
- Physical KV memory is divided into fixed `block_size`-token blocks (default 16).
- Every full block is content-addressed by a chained rolling hash:
      h_i = hash(h_{i-1}, block_tokens_i)
- Reference-counted sharing: concurrent requests sharing a system prompt map to the
  exact same physical GPU KV blocks (`ref_count >= 2`).
- Zero-cost LRU resurrection: when `ref_count` drops to 0, the block is placed at the
  back of `free_block_ids` (an LRU queue), keeping its `block_hash` intact in
  `hash_to_block_id` until another allocation evicts and overwrites it.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from engine.sequence import Sequence


def compute_block_hash_py(token_ids: list[int], parent_hash: int = 0) -> int:
    """Pure-Python 64-bit FNV-1a / SplitMix64 chained block hash."""
    h = (parent_hash ^ 0xCBF29CE484222325) & 0xFFFFFFFFFFFFFFFF
    for tok in token_ids:
        h ^= (tok + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    # Final avalanche
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 33
    return h


@dataclass(slots=True)
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    block_hash: int = -1
    token_ids: tuple[int, ...] = field(default_factory=tuple)

    def reset(self) -> None:
        self.ref_count = 1
        self.block_hash = -1
        self.token_ids = ()


class BlockManager:
    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        enable_prefix_caching: bool = True,
        hash_fn=None,
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self._hash_fn = hash_fn or compute_block_hash_py

        self.blocks: list[PhysicalBlock] = [PhysicalBlock(i) for i in range(num_blocks)]
        # OrderedDict acts as an O(1) LRU queue: oldest unused block at front (popitem(last=False))
        self.free_block_ids: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.hash_to_block_id: dict[int, int] = {}

        # Telemetry
        self.prefix_lookups = 0
        self.prefix_hits = 0
        self.evictions = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self.free_block_ids)

    @property
    def utilization_pct(self) -> float:
        return (self.num_used_blocks / max(self.num_blocks, 1)) * 100.0

    @property
    def prefix_hit_rate_pct(self) -> float:
        if self.prefix_lookups == 0:
            return 0.0
        return (self.prefix_hits / self.prefix_lookups) * 100.0

    def _allocate_fresh_block(self) -> PhysicalBlock:
        block_id, _ = self.free_block_ids.popitem(last=False)
        blk = self.blocks[block_id]
        # If this evicted LRU block still had a cached prefix hash, remove its stale mapping
        if blk.block_hash != -1 and self.hash_to_block_id.get(blk.block_hash) == block_id:
            del self.hash_to_block_id[blk.block_hash]
            self.evictions += 1
        blk.reset()
        return blk

    def _touch_cached_block(self, block_id: int) -> PhysicalBlock:
        blk = self.blocks[block_id]
        if blk.ref_count == 0:
            # Resurrect from LRU free pool!
            self.free_block_ids.pop(block_id, None)
        blk.ref_count += 1
        return blk

    def can_allocate(self, seq: Sequence) -> bool:
        return self.num_free_blocks >= seq.num_blocks_needed

    def allocate(self, seq: Sequence) -> None:
        """Allocate physical KV blocks for a prompt, reusing matching cached prefix blocks."""
        assert not seq.block_table, f"Sequence {seq.seq_id} already has blocks allocated"
        num_blocks = seq.num_blocks_needed
        parent_hash = 0
        cache_chain_alive = self.enable_prefix_caching
        cached_tokens = 0

        for idx in range(num_blocks):
            toks = seq.block_tokens(idx)
            is_full = len(toks) == self.block_size

            # Keep at least 1 uncached token so prefill always produces the first output logit
            is_last_block = idx == num_blocks - 1
            allow_hit = cache_chain_alive and is_full and not is_last_block

            block_hash = -1
            if is_full and self.enable_prefix_caching:
                block_hash = self._hash_fn(toks, parent_hash)

            if allow_hit:
                self.prefix_lookups += 1
                cached_id = self.hash_to_block_id.get(block_hash, -1)
                if cached_id != -1 and self.blocks[cached_id].token_ids == tuple(toks):
                    self.prefix_hits += 1
                    self._touch_cached_block(cached_id)
                    seq.block_table.append(cached_id)
                    cached_tokens += self.block_size
                    parent_hash = block_hash
                    continue
                cache_chain_alive = False

            blk = self._allocate_fresh_block()
            if is_full and self.enable_prefix_caching:
                blk.block_hash = block_hash
                blk.token_ids = tuple(toks)
                self.hash_to_block_id[block_hash] = blk.block_id
                parent_hash = block_hash
            seq.block_table.append(blk.block_id)

        seq.num_cached_tokens = cached_tokens
        seq.num_computed_tokens = cached_tokens

    def can_append(self, seq: Sequence) -> bool:
        """Check if appending 1 more decode token requires a new block and if one is free."""
        # A new block is needed iff the current token count just crossed into a new block slot
        needs_new_block = (seq.num_tokens % self.block_size) == 1
        return (not needs_new_block) or (self.num_free_blocks >= 1)

    def may_append(self, seq: Sequence) -> None:
        """Allocate a physical block on block boundary, or finalize/hash a newly completed block."""
        rem = seq.num_tokens % self.block_size
        if rem == 1:
            # Crossed into a brand-new block
            blk = self._allocate_fresh_block()
            seq.block_table.append(blk.block_id)
        elif rem == 0 and self.enable_prefix_caching:
            # Just filled the current tail block -> hash and register for future prefix reuse
            last_idx = len(seq.block_table) - 1
            last_blk = self.blocks[seq.block_table[last_idx]]
            if last_blk.block_hash == -1:
                parent_hash = self.blocks[seq.block_table[last_idx - 1]].block_hash if last_idx > 0 else 0
                if last_idx == 0 or parent_hash != -1:
                    toks = seq.block_tokens(last_idx)
                    h = self._hash_fn(toks, parent_hash)
                    last_blk.block_hash = h
                    last_blk.token_ids = tuple(toks)
                    self.hash_to_block_id[h] = last_blk.block_id

    def deallocate(self, seq: Sequence) -> None:
        """Release all blocks owned by `seq`. Blocks reaching ref_count==0 enter LRU free pool."""
        for block_id in reversed(seq.block_table):
            blk = self.blocks[block_id]
            blk.ref_count -= 1
            if blk.ref_count == 0:
                # Place at MRU end of free pool; preserve hash until overwritten
                self.free_block_ids[block_id] = None
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        seq.num_computed_tokens = 0

    def stats(self) -> dict[str, int | float]:
        return {
            "total_blocks": self.num_blocks,
            "used_blocks": self.num_used_blocks,
            "free_blocks": self.num_free_blocks,
            "utilization_pct": round(self.utilization_pct, 2),
            "cached_prefix_blocks": len(self.hash_to_block_id),
            "prefix_lookups": self.prefix_lookups,
            "prefix_hits": self.prefix_hits,
            "prefix_hit_rate_pct": round(self.prefix_hit_rate_pct, 2),
            "evictions": self.evictions,
        }
