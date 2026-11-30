"""ctypes loader for native C++ (-O3) prefix hashing & top-k/top-p sampling hot paths."""
from __future__ import annotations

import ctypes
import math
import random
from pathlib import Path

_DLL_PATH = Path(__file__).parent / ("fast_ops.dll" if ctypes.sizeof(ctypes.c_void_p) and Path(__file__).drive else "fast_ops.so")
_LIB: ctypes.CDLL | None = None

if _DLL_PATH.exists():
    _LIB = ctypes.CDLL(str(_DLL_PATH))
    _LIB.hash_prefix_blocks_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIB.hash_prefix_blocks_c.restype = None

    _LIB.sample_top_k_top_p_c.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    _LIB.sample_top_k_top_p_c.restype = ctypes.c_int32


def is_native_available() -> bool:
    return _LIB is not None


def hash_prefix_blocks_native(tokens: list[int], block_size: int = 16) -> list[int]:
    assert _LIB is not None, "Native fast_ops DLL not compiled"
    n_blocks = len(tokens) // block_size
    if n_blocks == 0:
        return []
    n_toks = n_blocks * block_size
    arr = (ctypes.c_int32 * n_toks)(*tokens[:n_toks])
    out = (ctypes.c_uint64 * n_blocks)()
    _LIB.hash_prefix_blocks_c(arr, n_blocks, block_size, out)
    return [int(out[i]) for i in range(n_blocks)]


def sample_top_k_top_p_native(
    logits_ptr: int,
    vocab_size: int,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int = 42,
) -> int:
    assert _LIB is not None, "Native fast_ops DLL not compiled"
    c_ptr = ctypes.cast(logits_ptr, ctypes.POINTER(ctypes.c_float))
    return int(_LIB.sample_top_k_top_p_c(c_ptr, vocab_size, temperature, top_k, top_p, seed))


def sample_top_k_top_p_py(
    logits: list[float],
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int = 42,
) -> int:
    """Pure-Python baseline sampler for apples-to-apples CPU hot-path benchmarking."""
    if temperature <= 1e-5 or top_k == 1:
        return max(range(len(logits)), key=logits.__getitem__)
    inv_t = 1.0 / temperature
    scaled = [(v * inv_t, i) for i, v in enumerate(logits)]
    scaled.sort(key=lambda x: x[0], reverse=True)
    if 0 < top_k < len(scaled):
        scaled = scaled[:top_k]
    m = scaled[0][0]
    exps = [math.exp(v - m) for v, _ in scaled]
    s = sum(exps)
    probs = [e / s for e in exps]
    cum = 0.0
    keep = len(probs)
    for i, p in enumerate(probs):
        cum += p
        if cum >= top_p:
            keep = i + 1
            break
    rng = random.Random(seed)
    u = rng.random() * cum
    acc = 0.0
    for i in range(keep):
        acc += probs[i]
        if u <= acc:
            return scaled[i][1]
    return scaled[keep - 1][1]
