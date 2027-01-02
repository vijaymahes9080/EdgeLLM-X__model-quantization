"""Deterministic branch-and-bound exact greedy executor for CVE/DVC."""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np

from .bounds import RefDType, is_valid_vector
from .index import CVDXIndex, bf16_uint16_to_float32, float32_to_bf16_uint16


def _as_float32_matrix(weights: np.ndarray) -> np.ndarray:
    if weights.dtype == np.uint16:
        return bf16_uint16_to_float32(weights)
    if weights.dtype == np.float32:
        return weights
    return np.asarray(weights, dtype=np.float32)


def reference_dot_exact(
    rows: np.ndarray,
    h: np.ndarray,
    ref_dtype: RefDType = "float32",
) -> np.ndarray:
    """Reference CPU dot product matching the declared ref_dtype kernel.

    - 'float32': float32 matrix-vector multiply (rows @ h).
    - 'bfloat16': round rows & h to BF16, accumulate in FP32, round output to BF16.
    """
    rows_f32 = _as_float32_matrix(rows)
    h_f32 = np.asarray(h, dtype=np.float32)
    if ref_dtype == "float32":
        return (rows_f32 @ h_f32).astype(np.float32, copy=False)
    if ref_dtype == "bfloat16":
        rows_bf16_f32 = bf16_uint16_to_float32(float32_to_bf16_uint16(rows_f32))
        h_bf16_f32 = bf16_uint16_to_float32(float32_to_bf16_uint16(h_f32))
        out_f32 = rows_bf16_f32 @ h_bf16_f32
        return bf16_uint16_to_float32(float32_to_bf16_uint16(out_f32))
    raise ValueError(f"Unsupported ref_dtype: {ref_dtype!r}")


def max_with_lowest_tie(logits: np.ndarray, token_ids: np.ndarray) -> tuple[float, int]:
    """Return (max_logit_f64, lowest_token_id_achieving_max)."""
    best_val = float(np.max(logits))
    ties = token_ids[logits == best_val]
    return best_val, int(np.min(ties))


def reference_argmax_exhaustive(
    ref_weights: np.ndarray,
    h: np.ndarray,
    ref_dtype: RefDType = "float32",
) -> int:
    """Deterministic exhaustive reference argmax with lowest-index tie-breaking."""
    logits = reference_dot_exact(ref_weights, h, ref_dtype=ref_dtype)
    if np.any(np.isnan(logits)):
        # Match PyTorch argmax behavior on NaN deterministically (first max / fallback to 0 if all NaN)
        nan_idx = np.flatnonzero(np.isnan(logits))
        return int(nan_idx[0])
    return int(np.argmax(logits))


def cve_greedy_step(
    h: np.ndarray,
    index: CVDXIndex | None,
    ref_weights: np.ndarray,
    ref_dtype: RefDType | None = None,
    verify_crc_on_read: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Execute one certified exact greedy vocabulary step with exhaustive fallback.

    Returns (token_id, diagnostics_dict).
    """
    vocab_size = int(ref_weights.shape[0])
    hidden_dim = int(ref_weights.shape[1])

    # Determine reference dtype
    if ref_dtype is not None:
        rd: RefDType = ref_dtype
    elif index is not None and index.header is not None:
        rd = index.header.ref_dtype
    else:
        rd = "float32"

    def _fallback(reason: str) -> tuple[int, dict[str, Any]]:
        tok = reference_argmax_exhaustive(ref_weights, h, ref_dtype=rd)
        itemsize = 2 if ref_weights.dtype == np.uint16 else ref_weights.dtype.itemsize
        total_bytes = int(vocab_size * hidden_dim * itemsize)
        return tok, {
            "fallback": True,
            "fallback_reason": reason,
            "candidate_fraction": 1.0,
            "eval_tokens": vocab_size,
            "eval_clusters": 0,
            "logical_bytes_read": total_bytes,
            "aligned_4k_bytes_read": total_bytes,
            "best_val": None,
            "top_bound": None,
        }

    # 1. Validate hidden state h
    if not is_valid_vector(h, expected_dim=hidden_dim):
        return _fallback("invalid_hidden_state")

    # 2. Validate index & metadata health
    if index is None or index.header is None:
        return _fallback("missing_index")
    if index.header.vocab_size != vocab_size or index.header.hidden_dim != hidden_dim:
        return _fallback("index_shape_mismatch")
    if not index.is_healthy():
        return _fallback(index.integrity_error or "index_integrity_failed")

    # 3. Compute certified safe upper bounds U_C_safe(h)
    try:
        bounds = index.compute_safe_upper_bounds(h, ref_dtype=rd)
    except Exception as exc:
        return _fallback(f"bound_eval_error:{type(exc).__name__}")

    if bounds.shape != (index.header.num_clusters,) or not np.all(np.isfinite(bounds)):
        return _fallback("non_finite_bounds")

    # 4. Sort clusters descending by U_C_safe(h); break ties by ascending min_token_id
    #    so lower token IDs are visited first on exact ties.
    order = np.lexsort((index.min_token_id, -bounds))

    best_val = -np.inf
    best_idx = vocab_size
    eval_tokens = 0
    eval_clusters = 0
    logical_bytes = 0
    aligned_bytes = 0

    for c_id_raw in order:
        c_id = int(c_id_raw)
        ub = float(bounds[c_id])

        # Certified strict or tie-aware lowest-index pruning
        if eval_tokens > 0 and (
            ub < best_val or (ub == best_val and int(index.min_token_id[c_id]) > best_idx)
        ):
            break

        try:
            rows, token_ids, l_bytes, a_bytes = index.read_cluster_block(c_id, as_float32=True)
        except Exception:
            return _fallback(f"block_read_error:{c_id}")

        if verify_crc_on_read:
            # Optional per-read integrity check (primarily for adversarial testing)
            if token_ids.size != int(index.block_counts[c_id]):
                return _fallback(f"block_count_mismatch:{c_id}")
            if int(np.min(token_ids)) != int(index.min_token_id[c_id]):
                return _fallback(f"block_min_tid_mismatch:{c_id}")
            raw_off = int(index.block_offsets[c_id])
            itemsize = 2 if index.header.weight_dtype == "bfloat16" else 4
            raw_len = token_ids.size * (4 + hidden_dim * itemsize)
            index._file.seek(raw_off)
            raw_blk = index._file.read(raw_len)
            if (zlib.crc32(raw_blk) & 0xFFFFFFFF) != int(index.block_crc32[c_id]):
                return _fallback(f"block_crc_mismatch:{c_id}")

        logits = reference_dot_exact(rows, h, ref_dtype=rd)
        if not np.all(np.isfinite(logits)):
            return _fallback(f"non_finite_logits:{c_id}")

        c_val, c_local = max_with_lowest_tie(logits, token_ids)
        if c_val > best_val or (c_val == best_val and c_local < best_idx):
            best_val = c_val
            best_idx = c_local

        eval_tokens += int(token_ids.size)
        eval_clusters += 1
        logical_bytes += l_bytes
        aligned_bytes += a_bytes

    if eval_tokens == 0 or best_idx >= vocab_size:
        return _fallback("zero_evaluated_tokens")

    return best_idx, {
        "fallback": False,
        "fallback_reason": None,
        "candidate_fraction": float(eval_tokens) / float(vocab_size),
        "eval_tokens": eval_tokens,
        "eval_clusters": eval_clusters,
        "logical_bytes_read": logical_bytes,
        "aligned_4k_bytes_read": aligned_bytes,
        "best_val": float(best_val),
        "top_bound": float(bounds[int(order[0])]),
    }
