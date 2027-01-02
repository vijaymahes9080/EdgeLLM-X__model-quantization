"""Regression, soundness, tie-break, and negative tests for CVE/DVC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.cve import (
    BLOCK_ALIGN,
    BoundType,
    CVDXIndex,
    HEADER_SIZE,
    MAGIC,
    bf16_uint16_to_float32,
    build_cvdx_index,
    cve_greedy_step,
    float32_to_bf16_uint16,
    reference_argmax_exhaustive,
    reference_dot_exact,
)

ALL_BOUNDS: tuple[BoundType, ...] = ("SPH", "GRP", "INT", "HYB")


def _make_clustered_weights(
    vocab_size: int = 256,
    hidden_dim: int = 64,
    num_centers: int = 8,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(num_centers, hidden_dim)).astype(np.float32)
    labels = rng.integers(0, num_centers, size=vocab_size)
    noise = rng.normal(0.0, 0.08, size=(vocab_size, hidden_dim)).astype(np.float32)
    return centers[labels] + noise


@pytest.mark.parametrize("bound_type", ALL_BOUNDS)
def test_exact_greedy_match_random_and_near_ties(tmp_path: Path, bound_type: BoundType) -> None:
    w = _make_clustered_weights(vocab_size=240, hidden_dim=64, num_centers=8, seed=11)
    idx_path = tmp_path / f"test_{bound_type}.cvdx"
    build_cvdx_index(
        w,
        idx_path,
        bound_type=bound_type,
        num_clusters=12,
        num_groups=8,
        weight_dtype="float32",
        ref_dtype="float32",
        clustering="kmeans",
        seed=11,
    )

    rng = np.random.default_rng(99)
    # Mix of random directions, row-aligned vectors, and adversarial near-ties
    probes: list[np.ndarray] = [rng.normal(0.0, 1.0, size=64).astype(np.float32) for _ in range(30)]
    for i in range(10):
        # Near-tie between two distinct rows
        a = w[i * 17]
        b = w[(i * 17 + 53) % w.shape[0]]
        mid = (a + b) * 0.5
        eps = np.float32(1e-6) * rng.normal(0.0, 1.0, size=64).astype(np.float32)
        probes.append(mid + eps)
    # Zero vector (all logits tie at 0.0 -> token 0)
    probes.append(np.zeros(64, dtype=np.float32))

    with CVDXIndex(idx_path) as idx:
        assert idx.is_healthy()
        for h in probes:
            expected = reference_argmax_exhaustive(w, h, ref_dtype="float32")
            torch_expected = int(torch.argmax(torch.from_numpy(w) @ torch.from_numpy(h)).item())
            assert expected == torch_expected
            got, info = cve_greedy_step(h, idx, w, ref_dtype="float32")
            assert info["fallback"] is False
            assert got == expected


@pytest.mark.parametrize("bound_type", ALL_BOUNDS)
@pytest.mark.parametrize("ref_dtype", ["float32", "bfloat16"])
def test_directed_rounding_soundness_zero_violations(
    tmp_path: Path, bound_type: BoundType, ref_dtype: str
) -> None:
    rng = np.random.default_rng(2025)
    w = _make_clustered_weights(vocab_size=160, hidden_dim=32, num_centers=8, seed=21)
    # Inject a few extreme rows (large magnitude, negative, subnormal)
    w[0] *= 1e3
    w[1] = -w[0]
    w[2] = np.full(32, np.float32(1e-30), dtype=np.float32)
    w[3] = np.zeros(32, dtype=np.float32)

    w_dtype = "bfloat16" if ref_dtype == "bfloat16" else "float32"
    w_input = float32_to_bf16_uint16(w) if w_dtype == "bfloat16" else w
    w_eval = bf16_uint16_to_float32(w_input) if w_dtype == "bfloat16" else w

    idx_path = tmp_path / f"sound_{bound_type}_{ref_dtype}.cvdx"
    build_cvdx_index(
        w_input,
        idx_path,
        bound_type=bound_type,
        num_clusters=8,
        num_groups=4,
        weight_dtype=w_dtype,  # type: ignore[arg-type]
        ref_dtype=ref_dtype,  # type: ignore[arg-type]
        clustering="kmeans",
        seed=21,
    )

    probes: list[np.ndarray] = []
    # Random Gaussian probes across wide dynamic ranges
    for scale in (1e-20, 1e-4, 1.0, 1e4):
        for _ in range(15):
            probes.append((rng.normal(0.0, 1.0, size=32) * scale).astype(np.float32))
    # Adversarial cancellation probes (orthogonal / negated / sparse spikes)
    for k in range(32):
        e = np.zeros(32, dtype=np.float32)
        e[k] = 1.0
        probes.append(e)
        probes.append(-e)
    probes.append(np.zeros(32, dtype=np.float32))
    # Cancellation probe: alternating signs matching row 0 magnitude
    probes.append((np.where(np.arange(32) % 2 == 0, 1.0, -1.0)).astype(np.float32))

    violations = 0
    with CVDXIndex(idx_path) as idx:
        assert idx.is_healthy()
        # Reconstruct cluster membership directly from the file blocks
        clusters: list[np.ndarray] = []
        for c_id in range(idx.header.num_clusters):
            _, tids, _, _ = idx.read_cluster_block(c_id)
            clusters.append(tids)

        for h in probes:
            bounds = idx.compute_safe_upper_bounds(h, ref_dtype=ref_dtype)  # type: ignore[arg-type]
            logits = reference_dot_exact(w_eval, h, ref_dtype=ref_dtype)  # type: ignore[arg-type]
            for c_id, tids in enumerate(clusters):
                max_logit = float(np.max(logits[tids]))
                if bounds[c_id] < max_logit:
                    violations += 1

    assert violations == 0


def test_nan_and_inf_hidden_state_fallback(tmp_path: Path) -> None:
    w = _make_clustered_weights(vocab_size=64, hidden_dim=16, num_centers=4, seed=5)
    idx_path = tmp_path / "nan_test.cvdx"
    build_cvdx_index(w, idx_path, bound_type="HYB", num_clusters=4, num_groups=4, weight_dtype="float32")

    with CVDXIndex(idx_path) as idx:
        for bad_val in (np.nan, np.inf, -np.inf):
            h = np.ones(16, dtype=np.float32)
            h[3] = np.float32(bad_val)
            tok, info = cve_greedy_step(h, idx, w, ref_dtype="float32")
            expected = reference_argmax_exhaustive(w, h, ref_dtype="float32")
            assert info["fallback"] is True
            assert info["fallback_reason"] == "invalid_hidden_state"
            assert tok == expected

        # Wrong dimension hidden state also falls back safely? Note: exhaustive needs matching dim,
        # so test empty/NaN vector validation via is_valid_vector
        from src.cve import is_valid_vector

        assert not is_valid_vector(np.ones(8, dtype=np.float32), expected_dim=16)
        assert not is_valid_vector(np.array([], dtype=np.float32), expected_dim=0)


def test_corrupted_crc_negative_radius_and_missing_token_fallback(tmp_path: Path) -> None:
    w = _make_clustered_weights(vocab_size=64, hidden_dim=16, num_centers=4, seed=13)
    idx_path = tmp_path / "corrupt.cvdx"
    build_cvdx_index(w, idx_path, bound_type="SPH", num_clusters=4, weight_dtype="float32")
    h = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    expected = reference_argmax_exhaustive(w, h, ref_dtype="float32")

    # 1. Corrupted header CRC
    bad_hdr_path = tmp_path / "bad_header_crc.cvdx"
    raw = bytearray(idx_path.read_bytes())
    raw[28] ^= 0xFF  # flip header_crc32 byte
    bad_hdr_path.write_bytes(bytes(raw))
    with CVDXIndex(bad_hdr_path) as bad_idx:
        assert not bad_idx.is_healthy()
        tok, info = cve_greedy_step(h, bad_idx, w, ref_dtype="float32")
        assert info["fallback"] is True
        assert tok == expected

    # 2. Corrupted payload block byte (fails SHA-256 prefix & block CRC)
    bad_blk_path = tmp_path / "bad_block_crc.cvdx"
    raw2 = bytearray(idx_path.read_bytes())
    raw2[-100] ^= 0x01
    bad_blk_path.write_bytes(bytes(raw2))
    with CVDXIndex(bad_blk_path) as bad_idx2:
        assert not bad_idx2.is_healthy()
        tok, info = cve_greedy_step(h, bad_idx2, w, ref_dtype="float32")
        assert info["fallback"] is True
        assert tok == expected

    # 3. Negative radius injected in memory -> fallback
    with CVDXIndex(idx_path) as idx:
        assert idx.is_healthy()
        idx.radii[0] = -0.1
        assert not idx.is_healthy()
        tok, info = cve_greedy_step(h, idx, w, ref_dtype="float32")
        assert info["fallback"] is True
        assert tok == expected

    # 4. Missing token ID (duplicate token ID inside a block) -> fails verify_integrity & fallback
    dup_path = tmp_path / "missing_tid.cvdx"
    raw3 = bytearray(idx_path.read_bytes())
    with CVDXIndex(idx_path) as clean_idx:
        first_off = int(clean_idx.block_offsets[0])
        # Overwrite second token_id with first token_id
        raw3[first_off + 4 : first_off + 8] = raw3[first_off : first_off + 4]
    dup_path.write_bytes(bytes(raw3))
    with CVDXIndex(dup_path) as bad_idx3:
        assert not bad_idx3.is_healthy()
        tok, info = cve_greedy_step(h, bad_idx3, w, ref_dtype="float32")
        assert info["fallback"] is True
        assert tok == expected


@pytest.mark.parametrize("bound_type", ALL_BOUNDS)
def test_lowest_index_tie_breaking_across_cluster_boundary(
    tmp_path: Path, bound_type: BoundType
) -> None:
    # Construct two identical winning rows placed in DIFFERENT clusters:
    # token 5 in cluster 0 (min_tid=0) and token 12 in cluster 1 (min_tid=10)
    d = 16
    w = np.full((20, d), -1.0, dtype=np.float32)
    winner = np.ones(d, dtype=np.float32)
    w[5] = winner
    w[12] = winner
    w[19] = winner

    # Place cluster 1 FIRST in directory order to test that lowest token_id (5) still wins
    clusters = [
        np.arange(10, 20, dtype=np.uint32),  # contains 12 and 19
        np.arange(0, 10, dtype=np.uint32),   # contains 5 (must win!)
    ]
    idx_path = tmp_path / f"tie_{bound_type}.cvdx"
    build_cvdx_index(
        w,
        idx_path,
        bound_type=bound_type,
        num_clusters=2,
        num_groups=4,
        weight_dtype="float32",
        ref_dtype="float32",
        precomputed_clusters=clusters,
    )

    h = np.ones(d, dtype=np.float32)
    torch_expected = int(torch.argmax(torch.from_numpy(w) @ torch.from_numpy(h)).item())
    assert torch_expected == 5

    with CVDXIndex(idx_path) as idx:
        got, info = cve_greedy_step(h, idx, w, ref_dtype="float32")
        assert info["fallback"] is False
        assert got == torch_expected == 5


@pytest.mark.parametrize("weight_dtype", ["bfloat16", "float32"])
def test_cvdx_round_trip_preserves_exact_bytes_and_alignment(
    tmp_path: Path, weight_dtype: str
) -> None:
    rng = np.random.default_rng(123)
    w_f32 = rng.normal(0.0, 0.2, size=(128, 32)).astype(np.float32)
    w_raw = float32_to_bf16_uint16(w_f32) if weight_dtype == "bfloat16" else w_f32

    idx_path = tmp_path / f"rt_{weight_dtype}.cvdx"
    stats = build_cvdx_index(
        w_raw,
        idx_path,
        bound_type="HYB",
        num_clusters=6,
        num_groups=4,
        weight_dtype=weight_dtype,  # type: ignore[arg-type]
        ref_dtype="float32",
        clustering="kmeans",
        seed=123,
    )
    assert stats["total_file_bytes"] == idx_path.stat().st_size
    assert idx_path.read_bytes()[:4] == MAGIC
    assert HEADER_SIZE == 64

    with CVDXIndex(idx_path, verify_on_open=True) as idx:
        assert idx.is_healthy()
        assert idx.verify_integrity(verify_blocks=True)
        assert int(idx.header.blocks_offset) % BLOCK_ALIGN == 0
        reconstructed = np.empty_like(w_raw)
        seen = np.zeros(w_raw.shape[0], dtype=np.uint8)
        for c_id in range(idx.header.num_clusters):
            assert int(idx.block_offsets[c_id]) % BLOCK_ALIGN == 0
            rows, tids, _, _ = idx.read_cluster_block(c_id, as_float32=False)
            reconstructed[tids] = rows
            seen[tids] += 1
        assert np.all(seen == 1)
        assert np.array_equal(reconstructed, w_raw)


def test_random_cluster_negative_control_builds_valid_index(tmp_path: Path) -> None:
    w = _make_clustered_weights(vocab_size=128, hidden_dim=32, num_centers=8, seed=3)
    idx_path = tmp_path / "rand_ctrl.cvdx"
    build_cvdx_index(
        w,
        idx_path,
        bound_type="SPH",
        num_clusters=8,
        weight_dtype="float32",
        clustering="random",
        seed=3,
    )
    h = np.ones(32, dtype=np.float32)
    with CVDXIndex(idx_path) as idx:
        assert idx.is_healthy()
        got, info = cve_greedy_step(h, idx, w, ref_dtype="float32")
        assert info["fallback"] is False
        assert got == reference_argmax_exhaustive(w, h, ref_dtype="float32")


@pytest.mark.parametrize("bound_type", ALL_BOUNDS)
def test_bf16_ref_triple_rounding_adversarial_zero_violations(
    tmp_path: Path, bound_type: BoundType
) -> None:
    """Regression: w, h, and final dot all round UP simultaneously in BF16 reference mode.

    Previously `_ref_error_envelope` only budgeted 2^-7 (= 2 * 2^-8), causing violations
    when weight_dtype='float32' and ref_dtype='bfloat16' (e.g., -1.95e-3 at wi=0, hi=63).
    """

    def _just_above_bf16_mid(n_u16: int) -> np.float32:
        u32 = (np.uint32(n_u16) << np.uint32(16)) + np.uint32(0x8001)
        return np.array([u32], dtype=np.uint32).view(np.float32)[0]

    w_grid = [_just_above_bf16_mid(0x3F80 + i) for i in range(0, 128)]
    violations = 0
    for wi in range(0, 128, 16):
        w = np.array([[w_grid[wi]]], dtype=np.float32)
        idx_path = tmp_path / f"bf16_triple_{bound_type}_{wi}.cvdx"
        build_cvdx_index(
            w,
            idx_path,
            bound_type=bound_type,
            num_clusters=1,
            num_groups=1,
            weight_dtype="float32",
            ref_dtype="bfloat16",
            precomputed_clusters=[np.array([0], dtype=np.uint32)],
        )
        with CVDXIndex(idx_path) as idx:
            for hi in range(0, 128):
                h = np.array([w_grid[hi]], dtype=np.float32)
                b = float(idx.compute_safe_upper_bounds(h, ref_dtype="bfloat16")[0])
                l = float(reference_dot_exact(w, h, ref_dtype="bfloat16")[0])
                if b < l:
                    violations += 1
    assert violations == 0


def test_corrupted_header_num_clusters_does_not_oom_or_crash(tmp_path: Path) -> None:
    """Regression: corrupted num_clusters in header must fail CRC before allocation."""
    import struct

    w = _make_clustered_weights(vocab_size=32, hidden_dim=16, num_centers=4, seed=42)
    idx_path = tmp_path / "clean_hdr.cvdx"
    build_cvdx_index(w, idx_path, bound_type="SPH", num_clusters=4, weight_dtype="float32")
    raw = bytearray(idx_path.read_bytes())
    raw[16:20] = struct.pack("<I", 0x40000004)  # huge num_clusters
    bad_path = tmp_path / "bad_num_clusters.cvdx"
    bad_path.write_bytes(bytes(raw))

    h = np.ones(16, dtype=np.float32)
    expected = reference_argmax_exhaustive(w, h, ref_dtype="float32")
    with CVDXIndex(bad_path) as bad_idx:
        assert not bad_idx.is_healthy()
        assert bad_idx.integrity_error == "Header CRC32 mismatch"
        tok, info = cve_greedy_step(h, bad_idx, w, ref_dtype="float32")
        assert info["fallback"] is True
        assert tok == expected
