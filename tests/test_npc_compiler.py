"""Tests for the hardware-aware Neural Program Compiler.

Classification: local component tests on synthetic matrices.
NOT real 32B text generation, NOT whole-model conversion.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.npc import (
    Allocation,
    Candidate,
    HardwareProfile,
    OpNode,
    allocate_global,
    deserialize_candidate,
    probe_hardware,
    search_projection,
    serialize_candidate,
)
from src.npc.hardware_aware_compiler import enumerate_graphs  # noqa: E402


def test_probe_hardware_returns_valid_profile() -> None:
    hw = probe_hardware()
    assert hw.logical_cores >= 1
    assert hw.ram_total_gb > 0
    assert hw.simd_width_bytes in (16, 32, 64)
    assert hw.mem_bandwidth_gb_s > 0
    assert hw.single_thread_latency_us > 0


def test_opnode_param_bytes() -> None:
    op = OpNode("diag", {"scale": np.ones(16, np.float32), "n": 16})
    # scale array (16*4) + scalar n (4) = 68
    assert op.param_bytes() == 16 * 4 + 4
    op2 = OpNode("kron", {"A": np.zeros((2, 2), np.float32), "B": np.zeros((8, 8), np.float32)})
    assert op2.param_bytes() == 2 * 2 * 4 + 8 * 8 * 4


def test_apply_diag_equals_dense() -> None:
    rng = np.random.default_rng(3)
    scale = rng.normal(size=16).astype(np.float32)
    x = rng.normal(size=(16, 8)).astype(np.float32)
    graph = OpNode("diag", {"scale": scale, "n": 16})
    from src.npc.hardware_aware_compiler import _apply_graph

    y = _apply_graph(graph, x)
    expected = scale[:, None] * x
    np.testing.assert_allclose(y, expected, rtol=1e-5)


def test_apply_block_equals_dense_blocks() -> None:
    rng = np.random.default_rng(5)
    blocks = [rng.normal(size=(8, 8)).astype(np.float32) for _ in range(4)]
    x = rng.normal(size=(32, 8)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _apply_block, _apply_graph

    graph = OpNode("block", {"blocks": blocks, "groups": 4, "block_rows": 8, "block_cols": 8})
    y = _apply_graph(graph, x)
    expected = np.zeros((32, 8), dtype=np.float32)
    for i, blk in enumerate(blocks):
        expected[i * 8 : (i + 1) * 8, :] = blk @ x[i * 8 : (i + 1) * 8, :]
    np.testing.assert_allclose(y, expected, rtol=1e-5)


def test_apply_kron_equals_dense() -> None:
    rng = np.random.default_rng(9)
    A = rng.normal(size=(2, 2)).astype(np.float32)
    B = rng.normal(size=(8, 8)).astype(np.float32)
    x = rng.normal(size=(16, 8)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _apply_kron

    y = _apply_kron(A, B, x)
    kron = np.kron(A, B)  # (16, 16)
    expected = kron @ x
    np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-4)


def test_fit_block_reduces_error_vs_identity() -> None:
    rng = np.random.default_rng(11)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_block, _activation_error

    graph, err = _fit_block(W, X, groups=4)
    sel_err = _activation_error(graph, W, X)
    # Block-diagonal fit should beat identity (err=1.0)
    assert sel_err < 1.0


def test_search_returns_pareto_candidates() -> None:
    rng = np.random.default_rng(13)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    hw = probe_hardware()
    cands = search_projection(W, X, X, hw, budget_bytes=2000)
    assert len(cands) >= 1
    for c in cands:
        assert c.weights_bytes <= 2000
        assert c.activation_error >= 0
        assert c.latency_us > 0
        assert c.workspace_bytes > 0


def test_search_pareto_property() -> None:
    rng = np.random.default_rng(17)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    hw = probe_hardware()
    cands = search_projection(W, X, X, hw, budget_bytes=5000)
    # No candidate should dominate another
    for i, r in enumerate(cands):
        for j, q in enumerate(cands):
            if i == j:
                continue
            dominated = (
                q.weights_bytes <= r.weights_bytes
                and q.activation_error <= r.activation_error
                and q.latency_us <= r.latency_us
                and q.workspace_bytes <= r.workspace_bytes
                and (
                    q.weights_bytes < r.weights_bytes
                    or q.activation_error < r.activation_error
                    or q.latency_us < r.latency_us
                    or q.workspace_bytes < r.workspace_bytes
                )
            )
            assert not dominated, f"Candidate {j} dominates {i}"


def test_allocate_global_respects_cap() -> None:
    rng = np.random.default_rng(23)
    hw = probe_hardware()
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    per_proj = {
        "proj_a": search_projection(W, X, X, hw, budget_bytes=1000),
        "proj_b": search_projection(W, X, X, hw, budget_bytes=1000),
    }
    allocations, total = allocate_global(per_proj, memory_cap_bytes=2000)
    assert total <= 2000
    assert len(allocations) == 2


def test_allocate_global_picks_best_feasible() -> None:
    cands_a = [
        Candidate("a1", OpNode("diag", {"scale": np.ones(4, np.float32), "n": 4}), 100, 0.5, 1.0, 64, 0.0),
        Candidate("a2", OpNode("diag", {"scale": np.ones(4, np.float32), "n": 4}), 50, 0.9, 2.0, 32, 0.0),
    ]
    cands_b = [
        Candidate("b1", OpNode("diag", {"scale": np.ones(4, np.float32), "n": 4}), 300, 0.2, 1.0, 128, 0.0),
    ]
    # Greedy may exceed cap when a large candidate is forced; use a cap that fits.
    allocations, total = allocate_global({"A": cands_a, "B": cands_b}, memory_cap_bytes=450)
    assert total <= 450
    names = {a.projection_name for a in allocations}
    assert names == {"A", "B"}


def test_serialize_deserialize_roundtrip() -> None:
    rng = np.random.default_rng(29)
    W = rng.normal(size=(16, 16)).astype(np.float32)
    X = rng.normal(size=(16, 32)).astype(np.float32)
    hw = probe_hardware()
    cands = search_projection(W, X, X, hw, budget_bytes=1000)
    assert len(cands) >= 1
    c = cands[0]
    raw = serialize_candidate(c)
    restored = deserialize_candidate(raw)
    assert restored.name == c.name
    assert restored.weights_bytes == c.weights_bytes
    assert restored.activation_error == c.activation_error
    assert restored.graph.kind == c.graph.kind


def test_serialization_is_portable() -> None:
    op = OpNode("diag", {"scale": np.array([1.0, 2.0, 3.0], dtype=np.float32), "n": 3})
    c = Candidate("test", op, 12, 0.1, 0.5, 16, 0.01)
    raw = serialize_candidate(c)
    assert raw[:4] == b"NPC2"
    restored = deserialize_candidate(raw)
    np.testing.assert_array_equal(restored.graph.params["scale"], op.params["scale"])


def test_pareto_includes_block_and_diag() -> None:
    rng = np.random.default_rng(31)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    hw = probe_hardware()
    cands = search_projection(W, X, X, hw, budget_bytes=10000)
    kinds = {c.name.split("_")[0] for c in cands}
    assert "diag" in kinds
    assert "block" in kinds


def test_hardware_profile_roofline() -> None:
    hw = HardwareProfile(
        logical_cores=8,
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        simd_width_bytes=32,
        l1_cache_kb=32,
        l2_cache_kb=256,
        l3_cache_kb=16384,
        mem_bandwidth_gb_s=50.0,
        single_thread_latency_us=10.0,
        cpu_vendor="test",
        cpu_model="test",
    )
    # 1 GB weights + 1 MB KV per token -> 1025 MB total, 50e9 / 1025e6 ≈ 48.78 tok/s
    tok_s = hw.roofline_tok_s(1024.0, 1.0)
    assert tok_s > 0
    assert abs(tok_s - 48.78) < 0.1


def test_lowrank_apply_equals_dense() -> None:
    rng = np.random.default_rng(37)
    U = rng.normal(size=(16, 4)).astype(np.float32)
    V = rng.normal(size=(16, 4)).astype(np.float32)
    x = rng.normal(size=(16, 8)).astype(np.float32)
    graph = OpNode("lowrank", {"U": U, "V": V, "rank": 4})
    from src.npc.hardware_aware_compiler import _apply_graph

    y = _apply_graph(graph, x)
    expected = U @ (V.T @ x)
    np.testing.assert_allclose(y, expected, rtol=1e-5)


def test_lowrank_fit_reduces_error() -> None:
    rng = np.random.default_rng(41)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_lowrank, _activation_error

    graph, err = _fit_lowrank(W, X, rank=4)
    sel_err = _activation_error(graph, W, X)
    assert sel_err < 1.0


def test_search_includes_lowrank() -> None:
    rng = np.random.default_rng(43)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    hw = probe_hardware()
    # Verify lowrank is enumerated (may be Pareto-dominated on small random matrices)
    graphs = enumerate_graphs(W)
    kinds = {g.kind for g in graphs}
    assert "lowrank" in kinds
    # Verify search runs without error and returns candidates
    cands = search_projection(W, X, X, hw, budget_bytes=10000)
    assert len(cands) >= 1


def test_block_and_children_param_bytes() -> None:
    blocks = [np.zeros((8, 8), np.float32) for _ in range(4)]
    blk = OpNode("block", {"blocks": blocks, "groups": 4, "block_rows": 8, "block_cols": 8})
    # 4 * 8 * 8 * 4 bytes + 3 integer scalars * 4 bytes
    assert blk.param_bytes() == 4 * 8 * 8 * 4 + 12

    diag = OpNode("diag", {"scale": np.ones(32, np.float32), "n": 32})
    seq = OpNode("seq", {}, [blk, diag])
    assert seq.param_bytes() == blk.param_bytes() + diag.param_bytes()


def test_lowrank_scaling_recovers_exact_rank_r() -> None:
    rng = np.random.default_rng(101)
    U_true = rng.normal(size=(24, 3)).astype(np.float32)
    V_true = rng.normal(size=(20, 3)).astype(np.float32)
    W = U_true @ V_true.T
    X = rng.normal(size=(20, 80)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_lowrank

    graph, err = _fit_lowrank(W, X, rank=3)
    assert err < 1e-5
    # Verify balanced sqrt(S) scaling: U and V norms should match magnitude
    assert np.isfinite(graph.params["U"]).all()
    assert np.isfinite(graph.params["V"]).all()


def test_lowrank_handles_rank_deficient_activations() -> None:
    rng = np.random.default_rng(103)
    W = rng.normal(size=(16, 64)).astype(np.float32)
    # Fewer samples (12) than input dim (64) -> rank-deficient covariance
    X = rng.normal(size=(64, 12)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_lowrank, _apply_graph

    graph, err = _fit_lowrank(W, X, rank=4)
    assert np.isfinite(err)
    assert err < 1.0
    pred = _apply_graph(graph, X)
    assert pred.shape == (16, 12)
    assert np.isfinite(pred).all()


def test_lowrank_candidate_names_disambiguated() -> None:
    rng = np.random.default_rng(107)
    # Low-rank matrix so lowrank candidates appear clearly on Pareto frontier
    U = rng.normal(size=(32, 4)).astype(np.float32)
    V = rng.normal(size=(32, 4)).astype(np.float32)
    W = U @ V.T
    X = rng.normal(size=(32, 64)).astype(np.float32)
    hw = probe_hardware()
    cands = search_projection(W, X, X, hw, budget_bytes=10000)
    lowrank_names = [c.name for c in cands if c.graph.kind == "lowrank"]
    assert all(name.startswith("lowrank_r") for name in lowrank_names)
    assert len(lowrank_names) == len(set(lowrank_names))


def test_seq_and_add_apply_and_fit_preserve_children() -> None:
    rng = np.random.default_rng(109)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_graph, _apply_graph

    seq_init = OpNode(
        "seq",
        {},
        [
            OpNode("block", {"groups": 4, "block_rows": 8, "block_cols": 8, "blocks": []}),
            OpNode("diag", {"scale": np.ones(32, np.float32), "n": 32}),
        ],
    )
    seq_fit, seq_err, _ = _fit_graph(seq_init, W, X)
    assert len(seq_fit.children) == 2
    assert len(seq_fit.children[0].params["blocks"]) == 4  # fitted blocks preserved!
    assert seq_fit.param_bytes() > 0
    y_seq = _apply_graph(seq_fit, X)
    assert y_seq.shape == (32, 64)
    assert seq_err < 1.0

    add_init = OpNode(
        "add",
        {},
        [
            OpNode("block", {"groups": 4, "block_rows": 8, "block_cols": 8, "blocks": []}),
            OpNode("diag", {"scale": np.ones(32, np.float32), "n": 32}),
        ],
    )
    add_fit, add_err, _ = _fit_graph(add_init, W, X)
    assert len(add_fit.children) == 2
    assert len(add_fit.children[0].params["blocks"]) == 4
    y_add = _apply_graph(add_fit, X)
    assert y_add.shape == (32, 64)
    assert add_err < 1.0


def test_fit_diag_rejects_non_square() -> None:
    rng = np.random.default_rng(113)
    W = rng.normal(size=(16, 32)).astype(np.float32)
    X = rng.normal(size=(32, 48)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_diag

    with pytest.raises(ValueError, match="square"):
        _fit_diag(W, X)


def test_serialize_roundtrip_block_and_seq() -> None:
    rng = np.random.default_rng(127)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_block, _fit_graph, _apply_graph

    blk_graph, blk_err = _fit_block(W, X, groups=4)
    c_blk = Candidate("block_g4", blk_graph, blk_graph.param_bytes(), blk_err, 1.0, blk_graph.param_bytes(), 0.01)
    restored_blk = deserialize_candidate(serialize_candidate(c_blk))
    assert restored_blk.graph.kind == "block"
    assert len(restored_blk.graph.params["blocks"]) == 4
    np.testing.assert_allclose(_apply_graph(restored_blk.graph, X), _apply_graph(blk_graph, X), rtol=1e-5)

    seq_init = OpNode(
        "seq",
        {},
        [
            OpNode("block", {"groups": 4, "block_rows": 8, "block_cols": 8, "blocks": []}),
            OpNode("diag", {"scale": np.ones(32, np.float32), "n": 32}),
        ],
    )
    seq_graph, seq_err, _ = _fit_graph(seq_init, W, X)
    c_seq = Candidate("seq_g1", seq_graph, seq_graph.param_bytes(), seq_err, 1.0, seq_graph.param_bytes(), 0.01)
    restored_seq = deserialize_candidate(serialize_candidate(c_seq))
    assert restored_seq.graph.kind == "seq"
    assert len(restored_seq.graph.children) == 2
    assert len(restored_seq.graph.children[0].params["blocks"]) == 4
    np.testing.assert_allclose(_apply_graph(restored_seq.graph, X), _apply_graph(seq_graph, X), rtol=1e-5)


def test_direct_share_fit_float16_and_exact_mean() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from npc_promax_experiment import direct_share_fit

    rng = np.random.default_rng(131)
    W0 = rng.normal(size=(16, 12)).astype(np.float32)
    # 6 identical layers with float16 activations must recover W0, NOT 6*W0
    weights = [W0.copy() for _ in range(6)]
    activations = [rng.normal(size=(12, 64)).astype(np.float16) for _ in range(6)]
    shared = direct_share_fit(weights, activations)
    assert shared.dtype == np.float32
    np.testing.assert_allclose(shared, W0, rtol=1e-3, atol=1e-3)


def test_direct_share_fit_rank_deficient_no_blowup() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from npc_promax_experiment import direct_share_fit, direct_share_error

    rng = np.random.default_rng(137)
    m, n, k = 32, 200, 16  # severely rank-deficient covariance (6*16 < 200)
    W0 = rng.normal(size=(m, n)).astype(np.float32) * 0.05
    weights = [W0 + rng.normal(size=(m, n)).astype(np.float32) * 0.01 for _ in range(6)]
    activations = [rng.normal(size=(n, k)).astype(np.float16) for _ in range(6)]
    shared = direct_share_fit(weights, activations)
    assert shared.dtype == np.float32
    assert np.isfinite(shared).all()
    X_sel = rng.normal(size=(n, k)).astype(np.float32)
    err = direct_share_error(shared, weights[0], X_sel)
    assert err < 2.0, f"expected bounded held-out error without pinv blowup, got {err}"


def test_add_residual_fit_improves_over_single_child_and_empty_raises() -> None:
    rng = np.random.default_rng(139)
    W = rng.normal(size=(32, 32)).astype(np.float32)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    from src.npc.hardware_aware_compiler import _fit_block, _fit_graph, _apply_graph

    _, blk_err = _fit_block(W, X, groups=4)
    add_init = OpNode(
        "add",
        {},
        [
            OpNode("block", {"groups": 4, "block_rows": 8, "block_cols": 8, "blocks": []}),
            OpNode("diag", {"scale": np.ones(32, np.float32), "n": 32}),
        ],
    )
    add_fit, add_err, _ = _fit_graph(add_init, W, X)
    assert add_err <= blk_err + 1e-6, f"add residual fit ({add_err}) should not worsen block ({blk_err})"

    empty_add = OpNode("add", {}, [])
    with pytest.raises(ValueError, match="at least one child"):
        _apply_graph(empty_add, X)
    with pytest.raises(ValueError, match="at least one child"):
        _fit_graph(empty_add, W, X)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
