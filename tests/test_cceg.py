"""Unit, regression, and negative tests for src/cceg/ (CCEG Gate 0)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.cceg import (
    ActivationDemandProfiler,
    BudgetController,
    BudgetControllerProtocol,
    BudgetViolationError,
    ContextGraphCompiler,
    ContextGraphCompilerProtocol,
    ExpertDemandProfilerProtocol,
    ExpertGraph,
    ExpertGraphProtocol,
    ExpertNode,
    ExpertPartitioner,
    ExpertPartitionerProtocol,
    GraphExecutor,
    GraphExecutorProtocol,
    InvalidGraphError,
    SwiGLUExpertPartition,
    dense_swiglu,
    masked_swiglu,
    validate_full_reconstruction,
)


def _make_swiglu(hidden: int = 32, inter: int = 64, seed: int = 42, dtype: torch.dtype = torch.float32):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    gate = torch.randn(inter, hidden, generator=gen, dtype=dtype) * 0.1
    up = torch.randn(inter, hidden, generator=gen, dtype=dtype) * 0.1
    down = torch.randn(hidden, inter, generator=gen, dtype=dtype) * 0.1
    x = torch.randn(2, 6, hidden, generator=gen, dtype=dtype)
    return gate, up, down, x


def test_protocol_conformance():
    gate, up, down, x = _make_swiglu()
    part = ExpertPartitioner().partition(0, gate, up, down, num_experts=8, strategy="weight_norm")
    profiler = ActivationDemandProfiler()
    budget = BudgetController(max_resident_bytes=10_000_000)
    compiler = ContextGraphCompiler({0: part}, budget_controller=budget)
    graph = compiler.compile_static(mode="B0", active_fraction=1.0)
    executor = GraphExecutor(budget_controller=budget)

    assert isinstance(ExpertPartitioner(), ExpertPartitionerProtocol)
    assert isinstance(profiler, ExpertDemandProfilerProtocol)
    assert isinstance(budget, BudgetControllerProtocol)
    assert isinstance(compiler, ContextGraphCompilerProtocol)
    assert isinstance(graph, ExpertGraphProtocol)
    assert isinstance(executor, GraphExecutorProtocol)


@pytest.mark.parametrize("strategy", ["random", "weight_norm", "activation_contrib"])
@pytest.mark.parametrize("inter,num_experts", [(64, 8), (65, 7)])
def test_exact_full_swiglu_reconstruction(strategy: str, inter: int, num_experts: int):
    gate, up, down, x = _make_swiglu(hidden=32, inter=inter, seed=7)
    profiler = ActivationDemandProfiler()
    act_scores = profiler.score_channels(x, gate, up, down) if strategy == "activation_contrib" else None

    part = ExpertPartitioner().partition(
        layer_idx=3,
        gate_weight=gate,
        up_weight=up,
        down_weight=down,
        num_experts=num_experts,
        strategy=strategy,
        activation_scores=act_scores,
        seed=11,
    )
    report = validate_full_reconstruction(gate, up, down, x, part, atol=1e-5)

    assert report.passed, f"strategy={strategy} max_abs_err={report.max_abs_err}"
    assert report.max_abs_err < 1e-5
    assert report.rel_err < 1e-5
    assert report.intermediate_size == inter
    assert report.num_experts == num_experts


def test_partition_zero_missing_or_duplicated_indices():
    gate, up, down, _ = _make_swiglu(hidden=16, inter=30, seed=1)
    part = ExpertPartitioner().partition(0, gate, up, down, num_experts=4, strategy="weight_norm")

    flat = [c for g in part.expert_indices for c in g]
    assert len(flat) == 30
    assert len(set(flat)) == 30
    assert set(flat) == set(range(30))
    assert part.total_bytes == 30 * 3 * 16 * gate.element_size()

    # Duplicate channel must raise
    with pytest.raises(ValueError, match="Duplicate"):
        SwiGLUExpertPartition(
            layer_idx=0,
            hidden_size=4,
            intermediate_size=4,
            num_experts=2,
            strategy="random",
            expert_indices=((0, 1), (1, 2)),
            bytes_per_element=4,
            expert_bytes=(96, 96),
        )

    # Missing channel must raise
    with pytest.raises(ValueError, match="missing"):
        SwiGLUExpertPartition(
            layer_idx=0,
            hidden_size=4,
            intermediate_size=4,
            num_experts=2,
            strategy="random",
            expert_indices=((0, 1), (2,)),
            bytes_per_element=4,
            expert_bytes=(96, 48),
        )


def test_shapes_and_dtypes_preserved():
    for dtype in (torch.float32, torch.bfloat16):
        gate, up, down, x = _make_swiglu(hidden=16, inter=32, seed=5, dtype=dtype)
        y_dense = dense_swiglu(x, gate, up, down)
        y_sub = masked_swiglu(x, gate, up, down, [0, 3, 5, 9])
        y_empty = masked_swiglu(x, gate, up, down, [])

        assert y_dense.shape == x.shape and y_dense.dtype == dtype
        assert y_sub.shape == x.shape and y_sub.dtype == dtype
        assert y_empty.shape == x.shape and y_empty.dtype == dtype
        assert torch.count_nonzero(y_empty) == 0


def test_deterministic_routing_and_dag_dependencies():
    layers = {}
    scores = {}
    profiler = ActivationDemandProfiler()
    partitioner = ExpertPartitioner()
    for l_idx in range(3):
        g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=100 + l_idx)
        sc = profiler.score_channels(x, g, u, d)
        layers[l_idx] = partitioner.partition(
            l_idx, g, u, d, num_experts=8, strategy="activation_contrib", activation_scores=sc
        )
        scores[l_idx] = sc

    compiler = ContextGraphCompiler(layers)
    g1 = compiler.compile_static(mode="B8", active_fraction=0.5, layer_scores=scores)
    g2 = compiler.compile_static(mode="B8", active_fraction=0.5, layer_scores=scores)
    r1 = compiler.compile_static(mode="B3", active_fraction=0.5, seed=99)
    r2 = compiler.compile_static(mode="B3", active_fraction=0.5, seed=99)

    assert g1.signature() == g2.signature()
    assert r1.signature() == r2.signature()
    assert g1.validate() == (True, [])
    assert g1.allowed_transitions == ()

    # Every node in layer > 0 depends strictly on nodes in layer - 1
    node_map = {n.node_id: n for n in g1.nodes}
    for src_id, deps in g1.dependencies.items():
        assert len(deps) > 0
        for dep_id in deps:
            assert node_map[dep_id].layer_idx < node_map[src_id].layer_idx


def test_budget_controller_enforcement():
    g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=3)
    part = ExpertPartitioner().partition(0, g, u, d, num_experts=8, strategy="weight_norm")
    half_bytes = part.total_bytes // 2

    budget = BudgetController(max_resident_bytes=half_bytes, max_active_experts_per_layer=4)
    compiler = ContextGraphCompiler({0: part}, budget_controller=budget)

    ok_graph = compiler.compile_static(mode="B3", active_fraction=0.5, seed=1)
    assert ok_graph.resident_bytes <= half_bytes

    # Over-budget graph must raise BudgetViolationError
    with pytest.raises(BudgetViolationError):
        compiler.compile_static(mode="B0", active_fraction=1.0)

    rep = budget.report()
    assert rep["admissions"] == 1
    assert rep["rejections"] == 1

    # Negative budget rejected
    with pytest.raises(ValueError):
        BudgetController(max_resident_bytes=-1)


def test_b9_transitions_reset_and_batch_isolation():
    g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=9)
    part = ExpertPartitioner().partition(0, g, u, d, num_experts=8, strategy="weight_norm")
    compiler = ContextGraphCompiler({0: part})

    seg0 = compiler.compile_segment_b9(
        {0: torch.tensor([10, 9, 8, 7, 0, 0, 0, 0], dtype=torch.float32)},
        active_fraction=0.5,
        segment_idx=0,
        source_end_pos=8,
    )
    seg1 = compiler.compile_segment_b9(
        {0: torch.tensor([0, 0, 0, 0, 7, 8, 9, 10], dtype=torch.float32)},
        active_fraction=0.5,
        segment_idx=1,
        source_end_pos=16,
    )
    assert seg0.active_experts(0) == (0, 1, 2, 3)
    assert seg1.active_experts(0) == (4, 5, 6, 7)

    executor = GraphExecutor()
    out_a0 = executor.execute_layer(0, x, g, u, d, seg0, request_id="req_a")
    out_b0 = executor.execute_layer(0, x, g, u, d, seg0, request_id="req_b")
    assert torch.allclose(out_a0, out_b0)

    changed = executor.transition("req_a", seg1)
    assert changed == 4
    assert executor.request_stats("req_a")["transitions"] == 1
    assert executor.request_stats("req_b")["transitions"] == 0
    assert executor.request_stats("req_b")["active_graph_id"] == seg0.graph_id

    # Reset req_a must not affect req_b
    executor.reset_request("req_a")
    assert executor.request_stats("req_a")["transitions"] == 0
    assert executor.request_stats("req_a")["active_graph_id"] is None
    assert executor.request_stats("req_b")["active_graph_id"] == seg0.graph_id


def test_b8_no_future_token_leakage():
    """Perturbing continuation tokens MUST NOT change the prompt-only B8 graph."""
    g, u, d, _ = _make_swiglu(hidden=16, inter=32, seed=19)
    part = ExpertPartitioner().partition(0, g, u, d, num_experts=8, strategy="weight_norm")
    profiler = ActivationDemandProfiler()
    compiler = ContextGraphCompiler({0: part})

    prompt_x = torch.randn(1, 6, 16, generator=torch.Generator().manual_seed(1))
    cont_a = torch.randn(1, 10, 16, generator=torch.Generator().manual_seed(2))
    cont_b = torch.randn(1, 10, 16, generator=torch.Generator().manual_seed(999)) * 50.0

    seq_a = torch.cat([prompt_x, cont_a], dim=1)
    seq_b = torch.cat([prompt_x, cont_b], dim=1)

    # Deployable B8 strictly consumes only the prompt prefix [:prompt_len]
    prompt_len = prompt_x.shape[1]
    scores_a = {0: profiler.score_channels(seq_a[:, :prompt_len, :], g, u, d)}
    scores_b = {0: profiler.score_channels(seq_b[:, :prompt_len, :], g, u, d)}

    graph_a = compiler.compile_prompt_b8(scores_a, active_fraction=0.5, prompt_len=prompt_len)
    graph_b = compiler.compile_prompt_b8(scores_b, active_fraction=0.5, prompt_len=prompt_len)

    assert graph_a.signature() == graph_b.signature()
    assert graph_a.active_channels(0) == graph_b.active_channels(0)
    assert graph_a.diagnostic_only is False

    # Diagnostic oracle consuming future tokens DOES differ (sanity check that perturbation matters)
    oracle_a = compiler.compile_static(
        mode="B5-Oracle", active_fraction=0.5, layer_scores={0: profiler.score_channels(seq_a, g, u, d)}
    )
    oracle_b = compiler.compile_static(
        mode="B5-Oracle", active_fraction=0.5, layer_scores={0: profiler.score_channels(seq_b, g, u, d)}
    )
    assert oracle_a.diagnostic_only is True
    assert oracle_b.diagnostic_only is True
    assert oracle_a.signature() != oracle_b.signature()


def test_safe_deterministic_fallback_on_invalid_graph():
    g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=23)
    bad_graph = ExpertGraph(
        graph_id="corrupted",
        mode="B8",
        active_fraction=0.5,
        nodes=(
            ExpertNode("L0_E0", 0, 0, (0, 1), resident_bytes=123),
            ExpertNode("L0_E1", 0, 1, (1, 2), resident_bytes=123),  # duplicate channel 1
        ),
        dependencies={"L0_E0": ("L0_E0",)},  # self-cycle
        resident_bytes=999,  # mismatch
    )
    ok, errs = bad_graph.validate()
    assert not ok
    assert len(errs) >= 2

    executor = GraphExecutor(fallback_mode="dense")
    y_fb = executor.execute_layer(0, x, g, u, d, bad_graph, request_id="r_bad")
    y_ref = dense_swiglu(x, g, u, d)
    assert torch.allclose(y_fb, y_ref)
    assert len(executor.fallback_events) == 1
    assert executor.fallback_events[0]["reason"].startswith("invalid_graph")

    # Raise mode surfaces InvalidGraphError
    executor_strict = GraphExecutor(fallback_mode="raise")
    with pytest.raises(InvalidGraphError):
        executor_strict.execute_layer(0, x, g, u, d, bad_graph, request_id="r_bad")


def test_serialization_roundtrip_and_offline_execution(tmp_path: Path):
    g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=31)
    part = ExpertPartitioner().partition(0, g, u, d, num_experts=8, strategy="weight_norm")
    compiler = ContextGraphCompiler({0: part})
    graph = compiler.compile_static(mode="B3", active_fraction=0.5, seed=7)

    out_file = tmp_path / "compiled_graph.json"
    GraphExecutor.save_graph(graph, out_file)
    loaded = GraphExecutor.load_graph(out_file)

    assert loaded.signature() == graph.signature()
    assert loaded.to_dict() == graph.to_dict()
    assert loaded.validate() == (True, [])

    executor = GraphExecutor()
    y1 = executor.execute_layer(0, x, g, u, d, graph, request_id="orig")
    y2 = executor.execute_layer(0, x, g, u, d, loaded, request_id="loaded")
    assert torch.allclose(y1, y2)


def test_concurrent_requests_budget_accounting():
    g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=41)
    part = ExpertPartitioner().partition(0, g, u, d, num_experts=8, strategy="weight_norm")
    half = part.total_bytes // 2
    comp = ContextGraphCompiler({0: part})

    g_a = comp.compile_static(
        mode="Global-Freq",
        active_fraction=0.5,
        layer_scores={0: torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32)},
    )
    g_b = comp.compile_static(
        mode="Global-Freq",
        active_fraction=0.5,
        layer_scores={0: torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float32)},
    )

    bc = BudgetController(max_resident_bytes=half)
    ex = GraphExecutor(budget_controller=bc, fallback_mode="raise")

    # Shared graph across two requests must NOT double-count resident bytes
    ex.execute_layer(0, x, g, u, d, g_a, request_id="req_a")
    ex.execute_layer(0, x, g, u, d, g_a, request_id="req_shared")
    assert bc.report()["current_resident_bytes"] == half

    # Disjoint graph on a second request exceeds combined budget and MUST be rejected
    with pytest.raises(InvalidGraphError, match="combined_resident_bytes"):
        ex.execute_layer(0, x, g, u, d, g_b, request_id="req_b")
    rep = bc.report()
    assert rep["rejections"] == 1
    assert rep["admissions"] == 2
    assert rep["current_resident_bytes"] == half

    # Resetting req_a while req_shared still holds g_a keeps resident bytes at half
    ex.reset_request("req_a")
    assert bc.report()["current_resident_bytes"] == half

    # Resetting req_shared frees g_a completely, so g_b is now admitted
    ex.reset_request("req_shared")
    assert bc.report()["current_resident_bytes"] == 0
    ex.execute_layer(0, x, g, u, d, g_b, request_id="req_b")
    assert bc.report()["current_resident_bytes"] == half


def test_validate_catches_node_deps_negative_layer_and_unflagged_oracle():
    bad = ExpertGraph(
        graph_id="bad_oracle",
        mode="B5-Oracle",
        active_fraction=0.5,
        nodes=(
            ExpertNode(
                "L0_E0",
                -1,
                0,
                (0, 1),
                resident_bytes=12,
                dependencies=("L0_E0", "MISSING"),
            ),
        ),
        dependencies={},
        resident_bytes=12,
        diagnostic_only=False,
    )
    ok, errs = bad.validate()
    assert not ok
    joined = "\n".join(errs)
    assert "diagnostic_only=True" in joined
    assert "negative layer_idx" in joined
    assert "Self-dependency" in joined
    assert "missing node" in joined


def test_execute_layer_missing_layer_triggers_fallback():
    g, u, d, x = _make_swiglu(hidden=16, inter=32, seed=43)
    part = ExpertPartitioner().partition(0, g, u, d, num_experts=8, strategy="weight_norm")
    graph = ContextGraphCompiler({0: part}).compile_static(mode="B3", active_fraction=0.5, seed=1)

    ex_raise = GraphExecutor(fallback_mode="raise")
    with pytest.raises(InvalidGraphError, match="missing_layer"):
        ex_raise.execute_layer(5, x, g, u, d, graph, request_id="r1")

    ex_dense = GraphExecutor(fallback_mode="dense")
    y_fb = ex_dense.execute_layer(5, x, g, u, d, graph, request_id="r2")
    assert torch.allclose(y_fb, dense_swiglu(x, g, u, d))
    assert len(ex_dense.fallback_events) == 1
    assert ex_dense.fallback_events[0]["reason"].startswith("missing_layer")

