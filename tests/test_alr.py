"""Comprehensive regression and negative tests for ALR Gate 0."""

from __future__ import annotations

import copy
import socket

import pytest
import torch
import torch.nn as nn

from src.alr import (
    ALRConfig,
    ALRDimensionAdapter,
    ALRALayerTied,
    ALRLoRARelaxed,
    ALRPhaseConditioned,
    ALRStateConditioned,
    FixedIterationController,
    GatedStateTransition,
    IterationController,
    LossWeights,
    RecurrentCore,
    ResourceProfiler,
    StateTransition,
    SystemResourceProfiler,
    compute_alr_loss,
    count_parameters,
    estimate_jacobian_spectral_norm,
    estimate_macs_per_token,
    hidden_norm_growth,
    match_extra_param_budget,
    restore_module_state,
    serialize_module_state,
    serialized_state_dict_bytes,
    tensor_storage_bytes,
    trajectory_metrics,
)


class _TinyResidualBlock(nn.Module):
    """Deterministic small residual block R_phi for unit tests."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_size * 2, hidden_size)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


def _build_variants(
    hidden_size: int = 64,
    num_iterations: int = 4,
    max_iterations: int = 8,
    state_dim: int = 8,
    phase_dim: int = 8,
    persist_state: bool = False,
) -> dict[str, nn.Module]:
    torch.manual_seed(0)
    base_block = _TinyResidualBlock(hidden_size)
    cfg = ALRConfig(
        hidden_size=hidden_size,
        num_iterations=num_iterations,
        max_iterations=max_iterations,
        state_dim=state_dim,
        phase_dim=phase_dim,
        persist_state=persist_state,
    )
    return {
        "B4": ALRALayerTied(copy.deepcopy(base_block), cfg),
        "B5": ALRLoRARelaxed(copy.deepcopy(base_block), cfg),
        "B6": ALRPhaseConditioned(copy.deepcopy(base_block), cfg),
        "B7": ALRStateConditioned(copy.deepcopy(base_block), cfg),
    }


def test_protocols_conformance() -> None:
    variants = _build_variants()
    for name, mod in variants.items():
        assert isinstance(mod, RecurrentCore), f"{name} must implement RecurrentCore"
    trans = GatedStateTransition(hidden_size=64, state_dim=8, phase_dim=8)
    assert isinstance(trans, StateTransition)
    ctrl = FixedIterationController(num_iterations=4, max_iterations=8)
    assert isinstance(ctrl, IterationController)
    prof = SystemResourceProfiler()
    assert isinstance(prof, ResourceProfiler)
    mem = prof.measure_system_memory()
    assert mem["rss_mb"] > 0.0
    io_stats = prof.measure_storage_io()
    assert "read_bytes" in io_stats
    assert prof.measure_latency() >= 0.0


@pytest.mark.parametrize("shape", [(2, 64), (2, 5, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shapes_and_dtypes_all_variants(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4, state_dim=8, phase_dim=8)
    x = torch.randn(*shape, dtype=dtype)
    for name, mod in variants.items():
        mod = mod.to(dtype=dtype)
        out, traj_h, traj_s = mod.forward_trajectory(x)
        assert out.shape == shape, f"{name} shape mismatch"
        assert out.dtype == dtype, f"{name} dtype mismatch"
        assert len(traj_h) == 4
        if name == "B7":
            assert len(traj_s) == 4
            assert traj_s[-1].shape == (*shape[:-1], 8)
            assert traj_s[-1].dtype == dtype
        else:
            assert len(traj_s) == 0


def test_deterministic_state_initialization() -> None:
    trans = GatedStateTransition(hidden_size=64, state_dim=8, phase_dim=8)
    s1 = trans.initialize(3, device="cpu", dtype=torch.float32, seq_len=4)
    s2 = trans.initialize(3, device="cpu", dtype=torch.float32, seq_len=4)
    assert torch.equal(s1, s2)
    assert torch.count_nonzero(s1) == 0
    assert s1.shape == (3, 4, 8)


def test_reset_and_zero_cross_request_leakage() -> None:
    # Category B (persist_state=True): must leak only if NOT reset, and match fresh after reset()
    torch.manual_seed(123)
    block = _TinyResidualBlock(64)
    cfg = ALRConfig(hidden_size=64, num_iterations=4, state_dim=8, phase_dim=8, persist_state=True)
    mod = ALRStateConditioned(block, cfg)
    with torch.no_grad():
        nn.init.normal_(mod.state_inject.weight, mean=0.0, std=0.05)

    assert mod.memory_category == "cross_token_B"
    req_a = torch.randn(1, 3, 64)
    req_b = torch.randn(1, 3, 64)

    # Fresh run on req_b
    mod.reset()
    out_b_fresh = mod(req_b)

    # Run req_a, then req_b WITHOUT reset -> persistent state differs
    mod.reset()
    _ = mod(req_a)
    out_b_leaked = mod(req_b)
    assert not torch.allclose(out_b_fresh, out_b_leaked, atol=1e-7)

    # Run req_a, then reset(), then req_b -> MUST be bit-exact with fresh
    mod.reset()
    _ = mod(req_a)
    mod.reset()
    out_b_after_reset = mod(req_b)
    assert torch.equal(out_b_fresh, out_b_after_reset)

    # Category A (persist_state=False): no cross-request leakage even without reset()
    cfg_a = ALRConfig(hidden_size=64, num_iterations=4, state_dim=8, phase_dim=8, persist_state=False)
    mod_a = ALRStateConditioned(copy.deepcopy(block), cfg_a)
    with torch.no_grad():
        nn.init.normal_(mod_a.state_inject.weight, mean=0.0, std=0.05)
    assert mod_a.memory_category == "within_token_A"
    out_1 = mod_a(req_b)
    _ = mod_a(req_a)
    out_2 = mod_a(req_b)
    assert torch.equal(out_1, out_2)


def test_batch_isolation() -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4, state_dim=8, phase_dim=8)
    x = torch.randn(2, 4, 64)
    x_perturbed = x.clone()
    x_perturbed[0] = x_perturbed[0] + 10.0 * torch.randn_like(x_perturbed[0])

    for name, mod in variants.items():
        if name == "B7":
            with torch.no_grad():
                nn.init.normal_(mod.state_inject.weight, mean=0.0, std=0.05)
        out1, _, s1 = mod.forward_trajectory(x)
        out2, _, s2 = mod.forward_trajectory(x_perturbed)
        assert torch.allclose(out1[1], out2[1], atol=1e-6), f"{name} batch leakage detected"
        if name == "B7":
            assert torch.allclose(s1[-1][1], s2[-1][1], atol=1e-6)


def test_max_iterations_enforcement() -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4, max_iterations=6)
    x = torch.randn(2, 3, 64)
    for name, mod in variants.items():
        with pytest.raises(ValueError, match="exceeds max_iterations"):
            mod.forward_trajectory(x, num_iterations=7)
        with pytest.raises(ValueError, match="out of bounds"):
            mod.step(x, None, iteration=6)

    ctrl = FixedIterationController(num_iterations=4, max_iterations=5)
    assert ctrl.maximum_iterations() == 5
    assert ctrl.should_continue(x, None, 0) is True
    assert ctrl.should_continue(x, None, 3) is True
    assert ctrl.should_continue(x, None, 4) is False
    assert ctrl.should_continue(x, None, 5) is False


def test_reproducible_greedy_output() -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4)
    x = torch.randn(2, 4, 64)
    for name, mod in variants.items():
        mod.eval()
        with torch.no_grad():
            y1 = mod(x)
            y2 = mod(x)
        assert torch.equal(y1, y2), f"{name} output not reproducible"


def test_numerical_stability_long_horizon() -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4, max_iterations=24)
    x = torch.randn(2, 4, 64)
    for name, mod in variants.items():
        mod.eval()
        with torch.no_grad():
            out, traj_h, traj_s = mod.forward_trajectory(x, num_iterations=20)
        assert torch.isfinite(out).all(), f"{name} produced non-finite output"
        growth = hidden_norm_growth(traj_h)
        assert growth["growth_ratio"] < 10.0, f"{name} norm blew up: {growth}"
        for st in traj_s:
            assert torch.isfinite(st).all()


def test_invalid_nan_inf_handling() -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4)
    x_nan = torch.randn(2, 3, 64)
    x_nan[0, 1, 2] = float("nan")
    x_inf = torch.randn(2, 3, 64)
    x_inf[1, 0, 0] = float("inf")

    for name, mod in variants.items():
        with pytest.raises(FloatingPointError, match="Non-finite"):
            mod.forward_trajectory(x_nan)
        with pytest.raises(FloatingPointError, match="Non-finite"):
            mod.forward_trajectory(x_inf)

    # Invalid state passed into B7
    b7 = variants["B7"]
    s_bad = torch.zeros(2, 3, 8)
    s_bad[0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="Non-finite"):
        b7.forward_trajectory(torch.randn(2, 3, 64), state=s_bad)


def test_serialization_roundtrip_and_byte_accounting() -> None:
    variants = _build_variants(hidden_size=64, num_iterations=4, state_dim=8, phase_dim=8)
    x = torch.randn(2, 3, 64)
    for name, mod in variants.items():
        raw_bytes = tensor_storage_bytes(mod)
        ser_bytes = serialized_state_dict_bytes(mod)
        assert raw_bytes > 0
        assert ser_bytes >= raw_bytes

        blob = serialize_module_state(mod)
        blob2 = serialize_module_state(mod)
        assert len(blob) == ser_bytes
        assert blob == blob2, f"{name} serialization is not byte-for-byte deterministic"

        # Perturb weights then restore
        ref_out = mod(x).detach()
        with torch.no_grad():
            for p in mod.parameters():
                p.add_(1.0)
        assert not torch.allclose(ref_out, mod(x).detach())

        restore_module_state(mod, blob, strict=True)
        assert torch.equal(ref_out, mod(x).detach()), f"{name} restore mismatch"


def test_parameter_budget_matching_qwen_shape() -> None:
    # Check tight matching at Qwen2.5-0.5B hidden_size=896, T=4, d_s=16, d_p=16
    budget = match_extra_param_budget(hidden_size=896, num_iterations=4, state_dim=16, phase_dim=16)
    target = budget["target_b7_extra_params"]
    b5 = budget["b5_extra_params"]
    b6 = budget["b6_extra_params"]

    rel_b5 = abs(b5 - target) / target
    rel_b6 = abs(b6 - target) / target
    assert rel_b5 < 0.05, f"B5 param mismatch too large: {b5} vs {target} ({rel_b5:.2%})"
    assert rel_b6 < 0.05, f"B6 param mismatch too large: {b6} vs {target} ({rel_b6:.2%})"

    # Instantiate real wrappers with dummy block and verify measured parameter counts
    dummy = nn.Identity()
    cfg = ALRConfig(hidden_size=896, num_iterations=4, state_dim=16, phase_dim=16)
    m4 = ALRALayerTied(dummy, cfg)
    m5 = ALRLoRARelaxed(dummy, cfg)
    m6 = ALRPhaseConditioned(dummy, cfg)
    m7 = ALRStateConditioned(dummy, cfg)

    assert m4.extra_parameter_count() == 0
    assert m5.extra_parameter_count() == b5
    assert m6.extra_parameter_count() == b6
    assert m7.extra_parameter_count() == target
    assert m7.state_bytes(batch_size=1, seq_len=16, dtype=torch.float32) == 1 * 16 * 16 * 4

    macs_b7 = estimate_macs_per_token("B7", hidden_size=896, num_iterations=4, state_dim=16, phase_dim=16)
    macs_b4 = estimate_macs_per_token("B4", hidden_size=896, num_iterations=4)
    assert macs_b7["extra_macs_per_token"] > macs_b4["extra_macs_per_token"] == 0


def test_offline_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny_network(*args, **kwargs):
        raise AssertionError("Network access is forbidden during offline ALR execution")

    monkeypatch.setattr(socket, "create_connection", _deny_network)
    variants = _build_variants(hidden_size=64, num_iterations=4)
    x = torch.randn(1, 4, 64)
    for mod in variants.values():
        out = mod(x)
        assert torch.isfinite(out).all()


def test_losses_and_diagnostics() -> None:
    traj_s = [torch.randn(2, 4, 16, requires_grad=True) for _ in range(4)]
    traj_t = [torch.randn(2, 4, 16) for _ in range(4)]
    adapter = ALRDimensionAdapter(16, 16)
    assert adapter.extra_params() == 256
    assert adapter.storage_bytes() == 256 * 4

    loss = compute_alr_loss(
        student_hidden_traj=traj_s,
        teacher_hidden_traj=traj_t,
        weights=LossWeights(lambda_logits=0.5, lambda_hidden=1.0, lambda_transition=0.5, lambda_stability=1e-2),
        student_logits=torch.randn(2, 10),
        teacher_logits=torch.randn(2, 10),
        adapter=adapter,
    )
    assert torch.isfinite(loss.total)
    loss.total.backward()
    d = loss.as_float_dict()
    assert set(d.keys()) == {"total", "logits", "hidden", "transition", "task", "stability"}

    metrics = trajectory_metrics([h.detach() for h in traj_s], traj_t)
    assert "final_mse" in metrics and "final_cosine" in metrics

    # Linear map with known spectral norm 2.0
    sigma = estimate_jacobian_spectral_norm(lambda z: 2.0 * z, torch.randn(1, 8), num_power_iters=6)
    assert 1.8 <= sigma <= 2.2


def test_persistent_state_rank_and_dtype_change() -> None:
    cfg = ALRConfig(hidden_size=16, num_iterations=2, state_dim=4, phase_dim=4, persist_state=True)
    mod = ALRStateConditioned(_TinyResidualBlock(16), cfg)

    out_3d = mod(torch.randn(2, 3, 16, dtype=torch.float32))
    assert out_3d.shape == (2, 3, 16)

    # Switching from 3D [B, L, H] to 2D [B, H] must re-initialize state cleanly
    out_2d = mod(torch.randn(2, 16, dtype=torch.float32))
    assert out_2d.shape == (2, 16)

    # Switching dtype while persistent state exists must re-initialize cleanly
    mod_bf16 = mod.to(dtype=torch.bfloat16)
    out_bf16 = mod_bf16(torch.randn(2, 3, 16, dtype=torch.bfloat16))
    assert out_bf16.shape == (2, 3, 16)
    assert out_bf16.dtype == torch.bfloat16


def test_compute_alr_loss_3d_logits_per_token_kl() -> None:
    traj_s = [torch.randn(2, 10, 16)]
    traj_t = [torch.randn(2, 10, 16)]
    sl = torch.randn(2, 10, 50)
    tl = torch.randn(2, 10, 50)
    w = LossWeights(lambda_logits=1.0, lambda_hidden=0.0, lambda_transition=0.0, lambda_stability=0.0)
    loss_3d = compute_alr_loss(
        student_hidden_traj=traj_s, teacher_hidden_traj=traj_t, student_logits=sl, teacher_logits=tl, weights=w
    )
    loss_2d = compute_alr_loss(
        student_hidden_traj=traj_s,
        teacher_hidden_traj=traj_t,
        student_logits=sl.reshape(-1, 50),
        teacher_logits=tl.reshape(-1, 50),
        weights=w,
    )
    assert torch.allclose(loss_3d.logits, loss_2d.logits, atol=1e-6)

    with pytest.raises(ValueError, match="Logits shape mismatch"):
        compute_alr_loss(
            student_hidden_traj=traj_s,
            teacher_hidden_traj=traj_t,
            student_logits=sl,
            teacher_logits=torch.randn(2, 10, 49),
            weights=w,
        )
