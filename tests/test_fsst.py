"""Unit, regression, and negative tests for src/fsst."""

from __future__ import annotations

import math

import pytest
import torch

from src.fsst import (
    FunctionalResponseLoss,
    FunctionalResponseLossProtocol,
    LinearAttentionBaseline,
    LinearAttentionState,
    SSMState,
    SelectiveSSMTransplant,
    StateSpaceTransplant,
    breakeven_context_length,
    kv_cache_bytes_per_token,
)


def _make_models(d_model: int = 32, d_state: int = 8):
    torch.manual_seed(42)
    ssm = SelectiveSSMTransplant(d_model=d_model, d_state=d_state, d_conv=4, dt_rank=8)
    lin = LinearAttentionBaseline(d_model=d_model, d_state=d_state, num_heads=2)
    return ssm, lin


def test_protocol_conformance():
    ssm, lin = _make_models()
    loss_fn = FunctionalResponseLoss()
    assert isinstance(ssm, StateSpaceTransplant)
    assert isinstance(lin, StateSpaceTransplant)
    assert isinstance(loss_fn, FunctionalResponseLossProtocol)


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shapes_and_dtypes(model_cls, dtype):
    torch.manual_seed(7)
    kwargs = {"d_model": 32, "d_state": 8}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs).to(dtype=dtype)
    x = torch.randn(2, 11, 32, dtype=dtype)
    y, state = model.forward_sequence(x)
    assert y.shape == (2, 11, 32)
    assert y.dtype == dtype
    assert state.nbytes() == model.state_bytes(batch_size=2, dtype=dtype)

    # 2D decode_step
    y_2d, state_2d = model.decode_step(x[:, 0, :], state)
    assert y_2d.shape == (2, 32)
    assert y_2d.dtype == dtype
    assert state_2d.nbytes() == model.state_bytes(batch_size=2, dtype=dtype)

    # 3D (B, 1, D) decode_step
    y_3d, state_3d = model.decode_step(x[:, :1, :], state)
    assert y_3d.shape == (2, 1, 32)
    assert y_3d.dtype == dtype
    assert state_3d.nbytes() == model.state_bytes(batch_size=2, dtype=dtype)

    # Empty sequence T=0
    y_empty, state_empty = model.forward_sequence(x[:, :0, :])
    assert y_empty.shape == (2, 0, 32)
    assert y_empty.dtype == dtype
    assert state_empty.nbytes() == model.state_bytes(batch_size=2, dtype=dtype)


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_strict_causality(model_cls):
    torch.manual_seed(11)
    kwargs = {"d_model": 24, "d_state": 6}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    model.eval()
    x1 = torch.randn(2, 16, 24)
    x2 = x1.clone()
    cutoff = 7
    x2[:, cutoff:, :] = torch.randn_like(x2[:, cutoff:, :]) * 5.0

    with torch.no_grad():
        y1, _ = model.forward_sequence(x1)
        y2, _ = model.forward_sequence(x2)

    assert torch.allclose(y1[:, :cutoff, :], y2[:, :cutoff, :], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(y1[:, cutoff:, :], y2[:, cutoff:, :], atol=1e-4)


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_prefill_vs_incremental_decode_agreement(model_cls):
    torch.manual_seed(19)
    kwargs = {"d_model": 32, "d_state": 8}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    model.eval()
    x = torch.randn(2, 17, 32)

    with torch.no_grad():
        # Full prefill
        y_full, state_full = model.forward_sequence(x)

        # Pure token-by-token decode from zero state
        state_dec = model.init_state(2, device=x.device, dtype=x.dtype)
        dec_outs = []
        for t in range(x.shape[1]):
            yt, state_dec = model.decode_step(x[:, t, :], state_dec)
            dec_outs.append(yt)
        y_dec = torch.stack(dec_outs, dim=1)

        # Chunked prefill (first 9 tokens) + incremental decode (remaining 8)
        y_p1, state_p1 = model.forward_sequence(x[:, :9, :])
        chunk_outs = [y_p1]
        st = state_p1
        for t in range(9, x.shape[1]):
            yt, st = model.decode_step(x[:, t : t + 1, :], st)
            chunk_outs.append(yt)
        y_chunk = torch.cat(chunk_outs, dim=1)

    assert torch.allclose(y_full, y_dec, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_full, y_chunk, atol=1e-5, rtol=1e-5)
    if model_cls is SelectiveSSMTransplant:
        assert torch.allclose(state_full.ssm_state, state_dec.ssm_state, atol=1e-5, rtol=1e-5)
        assert torch.allclose(state_full.conv_state, state_dec.conv_state, atol=1e-5, rtol=1e-5)
        assert torch.allclose(state_full.ssm_state, st.ssm_state, atol=1e-5, rtol=1e-5)
    else:
        assert torch.allclose(state_full.kv_state, state_dec.kv_state, atol=1e-5, rtol=1e-5)
        assert torch.allclose(state_full.k_sum, state_dec.k_sum, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_deterministic_init_reset_and_no_cross_request_leakage(model_cls):
    torch.manual_seed(23)
    kwargs = {"d_model": 24, "d_state": 6}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    model.eval()
    req_a = torch.randn(1, 10, 24) * 3.0
    req_b = torch.randn(1, 8, 24)

    with torch.no_grad():
        s0_a = model.init_state(1)
        s0_b = model.init_state(1)
        if isinstance(s0_a, SSMState):
            assert torch.equal(s0_a.ssm_state, s0_b.ssm_state)
            assert torch.equal(s0_a.conv_state, s0_b.conv_state)
        else:
            assert torch.equal(s0_a.kv_state, s0_b.kv_state)
            assert torch.equal(s0_a.k_sum, s0_b.k_sum)

        # Baseline run for request B
        y_b_clean, _ = model.forward_sequence(req_b)
        # Process request A, reset, then process request B
        _, _ = model.forward_sequence(req_a)
        model.reset()
        y_b_after_a, _ = model.forward_sequence(req_b)

    assert torch.equal(y_b_clean, y_b_after_a)


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_batch_isolation(model_cls):
    torch.manual_seed(29)
    kwargs = {"d_model": 24, "d_state": 8}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    model.eval()
    x1 = torch.randn(2, 12, 24)
    x2 = x1.clone()
    x2[0] = torch.randn_like(x2[0]) * 10.0

    with torch.no_grad():
        y1, _ = model.forward_sequence(x1)
        y2, _ = model.forward_sequence(x2)

    assert torch.allclose(y1[1], y2[1], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y1[0], y2[0], atol=1e-4)


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_long_sequence_stability_and_bounded_state(model_cls):
    torch.manual_seed(31)
    kwargs = {"d_model": 32, "d_state": 16}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    model.eval()
    x = torch.randn(1, 320, 32)

    with torch.no_grad():
        if isinstance(model, SelectiveSSMTransplant):
            y, state, stats = model.forward_sequence_with_stats(x)
            assert 0.0 < float(stats["max_a"].item()) < 1.0
            assert float(stats["state_rms"].item()) < 100.0
            assert torch.isfinite(state.ssm_state).all()
            assert torch.isfinite(state.conv_state).all()
        else:
            y, state = model.forward_sequence(x)
            assert torch.isfinite(state.kv_state).all()
            assert torch.isfinite(state.k_sum).all()

    assert torch.isfinite(y).all()
    assert state.nbytes() == model.state_bytes(batch_size=1, dtype=torch.float32)

    # Confirm state size does not grow with sequence length
    with torch.no_grad():
        _, state_short = model.forward_sequence(x[:, :8, :])
    assert state_short.nbytes() == state.nbytes()


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_invalid_inputs_and_nan_inf_guards(model_cls):
    kwargs = {"d_model": 16, "d_state": 4}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    x_nan = torch.randn(1, 4, 16)
    x_nan[0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        model.forward_sequence(x_nan)

    x_inf = torch.randn(1, 4, 16)
    x_inf[0, 0, 2] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        model.decode_step(x_inf[:, 0, :], model.init_state(1))

    bad_state = model.init_state(1)
    if isinstance(bad_state, SSMState):
        corrupted = SSMState(
            ssm_state=torch.full_like(bad_state.ssm_state, float("nan")),
            conv_state=bad_state.conv_state,
        )
    else:
        corrupted = LinearAttentionState(
            kv_state=torch.full_like(bad_state.kv_state, float("inf")),
            k_sum=bad_state.k_sum,
        )
    with pytest.raises(ValueError, match="Non-finite"):
        model.decode_step(torch.randn(1, 16), corrupted)

    # Wrong batch size in state
    wrong_batch_state = model.init_state(2)
    with pytest.raises(ValueError, match="Invalid"):
        model.decode_step(torch.randn(1, 16), wrong_batch_state)

    # Wrong input dim
    with pytest.raises(ValueError, match="Expected 3D"):
        model.forward_sequence(torch.randn(1, 16))
    with pytest.raises(ValueError, match="Expected last dim"):
        model.forward_sequence(torch.randn(1, 4, 15))


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_serialization_round_trip_and_byte_accounting(model_cls):
    torch.manual_seed(37)
    kwargs = {"d_model": 32, "d_state": 8}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs)
    model.eval()
    raw = model.serialize_bytes()
    assert len(raw) == model.serialized_bytes()
    assert raw[:4] == b"FSST"

    restored = model_cls.from_serialized_bytes(raw)
    restored.eval()
    assert restored.parameter_count() == model.parameter_count()
    assert restored.serialized_bytes() == model.serialized_bytes()

    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        y1, _ = model.forward_sequence(x)
        y2, _ = restored.forward_sequence(x)
    assert torch.equal(y1, y2)

    # Corrupted magic must fail closed
    with pytest.raises(ValueError, match="magic"):
        model_cls.from_serialized_bytes(b"NOPE" + raw[4:])


@pytest.mark.parametrize("model_cls", [SelectiveSSMTransplant, LinearAttentionBaseline])
def test_bfloat16_serialization_preserves_dtype_and_bytes(model_cls):
    torch.manual_seed(41)
    kwargs = {"d_model": 32, "d_state": 8}
    if model_cls is SelectiveSSMTransplant:
        kwargs["d_conv"] = 4
    else:
        kwargs["num_heads"] = 2

    model = model_cls(**kwargs).to(dtype=torch.bfloat16)
    model.eval()
    raw = model.serialize_bytes()
    restored = model_cls.from_serialized_bytes(raw)
    restored.eval()

    assert restored.serialized_bytes() == len(raw)
    for (k1, p1), (k2, p2) in zip(model.state_dict().items(), restored.state_dict().items()):
        assert k1 == k2
        assert p2.dtype == torch.bfloat16
        assert torch.equal(p1, p2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ssm_strict_unit_stability_bounds_across_dtypes(dtype):
    torch.manual_seed(43)
    ssm = SelectiveSSMTransplant(d_model=32, d_state=8, d_conv=4).to(dtype=dtype)
    ssm.eval()
    with torch.no_grad():
        ssm.dt_proj.bias.fill_(-10.0)
        x = torch.randn(1, 16, 32, dtype=dtype)
        _, _, stats = ssm.forward_sequence_with_stats(x)
        max_a = float(stats["max_a"].item())
        assert 0.0 < max_a < 1.0, f"Expected max_a strictly in (0, 1) for {dtype}, got {max_a}"


def test_kv_cache_and_breakeven_math_matches_plan():
    # Qwen2.5-0.5B: H_kv=2, head_dim=64, FP32 -> 1024 B/tok
    kv_05b = kv_cache_bytes_per_token(num_kv_heads=2, head_dim=64, dtype=torch.float32)
    assert kv_05b == 1024
    ssm_05b = SelectiveSSMTransplant(d_model=896, d_state=16, d_conv=4)
    state_05b = ssm_05b.state_bytes(batch_size=1, dtype=torch.float32)
    assert state_05b == (896 * 16 + 896 * 4) * 4  # 71,680 B
    assert math.isclose(breakeven_context_length(state_05b, kv_05b), 70.0)

    # Qwen2.5-32B: H_kv=8, head_dim=128, BF16 -> 4096 B/tok
    kv_32b = kv_cache_bytes_per_token(num_kv_heads=8, head_dim=128, dtype=torch.bfloat16)
    assert kv_32b == 4096
    state_32b = (5120 * 64 + 5120 * 4) * 2  # 696,320 B
    assert math.isclose(breakeven_context_length(state_32b, kv_32b), 170.0)


def test_functional_response_loss_components_and_guards():
    loss_fn = FunctionalResponseLoss(
        w_output=1.0,
        w_response_cont=0.5,
        w_response_disc=0.25,
        w_logits=0.1,
        w_stability=0.2,
        target_max_a=0.99,
        state_norm_cap=1.0,
    )
    out_t = torch.randn(2, 5, 8)
    out_s = out_t + 0.1
    dc_t = torch.randn(2, 5, 8)
    dc_s = dc_t + 0.2
    dd_t = torch.randn(2, 5, 8)
    dd_s = dd_t + 0.4
    logits_t = torch.randn(2, 5, 16)
    logits_s = logits_t.clone()
    a = torch.full((2, 5, 8), 0.995)
    s = torch.full((2, 8, 4), 2.0)

    bd = loss_fn.compute(
        student_out=out_s,
        teacher_out=out_t,
        student_delta_cont=dc_s,
        teacher_delta_cont=dc_t,
        student_delta_disc=dd_s,
        teacher_delta_disc=dd_t,
        student_logits=logits_s,
        teacher_logits=logits_t,
        transition_a=a,
        recurrent_state=s,
    )
    vals = bd.as_float_dict()
    assert math.isclose(vals["output_mse"], 0.01, rel_tol=1e-4)
    assert math.isclose(vals["response_cont_mse"], 0.04, rel_tol=1e-4)
    assert math.isclose(vals["response_disc_mse"], 0.16, rel_tol=1e-4)
    assert vals["logits_kl"] < 1e-6
    assert vals["stability_penalty"] > 0.0
    assert math.isclose(
        vals["total"],
        1.0 * vals["output_mse"]
        + 0.5 * vals["response_cont_mse"]
        + 0.25 * vals["response_disc_mse"]
        + 0.1 * vals["logits_kl"]
        + 0.2 * vals["stability_penalty"],
        rel_tol=1e-5,
    )

    # Unpaired argument raises ValueError
    with pytest.raises(ValueError, match="together"):
        loss_fn.compute(student_out=out_s)

    # NaN input raises ValueError
    bad = out_t.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        loss_fn.compute(student_out=out_s, teacher_out=bad)
