"""Comprehensive unit, mathematical-invariance, and regression tests for src.amcc."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

from src.amcc import (
    ActivationProfiler,
    CoordinateBasis,
    CoordinateSelector,
    NativeBlockConverter,
    SensitivityEstimator,
    count_module_tensor_bytes,
)


def _make_tiny_qwen2_layer(
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    seed: int = 42,
) -> tuple[Qwen2DecoderLayer, Qwen2RotaryEmbedding, Qwen2Config]:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_theta=10000.0,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    layer = Qwen2DecoderLayer(config, layer_idx=0).to(torch.float32).eval()
    rotary = Qwen2RotaryEmbedding(config=config).to(torch.float32).eval()
    # Non-trivial gamma values so RMSNorm folding is genuinely tested
    with torch.no_grad():
        layer.input_layernorm.weight.copy_(torch.linspace(0.5, 1.8, hidden_size))
        layer.post_attention_layernorm.weight.copy_(torch.linspace(1.7, 0.4, hidden_size))
    return layer, rotary, config


def test_full_width_identity_conversion_equivalence() -> None:
    layer, rotary, cfg = _make_tiny_qwen2_layer(seed=7)
    x = torch.randn(2, 6, cfg.hidden_size, dtype=torch.float32)
    pos_ids = torch.arange(6).unsqueeze(0).expand(2, 6)
    pos_emb = rotary(x, pos_ids)

    basis = CoordinateSelector.identity(cfg.hidden_size)
    group, report = NativeBlockConverter.convert_group(
        [layer], basis, layer_indices=[0], dtype=torch.float32
    )

    with torch.no_grad():
        ref_out = layer(x, position_ids=pos_ids, position_embeddings=pos_emb)
        got_out = group(x, position_ids=pos_ids, position_embeddings=pos_emb)

    max_err = (ref_out - got_out).abs().max().item()
    assert max_err < 1e-5, f"Identity RMSNorm-folded mismatch: max_err={max_err}"
    assert report.width == cfg.hidden_size
    assert report.input_dim == cfg.hidden_size


def test_full_width_orthogonal_rotation_equivalence() -> None:
    """At r=d, ANY orthogonal Q commutes with UnitRMSNorm, RoPE, GQA, and SwiGLU."""
    layer, rotary, cfg = _make_tiny_qwen2_layer(seed=11)
    x = torch.randn(2, 8, cfg.hidden_size, dtype=torch.float32)
    pos_ids = torch.arange(8).unsqueeze(0).expand(2, 8)
    pos_emb = rotary(x, pos_ids)

    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, cfg.hidden_size, seed=123)
    assert basis.orthogonality_error() < 1e-5

    group, _ = NativeBlockConverter.convert_group(
        [layer], basis, layer_indices=[0], dtype=torch.float32
    )

    with torch.no_grad():
        ref_out = layer(x, position_ids=pos_ids, position_embeddings=pos_emb)
        got_out = group(x, position_ids=pos_ids, position_embeddings=pos_emb)

    max_err = (ref_out - got_out).abs().max().item()
    assert max_err < 1e-4, f"Full-width orthogonal rotation mismatch: max_err={max_err}"


def test_rectangular_projection_correctness() -> None:
    layer, _, cfg = _make_tiny_qwen2_layer(seed=19)
    r = cfg.hidden_size // 2
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, r, seed=5)
    assert basis.orthogonality_error() < 1e-5

    narrow = NativeBlockConverter.convert_layer(layer, basis, dtype=torch.float32)
    e = basis.encoder.to(torch.float32)
    d_mat = basis.decoder.to(torch.float32)

    expected_q = (layer.self_attn.q_proj.weight * layer.input_layernorm.weight.unsqueeze(0)) @ d_mat
    expected_o = e @ layer.self_attn.o_proj.weight
    expected_down = e @ layer.mlp.down_proj.weight

    assert narrow.self_attn.q_proj.weight.shape == (layer.self_attn.q_proj.out_features, r)
    assert narrow.self_attn.o_proj.weight.shape == (r, layer.self_attn.o_proj.in_features)
    assert narrow.mlp.gate_proj.weight.shape == (layer.mlp.gate_proj.out_features, r)
    assert narrow.mlp.down_proj.weight.shape == (r, layer.mlp.down_proj.in_features)

    assert torch.allclose(narrow.self_attn.q_proj.weight, expected_q, atol=1e-5)
    assert torch.allclose(narrow.self_attn.o_proj.weight, expected_o, atol=1e-5)
    assert torch.allclose(narrow.mlp.down_proj.weight, expected_down, atol=1e-5)


def test_hutchinson_vjp_matches_exact_jacobian_reference() -> None:
    torch.manual_seed(99)
    d, m_out = 8, 6
    lin = nn.Linear(d, m_out, bias=False)
    x = torch.randn(3, d, dtype=torch.float32)

    def fn(inp: torch.Tensor) -> torch.Tensor:
        return torch.tanh(lin(inp))

    exact_s, exact_diag = SensitivityEstimator.exact_jacobian_reference(fn, x)
    sketch = SensitivityEstimator.estimate_module_sensitivity(fn, x, num_probes=256, seed=0)

    assert sketch.matrix is not None
    rel_diag_err = (sketch.diagonal - exact_diag).norm() / exact_diag.norm()
    rel_mat_err = (sketch.matrix - exact_s).norm() / exact_s.norm()
    assert rel_diag_err < 0.25, f"Hutchinson diagonal error too high: {rel_diag_err}"
    assert rel_mat_err < 0.30, f"Hutchinson matrix error too high: {rel_mat_err}"

    # Refusal guard for large outputs
    with pytest.raises(ValueError, match="refuses output"):
        SensitivityEstimator.exact_jacobian_reference(
            lambda z: z, torch.randn(10, 10), max_output_elems=16
        )


def test_activation_profiler_bounded_batch_and_validation() -> None:
    torch.manual_seed(3)
    x = torch.randn(20, 12, dtype=torch.float32)

    p_full = ActivationProfiler(12, centered=False)
    p_full.update(x)

    p_chunk = ActivationProfiler(12, centered=False)
    for start in range(0, 20, 4):
        p_chunk.update(x[start : start + 4])

    assert p_full.num_tokens == p_chunk.num_tokens == 20
    assert torch.allclose(p_full.covariance(), p_chunk.covariance(), atol=1e-5)

    p_cent = ActivationProfiler(12, centered=True)
    p_cent.update(x)
    expected_cent = torch.cov(x.t(), correction=0)
    assert torch.allclose(p_cent.covariance(), expected_cent, atol=1e-5)

    with pytest.raises(ValueError, match="non-finite"):
        p_bad = ActivationProfiler(4)
        p_bad.update(torch.tensor([[1.0, float("nan"), 0.0, 0.0]]))


def test_invalid_dimensions_and_methods_rejected() -> None:
    sigma = torch.eye(8)
    with pytest.raises(ValueError):
        CoordinateSelector.random_orthogonal(8, 0)
    with pytest.raises(ValueError):
        CoordinateSelector.random_orthogonal(8, 9)
    with pytest.raises(ValueError):
        CoordinateSelector.pca_slicegpt(torch.eye(8)[:, :6], 4)
    with pytest.raises(ValueError):
        CoordinateSelector.fit_basis("identity", sigma, 4)
    with pytest.raises(ValueError):
        CoordinateSelector.fit_basis("B5", sigma, 4, s_diag=None)
    with pytest.raises(ValueError):
        CoordinateSelector.fit_basis("unknown_method", sigma, 4)
    with pytest.raises(ValueError):
        CoordinateBasis(torch.eye(4), "bad", input_dim=4, width=2)


def test_random_and_shuffled_controls_deterministic() -> None:
    torch.manual_seed(55)
    a = torch.randn(32, 16)
    sigma = a.t() @ a / 32.0
    s_diag = torch.linspace(0.01, 10.0, 16)

    b1_a = CoordinateSelector.fit_basis("B1", sigma, 8, seed=42)
    b1_b = CoordinateSelector.fit_basis("B1", sigma, 8, seed=42)
    b1_c = CoordinateSelector.fit_basis("B1", sigma, 8, seed=43)
    assert torch.equal(b1_a.encoder, b1_b.encoder)
    assert not torch.equal(b1_a.encoder, b1_c.encoder)

    b5 = CoordinateSelector.fit_basis("B5", sigma, 8, s_diag=s_diag, seed=0)
    neg_a = CoordinateSelector.fit_basis("Neg", sigma, 8, s_diag=s_diag, seed=7)
    neg_b = CoordinateSelector.fit_basis("Neg", sigma, 8, s_diag=s_diag, seed=7)
    assert torch.equal(neg_a.encoder, neg_b.encoder)
    assert not torch.allclose(b5.encoder, neg_a.encoder)
    assert b5.orthogonality_error() < 1e-5
    assert neg_a.orthogonality_error() < 1e-5


def test_prefill_vs_incremental_kv_cache_decode_consistency() -> None:
    layer, rotary, cfg = _make_tiny_qwen2_layer(seed=21)
    r = cfg.hidden_size // 2
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, r, seed=9)
    narrow = NativeBlockConverter.convert_layer(layer, basis, dtype=torch.float32)

    z = torch.randn(1, 5, r, dtype=torch.float32)
    pos_all = torch.arange(5).unsqueeze(0)
    pos_emb_all = rotary(z, pos_all)

    with torch.no_grad():
        seq_len = z.shape[1]
        causal_mask = torch.full((1, 1, seq_len, seq_len), float("-inf"), dtype=torch.float32)
        causal_mask = torch.triu(causal_mask, diagonal=1)
        full_out = narrow(
            z,
            attention_mask=causal_mask,
            position_ids=pos_all,
            position_embeddings=pos_emb_all,
            use_cache=False,
        )

        cache = DynamicCache()
        pos_pre = torch.arange(3).unsqueeze(0)
        pe_pre = rotary(z[:, :3], pos_pre)
        out_pre = narrow(
            z[:, :3],
            attention_mask=causal_mask[:, :, :3, :3],
            position_ids=pos_pre,
            position_embeddings=pe_pre,
            cache=cache,
            use_cache=True,
        )
        outs = [out_pre]
        for step in range(3, 5):
            pos_s = torch.tensor([[step]])
            pe_s = rotary(z[:, step : step + 1], pos_s)
            out_s = narrow(
                z[:, step : step + 1],
                position_ids=pos_s,
                position_embeddings=pe_s,
                cache=cache,
                use_cache=True,
            )
            outs.append(out_s)
        inc_out = torch.cat(outs, dim=1)

    max_err = (full_out - inc_out).abs().max().item()
    assert max_err < 1e-5, f"Prefill vs KV-cached decode mismatch: max_err={max_err}"


def test_serialization_roundtrip_and_exact_byte_accounting(tmp_path: Path) -> None:
    layer, _, cfg = _make_tiny_qwen2_layer(seed=31)
    r = cfg.hidden_size // 2
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, r, seed=1)

    out_file = tmp_path / "basis.pt"
    saved_bytes = basis.save(out_file)
    reloaded = CoordinateBasis.load(out_file)

    assert saved_bytes == r * cfg.hidden_size * 4
    assert reloaded.byte_count() == saved_bytes
    assert reloaded.method == basis.method
    assert reloaded.width == basis.width
    assert reloaded.input_dim == basis.input_dim
    assert torch.equal(reloaded.encoder, basis.encoder)

    _, report = NativeBlockConverter.convert_group(
        [layer], basis, layer_indices=[0], dtype=torch.float32
    )
    assert report.original_bytes == count_module_tensor_bytes(layer)
    assert report.adapter_bytes == 2 * saved_bytes
    assert report.native_narrow_bytes < report.original_bytes


def test_no_hidden_full_width_residual_allocations_in_narrow_layer() -> None:
    layer, rotary, cfg = _make_tiny_qwen2_layer(seed=41)
    r = cfg.hidden_size // 2
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, r, seed=2)
    narrow = NativeBlockConverter.convert_layer(layer, basis, dtype=torch.float32)

    observed_last_dims: list[tuple[str, int]] = []
    hooks = []
    for name in ("input_layernorm", "post_attention_layernorm"):
        mod = getattr(narrow, name)
        hooks.append(
            mod.register_forward_hook(
                lambda _m, _inp, out, n=name: observed_last_dims.append((n, out.shape[-1]))
            )
        )
    for name in ("o_proj",):
        mod = getattr(narrow.self_attn, name)
        hooks.append(
            mod.register_forward_hook(
                lambda _m, _inp, out, n=name: observed_last_dims.append((n, out.shape[-1]))
            )
        )
    hooks.append(
        narrow.mlp.down_proj.register_forward_hook(
            lambda _m, _inp, out: observed_last_dims.append(("down_proj", out.shape[-1]))
        )
    )

    z = torch.randn(2, 5, r, dtype=torch.float32)
    pos_ids = torch.arange(5).unsqueeze(0).expand(2, 5)
    pos_emb = rotary(z, pos_ids)

    try:
        with torch.no_grad():
            out = narrow(z, position_ids=pos_ids, position_embeddings=pos_emb)
    finally:
        for h in hooks:
            h.remove()

    assert out.shape[-1] == r
    assert observed_last_dims, "Hooks did not fire"
    for name, last_dim in observed_last_dims:
        assert last_dim == r, f"Hidden full-width tensor detected at {name}: dim={last_dim} (expected {r})"


def test_offline_execution_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny_network(*args, **kwargs):
        raise AssertionError("Network access is forbidden in AMCC Gate 0")

    monkeypatch.setattr(socket, "create_connection", _deny_network)

    layer, rotary, cfg = _make_tiny_qwen2_layer(seed=13)
    x = torch.randn(1, 4, cfg.hidden_size, dtype=torch.float32)
    pos_ids = torch.arange(4).unsqueeze(0)
    pos_emb = rotary(x, pos_ids)
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, cfg.hidden_size // 2, seed=0)
    group, _ = NativeBlockConverter.convert_group(
        [layer], basis, layer_indices=[0], dtype=torch.float32
    )
    with torch.no_grad():
        _ = group(x, position_ids=pos_ids, position_embeddings=pos_emb)


def test_full_matrix_sensitivity_requires_s_mat_and_is_scale_invariant() -> None:
    torch.manual_seed(77)
    a = torch.randn(24, 10)
    sigma = a.t() @ a / 24.0
    b = torch.randn(10, 10)
    s_mat = b.t() @ b + 0.1 * torch.eye(10)
    s_diag = torch.diagonal(s_mat)

    # Must reject use_full_matrix=True when s_mat is omitted (no silent fallback)
    with pytest.raises(ValueError, match="use_full_matrix=True requires s_mat"):
        CoordinateSelector.fit_basis(
            "B5", sigma, 5, s_diag=s_diag, s_mat=None, use_full_matrix=True
        )

    b_unit = CoordinateSelector.fit_basis(
        "B5", sigma, 5, s_diag=s_diag, s_mat=s_mat, use_full_matrix=True, eps=1e-6
    )
    b_scaled = CoordinateSelector.fit_basis(
        "B5", sigma, 5, s_diag=s_diag, s_mat=s_mat * 1e-4, use_full_matrix=True, eps=1e-6
    )
    assert b_unit.metadata["objective"] == "amcc_b_full_matrix_weighted_pca"
    assert b_unit.orthogonality_error() < 1e-5
    assert torch.allclose(b_unit.encoder, b_scaled.encoder, atol=1e-5)


def test_non_finite_sigma_and_sensitivity_rejected() -> None:
    sigma = torch.eye(8)
    s_diag = torch.ones(8)

    bad_sigma = sigma.clone()
    bad_sigma[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        CoordinateSelector.pca_slicegpt(bad_sigma, 4)
    with pytest.raises(ValueError, match="non-finite"):
        CoordinateSelector.sensitivity_aware(bad_sigma, s_diag, 4)

    bad_s = s_diag.clone()
    bad_s[3] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        CoordinateSelector.sensitivity_aware(sigma, bad_s, 4)

    bad_mat = torch.eye(8)
    bad_mat[2, 5] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        CoordinateSelector.sensitivity_aware(sigma, s_diag, 4, s_mat=bad_mat, use_full_matrix=True)


def test_converted_layer_hooks_isolated_from_original() -> None:
    layer, rotary, cfg = _make_tiny_qwen2_layer(seed=29)
    r = cfg.hidden_size // 2
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, r, seed=3)
    narrow = NativeBlockConverter.convert_layer(layer, basis, dtype=torch.float32)

    orig_calls: list[str] = []
    narrow_calls: list[str] = []
    h_attn = narrow.self_attn.register_forward_hook(lambda *_a: narrow_calls.append("attn"))
    h_mlp = narrow.mlp.register_forward_hook(lambda *_a: narrow_calls.append("mlp"))
    try:
        x = torch.randn(1, 4, cfg.hidden_size, dtype=torch.float32)
        pos_ids = torch.arange(4).unsqueeze(0)
        pe_full = rotary(x, pos_ids)
        with torch.no_grad():
            _ = layer(x, position_ids=pos_ids, position_embeddings=pe_full)
        assert not narrow_calls, "Hook on narrow module leaked onto original layer"

        z = torch.randn(1, 4, r, dtype=torch.float32)
        pe_r = rotary(z, pos_ids)
        with torch.no_grad():
            _ = narrow(z, position_ids=pos_ids, position_embeddings=pe_r)
        assert narrow_calls == ["attn", "mlp"]
        assert not orig_calls
    finally:
        h_attn.remove()
        h_mlp.remove()


def test_group_wrapper_no_full_width_internal_layer_boundaries() -> None:
    layer0, rotary, cfg = _make_tiny_qwen2_layer(seed=5)
    layer1, _, _ = _make_tiny_qwen2_layer(seed=6)
    r = cfg.hidden_size // 2
    basis = CoordinateSelector.random_orthogonal(cfg.hidden_size, r, seed=4)
    group, _ = NativeBlockConverter.convert_group(
        [layer0, layer1], basis, layer_indices=[0, 1], dtype=torch.float32
    )

    dims: list[tuple[int, int]] = []
    hooks = []
    for i, lyr in enumerate(group.layers):
        hooks.append(
            lyr.register_forward_hook(lambda _m, _inp, out, idx=i: dims.append((idx, out.shape[-1])))
        )
    try:
        x = torch.randn(1, 5, cfg.hidden_size, dtype=torch.float32)
        pos_ids = torch.arange(5).unsqueeze(0)
        pe = rotary(x, pos_ids)
        with torch.no_grad():
            out = group(x, position_ids=pos_ids, position_embeddings=pe)
    finally:
        for h in hooks:
            h.remove()

    assert out.shape[-1] == cfg.hidden_size
    assert dims == [(0, r), (1, r)]
