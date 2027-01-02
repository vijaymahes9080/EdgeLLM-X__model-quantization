"""Core AMCC implementation: profiling, Hutchinson VJP sensitivity, basis selection,
and native narrow Qwen2DecoderLayer conversion with exact RMSNorm gamma folding.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .contracts import ConversionReport, CoordinateBasis, SensitivitySketch


def count_module_tensor_bytes(module: nn.Module) -> int:
    """Return exact total tensor bytes of unique parameters and buffers."""
    seen: set[int] = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += tensor.numel() * tensor.element_size()
    return total


def _symmetrize(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.t())


def _stabilize_eigh_signs(eigvecs: torch.Tensor) -> torch.Tensor:
    """Canonicalize column signs so eigenvectors are deterministic across runs."""
    if eigvecs.numel() == 0:
        return eigvecs
    max_idx = eigvecs.abs().argmax(dim=0)
    cols = torch.arange(eigvecs.shape[1], device=eigvecs.device)
    signs = torch.sign(eigvecs[max_idx, cols])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return eigvecs * signs.unsqueeze(0)


class ActivationProfiler:
    """Bounded-batch residual activation covariance collector (FP32 accumulation).

    By default computes the **uncentered second-moment matrix**
    ``Sigma_h = (1/N) sum_{t=1}^N h_t h_t^T`` (matching SliceGPT's RMSNorm
    computational-invariance formulation). Set ``centered=True`` to collect
    the centered covariance ``E[(h - mu)(h - mu)^T]`` instead.
    """

    def __init__(self, hidden_dim: int, *, centered: bool = False) -> None:
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        self.hidden_dim = hidden_dim
        self.centered = centered
        self._sum_outer = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float32)
        self._sum_vec = torch.zeros((hidden_dim,), dtype=torch.float32)
        self._count = 0

    @property
    def num_tokens(self) -> int:
        return self._count

    def reset(self) -> None:
        self._sum_outer.zero_()
        self._sum_vec.zero_()
        self._count = 0

    @torch.no_grad()
    def update(self, hidden_states: torch.Tensor) -> None:
        if hidden_states.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected last dim {self.hidden_dim}, got {hidden_states.shape[-1]}"
            )
        flat = hidden_states.detach().reshape(-1, self.hidden_dim).to(
            device="cpu", dtype=torch.float32
        )
        if flat.shape[0] == 0:
            return
        if not torch.isfinite(flat).all():
            raise ValueError("ActivationProfiler received non-finite hidden states")
        self._sum_outer.addmm_(flat.t(), flat)
        if self.centered:
            self._sum_vec.add_(flat.sum(dim=0))
        self._count += int(flat.shape[0])

    def covariance(self) -> torch.Tensor:
        if self._count == 0:
            raise RuntimeError("Cannot compute covariance before any update()")
        cov = self._sum_outer / float(self._count)
        if self.centered:
            mean = self._sum_vec / float(self._count)
            cov = cov - torch.outer(mean, mean)
        return _symmetrize(cov)


class SensitivityEstimator:
    """Hutchinson VJP sensitivity estimator avoiding full Jacobian materialization.

    Given a vector-Jacobian product callable ``vjp_fn(v) = J^T v`` where
    ``v`` is drawn from an isotropic Rademacher distribution ``{-1, +1}``
    (``E[v v^T] = I``), the estimator forms:

        S_hat = (1 / M) sum_{m=1}^M g_m g_m^T   (unbiased estimate of E[J^T J])
        s_hat = diag(S_hat)                      (per-coordinate sensitivity)

    For token-batched ``g_m`` of shape ``(..., d)``, ``g_m`` is flattened over
    non-feature dims and summed/averaged properly per probe so each probe
    contributes ``(J^T v_m)(J^T v_m)^T`` summed over tokens (or averaged when
    ``normalize_tokens=True``).
    """

    @staticmethod
    def estimate_from_vjp(
        vjp_fn: Callable[[torch.Tensor], torch.Tensor],
        output_shape: tuple[int, ...],
        input_dim: int,
        num_probes: int = 8,
        seed: int = 0,
        *,
        accumulate_matrix: bool = True,
        normalize_tokens: bool = True,
        device: torch.device | str = "cpu",
    ) -> SensitivitySketch:
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if num_probes <= 0:
            raise ValueError(f"num_probes must be positive, got {num_probes}")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        s_mat = (
            torch.zeros((input_dim, input_dim), dtype=torch.float32)
            if accumulate_matrix
            else None
        )
        s_diag = torch.zeros((input_dim,), dtype=torch.float32)

        for _ in range(num_probes):
            probe_cpu = torch.randint(0, 2, output_shape, generator=gen, dtype=torch.int8)
            probe = (probe_cpu.to(torch.float32) * 2.0 - 1.0).to(device=device)
            grad = vjp_fn(probe)
            if grad.shape[-1] != input_dim:
                raise ValueError(
                    f"VJP returned last dim {grad.shape[-1]}, expected {input_dim}"
                )
            flat = grad.detach().reshape(-1, input_dim).to(device="cpu", dtype=torch.float32)
            scale = 1.0 / float(flat.shape[0]) if normalize_tokens and flat.shape[0] > 0 else 1.0
            s_diag.add_(flat.pow(2).sum(dim=0) * scale)
            if s_mat is not None:
                s_mat.addmm_(flat.t(), flat, beta=1.0, alpha=scale)

        inv_m = 1.0 / float(num_probes)
        s_diag.mul_(inv_m)
        if s_mat is not None:
            s_mat = _symmetrize(s_mat * inv_m)

        return SensitivitySketch(
            matrix=s_mat,
            diagonal=s_diag,
            num_probes=num_probes,
            seed=seed,
            estimator="hutchinson_vjp",
        )

    @classmethod
    def estimate_module_sensitivity(
        cls,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        num_probes: int = 8,
        seed: int = 0,
        *,
        accumulate_matrix: bool = True,
        normalize_tokens: bool = True,
    ) -> SensitivitySketch:
        """Estimate ``E[J^T J]`` for ``y = fn(x)`` using autograd VJPs only."""
        x_req = x.detach().clone().requires_grad_(True)
        y = fn(x_req)
        input_dim = x_req.shape[-1]
        output_shape = tuple(y.shape)

        def _vjp(v: torch.Tensor) -> torch.Tensor:
            (g,) = torch.autograd.grad(
                outputs=y,
                inputs=x_req,
                grad_outputs=v.to(dtype=y.dtype, device=y.device),
                retain_graph=True,
                allow_unused=False,
            )
            return g

        return cls.estimate_from_vjp(
            _vjp,
            output_shape=output_shape,
            input_dim=input_dim,
            num_probes=num_probes,
            seed=seed,
            accumulate_matrix=accumulate_matrix,
            normalize_tokens=normalize_tokens,
            device=y.device,
        )

    @staticmethod
    def exact_jacobian_reference(
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        *,
        max_output_elems: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact ``J^T J`` and its diagonal for small-dim unit testing only."""
        x_req = x.detach().clone().requires_grad_(True)
        y = fn(x_req)
        n_out = y.numel()
        if n_out > max_output_elems:
            raise ValueError(
                f"exact_jacobian_reference refuses output with {n_out} elements "
                f"(limit={max_output_elems}); use Hutchinson VJP instead."
            )
        y_flat = y.reshape(-1)
        d = x_req.shape[-1]
        rows: list[torch.Tensor] = []
        for idx in range(n_out):
            (g,) = torch.autograd.grad(
                outputs=y_flat[idx],
                inputs=x_req,
                retain_graph=(idx + 1 < n_out),
                allow_unused=False,
            )
            rows.append(g.detach().reshape(-1, d).to(torch.float32))
        # J^T J summed over outputs, averaged over input tokens for parity
        n_tok = x_req.numel() // d
        scale = 1.0 / float(max(n_tok, 1))
        s_mat = torch.zeros((d, d), dtype=torch.float32)
        for g_tok in rows:
            s_mat.addmm_(g_tok.t(), g_tok, beta=1.0, alpha=scale)
        s_mat = _symmetrize(s_mat)
        return s_mat, torch.diagonal(s_mat).clone()


class CoordinateSelector:
    """Fits equal-width orthonormal coordinate bases ``E in R^{r x d}``.

    Objectives compared at identical retained width ``r``:
      - ``identity``: ``E = I_d`` (only valid when ``r == d``).
      - ``B1`` (random orthogonal): QR of seeded Gaussian matrix.
      - ``B3`` (SliceGPT PCA): top-``r`` eigenvectors of ``Sigma_h = E[h h^T]``,
        minimizing ``E[||h - E^T E h||_2^2]``.
      - ``B5`` (AMCC-B sensitivity-aware): top-``r`` eigenvectors of the
        sensitivity-weighted covariance ``W^{1/2} Sigma_h W^{1/2}`` where
        ``W = diag(s_hat + eps)`` (or full ``S_hat + eps I`` when
        ``use_full_matrix=True``). This produces an exact orthonormal basis
        (``E E^T = I_r``) that reduces to ``B3`` when ``S = I`` and prioritizes
        directions with both high activation energy and high output sensitivity.
      - ``Neg`` (shuffled sensitivity control): identical ``Sigma_h``, with
        ``s_hat`` deterministically permuted using ``seed``.
    """

    @staticmethod
    def _validate_dims(d: int, r: int) -> None:
        if d <= 0 or r <= 0:
            raise ValueError(f"Dimensions must be positive: d={d}, r={r}")
        if r > d:
            raise ValueError(f"Retained width r={r} cannot exceed input dim d={d}")

    @classmethod
    def identity(cls, d: int) -> CoordinateBasis:
        cls._validate_dims(d, d)
        return CoordinateBasis(
            encoder=torch.eye(d, dtype=torch.float32),
            method="identity",
            input_dim=d,
            width=d,
            seed=None,
            metadata={"objective": "exact_identity"},
        )

    @classmethod
    def random_orthogonal(cls, d: int, r: int, seed: int = 0) -> CoordinateBasis:
        cls._validate_dims(d, r)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        mat = torch.randn((d, d), generator=gen, dtype=torch.float32)
        q, r_tri = torch.linalg.qr(mat)
        # Ensure deterministic Haar-like orientation
        diag_sign = torch.sign(torch.diagonal(r_tri))
        diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
        q = q * diag_sign.unsqueeze(0)
        enc = q[:, :r].t().contiguous()
        return CoordinateBasis(
            encoder=enc,
            method="B1",
            input_dim=d,
            width=r,
            seed=seed,
            metadata={"objective": "random_orthogonal_qr"},
        )

    @classmethod
    def pca_slicegpt(cls, sigma_h: torch.Tensor, r: int) -> CoordinateBasis:
        if sigma_h.ndim != 2 or sigma_h.shape[0] != sigma_h.shape[1]:
            raise ValueError(f"sigma_h must be square 2D, got {tuple(sigma_h.shape)}")
        d = sigma_h.shape[0]
        cls._validate_dims(d, r)
        if not torch.isfinite(sigma_h).all():
            raise ValueError("sigma_h contains non-finite values")
        sym = _symmetrize(sigma_h.to(device="cpu", dtype=torch.float32))
        eigvals, eigvecs = torch.linalg.eigh(sym)
        eigvecs = _stabilize_eigh_signs(eigvecs)
        # Ascending eigenvalues -> take last r in descending order
        idx = torch.arange(d - 1, d - 1 - r, -1)
        enc = eigvecs[:, idx].t().contiguous()
        total_var = float(eigvals.clamp_min(0.0).sum().item())
        kept_var = float(eigvals[idx].clamp_min(0.0).sum().item())
        return CoordinateBasis(
            encoder=enc,
            method="B3",
            input_dim=d,
            width=r,
            seed=None,
            metadata={
                "objective": "slicegpt_activation_pca",
                "explained_variance_ratio": kept_var / total_var if total_var > 0 else 1.0,
            },
        )

    @classmethod
    def sensitivity_aware(
        cls,
        sigma_h: torch.Tensor,
        s_diag: torch.Tensor,
        r: int,
        *,
        s_mat: torch.Tensor | None = None,
        eps: float = 1e-6,
        method_label: str = "B5",
        seed: int | None = None,
        use_full_matrix: bool = False,
    ) -> CoordinateBasis:
        if sigma_h.ndim != 2 or sigma_h.shape[0] != sigma_h.shape[1]:
            raise ValueError(f"sigma_h must be square 2D, got {tuple(sigma_h.shape)}")
        d = sigma_h.shape[0]
        cls._validate_dims(d, r)
        if s_diag.shape != (d,):
            raise ValueError(f"s_diag must have shape ({d},), got {tuple(s_diag.shape)}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if not torch.isfinite(sigma_h).all():
            raise ValueError("sigma_h contains non-finite values")
        if not torch.isfinite(s_diag).all():
            raise ValueError("s_diag contains non-finite values")

        sym_cov = _symmetrize(sigma_h.to(device="cpu", dtype=torch.float32))

        if use_full_matrix:
            if s_mat is None:
                raise ValueError("use_full_matrix=True requires s_mat")
            if tuple(s_mat.shape) != (d, d):
                raise ValueError(f"s_mat must have shape {(d, d)}, got {tuple(s_mat.shape)}")
            if not torch.isfinite(s_mat).all():
                raise ValueError("s_mat contains non-finite values")
            s_sym = _symmetrize(s_mat.to(device="cpu", dtype=torch.float32))
            s_vals, s_vecs = torch.linalg.eigh(s_sym)
            s_pos = s_vals.clamp_min(0.0)
            mean_pos = float(s_pos.mean().item())
            if mean_pos > 0.0:
                s_norm = s_pos / mean_pos
            else:
                s_norm = torch.ones_like(s_pos)
            s_sqrt = (s_vecs * torch.sqrt(s_norm + eps).unsqueeze(0)) @ s_vecs.t()
            weighted_cov = _symmetrize(s_sqrt @ sym_cov @ s_sqrt)
            objective = "amcc_b_full_matrix_weighted_pca"
        else:
            s_vec = s_diag.to(device="cpu", dtype=torch.float32).clamp_min(0.0)
            mean_s = float(s_vec.mean().item())
            if mean_s > 0.0:
                s_norm = s_vec / mean_s
            else:
                s_norm = torch.ones_like(s_vec)
            w = torch.sqrt(s_norm + eps)
            weighted_cov = _symmetrize(sym_cov * w.unsqueeze(1) * w.unsqueeze(0))
            objective = "amcc_b_diag_sensitivity_weighted_pca"

        eigvals, eigvecs = torch.linalg.eigh(weighted_cov)
        eigvecs = _stabilize_eigh_signs(eigvecs)
        idx = torch.arange(d - 1, d - 1 - r, -1)
        enc = eigvecs[:, idx].t().contiguous()
        total_w = float(eigvals.clamp_min(0.0).sum().item())
        kept_w = float(eigvals[idx].clamp_min(0.0).sum().item())
        return CoordinateBasis(
            encoder=enc,
            method=method_label,
            input_dim=d,
            width=r,
            seed=seed,
            metadata={
                "objective": objective,
                "eps": eps,
                "weighted_energy_ratio": kept_w / total_w if total_w > 0 else 1.0,
            },
        )

    @classmethod
    def shuffled_sensitivity(
        cls,
        sigma_h: torch.Tensor,
        s_diag: torch.Tensor,
        r: int,
        *,
        seed: int = 0,
        eps: float = 1e-6,
    ) -> CoordinateBasis:
        d = sigma_h.shape[0]
        if s_diag.shape != (d,):
            raise ValueError(f"s_diag must have shape ({d},), got {tuple(s_diag.shape)}")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(d, generator=gen)
        shuffled = s_diag.detach().cpu()[perm]
        return cls.sensitivity_aware(
            sigma_h,
            shuffled,
            r,
            eps=eps,
            method_label="Neg",
            seed=seed,
            use_full_matrix=False,
        )

    @classmethod
    def fit_basis(
        cls,
        method: str,
        sigma_h: torch.Tensor,
        width: int,
        *,
        s_diag: torch.Tensor | None = None,
        s_mat: torch.Tensor | None = None,
        seed: int = 0,
        eps: float = 1e-6,
        use_full_matrix: bool = False,
    ) -> CoordinateBasis:
        d = sigma_h.shape[0]
        key = method.strip()
        if key == "identity":
            if width != d:
                raise ValueError(f"identity requires width == input_dim ({d}), got {width}")
            return cls.identity(d)
        if key == "B1":
            return cls.random_orthogonal(d, width, seed=seed)
        if key in ("B2", "B3"):
            return cls.pca_slicegpt(sigma_h, width)
        if key == "B5":
            if s_diag is None:
                raise ValueError("method 'B5' requires s_diag")
            return cls.sensitivity_aware(
                sigma_h,
                s_diag,
                width,
                s_mat=s_mat,
                eps=eps,
                method_label="B5",
                seed=seed,
                use_full_matrix=use_full_matrix,
            )
        if key == "Neg":
            if s_diag is None:
                raise ValueError("method 'Neg' requires s_diag")
            return cls.shuffled_sensitivity(sigma_h, s_diag, width, seed=seed, eps=eps)
        raise ValueError(f"Unknown AMCC basis method: {method!r}")


class UnitRMSNorm(nn.Module):
    """Parameter-free RMSNorm after folding ``gamma`` into adjacent projections.

    Commutes exactly with any orthogonal rotation ``Q`` (``r = d``):
    ``UnitRMSNorm(Q x) == Q UnitRMSNorm(x)``.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return x.to(input_dtype)


class NativeNarrowQwen2Layer(nn.Module):
    """Converted ``Qwen2DecoderLayer`` operating natively in width-``r`` residual space.

    All linear projections touching the residual stream have been resized to
    ``in_features=r`` (``q_proj, k_proj, v_proj, gate_proj, up_proj``) or
    ``out_features=r`` (``o_proj, down_proj``), with RMSNorm ``gamma`` folded
    into the input weights. Attention head dimensions, GQA ratios, RoPE, and
    SwiGLU ``intermediate_size`` remain untouched.

    No full-width ``d``-dim residual tensors are allocated inside ``forward``.
    """

    def __init__(
        self,
        input_layernorm: UnitRMSNorm,
        self_attn: nn.Module,
        post_attention_layernorm: UnitRMSNorm,
        mlp: nn.Module,
        *,
        residual_width: int,
        original_dim: int,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = input_layernorm
        self.self_attn = self_attn
        self.post_attention_layernorm = post_attention_layernorm
        self.mlp = mlp
        self.residual_width = residual_width
        self.original_dim = original_dim
        self.layer_idx = layer_idx

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if hidden_states.shape[-1] != self.residual_width:
            raise ValueError(
                f"NativeNarrowQwen2Layer expects residual width {self.residual_width}, "
                f"got {hidden_states.shape[-1]}"
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class NativeNarrowGroupWrapper(nn.Module):
    """Wraps a contiguous sequence of narrow layers with a single entry/exit boundary.

    Encodes ``h -> E h`` once before the first layer in the group and decodes
    ``z -> E^T z`` once after the last layer. Every layer strictly inside the
    group runs natively in width-``r`` residual space with zero full-width
    residual allocations.
    """

    def __init__(
        self,
        layers: Sequence[NativeNarrowQwen2Layer],
        basis: CoordinateBasis,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not layers:
            raise ValueError("NativeNarrowGroupWrapper requires at least one layer")
        self.layers = nn.ModuleList(layers)
        self.residual_width = basis.width
        self.original_dim = basis.input_dim
        self.basis_method = basis.method
        enc = basis.encoder.to(dtype=dtype or torch.float32)
        self.encoder = nn.Linear(basis.input_dim, basis.width, bias=False)
        self.decoder = nn.Linear(basis.width, basis.input_dim, bias=False)
        with torch.no_grad():
            self.encoder.weight.copy_(enc)
            self.decoder.weight.copy_(enc.t().contiguous())

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        z = self.encoder(hidden_states)
        for layer in self.layers:
            z = layer(
                z,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.decoder(z)


class _SlotFirstLayerAdapter(nn.Module):
    """Drop-in slot module placed at ``model.layers[start]`` running the whole group."""

    def __init__(self, group: NativeNarrowGroupWrapper) -> None:
        super().__init__()
        self.group = group

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.group(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )


class _SlotPassThroughLayer(nn.Module):
    """No-op placeholder for layers ``start+1..end`` already executed by group adapter."""

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return hidden_states


def _make_compact_linear_in(
    linear: nn.Linear,
    gamma: torch.Tensor,
    decoder_dt: torch.Tensor,
    out_dtype: torch.dtype,
) -> nn.Linear:
    """Fold RMSNorm ``gamma`` and right-multiply by ``D = E^T`` (``[in, r]``)."""
    w = linear.weight.detach().to(torch.float32)
    g = gamma.detach().to(torch.float32)
    w_folded = w * g.unsqueeze(0)
    w_compact = (w_folded @ decoder_dt.to(torch.float32)).to(out_dtype)
    new_lin = nn.Linear(
        decoder_dt.shape[1],
        linear.out_features,
        bias=(linear.bias is not None),
        dtype=out_dtype,
        device=linear.weight.device,
    )
    with torch.no_grad():
        new_lin.weight.copy_(w_compact)
        if linear.bias is not None:
            new_lin.bias.copy_(linear.bias.detach().to(out_dtype))
    return new_lin


def _make_compact_linear_out(
    linear: nn.Linear,
    encoder: torch.Tensor,
    out_dtype: torch.dtype,
) -> nn.Linear:
    """Left-multiply weight (and bias if present) by ``E`` (``[r, out]``)."""
    w = linear.weight.detach().to(torch.float32)
    e = encoder.to(torch.float32)
    w_compact = (e @ w).to(out_dtype)
    new_lin = nn.Linear(
        linear.in_features,
        encoder.shape[0],
        bias=(linear.bias is not None),
        dtype=out_dtype,
        device=linear.weight.device,
    )
    with torch.no_grad():
        new_lin.weight.copy_(w_compact)
        if linear.bias is not None:
            b = linear.bias.detach().to(torch.float32)
            new_lin.bias.copy_((e @ b).to(out_dtype))
    return new_lin


def _clone_module_shell(mod: nn.Module) -> nn.Module:
    """Shallow-clone a module while isolating parameter/buffer/module/hook dicts."""
    from collections import OrderedDict

    cloned = copy.copy(mod)
    cloned._parameters = OrderedDict(mod._parameters)
    cloned._buffers = OrderedDict(mod._buffers)
    cloned._modules = OrderedDict(mod._modules)
    for attr in (
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
    ):
        if hasattr(mod, attr):
            val = getattr(mod, attr)
            setattr(cloned, attr, type(val)())
    return cloned


class NativeBlockConverter:
    """Converts ``Qwen2DecoderLayer`` instances into native narrow residual blocks."""

    @staticmethod
    def convert_layer(
        layer: nn.Module,
        basis: CoordinateBasis,
        *,
        dtype: torch.dtype | None = None,
    ) -> NativeNarrowQwen2Layer:
        in_norm = layer.input_layernorm
        post_norm = layer.post_attention_layernorm
        attn = layer.self_attn
        mlp = layer.mlp

        d = attn.q_proj.in_features
        if basis.input_dim != d:
            raise ValueError(
                f"Basis input_dim={basis.input_dim} does not match layer hidden_size={d}"
            )

        target_dtype = dtype or attn.q_proj.weight.dtype
        e = basis.encoder.to(device=attn.q_proj.weight.device, dtype=torch.float32)
        d_mat = e.t().contiguous()

        new_attn = _clone_module_shell(attn)
        new_attn.q_proj = _make_compact_linear_in(attn.q_proj, in_norm.weight, d_mat, target_dtype)
        new_attn.k_proj = _make_compact_linear_in(attn.k_proj, in_norm.weight, d_mat, target_dtype)
        new_attn.v_proj = _make_compact_linear_in(attn.v_proj, in_norm.weight, d_mat, target_dtype)
        new_attn.o_proj = _make_compact_linear_out(attn.o_proj, e, target_dtype)

        new_mlp = _clone_module_shell(mlp)
        new_mlp.gate_proj = _make_compact_linear_in(
            mlp.gate_proj, post_norm.weight, d_mat, target_dtype
        )
        new_mlp.up_proj = _make_compact_linear_in(
            mlp.up_proj, post_norm.weight, d_mat, target_dtype
        )
        new_mlp.down_proj = _make_compact_linear_out(mlp.down_proj, e, target_dtype)

        return NativeNarrowQwen2Layer(
            input_layernorm=UnitRMSNorm(eps=float(in_norm.variance_epsilon)),
            self_attn=new_attn,
            post_attention_layernorm=UnitRMSNorm(eps=float(post_norm.variance_epsilon)),
            mlp=new_mlp,
            residual_width=basis.width,
            original_dim=d,
            layer_idx=getattr(attn, "layer_idx", None),
        )

    @classmethod
    def convert_group(
        cls,
        layers: Sequence[nn.Module],
        basis: CoordinateBasis,
        *,
        layer_indices: Sequence[int] | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[NativeNarrowGroupWrapper, ConversionReport]:
        """Convert a contiguous group of layers sharing a single basis ``E``."""
        if not layers:
            raise ValueError("convert_group requires at least one layer")
        indices = list(layer_indices) if layer_indices is not None else list(range(len(layers)))
        if len(indices) != len(layers):
            raise ValueError("layer_indices length must match layers length")

        original_bytes = sum(count_module_tensor_bytes(layer) for layer in layers)
        target_dtype = dtype or layers[0].self_attn.q_proj.weight.dtype
        narrow_layers = [cls.convert_layer(layer, basis, dtype=target_dtype) for layer in layers]
        group = NativeNarrowGroupWrapper(narrow_layers, basis, dtype=target_dtype)

        narrow_bytes = sum(count_module_tensor_bytes(layer) for layer in group.layers)
        adapter_bytes = count_module_tensor_bytes(group.encoder) + count_module_tensor_bytes(
            group.decoder
        )
        total_bytes = narrow_bytes + adapter_bytes

        report = ConversionReport(
            method=basis.method,
            input_dim=basis.input_dim,
            width=basis.width,
            layer_indices=indices,
            original_bytes=original_bytes,
            native_narrow_bytes=narrow_bytes,
            adapter_bytes=adapter_bytes,
            total_wrapped_bytes=total_bytes,
            dtype=str(target_dtype),
        )
        return group, report

    @staticmethod
    def install_group_in_model(
        model_layers: nn.ModuleList,
        start_idx: int,
        group: NativeNarrowGroupWrapper,
    ) -> list[nn.Module]:
        """Temporarily replace ``model_layers[start_idx : start_idx + len(group.layers)]``.

        Returns the original layers so callers can restore them cleanly via
        ``restore_group_in_model``.
        """
        n = len(group.layers)
        end_idx = start_idx + n
        if start_idx < 0 or end_idx > len(model_layers):
            raise ValueError(
                f"Invalid layer span [{start_idx}, {end_idx}) for model with {len(model_layers)} layers"
            )
        saved = [model_layers[i] for i in range(start_idx, end_idx)]
        model_layers[start_idx] = _SlotFirstLayerAdapter(group)
        for i in range(start_idx + 1, end_idx):
            model_layers[i] = _SlotPassThroughLayer()
        return saved

    @staticmethod
    def restore_group_in_model(
        model_layers: nn.ModuleList,
        start_idx: int,
        saved_layers: Sequence[nn.Module],
    ) -> None:
        """Restore original layers saved by ``install_group_in_model``."""
        for offset, layer in enumerate(saved_layers):
            model_layers[start_idx + offset] = layer
