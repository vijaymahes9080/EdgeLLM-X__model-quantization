"""Certified directed-rounding upper bound evaluators for CVE/DVC.

Implements mathematically sound upper bounds on dot products <w_i, h> for
clusters C of unchanged vocabulary weight rows w_i:

  - E. Spherical cluster bound (DVC-Sph)
  - F. Grouped directional bound (DVC-Grp)
  - G. Coordinate interval bound (DVC-Int)
  - H. Hierarchical hybrid bound (DVC-Hyb, pointwise minimum of valid bounds)

All bounds include float64 / Higham (2002) dot-product rounding envelopes
(gamma_d) and directed outward rounding (np.nextafter toward +inf / -inf) so
that U_C_safe(h) >= max_{i in C} fl_ref(w_i, h) holds for the specified
reference kernel precision (float32 or bfloat16 CPU reference).
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

BoundType = Literal["SPH", "GRP", "INT", "HYB"]
RefDType = Literal["float32", "bfloat16"]

BOUND_TYPES: tuple[BoundType, ...] = ("SPH", "GRP", "INT", "HYB")
REF_DTYPES: tuple[RefDType, ...] = ("float32", "bfloat16")

UNIT_ROUNDOFF_F64: float = 2.0**-53
UNIT_ROUNDOFF_F32: float = 2.0**-24
UNIT_ROUNDOFF_BF16: float = 2.0**-8
SUBNORMAL_MIN_F32: float = float(np.finfo(np.float32).tiny)
SUBNORMAL_MIN_BF16: float = 2.0**-133


def is_valid_vector(h: np.ndarray, expected_dim: int | None = None) -> bool:
    """Return True iff h is a finite 1-D real array (optionally matching expected_dim)."""
    if h is None:
        return False
    try:
        arr = np.asarray(h)
    except Exception:
        return False
    if arr.ndim != 1 or arr.size == 0:
        return False
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        return False
    if expected_dim is not None and arr.shape[0] != expected_dim:
        return False
    arr64 = arr.astype(np.float64, copy=False)
    return bool(np.all(np.isfinite(arr64)))


def higham_gamma(d: int, unit_roundoff: float) -> float:
    """Compute Higham (2002) dot-product error factor gamma_d = (d*u)/(1 - d*u), rounded up."""
    if d <= 0:
        raise ValueError(f"Dimension d must be positive, got {d}")
    du = float(d) * float(unit_roundoff)
    if du >= 1.0:
        raise ValueError(f"d * u = {du} >= 1.0; Higham gamma_d bound is undefined")
    return float(np.nextafter(du / (1.0 - du), np.inf))


def group_slices(hidden_dim: int, num_groups: int) -> list[slice]:
    """Partition [0, hidden_dim) into num_groups disjoint contiguous slices."""
    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
    if num_groups <= 0 or num_groups > hidden_dim:
        raise ValueError(
            f"num_groups must be in [1, hidden_dim={hidden_dim}], got {num_groups}"
        )
    edges = np.linspace(0, hidden_dim, num_groups + 1, dtype=np.int64)
    return [slice(int(edges[j]), int(edges[j + 1])) for j in range(num_groups)]


def round_up_f64(x: np.ndarray | float, steps: int = 1) -> np.ndarray:
    """Round float64 scalar/array strictly toward +inf by `steps` ULPs."""
    out = np.asarray(x, dtype=np.float64).copy()
    for _ in range(steps):
        out = np.nextafter(out, np.inf)
    return out


def round_down_f32(x: np.ndarray) -> np.ndarray:
    """Round array to float32 and shift outward toward -inf by 1 ULP."""
    out = np.asarray(x, dtype=np.float32)
    return np.nextafter(out, np.float32(-np.inf))


def round_up_f32(x: np.ndarray) -> np.ndarray:
    """Round array to float32 and shift outward toward +inf by 1 ULP."""
    out = np.asarray(x, dtype=np.float32)
    return np.nextafter(out, np.float32(np.inf))


def _ref_error_envelope(
    d: int,
    abs_bound: np.ndarray,
    raw_bound: np.ndarray,
    ref_dtype: RefDType,
) -> np.ndarray:
    """Conservative upper bound on |fl_ref(w_i, h) - <w_i, h>| + |U_hat(h) - U(h)|.

    Parameters
    ----------
    d:
        Hidden dimension.
    abs_bound:
        Certified upper bound on sum_k |w_{i,k}| * |h_k| for each cluster.
    raw_bound:
        Uninflated upper bound U_C(h) computed in float64.
    ref_dtype:
        Reference kernel precision ('float32' or 'bfloat16').
    """
    gamma_f64 = higham_gamma(d, UNIT_ROUNDOFF_F64)
    gamma_f32 = higham_gamma(d, UNIT_ROUNDOFF_F32)

    if ref_dtype == "float32":
        # Higham bound for FP32 reference dot product + float64 bound-eval error
        # + absolute subnormal floor.
        err = (gamma_f32 + 2.0 * gamma_f64) * abs_bound + float(d) * SUBNORMAL_MIN_F32
    elif ref_dtype == "bfloat16":
        # BF16 reference dot product rounds w and h to BF16 (u_b = 2^-8 each),
        # accumulates in FP32 (Higham gamma_f32), and rounds the final result
        # to BF16 (u_b). Total multiplicative error factor:
        #   (1 + u_b)^3 * (1 + gamma_f32) - 1  (~3.01 * 2^-8 > 2^-7).
        bf16_rel = ((1.0 + UNIT_ROUNDOFF_BF16) ** 3) * (1.0 + gamma_f32) - 1.0
        err = (
            (bf16_rel + 2.0 * gamma_f64) * np.maximum(np.abs(raw_bound), abs_bound)
            + float(d) * SUBNORMAL_MIN_BF16
        )
    else:
        raise ValueError(f"Unsupported ref_dtype: {ref_dtype!r}")

    return round_up_f64(err, steps=2)


def validate_bound_metadata(
    bound_type: BoundType,
    hidden_dim: int,
    num_clusters: int,
    centroids: np.ndarray | None = None,
    radii: np.ndarray | None = None,
    group_radii: np.ndarray | None = None,
    w_min: np.ndarray | None = None,
    w_max: np.ndarray | None = None,
    num_groups: int = 0,
) -> bool:
    """Validate shapes, finiteness, and sign constraints of bound tables."""
    if bound_type not in BOUND_TYPES or hidden_dim <= 0 or num_clusters <= 0:
        return False

    if bound_type in ("SPH", "GRP", "HYB"):
        if centroids is None or centroids.shape != (num_clusters, hidden_dim):
            return False
        if not np.all(np.isfinite(centroids)):
            return False

    if bound_type in ("SPH", "HYB"):
        if radii is None or radii.shape != (num_clusters,):
            return False
        if not np.all(np.isfinite(radii)) or np.any(radii < 0.0):
            return False

    if bound_type in ("GRP", "HYB"):
        if num_groups <= 0 or num_groups > hidden_dim:
            return False
        if group_radii is None or group_radii.shape != (num_clusters, num_groups):
            return False
        if not np.all(np.isfinite(group_radii)) or np.any(group_radii < 0.0):
            return False

    if bound_type in ("INT", "HYB"):
        if w_min is None or w_max is None:
            return False
        if w_min.shape != (num_clusters, hidden_dim) or w_max.shape != (num_clusters, hidden_dim):
            return False
        if not np.all(np.isfinite(w_min)) or not np.all(np.isfinite(w_max)):
            return False
        if np.any(w_min > w_max):
            return False

    return True


def compute_spherical_radii(
    weights_f64: np.ndarray,
    cluster_indices: Sequence[np.ndarray],
    centroids_stored: np.ndarray,
) -> np.ndarray:
    """Compute certified spherical radii r_C >= max_{i in C} ||w_i - c_C||_2.

    Radii are computed against the *stored* centroids (e.g., float32) and
    rounded outward toward +inf in float64 with Higham norm margin.
    """
    k = len(cluster_indices)
    d = weights_f64.shape[1]
    c64 = np.asarray(centroids_stored, dtype=np.float64)
    gamma_f64 = higham_gamma(d, UNIT_ROUNDOFF_F64)
    radii = np.zeros(k, dtype=np.float64)
    for c_id, idx in enumerate(cluster_indices):
        if len(idx) == 0:
            raise ValueError(f"Empty cluster {c_id}")
        diff = weights_f64[idx] - c64[c_id]
        norms = np.linalg.norm(diff, axis=1)
        max_norm = float(np.max(norms))
        # Account for float64 subtraction + norm rounding error
        max_norm_safe = max_norm * (1.0 + 4.0 * gamma_f64) + float(d) * SUBNORMAL_MIN_F32
        radii[c_id] = float(round_up_f64(max_norm_safe, steps=2))
    return radii


def compute_grouped_radii(
    weights_f64: np.ndarray,
    cluster_indices: Sequence[np.ndarray],
    centroids_stored: np.ndarray,
    num_groups: int,
) -> np.ndarray:
    """Compute certified grouped directional radii r_{C,j} >= max_{i in C} ||(w_i - c_C)_{g_j}||_2."""
    k = len(cluster_indices)
    d = weights_f64.shape[1]
    slices = group_slices(d, num_groups)
    c64 = np.asarray(centroids_stored, dtype=np.float64)
    group_radii = np.zeros((k, num_groups), dtype=np.float64)
    for c_id, idx in enumerate(cluster_indices):
        if len(idx) == 0:
            raise ValueError(f"Empty cluster {c_id}")
        diff = weights_f64[idx] - c64[c_id]
        for g_id, sl in enumerate(slices):
            gd = sl.stop - sl.start
            gamma_g = higham_gamma(gd, UNIT_ROUNDOFF_F64)
            norms = np.linalg.norm(diff[:, sl], axis=1)
            max_norm = float(np.max(norms))
            max_norm_safe = max_norm * (1.0 + 4.0 * gamma_g) + float(gd) * SUBNORMAL_MIN_F32
            group_radii[c_id, g_id] = float(round_up_f64(max_norm_safe, steps=2))
    return group_radii


def compute_coordinate_intervals(
    weights_f64: np.ndarray,
    cluster_indices: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute outward-rounded float32 coordinate intervals [w_min, w_max] per cluster."""
    k = len(cluster_indices)
    d = weights_f64.shape[1]
    w_min = np.empty((k, d), dtype=np.float32)
    w_max = np.empty((k, d), dtype=np.float32)
    for c_id, idx in enumerate(cluster_indices):
        if len(idx) == 0:
            raise ValueError(f"Empty cluster {c_id}")
        rows = weights_f64[idx]
        w_min[c_id] = round_down_f32(np.min(rows, axis=0))
        w_max[c_id] = round_up_f32(np.max(rows, axis=0))
    return w_min, w_max


def compute_spherical_upper_bounds(
    h: np.ndarray,
    centroids: np.ndarray,
    radii: np.ndarray,
    ref_dtype: RefDType = "float32",
) -> np.ndarray:
    """E. Certified spherical cluster upper bound U_C^{sph}(h) in float64."""
    h64 = np.asarray(h, dtype=np.float64)
    c64 = np.asarray(centroids, dtype=np.float64)
    r64 = np.asarray(radii, dtype=np.float64)
    d = h64.shape[0]
    gamma_f64 = higham_gamma(d, UNIT_ROUNDOFF_F64)

    # Certified upper bound on ||h||_2
    h_norm = float(np.linalg.norm(h64))
    h_norm_safe = float(round_up_f64(h_norm * (1.0 + 4.0 * gamma_f64), steps=2))

    # Centroid dot products
    dots = c64 @ h64
    raw = dots + r64 * h_norm_safe

    # Triangle inequality upper bound on sum_k |w_{i,k}| * |h_k| <= (||c_C||_2 + r_C) * ||h||_2
    c_norms = np.linalg.norm(c64, axis=1)
    c_norms_safe = round_up_f64(c_norms * (1.0 + 4.0 * gamma_f64), steps=1)
    abs_bound = (c_norms_safe + r64) * h_norm_safe

    err = _ref_error_envelope(d, abs_bound, raw, ref_dtype)
    return round_up_f64(raw + err, steps=2)


def compute_grouped_upper_bounds(
    h: np.ndarray,
    centroids: np.ndarray,
    group_radii: np.ndarray,
    ref_dtype: RefDType = "float32",
) -> np.ndarray:
    """F. Certified grouped directional upper bound U_C^{grp}(h) in float64."""
    h64 = np.asarray(h, dtype=np.float64)
    c64 = np.asarray(centroids, dtype=np.float64)
    gr64 = np.asarray(group_radii, dtype=np.float64)
    d = h64.shape[0]
    num_groups = gr64.shape[1]
    slices = group_slices(d, num_groups)
    gamma_f64 = higham_gamma(d, UNIT_ROUNDOFF_F64)

    h_group_norms = np.empty(num_groups, dtype=np.float64)
    c_group_norms = np.empty((c64.shape[0], num_groups), dtype=np.float64)
    for g_id, sl in enumerate(slices):
        gd = sl.stop - sl.start
        gamma_g = higham_gamma(gd, UNIT_ROUNDOFF_F64)
        hn = float(np.linalg.norm(h64[sl]))
        h_group_norms[g_id] = float(round_up_f64(hn * (1.0 + 4.0 * gamma_g), steps=2))
        cn = np.linalg.norm(c64[:, sl], axis=1)
        c_group_norms[:, g_id] = round_up_f64(cn * (1.0 + 4.0 * gamma_g), steps=1)

    dots = c64 @ h64
    rad_term = gr64 @ h_group_norms
    raw = dots + rad_term

    # Certified bound on sum_k |w_{i,k}| * |h_k| via grouped triangle inequality
    abs_bound = (c_group_norms + gr64) @ h_group_norms
    abs_bound = round_up_f64(abs_bound * (1.0 + 2.0 * gamma_f64), steps=1)

    err = _ref_error_envelope(d, abs_bound, raw, ref_dtype)
    return round_up_f64(raw + err, steps=2)


def compute_interval_upper_bounds(
    h: np.ndarray,
    w_min: np.ndarray,
    w_max: np.ndarray,
    ref_dtype: RefDType = "float32",
) -> np.ndarray:
    """G. Certified coordinate interval upper bound U_C^{int}(h) in float64."""
    h64 = np.asarray(h, dtype=np.float64)
    lo = np.asarray(w_min, dtype=np.float64)
    hi = np.asarray(w_max, dtype=np.float64)
    d = h64.shape[0]
    gamma_f64 = higham_gamma(d, UNIT_ROUNDOFF_F64)

    pos_mask = h64 >= 0.0
    h_pos = np.where(pos_mask, h64, 0.0)
    h_neg = np.where(pos_mask, 0.0, h64)
    raw = hi @ h_pos + lo @ h_neg

    # Certified bound on sum_k |w_{i,k}| * |h_k| <= sum_k max(|w_min_k|, |w_max_k|) * |h_k|
    w_abs_max = np.maximum(np.abs(lo), np.abs(hi))
    abs_bound = w_abs_max @ np.abs(h64)
    abs_bound = round_up_f64(abs_bound * (1.0 + 2.0 * gamma_f64), steps=1)

    err = _ref_error_envelope(d, abs_bound, raw, ref_dtype)
    return round_up_f64(raw + err, steps=2)


def compute_hybrid_upper_bounds(
    h: np.ndarray,
    centroids: np.ndarray,
    radii: np.ndarray,
    group_radii: np.ndarray,
    w_min: np.ndarray,
    w_max: np.ndarray,
    ref_dtype: RefDType = "float32",
) -> np.ndarray:
    """H. Certified hierarchical hybrid bound: pointwise min of valid bounds."""
    u_sph = compute_spherical_upper_bounds(h, centroids, radii, ref_dtype=ref_dtype)
    u_grp = compute_grouped_upper_bounds(h, centroids, group_radii, ref_dtype=ref_dtype)
    u_int = compute_interval_upper_bounds(h, w_min, w_max, ref_dtype=ref_dtype)
    return np.minimum(np.minimum(u_sph, u_grp), u_int)
