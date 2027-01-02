"""Objective functions and stability diagnostics for ALR Gate 0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import count_parameters, tensor_storage_bytes


@dataclass
class LossWeights:
    """Weights for the composite ALR objective."""

    lambda_logits: float = 0.0
    lambda_hidden: float = 1.0
    lambda_transition: float = 0.5
    lambda_task: float = 0.0
    lambda_stability: float = 1e-3


@dataclass
class ALRLossOutput:
    """Breakdown of composite ALR loss terms."""

    total: torch.Tensor
    logits: torch.Tensor
    hidden: torch.Tensor
    transition: torch.Tensor
    task: torch.Tensor
    stability: torch.Tensor

    def as_float_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().item()),
            "logits": float(self.logits.detach().item()),
            "hidden": float(self.hidden.detach().item()),
            "transition": float(self.transition.detach().item()),
            "task": float(self.task.detach().item()),
            "stability": float(self.stability.detach().item()),
        }


class ALRDimensionAdapter(nn.Module):
    """Optional linear adapter between student and teacher hidden spaces.

    Always report ``extra_params`` and ``storage_bytes`` if retained at inference.
    """

    def __init__(self, in_dim: int, out_dim: int, *, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def extra_params(self) -> int:
        return count_parameters(self)

    def storage_bytes(self) -> int:
        return tensor_storage_bytes(self)


def compute_alr_loss(
    *,
    student_hidden_traj: list[torch.Tensor],
    teacher_hidden_traj: list[torch.Tensor],
    weights: LossWeights | None = None,
    student_logits: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    task_loss: torch.Tensor | None = None,
    adapter: nn.Module | None = None,
    stability_norm_cap: float = 100.0,
) -> ALRLossOutput:
    """Compute:
    L_total = lambda_logits * L_logits
            + lambda_hidden * L_hidden
            + lambda_transition * L_transition
            + lambda_task * L_task
            + lambda_stability * L_stability
    """
    w = weights or LossWeights()
    if len(student_hidden_traj) == 0 or len(teacher_hidden_traj) == 0:
        raise ValueError("student_hidden_traj and teacher_hidden_traj must be non-empty")
    if len(student_hidden_traj) != len(teacher_hidden_traj):
        raise ValueError(
            f"Trajectory length mismatch: student={len(student_hidden_traj)}, "
            f"teacher={len(teacher_hidden_traj)}"
        )

    device = student_hidden_traj[0].device
    dtype = student_hidden_traj[0].dtype
    zero = torch.zeros((), device=device, dtype=dtype)

    proj_student = [adapter(h) if adapter is not None else h for h in student_hidden_traj]

    # Hidden state matching across trajectory steps
    hidden_terms = [F.mse_loss(sh, th) for sh, th in zip(proj_student, teacher_hidden_traj)]
    l_hidden = torch.stack(hidden_terms).mean()

    # Transition delta matching: (h_{t+1} - h_t)
    if len(proj_student) >= 2:
        trans_terms = [
            F.mse_loss(
                proj_student[i] - proj_student[i - 1],
                teacher_hidden_traj[i] - teacher_hidden_traj[i - 1],
            )
            for i in range(1, len(proj_student))
        ]
        l_transition = torch.stack(trans_terms).mean()
    else:
        l_transition = zero

    # Optional logits KL distillation (per-token mean across all leading dims)
    if student_logits is not None and teacher_logits is not None and w.lambda_logits > 0:
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"Logits shape mismatch: student={tuple(student_logits.shape)}, "
                f"teacher={tuple(teacher_logits.shape)}"
            )
        vocab = student_logits.shape[-1]
        log_p = F.log_softmax(student_logits.float().reshape(-1, vocab), dim=-1)
        q = F.softmax(teacher_logits.float().reshape(-1, vocab), dim=-1)
        l_logits = F.kl_div(log_p, q, reduction="batchmean").to(dtype=dtype)
    else:
        l_logits = zero

    l_task = task_loss.to(device=device, dtype=dtype) if task_loss is not None else zero

    # Stability regularizer penalizing excessive hidden-state norm growth
    norms = torch.stack([h.float().norm(dim=-1).mean() for h in student_hidden_traj])
    ratio = norms[-1] / (norms[0].clamp_min(1e-6))
    excess_ratio = F.relu(ratio - 1.5) ** 2
    excess_norm = F.relu(norms.max() - stability_norm_cap) ** 2
    l_stability = (excess_ratio + 1e-4 * excess_norm).to(dtype=dtype)

    total = (
        w.lambda_logits * l_logits
        + w.lambda_hidden * l_hidden
        + w.lambda_transition * l_transition
        + w.lambda_task * l_task
        + w.lambda_stability * l_stability
    )
    return ALRLossOutput(
        total=total,
        logits=l_logits,
        hidden=l_hidden,
        transition=l_transition,
        task=l_task,
        stability=l_stability,
    )


def hidden_norm_growth(trajectory_h: list[torch.Tensor]) -> dict[str, object]:
    """Summarize L2 hidden-state norm evolution from t=1 to t=T."""
    if not trajectory_h:
        raise ValueError("trajectory_h must be non-empty")
    norms = [float(h.detach().float().norm(dim=-1).mean().item()) for h in trajectory_h]
    first = max(norms[0], 1e-12)
    return {
        "norms": norms,
        "growth_ratio": float(norms[-1] / first),
        "max_norm": float(max(norms)),
    }


def trajectory_metrics(
    student_traj: list[torch.Tensor],
    teacher_traj: list[torch.Tensor],
) -> dict[str, float]:
    """Compute held-out MSE and cosine similarity over recurrent trajectory."""
    if len(student_traj) == 0 or len(student_traj) != len(teacher_traj):
        raise ValueError("Trajectories must be non-empty and have matching length")
    mses: list[float] = []
    cosines: list[float] = []
    for sh, th in zip(student_traj, teacher_traj):
        sf = sh.detach().float()
        tf = th.detach().float()
        mses.append(float(F.mse_loss(sf, tf).item()))
        cos = F.cosine_similarity(sf.reshape(-1, sf.shape[-1]), tf.reshape(-1, tf.shape[-1]), dim=-1)
        cosines.append(float(cos.mean().item()))
    return {
        "final_mse": mses[-1],
        "mean_mse": float(sum(mses) / len(mses)),
        "final_cosine": cosines[-1],
        "mean_cosine": float(sum(cosines) / len(cosines)),
    }


@torch.no_grad()
def estimate_jacobian_spectral_norm(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    num_power_iters: int = 8,
    eps: float = 1e-3,
    seed: int = 0,
) -> float:
    """Finite-difference power-iteration proxy for largest singular value of J_fn(x).

    Runs completely without autograd so it is fast on CPU-only inference.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_f = x.detach().float()
    base = fn(x_f).detach().float()
    v = torch.randn(x_f.shape, generator=gen, dtype=torch.float32).to(x_f.device)
    v_norm = v.norm().clamp_min(1e-12)
    v = v / v_norm

    sigma = 0.0
    for _ in range(max(1, num_power_iters)):
        y_plus = fn(x_f + eps * v).detach().float()
        jv = (y_plus - base) / eps
        jv_norm = float(jv.norm().item())
        if jv_norm < 1e-12:
            return 0.0
        sigma = jv_norm
        # Symmetrized directional proxy using Jv projected back to input shape
        if jv.shape == x_f.shape:
            v = jv / jv_norm
        else:
            break
    return float(sigma)
