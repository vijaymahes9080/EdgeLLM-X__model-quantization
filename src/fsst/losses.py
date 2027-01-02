"""Loss functions for Functional State-Space Transplantation (FSST)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite values (NaN/Inf) detected in {name}.")


@dataclass(frozen=True)
class LossBreakdown:
    """Explicit component breakdown returned by ``FunctionalResponseLoss``."""

    total: torch.Tensor
    output_mse: torch.Tensor
    response_cont_mse: torch.Tensor
    response_disc_mse: torch.Tensor
    logits_kl: torch.Tensor
    stability_penalty: torch.Tensor

    def as_float_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().cpu().item()),
            "output_mse": float(self.output_mse.detach().cpu().item()),
            "response_cont_mse": float(self.response_cont_mse.detach().cpu().item()),
            "response_disc_mse": float(self.response_disc_mse.detach().cpu().item()),
            "logits_kl": float(self.logits_kl.detach().cpu().item()),
            "stability_penalty": float(self.stability_penalty.detach().cpu().item()),
        }


class FunctionalResponseLoss(nn.Module):
    """Combined FSST objective with separate continuous/discrete response terms.

    Components:
        - ``L_output``: MSE between student and teacher block outputs.
        - ``L_response_cont``: MSE between ``Delta_student`` and ``Delta_teacher``
          for continuous embedding perturbations.
        - ``L_response_disc``: MSE between ``Delta_student`` and ``Delta_teacher``
          for discrete token-substitution perturbations.
        - ``L_logits``: Per-token KL divergence ``KL(p_teacher || p_student)``.
        - ``L_stability``: Spectral transition clamp margin + state-norm penalty.
    """

    def __init__(
        self,
        *,
        w_output: float = 1.0,
        w_response_cont: float = 0.0,
        w_response_disc: float = 0.0,
        w_logits: float = 0.0,
        w_stability: float = 0.0,
        target_max_a: float = 0.995,
        state_norm_cap: float = 10.0,
        kl_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if kl_temperature <= 0.0:
            raise ValueError("kl_temperature must be positive.")
        if not (0.0 < target_max_a < 1.0):
            raise ValueError("target_max_a must lie strictly in (0, 1).")
        if state_norm_cap <= 0.0:
            raise ValueError("state_norm_cap must be positive.")

        self.w_output = float(w_output)
        self.w_response_cont = float(w_response_cont)
        self.w_response_disc = float(w_response_disc)
        self.w_logits = float(w_logits)
        self.w_stability = float(w_stability)
        self.target_max_a = float(target_max_a)
        self.state_norm_cap = float(state_norm_cap)
        self.kl_temperature = float(kl_temperature)

    @staticmethod
    def _zero_like(ref: torch.Tensor | None) -> torch.Tensor:
        if ref is not None:
            return ref.new_zeros(())
        return torch.zeros(())

    def _compute_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        name: str,
    ) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"{name} shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}.")
        _require_finite(pred, f"{name} pred")
        _require_finite(target, f"{name} target")
        return F.mse_loss(pred.float(), target.float())

    def _compute_logits_kl(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"logits shape mismatch: {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}."
            )
        _require_finite(student_logits, "student_logits")
        _require_finite(teacher_logits, "teacher_logits")
        t = self.kl_temperature
        log_p_student = F.log_softmax(student_logits.float() / t, dim=-1)
        p_teacher = F.softmax(teacher_logits.float() / t, dim=-1)
        # Per-token KL averaged over batch and sequence dimensions.
        kl_per_token = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1)
        return kl_per_token.mean() * (t * t)

    def _compute_stability(
        self,
        transition_a: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
    ) -> torch.Tensor:
        penalty: torch.Tensor | None = None
        if transition_a is not None:
            _require_finite(transition_a, "transition_a")
            spectral_excess = F.relu(transition_a.float() - self.target_max_a).pow(2).mean()
            penalty = spectral_excess if penalty is None else penalty + spectral_excess
        if recurrent_state is not None:
            _require_finite(recurrent_state, "recurrent_state")
            state_rms = torch.sqrt(recurrent_state.float().pow(2).mean() + 1e-12)
            norm_excess = F.relu(state_rms - self.state_norm_cap).pow(2)
            penalty = norm_excess if penalty is None else penalty + norm_excess
        return penalty if penalty is not None else torch.zeros(())

    def compute(
        self,
        *,
        student_out: torch.Tensor | None = None,
        teacher_out: torch.Tensor | None = None,
        student_delta_cont: torch.Tensor | None = None,
        teacher_delta_cont: torch.Tensor | None = None,
        student_delta_disc: torch.Tensor | None = None,
        teacher_delta_disc: torch.Tensor | None = None,
        student_logits: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
        transition_a: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> LossBreakdown:
        ref = next(
            (
                t
                for t in (
                    student_out,
                    student_delta_cont,
                    student_delta_disc,
                    student_logits,
                    transition_a,
                    recurrent_state,
                )
                if t is not None
            ),
            None,
        )
        zero = self._zero_like(ref).float()

        if (student_out is None) != (teacher_out is None):
            raise ValueError("Both student_out and teacher_out must be provided together.")
        if (student_delta_cont is None) != (teacher_delta_cont is None):
            raise ValueError("Both student_delta_cont and teacher_delta_cont must be provided together.")
        if (student_delta_disc is None) != (teacher_delta_disc is None):
            raise ValueError("Both student_delta_disc and teacher_delta_disc must be provided together.")
        if (student_logits is None) != (teacher_logits is None):
            raise ValueError("Both student_logits and teacher_logits must be provided together.")

        output_mse = (
            self._compute_mse(student_out, teacher_out, "L_output")
            if student_out is not None and teacher_out is not None
            else zero
        )
        response_cont_mse = (
            self._compute_mse(student_delta_cont, teacher_delta_cont, "L_response_cont")
            if student_delta_cont is not None and teacher_delta_cont is not None
            else zero
        )
        response_disc_mse = (
            self._compute_mse(student_delta_disc, teacher_delta_disc, "L_response_disc")
            if student_delta_disc is not None and teacher_delta_disc is not None
            else zero
        )
        logits_kl = (
            self._compute_logits_kl(student_logits, teacher_logits)
            if student_logits is not None and teacher_logits is not None
            else zero
        )
        stability_penalty = (
            self._compute_stability(transition_a, recurrent_state)
            if (transition_a is not None or recurrent_state is not None)
            else zero
        )

        total = (
            self.w_output * output_mse
            + self.w_response_cont * response_cont_mse
            + self.w_response_disc * response_disc_mse
            + self.w_logits * logits_kl
            + self.w_stability * stability_penalty
        )
        _require_finite(total, "total loss")
        return LossBreakdown(
            total=total,
            output_mse=output_mse,
            response_cont_mse=response_cont_mse,
            response_disc_mse=response_disc_mse,
            logits_kl=logits_kl,
            stability_penalty=stability_penalty,
        )

    def forward(
        self,
        *,
        student_out: torch.Tensor | None = None,
        teacher_out: torch.Tensor | None = None,
        student_delta_cont: torch.Tensor | None = None,
        teacher_delta_cont: torch.Tensor | None = None,
        student_delta_disc: torch.Tensor | None = None,
        teacher_delta_disc: torch.Tensor | None = None,
        student_logits: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
        transition_a: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> LossBreakdown:
        return self.compute(
            student_out=student_out,
            teacher_out=teacher_out,
            student_delta_cont=student_delta_cont,
            teacher_delta_cont=teacher_delta_cont,
            student_delta_disc=student_delta_disc,
            teacher_delta_disc=teacher_delta_disc,
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            transition_a=transition_a,
            recurrent_state=recurrent_state,
        )
