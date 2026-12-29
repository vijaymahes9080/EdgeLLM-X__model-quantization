from dataclasses import dataclass, field
from typing import List
from .mode_engine import PolicyEngine, PolicyMode


@dataclass
class QualityGateResult:
    passed: bool
    mode: PolicyMode
    gate_action: str  # "PASS", "WARN", "BLOCK"
    reasoning_retention_pct: float
    perplexity_delta_pct: float
    warnings: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)


class QualityGateEngine:
    """Enforces MODE A-H quality & physical feasibility gates."""

    def evaluate(
        self,
        mode: PolicyMode | str,
        reasoning_retention_pct: float,
        perplexity_delta_pct: float,
        is_feasible: bool = True,
    ) -> QualityGateResult:
        policy = PolicyEngine.get_policy(mode)
        warnings: List[str] = []
        blocking_reasons: List[str] = []

        if not is_feasible:
            blocking_reasons.append("Physical feasibility check failed (insufficient memory/hardware envelope).")

        if reasoning_retention_pct < policy.min_reasoning_retention_pct:
            blocking_reasons.append(
                f"Reasoning retention {reasoning_retention_pct:.1f}% is below {policy.mode.value} "
                f"minimum ({policy.min_reasoning_retention_pct:.1f}%)."
            )

        if perplexity_delta_pct > policy.max_perplexity_delta_pct:
            blocking_reasons.append(
                f"Perplexity delta +{perplexity_delta_pct:.2f}% exceeds {policy.mode.value} "
                f"maximum (+{policy.max_perplexity_delta_pct:.2f}%)."
            )

        if policy.requires_warning:
            warnings.append(
                f"{policy.mode.value} ({policy.name}) active: explicit quality degradation warning acknowledged."
            )

        if blocking_reasons:
            gate_action = "BLOCK"
            passed = False
        elif warnings:
            gate_action = "WARN"
            passed = True
        else:
            gate_action = "PASS"
            passed = True

        return QualityGateResult(
            passed=passed,
            mode=policy.mode,
            gate_action=gate_action,
            reasoning_retention_pct=round(reasoning_retention_pct, 2),
            perplexity_delta_pct=round(perplexity_delta_pct, 2),
            warnings=warnings,
            blocking_reasons=blocking_reasons,
        )
