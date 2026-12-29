from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional


class PolicyMode(str, Enum):
    MODE_A = "MODE_A"  # Strict Lossless
    MODE_B = "MODE_B"  # Quality Preserving (>=98% reasoning retention)
    MODE_C = "MODE_C"  # Quality First (>=95% reasoning retention)
    MODE_D = "MODE_D"  # Balanced (Pareto-optimal)
    MODE_E = "MODE_E"  # Max Speed
    MODE_F = "MODE_F"  # Min Memory
    MODE_G = "MODE_G"  # Min Energy
    MODE_H = "MODE_H"  # Extreme Edge


@dataclass(frozen=True)
class PolicySpec:
    mode: PolicyMode
    name: str
    description: str
    min_reasoning_retention_pct: float
    max_perplexity_delta_pct: float
    default_weight_bits: float
    kv_cache_bits: int
    requires_warning: bool
    target_objective: str


_POLICIES: Dict[PolicyMode, PolicySpec] = {
    PolicyMode.MODE_A: PolicySpec(
        mode=PolicyMode.MODE_A,
        name="Strict Lossless",
        description="Bit-exact preservation (FP16/BF16/ZipNN/DFloat11). Zero quality degradation.",
        min_reasoning_retention_pct=100.0,
        max_perplexity_delta_pct=0.0,
        default_weight_bits=16.0,
        kv_cache_bits=16,
        requires_warning=False,
        target_objective="lossless_fidelity",
    ),
    PolicyMode.MODE_B: PolicySpec(
        mode=PolicyMode.MODE_B,
        name="Quality Preserving",
        description=">=98% reasoning retention using Q5_K_M / RAMP-X adaptive mixed precision.",
        min_reasoning_retention_pct=98.0,
        max_perplexity_delta_pct=1.5,
        default_weight_bits=5.5,
        kv_cache_bits=8,
        requires_warning=False,
        target_objective="high_fidelity",
    ),
    PolicyMode.MODE_C: PolicySpec(
        mode=PolicyMode.MODE_C,
        name="Quality First",
        description=">=95% reasoning retention using Q4_K_M + QRE-X reasoning preservation.",
        min_reasoning_retention_pct=95.0,
        max_perplexity_delta_pct=3.5,
        default_weight_bits=4.5,
        kv_cache_bits=8,
        requires_warning=False,
        target_objective="reasoning_retention",
    ),
    PolicyMode.MODE_D: PolicySpec(
        mode=PolicyMode.MODE_D,
        name="Balanced (Pareto-Optimal)",
        description="Pareto-optimal trade-off: Q4_K_M weights + AKVM-X 2-bit KV cache.",
        min_reasoning_retention_pct=90.0,
        max_perplexity_delta_pct=6.0,
        default_weight_bits=4.25,
        kv_cache_bits=2,
        requires_warning=False,
        target_objective="pareto_balanced",
    ),
    PolicyMode.MODE_E: PolicySpec(
        mode=PolicyMode.MODE_E,
        name="Max Speed",
        description="Maximizes tokens/sec via aggressive 4-bit/3-bit quantization and 2-bit KV.",
        min_reasoning_retention_pct=82.0,
        max_perplexity_delta_pct=12.0,
        default_weight_bits=3.5,
        kv_cache_bits=2,
        requires_warning=True,
        target_objective="throughput",
    ),
    PolicyMode.MODE_F: PolicySpec(
        mode=PolicyMode.MODE_F,
        name="Min Memory",
        description="Minimizes RAM footprint (IQ3_XS / 3-bit + 2-bit KV) for tight memory envelopes.",
        min_reasoning_retention_pct=78.0,
        max_perplexity_delta_pct=16.0,
        default_weight_bits=3.0,
        kv_cache_bits=2,
        requires_warning=True,
        target_objective="memory_footprint",
    ),
    PolicyMode.MODE_G: PolicySpec(
        mode=PolicyMode.MODE_G,
        name="Min Energy",
        description="Minimizes memory bandwidth & compute energy per token on battery-powered devices.",
        min_reasoning_retention_pct=80.0,
        max_perplexity_delta_pct=14.0,
        default_weight_bits=3.25,
        kv_cache_bits=2,
        requires_warning=True,
        target_objective="energy_efficiency",
    ),
    PolicyMode.MODE_H: PolicySpec(
        mode=PolicyMode.MODE_H,
        name="Extreme Edge",
        description="Sub-3-bit extreme compression (2.0-2.5 bpw + 2-bit KV) for wearables/MCUs. High degradation risk.",
        min_reasoning_retention_pct=65.0,
        max_perplexity_delta_pct=30.0,
        default_weight_bits=2.25,
        kv_cache_bits=2,
        requires_warning=True,
        target_objective="extreme_edge",
    ),
}


class PolicyEngine:
    """MODE A-H Policy Engine for EDGE-LLM-X."""

    @staticmethod
    def get_policy(mode: PolicyMode | str) -> PolicySpec:
        if isinstance(mode, str):
            mode = PolicyMode(mode)
        return _POLICIES[mode]

    @staticmethod
    def list_policies() -> List[PolicySpec]:
        return list(_POLICIES.values())

    @staticmethod
    def select_for_constraints(
        min_retention_pct: float = 90.0,
        prefer_low_memory: bool = False,
    ) -> PolicySpec:
        candidates = [
            p for p in _POLICIES.values()
            if p.min_reasoning_retention_pct >= min_retention_pct
        ]
        if not candidates:
            return _POLICIES[PolicyMode.MODE_H]
        if prefer_low_memory:
            return min(candidates, key=lambda p: p.default_weight_bits)
        return max(candidates, key=lambda p: p.min_reasoning_retention_pct)
