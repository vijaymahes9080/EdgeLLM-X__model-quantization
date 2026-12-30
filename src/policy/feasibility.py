from dataclasses import dataclass, field
from typing import List, Optional
from .mode_engine import PolicyEngine, PolicyMode


@dataclass
class ModelSpec:
    name: str
    param_count_b: float
    context_length: int = 4096
    hidden_size: int = 2048
    num_layers: int = 28
    kv_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 151936


@dataclass
class HardwareEnvelope:
    device_name: str
    available_ram_mb: float
    total_ram_mb: float
    cpu_cores: int
    has_gpu: bool = False
    vram_mb: float = 0.0
    memory_bandwidth_gb_s: float = 40.0  # Typical dual-channel DDR4/DDR5 laptop


@dataclass
class FeasibilityResult:
    feasible: bool
    mode: PolicyMode
    weight_memory_mb: float
    kv_cache_mb: float
    activation_overhead_mb: float
    total_memory_mb: float
    available_ram_mb: float
    headroom_mb: float
    estimated_tok_s: float
    estimated_ttft_ms: float
    warnings: List[str] = field(default_factory=list)
    blocking_reasons: List[str] = field(default_factory=list)
    recommended_mode: PolicyMode = PolicyMode.MODE_D
    max_safe_ctx: int = 0


class PhysicalFeasibilityEngine:
    """Evaluates whether a model + policy mode fits within physical hardware constraints."""

    K4V2_EFFECTIVE_BITS: float = 3.50  # (4 + 32/64 + 2 + 32/64) / 2 = 3.50 bits/elem at G=64

    def compute_max_safe_ctx(
        self,
        hardware: HardwareEnvelope,
        model: ModelSpec,
        mode: PolicyMode | str = PolicyMode.MODE_H,
        weight_bits: Optional[float] = None,
        kv_bits: Optional[float] = None,
        kv_scheme: Optional[str] = "K4V2",
    ) -> int:
        """Compute maximum safe context length fitting within the hardware budget."""
        policy = PolicyEngine.get_policy(mode)
        eff_weight_bits = weight_bits if weight_bits is not None else policy.default_weight_bits
        if kv_scheme and kv_scheme.upper() == "K4V2":
            eff_kv_bits = self.K4V2_EFFECTIVE_BITS
        else:
            eff_kv_bits = kv_bits if kv_bits is not None else float(policy.kv_cache_bits)

        weight_memory_mb = (model.param_count_b * 1e9 * (eff_weight_bits / 8.0)) / (1024.0 * 1024.0)
        activation_overhead_mb = max(128.0, weight_memory_mb * 0.12)
        effective_budget_mb = (
            hardware.vram_mb if (hardware.has_gpu and hardware.vram_mb > 0) else hardware.available_ram_mb
        )
        remaining_mb = max(0.0, effective_budget_mb - weight_memory_mb - activation_overhead_mb)
        bytes_per_token = 2.0 * model.num_layers * model.kv_heads * model.head_dim * (eff_kv_bits / 8.0)
        if bytes_per_token <= 0:
            return 0
        return int((remaining_mb * 1024.0 * 1024.0) / bytes_per_token)

    def evaluate(
        self,
        hardware: HardwareEnvelope,
        model: ModelSpec,
        mode: PolicyMode | str = PolicyMode.MODE_D,
        weight_bits: Optional[float] = None,
        kv_bits: Optional[float] = None,
        kv_scheme: Optional[str] = None,
    ) -> FeasibilityResult:
        policy = PolicyEngine.get_policy(mode)
        eff_weight_bits = weight_bits if weight_bits is not None else policy.default_weight_bits
        if kv_scheme and kv_scheme.upper() == "K4V2":
            eff_kv_bits = self.K4V2_EFFECTIVE_BITS
        else:
            eff_kv_bits = kv_bits if kv_bits is not None else policy.kv_cache_bits

        if eff_weight_bits <= 0 or eff_kv_bits <= 0:
            raise ValueError("weight_bits and kv_bits must be positive.")
        if model.param_count_b <= 0 or model.context_length <= 0:
            raise ValueError("model.param_count_b and model.context_length must be positive.")

        # Weight memory: params * (bits / 8) -> bytes -> MB
        weight_memory_mb = (model.param_count_b * 1e9 * (eff_weight_bits / 8.0)) / (1024.0 * 1024.0)

        # KV cache: 2 (K+V) * num_layers * kv_heads * head_dim * context_length * (kv_bits / 8)
        kv_bytes = (
            2.0
            * model.num_layers
            * model.kv_heads
            * model.head_dim
            * model.context_length
            * (eff_kv_bits / 8.0)
        )
        kv_cache_mb = kv_bytes / (1024.0 * 1024.0)

        # Activation & runtime scratchpad overhead (~12% of weight memory + 128 MB base)
        activation_overhead_mb = max(128.0, weight_memory_mb * 0.12)

        total_memory_mb = weight_memory_mb + kv_cache_mb + activation_overhead_mb
        effective_budget_mb = hardware.vram_mb if (hardware.has_gpu and hardware.vram_mb > 0) else hardware.available_ram_mb
        headroom_mb = effective_budget_mb - total_memory_mb

        # Bandwidth-bound token generation estimate: tok/s ~= bandwidth / weight_bytes_per_token
        weight_gb = weight_memory_mb / 1024.0
        bw_gb_s = max(5.0, hardware.memory_bandwidth_gb_s)
        estimated_tok_s = round((bw_gb_s / max(0.05, weight_gb)) * 0.72, 2)
        estimated_ttft_ms = round(max(15.0, (model.param_count_b * 120.0) / max(1, hardware.cpu_cores) * (eff_weight_bits / 4.0)), 2)

        warnings: List[str] = []
        blocking_reasons: List[str] = []

        if policy.requires_warning:
            warnings.append(
                f"{policy.mode.value} ({policy.name}) trades off reasoning fidelity "
                f"(min retention {policy.min_reasoning_retention_pct}%)."
            )

        if headroom_mb < 0:
            blocking_reasons.append(
                f"MEMORY_BUDGET_EXCEEDED: Insufficient memory: requires {total_memory_mb:.1f} MB, "
                f"but only {effective_budget_mb:.1f} MB available (shortfall {abs(headroom_mb):.1f} MB)."
            )
        elif headroom_mb < 512.0:
            warnings.append(
                f"Tight memory headroom ({headroom_mb:.1f} MB). OS paging or OOM risk under load."
            )

        feasible = len(blocking_reasons) == 0

        # Recommend a feasible mode if current is infeasible
        recommended = policy.mode
        if not feasible:
            for candidate in [
                PolicyMode.MODE_B,
                PolicyMode.MODE_C,
                PolicyMode.MODE_D,
                PolicyMode.MODE_E,
                PolicyMode.MODE_F,
                PolicyMode.MODE_H,
            ]:
                c_pol = PolicyEngine.get_policy(candidate)
                c_w = (model.param_count_b * 1e9 * (c_pol.default_weight_bits / 8.0)) / (1024.0 * 1024.0)
                c_kv = (2.0 * model.num_layers * model.kv_heads * model.head_dim * model.context_length * (c_pol.kv_cache_bits / 8.0)) / (1024.0 * 1024.0)
                c_tot = c_w + c_kv + max(128.0, c_w * 0.12)
                if c_tot <= effective_budget_mb:
                    recommended = candidate
                    break
            else:
                recommended = PolicyMode.MODE_H

        max_safe_ctx = self.compute_max_safe_ctx(
            hardware=hardware,
            model=model,
            mode=policy.mode,
            weight_bits=eff_weight_bits,
            kv_bits=eff_kv_bits,
            kv_scheme=kv_scheme,
        )

        return FeasibilityResult(
            feasible=feasible,
            mode=policy.mode,
            weight_memory_mb=round(weight_memory_mb, 2),
            kv_cache_mb=round(kv_cache_mb, 2),
            activation_overhead_mb=round(activation_overhead_mb, 2),
            total_memory_mb=round(total_memory_mb, 2),
            available_ram_mb=round(effective_budget_mb, 2),
            headroom_mb=round(headroom_mb, 2),
            estimated_tok_s=estimated_tok_s,
            estimated_ttft_ms=estimated_ttft_ms,
            warnings=warnings,
            blocking_reasons=blocking_reasons,
            recommended_mode=recommended,
            max_safe_ctx=max_safe_ctx,
        )
