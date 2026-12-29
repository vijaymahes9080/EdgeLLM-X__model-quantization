import pytest
from src.policy import (
    HardwareEnvelope,
    ModelSpec,
    PhysicalFeasibilityEngine,
    PolicyEngine,
    PolicyMode,
    QualityGateEngine,
)


def test_policy_engine_all_modes():
    policies = PolicyEngine.list_policies()
    assert len(policies) == 8
    modes = {p.mode for p in policies}
    assert modes == set(PolicyMode)

    mode_a = PolicyEngine.get_policy(PolicyMode.MODE_A)
    assert mode_a.min_reasoning_retention_pct == 100.0
    assert not mode_a.requires_warning

    mode_h = PolicyEngine.get_policy("MODE_H")
    assert mode_h.requires_warning


def test_physical_feasibility_pass_and_block():
    engine = PhysicalFeasibilityEngine()
    hw = HardwareEnvelope(
        device_name="TestLaptop",
        available_ram_mb=4096.0,
        total_ram_mb=16384.0,
        cpu_cores=8,
        memory_bandwidth_gb_s=40.0,
    )
    model = ModelSpec(name="Qwen2.5-1.5B", param_count_b=1.5, context_length=4096)

    res_d = engine.evaluate(hw, model, mode=PolicyMode.MODE_D)
    assert res_d.feasible is True
    assert res_d.headroom_mb > 0
    assert res_d.estimated_tok_s > 0

    # 7B FP16 (~14 GB) cannot fit in 4 GB RAM
    big_model = ModelSpec(name="Qwen2.5-7B", param_count_b=7.0, context_length=4096)
    res_a = engine.evaluate(hw, big_model, mode=PolicyMode.MODE_A)
    assert res_a.feasible is False
    assert len(res_a.blocking_reasons) >= 1
    assert res_a.headroom_mb < 0


def test_quality_gate_engine():
    gate = QualityGateEngine()
    # MODE_B requires >=98% retention
    pass_res = gate.evaluate(PolicyMode.MODE_B, reasoning_retention_pct=98.5, perplexity_delta_pct=1.0, is_feasible=True)
    assert pass_res.passed is True
    assert pass_res.gate_action == "PASS"

    fail_res = gate.evaluate(PolicyMode.MODE_B, reasoning_retention_pct=92.0, perplexity_delta_pct=1.0, is_feasible=True)
    assert fail_res.passed is False
    assert fail_res.gate_action == "BLOCK"

    warn_res = gate.evaluate(PolicyMode.MODE_E, reasoning_retention_pct=85.0, perplexity_delta_pct=8.0, is_feasible=True)
    assert warn_res.passed is True
    assert warn_res.gate_action == "WARN"
