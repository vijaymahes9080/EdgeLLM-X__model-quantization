"""EdgeLLM-X Functional State-Space Transplantation (FSST) package."""

from .contracts import (
    BlockSensitivityProfiler,
    FunctionalResponseLoss as FunctionalResponseLossProtocol,
    HybridArchitecturePlanner,
    StateSpaceTransplant,
    TeacherResponseCollector,
)
from .losses import FunctionalResponseLoss, LossBreakdown
from .ssm import (
    LinearAttentionBaseline,
    LinearAttentionState,
    SelectiveSSMTransplant,
    SSMState,
    breakeven_context_length,
    kv_cache_bytes_per_token,
)

__all__ = [
    "BlockSensitivityProfiler",
    "FunctionalResponseLoss",
    "FunctionalResponseLossProtocol",
    "HybridArchitecturePlanner",
    "LinearAttentionBaseline",
    "LinearAttentionState",
    "LossBreakdown",
    "SSMState",
    "SelectiveSSMTransplant",
    "StateSpaceTransplant",
    "TeacherResponseCollector",
    "breakeven_context_length",
    "kv_cache_bytes_per_token",
]
