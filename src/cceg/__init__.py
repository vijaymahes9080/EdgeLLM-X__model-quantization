"""CCEG — Context-Compiled Expert Graph (Gate 0 minimal probe)."""

from src.cceg.contracts import (
    BudgetControllerProtocol,
    ContextGraphCompilerProtocol,
    ExpertDemandProfilerProtocol,
    ExpertGraphProtocol,
    ExpertPartitionerProtocol,
    GraphExecutorProtocol,
)
from src.cceg.graph import (
    SUPPORTED_MODES,
    BudgetController,
    BudgetViolationError,
    ContextGraphCompiler,
    ExpertGraph,
    ExpertNode,
    GraphExecutor,
    InvalidGraphError,
)
from src.cceg.partitioner import (
    VALID_STRATEGIES,
    ActivationDemandProfiler,
    ExpertPartitioner,
    ReconstructionReport,
    SwiGLUExpertPartition,
    dense_swiglu,
    masked_swiglu,
    validate_full_reconstruction,
)

__all__ = [
    "ActivationDemandProfiler",
    "BudgetController",
    "BudgetControllerProtocol",
    "BudgetViolationError",
    "ContextGraphCompiler",
    "ContextGraphCompilerProtocol",
    "ExpertDemandProfilerProtocol",
    "ExpertGraph",
    "ExpertGraphProtocol",
    "ExpertNode",
    "ExpertPartitioner",
    "ExpertPartitionerProtocol",
    "GraphExecutor",
    "GraphExecutorProtocol",
    "InvalidGraphError",
    "ReconstructionReport",
    "SUPPORTED_MODES",
    "SwiGLUExpertPartition",
    "VALID_STRATEGIES",
    "dense_swiglu",
    "masked_swiglu",
    "validate_full_reconstruction",
]
