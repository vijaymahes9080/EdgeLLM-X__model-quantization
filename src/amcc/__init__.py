"""EdgeLLM-X Activation-Manifold Coordinate Compression (AMCC) package.

Provides bounded-batch residual activation profiling, Hutchinson VJP
sensitivity estimation (never materializing the full Jacobian), equal-width
orthogonal/sliced coordinate selection (random, SliceGPT PCA, AMCC-B
sensitivity-aware, and shuffled negative control), and native narrow
Qwen2DecoderLayer conversion with exact RMSNorm gamma folding.
"""

from .contracts import (
    ActivationProfilerProtocol,
    ConversionReport,
    CoordinateBasis,
    CoordinateSelectorProtocol,
    NativeBlockConverterProtocol,
    SensitivityEstimatorProtocol,
    SensitivitySketch,
)
from .core import (
    ActivationProfiler,
    CoordinateSelector,
    NativeBlockConverter,
    NativeNarrowGroupWrapper,
    NativeNarrowQwen2Layer,
    SensitivityEstimator,
    UnitRMSNorm,
    count_module_tensor_bytes,
)

__all__ = [
    "ActivationProfiler",
    "ActivationProfilerProtocol",
    "ConversionReport",
    "CoordinateBasis",
    "CoordinateSelector",
    "CoordinateSelectorProtocol",
    "NativeBlockConverter",
    "NativeBlockConverterProtocol",
    "NativeNarrowGroupWrapper",
    "NativeNarrowQwen2Layer",
    "SensitivityEstimator",
    "SensitivityEstimatorProtocol",
    "SensitivitySketch",
    "UnitRMSNorm",
    "count_module_tensor_bytes",
]
