"""Hardware-aware Neural Program Compiler (NPC).

Extends the bounded NPC menu search (codex/npc_edge/npc/compiler.py) into a
true hardware-aware graph search. NEW IMPLEMENTATION - not in codex prior art.

Classification: All measurements are local unless labeled published.
No novelty or 32B equivalence established without independent verification.
"""

from .hardware_aware_compiler import (
    Allocation,
    Candidate,
    HardwareProfile,
    OpNode,
    allocate_global,
    deserialize_candidate,
    enumerate_graphs,
    probe_hardware,
    search_projection,
    serialize_candidate,
)

__all__ = [
    "HardwareProfile",
    "OpNode",
    "Candidate",
    "Allocation",
    "probe_hardware",
    "enumerate_graphs",
    "search_projection",
    "allocate_global",
    "serialize_candidate",
    "deserialize_candidate",
]
