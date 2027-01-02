"""Context-compiled expert graph, budget controller, compiler, and executor."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from src.cceg.partitioner import SwiGLUExpertPartition, dense_swiglu, masked_swiglu

SUPPORTED_MODES: tuple[str, ...] = (
    "B0",
    "B3",
    "Global-Freq",
    "B8",
    "B9",
    "B5-Oracle",
)


class BudgetViolationError(RuntimeError):
    """Raised when an ExpertGraph exceeds configured BudgetController limits."""


class InvalidGraphError(ValueError):
    """Raised when an ExpertGraph fails structural or dependency validation."""


@dataclass(frozen=True)
class ExpertNode:
    """Single active expert node within a compiled ExpertGraph."""

    node_id: str
    layer_idx: int
    expert_idx: int
    channel_indices: tuple[int, ...]
    resident_bytes: int
    score: float = 0.0
    dependencies: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "layer_idx": self.layer_idx,
            "expert_idx": self.expert_idx,
            "channel_indices": list(self.channel_indices),
            "resident_bytes": self.resident_bytes,
            "score": self.score,
            "dependencies": list(self.dependencies),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExpertNode":
        return cls(
            node_id=str(data["node_id"]),
            layer_idx=int(data["layer_idx"]),
            expert_idx=int(data["expert_idx"]),
            channel_indices=tuple(int(c) for c in data["channel_indices"]),
            resident_bytes=int(data["resident_bytes"]),
            score=float(data.get("score", 0.0)),
            dependencies=tuple(str(d) for d in data.get("dependencies", ())),
        )


@dataclass(frozen=True)
class ExpertGraph:
    """Compiled expert execution graph spanning one or more transformer layers."""

    graph_id: str
    mode: str
    active_fraction: float
    nodes: tuple[ExpertNode, ...]
    dependencies: dict[str, tuple[str, ...]]
    resident_bytes: int
    allowed_transitions: tuple[str, ...] = ()
    diagnostic_only: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Build internal quick-lookup caches using object.__setattr__ because frozen.
        by_layer: dict[int, list[ExpertNode]] = {}
        for node in self.nodes:
            by_layer.setdefault(node.layer_idx, []).append(node)
        channels_map: dict[int, tuple[int, ...]] = {}
        experts_map: dict[int, tuple[int, ...]] = {}
        for layer_idx, layer_nodes in by_layer.items():
            experts_map[layer_idx] = tuple(sorted(n.expert_idx for n in layer_nodes))
            chs: list[int] = []
            for n in layer_nodes:
                chs.extend(n.channel_indices)
            channels_map[layer_idx] = tuple(sorted(chs))
        object.__setattr__(self, "_layer_experts", experts_map)
        object.__setattr__(self, "_layer_channels", channels_map)

    @property
    def layer_indices(self) -> tuple[int, ...]:
        experts_map: dict[int, tuple[int, ...]] = object.__getattribute__(
            self, "_layer_experts"
        )
        return tuple(sorted(experts_map.keys()))

    def active_experts(self, layer_idx: int) -> tuple[int, ...]:
        experts_map: dict[int, tuple[int, ...]] = object.__getattribute__(
            self, "_layer_experts"
        )
        return experts_map.get(layer_idx, ())

    def active_channels(self, layer_idx: int) -> tuple[int, ...]:
        channels_map: dict[int, tuple[int, ...]] = object.__getattribute__(
            self, "_layer_channels"
        )
        return channels_map.get(layer_idx, ())

    def validate(self) -> tuple[bool, list[str]]:
        """Validate graph structure, uniqueness, byte accounting, and DAG order."""
        errors: list[str] = []
        if not self.graph_id:
            errors.append("graph_id must be non-empty")
        if self.mode not in SUPPORTED_MODES:
            errors.append(f"Unsupported mode {self.mode!r}")
        if not (0.0 <= self.active_fraction <= 1.0) or math.isnan(self.active_fraction):
            errors.append(f"active_fraction={self.active_fraction} must be in [0, 1]")
        if self.resident_bytes < 0:
            errors.append(f"resident_bytes={self.resident_bytes} must be non-negative")
        if self.mode == "B5-Oracle" and not self.diagnostic_only:
            errors.append("B5-Oracle graphs must be flagged diagnostic_only=True")

        node_map: dict[str, ExpertNode] = {}
        seen_layer_expert: set[tuple[int, int]] = set()
        seen_layer_channel: dict[int, set[int]] = {}
        sum_bytes = 0

        for node in self.nodes:
            if node.node_id in node_map:
                errors.append(f"Duplicate node_id {node.node_id!r}")
                continue
            node_map[node.node_id] = node

            if node.layer_idx < 0:
                errors.append(
                    f"Node {node.node_id} has negative layer_idx {node.layer_idx}"
                )

            key = (node.layer_idx, node.expert_idx)
            if key in seen_layer_expert:
                errors.append(
                    f"Duplicate expert {node.expert_idx} in layer {node.layer_idx}"
                )
            seen_layer_expert.add(key)

            if node.resident_bytes < 0:
                errors.append(f"Node {node.node_id} has negative resident_bytes")
            sum_bytes += node.resident_bytes

            layer_ch = seen_layer_channel.setdefault(node.layer_idx, set())
            for ch in node.channel_indices:
                if ch < 0:
                    errors.append(f"Node {node.node_id} has negative channel index {ch}")
                if ch in layer_ch:
                    errors.append(
                        f"Duplicate channel {ch} in layer {node.layer_idx} (node {node.node_id})"
                    )
                layer_ch.add(ch)

        if sum_bytes != self.resident_bytes:
            errors.append(
                f"resident_bytes mismatch: graph={self.resident_bytes} vs sum(nodes)={sum_bytes}"
            )

        # Dependency validity and strict forward-layer DAG property
        # (validate both graph.dependencies and per-node node.dependencies)
        all_dep_sources: set[str] = set(self.dependencies.keys()) | set(node_map.keys())
        for src_id in sorted(all_dep_sources):
            if src_id not in node_map:
                errors.append(f"Dependency source {src_id!r} not in nodes")
                continue
            src_node = node_map[src_id]
            src_layer = src_node.layer_idx
            graph_deps = self.dependencies.get(src_id, ())
            combined_deps = list(graph_deps) + [
                d for d in src_node.dependencies if d not in graph_deps
            ]
            for dep_id in combined_deps:
                if dep_id not in node_map:
                    errors.append(
                        f"Node {src_id!r} depends on missing node {dep_id!r}"
                    )
                elif dep_id == src_id:
                    errors.append(f"Self-dependency on node {src_id!r}")
                elif node_map[dep_id].layer_idx >= src_layer:
                    errors.append(
                        f"Non-DAG dependency: {src_id!r} (L{src_layer}) -> "
                        f"{dep_id!r} (L{node_map[dep_id].layer_idx})"
                    )

        return (len(errors) == 0, errors)

    def signature(self) -> str:
        """Deterministic SHA-256 fingerprint of active routing & mode."""
        payload = {
            "mode": self.mode,
            "active_fraction": round(float(self.active_fraction), 8),
            "diagnostic_only": bool(self.diagnostic_only),
            "layers": {
                str(l): list(self.active_channels(l)) for l in self.layer_indices
            },
            "resident_bytes": self.resident_bytes,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "mode": self.mode,
            "active_fraction": float(self.active_fraction),
            "nodes": [n.to_dict() for n in self.nodes],
            "dependencies": {k: list(v) for k, v in self.dependencies.items()},
            "resident_bytes": int(self.resident_bytes),
            "allowed_transitions": list(self.allowed_transitions),
            "diagnostic_only": bool(self.diagnostic_only),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExpertGraph":
        nodes = tuple(ExpertNode.from_dict(n) for n in data["nodes"])
        deps = {
            str(k): tuple(str(x) for x in v)
            for k, v in dict(data.get("dependencies", {})).items()
        }
        return cls(
            graph_id=str(data["graph_id"]),
            mode=str(data["mode"]),
            active_fraction=float(data["active_fraction"]),
            nodes=nodes,
            dependencies=deps,
            resident_bytes=int(data["resident_bytes"]),
            allowed_transitions=tuple(
                str(t) for t in data.get("allowed_transitions", ())
            ),
            diagnostic_only=bool(data.get("diagnostic_only", False)),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ExpertGraph":
        return cls.from_dict(json.loads(text))


class BudgetController:
    """Enforces resident-byte and per-layer expert count budgets."""

    def __init__(
        self,
        max_resident_bytes: int,
        *,
        max_active_experts_per_layer: int | None = None,
    ) -> None:
        if max_resident_bytes < 0:
            raise ValueError("max_resident_bytes must be non-negative")
        if max_active_experts_per_layer is not None and max_active_experts_per_layer < 0:
            raise ValueError("max_active_experts_per_layer must be non-negative")
        self.max_resident_bytes = int(max_resident_bytes)
        self.max_active_experts_per_layer = (
            int(max_active_experts_per_layer)
            if max_active_experts_per_layer is not None
            else None
        )
        self._current_resident_bytes = 0
        self._peak_resident_bytes = 0
        self._admissions = 0
        self._rejections = 0

    def admit(self, graph: ExpertGraph) -> tuple[bool, str]:
        ok, errors = graph.validate()
        if not ok:
            self._rejections += 1
            return False, f"invalid_graph: {'; '.join(errors)}"
        if graph.resident_bytes > self.max_resident_bytes:
            self._rejections += 1
            return (
                False,
                f"resident_bytes={graph.resident_bytes} exceeds limit={self.max_resident_bytes}",
            )
        if self.max_active_experts_per_layer is not None:
            for layer_idx in graph.layer_indices:
                count = len(graph.active_experts(layer_idx))
                if count > self.max_active_experts_per_layer:
                    self._rejections += 1
                    return (
                        False,
                        f"layer {layer_idx} active_experts={count} exceeds "
                        f"limit={self.max_active_experts_per_layer}",
                    )
        self._admissions += 1
        return True, "ok"

    def enforce(self, graph: ExpertGraph) -> None:
        ok, reason = self.admit(graph)
        if not ok:
            raise BudgetViolationError(f"Budget check failed for {graph.graph_id}: {reason}")

    def set_resident(self, resident_bytes: int) -> None:
        if resident_bytes < 0:
            raise ValueError("resident_bytes must be non-negative")
        if resident_bytes > self.max_resident_bytes:
            raise BudgetViolationError(
                f"resident_bytes={resident_bytes} exceeds limit={self.max_resident_bytes}"
            )
        self._current_resident_bytes = int(resident_bytes)
        if self._current_resident_bytes > self._peak_resident_bytes:
            self._peak_resident_bytes = self._current_resident_bytes

    def reset(self) -> None:
        self._current_resident_bytes = 0

    def report(self) -> dict[str, Any]:
        util = (
            float(self._peak_resident_bytes) / float(self.max_resident_bytes)
            if self.max_resident_bytes > 0
            else 0.0
        )
        return {
            "max_resident_bytes": self.max_resident_bytes,
            "max_active_experts_per_layer": self.max_active_experts_per_layer,
            "current_resident_bytes": self._current_resident_bytes,
            "peak_resident_bytes": self._peak_resident_bytes,
            "peak_utilization": util,
            "admissions": self._admissions,
            "rejections": self._rejections,
        }


class ContextGraphCompiler:
    """Compiles static, segment-refreshing, baseline, and oracle expert graphs.

    All deployable modes (``B8``, ``B9``, ``Global-Freq``, ``B3``) operate
    strictly on the causal scores passed by the caller. ``B5-Oracle`` is
    explicitly flagged ``diagnostic_only=True``.
    """

    def __init__(
        self,
        partitions: Mapping[int, SwiGLUExpertPartition],
        *,
        budget_controller: BudgetController | None = None,
    ) -> None:
        if not partitions:
            raise ValueError("partitions must be non-empty")
        self.partitions: dict[int, SwiGLUExpertPartition] = dict(sorted(partitions.items()))
        self.budget_controller = budget_controller

    def _select_expert_ids(
        self,
        layer_idx: int,
        part: SwiGLUExpertPartition,
        *,
        mode: str,
        active_fraction: float,
        scores: torch.Tensor | None,
        seed: int,
    ) -> list[int]:
        if mode == "B0" or active_fraction >= 1.0:
            return list(range(part.num_experts))
        if active_fraction <= 0.0:
            return []

        k = max(1, min(part.num_experts, int(round(part.num_experts * active_fraction))))
        if mode == "B3":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) + int(layer_idx) * 7919)
            perm = torch.randperm(part.num_experts, generator=gen)[:k].tolist()
            return sorted(perm)

        if scores is None:
            raise ValueError(f"Mode {mode!r} requires scores for layer {layer_idx}")
        sc = scores.detach().float().cpu()
        if sc.shape == (part.num_experts,):
            expert_scores = sc
        elif sc.shape == (part.intermediate_size,):
            expert_scores = torch.empty(part.num_experts, dtype=torch.float32)
            for e_idx, group in enumerate(part.expert_indices):
                idx = torch.tensor(group, dtype=torch.long)
                expert_scores[e_idx] = sc.index_select(0, idx).mean()
        else:
            raise ValueError(
                f"Layer {layer_idx} scores shape {tuple(sc.shape)} matches neither "
                f"num_experts={part.num_experts} nor intermediate_size={part.intermediate_size}"
            )
        topk = torch.topk(expert_scores, k=k, largest=True, sorted=True).indices.tolist()
        return sorted(int(i) for i in topk)

    def compile_static(
        self,
        *,
        mode: str,
        active_fraction: float,
        layer_scores: Mapping[int, torch.Tensor] | None = None,
        seed: int = 0,
        graph_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExpertGraph:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
        if not (0.0 <= active_fraction <= 1.0):
            raise ValueError(f"active_fraction={active_fraction} must be in [0, 1]")

        nodes: list[ExpertNode] = []
        dependencies: dict[str, tuple[str, ...]] = {}
        prev_layer_node_ids: tuple[str, ...] = ()
        total_bytes = 0

        for layer_idx, part in self.partitions.items():
            scores = layer_scores.get(layer_idx) if layer_scores is not None else None
            selected = self._select_expert_ids(
                layer_idx,
                part,
                mode=mode,
                active_fraction=active_fraction,
                scores=scores,
                seed=seed,
            )

            layer_node_ids: list[str] = []
            # Precompute expert score values for node metadata
            sc_vec: torch.Tensor | None = None
            if scores is not None:
                sc_cpu = scores.detach().float().cpu()
                if sc_cpu.shape == (part.num_experts,):
                    sc_vec = sc_cpu
                elif sc_cpu.shape == (part.intermediate_size,):
                    sc_vec = torch.tensor(
                        [
                            float(
                                sc_cpu.index_select(
                                    0, torch.tensor(g, dtype=torch.long)
                                ).mean()
                            )
                            for g in part.expert_indices
                        ],
                        dtype=torch.float32,
                    )

            for e_idx in selected:
                node_id = f"L{layer_idx}_E{e_idx}"
                node_bytes = part.expert_bytes[e_idx]
                node_score = float(sc_vec[e_idx].item()) if sc_vec is not None else 0.0
                node = ExpertNode(
                    node_id=node_id,
                    layer_idx=layer_idx,
                    expert_idx=e_idx,
                    channel_indices=part.expert_indices[e_idx],
                    resident_bytes=node_bytes,
                    score=node_score,
                    dependencies=prev_layer_node_ids,
                )
                nodes.append(node)
                if prev_layer_node_ids:
                    dependencies[node_id] = prev_layer_node_ids
                layer_node_ids.append(node_id)
                total_bytes += node_bytes

            prev_layer_node_ids = tuple(layer_node_ids)

        allowed_transitions: tuple[str, ...]
        if mode in ("B0", "B3", "Global-Freq", "B8"):
            allowed_transitions = ()
        elif mode == "B9":
            allowed_transitions = ("B9",)
        else:
            allowed_transitions = ("B5-Oracle",)

        gid = graph_id or f"{mode}_f{active_fraction:.3f}"
        meta = dict(metadata or {})
        meta.setdefault("num_layers", len(self.partitions))

        graph = ExpertGraph(
            graph_id=gid,
            mode=mode,
            active_fraction=float(active_fraction),
            nodes=tuple(nodes),
            dependencies=dependencies,
            resident_bytes=total_bytes,
            allowed_transitions=allowed_transitions,
            diagnostic_only=(mode == "B5-Oracle"),
            metadata=meta,
        )

        ok, errors = graph.validate()
        if not ok:
            raise InvalidGraphError(f"Compiled invalid graph {gid}: {errors}")

        if self.budget_controller is not None:
            self.budget_controller.enforce(graph)

        return graph

    def compile_prompt_b8(
        self,
        prompt_layer_scores: Mapping[int, torch.Tensor],
        *,
        active_fraction: float,
        prompt_len: int,
        graph_id: str | None = None,
    ) -> ExpertGraph:
        """Compile a static prompt-only B8 graph. Zero mid-generation transitions."""
        if prompt_len <= 0:
            raise ValueError("prompt_len must be positive")
        return self.compile_static(
            mode="B8",
            active_fraction=active_fraction,
            layer_scores=prompt_layer_scores,
            graph_id=graph_id or f"B8_p{prompt_len}_f{active_fraction:.3f}",
            metadata={"prompt_len": int(prompt_len), "causal": True},
        )

    def compile_segment_b9(
        self,
        causal_segment_scores: Mapping[int, torch.Tensor],
        *,
        active_fraction: float,
        segment_idx: int,
        source_end_pos: int,
        graph_id: str | None = None,
    ) -> ExpertGraph:
        """Compile one causal segment graph for B9 (Stepped MoE-style)."""
        if segment_idx < 0 or source_end_pos <= 0:
            raise ValueError("segment_idx must be >= 0 and source_end_pos must be > 0")
        return self.compile_static(
            mode="B9",
            active_fraction=active_fraction,
            layer_scores=causal_segment_scores,
            graph_id=graph_id or f"B9_s{segment_idx}_f{active_fraction:.3f}",
            metadata={
                "segment_idx": int(segment_idx),
                "source_end_pos": int(source_end_pos),
                "causal": True,
            },
        )


@dataclass
class _RequestState:
    active_graph: ExpertGraph | None = None
    transitions: int = 0
    changed_expert_slots: int = 0
    bytes_loaded: int = 0
    tokens_executed: int = 0


class GraphExecutor:
    """Executes masked SwiGLU sub-FFNs under compiled ExpertGraphs.

    Provides:
    - Per-request isolated state (batch isolation & clean reset).
    - Transition accounting for segment-refreshing graphs (B9) and oracle (B5).
    - Safe deterministic fallback on invalid/corrupted graphs or budget violations.
    - JSON save/load helpers for offline serialization round-trips.
    """

    def __init__(
        self,
        *,
        budget_controller: BudgetController | None = None,
        fallback_mode: str = "dense",
    ) -> None:
        if fallback_mode not in ("dense", "zeros", "raise"):
            raise ValueError(
                f"Invalid fallback_mode {fallback_mode!r}; expected 'dense', 'zeros', or 'raise'"
            )
        self.budget_controller = budget_controller
        self.fallback_mode = fallback_mode
        self._requests: dict[str, _RequestState] = {}
        self.fallback_events: list[dict[str, Any]] = []

    def _get_state(self, request_id: str) -> _RequestState:
        if request_id not in self._requests:
            self._requests[request_id] = _RequestState()
        return self._requests[request_id]

    def _record_fallback(self, request_id: str, layer_idx: int, reason: str) -> None:
        self.fallback_events.append(
            {
                "request_id": request_id,
                "layer_idx": layer_idx,
                "reason": reason,
                "fallback_mode": self.fallback_mode,
            }
        )

    def _union_resident_bytes(
        self,
        *,
        override_request_id: str | None = None,
        override_graph: ExpertGraph | None = None,
    ) -> int:
        """Compute total resident bytes across the union of active experts for all requests."""
        node_bytes: dict[tuple[int, int], int] = {}
        for req_id, st in self._requests.items():
            if req_id == override_request_id:
                continue
            g = st.active_graph
            if g is None:
                continue
            for n in g.nodes:
                key = (n.layer_idx, n.expert_idx)
                node_bytes[key] = max(node_bytes.get(key, 0), n.resident_bytes)
        if override_graph is not None:
            for n in override_graph.nodes:
                key = (n.layer_idx, n.expert_idx)
                node_bytes[key] = max(node_bytes.get(key, 0), n.resident_bytes)
        return sum(node_bytes.values())

    def _validate_and_admit(
        self,
        graph: ExpertGraph,
        *,
        request_id: str | None = None,
    ) -> tuple[bool, str]:
        ok, errors = graph.validate()
        if not ok:
            return False, f"invalid_graph: {'; '.join(errors)}"
        if self.budget_controller is not None:
            adm_ok, reason = self.budget_controller.admit(graph)
            if not adm_ok:
                return False, f"budget_violation: {reason}"
            union_bytes = self._union_resident_bytes(
                override_request_id=request_id,
                override_graph=graph,
            )
            if union_bytes > self.budget_controller.max_resident_bytes:
                self.budget_controller._admissions -= 1
                self.budget_controller._rejections += 1
                return (
                    False,
                    f"budget_violation: combined_resident_bytes={union_bytes} exceeds "
                    f"limit={self.budget_controller.max_resident_bytes}",
                )
        return True, "ok"

    def execute_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        graph: ExpertGraph,
        *,
        request_id: str = "default",
    ) -> torch.Tensor:
        state = self._get_state(request_id)
        ok, reason = self._validate_and_admit(graph, request_id=request_id)
        if not ok:
            self._record_fallback(request_id, layer_idx, reason)
            if self.fallback_mode == "raise":
                raise InvalidGraphError(reason)
            if self.fallback_mode == "zeros":
                return torch.zeros_like(x)
            return dense_swiglu(x, gate_weight, up_weight, down_weight)

        if graph.active_fraction > 0.0 and layer_idx not in graph.layer_indices:
            reason = (
                f"missing_layer: layer_idx={layer_idx} not present in graph "
                f"{graph.graph_id!r}"
            )
            self._record_fallback(request_id, layer_idx, reason)
            if self.fallback_mode == "raise":
                raise InvalidGraphError(reason)
            if self.fallback_mode == "zeros":
                return torch.zeros_like(x)
            return dense_swiglu(x, gate_weight, up_weight, down_weight)

        if state.active_graph is None or state.active_graph.signature() != graph.signature():
            state.active_graph = graph
            if self.budget_controller is not None:
                self.budget_controller.set_resident(self._union_resident_bytes())

        channels = graph.active_channels(layer_idx)
        return masked_swiglu(x, gate_weight, up_weight, down_weight, channels)

    def transition(
        self,
        request_id: str,
        next_graph: ExpertGraph,
        *,
        layer_sequence: Sequence[int] | None = None,
    ) -> int:
        """Transition ``request_id`` to ``next_graph``; return number of newly loaded expert slots."""
        ok, reason = self._validate_and_admit(next_graph, request_id=request_id)
        if not ok:
            self._record_fallback(request_id, -1, reason)
            if self.fallback_mode == "raise":
                raise InvalidGraphError(reason)
            return 0

        state = self._get_state(request_id)
        prev = state.active_graph
        if prev is None:
            state.active_graph = next_graph
            if self.budget_controller is not None:
                self.budget_controller.set_resident(self._union_resident_bytes())
            return 0

        layers = (
            list(layer_sequence)
            if layer_sequence is not None
            else sorted(set(prev.layer_indices) | set(next_graph.layer_indices))
        )
        changed = 0
        loaded_bytes = 0
        node_bytes_lookup = {
            (n.layer_idx, n.expert_idx): n.resident_bytes for n in next_graph.nodes
        }
        for l_idx in layers:
            prev_set = set(prev.active_experts(l_idx))
            next_set = set(next_graph.active_experts(l_idx))
            added = next_set - prev_set
            changed += len(added)
            for e_idx in added:
                loaded_bytes += node_bytes_lookup.get((l_idx, e_idx), 0)

        if changed > 0:
            state.transitions += 1
            state.changed_expert_slots += changed
            state.bytes_loaded += loaded_bytes

        state.active_graph = next_graph
        if self.budget_controller is not None:
            self.budget_controller.set_resident(self._union_resident_bytes())
        return changed

    def request_stats(self, request_id: str) -> dict[str, Any]:
        state = self._requests.get(request_id)
        if state is None:
            return {
                "active_graph_id": None,
                "transitions": 0,
                "changed_expert_slots": 0,
                "bytes_loaded": 0,
            }
        return {
            "active_graph_id": state.active_graph.graph_id if state.active_graph else None,
            "transitions": state.transitions,
            "changed_expert_slots": state.changed_expert_slots,
            "bytes_loaded": state.bytes_loaded,
        }

    def reset_request(self, request_id: str | None = None) -> None:
        if request_id is None:
            self._requests.clear()
            if self.budget_controller is not None:
                self.budget_controller.reset()
        else:
            self._requests.pop(request_id, None)
            if self.budget_controller is not None:
                self.budget_controller.set_resident(self._union_resident_bytes())

    @staticmethod
    def save_graph(graph: ExpertGraph, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(graph.to_json(), encoding="utf-8")
        return out_path

    @staticmethod
    def load_graph(path: str | Path) -> ExpertGraph:
        in_path = Path(path)
        return ExpertGraph.from_json(in_path.read_text(encoding="utf-8"))
