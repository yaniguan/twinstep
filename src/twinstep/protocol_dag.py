"""Protocol Step DAG compiler, non-standard LLM normalizer, 6-fault twin generator, and verifier.

Implements the canonical ``autolab-protocol-dag/v1`` DAG representation for ``twinstep`` using
100% Python standard library primitives plus core ``twinstep`` modules:

1. ``build_twinstep_dag`` / ``ProtocolDAG``: Fine-grained well-level ``RAW``/``WAR``/``WAW`` and
   plate-stage ``BARRIER`` Hasse DAG builder with integer nanoliter delta tracking, topological
   rank witnesses, wavefront depth layers, and parallelism speedup metrics.
2. ``LLMNonStandardProtocolNormalizer``: Pluggable ``LLMBackend`` (stdlib ``urllib.request``
   structured JSON-schema clients for OpenAI, Gemini, and Anthropic + deterministic
   ``OfflineDiscourseParserBackend`` fallback) with a CEGAR formal-verifier repair loop,
   colloquial unit/shorthand canonicalization, retroactive temporal clause inversion, parallel
   branch parsing, and fail-closed rejection on vague quantities (``VagueProtocolInputError``).
3. ``generate_dag_twins``: Seeded deterministic DAG-level error twin generator producing
   ``DAGTwinRecord`` instances with ground-truth mathematical certificates across all 6 causal
   and physical fault families.
4. ``FormalTwinDAGVerifier``: Deterministic hygiene/unit/discourse rule engine + formal
   mathematical verifier checking topological rank acyclicity, Bernstein hazard completeness and
   extremal Kahn linearization confluence, integer-nanoliter ``[0, capacity_nl]`` cut safety,
   and Bellman-Ford difference-bound feasibility on ``[min_lag_s, max_lag_s]`` deadlines.
5. CLI entry point (``python -m twinstep.protocol_dag``) for compiling, twin synthesis,
   verification, and benchmark evaluation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Literal, Protocol as TypingProtocol, runtime_checkable
import urllib.error
import urllib.request

from twinstep.dependencies import (
    canonical_well,
    find_order_violations,
    infer_default_plate,
    is_well_ref,
    plate_of,
)
from twinstep.schema import (
    IncubateStep,
    MixStep,
    Protocol,
    ReadStep,
    Step,
    TransferStep,
    VALID_READ_MODES,
    WashStep,
    canonical_plate,
    load_protocol,
    step_from_dict,
)
from twinstep.splits import SPLIT_FILTERS, SplitName, assign_protocol_split


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


SCHEMA_VERSION = "autolab-protocol-dag/v1"
SOURCE_REPO = "twinstep"

NL_PER_UL = 1_000
NL_PER_ML = 1_000_000

DEFAULT_96_WELL_CAPACITY_NL = 360_000
DEFAULT_384_WELL_CAPACITY_NL = 112_000
DEFAULT_RESERVOIR_INITIAL_NL = 10_000_000
DEFAULT_RESERVOIR_CAPACITY_NL = 15_000_000
DEFAULT_WASTE_CAPACITY_NL = 50_000_000

EdgeKind = Literal[
    "RAW",
    "WAR",
    "WAW",
    "BARRIER",
    "TIP_HYGIENE",
    "DISCOURSE",
    "TEMPORAL",
    "FEEDBACK_CYCLE",
]

TipPolicy = Literal["new_tip", "reuse_same_reagent", "reuse_dirty_tip", "none"]

DAG_FAULT_TYPES: tuple[str, ...] = (
    "causal_edge_inversion",
    "dependency_cycle_injection",
    "missing_hazard_race",
    "quench_deadline_violation",
    "cross_branch_tip_contamination",
    "retroactive_prose_misparse",
)

_DILUENT_KEYWORDS: tuple[str, ...] = (
    "buffer",
    "pbs",
    "tbs",
    "diluent",
    "water",
    "h2o",
    "media",
    "saline",
    "te_diluent",
)

_384_COORD_RE = re.compile(r":([I-P]\d+|[A-P](?:1[3-9]|2[0-4]))$")


class VagueProtocolInputError(ValueError):
    """Raised when non-standard protocol prose contains ambiguous or unspecified quantities."""

    def __init__(self, message: str, *, clause: str = "", token: str = "") -> None:
        super().__init__(message)
        self.clause = clause
        self.token = token


class ProtocolNormalizationError(ValueError):
    """Raised when LLM/CEGAR normalization cannot repair a protocol within max_repairs."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int = 0,
        feedback_history: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.feedback_history = tuple(feedback_history)


def volume_to_nl(volume: float, unit: str = "uL") -> int:
    """Convert ``uL``, ``mL``, or ``nL`` volume into an exact positive integer nanoliter count."""
    if isinstance(volume, bool) or not isinstance(volume, (int, float)):
        raise ValueError(f"volume must be numeric, got {volume!r}")
    val = float(volume)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"volume must be positive and finite, got {volume!r}")
    norm_u = unit.strip()
    if norm_u in ("uL", "ul", "\u00b5L", "\u03bcL", "\u00b5l", "\u03bcl"):
        nl = round(val * NL_PER_UL)
    elif norm_u in ("mL", "ml"):
        nl = round(val * NL_PER_ML)
    elif norm_u in ("nL", "nl"):
        nl = round(val)
    else:
        raise ValueError(f"unsupported volume unit: {unit!r}")
    if nl <= 0:
        raise ValueError(f"quantized nanoliter volume must be >= 1 nL, got {nl}")
    return int(nl)


def nl_to_ul(volume_nl: int) -> float:
    """Convert integer nanoliters to microliters without floating-point drift."""
    val = volume_nl / float(NL_PER_UL)
    return float(int(val)) if val == int(val) else round(val, 6)


def estimate_step_duration_s(step: Step) -> float:
    """Return explicit or nominal physical execution duration in seconds for ``step``."""
    if isinstance(step, IncubateStep):
        return float(step.time * 60.0 if step.time_unit == "min" else step.time)
    if isinstance(step, TransferStep):
        return 2.5
    if isinstance(step, MixStep):
        return round(1.5 * float(step.cycles), 4)
    if isinstance(step, WashStep):
        return round(4.0 * float(step.cycles), 4)
    if isinstance(step, ReadStep):
        return 10.0
    return 1.0


def is_diluent_reagent(resource: str | None) -> bool:
    """Return True if ``resource`` names an inert buffer/diluent/water reservoir."""
    if resource is None:
        return True
    low = resource.lower()
    if low.startswith("waste"):
        return True
    return any(tok in low for tok in _DILUENT_KEYWORDS)


def _is_384_protocol(protocol_id: str, well_names: Sequence[str]) -> bool:
    if "384" in protocol_id.lower():
        return True
    return any(_384_COORD_RE.search(w) is not None for w in well_names)


@dataclass(frozen=True)
class ProtocolStepNode:
    """Single step vertex in an ``autolab-protocol-dag/v1`` ``ProtocolDAG``."""

    node_id: int
    op: str
    step: dict[str, Any]
    reads_resources: tuple[str, ...]
    writes_resources: tuple[str, ...]
    volume_deltas_nl: dict[str, int]
    duration_s: float
    reagent_taint: str | None = None
    tip_policy: TipPolicy = "none"
    shared_tip_id: str | None = None
    topological_rank: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op": self.op,
            "step": dict(self.step),
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "volume_deltas_nl": {k: int(v) for k, v in sorted(self.volume_deltas_nl.items())},
            "duration_s": float(self.duration_s),
            "reagent_taint": self.reagent_taint,
            "tip_policy": self.tip_policy,
            "shared_tip_id": self.shared_tip_id,
            "topological_rank": int(self.topological_rank),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolStepNode:
        raw_policy = str(data.get("tip_policy", "none"))
        if raw_policy not in ("new_tip", "reuse_same_reagent", "reuse_dirty_tip", "none"):
            raise ValueError(f"invalid tip_policy: {raw_policy!r}")
        policy: TipPolicy = raw_policy  # type: ignore[assignment]
        deltas_raw = data.get("volume_deltas_nl") or {}
        if not isinstance(deltas_raw, Mapping):
            raise ValueError("volume_deltas_nl must be a mapping")
        params_raw = data.get("params") or {}
        if not isinstance(params_raw, Mapping):
            raise ValueError("params must be a mapping")
        step_raw = data.get("step")
        if not isinstance(step_raw, Mapping):
            raise ValueError("node step must be a mapping")
        return cls(
            node_id=int(data["node_id"]),
            op=str(data["op"]),
            step=dict(step_raw),
            reads_resources=tuple(str(x) for x in data.get("reads_resources", ())),
            writes_resources=tuple(str(x) for x in data.get("writes_resources", ())),
            volume_deltas_nl={str(k): int(v) for k, v in deltas_raw.items()},
            duration_s=float(data["duration_s"]),
            reagent_taint=(
                str(data["reagent_taint"]) if data.get("reagent_taint") is not None else None
            ),
            tip_policy=policy,
            shared_tip_id=(
                str(data["shared_tip_id"]) if data.get("shared_tip_id") is not None else None
            ),
            topological_rank=int(data.get("topological_rank", 0)),
            params=dict(params_raw),
        )


@dataclass(frozen=True)
class DependencyEdge:
    """Directed causal dependency or temporal constraint edge ``src -> dst``."""

    src: int
    dst: int
    kind: str
    resource: str
    min_lag_s: float = 0.0
    max_lag_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": int(self.src),
            "dst": int(self.dst),
            "kind": self.kind,
            "resource": self.resource,
            "min_lag_s": float(self.min_lag_s),
            "max_lag_s": float(self.max_lag_s) if self.max_lag_s is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DependencyEdge:
        max_lag_raw = data.get("max_lag_s")
        return cls(
            src=int(data["src"]),
            dst=int(data["dst"]),
            kind=str(data["kind"]),
            resource=str(data["resource"]),
            min_lag_s=float(data.get("min_lag_s", 0.0)),
            max_lag_s=float(max_lag_raw) if max_lag_raw is not None else None,
        )


def _compute_dag_sha256(
    protocol_id: str,
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
    initial_volumes_nl: Mapping[str, int],
    well_capacities_nl: Mapping[str, int],
) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_repo": SOURCE_REPO,
        "protocol_id": protocol_id,
        "nodes": [n.to_dict() for n in nodes],
        "edges": [e.to_dict() for e in edges],
        "initial_volumes_nl": {k: int(v) for k, v in sorted(initial_volumes_nl.items())},
        "well_capacities_nl": {k: int(v) for k, v in sorted(well_capacities_nl.items())},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def kahn_topological_sort(
    n_nodes: int,
    edges: Sequence[tuple[int, int]],
    *,
    prefer: Literal["min", "max"] = "min",
    priority_key: Mapping[int, tuple[int, ...]] | None = None,
) -> tuple[int, ...] | None:
    """Compute a deterministic Kahn topological sort, or ``None`` if a cycle exists."""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    indeg = [0] * n_nodes
    seen_edges: set[tuple[int, int]] = set()
    for u, v in edges:
        if 0 <= u < n_nodes and 0 <= v < n_nodes and (u, v) not in seen_edges:
            if u == v:
                return None
            seen_edges.add((u, v))
            adj[u].append(v)
            indeg[v] += 1

    def _key(node: int) -> tuple[int, ...]:
        if priority_key is not None and node in priority_key:
            return priority_key[node]
        return (-node,) if prefer == "max" else (node,)

    heap: list[tuple[tuple[int, ...], int]] = [
        (_key(i), i) for i in range(n_nodes) if indeg[i] == 0
    ]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (_key(v), v))
    if len(order) != n_nodes:
        return None
    return tuple(order)


def _compute_ranks_and_schedule_metrics(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[tuple[int, ...], list[int], tuple[tuple[int, ...], ...], float, float, float]:
    """Compute topological order, longest-path ranks, depth layers, and critical-path speedup."""
    n = len(nodes)
    total_serial_s = round(sum(max(0.0, nd.duration_s) for nd in nodes), 6)
    if n == 0:
        return (), [], (), 0.0, 0.0, 1.0

    edge_pairs = [(e.src, e.dst) for e in edges]
    topo = kahn_topological_sort(n, edge_pairs, prefer="min")
    if topo is None:
        # Graph contains a directed cycle (e.g. a dependency_cycle_injection twin).
        # Preserve existing node ranks so FormalTwinDAGVerifier catches the violation cleanly.
        fallback_ranks = [nd.topological_rank for nd in nodes]
        by_rank: dict[int, list[int]] = {}
        for idx, rk in enumerate(fallback_ranks):
            by_rank.setdefault(rk, []).append(idx)
        layers = tuple(tuple(sorted(by_rank[rk])) for rk in sorted(by_rank))
        cp = max(total_serial_s, 0.0)
        return tuple(range(n)), fallback_ranks, layers, cp, total_serial_s, 1.0

    ranks = [0] * n
    earliest_finish = [0.0] * n
    preds: list[list[DependencyEdge]] = [[] for _ in range(n)]
    for e in edges:
        if 0 <= e.src < n and 0 <= e.dst < n:
            preds[e.dst].append(e)

    for u in topo:
        max_pred_rank = -1
        earliest_start = 0.0
        for e in preds[u]:
            if ranks[e.src] > max_pred_rank:
                max_pred_rank = ranks[e.src]
            cand_start = earliest_finish[e.src] + max(0.0, e.min_lag_s)
            if cand_start > earliest_start:
                earliest_start = cand_start
        ranks[u] = max_pred_rank + 1
        earliest_finish[u] = earliest_start + max(0.0, nodes[u].duration_s)

    max_rank = max(ranks) if ranks else 0
    layer_lists: list[list[int]] = [[] for _ in range(max_rank + 1)]
    for idx in range(n):
        layer_lists[ranks[idx]].append(idx)
    depth_layers = tuple(tuple(layer) for layer in layer_lists if layer)
    critical_path_s = round(max(earliest_finish, default=0.0), 6)
    speedup = (
        round(total_serial_s / critical_path_s, 6)
        if critical_path_s > 0.0
        else 1.0
    )
    return topo, ranks, depth_layers, critical_path_s, total_serial_s, speedup


def transitive_reduce_edges(
    n_nodes: int,
    edges: Sequence[DependencyEdge],
) -> tuple[DependencyEdge, ...]:
    """Compute the transitive reduction (Hasse skeleton) of an acyclic edge set.

    Any edge with explicit ``min_lag_s > 0`` or ``max_lag_s is not None`` is retained even if
    path-implied so quantitative difference-bound deadlines are never discarded.
    """
    topo = kahn_topological_sort(n_nodes, [(e.src, e.dst) for e in edges], prefer="min")
    if topo is None:
        return tuple(edges)

    edge_map: dict[tuple[int, int], DependencyEdge] = {}
    for e in edges:
        key = (e.src, e.dst)
        existing = edge_map.get(key)
        if existing is None:
            edge_map[key] = e
        else:
            # Prefer RAW over WAW/WAR/BARRIER and preserve tightest temporal bounds.
            priority = {"RAW": 0, "WAW": 1, "WAR": 2, "TIP_HYGIENE": 3, "BARRIER": 4}
            chosen = (
                e
                if priority.get(e.kind, 9) < priority.get(existing.kind, 9)
                else existing
            )
            min_lag = max(existing.min_lag_s, e.min_lag_s)
            max_lag: float | None
            if existing.max_lag_s is not None and e.max_lag_s is not None:
                max_lag = min(existing.max_lag_s, e.max_lag_s)
            elif existing.max_lag_s is not None:
                max_lag = existing.max_lag_s
            else:
                max_lag = e.max_lag_s
            edge_map[key] = replace(chosen, min_lag_s=min_lag, max_lag_s=max_lag)

    adj_mask = [0] * n_nodes
    for u, v in edge_map:
        adj_mask[u] |= 1 << v

    reach_mask = [0] * n_nodes
    for u in reversed(topo):
        rm = adj_mask[u]
        tmp = rm
        while tmp:
            lsb = tmp & -tmp
            w = lsb.bit_length() - 1
            rm |= reach_mask[w]
            tmp ^= lsb
        reach_mask[u] = rm

    pos = {node: idx for idx, node in enumerate(topo)}
    ordered_keys = sorted(edge_map, key=lambda kv: (pos[kv[0]], pos[kv[1]], kv[0], kv[1]))
    reduced: list[DependencyEdge] = []
    for u, v in ordered_keys:
        edge = edge_map[(u, v)]
        has_temporal_bound = edge.min_lag_s > 0.0 or edge.max_lag_s is not None
        v_bit = 1 << v
        other_adj = adj_mask[u] & (~v_bit)
        implied = False
        while other_adj:
            lsb = other_adj & -other_adj
            mid = lsb.bit_length() - 1
            if reach_mask[mid] & v_bit:
                implied = True
                break
            other_adj ^= lsb
        if not implied or has_temporal_bound:
            reduced.append(edge)
    return tuple(reduced)


@dataclass(frozen=True)
class ProtocolDAG:
    """Canonical ``autolab-protocol-dag/v1`` liquid-handling step DAG."""

    protocol_id: str
    nodes: tuple[ProtocolStepNode, ...]
    edges: tuple[DependencyEdge, ...]
    initial_volumes_nl: dict[str, int]
    well_capacities_nl: dict[str, int]
    topological_order: tuple[int, ...]
    depth_layers: tuple[tuple[int, ...], ...]
    critical_path_s: float
    total_serial_s: float
    parallelism_speedup: float
    dag_sha256: str
    schema_version: str = SCHEMA_VERSION
    source_repo: str = SOURCE_REPO
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        protocol_id: str,
        nodes: Sequence[ProtocolStepNode],
        edges: Sequence[DependencyEdge],
        initial_volumes_nl: Mapping[str, int],
        well_capacities_nl: Mapping[str, int],
        recompute_ranks: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> ProtocolDAG:
        topo, ranks, layers, cp_s, serial_s, speedup = _compute_ranks_and_schedule_metrics(
            nodes, edges
        )
        if recompute_ranks and len(ranks) == len(nodes):
            ranked_nodes = tuple(
                replace(nd, topological_rank=ranks[idx]) for idx, nd in enumerate(nodes)
            )
        else:
            ranked_nodes = tuple(nodes)
        init_vols = {str(k): int(v) for k, v in sorted(initial_volumes_nl.items())}
        caps = {str(k): int(v) for k, v in sorted(well_capacities_nl.items())}
        edges_tuple = tuple(edges)
        digest = _compute_dag_sha256(protocol_id, ranked_nodes, edges_tuple, init_vols, caps)
        return cls(
            schema_version=SCHEMA_VERSION,
            protocol_id=protocol_id,
            source_repo=SOURCE_REPO,
            nodes=ranked_nodes,
            edges=edges_tuple,
            initial_volumes_nl=init_vols,
            well_capacities_nl=caps,
            topological_order=topo,
            depth_layers=layers,
            critical_path_s=cp_s,
            total_serial_s=serial_s,
            parallelism_speedup=speedup,
            dag_sha256=digest,
            metadata=dict(metadata) if metadata is not None else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "source_repo": self.source_repo,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "initial_volumes_nl": dict(sorted(self.initial_volumes_nl.items())),
            "well_capacities_nl": dict(sorted(self.well_capacities_nl.items())),
            "topological_order": list(self.topological_order),
            "depth_layers": [list(layer) for layer in self.depth_layers],
            "critical_path_s": self.critical_path_s,
            "total_serial_s": self.total_serial_s,
            "parallelism_speedup": self.parallelism_speedup,
            "dag_sha256": self.dag_sha256,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolDAG:
        version = str(data.get("schema_version", SCHEMA_VERSION))
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {version!r}")
        nodes = tuple(ProtocolStepNode.from_dict(item) for item in data["nodes"])
        edges = tuple(DependencyEdge.from_dict(item) for item in data["edges"])
        init_vols = {
            str(k): int(v) for k, v in (data.get("initial_volumes_nl") or {}).items()
        }
        caps = {str(k): int(v) for k, v in (data.get("well_capacities_nl") or {}).items()}
        topo = tuple(int(x) for x in data.get("topological_order", range(len(nodes))))
        layers = tuple(
            tuple(int(x) for x in layer) for layer in data.get("depth_layers", ())
        )
        cp_s = float(data.get("critical_path_s", 0.0))
        serial_s = float(data.get("total_serial_s", 0.0))
        speedup = float(data.get("parallelism_speedup", 1.0))
        digest = str(
            data.get("dag_sha256")
            or _compute_dag_sha256(str(data["protocol_id"]), nodes, edges, init_vols, caps)
        )
        meta_raw = data.get("metadata") or {}
        return cls(
            schema_version=version,
            protocol_id=str(data["protocol_id"]),
            source_repo=str(data.get("source_repo", SOURCE_REPO)),
            nodes=nodes,
            edges=edges,
            initial_volumes_nl=init_vols,
            well_capacities_nl=caps,
            topological_order=topo,
            depth_layers=layers,
            critical_path_s=cp_s,
            total_serial_s=serial_s,
            parallelism_speedup=speedup,
            dag_sha256=digest,
            metadata=dict(meta_raw) if isinstance(meta_raw, Mapping) else {},
        )

    def to_mermaid(self) -> str:
        """Render the DAG as a GitHub/Obsidian-compatible Mermaid ``flowchart TD`` block."""
        lines = ["flowchart TD"]
        for nd in self.nodes:
            label = f"n{nd.node_id}: {nd.op} (rank {nd.topological_rank})"
            if nd.op == "transfer":
                src = nd.step.get("source", "")
                dst = nd.step.get("dest", "")
                vol = nd.step.get("volume", "")
                unit = nd.step.get("unit", "uL")
                label = f"n{nd.node_id}: transfer {vol}{unit} {src} -> {dst}"
            elif nd.op == "mix":
                label = (
                    f"n{nd.node_id}: mix {nd.step.get('well')} "
                    f"({nd.step.get('volume')}{nd.step.get('unit', 'uL')} x{nd.step.get('cycles')})"
                )
            elif nd.op == "incubate":
                label = (
                    f"n{nd.node_id}: incubate {nd.step.get('temperature')}C "
                    f"for {nd.step.get('time')}{nd.step.get('time_unit', 'min')}"
                )
            elif nd.op == "wash":
                target = nd.step.get("well") or nd.step.get("plate") or "plate"
                label = f"n{nd.node_id}: wash {target} x{nd.step.get('cycles')}"
            elif nd.op == "read":
                label = f"n{nd.node_id}: read {nd.step.get('plate')} ({nd.step.get('mode')})"
            safe_label = label.replace('"', "'")
            lines.append(f'    N{nd.node_id}["{safe_label}"]')
        for e in self.edges:
            lag_suffix = ""
            if e.max_lag_s is not None:
                lag_suffix = f" <= {e.max_lag_s:g}s"
            edge_lbl = f"{e.kind}: {e.resource}{lag_suffix}".replace('"', "'")
            lines.append(f'    N{e.src} -->|"{edge_lbl}"| N{e.dst}')
        return "\n".join(lines)


def _classify_pair_conflict(
    u_node: ProtocolStepNode,
    v_node: ProtocolStepNode,
) -> tuple[str, str] | None:
    """Return ``(edge_kind, resource)`` if ``u_node`` and ``v_node`` conflict under Bernstein."""
    ru = set(u_node.reads_resources)
    wu = set(u_node.writes_resources)
    rv = set(v_node.reads_resources)
    wv = set(v_node.writes_resources)

    raw_res = sorted(wu & rv)
    waw_res = sorted(wu & wv)
    war_res = sorted(ru & wv)

    well_raw = [r for r in raw_res if not r.startswith("plate_stage:")]
    if well_raw:
        return ("RAW", well_raw[0])
    well_waw = [r for r in waw_res if not r.startswith("plate_stage:")]
    if well_waw:
        return ("WAW", well_waw[0])
    well_war = [r for r in war_res if not r.startswith("plate_stage:")]
    if well_war:
        return ("WAR", well_war[0])

    stage_conflicts = sorted(
        {r for r in (*raw_res, *waw_res, *war_res) if r.startswith("plate_stage:")}
    )
    if stage_conflicts:
        return ("BARRIER", stage_conflicts[0])
    return None


def build_twinstep_dag(
    protocol: Protocol | Sequence[Step | Mapping[str, Any]],
    *,
    protocol_id: str | None = None,
    initial_volumes_nl: Mapping[str, int] | None = None,
    well_capacities_nl: Mapping[str, int] | None = None,
    edge_deadlines_s: Mapping[tuple[int, int], tuple[float, float | None]] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ProtocolDAG:
    """Compile a ``twinstep`` ``Protocol`` or step sequence into a canonical ``ProtocolDAG``."""
    if isinstance(protocol, Protocol):
        resolved_id = protocol_id or protocol.protocol_id
        steps = protocol.steps
        proto_split = protocol.split
    else:
        resolved_id = protocol_id or "twinstep_protocol"
        steps = tuple(step_from_dict(dict(s)) if isinstance(s, Mapping) else s for s in protocol)
        if not steps:
            raise ValueError("protocol must contain at least one step")
        proto_split = None

    default_plate = infer_default_plate(steps)

    # Collect all canonical assay wells, plates, and external containers.
    plates_seen: set[str] = set()
    wells_by_plate: dict[str, set[str]] = {}
    all_locations: set[str] = set()

    for st in steps:
        if isinstance(st, TransferStep):
            for loc in (st.source, st.dest):
                cloc = canonical_well(loc, default_plate)
                all_locations.add(cloc)
                if is_well_ref(loc):
                    pl = plate_of(loc, default_plate) or default_plate
                    plates_seen.add(pl)
                    wells_by_plate.setdefault(pl, set()).add(cloc)
        elif isinstance(st, MixStep):
            cloc = canonical_well(st.well, default_plate)
            all_locations.add(cloc)
            if is_well_ref(st.well):
                pl = plate_of(st.well, default_plate) or default_plate
                plates_seen.add(pl)
                wells_by_plate.setdefault(pl, set()).add(cloc)
        elif isinstance(st, WashStep):
            if st.well is not None:
                cloc = canonical_well(st.well, default_plate)
                all_locations.add(cloc)
                pl = plate_of(st.well, default_plate) or default_plate
                plates_seen.add(pl)
                wells_by_plate.setdefault(pl, set()).add(cloc)
            if st.plate is not None:
                plates_seen.add(canonical_plate(st.plate))
        elif isinstance(st, IncubateStep):
            if st.plate is not None:
                plates_seen.add(canonical_plate(st.plate))
        elif isinstance(st, ReadStep):
            plates_seen.add(canonical_plate(st.plate))

    if not plates_seen:
        plates_seen.add(default_plate)

    all_assay_wells = sorted({w for ws in wells_by_plate.values() for w in ws})
    default_well_cap = (
        DEFAULT_384_WELL_CAPACITY_NL
        if _is_384_protocol(resolved_id, all_assay_wells)
        else DEFAULT_96_WELL_CAPACITY_NL
    )

    init_vols: dict[str, int] = {}
    caps: dict[str, int] = {}
    for loc in sorted(all_locations):
        if is_well_ref(loc):
            init_vols[loc] = 0
            caps[loc] = default_well_cap
        elif loc.startswith("waste"):
            init_vols[loc] = 0
            caps[loc] = DEFAULT_WASTE_CAPACITY_NL
        else:
            init_vols[loc] = DEFAULT_RESERVOIR_INITIAL_NL
            caps[loc] = DEFAULT_RESERVOIR_CAPACITY_NL

    if initial_volumes_nl is not None:
        for k, v in initial_volumes_nl.items():
            ck = canonical_well(k, default_plate)
            init_vols[ck] = int(v)
    if well_capacities_nl is not None:
        for k, v in well_capacities_nl.items():
            ck = canonical_well(k, default_plate)
            caps[ck] = int(v)

    # Track running well volumes and dominant reagent taints to build exact node metadata.
    running_vol_nl: dict[str, int] = dict(init_vols)
    well_reagents: dict[str, set[str]] = {w: set() for w in all_assay_wells}
    total_reservoir_draws_nl: dict[str, int] = {}

    nodes_list: list[ProtocolStepNode] = []
    for idx, st in enumerate(steps):
        dur_s = estimate_step_duration_s(st)
        reads: set[str] = set()
        writes: set[str] = set()
        deltas: dict[str, int] = {}
        reagent_taint: str | None = None
        tip_policy: TipPolicy = "none"
        params: dict[str, Any] = {}

        if isinstance(st, TransferStep):
            src_c = canonical_well(st.source, default_plate)
            dst_c = canonical_well(st.dest, default_plate)
            vol_nl = volume_to_nl(st.volume, st.unit)
            reads.add(src_c)
            deltas[src_c] = deltas.get(src_c, 0) - vol_nl
            deltas[dst_c] = deltas.get(dst_c, 0) + vol_nl

            if is_well_ref(st.source):
                writes.add(src_c)
                src_pl = plate_of(st.source, default_plate) or default_plate
                reads.add(f"plate_stage:{src_pl}")
                src_taints = sorted(
                    r for r in well_reagents.get(src_c, set()) if not is_diluent_reagent(r)
                )
                reagent_taint = src_taints[0] if src_taints else src_c
            else:
                reagent_taint = src_c
                total_reservoir_draws_nl[src_c] = (
                    total_reservoir_draws_nl.get(src_c, 0) + vol_nl
                )

            if is_well_ref(st.dest):
                writes.add(dst_c)
                dst_pl = plate_of(st.dest, default_plate) or default_plate
                reads.add(f"plate_stage:{dst_pl}")
                if is_well_ref(st.source):
                    well_reagents.setdefault(dst_c, set()).update(
                        well_reagents.get(src_c, {src_c})
                    )
                else:
                    well_reagents.setdefault(dst_c, set()).add(src_c)

            running_vol_nl[src_c] = running_vol_nl.get(src_c, 0) - vol_nl
            running_vol_nl[dst_c] = running_vol_nl.get(dst_c, 0) + vol_nl
            tip_policy = "new_tip"
            params = {
                "source": src_c,
                "dest": dst_c,
                "volume_nl": vol_nl,
                "volume_ul": nl_to_ul(vol_nl),
            }

        elif isinstance(st, MixStep):
            w_c = canonical_well(st.well, default_plate)
            vol_nl = volume_to_nl(st.volume, st.unit)
            reads.add(w_c)
            writes.add(w_c)
            if is_well_ref(st.well):
                w_pl = plate_of(st.well, default_plate) or default_plate
                reads.add(f"plate_stage:{w_pl}")
            w_taints = sorted(
                r for r in well_reagents.get(w_c, set()) if not is_diluent_reagent(r)
            )
            reagent_taint = w_taints[0] if w_taints else w_c
            tip_policy = "new_tip"
            params = {
                "well": w_c,
                "mix_volume_nl": vol_nl,
                "cycles": st.cycles,
            }

        elif isinstance(st, WashStep):
            vol_nl = volume_to_nl(st.volume, st.unit)
            if st.well is not None:
                w_c = canonical_well(st.well, default_plate)
                w_pl = plate_of(st.well, default_plate) or default_plate
                reads.add(w_c)
                writes.add(w_c)
                reads.add(f"plate_stage:{w_pl}")
                drained = running_vol_nl.get(w_c, 0)
                if drained != 0:
                    deltas[w_c] = -drained
                running_vol_nl[w_c] = 0
                params = {
                    "well": w_c,
                    "wash_cycle_volume_nl": vol_nl,
                    "cycles": st.cycles,
                }
            else:
                assert st.plate is not None
                pl_c = canonical_plate(st.plate)
                stage_tok = f"plate_stage:{pl_c}"
                reads.add(stage_tok)
                writes.add(stage_tok)
                for w_c in sorted(wells_by_plate.get(pl_c, set())):
                    reads.add(w_c)
                    writes.add(w_c)
                    drained = running_vol_nl.get(w_c, 0)
                    if drained != 0:
                        deltas[w_c] = -drained
                    running_vol_nl[w_c] = 0
                params = {
                    "plate": pl_c,
                    "wash_cycle_volume_nl": vol_nl,
                    "cycles": st.cycles,
                }

        elif isinstance(st, IncubateStep):
            target_plates = (
                sorted({canonical_plate(st.plate)})
                if st.plate is not None
                else sorted(plates_seen)
            )
            for pl_c in target_plates:
                stage_tok = f"plate_stage:{pl_c}"
                reads.add(stage_tok)
                writes.add(stage_tok)
                for w_c in sorted(wells_by_plate.get(pl_c, set())):
                    reads.add(w_c)
                    writes.add(w_c)
            params = {
                "plates": target_plates,
                "temp_c": float(st.temperature),
                "duration_s": dur_s,
            }

        elif isinstance(st, ReadStep):
            pl_c = canonical_plate(st.plate)
            stage_tok = f"plate_stage:{pl_c}"
            reads.add(stage_tok)
            writes.add(stage_tok)
            for w_c in sorted(wells_by_plate.get(pl_c, set())):
                reads.add(w_c)
            params = {
                "plate": pl_c,
                "mode": st.mode,
                "wavelength_nm": st.wavelength,
            }

        nodes_list.append(
            ProtocolStepNode(
                node_id=idx,
                op=st.type,
                step=st.to_dict(),
                reads_resources=tuple(sorted(reads)),
                writes_resources=tuple(sorted(writes)),
                volume_deltas_nl=deltas,
                duration_s=dur_s,
                reagent_taint=reagent_taint,
                tip_policy=tip_policy,
                shared_tip_id=None,
                topological_rank=0,
                params=params,
            )
        )

    # Ensure default reservoir initial volumes comfortably cover total draws when unspecified.
    if initial_volumes_nl is None:
        for res_c, drawn_nl in total_reservoir_draws_nl.items():
            if drawn_nl > init_vols.get(res_c, 0):
                init_vols[res_c] = drawn_nl + NL_PER_ML
                caps[res_c] = max(caps.get(res_c, 0), init_vols[res_c])

    # Pairwise Bernstein hazard edges over program order i < j, followed by Hasse reduction.
    raw_edges: list[DependencyEdge] = []
    n_steps = len(nodes_list)
    for i in range(n_steps):
        for j in range(i + 1, n_steps):
            conflict = _classify_pair_conflict(nodes_list[i], nodes_list[j])
            if conflict is not None:
                kind, resource = conflict
                min_lag = 0.0
                max_lag: float | None = None
                if edge_deadlines_s is not None and (i, j) in edge_deadlines_s:
                    min_lag, max_lag = edge_deadlines_s[(i, j)]
                raw_edges.append(
                    DependencyEdge(
                        src=i,
                        dst=j,
                        kind=kind,
                        resource=resource,
                        min_lag_s=min_lag,
                        max_lag_s=max_lag,
                    )
                )

    if edge_deadlines_s is not None:
        existing_pairs = {(e.src, e.dst) for e in raw_edges}
        for (u, v), (min_lag, max_lag) in sorted(edge_deadlines_s.items()):
            if (u, v) not in existing_pairs and 0 <= u < n_steps and 0 <= v < n_steps:
                raw_edges.append(
                    DependencyEdge(
                        src=u,
                        dst=v,
                        kind="TEMPORAL",
                        resource="deadline",
                        min_lag_s=min_lag,
                        max_lag_s=max_lag,
                    )
                )

    reduced_edges = transitive_reduce_edges(n_steps, raw_edges)
    dag_meta: dict[str, Any] = {"default_plate": default_plate}
    if proto_split is not None:
        dag_meta["split"] = proto_split
    if metadata is not None:
        dag_meta.update(metadata)

    return ProtocolDAG.create(
        protocol_id=resolved_id,
        nodes=nodes_list,
        edges=reduced_edges,
        initial_volumes_nl=init_vols,
        well_capacities_nl=caps,
        recompute_ranks=True,
        metadata=dag_meta,
    )


# ---------------------------------------------------------------------------
# Physical State Simulation & Confluence Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WellPhysicalState:
    """Exact integer-nanoliter and stratified/homogenized composition state of an assay well."""

    volume_nl: int = 0
    reagent_volumes_nl: tuple[tuple[str, int], ...] = ()
    addition_trace: tuple[tuple[str, int], ...] = ()
    homogenized: bool = True
    incubations: tuple[tuple[float, float], ...] = ()
    wash_count: int = 0


@dataclass(frozen=True)
class DAGSimulationResult:
    """Result of executing a ``ProtocolDAG`` along a specific topological linearization."""

    order: tuple[int, ...]
    well_states: dict[str, WellPhysicalState]
    readouts: dict[
        str, tuple[tuple[str, int | None, tuple[tuple[str, WellPhysicalState], ...]], ...]
    ]
    underflow_events: tuple[tuple[int, str, int], ...]
    overflow_events: tuple[tuple[int, str, int, int], ...]
    dry_mix_events: tuple[tuple[int, str, int, int], ...]


def simulate_dag_linearization(
    dag: ProtocolDAG,
    order: Sequence[int],
) -> DAGSimulationResult:
    """Simulate exact well volumes, reagent compositions, mixes, washes, and readouts."""
    default_plate = str(dag.metadata.get("default_plate") or "plate1")
    vols: dict[str, int] = dict(dag.initial_volumes_nl)
    reagent_maps: dict[str, dict[str, int]] = {}
    addition_traces: dict[str, list[tuple[str, int]]] = {}
    homogenized: dict[str, bool] = {}
    incubations: dict[str, list[tuple[float, float]]] = {}
    wash_counts: dict[str, int] = {}

    for loc, init_v in vols.items():
        if is_well_ref(loc):
            reagent_maps[loc] = {loc: init_v} if init_v > 0 else {}
            addition_traces[loc] = [(loc, init_v)] if init_v > 0 else []
            homogenized[loc] = True
            incubations[loc] = []
            wash_counts[loc] = 0

    underflows: list[tuple[int, str, int]] = []
    overflows: list[tuple[int, str, int, int]] = []
    dry_mixes: list[tuple[int, str, int, int]] = []
    readouts_by_plate: dict[
        str, list[tuple[str, int | None, tuple[tuple[str, WellPhysicalState], ...]]]
    ] = {}

    def _snapshot_well(w: str) -> WellPhysicalState:
        rmap = reagent_maps.get(w, {})
        nonzero_reagents = tuple(sorted((k, v) for k, v in rmap.items() if v != 0))
        return WellPhysicalState(
            volume_nl=vols.get(w, 0),
            reagent_volumes_nl=nonzero_reagents,
            addition_trace=tuple(addition_traces.get(w, ())),
            homogenized=homogenized.get(w, True),
            incubations=tuple(incubations.get(w, ())),
            wash_count=wash_counts.get(w, 0),
        )

    for node_id in order:
        nd = dag.nodes[node_id]
        st = step_from_dict(nd.step)

        if isinstance(st, TransferStep):
            src_c = canonical_well(st.source, default_plate)
            dst_c = canonical_well(st.dest, default_plate)
            vol_nl = volume_to_nl(st.volume, st.unit)

            src_before = vols.get(src_c, 0)
            src_after = src_before - vol_nl
            vols[src_c] = src_after
            if src_after < 0:
                underflows.append((node_id, src_c, src_after))

            # Compute transferred reagent composition proportionally in integer nanoliters.
            transferred_comp: dict[str, int] = {}
            if is_well_ref(st.source):
                src_rmap = reagent_maps.setdefault(src_c, {})
                if src_before > 0 and src_rmap:
                    allocated = 0
                    items = sorted(src_rmap.items())
                    for idx_r, (r_name, r_vol) in enumerate(items):
                        if idx_r == len(items) - 1:
                            take = min(r_vol, max(0, vol_nl - allocated))
                        else:
                            take = min(r_vol, (r_vol * vol_nl) // src_before)
                        if take > 0:
                            transferred_comp[r_name] = take
                            src_rmap[r_name] = r_vol - take
                            allocated += take
                else:
                    transferred_comp[f"uninit:{src_c}"] = vol_nl
            else:
                transferred_comp[src_c] = vol_nl

            dst_before = vols.get(dst_c, 0)
            dst_after = dst_before + vol_nl
            vols[dst_c] = dst_after
            cap = dag.well_capacities_nl.get(dst_c)
            if cap is not None and dst_after > cap:
                overflows.append((node_id, dst_c, dst_after, cap))

            if is_well_ref(st.dest):
                dst_rmap = reagent_maps.setdefault(dst_c, {})
                for r_name, r_take in transferred_comp.items():
                    dst_rmap[r_name] = dst_rmap.get(r_name, 0) + r_take
                addition_traces.setdefault(dst_c, []).append(
                    (src_c if not is_well_ref(st.source) else f"from:{src_c}", vol_nl)
                )
                # Adding a second distinct liquid layer leaves the well unhomogenized until mixed.
                if dst_before > 0:
                    homogenized[dst_c] = False
                else:
                    homogenized.setdefault(dst_c, True)

        elif isinstance(st, MixStep):
            w_c = canonical_well(st.well, default_plate)
            mix_nl = volume_to_nl(st.volume, st.unit)
            cur_nl = vols.get(w_c, 0)
            if cur_nl <= 0 or mix_nl > cur_nl:
                dry_mixes.append((node_id, w_c, mix_nl, cur_nl))
            if is_well_ref(st.well):
                homogenized[w_c] = cur_nl > 0 and mix_nl <= cur_nl
                addition_traces.setdefault(w_c, []).append((f"mix:{st.cycles}", mix_nl))

        elif isinstance(st, WashStep):
            wash_nl = volume_to_nl(st.volume, st.unit)
            if st.well is not None:
                targets = [canonical_well(st.well, default_plate)]
            else:
                assert st.plate is not None
                pl_c = canonical_plate(st.plate)
                targets = sorted(
                    w for w in reagent_maps if (plate_of(w, default_plate) or "") == pl_c
                )
            for w_c in targets:
                cap = dag.well_capacities_nl.get(w_c)
                if cap is not None and wash_nl > cap:
                    overflows.append((node_id, w_c, wash_nl, cap))
                vols[w_c] = 0
                reagent_maps[w_c] = {}
                homogenized[w_c] = True
                wash_counts[w_c] = wash_counts.get(w_c, 0) + st.cycles
                addition_traces.setdefault(w_c, []).append((f"wash:{st.cycles}", wash_nl))

        elif isinstance(st, IncubateStep):
            dur_s = nd.duration_s
            if st.plate is not None:
                pl_c = canonical_plate(st.plate)
                targets = sorted(
                    w for w in reagent_maps if (plate_of(w, default_plate) or "") == pl_c
                )
            else:
                targets = sorted(reagent_maps)
            for w_c in targets:
                incubations.setdefault(w_c, []).append((float(st.temperature), float(dur_s)))
                addition_traces.setdefault(w_c, []).append(
                    (f"incubate:{st.temperature:g}C", round(dur_s))
                )

        elif isinstance(st, ReadStep):
            pl_c = canonical_plate(st.plate)
            plate_wells = sorted(
                w for w in reagent_maps if (plate_of(w, default_plate) or "") == pl_c
            )
            snap = tuple((w, _snapshot_well(w)) for w in plate_wells)
            readouts_by_plate.setdefault(pl_c, []).append((st.mode, st.wavelength, snap))

    final_states = {w: _snapshot_well(w) for w in sorted(reagent_maps)}
    return DAGSimulationResult(
        order=tuple(order),
        well_states=final_states,
        readouts={k: tuple(v) for k, v in sorted(readouts_by_plate.items())},
        underflow_events=tuple(underflows),
        overflow_events=tuple(overflows),
        dry_mix_events=tuple(dry_mixes),
    )


def _priority_order_putting_first_before_second(
    n_nodes: int,
    edges: Sequence[tuple[int, int]],
    first_node: int,
    second_node: int,
) -> tuple[int, ...] | None:
    """Construct a valid topological order scheduling ``first_node`` before ``second_node``."""
    rev_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            rev_adj[v].append(u)

    # Compute ancestor closure of first_node (including first_node itself).
    ancestors: set[int] = {first_node}
    stack = [first_node]
    while stack:
        cur = stack.pop()
        for pred in rev_adj[cur]:
            if pred not in ancestors:
                ancestors.add(pred)
                stack.append(pred)
    if second_node in ancestors:
        return None

    # Tier 0: ancestors of first_node (ensuring first_node finishes as early as possible).
    # Tier 2: second_node and anything delayed after tier 1.
    # Tier 1: all remaining nodes.
    prio: dict[int, tuple[int, ...]] = {}
    for idx in range(n_nodes):
        if idx in ancestors:
            prio[idx] = (0, idx)
        elif idx == second_node:
            prio[idx] = (2, idx)
        else:
            prio[idx] = (1, idx)
    return kahn_topological_sort(n_nodes, edges, priority_key=prio)


# ---------------------------------------------------------------------------
# Deterministic Rules + Formal Mathematical DAG Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DAGViolation:
    """Single deterministic-rule or formal-invariant violation with counterexample witness."""

    code: str
    category: Literal["deterministic_rule", "formal_invariant"]
    message: str
    witness: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "category": self.category,
            "message": self.message,
            "witness": dict(self.witness),
        }


@dataclass(frozen=True)
class VerificationReport:
    """Complete verification outcome produced by ``FormalTwinDAGVerifier``."""

    passed: bool
    protocol_id: str
    dag_sha256: str
    violations: tuple[DAGViolation, ...]
    checked_invariants: tuple[str, ...]
    schedule_witness_s: dict[int, float] | None = None
    confluent_well_volumes_nl: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "protocol_id": self.protocol_id,
            "dag_sha256": self.dag_sha256,
            "violations": [v.to_dict() for v in self.violations],
            "checked_invariants": list(self.checked_invariants),
            "schedule_witness_s": (
                {str(k): v for k, v in sorted(self.schedule_witness_s.items())}
                if self.schedule_witness_s is not None
                else None
            ),
            "confluent_well_volumes_nl": (
                dict(sorted(self.confluent_well_volumes_nl.items()))
                if self.confluent_well_volumes_nl is not None
                else None
            ),
        }


_VAGUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vague_volume",
        re.compile(
            r"\b(?:a\s+splash(?:\s+of)?|splash\s+of|a\s+few\s+drops(?:\s+of)?|"
            r"a\s+drop\s+of|a\s+bit\s+of|a\s+pinch(?:\s+of)?|a\s+dash(?:\s+of)?|"
            r"a\s+scoop(?:\s+of)?|a\s+spatula\s+tip(?:\s+of)?|to\s+taste|as\s+(?:needed|required)|"
            r"q\.?s\.?|unmeasured|enough\s+to\s+(?:cover|submerge)|"
            r"some\s+(?:buffer|reagent|pbs|water|"
            r"enzyme|substrate|media|acid|dye|liquid|solution)|generous\s+amount|"
            r"several\s+(?:ul|ml|drops))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vague_duration",
        re.compile(
            r"\b(?:incubate\s+briefly|mix\s+briefly|wash\s+briefly|spin\s+briefly|"
            r"wait\s+briefly|briefly|for\s+a\s+while|for\s+a\s+bit|for\s+a\s+moment|"
            r"some\s+time|until\s+ready|warm\s+slightly)\b",
            re.IGNORECASE,
        ),
    ),
)


def check_vague_protocol_text(text: str) -> tuple[str, str] | None:
    """Return ``(token_kind, matched_phrase)`` if ``text`` contains vague quantities."""
    for kind, pat in _VAGUE_PATTERNS:
        m = pat.search(text)
        if m is not None:
            return (kind, m.group(0))
    return None


def _find_minimal_directed_cycle(
    n_nodes: int,
    edges: Sequence[tuple[int, int]],
) -> list[int] | None:
    """Find a shortest directed cycle ``[u, ..., u]`` via per-vertex BFS, or ``None``."""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            if u == v:
                return [u, u]
            adj[u].append(v)
    for u in range(n_nodes):
        adj[u].sort()

    best_cycle: list[int] | None = None
    for start in range(n_nodes):
        parent: dict[int, int] = {}
        queue: list[int] = []
        for nxt in adj[start]:
            parent[nxt] = start
            queue.append(nxt)
        head = 0
        found: list[int] | None = None
        while head < len(queue):
            cur = queue[head]
            head += 1
            if cur == start:
                path = [start]
                walk = parent[start]
                while walk != start:
                    path.append(walk)
                    walk = parent[walk]
                path.append(start)
                path.reverse()
                found = path
                break
            for nxt in adj[cur]:
                if nxt not in parent:
                    parent[nxt] = cur
                    queue.append(nxt)
        if found is not None and (best_cycle is None or len(found) < len(best_cycle)):
            best_cycle = found
    return best_cycle


def _solve_difference_bounds_bellman_ford(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[dict[int, float] | None, list[int] | None, str | None]:
    """Solve the temporal Difference-Bound System via Bellman-Ford.

    Constraints over start timestamps ``t[u]``:
    - Causal completion + min_lag_s: ``t[v] - t[u] >= duration_s[u] + min_lag_s``
      -> ``t[u] - t[v] <= -(duration_s[u] + min_lag_s)`` (DBS edge ``v -> u``)
    - Deadline max_lag_s (when present): ``t[v] - t[u] <= max_lag_s``
      -> DBS edge ``u -> v`` of weight ``+max_lag_s``.
    """
    n = len(nodes)
    if n == 0:
        return {}, None, None

    # DBS directed weighted edges: (src, dst, weight) representing t[dst] - t[src] <= weight.
    dbs_edges: list[tuple[int, int, float]] = []
    for e in edges:
        if not (0 <= e.src < n and 0 <= e.dst < n):
            continue
        if e.min_lag_s < 0.0 or not math.isfinite(e.min_lag_s):
            return None, [e.src, e.dst], f"negative or non-finite min_lag_s={e.min_lag_s!r}"
        req_span = max(0.0, nodes[e.src].duration_s) + e.min_lag_s
        dbs_edges.append((e.dst, e.src, -req_span))
        if e.max_lag_s is not None:
            if not math.isfinite(e.max_lag_s) or e.max_lag_s < 0.0:
                return None, [e.src, e.dst], f"invalid max_lag_s={e.max_lag_s!r}"
            dbs_edges.append((e.src, e.dst, float(e.max_lag_s)))

    dist = [0.0] * n
    pred = [-1] * n
    last_relaxed = -1

    for _ in range(n):
        last_relaxed = -1
        for u, v, w in dbs_edges:
            cand = dist[u] + w
            if cand < dist[v] - 1e-12:
                dist[v] = cand
                pred[v] = u
                last_relaxed = v
        if last_relaxed == -1:
            break

    if last_relaxed != -1:
        # Walk back n steps to enter the negative cycle, then extract the closed cycle.
        y = last_relaxed
        for _ in range(n):
            y = pred[y]
        cycle = [y]
        cur = pred[y]
        visited = {y}
        while cur != y and cur != -1 and cur not in visited:
            cycle.append(cur)
            visited.add(cur)
            cur = pred[cur]
        cycle.append(y)
        cycle.reverse()
        return (
            None,
            cycle,
            f"infeasible difference-bound deadline cycle over nodes {cycle}",
        )

    shift = -min(dist) if dist else 0.0
    schedule = {i: round(dist[i] + shift, 6) for i in range(n)}
    return schedule, None, None


class FormalTwinDAGVerifier:
    """Deterministic unit/hygiene rule checker and formal mathematical DAG verifier."""

    CHECKED_INVARIANTS: tuple[str, ...] = (
        "deterministic_units_and_vague_gate",
        "tip_reagent_hygiene",
        "topological_rank_and_acyclicity",
        "bernstein_hazard_completeness_and_confluence",
        "nanoliter_volume_cut_bounds",
        "causal_step_flow_order",
        "bellman_ford_difference_bounds",
    )

    def verify(
        self,
        dag: ProtocolDAG,
        *,
        source_text: str | None = None,
    ) -> VerificationReport:
        """Verify all deterministic rules and formal mathematical invariants on ``dag``."""
        violations: list[DAGViolation] = []
        n = len(dag.nodes)

        # 1. Deterministic unit, schema, and vague-quantity rules.
        if source_text is not None:
            vague_hit = check_vague_protocol_text(source_text)
            if vague_hit is not None:
                kind, phrase = vague_hit
                violations.append(
                    DAGViolation(
                        code="VAGUE_QUANTITY",
                        category="deterministic_rule",
                        message=f"Ambiguous protocol phrase {phrase!r} ({kind}) rejected.",
                        witness={"kind": kind, "phrase": phrase},
                    )
                )

        parsed_steps: list[Step] = []
        for idx, nd in enumerate(dag.nodes):
            if nd.node_id != idx:
                violations.append(
                    DAGViolation(
                        code="NON_CANONICAL_NODE_ID",
                        category="deterministic_rule",
                        message=f"Expected node_id={idx}, got {nd.node_id}.",
                        witness={"expected": idx, "actual": nd.node_id},
                    )
                )
            if not math.isfinite(nd.duration_s) or nd.duration_s <= 0.0:
                violations.append(
                    DAGViolation(
                        code="INVALID_DURATION",
                        category="deterministic_rule",
                        message=f"Node {idx} has non-positive duration_s={nd.duration_s!r}.",
                        witness={"node_id": idx, "duration_s": nd.duration_s},
                    )
                )
            raw_clause = str(nd.params.get("raw_clause", ""))
            if raw_clause:
                vhit = check_vague_protocol_text(raw_clause)
                if vhit is not None:
                    violations.append(
                        DAGViolation(
                            code="VAGUE_QUANTITY",
                            category="deterministic_rule",
                            message=f"Node {idx} contains vague quantity {vhit[1]!r}.",
                            witness={"node_id": idx, "phrase": vhit[1]},
                        )
                    )
            try:
                st = step_from_dict(nd.step)
                parsed_steps.append(st)
            except ValueError as exc:
                violations.append(
                    DAGViolation(
                        code="NON_CANONICAL_UNIT_OR_STEP",
                        category="deterministic_rule",
                        message=f"Node {idx} failed canonical step validation: {exc}",
                        witness={"node_id": idx, "step": dict(nd.step)},
                    )
                )

        # 2. Tip & cross-branch reagent hygiene rules.
        by_shared_tip: dict[str, list[ProtocolStepNode]] = {}
        for nd in dag.nodes:
            if nd.tip_policy == "reuse_dirty_tip" and nd.shared_tip_id is None:
                violations.append(
                    DAGViolation(
                        code="CONTAMINATED_TIP_REUSE",
                        category="deterministic_rule",
                        message=f"Node {nd.node_id} uses reuse_dirty_tip without sterilization.",
                        witness={"node_id": nd.node_id, "reagent_taint": nd.reagent_taint},
                    )
                )
            if nd.shared_tip_id is not None:
                by_shared_tip.setdefault(nd.shared_tip_id, []).append(nd)

        for tip_id, tip_nodes in sorted(by_shared_tip.items()):
            non_diluent_taints: list[tuple[int, str]] = []
            for t_nd in tip_nodes:
                if t_nd.reagent_taint is not None and not is_diluent_reagent(t_nd.reagent_taint):
                    non_diluent_taints.append((t_nd.node_id, t_nd.reagent_taint))
            distinct_reagents = sorted({r for _, r in non_diluent_taints})
            if len(distinct_reagents) >= 2 or (
                len(tip_nodes) >= 2
                and any(t.tip_policy == "reuse_dirty_tip" for t in tip_nodes)
                and len(distinct_reagents) >= 1
            ):
                violations.append(
                    DAGViolation(
                        code="CONTAMINATED_TIP_REUSE",
                        category="deterministic_rule",
                        message=(
                            f"Shared unwashed tip {tip_id!r} reused across distinct "
                            f"non-diluent reagents {distinct_reagents}."
                        ),
                        witness={
                            "shared_tip_id": tip_id,
                            "node_ids": [t.node_id for t in tip_nodes],
                            "reagents": distinct_reagents,
                        },
                    )
                )

        # 3. Topological rank certificate (tau[u] < tau[v]) and acyclicity witness.
        edge_pairs: list[tuple[int, int]] = []
        for e in dag.edges:
            if not (0 <= e.src < n and 0 <= e.dst < n):
                violations.append(
                    DAGViolation(
                        code="OUT_OF_RANGE_EDGE",
                        category="formal_invariant",
                        message=f"Edge ({e.src} -> {e.dst}) endpoints outside 0..{n - 1}.",
                        witness={"src": e.src, "dst": e.dst},
                    )
                )
                continue
            edge_pairs.append((e.src, e.dst))
            tau_u = dag.nodes[e.src].topological_rank
            tau_v = dag.nodes[e.dst].topological_rank
            if not (tau_u < tau_v):
                violations.append(
                    DAGViolation(
                        code="TOPOLOGICAL_RANK_VIOLATION",
                        category="formal_invariant",
                        message=(
                            f"Edge ({e.src} -> {e.dst}) violates topological rank witness: "
                            f"tau[{e.src}]={tau_u} >= tau[{e.dst}]={tau_v}."
                        ),
                        witness={
                            "edge": [e.src, e.dst],
                            "tau_src": tau_u,
                            "tau_dst": tau_v,
                        },
                    )
                )

        topo_min = kahn_topological_sort(n, edge_pairs, prefer="min")
        if topo_min is None:
            cycle_witness = _find_minimal_directed_cycle(n, edge_pairs) or []
            violations.append(
                DAGViolation(
                    code="DEPENDENCY_CYCLE",
                    category="formal_invariant",
                    message=f"Directed dependency cycle detected: {cycle_witness}.",
                    witness={"minimal_cycle": cycle_witness},
                )
            )
            return VerificationReport(
                passed=False,
                protocol_id=dag.protocol_id,
                dag_sha256=dag.dag_sha256,
                violations=tuple(violations),
                checked_invariants=self.CHECKED_INVARIANTS,
                schedule_witness_s=None,
                confluent_well_volumes_nl=None,
            )

        topo_max = kahn_topological_sort(n, edge_pairs, prefer="max")
        assert topo_max is not None

        # 4. Bernstein Hazard Completeness & Extremal Linearization Confluence.
        adj_mask = [0] * n
        for u, v in edge_pairs:
            adj_mask[u] |= 1 << v
        reach_mask = [0] * n
        for u in reversed(topo_min):
            rm = adj_mask[u]
            tmp = rm
            while tmp:
                lsb = tmp & -tmp
                w = lsb.bit_length() - 1
                rm |= reach_mask[w]
                tmp ^= lsb
            reach_mask[u] = rm

        unordered_hazards: list[tuple[int, int, str, str]] = []
        for i in range(n):
            for j in range(i + 1, n):
                conflict = _classify_pair_conflict(dag.nodes[i], dag.nodes[j])
                if conflict is None:
                    continue
                i_to_j = bool(reach_mask[i] & (1 << j))
                j_to_i = bool(reach_mask[j] & (1 << i))
                if not i_to_j and not j_to_i:
                    unordered_hazards.append((i, j, conflict[0], conflict[1]))

        for u, v, kind, resource in unordered_hazards:
            violations.append(
                DAGViolation(
                    code="BERNSTEIN_UNORDERED_HAZARD",
                    category="formal_invariant",
                    message=(
                        f"Conflicting {kind} operations ({u}, {v}) on resource {resource!r} "
                        f"are causally incomparable in transitive closure."
                    ),
                    witness={
                        "nodes": [u, v],
                        "hazard_kind": kind,
                        "resource": resource,
                    },
                )
            )

        sim_min = simulate_dag_linearization(dag, topo_min)
        sim_max = simulate_dag_linearization(dag, topo_max)

        diverged_pair: tuple[tuple[int, ...], tuple[int, ...], list[str]] | None = None
        if sim_min.well_states != sim_max.well_states or sim_min.readouts != sim_max.readouts:
            diff_wells = sorted(
                w
                for w in set(sim_min.well_states) | set(sim_max.well_states)
                if sim_min.well_states.get(w) != sim_max.well_states.get(w)
            )
            if not diff_wells and sim_min.readouts != sim_max.readouts:
                diff_wells = ["readout_snapshot"]
            diverged_pair = (topo_min, topo_max, diff_wells)
        elif unordered_hazards:
            # Also check targeted extremal witness schedules for any unordered hazard pair.
            for u, v, _, _ in unordered_hazards:
                ord_uv = _priority_order_putting_first_before_second(n, edge_pairs, u, v)
                ord_vu = _priority_order_putting_first_before_second(n, edge_pairs, v, u)
                if ord_uv is not None and ord_vu is not None:
                    s_uv = simulate_dag_linearization(dag, ord_uv)
                    s_vu = simulate_dag_linearization(dag, ord_vu)
                    if s_uv.well_states != s_vu.well_states or s_uv.readouts != s_vu.readouts:
                        diff_wells = sorted(
                            w
                            for w in set(s_uv.well_states) | set(s_vu.well_states)
                            if s_uv.well_states.get(w) != s_vu.well_states.get(w)
                        )
                        if not diff_wells:
                            diff_wells = ["readout_snapshot"]
                        diverged_pair = (ord_uv, ord_vu, diff_wells)
                        break

        if diverged_pair is not None:
            ord_a, ord_b, diff_res = diverged_pair
            violations.append(
                DAGViolation(
                    code="NON_CONFLUENT_LINEARIZATIONS",
                    category="formal_invariant",
                    message=(
                        f"Topological linearizations diverge on final physical state "
                        f"for resources {diff_res}."
                    ),
                    witness={
                        "order_a": list(ord_a),
                        "order_b": list(ord_b),
                        "divergent_resources": diff_res,
                    },
                )
            )

        # 5. Integer-nanoliter well volume [0, capacity_nl] safety across cuts & prefixes.
        for sim in (sim_min, sim_max):
            for node_id, loc, neg_vol in sim.underflow_events:
                violations.append(
                    DAGViolation(
                        code="VOLUME_UNDERFLOW",
                        category="formal_invariant",
                        message=(
                            f"Node {node_id} drives {loc!r} below 0 nL "
                            f"(volume_nl={neg_vol})."
                        ),
                        witness={"node_id": node_id, "location": loc, "volume_nl": neg_vol},
                    )
                )
                break
            for node_id, loc, over_vol, cap_nl in sim.overflow_events:
                violations.append(
                    DAGViolation(
                        code="VOLUME_OVERFLOW",
                        category="formal_invariant",
                        message=(
                            f"Node {node_id} overflows {loc!r}: "
                            f"{over_vol} nL > capacity {cap_nl} nL."
                        ),
                        witness={
                            "node_id": node_id,
                            "location": loc,
                            "volume_nl": over_vol,
                            "capacity_nl": cap_nl,
                        },
                    )
                )
                break
            for node_id, loc, mix_nl, cur_nl in sim.dry_mix_events:
                violations.append(
                    DAGViolation(
                        code="DRY_WELL_MIX",
                        category="formal_invariant",
                        message=(
                            f"Node {node_id} mixes {mix_nl} nL in {loc!r} "
                            f"when well holds only {cur_nl} nL."
                        ),
                        witness={
                            "node_id": node_id,
                            "location": loc,
                            "mix_volume_nl": mix_nl,
                            "current_volume_nl": cur_nl,
                        },
                    )
                )
                break

        # Also verify additive volume_deltas_nl across wavefront downward-closed cuts.
        cut_nodes: list[int] = []
        for layer in dag.depth_layers:
            cut_nodes.extend(layer)
            for loc, cap_nl in sorted(dag.well_capacities_nl.items()):
                cut_vol = dag.initial_volumes_nl.get(loc, 0) + sum(
                    dag.nodes[u].volume_deltas_nl.get(loc, 0) for u in cut_nodes
                )
                if cut_vol < 0:
                    violations.append(
                        DAGViolation(
                            code="VOLUME_UNDERFLOW",
                            category="formal_invariant",
                            message=f"Wavefront cut {cut_nodes} underflows {loc!r} ({cut_vol} nL).",
                            witness={"cut": list(cut_nodes), "location": loc, "volume_nl": cut_vol},
                        )
                    )
                    break
                if cut_vol > cap_nl:
                    violations.append(
                        DAGViolation(
                            code="VOLUME_OVERFLOW",
                            category="formal_invariant",
                            message=(
                                f"Wavefront cut {cut_nodes} overflows {loc!r} "
                                f"({cut_vol} nL > {cap_nl} nL)."
                            ),
                            witness={
                                "cut": list(cut_nodes),
                                "location": loc,
                                "volume_nl": cut_vol,
                                "capacity_nl": cap_nl,
                            },
                        )
                    )
                    break

        # 6. Causal step-flow order verification along topological execution order.
        if len(parsed_steps) == n:
            ordered_steps = [parsed_steps[idx] for idx in topo_min]
            order_issues = find_order_violations(
                ordered_steps,
                include_uninitialized=True,
                use_fastpath=False,
            )
            for pos_a, pos_b, reason in order_issues:
                node_a = topo_min[pos_a] if 0 <= pos_a < n else pos_a
                node_b = topo_min[pos_b] if 0 <= pos_b < n else pos_b
                violations.append(
                    DAGViolation(
                        code="CAUSAL_ORDER_VIOLATION",
                        category="formal_invariant",
                        message=(
                            f"Topological execution violates causal wet-lab step flow "
                            f"between node {node_a} and node {node_b}: {reason}"
                        ),
                        witness={
                            "node_a": node_a,
                            "node_b": node_b,
                            "reason": reason,
                            "topological_order": list(topo_min),
                        },
                    )
                )

        # 7. Bellman-Ford Difference-Bound System feasibility on [min_lag_s, max_lag_s].
        schedule_s, neg_cycle, bf_err = _solve_difference_bounds_bellman_ford(
            dag.nodes, dag.edges
        )
        if schedule_s is None:
            violations.append(
                DAGViolation(
                    code="DEADLINE_INFEASIBLE",
                    category="formal_invariant",
                    message=bf_err or "Infeasible temporal difference-bound system.",
                    witness={"negative_cycle": neg_cycle or []},
                )
            )

        passed = len(violations) == 0
        confluent_vols = (
            {w: st_v.volume_nl for w, st_v in sim_min.well_states.items()} if passed else None
        )
        return VerificationReport(
            passed=passed,
            protocol_id=dag.protocol_id,
            dag_sha256=dag.dag_sha256,
            violations=tuple(violations),
            checked_invariants=self.CHECKED_INVARIANTS,
            schedule_witness_s=schedule_s,
            confluent_well_volumes_nl=confluent_vols,
        )


# ---------------------------------------------------------------------------
# Non-Standard Protocol Normalizer + Pluggable LLM Backends + CEGAR Loop
# ---------------------------------------------------------------------------


PROTOCOL_NORMALIZATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["protocol_id", "steps"],
    "properties": {
        "protocol_id": {"type": "string"},
        "steps": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["transfer", "mix", "incubate", "wash", "read"],
                    },
                    "source": {"type": "string"},
                    "dest": {"type": "string"},
                    "well": {"type": ["string", "null"]},
                    "plate": {"type": ["string", "null"]},
                    "volume": {"type": "number"},
                    "unit": {"type": "string", "enum": ["uL", "mL"]},
                    "cycles": {"type": "integer"},
                    "temperature": {"type": "number"},
                    "time": {"type": "number"},
                    "time_unit": {"type": "string", "enum": ["min", "s"]},
                    "mode": {"type": "string", "enum": list(VALID_READ_MODES)},
                    "wavelength": {"type": ["integer", "null"]},
                },
            },
        },
        "deadlines": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["src", "dst"],
                "properties": {
                    "src": {"type": "integer"},
                    "dst": {"type": "integer"},
                    "min_lag_s": {"type": "number"},
                    "max_lag_s": {"type": ["number", "null"]},
                },
            },
        },
    },
}


@runtime_checkable
class LLMBackend(TypingProtocol):
    """Pluggable JSON-schema LLM backend interface for non-standard protocol normalization."""

    def generate_protocol_json(
        self,
        prompt: str,
        *,
        json_schema: Mapping[str, Any],
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Generate structured protocol JSON conforming to ``json_schema``."""


class UrllibJSONSchemaLLMBackend:
    """Zero-dependency ``urllib.request`` HTTPS JSON-schema client (OpenAI / Gemini / Anthropic)."""

    def __init__(
        self,
        *,
        provider: Literal["openai", "gemini", "anthropic"] = "openai",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.provider = provider
        self.timeout_s = timeout_s
        if provider == "openai":
            self.model = _resolve_llm_model(model)
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            self.base_url = (
                base_url
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1/chat/completions"
            )
        elif provider == "gemini":
            self.model = _resolve_llm_model(model)
            self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
            self.base_url = (
                base_url
                or f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent"
            )
        elif provider == "anthropic":
            self.model = _resolve_llm_model(model)
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            self.base_url = base_url or "https://api.anthropic.com/v1/messages"
        else:
            raise ValueError(f"unsupported LLM provider: {provider!r}")

    def generate_protocol_json(
        self,
        prompt: str,
        *,
        json_schema: Mapping[str, Any],
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(f"API key not configured for provider {self.provider!r}")

        system_msg = (
            "Convert wet-lab protocol prose into canonical twinstep JSON steps ordered by true "
            "causal execution order (resolving retroactive 'after'/'before' clauses, "
            "canonicalizing RT=25C, on ice=4C, overnight=720min, and rejecting vague quantities)."
        )
        user_msg = prompt
        if feedback:
            joined_fb = "\n".join(f"- {item}" for item in feedback)
            user_msg = (
                f"{prompt}\n\nRepair the previous candidate to resolve these formal verifier "
                f"counterexamples:\n{joined_fb}"
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        url = self.base_url
        body: dict[str, Any]

        if self.provider == "openai":
            headers["Authorization"] = f"Bearer {self.api_key}"
            body = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "twinstep_protocol_dag",
                        "strict": True,
                        "schema": dict(json_schema),
                    },
                },
            }
        elif self.provider == "gemini":
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}key={self.api_key}"
            body = {
                "systemInstruction": {"parts": [{"text": system_msg}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
        else:
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
            body = {
                "model": self.model,
                "max_tokens": 2048,
                "temperature": 0.0,
                "system": system_msg,
                "messages": [{"role": "user", "content": user_msg}],
                "tools": [
                    {
                        "name": "emit_protocol",
                        "description": "Emit canonical protocol JSON",
                        "input_schema": dict(json_schema),
                    }
                ],
                "tool_choice": {"type": "tool", "name": "emit_protocol"},
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM HTTP request failed: {exc}") from exc

        if self.provider == "openai":
            content = raw_resp["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        elif self.provider == "gemini":
            content = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(content)
        else:
            blocks = raw_resp.get("content", [])
            tool_block = next((b for b in blocks if b.get("type") == "tool_use"), None)
            if tool_block is None:
                raise RuntimeError("Anthropic response missing tool_use payload")
            parsed = tool_block["input"]

        if not isinstance(parsed, dict):
            raise ValueError("LLM backend must return a JSON object")
        return parsed


_SENTENCE_SPLIT_RE = re.compile(r"(?:[;\n]+|\.\s+(?=[A-Z0-9]))")
_LEADING_DISCOURSE_RE = re.compile(
    r"^(?:\d+[\.\)]\s*|[-*]\s*)?"
    r"(?:meanwhile|in\s+parallel|simultaneously|separately|concomitantly|"
    r"next|then|subsequently|finally|afterwards)[,\s]+",
    re.IGNORECASE,
)
_BEFORE_PREFIX_RE = re.compile(
    r"^(?:before|prior\s+to)\s+(?P<later>[^,]+),\s*(?P<earlier>.+)$",
    re.IGNORECASE,
)
_AFTER_PREFIX_RE = re.compile(
    r"^(?:after|once|following|upon)\s+(?P<earlier>[^,]+),\s*(?P<later>.+)$",
    re.IGNORECASE,
)
_INFIX_AFTER_RE = re.compile(
    r"^(?P<later>.+?)\s+(?:only\s+after|after|once|following)\s+(?P<earlier>.+)$",
    re.IGNORECASE,
)
_INFIX_BEFORE_RE = re.compile(
    r"^(?P<earlier>.+?)\s+(?:before|prior\s+to)\s+(?P<later>.+)$",
    re.IGNORECASE,
)
_WHILE_SPLIT_RE = re.compile(
    r"^(?P<branch_a>.+?)\s+(?:while|whilst|whereas)\s+(?P<branch_b>.+)$",
    re.IGNORECASE,
)

_VOL_EXTRACT_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>uL|ul|\u00b5L|\u03bcL|\u00b5l|\u03bcl|mL|ml|nL|nl)\b"
)
_CYCLES_EXTRACT_RE = re.compile(
    r"(?:(?P<pre>\d+)\s*x\b|\b(?P<post>\d+)\s*(?:x|cycles?|reps?|times?)\b)",
    re.IGNORECASE,
)
_TEMP_NUM_RE = re.compile(
    r"(?P<temp>[-+]?\d+(?:\.\d+)?)\s*(?:\u00b0|deg(?:rees?)?\s*)?C\b",
    re.IGNORECASE,
)
_TIME_NUM_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|sec|s)\b",
    re.IGNORECASE,
)
_WAVELENGTH_RE = re.compile(r"(?P<wl>\d{3,4})\s*nm\b", re.IGNORECASE)
_DEADLINE_RE = re.compile(
    r"(?:within|max_lag|quench\s+within)\s+(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>minutes?|mins?|min|seconds?|secs?|sec|s)\b",
    re.IGNORECASE,
)
_LOC_TOKEN_RE = re.compile(
    r"\b(?:(?:reservoir|stock|trough|waste|plate\d+):[A-Za-z0-9_]+|"
    r"[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))\b"
)
_FROM_TO_RE = re.compile(
    r"\bfrom\s+(?P<src>(?:reservoir|stock|trough|waste|plate\d+):[A-Za-z0-9_]+|"
    r"[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))"
    r"\s+(?:to|into)\s+"
    r"(?P<dst>(?:reservoir|stock|trough|waste|plate\d+):[A-Za-z0-9_]+|"
    r"[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))\b",
    re.IGNORECASE,
)
_TO_FROM_RE = re.compile(
    r"\b(?:to|into)\s+"
    r"(?P<dst>(?:reservoir|stock|trough|waste|plate\d+):[A-Za-z0-9_]+|"
    r"[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))"
    r"\s+from\s+"
    r"(?P<src>(?:reservoir|stock|trough|waste|plate\d+):[A-Za-z0-9_]+|"
    r"[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))\b",
    re.IGNORECASE,
)
_ADD_BARE_REAGENT_RE = re.compile(
    r"\b(?:transfer(?:ring)?|add(?:ing)?|dispens(?:e|ing)|pipett(?:e|ing)|load(?:ing)?)\s+"
    r"\d+(?:\.\d+)?\s*(?:uL|ul|\u00b5L|\u03bcL|mL|ml|nL|nl)\s+(?:of\s+)?"
    r"(?P<reagent>[A-Za-z][A-Za-z0-9_]*)\s+(?:to|into)\s+"
    r"(?P<dst>(?:plate\d+:)?[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))\b",
    re.IGNORECASE,
)
_PLATE_ID_RE = re.compile(r"\b(plate\d+)\b", re.IGNORECASE)


def _extract_canonical_volume(clause: str) -> tuple[float, Literal["uL", "mL"]] | None:
    m = _VOL_EXTRACT_RE.search(clause)
    if m is None:
        return None
    raw_val = float(m.group("val"))
    raw_u = m.group("unit")
    nl = volume_to_nl(raw_val, raw_u)
    if raw_u in ("mL", "ml") and nl % NL_PER_ML == 0:
        return (float(nl // NL_PER_ML), "mL")
    if raw_u in ("mL", "ml"):
        return (round(nl / float(NL_PER_ML), 6), "mL")
    return (nl_to_ul(nl), "uL")


def _extract_temperature_c(clause: str) -> float | None:
    m = _TEMP_NUM_RE.search(clause)
    if m is not None:
        return float(m.group("temp"))
    low = clause.lower()
    if re.search(r"\bdry\s+ice\b", low):
        return -78.0
    if re.search(r"\b(?:on\s+ice|ice[- ]bath|ice[- ]cold|ice)\b", low):
        return 4.0
    if re.search(r"\b(?:rt|room\s+temp(?:erature)?|ambient(?:\s+temperature)?)\b", low):
        return 25.0
    if re.search(r"\bbody\s+temp(?:erature)?\b", low):
        return 37.0
    return None


def _extract_duration(clause: str) -> tuple[float, Literal["min", "s"]] | None:
    # Ignore any deadline substring so "incubate 2 min within 150 s" reads 2 min.
    cleaned = _DEADLINE_RE.sub("", clause)
    if re.search(r"\b(?:overnight|o/n)\b", cleaned, re.IGNORECASE):
        return (720.0, "min")
    m = _TIME_NUM_RE.search(cleaned)
    if m is None:
        return None
    val = float(m.group("val"))
    u_low = m.group("unit").lower()
    if u_low.startswith("h"):
        return (round(val * 60.0, 6), "min")
    if u_low.startswith("m"):
        return (val, "min")
    return (val, "s")


def _extract_deadline_s(clause: str) -> float | None:
    m = _DEADLINE_RE.search(clause)
    if m is None:
        return None
    val = float(m.group("val"))
    u_low = m.group("unit").lower()
    return val * 60.0 if u_low.startswith("m") else val


def split_discourse_clauses(
    text: str,
    *,
    naive_surface_order: bool = False,
) -> list[tuple[str, float | None]]:
    """Split non-standard prose into ordered atomic step clauses ``(clause, max_lag_s)``.

    When ``naive_surface_order=False`` (default), retroactive temporal constructs
    (``"do B after A"``, ``"before B, do A"``) are reordered into true causal order ``[A, B]``.
    When ``naive_surface_order=True``, clauses stay in surface mention order ``[B, A]``
    to model the ``retroactive_prose_misparse`` fault family.
    """
    raw_sentences = [s.strip().rstrip(".") for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    atomic: list[tuple[str, float | None]] = []

    def _emit_pair(first_c: str, second_c: str, surface_first: str, surface_second: str) -> None:
        if naive_surface_order:
            c1, c2 = surface_first.strip(), surface_second.strip()
        else:
            c1, c2 = first_c.strip(), second_c.strip()
        dl = _extract_deadline_s(c2) or _extract_deadline_s(c1)
        atomic.append((c1, None))
        atomic.append((c2, dl))

    for sent in raw_sentences:
        core = _LEADING_DISCOURSE_RE.sub("", sent).strip()
        if not core:
            continue

        m_before = _BEFORE_PREFIX_RE.match(core)
        if m_before is not None:
            later = m_before.group("later")
            earlier = m_before.group("earlier")
            _emit_pair(earlier, later, later, earlier)
            continue

        m_after_pre = _AFTER_PREFIX_RE.match(core)
        if m_after_pre is not None:
            earlier = m_after_pre.group("earlier")
            later = m_after_pre.group("later")
            _emit_pair(earlier, later, earlier, later)
            continue

        m_infix_after = _INFIX_AFTER_RE.match(core)
        if m_infix_after is not None:
            later = m_infix_after.group("later")
            earlier = m_infix_after.group("earlier")
            _emit_pair(earlier, later, later, earlier)
            continue

        m_infix_before = _INFIX_BEFORE_RE.match(core)
        if m_infix_before is not None:
            earlier = m_infix_before.group("earlier")
            later = m_infix_before.group("later")
            _emit_pair(earlier, later, earlier, later)
            continue

        m_while = _WHILE_SPLIT_RE.match(core)
        if m_while is not None:
            ba = m_while.group("branch_a").strip()
            bb = m_while.group("branch_b").strip()
            atomic.append((ba, _extract_deadline_s(ba)))
            atomic.append((bb, _extract_deadline_s(bb)))
            continue

        atomic.append((core, _extract_deadline_s(core)))

    return atomic


def parse_atomic_clause_to_step_dict(clause: str) -> dict[str, Any]:
    """Parse one atomic wet-lab action clause into a canonical ``twinstep`` step dict."""
    vhit = check_vague_protocol_text(clause)
    if vhit is not None:
        raise VagueProtocolInputError(
            f"Ambiguous protocol clause {clause!r}: matched vague token {vhit[1]!r}",
            clause=clause,
            token=vhit[1],
        )

    clean = _LEADING_DISCOURSE_RE.sub("", clause).strip().rstrip(".")
    low = clean.lower()

    # 1. Read / Measure step
    if re.search(r"\b(?:read(?:ing)?|measur(?:e|ing))\b", low):
        pl_m = _PLATE_ID_RE.search(clean)
        plate = pl_m.group(1).lower() if pl_m is not None else "plate1"
        mode = "absorbance"
        for cand_mode in VALID_READ_MODES:
            if cand_mode in low:
                mode = cand_mode
                break
        wl_m = _WAVELENGTH_RE.search(clean)
        wl: int | None = int(wl_m.group("wl")) if wl_m is not None else None
        if wl is None and mode in ("absorbance", "fluorescence", "turbidity"):
            wl = 450
        return {"type": "read", "plate": plate, "mode": mode, "wavelength": wl}

    # 2. Wash step ("3x wash plate1 with 300 uL", "wash A1 (200 uL, 2x)")
    if re.search(r"\bwash(?:ing)?\b", low):
        vol_pair = _extract_canonical_volume(clean)
        if vol_pair is None:
            raise VagueProtocolInputError(
                f"Wash clause missing explicit numeric volume: {clause!r}",
                clause=clause,
                token="missing_wash_volume",
            )
        cyc_m = _CYCLES_EXTRACT_RE.search(clean)
        cycles = (
            int(cyc_m.group("pre") or cyc_m.group("post"))
            if cyc_m is not None
            else 3
        )
        locs = [m.group(0) for m in _LOC_TOKEN_RE.finditer(clean)]
        well_locs = [loc for loc in locs if is_well_ref(loc)]
        pl_m = _PLATE_ID_RE.search(clean)
        out_wash: dict[str, Any] = {
            "type": "wash",
            "volume": vol_pair[0],
            "unit": vol_pair[1],
            "cycles": cycles,
        }
        if well_locs:
            out_wash["well"] = well_locs[0]
        else:
            out_wash["plate"] = pl_m.group(1).lower() if pl_m is not None else "plate1"
        return out_wash

    # 3. Mix step ("mix A1 (50 uL, 3x)", "pipette mix 50 uL in plate1:A1 for 5 cycles")
    if re.search(r"\bmix(?:ing)?\b", low):
        vol_pair = _extract_canonical_volume(clean)
        if vol_pair is None:
            raise VagueProtocolInputError(
                f"Mix clause missing explicit numeric volume: {clause!r}",
                clause=clause,
                token="missing_mix_volume",
            )
        cyc_m = _CYCLES_EXTRACT_RE.search(clean)
        cycles = (
            int(cyc_m.group("pre") or cyc_m.group("post"))
            if cyc_m is not None
            else 3
        )
        locs = [m.group(0) for m in _LOC_TOKEN_RE.finditer(clean) if is_well_ref(m.group(0))]
        if not locs:
            raise ValueError(f"Mix clause missing target assay well: {clause!r}")
        return {
            "type": "mix",
            "well": locs[0],
            "volume": vol_pair[0],
            "unit": vol_pair[1],
            "cycles": cycles,
        }

    # 4. Incubate step ("incubate plate1 at RT overnight", "incubate on ice for 15 min")
    if re.search(r"\b(?:incubat(?:e|ing)|hold(?:ing)?|chill(?:ing)?|heat(?:ing)?)\b", low):
        temp_c = _extract_temperature_c(clean)
        dur = _extract_duration(clean)
        if temp_c is None:
            raise VagueProtocolInputError(
                f"Incubate clause missing explicit temperature or shorthand: {clause!r}",
                clause=clause,
                token="missing_temperature",
            )
        if dur is None:
            raise VagueProtocolInputError(
                f"Incubate clause missing explicit numeric or overnight duration: {clause!r}",
                clause=clause,
                token="missing_duration",
            )
        pl_m = _PLATE_ID_RE.search(clean)
        inc_dict: dict[str, Any] = {
            "type": "incubate",
            "temperature": temp_c,
            "time": dur[0],
            "time_unit": dur[1],
        }
        if pl_m is not None:
            inc_dict["plate"] = pl_m.group(1).lower()
        return inc_dict

    # 5. Transfer / Add / Dispense / Aspirate step
    if re.search(
        r"\b(?:transfer(?:ring)?|add(?:ing)?|dispens(?:e|ing)|pipett(?:e|ing)|"
        r"load(?:ing)?|aspirat(?:e|ing)|quench(?:ing)?)\b",
        low,
    ):
        vol_pair = _extract_canonical_volume(clean)
        if vol_pair is None:
            raise VagueProtocolInputError(
                f"Transfer clause missing explicit numeric volume: {clause!r}",
                clause=clause,
                token="missing_transfer_volume",
            )
        m_ft = _FROM_TO_RE.search(clean)
        if m_ft is not None:
            src, dst = m_ft.group("src"), m_ft.group("dst")
        else:
            m_tf = _TO_FROM_RE.search(clean)
            if m_tf is not None:
                src, dst = m_tf.group("src"), m_tf.group("dst")
            else:
                m_add = _ADD_BARE_REAGENT_RE.search(clean)
                if m_add is not None:
                    reagent = m_add.group("reagent").lower()
                    src = f"reservoir:{reagent}"
                    dst = m_add.group("dst")
                else:
                    locs = [m.group(0) for m in _LOC_TOKEN_RE.finditer(clean)]
                    if len(locs) >= 2:
                        src, dst = locs[0], locs[1]
                    elif len(locs) == 1 and is_well_ref(locs[0]):
                        src, dst = "reservoir:reagent", locs[0]
                    else:
                        raise ValueError(
                            f"Transfer clause missing source/destination locations: {clause!r}"
                        )
        return {
            "type": "transfer",
            "source": src,
            "dest": dst,
            "volume": vol_pair[0],
            "unit": vol_pair[1],
        }

    raise ValueError(f"Unrecognized protocol step clause: {clause!r}")


class OfflineDiscourseParserBackend:
    """Deterministic discourse-aware non-standard wet-lab prose parser fallback."""

    def __init__(self, *, naive_surface_order: bool = False) -> None:
        self.naive_surface_order = naive_surface_order

    def generate_protocol_json(
        self,
        prompt: str,
        *,
        json_schema: Mapping[str, Any],
        feedback: Sequence[str] = (),
    ) -> dict[str, Any]:
        _ = json_schema
        # If verifier feedback flags a causal order violation on naive mode, switch to discourse!
        use_naive = self.naive_surface_order and not feedback
        clauses = split_discourse_clauses(prompt, naive_surface_order=use_naive)
        if not clauses:
            raise ValueError("Protocol text must contain at least one actionable clause")

        steps: list[dict[str, Any]] = []
        deadlines: list[dict[str, Any]] = []
        for idx, (clause, max_lag_s) in enumerate(clauses):
            st_dict = parse_atomic_clause_to_step_dict(clause)
            steps.append(st_dict)
            if max_lag_s is not None and idx > 0:
                deadlines.append(
                    {
                        "src": idx - 1,
                        "dst": idx,
                        "min_lag_s": 0.0,
                        "max_lag_s": max_lag_s,
                    }
                )
        return {
            "protocol_id": "normalized_protocol",
            "steps": steps,
            "deadlines": deadlines,
        }


def _canonicalize_candidate_step_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize colloquial units or string temperatures inside a candidate step mapping."""
    out = dict(raw)
    st_type = str(out.get("type", "")).strip().lower()
    out["type"] = st_type

    if st_type in ("transfer", "mix", "wash"):
        raw_unit = str(out.get("unit", "uL")).strip()
        vol_raw = out.get("volume")
        if isinstance(vol_raw, str):
            vp = _extract_canonical_volume(vol_raw)
            if vp is None:
                raise VagueProtocolInputError(
                    f"Vague volume string {vol_raw!r}", clause=vol_raw, token=vol_raw
                )
            out["volume"], out["unit"] = vp
        elif isinstance(vol_raw, (int, float)) and not isinstance(vol_raw, bool):
            nl = volume_to_nl(float(vol_raw), raw_unit)
            if raw_unit in ("mL", "ml"):
                out["volume"] = round(nl / float(NL_PER_ML), 6)
                out["unit"] = "mL"
            else:
                out["volume"] = nl_to_ul(nl)
                out["unit"] = "uL"

    if st_type == "incubate":
        temp_raw = out.get("temperature")
        if isinstance(temp_raw, str):
            tc = _extract_temperature_c(temp_raw)
            if tc is None:
                raise VagueProtocolInputError(
                    f"Vague temperature string {temp_raw!r}", clause=temp_raw, token=temp_raw
                )
            out["temperature"] = tc
        time_raw = out.get("time")
        if isinstance(time_raw, str):
            dur = _extract_duration(time_raw)
            if dur is None:
                raise VagueProtocolInputError(
                    f"Vague duration string {time_raw!r}", clause=time_raw, token=time_raw
                )
            out["time"], out["time_unit"] = dur
        else:
            t_unit = str(out.get("time_unit", "min")).strip().lower()
            if t_unit in ("h", "hr", "hrs", "hour", "hours") and isinstance(
                time_raw, (int, float)
            ):
                out["time"] = float(time_raw) * 60.0
                out["time_unit"] = "min"
            elif t_unit in ("sec", "secs", "second", "seconds"):
                out["time_unit"] = "s"
            elif t_unit in ("mins", "minute", "minutes"):
                out["time_unit"] = "min"

    return out


def _symbolic_repair_step_order(steps: Sequence[Step]) -> list[Step]:
    """Counterexample-guided symbolic repair ordering prerequisites before consumers."""
    default_plate = infer_default_plate(steps)
    indexed = list(enumerate(steps))

    # Partition into stage-ordered buckets: external->well fills, well->well/mixes, incubates,
    # washes, reads, preserving relative order inside independent buckets.
    def _stage_bucket(item: tuple[int, Step]) -> tuple[int, int]:
        orig_i, st = item
        if isinstance(st, TransferStep):
            if not is_well_ref(st.source) and is_well_ref(st.dest):
                return (0, orig_i)
            return (1, orig_i)
        if isinstance(st, MixStep):
            return (2, orig_i)
        if isinstance(st, IncubateStep):
            return (3, orig_i)
        if isinstance(st, WashStep):
            return (4, orig_i)
        if isinstance(st, ReadStep):
            return (5, orig_i)
        return (6, orig_i)

    # Iteratively fix concrete pairwise order violations reported by find_order_violations.
    repaired = [st for _, st in indexed]
    for _ in range(len(repaired) * 2 + 1):
        issues = find_order_violations(
            repaired, include_uninitialized=False, use_fastpath=False
        )
        if not issues:
            break
        pos_bad, pos_prereq, _ = issues[0]
        if 0 <= pos_bad < pos_prereq < len(repaired):
            prereq_step = repaired.pop(pos_prereq)
            repaired.insert(pos_bad, prereq_step)
        else:
            repaired = [st for _, st in sorted(enumerate(repaired), key=_stage_bucket)]
            break
    _ = default_plate
    return repaired


@dataclass(frozen=True)
class NormalizationTrace:
    """Detailed CEGAR normalization trace returned by ``normalize_with_trace``."""

    dag: ProtocolDAG
    attempts: int
    feedback_history: tuple[str, ...]
    verification: VerificationReport


class LLMNonStandardProtocolNormalizer:
    """Normalizes messy/colloquial/retroactive protocol prose into a verified ``ProtocolDAG``."""

    def __init__(
        self,
        backend: LLMBackend | None = None,
        *,
        verifier: FormalTwinDAGVerifier | None = None,
        enable_symbolic_fallback_repair: bool = True,
    ) -> None:
        self.backend: LLMBackend = backend if backend is not None else self._default_backend()
        self.verifier = verifier if verifier is not None else FormalTwinDAGVerifier()
        self.enable_symbolic_fallback_repair = enable_symbolic_fallback_repair

    @staticmethod
    def _default_backend() -> LLMBackend:
        return OfflineDiscourseParserBackend()

    def normalize_with_trace(
        self,
        text: str,
        *,
        protocol_id: str = "normalized_protocol",
        max_repairs: int = 3,
    ) -> NormalizationTrace:
        """Compile ``text`` into a verified ``ProtocolDAG`` using up to ``max_repairs`` rounds."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Protocol text must be a non-empty string")

        # Hard fail-closed gate on ambiguous vague quantities before any LLM call.
        vhit = check_vague_protocol_text(text)
        if vhit is not None:
            raise VagueProtocolInputError(
                f"Ambiguous protocol text rejected ({vhit[0]}: {vhit[1]!r})",
                clause=text,
                token=vhit[1],
            )

        feedback: list[str] = []
        last_steps: list[Step] = []
        last_deadlines: dict[tuple[int, int], tuple[float, float | None]] = {}

        for attempt in range(max_repairs + 1):
            try:
                candidate_json = self.backend.generate_protocol_json(
                    text,
                    json_schema=PROTOCOL_NORMALIZATION_JSON_SCHEMA,
                    feedback=feedback,
                )
                raw_steps = candidate_json.get("steps")
                if not isinstance(raw_steps, Sequence) or not raw_steps:
                    raise ValueError("LLM candidate JSON missing non-empty 'steps' array")
                canon_dicts = [_canonicalize_candidate_step_dict(s) for s in raw_steps]
                typed_steps = [step_from_dict(d) for d in canon_dicts]
                last_steps = typed_steps

                deadlines_map: dict[tuple[int, int], tuple[float, float | None]] = {}
                for dl in candidate_json.get("deadlines") or ():
                    if isinstance(dl, Mapping):
                        u = int(dl["src"])
                        v = int(dl["dst"])
                        min_l = float(dl.get("min_lag_s", 0.0))
                        max_l_raw = dl.get("max_lag_s")
                        max_l = float(max_l_raw) if max_l_raw is not None else None
                        deadlines_map[(u, v)] = (min_l, max_l)
                last_deadlines = deadlines_map

                resolved_pid = str(candidate_json.get("protocol_id") or protocol_id)
                if protocol_id != "normalized_protocol":
                    resolved_pid = protocol_id

                # Allow candidate JSON to supply custom edges/nodes if testing faulty LLM graphs.
                if "dag" in candidate_json and isinstance(candidate_json["dag"], Mapping):
                    cand_dag = ProtocolDAG.from_dict(candidate_json["dag"])
                else:
                    cand_dag = build_twinstep_dag(
                        Protocol(protocol_id=resolved_pid, steps=tuple(typed_steps)),
                        edge_deadlines_s=deadlines_map or None,
                        metadata={"normalized_from_prose": True, "cegar_attempt": attempt + 1},
                    )
            except VagueProtocolInputError:
                raise
            except Exception as exc:
                feedback.append(f"SCHEMA_ERROR: {exc}")
                continue

            report = self.verifier.verify(cand_dag, source_text=text)
            if report.passed:
                return NormalizationTrace(
                    dag=cand_dag,
                    attempts=attempt + 1,
                    feedback_history=tuple(feedback),
                    verification=report,
                )

            for viol in report.violations:
                feedback.append(
                    f"{viol.code}: {viol.message} | witness={json.dumps(viol.witness)}"
                )

        # Counterexample-guided symbolic repair on concrete parsed steps if LLM exhausted retries.
        if self.enable_symbolic_fallback_repair and last_steps:
            repaired_steps = _symbolic_repair_step_order(last_steps)
            repaired_dag = build_twinstep_dag(
                Protocol(protocol_id=protocol_id, steps=tuple(repaired_steps)),
                edge_deadlines_s=last_deadlines or None,
                metadata={
                    "normalized_from_prose": True,
                    "cegar_symbolic_repair": True,
                },
            )
            rep_report = self.verifier.verify(repaired_dag, source_text=text)
            if rep_report.passed:
                return NormalizationTrace(
                    dag=repaired_dag,
                    attempts=max_repairs + 1,
                    feedback_history=tuple(feedback),
                    verification=rep_report,
                )

        raise ProtocolNormalizationError(
            f"Failed to normalize protocol {protocol_id!r} within max_repairs={max_repairs}: "
            f"{feedback[-1] if feedback else 'unknown error'}",
            attempts=max_repairs + 1,
            feedback_history=feedback,
        )

    def normalize_to_dag(
        self,
        text: str,
        *,
        protocol_id: str = "normalized_protocol",
        max_repairs: int = 3,
    ) -> ProtocolDAG:
        """Normalize non-standard protocol text into a formally verified ``ProtocolDAG``."""
        return self.normalize_with_trace(
            text, protocol_id=protocol_id, max_repairs=max_repairs
        ).dag


# ---------------------------------------------------------------------------
# Deterministic 6-Fault DAG Error Twin Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DAGTwinRecord:
    """Seeded DAG-level error twin pairing ``clean_dag`` with ``corrupted_dag`` + certificate."""

    id: str
    protocol_id: str
    clean_dag: ProtocolDAG
    corrupted_dag: ProtocolDAG
    fault_type: str
    fault_certificate: dict[str, Any]
    split: SplitName
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": "dag_error_detection",
            "protocol_id": self.protocol_id,
            "split": self.split,
            "fault_type": self.fault_type,
            "description": self.description,
            "fault_certificate": dict(self.fault_certificate),
            "clean_dag": self.clean_dag.to_dict(),
            "corrupted_dag": self.corrupted_dag.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DAGTwinRecord:
        pid = str(data["protocol_id"])
        sp = assign_protocol_split(pid, str(data.get("split") or "") or None)
        return cls(
            id=str(data["id"]),
            protocol_id=pid,
            clean_dag=ProtocolDAG.from_dict(data["clean_dag"]),
            corrupted_dag=ProtocolDAG.from_dict(data["corrupted_dag"]),
            fault_type=str(data["fault_type"]),
            fault_certificate=dict(data["fault_certificate"]),
            split=sp,
            description=str(data.get("description", "")),
        )


def _full_conflict_closure(dag: ProtocolDAG) -> dict[tuple[int, int], DependencyEdge]:
    """Reconstruct all forward pairwise conflict edges implied by ``dag``."""
    n = len(dag.nodes)
    edge_pairs = [(e.src, e.dst) for e in dag.edges]
    topo = kahn_topological_sort(n, edge_pairs, prefer="min")
    assert topo is not None

    adj_mask = [0] * n
    for u, v in edge_pairs:
        adj_mask[u] |= 1 << v
    reach_mask = [0] * n
    for u in reversed(topo):
        rm = adj_mask[u]
        tmp = rm
        while tmp:
            lsb = tmp & -tmp
            rm |= reach_mask[lsb.bit_length() - 1]
            tmp ^= lsb
        reach_mask[u] = rm

    closure: dict[tuple[int, int], DependencyEdge] = {}
    direct_map = {(e.src, e.dst): e for e in dag.edges}
    for u in range(n):
        for v in range(n):
            if u == v or not (reach_mask[u] & (1 << v)):
                continue
            if (u, v) in direct_map:
                closure[(u, v)] = direct_map[(u, v)]
            else:
                conf = _classify_pair_conflict(dag.nodes[u], dag.nodes[v])
                kind = conf[0] if conf is not None else "TEMPORAL"
                res = conf[1] if conf is not None else "transitive"
                closure[(u, v)] = DependencyEdge(src=u, dst=v, kind=kind, resource=res)
    return closure


def _inject_causal_edge_inversion(
    clean_dag: ProtocolDAG,
    rng: random.Random,
    verifier: FormalTwinDAGVerifier,
) -> tuple[ProtocolDAG, dict[str, Any], str]:
    """Fault (a): Invert a Hasse cover edge ``u -> v`` into ``v -> u`` on a RAW dependency."""
    closure = _full_conflict_closure(clean_dag)
    n = len(clean_dag.nodes)

    raw_covers = [e for e in clean_dag.edges if e.kind == "RAW"]
    other_covers = [e for e in clean_dag.edges if e.kind != "RAW"]
    candidates = list(raw_covers)
    rng.shuffle(candidates)
    shuffled_other = list(other_covers)
    rng.shuffle(shuffled_other)
    candidates.extend(shuffled_other)

    for cand in candidates:
        u, v = cand.src, cand.dst
        # Replace (u, v) in full conflict closure with (v, u) and transitively reduce.
        # Because (u, v) is a Hasse cover edge, (E+ \ {(u, v)}) U {(v, u)} is strictly acyclic!
        new_edges_list = [
            edge for key, edge in closure.items() if key != (u, v)
        ]
        inverted = DependencyEdge(
            src=v,
            dst=u,
            kind=cand.kind,
            resource=cand.resource,
            min_lag_s=cand.min_lag_s,
            max_lag_s=cand.max_lag_s,
        )
        new_edges_list.append(inverted)
        reduced = transitive_reduce_edges(n, new_edges_list)
        corrupted = ProtocolDAG.create(
            protocol_id=clean_dag.protocol_id,
            nodes=clean_dag.nodes,
            edges=reduced,
            initial_volumes_nl=clean_dag.initial_volumes_nl,
            well_capacities_nl=clean_dag.well_capacities_nl,
            recompute_ranks=True,
            metadata=clean_dag.metadata,
        )
        rep = verifier.verify(corrupted)
        codes = {viol.code for viol in rep.violations}
        if not rep.passed and "DEPENDENCY_CYCLE" not in codes:
            cert = {
                "fault_type": "causal_edge_inversion",
                "original_edge": [u, v],
                "inverted_edge": [v, u],
                "edge_kind": cand.kind,
                "resource": cand.resource,
            }
            desc = (
                f"Inverted {cand.kind} causal edge ({u} -> {v}) into ({v} -> {u}) "
                f"on resource {cand.resource!r}."
            )
            return corrupted, cert, desc

    raise ValueError(
        f"No invertible RAW/BARRIER cover edge found in protocol {clean_dag.protocol_id!r}"
    )


def _inject_dependency_cycle(
    clean_dag: ProtocolDAG,
    rng: random.Random,
) -> tuple[ProtocolDAG, dict[str, Any], str]:
    """Fault (b): Inject a feedback edge ``v -> u`` creating a directed cycle ``u -> ... -> u``."""
    n = len(clean_dag.nodes)
    adj: list[list[int]] = [[] for _ in range(n)]
    for e in clean_dag.edges:
        adj[e.src].append(e.dst)

    # Collect multi-hop paths u -> ... -> v (length >= 2 edges preferred, fallback length 1).
    multi_paths: list[list[int]] = []
    single_paths: list[list[int]] = []
    for start in range(n):
        queue: list[list[int]] = [[start]]
        head = 0
        while head < len(queue):
            path = queue[head]
            head += 1
            last = path[-1]
            for nxt in adj[last]:
                new_p = [*path, nxt]
                if len(new_p) >= 3:
                    multi_paths.append(new_p)
                else:
                    single_paths.append(new_p)
                if len(new_p) < 5:
                    queue.append(new_p)

    pool = multi_paths if multi_paths else single_paths
    if not pool:
        raise ValueError(f"Protocol {clean_dag.protocol_id!r} has no causal path for cycle twin")
    chosen_path = rng.choice(pool)
    u, v = chosen_path[0], chosen_path[-1]
    res = clean_dag.nodes[u].writes_resources[0] if clean_dag.nodes[u].writes_resources else "dag"
    feedback_edge = DependencyEdge(
        src=v,
        dst=u,
        kind="FEEDBACK_CYCLE",
        resource=res,
    )
    new_edges = (*clean_dag.edges, feedback_edge)
    corrupted = ProtocolDAG.create(
        protocol_id=clean_dag.protocol_id,
        nodes=clean_dag.nodes,
        edges=new_edges,
        initial_volumes_nl=clean_dag.initial_volumes_nl,
        well_capacities_nl=clean_dag.well_capacities_nl,
        recompute_ranks=False,
        metadata=clean_dag.metadata,
    )
    min_cycle = _find_minimal_directed_cycle(n, [(e.src, e.dst) for e in new_edges]) or [
        *chosen_path,
        u,
    ]
    cert = {
        "fault_type": "dependency_cycle_injection",
        "injected_edge": [v, u],
        "minimal_cycle": min_cycle,
    }
    desc = f"Injected feedback edge ({v} -> {u}) creating directed cycle {min_cycle}."
    return corrupted, cert, desc


def _inject_missing_hazard_race(
    clean_dag: ProtocolDAG,
    rng: random.Random,
) -> tuple[ProtocolDAG, dict[str, Any], str]:
    """Fault (c): Drop a Hasse WAW/RAW edge so two topological linearizations diverge."""
    n = len(clean_dag.nodes)
    well_edges = [e for e in clean_dag.edges if e.kind in ("RAW", "WAW")]
    other_edges = [e for e in clean_dag.edges if e.kind not in ("RAW", "WAW")]
    rng.shuffle(well_edges)
    rng.shuffle(other_edges)
    candidates = [*well_edges, *other_edges]

    fallback_match: tuple[ProtocolDAG, dict[str, Any], str] | None = None

    for cand in candidates:
        u, v = cand.src, cand.dst
        remaining = tuple(e for e in clean_dag.edges if not (e.src == u and e.dst == v))
        edge_pairs = [(e.src, e.dst) for e in remaining]
        lex_min = kahn_topological_sort(n, edge_pairs, prefer="min")
        lex_max = kahn_topological_sort(n, edge_pairs, prefer="max")
        if lex_min is None or lex_max is None:
            continue

        corrupted = ProtocolDAG.create(
            protocol_id=clean_dag.protocol_id,
            nodes=clean_dag.nodes,
            edges=remaining,
            initial_volumes_nl=clean_dag.initial_volumes_nl,
            well_capacities_nl=clean_dag.well_capacities_nl,
            recompute_ranks=True,
            metadata=clean_dag.metadata,
        )

        sim_min = simulate_dag_linearization(corrupted, lex_min)
        sim_max = simulate_dag_linearization(corrupted, lex_max)
        if sim_min.well_states != sim_max.well_states or sim_min.readouts != sim_max.readouts:
            diff_res = sorted(
                w
                for w in set(sim_min.well_states) | set(sim_max.well_states)
                if sim_min.well_states.get(w) != sim_max.well_states.get(w)
            )
            if not diff_res:
                diff_res = [cand.resource]
            cert = {
                "fault_type": "missing_hazard_race",
                "dropped_edge": [u, v],
                "edge_kind": cand.kind,
                "resource": cand.resource,
                "order_a": list(lex_min),
                "order_b": list(lex_max),
                "divergent_resources": diff_res,
            }
            desc = (
                f"Dropped {cand.kind} hazard edge ({u} -> {v}) on {cand.resource!r}, "
                f"yielding non-confluent lex-min vs lex-max well states on {diff_res}."
            )
            return corrupted, cert, desc

        # Also check priority-witness topological orders when v has an ancestor < u.
        ord_uv = _priority_order_putting_first_before_second(n, edge_pairs, u, v)
        ord_vu = _priority_order_putting_first_before_second(n, edge_pairs, v, u)
        if ord_uv is not None and ord_vu is not None and fallback_match is None:
            s_uv = simulate_dag_linearization(corrupted, ord_uv)
            s_vu = simulate_dag_linearization(corrupted, ord_vu)
            if s_uv.well_states != s_vu.well_states or s_uv.readouts != s_vu.readouts:
                diff_res = sorted(
                    w
                    for w in set(s_uv.well_states) | set(s_vu.well_states)
                    if s_uv.well_states.get(w) != s_vu.well_states.get(w)
                )
                if not diff_res:
                    diff_res = [cand.resource]
                cert_fb = {
                    "fault_type": "missing_hazard_race",
                    "dropped_edge": [u, v],
                    "edge_kind": cand.kind,
                    "resource": cand.resource,
                    "order_a": list(ord_uv),
                    "order_b": list(ord_vu),
                    "divergent_resources": diff_res,
                }
                desc_fb = (
                    f"Dropped {cand.kind} hazard edge ({u} -> {v}) on {cand.resource!r}, "
                    f"yielding divergent linearizations on {diff_res}."
                )
                fallback_match = (corrupted, cert_fb, desc_fb)

    if fallback_match is not None:
        return fallback_match
    raise ValueError(f"No race-inducing edge found in protocol {clean_dag.protocol_id!r}")


def _inject_quench_deadline_violation(
    clean_dag: ProtocolDAG,
    rng: random.Random,
) -> tuple[ProtocolDAG, dict[str, Any], str]:
    """Fault (d): Mutate step duration or lag bounds so quench deadline ``max_lag_s`` fails."""
    if not clean_dag.edges:
        raise ValueError(f"Protocol {clean_dag.protocol_id!r} has no edges for deadline twin")

    inc_edges = [e for e in clean_dag.edges if clean_dag.nodes[e.src].op == "incubate"]
    pool = inc_edges if inc_edges else list(clean_dag.edges)
    target = rng.choice(pool)
    u, v = target.src, target.dst
    u_node = clean_dag.nodes[u]

    nodes_mut = list(clean_dag.nodes)
    if u_node.op == "incubate":
        # Sensitive incubation exceeds tight exothermic quench window max_lag_s.
        max_lag_s = max(15.0, round(u_node.duration_s * 0.25, 2))
        if u_node.duration_s <= max_lag_s:
            st_dict = dict(u_node.step)
            st_dict["time"] = 30.0
            st_dict["time_unit"] = "min"
            nodes_mut[u] = replace(u_node, step=st_dict, duration_s=1800.0)
            max_lag_s = 120.0
        min_lag_s = target.min_lag_s
    else:
        # Exothermic addition -> quench edge given min_lag_s + duration_s > max_lag_s.
        max_lag_s = 10.0
        min_lag_s = 25.0

    req_span_s = round(nodes_mut[u].duration_s + min_lag_s, 4)
    edges_mut = tuple(
        replace(e, min_lag_s=min_lag_s, max_lag_s=max_lag_s)
        if (e.src == u and e.dst == v)
        else e
        for e in clean_dag.edges
    )
    corrupted = ProtocolDAG.create(
        protocol_id=clean_dag.protocol_id,
        nodes=nodes_mut,
        edges=edges_mut,
        initial_volumes_nl=clean_dag.initial_volumes_nl,
        well_capacities_nl=clean_dag.well_capacities_nl,
        recompute_ranks=True,
        metadata=clean_dag.metadata,
    )
    _, neg_cycle, _ = _solve_difference_bounds_bellman_ford(corrupted.nodes, corrupted.edges)
    cert = {
        "fault_type": "quench_deadline_violation",
        "edge": [u, v],
        "required_min_span_s": req_span_s,
        "max_lag_s": max_lag_s,
        "negative_cycle": neg_cycle or [u, v, u],
    }
    desc = (
        f"Exothermic/quench deadline violated on edge ({u} -> {v}): "
        f"required span {req_span_s:g}s > max_lag_s {max_lag_s:g}s."
    )
    return corrupted, cert, desc


def _inject_cross_branch_tip_contamination(
    clean_dag: ProtocolDAG,
    rng: random.Random,
) -> tuple[ProtocolDAG, dict[str, Any], str]:
    """Fault (e): Reuse an unwashed dirty tip across distinct non-diluent reagent branches."""
    liquid_nodes = [
        nd for nd in clean_dag.nodes if nd.op in ("transfer", "mix")
    ]
    if len(liquid_nodes) < 2:
        raise ValueError(
            f"Protocol {clean_dag.protocol_id!r} needs >= 2 liquid steps for tip contamination"
        )

    # Prefer pairs across independent branches with distinct non-diluent reagents.
    distinct_pairs: list[tuple[ProtocolStepNode, ProtocolStepNode]] = []
    for idx_a in range(len(liquid_nodes)):
        na = liquid_nodes[idx_a]
        if is_diluent_reagent(na.reagent_taint):
            continue
        for idx_b in range(idx_a + 1, len(liquid_nodes)):
            nb = liquid_nodes[idx_b]
            if is_diluent_reagent(nb.reagent_taint):
                continue
            if na.reagent_taint != nb.reagent_taint:
                distinct_pairs.append((na, nb))

    shared_tip_id = f"tip_dirty_{rng.randint(1, 96)}"
    nodes_mut = list(clean_dag.nodes)
    init_vols_mut = dict(clean_dag.initial_volumes_nl)
    caps_mut = dict(clean_dag.well_capacities_nl)

    if distinct_pairs:
        na, nb = rng.choice(distinct_pairs)
        u, v = na.node_id, nb.node_id
        reagent_a = str(na.reagent_taint)
        reagent_b = str(nb.reagent_taint)
        nodes_mut[u] = replace(na, tip_policy="reuse_dirty_tip", shared_tip_id=shared_tip_id)
        nodes_mut[v] = replace(nb, tip_policy="reuse_dirty_tip", shared_tip_id=shared_tip_id)
    else:
        # Protocol has only one non-diluent solute across branches; introduce a distinct
        # positive-control stock on the second branch and reuse the dirty tip across them.
        non_dil = [nd for nd in liquid_nodes if not is_diluent_reagent(nd.reagent_taint)]
        na = non_dil[0] if non_dil else liquid_nodes[0]
        nb = next(nd for nd in reversed(liquid_nodes) if nd.node_id != na.node_id)
        u, v = min(na.node_id, nb.node_id), max(na.node_id, nb.node_id)
        first_nd, second_nd = nodes_mut[u], nodes_mut[v]
        reagent_a = (
            str(first_nd.reagent_taint)
            if not is_diluent_reagent(first_nd.reagent_taint)
            else "stock:reagent_alpha"
        )
        reagent_b = "stock:positive_control"
        if reagent_b == reagent_a:
            reagent_b = "stock:competitor_ligand"

        nodes_mut[u] = replace(
            first_nd,
            reagent_taint=reagent_a,
            tip_policy="reuse_dirty_tip",
            shared_tip_id=shared_tip_id,
        )
        if second_nd.op == "transfer":
            st_dict = dict(second_nd.step)
            old_src = canonical_well(
                str(st_dict["source"]),
                str(clean_dag.metadata.get("default_plate") or "plate1"),
            )
            st_dict["source"] = reagent_b
            vol_nl = volume_to_nl(float(st_dict["volume"]), str(st_dict.get("unit", "uL")))
            new_deltas = dict(second_nd.volume_deltas_nl)
            if old_src in new_deltas:
                new_deltas[old_src] += vol_nl
                if new_deltas[old_src] == 0:
                    del new_deltas[old_src]
            new_deltas[reagent_b] = new_deltas.get(reagent_b, 0) - vol_nl
            init_vols_mut.setdefault(reagent_b, DEFAULT_RESERVOIR_INITIAL_NL)
            caps_mut.setdefault(reagent_b, DEFAULT_RESERVOIR_CAPACITY_NL)
            new_reads = tuple(
                sorted({*(r for r in second_nd.reads_resources if r != old_src), reagent_b})
            )
            nodes_mut[v] = replace(
                second_nd,
                step=st_dict,
                reads_resources=new_reads,
                volume_deltas_nl=new_deltas,
                reagent_taint=reagent_b,
                tip_policy="reuse_dirty_tip",
                shared_tip_id=shared_tip_id,
            )
        else:
            nodes_mut[v] = replace(
                second_nd,
                reagent_taint=reagent_b,
                tip_policy="reuse_dirty_tip",
                shared_tip_id=shared_tip_id,
            )

    corrupted = ProtocolDAG.create(
        protocol_id=clean_dag.protocol_id,
        nodes=nodes_mut,
        edges=clean_dag.edges,
        initial_volumes_nl=init_vols_mut,
        well_capacities_nl=caps_mut,
        recompute_ranks=True,
        metadata=clean_dag.metadata,
    )
    cert = {
        "fault_type": "cross_branch_tip_contamination",
        "contaminated_nodes": [u, v],
        "shared_tip_id": shared_tip_id,
        "reagent_a": reagent_a,
        "reagent_b": reagent_b,
        "rule": "contaminated_tip_reuse",
    }
    desc = (
        f"Reused unwashed tip {shared_tip_id!r} across nodes {u} and {v} "
        f"({reagent_a!r} -> {reagent_b!r})."
    )
    return corrupted, cert, desc


def _step_to_imperative_and_gerund(step_dict: Mapping[str, Any]) -> tuple[str, str]:
    """Render a step dict into ``(imperative_clause, gerund_clause)`` for prose synthesis."""
    st = step_from_dict(dict(step_dict))
    if isinstance(st, TransferStep):
        imp = f"transfer {st.volume:g} {st.unit} from {st.source} to {st.dest}"
        ger = f"transferring {st.volume:g} {st.unit} from {st.source} to {st.dest}"
        return imp, ger
    if isinstance(st, MixStep):
        imp = f"mix {st.well} ({st.volume:g} {st.unit}, {st.cycles}x)"
        ger = f"mixing {st.well} ({st.volume:g} {st.unit}, {st.cycles}x)"
        return imp, ger
    if isinstance(st, IncubateStep):
        pl = f" {st.plate}" if st.plate is not None else ""
        imp = f"incubate{pl} at {st.temperature:g} C for {st.time:g} {st.time_unit}"
        ger = f"incubating{pl} at {st.temperature:g} C for {st.time:g} {st.time_unit}"
        return imp, ger
    if isinstance(st, WashStep):
        tgt = st.well if st.well is not None else (st.plate or "plate1")
        imp = f"wash {tgt} ({st.volume:g} {st.unit}, {st.cycles}x)"
        ger = f"washing {tgt} ({st.volume:g} {st.unit}, {st.cycles}x)"
        return imp, ger
    assert isinstance(st, ReadStep)
    wl_s = f" at {st.wavelength} nm" if st.wavelength is not None else ""
    imp = f"read {st.plate} {st.mode}{wl_s}"
    ger = f"reading {st.plate} {st.mode}{wl_s}"
    return imp, ger


def _inject_retroactive_prose_misparse(
    clean_dag: ProtocolDAG,
    rng: random.Random,
    verifier: FormalTwinDAGVerifier,
) -> tuple[ProtocolDAG, dict[str, Any], str]:
    """Fault (f): Compile a retroactive ``'B after A'`` / ``'Before B, A'`` clause as ``B -> A``."""
    closure = _full_conflict_closure(clean_dag)
    n = len(clean_dag.nodes)
    edges_shuffled = list(clean_dag.edges)
    rng.shuffle(edges_shuffled)

    chosen: tuple[ProtocolDAG, int, int] | None = None
    fallback: tuple[ProtocolDAG, int, int] | None = None
    for cand in edges_shuffled:
        cu, cv = cand.src, cand.dst
        new_edges_list = [edge for key, edge in closure.items() if key != (cu, cv)]
        new_edges_list.append(
            DependencyEdge(
                src=cv,
                dst=cu,
                kind=cand.kind,
                resource=cand.resource,
                min_lag_s=cand.min_lag_s,
                max_lag_s=cand.max_lag_s,
            )
        )
        reduced = transitive_reduce_edges(n, new_edges_list)
        cand_corrupted = ProtocolDAG.create(
            protocol_id=clean_dag.protocol_id,
            nodes=clean_dag.nodes,
            edges=reduced,
            initial_volumes_nl=clean_dag.initial_volumes_nl,
            well_capacities_nl=clean_dag.well_capacities_nl,
            recompute_ranks=True,
            metadata=clean_dag.metadata,
        )
        rep = verifier.verify(cand_corrupted)
        if rep.passed or any(vl.code == "DEPENDENCY_CYCLE" for vl in rep.violations):
            continue
        if fallback is None:
            fallback = (cand_corrupted, cu, cv)
        pair_dag = build_twinstep_dag([clean_dag.nodes[cu].step, clean_dag.nodes[cv].step])
        if verifier.verify(pair_dag).passed:
            chosen = (cand_corrupted, cu, cv)
            break

    if chosen is not None:
        corrupted_base, u, v = chosen
    elif fallback is not None:
        corrupted_base, u, v = fallback
    else:
        corrupted_base, inv_cert, _ = _inject_causal_edge_inversion(clean_dag, rng, verifier)
        u, v = int(inv_cert["original_edge"][0]), int(inv_cert["original_edge"][1])
    imp_a, ger_a = _step_to_imperative_and_gerund(clean_dag.nodes[u].step)
    imp_b, ger_b = _step_to_imperative_and_gerund(clean_dag.nodes[v].step)

    template_kind = rng.choice(("do_B_after_A", "before_B_do_A"))
    if template_kind == "do_B_after_A":
        retroactive_sentence = f"{imp_b.capitalize()} after {ger_a}."
    else:
        retroactive_sentence = f"Before {ger_b}, {imp_a}."

    # Verify that naive surface splitting flips [B, A] while discourse splitting yields [A, B].
    naive_clauses = [
        c for c, _ in split_discourse_clauses(retroactive_sentence, naive_surface_order=True)
    ]
    true_clauses = [
        c for c, _ in split_discourse_clauses(retroactive_sentence, naive_surface_order=False)
    ]

    meta = {
        **corrupted_base.metadata,
        "retroactive_sentence": retroactive_sentence,
        "template_kind": template_kind,
    }
    corrupted = replace(corrupted_base, metadata=meta)
    cert = {
        "fault_type": "retroactive_prose_misparse",
        "template_kind": template_kind,
        "retroactive_sentence": retroactive_sentence,
        "true_causal_edge": [u, v],
        "misparsed_surface_edge": [v, u],
        "naive_surface_clauses": naive_clauses,
        "true_discourse_clauses": true_clauses,
    }
    desc = (
        f"Retroactive prose {retroactive_sentence!r} misparsed in naive surface order "
        f"({v} -> {u}) instead of causal discourse order ({u} -> {v})."
    )
    return corrupted, cert, desc


def inject_dag_fault(
    protocol_or_dag: ProtocolDAG | Protocol | Sequence[Step | Mapping[str, Any]],
    fault_type: str,
    rng: random.Random | None = None,
    *,
    record_id: str | None = None,
    split: str | None = None,
) -> DAGTwinRecord:
    """Inject a single specified ``fault_type`` into ``protocol_or_dag``."""
    if fault_type not in DAG_FAULT_TYPES:
        raise ValueError(f"fault_type must be one of {DAG_FAULT_TYPES}, got {fault_type!r}")
    gen_rng = rng if rng is not None else random.Random(0)
    clean_dag = (
        protocol_or_dag
        if isinstance(protocol_or_dag, ProtocolDAG)
        else build_twinstep_dag(protocol_or_dag)
    )
    verifier = FormalTwinDAGVerifier()

    if fault_type == "causal_edge_inversion":
        corrupted, cert, desc = _inject_causal_edge_inversion(clean_dag, gen_rng, verifier)
    elif fault_type == "dependency_cycle_injection":
        corrupted, cert, desc = _inject_dependency_cycle(clean_dag, gen_rng)
    elif fault_type == "missing_hazard_race":
        corrupted, cert, desc = _inject_missing_hazard_race(clean_dag, gen_rng)
    elif fault_type == "quench_deadline_violation":
        corrupted, cert, desc = _inject_quench_deadline_violation(clean_dag, gen_rng)
    elif fault_type == "cross_branch_tip_contamination":
        corrupted, cert, desc = _inject_cross_branch_tip_contamination(clean_dag, gen_rng)
    else:
        corrupted, cert, desc = _inject_retroactive_prose_misparse(
            clean_dag, gen_rng, verifier
        )

    explicit_sp = split or (
        str(clean_dag.metadata["split"]) if clean_dag.metadata.get("split") else None
    )
    resolved_split = assign_protocol_split(clean_dag.protocol_id, explicit_sp)
    rid = record_id or f"{clean_dag.protocol_id}:dag_twin:{fault_type}"
    return DAGTwinRecord(
        id=rid,
        protocol_id=clean_dag.protocol_id,
        clean_dag=clean_dag,
        corrupted_dag=corrupted,
        fault_type=fault_type,
        fault_certificate=cert,
        split=resolved_split,
        description=desc,
    )


def generate_dag_twins(
    protocols: Sequence[ProtocolDAG | Protocol | Sequence[Step | Mapping[str, Any]]],
    *,
    seed: int = 0,
    fault_types: Sequence[str] = DAG_FAULT_TYPES,
    n_per_fault: int = 1,
    split: str = "all",
) -> list[DAGTwinRecord]:
    """Deterministically synthesize seeded DAG-level error twins across ``fault_types``."""
    if split not in SPLIT_FILTERS:
        raise ValueError(f"split must be one of {SPLIT_FILTERS}, got {split!r}")
    if n_per_fault < 1:
        raise ValueError("n_per_fault must be >= 1")
    for ft in fault_types:
        if ft not in DAG_FAULT_TYPES:
            raise ValueError(f"unknown fault_type {ft!r}; expected one of {DAG_FAULT_TYPES}")

    rng = random.Random(seed)
    records: list[DAGTwinRecord] = []
    for idx_p, item in enumerate(protocols):
        clean_dag = (
            item
            if isinstance(item, ProtocolDAG)
            else build_twinstep_dag(
                item,
                protocol_id=f"protocol_{idx_p}" if not isinstance(item, Protocol) else None,
            )
        )
        explicit_sp = (
            str(clean_dag.metadata["split"]) if clean_dag.metadata.get("split") else None
        )
        proto_split = assign_protocol_split(clean_dag.protocol_id, explicit_sp)
        if split != "all" and proto_split != split:
            continue

        for ft in fault_types:
            for k in range(n_per_fault):
                rid = (
                    f"{clean_dag.protocol_id}:dag_twin:{ft}:{k}"
                    if n_per_fault > 1
                    else f"{clean_dag.protocol_id}:dag_twin:{ft}"
                )
                rec = inject_dag_fault(
                    clean_dag,
                    ft,
                    rng,
                    record_id=rid,
                    split=proto_split,
                )
                records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Benchmark & CLI Entry Point (python -m twinstep.protocol_dag)
# ---------------------------------------------------------------------------


def _default_examples_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "examples"


def load_protocols_from_target(target: str | Path | None = None) -> list[Protocol]:
    """Load one protocol file or all sorted ``*.json``/``*.yaml`` protocols in a directory."""
    resolved = Path(target) if target is not None else _default_examples_dir()
    if resolved.is_file():
        return [load_protocol(resolved)]
    if resolved.is_dir():
        files = sorted(
            p
            for p in resolved.iterdir()
            if p.is_file() and p.suffix.lower() in (".json", ".yaml", ".yml")
        )
        return [load_protocol(p) for p in files]
    raise FileNotFoundError(f"Protocol target not found: {resolved}")


def run_dag_verification_benchmark(
    protocols: Sequence[Protocol] | None = None,
    *,
    seed: int = 0,
    split: str = "all",
    n_per_fault: int = 1,
) -> dict[str, Any]:
    """Benchmark ``FormalTwinDAGVerifier`` clean pass rate and 6-fault twin recall."""
    protos = list(protocols) if protocols is not None else load_protocols_from_target()
    verifier = FormalTwinDAGVerifier()

    selected_clean_dags: list[ProtocolDAG] = []
    for pr in protos:
        sp = assign_protocol_split(pr.protocol_id, pr.split)
        if split != "all" and sp != split:
            continue
        selected_clean_dags.append(build_twinstep_dag(pr))

    clean_passed = 0
    speedups: list[float] = []
    for cdag in selected_clean_dags:
        rep = verifier.verify(cdag)
        if rep.passed:
            clean_passed += 1
        speedups.append(cdag.parallelism_speedup)

    twins = generate_dag_twins(
        selected_clean_dags,
        seed=seed,
        fault_types=DAG_FAULT_TYPES,
        n_per_fault=n_per_fault,
        split=split,
    )

    per_fault_total: dict[str, int] = {ft: 0 for ft in DAG_FAULT_TYPES}
    per_fault_caught: dict[str, int] = {ft: 0 for ft in DAG_FAULT_TYPES}
    total_caught = 0

    for rec in twins:
        # Strip metadata during blind formal verification to prevent any oracle leakage.
        blind_dag = replace(rec.corrupted_dag, metadata={})
        rep = verifier.verify(blind_dag)
        per_fault_total[rec.fault_type] = per_fault_total.get(rec.fault_type, 0) + 1
        if not rep.passed:
            per_fault_caught[rec.fault_type] = per_fault_caught.get(rec.fault_type, 0) + 1
            total_caught += 1

    clean_total = len(selected_clean_dags)
    twin_total = len(twins)
    per_fault_recall = {
        ft: (
            round(per_fault_caught[ft] / per_fault_total[ft], 6)
            if per_fault_total[ft] > 0
            else 0.0
        )
        for ft in DAG_FAULT_TYPES
    }
    mean_speedup = round(sum(speedups) / len(speedups), 6) if speedups else 1.0

    return {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "seed": seed,
        "clean_count": clean_total,
        "clean_passed": clean_passed,
        "clean_pass_rate": round(clean_passed / clean_total, 6) if clean_total > 0 else 0.0,
        "twin_count": twin_total,
        "twin_caught": total_caught,
        "twin_recall": round(total_caught / twin_total, 6) if twin_total > 0 else 0.0,
        "per_fault_recall": per_fault_recall,
        "mean_parallelism_speedup": mean_speedup,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m twinstep.protocol_dag",
        description=(
            "Compile twinstep JSON/prose protocols into autolab-protocol-dag/v1 DAGs, "
            "generate 6-fault DAG error twins, and run formal DAG verification."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Compile a JSON/YAML or prose protocol to DAG JSON")
    src_grp = p_comp.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--input", type=str, help="Path to JSON/YAML/prose protocol file")
    src_grp.add_argument("--prose", type=str, help="Inline non-standard protocol prose string")
    p_comp.add_argument("--protocol-id", type=str, default=None, help="Override protocol_id")
    p_comp.add_argument("--max-repairs", type=int, default=3, help="Max CEGAR repair iterations")
    p_comp.add_argument("--mermaid", action="store_true", help="Output Mermaid flowchart TD")
    p_comp.add_argument("--output", type=str, default=None, help="Optional output file path")

    p_twins = sub.add_parser("twins", help="Generate deterministic 6-fault DAG error twins")
    p_twins.add_argument("--protocols", type=str, default=None, help="Protocol file or directory")
    p_twins.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    p_twins.add_argument("--split", choices=SPLIT_FILTERS, default="all", help="Split filter")
    p_twins.add_argument("--n-per-fault", type=int, default=1, help="Twins per fault per protocol")
    p_twins.add_argument(
        "--fault-types",
        nargs="+",
        choices=DAG_FAULT_TYPES,
        default=list(DAG_FAULT_TYPES),
        help="Subset of DAG fault types",
    )
    p_twins.add_argument("--output", type=str, default=None, help="Optional JSONL output file")

    p_ver = sub.add_parser("verify", help="Verify a serialized autolab-protocol-dag/v1 JSON file")
    p_ver.add_argument("--dag", type=str, required=True, help="Path to ProtocolDAG JSON file")
    p_ver.add_argument("--strict", action="store_true", help="Exit with code 1 on violations")

    p_bench = sub.add_parser(
        "benchmark", help="Run formal verifier benchmark across clean DAGs and 6-fault twins"
    )
    p_bench.add_argument("--protocols", type=str, default=None, help="Protocol file or directory")
    p_bench.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    p_bench.add_argument("--split", choices=SPLIT_FILTERS, default="all", help="Split filter")
    p_bench.add_argument("--n-per-fault", type=int, default=1, help="Twins per fault per protocol")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m twinstep.protocol_dag``."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "compile":
        if args.prose is not None:
            norm = LLMNonStandardProtocolNormalizer()
            dag = norm.normalize_to_dag(
                args.prose,
                protocol_id=args.protocol_id or "prose_protocol",
                max_repairs=args.max_repairs,
            )
        else:
            in_path = Path(args.input)
            if in_path.suffix.lower() in (".json", ".yaml", ".yml"):
                proto = load_protocol(in_path)
                dag = build_twinstep_dag(proto, protocol_id=args.protocol_id)
            else:
                text = in_path.read_text(encoding="utf-8")
                norm = LLMNonStandardProtocolNormalizer()
                dag = norm.normalize_to_dag(
                    text,
                    protocol_id=args.protocol_id or in_path.stem,
                    max_repairs=args.max_repairs,
                )
        rendered = dag.to_mermaid() if args.mermaid else json.dumps(dag.to_dict(), indent=2)
        if args.output is not None:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    if args.command == "twins":
        protos = load_protocols_from_target(args.protocols)
        recs = generate_dag_twins(
            protos,
            seed=args.seed,
            fault_types=tuple(args.fault_types),
            n_per_fault=args.n_per_fault,
            split=args.split,
        )
        lines = [json.dumps(r.to_dict(), sort_keys=True) for r in recs]
        payload = "\n".join(lines)
        if args.output is not None:
            Path(args.output).write_text(payload + ("\n" if payload else ""), encoding="utf-8")
        else:
            print(payload)
        return 0

    if args.command == "verify":
        raw_dag = json.loads(Path(args.dag).read_text(encoding="utf-8"))
        dag = ProtocolDAG.from_dict(raw_dag)
        report = FormalTwinDAGVerifier().verify(dag)
        print(json.dumps(report.to_dict(), indent=2))
        if args.strict and not report.passed:
            return 1
        return 0

    if args.command == "benchmark":
        protos = load_protocols_from_target(args.protocols)
        summary = run_dag_verification_benchmark(
            protos,
            seed=args.seed,
            split=args.split,
            n_per_fault=args.n_per_fault,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 1


__all__ = [
    "DAG_FAULT_TYPES",
    "DAGSimulationResult",
    "DAGTwinRecord",
    "DAGViolation",
    "DEFAULT_384_WELL_CAPACITY_NL",
    "DEFAULT_96_WELL_CAPACITY_NL",
    "DependencyEdge",
    "FormalTwinDAGVerifier",
    "LLMBackend",
    "LLMNonStandardProtocolNormalizer",
    "NL_PER_ML",
    "NL_PER_UL",
    "NormalizationTrace",
    "OfflineDiscourseParserBackend",
    "PROTOCOL_NORMALIZATION_JSON_SCHEMA",
    "ProtocolDAG",
    "ProtocolNormalizationError",
    "ProtocolStepNode",
    "SCHEMA_VERSION",
    "SOURCE_REPO",
    "UrllibJSONSchemaLLMBackend",
    "VagueProtocolInputError",
    "VerificationReport",
    "WellPhysicalState",
    "build_twinstep_dag",
    "check_vague_protocol_text",
    "estimate_step_duration_s",
    "generate_dag_twins",
    "inject_dag_fault",
    "is_diluent_reagent",
    "kahn_topological_sort",
    "load_protocols_from_target",
    "main",
    "nl_to_ul",
    "parse_atomic_clause_to_step_dict",
    "run_dag_verification_benchmark",
    "simulate_dag_linearization",
    "split_discourse_clauses",
    "transitive_reduce_edges",
    "volume_to_nl",
]


if __name__ == "__main__":
    sys.exit(main())
