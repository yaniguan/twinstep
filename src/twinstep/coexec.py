"""Robot duty cycle, time padding and multi-protocol co-execution trajectories.

A single liquid-handling protocol keeps the arm busy only while it pipettes; incubations and
reads leave it idle. This module turns validated ``Step`` sequences into timed operations,
classifies which holds need time padding, interleaves several protocols on one arm, one
incubator, one reader and a shared deck, and exports the result as a ``protocol-trajectory/v1``
record that sequence models can be trained on.

Time padding classes:

* ``tight_window``: an incubation whose end must be followed immediately by the next action on
  the same plate (stop/quench/substrate/developer addition, or a short incubation read right
  away). The hold, the unload and that follow-up step are scheduled as one coupled block, so the
  arm is reserved at the deadline and no other protocol can delay it.
* ``ramp``: instrument transitions (incubator door recovery, reader warm-up) are added to holds.
* ``flexible_hold``: long (>= ``flexible_min_s``) or cold (<= 8 C) holds; any slack there is
  harmless and is where other protocols get interleaved.

All times are seconds. Durations are a documented model (``TimingModel``), not measured data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import re
from typing import Any

from twinstep.dependencies import find_dependencies, infer_default_plate, step_plates
from twinstep.schema import IncubateStep, MixStep, ReadStep, Step, TransferStep, WashStep

TRAJECTORY_SCHEMA = "protocol-trajectory/v1"
ARM_RESOURCES = frozenset({"arm"})
_TIGHT_REAGENT_RE = re.compile(
    r"stop|quench|tmb|substrate|develop|neutrali[sz]|luciferin|detection", re.IGNORECASE
)


@dataclass(frozen=True)
class TimingModel:
    """Seconds per primitive. Defaults approximate a single-channel liquid handler."""

    transfer_base_s: float = 10.0
    transfer_per_ul_s: float = 0.02
    mix_base_s: float = 4.0
    mix_per_cycle_s: float = 1.5
    wash_per_cycle_s: float = 12.0
    transport_s: float = 15.0
    read_s: float = 60.0
    incubator_ramp_s: float = 60.0
    reader_ramp_s: float = 10.0
    room_temp_max_c: float = 25.0
    flexible_min_s: float = 3600.0
    short_incubation_s: float = 1800.0


@dataclass
class Op:
    protocol_id: str
    step_index: int
    kind: str  # active | load | hold | unload
    resource: str
    duration_s: float
    text: str
    pad_class: str | None = None
    start_s: float = math.nan

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


@dataclass
class _Unit:
    """Ops with fixed relative offsets (one step, or a tight hold plus its follow-up step)."""

    protocol_id: str
    steps: tuple[int, ...]
    ops: list[Op]
    offsets: list[float]

    @property
    def length_s(self) -> float:
        return max(o + op.duration_s for o, op in zip(self.offsets, self.ops))


def _volume_ul(volume: float, unit: str) -> float:
    return volume * 1000.0 if unit == "mL" else volume


def step_text(step: Step) -> str:
    if isinstance(step, TransferStep):
        return f"transfer {step.volume:g} {step.unit} {step.source} -> {step.dest}"
    if isinstance(step, MixStep):
        return f"mix {step.well} {step.volume:g} {step.unit} x{step.cycles}"
    if isinstance(step, WashStep):
        target = step.well or step.plate or "plate"
        return f"wash {target} {step.volume:g} {step.unit} x{step.cycles}"
    if isinstance(step, IncubateStep):
        plate = step.plate or "plate"
        return f"incubate {plate} {step.temperature:g} C {step.time:g} {step.time_unit}"
    return f"read {step.plate} {step.mode}" + (f" {step.wavelength} nm" if step.wavelength else "")


def _incubate_seconds(step: IncubateStep) -> float:
    return float(step.time) * (60.0 if step.time_unit == "min" else 1.0)


def tight_followers(
    steps: Sequence[Step], index: int, timing: TimingModel = TimingModel(), lookahead: int = 4
) -> list[int]:
    """Steps that must run right after incubation ``index`` ends (empty when it is not tight).

    A stop/quench/substrate/developer addition within ``lookahead`` steps (before the next
    incubation) makes every step up to and including it time-critical; a short incubation read
    immediately afterwards makes that read time-critical.
    """
    step = steps[index]
    if not isinstance(step, IncubateStep):
        return []
    follow: list[int] = []
    for j in range(index + 1, min(len(steps), index + 1 + lookahead)):
        nxt = steps[j]
        if isinstance(nxt, IncubateStep):
            break
        follow.append(j)
        if isinstance(nxt, TransferStep) and _TIGHT_REAGENT_RE.search(nxt.source):
            k = j + 1
            while k < len(steps):
                same = steps[k]
                if not (isinstance(same, TransferStep) and same.source == nxt.source):
                    break
                follow.append(k)
                k += 1
            return follow
        if isinstance(nxt, ReadStep):
            return (
                follow
                if j == index + 1 and _incubate_seconds(step) <= timing.short_incubation_s
                else []
            )
    return []


def padding_class(
    steps: Sequence[Step], index: int, timing: TimingModel = TimingModel()
) -> str | None:
    """Time-padding class of step ``index`` (only incubations and reads carry one)."""
    step = steps[index]
    if isinstance(step, ReadStep):
        return "ramp"
    if not isinstance(step, IncubateStep):
        return None
    secs = _incubate_seconds(step)
    if tight_followers(steps, index, timing):
        return "tight_window"
    if secs >= timing.flexible_min_s or step.temperature <= 8.0:
        return "flexible_hold"
    return "ramp" if step.temperature > timing.room_temp_max_c else None


def step_ops(
    protocol_id: str, steps: Sequence[Step], index: int, timing: TimingModel = TimingModel()
) -> list[Op]:
    """Timed operations of one step, in execution order."""
    step = steps[index]
    text = step_text(step)
    pad = padding_class(steps, index, timing)

    def active(seconds: float) -> list[Op]:
        return [Op(protocol_id, index, "active", "arm", round(seconds, 3), text)]

    if isinstance(step, TransferStep):
        return active(
            timing.transfer_base_s + timing.transfer_per_ul_s * _volume_ul(step.volume, step.unit)
        )
    if isinstance(step, MixStep):
        return active(timing.mix_base_s + timing.mix_per_cycle_s * step.cycles)
    if isinstance(step, WashStep):
        return active(timing.wash_per_cycle_s * step.cycles)
    if isinstance(step, ReadStep):
        instrument, hold = "plate_reader", timing.read_s + timing.reader_ramp_s
    else:
        secs = _incubate_seconds(step)
        if step.temperature <= timing.room_temp_max_c and step.temperature > 8.0:
            return [Op(protocol_id, index, "hold", "bench", secs, text, pad)]
        instrument = "cold_block" if step.temperature <= 8.0 else "incubator"
        hold = secs + (timing.incubator_ramp_s if instrument == "incubator" else 0.0)
    return [
        Op(protocol_id, index, "load", "arm", timing.transport_s, f"load -> {instrument}", pad),
        Op(protocol_id, index, "hold", instrument, hold, text, pad),
        Op(protocol_id, index, "unload", "arm", timing.transport_s, f"unload <- {instrument}", pad),
    ]


@dataclass
class ProtocolPlan:
    protocol_id: str
    steps: tuple[Step, ...]
    units: list[_Unit]
    preds: dict[int, set[int]]  # unit index -> predecessor unit indices
    n_plates: int


def plan_protocol(
    protocol_id: str, steps: Sequence[Step], timing: TimingModel = TimingModel()
) -> ProtocolPlan:
    """Lower one protocol to schedulable units, coupling tight windows with their follow-up step."""
    steps = tuple(steps)
    if not steps:
        raise ValueError(f"protocol {protocol_id!r} has no steps")
    default_plate = infer_default_plate(steps)
    plates = set().union(*(step_plates(s, default_plate) for s in steps))
    deps = find_dependencies(steps)
    step_unit: dict[int, int] = {}
    units: list[_Unit] = []
    i = 0
    while i < len(steps):
        ops = step_ops(protocol_id, steps, i, timing)
        idxs = [i]
        for j in tight_followers(steps, i, timing):
            follow = step_ops(protocol_id, steps, j, timing)
            for op in follow:
                op.pad_class = op.pad_class or "tight_window"
            ops = ops + follow
            idxs.append(j)
        offsets: list[float] = []
        t = 0.0
        for k, op in enumerate(ops):
            # an instrument hold runs while the arm is free; the following arm op waits for it
            if k and ops[k - 1].kind == "hold":
                t = offsets[k - 1] + ops[k - 1].duration_s
            offsets.append(t)
            if op.kind != "hold":
                t += op.duration_s
        for s in idxs:
            step_unit[s] = len(units)
        units.append(_Unit(protocol_id, tuple(idxs), ops, offsets))
        i += len(idxs)
    preds: dict[int, set[int]] = {u: set() for u in range(len(units))}
    for a, b in deps:
        ua, ub = step_unit[a], step_unit[b]
        if ua != ub:
            preds[ub].add(ua)
    return ProtocolPlan(protocol_id, steps, units, preds, max(1, len(plates)))


class _Timeline:
    def __init__(self, capacity: float) -> None:
        self.capacity = capacity
        self.busy: list[tuple[float, float]] = []

    def free(self, s: float, e: float) -> bool:
        if math.isinf(self.capacity) or e <= s:
            return True
        pts = sorted({s, *(a for a, _ in self.busy if s < a < e)})
        return all(sum(1 for a, b in self.busy if a <= p < b) < self.capacity for p in pts)

    def next_change(self, after: float) -> float:
        cands = [b for _, b in self.busy if b > after] + [a for a, _ in self.busy if a > after]
        return min(cands) if cands else math.inf


DEFAULT_CAPACITIES: dict[str, float] = {
    "arm": 1,
    "incubator": 2,
    "plate_reader": 1,
    "cold_block": 2,
    "bench": math.inf,
}


@dataclass
class CoexecResult:
    trajectory_id: str
    ops: list[Op]
    protocol_ids: list[str]
    capacities: dict[str, float]
    deck_slots: int
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        events = sorted(self.ops, key=lambda o: (o.start_s, o.protocol_id, o.step_index))
        return {
            "schema": TRAJECTORY_SCHEMA,
            "trajectory_id": self.trajectory_id,
            "protocol_ids": self.protocol_ids,
            "time_unit": "s",
            "deck_slots": self.deck_slots,
            "capacities": {k: (None if math.isinf(v) else v) for k, v in self.capacities.items()},
            "events": [
                {
                    "t_start": round(o.start_s, 3),
                    "t_end": round(o.end_s, 3),
                    "protocol_id": o.protocol_id,
                    "op_index": n,
                    "step_index": o.step_index,
                    "kind": o.kind,
                    "resource": o.resource,
                    "text": o.text,
                    "pad_class": o.pad_class,
                }
                for n, o in enumerate(events)
            ],
            "metrics": self.metrics,
            "text": render_text(self),
        }


def render_text(result: CoexecResult) -> str:
    alias = {pid: f"P{i + 1}" for i, pid in enumerate(result.protocol_ids)}
    head = (
        f"<trajectory id={result.trajectory_id} protocols={len(result.protocol_ids)} "
        f"deck_slots={result.deck_slots} makespan_s={result.metrics.get('makespan_s', 0):g}>"
    )
    lines = [head] + [f"{alias[p]} = {p}" for p in result.protocol_ids]
    for o in sorted(result.ops, key=lambda o: (o.start_s, o.protocol_id, o.step_index)):
        pad = f" pad={o.pad_class}" if o.pad_class else ""
        lines.append(
            f"[{o.start_s:.0f}-{o.end_s:.0f}] {alias[o.protocol_id]}.s{o.step_index + 1} "
            f"{o.kind.upper()} {o.resource}{pad} | {o.text}"
        )
    return "\n".join(lines)


def _schedule(
    plans: Sequence[ProtocolPlan], capacities: Mapping[str, float], deck_slots: int
) -> list[Op]:
    caps = {**DEFAULT_CAPACITIES, **capacities}
    lines: dict[str, _Timeline] = {}
    done: dict[tuple[int, int], float] = {}
    started: dict[int, float] = {}
    ended: dict[int, float] = {}
    placed: list[Op] = []
    order = sorted(range(len(plans)), key=lambda p: -sum(u.length_s for u in plans[p].units))

    def line(res: str) -> _Timeline:
        if res not in lines:
            lines[res] = _Timeline(caps.get(res, 1))
        return lines[res]

    def deck_release(p: int) -> float:
        need = plans[p].n_plates
        if need > deck_slots:
            raise ValueError(
                f"protocol {plans[p].protocol_id!r} needs {need} plates > deck_slots={deck_slots}"
            )
        active = [q for q in started if q not in ended]
        if sum(plans[q].n_plates for q in active) + need > deck_slots:
            return math.inf
        busy = sorted((ended[q], plans[q].n_plates) for q in ended)
        used = sum(n for _, n in busy) + sum(plans[q].n_plates for q in active)
        t = 0.0
        for end, n in busy:
            if used + need <= deck_slots:
                break
            used -= n
            t = end
        return t

    total = sum(len(pl.units) for pl in plans)
    while len(done) < total:
        best: tuple[float, float, int, int] | None = None
        for p in order:
            if p in ended:
                continue
            release = started.get(p)
            if release is None:
                release = deck_release(p)
                if math.isinf(release):
                    continue
            plan = plans[p]
            for u, unit in enumerate(plan.units):
                if (p, u) in done or not all((p, q) in done for q in plan.preds[u]):
                    continue
                ready = max([release] + [done[(p, q)] for q in plan.preds[u]])
                t = ready
                while True:
                    clash = [
                        line(op.resource)
                        for o, op in zip(unit.offsets, unit.ops)
                        if not line(op.resource).free(t + o, t + o + op.duration_s)
                    ]
                    if not clash:
                        break
                    nxt = min(
                        [
                            ln.next_change(t + o) - o
                            for ln, o in (
                                (line(op.resource), o) for o, op in zip(unit.offsets, unit.ops)
                            )
                        ]
                    )
                    t = max(t + 1e-6, nxt) if math.isfinite(nxt) else t + 1.0
                remaining = sum(x.length_s for k, x in enumerate(plan.units) if (p, k) not in done)
                key = (t, -remaining, p, u)
                if best is None or key < best:
                    best = key
        if best is None:
            raise RuntimeError(
                "no schedulable unit; deck_slots too small for any remaining protocol"
            )
        t, _, p, u = best
        unit = plans[p].units[u]
        started.setdefault(p, t)
        for o, op in zip(unit.offsets, unit.ops):
            op.start_s = t + o
            line(op.resource).busy.append((op.start_s, op.end_s))
            placed.append(op)
        done[(p, u)] = t + unit.length_s
        if all((p, k) in done for k in range(len(plans[p].units))):
            ended[p] = max(done[(p, k)] for k in range(len(plans[p].units)))
    return placed


def check_trajectory(
    plans: Sequence[ProtocolPlan],
    ops: Sequence[Op],
    capacities: Mapping[str, float],
    deck_slots: int,
    tight_slack_s: float = 0.0,
) -> list[str]:
    """Independently verify precedence, capacity, tight-window coupling and deck occupancy."""
    errs: list[str] = []
    caps = {**DEFAULT_CAPACITIES, **capacities}
    by_res: dict[str, list[Op]] = {}
    for op in ops:
        by_res.setdefault(op.resource, []).append(op)
    for res, items in by_res.items():
        cap = caps.get(res, 1)
        if math.isinf(cap):
            continue
        for op in items:
            load = sum(1 for x in items if x.start_s <= op.start_s < x.end_s)
            if load > cap:
                errs.append(f"{res} over capacity at t={op.start_s:g}")
    by_step: dict[tuple[str, int], list[Op]] = {}
    for op in ops:
        by_step.setdefault((op.protocol_id, op.step_index), []).append(op)
    for plan in plans:
        for a, b in find_dependencies(plan.steps):
            end_a = max(o.end_s for o in by_step[(plan.protocol_id, a)])
            start_b = min(o.start_s for o in by_step[(plan.protocol_id, b)])
            if start_b < end_a - 1e-6:
                errs.append(f"{plan.protocol_id}: step {b} starts before dependency {a} ends")
        for unit in plan.units:
            if len(unit.steps) > 1:
                prev_end = None
                for op in sorted(unit.ops, key=lambda o: o.start_s):
                    if op.kind == "hold":
                        prev_end = op.end_s
                        continue
                    if prev_end is not None and op.start_s - prev_end > tight_slack_s + 1e-6:
                        errs.append(
                            f"{plan.protocol_id}: tight window after step {unit.steps[0]} slipped"
                        )
                        break
                    prev_end = op.end_s
    spans = {
        pl.protocol_id: (
            min(o.start_s for o in ops if o.protocol_id == pl.protocol_id),
            max(o.end_s for o in ops if o.protocol_id == pl.protocol_id),
            pl.n_plates,
        )
        for pl in plans
    }
    for t, _, _ in spans.values():
        if sum(n for s, e, n in spans.values() if s <= t < e) > deck_slots:
            errs.append(f"deck over {deck_slots} slots at t={t:g}")
    return errs


def _busy_seconds(ops: Sequence[Op], resources: frozenset[str]) -> float:
    return sum(o.duration_s for o in ops if o.resource in resources)


def coexecute(
    protocols: Mapping[str, Sequence[Step]],
    *,
    capacities: Mapping[str, float] | None = None,
    deck_slots: int = 6,
    timing: TimingModel = TimingModel(),
    trajectory_id: str = "traj_0",
) -> CoexecResult:
    """Interleave protocols on shared hardware and report duty cycle and speed-up vs serial."""
    caps = {**DEFAULT_CAPACITIES, **(capacities or {})}
    plans = [plan_protocol(pid, steps, timing) for pid, steps in protocols.items()]
    ops = _schedule(plans, caps, deck_slots)
    errors = check_trajectory(plans, ops, caps, deck_slots)
    if errors:
        raise AssertionError("; ".join(errors[:5]))
    makespan = max(o.end_s for o in ops)
    serial = 0.0
    per_protocol: dict[str, dict[str, float]] = {}
    for pid, steps in protocols.items():
        alone_plan = plan_protocol(pid, steps, timing)
        alone = _schedule([alone_plan], caps, deck_slots)
        span = max(o.end_s for o in alone)
        serial += span
        arm = _busy_seconds(alone, ARM_RESOURCES)
        per_protocol[pid] = {
            "span_s": round(span, 3),
            "arm_s": round(arm, 3),
            "duty_cycle": round(arm / span, 4),
            "passive_s": round(sum(o.duration_s for o in alone if o.kind == "hold"), 3),
        }
    arm_total = _busy_seconds(ops, ARM_RESOURCES)
    metrics: dict[str, Any] = {
        "n_protocols": len(plans),
        "makespan_s": round(makespan, 3),
        "serial_makespan_s": round(serial, 3),
        "speedup_vs_serial": round(serial / makespan, 4),
        "arm_utilization": round(arm_total / makespan, 4),
        "arm_utilization_serial": round(arm_total / serial, 4),
        "n_tight_windows": sum(1 for pl in plans for u in pl.units if len(u.steps) > 1),
        "padding_classes": {
            c: sum(1 for o in ops if o.kind == "hold" and o.pad_class == c)
            for c in ("tight_window", "ramp", "flexible_hold")
        },
        "per_protocol": per_protocol,
    }
    return CoexecResult(
        trajectory_id, ops, [pl.protocol_id for pl in plans], caps, deck_slots, metrics
    )


def duty_cycle(steps: Sequence[Step], timing: TimingModel = TimingModel()) -> dict[str, float]:
    """Arm-busy fraction of a single protocol run on its own."""
    res = coexecute({"p": steps}, timing=timing)
    return res.metrics["per_protocol"]["p"]  # type: ignore[no-any-return]


def group_protocols(
    protocols: Mapping[str, Sequence[Step]],
    group_size: int = 3,
    *,
    grouping: str = "duration_balanced",
    timing: TimingModel = TimingModel(),
) -> list[list[str]]:
    """Split protocols into co-execution groups.

    ``duration_balanced`` sorts by stand-alone span so each group mixes protocols of similar
    length (a 24 h culture next to a 5 min dilution adds little); ``ordered`` keeps input order.
    """
    names = list(protocols)
    if grouping == "duration_balanced":
        spans = {n: duty_cycle(protocols[n], timing)["span_s"] for n in names}
        names.sort(key=lambda n: (spans[n], n))
    elif grouping != "ordered":
        raise ValueError(f"unknown grouping {grouping!r}")
    return [names[k : k + group_size] for k in range(0, len(names), group_size)]


def write_jsonl(results: Sequence[CoexecResult], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r.to_dict()) + "\n")


__all__ = [
    "CoexecResult",
    "DEFAULT_CAPACITIES",
    "TRAJECTORY_SCHEMA",
    "TimingModel",
    "check_trajectory",
    "coexecute",
    "duty_cycle",
    "group_protocols",
    "padding_class",
    "plan_protocol",
    "step_ops",
    "tight_followers",
    "write_jsonl",
]
