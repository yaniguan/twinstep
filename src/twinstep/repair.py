"""Reference-blind rule repair head and deterministic ``repair_score`` against gold protocols.

The repair head takes a predicted ``label`` and ``step_index`` (from any localizer) plus the
candidate ``corrupted_steps`` and applies a per-type inverse without seeing the reference:

- ``swap_order``: DAG topological reordering (``baseline.predict_order``).
- ``wrong_unit``: revert the unit to the protocol-modal volume unit.
- ``wrong_volume``: snap to a volume used elsewhere for the same well pair / reagent / well.
- ``wrong_temperature``: context prior (``twinstep.temperature_prior``): a reagent cue from the
  transfers since the previous incubation, else the protocol's modal incubation temperature,
  else 37 C. The earlier nearest-canonical snap could not invert the injector and restored
  only 3/53 gold-localized test twins (seeds 0..4).
- ``wrong_time``: undo a unit flip or 10x scaling so the duration lands on a canonical value.
- ``missing_step``: no repair is emitted (the dropped step is not identifiable blind).

``repair_score`` grades a candidate against ``correct_steps``: ``2`` when the repaired step
sequence is dependency-equivalent to gold, ``1`` when the injected fault is removed but a
secondary field or step drifts, and ``0`` otherwise.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
from typing import Any

from twinstep.baseline import predict_order
from twinstep.dependencies import canonical_well, infer_default_plate, is_well_ref
from twinstep.evaluate import _score_repair
from twinstep.schema import (
    CANONICAL_TEMPERATURES_C,
    IncubateStep,
    MixStep,
    Step,
    TransferStep,
    WashStep,
    canonical_location,
    step_from_dict,
    steps_from_list,
)
from twinstep.temperature_prior import context_prior_temperature

CANONICAL_DURATIONS_MIN: tuple[float, ...] = (
    2.0,
    3.0,
    5.0,
    6.0,
    10.0,
    15.0,
    16.0,
    20.0,
    30.0,
    45.0,
    60.0,
    90.0,
    120.0,
    720.0,
    960.0,
    1440.0,
)

_VALUE_FIELDS: dict[str, tuple[str, ...]] = {
    "wrong_volume": ("volume",),
    "wrong_unit": ("unit",),
    "wrong_temperature": ("temperature",),
    "wrong_time": ("time", "time_unit"),
}


def _log_dist(a: float, b: float) -> float:
    return abs(math.log(a) - math.log(b))


def _clean_number(value: float) -> float:
    rounded = round(value, 6)
    return float(int(rounded)) if rounded == int(rounded) else rounded


def _volume_peers(steps: Sequence[Step], idx: int) -> list[list[float]]:
    """Return candidate peer volumes for step ``idx`` ordered from most to least specific."""
    target = steps[idx]
    default_plate = infer_default_plate(steps)

    def loc(x: str) -> str:
        return canonical_well(x, default_plate) if is_well_ref(x) else canonical_location(x)

    same_pair: list[float] = []
    same_source: list[float] = []
    same_dest: list[float] = []
    same_type: list[float] = []
    for j, other in enumerate(steps):
        if j == idx or not isinstance(other, type(target)):
            continue
        assert isinstance(other, (TransferStep, MixStep, WashStep))
        if getattr(other, "unit", None) != getattr(target, "unit", None):
            continue
        same_type.append(other.volume)
        if isinstance(target, TransferStep) and isinstance(other, TransferStep):
            src_eq = loc(other.source) == loc(target.source)
            dst_eq = loc(other.dest) == loc(target.dest)
            if src_eq and dst_eq:
                same_pair.append(other.volume)
            elif src_eq:
                same_source.append(other.volume)
            elif dst_eq:
                same_dest.append(other.volume)
        elif isinstance(target, MixStep) and isinstance(other, MixStep):
            if loc(other.well) == loc(target.well):
                same_pair.append(other.volume)
    return [same_pair, same_source, same_dest, same_type]


def _repair_volume(steps: Sequence[Step], idx: int) -> float | None:
    target = steps[idx]
    if not isinstance(target, (TransferStep, MixStep, WashStep)):
        return None
    inverses = [_clean_number(target.volume * 0.1), _clean_number(target.volume * 10.0)]
    for peers in _volume_peers(steps, idx):
        cands = [v for v in peers if v != target.volume]
        if not cands:
            continue
        for inv in inverses:
            if inv in cands:
                return inv
        return min(sorted(set(cands)), key=lambda v: _log_dist(v, target.volume))
    return None


def _repair_unit(steps: Sequence[Step], idx: int) -> str | None:
    target = steps[idx]
    if not isinstance(target, (TransferStep, MixStep, WashStep)):
        return None
    units = Counter(
        s.unit
        for j, s in enumerate(steps)
        if j != idx and isinstance(s, (TransferStep, MixStep, WashStep))
    )
    if units:
        modal = sorted(units.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if modal != target.unit:
            return modal
    return "mL" if target.unit == "uL" else "uL"


def _repair_temperature(steps: Sequence[Step], idx: int) -> float | None:
    target = steps[idx]
    if not isinstance(target, IncubateStep):
        return None
    return context_prior_temperature(steps, idx, exclude=target.temperature)[0]


def snap_temperature(steps: Sequence[Step], idx: int) -> float | None:
    """Legacy repair: snap to the nearest other canonical temperature (kept for comparison)."""
    target = steps[idx]
    if not isinstance(target, IncubateStep):
        return None
    cands = [t for t in CANONICAL_TEMPERATURES_C if t != target.temperature]
    return min(cands, key=lambda t: (abs(t - target.temperature), t))


def _repair_time(steps: Sequence[Step], idx: int) -> tuple[float, str] | None:
    target = steps[idx]
    if not isinstance(target, IncubateStep):
        return None
    flipped = "s" if target.time_unit == "min" else "min"
    inverses: list[tuple[float, str]] = [
        (target.time, flipped),
        (_clean_number(target.time * 0.1), target.time_unit),
        (_clean_number(target.time * 10.0), target.time_unit),
    ]

    def minutes(val: float, unit: str) -> float:
        return val if unit == "min" else val / 60.0

    canonical = set(CANONICAL_DURATIONS_MIN)
    for val, unit in inverses:
        if val > 0 and unit == "min" and minutes(val, unit) in canonical:
            return val, unit
    cur = minutes(target.time, target.time_unit)
    best = min(
        (c for c in CANONICAL_DURATIONS_MIN if c != cur),
        key=lambda c: (_log_dist(c, max(cur, 1e-9)), c),
    )
    return best, "min"


def rule_repair_steps(
    corrupted_steps: Sequence[dict[str, Any]],
    label: str | None,
    step_index: int | None,
) -> list[dict[str, Any]] | None:
    """Apply a reference-blind per-type inverse; ``None`` means no repair is emitted."""
    raw = [dict(s) for s in corrupted_steps]
    if label is None or label == "clean":
        return raw
    if label == "swap_order":
        order = predict_order(raw)
        return [raw[i] for i in order]
    if label not in _VALUE_FIELDS:
        return None
    try:
        steps = steps_from_list(raw)
    except ValueError:
        return None
    if step_index is None or not 0 <= step_index < len(steps):
        return None
    out = [dict(s) for s in raw]
    patched = dict(out[step_index])
    if label == "wrong_volume":
        vol = _repair_volume(steps, step_index)
        if vol is None:
            return None
        patched["volume"] = vol
    elif label == "wrong_unit":
        unit = _repair_unit(steps, step_index)
        if unit is None:
            return None
        patched["unit"] = unit
    elif label == "wrong_temperature":
        temp = _repair_temperature(steps, step_index)
        if temp is None:
            return None
        patched["temperature"] = temp
    else:
        tm = _repair_time(steps, step_index)
        if tm is None:
            return None
        patched["time"], patched["time_unit"] = tm
    try:
        step_from_dict(patched)
    except ValueError:
        return None
    out[step_index] = patched
    return out


def _parse_time_value(value: Any) -> tuple[float, str] | None:
    if not isinstance(value, str):
        return None
    parts = value.split()
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), parts[1]
    except ValueError:
        return None


def oracle_repair_steps(record: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Invert the recorded fault using ``original_value`` (upper bound on any repair head)."""
    corrupted = [dict(s) for s in record["corrupted_steps"]]
    label = str(record.get("label"))
    idx = record.get("step_index")
    orig = record.get("original_value")
    if label == "clean":
        return corrupted
    if isinstance(orig, dict) and isinstance(orig.get("indices"), list) and "steps" in orig:
        for pos, step in zip(orig["indices"], orig["steps"]):
            corrupted[int(pos)] = dict(step)
        return corrupted
    if not isinstance(idx, int):
        return None
    if label == "missing_step" and isinstance(orig, dict):
        return corrupted[:idx] + [dict(orig)] + corrupted[idx:]
    if label == "wrong_volume":
        corrupted[idx]["volume"] = orig
    elif label == "wrong_unit":
        corrupted[idx]["unit"] = orig
    elif label == "wrong_temperature":
        corrupted[idx]["temperature"] = orig
    elif label == "wrong_time":
        parsed = _parse_time_value(orig)
        if parsed is None:
            return None
        corrupted[idx]["time"] = _clean_number(parsed[0])
        corrupted[idx]["time_unit"] = parsed[1]
    else:
        return None
    return corrupted


def _canonical_dicts(raw: Sequence[dict[str, Any]]) -> list[dict[str, Any]] | None:
    try:
        return [s.to_dict() for s in steps_from_list(raw)]
    except ValueError:
        return None


def _fault_removed(gold: dict[str, Any], cand: list[dict[str, Any]]) -> bool:
    """Return True when the injected fault itself is undone in ``cand`` (secondary drift ok)."""
    label = str(gold.get("label"))
    idx = gold.get("step_index")
    correct = _canonical_dicts(gold["correct_steps"])
    if correct is None:
        return False
    if label in _VALUE_FIELDS:
        if not isinstance(idx, int) or len(cand) != len(correct) or idx >= len(cand):
            return False
        return all(cand[idx].get(f) == correct[idx].get(f) for f in _VALUE_FIELDS[label])
    orig = gold.get("original_value")
    if label == "missing_step":
        if not isinstance(idx, int) or len(cand) != len(correct):
            return False
        return any(step == correct[idx] for step in cand)
    if isinstance(orig, dict) and isinstance(orig.get("indices"), list):
        # swap_order and multi-step reorder/redirect faults: restored steps keep gold order.
        positions: list[int] = []
        remaining = list(range(len(cand)))
        for pos in sorted(int(p) for p in orig["indices"]):
            match = next((k for k in remaining if cand[k] == correct[pos]), None)
            if match is None:
                return False
            remaining.remove(match)
            positions.append(match)
        return positions == sorted(positions)
    return False


def repair_score(gold: dict[str, Any], repaired_steps: Any) -> int:
    """Score a candidate repair ``0``/``1``/``2`` against the gold ``correct_steps``."""
    if not isinstance(repaired_steps, (list, tuple)):
        return 0
    _, equiv = _score_repair(gold["correct_steps"], repaired_steps)
    if equiv:
        return 2
    if str(gold.get("label")) == "clean":
        return 0
    cand = _canonical_dicts(list(repaired_steps))
    if cand is None:
        return 0
    return 1 if _fault_removed(gold, cand) else 0


def summarize_repairs(
    gold_records: Sequence[dict[str, Any]],
    repairs: Sequence[list[dict[str, Any]] | None],
) -> dict[str, Any]:
    """Aggregate exact / dependency-equivalent rates and mean ``repair_score`` per error type."""
    if len(gold_records) != len(repairs):
        raise ValueError("gold_records and repairs must have the same length")
    per_type: dict[str, dict[str, int]] = {}

    def bucket(name: str) -> dict[str, int]:
        return per_type.setdefault(name, {"total": 0, "exact": 0, "equivalent": 0, "score": 0})

    groups = {
        "all": bucket("_all"),
        "faulty": bucket("_faulty"),
        "faulty_excl_missing": bucket("_faulty_excl_missing_step"),
    }
    for gold, rep in zip(gold_records, repairs):
        label = str(gold.get("label"))
        exact, equiv = (
            _score_repair(gold["correct_steps"], rep) if rep is not None else (False, False)
        )
        score = repair_score(gold, rep) if rep is not None else 0
        targets = [bucket(label), groups["all"]]
        if label != "clean":
            targets.append(groups["faulty"])
            if label != "missing_step":
                targets.append(groups["faulty_excl_missing"])
        for b in targets:
            b["total"] += 1
            b["exact"] += int(exact)
            b["equivalent"] += int(equiv)
            b["score"] += score

    def finish(b: dict[str, int]) -> dict[str, Any]:
        n = b["total"]
        return {
            "total": n,
            "exact": b["exact"],
            "equivalent": b["equivalent"],
            "exact_rate": round(b["exact"] / n, 4) if n else 0.0,
            "equivalent_rate": round(b["equivalent"] / n, 4) if n else 0.0,
            "mean_repair_score": round(b["score"] / n, 4) if n else 0.0,
        }

    return {
        "all": finish(groups["all"]),
        "faulty": finish(groups["faulty"]),
        "faulty_excl_missing_step": finish(groups["faulty_excl_missing"]),
        "per_error_type": {
            k: finish(v) for k, v in sorted(per_type.items()) if not k.startswith("_")
        },
    }


__all__ = [
    "CANONICAL_DURATIONS_MIN",
    "CANONICAL_TEMPERATURES_C",
    "oracle_repair_steps",
    "repair_score",
    "rule_repair_steps",
    "snap_temperature",
    "summarize_repairs",
]
