"""Reference-blind context prior for the expected incubation temperature of a step.

The prior looks only at the candidate protocol, never at a gold reference. In priority order:

1. ``reagent``: a temperature cue from the reagents dispensed since the previous incubation
   (for example a TMB or CellTiter detection reagent incubates at room temperature, and a
   polymerase master mix denatures at 95 C). The cue lexicon is fixed assay knowledge and is
   not fit to any split.
2. ``modal``: the most common temperature among the protocol's *other* incubations (ties go to
   the incubation nearest in step order, then to the lower temperature).
3. ``fallback``: 37 C (25 C when 37 C is excluded).

``exclude`` drops one temperature from every tier; the repair head passes the corrupted value
so the prior never proposes the temperature it is replacing. The tier order was selected on the
``train``/``val`` splits (``benchmarks/run_repair_eval.py`` records the selection).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from twinstep.schema import (
    CANONICAL_TEMPERATURES_C,
    IncubateStep,
    Step,
    TransferStep,
    steps_from_list,
)

# (substrings matched against lower-cased transfer sources, incubation temperature in C)
TEMPERATURE_REAGENT_CUES: tuple[tuple[tuple[str, ...], float], ...] = (
    (("tmb", "celltiter", "ecl", "luciferin", "picogreen"), 25.0),
    (("polymerase", "qpcr", "taq"), 95.0),
    (("reverse_transcriptase", "rt_enzyme"), 42.0),
    (("gibson",), 50.0),
    (("coat",), 4.0),
)
FALLBACK_TEMPERATURE_C = 37.0
TEMPERATURE_PRIOR_TIERS: tuple[str, ...] = ("reagent", "modal", "fallback")


def reagent_cue_temperature(
    steps: Sequence[Step], idx: int, exclude: float | None = None
) -> float | None:
    """Return the cue temperature of the latest cued reagent dispensed before step ``idx``."""
    start = max((j for j in range(idx) if isinstance(steps[j], IncubateStep)), default=-1)
    for j in range(idx - 1, start, -1):
        step = steps[j]
        if not isinstance(step, TransferStep):
            continue
        source = step.source.lower()
        for keys, temp in TEMPERATURE_REAGENT_CUES:
            if temp != exclude and any(k in source for k in keys):
                return temp
    return None


def modal_context_temperature(
    steps: Sequence[Step], idx: int, exclude: float | None = None
) -> float | None:
    """Return the most common temperature among incubations other than step ``idx``."""
    nearest: dict[float, int] = {}
    counts: Counter[float] = Counter()
    for j, step in enumerate(steps):
        if j == idx or not isinstance(step, IncubateStep) or step.temperature == exclude:
            continue
        counts[step.temperature] += 1
        dist = abs(j - idx)
        nearest[step.temperature] = min(dist, nearest.get(step.temperature, dist))
    if not counts:
        return None
    return min(counts, key=lambda t: (-counts[t], nearest[t], t))


def context_prior_temperature(
    steps: Sequence[Step], idx: int, exclude: float | None = None
) -> tuple[float, str]:
    """Return ``(temperature, tier)`` for incubation step ``idx`` (see module docstring)."""
    cue = reagent_cue_temperature(steps, idx, exclude)
    if cue is not None:
        return cue, "reagent"
    modal = modal_context_temperature(steps, idx, exclude)
    if modal is not None:
        return modal, "modal"
    return (FALLBACK_TEMPERATURE_C if exclude != FALLBACK_TEMPERATURE_C else 25.0), "fallback"


def off_grid_temperature_shortcut(steps: Sequence[Step]) -> int | None:
    """Index of the first incubation off the canonical temperature grid, else ``None``.

    Benchmark guard, not a verifier: under the legacy ``shift`` injector this one-line rule
    localizes ~90% of ``wrong_temperature`` twins with no false positives, so detection scores
    for that label measured the grid artefact. The ``canonical`` injector removes the signal.
    """
    grid = set(CANONICAL_TEMPERATURES_C)
    for idx, step in enumerate(steps):
        if isinstance(step, IncubateStep) and step.temperature not in grid:
            return idx
    return None


def off_grid_shortcut_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Recall/precision of ``off_grid_temperature_shortcut`` on error-detection records."""
    hits = total = flagged_other = other_total = 0
    for rec in records:
        if rec.get("task", "error_detection") != "error_detection":
            continue
        flag = off_grid_temperature_shortcut(steps_from_list(rec["corrupted_steps"]))
        if rec.get("label") == "wrong_temperature":
            total += 1
            hits += int(flag is not None and flag == rec.get("step_index"))
        else:
            other_total += 1
            flagged_other += int(flag is not None)
    return {
        "wrong_temperature_hits": hits,
        "wrong_temperature_total": total,
        "wrong_temperature_recall": round(hits / total, 4) if total else 0.0,
        "false_positives": flagged_other,
        "other_records": other_total,
        "precision": round(hits / (hits + flagged_other), 4) if hits + flagged_other else 1.0,
    }


__all__ = [
    "FALLBACK_TEMPERATURE_C",
    "TEMPERATURE_PRIOR_TIERS",
    "TEMPERATURE_REAGENT_CUES",
    "context_prior_temperature",
    "modal_context_temperature",
    "off_grid_shortcut_metrics",
    "off_grid_temperature_shortcut",
    "reagent_cue_temperature",
]
