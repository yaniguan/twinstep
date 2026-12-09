"""Assay-invariant fault families: serial-dilution direction inversion (phase one).

``dilution_direction_invert`` detects serial-dilution cascades (plate-well transfers
``A -> B -> C ...`` with constant volume and unit) and reverses ``source``/``dest`` along a
contiguous sub-chain while keeping every volume unchanged, so no surface volume cue remains.
Every twin is tagged ``assay_family="serial_dilution"``.

The module also provides a family-aware variant of the graph-feature localizer
(``train_family_verifier``) so the family can be held out of training or included in
``train`` only, and ``family_detection_metrics`` for scoring held-out family twins with
verifiers whose label space does not contain the new label.

``tip_lineage_violation`` needs an optional per-step tip field in the schema and is left
for a second phase.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
import math
import random
from typing import Any

from twinstep.dependencies import canonical_well, infer_default_plate, is_well_ref
from twinstep.injectors import TwinRecord, classify_difficulty
from twinstep.learned_verifier import (
    ALL_VERIFIER_LABELS,
    _extract_protocol_and_step_features,
    _select_best_step_index,
    _softmax,
)
from twinstep.schema import MixStep, Protocol, Step, TransferStep, step_from_dict, steps_to_dicts

DILUTION_INVERT_LABEL = "dilution_direction_invert"
ASSAY_FAMILY_TAGS: dict[str, str] = {DILUTION_INVERT_LABEL: "serial_dilution"}


def find_serial_dilution_chains(steps: Sequence[Step]) -> list[list[int]]:
    """Return step-index chains of plate-to-plate transfers forming ``A -> B -> C`` cascades.

    A chain has at least two links, every link has the same volume and unit, each link reads
    from the previous link's destination, and links appear in increasing step order.
    """
    default_plate = infer_default_plate(steps)
    links: list[tuple[int, str, str, float, str]] = []
    for idx, step in enumerate(steps):
        if isinstance(step, TransferStep) and is_well_ref(step.source) and is_well_ref(step.dest):
            links.append(
                (
                    idx,
                    canonical_well(step.source, default_plate),
                    canonical_well(step.dest, default_plate),
                    step.volume,
                    step.unit,
                )
            )
    used: set[int] = set()
    chains: list[list[int]] = []
    for start, (idx, _src, dst, vol, unit) in enumerate(links):
        if idx in used:
            continue
        chain = [idx]
        cur_dst = dst
        for nxt_idx, nxt_src, nxt_dst, nxt_vol, nxt_unit in links[start + 1 :]:
            if nxt_src == cur_dst and nxt_vol == vol and nxt_unit == unit:
                chain.append(nxt_idx)
                cur_dst = nxt_dst
        if len(chain) >= 2:
            chains.append(chain)
            used.update(chain)
    return chains


def inject_dilution_direction_invert(
    protocol: Protocol,
    link_indices: Sequence[int],
    record_id: str = "",
) -> TwinRecord:
    """Reverse ``source``/``dest`` for the given transfer steps of a serial-dilution chain."""
    if not link_indices:
        raise ValueError("link_indices must be non-empty")
    steps = list(protocol.steps)
    correct = steps_to_dicts(steps)
    mutated = list(steps)
    for idx in link_indices:
        step = steps[idx]
        if not isinstance(step, TransferStep):
            raise ValueError(f"step {idx} is not a transfer")
        mutated[idx] = replace(step, source=step.dest, dest=step.source)
    corrupted = steps_to_dicts(mutated)
    indices = sorted(int(i) for i in link_indices)
    return TwinRecord(
        id=record_id or f"{protocol.protocol_id}:{DILUTION_INVERT_LABEL}:{indices}",
        protocol_id=protocol.protocol_id,
        correct_steps=correct,
        corrupted_steps=corrupted,
        label=DILUTION_INVERT_LABEL,
        step_index=indices[0],
        original_value={"indices": indices, "steps": [correct[i] for i in indices]},
        new_value={"indices": indices, "steps": [corrupted[i] for i in indices]},
        description=(
            f"Reversed source/dest of serial-dilution transfer step(s) {indices} with "
            "volumes unchanged."
        ),
        split=protocol.split or "",
    )


def generate_dilution_invert_twins(
    protocols: Sequence[Protocol],
    *,
    split: str = "all",
    seeds: Sequence[int] = (0,),
) -> list[dict[str, Any]]:
    """Enumerate every contiguous sub-chain inversion, deduplicated by ``corrupted_steps``.

    The enumeration is exhaustive, so seeds only permute record order; they are accepted so
    callers can mirror the multi-seed protocol of the other injectors, and duplicates across
    seeds are removed.
    """
    from twinstep.splits import assign_protocol_split

    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    for seed in seeds:
        batch: list[dict[str, Any]] = []
        for protocol in protocols:
            proto_split = assign_protocol_split(protocol.protocol_id, protocol.split)
            if split != "all" and proto_split != split:
                continue
            for chain in find_serial_dilution_chains(protocol.steps):
                for lo in range(len(chain)):
                    for hi in range(lo + 1, len(chain) + 1):
                        twin = inject_dilution_direction_invert(protocol, chain[lo:hi])
                        key = json.dumps(twin.corrupted_steps, sort_keys=True)
                        if key in seen:
                            continue
                        seen.add(key)
                        rec = twin.to_dict()
                        rec["id"] = (
                            f"{protocol.protocol_id}:{DILUTION_INVERT_LABEL}:"
                            f"{chain[lo]}-{chain[hi - 1]}"
                        )
                        rec["assay_family"] = ASSAY_FAMILY_TAGS[DILUTION_INVERT_LABEL]
                        rec["difficulty"] = classify_difficulty(rec)
                        batch.append(rec)
        random.Random(seed).shuffle(batch)
        records.extend(batch)
    return records


def _parse_steps(raw_steps: Sequence[Step | dict[str, Any]]) -> list[Step] | None:
    try:
        return [step_from_dict(s) if isinstance(s, dict) else s for s in raw_steps]
    except ValueError:
        return None


def transfer_mix_mismatches(raw_steps: Sequence[Step | dict[str, Any]]) -> list[int]:
    """Return plate-to-plate transfer indices whose next step mixes the *source* well.

    In a serial dilution each ``A -> B`` transfer is followed by mixing ``B``; after a
    direction inversion the transfer reads ``B`` and writes ``A`` but the mix still targets
    ``B``. This is a reference-free cue that does not depend on volumes.
    """
    steps = _parse_steps(raw_steps)
    if steps is None:
        return []
    default_plate = infer_default_plate(steps)
    hits: list[int] = []
    for idx, step in enumerate(steps[:-1]):
        nxt = steps[idx + 1]
        if (
            isinstance(step, TransferStep)
            and isinstance(nxt, MixStep)
            and is_well_ref(step.source)
            and is_well_ref(step.dest)
            and is_well_ref(nxt.well)
        ):
            mix_w = canonical_well(nxt.well, default_plate)
            if mix_w == canonical_well(step.source, default_plate) and mix_w != canonical_well(
                step.dest, default_plate
            ):
                hits.append(idx)
    return hits


def _family_features(
    raw_steps: Sequence[Step | dict[str, Any]], *, lineage_feature: bool
) -> tuple[list[float], dict[str, list[tuple[int, float]]]]:
    feats, cand_scores = _extract_protocol_and_step_features(raw_steps)
    if lineage_feature:
        feats = list(feats) + [min(float(len(transfer_mix_mismatches(raw_steps))), 3.0) / 3.0]
    return feats, cand_scores


@dataclass
class FamilyAwareVerifier:
    """Graph-feature localizer with an extended label space (base labels + new families)."""

    labels: tuple[str, ...]
    weights: list[list[float]]
    train_protocol_ids: frozenset[str]
    lineage_feature: bool = False

    def predict_error_steps(self, raw_steps: Sequence[Step | dict[str, Any]]) -> dict[str, Any]:
        feats, cand_scores = _family_features(raw_steps, lineage_feature=self.lineage_feature)
        logits = [sum(w * x for w, x in zip(row, feats)) for row in self.weights]
        probs = _softmax(logits)
        best = max(range(len(self.labels)), key=lambda c: probs[c])
        label = self.labels[best]
        if label == DILUTION_INVERT_LABEL:
            hits = transfer_mix_mismatches(raw_steps)
            step_idx: int | None = hits[0] if hits else _first_plate_transfer(raw_steps)
        else:
            step_idx = _select_best_step_index(label, raw_steps, cand_scores)
        return {"label": label, "step_index": step_idx, "confidence": round(probs[best], 4)}

    def predict_record(self, record: dict[str, Any]) -> dict[str, Any]:
        pid = str(record.get("protocol_id") or "")
        if pid and pid in self.train_protocol_ids:
            raise ValueError(f"Data leakage blocked: protocol_id {pid!r} was seen in training")
        pred = self.predict_error_steps(record["corrupted_steps"])
        return {"id": record.get("id"), "task": "error_detection", "protocol_id": pid, **pred}


def _first_plate_transfer(raw_steps: Sequence[Step | dict[str, Any]]) -> int | None:
    steps = _parse_steps(raw_steps)
    if steps is None:
        return 0
    for idx, step in enumerate(steps):
        if isinstance(step, TransferStep) and is_well_ref(step.source) and is_well_ref(step.dest):
            return idx
    return 0


def train_family_verifier(
    train_records: Sequence[dict[str, Any]],
    *,
    extra_labels: Sequence[str] = (DILUTION_INVERT_LABEL,),
    lineage_feature: bool = False,
    oversample_extra_labels: bool = True,
    epochs: int = 180,
    lr: float = 0.25,
    l2: float = 1e-3,
    seed: int = 0,
) -> FamilyAwareVerifier:
    """Train the stdlib softmax localizer on ``train``-split records with extra family labels.

    Uses the same features, inverse-sqrt class weighting, and SGD schedule as
    ``learned_verifier.train_learned_verifier(backend="stdlib")``. Family twins are enumerated
    exhaustively and are therefore far rarer than generic twins; with
    ``oversample_extra_labels`` each extra-label record is repeated so the class reaches the
    mean count of the base classes.
    """
    ed = [r for r in train_records if str(r.get("task", "error_detection")) == "error_detection"]
    bad = [r.get("protocol_id") for r in ed if r.get("split") not in (None, "train")]
    if bad:
        raise ValueError(f"Refusing to train on non-train split records ({bad[:5]!r})")
    labels = tuple(ALL_VERIFIER_LABELS) + tuple(
        lbl for lbl in extra_labels if lbl not in ALL_VERIFIER_LABELS
    )
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    xs: list[list[float]] = []
    ys: list[int] = []
    for rec in ed:
        lbl = str(rec["label"])
        if lbl in label_to_idx:
            feats, _ = _family_features(rec["corrupted_steps"], lineage_feature=lineage_feature)
            xs.append(feats)
            ys.append(label_to_idx[lbl])
    if not xs:
        raise ValueError("no supported training labels found in train_records")
    if oversample_extra_labels:
        n_base = len(ALL_VERIFIER_LABELS)
        base_counts = Counter(y for y in ys if y < n_base)
        target = sum(base_counts.values()) // max(1, len(base_counts))
        extra_counts = Counter(y for y in ys if y >= n_base)
        for y_cls, cnt in sorted(extra_counts.items()):
            reps = max(1, target // cnt)
            idxs = [i for i, y in enumerate(ys) if y == y_cls]
            for _ in range(reps - 1):
                xs.extend(xs[i] for i in idxs)
                ys.extend(y_cls for _ in idxs)
    n_classes, n_feats = len(labels), len(xs[0])
    counts = Counter(ys)
    mean_count = len(ys) / max(1, len(counts))
    sample_weights = [math.sqrt(mean_count / max(1, counts[y])) for y in ys]
    total_w = sum(sample_weights)
    weights = [[0.0] * n_feats for _ in range(n_classes)]
    rng = random.Random(seed)
    order = list(range(len(xs)))
    for ep in range(epochs):
        rng.shuffle(order)
        step_lr = lr / (1.0 + 0.015 * ep)
        grads = [[0.0] * n_feats for _ in range(n_classes)]
        for i in order:
            x, y, sw = xs[i], ys[i], sample_weights[i] / total_w
            probs = _softmax([sum(w * v for w, v in zip(row, x)) for row in weights])
            for c in range(n_classes):
                diff = (probs[c] - (1.0 if c == y else 0.0)) * sw
                g_row = grads[c]
                for j in range(n_feats):
                    g_row[j] += diff * x[j]
        for c in range(n_classes):
            for j in range(n_feats):
                reg = l2 * weights[c][j] if j > 0 else 0.0
                weights[c][j] -= step_lr * (grads[c][j] + reg)
    pids = frozenset(str(r["protocol_id"]) for r in ed if r.get("protocol_id") is not None)
    return FamilyAwareVerifier(
        labels=labels,
        weights=weights,
        train_protocol_ids=pids,
        lineage_feature=lineage_feature,
    )


def family_detection_metrics(
    family_records: Sequence[dict[str, Any]],
    clean_records: Sequence[dict[str, Any]],
    family_preds: Sequence[dict[str, Any]],
    clean_preds: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Score family twins for verifiers that may lack the family label.

    - ``exact_label``: predicted label equals the family label (0 for held-out label spaces).
    - ``detected``: any non-``clean`` prediction.
    - ``balanced_detection``: ProcessBench harmonic mean of clean accuracy and detection rate.
    - ``step_index``: on detected twins, predicted ``step_index`` is one of the reversed steps.
    - ``balanced_exact``: harmonic mean of clean accuracy and exact-label accuracy.
    """
    n_f = len(family_records)
    n_c = len(clean_records)
    exact = sum(1 for p, r in zip(family_preds, family_records) if p.get("label") == r["label"])
    detected = sum(1 for p in family_preds if p.get("label") not in (None, "clean"))
    loc = 0
    for p, r in zip(family_preds, family_records):
        idxs = r.get("original_value", {}).get("indices", [r.get("step_index")])
        if p.get("label") not in (None, "clean") and p.get("step_index") in idxs:
            loc += 1
    clean_ok = sum(1 for p in clean_preds if p.get("label") == "clean")

    def hm(a: float, b: float) -> float:
        return 2 * a * b / (a + b) if (a + b) > 0 else 0.0

    acc_clean = clean_ok / n_c if n_c else 0.0
    det_rate = detected / n_f if n_f else 0.0
    exact_rate = exact / n_f if n_f else 0.0
    return {
        "family_total": n_f,
        "clean_total": n_c,
        "clean_correct": clean_ok,
        "exact_label_correct": exact,
        "detected": detected,
        "step_index_in_reversed": loc,
        "clean_accuracy": round(acc_clean, 4),
        "detection_rate": round(det_rate, 4),
        "exact_label_accuracy": round(exact_rate, 4),
        "balanced_detection": round(hm(acc_clean, det_rate), 4),
        "balanced_exact": round(hm(acc_clean, exact_rate), 4),
        "predicted_labels": dict(
            sorted(Counter(str(p.get("label")) for p in family_preds).items())
        ),
    }


__all__ = [
    "ASSAY_FAMILY_TAGS",
    "DILUTION_INVERT_LABEL",
    "FamilyAwareVerifier",
    "family_detection_metrics",
    "find_serial_dilution_chains",
    "generate_dilution_invert_twins",
    "inject_dilution_direction_invert",
    "train_family_verifier",
    "transfer_mix_mismatches",
]
