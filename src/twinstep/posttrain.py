"""Stdlib-only data, reward, and scoring utilities for training a verifier on twinstep exports.

The training recipe (issue #48) is two-stage: SFT on the ``sft`` export, then GRPO on the
``rlvr`` export, using twins generated only from the 8 ``train`` protocols, the 4 ``val``
protocols for checkpoint selection, and a single score on the 12 held-out ``test``
protocols. This module holds every piece that does not need a GPU:

- ``build_posttrain_data``: split-isolated ``sft`` / ``rlvr`` record sets plus a leakage check.
- ``verifiable_reward``: ``+1`` correct label, ``+1`` correct ``step_index``, ``+1``
  dependency-equivalent ``repaired_steps``; optional extra penalty for flagging clean records.
- ``CompletionPolicy`` / ``VerifierPolicy``: pluggable text policies; ``VerifierPolicy`` wraps
  any structured localizer plus the rule repair head as a reference policy.
- ``score_policy``, ``bootstrap_ci``, ``trained_verifier_verdict``: evaluation and the
  success / kill rule over generation seeds.

Model training itself lives in ``scripts/train_rlvr_verifier.py`` (optional heavy deps).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import random
import statistics
from typing import Any, Protocol

from twinstep.evaluate import (
    _multiset_prf,
    _safe_f1,
    _score_repair,
    evaluate_records,
    normalize_error_label,
)
from twinstep.formats import format_records, parse_completion_payload
from twinstep.injectors import generate_dataset
from twinstep.repair import rule_repair_steps
from twinstep.schema import Protocol as TwinProtocol
from twinstep.splits import assign_protocol_split, detect_protocol_split_overlaps

# Corpora that must never enter training (``eval_only`` licenses / held-out benchmarks).
EVAL_ONLY_SOURCES: tuple[str, ...] = ("bioprobench", "lab-bench", "labbench", "lab_bench")

# Reference numbers from the README held-out table (learned_stdlib, seed 0).
LEARNED_STDLIB_ED_ACCURACY = 0.806
LEARNED_STDLIB_STEP_INDEX_ACCURACY = 0.733


def assert_training_sources(records: Sequence[dict[str, Any]]) -> None:
    """Raise when any record comes from an eval-only corpus or a non-``train`` protocol."""
    for rec in records:
        tag = " ".join(
            str(rec.get(k) or "") for k in ("source", "dataset", "corpus", "protocol_id")
        ).lower()
        if any(src in tag for src in EVAL_ONLY_SOURCES):
            raise ValueError(
                f"eval-only corpus record cannot be used for training: {rec.get('id')!r}"
            )
        split = rec.get("split") or assign_protocol_split(str(rec.get("protocol_id") or ""))
        if split != "train":
            raise ValueError(
                f"record {rec.get('id')!r} from protocol {rec.get('protocol_id')!r} has split "
                f"{split!r}; only train-split protocols may be used for training"
            )


def build_posttrain_data(
    protocols: Sequence[TwinProtocol],
    *,
    train_seeds: Sequence[int] = (0, 1, 2, 3, 4, 5),
    train_n_twins: int = 12,
    val_seeds: Sequence[int] = (0,),
    test_seed: int = 0,
    test_n_twins: int = 5,
    include_compound_test: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Build split-isolated ``sft`` / ``rlvr`` sets for single-fault error detection.

    The train pool mirrors the README ``learned_stdlib`` pool (``n_twins=12``, seeds 0..5,
    no ordering records; repeated clean records across seeds are kept). Returns
    ``sft_train``, ``rlvr_train``, ``rlvr_val``, ``rlvr_test`` (single-fault, the 72 README
    records at the defaults), and ``rlvr_test_k2`` (compound ``k=2`` faults).
    """

    def ed_records(
        split: str, seeds: Sequence[int], n: int, *, k: int = 1, n_ordering: int | None = 0
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for seed in seeds:
            for rec in generate_dataset(
                protocols, n_twins=n, seed=seed, n_ordering=n_ordering, split=split, k_errors=k
            ):
                if rec["task"] not in ("error_detection", "multi_error_detection"):
                    continue
                if len(seeds) > 1:
                    rec = {**rec, "id": f"{rec['id']}:s{seed}"}
                out.append(rec)
        return out

    train_raw = ed_records("train", train_seeds, train_n_twins)
    assert_training_sources(train_raw)
    # Held-out sets keep the default ordering draws so the RNG stream (and therefore the 72
    # test records at the defaults) matches the README ``twinstep generate --split test``.
    val_raw = ed_records("val", val_seeds, test_n_twins, n_ordering=None)
    test_raw = ed_records("test", (test_seed,), test_n_twins, n_ordering=None)
    data = {
        "sft_train": format_records(train_raw, fmt="sft"),
        "rlvr_train": format_records(train_raw, fmt="rlvr"),
        "rlvr_val": format_records(val_raw, fmt="rlvr"),
        "rlvr_test": format_records(test_raw, fmt="rlvr"),
    }
    if include_compound_test:
        k2_raw = ed_records("test", (test_seed,), test_n_twins, k=2, n_ordering=None)
        k2 = [r for r in k2_raw if r["labels"]]
        data["rlvr_test_k2"] = format_records(k2, fmt="rlvr")
    for held in ("rlvr_val", "rlvr_test"):
        overlaps = detect_protocol_split_overlaps(data[held], train_records=data["rlvr_train"])
        if overlaps:
            raise ValueError(f"train/{held} protocol overlap: {overlaps}")
    return data


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _step_index_matches(pred: Any, gold: Any) -> bool:
    if gold is None:
        return pred is None
    return _is_strict_int(pred) and _is_strict_int(gold) and pred == gold


def verifiable_reward(
    ground_truth: dict[str, Any],
    completion: str | dict[str, Any],
    *,
    clean_false_positive_penalty: float = 0.0,
) -> dict[str, float]:
    """Score one completion against an rlvr ground_truth block.

    Supports both single-fault (label / step_index) and compound-fault
    (multi_error_detection, labels / step_indices) records.
    """
    parsed = completion if isinstance(completion, dict) else parse_completion_payload(completion)
    comps = {"format": 0.0, "label": 0.0, "step_index": 0.0, "repair": 0.0, "penalty": 0.0}
    if parsed is None:
        comps["total"] = 0.0
        return comps
    comps["format"] = 1.0

    is_multi = (
        ground_truth.get("task") == "multi_error_detection"
        or isinstance(ground_truth.get("labels"), list)
    )
    if is_multi:
        gt_labels = ground_truth.get("labels")
        raw_gold_labels: list[Any] = gt_labels if isinstance(gt_labels, list) else []
        gt_indices = ground_truth.get("step_indices")
        raw_gold_indices: list[Any] = gt_indices if isinstance(gt_indices, list) else []
        gold_labels = [
            lbl for x in raw_gold_labels if (lbl := normalize_error_label(x)[0]) is not None
        ]
        gold_pairs = [
            (normalize_error_label(lbl)[0], idx)
            for lbl, idx in zip(raw_gold_labels, raw_gold_indices)
            if normalize_error_label(lbl)[0] is not None and _is_strict_int(idx)
        ]

        pred_labels_raw = parsed.get("labels")
        raw_pred_labels: list[Any] = pred_labels_raw if isinstance(pred_labels_raw, list) else []
        pred_indices_raw = parsed.get("step_indices")
        raw_pred_indices: list[Any] = pred_indices_raw if isinstance(pred_indices_raw, list) else []
        pred_labels = [
            lbl for x in raw_pred_labels if (lbl := normalize_error_label(x)[0]) is not None
        ]
        pred_pairs = [
            (normalize_error_label(lbl)[0], idx)
            for lbl, idx in zip(raw_pred_labels, raw_pred_indices)
            if normalize_error_label(lbl)[0] is not None and _is_strict_int(idx)
        ]

        if gold_labels:
            comps["label"] = _safe_f1(*_multiset_prf(gold_labels, pred_labels))[2]
        if gold_pairs:
            comps["step_index"] = _safe_f1(*_multiset_prf(gold_pairs, pred_pairs))[2]
    else:
        raw_gold = ground_truth.get("label")
        gold_label = normalize_error_label(raw_gold)[0] if raw_gold is not None else None
        pred_label = normalize_error_label(parsed.get("label"))[0]
        if gold_label is not None and pred_label is not None and pred_label == gold_label:
            comps["label"] = 1.0
            if _step_index_matches(parsed.get("step_index"), ground_truth.get("step_index")):
                comps["step_index"] = 1.0
        if gold_label == "clean" and pred_label not in (None, "clean"):
            comps["penalty"] = float(clean_false_positive_penalty)

    correct = ground_truth.get("correct_steps")
    if isinstance(correct, list) and "repaired_steps" in parsed:
        _, equiv = _score_repair(correct, parsed.get("repaired_steps"))
        comps["repair"] = 1.0 if equiv else 0.0
    comps["total"] = comps["label"] + comps["step_index"] + comps["repair"] - comps["penalty"]
    return comps


def grpo_group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Group-relative advantages ``(r - mean) / (std + eps)`` used by GRPO."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    return [(r - mean) / (std + eps) for r in rewards]


class CompletionPolicy(Protocol):
    """Any text policy: maps an export ``prompt`` (and its record) to a completion string."""

    def __call__(self, prompt: str, record: dict[str, Any]) -> str: ...


class VerifierPolicy:
    """Wrap a structured localizer as a text policy that also emits rule-head repairs."""

    def __init__(
        self,
        predict: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        with_repair: bool = True,
    ) -> None:
        self._predict = predict
        self._with_repair = with_repair

    def __call__(self, prompt: str, record: dict[str, Any]) -> str:
        pred = self._predict(
            {
                "id": record.get("id"),
                "task": "error_detection",
                "protocol_id": record.get("protocol_id"),
                "corrupted_steps": record["corrupted_steps"],
            }
        )
        payload: dict[str, Any] = {"label": pred["label"], "step_index": pred["step_index"]}
        if self._with_repair:
            repaired = rule_repair_steps(
                record["corrupted_steps"], pred["label"], pred["step_index"]
            )
            if repaired is not None:
                payload["repaired_steps"] = repaired
        return json.dumps(payload)


def _rlvr_to_gold(rec: dict[str, Any]) -> dict[str, Any]:
    gt = dict(rec["ground_truth"])
    gt.setdefault("task", rec.get("task", "error_detection"))
    gt["id"] = rec.get("id")
    gt["protocol_id"] = rec.get("protocol_id")
    gt["corrupted_steps"] = rec.get("corrupted_steps")
    return gt


def score_policy(
    policy: CompletionPolicy,
    rlvr_records: Sequence[dict[str, Any]],
    *,
    clean_false_positive_penalty: float = 0.0,
) -> dict[str, Any]:
    """Run ``policy`` on ``rlvr`` records and return twinstep metrics plus reward statistics."""
    golds = [_rlvr_to_gold(r) for r in rlvr_records]
    preds: list[dict[str, Any]] = []
    rewards: list[float] = []
    per_record_ed: list[float] = []
    per_record_step: list[float] = []
    for rec, gold in zip(rlvr_records, golds):
        completion = policy(rec["prompt"], rec)
        parsed = parse_completion_payload(completion) or {}
        preds.append({"id": rec.get("id"), **parsed})
        r = verifiable_reward(
            rec["ground_truth"],
            completion,
            clean_false_positive_penalty=clean_false_positive_penalty,
        )
        rewards.append(r["total"])
        per_record_ed.append(r["label"])
        if gold.get("step_index") is not None:
            per_record_step.append(r["step_index"])
    metrics = evaluate_records(golds, preds)
    ed = metrics["error_detection"]
    return {
        "records": len(rlvr_records),
        "ed_correct": ed["correct"],
        "ed_total": ed["total"],
        "ed_accuracy": round(ed["accuracy"], 4),
        "balanced_accuracy": round(ed["balanced_accuracy"], 4),
        "step_index_correct": ed["step_index_correct"],
        "step_index_total": ed["step_index_total"],
        "step_index_accuracy": round(ed["step_index_accuracy"], 4),
        "repair_equivalent": metrics["error_repair"]["dependency_equivalent"],
        "repair_total": metrics["error_repair"]["total"],
        "mean_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
        "ed_ci95": [round(x, 4) for x in bootstrap_ci(per_record_ed)],
        "step_index_ci95": [round(x, 4) for x in bootstrap_ci(per_record_step)],
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * (n_boot - 1))]
    hi = means[int((1 - alpha / 2) * (n_boot - 1))]
    return lo, hi


def trained_verifier_verdict(
    seed_results: Sequence[dict[str, Any]],
    *,
    baseline_ed: float = LEARNED_STDLIB_ED_ACCURACY,
    baseline_step: float = LEARNED_STDLIB_STEP_INDEX_ACCURACY,
    baseline_balanced: float | None = None,
    baseline_seeds: Sequence[int] | None = None,
    paired_ed_diffs: Sequence[float] | None = None,
    paired_step_diffs: Sequence[float] | None = None,
    min_seeds: int = 3,
    kill_margin: float = 0.02,
    max_drop: float = 0.02,
    min_gain: float = 0.02,
) -> dict[str, Any]:
    """Apply the tightened success / kill rule to per-seed score_policy outputs."""
    if len(seed_results) < min_seeds:
        return {"verdict": "insufficient_seeds", "seeds": len(seed_results)}
    ed = statistics.mean(float(r["ed_accuracy"]) for r in seed_results)
    step = statistics.mean(float(r["step_index_accuracy"]) for r in seed_results)
    bal_vals = [float(r["balanced_accuracy"]) for r in seed_results if "balanced_accuracy" in r]
    bal = statistics.mean(bal_vals) if bal_vals else None

    ed_ci = bootstrap_ci(paired_ed_diffs) if paired_ed_diffs else None
    step_ci = bootstrap_ci(paired_step_diffs) if paired_step_diffs else None

    no_regression = (ed >= baseline_ed - max_drop) and (step >= baseline_step - max_drop)
    bal_ok = True
    if baseline_balanced is not None and bal is not None:
        bal_ok = bal >= baseline_balanced - 1e-9

    if ed_ci is not None or step_ci is not None:
        significant_gain = (ed_ci is not None and ed_ci[0] > 0.0) or (
            step_ci is not None and step_ci[0] > 0.0
        )
    else:
        significant_gain = (ed >= baseline_ed + min_gain) or (step >= baseline_step + min_gain)

    if no_regression and bal_ok and significant_gain:
        verdict = "success"
    elif abs(ed - baseline_ed) <= kill_margin and abs(step - baseline_step) <= kill_margin:
        verdict = "kill"
    else:
        verdict = "no_win"
    return {
        "verdict": verdict,
        "seeds": len(seed_results),
        "ed_accuracy_mean": round(ed, 4),
        "step_index_accuracy_mean": round(step, 4),
        "balanced_accuracy_mean": round(bal, 4) if bal is not None else None,
        "baseline_ed": baseline_ed,
        "baseline_step_index": baseline_step,
        "baseline_balanced": baseline_balanced,
        "baseline_seeds": list(baseline_seeds) if baseline_seeds is not None else None,
        "ed_diff_ci95": [round(x, 4) for x in ed_ci] if ed_ci is not None else None,
        "step_index_diff_ci95": [round(x, 4) for x in step_ci] if step_ci is not None else None,
    }
