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

from twinstep.evaluate import _score_repair, evaluate_records, normalize_error_label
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


def verifiable_reward(
    ground_truth: dict[str, Any],
    completion: str | dict[str, Any],
    *,
    clean_false_positive_penalty: float = 0.0,
) -> dict[str, float]:
    """Score one completion against an ``rlvr`` ``ground_truth`` block.

    Components: ``label`` (1 if the normalized label matches), ``step_index`` (1 if the label
    matches and ``step_index`` matches, ``null`` for clean), ``repair`` (1 if
    ``repaired_steps`` is dependency-equivalent to ``correct_steps``), ``format`` (1 if the
    completion parsed as JSON). ``total`` sums label, step_index and repair, minus
    ``clean_false_positive_penalty`` when a clean record is flagged as faulty.
    """
    parsed = completion if isinstance(completion, dict) else parse_completion_payload(completion)
    comps = {"format": 0.0, "label": 0.0, "step_index": 0.0, "repair": 0.0, "penalty": 0.0}
    if parsed is None:
        comps["total"] = 0.0
        return comps
    comps["format"] = 1.0
    gold_label = normalize_error_label(str(ground_truth.get("label")))[0]
    pred_label = normalize_error_label(parsed.get("label"))[0]
    if pred_label is not None and pred_label == gold_label:
        comps["label"] = 1.0
        if parsed.get("step_index") == ground_truth.get("step_index"):
            comps["step_index"] = 1.0
    correct = ground_truth.get("correct_steps")
    if isinstance(correct, list) and "repaired_steps" in parsed:
        _, equiv = _score_repair(correct, parsed.get("repaired_steps"))
        comps["repair"] = 1.0 if equiv else 0.0
    if gold_label == "clean" and pred_label not in (None, "clean"):
        comps["penalty"] = float(clean_false_positive_penalty)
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
    min_seeds: int = 3,
    kill_margin: float = 0.02,
) -> dict[str, Any]:
    """Apply the issue #48 success / kill rule to per-seed ``score_policy`` outputs."""
    if len(seed_results) < min_seeds:
        return {"verdict": "insufficient_seeds", "seeds": len(seed_results)}
    ed = statistics.mean(float(r["ed_accuracy"]) for r in seed_results)
    step = statistics.mean(float(r["step_index_accuracy"]) for r in seed_results)
    if ed > baseline_ed or step > baseline_step:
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
        "baseline_ed": baseline_ed,
        "baseline_step_index": baseline_step,
    }


__all__ = [
    "EVAL_ONLY_SOURCES",
    "LEARNED_STDLIB_ED_ACCURACY",
    "LEARNED_STDLIB_STEP_INDEX_ACCURACY",
    "CompletionPolicy",
    "VerifierPolicy",
    "assert_training_sources",
    "bootstrap_ci",
    "build_posttrain_data",
    "grpo_group_advantages",
    "score_policy",
    "trained_verifier_verdict",
    "verifiable_reward",
]
