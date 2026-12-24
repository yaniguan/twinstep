"""Localize-then-repair evaluation on the held-out 12-protocol test split (issue #46).

Arms (all scored with ``twinstep.repair.repair_score`` against ``correct_steps``):

- ``copy_input``: do-nothing baseline (``repaired_steps = corrupted_steps``).
- ``oracle_original_value``: inverts the recorded fault with ``original_value``.
- ``gold_loc_rule_repair``: gold ``label``/``step_index`` + reference-blind rule repair head
  (upper bound that isolates repair quality from localization).
- ``learned_stdlib_rule_repair``: ``learned_stdlib`` localization + rule repair head.
- ``rule_baseline_rule_repair``: stateless rule checker localization + rule repair head.

``wrong_temperature_prior_selection`` (issue #52) compares candidate reference-blind
temperature repair rules with gold localization on ``train`` and ``val`` twins, selects the rule
with the most restorations on ``train`` + ``val``, and reports ``test`` for that rule only.

Writes ``benchmarks/results/repair_eval.json`` (default ``--temperature-mode canonical``) or
``benchmarks/results/repair_eval_shift.json`` (legacy ``--temperature-mode shift``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twinstep.baseline import predict_record  # noqa: E402
from twinstep.evaluate import evaluate_records  # noqa: E402
from twinstep.injectors import (  # noqa: E402
    DEFAULT_TEMPERATURE_MODE,
    TEMPERATURE_MODES,
    generate_dataset,
)
from twinstep.learned_verifier import train_learned_verifier  # noqa: E402
from twinstep.repair import (  # noqa: E402
    oracle_repair_steps,
    rule_repair_steps,
    snap_temperature,
    summarize_repairs,
)
from twinstep.schema import IncubateStep, Step, load_protocol, steps_from_list  # noqa: E402
from twinstep.temperature_prior import (  # noqa: E402
    FALLBACK_TEMPERATURE_C,
    modal_context_temperature,
    reagent_cue_temperature,
)

ARMS: tuple[str, ...] = (
    "copy_input",
    "oracle_original_value",
    "gold_loc_rule_repair",
    "learned_stdlib_rule_repair",
    "rule_baseline_rule_repair",
)


# Rule implemented by ``twinstep.repair`` for ``wrong_temperature``.
IMPLEMENTED_TEMPERATURE_RULE = "reagent>modal>fallback"


def _fallback_temperature(steps: list[Step], idx: int, cur: float) -> float:
    return FALLBACK_TEMPERATURE_C if cur != FALLBACK_TEMPERATURE_C else 25.0


TEMPERATURE_RULE_TIERS: dict[str, tuple[Any, ...]] = {
    "nearest_canonical_snap": (lambda st, i, cur: snap_temperature(st, i),),
    "modal>fallback": (modal_context_temperature, _fallback_temperature),
    "modal>reagent>fallback": (
        modal_context_temperature,
        reagent_cue_temperature,
        _fallback_temperature,
    ),
    "reagent>modal>fallback": (
        reagent_cue_temperature,
        modal_context_temperature,
        _fallback_temperature,
    ),
    "reagent>fallback": (reagent_cue_temperature, _fallback_temperature),
}


def _apply_temperature_rule(rule: str, steps: list[Step], idx: int) -> float | None:
    target = steps[idx]
    assert isinstance(target, IncubateStep)
    for tier in TEMPERATURE_RULE_TIERS[rule]:
        value = tier(steps, idx, target.temperature)
        if value is not None:
            return float(value)
    return None


def temperature_prior_selection(
    all_protocols: list[Any], seeds: list[int], temperature_mode: str
) -> dict[str, Any]:
    """Gold-localized ``wrong_temperature`` restorations per candidate rule and split."""
    restored: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    for split in ("train", "val", "test"):
        recs: list[dict[str, Any]] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in seeds:
                recs.extend(
                    r
                    for r in generate_dataset(
                        all_protocols,
                        n_twins=5,
                        seed=seed,
                        split=split,
                        temperature_mode=temperature_mode,
                    )
                    if r.get("label") == "wrong_temperature"
                )
        totals[split] = len(recs)
        for rule in TEMPERATURE_RULE_TIERS:
            hits = 0
            for rec in recs:
                steps = steps_from_list(rec["corrupted_steps"])
                pred = _apply_temperature_rule(rule, steps, int(rec["step_index"]))
                hits += int(pred == rec["original_value"])
            restored.setdefault(rule, {})[split] = hits
    # Select on train + val only (ties keep the earlier, simpler rule); test is reported once.
    selected = max(
        TEMPERATURE_RULE_TIERS, key=lambda r: restored[r]["train"] + restored[r]["val"]
    )
    train_val_total = totals["train"] + totals["val"]
    selected_train_val = restored[selected]["train"] + restored[selected]["val"]
    return {
        "seeds": seeds,
        "n_twins": 5,
        "localization": "gold",
        "split_totals": totals,
        "candidates_train_val": {
            r: {"train": restored[r]["train"], "val": restored[r]["val"]}
            for r in TEMPERATURE_RULE_TIERS
        },
        "selected_rule": selected,
        "implemented_rule": IMPLEMENTED_TEMPERATURE_RULE,
        "selection_matches_implementation": selected == IMPLEMENTED_TEMPERATURE_RULE,
        "selected_train_val_restored": selected_train_val,
        "train_val_total": train_val_total,
        "kill_threshold_train_val_restored": 15,
        "kill": selected_train_val < 15,
        "selected_test_restored": restored[selected]["test"],
        "legacy_snap_test_restored": restored["nearest_canonical_snap"]["test"],
    }


def build_train_pool(
    all_protocols: list[Any], temperature_mode: str = DEFAULT_TEMPERATURE_MODE
) -> list[dict[str, Any]]:
    """Same 8-protocol train pool as ``scripts/fetch_open_protocols.py`` (seeds 0..5)."""
    pool: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t_seed in range(6):
            pool.extend(
                generate_dataset(
                    all_protocols,
                    n_twins=12,
                    seed=t_seed,
                    n_clean=1,
                    n_ordering=0,
                    split="train",
                    temperature_mode=temperature_mode,
                )
            )
    return pool


def run(seeds: list[int], temperature_mode: str = DEFAULT_TEMPERATURE_MODE) -> dict[str, Any]:
    all_protocols = [load_protocol(p) for p in sorted((REPO_ROOT / "examples").glob("*.json"))]
    train_pool = build_train_pool(all_protocols, temperature_mode)
    verifier = train_learned_verifier(train_pool, backend="stdlib", seed=0)

    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        recs = [
            r
            for r in generate_dataset(
                all_protocols,
                n_twins=5,
                seed=seed,
                split="test",
                temperature_mode=temperature_mode,
            )
            if r["task"] == "error_detection"
        ]
        learned_preds = [verifier.predict_record(r) for r in recs]
        rule_preds = [predict_record(r) for r in recs]
        repairs: dict[str, list[list[dict[str, Any]] | None]] = {
            "copy_input": [[dict(s) for s in r["corrupted_steps"]] for r in recs],
            "oracle_original_value": [oracle_repair_steps(r) for r in recs],
            "gold_loc_rule_repair": [
                rule_repair_steps(r["corrupted_steps"], r["label"], r["step_index"]) for r in recs
            ],
            "learned_stdlib_rule_repair": [
                rule_repair_steps(r["corrupted_steps"], p["label"], p["step_index"])
                for r, p in zip(recs, learned_preds)
            ],
            "rule_baseline_rule_repair": [
                rule_repair_steps(r["corrupted_steps"], p["label"], p["step_index"])
                for r, p in zip(recs, rule_preds)
            ],
        }
        seed_out: dict[str, Any] = {"ed_records": len(recs)}
        for arm in ARMS:
            seed_out[arm] = summarize_repairs(recs, repairs[arm])
        lm = evaluate_records(recs, learned_preds, train_records=train_pool)["error_detection"]
        seed_out["learned_stdlib_localization"] = {
            "ed_correct": lm["correct"],
            "ed_total": lm["total"],
            "balanced_accuracy": round(lm["balanced_accuracy"], 4),
            "step_index_correct": lm["step_index_correct"],
            "step_index_total": lm["step_index_total"],
        }
        per_seed[str(seed)] = seed_out

    def mean_of(arm: str, group: str, key: str) -> float:
        vals = [float(per_seed[str(s)][arm][group][key]) for s in seeds]
        return round(sum(vals) / len(vals), 4)

    summary = {
        arm: {
            group: {
                "equivalent_rate_mean": mean_of(arm, group, "equivalent_rate"),
                "exact_rate_mean": mean_of(arm, group, "exact_rate"),
                "mean_repair_score_mean": mean_of(arm, group, "mean_repair_score"),
            }
            for group in ("all", "faulty", "faulty_excl_missing_step")
        }
        for arm in ARMS
    }
    beats_copy = all(
        per_seed[str(s)]["learned_stdlib_rule_repair"]["faulty_excl_missing_step"]["equivalent"]
        > per_seed[str(s)]["copy_input"]["faulty_excl_missing_step"]["equivalent"]
        for s in seeds
    )
    seed0 = per_seed[str(seeds[0])]
    criteria = {
        "success_threshold_equivalent_excl_missing": 0.5,
        "kill_threshold_gold_loc_equivalent_excl_missing": 0.4,
        "seed0_learned_equivalent_excl_missing": seed0["learned_stdlib_rule_repair"][
            "faulty_excl_missing_step"
        ]["equivalent_rate"],
        "seed0_gold_loc_equivalent_excl_missing": seed0["gold_loc_rule_repair"][
            "faulty_excl_missing_step"
        ]["equivalent_rate"],
        "learned_beats_copy_every_seed": beats_copy,
    }
    criteria["success"] = bool(
        criteria["seed0_learned_equivalent_excl_missing"] >= 0.5 and beats_copy
    )
    criteria["kill"] = bool(criteria["seed0_gold_loc_equivalent_excl_missing"] < 0.4)
    return {
        "benchmark": "localize_then_repair",
        "temperature_mode": temperature_mode,
        "split": "test",
        "test_protocol_count": 12,
        "train_protocol_count": 8,
        "seeds": seeds,
        "repair_score_definition": (
            "2 = dependency-equivalent to correct_steps; 1 = injected fault undone but another "
            "field or step drifts; 0 = otherwise (missing repair counts as 0)"
        ),
        "per_seed": per_seed,
        "seed_mean": summary,
        "criteria": criteria,
        "wrong_temperature_prior_selection": temperature_prior_selection(
            all_protocols, seeds, temperature_mode
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--temperature-mode", choices=TEMPERATURE_MODES, default=DEFAULT_TEMPERATURE_MODE
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.output is None:
        suffix = "" if args.temperature_mode == DEFAULT_TEMPERATURE_MODE else "_shift"
        args.output = REPO_ROOT / "benchmarks" / "results" / f"repair_eval{suffix}.json"
    result = run(list(args.seeds), args.temperature_mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    seed0 = result["per_seed"][str(args.seeds[0])]
    for arm in ARMS:
        g = seed0[arm]["faulty_excl_missing_step"]
        a = seed0[arm]["all"]
        print(
            f"{arm:28s} seed{args.seeds[0]} all: equiv {a['equivalent']}/{a['total']} "
            f"score {a['mean_repair_score']:.3f} | faulty excl missing: "
            f"equiv {g['equivalent']}/{g['total']} ({g['equivalent_rate']:.1%})"
        )
    print(json.dumps(result["criteria"], indent=2))
    print(json.dumps(result["wrong_temperature_prior_selection"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
