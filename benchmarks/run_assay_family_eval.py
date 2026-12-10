"""Held-out vs. train-included evaluation of the ``dilution_direction_invert`` family (#47).

Family twins are enumerated exhaustively (every contiguous sub-chain of every serial-dilution
cascade) on the 12 held-out ``test`` protocols and scored together with the 12 ``test`` clean
records. Arms:

- ``rule_baseline``: stateless rule checker (label space lacks the family).
- ``learned_stdlib_heldout``: README ``learned_stdlib`` trained on the 8 ``train`` protocols.
- ``family_retrain``: same features, family twins from ``train`` protocols added to training
  (oversampled to the mean class count).
- ``family_retrain_lineage``: as above plus one transfer-then-mix lineage feature.

Writes ``benchmarks/results/assay_family_eval.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from run_repair_eval import build_train_pool  # noqa: E402

from twinstep.assay_families import (  # noqa: E402
    family_detection_metrics,
    generate_dilution_invert_twins,
    train_family_verifier,
)
from twinstep.baseline import predict_record  # noqa: E402
from twinstep.evaluate import evaluate_records  # noqa: E402
from twinstep.injectors import generate_dataset  # noqa: E402
from twinstep.learned_verifier import train_learned_verifier  # noqa: E402
from twinstep.schema import load_protocol  # noqa: E402

GENERIC_BALANCED_BASELINE = 0.868


def run(seeds: list[int]) -> dict[str, Any]:
    all_protocols = [load_protocol(p) for p in sorted((REPO_ROOT / "examples").glob("*.json"))]
    train_pool = build_train_pool(all_protocols)
    train_family = generate_dilution_invert_twins(all_protocols, split="train", seeds=seeds)
    test_family = generate_dilution_invert_twins(all_protocols, split="test", seeds=seeds)
    generic_test = generate_dataset(all_protocols, n_twins=5, seed=0, split="test")
    test_clean = [r for r in generic_test if r.get("label") == "clean"]

    learned = train_learned_verifier(train_pool, backend="stdlib", seed=0)
    retrain = train_family_verifier(train_pool + train_family, seed=0)
    retrain_lineage = train_family_verifier(
        train_pool + train_family, lineage_feature=True, seed=0
    )
    predictors: dict[str, Any] = {
        "rule_baseline": predict_record,
        "learned_stdlib_heldout": learned.predict_record,
        "family_retrain": retrain.predict_record,
        "family_retrain_lineage": retrain_lineage.predict_record,
    }

    arms: dict[str, Any] = {}
    generic_ed = [r for r in generic_test if r["task"] == "error_detection"]
    for name, fn in predictors.items():
        fam_preds = [fn(r) for r in test_family]
        clean_preds = [fn(r) for r in test_clean]
        arm = family_detection_metrics(test_family, test_clean, fam_preds, clean_preds)
        gm = evaluate_records(generic_ed, [fn(r) for r in generic_ed])["error_detection"]
        arm["generic_test_seed0"] = {
            "ed_correct": gm["correct"],
            "ed_total": gm["total"],
            "balanced_accuracy": round(gm["balanced_accuracy"], 4),
            "step_index_correct": gm["step_index_correct"],
            "step_index_total": gm["step_index_total"],
        }
        arms[name] = arm

    held = arms["learned_stdlib_heldout"]["balanced_exact"]
    rec = arms["family_retrain"]["balanced_exact"]
    drop = GENERIC_BALANCED_BASELINE - held
    return {
        "benchmark": "assay_family_dilution_direction_invert",
        "split": "test",
        "seeds": seeds,
        "train_family_twins": len(train_family),
        "test_family_twins": len(test_family),
        "test_family_protocols": sorted({r["protocol_id"] for r in test_family}),
        "train_family_protocols": sorted({r["protocol_id"] for r in train_family}),
        "test_clean_records": len(test_clean),
        "arms": arms,
        "criteria": {
            "generic_balanced_baseline": GENERIC_BALANCED_BASELINE,
            "heldout_balanced_exact": held,
            "retrain_balanced_exact": rec,
            "drop_points": round(100 * drop, 1),
            "recovered_points": round(100 * (rec - held), 1),
            "success": bool(drop >= 0.15 and (rec - held) >= drop / 2),
            # Kill: existing features already flag the family (label-agnostic detection).
            "kill_on_detection": bool(
                arms["learned_stdlib_heldout"]["balanced_detection"]
                >= GENERIC_BALANCED_BASELINE - 0.05
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "assay_family_eval.json",
    )
    args = parser.parse_args(argv)
    result = run(list(args.seeds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"family twins: train {result['train_family_twins']} | test {result['test_family_twins']}"
    )
    for name, arm in result["arms"].items():
        g = arm["generic_test_seed0"]
        print(
            f"{name:24s} exact {arm['exact_label_correct']}/{arm['family_total']} "
            f"| detected {arm['detected']}/{arm['family_total']} "
            f"| clean {arm['clean_correct']}/{arm['clean_total']} "
            f"| bal_exact {arm['balanced_exact']:.1%} bal_detect {arm['balanced_detection']:.1%} "
            f"| step {arm['step_index_in_reversed']}/{arm['family_total']} "
            f"| generic ED {g['ed_correct']}/{g['ed_total']} bal {g['balanced_accuracy']:.1%}"
        )
    print(json.dumps(result["criteria"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
