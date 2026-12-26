"""Tests for the reference-blind rule repair head and repair_score (issue #46)."""

from __future__ import annotations

import json
from pathlib import Path
import random

from twinstep.injectors import generate_dataset, inject_error
from twinstep.repair import (
    oracle_repair_steps,
    repair_score,
    rule_repair_steps,
    summarize_repairs,
)
from twinstep.schema import load_protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"


def _protocol(name: str):  # type: ignore[no-untyped-def]
    return load_protocol(EXAMPLES / f"{name}.json")


def _twin(name: str, err: str, seed: int = 0) -> dict:  # type: ignore[type-arg]
    return inject_error(_protocol(name), err, random.Random(seed)).to_dict()


def test_copy_input_scores_only_clean_records() -> None:
    proto = _protocol("sandwich_elisa")
    clean = generate_dataset([proto], n_twins=0, seed=0, n_ordering=0)[0]
    assert clean["label"] == "clean"
    assert repair_score(clean, clean["corrupted_steps"]) == 2
    twin = _twin("sandwich_elisa", "wrong_volume")
    assert repair_score(twin, twin["corrupted_steps"]) == 0


def test_oracle_repair_is_always_equivalent() -> None:
    recs = [
        r
        for r in generate_dataset([_protocol("picogreen_dna_quant")], n_twins=6, seed=3)
        if r["task"] == "error_detection"
    ]
    for rec in recs:
        assert repair_score(rec, oracle_repair_steps(rec)) == 2, rec["label"]


def test_rule_repair_inverts_unit_and_volume_with_gold_localization() -> None:
    for err in ("wrong_unit", "wrong_volume"):
        twin = _twin("cell_viability_luminescent", err)
        rep = rule_repair_steps(twin["corrupted_steps"], err, twin["step_index"])
        assert rep is not None
        assert repair_score(twin, rep) == 2


def test_rule_repair_swap_order_uses_dag_reordering() -> None:
    twin = _twin("dilution_series", "swap_order", seed=1)
    rep = rule_repair_steps(twin["corrupted_steps"], "swap_order", twin["step_index"])
    assert rep is not None and len(rep) == len(twin["correct_steps"])
    assert repair_score(twin, rep) == 2


def test_missing_step_emits_no_repair_and_bad_index_is_safe() -> None:
    twin = _twin("wash_and_read", "missing_step")
    assert rule_repair_steps(twin["corrupted_steps"], "missing_step", twin["step_index"]) is None
    assert rule_repair_steps(twin["corrupted_steps"], "wrong_volume", 999) is None


def test_repair_score_partial_credit_for_secondary_drift() -> None:
    twin = _twin("sandwich_elisa", "wrong_temperature")
    rep = oracle_repair_steps(twin)
    assert rep is not None
    drifted = [dict(s) for s in rep]
    other = next(i for i, s in enumerate(drifted) if s["type"] == "transfer")
    drifted[other]["volume"] = drifted[other]["volume"] * 2
    assert repair_score(twin, drifted) == 1
    assert repair_score(twin, "not a list") == 0


def test_summarize_repairs_groups_and_counts() -> None:
    recs = [
        r
        for r in generate_dataset([_protocol("sandwich_elisa")], n_twins=6, seed=0)
        if r["task"] == "error_detection"
    ]
    summary = summarize_repairs(recs, [r["corrupted_steps"] for r in recs])
    assert summary["all"]["total"] == len(recs)
    assert summary["all"]["equivalent"] == 1  # only the clean record
    assert summary["faulty"]["equivalent"] == 0


def test_committed_repair_results_match_seed0_rerun() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    from run_repair_eval import run

    committed = json.loads(
        (REPO_ROOT / "benchmarks" / "results" / "repair_eval.json").read_text(encoding="utf-8")
    )
    fresh = run([0])
    assert fresh["per_seed"]["0"] == committed["per_seed"]["0"]
    loc = fresh["per_seed"]["0"]["learned_stdlib_localization"]
    # Default canonical-grid wrong_temperature injector (#52).
    assert (loc["ed_correct"], loc["step_index_correct"]) == (56, 43)
    assert fresh["per_seed"]["0"]["copy_input"]["all"]["equivalent"] == 12
