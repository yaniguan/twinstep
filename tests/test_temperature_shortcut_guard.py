"""Guard against the off-grid wrong_temperature detection shortcut (issue #52)."""

from __future__ import annotations

import json
from pathlib import Path

from twinstep.injectors import generate_dataset
from twinstep.schema import load_protocol
from twinstep.temperature_prior import off_grid_shortcut_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

# The shortcut may recall at most this share of wrong_temperature twins under the default mode.
MAX_SHORTCUT_RECALL = 0.30


def _heldout_records(temperature_mode: str) -> list[dict]:
    protocols = [load_protocol(p) for p in sorted(EXAMPLES_DIR.glob("*.json"))]
    records: list[dict] = []
    for seed in range(20):
        records.extend(
            generate_dataset(
                protocols, n_twins=5, seed=seed, split="test", temperature_mode=temperature_mode
            )
        )
    return records


def test_off_grid_rule_does_not_detect_canonical_wrong_temperature() -> None:
    metrics = off_grid_shortcut_metrics(_heldout_records("canonical"))
    assert metrics["wrong_temperature_total"] > 0
    assert metrics["wrong_temperature_recall"] <= MAX_SHORTCUT_RECALL
    assert metrics["false_positives"] == 0
    assert metrics["precision"] == 1.0


def test_off_grid_rule_still_detects_legacy_shift_wrong_temperature() -> None:
    # The legacy mode keeps the artefact, which is why it is no longer the default.
    metrics = off_grid_shortcut_metrics(_heldout_records("shift"))
    assert metrics["wrong_temperature_recall"] >= 0.80
    assert metrics["false_positives"] == 0


def test_committed_frontier_results_record_the_shortcut_check() -> None:
    canonical = json.loads((RESULTS_DIR / "frontier_eval_2026.json").read_text(encoding="utf-8"))
    shift = json.loads((RESULTS_DIR / "frontier_eval_2026_shift.json").read_text(encoding="utf-8"))
    assert canonical["temperature_mode"] == "canonical"
    assert shift["temperature_mode"] == "shift"
    c = canonical["heldout_test_split"]["seeds_0_to_19_off_grid_temperature_shortcut"]
    s = shift["heldout_test_split"]["seeds_0_to_19_off_grid_temperature_shortcut"]
    live_c = off_grid_shortcut_metrics(_heldout_records("canonical"))
    live_s = off_grid_shortcut_metrics(_heldout_records("shift"))
    assert c == live_c
    assert s == live_s
    assert c["wrong_temperature_recall"] <= MAX_SHORTCUT_RECALL


def test_canonical_wrong_temperature_values_stay_on_the_grid() -> None:
    from twinstep.schema import CANONICAL_TEMPERATURES_C

    grid = {float(t) for t in CANONICAL_TEMPERATURES_C}
    temps = []
    for rec in _heldout_records("canonical"):
        if rec.get("label") != "wrong_temperature":
            continue
        idx = rec["step_index"]
        temps.append(float(rec["corrupted_steps"][idx]["temperature"]))
    assert temps
    assert all(t in grid for t in temps)
