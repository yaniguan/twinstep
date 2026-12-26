"""Tests for post-training data, verifiable reward, and policy scoring (issue #48)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import pytest

from twinstep.baseline import predict_record
from twinstep.posttrain import (
    VerifierPolicy,
    assert_training_sources,
    bootstrap_ci,
    build_posttrain_data,
    grpo_group_advantages,
    score_policy,
    trained_verifier_verdict,
    verifiable_reward,
)
from twinstep.schema import load_protocol
from twinstep.splits import assign_protocol_split

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def data() -> dict:  # type: ignore[type-arg]
    protos = [load_protocol(p) for p in sorted((REPO_ROOT / "examples").glob("*.json"))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_posttrain_data(protos, train_seeds=[0], train_n_twins=4)


def test_splits_are_isolated_and_test_matches_readme_size(data: dict) -> None:  # type: ignore[type-arg]
    for name in ("sft_train", "rlvr_train"):
        assert {assign_protocol_split(r["protocol_id"]) for r in data[name]} == {"train"}
    assert {assign_protocol_split(r["protocol_id"]) for r in data["rlvr_val"]} == {"val"}
    assert {assign_protocol_split(r["protocol_id"]) for r in data["rlvr_test"]} == {"test"}
    assert len(data["rlvr_test"]) == 72
    assert all(r["task"] == "multi_error_detection" for r in data["rlvr_test_k2"])
    assert data["sft_train"][0]["format"] == "sft"


def test_eval_only_corpora_and_non_train_are_refused() -> None:
    with pytest.raises(ValueError, match="eval-only"):
        assert_training_sources([{"id": "x", "source": "BioProBench", "split": "train"}])
    with pytest.raises(ValueError, match="split"):
        assert_training_sources([{"id": "y", "protocol_id": "sandwich_elisa"}])
    assert_training_sources([{"id": "z", "protocol_id": "dilution_series"}])


def test_verifiable_reward_components(data: dict) -> None:  # type: ignore[type-arg]
    rec = next(r for r in data["rlvr_test"] if r["ground_truth"]["label"] == "wrong_unit")
    gt = rec["ground_truth"]
    perfect = {
        "label": gt["label"],
        "step_index": gt["step_index"],
        "repaired_steps": gt["correct_steps"],
    }
    assert verifiable_reward(gt, json.dumps(perfect))["total"] == 3.0
    assert verifiable_reward(gt, "```json\n" + json.dumps(perfect) + "\n```")["total"] == 3.0
    wrong_idx = dict(perfect, step_index=-1, repaired_steps=rec["corrupted_steps"])
    r = verifiable_reward(gt, wrong_idx)
    assert (r["label"], r["step_index"], r["repair"]) == (1.0, 0.0, 0.0)
    assert verifiable_reward(gt, "not json")["total"] == 0.0

    clean = next(r for r in data["rlvr_test"] if r["ground_truth"]["label"] == "clean")
    fp = verifiable_reward(
        clean["ground_truth"], {"label": "swap_order"}, clean_false_positive_penalty=1.5
    )
    assert fp["total"] == -1.5


def test_reference_policy_scoring_and_verdict(data: dict) -> None:  # type: ignore[type-arg]
    res = score_policy(VerifierPolicy(predict_record), data["rlvr_test"])
    # Default canonical-grid wrong_temperature injector (#52).
    assert (res["ed_correct"], res["ed_total"]) == (32, 72)
    assert (res["step_index_correct"], res["step_index_total"]) == (20, 60)
    lo, hi = res["ed_ci95"]
    assert lo <= res["ed_accuracy"] <= hi
    assert trained_verifier_verdict([res])["verdict"] == "insufficient_seeds"
    assert trained_verifier_verdict([res] * 3)["verdict"] == "no_win"
    win = dict(res, ed_accuracy=0.9, step_index_accuracy=0.80, balanced_accuracy=0.85)
    assert trained_verifier_verdict([win] * 3, baseline_balanced=0.75)["verdict"] == "success"
    mixed = dict(res, ed_accuracy=0.40, step_index_accuracy=0.75)
    assert trained_verifier_verdict([mixed] * 3)["verdict"] == "no_win"
    tiny_gain = dict(res, ed_accuracy=59 / 72, step_index_accuracy=0.70)
    assert trained_verifier_verdict([tiny_gain] * 3)["verdict"] == "no_win"
    always_err = dict(res, ed_accuracy=0.85, step_index_accuracy=0.78, balanced_accuracy=0.0)
    assert trained_verifier_verdict([always_err] * 3, baseline_balanced=0.70)["verdict"] == "no_win"
    tie = dict(res, ed_accuracy=0.80, step_index_accuracy=0.72)
    assert trained_verifier_verdict([tie] * 3)["verdict"] == "kill"


def test_grpo_advantages_and_bootstrap() -> None:
    adv = grpo_group_advantages([0.0, 1.0, 2.0, 3.0])
    assert abs(sum(adv)) < 1e-9 and adv[0] < 0 < adv[-1]
    assert grpo_group_advantages([1.0, 1.0]) == [0.0, 0.0]
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_script_export_and_grpo_reward(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import train_rlvr_verifier as script

    cfg = script.load_config(script.DEFAULT_CONFIG)
    cfg["data"]["train_seeds"] = [0]
    cfg["data"]["train_n_twins"] = 2
    counts = script.stage_export(cfg, tmp_path)
    assert counts["rlvr_test"] == 72 and (tmp_path / "sft_train.jsonl").exists()
    first = json.loads((tmp_path / "rlvr_test.jsonl").read_text().splitlines()[0])
    gt = first["ground_truth"]
    reward = script.make_grpo_reward(0.0)
    comp = json.dumps({"label": gt["label"], "step_index": gt["step_index"]})
    assert reward([first["prompt"]], [comp], [json.dumps(gt)]) == [2.0]
    chat = [[{"role": "assistant", "content": comp}]]
    assert reward([first["prompt"]], chat, [json.dumps(gt)]) == [2.0]


def test_verifiable_reward_compound_fault_k2(data: dict) -> None:  # type: ignore[type-arg]
    """Issue #50: oracle on rlvr_test_k2 gets max reward; literal None gets 0 for label/indices."""
    k2 = data["rlvr_test_k2"]
    assert len(k2) == 60
    for rec in k2:
        gt = rec["ground_truth"]
        oracle = {
            "labels": gt["labels"],
            "step_indices": gt["step_indices"],
            "repaired_steps": gt["correct_steps"],
        }
        r_oracle = verifiable_reward(gt, oracle)
        assert r_oracle["label"] == 1.0
        assert r_oracle["step_index"] == 1.0
        assert r_oracle["repair"] == 1.0
        assert r_oracle["total"] == 3.0

        degenerate = {"label": "None", "repaired_steps": rec.get("corrupted_steps", [])}
        r_deg = verifiable_reward(gt, degenerate)
        assert r_deg["label"] == 0.0
        assert r_deg["step_index"] == 0.0

    single_gt = {"label": "wrong_temperature", "step_index": 1}
    assert (
        verifiable_reward(single_gt, {"label": "wrong_temperature", "step_index": True})[
            "step_index"
        ]
        == 0.0
    )
    assert (
        verifiable_reward(single_gt, {"label": "wrong_temperature", "step_index": 1.0})[
            "step_index"
        ]
        == 0.0
    )
    assert (
        verifiable_reward(single_gt, {"label": "wrong_temperature", "step_index": 1})[
            "step_index"
        ]
        == 1.0
    )
