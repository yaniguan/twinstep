"""Stdlib-only unit tests for `twinstep.world_model_jepa` (`TwinJEPA` & patch CEM planner)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from twinstep.world_model_jepa import (
    D_PATCH_ACTION,
    D_TWIN_STATE,
    TrainOnlyTwinScaler,
    TwinJEPA,
    TwinJEPASpec,
    build_twin_world_model_dataset,
    evaluate_twin_world_model,
    load_bioprobench_eval_transitions,
    verify_zero_protocol_leakage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_spec_lineage_leakage_and_bioprobench_license_guards() -> None:
    spec = TwinJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 32  # type: ignore[misc]

    transitions, ext_eval = build_twin_world_model_dataset(seed=0)
    assert len(transitions) >= 80
    assert len(ext_eval["bioprobench_err"]) >= 5
    assert len(ext_eval["bioprobench_ord"]) >= 3
    verify_zero_protocol_leakage(transitions)

    # Cross-split lineage overlap must fail closed
    leaked = list(transitions[:4]) + [replace(transitions[0], split="test")]
    with pytest.raises(ValueError, match="lineage leakage"):
        verify_zero_protocol_leakage(leaked)

    # BioProBench (CC-BY-NC-4.0, eval_only=True) entering train must raise PermissionError
    bpb_train = list(transitions[:2]) + [replace(ext_eval["bioprobench_err"][0], split="train")]
    with pytest.raises(PermissionError, match="BioProBench"):
        verify_zero_protocol_leakage(bpb_train)

    # Scaler must refuse non-train rows
    scaler = TrainOnlyTwinScaler()
    s_rows = [[1.0] * D_TWIN_STATE for _ in range(5)]
    a_rows = [[0.5] * D_PATCH_ACTION for _ in range(5)]
    with pytest.raises(ValueError, match="refuses non-train"):
        scaler.fit(s_rows, a_rows, ["train", "train", "train", "calib", "test"])


def test_source_metatoken_zeroed_at_inference_and_stdlib_fallback(tmp_path: Path) -> None:
    # Verify deterministic fallback when BioProBench directory does not exist (CI stdlib job)
    err_fb, ord_fb = load_bioprobench_eval_transitions(bioprobench_dir=tmp_path / "absent")
    assert len(err_fb) >= 8
    assert len(ord_fb) >= 4

    transitions, _ = build_twin_world_model_dataset(bioprobench_dir=tmp_path / "absent", seed=2)
    model = TwinJEPA(TwinJEPASpec(d_model=16, epochs=12), seed=2)
    meta = model.fit(transitions)
    assert meta["conformal_q_radius"] > 0.0

    sample_state = transitions[0].buggy_state
    z_src0 = model.encode_state(sample_state, source_id=0, inference_zero_metatoken=False)
    z_src1 = model.encode_state(sample_state, source_id=1, inference_zero_metatoken=False)
    assert max(abs(a - b) for a, b in zip(z_src0, z_src1, strict=True)) > 1e-4

    z_inf0 = model.encode_state(sample_state, source_id=0, inference_zero_metatoken=True)
    z_inf2 = model.encode_state(sample_state, source_id=2, inference_zero_metatoken=True)
    for v0, v2 in zip(z_inf0, z_inf2, strict=True):
        assert abs(v0 - v2) < 1e-12

    # Verify VICReg mode also trains cleanly in 100% pure stdlib
    vic_model = TwinJEPA(TwinJEPASpec(d_model=16, epochs=8, reg_mode="vicreg"), seed=2)
    vic_meta = vic_model.fit(transitions)
    assert vic_meta["final_train_loss"] >= 0.0


def test_twin_jepa_dual_null_controls_patch_planner_and_bioprobench_eval() -> None:
    transitions, ext_eval = build_twin_world_model_dataset(seed=5)
    spec = TwinJEPASpec(
        d_model=16,
        epochs=14,
        sigreg_slices=14,
        cem_candidates=20,
        cem_iters=2,
    )
    report = evaluate_twin_world_model(transitions, external_eval=ext_eval, spec=spec, seed=5)
    assert report["zero_protocol_leakage"] is True

    arms = report["arms"]
    dumb = arms["dumb_persistence"]
    jepa = arms["twin_jepa_sigreg_shielded"]

    # Non-collapsed representation & multi-step revision unroll fidelity
    assert jepa["erank"] > 2.5
    assert jepa["probe_mae"] <= dumb["probe_mae"]
    assert jepa["rollout_1step_cosine"] > 0.65
    assert jepa["rollout_2step_compound_cosine"] > 0.50

    # Counterfactual fault-injection Sliced-W2 divergence beats Dual Null Controls
    assert jepa["counterfactual_w2_active"] > 2.5 * jepa["counterfactual_w2_inert_null"]
    assert jepa["counterfactual_w2_active"] > 2.0 * jepa["counterfactual_w2_random_null"]
    assert jepa["counterfactual_snr"] > 2.5

    # Reference-blind Fault-Recovery Intent-to-Patch-Action CEM planner + DAG shield
    assert jepa["mean_repair_score_0_to_2"] > dumb["mean_repair_score_0_to_2"] + 0.40
    assert jepa["exact_repair_rate"] > dumb["exact_repair_rate"] + 0.20
    assert jepa["post_patch_dag_violation_rate"] == 0.0

    # Zero-shot BioProBench ERR & ORD recovery
    bpb = jepa["bioprobench_zero_shot"]
    assert bpb["bioprobench_err"]["latent_repair_cosine"] > 0.55
    assert bpb["bioprobench_err"]["exact_recovery_rate"] >= 0.50
    assert bpb["bioprobench_ord"]["exact_recovery_rate"] >= 0.50
