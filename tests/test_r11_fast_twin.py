"""Round 11 unit tests for FastProtocolTwinVerifier and ProtocolSequenceTransformerVerifier."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import pytest

from twinstep import (
    FastProtocolTwinVerifier,
    ProtocolSequenceTransformerVerifier,
    predict_record,
    predict_records_batch,
)
from twinstep.baseline import predict_error, predict_multi_errors, predict_order
from twinstep.dependencies import find_dependencies, find_order_violations
import twinstep.fast_twin as fast_twin_mod
from twinstep.injectors import generate_dataset, inject_k_errors, make_ordering_record
from twinstep.schema import (
    IncubateStep,
    MixStep,
    ReadStep,
    TransferStep,
    WashStep,
    load_protocol,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_fast_protocol_twin_compiler_integer_slot_indexing() -> None:
    steps = [
        TransferStep("reservoir:coat_ab", "Plate2:a01", 100.0, "uL"),
        TransferStep("reservoir:coat_ab", "Plate2:B02", 100.0, "uL"),
        IncubateStep(temperature=37.0, time=30.0, time_unit="min", plate="plate2"),
        WashStep(plate="plate2", volume=300.0, cycles=3, unit="uL"),
        TransferStep("stock:tmb_substrate", "A1", 100.0, "uL"),
        TransferStep("stock:stop_h2so4", "A1", 50.0, "uL"),
        MixStep(well="plate2:A1", volume=80.0, cycles=5, unit="uL"),
        ReadStep(plate="plate2", mode="absorbance", wavelength=450),
    ]
    verifier = FastProtocolTwinVerifier()
    cp = verifier.compile_protocol(steps)

    # Bare well 'A1' binds to unique explicit plate 'plate2' -> 'plate2:A1' (well slot 0)
    assert cp.default_plate == "plate2"
    assert list(cp.plate_names) == ["plate2"]
    assert list(cp.well_names) == ["plate2:A1", "plate2:B2"]
    assert list(cp.reagent_names) == [
        "reservoir:coat_ab",
        "stock:tmb_substrate",
        "stock:stop_h2so4",
    ]
    # Stage barriers at incubate (idx 2), whole-plate wash (idx 3), and read (idx 7)
    assert list(cp.stage_ids) == [0, 0, 0, 1, 2, 2, 2, 2]
    assert cp.plate_well_masks[0] == 0b11

    verdict = verifier.verify_protocol(steps)
    assert verdict == predict_error(steps, use_fastpath=False)
    assert verdict["label"] == "clean"


def test_fast_twin_100_percent_exact_parity_across_twins_saboteurs_and_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocols = [load_protocol(p) for p in sorted(EXAMPLES_DIR.glob("*.json"))]
    records = generate_dataset(
        protocols,
        n_twins=8,
        seed=7,
        n_clean=1,
        n_ordering=3,
        include_saboteurs=True,
    )
    rng = random.Random(19)
    for proto in protocols:
        records.append(inject_k_errors(proto, k=2, rng=rng).to_dict())
        records.append(inject_k_errors(proto, k=3, rng=rng).to_dict())

    # Include malformed schema step dictionaries and custom edge cases
    malformed_cases: list[list[Any]] = [
        [
            {"type": "transfer", "source": "reservoir:a", "dest": "plate1:A1", "volume": 0},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {
                "type": "transfer",
                "source": "reservoir:a",
                "dest": "plate1:A1",
                "volume": 50,
                "unit": "L",
            },
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "transfer", "source": "A1", "dest": "plate1:a01", "volume": 50, "unit": "uL"},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "incubate", "plate": "plate1", "temperature": -300, "time": 10},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {
                "type": "incubate",
                "plate": "plate1",
                "temperature": 37,
                "time": 10,
                "time_unit": "hours",
            },
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "wash", "well": "reservoir:bad", "volume": 200, "cycles": 2, "unit": "uL"},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": None},
        ],
        [
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 2500},
        ],
    ]
    for idx, bad_steps in enumerate(malformed_cases):
        records.append(
            {
                "id": f"malformed:{idx}",
                "protocol_id": f"malformed_p{idx}",
                "task": "error_detection",
                "corrupted_steps": bad_steps,
            }
        )
        records.append(
            {
                "id": f"malformed_multi:{idx}",
                "protocol_id": f"malformed_p{idx}",
                "task": "multi_error_detection",
                "corrupted_steps": bad_steps,
            }
        )

    verifier = FastProtocolTwinVerifier()
    ref_preds = [predict_record(r, use_fastpath=False) for r in records]
    fast_preds = verifier.verify_batch(records)
    batch_helper_preds = predict_records_batch(records, use_fastpath=True)
    assert fast_preds == ref_preds
    assert batch_helper_preds == ref_preds

    # Verify custom max_incubate_min parity
    custom_steps = [
        {"type": "transfer", "source": "reservoir:buf", "dest": "plate1:A1", "volume": 100},
        {"type": "incubate", "plate": "plate1", "temperature": 37, "time": 240, "time_unit": "min"},
        {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
    ]
    assert verifier.verify_protocol(custom_steps, max_incubate_min=180.0) == predict_error(
        custom_steps, max_incubate_min=180.0, use_fastpath=False
    )
    assert verifier.verify_multi_errors(
        custom_steps, max_incubate_min=180.0
    ) == predict_multi_errors(custom_steps, max_incubate_min=180.0, use_fastpath=False)

    # Verify stdlib-only execution when torch is absent
    monkeypatch.setattr(fast_twin_mod, "torch", None)
    stdlib_verifier = FastProtocolTwinVerifier(use_vectorized_tensor_bounds=True)
    assert stdlib_verifier.verify_batch(records[:60]) == ref_preds[:60]


def test_fast_dependencies_and_order_violations_parity() -> None:
    rng = random.Random(101)
    for path in sorted(EXAMPLES_DIR.glob("*.json")):
        proto = load_protocol(path)
        assert find_order_violations(proto.steps, use_fastpath=True) == find_order_violations(
            proto.steps, use_fastpath=False
        )
        deps = find_dependencies(proto.steps)
        assert all(u < v for u, v in deps)

        steps_list = list(proto.steps)
        if len(steps_list) >= 3:
            for _ in range(4):
                mut = list(steps_list)
                i, j = rng.sample(range(len(mut)), 2)
                mut[i], mut[j] = mut[j], mut[i]
                assert find_order_violations(mut, use_fastpath=True) == find_order_violations(
                    mut, use_fastpath=False
                )
                assert find_order_violations(
                    mut, include_uninitialized=True, use_fastpath=True
                ) == find_order_violations(mut, include_uninitialized=True, use_fastpath=False)

        rec = make_ordering_record(proto, rng)
        assert predict_order(rec.shuffled_steps, use_fastpath=True) == predict_order(
            rec.shuffled_steps, use_fastpath=False
        )


def test_sdpa_dynamic_length_sorted_neural_verifier_parity_and_leakage_guard() -> None:
    torch = pytest.importorskip("torch")
    from twinstep.neural_packing_study import (
        DEFAULT_VOCAB,
        PACKING_ARMS,
        ProtocolSequenceTransformer,
        _compute_masked_relational_context,
        build_all_study_suites,
        build_epoch_batches,
        serialize_protocol_record,
        train_neural_verifier,
    )

    suites = build_all_study_suites(
        EXAMPLES_DIR, REPO_ROOT / "data" / "open_protocols", train_seeds=(0,)
    )
    s1 = suites["structured_multistage"]

    # 1. Verify anchor-compressed relational context matches dense (B, S, S) across all 6 arms
    ser_sample = [serialize_protocol_record(r, max_seq_len=512) for r in s1.test_records[:24]]
    for arm in PACKING_ARMS:
        batches = build_epoch_batches(ser_sample, arm=arm, batch_size=6, pack_seq_len=512, seed=0)
        for batch in batches:
            cm, bm = batch.build_masks_on_device()
            rel_dense = _compute_masked_relational_context(
                batch, cm, bm, use_anchor_fastpath=False
            )
            rel_fast = _compute_masked_relational_context(batch, cm, bm, use_anchor_fastpath=True)
            assert torch.allclose(rel_fast, rel_dense, atol=1e-6), f"Rel mismatch in arm {arm}"

    # 2. Verify ProtocolSequenceTransformerVerifier logit, verdict, and shuffle-order parity
    torch.manual_seed(11)
    model = ProtocolSequenceTransformer(
        vocab_size=len(DEFAULT_VOCAB),
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=1024,
        dropout=0.0,
        use_sdpa=True,
    )
    train_pids = frozenset(str(r["protocol_id"]) for r in s1.train_records[:8])
    verifier = ProtocolSequenceTransformerVerifier(
        model,
        train_protocol_ids=train_pids,
        batch_size=8,
        pack_seq_len=1024,
    )

    # Zero-leakage check blocks train protocol_id at inference
    with pytest.raises(ValueError, match="Data leakage blocked"):
        verifier.predict_record(s1.train_records[0])

    eval_subset = [*s1.test_records[:32], *s1.ordering_test_records[:8]]
    before_preds = verifier.predict_records(
        eval_subset,
        batch_size=8,
        dynamic_length_sort=False,
        pad_to_global=True,
        use_sdpa=False,
        use_inference_mode=False,
        use_fast_masks=False,
        use_anchor_relational_fastpath=False,
        include_lm=True,
        return_logits=True,
    )
    after_preds = verifier.predict_records(
        eval_subset,
        batch_size=8,
        dynamic_length_sort=True,
        pad_to_global=False,
        use_sdpa=True,
        use_inference_mode=True,
        use_fast_masks=True,
        use_anchor_relational_fastpath=True,
        include_lm=False,
        return_logits=True,
    )

    for b_item, a_item in zip(before_preds, after_preds):
        assert b_item["id"] == a_item["id"]
        assert b_item["task"] == a_item["task"]
        if b_item["task"] == "ordering":
            assert b_item["pred_order"] == a_item["pred_order"]
        else:
            assert b_item["label"] == a_item["label"]
            assert b_item["step_index"] == a_item["step_index"]
            cls_diff = max(
                abs(x - y) for x, y in zip(b_item["cls_logits"], a_item["cls_logits"])
            )
            loc_diff = max(
                abs(x - y) for x, y in zip(b_item["loc_logits"], a_item["loc_logits"])
            )
            assert cls_diff < 1e-5
            assert loc_diff < 1e-5

    # Verify Vectorized PyTorch bounds check in FastProtocolTwinVerifier when torch is installed
    vec_sym = FastProtocolTwinVerifier(use_vectorized_tensor_bounds=True)
    sym_ref = [predict_record(r, use_fastpath=False) for r in s1.test_records[:40]]
    assert vec_sym.verify_batch(s1.test_records[:40]) == sym_ref

    # Smoke-test train_neural_verifier end-to-end
    trained_nv = train_neural_verifier(
        s1.train_records[:32],
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        pack_seq_len=1024,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        seed=0,
    )
    single_out = trained_nv.predict_error_steps(s1.test_records[0]["corrupted_steps"])
    assert single_out["label"] in DEFAULT_VOCAB.stoi or isinstance(single_out["label"], str)


def test_r11_squeeze_benchmark_artifact_recorded_and_valid() -> None:
    artifact_path = REPO_ROOT / "benchmarks" / "results" / "r11_twinstep_squeeze.json"
    assert artifact_path.is_file(), f"Missing benchmark artifact: {artifact_path}"
    data = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert data["schema_version"] == "twinstep-r11-squeeze/v1"
    assert data["round"] == "R11"

    sym = data["symbolic_twin_verifier"]
    assert sym["parity"]["rule_verdict_label_parity_pct"] == 100.0
    assert sym["parity"]["step_index_parity_pct"] == 100.0
    assert sym["parity"]["exact_dict_and_reason_parity_pct"] == 100.0
    assert sym["parity"]["ordering_exact_parity_pct"] == 100.0
    assert (
        sym["error_detection"]["after_fast_twin_precompiled_integer_slots"]["speedup_vs_before"]
        >= 10.0
    )

    neu = data["neural_sequence_verifier"]
    assert neu["parity"]["verdict_and_step_index_parity_pct"] == 100.0
    assert neu["parity"]["max_abs_cls_logit_diff"] < 1e-5
    assert neu["parity"]["max_abs_loc_logit_diff"] < 1e-5
    assert (
        neu["end_to_end_inference"]["after_sdpa_length_sorted_inference_mode"][
            "speedup_vs_unsorted_dynamic"
        ]
        >= 2.5
    )
