"""Tests for the dilution_direction_invert assay family and family-aware verifier (#47)."""

from __future__ import annotations

from pathlib import Path

from twinstep.assay_families import (
    DILUTION_INVERT_LABEL,
    family_detection_metrics,
    find_serial_dilution_chains,
    generate_dilution_invert_twins,
    inject_dilution_direction_invert,
    train_family_verifier,
    transfer_mix_mismatches,
)
from twinstep.injectors import generate_dataset
from twinstep.schema import load_protocol, steps_from_list
from twinstep.splits import assign_protocol_split

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _all_protocols():  # type: ignore[no-untyped-def]
    return [load_protocol(p) for p in sorted(EXAMPLES.glob("*.json"))]


def test_chain_detection_on_bundled_protocols() -> None:
    chains = {
        p.protocol_id: find_serial_dilution_chains(p.steps)
        for p in _all_protocols()
        if find_serial_dilution_chains(p.steps)
    }
    assert chains == {
        "dilution_series": [[6, 8, 10]],
        "ic50_384well_serial_dilution": [[6, 8, 10]],
        "picogreen_dna_quant": [[5, 7]],
    }


def test_inversion_keeps_volumes_and_validates() -> None:
    proto = load_protocol(EXAMPLES / "ic50_384well_serial_dilution.json")
    twin = inject_dilution_direction_invert(proto, [6, 8]).to_dict()
    steps_from_list(twin["corrupted_steps"])  # still schema-valid
    for i in (6, 8):
        c, x = twin["correct_steps"][i], twin["corrupted_steps"][i]
        assert (x["source"], x["dest"]) == (c["dest"], c["source"])
        assert x["volume"] == c["volume"] and x["unit"] == c["unit"]
    assert twin["label"] == DILUTION_INVERT_LABEL and twin["step_index"] == 6
    assert transfer_mix_mismatches(twin["corrupted_steps"]) == [6, 8]
    assert transfer_mix_mismatches(twin["correct_steps"]) == []


def test_enumeration_is_deduplicated_tagged_and_split_isolated() -> None:
    protos = _all_protocols()
    test = generate_dilution_invert_twins(protos, split="test", seeds=[0, 1, 2])
    train = generate_dilution_invert_twins(protos, split="train", seeds=[0])
    assert len(test) == 9 and len(train) == 6
    assert len({r["id"] for r in test}) == 9
    assert all(r["assay_family"] == "serial_dilution" for r in test + train)
    assert {assign_protocol_split(r["protocol_id"]) for r in test} == {"test"}
    assert {r["protocol_id"] for r in train} == {"dilution_series"}


def test_family_verifier_trains_on_train_only_and_metrics() -> None:
    protos = _all_protocols()
    pool = generate_dataset(protos, n_twins=6, seed=0, n_ordering=0, split="train")
    fam = generate_dilution_invert_twins(protos, split="train")
    ver = train_family_verifier(pool + fam, lineage_feature=True, epochs=40)
    assert DILUTION_INVERT_LABEL in ver.labels
    test_fam = generate_dilution_invert_twins(protos, split="test")
    clean = [
        r for r in generate_dataset(protos, n_twins=0, seed=0, split="test") if r.get("label")
    ]
    fp = [ver.predict_record(r) for r in test_fam]
    cp = [ver.predict_record(r) for r in clean]
    m = family_detection_metrics(test_fam, clean, fp, cp)
    assert m["family_total"] == 9 and m["clean_total"] == 12
    assert 0.0 <= m["balanced_detection"] <= 1.0
    try:
        train_family_verifier(generate_dataset(protos, n_twins=1, seed=0, split="test"))
    except ValueError as exc:
        assert "non-train" in str(exc)
    else:
        raise AssertionError("expected leakage refusal")


def test_family_metrics_held_out_label_space() -> None:
    fam = [{"label": DILUTION_INVERT_LABEL, "step_index": 3, "original_value": {"indices": [3, 5]}}]
    clean = [{"label": "clean"}]
    m = family_detection_metrics(
        fam, clean, [{"label": "swap_order", "step_index": 5}], [{"label": "clean"}]
    )
    assert m["exact_label_correct"] == 0 and m["detected"] == 1
    assert m["step_index_in_reversed"] == 1
    assert m["balanced_detection"] == 1.0 and m["balanced_exact"] == 0.0
