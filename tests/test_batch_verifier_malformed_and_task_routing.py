"""Regression tests for malformed rows in the vectorized batch path and neural task routing."""

from __future__ import annotations

from typing import Any

import pytest

from twinstep import FastProtocolTwinVerifier, predict_record
from twinstep.fast_twin import compile_protocol_batch, verify_multi_errors_fast


def _transfer(volume: Any) -> dict[str, Any]:
    return {"type": "transfer", "source": "reservoir:a", "dest": "plate1:A1", "volume": volume}


def _read(wavelength: int = 450) -> dict[str, Any]:
    return {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": wavelength}


def _mixed_records() -> list[dict[str, Any]]:
    steps_list = [
        [_transfer(100), _transfer(0), _read()],
        [_transfer(100), _read()],
        [_transfer(100), _read(10**12)],
        [_transfer(100), {"type": "read", "plate": "plate1"}, _read()],
        [_transfer(100), _transfer(50), _read(2**31)],
        [],
        [_transfer(100), _read(100)],
        [_transfer(-5)],
    ]
    return [
        {"id": i, "task": "error_detection", "corrupted_steps": steps}
        for i, steps in enumerate(steps_list)
    ]


def test_compile_protocol_batch_keeps_buffer_shape_with_malformed_and_huge_wavelength() -> None:
    records = _mixed_records()
    batch = compile_protocol_batch([r["corrupted_steps"] for r in records])
    total = len(records) * batch.max_steps
    for buf in (
        batch.op_codes_buf,
        batch.raw_volumes_buf,
        batch.volumes_ul_buf,
        batch.unit_codes_buf,
        batch.touches_well_buf,
        batch.temperatures_buf,
        batch.times_buf,
        batch.time_units_buf,
        batch.wavelengths_buf,
        batch.stage_ids_buf,
    ):
        assert len(buf) == total


def test_vectorized_batch_parity_with_malformed_and_huge_wavelength() -> None:
    pytest.importorskip("torch")
    records = _mixed_records()
    ref = [predict_record(r, use_fastpath=False) for r in records]

    vec = FastProtocolTwinVerifier(use_vectorized_tensor_bounds=True).verify_batch(records)
    scalar = FastProtocolTwinVerifier(use_vectorized_tensor_bounds=False).verify_batch(records)

    assert vec == ref
    assert scalar == ref
    assert vec[0]["label"] == "wrong_volume"
    assert vec[1]["label"] == "clean"
    assert (vec[2]["label"], vec[2]["step_index"]) == ("wrong_wavelength", 1)
    assert (vec[4]["label"], vec[4]["step_index"]) == ("wrong_wavelength", 2)


def _tiny_neural_verifier() -> Any:
    torch = pytest.importorskip("torch")
    from twinstep.neural_packing_study import (
        DEFAULT_VOCAB,
        ProtocolSequenceTransformer,
        ProtocolSequenceTransformerVerifier,
    )

    torch.manual_seed(0)
    model = ProtocolSequenceTransformer(
        vocab_size=len(DEFAULT_VOCAB),
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=256,
        dropout=0.0,
        use_sdpa=True,
    )
    return ProtocolSequenceTransformerVerifier(model, batch_size=4, pack_seq_len=256)


def test_neural_predict_records_routes_multi_error_detection() -> None:
    verifier = _tiny_neural_verifier()
    steps = [_transfer(0), _transfer(100), _read(5000)]
    records = [
        {"id": "m", "task": "multi_error_detection", "corrupted_steps": steps},
        {"id": "e", "task": "error_detection", "corrupted_steps": [_transfer(100), _read()]},
    ]
    out = verifier.predict_records(records)

    expected = verify_multi_errors_fast(steps)
    assert out[0] == {
        "id": "m",
        "task": "multi_error_detection",
        "protocol_id": None,
        "labels": expected["labels"],
        "step_indices": expected["step_indices"],
        "reasons": expected["reasons"],
    }
    assert out[0] == FastProtocolTwinVerifier().verify_batch(records[:1])[0]
    assert out[1]["task"] == "error_detection"
    assert "label" in out[1]


def test_neural_predict_records_rejects_unknown_task() -> None:
    verifier = _tiny_neural_verifier()
    records = [{"id": 0, "task": "typo_task", "corrupted_steps": [_transfer(100), _read()]}]
    with pytest.raises(ValueError, match="unknown record task: 'typo_task'"):
        verifier.predict_records(records)
    with pytest.raises(ValueError, match="unknown record task: 'typo_task'"):
        verifier.verify_batch(records)
    with pytest.raises(ValueError, match="unknown record task: 'typo_task'"):
        FastProtocolTwinVerifier().verify_batch(records)


@pytest.mark.parametrize(
    "bad_record",
    [
        {"protocol_id": "p_missing", "task": "error_detection"},
        {"protocol_id": "p_test", "task": "error_detection", "split": "test"},
        {"protocol_id": "p_ord", "task": "ordering", "split": "val"},
    ],
)
def test_train_neural_verifier_requires_every_record_in_train_split(
    bad_record: dict[str, Any],
) -> None:
    pytest.importorskip("torch")
    from twinstep.neural_packing_study import train_neural_verifier

    good = {
        "id": 0,
        "protocol_id": "p_train",
        "task": "error_detection",
        "split": "train",
        "corrupted_steps": [_transfer(100), _read()],
    }
    bad = {"id": 1, "corrupted_steps": [_transfer(100), _read()], **bad_record}
    with pytest.raises(ValueError, match="split is not 'train'") as excinfo:
        train_neural_verifier([good, bad], epochs=1, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    assert bad_record["protocol_id"] in str(excinfo.value)
