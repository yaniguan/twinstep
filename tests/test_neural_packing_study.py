"""Unit tests for protocol-boundary sequence packing, zero attention leakage, and splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from twinstep.neural_packing_study import (  # noqa: E402
    DEFAULT_VOCAB,
    PACKING_ARMS,
    TOKENS_PER_STEP,
    VERIFIER_LABELS,
    ProtocolSequenceTransformer,
    build_all_study_suites,
    build_epoch_batches,
    collate_bins_to_batch,
    compute_packed_losses,
    obfd_pack_protocols,
    serialize_protocol_record,
    serialize_protocol_steps,
    train_and_evaluate_arm,
)
from twinstep.schema import IncubateStep, MixStep, ReadStep, TransferStep, load_protocol  # noqa: E402
from twinstep.splits import detect_protocol_split_overlaps  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_step_marker_serialization_and_whole_step_boundary_truncation() -> None:
    steps = [TransferStep("reservoir:coat", f"plate1:A{i}", 100.0, "uL") for i in range(1, 13)] + [
        IncubateStep(temperature=37.0, time=30.0, time_unit="min", plate="plate1"),
        ReadStep(plate="plate1", mode="absorbance", wavelength=450),
    ]
    ids, toks, step_ids, _, starts, anchors, n_steps = serialize_protocol_steps(
        steps, max_seq_len=1024
    )
    assert n_steps == 14
    assert len(ids) == 3 + 14 * TOKENS_PER_STEP
    assert toks[0] == "[BOS]"
    assert toks[-1] == "[EOS]"
    for k in range(14):
        assert toks[starts[k]] == f"[STEP_{k}]"
    # Anchors include all 14 step ends plus terminal [EOS] slot 14 (for trailing missing_step)
    assert len(anchors) == 15
    assert anchors[-1] == len(toks) - 1

    # Force tight max_seq_len so truncation happens strictly at a whole [STEP_k] boundary
    tight_len = 3 + 5 * TOKENS_PER_STEP + 4
    t_ids, t_toks, _, _, t_starts, t_anchors, t_n = serialize_protocol_steps(
        steps, max_seq_len=tight_len
    )
    assert t_n == 5
    assert len(t_ids) == 3 + 5 * TOKENS_PER_STEP
    assert t_toks[-1] == "[EOS]"
    assert [t_toks[p] for p in t_starts] == [f"[STEP_{k}]" for k in range(5)]
    assert len(t_anchors) == 6


def test_obfd_packing_reduces_waste_and_resets_position_ids() -> None:
    protos = [load_protocol(p) for p in sorted(EXAMPLES_DIR.glob("*.json"))[:8]]
    records: list[dict[str, Any]] = []
    for idx, p in enumerate(protos):
        records.append(
            {
                "id": f"rec:{idx}",
                "protocol_id": p.protocol_id,
                "split": "train",
                "task": "error_detection",
                "corrupted_steps": p.to_dicts(),
                "label": "clean",
                "step_index": None,
            }
        )
    serialized = [serialize_protocol_record(r, max_seq_len=1024) for r in records]
    bins = obfd_pack_protocols(serialized, pack_seq_len=1024, seed=0)
    # All 8 short/medium protocols (~60-160 tokens each) pack into 1-2 bins of 1024!
    assert 1 <= len(bins) <= 2
    assert sum(len(b) for b in bins) == len(serialized)

    packed_batch = collate_bins_to_batch(bins, arm="protocol_pack_protocol_norm", seq_width=1024)
    global_batch = collate_bins_to_batch(
        [[s] for s in serialized], arm="naive_global_pad", seq_width=1024
    )
    packed_waste = 1.0 - (packed_batch.real_tokens / packed_batch.allocated_tokens)
    global_waste = 1.0 - (global_batch.real_tokens / global_batch.allocated_tokens)
    assert packed_waste < global_waste

    # Verify per-protocol position_ids reset to 0 at every packed protocol boundary
    cursor = 0
    for proto in bins[0]:
        plen = len(proto.input_ids)
        pos_slice = packed_batch.position_ids[0, cursor : cursor + plen].tolist()
        assert pos_slice == list(range(plen))
        cursor += plen


def test_block_diagonal_mask_zero_cross_protocol_leakage_and_grad_equivalence() -> None:
    torch.manual_seed(42)
    model = ProtocolSequenceTransformer(
        vocab_size=len(DEFAULT_VOCAB),
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=512,
        dropout=0.0,
    )
    model.eval()

    raw_examples = [
        {
            "id": "p0",
            "protocol_id": "p0",
            "split": "train",
            "task": "error_detection",
            "corrupted_steps": [
                TransferStep("reservoir:buf", "plate1:A1", 100.0, "uL").to_dict(),
                MixStep("plate1:A1", 50.0, 4, "uL").to_dict(),
                IncubateStep(37.0, 20.0, "min", "plate1").to_dict(),
                ReadStep("plate1", "absorbance", 450).to_dict(),
            ],
            "label": "clean",
            "step_index": None,
        },
        {
            "id": "p1",
            "protocol_id": "p1",
            "split": "train",
            "task": "error_detection",
            "corrupted_steps": [
                TransferStep("reservoir:r1", "plate1:B1", 10.0, "mL").to_dict(),
                IncubateStep(95.0, 15.0, "s", "plate1").to_dict(),
                ReadStep("plate1", "fluorescence", 520).to_dict(),
            ],
            "label": "wrong_unit",
            "step_index": 0,
        },
        {
            "id": "p2",
            "protocol_id": "p2",
            "split": "train",
            "task": "error_detection",
            "corrupted_steps": [
                TransferStep("reservoir:r2", "plate1:C1", 50.0, "uL").to_dict(),
                IncubateStep(120.0, 30.0, "min", "plate1").to_dict(),
            ],
            "label": "missing_step",
            "step_index": 2,
        },
    ]
    ser = [serialize_protocol_record(r, max_seq_len=512) for r in raw_examples]

    # 1. Exact forward equivalence: packed single bin vs individual batch_size=1 runs
    packed = collate_bins_to_batch([ser], arm="protocol_pack_protocol_norm", seq_width=256)
    with torch.no_grad():
        out_packed = model(packed)
        single_cls = []
        single_loc = []
        for s_item in ser:
            sb = collate_bins_to_batch([[s_item]], arm="naive_dynamic_pad", seq_width=64)
            so = model(sb)
            single_cls.append(so["cls_logits"][0])
            single_loc.append(so["loc_logits"][0, : s_item.num_steps + 1])

    for idx, s_item in enumerate(ser):
        assert torch.allclose(out_packed["cls_logits"][idx], single_cls[idx], atol=1e-5)
        assert torch.allclose(
            out_packed["loc_logits"][idx, : s_item.num_steps + 1], single_loc[idx], atol=1e-5
        )

    # 2. Perturbation test: mutating protocol 0 inside bin has EXACT 0.0 effect on protocols 1 & 2
    alt_p0 = dict(raw_examples[0])
    alt_p0["corrupted_steps"] = [
        TransferStep("reservoir:acid", "plate1:H12", 250.0, "mL").to_dict(),
        IncubateStep(4.0, 960.0, "min", "plate1").to_dict(),
        ReadStep("plate1", "luminescence", None).to_dict(),
    ]
    ser_alt = [serialize_protocol_record(alt_p0, max_seq_len=512), ser[1], ser[2]]
    packed_alt = collate_bins_to_batch([ser_alt], arm="protocol_pack_protocol_norm", seq_width=256)
    with torch.no_grad():
        out_alt = model(packed_alt)

    # Zero cross-protocol leakage under protocol_pack_seq_len!
    assert torch.allclose(out_packed["cls_logits"][1:], out_alt["cls_logits"][1:], atol=1e-6)

    # Conversely, naive_concat_unmasked DOES leak protocol 0 into protocols 1 & 2!
    unmasked_orig = collate_bins_to_batch([ser], arm="naive_concat_unmasked", seq_width=256)
    unmasked_alt = collate_bins_to_batch([ser_alt], arm="naive_concat_unmasked", seq_width=256)
    with torch.no_grad():
        u_orig = model(unmasked_orig)["cls_logits"][1:]
        u_alt = model(unmasked_alt)["cls_logits"][1:]
    assert float((u_orig - u_alt).abs().max().item()) > 1e-3

    # 3. Exact backward parameter gradient equivalence: packed protocol_norm vs mean of singles
    model.zero_grad(set_to_none=True)
    p_loss = compute_packed_losses(model(packed), packed, norm_mode="protocol_norm")["loss"]
    p_loss.backward()
    packed_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }

    model.zero_grad(set_to_none=True)
    accum_loss = torch.tensor(0.0)
    for s_item in ser:
        sb = collate_bins_to_batch([[s_item]], arm="naive_dynamic_pad", seq_width=64)
        accum_loss = (
            accum_loss + compute_packed_losses(model(sb), sb, norm_mode="protocol_norm")["loss"]
        )
    (accum_loss / len(ser)).backward()

    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.allclose(packed_grads[name], param.grad, atol=1e-5), (
                f"Grad mismatch: {name}"
            )


def test_study_suites_zero_split_leakage_and_cpu_smoke_across_all_arms() -> None:
    suites = build_all_study_suites(
        EXAMPLES_DIR, REPO_ROOT / "data" / "open_protocols", train_seeds=(0,)
    )
    assert set(suites) == {
        "structured_multistage",
        "open_protocols",
        "all_protocols_heterogeneous",
    }

    for s_name, suite in suites.items():
        assert (
            detect_protocol_split_overlaps(suite.test_records, train_records=suite.train_records)
            == []
        )
        assert (
            detect_protocol_split_overlaps(suite.val_records, train_records=suite.train_records)
            == []
        )
        # Verify eval_only corpora (bioprot_ / bioprobench_) never appear in train or val!
        for r in [*suite.train_records, *suite.val_records]:
            pid = str(r["protocol_id"])
            assert not pid.startswith("bioprot_"), f"eval_only bioplanner leaked in {s_name}"
            assert not pid.startswith("bioprobench_"), f"eval_only bioprobench leaked in {s_name}"

    s1 = suites["structured_multistage"]
    assert {str(r["label"]) for r in s1.train_records} == set(VERIFIER_LABELS)

    # Compact CPU smoke test across all 6 arm variants
    tr_sub = [serialize_protocol_record(r, max_seq_len=256) for r in s1.train_records[:24]]
    va_sub = [serialize_protocol_record(r, max_seq_len=256) for r in s1.val_records[:12]]
    te_recs = s1.test_records[:16]
    te_sub = [serialize_protocol_record(r, max_seq_len=256) for r in te_recs]

    for arm in PACKING_ARMS:
        batches = build_epoch_batches(tr_sub, arm=arm, batch_size=8, pack_seq_len=256, seed=0)
        assert len(batches) >= 1
        res = train_and_evaluate_arm(
            arm=arm,
            train_serialized=tr_sub,
            val_serialized=va_sub,
            test_records=te_recs,
            test_serialized=te_sub,
            seed=0,
            regime="iso_epoch",
            epochs=1,
            batch_size=8,
            pack_seq_len=256,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            device_str="cpu",
        )
        assert 0.0 <= res["balanced_accuracy_7way"] <= 1.0
        assert 0.0 <= res["macro_f1_7way"] <= 1.0
        assert res["val_loss"] > 0.0
