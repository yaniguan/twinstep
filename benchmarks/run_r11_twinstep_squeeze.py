"""Round 11 (R11) Pre-Hardware Symbolic & Neural Protocol Verifier Squeeze Benchmark.

Measures exact Before -> After throughput (``protocols/sec``, ``ms/batch``) and verifies
``100.0%`` exact rule-verdict, ``step_index``, topological-ordering, and neural logit/verdict
parity across ``twinstep`` candidate protocol suites, writing
``benchmarks/results/r11_twinstep_squeeze.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twinstep.baseline import (  # noqa: E402
    predict_error,
    predict_multi_errors,
    predict_order,
    predict_record,
)
from twinstep.fast_twin import FastProtocolTwinVerifier  # noqa: E402
from twinstep.injectors import inject_k_errors  # noqa: E402
from twinstep.neural_packing_study import (  # noqa: E402
    build_all_study_suites,
    build_dynamic_sorted_inference_batches,
    collate_bins_to_batch,
    serialize_protocol_record,
    train_neural_verifier,
)
from twinstep.schema import load_protocol  # noqa: E402


def _hardware_metadata(device_str: str) -> dict[str, Any]:
    import torch

    meta: dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu",
        "cpu_threads": torch.get_num_threads(),
    }
    if torch.cuda.is_available() and meta["device"] == "cuda":
        meta["gpu_name"] = torch.cuda.get_device_name(0)
    return meta


def _median_timed(fn: Any, repeats: int = 5) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(statistics.median(samples))


def run_symbolic_squeeze_benchmark(
    ed_records: list[dict[str, Any]],
    multi_records: list[dict[str, Any]],
    ord_records: list[dict[str, Any]],
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Benchmark Before (stateless baseline.py) vs After (FastProtocolTwinVerifier)."""
    verifier = FastProtocolTwinVerifier()
    vec_verifier = FastProtocolTwinVerifier(use_vectorized_tensor_bounds=True)
    raw_steps_list = [r["corrupted_steps"] for r in ed_records]

    # Warmup
    _ = [predict_record(r, use_fastpath=False) for r in ed_records[:32]]
    _ = verifier.verify_batch(ed_records[:32])
    compiled_all = verifier.compile_batch(raw_steps_list)
    _ = verifier.verify_compiled_batch(compiled_all, vectorized_bounds=False)
    _ = vec_verifier.verify_compiled_batch(compiled_all, vectorized_bounds=True)

    # 1. Exact 100.0% parity verification across all tasks
    ref_ed = [predict_record(r, use_fastpath=False) for r in ed_records]
    fast_ed_cold = verifier.verify_batch(ed_records)
    fast_ed_pre = verifier.verify_compiled_batch(compiled_all, vectorized_bounds=False)
    fast_ed_vec = vec_verifier.verify_compiled_batch(compiled_all, vectorized_bounds=True)

    ed_label_matches = sum(
        1 for b, f in zip(ref_ed, fast_ed_cold) if b["label"] == f["label"]
    )
    ed_step_matches = sum(
        1 for b, f in zip(ref_ed, fast_ed_cold) if b["step_index"] == f["step_index"]
    )
    ed_exact_dict_matches = sum(1 for b, f in zip(ref_ed, fast_ed_cold) if b == f)
    ed_pre_matches = sum(
        1
        for b, p in zip(ref_ed, fast_ed_pre)
        if b["label"] == p["label"]
        and b["step_index"] == p["step_index"]
        and b["reason"] == p["reason"]
    )
    ed_vec_matches = sum(
        1
        for b, v in zip(ref_ed, fast_ed_vec)
        if b["label"] == v["label"]
        and b["step_index"] == v["step_index"]
        and b["reason"] == v["reason"]
    )
    assert ed_exact_dict_matches == len(ed_records), "Cold FastProtocolTwinVerifier parity mismatch"
    assert ed_pre_matches == len(ed_records), "Precompiled FastProtocolTwinVerifier parity mismatch"
    assert ed_vec_matches == len(ed_records), "Vectorized FastProtocolTwinVerifier parity mismatch"

    ref_multi = [
        predict_multi_errors(r["corrupted_steps"], use_fastpath=False) for r in multi_records
    ]
    fast_multi = [verifier.verify_multi_errors(r["corrupted_steps"]) for r in multi_records]
    multi_exact = sum(1 for b, f in zip(ref_multi, fast_multi) if b == f)
    assert multi_exact == len(multi_records), "Multi-error parity mismatch"

    ref_ord = [predict_order(r["shuffled_steps"], use_fastpath=False) for r in ord_records]
    fast_ord = [verifier.verify_order(r["shuffled_steps"]) for r in ord_records]
    ord_exact = sum(1 for b, f in zip(ref_ord, fast_ord) if b == f)
    assert ord_exact == len(ord_records), "Ordering parity mismatch"

    # 2. Median wall-clock timings across full candidate pools
    n_ed = len(ed_records)
    num_ed_batches = max(1, (n_ed + batch_size - 1) // batch_size)

    t_ed_before = _median_timed(
        lambda: [predict_error(s, use_fastpath=False) for s in raw_steps_list],
        repeats=3,
    )
    t_ed_cold = _median_timed(
        lambda: verifier.verify_protocols_batch(raw_steps_list),
        repeats=5,
    )
    t_ed_precompiled = _median_timed(
        lambda: verifier.verify_compiled_batch(compiled_all, vectorized_bounds=False),
        repeats=9,
    )
    t_ed_precompiled_vec = _median_timed(
        lambda: vec_verifier.verify_compiled_batch(compiled_all, vectorized_bounds=True),
        repeats=9,
    )

    n_multi = len(multi_records)
    t_multi_before = _median_timed(
        lambda: [
            predict_multi_errors(r["corrupted_steps"], use_fastpath=False) for r in multi_records
        ],
        repeats=3,
    )
    t_multi_after = _median_timed(
        lambda: [verifier.verify_multi_errors(r["corrupted_steps"]) for r in multi_records],
        repeats=5,
    )

    n_ord = len(ord_records)
    t_ord_before = _median_timed(
        lambda: [predict_order(r["shuffled_steps"], use_fastpath=False) for r in ord_records],
        repeats=3,
    )
    t_ord_after = _median_timed(
        lambda: [verifier.verify_order(r["shuffled_steps"]) for r in ord_records],
        repeats=5,
    )

    return {
        "candidate_counts": {
            "error_detection_protocols": n_ed,
            "multi_error_protocols": n_multi,
            "ordering_protocols": n_ord,
            "batch_size": batch_size,
            "compiled_vocab_sizes": {
                "unique_reagents": len(compiled_all.reagent_vocab),
                "unique_wells": len(compiled_all.well_vocab),
                "unique_plates": len(compiled_all.plate_vocab),
                "max_steps": compiled_all.max_steps,
            },
        },
        "parity": {
            "rule_verdict_label_parity_pct": round(100.0 * ed_label_matches / n_ed, 4),
            "step_index_parity_pct": round(100.0 * ed_step_matches / n_ed, 4),
            "exact_dict_and_reason_parity_pct": round(100.0 * ed_exact_dict_matches / n_ed, 4),
            "precompiled_batch_parity_pct": round(100.0 * ed_pre_matches / n_ed, 4),
            "vectorized_simd_batch_parity_pct": round(100.0 * ed_vec_matches / n_ed, 4),
            "multi_error_exact_parity_pct": round(100.0 * multi_exact / n_multi, 4),
            "ordering_exact_parity_pct": round(100.0 * ord_exact / n_ord, 4),
        },
        "error_detection": {
            "before_baseline_stateless": {
                "total_ms": round(t_ed_before * 1000.0, 2),
                "ms_per_batch": round((t_ed_before * 1000.0) / num_ed_batches, 3),
                "protocols_per_sec": round(n_ed / t_ed_before, 1),
            },
            "after_fast_twin_cold_compile_and_verify": {
                "total_ms": round(t_ed_cold * 1000.0, 2),
                "ms_per_batch": round((t_ed_cold * 1000.0) / num_ed_batches, 3),
                "protocols_per_sec": round(n_ed / t_ed_cold, 1),
                "speedup_vs_before": round(t_ed_before / t_ed_cold, 2),
            },
            "after_fast_twin_precompiled_integer_slots": {
                "total_ms": round(t_ed_precompiled * 1000.0, 2),
                "ms_per_batch": round((t_ed_precompiled * 1000.0) / num_ed_batches, 3),
                "protocols_per_sec": round(n_ed / t_ed_precompiled, 1),
                "speedup_vs_before": round(t_ed_before / t_ed_precompiled, 2),
            },
            "after_fast_twin_precompiled_vectorized_simd": {
                "total_ms": round(t_ed_precompiled_vec * 1000.0, 2),
                "ms_per_batch": round((t_ed_precompiled_vec * 1000.0) / num_ed_batches, 3),
                "protocols_per_sec": round(n_ed / t_ed_precompiled_vec, 1),
                "speedup_vs_before": round(t_ed_before / t_ed_precompiled_vec, 2),
            },
        },
        "multi_error_detection": {
            "before_protocols_per_sec": round(n_multi / t_multi_before, 1),
            "after_protocols_per_sec": round(n_multi / t_multi_after, 1),
            "before_total_ms": round(t_multi_before * 1000.0, 2),
            "after_total_ms": round(t_multi_after * 1000.0, 2),
            "speedup_vs_before": round(t_multi_before / t_multi_after, 2),
        },
        "topological_ordering": {
            "before_protocols_per_sec": round(n_ord / t_ord_before, 1),
            "after_protocols_per_sec": round(n_ord / t_ord_after, 1),
            "before_total_ms": round(t_ord_before * 1000.0, 2),
            "after_total_ms": round(t_ord_after * 1000.0, 2),
            "speedup_vs_before": round(t_ord_before / t_ord_after, 2),
        },
    }


def run_neural_squeeze_benchmark(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    *,
    batch_size: int = 32,
    pack_seq_len: int = 1024,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Benchmark trained ProtocolSequenceTransformerVerifier Before vs After SDPA + dynamic sort."""
    import torch

    verifier = train_neural_verifier(
        train_records[:384],
        epochs=4,
        batch_size=16,
        eval_batch_size=batch_size,
        pack_seq_len=pack_seq_len,
        d_model=160,
        n_heads=4,
        n_layers=4,
        d_ff=384,
        seed=0,
        device_str=device_str,
    )

    eval_pool = test_records
    n_eval = len(eval_pool)
    n_batches = max(1, (n_eval + batch_size - 1) // batch_size)

    # Warmup
    _ = verifier.predict_records(eval_pool[:32], enforce_zero_leakage=True)

    # 1. End-to-end Before (unsorted dynamic pad + eager attention + dense rel_ctx + no_grad)
    preds_before_dyn = verifier.predict_records(
        eval_pool,
        batch_size=batch_size,
        dynamic_length_sort=False,
        pad_to_global=False,
        use_sdpa=False,
        use_inference_mode=False,
        use_fast_masks=False,
        use_anchor_relational_fastpath=False,
        include_lm=True,
        enforce_zero_leakage=True,
        return_logits=True,
    )
    preds_after = verifier.predict_records(
        eval_pool,
        batch_size=batch_size,
        dynamic_length_sort=True,
        pad_to_global=False,
        use_sdpa=True,
        use_inference_mode=True,
        use_fast_masks=True,
        use_anchor_relational_fastpath=True,
        include_lm=False,
        enforce_zero_leakage=True,
        return_logits=True,
    )

    verdict_matches = sum(
        1
        for b, a in zip(preds_before_dyn, preds_after)
        if b["label"] == a["label"] and b["step_index"] == a["step_index"]
    )
    max_cls_logit_diff = max(
        max(abs(x - y) for x, y in zip(b["cls_logits"], a["cls_logits"]))
        for b, a in zip(preds_before_dyn, preds_after)
    )
    max_loc_logit_diff = max(
        max(abs(x - y) for x, y in zip(b["loc_logits"], a["loc_logits"]))
        for b, a in zip(preds_before_dyn, preds_after)
    )
    assert verdict_matches == n_eval, f"Neural verdict mismatch: {verdict_matches}/{n_eval}"
    assert max_cls_logit_diff < 1e-5, f"cls_logit drift {max_cls_logit_diff}"
    assert max_loc_logit_diff < 1e-5, f"loc_logit drift {max_loc_logit_diff}"

    # End-to-end timing (serialize + collate + forward)
    t_e2e_before_global = _median_timed(
        lambda: verifier.predict_records(
            eval_pool,
            batch_size=batch_size,
            dynamic_length_sort=False,
            pad_to_global=True,
            use_sdpa=False,
            use_inference_mode=False,
            use_fast_masks=False,
            use_anchor_relational_fastpath=False,
            include_lm=True,
            enforce_zero_leakage=True,
        ),
        repeats=1,
    )
    t_e2e_before_unsorted = _median_timed(
        lambda: verifier.predict_records(
            eval_pool,
            batch_size=batch_size,
            dynamic_length_sort=False,
            pad_to_global=False,
            use_sdpa=False,
            use_inference_mode=False,
            use_fast_masks=False,
            use_anchor_relational_fastpath=False,
            include_lm=True,
            enforce_zero_leakage=True,
        ),
        repeats=2,
    )
    t_e2e_after = _median_timed(
        lambda: verifier.predict_records(
            eval_pool,
            batch_size=batch_size,
            dynamic_length_sort=True,
            pad_to_global=False,
            use_sdpa=True,
            use_inference_mode=True,
            use_fast_masks=True,
            use_anchor_relational_fastpath=True,
            include_lm=False,
            enforce_zero_leakage=True,
        ),
        repeats=5,
    )

    # Pure model forward pass timing on pre-serialized batches (excluding Python JSON parsing)
    ser_pool = [serialize_protocol_record(r, max_seq_len=pack_seq_len) for r in eval_pool]
    unsorted_batches = [
        collate_bins_to_batch(
            [[p] for p in ser_pool[st : st + batch_size]],
            arm="naive_dynamic_pad",
            seq_width=max(len(p.input_ids) for p in ser_pool[st : st + batch_size]),
        )
        for st in range(0, len(ser_pool), batch_size)
    ]
    sorted_batches, _ = build_dynamic_sorted_inference_batches(
        ser_pool, batch_size=batch_size, pack_seq_len=pack_seq_len, dynamic_length_sort=True
    )

    def _fwd_before() -> None:
        verifier.model.set_use_sdpa(False)
        with torch.no_grad():
            for b in unsorted_batches:
                _ = verifier.model(
                    b.to(verifier.device),
                    include_lm=True,
                    use_fast_masks=False,
                    use_anchor_relational_fastpath=False,
                )

    def _fwd_after() -> None:
        verifier.model.set_use_sdpa(True)
        with torch.inference_mode():
            for b in sorted_batches:
                _ = verifier.model(
                    b.to(verifier.device),
                    include_lm=False,
                    use_fast_masks=True,
                    use_anchor_relational_fastpath=True,
                )

    t_fwd_before = _median_timed(_fwd_before, repeats=2)
    t_fwd_after = _median_timed(_fwd_after, repeats=5)
    verifier.model.set_use_sdpa(True)

    unsorted_alloc = sum(b.allocated_tokens for b in unsorted_batches)
    sorted_alloc = sum(b.allocated_tokens for b in sorted_batches)
    real_tok = sum(b.real_tokens for b in sorted_batches)

    return {
        "model_config": {
            "architecture": "ProtocolSequenceTransformerVerifier",
            "d_model": 160,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 384,
            "pack_seq_len": pack_seq_len,
            "batch_size": batch_size,
            "eval_protocols": n_eval,
            "num_batches": n_batches,
        },
        "token_efficiency": {
            "real_tokens": real_tok,
            "unsorted_dynamic_allocated_tokens": unsorted_alloc,
            "length_sorted_dynamic_allocated_tokens": sorted_alloc,
            "unsorted_padding_waste_pct": round(
                100.0 * (unsorted_alloc - real_tok) / max(1, unsorted_alloc), 2
            ),
            "length_sorted_padding_waste_pct": round(
                100.0 * (sorted_alloc - real_tok) / max(1, sorted_alloc), 2
            ),
        },
        "parity": {
            "verdict_and_step_index_parity_pct": round(100.0 * verdict_matches / n_eval, 4),
            "max_abs_cls_logit_diff": float(f"{max_cls_logit_diff:.3e}"),
            "max_abs_loc_logit_diff": float(f"{max_loc_logit_diff:.3e}"),
        },
        "end_to_end_inference": {
            "before_eager_global_pad_no_grad": {
                "total_ms": round(t_e2e_before_global * 1000.0, 2),
                "ms_per_batch": round((t_e2e_before_global * 1000.0) / n_batches, 2),
                "protocols_per_sec": round(n_eval / t_e2e_before_global, 1),
            },
            "before_eager_unsorted_dynamic_no_grad": {
                "total_ms": round(t_e2e_before_unsorted * 1000.0, 2),
                "ms_per_batch": round((t_e2e_before_unsorted * 1000.0) / n_batches, 2),
                "protocols_per_sec": round(n_eval / t_e2e_before_unsorted, 1),
            },
            "after_sdpa_length_sorted_inference_mode": {
                "total_ms": round(t_e2e_after * 1000.0, 2),
                "ms_per_batch": round((t_e2e_after * 1000.0) / n_batches, 2),
                "protocols_per_sec": round(n_eval / t_e2e_after, 1),
                "speedup_vs_unsorted_dynamic": round(t_e2e_before_unsorted / t_e2e_after, 2),
                "speedup_vs_global_pad": round(t_e2e_before_global / t_e2e_after, 2),
            },
        },
        "pure_forward_pass": {
            "before_eager_unsorted_ms_per_batch": round((t_fwd_before * 1000.0) / n_batches, 2),
            "after_sdpa_sorted_ms_per_batch": round((t_fwd_after * 1000.0) / n_batches, 2),
            "before_protocols_per_sec": round(n_eval / t_fwd_before, 1),
            "after_protocols_per_sec": round(n_eval / t_fwd_after, 1),
            "speedup_vs_before": round(t_fwd_before / t_fwd_after, 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R11 twinstep symbolic + neural squeeze.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "r11_twinstep_squeeze.json",
    )
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    hw = _hardware_metadata(args.device)

    suites = build_all_study_suites(
        REPO_ROOT / "examples",
        REPO_ROOT / "data" / "open_protocols",
        train_seeds=(0, 1, 2),
    )

    all_ed_records: list[dict[str, Any]] = []
    all_ord_records: list[dict[str, Any]] = []
    for suite in suites.values():
        all_ed_records.extend(suite.train_records + suite.val_records + suite.test_records)
        all_ord_records.extend(suite.ordering_test_records)

    rng = random.Random(11)
    bundled_protos = [load_protocol(p) for p in sorted((REPO_ROOT / "examples").glob("*.json"))]
    multi_records = [
        inject_k_errors(p, k=2, rng=rng).to_dict() for p in bundled_protos for _ in range(5)
    ]

    symbolic_res = run_symbolic_squeeze_benchmark(
        all_ed_records,
        multi_records,
        all_ord_records,
        batch_size=256,
    )

    s3 = suites["all_protocols_heterogeneous"]
    neural_res = run_neural_squeeze_benchmark(
        s3.train_records,
        s3.test_records,
        batch_size=32,
        pack_seq_len=1024,
        device_str=args.device,
    )

    payload: dict[str, Any] = {
        "schema_version": "twinstep-r11-squeeze/v1",
        "round": "R11",
        "repo": "twinstep",
        "total_benchmark_wall_seconds": round(time.perf_counter() - t_start, 2),
        "hardware": hw,
        "symbolic_twin_verifier": symbolic_res,
        "neural_sequence_verifier": neural_res,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
