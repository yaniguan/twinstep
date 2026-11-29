"""Run All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing GPU Study.

Trains and evaluates an identical-architecture ``ProtocolSequenceTransformer`` across all
5 batching / packing strategies (including both ``tok_norm`` and ``protocol_norm`` variants of
``protocol_pack_seq_len``) over 3 random seeds on GPU across all 3 ``twinstep`` protocol suites:
1. ``structured_multistage``: Multi-stage liquid-handling assays (ELISA, PCR, CRISPR, SPRI,
   384-well cell culture, serial dilution) across all 7 classes.
2. ``open_protocols``: Real open wet-lab & robot protocol suites (WLP, Opentrons, BioPlanner,
   BioProBench) with SPDX ``eval_only`` governance and zero split leakage.
3. ``all_protocols_heterogeneous``: Pooled short (6-12 steps) + long (40-142 steps) suite.

Reports ``mean +- std`` for both Iso-Epoch and Iso-Wall-Clock GPU Time regimes, writing
``results/protocol_packing_vs_padding_gpu.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twinstep.neural_packing_study import (  # noqa: E402
    PACKING_ARMS,
    SuiteDataset,
    aggregate_seed_runs,
    build_all_study_suites,
    evaluate_classical_baselines_on_suite,
    serialize_protocol_record,
    train_and_evaluate_arm,
)


def _detect_hardware_info(device_str: str) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "device": device_str,
    }
    if device_str == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cc_maj, cc_min = torch.cuda.get_device_capability(0)
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "compute_capability": f"{cc_maj}.{cc_min}",
                "total_vram_mb": round(props.total_memory / (1024.0 * 1024.0), 1),
                "sm_count": props.multi_processor_count,
                "amp_dtype": "bfloat16" if cc_maj >= 8 else "float16",
            }
        )
    else:
        info["gpu_name"] = "CPU"
    return info


def _fmt_pm(mean_val: float, std_val: float, *, pct: bool = False, digits: int = 1) -> str:
    if pct:
        return f"{mean_val * 100.0:.{digits}f}% +- {std_val * 100.0:.{digits}f}%"
    return f"{mean_val:.{digits}f} +- {std_val:.{digits}f}"


def render_markdown_report(payload: dict[str, Any]) -> str:
    hw = payload["hardware"]
    cfg = payload["config"]
    amp_dt = hw.get("amp_dtype", "fp32")
    vram_tot = hw.get("total_vram_mb", 0)
    cc_str = hw.get("compute_capability", "N/A")
    lines: list[str] = [
        "# All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing"
        " (`protocol_pack_seq_len`)",
        "",
        "## Hardware & Experimental Configuration",
        "",
        f"- **Cluster Node / Host**: `{hw.get('hostname')}`",
        f"- **GPU Model**: `{hw.get('gpu_name')}` (CC `{cc_str}`, "
        f"`{vram_tot:.0f} MB` total VRAM, `{amp_dt}` Tensor Core autocast)",
        f"- **Software Stack**: Python `{hw['python_version']}`, PyTorch `{hw['pytorch_version']}` "
        f"(CUDA `{hw.get('cuda_runtime_version')}`); core `twinstep` remains pure-stdlib "
        "(`dependencies = []`)",
        f"- **Architecture**: Identical 4-layer Pre-LN Hybrid Causal-LM + Bidirectional-Verifier "
        f"Sequence Transformer (`d_model={cfg['d_model']}`, `n_heads={cfg['n_heads']}`, "
        f"`d_ff={cfg['d_ff']}`, `pack_seq_len={cfg['pack_seq_len']}`, sinusoidal PE) serialized "
        "with explicit `[STEP_0] ... [STEP_k]` markers, dual verification heads (7-way protocol "
        "fault classifier + step-pointer fault localizer), and weight-tied causal step-token LM "
        "auxiliary head.",
        f"- **Seeds**: `{cfg['seeds']}` (`{len(cfg['seeds'])}` independent seeds per arm, "
        "identical initial weights per seed).",
        "- **Split Hygiene**: Strict whole-protocol `train / val / test` splits "
        "(`0` `protocol_id` overlap, `0` canonical step-sequence overlap; `BioPlanner` and "
        "`BioProBench` enforced `eval_only=True` on `test`).",
        "",
    ]

    for suite_key, sdata in payload["suites"].items():
        pcounts = sdata["protocol_counts"]
        rcounts = sdata["record_counts"]
        slen = sdata["step_length_summary"]["train"]
        base = sdata["classical_baselines"]
        r_b = base["stateless_rule_baseline"]
        l_b = base["learned_graph_verifier_stdlib"]

        ie_hdr = (
            "| Arm | Pad Waste % | `protocols/s` | Real `tok/s` | Peak VRAM (`MB`) "
            "| GPU Time (`s`) | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 "
            "| Step Top-1 Loc |"
        )
        lines.extend(
            [
                f"## Suite: `{suite_key}`",
                "",
                f"{sdata['description']}",
                "",
                f"- **Disjoint Protocol Counts**: `train={pcounts['train']}`, "
                f"`val={pcounts['val']}`, `test={pcounts['test']}` "
                f"(`train_records={rcounts['train']}`, `val_records={rcounts['val']}`, "
                f"`test_records={rcounts['test']}`)",
                f"- **Train Step / Token Distribution**: `{slen['min_steps']}..{slen['max_steps']}`"
                f" steps (median `{slen['median_steps']}`, p90 `{slen['p90_steps']}`, "
                f"short `<=12` steps: `{slen['short_le_12_steps_count']}`, "
                f"long `>=40` steps: `{slen['long_ge_40_steps_count']}`; "
                f"`{slen['min_tokens']}..{slen['max_tokens']}` tokens)",
                "- **Reference CPU Baselines on Held-Out `test`**:",
                "  - `twinstep.baseline` (Stateless Rule Checker): "
                f"7-way BalAcc `{r_b['balanced_accuracy_7way']:.1%}`, "
                f"Macro-F1 `{r_b['macro_f1_7way']:.1%}`, "
                f"Step Top-1 `{r_b['corrupted_step_top1_localization_acc']:.1%}`, "
                f"ProcessBench Bal `{r_b['processbench_balanced_accuracy']:.1%}`",
                "  - `twinstep.learned_verifier` (`learned_stdlib`, 26 hand-crafted DAG features): "
                f"7-way BalAcc `{l_b['balanced_accuracy_7way']:.1%}`, "
                f"Macro-F1 `{l_b['macro_f1_7way']:.1%}`, "
                f"Step Top-1 `{l_b['corrupted_step_top1_localization_acc']:.1%}`, "
                f"ProcessBench Bal `{l_b['processbench_balanced_accuracy']:.1%}`",
                "",
                f"### 1. Iso-Epoch Regime (`{cfg['epochs']}` Matched Epochs & Updates, 3 Seeds)",
                "",
                ie_hdr,
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for arm in PACKING_ARMS:
            agg = sdata["iso_epoch"]["summary"][arm]
            pw = _fmt_pm(agg["padding_waste_pct_mean"], agg["padding_waste_pct_std"], digits=1)
            ps = _fmt_pm(agg["protocols_per_sec_mean"], agg["protocols_per_sec_std"], digits=1)
            ts = _fmt_pm(agg["real_tokens_per_sec_mean"], agg["real_tokens_per_sec_std"], digits=0)
            vm = _fmt_pm(agg["peak_gpu_vram_mb_mean"], agg["peak_gpu_vram_mb_std"], digits=1)
            gt = _fmt_pm(agg["train_gpu_seconds_mean"], agg["train_gpu_seconds_std"], digits=2)
            vl = _fmt_pm(agg["val_loss_mean"], agg["val_loss_std"], digits=3)
            b7 = _fmt_pm(
                agg["balanced_accuracy_7way_mean"], agg["balanced_accuracy_7way_std"], pct=True
            )
            f1 = _fmt_pm(agg["macro_f1_7way_mean"], agg["macro_f1_7way_std"], pct=True)
            lc = _fmt_pm(
                agg["corrupted_step_top1_localization_acc_mean"],
                agg["corrupted_step_top1_localization_acc_std"],
                pct=True,
            )
            lines.append(
                f"| `{arm}` | `{pw}%` | `{ps}` | `{ts}` | `{vm}` | `{gt}` "
                f"| `{vl}` | `{b7}` | `{f1}` | `{lc}` |"
            )

        budget_s = sdata["iso_wall_clock"]["time_budget_seconds"]
        iw_hdr = (
            "| Arm | Epochs Reached | Updates | `protocols/s` | Real `tok/s` | Val Loss "
            "| Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |"
        )
        lines.extend(
            [
                "",
                f"### 2. Iso-Wall-Clock GPU Time (`{budget_s:.2f} s` Matched GPU Budget, 3 Seeds)",
                "",
                iw_hdr,
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for arm in PACKING_ARMS:
            agg = sdata["iso_wall_clock"]["summary"][arm]
            ep = _fmt_pm(agg["epochs_completed_mean"], agg["epochs_completed_std"], digits=1)
            up = _fmt_pm(agg["optimizer_updates_mean"], agg["optimizer_updates_std"], digits=0)
            ps = _fmt_pm(agg["protocols_per_sec_mean"], agg["protocols_per_sec_std"], digits=1)
            ts = _fmt_pm(agg["real_tokens_per_sec_mean"], agg["real_tokens_per_sec_std"], digits=0)
            vl = _fmt_pm(agg["val_loss_mean"], agg["val_loss_std"], digits=3)
            b7 = _fmt_pm(
                agg["balanced_accuracy_7way_mean"], agg["balanced_accuracy_7way_std"], pct=True
            )
            f1 = _fmt_pm(agg["macro_f1_7way_mean"], agg["macro_f1_7way_std"], pct=True)
            lc = _fmt_pm(
                agg["corrupted_step_top1_localization_acc_mean"],
                agg["corrupted_step_top1_localization_acc_std"],
                pct=True,
            )
            lines.append(
                f"| `{arm}` | `{ep}` | `{up}` | `{ps}` | `{ts}` | `{vl}` "
                f"| `{b7}` | `{f1}` | `{lc}` |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_suite_study(
    suite: SuiteDataset,
    *,
    seeds: list[int],
    epochs: int,
    batch_size: int,
    pack_seq_len: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    lr: float,
    device_str: str,
) -> dict[str, Any]:
    print(f"\n=== Running Suite: {suite.suite_name} ===", flush=True)
    classical = evaluate_classical_baselines_on_suite(suite)

    train_ser = [
        serialize_protocol_record(r, max_seq_len=pack_seq_len) for r in suite.train_records
    ]
    val_ser = [serialize_protocol_record(r, max_seq_len=pack_seq_len) for r in suite.val_records]
    test_ser = [serialize_protocol_record(r, max_seq_len=pack_seq_len) for r in suite.test_records]

    iso_epoch_per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in PACKING_ARMS}
    for arm in PACKING_ARMS:
        for s in seeds:
            res = train_and_evaluate_arm(
                arm=arm,
                train_serialized=train_ser,
                val_serialized=val_ser,
                test_records=suite.test_records,
                test_serialized=test_ser,
                train_records=suite.train_records,
                ordering_test_records=suite.ordering_test_records,
                seed=s,
                regime="iso_epoch",
                epochs=epochs,
                batch_size=batch_size,
                pack_seq_len=pack_seq_len,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=d_ff,
                lr=lr,
                device_str=device_str,
            )
            iso_epoch_per_arm[arm].append(res)
            loc_v = res["corrupted_step_top1_localization_acc"]
            print(
                f"  [iso_epoch] {suite.suite_name} | {arm:28s} | seed={s} | "
                f"time={res['train_gpu_seconds']:.2f}s | pad={res['padding_waste_pct']:.1f}% | "
                f"proto/s={res['protocols_per_sec']:.1f} | "
                f"bal7={res['balanced_accuracy_7way']:.3f} | "
                f"f1={res['macro_f1_7way']:.3f} | loc={loc_v:.3f}",
                flush=True,
            )

    iso_epoch_summary = {arm: aggregate_seed_runs(runs) for arm, runs in iso_epoch_per_arm.items()}

    # Match Iso-Wall-Clock GPU budget to mean convergence time of protocol_pack_protocol_norm!
    budget_s = max(
        0.5,
        round(float(iso_epoch_summary["protocol_pack_protocol_norm"]["train_gpu_seconds_mean"]), 3),
    )
    print(
        f"  -> Matched Iso-Wall-Clock GPU budget for {suite.suite_name}: {budget_s:.3f}s",
        flush=True,
    )

    iso_time_per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in PACKING_ARMS}
    for arm in PACKING_ARMS:
        for s in seeds:
            res = train_and_evaluate_arm(
                arm=arm,
                train_serialized=train_ser,
                val_serialized=val_ser,
                test_records=suite.test_records,
                test_serialized=test_ser,
                train_records=suite.train_records,
                ordering_test_records=suite.ordering_test_records,
                seed=s,
                regime="iso_wall_clock",
                epochs=epochs,
                time_budget_s=budget_s,
                batch_size=batch_size,
                pack_seq_len=pack_seq_len,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=d_ff,
                lr=lr,
                device_str=device_str,
            )
            iso_time_per_arm[arm].append(res)
            print(
                f"  [iso_clock] {suite.suite_name} | {arm:28s} | seed={s} | "
                f"ep={res['epochs_completed']:.1f} | upd={res['optimizer_updates']:3d} | "
                f"bal7={res['balanced_accuracy_7way']:.3f} | f1={res['macro_f1_7way']:.3f} | "
                f"loc={res['corrupted_step_top1_localization_acc']:.3f}",
                flush=True,
            )

    iso_time_summary = {arm: aggregate_seed_runs(runs) for arm, runs in iso_time_per_arm.items()}

    return {
        "description": suite.description,
        "protocol_counts": suite.protocol_counts,
        "record_counts": {
            "train": len(suite.train_records),
            "val": len(suite.val_records),
            "test": len(suite.test_records),
            "ordering_test": len(suite.ordering_test_records),
        },
        "step_length_summary": suite.step_length_summary,
        "classical_baselines": classical,
        "iso_epoch": {
            "epochs": epochs,
            "summary": iso_epoch_summary,
            "per_seed": iso_epoch_per_arm,
        },
        "iso_wall_clock": {
            "time_budget_seconds": budget_s,
            "summary": iso_time_summary,
            "per_seed": iso_time_per_arm,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Naive Padding vs Protocol-Boundary Sequence Packing on GPU."
    )
    default_scratch_open = Path("/u/scratch/y/yaniguan/autolab_gpu/tmp/ts_pack/open_protocols")
    default_open = (
        default_scratch_open
        if default_scratch_open.is_dir()
        else REPO_ROOT / "data" / "open_protocols"
    )
    parser.add_argument("--open-data-dir", type=Path, default=default_open)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "results" / "protocol_packing_vs_padding_gpu.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=REPO_ROOT / "results" / "protocol_packing_vs_padding_gpu.md",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pack-seq-len", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    hw = _detect_hardware_info(args.device)
    print(f"Detected hardware: {json.dumps(hw)}", flush=True)

    suites = build_all_study_suites(
        REPO_ROOT / "examples",
        args.open_data_dir,
        train_seeds=(0, 1, 2),
    )

    suite_results: dict[str, Any] = {}
    for s_name, s_obj in suites.items():
        suite_results[s_name] = run_suite_study(
            s_obj,
            seeds=list(args.seeds),
            epochs=args.epochs,
            batch_size=args.batch_size,
            pack_seq_len=args.pack_seq_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            lr=args.lr,
            device_str=args.device,
        )

    payload: dict[str, Any] = {
        "schema_version": "twinstep-protocol-packing-study/v1",
        "generated_unix_s": round(time.time(), 2),
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "hardware": hw,
        "config": {
            "arms": list(PACKING_ARMS),
            "seeds": list(args.seeds),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "pack_seq_len": args.pack_seq_len,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "d_ff": args.d_ff,
            "lr": args.lr,
        },
        "suites": suite_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    md_text = render_markdown_report(payload)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md_text, encoding="utf-8", newline="\n")
    print(f"\nSaved JSON report -> {args.output_json}", flush=True)
    print(f"Saved Markdown report -> {args.output_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
