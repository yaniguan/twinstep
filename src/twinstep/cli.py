"""Command-line interface for twinstep."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import glob
import json
from pathlib import Path
import sys
from typing import Any, TextIO

from twinstep.baseline import predict_record
from twinstep.evaluate import evaluate_records, format_evaluation_report
from twinstep.formats import EXPORT_FORMATS, format_records
from twinstep.injectors import (
    DEFAULT_TEMPERATURE_MODE,
    DIFFICULTY_FILTERS,
    TEMPERATURE_MODES,
    generate_dataset,
)
from twinstep.schema import load_protocol
from twinstep.splits import SPLIT_FILTERS, assign_protocol_split


def _parse_jsonl_stream(handle: TextIO, source_label: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(handle, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source_label}:{line_no}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{source_label}:{line_no}: expected JSON object per line")
        records.append(obj)
    return records


def _read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    if str(path) == "-":
        return _parse_jsonl_stream(sys.stdin, "<stdin>")
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        return _parse_jsonl_stream(handle, str(file_path))


def _write_jsonl(records: Sequence[dict[str, Any]], output: Path | None) -> None:
    lines = [json.dumps(rec, sort_keys=False) for rec in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    if output is None:
        sys.stdout.write(payload)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8", newline="\n")


def _expand_protocol_paths(raw_patterns: Sequence[str]) -> list[Path]:
    expanded: list[Path] = []
    for raw in raw_patterns:
        candidate = Path(raw)
        if not candidate.exists() and any(ch in raw for ch in "*?["):
            matches = sorted(glob.glob(raw, recursive=True))
            if not matches:
                raise FileNotFoundError(f"no protocol files matched pattern: {raw!r}")
            expanded.extend(Path(m) for m in matches)
        else:
            expanded.append(candidate)
    return expanded


def _cmd_generate(args: argparse.Namespace) -> int:
    paths = _expand_protocol_paths(args.protocols)
    all_protocols = [load_protocol(p) for p in paths]
    if args.split != "all":
        protocols = [
            p for p in all_protocols if assign_protocol_split(p.protocol_id, p.split) == args.split
        ]
    else:
        protocols = all_protocols
    raw_records = generate_dataset(
        protocols,
        n_twins=args.n,
        seed=args.seed,
        n_clean=args.clean,
        n_ordering=args.ordering,
        k_errors=args.k_errors,
        difficulty=args.difficulty,
        include_saboteurs=bool(args.include_saboteurs),
        split=args.split,
        temperature_mode=args.temperature_mode,
    )
    records = format_records(raw_records, fmt=args.format, blind_eval=bool(args.blind_eval))
    out_path = Path(args.output) if args.output and args.output != "-" else None
    _write_jsonl(records, out_path)
    if out_path is not None:
        print(f"Wrote {len(records)} records from {len(protocols)} protocols to {out_path}")
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    records = _read_jsonl(args.twins)
    preds = [predict_record(rec) for rec in records]
    out_path = Path(args.output) if args.output and args.output != "-" else None
    _write_jsonl(preds, out_path)
    if out_path is not None:
        print(f"Wrote {len(preds)} baseline predictions to {out_path}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    all_gold = _read_jsonl(args.twins)
    train_records: list[dict[str, Any]] | None = None
    if args.train_twins is not None:
        train_records = _read_jsonl(args.train_twins)

    if args.split != "all":
        if train_records is None and args.split == "test":
            train_records = [
                r
                for r in all_gold
                if (r.get("split") or assign_protocol_split(str(r.get("protocol_id") or "")))
                == "train"
            ]
        gold = [
            r
            for r in all_gold
            if (r.get("split") or assign_protocol_split(str(r.get("protocol_id") or "")))
            == args.split
        ]
    else:
        gold = all_gold

    if args.baseline or args.preds is None:
        preds = [predict_record(rec) for rec in gold]
    else:
        preds = _read_jsonl(args.preds)

    metrics = evaluate_records(gold, preds, train_records=train_records)
    if metrics.get("split_overlap_protocols"):
        overlaps_str = ", ".join(metrics["split_overlap_protocols"])
        sys.stderr.write(
            f"WARNING: protocol_id overlap between train and test splits: {overlaps_str}\n"
        )
    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print(format_evaluation_report(metrics))
    return 0


def _cmd_coexec(args: argparse.Namespace) -> int:
    from twinstep.coexec import coexecute, group_protocols, write_jsonl
    from twinstep.schema import load_protocol

    protocols = {}
    for path in _expand_protocol_paths(args.protocols):
        proto = load_protocol(path)
        protocols[proto.protocol_id] = proto.steps
    groups = group_protocols(protocols, args.group_size, grouping=args.grouping)
    results = [
        coexecute(
            {n: protocols[n] for n in group},
            deck_slots=args.deck_slots,
            trajectory_id=f"traj_{k:04d}",
        )
        for k, group in enumerate(groups)
    ]
    if args.output:
        write_jsonl(results, args.output)
    summary = [
        {"trajectory_id": r.trajectory_id, "protocol_ids": r.protocol_ids,
         **{k: v for k, v in r.metrics.items() if k != "per_protocol"}}
        for r in results
    ]
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level twinstep argument parser."""
    parser = argparse.ArgumentParser(
        prog="twinstep",
        description="Seeded-error twin generator and evaluator for liquid-handling steps.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate error-detection and ordering JSONL twins.")
    gen.add_argument("protocols", nargs="+", help="Input protocol JSON or YAML files (or globs).")
    gen.add_argument(
        "--n", type=int, default=5, help="Corrupted twins per protocol (default: 5)."
    )
    gen.add_argument(
        "--clean",
        type=int,
        default=1,
        help="Emit one clean negative per protocol when > 0 (default: 1); 0 disables.",
    )
    gen.add_argument(
        "--ordering",
        type=int,
        default=None,
        help="Ordering examples per protocol (default: matches --n).",
    )
    gen.add_argument(
        "--k-errors",
        type=int,
        default=1,
        help="Number of non-overlapping errors per twin (default: 1).",
    )
    gen.add_argument(
        "--temperature-mode",
        choices=TEMPERATURE_MODES,
        default=DEFAULT_TEMPERATURE_MODE,
        help=(
            "wrong_temperature draw: 'canonical' swaps to another canonical incubation "
            "temperature; 'shift' is the legacy off-grid shift used by earlier result files "
            f"(default: {DEFAULT_TEMPERATURE_MODE})."
        ),
    )
    gen.add_argument(
        "--split",
        choices=SPLIT_FILTERS,
        default="all",
        help="Whole-protocol split filter: all (default), train, val, or test.",
    )
    gen.add_argument(
        "--format",
        choices=EXPORT_FORMATS,
        default="raw",
        help="Output record format: raw (default), dpo, mpo, gdpo, sft, or rlvr.",
    )
    gen.add_argument(
        "--difficulty",
        choices=DIFFICULTY_FILTERS,
        default="all",
        help="Filter twins by difficulty tier: all (default), easy, medium, hard, hard_saboteur.",
    )
    gen.add_argument(
        "--include-saboteurs",
        action="store_true",
        help="Include stealth evolutionary saboteur hard-negative twins.",
    )
    gen.add_argument(
        "--blind-eval",
        action="store_true",
        help="Strip correct_steps, gold_order, and ground-truth labels for blind evaluation.",
    )
    gen.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    gen.add_argument("-o", "--output", default=None, help="Output JSONL path (default: stdout).")
    gen.set_defaults(func=_cmd_generate)

    base = sub.add_parser("baseline", help="Run the rule-based checker and ordering baseline.")
    base.add_argument("twins", help="Input twins JSONL file (or '-' for stdin).")
    base.add_argument(
        "-o", "--output", default=None, help="Output predictions JSONL path (default: stdout)."
    )
    base.set_defaults(func=_cmd_baseline)

    ev = sub.add_parser(
        "eval", help="Score a predictions JSONL file (or the baseline) against twins."
    )
    ev.add_argument("twins", help="Ground-truth twins JSONL file (or '-' for stdin).")
    ev.add_argument(
        "preds",
        nargs="?",
        default=None,
        help="Predictions JSONL file (omit or pass --baseline to score the baseline).",
    )
    ev.add_argument(
        "--baseline",
        action="store_true",
        help="Evaluate the built-in rule-based baseline directly.",
    )
    ev.add_argument(
        "--split",
        choices=SPLIT_FILTERS,
        default="all",
        help="Score only records belonging to the given whole-protocol split.",
    )
    ev.add_argument(
        "--train-twins",
        default=None,
        help="Optional train twins JSONL file to warn on train/test protocol_id overlap.",
    )
    ev.add_argument("--json", action="store_true", help="Print metrics as JSON.")
    ev.set_defaults(func=_cmd_eval)

    co = sub.add_parser(
        "coexec",
        help="Interleave protocols on one arm/deck with time padding; report duty cycle.",
    )
    co.add_argument("protocols", nargs="+", help="Input protocol JSON or YAML files (or globs).")
    co.add_argument(
        "--group-size", type=int, default=3, help="Protocols per trajectory (default: 3)."
    )
    co.add_argument(
        "--grouping",
        choices=("duration_balanced", "ordered"),
        default="duration_balanced",
        help="How protocols are grouped (default: duration_balanced).",
    )
    co.add_argument(
        "--deck-slots", type=int, default=6, help="Plate positions on the deck (default: 6)."
    )
    co.add_argument(
        "-o", "--output", default=None, help="Write protocol-trajectory/v1 JSONL here."
    )
    co.set_defaults(func=_cmd_coexec)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the twinstep CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
