"""Duty cycle, time padding and multi-protocol co-execution trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from twinstep.cli import main
from twinstep.coexec import (
    TRAJECTORY_SCHEMA,
    check_trajectory,
    coexecute,
    duty_cycle,
    group_protocols,
    padding_class,
    plan_protocol,
    tight_followers,
)
from twinstep.schema import load_protocol

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load(name: str) -> tuple:  # type: ignore[type-arg]
    return load_protocol(EXAMPLES_DIR / f"{name}.json").steps


def test_padding_classes_on_examples() -> None:
    quench = _load("enzyme_quench_kinetics")
    assert padding_class(quench, 6) == "tight_window"
    # both quench additions are coupled to the end of the incubation
    assert tight_followers(quench, 6) == [7, 8, 9, 10]
    elisa = _load("sandwich_elisa")
    tight = [i for i in range(len(elisa)) if padding_class(elisa, i) == "tight_window"]
    assert tight and all(padding_class(elisa, i) is not None for i in tight)
    overnight = _load("cell_viability_luminescent")
    assert "flexible_hold" in {padding_class(overnight, i) for i in range(len(overnight))}
    assert padding_class(quench, 0) is None


def test_single_protocol_duty_cycle() -> None:
    bca = duty_cycle(_load("bca_protein_assay"))
    dil = duty_cycle(_load("dilution_series"))
    assert bca["duty_cycle"] < 0.1 < 0.5 < dil["duty_cycle"]
    assert bca["arm_s"] + bca["passive_s"] == pytest.approx(bca["span_s"])


def test_coexec_is_valid_faster_than_serial_and_keeps_tight_windows() -> None:
    names = ["enzyme_quench_kinetics", "bca_protein_assay", "plasmid_miniprep_elution"]
    protos = {n: _load(n) for n in names}
    res = coexecute(protos, deck_slots=6)
    m = res.metrics
    assert m["speedup_vs_serial"] > 1.2
    assert m["makespan_s"] >= max(v["span_s"] for v in m["per_protocol"].values())
    assert m["arm_utilization"] > m["arm_utilization_serial"]
    assert m["n_tight_windows"] >= 2
    plans = [plan_protocol(n, protos[n]) for n in names]
    assert check_trajectory(plans, res.ops, res.capacities, 6) == []
    # the quench additions start exactly when the plate comes out of the incubator
    q = sorted((o for o in res.ops if o.protocol_id == names[0]), key=lambda o: o.start_s)
    unload = next(o for o in q if o.kind == "unload" and o.step_index == 6)
    first_follow = next(o for o in q if o.step_index == 7)
    assert first_follow.start_s == pytest.approx(unload.end_s)
    # arm never double-booked
    arm = sorted((o.start_s, o.end_s) for o in res.ops if o.resource == "arm")
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(arm, arm[1:]))


def test_checker_detects_violations_and_deck_limit_serializes() -> None:
    names = ["wash_and_read", "dilution_series"]
    protos = {n: _load(n) for n in names}
    plans = [plan_protocol(n, protos[n]) for n in names]
    res = coexecute(protos, deck_slots=6)
    for op in res.ops:
        op.start_s = 0.0
    errs = check_trajectory(plans, res.ops, res.capacities, 6)
    assert any("over capacity" in e for e in errs) and any("before dependency" in e for e in errs)

    serial = coexecute(protos, deck_slots=1)
    assert serial.metrics["speedup_vs_serial"] == pytest.approx(1.0)


def test_trajectory_export_and_grouping(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    protos = {n: _load(n) for n in ["mix_incubate_read", "wash_and_read"]}
    d = coexecute(protos, trajectory_id="t").to_dict()
    assert d["schema"] == TRAJECTORY_SCHEMA and d["time_unit"] == "s"
    assert d["capacities"]["bench"] is None
    assert [e["t_start"] for e in d["events"]] == sorted(e["t_start"] for e in d["events"])
    assert "P1 = mix_incubate_read" in d["text"]
    json.dumps(d)

    groups = group_protocols(
        {n: _load(n) for n in ["sandwich_elisa", "dilution_series", "wash_and_read"]}, 2
    )
    assert groups[0] == ["wash_and_read", "dilution_series"]

    out = tmp_path / "traj.jsonl"
    inputs = [str(p) for p in sorted(EXAMPLES_DIR.glob("*.json"))]
    assert main(["coexec", *inputs, "--group-size", "3", "-o", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(summary) == -(-len(inputs) // 3)
    assert all(r["metrics"]["speedup_vs_serial"] >= 1.0 for r in rows)
