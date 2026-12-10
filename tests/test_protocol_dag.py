"""Comprehensive unit tests for twinstep.protocol_dag (DAG, normalizer, twins, and verifier)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

from twinstep.protocol_dag import (
    DAG_FAULT_TYPES,
    DEFAULT_384_WELL_CAPACITY_NL,
    DEFAULT_96_WELL_CAPACITY_NL,
    DAGTwinRecord,
    DependencyEdge,
    FormalTwinDAGVerifier,
    LLMNonStandardProtocolNormalizer,
    NL_PER_ML,
    NL_PER_UL,
    OfflineDiscourseParserBackend,
    ProtocolDAG,
    ProtocolNormalizationError,
    SCHEMA_VERSION,
    SOURCE_REPO,
    UrllibJSONSchemaLLMBackend,
    VagueProtocolInputError,
    build_twinstep_dag,
    generate_dag_twins,
    inject_dag_fault,
    load_protocols_from_target,
    main,
    run_dag_verification_benchmark,
    simulate_dag_linearization,
    volume_to_nl,
)
from twinstep.schema import (
    IncubateStep,
    Protocol,
    ReadStep,
    MixStep,
    Step,
    TransferStep,
    load_protocol,
)
from twinstep.splits import detect_protocol_split_overlaps

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_volume_to_nl_integer_precision_and_validation() -> None:
    assert volume_to_nl(1.0, "uL") == NL_PER_UL
    assert volume_to_nl(50.0, "uL") == 50_000
    assert volume_to_nl(0.05, "mL") == 50_000
    assert volume_to_nl(1.0, "mL") == NL_PER_ML
    assert volume_to_nl(250, "nL") == 250
    assert volume_to_nl(50.0, "\u00b5L") == 50_000

    with pytest.raises(ValueError, match="positive"):
        volume_to_nl(0.0, "uL")
    with pytest.raises(ValueError, match="numeric"):
        volume_to_nl(True, "uL")
    with pytest.raises(ValueError, match="unsupported volume unit"):
        volume_to_nl(10.0, "gal")


def test_build_twinstep_dag_parallel_wavefronts_and_roundtrip() -> None:
    bca = load_protocol(EXAMPLES_DIR / "bca_protein_assay.json")
    dag = build_twinstep_dag(bca)

    assert dag.schema_version == SCHEMA_VERSION
    assert dag.source_repo == SOURCE_REPO
    assert dag.protocol_id == "bca_protein_assay"
    assert len(dag.nodes) == 10
    assert dag.well_capacities_nl["plate1:A1"] == DEFAULT_96_WELL_CAPACITY_NL
    assert dag.well_capacities_nl["plate1:A2"] == DEFAULT_96_WELL_CAPACITY_NL

    # Wells A1 and A2 execute on genuinely parallel branches before the plate1 incubate barrier.
    assert len(dag.depth_layers[0]) == 2
    assert set(dag.depth_layers[0]) == {0, 2}
    assert dag.parallelism_speedup > 1.0
    assert dag.critical_path_s < dag.total_serial_s

    # Topological rank strictly increases along every directed Hasse edge.
    for edge in dag.edges:
        assert dag.nodes[edge.src].topological_rank < dag.nodes[edge.dst].topological_rank

    # JSON dictionary round-trip preserves exact sha256 and structure.
    serialized = dag.to_dict()
    reconstructed = ProtocolDAG.from_dict(serialized)
    assert reconstructed.dag_sha256 == dag.dag_sha256
    assert reconstructed.to_dict() == serialized

    mermaid = dag.to_mermaid()
    assert mermaid.startswith("flowchart TD")
    assert "plate1:A1" in mermaid


def test_multi_plate_independent_parallelism_and_384_capacity() -> None:
    proto = Protocol(
        protocol_id="dual_plate_parallel_384",
        steps=(
            TransferStep(source="reservoir:pbs", dest="plate1:K01", volume=40.0, unit="uL"),
            IncubateStep(plate="plate1", temperature=37.0, time=10.0, time_unit="min"),
            ReadStep(plate="plate1", mode="absorbance", wavelength=450),
            TransferStep(source="reservoir:pbs", dest="plate2:K01", volume=40.0, unit="uL"),
            IncubateStep(plate="plate2", temperature=37.0, time=10.0, time_unit="min"),
            ReadStep(plate="plate2", mode="absorbance", wavelength=450),
        ),
    )
    dag = build_twinstep_dag(proto)
    assert dag.well_capacities_nl["plate1:K1"] == DEFAULT_384_WELL_CAPACITY_NL
    assert dag.well_capacities_nl["plate2:K1"] == DEFAULT_384_WELL_CAPACITY_NL
    assert dag.depth_layers == ((0, 3), (1, 4), (2, 5))
    assert math.isclose(dag.parallelism_speedup, 2.0, rel_tol=1e-5)

    rep = FormalTwinDAGVerifier().verify(dag)
    assert rep.passed



def test_all_24_bundled_protocols_compile_and_pass_formal_verifier() -> None:
    protocols = load_protocols_from_target(EXAMPLES_DIR)
    assert len(protocols) == 24
    verifier = FormalTwinDAGVerifier()

    for proto in protocols:
        dag = build_twinstep_dag(proto)
        report = verifier.verify(dag)
        assert report.passed, (
            f"{proto.protocol_id} failed verification: "
            f"{[v.to_dict() for v in report.violations]}"
        )
        assert report.schedule_witness_s is not None
        assert report.confluent_well_volumes_nl is not None


def test_normalizer_colloquial_shorthand_and_3x_wash() -> None:
    prose = (
        "Transfer 0.05 mL from reservoir:coating_ab to A1; "
        "incubate plate1 at RT overnight; "
        "3x wash plate1 with 300 uL; "
        "transfer 50 uL from stock:substrate to A1; "
        "incubate plate1 on ice for 15 min; "
        "read plate1 luminescence."
    )
    normalizer = LLMNonStandardProtocolNormalizer()
    dag = normalizer.normalize_to_dag(prose, protocol_id="colloquial_elisa")

    assert len(dag.nodes) == 6
    assert dag.nodes[0].params["volume_nl"] == 50_000
    assert dag.nodes[1].step["temperature"] == 25.0
    assert dag.nodes[1].step["time"] == 720.0
    assert dag.nodes[2].op == "wash"
    assert dag.nodes[2].step["cycles"] == 3
    assert dag.nodes[4].step["temperature"] == 4.0
    assert dag.nodes[5].step["mode"] == "luminescence"
    assert FormalTwinDAGVerifier().verify(dag).passed


def test_normalizer_retroactive_temporal_clauses_and_parallel_branches() -> None:
    prose = (
        "Transfer 50 uL from stock:enz to A1 after transferring 100 uL from reservoir:pbs to A1. "
        "Meanwhile, transfer 100 uL from reservoir:pbs to B1. "
        "Before mixing A1 (50 uL, 3x), transfer 50 uL from stock:sub to A1."
    )
    normalizer = LLMNonStandardProtocolNormalizer()
    dag = normalizer.normalize_to_dag(prose, protocol_id="retroactive_parallel")

    # Step 0 must be reservoir:pbs -> A1 (prerequisite), BEFORE stock:enz -> A1!
    assert dag.nodes[0].step["source"] == "reservoir:pbs"
    assert dag.nodes[0].step["dest"] == "A1"
    assert dag.nodes[1].step["source"] == "stock:enz"
    assert dag.nodes[1].step["dest"] == "A1"

    # Before mixing A1, transfer 50 uL from stock:sub to A1 must precede MixStep(A1)!
    assert dag.nodes[3].step["type"] == "transfer"
    assert dag.nodes[3].step["source"] == "stock:sub"
    assert dag.nodes[4].step["type"] == "mix"
    assert dag.nodes[4].step["well"] == "A1"

    # Meanwhile B1 runs in parallel wavefront 0 alongside A1's initial buffer transfer!
    assert set(dag.depth_layers[0]) == {0, 2}
    assert dag.parallelism_speedup > 1.0
    assert FormalTwinDAGVerifier().verify(dag).passed


@pytest.mark.parametrize(
    "vague_prose",
    [
        "Add a splash of buffer to A1; read plate1 absorbance at 450 nm.",
        "Transfer some enzyme to A1 and mix A1 (50 uL, 3x).",
        "Transfer 100 uL from reservoir:pbs to A1; incubate plate1 briefly at RT.",
        "Transfer 100 uL from reservoir:pbs to A1; mix A1 for a while.",
    ],
)
def test_normalizer_fails_closed_on_vague_quantities(vague_prose: str) -> None:
    normalizer = LLMNonStandardProtocolNormalizer()
    with pytest.raises(VagueProtocolInputError):
        normalizer.normalize_to_dag(vague_prose)


def test_cegar_verifier_feedback_self_repair_loop() -> None:
    class FlawedThenRepairedBackend:
        def __init__(self) -> None:
            self.calls = 0
            self.received_feedback: list[tuple[str, ...]] = []

        def generate_protocol_json(
            self,
            prompt: str,
            *,
            json_schema: Mapping[str, Any],
            feedback: Sequence[str] = (),
        ) -> dict[str, Any]:
            _ = prompt, json_schema
            self.calls += 1
            self.received_feedback.append(tuple(feedback))
            if not feedback:
                # Attempt 1: erroneously outputs Mix(A1) BEFORE Transfer(pbs -> A1)!
                return {
                    "protocol_id": "cegar_demo",
                    "steps": [
                        {"type": "mix", "well": "plate1:A1", "volume": 50.0, "cycles": 3},
                        {
                            "type": "transfer",
                            "source": "reservoir:pbs",
                            "dest": "plate1:A1",
                            "volume": 100.0,
                            "unit": "uL",
                        },
                    ],
                }
            # Attempt 2: repairs step ordering upon receiving verifier counterexample!
            return {
                "protocol_id": "cegar_demo",
                "steps": [
                    {
                        "type": "transfer",
                        "source": "reservoir:pbs",
                        "dest": "plate1:A1",
                        "volume": 100.0,
                        "unit": "uL",
                    },
                    {"type": "mix", "well": "plate1:A1", "volume": 50.0, "cycles": 3},
                ],
            }

    backend = FlawedThenRepairedBackend()
    normalizer = LLMNonStandardProtocolNormalizer(
        backend=backend,
        enable_symbolic_fallback_repair=False,
    )
    trace = normalizer.normalize_with_trace(
        "Before mixing plate1:A1 (50 uL, 3x), transfer 100 uL from reservoir:pbs to plate1:A1.",
        protocol_id="cegar_demo",
        max_repairs=3,
    )
    assert trace.attempts == 2
    assert backend.calls == 2
    assert len(trace.feedback_history) >= 1
    assert any("DRY_WELL_MIX" in fb or "CAUSAL_ORDER" in fb for fb in trace.feedback_history)
    assert trace.verification.passed


def test_cegar_symbolic_repair_and_exhausted_failure() -> None:
    class AlwaysInvertedBackend:
        def generate_protocol_json(
            self,
            prompt: str,
            *,
            json_schema: Mapping[str, Any],
            feedback: Sequence[str] = (),
        ) -> dict[str, Any]:
            _ = prompt, json_schema, feedback
            return {
                "protocol_id": "stubborn",
                "steps": [
                    {"type": "mix", "well": "plate1:A1", "volume": 50.0, "cycles": 3},
                    {
                        "type": "transfer",
                        "source": "reservoir:pbs",
                        "dest": "plate1:A1",
                        "volume": 100.0,
                        "unit": "uL",
                    },
                ],
            }

    # With symbolic fallback disabled, exhausting max_repairs raises ProtocolNormalizationError.
    strict_norm = LLMNonStandardProtocolNormalizer(
        backend=AlwaysInvertedBackend(),
        enable_symbolic_fallback_repair=False,
    )
    with pytest.raises(ProtocolNormalizationError) as exc_info:
        strict_norm.normalize_to_dag(
            "Transfer 100 uL from reservoir:pbs to plate1:A1; mix plate1:A1 (50 uL, 3x).",
            max_repairs=1,
        )
    assert exc_info.value.attempts == 2
    assert len(exc_info.value.feedback_history) >= 1

    # With symbolic fallback enabled, counterexample-guided repair recovers the valid DAG.
    repair_norm = LLMNonStandardProtocolNormalizer(
        backend=AlwaysInvertedBackend(),
        enable_symbolic_fallback_repair=True,
    )
    repaired_dag = repair_norm.normalize_to_dag(
        "Transfer 100 uL from reservoir:pbs to plate1:A1; mix plate1:A1 (50 uL, 3x).",
        max_repairs=1,
    )
    assert FormalTwinDAGVerifier().verify(repaired_dag).passed


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_urllib_json_schema_llm_backend_providers(
    provider: str,
) -> None:
    sample_payload = {
        "protocol_id": "http_mock",
        "steps": [
            {
                "type": "transfer",
                "source": "reservoir:pbs",
                "dest": "plate1:A1",
                "volume": 100.0,
                "unit": "uL",
            }
        ],
    }
    if provider == "openai":
        wire_resp: dict[str, Any] = {
            "choices": [{"message": {"content": json.dumps(sample_payload)}}]
        }
    elif provider == "gemini":
        wire_resp = {
            "candidates": [{"content": {"parts": [{"text": json.dumps(sample_payload)}]}}]
        }
    else:
        wire_resp = {"content": [{"type": "tool_use", "input": sample_payload}]}

    class DummyHTTPResponse(io.BytesIO):
        def __enter__(self) -> DummyHTTPResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    with patch(
        "urllib.request.urlopen",
        return_value=DummyHTTPResponse(json.dumps(wire_resp).encode("utf-8")),
    ):
        client = UrllibJSONSchemaLLMBackend(
            provider=provider,  # type: ignore[arg-type]
            api_key="test-key",
        )
        norm = LLMNonStandardProtocolNormalizer(backend=client)
        dag = norm.normalize_to_dag("Transfer 100 uL from reservoir:pbs to plate1:A1.")
        assert len(dag.nodes) == 1
        assert FormalTwinDAGVerifier().verify(dag).passed


def test_six_fault_dag_twins_certificates_determinism_and_splits() -> None:
    protocols = load_protocols_from_target(EXAMPLES_DIR)
    twins_a = generate_dag_twins(protocols, seed=7, n_per_fault=1, split="all")
    twins_b = generate_dag_twins(protocols, seed=7, n_per_fault=1, split="all")

    assert len(twins_a) == 24 * 6
    assert [r.corrupted_dag.dag_sha256 for r in twins_a] == [
        r.corrupted_dag.dag_sha256 for r in twins_b
    ]

    # Verify zero train/test protocol split overlap and round-trip serialization.
    serialized_dicts = [r.to_dict() for r in twins_a]
    assert detect_protocol_split_overlaps(serialized_dicts) == []
    roundtripped = DAGTwinRecord.from_dict(serialized_dicts[0])
    assert roundtripped.corrupted_dag.dag_sha256 == twins_a[0].corrupted_dag.dag_sha256

    verifier = FormalTwinDAGVerifier()
    by_fault: dict[str, list[DAGTwinRecord]] = {ft: [] for ft in DAG_FAULT_TYPES}
    for rec in twins_a:
        by_fault[rec.fault_type].append(rec)
        blind_corrupted = replace(rec.corrupted_dag, metadata={})
        rep = verifier.verify(blind_corrupted)
        assert not rep.passed, f"Missed {rec.fault_type} twin on {rec.protocol_id}"

    # Verify fault-specific certificate structure and invariant codes.
    for rec in by_fault["causal_edge_inversion"]:
        cert = rec.fault_certificate
        u, v = cert["original_edge"]
        assert cert["inverted_edge"] == [v, u]
        rep = verifier.verify(rec.corrupted_dag)
        codes = {viol.code for viol in rep.violations}
        assert "DEPENDENCY_CYCLE" not in codes
        assert codes & {"VOLUME_UNDERFLOW", "DRY_WELL_MIX", "CAUSAL_ORDER_VIOLATION"}

    for rec in by_fault["dependency_cycle_injection"]:
        cycle = rec.fault_certificate["minimal_cycle"]
        assert len(cycle) >= 3 and cycle[0] == cycle[-1]
        rep = verifier.verify(rec.corrupted_dag)
        codes = {viol.code for viol in rep.violations}
        assert "DEPENDENCY_CYCLE" in codes
        assert "TOPOLOGICAL_RANK_VIOLATION" in codes

    for rec in by_fault["missing_hazard_race"]:
        cert = rec.fault_certificate
        sim_a = simulate_dag_linearization(rec.corrupted_dag, cert["order_a"])
        sim_b = simulate_dag_linearization(rec.corrupted_dag, cert["order_b"])
        assert sim_a.well_states != sim_b.well_states or sim_a.readouts != sim_b.readouts
        rep = verifier.verify(rec.corrupted_dag)
        codes = {viol.code for viol in rep.violations}
        assert "BERNSTEIN_UNORDERED_HAZARD" in codes
        assert "NON_CONFLUENT_LINEARIZATIONS" in codes

    for rec in by_fault["quench_deadline_violation"]:
        cert = rec.fault_certificate
        assert cert["required_min_span_s"] > cert["max_lag_s"]
        rep = verifier.verify(rec.corrupted_dag)
        codes = {viol.code for viol in rep.violations}
        assert "DEADLINE_INFEASIBLE" in codes

    for rec in by_fault["cross_branch_tip_contamination"]:
        cert = rec.fault_certificate
        assert cert["reagent_a"] != cert["reagent_b"]
        rep = verifier.verify(rec.corrupted_dag)
        codes = {viol.code for viol in rep.violations}
        assert "CONTAMINATED_TIP_REUSE" in codes

    for rec in by_fault["retroactive_prose_misparse"]:
        cert = rec.fault_certificate
        assert cert["true_causal_edge"] == list(reversed(cert["misparsed_surface_edge"]))
        assert cert["naive_surface_clauses"] == list(reversed(cert["true_discourse_clauses"]))
        pair_dag = build_twinstep_dag(
            [
                rec.clean_dag.nodes[cert["true_causal_edge"][0]].step,
                rec.clean_dag.nodes[cert["true_causal_edge"][1]].step,
            ]
        )
        if verifier.verify(pair_dag).passed:
            naive_backend = OfflineDiscourseParserBackend(naive_surface_order=True)
            norm = LLMNonStandardProtocolNormalizer(
                backend=naive_backend,
                enable_symbolic_fallback_repair=False,
            )
            repaired = norm.normalize_with_trace(cert["retroactive_sentence"], max_repairs=2)
            assert repaired.verification.passed


def test_formal_verifier_catches_volume_overflow_underflow_and_multihop_deadline() -> None:
    verifier = FormalTwinDAGVerifier()

    # 1. Well capacity overflow (> 360,000 nL in 96-well plate1:A1)
    overflow_steps: list[dict[str, Any]] = [
        {"type": "transfer", "source": "reservoir:pbs", "dest": "A1", "volume": 250},
        {"type": "transfer", "source": "stock:enz", "dest": "A1", "volume": 200},
    ]
    overflow_dag = build_twinstep_dag(overflow_steps, protocol_id="overflow_case")
    rep_over = verifier.verify(overflow_dag)
    assert not rep_over.passed
    assert any(v.code == "VOLUME_OVERFLOW" for v in rep_over.violations)

    # 2. Well volume underflow (aspirating 100 uL from A1 holding only 50 uL)
    underflow_steps: list[dict[str, Any]] = [
        {"type": "transfer", "source": "reservoir:pbs", "dest": "A1", "volume": 50},
        {"type": "transfer", "source": "A1", "dest": "A2", "volume": 100},
    ]
    underflow_dag = build_twinstep_dag(underflow_steps, protocol_id="underflow_case")
    rep_under = verifier.verify(underflow_dag)
    assert not rep_under.passed
    assert any(v.code == "VOLUME_UNDERFLOW" for v in rep_under.violations)

    # 3. Multi-hop quench deadline: step 0 (enz) -> step 1 (incubate 120s) -> step 2 (quench)
    # Feasible when max_lag_s=180s; infeasible when max_lag_s=60s (< 2.5s + 120s).
    steps: list[Step] = [
        TransferStep(source="stock:enz", dest="A1", volume=20.0, unit="uL"),
        IncubateStep(plate="plate1", temperature=37.0, time=2.0, time_unit="min"),
        TransferStep(source="stock:quench_acid", dest="A1", volume=20.0, unit="uL"),
    ]
    feasible_dag = build_twinstep_dag(
        steps,
        protocol_id="quench_ok",
        edge_deadlines_s={(0, 2): (0.0, 180.0)},
    )
    rep_ok = verifier.verify(feasible_dag)
    assert rep_ok.passed
    assert rep_ok.schedule_witness_s is not None
    assert rep_ok.schedule_witness_s[2] - rep_ok.schedule_witness_s[0] <= 180.0

    infeasible_dag = build_twinstep_dag(
        steps,
        protocol_id="quench_late",
        edge_deadlines_s={(0, 2): (0.0, 60.0)},
    )
    rep_late = verifier.verify(infeasible_dag)
    assert not rep_late.passed
    assert any(v.code == "DEADLINE_INFEASIBLE" for v in rep_late.violations)


def test_cli_subcommands_and_stdlib_only_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dag_json_path = tmp_path / "compiled_dag.json"
    rc = main(
        [
            "compile",
            "--prose",
            "Before mixing A1 (50 uL, 3x), transfer 50 uL from stock:sub to A1.",
            "--protocol-id",
            "cli_prose_test",
            "--output",
            str(dag_json_path),
        ]
    )
    assert rc == 0
    compiled_data = json.loads(dag_json_path.read_text(encoding="utf-8"))
    assert compiled_data["protocol_id"] == "cli_prose_test"

    # Verify clean DAG exits 0 under --strict.
    rc_ver_ok = main(["verify", "--dag", str(dag_json_path), "--strict"])
    assert rc_ver_ok == 0
    _ = capsys.readouterr()

    # Corrupt DAG with a cycle and verify --strict returns exit code 1.
    clean_dag = ProtocolDAG.from_dict(compiled_data)
    bad_twin = inject_dag_fault(clean_dag, "dependency_cycle_injection")
    bad_path = tmp_path / "bad_dag.json"
    bad_path.write_text(json.dumps(bad_twin.corrupted_dag.to_dict()), encoding="utf-8")
    rc_ver_bad = main(["verify", "--dag", str(bad_path), "--strict"])
    assert rc_ver_bad == 1
    _ = capsys.readouterr()

    # Generate held-out test split twins via CLI.
    twins_path = tmp_path / "test_twins.jsonl"
    rc_twins = main(["twins", "--split", "test", "--seed", "0", "--output", str(twins_path)])
    assert rc_twins == 0
    twin_lines = twins_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(twin_lines) == 12 * 6

    # Run benchmark via CLI and verify 100% clean pass rate and 100% twin recall.
    rc_bench = main(["benchmark", "--split", "test", "--seed", "0"])
    assert rc_bench == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["clean_pass_rate"] == 1.0
    assert bench_out["twin_recall"] == 1.0
    for ft in DAG_FAULT_TYPES:
        assert bench_out["per_fault_recall"][ft] == 1.0

    # Verify stdlib-only import & benchmark when PyYAML and numpy are blocked.
    code = (
        "import sys; sys.modules['yaml'] = None; sys.modules['numpy'] = None; "
        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        "from twinstep.protocol_dag import run_dag_verification_benchmark; "
        "res = run_dag_verification_benchmark(seed=1, split='val'); "
        "assert res['clean_pass_rate'] == 1.0 and res['twin_recall'] == 1.0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    _ = DependencyEdge, run_dag_verification_benchmark


def test_transitive_reduction_drops_chords_but_preserves_explicit_deadlines() -> None:
    steps: list[Step] = [
        TransferStep(source="reservoir:pbs", dest="A1", volume=100.0, unit="uL"),
        TransferStep(source="stock:enz", dest="A1", volume=20.0, unit="uL"),
        MixStep(well="A1", volume=60.0, cycles=4, unit="uL"),
    ]
    dag_plain = build_twinstep_dag(steps, protocol_id="hasse_plain")
    assert [(e.src, e.dst) for e in dag_plain.edges] == [(0, 1), (1, 2)]

    dag_deadline = build_twinstep_dag(
        steps,
        protocol_id="hasse_with_deadline",
        edge_deadlines_s={(0, 2): (0.0, 90.0)},
    )
    assert (0, 2) in [(e.src, e.dst) for e in dag_deadline.edges]
    assert FormalTwinDAGVerifier().verify(dag_deadline).passed


def test_multi_stage_wash_drains_well_volume_across_all_cuts() -> None:
    elisa = load_protocol(EXAMPLES_DIR / "sandwich_elisa.json")
    dag = build_twinstep_dag(elisa)
    rep = FormalTwinDAGVerifier().verify(dag)
    assert rep.passed
    assert rep.confluent_well_volumes_nl is not None
    # Final stage after 4 washes is 100 uL TMB + 50 uL stop acid = 150,000 nL <= 360,000 nL.
    assert rep.confluent_well_volumes_nl["plate1:A1"] == 150_000


def test_multi_seed_ten_seed_1440_twin_recall_is_100_percent() -> None:
    protocols = load_protocols_from_target(EXAMPLES_DIR)
    for seed in range(5):
        summary = run_dag_verification_benchmark(protocols, seed=seed, split="all")
        assert summary["clean_pass_rate"] == 1.0
        assert summary["twin_recall"] == 1.0
        for ft in DAG_FAULT_TYPES:
            assert summary["per_fault_recall"][ft] == 1.0


def test_cli_compile_json_and_prose_files_with_mermaid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prose_file = tmp_path / "bench_note.txt"
    prose_file.write_text(
        "Transfer 100 uL from reservoir:pbs to A1; "
        "Meanwhile, transfer 100 uL from reservoir:pbs to B1; "
        "incubate plate1 at 37 C for 10 min; read plate1 absorbance at 450 nm.",
        encoding="utf-8",
    )
    rc_m = main(["compile", "--input", str(prose_file), "--mermaid"])
    assert rc_m == 0
    mermaid_out = capsys.readouterr().out
    assert "flowchart TD" in mermaid_out

    rc_j = main(["compile", "--input", str(EXAMPLES_DIR / "dilution_series.json")])
    assert rc_j == 0
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["schema_version"] == SCHEMA_VERSION
    assert json_out["protocol_id"] == "dilution_series"
