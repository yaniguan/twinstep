"""Unit tests for the protocol git revision & bugfix history pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

from twinstep.history_pipeline import (
    FAULT_TAXONOMY,
    HistoryLicenseError,
    ProtocolHistoryPipeline,
    extract_protocol_ir,
    harvest_local_git_repo,
    main as history_cli_main,
    parse_bioprobench_history_records,
    parse_git_log_patch,
    parse_github_commits_json,
    split_by_protocol_lineage,
    verify_history_provenance,
    verify_zero_lineage_leakage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_provenance_gate_rejects_unasserted_and_opentrons_protocols() -> None:
    with pytest.raises(HistoryLicenseError, match="UNASSERTED"):
        verify_history_provenance("https://github.com/example/repo", "UNASSERTED")

    with pytest.raises(HistoryLicenseError, match="Opentrons/Protocols"):
        verify_history_provenance(
            "https://github.com/Opentrons/Protocols",
            "Apache-2.0",
        )

    with pytest.raises(HistoryLicenseError, match="cannot be used for training"):
        verify_history_provenance(
            "https://github.com/YuyangSunshine/bioprobench",
            "CC-BY-NC-4.0",
            for_training=True,
        )

    eval_prov = verify_history_provenance(
        "https://github.com/YuyangSunshine/bioprobench",
        "CC-BY-NC-4.0",
        for_training=False,
    )
    assert eval_prov.eval_only is True

    train_prov = verify_history_provenance(
        "https://github.com/Opentrons/opentrons",
        "Apache-2.0",
        for_training=True,
    )
    assert train_prov.eval_only is False


def test_python_ast_commit_diff_mining_all_six_fault_categories() -> None:
    gh_commits: list[dict[str, Any]] = [
        # 1. volume_error (50 -> 100 uL)
        {
            "sha": "1111111111111111111111111111111111111111",
            "parents": [{"sha": "0000000000000000000000000000000000000001"}],
            "commit": {
                "message": "fix: correct mastermix transfer volume to 100 uL",
                "author": {"date": "2026-01-10T12:00:00Z"},
            },
            "files": [
                {
                    "filename": "protocols/pcr_vol.py",
                    "status": "modified",
                    "patch": (
                        "@@ -5,4 +5,4 @@ def run(protocol):\n"
                        "     plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
                        "     res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
                        "-    p300.transfer(50, res['A1'], plate['A1'], new_tip='always')\n"
                        "+    p300.transfer(100, res['A1'], plate['A1'], new_tip='always')\n"
                    ),
                }
            ],
        },
        # 2. well_or_slot_error (plate['A2'] -> plate['B1'])
        {
            "sha": "2222222222222222222222222222222222222222",
            "parents": [{"sha": "0000000000000000000000000000000000000002"}],
            "commit": {
                "message": "fix: dispense sample into well B1 instead of A2",
                "author": {"date": "2026-01-11T12:00:00Z"},
            },
            "files": [
                {
                    "filename": "protocols/elisa_well.py",
                    "status": "modified",
                    "patch": (
                        "@@ -5,4 +5,4 @@ def run(protocol):\n"
                        "     plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
                        "     res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
                        "-    p300.transfer(75, res['A1'], plate['A2'], new_tip='always')\n"
                        "+    p300.transfer(75, res['A1'], plate['B1'], new_tip='always')\n"
                    ),
                }
            ],
        },
        # 3. temperature_or_time_error (set_temperature 25 -> 37 C)
        {
            "sha": "3333333333333333333333333333333333333333",
            "parents": [{"sha": "0000000000000000000000000000000000000003"}],
            "commit": {
                "message": "fix: set incubation temperature to 37 C",
                "author": {"date": "2026-01-12T12:00:00Z"},
            },
            "files": [
                {
                    "filename": "protocols/temp_assay.py",
                    "status": "modified",
                    "patch": (
                        "@@ -5,4 +5,4 @@ def run(protocol):\n"
                        "     temp_mod = protocol.load_module('temperature module gen2', 3)\n"
                        "-    temp_mod.set_temperature(25)\n"
                        "+    temp_mod.set_temperature(37)\n"
                        "     protocol.delay(minutes=10)\n"
                    ),
                }
            ],
        },
        # 4. missing_or_swapped_step (added missing mix step)
        {
            "sha": "4444444444444444444444444444444444444444",
            "parents": [{"sha": "0000000000000000000000000000000000000004"}],
            "commit": {
                "message": "fix: add missing post-dispense mix step",
                "author": {"date": "2026-01-13T12:00:00Z"},
            },
            "files": [
                {
                    "filename": "protocols/missing_mix.py",
                    "status": "modified",
                    "patch": (
                        "@@ -5,4 +5,5 @@ def run(protocol):\n"
                        "     plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
                        "     res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
                        "     p300.transfer(100, res['A1'], plate['A1'], new_tip='once')\n"
                        "+    p300.mix(5, 80, plate['A1'])\n"
                    ),
                }
            ],
        },
        # 5. tip_contamination_error (new_tip='never' -> new_tip='always')
        {
            "sha": "5555555555555555555555555555555555555555",
            "parents": [{"sha": "0000000000000000000000000000000000000005"}],
            "commit": {
                "message": "fix: prevent sample cross-contamination with new_tip='always'",
                "author": {"date": "2026-01-14T12:00:00Z"},
            },
            "files": [
                {
                    "filename": "protocols/tip_fix.py",
                    "status": "modified",
                    "patch": (
                        "@@ -5,4 +5,4 @@ def run(protocol):\n"
                        "     plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
                        "     res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
                        "-    p300.transfer(50, res['A1'], plate['A1'], new_tip='never')\n"
                        "+    p300.transfer(50, res['A1'], plate['A1'], new_tip='always')\n"
                    ),
                }
            ],
        },
        # 6. reagent_error (define_liquid / load_liquid changed from wash_buf to substrate_tmb)
        {
            "sha": "6666666666666666666666666666666666666666",
            "parents": [{"sha": "0000000000000000000000000000000000000006"}],
            "commit": {
                "message": "fix: load TMB substrate instead of PBS wash buffer in A1",
                "author": {"date": "2026-01-15T12:00:00Z"},
            },
            "files": [
                {
                    "filename": "protocols/reagent_fix.py",
                    "status": "modified",
                    "before_content": (
                        "def run(protocol):\n"
                        "    plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
                        "    res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
                        "    wash_buf = protocol.define_liquid('PBS Wash')\n"
                        "    res['A1'].load_liquid(liquid=wash_buf, volume=5000)\n"
                        "    p300.transfer(100, res['A1'], plate['A1'], new_tip='always')\n"
                    ),
                    "after_content": (
                        "def run(protocol):\n"
                        "    plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
                        "    res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
                        "    tmb = protocol.define_liquid('TMB Substrate')\n"
                        "    res['A1'].load_liquid(liquid=tmb, volume=5000)\n"
                        "    p300.transfer(100, res['A1'], plate['A1'], new_tip='always')\n"
                    ),
                }
            ],
        },
    ]

    revs = parse_github_commits_json(
        gh_commits,
        repo_url="https://github.com/Opentrons/opentrons",
        spdx_license="Apache-2.0",
    )
    pipeline = ProtocolHistoryPipeline(for_training=True)
    twins = pipeline.mine_revisions(revs)

    assert len(twins) == 6
    by_file = {t.file_path: t for t in twins}
    assert by_file["protocols/pcr_vol.py"].bug_category == "volume_error"
    assert by_file["protocols/elisa_well.py"].bug_category == "well_or_slot_error"
    assert by_file["protocols/temp_assay.py"].bug_category == "temperature_or_time_error"
    assert by_file["protocols/missing_mix.py"].bug_category == "missing_or_swapped_step"
    assert by_file["protocols/tip_fix.py"].bug_category == "tip_contamination_error"
    assert by_file["protocols/reagent_fix.py"].bug_category == "reagent_error"
    assert {t.bug_category for t in twins} == set(FAULT_TAXONOMY)


def test_formatting_comment_and_docstring_only_commits_are_rejected() -> None:
    patch_log = (
        "commit aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "Parent: 0000000000000000000000000000000000000000\n"
        "Author: Lab Bot <bot@example.org>\n"
        "Date: 2026-02-01T10:00:00Z\n"
        "\n"
        "    style: add docstrings and comments only\n"
        "\n"
        "diff --git a/protocols/clean.py b/protocols/clean.py\n"
        "--- a/protocols/clean.py\n"
        "+++ b/protocols/clean.py\n"
        "@@ -1,5 +1,8 @@\n"
        "+'''Protocol module docstring.'''\n"
        " def run(protocol):\n"
        "+    '''Run assay.'''\n"
        "+    # Pure comment addition\n"
        "     plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)\n"
        "     res = protocol.load_labware('nest_12_reservoir_15ml', 2)\n"
        "-    p300.transfer(50, res['A1'], plate['A1'])\n"
        "+    p300.transfer(50,  res['A1'],  plate['A1'])  # whitespace tweak\n"
    )
    revs = parse_git_log_patch(
        patch_log,
        repo_url="https://github.com/Opentrons/opentrons",
        spdx_license="Apache-2.0",
    )
    assert len(revs) == 1
    pipeline = ProtocolHistoryPipeline(for_training=True)
    twins = pipeline.mine_revisions(revs)
    assert twins == []
    assert pipeline.filtered_non_operational_count == 1


def test_yaml_and_json_revision_alignment_without_pyyaml_and_bioprobench() -> None:
    yaml_before = (
        "protocol_id: elisa_yaml\n"
        "steps:\n"
        "  - type: transfer\n"
        "    source: reservoir:coating_ab\n"
        "    dest: plate1:A1\n"
        "    volume: 100\n"
        "    unit: uL\n"
        "  - type: read\n"
        "    plate: plate1\n"
        "    mode: absorbance\n"
        "    wavelength: 450\n"
        "  - type: incubate\n"
        "    plate: plate1\n"
        "    temperature: 37\n"
        "    time: 30\n"
        "    time_unit: min\n"
    )
    yaml_after = (
        "protocol_id: elisa_yaml\n"
        "steps:\n"
        "  - type: transfer\n"
        "    source: reservoir:coating_ab\n"
        "    dest: plate1:A1\n"
        "    volume: 100\n"
        "    unit: uL\n"
        "  - type: incubate\n"
        "    plate: plate1\n"
        "    temperature: 37\n"
        "    time: 30\n"
        "    time_unit: min\n"
        "  - type: read\n"
        "    plate: plate1\n"
        "    mode: absorbance\n"
        "    wavelength: 450\n"
    )

    # Verify stdlib YAML fallback works even when PyYAML is absent (CI test-stdlib-only)
    with patch.dict(sys.modules, {"yaml": None}):
        ops_before = extract_protocol_ir(yaml_before, "assay.yaml")
        ops_after = extract_protocol_ir(yaml_after, "assay.yaml")
        assert len(ops_before) == 3
        assert len(ops_after) == 3

        gh_yaml_swap = [
            {
                "sha": "abababababababababababababababababababab",
                "parents": [{"sha": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"}],
                "commit": {
                    "message": "fix: swap incubate before plate read",
                    "author": {"date": "2026-03-01T00:00:00Z"},
                },
                "files": [
                    {
                        "filename": "protocols/assay.yaml",
                        "status": "modified",
                        "before_content": yaml_before,
                        "after_content": yaml_after,
                    }
                ],
            }
        ]
        revs = parse_github_commits_json(
            gh_yaml_swap,
            repo_url="https://example.org/lab/yaml-protocols",
            spdx_license="MIT",
        )
        pipeline = ProtocolHistoryPipeline(for_training=True)
        twins = pipeline.mine_revisions(revs)
        assert len(twins) == 1
        assert twins[0].bug_category == "missing_or_swapped_step"
        assert twins[0].twinstep_label == "swap_order"
        assert twins[0].fault_step_indices == (1, 2)

    # Also test BioProBench ERR revision ingestion
    bpb_items = [
        {
            "id": "err_001",
            "corrupted_text": "Transfer 500 mL of lysis buffer into well A1.",
            "corrected_text": "Transfer 500 uL of lysis buffer into well A1.",
            "is_correct": False,
            "error_description": "Unit typo mL vs uL",
        },
        {
            "id": "err_clean",
            "corrupted_text": "Incubate at 37 C for 15 min.",
            "corrected_text": "Incubate at 37 C for 15 min.",
            "is_correct": True,
        },
    ]
    bpb_revs = parse_bioprobench_history_records(
        bpb_items,
        spdx_license="CC-BY-4.0",
        for_training=True,
    )
    assert len(bpb_revs) == 1
    bpb_twins = ProtocolHistoryPipeline(for_training=True).mine_revisions(bpb_revs)
    assert len(bpb_twins) == 1
    assert bpb_twins[0].bug_category == "volume_error"
    assert bpb_twins[0].twinstep_label == "wrong_unit"


def test_local_git_repo_harvest_rename_lineage_and_split_guard(tmp_path: Path) -> None:
    repo_dir = tmp_path / "mini_proto_repo"
    repo_dir.mkdir()

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            check=True,
            capture_output=True,
            text=True,
        )

    _git("init")
    _git("config", "user.email", "test@example.org")
    _git("config", "user.name", "Test Bot")

    # Create 12 distinct protocol files with multiple revisions + rename on proto_00
    for p_idx in range(12):
        f_path = repo_dir / f"proto_{p_idx:02d}.json"
        v1 = {
            "protocol_id": f"p_{p_idx:02d}",
            "steps": [
                {
                    "type": "transfer",
                    "source": "reservoir:buf",
                    "dest": "plate1:A1",
                    "volume": 20.0,
                    "unit": "uL",
                },
                {
                    "type": "incubate",
                    "plate": "plate1",
                    "temperature": 25.0,
                    "time": 10.0,
                    "time_unit": "min",
                },
            ],
        }
        f_path.write_text(json.dumps(v1, indent=2) + "\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "initial commit")

    # Revision 2 on all 12 files (volume bugfix)
    for p_idx in range(12):
        f_path = repo_dir / f"proto_{p_idx:02d}.json"
        data = json.loads(f_path.read_text(encoding="utf-8"))
        data["steps"][0]["volume"] = 50.0
        f_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "fix: update transfer volume to 50 uL")

    # Rename proto_00.json -> proto_00_renamed.json AND fix temperature (must keep same lineage_id!)
    _git("mv", "proto_00.json", "proto_00_renamed.json")
    renamed_path = repo_dir / "proto_00_renamed.json"
    r_data = json.loads(renamed_path.read_text(encoding="utf-8"))
    r_data["steps"][1]["temperature"] = 37.0
    renamed_path.write_text(json.dumps(r_data, indent=2) + "\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "fix: rename and set incubate temperature to 37 C")

    revs = harvest_local_git_repo(
        repo_dir,
        repo_url="https://example.org/org/mini_proto_repo",
        spdx_license="MIT",
    )
    pipeline = ProtocolHistoryPipeline(for_training=True)
    twins = pipeline.mine_revisions(revs)
    assert len(twins) == 13  # 12 volume fixes + 1 renamed temperature fix

    # Verify proto_00.json and proto_00_renamed.json share the exact same lineage_id and split!
    p0_twins = [t for t in twins if t.file_path.startswith("proto_00")]
    assert len(p0_twins) == 2
    assert p0_twins[0].lineage_id == p0_twins[1].lineage_id
    assert p0_twins[0].split == p0_twins[1].split

    grouped = split_by_protocol_lineage(twins)
    assert sum(len(v) for v in grouped.values()) == 13

    out_jsonl = tmp_path / "twins.jsonl"
    rc = history_cli_main(
        [
            "--git-repo",
            str(repo_dir),
            "--repo-url",
            "https://example.org/org/mini_proto_repo",
            "--license",
            "MIT",
            "--output",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    exported = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(exported) == 13
    verify_zero_lineage_leakage(exported)

    # Artificial lineage split leakage must raise ValueError
    leaked = [dict(exported[0]), dict(exported[0])]
    leaked[0]["split"] = "train"
    leaked[1]["split"] = "test"
    with pytest.raises(ValueError, match="leakage"):
        verify_zero_lineage_leakage(leaked)

    # Test fetch_protocol_history.py CLI with --offline --local-repo
    fetch_script = REPO_ROOT / "scripts" / "fetch_protocol_history.py"
    hist_cache = tmp_path / "history_cache"
    proc = subprocess.run(
        [
            sys.executable,
            str(fetch_script),
            "--data-dir",
            str(hist_cache),
            "--offline",
            "--local-repo",
            str(repo_dir),
            "--local-license",
            "MIT",
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    manifest = json.loads((hist_cache / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["export"]["exported_twins"] == 13
    assert len(manifest["export"]["sha256"]) == 64
