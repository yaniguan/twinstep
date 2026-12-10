"""Protocol git revision and bugfix history pipeline (`twinstep.history_pipeline`).

Mines real historical protocol commits (Python API v2 AST, YAML, JSON, and BioProBench ERR)
into verified ``(buggy_protocol, fixed_protocol, step_diff, fault_taxonomy)`` twins:

1. Git Log / Commit-Diff Harvester & Fail-Closed Provenance/License Gate.
2. Step-Level AST & IR Diff Aligner (LCS alignment + 6-class empirical fault taxonomy).
3. Lineage-Safe Splitter (``split_by_protocol_lineage`` — zero cross-split revision leakage).
4. Canonical Twin JSONL Exporter with full commit provenance.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import textwrap
from typing import Any, Literal

from twinstep.open_datasets import DatasetLicenseError
from twinstep.schema import (
    IncubateStep,
    MixStep,
    ReadStep,
    TimeUnit,
    TransferStep,
    VolumeUnit,
    WashStep,
    _parse_simple_yaml,
    is_bare_well,
)
from twinstep.splits import SplitName

FaultCategory = Literal[
    "volume_error",
    "well_or_slot_error",
    "temperature_or_time_error",
    "missing_or_swapped_step",
    "tip_contamination_error",
    "reagent_error",
]

FAULT_TAXONOMY: tuple[FaultCategory, ...] = (
    "volume_error",
    "well_or_slot_error",
    "temperature_or_time_error",
    "missing_or_swapped_step",
    "tip_contamination_error",
    "reagent_error",
)

ALLOWED_TRAINING_LICENSES: frozenset[str] = frozenset(
    {
        "APACHE-2.0",
        "MIT",
        "CC-BY-4.0",
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "CC0-1.0",
    }
)

EVAL_ONLY_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-NC-4.0",
    }
)

REJECTED_LICENSES: frozenset[str] = frozenset(
    {
        "",
        "UNASSERTED",
        "NOASSERTION",
        "NONE",
        "UNKNOWN",
        "PROPRIETARY",
    }
)

BLOCKED_REPO_PATTERNS: tuple[str, ...] = (
    "opentrons/protocols",
    "protocols.opentrons.com",
    "/protobuilds/",
)

_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".py", ".yaml", ".yml", ".json"})
_SPLIT_ORDER: tuple[SplitName, ...] = ("train", "val", "test")
_WELL_COORD_RE = re.compile(r"^[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4])$")
_VOL_TEXT_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>uL|ul|\u03bcL|\u03bcl|\u00b5L|\u00b5l|mL|ml)\b"
)
_TEMP_TEXT_RE = re.compile(r"(?P<temp>-?\d+(?:\.\d+)?)\s*(?:\^\s*)?(?:\u00b0\s*C|deg\s*C|C)\b")
_TIME_TEXT_RE = re.compile(
    r"(?P<time>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>hours?|hrs?|hr|h|minutes?|mins?|min|seconds?|secs?|sec|s)\b",
    re.IGNORECASE,
)


class HistoryLicenseError(DatasetLicenseError):
    """Raised when a commit/revision source violates SPDX license governance."""


@dataclass(frozen=True)
class HistoryProvenance:
    """Verified repository and SPDX license metadata for a protocol revision."""

    repo_url: str
    spdx_license: str
    eval_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_url": self.repo_url,
            "license": self.spdx_license,
            "eval_only": self.eval_only,
        }


@dataclass(frozen=True)
class RawProtocolRevision:
    """Unaligned parent->child file revision extracted from git or benchmark history."""

    repo_url: str
    spdx_license: str
    file_path: str
    parent_sha: str
    child_sha: str
    commit_timestamp: str
    commit_message: str
    parent_content: str
    child_content: str
    previous_file_path: str | None = None
    protocol_family_id: str | None = None
    eval_only: bool = False


@dataclass(frozen=True)
class OperationalStep:
    """Normalized operational step IR extracted from Python AST, YAML, or JSON."""

    op_type: Literal["transfer", "mix", "incubate", "wash", "read", "tip_action"]
    source: str | None = None
    dest: str | None = None
    reagent: str | None = None
    slot: str | None = None
    volume: float | None = None
    volume_unit: VolumeUnit = "uL"
    temperature_c: float | None = None
    duration: float | None = None
    time_unit: TimeUnit = "min"
    cycles: int | None = None
    tip_policy: str = "default"
    read_mode: str | None = None
    wavelength_nm: int | None = None

    def to_ir_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op_type": self.op_type}
        if self.source is not None:
            out["source"] = self.source
        if self.dest is not None:
            out["dest"] = self.dest
        if self.reagent is not None:
            out["reagent"] = self.reagent
        if self.slot is not None:
            out["slot"] = self.slot
        if self.volume is not None:
            out["volume"] = self.volume
            out["volume_unit"] = self.volume_unit
        if self.temperature_c is not None:
            out["temperature_c"] = self.temperature_c
        if self.duration is not None:
            out["duration"] = self.duration
            out["time_unit"] = self.time_unit
        if self.cycles is not None:
            out["cycles"] = self.cycles
        if self.tip_policy != "default":
            out["tip_policy"] = self.tip_policy
        if self.read_mode is not None:
            out["read_mode"] = self.read_mode
        if self.wavelength_nm is not None:
            out["wavelength_nm"] = self.wavelength_nm
        return out

    def to_twinstep_dict(self) -> dict[str, Any] | None:
        """Lower an operational IR node into a validated ``twinstep.schema`` step dict."""
        if self.op_type == "tip_action":
            return None
        if self.op_type == "transfer":
            src = self.source or (
                f"reservoir:{self.reagent}" if self.reagent else "reservoir:reagent"
            )
            dst = self.dest or "plate1:A1"
            if src == dst:
                src = f"reservoir:{self.reagent or 'stock'}"
            vol = self.volume if (self.volume is not None and self.volume > 0) else 50.0
            return TransferStep(
                source=src,
                dest=dst,
                volume=vol,
                unit=self.volume_unit,
            ).to_dict()
        if self.op_type == "mix":
            well = self.dest or self.source or "plate1:A1"
            if well.startswith(("reservoir:", "stock:", "trough:", "waste:")):
                well = "plate1:A1"
            vol = self.volume if (self.volume is not None and self.volume > 0) else 50.0
            cyc = self.cycles if (self.cycles is not None and self.cycles >= 1) else 3
            return MixStep(
                well=well,
                volume=vol,
                cycles=cyc,
                unit=self.volume_unit,
            ).to_dict()
        if self.op_type == "incubate":
            temp = self.temperature_c if self.temperature_c is not None else 25.0
            dur = self.duration if (self.duration is not None and self.duration > 0) else 5.0
            plate = self.dest or "plate1"
            return IncubateStep(
                temperature=temp,
                time=dur,
                time_unit=self.time_unit,
                plate=plate,
            ).to_dict()
        if self.op_type == "wash":
            vol = self.volume if (self.volume is not None and self.volume > 0) else 200.0
            cyc = self.cycles if (self.cycles is not None and self.cycles >= 1) else 3
            target = self.dest or "plate1"
            if ":" in target or is_bare_well(target):
                return WashStep(
                    well=target,
                    volume=vol,
                    cycles=cyc,
                    unit=self.volume_unit,
                ).to_dict()
            return WashStep(
                plate=target,
                volume=vol,
                cycles=cyc,
                unit=self.volume_unit,
            ).to_dict()
        # op_type == "read"
        mode = self.read_mode or "absorbance"
        wl = self.wavelength_nm
        if wl is None and mode in {"absorbance", "fluorescence", "turbidity"}:
            wl = 450
        return ReadStep(
            plate=self.dest or "plate1",
            mode=mode,
            wavelength=wl,
        ).to_dict()


@dataclass(frozen=True)
class HistoryTwinRecord:
    """Verified historical bugfix twin pairing buggy parent and repaired child protocols."""

    id: str
    protocol_id: str
    lineage_id: str
    split: SplitName
    repo_url: str
    file_path: str
    spdx_license: str
    parent_sha: str
    child_sha: str
    commit_timestamp: str
    commit_message: str
    bug_category: FaultCategory
    fault_taxonomy: tuple[FaultCategory, ...]
    twinstep_label: str
    fault_step_indices: tuple[int, ...]
    buggy_ops: tuple[OperationalStep, ...]
    fixed_ops: tuple[OperationalStep, ...]
    corrupted_steps: list[dict[str, Any]]
    correct_steps: list[dict[str, Any]]
    step_diff: list[dict[str, Any]]
    description: str

    def to_dict(self) -> dict[str, Any]:
        primary_idx = self.fault_step_indices[0] if self.fault_step_indices else 0
        return {
            "id": self.id,
            "task": "error_detection",
            "protocol_id": self.protocol_id,
            "lineage_id": self.lineage_id,
            "split": self.split,
            "repo_url": self.repo_url,
            "file_path": self.file_path,
            "license": self.spdx_license,
            "parent_sha": self.parent_sha,
            "child_sha": self.child_sha,
            "commit_timestamp": self.commit_timestamp,
            "commit_message": self.commit_message,
            "bug_category": self.bug_category,
            "fault_taxonomy": list(self.fault_taxonomy),
            "label": self.twinstep_label,
            "error_type": self.twinstep_label,
            "fault_step_indices": list(self.fault_step_indices),
            "step_index": primary_idx,
            "buggy_protocol": {
                "file_path": self.file_path,
                "sha": self.parent_sha,
                "operations": [op.to_ir_dict() for op in self.buggy_ops],
                "steps": list(self.corrupted_steps),
            },
            "fixed_protocol": {
                "file_path": self.file_path,
                "sha": self.child_sha,
                "operations": [op.to_ir_dict() for op in self.fixed_ops],
                "steps": list(self.correct_steps),
            },
            "corrupted_steps": list(self.corrupted_steps),
            "correct_steps": list(self.correct_steps),
            "step_diff": list(self.step_diff),
            "description": self.description,
        }


def verify_history_provenance(
    repo_url: str,
    spdx_license: str,
    *,
    for_training: bool = True,
    eval_only: bool = False,
) -> HistoryProvenance:
    """Enforce fail-closed SPDX license and repository provenance checks."""
    clean_repo = repo_url.strip()
    clean_lic = spdx_license.strip()
    upper_lic = clean_lic.upper()

    if not clean_repo:
        raise HistoryLicenseError("Missing 'repo_url' in protocol history provenance")

    low_repo = clean_repo.lower()
    for blocked in BLOCKED_REPO_PATTERNS:
        if blocked in low_repo:
            raise HistoryLicenseError(
                f"Blocked unlicensed repository {clean_repo!r}: "
                "'Opentrons/Protocols' lacks an open-source license (UNASSERTED)"
            )

    if upper_lic in REJECTED_LICENSES:
        raise HistoryLicenseError(
            f"Rejected license {clean_lic or 'UNASSERTED'!r} for {clean_repo!r}"
        )

    is_eval_only = eval_only or (upper_lic in EVAL_ONLY_LICENSES)
    if for_training and (is_eval_only or "-NC" in upper_lic):
        raise HistoryLicenseError(
            f"Dataset {clean_repo!r} ({clean_lic}, eval_only={is_eval_only}) "
            "cannot be used for training splits"
        )

    if upper_lic not in ALLOWED_TRAINING_LICENSES and upper_lic not in EVAL_ONLY_LICENSES:
        raise HistoryLicenseError(
            f"Unsupported SPDX license {clean_lic!r} for {clean_repo!r}; "
            f"expected one of {sorted(ALLOWED_TRAINING_LICENSES)}"
        )

    return HistoryProvenance(
        repo_url=clean_repo,
        spdx_license=clean_lic,
        eval_only=is_eval_only,
    )


def _load_yaml_safe(content: str) -> Any:
    """Parse YAML content using PyYAML when installed, or stdlib fallback otherwise."""
    try:
        import yaml
    except ImportError:
        return _parse_simple_yaml(content)
    if yaml is None:
        return _parse_simple_yaml(content)
    return yaml.safe_load(content)


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_num(node: ast.AST | None) -> float | None:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, (int, float)) and math.isfinite(float(node.value)):
            return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and not isinstance(node.operand.value, bool)
        and isinstance(node.operand.value, (int, float))
    ):
        val = -float(node.operand.value)
        return val if math.isfinite(val) else None
    return None


def _is_non_coord_reagent(name: str) -> bool:
    tok = name.strip()
    if not tok:
        return False
    if _WELL_COORD_RE.match(tok):
        return False
    return bool(re.search(r"[A-Za-z]{2,}", tok))


def _split_reagent_from_loc(loc: str | None) -> str | None:
    if loc is None or ":" not in loc:
        return None
    prefix, suffix = loc.split(":", 1)
    if prefix.strip().lower() in {"reservoir", "stock", "trough"} and _is_non_coord_reagent(
        suffix
    ):
        return suffix.strip().lower()
    return None


class _PythonProtocolAstExtractor:
    """Safe static AST extractor for Opentrons Python API v2 operational calls."""

    def __init__(self) -> None:
        self.labware_vars: dict[str, tuple[str, str, str]] = {}
        self.liquid_vars: dict[str, str] = {}
        self.well_reagents: dict[str, str] = {}
        self.module_vars: dict[str, str] = {}
        self.pipette_vars: set[str] = set()
        self.tip_state_by_pip: dict[str, tuple[bool, int]] = {}
        self.pending_aspirate: dict[
            str, tuple[float, str, str | None, str | None, str]
        ] = {}
        self.ops: list[OperationalStep] = []

    def extract(self, source: str) -> list[OperationalStep]:
        tree = self._parse_source_or_hunk(source)
        if tree is None:
            return []
        run_fn: ast.FunctionDef | None = None
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "run":
                run_fn = stmt
                break
        target_body = run_fn.body if run_fn is not None else tree.body
        self._visit_block(target_body, env={})
        self._flush_pending_aspirates()
        return list(self.ops)

    @staticmethod
    def _parse_source_or_hunk(source: str) -> ast.Module | None:
        stripped = source.strip()
        if not stripped:
            return None
        for candidate in (
            source,
            textwrap.dedent(source),
            "def run(protocol):\n" + textwrap.indent(textwrap.dedent(source), "    "),
        ):
            try:
                return ast.parse(candidate)
            except SyntaxError:
                continue
        return None

    def _flush_pending_aspirates(self) -> None:
        for _, (vol, src, reag, slot, tip_pol) in list(self.pending_aspirate.items()):
            self.ops.append(
                OperationalStep(
                    op_type="transfer",
                    source=src,
                    dest="plate1:A1",
                    reagent=reag,
                    slot=slot,
                    volume=vol,
                    volume_unit="uL",
                    tip_policy=tip_pol,
                )
            )
        self.pending_aspirate.clear()

    def _resolve_expr_location(
        self,
        node: ast.AST | None,
        env: Mapping[str, Any],
    ) -> tuple[str, str | None, str | None]:
        """Return ``(canonical_loc, reagent_name, slot_str)`` for an AST well expression."""
        if node is None:
            return ("plate1:A1", None, None)
        # Unwrap .top(...) / .bottom(...)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"top", "bottom", "center"}
        ):
            return self._resolve_expr_location(node.func.value, env)

        # Call like plate.wells_by_name()['A1'] or plate.wells()[0]
        if isinstance(node, ast.Subscript):
            base = node.value
            idx_node = node.slice
            well_str: str | None = _const_str(idx_node)
            if well_str is None and isinstance(idx_node, ast.Name) and idx_node.id in env:
                well_str = str(env[idx_node.id])
            if well_str is None:
                num = _const_num(idx_node)
                if num is not None:
                    well_str = f"A{int(num) + 1}"

            lw_var: str | None = None
            if isinstance(base, ast.Name):
                lw_var = base.id
            elif (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Attribute)
                and isinstance(base.func.value, ast.Name)
            ):
                lw_var = base.func.value.id

            if lw_var is not None:
                w_clean = (well_str or "A1").strip()
                role, slot_s, _ = self.labware_vars.get(lw_var, (lw_var, "", lw_var))
                raw_key = f"{lw_var}:{w_clean.upper()}"
                reag = self.well_reagents.get(raw_key)
                if role == "waste":
                    return (f"waste:{w_clean.lower()}", reag, slot_s or None)
                if role == "reservoir":
                    r_tok = reag or f"{lw_var}_{w_clean.lower()}"
                    return (f"reservoir:{r_tok}", reag, slot_s or None)
                return (f"{lw_var}:{w_clean.upper()}", reag, slot_s or None)

        if isinstance(node, ast.Attribute) and node.attr == "fixed_trash":
            return ("waste:trash", None, "12")

        if isinstance(node, ast.Name):
            if node.id in env and isinstance(env[node.id], tuple):
                tup = env[node.id]
                if len(tup) == 3:
                    return (str(tup[0]), tup[1], tup[2])
            if node.id in self.labware_vars:
                role, slot_s, _ = self.labware_vars[node.id]
                if role == "waste":
                    return ("waste:trash", None, slot_s or None)
                return (f"{node.id}:A1", None, slot_s or None)
            return (f"{node.id}:A1", None, None)

        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            return self._resolve_expr_location(node.elts[0], env)

        s_lit = _const_str(node)
        if s_lit is not None:
            return (s_lit, _split_reagent_from_loc(s_lit), None)

        return ("plate1:A1", None, None)

    @staticmethod
    def _kw_map(call: ast.Call) -> dict[str, ast.AST]:
        return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}

    def _visit_block(
        self,
        stmts: Sequence[ast.stmt],
        env: dict[str, Any],
    ) -> None:
        for stmt in stmts:
            # Pure docstrings / constant string expressions are ignored
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue

            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, ast.Name):
                    self._handle_assign(target.id, stmt.value, env)
                continue

            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                self._handle_call(stmt.value, env)
                continue

            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                loop_var = stmt.target.id
                iter_vals = self._static_iter_values(stmt.iter, env)
                for val in iter_vals[:16]:
                    sub_env = dict(env)
                    sub_env[loop_var] = val
                    self._visit_block(stmt.body, sub_env)

    def _static_iter_values(self, iter_node: ast.AST, env: Mapping[str, Any]) -> list[Any]:
        if (
            isinstance(iter_node, ast.Call)
            and isinstance(iter_node.func, ast.Name)
            and iter_node.func.id == "range"
            and iter_node.args
        ):
            if len(iter_node.args) == 1:
                stop = _const_num(iter_node.args[0])
                if stop is not None:
                    return list(range(min(int(stop), 16)))
            elif len(iter_node.args) >= 2:
                start = _const_num(iter_node.args[0])
                stop = _const_num(iter_node.args[1])
                if start is not None and stop is not None:
                    return list(range(int(start), min(int(stop), int(start) + 16)))
        if isinstance(iter_node, (ast.List, ast.Tuple)):
            resolved: list[Any] = []
            for elt in iter_node.elts[:16]:
                s_val = _const_str(elt)
                if s_val is not None:
                    resolved.append(s_val)
                else:
                    n_val = _const_num(elt)
                    if n_val is not None:
                        resolved.append(int(n_val) if n_val == int(n_val) else n_val)
                    else:
                        resolved.append(self._resolve_expr_location(elt, env))
            return resolved
        return [0]

    def _handle_assign(self, var_name: str, value: ast.AST, env: dict[str, Any]) -> None:
        num = _const_num(value)
        if num is not None:
            env[var_name] = num
            return
        s_val = _const_str(value)
        if s_val is not None:
            env[var_name] = s_val
            return
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Attribute):
            return
        method = value.func.attr
        kws = self._kw_map(value)
        if method == "load_labware":
            load_name = (
                _const_str(value.args[0])
                if value.args
                else _const_str(kws.get("load_name"))
            )
            raw_slot = value.args[1] if len(value.args) >= 2 else kws.get("location")
            slot_s = str(_const_str(raw_slot) or "")
            if not slot_s:
                slot_num = _const_num(raw_slot)
                if slot_num is not None:
                    slot_s = str(int(slot_num))
            ln_low = (load_name or var_name).lower()
            if "trash" in ln_low:
                role = "waste"
            elif "reservoir" in ln_low or "trough" in ln_low or "tuberack" in ln_low:
                role = "reservoir"
            else:
                role = var_name
            self.labware_vars[var_name] = (role, slot_s, load_name or var_name)
        elif method == "load_trash_bin":
            raw_slot = value.args[0] if value.args else kws.get("location")
            slot_s = _const_str(raw_slot) or "A3"
            self.labware_vars[var_name] = ("waste", slot_s, "trash_bin")
        elif method == "load_instrument":
            self.pipette_vars.add(var_name)
        elif method == "load_module":
            mod_name = _const_str(value.args[0]) if value.args else "module"
            self.module_vars[var_name] = mod_name or "module"
        elif method == "define_liquid":
            liq_name = _const_str(value.args[0]) if value.args else _const_str(kws.get("name"))
            if liq_name is not None:
                slug = re.sub(r"[^a-z0-9]+", "_", liq_name.lower()).strip("_") or var_name
                self.liquid_vars[var_name] = slug

    def _resolve_num_arg(self, node: ast.AST | None, env: Mapping[str, Any]) -> float | None:
        if node is None:
            return None
        val = _const_num(node)
        if val is not None:
            return val
        if isinstance(node, ast.Name) and isinstance(env.get(node.id), (int, float)):
            return float(env[node.id])
        return None

    def _handle_call(self, call: ast.Call, env: Mapping[str, Any]) -> None:
        if not isinstance(call.func, ast.Attribute):
            return
        method = call.func.attr
        kws = self._kw_map(call)

        # Track well.load_liquid(liquid=..., volume=...)
        if method == "load_liquid" and isinstance(call.func.value, ast.Subscript):
            lw_node = call.func.value.value
            sl_node = call.func.value.slice
            w_name = _const_str(sl_node)
            liq_arg = call.args[0] if call.args else kws.get("liquid")
            if (
                isinstance(lw_node, ast.Name)
                and w_name is not None
                and isinstance(liq_arg, ast.Name)
            ):
                liq_slug = self.liquid_vars.get(liq_arg.id, liq_arg.id.lower())
                self.well_reagents[f"{lw_node.id}:{w_name.upper()}"] = liq_slug
            return

        receiver = call.func.value.id if isinstance(call.func.value, ast.Name) else "ctx"

        if method == "pick_up_tip":
            self.tip_state_by_pip[receiver] = (True, 0)
            self.ops.append(OperationalStep(op_type="tip_action", tip_policy="pick_up_tip"))
            return

        if method in {"drop_tip", "return_tip"}:
            self._flush_pending_aspirates()
            self.tip_state_by_pip[receiver] = (False, 0)
            self.ops.append(OperationalStep(op_type="tip_action", tip_policy="drop_tip"))
            return

        if method == "aspirate":
            vol = self._resolve_num_arg(
                call.args[0] if call.args else kws.get("volume"), env
            )
            loc_node = call.args[1] if len(call.args) >= 2 else kws.get("location")
            src_loc, reag, slot_s = self._resolve_expr_location(loc_node, env)
            has_tip, uses = self.tip_state_by_pip.get(receiver, (False, 0))
            tip_pol = "fresh_pickup" if (has_tip and uses == 0) else (
                "reused_tip" if has_tip else "missing_tip"
            )
            self.tip_state_by_pip[receiver] = (has_tip, uses + 1)
            self.pending_aspirate[receiver] = (
                vol if vol is not None else 50.0,
                src_loc,
                reag,
                slot_s,
                tip_pol,
            )
            return

        if method == "dispense":
            vol = self._resolve_num_arg(
                call.args[0] if call.args else kws.get("volume"), env
            )
            loc_node = call.args[1] if len(call.args) >= 2 else kws.get("location")
            dst_loc, dst_reag, dst_slot = self._resolve_expr_location(loc_node, env)
            pending = self.pending_aspirate.pop(receiver, None)
            if pending is not None:
                asp_vol, src_loc, src_reag, src_slot, tip_pol = pending
                eff_vol = vol if vol is not None else asp_vol
                eff_slot = dst_slot or src_slot
                self.ops.append(
                    OperationalStep(
                        op_type="transfer",
                        source=src_loc,
                        dest=dst_loc,
                        reagent=src_reag or dst_reag,
                        slot=eff_slot,
                        volume=eff_vol,
                        volume_unit="uL",
                        tip_policy=tip_pol,
                    )
                )
            else:
                self.ops.append(
                    OperationalStep(
                        op_type="transfer",
                        source="reservoir:reagent",
                        dest=dst_loc,
                        reagent=dst_reag,
                        slot=dst_slot,
                        volume=vol if vol is not None else 50.0,
                        volume_unit="uL",
                    )
                )
            return

        if method in {"transfer", "distribute", "consolidate"}:
            self._flush_pending_aspirates()
            vol = self._resolve_num_arg(
                call.args[0] if call.args else kws.get("volume"), env
            )
            src_node = call.args[1] if len(call.args) >= 2 else kws.get("source")
            dst_node = call.args[2] if len(call.args) >= 3 else kws.get("dest")
            src_loc, src_reag, src_slot = self._resolve_expr_location(src_node, env)
            dst_loc, dst_reag, dst_slot = self._resolve_expr_location(dst_node, env)
            nt_str = _const_str(kws.get("new_tip")) or "once"
            self.ops.append(
                OperationalStep(
                    op_type="transfer",
                    source=src_loc,
                    dest=dst_loc,
                    reagent=src_reag or dst_reag,
                    slot=dst_slot or src_slot,
                    volume=vol if vol is not None else 50.0,
                    volume_unit="uL",
                    tip_policy=nt_str,
                )
            )
            return

        if method == "mix":
            self._flush_pending_aspirates()
            reps = self._resolve_num_arg(
                call.args[0] if call.args else kws.get("repetitions"), env
            )
            vol = self._resolve_num_arg(
                call.args[1] if len(call.args) >= 2 else kws.get("volume"), env
            )
            loc_node = call.args[2] if len(call.args) >= 3 else kws.get("location")
            w_loc, _, w_slot = self._resolve_expr_location(loc_node, env)
            self.ops.append(
                OperationalStep(
                    op_type="mix",
                    dest=w_loc,
                    slot=w_slot,
                    volume=vol if vol is not None else 50.0,
                    volume_unit="uL",
                    cycles=int(reps) if reps is not None else 3,
                )
            )
            return

        if method in {
            "set_temperature",
            "set_block_temperature",
            "set_target_temperature",
        }:
            self._flush_pending_aspirates()
            temp_c = self._resolve_num_arg(
                call.args[0]
                if call.args
                else (kws.get("celsius") or kws.get("temperature")),
                env,
            )
            hold_m = self._resolve_num_arg(kws.get("hold_time_minutes"), env)
            hold_s = self._resolve_num_arg(kws.get("hold_time_seconds"), env)
            dur = hold_m if hold_m is not None else (hold_s if hold_s is not None else 5.0)
            t_unit: TimeUnit = "s" if (hold_m is None and hold_s is not None) else "min"
            self.ops.append(
                OperationalStep(
                    op_type="incubate",
                    dest="plate1",
                    temperature_c=temp_c if temp_c is not None else 37.0,
                    duration=dur,
                    time_unit=t_unit,
                )
            )
            return

        if method == "delay":
            self._flush_pending_aspirates()
            mins = self._resolve_num_arg(kws.get("minutes"), env)
            secs = self._resolve_num_arg(kws.get("seconds"), env)
            if mins is not None and mins > 0:
                total = mins + ((secs / 60.0) if secs is not None else 0.0)
                self.ops.append(
                    OperationalStep(
                        op_type="incubate",
                        dest="plate1",
                        temperature_c=25.0,
                        duration=round(total, 4),
                        time_unit="min",
                    )
                )
            elif secs is not None and secs > 0:
                self.ops.append(
                    OperationalStep(
                        op_type="incubate",
                        dest="plate1",
                        temperature_c=25.0,
                        duration=secs,
                        time_unit="s",
                    )
                )


def extract_protocol_ir(content: str, file_path: str) -> list[OperationalStep]:
    """Extract ordered ``OperationalStep`` IR from Python API v2, YAML, or JSON content."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".py":
        return _PythonProtocolAstExtractor().extract(content)

    if suffix in {".json", ".yaml", ".yml"}:
        try:
            doc = (
                json.loads(content)
                if suffix == ".json"
                else _load_yaml_safe(content)
            )
        except Exception:
            return []
        return _extract_structured_doc_ir(doc)

    return []


def _extract_structured_doc_ir(doc: Any) -> list[OperationalStep]:
    if isinstance(doc, list):
        return _extract_step_list_ir(doc, deck_slots={})
    if not isinstance(doc, Mapping):
        return []

    # Opentrons JSON v6-v8 command list
    if isinstance(doc.get("commands"), list):
        return _extract_opentrons_commands_ir(doc["commands"])

    deck_slots: dict[str, str] = {}
    raw_deck = doc.get("deck")
    if isinstance(raw_deck, Mapping):
        for alias, d_info in raw_deck.items():
            if isinstance(d_info, Mapping) and d_info.get("slot") is not None:
                deck_slots[str(alias)] = str(d_info["slot"])

    raw_steps = doc.get("steps")
    if isinstance(raw_steps, list):
        return _extract_step_list_ir(raw_steps, deck_slots=deck_slots)
    return []


def _slot_for_ref(loc: str | None, deck_slots: Mapping[str, str]) -> str | None:
    if loc is None or ":" not in loc:
        return None
    alias = loc.split(":", 1)[0].strip()
    return deck_slots.get(alias)


def _extract_step_list_ir(
    raw_steps: Sequence[Any],
    *,
    deck_slots: Mapping[str, str],
) -> list[OperationalStep]:
    ops: list[OperationalStep] = []
    for item in raw_steps:
        if not isinstance(item, Mapping):
            continue
        # twinstep step dict ('type': 'transfer' | 'mix' | 'incubate' | 'wash' | 'read')
        stype = item.get("type")
        if stype == "transfer":
            src = str(item.get("source") or "reservoir:reagent")
            dst = str(item.get("dest") or "plate1:A1")
            unit: VolumeUnit = "mL" if item.get("unit") == "mL" else "uL"
            reag_tok = str(item.get("reagent") or "") or _split_reagent_from_loc(src)
            tip_pol = str(item.get("new_tip") or "default")
            if item.get("allow_contamination") is True:
                tip_pol = "allow_contamination"
            ops.append(
                OperationalStep(
                    op_type="transfer",
                    source=src,
                    dest=dst,
                    reagent=reag_tok,
                    slot=_slot_for_ref(dst, deck_slots) or _slot_for_ref(src, deck_slots),
                    volume=float(item.get("volume") or 50.0),
                    volume_unit=unit,
                    tip_policy=tip_pol,
                )
            )
        elif stype == "mix":
            well = str(item.get("well") or "plate1:A1")
            unit_m: VolumeUnit = "mL" if item.get("unit") == "mL" else "uL"
            ops.append(
                OperationalStep(
                    op_type="mix",
                    dest=well,
                    slot=_slot_for_ref(well, deck_slots),
                    volume=float(item.get("volume") or 50.0),
                    volume_unit=unit_m,
                    cycles=int(item.get("cycles") or 3),
                    tip_policy=str(item.get("new_tip") or "default"),
                )
            )
        elif stype == "incubate":
            t_u: TimeUnit = "s" if item.get("time_unit") == "s" else "min"
            ops.append(
                OperationalStep(
                    op_type="incubate",
                    dest=str(item.get("plate") or "plate1"),
                    temperature_c=float(item.get("temperature") or 25.0),
                    duration=float(item.get("time") or 5.0),
                    time_unit=t_u,
                )
            )
        elif stype == "wash":
            unit_w: VolumeUnit = "mL" if item.get("unit") == "mL" else "uL"
            target = str(item.get("well") or item.get("plate") or "plate1")
            ops.append(
                OperationalStep(
                    op_type="wash",
                    dest=target,
                    volume=float(item.get("volume") or 200.0),
                    volume_unit=unit_w,
                    cycles=int(item.get("cycles") or 3),
                )
            )
        elif stype == "read":
            wl_raw = item.get("wavelength")
            ops.append(
                OperationalStep(
                    op_type="read",
                    dest=str(item.get("plate") or "plate1"),
                    read_mode=str(item.get("mode") or "absorbance"),
                    wavelength_nm=int(wl_raw) if isinstance(wl_raw, int) else None,
                )
            )
        # stepbot YAML/JSON step dicts ({'transfer': {...}}, {'distribute': {...}}, etc.)
        elif isinstance(item.get("transfer"), Mapping) or isinstance(
            item.get("distribute"), Mapping
        ):
            sub = item.get("transfer") or item.get("distribute")
            assert isinstance(sub, Mapping)
            src_raw = sub.get("src")
            dst_raw = sub.get("dst")
            first_src = src_raw[0] if isinstance(src_raw, list) and src_raw else src_raw
            first_dst = dst_raw[0] if isinstance(dst_raw, list) and dst_raw else dst_raw
            src_s = str(first_src or "res:A1")
            dst_s = str(first_dst or "plate:A1")
            tip_p = str(sub.get("new_tip") or "once")
            if sub.get("allow_contamination") is True:
                tip_p = "allow_contamination"
            ops.append(
                OperationalStep(
                    op_type="transfer",
                    source=src_s,
                    dest=dst_s,
                    reagent=str(sub.get("reagent") or "") or _split_reagent_from_loc(src_s),
                    slot=_slot_for_ref(dst_s, deck_slots) or _slot_for_ref(src_s, deck_slots),
                    volume=float(sub.get("volume") or 50.0),
                    volume_unit="uL",
                    tip_policy=tip_p,
                )
            )
        elif isinstance(item.get("mix"), Mapping):
            sub_m = item["mix"]
            w_raw = sub_m.get("wells")
            w_s = str(w_raw[0] if isinstance(w_raw, list) and w_raw else w_raw or "plate:A1")
            ops.append(
                OperationalStep(
                    op_type="mix",
                    dest=w_s,
                    slot=_slot_for_ref(w_s, deck_slots),
                    volume=float(sub_m.get("volume") or 50.0),
                    volume_unit="uL",
                    cycles=int(sub_m.get("reps") or 3),
                    tip_policy=str(sub_m.get("new_tip") or "once"),
                )
            )
        elif isinstance(item.get("delay"), Mapping):
            sub_d = item["delay"]
            mins = float(sub_d.get("minutes") or 0.0)
            secs = float(sub_d.get("seconds") or 0.0)
            if mins > 0:
                ops.append(
                    OperationalStep(
                        op_type="incubate",
                        dest="plate1",
                        temperature_c=25.0,
                        duration=mins + secs / 60.0,
                        time_unit="min",
                    )
                )
            elif secs > 0:
                ops.append(
                    OperationalStep(
                        op_type="incubate",
                        dest="plate1",
                        temperature_c=25.0,
                        duration=secs,
                        time_unit="s",
                    )
                )
    return ops


def _extract_opentrons_commands_ir(commands: Sequence[Any]) -> list[OperationalStep]:
    lw_slots: dict[str, str] = {}
    well_reags: dict[str, str] = {}
    pending_asp: tuple[str, str, float, str | None, str | None] | None = None
    ops: list[OperationalStep] = []

    for cmd in commands:
        if not isinstance(cmd, Mapping):
            continue
        ctype = str(cmd.get("commandType") or "")
        raw_p = cmd.get("params")
        params: Mapping[str, Any] = raw_p if isinstance(raw_p, Mapping) else {}

        if ctype == "loadLabware":
            lw_id = str(params.get("labwareId") or "")
            loc = params.get("location")
            if isinstance(loc, Mapping) and loc.get("slotName") is not None:
                lw_slots[lw_id] = str(loc["slotName"])
        elif ctype == "loadLiquid":
            lw_id = str(params.get("labwareId") or "")
            liq_id = str(params.get("liquidId") or "")
            vbw = params.get("volumeByWell")
            if isinstance(vbw, Mapping) and lw_id and liq_id:
                for w_k in vbw:
                    well_reags[f"{lw_id}:{str(w_k).upper()}"] = liq_id.lower()
        elif ctype == "pickUpTip":
            ops.append(OperationalStep(op_type="tip_action", tip_policy="pick_up_tip"))
        elif ctype in {"dropTip", "dropTipInPlace"}:
            ops.append(OperationalStep(op_type="tip_action", tip_policy="drop_tip"))
        elif ctype == "aspirate":
            lw_id = str(params.get("labwareId") or "source")
            w_n = str(params.get("wellName") or "A1").upper()
            vol = float(params.get("volume") or 20.0)
            rk = well_reags.get(f"{lw_id}:{w_n}")
            pending_asp = (lw_id, w_n, vol, rk, lw_slots.get(lw_id))
        elif ctype == "dispense":
            dst_lw = str(params.get("labwareId") or "plate1")
            dst_w = str(params.get("wellName") or "A1").upper()
            d_vol = float(params.get("volume") or 20.0)
            if pending_asp is not None:
                s_lw, s_w, a_vol, s_reag, s_slot = pending_asp
                pending_asp = None
                src_ref = f"reservoir:{s_reag}" if s_reag else f"{s_lw}:{s_w}"
                dst_ref = f"{dst_lw}:{dst_w}"
                ops.append(
                    OperationalStep(
                        op_type="transfer",
                        source=src_ref,
                        dest=dst_ref,
                        reagent=s_reag,
                        slot=lw_slots.get(dst_lw) or s_slot,
                        volume=d_vol or a_vol,
                        volume_unit="uL",
                    )
                )
            else:
                ops.append(
                    OperationalStep(
                        op_type="transfer",
                        source="reservoir:reagent",
                        dest=f"{dst_lw}:{dst_w}",
                        slot=lw_slots.get(dst_lw),
                        volume=d_vol,
                        volume_unit="uL",
                    )
                )
        elif ctype == "mix":
            lw_id = str(params.get("labwareId") or "plate1")
            w_n = str(params.get("wellName") or "A1").upper()
            ops.append(
                OperationalStep(
                    op_type="mix",
                    dest=f"{lw_id}:{w_n}",
                    slot=lw_slots.get(lw_id),
                    volume=float(params.get("volume") or 20.0),
                    volume_unit="uL",
                    cycles=int(params.get("repetitions") or 3),
                )
            )
        elif ctype in {"waitForDuration", "delay"}:
            secs = float(params.get("seconds") or 0.0)
            mins = float(params.get("minutes") or 0.0)
            if mins > 0 or secs >= 60.0:
                ops.append(
                    OperationalStep(
                        op_type="incubate",
                        dest="plate1",
                        temperature_c=25.0,
                        duration=round(mins + secs / 60.0, 4),
                        time_unit="min",
                    )
                )
            elif secs > 0:
                ops.append(
                    OperationalStep(
                        op_type="incubate",
                        dest="plate1",
                        temperature_c=25.0,
                        duration=secs,
                        time_unit="s",
                    )
                )
        elif "setTarget" in ctype and "Temperature" in ctype:
            c_val = float(params.get("celsius") or 37.0)
            ops.append(
                OperationalStep(
                    op_type="incubate",
                    dest="plate1",
                    temperature_c=c_val,
                    duration=5.0,
                    time_unit="min",
                )
            )
    return ops


def align_operational_steps_lcs(
    parent_ops: Sequence[OperationalStep],
    child_ops: Sequence[OperationalStep],
) -> list[tuple[int | None, int | None]]:
    """Compute exact LCS anchor pairs ``(parent_idx | None, child_idx | None)``."""
    m = len(parent_ops)
    n = len(child_ops)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        p_i = parent_ops[i]
        row_cur = dp[i]
        row_nxt = dp[i + 1]
        for j in range(n - 1, -1, -1):
            if p_i == child_ops[j]:
                row_cur[j] = 1 + row_nxt[j + 1]
            else:
                a = row_nxt[j]
                b = row_cur[j + 1]
                row_cur[j] = a if a >= b else b

    anchors: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < m and j < n:
        if parent_ops[i] == child_ops[j]:
            anchors.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1

    aligned: list[tuple[int | None, int | None]] = []
    prev_p = 0
    prev_c = 0
    for anc_p, anc_c in [*anchors, (m, n)]:
        del_indices = list(range(prev_p, anc_p))
        ins_indices = list(range(prev_c, anc_c))
        k = 0
        while k < len(del_indices) and k < len(ins_indices):
            aligned.append((del_indices[k], ins_indices[k]))
            k += 1
        for rem_d in del_indices[k:]:
            aligned.append((rem_d, None))
        for rem_i in ins_indices[k:]:
            aligned.append((None, rem_i))
        if anc_p < m and anc_c < n:
            aligned.append((anc_p, anc_c))
        prev_p = anc_p + 1
        prev_c = anc_c + 1
    return aligned


def _classify_modified_pair(
    before: OperationalStep,
    after: OperationalStep,
) -> tuple[FaultCategory, str]:
    """Classify a single aligned ``(before, after)`` operational step edit."""
    if before.op_type == "tip_action" or after.op_type == "tip_action":
        return ("tip_contamination_error", "wrong_volume")

    if before.op_type != after.op_type:
        return ("missing_or_swapped_step", "missing_step")

    if before.tip_policy != after.tip_policy:
        return ("tip_contamination_error", "wrong_volume")

    if before.reagent != after.reagent and (
        before.reagent is not None or after.reagent is not None
    ):
        return ("reagent_error", "wrong_volume")

    if before.volume != after.volume or before.volume_unit != after.volume_unit:
        if (
            before.volume == after.volume
            and before.volume_unit != after.volume_unit
        ):
            return ("volume_error", "wrong_unit")
        return ("volume_error", "wrong_volume")

    if (
        before.temperature_c != after.temperature_c
        or before.duration != after.duration
        or before.time_unit != after.time_unit
        or before.cycles != after.cycles
    ):
        if before.temperature_c != after.temperature_c:
            return ("temperature_or_time_error", "wrong_temperature")
        return ("temperature_or_time_error", "wrong_time")

    if before.source != after.source or before.dest != after.dest or before.slot != after.slot:
        b_reag = _split_reagent_from_loc(before.source)
        a_reag = _split_reagent_from_loc(after.source)
        if b_reag != a_reag and (b_reag is not None or a_reag is not None):
            return ("reagent_error", "wrong_volume")
        return ("well_or_slot_error", "wrong_volume")

    return ("missing_or_swapped_step", "missing_step")


def _ops_to_twinstep_steps(ops: Sequence[OperationalStep]) -> list[dict[str, Any]]:
    steps = [d for op in ops if (d := op.to_twinstep_dict()) is not None]
    if not steps:
        steps = [
            TransferStep("reservoir:reagent", "plate1:A1", 50.0, "uL").to_dict(),
        ]
    return steps


def align_and_classify_revision(
    parent_ops: Sequence[OperationalStep],
    child_ops: Sequence[OperationalStep],
) -> tuple[
    list[dict[str, Any]],
    tuple[int, ...],
    FaultCategory,
    tuple[FaultCategory, ...],
    str,
] | None:
    """Align ``parent_ops`` -> ``child_ops`` via LCS and classify empirical bugfix taxonomy.

    Returns ``None`` if no operational mutation exists (pure whitespace/comment/docstring commit).
    """
    if list(parent_ops) == list(child_ops):
        return None
    if not parent_ops and not child_ops:
        return None

    # Check pure order permutation (swapped steps)
    if (
        len(parent_ops) == len(child_ops)
        and len(parent_ops) >= 2
        and Counter(parent_ops) == Counter(child_ops)
    ):
        diff_positions = [
            idx for idx, (p, c) in enumerate(zip(parent_ops, child_ops)) if p != c
        ]
        step_diff: list[dict[str, Any]] = [
            {
                "op": "equal" if p == c else "swap",
                "parent_index": idx,
                "child_index": idx,
                "before": p.to_ir_dict(),
                "after": c.to_ir_dict(),
            }
            for idx, (p, c) in enumerate(zip(parent_ops, child_ops))
        ]
        return (
            step_diff,
            tuple(diff_positions),
            "missing_or_swapped_step",
            ("missing_or_swapped_step",),
            "swap_order",
        )

    pairs = align_operational_steps_lcs(parent_ops, child_ops)
    step_diff = []
    fault_indices: list[int] = []
    categories: list[FaultCategory] = []
    twinstep_labels: list[str] = []

    last_parent_seen = 0
    for p_idx, c_idx in pairs:
        if p_idx is not None and c_idx is not None:
            p_op = parent_ops[p_idx]
            c_op = child_ops[c_idx]
            last_parent_seen = p_idx + 1
            if p_op == c_op:
                step_diff.append(
                    {
                        "op": "equal",
                        "parent_index": p_idx,
                        "child_index": c_idx,
                        "before": p_op.to_ir_dict(),
                        "after": c_op.to_ir_dict(),
                    }
                )
            else:
                cat, ts_lbl = _classify_modified_pair(p_op, c_op)
                step_diff.append(
                    {
                        "op": "modify",
                        "parent_index": p_idx,
                        "child_index": c_idx,
                        "category": cat,
                        "before": p_op.to_ir_dict(),
                        "after": c_op.to_ir_dict(),
                    }
                )
                fault_indices.append(p_idx)
                categories.append(cat)
                twinstep_labels.append(ts_lbl)
        elif p_idx is not None:
            p_op = parent_ops[p_idx]
            last_parent_seen = p_idx + 1
            del_cat: FaultCategory = (
                "tip_contamination_error"
                if p_op.op_type == "tip_action"
                else "missing_or_swapped_step"
            )
            step_diff.append(
                {
                    "op": "delete",
                    "parent_index": p_idx,
                    "child_index": None,
                    "category": del_cat,
                    "before": p_op.to_ir_dict(),
                    "after": None,
                }
            )
            fault_indices.append(p_idx)
            categories.append(del_cat)
            twinstep_labels.append("missing_step")
        elif c_idx is not None:
            c_op = child_ops[c_idx]
            ins_cat: FaultCategory = (
                "tip_contamination_error"
                if c_op.op_type == "tip_action"
                else "missing_or_swapped_step"
            )
            ins_pos = min(last_parent_seen, len(parent_ops))
            step_diff.append(
                {
                    "op": "insert",
                    "parent_index": ins_pos,
                    "child_index": c_idx,
                    "category": ins_cat,
                    "before": None,
                    "after": c_op.to_ir_dict(),
                }
            )
            fault_indices.append(ins_pos)
            categories.append(ins_cat)
            twinstep_labels.append("missing_step")

    if not categories:
        return None

    dedup_cats = tuple(dict.fromkeys(categories))
    dedup_indices = tuple(dict.fromkeys(fault_indices))
    return (
        step_diff,
        dedup_indices,
        dedup_cats[0],
        dedup_cats,
        twinstep_labels[0],
    )


def compute_lineage_id(repo_url: str, canonical_file_path: str) -> str:
    """Compute a deterministic protocol lineage identifier from repo + root file path."""
    norm_repo = repo_url.strip().rstrip("/").lower()
    norm_path = canonical_file_path.strip().replace("\\", "/").lstrip("./").lower()
    digest = hashlib.sha256(f"{norm_repo}::{norm_path}".encode("utf-8")).hexdigest()
    return f"lineage_{digest[:16]}"


def assign_lineage_split(
    lineage_id: str,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    *,
    eval_only: bool = False,
) -> SplitName:
    """Map a ``lineage_id`` deterministically to ``train``, ``val``, or ``test``."""
    if eval_only:
        return "test"
    r_tr, r_val, r_te = ratios
    if r_tr < 0 or r_val < 0 or r_te < 0 or abs((r_tr + r_val + r_te) - 1.0) > 1e-6:
        raise ValueError(f"Invalid split ratios {ratios!r}; must sum to 1.0")
    digest = hashlib.sha256(lineage_id.encode("utf-8")).digest()
    u_val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if u_val < r_tr:
        return "train"
    if u_val < r_tr + r_val:
        return "val"
    return "test"


def split_by_protocol_lineage(
    records: Sequence[HistoryTwinRecord],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[SplitName, list[HistoryTwinRecord]]:
    """Group all historical revisions sharing a ``lineage_id`` into a single split."""
    buckets: dict[SplitName, list[HistoryTwinRecord]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    split_for_lineage: dict[str, SplitName] = {}
    for rec in records:
        is_eval = rec.spdx_license.strip().upper() in EVAL_ONLY_LICENSES
        sp = split_for_lineage.get(rec.lineage_id)
        if sp is None:
            sp = assign_lineage_split(rec.lineage_id, ratios, eval_only=is_eval)
            split_for_lineage[rec.lineage_id] = sp
        updated = (
            rec
            if rec.split == sp
            else HistoryTwinRecord(
                id=rec.id,
                protocol_id=rec.protocol_id,
                lineage_id=rec.lineage_id,
                split=sp,
                repo_url=rec.repo_url,
                file_path=rec.file_path,
                spdx_license=rec.spdx_license,
                parent_sha=rec.parent_sha,
                child_sha=rec.child_sha,
                commit_timestamp=rec.commit_timestamp,
                commit_message=rec.commit_message,
                bug_category=rec.bug_category,
                fault_taxonomy=rec.fault_taxonomy,
                twinstep_label=rec.twinstep_label,
                fault_step_indices=rec.fault_step_indices,
                buggy_ops=rec.buggy_ops,
                fixed_ops=rec.fixed_ops,
                corrupted_steps=rec.corrupted_steps,
                correct_steps=rec.correct_steps,
                step_diff=rec.step_diff,
                description=rec.description,
            )
        )
        buckets[sp].append(updated)

    all_serialized = [r.to_dict() for grp in buckets.values() for r in grp]
    verify_zero_lineage_leakage(all_serialized)
    return buckets


def verify_zero_lineage_leakage(records: Sequence[Mapping[str, Any]]) -> None:
    """Raise ``ValueError`` if any ``lineage_id`` spans multiple dataset splits."""
    splits_by_lin: dict[str, set[str]] = {}
    for rec in records:
        lin = str(rec.get("lineage_id") or "").strip()
        sp = str(rec.get("split") or "").strip()
        if not lin or not sp:
            raise ValueError(f"History record missing lineage_id or split: {rec!r}")
        splits_by_lin.setdefault(lin, set()).add(sp)
    leaks = {lin: sorted(sps) for lin, sps in splits_by_lin.items() if len(sps) > 1}
    if leaks:
        raise ValueError(f"Protocol lineage split leakage detected: {leaks}")


def _reconstruct_before_after_from_patch(patch_text: str) -> tuple[str, str]:
    """Reconstruct ``(before_content, after_content)`` from unified diff hunks."""
    before_lines: list[str] = []
    after_lines: list[str] = []
    in_hunk = False
    for raw_line in patch_text.splitlines():
        if raw_line.startswith("@@"):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if raw_line.startswith("\\ No newline"):
            continue
        if raw_line.startswith("-"):
            before_lines.append(raw_line[1:])
        elif raw_line.startswith("+"):
            after_lines.append(raw_line[1:])
        elif raw_line.startswith(" "):
            before_lines.append(raw_line[1:])
            after_lines.append(raw_line[1:])
        else:
            before_lines.append(raw_line)
            after_lines.append(raw_line)
    return ("\n".join(before_lines) + "\n", "\n".join(after_lines) + "\n")


def parse_git_log_patch(
    git_log_text: str,
    *,
    repo_url: str,
    spdx_license: str,
    for_training: bool = True,
) -> list[RawProtocolRevision]:
    """Parse ``git log -p`` unified diff text into ``RawProtocolRevision`` items."""
    prov = verify_history_provenance(repo_url, spdx_license, for_training=for_training)
    revisions: list[RawProtocolRevision] = []

    commit_chunks = re.split(r"(?m)^commit ([0-9a-fA-F]{7,40})\b.*$", git_log_text)
    if len(commit_chunks) < 3:
        return revisions

    prev_commit_sha = "0" * 40
    idx = 1
    while idx + 1 < len(commit_chunks):
        child_sha = commit_chunks[idx].strip()
        body = commit_chunks[idx + 1]
        idx += 2

        parent_match = re.search(r"(?m)^Parent:\s*([0-9a-fA-F]{7,40})", body)
        parent_sha = parent_match.group(1) if parent_match is not None else prev_commit_sha
        prev_commit_sha = child_sha

        date_match = re.search(r"(?m)^Date:\s*(.+)$", body)
        commit_ts = date_match.group(1).strip() if date_match is not None else ""

        diff_parts = re.split(r"(?m)^diff --git a/(.+?) b/(.+?)$", body)
        header_block = diff_parts[0]
        msg_lines = [
            ln.strip()
            for ln in header_block.splitlines()
            if ln.startswith("    ") and ln.strip()
        ]
        commit_msg = " ".join(msg_lines) if msg_lines else "protocol revision"

        d_idx = 1
        while d_idx + 2 < len(diff_parts):
            old_path = diff_parts[d_idx].strip()
            new_path = diff_parts[d_idx + 1].strip()
            patch_chunk = diff_parts[d_idx + 2]
            d_idx += 3

            if Path(new_path).suffix.lower() not in _SUPPORTED_EXTENSIONS:
                continue
            if "new file mode" in patch_chunk or "deleted file mode" in patch_chunk:
                continue

            before_txt, after_txt = _reconstruct_before_after_from_patch(patch_chunk)
            revisions.append(
                RawProtocolRevision(
                    repo_url=prov.repo_url,
                    spdx_license=prov.spdx_license,
                    file_path=new_path,
                    previous_file_path=old_path if old_path != new_path else None,
                    parent_sha=parent_sha,
                    child_sha=child_sha,
                    commit_timestamp=commit_ts,
                    commit_message=commit_msg,
                    parent_content=before_txt,
                    child_content=after_txt,
                    eval_only=prov.eval_only,
                )
            )
    return revisions


def parse_github_commits_json(
    commits_payload: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    repo_url: str,
    spdx_license: str,
    for_training: bool = True,
) -> list[RawProtocolRevision]:
    """Parse GitHub REST API commit JSON objects into ``RawProtocolRevision`` items."""
    prov = verify_history_provenance(repo_url, spdx_license, for_training=for_training)
    items: Sequence[Mapping[str, Any]]
    if isinstance(commits_payload, Mapping):
        if isinstance(commits_payload.get("commits"), Sequence):
            items = commits_payload["commits"]
        else:
            items = [commits_payload]
    else:
        items = commits_payload

    revisions: list[RawProtocolRevision] = []
    for commit_obj in items:
        if not isinstance(commit_obj, Mapping):
            continue
        child_sha = str(commit_obj.get("sha") or "")
        parents = commit_obj.get("parents")
        parent_sha = "0" * 40
        if isinstance(parents, Sequence) and parents and isinstance(parents[0], Mapping):
            parent_sha = str(parents[0].get("sha") or parent_sha)

        commit_meta = commit_obj.get("commit")
        commit_ts = ""
        commit_msg = str(commit_obj.get("message") or "")
        if isinstance(commit_meta, Mapping):
            if not commit_msg:
                commit_msg = str(commit_meta.get("message") or "").splitlines()[0]
            author_meta = commit_meta.get("author")
            if isinstance(author_meta, Mapping):
                commit_ts = str(author_meta.get("date") or "")

        files_list = commit_obj.get("files")
        if not isinstance(files_list, Sequence):
            continue
        for f_obj in files_list:
            if not isinstance(f_obj, Mapping):
                continue
            fname = str(f_obj.get("filename") or "")
            if Path(fname).suffix.lower() not in _SUPPORTED_EXTENSIONS:
                continue
            f_status = str(f_obj.get("status") or "modified")
            if f_status in {"added", "removed"}:
                continue
            prev_fname = f_obj.get("previous_filename")

            if isinstance(f_obj.get("before_content"), str) and isinstance(
                f_obj.get("after_content"), str
            ):
                before_txt = str(f_obj["before_content"])
                after_txt = str(f_obj["after_content"])
            elif isinstance(f_obj.get("patch"), str):
                before_txt, after_txt = _reconstruct_before_after_from_patch(
                    str(f_obj["patch"])
                )
            else:
                continue

            revisions.append(
                RawProtocolRevision(
                    repo_url=prov.repo_url,
                    spdx_license=prov.spdx_license,
                    file_path=fname,
                    previous_file_path=str(prev_fname) if prev_fname else None,
                    parent_sha=parent_sha,
                    child_sha=child_sha,
                    commit_timestamp=commit_ts,
                    commit_message=commit_msg or "GitHub protocol commit",
                    parent_content=before_txt,
                    child_content=after_txt,
                    eval_only=prov.eval_only,
                )
            )
    return revisions


def harvest_local_git_repo(
    repo_dir: Path | str,
    *,
    repo_url: str,
    spdx_license: str,
    for_training: bool = True,
    max_commits: int = 200,
) -> list[RawProtocolRevision]:
    """Harvest full parent/child protocol revisions from a local git repository."""
    prov = verify_history_provenance(repo_url, spdx_license, for_training=for_training)
    root = Path(repo_dir)
    log_proc = subprocess.run(
        [
            "git",
            "log",
            "--reverse",
            f"-n{max_commits}",
            "--format=%H|%P|%aI|%s",
            "--name-status",
        ],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )

    revisions: list[RawProtocolRevision] = []
    cur_sha = ""
    cur_parent = ""
    cur_ts = ""
    cur_msg = ""

    for raw_line in log_proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line and len(line.split("|", 3)[0]) == 40:
            parts = line.split("|", 3)
            cur_sha = parts[0]
            parents = parts[1].split()
            cur_parent = parents[0] if parents else ""
            cur_ts = parts[2]
            cur_msg = parts[3]
            continue

        if not cur_parent or "\t" not in line:
            continue
        cols = line.split("\t")
        status_code = cols[0]
        if status_code.startswith("M") and len(cols) >= 2:
            old_p = new_p = cols[1]
        elif status_code.startswith("R") and len(cols) >= 3:
            old_p, new_p = cols[1], cols[2]
        else:
            continue

        if Path(new_p).suffix.lower() not in _SUPPORTED_EXTENSIONS:
            continue

        before_proc = subprocess.run(
            ["git", "show", f"{cur_parent}:{old_p}"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
        )
        after_proc = subprocess.run(
            ["git", "show", f"{cur_sha}:{new_p}"],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
        )
        if before_proc.returncode != 0 or after_proc.returncode != 0:
            continue

        revisions.append(
            RawProtocolRevision(
                repo_url=prov.repo_url,
                spdx_license=prov.spdx_license,
                file_path=new_p,
                previous_file_path=old_p if old_p != new_p else None,
                parent_sha=cur_parent,
                child_sha=cur_sha,
                commit_timestamp=cur_ts,
                commit_message=cur_msg,
                parent_content=before_proc.stdout,
                child_content=after_proc.stdout,
                eval_only=prov.eval_only,
            )
        )
    return revisions


def _text_to_ir_step(text: str) -> OperationalStep:
    v_m = _VOL_TEXT_RE.search(text)
    t_m = _TEMP_TEXT_RE.search(text)
    d_m = _TIME_TEXT_RE.search(text)
    low = text.lower()
    if t_m is not None or d_m is not None or "incubat" in low:
        temp_c = float(t_m.group("temp")) if t_m is not None else 37.0
        dur = 15.0
        t_unit: TimeUnit = "min"
        if d_m is not None:
            raw_d = float(d_m.group("time"))
            u_low = d_m.group("unit").lower()
            if u_low.startswith("h"):
                dur = raw_d * 60.0
                t_unit = "min"
            elif u_low.startswith("s"):
                dur = raw_d
                t_unit = "s"
            else:
                dur = raw_d
                t_unit = "min"
        return OperationalStep(
            op_type="incubate",
            dest="plate1",
            temperature_c=temp_c,
            duration=dur,
            time_unit=t_unit,
        )
    vol = float(v_m.group("val")) if v_m is not None else 50.0
    v_unit: VolumeUnit = (
        "mL" if (v_m is not None and v_m.group("unit").lower() == "ml") else "uL"
    )
    return OperationalStep(
        op_type="transfer",
        source="reservoir:reagent",
        dest="plate1:A1",
        volume=vol,
        volume_unit=v_unit,
    )


def parse_bioprobench_history_records(
    raw_items: Sequence[Mapping[str, Any]],
    *,
    repo_url: str = "https://github.com/YuyangSunshine/bioprobench",
    spdx_license: str = "CC-BY-4.0",
    for_training: bool = False,
) -> list[RawProtocolRevision]:
    """Convert BioProBench ERR corrupted-vs-repaired items into ``RawProtocolRevision`` records."""
    prov = verify_history_provenance(repo_url, spdx_license, for_training=for_training)
    revisions: list[RawProtocolRevision] = []
    for idx, item in enumerate(raw_items):
        if bool(item.get("is_correct", False)):
            continue
        rec_id = str(item.get("id") or f"bpb_err_{idx:04d}")
        family_id = str(item.get("protocol_id") or rec_id.split(":", 1)[0])

        if isinstance(item.get("corrupted_steps"), list) and isinstance(
            item.get("correct_steps"), list
        ):
            parent_json = json.dumps({"steps": item["corrupted_steps"]})
            child_json = json.dumps({"steps": item["correct_steps"]})
        else:
            corr_txt = str(item.get("corrupted_text") or "")
            gold_txt = str(item.get("corrected_text") or "")
            if not corr_txt or not gold_txt or corr_txt == gold_txt:
                continue
            p_step = _text_to_ir_step(corr_txt).to_twinstep_dict()
            c_step = _text_to_ir_step(gold_txt).to_twinstep_dict()
            if p_step is None or c_step is None or p_step == c_step:
                continue
            read_tail = ReadStep("plate1", "absorbance", 450).to_dict()
            parent_json = json.dumps({"steps": [p_step, read_tail]})
            child_json = json.dumps({"steps": [c_step, read_tail]})

        p_sha = hashlib.sha256(f"{rec_id}:parent".encode("utf-8")).hexdigest()[:40]
        c_sha = hashlib.sha256(f"{rec_id}:child".encode("utf-8")).hexdigest()[:40]
        revisions.append(
            RawProtocolRevision(
                repo_url=prov.repo_url,
                spdx_license=prov.spdx_license,
                file_path=f"bioprobench/{family_id}.json",
                protocol_family_id=family_id,
                parent_sha=p_sha,
                child_sha=c_sha,
                commit_timestamp=str(item.get("timestamp") or "2025-01-01T00:00:00Z"),
                commit_message=str(
                    item.get("error_description") or "BioProBench ERR repair"
                ),
                parent_content=parent_json,
                child_content=child_json,
                eval_only=prov.eval_only,
            )
        )
    return revisions


@dataclass
class ProtocolHistoryPipeline:
    """End-to-end pipeline mining git/benchmark protocol revisions into verified twins."""

    for_training: bool = True
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    filtered_non_operational_count: int = field(default=0, init=False)

    def mine_revisions(
        self,
        revisions: Sequence[RawProtocolRevision],
    ) -> list[HistoryTwinRecord]:
        """Align revisions, filter formatting-only commits, and assign lineage-safe splits."""
        # Track git file rename chains (old_path -> canonical root path) per repo
        canonical_root_by_path: dict[tuple[str, str], str] = {}
        raw_twins: list[HistoryTwinRecord] = []

        for rev in revisions:
            prov = verify_history_provenance(
                rev.repo_url,
                rev.spdx_license,
                for_training=self.for_training,
                eval_only=rev.eval_only,
            )
            repo_key = prov.repo_url.lower().rstrip("/")
            norm_cur = rev.file_path.replace("\\", "/").lstrip("./")
            if rev.previous_file_path:
                norm_prev = rev.previous_file_path.replace("\\", "/").lstrip("./")
                root_path = canonical_root_by_path.get((repo_key, norm_prev), norm_prev)
                canonical_root_by_path[(repo_key, norm_cur)] = root_path
            else:
                root_path = canonical_root_by_path.setdefault((repo_key, norm_cur), norm_cur)

            family_key = rev.protocol_family_id or root_path
            lineage_id = compute_lineage_id(prov.repo_url, family_key)

            parent_ops = extract_protocol_ir(rev.parent_content, rev.file_path)
            child_ops = extract_protocol_ir(rev.child_content, rev.file_path)
            aligned = align_and_classify_revision(parent_ops, child_ops)
            if aligned is None:
                self.filtered_non_operational_count += 1
                continue

            step_diff, fault_indices, bug_cat, taxonomy, ts_label = aligned
            corrupted_steps = _ops_to_twinstep_steps(parent_ops)
            correct_steps = _ops_to_twinstep_steps(child_ops)

            # Map fault indices onto bounded twinstep step indices when tip_actions were folded
            bounded_indices = tuple(
                min(idx, max(0, len(corrupted_steps))) for idx in fault_indices
            )
            proto_stem = Path(root_path).stem
            protocol_id = f"hist_{proto_stem}_{lineage_id[-6:]}"
            rec_id = f"{protocol_id}:{rev.child_sha[:8]}"
            split = assign_lineage_split(
                lineage_id,
                self.split_ratios,
                eval_only=prov.eval_only,
            )
            desc = (
                f"Historical {bug_cat} fix in {rev.file_path} "
                f"({rev.parent_sha[:7]} -> {rev.child_sha[:7]}): {rev.commit_message}"
            )

            raw_twins.append(
                HistoryTwinRecord(
                    id=rec_id,
                    protocol_id=protocol_id,
                    lineage_id=lineage_id,
                    split=split,
                    repo_url=prov.repo_url,
                    file_path=rev.file_path,
                    spdx_license=prov.spdx_license,
                    parent_sha=rev.parent_sha,
                    child_sha=rev.child_sha,
                    commit_timestamp=rev.commit_timestamp,
                    commit_message=rev.commit_message,
                    bug_category=bug_cat,
                    fault_taxonomy=taxonomy,
                    twinstep_label=ts_label,
                    fault_step_indices=bounded_indices,
                    buggy_ops=tuple(parent_ops),
                    fixed_ops=tuple(child_ops),
                    corrupted_steps=corrupted_steps,
                    correct_steps=correct_steps,
                    step_diff=step_diff,
                    description=desc,
                )
            )

        grouped = split_by_protocol_lineage(raw_twins, self.split_ratios)
        ordered: list[HistoryTwinRecord] = []
        for sp in _SPLIT_ORDER:
            ordered.extend(grouped[sp])
        return ordered

    def export_jsonl(
        self,
        records: Sequence[HistoryTwinRecord],
        output_path: Path | str,
        *,
        split_filter: SplitName | Literal["all"] = "all",
    ) -> dict[str, Any]:
        """Export lineage-safe ``.jsonl`` protocol bugfix twins with leakage verification."""
        grouped = split_by_protocol_lineage(records, self.split_ratios)
        selected: list[HistoryTwinRecord] = []
        if split_filter == "all":
            for sp in _SPLIT_ORDER:
                selected.extend(grouped[sp])
        else:
            selected.extend(grouped[split_filter])

        dicts = [rec.to_dict() for rec in selected]
        verify_zero_lineage_leakage(dicts)

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(item, sort_keys=False) for item in dicts]
        payload = ("\n".join(lines) + "\n") if lines else ""
        out_file.write_text(payload, encoding="utf-8", newline="\n")

        category_counts: dict[str, int] = {}
        for rec in selected:
            category_counts[rec.bug_category] = category_counts.get(rec.bug_category, 0) + 1

        lineages_per_split = {
            sp: len({r.lineage_id for r in grouped[sp]}) for sp in _SPLIT_ORDER
        }

        return {
            "output_path": str(out_file),
            "exported_twins": len(dicts),
            "filtered_non_operational_commits": self.filtered_non_operational_count,
            "lineages_per_split": lineages_per_split,
            "twins_per_split": {sp: len(grouped[sp]) for sp in _SPLIT_ORDER},
            "category_counts": category_counts,
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m twinstep.history_pipeline``."""
    parser = argparse.ArgumentParser(
        prog="python -m twinstep.history_pipeline",
        description="Mine git protocol commit history into verified fault-repair twins.",
    )
    parser.add_argument(
        "--git-repo",
        type=Path,
        default=None,
        help="Local git repository containing Python/YAML/JSON protocols.",
    )
    parser.add_argument(
        "--patch-file",
        type=Path,
        default=None,
        help="Path to a `git log -p` diff text file.",
    )
    parser.add_argument(
        "--github-commits-json",
        type=Path,
        default=None,
        help="Path to a GitHub commit JSON file or list.",
    )
    parser.add_argument(
        "--bioprobench-json",
        type=Path,
        default=None,
        help="Optional path to BioProBench ERR JSON records.",
    )
    parser.add_argument(
        "--repo-url",
        type=str,
        default="https://github.com/Opentrons/opentrons",
        help="Provenance repository URL.",
    )
    parser.add_argument(
        "--license",
        dest="spdx_license",
        type=str,
        default="Apache-2.0",
        help="SPDX license identifier for the harvested repository.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Allow evaluation-only corpora by disabling training-split admission.",
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "val", "test"),
        default="all",
        help="Filter exported twins to a single split or export all.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .jsonl path for canonical twinstep history twins.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    for_training = not args.eval_only
    revisions: list[RawProtocolRevision] = []
    if args.git_repo is not None:
        revisions.extend(
            harvest_local_git_repo(
                args.git_repo,
                repo_url=args.repo_url,
                spdx_license=args.spdx_license,
                for_training=for_training,
            )
        )
    if args.patch_file is not None:
        revisions.extend(
            parse_git_log_patch(
                args.patch_file.read_text(encoding="utf-8"),
                repo_url=args.repo_url,
                spdx_license=args.spdx_license,
                for_training=for_training,
            )
        )
    if args.github_commits_json is not None:
        gh_data = json.loads(args.github_commits_json.read_text(encoding="utf-8"))
        revisions.extend(
            parse_github_commits_json(
                gh_data,
                repo_url=args.repo_url,
                spdx_license=args.spdx_license,
                for_training=for_training,
            )
        )
    if args.bioprobench_json is not None:
        bpb_data = json.loads(args.bioprobench_json.read_text(encoding="utf-8"))
        if isinstance(bpb_data, list):
            revisions.extend(
                parse_bioprobench_history_records(
                    bpb_data,
                    spdx_license=args.spdx_license,
                    for_training=for_training,
                )
            )

    pipeline = ProtocolHistoryPipeline(for_training=for_training)
    twins = pipeline.mine_revisions(revisions)
    split_choice: SplitName | Literal["all"] = args.split
    summary = pipeline.export_jsonl(twins, args.output, split_filter=split_choice)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
