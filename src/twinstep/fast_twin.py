"""Pre-compiled integer-indexed symbolic digital twin verifier for liquid-handling protocols.

Compiles reagent, well, plate, and stage identifiers into contiguous integer slot IDs and
executes multi-stage dependency, order-violation, physical-bound, well-initialization,
and topological-ordering checks using integer bitmasks and vectorized columnar/tensor sweeps.

Maintains zero required external dependencies (pure Python 3.11+ stdlib core with optional
PyTorch vectorized batch acceleration when installed) and 100.0% exact rule-verdict and
``step_index`` parity with ``twinstep.baseline``.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
import heapq
from typing import Any

from twinstep.schema import (
    VALID_READ_MODES,
    IncubateStep,
    MixStep,
    ReadStep,
    Step,
    TransferStep,
    WashStep,
    _BARE_WELL_RE,
    _OPTIONAL_WAVELENGTH_MODES,
    canonical_plate,
    step_from_dict,
)

try:
    import torch
except ImportError:  # pragma: no cover - exercised in test-stdlib-only CI
    torch = None

OP_INVALID = -1
OP_TRANSFER = 0
OP_MIX = 1
OP_INCUBATE = 2
OP_WASH = 3
OP_READ = 4

LOC_EXT = 0
LOC_EXPLICIT_WELL = 1
LOC_BARE_WELL = 2
LOC_BARE_CONTAINER = 3

UNIT_UL = 0
UNIT_ML = 1

TUNIT_MIN = 0
TUNIT_SEC = 1

DEFAULT_MAX_INCUBATE_MIN: float = 4320.0
_INF: float = float("inf")
_MIN_WAVELENGTH_NM = 190
_MAX_WAVELENGTH_NM = 1100
# Wavelengths are packed as int32; anything above the read range stays out of range.
_INT32_MAX = 2**31 - 1
_EXTERNAL_PREFIXES = frozenset({"reservoir", "stock", "trough", "waste"})
_VALID_READ_MODES_SET = frozenset(VALID_READ_MODES)

_STOP_TOKENS = ("stop", "quench", "h2so4", "hcl", "acid")
_ROLE_6_TOKENS = (
    "tmb",
    "substrate",
    "opd",
    "abts",
    "pnpp",
    "ecl",
    "viability",
    "celltiter",
    "alamar",
    "resazurin",
    "mtt",
    "wst",
    "ctg",
    "lucifer",
    "atp",
    "dye",
    "fluor",
    "sybr",
    "picogreen",
    "qubit",
    "bca",
    "bradford",
    "coomassie",
    "chromogen",
    "develop",
    "elut",
)
_ROLE_0_TOKENS = ("coat", "capture", "seed", "cells", "cell_")
_ROLE_5_TOKENS = (
    "secondary",
    "ab2",
    "conjugate",
    "hrp",
    "streptavidin",
    "avidin",
    "biotin",
    "probe",
    "detect",
)
_ROLE_4_TOKENS = (
    "primary",
    "ab1",
    "enzyme",
    "mastermix",
    "pcr",
    "rt_",
    "rnp",
    "cas9",
    "grna",
    "sgrna",
    "gibson",
    "ligase",
    "lal",
    "limulus",
)
_ROLE_3_TOKENS = (
    "sample",
    "standard",
    "calibrator",
    "analyte",
    "antigen",
    "compound",
    "drug",
    "ligand",
    "inhibitor",
    "treat",
    "template",
    "dna",
    "rna",
    "plasmid",
    "lysate",
    "endotoxin",
)
_ROLE_2_TOKENS = (
    "block",
    "bsa",
    "casein",
    "milk",
    "neutraliz",
    "bind",
    "bead",
    "spri",
    "ampure",
)

LABEL_TO_CODE: dict[str, int] = {
    "clean": 0,
    "swap_order": 1,
    "wrong_volume": 2,
    "wrong_unit": 3,
    "missing_step": 4,
    "wrong_temperature": 5,
    "wrong_time": 6,
    "wrong_wavelength": 7,
}
CODE_TO_LABEL: tuple[str, ...] = (
    "clean",
    "swap_order",
    "wrong_volume",
    "wrong_unit",
    "missing_step",
    "wrong_temperature",
    "wrong_time",
    "wrong_wavelength",
)


@dataclass(frozen=True, slots=True)
class _LocEntry:
    """Cached parsed metadata for a location or container identifier string."""

    stripped: str
    kind: int
    explicit_plate: str | None
    norm_coord: str
    canon_loc_p1: str
    lower: str
    is_stop: bool
    transfer_role: int


_LOC_CACHE: dict[str, _LocEntry] = {}
_PLATE_CACHE: dict[str, str] = {}
_BARE_WELL_CANON_CACHE: dict[tuple[str, str], str] = {}


def _compute_transfer_role_and_stop(src_low: str) -> tuple[bool, int]:
    is_stop = any(tok in src_low for tok in _STOP_TOKENS)
    if is_stop:
        return True, 7
    if any(tok in src_low for tok in _ROLE_6_TOKENS):
        return False, 6
    if any(tok in src_low for tok in _ROLE_0_TOKENS):
        return False, 0
    if any(tok in src_low for tok in _ROLE_5_TOKENS):
        return False, 5
    if any(tok in src_low for tok in _ROLE_4_TOKENS):
        return False, 4
    if any(tok in src_low for tok in _ROLE_3_TOKENS):
        return False, 3
    if any(tok in src_low for tok in _ROLE_2_TOKENS):
        return False, 2
    return False, 1


def _intern_plate_str(raw: str) -> str:
    hit = _PLATE_CACHE.get(raw)
    if hit is not None:
        return hit
    stripped = raw.strip()
    if not stripped:
        raise ValueError("plate must be a non-empty string")
    norm = stripped.lower()
    if len(_PLATE_CACHE) < 16384:
        _PLATE_CACHE[raw] = norm
    return norm


def _intern_location(raw: str) -> _LocEntry:
    hit = _LOC_CACHE.get(raw)
    if hit is not None:
        return hit
    stripped = raw.strip()
    if not stripped:
        raise ValueError("location must be a non-empty string")
    low = stripped.lower()
    is_stop, role = _compute_transfer_role_and_stop(low)

    if ":" in stripped:
        prefix, rest = stripped.split(":", 1)
        prefix_norm = prefix.strip().lower()
        rest_s = rest.strip()
        if prefix_norm in _EXTERNAL_PREFIXES:
            canon_p1 = f"{prefix_norm}:{rest_s.lower()}"
            entry = _LocEntry(
                stripped=stripped,
                kind=LOC_EXT,
                explicit_plate=None,
                norm_coord=canon_p1,
                canon_loc_p1=canon_p1,
                lower=low,
                is_stop=is_stop,
                transfer_role=role,
            )
        else:
            m = _BARE_WELL_RE.match(rest_s)
            coord = f"{m.group(1).upper()}{int(m.group(2))}" if m is not None else rest_s.upper()
            canon_w = f"{prefix_norm}:{coord}"
            entry = _LocEntry(
                stripped=stripped,
                kind=LOC_EXPLICIT_WELL,
                explicit_plate=prefix_norm,
                norm_coord=coord,
                canon_loc_p1=canon_w,
                lower=low,
                is_stop=is_stop,
                transfer_role=role,
            )
    else:
        m = _BARE_WELL_RE.match(stripped)
        if m is not None:
            coord = f"{m.group(1).upper()}{int(m.group(2))}"
            entry = _LocEntry(
                stripped=stripped,
                kind=LOC_BARE_WELL,
                explicit_plate=None,
                norm_coord=coord,
                canon_loc_p1=f"plate1:{coord}",
                lower=low,
                is_stop=is_stop,
                transfer_role=role,
            )
        elif low in _EXTERNAL_PREFIXES:
            entry = _LocEntry(
                stripped=stripped,
                kind=LOC_EXT,
                explicit_plate=None,
                norm_coord=low,
                canon_loc_p1=low,
                lower=low,
                is_stop=is_stop,
                transfer_role=role,
            )
        else:
            entry = _LocEntry(
                stripped=stripped,
                kind=LOC_BARE_CONTAINER,
                explicit_plate=None,
                norm_coord=low,
                canon_loc_p1=low,
                lower=low,
                is_stop=is_stop,
                transfer_role=role,
            )

    if len(_LOC_CACHE) < 32768:
        _LOC_CACHE[raw] = entry
    return entry


def _resolve_bare_well_canon(default_plate: str, norm_coord: str) -> str:
    key = (default_plate, norm_coord)
    hit = _BARE_WELL_CANON_CACHE.get(key)
    if hit is not None:
        return hit
    val = f"{default_plate}:{norm_coord}"
    if len(_BARE_WELL_CANON_CACHE) < 16384:
        _BARE_WELL_CANON_CACHE[key] = val
    return val


def classify_schema_error(raw_item: Any, idx: int, exc: ValueError) -> dict[str, Any]:
    """Map a schema-invalid candidate step dict to the closest error category at ``idx``."""
    msg = str(exc)
    if isinstance(raw_item, dict):
        stype = raw_item.get("type")
        if stype in ("transfer", "mix", "wash"):
            unit = raw_item.get("unit", "uL")
            if unit not in ("uL", "mL"):
                return {
                    "label": "wrong_unit",
                    "step_index": idx,
                    "reason": f"step {idx} has invalid volume unit {unit!r} ({msg})",
                }
        if stype == "incubate":
            t_unit = raw_item.get("time_unit", raw_item.get("unit", "min"))
            if t_unit not in ("min", "s"):
                return {
                    "label": "wrong_time",
                    "step_index": idx,
                    "reason": f"step {idx} has invalid time_unit {t_unit!r} ({msg})",
                }
    lower_msg = msg.lower()
    if "temperature" in lower_msg:
        label = "wrong_temperature"
    elif "time_unit" in lower_msg or "time" in lower_msg:
        label = "wrong_time"
    elif "unit" in lower_msg:
        label = "wrong_unit"
    elif "volume" in lower_msg or "cycles" in lower_msg:
        label = "wrong_volume"
    elif "wavelength" in lower_msg:
        label = "wrong_wavelength"
    else:
        label = "swap_order"
    return {
        "label": label,
        "step_index": idx,
        "reason": f"step {idx} failed schema validation: {msg}",
    }


def _check_vol_step_bound_code(
    op: int,
    raw_vol: float,
    vol_ul: float,
    unit_code: int,
    touches_well: bool,
) -> int:
    if op in (OP_TRANSFER, OP_MIX):
        if unit_code == UNIT_ML and ((touches_well and vol_ul > 300.0) or raw_vol >= 5.0):
            return LABEL_TO_CODE["wrong_unit"]
        if op == OP_TRANSFER and not touches_well and unit_code == UNIT_UL and raw_vol <= 10.0:
            return LABEL_TO_CODE["wrong_unit"]
        if touches_well and (vol_ul < 1.0 or vol_ul > 300.0):
            return LABEL_TO_CODE["wrong_volume"]
        if not touches_well and (vol_ul < 1.0 or vol_ul > 50000.0):
            return LABEL_TO_CODE["wrong_volume"]
        return 0
    # OP_WASH
    if unit_code == UNIT_ML and vol_ul > 2000.0:
        return LABEL_TO_CODE["wrong_unit"]
    if unit_code == UNIT_UL and raw_vol <= 5.0:
        return LABEL_TO_CODE["wrong_unit"]
    if vol_ul < 50.0 or vol_ul > 2000.0:
        return LABEL_TO_CODE["wrong_volume"]
    return 0


def _format_bound_reason(
    idx: int,
    op: int,
    code: int,
    raw_vol: float,
    vol_ul: float,
    unit_code: int,
    touches_well: bool,
    temp_c: float,
    time_val: float,
    tunit_code: int,
    wavelength: int,
    max_incubate_min: float,
) -> str:
    op_name = (
        "transfer"
        if op == OP_TRANSFER
        else ("mix" if op == OP_MIX else ("wash" if op == OP_WASH else "incubate"))
    )
    if code == LABEL_TO_CODE["wrong_unit"]:
        if op in (OP_TRANSFER, OP_MIX):
            if unit_code == UNIT_ML:
                return f"step {idx} {op_name} uses {raw_vol:g} mL (expected uL)"
            return f"step {idx} bulk transfer uses {raw_vol:g} uL (expected mL)"
        if unit_code == UNIT_ML:
            return f"step {idx} wash uses {raw_vol:g} mL (expected uL)"
        return f"step {idx} wash uses {raw_vol:g} uL (expected mL)"
    if code == LABEL_TO_CODE["wrong_volume"]:
        if op in (OP_TRANSFER, OP_MIX):
            if touches_well:
                return f"step {idx} {op_name} volume {vol_ul:g} uL outside [1, 300] uL"
            return f"step {idx} transfer volume {vol_ul:g} uL outside [1, 50000] uL"
        return f"step {idx} wash volume {vol_ul:g} uL outside [50, 2000] uL"
    if code == LABEL_TO_CODE["wrong_temperature"]:
        return f"step {idx} incubate temperature {temp_c:g} C outside [4, 95] C"
    if code == LABEL_TO_CODE["wrong_time"]:
        if tunit_code == TUNIT_SEC:
            return f"step {idx} incubate duration {time_val:g} s outside [5, 600] s"
        return (
            f"step {idx} incubate duration {time_val:g} min outside "
            f"[1, {max_incubate_min:g}] min"
        )
    return (
        f"step {idx} read wavelength {wavelength} nm outside "
        f"[{_MIN_WAVELENGTH_NM}, {_MAX_WAVELENGTH_NM}] nm"
    )


@dataclass(slots=True)
class CompiledProtocol:
    """Pre-compiled integer-slot representation of a candidate protocol sequence."""

    num_steps: int
    default_plate: str
    well_names: Sequence[str]
    plate_names: Sequence[str]
    reagent_names: Sequence[str]
    plate_well_masks: Sequence[int]
    all_wells_mask: int

    # Per-step integer & scalar columns (length == num_steps)
    op_codes: Sequence[int]
    src_well_ids: Sequence[int]
    dst_well_ids: Sequence[int]
    reagent_ids: Sequence[int]
    src_plate_ids: Sequence[int]
    dst_plate_ids: Sequence[int]
    plate_masks: Sequence[int]
    stage_ids: Sequence[int]
    raw_src_strs: Sequence[str]
    raw_dst_strs: Sequence[str]
    raw_plate_strs: Sequence[str | None]
    raw_volumes: Sequence[float]
    volumes_ul: Sequence[float]
    unit_codes: Sequence[int]
    touches_well: Sequence[bool]
    temperatures_c: Sequence[float]
    times_val: Sequence[float]
    time_unit_codes: Sequence[int]
    cycles_arr: Sequence[int]
    wavelengths: Sequence[int]
    is_stop_transfer: Sequence[bool]
    transfer_roles: Sequence[int]

    # Structural summary indices & fast-skip flags
    first_fill_step: Sequence[int]
    has_well_src_transfer: bool
    has_mix: bool
    has_read: bool
    read_indices: Sequence[int]
    plate_wash_indices: Sequence[int]
    incubate_indices: Sequence[int]

    # Schema errors (if any raw dict failed validation)
    first_schema_error: dict[str, Any] | None
    all_schema_errors: Sequence[tuple[int, str, str]]
    raw_has_read_dict: bool

    # Precomputed default-bound hits (for DEFAULT_MAX_INCUBATE_MIN)
    first_vol_bound_idx: int
    first_vol_bound_code: int
    first_inc_read_bound_idx: int
    first_inc_read_bound_code: int


@dataclass(slots=True)
class CompiledProtocolBatch:
    """Vectorized columnar/tensor batch over multiple ``CompiledProtocol`` instances."""

    protocols: tuple[CompiledProtocol, ...]
    reagent_vocab: dict[str, int]
    well_vocab: dict[str, int]
    plate_vocab: dict[str, int]
    max_steps: int
    # Packed flat columnar buffers of shape (B * max_steps,) for C/SIMD/PyTorch sweeps
    op_codes_buf: array[int]
    raw_volumes_buf: array[float]
    volumes_ul_buf: array[float]
    unit_codes_buf: array[int]
    touches_well_buf: array[int]
    temperatures_buf: array[float]
    times_buf: array[float]
    time_units_buf: array[int]
    wavelengths_buf: array[int]
    stage_ids_buf: array[int]


def _parse_single_step_fast(
    item: Step | dict[str, Any],
) -> tuple[
    int,  # op
    _LocEntry | None,  # src_or_well_entry
    _LocEntry | None,  # dst_entry
    str | None,  # plate_norm
    str | None,  # raw_plate_stripped
    float,  # raw_vol
    float,  # vol_ul
    int,  # unit_code
    float,  # temp_c
    float,  # time_val
    int,  # tunit_code
    int,  # cycles
    int,  # wavelength (-1 if None)
] | None:
    se: _LocEntry | None
    de: _LocEntry | None
    we: _LocEntry | None
    vol: Any
    temp: Any
    tm: Any
    wl: Any
    if isinstance(item, TransferStep):
        se = _intern_location(item.source)
        de = _intern_location(item.dest)
        uc = UNIT_ML if item.unit == "mL" else UNIT_UL
        vul = item.volume * 1000.0 if uc == UNIT_ML else item.volume
        return (OP_TRANSFER, se, de, None, None, item.volume, vul, uc, 0.0, 0.0, 0, 0, -1)
    if isinstance(item, MixStep):
        we = _intern_location(item.well)
        uc = UNIT_ML if item.unit == "mL" else UNIT_UL
        vul = item.volume * 1000.0 if uc == UNIT_ML else item.volume
        return (OP_MIX, we, None, None, None, item.volume, vul, uc, 0.0, 0.0, 0, item.cycles, -1)
    if isinstance(item, IncubateStep):
        p_norm = _intern_plate_str(item.plate) if item.plate is not None else None
        tuc = TUNIT_SEC if item.time_unit == "s" else TUNIT_MIN
        return (
            OP_INCUBATE,
            None,
            None,
            p_norm,
            item.plate,
            0.0,
            0.0,
            0,
            item.temperature,
            item.time,
            tuc,
            0,
            -1,
        )
    if isinstance(item, WashStep):
        we = _intern_location(item.well) if item.well is not None else None
        p_norm = _intern_plate_str(item.plate) if item.plate is not None else None
        uc = UNIT_ML if item.unit == "mL" else UNIT_UL
        vul = item.volume * 1000.0 if uc == UNIT_ML else item.volume
        return (
            OP_WASH,
            we,
            None,
            p_norm,
            item.plate,
            item.volume,
            vul,
            uc,
            0.0,
            0.0,
            0,
            item.cycles,
            -1,
        )
    if isinstance(item, ReadStep):
        p_norm = _intern_plate_str(item.plate)
        wl = item.wavelength if item.wavelength is not None else -1
        return (OP_READ, None, None, p_norm, item.plate, 0.0, 0.0, 0, 0.0, 0.0, 0, 0, wl)

    if not isinstance(item, dict):
        return None

    stype = item.get("type")
    if stype == "transfer":
        src = item.get("source")
        dst = item.get("dest")
        vol = item.get("volume")
        unit = item.get("unit", "uL")
        if (
            type(src) is not str
            or type(dst) is not str
            or type(vol) not in (int, float)
            or (unit != "uL" and unit != "mL")
        ):
            return None
        fvol = float(vol)
        if not (0.0 < fvol < _INF):
            return None
        se = _LOC_CACHE.get(src)
        if se is None:
            try:
                se = _intern_location(src)
            except ValueError:
                return None
        de = _LOC_CACHE.get(dst)
        if de is None:
            try:
                de = _intern_location(dst)
            except ValueError:
                return None
        if se.canon_loc_p1 == de.canon_loc_p1:
            return None
        uc = UNIT_ML if unit == "mL" else UNIT_UL
        vul = fvol * 1000.0 if uc == UNIT_ML else fvol
        return (OP_TRANSFER, se, de, None, None, fvol, vul, uc, 0.0, 0.0, 0, 0, -1)

    if stype == "mix":
        well = item.get("well")
        vol = item.get("volume")
        cycles = item.get("cycles")
        unit = item.get("unit", "uL")
        if (
            type(well) is not str
            or type(vol) not in (int, float)
            or type(cycles) is not int
            or cycles < 1
            or (unit != "uL" and unit != "mL")
        ):
            return None
        fvol = float(vol)
        if not (0.0 < fvol < _INF):
            return None
        we = _LOC_CACHE.get(well)
        if we is None:
            try:
                we = _intern_location(well)
            except ValueError:
                return None
        uc = UNIT_ML if unit == "mL" else UNIT_UL
        vul = fvol * 1000.0 if uc == UNIT_ML else fvol
        return (OP_MIX, we, None, None, None, fvol, vul, uc, 0.0, 0.0, 0, cycles, -1)

    if stype == "incubate":
        temp = item.get("temperature")
        tm = item.get("time")
        t_unit = item.get("time_unit", item.get("unit", "min"))
        plate = item.get("plate")
        if (
            type(temp) not in (int, float)
            or type(tm) not in (int, float)
            or (t_unit != "min" and t_unit != "s")
        ):
            return None
        ftemp = float(temp)
        ftm = float(tm)
        if not (-273.15 < ftemp < _INF and 0.0 < ftm < _INF):
            return None
        if plate is None:
            p_norm = None
            p_raw = None
        elif type(plate) is str:
            p_raw = plate.strip()
            if not p_raw:
                return None
            p_norm = _PLATE_CACHE.get(p_raw) or _intern_plate_str(p_raw)
        else:
            return None
        tuc = TUNIT_SEC if t_unit == "s" else TUNIT_MIN
        return (OP_INCUBATE, None, None, p_norm, p_raw, 0.0, 0.0, 0, ftemp, ftm, tuc, 0, -1)

    if stype == "wash":
        well = item.get("well")
        plate = item.get("plate")
        vol = item.get("volume")
        cycles = item.get("cycles")
        unit = item.get("unit", "uL")
        if (
            (well is None and plate is None)
            or type(vol) not in (int, float)
            or type(cycles) is not int
            or cycles < 1
            or (unit != "uL" and unit != "mL")
        ):
            return None
        fvol = float(vol)
        if not (0.0 < fvol < _INF):
            return None
        we = None
        if well is not None:
            if type(well) is not str:
                return None
            try:
                we = _intern_location(well)
            except ValueError:
                return None
            if we.kind not in (LOC_EXPLICIT_WELL, LOC_BARE_WELL):
                return None
        p_norm = None
        p_raw = None
        if plate is not None:
            if type(plate) is not str:
                return None
            p_raw = plate.strip()
            if not p_raw:
                return None
            p_norm = p_raw.lower()
        if we is not None and p_norm is not None:
            w_p = we.explicit_plate if we.kind == LOC_EXPLICIT_WELL else p_norm
            if w_p != p_norm:
                return None
        uc = UNIT_ML if unit == "mL" else UNIT_UL
        vul = fvol * 1000.0 if uc == UNIT_ML else fvol
        return (OP_WASH, we, None, p_norm, p_raw, fvol, vul, uc, 0.0, 0.0, 0, cycles, -1)

    if stype == "read":
        plate = item.get("plate")
        mode = item.get("mode")
        wl = item.get("wavelength")
        if type(plate) is not str or type(mode) is not str:
            return None
        p_raw = plate.strip()
        m_clean = mode.strip().lower()
        if not p_raw or m_clean not in _VALID_READ_MODES_SET:
            return None
        if wl is None:
            if m_clean not in _OPTIONAL_WAVELENGTH_MODES:
                return None
            wl_int = -1
        elif type(wl) is int and wl >= 1:
            wl_int = wl
        else:
            return None
        return (OP_READ, None, None, p_raw.lower(), p_raw, 0.0, 0.0, 0, 0.0, 0.0, 0, 0, wl_int)

    return None


_EMPTY_INT: tuple[int, ...] = ()
_EMPTY_STR: tuple[str, ...] = ()
_EMPTY_BOOL: tuple[bool, ...] = ()


def compile_protocol(
    raw_steps: Sequence[Step | dict[str, Any]],
    *,
    stop_on_first_schema_error: bool = False,
    lightweight: bool = False,
) -> CompiledProtocol:
    """Compile a sequence of steps or step dicts into contiguous integer slot IDs."""
    parsed_tuples: list[Any] = []
    first_schema_error: dict[str, Any] | None = None
    all_schema_errors: list[tuple[int, str, str]] = []
    raw_has_read_dict = False
    explicit_plates: set[str] = set()

    for idx, item in enumerate(raw_steps):
        if isinstance(item, dict) and item.get("type") == "read":
            raw_has_read_dict = True
        fast = _parse_single_step_fast(item)
        if fast is None:
            if isinstance(item, dict):
                try:
                    step_obj = step_from_dict(item)
                    fast = _parse_single_step_fast(step_obj)
                except ValueError as exc:
                    err = classify_schema_error(item, idx, exc)
                    if stop_on_first_schema_error:
                        return CompiledProtocol(
                            num_steps=len(raw_steps),
                            default_plate="plate1",
                            well_names=_EMPTY_STR,
                            plate_names=_EMPTY_STR,
                            reagent_names=_EMPTY_STR,
                            plate_well_masks=_EMPTY_INT,
                            all_wells_mask=0,
                            op_codes=_EMPTY_INT,
                            src_well_ids=_EMPTY_INT,
                            dst_well_ids=_EMPTY_INT,
                            reagent_ids=_EMPTY_INT,
                            src_plate_ids=_EMPTY_INT,
                            dst_plate_ids=_EMPTY_INT,
                            plate_masks=_EMPTY_INT,
                            stage_ids=_EMPTY_INT,
                            raw_src_strs=_EMPTY_STR,
                            raw_dst_strs=_EMPTY_STR,
                            raw_plate_strs=_EMPTY_STR,
                            raw_volumes=(),
                            volumes_ul=(),
                            unit_codes=_EMPTY_INT,
                            touches_well=_EMPTY_BOOL,
                            temperatures_c=(),
                            times_val=(),
                            time_unit_codes=_EMPTY_INT,
                            cycles_arr=_EMPTY_INT,
                            wavelengths=_EMPTY_INT,
                            is_stop_transfer=_EMPTY_BOOL,
                            transfer_roles=_EMPTY_INT,
                            first_fill_step=_EMPTY_INT,
                            has_well_src_transfer=False,
                            has_mix=False,
                            has_read=False,
                            read_indices=_EMPTY_INT,
                            plate_wash_indices=_EMPTY_INT,
                            incubate_indices=_EMPTY_INT,
                            first_schema_error=err,
                            all_schema_errors=((idx, err["label"], err["reason"]),),
                            raw_has_read_dict=raw_has_read_dict,
                            first_vol_bound_idx=-1,
                            first_vol_bound_code=0,
                            first_inc_read_bound_idx=-1,
                            first_inc_read_bound_code=0,
                        )
                    if first_schema_error is None:
                        first_schema_error = err
                    all_schema_errors.append((idx, err["label"], err["reason"]))
                    parsed_tuples.append(None)
                    continue
            else:
                try:
                    bad_raw: Any = item
                    step_from_dict(bad_raw)
                except ValueError as exc:
                    err = classify_schema_error(item, idx, exc)
                    if first_schema_error is None:
                        first_schema_error = err
                    all_schema_errors.append((idx, err["label"], err["reason"]))
                    if stop_on_first_schema_error:
                        break
                    parsed_tuples.append(None)
                    continue

        assert fast is not None
        parsed_tuples.append(fast)
        se = fast[1]
        de = fast[2]
        p_norm = fast[3]
        if se is not None and se.explicit_plate is not None:
            explicit_plates.add(se.explicit_plate)
        if de is not None and de.explicit_plate is not None:
            explicit_plates.add(de.explicit_plate)
        if p_norm is not None:
            explicit_plates.add(p_norm)

    default_plate = next(iter(explicit_plates)) if len(explicit_plates) == 1 else "plate1"
    is_p1 = default_plate == "plate1"

    well_map: dict[str, tuple[int, int]] = {}
    well_names_list: list[str] = []
    first_fill: list[int] = []
    plate_map: dict[str, int] = {}
    plate_names_list: list[str] = []
    p_well_masks: list[int] = []
    reagent_map: dict[str, int] = {}
    reagent_names_list: list[str] = []

    def _get_plate_id(p_str: str) -> int:
        pid = plate_map.get(p_str)
        if pid is None:
            pid = len(plate_names_list)
            plate_map[p_str] = pid
            plate_names_list.append(p_str)
            p_well_masks.append(0)
        return pid

    def _resolve_well_plate(entry: _LocEntry) -> tuple[int, int]:
        k = entry.kind
        if k == LOC_EXT:
            if not lightweight and entry.canon_loc_p1 not in reagent_map:
                reagent_map[entry.canon_loc_p1] = len(reagent_names_list)
                reagent_names_list.append(entry.canon_loc_p1)
            return -1, -1
        if k == LOC_EXPLICIT_WELL:
            cw = entry.canon_loc_p1
            wp = well_map.get(cw)
            if wp is not None:
                return wp
            assert entry.explicit_plate is not None
            pid = _get_plate_id(entry.explicit_plate)
            wid = len(well_names_list)
            wp = (wid, pid)
            well_map[cw] = wp
            well_names_list.append(cw)
            first_fill.append(-1)
            p_well_masks[pid] |= 1 << wid
            return wp
        if k == LOC_BARE_WELL:
            cw = (
                entry.canon_loc_p1
                if is_p1
                else _resolve_bare_well_canon(default_plate, entry.norm_coord)
            )
            wp = well_map.get(cw)
            if wp is not None:
                return wp
            pid = _get_plate_id(default_plate)
            wid = len(well_names_list)
            wp = (wid, pid)
            well_map[cw] = wp
            well_names_list.append(cw)
            first_fill.append(-1)
            p_well_masks[pid] |= 1 << wid
            return wp
        return -1, _get_plate_id(entry.lower)

    n = len(parsed_tuples)
    op_codes: list[int] = [OP_INVALID] * n
    src_well_ids: list[int] = [-1] * n
    dst_well_ids: list[int] = [-1] * n
    src_plate_ids: list[int] = [-1] * n
    dst_plate_ids: list[int] = [-1] * n
    plate_masks: list[int] = [0] * n
    raw_src_strs: list[str] = [""] * n
    raw_plate_strs: list[str | None] = [None] * n
    raw_volumes: list[float] = [0.0] * n
    volumes_ul: list[float] = [0.0] * n
    unit_codes: list[int] = [0] * n
    touches_well_list: list[bool] = [False] * n
    temperatures_c: list[float] = [0.0] * n
    times_val: list[float] = [0.0] * n
    time_unit_codes: list[int] = [0] * n
    wavelengths: list[int] = [-1] * n

    reagent_ids: list[int] = [] if lightweight else [-1] * n
    stage_ids: list[int] = [] if lightweight else [0] * n
    raw_dst_strs: list[str] = [] if lightweight else [""] * n
    cycles_arr: list[int] = [] if lightweight else [0] * n
    is_stop_list: list[bool] = [] if lightweight else [False] * n
    transfer_roles: list[int] = [] if lightweight else [1] * n

    has_well_src_transfer = False
    has_mix = False
    has_read = False
    read_indices: list[int] = []
    plate_wash_indices: list[int] = []
    incubate_indices: list[int] = []

    first_vol_bound_idx = -1
    first_vol_bound_code = 0
    first_inc_read_bound_idx = -1
    first_inc_read_bound_code = 0

    cur_stage = 0
    for idx, pt in enumerate(parsed_tuples):
        if not lightweight:
            stage_ids[idx] = cur_stage
        if pt is None:
            continue
        op, se, de, p_norm, p_raw, rvol, vul, uc, temp_c, tm_val, tuc, cyc, wl = pt
        op_codes[idx] = op

        if op == OP_TRANSFER:
            assert se is not None and de is not None
            sw, sp = _resolve_well_plate(se)
            dw, dp = _resolve_well_plate(de)
            src_well_ids[idx] = sw
            dst_well_ids[idx] = dw
            src_plate_ids[idx] = sp
            dst_plate_ids[idx] = dp
            if dw >= 0 and first_fill[dw] < 0:
                first_fill[dw] = idx
            plate_masks[idx] = (1 << sp if sp >= 0 else 0) | (1 << dp if dp >= 0 else 0)
            raw_src_strs[idx] = se.stripped
            raw_volumes[idx] = rvol
            volumes_ul[idx] = vul
            unit_codes[idx] = uc
            tw = sw >= 0 or dw >= 0
            touches_well_list[idx] = tw
            if not lightweight:
                raw_dst_strs[idx] = de.stripped
                is_stop_list[idx] = se.is_stop
                transfer_roles[idx] = se.transfer_role
                if se.kind == LOC_EXT:
                    reagent_ids[idx] = reagent_map[se.canon_loc_p1]
            if sw >= 0:
                has_well_src_transfer = True
            if first_vol_bound_idx < 0:
                bcode = _check_vol_step_bound_code(OP_TRANSFER, rvol, vul, uc, tw)
                if bcode != 0:
                    first_vol_bound_idx = idx
                    first_vol_bound_code = bcode

        elif op == OP_MIX:
            assert se is not None
            has_mix = True
            sw, sp = _resolve_well_plate(se)
            src_well_ids[idx] = sw
            src_plate_ids[idx] = sp
            plate_masks[idx] = 1 << sp if sp >= 0 else 0
            raw_src_strs[idx] = se.stripped
            raw_volumes[idx] = rvol
            volumes_ul[idx] = vul
            unit_codes[idx] = uc
            touches_well_list[idx] = True
            if not lightweight:
                cycles_arr[idx] = cyc
            if first_vol_bound_idx < 0:
                bcode = _check_vol_step_bound_code(OP_MIX, rvol, vul, uc, True)
                if bcode != 0:
                    first_vol_bound_idx = idx
                    first_vol_bound_code = bcode

        elif op == OP_INCUBATE:
            incubate_indices.append(idx)
            raw_plate_strs[idx] = p_raw
            if p_norm is not None:
                pid = _get_plate_id(p_norm)
                src_plate_ids[idx] = pid
                plate_masks[idx] = 1 << pid
            temperatures_c[idx] = temp_c
            times_val[idx] = tm_val
            time_unit_codes[idx] = tuc
            cur_stage += 1
            if first_inc_read_bound_idx < 0:
                if temp_c < 4.0 or temp_c > 95.0:
                    first_inc_read_bound_idx = idx
                    first_inc_read_bound_code = LABEL_TO_CODE["wrong_temperature"]
                elif tuc == TUNIT_SEC and (tm_val < 5.0 or tm_val > 600.0):
                    first_inc_read_bound_idx = idx
                    first_inc_read_bound_code = LABEL_TO_CODE["wrong_time"]
                elif tuc == TUNIT_MIN and (tm_val < 1.0 or tm_val > DEFAULT_MAX_INCUBATE_MIN):
                    first_inc_read_bound_idx = idx
                    first_inc_read_bound_code = LABEL_TO_CODE["wrong_time"]

        elif op == OP_WASH:
            raw_plate_strs[idx] = p_raw
            pm = 0
            if p_norm is not None:
                pid = _get_plate_id(p_norm)
                dst_plate_ids[idx] = pid
                pm |= 1 << pid
            if se is not None:
                sw, sp = _resolve_well_plate(se)
                src_well_ids[idx] = sw
                src_plate_ids[idx] = sp
                raw_src_strs[idx] = se.stripped
                if sp >= 0:
                    pm |= 1 << sp
            else:
                plate_wash_indices.append(idx)
                cur_stage += 1
            plate_masks[idx] = pm
            raw_volumes[idx] = rvol
            volumes_ul[idx] = vul
            unit_codes[idx] = uc
            touches_well_list[idx] = True
            if not lightweight:
                cycles_arr[idx] = cyc
            if first_vol_bound_idx < 0:
                bcode = _check_vol_step_bound_code(OP_WASH, rvol, vul, uc, True)
                if bcode != 0:
                    first_vol_bound_idx = idx
                    first_vol_bound_code = bcode

        elif op == OP_READ:
            assert p_norm is not None
            has_read = True
            read_indices.append(idx)
            pid = _get_plate_id(p_norm)
            src_plate_ids[idx] = pid
            plate_masks[idx] = 1 << pid
            raw_plate_strs[idx] = p_raw
            wavelengths[idx] = wl
            cur_stage += 1
            if first_inc_read_bound_idx < 0 and wl >= 0:
                if wl < _MIN_WAVELENGTH_NM or wl > _MAX_WAVELENGTH_NM:
                    first_inc_read_bound_idx = idx
                    first_inc_read_bound_code = LABEL_TO_CODE["wrong_wavelength"]

    num_wells = len(well_names_list)

    return CompiledProtocol(
        num_steps=n,
        default_plate=default_plate,
        well_names=well_names_list,
        plate_names=plate_names_list,
        reagent_names=reagent_names_list,
        plate_well_masks=p_well_masks,
        all_wells_mask=(1 << num_wells) - 1,
        op_codes=op_codes,
        src_well_ids=src_well_ids,
        dst_well_ids=dst_well_ids,
        reagent_ids=reagent_ids,
        src_plate_ids=src_plate_ids,
        dst_plate_ids=dst_plate_ids,
        plate_masks=plate_masks,
        stage_ids=stage_ids,
        raw_src_strs=raw_src_strs,
        raw_dst_strs=raw_dst_strs,
        raw_plate_strs=raw_plate_strs,
        raw_volumes=raw_volumes,
        volumes_ul=volumes_ul,
        unit_codes=unit_codes,
        touches_well=touches_well_list,
        temperatures_c=temperatures_c,
        times_val=times_val,
        time_unit_codes=time_unit_codes,
        cycles_arr=cycles_arr,
        wavelengths=wavelengths,
        is_stop_transfer=is_stop_list,
        transfer_roles=transfer_roles,
        first_fill_step=first_fill,
        has_well_src_transfer=has_well_src_transfer,
        has_mix=has_mix,
        has_read=has_read,
        read_indices=read_indices,
        plate_wash_indices=plate_wash_indices,
        incubate_indices=incubate_indices,
        first_schema_error=first_schema_error,
        all_schema_errors=all_schema_errors,
        raw_has_read_dict=raw_has_read_dict,
        first_vol_bound_idx=first_vol_bound_idx,
        first_vol_bound_code=first_vol_bound_code,
        first_inc_read_bound_idx=first_inc_read_bound_idx,
        first_inc_read_bound_code=first_inc_read_bound_code,
    )


def _lexicographically_first_well(mask: int, well_names: Sequence[str]) -> str:
    """Return the lexicographically smallest canonical well name among set bits in ``mask``."""
    lsb = mask & -mask
    if lsb == mask:
        return well_names[lsb.bit_length() - 1]
    best: str | None = None
    tmp = mask
    while tmp:
        b = tmp & -tmp
        name = well_names[b.bit_length() - 1]
        if best is None or name < best:
            best = name
        tmp ^= b
    assert best is not None
    return best


def find_compiled_order_violations(
    cp: CompiledProtocol,
    *,
    include_uninitialized: bool = False,
    first_only: bool = False,
) -> list[tuple[int, int, str]]:
    """O(N) integer-slot and bitmask causal order-violation detector with 100% baseline parity."""
    n = cp.num_steps
    if n <= 1 and not include_uninitialized:
        return []

    ops = cp.op_codes
    sws = cp.src_well_ids
    dws = cp.dst_well_ids
    sps = cp.src_plate_ids
    dps = cp.dst_plate_ids
    pmasks = cp.plate_masks
    first_fill = cp.first_fill_step
    num_wells = len(cp.well_names)
    num_plates = len(cp.plate_names)
    p_well_masks = cp.plate_well_masks
    violations: list[tuple[int, int, str]] = []

    # 1. Well used (mixed or transferred from) before it is first filled (or never filled).
    if cp.has_mix or cp.has_well_src_transfer:
        for idx in range(n):
            op = ops[idx]
            if op == OP_MIX:
                w = sws[idx]
                if w >= 0:
                    fill_idx = first_fill[w]
                    if fill_idx >= 0 and idx < fill_idx:
                        v = (
                            idx,
                            fill_idx,
                            f"step {idx} mixes {cp.raw_src_strs[idx]} "
                            f"before step {fill_idx} fills it",
                        )
                        if first_only:
                            return [v]
                        violations.append(v)
                    elif fill_idx < 0 and include_uninitialized:
                        v = (
                            idx,
                            -1,
                            f"step {idx} mixes {cp.raw_src_strs[idx]} which is never filled",
                        )
                        if first_only:
                            return [v]
                        violations.append(v)
            elif op == OP_TRANSFER:
                w = sws[idx]
                if w >= 0:
                    fill_idx = first_fill[w]
                    if fill_idx >= 0 and idx < fill_idx:
                        v = (
                            idx,
                            fill_idx,
                            f"step {idx} transfers from {cp.raw_src_strs[idx]} "
                            f"before step {fill_idx} fills it",
                        )
                        if first_only:
                            return [v]
                        violations.append(v)
                    elif fill_idx < 0 and include_uninitialized:
                        v = (
                            idx,
                            -1,
                            f"step {idx} transfers from {cp.raw_src_strs[idx]} "
                            "which is never filled",
                        )
                        if first_only:
                            return [v]
                        violations.append(v)

    # 2. Transfer from well W before a mix of well W (with no refill between them): O(N) reverse.
    if cp.has_well_src_transfer and cp.has_mix:
        next_mix_idx = [-1] * num_wells
        rule2_hits: list[tuple[int, int]] = []
        for idx in range(n - 1, -1, -1):
            op = ops[idx]
            if op == OP_TRANSFER:
                sw = sws[idx]
                if sw >= 0 and next_mix_idx[sw] >= 0:
                    rule2_hits.append((idx, next_mix_idx[sw]))
                dw = dws[idx]
                if dw >= 0:
                    next_mix_idx[dw] = -1
            elif op == OP_MIX:
                mw = sws[idx]
                if mw >= 0:
                    next_mix_idx[mw] = idx
        if rule2_hits:
            rule2_hits.reverse()
            for i_idx, j_idx in rule2_hits:
                v = (
                    i_idx,
                    j_idx,
                    f"step {i_idx} transfers from {cp.raw_src_strs[i_idx]} "
                    f"before step {j_idx} mixes {cp.raw_src_strs[j_idx]}",
                )
                if first_only:
                    return [v]
                violations.append(v)

    # 2b. Mix of W followed by same-stage refill into W without remix: O(N) bitmask reverse.
    if cp.has_mix:
        stage_fill_mask = 0
        stage_mix_mask = 0
        earliest_fill = [0] * num_wells
        latest_mix = [0] * num_wells
        rule2b_hits: list[tuple[int, int, int]] = []

        for idx in range(n - 1, -1, -1):
            op = ops[idx]
            if op == OP_MIX:
                w = sws[idx]
                if w >= 0:
                    bit = 1 << w
                    if stage_fill_mask & bit:
                        r1 = earliest_fill[w]
                        remixed = bool(stage_mix_mask & bit) and latest_mix[w] > r1
                        if not remixed:
                            rule2b_hits.append((idx, r1, w))
                    if not (stage_mix_mask & bit):
                        stage_mix_mask |= bit
                        latest_mix[w] = idx
            elif op == OP_TRANSFER:
                dw = dws[idx]
                if dw >= 0:
                    stage_fill_mask |= 1 << dw
                    earliest_fill[dw] = idx
            elif op == OP_WASH:
                dp = dps[idx]
                sw = sws[idx]
                inv = 0
                if dp >= 0:
                    inv |= p_well_masks[dp]
                if sw >= 0:
                    inv |= 1 << sw
                keep = ~inv
                stage_fill_mask &= keep
                stage_mix_mask &= keep
            elif op == OP_INCUBATE:
                sp = sps[idx]
                if sp < 0:
                    stage_fill_mask = 0
                    stage_mix_mask = 0
                else:
                    keep = ~p_well_masks[sp]
                    stage_fill_mask &= keep
                    stage_mix_mask &= keep
            elif op == OP_READ:
                sp = sps[idx]
                keep = ~p_well_masks[sp]
                stage_fill_mask &= keep
                stage_mix_mask &= keep

        if rule2b_hits:
            rule2b_hits.reverse()
            for i_idx, r_idx, w_id in rule2b_hits:
                v = (
                    i_idx,
                    r_idx,
                    f"step {i_idx} mixes {cp.raw_src_strs[i_idx]} before step {r_idx} "
                    f"transfers into {cp.well_names[w_id]}",
                )
                if first_only:
                    return [v]
                violations.append(v)

    # Precompute O(1) plate summary indices only when needed by Rules 3, 3b, or 4.
    non_terminal_reads = [i for i in cp.read_indices if i + 1 < n]
    non_terminal_washes = [i for i in cp.plate_wash_indices if i + 1 < n]
    non_terminal_incs = [i for i in cp.incubate_indices if i + 1 < n]

    if not non_terminal_reads and not non_terminal_washes and not non_terminal_incs:
        return violations

    last_read_on_plate = [-1] * num_plates
    for r_i in cp.read_indices:
        last_read_on_plate[sps[r_i]] = r_i

    last_inc_on_plate = [-1] * num_plates
    for inc_i in cp.incubate_indices:
        sp = sps[inc_i]
        if sp < 0:
            for p_id in range(num_plates):
                last_inc_on_plate[p_id] = inc_i
        else:
            last_inc_on_plate[sp] = inc_i

    # 3. Read before incubate, or read before any preparation step on that plate.
    if non_terminal_reads:
        first_prep_on_plate = [n] * num_plates
        for idx in range(n):
            if ops[idx] != OP_READ:
                pm = pmasks[idx]
                while pm:
                    lsb = pm & -pm
                    p_id = lsb.bit_length() - 1
                    if idx < first_prep_on_plate[p_id]:
                        first_prep_on_plate[p_id] = idx
                    pm ^= lsb

        for i in non_terminal_reads:
            p_id = sps[i]
            p_bit = 1 << p_id
            p_name = cp.plate_names[p_id]
            prior_prep = first_prep_on_plate[p_id] < i
            washed = False
            for j in range(i + 1, n):
                op_j = ops[j]
                touches_p = bool(pmasks[j] & p_bit)
                if op_j == OP_WASH and touches_p:
                    if not prior_prep:
                        v = (i, j, f"step {i} reads {p_name} before step {j} prepares it")
                        if first_only:
                            return [v]
                        violations.append(v)
                        break
                    washed = True
                    continue
                if washed and op_j == OP_TRANSFER and touches_p:
                    break
                if op_j == OP_INCUBATE and (sps[j] < 0 or sps[j] == p_id):
                    v = (i, j, f"step {i} reads {p_name} before step {j} incubates it")
                    if first_only:
                        return [v]
                    violations.append(v)
                    break
                if op_j == OP_MIX and touches_p:
                    v = (i, j, f"step {i} reads {p_name} before step {j} mixes it")
                    if first_only:
                        return [v]
                    violations.append(v)
                    break
                if op_j == OP_TRANSFER and touches_p:
                    has_later_read = last_read_on_plate[p_id] > j
                    if not prior_prep or not has_later_read:
                        v = (i, j, f"step {i} reads {p_name} before step {j} prepares it")
                        if first_only:
                            return [v]
                        violations.append(v)
                        break
                if not prior_prep and touches_p:
                    v = (i, j, f"step {i} reads {p_name} before step {j} prepares it")
                    if first_only:
                        return [v]
                    violations.append(v)
                    break

    # 3b. Well-flow whole-plate wash check using incremental prefix well bitmasks.
    if non_terminal_washes:
        pre_wells_by_plate = [0] * num_plates
        unconsumed_by_plate = [0] * num_plates
        cursor = 0
        for i in non_terminal_washes:
            while cursor < i:
                op_k = ops[cursor]
                if op_k == OP_TRANSFER:
                    dw_k = dws[cursor]
                    if dw_k >= 0:
                        dp_k = dps[cursor]
                        w_bit = 1 << dw_k
                        pre_wells_by_plate[dp_k] |= w_bit
                        unconsumed_by_plate[dp_k] |= w_bit
                elif op_k == OP_READ:
                    unconsumed_by_plate[sps[cursor]] = 0
                elif op_k == OP_INCUBATE:
                    sp_k = sps[cursor]
                    if sp_k < 0:
                        for p_idx in range(num_plates):
                            unconsumed_by_plate[p_idx] = 0
                    else:
                        unconsumed_by_plate[sp_k] = 0
                elif op_k == OP_WASH and sws[cursor] < 0 and dps[cursor] >= 0:
                    unconsumed_by_plate[dps[cursor]] = 0
                cursor += 1

            p_id = dps[i]
            p_bit = 1 << p_id
            p_name = cp.plate_names[p_id]
            pre_mask = pre_wells_by_plate[p_id]
            has_unconsumed = unconsumed_by_plate[p_id] != 0
            post_wash_filled = 0

            for j in range(i + 1, n):
                op_j = ops[j]
                if op_j == OP_READ and sps[j] == p_id:
                    break
                if op_j == OP_INCUBATE and (sps[j] < 0 or sps[j] == p_id):
                    break
                if op_j == OP_TRANSFER and (pmasks[j] & p_bit):
                    if has_unconsumed:
                        v = (i, j, f"step {i} washes {p_name} before step {j} transfers on it")
                        if first_only:
                            return [v]
                        violations.append(v)
                        break
                    dw_j = dws[j]
                    if dw_j >= 0 and dps[j] == p_id:
                        post_wash_filled |= 1 << dw_j
                elif op_j == OP_MIX:
                    mw_j = sws[j]
                    if mw_j >= 0 and sps[j] == p_id:
                        m_bit = 1 << mw_j
                        if (pre_mask & m_bit) and not (post_wash_filled & m_bit):
                            v = (i, j, f"step {i} washes {p_name} before step {j} mixes it")
                            if first_only:
                                return [v]
                            violations.append(v)
                            break

    # 4. Well-flow incubate check using incremental prefix well & prep bitmasks.
    if non_terminal_incs:
        filled_all_mask = 0
        filled_by_plate = [0] * num_plates
        prep_plates_mask = 0
        any_prep_seen = False
        cursor = 0

        for i in non_terminal_incs:
            while cursor < i:
                op_k = ops[cursor]
                if op_k in (OP_TRANSFER, OP_MIX, OP_WASH):
                    any_prep_seen = True
                    prep_plates_mask |= pmasks[cursor]
                    if op_k == OP_TRANSFER:
                        dw_k = dws[cursor]
                        if dw_k >= 0:
                            w_bit = 1 << dw_k
                            filled_all_mask |= w_bit
                            filled_by_plate[dps[cursor]] |= w_bit
                cursor += 1

            sp_i = sps[i]
            is_global_inc = sp_i < 0
            target_p_mask = 0 if is_global_inc else (1 << sp_i)
            has_prior = any_prep_seen if is_global_inc else bool(prep_plates_mask & target_p_mask)
            wells_before_inc = filled_all_mask if is_global_inc else filled_by_plate[sp_i]
            post_inc_filled = 0

            for j in range(i + 1, n):
                op_j = ops[j]
                pm_j = pmasks[j]
                touches_target = (pm_j != 0) if is_global_inc else bool(pm_j & target_p_mask)
                if has_prior and touches_target and op_j in (OP_READ, OP_WASH, OP_INCUBATE):
                    break
                if op_j == OP_TRANSFER and touches_target:
                    if wells_before_inc == 0 and not has_prior:
                        v = (i, j, f"step {i} incubates before liquid handling step {j}")
                        if first_only:
                            return [v]
                        violations.append(v)
                        break
                    dw_j = dws[j]
                    if dw_j >= 0:
                        dp_j = dps[j]
                        if is_global_inc or dp_j == sp_i:
                            w_bit = 1 << dw_j
                            if (
                                sws[j] < 0
                                and not (wells_before_inc & w_bit)
                                and not (post_inc_filled & w_bit)
                            ):
                                if last_inc_on_plate[dp_j] <= j:
                                    v = (
                                        i,
                                        j,
                                        f"step {i} incubates before liquid handling step {j}",
                                    )
                                    if first_only:
                                        return [v]
                                    violations.append(v)
                                    break
                            post_inc_filled |= w_bit
                elif op_j == OP_MIX and touches_target:
                    mw_j = sws[j]
                    if mw_j >= 0 and not (post_inc_filled & (1 << mw_j)):
                        v = (i, j, f"step {i} incubates before liquid handling step {j}")
                        if first_only:
                            return [v]
                        violations.append(v)
                        break

    return violations


def verify_compiled_protocol(
    cp: CompiledProtocol,
    *,
    max_incubate_min: float = DEFAULT_MAX_INCUBATE_MIN,
    override_vol_bound: tuple[int, int] | None = None,
    override_inc_read_bound: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Execute exact symbolic digital-twin verification on a ``CompiledProtocol``."""
    if cp.first_schema_error is not None:
        return cp.first_schema_error

    # 1. Dependency order violations.
    violations = find_compiled_order_violations(cp, first_only=True)
    if violations:
        idx, _, reason = violations[0]
        return {"label": "swap_order", "step_index": idx, "reason": reason}

    # 2. Volume and unit sanity checks (TransferStep, MixStep, WashStep).
    if override_vol_bound is not None:
        vb_idx, vb_code = override_vol_bound
    else:
        vb_idx, vb_code = cp.first_vol_bound_idx, cp.first_vol_bound_code

    if vb_idx >= 0:
        lbl = CODE_TO_LABEL[vb_code]
        rsn = _format_bound_reason(
            vb_idx,
            cp.op_codes[vb_idx],
            vb_code,
            cp.raw_volumes[vb_idx],
            cp.volumes_ul[vb_idx],
            cp.unit_codes[vb_idx],
            cp.touches_well[vb_idx],
            0.0,
            0.0,
            0,
            -1,
            max_incubate_min,
        )
        return {"label": lbl, "step_index": vb_idx, "reason": rsn}

    # 3. Temperature, time, and wavelength sanity checks (IncubateStep, ReadStep).
    if override_inc_read_bound is not None:
        ib_idx, ib_code = override_inc_read_bound
    elif max_incubate_min == DEFAULT_MAX_INCUBATE_MIN:
        ib_idx, ib_code = cp.first_inc_read_bound_idx, cp.first_inc_read_bound_code
    else:
        ib_idx, ib_code = -1, 0
        ops = cp.op_codes
        for idx in range(cp.num_steps):
            op = ops[idx]
            if op == OP_INCUBATE:
                tc = cp.temperatures_c[idx]
                tm = cp.times_val[idx]
                tuc = cp.time_unit_codes[idx]
                if tc < 4.0 or tc > 95.0:
                    ib_idx, ib_code = idx, LABEL_TO_CODE["wrong_temperature"]
                    break
                if tuc == TUNIT_SEC and (tm < 5.0 or tm > 600.0):
                    ib_idx, ib_code = idx, LABEL_TO_CODE["wrong_time"]
                    break
                if tuc == TUNIT_MIN and (tm < 1.0 or tm > max_incubate_min):
                    ib_idx, ib_code = idx, LABEL_TO_CODE["wrong_time"]
                    break
            elif op == OP_READ:
                wl = cp.wavelengths[idx]
                if wl >= 0 and (wl < _MIN_WAVELENGTH_NM or wl > _MAX_WAVELENGTH_NM):
                    ib_idx, ib_code = idx, LABEL_TO_CODE["wrong_wavelength"]
                    break

    if ib_idx >= 0:
        lbl = CODE_TO_LABEL[ib_code]
        rsn = _format_bound_reason(
            ib_idx,
            cp.op_codes[ib_idx],
            ib_code,
            0.0,
            0.0,
            0,
            False,
            cp.temperatures_c[ib_idx],
            cp.times_val[ib_idx],
            cp.time_unit_codes[ib_idx],
            cp.wavelengths[ib_idx],
            max_incubate_min,
        )
        return {"label": lbl, "step_index": ib_idx, "reason": rsn}

    # 4. Missing-step state machine via O(1) integer bitmasks over well slots.
    init_mask = 0
    fill_ge1_mask = 0
    unmixed_ge2_mask = 0

    ops = cp.op_codes
    sws = cp.src_well_ids
    dws = cp.dst_well_ids
    sps = cp.src_plate_ids
    dps = cp.dst_plate_ids
    p_well_masks = cp.plate_well_masks
    all_wells_mask = cp.all_wells_mask
    n = cp.num_steps

    for idx in range(n):
        op = ops[idx]
        if op == OP_TRANSFER:
            sw = sws[idx]
            if sw >= 0:
                s_bit = 1 << sw
                if not (init_mask & s_bit):
                    return {
                        "label": "missing_step",
                        "step_index": idx,
                        "reason": (
                            f"step {idx} transfers from uninitialized well {cp.raw_src_strs[idx]}"
                        ),
                    }
                if unmixed_ge2_mask & s_bit:
                    return {
                        "label": "missing_step",
                        "step_index": idx,
                        "reason": (
                            f"step {idx} transfers from unmixed well {cp.raw_src_strs[idx]}"
                        ),
                    }
            dw = dws[idx]
            if dw >= 0:
                d_bit = 1 << dw
                init_mask |= d_bit
                if fill_ge1_mask & d_bit:
                    unmixed_ge2_mask |= d_bit
                else:
                    fill_ge1_mask |= d_bit
        elif op == OP_MIX:
            mw = sws[idx]
            if mw >= 0:
                m_bit = 1 << mw
                if not (init_mask & m_bit):
                    return {
                        "label": "missing_step",
                        "step_index": idx,
                        "reason": f"step {idx} mixes uninitialized well {cp.raw_src_strs[idx]}",
                    }
                unmixed_ge2_mask &= ~m_bit
        elif op == OP_INCUBATE:
            sp = sps[idx]
            pmask = all_wells_mask if sp < 0 else p_well_masks[sp]
            bad = unmixed_ge2_mask & pmask
            if bad:
                unmixed = _lexicographically_first_well(bad, cp.well_names)
                return {
                    "label": "missing_step",
                    "step_index": idx,
                    "reason": f"step {idx} incubates before mixing multi-reagent well {unmixed}",
                }
            keep = ~pmask
            fill_ge1_mask &= keep
            unmixed_ge2_mask &= keep
        elif op == OP_WASH:
            sw = sws[idx]
            if sw >= 0:
                w_bit = 1 << sw
                if unmixed_ge2_mask & w_bit:
                    w_name = cp.well_names[sw]
                    return {
                        "label": "missing_step",
                        "step_index": idx,
                        "reason": f"step {idx} washes unmixed multi-reagent well {w_name}",
                    }
                keep = ~w_bit
                fill_ge1_mask &= keep
                unmixed_ge2_mask &= keep
            elif dps[idx] >= 0:
                pmask = p_well_masks[dps[idx]]
                bad = unmixed_ge2_mask & pmask
                if bad:
                    unmixed = _lexicographically_first_well(bad, cp.well_names)
                    return {
                        "label": "missing_step",
                        "step_index": idx,
                        "reason": (
                            f"step {idx} washes {cp.raw_plate_strs[idx]} before mixing "
                            f"multi-reagent well {unmixed}"
                        ),
                    }
                keep = ~pmask
                fill_ge1_mask &= keep
                unmixed_ge2_mask &= keep
        elif op == OP_READ:
            pmask = p_well_masks[sps[idx]]
            bad = unmixed_ge2_mask & pmask
            if bad:
                unmixed = _lexicographically_first_well(bad, cp.well_names)
                return {
                    "label": "missing_step",
                    "step_index": idx,
                    "reason": (
                        f"step {idx} reads {cp.raw_plate_strs[idx]} before mixing "
                        f"multi-reagent well {unmixed}"
                    ),
                }
            keep = ~pmask
            fill_ge1_mask &= keep
            unmixed_ge2_mask &= keep

    if not cp.has_read and n >= 2:
        return {
            "label": "missing_step",
            "step_index": n,
            "reason": "protocol is missing a final read step",
        }

    return {
        "label": "clean",
        "step_index": None,
        "reason": "all sanity and dependency checks passed",
    }


def _check_any_step_bound(
    cp: CompiledProtocol,
    idx: int,
    max_incubate_min: float,
) -> tuple[str, str] | None:
    op = cp.op_codes[idx]
    if op in (OP_TRANSFER, OP_MIX, OP_WASH):
        code = _check_vol_step_bound_code(
            op,
            cp.raw_volumes[idx],
            cp.volumes_ul[idx],
            cp.unit_codes[idx],
            cp.touches_well[idx],
        )
        if code != 0:
            return (
                CODE_TO_LABEL[code],
                _format_bound_reason(
                    idx,
                    op,
                    code,
                    cp.raw_volumes[idx],
                    cp.volumes_ul[idx],
                    cp.unit_codes[idx],
                    cp.touches_well[idx],
                    0.0,
                    0.0,
                    0,
                    -1,
                    max_incubate_min,
                ),
            )
    elif op == OP_INCUBATE:
        tc = cp.temperatures_c[idx]
        tm = cp.times_val[idx]
        tuc = cp.time_unit_codes[idx]
        code = 0
        if tc < 4.0 or tc > 95.0:
            code = LABEL_TO_CODE["wrong_temperature"]
        elif tuc == TUNIT_SEC and (tm < 5.0 or tm > 600.0):
            code = LABEL_TO_CODE["wrong_time"]
        elif tuc == TUNIT_MIN and (tm < 1.0 or tm > max_incubate_min):
            code = LABEL_TO_CODE["wrong_time"]
        if code != 0:
            return (
                CODE_TO_LABEL[code],
                _format_bound_reason(
                    idx,
                    op,
                    code,
                    0.0,
                    0.0,
                    0,
                    False,
                    tc,
                    tm,
                    tuc,
                    -1,
                    max_incubate_min,
                ),
            )
    elif op == OP_READ:
        wl = cp.wavelengths[idx]
        if wl >= 0 and (wl < _MIN_WAVELENGTH_NM or wl > _MAX_WAVELENGTH_NM):
            code = LABEL_TO_CODE["wrong_wavelength"]
            return (
                CODE_TO_LABEL[code],
                _format_bound_reason(
                    idx, op, code, 0.0, 0.0, 0, False, 0.0, 0.0, 0, wl, max_incubate_min
                ),
            )
    return None


def verify_multi_errors_fast(
    raw_steps: Sequence[Step | dict[str, Any]],
    *,
    max_incubate_min: float = DEFAULT_MAX_INCUBATE_MIN,
) -> dict[str, Any]:
    """Multi-fault symbolic scan with 100.0% parity against ``baseline.predict_multi_errors``."""
    cp = compile_protocol(raw_steps, stop_on_first_schema_error=False)
    found: list[tuple[int, str, str]] = list(cp.all_schema_errors)
    seen_mask = 0
    for idx, _, _ in cp.all_schema_errors:
        seen_mask |= 1 << idx

    n = cp.num_steps
    for idx in range(n):
        if cp.op_codes[idx] == OP_INVALID or (seen_mask & (1 << idx)):
            continue
        bhit = _check_any_step_bound(cp, idx, max_incubate_min)
        if bhit is not None:
            found.append((idx, bhit[0], bhit[1]))
            seen_mask |= 1 << idx

    # Build clean subset if any schema errors occurred, else reuse cp directly!
    if cp.all_schema_errors:
        clean_orig_indices = [idx for idx in range(n) if cp.op_codes[idx] != OP_INVALID]
        clean_raw = [raw_steps[idx] for idx in clean_orig_indices]
        sub_cp = (
            compile_protocol(clean_raw, stop_on_first_schema_error=False)
            if clean_raw
            else None
        )
    elif n > 0:
        clean_orig_indices = list(range(n))
        sub_cp = cp
    else:
        clean_orig_indices = []
        sub_cp = None

    if sub_cp is not None and sub_cp.num_steps > 0:
        swapped_wells_mask = 0
        s_ops = sub_cp.op_codes
        s_sws = sub_cp.src_well_ids
        s_dws = sub_cp.dst_well_ids

        def _step_well_bits(sub_i: int) -> int:
            bits = 0
            sw = s_sws[sub_i]
            dw = s_dws[sub_i]
            if sw >= 0:
                bits |= 1 << sw
            if dw >= 0:
                bits |= 1 << dw
            return bits

        for sub_v_idx, sub_other_idx, sub_reason in find_compiled_order_violations(sub_cp):
            orig_idx = clean_orig_indices[sub_v_idx]
            swapped_wells_mask |= _step_well_bits(sub_v_idx)
            if 0 <= sub_other_idx < sub_cp.num_steps:
                swapped_wells_mask |= _step_well_bits(sub_other_idx)
            if not (seen_mask & (1 << orig_idx)):
                found.append((orig_idx, "swap_order", sub_reason))
                seen_mask |= 1 << orig_idx

        ever_filled_mask = 0
        for sub_i in range(sub_cp.num_steps):
            if s_ops[sub_i] == OP_TRANSFER and s_dws[sub_i] >= 0:
                ever_filled_mask |= 1 << s_dws[sub_i]

        init_mask = 0
        fill_ge1_mask = 0
        unmixed_ge2_mask = 0
        s_sps = sub_cp.src_plate_ids
        s_dps = sub_cp.dst_plate_ids
        s_pwm = sub_cp.plate_well_masks
        s_all_w = sub_cp.all_wells_mask
        not_swapped = ~swapped_wells_mask

        for sub_i, orig_idx in enumerate(clean_orig_indices):
            op = s_ops[sub_i]
            unseen = not (seen_mask & (1 << orig_idx))
            if op == OP_TRANSFER:
                sw = s_sws[sub_i]
                if sw >= 0:
                    s_bit = 1 << sw
                    if (
                        not (init_mask & s_bit)
                        and not (ever_filled_mask & s_bit)
                        and (not_swapped & s_bit)
                        and unseen
                    ):
                        found.append(
                            (
                                orig_idx,
                                "missing_step",
                                f"step {orig_idx} transfers from uninitialized well "
                                f"{sub_cp.raw_src_strs[sub_i]}",
                            )
                        )
                        seen_mask |= 1 << orig_idx
                        unseen = False
                    elif (unmixed_ge2_mask & s_bit) and (not_swapped & s_bit) and unseen:
                        found.append(
                            (
                                orig_idx,
                                "missing_step",
                                f"step {orig_idx} transfers from unmixed well "
                                f"{sub_cp.raw_src_strs[sub_i]}",
                            )
                        )
                        seen_mask |= 1 << orig_idx
                        unmixed_ge2_mask &= ~s_bit
                dw = s_dws[sub_i]
                if dw >= 0:
                    d_bit = 1 << dw
                    init_mask |= d_bit
                    if fill_ge1_mask & d_bit:
                        unmixed_ge2_mask |= d_bit
                    else:
                        fill_ge1_mask |= d_bit
            elif op == OP_MIX:
                mw = s_sws[sub_i]
                if mw >= 0:
                    m_bit = 1 << mw
                    if (
                        not (init_mask & m_bit)
                        and not (ever_filled_mask & m_bit)
                        and (not_swapped & m_bit)
                        and unseen
                    ):
                        found.append(
                            (
                                orig_idx,
                                "missing_step",
                                f"step {orig_idx} mixes uninitialized well "
                                f"{sub_cp.raw_src_strs[sub_i]}",
                            )
                        )
                        seen_mask |= 1 << orig_idx
                    unmixed_ge2_mask &= ~m_bit
            elif op == OP_INCUBATE:
                sp = s_sps[sub_i]
                pmask = s_all_w if sp < 0 else s_pwm[sp]
                bad = unmixed_ge2_mask & pmask & not_swapped
                if bad and unseen:
                    unmixed = _lexicographically_first_well(bad, sub_cp.well_names)
                    found.append(
                        (
                            orig_idx,
                            "missing_step",
                            f"step {orig_idx} incubates before mixing multi-reagent well {unmixed}",
                        )
                    )
                    seen_mask |= 1 << orig_idx
                keep = ~pmask
                fill_ge1_mask &= keep
                unmixed_ge2_mask &= keep
            elif op == OP_WASH:
                sw = s_sws[sub_i]
                if sw >= 0:
                    w_bit = 1 << sw
                    if (unmixed_ge2_mask & w_bit) and (not_swapped & w_bit) and unseen:
                        w_name = sub_cp.well_names[sw]
                        found.append(
                            (
                                orig_idx,
                                "missing_step",
                                f"step {orig_idx} washes unmixed multi-reagent well {w_name}",
                            )
                        )
                        seen_mask |= 1 << orig_idx
                    keep = ~w_bit
                    fill_ge1_mask &= keep
                    unmixed_ge2_mask &= keep
                elif s_dps[sub_i] >= 0:
                    pmask = s_pwm[s_dps[sub_i]]
                    bad = unmixed_ge2_mask & pmask & not_swapped
                    if bad and unseen:
                        unmixed = _lexicographically_first_well(bad, sub_cp.well_names)
                        found.append(
                            (
                                orig_idx,
                                "missing_step",
                                f"step {orig_idx} washes {sub_cp.raw_plate_strs[sub_i]} "
                                f"before mixing multi-reagent well {unmixed}",
                            )
                        )
                        seen_mask |= 1 << orig_idx
                    keep = ~pmask
                    fill_ge1_mask &= keep
                    unmixed_ge2_mask &= keep
            elif op == OP_READ:
                pmask = s_pwm[s_sps[sub_i]]
                bad = unmixed_ge2_mask & pmask & not_swapped
                if bad and unseen:
                    unmixed = _lexicographically_first_well(bad, sub_cp.well_names)
                    found.append(
                        (
                            orig_idx,
                            "missing_step",
                            f"step {orig_idx} reads {sub_cp.raw_plate_strs[sub_i]} "
                            f"before mixing multi-reagent well {unmixed}",
                        )
                    )
                    seen_mask |= 1 << orig_idx
                keep = ~pmask
                fill_ge1_mask &= keep
                unmixed_ge2_mask &= keep

    has_any_read = (sub_cp is not None and sub_cp.has_read) or cp.raw_has_read_dict
    if not has_any_read and n >= 2 and not (seen_mask & (1 << n)):
        found.append((n, "missing_step", "protocol is missing a final read step"))

    found.sort(key=lambda item: item[0])
    return {
        "labels": [lbl for _, lbl, _ in found],
        "step_indices": [pos for pos, _, _ in found],
        "reasons": [rsn for _, _, rsn in found],
    }


def _assign_compiled_plate_cycles(cp: CompiledProtocol) -> tuple[list[list[int]], int]:
    """Integer-indexed per-plate barrier cycle assignment matching ``_assign_plate_cycles``."""
    n = cp.num_steps
    ops = cp.op_codes
    sws = cp.src_well_ids
    dws = cp.dst_well_ids
    sps = cp.src_plate_ids
    dps = cp.dst_plate_ids
    pmasks = cp.plate_masks

    # Active plates match baseline._assign_plate_cycles
    active_plate_names = list(cp.plate_names)
    if not active_plate_names and cp.incubate_indices:
        active_plate_names = [canonical_plate(cp.default_plate)]

    num_p = len(active_plate_names)
    if num_p == 0:
        return [], 0

    all_p_mask = (1 << num_p) - 1
    plate_reads: list[list[int]] = [[] for _ in range(num_p)]
    plate_washes: list[list[int]] = [[] for _ in range(num_p)]
    plate_incubates: list[list[int]] = [[] for _ in range(num_p)]

    for idx in range(n):
        op = ops[idx]
        if op == OP_READ:
            plate_reads[sps[idx]].append(idx)
        elif op == OP_WASH and sws[idx] < 0 and dps[idx] >= 0:
            plate_washes[dps[idx]].append(idx)
        elif op == OP_INCUBATE:
            sp = sps[idx]
            if sp >= 0:
                plate_incubates[sp].append(idx)
            else:
                for p_id in range(num_p):
                    plate_incubates[p_id].append(idx)

    plate_cycles: list[list[int]] = [[0] * n for _ in range(num_p)]
    multi_p_ids = [
        p_id
        for p_id in range(num_p)
        if max(len(plate_reads[p_id]), len(plate_washes[p_id]), len(plate_incubates[p_id])) >= 2
    ]
    if not multi_p_ids:
        return plate_cycles, all_p_mask

    # Sort multi_p_ids by canonical plate name for exact lexicographical iteration parity
    multi_p_ids.sort(key=lambda pid: active_plate_names[pid])

    num_w = len(cp.well_names)
    well_depth = [-1] * num_w
    for idx in range(n):
        if ops[idx] == OP_TRANSFER and sws[idx] < 0 and dws[idx] >= 0:
            dw = dws[idx]
            if well_depth[dw] < 0:
                well_depth[dw] = 0

    changed = True
    while changed:
        changed = False
        for idx in range(n):
            if ops[idx] == OP_TRANSFER:
                sw = sws[idx]
                dw = dws[idx]
                if sw >= 0 and dw >= 0 and well_depth[sw] >= 0 and well_depth[dw] < 0:
                    well_depth[dw] = well_depth[sw] + 1
                    changed = True

    max_depth = max((d for d in well_depth if d >= 0), default=0)
    vols_ul = cp.volumes_ul
    roles = cp.transfer_roles
    is_stop = cp.is_stop_transfer
    cycs = cp.cycles_arr
    tm_vals = cp.times_val
    tm_units = cp.time_unit_codes
    temps = cp.temperatures_c

    for p_id in multi_p_ids:
        p_bit = 1 << p_id
        p_cyc = plate_cycles[p_id]
        reads = plate_reads[p_id]
        washes = sorted(
            plate_washes[p_id],
            key=lambda w_i: (cycs[w_i], -vols_ul[w_i], w_i),
        )
        incubates = sorted(
            plate_incubates[p_id],
            key=lambda i_i: (
                -(tm_vals[i_i] * 60.0 if tm_units[i_i] == TUNIT_MIN else tm_vals[i_i]),
                -temps[i_i],
                i_i,
            ),
        )
        num_cycles = max(len(reads), len(washes), len(incubates))

        for c_idx, step_idx in enumerate(reads):
            offset = num_cycles - len(reads) if len(reads) < num_cycles else 0
            p_cyc[step_idx] = min(num_cycles - 1, offset + c_idx)
        for c_idx, step_idx in enumerate(washes):
            p_cyc[step_idx] = min(num_cycles - 1, c_idx)
        for c_idx, step_idx in enumerate(incubates):
            inc_offset = (
                num_cycles - len(incubates)
                if (len(incubates) < num_cycles and len(reads) >= 2 and len(washes) > 0)
                else 0
            )
            p_cyc[step_idx] = min(num_cycles - 1, inc_offset + c_idx)

        incoming_by_well: dict[int, list[int]] = {}
        outgoing_only: list[int] = []
        mixes_by_well: dict[int, list[int]] = {}
        for idx in range(n):
            op = ops[idx]
            if op == OP_INVALID or not (pmasks[idx] & p_bit):
                continue
            if op == OP_TRANSFER:
                if dws[idx] >= 0 and dps[idx] == p_id:
                    incoming_by_well.setdefault(dws[idx], []).append(idx)
                elif sws[idx] >= 0 and sps[idx] == p_id:
                    outgoing_only.append(idx)
            elif op == OP_MIX and sws[idx] >= 0:
                mixes_by_well.setdefault(sws[idx], []).append(idx)

        well_max_cycle: dict[int, int] = {}
        well_cyc_counts: dict[tuple[int, int], int] = {}
        for w_id, idxs in incoming_by_well.items():
            if len(incubates) >= 1:
                stop_idxs = [i for i in idxs if is_stop[i]]
                pre_idxs = [i for i in idxs if not is_stop[i]]
            else:
                stop_idxs = []
                pre_idxs = list(idxs)

            if len(pre_idxs) == 1:
                s_idx = pre_idxs[0]
                if max_depth >= 1 and sws[s_idx] >= 0:
                    wd = well_depth[sws[s_idx]]
                    d_val = (wd if wd >= 0 else 0) + 1
                else:
                    d_val = 0
                cyc_val = min(num_cycles - 1, d_val)
                p_cyc[s_idx] = cyc_val
                well_cyc_counts[(w_id, cyc_val)] = well_cyc_counts.get((w_id, cyc_val), 0) + 1
                well_max_cycle[w_id] = max(well_max_cycle.get(w_id, 0), cyc_val)
            elif len(pre_idxs) >= 2:
                ordered_idxs = sorted(
                    pre_idxs,
                    key=lambda s_i: (roles[s_i], -vols_ul[s_i], s_i),
                )
                n_ord = len(ordered_idxs)
                for pos, step_idx in enumerate(ordered_idxs):
                    cyc_val = min(num_cycles - 1, (pos * num_cycles) // n_ord)
                    p_cyc[step_idx] = cyc_val
                    well_cyc_counts[(w_id, cyc_val)] = (
                        well_cyc_counts.get((w_id, cyc_val), 0) + 1
                    )
                    well_max_cycle[w_id] = max(well_max_cycle.get(w_id, 0), cyc_val)

            for st_idx in stop_idxs:
                p_cyc[st_idx] = num_cycles - 1
                well_max_cycle[w_id] = max(well_max_cycle.get(w_id, 0), num_cycles - 1)

        for step_idx in outgoing_only:
            sw = sws[step_idx]
            if sw in well_max_cycle:
                p_cyc[step_idx] = well_max_cycle[sw]
            else:
                wd = well_depth[sw]
                p_cyc[step_idx] = min(num_cycles - 1, (wd if wd >= 0 else 0) + 1)

        for w_id, idxs in mixes_by_well.items():
            if (
                max_depth >= 1
                and len(idxs) == 1
                and well_depth[w_id] >= 0
                and len(incoming_by_well.get(w_id, ())) <= 1
            ):
                p_cyc[idxs[0]] = min(num_cycles - 1, well_depth[w_id])
            elif len(idxs) == 1:
                multi_fill_cycs = [
                    c for c in range(num_cycles) if well_cyc_counts.get((w_id, c), 0) >= 2
                ]
                active_cycs = [
                    c for c in range(num_cycles) if well_cyc_counts.get((w_id, c), 0) >= 1
                ]
                if len(multi_fill_cycs) == 1:
                    p_cyc[idxs[0]] = multi_fill_cycs[0]
                elif not washes and len(active_cycs) >= 2:
                    p_cyc[idxs[0]] = max(active_cycs)
                elif active_cycs:
                    p_cyc[idxs[0]] = active_cycs[0]
                else:
                    p_cyc[idxs[0]] = 0
            else:
                ordered_mixes = sorted(
                    idxs,
                    key=lambda m_i: (vols_ul[m_i], cycs[m_i], m_i),
                )
                n_m = len(ordered_mixes)
                for pos, step_idx in enumerate(ordered_mixes):
                    p_cyc[step_idx] = min(num_cycles - 1, (pos * num_cycles) // n_m)

    return plate_cycles, all_p_mask


def verify_compiled_order(cp: CompiledProtocol) -> list[int]:
    """Bitmask-accelerated topological order reconstruction with 100.0% baseline parity."""
    n = cp.num_steps
    if n <= 1:
        return list(range(n))

    ops = cp.op_codes
    sws = cp.src_well_ids
    dws = cp.dst_well_ids
    sps = cp.src_plate_ids
    dps = cp.dst_plate_ids
    pmasks = cp.plate_masks
    is_stop = cp.is_stop_transfer
    vols_ul = cp.volumes_ul
    cycs = cp.cycles_arr
    roles = cp.transfer_roles

    plate_cycles, all_p_mask = _assign_compiled_plate_cycles(cp)
    num_p = len(plate_cycles)
    active_plate_names = (
        list(cp.plate_names)
        if cp.plate_names
        else ([canonical_plate(cp.default_plate)] if num_p == 1 else [])
    )
    sorted_p_ids = sorted(range(num_p), key=lambda pid: active_plate_names[pid])
    p_order_rank = [0] * num_p
    for rk, pid in enumerate(sorted_p_ids):
        p_order_rank[pid] = rk

    multi_p_mask = 0
    multi_p_sorted: list[int] = []
    for pid in sorted_p_ids:
        if any(c > 0 for c in plate_cycles[pid]):
            multi_p_mask |= 1 << pid
            multi_p_sorted.append(pid)

    plate_has_incubate = [False] * num_p
    for inc_i in cp.incubate_indices:
        sp = sps[inc_i]
        if sp >= 0:
            plate_has_incubate[sp] = True
        else:
            for pid in range(num_p):
                plate_has_incubate[pid] = True

    incoming_non_stop_ext = 0
    incoming_from_well = 0
    incoming_stop = 0
    external_filled_mask = 0
    for idx in range(n):
        if ops[idx] == OP_TRANSFER and dws[idx] >= 0:
            w_bit = 1 << dws[idx]
            if sws[idx] >= 0:
                incoming_from_well |= w_bit
            else:
                external_filled_mask |= w_bit
                if is_stop[idx]:
                    incoming_stop |= w_bit
                else:
                    incoming_non_stop_ext |= w_bit
    quench_wells_mask = (incoming_from_well & incoming_stop) & (~incoming_non_stop_ext)

    eff_pmasks = [0] * n
    is_stop_or_quench = [False] * n
    barrier_or_quench_j_mask = 0
    consumers_by_well = [0] * len(cp.well_names)

    for idx in range(n):
        op = ops[idx]
        if op == OP_INVALID:
            continue
        if op == OP_INCUBATE and sps[idx] < 0:
            eff_pmasks[idx] = all_p_mask
        else:
            eff_pmasks[idx] = pmasks[idx]

        sq = False
        if op == OP_TRANSFER:
            if is_stop[idx] or (dws[idx] >= 0 and bool(quench_wells_mask & (1 << dws[idx]))):
                sq = True
            if sws[idx] >= 0:
                consumers_by_well[sws[idx]] |= 1 << idx
        elif op == OP_MIX and sws[idx] >= 0:
            consumers_by_well[sws[idx]] |= 1 << idx
            if quench_wells_mask & (1 << sws[idx]):
                sq = True
        is_stop_or_quench[idx] = sq
        if sq or op in (OP_INCUBATE, OP_WASH, OP_READ):
            barrier_or_quench_j_mask |= 1 << idx

    max_cyc_on_plate = [0] * num_p
    max_read_cyc_on_plate = [-1] * num_p
    for pid in multi_p_sorted:
        p_bit = 1 << pid
        p_cyc = plate_cycles[pid]
        mc = 0
        mrc = -1
        for k in range(n):
            if ops[k] != OP_INVALID and (eff_pmasks[k] & p_bit):
                if p_cyc[k] > mc:
                    mc = p_cyc[k]
                if ops[k] == OP_READ and sps[k] == pid and p_cyc[k] > mrc:
                    mrc = p_cyc[k]
        max_cyc_on_plate[pid] = mc
        max_read_cyc_on_plate[pid] = mrc

    adj_mask = [0] * n
    reach_mask = [0] * n
    anc_mask = [1 << i for i in range(n)]
    indegree = [0] * n

    def add_edge(u: int, v: int) -> None:
        v_bit = 1 << v
        if u == v or (adj_mask[u] & v_bit) or (reach_mask[v] & (1 << u)):
            return
        adj_mask[u] |= v_bit
        indegree[v] += 1
        if not (reach_mask[u] & v_bit):
            new_desc = reach_mask[v] | v_bit
            am = anc_mask[u]
            tmp = am
            while tmp:
                lsb = tmp & -tmp
                reach_mask[lsb.bit_length() - 1] |= new_desc
                tmp ^= lsb
            tmp = new_desc
            while tmp:
                lsb = tmp & -tmp
                anc_mask[lsb.bit_length() - 1] |= am
                tmp ^= lsb

    # 1. Inter-cycle ordering edges on shared multi-cycle plates.
    for pid in multi_p_sorted:
        p_bit = 1 << pid
        p_cyc = plate_cycles[pid]
        touching = [idx for idx in range(n) if eff_pmasks[idx] & p_bit]
        for i in touching:
            ci = p_cyc[i]
            for j in touching:
                if i != j and ci < p_cyc[j]:
                    add_edge(i, j)

    # 1b. Multi-mix sub-stages within the same (well, cycle).
    well_cycle_transfers: dict[tuple[int, int], list[int]] = {}
    well_cycle_mixes: dict[tuple[int, int], list[int]] = {}
    for idx in range(n):
        op = ops[idx]
        if op == OP_TRANSFER and dws[idx] >= 0:
            w = dws[idx]
            pw = dps[idx]
            c = plate_cycles[pw][idx] if 0 <= pw < num_p else 0
            well_cycle_transfers.setdefault((w, c), []).append(idx)
        elif op == OP_MIX and sws[idx] >= 0:
            w = sws[idx]
            pw = sps[idx]
            c = plate_cycles[pw][idx] if 0 <= pw < num_p else 0
            well_cycle_mixes.setdefault((w, c), []).append(idx)

    multi_mix_keys: set[tuple[int, int]] = set()
    for wc_key, mix_idxs in well_cycle_mixes.items():
        if len(mix_idxs) < 2:
            continue
        multi_mix_keys.add(wc_key)
        sorted_mixes = sorted(mix_idxs, key=lambda m_i: (vols_ul[m_i], cycs[m_i], m_i))
        for m_pos in range(len(sorted_mixes) - 1):
            add_edge(sorted_mixes[m_pos], sorted_mixes[m_pos + 1])

        t_idxs = well_cycle_transfers.get(wc_key)
        if t_idxs:
            sorted_transfers = sorted(t_idxs, key=lambda t_i: (roles[t_i], -vols_ul[t_i], t_i))
            num_m = len(sorted_mixes)
            n_tr = len(sorted_transfers)
            for t_pos, t_idx in enumerate(sorted_transfers):
                stage = min(num_m - 1, max(0, num_m - (n_tr - t_pos)))
                add_edge(t_idx, sorted_mixes[stage])
                if stage > 0:
                    add_edge(sorted_mixes[stage - 1], t_idx)

    # 2. Well liquid flow and intra-cycle causal barriers in exact (group(i), i, j) order.
    group0_i: list[int] = []
    group1_i: list[int] = []
    for i in range(n):
        if ops[i] == OP_TRANSFER and sws[i] >= 0 and (external_filled_mask & (1 << sws[i])):
            group0_i.append(i)
        else:
            group1_i.append(i)

    for i in (*group0_i, *group1_i):
        op_i = ops[i]
        if op_i == OP_INVALID:
            continue
        eff_i = eff_pmasks[i]
        cand_j = barrier_or_quench_j_mask if eff_i != 0 else 0
        if op_i == OP_TRANSFER and dws[i] >= 0:
            cand_j |= consumers_by_well[dws[i]]
        elif op_i == OP_MIX and sws[i] >= 0:
            cand_j |= consumers_by_well[sws[i]]
        cand_j &= ~(1 << i)

        while cand_j:
            lsb = cand_j & -cand_j
            j = lsb.bit_length() - 1
            cand_j ^= lsb
            op_j = ops[j]
            if op_j == OP_INVALID:
                continue

            if op_i == OP_TRANSFER and op_j == OP_MIX and dws[i] >= 0 and dws[i] == sws[j]:
                w = dws[i]
                pw = dps[i]
                ca = plate_cycles[pw][i] if 0 <= pw < num_p else 0
                cb = plate_cycles[pw][j] if 0 <= pw < num_p else 0
                if ca == cb and (w, ca) not in multi_mix_keys:
                    if (
                        not (is_stop[i] and 0 <= pw < num_p and plate_has_incubate[pw])
                        or bool(quench_wells_mask & (1 << w))
                    ):
                        add_edge(i, j)
            elif op_i == OP_TRANSFER and op_j == OP_TRANSFER and dws[i] >= 0 and dws[i] == sws[j]:
                pw = dps[i]
                ca = plate_cycles[pw][i] if 0 <= pw < num_p else 0
                cb = plate_cycles[pw][j] if 0 <= pw < num_p else 0
                if ca == cb:
                    add_edge(i, j)
            elif op_i == OP_MIX and op_j == OP_TRANSFER and sws[i] >= 0 and sws[i] == sws[j]:
                pw = sps[i]
                ca = plate_cycles[pw][i] if 0 <= pw < num_p else 0
                cb = plate_cycles[pw][j] if 0 <= pw < num_p else 0
                if ca == cb:
                    add_edge(i, j)

            shared = eff_i & eff_pmasks[j]
            if not shared:
                continue

            # Iterate shared plates in lexicographical plate-name order
            if shared & (shared - 1):
                shared_list: list[int] = []
                tmp_s = shared
                while tmp_s:
                    b_s = tmp_s & -tmp_s
                    shared_list.append(b_s.bit_length() - 1)
                    tmp_s ^= b_s
                shared_list.sort(key=lambda pid: p_order_rank[pid])
            else:
                shared_list = [shared.bit_length() - 1]

            for pid in shared_list:
                p_cyc = plate_cycles[pid]
                ci = p_cyc[i]
                if ci != p_cyc[j]:
                    continue
                p_is_multi = bool(multi_p_mask & (1 << pid))
                has_later_cycle = p_is_multi and (max_cyc_on_plate[pid] > ci)
                has_later_read_on_p = p_is_multi and (max_read_cyc_on_plate[pid] > ci)

                if op_i == OP_INCUBATE and is_stop_or_quench[j] and not has_later_cycle:
                    add_edge(i, j)
                    continue
                if is_stop_or_quench[i] and op_j == OP_INCUBATE and not has_later_cycle:
                    continue

                if (
                    p_is_multi
                    and op_i == OP_READ
                    and op_j == OP_WASH
                    and sws[j] < 0
                    and has_later_read_on_p
                ):
                    add_edge(i, j)
                elif op_i in (OP_TRANSFER, OP_MIX) and op_j == OP_INCUBATE:
                    add_edge(i, j)
                elif op_i in (OP_TRANSFER, OP_MIX, OP_INCUBATE) and op_j == OP_WASH:
                    add_edge(i, j)
                elif op_i != OP_READ and op_j == OP_READ:
                    if p_is_multi and op_i == OP_WASH and sws[i] < 0 and has_later_read_on_p:
                        continue
                    add_edge(i, j)

    heap: list[int] = [idx for idx in range(n) if indegree[idx] == 0]
    heapq.heapify(heap)

    order: list[int] = []
    visited = [False] * n
    while heap:
        u = heapq.heappop(heap)
        if visited[u]:
            continue
        visited[u] = True
        order.append(u)
        neighbors = adj_mask[u]
        while neighbors:
            lsb = neighbors & -neighbors
            v = lsb.bit_length() - 1
            neighbors ^= lsb
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(heap, v)

    if len(order) < n:
        remaining = [i for i in range(n) if not visited[i]]
        remaining.sort(key=lambda idx: (indegree[idx], idx))
        order.extend(remaining)
    return order


def compile_protocol_batch(
    protocols_steps: Sequence[Sequence[Step | dict[str, Any]]],
    *,
    stop_on_first_schema_error: bool = True,
) -> CompiledProtocolBatch:
    """Compile a batch of candidate protocols into contiguous integer slot IDs & columnar arrays."""
    compiled = [
        compile_protocol(steps, stop_on_first_schema_error=stop_on_first_schema_error)
        for steps in protocols_steps
    ]
    reagent_vocab: dict[str, int] = {}
    well_vocab: dict[str, int] = {}
    plate_vocab: dict[str, int] = {}

    max_s = max((cp.num_steps for cp in compiled), default=1)
    max_s = max(max_s, 1)
    total_cells = len(compiled) * max_s

    op_buf = array("i", [-1]) * total_cells
    rvol_buf = array("d", [0.0]) * total_cells
    vul_buf = array("d", [0.0]) * total_cells
    uc_buf = array("i", [0]) * total_cells
    tw_buf = array("i", [0]) * total_cells
    temp_buf = array("d", [0.0]) * total_cells
    tm_buf = array("d", [0.0]) * total_cells
    tuc_buf = array("i", [0]) * total_cells
    wl_buf = array("i", [-1]) * total_cells
    stg_buf = array("i", [0]) * total_cells

    for b_idx, cp in enumerate(compiled):
        for r_name in cp.reagent_names:
            if r_name not in reagent_vocab:
                reagent_vocab[r_name] = len(reagent_vocab)
        for w_name in cp.well_names:
            if w_name not in well_vocab:
                well_vocab[w_name] = len(well_vocab)
        for p_name in cp.plate_names:
            if p_name not in plate_vocab:
                plate_vocab[p_name] = len(plate_vocab)

        # A schema error can stop compilation early, leaving the per-step columns
        # shorter than ``num_steps``; only pack the columns that were compiled so
        # the slice assignments below never resize the fixed-size buffers.
        n = len(cp.op_codes)
        if n == 0:
            continue
        base = b_idx * max_s
        op_buf[base : base + n] = array("i", cp.op_codes)
        rvol_buf[base : base + n] = array("d", cp.raw_volumes)
        vul_buf[base : base + n] = array("d", cp.volumes_ul)
        uc_buf[base : base + n] = array("i", cp.unit_codes)
        tw_buf[base : base + n] = array("i", (1 if t else 0 for t in cp.touches_well))
        temp_buf[base : base + n] = array("d", cp.temperatures_c)
        tm_buf[base : base + n] = array("d", cp.times_val)
        tuc_buf[base : base + n] = array("i", cp.time_unit_codes)
        wl_buf[base : base + n] = array("i", (min(wl, _INT32_MAX) for wl in cp.wavelengths))
        stg_buf[base : base + n] = array("i", cp.stage_ids)

    return CompiledProtocolBatch(
        protocols=tuple(compiled),
        reagent_vocab=reagent_vocab,
        well_vocab=well_vocab,
        plate_vocab=plate_vocab,
        max_steps=max_s,
        op_codes_buf=op_buf,
        raw_volumes_buf=rvol_buf,
        volumes_ul_buf=vul_buf,
        unit_codes_buf=uc_buf,
        touches_well_buf=tw_buf,
        temperatures_buf=temp_buf,
        times_buf=tm_buf,
        time_units_buf=tuc_buf,
        wavelengths_buf=wl_buf,
        stage_ids_buf=stg_buf,
    )


def _vectorized_torch_bounds(
    batch: CompiledProtocolBatch,
    max_incubate_min: float,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Evaluate physical bounds across ``(B, S_max)`` protocols simultaneously via PyTorch SIMD."""
    assert torch is not None
    bsz = len(batch.protocols)
    s_max = batch.max_steps
    if bsz == 0:
        return [], []

    op = torch.frombuffer(memoryview(batch.op_codes_buf), dtype=torch.int32).view(bsz, s_max)
    rvol = torch.frombuffer(memoryview(batch.raw_volumes_buf), dtype=torch.float64).view(bsz, s_max)
    vul = torch.frombuffer(memoryview(batch.volumes_ul_buf), dtype=torch.float64).view(bsz, s_max)
    uc = torch.frombuffer(memoryview(batch.unit_codes_buf), dtype=torch.int32).view(bsz, s_max)
    tw = (
        torch.frombuffer(memoryview(batch.touches_well_buf), dtype=torch.int32).view(bsz, s_max)
        > 0
    )
    temp = torch.frombuffer(memoryview(batch.temperatures_buf), dtype=torch.float64).view(
        bsz, s_max
    )
    tm = torch.frombuffer(memoryview(batch.times_buf), dtype=torch.float64).view(bsz, s_max)
    tuc = torch.frombuffer(memoryview(batch.time_units_buf), dtype=torch.int32).view(bsz, s_max)
    wl = torch.frombuffer(memoryview(batch.wavelengths_buf), dtype=torch.int32).view(bsz, s_max)

    is_xm = (op == OP_TRANSFER) | (op == OP_MIX)
    is_xf = op == OP_TRANSFER
    is_wa = op == OP_WASH
    is_in = op == OP_INCUBATE
    is_rd = op == OP_READ

    xm_unit_bad = is_xm & (
        ((uc == UNIT_ML) & ((tw & (vul > 300.0)) | (rvol >= 5.0)))
        | (is_xf & (~tw) & (uc == UNIT_UL) & (rvol <= 10.0))
    )
    xm_vol_bad = (
        is_xm
        & (~xm_unit_bad)
        & (
            (tw & ((vul < 1.0) | (vul > 300.0)))
            | ((~tw) & ((vul < 1.0) | (vul > 50000.0)))
        )
    )
    wa_unit_bad = is_wa & (
        ((uc == UNIT_ML) & (vul > 2000.0)) | ((uc == UNIT_UL) & (rvol <= 5.0))
    )
    wa_vol_bad = is_wa & (~wa_unit_bad) & ((vul < 50.0) | (vul > 2000.0))

    vol_code = torch.zeros((bsz, s_max), dtype=torch.int32)
    vol_code = torch.where(
        xm_vol_bad | wa_vol_bad, LABEL_TO_CODE["wrong_volume"], vol_code
    )
    vol_code = torch.where(
        xm_unit_bad | wa_unit_bad, LABEL_TO_CODE["wrong_unit"], vol_code
    )

    temp_bad = is_in & ((temp < 4.0) | (temp > 95.0))
    time_bad = (
        is_in
        & (~temp_bad)
        & (
            ((tuc == TUNIT_SEC) & ((tm < 5.0) | (tm > 600.0)))
            | ((tuc == TUNIT_MIN) & ((tm < 1.0) | (tm > max_incubate_min)))
        )
    )
    wl_bad = is_rd & (wl >= 0) & ((wl < _MIN_WAVELENGTH_NM) | (wl > _MAX_WAVELENGTH_NM))

    ir_code = torch.zeros((bsz, s_max), dtype=torch.int32)
    ir_code = torch.where(wl_bad, LABEL_TO_CODE["wrong_wavelength"], ir_code)
    ir_code = torch.where(time_bad, LABEL_TO_CODE["wrong_time"], ir_code)
    ir_code = torch.where(temp_bad, LABEL_TO_CODE["wrong_temperature"], ir_code)

    vol_any = vol_code != 0
    vol_has = vol_any.any(dim=1).tolist()
    vol_first = vol_any.int().argmax(dim=1).tolist()
    vol_first_codes = vol_code[torch.arange(bsz), vol_any.int().argmax(dim=1)].tolist()

    ir_any = ir_code != 0
    ir_has = ir_any.any(dim=1).tolist()
    ir_first = ir_any.int().argmax(dim=1).tolist()
    ir_first_codes = ir_code[torch.arange(bsz), ir_any.int().argmax(dim=1)].tolist()

    v_out = [
        (int(idx), int(cd)) if has else (-1, 0)
        for has, idx, cd in zip(vol_has, vol_first, vol_first_codes)
    ]
    ir_out = [
        (int(idx), int(cd)) if has else (-1, 0)
        for has, idx, cd in zip(ir_has, ir_first, ir_first_codes)
    ]
    return v_out, ir_out


class FastProtocolTwinVerifier:
    """Pre-compiled integer-indexed symbolic twin verifier with batched & vectorized fastpaths."""

    def __init__(
        self,
        *,
        max_incubate_min: float = DEFAULT_MAX_INCUBATE_MIN,
        use_vectorized_tensor_bounds: bool = False,
    ) -> None:
        self.max_incubate_min = max_incubate_min
        self.use_vectorized_tensor_bounds = use_vectorized_tensor_bounds

    def compile_protocol(
        self,
        raw_steps: Sequence[Step | dict[str, Any]],
        *,
        stop_on_first_schema_error: bool = True,
    ) -> CompiledProtocol:
        """Compile one candidate protocol into contiguous integer slot IDs."""
        return compile_protocol(raw_steps, stop_on_first_schema_error=stop_on_first_schema_error)

    def compile_batch(
        self,
        protocols_steps: Sequence[Sequence[Step | dict[str, Any]]],
    ) -> CompiledProtocolBatch:
        """Compile a batch of candidate protocols into a columnar ``CompiledProtocolBatch``."""
        return compile_protocol_batch(protocols_steps, stop_on_first_schema_error=True)

    def verify_protocol(
        self,
        raw_steps: Sequence[Step | dict[str, Any]],
        *,
        max_incubate_min: float | None = None,
    ) -> dict[str, Any]:
        """Verify a single candidate step sequence (100% parity with ``baseline.predict_error``)."""
        inc_max = self.max_incubate_min if max_incubate_min is None else max_incubate_min
        cp = compile_protocol(raw_steps, stop_on_first_schema_error=True, lightweight=True)
        return verify_compiled_protocol(cp, max_incubate_min=inc_max)

    def verify_multi_errors(
        self,
        raw_steps: Sequence[Step | dict[str, Any]],
        *,
        max_incubate_min: float | None = None,
    ) -> dict[str, Any]:
        """Verify compound multi-fault sequences (100% parity with ``predict_multi_errors``)."""
        inc_max = self.max_incubate_min if max_incubate_min is None else max_incubate_min
        return verify_multi_errors_fast(raw_steps, max_incubate_min=inc_max)

    def verify_order(self, raw_steps: Sequence[Step | dict[str, Any]]) -> list[int]:
        """Reconstruct topological step order (100% parity with ``baseline.predict_order``)."""
        cp = compile_protocol(raw_steps, stop_on_first_schema_error=False)
        return verify_compiled_order(cp)

    def verify_compiled_batch(
        self,
        batch: CompiledProtocolBatch,
        *,
        max_incubate_min: float | None = None,
        vectorized_bounds: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Verify a pre-compiled ``CompiledProtocolBatch`` across all protocols."""
        inc_max = self.max_incubate_min if max_incubate_min is None else max_incubate_min
        use_vec = (
            self.use_vectorized_tensor_bounds
            if vectorized_bounds is None
            else vectorized_bounds
        )
        if use_vec and torch is not None and len(batch.protocols) > 0:
            v_bounds, ir_bounds = _vectorized_torch_bounds(batch, inc_max)
            return [
                verify_compiled_protocol(
                    cp,
                    max_incubate_min=inc_max,
                    override_vol_bound=vb,
                    override_inc_read_bound=ib,
                )
                for cp, vb, ib in zip(batch.protocols, v_bounds, ir_bounds)
            ]
        return [verify_compiled_protocol(cp, max_incubate_min=inc_max) for cp in batch.protocols]

    def verify_protocols_batch(
        self,
        protocols_steps: Sequence[Sequence[Step | dict[str, Any]]],
        *,
        max_incubate_min: float | None = None,
    ) -> list[dict[str, Any]]:
        """Compile and verify a batch of raw candidate step sequences."""
        inc_max = self.max_incubate_min if max_incubate_min is None else max_incubate_min
        if self.use_vectorized_tensor_bounds and torch is not None:
            cbatch = compile_protocol_batch(protocols_steps, stop_on_first_schema_error=True)
            return self.verify_compiled_batch(
                cbatch, max_incubate_min=inc_max, vectorized_bounds=True
            )
        return [
            verify_compiled_protocol(
                compile_protocol(steps, stop_on_first_schema_error=True, lightweight=True),
                max_incubate_min=inc_max,
            )
            for steps in protocols_steps
        ]

    def verify_record(
        self,
        record: dict[str, Any],
        *,
        max_incubate_min: float | None = None,
    ) -> dict[str, Any]:
        """Verify one ``error_detection``, ``multi_error_detection``, or ``ordering`` record."""
        inc_max = self.max_incubate_min if max_incubate_min is None else max_incubate_min
        if "ground_truth" in record and isinstance(record["ground_truth"], dict):
            gt = record["ground_truth"]
            task = str(record.get("task") or gt.get("task") or "error_detection")
        else:
            task = str(record.get("task", "error_detection"))

        if task == "error_detection":
            pred = self.verify_protocol(record["corrupted_steps"], max_incubate_min=inc_max)
            return {
                "id": record.get("id"),
                "task": "error_detection",
                "protocol_id": record.get("protocol_id"),
                "label": pred["label"],
                "step_index": pred["step_index"],
                "reason": pred["reason"],
            }
        if task == "multi_error_detection":
            mpred = self.verify_multi_errors(record["corrupted_steps"], max_incubate_min=inc_max)
            return {
                "id": record.get("id"),
                "task": "multi_error_detection",
                "protocol_id": record.get("protocol_id"),
                "labels": mpred["labels"],
                "step_indices": mpred["step_indices"],
                "reasons": mpred["reasons"],
            }
        if task == "ordering":
            return {
                "id": record.get("id"),
                "task": "ordering",
                "protocol_id": record.get("protocol_id"),
                "pred_order": self.verify_order(record["shuffled_steps"]),
            }
        raise ValueError(f"unknown record task: {task!r}")

    def verify_batch(
        self,
        records: Sequence[dict[str, Any]],
        *,
        max_incubate_min: float | None = None,
    ) -> list[dict[str, Any]]:
        """Verify a batch of candidate records with task-grouped fastpaths."""
        inc_max = self.max_incubate_min if max_incubate_min is None else max_incubate_min
        if not records:
            return []

        ed_indices: list[int] = []
        ed_steps: list[Sequence[Step | dict[str, Any]]] = []
        out: list[dict[str, Any]] = [{}] * len(records)

        for idx, rec in enumerate(records):
            if "ground_truth" in rec and isinstance(rec["ground_truth"], dict):
                gt = rec["ground_truth"]
                task = str(rec.get("task") or gt.get("task") or "error_detection")
            else:
                task = str(rec.get("task", "error_detection"))

            if task == "error_detection":
                ed_indices.append(idx)
                ed_steps.append(rec["corrupted_steps"])
            elif task == "multi_error_detection":
                mpred = verify_multi_errors_fast(rec["corrupted_steps"], max_incubate_min=inc_max)
                out[idx] = {
                    "id": rec.get("id"),
                    "task": "multi_error_detection",
                    "protocol_id": rec.get("protocol_id"),
                    "labels": mpred["labels"],
                    "step_indices": mpred["step_indices"],
                    "reasons": mpred["reasons"],
                }
            elif task == "ordering":
                cp = compile_protocol(rec["shuffled_steps"], stop_on_first_schema_error=False)
                out[idx] = {
                    "id": rec.get("id"),
                    "task": "ordering",
                    "protocol_id": rec.get("protocol_id"),
                    "pred_order": verify_compiled_order(cp),
                }
            else:
                raise ValueError(f"unknown record task: {task!r}")

        if ed_indices:
            ed_verdicts = self.verify_protocols_batch(ed_steps, max_incubate_min=inc_max)
            for pos, verdict in zip(ed_indices, ed_verdicts):
                rec = records[pos]
                out[pos] = {
                    "id": rec.get("id"),
                    "task": "error_detection",
                    "protocol_id": rec.get("protocol_id"),
                    "label": verdict["label"],
                    "step_index": verdict["step_index"],
                    "reason": verdict["reason"],
                }
        return out


DEFAULT_FAST_VERIFIER = FastProtocolTwinVerifier()

__all__ = [
    "CODE_TO_LABEL",
    "CompiledProtocol",
    "CompiledProtocolBatch",
    "DEFAULT_FAST_VERIFIER",
    "FastProtocolTwinVerifier",
    "LABEL_TO_CODE",
    "OP_INCUBATE",
    "OP_INVALID",
    "OP_MIX",
    "OP_READ",
    "OP_TRANSFER",
    "OP_WASH",
    "classify_schema_error",
    "compile_protocol",
    "compile_protocol_batch",
    "find_compiled_order_violations",
    "verify_compiled_order",
    "verify_compiled_protocol",
    "verify_multi_errors_fast",
]
