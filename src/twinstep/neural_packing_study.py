"""Optional PyTorch GPU Protocol Sequence Transformer & Sequence-Packing vs Padding Study.

Implements step-boundary-preserving serialization (``[STEP_0] ... [STEP_k]``), Offline
Best-Fit Decreasing (OBFD) whole-protocol bin packing into ``pack_seq_len=1024`` with
per-protocol ``position_ids`` reset and strict 4D block-diagonal attention masks
(exact ``0.0`` cross-protocol attention and gradient leakage), and an identical-architecture
Sequence Transformer with dual verification heads (7-way protocol fault classifier +
step-pointer fault localization) plus a causal step-token language-modeling auxiliary head.

Core ``twinstep`` remains zero-dependency (``dependencies = []``); PyTorch is imported
lazily only when constructing or training neural models.
"""

from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any
import warnings

from twinstep.baseline import (
    _transfer_role_key,
    _volume_in_ul,
    predict_error,
    predict_order,
    predict_record,
)
from twinstep.dependencies import canonical_well, infer_default_plate, is_well_ref
from twinstep.evaluate import evaluate_records
from twinstep.fast_twin import (
    LOC_BARE_WELL,
    LOC_EXPLICIT_WELL,
    _LOC_CACHE,
    _intern_location,
    _intern_plate_str,
    _resolve_bare_well_canon,
    verify_multi_errors_fast,
)
from twinstep.injectors import (
    OrderingRecord,
    generate_dataset,
    make_ordering_record,
)
from twinstep.learned_verifier import ALL_VERIFIER_LABELS, train_learned_verifier
from twinstep.open_datasets import (
    OPEN_PROTOCOL_CATALOG,
    parse_bioprobench_err_records,
    parse_bioprot_json,
    parse_opentrons_json_protocol,
    parse_wlp_brat_protocol,
    verify_dataset_governance,
)
from twinstep.schema import (
    IncubateStep,
    MixStep,
    Protocol,
    ReadStep,
    Step,
    TransferStep,
    WashStep,
    load_protocol,
    step_from_dict,
)
from twinstep.splits import assign_protocol_split, detect_protocol_split_overlaps

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised in test-stdlib-only CI
    torch = None
    nn = None
    F = None

PACKING_ARMS: tuple[str, ...] = (
    "naive_global_pad",
    "naive_dynamic_pad",
    "length_bucketed_pad",
    "naive_concat_unmasked",
    "protocol_pack_tok_norm",
    "protocol_pack_protocol_norm",
)
_SINGLE_PROTO_ARMS: frozenset[str] = frozenset(
    {
        "naive_global_pad",
        "naive_dynamic_pad",
        "length_bucketed_pad",
        "dynamic_length_sorted",
    }
)

VERIFIER_LABELS: tuple[str, ...] = ALL_VERIFIER_LABELS
LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(VERIFIER_LABELS)}

TOKENS_PER_STEP = 7
STEP_SCALAR_DIM = 12
MAX_STEP_MARKERS = 200
NUM_WELL_SLOTS = 32
NUM_REAG_SLOTS = 24

_CANON_TEMPS: tuple[float, ...] = (4.0, 20.0, 25.0, 30.0, 37.0, 42.0, 50.0, 60.0, 72.0, 95.0)
_CANON_MIN_TIMES: frozenset[float] = frozenset(
    {
        1.0,
        2.0,
        3.0,
        5.0,
        6.0,
        10.0,
        15.0,
        16.0,
        20.0,
        30.0,
        45.0,
        60.0,
        90.0,
        120.0,
        720.0,
        960.0,
        1440.0,
    }
)
_CANON_VOLS: frozenset[float] = frozenset(
    {5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 120.0, 150.0, 200.0, 250.0, 300.0}
)


def _require_torch() -> Any:
    if torch is None or nn is None or F is None:
        raise ImportError(
            "twinstep.neural_packing_study requires PyTorch; install with 'pip install torch'"
        )
    return torch


# ---------------------------------------------------------------------------
# 1. Explicit [STEP_0] ... [STEP_k] Protocol Vocabulary & Serialization
# ---------------------------------------------------------------------------


class ProtocolVocab:
    """Deterministic closed vocabulary with explicit ``[STEP_0]..[STEP_k]`` step markers."""

    def __init__(self, max_steps: int = MAX_STEP_MARKERS) -> None:
        self.max_steps = max_steps
        tokens: list[str] = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "[TASK_ED]", "[TASK_ORD]"]
        for k in range(max_steps):
            tokens.append(f"[STEP_{k}]")
        for op in ("transfer", "mix", "incubate", "wash", "read", "invalid"):
            tokens.append(f"OP:{op}")
        for i in range(NUM_WELL_SLOTS):
            tokens.append(f"WELL:{i}")
        for i in range(NUM_REAG_SLOTS):
            tokens.append(f"REAG:{i}")
        tokens.extend(
            [
                "ARG_KIND:SRC_RES",
                "ARG_KIND:SRC_WELL",
                "ARG_KIND:DST_WELL",
                "ARG_KIND:DST_EXT",
                "ARG_KIND:MIX_WELL",
                "ARG_KIND:WASH_WELL",
                "ARG_KIND:WASH_PLATE",
            ]
        )
        for role in range(9):
            tokens.append(f"ROLE:{role}")
        for p_idx in range(8):
            tokens.append(f"PLATE:{p_idx}")
        tokens.append("PLATE:GLOBAL")
        for cyc in range(1, 13):
            tokens.append(f"CYC:{cyc}")
        tokens.append("CYC:HIGH")
        for u in ("uL", "mL", "other"):
            tokens.append(f"UNIT:{u}")
        for b in (
            "xfer_low",
            "xfer_ok",
            "xfer_high",
            "xfer_ml_bad",
            "bulk_low_ul",
            "bulk_ok",
            "wash_low_ul",
            "wash_low",
            "wash_ok",
            "wash_high",
            "wash_ml_bad",
        ):
            tokens.append(f"VBOUND:{b}")
        for vbin in range(-15, 56):
            tokens.append(f"VLOG:{vbin}")
        for vmant in ("canon_int", "other_int", "frac", "tiny_frac"):
            tokens.append(f"VMANT:{vmant}")
        for tbound in ("below_4", "ok_cool", "ok_std", "high_80_95", "above_95"):
            tokens.append(f"TBOUND:{tbound}")
        for tbin in range(-10, 35):
            tokens.append(f"TBIN:{tbin}")
        for tcanon in ("exact", "near", "far"):
            tokens.append(f"TCANON:{tcanon}")
        for tu in ("min", "s", "other"):
            tokens.append(f"TUNIT:{tu}")
        for tmbound in (
            "sec_low",
            "sec_short_canon",
            "sec_ok",
            "sec_high",
            "min_low",
            "min_ok",
            "min_high",
        ):
            tokens.append(f"TMBOUND:{tmbound}")
        for tmbin in range(-5, 45):
            tokens.append(f"TMBIN:{tmbin}")
        for tmcanon in ("canon_min", "frac_min", "scaled_min", "sec_flip", "sec_norm"):
            tokens.append(f"TMCANON:{tmcanon}")
        for mode in (
            "absorbance",
            "fluorescence",
            "luminescence",
            "imaging",
            "turbidity",
            "od600",
            "plate_reader",
            "other",
        ):
            tokens.append(f"MODE:{mode}")
        for wlbin in range(0, 26):
            tokens.append(f"WLBIN:{wlbin}")
        tokens.extend(["WL:NONE", "WL:OUT", "READ:BARRIER", "READ:FINAL", "PAD_ATTR:0"])

        self.itos: list[str] = tokens
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(tokens)}
        self.pad_id: int = self.stoi["[PAD]"]
        self.bos_id: int = self.stoi["[BOS]"]
        self.eos_id: int = self.stoi["[EOS]"]
        self.unk_id: int = self.stoi["[UNK]"]

    def __len__(self) -> int:
        return len(self.itos)

    def encode_token(self, tok: str) -> int:
        return self.stoi.get(tok, self.unk_id)


DEFAULT_VOCAB = ProtocolVocab()


@dataclass(frozen=True)
class SerializedProtocol:
    """Step-boundary-serialized protocol example ready for batching or OBFD bin packing."""

    record_id: str
    protocol_id: str
    split: str
    task: str
    input_ids: tuple[int, ...]
    tokens: tuple[str, ...]
    step_ids: tuple[int, ...]
    step_scalars: tuple[tuple[float, ...], ...]
    token_src_wells: tuple[int, ...]
    token_dst_wells: tuple[int, ...]
    token_reags: tuple[int, ...]
    step_start_positions: tuple[int, ...]
    step_anchor_positions: tuple[int, ...]
    num_steps: int
    label_idx: int
    step_target: int
    has_step_target: bool
    gold_order: tuple[int, ...]


def _vol_tokens(vol: float, unit: str, kind: str, touches_well: bool) -> tuple[str, str, str, str]:
    u_tok = f"UNIT:{unit if unit in ('uL', 'mL') else 'other'}"
    vul = _volume_in_ul(vol, unit)
    if kind in ("transfer", "mix"):
        if unit == "mL" and ((touches_well and vul > 300.0) or vol >= 5.0):
            vb = "VBOUND:xfer_ml_bad"
        elif kind == "transfer" and not touches_well and unit == "uL" and vol <= 10.0:
            vb = "VBOUND:bulk_low_ul"
        elif touches_well and vul < 1.0:
            vb = "VBOUND:xfer_low"
        elif touches_well and vul > 300.0:
            vb = "VBOUND:xfer_high"
        elif not touches_well and (vul < 1.0 or vul > 50000.0):
            vb = "VBOUND:xfer_high"
        else:
            vb = "VBOUND:xfer_ok" if touches_well else "VBOUND:bulk_ok"
    else:
        if unit == "mL" and vul > 2000.0:
            vb = "VBOUND:wash_ml_bad"
        elif unit == "uL" and vol <= 5.0:
            vb = "VBOUND:wash_low_ul"
        elif vul < 50.0:
            vb = "VBOUND:wash_low"
        elif vul > 2000.0:
            vb = "VBOUND:wash_high"
        else:
            vb = "VBOUND:wash_ok"

    vlog_bin = min(max(int(round(math.log10(max(vul, 1e-3)) * 10.0)), -15), 55)
    vlog_tok = f"VLOG:{vlog_bin}"

    if abs(vol - round(vol)) > 1e-4:
        vmant = "VMANT:tiny_frac" if vol < 5.0 else "VMANT:frac"
    elif round(vol) in _CANON_VOLS:
        vmant = "VMANT:canon_int"
    else:
        vmant = "VMANT:other_int"
    return u_tok, vb, vlog_tok, vmant


def serialize_protocol_steps(
    raw_steps: Sequence[Step | dict[str, Any]],
    *,
    vocab: ProtocolVocab = DEFAULT_VOCAB,
    max_seq_len: int = 1024,
    task: str = "error_detection",
) -> tuple[list[int], list[str], list[int], list[tuple[float, ...]], list[int], list[int], int]:
    """Serialize candidate steps into ``[BOS] [TASK] [STEP_0] ... [STEP_{S-1}] [EOS]``.

    Emits strictly single-step tokens and single-step physical scalars (zero cross-step
    precomputation). Cross-step causal, stoichiometry, and peer-volume comparisons occur
    exclusively inside ``ProtocolSequenceTransformer``'s masked attention layers.
    """
    ids, toks, s_ids, s_sc, _, _, _, s_starts, s_anchors, n_steps = _serialize_steps_full(
        raw_steps, vocab=vocab, max_seq_len=max_seq_len, task=task
    )
    return ids, toks, s_ids, s_sc, s_starts, s_anchors, n_steps


def _serialize_steps_full(
    raw_steps: Sequence[Step | dict[str, Any]],
    *,
    vocab: ProtocolVocab = DEFAULT_VOCAB,
    max_seq_len: int = 1024,
    task: str = "error_detection",
) -> tuple[
    list[int],
    list[str],
    list[int],
    list[tuple[float, ...]],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    int,
]:
    max_whole_steps = min((max_seq_len - 3) // TOKENS_PER_STEP, vocab.max_steps)
    if max_whole_steps < 1:
        raise ValueError(f"max_seq_len={max_seq_len} too small for at least 1 protocol step")

    capped_raw = list(raw_steps)[:max_whole_steps]
    parsed_list: list[Step | None] = []
    for item in capped_raw:
        if isinstance(item, dict):
            try:
                parsed_list.append(step_from_dict(item))
            except ValueError:
                parsed_list.append(None)
        else:
            parsed_list.append(item)

    valid_only = [s for s in parsed_list if s is not None]
    default_plate = infer_default_plate(valid_only) if valid_only else "plate1"

    well_map: dict[str, int] = {}
    reag_map: dict[str, int] = {}
    plate_map: dict[str, int] = {}

    def _well_id(loc: str) -> int:
        le = _LOC_CACHE.get(loc) or _intern_location(loc)
        if le.kind == LOC_EXPLICIT_WELL:
            cw = le.canon_loc_p1
        elif le.kind == LOC_BARE_WELL:
            cw = (
                le.canon_loc_p1
                if default_plate == "plate1"
                else _resolve_bare_well_canon(default_plate, le.norm_coord)
            )
        else:
            cw = canonical_well(loc, default_plate)
        wid = well_map.get(cw)
        if wid is None:
            wid = len(well_map)
            well_map[cw] = wid
        return wid

    def _reag_id(loc: str) -> int:
        le = _LOC_CACHE.get(loc) or _intern_location(loc)
        key = le.lower
        rid = reag_map.get(key)
        if rid is None:
            rid = len(reag_map)
            reag_map[key] = rid
        return rid

    def _pent(pl: str | None) -> str:
        if pl is None:
            return "PLATE:GLOBAL"
        cp = _intern_plate_str(pl)
        if cp not in plate_map:
            plate_map[cp] = min(len(plate_map), 7)
        return f"PLATE:{plate_map[cp]}"

    z_scalar = (0.0,) * STEP_SCALAR_DIM
    task_tok = "[TASK_ORD]" if task == "ordering" else "[TASK_ED]"
    tokens: list[str] = ["[BOS]", task_tok]
    step_ids: list[int] = [0, 0]
    scalars: list[tuple[float, ...]] = [z_scalar, z_scalar]
    src_wells: list[int] = [-1, -1]
    dst_wells: list[int] = [-1, -1]
    reags: list[int] = [-1, -1]
    step_starts: list[int] = []
    step_anchors: list[int] = []

    # 12 strictly single-step scalar channels placed at step anchor:
    # [0: is_xfer, 1: is_mix, 2: is_inc, 3: is_wash, 4: is_read,
    #  5: log10_vol_ul, 6: unit_bad_flag, 7: vol_bound_bad_flag,
    #  8: temp_bad_or_dist, 9: time_bad_or_flip, 10: is_frac_val, 11: role_norm]
    for k, st in enumerate(parsed_list):
        step_starts.append(len(tokens))
        marker = f"[STEP_{k}]"
        sw_id = -1
        dw_id = -1
        rg_id = -1

        if st is None:
            step_toks = [
                marker,
                "OP:invalid",
                "ARG_KIND:SRC_RES",
                "ARG_KIND:DST_EXT",
                "UNIT:other",
                "VBOUND:xfer_ml_bad",
                "VMANT:other_int",
            ]
            sc = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        elif isinstance(st, TransferStep):
            src_is_w = is_well_ref(st.source)
            dst_is_w = is_well_ref(st.dest)
            if src_is_w:
                sw_id = _well_id(st.source)
                src_tok = f"WELL:{sw_id % NUM_WELL_SLOTS}"
            else:
                rg_id = _reag_id(st.source)
                src_tok = f"REAG:{rg_id % NUM_REAG_SLOTS}"
            if dst_is_w:
                dw_id = _well_id(st.dest)
                dst_tok = f"WELL:{dw_id % NUM_WELL_SLOTS}"
            else:
                dst_tok = "ARG_KIND:DST_EXT"
            touches = src_is_w or dst_is_w
            u_tok, vb_tok, vlog_tok, vmant_tok = _vol_tokens(
                st.volume, st.unit, "transfer", touches
            )
            vul = _volume_in_ul(st.volume, st.unit)
            u_bad = (
                1.0
                if vb_tok in ("VBOUND:xfer_ml_bad", "VBOUND:bulk_low_ul") or st.unit == "mL"
                else 0.0
            )
            v_bad = 1.0 if vb_tok in ("VBOUND:xfer_low", "VBOUND:xfer_high") else 0.0
            is_frac = 1.0 if abs(st.volume - round(st.volume)) > 1e-4 else 0.0
            step_toks = [
                marker,
                "OP:transfer",
                u_tok,
                src_tok,
                dst_tok,
                vb_tok if (u_bad > 0 or v_bad > 0) else vlog_tok,
                vmant_tok,
            ]
            sc = (
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                math.log10(max(vul, 1e-2)),
                u_bad,
                v_bad,
                0.0,
                0.0,
                is_frac,
                float(_transfer_role_key(st, k)[0]) / 8.0,
            )
        elif isinstance(st, MixStep):
            if is_well_ref(st.well):
                sw_id = _well_id(st.well)
                w_tok = f"WELL:{sw_id % NUM_WELL_SLOTS}"
            else:
                w_tok = "ARG_KIND:MIX_WELL"
            cyc_tok = f"CYC:{st.cycles}" if st.cycles <= 12 else "CYC:HIGH"
            u_tok, vb_tok, vlog_tok, vmant_tok = _vol_tokens(
                st.volume, st.unit, "mix", is_well_ref(st.well)
            )
            vul = _volume_in_ul(st.volume, st.unit)
            u_bad = 1.0 if vb_tok == "VBOUND:xfer_ml_bad" or st.unit == "mL" else 0.0
            v_bad = 1.0 if vb_tok in ("VBOUND:xfer_low", "VBOUND:xfer_high") else 0.0
            is_frac = 1.0 if abs(st.volume - round(st.volume)) > 1e-4 else 0.0
            step_toks = [
                marker,
                "OP:mix",
                w_tok,
                cyc_tok,
                u_tok,
                vb_tok if (u_bad > 0 or v_bad > 0) else vlog_tok,
                vmant_tok,
            ]
            sc = (
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                math.log10(max(vul, 1e-2)),
                u_bad,
                v_bad,
                0.0,
                0.0,
                is_frac,
                0.0,
            )
        elif isinstance(st, IncubateStep):
            p_tok = _pent(st.plate)
            if st.temperature < 4.0:
                tb = "TBOUND:below_4"
            elif st.temperature > 95.0:
                tb = "TBOUND:above_95"
            elif st.temperature >= 80.0:
                tb = "TBOUND:high_80_95"
            elif st.temperature <= 26.0:
                tb = "TBOUND:ok_cool"
            else:
                tb = "TBOUND:ok_std"
            t_dist = min(abs(st.temperature - tc) for tc in _CANON_TEMPS)
            tc_tok = (
                "TCANON:exact"
                if t_dist < 0.5
                else ("TCANON:near" if t_dist <= 5.0 else "TCANON:far")
            )
            tbin = min(max(int(round(st.temperature / 4.0)), -10), 34)
            is_t_bound = 2.0 if (st.temperature < 4.0 or st.temperature > 95.0) else 0.0
            t_anom_s = is_t_bound + min(t_dist / 15.0, 1.8)

            tm_anom_s = 0.0
            if st.time_unit == "s":
                if st.time < 5.0 or st.time > 600.0:
                    tmb = "TMBOUND:sec_low" if st.time < 5.0 else "TMBOUND:sec_high"
                    tm_anom_s = 2.5
                elif st.time in _CANON_MIN_TIMES or st.time < 90.0:
                    tmb = "TMBOUND:sec_short_canon"
                    tm_anom_s = 1.4 if st.time in _CANON_MIN_TIMES else 0.9
                else:
                    tmb = "TMBOUND:sec_ok"
                tmc = "TMCANON:sec_flip" if tm_anom_s > 0 else "TMCANON:sec_norm"
                secs = st.time
            else:
                if st.time < 1.0 or st.time > 4320.0:
                    tmb = "TMBOUND:min_low" if st.time < 1.0 else "TMBOUND:min_high"
                    tm_anom_s = 2.5
                else:
                    tmb = "TMBOUND:min_ok"
                    if abs(st.time - round(st.time)) > 1e-4:
                        tm_anom_s = 1.5
                    elif st.time not in _CANON_MIN_TIMES:
                        if st.time in {4.5, 9.0, 96.0, 144.0, 150.0, 200.0, 300.0, 450.0, 600.0}:
                            tm_anom_s = 1.35
                        elif st.time < 2.0 or (180.0 < st.time < 700.0):
                            tm_anom_s = 0.95
                if abs(st.time - round(st.time)) > 1e-4:
                    tmc = "TMCANON:frac_min"
                elif st.time in _CANON_MIN_TIMES:
                    tmc = "TMCANON:canon_min"
                else:
                    tmc = "TMCANON:scaled_min"
                secs = st.time * 60.0
            tmbin = min(max(int(round(math.log10(max(secs, 0.1)) * 6.0)), -5), 44)
            step_toks = [
                marker,
                "OP:incubate",
                p_tok,
                tb if tb not in ("TBOUND:ok_cool", "TBOUND:ok_std") else f"TBIN:{tbin}",
                tc_tok,
                tmb if tmb != "TMBOUND:min_ok" else f"TMBIN:{tmbin}",
                tmc,
            ]
            sc = (
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                t_anom_s,
                tm_anom_s,
                1.0 if abs(st.time - round(st.time)) > 1e-4 else 0.0,
                st.temperature / 100.0,
            )
        elif isinstance(st, WashStep):
            if st.well is not None:
                sw_id = _well_id(st.well)
                scope_tok = f"WELL:{sw_id % NUM_WELL_SLOTS}"
            else:
                scope_tok = "ARG_KIND:WASH_PLATE"
            cyc_tok = f"CYC:{st.cycles}" if st.cycles <= 12 else "CYC:HIGH"
            u_tok, vb_tok, vlog_tok, vmant_tok = _vol_tokens(st.volume, st.unit, "wash", True)
            vul = _volume_in_ul(st.volume, st.unit)
            u_bad = (
                1.0
                if vb_tok in ("VBOUND:wash_ml_bad", "VBOUND:wash_low_ul") or st.unit == "mL"
                else 0.0
            )
            v_bad = 1.0 if vb_tok in ("VBOUND:wash_low", "VBOUND:wash_high") else 0.0
            step_toks = [
                marker,
                "OP:wash",
                scope_tok,
                cyc_tok,
                u_tok,
                vb_tok if (u_bad > 0 or v_bad > 0) else vlog_tok,
                vmant_tok,
            ]
            sc = (
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                math.log10(max(vul, 1e-2)),
                u_bad,
                v_bad,
                0.0,
                0.0,
                1.0 if abs(st.volume - round(st.volume)) > 1e-4 else 0.0,
                0.0,
            )
        else:
            assert isinstance(st, ReadStep)
            p_tok = _pent(st.plate)
            valid_modes = (
                "absorbance",
                "fluorescence",
                "luminescence",
                "imaging",
                "turbidity",
                "od600",
                "plate_reader",
            )
            m_tok = f"MODE:{st.mode if st.mode in valid_modes else 'other'}"
            if st.wavelength is None:
                wl_tok = "WL:NONE"
            elif st.wavelength < 190 or st.wavelength > 1100:
                wl_tok = "WL:OUT"
            else:
                wl_tok = f"WLBIN:{min(max((st.wavelength - 190) // 40, 0), 25)}"
            step_toks = [
                marker,
                "OP:read",
                p_tok,
                m_tok,
                wl_tok,
                "READ:BARRIER",
                "READ:FINAL",
            ]
            sc = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        tokens.extend(step_toks)
        step_ids.extend([k + 1] * TOKENS_PER_STEP)
        for sub_i in range(TOKENS_PER_STEP):
            is_anchor = sub_i == TOKENS_PER_STEP - 1
            scalars.append(sc if is_anchor else z_scalar)
            src_wells.append(sw_id if is_anchor else -1)
            dst_wells.append(dw_id if is_anchor else -1)
            reags.append(rg_id if is_anchor else -1)
        step_anchors.append(len(tokens) - 1)

    num_steps = len(parsed_list)
    eos_pos = len(tokens)
    tokens.append("[EOS]")
    step_ids.append(num_steps + 1)
    scalars.append(z_scalar)
    src_wells.append(-1)
    dst_wells.append(-1)
    reags.append(-1)
    step_anchors.append(eos_pos)

    ids = [vocab.encode_token(t) for t in tokens]
    return (
        ids,
        tokens,
        step_ids,
        scalars,
        src_wells,
        dst_wells,
        reags,
        step_starts,
        step_anchors,
        num_steps,
    )


def serialize_protocol_record(
    record: dict[str, Any],
    *,
    vocab: ProtocolVocab = DEFAULT_VOCAB,
    max_seq_len: int = 1024,
) -> SerializedProtocol:
    """Convert an ``error_detection`` or ``ordering`` record into ``SerializedProtocol``."""
    task = str(record.get("task", "error_detection"))
    raw_steps = record["shuffled_steps"] if task == "ordering" else record["corrupted_steps"]
    (
        ids,
        toks,
        s_ids,
        s_sc,
        src_w,
        dst_w,
        rg_ids,
        s_starts,
        s_anchors,
        n_steps,
    ) = _serialize_steps_full(raw_steps, vocab=vocab, max_seq_len=max_seq_len, task=task)
    rec_id = str(record.get("id") or f"{record.get('protocol_id', 'proto')}:0")
    pid = str(record.get("protocol_id") or "unknown")
    split = str(record.get("split") or assign_protocol_split(pid))

    if task == "ordering":
        gold_ord = tuple(int(x) for x in record.get("gold_order", []) if int(x) < n_steps)
        return SerializedProtocol(
            record_id=rec_id,
            protocol_id=pid,
            split=split,
            task="ordering",
            input_ids=tuple(ids),
            tokens=tuple(toks),
            step_ids=tuple(s_ids),
            step_scalars=tuple(s_sc),
            token_src_wells=tuple(src_w),
            token_dst_wells=tuple(dst_w),
            token_reags=tuple(rg_ids),
            step_start_positions=tuple(s_starts),
            step_anchor_positions=tuple(s_anchors),
            num_steps=n_steps,
            label_idx=LABEL_TO_IDX["swap_order"],
            step_target=0,
            has_step_target=False,
            gold_order=gold_ord,
        )

    lbl = str(record.get("label", "clean"))
    lbl_idx = LABEL_TO_IDX.get(lbl, 0)
    raw_sidx = record.get("step_index")
    if lbl == "clean" or raw_sidx is None:
        has_target = False
        target_slot = 0
    else:
        has_target = True
        target_slot = min(max(int(raw_sidx), 0), n_steps)

    return SerializedProtocol(
        record_id=rec_id,
        protocol_id=pid,
        split=split,
        task="error_detection",
        input_ids=tuple(ids),
        tokens=tuple(toks),
        step_ids=tuple(s_ids),
        step_scalars=tuple(s_sc),
        token_src_wells=tuple(src_w),
        token_dst_wells=tuple(dst_w),
        token_reags=tuple(rg_ids),
        step_start_positions=tuple(s_starts),
        step_anchor_positions=tuple(s_anchors),
        num_steps=n_steps,
        label_idx=lbl_idx,
        step_target=target_slot,
        has_step_target=has_target,
        gold_order=(),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Stage, Open-Corpus, and All-Protocols Heterogeneous Dataset Suites
# ---------------------------------------------------------------------------


def _well_grid(rows: str, n_wells: int, zero_pad: bool = False) -> list[str]:
    max_col = 24 if zero_pad else 12
    coords: list[str] = []
    for r in rows:
        for c in range(1, max_col + 1):
            w = f"plate1:{r}{c:02d}" if zero_pad else f"plate1:{r}{c}"
            coords.append(w)
            if len(coords) >= n_wells:
                return coords
    return coords


def _synth_direct_elisa(n_wells: int, variant: int) -> Protocol:
    wells = _well_grid("ABCDEFGH", n_wells)
    steps: list[Step] = []
    coat_vol = 100.0 if variant % 2 == 0 else 50.0
    for w in wells:
        steps.append(TransferStep("reservoir:capture_coat", w, coat_vol, "uL"))
    steps.append(IncubateStep(temperature=4.0, time=960.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=3, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:blocking_bsa", w, 200.0, "uL"))
    steps.append(IncubateStep(temperature=25.0, time=60.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=3, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:hrp_conjugate", w, coat_vol, "uL"))
    steps.append(IncubateStep(temperature=37.0, time=30.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=4, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:tmb_substrate", w, coat_vol, "uL"))
    steps.append(IncubateStep(temperature=25.0, time=15.0, time_unit="min", plate="plate1"))
    for w in wells:
        steps.append(TransferStep("reservoir:stop_h2so4", w, 50.0, "uL"))
    steps.append(ReadStep(plate="plate1", mode="absorbance", wavelength=450))
    return Protocol(f"synth_train_direct_elisa_w{n_wells}_v{variant}", tuple(steps), split="train")


def _synth_pcr_setup(n_wells: int, cycles_stages: int) -> Protocol:
    wells = _well_grid("ABCDEFGH", n_wells)
    steps: list[Step] = []
    for w in wells:
        steps.append(TransferStep("reservoir:pcr_mastermix", w, 15.0, "uL"))
        steps.append(TransferStep("reservoir:dna_template", w, 5.0, "uL"))
        steps.append(MixStep(well=w, volume=15.0, cycles=5, unit="uL"))
    steps.append(IncubateStep(temperature=95.0, time=3.0, time_unit="min", plate="plate1"))
    for _ in range(cycles_stages):
        steps.append(IncubateStep(temperature=95.0, time=15.0, time_unit="s", plate="plate1"))
        steps.append(IncubateStep(temperature=60.0, time=30.0, time_unit="s", plate="plate1"))
        steps.append(IncubateStep(temperature=72.0, time=45.0, time_unit="s", plate="plate1"))
    steps.append(ReadStep(plate="plate1", mode="fluorescence", wavelength=520))
    return Protocol(
        f"synth_train_pcr_setup_w{n_wells}_c{cycles_stages}", tuple(steps), split="train"
    )


def _synth_serial_dilution_train(n_steps_chain: int, rows: str) -> Protocol:
    wells = _well_grid(rows, n_steps_chain)
    steps: list[Step] = []
    for w in wells:
        steps.append(TransferStep("reservoir:assay_diluent", w, 50.0, "uL"))
    steps.append(TransferStep("reservoir:calibrator_stock", wells[0], 50.0, "uL"))
    steps.append(MixStep(well=wells[0], volume=50.0, cycles=6, unit="uL"))
    for idx in range(len(wells) - 1):
        steps.append(TransferStep(wells[idx], wells[idx + 1], 50.0, "uL"))
        steps.append(MixStep(well=wells[idx + 1], volume=50.0, cycles=6, unit="uL"))
    steps.append(IncubateStep(temperature=37.0, time=20.0, time_unit="min", plate="plate1"))
    for w in wells:
        steps.append(TransferStep("reservoir:bca_chromogen", w, 100.0, "uL"))
        steps.append(MixStep(well=w, volume=80.0, cycles=4, unit="uL"))
    steps.append(IncubateStep(temperature=37.0, time=30.0, time_unit="min", plate="plate1"))
    steps.append(ReadStep(plate="plate1", mode="absorbance", wavelength=562))
    return Protocol(f"synth_train_serial_bca_{rows}_{n_steps_chain}", tuple(steps), split="train")


def _synth_crispr_val(n_wells: int, variant: int) -> Protocol:
    wells = _well_grid("CDEFGH", n_wells)
    steps: list[Step] = []
    vol = 20.0 if variant % 2 == 0 else 25.0
    for w in wells:
        steps.append(TransferStep("reservoir:cas9_rnp", w, vol, "uL"))
        steps.append(TransferStep("reservoir:sgrna_pool", w, vol, "uL"))
        steps.append(MixStep(well=w, volume=vol, cycles=5, unit="uL"))
    steps.append(IncubateStep(temperature=25.0, time=15.0, time_unit="min", plate="plate1"))
    for w in wells:
        steps.append(TransferStep("reservoir:plasmid_substrate", w, 10.0, "uL"))
        steps.append(MixStep(well=w, volume=30.0, cycles=4, unit="uL"))
    steps.append(IncubateStep(temperature=37.0, time=60.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=250.0, cycles=3, unit="uL"))
    steps.append(ReadStep(plate="plate1", mode="fluorescence", wavelength=530))
    return Protocol(f"synth_val_crispr_panel_w{n_wells}_v{variant}", tuple(steps), split="val")


def _synth_sandwich_elisa_test(n_wells: int, variant: int) -> Protocol:
    wells = _well_grid("ABCDEFGH", n_wells)
    steps: list[Step] = []
    vol = 100.0 if variant % 2 == 0 else 75.0
    for w in wells:
        steps.append(TransferStep("reservoir:mab_capture_coat", w, vol, "uL"))
    steps.append(IncubateStep(temperature=4.0, time=960.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=3, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:casein_block", w, 200.0, "uL"))
    steps.append(IncubateStep(temperature=25.0, time=60.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=3, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:serum_analyte", w, vol, "uL"))
    steps.append(IncubateStep(temperature=37.0, time=45.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=4, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:biotin_secondary", w, vol, "uL"))
    steps.append(IncubateStep(temperature=25.0, time=30.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=300.0, cycles=4, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:opd_substrate", w, vol, "uL"))
    steps.append(IncubateStep(temperature=25.0, time=15.0, time_unit="min", plate="plate1"))
    for w in wells:
        steps.append(TransferStep("reservoir:hcl_stop", w, 50.0, "uL"))
    steps.append(ReadStep(plate="plate1", mode="absorbance", wavelength=492))
    return Protocol(f"synth_test_sandwich_elisa_w{n_wells}_v{variant}", tuple(steps), split="test")


def _synth_cell_culture_384_test(n_wells: int, variant: int) -> Protocol:
    wells = _well_grid("KLMNP", n_wells, zero_pad=True)
    steps: list[Step] = []
    seed_vol = 30.0 if variant % 2 == 0 else 40.0
    for w in wells:
        steps.append(TransferStep("reservoir:cell_suspension", w, seed_vol, "uL"))
    steps.append(IncubateStep(temperature=37.0, time=1440.0, time_unit="min", plate="plate1"))
    for w in wells:
        steps.append(TransferStep("reservoir:drug_compound", w, 10.0, "uL"))
    steps.append(IncubateStep(temperature=37.0, time=720.0, time_unit="min", plate="plate1"))
    for w in wells:
        steps.append(TransferStep("reservoir:ctg_luminescence", w, seed_vol, "uL"))
        steps.append(MixStep(well=w, volume=25.0, cycles=4, unit="uL"))
    steps.append(IncubateStep(temperature=25.0, time=10.0, time_unit="min", plate="plate1"))
    steps.append(ReadStep(plate="plate1", mode="luminescence", wavelength=None))
    return Protocol(
        f"synth_test_cell_culture_384_w{n_wells}_v{variant}", tuple(steps), split="test"
    )


def _synth_spri_cleanup_test(n_wells: int) -> Protocol:
    wells = _well_grid("EFGH", n_wells)
    steps: list[Step] = []
    for w in wells:
        steps.append(TransferStep("reservoir:amplicon_sample", w, 50.0, "uL"))
        steps.append(TransferStep("reservoir:ampure_beads", w, 90.0, "uL"))
        steps.append(MixStep(well=w, volume=100.0, cycles=8, unit="uL"))
    steps.append(IncubateStep(temperature=25.0, time=5.0, time_unit="min", plate="plate1"))
    steps.append(WashStep(plate="plate1", volume=200.0, cycles=2, unit="uL"))
    for w in wells:
        steps.append(TransferStep("reservoir:tris_elution", w, 30.0, "uL"))
        steps.append(MixStep(well=w, volume=25.0, cycles=6, unit="uL"))
    steps.append(IncubateStep(temperature=25.0, time=3.0, time_unit="min", plate="plate1"))
    steps.append(ReadStep(plate="plate1", mode="fluorescence", wavelength=525))
    return Protocol(f"synth_test_spri_magbead_w{n_wells}", tuple(steps), split="test")


def build_multistage_protocols(examples_dir: Path) -> list[Protocol]:
    """Build protocol-disjoint short (6-12 steps) + long (40-142 steps) structured protocols."""
    bundled = [load_protocol(p) for p in sorted(examples_dir.glob("*.json"))]
    bundled_with_splits = [
        Protocol(p.protocol_id, p.steps, split=assign_protocol_split(p.protocol_id, p.split))
        for p in bundled
    ]

    extra: list[Protocol] = []
    for nw in (1, 2, 6, 10, 16, 22):
        extra.append(_synth_direct_elisa(nw, variant=0))
        extra.append(_synth_direct_elisa(nw, variant=1))
    for nw, cyc in ((1, 1), (2, 1), (8, 3), (14, 4), (24, 5), (38, 6)):
        extra.append(_synth_pcr_setup(nw, cyc))
    for n_chain, rows in ((2, "AB"), (3, "CD"), (10, "ABCDEF"), (18, "ABCDEFGH"), (26, "ABCDEFGH")):
        extra.append(_synth_serial_dilution_train(n_chain, rows))

    for nw in (1, 2, 8, 14, 22):
        extra.append(_synth_crispr_val(nw, variant=0))
        extra.append(_synth_crispr_val(nw, variant=1))

    for nw in (1, 2, 7, 12, 18, 22):
        extra.append(_synth_sandwich_elisa_test(nw, variant=0))
    for nw in (1, 2, 10, 18, 28, 34):
        extra.append(_synth_cell_culture_384_test(nw, variant=0))
    for nw in (1, 2, 8, 14, 22):
        extra.append(_synth_spri_cleanup_test(nw))

    for proto in extra:
        verdict = predict_error(proto.steps)
        if verdict["label"] != "clean":
            raise RuntimeError(
                f"Generated clean protocol {proto.protocol_id} failed rule check: {verdict}"
            )
    return [*bundled_with_splits, *extra]


def _canonical_steps_sig(steps: Sequence[Step | dict[str, Any]]) -> str:
    dicts = [s if isinstance(s, dict) else s.to_dict() for s in steps]
    return hashlib.sha256(json.dumps(dicts, sort_keys=True).encode("utf-8")).hexdigest()


def load_open_protocol_corpora(
    open_data_dir: Path,
    *,
    max_steps: int = 140,
) -> tuple[list[Protocol], list[dict[str, Any]]]:
    """Load real WLP, Opentrons, BioPlanner, and BioProBench suites with zero split leakage."""
    verify_dataset_governance("wlp", for_training=True)
    verify_dataset_governance("opentrons", for_training=True)
    verify_dataset_governance("bioplanner", for_training=False)
    verify_dataset_governance("bioprobench", for_training=False)

    protocols_by_sig: dict[str, Protocol] = {}

    wlp_root = open_data_dir / "wlp"
    if (wlp_root / "train").is_dir() and (wlp_root / "test").is_dir():
        split_dirs = [
            ("train", wlp_root / "train", 48),
            ("val", wlp_root / "val", 24),
            ("test", wlp_root / "test", 36),
        ]
        for sp_name, sp_dir, cap_n in split_dirs:
            if not sp_dir.is_dir():
                continue
            by_size = sorted(sp_dir.glob("*.txt"), key=lambda p: (-p.stat().st_size, p.name))
            half = cap_n // 2
            chosen_files = [*by_size[:half], *by_size[-half:]] if len(by_size) > cap_n else by_size
            for txt_path in chosen_files:
                ann_path = txt_path.with_suffix(".ann")
                if not ann_path.is_file():
                    continue
                proto = parse_wlp_brat_protocol(
                    f"{sp_name}_{txt_path.stem}",
                    txt_path.read_text(encoding="utf-8", errors="replace"),
                    ann_path.read_text(encoding="utf-8", errors="replace"),
                    split=sp_name,
                    max_steps=max_steps,
                )
                sig = _canonical_steps_sig(proto.steps)
                protocols_by_sig.setdefault(sig, proto)
    elif wlp_root.is_dir():
        wlp_files = sorted(wlp_root.glob("*.txt"))
        for idx, txt_path in enumerate(wlp_files):
            ann_path = txt_path.with_suffix(".ann")
            if not ann_path.is_file():
                continue
            sp = ("train", "train", "val", "test", "test", "test")[idx % 6]
            proto = parse_wlp_brat_protocol(
                txt_path.stem,
                txt_path.read_text(encoding="utf-8", errors="replace"),
                ann_path.read_text(encoding="utf-8", errors="replace"),
                split=sp,
                max_steps=max_steps,
            )
            sig = _canonical_steps_sig(proto.steps)
            protocols_by_sig.setdefault(sig, proto)

    ot_root = open_data_dir / "opentrons"
    if ot_root.is_dir():
        ot_candidates: list[Protocol] = []
        for p in sorted(ot_root.glob("*.json"))[:140]:
            try:
                raw_json = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(raw_json, dict):
                    continue
                cand = parse_opentrons_json_protocol(
                    raw_json, protocol_id=p.stem, split="test", max_steps=max_steps
                )
            except (ValueError, KeyError, TypeError):
                continue
            if len(cand.steps) > max_steps:
                trimmed = list(cand.steps[: max_steps - 1])
                trimmed.append(ReadStep(plate="plate1", mode="absorbance", wavelength=450))
                cand = Protocol(cand.protocol_id, tuple(trimmed), split="test")
            ot_candidates.append(cand)

        unique_ot: list[Protocol] = []
        seen_ot_sigs: set[str] = set()
        for cand in ot_candidates:
            sig = _canonical_steps_sig(cand.steps)
            if sig in seen_ot_sigs or sig in protocols_by_sig:
                continue
            seen_ot_sigs.add(sig)
            unique_ot.append(cand)

        unique_ot.sort(key=lambda c: (-len(c.steps), c.protocol_id))
        if len(unique_ot) > 50:
            unique_ot = [*unique_ot[:25], *unique_ot[-25:]]

        for idx, cand in enumerate(unique_ot):
            sp = ("train", "train", "val", "test", "test")[idx % 5]
            assigned = Protocol(f"ot_{cand.protocol_id}", cand.steps, split=sp)
            protocols_by_sig[_canonical_steps_sig(assigned.steps)] = assigned

    bp_root = open_data_dir / "bioplanner"
    if bp_root.is_dir():
        for p in sorted(bp_root.glob("*.json"))[:24]:
            try:
                raw_bp = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(raw_bp, dict):
                    continue
                bp_proto = parse_bioprot_json(raw_bp, split="test", max_steps=max_steps)
            except (ValueError, KeyError, TypeError):
                continue
            sig = _canonical_steps_sig(bp_proto.steps)
            if sig not in protocols_by_sig:
                protocols_by_sig[sig] = bp_proto

    extra_test_records: list[dict[str, Any]] = []
    bpb_err_path = open_data_dir / "bioprobench" / "ERR_test.json"
    if bpb_err_path.is_file():
        err_raw = json.loads(bpb_err_path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(err_raw, list):
            bpb_recs = parse_bioprobench_err_records(err_raw, max_records=48, for_training=False)
            train_val_sigs = {
                _canonical_steps_sig(p.steps)
                for p in protocols_by_sig.values()
                if p.split in ("train", "val")
            }
            for rec in bpb_recs:
                if _canonical_steps_sig(rec["corrupted_steps"]) not in train_val_sigs:
                    rec["split"] = "test"
                    extra_test_records.append(rec)

    return list(protocols_by_sig.values()), extra_test_records


@dataclass(frozen=True)
class SuiteDataset:
    """Disjoint ``train`` / ``val`` / ``test`` records and metadata for one study suite."""

    suite_name: str
    description: str
    train_records: list[dict[str, Any]]
    val_records: list[dict[str, Any]]
    test_records: list[dict[str, Any]]
    ordering_test_records: list[dict[str, Any]]
    protocol_counts: dict[str, int]
    step_length_summary: dict[str, Any]


def _generate_balanced_ed_splits(
    protocols: Sequence[Protocol],
    *,
    extra_test_records: Sequence[dict[str, Any]] = (),
    train_seeds: Sequence[int] = (0, 1, 2),
    n_twins_train: int = 8,
    n_twins_eval: int = 6,
    include_saboteurs: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_split: dict[str, list[Protocol]] = {"train": [], "val": [], "test": []}
    for p in protocols:
        sp = assign_protocol_split(p.protocol_id, p.split)
        by_split[sp].append(Protocol(p.protocol_id, p.steps, split=sp))

    sigs_by_split = {
        sp: {_canonical_steps_sig(p.steps) for p in plist} for sp, plist in by_split.items()
    }
    if (sigs_by_split["train"] & sigs_by_split["test"]) or (
        sigs_by_split["train"] & sigs_by_split["val"]
    ):
        by_split["val"] = [
            p
            for p in by_split["val"]
            if _canonical_steps_sig(p.steps) not in sigs_by_split["train"]
        ]
        blocked = sigs_by_split["train"] | {_canonical_steps_sig(p.steps) for p in by_split["val"]}
        by_split["test"] = [
            p for p in by_split["test"] if _canonical_steps_sig(p.steps) not in blocked
        ]

    train_recs: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in train_seeds:
            batch = generate_dataset(
                by_split["train"],
                n_twins=n_twins_train,
                seed=s,
                n_clean=1,
                n_ordering=0,
                include_saboteurs=include_saboteurs and (s == train_seeds[0]),
                split="train",
            )
            for idx, r in enumerate(batch):
                rc = dict(r)
                rc["id"] = f"s{s}:{rc['id']}:{idx}"
                rc["split"] = "train"
                train_recs.append(rc)

        val_recs = generate_dataset(
            by_split["val"],
            n_twins=n_twins_eval,
            seed=11,
            n_clean=1,
            n_ordering=0,
            include_saboteurs=include_saboteurs,
            split="val",
        )
        for idx, r in enumerate(val_recs):
            r["id"] = f"val:{r['id']}:{idx}"
            r["split"] = "val"

        test_ed_recs = generate_dataset(
            by_split["test"],
            n_twins=n_twins_eval,
            seed=0,
            n_clean=1,
            n_ordering=0,
            include_saboteurs=include_saboteurs,
            split="test",
        )
        for idx, r in enumerate(test_ed_recs):
            r["id"] = f"test:{r['id']}:{idx}"
            r["split"] = "test"
        for idx, xr in enumerate(extra_test_records):
            xc = dict(xr)
            xc["id"] = f"ext_test:{xc.get('id', idx)}:{idx}"
            xc["split"] = "test"
            test_ed_recs.append(xc)

        ord_rng = random.Random(0)
        ord_test_recs: list[dict[str, Any]] = []
        for idx, proto in enumerate(by_split["test"]):
            if len(set(proto.steps)) >= 2 and len(proto.steps) >= 2:
                orec: OrderingRecord = make_ordering_record(
                    proto, ord_rng, record_id=f"ord_test:{proto.protocol_id}:{idx}"
                )
                od = orec.to_dict()
                od["split"] = "test"
                ord_test_recs.append(od)

    overlaps = detect_protocol_split_overlaps([*val_recs, *test_ed_recs], train_records=train_recs)
    if overlaps:
        raise RuntimeError(f"Split overlap detected: {overlaps}")
    return train_recs, val_recs, test_ed_recs, ord_test_recs


def _summarize_step_lengths(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(r["corrupted_steps"]) for r in records]
    tok_lengths = [3 + TOKENS_PER_STEP * ln for ln in lengths]
    if not lengths:
        return {"count": 0}
    s_len = sorted(lengths)
    s_tok = sorted(tok_lengths)
    return {
        "records": len(lengths),
        "min_steps": min(lengths),
        "median_steps": s_len[len(s_len) // 2],
        "p90_steps": s_len[int(0.9 * (len(s_len) - 1))],
        "max_steps": max(lengths),
        "short_le_12_steps_count": sum(1 for x in lengths if x <= 12),
        "long_ge_40_steps_count": sum(1 for x in lengths if x >= 40),
        "min_tokens": min(tok_lengths),
        "median_tokens": s_tok[len(s_tok) // 2],
        "p90_tokens": s_tok[int(0.9 * (len(s_tok) - 1))],
        "max_tokens": max(tok_lengths),
    }


def build_all_study_suites(
    examples_dir: Path,
    open_data_dir: Path,
    *,
    train_seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, SuiteDataset]:
    """Construct all 3 protocol suites with strict whole-protocol split isolation."""
    struct_protos = build_multistage_protocols(examples_dir)
    s1_tr, s1_va, s1_te, s1_ord = _generate_balanced_ed_splits(
        struct_protos,
        train_seeds=train_seeds,
        n_twins_train=8,
        n_twins_eval=6,
        include_saboteurs=True,
    )

    open_protos, bpb_extra_test = load_open_protocol_corpora(open_data_dir, max_steps=140)
    s2_tr, s2_va, s2_te, s2_ord = _generate_balanced_ed_splits(
        open_protos,
        extra_test_records=bpb_extra_test,
        train_seeds=train_seeds[:2],
        n_twins_train=6,
        n_twins_eval=5,
        include_saboteurs=False,
    )

    pooled_by_sig: dict[str, Protocol] = {}
    for p in [*struct_protos, *open_protos]:
        sig = _canonical_steps_sig(p.steps)
        if sig not in pooled_by_sig:
            pooled_by_sig[sig] = p
    pooled_protos = list(pooled_by_sig.values())
    pooled_train_val_sigs = {
        _canonical_steps_sig(p.steps)
        for p in pooled_protos
        if assign_protocol_split(p.protocol_id, p.split) in ("train", "val")
    }
    pooled_extra_test = [
        r
        for r in bpb_extra_test
        if _canonical_steps_sig(r["corrupted_steps"]) not in pooled_train_val_sigs
    ]
    s3_tr, s3_va, s3_te, s3_ord = _generate_balanced_ed_splits(
        pooled_protos,
        extra_test_records=pooled_extra_test,
        train_seeds=train_seeds[:2],
        n_twins_train=6,
        n_twins_eval=5,
        include_saboteurs=True,
    )

    def _pcounts(
        recs_tr: list[dict[str, Any]],
        recs_va: list[dict[str, Any]],
        recs_te: list[dict[str, Any]],
    ) -> dict[str, int]:
        return {
            "train": len({str(r["protocol_id"]) for r in recs_tr}),
            "val": len({str(r["protocol_id"]) for r in recs_va}),
            "test": len({str(r["protocol_id"]) for r in recs_te}),
        }

    return {
        "structured_multistage": SuiteDataset(
            suite_name="structured_multistage",
            description=(
                "Bundled 24 MIT protocols + scaled multi-stage ELISA, PCR, CRISPR, SPRI, "
                "384-well cell culture, and serial-dilution protocols across all 7 classes."
            ),
            train_records=s1_tr,
            val_records=s1_va,
            test_records=s1_te,
            ordering_test_records=s1_ord,
            protocol_counts=_pcounts(s1_tr, s1_va, s1_te),
            step_length_summary={
                "train": _summarize_step_lengths(s1_tr),
                "test": _summarize_step_lengths(s1_te),
            },
        ),
        "open_protocols": SuiteDataset(
            suite_name="open_protocols",
            description=(
                "Real open wet-lab & robot protocol suites: WLP BRAT + Opentrons JSON v6-v8/"
                "Protocols (disjoint train/val/test) + zero-shot BioPlanner & BioProBench on test."
            ),
            train_records=s2_tr,
            val_records=s2_va,
            test_records=s2_te,
            ordering_test_records=s2_ord,
            protocol_counts=_pcounts(s2_tr, s2_va, s2_te),
            step_length_summary={
                "train": _summarize_step_lengths(s2_tr),
                "test": _summarize_step_lengths(s2_te),
            },
        ),
        "all_protocols_heterogeneous": SuiteDataset(
            suite_name="all_protocols_heterogeneous",
            description=(
                "Pooled heterogeneous suite combining short single-plate assays (6-12 steps) "
                "and long multi-stage/WLP/Opentrons protocols (40-142 steps) with zero split leak."
            ),
            train_records=s3_tr,
            val_records=s3_va,
            test_records=s3_te,
            ordering_test_records=s3_ord,
            protocol_counts=_pcounts(s3_tr, s3_va, s3_te),
            step_length_summary={
                "train": _summarize_step_lengths(s3_tr),
                "test": _summarize_step_lengths(s3_te),
            },
        ),
    }


# ---------------------------------------------------------------------------
# 3. OBFD Whole-Protocol Bin Packing & Fast GPU-Mask Batch Collator
# ---------------------------------------------------------------------------


def obfd_pack_protocols(
    items: Sequence[SerializedProtocol],
    *,
    pack_seq_len: int = 1024,
    seed: int = 0,
) -> list[list[SerializedProtocol]]:
    """Offline Best-Fit Decreasing (OBFD) whole-protocol bin packing into ``pack_seq_len``."""
    rng = random.Random(seed)
    indexed = list(enumerate(items))
    rng.shuffle(indexed)
    indexed.sort(key=lambda pair: len(pair[1].input_ids), reverse=True)

    bins: list[list[SerializedProtocol]] = []
    remaining: list[int] = []

    for _, proto in indexed:
        seq_len = len(proto.input_ids)
        if seq_len > pack_seq_len:
            raise ValueError(
                f"Protocol {proto.record_id} length {seq_len} exceeds pack_seq_len={pack_seq_len}"
            )
        best_bin = -1
        best_rem = pack_seq_len + 1
        for b_idx, rem in enumerate(remaining):
            if seq_len <= rem < best_rem:
                best_rem = rem
                best_bin = b_idx
                if rem == seq_len:
                    break
        if best_bin >= 0:
            bins[best_bin].append(proto)
            remaining[best_bin] -= seq_len
        else:
            bins.append([proto])
            remaining.append(pack_seq_len - seq_len)

    rng.shuffle(bins)
    return bins


def greedy_concat_protocols(
    items: Sequence[SerializedProtocol],
    *,
    pack_seq_len: int = 1024,
    seed: int = 0,
) -> list[list[SerializedProtocol]]:
    """Greedy sequential whole-protocol concatenation into ``pack_seq_len`` bins."""
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    bins: list[list[SerializedProtocol]] = []
    cur: list[SerializedProtocol] = []
    cur_len = 0
    for proto in shuffled:
        plen = len(proto.input_ids)
        if cur and cur_len + plen > pack_seq_len:
            bins.append(cur)
            cur = [proto]
            cur_len = plen
        else:
            cur.append(proto)
            cur_len += plen
    if cur:
        bins.append(cur)
    return bins


@dataclass
class PackedBatch:
    """Compact device-transferable batch; 4D block-diagonal masks are materialized on GPU!"""

    arm: str
    input_ids: Any
    position_ids: Any
    step_ids: Any
    step_scalars: Any
    src_well_ids: Any
    dst_well_ids: Any
    reag_ids: Any
    doc_ids: Any
    proto_batch_idx: Any
    proto_eos_pos: Any
    proto_step_start_pos: Any
    proto_step_pos: Any
    proto_step_mask: Any
    proto_real_step_mask: Any
    proto_is_eos_slot: Any
    proto_labels: Any
    proto_step_targets: Any
    proto_has_step_target: Any
    proto_token_lengths: Any
    lm_valid_mask: Any
    lm_proto_idx: Any
    real_tokens: int
    allocated_tokens: int
    num_protocols: int
    metadata: list[SerializedProtocol]

    def build_masks_on_device(self) -> tuple[Any, Any]:
        """Construct 4D causal mask (for LM layers) and 4D bidirectional mask (for fault heads)."""
        s_len = int(self.doc_ids.shape[1])
        dev = self.doc_ids.device
        pos_grid = torch.arange(s_len, device=dev)
        causal = pos_grid.unsqueeze(0) >= pos_grid.unsqueeze(1)  # (S, S): j <= i
        valid_q = self.doc_ids >= 0  # (B, S)
        same_doc = self.doc_ids.unsqueeze(2) == self.doc_ids.unsqueeze(1)  # (B, S, S)
        pad_diag = (~valid_q).unsqueeze(2) & torch.eye(
            s_len, dtype=torch.bool, device=dev
        ).unsqueeze(0)

        causal_mask = (
            (valid_q.unsqueeze(2) & same_doc & causal.unsqueeze(0)) | pad_diag
        ).unsqueeze(1)
        bidir_mask = ((valid_q.unsqueeze(2) & same_doc) | pad_diag).unsqueeze(1)
        return causal_mask, bidir_mask

    @property
    def attn_mask(self) -> Any:
        return self.build_masks_on_device()[1]

    def to(self, device: Any) -> PackedBatch:
        return PackedBatch(
            arm=self.arm,
            input_ids=self.input_ids.to(device, non_blocking=True),
            position_ids=self.position_ids.to(device, non_blocking=True),
            step_ids=self.step_ids.to(device, non_blocking=True),
            step_scalars=self.step_scalars.to(device, non_blocking=True),
            src_well_ids=self.src_well_ids.to(device, non_blocking=True),
            dst_well_ids=self.dst_well_ids.to(device, non_blocking=True),
            reag_ids=self.reag_ids.to(device, non_blocking=True),
            doc_ids=self.doc_ids.to(device, non_blocking=True),
            proto_batch_idx=self.proto_batch_idx.to(device, non_blocking=True),
            proto_eos_pos=self.proto_eos_pos.to(device, non_blocking=True),
            proto_step_start_pos=self.proto_step_start_pos.to(device, non_blocking=True),
            proto_step_pos=self.proto_step_pos.to(device, non_blocking=True),
            proto_step_mask=self.proto_step_mask.to(device, non_blocking=True),
            proto_real_step_mask=self.proto_real_step_mask.to(device, non_blocking=True),
            proto_is_eos_slot=self.proto_is_eos_slot.to(device, non_blocking=True),
            proto_labels=self.proto_labels.to(device, non_blocking=True),
            proto_step_targets=self.proto_step_targets.to(device, non_blocking=True),
            proto_has_step_target=self.proto_has_step_target.to(device, non_blocking=True),
            proto_token_lengths=self.proto_token_lengths.to(device, non_blocking=True),
            lm_valid_mask=self.lm_valid_mask.to(device, non_blocking=True),
            lm_proto_idx=self.lm_proto_idx.to(device, non_blocking=True),
            real_tokens=self.real_tokens,
            allocated_tokens=self.allocated_tokens,
            num_protocols=self.num_protocols,
            metadata=self.metadata,
        )


def collate_bins_to_batch(
    bins: Sequence[Sequence[SerializedProtocol]],
    *,
    arm: str,
    seq_width: int,
    pad_id: int = DEFAULT_VOCAB.pad_id,
) -> PackedBatch:
    """Materialize a lightweight ``PackedBatch`` without allocating 4D O(B*S^2) masks on CPU."""
    _require_torch()
    b_rows = len(bins)
    s_len = seq_width

    input_ids_rows = [[pad_id] * s_len for _ in range(b_rows)]
    pos_ids_rows = [[0] * s_len for _ in range(b_rows)]
    step_ids_rows = [[0] * s_len for _ in range(b_rows)]
    src_w_rows = [[-1] * s_len for _ in range(b_rows)]
    dst_w_rows = [[-1] * s_len for _ in range(b_rows)]
    reag_rows = [[-1] * s_len for _ in range(b_rows)]
    doc_ids_rows = [[-1] * s_len for _ in range(b_rows)]
    g_proto_rows = [[0] * s_len for _ in range(b_rows)]
    z_sc = [0.0] * STEP_SCALAR_DIM
    scalars_rows = [[z_sc for _ in range(s_len)] for _ in range(b_rows)]

    all_protos: list[SerializedProtocol] = []
    proto_batch_idx_list: list[int] = []
    proto_eos_pos_list: list[int] = []
    proto_starts_list: list[list[int]] = []
    proto_anchors_list: list[list[int]] = []
    proto_num_steps_list: list[int] = []
    proto_labels_list: list[int] = []
    proto_step_targets_list: list[int] = []
    proto_has_step_list: list[bool] = []
    proto_tok_lens_list: list[float] = []

    real_tokens = 0
    reset_positions = arm != "naive_concat_unmasked"
    mask_boundaries = arm != "naive_concat_unmasked"

    for row_idx, row_protos in enumerate(bins):
        cursor = 0
        row_in = input_ids_rows[row_idx]
        row_pos = pos_ids_rows[row_idx]
        row_stp = step_ids_rows[row_idx]
        row_sw = src_w_rows[row_idx]
        row_dw = dst_w_rows[row_idx]
        row_rg = reag_rows[row_idx]
        row_doc = doc_ids_rows[row_idx]
        row_gp = g_proto_rows[row_idx]
        row_sc = scalars_rows[row_idx]

        for local_doc_idx, proto in enumerate(row_protos):
            plen = len(proto.input_ids)
            end = cursor + plen
            if end > s_len:
                raise ValueError(f"Bin overflow ({end} > {s_len}) in arm {arm}")
            g_idx = len(all_protos)
            all_protos.append(proto)

            row_in[cursor:end] = list(proto.input_ids)
            row_sc[cursor:end] = [list(sv) for sv in proto.step_scalars]
            # Offset entity IDs per local_doc_idx ONLY when boundaries are masked? NO!
            # Notice: inside a single protocol, well_id is 0..W-1. Across protocols, BOTH
            # protocol A and B start at well_id 0; same_doc mask isolates them in protocol_pack,
            # whereas naive_concat_unmasked has doc_val=0 so well_id=0 collides across boundaries!
            row_sw[cursor:end] = list(proto.token_src_wells)
            row_dw[cursor:end] = list(proto.token_dst_wells)
            row_rg[cursor:end] = list(proto.token_reags)

            if reset_positions:
                row_pos[cursor:end] = list(range(plen))
                row_stp[cursor:end] = list(proto.step_ids)
            else:
                row_pos[cursor:end] = list(range(cursor, end))
                prev_max_step = row_stp[cursor - 1] if cursor > 0 else 0
                row_stp[cursor:end] = [
                    min(prev_max_step + sid, MAX_STEP_MARKERS + 1) for sid in proto.step_ids
                ]

            doc_val = local_doc_idx if mask_boundaries else 0
            row_doc[cursor:end] = [doc_val] * plen
            row_gp[cursor:end] = [g_idx] * plen

            eos_idx = end - 1
            proto_batch_idx_list.append(row_idx)
            proto_eos_pos_list.append(eos_idx)
            proto_starts_list.append(
                [cursor + pos for pos in proto.step_start_positions] + [eos_idx]
            )
            proto_anchors_list.append([cursor + pos for pos in proto.step_anchor_positions])
            proto_num_steps_list.append(proto.num_steps)
            proto_labels_list.append(proto.label_idx)
            proto_step_targets_list.append(proto.step_target)
            proto_has_step_list.append(proto.has_step_target)
            proto_tok_lens_list.append(float(plen))
            real_tokens += plen
            cursor = end

    doc_ids = torch.tensor(doc_ids_rows, dtype=torch.int16)
    global_proto_ids = torch.tensor(g_proto_rows, dtype=torch.long)

    m_total = len(all_protos)
    max_anchors = max(len(a) for a in proto_anchors_list)
    proto_step_start_pos = torch.zeros((m_total, max_anchors), dtype=torch.long)
    proto_step_pos = torch.zeros((m_total, max_anchors), dtype=torch.long)
    proto_step_mask = torch.zeros((m_total, max_anchors), dtype=torch.bool)
    proto_real_step_mask = torch.zeros((m_total, max_anchors), dtype=torch.bool)
    proto_is_eos_slot = torch.zeros((m_total, max_anchors), dtype=torch.long)

    for m_idx, (starts, anchors) in enumerate(zip(proto_starts_list, proto_anchors_list)):
        alen = len(anchors)
        n_st = proto_num_steps_list[m_idx]
        proto_step_start_pos[m_idx, :alen] = torch.tensor(starts, dtype=torch.long)
        proto_step_pos[m_idx, :alen] = torch.tensor(anchors, dtype=torch.long)
        proto_step_mask[m_idx, :alen] = True
        proto_real_step_mask[m_idx, :n_st] = True
        proto_is_eos_slot[m_idx, alen - 1] = 1

    if mask_boundaries:
        lm_valid_mask = (doc_ids[:, :-1] >= 0) & (doc_ids[:, :-1] == doc_ids[:, 1:])
    else:
        lm_valid_mask = (doc_ids[:, :-1] >= 0) & (doc_ids[:, 1:] >= 0)
    lm_proto_idx = global_proto_ids[:, :-1]

    return PackedBatch(
        arm=arm,
        input_ids=torch.tensor(input_ids_rows, dtype=torch.long),
        position_ids=torch.tensor(pos_ids_rows, dtype=torch.long),
        step_ids=torch.tensor(step_ids_rows, dtype=torch.long),
        step_scalars=torch.tensor(scalars_rows, dtype=torch.float32),
        src_well_ids=torch.tensor(src_w_rows, dtype=torch.int16),
        dst_well_ids=torch.tensor(dst_w_rows, dtype=torch.int16),
        reag_ids=torch.tensor(reag_rows, dtype=torch.int16),
        doc_ids=doc_ids,
        proto_batch_idx=torch.tensor(proto_batch_idx_list, dtype=torch.long),
        proto_eos_pos=torch.tensor(proto_eos_pos_list, dtype=torch.long),
        proto_step_start_pos=proto_step_start_pos,
        proto_step_pos=proto_step_pos,
        proto_step_mask=proto_step_mask,
        proto_real_step_mask=proto_real_step_mask,
        proto_is_eos_slot=proto_is_eos_slot,
        proto_labels=torch.tensor(proto_labels_list, dtype=torch.long),
        proto_step_targets=torch.tensor(proto_step_targets_list, dtype=torch.long),
        proto_has_step_target=torch.tensor(proto_has_step_list, dtype=torch.bool),
        proto_token_lengths=torch.tensor(proto_tok_lens_list, dtype=torch.float32),
        lm_valid_mask=lm_valid_mask,
        lm_proto_idx=lm_proto_idx,
        real_tokens=real_tokens,
        allocated_tokens=b_rows * s_len,
        num_protocols=m_total,
        metadata=all_protos,
    )


def build_epoch_batches(
    items: Sequence[SerializedProtocol],
    *,
    arm: str,
    batch_size: int = 16,
    pack_seq_len: int = 1024,
    seed: int = 0,
    pad_id: int = DEFAULT_VOCAB.pad_id,
) -> list[PackedBatch]:
    """Construct all mini-batches for one epoch under one of the 5/6 batching/packing arms."""
    if arm not in PACKING_ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {PACKING_ARMS}")
    if not items:
        return []

    rng = random.Random(seed)
    target_num_steps = max(1, math.ceil(len(items) / batch_size))

    if arm == "naive_global_pad":
        shuffled = list(items)
        rng.shuffle(shuffled)
        batches: list[PackedBatch] = []
        for start in range(0, len(shuffled), batch_size):
            chunk = shuffled[start : start + batch_size]
            rows = [[p] for p in chunk]
            batches.append(
                collate_bins_to_batch(rows, arm=arm, seq_width=pack_seq_len, pad_id=pad_id)
            )
        return batches

    if arm == "naive_dynamic_pad":
        shuffled = list(items)
        rng.shuffle(shuffled)
        batches = []
        for start in range(0, len(shuffled), batch_size):
            chunk = shuffled[start : start + batch_size]
            max_l = max(len(p.input_ids) for p in chunk)
            aligned_w = min(pack_seq_len, max(8, ((max_l + 7) // 8) * 8))
            rows = [[p] for p in chunk]
            batches.append(collate_bins_to_batch(rows, arm=arm, seq_width=aligned_w, pad_id=pad_id))
        return batches

    if arm == "length_bucketed_pad":
        jittered = list(items)
        rng.shuffle(jittered)
        jittered.sort(key=lambda p: len(p.input_ids))
        raw_chunks = [
            jittered[start : start + batch_size] for start in range(0, len(jittered), batch_size)
        ]
        rng.shuffle(raw_chunks)
        batches = []
        for chunk in raw_chunks:
            max_l = max(len(p.input_ids) for p in chunk)
            aligned_w = min(pack_seq_len, max(8, ((max_l + 7) // 8) * 8))
            rows = [[p] for p in chunk]
            batches.append(collate_bins_to_batch(rows, arm=arm, seq_width=aligned_w, pad_id=pad_id))
        return batches

    if arm == "naive_concat_unmasked":
        packed_bins = greedy_concat_protocols(items, pack_seq_len=pack_seq_len, seed=seed)
    else:
        packed_bins = obfd_pack_protocols(items, pack_seq_len=pack_seq_len, seed=seed)

    n_bins = len(packed_bins)
    n_groups = min(target_num_steps, n_bins)
    batches = []
    for g_idx in range(n_groups):
        b_start = (g_idx * n_bins) // n_groups
        b_end = ((g_idx + 1) * n_bins) // n_groups
        group_bins = packed_bins[b_start:b_end]
        max_bin_used = max(sum(len(p.input_ids) for p in b) for b in group_bins)
        width = max(pack_seq_len, max_bin_used)
        batches.append(collate_bins_to_batch(group_bins, arm=arm, seq_width=width, pad_id=pad_id))
    return batches


# ---------------------------------------------------------------------------
# 4. Identical-Architecture Sequence Transformer (Dual Heads + Causal LM)
# ---------------------------------------------------------------------------


class _TransformerBlock(nn.Module if nn is not None else object):  # type: ignore[misc]
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        *,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_sdpa = use_sdpa
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout_p = dropout

    def forward(self, x: Any, attn_mask: Any = None, *, is_causal: bool = False) -> Any:
        bsz, seq_len, d_model = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        drop_p = self.dropout_p if self.training else 0.0
        if self.use_sdpa:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
            )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if is_causal:
                c_grid = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril()
                scores = scores.masked_fill(~c_grid, float("-inf"))
            elif attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                else:
                    scores = scores + attn_mask
            probs = torch.softmax(scores, dim=-1)
            if drop_p > 0.0:
                probs = F.dropout(probs, p=drop_p, training=self.training)
            attn_out = torch.matmul(probs, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + F.dropout(self.out_proj(attn_out), p=drop_p, training=self.training)
        x = x + self.ff(self.ln2(x))
        return x


def _compute_masked_relational_context_dense(
    batch: PackedBatch,
    causal_mask: Any,
    bidir_mask: Any,
) -> Any:
    """Reference dense ``(B, S, S)`` attention-mask-gated relational context."""
    sc = batch.step_scalars  # (B, S, 12) in float32
    bsz, s_len, _ = sc.shape
    dev = sc.device

    c_2d = causal_mask.squeeze(1)  # (B, S, S): j <= i & same_doc
    b_2d = bidir_mask.squeeze(1)  # (B, S, S): same_doc
    eye = torch.eye(s_len, dtype=torch.bool, device=dev).unsqueeze(0)
    c_strict = c_2d & (~eye)  # strictly earlier tokens j < i in visible window
    b_other = b_2d & (~eye)  # peer tokens j != i in visible window

    sw = batch.src_well_ids  # (B, S): well read/mixed/washed at anchor
    dw = batch.dst_well_ids  # (B, S): well filled at anchor
    rg = batch.reag_ids  # (B, S): reagent dispensed at anchor
    anchor_tok = ((sc[:, :, 0] + sc[:, :, 1] + sc[:, :, 2] + sc[:, :, 3] + sc[:, :, 4]) > 0.5) & (
        batch.doc_ids >= 0
    )
    anc_f = anchor_tok.float()

    is_xfer = sc[:, :, 0] * anc_f
    is_mix = sc[:, :, 1] * anc_f
    is_inc = sc[:, :, 2] * anc_f
    is_wash = sc[:, :, 3] * anc_f
    is_read = sc[:, :, 4] * anc_f
    log_vol = sc[:, :, 5] * anc_f
    is_vol_op = (is_xfer + is_mix + is_wash).clamp(0.0, 1.0)

    same_reag = b_other & (rg.unsqueeze(2) >= 0) & (rg.unsqueeze(2) == rg.unsqueeze(1))
    reag_w = same_reag.float() * is_xfer.unsqueeze(1)
    reag_cnt = reag_w.sum(dim=-1)
    reag_mean_vol = (reag_w @ log_vol.unsqueeze(-1)).squeeze(-1) / reag_cnt.clamp_min(1.0)

    same_op = b_other & (
        (is_xfer.unsqueeze(2) * is_xfer.unsqueeze(1) > 0.5)
        | (is_mix.unsqueeze(2) * is_mix.unsqueeze(1) > 0.5)
        | (is_wash.unsqueeze(2) * is_wash.unsqueeze(1) > 0.5)
    )
    op_w = same_op.float()
    op_cnt = op_w.sum(dim=-1)
    op_mean_vol = (op_w @ log_vol.unsqueeze(-1)).squeeze(-1) / op_cnt.clamp_min(1.0)

    ref_vol = torch.where(
        reag_cnt >= 1.0, reag_mean_vol, torch.where(op_cnt >= 1.0, op_mean_vol, log_vol)
    )
    vol_peer_diff = (log_vol - ref_vol).abs() * is_vol_op

    sw_valid = (sw >= 0) & ((is_xfer + is_mix) > 0.5)
    match_sw_dw = (
        (sw.unsqueeze(2) >= 0) & (sw.unsqueeze(2) == dw.unsqueeze(1)) & (is_xfer.unsqueeze(1) > 0.5)
    )
    prior_fills = (c_strict & match_sw_dw).float().sum(dim=-1)
    any_fills = (b_2d & match_sw_dw).float().sum(dim=-1)

    used_before_later_fill = sw_valid.float() * ((prior_fills == 0) & (any_fills > 0)).float()
    used_never_filled = sw_valid.float() * (any_fills == 0).float()

    prior_prep = (c_strict.float() @ (is_xfer + is_mix).unsqueeze(-1)).squeeze(-1)
    later_prep = ((b_other & (~c_strict)).float() @ (is_xfer + is_mix).unsqueeze(-1)).squeeze(-1)
    premature_barrier = ((is_read + is_inc + is_wash) > 0.5).float() * (
        (prior_prep == 0) & (later_prep > 0)
    ).float()

    match_dw_mix_prior = (
        (dw.unsqueeze(2) >= 0) & (dw.unsqueeze(2) == sw.unsqueeze(1)) & (is_mix.unsqueeze(1) > 0.5)
    )
    cum_barriers = (c_strict.float() @ (is_inc + is_wash + is_read).unsqueeze(-1)).squeeze(-1)
    same_stage_pair = cum_barriers.unsqueeze(2) == cum_barriers.unsqueeze(1)
    prior_same_stage_mix = (c_strict & same_stage_pair & match_dw_mix_prior).float().sum(dim=-1)
    later_same_stage_mix = (
        (
            (b_other & (~c_strict))
            & same_stage_pair
            & (dw.unsqueeze(2) >= 0)
            & (dw.unsqueeze(2) == sw.unsqueeze(1))
            & (is_mix.unsqueeze(1) > 0.5)
        )
        .float()
        .sum(dim=-1)
    )
    refill_after_mix_unmixed = (is_xfer * (dw >= 0).float()) * (
        (prior_same_stage_mix > 0) & (later_same_stage_mix == 0)
    ).float()

    same_stage_dw_fills = (
        (
            c_2d
            & same_stage_pair
            & (dw.unsqueeze(2) >= 0)
            & (dw.unsqueeze(2) == dw.unsqueeze(1))
            & (is_xfer.unsqueeze(1) > 0.5)
        )
        .float()
        .sum(dim=-1)
    )
    same_stage_dw_mixed = (
        (
            b_2d
            & same_stage_pair
            & (dw.unsqueeze(2) >= 0)
            & (dw.unsqueeze(2) == sw.unsqueeze(1))
            & (is_mix.unsqueeze(1) > 0.5)
        )
        .float()
        .sum(dim=-1)
    )
    unmixed_multifill_step = (is_xfer * (dw >= 0).float()) * (
        (same_stage_dw_fills >= 2.0) & (same_stage_dw_mixed == 0)
    ).float()
    prior_unmixed_before_barrier = ((is_inc + is_wash + is_read) > 0.5).float() * (
        ((c_strict & same_stage_pair).float() @ unmixed_multifill_step.unsqueeze(-1)).squeeze(-1)
        > 0
    ).float()

    vis_reads = (b_2d.float() @ is_read.unsqueeze(-1)).squeeze(-1)
    missing_read_flag = (vis_reads == 0).float()

    reag_grp_cnt = reag_cnt + is_xfer * (rg >= 0).float()
    max_reag_grp = (b_2d.float() * reag_grp_cnt.unsqueeze(1)).amax(dim=-1)
    replicate_deficit = (
        (is_xfer > 0.5) & (rg >= 0) & (max_reag_grp >= 2.0) & ((max_reag_grp - reag_grp_cnt) == 1.0)
    ).float()

    prior_liq_cnt = (c_strict.float() @ (is_xfer + is_mix).unsqueeze(-1)).squeeze(-1)
    no_liq_between = prior_liq_cnt.unsqueeze(2) == prior_liq_cnt.unsqueeze(1)
    consec_wash = (
        (is_wash > 0.5)
        & (((c_strict & no_liq_between).float() @ is_wash.unsqueeze(-1)).squeeze(-1) > 0)
    ).float()
    consec_inc = (
        (is_inc > 0.5)
        & (((c_strict & no_liq_between).float() @ is_inc.unsqueeze(-1)).squeeze(-1) > 0)
    ).float()
    consec_same_barrier = (consec_wash + consec_inc).clamp(0.0, 1.0)

    rel_feats = torch.stack(
        [
            vol_peer_diff.clamp(0.0, 3.0),
            used_before_later_fill,
            used_never_filled,
            premature_barrier,
            refill_after_mix_unmixed,
            prior_unmixed_before_barrier,
            missing_read_flag,
            replicate_deficit,
            consec_same_barrier,
        ],
        dim=-1,
    )  # (B, S, 9)
    return rel_feats


def _compute_masked_relational_context(
    batch: PackedBatch,
    causal_mask: Any = None,
    bidir_mask: Any = None,
    *,
    use_anchor_fastpath: bool = True,
) -> Any:
    """Compute strictly attention-mask-gated relational summaries over ``(B, S, 9)``.

    When ``use_anchor_fastpath=True`` (default), compresses step-anchor interactions from
    ``(B, S, S)`` to ``(B, A, A)`` where ``A <= S // 7`` (49x fewer pairwise elements!)
    with exact numerical parity across all padded, packed, and unmasked arms.
    """
    if not use_anchor_fastpath:
        if causal_mask is None or bidir_mask is None:
            causal_mask, bidir_mask = batch.build_masks_on_device()
        return _compute_masked_relational_context_dense(batch, causal_mask, bidir_mask)

    sc = batch.step_scalars  # (B, S, 12)
    doc_ids = batch.doc_ids  # (B, S)
    bsz, s_len, _ = sc.shape
    dev = sc.device

    anchor_tok = ((sc[:, :, 0] + sc[:, :, 1] + sc[:, :, 2] + sc[:, :, 3] + sc[:, :, 4]) > 0.5) & (
        doc_ids >= 0
    )
    anc_counts = anchor_tok.sum(dim=1)
    max_a = int(anc_counts.max().item()) if bsz > 0 else 0

    out = torch.zeros((bsz, s_len, 9), dtype=torch.float32, device=dev)
    if max_a == 0:
        out[:, :, 6] = 1.0
        return out

    s_idx = torch.arange(s_len, device=dev).unsqueeze(0).expand(bsz, s_len)
    masked_pos = torch.where(anchor_tok, s_idx, s_len)
    anc_pos_sorted, _ = masked_pos.sort(dim=1)
    anc_raw = anc_pos_sorted[:, :max_a]
    anc_valid = anc_raw < s_len
    anc_pos = anc_raw.clamp(max=s_len - 1)  # (B, A)

    a_doc = torch.where(anc_valid, doc_ids.gather(1, anc_pos), -2)
    a_sw = torch.where(anc_valid, batch.src_well_ids.gather(1, anc_pos), -1)
    a_dw = torch.where(anc_valid, batch.dst_well_ids.gather(1, anc_pos), -1)
    a_rg = torch.where(anc_valid, batch.reag_ids.gather(1, anc_pos), -1)
    a_sc = sc.gather(1, anc_pos.unsqueeze(-1).expand(-1, -1, STEP_SCALAR_DIM))
    anc_f = anc_valid.float()

    is_xfer = a_sc[:, :, 0] * anc_f
    is_mix = a_sc[:, :, 1] * anc_f
    is_inc = a_sc[:, :, 2] * anc_f
    is_wash = a_sc[:, :, 3] * anc_f
    is_read = a_sc[:, :, 4] * anc_f
    log_vol = a_sc[:, :, 5] * anc_f
    is_vol_op = (is_xfer + is_mix + is_wash).clamp(0.0, 1.0)

    a_grid = torch.arange(max_a, device=dev)
    b_2d = (
        anc_valid.unsqueeze(2)
        & anc_valid.unsqueeze(1)
        & (a_doc.unsqueeze(2) == a_doc.unsqueeze(1))
    )
    c_2d = b_2d & (a_grid.unsqueeze(0) >= a_grid.unsqueeze(1)).unsqueeze(0)
    c_strict = b_2d & (a_grid.unsqueeze(0) > a_grid.unsqueeze(1)).unsqueeze(0)
    b_other = b_2d & (a_grid.unsqueeze(1) != a_grid.unsqueeze(0)).unsqueeze(0)

    same_reag = b_other & (a_rg.unsqueeze(2) >= 0) & (a_rg.unsqueeze(2) == a_rg.unsqueeze(1))
    reag_w = same_reag.float() * is_xfer.unsqueeze(1)
    reag_cnt = reag_w.sum(dim=-1)
    reag_mean_vol = (reag_w @ log_vol.unsqueeze(-1)).squeeze(-1) / reag_cnt.clamp_min(1.0)

    same_op = b_other & (
        (is_xfer.unsqueeze(2) * is_xfer.unsqueeze(1) > 0.5)
        | (is_mix.unsqueeze(2) * is_mix.unsqueeze(1) > 0.5)
        | (is_wash.unsqueeze(2) * is_wash.unsqueeze(1) > 0.5)
    )
    op_w = same_op.float()
    op_cnt = op_w.sum(dim=-1)
    op_mean_vol = (op_w @ log_vol.unsqueeze(-1)).squeeze(-1) / op_cnt.clamp_min(1.0)

    ref_vol = torch.where(
        reag_cnt >= 1.0, reag_mean_vol, torch.where(op_cnt >= 1.0, op_mean_vol, log_vol)
    )
    vol_peer_diff = ((log_vol - ref_vol).abs() * is_vol_op).clamp(0.0, 3.0)

    sw_valid = (a_sw >= 0) & ((is_xfer + is_mix) > 0.5)
    match_sw_dw = (
        (a_sw.unsqueeze(2) >= 0)
        & (a_sw.unsqueeze(2) == a_dw.unsqueeze(1))
        & (is_xfer.unsqueeze(1) > 0.5)
    )
    prior_fills = (c_strict & match_sw_dw).float().sum(dim=-1)
    any_fills = (b_2d & match_sw_dw).float().sum(dim=-1)
    used_before_later_fill = sw_valid.float() * ((prior_fills == 0) & (any_fills > 0)).float()
    used_never_filled = sw_valid.float() * (any_fills == 0).float()

    c_strict_f = c_strict.float()
    later_f = (b_other & (~c_strict)).float()
    liq_vec = (is_xfer + is_mix).unsqueeze(-1)
    prior_prep = (c_strict_f @ liq_vec).squeeze(-1)
    later_prep = (later_f @ liq_vec).squeeze(-1)
    premature_barrier = ((is_read + is_inc + is_wash) > 0.5).float() * (
        (prior_prep == 0) & (later_prep > 0)
    ).float()

    match_dw_mix = (
        (a_dw.unsqueeze(2) >= 0)
        & (a_dw.unsqueeze(2) == a_sw.unsqueeze(1))
        & (is_mix.unsqueeze(1) > 0.5)
    )
    cum_barriers = (c_strict_f @ (is_inc + is_wash + is_read).unsqueeze(-1)).squeeze(-1)
    same_stage_pair = cum_barriers.unsqueeze(2) == cum_barriers.unsqueeze(1)
    prior_same_stage_mix = (c_strict & same_stage_pair & match_dw_mix).float().sum(dim=-1)
    later_same_stage_mix = (
        ((b_other & (~c_strict)) & same_stage_pair & match_dw_mix).float().sum(dim=-1)
    )
    refill_after_mix_unmixed = (is_xfer * (a_dw >= 0).float()) * (
        (prior_same_stage_mix > 0) & (later_same_stage_mix == 0)
    ).float()

    same_stage_dw_fills = (
        (
            c_2d
            & same_stage_pair
            & (a_dw.unsqueeze(2) >= 0)
            & (a_dw.unsqueeze(2) == a_dw.unsqueeze(1))
            & (is_xfer.unsqueeze(1) > 0.5)
        )
        .float()
        .sum(dim=-1)
    )
    same_stage_dw_mixed = (b_2d & same_stage_pair & match_dw_mix).float().sum(dim=-1)
    unmixed_multifill_step = (is_xfer * (a_dw >= 0).float()) * (
        (same_stage_dw_fills >= 2.0) & (same_stage_dw_mixed == 0)
    ).float()
    prior_unmixed_before_barrier = ((is_inc + is_wash + is_read) > 0.5).float() * (
        ((c_strict & same_stage_pair).float() @ unmixed_multifill_step.unsqueeze(-1)).squeeze(-1)
        > 0
    ).float()

    reag_grp_cnt = reag_cnt + is_xfer * (a_rg >= 0).float()
    max_reag_grp = (b_2d.float() * reag_grp_cnt.unsqueeze(1)).amax(dim=-1)
    replicate_deficit = (
        (is_xfer > 0.5)
        & (a_rg >= 0)
        & (max_reag_grp >= 2.0)
        & ((max_reag_grp - reag_grp_cnt) == 1.0)
    ).float()

    no_liq_between = prior_prep.unsqueeze(2) == prior_prep.unsqueeze(1)
    consec_wash = (
        (is_wash > 0.5)
        & (((c_strict & no_liq_between).float() @ is_wash.unsqueeze(-1)).squeeze(-1) > 0)
    ).float()
    consec_inc = (
        (is_inc > 0.5)
        & (((c_strict & no_liq_between).float() @ is_inc.unsqueeze(-1)).squeeze(-1) > 0)
    ).float()
    consec_same_barrier = (consec_wash + consec_inc).clamp(0.0, 1.0)

    anc_feats = (
        torch.stack(
            [
                vol_peer_diff,
                used_before_later_fill,
                used_never_filled,
                premature_barrier,
                refill_after_mix_unmixed,
                prior_unmixed_before_barrier,
                torch.zeros_like(vol_peer_diff),
                replicate_deficit,
                consec_same_barrier,
            ],
            dim=-1,
        )
        * anc_f.unsqueeze(-1)
    )
    out.scatter_add_(1, anc_pos.unsqueeze(-1).expand(-1, -1, 9), anc_feats)

    max_doc = int(doc_ids.max().item())
    if max_doc < 0:
        out[:, :, 6] = 1.0
    else:
        pad_slot = max_doc + 1
        doc_read_cnt = torch.zeros((bsz, pad_slot + 1), dtype=torch.float32, device=dev)
        a_doc_slot = torch.where(anc_valid & (a_doc >= 0), a_doc.long(), pad_slot)
        doc_read_cnt.scatter_add_(1, a_doc_slot, is_read)
        tok_doc_slot = torch.where(doc_ids >= 0, doc_ids.long(), pad_slot)
        out[:, :, 6] = (doc_read_cnt.gather(1, tok_doc_slot) == 0.0).float()

    return out


REL_FEAT_DIM = 9
RAW_HIGHWAY_DIM = STEP_SCALAR_DIM + REL_FEAT_DIM + 1  # 12 + 9 + 1 = 22


def _build_sinusoidal_table(max_len: int, dim: int) -> Any:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros((max_len, dim), dtype=torch.float32)
    table[:, 0::2] = torch.sin(pos * div)
    table[:, 1::2] = torch.cos(pos * div[: table[:, 1::2].shape[1]])
    return table * 0.1


class ProtocolSequenceTransformer(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Sequence Transformer with 7-way fault head, step-pointer head, and causal LM head."""

    def __init__(
        self,
        vocab_size: int = len(DEFAULT_VOCAB),
        *,
        d_model: int = 160,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 384,
        max_seq_len: int = 1024,
        max_steps: int = MAX_STEP_MARKERS + 4,
        num_classes: int = len(VERIFIER_LABELS),
        dropout: float = 0.18,
        use_sdpa: bool = True,
    ) -> None:
        _require_torch()
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.max_steps = max_steps
        self.use_sdpa = use_sdpa
        self.n_causal_layers = max(1, n_layers // 2)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.register_buffer(
            "pos_table", _build_sinusoidal_table(max_seq_len, d_model), persistent=False
        )
        self.register_buffer(
            "step_table", _build_sinusoidal_table(max_steps, d_model), persistent=False
        )
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.step_scale = nn.Parameter(torch.tensor(1.0))
        self.scalar_proj = nn.Linear(STEP_SCALAR_DIM, d_model)
        self.rel_proj = nn.Linear(REL_FEAT_DIM, d_model)
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(d_model, n_heads, d_ff, dropout, use_sdpa=use_sdpa)
                for _ in range(n_layers)
            ]
        )
        self.causal_ln = nn.LayerNorm(d_model)
        self.final_ln = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.slot_kind_emb = nn.Embedding(2, d_model)
        self.step_ctx_bottleneck = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(3 * d_model, 32),
            nn.GELU(),
        )
        self.proto_ctx_bottleneck = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(2 * d_model + 32, 32),
            nn.GELU(),
        )

        cls_in_dim = 32 + 2 * RAW_HIGHWAY_DIM
        self.cls_mlp = nn.Sequential(
            nn.Linear(cls_in_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.cls_skip = nn.Linear(2 * RAW_HIGHWAY_DIM, num_classes)

        ptr_in_dim = 32 + RAW_HIGHWAY_DIM
        self.ptr_mlp = nn.Sequential(
            nn.Linear(ptr_in_dim, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )
        self.ptr_skip = nn.Linear(RAW_HIGHWAY_DIM, 1)
        self.ord_rank_head = nn.Linear(ptr_in_dim, 1)

    def set_use_sdpa(self, enabled: bool) -> None:
        """Toggle PyTorch 2.x ``F.scaled_dot_product_attention`` vs eager matmul-softmax."""
        self.use_sdpa = enabled
        for blk in self.blocks:
            blk.use_sdpa = enabled

    def forward(
        self,
        batch: PackedBatch,
        *,
        include_lm: bool = True,
        use_fast_masks: bool = True,
        use_anchor_relational_fastpath: bool = True,
    ) -> dict[str, Any]:
        dtype = self.tok_emb.weight.dtype
        bsz, s_len = batch.input_ids.shape
        single_proto_fastpath = (
            use_fast_masks
            and batch.arm in _SINGLE_PROTO_ARMS
            and batch.num_protocols == bsz
            and bsz > 0
        )

        causal_mask: Any = None
        bidir_mask: Any = None
        if single_proto_fastpath:
            # Match PackedBatch.build_masks_on_device() exactly without 4D bool masks:
            # - Uniform-length buckets share a (1, 1, S, S) causal mask & None bidir_mask!
            # - Variable-length buckets use a (B, 1, 1, S) float key mask for bidir layers.
            dev = batch.input_ids.device
            lens_long = batch.proto_token_lengths.long()
            pos_g = torch.arange(s_len, device=dev)
            tri_ge = pos_g.unsqueeze(0) >= pos_g.unsqueeze(1)  # (S, S) matching build_masks
            if int(lens_long.min().item()) == s_len:
                z_causal = torch.zeros((1, 1, s_len, s_len), dtype=dtype, device=dev)
                causal_mask = z_causal.masked_fill(~tri_ge.unsqueeze(0).unsqueeze(0), float("-inf"))
                bidir_mask = None
            else:
                valid_k = pos_g.unsqueeze(0) < lens_long.unsqueeze(1)  # (B, S)
                eye_s = torch.eye(s_len, dtype=torch.bool, device=dev).unsqueeze(0)
                c_bool = (
                    valid_k.unsqueeze(2) & valid_k.unsqueeze(1) & tri_ge.unsqueeze(0)
                ) | ((~valid_k).unsqueeze(2) & eye_s)
                causal_mask = torch.zeros(
                    (bsz, 1, s_len, s_len), dtype=dtype, device=dev
                ).masked_fill(~c_bool.unsqueeze(1), float("-inf"))
                bidir_mask = torch.zeros((bsz, 1, 1, s_len), dtype=dtype, device=dev).masked_fill(
                    ~valid_k.unsqueeze(1).unsqueeze(2), float("-inf")
                )
            rel_ctx = _compute_masked_relational_context(
                batch, use_anchor_fastpath=use_anchor_relational_fastpath
            )
        else:
            causal_mask, bidir_mask = batch.build_masks_on_device()
            rel_ctx = _compute_masked_relational_context(
                batch,
                causal_mask,
                bidir_mask,
                use_anchor_fastpath=use_anchor_relational_fastpath,
            )

        pos_clamped = batch.position_ids.clamp(0, self.max_seq_len - 1)
        step_clamped = batch.step_ids.clamp(0, self.max_steps - 1)

        pos_vec = self.pos_table[pos_clamped].to(dtype) * self.pos_scale.to(dtype)
        step_vec = self.step_table[step_clamped].to(dtype) * self.step_scale.to(dtype)
        base_emb = (
            self.tok_emb(batch.input_ids)
            + pos_vec
            + step_vec
            + self.scalar_proj(batch.step_scalars.to(dtype))
        )
        x = self.emb_drop(base_emb)

        causal_h = x
        for layer_idx, blk in enumerate(self.blocks):
            if layer_idx == self.n_causal_layers:
                x = x + self.rel_proj(rel_ctx.to(x.dtype))
            mask = causal_mask if layer_idx < self.n_causal_layers else bidir_mask
            if mask is not None and mask.dtype != torch.bool and mask.dtype != x.dtype:
                mask = mask.to(x.dtype)
            x = blk(x, mask, is_causal=False)
            if layer_idx + 1 == self.n_causal_layers:
                causal_h = x

        hidden = self.final_ln(x)  # (B, S, D)

        # Gather per-step hidden states + mask-gated relational/scalar highway
        b_idx = batch.proto_batch_idx.unsqueeze(1)
        s_start = batch.proto_step_start_pos
        s_op = torch.where(
            batch.proto_is_eos_slot == 1,
            s_start,
            (s_start + 1).clamp(max=hidden.shape[1] - 1),
        )
        s_anc = batch.proto_step_pos
        h_eos = hidden[batch.proto_batch_idx, batch.proto_eos_pos]  # (M, D)
        cand_h = (hidden[b_idx, s_start] + hidden[b_idx, s_op] + hidden[b_idx, s_anc]) * (1.0 / 3.0)
        cand_h = cand_h + self.slot_kind_emb(batch.proto_is_eos_slot)

        step_raw_f = torch.cat(
            [
                batch.step_scalars[b_idx, s_anc],
                rel_ctx[b_idx, s_anc],
                batch.proto_is_eos_slot.unsqueeze(-1).float(),
            ],
            dim=-1,
        ).to(hidden.dtype)  # (M, K, 22)

        real_mask_f = batch.proto_real_step_mask.unsqueeze(-1).to(hidden.dtype)
        denom = real_mask_f.sum(dim=1).clamp_min(1.0)
        mean_step_h = (cand_h * real_mask_f).sum(dim=1) / denom

        eos_expand = h_eos.unsqueeze(1).expand_as(cand_h)
        mean_expand = mean_step_h.unsqueeze(1).expand_as(cand_h)
        step_ctx_3d = torch.cat([cand_h, cand_h - mean_expand, eos_expand], dim=-1)
        step_ctx_low = self.step_ctx_bottleneck(step_ctx_3d)  # (M, K, 32)

        neg_inf = torch.tensor(-1e4, dtype=hidden.dtype, device=hidden.device)
        step_mask_3d = batch.proto_step_mask.unsqueeze(-1)
        max_ctx_h = torch.where(step_mask_3d, step_ctx_low, neg_inf).amax(dim=1)  # (M, 32)

        raw_max = torch.where(step_mask_3d, step_raw_f, neg_inf).amax(dim=1)  # (M, 22)
        all_denom = step_mask_3d.to(hidden.dtype).sum(dim=1).clamp_min(1.0)
        raw_mean = (step_raw_f * step_mask_3d.to(hidden.dtype)).sum(dim=1) / all_denom  # (M, 22)
        proto_raw_pair = torch.cat([raw_max, raw_mean], dim=-1)  # (M, 44)

        proto_ctx_low = self.proto_ctx_bottleneck(
            torch.cat([h_eos, mean_step_h, max_ctx_h], dim=-1)
        )  # (M, 32)
        cls_logits = self.cls_mlp(
            torch.cat([proto_ctx_low, proto_raw_pair], dim=-1)
        ) + self.cls_skip(proto_raw_pair)

        ptr_in = torch.cat([step_ctx_low, step_raw_f], dim=-1)  # (M, K, 54)
        ptr_raw = (self.ptr_mlp(ptr_in) + self.ptr_skip(step_raw_f)).squeeze(-1)
        loc_logits = ptr_raw.float().masked_fill(~batch.proto_step_mask, -1e9)
        ord_scores = self.ord_rank_head(ptr_in).squeeze(-1)

        lm_logits = self.lm_head(self.causal_ln(causal_h)[:, :-1, :]) if include_lm else None
        return {
            "cls_logits": cls_logits,
            "loc_logits": loc_logits,
            "ord_scores": ord_scores,
            "lm_logits": lm_logits,
        }


def compute_packed_losses(
    outputs: dict[str, Any],
    batch: PackedBatch,
    *,
    class_weights: Any | None = None,
    loc_weight: float = 0.65,
    lm_weight: float = 0.12,
    norm_mode: str = "protocol_norm",
) -> dict[str, Any]:
    """Compute joint classification + step-pointer localization + causal step-token LM loss."""
    cls_logits = outputs["cls_logits"].float()
    loc_logits = outputs["loc_logits"].float()
    lm_logits = outputs["lm_logits"].float()
    m_total = batch.num_protocols

    per_proto_cls = F.cross_entropy(
        cls_logits, batch.proto_labels, weight=class_weights, reduction="none"
    )

    per_proto_loc_raw = F.cross_entropy(loc_logits, batch.proto_step_targets, reduction="none")
    has_loc_f = batch.proto_has_step_target.float()
    per_proto_loc = per_proto_loc_raw * has_loc_f

    targets = batch.input_ids[:, 1:]
    bsz, s_minus_1, vocab_sz = lm_logits.shape
    token_nll = F.cross_entropy(
        lm_logits.reshape(bsz * s_minus_1, vocab_sz),
        targets.reshape(bsz * s_minus_1),
        reduction="none",
    ).view(bsz, s_minus_1)
    masked_nll = token_nll * batch.lm_valid_mask.float()

    proto_lm_sum = torch.zeros(m_total, dtype=torch.float32, device=cls_logits.device)
    proto_lm_cnt = torch.zeros(m_total, dtype=torch.float32, device=cls_logits.device)
    flat_pidx = batch.lm_proto_idx.reshape(-1)
    proto_lm_sum.scatter_add_(0, flat_pidx, masked_nll.reshape(-1))
    proto_lm_cnt.scatter_add_(0, flat_pidx, batch.lm_valid_mask.float().reshape(-1))
    per_proto_lm_mean = proto_lm_sum / proto_lm_cnt.clamp_min(1.0)

    canonical_per_proto = (
        F.cross_entropy(cls_logits, batch.proto_labels, reduction="none")
        + loc_weight * per_proto_loc
        + lm_weight * per_proto_lm_mean
    )
    canonical_loss_sum = canonical_per_proto.sum()

    if norm_mode == "tok_norm":
        tok_weights = batch.proto_token_lengths / batch.proto_token_lengths.sum().clamp_min(1.0)
        cls_loss = (per_proto_cls * tok_weights).sum()
        loc_denom = (batch.proto_token_lengths * has_loc_f).sum().clamp_min(1.0)
        loc_loss = (per_proto_loc * batch.proto_token_lengths).sum() / loc_denom
        lm_loss = masked_nll.sum() / batch.lm_valid_mask.float().sum().clamp_min(1.0)
        total_loss = cls_loss + loc_weight * loc_loss + lm_weight * lm_loss
    else:
        cls_loss = per_proto_cls.mean()
        loc_loss = per_proto_loc.sum() / has_loc_f.sum().clamp_min(1.0)
        lm_loss = per_proto_lm_mean.mean()
        total_loss = (
            per_proto_cls + loc_weight * per_proto_loc + lm_weight * per_proto_lm_mean
        ).mean()

    return {
        "loss": total_loss,
        "cls_loss": cls_loss.detach(),
        "loc_loss": loc_loss.detach(),
        "lm_loss": lm_loss.detach(),
        "canonical_loss_sum": canonical_loss_sum.detach(),
    }


# ---------------------------------------------------------------------------
# 5. Multi-Class & Localization Evaluation + GPU Training Loop
# ---------------------------------------------------------------------------


def compute_classification_and_localization_metrics(
    gold_records: Sequence[dict[str, Any]],
    pred_records: Sequence[dict[str, Any]],
    *,
    train_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute 7-way Balanced Accuracy, Macro-F1, Top-1 Step Localization, and ProcessBench."""
    core = evaluate_records(gold_records, pred_records, train_records=train_records)
    ed = core["error_detection"]

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()

    pure_loc_correct = 0
    pure_loc_total = 0

    by_id = {str(p.get("id")): p for p in pred_records}
    for gold in gold_records:
        if gold.get("task", "error_detection") != "error_detection":
            continue
        g_lbl = str(gold["label"])
        pred = by_id.get(str(gold.get("id")))
        p_lbl = (
            str(pred.get("label"))
            if pred is not None and pred.get("label") is not None
            else "clean"
        )
        support[g_lbl] += 1
        if p_lbl == g_lbl:
            tp[g_lbl] += 1
        else:
            fn[g_lbl] += 1
            fp[p_lbl] += 1

        g_idx = gold.get("step_index")
        if g_idx is not None:
            pure_loc_total += 1
            raw_loc = (
                pred.get("raw_step_index", pred.get("step_index")) if pred is not None else None
            )
            if raw_loc == g_idx:
                pure_loc_correct += 1

    recalls: list[float] = []
    f1s: list[float] = []
    per_class_f1: dict[str, float] = {}
    for lbl in VERIFIER_LABELS:
        if support[lbl] == 0:
            continue
        rec_c = tp[lbl] / support[lbl]
        prec_denom = tp[lbl] + fp[lbl]
        prec_c = (tp[lbl] / prec_denom) if prec_denom > 0 else 0.0
        f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        recalls.append(rec_c)
        f1s.append(f1_c)
        per_class_f1[lbl] = round(f1_c, 4)

    bal_7way = statistics.mean(recalls) if recalls else 0.0
    macro_f1 = statistics.mean(f1s) if f1s else 0.0
    pure_loc_acc = (pure_loc_correct / pure_loc_total) if pure_loc_total > 0 else 0.0

    return {
        "balanced_accuracy_7way": round(bal_7way, 4),
        "macro_f1_7way": round(macro_f1, 4),
        "accuracy_7way": round(float(ed["accuracy"]), 4),
        "processbench_balanced_accuracy": round(float(ed["balanced_accuracy"]), 4),
        "corrupted_step_top1_localization_acc": round(pure_loc_acc, 4),
        "joint_label_and_step_acc": round(float(ed["step_index_accuracy"]), 4),
        "ed_total": int(ed["total"]),
        "step_index_total": pure_loc_total,
        "per_class_f1": per_class_f1,
    }


def evaluate_neural_model(
    model: ProtocolSequenceTransformer,
    val_serialized: Sequence[SerializedProtocol],
    test_records: Sequence[dict[str, Any]],
    test_serialized: Sequence[SerializedProtocol],
    *,
    device: Any,
    pack_seq_len: int = 1024,
    train_records: Sequence[dict[str, Any]] | None = None,
    ordering_test_records: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Evaluate validation loss, held-out test metrics, and step-order constraint satisfaction."""
    _require_torch()
    model.eval()

    val_batches = build_epoch_batches(
        val_serialized, arm="length_bucketed_pad", batch_size=32, pack_seq_len=pack_seq_len, seed=0
    )
    val_loss_sum = 0.0
    val_proto_cnt = 0
    with torch.no_grad():
        for vb in val_batches:
            vb_dev = vb.to(device)
            out = model(vb_dev)
            losses = compute_packed_losses(out, vb_dev, norm_mode="protocol_norm")
            val_loss_sum += float(losses["canonical_loss_sum"].item())
            val_proto_cnt += vb.num_protocols
    val_loss = val_loss_sum / max(1, val_proto_cnt)

    test_batches = build_epoch_batches(
        test_serialized, arm="length_bucketed_pad", batch_size=32, pack_seq_len=pack_seq_len, seed=0
    )
    preds_by_id: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for tb in test_batches:
            tb_dev = tb.to(device)
            out = model(tb_dev, include_lm=False)
            pred_cls = out["cls_logits"].argmax(dim=-1).cpu().tolist()
            pred_loc = out["loc_logits"].argmax(dim=-1).cpu().tolist()
            for meta, c_idx, l_idx in zip(tb.metadata, pred_cls, pred_loc):
                lbl = VERIFIER_LABELS[int(c_idx)]
                s_idx: int | None = None if lbl == "clean" else int(l_idx)
                preds_by_id[meta.record_id] = {
                    "id": meta.record_id,
                    "task": "error_detection",
                    "protocol_id": meta.protocol_id,
                    "label": lbl,
                    "step_index": s_idx,
                    "raw_step_index": int(l_idx),
                }

    ordered_preds = [preds_by_id[str(r["id"])] for r in test_records]
    metrics = compute_classification_and_localization_metrics(
        test_records, ordered_preds, train_records=train_records
    )
    metrics["val_loss"] = round(val_loss, 4)

    if ordering_test_records:
        ord_ser = [
            serialize_protocol_record(r, max_seq_len=pack_seq_len) for r in ordering_test_records
        ]
        ord_batches = build_epoch_batches(
            ord_ser, arm="length_bucketed_pad", batch_size=32, pack_seq_len=pack_seq_len, seed=0
        )
        ord_preds_map: dict[str, dict[str, Any]] = {}
        with torch.inference_mode():
            for ob in ord_batches:
                ob_dev = ob.to(device)
                out = model(ob_dev, include_lm=False)
                scores = out["ord_scores"].cpu()
                for row_i, meta in enumerate(ob.metadata):
                    step_sc = scores[row_i, : meta.num_steps].tolist()
                    ranked = sorted(range(meta.num_steps), key=lambda idx: (step_sc[idx], idx))
                    ord_preds_map[meta.record_id] = {
                        "id": meta.record_id,
                        "task": "ordering",
                        "protocol_id": meta.protocol_id,
                        "pred_order": ranked,
                    }
        max_st = (pack_seq_len - 3) // TOKENS_PER_STEP
        ord_valid_gold = [r for r in ordering_test_records if len(r["shuffled_steps"]) <= max_st]
        if ord_valid_gold:
            ord_eval = evaluate_records(
                ord_valid_gold, [ord_preds_map[str(r["id"])] for r in ord_valid_gold]
            )["ordering"]
            metrics["ordering_pairwise_acc"] = round(float(ord_eval["pairwise_accuracy"]), 4)
            metrics["ordering_constraint_acc"] = round(float(ord_eval["constraint_accuracy"]), 4)

    return metrics


def _sync_device(device: Any) -> None:
    if torch is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


def train_and_evaluate_arm(
    *,
    arm: str,
    train_serialized: Sequence[SerializedProtocol],
    val_serialized: Sequence[SerializedProtocol],
    test_records: Sequence[dict[str, Any]],
    test_serialized: Sequence[SerializedProtocol],
    train_records: Sequence[dict[str, Any]] | None = None,
    ordering_test_records: Sequence[dict[str, Any]] = (),
    seed: int = 0,
    regime: str = "iso_epoch",
    epochs: int = 24,
    time_budget_s: float | None = None,
    batch_size: int = 16,
    pack_seq_len: int = 1024,
    d_model: int = 160,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 384,
    lr: float = 1.2e-3,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Train identical-init ``ProtocolSequenceTransformer`` for one arm and score ``test``."""
    _require_torch()
    if arm not in PACKING_ARMS:
        raise ValueError(f"Unsupported arm {arm!r}")
    if regime not in ("iso_epoch", "iso_wall_clock"):
        raise ValueError(f"Unsupported regime {regime!r}")

    device = torch.device(
        device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = ProtocolSequenceTransformer(
        vocab_size=len(DEFAULT_VOCAB),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_seq_len=pack_seq_len,
    ).to(device)

    counts = Counter(p.label_idx for p in train_serialized)
    mean_cnt = len(train_serialized) / max(1, len(counts))
    cls_w = torch.tensor(
        [(mean_cnt / max(1, counts.get(c, 1))) ** 0.85 for c in range(len(VERIFIER_LABELS))],
        dtype=torch.float32,
        device=device,
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.float32
    use_scaler = False
    if use_amp:
        cc_major, _ = torch.cuda.get_device_capability(device)
        if cc_major >= 8:
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            use_scaler = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_amp else None

    norm_mode = "tok_norm" if arm == "protocol_pack_tok_norm" else "protocol_norm"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    n_cached_shuffles = min(4, max(1, epochs))
    cached_epoch_batches = [
        build_epoch_batches(
            train_serialized,
            arm=arm,
            batch_size=batch_size,
            pack_seq_len=pack_seq_len,
            seed=seed * 1000 + shuf_i,
        )
        for shuf_i in range(n_cached_shuffles)
    ]
    ep0_batches = cached_epoch_batches[0]
    steps_per_epoch = max(1, len(ep0_batches))
    planned_total_steps = max(1, epochs * steps_per_epoch)

    if device.type == "cuda" and ep0_batches:
        model.train()
        wb = ep0_batches[0].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            w_out = model(wb)
            w_loss = compute_packed_losses(w_out, wb, class_weights=cls_w, norm_mode=norm_mode)[
                "loss"
            ]
        w_loss.backward()
        optimizer.zero_grad(set_to_none=True)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = ProtocolSequenceTransformer(
            vocab_size=len(DEFAULT_VOCAB),
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_seq_len=pack_seq_len,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        if scaler is not None:
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    total_real_tokens = 0
    total_alloc_tokens = 0
    total_protocols_processed = 0
    updates_completed = 0
    epochs_completed = 0.0

    model.train()
    _sync_device(device)
    t_start = time.perf_counter()

    ep_idx = 0
    stop_training = False
    max_epochs_cap = epochs if regime == "iso_epoch" else max(epochs * 6, 150)

    while ep_idx < max_epochs_cap and not stop_training:
        cur_batches = cached_epoch_batches[ep_idx % n_cached_shuffles]
        for b_pos, batch in enumerate(cur_batches):
            if regime == "iso_wall_clock" and time_budget_s is not None and updates_completed > 0:
                _sync_device(device)
                elapsed_now = time.perf_counter() - t_start
                if elapsed_now >= time_budget_s:
                    epochs_completed = ep_idx + (b_pos / max(1, len(cur_batches)))
                    stop_training = True
                    break

            if regime == "iso_wall_clock" and time_budget_s is not None and time_budget_s > 0:
                prog = min(1.0, (time.perf_counter() - t_start) / time_budget_s)
            else:
                prog = min(1.0, updates_completed / max(1, planned_total_steps))
            if prog < 0.08:
                cur_lr = lr * max(0.1, prog / 0.08)
            else:
                cos_p = (prog - 0.08) / 0.92
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * cos_p)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            batch_dev = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    outputs = model(batch_dev)
                    loss_dict = compute_packed_losses(
                        outputs, batch_dev, class_weights=cls_w, norm_mode=norm_mode
                    )
                    loss = loss_dict["loss"]
                assert scaler is not None
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                outputs = model(batch_dev)
                loss_dict = compute_packed_losses(
                    outputs, batch_dev, class_weights=cls_w, norm_mode=norm_mode
                )
                loss_dict["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_real_tokens += batch.real_tokens
            total_alloc_tokens += batch.allocated_tokens
            total_protocols_processed += batch.num_protocols
            updates_completed += 1

        if not stop_training:
            ep_idx += 1
            epochs_completed = float(ep_idx)

    _sync_device(device)
    train_gpu_seconds = max(1e-6, time.perf_counter() - t_start)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    eval_metrics = evaluate_neural_model(
        model,
        val_serialized,
        test_records,
        test_serialized,
        device=device,
        pack_seq_len=pack_seq_len,
        train_records=train_records,
        ordering_test_records=ordering_test_records,
    )

    pad_waste_pct = (
        100.0 * float(total_alloc_tokens - total_real_tokens) / max(1, total_alloc_tokens)
    )
    return {
        "arm": arm,
        "seed": seed,
        "regime": regime,
        "epochs_completed": round(epochs_completed, 2),
        "optimizer_updates": updates_completed,
        "train_gpu_seconds": round(train_gpu_seconds, 4),
        "protocols_per_sec": round(total_protocols_processed / train_gpu_seconds, 2),
        "real_tokens_per_sec": round(total_real_tokens / train_gpu_seconds, 1),
        "allocated_tokens_per_sec": round(total_alloc_tokens / train_gpu_seconds, 1),
        "padding_waste_pct": round(pad_waste_pct, 2),
        "peak_gpu_vram_mb": round(peak_vram_mb, 2),
        **eval_metrics,
    }


def aggregate_seed_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute ``mean +- std`` across multi-seed runs for one arm and regime."""
    keys = (
        "balanced_accuracy_7way",
        "macro_f1_7way",
        "accuracy_7way",
        "processbench_balanced_accuracy",
        "corrupted_step_top1_localization_acc",
        "joint_label_and_step_acc",
        "val_loss",
        "padding_waste_pct",
        "protocols_per_sec",
        "real_tokens_per_sec",
        "peak_gpu_vram_mb",
        "train_gpu_seconds",
        "epochs_completed",
        "optimizer_updates",
    )
    summary: dict[str, Any] = {"n_seeds": len(runs)}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r]
        if not vals:
            continue
        summary[f"{k}_mean"] = round(statistics.mean(vals), 4)
        summary[f"{k}_std"] = round(statistics.stdev(vals), 4) if len(vals) >= 2 else 0.0
    return summary


def evaluate_classical_baselines_on_suite(suite: SuiteDataset) -> dict[str, Any]:
    """Evaluate ``twinstep.baseline`` and ``twinstep.learned_verifier`` on the exact same suite."""
    rule_preds = [predict_record(r) for r in suite.test_records]
    rule_metrics = compute_classification_and_localization_metrics(
        suite.test_records, rule_preds, train_records=suite.train_records
    )

    learned = train_learned_verifier(suite.train_records, backend="stdlib", seed=0)
    learned_preds = [learned.predict_record(r) for r in suite.test_records]
    learned_metrics = compute_classification_and_localization_metrics(
        suite.test_records, learned_preds, train_records=suite.train_records
    )
    return {
        "stateless_rule_baseline": rule_metrics,
        "learned_graph_verifier_stdlib": learned_metrics,
        "open_catalog_governance": {
            k: {
                "spdx_license": v.spdx_license,
                "eval_only": v.eval_only,
                "training_allowed": v.training_allowed,
            }
            for k, v in OPEN_PROTOCOL_CATALOG.items()
        },
    }


def collate_single_protocols_fast(
    protos: Sequence[SerializedProtocol],
    *,
    arm: str = "dynamic_length_sorted",
    seq_width: int | None = None,
    pad_id: int = DEFAULT_VOCAB.pad_id,
) -> PackedBatch:
    """Zero-nested-list vectorized collator for single-protocol dynamic inference batches."""
    _require_torch()
    b_rows = len(protos)
    if b_rows == 0:
        raise ValueError("collate_single_protocols_fast requires at least one protocol")

    max_l = max(len(p.input_ids) for p in protos)
    s_len = max_l if seq_width is None else max(seq_width, max_l)

    in_buf = array("q", [pad_id]) * (b_rows * s_len)
    lens_list: list[int] = []
    num_steps_list: list[int] = []
    labels_list: list[int] = []
    step_targets_list: list[int] = []
    has_step_list: list[bool] = []

    anc_rows: list[int] = []
    anc_cols: list[int] = []
    anc_sw: list[int] = []
    anc_dw: list[int] = []
    anc_rg: list[int] = []
    anc_sc_buf = array("f")

    real_tokens = 0
    for r_idx, proto in enumerate(protos):
        plen = len(proto.input_ids)
        base = r_idx * s_len
        in_buf[base : base + plen] = array("q", proto.input_ids)
        lens_list.append(plen)
        num_steps_list.append(proto.num_steps)
        labels_list.append(proto.label_idx)
        step_targets_list.append(proto.step_target)
        has_step_list.append(proto.has_step_target)
        real_tokens += plen

        for k in range(proto.num_steps):
            apos = proto.step_anchor_positions[k]
            anc_rows.append(r_idx)
            anc_cols.append(apos)
            anc_sw.append(proto.token_src_wells[apos])
            anc_dw.append(proto.token_dst_wells[apos])
            anc_rg.append(proto.token_reags[apos])
            anc_sc_buf.extend(proto.step_scalars[apos])

    input_ids = torch.frombuffer(memoryview(in_buf), dtype=torch.int64).clone().view(b_rows, s_len)
    lens_t = torch.tensor(lens_list, dtype=torch.long)
    pos_grid = torch.arange(s_len, dtype=torch.long).unsqueeze(0).expand(b_rows, s_len)
    valid_tok = pos_grid < lens_t.unsqueeze(1)
    position_ids = torch.where(valid_tok, pos_grid, 0)
    step_ids = torch.where(
        valid_tok & (pos_grid >= 2),
        torch.div(pos_grid - 2, TOKENS_PER_STEP, rounding_mode="floor") + 1,
        0,
    )
    doc_ids = torch.where(
        valid_tok,
        torch.zeros((1, 1), dtype=torch.int16),
        torch.tensor(-1, dtype=torch.int16),
    )

    step_scalars = torch.zeros((b_rows, s_len, STEP_SCALAR_DIM), dtype=torch.float32)
    src_well_ids = torch.full((b_rows, s_len), -1, dtype=torch.int16)
    dst_well_ids = torch.full((b_rows, s_len), -1, dtype=torch.int16)
    reag_ids = torch.full((b_rows, s_len), -1, dtype=torch.int16)

    if anc_rows:
        ar_t = torch.tensor(anc_rows, dtype=torch.long)
        ac_t = torch.tensor(anc_cols, dtype=torch.long)
        step_scalars[ar_t, ac_t] = (
            torch.frombuffer(memoryview(anc_sc_buf), dtype=torch.float32)
            .clone()
            .view(-1, STEP_SCALAR_DIM)
        )
        src_well_ids[ar_t, ac_t] = torch.tensor(anc_sw, dtype=torch.int16)
        dst_well_ids[ar_t, ac_t] = torch.tensor(anc_dw, dtype=torch.int16)
        reag_ids[ar_t, ac_t] = torch.tensor(anc_rg, dtype=torch.int16)

    n_steps_t = torch.tensor(num_steps_list, dtype=torch.long)
    max_anchors = int(n_steps_t.max().item()) + 1
    k_grid = torch.arange(max_anchors, dtype=torch.long).unsqueeze(0).expand(b_rows, max_anchors)
    proto_real_step_mask = k_grid < n_steps_t.unsqueeze(1)
    proto_step_mask = k_grid <= n_steps_t.unsqueeze(1)
    is_eos = k_grid == n_steps_t.unsqueeze(1)
    proto_is_eos_slot = is_eos.long()
    eos_t = lens_t - 1

    proto_step_start_pos = torch.where(
        proto_real_step_mask,
        2 + TOKENS_PER_STEP * k_grid,
        torch.where(is_eos, eos_t.unsqueeze(1), 0),
    )
    proto_step_pos = torch.where(
        proto_real_step_mask,
        (1 + TOKENS_PER_STEP) + TOKENS_PER_STEP * k_grid,
        torch.where(is_eos, eos_t.unsqueeze(1), 0),
    )

    lm_valid_mask = (doc_ids[:, :-1] >= 0) & (doc_ids[:, 1:] >= 0)
    lm_proto_idx = torch.arange(b_rows, dtype=torch.long).unsqueeze(1).expand(b_rows, s_len - 1)

    return PackedBatch(
        arm=arm,
        input_ids=input_ids,
        position_ids=position_ids,
        step_ids=step_ids,
        step_scalars=step_scalars,
        src_well_ids=src_well_ids,
        dst_well_ids=dst_well_ids,
        reag_ids=reag_ids,
        doc_ids=doc_ids,
        proto_batch_idx=torch.arange(b_rows, dtype=torch.long),
        proto_eos_pos=eos_t,
        proto_step_start_pos=proto_step_start_pos,
        proto_step_pos=proto_step_pos,
        proto_step_mask=proto_step_mask,
        proto_real_step_mask=proto_real_step_mask,
        proto_is_eos_slot=proto_is_eos_slot,
        proto_labels=torch.tensor(labels_list, dtype=torch.long),
        proto_step_targets=torch.tensor(step_targets_list, dtype=torch.long),
        proto_has_step_target=torch.tensor(has_step_list, dtype=torch.bool),
        proto_token_lengths=lens_t.float(),
        lm_valid_mask=lm_valid_mask,
        lm_proto_idx=lm_proto_idx,
        real_tokens=real_tokens,
        allocated_tokens=b_rows * s_len,
        num_protocols=b_rows,
        metadata=list(protos),
    )


def build_dynamic_sorted_inference_batches(
    items: Sequence[SerializedProtocol],
    *,
    batch_size: int = 32,
    pack_seq_len: int = 1024,
    dynamic_length_sort: bool = True,
    pad_to_global: bool = False,
    pad_id: int = DEFAULT_VOCAB.pad_id,
) -> tuple[list[PackedBatch], list[int]]:
    """Build tight length-sorted dynamic mini-batches and return ``(batches, orig_indices)``."""
    if not items:
        return [], []

    indexed = list(enumerate(items))
    if dynamic_length_sort:
        indexed.sort(key=lambda pair: (len(pair[1].input_ids), pair[0]))

    orig_indices = [idx for idx, _ in indexed]
    ordered_protos = [proto for _, proto in indexed]

    batches: list[PackedBatch] = []
    arm_name = (
        "naive_global_pad"
        if pad_to_global
        else ("dynamic_length_sorted" if dynamic_length_sort else "naive_dynamic_pad")
    )
    for start in range(0, len(ordered_protos), batch_size):
        chunk = ordered_protos[start : start + batch_size]
        width = pack_seq_len if pad_to_global else max(len(p.input_ids) for p in chunk)
        batches.append(
            collate_single_protocols_fast(chunk, arm=arm_name, seq_width=width, pad_id=pad_id)
        )
    return batches, orig_indices


class ProtocolSequenceTransformerVerifier:
    """PyTorch 2.x Fused-SDPA Sequence Transformer Verifier with dynamic length-sorted inference.

    Combines ``F.scaled_dot_product_attention`` (FlashAttention / memory-efficient SDPA on GPU
    and AVX2 fused kernels on CPU), anchor-compressed ``O(B * A^2)`` relational attention
    features, LM-head inference pruning, and length-sorted dynamic mini-batching under
    ``torch.inference_mode()`` while guaranteeing zero train/test protocol leakage.
    """

    def __init__(
        self,
        model: ProtocolSequenceTransformer,
        *,
        vocab: ProtocolVocab = DEFAULT_VOCAB,
        train_protocol_ids: frozenset[str] = frozenset(),
        device: Any = "cpu",
        batch_size: int = 32,
        pack_seq_len: int = 1024,
        use_sdpa: bool = True,
        dynamic_length_sort: bool = True,
        use_inference_mode: bool = True,
        use_fast_masks: bool = True,
        use_anchor_relational_fastpath: bool = True,
    ) -> None:
        _require_torch()
        self.device = (
            torch.device(device)
            if isinstance(device, str)
            else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.model.set_use_sdpa(use_sdpa)
        self.vocab = vocab
        self.train_protocol_ids = frozenset(train_protocol_ids)
        self.batch_size = batch_size
        self.pack_seq_len = pack_seq_len
        self.use_sdpa = use_sdpa
        self.dynamic_length_sort = dynamic_length_sort
        self.use_inference_mode = use_inference_mode
        self.use_fast_masks = use_fast_masks
        self.use_anchor_relational_fastpath = use_anchor_relational_fastpath

    def predict_error_steps(
        self,
        raw_steps: Sequence[Step | dict[str, Any]],
        *,
        return_logits: bool = False,
    ) -> dict[str, Any]:
        """Predict ``label``, ``step_index``, and confidence for a single step sequence."""
        dummy_rec = {
            "id": "single:0",
            "protocol_id": "",
            "task": "error_detection",
            "corrupted_steps": list(raw_steps),
        }
        res = self.predict_records(
            [dummy_rec],
            enforce_zero_leakage=False,
            return_logits=return_logits,
        )[0]
        out: dict[str, Any] = {
            "label": res["label"],
            "step_index": res["step_index"],
            "raw_step_index": res["raw_step_index"],
            "confidence": res["confidence"],
        }
        if return_logits:
            out["cls_logits"] = res["cls_logits"]
            out["loc_logits"] = res["loc_logits"]
        return out

    def predict_record(
        self,
        record: dict[str, Any],
        *,
        enforce_zero_leakage: bool = True,
        return_logits: bool = False,
    ) -> dict[str, Any]:
        """Predict on a single ``error_detection`` or ``ordering`` record."""
        return self.predict_records(
            [record],
            enforce_zero_leakage=enforce_zero_leakage,
            return_logits=return_logits,
        )[0]

    def predict_records(
        self,
        records: Sequence[dict[str, Any]],
        *,
        batch_size: int | None = None,
        dynamic_length_sort: bool | None = None,
        pad_to_global: bool = False,
        use_sdpa: bool | None = None,
        use_inference_mode: bool | None = None,
        use_fast_masks: bool | None = None,
        use_anchor_relational_fastpath: bool | None = None,
        include_lm: bool = False,
        enforce_zero_leakage: bool = True,
        return_logits: bool = False,
    ) -> list[dict[str, Any]]:
        """Run length-sorted dynamic mini-batch neural verification over ``records``."""
        _require_torch()
        if not records:
            return []

        bsz = self.batch_size if batch_size is None else batch_size
        dyn_sort = self.dynamic_length_sort if dynamic_length_sort is None else dynamic_length_sort
        sdpa_flag = self.use_sdpa if use_sdpa is None else use_sdpa
        inf_mode = self.use_inference_mode if use_inference_mode is None else use_inference_mode
        fast_masks = self.use_fast_masks if use_fast_masks is None else use_fast_masks
        anc_fast = (
            self.use_anchor_relational_fastpath
            if use_anchor_relational_fastpath is None
            else use_anchor_relational_fastpath
        )

        if sdpa_flag != self.model.use_sdpa:
            self.model.set_use_sdpa(sdpa_flag)
        self.model.eval()

        ed_positions: list[int] = []
        ed_serialized: list[SerializedProtocol] = []
        ord_positions: list[int] = []
        ord_serialized: list[SerializedProtocol] = []
        results: list[dict[str, Any]] = [{}] * len(records)

        max_ord_steps = (self.pack_seq_len - 3) // TOKENS_PER_STEP

        for pos, record in enumerate(records):
            pid = str(record.get("protocol_id") or "")
            if enforce_zero_leakage and pid and pid in self.train_protocol_ids:
                raise ValueError(
                    f"Data leakage blocked: test record protocol_id {pid!r} "
                    "was seen in train split!"
                )
            if "ground_truth" in record and isinstance(record["ground_truth"], dict):
                gt = record["ground_truth"]
                task = str(record.get("task") or gt.get("task") or "error_detection")
            else:
                task = str(record.get("task", "error_detection"))

            if task == "ordering":
                if len(record["shuffled_steps"]) > max_ord_steps:
                    results[pos] = {
                        "id": record.get("id"),
                        "task": "ordering",
                        "protocol_id": record.get("protocol_id"),
                        "pred_order": predict_order(record["shuffled_steps"]),
                    }
                else:
                    ord_positions.append(pos)
                    ord_serialized.append(
                        serialize_protocol_record(
                            record, vocab=self.vocab, max_seq_len=self.pack_seq_len
                        )
                    )
            elif task == "error_detection":
                ed_positions.append(pos)
                ed_serialized.append(
                    serialize_protocol_record(
                        record, vocab=self.vocab, max_seq_len=self.pack_seq_len
                    )
                )
            elif task == "multi_error_detection":
                # The classifier head emits a single label, so multi-fault records
                # use the symbolic scan, as ``FastProtocolTwinVerifier.verify_batch`` does.
                mpred = verify_multi_errors_fast(record["corrupted_steps"])
                results[pos] = {
                    "id": record.get("id"),
                    "task": "multi_error_detection",
                    "protocol_id": record.get("protocol_id"),
                    "labels": mpred["labels"],
                    "step_indices": mpred["step_indices"],
                    "reasons": mpred["reasons"],
                }
            else:
                raise ValueError(f"unknown record task: {task!r}")

        ctx = torch.inference_mode() if inf_mode else torch.no_grad()
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.float32
        if use_amp:
            cc_major, _ = torch.cuda.get_device_capability(self.device)
            amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

        with ctx:
            if ed_serialized:
                if fast_masks:
                    ed_batches, ed_sort_idx = build_dynamic_sorted_inference_batches(
                        ed_serialized,
                        batch_size=bsz,
                        pack_seq_len=self.pack_seq_len,
                        dynamic_length_sort=dyn_sort,
                        pad_to_global=pad_to_global,
                        pad_id=self.vocab.pad_id,
                    )
                else:
                    # Legacy slow collation path for exact Before-squeeze benchmarking
                    indexed_ed = list(enumerate(ed_serialized))
                    if dyn_sort:
                        indexed_ed.sort(key=lambda pair: (len(pair[1].input_ids), pair[0]))
                    ed_sort_idx = [i for i, _ in indexed_ed]
                    ord_ed = [p for _, p in indexed_ed]
                    ed_batches = []
                    for st in range(0, len(ord_ed), bsz):
                        ch = ord_ed[st : st + bsz]
                        w = (
                            self.pack_seq_len
                            if pad_to_global
                            else max(len(p.input_ids) for p in ch)
                        )
                        ed_batches.append(
                            collate_bins_to_batch(
                                [[p] for p in ch],
                                arm="naive_global_pad" if pad_to_global else "naive_dynamic_pad",
                                seq_width=w,
                                pad_id=self.vocab.pad_id,
                            )
                        )

                flat_cursor = 0
                for batch in ed_batches:
                    b_dev = batch.to(self.device) if self.device.type != "cpu" else batch
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                            out = self.model(
                                b_dev,
                                include_lm=include_lm,
                                use_fast_masks=fast_masks,
                                use_anchor_relational_fastpath=anc_fast,
                            )
                    else:
                        out = self.model(
                            b_dev,
                            include_lm=include_lm,
                            use_fast_masks=fast_masks,
                            use_anchor_relational_fastpath=anc_fast,
                        )
                    cls_f = out["cls_logits"].float().cpu()
                    loc_f = out["loc_logits"].float().cpu()
                    probs_f = torch.softmax(cls_f, dim=-1)
                    conf_vals, pred_cls = probs_f.max(dim=-1)
                    pred_loc = loc_f.argmax(dim=-1)

                    cls_list = pred_cls.tolist()
                    conf_list = conf_vals.tolist()
                    loc_list = pred_loc.tolist()

                    for row_i, meta in enumerate(batch.metadata):
                        local_ed_idx = ed_sort_idx[flat_cursor + row_i]
                        orig_rec_pos = ed_positions[local_ed_idx]
                        orig_rec = records[orig_rec_pos]
                        c_idx = int(cls_list[row_i])
                        l_idx = int(loc_list[row_i])
                        lbl = VERIFIER_LABELS[c_idx]
                        s_idx: int | None = None if lbl == "clean" else l_idx
                        entry: dict[str, Any] = {
                            "id": orig_rec.get("id"),
                            "task": "error_detection",
                            "protocol_id": orig_rec.get("protocol_id"),
                            "label": lbl,
                            "step_index": s_idx,
                            "raw_step_index": l_idx,
                            "confidence": round(float(conf_list[row_i]), 4),
                        }
                        if return_logits:
                            entry["cls_logits"] = cls_f[row_i].tolist()
                            entry["loc_logits"] = loc_f[row_i, : meta.num_steps + 1].tolist()
                        results[orig_rec_pos] = entry
                    flat_cursor += len(batch.metadata)

            if ord_serialized:
                ord_batches, ord_sort_idx = build_dynamic_sorted_inference_batches(
                    ord_serialized,
                    batch_size=bsz,
                    pack_seq_len=self.pack_seq_len,
                    dynamic_length_sort=dyn_sort,
                    pad_to_global=pad_to_global,
                    pad_id=self.vocab.pad_id,
                )
                flat_cursor = 0
                for batch in ord_batches:
                    b_dev = batch.to(self.device) if self.device.type != "cpu" else batch
                    out = self.model(
                        b_dev,
                        include_lm=include_lm,
                        use_fast_masks=fast_masks,
                        use_anchor_relational_fastpath=anc_fast,
                    )
                    scores = out["ord_scores"].float().cpu()
                    for row_i, meta in enumerate(batch.metadata):
                        local_ord_idx = ord_sort_idx[flat_cursor + row_i]
                        orig_rec_pos = ord_positions[local_ord_idx]
                        orig_rec = records[orig_rec_pos]
                        step_sc = scores[row_i, : meta.num_steps].tolist()
                        ranked = sorted(
                            range(meta.num_steps), key=lambda idx: (step_sc[idx], idx)
                        )
                        results[orig_rec_pos] = {
                            "id": orig_rec.get("id"),
                            "task": "ordering",
                            "protocol_id": orig_rec.get("protocol_id"),
                            "pred_order": ranked,
                        }
                    flat_cursor += len(batch.metadata)

        if sdpa_flag != self.use_sdpa:
            self.model.set_use_sdpa(self.use_sdpa)
        return results

    def verify_batch(
        self,
        records: Sequence[dict[str, Any]],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Alias for ``predict_records`` matching ``FastProtocolTwinVerifier.verify_batch``."""
        return self.predict_records(records, **kwargs)


def train_neural_verifier(
    train_records: Sequence[dict[str, Any]],
    *,
    epochs: int = 16,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    pack_seq_len: int = 1024,
    d_model: int = 160,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 384,
    lr: float = 1.2e-3,
    seed: int = 0,
    device_str: str = "cpu",
    arm: str = "protocol_pack_protocol_norm",
) -> ProtocolSequenceTransformerVerifier:
    """Train a ``ProtocolSequenceTransformerVerifier`` strictly on ``train``-split records."""
    _require_torch()
    non_train = [r.get("protocol_id") for r in train_records if r.get("split") != "train"]
    if non_train:
        raise ValueError(
            "Refusing to train on records whose split is not 'train' "
            f"(found protocol_ids={non_train[:5]!r})"
        )

    ed_records = [
        r for r in train_records if str(r.get("task", "error_detection")) == "error_detection"
    ]
    if not ed_records:
        raise ValueError("train_neural_verifier requires at least one error_detection record")

    train_pids = frozenset(
        str(r["protocol_id"]) for r in ed_records if r.get("protocol_id") is not None
    )
    device = torch.device(
        device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_ser = [serialize_protocol_record(r, max_seq_len=pack_seq_len) for r in ed_records]
    model = ProtocolSequenceTransformer(
        vocab_size=len(DEFAULT_VOCAB),
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_seq_len=pack_seq_len,
        use_sdpa=True,
    ).to(device)

    counts = Counter(p.label_idx for p in train_ser)
    mean_cnt = len(train_ser) / max(1, len(counts))
    cls_w = torch.tensor(
        [(mean_cnt / max(1, counts.get(c, 1))) ** 0.85 for c in range(len(VERIFIER_LABELS))],
        dtype=torch.float32,
        device=device,
    )
    norm_mode = "tok_norm" if arm == "protocol_pack_tok_norm" else "protocol_norm"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    n_shuf = min(4, max(1, epochs))
    epoch_batches = [
        build_epoch_batches(
            train_ser,
            arm=arm,
            batch_size=batch_size,
            pack_seq_len=pack_seq_len,
            seed=seed * 1000 + i,
        )
        for i in range(n_shuf)
    ]
    total_steps = max(1, epochs * max(1, len(epoch_batches[0])))
    step_num = 0
    model.train()
    for ep in range(epochs):
        for batch in epoch_batches[ep % n_shuf]:
            prog = min(1.0, step_num / total_steps)
            cur_lr = (
                lr * max(0.1, prog / 0.08)
                if prog < 0.08
                else lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ((prog - 0.08) / 0.92))))
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            b_dev = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(b_dev, include_lm=True)
            loss = compute_packed_losses(out, b_dev, class_weights=cls_w, norm_mode=norm_mode)[
                "loss"
            ]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step_num += 1

    model.eval()
    return ProtocolSequenceTransformerVerifier(
        model,
        vocab=DEFAULT_VOCAB,
        train_protocol_ids=train_pids,
        device=device,
        batch_size=eval_batch_size,
        pack_seq_len=pack_seq_len,
        use_sdpa=True,
        dynamic_length_sort=True,
        use_inference_mode=True,
    )


__all__ = [
    "DEFAULT_VOCAB",
    "LABEL_TO_IDX",
    "MAX_STEP_MARKERS",
    "PACKING_ARMS",
    "PackedBatch",
    "ProtocolSequenceTransformer",
    "ProtocolSequenceTransformerVerifier",
    "ProtocolVocab",
    "STEP_SCALAR_DIM",
    "SerializedProtocol",
    "SuiteDataset",
    "TOKENS_PER_STEP",
    "VERIFIER_LABELS",
    "aggregate_seed_runs",
    "build_all_study_suites",
    "build_dynamic_sorted_inference_batches",
    "build_epoch_batches",
    "build_multistage_protocols",
    "collate_bins_to_batch",
    "collate_single_protocols_fast",
    "compute_classification_and_localization_metrics",
    "compute_packed_losses",
    "evaluate_classical_baselines_on_suite",
    "evaluate_neural_model",
    "greedy_concat_protocols",
    "load_open_protocol_corpora",
    "obfd_pack_protocols",
    "serialize_protocol_record",
    "serialize_protocol_steps",
    "train_and_evaluate_arm",
    "train_neural_verifier",
]
