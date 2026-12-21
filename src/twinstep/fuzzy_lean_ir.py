"""Lean 4 alpha-cut interval digital twin IR, trajectory inclusion checker, and .lean emitter.

Mirrors the machine-checked definitions and soundness theorems in ``lean/TwinStepLean.lean``
(Issue #53) using 100% pure Python 3.11+ standard library types (zero PyYAML/PyTorch runtime
dependencies):

- Exact fixed-point integer intervals (``IntervalInt``) and trapezoidal fuzzy quantities
  (``FuzzyVal``) over permille ``alpha in [0, 1000]``.
- Lifted digital-twin state transitions (``step_fuzzy_twin_at_alpha`` and
  ``rollout_fuzzy_twin_at_alpha``) covering ``transfer``, ``incubate``, ``mix``, ``seal``, and
  ``wash``.
- Concrete drifted realization simulator (``step_concrete_twin``) paired with runtime
  trajectory-enclosure verification mirroring ``concrete_step_enclosed_by_fuzzy_twin``.
- Dual Possibility (``Pi``) / Necessity (``N``) boundary-drift vulnerability classifier
  (``classify_twin_drift``) distinguishing ``robust_safe`` (``N = 1``),
  ``boundary_drift_vulnerable`` (``Pi = 1, N < 1``), and ``core_unsafe`` (``Pi = 0``).
- Transpilation of ``twinstep.schema.Protocol`` objects into native Lean 4 ``twin_protocol``
  DSL modules (``emit_twinstep_lean_module``).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from twinstep.schema import (
    IncubateStep,
    MixStep,
    Protocol,
    ReadStep,
    TransferStep,
    VolumeUnit,
    WashStep,
    canonical_location,
    canonical_plate,
)

TwinStepKind = Literal["transfer", "incubate", "mix", "seal", "wash"]
TwinDriftStatus = Literal["robust_safe", "boundary_drift_vulnerable", "core_unsafe"]

_EXTERNAL_PREFIXES = ("reservoir", "stock", "trough", "waste")


def _volume_to_nl(volume: float, unit: VolumeUnit) -> int:
    scale = 1_000_000.0 if unit == "mL" else 1_000.0
    return int(round(float(volume) * scale))


def twin_evap_interval(sealed: bool, evap_nl_per_hour: int, dur_iv: IntervalInt) -> IntervalInt:
    """Mirror ``TwinStepLean.twinEvapInterval`` outward-rounded evaporation loss (``nL``)."""
    if sealed or evap_nl_per_hour <= 0:
        return IntervalInt(0, 0)
    lo = (evap_nl_per_hour * max(0, dur_iv.lo)) // 3600
    hi = (evap_nl_per_hour * max(0, dur_iv.hi) + 3599) // 3600
    return IntervalInt(lo, hi)


def concrete_evap_loss_nl(sealed: bool, evap_nl_per_hour: int, dur_act_s: int) -> int:
    """Mirror ``TwinStepLean.concreteEvapLossNl`` concrete evaporation loss (``nL``)."""
    if sealed or evap_nl_per_hour <= 0:
        return 0
    return (evap_nl_per_hour * dur_act_s) // 3600


@dataclass(frozen=True, slots=True)
class IntervalInt:
    """Closed integer interval ``[lo, hi]`` matching ``TwinStepLean.Interval``."""

    lo: int
    hi: int

    def is_well_formed(self) -> bool:
        """Return ``True`` iff ``lo <= hi``."""
        return self.lo <= self.hi

    def contains(self, x: int) -> bool:
        """Return ``True`` iff ``lo <= x <= hi``."""
        return self.lo <= x <= self.hi

    def is_subset_of(self, other: IntervalInt) -> bool:
        """Return ``True`` iff ``self`` is a sub-interval of ``other``."""
        return other.lo <= self.lo and self.hi <= other.hi

    def add(self, other: IntervalInt) -> IntervalInt:
        """Exact interval sum ``[a.lo + b.lo, a.hi + b.hi]``."""
        return IntervalInt(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: IntervalInt) -> IntervalInt:
        """Exact interval difference ``[a.lo - b.hi, a.hi - b.lo]``."""
        return IntervalInt(self.lo - other.hi, self.hi - other.lo)


@dataclass(frozen=True, slots=True)
class FuzzyVal:
    """Trapezoidal fixed-point fuzzy quantity ``<supp_lo, core_lo, core_hi, supp_hi>``."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"

    def is_well_formed(self) -> bool:
        """Return ``True`` iff ``supp_lo <= core_lo <= core_hi <= supp_hi``."""
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    @classmethod
    def crisp(cls, value: int, label: str = "crisp") -> FuzzyVal:
        """Construct a point-valued trapezoidal quantity."""
        return cls(value, value, value, value, label=label)

    @classmethod
    def with_tol(cls, nominal: int, tol: int, label: str = "tol") -> FuzzyVal:
        """Construct a symmetric tolerance trapezoid ``<v - t, v, v, v + t>``."""
        t = max(0, tol)
        return cls(nominal - t, nominal, nominal, nominal + t, label=label)

    def core_interval(self) -> IntervalInt:
        """Return the ``1``-cut core ``[core_lo, core_hi]``."""
        return IntervalInt(self.core_lo, self.core_hi)

    def support_interval(self) -> IntervalInt:
        """Return the ``0``-cut support ``[supp_lo, supp_hi]``."""
        return IntervalInt(self.supp_lo, self.supp_hi)

    def defuzz_core(self) -> int:
        """Return the canonical core midpoint ``(core_lo + core_hi) // 2``."""
        return (self.core_lo + self.core_hi) // 2

    def alpha_cut(self, alpha_permille: int) -> IntervalInt:
        """Compute outward-rounded permille ``alpha``-cut matching ``FuzzyVal.alphaCut``."""
        if alpha_permille < 0:
            raise ValueError(f"alpha_permille must be >= 0, got {alpha_permille}")
        clamped = min(alpha_permille, 1000)
        lo = self.supp_lo + ((self.core_lo - self.supp_lo) * clamped) // 1000
        hi = self.supp_hi - ((self.supp_hi - self.core_hi) * clamped) // 1000
        return IntervalInt(lo, hi)

    def clamp_to_core(self) -> FuzzyVal:
        """Collapse ``0``-cut support tails onto ``[core_lo, core_hi]``."""
        return FuzzyVal(
            supp_lo=self.core_lo,
            core_lo=self.core_lo,
            core_hi=self.core_hi,
            supp_hi=self.core_hi,
            label=f"{self.label}[core]",
        )

    def to_lean_dsl(self) -> str:
        """Render as a ``twin_fqty`` expression inside ``twin_protocol``."""
        for tok, lex in TWIN_FUZZY_LEXICON.items():
            if (
                self.supp_lo == lex.supp_lo
                and self.core_lo == lex.core_lo
                and self.core_hi == lex.core_hi
                and self.supp_hi == lex.supp_hi
                and self.label == lex.label
            ):
                return tok
        if self.supp_lo == self.core_lo == self.core_hi == self.supp_hi:
            return f"crisp({self.core_lo})"
        if (
            self.core_lo == self.core_hi
            and (self.core_lo - self.supp_lo) == (self.supp_hi - self.core_hi)
            and self.label == "tol"
        ):
            tol = self.core_lo - self.supp_lo
            return f"tol({self.core_lo} +- {tol})"
        safe_lbl = self.label.replace("\\", "\\\\").replace('"', '\\"')
        return (
            f'trap({self.supp_lo}, {self.core_lo}, {self.core_hi}, {self.supp_hi}; "{safe_lbl}")'
        )


TWIN_FUZZY_LEXICON: dict[str, FuzzyVal] = {
    "~roomTemp": FuzzyVal(180, 210, 240, 270, label="~roomTemp"),
    "~coldRoom": FuzzyVal(20, 35, 50, 80, label="~coldRoom"),
    "~onIce": FuzzyVal(0, 0, 20, 40, label="~onIce"),
    "~body37C": FuzzyVal(365, 368, 372, 375, label="~body37C"),
    "~overnight": FuzzyVal(28_800, 43_200, 50_400, 64_800, label="~overnight"),
    # Aligned with auto-lab catalog/fuzzy_lexicon_v1.json (was (15, 30, 60, 120)).
    "~briefly": FuzzyVal(10, 20, 45, 90, label="~brieflyWash"),
    "~brieflyWash": FuzzyVal(10, 20, 45, 90, label="~brieflyWash"),
    "~brieflyDry": FuzzyVal(180, 600, 900, 1200, label="~brieflyDry"),
    "~brieflySpin": FuzzyVal(2, 5, 10, 15, label="~brieflySpin"),
    "~quickly": FuzzyVal(0, 5, 15, 30, label="~quickly"),
    "~warm": FuzzyVal(300, 350, 420, 500, label="~warm"),
    "~gently": FuzzyVal(40, 80, 160, 240, label="~gently"),
    "~vigorously": FuzzyVal(800, 1200, 1800, 2500, label="~vigorously"),
}


@dataclass(frozen=True, slots=True)
class FuzzyTwinWellSpec:
    """Initial well state and physical geometry for ``FuzzyTwinIR`` (``nL`` and ``s^-1``)."""

    well_id: int
    name: str
    init_vol_nl: int
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool = False
    max_shear_s_inv: int = 3000


@dataclass(frozen=True, slots=True)
class FuzzyTwinWellState:
    """Abstract ``alpha``-cut digital-twin well state."""

    vol_nl: IntervalInt
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool
    max_shear_s_inv: int


@dataclass(frozen=True, slots=True)
class FuzzyTwinStep:
    """Lifted digital-twin operation matching ``TwinStepLean.FuzzyTwinStep``."""

    op: TwinStepKind
    src: int = 0
    dst: int = 0
    well_id: int = 0
    vol_nl: FuzzyVal = FuzzyVal(0, 0, 0, 0)
    pip_tol_nl: int = 0
    temp_deci_c: FuzzyVal = FuzzyVal(0, 0, 0, 0)
    dur_s: FuzzyVal = FuzzyVal(0, 0, 0, 0)
    evap_nl_per_hour: int = 1500
    shear_s_inv: FuzzyVal = TWIN_FUZZY_LEXICON["~gently"]
    cycles: int = 5
    residual_nl: FuzzyVal = FuzzyVal(0, 0, 0, 0)

    @classmethod
    def transfer(
        cls, src: int, dst: int, vol_nl: FuzzyVal, *, pip_tol_nl: int = 0
    ) -> FuzzyTwinStep:
        """Create a fuzzy ``transfer`` twin step."""
        return cls(op="transfer", src=src, dst=dst, vol_nl=vol_nl, pip_tol_nl=pip_tol_nl)

    @classmethod
    def incubate(
        cls,
        well_id: int,
        temp_deci_c: FuzzyVal,
        dur_s: FuzzyVal,
        *,
        evap_nl_per_hour: int = 1500,
    ) -> FuzzyTwinStep:
        """Create a fuzzy ``incubate`` twin step."""
        return cls(
            op="incubate",
            well_id=well_id,
            temp_deci_c=temp_deci_c,
            dur_s=dur_s,
            evap_nl_per_hour=evap_nl_per_hour,
        )

    @classmethod
    def mix(
        cls,
        well_id: int,
        vol_nl: FuzzyVal,
        *,
        shear_s_inv: FuzzyVal | None = None,
        cycles: int = 5,
    ) -> FuzzyTwinStep:
        """Create a fuzzy ``mix`` twin step."""
        return cls(
            op="mix",
            well_id=well_id,
            vol_nl=vol_nl,
            shear_s_inv=shear_s_inv or TWIN_FUZZY_LEXICON["~gently"],
            cycles=cycles,
        )

    @classmethod
    def seal(cls, well_id: int) -> FuzzyTwinStep:
        """Create a ``seal`` twin step."""
        return cls(op="seal", well_id=well_id)

    @classmethod
    def wash(cls, well_id: int, residual_nl: FuzzyVal) -> FuzzyTwinStep:
        """Create a fuzzy ``wash`` twin step leaving ``residual_nl`` in ``well_id``."""
        return cls(op="wash", well_id=well_id, residual_nl=residual_nl)

    def narrow_to_core(self) -> FuzzyTwinStep:
        """Clamp fuzzy trapezoids to their ``1``-cut core while retaining ``pip_tol_nl``."""
        if self.op == "transfer":
            return FuzzyTwinStep.transfer(
                self.src, self.dst, self.vol_nl.clamp_to_core(), pip_tol_nl=self.pip_tol_nl
            )
        if self.op == "incubate":
            return FuzzyTwinStep.incubate(
                self.well_id,
                self.temp_deci_c.clamp_to_core(),
                self.dur_s.clamp_to_core(),
                evap_nl_per_hour=self.evap_nl_per_hour,
            )
        if self.op == "mix":
            return FuzzyTwinStep.mix(
                self.well_id,
                self.vol_nl.clamp_to_core(),
                shear_s_inv=self.shear_s_inv.clamp_to_core(),
                cycles=self.cycles,
            )
        if self.op == "seal":
            return self
        return FuzzyTwinStep.wash(self.well_id, self.residual_nl.clamp_to_core())

    def to_lean_dsl(self) -> str:
        """Render as a ``twin_fstep`` clause inside ``twin_protocol``."""
        if self.op == "transfer":
            return (
                f"twin_xfer {self.src} -> {self.dst} vol {self.vol_nl.to_lean_dsl()} "
                f"pipTol {self.pip_tol_nl}"
            )
        if self.op == "incubate":
            return (
                f"twin_incubate {self.well_id} at {self.temp_deci_c.to_lean_dsl()} "
                f"for {self.dur_s.to_lean_dsl()} evap {self.evap_nl_per_hour}"
            )
        if self.op == "mix":
            return (
                f"twin_mix {self.well_id} vol {self.vol_nl.to_lean_dsl()} "
                f"shear {self.shear_s_inv.to_lean_dsl()} cycles {self.cycles}"
            )
        if self.op == "seal":
            return f"twin_seal {self.well_id}"
        return f"twin_wash {self.well_id} residual {self.residual_nl.to_lean_dsl()}"


@dataclass(frozen=True, slots=True)
class FuzzyTwinProgram:
    """Complete protocol digital-twin program over ``FuzzyTwinStep``."""

    name: str
    wells: tuple[FuzzyTwinWellSpec, ...]
    steps: tuple[FuzzyTwinStep, ...]


@dataclass(frozen=True, slots=True)
class ConcreteTwinRealization:
    """Concrete physical realization of one ``FuzzyTwinStep`` subject to execution drift."""

    op: TwinStepKind
    src: int = 0
    dst: int = 0
    well_id: int = 0
    v_nom_nl: int = 0
    delta_pip_nl: int = 0
    temp_act_deci_c: int = 0
    dur_act_s: int = 0
    vol_act_nl: int = 0
    shear_act_s_inv: int = 0
    res_act_nl: int = 0


@dataclass(frozen=True, slots=True)
class TwinDriftReport:
    """Output of ``classify_twin_drift`` dual ``Pi / N`` drift-vulnerability analysis."""

    status: TwinDriftStatus
    diagnostic: str = ""
    support_state: dict[int, FuzzyTwinWellState] | None = None
    core_narrowed_state: dict[int, FuzzyTwinWellState] | None = None


def step_fuzzy_twin_at_alpha(
    alpha_permille: int,
    state: dict[int, FuzzyTwinWellState],
    step: FuzzyTwinStep,
) -> tuple[dict[int, FuzzyTwinWellState] | None, str | None]:
    """Execute one abstract ``alpha``-cut twin step matching ``stepFuzzyTwinAtAlpha``."""
    next_st = dict(state)
    if step.op == "transfer":
        if not step.vol_nl.is_well_formed():
            return None, f"malformed fuzzy trapezoid on transfer({step.src}->{step.dst})"
        if step.src == step.dst:
            return None, f"self-transfer disallowed on well {step.src}"
        ws_src = next_st.get(step.src)
        ws_dst = next_st.get(step.dst)
        if ws_src is None:
            return None, f"undeclared source well {step.src}"
        if ws_dst is None:
            return None, f"undeclared dest well {step.dst}"
        if ws_src.sealed or ws_dst.sealed:
            return None, f"cannot transfer across sealed well ({step.src}->{step.dst})"
        tol = max(0, step.pip_tol_nl)
        base_iv = step.vol_nl.alpha_cut(alpha_permille)
        eff_iv = IntervalInt(base_iv.lo - tol, base_iv.hi + tol)
        new_src = ws_src.vol_nl.sub(eff_iv)
        new_dst = ws_dst.vol_nl.add(eff_iv)
        if eff_iv.lo <= 0:
            return None, f"non-positive transfer lower bound {eff_iv.lo} nL ({step.vol_nl.label})"
        if new_src.lo < ws_src.dead_vol_nl:
            return (
                None,
                f"source well {step.src} dead-volume underflow at alpha={alpha_permille} permille: "
                f"min {new_src.lo} nL < deadVol {ws_src.dead_vol_nl} nL",
            )
        if new_dst.hi > ws_dst.cap_vol_nl:
            return (
                None,
                f"dest well {step.dst} capacity overflow at alpha={alpha_permille} permille: "
                f"max {new_dst.hi} nL > cap {ws_dst.cap_vol_nl} nL",
            )
        next_st[step.src] = FuzzyTwinWellState(
            new_src, ws_src.dead_vol_nl, ws_src.cap_vol_nl, ws_src.sealed, ws_src.max_shear_s_inv
        )
        next_st[step.dst] = FuzzyTwinWellState(
            new_dst, ws_dst.dead_vol_nl, ws_dst.cap_vol_nl, ws_dst.sealed, ws_dst.max_shear_s_inv
        )
        return next_st, None

    if step.op == "incubate":
        if not (step.temp_deci_c.is_well_formed() and step.dur_s.is_well_formed()):
            return None, f"malformed fuzzy trapezoid on incubate(well={step.well_id})"
        ws = next_st.get(step.well_id)
        if ws is None:
            return None, f"undeclared well {step.well_id}"
        temp_iv = step.temp_deci_c.alpha_cut(alpha_permille)
        dur_iv = step.dur_s.alpha_cut(alpha_permille)
        if dur_iv.lo < 0:
            return None, f"negative incubation duration {dur_iv.lo}s on well {step.well_id}"
        if temp_iv.hi >= 800 and not ws.sealed:
            return (
                None,
                f"high-temperature incubation ({temp_iv.hi} deci-C >= 80.0 C) "
                f"requires sealed well {step.well_id}",
            )
        evap_iv = twin_evap_interval(ws.sealed, step.evap_nl_per_hour, dur_iv)
        new_vol = ws.vol_nl.sub(evap_iv)
        if new_vol.lo < ws.dead_vol_nl:
            return (
                None,
                f"evaporation underflow on well {step.well_id} at alpha={alpha_permille} permille "
                f"({step.dur_s.label}): min {new_vol.lo} nL < deadVol {ws.dead_vol_nl} nL",
            )
        if new_vol.hi > ws.cap_vol_nl:
            return (
                None,
                f"post-incubation volume {new_vol.hi} nL exceeds capacity {ws.cap_vol_nl} nL",
            )
        next_st[step.well_id] = FuzzyTwinWellState(
            new_vol, ws.dead_vol_nl, ws.cap_vol_nl, ws.sealed, ws.max_shear_s_inv
        )
        return next_st, None

    if step.op == "mix":
        if not (step.vol_nl.is_well_formed() and step.shear_s_inv.is_well_formed()):
            return None, f"malformed fuzzy trapezoid on mix(well={step.well_id})"
        ws = next_st.get(step.well_id)
        if ws is None:
            return None, f"undeclared well {step.well_id}"
        if ws.sealed:
            return None, f"cannot mix sealed well {step.well_id}"
        vol_iv = step.vol_nl.alpha_cut(alpha_permille)
        shear_iv = step.shear_s_inv.alpha_cut(alpha_permille)
        if step.cycles < 1:
            return None, f"mix cycles {step.cycles} < 1 on well {step.well_id}"
        if vol_iv.lo <= 0 or vol_iv.hi > ws.vol_nl.lo:
            return (
                None,
                f"mix volume {vol_iv.lo}..{vol_iv.hi} nL invalid for well {step.well_id} "
                f"min liquid {ws.vol_nl.lo} nL",
            )
        if shear_iv.hi > ws.max_shear_s_inv:
            return (
                None,
                f"mix shear {shear_iv.hi} s^-1 exceeds limit {ws.max_shear_s_inv} s^-1 "
                f"on well {step.well_id}",
            )
        return next_st, None

    if step.op == "seal":
        ws = next_st.get(step.well_id)
        if ws is None:
            return None, f"undeclared well {step.well_id}"
        next_st[step.well_id] = FuzzyTwinWellState(
            ws.vol_nl, ws.dead_vol_nl, ws.cap_vol_nl, True, ws.max_shear_s_inv
        )
        return next_st, None

    if not step.residual_nl.is_well_formed():
        return None, f"malformed fuzzy trapezoid on wash(well={step.well_id})"
    ws = next_st.get(step.well_id)
    if ws is None:
        return None, f"undeclared well {step.well_id}"
    if ws.sealed:
        return None, f"cannot wash sealed well {step.well_id}"
    res_iv = step.residual_nl.alpha_cut(alpha_permille)
    if res_iv.lo < ws.dead_vol_nl:
        return (
            None,
            f"wash residual {res_iv.lo} nL below dead volume {ws.dead_vol_nl} nL "
            f"on well {step.well_id}",
        )
    if res_iv.hi > ws.cap_vol_nl:
        return (
            None,
            f"wash residual {res_iv.hi} nL exceeds capacity {ws.cap_vol_nl} nL "
            f"on well {step.well_id}",
        )
    next_st[step.well_id] = FuzzyTwinWellState(
        res_iv, ws.dead_vol_nl, ws.cap_vol_nl, ws.sealed, ws.max_shear_s_inv
    )
    return next_st, None


def rollout_fuzzy_twin_at_alpha(
    alpha_permille: int, prog: FuzzyTwinProgram
) -> tuple[dict[int, FuzzyTwinWellState] | None, str | None]:
    """Roll out an entire ``FuzzyTwinProgram`` at confidence ``alpha_permille``."""
    state: dict[int, FuzzyTwinWellState] = {}
    for w in prog.wells:
        if not (
            0 <= w.dead_vol_nl <= w.cap_vol_nl
            and 0 <= w.init_vol_nl <= w.cap_vol_nl
        ):
            return None, f"invalid initial well bounds on {w.name}"
        state[w.well_id] = FuzzyTwinWellState(
            vol_nl=IntervalInt(w.init_vol_nl, w.init_vol_nl),
            dead_vol_nl=w.dead_vol_nl,
            cap_vol_nl=w.cap_vol_nl,
            sealed=w.sealed,
            max_shear_s_inv=w.max_shear_s_inv,
        )
    for step in prog.steps:
        next_st, err = step_fuzzy_twin_at_alpha(alpha_permille, state, step)
        if err is not None or next_st is None:
            return None, err
        state = next_st
    return state, None


def realization_within_alpha_cut(
    alpha_permille: int, real: ConcreteTwinRealization, step: FuzzyTwinStep
) -> bool:
    """Mirror ``TwinStepLean.RealizationWithinAlphaCut``."""
    if real.op != step.op:
        return False
    if step.op == "transfer":
        return (
            real.src == step.src
            and real.dst == step.dst
            and step.pip_tol_nl >= 0
            and step.vol_nl.alpha_cut(alpha_permille).contains(real.v_nom_nl)
            and -step.pip_tol_nl <= real.delta_pip_nl <= step.pip_tol_nl
        )
    if step.op == "incubate":
        return (
            real.well_id == step.well_id
            and step.temp_deci_c.alpha_cut(alpha_permille).contains(real.temp_act_deci_c)
            and real.dur_act_s >= 0
            and step.dur_s.alpha_cut(alpha_permille).contains(real.dur_act_s)
        )
    if step.op == "mix":
        return (
            real.well_id == step.well_id
            and step.vol_nl.alpha_cut(alpha_permille).contains(real.vol_act_nl)
            and step.shear_s_inv.alpha_cut(alpha_permille).contains(real.shear_act_s_inv)
        )
    if step.op == "seal":
        return real.well_id == step.well_id
    return (
        real.well_id == step.well_id
        and step.residual_nl.alpha_cut(alpha_permille).contains(real.res_act_nl)
    )


def step_concrete_twin(
    abs_pre: dict[int, FuzzyTwinWellState],
    step: FuzzyTwinStep,
    real: ConcreteTwinRealization,
    concrete_vols: dict[int, int],
) -> dict[int, int]:
    """Mirror ``TwinStepLean.stepConcreteTwin`` on a concrete deck volume map."""
    out = dict(concrete_vols)
    if step.op == "transfer" and real.op == "transfer":
        v_act = real.v_nom_nl + real.delta_pip_nl
        out[real.src] = out[real.src] - v_act
        out[real.dst] = out[real.dst] + v_act
        return out
    if step.op == "incubate" and real.op == "incubate":
        ws = abs_pre.get(real.well_id)
        is_sealed = ws.sealed if ws is not None else False
        loss = concrete_evap_loss_nl(is_sealed, step.evap_nl_per_hour, real.dur_act_s)
        out[real.well_id] = out[real.well_id] - loss
        return out
    if step.op == "wash" and real.op == "wash":
        out[real.well_id] = real.res_act_nl
        return out
    return out


def twin_envelope_encloses(
    abs_state: dict[int, FuzzyTwinWellState], concrete_vols: dict[int, int]
) -> bool:
    """Mirror ``TwinStepLean.TwinEnvelopeEncloses``."""
    for wid, ws in abs_state.items():
        c_vol = concrete_vols[wid]
        if not (ws.vol_nl.contains(c_vol) and c_vol <= ws.cap_vol_nl):
            return False
    return True


def narrow_twin_program_to_core(prog: FuzzyTwinProgram) -> FuzzyTwinProgram:
    """Mirror ``TwinStepLean.narrowTwinProgramToCore``."""
    return FuzzyTwinProgram(
        name=f"{prog.name} [Core-Narrowed]",
        wells=prog.wells,
        steps=tuple(s.narrow_to_core() for s in prog.steps),
    )


def classify_twin_drift(prog: FuzzyTwinProgram) -> TwinDriftReport:
    """Classify ``prog`` under dual ``Pi / N`` logic matching ``classifyTwinDrift``."""
    st0, err0 = rollout_fuzzy_twin_at_alpha(0, prog)
    if err0 is None and st0 is not None:
        return TwinDriftReport(status="robust_safe", support_state=st0)
    narrowed = narrow_twin_program_to_core(prog)
    st_core, err_core = rollout_fuzzy_twin_at_alpha(0, narrowed)
    if err_core is None and st_core is not None:
        return TwinDriftReport(
            status="boundary_drift_vulnerable",
            diagnostic=err0 or "0-cut support drift failure",
            core_narrowed_state=st_core,
        )
    return TwinDriftReport(
        status="core_unsafe",
        diagnostic=err_core or err0 or "1-cut core failure",
    )


def _is_external_location(canonical_loc: str) -> bool:
    prefix = canonical_loc.split(":", 1)[0]
    return prefix in _EXTERNAL_PREFIXES


def _fuzzy_temp_from_celsius(temp_c: float) -> FuzzyVal:
    if 20.0 <= temp_c <= 25.0:
        return TWIN_FUZZY_LEXICON["~roomTemp"]
    if 36.5 <= temp_c <= 37.5:
        return TWIN_FUZZY_LEXICON["~body37C"]
    deci = int(round(temp_c * 10.0))
    return FuzzyVal.with_tol(deci, 5, label="tol")


def _fuzzy_duration_from_seconds(dur_s: int) -> FuzzyVal:
    if 36_000 <= dur_s <= 57_600:
        return TWIN_FUZZY_LEXICON["~overnight"]
    tol = max(1, int(round(dur_s * 0.05)))
    return FuzzyVal.with_tol(dur_s, tol, label="tol")


def protocol_to_fuzzy_twin_ir(
    protocol: Protocol,
    *,
    rel_pipette_tol: float = 0.015,
    plate_well_cap_ul: float = 360.0,
    plate_dead_vol_ul: float = 10.0,
    external_init_ul: float = 5000.0,
    evap_nl_per_hour: int = 1500,
) -> FuzzyTwinProgram:
    """Lift a ``twinstep.schema.Protocol`` into a ``FuzzyTwinProgram``."""
    well_id_by_loc: dict[str, int] = {}
    wells_by_plate: dict[str, list[int]] = {}
    well_specs: list[FuzzyTwinWellSpec] = []

    cap_plate_nl = _volume_to_nl(plate_well_cap_ul, "uL")
    dead_plate_nl = _volume_to_nl(plate_dead_vol_ul, "uL")
    ext_init_nl = _volume_to_nl(external_init_ul, "uL")

    def ensure_loc(raw_loc: str, default_plate: str = "plate1") -> int:
        loc = canonical_location(raw_loc, default_plate=default_plate)
        existing = well_id_by_loc.get(loc)
        if existing is not None:
            return existing
        wid = len(well_specs)
        well_id_by_loc[loc] = wid
        if _is_external_location(loc):
            well_specs.append(
                FuzzyTwinWellSpec(
                    well_id=wid,
                    name=loc,
                    init_vol_nl=ext_init_nl,
                    dead_vol_nl=dead_plate_nl,
                    cap_vol_nl=ext_init_nl * 4,
                )
            )
        else:
            plate_name = loc.split(":", 1)[0] if ":" in loc else canonical_plate(default_plate)
            wells_by_plate.setdefault(plate_name, []).append(wid)
            well_specs.append(
                FuzzyTwinWellSpec(
                    well_id=wid,
                    name=loc,
                    init_vol_nl=0,
                    dead_vol_nl=dead_plate_nl,
                    cap_vol_nl=cap_plate_nl,
                )
            )
        return wid

    fuzzy_steps: list[FuzzyTwinStep] = []
    for step in protocol.steps:
        if isinstance(step, TransferStep):
            s_id = ensure_loc(step.source)
            d_id = ensure_loc(step.dest)
            vol_nl = _volume_to_nl(step.volume, step.unit)
            tol_nl = max(0, int(round(vol_nl * rel_pipette_tol)))
            fuzzy_steps.append(
                FuzzyTwinStep.transfer(
                    s_id, d_id, FuzzyVal.crisp(vol_nl), pip_tol_nl=tol_nl
                )
            )
        elif isinstance(step, MixStep):
            w_id = ensure_loc(step.well)
            vol_nl = _volume_to_nl(step.volume, step.unit)
            fuzzy_steps.append(
                FuzzyTwinStep.mix(
                    w_id,
                    FuzzyVal.crisp(vol_nl),
                    shear_s_inv=TWIN_FUZZY_LEXICON["~gently"],
                    cycles=step.cycles,
                )
            )
        elif isinstance(step, IncubateStep):
            plate_key = canonical_plate(step.plate) if step.plate is not None else "plate1"
            targets = list(wells_by_plate.get(plate_key, ()))
            if not targets:
                targets = [ensure_loc(f"{plate_key}:A1", default_plate=plate_key)]
            dur_sec = int(
                round(step.time * 60.0 if step.time_unit == "min" else step.time)
            )
            temp_q = _fuzzy_temp_from_celsius(step.temperature)
            dur_q = _fuzzy_duration_from_seconds(max(1, dur_sec))
            for wid in targets:
                if step.temperature >= 80.0:
                    fuzzy_steps.append(FuzzyTwinStep.seal(wid))
                fuzzy_steps.append(
                    FuzzyTwinStep.incubate(
                        wid, temp_q, dur_q, evap_nl_per_hour=evap_nl_per_hour
                    )
                )
        elif isinstance(step, WashStep):
            if step.well is not None:
                default_pl = step.plate if step.plate is not None else "plate1"
                targets = [ensure_loc(step.well, default_plate=default_pl)]
            else:
                plate_key = canonical_plate(step.plate or "plate1")
                targets = list(wells_by_plate.get(plate_key, ()))
                if not targets:
                    targets = [ensure_loc(f"{plate_key}:A1", default_plate=plate_key)]
            res_q = FuzzyVal.with_tol(dead_plate_nl + 5_000, 2_000, label="tol")
            for wid in targets:
                fuzzy_steps.append(FuzzyTwinStep.wash(wid, res_q))
        elif isinstance(step, ReadStep):
            # Non-destructive optical readout leaves volume intervals invariant.
            plate_key = canonical_plate(step.plate)
            if not wells_by_plate.get(plate_key):
                ensure_loc(f"{plate_key}:A1", default_plate=plate_key)

    return FuzzyTwinProgram(
        name=protocol.protocol_id,
        wells=tuple(well_specs),
        steps=tuple(fuzzy_steps),
    )


def _sanitize_lean_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"twin_{cleaned}"
    return cleaned


def emit_twinstep_lean_module(
    prog: FuzzyTwinProgram,
    *,
    def_name: str | None = None,
    include_guard: bool = True,
) -> str:
    """Emit a standalone Lean 4 module authoring ``prog`` with ``twin_protocol``."""
    ident = _sanitize_lean_ident(def_name or prog.name)
    safe_name = prog.name.replace("\\", "\\\\").replace('"', '\\"')

    well_lines: list[str] = []
    for w in prog.wells:
        w_name = w.name.replace("\\", "\\\\").replace('"', '\\"')
        sealed_lit = "true" if w.sealed else "false"
        well_lines.append(
            f'      {{ wellId := {w.well_id}, name := "{w_name}", '
            f"initVolNl := {w.init_vol_nl}, deadVolNl := {w.dead_vol_nl}, "
            f"capVolNl := {w.cap_vol_nl}, sealed := {sealed_lit}, "
            f"maxShearSInv := {w.max_shear_s_inv} }}"
        )

    step_lines = [f"      {step.to_lean_dsl()}" for step in prog.steps]
    lines = [
        "import TwinStepLean",
        "",
        "open TwinStepLean",
        "",
        f"def {ident} : FuzzyTwinProgram :=",
        f'  twin_protocol "{safe_name}"',
        "    with_wells [",
        ",\n".join(well_lines),
        "    ]",
        "    do_twin [",
        ",\n".join(step_lines),
        "    ]",
    ]

    if include_guard:
        verdict = classify_twin_drift(prog)
        lines.append("")
        if verdict.status == "robust_safe":
            lines.append(
                f"#guard match classifyTwinDrift {ident} with"
                " | .robustSafe _ => true | _ => false"
            )
        elif verdict.status == "boundary_drift_vulnerable":
            lines.append(
                f"#guard match classifyTwinDrift {ident} with"
                " | .boundaryDriftVulnerable _ _ => true | _ => false"
            )
        else:
            lines.append(
                f"#guard match classifyTwinDrift {ident} with"
                " | .coreUnsafe _ => true | _ => false"
            )

    lines.append("")
    return "\n".join(lines)
