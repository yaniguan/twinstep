"""Tests for Lean 4 alpha-cut interval digital twin IR, trajectory inclusion, and .lean emitter."""

from __future__ import annotations

import os
from pathlib import Path
import random
import shutil
import subprocess

from twinstep import (
    TWIN_FUZZY_LEXICON,
    ConcreteTwinRealization,
    FuzzyTwinProgram,
    FuzzyTwinStep,
    FuzzyTwinWellSpec,
    FuzzyVal,
    IncubateStep,
    MixStep,
    Protocol,
    ReadStep,
    TransferStep,
    WashStep,
    classify_twin_drift,
    emit_twinstep_lean_module,
    protocol_to_fuzzy_twin_ir,
    realization_within_alpha_cut,
    rollout_fuzzy_twin_at_alpha,
    step_concrete_twin,
    step_fuzzy_twin_at_alpha,
    twin_envelope_encloses,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"


def _find_lean_exe() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    if elan_lean.is_file():
        return str(elan_lean)
    return shutil.which("lean")


def test_alpha_cut_antitone_on_twin_lexicon() -> None:
    overnight = TWIN_FUZZY_LEXICON["~overnight"]
    assert overnight.is_well_formed()
    cuts = [overnight.alpha_cut(a) for a in (0, 200, 500, 800, 1000)]
    assert cuts[0] == overnight.support_interval()
    assert cuts[-1] == overnight.core_interval()
    for idx in range(len(cuts) - 1):
        assert cuts[idx + 1].is_subset_of(cuts[idx])


def test_boundary_drift_vulnerability_classifier_pi_vs_n() -> None:
    # 1. Unsealed 45 uL overnight assay: core-safe (12-14 h -> >= 24 uL >= 20 uL deadVol),
    #    0-cut support-unsafe (18 h -> 18 uL < 20 uL deadVol) => boundary_drift_vulnerable!
    drift_prog = FuzzyTwinProgram(
        name="Unsealed_Overnight_Drift_Vulnerable",
        wells=(
            FuzzyTwinWellSpec(0, "stock:enzyme", 500_000, 50_000, 1_000_000),
            FuzzyTwinWellSpec(1, "plate1:A1", 0, 20_000, 300_000),
        ),
        steps=(
            FuzzyTwinStep.transfer(0, 1, FuzzyVal.crisp(45_000), pip_tol_nl=0),
            FuzzyTwinStep.incubate(
                1,
                TWIN_FUZZY_LEXICON["~body37C"],
                TWIN_FUZZY_LEXICON["~overnight"],
                evap_nl_per_hour=1500,
            ),
        ),
    )
    drift_rep = classify_twin_drift(drift_prog)
    assert drift_rep.status == "boundary_drift_vulnerable"
    assert "evaporation underflow" in drift_rep.diagnostic
    assert drift_rep.core_narrowed_state is not None
    assert drift_rep.core_narrowed_state[1].vol_nl.lo >= 20_000

    # 2. Inserting a seal step before overnight incubation makes N(Safe) = 1 (robust_safe)
    sealed_prog = FuzzyTwinProgram(
        name="Sealed_Overnight_Robust_Safe",
        wells=drift_prog.wells,
        steps=(
            drift_prog.steps[0],
            FuzzyTwinStep.seal(1),
            drift_prog.steps[1],
        ),
    )
    sealed_rep = classify_twin_drift(sealed_prog)
    assert sealed_rep.status == "robust_safe"
    assert sealed_rep.support_state is not None
    assert sealed_rep.support_state[1].vol_nl.lo == 45_000

    # 3. Unsealed 95 C incubation is core_unsafe (Pi = 0)
    unsafe_prog = FuzzyTwinProgram(
        name="Unsealed_95C_Denaturation",
        wells=(FuzzyTwinWellSpec(0, "plate1:A1", 50_000, 10_000, 200_000),),
        steps=(
            FuzzyTwinStep.incubate(
                0, FuzzyVal.crisp(950), TWIN_FUZZY_LEXICON["~briefly"], evap_nl_per_hour=1500
            ),
        ),
    )
    unsafe_rep = classify_twin_drift(unsafe_prog)
    assert unsafe_rep.status == "core_unsafe"
    assert "high-temperature incubation" in unsafe_rep.diagnostic


def test_concrete_drifted_trajectories_enclosed_by_fuzzy_twin_envelope() -> None:
    prog = FuzzyTwinProgram(
        name="Multi_Step_Drifted_Assay",
        wells=(
            FuzzyTwinWellSpec(0, "reservoir:buffer", 1_000_000, 50_000, 2_000_000),
            FuzzyTwinWellSpec(1, "plate1:A1", 20_000, 10_000, 300_000),
            FuzzyTwinWellSpec(2, "plate1:A2", 10_000, 10_000, 300_000),
        ),
        steps=(
            FuzzyTwinStep.transfer(0, 1, FuzzyVal.with_tol(100_000, 4_000), pip_tol_nl=2_000),
            FuzzyTwinStep.mix(
                1, FuzzyVal.with_tol(60_000, 5_000), shear_s_inv=TWIN_FUZZY_LEXICON["~gently"]
            ),
            FuzzyTwinStep.incubate(
                1,
                TWIN_FUZZY_LEXICON["~body37C"],
                FuzzyVal(1800, 3600, 3600, 7200, label="1h_to_2h"),
                evap_nl_per_hour=1500,
            ),
            FuzzyTwinStep.transfer(1, 2, FuzzyVal.with_tol(40_000, 2_000), pip_tol_nl=1_000),
            FuzzyTwinStep.wash(1, FuzzyVal.with_tol(18_000, 3_000)),
            FuzzyTwinStep.seal(2),
        ),
    )

    rng = random.Random(2026)
    for alpha in (0, 400, 750, 1000):
        final_abs, err = rollout_fuzzy_twin_at_alpha(alpha, prog)
        assert err is None and final_abs is not None

        for _ in range(40):
            abs_cur, init_err = rollout_fuzzy_twin_at_alpha(
                alpha, FuzzyTwinProgram(prog.name, prog.wells, ())
            )
            assert init_err is None and abs_cur is not None
            conc_cur = {w.well_id: w.init_vol_nl for w in prog.wells}
            assert twin_envelope_encloses(abs_cur, conc_cur)

            for step in prog.steps:
                if step.op == "transfer":
                    v_iv = step.vol_nl.alpha_cut(alpha)
                    real = ConcreteTwinRealization(
                        op="transfer",
                        src=step.src,
                        dst=step.dst,
                        v_nom_nl=rng.randint(v_iv.lo, v_iv.hi),
                        delta_pip_nl=rng.randint(-step.pip_tol_nl, step.pip_tol_nl),
                    )
                elif step.op == "incubate":
                    t_iv = step.temp_deci_c.alpha_cut(alpha)
                    d_iv = step.dur_s.alpha_cut(alpha)
                    real = ConcreteTwinRealization(
                        op="incubate",
                        well_id=step.well_id,
                        temp_act_deci_c=rng.randint(t_iv.lo, t_iv.hi),
                        dur_act_s=rng.randint(d_iv.lo, d_iv.hi),
                    )
                elif step.op == "mix":
                    mv_iv = step.vol_nl.alpha_cut(alpha)
                    sh_iv = step.shear_s_inv.alpha_cut(alpha)
                    real = ConcreteTwinRealization(
                        op="mix",
                        well_id=step.well_id,
                        vol_act_nl=rng.randint(mv_iv.lo, mv_iv.hi),
                        shear_act_s_inv=rng.randint(sh_iv.lo, sh_iv.hi),
                    )
                elif step.op == "seal":
                    real = ConcreteTwinRealization(op="seal", well_id=step.well_id)
                else:
                    r_iv = step.residual_nl.alpha_cut(alpha)
                    real = ConcreteTwinRealization(
                        op="wash",
                        well_id=step.well_id,
                        res_act_nl=rng.randint(r_iv.lo, r_iv.hi),
                    )

                assert realization_within_alpha_cut(alpha, real, step)
                conc_next = step_concrete_twin(abs_cur, step, real, conc_cur)
                abs_next, step_err = step_fuzzy_twin_at_alpha(alpha, abs_cur, step)
                assert step_err is None and abs_next is not None
                assert twin_envelope_encloses(abs_next, conc_next)
                abs_cur = abs_next
                conc_cur = conc_next


def test_protocol_to_fuzzy_twin_ir_and_lean_module_emission(tmp_path: Path) -> None:
    proto = Protocol(
        protocol_id="elisa_fuzzy_twin_demo",
        steps=(
            TransferStep(source="reservoir:coat", dest="plate1:A1", volume=100.0, unit="uL"),
            IncubateStep(temperature=37.0, time=30.0, time_unit="min", plate="plate1"),
            WashStep(plate="plate1", volume=200.0, cycles=3, unit="uL"),
            TransferStep(source="stock:substrate", dest="plate1:A1", volume=100.0, unit="uL"),
            MixStep(well="plate1:A1", volume=50.0, cycles=4, unit="uL"),
            ReadStep(plate="plate1", mode="absorbance", wavelength=450),
        ),
    )
    fuzzy_prog = protocol_to_fuzzy_twin_ir(proto, rel_pipette_tol=0.015)
    rep = classify_twin_drift(fuzzy_prog)
    assert rep.status == "robust_safe"

    lean_src = emit_twinstep_lean_module(fuzzy_prog, def_name="elisaTwinDemo")
    assert 'twin_protocol "elisa_fuzzy_twin_demo"' in lean_src
    assert "twin_xfer 0 -> 1" in lean_src
    assert "twin_incubate 1 at ~body37C" in lean_src
    assert "twin_wash 1" in lean_src
    assert "twin_mix 1" in lean_src
    assert "#guard match classifyTwinDrift elisaTwinDemo with | .robustSafe" in lean_src

    lean_exe = _find_lean_exe()
    if lean_exe is not None:
        olean_path = tmp_path / "TwinStepLean.olean"
        build_lib = subprocess.run(
            [lean_exe, str(LEAN_DIR / "TwinStepLean.lean"), "-o", str(olean_path)],
            text=True,
            capture_output=True,
            check=False,
        )
        assert build_lib.returncode == 0, f"TwinStepLean build failed:\n{build_lib.stderr}"
        mod_path = tmp_path / "ElisaTwinDemo.lean"
        mod_path.write_text(lean_src, encoding="utf-8")
        env = dict(os.environ)
        env["LEAN_PATH"] = str(tmp_path)
        proc = subprocess.run(
            [lean_exe, str(mod_path)],
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"Emitted Lean check failed:\n{proc.stdout}\n{proc.stderr}"


def test_twin_fuzzy_lexicon_v1_alignment_and_vague_terms() -> None:
    from twinstep.protocol_dag import check_vague_protocol_text

    expected = {
        "~coldRoom": (20, 35, 50, 80),
        "~onIce": (0, 0, 20, 40),
        "~briefly": (10, 20, 45, 90),
        "~brieflyWash": (10, 20, 45, 90),
        "~brieflyDry": (180, 600, 900, 1200),
        "~brieflySpin": (2, 5, 10, 15),
        "~quickly": (0, 5, 15, 30),
        "~warm": (300, 350, 420, 500),
    }
    for key, bounds in expected.items():
        val = TWIN_FUZZY_LEXICON[key]
        assert val.is_well_formed()
        assert (val.supp_lo, val.core_lo, val.core_hi, val.supp_hi) == bounds
    assert TWIN_FUZZY_LEXICON["~briefly"].label == "~brieflyWash"

    for phrase in (
        "Add a dash of HCl",
        "Add a scoop of NaCl",
        "Add a spatula tip of catalyst",
        "Top up water q.s. to 10 mL",
        "Add buffer enough to cover the gel",
        "Add reagent as needed",
        "Add unmeasured buffer",
    ):
        assert check_vague_protocol_text(phrase) is not None, f"Missed vague phrase: {phrase}"
