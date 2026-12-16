# Lean 4 `alpha`-Cut Interval Digital Twin IR (`FuzzyTwinIR`) & Trajectory Inclusion Proof

`twinstep` (Layer L3) lifts its symbolic protocol digital twin from single-point nominal rollouts to exact fixed-point **`alpha`-Cut Trapezoidal Fuzzy Intervals** in [`lean/TwinStepLean.lean`](../lean/TwinStepLean.lean), paired with a 100% Python stdlib mirror and `.lean` protocol emitter in [`src/twinstep/fuzzy_lean_ir.py`](../src/twinstep/fuzzy_lean_ir.py).

## 1. Why Point-Estimate Digital Twins Miss Boundary-Drift Vulnerabilities

When a point-valued digital twin simulates an assay containing `"incubate overnight at 37 C"` or `"transfer 45 uL"`, it collapses `"overnight"` to a single nominal scalar (`12 h = 43,200 s`) and ignores hardware pipette inaccuracy `+-pipTolNl`. An unsealed well starting with `45 uL` (`deadVol = 20 uL`, evaporation `1.5 uL/h`) retains `27 uL >= 20 uL` at `12 h` and is marked safe by a crisp twin — yet in the plausible `18 h` (`64,800 s`) `0`-cut tail of `"overnight"`, evaporation leaves only `18 uL < 20 uL`, causing dry-out failure (`Pi(Safe) = 1, N(Safe) < 1`).

## 2. Formal `FuzzyTwinIR` Semantics & Trajectory Inclusion Theorem

All state variables are represented in exact scaled integers (`nL` volumes, `s` durations, `0.1 C` temperatures, `s^-1` shear rates, and `alpha in [0, 1000]` permille):

- **`FuzzyVal.alphaCut`**: Outward-rounded integer interval `[lo(alpha), hi(alpha)]` satisfying `alphaCut_antitone` (`alpha1 <= alpha2 => [q]_{alpha2} <= [q]_{alpha1}`).
- **`stepFuzzyTwinAtAlpha` & `rolloutFuzzyTwinAtAlpha`**: Abstract interval transformer over `FuzzyTwinStep` (`transfer`, `incubate`, `mix`, `seal`, `wash`).
- **Trajectory Inclusion Soundness (`concrete_step_enclosed_by_fuzzy_twin`)**:
  Proves in Lean 4 (`0 sorry`, no user axioms) that for *any* concrete physical execution `real : ConcreteTwinRealization` satisfying `RealizationWithinAlphaCut alpha real step` (any nominal volume `vNom in [vol]_alpha`, pipette error `abs(deltaPip) <= pipTolNl`, incubation duration `durActS in [dur]_alpha`, or wash residual `resActNl in [residual]_alpha`), if pre-step concrete deck volumes lie inside `absSt` (`TwinEnvelopeEncloses absSt cst`) and `stepFuzzyTwinAtAlpha` succeeds with `absSt'`, then post-step concrete deck volumes `stepConcreteTwin absSt step real cst` are guaranteed to stay enclosed within `absSt'` across every well on the deck.

## 3. Dual `Pi / N` Boundary-Drift Classifier (`classifyTwinDrift`)

| Verdict | Possibility / Necessity | Operational Meaning |
| :--- | :--- | :--- |
| `robustSafe` | `N(Safe) = 1, Pi(Safe) = 1` | Every concrete drifted execution inside the `0`-cut support envelope is provably safe. |
| `boundaryDriftVulnerable` | `Pi(Safe) = 1, N(Safe) < 1` | Nominal `1`-cut core execution is safe, but plausible `0`-cut tail drift (evaporation or pipette tolerance) breaches dead-volume or capacity bounds. |
| `coreUnsafe` | `Pi(Safe) = 0, N(Safe) = 0` | Fails even after narrowing all fuzzy parameters to their `1`-cut core. |

## 4. Python Stdlib API & `.lean` Protocol Emission

```python
from twinstep import (
    classify_twin_drift,
    emit_twinstep_lean_module,
    load_protocol,
    protocol_to_fuzzy_twin_ir,
)

proto = load_protocol("examples/elisa_sandwich.json")
fuzzy_prog = protocol_to_fuzzy_twin_ir(proto, rel_pipette_tol=0.015)
report = classify_twin_drift(fuzzy_prog)
lean_module = emit_twinstep_lean_module(fuzzy_prog)
```
