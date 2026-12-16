# `TwinJEPA`: Protocol Digital-Twin & Revision-Edit Action-Conditioned Latent World Model

`twinstep.world_model_jepa` implements a **100% pure Python 3.11+ standard-library** Joint-Embedding Predictive Architecture (`TwinJEPA`) for wet-lab protocol digital twins and revision-edit trajectories (`buggy_latent + edit_action -> repaired_latent`), paired with a reference-blind **Fault-Recovery Intent-to-Patch-Action** Latent Cross-Entropy Method (CEM) planner.

---

## 1. Architecture & Pure-Stdlib Portability

`TwinJEPA` runs with zero external runtime dependencies (passing `twinstep`'s `test-stdlib-only`, `mypy --strict`, and `ruff` CI jobs without requiring `numpy`, `torch`, or `pyyaml`):

```mermaid
flowchart LR
    B["Candidate Buggy Protocol\ncorrupted_steps"] --> FEAT["16-Token Reference-Blind\nTwin State Extractor"]
    FEAT --> RV["Rank + Value Tokenization +\nSource Metatoken (zeroed at inference)"]
    RV --> ENC["Multi-Scale Attention Encoder\n(3 Scale Queries + Linear Skip)"]
    ENC --> ZB["Buggy Latent z_buggy"]
    ACT["Revision Edit Action\n(patch_type, 8-D delta)"] --> DYN["Edit-Conditioned Dynamics\nf_dyn(z_buggy, a_edit) -> (z_rep, sigma)"]
    ZB --> DYN
    G["Repaired Protocol\ncorrect_steps (train only)"] --> EMA["EMA Target Encoder\n(Zeroed Source Metatoken)"]
    EMA --> ZT["Stop-Grad Target z^{EMA}_repaired"]
    ZB --> SIG["SIGReg / VICReg\nAnti-Collapse Regularizer"]
    DYN --> CEM["Fault-Recovery Intent-to-Patch\nLatent CEM + Causal-DAG Shield"]
```

### Core Components
1. **16-Token Reference-Blind Digital-Twin State (`extract_protocol_twin_state`)**:
   - Extracts causal-DAG dependency order violation rate (`find_order_violations`), premature-read flags, peer-volume median log-outlier scores, `uL`/`mL` unit mismatch dispersion, deviations from canonical assay incubation temperatures and durations, step-type Shannon entropy, and structural harmony—inspecting **only** candidate `corrupted_steps`.
2. **Dual `Rank + Value` + `Source Batch Metatoken`**:
   - Combines train-only IQR-clipped z-scored token values with within-protocol ordinal ranks (`0..15`), plus a source batch metatoken (`bundled_seeded_twins`, `git_revision_history`, `bioprobench_err`, `bioprobench_ord`) active during permissive training and **strictly zeroed at inference** (`inference_zero_metatoken=True`).
3. **2-Step Compound-Fault Closed-Loop Unroll + `SIGReg` Anti-Collapse**:
   - Trained with masked token prediction, Sliced-Wasserstein-2 Isotropic Gaussian Matching (`SIGReg`) or `VICReg`, and 2-step autoregressive latent unrolls (`compound_2fault -> 1st_patch -> 2nd_patch -> clean_repaired`) against a stop-gradient EMA target encoder.

---

## 2. Counterfactual Fault-Injection `Sliced-W2` vs Dual Null Controls

To verify that latent transitions reflect genuine operational protocol edits rather than representation noise, `evaluate_twin_world_model` compares active fault/repair interventions against **Dual Null Controls** using pure-stdlib Sliced-Wasserstein-2 (`sliced_w2_stdlib`):

| Intervention Regime | Definition | Expected Behavior |
| :--- | :--- | :--- |
| **Active Counterfactual** | Opposite-class fault/repair edit action (`-1.8x` action vector + shifted patch class) | Large `Sliced-W2` manifold shift |
| **Inert Null Control** | Sub-tolerance $\pm 1\%$ action jitter preserving protocol semantics | Near-zero `Sliced-W2` shift |
| **Random Sub-Threshold Null** | Shuffled low-amplitude cross-sample residual noise | Small `Sliced-W2` shift (`W2_active > 2x W2_random`) |

---

## 3. Reference-Blind Fault-Recovery Intent-to-Patch-Action CEM Planner

At inference (`plan_fault_recovery_patch`), `TwinJEPA` has **zero access** to `correct_steps`:
1. Computes a training-split **Clean Homeostatic Goal Prototype** $\bar{z}_{\text{clean}}$ strictly from `split == "train"` clean/repaired embeddings.
2. Warm-starts from the inverse-dynamics policy $\pi_\phi(z_{\text{buggy}}, \bar{z}_{\text{clean}})$ and optimizes candidate `(patch_type, patch_vec)` proposals via **Latent CEM**.
3. Shields every candidate with split-conformal latent uncertainty radius $\hat{q}_{1-\alpha}$ (calibrated on `calib`) and `twinstep`'s causal-DAG ordering & rule-repair verification gates (`post_patch_order_violations == 0`).

---

## 4. SPDX License Governance & Zero-Leakage Evaluation

- **Lineage-Safe Splits**: Bundled protocols follow `BUNDLED_PROTOCOL_SPLITS` (`8 train / 4 calib / 12 test`) and git commit revisions mined via `ProtocolHistoryPipeline` follow `split_by_protocol_lineage` with fail-closed `verify_zero_protocol_leakage`.
- **`BioProBench ORD` & `ERR` (`CC-BY-NC-4.0`, `eval_only=True`)**: Enforced strictly as **zero-shot held-out evaluation** (`verify_dataset_governance("bioprobench", for_training=False)`). Any attempt to place `BioProBench` records into `train` or `calib` raises `PermissionError`.
