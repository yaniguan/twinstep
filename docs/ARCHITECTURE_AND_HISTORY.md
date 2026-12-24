# `twinstep` — Architecture, Benchmarks, and Engineering History

> **Auto-Lab Ecosystem Role:** Layer `L3 · Protocol Error Twins, Dependency DAGs & Verifier Benchmarks` in [Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab) ([Project Studio](https://yaniguan.github.io/auto-lab/)).

---

## 1. Object

### Problem Statement
Benchmarking and post-training protocol verifiers require (1) held-out multi-stage assays that cannot be solved by memorizing 3 small seed templates, (2) partial-order step-sequencing evaluation that respects commuting operations, and (3) balanced metrics that penalize false alarms on clean multi-stage protocols.

`twinstep` is a **zero-runtime-dependency** (Python 3.11+ standard library, CPU-only) seeded-error twin generator, reference-blind verifier suite, open-corpus adapter, and evaluator for liquid-handling protocols (`transfer`, `mix`, `incubate`, `wash`, `read`).

### I/O Contract & Scope Boundaries

| Command / Module | Inputs | Outputs |
|---|---|---|
| `twinstep generate` (`injectors.py`, `splits.py`) | Protocol `.json`/`.yaml` files, `--split`, `--blind-eval`, `--n`, `--seed`, `--format` | JSONL stream/file of `TwinRecord`, `MultiTwinRecord`, and `OrderingRecord` dicts |
| `twinstep baseline` (`baseline.py`) | `twins.jsonl` (inspects **only** `corrupted_steps` / `shuffled_steps`) | JSONL predictions (`label`, `step_index`, `reason` or `pred_order`) |
| `twinstep.learned_verifier` | `train`-split `TwinRecord`s (enforces zero `train`/`test` `protocol_id` overlap) | Reference-free 35-feature multinomial logistic / sklearn / LightGBM fault localizer |
| `twinstep eval` (`evaluate.py`) | Ground-truth `twins.jsonl` + `preds.jsonl` (`--split`, `--train-twins`) | Plain accuracy, ProcessBench balanced score, `step_index`, `normalized_predictions`, per-split breakdown & leakage warnings |
| `twinstep.open_datasets` | Cached/downloaded `WLP`, `BioProBench`, `BioPlanner`, `Opentrons` files | Validated `Protocol` / `TwinRecord` / `OrderingRecord` instances with SPDX & `eval_only` guards |
| `twinstep.neural_packing_study` *(optional `torch`)* | Disjoint `train`/`val`/`test` protocol suites (`structured_multistage`, `open_protocols`, `all_protocols_heterogeneous`) | `[STEP_k]` serializer, OBFD `pack_seq_len=1024` packer (exact `0.0` cross-protocol leakage), and GPU Sequence Transformer verifier |

**Scope Boundaries:**
- Core `twinstep` has zero runtime dependencies (`dependencies = []`) and runs purely on CPU; `twinstep.neural_packing_study` imports PyTorch lazily (`pip install -e ".[neural]"`) for the GPU sequence-packing vs naive-padding verifier study (`benchmarks/run_protocol_packing_vs_padding.py`).
- `twinstep.interop` implements **two** format converters (`stepbot` YAML/dicts and `labfill` `0.1 uL` batches); broader ecosystem coordination uses JSON packets via `autolab_wire.py`.

---

## 2. Data & Whole-Protocol Splits

### Validated Protocol Step Schema (`src/twinstep/schema.py`)

| Step Type | Dataclass | Validation Rules |
|---|---|---|
| `transfer` | `TransferStep` | Distinct `source` and `dest`; 96/384-well coordinates (`A1..P24` and `A01..P24`); finite `volume > 0`; `unit` in `("uL", "mL")`. |
| `mix` | `MixStep` | Non-empty `well`; finite `volume > 0`; integer `cycles >= 1`; `unit` in `("uL", "mL")`. |
| `incubate` | `IncubateStep` | Finite `temperature > -273.15` C; finite `time > 0`; `time_unit` in `("min", "s")`; optional `plate`. |
| `wash` | `WashStep` | Consistent `well` and/or `plate`; finite `volume > 0`; integer `cycles >= 1`. |
| `read` | `ReadStep` | Non-empty `plate`; `mode` in `("absorbance", "fluorescence", "luminescence", "imaging", "turbidity", "od600", "plate_reader")`; integer `wavelength >= 1` nm (optional for luminescence/imaging/od600/plate_reader). |

### 24 Bundled MIT Protocols (`examples/`, `src/twinstep/splits.py`)
Whole protocols (never individual twins) are partitioned into disjoint splits:
- **`train` (`8` protocols)**: `dilution_series`, `mix_incubate_read`, `wash_and_read`, `bca_protein_assay`, `qpcr_sybr_setup`, `plasmid_miniprep_elution`, `mtt_viability_assay`, `direct_elisa_coating`.
- **`val` (`4` protocols)**: `bradford_coomassie_assay`, `crispr_rnp_cleavage`, `kinetic_wash_reprobe`, `turbidity_od600_growth`.
- **`test` (`12` held-out protocols)**: `sandwich_elisa`, `rt_qpcr_mastermix`, `spri_magnetic_bead_cleanup`, `ic50_384well_serial_dilution`, `gibson_assembly_reaction`, `western_blot_wash_probe`, `cell_viability_luminescent`, `lal_endotoxin_chromogenic`, `picogreen_dna_quant`, `enzyme_quench_kinetics`, `high_content_cell_imaging`, `competitive_immunoassay_384`.

---

## 3. Verifier Models & Formal Guarantees

1. **Per-Well Liquid Dataflow & DAG Baseline (`dependencies.py`, `baseline.py`)**:
   - Tracks well initialization and stage-local multi-reagent mixing across `IncubateStep`, `WashStep`, and `ReadStep` barriers so multi-stage assays (overnight `960 min` coating, `1440 min` compound treatment, post-incubation acid stop solutions) produce zero false alarms (`DEFAULT_MAX_INCUBATE_MIN = 4320.0`).
   - Reconstructs step orderings via causal well-flow + cycle-segmented DAG edges and Kahn's topological sort with stable input-position tie-breaking.
2. **Zero-Leakage Graph-Feature Fault Localizer (`learned_verifier.py`)**:
   - Extracts 26 reference-free relational features (same-reagent peer volume log-ratios, per-well volume ratios, bipartite `(reagent, well)` matrix-completion deficits, mix-symmetry deficits, canonical temperature offsets, and second/minute duration anomalies) and ranks candidate fault step indices without inspecting `correct_steps` or `protocol_id`.
3. **Lean 4 Formalization (`lean/TwinStepLean.lean`) & Saboteur Red-Teaming (`community_extensions/saboteur_evolver.py`)**:
   - `TwinStepLean` (`leanprover/lean4:v4.36.0`, `0 sorry`, no user axioms — uses standard Lean kernel `propext` and `Quot.sound` only) proves bijective permutation soundness, Hasse transitive-reduction equivalence/minimality, contiguous-chain topological uniqueness, and 5 core physical/causal rules.
   - `saboteur_evolver.py` (inspired by LeanEvolve, `arXiv:2607.17352`) evaluates 11 Python rules (the 5 Lean rules + 6 trace-hygiene rules) as the ground-truth oracle (`0.0%` Gen-2 evasion holds by construction) to measure Gen-0/Gen-1 heuristic evasion.
4. **Protocol Sequence Transformer & OBFD Protocol-Boundary Packing (`neural_packing_study.py`)**:
   - Serializes protocols with explicit `[STEP_0] ... [STEP_k]` boundary markers and packs whole protocols via Offline Best-Fit Decreasing (OBFD) into `pack_seq_len=1024` bins with per-protocol `position_ids` reset (`0 .. L_m - 1`), 4D block-diagonal causal/bidirectional masks (unit-tested to `atol=1e-5` forward & parameter-gradient equivalence against `batch_size=1` execution), and per-protocol readout across 7-way fault classification, step-pointer localization (including `[EOS]` trailing-deletion slot `S_m`), and causal step-token LM heads.

---

## 4. Reproducible Held-Out & Open-Corpus Benchmarks

All numbers below are generated by `python scripts/fetch_open_protocols.py` with the default canonical `wrong_temperature` injector (#52) and stored in `benchmarks/results/frontier_eval_2026.json`; the legacy off-grid shift injector results are in `benchmarks/results/frontier_eval_2026_shift.json`:

- **Held-Out `test` Split (`12` protocols, `n_twins=5`, `20` seeds `0..19`, `0` train/test overlap)**:
  - **Rule Baseline**: Seed `0` ED `32/72` (`44.4%`, 95% Wilson CI `[33.5%, 55.9%]`), ProcessBench balanced `50.0%`, `step_index` `20/60` (`33.3%`); 20-seed mean `49.1% +- 4.2%` (balanced `55.9% +- 5.2%`, `step_index` `33.3% +- 4.6%`).
  - **Learned Verifier (`stdlib`)**: Seed `0` ED `56/72` (`77.8%`, 95% Wilson CI `[66.9%, 85.8%]`), ProcessBench balanced `72.7%`, `step_index` `43/60` (`71.7%`); 20-seed mean `79.3% +- 3.7%` (balanced `73.4% +- 1.9%`, `step_index` `72.0% +- 5.2%`).
- **Open Wet-Lab Corpora**:
  - **WLP** (`MIT`, `6` BRAT protocols): Rule `47.2%` vs Learned `55.6%` ED; `16.7%` ordering constraints (`61.0%` pairwise).
  - **BioProBench** (`CC-BY-NC-4.0`, `eval_only=True`, `160` `ERR` + `100` `ORD`): Rule `76.2%` (bal `0.0%`) vs Learned `58.1%` (bal `32.3%`); `6.0%` ordering constraints (`50.6%` pairwise).
  - **BioPlanner / BioProt** (`MIT`, `eval_only=True`, `6` JSON protocols): Rule `63.9%` vs Learned `66.7%` ED; `50.0%` ordering constraints (`65.9%` pairwise).
  - **Opentrons** (`Apache-2.0`, `10` JSON v6-v8 & library builds): Rule `58.3%` vs Learned `61.7%` ED; `80.0%` ordering constraints (`75.5%` pairwise).
- **GPU Protocol Sequence Packing vs Naive Padding Study (`results/protocol_packing_vs_padding_gpu.{json,md}`, 3 seeds on UCLA Hoffman2 `g11` `NVIDIA GeForce RTX 2080 Ti`, `PyTorch 2.11.0+cu128`)**:
  - **`structured_multistage` (`train=32 / val=14 / test=30` protocols, `7..134` steps)**: `protocol_pack_protocol_norm` cuts padding waste from `69.2%` (`naive_global_pad`, `340.7 proto/s`, `712.1 MB` VRAM) and `64.3%` (`naive_dynamic_pad`, `403.4 proto/s`) down to `0.9%` (`796.2 proto/s`, `251.1k` real `tok/s`, `270.7 MB` VRAM — `2.34x` speedup), reaching `74.6% +- 2.1%` 7-way BalAcc, `75.4% +- 2.1%` Macro-F1, and `74.1% +- 1.6%` Step Top-1 Localization under matched `19.65 s` GPU wall-clock time (vs `67.7%` localization on unmasked `naive_concat_unmasked`, `61.6%` `learned_stdlib`, and `36.2%` `twinstep.baseline`).
  - **`open_protocols` (`train=67 / val=30 / test=124` protocols across `WLP`, `Opentrons`, `BioPlanner`, `BioProBench`)**: `protocol_pack_protocol_norm` cuts padding waste from `75.1%` to `0.8%` (`896.3 proto/s`, `244.8 MB` VRAM — `2.57x` speedup over `naive_global_pad`), reaching `59.9% +- 1.0%` 7-way BalAcc and `67.9% +- 1.9%` Step Top-1 Localization in `18.84 s` GPU budget (vs `57.4%` BalAcc for `naive_global_pad` at `6.8` epochs and `61.6%` Loc for `tok_norm`).
  - **`all_protocols_heterogeneous` (`train=99 / val=44 / test=154` protocols, `2..140` steps)**: `protocol_pack_protocol_norm` achieves `0.4%` padding waste (`864.6–884.9 proto/s`, `234.8k–239.9k` real `tok/s`, `282.3 MB` VRAM vs `660.8 MB` for `length_bucketed_pad`), beating `naive_concat_unmasked` by `+4.8` to `+5.9 pp` 7-way BalAcc and `+5.3` to `+5.5 pp` Step Localization (`69.9% +- 0.5%` vs `64.6% +- 2.0%` in `29.87 s` iso-clock) and outperforming `protocol_pack_tok_norm` by `+7.8 pp` on Step Localization (`69.9%` vs `62.1%`).

---

## 5. Engineering History

| Milestone | Summary of Technical Changes |
|---|---|
| `8a17ea1` (`0.1.0`) | Initial 5-step schema, transitive-reduced dependency DAG, 6 error injectors, rule baseline, CLI, 3 example protocols, 29 tests. |
| `d598c32` | Per-protocol twin deduplication (`MAX_DRAW_ATTEMPTS = 50`), wash-cycle scanning, hand-computed metric tests. |
| Issues `#3–#33` | WAR anti-dependencies, multi-fault `--k-errors` & `error_repair` scoring, `dpo`/`mpo`/`gdpo`/`sft`/`rlvr` exports, `stepbot`/`labfill` converters, `TwinStepLean` Lean 4.36.0 proofs, `autolab_wire.py`. |
| Issues `#35–#38` | Per-well dataflow barrier rules & DAG topological ordering (`4320 min` bound, `A01..P24` 96/384-well coordinates, validated read modes); 24 MIT protocols with `8/4/12` whole-protocol `train`/`val`/`test` split isolation & `--blind-eval`; prompt label/0-based specs, label normalization & ProcessBench balanced score; `WLP`, `BioProBench`, `BioPlanner`, and `Opentrons` open-corpus adapters; zero-leakage graph-feature fault localizer (`96` tests). |
| Wave 7 Packing Study | Optional PyTorch `twinstep.neural_packing_study` (`[STEP_k]` boundary serialization, OBFD `pack_seq_len=1024` whole-protocol packing with 4D block-diagonal attention mask & exact `0.0` cross-protocol gradient leakage, `tok_norm` vs `protocol_norm` loss normalization) + 3-suite 3-seed Hoffman2 GPU benchmark (`results/protocol_packing_vs_padding_gpu.{json,md}`, `100` tests). |
