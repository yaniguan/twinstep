# twinstep

`twinstep` is a zero-runtime-dependency (`dependencies = []`) seeded-error twin generator, verifier benchmark, and evaluator for liquid-handling protocol steps. Given valid JSON or YAML protocols (`transfer`, `mix`, `incubate`, `wash`, `read`), it deterministically synthesizes whole-protocol `train` / `val` / `test` splits (`raw`, `dpo`, `mpo`, `gdpo`, `sft`, or `rlvr`) for protocol reasoning and fault-localization evaluation:

1. **Error detection & compound multi-fault debugging**: corrupted step sequences (`--k-errors 1` or `--k-errors k`) paired with ground-truth `label`/`labels`, `step_index`/`step_indices` (`0`-based), `original_value`, `new_value`, and plain-English descriptions (or stripped via `--blind-eval` for reference-blind evaluation).
2. **Step ordering**: shuffled step sequences paired with `gold_order` and minimal transitive-reduced dependency `constraints` (RAW, WAR, and plate barriers).
3. **Error repair**: exact canonical and dependency-equivalent scoring for repaired protocols (`repaired_steps`).
4. **Public wet-lab benchmark adapters & zero-leakage learned localizer**: stdlib-only parsers and SPDX/`eval_only` license guards (`twinstep.open_datasets`) for **WLP**, **BioProBench** (`ERR` & `ORD`), **BioPlanner (`BioProt`)**, and **Opentrons** JSON v6-v8 / Protocol Library, alongside a reference-free graph-feature fault localizer (`twinstep.learned_verifier`) trained strictly on `train`-split protocols.

## Install

```bash
pip install -e .
```

For development (running tests, linters, and optional YAML support via PyYAML):

```bash
pip install -e ".[dev]"
```

Requires Python 3.11+. The core runtime package uses the Python standard library only (`dependencies = []`) and runs entirely on CPU.

Part of **[Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab)** ([Project Studio](https://yaniguan.github.io/auto-lab/)) — **Layer `L3 · Protocol Error Twins, Dependency DAGs & Verifier Benchmarks`**.

## System Profile: Object · Data · Model · Evaluation · History · Unique Properties

Full code-level architecture, dependency/injector rules, benchmark tables, and history are documented in **[`docs/ARCHITECTURE_AND_HISTORY.md`](docs/ARCHITECTURE_AND_HISTORY.md)**:

- **Object**: Deterministic, stdlib-only twin generator, reference-blind rule checker, zero-leakage graph-feature fault localizer, and evaluator for liquid-handling protocol **error detection**, **compound multi-fault localization**, **error repair**, and **step ordering**.
- **Data**: Validated 5-step JSON/YAML schema (`transfer`, `mix`, `incubate`, `wash`, `read`) supporting 96- and 384-well plates (`A1..P24` and zero-padded `A01..P24`), 7 validated optical/imaging read modes, and **24 MIT-licensed bundled protocols** partitioned whole-protocol into **8 `train`**, **4 `val`**, and **12 held-out `test`** assays, plus adapters for 4 public wet-lab corpora (`wlp`, `bioprobench`, `bioplanner`, `opentrons`).
- **Model**: Cached transitive-reduced well liquid-flow (RAW + WAR) + plate-barrier dependency DAG (`twinstep.dependencies`), 6 seeded single/multi-fault injectors (`swap_order`, `wrong_volume`, `wrong_unit`, `missing_step`, `wrong_temperature`, `wrong_time`), a per-well dataflow rule checker + DAG topological ordering baseline (`twinstep.baseline`), and a 35-feature relational/bipartite-symmetry multinomial logistic fault localizer (`twinstep.learned_verifier`).
- **Post-Training Exports & Optional Neural Packing Study**: Exports `raw`, `dpo`, `mpo`, `gdpo`, `sft`, and `rlvr` JSONL datasets with explicit allowed-label lists and `0`-based `step_index` instructions. Core `twinstep` remains pure-stdlib (`dependencies = []`) on CPU, while optional `twinstep.neural_packing_study` (`pip install -e ".[neural]"`) + `benchmarks/run_protocol_packing_vs_padding.py` benchmarks a PyTorch GPU Protocol Sequence Transformer across Naive Padding vs OBFD Protocol-Boundary Sequence Packing (`protocol_pack_seq_len=1024`).
- **History**: Initial release `8a17ea1` (`0.1.0`, 29 tests) -> `d598c32` (twin deduplication & wash-cycle rules) -> WAR dependencies, multi-fault/repair evaluation, `stepbot`/`labfill` converters, `TwinStepLean` proofs -> multi-stage well-flow rules, 24-protocol `train`/`val`/`test` split isolation, ProcessBench balanced scoring, 4 public protocol corpora, and zero-leakage learned fault localizer -> optional GPU Protocol Sequence Transformer & `protocol_pack_seq_len` vs naive padding study (`100` tests).
- **Interoperability**: `twinstep.interop` provides bidirectional converters for **two** sibling formats — [`stepbot`](https://github.com/yaniguan/stepbot) YAML/dicts and [`labfill`](https://github.com/yaniguan/labfill) `0.1 uL` batches — while `autolab_wire.py` exchanges `autolab-wire/v1` JSON packets across the Auto-Lab pipeline.

## Repository Layout

```text
twinstep/
├── autolab_wire.py              # Layer L3 Auto-Lab wire node (autolab-wire/v1)
├── benchmarks/
│   ├── run_protocol_packing_vs_padding.py  # 5-arm 3-seed GPU sequence-packing vs padding runner
│   └── results/
│       └── frontier_eval_2026.json         # Reproducible held-out (20-seed) & public-corpus metrics
├── results/
│   ├── protocol_packing_vs_padding_gpu.json
│   └── protocol_packing_vs_padding_gpu.md  # Measured Hoffman2 GPU packing vs padding study tables
├── community_extensions/        # Evolutionary protocol saboteur red-teaming (arXiv:2607.17352)
├── examples/                    # 24 MIT-licensed protocols (8 train / 4 val / 12 held-out test)
├── lean/                        # Lean 4.36.0 causal DAG & saboteur proofs (TwinStepLean)
├── scripts/
│   └── fetch_open_protocols.py  # Downloader, SHA-256 verifier & 4-corpus benchmark runner
├── src/twinstep/
│   ├── __init__.py              # Public API exports
│   ├── schema.py                # Frozen step dataclasses, 96/384-well & stdlib YAML loaders
│   ├── splits.py                # Whole-protocol train/val/test splits & --blind-eval stripper
│   ├── dependencies.py          # RAW/WAR well-flow + barrier DAG, reduction & order checks
│   ├── injectors.py             # 6 seeded single/multi-fault injectors & dataset generator
│   ├── baseline.py              # Reference-blind well-flow checker & DAG topological baseline
│   ├── learned_verifier.py      # Zero-leakage graph-feature fault localizer (stdlib/sklearn/lgbm)
│   ├── open_datasets.py         # WLP, BioProBench, BioPlanner & Opentrons parsers + SPDX guards
│   ├── evaluate.py              # Accuracy, ProcessBench balanced score, repair & split leak checks
│   ├── formats.py               # `raw`, `dpo`, `mpo`, `gdpo`, `sft`, and `rlvr` serializers
│   ├── interop.py               # Bidirectional `stepbot` and `labfill` (0.1 uL) converters
│   ├── neural_packing_study.py  # Optional PyTorch Sequence Transformer & OBFD protocol packing
│   └── cli.py                   # `twinstep generate | baseline | eval` CLI
├── docs/
│   └── ARCHITECTURE_AND_HISTORY.md
└── tests/                       # 100 unit, CLI, split-leakage, open-dataset & packing tests
```

## Quickstart & Held-Out Test Split Evaluation

Generate held-out `test`-split twins (`12` unseen protocols, zero overlap with the `8` `train` and `4` `val` protocols) and score the stateless rule baseline:

```bash
twinstep generate "examples/*.json" --split test --n 5 --seed 0 -o test_twins.jsonl
twinstep generate "examples/*.json" --split test --n 5 --seed 0 --blind-eval -o test_blind.jsonl
twinstep baseline test_blind.jsonl -o test_preds.jsonl
twinstep eval test_twins.jsonl test_preds.jsonl
```

Measured output on the **12 held-out `test` protocols** (`--split test --n 5 --seed 0`, `132` records = `72` error-detection + `60` ordering):

```text
$ twinstep generate "examples/*.json" --split test --n 5 --seed 0 -o test_twins.jsonl
Wrote 132 records from 12 protocols to test_twins.jsonl

$ twinstep eval test_twins.jsonl --baseline
Error detection: 32/72 (44.4%) | balanced: 50.0% | step_index: 20/60 (33.3%)
  - clean             :  12/12  (100.0%)
  - missing_step      :   1/10  (10.0%)
  - swap_order        :   5/10  (50.0%)
  - wrong_temperature :   0/12  (0.0%)
  - wrong_time        :   2/10  (20.0%)
  - wrong_unit        :   8/8   (100.0%)
  - wrong_volume      :   4/10  (40.0%)
Ordering: constraints 60/60 (100.0%) | exact 2/60 (3.3%) | pairwise 880/880 (100.0%)
```

### Multi-Seed Held-Out Test Split & Public Wet-Lab Corpora (`benchmarks/results/frontier_eval_2026.json`)

Reproduce the full 20-seed held-out evaluation (`seeds 0..19`) and public-corpus downloads with:

```bash
python scripts/fetch_open_protocols.py
```

The default `wrong_temperature` injector now swaps in a different temperature from the canonical grid (`temperature_mode="canonical"`, #52), so a corrupted value is plausible on its own. The tables below use this default. The legacy off-grid shift injector (`-40/-25/+25/+60/+85` C) is kept behind `--temperature-mode shift`, and its regenerated numbers are in [`benchmarks/results/frontier_eval_2026_shift.json`](benchmarks/results/frontier_eval_2026_shift.json) and [`benchmarks/results/repair_eval_shift.json`](benchmarks/results/repair_eval_shift.json).

#### 1. Held-Out `test` Split (`12` unseen protocols; `train` = `8` protocols, `0` protocol overlap)

| Verifier (evaluated strictly on `test`) | Seed `0` ED Acc (95% Wilson CI) | Seed `0` Balanced Score | Seed `0` `step_index` | 20-Seed ED `mean +- std` (range) | 20-Seed Balanced `mean +- std` | 20-Seed `step_index` `mean +- std` |
|---|---|---|---|---|---|---|
| Stateless Rule Baseline (`twinstep.baseline`) | `32/72` (`44.4%`, `[33.5%, 55.9%]`) | `50.0%` | `20/60` (`33.3%`) | `49.1% +- 4.2%` (`43.1%`–`56.9%`) | `55.9% +- 5.2%` | `33.3% +- 4.6%` |
| Graph-Feature Verifier (`learned_stdlib`, trained on `8` `train` protocols) | `56/72` (`77.8%`, `[66.9%, 85.8%]`) | `72.7%` | `43/60` (`71.7%`) | `79.3% +- 3.7%` | `73.4% +- 1.9%` | `72.0% +- 5.2%` |
| Graph-Feature Verifier (`learned_sklearn`, optional) | `58/72` (`80.6%`, `[70.0%, 88.0%]`) | `86.8%` | `41/60` (`68.3%`) | — | — | — |
| Graph-Feature Verifier (`learned_lightgbm`, optional) | `47/72` (`65.3%`, `[53.8%, 75.2%]`) | `65.8%` | `33/60` (`55.0%`) | — | — | — |

#### 2. External Public Wet-Lab Protocol Benchmarks (Zero-Shot Transfer)

| Public Corpus | License & Policy | Evaluated Slice | Rule ED Acc | Learned (`stdlib`) ED Acc | Ordering `constraints` (Pairwise) |
|---|---|---|---|---|---|
| **WLP** (`chaitanya2334/WLP-Dataset`) | `MIT` (`training_allowed=True`) | `6` BRAT `.txt`+`.ann` protocols (`36` ED, `30` Ord) | `17/36` (`47.2%`) | `20/36` (`55.6%`) | `5/30` (`16.7%`, pairwise `61.0%`) |
| **BioProBench** (`YuyangSunshine/bioprobench`) | `CC-BY-NC-4.0` (`eval_only=True`) | `160` `ERR` + `100` `ORD` test items | `122/160` (`76.2%`, bal `0.0%`) | `93/160` (`58.1%`, bal `32.3%`) | `6/100` (`6.0%`, pairwise `50.6%`) |
| **BioPlanner / BioProt** (`bioplanner/bioplanner`) | `MIT` (`eval_only=True`) | `6` `protocols.io` JSON protocols (`36` ED, `30` Ord) | `23/36` (`63.9%`) | `24/36` (`66.7%`) | `15/30` (`50.0%`, pairwise `65.9%`) |
| **Opentrons** (`shared-data` v6-v8 + `Opentrons/Protocols`) | `Apache-2.0` (`training_allowed=True`) | `10` JSON protocols (`60` ED, `50` Ord) | `35/60` (`58.3%`) | `37/60` (`61.7%`) | `40/50` (`80.0%`, pairwise 75.5%) |

Off-grid shortcut check (#52): the rule "an incubation temperature outside the canonical set is `wrong_temperature`" flags `0/201` `wrong_temperature` twins (recall `0.0`) with `0` false positives on the other `1239` error-detection records across held-out `test` seeds `0..19` under the default canonical mode. Under the legacy shift mode it flags `180/200` (`90.0%`) with `0` false positives, so the earlier `wrong_temperature` detection scores largely measured that grid artefact. After adding assay-context temperature features to the `learned_stdlib` verifier (disagreement with the context-prior temperature, and single-outlier incubation shapes), its held-out balanced score at seed `0` is `72.7%` under the canonical mode, compared with `85.0%` under the legacy shift mode.

#### 3. All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (`results/protocol_packing_vs_padding_gpu.{json,md}`)

With optional PyTorch (`pip install -e ".[neural]"`), `twinstep.neural_packing_study` serializes protocols with explicit `[STEP_0] ... [STEP_k]` markers and trains an identical-architecture 4-layer Hybrid Causal-LM + Bidirectional-Verifier Sequence Transformer (`d_model=160`, `pack_seq_len=1024`, dual 7-way fault + step-pointer localization heads + causal step-token LM head) across 5 batching/packing strategies (`3` seeds on UCLA Hoffman2 `g11` `NVIDIA GeForce RTX 2080 Ti`, `PyTorch 2.11.0+cu128`, `0` split overlap; `BioPlanner` & `BioProBench` enforced `eval_only=True` on `test`):

```bash
python benchmarks/run_protocol_packing_vs_padding.py --device cuda --epochs 18 --seeds 0 1 2
```

**Pooled `all_protocols_heterogeneous` (`train=99`, `val=44`, `test=154` protocols; `2..140` steps; Rule Baseline `47.5%` BalAcc / `34.5%` Loc; `learned_stdlib` `59.0%` BalAcc / `47.6%` Loc):**

| Batching / Packing Arm | Pad Waste % | `protocols/s` (Real `tok/s`) | Peak VRAM (`MB`) | Iso-Epoch (`18` ep) 7-Way BalAcc / Macro-F1 / Step Loc | Iso-Wall-Clock (`29.87 s`) Epochs -> 7-Way BalAcc / Step Loc |
|---|---|---|---|---|---|
| `naive_global_pad` (`max_seq_len=1024`) | `73.5%` | `338.8 +- 2.4` (`92.0k`) | `712.1` | `67.3% +- 0.3%` / `66.8%` / `69.4%` | `7.1` ep -> `63.9% +- 1.3%` / `68.5%` |
| `naive_dynamic_pad` (`pad_to_batch_max`) | `68.1%` | `427.6 +- 3.4` (`116.1k`) | `678.3` | `67.4% +- 1.8%` / `67.2%` / `70.4%` | `9.0` ep -> `67.2% +- 1.9%` / `68.9%` |
| `length_bucketed_pad` | `2.9%` | `840.1 +- 0.6` (`228.1k`) | `660.8` | `68.8% +- 0.4%` / `68.3%` / `70.8%` | `17.5` ep -> `69.5% +- 0.5%` / `69.0%` |
| `naive_concat_unmasked` (no boundary mask) | `22.7%` | `747.3 +- 3.0` (`202.9k`) | `309.6` | `59.9% +- 1.6%` / `61.3%` / `63.7%` | `15.6` ep -> `61.3% +- 2.1%` / `64.6%` |
| `protocol_pack_tok_norm` (`OBFD`, `1024`) | `0.4%` | `859.2 +- 1.2` (`233.3k`) | `282.3` | `63.2% +- 0.4%` / `64.1%` / `63.0%` | `17.9` ep -> `64.0% +- 1.6%` / `62.1%` |
| `protocol_pack_protocol_norm` (`OBFD`, `1024`) | `0.4%` | `864.6 +- 1.5` (`234.8k`) | `282.3` | `65.8% +- 0.6%` / `65.8%` / `69.2%` | `18.4` ep -> `66.1% +- 0.2%` / **`69.9% +- 0.5%`** |

- **Cross-protocol leakage ablation**: Concatenating protocols without the 4D block-diagonal mask or `position_ids` reset (`naive_concat_unmasked`) leaks volumes, temperatures, well initializations, and `read` barriers across protocol boundaries, dropping 7-way Balanced Accuracy by `-5.9 pp` (`59.9%` vs `65.8%`) and Step Top-1 Localization by `-5.5 pp` (`63.7%` vs `69.2%`) on the heterogeneous suite (and `67.7%` vs `74.1%` on `structured_multistage` `iso_clock`).
- **OBFD packing efficiency & `tok_norm` vs `protocol_norm`**: `protocol_pack_protocol_norm` cuts padding waste to `0.4%–0.9%` across all 3 suites (`2.34x–2.62x` faster than `naive_global_pad`, `2.3x–2.7x` lower peak VRAM `244.8–282.3 MB` than `length_bucketed_pad` `631.6–671.4 MB`), and outperforms `tok_norm` on Step Top-1 Localization across every suite (`74.1%` vs `69.8%` on `structured_multistage`, `67.9%` vs `61.6%` on `open_protocols`, and `69.9%` vs `62.1%` on `all_protocols_heterogeneous` under matched GPU wall-clock budgets) by preventing `100+`-step protocols from drowning out `6–12`-step protocols. Full 3-suite tables are in [`results/protocol_packing_vs_padding_gpu.md`](results/protocol_packing_vs_padding_gpu.md).

#### 4. Localize-then-Repair (`benchmarks/results/repair_eval.json`)

`twinstep.repair` adds a reference-blind rule repair head (per-type inverses: DAG reordering for `swap_order`, protocol-modal unit, peer-volume snap, context-prior temperature, duration snap; no repair for `missing_step`) and a deterministic `repair_score` (`2` dependency-equivalent, `1` fault undone with secondary drift, `0` otherwise). Reproduce with `python benchmarks/run_repair_eval.py` (seeds `0..4`, 12 held-out `test` protocols):

| Arm | Seed `0` dep.-equivalent (all `72`) | Seed `0` dep.-equivalent (faulty excl. `missing_step`) | 5-seed mean (faulty excl. `missing_step`) | Seed `0` mean `repair_score` |
|---|---|---|---|---|
| Copy input (do nothing) | `12/72` | `0/50` (`0.0%`) | `0.0%` | `0.333` |
| Oracle (`original_value`) | `72/72` | `50/50` (`100.0%`) | `100.0%` | `2.000` |
| Gold localization + rule repair | `62/72` | `50/50` (`100.0%`) | `97.6%` | `1.722` |
| `learned_stdlib` localization + rule repair | `46/72` | `38/50` (`76.0%`) | `80.3%` | `1.278` |
| Rule baseline localization + rule repair | `31/72` | `19/50` (`38.0%`) | `41.0%` | `0.861` |

Per type at seed `0` with gold localization, rule repair restores `swap_order` `10/10`, `wrong_volume` `10/10`, `wrong_unit` `8/8`, `wrong_time` `10/10`, and `wrong_temperature` `12/12`. The `wrong_temperature` repair now uses a context prior (`twinstep.temperature_prior`): a reagent cue from the transfers since the previous incubation, else the most common temperature among the protocol's other incubations, else `37` C. The rule was picked on `train` + `val` only. With gold localization over seeds `0..4`, it restores `49/54` test `wrong_temperature` twins, against `13/54` for the earlier nearest-canonical snap on the same twins; on `train` + `val` it restores `39/46`, above the `15/46` kill threshold. Under the legacy shift mode the same prior restores `47/53` test twins, against `3/53` for the snap.

`twinstep.assay_families` adds the `dilution_direction_invert` fault family (`python benchmarks/run_assay_family_eval.py`, `benchmarks/results/assay_family_eval.json`), and `twinstep.posttrain` + `scripts/train_rlvr_verifier.py` provide the split-isolated SFT/GRPO data path and verifiable reward for training a model verifier (`benchmarks/results/rlvr_reference_policies.json` holds the stdlib reference-policy rewards).

## Duty Cycle, Time Padding & Co-Execution Trajectories

`twinstep.coexec` times each step with a documented `TimingModel`:

- Transfers, mixes and washes occupy the arm.
- Incubations above room temperature become arm load, incubator hold and arm unload.
- Reads use the plate reader.
- Room-temperature holds stay on the bench.

Each step is then given a time-padding class:

- **`tight_window`**: a stop, quench, substrate or developer addition within the next few steps, or a short incubation read right away. The hold, the unload and those follow-up steps are scheduled as one coupled block, so the arm is reserved exactly at the deadline.
- **`ramp`**: incubator door recovery or reader warm-up.
- **`flexible_hold`**: holds of 1 h or more, or holds at 8 °C or below. This is where other protocols are interleaved.

`coexecute` list-schedules several protocols on one arm, incubator, reader and deck, using the intra-protocol DAG from `find_dependencies`. An independent `check_trajectory` verifies:

- precedence;
- capacity;
- tight-window coupling;
- deck occupancy.

It reports makespan, speed-up versus running the protocols one at a time, and arm utilization. Results export as `protocol-trajectory/v1` JSONL for sequence-model training.

On the 24 examples, a single protocol keeps the arm busy a median of about 7% of its run (0.15% for the overnight luminescent viability assay, 71% for a plain dilution series). Interleaving duration-balanced triples gives speed-ups of 1.4x–2.7x:

```bash
twinstep coexec 'examples/*.json' --group-size 3 -o trajectories.jsonl
```

## How It Works

### Protocol Schema (`twinstep.schema`)

- `transfer`: `source`, `dest` (`source != dest`), `volume`, `unit` (`uL` or `mL`); supports 96- and 384-well bare or plate-prefixed coordinates (`A1..P24` and `A01..P24`).
- `mix`: `well`, `volume`, `unit` (`uL` or `mL`), `cycles`.
- `incubate`: `temperature` (> `-273.15` C), `time`, `time_unit` (`min` or `s`), optional `plate`.
- `wash`: consistent `plate` and/or `well`, `volume`, `unit` (`uL` or `mL`), `cycles`.
- `read`: `plate`, `mode` (validated against `absorbance`, `fluorescence`, `luminescence`, `imaging`, `turbidity`, `od600`, `plate_reader`), `wavelength` (nm; optional for `luminescence`, `imaging`, `od600`, `plate_reader`).

### Error Injectors, Prompts, and Balanced Scoring

- **6 fault injectors** (`twinstep.injectors`): `swap_order`, `wrong_volume`, `wrong_unit`, `missing_step`, `wrong_temperature`, and `wrong_time`.
- **Self-contained prompts** (`twinstep.formats`): every `error_detection` and `multi_error_detection` prompt explicitly lists all allowed error labels and specifies `step_index is 0-based`.
- **Label normalization & ProcessBench balanced score** (`twinstep.evaluate`): `evaluate_records` normalizes case, spaces, and hyphens in predicted labels (reporting `normalized_predictions`), checks for `train`/`test` `protocol_id` overlap (`UserWarning`), and reports the ProcessBench harmonic mean `2 * acc_clean * acc_err / (acc_clean + acc_err)` (arXiv:2412.06559) so always-error predictors score `0.0%`.

### Rule Checker & Ordering Scope (`twinstep.baseline`)

- Uses per-well liquid dataflow across `IncubateStep`, `WashStep`, and `ReadStep` barriers so multi-stage assays (e.g. ELISA overnight `960 min` coating + blocking + TMB + acid stop, or `1440 min` 24 h compound incubation + viability reagent + mix) pass with zero false positives (`max_incubate_min = 4320.0` min / `72 h` by default, configurable).
- Reconstructs step orderings via inferred causal DAG edges + Kahn's topological sort with stable input-position tie-breaking. While this achieves `100.0%` constraint satisfaction on the structured bundled protocols, open-world imported protocols (`WLP`, `BioProBench` `ORD`, `BioPlanner`) show `6.0%–80.0%` constraint satisfaction when ordering cues depend on free-text biological semantics.

### Evolutionary Saboteur Extension (`community_extensions/saboteur_evolver.py`)

- Inspired by **LeanEvolve** (`arXiv:2607.17352`), `saboteur_evolver.py` evolves candidate mutations against weak stateless gates (`Gen-0` scalar bounds and `Gen-1` op-presence bitmasks) using an `11`-rule stateful Python oracle (`check_gen2_stateful_lean_gate`) that extends the `5` core rules mechanized in `lean/TwinStepLean.lean` (`no user axioms`). Because saboteurs are defined as candidates failing `Gen-2`, `0.0%` `Gen-2` evasion holds by construction; the empirical metric is `Gen-0`/`Gen-1` evasion growth across generations.

## License

MIT License. Copyright (c) 2026 Yani Guan.
