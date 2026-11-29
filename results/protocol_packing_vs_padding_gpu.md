# All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (`protocol_pack_seq_len`)

## Hardware & Experimental Configuration

- **Cluster Node / Host**: `g11`
- **GPU Model**: `NVIDIA GeForce RTX 2080 Ti` (CC `7.5`, `10822 MB` total VRAM, `float16` Tensor Core autocast)
- **Software Stack**: Python `3.11.18`, PyTorch `2.11.0+cu128` (CUDA `12.8`); core `twinstep` remains pure-stdlib (`dependencies = []`)
- **Architecture**: Identical 4-layer Pre-LN Hybrid Causal-LM + Bidirectional-Verifier Sequence Transformer (`d_model=160`, `n_heads=4`, `d_ff=384`, `pack_seq_len=1024`, sinusoidal PE) serialized with explicit `[STEP_0] ... [STEP_k]` markers, dual verification heads (7-way protocol fault classifier + step-pointer fault localizer), and weight-tied causal step-token LM auxiliary head.
- **Seeds**: `[0, 1, 2]` (`3` independent seeds per arm, identical initial weights per seed).
- **Split Hygiene**: Strict whole-protocol `train / val / test` splits (`0` `protocol_id` overlap, `0` canonical step-sequence overlap; `BioPlanner` and `BioProBench` enforced `eval_only=True` on `test`).

## Suite: `structured_multistage`

Bundled 24 MIT protocols + scaled multi-stage ELISA, PCR, CRISPR, SPRI, 384-well cell culture, and serial-dilution protocols across all 7 classes.

- **Disjoint Protocol Counts**: `train=32`, `val=14`, `test=30` (`train_records=869`, `val_records=108`, `test_records=253`)
- **Train Step / Token Distribution**: `7..134` steps (median `18`, p90 `118`, short `<=12` steps: `279`, long `>=40` steps: `336`; `52..941` tokens)
- **Reference CPU Baselines on Held-Out `test`**:
  - `twinstep.baseline` (Stateless Rule Checker): 7-way BalAcc `49.9%`, Macro-F1 `48.1%`, Step Top-1 `36.2%`, ProcessBench Bal `55.0%`
  - `twinstep.learned_verifier` (`learned_stdlib`, 26 hand-crafted DAG features): 7-way BalAcc `75.2%`, Macro-F1 `74.9%`, Step Top-1 `61.6%`, ProcessBench Bal `74.7%`

### 1. Iso-Epoch Regime (`18` Matched Epochs & Updates, 3 Seeds)

| Arm | Pad Waste % | `protocols/s` | Real `tok/s` | Peak VRAM (`MB`) | GPU Time (`s`) | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |
|---|---|---|---|---|---|---|---|---|---|
| `naive_global_pad` | `69.2 +- 0.0%` | `340.7 +- 4.9` | `107439 +- 1530` | `712.1 +- 1.7` | `45.92 +- 0.65` | `2.230 +- 0.167` | `73.6% +- 2.4%` | `74.2% +- 2.8%` | `70.7% +- 2.1%` |
| `naive_dynamic_pad` | `64.3 +- 0.1%` | `403.4 +- 1.4` | `127234 +- 455` | `647.2 +- 0.6` | `38.77 +- 0.14` | `2.210 +- 0.366` | `75.3% +- 1.8%` | `75.6% +- 1.8%` | `71.7% +- 0.3%` |
| `length_bucketed_pad` | `3.1 +- 0.0%` | `763.5 +- 2.6` | `240782 +- 818` | `631.6 +- 3.4` | `20.49 +- 0.07` | `2.354 +- 0.540` | `75.0% +- 2.3%` | `75.5% +- 2.3%` | `72.2% +- 1.4%` |
| `naive_concat_unmasked` | `22.8 +- 0.1%` | `670.6 +- 1.1` | `211486 +- 357` | `351.3 +- 2.0` | `23.33 +- 0.04` | `2.352 +- 0.190` | `71.3% +- 3.3%` | `71.0% +- 2.9%` | `68.9% +- 4.0%` |
| `protocol_pack_tok_norm` | `0.9 +- 0.0%` | `788.7 +- 2.2` | `248731 +- 686` | `270.7 +- 2.9` | `19.83 +- 0.05` | `2.248 +- 0.260` | `73.0% +- 1.2%` | `74.0% +- 1.6%` | `71.4% +- 0.9%` |
| `protocol_pack_protocol_norm` | `0.9 +- 0.0%` | `796.2 +- 0.7` | `251098 +- 214` | `270.7 +- 2.9` | `19.65 +- 0.02` | `1.979 +- 0.322` | `73.1% +- 2.7%` | `73.7% +- 2.6%` | `72.9% +- 1.1%` |

### 2. Iso-Wall-Clock GPU Time (`19.65 s` Matched GPU Budget, 3 Seeds)

| Arm | Epochs Reached | Updates | `protocols/s` | Real `tok/s` | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |
|---|---|---|---|---|---|---|---|---|
| `naive_global_pad` | `7.9 +- 0.0` | `432 +- 1` | `347.6 +- 0.5` | `109626 +- 150` | `2.312 +- 0.289` | `73.9% +- 1.4%` | `74.0% +- 1.1%` | `73.2% +- 4.3%` |
| `naive_dynamic_pad` | `9.5 +- 0.0` | `520 +- 2` | `418.3 +- 1.7` | `131962 +- 538` | `2.360 +- 0.267` | `72.7% +- 4.1%` | `72.2% +- 4.5%` | `72.0% +- 2.1%` |
| `length_bucketed_pad` | `18.1 +- 0.0` | `993 +- 0` | `797.8 +- 0.5` | `251995 +- 350` | `2.342 +- 0.382` | `74.7% +- 2.8%` | `75.1% +- 3.1%` | `71.0% +- 2.4%` |
| `naive_concat_unmasked` | `15.6 +- 0.0` | `860 +- 1` | `691.2 +- 0.7` | `218006 +- 351` | `2.220 +- 0.167` | `70.4% +- 3.9%` | `70.3% +- 4.5%` | `67.7% +- 4.1%` |
| `protocol_pack_tok_norm` | `17.9 +- 0.0` | `986 +- 2` | `792.6 +- 1.1` | `249955 +- 429` | `2.433 +- 0.344` | `73.8% +- 2.2%` | `74.5% +- 2.6%` | `69.8% +- 1.6%` |
| `protocol_pack_protocol_norm` | `18.0 +- 0.0` | `993 +- 1` | `797.9 +- 1.4` | `251634 +- 251` | `1.867 +- 0.140` | `74.6% +- 2.1%` | `75.4% +- 2.1%` | `74.1% +- 1.6%` |

## Suite: `open_protocols`

Real open wet-lab & robot protocol suites: WLP BRAT + Opentrons JSON v6-v8/Protocols (disjoint train/val/test) + zero-shot BioPlanner & BioProBench on test.

- **Disjoint Protocol Counts**: `train=67`, `val=30`, `test=124` (`train_records=938`, `val_records=180`, `test_records=504`)
- **Train Step / Token Distribution**: `2..140` steps (median `19`, p90 `102`, short `<=12` steps: `462`, long `>=40` steps: `374`; `17..983` tokens)
- **Reference CPU Baselines on Held-Out `test`**:
  - `twinstep.baseline` (Stateless Rule Checker): 7-way BalAcc `48.2%`, Macro-F1 `46.3%`, Step Top-1 `37.1%`, ProcessBench Bal `56.7%`
  - `twinstep.learned_verifier` (`learned_stdlib`, 26 hand-crafted DAG features): 7-way BalAcc `59.2%`, Macro-F1 `58.7%`, Step Top-1 `49.6%`, ProcessBench Bal `62.5%`

### 1. Iso-Epoch Regime (`18` Matched Epochs & Updates, 3 Seeds)

| Arm | Pad Waste % | `protocols/s` | Real `tok/s` | Peak VRAM (`MB`) | GPU Time (`s`) | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |
|---|---|---|---|---|---|---|---|---|---|
| `naive_global_pad` | `75.1 +- 0.0%` | `348.6 +- 1.1` | `88768 +- 272` | `712.0 +- 0.1` | `48.43 +- 0.15` | `2.181 +- 0.071` | `63.8% +- 1.1%` | `62.9% +- 1.0%` | `66.8% +- 1.5%` |
| `naive_dynamic_pad` | `69.8 +- 0.2%` | `442.9 +- 3.5` | `112763 +- 887` | `676.2 +- 1.9` | `38.12 +- 0.30` | `1.937 +- 0.112` | `62.9% +- 0.9%` | `61.7% +- 1.6%` | `68.5% +- 1.2%` |
| `length_bucketed_pad` | `3.7 +- 0.0%` | `852.9 +- 2.0` | `217147 +- 502` | `671.4 +- 8.6` | `19.80 +- 0.05` | `2.112 +- 0.278` | `63.8% +- 0.8%` | `63.0% +- 1.7%` | `67.9% +- 1.2%` |
| `naive_concat_unmasked` | `22.3 +- 0.2%` | `774.7 +- 1.3` | `197248 +- 321` | `306.2 +- 3.3` | `21.79 +- 0.04` | `1.974 +- 0.107` | `59.7% +- 2.0%` | `60.6% +- 2.9%` | `65.9% +- 1.8%` |
| `protocol_pack_tok_norm` | `0.8 +- 0.0%` | `889.2 +- 5.1` | `226393 +- 1309` | `244.8 +- 3.0` | `18.99 +- 0.11` | `2.130 +- 0.088` | `58.4% +- 3.1%` | `59.3% +- 3.4%` | `62.0% +- 1.2%` |
| `protocol_pack_protocol_norm` | `0.8 +- 0.0%` | `896.3 +- 4.5` | `228219 +- 1150` | `244.8 +- 3.0` | `18.84 +- 0.10` | `2.104 +- 0.072` | `59.5% +- 0.9%` | `59.9% +- 1.8%` | `66.1% +- 1.0%` |

### 2. Iso-Wall-Clock GPU Time (`18.84 s` Matched GPU Budget, 3 Seeds)

| Arm | Epochs Reached | Updates | `protocols/s` | Real `tok/s` | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |
|---|---|---|---|---|---|---|---|---|
| `naive_global_pad` | `6.8 +- 0.0` | `404 +- 1` | `340.8 +- 0.5` | `86668 +- 347` | `2.214 +- 0.008` | `57.4% +- 0.1%` | `58.0% +- 1.0%` | `64.9% +- 0.1%` |
| `naive_dynamic_pad` | `8.8 +- 0.1` | `521 +- 5` | `439.6 +- 3.9` | `111869 +- 985` | `2.107 +- 0.144` | `58.9% +- 1.3%` | `58.7% +- 0.6%` | `66.2% +- 2.4%` |
| `length_bucketed_pad` | `17.2 +- 0.0` | `1012 +- 1` | `854.0 +- 0.3` | `217590 +- 559` | `2.149 +- 0.078` | `63.9% +- 1.2%` | `63.1% +- 1.4%` | `67.0% +- 1.2%` |
| `naive_concat_unmasked` | `15.8 +- 0.2` | `932 +- 15` | `786.4 +- 11.6` | `200156 +- 3098` | `1.981 +- 0.036` | `57.6% +- 3.1%` | `59.2% +- 2.2%` | `67.0% +- 0.7%` |
| `protocol_pack_tok_norm` | `18.2 +- 0.4` | `1075 +- 22` | `906.6 +- 15.5` | `230940 +- 4675` | `2.112 +- 0.128` | `57.0% +- 1.4%` | `57.9% +- 1.6%` | `61.6% +- 0.8%` |
| `protocol_pack_protocol_norm` | `17.9 +- 0.2` | `1059 +- 11` | `892.6 +- 8.4` | `227395 +- 2348` | `2.184 +- 0.061` | `59.9% +- 1.0%` | `59.6% +- 0.8%` | `67.9% +- 1.9%` |

## Suite: `all_protocols_heterogeneous`

Pooled heterogeneous suite combining short single-plate assays (6-12 steps) and long multi-stage/WLP/Opentrons protocols (40-142 steps) with zero split leak.

- **Disjoint Protocol Counts**: `train=99`, `val=44`, `test=154` (`train_records=1435`, `val_records=276`, `test_records=774`)
- **Train Step / Token Distribution**: `2..140` steps (median `18`, p90 `102`, short `<=12` steps: `636`, long `>=40` steps: `560`; `17..983` tokens)
- **Reference CPU Baselines on Held-Out `test`**:
  - `twinstep.baseline` (Stateless Rule Checker): 7-way BalAcc `47.5%`, Macro-F1 `46.0%`, Step Top-1 `34.5%`, ProcessBench Bal `54.6%`
  - `twinstep.learned_verifier` (`learned_stdlib`, 26 hand-crafted DAG features): 7-way BalAcc `59.0%`, Macro-F1 `58.5%`, Step Top-1 `47.6%`, ProcessBench Bal `61.8%`

### 1. Iso-Epoch Regime (`18` Matched Epochs & Updates, 3 Seeds)

| Arm | Pad Waste % | `protocols/s` | Real `tok/s` | Peak VRAM (`MB`) | GPU Time (`s`) | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |
|---|---|---|---|---|---|---|---|---|---|
| `naive_global_pad` | `73.5 +- 0.0%` | `338.8 +- 2.4` | `91982 +- 659` | `712.1 +- 0.1` | `76.24 +- 0.54` | `2.362 +- 0.182` | `67.3% +- 0.3%` | `66.8% +- 0.9%` | `69.4% +- 0.9%` |
| `naive_dynamic_pad` | `68.1 +- 0.2%` | `427.6 +- 3.4` | `116107 +- 932` | `678.3 +- 0.1` | `60.40 +- 0.48` | `2.514 +- 0.153` | `67.4% +- 1.8%` | `67.2% +- 2.3%` | `70.4% +- 0.5%` |
| `length_bucketed_pad` | `2.9 +- 0.0%` | `840.1 +- 0.6` | `228086 +- 170` | `660.8 +- 1.9` | `30.75 +- 0.02` | `2.266 +- 0.090` | `68.8% +- 0.4%` | `68.3% +- 0.6%` | `70.8% +- 0.9%` |
| `naive_concat_unmasked` | `22.7 +- 0.1%` | `747.3 +- 3.0` | `202899 +- 816` | `309.6 +- 1.3` | `34.56 +- 0.14` | `2.212 +- 0.008` | `59.9% +- 1.6%` | `61.3% +- 1.5%` | `63.7% +- 0.6%` |
| `protocol_pack_tok_norm` | `0.4 +- 0.0%` | `859.2 +- 1.2` | `233270 +- 331` | `282.3 +- 1.6` | `30.06 +- 0.04` | `2.360 +- 0.128` | `63.2% +- 0.4%` | `64.1% +- 0.4%` | `63.0% +- 1.0%` |
| `protocol_pack_protocol_norm` | `0.4 +- 0.0%` | `864.6 +- 1.5` | `234752 +- 399` | `282.3 +- 1.6` | `29.87 +- 0.05` | `2.194 +- 0.148` | `65.8% +- 0.6%` | `65.8% +- 0.8%` | `69.2% +- 0.3%` |

### 2. Iso-Wall-Clock GPU Time (`29.87 s` Matched GPU Budget, 3 Seeds)

| Arm | Epochs Reached | Updates | `protocols/s` | Real `tok/s` | Val Loss | Held-Out 7-Way BalAcc | Held-Out Macro-F1 | Step Top-1 Loc |
|---|---|---|---|---|---|---|---|---|
| `naive_global_pad` | `7.1 +- 0.0` | `637 +- 1` | `339.9 +- 0.3` | `92352 +- 24` | `2.311 +- 0.036` | `63.9% +- 1.3%` | `64.1% +- 1.6%` | `68.5% +- 0.3%` |
| `naive_dynamic_pad` | `9.0 +- 0.1` | `806 +- 8` | `430.3 +- 4.1` | `116902 +- 997` | `2.271 +- 0.048` | `67.2% +- 1.9%` | `67.5% +- 2.6%` | `68.9% +- 1.3%` |
| `length_bucketed_pad` | `17.5 +- 0.0` | `1573 +- 1` | `839.4 +- 0.2` | `227963 +- 222` | `2.314 +- 0.105` | `69.5% +- 0.5%` | `69.3% +- 0.5%` | `69.0% +- 0.0%` |
| `naive_concat_unmasked` | `15.6 +- 0.1` | `1403 +- 5` | `749.2 +- 3.2` | `203296 +- 759` | `2.157 +- 0.051` | `61.3% +- 2.1%` | `61.7% +- 2.4%` | `64.6% +- 2.0%` |
| `protocol_pack_tok_norm` | `17.9 +- 0.0` | `1607 +- 4` | `856.9 +- 2.4` | `232766 +- 603` | `2.424 +- 0.053` | `64.0% +- 1.6%` | `64.4% +- 1.9%` | `62.1% +- 2.7%` |
| `protocol_pack_protocol_norm` | `18.4 +- 0.1` | `1656 +- 6` | `884.9 +- 4.0` | `239886 +- 781` | `2.333 +- 0.105` | `66.1% +- 0.2%` | `65.7% +- 0.5%` | `69.9% +- 0.5%` |
