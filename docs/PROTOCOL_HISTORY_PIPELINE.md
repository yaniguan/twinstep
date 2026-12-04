# Protocol Git Revision & Bugfix History Pipeline (`twinstep.history_pipeline`)

`twinstep.history_pipeline` (Pipeline 3) mines real historical protocol edits from git commit logs, GitHub REST API commit patches, and `BioProBench ERR` revision records into verified `(buggy_protocol, fixed_protocol, step_diff, fault_taxonomy)` twins.

## Four-Stage Architecture (`ProtocolHistoryPipeline`)

```mermaid
flowchart LR
    A["git log -p / GitHub JSON / BioProBench ERR"] --> B["1. Provenance Gate & Harvester"]
    B --> C["2. AST / YAML / JSON IR & LCS Diff Aligner"]
    C --> D["3. Lineage-Safe Splitter (split_by_protocol_lineage)"]
    D --> E["4. Canonical TwinStep JSONL Exporter"]
```

### 1. Git Log / Commit-Diff Harvester & License Gate
- **Fail-Closed Provenance (`verify_history_provenance`)**:
  - Accepts `Apache-2.0` (`Opentrons/opentrons`), `MIT`, `CC-BY-4.0`, `BSD-*`, and `CC0-1.0`.
  - Rejects `UNASSERTED`, `NOASSERTION`, and unlicensed `Opentrons/Protocols` scrapes (`HistoryLicenseError`).
  - Blocks `eval_only` / non-commercial licenses (`CC-BY-NC-4.0`) from entering training splits (`for_training=True`).
- **Supported Sources**:
  - `parse_git_log_patch`: Unified diff streams (`git log -p`) over `.py`, `.yaml`, `.yml`, and `.json` protocols.
  - `parse_github_commits_json`: GitHub `/repos/{owner}/{repo}/commits/{sha}` JSON patches.
  - `harvest_local_git_repo`: Full `git log` + `git show` parent/child blob extraction (including `git mv` rename chains).
  - `parse_bioprobench_history_records`: Corrupted-vs-repaired protocol history items.
- **Formatting-Only Commit Filter**: Pure whitespace, comment (`# ...`), docstring (`"""..."""`), and non-operational refactoring commits produce identical `OperationalStep` sequences and are automatically discarded.

### 2. Step-Level AST & IR Diff Aligner
- **Python API v2 Static AST Extractor**: Safely parses Opentrons `.py` protocols via `ast.parse` (without executing untrusted code), resolving labware deck slots, `define_liquid`/`load_liquid` reagents, tip lifecycle calls (`pick_up_tip`, `drop_tip`, `new_tip`), `aspirate`/`dispense`/`transfer`/`distribute`/`mix`, thermal module `set_temperature`/`set_block_temperature`, and `delay`.
- **YAML & JSON IR Extractor**: Stdlib-safe parser supporting `twinstep` JSON/YAML, `stepbot` YAML, and Opentrons JSON v6–v8 `commands` even when `PyYAML` is absent.
- **LCS Step Alignment & 6-Class Empirical Fault Taxonomy**:

| `bug_category` | Empirical Commit Signal |
| :--- | :--- |
| `volume_error` | Aspirate/dispense/transfer/mix/wash volume or `uL`/`mL` unit modified |
| `well_or_slot_error` | Well coordinate (`A1 -> B1`), plate target, or deck slot changed |
| `temperature_or_time_error` | Target Celsius, hold/delay duration, time unit, or mix cycles changed |
| `missing_or_swapped_step` | Operational step inserted, spurious step deleted, or step order swapped |
| `tip_contamination_error` | `new_tip` policy upgraded (`never`/`once -> always`) or `drop_tip`/`pick_up_tip` inserted |
| `reagent_error` | Named liquid stock or chemical reservoir source changed (`pbs -> substrate`) |

### 3. Lineage-Safe Splitter (`split_by_protocol_lineage`)
- Computes a deterministic `lineage_id` from normalized `repo_url` + canonical root file path (resolving `git mv` file renames across commits).
- Groups all commits belonging to the same `lineage_id` into one split (`train`, `val`, or `test`) and enforces `verify_zero_lineage_leakage` so earlier and later revisions of the same protocol never straddle train and test splits.

### 4. Canonical Twin Exporter & CLI

```bash
# Mine a git log -p patch file or local protocol git repository
python -m twinstep.history_pipeline \
  --git-repo /path/to/protocol-repo \
  --repo-url https://example.org/org/protocol-repo \
  --license MIT \
  --output data/protocol_history/twins.jsonl

# Fetch verified Apache-2.0 Opentrons protocol commit diffs with SHA-256 manifest
python scripts/fetch_protocol_history.py --data-dir data/protocol_history
```
