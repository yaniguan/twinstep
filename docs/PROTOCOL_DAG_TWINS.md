# Protocol Step DAG Compiler, Non-Standard Prose Normalizer, 6-Fault DAG Twins, and Formal Verifier

`src/twinstep/protocol_dag.py` extends `twinstep` from flat step-list perturbations to **canonical partial-order `ProtocolDAG` (`autolab-protocol-dag/v1`) compilation, non-standard wet-lab prose normalization with CEGAR self-repair, 6-family causal DAG twin synthesis, and formal mathematical verification** using 100% Python standard-library primitives.

---

## 1. Canonical `autolab-protocol-dag/v1` Representation

`build_twinstep_dag` lowers any `twinstep.schema.Protocol` (or sequence of `Step` dataclasses / dicts) into an immutable `ProtocolDAG` carrying:

- `schema_version = "autolab-protocol-dag/v1"` and `source_repo = "twinstep"`.
- `nodes: tuple[ProtocolStepNode, ...]` with canonicalized `reads_resources`, `writes_resources`, signed integer nanoliter deltas (`volume_deltas_nl`, where `1 uL = 1,000 nL` and `1 mL = 1,000,000 nL`), nominal/explicit `duration_s`, `reagent_taint`, `tip_policy`, `shared_tip_id`, and longest-path `topological_rank` $\tau(u)$.
- `edges: tuple[DependencyEdge, ...]` reduced to the minimal **Hasse skeleton** (transitive reduction) while retaining quantitative temporal bounds (`min_lag_s`, `max_lag_s`).
- `initial_volumes_nl` and `well_capacities_nl` (`360,000 nL` for 96-well plates, `112,000 nL` for 384-well plates, `10,000,000 nL` initial / `15,000,000 nL` capacity for reagent reservoirs).
- Wavefront execution layers `depth_layers`, `topological_order`, `critical_path_s`, `total_serial_s`, `parallelism_speedup`, and deterministic `dag_sha256`.

### Reader-Writer Resource Lock Unification

Well-level hazards and plate-level stage barriers are unified under one Bernstein conflict relation:

- External reagent reservoirs (`reservoir:*`, `stock:*`, `trough:*`) are **read-only** reagent sources (`reads_resources` only), so concurrent transfers from a shared buffer reservoir into independent wells (`plate1:A1`, `plate1:A2`, ...) commute and occupy the same parallel wavefront in `depth_layers[0]`.
- Assay wells (`plate1:A1`) track fine-grained `RAW` ($W_u \cap R_v$), `WAW` ($W_u \cap W_v$), and `WAR` ($R_u \cap W_v$) dependencies.
- Well-level steps acquire a shared read token `plate_stage:<plate>`, while plate-level stage barriers (`IncubateStep`, `ReadStep`, whole-plate `WashStep`) acquire both read and write access to `plate_stage:<plate>`, cleanly synchronizing intra-plate wavefronts without serializing independent plates (`plate1` vs `plate2`).

```mermaid
flowchart TD
    N0["n0: transfer 25uL reservoir:pbs_buffer -> plate1:A1"]
    N2["n2: transfer 25uL reservoir:pbs_buffer -> plate1:A2"]
    N1["n1: transfer 25uL reservoir:bsa_standard -> plate1:A1"]
    N3["n3: transfer 25uL reservoir:protein_sample -> plate1:A2"]
    N4["n4: transfer 200uL reservoir:bca_reagent -> plate1:A1"]
    N5["n5: transfer 200uL reservoir:bca_reagent -> plate1:A2"]
    N6["n6: mix plate1:A1 (120uL x5)"]
    N7["n7: mix plate1:A2 (120uL x5)"]
    N8["n8: incubate 37C for 30min"]
    N9["n9: read plate1 (absorbance)"]

    N0 -->|"WAW: plate1:A1"| N1
    N1 -->|"WAW: plate1:A1"| N4
    N4 -->|"RAW: plate1:A1"| N6
    N6 -->|"RAW: plate1:A1"| N8

    N2 -->|"WAW: plate1:A2"| N3
    N3 -->|"WAW: plate1:A2"| N5
    N5 -->|"RAW: plate1:A2"| N7
    N7 -->|"RAW: plate1:A2"| N8

    N8 -->|"RAW: plate1:A1"| N9
```

---

## 2. Non-Standard Wet-Lab Prose Normalizer & CEGAR Self-Repair

`LLMNonStandardProtocolNormalizer` compiles colloquial, messy, or retroactively phrased wet-lab instructions into a verified `ProtocolDAG`:

```mermaid
flowchart LR
    A["Non-Standard Prose Input"] --> B["Fail-Closed Vague Gate"]
    B -->|"Vague token detected"| X["Raise VagueProtocolInputError"]
    B -->|"Concrete quantities"| C["Pluggable LLMBackend / OfflineDiscourseParserBackend"]
    C --> D["Candidate ProtocolDAG"]
    D --> E["FormalTwinDAGVerifier"]
    E -->|"Passed"| F["Verified ProtocolDAG"]
    E -->|"Counterexample witness"| G["CEGAR Feedback & Symbolic Repair"]
    G --> C
```

Supported normalization rules:

1. **Colloquial Shorthand Canonicalization**:
   - Temperatures: `"RT"` / `"room temperature"` $\to 25.0^\circ\text{C}$, `"on ice"` / `"ice"` $\to 4.0^\circ\text{C}$, `"dry ice"` $\to -78.0^\circ\text{C}$.
   - Durations: `"overnight"` / `"O/N"` $\to 720.0\text{ min}$ ($12\text{ h}$), `"1.5 h"` $\to 90.0\text{ min}$.
   - Volumes & Repeats: `"50 uL"` / `"0.05 mL"` / `"50000 nL"` $\to 50,000\text{ nL}$, `"3x wash plate1 with 300 uL"` $\to$ `WashStep(cycles=3, volume=300.0, unit="uL")`.
2. **Retroactive Temporal Clause Resolution**:
   - `"Transfer 50 uL enzyme from stock:enz to A1 after transferring 100 uL buffer from reservoir:pbs to A1"` compiles in true causal order (`pbs -> A1` before `enz -> A1`).
   - `"Before mixing A1 (50 uL, 3x), add 50 uL substrate from stock:sub to A1"` orders the prerequisite addition strictly before the `MixStep`.
3. **Parallel Wavefront Synthesis**:
   - `"Meanwhile, transfer 100 uL buffer from reservoir:pbs to B1"` places independent target wells into concurrent `depth_layers`.
4. **Fail-Closed Ambiguity Gate**:
   - Vague inputs such as `"add a splash of buffer to A1"` or `"incubate plate1 briefly"` raise `VagueProtocolInputError` immediately rather than hallucinating numbers.
5. **Pluggable `LLMBackend`**:
   - Zero-dependency `UrllibJSONSchemaLLMBackend` supports OpenAI (`OPENAI_API_KEY`), Gemini (`GEMINI_API_KEY`), and Anthropic (`ANTHROPIC_API_KEY`) structured JSON-schema endpoints via `urllib.request`, with `OfflineDiscourseParserBackend` as the deterministic offline default. HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.

---

## 3. Six Graph-Theoretic and Physical Causal DAG Fault Twins

`generate_dag_twins` deterministically synthesizes `DAGTwinRecord` pairs (`clean_dag`, `corrupted_dag`, `fault_type`, `fault_certificate`, and `split` via `assign_protocol_split`) across 6 fault families:

| Fault Type | Graph / Physical Mutation | Ground-Truth Certificate | Formal Invariant Violated |
| :--- | :--- | :--- | :--- |
| `causal_edge_inversion` | Reverses Hasse cover edge $(u \to v)$ into $(v \to u)$ inside $(E^+ \setminus \{(u,v)\}) \cup \{(v,u)\}$ (guaranteed acyclic) | `original_edge`, `inverted_edge`, `edge_kind`, `resource` | `VOLUME_UNDERFLOW`, `DRY_WELL_MIX`, or `CAUSAL_ORDER_VIOLATION` |
| `dependency_cycle_injection` | Injects feedback back-edge $(v \to u)$ along directed path $u \to^+ v$ | `injected_edge`, `minimal_cycle` $[u, \dots, v, u]$ | `TOPOLOGICAL_RANK_VIOLATION` + `DEPENDENCY_CYCLE` |
| `missing_hazard_race` | Drops required `RAW`/`WAW` Hasse edge $(u \to v)$ between non-commuting shared-well steps | `dropped_edge`, `order_a`, `order_b`, `divergent_resources` | `BERNSTEIN_UNORDERED_HAZARD` + `NON_CONFLUENT_LINEARIZATIONS` |
| `quench_deadline_violation` | Mutates step duration or `[min_lag_s, max_lag_s]` so $d_u + L_{\min}(u,v) > L_{\max}(u,v)$ | `edge`, `required_min_span_s`, `max_lag_s`, `negative_cycle` | `DEADLINE_INFEASIBLE` (Bellman-Ford negative cycle) |
| `cross_branch_tip_contamination` | Reuses unwashed `shared_tip_id` (`reuse_dirty_tip`) across parallel distinct non-diluent reagents | `contaminated_nodes`, `shared_tip_id`, `reagent_a`, `reagent_b` | `CONTAMINATED_TIP_REUSE` |
| `retroactive_prose_misparse` | Parses `"B after A"` / `"Before B, A"` in naive surface mention order ($B \to A$) instead of causal order ($A \to B$) | `retroactive_sentence`, `true_causal_edge`, `misparsed_surface_edge` | `VOLUME_UNDERFLOW`, `DRY_WELL_MIX`, or `CAUSAL_ORDER_VIOLATION` |

---

## 4. Formal Mathematical Invariants (`FormalTwinDAGVerifier`)

1. **Topological Rank Certificate & Acyclicity**:
   Checks $\forall (u \to v) \in E,\; \tau(u) < \tau(v)$ and extracts a minimal directed cycle witness via per-vertex shortest-path BFS whenever Kahn topological sorting fails.
2. **Bernstein Hazard Completeness & Extremal Linearization Confluence**:
   Verifies that every conflicting pair $(u, v)$ with $(R_u \cap W_v) \cup (W_u \cap R_v) \cup (W_u \cap W_v) \neq \emptyset$ is comparable in transitive closure $G^+$, and simulates both lexicographically minimal (`prefer="min"`) and lexicographically maximal (`prefer="max"`) Kahn topological linearizations (plus targeted priority-witness schedules) to certify identical final well states and optical readout snapshots.
3. **Integer-Nanoliter Well Volume `[0, capacity_nl]` Safety**:
   Verifies across both extremal linearizations and every downward-closed wavefront cut $C_k = \bigcup_{r \le k} L_r$ that:
   $$0 \le V_{0,w} + \sum_{u \in C_k} \Delta V_{u,w} \le \text{capacity\_nl}_w$$
   and checks that every `MixStep` satisfies $0 < V_{\text{mix},w} \le V_{\text{current},w}$.
4. **Bellman-Ford Difference-Bound Feasibility**:
   Encodes start-time inequalities $t_v - t_u \ge d_u + L_{\min}(u,v)$ and $t_v - t_u \le L_{\max}(u,v)$ as weighted difference-bound edges ($v \xrightarrow{-(d_u + L_{\min})} u$ and $u \xrightarrow{+L_{\max}} v$). Bellman-Ford returns a concrete non-negative schedule witness $\{t_u\}_{u \in V}$ when feasible or a closed negative-weight cycle witness when infeasible.

---

## 5. CLI Usage & Benchmark Verification

Compile a structured JSON protocol or non-standard prose string into `autolab-protocol-dag/v1` JSON:

```bash
python -m twinstep.protocol_dag compile --input examples/bca_protein_assay.json
python -m twinstep.protocol_dag compile --prose "Before mixing A1 (50 uL, 3x), transfer 50 uL from stock:enz to A1; meanwhile, transfer 50 uL from reservoir:pbs to B1."
```

Generate seeded 6-fault DAG error twins:

```bash
python -m twinstep.protocol_dag twins --seed 0 --split test --output dag_twins_test.jsonl
```

Run the blind formal verification benchmark across all 24 bundled protocols (`24` clean DAGs + `144` single-seed or `432` 3-per-fault twins):

```bash
python -m twinstep.protocol_dag benchmark --seed 0 --n-per-fault 3
```

Across all 24 bundled protocols (`train`, `val`, and held-out `test`), `FormalTwinDAGVerifier` achieves **`100.0%` clean pass rate (`24/24`)** and **`100.0%` blind recall (`432/432`)** across every one of the 6 DAG fault types without accessing ground-truth fault metadata.
