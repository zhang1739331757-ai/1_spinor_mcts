# Output, Search Attribution, Training & Platform Reference

[Quickstart](../README.md) · [Examples & Input Formats](README.md) · [Paper Reproduction Index](paper_reproduction.md)

## 1. Output Directory Files & Run Matrix

Always use a fresh `--output <dir>` directory per run. Three base files are always written (`SEALED.json`, `SELECTED_PATH.json.gz`, `ATTRIBUTION.json`). Optional files are written when applicable, and stale `PATH_AUDIT.json` / `ROUNDS.jsonl` files from prior runs in a reused directory are overwritten or removed:

| Run Mode | Base 3 (`SEALED`, `SELECTED_PATH`, `ATTRIBUTION`) | `PATH_AUDIT.json` | `ROUNDS.jsonl` | Extra Files |
|---|---|---|---|---|
| Inline `--expr` without `--output` | No | No | No | None (stdout only) |
| Direct simplify (`fast_tree_direct`, etc.) | Yes | Yes | No | None |
| Direct simplify + `--no-verify` | Yes | No (cleared) | No | None; `inspect` shows `unverified` |
| V4 or Dual Zero search (verified) | Yes | Yes | Yes | None |
| V4 search + `--no-verify` | Yes | No (cleared) | Yes | None |
| Linux `--sandbox` (`--input` + `--output`) | Yes | Yes | If search ran | `sandbox.json`, `ISOLATION.json` |

---

## 2. Reading `simplify`, `inspect`, and `verify` Fields

### Stage Metrics & Timings
- **`T`**: Expanded Laurent term count in free spinor brackets (composite polynomial denominators kept factored); `0` for zero; `null` when count hits the default term/work/time cap (`ATTRIBUTION.json -> source_profile.metric_reason` gives the reason).
- **`C`**: Structural complexity (expression-tree node count after expanding shared subexpressions; leaves count 1, `add`/`multiply` count `1 + sum(children)`, `power` counts `base + 2`).
- **`termination`**: `compact_monomial` if `endpoint.T == 1`; else `reduced_prefix` if the endpoint digest changed relative to the normalized source (including `T = 0` or partial reduction); else `unchanged`. Classification alone does not imply global optimality or verification status.
- **Timings**: `SEALED.json` separates `solve_seconds` (inside the solver, excluding process startup) and `verify_seconds` (inline replay). `elapsed_seconds` in the `simplify` JSON summary is `solve_seconds + verify_seconds` (excluding CLI startup and file I/O). Standalone `verify` wall-clock time includes Python startup and fresh replay.

### What `verify` Checks (Zero `.pt` Weights Loaded)
`spinor-simplify verify <work_dir> <source_file>` checks:
1. **Source binding**: `canonical_source_binding_verified` (expression DAG, sorted original nonzero guards, guard count, optional topology) and `raw_source_file_sha256_verified` (raw file bytes; `null` for `--expr` runs without an original disk file). `full_source_binding_verified` is `true` only when both hold.
2. **Path & endpoint integrity**: `SELECTED_PATH.json.gz` SHA-256 matches `SEALED.json["selected_path_sha256"]`, every transformation replays symbolically, `replayed_endpoint` matches `SEALED.json["endpoint"]["digest"]`, `SEALED.json["endpoint_text"]` matches the replayed expression, and recomputed source/endpoint `T` and `C` match `SEALED.json`.
3. **Common-domain witness**: `exact_common_domain_nonempty: true` confirms an exact rational spinor point satisfies all declared momentum relations and every collected nonzero condition (original, intermediate, endpoint, and step pivots — for example, `tree4_mhv.json` checks `complete_nonzero_conditions=21` across `source_guard_dags_checked=11` distinct DAGs, with `complete_chart_conditions_checked=0` separate projective chart domains).
4. **Expected `false` fields**: `identity_verified_by_this_point: false` (algebraic equivalence was proven by symbolic replay, not single-point sampling) and `physical_certified: false` (no real-kinematics or reference-answer check is performed).

`inspect <dir>` reports the **last recorded audit** after checking both `seal_sha256` and live `SELECTED_PATH.json.gz` SHA-256 (`verified`, `unverified`, `stale_audit_mismatch`, or `path_file_mismatch`). Run `verify` to re-execute full symbolic replay.

### Search Attribution
Check `search_status` (`not_run` / `completed` / `error` / `partial_error` / `censored`) and `search_visits` first, then compare `after_direct` vs. `endpoint`, `real_gnn_forwards`, and `ATTRIBUTION.json -> search_attribution.selected_action_steps`. A nonzero `real_gnn_forwards` alone does not imply neural gain (for example, `loop2_cut_4g.json` has 2 forwards and 0 selected actions). Fair learning-vs-uniform comparisons require identical starting states, matched budgets, and completed visit counts. Setting `"verify_after_solve": false` in `--config` JSON is honored automatically by CLI `simplify` (except opt-in Dual Zero routes, which require verification).

---

## 3. Training Models (Exact Entrypoints & Defaults)

| Training Command | Architecture & Output | Input / Scope |
|---|---|---|
| `spinor-simplify generate-curriculum` + `spinor-simplify train` | `PositionModel` (V1, `position_whole.pt`) | Fast CLI synthetic + bridge curriculum trainer (works from wheel or source) |
| `python scripts/v4_training/train_v4_from_scratch.py --preset smoke\|standard` | `PositionModelV4` (Graph-Transformer, `position_whole.pt`) | From-scratch 6-family synthetic + self-play + 12-plateau Arena gating (supports `--tree-only` for strict 4-family single-relation tree training and `--exclude-inputs` for split isolation; CPU, CUDA, or MPS; requires unpacked release/sdist) |
| `python -m spinor_simplify.training.zero_train` | `ZeroNet` (`spinor-dual-zero-v1`, `bridge.pt` & `large.pt`) | Reproducible from-scratch CPU single-player PUCT self-play on synthetic plateaus (works from wheel or source; in-process fallback on Windows) |
| `python -m spinor_simplify.training.zero_gpu --out ... --large ... --bridge ...` | `SignedZeroNet` (`spinor-dual-zero-signed-v2`) | CUDA batched continuation starting from pinned `large.pt` & `bridge.pt` checkpoints (requires Linux CUDA GPU + explicit `--large` / `--bridge` paths) |

### CLI Training Defaults vs. Read-Only Reference JSON (`curriculum_training.json`)

`generate-curriculum` and `train` do not take `--preset`; pass flags explicitly (see `--help`):

| Parameter | `curriculum_training.json` (Reference) | CLI Default (`--help`) | Python Config Class Default |
|---|---:|---:|---:|
| `--train-per-level` / `--cal-per-level` | 64 / 24 | 16 / 6 | 24 / 8 |
| `--policy-epochs` / `--value-epochs` | 16 / 12 | 12 / 8 | 16 / 12 |
| `--tool-seconds` | 0.8 | 0.8 | 1.0 |

```bash
# Lightweight CLI V1 example
spinor-simplify generate-curriculum --kind both --output runs/cur --levels 1,2 --train-per-level 3 --cal-per-level 2
spinor-simplify train --dataset runs/cur/bridge/bridge_curriculum.jsonl --output runs/model --device cpu --policy-epochs 3 --value-epochs 2

# Reproducible from-scratch CPU Dual Zero self-play smoke (~10-20s)
python -m spinor_simplify.training.zero_train --out runs/dual_zero_smoke --episodes 12 --generations 1 --gate 4 --test 4 --workers 2

# From-scratch V4 Graph-Transformer smoke (~2.5 min; from unpacked release/sdist root)
python scripts/v4_training/train_v4_from_scratch.py --preset smoke --out-dir runs/v4_smoke
```

---

## 4. Sparse Coordinate Chart Tools & Platform Support Matrix

For parameter-free multi-row cut blocks where standard `exact_chart` hits support limits, `spinor_simplify.direct.sparse_chart` provides target-blind sparse coordinate reduction (`reduce`), native bracket dictionary compaction (`compact_with_dictionary`), delayed-pole Euclidean division (`reduce_delayed`), residual refinement (`refine_residual`), and exact forward verification (`verify`, `verify_delayed`, `verify_zero`).

| Platform | Verification Status | Notes |
|---|---|---|
| **Linux x86_64 (incl. WSL2)** | **Tested end-to-end (CPU + CUDA worker + Landlock sandbox)** | Full 15 core examples + specialized 3-loop preprocess + legacy demos, full `pytest` suite (`13` test files), `--device auto_gpu` cross-interpreter CUDA worker, `--sandbox` Landlock+seccomp |
| **macOS Apple Silicon (`arm64`)** | **Tested end-to-end (CPU + MPS, Python ≥ 3.10)** | Use Homebrew/conda Python ≥ 3.10 (not system 3.9); `--device cpu` is typically faster than `mps` for single-graph MCTS; `--sandbox` raises `SandboxUnsupportedError` |
| **Native Windows & AMD ROCm** | **Configured in CI / portable fallbacks (pending local hardware receipt)** | `zero_train` uses in-process fallback when `fork` is unavailable; `--sandbox` is Linux-only (`SandboxUnsupportedError`); ROCm uses PyTorch's `--device rocm` backend |

### Verification Scripts & Source Map

- Linux automated script: [scripts/linux_full_verify.sh](../scripts/linux_full_verify.sh) (uses isolated `mktemp -d` with automatic cleanup; set `PYTHON_BIN` if needed).
- macOS automated script: [scripts/mac_smoke_verify.sh](../scripts/mac_smoke_verify.sh) (auto-detects Homebrew/Python ≥ 3.10; set `PYTHON_BIN` to override).

| Feature | Entry Point |
|---|---|
| Input parsing, recursive anti-leak guards, and metrics | [core](../src/spinor_simplify/core) |
| Factor grouping, parameter splitting, and loop-cut reassembly | [preprocess](../src/spinor_simplify/preprocess) |
| Spinor-basis reduction, Mandelstam, pole groups, and sparse chart | [direct](../src/spinor_simplify/direct) |
| V4 GNN-MCTS, uniform control, Dual Zero PUCT, and device selection | [search](../src/spinor_simplify/search) |
| Symbolic replay, metric/text binding, domain witness, and sandbox | [verifier](../src/spinor_simplify/verifier) |
| CLI, solver stages, curriculum, and Dual Zero self-play | [cli.py](../src/spinor_simplify/cli.py) · [solver.py](../src/spinor_simplify/solver.py) · [training](../src/spinor_simplify/training) |
