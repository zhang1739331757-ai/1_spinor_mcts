# Case: Section 6.1 — 2,000 Constructed Five-Point Expressions (Table 9)

[Legacy Demos Index](../README.md) · [Main README](../../README.md) · [Earlier Demo Methods](../LEGACY_METHODS.md)

> **Performance note**: Under the **current full pipeline (`fast_tree_direct`)**, spinor-basis reduction solves all **1,900 / 1,900** single-term targets to 1 term and preserves all **100 / 100** irreducible two-term controls at 2 terms (`2,000 / 2,000 = 100.0%`, independently verified in ~2–3 s on 8 CPU workers). The legacy greedy-closure (`--mode legacy-greedy`) and controlled weak-direct (`--mode ablation`) commands below intentionally disable spinor-basis reduction **solely to isolate search guidance and illustrate the principle behind Table 9**.

## Bundled Raw Run Records (Direct Inspection)

- [`results/unified_budget_10x480_summary.json`](results/unified_budget_10x480_summary.json): **canonical unified-budget 3-seed comparison** (`max_rounds ≤ 10`, `root_visits_per_round ≤ 480`, `total_sims ≤ 4,800`, `depth ≤ 3`, spinor-basis reduction disabled) across all seven methods on the latest unified DAG solver (38,000/38,000 runs independently verified, 0 errors, 0 timeouts).
- [`results/train_test_disjointness_audit.json`](results/train_test_disjointness_audit.json): **cryptographic train–test disjointness audit** verifying zero canonical DAG digest and zero algebraic-key overlaps between the training corpora of all bundled models (`bridge.pt`, `large.pt`, `position_whole.pt`, `macro_pole.pt`, plus `joint.pt` provenance) and all 54,883 test expressions across Sections 6.1 (2,000 constructed cases), 6.2 (7 orbit-excluded five-gluon MHV cases), and 6.3 (28 advanced physical/loop cuts + 52,848 external literature benchmarks: YM1024, Public, Size×Depth).
- [`results/per_case_2000_results.csv`](results/per_case_2000_results.csv): complete 2,000-row table listing `case_id`, `source_class`, `source_terms`, `ref_terms`, endpoint term counts, verification flags, GNN call counts, and wall times for the earlier `v2.0.4` arms (`weak_direct`, `uniform_mcts`, `v4_mcts`, `selfplay_mcts`, `full_pipeline`).
- [`results/summary_2000_v204.json`](results/summary_2000_v204.json): aggregated class-by-class summary across all 2,000 cases for `v2.0.4`.
- [`results/historical_2000_table_record.json`](results/historical_2000_table_record.json): archived 6-arm, 3-seed historical Table 9 summary (`65.00% → 67.95% → 79.65%` in the earlier local-identity solver).
- [`inputs/constructed_2000_sources.jsonl.gz`](inputs/constructed_2000_sources.jsonl.gz): all 2,000 source-only input packets (~60 KiB compressed; zero reference answers or class labels).

> **Note on earlier reports vs.\ unified architecture results**: Readers who saw earlier talks, drafts, or `historical_2000_table_record.json` may recall solved rates of `65.00%` (greedy), `67.95%` (uniform MCTS), and `79.65%` (simple GNN) on this same 2,000-expression test set. Those earlier numbers were obtained on an older codebase with (i) a smaller search budget (`16 × 24` simulations), (ii) a flat-Laurent action domain that did not enumerate native actions inside denominator-factored numerator `Add` nodes (capping all flat-domain methods at `1,600/2,000 = 80.00%`), and (iii) a batch-packed greedy closure (`reduce_until_plateau`) against which the 300 `hard` eight-substitution cases were originally filtered (`0/300` solved by legacy batch greedy). In the current unified architecture, greedy simplification (`DirectDispatcher.grouped_loop`, still with spinor-basis reduction, MCTS, and GNN disabled) applies the same strictly term-reducing local Schouten and momentum contractions sequentially in canonical term order; because greedy contraction is path-dependent, this sequential order resolves 199 of those 300 `hard` cases (`1,300 + 199 = 1,499/2,000 = 74.95%`, while leaving all 400 denominator-factored cases at `0/400` and occasionally stopping one term higher than legacy batch greedy, e.g., `synthetic-0003`: 5 vs.\ 4 terms). To isolate algorithmic and neural-network progress under strictly controlled variables without confounding solver or greedy-order changes, all methods reported in the paper—including greedy simplification, unguided MCTS, the legacy simple GNN (`joint.pt`), and the graph Transformer models—are re-evaluated inside the same latest unified architecture under the exact same hard budget (`≤ 10` rounds, `≤ 480` simulations/round, `≤ 4,800` total simulations, depth `≤ 3`, spinor-basis reduction disabled).

### Unified-Budget Controlled Comparison (`10 × 480`, Depth `≤ 3`, 3 Seeds, Spinor-Basis Reduction Disabled — Paper Table 9)

| Paper Method Name | Model File | Simple (1,200) | Complex (800) | Total (2,000) | Mean sims | Mean time (s) | Verified |
|---|---|---:|---:|---:|---:|---:|---:|
| Greedy | — | 1,200 / 1,200 (100.00%) | 299 / 800 (37.38%) | 1,499 / 2,000 (74.95%) | 0 | 0.01 | 2,000 / 2,000 |
| Uniform MCTS (fewer-term) | — | 1,165 / 1,200 (97.08%) | 452 / 800 (56.50%) | 1,617 / 2,000 (80.85%) | 520.2 | 5.14 | 6,000 / 6,000 |
| Uniform MCTS + Greedy | — | 1,200 / 1,200 (100.00%) | 594 / 800 (74.25%) | 1,794 / 2,000 (89.70%) | 138.1 | 2.76 | 6,000 / 6,000 |
| GNN-MCTS (fewer-term) | `large.pt` (Lightweight fewer-term GNN) | 1,200 / 1,200 (100.00%) | 776 / 800 (97.00%) | 1,976 / 2,000 (98.80%) | 155.2 | 1.19 | 6,000 / 6,000 |
| GNN-MCTS + Greedy | `bridge.pt` (Lightweight GNN) | 1,200 / 1,200 (100.00%) | 788 / 800 (98.50%) | 1,988 / 2,000 (99.40%) | 132.9 | 3.25 | 6,000 / 6,000 |
| **GNN-MCTS (combined) + Greedy** | `large.pt` → `bridge.pt` | **1,200 / 1,200 (100.00%)** | **800 / 800 (100.00%)** | **2,000 / 2,000 (100.00%)** | **155.5** | **2.33** | **6,000 / 6,000** |
| *Earlier two-layer GNN without self-attention* (text ref.) | `joint.pt` | 1,200 / 1,200 (100.00%) | 620 / 800 (77.50%) | 1,820 / 2,000 (91.00%) | 174.1 | 4.05 | 6,000 / 6,000 |

## Commands (Run from the Unpacked Release Root)

### 1. Unified-Budget Paper Table 9 Reproduction (`run_unified_sec61.py`)

```bash
# Quick smoke check across all 6 Table 9 rows (first 8 cases, 1 seed)
python legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py --arms table8 --limit 8 --seeds 512 --workers 4

# Full 3-seed unified-budget benchmark on all 2,000 cases (all 6 Table 9 rows + earlier two-layer GNN)
python legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py --arms all --seeds 512,1024,2048 --workers 8 --output runs/sec61_unified.json
```

### 2. Current Full Pipeline (`2,000 / 2,000 = 100.0%` Verified, ~2–3 s on 8 Workers)

```bash
python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode full --workers 8 --output runs/full_2000.json
```

### 3. Legacy Principle Demos (Spinor-Basis Reduction Disabled)

```bash
# Earlier flat-Laurent greedy baseline (reproduces Table 9's 1,300/2,000 = 65.00%)
python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode legacy-greedy --workers 8

# Search-guidance climb on the 300 hard 8-substitution cases (~15 s on 8 workers: 66.3% -> 68.3% -> 79.3% -> 91.7%)
python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode ablation --class hard --workers 8 --output runs/ablation_hard300.json

# All 1,900 single-term-target cases + fresh per-case CSV (~55 s on 8 workers)
python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode ablation --class all --workers 8 --csv-out runs/per_case_1900.csv --output runs/ablation_1900.json
```

| Method | 300 hard solved to 1 term | All 1,900 solved to 1 term | 100 two-term controls | Verified |
|---|---:|---:|---:|---:|
| Weak direct (no spinor-basis red.) | 199 / 300 (66.3%) | 1,399 / 1,900 (73.6%) | 100 / 100 at 2 | 2,000 / 2,000 |
| Uniform MCTS (0 GNN) | 205 / 300 (68.3%) | 1,405 / 1,900 (74.0%) | 100 / 100 at 2 | 2,000 / 2,000 |
| V4 graph Transformer MCTS (`position_whole.pt`) | 238 / 300 (79.3%) | 1,438 / 1,900 (75.7%) | 100 / 100 at 2 | 2,000 / 2,000 |
| Self-play graph Transformer MCTS (`bridge.pt`) | 275 / 300 (91.7%) | 1,475 / 1,900 (77.6%) | 100 / 100 at 2 | 2,000 / 2,000 |
| **Current full pipeline (`fast_tree_direct`)** | **300 / 300 (100.0%)** | **1,900 / 1,900 (100.0%)** | **100 / 100 at 2** | **2,000 / 2,000** |
