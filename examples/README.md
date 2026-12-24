# Examples and Input Formats

[Quickstart](../README.md) · [Output, Attribution & Training](reference.md) · [Paper Reproduction Index](paper_reproduction.md)

**Starting directory**: Run all commands below from the unpacked `spinor-simplify-2.0.6/` release root (or unpacked sdist `spinor_simplify-2.0.6/` root), where `examples/inputs/tree4_mhv.json` exists. A standalone `.whl` install does not bundle `examples/` — pass your own packet file or use the wheel quickstart in [README.md](../README.md). Always use a fresh `--output` directory per run.

## Four Shortest Walkthroughs

**1. Small four-point tree (fastest file smoke test, < 1 s).** Direct algebra reduces 2 terms to 1 (`C`: 45 → 15) with 0 GNN forwards:

```bash
spinor-simplify simplify --input examples/inputs/tree4_mhv.json --preset fast_tree_direct --output runs/tree4
spinor-simplify inspect runs/tree4 --full
spinor-simplify verify runs/tree4 examples/inputs/tree4_mhv.json
```

**2. Six-point MHV tree (large direct reduction, ~5–8 s).** Preprocessing leaves 666 terms; spinor-basis reduction (`exact_chart`) reduces them to 1 term (`C`: 76,817 → 20) with 0 GNN forwards:

```bash
spinor-simplify simplify --input examples/inputs/tree6_mhv_full.json.gz --preset cascade_pole_bridge --output runs/mhv6
spinor-simplify inspect runs/mhv6 --full
spinor-simplify verify runs/mhv6 examples/inputs/tree6_mhv_full.json.gz
```

**3. One round of GNN-MCTS search (`tree6_opaque.json`).** Direct algebra stops at 176 terms (`C = 3,919`). One V4 search round (8 visits, 4 forwards) reduces it further to `T = 172`, `C = 3,825` (compared with `176 / 3,855` under equal-budget `cascade_uniform_control`):

```bash
spinor-simplify simplify --input examples/inputs/tree6_opaque.json --preset cascade_gnn_default --max-rounds 1 --root-visits 8 --horizon 2 --round-seconds 20 --output runs/opaque
spinor-simplify inspect runs/opaque --full
spinor-simplify verify runs/opaque examples/inputs/tree6_opaque.json
```

**4. Three-loop five-point parametric cut (`list12`, ~45–90 s).** Four momentum relations and five scalar parameters `x1[1..5]`. Preprocessing eliminates all five parameters and leaves 1 term (`C`: 138,482 → 49, 0 GNN forwards):

```bash
spinor-simplify simplify --input examples/inputs/loop3_5pt_list12.json.gz --preset loop_infinity_closure --output runs/list12
spinor-simplify verify runs/list12 examples/inputs/loop3_5pt_list12.json.gz --seconds 120
spinor-simplify inspect runs/list12 --full
```

---

## Key Terms & Filename Guide

- **`T` (expanded term count)**: Laurent terms in free spinor brackets (composite denominators kept factored; `null` if capped). Smaller is shorter.
- **`C` (structural complexity)**: expanded expression-tree node count. Smaller is more compact.
- **Spinor-basis reduction (`exact_chart`)**: exact `python-flint` rational-function rewriting tool.
- **`V4` (GNN-MCTS search)**: bundled Graph-Transformer model (`PositionModelV4`) guiding MCTS when direct tools stop improving under the current budget.

| Name | Meaning |
|---|---|
| `4g` | Four external gluons (internal loop legs increase the total label count) |
| `list12` | Case identifier for a 3-loop 5-point 4-vertex cut (not "12 terms") |
| `split` | Six-point NMHV amplitude with split helicities (`---+++`), supplied as one target-blind input packet |
| `opaque` | Search stress-test example where direct tools stop early (not an encrypted file) |
| `parametric` | Contains free scalar parameters (`x1[...]` or custom names); in some inputs (e.g. `list12`) all parameters are eliminated with proof |
| `FeynCalc` | Amplitude calculation package; `feyncalc5.json` is a 5-point export from it |
| `Yang–Mills` | Gauge theory; `six_derivative.json` is a non-Yang–Mills scalar derivative example |
| `generalized unitarity cut` | Expression obtained by cutting loop propagators (`cut` in filenames) |
| `plateau` | State where the algebraic tools enabled in the current run make no further improvement within budget |

---

## All 15 Bundled Inputs

Reference CPU observations on Linux x86_64 (`Python 3.10.19`, `FLINT 0.9.0`, `PyTorch 2.3.0+cpu`), each independently replayed via `verify`. The 10 direct/preprocess entries are deterministic within time/capacity bounds; the 5 search entries are budget-dependent observations. Notice that `loop2_cut_4g.json` records 2 GNN forwards and **0 selected search actions** (its entire `128 -> 24` reduction comes from preprocessing).

| Input File | Purpose | Preset & Complete Extra Options | Source `T/C` | After Direct `T/C` | Endpoint `T/C` | Visits / Fwds / Search Acts |
|---|---|---|---:|---:|---:|---:|
| [tree4_mhv.json](inputs/tree4_mhv.json) | 4-pt MHV tree (smoke) | `fast_tree_direct` | 2 / 45 | 1 / 15 | 1 / 15 | 0 / 0 / 0 |
| [tree5_mhv.json](inputs/tree5_mhv.json) | 5-pt MHV tree | `fast_tree_direct` | 30 / 1,126 | 1 / 17 | 1 / 17 | 0 / 0 / 0 |
| [feyncalc5.json](inputs/feyncalc5.json) | 5-pt FeynCalc tree | `fast_tree_direct` | 60 / 1,518 | 1 / 20 | 1 / 20 | 0 / 0 / 0 |
| [tree5_mhv_579.json.gz](inputs/tree5_mhv_579.json.gz) | 5-pt factorised-rational ($E_{579}$) | `fast_tree_direct` | 579 / 8,994 | 1 / 17 | 1 / 17 | 0 / 0 / 0 |
| [tree6_mhv_full.json.gz](inputs/tree6_mhv_full.json.gz) | Full 6-pt MHV tree | `cascade_pole_bridge` | 3,033 / 76,817 | 1 / 20 | 1 / 20 | 0 / 0 / 0 |
| [six_derivative.json](inputs/six_derivative.json) | 6-pt non-YM scalar derivative | `cascade_pole_bridge --no-search` | 24 / 205 | 7 / 142 | 7 / 142 | 0 / 0 / 0 |
| [tree6_opaque.json](inputs/tree6_opaque.json) | 6-pt search plateau example | `cascade_gnn_default --max-rounds 1 --root-visits 8 --horizon 2 --round-seconds 20` | 494 / 31,809 | 176 / 3,919 | 172 / 3,825 | 8 / 4 / 1 |
| [tree6_nmhv_split.json.gz](inputs/tree6_nmhv_split.json.gz) | 6-pt NMHV (`---+++`) multi-pole | `cascade_pole_bridge --max-rounds 2 --root-visits 20 --horizon 3 --round-seconds 30` | 634 / 17,430 | 156 / 5,208 | 107 / 1,867 | 40 / 39 / 2 |
| [loop1_cut_4g.json](inputs/loop1_cut_4g.json) | 1-loop 4-gluon cut | `cascade_gnn_default --no-exact-chart --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15` | 64 / 327 | 12 / 95 | 12 / 88 | 10 / 3 / 1 |
| [loop2_cut_4g.json](inputs/loop2_cut_4g.json) | 2-loop 4-gluon cut | `cascade_gnn_default --no-exact-chart --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15` | 128 / 418 | 24 / 121 | 24 / 121 | 10 / 2 / 0 |
| [loop1_cut.json](inputs/loop1_cut.json) | Single-term 1-loop test fixture | `loop_cut_preprocess` | 1 / 142 | 1 / 140 | 1 / 140 | 0 / 0 / 0 |
| [loop2_cut.json](inputs/loop2_cut.json) | Single-term 2-loop test fixture | `loop_cut_preprocess` | 1 / 209 | 1 / 207 | 1 / 207 | 0 / 0 / 0 |
| [loop3_5pt_parametric.json](inputs/loop3_5pt_parametric.json) | Small parametric 3-loop cut | `loop_cut_preprocess` | 8 / 53 | 2 / 31 | 2 / 31 | 0 / 0 / 0 |
| [loop3_5pt_list12.json.gz](inputs/loop3_5pt_list12.json.gz) | Full 3-loop 5-pt cut (`list12`) | `loop_infinity_closure` (`verify --seconds 120`) | `null` / 138,482 | 1 / 49 | 1 / 49 | 0 / 0 / 0 |
| [loop3_5pt_plateau85.json](inputs/loop3_5pt_plateau85.json) | 3-loop 5-pt 85-term plateau | `three_loop_plateau_escape` (~70 s CPU) | 85 / 234 | 85 / 234 | 9 / 163 | 576 / 485 / 15 |

### Specialized Preprocessing & Legacy Principle Demos

- **[specialized_preprocess/README.md](../specialized_preprocess/README.md)**: isolated historical $\mathcal{N}=4$ cut preprocessing for the bundled 134,577-term three-loop five-point cut (`loop3_5pt_list2_134577.json.gz` → certified 85 terms, $C=234$).
- **[legacy_demos/README.md](../legacy_demos/README.md)**: case-categorized legacy/principle demos for Section 4.2 (`e100_five_gluon_mhv.json`, `e100_plateau11.json`), Section 4.5 (1- & 2-loop cut plateau isolation), and Section 6.1 (2,000-expression five-point benchmark: full pipeline `1,900/1,900 → 1` in ~2–3 s on 8 CPU workers + controlled weak-direct ablation). Note that the current full pipeline and bundled V4 / Dual Zero models achieve substantially higher performance; legacy demos illustrate principles only.

### Optional Dual Zero Configs (`examples/configs/`)

Pass with `--config` (uses the bundled SHA-256-verified `bridge.pt` or `large.pt` weights):

| Config File | Route & Expert | Suitable Inputs | Quick Command |
|---|---|---|---|
| [dual_zero_bridge.json](configs/dual_zero_bridge.json) | `cascade` + `bridge.pt` | Parameter-free multi-pole plateaus (e.g. `tree6_nmhv_split.json.gz`: `225/5781 -> 217/5558`, 5 forwards) | `spinor-simplify simplify --input examples/inputs/tree6_nmhv_split.json.gz --config examples/configs/dual_zero_bridge.json --output runs/nmhv6_zero` |
| [dual_zero_large_pure.json](configs/dual_zero_large_pure.json) | `pure` native batch + `large.pt` | Parameter-free Laurent sums with zero direct tools (e.g. `feyncalc5.json`) | `spinor-simplify simplify --input examples/inputs/feyncalc5.json --config examples/configs/dual_zero_large_pure.json --output runs/fc5_pure` |
| [dual_zero_regions.json](configs/dual_zero_regions.json) | `regions` + `bridge.pt` | Disjoint subexpressions in multi-row or parametric cuts (e.g. `loop1_cut_4g.json`) | `spinor-simplify simplify --input examples/inputs/loop1_cut_4g.json --config examples/configs/dual_zero_regions.json --output runs/loop1_regions` |

---

## Python API & Building Custom Packets

Run `python examples/quickstart_simplify.py` to see start/end `T/C`, endpoint formulas, and inline replay checks. [Example script](quickstart_simplify.py)

All 15 bundled inputs in `examples/inputs/` carry `source_dag` and `source_nonzero_guards` using one of three target-blind schema strings (`blind-source-expression-v1`: 5 files; `paper-forward-input-v1`: 9 files; `spinor-source-packet-v1`: 1 file, `loop3_5pt_plateau85.json`). All three load identically: `process` metadata is stripped and answer/hint keys (`target_dag`, `answer`, `parke_taylor`, `bcfw`, `csw`, etc.) are rejected recursively.

### Custom Momentum Relation & Explicit Nonzero Guard Example

This example assumes `p1 + p2 - p3 - p4 = 0`. The parser preserves the denominator condition `<1 2> != 0`. We add the distinct assumption `[3 4] != 0` explicitly. Only add an assumption that is valid for your problem.

```python
from spinor_simplify import parse_packet, parse_expression
from spinor_simplify.core.packet import packet_from_dag
from spinor_simplify.core.io import save_packet

labels = ["1", "2", "3", "4"]
rels = [[1, 1, -1, -1]]
p = parse_packet("<3 4>/<1 2>", labels=labels, relations=rels)
g = parse_expression("[3 4]", labels=labels, relations=rels)
save_packet(packet_from_dag(p.source_dag, guards=[*p.source_nonzero_guards, g.record]), "new.json")
```

```bash
spinor-simplify inspect new.json --json
spinor-simplify simplify --input new.json --preset fast_tree_direct --output runs/new
spinor-simplify verify runs/new new.json
```

Check the momentum equation and `source_nonzero_guard_count=2`. The input already has one term, so expect zero rewrite steps (`termination: "compact_monomial"`) and a successful replay.
