# Paper Benchmark & Reproduction Index · 论文算例复现索引

[Quickstart](../README.md) · [Examples Guide](README.md) · [Reference](reference.md)

This index maps the main benchmark claims in the accompanying paper (*Machine-learning-guided simplification of spinor-helicity expressions*, [arXiv:2612.37832](https://arxiv.org/abs/2612.37832)) to what can be run **directly from this self-contained v2.0.6 release** versus what requires **extended search budgets or external benchmark downloads**.

> **Note on timings**: Wall-clock figures depend on CPU/GPU hardware and whether inline replay verification is included. Always verify equivalence and domain validity via `spinor-simplify verify`, rather than matching wall-clock seconds.

---

## 1. Directly Reproducible from Bundled Examples (`examples/inputs/`)

Run from the unpacked `spinor-simplify-2.0.6/` release directory:

| Paper Example / Case | Bundled Input | Command | Expected Verified Result |
|---|---|---|---|
| **Schouten identity quickstart** | Inline `--expr` | `spinor-simplify simplify --expr "<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>" --labels 1,2,3,4 --preset fast_tree_direct` | `T`: 3 → 0, `C`: 11 → 1, `endpoint_text: "0"`, `verified_common_domain: true` |
| **4-point & 5-point trees (incl. FeynCalc)** | `examples/inputs/tree4_mhv.json`, `tree5_mhv.json`, `feyncalc5.json` | `spinor-simplify simplify --input examples/inputs/feyncalc5.json --preset fast_tree_direct --output runs/fc5 && spinor-simplify verify runs/fc5 examples/inputs/feyncalc5.json` | `tree4`: 2→1 (`C` 45→15); `tree5`: 30→1 (`C` 1,126→17); `feyncalc5`: 60→1 (`C` 1,518→20), 0 GNN forwards |
| **5-point factorised-rational ($E_{579}$, Sec. 4.3)** | `examples/inputs/tree5_mhv_579.json.gz` | `spinor-simplify simplify --input examples/inputs/tree5_mhv_579.json.gz --preset fast_tree_direct --output runs/e579 && spinor-simplify verify runs/e579 examples/inputs/tree5_mhv_579.json.gz` | `T`: 579 → 1, `C`: 8,994 → 17 (direct simplification, 0 GNN forwards, ~0.3 s) |
| **6-gluon MHV tree** | `examples/inputs/tree6_mhv_full.json.gz` | `spinor-simplify simplify --input examples/inputs/tree6_mhv_full.json.gz --preset cascade_pole_bridge --output runs/mhv6 && spinor-simplify verify runs/mhv6 examples/inputs/tree6_mhv_full.json.gz` | `T`: 3,033 → 1, `C`: 76,817 → 20 (direct simplification, 0 GNN forwards) |
| **6-point non-YM scalar derivative** | `examples/inputs/six_derivative.json` | `spinor-simplify simplify --input examples/inputs/six_derivative.json --preset cascade_pole_bridge --no-search --output runs/six_deriv && spinor-simplify verify runs/six_deriv examples/inputs/six_derivative.json` | `T`: 24 → 7, `C`: 205 → 142 (direct simplification) |
| **6-gluon NMHV `---+++` (short demo)** | `examples/inputs/tree6_nmhv_split.json.gz` | `spinor-simplify simplify --input examples/inputs/tree6_nmhv_split.json.gz --preset cascade_pole_bridge --max-rounds 2 --root-visits 20 --horizon 3 --round-seconds 30 --output runs/nmhv6_demo && spinor-simplify verify runs/nmhv6_demo examples/inputs/tree6_nmhv_split.json.gz` | `T`: 634 → ~107–109, `C`: 17,430 → ~1,867–1,902 (budget-dependent observation; see Section 2 for 7,200 s paper table) |
| **1-loop & 2-loop 4-gluon cuts (short demos)** | `examples/inputs/loop1_cut_4g.json`, `loop2_cut_4g.json` | `spinor-simplify simplify --input examples/inputs/loop1_cut_4g.json --preset cascade_gnn_default --no-exact-chart --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15 --output runs/loop1 && spinor-simplify verify runs/loop1 examples/inputs/loop1_cut_4g.json` | 1-loop: `T` 64 → 12 (`C` 327 → 88); 2-loop: `T` 128 → 24 (`C` 418 → 121). See Section 2 for multi-round paper runs (64→4→2 and 128→18→6) |
| **3-loop 5-point parametric cuts (`list12` & mini demo)** | `examples/inputs/loop3_5pt_list12.json.gz`, `loop3_5pt_parametric.json` | `spinor-simplify simplify --input examples/inputs/loop3_5pt_list12.json.gz --preset loop_infinity_closure --output runs/list12 && spinor-simplify verify runs/list12 examples/inputs/loop3_5pt_list12.json.gz --seconds 120` | `list12`: `T` `null` → 1, `C` 138,482 → 49 (all 5 parameters eliminated, 0 GNN forwards); mini demo: `T` 8 → 2, `C` 53 → 31 |
| **3-loop 5-point 134,577-term cut (`list2`, Fig. 5(f))** | `specialized_preprocess/list_cut/inputs/loop3_5pt_list2_134577.json.gz` | `python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode direct-then-template --stop-at-85 --output runs/list2_85 --device cpu` | Chained pipeline (optional `sympy>=1.12`): template-free direct `134,577 → 1,889` (~153 s CPU) + isolated $\mathcal{N}=4$ cut preprocessing certified over $\mathbb{Q}$ `1,889 → 85` (~3.1 s CPU, `C: 1,245,356 → 234`); omit `--stop-at-85` to continue with GNN-MCTS `85 → 9` |
| **3-loop 5-point 85-term plateau escape** | `examples/inputs/loop3_5pt_plateau85.json` | `spinor-simplify simplify --input examples/inputs/loop3_5pt_plateau85.json --preset three_loop_plateau_escape --output runs/list2_p85 && spinor-simplify inspect runs/list2_p85 --full && spinor-simplify verify runs/list2_p85 examples/inputs/loop3_5pt_plateau85.json` | Target-blind V4 GNN-MCTS: `T`: 85 → 9 (`C`: 234 → 163, surpasses the historical 12-term endpoint in ~54–71 s on CPU, 485 GNN forwards, verified) |
| **100-term MHV demo ($E_{100}$, Sec. 4.2)** | `legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json`, `e100_plateau11.json` | `spinor-simplify simplify --input legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json --preset fast_tree_direct --output runs/e100 && spinor-simplify verify runs/e100 legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json` | Full pipeline: `T` 100 → 1 (`C` 2,342 → 17, ~0.08 s). Legacy/principle demo (`legacy_demos/case_sec42_e100_nonmonotonic/run_e100_demo.py`): Eq. (26) greedy `100 → … → 11` & controlled escape `11 → 4` |

---

## 2. Long-Budget & Historical Paper Tables (Scope & Provenance Notes)

The release archive is kept lightweight (~7 MB) and therefore does **not** bundle multi-gigabyte historical training sets or multi-hour benchmark trajectories. The exact scope of the longer paper tables is:

1. **Four-configuration 6-gluon NMHV continuation table (700 → 531 learned vs. 610 uniform)**:
   - Starting from four independently verified intermediate endpoints (`82`, `190`, `236`, `192` terms; total `700`), the long-budget continuation used the bundled V4 checkpoint (`position_whole.pt`, SHA-256 `62e1a13c...`) with up to `7,200 s` and `8,192` root visits per arm (`--preset sixpoint_large_budget` / `cascade_v4_gpu` style root exploration).
   - Short-budget smoke reproduction on `---+++` (`634` terms) is bundled as `examples/inputs/tree6_nmhv_split.json.gz`.
2. **1-loop (64 → 4 → 2) and 2-loop (128 → 18 → 6) four-gluon cuts**:
   - The source packets are bundled (`loop1_cut_4g.json`, `loop2_cut_4g.json`). Reaching the paper's 2-term and 6-term endpoints requires running multi-round GNN-MCTS beyond the 1-round quickstart budget (or enabling spinor-basis reduction for direct 1-term closure).
3. **3-loop 5-point three-vertex quintuple cut (`list2`: 134,577 → 85 → 12 terms)**:
   - Note that the bundled `loop3_5pt_list12.json.gz` is one of the five four-vertex cuts (reducing directly to 1 term with 0 GNN forwards), distinct from the three-vertex `list2` cut (134,577 → 85 staged preparation + historical frozen-model GNN-MCTS 85 → 12).
   - When an external `list2` source file is supplied via `SPINOR_FULL_LIST2_PATH`, `pytest tests/test_loop_and_three_loop.py` executes the optional parametric-grouping and domain-audit smoke test.
4. **Section 6.1 — 2,000 constructed five-particle expressions (Table 9, unified `10 × 480`, depth `≤ 3`, 3 seeds, spinor-basis reduction disabled)**:
   - All 2,000 source packets are bundled in `legacy_demos/case_sec61_fivepoint_2000/inputs/constructed_2000_sources.jsonl.gz` together with the standalone reproduction script `legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py` and archived full-run summary `results/unified_budget_10x480_summary.json`:
     - `Greedy`: `74.95%` (Simple `100.00%`, Complex `37.38%`, `0.01 s`)
     - `Uniform MCTS (fewer-term)`: `80.85%` (Simple `97.08%`, Complex `56.50%`, `5.14 s`)
     - `Uniform MCTS + Greedy`: `89.70%` (Simple `100.00%`, Complex `74.25%`, `2.76 s`)
     - `GNN-MCTS (fewer-term)` (`large.pt`, Lightweight fewer-term GNN): `98.80%` (Simple `100.00%`, Complex `97.00%`, `1.19 s`)
     - `GNN-MCTS + Greedy` (`bridge.pt`, Lightweight GNN): `99.40%` (Simple `100.00%`, Complex `98.50%`, `3.25 s`)
     - `GNN-MCTS (combined) + Greedy`: **`100.00%`** (Simple `100.00%`, Complex `100.00%`, `2.33 s`, `6,000/6,000` runs verified)
     - Earlier two-layer message-passing GNN without self-attention (`joint.pt`): `91.00%` (Complex `77.50%`, `4.05 s`)
   - With spinor-basis reduction enabled (`run_ablation_benchmark.py --mode full`), direct simplification solves all `2,000/2,000` cases in ~2–3 s on 8 CPU workers.
5. **Appendix E — Model variants & fast combined-search checks (`dynamic_dual_gnn`)**:
   - The three active GNN models in the paper map directly to `position_whole.pt` (**Main GNN**, 893,187 params, 33.3% synthetic loop-cut families), `bridge.pt` (**Lightweight GNN**, 40,801 params, 0% loop), and `large.pt` (**Lightweight fewer-term GNN**, 41,185 params, 0% loop); the earlier two-layer GNN without self-attention is `joint.pt` (15,891 params).
   - Automatic switching from the Main GNN to the Lightweight models is enabled via `--preset dynamic_dual_gnn` (and `dynamic_dual_gnn_practical`), reducing `examples/inputs/tree6_nmhv_split.json.gz` (`---+++`, 634 terms) from 99 terms (Main GNN) down to **86 verified terms** within 200 s.
   - Cryptographic train–test disjointness across all 54,883 benchmark expressions (`0` overlaps) is archived in `reports/COMPLIANCE_AND_ISOLATION_AUDIT.json` and `legacy_demos/case_sec61_fivepoint_2000/results/train_test_disjointness_audit.json`.

---

## 3. Target-Blind Dual Zero Self-Play & Extended Multi-Loop Cut Benchmarks (v2.0.2+)

1. **Reproducible from-scratch self-play (`python -m spinor_simplify.training.zero_train`)**:
   - Trains two independent Graph-Transformer policy–value experts (`bridge` and `large`) purely from random initialization on synthetic source-only plateaus (zero reference answers, zero physics templates), with exact symbolic replay certification and held-out arena promotion.
   - Verified held-out gains (32 plateaus per series, equal budget of 6 root visits, 0 censored, byte-for-byte isolated reproduction confirmed):
     - **Bridge series** (416 initial plateau terms; direct = 0/32): uniform MCTS unlocks 19/32 ($\Delta T = 32, \Delta C = 204$), random-init unlocks 21/32 ($\Delta T = 36$), self-play trained Bridge unlocks **31/32** ($\Delta T = 84, \Delta C = 541$; **29W–3L–0T vs. uniform**; policy-only **32/32**, $\Delta T = 85$).
     - **Large series** (2,405 initial plateau terms; direct = 0/32): uniform MCTS reduces 21/32 ($\Delta T = 32, \Delta C = 125$), random-init reduces 0/32 ($\Delta T = 0$), self-play trained Large reduces **30/32** ($\Delta T = 56, \Delta C = 314$; **28W–3L–1T vs. uniform**; policy-only **32/32**, $\Delta T = 59$).
   - Ready-to-run bundled check on the 6-point NMHV packet:
     ```bash
     spinor-simplify simplify --input examples/inputs/tree6_nmhv_split.json.gz --config examples/configs/dual_zero_bridge.json --output runs/nmhv6_zero
     spinor-simplify verify runs/nmhv6_zero examples/inputs/tree6_nmhv_split.json.gz
     ```
2. **Extended 3-loop 5-point cut series (`list1`–`list13`, 2,027,480 total terms)**:
   - Combining general sparse coordinate charts, native bracket dictionaries, and delayed-pole Euclidean division (`spinor_simplify.direct.sparse_chart`) with whole-expression guarded direct acceptance reduces five cases (`list8`–`list12`) directly to **1 term** and reduces all 13 cases to 818,998 terms.
   - Adding equal-budget self-play Bridge GNN-MCTS further reduces total terms to **809,442** ($-9{,}556$ vs. direct; $-8{,}669$ vs. equal-budget uniform MCTS at 818,111; 6W–1T–1L on the 8 non-trivial cuts, 1,581 real GNN forwards, 28 selected actions), including reducing `list4` (70,458 → 2) and specifically unlocking `list13` from the 4-term direct/uniform plateau down to **2 terms**.

---

## 4. Three-Network Hierarchical Dynamic Routing & Equal-Budget Controlled Re-Tests (v2.0.6)

Version 2.0.6 unifies three specialized neural network families under strict target-blind dynamic routing (`dynamic_triple_gnn`, with exact zero-GNN equal-budget control `dynamic_triple_uniform_control`):
1. **Macro Pole-Group Policy-Value Network (`macro_pole.pt`, 82,191 params)**: edge-biased Transformer trained on a 4-level synthetic multi-pole curriculum (zero physical amplitudes) that schedules pole-group contractions, charts, closures, ring factoring, and non-monotonic `merge_pair` actions with independently replayable `macro_pole` proofs.
2. **V4 Graph-Transformer Bridge (`position_whole.pt`, 893,187 params)**: bridges large post-direct plateaus into direct tools.
3. **Dual Zero Short-Reward Networks (`bridge.pt` 40,801 params + `large.pt` 41,185 params)**: handle residual plateaus via bridged and pure multi-move native search.

Key equal-budget controlled results (100% independently replayed and exact-common-domain certified):
- **Synthetic Macro-Pole 64-case test set (`L1`–`L4`)**: Stage-2 Learned Macro-MCTS (24 transitions) solves **64/64** in 2.47 s mean (L4: 1.50 s), vs. 1× Uniform **52/64** (3.13 s), 4× Uniform (96 transitions) **62/64** (11.46 s, L4: 14.37 s), and uncapped Greedy **64/64** (3.48 s, L4: 61.3 transitions / 4.81 s — 2.6× more transitions, 3.2× slower).
- **Zero-shot physical 6-gluon NMHV transfer (24 sims, 4 amplitudes, 3,534 input terms)**: `macro_pole.pt` beats equal-budget Uniform Macro-MCTS on **4/4** amplitudes (`275/342/494/290` = **1,401** terms vs. `330/406/788/612` = **2,136** terms; −735 terms with 16 neural forwards).
- **6-gluon NMHV 200 s cold-start equal budget (4 amplitudes)**: Direct `1,030` → Uniform Triple `952` → V4-only `922` → **Triple Dynamic `908`** (including `FC6_NMHV_split`: `634 → 76` in 197.6 s with all three networks active: `M=3, V4=221, DZ=623`, vs. V4-only `99` and Uniform `105`).
- **1-loop & 2-loop 4-gluon cuts (`exact_chart=False`, 3 seeds, 90 s)**: 1-loop (`64 → 12` greedy): V4-only `12/12/12`, Uniform `3/12/7`, **Dynamic `1/2/1`** (2/3 single-term closures without `exact_chart` in ~13.3 s); 2-loop (`128 → 24` greedy): Uniform `24/24/24`, V4-only `24/24/24`, **Dynamic `12/13/5`** (3/3 escapes).
- **3-loop 5-point 85-term plateau (3 seeds, 180 s equal budget)**: Uniform `61/85/61` (median `61`) vs. V4/Dynamic **`9/40/9`** (median `9` terms in 54–60 s).
- **Section 6.1 2,000 constructed 5-point expressions (`exact_chart=False`, strict unified `10 × 480` budget, 3 seeds)**: Greedy `74.95%`, Uniform Pure `80.85%`, Uniform Bridge `89.70%`, Legacy GNN Bridge `91.00%`, Dual Zero Large Pure `98.80%`, Dual Zero Bridge `99.40%`, **Dual Zero Cascade `100.00%` (2,000/2,000 majority; 6,000/6,000 runs verified)**.
- **Section 6.2 7 orbit-excluded 5-gluon MHV expressions (`exact_chart=False`, 3 seeds, 90 s equal budget)**: Greedy `532` terms, V4-only `532`, Uniform Dynamic median `435`, **Dual Dynamic median `242` (7/7 strict wins; best `194`; `orbit_004` closes to `1` term without `exact_chart`)**.
