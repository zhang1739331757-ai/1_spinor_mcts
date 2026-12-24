# Specialized Preprocessing Scripts (`specialized_preprocess/`)

[Quickstart](../README.md) · [Examples Guide](../examples/README.md) · [Paper Reproduction Index](../examples/paper_reproduction.md) · [Legacy Demos](../legacy_demos/README.md)

This directory holds **specialized, domain-specific preprocessing workflows** that are intentionally kept separate from the general target-blind `spinor-simplify simplify` solver and training pipelines.

---

## Three-Loop Five-Point $\mathcal{N}=4$ Quintuple Cut (`list_cut/`)

Reproduces the historical three-vertex five-cut-line preprocessing step of **Section 4.6** (`list2`, Fig. 5(f)): reducing the bundled 134,577-term five-parameter input (`inputs/loop3_5pt_list2_134577.json.gz`) to the certified **85-term ($C = 234$)** representation with exact parameter elimination ($c_1=\dots=c_5=0$), exact zero-difference verification, and a 55-guard nonempty common-domain witness.

> **Important scope & trust boundary**:
> - This script performs **explicit historical $\mathcal{N}=4$ state-sum reconstruction and exact equivalence certification** for registered three-vertex cuts. Its output uses schema `known-list-cut-v1` (rejected by the standard blind packet loader) and is **not** counted as target-blind forward discovery or training supervision.
> - Requires optional `sympy>=1.12` (`python -m pip install ".[list-cut]"` or `python -m pip install "sympy>=1.12"`).
> - The core `Simplifier.simplify()` pipeline, built-in presets, and training commands have **zero dependency** on `known_cut_addon/`.

### Commands (Run from the Unpacked Release Root)

```bash
# 1. Recommended staged pipeline: generic direct FIRST (134,577 -> 1,889), then cut-template + Q zero proof (1,889 -> 85 in ~3.1 s), then generic GNN-MCTS (85 -> 9)
#    Add --stop-at-85 to stop right at the certified 85-term plateau (~156 s CPU total including verification).
python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode direct-then-template --stop-at-85 --output runs/list2_direct_to_85 --device cpu
python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode direct-then-template --output runs/list2_direct_to_9 --device cpu

# 2. Fastest two-stage mode (134,577 -> 24,700 -> 85 -> 9, ~99 s CPU):
python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode template-direct --output runs/list2_fast_to_9 --device cpu

# 3. 100% template-free generic direct only (134,577 -> 1,889 verified terms, no sympy required):
python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode generic-direct-only --output runs/list2_generic_only

# 4. Automatic method-switching router across trees, 1L/2L/3L cuts (opt-in --allow-cut-template for large 3-vertex parametric cuts):
python scripts/auto_simplify.py --input specialized_preprocess/list_cut/inputs/loop3_5pt_list2_134577.json.gz --allow-cut-template --stop-at-85 --output runs/auto_list2_85 --device cpu

# Or run Stage 1 (cut-template preproc) and Stage 2 (GNN-MCTS plateau escape) separately:
python specialized_preprocess/list_cut/run_list_cut_preprocess.py --output runs/list2_preproc
python specialized_preprocess/list_cut/run_list_cut_preprocess.py --verify runs/list2_preproc
spinor-simplify simplify --input examples/inputs/loop3_5pt_plateau85.json --preset three_loop_plateau_escape --output runs/list2_p85
spinor-simplify verify runs/list2_p85 examples/inputs/loop3_5pt_plateau85.json
```

### Files in `specialized_preprocess/list_cut/`

| Path | Description |
|---|---|
| [`run_list_cut_preprocess.py`](list_cut/run_list_cut_preprocess.py) | Cross-platform launcher wrapping `spinor-simplify preprocess-list-cut` with `known_cut_addon/` |
| [`inputs/loop3_5pt_list2_134577.json.gz`](list_cut/inputs/loop3_5pt_list2_134577.json.gz) | Bundled 134,577-term five-parameter `list2_blind_X` source packet (~102 KiB) |
| [`known_cut_addon/`](list_cut/known_cut_addon/pyproject.toml) | Isolated optional `spinor-known-cut` package implementing registered historical $\mathcal{N}=4$ cut sewing |
| [`KNOWN_LIST_CUT.zh.md`](list_cut/KNOWN_LIST_CUT.zh.md) | Detailed Chinese derivation, cyclic leg ordering, 4+77+4 branch count, and trust-boundary note |
