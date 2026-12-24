# Legacy & Principle-Illustration Demos (`legacy_demos/`)

[Quickstart](../README.md) · [Examples Guide](../examples/README.md) · [Paper Reproduction Index](../examples/paper_reproduction.md) · [Earlier Demo Methods](LEGACY_METHODS.md)

> **Important Note on Model & Pipeline Performance (新旧模型与流程说明)**:
> The **current full pipeline** (with spinor-basis reduction enabled) and the **current bundled V4 Graph-Transformer & Dual Zero self-play models** deliver **substantially higher simplification performance** than the legacy local-identity solver and earlier GNN checkpoints reported in the pedagogical/ablation sections of the manuscript.
>
> The case folders below intentionally disable spinor-basis reduction or invoke the earlier flat-Laurent greedy closure **solely to illustrate plateau-escape principles and reproduce historical manuscript ablations**. For everyday research use, always prefer the main presets in [README.md](../README.md).

---

## Organized by Manuscript Case

| Folder | Manuscript Section | Purpose & Comparison vs. Current Pipeline |
|---|---|---|
| [`case_sec42_e100_nonmonotonic/`](case_sec42_e100_nonmonotonic/README.md) | **Section 4.2** ($E_{100}$, Eq. (26)) | Reproduces the legacy greedy closure sequence (`100 → 41 → … → 11`) and controlled plateau escape (`11 → 6`). Current `fast_tree_direct` collapses `E_100` directly `100 → 1` in ~0.08 s. |
| [`case_sec45_loop_cut_plateaus/`](case_sec45_loop_cut_plateaus/README.md) | **Section 4.5** (Table 5, 1- & 2-loop 4g cuts) | Uses `--no-exact-chart` to isolate MCTS plateau escape on `loop1_cut_4g.json` and `loop2_cut_4g.json`. Current `cascade_gnn_default` collapses both directly to `1` term in < 2 s. |
| [`case_sec61_fivepoint_2000/`](case_sec61_fivepoint_2000/README.md) | **Section 6.1** (Table 9, 2,000 5-pt expressions) | Reproduces the legacy greedy baseline (`1,300/2,000 = 65.00%`) and controlled weak-direct search climb (`66.3% → 68.3% → 79.3% → 91.7%` on 300 hard cases), alongside full per-case CSV records where current `fast_tree_direct` solves `2,000/2,000 (100.0%)`. |

See [LEGACY_METHODS.md](LEGACY_METHODS.md) for concise algorithm notes on the earlier local-identity solver.
