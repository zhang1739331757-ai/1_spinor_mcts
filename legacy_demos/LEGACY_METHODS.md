# Earlier Demo Methods & Algorithms

[Legacy Demos Index](README.md) · [Main README](../README.md) · [Paper Reproduction Index](../examples/paper_reproduction.md)

> **Performance note**: The current full pipeline and bundled V4 / Dual Zero models achieve substantially higher performance than the earlier local-identity solver summarized here. These earlier methods are retained solely to illustrate plateau-escape principles and reproduce historical manuscript ablations.

Several demonstration examples in the accompanying manuscript (Sections 4.2, 4.5, and 6.1) intentionally run with **spinor-basis reduction disabled**, or report an earlier local-identity solver, in order to illustrate why greedy algebraic simplification can stall at local plateaus and how MCTS guided by a neural network escapes them. This note briefly summarizes what those earlier methods do in code.

## 1. Earlier Greedy Simplification (`rule_closure` / `spinor_mcts.rewrite.closure`)

Used in the 100-term demo (Section 4.2, Eq. (26)) and the `1,300 / 2,000` (`65.00%`) greedy baseline in Section 6.1 (Table 9):

- Operates on a flat sparse Laurent polynomial in spinor brackets (without spinor-basis reduction or multi-term denominator factorization).
- In each round, it scans every term for applicable local Schouten and momentum-conservation rewrites whose replacement monomials overlap with terms already present in the expression, and scores each rewrite by its immediate term-count gain (`support_terms - nonzero_result_terms`).
- It greedily selects a maximal set of disjoint positive-gain rewrites, applies them simultaneously, collects identical terms, and repeats until no single-step positive-gain rewrite remains (a plateau).
- On the 100-term example (`case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json`), this exact procedure reproduces the paper's sequence `100 -> 41 -> 28 -> 18 -> 16 -> 14 -> 13 -> 12 -> 11`.
- On the 2,000 constructed five-point expressions (`case_sec61_fivepoint_2000/inputs/constructed_2000_sources.jsonl.gz`), it reproduces `1,300 / 2,000` (`65.00%`: `1,200/1,200` standard + `100/100` irreducible two-term controls, `0/300` hard, `0/400` hard control failures).

## 2. Earlier 100-Term Non-Monotonic Demo (Section 4.2)

- After the local greedy closure above stops at the 11-term plateau, a bounded depth-two search over Schouten and momentum-conservation rewrites allows one temporary term-increasing step (`11 -> 12 -> 11`) that unlocks further local closure all the way to one term.
- In the current codebase, enabling spinor-basis reduction (`--preset fast_tree_direct`) collapses the same 100-term input directly to one term in ~0.08 s without search.

## 3. Earlier 2,000-Expression Search Comparison (Section 6.1, Table 9)

- Built on top of the local greedy closure above (spinor-basis reduction disabled) with an earlier candidate-scoring policy–value network and 3-seed MCTS (`24` simulations per plateau, depth `3`, up to `16` plateau episodes).
- All differences across methods arise on the 300 eight-substitution hard expressions: greedy closure solves `0/300` (`1,300/2,000 = 65.00%`), uniform MCTS solves `59/300` (`1,359/2,000 = 67.95%`), and the selected GNN-MCTS model solves `293/300` (`1,593/2,000 = 79.65%`; an earlier checkpoint reaches `300/300`, `1,600/2,000 = 80.00%`).
- Exact per-case records for the current codebase on the same 2,000 inputs are stored in [`case_sec61_fivepoint_2000/results/per_case_2000_results.csv`](case_sec61_fivepoint_2000/results/per_case_2000_results.csv) and [`case_sec61_fivepoint_2000/results/summary_2000_v204.json`](case_sec61_fivepoint_2000/results/summary_2000_v204.json), where enabling spinor-basis reduction solves all `1,900/1,900` single-term targets and preserves all `100/100` irreducible two-term controls (`2,000/2,000 = 100.00%`, independently verified in ~2–3 s on 8 CPU workers).

## 4. Earlier One- and Two-Loop Cut Plateau Demo (Section 4.5)

- Disables spinor-basis reduction and polynomial factorization so that local closure stalls at 4 terms (one-loop) and 18 terms (two-loop), then runs MCTS with a frozen policy network trained solely on constructed mathematical spinor identities (without loop-level data) to reach 2 and 6 terms, respectively.
- In the current codebase, enabling spinor-basis reduction (`--preset cascade_gnn_default`) collapses both `examples/inputs/loop1_cut_4g.json` (64 terms) and `examples/inputs/loop2_cut_4g.json` (128 terms) directly to one term in under 2 s.
