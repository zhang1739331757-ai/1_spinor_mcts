# Case: Section 4.2 — 100-Term Non-Monotonic Demo ($E_{100}$)

[Legacy Demos Index](../README.md) · [Main README](../../README.md) · [Earlier Demo Methods](../LEGACY_METHODS.md)

> **Performance note**: The current full pipeline (`--preset fast_tree_direct`) collapses `e100_five_gluon_mhv.json` directly from **100 terms to 1 term in ~0.08 s** with 0 GNN forwards. The legacy greedy-closure and weak-direct commands below intentionally disable spinor-basis reduction solely to illustrate non-monotonic plateau escape (Eq. (26) in the manuscript).

## Commands (Run from the Unpacked Release Root)

### 1. Current Full Pipeline (Recommended for Real Use — 100 → 1 in ~0.08 s)

```bash
spinor-simplify simplify --input legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json --preset fast_tree_direct --output runs/sec42_e100_full
spinor-simplify inspect runs/sec42_e100_full --full
spinor-simplify verify runs/sec42_e100_full legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json
```

Expect `T: 100 -> 27 -> 1`, `C: 2,342 -> 525 -> 17`, `0` GNN forwards, and `accepted: true`.

### 2. Legacy Principle Demo (Eq. (26) Greedy Sequence `100 → … → 11` & Controlled Plateau Escape)

Run the all-in-one side-by-side comparison script (~3 s):

```bash
python legacy_demos/case_sec42_e100_nonmonotonic/run_e100_demo.py
```

Or run the individual weak-direct CLI configs on the 11-term plateau (`e100_plateau11.json`), where greedy and uniform MCTS stall at 11 terms while the bundled self-play Dual Zero Bridge model escapes to 6 verified terms:

```bash
spinor-simplify simplify --input legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_plateau11.json --config legacy_demos/case_sec61_fivepoint_2000/configs/weak_greedy_direct.json --output runs/e100_p11_greedy
spinor-simplify verify runs/e100_p11_greedy legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_plateau11.json

spinor-simplify simplify --input legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_plateau11.json --config legacy_demos/case_sec61_fivepoint_2000/configs/weak_dual_zero_bridge.json --output runs/e100_p11_learned
spinor-simplify inspect runs/e100_p11_learned --full
spinor-simplify verify runs/e100_p11_learned legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_plateau11.json
```
