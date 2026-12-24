# Case: Section 4.5 — One- and Two-Loop Four-Gluon Cut Plateau Demos (Table 5)

[Legacy Demos Index](../README.md) · [Main README](../../README.md) · [Earlier Demo Methods](../LEGACY_METHODS.md)

> **Performance note**: With spinor-basis reduction enabled (`--preset cascade_gnn_default`), the current pipeline collapses both `examples/inputs/loop1_cut_4g.json` (64 terms) and `examples/inputs/loop2_cut_4g.json` (128 terms) directly to **1 verified term** in under 2 s without search. The `--no-exact-chart` commands below disable spinor-basis reduction solely to isolate MCTS behavior on loop-cut plateaus (illustrating the tree-to-loop generalization principle in Section 4.5).

## Commands (Run from the Unpacked Release Root)

### 1. Current Full Pipeline (Direct 1-Term Closure, < 2 s Each)

```bash
spinor-simplify simplify --input examples/inputs/loop1_cut_4g.json --preset cascade_gnn_default --output runs/sec45_loop1_direct
spinor-simplify verify runs/sec45_loop1_direct examples/inputs/loop1_cut_4g.json

spinor-simplify simplify --input examples/inputs/loop2_cut_4g.json --preset cascade_gnn_default --output runs/sec45_loop2_direct
spinor-simplify verify runs/sec45_loop2_direct examples/inputs/loop2_cut_4g.json
```

### 2. Legacy / Restricted-Pipeline MCTS Isolation (`--no-exact-chart`)

```bash
# One-loop 4-gluon cut (64 -> 12 after direct, further reduced by V4 GNN-MCTS)
spinor-simplify simplify --input examples/inputs/loop1_cut_4g.json --preset cascade_gnn_default --no-exact-chart --max-rounds 4 --root-visits 32 --horizon 3 --round-seconds 20 --output runs/sec45_loop1_nochart
spinor-simplify inspect runs/sec45_loop1_nochart --full
spinor-simplify verify runs/sec45_loop1_nochart examples/inputs/loop1_cut_4g.json

# Two-loop 4-gluon cut (128 -> 24 after preprocessing; increase --max-rounds / --root-visits for deeper search)
spinor-simplify simplify --input examples/inputs/loop2_cut_4g.json --preset cascade_gnn_default --no-exact-chart --max-rounds 1 --root-visits 10 --horizon 2 --round-seconds 15 --output runs/sec45_loop2_nochart
spinor-simplify inspect runs/sec45_loop2_nochart --full
spinor-simplify verify runs/sec45_loop2_nochart examples/inputs/loop2_cut_4g.json
```

Notice that on `loop2_cut_4g.json` under the short 1-round / 10-visit budget, V4 records 2 GNN forwards and 0 selected search actions (the `128 → 24` reduction comes from preprocessing). Reaching the historical 2-term (one-loop) and 6-term (two-loop) endpoints without spinor-basis reduction requires extended multi-round search budgets.
