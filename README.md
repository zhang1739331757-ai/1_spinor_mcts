# spinor-simplify v2.0.6

[![arXiv:2612.37832](https://img.shields.io/badge/arXiv-2612.37832-b31b1b.svg)](https://arxiv.org/abs/2612.37832) · *Machine-learning-guided simplification of spinor-helicity expressions* (G. Heinrich, Y. Xu, C. Zhang; `KA-TP-50-2026`, `P3H-26-114`)

[Examples & Input Formats](examples/README.md) · [Output, Attribution & Training](examples/reference.md) · [Paper Reproduction Index](examples/paper_reproduction.md) · [Presets & Config](configs/README.md) · [Specialized Preprocess](specialized_preprocess/README.md) · [Legacy Demos](legacy_demos/README.md)

Enter a rational expression in angle and square spinor brackets (`<i j>`, `[i j]`). The solver tries algebraic rewrites and can search for further reductions. It may keep your input unchanged. You do not need to supply a target amplitude.

Before running your own formula, check which momenta sum to zero. With four or more labels, inline `--expr` input assumes that all listed momenta sum to zero ($\sum_{i \in \text{labels}} |i\rangle[i|=0$). Do not add extra nonexistent particle labels; use a JSON packet with explicit `relations` for a different constraint, or `relations=[]` in Python for no momentum constraint. Keep the original nonzero denominator conditions.

---

## 1. Install

Requires **Python ≥ 3.10** (`python-flint ≥ 0.7.0`, `numpy ≥ 1.24.0`, `torch ≥ 2.0.0`). GPU is optional.

> **macOS note**: System `/usr/bin/python3` may be Python 3.9; check `python3 --version` and use Homebrew (`/opt/homebrew/bin/python3`), `python3.12`, or conda if needed. On Apple Silicon, `--device cpu` is often faster than `mps` for single-graph MCTS inference.

**Choose your deliverable:**
- **Full release archive (recommended for first-time users)**: `spinor-simplify-2.0.6-release.tar.gz` — includes guides, all 15 bundled examples, Dual Zero & three-network dynamic routing configs, specialized 3-loop preprocessing, categorized legacy demos, verification scripts, and CPU/CUDA reference requirement files.
- **Wheel only**: `python -m pip install ./spinor_simplify-2.0.6-py3-none-any.whl` — bundles symbolic kernels, all 13 simplifier presets, and 5 SHA-256-verified weights (no `examples/`, `specialized_preprocess/`, `legacy_demos/`, or `scripts/`; use the Wheel-only quickstart below).
- **Standard source distribution (sdist)**: `python -m pip install ./spinor_simplify-2.0.6.tar.gz` — buildable source package with `examples/`, `specialized_preprocess/`, `legacy_demos/`, `scripts/`, and `tests/` (unpack `spinor_simplify-2.0.6.tar.gz` and `cd spinor_simplify-2.0.6` to run examples or `pytest`).

From the GitHub repository (or from the unpacked release archive):

```bash
git clone https://github.com/zhang1739331757-ai/1_spinor_mcts spinor-simplify
cd spinor-simplify
# (Or, if using the release tarball: tar -xzf spinor-simplify-2.0.6-release.tar.gz && cd spinor-simplify-2.0.6)

python3 -m venv .venv   # macOS Homebrew: /opt/homebrew/bin/python3 -m venv .venv  |  Windows: python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .

# Optional: add SymPy only if you plan to run specialized_preprocess/list_cut/
# python -m pip install ".[list-cut]"

# Optional reference PyTorch index recipes (not locked lockfiles):
# python -m pip install -r requirements-cpu.txt && python -m pip install --no-deps .
# python -m pip install -r requirements-cuda.txt && python -m pip install --no-deps .
```

Check your environment, verify all 5 bundled model checksums (`all_models_verified: true`, exit code 0), and list built-in presets:

```bash
spinor-simplify doctor
spinor-simplify list-presets
```

---

## 2. Quickstart: First Run, Inspect & Independent Verify

### A. Quick Inline Check (Copy-Paste on Bash & PowerShell)

Angle brackets $\langle ij\rangle$ are written `<i j>` (or `<i,j>`) and square brackets $[ij]$ as `[i j]` (or `[i,j]`), with explicit `*`, integer powers `^`, integers and exact fractions such as `3/2`, and scalar parameters such as `c1` or `x1[1]`:

```bash
spinor-simplify simplify --expr "<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>" --labels 1,2,3,4 --preset fast_tree_direct
```

This runs inline verification on stdout without writing files. Expect `"endpoint_text": "0"`, `T: 3 -> 0`, `C: 11 -> 1`, `"termination": "reduced_prefix"`, and `"verified_common_domain": true`. (Adding `--output runs/schouten_example` seals the proof to disk.)

### B. Simplify a Bundled File, Inspect, and Independently Verify

Run from the unpacked `spinor-simplify-2.0.6/` root (**use a fresh `--output` directory for each run**):

```bash
spinor-simplify simplify --input examples/inputs/tree4_mhv.json --preset fast_tree_direct --output runs/tree4
spinor-simplify inspect runs/tree4 --full
spinor-simplify verify runs/tree4 examples/inputs/tree4_mhv.json
```

`inspect runs/tree4 --full` prints the compact stage progression and endpoint formula:

```text
Source          : T=2, C=45
After preprocess: T=2, C=25
After direct    : T=1, C=15
Final endpoint  : T=1, C=15
Search          : mode=learned, status=not_run, rounds=0, visits=0, real_gnn_forwards=0, total_steps=2
Last audit      : status=verified, accepted=True, exact_common_domain_nonempty=True (run `verify` to re-check)
Endpoint expr:
(<1 2> * (<1 4>)^(-1) * ([1 2])^(-1) * ([1 4])^(-1) * ([3 4])^(2) * -1)
```

### Reading the Result & `verify` Receipt

Read `endpoint_text` first. Compare `source` and `endpoint` for the term count `T` (Laurent terms in free brackets with composite denominators kept factored; `null` if capped) and structural size `C` (expanded expression-tree node count). In the inline Schouten example, `T` falls from 3 to 0; the zero result is reported as `reduced_prefix` because the expression changed and the endpoint has zero terms (`compact_monomial` means `T = 1`; `unchanged` means no rewrite was accepted).

For file runs, run `verify` with the original input file. Check `accepted`, `canonical_source_binding_verified`, `raw_source_file_sha256_verified`, `full_source_binding_verified`, and `exact_common_domain_nonempty` — all five should be `true` (`verify` also checks `endpoint_text` and recomputed source/endpoint `T`/`C` against `SEALED.json`, never loading `.pt` weights). Symbolic replay proves equivalence on the **common domain** where the declared momentum relations and all original, intermediate, endpoint, and pivot nonzero conditions hold. An exact rational point proves this common domain is nonempty. That single point does not prove the algebraic identity, and no physical-region or reference-answer certification is issued — which is why `identity_verified_by_this_point` and `physical_certified` are both `false`.

An inline `--expr` run has no original file hash. If you save `--output` from `--expr` and later verify against a matching packet file, expect `canonical_source_binding_verified: true`, `raw_source_file_sha256_verified: null`, and `full_source_binding_verified: false`. For full file-byte binding, save the input packet before solving.

### C. Wheel-Only or Custom-Formula Quickstart (Works in Any Empty Directory)

Save your own expression with explicit constraints (here `relations=[]`, no momentum constraint), then run `simplify`, `inspect`, and `verify`:

```bash
python -c 'from spinor_simplify.core.io import parse_packet, save_packet; save_packet(parse_packet("<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>", relations=[]), "source.json")'
spinor-simplify simplify --input source.json --preset fast_tree_direct --output runs/first
spinor-simplify inspect runs/first --full
spinor-simplify verify runs/first source.json
```

Or in Python directly:

```python
from spinor_simplify import simplify_expression
r = simplify_expression("<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>", relations=[])
print(r.endpoint_text, r.audit["accepted"], r.audit["exact_common_domain_nonempty"], r.audit["replayed_endpoint"] == r.endpoint.digest)
```

> `--input` and `--expr` are mutually exclusive, and `--labels` applies only to inline `--expr` (JSON packets already declare their own labels and momentum relations). Symbolic denominators in `--expr` (including `0 / <1 2>` and `1/<1 2> - 1/<1 2>`) are captured as original nonzero guards before normalization. Custom scalar parameters (e.g., `c1`, `x1[1]`) round-trip through `--expr`, `save_packet`, `load_packet`, `inspect`, and `verify`.

---

## 3. Built-in Presets & Everyday Usage

Run `spinor-simplify list-presets` to inspect `kind` and `usable_with_simplify`. The **13 simplifier presets** below are accepted by `simplify --preset` (default: `cascade_gnn_default` for CLI `simplify` and `simplify_file()`; `fast_tree_direct` for `simplify_expression()`):

| Simplifier Preset | Best For | Pipeline |
|---|---|---|
| `fast_tree_direct` | Fast 4–6 pt trees (`simplify_expression()` default) | Preprocessing → spinor-basis reduction (`exact_chart`) |
| `cascade_gnn_default` | General default (CLI `simplify` & `simplify_file()`) | Preprocessing → spinor-basis reduction → GNN-MCTS |
| `cascade_v4_gpu` | Deeper horizon-4 search (`device=auto_gpu`) | Preprocessing → spinor-basis reduction → horizon-4 V4 GNN-MCTS |
| `cascade_pole_bridge` | Multi-pole 6-pt trees (NMHV, scalar derivative) | Grouped contractions → spinor-basis reduction → Mandelstam → pole groups & closure → GNN-MCTS |
| `dynamic_dual_gnn` | Two-regime dynamic GNN-MCTS (long + short plateaus) | Full algebraic switches → V4 Bridge → automatic Dual Zero (`bridge` + `large`) handoff |
| `dynamic_dual_gnn_practical` | High-throughput dynamic GNN-MCTS (early practical stop) | Same two-regime routing with target-free compact/reduction early stop |
| `dynamic_triple_gnn` | Three-network hierarchical dynamic GNN-MCTS | Macro Pole-Group Net (`macro_pole.pt`) → V4 Bridge (`position_whole.pt`) → Dual Zero (`bridge.pt` + `large.pt`) |
| `dynamic_triple_uniform_control` | Equal-budget 3-regime uniform MCTS baseline (0 GNN) | Uniform Macro-MCTS → Uniform Bridge MCTS → Uniform Zero MCTS |
| `cascade_uniform_control` | Equal-budget uniform MCTS baseline (0 GNN forwards) | Preprocessing → spinor-basis reduction → uniform MCTS |
| `loop_cut_preprocess` | 1-loop / 2-loop / parametric 3-loop cuts | Parameter split → multi-vertex loop-cut preprocessing & reassembly |
| `loop_infinity_closure` | 3-loop 5-pt multi-relation parametric cuts (`list12`) | Distributivity factoring → parameter split → infinity elimination → closure |
| `sixpoint_large_budget` | Hard 6-pt multi-pole / NMHV inputs | Preprocessing → spinor-basis reduction → extended GNN-MCTS (`horizon=3`) |
| `three_loop_plateau_escape` | 3-loop 5-pt local plateau escape (`loop3_5pt_plateau85.json`) | Extended V4 GNN-MCTS (`12` rounds × `48` visits, `horizon=3`, reduces `85 → 9` terms in ~54–70 s) |

**Read-only training reference (not valid for `simplify --preset`)**:
- `curriculum_training`: reference hyperparameter JSON only. `generate-curriculum` and `train` take explicit CLI flags (run `--help` to see their actual defaults; see [examples/reference.md](examples/reference.md)).

### Common CLI Options (`spinor-simplify <subcommand> --help` shows all defaults)

| Option | Subcommands | Default | Description |
|---|---|---|---|
| `target` / `--result <dir>` | `inspect` | None | One source only: packet path, sealed directory, `--input`, or `--expr` (`--full`, `--json`). |
| `--input` / `--expr` / `--labels` | `simplify`, `inspect` | None / Inferred | Packet path OR inline expression (mutually exclusive); `--labels` for `--expr` only. |
| `--preset` / `--config` | `simplify` | `cascade_gnn_default` | One of the 13 simplifier presets, or a custom JSON config file overriding `--preset`. |
| `--output <dir>` / `--model-dir <dir>` | `simplify` | None / Bundled | Fresh output directory; or custom directory containing `position_whole.pt`. |
| `--device <dev>` | `simplify`, `train` | Preset (`auto`; `cascade_v4_gpu` uses `auto_gpu`) | `auto`, `auto_gpu` (Linux CUDA worker / MPS / CPU), `cpu`, `cuda`, `rocm`, `mps`. |
| `--max-rounds` / `--root-visits` / `--horizon` | `simplify` | Preset default | MCTS rounds, root visits per round, and rollout depth cap. |
| `--total-seconds` / `--round-seconds` / `--seconds` | `simplify` / `verify` | Preset / `90.0` | Solve cap, per-round cap, and replay cap (`--seconds 120` for large 3-loop cuts). |
| `--no-search` / `--no-exact-chart` / `--no-verify` | `simplify` | Flags off | Disable Stage 3 MCTS, Stage 2 `exact_chart`, or inline post-solve verification. |
| `--sandbox` | `simplify` | Off | Linux x86_64 only (`--input` + `--output`): offline network-blocked, read-restricted kernel sandbox. |

### Everyday Usage Commands (From Unpacked Release or sdist Root)

```bash
# Python API quickstart
python examples/quickstart_simplify.py

# Full 6-point MHV tree (T: 3,033 -> 1, C: 76,817 -> 20, 0 GNN forwards)
spinor-simplify simplify --input examples/inputs/tree6_mhv_full.json.gz --preset cascade_pole_bridge --device auto --output runs/mhv6_example
spinor-simplify verify runs/mhv6_example examples/inputs/tree6_mhv_full.json.gz

# Opt-in Dual Zero self-play Bridge expert on 6-point NMHV (uses bundled bridge.pt)
spinor-simplify simplify --input examples/inputs/tree6_nmhv_split.json.gz --config examples/configs/dual_zero_bridge.json --output runs/nmhv6_zero
spinor-simplify verify runs/nmhv6_zero examples/inputs/tree6_nmhv_split.json.gz
```

See [examples/README.md](examples/README.md) for all 15 bundled inputs and custom packet construction, and [examples/reference.md](examples/reference.md) for the complete `SEALED.json` / `verify` field dictionary and platform support matrix.

---

### Bundled GNN Models (Paper-to-Codebase Mapping)

All bundled checkpoints in `src/spinor_simplify/assets/models/` (mirrored in `configs/models/` with SHA-256 verification via `spinor-simplify doctor`) are trained solely on synthetic expressions with zero overlap against all 54,883 benchmark expressions (`reports/COMPLIANCE_AND_ISOLATION_AUDIT.json` and `legacy_demos/case_sec61_fivepoint_2000/results/train_test_disjointness_audit.json`):

| Paper Model Name (Appendix E) | Checkpoint File | Parameters | Role & Search Mode |
|---|---|---:|---|
| **Main GNN** | `position_whole.pt` | 893,187 | Default GNN-MCTS model with Transformer self-attention for large multi-pole and multi-loop plateaus (`cascade_gnn_default`, `cascade_v4_gpu`, `sixpoint_large_budget`, `three_loop_plateau_escape`, `dynamic_dual_gnn`) |
| **Lightweight GNN** | `bridge.pt` | 40,801 | Compact, faster self-play GNN for search coupled with direct simplification (`GNN-MCTS + Greedy`, `dynamic_dual_gnn`, `examples/configs/dual_zero_bridge.json`) |
| **Lightweight fewer-term GNN** | `large.pt` | 41,185 | Compact self-play GNN trained to reduce term counts directly through search steps alone (`GNN-MCTS (fewer-term)`, `dynamic_dual_gnn`, `examples/configs/dual_zero_large_pure.json`) |
| *Earlier two-layer GNN without self-attention* | `joint.pt` | 15,891 | Historical comparison baseline without self-attention (Sec. 6.1) |
| *Optional experimental macro pole-group router* | `macro_pole.pt` | 82,191 | Optional multi-pole macro scheduler enabled only in `dynamic_triple_gnn` |

---

## 4. Training Entrypoints

```bash
# 1. CLI lightweight V1 PositionModel (works from any installed environment, including wheel)
spinor-simplify generate-curriculum --kind both --output runs/cur_out --levels 1,2,3 --train-per-level 16 --cal-per-level 6
spinor-simplify train --dataset runs/cur_out/bridge/bridge_curriculum.jsonl --output runs/trained_model --device auto

# 2. Reproducible from-scratch CPU Dual Zero self-play (works from any installed environment, including wheel)
python -m spinor_simplify.training.zero_train --out runs/dual_zero_smoke --episodes 12 --generations 1 --gate 4 --test 4 --workers 2

# 3. From-scratch V4 Graph-Transformer script (requires repo/release root; --out-dir defaults to runs/v4_<preset>; add --tree-only --exclude-inputs <dir> for strict tree-only split-isolated training)
python scripts/v4_training/train_v4_from_scratch.py --preset smoke
# Full recipe (~35 min on RTX 4060 GPU):
# python scripts/v4_training/train_v4_from_scratch.py --preset standard
```

---

## 5. Paper Case Reproduction Commands (Sections 4 & 6)

Run all commands below from the unpacked `spinor-simplify-2.0.6/` release root with a fresh `--output` directory per run. See [examples/paper_reproduction.md](examples/paper_reproduction.md) for the full table-by-table mapping.

> **Note on Legacy & Restricted-Pipeline Demos (新旧模型与流程说明)**:
> The **current full pipeline** and **current bundled V4 / Dual Zero models** achieve substantially higher simplification performance than the earlier local-identity solver and earlier GNN checkpoints. Commands marked **[Legacy / principle demo]** below intentionally disable spinor-basis reduction or use the earlier local-identity solver **solely to illustrate plateau-escape principles and reproduce historical manuscript ablations**.

### Section 4.1 (Table 3) — Five-Gluon FeynCalc Tree Amplitude (`60 → 1`)

```bash
spinor-simplify simplify --input examples/inputs/feyncalc5.json --preset fast_tree_direct --output runs/sec41_feyncalc5
spinor-simplify inspect runs/sec41_feyncalc5 --full
spinor-simplify verify runs/sec41_feyncalc5 examples/inputs/feyncalc5.json
```

### Section 4.2 — 100-Term Five-Gluon MHV Non-Monotonic Demo ($E_{100}$)

```bash
# Current full pipeline (recommended: 100 -> 1 in ~0.08 s, 0 GNN forwards)
spinor-simplify simplify --input legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json --preset fast_tree_direct --output runs/sec42_e100_full
spinor-simplify inspect runs/sec42_e100_full --full
spinor-simplify verify runs/sec42_e100_full legacy_demos/case_sec42_e100_nonmonotonic/inputs/e100_five_gluon_mhv.json

# [Legacy / principle demo] Earlier flat-Laurent greedy sequence (100 -> 41 -> ... -> 11) & controlled weak-direct escape (11 -> 6)
python legacy_demos/case_sec42_e100_nonmonotonic/run_e100_demo.py
```

### Section 4.3 — 579-Term Factorised-Rational Five-Gluon Expression ($E_{579}$, `579 → 1`)

```bash
spinor-simplify simplify --input examples/inputs/tree5_mhv_579.json.gz --preset fast_tree_direct --output runs/sec43_e579
spinor-simplify inspect runs/sec43_e579 --full
spinor-simplify verify runs/sec43_e579 examples/inputs/tree5_mhv_579.json.gz
```

### Section 4.4 (Table 4) — Six-Gluon MHV (`3,033 → 1`) & NMHV Split (`634 → ~107`)

```bash
# 6-gluon MHV (3,033 -> 1, C: 76,817 -> 20, 0 GNN forwards)
spinor-simplify simplify --input examples/inputs/tree6_mhv_full.json.gz --preset cascade_pole_bridge --device auto --output runs/sec44_mhv6
spinor-simplify inspect runs/sec44_mhv6 --full
spinor-simplify verify runs/sec44_mhv6 examples/inputs/tree6_mhv_full.json.gz

# 6-gluon NMHV split short demo (634 -> ~107, V4 GNN-MCTS)
spinor-simplify simplify --input examples/inputs/tree6_nmhv_split.json.gz --preset cascade_pole_bridge --max-rounds 2 --root-visits 20 --horizon 3 --round-seconds 30 --output runs/sec44_nmhv6_split
spinor-simplify inspect runs/sec44_nmhv6_split --full
spinor-simplify verify runs/sec44_nmhv6_split examples/inputs/tree6_nmhv_split.json.gz
```

### Section 4.5 (Table 5) — One- and Two-Loop Four-Gluon Cuts

```bash
# Current full pipeline (direct 1-term closure: 64 -> 1 and 128 -> 1 in < 2 s each)
spinor-simplify simplify --input examples/inputs/loop1_cut_4g.json --preset cascade_gnn_default --output runs/sec45_loop1_direct
spinor-simplify verify runs/sec45_loop1_direct examples/inputs/loop1_cut_4g.json
spinor-simplify simplify --input examples/inputs/loop2_cut_4g.json --preset cascade_gnn_default --output runs/sec45_loop2_direct
spinor-simplify verify runs/sec45_loop2_direct examples/inputs/loop2_cut_4g.json

# [Legacy / principle demo] Disable spinor-basis reduction (--no-exact-chart) to isolate MCTS plateau escape
spinor-simplify simplify --input examples/inputs/loop1_cut_4g.json --preset cascade_gnn_default --no-exact-chart --max-rounds 4 --root-visits 32 --horizon 3 --round-seconds 20 --output runs/sec45_loop1_nochart
spinor-simplify verify runs/sec45_loop1_nochart examples/inputs/loop1_cut_4g.json
```

### Section 4.6 (Fig. 5, Tables 6–7) — Three-Loop Five-Point Cuts

```bash
# 1. Four-vertex six-cut-line example (list12: five parameters eliminated -> 1 verified term, ~45-90 s CPU)
spinor-simplify simplify --input examples/inputs/loop3_5pt_list12.json.gz --preset loop_infinity_closure --output runs/sec46_list12
spinor-simplify inspect runs/sec46_list12 --full
spinor-simplify verify runs/sec46_list12 examples/inputs/loop3_5pt_list12.json.gz --seconds 120

# 2. One-command staged three-vertex cut pipeline (requires optional sympy for cut-template modes: pip install ".[list-cut]")
#    Default mode (--mode direct-then-template): 134,577 -> 1,889 (template-free direct, ~153 s) -> 85 (cut-template + Q proof, ~3.1 s) -> 9 (generic GNN-MCTS, ~43 s)
#    Add --stop-at-85 to stop at the certified 85-term plateau, or --mode template-direct for 134,577 -> 24,700 -> 85 -> 9 (~99 s CPU).
python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode direct-then-template --stop-at-85 --output runs/sec46_list2_85 --device cpu
python specialized_preprocess/list_cut/run_three_loop_5pt_pipeline.py --mode direct-then-template --output runs/sec46_list2_full --device cpu

# 3. Automatic method-switching router across 4/5/6-pt trees and 1L/2L/3L cuts:
python scripts/auto_simplify.py --input examples/inputs/tree5_mhv.json --output runs/auto_tree5 --device cpu
python scripts/auto_simplify.py --input specialized_preprocess/list_cut/inputs/loop3_5pt_list2_134577.json.gz --allow-cut-template --stop-at-85 --output runs/auto_list2_85 --device cpu

# 2a/2b. Or run Stage 1 (cut-template preproc) and Stage 2 (GNN-MCTS plateau escape) separately:
python specialized_preprocess/list_cut/run_list_cut_preprocess.py --output runs/sec46_list2_preproc
python specialized_preprocess/list_cut/run_list_cut_preprocess.py --verify runs/sec46_list2_preproc
spinor-simplify simplify --input examples/inputs/loop3_5pt_plateau85.json --preset three_loop_plateau_escape --output runs/sec46_list2_p85
spinor-simplify inspect runs/sec46_list2_p85 --full
spinor-simplify verify runs/sec46_list2_p85 examples/inputs/loop3_5pt_plateau85.json
```

### Section 6.1 (Table 9) — 2,000 Constructed Five-Particle Expressions

```bash
# Quick smoke reproduction of all 6 Table 9 rows (first 8 cases, 1 seed, ~15 s)
python legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py --arms table9 --limit 8 --seeds 512 --workers 4

# Full unified-budget Table 9 reproduction (10 rounds x 480 sims, max 4,800 sims, depth <= 3, spinor-basis reduction disabled, 3 seeds)
# Reproduces: Greedy 74.95% -> Uniform MCTS (fewer-term) 80.85% -> Uniform MCTS + Greedy 89.70%
#             -> GNN-MCTS (fewer-term) 98.80% -> GNN-MCTS + Greedy 99.40% -> GNN-MCTS (combined) + Greedy 100.00%
python legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py --arms all --seeds 512,1024,2048 --workers 8 --output runs/sec61_unified.json

# Current full pipeline with spinor-basis reduction enabled (2,000/2,000 verified in ~2-3 s on 8 CPU workers)
python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode full --workers 8

# [Legacy / principle demo] Earlier flat-Laurent greedy baseline (reproduces historical 1,300/2,000 = 65.00%)
python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode legacy-greedy --workers 8
```

See [legacy_demos/case_sec61_fivepoint_2000/README.md](legacy_demos/case_sec61_fivepoint_2000/README.md) for archived unified 10×480 summaries and cryptographic train–test disjointness receipts (`0 / 54,883` overlaps), [legacy_demos/LEGACY_METHODS.md](legacy_demos/LEGACY_METHODS.md) for notes on earlier demo methods, and [specialized_preprocess/README.md](specialized_preprocess/README.md) for three-loop cut preprocessing details.

---

## 6. FAQ & Legal

1. **Edited root `configs/` and nothing changed?** Runtime loads presets and weights from `src/spinor_simplify/assets/`. Copy a JSON from `configs/presets/` and pass `--config <file.json>`.
2. **`simplify --preset curriculum_training` fails?** `curriculum_training` is a read-only training reference; choose one of the 13 simplifier presets.
3. **Why are `identity_verified_by_this_point` and `physical_certified` `false` in `verify`?** Expected: equivalence is proven by symbolic replay (not single-point sampling), and the rational witness lies in general rational/complex spinors without consulting any reference amplitude.
4. **Want to run `pytest`?** Install dev extras (`python -m pip install -e ".[dev]"`) from the unpacked release or sdist root and run `python -m pytest`.

See [LICENSE](LICENSE), [CITATION.cff](CITATION.cff), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## 7. Appendix: Repository Layout

```text
spinor-simplify-2.0.6/
├── src/spinor_simplify/
│   ├── assets/presets/           # Active: 13 simplifier presets + 1 training reference (packaged in wheel)
│   └── assets/models/            # Active: bundled V4, legacy, Dual Zero, and Macro Pole-Group weights + registry.json
├── configs/                      # Read-only mirror of assets/ (use --config / --model-dir to override)
├── examples/                     # 15 core bundled inputs, 3 Dual Zero configs, guides, quickstart, paper index
├── specialized_preprocess/       # Isolated domain-specific preprocessing (3-loop list2 134,577 -> 85 cut & addon)
├── legacy_demos/                 # Case-categorized legacy/principle demos (Sec. 4.2 E100, Sec. 4.5 cuts, Sec. 6.1 2000-case)
├── reports/                      # Cryptographic compliance & train-test isolation audit receipt
├── requirements*.txt             # Standard + CPU/CUDA reference index recipes
├── scripts/                      # linux_full_verify.sh, mac_smoke_verify.sh, audit_compliance_and_isolation.py, v4_training/
└── tests/                        # Self-contained pytest suite (including offline sandbox & dynamic routing tests)
```
