#!/usr/bin/env python3
"""Section 4.2 demonstration: 100-term five-gluon MHV expression (E_100) & 11-term plateau.

Note on models & methods:
  The current full pipeline (`--preset fast_tree_direct`) and bundled V4 / Dual Zero
  models achieve substantially stronger simplification performance (reducing E_100
  directly from 100 terms to 1 term in ~0.08 s). The legacy greedy-closure and
  weak-direct arms below intentionally disable spinor-basis reduction solely to
  illustrate non-monotonic plateau escape and reproduce the manuscript's pedagogical
  Section 4.2 demonstration.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
INPUTS_DIR = HERE / "inputs"
CONFIGS_DIR = HERE.parent / "case_sec61_fivepoint_2000" / "configs"

ABLATION_ARMS = [
    ("weak_greedy_direct", CONFIGS_DIR / "weak_greedy_direct.json"),
    ("weak_uniform_mcts", CONFIGS_DIR / "weak_uniform_mcts.json"),
    ("weak_v4_mcts", CONFIGS_DIR / "weak_v4_mcts.json"),
    ("weak_dual_zero_bridge", CONFIGS_DIR / "weak_dual_zero_bridge.json"),
]


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    repo_src = HERE.parents[1] / "src"
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))

    from spinor_mcts.core.ir import KinematicContext, SparseExpression
    from spinor_mcts.rewrite.closure import reduce_until_plateau
    from spinor_simplify.config import SimplifierConfig, load_preset
    from spinor_simplify.core.packet import load_packet
    from spinor_simplify.solver import Simplifier

    pkt100 = load_packet(INPUTS_DIR / "e100_five_gluon_mhv.json")

    # 1. Current full pipeline (for direct comparison)
    full_res = Simplifier(load_preset("fast_tree_direct")).simplify(pkt100, verify=True)
    fa = full_res.attribution
    faud = full_res.audit or {}
    print("=== Current full pipeline (fast_tree_direct — recommended for real use) ===")
    print(
        f"  fast_tree_direct      : T {fa['source']['T']} -> {fa['after_direct']['T']} -> {fa['endpoint']['T']} "
        f"| C {fa['source']['C']} -> {fa['endpoint']['C']} | gnn=0 "
        f"| verified={bool(faud.get('accepted') and faud.get('exact_common_domain_nonempty'))} "
        f"| {full_res.solve_seconds:.2f}s"
    )

    # 2. Legacy flat-Laurent greedy closure (Eq. (26) pedagogical sequence: 100 -> ... -> 11)
    sp = pkt100.source_dag.sparse(pkt100.source_dag.root, maximum_terms=4096, maximum_products=2000000)
    ex100 = SparseExpression(sp.terms, context=KinematicContext(5, total_momentum_zero=True))
    cl_res = reduce_until_plateau(ex100)
    seq = [len(ex100.terms)] + [r.after_term_count for r in cl_res.rounds]
    print("\n=== Legacy flat-Laurent greedy closure (paper Eq. (26) — pedagogical principle demo) ===")
    print(f"  term sequence: {' -> '.join(map(str, seq))} (plateau={len(cl_res.expression.terms)})")

    # 3. Controlled weak-direct plateau-escape comparison (spinor-basis reduction disabled)
    simps = {name: Simplifier(SimplifierConfig.from_dict(json.loads(p.read_text(encoding="utf-8")))) for name, p in ABLATION_ARMS}
    for cid, fname in [("e100_five_gluon_mhv", "e100_five_gluon_mhv.json"), ("e100_plateau11", "e100_plateau11.json")]:
        pkt = load_packet(INPUTS_DIR / fname)
        print(f"\n=== Controlled weak-direct comparison on {cid} (spinor-basis reduction disabled) ===")
        for name, simp in simps.items():
            res = simp.simplify(pkt, verify=True)
            a = res.attribution
            aud = res.audit or {}
            ver = bool(aud.get("accepted") and aud.get("exact_common_domain_nonempty"))
            print(
                f"  {name:22s}: T {a['source']['T']} -> {a['after_direct']['T']} -> {a['endpoint']['T']} "
                f"| C {a['source']['C']} -> {a['endpoint']['C']} | gnn={a['search_attribution']['real_gnn_forwards']} "
                f"| verified={ver} | {res.solve_seconds:.2f}s"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
