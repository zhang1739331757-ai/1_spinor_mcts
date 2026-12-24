#!/usr/bin/env python3
"""Automatic method-switching router for spinor-simplify (trees, 1L/2L/3L cuts, CPU/MPS/CUDA).

Inspects any input source packet (relations, parameters, label count, term count) and
automatically selects and switches between the appropriate simplification methods:
  1. Single-relation compact tree (0 params, n <= 5) -> ``fast_tree_direct``;
  2. Single-relation multi-pole tree (0 params, n >= 6) -> ``dynamic_dual_gnn``
     (pole-group direct reduction + automatic main/lightweight GNN-MCTS switching);
  3. Multi-relation parameter-free loop cut:
     - 1L/2L or small cuts -> ``cascade_gnn_default``;
     - 3-vertex multi-loop plateau (n_relations >= 3, T > 1) -> ``three_loop_plateau_escape``;
  4. Multi-relation parametric loop cut (n_params > 0):
     - 4+ relations (e.g. four-vertex 3-loop ``list12``) -> ``loop_infinity_closure``;
     - 3 relations, large parametric cut (e.g. 134,577-term ``list2``):
       * Default (strictly template-free): sparse affine elimination + sparse direct
         (``direct-then-template`` Stage A only: 134,577 -> 1,889 verified terms);
       * With explicit ``--allow-cut-template``: switches after generic direct into
         isolated N=4 cut-template preprocessing + Q zero proof (1,889 -> 85) and then
         generic GNN-MCTS (85 -> 9, or stops at 85 with ``--stop-at-85``).

Usage (from the unpacked release root):
  python scripts/auto_simplify.py --input examples/inputs/tree6_mhv_full.json.gz --output runs/auto_mhv6
  python scripts/auto_simplify.py --input specialized_preprocess/list_cut/inputs/loop3_5pt_list2_134577.json.gz --allow-cut-template --stop-at-85 --output runs/auto_list2_85
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]


def classify_packet(packet) -> dict:
    dag = packet.source_dag
    rec = dag.record
    n_labels = len(rec.get("labels", []))
    n_relations = len(rec.get("relations", []))
    params = sorted({n["name"] for n in dag.nodes if n["type"] == "parameter"})
    from spinor_simplify.core.cache import cached_metric

    m = cached_metric(dag)
    return {
        "n_labels": n_labels,
        "n_relations": n_relations,
        "n_params": len(params),
        "params": params,
        "T": m.get("T"),
        "C": m.get("C"),
    }


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(
        description="Automatically select and switch spinor-simplify methods based on input structure."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .json or .json.gz source packet.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory.")
    parser.add_argument("--device", default="cpu", help="Device for GNN-MCTS stages: cpu, auto, mps, cuda (default: cpu).")
    parser.add_argument("--seed", type=int, default=512, help="Random seed (default: 512).")
    parser.add_argument(
        "--allow-cut-template",
        action="store_true",
        help="Explicitly allow isolated N=4 cut-template switching after generic direct on large 3-vertex parametric cuts.",
    )
    parser.add_argument(
        "--stop-at-85",
        action="store_true",
        help="When cut-template switching is triggered, stop right after the certified 85-term plateau.",
    )
    parser.add_argument(
        "--allow-unregistered",
        action="store_true",
        help="Forward --allow-unregistered to the three-loop cut pipeline for custom 3-vertex N=4 inputs.",
    )
    args = parser.parse_args()

    src_dir = REPO_ROOT / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from spinor_simplify import Simplifier, load_preset
    from spinor_simplify.core.packet import load_packet

    packet = load_packet(args.input)
    profile = classify_packet(packet)
    n_rel = profile["n_relations"]
    n_par = profile["n_params"]
    n_lab = profile["n_labels"]
    c_val = profile["C"] or 0
    t_val = profile["T"]

    t0 = time.monotonic()
    # Route 1: Large 3-vertex parametric cut (e.g., 134,577-term list2)
    if n_rel == 3 and n_par > 0 and c_val > 50_000:
        pipe_script = REPO_ROOT / "specialized_preprocess" / "list_cut" / "run_three_loop_5pt_pipeline.py"
        mode = "direct-then-template" if args.allow_cut_template else "generic-direct-only"
        cmd = [
            sys.executable,
            str(pipe_script),
            "--input", str(args.input),
            "--output", str(args.output),
            "--mode", mode,
            "--device", args.device,
            "--seed", str(args.seed),
        ]
        if args.stop_at_85:
            cmd.append("--stop-at-85")
        if args.allow_unregistered:
            cmd.append("--allow-unregistered")
        print(json.dumps({"router_selected": f"three_loop_staged:{mode}", "profile": profile}), flush=True)
        return subprocess.run(cmd).returncode

    # Route 2: Other parametric multi-vertex cuts (e.g., 4-vertex 3-loop list12 -> 1 term)
    if n_par > 0:
        preset_name = "loop_infinity_closure" if n_rel >= 3 else "loop_cut_preprocess"
    # Route 3: Parameter-free multi-relation cuts
    elif n_rel >= 3 and (t_val is None or t_val > 1):
        preset_name = "three_loop_plateau_escape"
    elif n_rel >= 2:
        preset_name = "cascade_gnn_default"
    # Route 4: Single-relation trees
    elif n_lab <= 5:
        preset_name = "fast_tree_direct"
    else:
        preset_name = "dynamic_dual_gnn"

    base_cfg = load_preset(preset_name)
    cfg = dataclasses.replace(
        base_cfg,
        device=args.device,
        search=dataclasses.replace(base_cfg.search, device=args.device, seed=int(args.seed)),
    )
    res = Simplifier(cfg).simplify_file(args.input, output_dir=args.output)
    elapsed = time.monotonic() - t0
    out = {
        "router_selected": preset_name,
        "profile": profile,
        "endpoint": res.attribution["endpoint"],
        "termination": res.attribution["termination_status"],
        "real_gnn_forwards": res.attribution["search_attribution"]["real_gnn_forwards"],
        "verified": bool(res.audit and res.audit.get("accepted")),
        "seconds": round(elapsed, 3),
    }
    (args.output / "ROUTER_SUMMARY.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
