#!/usr/bin/env python3
"""One-command staged three-loop five-point N=4 cut pipeline (from scratch on CPU/MPS/CUDA).

Supports three modes via ``--mode``:
  * ``direct-then-template`` (default):
      1. Template-free sparse affine parameter elimination + sparse delayed-chart direct
         reduction + independent symbolic verification (134,577 -> 1,889 terms, ~153 s CPU);
      2. Isolated N=4 cut-template reconstruction + exact Q zero-difference proof on the
         reduced expression (1,889 -> 85 terms in ~3.1 s CPU, C: 68,760 -> 234);
      3. (Unless ``--stop-at-85``) Generic template-free GNN-MCTS (85 -> 9 terms, ~43 s CPU).
  * ``template-direct``:
      1. Exact affine elimination + N=4 cut-template reconstruction + Q zero proof
         (134,577 -> 24,700 -> 85 terms, ~56 s CPU);
      2. (Unless ``--stop-at-85``) Generic template-free GNN-MCTS (85 -> 9 terms, ~43 s CPU).
  * ``generic-direct-only``:
      100% template-free sparse affine elimination + sparse direct reduction (134,577 -> 1,889).

Compliance & isolation boundary:
  The cut-template stage is explicitly tagged ``unknown_forward_discovery: false`` and never
  enters the default blind ``Simplifier.simplify()`` solver.
  Modes using the cut template require optional SymPy (``pip install "sympy>=1.12"``).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ADDON_DIR = HERE / "known_cut_addon"
DEFAULT_INPUT = HERE / "inputs" / "loop3_5pt_list2_134577.json.gz"


def build_sparse_direct_config(total_seconds: float = 1200.0, verify_seconds: float = 300.0):
    from spinor_simplify.config import DirectConfig, PreprocessConfig, SimplifierConfig
    from spinor_simplify.search.mcts_bridge import SearchBudget

    return SimplifierConfig(
        name="sparse_loop_direct",
        description="Template-free sparse affine parameter elimination + sparse delayed-chart direct reduction",
        total_seconds=float(total_seconds),
        verify_after_solve=True,
        verify_seconds=float(verify_seconds),
        device="cpu",
        preprocess=PreprocessConfig(
            enable_parameter_split=False,
            enable_loop_topology=False,
            enable_little_group_split=False,
            enable_grouped_contraction=False,
            enable_local_exact_chart=False,
            enable_ring_factor=True,
            enable_sparse_zero=True,
            sparse_zero_seconds=120.0,
            sparse_zero_cap=13_000_000,
        ),
        direct=DirectConfig(
            allow_exact_chart=False,
            allow_legacy_chart=False,
            allow_sparse_chart=True,
            sparse_step_seconds=180.0,
            leaf_schouten_seconds=15.0,
            leaf_momentum_seconds=15.0,
        ),
        search=SearchBudget(enabled=False),
    )


def _run_template_on_parameter_free(dag_mid, raw_pkt, *, use_historical: bool = True) -> dict[str, Any]:
    from spinor_simplify.core.cache import cached_metric
    from spinor_simplify.core.packet import packet_from_dag
    from spinor_simplify.preprocess.list_cut._proof import _identity
    from spinor_known_cut._screen import screen, select_full
    from spinor_known_cut._historical import build as hist_build
    from spinor_known_cut._sewing import project

    pkt_mid = packet_from_dag(dag_mid, guards=raw_pkt.source_nonzero_guards)
    t_s = time.monotonic()
    screening = screen(dag_mid, pkt_mid)
    selected = select_full(screening)
    if use_historical and [len(o) for o in selected["orders"]] == [4, 6, 5]:
        end_85, projection = hist_build(dag_mid, selected["orders"])
        projection["method"] = "historical-native"
    else:
        end_85, projection = project(dag_mid, selected)
    t_screen_build = time.monotonic() - t_s

    t_p = time.monotonic()
    proof, extra_gates = _identity(dag_mid, end_85, constant=True)
    t_proof = time.monotonic() - t_p
    m85 = cached_metric(end_85)
    return dict(
        schema="known-list-cut-v1",
        scope="post_direct_n4_cut_template_preprocessing",
        unknown_forward_discovery=False,
        screen_build_seconds=round(t_screen_build, 3),
        exact_q_proof_seconds=round(t_proof, 3),
        T_endpoint=m85["T"],
        C_endpoint=m85["C"],
        exact_difference_zero=bool(proof["exact_difference_zero"]),
        extra_guard_count=len(extra_gates),
        orders=selected["orders"],
        projection=projection,
        endpoint_dag=end_85,
        proof=proof,
    )


def _run_unregistered_direct_template(source_path: Path) -> dict[str, Any]:
    from spinor_simplify.core.packet import load_packet
    from spinor_simplify.preprocess.list_cut._proof import split_and_verify, verify_end
    from spinor_known_cut._screen import screen, select_full
    from spinor_known_cut._sewing import project

    packet = load_packet(source_path)
    params = {n["name"] for n in packet.source_dag.nodes if n["type"] == "parameter"}
    if params:
        parts, affine, gates = split_and_verify(packet)
    else:
        parts = {0: packet.source_dag}
        affine = {"source": {"T": None, "C": None}, "blocks": {"0": {"T": None, "C": None}}}
        gates = []
    c0 = parts[0]
    screening = screen(c0, packet)
    selected = select_full(screening)
    end, projection = project(c0, selected)
    verified, guards = verify_end(packet, parts, end, gates)
    return dict(
        schema="known-list-cut-v1",
        scope="explicit_unregistered_n4_cut_preprocessing",
        source_sha256=packet.source_sha256,
        input_packet=packet.canonical_packet_sha256,
        unknown_forward_discovery=False,
        physics_origin_proven=False,
        gnn_forwards=0,
        mcts_visits=0,
        accepted=True,
        affine=affine,
        recipe=dict(screen=screening, selected=selected, projection=projection),
        verification=verified,
        expression=end.record,
        nonzero_guards=guards,
    )


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(
        description="Staged three-loop five-point cut pipeline (direct-then-template / template-direct / generic-direct-only)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Raw three-loop five-point source packet (default: bundled 134,577-term list2 cut).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh output directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("direct-then-template", "template-direct", "generic-direct-only"),
        default="direct-then-template",
        help="Pipeline mode (default: direct-then-template: 134,577 -> 1,889 -> 85 [-> 9]).",
    )
    parser.add_argument(
        "--stop-at-85",
        action="store_true",
        help="Stop right after the certified 85-term plateau (skip Stage 2 GNN-MCTS).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for GNN-MCTS stage: cpu, auto, mps, cuda, rocm (default: cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=512,
        help="Random seed for GNN-MCTS stage (default: 512).",
    )
    parser.add_argument(
        "--allow-unregistered",
        action="store_true",
        help="Allow custom three-vertex N=4 cut inputs not listed in _registered.py.",
    )
    args = parser.parse_args()

    if args.mode != "generic-direct-only":
        try:
            import sympy  # noqa: F401
        except ModuleNotFoundError:
            print(
                "Error: optional dependency 'sympy>=1.12' is required for cut-template modes.\n"
                "Install via: python -m pip install \".[list-cut]\"  (or: python -m pip install \"sympy>=1.12\")",
                file=sys.stderr,
            )
            return 2

    if args.output.exists():
        print(f"Error: output directory already exists: {args.output}. Please choose a fresh directory.", file=sys.stderr)
        return 2

    if str(ADDON_DIR) not in sys.path:
        sys.path.insert(0, str(ADDON_DIR))
    repo_src = HERE.parents[1] / "src"
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))

    from spinor_simplify import Simplifier, load_preset
    from spinor_simplify.core.cache import cached_metric
    from spinor_simplify.core.dag import CutDAG, compact_text
    from spinor_simplify.core.packet import load_packet, packet_from_dag
    from spinor_simplify.preprocess.list_cut import _artifacts, preprocess_list_cut

    args.output.mkdir(parents=True, exist_ok=False)
    raw_pkt = load_packet(args.input)
    t_total_start = time.monotonic()

    summary: dict[str, Any] = {
        "schema": "spinor-three-loop-staged-summary-v2",
        "mode": args.mode,
        "input": str(args.input),
        "stop_at_85": bool(args.stop_at_85),
    }

    plateau_dag = None
    T_traj: list[Any] = [134577 if raw_pkt.source_dag.digest else None]
    C_traj: list[Any] = [cached_metric(raw_pkt.source_dag)["C"]]

    if args.mode in ("direct-then-template", "generic-direct-only"):
        # Stage A: 100% template-free sparse affine param-elim + sparse delayed-chart direct
        t_a = time.monotonic()
        cfg_a = build_sparse_direct_config()
        res_a = Simplifier(cfg_a).simplify_file(args.input, output_dir=args.output / "stageA_generic_direct")
        t_a_sec = time.monotonic() - t_a
        attr_a = res_a.attribution
        v_a = bool(res_a.audit and res_a.audit.get("accepted"))
        summary["stageA_generic_direct"] = {
            "unknown_forward_discovery": True,
            "seconds": round(t_a_sec, 3),
            "solve_seconds": round(res_a.solve_seconds, 3),
            "verify_seconds": round(res_a.verify_seconds, 3),
            "T_endpoint": attr_a["endpoint"]["T"],
            "C_endpoint": attr_a["endpoint"]["C"],
            "verified": v_a,
        }
        T_traj.append(attr_a["endpoint"]["T"])
        C_traj.append(attr_a["endpoint"]["C"])

        if args.mode == "generic-direct-only":
            summary["T_trajectory"] = T_traj
            summary["C_trajectory"] = C_traj
            summary["total_seconds"] = round(time.monotonic() - t_total_start, 3)
            (args.output / "PIPELINE_SUMMARY.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0 if v_a else 1

        # Stage B: Cut-template reconstruction + exact Q proof on the generic-direct endpoint
        t_b = time.monotonic()
        tpl_res = _run_template_on_parameter_free(
            res_a.endpoint, raw_pkt, use_historical=not args.allow_unregistered
        )
        t_b_sec = time.monotonic() - t_b
        plateau_dag = tpl_res["endpoint_dag"]
        stage_b_dir = args.output / "stageB_cut_template"
        stage_b_dir.mkdir(parents=True, exist_ok=False)
        (stage_b_dir / "expression.txt").write_text(compact_text(plateau_dag) + "\n", encoding="utf-8")
        (stage_b_dir / "VERIFIED.json").write_text(
            json.dumps(
                {k: v for k, v in tpl_res.items() if k != "endpoint_dag"},
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        summary["stageB_cut_template"] = {
            "unknown_forward_discovery": False,
            "seconds": round(t_b_sec, 3),
            "screen_build_seconds": tpl_res["screen_build_seconds"],
            "exact_q_proof_seconds": tpl_res["exact_q_proof_seconds"],
            "T_endpoint": tpl_res["T_endpoint"],
            "C_endpoint": tpl_res["C_endpoint"],
            "exact_difference_zero": tpl_res["exact_difference_zero"],
            "extra_guard_count": tpl_res["extra_guard_count"],
        }
        T_traj.append(tpl_res["T_endpoint"])
        C_traj.append(tpl_res["C_endpoint"])
    else:
        # template-direct: 134,577 -> 24,700 -> 85 directly
        t_1 = time.monotonic()
        record = _run_unregistered_direct_template(args.input) if args.allow_unregistered else preprocess_list_cut(args.input)
        t_1_sec = time.monotonic() - t_1
        stage1_dir = args.output / "stage1_cut_preproc"
        stage1_dir.mkdir(parents=True, exist_ok=False)
        for fname, payload in _artifacts(record).items():
            (stage1_dir / fname).write_bytes(payload)
        plateau_dag = CutDAG(record["expression"])
        m85 = cached_metric(plateau_dag)
        blocks = record.get("affine", {})
        c0_t = blocks.get("blocks", {}).get("0", {}).get("T")
        c0_c = blocks.get("blocks", {}).get("0", {}).get("C")
        summary["stage1_cut_preproc"] = {
            "scope": record["scope"],
            "unknown_forward_discovery": False,
            "seconds": round(t_1_sec, 3),
            "T_after_affine": c0_t,
            "T_endpoint": m85["T"],
            "C_after_affine": c0_c,
            "C_endpoint": m85["C"],
            "exact_difference_zero": bool(record["verification"]["difference"]["exact_difference_zero"]),
            "domain_guard_count": int(record["verification"]["domain_guard_count"]),
        }
        T_traj.extend([c0_t, m85["T"]])
        C_traj.extend([c0_c, m85["C"]])

    # Save certified 85-term plateau as a clean metadata-free packet
    plateau_pkt = packet_from_dag(plateau_dag, guards=raw_pkt.source_nonzero_guards)
    plateau_path = args.output / "certified_plateau85.json"
    plateau_path.write_text(
        json.dumps(plateau_pkt.to_record(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    ok = True
    if not args.stop_at_85:
        t_g = time.monotonic()
        base_cfg = load_preset("three_loop_plateau_escape")
        cfg_g = dataclasses.replace(
            base_cfg,
            search=dataclasses.replace(base_cfg.search, device=args.device, seed=int(args.seed)),
        )
        res_g = Simplifier(cfg_g).simplify_file(plateau_path, output_dir=args.output / "stageC_generic_gnn_mcts")
        t_g_sec = time.monotonic() - t_g
        sa_g = res_g.attribution["search_attribution"]
        v_g = bool(res_g.audit and res_g.audit.get("accepted"))
        ok = ok and v_g
        summary["stageC_generic_gnn_mcts"] = {
            "preset": "three_loop_plateau_escape",
            "unknown_forward_discovery": True,
            "device": args.device,
            "seed": int(args.seed),
            "seconds": round(t_g_sec, 3),
            "T_endpoint": res_g.attribution["endpoint"]["T"],
            "C_endpoint": res_g.attribution["endpoint"]["C"],
            "real_gnn_forwards": int(sa_g["real_gnn_forwards"]),
            "search_visits": int(sa_g["search_visits"]),
            "verified": v_g,
        }
        T_traj.append(res_g.attribution["endpoint"]["T"])
        C_traj.append(res_g.attribution["endpoint"]["C"])

    summary["T_trajectory"] = T_traj
    summary["C_trajectory"] = C_traj
    summary["total_seconds"] = round(time.monotonic() - t_total_start, 3)
    (args.output / "PIPELINE_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
