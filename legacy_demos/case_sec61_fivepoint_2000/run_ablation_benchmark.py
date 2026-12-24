#!/usr/bin/env python3
"""Self-contained five-point demonstration & search-isolation benchmark for spinor-simplify.

Reads the bundled source-only archive ``inputs/constructed_2000_sources.jsonl.gz``
(2,000 target-blind packets: 1,900 single-term targets + 100 irreducible two-term
controls; zero reference answers or class labels are passed to the solver).
Post-hoc class aggregation uses ``results/case_classes_eval_only.csv`` only after
all solves finish.

Two modes are supported:
  * ``--mode full``: runs the current full direct pipeline (``fast_tree_direct``,
    including spinor-basis reduction) across all 2,000 cases (~2.5 s on 8 workers;
    reduces 1,900/1,900 single-term targets to 1 term and preserves 100/100
    irreducible two-term controls at 2 terms, 2,000/2,000 verified).
  * ``--mode ablation``: disables spinor-basis reduction and advanced preprocessing
    so local greedy contractions stall on plateaus, then compares four arms under
    identical budgets to reproduce the search-guidance climb:
      - ``weak_greedy_direct``    (local grouped contractions only, 0 GNN)
      - ``weak_uniform_mcts``     (equal-budget uniform MCTS, 0 GNN)
      - ``weak_v4_mcts``          (bundled V4 graph Transformer, position_whole.pt)
      - ``weak_dual_zero_bridge`` (bundled self-play graph Transformer, bridge.pt)

Quick commands (from the unpacked release root):
  # 1. Bundled 100-term MHV & 11-term plateau demo (~3 s):
  python legacy_demos/case_sec42_e100_nonmonotonic/run_e100_demo.py

  # 2. Full current pipeline on all 2,000 cases (~2–3 s on 8 workers):
  python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode full --workers 8

  # 3. Search-guidance climb on the 300 hard 8-substitution cases (~15 s on 8 workers):
  python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode ablation --class hard --workers 8

  # 4. Full 1,900 non-trivial ablation + save per-case CSV (~55 s on 8 workers):
  python legacy_demos/case_sec61_fivepoint_2000/run_ablation_benchmark.py --mode ablation --class all --workers 8 --csv-out runs/per_case.csv
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path
import time
from typing import Any

from spinor_simplify.config import SimplifierConfig, load_preset
from spinor_simplify.core.packet import load_packet, validate_and_strip_packet
from spinor_simplify.solver import Simplifier

HERE = Path(__file__).resolve().parent
CONFIGS_DIR = HERE / "configs"
INPUTS_DIR = HERE / "inputs"
E100_INPUTS_DIR = HERE.parent / "case_sec42_e100_nonmonotonic" / "inputs"
RESULTS_DIR = HERE / "results"
DEFAULT_BUNDLE = INPUTS_DIR / "constructed_2000_sources.jsonl.gz"
DEFAULT_EVAL_CSV = RESULTS_DIR / "case_classes_eval_only.csv"

ABLATION_ARMS = [
    ("weak_greedy_direct", CONFIGS_DIR / "weak_greedy_direct.json"),
    ("weak_uniform_mcts", CONFIGS_DIR / "weak_uniform_mcts.json"),
    ("weak_v4_mcts", CONFIGS_DIR / "weak_v4_mcts.json"),
    ("weak_dual_zero_bridge", CONFIGS_DIR / "weak_dual_zero_bridge.json"),
]

_WORKER_SIMPS: dict[str, Simplifier] = {}


def _init_worker(arm_specs: list[tuple[str, dict[str, Any]]]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name, cfg_dict in arm_specs:
        _WORKER_SIMPS[name] = Simplifier(SimplifierConfig.from_dict(cfg_dict))


def _legacy_chunk(chunk_items: list[tuple[str, str, dict[str, Any]]]) -> list[tuple[str, str, int, int]]:
    from spinor_mcts.core.ir import KinematicContext, SparseExpression
    from spinor_mcts.rewrite.closure import reduce_until_plateau

    res_rows = []
    for cid, cls, payload in chunk_items:
        pkt = validate_and_strip_packet(payload, source_sha256="bundled")
        sp = pkt.source_dag.sparse(pkt.source_dag.root, maximum_terms=4096, maximum_products=2000000)
        ex = SparseExpression(sp.terms, context=KinematicContext(5, total_momentum_zero=True))
        r = reduce_until_plateau(ex)
        res_rows.append((cid, cls, len(ex.terms), len(r.expression.terms)))
    return res_rows


def _run_chunk(chunk: list[tuple[str, str, dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cid, cls, payload in chunk:
        pkt = validate_and_strip_packet(payload, source_sha256="bundled")
        row: dict[str, Any] = {"case_id": cid, "source_class": cls, "arms": {}}
        for name, simp in _WORKER_SIMPS.items():
            res = simp.simplify(pkt, verify=True)
            a = res.attribution
            aud = res.audit or {}
            row["source_terms"] = a["source"]["T"]
            row["arms"][name] = {
                "sT": a["source"]["T"],
                "dT": a["after_direct"]["T"],
                "eT": a["endpoint"]["T"],
                "sC": a["source"]["C"],
                "eC": a["endpoint"]["C"],
                "gnn": a["search_attribution"]["real_gnn_forwards"],
                "visits": a["search_attribution"]["search_visits"],
                "verified": bool(aud.get("accepted") and aud.get("exact_common_domain_nonempty")),
                "solve_s": round(res.solve_seconds, 4),
            }
        out.append(row)
    return out


def _load_eval_meta(csv_path: Path) -> dict[str, tuple[str, int]]:
    meta: dict[str, tuple[str, int]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta[row["case_id"]] = (row["source_class"], int(row["ref_terms"]))
    return meta


def _load_bundle(bundle_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with gzip.open(bundle_path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            records[rec["id"]] = {
                "schema": rec["schema"],
                "source_dag": rec["source_dag"],
                "source_nonzero_guards": rec["source_nonzero_guards"],
            }
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-contained five-point demo & search-isolation benchmark.")
    parser.add_argument("--demo-e100", action="store_true", help="Run on bundled e100 & e100_plateau11 demo inputs.")
    parser.add_argument(
        "--mode",
        default="ablation",
        choices=["ablation", "full", "legacy-greedy"],
        help="'ablation' runs 4 weak-direct/MCTS arms; 'full' runs current fast_tree_direct on all 2,000 cases; 'legacy-greedy' runs the earlier flat-Laurent greedy closure (reproducing 1,300/2,000 = 65.00%).",
    )
    parser.add_argument(
        "--class",
        dest="source_class",
        default="all",
        choices=["all", "standard", "hard", "negative_failure", "all2000"],
        help="Subset for --mode ablation (default: all = 1,900 single-term targets; 'hard' = 300 hard cases).",
    )
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Bundled source-only .jsonl.gz file.")
    parser.add_argument("--eval-csv", type=Path, default=DEFAULT_EVAL_CSV, help="Post-hoc evaluation class table.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of cases (0 = all).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON summary.")
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional path to write per-case CSV table.")
    args = parser.parse_args()

    t0 = time.time()

    if args.demo_e100:
        from spinor_mcts.core.ir import KinematicContext, SparseExpression
        from spinor_mcts.rewrite.closure import reduce_until_plateau

        pkt100 = load_packet(E100_INPUTS_DIR / "e100_five_gluon_mhv.json")
        sp = pkt100.source_dag.sparse(pkt100.source_dag.root, maximum_terms=4096, maximum_products=2000000)
        ex100 = SparseExpression(sp.terms, context=KinematicContext(5, total_momentum_zero=True))
        cl_res = reduce_until_plateau(ex100)
        seq = [len(ex100.terms)] + [r.after_term_count for r in cl_res.rounds]
        print(f"=== e100 earlier greedy closure (paper Eq. (26)) ===\n  term sequence: {' -> '.join(map(str, seq))} (plateau={len(cl_res.expression.terms)})")

        arm_specs = [(n, json.loads(p.read_text(encoding="utf-8"))) for n, p in ABLATION_ARMS]
        _init_worker(arm_specs)
        for cid, fname in [("e100_five_gluon_mhv", "e100_five_gluon_mhv.json"), ("e100_plateau11", "e100_plateau11.json")]:
            pkt = load_packet(E100_INPUTS_DIR / fname)
            print(f"=== {cid} ===")
            for name, _ in arm_specs:
                res = _WORKER_SIMPS[name].simplify(pkt, verify=True)
                a = res.attribution
                aud = res.audit or {}
                ver = bool(aud.get("accepted") and aud.get("exact_common_domain_nonempty"))
                print(
                    f"  {name:22s}: T {a['source']['T']} -> {a['after_direct']['T']} -> {a['endpoint']['T']} "
                    f"| C {a['source']['C']} -> {a['endpoint']['C']} | gnn={a['search_attribution']['real_gnn_forwards']} "
                    f"| verified={ver} | {res.solve_seconds:.2f}s"
                )
        return

    meta = _load_eval_meta(args.eval_csv)
    bundle = _load_bundle(args.bundle)

    if args.mode == "legacy-greedy":
        all_classes = {"standard", "hard", "negative_failure", "negative_draw", "negative_censored"}
        cases = [(cid, meta[cid][0], bundle[cid]) for cid in sorted(bundle) if cid in meta and meta[cid][0] in all_classes]
        if args.limit > 0:
            cases = cases[: args.limit]
        chunk_size = max(1, min(25, len(cases) // max(1, args.workers * 4) or 1))
        chunks = [cases[i : i + chunk_size] for i in range(0, len(cases), chunk_size)]
        rows_lg: list[tuple[str, str, int, int]] = []
        if args.workers <= 1:
            for ch in chunks:
                rows_lg.extend(_legacy_chunk(ch))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for res_ch in ex.map(_legacy_chunk, chunks):
                    rows_lg.extend(res_ch)
        wall_s = round(time.time() - t0, 2)
        matched = sum(eT == meta[cid][1] for cid, _, _, eT in rows_lg)
        hard_ok = sum(eT == 1 for cid, cls, _, eT in rows_lg if cls == "hard")
        hard_n = sum(1 for _, cls, _, _ in rows_lg if cls == "hard")
        print(
            f"Completed {len(rows_lg)} cases in {wall_s:.2f}s (mode=legacy-greedy):\n"
            f"  earlier_greedy_closure | matched={matched}/{len(rows_lg)} ({100.0*matched/max(1,len(rows_lg)):.2f}%) "
            f"| hard={hard_ok}/{hard_n}"
        )
        return

    if args.mode == "full":
        arm_specs = [("fast_tree_direct", load_preset("fast_tree_direct").with_budget(total_seconds=15.0).to_dict())]
        allowed = {"standard", "hard", "negative_failure", "negative_draw", "negative_censored"}
    else:
        arm_specs = [(n, json.loads(p.read_text(encoding="utf-8"))) for n, p in ABLATION_ARMS]
        if args.source_class == "all":
            allowed = {"standard", "hard", "negative_failure"}
        elif args.source_class == "all2000":
            allowed = {"standard", "hard", "negative_failure", "negative_draw", "negative_censored"}
        else:
            allowed = {args.source_class}

    cases = [
        (cid, meta[cid][0], bundle[cid])
        for cid in sorted(bundle)
        if cid in meta and meta[cid][0] in allowed
    ]
    if args.limit > 0:
        cases = cases[: args.limit]

    chunk_size = max(1, min(25, len(cases) // max(1, args.workers * 4) or 1))
    chunks = [cases[i : i + chunk_size] for i in range(0, len(cases), chunk_size)]
    rows: list[dict[str, Any]] = []
    if args.workers <= 1:
        _init_worker(arm_specs)
        for ch in chunks:
            rows.extend(_run_chunk(ch))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(arm_specs,)) as ex:
            for res_chunk in ex.map(_run_chunk, chunks):
                rows.extend(res_chunk)

    wall_s = round(time.time() - t0, 2)
    arm_names = [n for n, _ in arm_specs]

    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["case_id", "source_class", "source_terms", "ref_terms"]
        for n in arm_names:
            cols += [f"{n}_terms", f"{n}_verified", f"{n}_gnn", f"{n}_s"]
        with args.csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                out_row = {
                    "case_id": r["case_id"],
                    "source_class": r["source_class"],
                    "source_terms": r["source_terms"],
                    "ref_terms": meta[r["case_id"]][1],
                }
                for n in arm_names:
                    x = r["arms"][n]
                    out_row[f"{n}_terms"] = x["eT"]
                    out_row[f"{n}_verified"] = int(x["verified"])
                    out_row[f"{n}_gnn"] = x["gnn"]
                    out_row[f"{n}_s"] = x["solve_s"]
                w.writerow(out_row)

    summary: dict[str, Any] = {"mode": args.mode, "total_cases": len(rows), "wall_seconds": wall_s, "arms": {}}
    print(f"Completed {len(rows)} cases in {wall_s:.2f}s (mode={args.mode}):")
    for n in arm_names:
        sub_all = [(r, meta[r["case_id"]][1]) for r in rows]
        s1 = sum(r["arms"][n]["eT"] == 1 for r, ref_t in sub_all if ref_t == 1)
        n1 = sum(1 for _, ref_t in sub_all if ref_t == 1)
        m_all = sum(r["arms"][n]["eT"] == ref_t for r, ref_t in sub_all)
        ver = sum(r["arms"][n]["verified"] for r, _ in sub_all)
        gnn = sum(r["arms"][n]["gnn"] for r, _ in sub_all)
        mean_s = round(sum(r["arms"][n]["solve_s"] for r, _ in sub_all) / max(1, len(sub_all)), 4)
        summary["arms"][n] = {
            "single_term_solved": s1,
            "single_term_total": n1,
            "matched_ref_terms": m_all,
            "verified": ver,
            "total_gnn": gnn,
            "mean_solve_s": mean_s,
        }
        pct = 100.0 * s1 / max(1, n1)
        print(
            f"  {n:22s} | 1-term={s1:4d}/{n1} ({pct:5.2f}%) | ref_match={m_all:4d}/{len(rows)} "
            f"| verified={ver}/{len(rows)} | gnn={gnn} | mean={mean_s:.4f}s"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
