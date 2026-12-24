#!/usr/bin/env python3
"""Reproduce Section 6.1 (Table 9) under the exact unified search budget.

Runs the 2,000 constructed five-particle expressions from the bundled source-only
archive (`inputs/constructed_2000_sources.jsonl.gz`) with spinor-basis reduction
disabled (`allow_exact_chart=False`) and an identical hard search budget across
every MCTS arm:
  - max_rounds <= 10
  - root_visits_per_round <= 480
  - total_simulations <= 4,800 (strictly enforced across combined stages)
  - search depth (horizon) <= 3
  - 3 random seeds (default: 512, 1024, 2048); solved if >= 2/3 runs recover
    the reference term count (1 for 1,900 single-term targets; 2 for 100
    irreducible two-term controls) with exact symbolic verification.

Arms matching Paper Table 9 (+ optional legacy comparison):
  - greedy               : Greedy (local Schouten + momentum contractions only)
  - uniform_fewer_term   : Uniform MCTS (fewer-term)
  - uniform_greedy       : Uniform MCTS + Greedy
  - gnn_fewer_term       : GNN-MCTS (fewer-term)         [Lightweight fewer-term GNN, large.pt]
  - gnn_greedy           : GNN-MCTS + Greedy             [Lightweight GNN, bridge.pt]
  - gnn_combined_greedy  : GNN-MCTS (combined) + Greedy  [fewer-term -> + Greedy within same 4,800 cap]
  - simple_gnn           : Earlier two-layer message-passing GNN without self-attention [joint.pt]

Usage examples (from unpacked release root):
  # Quick smoke check on the first 8 cases across all 6 Table 9 rows (~10 s)
  python legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py --limit 8 --seeds 512 --workers 4

  # Full Table 9 reproduction on all 2,000 cases (3 seeds)
  python legacy_demos/case_sec61_fivepoint_2000/run_unified_sec61.py --arms all --seeds 512,1024,2048 --workers 8 --output runs/sec61_unified.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

CASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CASE_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SOURCES_PATH = CASE_DIR / "inputs" / "constructed_2000_sources.jsonl.gz"
CLASSES_PATH = CASE_DIR / "results" / "case_classes_eval_only.csv"

TABLE8_ARMS = [
    "greedy",
    "uniform_fewer_term",
    "uniform_greedy",
    "gnn_fewer_term",
    "gnn_greedy",
    "gnn_combined_greedy",
]
ALL_ARMS = TABLE8_ARMS + ["simple_gnn"]

MAX_TOTAL_ROUNDS = 10
MAX_TOTAL_VISITS = 4800
PER_ROUND_VISITS = 480
HORIZON = 3

_SIMPLIFIER = None
_ARM = ""
_SEED = 512


def build_arm_config(arm: str, seed: int) -> dict[str, Any]:
    """Return the exact spinor_simplify configuration for a unified-budget arm."""
    pre_off = {
        "enable_grouped_contraction": False,
        "enable_local_exact_chart": False,
        "enable_ring_factor": False,
        "enable_little_group_split": False,
        "enable_parameter_split": False,
        "enable_loop_topology": False,
        "enable_infinity_elimination": False,
    }
    pre_local = dict(pre_off, enable_grouped_contraction=True)
    direct_off = {
        "allow_exact_chart": False,
        "allow_legacy_chart": False,
        "allow_pole_groups": False,
        "allow_generic_closure": False,
        "allow_mandelstam": False,
    }

    if arm == "greedy":
        return {
            "name": "sec61_greedy",
            "total_seconds": 60.0,
            "verify_after_solve": True,
            "verify_seconds": 30.0,
            "device": "cpu",
            "preprocess": pre_local,
            "direct": direct_off,
            "search": {"enabled": False},
        }

    if arm in ("gnn_fewer_term", "uniform_fewer_term"):
        return {
            "name": f"sec61_{arm}",
            "total_seconds": 120.0,
            "verify_after_solve": True,
            "verify_seconds": 30.0,
            "device": "cpu",
            "preprocess": pre_off,
            "direct": direct_off,
            "search": {
                "enabled": True,
                "mode": "learned" if arm == "gnn_fewer_term" else "uniform",
                "value": "constant",
                "zero_series": "large",
                "zero_route": "pure",
                "zero_batch_width": 16,
                "max_rounds": MAX_TOTAL_ROUNDS,
                "root_visits_per_round": PER_ROUND_VISITS,
                "horizon": HORIZON,
                "tool_calls_per_round": 0,
                "candidate_limit": 20,
                "structural_limit": 0,
                "round_seconds": 30.0,
                "seed": seed,
                "device": "cpu",
            },
        }

    if arm in ("gnn_greedy", "uniform_greedy", "simple_gnn"):
        search_cfg: dict[str, Any] = {
            "enabled": True,
            "mode": "uniform" if arm == "uniform_greedy" else "learned",
            "value": "constant",
            "zero_series": "bridge",
            "zero_route": "cascade",
            "zero_batch_width": 1,
            "max_rounds": MAX_TOTAL_ROUNDS,
            "root_visits_per_round": PER_ROUND_VISITS,
            "horizon": HORIZON,
            "tool_calls_per_round": PER_ROUND_VISITS,
            "candidate_limit": 20,
            "structural_limit": 0,
            "round_seconds": 60.0,
            "seed": seed,
            "device": "cpu",
        }
        if arm == "simple_gnn":
            search_cfg["policy"] = "old"
        return {
            "name": f"sec61_{arm}",
            "total_seconds": 180.0,
            "verify_after_solve": True,
            "verify_seconds": 30.0,
            "device": "cpu",
            "preprocess": pre_local,
            "direct": direct_off,
            "search": search_cfg,
        }

    raise ValueError(f"Unknown arm: {arm}")


def load_blind_sources(limit: int = 0) -> list[tuple[str, dict[str, Any]]]:
    items: list[tuple[str, dict[str, Any]]] = []
    with gzip.open(SOURCES_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cid = str(row.get("case_id") or row["id"])
            payload = {
                "schema": row.get("schema", "paper-forward-input-v1"),
                "source_dag": row["source_dag"],
                "source_nonzero_guards": row.get("source_nonzero_guards", []),
            }
            items.append((cid, payload))
            if limit > 0 and len(items) >= limit:
                break
    return items


def load_eval_metadata() -> dict[str, dict[str, Any]]:
    """Isolated post-hoc scoring metadata (loaded strictly after all solver workers finish)."""
    meta: dict[str, dict[str, Any]] = {}
    with CLASSES_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = row["source_class"]
            meta[row["case_id"]] = {
                "source_class": cls,
                "bucket": "simple" if cls == "standard" else "complex",
                "ref_terms": int(row["ref_terms"]),
            }
    return meta


def _init_worker(arm: str, seed: int) -> None:
    global _SIMPLIFIER, _ARM, _SEED
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    from spinor_simplify.config import SimplifierConfig
    from spinor_simplify.solver import Simplifier

    _ARM = arm
    _SEED = seed
    init_arm = "gnn_fewer_term" if arm == "gnn_combined_greedy" else arm
    _SIMPLIFIER = Simplifier(SimplifierConfig.from_dict(build_arm_config(init_arm, seed)))


def _extract(res) -> dict[str, Any]:
    a = res.attribution
    aud = res.audit or {}
    sa = a.get("search_attribution") or {}
    rounds = res.rounds or []
    replay_ok = bool(aud.get("accepted"))
    domain_ok = bool(aud.get("exact_common_domain_nonempty"))
    return {
        "src_T": a["source"]["T"],
        "end_T": a["endpoint"]["T"],
        "end_C": a["endpoint"]["C"],
        "verified": bool(replay_ok and domain_ok),
        "gnn_forwards": int(sa.get("real_gnn_forwards", 0)),
        "search_visits": int(sa.get("search_visits", 0)),
        "rounds_run": len(rounds),
        "solve_s": float(res.solve_seconds),
    }


def _solve_one(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    from spinor_simplify.config import SimplifierConfig
    from spinor_simplify.core.packet import validate_and_strip_packet
    from spinor_simplify.solver import Simplifier

    cid, payload = item
    try:
        pkt = validate_and_strip_packet(payload, source_sha256="bundled")
        r1 = _extract(_SIMPLIFIER.simplify(pkt, verify=True))
        if _ARM != "gnn_combined_greedy":
            return {"case_id": cid, "err": None, **r1}

        best = dict(r1)
        tot_gnn = r1["gnn_forwards"]
        tot_visits = r1["search_visits"]
        tot_rounds = r1["rounds_run"]
        tot_solve = r1["solve_s"]
        rem_rounds = MAX_TOTAL_ROUNDS - tot_rounds
        rem_visits = MAX_TOTAL_VISITS - tot_visits

        if (not r1["verified"] or r1["end_T"] > 1) and rem_rounds > 0 and rem_visits > 0:
            cap_rounds = min(rem_rounds, max(1, rem_visits // PER_ROUND_VISITS))
            cap_visits = min(PER_ROUND_VISITS, rem_visits // cap_rounds)
            if cap_visits > 0:
                cfg2 = build_arm_config("gnn_greedy", _SEED)
                cfg2["search"]["max_rounds"] = int(cap_rounds)
                cfg2["search"]["root_visits_per_round"] = int(cap_visits)
                cfg2["search"]["tool_calls_per_round"] = int(cap_visits)
                r2 = _extract(Simplifier(SimplifierConfig.from_dict(cfg2)).simplify(pkt, verify=True))
                tot_gnn += r2["gnn_forwards"]
                tot_visits += r2["search_visits"]
                tot_rounds += r2["rounds_run"]
                tot_solve += r2["solve_s"]
                if r2["verified"] and (
                    not best["verified"] or (r2["end_T"], r2["end_C"]) < (best["end_T"], best["end_C"])
                ):
                    best = dict(r2)

        assert tot_rounds <= MAX_TOTAL_ROUNDS
        assert tot_visits <= MAX_TOTAL_VISITS
        return {
            "case_id": cid,
            "err": None,
            "src_T": best["src_T"],
            "end_T": best["end_T"],
            "end_C": best["end_C"],
            "verified": best["verified"],
            "gnn_forwards": tot_gnn,
            "search_visits": tot_visits,
            "rounds_run": tot_rounds,
            "solve_s": tot_solve,
        }
    except Exception as exc:
        return {"case_id": cid, "verified": False, "err": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}


def run_arm(arm: str, sources: list[tuple[str, dict[str, Any]]], seeds: list[int], workers: int) -> dict[str, Any]:
    use_seeds = [seeds[0]] if arm == "greedy" else seeds
    majority = 1 if len(use_seeds) == 1 else (len(use_seeds) // 2 + 1)

    # Phase 1: strictly blind solving across all seeds (no scoring metadata loaded yet)
    sealed_records: list[dict[str, Any]] = []
    total_runs = verified_runs = errors = 0
    sum_visits = sum_forwards = 0
    sum_solve = 0.0

    for seed in use_seeds:
        t0 = time.monotonic()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(arm, seed)) as ex:
            for rec in ex.map(_solve_one, sources, chunksize=max(1, min(8, len(sources) // max(1, workers)))):
                total_runs += 1
                sealed_records.append(rec)
                if rec.get("err"):
                    errors += 1
                    continue
                if rec["verified"]:
                    verified_runs += 1
                sum_visits += int(rec["search_visits"])
                sum_forwards += int(rec["gnn_forwards"])
                sum_solve += float(rec["solve_s"])
        print(f"[{arm} seed={seed}] done {len(sources)} cases in {time.monotonic() - t0:.2f}s (errors={errors})", flush=True)

    # Phase 2: isolated post-hoc scoring after all solver workers have exited
    eval_meta = load_eval_metadata()
    per_case_solved: dict[str, int] = {cid: 0 for cid, _ in sources}
    for rec in sealed_records:
        if rec.get("err") or not rec.get("verified"):
            continue
        ref_t = eval_meta[rec["case_id"]]["ref_terms"]
        if rec["end_T"] is not None and rec["end_T"] <= ref_t:
            per_case_solved[rec["case_id"]] += 1

    simple_tot = complex_tot = simple_ok = complex_ok = 0
    for cid, _ in sources:
        ok = per_case_solved[cid] >= majority
        if eval_meta[cid]["bucket"] == "simple":
            simple_tot += 1
            simple_ok += int(ok)
        else:
            complex_tot += 1
            complex_ok += int(ok)
    tot_cases = len(sources)
    tot_ok = simple_ok + complex_ok
    return {
        "arm": arm,
        "seeds": use_seeds,
        "cases": tot_cases,
        "simple_solved": simple_ok,
        "simple_total": simple_tot,
        "simple_rate_pct": round(100.0 * simple_ok / simple_tot, 2) if simple_tot else None,
        "complex_solved": complex_ok,
        "complex_total": complex_tot,
        "complex_rate_pct": round(100.0 * complex_ok / complex_tot, 2) if complex_tot else None,
        "total_solved": tot_ok,
        "total_rate_pct": round(100.0 * tot_ok / tot_cases, 2) if tot_cases else None,
        "verified_runs": verified_runs,
        "total_runs": total_runs,
        "errors": errors,
        "mean_simulations": round(sum_visits / total_runs, 2) if total_runs else 0.0,
        "mean_gnn_forwards": round(sum_forwards / total_runs, 2) if total_runs else 0.0,
        "mean_solve_seconds": round(sum_solve / total_runs, 3) if total_runs else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce Section 6.1 Table 9 under the unified 10x480 depth<=3 budget.")
    ap.add_argument(
        "--arms",
        default="table9",
        help=f"Comma-separated arms from {ALL_ARMS}, or 'table9' (6 Table 9 rows; 'table8' accepted as alias) or 'all' (all 7).",
    )
    ap.add_argument("--seeds", default="512,1024,2048", help="Comma-separated MCTS seeds (default: 512,1024,2048).")
    ap.add_argument("--workers", type=int, default=4, help="Parallel CPU workers (default: 4).")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of cases for fast smoke checks.")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON path to save summary.")
    args = ap.parse_args()

    if args.arms in ("table8", "table9"):
        arms = list(TABLE8_ARMS)
    elif args.arms == "all":
        arms = list(ALL_ARMS)
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for a in arms:
            if a not in ALL_ARMS:
                raise SystemExit(f"Unknown arm {a!r}; choose from {ALL_ARMS}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sources = load_blind_sources(limit=args.limit)
    results = [run_arm(a, sources, seeds, workers=args.workers) for a in arms]

    summary = {
        "schema": "sec61-unified-10x480-reproduction-v1",
        "budget": {
            "max_rounds": MAX_TOTAL_ROUNDS,
            "root_visits_per_round": PER_ROUND_VISITS,
            "max_total_simulations": MAX_TOTAL_VISITS,
            "horizon": HORIZON,
            "allow_exact_chart": False,
        },
        "cases": len(sources),
        "seeds": seeds,
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
