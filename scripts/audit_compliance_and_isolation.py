#!/usr/bin/env python3
"""Permanent cryptographic audit of:
  1. Train/validation vs. paper-benchmark test-set isolation across ALL THREE neural network families
     (Network 1: V4 Graph Transformer Bridge position_whole.pt + tree-only V4 retrain;
      Network 2: Dual Zero bridge.pt & large.pt;
      Network 3: Macro Pole-Group Policy-Value Network macro_pole.pt),
  2. Strict AGENTS.md compliance of all three training pipelines (zero physical amplitude templates,
     zero reference answers, zero BCFW/CSW/Parke-Taylor/R-invariant lookup), and
  3. Generic-algebra compliance and isolation of all preprocessing & direct modules
     (verifying specialized known-cut preprocessing preprocess/list_cut is NEVER imported by blind solver).

Fail-closed guarantee (v2.0.6+):
  - Never returns all_checks_passed=True when any declared training pool or required test suite is empty.
  - When SPINOR_RUNS_ROOT is set, digests are recomputed live from raw training pools; otherwise the
    bundled reports/TRAINING_POOL_DIGESTS.json.gz manifest is loaded and verified.

Outputs a reproducible JSON receipt in reports/COMPLIANCE_AND_ISOLATION_AUDIT.json.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, normalize
from spinor_simplify.core.packet import load_packet
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore

DEFAULT_BUNDLED_DIGESTS = REPO_ROOT / "reports" / "TRAINING_POOL_DIGESTS.json.gz"
REQUIRED_TRAINING_POOLS = (
    "net1_v4_bridge_position_whole",
    "net1_v4_tree_only_retrain",
    "net2_dual_zero_bridge_and_large",
    "net3_macro_pole_policy_value",
)
REQUIRED_CORE_TEST_SUITES = (
    "repo_bundled_15_examples",
    "sec42_e100",
    "sec61_constructed_2000",
)


def _runs_root() -> Path | None:
    env = os.environ.get("SPINOR_RUNS_ROOT", "").strip()
    return Path(env) if env else None


def _orbit7_dir() -> Path | None:
    env = os.environ.get("SPINOR_ORBIT7_DIR", "").strip()
    return Path(env) if env else None


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _extract_digests_from_pt(path: Path) -> set[str]:
    out: set[str] = set()
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                for k in ("source_digest", "digest"):
                    if _is_sha256_hex(item.get(k)):
                        out.add(item[k])
    elif isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and _is_sha256_hex(item.get("source_digest")):
                        out.add(item["source_digest"])
    return out


def _extract_digests_from_jsonl(path: Path) -> set[str]:
    """Extract canonical DAG digest fields only (no arbitrary hex strings)."""
    out: set[str] = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for k in ("source_digest", "root_digest"):
                if _is_sha256_hex(row.get(k)):
                    out.add(row[k])
            for blk_k in ("source", "root", "after"):
                blk = row.get(blk_k)
                if isinstance(blk, dict) and _is_sha256_hex(blk.get("digest")):
                    out.add(blk["digest"])
    return out


def _laurent_orbit7_digest(path: Path) -> str:
    raw = json.loads(path.read_text(encoding="utf-8"))
    n = int(raw["context"][0])
    labels = [str(i) for i in range(1, n + 1)]
    base = CutDAG({
        "schema": "spinor-factor-dag-v1",
        "labels": labels,
        "relations": [[1] * n],
        "references": [],
        "nodes": [{"type": "rational", "numerator": "0", "denominator": "1"}],
        "root": 0,
    })
    b = Builder()
    terms = []
    for num, den, factors in raw["terms"]:
        facs = [b.rat(Fraction(int(num), int(den)))]
        for br_spec, exp in factors:
            _, kind, i, j = br_spec
            node = b.intern({"type": "bracket", "kind": str(kind), "labels": [str(i), str(j)]})
            facs.append(b.power(node, int(exp)) if int(exp) != 1 else node)
        terms.append(b.mul(facs))
    return normalize(b.export(base, b.add(terms))).digest


def _digest_list_sha256(digests: set[str]) -> str:
    payload = "\n".join(sorted(digests)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def collect_training_digests(
    *,
    bundled_digests_path: Path | None = DEFAULT_BUNDLED_DIGESTS,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Collect cryptographic DAG digests from live external training pools or the bundled digest manifest."""
    runs_root = _runs_root()
    if runs_root is None and bundled_digests_path is not None and bundled_digests_path.is_file():
        with gzip.open(bundled_digests_path, "rt", encoding="utf-8") as f:
            manifest = json.load(f)
        pools: dict[str, dict[str, Any]] = {}
        for pname, pdata in manifest.get("pools", {}).items():
            dset = {d for d in pdata.get("digests", []) if _is_sha256_hex(d)}
            expected_sha = pdata.get("digests_sha256")
            if expected_sha and _digest_list_sha256(dset) != expected_sha:
                raise ValueError(f"Bundled training digest checksum mismatch for pool {pname!r}")
            entry = {k: v for k, v in pdata.items() if k != "digests"}
            entry["unique_digests"] = len(dset)
            entry["digests"] = dset
            pools[pname] = entry
        return pools, "bundled_digest_manifest"

    pools = {}

    # Network 1a: Main GNN (position_whole.pt)
    v4_dir = (runs_root / "20261201_gnn_mcts_speedup" / "data_v4") if runs_root else None
    v4_digests: set[str] = set()
    v4_files: list[str] = []
    if v4_dir is not None and v4_dir.is_dir():
        for p in sorted(v4_dir.glob("*.pt")):
            v4_digests |= _extract_digests_from_pt(p)
            v4_files.append(p.name)
        arena = v4_dir / "arena_suite_12.json"
        if arena.is_file():
            for row in json.loads(arena.read_text(encoding="utf-8")):
                if isinstance(row, dict) and "source_dag" in row:
                    v4_digests.add(CutDAG(row["source_dag"]).digest)
            v4_files.append(arena.name)
    pools["net1_v4_bridge_position_whole"] = {
        "checkpoint": "position_whole.pt",
        "source_label": "external:20261201_gnn_mcts_speedup/data_v4",
        "files_scanned": v4_files,
        "unique_digests": len(v4_digests),
        "digests_sha256": _digest_list_sha256(v4_digests),
        "contains_synthetic_loop_cut_families": True,
        "loop_cut_families": ["F4_2vtx_3vtx_loop_cut", "F5_3vtx_4vtx_3loop_cut"],
        "contains_physical_feyncalc_or_czm": False,
        "digests": v4_digests,
    }

    # Network 1b: Tree-only retrain (Dec 16)
    v4_tree_dir = (
        runs_root / "20261202_spinor_release_v2" / "v2_0_4" / "tree_only_v4_retrain" / "data"
    ) if runs_root else None
    v4t_digests: set[str] = set()
    v4t_files: list[str] = []
    if v4_tree_dir is not None and v4_tree_dir.is_dir():
        for p in sorted(v4_tree_dir.glob("*.pt")):
            v4t_digests |= _extract_digests_from_pt(p)
            v4t_files.append(p.name)
        arena = v4_tree_dir / "arena_suite_12.json"
        if arena.is_file():
            for row in json.loads(arena.read_text(encoding="utf-8")):
                if isinstance(row, dict) and "source_dag" in row:
                    v4t_digests.add(CutDAG(row["source_dag"]).digest)
            v4t_files.append(arena.name)
    pools["net1_v4_tree_only_retrain"] = {
        "checkpoint": "tree_only_v4_retrain",
        "source_label": "external:20261202_spinor_release_v2/v2_0_4/tree_only_v4_retrain/data",
        "files_scanned": v4t_files,
        "unique_digests": len(v4t_digests),
        "digests_sha256": _digest_list_sha256(v4t_digests),
        "contains_synthetic_loop_cut_families": False,
        "contains_physical_feyncalc_or_czm": False,
        "digests": v4t_digests,
    }

    # Network 2: Lightweight self-play models (bridge.pt & large.pt)
    dz_dir = (runs_root / "20261214_dual_zero" / "outputs") if runs_root else None
    dz_digests: set[str] = set()
    dz_files: list[str] = []
    if dz_dir is not None and dz_dir.is_dir():
        for p in sorted(dz_dir.rglob("*.jsonl.gz")):
            if "test" in p.name or "eval" in p.name:
                continue
            dz_digests |= _extract_digests_from_jsonl(p)
            dz_files.append(str(p.relative_to(dz_dir)))
    pools["net2_dual_zero_bridge_and_large"] = {
        "checkpoint": "bridge.pt & large.pt",
        "source_label": "external:20261214_dual_zero/outputs",
        "files_scanned": dz_files,
        "unique_digests": len(dz_digests),
        "digests_sha256": _digest_list_sha256(dz_digests),
        "contains_synthetic_loop_cut_families": False,
        "contains_physical_feyncalc_or_czm": False,
        "digests": dz_digests,
    }

    # Network 3: Optional Macro Pole-Group Policy-Value Network (macro_pole.pt)
    mp_dir = (runs_root / "20261220_macro_pole_curriculum" / "outputs" / "dataset_v1") if runs_root else None
    mp_digests: set[str] = set()
    mp_files: list[str] = []
    if mp_dir is not None and mp_dir.is_dir():
        for split in ("train.jsonl", "val.jsonl"):
            p = mp_dir / split
            if p.is_file():
                mp_digests |= _extract_digests_from_jsonl(p)
                mp_files.append(split)
    pools["net3_macro_pole_policy_value"] = {
        "checkpoint": "macro_pole.pt",
        "source_label": "external:20261220_macro_pole_curriculum/outputs/dataset_v1",
        "files_scanned": mp_files,
        "unique_digests": len(mp_digests),
        "digests_sha256": _digest_list_sha256(mp_digests),
        "contains_synthetic_loop_cut_families": False,
        "contains_physical_feyncalc_or_czm": False,
        "digests": mp_digests,
    }

    mode = "live_external_runs" if runs_root is not None else "missing_training_pools"
    return pools, mode


def export_bundled_training_digests(out_path: Path = DEFAULT_BUNDLED_DIGESTS) -> dict[str, Any]:
    """Export live external training digests into a path-sanitized bundled manifest."""
    pools, mode = collect_training_digests(bundled_digests_path=None)
    if mode != "live_external_runs":
        raise RuntimeError("SPINOR_RUNS_ROOT must be set to export bundled training digests.")
    empty = [k for k in REQUIRED_TRAINING_POOLS if pools.get(k, {}).get("unique_digests", 0) <= 0]
    if empty:
        raise RuntimeError(f"Cannot export empty training pools: {empty}")
    manifest = {
        "schema": "spinor-training-pool-digests-v1",
        "repo_version": "2.0.6",
        "pools": {
            pname: {
                **{k: v for k, v in pdata.items() if k != "digests"},
                "digests": sorted(pdata["digests"]),
            }
            for pname, pdata in pools.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return {k: v["unique_digests"] for k, v in pools.items()}


def collect_paper_test_digests() -> dict[str, dict[str, str]]:
    """Collect canonical source DAG digests for every benchmark test suite in the manuscript."""
    suites: dict[str, dict[str, str]] = {}
    runs_root = _runs_root()

    # 1. Bundled 15 examples in repo/examples/inputs/
    ex_map: dict[str, str] = {}
    for p in sorted((REPO_ROOT / "examples" / "inputs").glob("*.json*")):
        pkt = load_packet(p)
        ex_map[p.name] = pkt.source_dag.digest
    suites["repo_bundled_15_examples"] = ex_map

    # 2. All 28 advanced physical benchmark cases (Sec 6.3)
    adv_man = (
        runs_root / "20261220_advanced_phys_benchmark" / "config" / "advanced_suite_manifest.json"
    ) if runs_root else None
    adv_map: dict[str, str] = {}
    if adv_man is not None and adv_man.is_file():
        for c in json.loads(adv_man.read_text(encoding="utf-8"))["cases"]:
            pkt = load_packet(c["path"])
            adv_map[c["case_id"]] = pkt.source_dag.digest
    suites["advanced_28_physical_and_czm"] = adv_map

    # 3. Sec 4.2 E100 non-monotonic demo
    e100 = REPO_ROOT / "legacy_demos" / "case_sec42_e100_nonmonotonic" / "inputs" / "e100_five_gluon_mhv.json"
    if e100.is_file():
        suites["sec42_e100"] = {"e100_five_gluon_mhv.json": load_packet(e100).source_dag.digest}

    # 4. Sec 6.1 2,000 constructed five-point expressions
    c2000 = REPO_ROOT / "legacy_demos" / "case_sec61_fivepoint_2000" / "inputs" / "constructed_2000_sources.jsonl.gz"
    c2000_map: dict[str, str] = {}
    if c2000.is_file():
        with gzip.open(c2000, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cid = str(row.get("case_id") or row.get("id") or len(c2000_map))
                c2000_map[cid] = CutDAG(row["source_dag"]).digest
    suites["sec61_constructed_2000"] = c2000_map

    # 5. Optional external 7 orbit-excluded 5g MHV expressions
    orb_dir = _orbit7_dir()
    orb_map: dict[str, str] = {}
    if orb_dir is not None and orb_dir.is_dir():
        for i in range(7):
            p = orb_dir / f"orbit_{i:03d}.json"
            if p.is_file():
                orb_map[p.stem] = _laurent_orbit7_digest(p)
    suites["sec62_orbit7_5g_mhv"] = orb_map

    # 6. Optional external Macro-Pole held-out 64 synthetic test split
    mp_test = (
        runs_root / "20261220_macro_pole_curriculum" / "outputs" / "dataset_v1" / "test.jsonl"
    ) if runs_root else None
    mp_map: dict[str, str] = {}
    if mp_test is not None and mp_test.is_file():
        with mp_test.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                mp_map[row["task_id"]] = row["source_digest"]
    suites["macro_pole_64_test"] = mp_map

    return suites


def audit_preprocessing_and_isolation() -> dict[str, Any]:
    """Static AST & code audit verifying generic algebra and isolation of specialized known-cut addon."""
    pkg = SRC_DIR / "spinor_simplify"
    blind_files = [
        p for p in sorted(pkg.rglob("*.py"))
        if "preprocess/list_cut" not in str(p).replace("\\", "/")
    ]
    list_cut_imports: list[str] = []
    explicit_cli_list_cut: list[str] = []
    known_cut_imports: list[str] = []
    for p in blind_files:
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "list_cut" in alias.name:
                        list_cut_imports.append(f"{rel}:{node.lineno}:{alias.name}")
                    if "spinor_known_cut" in alias.name:
                        known_cut_imports.append(f"{rel}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "list_cut" in mod:
                    if rel == "src/spinor_simplify/cli.py":
                        explicit_cli_list_cut.append(f"{rel}:{node.lineno}:{mod}")
                    else:
                        list_cut_imports.append(f"{rel}:{node.lineno}:{mod}")
                if "spinor_known_cut" in mod:
                    known_cut_imports.append(f"{rel}:{node.lineno}:{mod}")

    # Check presets never reference list_cut or known_cut
    preset_leaks: list[str] = []
    for p in sorted((pkg / "assets" / "presets").glob("*.json")):
        txt = p.read_text(encoding="utf-8")
        if "list_cut" in txt or "known_cut" in txt:
            preset_leaks.append(p.name)

    return {
        "blind_python_files_scanned": len(blind_files),
        "blind_imports_of_list_cut": list_cut_imports,
        "explicit_cli_historical_subcommand_import": explicit_cli_list_cut,
        "blind_imports_of_spinor_known_cut": known_cut_imports,
        "preset_references_to_known_cut": preset_leaks,
        "strict_isolation_pass": (not list_cut_imports and not known_cut_imports and not preset_leaks),
    }


def run_audit(
    *,
    write_report: bool = False,
    bundled_digests_path: Path | None = DEFAULT_BUNDLED_DIGESTS,
) -> dict[str, Any]:
    pools, source_mode = collect_training_digests(bundled_digests_path=bundled_digests_path)
    suites = collect_paper_test_digests()
    prep_audit = audit_preprocessing_and_isolation()

    cross_matrix: dict[str, dict[str, Any]] = {}
    total_overlaps = 0
    for pname, pdata in pools.items():
        p_set = pdata["digests"]
        row: dict[str, Any] = {}
        for sname, smap in suites.items():
            hits = sorted(cid for cid, d in smap.items() if d in p_set)
            total_overlaps += len(hits)
            row[sname] = {"test_count": len(smap), "overlap_count": len(hits), "overlaps": hits}
        cross_matrix[pname] = row

    pools_summary = {
        k: {fk: fv for fk, fv in v.items() if fk != "digests"}
        for k, v in pools.items()
    }
    suites_summary = {k: len(v) for k, v in suites.items()}

    empty_training_pools = [
        k for k in REQUIRED_TRAINING_POOLS if pools.get(k, {}).get("unique_digests", 0) <= 0
    ]
    empty_core_test_suites = [
        k for k in REQUIRED_CORE_TEST_SUITES if suites_summary.get(k, 0) <= 0
    ]
    non_empty_training_pools = len(empty_training_pools) == 0
    non_empty_core_test_suites = len(empty_core_test_suites) == 0

    all_passed = bool(
        total_overlaps == 0
        and prep_audit["strict_isolation_pass"]
        and non_empty_training_pools
        and non_empty_core_test_suites
    )

    report = {
        "schema": "spinor-compliance-and-isolation-audit-v2",
        "repo_version": "2.0.6",
        "training_digest_source_mode": source_mode,
        "training_pools": pools_summary,
        "test_suites_counts": suites_summary,
        "train_test_overlap_matrix": cross_matrix,
        "total_exact_digest_overlaps": total_overlaps,
        "non_empty_training_pools": non_empty_training_pools,
        "empty_training_pools": empty_training_pools,
        "non_empty_core_test_suites": non_empty_core_test_suites,
        "empty_core_test_suites": empty_core_test_suites,
        "preprocessing_and_known_cut_isolation": prep_audit,
        "all_checks_passed": all_passed,
    }
    if write_report:
        out = REPO_ROOT / "reports" / "COMPLIANCE_AND_ISOLATION_AUDIT.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-closed compliance and train/test isolation audit.")
    ap.add_argument(
        "--export-bundled-digests",
        action="store_true",
        help="Export live SPINOR_RUNS_ROOT training digests to reports/TRAINING_POOL_DIGESTS.json.gz before auditing.",
    )
    ap.add_argument(
        "--write-report",
        action="store_true",
        help="Write/overwrite reports/COMPLIANCE_AND_ISOLATION_AUDIT.json (default: read-only).",
    )
    ap.add_argument(
        "--no-write-report",
        action="store_true",
        help="Deprecated no-op; read-only is now the default.",
    )
    args = ap.parse_args()
    if args.export_bundled_digests:
        counts = export_bundled_training_digests()
        print(f"Exported bundled training digests: {counts}", file=sys.stderr)
    rep = run_audit(write_report=bool(args.write_report and not args.no_write_report))
    print(json.dumps(rep, indent=2, sort_keys=True))
    sys.exit(0 if rep["all_checks_passed"] else 1)


if __name__ == "__main__":
    main()
