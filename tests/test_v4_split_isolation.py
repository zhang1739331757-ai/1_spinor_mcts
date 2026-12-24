"""Tests for V4 curriculum/self-play split isolation and tree-only family restriction."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
V4_DIR = REPO_ROOT / "scripts" / "v4_training"
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))

import run_v4_alphazero as az
import train_v4_from_scratch as tfs


def test_tree_families_have_only_single_momentum_relation():
    assert set(az.TREE_FAMILIES) == {
        "F1_n45_bridge_trap",
        "F2_n56_multipole",
        "F3_n6_large_composite",
        "F6_n67_cross_group_trap",
    }
    for fam in az.TREE_FAMILIES:
        for idx in range(3):
            dag = az.generate_family_dag(fam, idx, seed=20261216, adv_model=None)
            assert len(dag.record["relations"]) == 1, f"{fam} generated multi-relation loop topology"


def test_arena_suite_rejects_and_excludes_forbidden_digests(tmp_path: Path):
    # First build a small tree-only arena suite cleanly.
    arena_path = tmp_path / "arena.json"
    suite = az.build_arena_suite(arena_path, seed=20269999, families=az.TREE_FAMILIES[:2], per_family=1)
    assert len(suite) == 2
    first_digest = az.CutDAG(suite[0]["source_dag"]).digest

    # Re-reading the same arena file when one of its digests is forbidden must fail hard.
    with pytest.raises(RuntimeError, match="overlaps"):
        az.build_arena_suite(
            arena_path,
            seed=20269999,
            families=az.TREE_FAMILIES[:2],
            per_family=1,
            forbidden_digests={first_digest},
        )

    # Fresh build with first_digest forbidden must skip it and select a disjoint expression.
    arena_path2 = tmp_path / "arena2.json"
    suite2 = az.build_arena_suite(
        arena_path2,
        seed=20269999,
        families=az.TREE_FAMILIES[:2],
        per_family=1,
        forbidden_digests={first_digest},
    )
    digests2 = {az.CutDAG(x["source_dag"]).digest for x in suite2}
    assert first_digest not in digests2


def test_collect_external_digests_reads_examples():
    digests = tfs.collect_external_digests([REPO_ROOT / "examples" / "inputs"])
    assert len(digests) >= 5


def test_train_v4_from_scratch_out_dir_optional(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_v4_from_scratch.py", "--preset", "standard"])
    args = tfs.parse_args()
    assert args.preset == "standard"
    assert args.out_dir is None
