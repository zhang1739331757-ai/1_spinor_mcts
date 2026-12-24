"""Tests for human-readable I/O, strict packet sanitization, packaged assets, and anti-leakage boundaries."""
from __future__ import annotations

from pathlib import Path
import pytest

from spinor_simplify import (
    format_expression,
    list_presets,
    load_packet,
    parse_expression,
    parse_packet,
    validate_and_strip_packet,
)
from spinor_simplify.config import get_presets_dir
from spinor_simplify.core.dag import metric


def test_parse_and_format_roundtrip():
    expr = "-<1 2>^3 / (<1 6> * <2 3> * <3 4> * <4 5> * <5 6>)"
    dag = parse_expression(expr, labels=["1", "2", "3", "4", "5", "6"])
    m = metric(dag)
    assert m["T"] == 1
    assert "<1 2>" in format_expression(dag)


def test_parse_with_parameters_and_composite_denominator():
    expr = "x1[1] * <1 2> / (<1 3>*[3 1] + <1 4>*[4 1]) + x1[2] * [1 2] / <3 4>"
    pkt = parse_packet(expr, labels=["1", "2", "3", "4"])
    assert len(pkt.source_nonzero_guards) == 2
    assert sorted({n["name"] for n in pkt.source_dag.nodes if n["type"] == "parameter"}) == ["x1[1]", "x1[2]"]
    rendered = format_expression(pkt.source_dag)
    assert "x1[1]" in rendered and "x1[2]" in rendered
    assert '{"name":' not in rendered


def test_packet_strips_process_and_rejects_leaked_target_keys(example_inputs: Path):
    pkt = load_packet(example_inputs / "tree6_mhv_full.json.gz")
    assert not hasattr(pkt, "process")
    assert "process" not in pkt.to_record()
    assert len(pkt.source_nonzero_guards) == 24

    # Adding process metadata is stripped silently; adding target/answer keys must raise
    with_proc = pkt.to_record()
    with_proc["process"] = {"helicities": [-1, -1, 1, 1, 1, 1]}
    cleaned = validate_and_strip_packet(with_proc)
    assert cleaned.canonical_packet_sha256 == pkt.canonical_packet_sha256

    bad = pkt.to_record()
    bad["parke_taylor"] = "leaked"
    with pytest.raises(ValueError, match="Forbidden target/answer keys"):
        validate_and_strip_packet(bad)


def test_presets_packaged_inside_wheel_and_synced(repo_root: Path):
    presets = list_presets()
    expected = {
        "fast_tree_direct",
        "cascade_gnn_default",
        "cascade_uniform_control",
        "loop_cut_preprocess",
        "sixpoint_large_budget",
        "curriculum_training",
    }
    assert expected <= set(presets.keys())
    packaged = get_presets_dir()
    top_cfg = repo_root / "configs" / "presets"
    if top_cfg.is_dir():
        for name in expected:
            assert (packaged / f"{name}.json").read_bytes() == (top_cfg / f"{name}.json").read_bytes()


def test_static_anti_answer_generation_boundary(repo_root: Path):
    """Ensure zero retired answer-generating modules exist anywhere in src/spinor_simplify/."""
    forbidden_tokens = (
        "tree_candidate",
        "loop_candidate",
        "cut_sum",
        "grassmann_ansatz",
        "loop_super_cut_native",
        "TreePhysics",
        "CutPhysics",
        "CutSumPhysics",
    )
    src_root = repo_root / "src" / "spinor_simplify"
    for py_file in src_root.rglob("*.py"):
        if "core/kernel/" in py_file.as_posix():
            continue
        text = py_file.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden answer-generator token {tok!r} found in {py_file}"


def test_portable_shipped_imports_and_no_machine_paths(repo_root: Path):
    """Ensure shipped sources contain no machine-specific paths and import cleanly."""
    import importlib

    src_root = repo_root / "src"
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        assert "/home/cy" not in text, f"Hardcoded machine path found in {py_file}"
        assert "Workspace2" not in text, f"Hardcoded workspace path found in {py_file}"

    bl = importlib.import_module("spinor_mcts.runtime.blind_launch")
    assert "Workspace2" not in str(bl.RESOURCE_LOCK)
    assert "spinor-simplify" in str(bl.CHECKOUT)
    importlib.import_module("spinor_mcts.runtime.blind_stage")
    importlib.import_module("spinor_mcts.evaluation.cut_structure")
    importlib.import_module("spinor_mcts.cli.solve_bridge")
    importlib.import_module("spinor_simplify.core.kernel")
    sa = importlib.import_module("spinor_simplify.core.kernel.source_algebra")
    ident = sa._identity()
    assert ident["pid"] > 0 and ident["boot_id"]
