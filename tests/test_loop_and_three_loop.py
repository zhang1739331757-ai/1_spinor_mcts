"""Tests for source-derived loop factor separation and compliant 3-loop 5-point preprocessing."""
from __future__ import annotations

from pathlib import Path
import pytest

from spinor_simplify import Simplifier, load_packet, parse_packet
from spinor_simplify.preprocess import separate_loop_factors, split_by_parameters


def test_loop_factor_separation_and_local_simplification_synthetic_2vertex():
    labels = ["1", "2", "3", "4", "l1", "l2"]
    relations = [
        [1, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, -1, -1],
    ]
    expr = (
        "(<1 2>*<l1 l2> - <1 l1>*<2 l2> + <1 l2>*<2 l1> + <1 2>^2 / (<2 l1>*<l1 l2>))"
        " * (<3 4> / <l1 l2>)"
    )
    pkt = parse_packet(expr, labels=labels, relations=relations)
    plan = separate_loop_factors(pkt.source_dag)
    assert plan["applicable"] is True
    assert len(plan["regions"]) >= 2

    res = Simplifier("loop_cut_preprocess").simplify(pkt)
    assert res.attribution["endpoint"]["T"] < res.attribution["source"]["T"]
    assert any(s.get("method") == "loop_topology" for s in res.stages)
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True


def test_one_loop_and_two_loop_examples_preprocess_and_replay(example_inputs: Path):
    for name in ("loop1_cut.json", "loop2_cut.json"):
        res = Simplifier("loop_cut_preprocess").simplify_file(example_inputs / name)
        assert res.attribution["endpoint"]["C"] <= res.attribution["source"]["C"]
        assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True


def test_three_loop_five_point_parametric_fixture_self_contained(example_inputs: Path):
    pkt = load_packet(example_inputs / "loop3_5pt_parametric.json")
    blocks = split_by_parameters(pkt.source_dag)
    assert len(blocks) == 2
    sample_block = next(iter(blocks.values()))
    plan = separate_loop_factors(sample_block)
    assert plan["applicable"] is True
    assert len(plan["vertices"]) == 3

    res = Simplifier("loop_cut_preprocess").simplify(pkt)
    assert res.attribution["endpoint"]["C"] < res.attribution["source"]["C"]
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True


def test_optional_full_list2_if_configured(optional_full_list2: Path | None):
    if optional_full_list2 is None:
        pytest.skip("SPINOR_FULL_LIST2_PATH not set (self-contained 3-loop fixture tested above)")
    pkt = load_packet(optional_full_list2)
    blocks = split_by_parameters(pkt.source_dag)
    assert len(blocks) >= 2
    cfg = Simplifier("loop_cut_preprocess").config.with_budget(total_seconds=45.0)
    res = Simplifier(cfg).simplify(pkt)
    assert res.attribution["endpoint"]["C"] <= res.attribution["source"]["C"]
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
