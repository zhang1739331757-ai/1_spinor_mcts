"""Tests for grouped contractions, parameter splitting, and little-group sector splitting."""
from __future__ import annotations

from pathlib import Path

from spinor_simplify import Simplifier, load_preset, parse_packet
from spinor_simplify.preprocess import split_by_little_group, split_by_parameters


def test_grouped_contraction_on_feyncalc5(example_inputs: Path):
    fc5 = example_inputs / "feyncalc5.json"
    cfg = load_preset("fast_tree_direct").with_budget(allow_exact_chart=False)
    res = Simplifier(cfg).simplify_file(fc5)
    assert res.attribution["source"]["T"] == 60
    assert res.attribution["endpoint"]["T"] == 15
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True


def test_parameter_split_simplifies_blocks_and_replays():
    expr = (
        "x1[1] * (<1 2>*<3 4> - <1 3>*<2 4> + <1 4>*<2 3> + <1 2>^3 / (<1 4>*<2 3>))"
        " + x1[2] * (<1 2>*[2 3] + <1 4>*[4 3] + <1 3>*[1 3])"
    )
    pkt = parse_packet(expr, labels=["1", "2", "3", "4"])
    blocks = split_by_parameters(pkt.source_dag)
    assert len(blocks) == 2

    res = Simplifier("fast_tree_direct").simplify(pkt)
    assert res.attribution["endpoint"]["T"] < res.attribution["source"]["T"]
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
    assert any(s.get("method") == "parameter_split" for s in res.stages)


def test_little_group_split_separates_mixed_helicity_sectors():
    sector_a = (
        "(<1 2>*<3 4> - <1 3>*<2 4> + <1 4>*<2 3>) * <1 2>^2 / (<1 4>*<2 3>*<3 4>)"
        " + <1 2>^3 / (<1 4>*<2 3>)"
    )
    sector_b = "[1 2]^2 / <3 4>"
    pkt = parse_packet(f"({sector_a}) + ({sector_b})", labels=["1", "2", "3", "4"])

    sectors = split_by_little_group(pkt.source_dag)
    assert len(sectors) == 2

    res = Simplifier("fast_tree_direct").simplify(pkt)
    assert res.attribution["endpoint"]["T"] == 2
    assert any(s.get("method") == "little_group_split" for s in res.stages)
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
