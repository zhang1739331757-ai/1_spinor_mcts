"""Tests for exact_chart (4/5/6-pt MHV), relabeling invariance, opaque rejection, and fail-closed seal audit."""
from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
import pytest

from spinor_simplify import CutDAG, Simplifier, audit_sealed_run, load_packet
from spinor_simplify.core.dag import metric
from spinor_simplify.direct import exact_chart_transform


def test_four_and_five_point_examples_collapse(example_inputs: Path):
    for name in ("tree4_mhv.json", "tree5_mhv.json"):
        res = Simplifier("fast_tree_direct").simplify_file(example_inputs / name)
        assert res.attribution["endpoint"]["T"] == 1
        assert res.attribution["termination_status"] == "compact_monomial"
        assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True


def test_six_point_mhv_full_feynman_and_cryptographic_seal_binding(example_inputs: Path, tmp_path: Path):
    mhv6_path = example_inputs / "tree6_mhv_full.json.gz"
    out_dir = tmp_path / "mhv6_out"
    res = Simplifier("cascade_gnn_default").simplify_file(mhv6_path, output_dir=out_dir)

    assert res.attribution["source"]["T"] == 3033
    assert res.attribution["source"]["C"] == 76817
    assert res.attribution["after_preprocess"]["T"] == 666
    assert res.attribution["after_preprocess"]["C"] == 14373
    assert res.attribution["endpoint"]["T"] == 1
    assert res.attribution["endpoint"]["C"] == 20
    assert res.attribution["termination_status"] == "compact_monomial"
    assert res.attribution["search_attribution"]["real_gnn_forwards"] == 0
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True

    # Independent audit against exact original source passes
    audit = audit_sealed_run(out_dir, mhv6_path)
    assert audit["full_source_binding_verified"] is True
    assert audit["exact_common_domain_nonempty"] is True

    # Regression check: removing even ONE original nonzero guard (with identical source_dag) MUST fail verify!
    raw = json.loads(gzip.decompress(mhv6_path.read_bytes()))
    raw["source_nonzero_guards"] = raw["source_nonzero_guards"][:-1]
    altered_path = tmp_path / "mhv6_altered_guard.json"
    altered_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256|canonical packet|guards"):
        audit_sealed_run(out_dir, altered_path)

    # Relabeling invariance check on 666-term intermediate state
    dag8 = CutDAG(res.stages[7]["endpoint"])
    perm = {"1": "3", "2": "5", "3": "1", "4": "2", "5": "4", "6": "6"}
    rec = copy.deepcopy(dag8.record)
    for node in rec["nodes"]:
        if node["type"] == "bracket":
            node["labels"] = [perm[x] for x in node["labels"]]
    ep_perm, _ = exact_chart_transform(CutDAG(rec))
    assert metric(ep_perm)["T"] == 1


def test_opaque_six_point_rejects_chart_expansion_and_retains_prefix(example_inputs: Path):
    res = Simplifier("fast_tree_direct").simplify_file(example_inputs / "tree6_opaque.json")
    assert res.attribution["source"]["T"] == 494
    assert res.attribution["after_preprocess"]["T"] == 176
    assert res.attribution["endpoint"]["T"] == 176
    assert res.attribution["termination_status"] == "reduced_prefix"
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
