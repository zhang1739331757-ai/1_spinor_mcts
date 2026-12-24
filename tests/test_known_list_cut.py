"""Known-case unit and opt-in reproduction tests. No answer lookup in the forward pipeline."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from spinor_simplify.cli import build_parser, main
from spinor_simplify.core.dag import CutDAG, compact_text
from spinor_simplify.core.packet import load_packet
from spinor_simplify.preprocess import PreprocessConfig
from spinor_simplify.preprocess import list_cut as cut


@pytest.fixture
def known():
    value = os.getenv("SPINOR_KNOWN_CUT_PATH")
    if not value:
        pytest.skip("set SPINOR_KNOWN_CUT_PATH to the exposed original three-vertex packet")
    return Path(value)


def test_no_automatic_dispatch():
    # Parser construction, the ordinary solver and preprocessing have no dependency on the extension.
    script = """import sys
from spinor_simplify import Simplifier
from spinor_simplify.cli import build_parser
build_parser()
Simplifier('loop_cut_preprocess')
assert not any(k.startswith(('spinor_known_cut','spinor_simplify.preprocess.list_cut')) for k in sys.modules)
"""
    subprocess.run([sys.executable, "-s", "-B", "-c", script], check=True)
    assert not any("list_cut" in k for k in PreprocessConfig.__dataclass_fields__)


def test_command_excludes_search_and_midpoint():
    parser = build_parser()
    args = ["preprocess-list-cut", "--input", "raw.json"]
    parser.parse_args([*args, "--output", "fresh"])
    parser.parse_args([*args, "--verify", "complete"])
    for extra in [[], ["--output", "fresh", "--verify", "same"],
                  ["--output","fresh","--preset","cascade_gnn_default"],
                  ["--output","fresh","--constant","part.json"]]:
        with pytest.raises(SystemExit):
            parser.parse_args([*args, *extra])


def test_foreign_input_rejected_before_historical_code(example_inputs, tmp_path):
    out = tmp_path/"no-result"
    foreign = example_inputs/"loop3_5pt_parametric.json"
    assert main(["preprocess-list-cut", "--input", str(foreign), "--output", str(out)]) != 0
    assert not out.exists()


def test_no_overwrite(tmp_path):
    old = tmp_path/"keep"
    old.mkdir()
    f = old/"expression.txt"
    f.write_text("unchanged")
    assert main(["preprocess-list-cut","--input","missing","--output",str(old)]) != 0
    assert f.read_text() == "unchanged"


def test_reject_unknown_input_with_removed_guards_or_extra_hints(known, tmp_path):
    p = load_packet(known)
    raw = p.to_record()
    out = tmp_path/"modified.json"
    for change in ({"source_nonzero_guards": raw["source_nonzero_guards"][:-1]},
                   {"process": {"name": "untrusted"}}, {"target": {}},
                   {"source_dag": p.source_dag.affine_coefficients()[0].record}):
        out.write_text(json.dumps({**raw, **change}))
        with pytest.raises(ValueError):
            cut.preprocess_list_cut(out)


def test_known_packet_is_bound_after_recompression(known, tmp_path):
    packet = cut._packet(known)
    repacked = tmp_path/"permuted-guards.json"
    raw = packet.to_record()
    raw["source_nonzero_guards"].reverse()
    repacked.write_text(json.dumps(raw,sort_keys=True))
    other = cut._packet(repacked)
    assert other.source_sha256 != packet.source_sha256
    assert other.canonical_packet_sha256 == packet.canonical_packet_sha256


def test_reject_partial_masks_and_ambiguous_orders():
    screen = pytest.importorskip("spinor_known_cut._screen")
    partial = dict(mask=1, scale_mod_prime=1)
    full = dict(mask=3, scale_mod_prime=1)
    for survivors in ([], [partial], [full, full], [dict(full,scale_mod_prime=2)]):
        with pytest.raises(ValueError):
            screen.select_full(dict(survivors=survivors, full_mask=3, checks=[{}]*4))
    with pytest.raises(ValueError):
        screen.select_full(dict(survivors=[full], full_mask=3, checks=[{}]))


def test_no_output_on_failed_identity(known, tmp_path, monkeypatch):
    ext = pytest.importorskip("spinor_known_cut")
    out = tmp_path/"bad"
    monkeypatch.setattr(cut, "split_and_verify",
                        lambda packet: (packet.source_dag.affine_coefficients(), {}, []))
    monkeypatch.setattr(ext, "rebuild", lambda packet, parts: (parts[0], {}))

    def fail(*args):
        raise ValueError("unverified")

    monkeypatch.setattr(cut, "verify_end", fail)
    assert main(["preprocess-list-cut", "--input", str(known), "--output", str(out)]) != 0
    assert not out.exists()


def test_known_cut_result_cannot_be_submitted_as_a_source(tmp_path):
    f = tmp_path/"result.json"
    f.write_text(json.dumps(dict(schema="known-list-cut-v1", expression={}, nonzero_guards=[],
                                  unknown_forward_discovery=False)))
    with pytest.raises(ValueError):
        load_packet(f)


def test_broken_verification_inputs_fail_fast(tmp_path, known):
    f = tmp_path/"result.json.gz"
    record = dict(schema="known-list-cut-v1", accepted=True, scope="exposed_historical_reproduction",
                  source_sha256="changed", unknown_forward_discovery=False)
    for variant in (record,dict(record,unknown_forward_discovery=True)):
        f.write_bytes(gzip.compress(json.dumps(variant).encode(),mtime=0))
        with pytest.raises(ValueError):
            cut.verify_list_cut(known,tmp_path)


def test_explicit_reproduction_without_search(known, tmp_path, monkeypatch):
    if os.getenv("SPINOR_KNOWN_CUT_FULL") != "1":
        pytest.skip("full raw-file regression is opt-in")
    pytest.importorskip("spinor_known_cut")
    import torch
    from spinor_simplify.solver import Simplifier
    from spinor_simplify.search import mcts_bridge, zero
    from spinor_simplify.direct.sparse_chart import delayed_combine, refine

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected solver, GNN, search or sparse lift during cut preparation")

    monkeypatch.setattr(torch.nn.Module, "_call_impl", unexpected)
    monkeypatch.setattr(torch, "load", unexpected)
    monkeypatch.setattr(Simplifier, "simplify", unexpected)
    monkeypatch.setattr(mcts_bridge, "run_mcts_bridge", unexpected)
    monkeypatch.setattr(zero, "search_root", unexpected)
    monkeypatch.setattr(delayed_combine, "lift", unexpected)
    monkeypatch.setattr(refine, "reduce", unexpected)
    out = tmp_path/"proof"
    assert main(["preprocess-list-cut","--input",str(known),"--output",str(out)]) == 0
    rec = cut.verify_list_cut(known, out)
    prefix, proof = rec["affine"], rec["verification"]
    assert [(x["T"], x["C"]) for x in (prefix["source"], prefix["blocks"]["0"], proof["endpoint"])] == [
        (134577,1245356),(24700,1066854),(85,234)]
    assert set(prefix["exact_zeros"]) == set("12345")
    assert proof["branch_terms"] == [4,77,4]
    assert proof["difference"]["exact_difference_zero"] is True
    assert proof["common_domain"]["exact_common_domain_nonempty"] is True
    assert proof["domain_guard_count"] == 55 and proof["input_guard_count"] == 20
    assert rec["gnn_forwards"] == rec["mcts_visits"] == 0
    assert rec["unknown_forward_discovery"] is False
    assert compact_text(CutDAG(rec["expression"])) == (out/"expression.txt").read_text().strip()
    with pytest.raises(ValueError):
        load_packet(out/"result.json.gz")
    (out/"expression.txt").write_text("1")
    with pytest.raises(ValueError):
        cut.verify_list_cut(known,out)
