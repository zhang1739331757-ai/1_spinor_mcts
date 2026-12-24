"""Regression and integration tests for v2.0.2 Dual Zero self-play, verifier hardening, and sparse chart tools."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from spinor_simplify import (
    SignedZeroNet,
    Simplifier,
    ZeroNet,
    audit_sealed_run,
    load_config,
    load_packet,
    load_zero_model,
    parse_packet,
    validate_and_strip_packet,
)
from spinor_simplify.config import get_default_models_dir
from spinor_simplify.search.gnn_models import verify_registry
from spinor_simplify.search.zero_net import save_model
from spinor_simplify.training.zero_sources import make_source


def test_recursive_reject_hints_blocks_nested_forbidden_keys(example_inputs: Path):
    pkt = load_packet(example_inputs / "tree4_mhv.json")
    rec = pkt.to_record()
    for bad_key in ("bcfw", "csw", "r_invariant", "superamplitude", "teacher_trace", "target_complexity", "goal_t"):
        nested = dict(rec, metadata={"nested": [{bad_key: "leaked"}]})
        with pytest.raises(ValueError, match="Forbidden target/answer keys"):
            validate_and_strip_packet(nested)


def test_registry_verifies_all_four_models_and_rejects_tampered_zero_checkpoint(tmp_path: Path):
    reg = verify_registry()
    for key in ("position_whole", "joint_legacy", "dual_zero_bridge", "dual_zero_large"):
        assert key in reg, f"Missing model {key} in registry"
        assert reg[key]["verified"] is True, f"Model {key} failed registry SHA-256 check"

    models_dir = get_default_models_dir()
    bridge = load_zero_model(models_dir / "bridge.pt", "bridge", reg["dual_zero_bridge"]["expected_sha256"])
    large = load_zero_model(models_dir / "large.pt", "large", reg["dual_zero_large"]["expected_sha256"])
    assert isinstance(bridge, ZeroNet) and not bridge.signed
    assert isinstance(large, SignedZeroNet) and large.signed

    tampered = tmp_path / "bridge.pt"
    raw = bytearray((models_dir / "bridge.pt").read_bytes())
    raw[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_zero_model(tampered, "bridge", reg["dual_zero_bridge"]["expected_sha256"])


def test_dual_zero_bridge_cascade_solves_and_verifies(example_inputs: Path, tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "examples/configs/dual_zero_bridge.json").with_budget(
        max_rounds=1,
        root_visits_per_round=4,
        horizon=2,
        tool_calls_per_round=4,
        round_seconds=25.0,
        total_seconds=60.0,
    )
    src = example_inputs / "tree6_opaque.json"
    out = tmp_path / "zero_bridge_opaque"
    res = Simplifier(cfg).simplify_file(src, output_dir=out, verify=True)
    assert res.attribution["search_attribution"]["real_gnn_forwards"] >= 1
    assert res.attribution["search_attribution"]["series"] == "bridge"
    receipt = audit_sealed_run(out, src)
    assert receipt["accepted"] is True
    assert receipt["exact_common_domain_nonempty"] is True
    assert receipt["full_source_binding_verified"] is True


def test_dual_zero_large_pure_batch_solves_and_verifies(example_inputs: Path, tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "examples/configs/dual_zero_large_pure.json").with_budget(
        max_rounds=2,
        root_visits_per_round=4,
        horizon=2,
        round_seconds=25.0,
        total_seconds=60.0,
    )
    src = example_inputs / "feyncalc5.json"
    out = tmp_path / "zero_large_pure"
    res = Simplifier(cfg).simplify_file(src, output_dir=out, verify=True)
    sa = res.attribution["search_attribution"]
    assert sa["zero_route"] == "pure"
    assert sa["real_gnn_forwards"] >= 1
    assert sa["direct_tool_invocations"] == 0
    assert res.attribution["endpoint"]["T"] < res.attribution["source"]["T"]
    receipt = audit_sealed_run(out, src)
    assert receipt["accepted"] is True
    assert receipt["exact_common_domain_nonempty"] is True
    assert receipt["full_source_binding_verified"] is True


def test_dual_zero_regions_route_solves_and_verifies(example_inputs: Path, tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "examples/configs/dual_zero_regions.json").with_budget(
        max_rounds=4,
        root_visits_per_round=4,
        horizon=2,
        tool_calls_per_round=4,
        round_seconds=20.0,
        total_seconds=60.0,
    )
    src = example_inputs / "loop1_cut_4g.json"
    out = tmp_path / "zero_regions_loop1"
    res = Simplifier(cfg).simplify_file(src, output_dir=out, verify=True)
    sa = res.attribution["search_attribution"]
    assert sa["zero_route"] == "regions"
    receipt = audit_sealed_run(out, src)
    assert receipt["accepted"] is True
    assert receipt["exact_common_domain_nonempty"] is True
    assert receipt["full_source_binding_verified"] is True


def test_dual_zero_synthetic_sources_and_from_scratch_selfplay_smoke(tmp_path: Path):
    for series in ("large", "bridge"):
        pkt = make_source(series, 1, 1001)
        assert pkt.source_dag.nodes
        assert pkt.canonical_packet_sha256

    out = tmp_path / "zero_train_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spinor_simplify.training.zero_train",
            "--out",
            str(out),
            "--episodes",
            "6",
            "--generations",
            "1",
            "--epochs",
            "2",
            "--gate",
            "2",
            "--test",
            "2",
            "--visits",
            "4",
            "--self-visits",
            "6",
            "--workers",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert "sealed" in proc.stdout
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    test_rep = json.loads((out / "test.json").read_text(encoding="utf-8"))
    assert test_rep["cross_split_collisions"] == 0
    for series in ("large", "bridge"):
        pin = manifest["pins"][series]
        loaded = load_zero_model(out / f"{series}.pt", series, pin)
        assert loaded.series == series


def test_sparse_chart_direct_reduction_and_zero_proof(example_inputs: Path):
    pytest.importorskip("sympy")
    from spinor_simplify.direct import sparse_chart

    pkt = load_packet(example_inputs / "tree5_mhv.json")
    reduced, proof = sparse_chart.reduce(pkt.source_dag, seconds=20, attempts=2)
    assert proof is not None
    assert proof["terms"] == 1
    guards = sparse_chart.verify(pkt.source_dag, reduced, proof, seconds=20)
    assert len(guards) >= 1

    zero_pkt = parse_packet("<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>", labels=["1", "2", "3", "4"])
    zproof = sparse_chart.zero(zero_pkt.source_dag, seconds=15, attempts=2)
    assert zproof is not None
    zguards = sparse_chart.verify_zero(zero_pkt.source_dag, zproof, seconds=15)
    assert isinstance(zguards, list)


def test_source_algebra_legacy_portable_helper_fails_cleanly():
    from spinor_simplify.core.kernel import source_algebra

    with pytest.raises((RuntimeError, ValueError)):
        source_algebra._portable()
