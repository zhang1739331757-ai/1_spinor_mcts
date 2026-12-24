"""Tests for integrated algebraic features: guarded packets, caching, ring_factor, pole_groups, mandelstam, and infinity elimination."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from spinor_simplify import Simplifier, list_presets, load_packet, parse_packet
from spinor_simplify.config import get_presets_dir, load_preset
from spinor_simplify.core.cache import cached_metric, clear_metric_cache
from spinor_simplify.core.packet import validate_and_strip_packet
from spinor_simplify.direct.mandelstam import mandelstam_reduce, verify_mandelstam_step
from spinor_simplify.direct.pole_groups import pole_group_simplify
from spinor_simplify.preprocess.ring_factor import pull_factors, ring_factor_loop, verify_ring_factor_step
from spinor_simplify.verifier.domain import audit_sealed_run


def test_new_presets_packaged_and_synced(repo_root: Path):
    presets = list_presets()
    for name in ("cascade_pole_bridge", "cascade_v4_gpu", "loop_infinity_closure"):
        assert name in presets
        packaged = get_presets_dir() / f"{name}.json"
        top = repo_root / "configs" / "presets" / f"{name}.json"
        assert packaged.read_bytes() == top.read_bytes()
        cfg = load_preset(name)
        assert cfg.name == name


def test_guarded_problem_packet_loading_and_leak_rejection():
    pkt = parse_packet("<1 2>*<3 4> / <2 3>", labels=["1", "2", "3", "4"])
    raw_guarded = {
        "schema": "spinor-egraph-guarded-problem-v1",
        "source_dag": pkt.source_dag.record,
        "guard_dags": {f"g{i}": g for i, g in enumerate(pkt.source_nonzero_guards)},
        "context": {"dummy": True},
        "vertices": [],
        "provenance": {"source": "unit-test"},
    }
    loaded = validate_and_strip_packet(raw_guarded)
    assert loaded.source_dag.digest == pkt.source_dag.digest
    assert len(loaded.source_nonzero_guards) == len(pkt.source_nonzero_guards)

    raw_leaked = dict(raw_guarded, target_dag=pkt.source_dag.record)
    with pytest.raises(ValueError, match="Forbidden"):
        validate_and_strip_packet(raw_leaked)


def test_metric_cache_consistency():
    clear_metric_cache()
    pkt = parse_packet("<1 2>*<3 4> + <1 3>*<2 4>", labels=["1", "2", "3", "4"])
    m1 = cached_metric(pkt.source_dag)
    m2 = cached_metric(pkt.source_dag)
    assert m1 == m2
    assert m1["T"] == 2


def test_ring_factor_distributivity_and_replay_verification():
    from spinor_simplify.verifier.replay import replay_edges

    pkt = parse_packet(
        "<1 2>*<3 4>*[1 2]*[3 4] + <1 2>*<3 4>*[1 3]*[2 4] + <1 2>*<3 4>*[1 4]*[2 3]",
        labels=["1", "2", "3", "4"],
    )
    end, edges = ring_factor_loop(pkt.source_dag, max_rounds=4)
    assert len(edges) >= 1
    assert end.digest != pkt.source_dag.digest
    replayed_end, _, _, _ = replay_edges(pkt.source_dag, edges)
    assert replayed_end.digest == end.digest

    # Tampered trace must fail replay
    bad_proof = {"schema": "ring-factor-distributivity-v1", "trace": {"99999": 0}}
    with pytest.raises(ValueError):
        verify_ring_factor_step(pkt.source_dag, end, bad_proof)


def test_mandelstam_channel_reduction_and_replay(tmp_path: Path):
    # (s13 + s14) / s134 = (s134 - s34) / s134 = 1 - s34 / s134
    expr = (
        "((<1 3>*[1 3] + <1 4>*[1 4]) * (<2 5>*[2 5] + <2 6>*[2 6]))"
        " / (<1 3>*[1 3] + <1 4>*[1 4] + <3 4>*[3 4])"
    )
    pkt = parse_packet(expr, labels=["1", "2", "3", "4", "5", "6"])
    end, proof = mandelstam_reduce(pkt.source_dag)
    assert proof["reductions"] == 1
    guards = verify_mandelstam_step(pkt.source_dag, end, proof)
    assert len(guards) == 2

    # End-to-end through Simplifier with sealing + audit_sealed_run
    cfg = load_preset("fast_tree_direct")
    from dataclasses import replace

    cfg = replace(cfg, direct=replace(cfg.direct, allow_exact_chart=False, allow_mandelstam=True))
    out_dir = tmp_path / "mandelstam_out"
    res = Simplifier(cfg).simplify(pkt, output_dir=out_dir, verify=True)
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
    assert res.solve_seconds >= 0.0 and res.verify_seconds >= 0.0
    sealed = json.loads((out_dir / "SEALED.json").read_text(encoding="utf-8"))
    assert "solve_seconds" in sealed and "verify_seconds" in sealed


def test_pole_groups_on_multi_pole_expression_and_sealed_audit(tmp_path: Path):
    # Two distinct composite denominator groups, each reducible by Schouten inside its group
    expr = (
        "(<1 2>*<3 4> - <1 3>*<2 4> + <1 4>*<2 3> + <1 2>^2) / (<1 2>*[1 2] + <2 3>*[2 3])"
        " + (<2 3>*<4 5> - <2 4>*<3 5> + <2 5>*<3 4> + <3 4>^2) / (<3 4>*[3 4] + <4 5>*[4 5])"
    )
    pkt = parse_packet(expr, labels=["1", "2", "3", "4", "5"])
    src_file = tmp_path / "multi_pole.json"
    src_file.write_text(json.dumps(pkt.to_record()), encoding="utf-8")

    cfg = load_preset("cascade_pole_bridge").with_budget(
        total_seconds=60.0,
        search_enabled=False,
    )
    out_dir = tmp_path / "pole_out"
    res = Simplifier(cfg).simplify_file(src_file, output_dir=out_dir, verify=True)
    assert res.attribution["endpoint"]["T"] < res.attribution["source"]["T"]
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
    verified = audit_sealed_run(out_dir, src_file, seconds=60.0)
    assert verified["exact_common_domain_nonempty"] is True


def test_rounds_jsonl_and_separate_structural_cleanup(example_inputs: Path, tmp_path: Path):
    cfg = load_preset("cascade_pole_bridge").with_budget(
        total_seconds=45.0,
        max_rounds=1,
        root_visits_per_round=8,
        tool_calls_per_round=2,
        search_mode="uniform",
    )
    from dataclasses import replace

    cfg = replace(cfg, direct=replace(cfg.direct, allow_exact_chart=False, allow_pole_groups=False, allow_generic_closure=False, allow_mandelstam=False))
    out_dir = tmp_path / "rounds_out"
    res = Simplifier(cfg).simplify_file(example_inputs / "tree5_mhv.json", output_dir=out_dir, verify=True)
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True
    assert (out_dir / "SEALED.json").is_file()
    if res.rounds:
        assert (out_dir / "ROUNDS.jsonl").is_file()
        lines = (out_dir / "ROUNDS.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == len(res.rounds)


def test_v4_champion_checkpoint_loaded_and_cli_inspect(example_inputs: Path, tmp_path: Path):
    import subprocess
    import sys
    from spinor_simplify import PositionModelV4, load_position_model
    from spinor_simplify.config import get_default_models_dir

    model = load_position_model(get_default_models_dir() / "position_whole.pt", device="auto")
    assert isinstance(model, PositionModelV4)
    assert model.schema == "forward-position-graph-transformer-v4"

    # CLI inspect on input amplitude packet (human-readable & JSON)
    for name in ("tree4_mhv.json", "loop3_5pt_list12.json.gz", "tree6_nmhv_split.json.gz"):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "spinor_simplify.cli", "inspect", str(example_inputs / name), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["kind"] == "source_packet"
        assert payload["target_blind_sanitized"] is True
        assert payload["dag_nodes"] > 0

    # CLI simplify + inspect on sealed output directory
    out_dir = tmp_path / "inspect_out"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "spinor_simplify.cli",
            "simplify",
            "--input",
            str(example_inputs / "tree4_mhv.json"),
            "--preset",
            "fast_tree_direct",
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    proc_res = subprocess.run(
        [sys.executable, "-B", "-m", "spinor_simplify.cli", "inspect", str(out_dir), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    res_payload = json.loads(proc_res.stdout)
    assert res_payload["kind"] == "sealed_result"
    assert res_payload["termination"] == "compact_monomial"
    assert res_payload["verified_common_domain"] is True
