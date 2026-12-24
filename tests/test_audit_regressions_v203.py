"""Regression tests covering all Linux and macOS v2.0.2 -> v2.0.3 audit findings."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from spinor_simplify import (
    CutDAG,
    Simplifier,
    audit_sealed_run,
    load_config,
    load_packet,
    load_preset,
    parse_packet,
)
from spinor_simplify.cli import main as cli_main
from spinor_simplify.core.io import save_packet
from spinor_simplify.training.zero_train import hash_sources


def test_p0_01_cli_rejects_conflicting_inputs_and_labels(example_inputs: Path, tmp_path: Path):
    t4 = str(example_inputs / "tree4_mhv.json")
    # --input + --expr rejected (both normal and --sandbox)
    with pytest.raises(SystemExit):
        cli_main(["simplify", "--input", t4, "--expr", "<1 2>", "--output", str(tmp_path / "m1")])
    with pytest.raises(SystemExit):
        cli_main(["simplify", "--input", t4, "--expr", "<1 2>", "--output", str(tmp_path / "m2"), "--sandbox"])
    # --input + --labels rejected
    with pytest.raises(SystemExit):
        cli_main(["simplify", "--input", t4, "--labels", "1,2,3,4", "--output", str(tmp_path / "m3")])
    # inspect multi-source conflict and --labels without --expr rejected
    with pytest.raises(SystemExit):
        cli_main(["inspect", t4, "--expr", "<1 2>"])
    with pytest.raises(SystemExit):
        cli_main(["inspect", "--input", t4, "--labels", "1,2,3,4"])
    assert not (tmp_path / "m1").exists() and not (tmp_path / "m2").exists()


def test_p0_02_momentum_label_assumption_and_omitted_labels_equivalence():
    p_omit = parse_packet("<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>")
    p_four = parse_packet("<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>", labels=["1", "2", "3", "4"])
    assert p_omit.canonical_packet_sha256 == p_four.canonical_packet_sha256

    r4 = Simplifier("fast_tree_direct").simplify_expression("<1 2>*[2 4] + <1 3>*[3 4]", labels=["1", "2", "3", "4"])
    r5 = Simplifier("fast_tree_direct").simplify_expression("<1 2>*[2 4] + <1 3>*[3 4]", labels=["1", "2", "3", "4", "5"])
    assert r4.endpoint_text == "0"
    assert r5.endpoint_text != "0"


def test_p0_05_verify_rejects_tampered_metrics_and_inspect_checks_path_sha(
    example_inputs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    src = example_inputs / "tree4_mhv.json"
    out = tmp_path / "tree4"
    Simplifier("fast_tree_direct").simplify_file(src, output_dir=out, verify=True)

    # Tamper SEALED.json attribution.endpoint.T -> 999
    bad_metric = tmp_path / "bad_metric"
    shutil.copytree(out, bad_metric)
    sf = bad_metric / "SEALED.json"
    sealed = json.loads(sf.read_text(encoding="utf-8"))
    sealed["attribution"]["endpoint"]["T"] = 999
    sf.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="term count T differs"):
        audit_sealed_run(bad_metric, src)

    # Tamper SELECTED_PATH.json.gz on disk -> inspect must NOT report verified
    bad_path = tmp_path / "bad_path"
    shutil.copytree(out, bad_path)
    pf = bad_path / "SELECTED_PATH.json.gz"
    raw = bytearray(pf.read_bytes())
    raw[-1] ^= 0xFF
    pf.write_bytes(bytes(raw))
    cli_main(["inspect", str(bad_path), "--json"])
    info = json.loads(capsys.readouterr().out)
    assert info["audit_status"] == "path_file_mismatch"
    assert info["audit_accepted"] is None
    assert info["verified_common_domain"] is None


def test_p0_06_uniform_control_completes_both_6_and_8_visits_on_opaque(example_inputs: Path, tmp_path: Path):
    src = example_inputs / "tree6_opaque.json"
    for visits in (6, 8):
        cfg = load_preset("cascade_uniform_control").with_budget(
            max_rounds=1,
            root_visits_per_round=visits,
            horizon=2,
            round_seconds=20.0,
        )
        out = tmp_path / f"uni_{visits}"
        res = Simplifier(cfg).simplify_file(src, output_dir=out, verify=True)
        sa = res.attribution["search_attribution"]
        assert sa["search_status"] == "completed", sa
        assert sa["search_visits"] == visits
        assert sa["real_gnn_forwards"] == 0
        rec = audit_sealed_run(out, src)
        assert rec["accepted"] is True and rec["exact_common_domain_nonempty"] is True


def test_p0_07_custom_scalar_parameter_roundtrip_and_invalid_rejected(tmp_path: Path):
    pkt = parse_packet("c1*<1 2>", labels=["1", "2", "3", "4"])
    pkt_path = tmp_path / "c1.json"
    save_packet(pkt, pkt_path)
    reloaded = load_packet(pkt_path)
    assert reloaded.canonical_packet_sha256 == pkt.canonical_packet_sha256
    out = tmp_path / "c1_out"
    Simplifier("fast_tree_direct").simplify_file(pkt_path, output_dir=out, verify=True)
    rec = audit_sealed_run(out, pkt_path)
    assert rec["accepted"] is True
    assert rec["exact_common_domain_nonempty"] is True
    assert rec["full_source_binding_verified"] is True

    # Invalid parameter name rejected by CutDAG
    bad_dag = dict(pkt.source_dag.record)
    bad_nodes = [dict(n) for n in bad_dag["nodes"]]
    for n in bad_nodes:
        if n["type"] == "parameter":
            n["name"] = "invalid param!"
    bad_dag["nodes"] = bad_nodes
    with pytest.raises(ValueError, match="unsupported symbolic parameter"):
        CutDAG(bad_dag)


def test_p1_13_cross_mode_directory_reuse_cleans_stale_rounds_and_zero_writes_rounds(
    example_inputs: Path, tmp_path: Path
):
    repo_root = Path(__file__).resolve().parents[1]
    shared = tmp_path / "shared"
    cfg_zero = load_config(repo_root / "examples/configs/dual_zero_bridge.json").with_budget(
        max_rounds=1, root_visits_per_round=4, horizon=2, tool_calls_per_round=4, round_seconds=20.0
    )
    Simplifier(cfg_zero).simplify_file(example_inputs / "tree6_opaque.json", output_dir=shared, verify=True)
    assert (shared / "ROUNDS.jsonl").is_file()

    # Reuse same dir for direct-only solve -> stale ROUNDS.jsonl must be removed
    Simplifier("fast_tree_direct").simplify_file(example_inputs / "tree4_mhv.json", output_dir=shared, verify=True)
    assert not (shared / "ROUNDS.jsonl").exists()


def test_p1_11_and_p1_15_clean_cli_errors_help_defaults_and_doctor_strict(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    rc = cli_main(["simplify", "--expr", "<1 2>", "--labels", "1,2,3,4", "--preset", "curriculum_training"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Error:" in err and "Valid simplifier presets" in err

    # Doctor returns non-zero when any registered model fails verification
    monkeypatch.setattr(
        "spinor_simplify.cli.verify_registry",
        lambda: {"position_whole": {"verified": False, "exists": False}},
    )
    rc_doc = cli_main(["doctor"])
    assert rc_doc == 1
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["all_models_verified"] is False


def test_p2_18_and_p2_19_no_core_collision_and_scoped_hash_sources():
    h1 = hash_sources()
    assert isinstance(h1, str) and len(h1) == 64

    code = (
        "import sys, types; "
        "before = list(sys.path); "
        "dummy = types.ModuleType('core'); "
        "sys.modules['core'] = dummy; "
        "import spinor_simplify; "
        "assert sys.modules['core'] is dummy; "
        "assert sys.path == before; "
        "r = spinor_simplify.simplify_expression('<1 2>*<3 4> + <2 3>*<1 4> - <1 3>*<2 4>', labels=['1','2','3','4']); "
        "assert r.endpoint_text == '0' and r.audit['accepted'] is True"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_p2_17_zero_train_single_worker_inprocess_path(tmp_path: Path):
    out = tmp_path / "zero_inproc"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "spinor_simplify.training.zero_train",
            "--out",
            str(out),
            "--episodes",
            "4",
            "--generations",
            "1",
            "--epochs",
            "1",
            "--gate",
            "2",
            "--test",
            "2",
            "--visits",
            "3",
            "--self-visits",
            "4",
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert "sealed" in proc.stdout
    assert json.loads((out / "test.json").read_text(encoding="utf-8"))["cross_split_collisions"] == 0
