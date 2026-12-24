"""Tests for SHA-256 checkpoint enforcement, cross-platform devices, GNN-MCTS bridge, and sandbox."""
from __future__ import annotations

import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from spinor_simplify import Simplifier, audit_sealed_run, load_position_model, load_preset
from spinor_simplify.config import get_default_models_dir
from spinor_simplify.search import (
    device_diagnostics,
    enforce_checkpoint_integrity,
    resolve_device,
    verify_registry,
)
from spinor_simplify.verifier.sandbox import SandboxUnsupportedError, run_in_sandbox


def test_model_registry_sha256_verified_and_tampering_rejected(tmp_path: Path):
    reg = verify_registry()
    assert reg["position_whole"]["verified"] is True
    assert reg["joint_legacy"]["verified"] is True

    # Tampering with checkpoint bytes must fail closed in both direct loader and Simplifier
    tampered_dir = tmp_path / "tampered_models"
    shutil.copytree(get_default_models_dir(), tampered_dir)
    ckpt = tampered_dir / "position_whole.pt"
    data = bytearray(ckpt.read_bytes())
    data[-1] ^= 0xFF
    ckpt.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        enforce_checkpoint_integrity(tampered_dir, "position_whole.pt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_position_model(ckpt)


def test_device_resolution_and_cli_doctor():
    assert str(resolve_device("cpu")) == "cpu"
    auto = resolve_device("auto")
    assert auto.type in ("cpu", "cuda", "mps")
    diag = device_diagnostics()
    assert diag["auto_device"] in ("cpu", "cuda", "mps")

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "spinor_simplify.cli", "doctor"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["models_registry"]["position_whole"]["verified"] is True
    assert "fast_tree_direct" in payload["presets"]


def test_gnn_mcts_bridge_and_uniform_control(example_inputs: Path):
    opaque_path = example_inputs / "tree6_opaque.json"

    cfg_gnn = load_preset("cascade_gnn_default").with_budget(
        total_seconds=60.0,
        max_rounds=1,
        root_visits_per_round=6,
        horizon=1,
        tool_calls_per_round=4,
        round_seconds=30.0,
        device="auto",
    )
    res_gnn = Simplifier(cfg_gnn).simplify_file(opaque_path)
    assert res_gnn.attribution["search_attribution"]["real_gnn_forwards"] >= 1
    assert res_gnn.attribution["endpoint"]["T"] <= 176
    assert res_gnn.audit is not None and res_gnn.audit["exact_common_domain_nonempty"] is True

    cfg_uni = load_preset("cascade_uniform_control").with_budget(
        total_seconds=60.0,
        max_rounds=1,
        root_visits_per_round=6,
        horizon=1,
        tool_calls_per_round=4,
        round_seconds=30.0,
    )
    res_uni = Simplifier(cfg_uni).simplify_file(opaque_path)
    assert res_uni.attribution["search_attribution"]["real_gnn_forwards"] == 0
    assert res_uni.audit is not None and res_uni.audit["exact_common_domain_nonempty"] is True


def test_offline_sandbox_negative_probes_and_sealed_audit(example_inputs: Path, tmp_path: Path):
    inp = example_inputs / "tree5_mhv.json"
    sentinel = tmp_path / "secret_reference_sentinel.json"
    sentinel.write_text('{"secret": "must_be_denied"}\n', encoding="utf-8")
    out_dir = tmp_path / "sandbox_run"

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        with pytest.raises(SandboxUnsupportedError):
            run_in_sandbox([sys.executable, "-c", "pass"], read_paths=[inp], write_dir=out_dir)
        return

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "spinor_simplify.cli",
            "simplify",
            "--input",
            str(inp),
            "--preset",
            "fast_tree_direct",
            "--output",
            str(out_dir),
            "--sandbox",
            "--deny-probe",
            str(sentinel),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode != 0:
        err_low = proc.stderr.lower()
        if "apparmor_restrict_unprivileged_userns" in err_low or (
            "unshare:" in err_low and ("operation not permitted" in err_low or "permission denied" in err_low)
        ):
            pytest.skip(f"Host restricts unprivileged user namespaces: {proc.stderr.strip()}")
        pytest.fail(f"Sandbox CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    assert "compact_monomial" in proc.stdout

    iso = json.loads((out_dir / "ISOLATION.json").read_bytes())
    assert iso["landlock_abi"] >= 3
    assert all(p["denied"] is True for p in iso["negative_probes"])
    assert any(p.get("path") == str(sentinel.resolve()) for p in iso["negative_probes"])

    audit = audit_sealed_run(out_dir, inp)
    assert audit["accepted"] is True
    assert audit["full_source_binding_verified"] is True
    assert audit["exact_common_domain_nonempty"] is True
