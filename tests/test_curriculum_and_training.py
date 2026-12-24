"""End-to-end smoke test for synthetic curriculum, bridge curriculum, GNN training, and CLI."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from spinor_simplify import Simplifier, list_presets, load_position_model, load_preset
from spinor_simplify.training import (
    BridgeCurriculumConfig,
    SyntheticCurriculumConfig,
    TrainingConfig,
    build_bridge_curriculum,
    build_synthetic_curriculum,
    train_position_model,
)


def test_curriculum_generators_training_and_reload_inference(tmp_path: Path, example_inputs: Path):
    syn_dir = tmp_path / "synthetic"
    syn_manifest = build_synthetic_curriculum(
        syn_dir,
        SyntheticCurriculumConfig(seed=101, levels=(1, 2), train_per_level=3, calibration_per_level=2),
    )
    assert syn_manifest["dataset_kind"] == "synthetic_curriculum"
    assert syn_manifest["heldout_physical_generalization"] is False
    assert syn_manifest["counts"]["train"] == 6
    assert syn_manifest["counts"]["calibration"] == 4

    bridge_dir = tmp_path / "bridge"
    bridge_manifest = build_bridge_curriculum(
        syn_dir / "synthetic_curriculum.jsonl",
        bridge_dir,
        config=BridgeCurriculumConfig(seed=101, candidates_per_state=4, per_kind_quota=1, tool_seconds=0.4),
    )
    assert bridge_manifest["dataset_kind"] == "bridge_curriculum"
    assert bridge_manifest["counts"]["certified_action_rows"] > 0

    model_dir = tmp_path / "trained_model"
    report = train_position_model(
        bridge_dir / "bridge_curriculum.jsonl",
        model_dir,
        config=TrainingConfig(model_seed=101, width=32, policy_epochs=3, value_epochs=3, device="auto"),
    )
    ckpt = model_dir / "position_whole.pt"
    assert ckpt.is_file()
    assert report["pretrained_weights_used"] is False
    assert report["reference_files_read"] is False

    loaded = load_position_model(ckpt, expected_sha256=report["weights_sha256"], device="auto")
    assert loaded.width == 32

    cfg = load_preset("cascade_gnn_default").with_budget(
        total_seconds=45.0,
        max_rounds=1,
        root_visits_per_round=4,
        horizon=1,
        tool_calls_per_round=2,
        round_seconds=20.0,
        model_dir=str(model_dir),
        device="auto",
    )
    res = Simplifier(cfg).simplify_file(example_inputs / "tree6_opaque.json")
    assert res.attribution["search_attribution"]["real_gnn_forwards"] >= 1
    assert res.audit is not None and res.audit["exact_common_domain_nonempty"] is True


def test_cli_list_presets_and_expr_simplify():
    presets = list_presets()
    assert {
        "fast_tree_direct",
        "cascade_gnn_default",
        "cascade_uniform_control",
        "loop_cut_preprocess",
        "sixpoint_large_budget",
        "curriculum_training",
    } <= set(presets.keys())

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "spinor_simplify.cli",
            "simplify",
            "--expr",
            "<1 2>*<3 4> - <1 3>*<2 4> + <1 4>*<2 3> + <1 2>^3/(<1 4>*<2 3>)",
            "--labels",
            "1,2,3,4",
            "--preset",
            "fast_tree_direct",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["termination"] == "compact_monomial"
    assert payload["endpoint"]["T"] == 1
    assert payload["verified_common_domain"] is True
