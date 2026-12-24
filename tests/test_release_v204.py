"""Release v2.0.4 consistency and new bundled-asset regression tests."""
from __future__ import annotations

from pathlib import Path

import spinor_simplify
from spinor_simplify import list_presets, simplify_file
from spinor_simplify.verifier import audit_sealed_run

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v204_version_and_preset_catalog():
    assert spinor_simplify.__version__ == "2.0.6"
    presets = list_presets()
    assert len(presets) == 14
    simplifiers = {k for k, v in presets.items() if v["usable_with_simplify"]}
    assert len(simplifiers) == 13
    assert "three_loop_plateau_escape" in simplifiers
    assert "dynamic_dual_gnn" in simplifiers
    assert "dynamic_triple_gnn" in simplifiers
    assert "dynamic_triple_uniform_control" in simplifiers
    assert presets["curriculum_training"]["usable_with_simplify"] is False

    cfg_presets = REPO_ROOT / "configs" / "presets"
    if cfg_presets.is_dir():
        assert {p.stem for p in cfg_presets.glob("*.json")} == set(presets.keys())


def test_v204_e579_direct_simplify_and_verify(example_inputs, tmp_path):
    src = example_inputs / "tree5_mhv_579.json.gz"
    out = tmp_path / "e579"
    res = simplify_file(src, preset="fast_tree_direct", output_dir=out)
    assert res.attribution["source"]["T"] == 579
    assert res.attribution["endpoint"]["T"] == 1
    assert res.attribution["endpoint"]["C"] == 17
    audit = audit_sealed_run(out, src)
    assert audit["accepted"] is True
    assert audit["full_source_binding_verified"] is True
    assert audit["exact_common_domain_nonempty"] is True


def test_v204_legacy_demos_and_specialized_preprocess_assets_present(tmp_path):
    legacy_root = REPO_ROOT / "legacy_demos"
    spec_root = REPO_ROOT / "specialized_preprocess"
    assert (legacy_root / "README.md").is_file()
    assert (legacy_root / "case_sec42_e100_nonmonotonic" / "run_e100_demo.py").is_file()
    assert (legacy_root / "case_sec45_loop_cut_plateaus" / "README.md").is_file()
    assert (legacy_root / "case_sec61_fivepoint_2000" / "run_ablation_benchmark.py").is_file()
    assert (legacy_root / "case_sec61_fivepoint_2000" / "inputs" / "constructed_2000_sources.jsonl.gz").is_file()
    assert (legacy_root / "case_sec61_fivepoint_2000" / "results" / "case_classes_eval_only.csv").is_file()
    assert (spec_root / "README.md").is_file()
    assert (spec_root / "list_cut" / "run_list_cut_preprocess.py").is_file()
    assert (spec_root / "list_cut" / "inputs" / "loop3_5pt_list2_134577.json.gz").is_file()
    assert (spec_root / "list_cut" / "known_cut_addon" / "spinor_known_cut" / "__init__.py").is_file()

    e100 = legacy_root / "case_sec42_e100_nonmonotonic" / "inputs" / "e100_five_gluon_mhv.json"
    out = tmp_path / "e100"
    res = simplify_file(e100, preset="fast_tree_direct", output_dir=out)
    assert res.attribution["source"]["T"] == 100
    assert res.attribution["endpoint"]["T"] == 1
    assert res.attribution["endpoint"]["C"] == 17
    audit = audit_sealed_run(out, e100)
    assert audit["accepted"] is True
    assert audit["full_source_binding_verified"] is True
