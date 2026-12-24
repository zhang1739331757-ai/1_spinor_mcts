"""Tests for the three-network hierarchical dynamic routing architecture (v2.0.5)."""
from __future__ import annotations

import json
from pathlib import Path

from spinor_simplify import Simplifier, audit_sealed_run, list_presets, load_preset
from spinor_simplify.core.packet import SourcePacket
from spinor_simplify.search.macro_pole import (
    MacroPolePolicyValueNet,
    resolve_macro_pole_model,
    run_macro_pole_mcts,
)


def test_macro_pole_checkpoint_registry_and_presets():
    presets = list_presets()
    for name in ("dynamic_dual_gnn", "dynamic_dual_gnn_practical", "dynamic_triple_gnn", "dynamic_triple_uniform_control"):
        assert name in presets and presets[name]["usable_with_simplify"]
        cfg = load_preset(name)
        assert cfg.name == name

    model = resolve_macro_pole_model()
    assert isinstance(model, MacroPolePolicyValueNet)
    assert sum(p.numel() for p in model.parameters()) == 82191


def test_macro_pole_step_replay_and_three_net_dynamic_audit(tmp_path: Path):
    """Verify Macro Pole-Group MCTS emits replayable macro_pole stages certified by audit_sealed_run."""
    pkt_path = Path(__file__).resolve().parent / "fixtures" / "macro_pole_l2_fixture.json"
    assert pkt_path.is_file()

    # Learned 3-network dynamic routing with direct pole_groups disabled so Regime 1 Macro Pole Net acts directly
    cfg = load_preset("dynamic_triple_gnn").with_budget(
        total_seconds=60.0,
        max_rounds=1,
        root_visits_per_round=4,
        allow_exact_chart=False,
        device="cpu",
    )
    from dataclasses import replace
    cfg = replace(
        cfg,
        preprocess=replace(cfg.preprocess, enable_grouped_contraction=False, enable_local_exact_chart=False),
        direct=replace(cfg.direct, allow_exact_chart=False, allow_pole_groups=False, allow_mandelstam=False, allow_generic_closure=False),
        search=replace(
            cfg.search,
            dynamic_macro_pole_simulations=12,
            dynamic_macro_pole_seconds=25.0,
            dynamic_short_max_rounds=1,
            dynamic_short_root_visits=8,
        ),
    )
    out_learned = tmp_path / "sealed_learned"
    res = Simplifier(cfg).simplify_file(pkt_path, output_dir=out_learned)
    assert res.audit is not None and res.audit["accepted"] and res.audit["exact_common_domain_nonempty"]
    sa = res.attribution["search_attribution"]
    assert sa["dynamic_macro_pole_enabled"] is True
    assert sa["macro_pole_forwards"] >= 1
    assert sa["macro_pole_steps"] >= 1
    assert res.attribution["endpoint"]["T"] < res.attribution["source"]["T"]

    # Independent sealed-run audit from disk (zero neural networks loaded)
    audited = audit_sealed_run(out_learned, pkt_path)
    assert audited["accepted"] and audited["exact_common_domain_nonempty"]
    assert audited["endpoint_metrics_verified"] and audited["source_metrics_verified"]

    # Equal-budget uniform control must execute zero neural forwards across all three regimes
    cfg_u = load_preset("dynamic_triple_uniform_control").with_budget(
        total_seconds=60.0,
        max_rounds=1,
        root_visits_per_round=4,
        allow_exact_chart=False,
        device="cpu",
    )
    cfg_u = replace(
        cfg_u,
        preprocess=cfg.preprocess,
        direct=cfg.direct,
        search=replace(
            cfg_u.search,
            dynamic_macro_pole_simulations=12,
            dynamic_macro_pole_seconds=25.0,
            dynamic_short_max_rounds=1,
            dynamic_short_root_visits=8,
        ),
    )
    out_uni = tmp_path / "sealed_uniform"
    res_u = Simplifier(cfg_u).simplify_file(pkt_path, output_dir=out_uni)
    assert res_u.audit is not None and res_u.audit["accepted"]
    sa_u = res_u.attribution["search_attribution"]
    assert sa_u["macro_pole_forwards"] == 0
    assert sa_u["v4_gnn_forwards"] == 0
    assert sa_u["dual_zero_forwards"] == 0
