"""Top-level unknown-expression Simplifier orchestrator with full cryptographic input/path sealing."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from spinor_simplify.config import SimplifierConfig, get_default_models_dir, load_preset
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, compact_text, profile_dag
from spinor_simplify.core.io import parse_packet
from spinor_simplify.core.packet import SourcePacket, load_packet
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.preprocess.pipeline import run_preprocessing
from spinor_simplify.search.gnn_models import resolve_model_dir
from spinor_simplify.search.mcts_bridge import run_mcts_bridge
from spinor_simplify.verifier.attribution import build_attribution_report
from spinor_simplify.verifier.domain import verify_path_and_domain


@dataclass
class SimplificationResult:
    """Complete result bundle returned by ``Simplifier.simplify(...)``."""

    packet: SourcePacket
    source: CutDAG
    endpoint: CutDAG
    endpoint_text: str
    stages: list[dict[str, Any]]
    rounds: list[dict[str, Any]]
    inference: list[dict[str, Any]]
    tools_log: list[dict[str, Any]]
    attribution: dict[str, Any]
    audit: dict[str, Any] | None
    elapsed_seconds: float
    config: dict[str, Any]
    solve_seconds: float = 0.0
    verify_seconds: float = 0.0

    def to_sealed_dict(self, *, selected_path_sha256: str | None = None) -> dict[str, Any]:
        return {
            "schema": "spinor-simplify-sealed-v2",
            "config": self.config,
            "source_binding": {
                "source_file_sha256": self.packet.source_sha256,
                "source_canonical_packet_sha256": self.packet.canonical_packet_sha256,
                "source_dag_digest": self.source.digest,
                "source_guards_sha256": self.packet.guards_sha256,
                "source_guard_count": len(self.packet.source_nonzero_guards),
            },
            "selected_path_sha256": selected_path_sha256,
            "source_metric": self.attribution["source"],
            "endpoint": self.attribution["endpoint"],
            "endpoint_text": self.endpoint_text,
            "attribution": self.attribution,
            "rounds": self.rounds,
            "inference": self.inference,
            "tools": self.tools_log,
            "search_elapsed": self.elapsed_seconds,
            "solve_seconds": self.solve_seconds,
            "verify_seconds": self.verify_seconds,
            "termination": self.attribution["termination_status"],
        }

    def save(self, output_dir: str | Path) -> Path:
        """Seal ``SELECTED_PATH.json.gz``, ``SEALED.json`` (with full input/guard/path hashes), and receipts."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path_file = out / "SELECTED_PATH.json.gz"
        with gzip.open(path_file, "wt", encoding="utf-8", compresslevel=3) as f:
            json.dump(self.stages, f, separators=(",", ":"))
        path_sha = hashlib.sha256(path_file.read_bytes()).hexdigest()

        seal_file = out / "SEALED.json"
        seal_file.write_text(
            json.dumps(self.to_sealed_dict(selected_path_sha256=path_sha), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out / "ATTRIBUTION.json").write_text(
            json.dumps(self.attribution, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        audit_file = out / "PATH_AUDIT.json"
        if self.audit is not None:
            audit_payload = dict(
                self.audit,
                seal_sha256=hashlib.sha256(seal_file.read_bytes()).hexdigest(),
                path_sha256=path_sha,
                source_file_sha256=self.packet.source_sha256,
                source_canonical_packet_sha256=self.packet.canonical_packet_sha256,
                source_guards_sha256=self.packet.guards_sha256,
            )
            audit_file.write_text(
                json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        elif audit_file.exists():
            audit_file.unlink()

        rounds_file = out / "ROUNDS.jsonl"
        if self.rounds:
            with rounds_file.open("w", encoding="utf-8") as rf:
                for row in self.rounds:
                    rf.write(json.dumps(row, sort_keys=True) + "\n")
        elif rounds_file.exists():
            rounds_file.unlink()
        return out


class Simplifier:
    """Target-blind spinor-helicity simplifier uniting preprocessing, direct algebra, and GNN-MCTS."""

    def __init__(self, config: SimplifierConfig | str = "cascade_gnn_default") -> None:
        if isinstance(config, str):
            self.config = load_preset(config)
        else:
            self.config = config

    def simplify(
        self,
        packet: SourcePacket,
        *,
        output_dir: str | Path | None = None,
        verify: bool | None = None,
    ) -> SimplificationResult:
        """Simplify an unknown ``SourcePacket`` without ever consulting any target/reference answer."""
        cfg = self.config
        sparse = cfg.direct.allow_sparse_chart or getattr(cfg.preprocess, "enable_sparse_zero", False)
        if sparse:
            from spinor_simplify.direct.sparse_bridge import validate_input
            packet = validate_input(packet, cfg, verify)
        zero = cfg.search.zero_series is not None
        if cfg.search.zero_route != "cascade" and not zero:
            raise ValueError("experimental route requires a Zero series")
        if zero:
            from spinor_simplify.search.zero import run_zero, validate_source
            if cfg.search.zero_route in ("pure", "regions") and (
                any(v for k, v in vars(cfg.preprocess).items() if k.startswith("enable_")
                    and not (k == "enable_ring_factor" and cfg.search.zero_route == "regions"))
                or any(v for k, v in vars(cfg.direct).items() if k.startswith("allow_"))
            ):
                raise ValueError("standalone Zero routes require disabling all opening tools except regional ring factoring")
            if verify is False or (verify is None and not cfg.verify_after_solve):
                raise ValueError("Zero requires independent verification")
            packet = validate_source(packet, cfg.search)
        began = time.monotonic()
        deadline = began + cfg.total_seconds
        source = packet.source_dag
        guards = packet.source_nonzero_guards

        source_profile = profile_dag(source, deadline=min(deadline, time.monotonic() + 15.0))
        source_m = cached_metric(source, deadline=min(deadline, time.monotonic() + 15.0))

        tools = DirectDispatcher(
            deadline,
            allow_exact_chart=cfg.direct.allow_exact_chart,
            allow_legacy_chart=cfg.direct.allow_legacy_chart,
            leaf_schouten_seconds=cfg.direct.leaf_schouten_seconds,
            leaf_momentum_seconds=cfg.direct.leaf_momentum_seconds,
            leaf_chart_seconds=cfg.direct.leaf_chart_seconds,
        )

        # Stage 1: Unified source-derived preprocessing
        dag, stages, _pre_summary = run_preprocessing(
            source,
            tools,
            guards=guards,
            topology=packet.topology,
            config=cfg.preprocess,
            deadline=deadline,
        )
        after_pre_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

        # Stage 2a: Direct whole-expression exact_chart pass (strictly gated on (T, C))
        pure_single_rel = not any(n["type"] == "parameter" for n in dag.nodes) and len(dag.record["relations"]) == 1
        if (
            cfg.direct.allow_exact_chart
            and pure_single_rel
            and (after_pre_m["T"] is None or after_pre_m["T"] > 1)
        ):
            dag = tools.chart_step(dag, stages, guards=guards, seconds=cfg.direct.chart_seconds)

        # Stage 2b: Process-blind Mandelstam channel reduction (strictly gated on (T, C))
        mid_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))
        if cfg.direct.allow_mandelstam and pure_single_rel and (mid_m["T"] is None or mid_m["T"] > 1):
            dag = tools.mandelstam_step(dag, stages, seconds=cfg.direct.mandelstam_seconds)
            mid_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

        # Stage 2c: Existing-pole-group exact_chart + optional generic determinant closure
        if cfg.direct.allow_pole_groups and pure_single_rel and (mid_m["T"] is None or mid_m["T"] > 1):
            dag = tools.pole_group_step(
                dag,
                stages,
                seconds=cfg.direct.pole_group_seconds,
                allow_generic_closure=cfg.direct.allow_generic_closure,
                closure_seconds=cfg.direct.closure_seconds,
                pairwise_merge=cfg.direct.pole_group_pairwise_merge,
            )
            mid_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

        # Stage 2d: Standalone generic determinant closure on whole DAG if enabled
        if cfg.direct.allow_generic_closure and pure_single_rel and (mid_m["T"] is None or mid_m["T"] > 1):
            dag = tools.closure_step(dag, stages, seconds=cfg.direct.closure_seconds)

        # Stage 2e: opt-in, multi-row, parameter-free sparse reconstruction.
        if cfg.direct.allow_sparse_chart:
            from spinor_simplify.direct.sparse_bridge import run_sparse
            dag = run_sparse(dag, stages, tools.log, deadline=deadline, seconds=cfg.direct.sparse_step_seconds)

        after_direct_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

        # Stage 3: GNN-MCTS search with optional 3-network dynamic routing
        # (Regime 1: Macro Pole-Group Net -> Regime 2: V4 Bridge -> Regime 3: Dual Zero short-reward)
        rounds: list[dict[str, Any]] = []
        inference: list[dict[str, Any]] = []
        dynamic_info: dict[str, Any] | None = None
        should_search = (
            cfg.search.enabled
            and not any(n["type"] == "parameter" for n in dag.nodes)
            and (after_direct_m["T"] is None or after_direct_m["T"] > 1)
        )
        if zero and cfg.search.zero_route == "regions":
            from spinor_simplify.search.zero_region import run_regions
            dag, rounds, inference = run_regions(packet, dag, tools, stages, cfg.search,
                                                 cfg.model_dir, cfg.verify_seconds)
        elif should_search and zero:
            dag, rounds, inference = run_zero(packet, dag, tools, stages, cfg.search,
                                              cfg.model_dir, cfg.verify_seconds)
        elif should_search:
            from dataclasses import replace as _dc_replace

            def _met_dynamic_stop(m: dict[str, Any]) -> bool:
                t_val = m.get("T")
                c_val = m.get("C")
                if t_val is None:
                    return False
                if t_val <= cfg.search.dynamic_short_skip_if_compact_le:
                    return True
                pct_cut = float(cfg.search.dynamic_short_skip_if_reduction_pct)
                if pct_cut > 0.0:
                    st_val = source_m.get("T")
                    sc_val = source_m.get("C")
                    if st_val and st_val > 0 and 100.0 * (st_val - t_val) / st_val >= pct_cut:
                        return True
                    if sc_val and sc_val > 0 and c_val is not None and 100.0 * (sc_val - c_val) / sc_val >= pct_cut:
                        return True
                return False

            active_networks: list[str] = []
            macro_fwds = 0
            macro_steps = 0
            v4_fwds = 0
            zero_fwds = 0
            after_macro_m = after_direct_m

            # Regime 1: Macro Pole-Group Policy-Value Network when G >= 2 composite pole groups exist
            if (
                cfg.search.dynamic_macro_pole_switch
                and pure_single_rel
                and 4 <= len(dag.record["labels"]) <= 8
                and (after_direct_m["T"] is None or after_direct_m["T"] > 1)
                and not (cfg.search.dynamic_short_switch and _met_dynamic_stop(after_direct_m))
                and time.monotonic() < deadline - 2.0
            ):
                from spinor_simplify.search.macro_pole import run_macro_pole_mcts

                macro_mode = "learned" if cfg.search.mode == "learned" else "uniform"
                macro_model_dir = cfg.model_dir
                if macro_model_dir is not None and not (Path(macro_model_dir) / "macro_pole.pt").is_file():
                    macro_model_dir = None
                dag, m_stages, m_rounds, m_inf, m_stats = run_macro_pole_mcts(
                    dag,
                    mode=macro_mode,
                    model_dir=macro_model_dir,
                    expected_sha256=cfg.search.dynamic_macro_pole_sha256,
                    simulations=cfg.search.dynamic_macro_pole_simulations,
                    max_depth=cfg.search.dynamic_macro_pole_max_depth,
                    action_seconds=cfg.search.dynamic_macro_pole_action_seconds,
                    total_seconds=cfg.search.dynamic_macro_pole_seconds,
                    deadline=deadline,
                    seed=cfg.search.seed,
                    device="cpu",
                )
                if m_stages:
                    stages.extend(m_stages)
                    macro_steps = len(m_stages)
                if m_rounds:
                    rounds.extend(m_rounds)
                if m_inf:
                    inference.extend(m_inf)
                    macro_fwds = len(m_inf)
                if m_stages or m_inf or m_stats.get("simulations", 0) > 0:
                    active_networks.append(f"macro_pole_{macro_mode}")
                after_macro_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

            after_v4_m = after_macro_m
            run_v4 = (after_macro_m["T"] is None or after_macro_m["T"] > 1) and time.monotonic() < deadline - 1.0
            if run_v4 and cfg.search.dynamic_short_switch:
                if _met_dynamic_stop(after_macro_m):
                    run_v4 = False
                elif (
                    not cfg.search.dynamic_run_v4_before_short
                    and after_macro_m["T"] is not None
                    and after_macro_m["T"] <= cfg.search.dynamic_short_term_threshold
                    and pure_single_rel
                ):
                    run_v4 = False

            # Regime 2: V4 Graph-Transformer Bridge GNN-MCTS (or uniform bridge control)
            if run_v4:
                model_dir: Path | None = None
                opts = cfg.search.to_inference_options()
                if opts["policy"] in ("position", "old") or opts["value"] == "whole_gain" or opts["window"] != "hash":
                    model_dir = resolve_model_dir(cfg.model_dir or get_default_models_dir())
                rounds_log = (Path(output_dir) / "ROUNDS.jsonl") if output_dir is not None else None
                dag, v4_rounds, v4_inf = run_mcts_bridge(
                    dag,
                    tools,
                    stages,
                    guards=guards,
                    budget=cfg.search,
                    model_dir=model_dir,
                    rounds_log_path=rounds_log,
                )
                v4_tag = "v4_bridge" if cfg.search.mode == "learned" else f"{cfg.search.mode}_bridge"
                for r in v4_rounds:
                    r.setdefault("network", v4_tag)
                rounds.extend(v4_rounds)
                inference.extend(v4_inf)
                v4_fwds = len(v4_inf)
                if v4_rounds or v4_inf:
                    active_networks.append(v4_tag)
                after_v4_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

            # Regime 3: Dynamic handoff to Dual Zero short-reward networks on residual plateaus
            if (
                cfg.search.dynamic_short_switch
                and not any(n["type"] == "parameter" for n in dag.nodes)
                and after_v4_m["T"] is not None
                and 1 < after_v4_m["T"] <= cfg.search.dynamic_short_term_threshold
                and not _met_dynamic_stop(after_v4_m)
                and time.monotonic() < deadline - 1.5
            ):
                from spinor_simplify.search.zero import run_zero, validate_source

                cur_m = after_v4_m
                zero_mode = cfg.search.mode if cfg.search.mode in ("learned", "uniform", "heuristic") else "learned"
                for idx_r, spec in enumerate(cfg.search.dynamic_short_routes):
                    if _met_dynamic_stop(cur_m) or cur_m["T"] is None or cur_m["T"] <= 1:
                        break
                    if time.monotonic() >= deadline - 1.5:
                        break
                    parts = str(spec).split(":")
                    z_series = parts[0]
                    z_route = parts[1] if len(parts) > 1 else "cascade"
                    z_batch = int(parts[2]) if len(parts) > 2 else 1
                    eff_zero_mode = zero_mode
                    if eff_zero_mode == "heuristic" and z_route != "pure":
                        eff_zero_mode = "uniform"
                    zero_model_dir = cfg.model_dir
                    if zero_model_dir is not None and not (Path(zero_model_dir) / f"{z_series}.pt").is_file():
                        zero_model_dir = None
                    z_budget = _dc_replace(
                        cfg.search,
                        enabled=True,
                        mode=eff_zero_mode,
                        value="whole_gain" if eff_zero_mode == "learned" else "constant",
                        zero_series=z_series,
                        zero_route=z_route,
                        zero_batch_width=z_batch,
                        horizon=cfg.search.dynamic_short_horizon,
                        max_rounds=cfg.search.dynamic_short_max_rounds,
                        root_visits_per_round=cfg.search.dynamic_short_root_visits,
                        round_seconds=cfg.search.dynamic_short_round_seconds,
                        tool_calls_per_round=0 if z_route == "pure" else cfg.search.dynamic_short_tool_calls,
                        structural_limit=0 if z_route == "pure" else cfg.search.dynamic_short_structural_limit,
                        root_prior_temperature=1.2,
                        root_dirichlet_alpha=0.3,
                        root_dirichlet_epsilon=0.25,
                        device="cpu",
                        gpu_worker_python=None,
                        seed=cfg.search.seed + 1000 * (idx_r + 1),
                    )
                    validated_pkt = validate_source(packet, z_budget)
                    dag, z_rounds, z_inf = run_zero(
                        validated_pkt,
                        dag,
                        tools,
                        stages,
                        z_budget,
                        zero_model_dir,
                        cfg.verify_seconds,
                        source_metric=source_m,
                        stop_if_compact_le=cfg.search.dynamic_short_skip_if_compact_le,
                        stop_if_reduction_pct=cfg.search.dynamic_short_skip_if_reduction_pct,
                    )
                    net_tag = f"dual_zero_{z_series}_{z_route}" if eff_zero_mode == "learned" else f"{eff_zero_mode}_zero_{z_series}_{z_route}"
                    for r in z_rounds:
                        r["network"] = net_tag
                    rounds.extend(z_rounds)
                    inference.extend(z_inf)
                    zero_fwds += len(z_inf)
                    if z_rounds or z_inf:
                        active_networks.append(net_tag)
                    cur_m = cached_metric(dag, deadline=min(deadline, time.monotonic() + 15.0))

            if cfg.search.dynamic_macro_pole_switch or cfg.search.dynamic_short_switch:
                dynamic_info = {
                    "dynamic_switch_enabled": True,
                    "dynamic_macro_pole_enabled": bool(cfg.search.dynamic_macro_pole_switch),
                    "dynamic_short_enabled": bool(cfg.search.dynamic_short_switch),
                    "active_networks": active_networks,
                    "macro_pole_forwards": macro_fwds,
                    "macro_pole_steps": macro_steps,
                    "v4_gnn_forwards": v4_fwds,
                    "dual_zero_forwards": zero_fwds,
                    "after_macro_pole": after_macro_m,
                    "after_v4_bridge": after_v4_m,
                }

        endpoint_m = cached_metric(dag, deadline=time.monotonic() + 15.0)
        solve_seconds = time.monotonic() - began
        attribution = build_attribution_report(
            source_metric=source_m,
            after_preprocess_metric=after_pre_m,
            after_direct_metric=after_direct_m,
            endpoint_metric=endpoint_m,
            stages=stages,
            rounds=rounds,
            inference=inference,
            tools_log=tools.log,
            search_mode=cfg.search.mode if cfg.search.enabled else "disabled",
        )
        attribution["source_profile"] = source_profile
        if dynamic_info is not None:
            attribution["search_attribution"].update(dynamic_info)

        if zero:
            sa = attribution["search_attribution"]
            sa.update(series=cfg.search.zero_series,
                      selected_unlocks=sum(int(r["unlock"]) for r in rounds),
                      gnn_contributed_gain=None, causal_comparison_required=True)
            sa["zero_route"] = cfg.search.zero_route
            if cfg.search.zero_route == "pure":
                if tools.log or any(s["kind"] != "action" for s in stages):
                    raise ValueError("unexpected tool or preprocessing step in pure search")
                sa["native_moves"] = sum(len(s["action"]["moves"]) for s in stages)
            elif cfg.search.zero_route == "regions":
                sa["selected_action_steps"] = sum(len(r["selected_actions"]) for r in rounds if r["used"])
                sa["local_direct_C_gain"] = sum(r.get("direct_C_gain", 0) for r in rounds)
                sa["local_search_C_gain"] = sum(r.get("search_C_gain", 0) for r in rounds)
                attribution["gains"]["region_total"] = attribution["gains"].pop("mcts_bridge")
            if any(r["status"] == "censored" for r in rounds):
                sa["search_status"] = "censored"
        do_verify = cfg.verify_after_solve if verify is None else verify
        verify_began = time.monotonic()
        audit_receipt = (
            verify_path_and_domain(packet, stages, seconds=cfg.verify_seconds)
            if do_verify
            else None
        )
        if zero and not (audit_receipt["accepted"] and audit_receipt["exact_common_domain_nonempty"]
                         and audit_receipt["replayed_endpoint"] == dag.digest):
            raise ValueError("failed Zero endpoint verification")
        if sparse and not (audit_receipt["accepted"] and audit_receipt["exact_common_domain_nonempty"]
                           and audit_receipt["replayed_endpoint"] == dag.digest):
            raise ValueError("failed sparse endpoint verification")
        verify_elapsed = (time.monotonic() - verify_began) if do_verify else 0.0

        result = SimplificationResult(
            packet=packet,
            source=source,
            endpoint=dag,
            endpoint_text=compact_text(dag),
            stages=stages,
            rounds=rounds,
            inference=inference,
            tools_log=tools.log,
            attribution=attribution,
            audit=audit_receipt,
            elapsed_seconds=time.monotonic() - began,
            config=cfg.to_dict(),
            solve_seconds=solve_seconds,
            verify_seconds=verify_elapsed,
        )
        if output_dir is not None:
            result.save(output_dir)
        return result

    def simplify_file(
        self,
        input_path: str | Path,
        *,
        output_dir: str | Path | None = None,
        verify: bool | None = None,
    ) -> SimplificationResult:
        """Load a source-only JSON / JSON.GZ packet from disk and simplify it."""
        return self.simplify(load_packet(input_path), output_dir=output_dir, verify=verify)

    def simplify_expression(
        self,
        expr: str,
        *,
        labels: list[str] | None = None,
        relations: list[list[int]] | None = None,
        output_dir: str | Path | None = None,
        verify: bool | None = None,
    ) -> SimplificationResult:
        """Parse a human-readable spinor expression string and simplify it."""
        packet = parse_packet(expr, labels=labels, relations=relations)
        return self.simplify(packet, output_dir=output_dir, verify=verify)


def simplify_file(
    input_path: str | Path,
    *,
    preset: str = "cascade_gnn_default",
    output_dir: str | Path | None = None,
    **budget_overrides: Any,
) -> SimplificationResult:
    """Convenience function: simplify a JSON packet using a named preset and optional overrides."""
    cfg = load_preset(preset).with_budget(**budget_overrides)
    return Simplifier(cfg).simplify_file(input_path, output_dir=output_dir)


def simplify_expression(
    expr: str,
    *,
    labels: list[str] | None = None,
    relations: list[list[int]] | None = None,
    preset: str = "fast_tree_direct",
    **budget_overrides: Any,
) -> SimplificationResult:
    """Convenience function: simplify a bracket expression string using a named preset."""
    cfg = load_preset(preset).with_budget(**budget_overrides)
    return Simplifier(cfg).simplify_expression(expr, labels=labels, relations=relations)
