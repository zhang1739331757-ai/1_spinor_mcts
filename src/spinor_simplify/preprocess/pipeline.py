"""Unified unknown-expression preprocessing pipeline before formal search.

Composes strictly source-derived, replayable stages:
  1. Parametric / multi-loop / 3-loop cascade (``parameter_split`` + ``loop_topology``)
  2. Per-leg little-group homogeneity sector splitting (``little_group_split``)
  3. Composite-denominator grouped Schouten & momentum contractions (``grouped_contraction``)

Every accepted stage emits a self-contained proof record verified independently
by ``spinor_simplify.verifier.replay``.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, metric_key
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.preprocess.infinity_elimination import simplify_parametric_infinity
from spinor_simplify.preprocess.little_group_split import simplify_by_little_group
from spinor_simplify.preprocess.ring_factor import ring_factor_loop
from spinor_simplify.preprocess.three_loop_cascade import preprocess_parametric_multiloop


@dataclass(frozen=True)
class PreprocessConfig:
    enable_parameter_split: bool = True
    enable_loop_topology: bool = True
    enable_little_group_split: bool = True
    enable_grouped_contraction: bool = True
    enable_local_exact_chart: bool = True
    enable_ring_factor: bool = False
    enable_infinity_elimination: bool = False
    grouped_max_rounds: int = 12
    grouped_step_seconds: float = 28.0
    local_chart_seconds: float = 15.0
    infinity_attempt_seconds: float = 90.0
    infinity_closure_seconds: float = 45.0
    infinity_max_terms: int = 500000
    enable_sparse_zero: bool = False
    sparse_zero_seconds: float = 75.0
    sparse_zero_cap: int = 13_000_000


def run_preprocessing(
    source: CutDAG,
    tools: DirectDispatcher,
    *,
    guards: tuple[dict[str, Any], ...] = (),
    topology: dict[str, Any] | None = None,
    config: PreprocessConfig = PreprocessConfig(),
    deadline: float | None = None,
) -> tuple[CutDAG, list[dict[str, Any]], dict[str, Any]]:
    """Run the full source-only preprocessing stack and return ``(endpoint, stages, summary)``."""
    started = time.monotonic()
    effective_deadline = deadline if deadline is not None else tools.deadline
    stages: list[dict[str, Any]] = []
    current = source
    source_m = cached_metric(source, deadline=min(effective_deadline, time.monotonic() + 10.0))

    def simplify_pure_spinor(sub: CutDAG, sub_deadline: float | None) -> tuple[CutDAG, list[dict[str, Any]]]:
        local_stages: list[dict[str, Any]] = []
        sub_end = sub_deadline if sub_deadline is not None else effective_deadline
        local_tools = DirectDispatcher(
            sub_end,
            allow_exact_chart=config.enable_local_exact_chart and tools.allow_exact_chart,
        )
        cur = sub
        if config.enable_grouped_contraction:
            cur = local_tools.grouped_loop(
                cur,
                local_stages,
                max_rounds=min(config.grouped_max_rounds, 8),
                step_seconds=min(config.grouped_step_seconds, 15.0),
            )
        if config.enable_local_exact_chart and tools.allow_exact_chart and len(cur.record["relations"]) == 1:
            cur = local_tools.chart_step(cur, local_stages, seconds=config.local_chart_seconds)
        return cur, local_stages

    # Layer 0: Guarded finite/infinity-chart parameter elimination + closure (when enabled)
    has_params = any(n["type"] == "parameter" for n in current.nodes)
    if config.enable_infinity_elimination and has_params:
        try:
            rem_s = max(5.0, effective_deadline - time.monotonic())
            cand, inf_proof = simplify_parametric_infinity(
                current,
                total_seconds=rem_s,
                per_attempt_seconds=config.infinity_attempt_seconds,
                max_terms=config.infinity_max_terms,
                enable_closure=True,
                closure_seconds=config.infinity_closure_seconds,
                deadline=effective_deadline,
            )
            if inf_proof.get("applied") and cand.digest != current.digest:
                stages.append(
                    {
                        "kind": "preprocess",
                        "method": "infinity_elimination",
                        "source": current.digest,
                        "endpoint": cand.record,
                        "proof": inf_proof,
                    }
                )
                current = cand
        except (TimeoutError, MetricUnavailable, ValueError):
            pass
    elif config.enable_ring_factor:
        cand, ring_edges = ring_factor_loop(current, max_rounds=6, deadline=effective_deadline)
        if ring_edges and cand.digest != current.digest:
            stages.extend(ring_edges)
            current = cand

    if config.enable_sparse_zero and any(n["type"] == "parameter" for n in current.nodes):
        from .sparse_zero import eliminate
        current, zero_edges = eliminate(current, deadline=effective_deadline,
                                        seconds=config.sparse_zero_seconds, cap=config.sparse_zero_cap)
        stages.extend(zero_edges)

    # Layer 1: Parametric + multi-loop / 3-loop topology cascade
    has_params = any(n["type"] == "parameter" for n in current.nodes)
    is_multiloop = len(current.record["relations"]) >= 2 or topology is not None
    if (config.enable_parameter_split and has_params) or (
        config.enable_loop_topology and is_multiloop and not config.enable_infinity_elimination
    ):
        cand, ml_stages = preprocess_parametric_multiloop(
            current,
            simplify_pure_spinor,
            topology=topology if config.enable_loop_topology else None,
            deadline=effective_deadline,
        )
        if cand.digest != current.digest:
            stages.extend(ml_stages)
            current = cand

    # Layer 2: Little-group homogeneity sector splitting (e.g., unknown MHV + NMHV linear combinations)
    if (
        config.enable_little_group_split
        and not any(n["type"] == "parameter" for n in current.nodes)
        and len(current.record["relations"]) == 1
    ):
        try:
            cand, lg_proof = simplify_by_little_group(
                current,
                simplify_pure_spinor,
                deadline=effective_deadline,
            )
            if lg_proof.get("applied"):
                before_m = cached_metric(current, deadline=min(effective_deadline, time.monotonic() + 10.0))
                after_m = cached_metric(cand, deadline=min(effective_deadline, time.monotonic() + 10.0))
                if metric_key(after_m) < metric_key(before_m):
                    stages.append(
                        {
                            "kind": "preprocess",
                            "method": "little_group_split",
                            "source": current.digest,
                            "endpoint": cand.record,
                            "proof": lg_proof,
                        }
                    )
                    current = cand
        except (TimeoutError, MetricUnavailable, ValueError):
            pass

    # Layer 3: Grouped composite-denominator Schouten + momentum contractions (single-sector / whole DAG)
    if (
        config.enable_grouped_contraction
        and not any(n["type"] == "parameter" for n in current.nodes)
        and 4 <= len(current.record["labels"]) <= 8
    ):
        current = tools.grouped_loop(
            current,
            stages,
            guards=guards,
            max_rounds=config.grouped_max_rounds,
            step_seconds=config.grouped_step_seconds,
        )

    end_m = cached_metric(current, deadline=min(effective_deadline, time.monotonic() + 10.0))
    summary = {
        "source_metric": source_m,
        "endpoint_metric": end_m,
        "steps": len(stages),
        "methods": [s.get("method") for s in stages],
        "elapsed_seconds": time.monotonic() - started,
    }
    return current, stages, summary
