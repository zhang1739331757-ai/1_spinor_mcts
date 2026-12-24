"""Structured per-stage attribution accounting (preprocessing vs direct tools vs GNN-MCTS)."""
from __future__ import annotations

from typing import Any


def _delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    t0, t1 = before.get("T"), after.get("T")
    c0, c1 = before.get("C"), after.get("C")
    return {
        "T_before": t0,
        "T_after": t1,
        "T_reduction": (t0 - t1) if (t0 is not None and t1 is not None) else None,
        "C_before": c0,
        "C_after": c1,
        "C_reduction": (c0 - c1) if (c0 is not None and c1 is not None) else None,
    }


def classify_termination(source_metric: dict[str, Any], endpoint_metric: dict[str, Any]) -> str:
    """Assign an honest, non-overclaiming termination status for unknown expressions."""
    t_end = endpoint_metric.get("T")
    if t_end == 1:
        return "compact_monomial"
    if endpoint_metric.get("digest") != source_metric.get("digest"):
        return "reduced_prefix"
    return "unchanged"


def build_attribution_report(
    *,
    source_metric: dict[str, Any],
    after_preprocess_metric: dict[str, Any],
    after_direct_metric: dict[str, Any],
    endpoint_metric: dict[str, Any],
    stages: list[dict[str, Any]],
    rounds: list[dict[str, Any]],
    inference: list[dict[str, Any]],
    tools_log: list[dict[str, Any]],
    search_mode: str,
) -> dict[str, Any]:
    """Build an explicit stage-by-stage attribution ledger compliant with paper reporting rules."""
    gnn_forwards = len(inference)
    selected_search_actions = [s for s in stages if s.get("kind") == "action"]
    error_rounds = [r for r in rounds if str(r.get("status", "")).startswith("search_error") or "error" in r]
    budget_censored_rounds = [r for r in rounds if str(r.get("status", "")) == "budget_or_coverage_censored"]
    used_search_rounds = any(bool(r.get("used")) for r in rounds)
    completed_visits = sum(int(r.get("visits", 0) or 0) for r in rounds)
    if not rounds:
        search_status = "not_run"
    elif len(error_rounds) == len(rounds):
        search_status = "error"
    elif error_rounds:
        search_status = "partial_error"
    else:
        search_status = "completed"
    return {
        "schema": "spinor-simplify-attribution-v1",
        "termination_status": classify_termination(source_metric, endpoint_metric),
        "source": source_metric,
        "after_preprocess": after_preprocess_metric,
        "after_direct": after_direct_metric,
        "endpoint": endpoint_metric,
        "gains": {
            "preprocess": _delta(source_metric, after_preprocess_metric),
            "direct_exact_chart": _delta(after_preprocess_metric, after_direct_metric),
            "mcts_bridge": _delta(after_direct_metric, endpoint_metric),
            "total": _delta(source_metric, endpoint_metric),
        },
        "search_attribution": {
            "mode": search_mode,
            "search_status": search_status,
            "rounds_executed": len(rounds),
            "error_rounds": len(error_rounds),
            "budget_censored_rounds": len(budget_censored_rounds),
            "search_visits": completed_visits,
            "real_gnn_forwards": gnn_forwards,
            "selected_action_steps": len(selected_search_actions),
            "total_path_steps": len(stages),
            "direct_tool_invocations": len(tools_log),
            "gnn_contributed_gain": bool(
                gnn_forwards > 0
                and endpoint_metric.get("digest") != after_direct_metric.get("digest")
                and (len(selected_search_actions) > 0 or used_search_rounds)
            ),
        },
    }
