"""GNN-MCTS bridge search controller with customizable budgets and equal-budget uniform controls."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, cost, digest, metric_key
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.preprocess.ring_factor import ring_factor_loop
from spinor_simplify.search.coverage_window import CoverageRuntime
from spinor_simplify.core.kernel.core import apply, domain, independent_step  # type: ignore
from spinor_simplify.core.kernel import forward  # type: ignore
from spinor_simplify.core.kernel.frontier import PRESENTATION  # type: ignore
from spinor_simplify.core.kernel.inference_factors import Runtime as FactorizedRuntime  # type: ignore


@dataclass(frozen=True)
class SearchBudget:
    """Customizable GNN-MCTS search and bridge budget parameters."""

    enabled: bool = True
    mode: str = "learned"  # "learned" | "uniform" | "heuristic"
    policy: str = "position"  # "position" | "uniform" | "heuristic"
    value: str = "whole_gain"  # "whole_gain" | "constant"
    window: str = "mixed"  # "mixed" | "topk" | "hash"
    use_coverage_window: bool = True
    max_rounds: int = 3
    root_visits_per_round: int = 40
    horizon: int = 2
    candidate_limit: int = 64
    tool_calls_per_round: int = 10
    round_seconds: float = 100.0
    structural_limit: int = 12
    max_native_actions: int = 262144
    seed: int = 512
    growth_cap: float = 0.2
    growth_scale: float = 0.1
    unlock_reward: float = 2.0
    post_action_grouped_rounds: int = 2
    post_action_chart_seconds: float = 15.0
    separate_structural_cleanup: bool = False
    device: str = "auto"
    root_prior_temperature: float = 1.0
    root_dirichlet_alpha: float = 0.0
    root_dirichlet_epsilon: float = 0.0
    consistent_tree_value: bool = False
    gpu_worker_python: str | None = None
    zero_series: str | None = None  # opt-in: large or bridge
    zero_sha256: str | None = None
    zero_route: str = "cascade"  # cascade, pure (no tools), regions (local plateaus)
    zero_batch_width: int = 1
    # Dynamic multi-network routing (opt-in, strictly target-blind):
    # Regime 1: Macro Pole-Group Net (macro_pole.pt) when G >= 2 composite pole groups exist
    dynamic_macro_pole_switch: bool = False
    dynamic_macro_pole_simulations: int = 24
    dynamic_macro_pole_max_depth: int = 3
    dynamic_macro_pole_action_seconds: float = 8.0
    dynamic_macro_pole_seconds: float = 45.0
    dynamic_macro_pole_sha256: str | None = None
    # Regime 2 -> 3: V4 Graph-Transformer Bridge -> Dual Zero short-reward handoff
    dynamic_short_switch: bool = False
    dynamic_short_term_threshold: int = 32
    dynamic_run_v4_before_short: bool = True
    dynamic_short_skip_if_compact_le: int = 1
    dynamic_short_skip_if_reduction_pct: float = 0.0
    dynamic_short_routes: tuple[str, ...] = ("bridge:cascade", "large:cascade", "large:pure:4")
    dynamic_short_max_rounds: int = 8
    dynamic_short_root_visits: int = 64
    dynamic_short_horizon: int = 7
    dynamic_short_round_seconds: float = 8.0
    dynamic_short_tool_calls: int = 24
    dynamic_short_structural_limit: int = 12

    def to_inference_options(self) -> dict[str, str]:
        if self.mode == "uniform":
            return {"policy": "uniform", "value": "constant", "window": "hash"}
        if self.mode == "heuristic":
            return {"policy": "heuristic", "value": "constant", "window": "hash"}
        return {"policy": self.policy, "value": self.value, "window": self.window}


def run_mcts_bridge(
    dag: CutDAG,
    tools: DirectDispatcher,
    stages: list[dict[str, Any]],
    *,
    guards: tuple[dict[str, Any], ...] = (),
    budget: SearchBudget = SearchBudget(),
    model_dir: Path | None = None,
    rounds_log_path: str | Path | None = None,
) -> tuple[CutDAG, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run bounded PUCT GNN-MCTS (or uniform control) bridged to direct tools.

    Returns ``(best_dag, rounds_log, inference_receipts)``. Every retained
    action prefix is verified step-by-step via ``independent_step`` and
    accepted only on strict ``(T, C)`` improvement.
    """
    if not budget.enabled:
        return dag, [], []
    if any(n["type"] == "parameter" for n in dag.nodes):
        return dag, [], []

    if budget.zero_series is not None:
        raise ValueError("Zero search requires the full source packet via Simplifier")
    opts = budget.to_inference_options()
    inference: list[dict[str, Any]] = []
    rounds: list[dict[str, Any]] = []

    needs_model = opts["policy"] in ("position", "old") or opts["value"] == "whole_gain" or opts["window"] != "hash"
    if needs_model and model_dir is None:
        raise ValueError("A valid model_dir containing position_whole.pt is required for learned GNN-MCTS mode")

    runtime_cls = CoverageRuntime if (budget.mode == "learned" and budget.use_coverage_window) else FactorizedRuntime
    model = runtime_cls(
        opts,
        model_dir or Path("."),
        lambda row: inference.append(row),
        device=budget.device,
        root_horizon=budget.horizon,
        root_prior_temperature=budget.root_prior_temperature,
        root_dirichlet_alpha=budget.root_dirichlet_alpha,
        root_dirichlet_epsilon=budget.root_dirichlet_epsilon,
        consistent_tree_value=budget.consistent_tree_value,
        gpu_worker_python=budget.gpu_worker_python,
    )

    current = dag
    overall_deadline = tools.deadline
    quota = int(budget.root_visits_per_round)
    effective_structural_limit = 0 if budget.separate_structural_cleanup else budget.structural_limit

    if rounds_log_path is not None:
        log_file = Path(rounds_log_path)
        if log_file.exists():
            log_file.unlink()

    try:
        if budget.separate_structural_cleanup:
            cleaned, ring_edges = ring_factor_loop(current, max_rounds=4, deadline=min(overall_deadline, time.monotonic() + 10.0))
            if ring_edges and cleaned.digest != current.digest:
                stages.extend(ring_edges)
                current = cleaned

        for round_id in range(budget.max_rounds):
            remaining_total = overall_deadline - time.monotonic()
            if remaining_total < 3.0:
                break
            round_limit = min(overall_deadline, time.monotonic() + budget.round_seconds)
            tools.deadline = round_limit

            def check_budget() -> None:
                if time.monotonic() >= round_limit:
                    raise forward.SearchBudgetExhausted("round time")

            try:
                result = forward.solve(
                    current,
                    max(1, cost(current) - 1),
                    tools,
                    model,
                    seed=budget.seed + round_id,
                    simulations=quota + 5,
                    horizon=budget.horizon,
                    tool_calls=tools.calls + budget.tool_calls_per_round,
                    charged_seconds=max(60.0, budget.round_seconds * 4.0),
                    continue_after_tool_budget=True,
                    force_search=True,
                    candidate_limit=budget.candidate_limit,
                    selection_objective=PRESENTATION,
                    selection_source=current,
                    bridge_reward={
                        "growth_cap": budget.growth_cap,
                        "growth_scale": budget.growth_scale,
                        "unlock_reward": budget.unlock_reward,
                    },
                    visit_control={
                        "handoff": "best_net",
                        "round_root_visits": quota,
                        "total_root_visits": quota * budget.max_rounds,
                    },
                    candidate_seed=budget.seed + round_id,
                    root_visit_limit=quota,
                    budget_check=check_budget,
                    first_play_value="parent",
                    action_domain=lambda d: domain(
                        d,
                        maximum=budget.max_native_actions,
                        structural_limit=effective_structural_limit,
                    ),
                )
            except Exception as exc:
                tools.deadline = overall_deadline
                rounds.append(
                    {
                        "round": round_id,
                        "used": False,
                        "status": "search_error",
                        "reason": str(exc),
                        "forwards": model.forwards,
                    }
                )
                break
            finally:
                tools.deadline = overall_deadline

            endpoint = CutDAG(result["endpoint"])
            event_no = result["selected_tool_event_index"]
            actions = result["actions"]
            handoff = result["bridge_handoff_tool_event_index"]
            if handoff is not None:
                event = result["events"][handoff]
                bridge_end = CutDAG(event["observation"]["endpoint"])
                end_for_count = time.monotonic() + 15.0
                if metric_key(cached_metric(bridge_end, end_for_count)) <= metric_key(cached_metric(endpoint, end_for_count)):
                    endpoint, actions, event_no = bridge_end, event["path"], handoff

            selected = CutDAG(current.record)
            path: list[dict[str, Any]] = []
            for action in actions:
                child = apply(selected, action)
                evidence = independent_step(selected, action, child)
                path.append(
                    {
                        "kind": "action",
                        "source": selected.digest,
                        "endpoint": child.record,
                        "action": action,
                        "proof": evidence,
                    }
                )
                selected = child

            if event_no is not None:
                event = result["events"][event_no]
                if event["state"] != selected.digest or event["path"] != actions:
                    raise ValueError("retained tool is not on the executed search prefix")
                path.append(tools.edges[(selected.digest, endpoint.digest)])
            elif selected.digest != endpoint.digest:
                raise ValueError("retained atomic path has a different endpoint")

            count_deadline = time.monotonic() + 15.0
            before_m = cached_metric(current, count_deadline)
            after_m = cached_metric(endpoint, count_deadline)
            used = metric_key(after_m) < metric_key(before_m)

            round_record = {
                "round": round_id,
                "before": before_m,
                "after": after_m,
                "used": used,
                "selected_tool": event_no is not None,
                "selected_actions": [
                    {
                        "source": p["source"],
                        "child": digest(p["endpoint"]),
                        "action": digest(p["action"]),
                    }
                    for p in path
                    if p["kind"] == "action"
                ],
                "visits": result["root_visits_completed"],
                "forwards": model.forwards,
                "status": result["status"],
                "tool_calls": tools.calls,
                "fresh_tool_calls": tools.fresh_calls,
                "budget": asdict(budget),
            }
            rounds.append(round_record)
            if rounds_log_path is not None:
                log_file = Path(rounds_log_path)
                log_file.parent.mkdir(parents=True, exist_ok=True)
                with log_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({k: v for k, v in round_record.items() if k != "budget"}) + "\n")

            if not used:
                continue

            stages.extend(path)
            current = tools.grouped_loop(
                endpoint,
                stages,
                guards=guards,
                max_rounds=budget.post_action_grouped_rounds,
            )
            if tools.allow_exact_chart:
                current = tools.chart_step(
                    current,
                    stages,
                    guards=guards,
                    seconds=budget.post_action_chart_seconds,
                )
                m_now = cached_metric(current, time.monotonic() + 15.0)
                if m_now["T"] is not None and m_now["T"] <= 1:
                    break

        if budget.separate_structural_cleanup and time.monotonic() < overall_deadline - 2.0:
            cleaned, ring_edges = ring_factor_loop(current, max_rounds=4, deadline=min(overall_deadline, time.monotonic() + 10.0))
            if ring_edges and cleaned.digest != current.digest:
                stages.extend(ring_edges)
                current = cleaned
    finally:
        model.close()

    return current, rounds, inference
