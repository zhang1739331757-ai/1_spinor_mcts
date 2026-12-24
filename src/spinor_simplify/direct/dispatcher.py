"""Unified direct algebraic tool dispatcher with strict (T, C) gating and MCTS leaf callback."""
from __future__ import annotations

import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, cost, metric_key
from spinor_simplify.direct.exact_chart import exact_chart_transform
from spinor_simplify.direct.mandelstam import mandelstam_reduce
from spinor_simplify.direct.pole_groups import generic_closure_step, pole_group_simplify
from spinor_simplify.preprocess.grouped_contraction import grouped_transform
from spinor_simplify.core.kernel import legacy_algebra  # type: ignore


class DirectDispatcher:
    """Bounded source-only direct tool runner with exact logging, edge recording, and caching."""

    def __init__(
        self,
        deadline: float,
        *,
        allow_exact_chart: bool = True,
        allow_legacy_chart: bool = False,
        leaf_schouten_seconds: float = 6.0,
        leaf_momentum_seconds: float = 6.0,
        leaf_chart_seconds: float = 3.0,
    ) -> None:
        self.deadline = deadline
        self.allow_exact_chart = allow_exact_chart
        self.allow_legacy_chart = allow_legacy_chart
        self.leaf_schouten_seconds = leaf_schouten_seconds
        self.leaf_momentum_seconds = leaf_momentum_seconds
        self.leaf_chart_seconds = leaf_chart_seconds

        self.calls = 0
        self.fresh_calls = 0
        self.hits = 0
        self.charged_seconds = 0.0
        self.observations: dict[str, dict[str, Any]] = {}
        self.log: list[dict[str, Any]] = []
        self.edges: dict[tuple[str, str], dict[str, Any]] = {}

    def step(
        self,
        dag: CutDAG,
        method: str,
        allowance: float,
        guards: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    ) -> CutDAG:
        """Apply one direct algebraic method and accept only on strict (T, C) improvement."""
        start = time.monotonic()
        end = min(self.deadline, start + allowance)
        reason: str | None = None
        try:
            if method == "exact_chart":
                endpoint, proof = exact_chart_transform(dag, deadline=end)
            elif method == "general_chart":
                r = legacy_algebra.propose(dag, list(guards), method=method, deadline=end)
                reason = r.get("reason")
                endpoint, proof = CutDAG(r["endpoint"]), r.get("proof")
            elif method in ("schouten", "momentum"):
                endpoint, proof = grouped_transform(dag, deadline=end, method=method)
            elif method == "mandelstam":
                endpoint, proof = mandelstam_reduce(dag, seconds=allowance, deadline=end)
            elif method == "generic_closure":
                endpoint, proof = generic_closure_step(dag, seconds=allowance, deadline=end)
            else:
                raise ValueError(f"unsupported direct method: {method}")

            before_m = cached_metric(dag, deadline=end)
            after_m = cached_metric(endpoint, deadline=end)
            if (method != "general_chart" or proof is not None) and metric_key(after_m) < metric_key(before_m):
                entry = {
                    "kind": "direct",
                    "method": method,
                    "source": dag.digest,
                    "endpoint": endpoint.record,
                    "proof": proof,
                    "guards": list(guards) if method == "general_chart" else [],
                }
                self.edges[(dag.digest, endpoint.digest)] = entry
            else:
                endpoint = dag

            row = {
                "method": method,
                "source": before_m,
                "candidate": after_m,
                "used": dag.digest != endpoint.digest,
                "reason": reason,
            }
        except (TimeoutError, MetricUnavailable, ValueError) as exc:
            endpoint = dag
            row = {
                "method": method,
                "source": dag.digest,
                "reason": str(exc),
                "used": False,
            }
        self.log.append({**row, "seconds": time.monotonic() - start})
        return endpoint

    def grouped_loop(
        self,
        dag: CutDAG,
        stages: list[dict[str, Any]],
        *,
        guards: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
        max_rounds: int = 12,
        step_seconds: float = 28.0,
    ) -> CutDAG:
        """Alternate grouped Schouten and momentum contractions until stagnation or round limit."""
        current = dag
        for _ in range(max_rounds):
            if time.monotonic() >= self.deadline:
                break
            moved = False
            for method in ("schouten", "momentum"):
                end = self.step(current, method, step_seconds, guards)
                if end.digest != current.digest:
                    stages.append(self.edges[(current.digest, end.digest)])
                    current = end
                    moved = True
            if not moved:
                break
        return current

    def chart_step(
        self,
        dag: CutDAG,
        stages: list[dict[str, Any]],
        *,
        guards: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
        seconds: float = 45.0,
    ) -> CutDAG:
        """Attempt exact_chart normalization and append edge only if strictly improved."""
        if not self.allow_exact_chart:
            return dag
        endpoint = self.step(dag, "exact_chart", seconds, guards)
        if endpoint.digest != dag.digest:
            stages.append(self.edges[(dag.digest, endpoint.digest)])
            return endpoint
        if self.allow_legacy_chart:
            endpoint = self.step(dag, "general_chart", min(seconds, 20.0), guards)
            if endpoint.digest != dag.digest:
                stages.append(self.edges[(dag.digest, endpoint.digest)])
        return endpoint

    def pole_group_step(
        self,
        dag: CutDAG,
        stages: list[dict[str, Any]],
        *,
        seconds: float = 180.0,
        allow_generic_closure: bool = True,
        closure_seconds: float = 20.0,
        pairwise_merge: bool = False,
    ) -> CutDAG:
        """Partition by existing composite denominators, simplify each pole group, and gate on ``(T, C)``."""
        start = time.monotonic()
        end = min(self.deadline, start + seconds)
        try:
            cand, proof = pole_group_simplify(
                dag,
                seconds=max(1.0, end - start),
                allow_generic_closure=allow_generic_closure,
                closure_seconds=closure_seconds,
                pairwise_merge=pairwise_merge,
                deadline=end,
            )
            before_m = cached_metric(dag, deadline=min(self.deadline, time.monotonic() + 10.0))
            after_m = cached_metric(cand, deadline=min(self.deadline, time.monotonic() + 10.0))
            used = bool(proof.get("applied")) and metric_key(after_m) < metric_key(before_m)
            if used:
                stages.append(
                    {
                        "kind": "direct",
                        "method": "pole_groups",
                        "source": dag.digest,
                        "endpoint": cand.record,
                        "proof": proof,
                    }
                )
                endpoint = cand
            else:
                endpoint = dag
            row: dict[str, Any] = {
                "method": "pole_groups",
                "source": before_m,
                "candidate": after_m,
                "used": used,
                "groups": proof.get("groups_total"),
            }
        except (TimeoutError, MetricUnavailable, ValueError) as exc:
            endpoint = dag
            row = {"method": "pole_groups", "source": dag.digest, "reason": str(exc), "used": False}
        self.log.append({**row, "seconds": time.monotonic() - start})
        return endpoint

    def mandelstam_step(
        self,
        dag: CutDAG,
        stages: list[dict[str, Any]],
        *,
        seconds: float = 15.0,
    ) -> CutDAG:
        """Attempt process-blind Mandelstam channel reduction and append edge on strict improvement."""
        endpoint = self.step(dag, "mandelstam", seconds)
        if endpoint.digest != dag.digest:
            stages.append(self.edges[(dag.digest, endpoint.digest)])
        return endpoint

    def closure_step(
        self,
        dag: CutDAG,
        stages: list[dict[str, Any]],
        *,
        seconds: float = 35.0,
    ) -> CutDAG:
        """Attempt generic determinant closure + monomial repack and append edge on strict improvement."""
        endpoint = self.step(dag, "generic_closure", seconds)
        if endpoint.digest != dag.digest:
            stages.append(self.edges[(dag.digest, endpoint.digest)])
        return endpoint

    def __call__(self, dag: CutDAG) -> dict[str, Any]:
        """Leaf-node direct tool oracle invoked by GNN-MCTS ``forward.solve``."""
        start = time.monotonic()
        self.calls += 1
        if dag.digest in self.observations:
            self.hits += 1
            return self.observations[dag.digest]
        self.fresh_calls += 1
        endpoint = self.step(dag, "schouten", self.leaf_schouten_seconds)
        if endpoint.digest == dag.digest:
            endpoint = self.step(dag, "momentum", self.leaf_momentum_seconds)
        if self.allow_exact_chart and endpoint.digest == dag.digest:
            endpoint = self.step(dag, "exact_chart", self.leaf_chart_seconds)
        self.charged_seconds += time.monotonic() - start
        last_reason = self.log[-1].get("reason") if self.log else None
        result = {
            "source": dag.digest,
            "source_C": cost(dag),
            "endpoint": endpoint.record,
            "endpoint_C": cost(endpoint),
            "unknown": False,
            "bound_for_search": True,
            "finite_scan_complete": False,
            "verified_gain": endpoint.digest != dag.digest,
            "no_further_probe": endpoint.digest == dag.digest and last_reason is None,
        }
        if last_reason is None:
            self.observations[dag.digest] = result
        return result
