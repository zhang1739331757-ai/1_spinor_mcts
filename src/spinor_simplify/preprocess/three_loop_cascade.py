"""Compliant 3-loop 5-point (and general parametric multi-relation) preprocessing cascade.

Composes strictly source-derived stages without any R-invariant, BCFW, or
Grassmann compact-answer template:
  1. External parameter coefficient splitting (e.g., ``x1[1..5]`` in ``list2.json``)
  2. Multi-row momentum-conservation factor separation (``loop_topology``)
  3. Per-vertex / pure-spinor grouped Schouten + momentum contractions and gated ``exact_chart``
"""
from __future__ import annotations

import time
from typing import Any, Callable

from spinor_simplify.core.dag import CutDAG, cost, metric, metric_key
from spinor_simplify.preprocess.loop_topology import simplify_loop_factors
from spinor_simplify.preprocess.parameter_split import simplify_by_parameter_split


def preprocess_parametric_multiloop(
    dag: CutDAG,
    simplify_pure_spinor: Callable[[CutDAG, float | None], tuple[CutDAG, list[dict[str, Any]]]],
    *,
    topology: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> tuple[CutDAG, list[dict[str, Any]]]:
    """Run compliant parameter-split + loop-factor-separation cascade on multi-loop/3-loop inputs."""
    stages: list[dict[str, Any]] = []
    current = dag

    def simplify_single_block(block: CutDAG, sub_deadline: float | None) -> tuple[CutDAG, list[dict[str, Any]]]:
        sub_stages: list[dict[str, Any]] = []
        cur = block
        # First try vertex-local factor separation if multi-relation
        if len(cur.record["relations"]) >= 2 or topology is not None:
            try:
                cand, proof = simplify_loop_factors(
                    cur,
                    simplify_pure_spinor,
                    topology=topology,
                    deadline=sub_deadline,
                )
                if proof.get("applied") and cost(cand) < cost(cur):
                    sub_stages.append(
                        {
                            "kind": "preprocess",
                            "method": "loop_topology",
                            "source": cur.digest,
                            "endpoint": cand.record,
                            "proof": proof,
                        }
                    )
                    cur = cand
            except (TimeoutError, ValueError):
                pass
        # If single-relation pure-spinor block, apply direct pure-spinor simplification
        if len(cur.record["relations"]) == 1:
            end_s, edges_s = simplify_pure_spinor(cur, sub_deadline)
            if end_s.digest != cur.digest:
                sub_stages.extend(edges_s)
                cur = end_s
        return cur, sub_stages

    has_params = any(n["type"] == "parameter" for n in current.nodes)
    if has_params:
        try:
            cand, proof = simplify_by_parameter_split(current, simplify_single_block, deadline=deadline)
            if proof.get("applied"):
                before_m = metric(current, deadline=min(deadline, time.monotonic() + 5.0) if deadline else None)
                after_m = metric(cand, deadline=min(deadline, time.monotonic() + 5.0) if deadline else None)
                if metric_key(after_m) < metric_key(before_m):
                    stages.append(
                        {
                            "kind": "preprocess",
                            "method": "parameter_split",
                            "source": current.digest,
                            "endpoint": cand.record,
                            "proof": proof,
                        }
                    )
                    current = cand
        except (TimeoutError, ValueError):
            pass
    elif len(current.record["relations"]) >= 2 or topology is not None:
        end_b, edges_b = simplify_single_block(current, deadline)
        if end_b.digest != current.digest:
            stages.extend(edges_b)
            current = end_b

    return current, stages
