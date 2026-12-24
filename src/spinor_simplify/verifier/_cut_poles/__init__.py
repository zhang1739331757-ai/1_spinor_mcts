"""Adapter for the existing December 7 grouped FLINT accumulator.

Only exact identities are checked here. The map, singularity checks, pullback
and bracket images come from the current release. Neither the cut hypothesis
nor any external expression is needed by this verifier.
"""
from __future__ import annotations

import time

from spinor_simplify.direct.sparse_chart import chart
from .chart_arithmetic import evaluate_frontier
from .pole_arithmetic import PoleByPole

SCHEMA = "known-cut-grouped-chart-v1"


def prove(block, end, spec, stop, cap):
    diff = chart._difference_dag(block, end)
    oriented = chart._oriented(diff, spec)
    mapping = chart._map(oriented, spec)
    _, Q = chart.engine(oriented, spec, mapping, stop, cap)
    labels = oriented.record["labels"]
    field = PoleByPole.fresh_context()
    field.maximum_terms = cap
    field.frontier_summand_cap = 180000
    field.frontier_product_cap = 500000
    field.context = Q.context
    field.linear_maximum_depth = 2
    field.progress = staticmethod(lambda *args, **kw: chart._check(stop))

    def image(node):
        chart._check(stop)
        native = Q.bracket(node["kind"], *(labels.index(k) for k in node["labels"]))
        lifted = field(native.scalar)
        for k, exp in native.powers.items():
            lifted = lifted * field(Q.factors[k])**exp
        return lifted

    value = evaluate_frontier(oriented.record, image, field)
    chart._check(stop)
    if value.scalar:
        raise ValueError("the grouped chart difference is nonzero")
    gates = chart.pull_back_chart_guards(diff, chart._receipt(diff, oriented, spec, mapping))
    # Includes rejected intermediate multiplication orders. The bound controls
    # what the accumulator accepts and may trigger a different exact grouping.
    return gates, field.telemetry["peak_terms"]


def verify(block, end, proof, *, seconds=780):
    if (proof.get("schema") != SCHEMA or proof.get("source") != block.digest
            or proof.get("endpoint") != end.digest or type(proof.get("cap")) is not int
            or not 1 <= proof["cap"] <= 16_000_000):
        raise ValueError("invalid grouped chart proof")
    gates, _ = prove(block, end, proof["spec"], time.monotonic()+seconds, proof["cap"])
    if [g.digest for g in gates] != proof["guards"]:
        raise ValueError("changed grouped chart conditions")
    return gates
