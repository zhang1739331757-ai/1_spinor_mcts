"""CutDAG metrics, Laurent term measurement, profiling, and formatting."""
from __future__ import annotations

from collections import Counter
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.kernel.core import CutDAG, cost, digest  # type: ignore
from spinor_mcts.dataio.cut_structure import fragment, normalize  # type: ignore
from spinor_simplify.core.kernel.term_metrics import MetricUnavailable, expression_text, laurent  # type: ignore

__all__ = [
    "CutDAG",
    "MetricUnavailable",
    "cost",
    "digest",
    "normalize",
    "fragment",
    "measure_laurent",
    "metric",
    "metric_key",
    "profile_dag",
    "expression_text",
    "compact_text",
    "extract_guards",
]


def measure_laurent(
    dag: CutDAG,
    deadline: float | None = None,
    *,
    cap: int = 20000,
    work_cap: int = 3000000,
    factored_denominators: bool = True,
) -> dict[tuple[tuple[str, int], ...], Any]:
    """Expand a DAG into exact free-bracket Laurent terms (keeping sum denominators factored)."""
    cache = getattr(dag, "_laurent_cache", None)
    ckey = (cap, work_cap, factored_denominators)
    if cache is not None and ckey in cache:
        return cache[ckey]
    res = laurent(
        dag.record,
        cap=cap,
        work_cap=work_cap,
        factored_denominators=factored_denominators,
        deadline=deadline,
    )
    if cache is not None:
        cache[ckey] = res
    return res


def metric(dag: CutDAG, deadline: float | None = None) -> dict[str, Any]:
    """Return presentation term count T (None if unavailable), structure cost C, and digest."""
    c_val = cost(dag)
    try:
        t_val: int | None = len(measure_laurent(dag, deadline=deadline))
    except (MetricUnavailable, ValueError, RecursionError):
        t_val = None
    return {"T": t_val, "C": c_val, "digest": dag.digest}


def metric_key(m: dict[str, Any]) -> tuple[int, int, int]:
    """Total ordering favoring known smaller T first, then smaller structure cost C."""
    t_val = m.get("T")
    if t_val is None:
        return (1, 0, int(m["C"]))
    return (0, int(t_val), int(m["C"]))


def profile_dag(dag: CutDAG, deadline: float | None = None) -> dict[str, Any]:
    """Inspect term count, composite denominator grouping, parameters, and momentum relations."""
    params = sorted({n["name"] for n in dag.nodes if n["type"] == "parameter"})
    base: dict[str, Any] = {
        "dag_nodes": len(dag.nodes),
        "C": cost(dag),
        "labels": list(dag.record["labels"]),
        "n_labels": len(dag.record["labels"]),
        "n_relations": len(dag.record["relations"]),
        "parameters": params,
    }
    try:
        terms = measure_laurent(dag, deadline=deadline)
    except (MetricUnavailable, ValueError, RecursionError) as exc:
        base.update(
            T=None,
            metric_status="unavailable",
            metric_reason=str(exc),
            composite_groups=None,
            exact_denominator_groups=None,
        )
        return base

    composite: Counter[tuple[tuple[str, int], ...]] = Counter()
    exact_den: Counter[tuple[tuple[str, int], ...]] = Counter()
    for key in terms:
        composite[tuple((k, e) for k, e in key if k.startswith("inverse-base:") and e < 0)] += 1
        exact_den[tuple((k, e) for k, e in key if e < 0)] += 1

    base.update(
        T=len(terms),
        metric_status="exact",
        composite_groups=len(composite),
        sizes=sorted(composite.values(), reverse=True),
        terms_without_composite=composite.get((), 0),
        exact_denominator_groups=len(exact_den),
        largest_exact_denominator_group=max(exact_den.values(), default=0),
    )
    return base


def compact_text(dag: CutDAG) -> str:
    """Return a single-line human-readable formula when bounded, else straight-line text."""
    text = expression_text(dag.record)
    lines = text.splitlines()
    if lines and lines[0].startswith("Expression (brackets"):
        return lines[1]
    return text


def extract_guards(dag: CutDAG) -> list[dict[str, Any]]:
    """Collect every reachable inverse base (negative-power denominator) as explicit guard DAGs."""
    seen: dict[str, dict[str, Any]] = {}
    pending = [dag.root]
    visited: set[int] = set()
    while pending:
        idx = pending.pop()
        if idx in visited:
            continue
        visited.add(idx)
        node = dag.nodes[idx]
        if node["type"] in ("add", "multiply"):
            pending.extend(node["children"])
        elif node["type"] == "power":
            pending.append(node["base"])
            if node["exponent"] < 0:
                g = fragment(dag, node["base"])
                seen.setdefault(g.digest, g.record)
    return [seen[k] for k in sorted(seen)]
