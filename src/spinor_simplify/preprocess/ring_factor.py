"""Source-only distributivity factoring with deterministic trace replay.

Applies purely algebraic common-factor extraction across additive DAG nodes
without expanding other nodes or altering the free-algebra meaning.  Works on
both pure-spinor and parametric multi-relation DAGs (such as 3-loop 5-point
``list`` expressions) and emits a compact trace replayed independently by
``verify_ring_factor_step``.
"""
from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, cost
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore


def pull_factors(
    source: CutDAG,
    *,
    trace: dict[str, int] | None = None,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, int]]:
    """Factor additive nodes by distributivity without expanding other nodes.

    When ``trace`` is ``None``, greedily selects the factor in each additive
    node that maximizes ``(occurrences - 1) * subtree_size``.  When ``trace``
    is supplied (during verification), strictly replays those exact factor IDs
    and raises ``ValueError`` on any mismatch.
    """
    work = Builder()
    mapped: list[int] = []
    sizes: dict[int, int] = {}
    retained: dict[str, int] = {}

    def size(idx: int) -> int:
        if idx not in sizes:
            node = work.nodes[idx]
            children = node.get("children", [node["base"]] if node["type"] == "power" else [])
            sizes[idx] = 1 + sum(size(c) for c in children)
        return sizes[idx]

    def factors(term: int) -> list[int]:
        node = work.nodes[term]
        return list(node["children"]) if node["type"] == "multiply" else [term]

    for index, node in enumerate(source.nodes):
        if index % 128 == 0 and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("ring_factor deadline")
        kind = node["type"]
        if kind == "add":
            combined = work.add(mapped[j] for j in node["children"])
            current = work.nodes[combined]
            choice: int | None = None
            if current["type"] == "add":
                incidence: dict[int, list[int]] = defaultdict(list)
                for term in current["children"]:
                    for factor_id in set(factors(term)):
                        if work.nodes[factor_id]["type"] != "rational":
                            incidence[factor_id].append(term)
                if trace is None:
                    options = [
                        ((len(terms) - 1) * size(fid), fid)
                        for fid, terms in incidence.items()
                        if len(terms) > 1
                    ]
                    if options:
                        _, choice = max(options)
                else:
                    choice = trace.get(str(index))
                if choice is not None:
                    terms = incidence.get(choice, [])
                    if len(terms) < 2:
                        raise ValueError(f"ring_factor occurrence missing at node {index}")
                    residual: list[int] = []
                    term_set = set(terms)
                    for term in terms:
                        items = factors(term)
                        items.remove(choice)
                        residual.append(work.mul(items))
                    rest = [j for j in current["children"] if j not in term_set]
                    combined = work.add([*rest, work.mul([choice, work.add(residual)])])
                    retained[str(index)] = choice
            value = combined
        elif kind == "multiply":
            value = work.mul(mapped[j] for j in node["children"])
        elif kind == "power":
            value = work.power(mapped[node["base"]], node["exponent"])
        elif kind == "bracket":
            a, b = node["labels"]
            if a == b:
                value = work.zero
            else:
                value = work.intern({**node, "labels": sorted([a, b])})
                if a > b:
                    value = work.mul([work.rat(-1), value])
        else:
            value = work.intern(dict(node))
        mapped.append(value)

    if trace is not None and retained != trace:
        raise ValueError("ring_factor replay trace mismatch")
    return work.export(source, mapped[source.root]), retained


def ring_factor_loop(
    source: CutDAG,
    *,
    max_rounds: int = 6,
    deadline: float | None = None,
) -> tuple[CutDAG, list[dict[str, Any]]]:
    """Iteratively apply ``pull_factors`` while DAG structural cost ``C`` strictly drops."""
    current = source
    edges: list[dict[str, Any]] = []
    for _ in range(max_rounds):
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            candidate, trace = pull_factors(current, deadline=deadline)
        except TimeoutError:
            break
        if not trace or cost(candidate) >= cost(current):
            break
        edges.append(
            {
                "kind": "preprocess",
                "method": "ring_factor",
                "source": current.digest,
                "endpoint": candidate.record,
                "proof": {
                    "schema": "ring-factor-distributivity-v1",
                    "trace": trace,
                },
            }
        )
        current = candidate
    return current, edges


def verify_ring_factor_step(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    *,
    deadline: float | None = None,
) -> None:
    """Independently replay a ``ring_factor`` distributivity step."""
    if proof.get("schema") != "ring-factor-distributivity-v1":
        raise ValueError("invalid ring_factor proof schema")
    trace = proof.get("trace")
    if not isinstance(trace, dict):
        raise ValueError("ring_factor proof missing trace")
    replayed, _ = pull_factors(source, trace=trace, deadline=deadline)
    if replayed.record != endpoint.record:
        raise ValueError("ring_factor replayed endpoint differs")
