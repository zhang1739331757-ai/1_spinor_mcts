"""Independent symbolic path replay covering every preprocessing, direct, and MCTS action step."""
from __future__ import annotations

import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, digest
from spinor_simplify.direct.exact_chart import verify_exact_chart
from spinor_simplify.direct.mandelstam import verify_mandelstam_step
from spinor_simplify.direct.pole_groups import verify_generic_closure_step, verify_pole_group_step
from spinor_simplify.preprocess.grouped_contraction import verify_grouped_step
from spinor_simplify.preprocess.infinity_elimination import verify_infinity_elimination
from spinor_simplify.preprocess.little_group_split import verify_little_group_split
from spinor_simplify.preprocess.loop_topology import verify_loop_factor_step
from spinor_simplify.preprocess.parameter_split import verify_parameter_split
from spinor_simplify.preprocess.ring_factor import verify_ring_factor_step
from spinor_simplify.core.kernel.core import apply, independent_step  # type: ignore
from spinor_simplify.core.kernel import legacy_algebra  # type: ignore


def replay_edges(
    source: CutDAG,
    edges: list[dict[str, Any]],
    *,
    deadline: float | None = None,
) -> tuple[CutDAG, list[CutDAG], list[CutDAG], list[tuple[CutDAG, Any, Any]]]:
    """Independently replay a sequence of simplification edges starting from ``source``.

    Returns ``(final_dag, visited_dags, extra_guards, projective_domains)``.
    Raises ``ValueError`` or ``TimeoutError`` on any mismatch or broken proof.
    """
    current = source
    visited: list[CutDAG] = [current]
    extra_guards: list[CutDAG] = []
    projective_domains: list[tuple[CutDAG, Any, Any]] = []

    def sub_replay(sub_source: CutDAG, sub_edges: list[dict[str, Any]], sub_deadline: float | None):
        sub_end, sub_visited, sub_guards, sub_domains = replay_edges(sub_source, sub_edges, deadline=sub_deadline)
        if sub_source.constraints == source.constraints:
            visited.extend(sub_visited)
        else:
            # The loop verifier re-derives and checks the projected relation.
            # Lift local carriers by label, WITHOUT normalizing away any pole.
            if method != "loop_topology" or sub_domains:
                raise ValueError("unverified local constraint transport")
            for local in sub_visited:
                visited.append(CutDAG(dict(source.record, nodes=local.nodes, root=local.root)))
        projective_domains.extend(sub_domains)
        return sub_end, sub_guards

    for step in edges:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("path replay deadline exceeded")
        if step["source"] != current.digest:
            raise ValueError(f"broken source chain: expected {current.digest}, got {step['source']}")
        endpoint = CutDAG(step["endpoint"])
        if current.constraints != endpoint.constraints:
            raise ValueError("constraint drift across simplification step")

        kind = step.get("kind")
        method = step.get("method")

        if kind == "zero_region":
            from spinor_simplify.search.zero_region import verify_regions
            if set(step) != {"kind", "source", "endpoint", "proof"}:
                raise ValueError("unexpected Zero region step fields")
            gates = verify_regions(current, endpoint, step["proof"], sub_replay, deadline)
            extra_guards.extend(gates)
        elif kind == "action":
            action = step["action"]
            if action.get("kind") == "zero_batch":
                from spinor_simplify.search import zero_batch
                if set(step) != {"kind", "action", "source", "endpoint", "proof"}:
                    raise ValueError("unexpected batch step fields")
                certificate = zero_batch.proof(current, action, endpoint)
                if digest(certificate) != digest(step["proof"]):
                    raise ValueError("batch proof mismatch")
                extra_guards.extend(zero_batch.pivot_guards(current, certificate))
            else:
                if "native" in action:
                    if set(action) != {"node", "native"}:
                        raise ValueError("unexpected action fields")
                    native = action["native"]
                    if native[0] == "schouten.isolate":
                        # The pivot can disappear entirely in the normalized child.
                        from spinor_mcts.dataio.cut_structure import Builder
                        builder = Builder()
                        pivot = builder.intern(dict(type="bracket", kind=native[1][1],
                                                    labels=[current.record["labels"][i-1] for i in native[2]]))
                        extra_guards.append(builder.export(current, pivot))
                replayed = apply(current, action)
                if replayed.digest != endpoint.digest:
                    raise ValueError("search action endpoint digest mismatch")
                if independent_step(current, step["action"], endpoint) != step["proof"]:
                    raise ValueError("search action independent proof mismatch")
        elif method == "sparse_zero":
            from spinor_simplify.preprocess.sparse_zero import verify_step
            extra_guards.extend(verify_step(current, endpoint, step["proof"], deadline=deadline))
        elif method in ("sparse_delayed", "sparse_refine"):
            from spinor_simplify.direct.sparse_bridge import verify_sparse
            extra_guards.extend(verify_sparse(current, endpoint, step, deadline=deadline))
        elif method == "exact_chart":
            gates = verify_exact_chart(current, endpoint, step["proof"], deadline=deadline)
            extra_guards.extend(gates)
        elif method == "general_chart":
            evidence = legacy_algebra.verify(
                current,
                endpoint,
                step.get("guards", []),
                step["proof"],
                deadline=deadline or (time.monotonic() + 60.0),
            )
            extra_guards.extend(CutDAG(g) for g in evidence["retained_guards"])
            projective_domains.extend(
                (CutDAG(x["source"]), x["chart"], x["point"]) for x in evidence["projective_domain_sources"]
            )
        elif method in ("schouten", "momentum"):
            verify_grouped_step(current, endpoint, method, step["proof"], deadline=deadline)
        elif method == "parameter_split":
            gates = verify_parameter_split(current, endpoint, step["proof"], sub_replay, deadline=deadline)
            extra_guards.extend(gates)
        elif method == "little_group_split":
            gates = verify_little_group_split(current, endpoint, step["proof"], sub_replay, deadline=deadline)
            extra_guards.extend(gates)
        elif method == "loop_topology":
            gates = verify_loop_factor_step(current, endpoint, step["proof"], sub_replay, deadline=deadline)
            extra_guards.extend(gates)
        elif method == "ring_factor":
            verify_ring_factor_step(current, endpoint, step["proof"], deadline=deadline)
        elif method == "pole_groups":
            gates = verify_pole_group_step(current, endpoint, step["proof"], sub_replay, deadline=deadline)
            extra_guards.extend(gates)
        elif method == "macro_pole":
            from spinor_simplify.search.macro_pole import verify_macro_pole_step

            gates = verify_macro_pole_step(current, endpoint, step["proof"], sub_replay, deadline=deadline)
            extra_guards.extend(gates)
        elif method == "generic_closure":
            intermediates, gates = verify_generic_closure_step(current, endpoint, step["proof"], deadline=deadline)
            visited.extend(intermediates)
            extra_guards.extend(gates)
        elif method == "mandelstam":
            gates = verify_mandelstam_step(current, endpoint, step["proof"], deadline=deadline)
            extra_guards.extend(gates)
        elif method == "infinity_elimination":
            intermediates, gates = verify_infinity_elimination(current, endpoint, step["proof"], deadline=deadline)
            visited.extend(intermediates)
            extra_guards.extend(gates)
        else:
            raise ValueError(f"unsupported step kind/method during replay: kind={kind!r}, method={method!r}")

        visited.append(endpoint)
        current = endpoint

    return current, visited, extra_guards, projective_domains
