"""Compliant source-derived loop/cut factor separation, local projection, and exact reassembly.

Unlike retired answer-generating cut routes, this module NEVER invents or
assumes an on-shell tree formula for any vertex.  It inspects ONLY the actual
algebraic factors already present in ``source_dag`` together with either:
  1. an explicit declared incidence ``topology`` (vertices, external_legs, internal_edges), or
  2. vertex leg sets derived directly from multi-row momentum-conservation ``relations``.

Factors whose label support lies strictly within a single vertex relation are
projected onto that local single-row constraint, simplified by generic forward
algebraic methods, lifted back to the global constraint system, and reassembled
with all original and local pivot guards preserved.
"""
from __future__ import annotations

from fractions import Fraction
import time
from typing import Any, Callable

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, digest, fragment, normalize
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore


def _support_labels(dag: CutDAG) -> set[str]:
    return {lbl for n in dag.nodes for lbl in n.get("labels", ())}


def derive_vertex_incidence(
    dag: CutDAG,
    topology: dict[str, Any] | None = None,
) -> dict[str, tuple[set[str], list[int] | None]]:
    """Build ``{vertex_id: (leg_set, matching_relation_row_indices)}`` purely from input declarations."""
    labels = list(dag.record["labels"])
    rows = dag.record["relations"]

    row_supports: list[tuple[int, set[str]]] = []
    for ridx, row in enumerate(rows):
        supp = {lbl for lbl, q in zip(labels, row) if Fraction(q) != 0}
        if supp:
            row_supports.append((ridx, supp))

    if topology is not None:
        incidence: dict[str, set[str]] = {v: set() for v in topology["vertices"]}
        for lbl, v in topology["external_legs"]:
            incidence[v].add(lbl)
        for lbl, left, right in topology["internal_edges"]:
            incidence[left].add(lbl)
            incidence[right].add(lbl)
        out: dict[str, tuple[set[str], list[int] | None]] = {}
        for v, legs in incidence.items():
            matched_rows = [ridx for ridx, supp in row_supports if supp <= legs]
            out[v] = (legs, matched_rows or None)
        return out

    # Auto-derive vertex incidence from declared multi-row momentum conservation
    if len(row_supports) < 2:
        return {}
    return {f"relation-{ridx}": (supp, [ridx]) for ridx, supp in row_supports}


def project_to_local_relation(global_dag: CutDAG, factor_dag: CutDAG, row_index: int) -> tuple[CutDAG, list[str]]:
    """Project a single-vertex factor DAG onto its local single-row momentum relation."""
    g_labels = list(global_dag.record["labels"])
    g_row = global_dag.record["relations"][row_index]
    local_indices = [i for i, q in enumerate(g_row) if Fraction(q) != 0]
    local_labels = [g_labels[i] for i in local_indices]
    local_row = [g_row[i] for i in local_indices]

    local_set = set(local_labels)
    if not (_support_labels(factor_dag) <= local_set):
        raise ValueError("factor support exceeds projected vertex relation")

    template = CutDAG(
        {
            "schema": "spinor-factor-dag-v1",
            "labels": local_labels,
            "relations": [local_row],
            "references": [r for r in global_dag.record.get("references", []) if r in local_set],
            "nodes": [{"type": "rational", "numerator": "0", "denominator": "1"}],
            "root": 0,
        }
    )
    builder = Builder()
    mapping = builder.import_dag(factor_dag)
    return normalize(builder.export(template, mapping[factor_dag.root])), local_labels


def lift_from_local_relation(global_template: CutDAG, local_dag: CutDAG) -> CutDAG:
    """Lift a local single-relation DAG back into the global multi-relation CutDAG constraint system."""
    builder = Builder()
    mapping = builder.import_dag(local_dag)
    return normalize(builder.export(global_template, mapping[local_dag.root]))


def separate_loop_factors(
    source: CutDAG,
    *,
    topology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Partition existing multiplicative factors in each top-level summand by unique vertex ownership."""
    vertices = derive_vertex_incidence(source, topology=topology)
    if not vertices:
        return {"applicable": False, "reason": "no_multi_vertex_structure", "terms": [], "regions": []}

    root_node = source.nodes[source.root]
    whole_supp = _support_labels(source)
    whole_owners = [v for v, (legs, _) in vertices.items() if whole_supp and whole_supp <= legs]
    summands = root_node["children"] if root_node["type"] == "add" and len(whole_owners) != 1 else [source.root]

    regions: list[dict[str, Any]] = []
    terms: list[dict[str, Any]] = []
    for term_id, node_id in enumerate(summands):
        node = source.nodes[node_id]
        factors = node["children"] if node["type"] == "multiply" else [node_id]
        buckets: dict[str | None, list[int]] = {}
        unassigned: list[dict[str, Any]] = []
        for pos, fid in enumerate(factors):
            local = fragment(source, fid)
            supp = _support_labels(local)
            matches = [v for v, (legs, _) in vertices.items() if supp and supp <= legs]
            owner = matches[0] if len(matches) == 1 else None
            buckets.setdefault(owner, []).append(fid)
            if owner is None:
                unassigned.append(
                    {
                        "position": pos,
                        "support": sorted(supp),
                        "possible_vertices": matches,
                        "reason": "ambiguous_or_cross_boundary" if supp else "scalar_coefficient",
                    }
                )
        term_region_ids: list[str] = []
        for owner, fids in sorted(buckets.items(), key=lambda kv: (kv[0] is None, kv[0] or "")):
            b = Builder()
            mapping = b.import_dag(source)
            reg_dag = normalize(b.export(source, b.mul(mapping[i] for i in fids)))
            reg_id = f"term-{term_id}-region-{len(term_region_ids)}"
            term_region_ids.append(reg_id)
            row_indices = vertices[owner][1] if owner is not None else None
            regions.append(
                {
                    "id": reg_id,
                    "vertex": owner,
                    "role": "vertex_local_algebraic_factor" if owner is not None else "residual_coefficient",
                    "local_relation_index": row_indices[0] if (row_indices and len(row_indices) == 1) else None,
                    "support": sorted(_support_labels(reg_dag)),
                    "expression": reg_dag.record,
                    "digest": reg_dag.digest,
                    "physical_tree_certified": False,
                }
            )
        terms.append({"term_id": term_id, "regions": term_region_ids, "unassigned": unassigned})

    return {
        "schema": "source-derived-loop-factor-plan-v1",
        "applicable": True,
        "source_digest": source.digest,
        "vertices": {v: sorted(legs) for v, (legs, _) in vertices.items()},
        "regions": regions,
        "terms": terms,
    }


def simplify_loop_factors(
    source: CutDAG,
    simplify_local: Callable[[CutDAG, float | None], tuple[CutDAG, list[dict[str, Any]]]],
    *,
    topology: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Separate vertex-local factors, simplify each locally on its single relation, and reassemble."""
    plan = separate_loop_factors(source, topology=topology)
    if not plan["applicable"]:
        return source, {"applied": False, "reason": plan["reason"]}

    region_map = {r["id"]: r for r in plan["regions"]}
    replacements: dict[str, CutDAG] = {}
    region_proofs: list[dict[str, Any]] = []
    changed = False

    for reg in plan["regions"]:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("loop_topology deadline")
        reg_dag = CutDAG(reg["expression"])
        ridx = reg["local_relation_index"]
        if (
            reg["role"] == "vertex_local_algebraic_factor"
            and ridx is not None
            and not any(n["type"] == "parameter" for n in reg_dag.nodes)
        ):
            local_dag, local_labels = project_to_local_relation(source, reg_dag, ridx)
            if 4 <= len(local_labels) <= 8:
                local_end, sub_edges = simplify_local(local_dag, deadline)
                lifted = lift_from_local_relation(source, local_end)
                if lifted.digest != reg_dag.digest and sub_edges:
                    changed = True
                    replacements[reg["id"]] = lifted
                    region_proofs.append(
                        {
                            "region_id": reg["id"],
                            "vertex": reg["vertex"],
                            "local_relation_index": ridx,
                            "local_source_digest": local_dag.digest,
                            "local_endpoint_digest": local_end.digest,
                            "local_endpoint": local_end.record,
                            "substeps": sub_edges,
                        }
                    )
                    continue
        replacements[reg["id"]] = reg_dag

    if not changed:
        return source, {"applied": False, "reason": "no_local_region_gain", "regions_inspected": len(plan["regions"])}

    builder = Builder()
    term_ids: list[int] = []
    for term in plan["terms"]:
        fids = [builder.import_dag(replacements[rid])[replacements[rid].root] for rid in term["regions"]]
        term_ids.append(builder.mul(fids))
    endpoint = normalize(builder.export(source, builder.add(term_ids)))

    proof = {
        "schema": "loop-factor-local-simplification-v1",
        "applied": True,
        "topology": topology,
        "regions_total": len(region_map),
        "regions_simplified": len(region_proofs),
        "region_proofs": region_proofs,
    }
    return endpoint, proof


def verify_loop_factor_step(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    replay_substeps: Callable[[CutDAG, list[dict[str, Any]], float | None], tuple[CutDAG, list[CutDAG]]],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently replay loop factor separation, every local projection/simplification, and lifted reassembly."""
    if proof.get("schema") != "loop-factor-local-simplification-v1":
        raise ValueError("invalid loop_topology proof schema")
    plan = separate_loop_factors(source, topology=proof.get("topology"))
    if not plan["applicable"]:
        raise ValueError("source is not eligible for loop factor separation")

    region_map = {r["id"]: r for r in plan["regions"]}
    proof_by_id = {row["region_id"]: row for row in proof["region_proofs"]}
    replacements: dict[str, CutDAG] = {}
    lifted_guards: list[CutDAG] = []

    for rid, reg in region_map.items():
        reg_dag = CutDAG(reg["expression"])
        if rid in proof_by_id:
            row = proof_by_id[rid]
            ridx = row["local_relation_index"]
            if ridx != reg["local_relation_index"]:
                raise ValueError("loop region relation index mismatch")
            local_dag, _ = project_to_local_relation(source, reg_dag, ridx)
            if local_dag.digest != row["local_source_digest"]:
                raise ValueError("loop local source digest mismatch")
            local_end, local_guards = replay_substeps(local_dag, row["substeps"], deadline)
            if local_end.digest != row["local_endpoint_digest"] or local_end.record != row["local_endpoint"]:
                raise ValueError("loop local replayed endpoint differs")
            replacements[rid] = lift_from_local_relation(source, local_end)
            for lg in local_guards:
                lifted_guards.append(lift_from_local_relation(source, lg))
        else:
            replacements[rid] = reg_dag

    # Verify structural reassembly of source and endpoint
    b_src = Builder()
    src_terms = [
        b_src.mul(b_src.import_dag(CutDAG(region_map[rid]["expression"]))[CutDAG(region_map[rid]["expression"]).root]
                  for rid in term["regions"])
        for term in plan["terms"]
    ]
    rebuilt_src = normalize(b_src.export(source, b_src.add(src_terms)))
    if rebuilt_src.digest != normalize(source).digest:
        from spinor_mcts.replay.controlled_algebra import verify_local  # type: ignore

        verify_local(source, rebuilt_src)

    b_end = Builder()
    end_terms = [
        b_end.mul(b_end.import_dag(replacements[rid])[replacements[rid].root] for rid in term["regions"])
        for term in plan["terms"]
    ]
    rebuilt_end = normalize(b_end.export(source, b_end.add(end_terms)))
    if rebuilt_end.record != endpoint.record:
        raise ValueError("loop factor reassembled endpoint differs")

    return lifted_guards
