"""Source-derived little-group homogeneity sector splitting and exact reassembly.

Under independent per-leg little-group rescaling ``lambda_i -> t_i lambda_i``,
``tilde_lambda_i -> t_i^{-1} tilde_lambda_i``, every angle bracket ``<i j>`` has
weight +1 on legs ``i`` and ``j`` while every square bracket ``[i j]`` has weight
-1 on ``i`` and ``j``.  Composite denominators such as ``s_{123}`` are homogeneous
of weight 0 on all legs.

When an unknown expression is a linear combination of distinct helicity sectors
(e.g., an MHV sector plus an NMHV sector), grouping by exact weight vector
separates the sectors purely algebraically — with zero process or helicity tags.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import time
from typing import Any, Callable

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, fragment, measure_laurent, normalize
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore

WeightVector = tuple[int, ...]


def _composite_weights(
    dag: CutDAG,
    label_index: dict[str, int],
    deadline: float | None = None,
) -> dict[str, tuple[CutDAG, Fraction, WeightVector]]:
    """Compute exact little-group weight vectors for normalized composite denominators."""
    n = len(label_index)
    composite: dict[str, tuple[CutDAG, Fraction, WeightVector]] = {}
    for node in dag.nodes:
        if node["type"] != "power" or node["exponent"] >= 0:
            continue
        base = fragment(dag, node["base"])
        terms = measure_laurent(base, deadline=deadline)
        if len(terms) <= 1:
            continue
        content = next(v for _, v in sorted(terms.items()))
        key = [(k, str(v / content)) for k, v in sorted(terms.items())]
        token = "inverse-base:" + hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        if token in composite:
            continue
        # Verify homogeneity across every term of the composite denominator
        sector_w: WeightVector | None = None
        for monomial in terms:
            w = [0] * n
            for sym, exp in monomial:
                if not sym.startswith("["):
                    raise ValueError("nested/non-bracket symbol inside composite denominator")
                kind, a, b = json.loads(sym)
                delta = exp if kind == "a" else -exp
                w[label_index[a]] += delta
                w[label_index[b]] += delta
            wt = tuple(w)
            if sector_w is None:
                sector_w = wt
            elif sector_w != wt:
                raise ValueError("inhomogeneous composite denominator cannot be little-group split")
        assert sector_w is not None
        composite[token] = (base, content, sector_w)
    return composite


def split_by_little_group(
    dag: CutDAG,
    *,
    deadline: float | None = None,
) -> dict[WeightVector, CutDAG]:
    """Partition a bracket-only CutDAG into exact little-group weight sectors."""
    if any(n["type"] == "parameter" for n in dag.nodes):
        raise ValueError("little_group_split requires parameter-free bracket DAGs; run parameter_split first")
    labels = list(dag.record["labels"])
    label_index = {lbl: idx for idx, lbl in enumerate(labels)}
    n = len(labels)
    composite = _composite_weights(dag, label_index, deadline=deadline)
    terms = measure_laurent(dag, deadline=deadline)

    sectors_terms: dict[WeightVector, list[tuple[tuple[tuple[str, int], ...], Fraction]]] = defaultdict(list)
    for monomial, coeff in terms.items():
        w = [0] * n
        for sym, exp in monomial:
            if sym in composite:
                cw = composite[sym][2]
                for i in range(n):
                    w[i] += exp * cw[i]
            elif sym.startswith("["):
                kind, a, b = json.loads(sym)
                delta = exp if kind == "a" else -exp
                w[label_index[a]] += delta
                w[label_index[b]] += delta
            else:
                raise ValueError(f"unsupported symbol in little_group_split: {sym}")
        sectors_terms[tuple(w)].append((monomial, coeff))

    if len(sectors_terms) <= 1:
        only_key = next(iter(sectors_terms), (0,) * n)
        return {only_key: dag}

    sectors: dict[WeightVector, CutDAG] = {}
    for wvec, items in sorted(sectors_terms.items()):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("little_group_split deadline")
        builder = Builder()
        den_ids: dict[str, int] = {}
        for token, (base, content, _) in composite.items():
            root = builder.import_dag(base)[base.root]
            den_ids[token] = builder.mul([builder.rat(1 / content), root])
        summands: list[int] = []
        for monomial, coeff in items:
            factors = [builder.rat(coeff)]
            for sym, exp in monomial:
                if sym in den_ids:
                    factors.append(builder.power(den_ids[sym], exp))
                else:
                    kind, a, b = json.loads(sym)
                    bnode = builder.intern({"type": "bracket", "kind": kind, "labels": [a, b]})
                    factors.append(bnode if exp == 1 else builder.power(bnode, exp))
            summands.append(builder.mul(factors))
        sectors[wvec] = normalize(builder.export(dag, builder.add(summands)))
    return sectors


def reassemble_sectors(template: CutDAG, sectors: dict[WeightVector, CutDAG]) -> CutDAG:
    """Reassemble simplified little-group sectors by summation."""
    builder = Builder()
    parts = [builder.import_dag(sub)[sub.root] for _, sub in sorted(sectors.items())]
    return normalize(builder.export(template, builder.add(parts)))


def simplify_by_little_group(
    dag: CutDAG,
    simplify_sector: Callable[[CutDAG, float | None], tuple[CutDAG, list[dict[str, Any]]]],
    *,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Split an unknown bracket DAG into little-group sectors, simplify each, and reassemble."""
    sectors = split_by_little_group(dag, deadline=deadline)
    if len(sectors) <= 1:
        return dag, {"applied": False, "reason": "single_little_group_sector"}

    new_sectors: dict[WeightVector, CutDAG] = {}
    sector_proofs: list[dict[str, Any]] = []
    changed = False
    for wvec, sub in sorted(sectors.items()):
        end_sub, sub_edges = simplify_sector(sub, deadline)
        if end_sub.digest != sub.digest:
            changed = True
        new_sectors[wvec] = end_sub
        sector_proofs.append(
            {
                "weights": list(wvec),
                "source_digest": sub.digest,
                "endpoint_digest": end_sub.digest,
                "endpoint": end_sub.record,
                "substeps": sub_edges,
            }
        )

    endpoint = reassemble_sectors(dag, new_sectors)
    if not changed and endpoint.digest == dag.digest:
        return dag, {"applied": False, "reason": "no_sector_change"}
    proof = {
        "schema": "little-group-sector-split-v1",
        "applied": True,
        "sector_count": len(sector_proofs),
        "changed_sectors": sum(1 for row in sector_proofs if row["source_digest"] != row["endpoint_digest"]),
        "sectors": sector_proofs,
    }
    return endpoint, proof


def verify_little_group_split(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    replay_substeps: Callable[[CutDAG, list[dict[str, Any]], float | None], tuple[CutDAG, list[CutDAG]]],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently verify little-group splitting, each sector's substeps, and reassembly."""
    if proof.get("schema") != "little-group-sector-split-v1":
        raise ValueError("invalid little_group_split proof schema")
    fresh_sectors = split_by_little_group(source, deadline=deadline)
    rebuilt_source = reassemble_sectors(source, fresh_sectors)
    if measure_laurent(rebuilt_source, deadline=deadline) != measure_laurent(source, deadline=deadline):
        raise ValueError("little_group_split source Laurent mismatch")

    recorded = proof["sectors"]
    if len(recorded) != len(fresh_sectors):
        raise ValueError("little_group sector count mismatch")

    extra_guards: list[CutDAG] = []
    verified: dict[WeightVector, CutDAG] = {}
    for row in recorded:
        wvec: WeightVector = tuple(int(x) for x in row["weights"])
        if wvec not in fresh_sectors:
            raise ValueError(f"unexpected little-group sector weights: {wvec}")
        src_sector = fresh_sectors[wvec]
        if src_sector.digest != row["source_digest"]:
            raise ValueError("little-group sector source digest mismatch")
        sub_end, sub_guards = replay_substeps(src_sector, row["substeps"], deadline)
        if sub_end.digest != row["endpoint_digest"] or sub_end.record != row["endpoint"]:
            raise ValueError("little-group sector replayed endpoint differs")
        verified[wvec] = sub_end
        extra_guards.extend(sub_guards)

    rebuilt_endpoint = reassemble_sectors(source, verified)
    if rebuilt_endpoint.record != endpoint.record:
        raise ValueError("little_group_split reassembled endpoint differs")
    return extra_guards
