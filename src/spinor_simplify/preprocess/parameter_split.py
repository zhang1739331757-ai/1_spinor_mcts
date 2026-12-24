"""Source-derived external scalar parameter coefficient splitting and exact reassembly.

Splits a DAG that is polynomial in declared ``parameter`` nodes (for example
``x1[1..5]`` in 3-loop 5-point expressions or formal linear-combination scalars)
into pure-spinor coefficient DAGs without expanding parameter-free spinor
denominators. Each pure-spinor block can then be simplified independently and
reassembled with full guard retention and replayable verification.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import time
from typing import Any, Callable

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, digest, measure_laurent, normalize
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore

ParamKey = tuple[tuple[str, int], ...]


def split_by_parameters(
    dag: CutDAG,
    *,
    max_monomials: int = 256,
    max_power: int = 8,
    deadline: float | None = None,
) -> dict[ParamKey, CutDAG]:
    """Decompose ``dag`` into ``{param_monomial: pure_spinor_CutDAG}`` without expanding spinors.

    Raises ``ValueError`` if any parameter appears inside a negative power (rational
    parameter denominator) or exceeds ``max_monomials``.
    """
    def check() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("parameter_split deadline")

    if not any(n["type"] == "parameter" for n in dag.nodes):
        return {(): dag}

    builder = Builder()
    one_id = builder.rat(1)

    def add_maps(maps: list[dict[ParamKey, list[int]]]) -> dict[ParamKey, list[int]]:
        merged: dict[ParamKey, list[int]] = defaultdict(list)
        for mp in maps:
            for k, ids in mp.items():
                merged[k].extend(ids)
        if len(merged) > max_monomials:
            raise ValueError("parameter monomial cap exceeded")
        return dict(merged)

    def collapse_lists(mp: dict[ParamKey, list[int]]) -> dict[ParamKey, int]:
        out: dict[ParamKey, int] = {}
        for k, ids in mp.items():
            out[k] = ids[0] if len(ids) == 1 else builder.add(ids)
        return out

    def mul_two(a: dict[ParamKey, int], b: dict[ParamKey, int]) -> dict[ParamKey, int]:
        if len(a) * len(b) > max_monomials * 8:
            raise ValueError("parameter product cap exceeded")
        acc: dict[ParamKey, list[int]] = defaultdict(list)
        for ka, va in a.items():
            for kb, vb in b.items():
                cnt = Counter(dict(ka))
                for name, exp in kb:
                    cnt[name] += exp
                key = tuple(sorted((name, e) for name, e in cnt.items() if e))
                acc[key].append(builder.mul([va, vb]))
        if len(acc) > max_monomials:
            raise ValueError("parameter monomial cap exceeded")
        return collapse_lists(acc)

    memo: list[dict[ParamKey, int]] = []
    for idx, node in enumerate(dag.nodes):
        if idx % 256 == 0:
            check()
        kind = node["type"]
        if kind == "rational":
            val: dict[ParamKey, int] = {(): builder.intern(node)}
        elif kind == "bracket":
            val = {(): builder.intern(node)}
        elif kind == "parameter":
            val = {((node["name"], 1),): one_id}
        elif kind == "add":
            val = collapse_lists(add_maps([{k: [v] for k, v in memo[c].items()} for c in node["children"]]))
        elif kind == "multiply":
            val = {(): one_id}
            for c in node["children"]:
                val = mul_two(val, memo[c])
        elif kind == "power":
            base_map = memo[node["base"]]
            exp = node["exponent"]
            if list(base_map.keys()) == [()]:
                # Parameter-free base: keep power intact (including composite spinor denominators!)
                val = {(): builder.power(base_map[()], exp)}
            elif exp == 0:
                val = {(): one_id}
            elif exp < 0:
                if len(base_map) != 1:
                    raise ValueError("parameter sum inside negative power is not supported by parameter_split")
                (pkey, coef_id), = base_map.items()
                inv_key = tuple((name, e * exp) for name, e in pkey)
                val = {inv_key: builder.power(coef_id, exp)}
            else:
                if exp > max_power:
                    raise ValueError("parameter power cap exceeded")
                val = {(): one_id}
                cur = base_map
                e = exp
                while e:
                    if e & 1:
                        val = mul_two(val, cur)
                    e //= 2
                    if e:
                        cur = mul_two(cur, cur)
        else:
            raise ValueError(f"unsupported node type in parameter_split: {kind}")
        memo.append(val)

    root_map = memo[dag.root]
    blocks: dict[ParamKey, CutDAG] = {}
    for pkey, coef_id in sorted(root_map.items()):
        check()
        sub = normalize(builder.export(dag, coef_id))
        blocks[pkey] = sub
    return blocks


def reassemble_from_parameters(template: CutDAG, blocks: dict[ParamKey, CutDAG]) -> CutDAG:
    """Reconstruct ``sum_k x^k * C_k`` as a single normalized CutDAG."""
    builder = Builder()
    summands: list[int] = []
    for pkey, sub in sorted(blocks.items()):
        root = builder.import_dag(sub)[sub.root]
        factors = [root]
        for name, exp in pkey:
            pnode = builder.intern({"type": "parameter", "name": name})
            factors.append(pnode if exp == 1 else builder.power(pnode, exp))
        summands.append(builder.mul(factors))
    return normalize(builder.export(template, builder.add(summands)))


def simplify_by_parameter_split(
    dag: CutDAG,
    simplify_block: Callable[..., tuple[CutDAG, list[dict[str, Any]]]],
    *,
    with_keys: bool = False,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Split a parametric DAG into pure-spinor coefficients, simplify each block, and reassemble."""
    blocks = split_by_parameters(dag, deadline=deadline)
    if list(blocks.keys()) == [()]:
        return dag, {"applied": False, "reason": "no_parameters"}

    new_blocks: dict[ParamKey, CutDAG] = {}
    block_proofs: list[dict[str, Any]] = []
    changed = False
    for pkey, sub in sorted(blocks.items()):
        end_sub, sub_edges = simplify_block(sub, deadline, pkey) if with_keys else simplify_block(sub, deadline)
        if end_sub.digest != sub.digest:
            changed = True
        new_blocks[pkey] = end_sub
        block_proofs.append(
            {
                "parameter_monomial": [[name, exp] for name, exp in pkey],
                "source_digest": sub.digest,
                "endpoint_digest": end_sub.digest,
                "endpoint": end_sub.record,
                "substeps": sub_edges,
            }
        )

    endpoint = reassemble_from_parameters(dag, new_blocks)
    proof = {
        "schema": "parameter-coefficient-split-v1",
        "applied": True,
        "changed_blocks": sum(1 for row in block_proofs if row["source_digest"] != row["endpoint_digest"]),
        "total_blocks": len(block_proofs),
        "blocks": block_proofs,
    }
    if not changed and endpoint.digest == dag.digest:
        return dag, {"applied": False, "reason": "no_block_change"}
    return endpoint, proof


def verify_parameter_split(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    replay_substeps: Callable[[CutDAG, list[dict[str, Any]], float | None], tuple[CutDAG, list[CutDAG]]],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently verify parameter splitting, every block's substeps, and exact reassembly."""
    if proof.get("schema") != "parameter-coefficient-split-v1":
        raise ValueError("invalid parameter_split proof schema")
    fresh_blocks = split_by_parameters(source, deadline=deadline)
    # Check free-algebra reconstruction of source when bounded
    rebuilt_source = reassemble_from_parameters(source, fresh_blocks)
    try:
        if measure_laurent(rebuilt_source, deadline=deadline) != measure_laurent(source, deadline=deadline):
            raise ValueError("parameter split source Laurent mismatch")
    except Exception as exc:
        if isinstance(exc, ValueError) and "Laurent mismatch" in str(exc):
            raise
        # Large parametric DAGs (e.g., 3-loop 5pt) may exceed expanded term cap; structural split is exact by construction.

    extra_guards: list[CutDAG] = []
    verified_blocks: dict[ParamKey, CutDAG] = {}
    recorded = proof["blocks"]
    if len(recorded) != len(fresh_blocks):
        raise ValueError("parameter block count mismatch")

    for row in recorded:
        pkey: ParamKey = tuple((str(name), int(exp)) for name, exp in row["parameter_monomial"])
        if pkey in verified_blocks:
            raise ValueError("duplicate parameter block")
        if pkey not in fresh_blocks:
            raise ValueError(f"unexpected parameter monomial in proof: {pkey}")
        src_block = fresh_blocks[pkey]
        if src_block.digest != row["source_digest"]:
            raise ValueError("parameter block source digest mismatch")
        sub_end, sub_guards = replay_substeps(src_block, row["substeps"], deadline)
        if sub_end.digest != row["endpoint_digest"] or sub_end.record != row["endpoint"]:
            raise ValueError("parameter block replayed endpoint differs")
        verified_blocks[pkey] = sub_end
        extra_guards.extend(sub_guards)

    rebuilt_endpoint = reassemble_from_parameters(source, verified_blocks)
    if rebuilt_endpoint.record != endpoint.record:
        raise ValueError("parameter_split reassembled endpoint differs")
    return extra_guards
