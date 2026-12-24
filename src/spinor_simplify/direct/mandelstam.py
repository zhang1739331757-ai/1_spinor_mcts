"""Process-blind Mandelstam invariant recognition and exact polynomial pole reduction.

Recognizes pairwise Mandelstam products ``s_{ij} = -<i j>[i j]`` and multi-leg
channel sums ``s_S = sum_{a<b in S} s_{ab}`` directly from the input DAG's
spinor brackets and single momentum-conservation row (no process, helicity, or
amplitude template is ever consulted).

For any summand with a multi-leg Mandelstam denominator ``s_S`` (or its
complement ``s_{comp(S)}`` when all momentum weights are equal), reduces
linear/quadratic Mandelstam numerator factors modulo ``s_S`` (for example
``s_{13} + s_{14} = s_{134} - s_{34}`` and ``s_{25} + s_{26} = s_{134} - s_{56}``
on 6-point massless kinematics), canceling spurious pole powers and combining
resulting contact terms.

Every accepted transformation is independently verified on the exact two-basis
FLINT chart (``evaluate_on_chart(source - endpoint) == 0``), retaining all
chart pivot guards.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, metric_key, normalize
from spinor_simplify.direct.exact_chart import build_two_basis_chart, evaluate_on_chart
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore

Pair = tuple[str, str]


def _extract_sij_monomial(dag: CutDAG, node_id: int) -> tuple[Pair, Fraction] | None:
    """Return ``((a, b), coef)`` if ``node_id`` equals ``coef * (<a b> * [a b])``, else ``None``."""
    node = dag.nodes[node_id]
    if node["type"] != "multiply":
        return None
    coef = Fraction(1)
    angle_pair: Pair | None = None
    square_pair: Pair | None = None
    for cid in node["children"]:
        ch = dag.nodes[cid]
        kind = ch["type"]
        if kind == "rational":
            coef *= Fraction(int(ch["numerator"]), int(ch["denominator"]))
        elif kind == "bracket":
            a, b = ch["labels"]
            if a == b:
                return None
            if a > b:
                a, b = b, a
                coef = -coef
            if ch["kind"] == "a":
                if angle_pair is not None:
                    return None
                angle_pair = (a, b)
            elif ch["kind"] == "s":
                if square_pair is not None:
                    return None
                square_pair = (a, b)
        else:
            return None
    if angle_pair is None or angle_pair != square_pair or coef == 0:
        return None
    return angle_pair, coef


def _extract_linear_s_sum(dag: CutDAG, node_id: int) -> dict[Pair, Fraction] | None:
    """Parse ``node_id`` as a linear combination ``sum c_{ab} * (<a b>[a b])``."""
    node = dag.nodes[node_id]
    if node["type"] == "multiply":
        item = _extract_sij_monomial(dag, node_id)
        return {item[0]: item[1]} if item is not None else None
    if node["type"] != "add":
        return None
    acc: dict[Pair, Fraction] = {}
    for cid in node["children"]:
        item = _extract_sij_monomial(dag, cid)
        if item is None:
            return None
        pair, coef = item
        acc[pair] = acc.get(pair, Fraction(0)) + coef
    acc = {k: v for k, v in acc.items() if v != 0}
    return acc if acc else None


def _identify_channel_sum(linear: dict[Pair, Fraction]) -> tuple[frozenset[str], Fraction] | None:
    """Return ``(leg_set, common_coef)`` if ``linear`` equals ``c * sum_{a<b in S} <a b>[a b]``."""
    if len(linear) < 3:
        return None
    coefs = set(linear.values())
    if len(coefs) != 1:
        return None
    c = next(iter(coefs))
    legs = frozenset(x for pair in linear for x in pair)
    expected = {tuple(sorted(p)) for p in combinations(sorted(legs), 2)}
    if set(linear.keys()) != expected:
        return None
    return legs, c


def _build_linear_s(builder: Builder, linear: dict[Pair, Fraction]) -> int:
    if not linear:
        return builder.zero
    terms = []
    for (a, b), coef in sorted(linear.items()):
        if coef == 0:
            continue
        ba = builder.intern({"type": "bracket", "kind": "a", "labels": [a, b]})
        bs = builder.intern({"type": "bracket", "kind": "s", "labels": [a, b]})
        factors = [ba, bs] if coef == 1 else [builder.rat(coef), ba, bs]
        terms.append(builder.mul(factors))
    return builder.add(terms)


def _equal_weight_relation(dag: CutDAG) -> bool:
    rows = dag.record["relations"]
    if len(rows) != 1:
        return False
    weights = [Fraction(q) for q in rows[0]]
    return bool(weights) and len(set(weights)) == 1 and weights[0] != 0


def mandelstam_reduce(
    source: CutDAG,
    *,
    seconds: float = 15.0,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Apply exact Mandelstam channel reduction on single-relation scalar expressions."""
    if not _equal_weight_relation(source):
        raise ValueError("mandelstam reduction requires a single equal-weight momentum relation")
    labels = list(source.record["labels"])
    if not (4 <= len(labels) <= 8):
        raise ValueError("mandelstam reduction requires 4 to 8 particle labels")
    if any(n["type"] == "parameter" for n in source.nodes):
        raise ValueError("mandelstam reduction requires parameter-free DAG")

    stop = min(deadline, time.monotonic() + seconds) if deadline is not None else time.monotonic() + seconds
    all_legs = frozenset(labels)

    root_node = source.nodes[source.root]
    summand_ids = list(root_node["children"]) if root_node["type"] == "add" else [source.root]

    builder = Builder()
    imported = builder.import_dag(source)
    new_summands: list[int] = []
    reductions = 0

    for sid in summand_ids:
        if time.monotonic() >= stop:
            raise TimeoutError("mandelstam deadline")
        snode = source.nodes[sid]
        factors = list(snode["children"]) if snode["type"] == "multiply" else [sid]

        # Locate a single-power multi-leg Mandelstam channel denominator (s_S)^(-1)
        chan_idx: int | None = None
        chan_legs: frozenset[str] | None = None
        chan_coef: Fraction = Fraction(1)
        for pos, fid in enumerate(factors):
            fn = source.nodes[fid]
            if fn["type"] == "power" and fn["exponent"] == -1:
                lin = _extract_linear_s_sum(source, fn["base"])
                if lin is not None:
                    ident = _identify_channel_sum(lin)
                    if ident is not None and 3 <= len(ident[0]) <= len(labels) - 2:
                        chan_idx = pos
                        chan_legs, chan_coef = ident
                        break

        if chan_idx is None or chan_legs is None:
            new_summands.append(imported[sid])
            continue

        comp_legs = all_legs - chan_legs
        chan_pairs = {tuple(sorted(p)) for p in combinations(sorted(chan_legs), 2)}
        comp_pairs = {tuple(sorted(p)) for p in combinations(sorted(comp_legs), 2)}

        # Check linear Mandelstam numerator factors that are partial sums of chan_legs or comp_legs
        rewritten_factors: list[tuple[int, Fraction, dict[Pair, Fraction]] | int] = []
        hit_any = False
        for pos, fid in enumerate(factors):
            if pos == chan_idx:
                continue
            lin = _extract_linear_s_sum(source, fid)
            if lin is not None and len(lin) >= 2:
                # Try reducing modulo chan_legs or comp_legs:
                # If lin = q * s_S + rem with strictly fewer terms in rem than lin
                best_decomp: tuple[Fraction, dict[Pair, Fraction]] | None = None
                for target_pairs in (chan_pairs, comp_pairs):
                    if not target_pairs or not (set(lin.keys()) <= target_pairs):
                        continue
                    # Pick the most common coefficient among present pairs
                    q = Counter(lin.values()).most_common(1)[0][0]
                    rem = {p: lin.get(p, Fraction(0)) - q for p in target_pairs}
                    rem = {p: v for p, v in rem.items() if v != 0}
                    if len(rem) < len(lin):
                        best_decomp = (q / chan_coef, rem)
                        break
                if best_decomp is not None:
                    rewritten_factors.append((pos, best_decomp[0], best_decomp[1]))
                    hit_any = True
                    continue
            rewritten_factors.append(imported[fid])

        if not hit_any:
            new_summands.append(imported[sid])
            continue

        # Expand ONLY the reduced numerator factors against the single pole (s_S)^(-1)
        # Each reduced factor is (q_ratio * pole_base + rem), so dividing by pole_base cancels the pole
        # in every branch that takes at least one pole_base factor!
        pole_base_id = imported[source.nodes[factors[chan_idx]]["base"]]
        pole_inv_id = imported[factors[chan_idx]]
        fixed_ids = [x for x in rewritten_factors if isinstance(x, int)]
        split_items = [x for x in rewritten_factors if isinstance(x, tuple)]

        # Only expand if at most 2 split factors so we never blow up term count
        if len(split_items) > 2:
            new_summands.append(imported[sid])
            continue

        # Build expanded branches: list of (pole_power_delta, factor_list)
        branches: list[tuple[int, list[int]]] = [(-1, list(fixed_ids))]
        for _, q_ratio, rem in split_items:
            rem_id = _build_linear_s(builder, rem)
            next_branches: list[tuple[int, list[int]]] = []
            for p_exp, flist in branches:
                # Branch A: take q_ratio * pole_base
                a_factors = list(flist)
                if q_ratio != 1:
                    a_factors.append(builder.rat(q_ratio))
                next_branches.append((p_exp + 1, a_factors))
                # Branch B: take rem
                if rem:
                    b_factors = list(flist)
                    b_factors.append(rem_id)
                    next_branches.append((p_exp, b_factors))
            branches = next_branches

        for p_exp, flist in branches:
            if p_exp == -1:
                flist = [*flist, pole_inv_id]
            elif p_exp == 1:
                flist = [*flist, pole_base_id]
            elif p_exp > 1:
                flist = [*flist, builder.power(pole_base_id, p_exp)]
            new_summands.append(builder.mul(flist))
        reductions += 1

    if reductions == 0:
        raise ValueError("no mandelstam channel reductions found")

    endpoint = normalize(builder.export(source, builder.add(new_summands)))
    if endpoint.digest == source.digest:
        raise ValueError("mandelstam reduction produced unchanged DAG")

    # Independent symbolic verification on the exact FLINT two-basis chart
    _verify_difference_zero_on_chart(source, endpoint, deadline=stop)

    proof = {
        "schema": "mandelstam-reduction-v1",
        "reductions": reductions,
        "source_digest": source.digest,
        "endpoint_digest": endpoint.digest,
    }
    return endpoint, proof


def _verify_difference_zero_on_chart(
    source: CutDAG,
    endpoint: CutDAG,
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Symbolically prove ``source - endpoint == 0`` on the FLINT two-basis chart and return pivot guards."""
    stop = deadline if deadline is not None else time.monotonic() + 30.0

    def check() -> None:
        if time.monotonic() >= stop:
            raise TimeoutError("mandelstam chart verification deadline")

    ctx, images, _, (p, q, r, s) = build_two_basis_chart(source)
    sn, sd = evaluate_on_chart(source, ctx, images, check)
    en, ed = evaluate_on_chart(endpoint, ctx, images, check)
    if sn * ed != en * sd:
        raise ValueError("mandelstam reduction failed exact symbolic chart identity")

    builder = Builder()
    g1 = builder.export(source, builder.intern({"type": "bracket", "kind": "a", "labels": [p, q]}))
    g2 = builder.export(source, builder.intern({"type": "bracket", "kind": "s", "labels": [r, s]}))
    return [g1, g2]


def verify_mandelstam_step(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently verify a ``mandelstam`` reduction step on the exact two-basis FLINT chart."""
    if proof.get("schema") != "mandelstam-reduction-v1":
        raise ValueError("invalid mandelstam proof schema")
    if proof.get("source_digest") != source.digest or proof.get("endpoint_digest") != endpoint.digest:
        raise ValueError("mandelstam proof digest mismatch")
    return _verify_difference_zero_on_chart(source, endpoint, deadline=deadline)
