"""One pure-search edge is a policy-ordered set of commuting native moves.

Only the root Laurent sum is eligible. A move occupies its source monomial
and every output monomial, independent of coefficient. Outputs may cancel
untouched terms. No subsequent move may touch those same sites.
"""
from __future__ import annotations

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import LaurentMonomial, SparseExpression
from spinor_mcts.dataio.cut_dag import ExpansionLimit
from spinor_mcts.dataio.cut_structure import Builder, normalize
from spinor_mcts.rewrite.atomic_signed import decode_native
from spinor_mcts.rewrite.constrained import actions as native_actions, apply as native_apply
from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import digest
from spinor_simplify.core.kernel import core

MAX_TERMS = 1024


def _node_sparse(dag, node):
    try:
        return dag.sparse(node, maximum_terms=MAX_TERMS, maximum_products=100000)
    except ExpansionLimit as exc:
        raise core.ActionDomainCapacity(f"pure Laurent limit: {exc}") from exc


def domain(dag, maximum):
    """Enumerate the complete native domain in the release's canonical order.

    For a factored rational expression Multiply(Add(...), ..., Power(..., <0)),
    operates directly on the existing numerator Add node so brackets cancelled
    by the common denominator remain visible to local Schouten/momentum rules.
    Otherwise tries root Laurent expansion first and falls back to the first
    admissible local Add group if root produces zero native actions.
    """
    if type(maximum) is not int or maximum < 1:
        raise ValueError("positive native action limit required")
    result = []
    root_node = dag.nodes[dag.root]
    target_node = dag.root
    if root_node.get("type") == "multiply":
        ch = root_node.get("children", [])
        add_ch = [c for c in ch if dag.nodes[c].get("type") == "add"]
        has_inv = any(dag.nodes[c].get("type") == "power" and dag.nodes[c].get("exponent", 0) < 0 for c in ch)
        if len(add_ch) == 1 and has_inv:
            try:
                s_num = _node_sparse(dag, add_ch[0])
                if s_num.term_count > 1:
                    target_node = add_ch[0]
            except core.ActionDomainCapacity:
                target_node = dag.root
    for move in native_actions(_node_sparse(dag, target_node), dag.constraints):
        if len(result) == maximum:
            raise core.ActionDomainCapacity("pure native action limit")
        result.append(dict(node=target_node, native=move.record))
    if not result and target_node == dag.root:
        for node, s, _, _ in dag.local_groups(maximum_terms=MAX_TERMS):
            if node == dag.root:
                continue
            for move in native_actions(s, dag.constraints):
                if len(result) == maximum:
                    raise core.ActionDomainCapacity("pure native action limit")
                result.append(dict(node=node, native=move.record))
            if result:
                break
    return sorted(result, key=core._native_canonical)


def _index(dag, node, *, fresh=False):
    # The sparse expansion and this small index live only as long as this DAG.
    cache = getattr(dag, "_zero_batch_index_by_node", None)
    if fresh or cache is None or node not in cache:
        index = {t.term_id.hex(): t for t in _node_sparse(dag, node).terms}
        if fresh:
            return index
        if cache is None:
            cache = {}
            dag._zero_batch_index_by_node = cache
        cache[node] = index
    return cache[node]


def _check_node(dag, action, fields):
    if type(action) is not dict or set(action) != fields or type(action["node"]) is not int:
        raise ValueError("unexpected batch fields or invalid node")
    node = action["node"]
    if not (0 <= node < len(dag.nodes)):
        raise ValueError("batch node out of range")
    if node != dag.root and dag.nodes[node].get("type") != "add":
        raise ValueError("non-root batch action must target an existing Add node")
    return node


def _source(record, index, constraints):
    """Check exact membership using the native rules' anchor conditions."""
    if (type(record) is not list or len(record) not in (5, 7)
            or type(record[3]) is not str or record[3] not in index):
        raise ValueError("malformed move or stale source monomial")
    term = index[record[3]]
    n = len(constraints.labels)

    def labels(*indices):
        return all(type(i) is int and 1 <= i <= n for i in indices)

    if record[0] == "schouten.isolate" and len(record) == 5:
        _, atom, pair, _, scope = record
        if (type(atom) is not list or len(atom) != 4 or atom[0] != "bracket"
                or atom[1] not in ("a", "s") or type(pair) is not list or len(pair) != 2
                or scope != "term"):
            raise ValueError("invalid Schouten move")
        i, j, k, l = *atom[2:], *pair
        if (not labels(i, j, k, l) or len({i, j, k, l}) != 4 or i >= j or k >= l
                or term.exponent(Bracket(atom[1], i, j)) <= 0):
            raise ValueError("invalid Schouten anchor or pivot")
    elif record[0] == "momentum.signed-pair-v1" and len(record) == 7:
        _, bound, idx, _, i, m, j = record
        rows = constraints.relations
        if (bound != constraints.digest or type(idx) is not int or not 0 <= idx < len(rows)
                or not labels(i, m, j) or m in (i, j) or not rows[idx][m - 1]
                or term.exponent(Bracket("a", min(i, m), max(i, m))) <= 0
                or term.exponent(Bracket("s", min(m, j), max(m, j))) <= 0):
            raise ValueError("invalid momentum relation or anchors")
    else:
        raise ValueError("unknown batch generator")
    return term


def _rewrite(dag, term, record):
    local = SparseExpression((term,), context=dag.context)
    return native_apply(local, decode_native(record), dag.constraints).terms


def pack(dag, ranked_actions, width):
    """First compatible moves in supplied order. Never rank by measured gain."""
    if type(width) is not int or width < 1:
        raise ValueError("positive batch width required")
    if not ranked_actions:
        raise ValueError("empty ranked actions")
    node = _check_node(dag, ranked_actions[0], {"node", "native"})
    index = _index(dag, node)
    occupied, moves = set(), []
    for action in ranked_actions:
        act_node = _check_node(dag, action, {"node", "native"})
        if act_node != node:
            continue
        record = action["native"]
        term = _source(record, index, dag.constraints)
        if term.powers in occupied:
            continue
        generated = _rewrite(dag, term, record)
        if any(t.powers in occupied for t in generated):
            continue
        moves.append(record)
        occupied.add(term.powers)
        occupied.update(t.powers for t in generated)
        if len(moves) == width:
            break
    if not moves:
        raise ValueError("empty batch")
    return dict(kind="zero_batch", node=node, moves=moves)


def _independent(dag, term, record):
    """Reconstruct by signed exponent arithmetic, without calling native_apply."""
    base = dict(term.powers)
    q = term.coefficient
    if record[0] == "schouten.isolate":
        from spinor_egraph_mcts.certificate import _schouten
        _, kind, i, j = record[1]
        k, l = record[2]
        _schouten(i, j, k, l)
        remove = [(kind, i, j), (kind, k, l)]
        additions = [(1, (kind, i, k), (kind, j, l)), (-1, (kind, i, l), (kind, j, k))]
    else:
        i, m, j = record[4:]
        row = dag.constraints.relations[record[2]]
        remove = [("a", i, m), ("s", m, j)]
        additions = [(-c / row[m - 1], ("a", i, p), ("s", p, j))
                     for p, c in enumerate(row, 1) if c and p not in (i, m, j)]
    for kind, a, b in remove:
        if a > b:
            q = -q
        key = Bracket(kind, min(a, b), max(a, b))
        base[key] = base.get(key, 0) - 1
    result = []
    for factor, first, second in additions:
        powers = base.copy()
        for kind, a, b in (first, second):
            if a > b:
                factor = -factor
            key = Bracket(kind, min(a, b), max(a, b))
            powers[key] = powers.get(key, 0) + 1
        result.append(LaurentMonomial.from_mapping(q * factor, powers))
    return result


def _execute(dag, action, *, independent):
    node = _check_node(dag, action, {"node", "kind", "moves"})
    moves = action["moves"]
    index = _index(dag, node, fresh=independent)
    if action["kind"] != "zero_batch" or type(moves) is not list or not 1 <= len(moves) <= len(index):
        raise ValueError("invalid batch kind or size")
    occupied, removed, added = set(), set(), []
    rewrite = _independent if independent else _rewrite
    for record in moves:
        term = _source(record, index, dag.constraints)
        replacements = rewrite(dag, term, record)
        touched = {term.powers, *(t.powers for t in replacements)}
        if not occupied.isdisjoint(touched):
            raise ValueError("overlapping batch moves")
        occupied.update(touched)
        removed.add(record[3])
        added.extend(replacements)
    untouched = [t for key, t in index.items() if key not in removed]
    total = SparseExpression(untouched + added, context=dag.context)
    return normalize(dag.replace_sparse(node, total))


def apply(dag, action):
    return _execute(dag, action, independent=False)


def proof(source, action, endpoint):
    """Verify every declared move and bind the normalized joint endpoint."""
    rebuilt = _execute(source, action, independent=True)
    if rebuilt.digest != endpoint.digest:
        raise ValueError("independent batch endpoint mismatch")
    pivots = [[r[1][1], *r[2]] for r in action["moves"] if r[0] == "schouten.isolate"]
    return dict(schema="zero-batch-replay-v1", accepted=True, source=source.digest,
                action=digest(action), endpoint=rebuilt.digest, pivots=pivots)


def pivot_guards(source, certificate):
    """Retain even the pivots canceled within individual moves or on collection."""
    for kind, i, j in certificate["pivots"]:
        builder = Builder()
        atom = builder.intern(dict(type="bracket", kind=kind,
                                   labels=[source.constraints.labels[k - 1] for k in (i, j)]))
        yield builder.export(source, atom)
