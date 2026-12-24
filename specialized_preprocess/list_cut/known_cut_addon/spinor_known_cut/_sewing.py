"""Reapply the historical Grassmann sewing to other exposed three-vertex cuts.

For three five-point trees, use the equivalent five-point anti-MHV
polynomial from the affine adapter's grassmann_ansatz.py. For a six-point
tree, use the same four-bracket expansion as loop_super_cut_native.py.
"""
from functools import lru_cache
from itertools import combinations

from spinor_mcts.dataio.cut_algebra import from_sympy, require_sympy
from ._historical import four_bracket
from ._screen import active_variables, PRIME


def _sign(order):
    inversions = sum(a > b for k, a in enumerate(order) for b in order[k+1:])
    return -1 if inversions % 2 else 1


def _wedge(left, right):
    # Symbolic version of the same exterior product as the finite-field screen.
    out = {}
    for a, x in left.items():
        for b, y in right.items():
            if a & b:
                continue
            inv = sum((b & ((1 << i)-1)).bit_count() for i in range(a.bit_length()) if a & (1 << i))
            out[a | b] = out.get(a | b, 0) + (-1 if inv % 2 else 1)*x*y
    return out


def _delta(order, row, active, bracket, anti=False):
    """One SU(4) component of the local MHV or five-leg anti-MHV polynomial."""
    result = {}
    for i, j in combinations(range(len(order)), 2):
        take = [k for k in range(len(order)) if k not in (i, j)] if anti else [i, j]
        if any(order[k] not in active for k in take):
            continue
        positions = [active[order[k]] for k in take]
        key = sum(1 << k for k in positions)
        sign = _sign(positions)*(-1 if anti and (i+j) % 2 else 1)
        for k in take:
            sign *= row[order[k]]
        x, y = order[i], order[j]
        if anti:
            sign *= row[x]*row[y]
        term = sign*bracket("s" if anti else "a", x, y)
        result[key] = result.get(key, 0) + term
    return result


def _five_only(rows, orders, active, bracket, pt):
    """Exactly one five-point vertex is anti-MHV for this component."""
    s = require_sympy()
    expressions, contributions = [], []
    for anti in range(3):
        pref, den = {0: 1}, s.Integer(1)
        for v, (row, order) in enumerate(zip(rows, orders)):
            pref = _wedge(pref, _delta(order, row, active, bracket, v == anti))
            den *= pt(order, "s" if v == anti else "a")
        coeff = s.factor(pref.get((1 << len(active))-1, 0))
        if coeff:
            # The outgoing square signs cancel around the cycle. Fourier
            # signs follow the finite-field twistors with both brackets = det.
            expressions.append(s.factor(coeff**4/den))
            contributions.append(dict(vertex=anti, mode="anti-MHV", coefficient=str(coeff)))
    return s.Add(*expressions), dict(sectors=contributions, method="five-point-anti-MHV")


def _mixed(rows, orders, active, bracket, pt):
    s = require_sympy()
    # Sum the three supercharges. Opposite internal signs cancel. The two
    # negative external variables are then already saturated. Keep any two
    # rows for the five internal variables and project the remaining chi.
    internal = {k: v for k, v in active.items() if v < 5}
    negative = [k for k, v in active.items() if v >= 5]
    pref = {0: bracket("a", *negative)}
    for row, order in zip(rows[:2], orders[:2]):
        pref = _wedge(pref, _delta(order, row, internal, bracket))
    eta = {i: s.factor(_wedge(pref, {1 << k: 1}).get(31, 0)) for i, k in internal.items()}
    terms, records = [], []
    for v, (row, order) in enumerate(zip(rows, orders)):
        if len(order) == 4:
            continue

        def aa(i, j):
            return bracket("a", order[i], order[j])

        def ss(i, j):
            return row[order[i]]*row[order[j]]*bracket("s", order[i], order[j])

        @lru_cache(None)
        def sorted_four(indices):
            return s.factor(s.expand(four_bracket(indices, aa, ss)))

        def four(indices):
            return _sign(indices)*sorted_four(tuple(sorted(indices)))

        def chi(i):
            # Momentum supersymmetry permits summing either cyclic side.
            left = [j for j in range(i) if eta.get(order[j], 0) != 0]
            right = [j for j in range(i+1, len(order)) if eta.get(order[j], 0) != 0]
            use, sign = (left, 1) if len(left) <= len(right) else (right, -1)
            return s.factor(sum(sign*row[order[j]]*aa(j, i)*eta[order[j]] for j in use))

        projected = [chi(i) for i in range(len(order))]
        subsets = [(0, 1, 2, 3, 4)]
        if len(order) == 6:
            subsets.extend([(0, 1, 2, 4, 5), (0, 2, 3, 4, 5)])
        for indices in subsets:
            if not any(projected[i] for i in indices):
                continue
            det = [four(indices[k+1:]+indices[:k]) for k in range(5)]
            coeff = s.factor(sum(projected[i]*d for i, d in zip(indices, det)))
            if coeff:
                terms.append(s.factor(coeff**4/s.prod(det)))
                records.append(dict(vertex=v, indices=[i+1 for i in indices], coefficient=str(coeff)))
    return s.Add(*terms)/s.prod(pt(order) for order in orders), dict(
        sectors=records, method="five-and-six-point-R")


def project(c0, selected):
    s = require_sympy()
    labels, rows = c0.record["labels"], c0.record["relations"]
    orders = [tuple(labels.index(x) for x in order) for order in selected["orders"]]
    active = active_variables(c0)
    atoms = {}

    def bracket(kind, i, j):
        if i == j:
            return s.Integer(0)
        sign = 1 if i < j else -1
        i, j = sorted((i, j))
        key = (kind, labels[i], labels[j])
        if key not in atoms:
            atoms[key] = s.Symbol(f"b_{kind}_{labels[i]}_{labels[j]}")
        return sign*atoms[key]

    def pt(order, kind="a"):
        return s.prod(bracket(kind, a, b) for a, b in zip(order, order[1:]+order[:1]))

    recipe = _five_only if all(len(x) == 5 for x in orders) else _mixed
    expression, details = recipe(rows, orders, active, bracket, pt)
    sign = {1: 1, PRIME-1: -1}[selected["scale_mod_prime"]]
    expression = s.factor_terms(sign*expression)
    details.update(orders=selected["orders"], sign=sign, terms=len(details["sectors"]))
    return from_sympy(c0, expression, atoms), details
