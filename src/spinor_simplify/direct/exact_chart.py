"""Stage 2 direct algebra: sparse exact rational normalization on an input-derived two-basis chart.

Uses python-flint multivariate polynomials (``fmpq_mpoly_ctx``) over the 4n-10
free coordinates of the massless single-relation spinor-helicity variety on the
Zariski-open chart ``<p q> != 0, [r s] != 0``.  No process, helicity, or target
amplitude template is ever consulted.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
import time
from typing import Any

from flint import fmpq, fmpq_mpoly_ctx  # type: ignore

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, measure_laurent
from spinor_simplify.preprocess.grouped_contraction import split_composite_groups
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore


def build_two_basis_chart(source: CutDAG):
    """Construct the exact two-basis rational parametrization from the input's momentum row."""
    labels = list(source.record["labels"])
    rows = source.record["relations"]
    if not (4 <= len(labels) <= 8) or len(rows) != 1:
        raise ValueError("exact_chart requires 4 to 8 labels and exactly one momentum conservation relation")
    weights = dict(zip(labels, map(Fraction, rows[0])))
    basis = next(((a, b) for a, b in combinations(labels, 2) if weights[a] and weights[b]), None)
    if basis is None:
        raise ValueError("exact_chart requires at least two nonzero coefficients in the momentum relation")
    p, q = basis
    rest = [i for i in labels if i not in (p, q)]
    r, s = rest[:2]
    ab = [(k, i) for i in rest for k in ("u", "v")]
    sb = [(k, i) for i in rest[2:] for k in ("U", "V")]
    coordinates = ["A", "B", *[f"{k}_{j}" for k, j in ab + sb]]
    ctx = fmpq_mpoly_ctx.get(coordinates)
    A, B, *variables = ctx.gens()
    zero, one = ctx.constant(0), ctx.constant(1)
    u: dict[str, Any] = {p: one, q: zero}
    v: dict[str, Any] = {p: zero, q: one}
    U: dict[str, Any] = {r: one, s: zero}
    V: dict[str, Any] = {r: zero, s: one}
    for (k, i), var in zip(ab + sb, variables):
        {"u": u, "v": v, "U": U, "V": V}[k][i] = var
    for target, coef in ((p, u), (q, v)):
        for vectors in (U, V):
            vectors[target] = sum(
                (-ctx.constant(fmpq(str(weights[i] / weights[target]))) * coef[i] * vectors[i] for i in rest),
                zero,
            )
    images: dict[tuple[str, str, str], Any] = {}
    for i, j in combinations(sorted(labels), 2):
        images["a", i, j] = A * (u[i] * v[j] - v[i] * u[j])
        images["s", i, j] = B * (U[i] * V[j] - V[i] * U[j])
    inverse: list[tuple[str, str, str]] = [("a", p, q), ("s", r, s)]
    for k, i in ab + sb:
        inverse.append({"u": ("a", i, q), "v": ("a", p, i), "U": ("s", i, s), "V": ("s", r, i)}[k])
    return ctx, images, inverse, (p, q, r, s)


def _poly_key(polynomial) -> tuple[tuple[Any, str], ...]:
    scale = polynomial.leading_coefficient()
    return tuple(sorted((exp, str(c / scale)) for exp, c in polynomial.to_dict().items()))


def evaluate_on_chart(dag: CutDAG, ctx, images, check):
    """Evaluate a CutDAG as an exact reduced fraction in ``Frac(ctx)`` node by node."""
    zero, one = ctx.constant(0), ctx.constant(1)

    def reduced(n, d):
        if not d:
            raise ValueError("chart denominator is identically zero")
        if not n:
            return zero, one
        if len(n) > 250000 or len(d) > 250000:
            raise ValueError("chart carrier cap")
        g = n.gcd(d)
        return n // g, d // g

    def multiply(a, b):
        if len(a[0]) * len(b[0]) + len(a[1]) * len(b[1]) > 4000000:
            raise ValueError("chart multiplication cap")
        return reduced(a[0] * b[0], a[1] * b[1])

    def add(a, b):
        g = a[1].gcd(b[1])
        l, r = a[1] // g, b[1] // g
        if len(a[0]) * len(r) + len(b[0]) * len(l) + len(a[1]) * len(r) > 4000000:
            raise ValueError("chart addition cap")
        return reduced(a[0] * r + b[0] * l, a[1] * r)

    values = []
    for row in dag.nodes:
        check()
        kind = row["type"]
        if kind == "rational":
            val = ctx.constant(fmpq(f"{row['numerator']}/{row['denominator']}")), one
        elif kind == "bracket":
            i, j = row["labels"]
            val = (zero if i == j else images[row["kind"], i, j] if i < j else -images[row["kind"], j, i]), one
        elif kind == "power":
            n, d = values[row["base"]]
            e = row["exponent"]
            if abs(e) > 32:
                raise ValueError("chart power cap")
            val = reduced(n**e, d**e) if e >= 0 else reduced(d ** (-e), n ** (-e))
        elif kind == "multiply":
            val = one, one
            for idx in row["children"]:
                val = multiply(val, values[idx])
        elif kind == "add":
            children = [values[idx] for idx in row["children"]]
            while len(children) > 1:
                check()
                children = [add(a, b) for a, b in zip(children[::2], children[1::2])] + children[
                    len(children) // 2 * 2 :
                ]
            val = children[0] if children else (zero, one)
        else:
            raise ValueError(f"unsupported node type in exact_chart: {kind}")
        values.append(val)
    return values[dag.root]


def exact_chart_transform(source: CutDAG, deadline: float | None = None) -> tuple[CutDAG, dict[str, Any]]:
    """Normalize a bracket CutDAG via factored-pole LCM, exact division, and bracket back-translation."""
    ctx, images, inverse, pivots = build_two_basis_chart(source)

    def check() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("exact_chart deadline")

    zero = ctx.constant(0)
    atoms, _, _, _, composite, groups = split_composite_groups(source, deadline=deadline)
    atom_images = [images[a] for a in atoms]
    base_images: dict[str, Any] = {}
    for token, (dag, content) in composite.items():
        n, d = evaluate_on_chart(dag, ctx, images, check)
        if not d.is_one():
            raise ValueError("exact_chart supports polynomial composite inverse bases")
        base_images[token] = n * ctx.constant(fmpq(str(1 / content)))

    factors: dict[Any, Any] = {}
    charts: dict[Any, tuple[Fraction, Counter]] = {}
    for key_id, poly in [*enumerate(atom_images), *base_images.items()]:
        check()
        if not poly:
            raise ValueError("algebraic zero in chart alphabet")
        coefficient, factorization = poly.factor()
        local: Counter = Counter()
        scale = Fraction(str(coefficient))
        for factor, exp in factorization:
            f_key = _poly_key(factor)
            lead = factor.leading_coefficient()
            scale *= Fraction(str(lead)) ** exp
            local[f_key] += exp
            factors.setdefault(f_key, factor / lead)
        charts[key_id] = (scale, local)

    lcm: Counter = Counter()
    terms: list[tuple[Fraction, Counter]] = []
    for signature, group in groups.items():
        for powers, coefficient in group.items():
            check()
            net: Counter = Counter()
            for key_id, exp in [*enumerate(powers), *signature]:
                if not exp:
                    continue
                q_scale, fs = charts[key_id]
                coefficient *= q_scale**exp
                for f_key, mult in fs.items():
                    net[f_key] += exp * mult
            for f_key, mult in net.items():
                lcm[f_key] = max(lcm[f_key], -mult)
            terms.append((coefficient, net))

    numerator = zero
    for coeff, term in terms:
        check()
        factorization = {f: lcm[f] + term.get(f, 0) for f in lcm.keys() | term.keys()}
        current = ctx.constant(fmpq(str(coeff)))
        for f_key, exp in factorization.items():
            if exp:
                fac = factors[f_key] ** exp
                if len(current) * len(fac) > 2500000:
                    raise ValueError("chart product cap")
                current *= fac
        numerator += current
        if len(numerator) > 250000:
            raise ValueError("chart numerator cap")

    remaining: dict[Any, int] = {}
    for f_key, mult in lcm.items():
        if mult:
            poly = factors[f_key]
            for _ in range(mult):
                check()
                quotient, remainder = divmod(numerator, poly)
                if remainder:
                    break
                mult -= 1
                numerator = quotient
            if mult:
                remaining[f_key] = mult

    builder = Builder()

    def bracket(kind: str, a: str, b: str) -> int:
        return builder.intern({"type": "bracket", "kind": kind, "labels": [a, b]})

    basis_nodes = [bracket(*a) for a in inverse[:2]]
    variables = [
        *basis_nodes,
        *(builder.mul([bracket(*a), builder.power(basis_nodes[a[0] == "s"], -1)]) for a in inverse[2:]),
    ]

    def encode(poly) -> int:
        return builder.add(
            builder.mul(
                [
                    builder.rat(Fraction(str(coef))),
                    *(builder.power(v, int(k)) for v, k in zip(variables, exps) if k),
                ]
            )
            for exps, coef in poly.to_dict().items()
        )

    known: dict[Any, int] = {}
    for atom_key, poly in images.items():
        q_coeff, items = poly.factor()
        base_idx = 0 if atom_key[0] == "a" else 1
        if len(items) == 2:
            pivot_poly = ctx.gens()[base_idx]
            others = [(f, e) for f, e in items if f != pivot_poly]
            if len(others) == 1 and others[0][1] == 1:
                fac = others[0][0]
                known.setdefault(
                    _poly_key(fac),
                    builder.mul(
                        [
                            bracket(*atom_key),
                            builder.power(basis_nodes[base_idx], -1),
                            builder.rat(Fraction(1) / Fraction(str(q_coeff * fac.leading_coefficient()))),
                        ]
                    ),
                )

    coefficient, numerator_factors = numerator.factor() if numerator else (0, [])

    def factor_dag(poly) -> int:
        fk = _poly_key(poly)
        if fk in known:
            return builder.mul([builder.rat(Fraction(str(poly.leading_coefficient()))), known[fk]])
        return encode(poly)

    result = builder.mul(
        [
            builder.rat(Fraction(str(coefficient))),
            *(builder.power(factor_dag(p), int(k)) for p, k in numerator_factors),
            *(builder.power(factor_dag(factors[k]), -e) for k, e in remaining.items()),
        ]
    )
    endpoint = builder.export(source, result)

    # Canonicalize single-monomial bracket outputs to cancel redundant pivot wrappers
    measured = measure_laurent(endpoint, deadline=deadline)
    if len(measured) == 1:
        (monomial, scale), = measured.items()
        if all(token.startswith("[") for token, _ in monomial):
            end = Builder()
            atom_powers = ((json.loads(token), power) for token, power in monomial)
            facs = [
                end.power(end.intern({"type": "bracket", "kind": k, "labels": [a, b]}), power)
                for (k, a, b), power in atom_powers
            ]
            endpoint = end.export(source, end.mul([end.rat(scale), *facs]))

    proof = {
        "pivots": list(pivots),
        "input_pole_factors": int(sum(lcm.values())),
        "residual_pole_factors": int(sum(remaining.values())),
        "numerator_terms": int(len(numerator)),
    }
    verify_exact_chart(source, endpoint, proof, deadline=deadline)
    return endpoint, proof


def verify_exact_chart(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently cross-multiply source and endpoint on the exact polynomial chart and return pivot guards."""
    ctx, images, _, pivots = build_two_basis_chart(source)
    if list(pivots) != proof["pivots"] or source.constraints != endpoint.constraints:
        raise ValueError("exact_chart basis or constraints differ")

    def check() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("exact_chart replay deadline")

    left, ld = evaluate_on_chart(source, ctx, images, check)
    right, rd = evaluate_on_chart(endpoint, ctx, images, check)
    if left * rd != right * ld:
        raise ValueError("exact_chart rational identity check failed")

    p, q, r, s = pivots
    gates: list[CutDAG] = []
    for kind, i, j in [("a", p, q), ("s", r, s)]:
        b = Builder()
        gates.append(b.export(source, b.intern({"type": "bracket", "kind": kind, "labels": [i, j]})))
    return gates
