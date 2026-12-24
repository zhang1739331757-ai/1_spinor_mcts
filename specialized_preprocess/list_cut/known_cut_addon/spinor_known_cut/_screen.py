"""Finite-field order screen for exposed, three-vertex N=4 cut regressions.

Same state sum and seeds as loop_super_cut_probe.py. The momentum rows now
determine which vertex contributes each five- or six-leg sector. Only a
complete sum is eligible for a subsequent exact identity check.
"""
from itertools import product
from math import prod

from spinor_mcts.evaluation.loop_chart_inverse import degrees_and_weights
from spinor_simplify.core.dag import CutDAG

from ._historical import (
    Leg, cyclic_orders, evaluate, momentum, parke_taylor_denominator,
    r_invariants, sample, supercharge, wedge,
)

PRIME = 1_000_000_007
SEEDS = (20261029, 20261030, 20261031, 20261032)


def active_variables(c0):
    rows = c0.record["relations"]
    sizes = sorted(sum(bool(i) for i in row) for row in rows)
    if sizes not in ([4, 5, 6], [5, 5, 5]) or any(abs(c) > 1 for r in rows for c in r):
        raise ValueError("unavailable three-vertex cut sector")
    _, weights = degrees_and_weights(c0.record)
    internal, negative = [], []
    for i, col in enumerate(zip(*rows)):
        signs = sorted(s for s in col if s)
        if signs == [-1, 1] and weights[i] == 0:
            internal.append(i)
        elif signs == [1] and weights[i] in (-2, 2):
            if weights[i] == 2:
                negative.append(i)
        elif signs or weights[i]:
            raise ValueError("inconsistent incidence or weights")
    if len(internal) != 5 or len(negative) != 2:
        raise ValueError("expected five cut legs and two negative external legs")
    return {i: k for k, i in enumerate(internal + negative)}


def _terms(c0, orders, active, seed, packet):
    a, b, parameters = sample(c0.constraints, PRIME, seed)
    rows = c0.record["relations"]
    target = evaluate(c0, a, b, parameters, PRIME)
    if not target or target != evaluate(packet.source_dag, a, b, parameters, PRIME):
        raise ValueError("degenerate point or inconsistent constant term")
    if not all(evaluate(CutDAG(g), a, b, parameters, PRIME) for g in packet.source_nonzero_guards):
        raise ValueError("screening point outside source domain")

    def vertex(v, order):
        row = rows[v]
        legs = tuple(Leg(tuple(a[i]), tuple(row[i]*x % PRIME for x in b[i]), 1) for i in order)
        if any(momentum(legs, PRIME)):
            raise ValueError("bad cut momentum")
        variables = [(active[i], row[i]) if i in active else None for i in order]
        return legs, variables

    prefactor = {0: 1}
    full = (1 << len(active)) - 1
    for v, choices in enumerate(orders):
        local = supercharge(*vertex(v, choices[0]), PRIME)
        prefactor = wedge(prefactor, local, PRIME)
    tables = []
    for v, choices in enumerate(orders):
        values = []
        for order in choices:
            legs, variables = vertex(v, order)
            inv = pow(parke_taylor_denominator(legs, PRIME), -1, PRIME)
            parts = []
            if len(order) > 4:
                for linear, denominator in r_invariants(legs, variables, PRIME):
                    coeff = wedge(prefactor, linear, PRIME).get(full, 0)
                    parts.append(pow(coeff, 4, PRIME)*pow(denominator, -1, PRIME) % PRIME)
            values.append((inv, parts))
        tables.append(values)
    return tables, target


def _values(tables):
    for indices in product(*(range(len(t)) for t in tables)):
        terms = [t[j] for t, j in zip(tables, indices)]
        common = prod(inv for inv, _ in terms) % PRIME
        contributions = [u for _, part in terms for u in part]
        for mask in range(1, 1 << len(contributions)):
            value = sum(v for i, v in enumerate(contributions) if mask & (1 << i))
            yield (*indices, mask), (common*value) % PRIME


def screen(c0, packet):
    active = active_variables(c0)
    rows = c0.record["relations"]
    labels = c0.record["labels"]
    orders = [cyclic_orders(tuple(i for i, c in enumerate(row) if c)) for row in rows]
    checks = []
    candidates = {}
    for seed in SEEDS:
        tables, target = _terms(c0, orders, active, seed, packet)
        if not checks:
            candidates = {key: target*pow(value, -1, PRIME) % PRIME
                          for key, value in _values(tables) if value}
        else:
            candidates = {key: candidates[key] for key, value in _values(tables)
                          if key in candidates and value*candidates[key] % PRIME == target}
        checks.append(dict(seed=seed, survivors=len(candidates), source_value=target))
        if not candidates:
            break
    full = (1 << sum(len(t[0][1]) for t in tables)) - 1
    survivors = [dict(indices=list(k[:3]), mask=k[3], scale_mod_prime=q,
                      orders=[[labels[i] for i in x[j]] for x, j in zip(orders, k)])
                 for k, q in candidates.items()]
    return dict(prime=PRIME, checks=checks, survivors=survivors, full_mask=full,
                cyclic_orders=[len(o) for o in orders], active=[labels[i] for i in active],
                exact_identity_proven=False)


def select_full(screening):
    matches = [s for s in screening["survivors"] if s["mask"] == screening["full_mask"]
               and s["scale_mod_prime"] in (1, PRIME-1)]
    if len(matches) != 1 or len(screening["checks"]) != len(SEEDS):
        raise ValueError("no unique full cut sum with unit sign")
    return matches[0]
