"""Stage 1 preprocessing: exact Laurent regrouping by composite denominator and local contractions.

All operations are strictly source-derived (Schouten determinant identities and
declared momentum-conservation rows) with no process/helicity branches and no
new poles introduced.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import hashlib
from itertools import product
import json
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, digest, fragment, measure_laurent
from spinor_simplify.core.kernel.bracket_contractions import _context, _encode, _search, _verify_updates  # type: ignore
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore


def split_composite_groups(dag: CutDAG, deadline: float | None = None):
    """Split a bracket-only CutDAG into exact groups keyed by normalized composite denominators."""
    if any(n["type"] == "parameter" for n in dag.nodes):
        raise ValueError("grouped contraction requires parameter-free bracket DAGs; run parameter_split first")
    atoms, numbers, schouten, by_pair = _context(dag)
    tokens = {json.dumps(list(a), separators=(",", ":")): i for a, i in numbers.items()}
    composite: dict[str, tuple[CutDAG, Fraction]] = {}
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
        composite.setdefault(token, (base, content))

    groups: dict[tuple[tuple[str, int], ...], dict[tuple[int, ...], Fraction]] = defaultdict(dict)
    for monomial, coefficient in measure_laurent(dag, deadline=deadline).items():
        bracket_powers = [0] * len(atoms)
        denominator: list[tuple[str, int]] = []
        for symbol, exponent in monomial:
            if symbol in composite and exponent < 0:
                denominator.append((symbol, exponent))
            elif symbol in tokens:
                bracket_powers[tokens[symbol]] = exponent
            else:
                raise ValueError(f"unsupported non-bracket symbol in grouped contraction: {symbol}")
        groups[tuple(denominator)][tuple(bracket_powers)] = coefficient
    return atoms, numbers, schouten, by_pair, composite, dict(groups)


def momentum_relations(dag: CutDAG, numbers: dict[tuple[str, str, str], int]) -> list[list[tuple[tuple[int, int], Fraction]]]:
    """Generate all bilinear momentum-conservation identities sum_m q_m <l m>[m r] = 0 from declared rows."""
    relations: list[list[tuple[tuple[int, int], Fraction]]] = []
    labels = dag.record["labels"]
    for row in dag.record["relations"]:
        for left, right in product(labels, repeat=2):
            terms: list[tuple[tuple[int, int], Fraction]] = []
            for middle, q in zip(labels, row):
                if middle in (left, right) or not Fraction(q):
                    continue
                pair = (
                    numbers["a", min(left, middle), max(left, middle)],
                    numbers["s", min(right, middle), max(right, middle)],
                )
                sign = (1 if left < middle else -1) * (1 if middle < right else -1)
                terms.append((pair, sign * Fraction(q)))
            if len(terms) >= 2:
                relations.append(terms)
    return relations


def contract_momentum(
    poly: dict[tuple[int, ...], Fraction],
    relations: list[list[tuple[tuple[int, int], Fraction]]],
    check,
    trace: list[Any] | None = None,
) -> list[Any]:
    """Greedy strictly support-decreasing momentum contractions (or exact replay when trace is given)."""
    by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, terms in enumerate(relations):
        for pair, _ in terms:
            by_pair[pair].append(idx)

    def replace(multiplier: list[int], relation: int, amount: Fraction) -> dict[tuple[int, ...], Fraction]:
        changes: dict[tuple[int, ...], Fraction] = {}
        for (a, b), weight in relations[relation]:
            key = list(multiplier)
            key[a] += 1
            key[b] += 1
            k = tuple(key)
            changes[k] = poly.get(k, Fraction(0)) - amount * weight
        return changes

    def gain(changes: dict[tuple[int, ...], Fraction]) -> int:
        return sum(bool(poly.get(k)) - bool(v) for k, v in changes.items())

    def apply_changes(changes: dict[tuple[int, ...], Fraction]) -> None:
        for k, v in changes.items():
            if v:
                poly[k] = v
            else:
                poly.pop(k, None)

    if trace is not None:
        n_atoms = len(next(iter(poly))) if poly else 0
        for relation, raw, q in trace:
            check()
            if (
                not isinstance(raw, list)
                or len(raw) != n_atoms
                or not (0 <= relation < len(relations))
                or not Fraction(q)
            ):
                raise ValueError("invalid momentum trace entry")
            changes = replace(raw, relation, Fraction(q))
            if gain(changes) <= 0:
                raise ValueError("momentum trace must strictly contract support")
            apply_changes(changes)
        return trace

    selected: list[Any] = []
    for _ in range(4):
        changed = False
        for key in sorted(poly):
            check()
            if key not in poly:
                continue
            half = len(key) // 2
            a_indices = [i for i, v in enumerate(key[:half]) if v > 0]
            s_indices = [i for i in range(half, len(key)) if key[i] > 0]
            for pair in product(a_indices, s_indices):
                if key not in poly:
                    break
                for rel_idx in by_pair[pair]:
                    multiplier = list(key)
                    for col in pair:
                        multiplier[col] -= 1
                    weight = dict(relations[rel_idx])[pair]
                    amount = poly[key] / weight
                    changes = replace(multiplier, rel_idx, amount)
                    if gain(changes) > 0:
                        apply_changes(changes)
                        selected.append([rel_idx, multiplier, str(amount)])
                        changed = True
                        break
        if not changed:
            break
    return selected


def grouped_transform(
    dag: CutDAG,
    *,
    deadline: float | None = None,
    method: str,
    proof: dict[str, Any] | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Run one grouped pass (``regroup``, ``schouten``, or ``momentum``) with replayable proof."""
    def check() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("grouped contraction deadline")

    if method not in ("schouten", "momentum", "regroup"):
        raise ValueError(f"unknown grouped contraction method: {method}")

    atoms, numbers, schouten, by_pair, composite, groups = split_composite_groups(dag, deadline=deadline)
    relations = momentum_relations(dag, numbers) if method == "momentum" else None

    builder = Builder()
    atom_ids = [builder.intern({"type": "bracket", "kind": k, "labels": [a, b]}) for k, a, b in atoms]
    denominator_ids: dict[str, int] = {}
    for token, (base, content) in composite.items():
        root = builder.import_dag(base)[base.root]
        denominator_ids[token] = builder.mul([builder.rat(1 / content), root])

    blocks: list[int] = []
    paths: dict[str, Any] = {}
    work = {"steps": 0, "trials": 0}
    for key, poly in sorted(groups.items()):
        check()
        block_id = digest(key)
        expected = proof.get(block_id, []) if proof is not None else None
        if method == "schouten":
            if expected is None:
                trace = _search(poly, schouten, by_pair, check, work)
            else:
                _verify_updates(poly, expected, schouten, atoms, check)
                trace = expected
        elif method == "momentum":
            assert relations is not None
            trace = contract_momentum(poly, relations, check, expected)
        else:
            trace = []
        if trace:
            paths[block_id] = trace
        if poly:
            factors = [builder.power(denominator_ids[token], power) for token, power in key]
            blocks.append(builder.mul([_encode(builder, atom_ids, poly), *factors]))

    if proof is not None and paths != proof:
        raise ValueError("unexpected group trace during replay")
    endpoint = builder.export(dag, builder.add(blocks))
    return endpoint, paths


def verify_grouped_step(
    source: CutDAG,
    endpoint: CutDAG,
    method: str,
    proof: dict[str, Any],
    *,
    deadline: float | None = None,
) -> None:
    """Independently verify formal Laurent regrouping fidelity and exact grouped contraction replay."""
    regrouped, _ = grouped_transform(source, deadline=deadline, method="regroup", proof={})
    if measure_laurent(regrouped, deadline=deadline) != measure_laurent(source, deadline=deadline):
        raise ValueError("formal Laurent regrouping differs from source")
    replayed, _ = grouped_transform(source, deadline=deadline, method=method, proof=proof)
    if replayed.record != endpoint.record:
        raise ValueError(f"grouped {method} identity replay differs from sealed endpoint")
