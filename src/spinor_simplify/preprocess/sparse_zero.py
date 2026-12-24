"""Optional sparse-chart elimination of whole scalar coefficients.

The only candidate this step can propose for a block is the scalar zero.
A missing proof retains the input. No frame or candidate is supplied by the caller.
"""
from __future__ import annotations

import time

from spinor_mcts.dataio.cut_structure import Builder
from spinor_simplify.direct.sparse_chart import chart
from spinor_simplify.direct.sparse_chart.delayed_combine import frontier
from spinor_simplify.preprocess.parameter_split import simplify_by_parameter_split
from spinor_simplify.preprocess.ring_factor import ring_factor_loop


def _zero(dag):
    builder = Builder()
    return builder.export(dag, builder.zero)


def _certificate(block, spec, cap, deadline):
    work = chart._oriented(block, spec)
    mapping = chart._map(work, spec)
    _, engine = chart.engine(work, spec, mapping, deadline, cap)
    value = frontier(work, engine, deadline)
    if value.scalar:
        return None, []
    guards = chart.pull_back_chart_guards(block, chart._receipt(block, work, spec, mapping))
    chart._check(deadline)
    proof = dict(schema="sparse-coefficient-zero-v1", source=block.digest,
                 spec=spec, cap=cap, guards=[g.digest for g in guards])
    return proof, guards


def verify_step(block, endpoint, proof, *, deadline=None):
    if endpoint.record != _zero(block).record or any(n["type"] == "parameter" for n in block.nodes):
        raise ValueError("invalid coefficient or nonzero replacement")
    cap = proof.get("cap")
    if type(cap) is not int or not 1 <= cap <= 16_000_000:
        raise ValueError("invalid sparse zero capacity")
    end = deadline if deadline is not None else time.monotonic() + 240
    ranked = chart.frames(block, end)
    if not any(proof.get("spec") == spec for _, spec in ranked[:2]):
        raise ValueError("frame is not derived from this block")
    expected, guards = _certificate(block, proof["spec"], cap, end)
    if expected is None or expected != proof:
        raise ValueError("coefficient zero replay mismatch")
    return guards


def eliminate(source, *, deadline, seconds, cap):
    """Reuse the parametric split and ring-factor replay, retaining every unproved block."""
    if type(cap) is not int or not 1 <= cap <= 16_000_000:
        raise ValueError("invalid sparse zero capacity")
    if len(source.record["relations"]) < 2 or not any(n["type"] == "parameter" for n in source.nodes):
        return source, []
    root, stages = ring_factor_loop(source, max_rounds=6, deadline=deadline)

    def visit(block, until, key):
        current, steps = ring_factor_loop(block, max_rounds=3, deadline=until)
        if not key:
            return current, steps
        end = min(until, time.monotonic() + seconds)
        try:
            ranked = chart.frames(current, end)
        except (ValueError, RuntimeError, TimeoutError):
            return current, steps
        for _, spec in ranked[:2]:
            if time.monotonic() >= end:
                break
            try:
                proof, _ = _certificate(current, spec, cap, end)
            except (ValueError, RuntimeError, TimeoutError, ArithmeticError, RecursionError):
                continue
            if proof is not None:
                zero = _zero(current)
                steps.append(dict(kind="preprocess", method="sparse_zero", source=current.digest,
                                  endpoint=zero.record, proof=proof))
                return zero, steps
            break
        return current, steps

    try:
        result, proof = simplify_by_parameter_split(root, visit, deadline=deadline, with_keys=True)
    except (TimeoutError, ValueError):
        return root, stages
    if proof.get("applied") and proof["changed_blocks"] and result.digest != root.digest:
        stages.append(dict(kind="preprocess", method="parameter_split", source=root.digest,
                           endpoint=result.record, proof=proof))
        return result, stages
    return root, stages
