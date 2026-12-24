"""Guarded finite-frame & projective-infinity chart parameter elimination and constant reconstruction.

Composes strictly source-derived algebraic stages for multi-relation parametric
cut expressions (such as 3-loop 5-point ``list`` inputs) without any BCFW, CSW,
R-invariant, or Grassmann template:
  1. Distributivity common-factor extraction (``ring_factor_loop``)
  2. External scalar parameter coefficient splitting (``split_by_parameters``)
  3. Exact FLINT coordinate zero-certification on guarded finite 3-anchor or
     projective-infinity frames (``loop_minor_flint`` + ``Factored``)
  4. Exact projective-infinity reconstruction of the remaining constant term,
     independently certified via ``const_block - candidate == 0`` on the same
     guarded chart
  5. Generic determinant closure (``generic_closure``) + exact monomial repack

Every zero proof, reconstruction difference, pulled-back open chart guard, and
closure event is independently replayed and verified by
``verify_infinity_elimination``.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, cost, metric_key
from spinor_simplify.direct.pole_groups import generic_closure_step, verify_generic_closure_step
from spinor_simplify.preprocess.parameter_split import (
    ParamKey,
    reassemble_from_parameters,
    split_by_parameters,
)
from spinor_simplify.preprocess.ring_factor import ring_factor_loop, verify_ring_factor_step
from spinor_egraph_mcts.domain_witness import _random_spinors, _reachable  # type: ignore
from spinor_egraph_mcts.minor_domain import decode, validate_map  # type: ignore
from spinor_mcts.dataio.cut_algebra import from_sympy  # type: ignore
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore
from spinor_mcts.dataio.tool_partition import coupled_blocks  # type: ignore
from spinor_mcts.evaluation.loop_chart_inverse import degrees_and_weights, inverse, inverse_infinity  # type: ignore
from spinor_mcts.evaluation.loop_minor_map import build_map  # type: ignore
from spinor_mcts.evaluation.loop_minor_square_lift import involution, restore  # type: ignore


def _arithmetic_env(max_terms: int = 500000) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPINOR_CHART_")}
    env.update(
        {
            "SPINOR_CHART_MAX_TERMS": str(max_terms),
            "SPINOR_CHART_FACTOR_THRESHOLD": "12000",
            "SPINOR_CHART_COORDINATE_DEPTH": "3",
            "SPINOR_CHART_SUM_ORDER": "overlap",
            "SPINOR_CHART_EAGER_CANCEL": "1",
        }
    )
    return env


def _encoded_record(part: CutDAG) -> bytes:
    return json.dumps(part.record, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _root_is_zero(dag: CutDAG) -> bool:
    n = dag.nodes[dag.root]
    return n["type"] == "rational" and int(n["numerator"]) == 0


def _difference_dag(left: CutDAG, right: CutDAG) -> CutDAG:
    if left.constraints != right.constraints:
        raise ValueError("reconstructed constant has different constraints")
    if _root_is_zero(right):
        return left
    if degrees_and_weights(left.record) != degrees_and_weights(right.record):
        raise ValueError("reconstructed constant differs in homogeneity degrees/weights")
    builder = Builder()
    a = builder.import_dag(left)[left.root]
    b = builder.import_dag(right)[right.root]
    return builder.export(left, builder.add([a, builder.mul([builder.rat(-1), b])]))


def _canonical_finite_map(part: CutDAG, raw: bytes, pivots: list[int] | None) -> dict[str, Any]:
    mapping, _ = build_map(raw, pivot_columns=pivots)
    if pivots is not None:
        mapping.pop("pivot_selection", None)
        mapping["schema"] = "source-only-minor-chart-map-v1"
    validate_map(mapping, part.record["labels"], part.record["relations"])
    return mapping


def validate_infinity_map(part: CutDAG, spec: dict[str, Any], mapping: dict[str, Any]):
    """Validate every original signed momentum row on the exact projective-infinity map."""
    import sympy as sp

    n = len(part.record["labels"])
    infinity = spec["infinity"]
    anchors = spec["anchors"]
    refs = set(part.record.get("references", ()))
    if (
        len(anchors) != 2
        or len({infinity, *anchors}) != 3
        or any(type(a) is not int or not (1 <= a <= n) or a in refs for a in [infinity, *anchors])
    ):
        raise ValueError("invalid projective infinity frame labels")
    if (
        mapping.get("schema") != "source-only-minor-chart-map-v2"
        or mapping.get("physical_infinity_index") != infinity
        or mapping.get("input_sha256") != sha256(_encoded_record(part)).hexdigest()
    ):
        raise ValueError("physical infinity map does not bind to this coefficient")

    pivots = mapping["pivot_columns"]
    free = mapping["free_columns"]
    rows = mapping["independent_rows"]
    relation = part.record["relations"]
    if (
        sorted(pivots + free) != list(range(1, n + 1))
        or len(free) < 2
        or len(rows) != len(pivots)
        or len(set(rows)) != len(rows)
        or any(not (1 <= r <= 2 * len(relation)) for r in rows)
    ):
        raise ValueError("invalid signed infinity map partition")

    z = sp.symbols(f"z1:{n + 1}")
    gauge = {z[anchors[0] - 1]: 0, z[anchors[1] - 1]: 1}

    def unpack(node: Any) -> Any:
        return sp.sympify(decode(node, z)).subs(gauge)

    matrix = sp.Matrix(
        [
            line
            for row in relation
            for line in (
                [0 if i == infinity else sp.Rational(weight) for i, weight in enumerate(row, 1)],
                [sp.Rational(weight) * (1 if i == infinity else z[i - 1]) for i, weight in enumerate(row, 1)],
            )
        ]
    ).subs(gauge)
    chart = sp.Matrix([[unpack(x) for x in row] for row in mapping["coefficient_matrix"]])
    if chart.shape != (n, len(free)) or chart[[j - 1 for j in free], :] != sp.eye(len(free)):
        raise ValueError("infinity gauge map lost a free coordinate")
    if any(sp.cancel(p) != 0 for p in matrix * chart):
        raise ValueError("infinity gauge map violates an original signed row")
    det = sp.factor(matrix.extract([i - 1 for i in rows], [j - 1 for j in pivots]).det()) if pivots else sp.Integer(1)
    if det == 0 or sp.cancel(det - unpack(mapping["pivot_determinant"])) != 0:
        raise ValueError("specialized infinity pivot is singular or differs from certificate")
    if any(not sp.cancel(det * entry).is_polynomial(*z) for entry in chart):
        raise ValueError("infinity map denominator is not guarded by pivot determinant")
    if z[infinity - 1] in (det.free_symbols | set().union(*(entry.free_symbols for entry in chart))):
        raise ValueError("normalized infinity map still contains discarded infinity coordinate")
    return z, det


def select_finite_frames(dag: CutDAG) -> list[dict[str, Any]]:
    """Select source-only finite 3-anchor chart specifications (angle & square directions)."""
    refs = set(dag.record.get("references", ()))
    anchors = [i for i in range(1, len(dag.record["labels"]) + 1) if i not in refs][-3:]
    if len(anchors) != 3:
        return []
    return [{"direction": direction, "anchors": anchors, "pivots": None} for direction in ("angle", "square")]


def select_infinity_charts(dag: CutDAG) -> list[dict[str, Any]]:
    """Rank projective-infinity frames purely by bracket occurrence mass and valid kinematic samples."""
    import sympy as sp

    labels = dag.record["labels"]
    refs = set(dag.record.get("references", ()))
    physical = [i for i in range(1, len(labels) + 1) if i not in refs]
    if len(physical) < 3:
        return []

    slots = {label: i + 1 for i, label in enumerate(labels)}
    occurrences: Counter[int] = Counter({dag.root: 1})
    masses: dict[str, Counter[int]] = {"a": Counter(), "s": Counter()}
    for i in sorted(_reachable(dag), reverse=True):
        body = dag.nodes[i]
        repeats = min(100000, occurrences[i])
        if body["type"] == "bracket":
            for lab in body["labels"]:
                masses[body["kind"]][slots[lab]] += repeats
        elif body["type"] == "power":
            exp = body["exponent"]
            occurrences[body["base"]] += repeats * abs(exp) * (3 if exp < 0 else 1)
        else:
            for j in body.get("children", ()):
                occurrences[j] += repeats

    relations = dag.record["relations"]

    def row_rank(spinors: dict[str, tuple[Any, Any]]) -> int:
        return sp.Matrix(
            [
                [sp.Rational(w) * sp.Rational(spinors[lbl][c]) for w, lbl in zip(row, labels)]
                for row in relations
                for c in (0, 1)
            ]
        ).rank()

    typical_rank = row_rank({lbl: (1, sp.prime(21 + j)) for j, lbl in enumerate(labels)})
    rng = random.Random(20261201)
    samples = [_random_spinors(labels, relations, rng, lambda: None) for _ in range(4)]

    primary: list[dict[str, Any]] = []
    alternative: list[dict[str, Any]] = []
    for kind, direction in (("a", "angle"), ("s", "square")):
        choices = []
        for sample in samples:
            v = sample[kind]
            if row_rank(v) != typical_rank:
                continue

            def nonzero(a: int, b: int) -> bool:
                left, right = v[labels[a - 1]], v[labels[b - 1]]
                return left[0] * right[1] != left[1] * right[0]

            for a in physical:
                if not all(nonzero(a, i) for i in range(1, len(labels) + 1) if i != a):
                    continue
                for b, c in combinations((i for i in physical if i != a), 2):
                    if nonzero(b, c):
                        choices.append((-masses[kind][a], -masses[kind][b] - masses[kind][c], a, b, c))
        ranked = sorted(set(choices))
        if ranked:
            _, _, a, b, c = ranked[0]
            primary.append({"direction": direction, "infinity": a, "anchors": [b, c], "pivots": None})
            other = next((x for x in ranked[1:] if x[2] != a), ranked[1] if len(ranked) > 1 else None)
            if other:
                _, _, a, b, c = other
                alternative.append({"direction": direction, "infinity": a, "anchors": [b, c], "pivots": None})
    return primary + alternative


def pull_back_chart_guards(part: CutDAG, proof: dict[str, Any]) -> list[CutDAG]:
    """Independently validate map & homogeneity and pull back every open chart guard to ``part``."""
    import sympy as sp

    spec = proof["spec"]
    mapping = proof["map"]
    swapped = spec["direction"] == "square"
    working = involution(part)[0] if swapped else part
    if not proof.get("zero") or proof.get("prepared") != part.digest or proof.get("chart_body") != working.digest:
        raise ValueError("chart-zero proof does not bind to this DAG")

    degrees, weights = degrees_and_weights(working.record)
    if list(degrees) != proof["degrees"] or weights != proof["weights"]:
        raise ValueError("source is not in recorded homogeneous sector")
    labels = working.record["labels"]

    if "infinity" in spec:
        z, pivot = validate_infinity_map(working, spec, mapping)
        frame = inverse_infinity(
            labels,
            [i - 1 for i in mapping["free_columns"]],
            [spec["infinity"] - 1, *(i - 1 for i in spec["anchors"])],
            degrees,
            weights,
        )
        normalized_pivot = pivot.xreplace(dict(zip(z, frame["coordinates"][: len(labels)])))
        conditions = [frame["D"], frame["K"], frame["square_basis"], *frame["homogeneous_scales"], normalized_pivot]
    else:
        anchors = [i - 1 for i in spec["anchors"]]
        if (
            len(set(anchors)) != 3
            or any(not (0 <= i < len(labels)) for i in anchors)
            or proof["gauge"] != [{"index": i + 1, "value": v} for i, v in zip(anchors, (0, 1, -1))]
        ):
            raise ValueError("finite frame homogeneity/anchor metadata mismatch")
        validate_map(mapping, labels, working.record["relations"])
        variables = sp.symbols(f"z1:{len(labels) + 1}")
        fix = dict(zip((variables[i] for i in anchors), (0, 1, -1)))
        det = sp.sympify(decode(mapping["pivot_determinant"], variables)).subs(fix)
        if not det:
            raise ValueError("selected finite pivot vanishes identically")
        for row in mapping["coefficient_matrix"]:
            for val in row:
                if not sp.cancel(det * sp.sympify(decode(val, variables)).subs(fix)).is_polynomial(*variables):
                    raise ValueError("finite map denominator not covered by pivot determinant")
        frame = inverse(labels, [q - 1 for q in mapping["free_columns"]], anchors, degrees, weights)
        normalized_pivot = det.xreplace(dict(zip(variables, frame["coordinates"][: len(labels)])))
        conditions = [frame["D"], frame["K"], frame["square_basis"], *frame["homogeneous_scales"], normalized_pivot]
        conditions = [v.xreplace(frame["scale_expansions"]) for v in conditions]

    guards = [from_sympy(working, poly, frame["atoms"]) for poly in conditions]
    if swapped:
        guards = [restore(g) for g in guards]
    return list({g.digest: g for g in guards}.values())


def _run_chart_worker_inprocess(
    part: CutDAG,
    spec: dict[str, Any],
    work: Path,
    *,
    reconstruct: bool = False,
) -> tuple[dict[str, Any], CutDAG | None]:
    """Execute FLINT exact coordinate evaluation (and optional native bracket restoration)."""
    from spinor_mcts.evaluation import loop_minor_flint as engine  # type: ignore
    from spinor_mcts.evaluation.generic_native import restore as native_restore  # type: ignore
    from spinor_mcts.evaluation.loop_factor_refine import refine_record  # type: ignore
    from spinor_mcts.evaluation.loop_minor_factored import Factored  # type: ignore

    if spec["direction"] not in ("angle", "square"):
        raise ValueError("unknown chart direction")
    swapped = spec["direction"] == "square"
    working = involution(part)[0] if swapped else part
    degrees, weights = degrees_and_weights(working.record)

    src_path = work / "source.json"
    map_path = work / "map.json"
    out_path = work / "coordinate.json"
    raw = _encoded_record(working)
    src_path.write_bytes(raw)

    if "infinity" in spec:
        mapping, _ = build_map(raw, physical_infinity=spec["infinity"])
        validate_infinity_map(working, spec, mapping)
    else:
        mapping = _canonical_finite_map(working, raw, spec.get("pivots"))

    map_path.write_text(json.dumps(mapping, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    engine.Rational = Factored.fresh_context()
    engine.solve(
        src_path,
        map_path,
        out_path,
        angle_gauge=True,
        square_gauge=True,
        angle_gauge_indices=spec["anchors"],
    )
    res = json.loads(out_path.read_text(encoding="utf-8"))
    if res["little_group_weights"] != weights or not res["square_gauge"]:
        raise ValueError("exact chart did not retain homogeneous sector")
    if "infinity" in spec:
        expected_gauge = [{"index": i, "value": v} for i, v in zip(spec["anchors"], (0, 1))]
        if res["physical_infinity_index"] != spec["infinity"] or res["gauge"] != expected_gauge:
            raise ValueError("reported infinity chart coordinates mismatch")

    receipt = {
        "prepared": part.digest,
        "chart_body": working.digest,
        "spec": spec,
        "map": mapping,
        "gauge": res["gauge"],
        "degrees": list(degrees),
        "weights": weights,
        "zero": bool(res["exact_coordinate_zero"]),
    }

    candidate: CutDAG | None = None
    if reconstruct:
        if receipt["zero"]:
            b = Builder()
            candidate = b.export(part, b.zero)
        else:
            refined_path = work / "refined.json"
            refined_path.write_text(
                json.dumps(refine_record(out_path.read_bytes()), separators=(",", ":"), sort_keys=True),
                encoding="utf-8",
            )
            cand, _ = native_restore(src_path, refined_path, map_path, work / "native")
            candidate = restore(cand) if swapped else cand
    return receipt, candidate


def _run_chart_subprocess(
    part: CutDAG,
    spec: dict[str, Any],
    *,
    seconds: float,
    max_terms: int = 500000,
    reconstruct: bool = False,
) -> tuple[dict[str, Any] | None, CutDAG | None, str]:
    """Run ``_run_chart_worker_inprocess`` inside a bounded subprocess for strict wall & term caps."""
    pkg_parent = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory(prefix="spinor-inf-") as tmp:
        work = Path(tmp)
        inp = work / "part.json"
        rec_out = work / "receipt.json"
        cand_out = work / "candidate.json"
        inp.write_text(json.dumps(part.record, separators=(",", ":")), encoding="utf-8")

        bootstrap = (
            f"import json, sys; from pathlib import Path; "
            f"sys.path.insert(0, {pkg_parent!r}); "
            f"from spinor_simplify.core.dag import CutDAG; "
            f"from spinor_simplify.preprocess.infinity_elimination import _run_chart_worker_inprocess; "
            f"part = CutDAG(json.loads(Path({str(inp)!r}).read_text())); "
            f"rec, cand = _run_chart_worker_inprocess(part, json.loads({json.dumps(spec)!r}), Path({str(work)!r}), reconstruct={reconstruct!r}); "
            f"Path({str(rec_out)!r}).write_text(json.dumps(rec, separators=(',', ':'), sort_keys=True)); "
            f"(Path({str(cand_out)!r}).write_text(json.dumps(cand.record, separators=(',', ':'), sort_keys=True)) if cand is not None else None)"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-s", "-B", "-c", bootstrap],
                env=_arithmetic_env(max_terms=max_terms),
                capture_output=True,
                text=True,
                timeout=max(1.0, seconds),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, "timeout"
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1200:]
            return None, None, "capacity" if "polynomial capacity" in tail else f"error:{tail[-200:]}"
        receipt = json.loads(rec_out.read_text(encoding="utf-8"))
        cand = CutDAG(json.loads(cand_out.read_text(encoding="utf-8"))) if cand_out.exists() else None
        return receipt, cand, ("exact_zero" if receipt["zero"] else "exact_nonzero")


def simplify_parametric_infinity(
    source: CutDAG,
    *,
    total_seconds: float = 300.0,
    per_attempt_seconds: float = 90.0,
    max_terms: int = 500000,
    enable_closure: bool = True,
    closure_seconds: float = 45.0,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Run guarded finite/infinity chart parameter elimination + constant reconstruction + closure."""
    stop = min(deadline, time.monotonic() + total_seconds) if deadline is not None else time.monotonic() + total_seconds
    if not any(n["type"] == "parameter" for n in source.nodes):
        return source, {"schema": "infinity-chart-elimination-v1", "applied": False, "reason": "no_parameters"}

    # Step 1: Distributivity common-factor extraction on whole DAG
    ring_dag, ring_edges = ring_factor_loop(source, max_rounds=6, deadline=stop)

    # Step 2: Split by external parameters
    blocks = split_by_parameters(ring_dag, deadline=stop)
    if list(blocks.keys()) == [()]:
        return ring_dag, {"schema": "infinity-chart-elimination-v1", "applied": False, "reason": "no_parameters"}

    finite_specs = select_finite_frames(ring_dag)
    infinity_specs = select_infinity_charts(ring_dag)

    # Step 3: Probe non-constant parameter blocks in ascending structural cost order
    new_blocks: dict[ParamKey, CutDAG] = dict(blocks)
    zero_proofs: list[dict[str, Any]] = []
    param_keys = sorted((k for k in blocks if k), key=lambda k: (cost(blocks[k]), k))
    builder_zero = Builder()
    zero_dag = builder_zero.export(ring_dag, builder_zero.zero)

    for pkey in param_keys:
        if time.monotonic() >= stop - 5.0:
            break
        part = blocks[pkey]
        if _root_is_zero(part):
            new_blocks[pkey] = zero_dag
            continue
        body, partition = coupled_blocks(part)
        specs_to_try = [*finite_specs, *infinity_specs]
        for spec in specs_to_try:
            left = stop - time.monotonic()
            if left < 5.0:
                break
            rec, _, status = _run_chart_subprocess(
                body,
                spec,
                seconds=min(per_attempt_seconds, left),
                max_terms=max_terms,
                reconstruct=False,
            )
            if rec and rec["zero"]:
                try:
                    guards = pull_back_chart_guards(body, rec)
                except ValueError:
                    continue
                new_blocks[pkey] = zero_dag
                zero_proofs.append(
                    {
                        "parameter_monomial": [[name, exp] for name, exp in pkey],
                        "source_digest": part.digest,
                        "partition_sha256": partition["sha256"],
                        "receipt": rec,
                        "guard_digests": [g.digest for g in guards],
                    }
                )
                break
            if status == "exact_nonzero":
                break

    # Step 4: If constant block exists and we eliminated at least one parameter (or all), try infinity reconstruction + closure
    const_proof: dict[str, Any] | None = None
    closure_proof: dict[str, Any] | None = None
    const_reconstructed: CutDAG | None = None

    if () in blocks and time.monotonic() < stop - 10.0 and len(zero_proofs) == len(param_keys):
        const_part = blocks[()]
        const_before_m = cached_metric(const_part, min(stop, time.monotonic() + 10.0))
        const_body, const_partition = coupled_blocks(const_part)
        for spec in infinity_specs:
            left = stop - time.monotonic()
            if left < 8.0:
                break
            _, cand, status = _run_chart_subprocess(
                const_body,
                spec,
                seconds=min(per_attempt_seconds, left * 0.5),
                max_terms=max_terms,
                reconstruct=True,
            )
            if cand is None or status not in ("exact_zero", "exact_nonzero"):
                continue
            cand_m = cached_metric(cand, min(stop, time.monotonic() + 8.0))
            if metric_key(cand_m) >= metric_key(const_before_m):
                continue
            # Independently certify const_part - cand == 0 on a guarded chart
            try:
                delta = _difference_dag(const_part, cand)
            except ValueError:
                continue
            delta_body, delta_partition = coupled_blocks(delta)
            eq_rec, _, eq_status = _run_chart_subprocess(
                delta_body,
                spec,
                seconds=min(per_attempt_seconds, max(5.0, stop - time.monotonic())),
                max_terms=max_terms,
                reconstruct=False,
            )
            if eq_rec and eq_rec["zero"]:
                try:
                    eq_guards = pull_back_chart_guards(delta_body, eq_rec)
                except ValueError:
                    continue
                const_reconstructed = cand
                new_blocks[()] = cand
                const_proof = {
                    "source_digest": const_part.digest,
                    "candidate_digest": cand.digest,
                    "candidate": cand.record,
                    "delta_partition_sha256": delta_partition["sha256"],
                    "equality_receipt": eq_rec,
                    "guard_digests": [g.digest for g in eq_guards],
                }
                break

        # Step 5: Generic determinant closure + monomial repack on reconstructed constant
        if enable_closure and const_reconstructed is not None and time.monotonic() < stop - 4.0:
            try:
                c_lim = min(stop, time.monotonic() + closure_seconds)
                closed_end, c_proof = generic_closure_step(
                    const_reconstructed,
                    seconds=max(1.0, c_lim - time.monotonic()),
                    deadline=c_lim,
                )
                if metric_key(cached_metric(closed_end, min(stop, time.monotonic() + 8.0))) < metric_key(
                    cached_metric(const_reconstructed, min(stop, time.monotonic() + 8.0))
                ):
                    new_blocks[()] = closed_end
                    closure_proof = {
                        "source_digest": const_reconstructed.digest,
                        "endpoint_digest": closed_end.digest,
                        "endpoint": closed_end.record,
                        "proof": c_proof,
                    }
            except (TimeoutError, ValueError):
                pass

    # Decide final endpoint: parameter-eliminated reassembly vs ring_factor only
    if zero_proofs or const_proof is not None:
        endpoint = reassemble_from_parameters(ring_dag, new_blocks)
    elif ring_edges:
        endpoint = ring_dag
    else:
        return source, {"schema": "infinity-chart-elimination-v1", "applied": False, "reason": "no_gain"}

    if endpoint.digest == source.digest:
        return source, {"schema": "infinity-chart-elimination-v1", "applied": False, "reason": "unchanged"}

    proof = {
        "schema": "infinity-chart-elimination-v1",
        "applied": True,
        "ring_edges": ring_edges,
        "ring_digest": ring_dag.digest,
        "zero_proofs": zero_proofs,
        "constant_reconstruction": const_proof,
        "constant_closure": closure_proof,
        "max_terms": max_terms,
    }
    return endpoint, proof


def verify_infinity_elimination(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    *,
    deadline: float | None = None,
) -> tuple[list[CutDAG], list[CutDAG]]:
    """Independently replay ring factoring, chart-zero proofs, constant reconstruction, and closure.

    Returns ``(intermediate_dags, extra_guard_dags)``.
    """
    if proof.get("schema") != "infinity-chart-elimination-v1" or not proof.get("applied"):
        raise ValueError("invalid infinity_elimination proof schema")

    intermediates: list[CutDAG] = []
    guards: list[CutDAG] = []

    # 1. Replay ring_factor prefix
    cur = source
    for edge in proof.get("ring_edges", []):
        if edge["source"] != cur.digest:
            raise ValueError("infinity_elimination broken ring_factor chain")
        nxt = CutDAG(edge["endpoint"])
        verify_ring_factor_step(cur, nxt, edge["proof"], deadline=deadline)
        intermediates.append(nxt)
        cur = nxt
    if cur.digest != proof["ring_digest"]:
        raise ValueError("infinity_elimination ring digest mismatch")

    zero_proofs = proof.get("zero_proofs", [])
    const_proof = proof.get("constant_reconstruction")
    closure_proof = proof.get("constant_closure")
    max_terms = int(proof.get("max_terms", 500000))

    if not zero_proofs and const_proof is None:
        if cur.record != endpoint.record:
            raise ValueError("infinity_elimination ring-only endpoint differs")
        return intermediates, guards

    blocks = split_by_parameters(cur, deadline=deadline)
    verified_blocks: dict[ParamKey, CutDAG] = dict(blocks)
    builder_zero = Builder()
    zero_dag = builder_zero.export(cur, builder_zero.zero)

    # 2. Independently verify every claimed parameter-coefficient zero
    for row in zero_proofs:
        pkey: ParamKey = tuple((str(name), int(exp)) for name, exp in row["parameter_monomial"])
        if pkey not in blocks:
            raise ValueError(f"unexpected parameter monomial in infinity proof: {pkey}")
        part = blocks[pkey]
        if part.digest != row["source_digest"]:
            raise ValueError("infinity zero proof source digest mismatch")
        body, partition = coupled_blocks(part)
        if partition["sha256"] != row["partition_sha256"]:
            raise ValueError("infinity zero proof partition sha256 mismatch")
        rec = row["receipt"]
        # Re-run exact FLINT coordinate check to guarantee non-forgery
        left = (deadline - time.monotonic()) if deadline is not None else 120.0
        fresh_rec, _, status = _run_chart_subprocess(
            body,
            rec["spec"],
            seconds=max(10.0, min(120.0, left)),
            max_terms=max_terms,
            reconstruct=False,
        )
        if fresh_rec is None or not fresh_rec["zero"] or status != "exact_zero":
            raise ValueError(f"independent FLINT zero replay failed for parameter {pkey}: {status}")
        pulled = pull_back_chart_guards(body, fresh_rec)
        guards.extend(pulled)
        intermediates.extend([part, body])
        verified_blocks[pkey] = zero_dag

    # 3. Independently verify constant-block reconstruction if present
    if const_proof is not None:
        const_part = blocks[()]
        if const_part.digest != const_proof["source_digest"]:
            raise ValueError("constant reconstruction source digest mismatch")
        cand = CutDAG(const_proof["candidate"])
        if cand.digest != const_proof["candidate_digest"]:
            raise ValueError("constant reconstruction candidate digest mismatch")
        delta = _difference_dag(const_part, cand)
        delta_body, delta_partition = coupled_blocks(delta)
        if delta_partition["sha256"] != const_proof["delta_partition_sha256"]:
            raise ValueError("constant reconstruction delta partition mismatch")
        eq_rec = const_proof["equality_receipt"]
        left = (deadline - time.monotonic()) if deadline is not None else 120.0
        fresh_eq, _, status = _run_chart_subprocess(
            delta_body,
            eq_rec["spec"],
            seconds=max(10.0, min(120.0, left)),
            max_terms=max_terms,
            reconstruct=False,
        )
        if fresh_eq is None or not fresh_eq["zero"] or status != "exact_zero":
            raise ValueError(f"independent FLINT constant-difference zero replay failed: {status}")
        guards.extend(pull_back_chart_guards(delta_body, fresh_eq))
        intermediates.extend([const_part, cand, delta, delta_body])
        verified_blocks[()] = cand

    # 4. Independently verify post-reconstruction generic determinant closure if present
    if closure_proof is not None:
        c_src = verified_blocks[()]
        if c_src.digest != closure_proof["source_digest"]:
            raise ValueError("constant closure source digest mismatch")
        c_end = CutDAG(closure_proof["endpoint"])
        if c_end.digest != closure_proof["endpoint_digest"]:
            raise ValueError("constant closure endpoint digest mismatch")
        c_inter, c_guards = verify_generic_closure_step(c_src, c_end, closure_proof["proof"], deadline=deadline)
        intermediates.extend(c_inter)
        guards.extend(c_guards)
        verified_blocks[()] = c_end

    rebuilt = reassemble_from_parameters(cur, verified_blocks)
    if rebuilt.record != endpoint.record:
        raise ValueError("infinity_elimination reassembled endpoint differs")
    return intermediates, guards
