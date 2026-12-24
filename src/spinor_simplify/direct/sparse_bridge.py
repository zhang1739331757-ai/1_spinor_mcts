"""Opt-in direct reduction of parameter-free cuts with several momentum relations."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, measure_laurent
from spinor_simplify.core.packet import reject_hints, validate_and_strip_packet


def validate_input(packet, cfg, verify):
    """Apply the file input checks to direct Python calls as well."""
    if cfg.verify_after_solve is not True or (verify is not None and verify is not True):
        raise ValueError("sparse reductions require independent verification")
    for value in (cfg.total_seconds, cfg.verify_seconds, cfg.direct.sparse_step_seconds,
                  cfg.preprocess.sparse_zero_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid sparse budget")
    cap = cfg.preprocess.sparse_zero_cap
    if type(cap) is not int or not 1 <= cap <= 16_000_000:
        raise ValueError("invalid sparse zero cap")
    raw = packet.to_record()
    reject_hints(cfg.to_dict())
    validated = validate_and_strip_packet(raw, source_sha256=packet.source_sha256)
    fields = dict(add={"children"}, multiply={"children"}, power={"base", "exponent"},
                  bracket={"kind", "labels"}, rational={"numerator", "denominator"}, parameter={"name"})
    for d in [raw["source_dag"], *raw["source_nonzero_guards"]]:
        if set(d) - {"schema", "labels", "relations", "references", "root", "nodes"}:
            raise ValueError("unexpected sparse input DAG keys")
        if any(set(n) != {"type"} | fields.get(n["type"], set()) or n["type"] not in fields
               for n in d["nodes"]):
            raise ValueError("unexpected sparse input node fields")
    return validated


def _applicable(dag):
    return len(dag.record["relations"]) > 1 and not any(n["type"] == "parameter" for n in dag.nodes)


def sparse_metric(dag, limit):
    """Use the same expanded Laurent limits as sparse_chart.reduce_delayed."""
    m = cached_metric(dag, deadline=limit)
    if m["T"] is None:
        m["T"] = len(measure_laurent(dag, deadline=limit, cap=180_000, work_cap=36_000_000))
    return m


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("sparse chart budget exhausted")
    return left


def _worker():
    from spinor_simplify.direct.sparse_chart import reduce_delayed, refine_residual
    job = json.load(sys.stdin)
    func = {"sparse_delayed": reduce_delayed, "sparse_refine": refine_residual}[job["method"]]
    result, proof = func(CutDAG(job["dag"]), seconds=_remaining(job["deadline"]))
    json.dump([result.record, proof] if proof else None, sys.stdout, separators=(",", ":"))


def _candidate(current, method, deadline):
    # A single FLINT operation can outlast the cooperative clock check. Charge
    # startup and data transfer, killing the worker on expiry of this step.
    data = json.dumps(dict(dag=current.record, method=method, deadline=deadline)).encode()
    bootstrap = ("import sys; sys.path.insert(0,sys.argv[1]); "
                 "from spinor_simplify.direct.sparse_bridge import _worker; _worker()")
    command = [sys.executable, "-s", "-B", "-c", bootstrap, str(Path(__file__).resolve().parents[2])]
    proc = subprocess.run(command, input=data, capture_output=True, timeout=_remaining(deadline))
    if proc.returncode:
        raise RuntimeError(f"sparse worker {proc.returncode}: {proc.stderr[-240:].decode(errors='replace')}")
    result = json.loads(proc.stdout)
    if result:
        return CutDAG(result[0]), result[1]
    return current, None


def run_sparse(current, stages, log, *, deadline, seconds):
    """Spend only the remaining solve budget and retain the prefix on failure."""
    if not _applicable(current):
        return current
    for method in ("sparse_delayed", "sparse_refine"):
        start = time.monotonic()
        limit = min(deadline, start + seconds)
        row = dict(method=method, source=current.digest, used=False)
        try:
            _remaining(limit)
            before = sparse_metric(current, limit)
            row["source"] = before
            if before["T"] is None or before["T"] <= 1:
                break
            candidate, proof = _candidate(current, method, limit)
            after = sparse_metric(candidate, limit)
            _remaining(limit)
            row["candidate"] = after
            if (proof and candidate.constraints == current.constraints and _applicable(candidate)
                    and proof["source"] == current.digest and proof["endpoint"] == candidate.digest
                    and after["T"] is not None and proof["terms"] == after["T"] < before["T"]):
                stages.append(dict(kind="direct", method=method, source=current.digest,
                                   endpoint=candidate.record, proof=proof))
                current = candidate
                row["used"] = True
            else:
                row["reason"] = "no certified improving candidate within limits"
        except (ArithmeticError, MetricUnavailable, RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
            row["reason"] = type(exc).__name__ + " " + str(exc)[:240]
        log.append(dict(row, seconds=time.monotonic() - start))
        if time.monotonic() >= deadline:
            break
    return current


def verify_sparse(current, endpoint, step, *, deadline):
    """Check strict term improvement and reconstruct the exact chart difference."""
    from spinor_simplify.direct.sparse_chart import verify_delayed
    if (step["kind"] != "direct" or set(step) != {"source", "endpoint", "kind", "method", "proof"}
            or not _applicable(current) or not _applicable(endpoint)):
        raise ValueError("invalid sparse step")
    limit = deadline if deadline is not None else time.monotonic() + 240
    proof = step["proof"]
    cap = {"sparse_delayed": 13_000_000, "sparse_refine": 1_000_000}[step["method"]]
    before = sparse_metric(current, limit)["T"]
    after = sparse_metric(endpoint, limit)["T"]
    if (proof.get("cap") != cap or before is None or after is None
            or proof.get("terms") != after or after >= before):
        raise ValueError("invalid sparse step metrics or cap")
    gates = verify_delayed(current, endpoint, proof, seconds=_remaining(limit))
    _remaining(limit)
    return gates
