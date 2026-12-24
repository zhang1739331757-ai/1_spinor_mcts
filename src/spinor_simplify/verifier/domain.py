"""Exact rational common-domain witness verification and sealed-run audit."""
from __future__ import annotations

from fractions import Fraction as Q
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, compact_text, digest, metric as measure_dag
from spinor_simplify.core.packet import SourcePacket, load_packet
from spinor_simplify.verifier.replay import replay_edges
from spinor_egraph_mcts.domain_witness import _random_spinors, _reachable, common_point  # type: ignore

STANDARD_SCALAR_PARAMS = {f"x1[{i}]" for i in range(1, 6)}


def _eval_with_custom_params(dag: CutDAG, spinors: dict[str, Any], scalar_params: dict[str, Q]) -> list[Q | None]:
    reachable = _reachable(dag)
    values: list[Q | None] = []
    for idx, node in enumerate(dag.nodes):
        if idx not in reachable:
            values.append(None)
            continue
        kind = node["type"]
        if kind == "rational":
            val = Q(node["numerator"]) / Q(node["denominator"])
        elif kind == "bracket":
            a, b = (spinors[node["kind"]][p] for p in node["labels"])
            val = a[0] * b[1] - a[1] * b[0]
            if node["kind"] == "a":
                val = -val
        elif kind == "parameter":
            val = scalar_params[node["name"]]
        elif kind == "power":
            val = values[node["base"]] ** node["exponent"]  # type: ignore[operator]
        elif kind == "add":
            val = sum((values[i] for i in node["children"]), Q(0))  # type: ignore[misc]
        elif kind == "multiply":
            val = Q(1)
            for i in node["children"]:
                val *= values[i]  # type: ignore[operator]
        else:
            raise ValueError(f"unsupported node type during domain check: {kind}")
        values.append(val)
    return values


def _custom_param_common_point(dags: list[CutDAG], guards: list[CutDAG], param_names: list[str]) -> dict[str, Any]:
    all_dags = {d.digest: d for d in [*dags, *guards]}
    source = next(iter(all_dags.values()))
    labels = source.record["labels"]
    rows = source.record["relations"]
    reachable = {k: _reachable(d) for k, d in all_dags.items()}
    rng = random.Random(20261130)
    scalar_rng = random.Random(20261131)

    for attempt in range(1, 65):
        try:
            sp = _random_spinors(labels, rows, rng, lambda: None)
            scalar_point = {name: Q(scalar_rng.randint(1, 31)) for name in param_names}
            evaluated = {k: _eval_with_custom_params(d, sp, scalar_point) for k, d in all_dags.items()}
            for row in rows:
                for a in range(2):
                    for b in range(2):
                        if sum((Q(q) * sp["a"][p][a] * sp["s"][p][b] for p, q in zip(labels, row)), Q(0)) != 0:
                            raise ValueError("momentum conservation violated")
            conditions = [
                evaluated[k][d.nodes[i]["base"]]
                for k, d in all_dags.items()
                for i in sorted(reachable[k])
                if d.nodes[i]["type"] == "power" and d.nodes[i]["exponent"] < 0
            ]
            conditions += [evaluated[g.digest][g.root] for g in guards]
            if any(not x for x in conditions):
                continue
            return {
                "accepted": True,
                "attempt": attempt,
                "complete_nonzero_conditions": len(conditions),
                "condition_values_sha256": digest([str(x) for x in conditions]),
                "spinors": {k: {p: [str(x) for x in pair] for p, pair in v.items()} for k, v in sp.items()},
                "scalar_parameters": {k: str(v) for k, v in scalar_point.items()},
                "bracket_convention": "native physical chart: angle=-det(lambda), square=det(tilde)",
                "exact_common_domain_nonempty": True,
                "identity_verified_by_this_point": False,
                "physical_certified": False,
                "complete_chart_conditions_checked": 0,
                "source_guard_dags_checked": len(all_dags),
            }
        except ZeroDivisionError:
            continue
    raise ValueError("no exact common rational point found for custom-parameter DAGs")


def verify_path_and_domain(
    packet: SourcePacket,
    edges: list[dict[str, Any]],
    *,
    seconds: float = 90.0,
) -> dict[str, Any]:
    """Replay every simplification step symbolically and witness nonemptiness of the common domain."""
    deadline = time.monotonic() + seconds
    final_dag, visited_dags, extra_guards, domains = replay_edges(
        packet.source_dag,
        edges,
        deadline=deadline,
    )
    all_guards = [CutDAG(raw) for raw in packet.source_nonzero_guards] + extra_guards

    param_names = sorted(
        {
            n["name"]
            for d in [*visited_dags, *all_guards]
            for n in d.nodes
            if n["type"] == "parameter"
        }
    )
    if all(name in STANDARD_SCALAR_PARAMS for name in param_names):
        witness = common_point(domains, visited_dags, all_guards)
    else:
        if domains:
            raise ValueError("projective domains with custom scalar parameter names are unsupported")
        witness = _custom_param_common_point(visited_dags, all_guards, param_names)

    metric_deadline = min(deadline, time.monotonic() + max(5.0, min(20.0, seconds * 0.25)))
    replayed_source_metric = measure_dag(packet.source_dag, deadline=metric_deadline)
    replayed_endpoint_metric = measure_dag(final_dag, deadline=metric_deadline)
    witness.update(
        selected_steps=len(edges),
        source_digest=packet.source_dag.digest,
        replayed_endpoint=final_dag.digest,
        replayed_endpoint_text=compact_text(final_dag),
        replayed_source_metric=replayed_source_metric,
        replayed_endpoint_metric=replayed_endpoint_metric,
    )
    return witness


def _verify_metric_block(label: str, claimed: Any, actual: dict[str, Any]) -> None:
    """Verify claimed T/C/digest in SEALED.json against recomputed values."""
    if not isinstance(claimed, dict):
        raise ValueError(f"SEALED.json {label} metric block is missing or invalid")
    if claimed.get("digest") != actual["digest"]:
        raise ValueError(f"SEALED.json {label} digest differs from replayed expression")
    if claimed.get("C") != actual["C"]:
        raise ValueError(
            f"SEALED.json {label} structural complexity C differs from replayed expression "
            f"(sealed={claimed.get('C')}, replayed={actual['C']})"
        )
    claimed_t = claimed.get("T")
    actual_t = actual.get("T")
    if actual_t is not None and claimed_t != actual_t:
        raise ValueError(
            f"SEALED.json {label} term count T differs from replayed expression "
            f"(sealed={claimed_t}, replayed={actual_t})"
        )
    if actual_t is None and claimed_t is not None:
        raise ValueError(
            f"SEALED.json {label} claims finite term count T={claimed_t}, "
            "but independent replay could not confirm a finite term count within cap"
        )


def audit_sealed_run(work_dir: str | Path, source_path: str | Path, *, seconds: float = 90.0) -> dict[str, Any]:
    """Freshly audit a sealed output directory against its complete original source packet.

    Enforces fail-closed cryptographic binding across:
      - raw source file bytes (``source_file_sha256``),
      - canonical packet digest including all original nonzero guards (``source_canonical_packet_sha256`` & ``source_guards_sha256``),
      - sealed path bytes (``selected_path_sha256``), and
      - replayed endpoint digest (``endpoint.digest``).
    """
    work = Path(work_dir)
    source = Path(source_path)
    seal_path = work / "SEALED.json"
    edges_path = work / "SELECTED_PATH.json.gz"
    pins_path = work / "INPUTS_AND_CODE.json"

    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if pins_path.is_file():
        pins = json.loads(pins_path.read_bytes())
        if str(source) in pins and pins[str(source)] != source_sha:
            raise ValueError("source bytes differ from launch pin")

    packet = load_packet(source)
    sealed = json.loads(seal_path.read_bytes())
    edges_bytes = edges_path.read_bytes()
    actual_path_sha = hashlib.sha256(edges_bytes).hexdigest()

    # Mandatory cryptographic binding checks (fail closed on any altered guard, source, or path)
    binding = sealed.get("source_binding")
    if not isinstance(binding, dict):
        raise ValueError("SEALED.json missing mandatory source_binding block")
    has_raw_file_sha = binding.get("source_file_sha256") is not None
    if has_raw_file_sha and binding["source_file_sha256"] != source_sha:
        raise ValueError("source file SHA-256 differs from SEALED.json source_binding")
    if binding.get("source_canonical_packet_sha256") != packet.canonical_packet_sha256:
        raise ValueError("source canonical packet (DAG/guards/topology) differs from SEALED.json")
    if binding.get("source_guards_sha256") != packet.guards_sha256:
        raise ValueError("source_nonzero_guards differ from SEALED.json")
    if binding.get("source_guard_count") != len(packet.source_nonzero_guards):
        raise ValueError("source_nonzero_guards count differs from SEALED.json")
    if binding.get("source_dag_digest") != packet.source_dag.digest:
        raise ValueError("source_dag digest differs from SEALED.json")
    if sealed.get("selected_path_sha256") != actual_path_sha:
        raise ValueError("SELECTED_PATH.json.gz SHA-256 differs from SEALED.json")

    edges = json.loads(gzip.decompress(edges_bytes))
    result = verify_path_and_domain(packet, edges, seconds=seconds)
    result.update(
        seal_sha256=hashlib.sha256(seal_path.read_bytes()).hexdigest(),
        path_sha256=actual_path_sha,
        source_sha256=source_sha,
        source_canonical_packet_sha256=packet.canonical_packet_sha256,
        source_guards_sha256=packet.guards_sha256,
        canonical_source_binding_verified=True,
        raw_source_file_sha256_verified=(True if has_raw_file_sha else None),
        full_source_binding_verified=bool(has_raw_file_sha),
    )
    if result["replayed_endpoint"] != sealed["endpoint"]["digest"]:
        raise ValueError("replayed endpoint digest differs from SEALED.json")
    if "endpoint_text" in sealed and sealed["endpoint_text"] != result["replayed_endpoint_text"]:
        raise ValueError("SEALED.json endpoint_text differs from replayed endpoint")
    _verify_metric_block("endpoint", sealed.get("endpoint"), result["replayed_endpoint_metric"])
    attr = sealed.get("attribution")
    if isinstance(attr, dict):
        if "source" in attr:
            _verify_metric_block("attribution.source", attr.get("source"), result["replayed_source_metric"])
        if "endpoint" in attr:
            _verify_metric_block("attribution.endpoint", attr.get("endpoint"), result["replayed_endpoint_metric"])
    result["endpoint_metrics_verified"] = True
    result["source_metrics_verified"] = True

    (work / "PATH_AUDIT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
