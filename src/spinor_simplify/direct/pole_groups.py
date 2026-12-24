"""Existing-pole-group exact rational normalization and generic determinant closure.

Partitions a single-relation spinor DAG strictly by its existing composite
denominator factors (via ``split_composite_groups``), simplifies each pole
group locally using grouped contractions, FLINT ``exact_chart``, and optional
generic determinant closure (``generic_closure``), and optionally merges
adjacent pole groups that share composite poles when spurious poles cancel.

No process, helicity, BCFW, CSW, Parke-Taylor, or R-invariant template is ever
consulted.  Every accepted transformation emits a complete replayable proof.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, digest, measure_laurent, metric_key
from spinor_simplify.direct.exact_chart import exact_chart_transform
from spinor_simplify.preprocess.grouped_contraction import grouped_transform, split_composite_groups
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore
from spinor_mcts.evaluation import generic_closure  # type: ignore
from spinor_simplify.core.kernel.bracket_contractions import _encode  # type: ignore


def repack_monomial(dag: CutDAG, *, deadline: float | None = None) -> CutDAG:
    """Repack a single-term Laurent expression into a canonical product of bracket powers."""
    limit = deadline if deadline is not None else time.monotonic() + 15.0
    try:
        terms = measure_laurent(dag, deadline=limit)
    except (ValueError, RuntimeError, TimeoutError):
        return dag
    builder = Builder()
    if not terms:
        return builder.export(dag, builder.zero)
    if len(terms) != 1:
        return dag
    (powers, coefficient), = terms.items()
    records = []
    for token, power in powers:
        try:
            kind, a, c = json.loads(token)
        except (ValueError, TypeError):
            return dag
        if kind not in ("a", "s"):
            return dag
        records.append(builder.power(builder.intern({"type": "bracket", "kind": kind, "labels": [a, c]}), power))
    return builder.export(dag, builder.mul([builder.rat(coefficient), *records]))


def generic_closure_step(
    source: CutDAG,
    *,
    seconds: float = 35.0,
    maximum_steps: int = 64,
    maximum_candidates: int = 30000,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Run generic determinant closure + exact monomial repacking with strict ``(T, C)`` gating."""
    limit = min(deadline, time.monotonic() + seconds) if deadline is not None else time.monotonic() + seconds
    budget = max(0.5, limit - time.monotonic())
    closed, proof = generic_closure.execute(
        source,
        seconds=budget,
        maximum_steps=maximum_steps,
        maximum_candidates=maximum_candidates,
    )
    endpoint = repack_monomial(closed, deadline=min(limit, time.monotonic() + 10.0))
    return endpoint, {
        "schema": "generic-determinant-closure-v1",
        "closure": proof,
        "closed": closed.record,
    }


def verify_generic_closure_step(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    *,
    deadline: float | None = None,
) -> tuple[list[CutDAG], list[CutDAG]]:
    """Independently replay ``generic_closure`` events and optional monomial repack.

    Returns ``(intermediate_dags, extra_guard_dags)``.
    """
    if proof.get("schema") != "generic-determinant-closure-v1":
        raise ValueError("invalid generic_closure proof schema")
    closure = proof["closure"]
    closed = generic_closure.replay(source, closure)
    if closed.record != proof["closed"]:
        raise ValueError("generic_closure replay endpoint differs")

    intermediates: list[CutDAG] = []
    cursor = source
    for event in closure.get("events", []):
        sub = {
            "schema": closure["schema"],
            "source": event["source"],
            "endpoint": event["endpoint"],
            "events": [event],
            "intermediate_guards": sorted(set(event["proof"]["domain"])),
        }
        cursor = generic_closure.replay(cursor, sub)
        intermediates.append(cursor)
    if cursor.digest != closed.digest:
        raise ValueError("generic_closure intermediate chain mismatch")

    carrier = generic_closure.guard_dag(source, closure)
    if carrier is not None:
        intermediates.append(carrier)

    if endpoint.digest != closed.digest:
        lim = deadline if deadline is not None else time.monotonic() + 30.0
        if measure_laurent(endpoint, deadline=lim) != measure_laurent(closed, deadline=lim):
            raise ValueError("generic_closure monomial repack Laurent mismatch")
    intermediates.append(closed)
    return intermediates, []


def partition_pole_groups(source: CutDAG, *, deadline: float | None = None) -> tuple[dict[str, CutDAG], dict[str, tuple[str, ...]]]:
    """Partition ``source`` by its exact composite denominator signatures."""
    atoms, _, _, _, composite, groups = split_composite_groups(source, deadline=deadline)
    builder = Builder()
    bs = [builder.intern({"type": "bracket", "kind": k, "labels": [a, b]}) for k, a, b in atoms]
    bases: dict[str, int] = {}
    for token, (base, content) in composite.items():
        idx = builder.import_dag(base)[base.root]
        bases[token] = builder.mul([builder.rat(1 / content), idx])
    result: dict[str, CutDAG] = {}
    signatures: dict[str, tuple[str, ...]] = {}
    for signature, powers in sorted(groups.items()):
        root = builder.mul([_encode(builder, bs, powers), *(builder.power(bases[t], ex) for t, ex in signature)])
        key = digest(signature)
        result[key] = builder.export(source, root)
        signatures[key] = tuple(t for t, _ in signature)
    return result, signatures


def combine_dags(template: CutDAG, parts: list[CutDAG]) -> CutDAG:
    """Sum a list of CutDAG parts under ``template``'s constraint system."""
    builder = Builder()
    return builder.export(template, builder.add(builder.import_dag(sub)[sub.root] for sub in parts))


def _simplify_one_group(
    part: CutDAG,
    *,
    allow_closure: bool,
    group_seconds: float,
    closure_seconds: float,
    deadline: float,
) -> tuple[CutDAG, list[dict[str, Any]]]:
    substeps: list[dict[str, Any]] = []
    cur = part
    group_end = min(deadline, time.monotonic() + group_seconds)

    # 1. Local grouped Schouten/momentum contractions
    for _ in range(4):
        if time.monotonic() >= group_end - 2.0:
            break
        moved = False
        for method in ("schouten", "momentum"):
            step_end = min(group_end, time.monotonic() + 5.0)
            try:
                cand, proof = grouped_transform(cur, deadline=step_end, method=method)
                if metric_key(cached_metric(cand, step_end)) < metric_key(cached_metric(cur, step_end)):
                    substeps.append(
                        {
                            "kind": "direct",
                            "method": method,
                            "source": cur.digest,
                            "endpoint": cand.record,
                            "proof": proof,
                        }
                    )
                    cur = cand
                    moved = True
            except (TimeoutError, MetricUnavailable, ValueError):
                pass
        if not moved:
            break

    # 2. Local FLINT two-basis exact_chart
    if len(cur.record["relations"]) == 1 and 4 <= len(cur.record["labels"]) <= 8 and time.monotonic() < group_end - 1.0:
        cur_m = cached_metric(cur, min(group_end, time.monotonic() + 3.0))
        if cur_m["T"] is None or cur_m["T"] > 1:
            try:
                chart_end = min(group_end, time.monotonic() + 25.0)
                cand, proof = exact_chart_transform(cur, deadline=chart_end)
                # Optionally follow with generic_closure before judging if closure helps compress the chart candidate
                if metric_key(cached_metric(cand, chart_end)) < metric_key(cur_m):
                    substeps.append(
                        {
                            "kind": "direct",
                            "method": "exact_chart",
                            "source": cur.digest,
                            "endpoint": cand.record,
                            "proof": proof,
                        }
                    )
                    cur = cand
            except (TimeoutError, MetricUnavailable, ValueError):
                pass

    # 3. Optional generic determinant closure on the group endpoint
    if allow_closure and time.monotonic() < group_end - 1.0:
        cur_m = cached_metric(cur, min(group_end, time.monotonic() + 3.0))
        if cur_m["T"] is None or cur_m["T"] > 1:
            try:
                c_lim = min(group_end, time.monotonic() + closure_seconds)
                cand, c_proof = generic_closure_step(cur, seconds=max(0.5, c_lim - time.monotonic()), deadline=c_lim)
                if c_proof["closure"].get("events") and metric_key(cached_metric(cand, c_lim)) < metric_key(cur_m):
                    substeps.append(
                        {
                            "kind": "direct",
                            "method": "generic_closure",
                            "source": cur.digest,
                            "endpoint": cand.record,
                            "proof": c_proof,
                        }
                    )
                    cur = cand
            except (TimeoutError, MetricUnavailable, ValueError):
                pass

    return cur, substeps


def pole_group_simplify(
    source: CutDAG,
    *,
    seconds: float = 180.0,
    allow_generic_closure: bool = True,
    closure_seconds: float = 20.0,
    max_groups: int = 48,
    pairwise_merge: bool = False,
    deadline: float | None = None,
) -> tuple[CutDAG, dict[str, Any]]:
    """Partition ``source`` by existing composite denominators and simplify each group locally."""
    if len(source.record["relations"]) != 1 or not (4 <= len(source.record["labels"]) <= 8):
        raise ValueError("pole_groups requires 4 to 8 labels and a single momentum relation")
    if any(n["type"] == "parameter" for n in source.nodes):
        raise ValueError("pole_groups does not operate on parametric DAGs")

    stop = min(deadline, time.monotonic() + seconds) if deadline is not None else time.monotonic() + seconds
    source_blocks, signatures = partition_pole_groups(source, deadline=stop)
    if not (2 <= len(source_blocks) <= max_groups):
        raise ValueError(f"pole_groups requires between 2 and {max_groups} groups, got {len(source_blocks)}")

    recombined = combine_dags(source, list(source_blocks.values()))
    if measure_laurent(recombined, deadline=stop) != measure_laurent(source, deadline=stop):
        raise ValueError("pole_groups source Laurent partition check failed")

    # Sort groups by largest cost/size first, allocating fair time slice per group
    ordered_keys = sorted(source_blocks.keys())
    per_group_s = max(10.0, (stop - time.monotonic()) / max(1, len(ordered_keys)))

    proposed: dict[str, CutDAG] = {}
    group_receipts: list[dict[str, Any]] = []
    any_changed = False

    for key in ordered_keys:
        if time.monotonic() >= stop - 1.5:
            part = source_blocks[key]
            proposed[key] = part
            part_m = cached_metric(part, time.monotonic() + 3.0)
            group_receipts.append({"group": key, "source": part_m, "endpoint": part_m, "substeps": []})
            continue
        part = source_blocks[key]
        end_part, substeps = _simplify_one_group(
            part,
            allow_closure=allow_generic_closure,
            group_seconds=per_group_s,
            closure_seconds=closure_seconds,
            deadline=stop,
        )
        if end_part.digest != part.digest:
            any_changed = True
        proposed[key] = end_part
        group_receipts.append(
            {
                "group": key,
                "source": cached_metric(part, time.monotonic() + 3.0),
                "endpoint": cached_metric(end_part, time.monotonic() + 3.0),
                "substeps": substeps,
            }
        )

    # Optional pairwise spurious-pole merge across adjacent groups sharing composite poles
    pair_merges: list[dict[str, Any]] = []
    active = dict(proposed)
    if pairwise_merge and time.monotonic() < stop - 8.0:
        used_keys: set[str] = set()
        candidates: list[tuple[int, str, str]] = []
        keys_list = sorted(active.keys())
        for i, ka in enumerate(keys_list):
            sa = set(signatures[ka])
            if not sa:
                continue
            for kb in keys_list[i + 1 :]:
                shared = len(sa & set(signatures[kb]))
                if shared >= 1:
                    candidates.append((shared, ka, kb))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, ka, kb in candidates[:8]:
            if time.monotonic() >= stop - 5.0:
                break
            if ka in used_keys or kb in used_keys:
                continue
            pair_dag = combine_dags(source, [active[ka], active[kb]])
            pair_before = cached_metric(pair_dag, min(stop, time.monotonic() + 3.0))
            try:
                pair_end, pair_sub = _simplify_one_group(
                    pair_dag,
                    allow_closure=allow_generic_closure,
                    group_seconds=min(20.0, stop - time.monotonic()),
                    closure_seconds=min(10.0, closure_seconds),
                    deadline=stop,
                )
                pair_after = cached_metric(pair_end, min(stop, time.monotonic() + 3.0))
                if pair_sub and metric_key(pair_after) < metric_key(pair_before):
                    used_keys.add(ka)
                    used_keys.add(kb)
                    del active[ka]
                    del active[kb]
                    merged_key = digest([ka, kb])
                    active[merged_key] = pair_end
                    any_changed = True
                    pair_merges.append(
                        {
                            "groups": [ka, kb],
                            "merged_key": merged_key,
                            "source_digest": pair_dag.digest,
                            "endpoint_digest": pair_end.digest,
                            "substeps": pair_sub,
                        }
                    )
            except (TimeoutError, MetricUnavailable, ValueError):
                pass

    if not any_changed:
        return source, {"schema": "pole-group-exact-v1", "applied": False, "groups": []}

    final_parts = [active[k] for k in sorted(active.keys())]
    endpoint = combine_dags(source, final_parts)
    proof = {
        "schema": "pole-group-exact-v1",
        "applied": True,
        "groups_total": len(source_blocks),
        "groups": group_receipts,
        "pair_merges": pair_merges,
    }
    return endpoint, proof


def verify_pole_group_step(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    replay_substeps: Callable[[CutDAG, list[dict[str, Any]], float | None], tuple[CutDAG, list[CutDAG]]],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently replay composite-pole partitioning, every group's substeps, and reassembly."""
    if proof.get("schema") != "pole-group-exact-v1" or not proof.get("applied"):
        raise ValueError("invalid pole_groups proof schema")
    source_blocks, _ = partition_pole_groups(source, deadline=deadline)
    recombined = combine_dags(source, list(source_blocks.values()))
    if measure_laurent(recombined, deadline=deadline) != measure_laurent(source, deadline=deadline):
        raise ValueError("pole_groups source Laurent partition mismatch")

    checked: dict[str, CutDAG] = {}
    extra_guards: list[CutDAG] = []
    for row in proof["groups"]:
        key = row["group"]
        if key in checked or key not in source_blocks:
            raise ValueError(f"invalid or duplicate pole group key: {key}")
        if source_blocks[key].digest != row["source"]["digest"]:
            raise ValueError("pole group source digest mismatch")
        part_end, part_guards = replay_substeps(source_blocks[key], row["substeps"], deadline)
        if part_end.digest != row["endpoint"]["digest"]:
            raise ValueError("pole group replayed endpoint digest mismatch")
        checked[key] = part_end
        extra_guards.extend(part_guards)

    if set(checked.keys()) != set(source_blocks.keys()):
        raise ValueError("pole group partition incomplete")

    active = dict(checked)
    for merge in proof.get("pair_merges", []):
        ka, kb = merge["groups"]
        if ka not in active or kb not in active:
            raise ValueError("pole group pair_merge references missing group")
        pair_dag = combine_dags(source, [active[ka], active[kb]])
        if pair_dag.digest != merge["source_digest"]:
            raise ValueError("pole group pair_merge source digest mismatch")
        pair_end, pair_guards = replay_substeps(pair_dag, merge["substeps"], deadline)
        if pair_end.digest != merge["endpoint_digest"]:
            raise ValueError("pole group pair_merge endpoint digest mismatch")
        del active[ka]
        del active[kb]
        active[merge["merged_key"]] = pair_end
        extra_guards.extend(pair_guards)

    rebuilt = combine_dags(source, [active[k] for k in sorted(active.keys())])
    if rebuilt.record != endpoint.record:
        raise ValueError("pole_groups reassembled endpoint differs")
    return extra_guards
