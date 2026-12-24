"""One-player search on disjoint sums already present in a parametric cut.

Subexpressions retain all original momentum rows. Neither parameter cancellation
nor a small value of the full Laurent term count is assumed. The outer objective
is a strict reduction of expanded structural C, including repeated uses.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, cost, fragment
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.search.zero import _resolve_zero_model, check, probe, search_root
from spinor_mcts.dataio.cut_structure import Builder
from spinor_simplify.core.kernel.bracket_contractions import regional_alphabet

_SCHEMA = "spinor-zero-regions-v1"


def _children(node):
    return (node["base"],) if node["type"] == "power" else node.get("children", ())


def _catalog(dag):
    """Estimate support without expansion. Exclude parameters and all inverse bases."""
    multiplicity = [0] * len(dag.nodes)
    multiplicity[dag.root] = 1
    excluded = set()
    for i in reversed(range(len(dag.nodes))):
        node = dag.nodes[i]
        for j in _children(node):
            multiplicity[j] += multiplicity[i]
            if i in excluded or node.get("exponent", 0) < 0:
                excluded.add(j)
    widths, candidates = [], {}
    for i, node in enumerate(dag.nodes):
        kind = node["type"]
        kids = _children(node)
        if kind == "add":
            width = sum(widths[j] for j in kids)
            if i not in excluded and multiplicity[i] and 2 <= width <= 256:
                candidates[i] = (width, multiplicity[i])
        elif kind == "multiply":
            width = 1
            for j in kids:
                width *= widths[j]
                if width > 256:
                    break
        elif kind == "power":
            exponent = node["exponent"]
            base = widths[node["base"]]
            width = 257 if exponent < 0 or base > 256 else base ** min(exponent, 9)
        else:
            width = 257 if kind == "parameter" else 1
        widths.append(min(257, width))
    return candidates


def _regions(dag, limit):
    """Wider sums and repeated uses give higher potential impact on full C."""
    choices = _catalog(dag)
    ordered = sorted(choices, key=lambda i: (-(choices[i][0] - 1) * choices[i][1],
                                              -choices[i][0], i))
    excluded, selected = set(), {}
    for i in ordered:
        if i in excluded:
            continue
        pending, descendants = [i], set()
        while pending:
            j = pending.pop()
            if j not in descendants:
                descendants.add(j)
                pending.extend(_children(dag.nodes[j]))
        if descendants.isdisjoint(selected):
            excluded.update(descendants)
            selected[i] = choices[i][1]
            if len(selected) == limit:
                break
    return selected


def _assemble(dag, changes):
    """Simultaneous substitution, preserving all other syntax, including signs and poles."""
    builder = Builder()

    def copy_nodes(source, replacements):
        mapped = []
        for i, node in enumerate(source.nodes):
            if i in replacements:
                mapped.append(replacements[i])
                continue
            if node["type"] in ("add", "multiply"):
                node = dict(node, children=[mapped[j] for j in node["children"]])
            elif node["type"] == "power":
                node = dict(node, base=mapped[node["base"]])
            mapped.append(builder.intern(node))
        return mapped[source.root]

    replace_ids = {i: copy_nodes(end, {}) for i, end in changes.items()}
    return builder.export(dag, copy_nodes(dag, replace_ids))


def verify_regions(source, endpoint, proof, replay, deadline):
    """Reconstruct each region and every use. The enclosing replay retains local poles."""
    if set(proof) != {"schema", "regions"} or proof["schema"] != _SCHEMA or not proof["regions"]:
        raise ValueError("invalid Zero region proof")
    available = _catalog(source)
    changes, guards = {}, []
    gain = 0
    with regional_alphabet():
        for entry in proof["regions"]:
            i = entry["node"]
            if (type(i) is not int or i not in available or i in changes or
                    set(entry) != {"node", "substeps"} or not entry["substeps"]):
                raise ValueError("invalid Zero region node")
            if any(not (s["kind"] == "action" and s["action"].get("kind") != "zero_batch" or
                        s["kind"] == "direct" and
                        s["method"] in ("schouten", "momentum")) for s in entry["substeps"]):
                raise ValueError("unsupported Zero region edge")
            local = fragment(source, i)
            end, extra = replay(local, entry["substeps"], deadline)
            if cost(end) >= cost(local):
                raise ValueError("non-improving Zero region")
            gain += available[i][1] * (cost(local) - cost(end))
            guards.extend(extra)
            changes[i] = end
    if cost(source) - cost(endpoint) != gain or _assemble(source, changes).digest != endpoint.digest:
        raise ValueError("Zero region substitution mismatch or overlapping changes")
    return guards


def _empty(series, status):
    return dict(status=status, series=series, used=False, visits=0, probes=0, domain=0,
                selected_actions=[], depth=0, unlock=False, forwards=0, value_backups=0,
                primitive_calls=0, direct_C_gain=0, search_C_gain=0)


def run_regions(packet, dag, tools, stages, budget, directory, seconds):
    """Evaluate the same fixed regional opening with direct, uniform or learned arms."""
    net = None
    if budget.enabled and budget.mode == "learned":
        net = _resolve_zero_model(budget.zero_series, directory, budget.zero_sha256)
    overall = tools.deadline
    history, inference, proof_rows, changes = [], [], [], {}
    try:
        for index, (i, uses) in enumerate(_regions(dag, budget.max_rounds).items()):
            tools.deadline = min(overall, time.monotonic() + budget.round_seconds)
            before_log = len(tools.log)
            local = fragment(dag, i)
            row = _empty(budget.zero_series, "direct_only")
            origin = cached_metric(local, tools.deadline)
            row.update(round=index, region_node=i, occurrences=uses, region_source=origin,
                       before=origin, after=origin)
            history.append(row)
            try:
                with regional_alphabet():
                    opening, prefix = probe(local, tools, packet.source_nonzero_guards, budget)
                    # Keep the outer C objective independent of the inner (T, C) order.
                    if cost(opening) > cost(local):
                        opening, prefix = local, []
                    control = cached_metric(opening, tools.deadline)
                    row.update(before=control, after=control, local_control=control)
                    end, path = opening, []
                    if control["T"] > 1:
                        if budget.enabled:
                            end, path, result, _ = search_root(
                                opening, tools, packet.source_nonzero_guards,
                                replace(budget, seed=budget.seed + index), net, inference)
                            row.update(result)
                        else:
                            # Same root stall check as search_root, without constructing its menu.
                            end, path = probe(opening, tools, packet.source_nonzero_guards, budget)
                            row.update(after=cached_metric(end, tools.deadline), local_control=cached_metric(end))
                        if row["status"] == "direct_only":
                            if cost(end) < cost(opening):
                                opening, prefix = end, prefix + path
                                row.update(before=row["after"])
                            path = []
                        if not path or cost(end) >= cost(opening):
                            end, path = opening, []
                            row.update(after=row["before"], selected_actions=[], unlock=False)
                    row.update(used=False, direct_C_gain=0, search_C_gain=0)
                    if cost(end) < cost(local) and (prefix or path):
                        changes[i] = end
                        proof_rows.append(dict(node=i, substeps=prefix + path))
                        row.update(used=True, direct_C_gain=uses * (cost(local) - cost(opening)),
                                   search_C_gain=uses * (cost(opening) - cost(end)))
                    else:
                        row.update(after=origin, selected_actions=[], unlock=False)
            except TimeoutError as exc:
                row.update(status="censored", reason=str(exc), used=False, after=origin,
                           selected_actions=[], unlock=False, direct_C_gain=0, search_C_gain=0)
            finally:
                row["primitive_calls"] = len(tools.log) - before_log
            if time.monotonic() >= overall:
                row.update(status="censored", reason="regional solve deadline")
                break
    finally:
        tools.deadline = overall
    if changes:
        candidate = _assemble(dag, changes)
        edge = dict(kind="zero_region", source=dag.digest, endpoint=candidate.record,
                    proof=dict(schema=_SCHEMA, regions=proof_rows))
        try:
            check(packet, stages + [edge], candidate, seconds)
        except (TimeoutError, ValueError) as exc:
            for row in history:
                row.update(status="censored", used=False, reason=str(exc), selected_actions=[],
                           unlock=False, after=row["region_source"], direct_C_gain=0, search_C_gain=0)
        else:
            stages.append(edge)
            dag = candidate
    return dag, history, inference
