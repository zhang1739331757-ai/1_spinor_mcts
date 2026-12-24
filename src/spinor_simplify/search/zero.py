"""One-player policy improvement over the release's source-derived rewrite domain.

An edge is one native/structural action and (while the probe budget lasts)
the same grouped direct pass used to check the plateau. No goal or answer input.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import random
import time

import torch

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, digest, metric_key
from spinor_simplify.core.packet import SourcePacket, reject_hints, validate_and_strip_packet
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.search.mcts_bridge import SearchBudget
from spinor_simplify.verifier.domain import verify_path_and_domain
from spinor_simplify.core.kernel import core


def validate_source(packet: SourcePacket, b: SearchBudget) -> SourcePacket:
    """Closed DAG/node schemas. Drop metadata before any network can run."""
    raw = packet.to_record()
    reject_hints(raw)
    fields = dict(add={"children"}, multiply={"children"}, power={"base", "exponent"},
                  bracket={"kind", "labels"}, rational={"numerator", "denominator"}, parameter={"name"})
    for d in [raw["source_dag"], *raw["source_nonzero_guards"]]:
        extra_dag_keys = set(d) - {"schema", "labels", "relations", "references", "root", "nodes"}
        if extra_dag_keys - {"original_leaf_count"} or (
            "original_leaf_count" in extra_dag_keys and type(d["original_leaf_count"]) is not int
        ):
            raise ValueError("unexpected DAG keys")
        if any(set(n) != {"type"} | fields[n["type"]] for n in d["nodes"]):
            raise ValueError("unexpected DAG node keys")
    if b.zero_series not in ("large", "bridge") or b.mode not in ("uniform", "learned", "heuristic"):
        raise ValueError("invalid Zero series or mode")
    if b.mode == "heuristic" and (b.zero_route == "cascade" or b.structural_limit or b.value != "constant"):
        raise ValueError("signed heuristic requires a native-only route without value backup")
    if b.zero_route not in ("pure", "cascade", "regions") or type(b.zero_batch_width) is not int:
        raise ValueError("invalid Zero route or batch width")
    if b.zero_route == "pure":
        if (b.tool_calls_per_round or b.structural_limit or not 1 <= b.zero_batch_width <= 128
                or any(n["type"] == "parameter" for n in packet.source_dag.nodes)):
            raise ValueError("pure Zero requires a parameter-free input, native moves and zero tools")
    elif b.zero_batch_width != 1:
        raise ValueError("only pure search supports parallel rewrites")
    if b.value not in ("constant", "whole_gain") or b.gpu_worker_python or b.device not in ("auto", "cpu"):
        raise ValueError("Zero supports CPU and constant or learned value")
    if not (1 <= b.horizon <= 12 and b.max_rounds > 0 and b.root_visits_per_round > 0
            and b.tool_calls_per_round >= 0 and b.max_native_actions > 0 and b.candidate_limit > 0
            and b.post_action_grouped_rounds > 0 and b.round_seconds > 0
            and b.root_prior_temperature > 0 and 0 <= b.root_dirichlet_epsilon <= 1
            and b.root_dirichlet_alpha >= 0):
        raise ValueError("invalid Zero budget")
    return validate_and_strip_packet(raw, source_sha256=packet.source_sha256)


def check(packet, edges, dag, seconds=90):
    witness = verify_path_and_domain(packet, edges, seconds=seconds)
    if not (witness["accepted"] and witness["exact_common_domain_nonempty"]
            and witness["replayed_endpoint"] == dag.digest):
        raise ValueError("path or endpoint not certified")
    return witness


def measure(dag, deadline):
    m = cached_metric(dag, deadline)
    if m["T"] is None or time.monotonic() >= deadline:
        raise TimeoutError("term count unavailable or deadline expired")
    return m


def probe(dag, tools, guards, b):
    """One charged bundle, with separate accounting for each primitive call."""
    steps = []
    pos = len(tools.log)
    result = tools.grouped_loop(dag, steps, guards=guards, max_rounds=b.post_action_grouped_rounds,
                                step_seconds=min(tools.leaf_schouten_seconds, tools.leaf_momentum_seconds))
    if (time.monotonic() >= tools.deadline or len(tools.log) < pos + 2
            or any(r.get("reason") is not None or r["candidate"]["T"] is None for r in tools.log[pos:])):
        raise TimeoutError("incomplete direct probe")
    return result, steps


def utility(start, end, series, unlocked):
    """Finite-horizon gain on this search. Only strict (T,C) gains are rewarded."""
    if metric_key(end) >= metric_key(start):
        return 0.
    dt = start["T"] - end["T"]
    dc = max(0, start["C"] - end["C"])
    score = (0.65 + 0.25 * (1 - 1 / dt) if dt else 0.12) + 0.1 * dc / max(start["C"], 1)
    if series == "bridge":
        score = 0.4 * score + 0.6 * float(unlocked)
    return score


@dataclass
class Node:
    dag: CutDAG
    metric: dict
    menu: list = field(default_factory=list)
    prediction: float = 0.
    total: int = 0
    exhausted: bool = False
    stalled: bool = False
    pending: int = 0  # depth remaining for policy-only lazy expansion
    ranked: list = field(default_factory=list)
    batch_indices: list = field(default_factory=list)


@dataclass
class Edge:
    index: int
    action: dict
    prior: float
    n: int = 0
    w: float = 0.
    child: Node | None = None
    raw: CutDAG | None = None
    steps: list = field(default_factory=list)
    trace: bool = False


def expand(node, b, net, rng, inference, remaining, capture=False):
    """Rank the full declared action set, retain a small window for PUCT."""
    from .zero_net import encode
    pure = b.zero_route == "pure"
    if pure:
        from .zero_batch import domain
        actions = domain(node.dag, b.max_native_actions)
    else:
        actions = core.domain(node.dag, maximum=b.max_native_actions, structural_limit=b.structural_limit)
    # This search owns a bounded per-tree menu, so do not retain full sibling domains.
    core._DOMAINS.pop((node.dag.digest, b.max_native_actions, b.structural_limit), None)
    if not actions:
        node.exhausted = True
        return None, 0
    count = len(actions)
    packet = None
    if net is not None:
        if getattr(net, "_is_legacy_old", False):
            with torch.no_grad():
                logits, val_succ, _ = net(node.dag, actions, max(1, int(node.metric["T"]) - 1), remaining)
                scores = (logits / b.root_prior_temperature).softmax(0).tolist()
            node.prediction = float(val_succ.item() if hasattr(val_succ, "item") else val_succ)
        else:
            packet = encode(node.dag, actions, remaining, signed=getattr(net, "signed", False), wide=pure)
            with torch.no_grad():
                logits, value = net(packet)
                scores = (logits / b.root_prior_temperature).softmax(0).tolist()
            node.prediction = float(value)
        inference.append(dict(state=node.dag.digest, count=count, horizon=remaining,
                              value=node.prediction, used_value=False))
        if not math.isfinite(node.prediction) or not all(map(math.isfinite, scores)):
            raise ValueError("nonfinite prediction")
    elif b.mode == "heuristic":
        # Strong model-free ablation. The last feature is the local signed
        # support change plus one, divided by four. No probes or child DAGs.
        packet = encode(node.dag, actions, remaining, signed=True, wide=pure)
        scores = (-16 * packet[4][:, 39]).softmax(0).tolist()
    else:
        scores = [1 / count] * count
        if capture:
            packet = encode(node.dag, actions, remaining, signed=getattr(net, "signed", False), wide=pure)
    if remaining == b.horizon and b.root_dirichlet_epsilon and b.root_dirichlet_alpha:
        noise = [rng.gammavariate(b.root_dirichlet_alpha, 1.) for _ in actions]
        norm = sum(noise) or 1.
        eps = b.root_dirichlet_epsilon
        scores = [(1 - eps) * s + eps * u / norm for s, u in zip(scores, noise)]
    order = list(range(count))
    # For experimental routes, tie breaks at a given state are independent of
    # eager value evaluation versus deferred policy evaluation at its siblings.
    if b.zero_route == "cascade" or remaining == b.horizon:
        rng.shuffle(order)
    else:
        random.Random(f"{b.seed}:{node.dag.digest}:{remaining}").shuffle(order)
    order.sort(key=scores.__getitem__, reverse=True)
    if pure:
        bounded = order[:b.candidate_limit + 5 * b.zero_batch_width]
        node.ranked = [actions[i] for i in bounded]
        if capture:
            node.batch_indices = list(zip(bounded, node.ranked))
    order = order[:b.candidate_limit]
    mass = sum(scores[i] for i in order)
    node.menu = [Edge(i, actions[i], .85 * scores[i] / mass + .15 / len(order)) for i in order]
    return packet if capture else None, count


def batch_action(node, edge, b):
    """Offer progressively narrower packs and different leading native moves.

    Width is a search choice, never selected by a hidden contraction oracle.
    """
    from .zero_batch import pack
    rank = node.menu.index(edge)
    width = max(1, b.zero_batch_width >> (rank % 4 * 2))
    return pack(node.dag, node.ranked[rank:], width)


def select(node, b, at_root):
    available = [e for e in node.menu if e.child is None or not e.child.exhausted]
    if not available:
        node.exhausted = True
        return None
    # Reserve breadth for sparse discoveries. The remaining visits back up
    # evidence from deeper states through the same player's ancestors.
    if at_root and node.total < (b.root_visits_per_round + 1) // 2:
        for edge in available:
            if edge.n == 0:
                return edge
    def puct(e):
        q = e.w / e.n if e.n else 0.
        return q + 1.65 * e.prior * math.sqrt(1 + node.total) / (1 + e.n)
    return max(available, key=puct)


def materialize(root, chain):
    path = []
    summary = []
    state = root
    for edge in chain:
        batch = edge.action.get("kind") == "zero_batch"
        if batch:
            from .zero_batch import proof as batch_proof
            proof = batch_proof(state.dag, edge.action, edge.raw)
        else:
            proof = core.independent_step(state.dag, edge.action, edge.raw)
        path.append(dict(kind="action", action=edge.action, source=state.dag.digest,
                         endpoint=edge.raw.record, proof=proof))
        path.extend(edge.steps)
        native = edge.action.get("native")
        summary.append(dict(source=state.metric, action=digest(edge.action),
                            rule="zero_batch" if batch else native[0] if native else edge.action["method"],
                            native_moves=len(edge.action["moves"]) if batch else int(bool(native)),
                            after_action=cached_metric(edge.raw), after_tools=edge.child.metric,
                            tools=[s["method"] for s in edge.steps], local_stall=state.stalled,
                            contraction=any(bool(s["proof"]) for s in edge.steps),
                            unlock=edge.trace))
        state = edge.child
    return state.dag, path, summary


def search_root(dag, tools, guards, b, net, inference, *, training=False):
    """One bounded PUCT round. No growing rewrite is committed in isolation."""
    row = dict(status="completed", used=False, visits=0, probes=0, domain=0,
               selected_actions=[], series=b.zero_series, depth=0, unlock=False)
    initial_log = len(tools.log)
    rng = random.Random(b.seed)
    sample = None
    before = len(inference)
    best = []
    try:
        start = measure(dag, tools.deadline)
        row["before"] = start
        row["after"] = start
        # Same tool and allowance as every successor. A gain here belongs
        # to direct algebra and never to MCTS.
        pure = b.zero_route == "pure"
        pre, direct = (dag, []) if pure else probe(dag, tools, guards, b)
        row["local_control"] = None if pure else measure(pre, tools.deadline)
        if direct:
            row.update(status="direct_only", used=True, after=row["local_control"])
            return pre, direct, row, None
        root = Node(dag, start, stalled=not pure)
        packet, count = expand(root, b, net, rng, inference, b.horizon, training)
        row.update(domain=count, window=len(root.menu), prediction=root.prediction if net else None)
        best_key = metric_key(start)
        for _ in range(b.root_visits_per_round):
            if time.monotonic() >= tools.deadline:
                raise TimeoutError("round deadline")
            node = root
            trail = []
            seen = {dag.digest}
            while not node.exhausted:
                if node.pending:
                    expand(node, b, net, rng, inference, node.pending)
                    node.pending = 0
                edge = select(node, b, node is root)
                if edge is None:
                    break
                trail.append((node, edge))
                if edge.child is None:
                    break
                node = edge.child
                seen.add(node.dag.digest)
            if not trail:
                break
            if edge is None or edge.child is not None:
                # A fully exhausted subtree is retired, with no fictitious visits.
                for parent, _e in reversed(trail):
                    parent.exhausted = all(e.child and e.child.exhausted for e in parent.menu)
                continue
            if pure:
                from .zero_batch import apply as batch_apply
                edge.action = batch_action(node, edge, b)
                raw = batch_apply(node.dag, edge.action)
            else:
                raw = core.apply(node.dag, edge.action)
            raw_m = measure(raw, tools.deadline)
            edge.raw = raw
            endpoint = raw
            probed = not pure and row["probes"] < b.tool_calls_per_round
            if probed:
                row["probes"] += 1
                endpoint, edge.steps = probe(raw, tools, guards, b)
            end = measure(endpoint, tools.deadline)
            edge.trace = (node.stalled and any(s["proof"] for s in edge.steps)
                          and metric_key(end) < min(metric_key(raw_m), metric_key(node.metric)))
            child = edge.child = Node(endpoint, end)
            child.stalled = probed and not any(r["used"] for r in tools.log[-2:])
            left = b.horizon - len(trail)
            child.exhausted = left == 0 or end["T"] <= 1 or endpoint.digest in seen
            if not child.exhausted:
                if b.zero_route != "cascade" and (net is None or b.value == "constant"):
                    child.pending = left
                else:
                    expand(child, b, net, rng, inference, left)
            if time.monotonic() >= tools.deadline:
                raise TimeoutError("round deadline")
            unlocked = any(e.trace for _, e in trail)
            reward = utility(start, end, b.zero_series, unlocked)
            if metric_key(end) < best_key or (
                b.zero_series == "bridge" and best and metric_key(end) == best_key
                and unlocked and not any(e.trace for e in best)
            ):
                best = [e for _, e in trail]
                best_key = metric_key(end)
            if not child.exhausted and net is not None and b.value != "constant":
                # Single-agent return: a useful prefix is always retainable.
                inference[-1]["used_value"] = True
                reward += .45 * (1 - reward) * child.prediction
            for parent, e in reversed(trail):
                e.n += 1
                e.w += reward
                parent.total += 1
                parent.exhausted = all(x.child and x.child.exhausted for x in parent.menu)
            row["visits"] += 1
            row["depth"] = max(row["depth"], len(trail))
            if not training and end["T"] <= 1:
                break
        endpoint, path, summaries = materialize(root, best)
        end = cached_metric(endpoint)
        row.update(after=end, used=bool(path), selected_actions=summaries,
                   unlock=any(e.trace for e in best) and metric_key(end) < metric_key(start),
                   exhausted=bool(root.exhausted),
                   root_counts=[[e.index, e.n] for e in root.menu if e.n])
        if training and row["visits"]:
            # Improved visit policy with a verified best-prefix component.
            # A stalled search provides a bounded return, no policy label.
            pi = torch.zeros(count)
            if best:
                for e in root.menu:
                    pi[e.index] = .25 * e.n / row["visits"]
                if pure:
                    # All disjoint moves on the selected first edge are policy labels.
                    chosen = {digest(m) for m in best[0].action["moves"]}
                    # ranked is bounded, so keep original row indices for this lookup.
                    for idx, a in root.batch_indices:
                        if digest(a["native"]) in chosen:
                            pi[idx] += .75 / len(chosen)
                else:
                    pi[best[0].index] += .75
            sample = (packet, pi, utility(start, end, b.zero_series, row["unlock"]))
        return endpoint, path, row, sample
    except (TimeoutError, core.ActionDomainCapacity) as ex:
        row.update(status="censored", reason=str(ex), used=False)
        return dag, [], row, None
    finally:
        row.update(forwards=len(inference) - before, primitive_calls=len(tools.log) - initial_log,
                   value_backups=sum(r["used_value"] for r in inference[before:]))


def _resolve_zero_model(series: str, directory: str | Path | None, expected_sha256: str | None):
    """Resolve and SHA-256-verify a Dual Zero checkpoint.

    When ``directory`` is omitted, uses the packaged models directory. When
    ``expected_sha256`` is omitted, looks up the pinned digest in
    ``directory/registry.json`` and fails closed if absent or mismatched.
    """
    import json
    from spinor_simplify.config import get_default_models_dir
    from .zero_net import load_model

    model_dir = Path(directory) if directory else get_default_models_dir()
    filename = f"{series}.pt"
    pin = expected_sha256
    if not pin:
        reg_path = model_dir / "registry.json"
        if reg_path.is_file():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            for entry in reg.get("models", {}).values():
                if entry.get("file") == filename and entry.get("sha256"):
                    pin = str(entry["sha256"])
                    break
    if not pin:
        raise ValueError("Zero requires a pinned zero_sha256 (or a matching registry.json entry)")
    return load_model(model_dir / filename, series, pin)


def _resolve_legacy_old_model(directory: str | Path | None):
    """Resolve and SHA-256-verify the legacy simple GNN (joint.pt)."""
    import hashlib
    import json
    from spinor_simplify.config import get_default_models_dir
    from spinor_simplify.core.kernel import forward

    model_dir = Path(directory) if directory else get_default_models_dir()
    ckpt = model_dir / "joint.pt"
    reg_path = model_dir / "registry.json"
    pin = None
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        for entry in reg.get("models", {}).values():
            if entry.get("file") == "joint.pt" and entry.get("sha256"):
                pin = str(entry["sha256"])
                break
    if not pin or hashlib.sha256(ckpt.read_bytes()).hexdigest() != pin:
        raise ValueError("joint.pt SHA-256 mismatch or missing registry pin")
    net = forward.load_model(ckpt)
    net._is_legacy_old = True
    return net


def run_zero(
    packet,
    dag,
    tools,
    stages,
    budget,
    directory,
    seconds,
    *,
    source_metric: dict | None = None,
    stop_if_compact_le: int = 1,
    stop_if_reduction_pct: float = 0.0,
):
    """Opt-in runtime. Reject an unpinned network and retain only certified prefixes."""
    net = None
    if budget.mode == "learned":
        if budget.policy == "old":
            net = _resolve_legacy_old_model(directory)
        else:
            net = _resolve_zero_model(budget.zero_series, directory, budget.zero_sha256)
    overall = tools.deadline
    saved_dag = dag
    saved_len = len(stages)
    history, inference = [], []

    def _reached_stop(m: dict) -> bool:
        t = m.get("T")
        c = m.get("C")
        if t is None:
            return False
        if t <= stop_if_compact_le:
            return True
        if stop_if_reduction_pct > 0.0 and source_metric is not None:
            st = source_metric.get("T")
            sc = source_metric.get("C")
            if st and st > 0 and 100.0 * (st - t) / st >= stop_if_reduction_pct:
                return True
            if sc and sc > 0 and c is not None and 100.0 * (sc - c) / sc >= stop_if_reduction_pct:
                return True
        return False

    try:
        for i in range(budget.max_rounds):
            if time.monotonic() >= overall - 0.5:
                break
            tools.deadline = min(overall, time.monotonic() + budget.round_seconds)
            end, path, row, _ = search_root(dag, tools, packet.source_nonzero_guards,
                                           replace(budget, seed=budget.seed+i), net, inference)
            history.append(dict(row, round=i))
            if row["status"] == "censored":
                break
            if path and budget.zero_route == "pure":
                # Check once at the end. Nothing is published until replay succeeds.
                stages.extend(path)
                dag = end
            elif path:
                try:
                    check(packet, stages + path, end, seconds)
                except (TimeoutError, ValueError) as exc:
                    history[-1].update(status="censored", used=False, reason=str(exc),
                                       selected_actions=[], unlock=False, after=row["before"])
                    break
                stages.extend(path)
                dag = end
            if _reached_stop(row["after"]) or not path:
                break
        if budget.zero_route == "pure" and len(stages) > saved_len:
            try:
                check(packet, stages, dag, seconds)
            except (TimeoutError, ValueError) as exc:
                dag = saved_dag
                del stages[saved_len:]
                for r in history:
                    r.update(used=False, selected_actions=[], unlock=False)
                history[-1].update(status="censored", reason=str(exc), after=cached_metric(dag))
    finally:
        tools.deadline = overall
    return dag, history, inference
