"""Macro Pole-Group Policy-Value Network, exact proof-emitting Macro-MCTS, and independent verifier.

This module implements the third neural network family in spinor-simplify's
hierarchical three-network architecture:
  1. Macro Pole-Group Policy-Value Network (``macro_pole.pt``, 82,191 params):
     operates on the composite-denominator pole-group hypergraph when an
     expression splits into G >= 2 multi-term denominator blocks, scheduling
     ``local_contract``, ``local_chart``, ``local_closure``, ``ring_factor``,
     and potentially non-monotonic ``merge_pair(g_i, g_j)`` operations.
  2. V4 Graph Transformer Bridge (``position_whole.pt``, 893,187 params):
     operates on large post-direct plateaus to bridge into direct tools.
  3. Dual Zero short-reward networks (``bridge.pt`` + ``large.pt``, ~41k params each):
     operate on residual short/medium plateaus for exact term-count closure.

Every accepted macro step emits standard, independently replayable substeps
(``schouten``, ``momentum``, ``exact_chart``, ``generic_closure``, ``ring_factor``)
verified by ``verify_macro_pole_step`` inside ``spinor_simplify.verifier.replay``.
No process/helicity templates, BCFW/CSW/Parke-Taylor formulas, or target answers
are ever consulted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Literal

import torch
from torch import Tensor, nn

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.cache import cached_metric
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, digest, measure_laurent, metric_key
from spinor_simplify.direct.exact_chart import exact_chart_transform
from spinor_simplify.direct.pole_groups import (
    combine_dags,
    generic_closure_step,
    partition_pole_groups,
)
from spinor_simplify.preprocess.grouped_contraction import grouped_transform
from spinor_simplify.preprocess.ring_factor import ring_factor_loop

NODE_FEAT_DIM = 16
EDGE_FEAT_DIM = 10
ACTION_KINDS = ("local_contract", "local_chart", "local_closure", "ring_factor", "merge_pair")
ACTION_KIND_TO_ID = {k: i for i, k in enumerate(ACTION_KINDS)}


@dataclass(frozen=True)
class MacroAction:
    kind: str
    groups: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "groups": list(self.groups)}

    @property
    def key(self) -> tuple[str, tuple[int, ...]]:
        return (self.kind, self.groups)


@dataclass
class PoleGroupInfo:
    idx: int
    group_key: str
    dag: CutDAG
    signature: tuple[str, ...]
    T: int
    C: int
    brackets: frozenset[str]
    angle_brackets: int
    square_brackets: int
    labels_used: frozenset[str]
    max_pole_exp: int
    is_contact: bool


@dataclass
class MacroState:
    dag: CutDAG
    digest_str: str
    T: int
    C: int
    n_labels: int
    groups: list[PoleGroupInfo]
    node_features: list[list[float]]
    edge_index: list[tuple[int, int]]
    edge_features: list[list[float]]
    actions: list[MacroAction]
    charted_keys: frozenset[str] = field(default_factory=frozenset)
    closed_keys: frozenset[str] = field(default_factory=frozenset)
    contracted_keys: frozenset[str] = field(default_factory=frozenset)
    factored_keys: frozenset[str] = field(default_factory=frozenset)


def _dag_bracket_stats(dag: CutDAG) -> tuple[frozenset[str], int, int, frozenset[str]]:
    brackets: set[str] = set()
    labels: set[str] = set()
    ang = sq = 0
    for n in dag.nodes:
        if n.get("type") == "bracket":
            k = n["kind"]
            a, b = str(n["labels"][0]), str(n["labels"][1])
            brackets.add(f"{k}:{a}:{b}")
            labels.add(a)
            labels.add(b)
            if k == "a":
                ang += 1
            else:
                sq += 1
    return frozenset(brackets), ang, sq, frozenset(labels)


def build_macro_state(
    dag: CutDAG,
    *,
    charted_keys: frozenset[str] = frozenset(),
    closed_keys: frozenset[str] = frozenset(),
    contracted_keys: frozenset[str] = frozenset(),
    factored_keys: frozenset[str] = frozenset(),
    max_groups: int = 24,
    deadline: float | None = None,
) -> MacroState:
    """Partition ``dag`` into composite pole groups and compute hypergraph features + legal actions."""
    lim = deadline if deadline is not None else time.monotonic() + 10.0
    m = cached_metric(dag, lim)
    total_T = int(m["T"]) if m["T"] is not None else max(1, len(dag.nodes))
    total_C = int(m["C"])
    n_labels = len(dag.record["labels"])

    try:
        blocks, sigs = partition_pole_groups(dag, deadline=lim)
    except (ValueError, TimeoutError, MetricUnavailable):
        blocks = {dag.digest: dag}
        sigs = {dag.digest: ()}

    if len(blocks) > max_groups:
        scored = []
        for k, sub in blocks.items():
            sm = cached_metric(sub, lim)
            scored.append((int(sm["C"]), k))
        scored.sort(reverse=True)
        keep_keys = [k for _, k in scored[: max_groups - 1]]
        tail_keys = [k for _, k in scored[max_groups - 1 :]]
        new_blocks = {k: blocks[k] for k in keep_keys}
        new_sigs = {k: sigs[k] for k in keep_keys}
        tail_dag = combine_dags(dag, [blocks[k] for k in tail_keys])
        tk = digest(["tail", *sorted(tail_keys)])
        new_blocks[tk] = tail_dag
        new_sigs[tk] = tuple(sorted({s for k in tail_keys for s in sigs[k]}))
        blocks, sigs = new_blocks, new_sigs

    raw_infos: list[tuple[int, int, str, CutDAG, tuple[str, ...]]] = []
    for k in sorted(blocks.keys()):
        sub = blocks[k]
        sm = cached_metric(sub, lim)
        gT = int(sm["T"]) if sm["T"] is not None else max(1, len(sub.nodes))
        gC = int(sm["C"])
        raw_infos.append((gT, gC, k, sub, sigs[k]))
    raw_infos.sort(key=lambda r: (-r[0], -r[1], r[2]))

    groups: list[PoleGroupInfo] = []
    for idx, (gT, gC, k, sub, sig) in enumerate(raw_infos):
        brs, ang, sq, lbs = _dag_bracket_stats(sub)
        groups.append(
            PoleGroupInfo(
                idx=idx,
                group_key=k,
                dag=sub,
                signature=sig,
                T=gT,
                C=gC,
                brackets=brs,
                angle_brackets=ang,
                square_brackets=sq,
                labels_used=lbs,
                max_pole_exp=len(sig),
                is_contact=(len(sig) == 0),
            )
        )

    G = len(groups)
    node_features: list[list[float]] = []
    for g in groups:
        nb = max(1, g.angle_brackets + g.square_brackets)
        node_features.append(
            [
                math.log1p(g.T) / 6.0,
                math.log1p(g.C) / 10.0,
                g.T / max(1.0, float(total_T)),
                g.C / max(1.0, float(total_C)),
                float(len(g.signature)) / 4.0,
                1.0 if g.is_contact else 0.0,
                float(len(g.brackets)) / 30.0,
                float(g.angle_brackets) / float(nb),
                float(g.square_brackets) / float(nb),
                float(len(g.labels_used)) / max(1.0, float(n_labels)),
                float(n_labels) / 8.0,
                float(G) / 10.0,
                1.0 if g.group_key in charted_keys else 0.0,
                1.0 if g.group_key in closed_keys else 0.0,
                1.0 if g.group_key in contracted_keys else 0.0,
                1.0 if g.group_key in factored_keys else 0.0,
            ]
        )

    edge_index: list[tuple[int, int]] = []
    edge_features: list[list[float]] = []
    for i in range(G):
        gi = groups[i]
        si = set(gi.signature)
        for j in range(G):
            if i == j:
                continue
            gj = groups[j]
            sj = set(gj.signature)
            shared_poles = len(si & sj)
            union_poles = len(si | sj)
            jacc_poles = float(shared_poles) / float(union_poles) if union_poles > 0 else 0.0
            is_subset = 1.0 if (si and sj and (si <= sj or sj <= si)) else 0.0
            contact_plus_pole = 1.0 if (gi.is_contact != gj.is_contact) else 0.0
            br_inter = len(gi.brackets & gj.brackets)
            br_union = max(1, len(gi.brackets | gj.brackets))
            jacc_br = float(br_inter) / float(br_union)
            lb_inter = len(gi.labels_used & gj.labels_used)
            lb_union = max(1, len(gi.labels_used | gj.labels_used))
            jacc_lb = float(lb_inter) / float(lb_union)
            t_ratio = min(gi.T, gj.T) / max(1.0, float(max(gi.T, gj.T)))
            combined_t_share = (gi.T + gj.T) / max(1.0, float(total_T))
            pole_diff = abs(len(si) - len(sj)) / 4.0
            sym_diff_poles = float(len(si ^ sj)) / 4.0
            edge_index.append((i, j))
            edge_features.append(
                [
                    float(shared_poles) / 3.0,
                    jacc_poles,
                    is_subset,
                    contact_plus_pole,
                    jacc_br,
                    jacc_lb,
                    t_ratio,
                    combined_t_share,
                    pole_diff,
                    sym_diff_poles,
                ]
            )

    actions: list[MacroAction] = []
    for g in groups:
        if g.T > 1 and g.group_key not in contracted_keys:
            actions.append(MacroAction("local_contract", (g.idx,)))
        if g.T > 1 and g.group_key not in charted_keys and 4 <= n_labels <= 8:
            actions.append(MacroAction("local_chart", (g.idx,)))
        if g.T > 1 and g.group_key not in closed_keys:
            actions.append(MacroAction("local_closure", (g.idx,)))
        if g.T >= 2 and g.group_key not in factored_keys:
            actions.append(MacroAction("ring_factor", (g.idx,)))
    for i in range(G):
        for j in range(i + 1, G):
            actions.append(MacroAction("merge_pair", (i, j)))

    return MacroState(
        dag=dag,
        digest_str=dag.digest,
        T=total_T,
        C=total_C,
        n_labels=n_labels,
        groups=groups,
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        actions=actions,
        charted_keys=charted_keys,
        closed_keys=closed_keys,
        contracted_keys=contracted_keys,
        factored_keys=factored_keys,
    )


def encode_state_tensors(state: MacroState, device: str | torch.device = "cpu") -> tuple[Tensor, Tensor, Tensor]:
    size = max(1, len(state.groups))
    nodes = torch.tensor(
        state.node_features or [[0.0] * NODE_FEAT_DIM],
        dtype=torch.float32,
        device=device,
    )
    edges = nodes.new_zeros(size, size, EDGE_FEAT_DIM)
    if state.edge_index:
        i, j = torch.tensor(state.edge_index, device=device).T
        edges[i, j] = nodes.new_tensor(state.edge_features)
    actions = [(ACTION_KIND_TO_ID[a.kind], a.groups[0], a.groups[-1]) for a in state.actions]
    return nodes, edges, torch.tensor(actions, dtype=torch.long, device=device).reshape(-1, 3)


class _EdgeBiasedBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.bias = nn.Linear(EDGE_FEAT_DIM, heads, bias=False)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        bias = self.bias(edges).permute(2, 0, 1)
        message, _ = self.attn(x, x, x, attn_mask=bias, need_weights=False)
        x = self.norm1(x + message)
        return self.norm2(x + self.ffn(x))


class MacroPolePolicyValueNet(nn.Module):
    """Edge-biased Transformer scoring variable-size macro pole-group action menus."""

    def __init__(self, hidden_dim: int = 64, num_heads: int = 4, num_layers: int = 2, kind_dim: int = 12):
        super().__init__()
        self.config = dict(hidden_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers, kind_dim=kind_dim)
        self.encoder = nn.Linear(NODE_FEAT_DIM, hidden_dim)
        self.blocks = nn.ModuleList(_EdgeBiasedBlock(hidden_dim, num_heads) for _ in range(num_layers))
        self.kind = nn.Embedding(len(ACTION_KINDS), kind_dim)
        self.value = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1), nn.Tanh())
        self.score = nn.Sequential(
            nn.Linear(2 * hidden_dim + EDGE_FEAT_DIM + kind_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, nodes: Tensor, edges: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.encoder(nodes)
        for block in self.blocks:
            x = block(x, edges)
        kind, i, j = actions.T
        features = torch.cat(((x[i] + x[j]) * 0.5, (x[i] - x[j]).abs(), edges[i, j], self.kind(kind)), dim=-1)
        logits, gain = self.score(features).unbind(-1)
        return logits, self.value(x.mean(0)).squeeze(-1), gain


def resolve_macro_pole_model(
    directory: str | Path | None = None,
    expected_sha256: str | None = None,
    device: str | torch.device = "cpu",
) -> MacroPolePolicyValueNet:
    """Load and SHA-256-verify the pinned ``macro_pole.pt`` checkpoint."""
    from spinor_simplify.config import get_default_models_dir

    model_dir = Path(directory) if directory else get_default_models_dir()
    ckpt = model_dir / "macro_pole.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Macro pole checkpoint not found: {ckpt}")
    pin = expected_sha256
    if not pin:
        reg_path = model_dir / "registry.json"
        if reg_path.is_file():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            for entry in reg.get("models", {}).values():
                if entry.get("file") == "macro_pole.pt" and entry.get("sha256"):
                    pin = str(entry["sha256"])
                    break
    if not pin:
        sidecar = Path(str(ckpt) + ".sha256")
        if sidecar.is_file():
            pin = sidecar.read_text(encoding="utf-8").split()[0]
    if not pin:
        raise ValueError("Macro pole checkpoint requires a pinned SHA-256 in registry.json or sidecar")
    actual = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    if actual != pin:
        raise ValueError(f"macro_pole.pt SHA-256 mismatch: expected {pin}, got {actual}")
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    if tuple(payload["action_kinds"]) != ACTION_KINDS:
        raise ValueError("Incompatible macro action vocabulary in macro_pole.pt")
    model = MacroPolePolicyValueNet(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


@dataclass
class _MacroEdge:
    action: MacroAction
    child: MacroState
    proof: dict[str, Any]


def _apply_macro_with_proof(
    state: MacroState,
    action: MacroAction,
    *,
    action_seconds: float,
    overall_deadline: float,
    chart_cache: dict[str, tuple[CutDAG, dict[str, Any]]],
    allow_nonmonotonic_merge: bool = True,
) -> _MacroEdge | None:
    """Execute one exact macro action and emit a fully replayable ``macro-pole-step-v1`` proof."""
    t0 = time.monotonic()
    deadline = min(overall_deadline, t0 + action_seconds)
    if t0 >= deadline - 0.1:
        return None
    charted = set(state.charted_keys)
    closed = set(state.closed_keys)
    contracted = set(state.contracted_keys)
    factored = set(state.factored_keys)

    def _chart(d: CutDAG, lim: float) -> tuple[CutDAG, dict[str, Any]]:
        if d.digest not in chart_cache:
            chart_cache[d.digest] = exact_chart_transform(d, deadline=lim)
        return chart_cache[d.digest]

    try:
        if action.kind in ("local_contract", "local_chart", "local_closure", "ring_factor"):
            gi = state.groups[action.groups[0]]
            part = gi.dag
            cur = part
            substeps: list[dict[str, Any]] = []

            if action.kind == "local_contract":
                contracted.add(gi.group_key)
                for _ in range(3):
                    moved = False
                    for mname in ("schouten", "momentum"):
                        if time.monotonic() >= deadline - 0.3:
                            break
                        step_lim = min(deadline, time.monotonic() + 2.5)
                        try:
                            cand, pr = grouped_transform(cur, deadline=step_lim, method=mname)
                            if metric_key(cached_metric(cand, step_lim)) < metric_key(cached_metric(cur, step_lim)):
                                substeps.append(
                                    {
                                        "kind": "direct",
                                        "method": mname,
                                        "source": cur.digest,
                                        "endpoint": cand.record,
                                        "proof": pr,
                                    }
                                )
                                cur = cand
                                moved = True
                        except (TimeoutError, MetricUnavailable, ValueError):
                            pass
                    if not moved:
                        break
            elif action.kind == "local_chart":
                charted.add(gi.group_key)
                cand, pr = _chart(part, deadline)
                if metric_key(cached_metric(cand, deadline)) < metric_key(cached_metric(part, deadline)):
                    substeps.append(
                        {
                            "kind": "direct",
                            "method": "exact_chart",
                            "source": part.digest,
                            "endpoint": cand.record,
                            "proof": pr,
                        }
                    )
                    cur = cand
            elif action.kind == "local_closure":
                closed.add(gi.group_key)
                cand, pr = generic_closure_step(part, seconds=max(0.5, deadline - time.monotonic()), deadline=deadline)
                if pr["closure"].get("events") and metric_key(cached_metric(cand, deadline)) < metric_key(cached_metric(part, deadline)):
                    substeps.append(
                        {
                            "kind": "direct",
                            "method": "generic_closure",
                            "source": part.digest,
                            "endpoint": cand.record,
                            "proof": pr,
                        }
                    )
                    cur = cand
            elif action.kind == "ring_factor":
                factored.add(gi.group_key)
                cand, edges = ring_factor_loop(part, deadline=deadline)
                if edges and metric_key(cached_metric(cand, deadline)) < metric_key(cached_metric(part, deadline)):
                    substeps.extend(edges)
                    cur = cand

            if not substeps or cur.digest == part.digest:
                return None

            new_parts = [cur if g.idx == gi.idx else g.dag for g in state.groups]
            new_dag = combine_dags(state.dag, new_parts)
            if new_dag.digest == state.dag.digest:
                return None
            charted.discard(gi.group_key)
            closed.discard(gi.group_key)
            contracted.discard(gi.group_key)
            factored.discard(gi.group_key)
            next_st = build_macro_state(
                new_dag,
                charted_keys=frozenset(charted),
                closed_keys=frozenset(closed),
                contracted_keys=frozenset(contracted),
                factored_keys=frozenset(factored),
                deadline=min(overall_deadline, time.monotonic() + 5.0),
            )
            proof = {
                "schema": "macro-pole-step-v1",
                "action": action.to_dict(),
                "target_keys": [gi.group_key],
                "target_source_digest": part.digest,
                "target_endpoint_digest": cur.digest,
                "substeps": substeps,
            }
            return _MacroEdge(action=action, child=next_st, proof=proof)

        elif action.kind == "merge_pair":
            i, j = action.groups
            gi, gj = state.groups[i], state.groups[j]
            pair_dag = combine_dags(state.dag, [gi.dag, gj.dag])
            pair_before = cached_metric(pair_dag, min(deadline, time.monotonic() + 2.0))
            cand, pr = _chart(pair_dag, deadline)
            pair_after = cached_metric(cand, min(deadline, time.monotonic() + 2.0))

            improved = metric_key(pair_after) < metric_key(pair_before)
            max_allowed_T = max(64, int(pair_before["T"] or 16) * 4)
            cand_T = int(pair_after["T"]) if pair_after["T"] is not None else max_allowed_T + 1
            accept = improved or (allow_nonmonotonic_merge and cand.digest != pair_dag.digest and cand_T <= max_allowed_T)
            if not accept or cand.digest == pair_dag.digest:
                return None

            remaining = [g.dag for g in state.groups if g.idx not in (i, j)]
            new_dag = combine_dags(state.dag, [*remaining, cand])
            if new_dag.digest == state.dag.digest:
                return None
            next_st = build_macro_state(
                new_dag,
                charted_keys=frozenset(charted - {gi.group_key, gj.group_key}),
                closed_keys=frozenset(closed - {gi.group_key, gj.group_key}),
                contracted_keys=frozenset(contracted - {gi.group_key, gj.group_key}),
                factored_keys=frozenset(factored - {gi.group_key, gj.group_key}),
                deadline=min(overall_deadline, time.monotonic() + 5.0),
            )
            proof = {
                "schema": "macro-pole-step-v1",
                "action": action.to_dict(),
                "target_keys": [gi.group_key, gj.group_key],
                "target_source_digest": pair_dag.digest,
                "target_endpoint_digest": cand.digest,
                "substeps": [
                    {
                        "kind": "direct",
                        "method": "exact_chart",
                        "source": pair_dag.digest,
                        "endpoint": cand.record,
                        "proof": pr,
                    }
                ],
            }
            return _MacroEdge(action=action, child=next_st, proof=proof)
    except (TimeoutError, MetricUnavailable, ValueError, ArithmeticError):
        return None
    return None


def verify_macro_pole_step(
    source: CutDAG,
    endpoint: CutDAG,
    proof: dict[str, Any],
    replay_substeps: Callable[[CutDAG, list[dict[str, Any]], float | None], tuple[CutDAG, list[CutDAG]]],
    *,
    deadline: float | None = None,
) -> list[CutDAG]:
    """Independently replay one ``macro-pole-step-v1`` step on exact pole partitions."""
    if proof.get("schema") != "macro-pole-step-v1":
        raise ValueError("invalid macro_pole proof schema")
    lim = deadline if deadline is not None else time.monotonic() + 30.0
    blocks, _ = partition_pole_groups(source, deadline=lim)
    recombined = combine_dags(source, list(blocks.values()))
    if measure_laurent(recombined, deadline=lim) != measure_laurent(source, deadline=lim):
        raise ValueError("macro_pole source Laurent partition mismatch")

    target_keys: list[str] = list(proof["target_keys"])
    if not target_keys or len(target_keys) > 2 or any(k not in blocks for k in target_keys):
        raise ValueError(f"macro_pole target_keys invalid or missing: {target_keys}")

    target_dag = blocks[target_keys[0]] if len(target_keys) == 1 else combine_dags(source, [blocks[k] for k in target_keys])
    if target_dag.digest != proof["target_source_digest"]:
        raise ValueError("macro_pole target source digest mismatch")

    replayed_target, extra_guards = replay_substeps(target_dag, proof["substeps"], deadline)
    if replayed_target.digest != proof["target_endpoint_digest"]:
        raise ValueError("macro_pole target endpoint digest mismatch")

    remaining = [blocks[k] for k in sorted(blocks.keys()) if k not in set(target_keys)]
    rebuilt = combine_dags(source, [*remaining, replayed_target])
    if rebuilt.digest != endpoint.digest:
        if measure_laurent(rebuilt, deadline=lim) != measure_laurent(endpoint, deadline=lim):
            raise ValueError("macro_pole reassembled endpoint Laurent mismatch")
    return extra_guards


def _relative_gain(s: MacroState, end: MacroState) -> float:
    if s.T == end.T:
        return (s.C - end.C) / max(s.C, end.C, 1) / (s.T + 1)
    return (s.T - end.T) / max(1, s.T)


@dataclass
class _MCTSNode:
    priors: list[float]
    value: float
    visits: list[int]
    sums: list[float]
    order: list[int]


def run_macro_pole_mcts(
    dag: CutDAG,
    *,
    mode: Literal["learned", "uniform"] = "learned",
    model_dir: str | Path | None = None,
    expected_sha256: str | None = None,
    simulations: int = 24,
    max_depth: int = 3,
    c_puct: float = 1.5,
    action_seconds: float = 8.0,
    total_seconds: float = 45.0,
    deadline: float | None = None,
    seed: int = 512,
    device: str = "cpu",
) -> tuple[CutDAG, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Macro Pole-Group MCTS (learned or equal-budget uniform) and emit verifiable ``stages`` edges.

    Returns ``(best_dag, new_stages, rounds_log, inference_log, stats)``.
    Only accepts a path that strictly improves ``(T, C)`` over ``dag``.
    """
    t0 = time.monotonic()
    overall = min(deadline, t0 + total_seconds) if deadline is not None else (t0 + total_seconds)
    root = build_macro_state(dag, deadline=min(overall, t0 + 10.0))
    if len(root.groups) < 2 or not root.actions:
        return dag, [], [], [], {"applied": False, "groups": len(root.groups), "forwards": 0, "simulations": 0}

    model: MacroPolePolicyValueNet | None = None
    if mode == "learned":
        model = resolve_macro_pole_model(model_dir, expected_sha256, device=device)

    rng = random.Random(seed)
    chart_cache: dict[str, tuple[CutDAG, dict[str, Any]]] = {}
    transitions: dict[tuple[str, tuple[str, tuple[int, ...]]], _MacroEdge | None] = {}
    states: dict[str, MacroState] = {root.digest_str: root}
    nodes: dict[str, _MCTSNode] = {}
    inference: list[dict[str, Any]] = []
    forwards = 0

    def get_node(s: MacroState) -> _MCTSNode:
        nonlocal forwards
        if s.digest_str not in nodes:
            count = len(s.actions)
            priors, value = [1.0 / max(1, count)] * count, 0.0
            if count and mode == "learned":
                assert model is not None
                with torch.inference_mode():
                    logits, v, _ = model(*encode_state_tensors(s, device))
                    forwards += 1
                    priors = logits.softmax(0).tolist()
                    value = float(v.item())
                inference.append(
                    {
                        "network": "macro_pole",
                        "state": s.digest_str,
                        "groups": len(s.groups),
                        "actions": count,
                        "value": value,
                    }
                )
            order = list(range(count))
            rng.shuffle(order)
            nodes[s.digest_str] = _MCTSNode(priors, value, [0] * count, [0.0] * count, order)
        return nodes[s.digest_str]

    def step_edge(s: MacroState, a: MacroAction) -> _MacroEdge | None:
        key = (s.digest_str, a.key)
        if key in transitions:
            return transitions[key]
        edge = _apply_macro_with_proof(
            s,
            a,
            action_seconds=action_seconds,
            overall_deadline=overall,
            chart_cache=chart_cache,
        )
        if edge is not None:
            canon_child = states.setdefault(edge.child.digest_str, edge.child)
            edge = _MacroEdge(action=edge.action, child=canon_child, proof=edge.proof)
        transitions[key] = edge
        return edge

    best_path: list[tuple[MacroState, _MacroEdge]] = []
    best_key = (root.T, root.C)

    def simulate(s: MacroState, path: list[tuple[MacroState, _MacroEdge]], seen: set[str]) -> tuple[MacroState, float] | None:
        nonlocal best_path, best_key
        if time.monotonic() >= overall - 0.5:
            return None
        n = get_node(s)
        scale = c_puct * math.sqrt(1 + sum(n.visits))

        def score(idx: int) -> float:
            return n.sums[idx] / max(1, n.visits[idx]) + scale * n.priors[idx] / (1 + n.visits[idx])

        for idx in sorted(n.order, key=score, reverse=True):
            if time.monotonic() >= overall - 0.5:
                return None
            action = s.actions[idx]
            fresh = (s.digest_str, action.key) not in transitions
            edge = step_edge(s, action)
            child = edge.child if edge is not None else None
            if (
                edge is None
                or child is None
                or child.digest_str in seen
                or (action.kind != "merge_pair" and (child.T, child.C) >= (s.T, s.C))
            ):
                if not fresh:
                    continue
                leaf, val = s, 0.0
            else:
                branch = path + [(s, edge)]
                if (child.T, child.C) < best_key:
                    best_path, best_key = branch, (child.T, child.C)
                if fresh:
                    leaf = child
                    val = get_node(child).value if len(branch) < max_depth else 0.0
                elif len(branch) < max_depth:
                    outcome = simulate(child, branch, seen | {child.digest_str})
                    if outcome is None:
                        continue
                    leaf, val = outcome
                else:
                    continue
            n.visits[idx] += 1
            g = _relative_gain(s, leaf)
            n.sums[idx] += max(0.0, min(1.0, g + (1.0 - g) * val))
            return leaf, val
        return None

    sims_done = 0
    for _ in range(simulations):
        if time.monotonic() >= overall - 0.5 or best_key[0] <= 1:
            break
        if simulate(root, [], {root.digest_str}) is None:
            break
        sims_done += 1

    new_stages: list[dict[str, Any]] = []
    if best_path and best_key < (root.T, root.C):
        for prev_s, edge in best_path:
            new_stages.append(
                {
                    "kind": "direct",
                    "method": "macro_pole",
                    "source": prev_s.dag.digest,
                    "endpoint": edge.child.dag.record,
                    "proof": edge.proof,
                }
            )
        end_dag = best_path[-1][1].child.dag
    else:
        end_dag = dag

    elapsed = time.monotonic() - t0
    round_row = {
        "network": f"macro_pole_{mode}",
        "round": 0,
        "groups_initial": len(root.groups),
        "before": {"T": root.T, "C": root.C, "digest": root.digest_str},
        "after": {"T": best_key[0], "C": best_key[1], "digest": end_dag.digest},
        "used": bool(new_stages),
        "selected_actions": [e.action.to_dict() for _, e in best_path] if new_stages else [],
        "simulations": sims_done,
        "transitions_evaluated": len(transitions),
        "forwards": forwards,
        "seconds": elapsed,
    }
    stats = {
        "applied": bool(new_stages),
        "mode": mode,
        "groups_initial": len(root.groups),
        "steps": len(new_stages),
        "forwards": forwards,
        "simulations": sims_done,
        "transitions_evaluated": len(transitions),
        "seconds": elapsed,
    }
    return end_dag, new_stages, [round_row], inference, stats
