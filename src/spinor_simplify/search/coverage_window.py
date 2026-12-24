"""Rule-family coverage window wrapper for factorized GNN-MCTS inference."""
from __future__ import annotations

from collections import defaultdict
import hashlib

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.kernel.core import _native_canonical, digest  # type: ignore
from spinor_simplify.core.kernel.inference_factors import Runtime as FactorizedRuntime  # type: ignore
from spinor_simplify.core.kernel import position_network  # type: ignore


def action_family(action: dict) -> str:
    return action["method"] if action.get("kind") == "structural" else action["native"][0]


def _fast_action_digest(action: dict) -> str:
    if "native" in action:
        return hashlib.sha256(_native_canonical(action).encode()).hexdigest()
    return digest(action)


def _fast_coverage_priority(seed, state: str, action: dict) -> str:
    ad = _fast_action_digest(action)
    return hashlib.sha256(f'["coverage",{seed},"{state}","{ad}"]'.encode()).hexdigest()


_BASELINE_WINDOW = position_network.window_indices


def coverage_window_indices(actions, native, structural, nk, sk, seed, state, mode, scores):
    """Reserve explicit exploration slots for every registered rule family in ``mixed`` window mode."""
    if mode != "mixed":
        return _BASELINE_WINDOW(actions, native, structural, nk, sk, seed, state, mode, scores)

    prio_cache = {}
    def priority(idx):
        p = prio_cache.get(idx)
        if p is None:
            p = _fast_coverage_priority(seed, state, actions[idx])
            prio_cache[idx] = p
        return p

    def pick(indices, capacity):
        families = defaultdict(list)
        for idx in indices:
            families[action_family(actions[idx])].append(idx)
        rank = lambda idx: (-scores[idx], priority(idx))
        reserve = []
        for members in families.values():
            count = min(4, len(members), capacity // max(1, len(families)))
            reserve.extend(sorted(members, key=priority)[:count])
        protected = set(reserve)
        remaining = [idx for idx in indices if idx not in protected]
        return reserve + sorted(remaining, key=rank)[: capacity - len(reserve)]

    return sorted(pick(native, nk) + pick(structural, sk))


class CoverageRuntime(FactorizedRuntime):
    """Factorized ``PositionModel`` runtime with rule-family coverage and uniform-prior smoothing."""

    def predict(self, dag, actions, mass, goal, remaining, limit, seed):
        is_v2 = getattr(self.model, "schema", None) in (
            position_network.SCHEMA_V2,
            position_network.SCHEMA_V3,
            position_network.SCHEMA_V4,
        )
        if is_v2:
            def _v2_window(acts, native, structural, nk, sk, sd, st, mode, scores):
                if mode != "mixed":
                    return _BASELINE_WINDOW(acts, native, structural, nk, sk, sd, st, mode, scores)
                prio_cache = {}
                def priority(idx):
                    p = prio_cache.get(idx)
                    if p is None:
                        p = _fast_coverage_priority(sd, st, acts[idx])
                        prio_cache[idx] = p
                    return p
                def pick(indices, capacity):
                    families = defaultdict(list)
                    for idx in indices:
                        families[action_family(acts[idx])].append(idx)
                    rank = lambda idx: (-scores[idx], priority(idx))
                    reserve = []
                    for members in families.values():
                        # Reserve 2 top-scoring slots per family so learned policy stays sharp
                        count = min(2, len(members), capacity // max(1, len(families)))
                        reserve.extend(sorted(members, key=rank)[:count])
                    protected = set(reserve)
                    remaining_idx = [idx for idx in indices if idx not in protected]
                    return reserve + sorted(remaining_idx, key=rank)[: capacity - len(reserve)]
                return sorted(pick(native, nk) + pick(structural, sk))
            position_network.window_indices = _v2_window
        else:
            position_network.window_indices = coverage_window_indices
        try:
            selected, priors, value, distance = super().predict(dag, actions, mass, goal, remaining, limit, seed)
        finally:
            position_network.window_indices = _BASELINE_WINDOW
        native_cnt = sum("native" in a for a in selected)
        structural_cnt = len(selected) - native_cnt
        base = [
            (1.0 - mass) / native_cnt if "native" in a else mass / structural_cnt
            for a in selected
        ]
        # When AlphaZero root Dirichlet exploration is active at the root, avoid double-washing
        # the root prior with an additional flat uniform blend; keep the sharp 85/15 blend elsewhere.
        is_root = self.root_horizon is not None and int(remaining) == int(self.root_horizon)
        if is_root and self.root_dirichlet_epsilon > 0.0 and self.root_dirichlet_alpha > 0.0:
            return selected, priors, value, distance
        # V2/V3/V4 uses sharper 85/15 AlphaGo-style prior blend; V1 retains exact 50/50 parity
        alpha = 0.85 if is_v2 else 0.50
        blended = [alpha * p + (1.0 - alpha) * b for p, b in zip(priors, base)]
        return selected, blended, value, distance
