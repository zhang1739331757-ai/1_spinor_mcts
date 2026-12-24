"""Deterministic model-free policy/value providers.

These providers make the base package useful without NumPy or Torch and are
also stable fixtures for reproducibility tests.  Neither provider imports a
rewrite function or has any transition authority.
"""
from __future__ import annotations

import hashlib
from math import isfinite
from typing import Tuple

from ..core.ir import SparseExpression
from .protocols import SearchAction


def _validate_inputs(
    state: SparseExpression,
    actions: Tuple[SearchAction, ...],
    remaining_steps: int,
) -> None:
    if not isinstance(state, SparseExpression):
        raise TypeError("provider state must be a SparseExpression")
    if type(actions) is not tuple:
        raise TypeError("provider actions must be an exact tuple")
    if type(remaining_steps) is not int or remaining_steps < 0:
        raise TypeError("remaining_steps must be a non-negative exact integer")
    for action in actions:
        fingerprint = action.fingerprint
        if type(fingerprint) is not bytes or len(fingerprint) != 32:
            raise TypeError("provider action fingerprints must be exact 32-byte data")


class UniformPolicyValueProvider:
    """Assign equal descriptor priors and a neutral target-blind value."""

    VERSION = "uniform-policy-value-v1"

    def predict(
        self,
        state: SparseExpression,
        actions: Tuple[SearchAction, ...],
        *,
        remaining_steps: int,
    ) -> tuple[tuple[float, ...], float]:
        _validate_inputs(state, actions, remaining_steps)
        if not actions:
            return (), 0.0
        probability = 1.0 / len(actions)
        return (probability,) * len(actions), 0.0

    def version_token(self) -> object:
        return self.VERSION


class DeterministicHeuristicPolicyValueProvider:
    """Stable descriptor-only ranking with no successor construction.

    The small family bias is followed by a digest-derived tie breaker.  It is
    intentionally modest: exact rewards discovered by MCTS remain the source
    of improvement information.
    """

    VERSION = "deterministic-descriptor-heuristic-v1"

    _RULE_WEIGHT = {
        "schouten.isolate": 1.15,
        "momentum.linear": 1.05,
        "momentum.square": 1.0,
    }

    def predict(
        self,
        state: SparseExpression,
        actions: Tuple[SearchAction, ...],
        *,
        remaining_steps: int,
    ) -> tuple[tuple[float, ...], float]:
        _validate_inputs(state, actions, remaining_steps)
        weights: list[float] = []
        for action in actions:
            family = getattr(action, "rule_id", "")
            family_weight = self._RULE_WEIGHT.get(family, 1.0)
            tie = int.from_bytes(
                hashlib.sha256(action.fingerprint + state.digest).digest()[:8],
                "big",
            )
            weight = family_weight * (1.0 + tie / (2**64 - 1) * 1e-6)
            if not isfinite(weight) or weight <= 0.0:  # defensive contract check
                raise RuntimeError("heuristic produced an invalid prior weight")
            weights.append(weight)
        if not weights:
            return (), 0.0
        total = sum(weights)
        # A weak, bounded state-only estimate.  Targets and successor previews
        # are deliberately absent from this provider.
        value = 1.0 / (1.0 + max(state.term_count - 1, 0)) - 0.5
        value = max(-1.0, min(1.0, value))
        return tuple(weight / total for weight in weights), float(value)

    def version_token(self) -> object:
        return self.VERSION


HeuristicPolicyValueProvider = DeterministicHeuristicPolicyValueProvider


__all__ = [
    "DeterministicHeuristicPolicyValueProvider",
    "HeuristicPolicyValueProvider",
    "UniformPolicyValueProvider",
]


class StructuralPriorPolicyValueProvider:
    """Experimental source-only rank prior mixed with a bound provider.

    The rank is the native enumerator's descriptor traversal heuristic. Its
    inverse-square distribution gives every supplied action positive support.
    Actions remain in their original order; no successor or teacher is read.
    The wrapped value and model forward count are preserved, including at
    weight one. This is an explicit experimental provider, not a new default.
    """

    VERSION = "native-structural-rank-mixture-v1"

    def __init__(self, base, *, structural_weight=0.5, _context_bound=False):
        if type(structural_weight) is not float or not isfinite(structural_weight):
            raise TypeError("structural_weight must be a finite exact float")
        if not 0.0 <= structural_weight <= 1.0:
            raise ValueError("structural_weight must lie in [0, 1]")
        if not callable(getattr(base, "predict", None)) or not callable(getattr(base, "version_token", None)):
            raise TypeError("base provider must expose predict and version_token")
        self.base = base
        self.structural_weight = structural_weight
        self._context_bound = _context_bound

    @property
    def forward_evaluations_per_predict(self):
        return getattr(self.base, "forward_evaluations_per_predict", 1)

    def for_plateau(self, root, config):
        binder = getattr(self.base, "for_plateau", None)
        bound = binder(root, config) if callable(binder) else self.base
        return type(self)(bound, structural_weight=self.structural_weight,
                          _context_bound=callable(binder))

    def version_token(self):
        return (self.VERSION, self.structural_weight, self._context_bound,
                self.base.version_token())

    def predict(self, state, actions, *, remaining_steps, remaining_transitions=None):
        from math import fsum
        from ..core.algebra import Bracket
        _validate_inputs(state, actions, remaining_steps)
        kwargs = dict(remaining_steps=remaining_steps)
        if self._context_bound:
            if type(remaining_transitions) is not int or remaining_transitions < 0:
                raise TypeError("bound provider needs nonnegative remaining_transitions")
            kwargs["remaining_transitions"] = remaining_transitions
        probabilities, value = self.base.predict(state, actions, **kwargs)
        if len(probabilities) != len(actions):
            raise ValueError("base policy length differs from actions")
        if any(not isfinite(p) or p < 0 for p in probabilities) or not isfinite(value):
            raise ValueError("base provider returned invalid probabilities or value")
        if not actions:
            return (), value
        total = fsum(probabilities)
        if abs(total - 1.0) > 1e-6:
            raise ValueError("base policy is not normalized")
        if self.structural_weight == 0.0:
            return tuple(probabilities), value
        terms = {term.term_id: term for term in state.terms}
        def rank(index):
            action = actions[index]
            term = terms[action.term_id]
            powers = dict(term.powers)
            witness = (powers.get(Bracket(action.anchor.kind, *action.params), 0)
                       if action.rule_id == "schouten.isolate" else 0)
            anchor_power = powers.get(getattr(action, "anchor", None), 0)
            return (witness <= 0, action.rule_id != "schouten.isolate",
                    abs(anchor_power - 2) + abs(witness - 2),
                    len(powers), -abs(term.coefficient), action.fingerprint)
        order = sorted(range(len(actions)), key=rank)
        weights = [0.0] * len(actions)
        for position, index in enumerate(order, 1):
            weights[index] = 1.0 / (position * position)
        normalizer = fsum(weights)
        alpha = self.structural_weight
        return tuple((1.0-alpha)*p/total + alpha*w/normalizer
                     for p, w in zip(probabilities, weights)), value


__all__.append("StructuralPriorPolicyValueProvider")


LOW_POLICY_MODES = ("actor-v1", "structural-half-v1", "structural-policy-v1")


def bind_low_policy_mode(provider, mode):
    """Explicit macro policy contract; the actor's value is always retained."""
    if mode not in LOW_POLICY_MODES:
        raise ValueError("unknown low policy mode")
    if mode == "actor-v1":
        return provider
    return StructuralPriorPolicyValueProvider(
        provider, structural_weight=0.5 if mode == "structural-half-v1" else 1.0)


__all__ += ["LOW_POLICY_MODES", "bind_low_policy_mode"]
