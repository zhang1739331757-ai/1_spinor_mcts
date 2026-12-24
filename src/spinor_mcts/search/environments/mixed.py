"""Composable exact action-family environment.

M5 keeps the mixed boundary small: additional rule families may be injected
without making search import model or training code.  Every family still owns
exact enumeration, admission and application of its own descriptor type.
"""
from __future__ import annotations

from typing import Iterable, Protocol, Tuple, runtime_checkable

from ...core.ir import SparseExpression
from ...rewrite.identities import CORE_RULES, ActionRef, apply_action, iter_core_actions
from ..protocols import SearchAction
from .sparse import CandidateSet, SearchResourceExhausted, SparseSimplificationEnv, SparseStepResult


@runtime_checkable
class ExactActionFamily(Protocol):
    """One exact descriptor domain usable by :class:`MixedSimplificationEnv`."""

    family_id: str

    def enumerate(self, state: SparseExpression) -> Iterable[SearchAction]: ...

    def accepts(self, action: SearchAction) -> bool: ...

    def apply(self, state: SparseExpression, action: SearchAction) -> SparseExpression: ...


class CoreTermActionFamily:
    """Built-in exact Shih core term-action family."""

    family_id = "core-term-actions-v1"

    def enumerate(self, state: SparseExpression) -> Iterable[SearchAction]:
        return iter_core_actions(state, rules=CORE_RULES, include_whole=False)

    def accepts(self, action: SearchAction) -> bool:
        return type(action) is ActionRef and action.scope == "term"

    def apply(self, state: SparseExpression, action: SearchAction) -> SparseExpression:
        if type(action) is not ActionRef or action.scope != "term":
            raise TypeError("core term family requires a term-scoped ActionRef")
        return apply_action(state, action)


class MixedSimplificationEnv(SparseSimplificationEnv):
    """Deterministically concatenate exact action families at every node."""

    def __init__(
        self,
        *,
        families: Tuple[ExactActionFamily, ...] = (CoreTermActionFamily(),),
        **kwargs: object,
    ) -> None:
        if type(families) is not tuple or not families:
            raise TypeError("families must be a non-empty exact tuple")
        family_ids: list[str] = []
        for family in families:
            family_id = getattr(family, "family_id", None)
            if type(family_id) is not str or not family_id:
                raise TypeError("each exact action family needs a non-empty family_id")
            if not all(callable(getattr(family, name, None)) for name in ("enumerate", "accepts", "apply")):
                raise TypeError("exact action family is missing a required method")
            family_ids.append(family_id)
        if len(family_ids) != len(set(family_ids)):
            raise ValueError("exact action family identifiers must be unique")
        super().__init__(**kwargs)
        self.families = families
        self.ruleset_version = self.ruleset_version + "+mixed:" + ",".join(family_ids)

    def candidates(self, state: SparseExpression, **kwargs: object) -> CandidateSet:
        if kwargs:
            raise TypeError("mixed environment does not accept group-local candidate arguments")
        state = self.snapshot_state(state)
        if self.is_solved(state):
            return CandidateSet(())
        actions: list[SearchAction] = []
        for family in self.families:
            for action in family.enumerate(self.snapshot_state(state)):
                actions.append(action)
                if len(actions) > self.maximum_candidates_per_node:
                    raise SearchResourceExhausted(
                        "candidate-domain",
                        limit=self.maximum_candidates_per_node,
                        observed_at_least=len(actions),
                    )
        return CandidateSet(tuple(actions))

    def transition(
        self,
        state: SparseExpression,
        action: SearchAction,
        *,
        step: int = 0,
    ) -> SparseStepResult:
        matching = tuple(family for family in self.families if family.accepts(action))
        if len(matching) != 1:
            raise ValueError("mixed action must be accepted by exactly one exact family")
        # Reuse the established exact reward/terminal semantics while replacing
        # only the exact application authority for the injected family.
        if type(action) is ActionRef and isinstance(matching[0], CoreTermActionFamily):
            return super().transition(state, action, step=step)
        if type(step) is not int or not 0 <= step < self.max_steps:
            raise ValueError("invalid episode step")
        next_state = matching[0].apply(self.snapshot_state(state), action)
        if not isinstance(next_state, SparseExpression):
            raise TypeError("exact action family returned a non-sparse state")
        # A family-specific exact successor is passed through a tiny temporary
        # environment computation by comparing complexity directly.
        from math import tanh
        from ...core.complexity import SparseComplexity

        old_cost = SparseComplexity.of(state).scalar
        new_cost = SparseComplexity.of(next_state).scalar
        dense = self.improvement_scale * tanh(
            (old_cost - new_cost) / max(old_cost, 1.0)
        ) - self.step_penalty
        success = self.is_solved(next_state)
        truncated = step + 1 >= self.max_steps and not success
        from .sparse import TERMINATION_HORIZON, TERMINATION_SOLVED

        return SparseStepResult(
            self.snapshot_state(next_state),
            float(
                dense
                + (self.success_bonus if success else 0.0)
                - (self.failure_penalty if truncated else 0.0)
            ),
            success or truncated,
            success,
            truncated,
            TERMINATION_SOLVED if success else TERMINATION_HORIZON if truncated else None,
        )


__all__ = ["CoreTermActionFamily", "ExactActionFamily", "MixedSimplificationEnv"]
