"""Exact sparse-expression environment for target-blind fast search."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, tanh
from typing import Iterable, Iterator, Sequence, Tuple

from ...core.complexity import SparseComplexity
from ...core.ir import NodeKey, SparseExpression
from ...core.snapshots import snapshot_sparse_expression
from ...frontend.lowering import prepare_for_search
from ...rewrite.identities import (
    CORE_RULES,
    SHIH_CORE_RULESET,
    ActionRef,
    apply_action,
    core_action_count_up_to,
    iter_core_actions,
)
from ..protocols import SearchAction


TERMINATION_SOLVED = "solved"
TERMINATION_NO_ACTIONS = "no-legal-actions"
TERMINATION_CYCLE = "cycle"
TERMINATION_HORIZON = "horizon"
TERMINATION_RESOURCE = "resource-exhausted"


class SearchResourceExhausted(RuntimeError):
    """A finite fast-search resource envelope rejected more exact work."""

    def __init__(self, reason: str, *, limit: int, observed_at_least: int) -> None:
        if type(reason) is not str or not reason:
            raise TypeError("resource reason must be non-empty text")
        if type(limit) is not int or limit < 0:
            raise TypeError("resource limit must be a non-negative exact integer")
        if type(observed_at_least) is not int or observed_at_least <= limit:
            raise TypeError("observed lower bound must exceed the resource limit")
        self.reason = reason
        self.limit = limit
        self.observed_at_least = observed_at_least
        super().__init__(
            f"{reason} exhausted (limit={limit}, observed_at_least={observed_at_least})"
        )


def _validated_fingerprint(action: SearchAction) -> bytes:
    try:
        fingerprint = action.fingerprint
    except Exception as error:
        raise TypeError("search action must expose a fingerprint") from error
    if type(fingerprint) is not bytes or len(fingerprint) != 32:
        raise TypeError("search action fingerprint must be exact 32-byte data")
    return fingerprint


@dataclass(frozen=True)
class CandidateSet:
    """One deterministic, fingerprint-deduplicated exact action domain."""

    actions: Tuple[SearchAction, ...]

    def __post_init__(self) -> None:
        if type(self.actions) is not tuple:
            raise TypeError("candidate actions must be an exact tuple")
        unique: list[SearchAction] = []
        seen: set[bytes] = set()
        for action in self.actions:
            fingerprint = _validated_fingerprint(action)
            if fingerprint not in seen:
                seen.add(fingerprint)
                unique.append(action)
        object.__setattr__(self, "actions", tuple(unique))

    @property
    def fingerprints(self) -> Tuple[bytes, ...]:
        return tuple(_validated_fingerprint(action) for action in self.actions)

    def index(self, fingerprint: bytes) -> int:
        if type(fingerprint) is not bytes or len(fingerprint) != 32:
            raise TypeError("candidate fingerprint must be exact 32-byte data")
        return self.fingerprints.index(fingerprint)

    def __len__(self) -> int:
        return len(self.actions)

    def __iter__(self) -> Iterator[SearchAction]:
        return iter(self.actions)


@dataclass(frozen=True)
class SparseStepResult:
    """Result of one exact environment transition."""

    state: SparseExpression
    reward: float
    done: bool
    success: bool
    truncated: bool = False
    terminal_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, SparseExpression):
            raise TypeError("step state must be a SparseExpression")
        if type(self.reward) is not float or not isfinite(self.reward):
            raise TypeError("step reward must be one finite exact float")
        for name in ("done", "success", "truncated"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be an exact boolean")
        if self.success and (not self.done or self.truncated):
            raise ValueError("a successful transition must be done and not truncated")
        if self.truncated and (not self.done or self.success):
            raise ValueError("a truncated transition must be done and unsuccessful")
        expected = (
            TERMINATION_SOLVED
            if self.success
            else TERMINATION_HORIZON
            if self.truncated
            else None
        )
        if self.terminal_reason is None and expected is not None:
            # Preserve the v1 positional constructor while making the reason
            # explicit on every migrated result.
            object.__setattr__(self, "terminal_reason", expected)
        if self.terminal_reason != expected:
            raise ValueError("step terminal reason is inconsistent")


def _finite_number(value: object, name: str) -> float:
    if type(value) is bool:
        raise TypeError(f"{name} cannot be boolean")
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


class SparseSimplificationEnv:
    """Target-blind dynamic-action MDP whose transitions are exact rewrites."""

    def __init__(
        self,
        *,
        max_steps: int = 128,
        ruleset_version: str = SHIH_CORE_RULESET,
        rules: Sequence[str] = CORE_RULES,
        include_whole_actions: bool = False,
        maximum_candidates_per_node: int = 1_000_000,
        step_penalty: float = 0.005,
        improvement_scale: float = 0.25,
        success_bonus: float = 0.75,
        failure_penalty: float = 0.20,
    ) -> None:
        if type(max_steps) is not int or max_steps <= 0:
            raise TypeError("max_steps must be a positive exact integer")
        if type(ruleset_version) is not str or not ruleset_version:
            raise TypeError("ruleset_version must be non-empty exact text")
        if isinstance(rules, (str, bytes, bytearray, memoryview)):
            raise TypeError("rules must be a sequence of rule identifiers")
        normalized_rules = tuple(rules)
        if any(type(rule) is not str for rule in normalized_rules):
            raise TypeError("rule identifiers must be exact strings")
        unknown = set(normalized_rules) - set(CORE_RULES)
        if unknown or len(set(normalized_rules)) != len(normalized_rules):
            raise ValueError("rules must be a unique subset of CORE_RULES")
        if type(include_whole_actions) is not bool:
            raise TypeError("include_whole_actions must be an exact boolean")
        if (
            type(maximum_candidates_per_node) is not int
            or maximum_candidates_per_node <= 0
        ):
            raise TypeError(
                "maximum_candidates_per_node must be a positive exact integer"
            )
        self.max_steps = max_steps
        self.ruleset_version = ruleset_version
        self.rules = normalized_rules
        self.include_whole_actions = include_whole_actions
        self.maximum_candidates_per_node = maximum_candidates_per_node
        self.step_penalty = _finite_number(step_penalty, "step_penalty")
        self.improvement_scale = _finite_number(
            improvement_scale, "improvement_scale"
        )
        self.success_bonus = _finite_number(success_bonus, "success_bonus")
        self.failure_penalty = _finite_number(failure_penalty, "failure_penalty")
        if self.improvement_scale < 0.0:
            raise ValueError("improvement_scale must be non-negative")

    @staticmethod
    def prepare_for_search(state: SparseExpression) -> SparseExpression:
        return snapshot_sparse_expression(prepare_for_search(state))

    @staticmethod
    def snapshot_state(state: SparseExpression) -> SparseExpression:
        return snapshot_sparse_expression(state)

    @staticmethod
    def is_solved(state: SparseExpression) -> bool:
        if not isinstance(state, SparseExpression):
            raise TypeError("search state must be a SparseExpression")
        return state.term_count <= 1 and state.is_bracket_only

    def node_key(self, state: SparseExpression, remaining_steps: int) -> NodeKey:
        return NodeKey.of(state, remaining_steps, self.ruleset_version)

    def state_key(self, state: SparseExpression, remaining_steps: int) -> NodeKey:
        """Compatibility alias for the early environment API."""

        return self.node_key(state, remaining_steps)

    def candidates(
        self,
        state: SparseExpression,
        *,
        term_ids: Iterable[bytes] | None = None,
    ) -> CandidateSet:
        state = snapshot_sparse_expression(state)
        if self.is_solved(state):
            return CandidateSet(())
        if term_ids is None:
            source = state
            include_whole = self.include_whole_actions
        else:
            if isinstance(term_ids, (bytes, bytearray, memoryview)):
                raise TypeError("term_ids must be an iterable of digests")
            selected_ids = set(term_ids)
            if any(type(term_id) is not bytes or len(term_id) != 32 for term_id in selected_ids):
                raise TypeError("term IDs must be exact 32-byte data")
            missing = selected_ids - {term.term_id for term in state.terms}
            if missing:
                raise ValueError("group references terms absent from the state")
            source = SparseExpression(
                (term for term in state.terms if term.term_id in selected_ids),
                context=state.context,
            )
            include_whole = False
        count = core_action_count_up_to(
            source,
            limit=self.maximum_candidates_per_node,
            rules=self.rules,
            include_whole=include_whole,
        )
        if count > self.maximum_candidates_per_node:
            raise SearchResourceExhausted(
                "candidate-domain",
                limit=self.maximum_candidates_per_node,
                observed_at_least=count,
            )
        actions = tuple(
            iter_core_actions(
                source,
                rules=self.rules,
                include_whole=include_whole,
            )
        )
        if len(actions) != count:
            raise RuntimeError("preflight and exact candidate enumeration differ")
        return CandidateSet(actions)

    def transition(
        self,
        state: SparseExpression,
        action: SearchAction,
        *,
        step: int = 0,
    ) -> SparseStepResult:
        if type(step) is not int or not 0 <= step < self.max_steps:
            raise ValueError("invalid episode step")
        if type(action) is not ActionRef:
            raise TypeError("sparse core environment requires an exact ActionRef")
        state = snapshot_sparse_expression(state)
        if action.scope == "whole" and not self.include_whole_actions:
            raise ValueError("whole actions are disabled in this environment")
        # This is the sole semantic authority.  A provider never receives this
        # callable and cannot supply or modify the successor.
        next_state = apply_action(state, action)
        old_cost = SparseComplexity.of(state).scalar
        new_cost = SparseComplexity.of(next_state).scalar
        relative_improvement = (old_cost - new_cost) / max(old_cost, 1.0)
        dense = self.improvement_scale * tanh(relative_improvement) - self.step_penalty
        success = self.is_solved(next_state)
        truncated = step + 1 >= self.max_steps and not success
        reward = float(
            dense
            + (self.success_bonus if success else 0.0)
            - (self.failure_penalty if truncated else 0.0)
        )
        return SparseStepResult(
            state=snapshot_sparse_expression(next_state),
            reward=reward,
            done=success or truncated,
            success=success,
            truncated=truncated,
            terminal_reason=(
                TERMINATION_SOLVED
                if success
                else TERMINATION_HORIZON
                if truncated
                else None
            ),
        )


__all__ = [
    "CandidateSet",
    "SearchResourceExhausted",
    "SparseComplexity",
    "SparseSimplificationEnv",
    "SparseStepResult",
    "TERMINATION_CYCLE",
    "TERMINATION_HORIZON",
    "TERMINATION_NO_ACTIONS",
    "TERMINATION_RESOURCE",
    "TERMINATION_SOLVED",
]
