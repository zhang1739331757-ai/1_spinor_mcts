"""Dependency-light contracts for target-blind symbolic search.

The numerical model boundary deliberately stops at priors and a leaf value.
Only an exact :class:`SearchEnvironment` is allowed to enumerate descriptors
and execute a transition.
"""
from __future__ import annotations

from typing import Protocol, Sequence, Tuple, runtime_checkable

from ..core.ir import SparseExpression


@runtime_checkable
class SearchAction(Protocol):
    """Minimal immutable descriptor consumed by search and model adapters."""

    @property
    def fingerprint(self) -> bytes:
        """Stable 32-byte identity of this exact action descriptor."""

    @property
    def record(self) -> object:
        """Canonical structural record used for detached audit snapshots."""


@runtime_checkable
class PolicyValueProvider(Protocol):
    """Target-blind policy/value boundary used by all fast search backends."""

    def predict(
        self,
        state: SparseExpression,
        actions: Tuple[SearchAction, ...],
        *,
        remaining_steps: int,
    ) -> tuple[Sequence[float], float]:
        """Return one prior per descriptor and one finite value in ``[-1, 1]``."""

    def version_token(self) -> object:
        """Return an equality-comparable token that changes with provider state."""


class SearchEnvironment(Protocol):
    """Exact transition authority required by :class:`SparseMCTS`."""

    max_steps: int
    ruleset_version: str

    def prepare_for_search(self, state: SparseExpression) -> SparseExpression: ...

    def snapshot_state(self, state: SparseExpression) -> SparseExpression: ...

    def is_solved(self, state: SparseExpression) -> bool: ...

    def node_key(self, state: SparseExpression, remaining_steps: int) -> object: ...

    def candidates(self, state: SparseExpression) -> object: ...

    def transition(
        self,
        state: SparseExpression,
        action: SearchAction,
        *,
        step: int = 0,
    ) -> object: ...


__all__ = ["PolicyValueProvider", "SearchAction", "SearchEnvironment"]
