"""Deterministic exact identities and closure reduction."""

from .closure import (
    ClosureResult,
    enumerate_closures,
    reduce_closure_round,
    reduce_until_plateau,
    replay_closure,
)
from .identities import (
    ActionRef,
    apply_action,
    core_actions,
    iter_core_actions,
    lower_frontend,
)

__all__ = [
    "ActionRef",
    "ClosureResult",
    "apply_action",
    "core_actions",
    "enumerate_closures",
    "iter_core_actions",
    "lower_frontend",
    "reduce_closure_round",
    "reduce_until_plateau",
    "replay_closure",
]
