"""Detached, canonical snapshots of exact sparse expressions."""
from __future__ import annotations

from copy import deepcopy

from .ir import KinematicContext, SparseExpression


def snapshot_sparse_expression(expression: SparseExpression) -> SparseExpression:
    """Rebuild one canonical expression without shared mutable IR objects.

    The fresh object must reproduce both canonical bytes and digest.  This also
    detects reflectively mutated source objects and stale cached identities at
    the boundary where states enter replay or provenance records.
    """

    if not isinstance(expression, SparseExpression):
        raise TypeError("replay expression must be a SparseExpression")
    try:
        original_canonical = expression.canonical_bytes
        original_digest = expression.digest
        source_context = expression.context
        context = KinematicContext(
            n_particles=source_context.n_particles,
            massless=source_context.massless,
            total_momentum_zero=source_context.total_momentum_zero,
            dimension=source_context.dimension,
            metric=source_context.metric,
            epsilon0123=source_context.epsilon0123,
        )
        snapshot = SparseExpression(
            deepcopy(expression.terms),
            context=context,
        )
        snapshot_canonical = snapshot.canonical_bytes
        snapshot_digest = snapshot.digest
    except ValueError as error:
        raise ValueError(
            "replay expression has stale canonical bytes or digest"
        ) from error
    if snapshot_canonical != original_canonical or snapshot_digest != original_digest:
        raise ValueError("replay expression has stale canonical bytes or digest")
    return snapshot


__all__ = ["snapshot_sparse_expression"]
