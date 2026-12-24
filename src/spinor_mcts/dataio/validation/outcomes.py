"""Aggregate checks that preserve construction/solver counting grains."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from ..errors import IntegrityError
from ..schema.outcomes import GenerationAttemptRecord, GenerationStatus


def audit_generation_attempts(
    attempts: Iterable[GenerationAttemptRecord],
    *,
    expected_attempt_count: int | None = None,
) -> dict[str, object]:
    """Count each construction attempt exactly once by its top-level status."""

    owned = tuple(attempts)
    if expected_attempt_count is not None and (
        type(expected_attempt_count) is not int or expected_attempt_count < 0
    ):
        raise ValueError("expected_attempt_count must be a non-negative integer")
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    nested_solver_count = 0
    train_eligible_count = 0
    quarantine_count = 0
    for attempt in owned:
        if type(attempt) is not GenerationAttemptRecord:
            raise TypeError("generation audit accepts exact GenerationAttemptRecord values")
        attempt.__post_init__()
        if attempt.attempt_id in seen:
            raise IntegrityError(f"duplicate generation attempt_id {attempt.attempt_id!r}")
        seen.add(attempt.attempt_id)
        counts[attempt.status.value] += 1
        nested_solver_count += int(attempt.solver is not None)
        train_eligible_count += int(attempt.training_eligible)
        quarantine_count += int(attempt.status is GenerationStatus.INVALID)
    actual_count = len(owned)
    if expected_attempt_count is not None and actual_count != expected_attempt_count:
        raise IntegrityError(
            "generation attempt count differs: "
            f"expected={expected_attempt_count}, actual={actual_count}"
        )
    exhaustive_counts = {
        status.value: counts.get(status.value, 0) for status in GenerationStatus
    }
    if sum(exhaustive_counts.values()) != actual_count:
        raise IntegrityError("generation status counts do not conserve attempt count")
    return {
        "attempt_count": actual_count,
        "generation_status_counts": exhaustive_counts,
        "nested_solver_count": nested_solver_count,
        "quarantine_count": quarantine_count,
        "training_eligible_count": train_eligible_count,
    }


__all__ = ["audit_generation_attempts"]
