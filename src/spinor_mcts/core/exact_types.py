"""Shared exact scalar validators for canonical symbolic source objects.

Python deliberately makes ``bool`` a subclass of ``int`` and compares many
floating-point integers equal to their integer counterparts.  Neither
behaviour is acceptable at a canonical symbolic boundary: two differently
typed source documents must not silently acquire the same expression digest.

This module has no project imports so both the legacy bracket layer and the
typed Laurent IR can use the same checks without creating an import cycle.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Iterable, Tuple


def require_exact_int(
    value: object,
    name: str,
    *,
    minimum: int | None = None,
) -> int:
    """Return ``value`` only when it is an exact built-in integer."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an exact integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def require_exact_label(value: object, name: str = "label") -> int:
    """Validate one positive, one-indexed particle label."""

    return require_exact_int(value, name, minimum=1)


def require_exact_labels(
    values: Iterable[object],
    name: str = "labels",
) -> Tuple[int, ...]:
    """Materialize and validate an iterable of positive exact labels."""

    try:
        result = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be iterable") from error
    for index, value in enumerate(result):
        require_exact_label(value, f"{name}[{index}]")
    return result


def require_exact_bool(value: object, name: str) -> bool:
    """Return ``value`` only when it is an exact built-in boolean."""

    if type(value) is not bool:
        raise TypeError(f"{name} must be an exact boolean")
    return value


def require_exact_str(value: object, name: str) -> str:
    """Return ``value`` only when it is an exact built-in string."""

    if type(value) is not str:
        raise TypeError(f"{name} must be an exact string")
    return value


def require_exact_rational(value: object, name: str) -> Fraction:
    """Return an exact rational without accepting coercible source types."""

    if type(value) is int:
        return Fraction(value)
    if type(value) is Fraction:
        return value
    raise TypeError(f"{name} must be an exact integer or Fraction")


def require_exact_bytes(
    value: object,
    name: str,
    *,
    length: int | None = None,
) -> bytes:
    """Return exact built-in bytes, optionally enforcing an exact length."""

    if type(value) is not bytes:
        raise TypeError(f"{name} must be exact bytes")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} bytes")
    return value


def validate_kinematic_context_fields(
    *,
    n_particles: object,
    massless: object,
    total_momentum_zero: object,
    dimension: object,
    metric: object,
    epsilon0123: object,
) -> None:
    """Validate the exact scalar field types of a kinematic context."""

    require_exact_int(n_particles, "n_particles")
    require_exact_bool(massless, "massless")
    require_exact_bool(total_momentum_zero, "total_momentum_zero")
    require_exact_int(dimension, "dimension")
    require_exact_str(metric, "metric")
    require_exact_int(epsilon0123, "epsilon0123")


__all__ = [
    "require_exact_int",
    "require_exact_label",
    "require_exact_labels",
    "require_exact_bool",
    "require_exact_bytes",
    "require_exact_rational",
    "require_exact_str",
    "validate_kinematic_context_fields",
]
