"""Stable exception taxonomy for untrusted data boundaries."""

from __future__ import annotations


class DataIOError(ValueError):
    """Base class for deterministic, fail-closed data errors."""


class StrictJSONError(DataIOError):
    """JSON syntax, canonicalization, or resource-limit failure."""


class SchemaValidationError(DataIOError):
    """A decoded object does not satisfy its declared schema."""


class IntegrityError(DataIOError):
    """A digest, byte count, reference, or ordering commitment differs."""


class SplitLeakageError(DataIOError):
    """At least one protected identity crosses dataset splits."""


__all__ = [
    "DataIOError",
    "IntegrityError",
    "SchemaValidationError",
    "SplitLeakageError",
    "StrictJSONError",
]
