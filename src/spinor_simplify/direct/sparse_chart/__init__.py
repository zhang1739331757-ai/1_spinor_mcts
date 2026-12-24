"""General target-blind sparse coordinate chart, native bracket dictionary, and delayed-combine direct tools.

Derived purely from the current parameter-free expression, declared momentum rows,
and original nonzero denominator guards. Every accepted reduction is independently
verified by exact forward evaluation of the difference expression and pullback of
all chart nonzero conditions.
"""
from __future__ import annotations

from .chart import Capacity, frames, reduce, verify, verify_zero, zero
from .delayed_combine import reduce as reduce_delayed, verify as verify_delayed
from .dictionary import compact as compact_with_dictionary
from .refine import reduce as refine_residual

__all__ = [
    "Capacity",
    "compact_with_dictionary",
    "frames",
    "reduce",
    "reduce_delayed",
    "refine_residual",
    "verify",
    "verify_delayed",
    "verify_zero",
    "zero",
]
