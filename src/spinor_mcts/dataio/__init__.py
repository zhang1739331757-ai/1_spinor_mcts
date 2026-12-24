"""Dependency-light dataset contracts and integrity helpers.

The :mod:`spinor_mcts.dataio` layer is deliberately independent of symbolic
rewriting, search, and machine-learning backends.  Mathematical replay is an
injected service owned by later migration stages; this package only validates
syntax, schemas, content hashes, references, and split isolation.
"""

from .errors import (
    DataIOError,
    IntegrityError,
    SchemaValidationError,
    SplitLeakageError,
    StrictJSONError,
)

__all__ = [
    "DataIOError",
    "IntegrityError",
    "SchemaValidationError",
    "SplitLeakageError",
    "StrictJSONError",
]
