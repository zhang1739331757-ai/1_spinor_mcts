"""Fresh replay services layered above exact core/rewrite implementations."""

from .primitive import (
    PrimitiveReplayReceipt,
    PrimitiveReplayStep,
    PrimitiveReplayer,
    ReplayOperation,
    replay_primitive_trajectory,
)
from .migration import (
    MigrationReceipt,
    load_receipt,
    make_migration_receipt,
    verify_archive_binding,
)

_SEARCH_EXPORTS = frozenset({
    "SEARCH_REPLAY_RECEIPT_VERSION", "SearchReplayError",
    "SearchReplayReceipt", "replay_fast_search",
})


def __getattr__(name: str):
    # Exact certificate codecs must remain usable without loading search.
    if name in _SEARCH_EXPORTS:
        from importlib import import_module

        value = getattr(import_module(".search", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "PrimitiveReplayReceipt",
    "PrimitiveReplayStep",
    "PrimitiveReplayer",
    "ReplayOperation",
    "replay_primitive_trajectory",
    "MigrationReceipt",
    "load_receipt",
    "make_migration_receipt",
    "verify_archive_binding",
    "SEARCH_REPLAY_RECEIPT_VERSION",
    "SearchReplayError",
    "SearchReplayReceipt",
    "replay_fast_search",
]
