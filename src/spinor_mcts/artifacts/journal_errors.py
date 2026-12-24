"""Shared durable-journal errors; no storage or search dependencies."""

class SegmentedJournalError(ValueError):
    """Base class for invalid or unauthenticated journal state."""


class JournalIntegrityError(SegmentedJournalError):
    """On-disk state failed closed authentication."""


class JournalCapacityError(SegmentedJournalError):
    """A configured durable-store cap would be or already is exceeded."""


class JournalConflictError(FileExistsError):
    """A fixed receipt name is already committed to different bytes."""


class JournalReadOnlyError(SegmentedJournalError):
    """Publication was attempted through an open-existing read-only journal."""

