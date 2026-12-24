"""Versioned, exact DTOs used by dataset and replay layers."""

from .content import ContentDigest
from .lineage import DatasetSplit, SplitIdentityRecord
from .outcomes import (
    CensorReason,
    GenerationAttemptRecord,
    GenerationStatus,
    SolverOutcome,
    SolverOutcomeRecord,
)
from .state import StateRecord, make_state_record, verify_state_expression

__all__ = [
    "CensorReason",
    "ContentDigest",
    "DatasetSplit",
    "GenerationAttemptRecord",
    "GenerationStatus",
    "SolverOutcome",
    "SolverOutcomeRecord",
    "SplitIdentityRecord",
    "StateRecord",
    "make_state_record",
    "verify_state_expression",
]
