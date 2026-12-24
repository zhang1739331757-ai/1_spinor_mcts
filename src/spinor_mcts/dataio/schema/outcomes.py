"""Non-overlapping construction and solver outcome taxonomies.

Construction admission is not mathematical solving.  In particular, an
admission rejection or a bounded/operational miss can never manufacture the
global ``-1`` label reserved for a certified ``proven_failure``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from ._validation import (
    enum_value,
    exact_bool,
    exact_fields,
    exact_integer,
    exact_object,
    exact_text,
    identifier,
    optional_sha256,
    sha256_hex,
)


SOLVER_OUTCOME_SCHEMA = "spinor-mcts.solver-outcome"
SOLVER_OUTCOME_VERSION = 1
GENERATION_ATTEMPT_SCHEMA = "spinor-mcts.generation-attempt"
GENERATION_ATTEMPT_VERSION = 1


class GenerationStatus(str, Enum):
    """Result of constructing and admitting one prospective data episode."""

    PUBLISHED = "published"
    ADMISSION_REJECTED = "admission_rejected"
    GENERATION_CENSORED = "generation_censored"
    INVALID = "invalid"


class SolverOutcome(str, Enum):
    """Mutually exclusive result of an actually started solver episode."""

    SUCCESS = "success"
    PROVEN_FAILURE = "proven_failure"
    CENSORED = "censored"


class CensorReason(str, Enum):
    """Operational or declared-envelope reasons that carry no global -1 label."""

    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    GLOBAL_CAP = "global_cap"
    TRUNCATED = "truncated"
    EXTERNAL_INTERRUPT = "external_interrupt"
    BOUNDED_ENVELOPE_EXHAUSTED = "bounded_envelope_exhausted"
    OPERATIONAL_BUDGET_MISS = "operational_budget_miss"


@dataclass(frozen=True)
class SolverOutcomeRecord:
    """One solver result with enough evidence to prevent label pollution."""

    outcome: SolverOutcome
    censor_reason: CensorReason | None = None
    proof_certificate_sha256: str | None = None
    proof_scope_digest: str | None = None
    search_envelope_complete: bool | None = None
    schema: str = SOLVER_OUTCOME_SCHEMA
    schema_version: int = SOLVER_OUTCOME_VERSION

    def __post_init__(self) -> None:
        if type(self.schema) is not str or self.schema != SOLVER_OUTCOME_SCHEMA:
            raise ValueError("solver outcome schema differs")
        if type(self.schema_version) is not int or (
            self.schema_version != SOLVER_OUTCOME_VERSION
        ):
            raise ValueError("solver outcome schema version differs")
        if type(self.outcome) is not SolverOutcome:
            raise TypeError("solver outcome must use the SolverOutcome enum")
        if self.censor_reason is not None and type(self.censor_reason) is not CensorReason:
            raise TypeError("censor reason must use the CensorReason enum")
        optional_sha256(
            self.proof_certificate_sha256,
            "solver outcome proof_certificate_sha256",
        )
        optional_sha256(
            self.proof_scope_digest,
            "solver outcome proof_scope_digest",
        )
        if self.search_envelope_complete is not None:
            exact_bool(
                self.search_envelope_complete,
                "solver outcome search_envelope_complete",
            )

        if self.outcome is SolverOutcome.SUCCESS:
            if any(
                value is not None
                for value in (
                    self.censor_reason,
                    self.proof_certificate_sha256,
                    self.proof_scope_digest,
                    self.search_envelope_complete,
                )
            ):
                raise ValueError("success cannot carry censor or failure proof fields")
            return

        if self.outcome is SolverOutcome.PROVEN_FAILURE:
            if self.censor_reason is not None:
                raise ValueError("proven_failure cannot carry a censor reason")
            if self.proof_certificate_sha256 is None or self.proof_scope_digest is None:
                raise ValueError(
                    "proven_failure requires certificate and global proof-scope digests"
                )
            if self.search_envelope_complete is not True:
                raise ValueError("proven_failure requires a complete proof declaration")
            return

        if self.censor_reason is None:
            raise ValueError("censored solver outcome requires one censor reason")
        if self.proof_certificate_sha256 is not None:
            raise ValueError("censored outcome cannot carry a global failure certificate")
        bounded = self.censor_reason is CensorReason.BOUNDED_ENVELOPE_EXHAUSTED
        if bounded:
            if self.proof_scope_digest is None or self.search_envelope_complete is not True:
                raise ValueError(
                    "bounded envelope censor requires its scope digest and complete envelope"
                )
        elif self.proof_scope_digest is not None:
            raise ValueError("only bounded envelope censor may carry proof_scope_digest")
        elif self.search_envelope_complete is not False:
            raise ValueError(
                "operational censor must explicitly declare search_envelope_complete=false"
            )

    @property
    def global_value_target(self) -> tuple[int | None, bool]:
        """Return the only authorized global solver label and its mask."""

        if self.outcome is SolverOutcome.SUCCESS:
            return 1, True
        if self.outcome is SolverOutcome.PROVEN_FAILURE:
            return -1, True
        return None, False

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "censor_reason": (
                None if self.censor_reason is None else self.censor_reason.value
            ),
            "outcome": self.outcome.value,
            "proof_certificate_sha256": self.proof_certificate_sha256,
            "proof_scope_digest": self.proof_scope_digest,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "search_envelope_complete": self.search_envelope_complete,
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "SolverOutcomeRecord":
        record = exact_object(value, "solver outcome")
        exact_fields(
            record,
            required={
                "censor_reason",
                "outcome",
                "proof_certificate_sha256",
                "proof_scope_digest",
                "schema",
                "schema_version",
                "search_envelope_complete",
            },
            where="solver outcome",
        )
        raw_censor = record["censor_reason"]
        return cls(
            outcome=enum_value(SolverOutcome, record["outcome"], "solver outcome"),
            censor_reason=(
                None
                if raw_censor is None
                else enum_value(CensorReason, raw_censor, "solver censor_reason")
            ),
            proof_certificate_sha256=optional_sha256(
                record["proof_certificate_sha256"],
                "solver outcome proof_certificate_sha256",
            ),
            proof_scope_digest=optional_sha256(
                record["proof_scope_digest"],
                "solver outcome proof_scope_digest",
            ),
            search_envelope_complete=(
                None
                if record["search_envelope_complete"] is None
                else exact_bool(
                    record["search_envelope_complete"],
                    "solver outcome search_envelope_complete",
                )
            ),
            schema=exact_text(record["schema"], "solver outcome schema"),
            schema_version=exact_integer(
                record["schema_version"],
                "solver outcome schema_version",
                minimum=1,
            ),
        )


@dataclass(frozen=True)
class GenerationAttemptRecord:
    """Construction/admission status kept independent from solver outcome."""

    attempt_id: str
    status: GenerationStatus
    rejection_reason: str | None = None
    generation_censor_reason: CensorReason | None = None
    quarantine_reason: str | None = None
    solver_success_required: bool = False
    solver: SolverOutcomeRecord | None = None
    schema: str = GENERATION_ATTEMPT_SCHEMA
    schema_version: int = GENERATION_ATTEMPT_VERSION

    def __post_init__(self) -> None:
        identifier(self.attempt_id, "generation attempt_id")
        if type(self.status) is not GenerationStatus:
            raise TypeError("generation status must use the GenerationStatus enum")
        if self.rejection_reason is not None:
            exact_text(self.rejection_reason, "generation rejection_reason")
        if self.generation_censor_reason is not None and type(
            self.generation_censor_reason
        ) is not CensorReason:
            raise TypeError("generation censor reason must use the CensorReason enum")
        if self.quarantine_reason is not None:
            exact_text(self.quarantine_reason, "generation quarantine_reason")
        exact_bool(
            self.solver_success_required,
            "generation solver_success_required",
        )
        if self.solver is not None:
            if type(self.solver) is not SolverOutcomeRecord:
                raise TypeError("generation solver must be a SolverOutcomeRecord")
            self.solver.__post_init__()
        if type(self.schema) is not str or self.schema != GENERATION_ATTEMPT_SCHEMA:
            raise ValueError("generation attempt schema differs")
        if type(self.schema_version) is not int or (
            self.schema_version != GENERATION_ATTEMPT_VERSION
        ):
            raise ValueError("generation attempt schema version differs")

        if self.status is GenerationStatus.PUBLISHED:
            if any(
                value is not None
                for value in (
                    self.rejection_reason,
                    self.generation_censor_reason,
                    self.quarantine_reason,
                )
            ):
                raise ValueError("published generation cannot carry rejection/censor/error")
            if self.solver_success_required and (
                self.solver is None or self.solver.outcome is not SolverOutcome.SUCCESS
            ):
                raise ValueError(
                    "published generation requiring solver success must contain success"
                )
            return

        if self.status is GenerationStatus.ADMISSION_REJECTED:
            if self.rejection_reason is None:
                raise ValueError("admission_rejected requires rejection_reason")
            if any(
                value is not None
                for value in (
                    self.generation_censor_reason,
                    self.quarantine_reason,
                    self.solver,
                )
            ) or self.solver_success_required:
                raise ValueError(
                    "admission_rejected cannot be represented as solver/censor/invalid"
                )
            return

        if self.status is GenerationStatus.GENERATION_CENSORED:
            if self.generation_censor_reason is None:
                raise ValueError("generation_censored requires generation_censor_reason")
            if self.rejection_reason is not None or self.quarantine_reason is not None:
                raise ValueError("generation_censored cannot carry rejection/invalid reason")
            if self.solver is not None and self.solver.outcome is not SolverOutcome.CENSORED:
                raise ValueError("generation_censored nested solver must also be censored")
            return

        if self.quarantine_reason is None:
            raise ValueError("invalid generation requires quarantine_reason")
        if any(
            value is not None
            for value in (
                self.rejection_reason,
                self.generation_censor_reason,
                self.solver,
            )
        ) or self.solver_success_required:
            raise ValueError("invalid generation belongs only to quarantine")

    @property
    def training_eligible(self) -> bool:
        return self.status is GenerationStatus.PUBLISHED

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "attempt_id": self.attempt_id,
            "generation_censor_reason": (
                None
                if self.generation_censor_reason is None
                else self.generation_censor_reason.value
            ),
            "quarantine_reason": self.quarantine_reason,
            "rejection_reason": self.rejection_reason,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "solver": None if self.solver is None else self.solver.to_record(),
            "solver_success_required": self.solver_success_required,
            "status": self.status.value,
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "GenerationAttemptRecord":
        record = exact_object(value, "generation attempt")
        exact_fields(
            record,
            required={
                "attempt_id",
                "generation_censor_reason",
                "quarantine_reason",
                "rejection_reason",
                "schema",
                "schema_version",
                "solver",
                "solver_success_required",
                "status",
            },
            where="generation attempt",
        )
        raw_censor = record["generation_censor_reason"]
        raw_solver = record["solver"]
        return cls(
            attempt_id=identifier(record["attempt_id"], "generation attempt_id"),
            status=enum_value(
                GenerationStatus,
                record["status"],
                "generation status",
            ),
            rejection_reason=(
                None
                if record["rejection_reason"] is None
                else exact_text(
                    record["rejection_reason"],
                    "generation rejection_reason",
                )
            ),
            generation_censor_reason=(
                None
                if raw_censor is None
                else enum_value(
                    CensorReason,
                    raw_censor,
                    "generation censor_reason",
                )
            ),
            quarantine_reason=(
                None
                if record["quarantine_reason"] is None
                else exact_text(
                    record["quarantine_reason"],
                    "generation quarantine_reason",
                )
            ),
            solver_success_required=exact_bool(
                record["solver_success_required"],
                "generation solver_success_required",
            ),
            solver=(
                None
                if raw_solver is None
                else SolverOutcomeRecord.from_record(
                    exact_object(raw_solver, "generation nested solver")
                )
            ),
            schema=exact_text(record["schema"], "generation schema"),
            schema_version=exact_integer(
                record["schema_version"],
                "generation schema_version",
                minimum=1,
            ),
        )


__all__ = [
    "CensorReason",
    "GENERATION_ATTEMPT_SCHEMA",
    "GENERATION_ATTEMPT_VERSION",
    "GenerationAttemptRecord",
    "GenerationStatus",
    "SOLVER_OUTCOME_SCHEMA",
    "SOLVER_OUTCOME_VERSION",
    "SolverOutcome",
    "SolverOutcomeRecord",
]
