"""Target-blind primitive action/closure replay with an injected engine.

This module owns reference ordering and receipt integrity, not symbolic math.
The M3 rewrite layer later supplies ``PrimitiveReplayer``; no search backend is
imported and no MCTS node/visit claim is made here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from spinor_mcts.dataio.errors import IntegrityError
from spinor_mcts.dataio.schema._validation import (
    enum_value,
    exact_fields,
    exact_integer,
    exact_object,
    identifier,
    sha256_hex,
)
from spinor_mcts.dataio.schema.state import StateRecord
from spinor_mcts.dataio.validation.hashes import sha256_canonical_json


PRIMITIVE_REPLAY_RECEIPT_SCHEMA = "spinor-mcts.primitive-replay-receipt"
PRIMITIVE_REPLAY_RECEIPT_VERSION = 1


class ReplayOperation(str, Enum):
    ACTION = "action"
    CLOSURE = "closure"


@dataclass(frozen=True)
class PrimitiveReplayStep:
    """One fully attributable expected transition."""

    step_index: int
    operation: ReplayOperation
    before_state_id: str
    after_state_id: str
    action_fingerprint: str
    descriptor: Mapping[str, Any]

    def __post_init__(self) -> None:
        exact_integer(self.step_index, "replay step_index", minimum=0)
        if type(self.operation) is not ReplayOperation:
            raise TypeError("replay operation must use the ReplayOperation enum")
        sha256_hex(self.before_state_id, "replay before_state_id")
        sha256_hex(self.after_state_id, "replay after_state_id")
        sha256_hex(self.action_fingerprint, "replay action_fingerprint")
        descriptor = exact_object(self.descriptor, "replay descriptor")
        if not descriptor:
            raise ValueError("replay descriptor may not be empty")

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "action_fingerprint": self.action_fingerprint,
            "after_state_id": self.after_state_id,
            "before_state_id": self.before_state_id,
            "descriptor": dict(self.descriptor),
            "operation": self.operation.value,
            "step_index": self.step_index,
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "PrimitiveReplayStep":
        record = exact_object(value, "primitive replay step")
        exact_fields(
            record,
            required={
                "action_fingerprint",
                "after_state_id",
                "before_state_id",
                "descriptor",
                "operation",
                "step_index",
            },
            where="primitive replay step",
        )
        return cls(
            step_index=exact_integer(
                record["step_index"],
                "replay step_index",
                minimum=0,
            ),
            operation=enum_value(
                ReplayOperation,
                record["operation"],
                "replay operation",
            ),
            before_state_id=sha256_hex(
                record["before_state_id"],
                "replay before_state_id",
            ),
            after_state_id=sha256_hex(
                record["after_state_id"],
                "replay after_state_id",
            ),
            action_fingerprint=sha256_hex(
                record["action_fingerprint"],
                "replay action_fingerprint",
            ),
            descriptor=exact_object(record["descriptor"], "replay descriptor"),
        )


@runtime_checkable
class PrimitiveReplayer(Protocol):
    """Exact M3 engine injected without exposing target/oracle arguments."""

    def replay_primitive(
        self,
        *,
        before: StateRecord,
        operation: ReplayOperation,
        action_fingerprint: str,
        descriptor: Mapping[str, Any],
        ruleset_sha256: str,
    ) -> StateRecord:
        """Apply one action/closure and return an authenticated state record."""


@dataclass(frozen=True)
class PrimitiveReplayReceipt:
    trajectory_id: str
    ruleset_sha256: str
    step_count: int
    initial_state_id: str
    final_state_id: str
    trajectory_sha256: str
    semantic_sha256: str
    schema: str = PRIMITIVE_REPLAY_RECEIPT_SCHEMA
    schema_version: int = PRIMITIVE_REPLAY_RECEIPT_VERSION

    def __post_init__(self) -> None:
        identifier(self.trajectory_id, "replay trajectory_id")
        sha256_hex(self.ruleset_sha256, "replay ruleset_sha256")
        exact_integer(self.step_count, "replay step_count", minimum=0)
        sha256_hex(self.initial_state_id, "replay initial_state_id")
        sha256_hex(self.final_state_id, "replay final_state_id")
        sha256_hex(self.trajectory_sha256, "replay trajectory_sha256")
        sha256_hex(self.semantic_sha256, "replay semantic_sha256")
        if self.schema != PRIMITIVE_REPLAY_RECEIPT_SCHEMA:
            raise ValueError("primitive replay receipt schema differs")
        if type(self.schema_version) is not int or (
            self.schema_version != PRIMITIVE_REPLAY_RECEIPT_VERSION
        ):
            raise ValueError("primitive replay receipt schema version differs")
        expected = sha256_canonical_json(self._payload())
        if self.semantic_sha256 != expected:
            raise IntegrityError(
                "primitive replay receipt digest differs: "
                f"expected={expected}, actual={self.semantic_sha256}"
            )

    def _payload(self) -> dict[str, Any]:
        return {
            "final_state_id": self.final_state_id,
            "initial_state_id": self.initial_state_id,
            "ruleset_sha256": self.ruleset_sha256,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "step_count": self.step_count,
            "trajectory_id": self.trajectory_id,
            "trajectory_sha256": self.trajectory_sha256,
        }

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {**self._payload(), "semantic_sha256": self.semantic_sha256}

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "PrimitiveReplayReceipt":
        record = exact_object(value, "primitive replay receipt")
        exact_fields(
            record,
            required={
                "final_state_id",
                "initial_state_id",
                "ruleset_sha256",
                "schema",
                "schema_version",
                "semantic_sha256",
                "step_count",
                "trajectory_id",
                "trajectory_sha256",
            },
            where="primitive replay receipt",
        )
        return cls(
            trajectory_id=identifier(record["trajectory_id"], "replay trajectory_id"),
            ruleset_sha256=sha256_hex(
                record["ruleset_sha256"],
                "replay ruleset_sha256",
            ),
            step_count=exact_integer(
                record["step_count"],
                "replay step_count",
                minimum=0,
            ),
            initial_state_id=sha256_hex(
                record["initial_state_id"],
                "replay initial_state_id",
            ),
            final_state_id=sha256_hex(
                record["final_state_id"],
                "replay final_state_id",
            ),
            trajectory_sha256=sha256_hex(
                record["trajectory_sha256"],
                "replay trajectory_sha256",
            ),
            semantic_sha256=sha256_hex(
                record["semantic_sha256"],
                "replay semantic_sha256",
            ),
            schema=record["schema"],
            schema_version=record["schema_version"],
        )


def replay_primitive_trajectory(
    *,
    trajectory_id: str,
    ruleset_sha256: str,
    steps: Sequence[PrimitiveReplayStep],
    states: Mapping[str, StateRecord],
    replayer: PrimitiveReplayer,
) -> PrimitiveReplayReceipt:
    """Fresh-replay a contiguous primitive path and bind one receipt."""

    identifier(trajectory_id, "replay trajectory_id")
    ruleset = sha256_hex(ruleset_sha256, "replay ruleset_sha256")
    if type(steps) not in {tuple, list} or not steps:
        raise TypeError("primitive replay requires a non-empty concrete step sequence")
    if type(states) is not dict:
        raise TypeError("primitive replay states must be an exact state-id dictionary")
    owned_steps = tuple(steps)
    for index, step in enumerate(owned_steps):
        if type(step) is not PrimitiveReplayStep:
            raise TypeError("primitive replay steps have the wrong exact type")
        step.__post_init__()
        if step.step_index != index:
            raise IntegrityError(
                f"primitive replay step order differs at {index}: {step.step_index}"
            )
        if index and step.before_state_id != owned_steps[index - 1].after_state_id:
            raise IntegrityError(f"primitive replay path is discontinuous at step {index}")
        for state_id in (step.before_state_id, step.after_state_id):
            if state_id not in states:
                raise IntegrityError(f"primitive replay cannot resolve state {state_id}")
            state = states[state_id]
            if type(state) is not StateRecord:
                raise TypeError("primitive replay state has the wrong exact type")
            state.__post_init__()
            if state.state_id != state_id:
                raise IntegrityError("primitive replay state dictionary key differs")

        actual = replayer.replay_primitive(
            before=states[step.before_state_id],
            operation=step.operation,
            action_fingerprint=step.action_fingerprint,
            descriptor=step.descriptor,
            ruleset_sha256=ruleset,
        )
        if type(actual) is not StateRecord:
            raise TypeError("primitive replayer must return an exact StateRecord")
        actual.__post_init__()
        expected = states[step.after_state_id]
        if (
            actual.state_id != expected.state_id
            or actual.canonical_sha256 != expected.canonical_sha256
            or actual.canonical_byte_count != expected.canonical_byte_count
            or actual.context != expected.context
        ):
            raise IntegrityError(
                f"primitive replay result differs at step {index}: "
                f"expected={expected.state_id}, actual={actual.state_id}"
            )

    step_records = [step.to_record() for step in owned_steps]
    trajectory_sha256 = sha256_canonical_json(step_records)
    payload = {
        "final_state_id": owned_steps[-1].after_state_id,
        "initial_state_id": owned_steps[0].before_state_id,
        "ruleset_sha256": ruleset,
        "schema": PRIMITIVE_REPLAY_RECEIPT_SCHEMA,
        "schema_version": PRIMITIVE_REPLAY_RECEIPT_VERSION,
        "step_count": len(owned_steps),
        "trajectory_id": trajectory_id,
        "trajectory_sha256": trajectory_sha256,
    }
    return PrimitiveReplayReceipt(
        trajectory_id=trajectory_id,
        ruleset_sha256=ruleset,
        step_count=len(owned_steps),
        initial_state_id=owned_steps[0].before_state_id,
        final_state_id=owned_steps[-1].after_state_id,
        trajectory_sha256=trajectory_sha256,
        semantic_sha256=sha256_canonical_json(payload),
    )


__all__ = [
    "PRIMITIVE_REPLAY_RECEIPT_SCHEMA",
    "PRIMITIVE_REPLAY_RECEIPT_VERSION",
    "PrimitiveReplayReceipt",
    "PrimitiveReplayStep",
    "PrimitiveReplayer",
    "ReplayOperation",
    "replay_primitive_trajectory",
]
