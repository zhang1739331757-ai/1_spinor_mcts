"""Six-axis identity projection used by every dataset split gate."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from ._validation import (
    enum_value,
    exact_fields,
    exact_integer,
    exact_object,
    identifier,
    sha256_hex,
)


SPLIT_IDENTITY_SCHEMA = "spinor-mcts.split-identity"
SPLIT_IDENTITY_VERSION = 1


class DatasetSplit(str, Enum):
    """Top-level isolation roles; suite/stratum is separate metadata."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    PROTECTED = "protected"


@dataclass(frozen=True)
class SplitIdentityRecord:
    """One member's projection onto all required leakage dimensions.

    ``family_identity`` binds both target and source families.
    ``ancestor_identity`` binds the root/ancestor generation lineage.  All
    exposed exact states are listed independently because sharing only one
    intermediate state is already leakage.
    """

    member_id: str
    split: DatasetSplit
    source_identity: str
    family_identity: str
    orbit_identity: str
    ancestor_identity: str
    physical_source_identity: str | None
    exposed_state_digests: tuple[str, ...]
    schema: str = SPLIT_IDENTITY_SCHEMA
    schema_version: int = SPLIT_IDENTITY_VERSION

    def __post_init__(self) -> None:
        identifier(self.member_id, "split member_id")
        if type(self.split) is not DatasetSplit:
            raise TypeError("split must use the DatasetSplit enum")
        for field_name in (
            "source_identity",
            "family_identity",
            "orbit_identity",
            "ancestor_identity",
        ):
            identifier(getattr(self, field_name), f"split {field_name}")
        if self.physical_source_identity is not None:
            identifier(
                self.physical_source_identity,
                "split physical_source_identity",
            )
        if type(self.exposed_state_digests) is not tuple or not self.exposed_state_digests:
            raise TypeError("exposed_state_digests must be a non-empty exact tuple")
        checked = tuple(
            sha256_hex(value, f"exposed_state_digests[{index}]")
            for index, value in enumerate(self.exposed_state_digests)
        )
        if checked != tuple(sorted(set(checked))):
            raise ValueError("exposed_state_digests must be sorted and unique")
        if self.schema != SPLIT_IDENTITY_SCHEMA:
            raise ValueError("split identity schema differs")
        if type(self.schema_version) is not int or (
            self.schema_version != SPLIT_IDENTITY_VERSION
        ):
            raise ValueError("split identity schema version differs")

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "ancestor_identity": self.ancestor_identity,
            "exposed_state_digests": list(self.exposed_state_digests),
            "family_identity": self.family_identity,
            "member_id": self.member_id,
            "orbit_identity": self.orbit_identity,
            "physical_source_identity": self.physical_source_identity,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "source_identity": self.source_identity,
            "split": self.split.value,
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "SplitIdentityRecord":
        record = exact_object(value, "split identity")
        exact_fields(
            record,
            required={
                "ancestor_identity",
                "exposed_state_digests",
                "family_identity",
                "member_id",
                "orbit_identity",
                "physical_source_identity",
                "schema",
                "schema_version",
                "source_identity",
                "split",
            },
            where="split identity",
        )
        raw_states = record["exposed_state_digests"]
        if type(raw_states) is not list:
            raise TypeError("exposed_state_digests must be an exact JSON array")
        raw_physical = record["physical_source_identity"]
        return cls(
            member_id=identifier(record["member_id"], "split member_id"),
            split=enum_value(DatasetSplit, record["split"], "dataset split"),
            source_identity=identifier(
                record["source_identity"],
                "split source_identity",
            ),
            family_identity=identifier(
                record["family_identity"],
                "split family_identity",
            ),
            orbit_identity=identifier(
                record["orbit_identity"],
                "split orbit_identity",
            ),
            ancestor_identity=identifier(
                record["ancestor_identity"],
                "split ancestor_identity",
            ),
            physical_source_identity=(
                None
                if raw_physical is None
                else identifier(raw_physical, "split physical_source_identity")
            ),
            exposed_state_digests=tuple(
                sha256_hex(item, f"exposed_state_digests[{index}]")
                for index, item in enumerate(raw_states)
            ),
            schema=identifier(record["schema"], "split identity schema"),
            schema_version=exact_integer(
                record["schema_version"],
                "split identity schema_version",
                minimum=1,
            ),
        )


__all__ = [
    "DatasetSplit",
    "SPLIT_IDENTITY_SCHEMA",
    "SPLIT_IDENTITY_VERSION",
    "SplitIdentityRecord",
]
