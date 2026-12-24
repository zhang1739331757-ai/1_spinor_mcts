"""Fail-closed train/validation/test/protected six-axis leakage audit."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from ..errors import IntegrityError, SplitLeakageError
from ..schema._validation import exact_fields, exact_object, sha256_hex
from ..schema.lineage import DatasetSplit, SplitIdentityRecord
from .hashes import sha256_canonical_json


SPLIT_AUDIT_SCHEMA = "spinor-mcts.split-audit"
SPLIT_AUDIT_VERSION = 1
SIX_SPLIT_AXES = (
    "source_identity",
    "family_identity",
    "orbit_identity",
    "ancestor_identity",
    "physical_source_identity",
    "exposed_exact_state",
)
_SPLIT_ORDER = tuple(split.value for split in DatasetSplit)
_PAIR_NAMES = tuple(f"{left}:{right}" for left, right in combinations(_SPLIT_ORDER, 2))


@dataclass(frozen=True)
class SplitAudit:
    """Deterministic projection of all split intersections and group counts."""

    member_count: int
    split_counts: Mapping[str, int]
    group_counts: Mapping[str, Mapping[str, int]]
    intersections: Mapping[str, Mapping[str, int]]
    member_tree_sha256: str
    semantic_sha256: str
    schema: str = SPLIT_AUDIT_SCHEMA
    schema_version: int = SPLIT_AUDIT_VERSION

    def __post_init__(self) -> None:
        if type(self.schema) is not str or self.schema != SPLIT_AUDIT_SCHEMA:
            raise ValueError("split audit schema differs")
        if type(self.schema_version) is not int or (
            self.schema_version != SPLIT_AUDIT_VERSION
        ):
            raise ValueError("split audit schema version differs")
        member_count = _nonnegative_int(self.member_count, "member_count")
        split_counts = _count_mapping(
            self.split_counts,
            _SPLIT_ORDER,
            "split_counts",
        )
        group_counts = _nested_count_mapping(
            self.group_counts,
            SIX_SPLIT_AXES,
            _SPLIT_ORDER,
            "group_counts",
        )
        intersections = _nested_count_mapping(
            self.intersections,
            SIX_SPLIT_AXES,
            _PAIR_NAMES,
            "intersections",
        )
        if sum(split_counts.values()) != member_count:
            raise IntegrityError("split_counts do not sum to member_count")
        member_tree = sha256_hex(
            self.member_tree_sha256,
            "split audit member_tree_sha256",
        )
        semantic = sha256_hex(
            self.semantic_sha256,
            "split audit semantic_sha256",
        )
        base = {
            "group_counts": group_counts,
            "intersections": intersections,
            "member_count": member_count,
            "member_tree_sha256": member_tree,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "split_counts": split_counts,
        }
        expected = sha256_canonical_json(base)
        if semantic != expected:
            raise IntegrityError(
                "split audit semantic SHA-256 mismatch: "
                f"expected={expected}, actual={semantic}"
            )

    @property
    def is_clean(self) -> bool:
        return not any(
            count
            for by_pair in self.intersections.values()
            for count in by_pair.values()
        )

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "group_counts": {
                axis: dict(by_split) for axis, by_split in self.group_counts.items()
            },
            "intersections": {
                axis: dict(by_pair) for axis, by_pair in self.intersections.items()
            },
            "member_count": self.member_count,
            "member_tree_sha256": self.member_tree_sha256,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "semantic_sha256": self.semantic_sha256,
            "split_counts": dict(self.split_counts),
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> "SplitAudit":
        record = exact_object(value, "split audit")
        exact_fields(
            record,
            required={
                "group_counts",
                "intersections",
                "member_count",
                "member_tree_sha256",
                "schema",
                "schema_version",
                "semantic_sha256",
                "split_counts",
            },
            where="split audit",
        )
        expected = sha256_hex(record["semantic_sha256"], "split audit semantic_sha256")
        split_counts = _count_mapping(record["split_counts"], _SPLIT_ORDER, "split_counts")
        group_counts = _nested_count_mapping(
            record["group_counts"],
            SIX_SPLIT_AXES,
            _SPLIT_ORDER,
            "group_counts",
        )
        intersections = _nested_count_mapping(
            record["intersections"],
            SIX_SPLIT_AXES,
            _PAIR_NAMES,
            "intersections",
        )
        member_count = _nonnegative_int(record["member_count"], "member_count")
        return cls(
            member_count=member_count,
            split_counts=split_counts,
            group_counts=group_counts,
            intersections=intersections,
            member_tree_sha256=sha256_hex(
                record["member_tree_sha256"],
                "split audit member_tree_sha256",
            ),
            semantic_sha256=expected,
            schema=record["schema"],
            schema_version=record["schema_version"],
        )


def _nonnegative_int(value: Any, where: str) -> int:
    if type(value) is not int or value < 0:
        raise TypeError(f"{where} must be a non-negative exact integer")
    return value


def _count_mapping(value: Any, keys: Sequence[str], where: str) -> dict[str, int]:
    record = exact_object(value, where)
    exact_fields(record, required=set(keys), where=where)
    return {key: _nonnegative_int(record[key], f"{where}.{key}") for key in keys}


def _nested_count_mapping(
    value: Any,
    outer_keys: Sequence[str],
    inner_keys: Sequence[str],
    where: str,
) -> dict[str, dict[str, int]]:
    record = exact_object(value, where)
    exact_fields(record, required=set(outer_keys), where=where)
    return {
        key: _count_mapping(record[key], inner_keys, f"{where}.{key}")
        for key in outer_keys
    }


def _axis_values(member: SplitIdentityRecord) -> dict[str, tuple[str, ...]]:
    return {
        "source_identity": (member.source_identity,),
        "family_identity": (member.family_identity,),
        "orbit_identity": (member.orbit_identity,),
        "ancestor_identity": (member.ancestor_identity,),
        "physical_source_identity": (
            ()
            if member.physical_source_identity is None
            else (member.physical_source_identity,)
        ),
        "exposed_exact_state": member.exposed_state_digests,
    }


def audit_split_isolation(
    members: Iterable[SplitIdentityRecord],
    *,
    fail_on_leakage: bool = True,
) -> SplitAudit:
    """Audit every axis independently; a combined key would miss leakage."""

    owned = tuple(members)
    if not owned:
        raise ValueError("split isolation audit requires at least one member")
    if any(type(member) is not SplitIdentityRecord for member in owned):
        raise TypeError("split audit accepts exact SplitIdentityRecord values")
    seen_ids: set[str] = set()
    by_axis: dict[str, dict[str, set[str]]] = {
        axis: {split: set() for split in _SPLIT_ORDER} for axis in SIX_SPLIT_AXES
    }
    split_counts = {split: 0 for split in _SPLIT_ORDER}
    member_leaves: list[list[str]] = []
    for member in sorted(owned, key=lambda item: (item.split.value, item.member_id)):
        member.__post_init__()
        if member.member_id in seen_ids:
            raise IntegrityError(f"duplicate split member_id {member.member_id!r}")
        seen_ids.add(member.member_id)
        split = member.split.value
        split_counts[split] += 1
        member_digest = sha256_canonical_json(member.to_record())
        member_leaves.append([split, member.member_id, member_digest])
        for axis, values in _axis_values(member).items():
            by_axis[axis][split].update(values)

    intersections: dict[str, dict[str, int]] = {}
    for axis, split_sets in by_axis.items():
        intersections[axis] = {
            f"{left}:{right}": len(split_sets[left] & split_sets[right])
            for left, right in combinations(_SPLIT_ORDER, 2)
        }
    group_counts = {
        axis: {split: len(values) for split, values in split_sets.items()}
        for axis, split_sets in by_axis.items()
    }
    base: dict[str, Any] = {
        "group_counts": group_counts,
        "intersections": intersections,
        "member_count": len(owned),
        "member_tree_sha256": sha256_canonical_json(member_leaves),
        "schema": SPLIT_AUDIT_SCHEMA,
        "schema_version": SPLIT_AUDIT_VERSION,
        "split_counts": split_counts,
    }
    audit = SplitAudit(
        member_count=len(owned),
        split_counts=split_counts,
        group_counts=group_counts,
        intersections=intersections,
        member_tree_sha256=base["member_tree_sha256"],
        semantic_sha256=sha256_canonical_json(base),
    )
    if fail_on_leakage and not audit.is_clean:
        leaking = {
            axis: {pair: count for pair, count in by_pair.items() if count}
            for axis, by_pair in intersections.items()
            if any(by_pair.values())
        }
        raise SplitLeakageError(f"six-axis split leakage detected: {leaking}")
    return audit


def require_consumption_split(
    members: Iterable[SplitIdentityRecord],
    *,
    purpose: str,
) -> tuple[SplitIdentityRecord, ...]:
    """Keep fit and model-selection authorization out of test/protected data."""

    allowed = {
        "fit": DatasetSplit.TRAIN,
        "select": DatasetSplit.VALIDATION,
        "evaluate": DatasetSplit.TEST,
        "protected_evaluate": DatasetSplit.PROTECTED,
    }
    if purpose not in allowed:
        raise ValueError(f"unknown split consumption purpose {purpose!r}")
    required = allowed[purpose]
    owned = tuple(members)
    for member in owned:
        if type(member) is not SplitIdentityRecord:
            raise TypeError("split consumption accepts exact SplitIdentityRecord values")
        member.__post_init__()
        if member.split is not required:
            raise IntegrityError(
                f"purpose {purpose!r} cannot consume split {member.split.value!r}"
            )
    return owned


__all__ = [
    "SIX_SPLIT_AXES",
    "SPLIT_AUDIT_SCHEMA",
    "SPLIT_AUDIT_VERSION",
    "SplitAudit",
    "audit_split_isolation",
    "require_consumption_split",
]
