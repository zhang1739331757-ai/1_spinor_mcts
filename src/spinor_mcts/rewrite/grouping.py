# Migrated from spinor_mcts/grouping.py; reviewed local-only M0 source.
'Stable, target-blind local proposals for sparse Laurent expressions.'
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from itertools import combinations
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from spinor_mcts.runtime.work_observer import native_output

from spinor_mcts.core.algebra import Bracket
from spinor_mcts.core.ir import (
    Atom,
    KinematicContext,
    LaurentMonomial,
    SparseExpression,
    atom_record,
    atom_sort_key,
)


GROUPING_VERSION = "laurent-adaptive-support-atomic-grouping-v4"
DEFAULT_MAX_GROUP_TERMS = 25
DEFAULT_MAX_OVERLAP_GROUPS = 16
DEFAULT_ACTION_SUPPORT_SCAN_BUDGET = 1024
DEFAULT_BOUNDARY_TERMS_PER_SIDE = 2
# Compatibility for the first grouping prototype.  New code should use the
# semantic name above and the ``max_group_terms`` argument.
DEFAULT_MAX_GROUP_SIZE = DEFAULT_MAX_GROUP_TERMS


FactorPowers = Tuple[Tuple[Atom, int], ...]
BracketPowers = Tuple[Tuple[Bracket, int], ...]
DenominatorProfile = Tuple[Tuple["DenominatorSignature", int], ...]


def _canonical_factor_powers(entries: Iterable[tuple[Atom, int]]) -> FactorPowers:
    combined: Dict[Atom, int] = {}
    for atom, power in entries:
        power = int(power)
        if power < 0:
            raise ValueError("factor-signature multiplicities must be non-negative")
        if power:
            combined[atom] = combined.get(atom, 0) + power
    return tuple(sorted(combined.items(), key=lambda item: atom_sort_key(item[0])))


def _factor_record(powers: FactorPowers) -> tuple[tuple[str, int], ...]:
    """JSON atom records encoded as immutable deterministic tuples."""

    return tuple(
        (
            json.dumps(atom_record(atom), separators=(",", ":"), ensure_ascii=True),
            power,
        )
        for atom, power in powers
    )


@dataclass(frozen=True)
class DenominatorSignature:
    """Exact coefficient-free negative Laurent powers of one term."""

    powers: FactorPowers = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "powers", _canonical_factor_powers(self.powers))

    @classmethod
    def of(cls, term: LaurentMonomial) -> "DenominatorSignature":
        if not isinstance(term, LaurentMonomial):
            raise TypeError("term must be a LaurentMonomial")
        return cls((atom, -power) for atom, power in term.powers if power < 0)

    @property
    def record(self) -> tuple[tuple[str, int], ...]:
        return _factor_record(self.powers)

    @property
    def degree(self) -> int:
        return sum(power for _, power in self.powers)

    @property
    def digest(self) -> bytes:
        payload = json.dumps(self.record, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(payload).digest()


def denominator_signature(term: LaurentMonomial) -> DenominatorSignature:
    """Return the complete Laurent denominator, including front-end atoms."""

    return DenominatorSignature.of(term)


def denominator_compatibility(
    left: DenominatorSignature,
    right: DenominatorSignature,
) -> Fraction:
    """Exact multiset-Jaccard compatibility of two Laurent denominators."""

    left_powers = dict(left.powers)
    right_powers = dict(right.powers)
    intersection = sum(
        min(left_powers.get(atom, 0), right_powers.get(atom, 0))
        for atom in set(left_powers) | set(right_powers)
    )
    union = sum(
        max(left_powers.get(atom, 0), right_powers.get(atom, 0))
        for atom in set(left_powers) | set(right_powers)
    )
    return Fraction(1) if union == 0 else Fraction(intersection, union)


def _denominator_profile(
    terms: Sequence[LaurentMonomial],
) -> DenominatorProfile:
    counts = Counter(denominator_signature(term) for term in terms)
    return tuple(sorted(counts.items(), key=lambda item: item[0].record))


def _primary_denominator(profile: DenominatorProfile) -> DenominatorSignature:
    if not profile:
        raise ValueError("denominator profile may not be empty")
    return min(profile, key=lambda item: (-item[1], item[0].record))[0]


def _profile_record(
    profile: DenominatorProfile,
) -> tuple[tuple[tuple[tuple[str, int], ...], int], ...]:
    return tuple((signature.record, count) for signature, count in profile)


def numerator_common_factor(terms: Sequence[LaurentMonomial]) -> FactorPowers:
    """Return the exact positive-power GCF of one or more Laurent monomials."""

    if not terms:
        return ()
    common = {
        atom: power for atom, power in terms[0].powers if power > 0
    }
    for term in terms[1:]:
        powers = {atom: power for atom, power in term.powers if power > 0}
        for atom in tuple(common):
            common[atom] = min(common[atom], powers.get(atom, 0))
            if common[atom] == 0:
                del common[atom]
    return tuple(sorted(common.items(), key=lambda item: atom_sort_key(item[0])))


def _bracket_powers(term: LaurentMonomial) -> Dict[Bracket, int]:
    """Return signed bracket Laurent powers for legacy similarity features."""

    return {
        atom: int(exponent)
        for atom, exponent in term.powers
        if isinstance(atom, Bracket) and exponent
    }


@dataclass(frozen=True)
class RatioSignature:
    """Coefficient-blind bracket signature of ``numerator / denominator``."""

    positive: BracketPowers = ()
    negative: BracketPowers = ()

    @property
    def degree(self) -> int:
        return sum(power for _, power in self.positive + self.negative)

    @property
    def support_size(self) -> int:
        return len(self.positive) + len(self.negative)

    @property
    def degree_imbalance(self) -> int:
        return abs(
            sum(power for _, power in self.positive)
            - sum(power for _, power in self.negative)
        )

    @property
    def record(self) -> tuple[tuple[tuple[str, int, int, int], ...], ...]:
        def encode(entries: BracketPowers) -> tuple[tuple[str, int, int, int], ...]:
            return tuple(
                (bracket.kind, bracket.i, bracket.j, power)
                for bracket, power in entries
            )

        return encode(self.positive), encode(self.negative)


def laurent_ratio_signature(
    numerator: LaurentMonomial, denominator: LaurentMonomial
) -> RatioSignature:
    """Describe the bracket part of a Laurent monomial ratio exactly."""

    left = _bracket_powers(numerator)
    right = _bracket_powers(denominator)
    positive = []
    negative = []
    for bracket in sorted(set(left) | set(right), key=atom_sort_key):
        delta = left.get(bracket, 0) - right.get(bracket, 0)
        if delta > 0:
            positive.append((bracket, delta))
        elif delta < 0:
            negative.append((bracket, -delta))
    return RatioSignature(tuple(positive), tuple(negative))


def little_group_weight(term: LaurentMonomial, n_particles: int) -> tuple[int, ...]:
    """Return exact little-group weights of the bracket Laurent monomial."""

    n_particles = int(n_particles)
    if n_particles < 1:
        raise ValueError("n_particles must be positive")
    weights = [0] * n_particles
    for bracket, exponent in _bracket_powers(term).items():
        if bracket.j > n_particles:
            raise ValueError(
                f"bracket label {bracket.j} exceeds n_particles={n_particles}"
            )
        contribution = exponent if bracket.kind == "a" else -exponent
        weights[bracket.i - 1] += contribution
        weights[bracket.j - 1] += contribution
    return tuple(weights)


def bracket_overlap(left: LaurentMonomial, right: LaurentMonomial) -> Fraction:
    """Signed multiset Jaccard overlap of Laurent bracket factors."""

    left_powers = _bracket_powers(left)
    right_powers = _bracket_powers(right)
    intersection = 0
    union = 0
    for bracket in set(left_powers) | set(right_powers):
        left_power = left_powers.get(bracket, 0)
        right_power = right_powers.get(bracket, 0)
        for sign in (1, -1):
            left_multiplicity = max(sign * left_power, 0)
            right_multiplicity = max(sign * right_power, 0)
            intersection += min(left_multiplicity, right_multiplicity)
            union += max(left_multiplicity, right_multiplicity)
    if union == 0:
        return Fraction(1)
    return Fraction(intersection, union)


def ratio_compatibility(left: LaurentMonomial, right: LaurentMonomial) -> Fraction:
    """Reward a local, compact, degree-balanced coefficient-free ratio."""

    signature = laurent_ratio_signature(left, right)
    return (
        Fraction(1, 1 + signature.degree)
        + Fraction(1, 1 + signature.support_size)
        + Fraction(1, 1 + signature.degree_imbalance)
    ) / 3


def little_group_compatibility(
    left: LaurentMonomial, right: LaurentMonomial, n_particles: int
) -> Fraction:
    """Reward equality/proximity of exact little-group weight vectors."""

    left_weight = little_group_weight(left, n_particles)
    right_weight = little_group_weight(right, n_particles)
    distance = sum(abs(a - b) for a, b in zip(left_weight, right_weight))
    return Fraction(1, 1 + distance)


@dataclass(frozen=True)
class SimilarityComponents:
    """Auditable exact structural components of one pairwise score."""

    overlap: Fraction
    ratio: Fraction
    little_group: Fraction

    @property
    def score(self) -> Fraction:
        return (
            Fraction(1, 2) * self.overlap
            + Fraction(3, 10) * self.ratio
            + Fraction(1, 5) * self.little_group
        )


def term_similarity_components(
    left: LaurentMonomial, right: LaurentMonomial, n_particles: int
) -> SimilarityComponents:
    """Return target-independent exact similarity components for two terms."""

    return SimilarityComponents(
        overlap=bracket_overlap(left, right),
        ratio=ratio_compatibility(left, right),
        little_group=little_group_compatibility(left, right, n_particles),
    )


def term_similarity(
    left: LaurentMonomial, right: LaurentMonomial, n_particles: int
) -> float:
    """Return the deterministic structural score in the interval [0, 1]."""

    return float(term_similarity_components(left, right, n_particles).score)


PairKey = tuple[bytes, bytes]
PairQuality = tuple[int, Fraction, int, Fraction, Fraction]


@dataclass(frozen=True)
class _TermFeatures:
    denominator: DenominatorSignature
    positive_powers: Mapping[Atom, int]
    positive_degree: int
    bracket_powers: Mapping[Bracket, int]
    little_group: tuple[int, ...]


def _term_features(term: LaurentMonomial, n_particles: int) -> _TermFeatures:
    positive_powers = {
        atom: power for atom, power in term.powers if power > 0
    }
    return _TermFeatures(
        denominator=denominator_signature(term),
        positive_powers=positive_powers,
        positive_degree=sum(positive_powers.values()),
        bracket_powers=_bracket_powers(term),
        little_group=little_group_weight(term, n_particles),
    )


def _pair_quality_from_features(
    left: _TermFeatures,
    right: _TermFeatures,
) -> PairQuality:
    common_degree = sum(
        min(left.positive_powers.get(atom, 0), right.positive_powers.get(atom, 0))
        for atom in set(left.positive_powers) | set(right.positive_powers)
    )
    positive_total = left.positive_degree + right.positive_degree
    gcf_similarity = (
        Fraction(1)
        if positive_total == 0
        else Fraction(2 * common_degree, positive_total)
    )

    bracket_atoms = set(left.bracket_powers) | set(right.bracket_powers)
    intersection = 0
    union = 0
    ratio_degree = 0
    ratio_support = 0
    ratio_positive = 0
    ratio_negative = 0
    for atom in bracket_atoms:
        left_power = left.bracket_powers.get(atom, 0)
        right_power = right.bracket_powers.get(atom, 0)
        for sign in (1, -1):
            left_multiplicity = max(sign * left_power, 0)
            right_multiplicity = max(sign * right_power, 0)
            intersection += min(left_multiplicity, right_multiplicity)
            union += max(left_multiplicity, right_multiplicity)
        delta = left_power - right_power
        if delta:
            ratio_degree += abs(delta)
            ratio_support += 1
            if delta > 0:
                ratio_positive += delta
            else:
                ratio_negative -= delta
    overlap = Fraction(1) if union == 0 else Fraction(intersection, union)
    ratio = (
        Fraction(1, 1 + ratio_degree)
        + Fraction(1, 1 + ratio_support)
        + Fraction(1, 1 + abs(ratio_positive - ratio_negative))
    ) / 3
    little_distance = sum(
        abs(a - b) for a, b in zip(left.little_group, right.little_group)
    )
    structural = (
        Fraction(1, 2) * overlap
        + Fraction(3, 10) * ratio
        + Fraction(1, 5) * Fraction(1, 1 + little_distance)
    )
    return (
        int(left.denominator == right.denominator),
        denominator_compatibility(left.denominator, right.denominator),
        common_degree,
        gcf_similarity,
        structural,
    )


def _pair_key(left_id: bytes, right_id: bytes) -> PairKey:
    return (left_id, right_id) if left_id < right_id else (right_id, left_id)


def _pair_quality(
    left: LaurentMonomial, right: LaurentMonomial, n_particles: int
) -> PairQuality:
    return _pair_quality_from_features(
        _term_features(left, n_particles),
        _term_features(right, n_particles),
    )


def _mean(values: Iterable[Fraction]) -> Fraction:
    values = tuple(values)
    return sum(values, Fraction(0)) / len(values) if values else Fraction(1)


def _group_score(
    term_ids: Sequence[bytes],
    pair_qualities: Mapping[PairKey, PairQuality],
) -> Fraction:
    if len(term_ids) == 1:
        return Fraction(1)
    qualities = [
        pair_qualities[_pair_key(left_id, right_id)]
        for left_id, right_id in combinations(term_ids, 2)
    ]
    # Bounded display score; clustering itself uses the lexicographic exact
    # quality tuple below, not this scalar.
    return (
        _mean(quality[1] for quality in qualities)
        + _mean(quality[3] for quality in qualities)
        + _mean(quality[4] for quality in qualities)
    ) / 3


def _group_digest(
    term_ids: Sequence[bytes],
    denominator_profile: DenominatorProfile,
    common_factor: FactorPowers,
    proposal_kind: str,
    driver_fingerprint: bytes | None,
) -> bytes:
    payload = {
        "version": GROUPING_VERSION,
        "term_ids": [term_id.hex() for term_id in term_ids],
        "denominator_profile": _profile_record(denominator_profile),
        "numerator_gcf": _factor_record(common_factor),
        "proposal_kind": proposal_kind,
        "driver_fingerprint": (
            None if driver_fingerprint is None else driver_fingerprint.hex()
        ),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).digest()


@dataclass(frozen=True)
class GroupRef:
    'Stable reference to one exact local expression fragment.'

    term_ids: Tuple[bytes, ...]
    score: float = 1.0
    denominator_profile: DenominatorProfile = ()
    denominator: DenominatorSignature | None = None
    numerator_gcf: FactorPowers = ()
    source_fragment_digest: bytes | None = None
    proposal_kind: str = "base"
    driver_fingerprint: bytes | None = None
    digest: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        term_ids = tuple(sorted(bytes(term_id) for term_id in self.term_ids))
        if not term_ids:
            raise ValueError("a group must contain at least one term")
        if any(len(term_id) != 32 for term_id in term_ids):
            raise ValueError("term ids must contain 32 SHA-256 bytes")
        if len(term_ids) != len(set(term_ids)):
            raise ValueError("a group may not contain a term more than once")
        score = float(self.score)
        if not 0.0 <= score <= 1.0:
            raise ValueError("group score must be in [0, 1]")
        profile = tuple(sorted(self.denominator_profile, key=lambda item: item[0].record))
        unbound = (
            not profile
            and self.denominator is None
            and not self.numerator_gcf
            and self.source_fragment_digest is None
        )
        if not unbound and (not profile or any(
            not isinstance(signature, DenominatorSignature)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
            for signature, count in profile
        )):
            raise ValueError("denominator_profile must contain positive exact counts")
        if not unbound and len({signature for signature, _ in profile}) != len(profile):
            raise ValueError("denominator_profile contains duplicate signatures")
        if not unbound and sum(count for _, count in profile) != len(term_ids):
            raise ValueError("denominator_profile count does not match group size")
        if not unbound and not isinstance(self.denominator, DenominatorSignature):
            raise TypeError("denominator must be a DenominatorSignature")
        if not unbound and self.denominator != _primary_denominator(profile):
            raise ValueError("denominator must be the deterministic primary signature")
        numerator_gcf = _canonical_factor_powers(self.numerator_gcf)
        source_digest = (
            None
            if self.source_fragment_digest is None
            else bytes(self.source_fragment_digest)
        )
        if not unbound and (source_digest is None or len(source_digest) != 32):
            raise ValueError("source_fragment_digest must contain 32 SHA-256 bytes")
        if unbound and source_digest is not None:
            raise ValueError("unbound GroupRef may not carry a source digest")
        proposal_kind = str(self.proposal_kind)
        if proposal_kind not in {
            "base",
            "action_support",
            "common_denominator",
            "group_boundary",
        }:
            raise ValueError("unknown group proposal kind")
        driver_fingerprint = (
            None
            if self.driver_fingerprint is None
            else bytes(self.driver_fingerprint)
        )
        if driver_fingerprint is not None and len(driver_fingerprint) != 32:
            raise ValueError("driver_fingerprint must contain 32 SHA-256 bytes")
        if proposal_kind == "action_support" and driver_fingerprint is None:
            raise ValueError("action-support groups require a driver fingerprint")
        if proposal_kind != "base" and unbound:
            raise ValueError("overlap GroupRef must bind an exact source fragment")
        object.__setattr__(self, "term_ids", term_ids)
        object.__setattr__(self, "denominator_profile", profile)
        object.__setattr__(self, "numerator_gcf", numerator_gcf)
        object.__setattr__(self, "source_fragment_digest", source_digest)
        object.__setattr__(self, "proposal_kind", proposal_kind)
        object.__setattr__(self, "driver_fingerprint", driver_fingerprint)
        object.__setattr__(self, "score", score)
        object.__setattr__(
            self,
            "digest",
            _group_digest(
                term_ids,
                profile,
                numerator_gcf,
                proposal_kind,
                driver_fingerprint,
            ),
        )

    @property
    def digest_hex(self) -> str:
        return self.digest.hex()

    @property
    def is_denominator_homogeneous(self) -> bool:
        return self.is_bound and len(self.denominator_profile) == 1

    @property
    def is_bound(self) -> bool:
        """Whether this reference captures an exact source-fragment digest."""

        return self.source_fragment_digest is not None

    @property
    def is_overlap(self) -> bool:
        return self.proposal_kind != "base"

    def extract(self, expression: SparseExpression) -> SparseExpression:
        """Extract this exact source fragment or reject a stale reference."""

        return extract_group(expression, self)

    def merge(
        self,
        expression: SparseExpression,
        local_result: SparseExpression,
    ) -> SparseExpression:
        """Replace this exact fragment with ``local_result`` canonically."""

        return merge_group_result(expression, self, local_result)


class StaleGroupError(ValueError):
    """A GroupRef no longer identifies the exact source fragment it captured."""


def _cluster_terms(
    term_ids: Sequence[bytes],
    terms_by_id: Mapping[bytes, LaurentMonomial],
    context: KinematicContext,
    max_group_terms: int,
) -> tuple[tuple[bytes, ...], ...]:
    'Deterministically partition the complete expression.'

    ordered_ids = tuple(sorted(term_ids))
    n_particles = context.n_particles
    if max_group_terms == 1:
        return tuple((term_id,) for term_id in ordered_ids)

    features_by_id = {
        term_id: _term_features(terms_by_id[term_id], n_particles)
        for term_id in ordered_ids
    }
    pair_qualities: Dict[PairKey, PairQuality] = {}
    for left_id, right_id in combinations(ordered_ids, 2):
        pair_qualities[(left_id, right_id)] = _pair_quality_from_features(
            features_by_id[left_id], features_by_id[right_id]
        )

    remaining = set(ordered_ids)
    result: list[tuple[bytes, ...]] = []
    while remaining:
        if len(remaining) == 1:
            only = min(remaining)
            result.append((only,))
            remaining.remove(only)
            continue

        pairs = tuple(combinations(sorted(remaining), 2))
        seed_left, seed_right = min(
            pairs,
            key=lambda pair: (
                -pair_qualities[pair][0],
                -pair_qualities[pair][1],
                -pair_qualities[pair][2],
                -pair_qualities[pair][3],
                -pair_qualities[pair][4],
                pair,
            ),
        )
        group = [seed_left, seed_right]
        denominator_counts = Counter(
            (
                features_by_id[seed_left].denominator,
                features_by_id[seed_right].denominator,
            )
        )
        common_powers = {
            atom: min(
                features_by_id[seed_left].positive_powers.get(atom, 0),
                features_by_id[seed_right].positive_powers.get(atom, 0),
            )
            for atom in (
                set(features_by_id[seed_left].positive_powers)
                | set(features_by_id[seed_right].positive_powers)
            )
        }
        common_powers = {atom: power for atom, power in common_powers.items() if power}
        remaining.remove(seed_left)
        remaining.remove(seed_right)

        while remaining and len(group) < max_group_terms:
            def candidate_key(candidate_id: bytes) -> tuple[object, ...]:
                candidate_features = features_by_id[candidate_id]
                exact_denominator_matches = denominator_counts[
                    candidate_features.denominator
                ]
                common_degree = sum(
                    min(power, candidate_features.positive_powers.get(atom, 0))
                    for atom, power in common_powers.items()
                )
                qualities = [
                    pair_qualities[_pair_key(member_id, candidate_id)]
                    for member_id in group
                ]
                return (
                    -exact_denominator_matches,
                    -_mean(quality[1] for quality in qualities),
                    -common_degree,
                    -_mean(quality[3] for quality in qualities),
                    -_mean(quality[4] for quality in qualities),
                    candidate_id,
                )

            candidate = min(remaining, key=candidate_key)
            group.append(candidate)
            remaining.remove(candidate)
            candidate_features = features_by_id[candidate]
            denominator_counts[candidate_features.denominator] += 1
            common_powers = {
                atom: min(power, candidate_features.positive_powers.get(atom, 0))
                for atom, power in common_powers.items()
                if candidate_features.positive_powers.get(atom, 0)
            }

        result.append(tuple(sorted(group)))
    # A denominator-equal cluster is the strongest exact locality signal in
    # this module.  The pairwise greedy growth above can nevertheless split a
    # small cluster merely because the hard local bound is reached (for
    # example, eight complete three-term cancellation supports plus one term
    # of the ninth support in a 25-term bin).  An earlier rewrite of that
    # boundary fragment then makes both immutable base groups stale.  Repack
    # the greedy ordering in denominator-cluster units so every cluster that
    # fits locally stays atomic.  Oversized clusters are deterministically
    # chunked because no bounded grouping can retain them whole.
    flattened = tuple(term_id for group in result for term_id in group)
    by_denominator: Dict[DenominatorSignature, list[bytes]] = {}
    for term_id in flattened:
        signature = features_by_id[term_id].denominator
        by_denominator.setdefault(signature, []).append(term_id)

    units: list[tuple[bytes, ...]] = []
    emitted: set[DenominatorSignature] = set()
    for term_id in flattened:
        signature = features_by_id[term_id].denominator
        if signature in emitted:
            continue
        emitted.add(signature)
        # Retain the numerator-structural order established by the greedy
        # clustering pass.  This matters when an exact-denominator bucket is
        # itself larger than the local bound and must be split.
        members = tuple(by_denominator[signature])
        # Tiny denominator clusters are cheap enough to preserve
        # unconditionally and cover the ubiquitous three-term local relation
        # support.  For larger clusters, require evidence that atomicity buys
        # an exact immediate reduction; otherwise resource-efficient packing
        # is the stronger invariant.
        keep_atomic = 1 < len(members) <= min(3, max_group_terms)
        if not keep_atomic and 1 < len(members) <= max_group_terms:
            # Denominator equality alone is not sufficient to make a possibly
            # large bucket atomic.  Certify that this exact local fragment
            # actually contains an immediately reducing legal rewrite.  The
            # preview uses only coefficient deltas and current-state
            # complexity: no target expression or child materialization is
            # involved.  This generalizes to every rule/support arity that
            # fits under the configured local bound.
            from spinor_mcts.rewrite.identities import iter_core_actions
            from spinor_mcts.rewrite.preview import ActionPreviewer

            local = native_output('group_fragment', SparseExpression,
                (terms_by_id[member] for member in members),
                context=context,
            )
            previewer = ActionPreviewer(local)
            keep_atomic = any(
                previewer.preview(action).term_reduction > 0
                for action in iter_core_actions(local)
            )
        if keep_atomic:
            units.append(members)
        else:
            # Retain the greedy numerator order while allowing unrelated or
            # oversized denominator buckets to fill the bounded bins.
            units.extend((member,) for member in members)

    # Deterministic best-fit decreasing keeps the atomic units while avoiding
    # systematic under-filled groups (24+1, 24+1, ...) when singleton or
    # smaller denominator clusters can fill the remaining capacity.
    bins: list[list[bytes]] = []
    ordered_units = sorted(
        enumerate(units), key=lambda item: (-len(item[1]), item[0])
    )
    for _, unit in ordered_units:
        fitting = [
            index
            for index, members in enumerate(bins)
            if len(members) + len(unit) <= max_group_terms
        ]
        if fitting:
            bin_index = min(
                fitting,
                key=lambda index: (
                    max_group_terms - len(bins[index]) - len(unit),
                    index,
                ),
            )
            bins[bin_index].extend(unit)
        else:
            bins.append(list(unit))
    return tuple(tuple(sorted(members)) for members in bins)


def _resolve_limit(
    max_group_terms: int | None,
    max_group_size: int | None,
) -> int:
    if max_group_terms is not None and max_group_size is not None:
        raise ValueError("pass max_group_terms or max_group_size, not both")
    value = (
        DEFAULT_MAX_GROUP_TERMS
        if max_group_terms is None and max_group_size is None
        else max_group_terms if max_group_terms is not None else max_group_size
    )
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_group_terms must be a positive integer")
    return value


@lru_cache(maxsize=128)
def _group_terms_cached(
    expression: SparseExpression,
    limit: int,
) -> tuple[GroupRef, ...]:
    if expression.is_zero:
        return ()

    terms_by_id = {term.term_id: term for term in expression.terms}
    if len(terms_by_id) != expression.term_count:
        raise ValueError("canonical term-id collision in SparseExpression")

    groups: list[GroupRef] = []
    memberships = _cluster_terms(
        tuple(terms_by_id),
        terms_by_id,
        expression.context,
        limit,
    )
    # Recompute pair qualities only for the small final groups.  They are
    # presentation metadata and do not affect membership.
    for member_ids in memberships:
        member_terms = tuple(terms_by_id[term_id] for term_id in member_ids)
        qualities = {
            _pair_key(left_id, right_id): _pair_quality(
                terms_by_id[left_id],
                terms_by_id[right_id],
                expression.context.n_particles,
            )
            for left_id, right_id in combinations(member_ids, 2)
        }
        profile = _denominator_profile(member_terms)
        fragment = native_output('group_fragment', SparseExpression,member_terms, context=expression.context)
        groups.append(
            GroupRef(
                term_ids=member_ids,
                denominator_profile=profile,
                denominator=_primary_denominator(profile),
                numerator_gcf=numerator_common_factor(member_terms),
                source_fragment_digest=fragment.digest,
                score=float(_group_score(member_ids, qualities)),
            )
        )

    groups.sort(key=lambda group: group.digest)
    result = tuple(groups)
    validate_partition(expression, result)
    return result


def group_terms(
    expression: SparseExpression,
    max_group_terms: int | None = None,
    *,
    max_group_size: int | None = None,
) -> tuple[GroupRef, ...]:
    'Partition every source term exactly once into bounded local groups.'

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    limit = _resolve_limit(max_group_terms, max_group_size)
    return _group_terms_cached(expression, limit)


@dataclass(frozen=True)
class _OverlapCandidate:
    """Internal deterministic ranking record for one overlapping view."""

    term_ids: Tuple[bytes, ...]
    proposal_kind: str
    priority: tuple[object, ...]
    driver_fingerprint: bytes | None = None


def _bound_group_ref(
    expression: SparseExpression,
    term_ids: Sequence[bytes],
    *,
    proposal_kind: str,
    driver_fingerprint: bytes | None = None,
) -> GroupRef:
    """Bind one canonical membership to its exact source fragment."""

    terms_by_id = {term.term_id: term for term in expression.terms}
    canonical_ids = tuple(sorted(set(term_ids)))
    try:
        member_terms = tuple(terms_by_id[term_id] for term_id in canonical_ids)
    except KeyError as error:  # pragma: no cover - private helper invariant
        raise ValueError("overlap proposal references a term outside the source") from error
    qualities = {
        _pair_key(left_id, right_id): _pair_quality(
            terms_by_id[left_id],
            terms_by_id[right_id],
            expression.context.n_particles,
        )
        for left_id, right_id in combinations(canonical_ids, 2)
    }
    profile = _denominator_profile(member_terms)
    fragment = native_output('group_fragment', SparseExpression,member_terms, context=expression.context)
    return GroupRef(
        term_ids=canonical_ids,
        denominator_profile=profile,
        denominator=_primary_denominator(profile),
        numerator_gcf=numerator_common_factor(member_terms),
        source_fragment_digest=fragment.digest,
        score=float(_group_score(canonical_ids, qualities)),
        proposal_kind=proposal_kind,
        driver_fingerprint=driver_fingerprint,
    )


def _round_robin_actions(expression: SparseExpression):
    'Yield legal term actions fairly across a large expression.'

    # Lazy import keeps the basic disjoint grouping path independent of the
    # rewrite engine and avoids paying action-enumeration import costs there.
    from spinor_mcts.rewrite.identities import iter_core_actions

    iterators = [
        iter(
            iter_core_actions(
                native_output('group_fragment', SparseExpression,(term,), context=expression.context),
                include_whole=False,
            )
        )
        for term in expression.terms
    ]
    active = list(iterators)
    while active:
        next_active = []
        for iterator in active:
            try:
                yield next(iterator)
            except StopIteration:
                continue
            next_active.append(iterator)
        active = next_active


def _balanced_members(
    left_ids: Sequence[bytes],
    right_ids: Sequence[bytes],
    limit: int,
) -> Tuple[bytes, ...]:
    """Select a bounded membership containing terms from both inputs."""

    if not left_ids or not right_ids or limit < 2:
        return ()
    left = tuple(sorted(left_ids))
    right = tuple(sorted(right_ids))
    left_take = min(len(left), max(1, limit // 2))
    right_take = min(len(right), max(1, limit - left_take))
    remaining = limit - left_take - right_take
    if remaining:
        add_left = min(remaining, len(left) - left_take)
        left_take += add_left
        remaining -= add_left
        right_take += min(remaining, len(right) - right_take)
    return tuple(sorted((*left[:left_take], *right[:right_take])))


def _add_overlap_candidate(
    candidates: Dict[Tuple[bytes, ...], _OverlapCandidate],
    base_memberships: set[Tuple[bytes, ...]],
    term_ids: Sequence[bytes],
    *,
    proposal_kind: str,
    priority: tuple[object, ...],
    driver_fingerprint: bytes | None = None,
) -> None:
    canonical_ids = tuple(sorted(set(term_ids)))
    if len(canonical_ids) < 2 or canonical_ids in base_memberships:
        return
    candidate = _OverlapCandidate(
        canonical_ids,
        proposal_kind,
        priority,
        driver_fingerprint,
    )
    incumbent = candidates.get(canonical_ids)
    if incumbent is None or candidate.priority < incumbent.priority:
        candidates[canonical_ids] = candidate


def _action_support_candidates(
    expression: SparseExpression,
    base_index_by_term: Mapping[bytes, int],
    base_memberships: set[Tuple[bytes, ...]],
    *,
    limit: int,
    action_scan_budget: int,
    candidates: Dict[Tuple[bytes, ...], _OverlapCandidate],
) -> None:
    """Add cross-partition supports discovered from legal ``ActionRef`` deltas."""

    from spinor_mcts.rewrite.identities import action_delta, apply_action

    if action_scan_budget == 0:
        return
    terms_by_key = {term.key: term for term in expression.terms}
    terms_by_id = {term.term_id: term for term in expression.terms}
    for scan_index, action in enumerate(_round_robin_actions(expression)):
        if scan_index >= action_scan_budget:
            break
        if action.term_id is None:  # defensive: iterator is term-scoped
            continue
        delta = action_delta(expression, action)
        added_coefficients: Dict[object, Fraction] = {}
        for added in delta.added_terms:
            added_coefficients[added.key] = (
                added_coefficients.get(added.key, Fraction(0))
                + added.coefficient
            )
        matches = []
        for key, added_coefficient in added_coefficients.items():
            matched = terms_by_key.get(key)
            if matched is None or matched.term_id == action.term_id:
                continue
            exact_cancellation = matched.coefficient + added_coefficient == 0
            matches.append((not exact_cancellation, matched.term_id))
        if not matches:
            continue
        matches.sort()

        # Pair views are essential when a complete support exceeds the local
        # bound: canonical global merging still cancels the omitted matching
        # replacement terms after the accepted local splice.
        memberships = [
            (action.term_id, matched_id) for _, matched_id in matches
        ]
        combined = (
            action.term_id,
            *(matched_id for _, matched_id in matches[: max(1, limit - 1)]),
        )
        memberships.append(combined)
        for membership in memberships:
            canonical_ids = tuple(sorted(set(membership)))
            if len(canonical_ids) > limit:
                continue
            if len({base_index_by_term[term_id] for term_id in canonical_ids}) < 2:
                continue
            local_source = native_output('group_fragment', SparseExpression,
                (terms_by_id[term_id] for term_id in canonical_ids),
                context=expression.context,
            )
            try:
                local_after = apply_action(local_source, action)
            except ValueError:  # a stale/invalid action cannot drive a proposal
                continue
            improving = local_after.complexity < local_source.complexity
            term_gain = local_source.term_count - local_after.term_count
            priority = (
                0,
                0 if improving else 1,
                -term_gain,
                len(canonical_ids),
                canonical_ids,
                action.fingerprint,
            )
            _add_overlap_candidate(
                candidates,
                base_memberships,
                canonical_ids,
                proposal_kind="action_support",
                priority=priority,
                driver_fingerprint=action.fingerprint,
            )


def _common_denominator_candidates(
    expression: SparseExpression,
    base_groups: Sequence[GroupRef],
    base_memberships: set[Tuple[bytes, ...]],
    *,
    limit: int,
    candidates: Dict[Tuple[bytes, ...], _OverlapCandidate],
) -> None:
    """Continue exact denominator clusters across a hard base-group cut."""

    terms_by_id = {term.term_id: term for term in expression.terms}
    by_signature: Dict[DenominatorSignature, Dict[int, list[bytes]]] = {}
    for base_index, group in enumerate(base_groups):
        for term_id in group.term_ids:
            signature = denominator_signature(terms_by_id[term_id])
            by_signature.setdefault(signature, {}).setdefault(base_index, []).append(
                term_id
            )
    for signature in sorted(by_signature, key=lambda item: item.record):
        partitions = sorted(by_signature[signature].items())
        for (left_index, left_ids), (right_index, right_ids) in zip(
            partitions, partitions[1:]
        ):
            membership = _balanced_members(left_ids, right_ids, limit)
            priority = (
                1,
                signature.record,
                left_index,
                right_index,
                membership,
            )
            _add_overlap_candidate(
                candidates,
                base_memberships,
                membership,
                proposal_kind="common_denominator",
                priority=priority,
            )


def _boundary_candidates(
    expression: SparseExpression,
    base_groups: Sequence[GroupRef],
    base_memberships: set[Tuple[bytes, ...]],
    *,
    limit: int,
    terms_per_side: int,
    candidates: Dict[Tuple[bytes, ...], _OverlapCandidate],
) -> None:
    """Add small structural views across deterministic neighbouring groups."""

    terms_by_id = {term.term_id: term for term in expression.terms}
    n_particles = expression.context.n_particles
    for boundary_index, (left, right) in enumerate(zip(base_groups, base_groups[1:])):
        cross_qualities = {
            (left_id, right_id): _pair_quality(
                terms_by_id[left_id], terms_by_id[right_id], n_particles
            )
            for left_id in left.term_ids
            for right_id in right.term_ids
        }

        def side_key(term_id: bytes, peers: Sequence[bytes], *, left_side: bool):
            qualities = [
                cross_qualities[(term_id, peer)]
                if left_side
                else cross_qualities[(peer, term_id)]
                for peer in peers
            ]
            best = max(qualities)
            return tuple(-component for component in best), term_id

        per_side_cap = min(terms_per_side, max(1, limit // 2))
        left_ids = tuple(
            sorted(
                left.term_ids,
                key=lambda term_id: side_key(term_id, right.term_ids, left_side=True),
            )[:per_side_cap]
        )
        right_cap = min(terms_per_side, max(1, limit - len(left_ids)))
        right_ids = tuple(
            sorted(
                right.term_ids,
                key=lambda term_id: side_key(term_id, left.term_ids, left_side=False),
            )[:right_cap]
        )
        membership = tuple(sorted((*left_ids, *right_ids)))
        _add_overlap_candidate(
            candidates,
            base_memberships,
            membership,
            proposal_kind="group_boundary",
            priority=(2, boundary_index, membership),
        )


def _validate_nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@lru_cache(maxsize=64)
def _adaptive_group_terms_cached(
    expression: SparseExpression,
    limit: int,
    max_overlap_groups: int,
    action_scan_budget: int,
    boundary_terms_per_side: int,
) -> tuple[GroupRef, ...]:
    base_groups = _group_terms_cached(expression, limit)
    if (
        expression.term_count < 2
        or limit < 2
        or max_overlap_groups == 0
    ):
        return base_groups

    base_memberships = {group.term_ids for group in base_groups}
    base_index_by_term = {
        term_id: base_index
        for base_index, group in enumerate(base_groups)
        for term_id in group.term_ids
    }
    candidates: Dict[Tuple[bytes, ...], _OverlapCandidate] = {}
    _action_support_candidates(
        expression,
        base_index_by_term,
        base_memberships,
        limit=limit,
        action_scan_budget=action_scan_budget,
        candidates=candidates,
    )
    _common_denominator_candidates(
        expression,
        base_groups,
        base_memberships,
        limit=limit,
        candidates=candidates,
    )
    _boundary_candidates(
        expression,
        base_groups,
        base_memberships,
        limit=limit,
        terms_per_side=boundary_terms_per_side,
        candidates=candidates,
    )
    selected = sorted(candidates.values(), key=lambda item: item.priority)[
        :max_overlap_groups
    ]
    overlaps = tuple(
        _bound_group_ref(
            expression,
            candidate.term_ids,
            proposal_kind=candidate.proposal_kind,
            driver_fingerprint=candidate.driver_fingerprint,
        )
        for candidate in selected
    )
    result = (*base_groups, *overlaps)
    validate_group_proposals(expression, result)
    return result


def adaptive_group_terms(
    expression: SparseExpression,
    max_group_terms: int | None = None,
    *,
    max_group_size: int | None = None,
    max_overlap_groups: int = DEFAULT_MAX_OVERLAP_GROUPS,
    action_scan_budget: int = DEFAULT_ACTION_SUPPORT_SCAN_BUDGET,
    boundary_terms_per_side: int = DEFAULT_BOUNDARY_TERMS_PER_SIDE,
) -> tuple[GroupRef, ...]:
    'Return a complete base partition plus bounded overlapping proposals.'

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    limit = _resolve_limit(max_group_terms, max_group_size)
    overlap_budget = _validate_nonnegative_integer(
        max_overlap_groups, "max_overlap_groups"
    )
    scan_budget = _validate_nonnegative_integer(
        action_scan_budget, "action_scan_budget"
    )
    if (
        isinstance(boundary_terms_per_side, bool)
        or not isinstance(boundary_terms_per_side, int)
        or boundary_terms_per_side < 1
    ):
        raise ValueError("boundary_terms_per_side must be a positive integer")
    return _adaptive_group_terms_cached(
        expression,
        limit,
        overlap_budget,
        scan_budget,
        boundary_terms_per_side,
    )


def extract_group(
    expression: SparseExpression,
    group: GroupRef,
) -> SparseExpression:
    """Extract the exact terms captured by ``group`` from ``expression``."""

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    if not isinstance(group, GroupRef):
        raise TypeError("group must be a GroupRef")
    terms_by_id = {term.term_id: term for term in expression.terms}
    missing = [term_id.hex() for term_id in group.term_ids if term_id not in terms_by_id]
    if missing:
        raise StaleGroupError(f"group terms are absent from expression: {missing}")
    fragment = native_output('group_fragment', SparseExpression,
        (terms_by_id[term_id] for term_id in group.term_ids),
        context=expression.context,
    )
    if group.is_bound:
        if fragment.digest != group.source_fragment_digest:
            raise StaleGroupError("group source fragment changed since grouping")
        if _denominator_profile(fragment.terms) != group.denominator_profile:
            raise StaleGroupError("group denominator profile changed since grouping")
    return fragment


def merge_group_result(
    expression: SparseExpression,
    group: GroupRef,
    local_result: SparseExpression,
) -> SparseExpression:
    'Exactly splice a locally rewritten fragment back into the global sum.'

    extract_group(expression, group)  # validates membership and staleness
    if not isinstance(local_result, SparseExpression):
        raise TypeError("local_result must be a SparseExpression")
    if expression.context != local_result.context:
        raise ValueError("local_result uses a different kinematic context")
    return native_output('group_merge', expression.replace_terms, group.term_ids, local_result.terms)


def validate_partition(
    expression: SparseExpression,
    groups: Sequence[GroupRef],
) -> bool:
    """Validate exact once-only coverage and every source-fragment digest."""

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    counts = Counter(term_id for group in groups for term_id in group.term_ids)
    expected = {term.term_id for term in expression.terms}
    actual = set(counts)
    missing = expected - actual
    extra = actual - expected
    duplicated = {term_id for term_id, count in counts.items() if count != 1}
    if missing or extra or duplicated:
        raise ValueError(
            "groups are not an exact partition: "
            f"missing={len(missing)}, extra={len(extra)}, duplicated={len(duplicated)}"
        )
    for group in groups:
        extract_group(expression, group)
    return True


def validate_group_proposals(
    expression: SparseExpression,
    groups: Sequence[GroupRef],
) -> bool:
    """Validate a complete base partition and any bound overlap proposals."""

    if not isinstance(expression, SparseExpression):
        raise TypeError("expression must be a SparseExpression")
    base_groups = tuple(group for group in groups if not group.is_overlap)
    validate_partition(expression, base_groups)
    for group in groups:
        extract_group(expression, group)
    return True


# Noun-oriented compatibility alias.
group_expression = group_terms


__all__ = [
    "DEFAULT_ACTION_SUPPORT_SCAN_BUDGET",
    "DEFAULT_BOUNDARY_TERMS_PER_SIDE",
    "DEFAULT_MAX_GROUP_SIZE",
    "DEFAULT_MAX_GROUP_TERMS",
    "DEFAULT_MAX_OVERLAP_GROUPS",
    "GROUPING_VERSION",
    "DenominatorSignature",
    "GroupRef",
    "RatioSignature",
    "SimilarityComponents",
    "StaleGroupError",
    "adaptive_group_terms",
    "bracket_overlap",
    "denominator_compatibility",
    "denominator_signature",
    "extract_group",
    "group_expression",
    "group_terms",
    "laurent_ratio_signature",
    "little_group_compatibility",
    "little_group_weight",
    "merge_group_result",
    "numerator_common_factor",
    "ratio_compatibility",
    "term_similarity",
    "term_similarity_components",
    "validate_partition",
    "validate_group_proposals",
]
