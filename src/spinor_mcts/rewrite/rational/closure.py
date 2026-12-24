# Migrated from tools/rational_exact_closure.py; provenance: docs/rational_migration.md.
'Bounded exact numerator closure for factorized rational expressions.'
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
import json
from typing import Iterable, Sequence, Tuple

from spinor_mcts.rewrite.identities import (
    CORE_RULES,
    ActionRef,
    action_delta,
    apply_action,
    iter_core_actions,
)
from spinor_mcts.core.ir import LaurentMonomial, Powers, SparseExpression
from spinor_mcts.rewrite.preview import ActionPreviewer
from spinor_mcts.core.complexity import SparseComplexity
from spinor_mcts.rewrite.rational.engine import RATIONAL_ACTION_VERSION
from spinor_mcts.core.rational.ir import RATIONAL_CANONICALIZATION_VERSION
from spinor_mcts.core.rational.ir import RATIONAL_IR_VERSION
from spinor_mcts.rewrite.rational.engine import RATIONAL_RULESET_VERSION
from spinor_mcts.rewrite.rational.engine import RationalActionRef
from spinor_mcts.core.rational.ir import RationalBlock
from spinor_mcts.core.rational.ir import RationalBudgetExceeded
from spinor_mcts.core.rational.ir import RationalComplexity
from spinor_mcts.core.rational.ir import RationalExpression
from spinor_mcts.core.rational.ir import RationalIRBudget
from spinor_mcts.rewrite.rational.engine import _CoreActionBudgetProfile


RATIONAL_CLOSURE_SCHEMA = "spinor-rational-exact-closure-certificate-v1"
RATIONAL_CLOSURE_ALGORITHM_VERSION = (
    "spinor-rational-blockwise-positive-gain-closure-v1"
)
RATIONAL_CLOSURE_SCOPE = "numerator:term-scoped-core-actions-only:v1"
RATIONAL_CLOSURE_OBJECTIVE_VERSION = (
    "numerator-lex:terms,numerator-atoms,laurent-denominator-atoms,coefficient-bits:v1"
)
RATIONAL_CLOSURE_CANDIDATE_VOCABULARY_VERSION = (
    "rational-closure-fresh-candidate-stream-v1"
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_digest(name: str, value: object) -> bytes:
    if not isinstance(value, bytes) or len(value) != 32:
        raise ValueError(f"{name} must contain 32 bytes")
    return value


@dataclass(frozen=True)
class RationalClosureBudget:
    'Semantic work, candidate, evidence, and exact-IR limits.'

    max_global_passes: int = 64
    max_reduction_rounds: int = 8_192
    max_block_scans: int = 32_768
    max_scanned_actions: int = 50_000_000
    max_selected_actions: int = 1_000_000
    max_candidates_per_scan: int = 1_000_000
    max_selected_per_round: int = 65_536
    max_support_terms_per_action: int = 65_536
    max_blocks: int = 16_384
    max_total_numerator_terms: int = 65_536
    max_total_numerator_atoms: int = 4_000_000
    max_total_laurent_denominator_atoms: int = 4_000_000
    max_total_denominator_terms: int = 1_000_000
    max_total_denominator_atoms: int = 4_000_000
    max_total_coefficient_bits: int = 4_000_000
    max_component_bytes: int = 32 * 1024 * 1024
    max_state_bytes: int = 64 * 1024 * 1024
    max_action_record_bytes: int = 64 * 1024
    max_certificate_bytes: int = 64 * 1024 * 1024
    ir_budget: RationalIRBudget = field(default_factory=RationalIRBudget)

    def __post_init__(self) -> None:
        for name in (
            "max_global_passes",
            "max_reduction_rounds",
            "max_block_scans",
            "max_scanned_actions",
            "max_selected_actions",
            "max_candidates_per_scan",
            "max_selected_per_round",
            "max_support_terms_per_action",
            "max_blocks",
            "max_total_numerator_terms",
            "max_total_numerator_atoms",
            "max_total_laurent_denominator_atoms",
            "max_total_denominator_terms",
            "max_total_denominator_atoms",
            "max_total_coefficient_bits",
            "max_component_bytes",
            "max_state_bytes",
            "max_action_record_bytes",
            "max_certificate_bytes",
        ):
            _require_positive_int(name, getattr(self, name))
        if not isinstance(self.ir_budget, RationalIRBudget):
            raise TypeError("ir_budget must be a RationalIRBudget")

    @property
    def record(self) -> dict[str, object]:
        return {
            "schema": "spinor-rational-exact-closure-budget-v1",
            "max_global_passes": self.max_global_passes,
            "max_reduction_rounds": self.max_reduction_rounds,
            "max_block_scans": self.max_block_scans,
            "max_scanned_actions": self.max_scanned_actions,
            "max_selected_actions": self.max_selected_actions,
            "max_candidates_per_scan": self.max_candidates_per_scan,
            "max_selected_per_round": self.max_selected_per_round,
            "max_support_terms_per_action": self.max_support_terms_per_action,
            "max_blocks": self.max_blocks,
            "max_total_numerator_terms": self.max_total_numerator_terms,
            "max_total_numerator_atoms": self.max_total_numerator_atoms,
            "max_total_laurent_denominator_atoms": (
                self.max_total_laurent_denominator_atoms
            ),
            "max_total_denominator_terms": self.max_total_denominator_terms,
            "max_total_denominator_atoms": self.max_total_denominator_atoms,
            "max_total_coefficient_bits": self.max_total_coefficient_bits,
            "max_component_bytes": self.max_component_bytes,
            "max_state_bytes": self.max_state_bytes,
            "max_action_record_bytes": self.max_action_record_bytes,
            "max_certificate_bytes": self.max_certificate_bytes,
            "ir_budget": self.ir_budget.record,
        }

    @property
    def digest(self) -> bytes:
        return sha256(_canonical_bytes(self.record)).digest()


@dataclass(frozen=True, order=True)
class RationalClosureObjective:
    'The exact, versioned objective for one numerator carrier.'

    terms: int
    numerator_atoms: int
    laurent_denominator_atoms: int
    coefficient_bits: int

    def __post_init__(self) -> None:
        for name in (
            "terms",
            "numerator_atoms",
            "laurent_denominator_atoms",
            "coefficient_bits",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @classmethod
    def of(
        cls,
        value: SparseExpression | SparseComplexity,
    ) -> "RationalClosureObjective":
        complexity = (
            value if isinstance(value, SparseComplexity) else SparseComplexity.of(value)
        )
        if not isinstance(complexity, SparseComplexity):
            raise TypeError("value must be a SparseExpression or SparseComplexity")
        return cls(
            complexity.terms,
            complexity.numerator_atoms,
            complexity.denominator_atoms,
            complexity.coefficient_bits,
        )

    @property
    def record(self) -> list[int]:
        return [
            self.terms,
            self.numerator_atoms,
            self.laurent_denominator_atoms,
            self.coefficient_bits,
        ]


@dataclass(frozen=True)
class RationalClosureStateProfile:
    """Exact aggregate resource profile recorded at global pass boundaries."""

    blocks: int
    numerator_terms: int
    denominator_terms: int
    numerator_atoms: int
    laurent_denominator_atoms: int
    denominator_atoms: int
    coefficient_bits: int
    canonical_bytes: int

    def __post_init__(self) -> None:
        for name in (
            "blocks",
            "numerator_terms",
            "denominator_terms",
            "numerator_atoms",
            "laurent_denominator_atoms",
            "denominator_atoms",
            "coefficient_bits",
            "canonical_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @classmethod
    def of(cls, state: RationalExpression) -> "RationalClosureStateProfile":
        if not isinstance(state, RationalExpression):
            raise TypeError("state must be a RationalExpression")
        complexity = RationalComplexity.of(state)
        laurent_denominator_atoms = sum(
            max(-exponent, 0)
            for block in state.blocks
            for term in block.numerator.terms
            for _, exponent in term.powers
        )
        return cls(
            complexity.blocks,
            complexity.numerator_terms,
            complexity.denominator_terms,
            complexity.numerator_atoms,
            laurent_denominator_atoms,
            complexity.denominator_atoms,
            complexity.coefficient_bits,
            len(state.canonical_bytes),
        )

    @property
    def record(self) -> dict[str, int]:
        return {
            "blocks": self.blocks,
            "numerator_terms": self.numerator_terms,
            "denominator_terms": self.denominator_terms,
            "numerator_atoms": self.numerator_atoms,
            "laurent_denominator_atoms": self.laurent_denominator_atoms,
            "denominator_atoms": self.denominator_atoms,
            "coefficient_bits": self.coefficient_bits,
            "canonical_bytes": self.canonical_bytes,
        }


@dataclass(frozen=True)
class RationalClosureSelection:
    """One freshly enumerated member of a selected disjoint closure batch."""

    action: RationalActionRef
    support_term_ids: Tuple[bytes, ...]
    local_after_term_count: int
    gain: int
    preview_after_objective: RationalClosureObjective
    batch_before_digest: bytes
    batch_after_digest: bytes
    batch_before_objective: RationalClosureObjective
    batch_after_objective: RationalClosureObjective

    def __post_init__(self) -> None:
        object.__setattr__(self, "support_term_ids", tuple(self.support_term_ids))
        if not isinstance(self.action, RationalActionRef):
            raise TypeError("closure action must be a RationalActionRef")
        if self.action.target != "numerator":
            raise ValueError("rational closure actions must target numerators")
        if self.action.core_action.scope != "term":
            raise ValueError("rational closure actions must be term scoped")
        before = _require_digest("batch_before_digest", self.batch_before_digest)
        _require_digest("batch_after_digest", self.batch_after_digest)
        if self.action.source_component_digest != before:
            raise ValueError("closure action is not bound to its fresh source")
        canonical_support = tuple(sorted(set(self.support_term_ids)))
        if canonical_support != self.support_term_ids or not canonical_support:
            raise ValueError("closure support IDs must be sorted, unique, and nonempty")
        term_id = self.action.core_action.term_id
        if term_id is None or term_id not in canonical_support:
            raise ValueError("closure support must contain the selected source term")
        if (
            isinstance(self.local_after_term_count, bool)
            or not isinstance(self.local_after_term_count, int)
            or self.local_after_term_count < 0
        ):
            raise ValueError("local_after_term_count must be non-negative")
        if self.gain != len(canonical_support) - self.local_after_term_count:
            raise ValueError("closure gain is inconsistent with its support")
        if self.gain <= 0:
            raise ValueError("closure selections require positive term gain")
        if self.preview_after_objective.terms >= self.batch_before_objective.terms:
            raise ValueError("selected preview must have positive exact term gain")
        if self.batch_after_objective >= self.batch_before_objective:
            raise ValueError("selected batch must strictly improve the objective")

    @property
    def fingerprint(self) -> bytes:
        return self.action.fingerprint

    @property
    def record(self) -> dict[str, object]:
        return {
            "action_record": self.action.record,
            "action_fingerprint": self.fingerprint.hex(),
            "support_term_ids": [value.hex() for value in self.support_term_ids],
            "local_after_term_count": self.local_after_term_count,
            "gain": self.gain,
            "preview_after_objective": self.preview_after_objective.record,
            "batch_before_digest": self.batch_before_digest.hex(),
            "batch_after_digest": self.batch_after_digest.hex(),
            "batch_before_objective": self.batch_before_objective.record,
            "batch_after_objective": self.batch_after_objective.record,
        }


@dataclass(frozen=True)
class RationalClosureRound:
    """One complete fresh scan and its optional exact disjoint batch."""

    global_pass_index: int
    block_index: int
    round_index: int
    before_digest: bytes
    after_digest: bytes
    before_objective: RationalClosureObjective
    after_objective: RationalClosureObjective
    candidate_count: int
    candidate_vocabulary_digest: bytes
    improving_action_count: int
    unique_support_count: int
    predicted_term_count: int
    selected: Tuple[RationalClosureSelection, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "selected", tuple(self.selected))
        if not all(
            isinstance(selection, RationalClosureSelection)
            for selection in self.selected
        ):
            raise TypeError("selected must contain RationalClosureSelection values")
        for name in ("global_pass_index", "block_index", "round_index"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        before = _require_digest("before_digest", self.before_digest)
        after = _require_digest("after_digest", self.after_digest)
        _require_digest(
            "candidate_vocabulary_digest", self.candidate_vocabulary_digest
        )
        for name in (
            "candidate_count",
            "improving_action_count",
            "unique_support_count",
            "predicted_term_count",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.improving_action_count > self.candidate_count:
            raise ValueError("improving count exceeds candidate count")
        if self.unique_support_count > self.improving_action_count:
            raise ValueError("unique support count exceeds improving count")
        if len(self.selected) > self.unique_support_count:
            raise ValueError("selected count exceeds unique support count")
        predicted = self.before_objective.terms - sum(
            selection.gain for selection in self.selected
        )
        if predicted != self.predicted_term_count:
            raise ValueError("predicted term count is inconsistent")
        if self.after_objective.terms > predicted:
            raise ValueError("exact batch lost a certified local reduction")
        for selection in self.selected:
            if (
                selection.batch_before_digest != before
                or selection.batch_after_digest != after
                or selection.batch_before_objective != self.before_objective
                or selection.batch_after_objective != self.after_objective
            ):
                raise ValueError("selected action batch bindings are inconsistent")
        if self.selected:
            if self.after_objective >= self.before_objective:
                raise ValueError("closure reduction round must strictly improve")
        else:
            if self.improving_action_count or self.unique_support_count:
                raise ValueError("an empty selection cannot hide improving actions")
            if before != after or self.before_objective != self.after_objective:
                raise ValueError("a terminal closure scan must leave the carrier intact")

    @property
    def is_plateau(self) -> bool:
        return not self.selected

    @property
    def selected_action_count(self) -> int:
        return len(self.selected)

    @property
    def record(self) -> dict[str, object]:
        return {
            "global_pass_index": self.global_pass_index,
            "block_index": self.block_index,
            "round_index": self.round_index,
            "before_digest": self.before_digest.hex(),
            "after_digest": self.after_digest.hex(),
            "before_objective": self.before_objective.record,
            "after_objective": self.after_objective.record,
            "candidate_count": self.candidate_count,
            "candidate_vocabulary_version": (
                RATIONAL_CLOSURE_CANDIDATE_VOCABULARY_VERSION
            ),
            "candidate_vocabulary_digest": self.candidate_vocabulary_digest.hex(),
            "improving_action_count": self.improving_action_count,
            "unique_support_count": self.unique_support_count,
            "predicted_term_count": self.predicted_term_count,
            "selected": [selection.record for selection in self.selected],
        }


@dataclass(frozen=True)
class RationalBlockClosure:
    """Complete local plateau proof for one block in one global pass."""

    global_pass_index: int
    block_index: int
    source_block_digest: bytes
    source_denominator_digest: bytes
    input_numerator_digest: bytes
    output_numerator_digest: bytes
    input_objective: RationalClosureObjective
    output_objective: RationalClosureObjective
    rounds: Tuple[RationalClosureRound, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rounds", tuple(self.rounds))
        if not all(isinstance(round_, RationalClosureRound) for round_ in self.rounds):
            raise TypeError("rounds must contain RationalClosureRound values")
        for name in ("global_pass_index", "block_index"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        _require_digest("source_block_digest", self.source_block_digest)
        _require_digest(
            "source_denominator_digest", self.source_denominator_digest
        )
        input_digest = _require_digest(
            "input_numerator_digest", self.input_numerator_digest
        )
        output_digest = _require_digest(
            "output_numerator_digest", self.output_numerator_digest
        )
        if not self.rounds:
            raise ValueError("each block closure needs a terminal fresh scan")
        previous_digest = input_digest
        previous_objective = self.input_objective
        for expected_index, round_ in enumerate(self.rounds):
            if (
                round_.global_pass_index != self.global_pass_index
                or round_.block_index != self.block_index
                or round_.round_index != expected_index
            ):
                raise ValueError("block closure round indices are inconsistent")
            if (
                round_.before_digest != previous_digest
                or round_.before_objective != previous_objective
            ):
                raise ValueError("block closure round chain is broken")
            previous_digest = round_.after_digest
            previous_objective = round_.after_objective
        if not self.rounds[-1].is_plateau:
            raise ValueError("block closure must end with a fresh plateau scan")
        if previous_digest != output_digest or previous_objective != self.output_objective:
            raise ValueError("block closure output does not match its round chain")

    @property
    def selected_action_count(self) -> int:
        return sum(round_.selected_action_count for round_ in self.rounds)

    @property
    def record(self) -> dict[str, object]:
        return {
            "global_pass_index": self.global_pass_index,
            "block_index": self.block_index,
            "source_block_digest": self.source_block_digest.hex(),
            "source_denominator_digest": self.source_denominator_digest.hex(),
            "input_numerator_digest": self.input_numerator_digest.hex(),
            "output_numerator_digest": self.output_numerator_digest.hex(),
            "input_objective": self.input_objective.record,
            "output_objective": self.output_objective.record,
            "rounds": [round_.record for round_ in self.rounds],
        }


@dataclass(frozen=True)
class RationalClosureGlobalPass:
    """All local plateaus followed by one canonical rational rebuild."""

    pass_index: int
    before_digest: bytes
    after_digest: bytes
    before_profile: RationalClosureStateProfile
    after_profile: RationalClosureStateProfile
    blocks: Tuple[RationalBlockClosure, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "blocks", tuple(self.blocks))
        if not all(isinstance(block, RationalBlockClosure) for block in self.blocks):
            raise TypeError("blocks must contain RationalBlockClosure values")
        if (
            isinstance(self.pass_index, bool)
            or not isinstance(self.pass_index, int)
            or self.pass_index < 0
        ):
            raise ValueError("pass_index must be a non-negative integer")
        before = _require_digest("before_digest", self.before_digest)
        after = _require_digest("after_digest", self.after_digest)
        if len(self.blocks) != self.before_profile.blocks:
            raise ValueError("global pass block audit count is inconsistent")
        for expected_index, block in enumerate(self.blocks):
            if (
                block.global_pass_index != self.pass_index
                or block.block_index != expected_index
            ):
                raise ValueError("global pass block indices are inconsistent")
        if self.selected_action_count == 0 and (
            before != after or self.before_profile != self.after_profile
        ):
            raise ValueError("a global plateau pass must leave the state unchanged")

    @property
    def selected_action_count(self) -> int:
        return sum(block.selected_action_count for block in self.blocks)

    @property
    def is_plateau(self) -> bool:
        return self.selected_action_count == 0 and self.before_digest == self.after_digest

    @property
    def record(self) -> dict[str, object]:
        return {
            "pass_index": self.pass_index,
            "before_digest": self.before_digest.hex(),
            "after_digest": self.after_digest.hex(),
            "before_profile": self.before_profile.record,
            "after_profile": self.after_profile.record,
            "selected_action_count": self.selected_action_count,
            "is_plateau": self.is_plateau,
            "blocks": [block.record for block in self.blocks],
        }


@dataclass(frozen=True)
class RationalClosureCounters:
    """All semantically charged work in one successful closure call."""

    global_passes: int
    block_scans: int
    reduction_rounds: int
    scanned_actions: int
    improving_actions: int
    unique_improving_supports: int
    selected_actions: int
    reconstructed_states: int
    peak_candidates_per_scan: int
    peak_blocks: int
    peak_state_bytes: int
    charged_evidence_bytes: int

    def __post_init__(self) -> None:
        for name in self.record:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @property
    def record(self) -> dict[str, int]:
        return {
            "global_passes": self.global_passes,
            "block_scans": self.block_scans,
            "reduction_rounds": self.reduction_rounds,
            "scanned_actions": self.scanned_actions,
            "improving_actions": self.improving_actions,
            "unique_improving_supports": self.unique_improving_supports,
            "selected_actions": self.selected_actions,
            "reconstructed_states": self.reconstructed_states,
            "peak_candidates_per_scan": self.peak_candidates_per_scan,
            "peak_blocks": self.peak_blocks,
            "peak_state_bytes": self.peak_state_bytes,
            "charged_evidence_bytes": self.charged_evidence_bytes,
        }


def _expected_charged_evidence_bytes(
    passes: Sequence[RationalClosureGlobalPass],
) -> int:
    return sum(
        len(_canonical_bytes(round_.record))
        for pass_ in passes
        for block in pass_.blocks
        for round_ in block.rounds
    )


def _expected_counters(
    passes: Sequence[RationalClosureGlobalPass],
) -> RationalClosureCounters:
    rounds = [
        round_
        for pass_ in passes
        for block in pass_.blocks
        for round_ in block.rounds
    ]
    profiles = [
        profile
        for pass_ in passes
        for profile in (pass_.before_profile, pass_.after_profile)
    ]
    return RationalClosureCounters(
        global_passes=len(passes),
        block_scans=len(rounds),
        reduction_rounds=sum(not round_.is_plateau for round_ in rounds),
        scanned_actions=sum(round_.candidate_count for round_ in rounds),
        improving_actions=sum(round_.improving_action_count for round_ in rounds),
        unique_improving_supports=sum(
            round_.unique_support_count for round_ in rounds
        ),
        selected_actions=sum(round_.selected_action_count for round_ in rounds),
        reconstructed_states=len(passes),
        peak_candidates_per_scan=max(
            (round_.candidate_count for round_ in rounds), default=0
        ),
        peak_blocks=max((profile.blocks for profile in profiles), default=0),
        peak_state_bytes=max(
            (profile.canonical_bytes for profile in profiles), default=0
        ),
        charged_evidence_bytes=_expected_charged_evidence_bytes(passes),
    )


@dataclass(frozen=True)
class RationalClosureCertificate:
    """Canonical, strongly re-verifiable evidence for a complete closure."""

    input_digest: bytes
    output_digest: bytes
    rules: Tuple[str, ...]
    ruleset_version: str
    budget: RationalClosureBudget
    budget_digest: bytes
    passes: Tuple[RationalClosureGlobalPass, ...]
    counters: RationalClosureCounters
    schema: str = RATIONAL_CLOSURE_SCHEMA
    algorithm_version: str = RATIONAL_CLOSURE_ALGORITHM_VERSION
    scope: str = RATIONAL_CLOSURE_SCOPE
    objective_version: str = RATIONAL_CLOSURE_OBJECTIVE_VERSION
    reached_plateau: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", _validate_rules(self.rules))
        object.__setattr__(self, "passes", tuple(self.passes))
        if not all(
            isinstance(pass_, RationalClosureGlobalPass) for pass_ in self.passes
        ):
            raise TypeError("passes must contain RationalClosureGlobalPass values")
        root = _require_digest("input_digest", self.input_digest)
        output = _require_digest("output_digest", self.output_digest)
        if self.schema != RATIONAL_CLOSURE_SCHEMA:
            raise ValueError("unknown rational closure certificate schema")
        if self.algorithm_version != RATIONAL_CLOSURE_ALGORITHM_VERSION:
            raise ValueError("unknown rational closure algorithm version")
        if self.scope != RATIONAL_CLOSURE_SCOPE:
            raise ValueError("unsupported rational closure scope")
        if self.objective_version != RATIONAL_CLOSURE_OBJECTIVE_VERSION:
            raise ValueError("unsupported rational closure objective")
        if not isinstance(self.ruleset_version, str) or not self.ruleset_version:
            raise ValueError("ruleset_version must be nonempty")
        if self.ruleset_version != _closure_ruleset_version(self.rules):
            raise ValueError("closure ruleset version does not match its rules")
        if not isinstance(self.budget, RationalClosureBudget):
            raise TypeError("budget must be a RationalClosureBudget")
        if _require_digest("budget_digest", self.budget_digest) != self.budget.digest:
            raise ValueError("closure budget digest mismatch")
        if not self.reached_plateau:
            raise ValueError("a published closure certificate must prove a plateau")
        if not self.passes:
            raise ValueError("a closure certificate needs a terminal global pass")
        previous = root
        for expected_index, pass_ in enumerate(self.passes):
            if pass_.pass_index != expected_index or pass_.before_digest != previous:
                raise ValueError("global closure pass chain is inconsistent")
            previous = pass_.after_digest
        if previous != output:
            raise ValueError("closure output digest does not match the pass chain")
        if not self.passes[-1].is_plateau:
            raise ValueError("closure certificate must end with a global plateau proof")
        expected = _expected_counters(self.passes)
        if expected != self.counters:
            raise ValueError("closure counters do not match the audited passes")

    @property
    def record(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "algorithm_version": self.algorithm_version,
            "scope": self.scope,
            "objective_version": self.objective_version,
            "rational_ir_version": RATIONAL_IR_VERSION,
            "rational_canonicalization_version": RATIONAL_CANONICALIZATION_VERSION,
            "rational_action_version": RATIONAL_ACTION_VERSION,
            "base_rational_ruleset": RATIONAL_RULESET_VERSION,
            "rules": list(self.rules),
            "ruleset_version": self.ruleset_version,
            "budget": self.budget.record,
            "budget_digest": self.budget_digest.hex(),
            "input_digest": self.input_digest.hex(),
            "output_digest": self.output_digest.hex(),
            "reached_plateau": self.reached_plateau,
            "counters": self.counters.record,
            "passes": [pass_.record for pass_ in self.passes],
        }

    @property
    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.record)

    @property
    def digest(self) -> bytes:
        return sha256(self.canonical_bytes).digest()


@dataclass(frozen=True)
class RationalClosureResult:
    expression: RationalExpression
    certificate: RationalClosureCertificate

    def __post_init__(self) -> None:
        if not isinstance(self.expression, RationalExpression):
            raise TypeError("expression must be a RationalExpression")
        if not isinstance(self.certificate, RationalClosureCertificate):
            raise TypeError("certificate must be a RationalClosureCertificate")
        if self.expression.digest != self.certificate.output_digest:
            raise ValueError("closure result expression does not match its certificate")

    @property
    def counters(self) -> RationalClosureCounters:
        return self.certificate.counters

    @property
    def reached_plateau(self) -> bool:
        return self.certificate.reached_plateau


def _validate_rules(rules: Sequence[str]) -> Tuple[str, ...]:
    frozen = tuple(rules)
    if not frozen or len(set(frozen)) != len(frozen):
        raise ValueError("rules must be a nonempty ordered unique sequence")
    unknown = set(frozen) - set(CORE_RULES)
    if unknown:
        raise ValueError(f"unknown core rules: {sorted(unknown)}")
    return frozen


def _closure_ruleset_version(rules: Sequence[str]) -> str:
    record = {
        "algorithm": RATIONAL_CLOSURE_ALGORITHM_VERSION,
        "scope": RATIONAL_CLOSURE_SCOPE,
        "objective": RATIONAL_CLOSURE_OBJECTIVE_VERSION,
        "base_ruleset": RATIONAL_RULESET_VERSION,
        "rules": list(rules),
    }
    return (
        RATIONAL_RULESET_VERSION
        + ":exact-closure-sha256:"
        + sha256(_canonical_bytes(record)).hexdigest()
    )


def _accumulate(
    accumulator: dict[Powers, Fraction],
    terms: Iterable[LaurentMonomial],
) -> None:
    for term in terms:
        accumulator[term.key] = (
            accumulator.get(term.key, Fraction(0)) + term.coefficient
        )


@dataclass(frozen=True)
class _ClosureCandidate:
    action: RationalActionRef
    support_term_ids: Tuple[bytes, ...]
    local_after_term_count: int
    gain: int
    preview_after_objective: RationalClosureObjective
    action_record_bytes: bytes

    @property
    def sort_key(self) -> tuple[object, ...]:
        return (
            self.preview_after_objective,
            len(self.support_term_ids),
            self.support_term_ids,
            self.action_record_bytes,
        )


class _Work:
    def __init__(self, budget: RationalClosureBudget) -> None:
        self.budget = budget
        self.global_passes = 0
        self.block_scans = 0
        self.reduction_rounds = 0
        self.scanned_actions = 0
        self.improving_actions = 0
        self.unique_improving_supports = 0
        self.selected_actions = 0
        self.reconstructed_states = 0
        self.peak_candidates_per_scan = 0
        self.peak_blocks = 0
        self.peak_state_bytes = 0
        self.charged_evidence_bytes = 0

    def begin_global_pass(self) -> int:
        if self.global_passes >= self.budget.max_global_passes:
            raise RationalBudgetExceeded("rational closure global-pass budget exceeded")
        index = self.global_passes
        self.global_passes += 1
        return index

    def begin_scan(self) -> None:
        if self.block_scans >= self.budget.max_block_scans:
            raise RationalBudgetExceeded("rational closure block-scan budget exceeded")
        self.block_scans += 1

    def charge_candidate(self, candidate_count: int) -> None:
        per_scan_limit = min(
            self.budget.max_candidates_per_scan,
            self.budget.ir_budget.max_candidate_actions,
        )
        if candidate_count > per_scan_limit:
            raise RationalBudgetExceeded(
                "rational closure per-scan candidate budget exceeded"
            )
        if self.scanned_actions >= self.budget.max_scanned_actions:
            raise RationalBudgetExceeded(
                "rational closure scanned-action budget exceeded"
            )
        self.scanned_actions += 1

    def charge_scan_summary(
        self,
        *,
        candidate_count: int,
        improving_count: int,
        unique_support_count: int,
    ) -> None:
        self.peak_candidates_per_scan = max(
            self.peak_candidates_per_scan,
            candidate_count,
        )
        self.improving_actions += improving_count
        self.unique_improving_supports += unique_support_count

    def charge_selection(self, count: int) -> None:
        if count > self.budget.max_selected_per_round:
            raise RationalBudgetExceeded(
                "rational closure selected-per-round budget exceeded"
            )
        if self.reduction_rounds >= self.budget.max_reduction_rounds:
            raise RationalBudgetExceeded("rational closure reduction-round budget exceeded")
        if self.selected_actions > self.budget.max_selected_actions - count:
            raise RationalBudgetExceeded(
                "rational closure selected-action budget exceeded"
            )
        self.reduction_rounds += 1
        self.selected_actions += count

    def charge_state(self, profile: RationalClosureStateProfile) -> None:
        self.peak_blocks = max(self.peak_blocks, profile.blocks)
        self.peak_state_bytes = max(
            self.peak_state_bytes,
            profile.canonical_bytes,
        )

    def charge_evidence(self, value: object) -> None:
        size = len(_canonical_bytes(value))
        if self.charged_evidence_bytes > self.budget.max_certificate_bytes - size:
            raise RationalBudgetExceeded(
                "rational closure certificate evidence budget exceeded"
            )
        self.charged_evidence_bytes += size

    def counters(self) -> RationalClosureCounters:
        return RationalClosureCounters(
            self.global_passes,
            self.block_scans,
            self.reduction_rounds,
            self.scanned_actions,
            self.improving_actions,
            self.unique_improving_supports,
            self.selected_actions,
            self.reconstructed_states,
            self.peak_candidates_per_scan,
            self.peak_blocks,
            self.peak_state_bytes,
            self.charged_evidence_bytes,
        )


def _check_component_resources(
    expression: SparseExpression,
    budget: RationalClosureBudget,
    where: str,
) -> None:
    complexity = SparseComplexity.of(expression)
    if complexity.terms > budget.max_total_numerator_terms:
        raise RationalBudgetExceeded(f"{where} numerator-term budget exceeded")
    if complexity.numerator_atoms > budget.max_total_numerator_atoms:
        raise RationalBudgetExceeded(f"{where} numerator-atom budget exceeded")
    if (
        complexity.denominator_atoms
        > budget.max_total_laurent_denominator_atoms
    ):
        raise RationalBudgetExceeded(f"{where} Laurent-denominator atom budget exceeded")
    if complexity.coefficient_bits > budget.max_total_coefficient_bits:
        raise RationalBudgetExceeded(f"{where} coefficient-bit budget exceeded")
    if len(expression.canonical_bytes) > budget.max_component_bytes:
        raise RationalBudgetExceeded(f"{where} canonical-byte budget exceeded")


def _check_state_resources(
    state: RationalExpression,
    budget: RationalClosureBudget,
    where: str,
) -> RationalClosureStateProfile:
    if state.context.n_particles > budget.ir_budget.max_particles:
        raise RationalBudgetExceeded(f"{where} particle budget exceeded")
    profile = RationalClosureStateProfile.of(state)
    if profile.blocks > min(budget.max_blocks, budget.ir_budget.max_blocks):
        raise RationalBudgetExceeded(f"{where} block budget exceeded")
    if profile.numerator_terms > budget.max_total_numerator_terms:
        raise RationalBudgetExceeded(f"{where} numerator-term budget exceeded")
    if profile.numerator_atoms > budget.max_total_numerator_atoms:
        raise RationalBudgetExceeded(f"{where} numerator-atom budget exceeded")
    if (
        profile.laurent_denominator_atoms
        > budget.max_total_laurent_denominator_atoms
    ):
        raise RationalBudgetExceeded(
            f"{where} Laurent-denominator atom budget exceeded"
        )
    if profile.denominator_terms > budget.max_total_denominator_terms:
        raise RationalBudgetExceeded(f"{where} denominator-term budget exceeded")
    if profile.denominator_atoms > budget.max_total_denominator_atoms:
        raise RationalBudgetExceeded(f"{where} denominator-atom budget exceeded")
    if profile.coefficient_bits > budget.max_total_coefficient_bits:
        raise RationalBudgetExceeded(f"{where} coefficient-bit budget exceeded")
    if profile.canonical_bytes > budget.max_state_bytes:
        raise RationalBudgetExceeded(f"{where} canonical-byte budget exceeded")
    return profile


def _candidate_vocabulary_hasher() -> object:
    digest = sha256()
    digest.update(RATIONAL_CLOSURE_CANDIDATE_VOCABULARY_VERSION.encode("ascii"))
    return digest


def _update_vocabulary_digest(digest: object, record_bytes: bytes) -> None:
    # hashlib's private concrete type is intentionally avoided in annotations.
    digest.update(len(record_bytes).to_bytes(8, "big"))
    digest.update(record_bytes)


def _finish_vocabulary_digest(digest: object, count: int) -> bytes:
    digest.update(count.to_bytes(8, "big"))
    return digest.digest()


def _scan_candidates(
    expression: SparseExpression,
    block: RationalBlock,
    *,
    rules: Tuple[str, ...],
    budget: RationalClosureBudget,
    work: _Work,
) -> tuple[
    Tuple[_ClosureCandidate, ...],
    int,
    int,
    bytes,
]:
    """Complete one bounded fresh scan; never returns a truncated prefix."""

    work.begin_scan()
    _check_component_resources(expression, budget, "closure scan input")
    previewer = ActionPreviewer(expression)
    profile = _CoreActionBudgetProfile(expression)
    by_key = {term.key: term for term in expression.terms}
    best_by_support: dict[Tuple[bytes, ...], _ClosureCandidate] = {}
    candidate_count = 0
    improving_count = 0
    vocabulary = _candidate_vocabulary_hasher()

    for core_action in iter_core_actions(
        expression,
        rules=rules,
        include_whole=False,
    ):
        candidate_count += 1
        work.charge_candidate(candidate_count)
        if not profile.fits(core_action, budget.ir_budget):
            raise RationalBudgetExceeded(
                "rational closure candidate exceeds exact action preflight"
            )
        action = RationalActionRef(
            block.denominator_digest,
            "numerator",
            expression.digest,
            core_action,
        )
        action_record_bytes = _canonical_bytes(action.record)
        if len(action_record_bytes) > budget.max_action_record_bytes:
            raise RationalBudgetExceeded(
                "rational closure action-record byte budget exceeded"
            )
        _update_vocabulary_digest(vocabulary, action_record_bytes)

        preview = previewer.preview(core_action)
        delta = action_delta(expression, core_action)
        if len(delta.removed_term_ids) != 1:
            raise AssertionError("term-scoped core action must remove one term")
        source_id = delta.removed_term_ids[0]
        added_keys = {term.key for term in delta.added_terms}
        matched = tuple(
            sorted(
                (
                    term
                    for key in added_keys
                    if (term := by_key.get(key)) is not None
                    and term.term_id != source_id
                ),
                key=lambda term: term.term_id,
            )
        )
        support = tuple(
            sorted((source_id, *(term.term_id for term in matched)))
        )
        if len(support) > budget.max_support_terms_per_action:
            raise RationalBudgetExceeded(
                "rational closure action-support budget exceeded"
            )
        accumulator: dict[Powers, Fraction] = {}
        _accumulate(accumulator, matched)
        _accumulate(accumulator, delta.added_terms)
        local_after = sum(value != 0 for value in accumulator.values())
        gain = len(support) - local_after
        if gain <= 0:
            continue

        before_objective = RationalClosureObjective.of(previewer.before)
        after_objective = RationalClosureObjective.of(preview.after)
        if after_objective.terms != before_objective.terms - gain:
            raise AssertionError("preview and exact closure gain disagree")
        if after_objective >= before_objective:
            raise AssertionError("positive term gain did not improve exact objective")
        improving_count += 1
        candidate = _ClosureCandidate(
            action,
            support,
            local_after,
            gain,
            after_objective,
            action_record_bytes,
        )
        incumbent = best_by_support.get(support)
        if incumbent is None or candidate.sort_key < incumbent.sort_key:
            best_by_support[support] = candidate

    work.charge_scan_summary(
        candidate_count=candidate_count,
        improving_count=improving_count,
        unique_support_count=len(best_by_support),
    )
    return (
        tuple(sorted(best_by_support.values(), key=lambda item: item.sort_key)),
        candidate_count,
        improving_count,
        _finish_vocabulary_digest(vocabulary, candidate_count),
    )


def _select_disjoint(
    candidates: Sequence[_ClosureCandidate],
) -> Tuple[_ClosureCandidate, ...]:
    selected: list[_ClosureCandidate] = []
    used: set[bytes] = set()
    for candidate in candidates:
        support = set(candidate.support_term_ids)
        if used.isdisjoint(support):
            selected.append(candidate)
            used.update(support)
    return tuple(selected)


def _apply_batch(
    expression: SparseExpression,
    selected: Sequence[_ClosureCandidate],
) -> SparseExpression:
    used: set[bytes] = set()
    local_results: list[LaurentMonomial] = []
    for candidate in selected:
        support = set(candidate.support_term_ids)
        if not used.isdisjoint(support):
            raise ValueError("selected rational closure supports overlap")
        support_terms = []
        for term_id in candidate.support_term_ids:
            term = expression.term_by_id(term_id)
            if term is None:
                raise ValueError("selected rational closure support is stale")
            support_terms.append(term)
        local_expression = SparseExpression(
            support_terms,
            context=expression.context,
        )
        local_result = apply_action(
            local_expression,
            candidate.action.core_action,
        )
        if local_result.term_count != candidate.local_after_term_count:
            raise ValueError("selected rational closure local audit is stale")
        local_results.extend(local_result.terms)
        used.update(support)
    untouched = (term for term in expression.terms if term.term_id not in used)
    return SparseExpression((*untouched, *local_results), context=expression.context)


def _reduce_block(
    block: RationalBlock,
    *,
    global_pass_index: int,
    block_index: int,
    rules: Tuple[str, ...],
    budget: RationalClosureBudget,
    work: _Work,
) -> tuple[SparseExpression, RationalBlockClosure]:
    current = block.numerator
    input_objective = RationalClosureObjective.of(current)
    rounds: list[RationalClosureRound] = []

    while True:
        before = current
        before_objective = RationalClosureObjective.of(before)
        (
            candidates,
            candidate_count,
            improving_count,
            vocabulary_digest,
        ) = _scan_candidates(
            before,
            block,
            rules=rules,
            budget=budget,
            work=work,
        )
        selected = _select_disjoint(candidates)
        predicted_term_count = before.term_count - sum(
            candidate.gain for candidate in selected
        )
        if selected:
            work.charge_selection(len(selected))
            after = _apply_batch(before, selected)
            _check_component_resources(after, budget, "closure batch output")
            after_objective = RationalClosureObjective.of(after)
            if after_objective >= before_objective:
                raise AssertionError("exact closure batch did not improve its objective")
            if after.term_count > predicted_term_count:
                raise AssertionError("exact closure batch lost a local term reduction")
        else:
            after = before
            after_objective = before_objective

        selections = tuple(
            RationalClosureSelection(
                candidate.action,
                candidate.support_term_ids,
                candidate.local_after_term_count,
                candidate.gain,
                candidate.preview_after_objective,
                before.digest,
                after.digest,
                before_objective,
                after_objective,
            )
            for candidate in selected
        )
        round_ = RationalClosureRound(
            global_pass_index,
            block_index,
            len(rounds),
            before.digest,
            after.digest,
            before_objective,
            after_objective,
            candidate_count,
            vocabulary_digest,
            improving_count,
            len(candidates),
            predicted_term_count,
            selections,
        )
        work.charge_evidence(round_.record)
        rounds.append(round_)
        current = after
        if round_.is_plateau:
            break

    audit = RationalBlockClosure(
        global_pass_index,
        block_index,
        block.digest,
        block.denominator_digest,
        block.numerator.digest,
        current.digest,
        input_objective,
        RationalClosureObjective.of(current),
        tuple(rounds),
    )
    return current, audit


def _reduce_impl(
    state: RationalExpression,
    *,
    rules: Tuple[str, ...],
    budget: RationalClosureBudget,
) -> RationalClosureResult:
    if not isinstance(state, RationalExpression):
        raise TypeError("state must be a RationalExpression")
    work = _Work(budget)
    root_profile = _check_state_resources(state, budget, "closure root")
    work.charge_state(root_profile)

    # Revalidation under this call's exact IR budget is intentionally done
    # before any action scan.  Canonical bytes must be budget independent.
    current = RationalExpression(
        state.blocks,
        context=state.context,
        budget=budget.ir_budget,
    )
    if current.canonical_bytes != state.canonical_bytes:
        raise AssertionError("rational closure budget changed canonical root bytes")

    passes: list[RationalClosureGlobalPass] = []
    while True:
        pass_index = work.begin_global_pass()
        before = current
        before_profile = _check_state_resources(
            before,
            budget,
            f"closure global pass {pass_index} input",
        )
        work.charge_state(before_profile)
        block_audits: list[RationalBlockClosure] = []
        rebuilt_blocks: list[RationalBlock] = []
        for block_index, block in enumerate(before.blocks):
            reduced_numerator, audit = _reduce_block(
                block,
                global_pass_index=pass_index,
                block_index=block_index,
                rules=rules,
                budget=budget,
                work=work,
            )
            block_audits.append(audit)
            if not reduced_numerator.is_zero:
                rebuilt_blocks.append(
                    RationalBlock(
                        reduced_numerator,
                        block.denominator,
                        budget=budget.ir_budget,
                    )
                )

        after = RationalExpression(
            rebuilt_blocks,
            context=before.context,
            budget=budget.ir_budget,
        )
        work.reconstructed_states += 1
        after_profile = _check_state_resources(
            after,
            budget,
            f"closure global pass {pass_index} output",
        )
        work.charge_state(after_profile)
        pass_audit = RationalClosureGlobalPass(
            pass_index,
            before.digest,
            after.digest,
            before_profile,
            after_profile,
            tuple(block_audits),
        )
        passes.append(pass_audit)
        current = after
        if pass_audit.is_plateau:
            break

    counters = work.counters()
    expected = _expected_counters(passes)
    if counters != expected:
        raise AssertionError("internal rational closure counters drifted")
    certificate = RationalClosureCertificate(
        state.digest,
        current.digest,
        rules,
        _closure_ruleset_version(rules),
        budget,
        budget.digest,
        tuple(passes),
        counters,
    )
    if len(certificate.canonical_bytes) > budget.max_certificate_bytes:
        raise RationalBudgetExceeded(
            "rational closure final certificate byte budget exceeded"
        )
    return RationalClosureResult(current, certificate)


def reduce_rational_until_plateau(
    state: RationalExpression,
    *,
    rules: Sequence[str] = CORE_RULES,
    budget: RationalClosureBudget | None = None,
) -> RationalClosureResult:
    'Run complete bounded numerator closure to a global fixed point.'

    frozen_rules = _validate_rules(rules)
    active_budget = budget or RationalClosureBudget()
    if not isinstance(active_budget, RationalClosureBudget):
        raise TypeError("budget must be a RationalClosureBudget")
    try:
        return _reduce_impl(state, rules=frozen_rules, budget=active_budget)
    except MemoryError as error:
        raise RationalBudgetExceeded(
            "rational closure allocation budget exhausted"
        ) from error


def verify_rational_closure(
    root: RationalExpression,
    evidence: RationalClosureResult | RationalClosureCertificate,
) -> RationalExpression:
    'Strongly verify by rerunning the entire bounded algorithm from root.'

    if not isinstance(root, RationalExpression):
        raise TypeError("root must be a RationalExpression")
    if isinstance(evidence, RationalClosureResult):
        certificate = evidence.certificate
        claimed_expression = evidence.expression
    elif isinstance(evidence, RationalClosureCertificate):
        certificate = evidence
        claimed_expression = None
    else:
        raise TypeError("evidence must be a closure result or certificate")
    if root.digest != certificate.input_digest:
        raise ValueError("rational closure verification root digest mismatch")

    fresh = reduce_rational_until_plateau(
        root,
        rules=certificate.rules,
        budget=certificate.budget,
    )
    if fresh.certificate != certificate:
        raise ValueError("fresh rational closure certificate field mismatch")
    if fresh.certificate.canonical_bytes != certificate.canonical_bytes:
        raise ValueError("fresh rational closure certificate byte mismatch")
    if claimed_expression is not None and (
        fresh.expression.canonical_bytes != claimed_expression.canonical_bytes
    ):
        raise ValueError("fresh rational closure output byte mismatch")
    return fresh.expression


__all__ = [
    "RATIONAL_CLOSURE_ALGORITHM_VERSION",
    "RATIONAL_CLOSURE_OBJECTIVE_VERSION",
    "RATIONAL_CLOSURE_SCHEMA",
    "RATIONAL_CLOSURE_SCOPE",
    "RationalBlockClosure",
    "RationalClosureBudget",
    "RationalClosureCertificate",
    "RationalClosureCounters",
    "RationalClosureGlobalPass",
    "RationalClosureObjective",
    "RationalClosureResult",
    "RationalClosureRound",
    "RationalClosureSelection",
    "RationalClosureStateProfile",
    "reduce_rational_until_plateau",
    "verify_rational_closure",
]
