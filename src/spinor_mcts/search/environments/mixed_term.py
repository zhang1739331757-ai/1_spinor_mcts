# Migrated from spinor_mcts/mixed_term_action_planning_v1.py; reviewed local-only M0 source.
'Exact mixed core/linear-pair term-action planning for SparseMCTS. Full notes: docs/native_support_packaging_notes_v1.md.'
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from types import FunctionType, GetSetDescriptorType, MappingProxyType, MemberDescriptorType
from typing import Dict, Iterable, Literal, Mapping, Sequence, Tuple, TypeAlias

from spinor_mcts.core.state_audit import (
    MIXED_TERM_ACTION_STATE_AUDIT_V1, MixedTermActionStateAudit,
    _positive_exact_int, _nonnegative_exact_int, _digest,
)
from spinor_mcts.core.algebra import Bracket
from spinor_mcts.rewrite.identities import (
    ActionRef,
    CORE_RULES,
    SHIH_CORE_RULESET,
    apply_action,
    action_replacement_term_count,
    core_action_count_up_to,
    iter_core_actions,
    require_exact_bracket_context_domain,
)
from spinor_mcts.core.ir import (
    LaurentMonomial,
    NodeKey,
    SparseExpression,
    _validate_sparse_expression_and_fresh_bytes,
)
from spinor_mcts.rewrite.linear_pair import (
    LINEAR_PAIR_RULESET_VERSION,
    LinearPairActionRef,
    LinearPairBudget,
    LinearPairBudgetExceeded,
    apply_linear_pair_action,
    iter_linear_pair_actions,
    _require_selected_linear_pair_action_site_v1,
    linear_pair_action_count_up_to,
    preflight_linear_pair_action_domain,
    require_legal_linear_pair_action_site,
)
from spinor_mcts.rewrite.rank import complexity_rank
from spinor_mcts.rewrite.closure import (
    MAX_CLOSURE_ACTIONS_PER_TRACE,
    MAX_EXACT_SEARCH_MATERIALIZED_STATES,
    MAX_EXACT_SEARCH_RETAINED_STATES,
    ClosureResult,
    ExactSearchWorkBudgetExceeded,
    ExactSearchWorkMeter,
    reduce_until_plateau,
)
from spinor_mcts.search.environments.sparse import (
    SparseComplexity,
    SparseSimplificationEnv,
    SparseStepResult,
)
from spinor_mcts.core.snapshots import snapshot_sparse_expression


MIXED_TERM_ACTION_PLANNING_V1_VERSION = (
    "spinor-mixed-term-action-planning-foundation-v1"
)
MIXED_TERM_ACTION_PLANNING_V1_RULESET = (
    f"{SHIH_CORE_RULESET}+{LINEAR_PAIR_RULESET_VERSION}:"
    "mixed-term-action-planning-foundation-v1"
)
MIXED_TERM_ACTION_PLANNING_V1_CANDIDATE_DIGEST = (
    "spinor-mixed-term-action-candidate-domain-v1"
)

MIXED_TERM_ACTION_CANDIDATE_AUDIT_V1 = (
    "spinor-mixed-term-action-candidate-audit-v1"
)
MIXED_TERM_ACTION_WORK_AUDIT_V1 = "spinor-mixed-term-action-work-audit-v1"
MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS = "strict-complexity-v1"
MIXED_TERM_ACTION_EXPERIMENT_TERMINAL_SEMANTICS = (
    "term-decrease-with-horizon-commit-v1"
)


MixedTermActionTerminalSemantics: TypeAlias = Literal[
    "strict-complexity-v1",
    "term-decrease-with-horizon-commit-v1",
]


MixedTermAction: TypeAlias = ActionRef | LinearPairActionRef


class MixedTermActionPlanningError(RuntimeError):
    """Base error for the exact bounded mixed-action boundary."""


class MixedTermActionPlanningBudgetExceeded(MixedTermActionPlanningError):
    """Trusted descriptor, state, or exact-work budget was exhausted."""


class MixedTermActionStateTermBudgetExceeded(MixedTermActionPlanningBudgetExceeded):
    """Typed state-size observation; legacy callers retain the same message."""

    def __init__(self, *, where: str, observed: int, limit: int):
        if type(where) is not str or type(observed) is not int or type(limit) is not int:
            raise TypeError("state-term observation requires exact fields")
        if limit < 0 or observed <= limit:
            raise ValueError("state-term observation must exceed its limit")
        self.where, self.observed, self.limit = where, observed, limit
        super().__init__(f"{where} exceeds the per-state term budget")


class MixedTermActionCandidateDomainBudgetExceeded(
    MixedTermActionPlanningBudgetExceeded
):
    """The complete non-empty mixed domain does not fit its declared cap."""

    def __init__(
        self,
        *,
        reason: str,
        limit: int,
        observed_lower_bound: int,
    ) -> None:
        if type(reason) is not str or not reason:
            raise TypeError("candidate-domain budget reason must be text")
        if type(limit) is not int or limit < 0:
            raise TypeError("candidate-domain budget limit must be non-negative")
        if type(observed_lower_bound) is not int or observed_lower_bound <= limit:
            raise TypeError(
                "candidate-domain lower bound must be an integer above the limit"
            )
        self.reason = reason
        self.limit = limit
        self.observed_lower_bound = observed_lower_bound
        super().__init__(
            "complete mixed term-action candidate domain exceeds "
            f"{reason} (limit={limit}, observed_at_least={observed_lower_bound})"
        )








def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


@dataclass(frozen=True)
class MixedTermActionPlanningBudget:
    """Finite semantic, descriptor, state, pair-RHS, and work limits."""

    max_steps: int = 3
    max_candidates_per_node: int = 65_536
    max_total_candidate_descriptors: int = 262_144
    max_transition_attempts: int = 4_096
    max_candidate_cache_entries: int = 4_096
    max_state_terms: int = 4_096
    max_state_bytes: int = 16 * 1024 * 1024
    max_total_state_bytes: int = 512 * 1024 * 1024
    max_linear_pair_actions: int = 4_096
    max_linear_pair_replacement_terms: int = 256
    max_closure_rounds_per_transition: int = 127
    max_total_exact_actions: int = MAX_CLOSURE_ACTIONS_PER_TRACE
    max_total_retained_states: int = MAX_EXACT_SEARCH_RETAINED_STATES
    max_total_materialized_states: int = MAX_EXACT_SEARCH_MATERIALIZED_STATES
    terminal_semantics: MixedTermActionTerminalSemantics = (
        MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS
    )

    def __post_init__(self) -> None:
        for name in (
            "max_steps",
            "max_candidates_per_node",
            "max_total_candidate_descriptors",
            "max_transition_attempts",
            "max_candidate_cache_entries",
            "max_state_terms",
            "max_state_bytes",
            "max_total_state_bytes",
            "max_linear_pair_actions",
            "max_linear_pair_replacement_terms",
            "max_closure_rounds_per_transition",
            "max_total_exact_actions",
            "max_total_retained_states",
            "max_total_materialized_states",
        ):
            _positive_exact_int(getattr(self, name), name)
        if self.max_steps > 8:
            raise ValueError("mixed v1 max_steps exceeds its fixed bound of 8")
        if self.max_total_candidate_descriptors < self.max_candidates_per_node:
            raise ValueError(
                "total candidate descriptor cap is below the per-node cap"
            )
        if self.max_total_state_bytes < self.max_state_bytes:
            raise ValueError("total state-byte cap is below the per-state cap")
        if self.max_total_exact_actions > 1_000_000_000:
            raise ValueError("exact action cap exceeds the trusted meter maximum")
        if self.max_total_retained_states > MAX_EXACT_SEARCH_RETAINED_STATES:
            raise ValueError("retained-state cap exceeds the trusted meter maximum")
        if self.max_total_materialized_states > MAX_EXACT_SEARCH_MATERIALIZED_STATES:
            raise ValueError(
                "materialized-state cap exceeds the trusted meter maximum"
            )
        if type(self.terminal_semantics) is not str or self.terminal_semantics not in {
            MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS,
            MIXED_TERM_ACTION_EXPERIMENT_TERMINAL_SEMANTICS,
        }:
            raise ValueError("mixed planning terminal semantics differs")

    @property
    def record(self) -> dict[str, object]:
        record: dict[str, object] = {
            "version": "spinor-mixed-term-action-planning-budget-v1",
            "max_steps": self.max_steps,
            "max_candidates_per_node": self.max_candidates_per_node,
            "max_total_candidate_descriptors": self.max_total_candidate_descriptors,
            "max_transition_attempts": self.max_transition_attempts,
            "max_candidate_cache_entries": self.max_candidate_cache_entries,
            "max_state_terms": self.max_state_terms,
            "max_state_bytes": self.max_state_bytes,
            "max_total_state_bytes": self.max_total_state_bytes,
            "max_linear_pair_actions": self.max_linear_pair_actions,
            "max_linear_pair_replacement_terms": (
                self.max_linear_pair_replacement_terms
            ),
            "max_closure_rounds_per_transition": (
                self.max_closure_rounds_per_transition
            ),
            "max_total_exact_actions": self.max_total_exact_actions,
            "max_total_retained_states": self.max_total_retained_states,
            "max_total_materialized_states": self.max_total_materialized_states,
        }
        # Keep the frozen/default record and digest byte-for-byte stable.  The
        # alternative is an explicitly committed, experiment-only semantic.
        if self.terminal_semantics != MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS:
            record["terminal_semantics"] = self.terminal_semantics
        return record

    @property
    def digest(self) -> bytes:
        return hashlib.sha256(_canonical_json(self.record)).digest()




@dataclass(frozen=True)
class MixedTermActionCandidateDomainAudit:
    state: MixedTermActionStateAudit
    core_candidate_count: int
    linear_pair_candidate_count: int
    candidate_count: int
    candidate_digest: bytes
    version: str = MIXED_TERM_ACTION_CANDIDATE_AUDIT_V1

    def __post_init__(self) -> None:
        if (
            type(self.version) is not str
            or self.version != MIXED_TERM_ACTION_CANDIDATE_AUDIT_V1
        ):
            raise ValueError("mixed candidate-audit version differs")
        if type(self.state) is not MixedTermActionStateAudit:
            raise TypeError("candidate domain state audit has the wrong type")
        self.state.__post_init__()
        for name in (
            "core_candidate_count",
            "linear_pair_candidate_count",
            "candidate_count",
        ):
            _nonnegative_exact_int(getattr(self, name), name)
        if self.candidate_count != (
            self.core_candidate_count + self.linear_pair_candidate_count
        ):
            raise ValueError("mixed candidate family counts do not sum")
        _digest(self.candidate_digest, "candidate domain digest")


@dataclass(frozen=True)
class MixedTermActionWorkCounters:
    enumerated_actions: int
    retained_states: int
    materialized_states: int
    version: str = MIXED_TERM_ACTION_WORK_AUDIT_V1

    def __post_init__(self) -> None:
        if type(self.version) is not str or self.version != MIXED_TERM_ACTION_WORK_AUDIT_V1:
            raise ValueError("mixed work-audit version differs")
        for name in ("enumerated_actions", "retained_states", "materialized_states"):
            _nonnegative_exact_int(getattr(self, name), f"work counter {name}")

    def delta_from(
        self, before: "MixedTermActionWorkCounters"
    ) -> "MixedTermActionWorkCounters":
        if type(before) is not MixedTermActionWorkCounters:
            raise TypeError("work counter baseline has the wrong type")
        values = tuple(
            getattr(self, name) - getattr(before, name)
            for name in (
                "enumerated_actions",
                "retained_states",
                "materialized_states",
            )
        )
        if any(value < 0 for value in values):
            raise RuntimeError("shared exact work meter moved backwards")
        return MixedTermActionWorkCounters(*values)


TerminalReason = Literal["solved", "strict_improvement", "horizon"]


def mixed_term_action_terminal_decision(
    root: SparseComplexity,
    closed: SparseComplexity,
    *,
    solved: bool,
    horizon: bool,
    terminal_semantics: MixedTermActionTerminalSemantics,
) -> tuple[TerminalReason | None, bool]:
    """Resolve bounded transition termination without a target channel.

    The returned boolean says whether a nonterminal transition must continue
    from its closed plateau rather than its primitive raw child.  The default
    branch is the frozen behavior.  The alternative is only reachable through
    an explicit non-default planning-budget record.
    """

    if type(root) is not SparseComplexity or type(closed) is not SparseComplexity:
        raise TypeError("terminal decision complexities must have exact type")
    if type(solved) is not bool or type(horizon) is not bool:
        raise TypeError("terminal decision flags must be exact booleans")
    if type(terminal_semantics) is not str or terminal_semantics not in {
        MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS,
        MIXED_TERM_ACTION_EXPERIMENT_TERMINAL_SEMANTICS,
    }:
        raise ValueError("terminal decision semantics differs")

    strict = complexity_rank(closed) < complexity_rank(root)
    if terminal_semantics == MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS:
        if solved:
            reason: TerminalReason | None = "solved"
        elif strict:
            reason = "strict_improvement"
        elif horizon:
            reason = "horizon"
        else:
            reason = None
        return reason, reason is not None

    term_decrease = closed.terms < root.terms
    if solved:
        reason = "solved"
    elif term_decrease:
        reason = "strict_improvement"
    elif horizon:
        reason = "strict_improvement" if strict else "horizon"
    else:
        reason = None
    # An equal-term micro-improvement is a real intermediate plateau in this
    # experiment.  Continuing from the raw pre-closure child would discard it.
    return reason, bool(reason is not None or strict)


def _snapshot_action(action: object) -> MixedTermAction:
    if type(action) is ActionRef:
        action.__post_init__()
        owned: MixedTermAction = ActionRef(
            action.rule_id,
            Bracket(action.anchor.kind, action.anchor.i, action.anchor.j),
            tuple(action.params),
            bytes(action.term_id) if action.term_id is not None else None,
            action.scope,
        )
    elif type(action) is LinearPairActionRef:
        action.__post_init__()
        owned = LinearPairActionRef(
            Bracket(
                action.angle_anchor.kind,
                action.angle_anchor.i,
                action.angle_anchor.j,
            ),
            Bracket(
                action.square_anchor.kind,
                action.square_anchor.i,
                action.square_anchor.j,
            ),
            action.middle,
            bytes(action.term_id),
            action.scope,
        )
    else:
        raise TypeError(
            "mixed term action must have exact ActionRef or LinearPairActionRef type"
        )
    if owned.scope != "term" or owned.term_id is None:
        raise ValueError("mixed planning admits only term-scoped actions")
    return owned


def _action_tag(action: MixedTermAction) -> str:
    if type(action) is ActionRef:
        return "core"
    if type(action) is LinearPairActionRef:
        return "linear_pair"
    raise TypeError("mixed action has an unsupported exact type")


def _action_binding(action: object) -> tuple[str, bytes, bytes]:
    owned = _snapshot_action(action)
    fingerprint = owned.fingerprint
    if type(fingerprint) is not bytes or len(fingerprint) != 32:
        raise TypeError("mixed action fingerprint must be exact 32-byte data")
    record = owned.record
    if type(record) is not list:
        raise TypeError("mixed action record must be one exact list")
    return _action_tag(owned), bytes(fingerprint), _canonical_json(record)


def _candidate_binding(
    actions: Sequence[object],
) -> tuple[tuple[str, bytes, bytes], ...]:
    if type(actions) not in {tuple, list}:
        raise TypeError("candidate binding requires one concrete action sequence")
    binding = tuple(_action_binding(action) for action in actions)
    fingerprints = tuple(item[1] for item in binding)
    records = tuple(item[2] for item in binding)
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("mixed candidate domain contains duplicate fingerprints")
    if len(records) != len(set(records)):
        raise ValueError("mixed candidate domain contains duplicate records")
    seen_pair = False
    for tag, _, _ in binding:
        if tag == "linear_pair":
            seen_pair = True
        elif seen_pair:
            raise ValueError("mixed family blocks must place all core actions first")
    return binding


def _binding_family_counts(
    binding: tuple[tuple[str, bytes, bytes], ...]
) -> tuple[int, int]:
    if type(binding) is not tuple:
        raise TypeError("mixed candidate binding must be an exact tuple")
    core_count = sum(item[0] == "core" for item in binding)
    pair_count = sum(item[0] == "linear_pair" for item in binding)
    if core_count + pair_count != len(binding):
        raise ValueError("mixed candidate binding contains an unknown family tag")
    return core_count, pair_count


@dataclass(frozen=True)
class MixedTermActionCandidateSet:
    """Exact family-block union; within-family order comes from its provider."""

    actions: Tuple[MixedTermAction, ...]

    def __post_init__(self) -> None:
        if type(self.actions) is not tuple:
            raise TypeError("mixed candidate actions must be one exact tuple")
        expected = _candidate_binding(self.actions)
        owned = tuple(_snapshot_action(action) for action in self.actions)
        if _candidate_binding(owned) != expected:
            raise ValueError("detached mixed candidate actions differ")
        object.__setattr__(self, "actions", owned)

    @property
    def fingerprints(self) -> Tuple[bytes, ...]:
        return tuple(action.fingerprint for action in self.actions)

    def __len__(self) -> int:
        return len(self.actions)

    def __iter__(self):
        return iter(self.actions)



def _candidate_digest(actions: Sequence[object]) -> bytes:
    binding = _candidate_binding(actions)
    core_count, pair_count = _binding_family_counts(binding)
    hasher = hashlib.sha256()
    hasher.update(MIXED_TERM_ACTION_PLANNING_V1_CANDIDATE_DIGEST.encode("ascii"))
    hasher.update(b"\0")
    hasher.update(len(binding).to_bytes(8, "big", signed=False))
    hasher.update(core_count.to_bytes(8, "big", signed=False))
    hasher.update(pair_count.to_bytes(8, "big", signed=False))
    for tag, fingerprint, record in binding:
        hasher.update(tag.encode("ascii"))
        hasher.update(b"\0")
        hasher.update(fingerprint)
        hasher.update(len(record).to_bytes(8, "big", signed=False))
        hasher.update(record)
    return hasher.digest()


def mixed_term_action_candidate_binding(
    actions: Sequence[object],
) -> tuple[tuple[str, bytes, bytes], ...]:
    """Return the canonical public binding used by mixed-domain audits."""

    return tuple(
        (tag, bytes(fingerprint), bytes(record))
        for tag, fingerprint, record in _candidate_binding(actions)
    )


def mixed_term_action_candidate_digest(actions: Sequence[object]) -> bytes:
    """Return the canonical mixed candidate-domain digest."""

    return bytes(_candidate_digest(actions))


def _detached_candidate_set(
    candidates: MixedTermActionCandidateSet,
) -> MixedTermActionCandidateSet:
    if type(candidates) is not MixedTermActionCandidateSet:
        raise TypeError("candidate snapshot requires an exact mixed candidate set")
    expected = _candidate_binding(candidates.actions)
    actions = tuple(_snapshot_action(action) for action in candidates.actions)
    detached = MixedTermActionCandidateSet(actions)
    if _candidate_binding(detached.actions) != expected:
        raise ValueError("detached mixed candidate set differs")
    return detached


def _detached_closure(closure: ClosureResult) -> ClosureResult:
    if type(closure) is not ClosureResult:
        raise TypeError("closure must have exact ClosureResult type")
    checked = deepcopy(closure)
    checked.__post_init__()
    if checked != closure:
        raise ValueError("closure certificate is not already canonical")
    detached = ClosureResult(
        snapshot_sparse_expression(checked.expression),
        tuple(deepcopy(checked.rounds)),
        checked.reached_plateau,
        tuple(checked.rules),
    )
    if detached != checked:
        raise ValueError("detached closure certificate differs")
    return detached


def _detached_state_audit(
    audit: MixedTermActionStateAudit,
) -> MixedTermActionStateAudit:
    if type(audit) is not MixedTermActionStateAudit:
        raise TypeError("state-audit snapshot has the wrong exact type")
    audit.__post_init__()
    complexity = audit.complexity
    detached = MixedTermActionStateAudit(
        bytes(audit.digest),
        SparseComplexity(
            complexity.terms,
            complexity.numerator_atoms,
            complexity.denominator_atoms,
            complexity.coefficient_bits,
        ),
        audit.canonical_bytes,
        audit.version,
    )
    if detached != audit:
        raise ValueError("detached mixed state audit differs")
    return detached


def _detached_candidate_audit(
    audit: MixedTermActionCandidateDomainAudit,
) -> MixedTermActionCandidateDomainAudit:
    if type(audit) is not MixedTermActionCandidateDomainAudit:
        raise TypeError("candidate-audit snapshot has the wrong exact type")
    audit.__post_init__()
    detached = MixedTermActionCandidateDomainAudit(
        _detached_state_audit(audit.state),
        audit.core_candidate_count,
        audit.linear_pair_candidate_count,
        audit.candidate_count,
        bytes(audit.candidate_digest),
        audit.version,
    )
    if detached != audit:
        raise ValueError("detached mixed candidate audit differs")
    return detached

def _detached_work_counters(
    work: MixedTermActionWorkCounters,
) -> MixedTermActionWorkCounters:
    if type(work) is not MixedTermActionWorkCounters:
        raise TypeError("work-counter snapshot has the wrong exact type")
    work.__post_init__()
    detached = MixedTermActionWorkCounters(
        work.enumerated_actions,
        work.retained_states,
        work.materialized_states,
        work.version,
    )
    if detached != work:
        raise ValueError("detached mixed work counters differ")
    return detached


@dataclass(frozen=True)
class MixedTermActionPlanningTransitionRecord:
    """Versioned exact evidence for one mixed primitive plus core closure."""

    version: str
    step: int
    budget_digest: bytes
    root: MixedTermActionStateAudit
    source: MixedTermActionStateAudit
    candidates: MixedTermActionCandidateDomainAudit
    action: MixedTermAction
    action_tag: Literal["core", "linear_pair"]
    raw_child: MixedTermActionStateAudit
    closure: ClosureResult
    returned: MixedTermActionStateAudit
    work: MixedTermActionWorkCounters
    reward: float
    done: bool
    success: bool
    solved: bool
    truncated: bool
    terminal_reason: TerminalReason | None
    terminal_semantics: MixedTermActionTerminalSemantics = (
        MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS
    )

    def __post_init__(self) -> None:
        if (
            type(self.version) is not str
            or self.version != MIXED_TERM_ACTION_PLANNING_V1_VERSION
        ):
            raise ValueError("mixed planning transition version differs")
        _nonnegative_exact_int(self.step, "transition step")
        _digest(self.budget_digest, "transition budget digest")
        for name in ("root", "source", "raw_child", "returned"):
            audit = _detached_state_audit(getattr(self, name))
            object.__setattr__(self, name, audit)
        object.__setattr__(self, "candidates", _detached_candidate_audit(self.candidates))
        if self.candidates.state != self.source:
            raise ValueError("transition candidate domain belongs to another source")
        if type(self.action_tag) is not str:
            raise TypeError("transition action tag must be exact text")
        if self.action_tag not in {"core", "linear_pair"}:
            raise ValueError("transition action tag differs")
        owned_action = _snapshot_action(self.action)
        if self.action_tag != _action_tag(owned_action):
            raise ValueError("transition action tag/type mismatch")
        if (
            self.action_tag == "core"
            and self.candidates.core_candidate_count <= 0
        ):
            raise ValueError("core transition has an empty audited core family")
        if self.action_tag == "linear_pair" and self.candidates.linear_pair_candidate_count <= 0:
            raise ValueError("pair transition has an empty audited pair family")
        object.__setattr__(self, "action", owned_action)
        if type(self.closure) is not ClosureResult:
            raise TypeError("transition closure has the wrong exact type")
        object.__setattr__(self, "closure", _detached_closure(self.closure))
        if self.closure.rules != tuple(CORE_RULES):
            raise ValueError("transition closure rules differ from exact CORE_RULES")
        if not self.closure.reached_plateau or not self.closure.rounds:
            raise ValueError("transition closure must contain a proven plateau scan")
        if self.closure.rounds[0].before_digest != self.raw_child.digest:
            raise ValueError("transition closure starts from another raw child")
        if self.closure.expression.digest != self.closure.rounds[-1].after_digest:
            raise ValueError("transition closure endpoint digest differs")
        object.__setattr__(self, "work", _detached_work_counters(self.work))
        closure_actions = sum(item.action_count for item in self.closure.rounds)
        if self.work.enumerated_actions != (
            self.candidates.candidate_count + closure_actions
        ):
            raise ValueError("transition enumerated-action counter differs")
        if self.work.retained_states != sum(
            item.unique_support_count for item in self.closure.rounds
        ):
            raise ValueError("transition retained-state counter differs")
        if self.work.materialized_states != 1:
            raise ValueError("transition must materialize exactly one primitive child")
        if type(self.reward) is not float or not isfinite(self.reward):
            raise TypeError("transition reward must be one finite exact float")
        for name in ("done", "success", "solved", "truncated"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"transition {name} must be an exact bool")
        if self.terminal_reason is not None and type(self.terminal_reason) is not str:
            raise TypeError("transition terminal reason must be exact text or None")
        if self.terminal_reason not in {
            None,
            "solved",
            "strict_improvement",
            "horizon",
        }:
            raise ValueError("transition terminal reason differs")
        if type(self.terminal_semantics) is not str or self.terminal_semantics not in {
            MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS,
            MIXED_TERM_ACTION_EXPERIMENT_TERMINAL_SEMANTICS,
        }:
            raise ValueError("transition terminal semantics differs")
        if self.success != (self.terminal_reason in {"solved", "strict_improvement"}):
            raise ValueError("transition success/reason mismatch")
        if self.solved != (self.terminal_reason == "solved"):
            raise ValueError("transition solved/reason mismatch")
        if self.truncated != (self.terminal_reason == "horizon"):
            raise ValueError("transition truncation/reason mismatch")
        if self.done != (self.terminal_reason is not None):
            raise ValueError("transition terminal flag/reason mismatch")

        closed_audit = MixedTermActionStateAudit.of(self.closure.expression)
        closed_solved = (
            self.closure.expression.term_count <= 1
            and self.closure.expression.is_bracket_only
        )
        inferred_horizon = self.terminal_reason == "horizon" or bool(
            self.terminal_semantics
            == MIXED_TERM_ACTION_EXPERIMENT_TERMINAL_SEMANTICS
            and self.terminal_reason == "strict_improvement"
            and closed_audit.complexity.terms >= self.root.complexity.terms
        )
        expected_reason, return_closed = mixed_term_action_terminal_decision(
            self.root.complexity,
            closed_audit.complexity,
            solved=closed_solved,
            horizon=inferred_horizon,
            terminal_semantics=self.terminal_semantics,
        )
        if self.terminal_reason != expected_reason:
            raise ValueError("closure terminal reason differs from terminal semantics")
        expected_reward = 1.0 if self.success else -1.0 if self.truncated else 0.0
        if self.reward != expected_reward:
            raise ValueError("transition reward differs from terminal semantics")
        expected_returned = closed_audit if return_closed else self.raw_child
        if self.returned != expected_returned:
            raise ValueError("transition returned audit differs from terminal semantics")

    @property
    def closure_action_count(self) -> int:
        return sum(item.action_count for item in self.closure.rounds)


_MAPPING_PROXY_TYPE = type(MappingProxyType({}))
_CANDIDATE_CACHE_ENTRY_ISSUER_V1 = object()
_CACHED_DOMAIN_EXECUTION_SURFACE_V1 = (
    "spinor-mixed-cached-domain-execution-surface-v1"
)
_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE = (
    "fresh mixed candidate audit differs; core action count drifted or "
    "duplicate fingerprints: cached-domain execution surface drifted"
)


@dataclass(frozen=True)
class _CandidateCacheEntry:
    _issuer: object
    nonce: object
    canonical_bytes: bytes
    budget_digest: bytes
    candidates: MixedTermActionCandidateSet
    audit: MixedTermActionCandidateDomainAudit
    binding: Tuple[Tuple[str, bytes, bytes], ...]
    fingerprint_index: Mapping[bytes, int]
    surface_tokenizer: object
    verifier_helpers: tuple[tuple[str, object, object], ...]
    surface_tokenizer_token: tuple[object, ...]
    execution_surface: tuple[object, ...]

    def __post_init__(self) -> None:
        if self._issuer is not _CANDIDATE_CACHE_ENTRY_ISSUER_V1:
            raise ValueError("candidate cache entry was not internally issued")
        if type(self.nonce) is not object:
            raise TypeError("candidate cache nonce must have exact object type")
        if type(self.canonical_bytes) is not bytes:
            raise TypeError("candidate cache canonical payload must be bytes")
        _digest(self.budget_digest, "candidate cache budget digest")
        if type(self.candidates) is not MixedTermActionCandidateSet:
            raise TypeError("candidate cache requires an exact mixed candidate set")
        if type(self.audit) is not MixedTermActionCandidateDomainAudit:
            raise TypeError("candidate cache audit has the wrong type")
        self.audit.__post_init__()
        actions = self.candidates.actions
        if type(actions) is not tuple:
            raise TypeError("cached candidate actions must be an exact tuple")
        if len(actions) != self.audit.candidate_count:
            raise ValueError("cached candidate count differs from its audit")
        binding = _candidate_binding(actions)
        core_count, pair_count = _binding_family_counts(binding)
        if core_count != self.audit.core_candidate_count:
            raise ValueError("cached core candidate count differs from its audit")
        if pair_count != self.audit.linear_pair_candidate_count:
            raise ValueError(
                "cached linear-pair candidate count differs from its audit"
            )
        if _candidate_digest(actions) != self.audit.candidate_digest:
            raise ValueError("cached candidate digest differs from its audit")
        if type(self.binding) is not tuple:
            raise TypeError("candidate cache binding must be an exact tuple")
        if binding != self.binding:
            raise ValueError("cached candidate actions differ from private binding")
        if type(self.fingerprint_index) is not _MAPPING_PROXY_TYPE:
            raise TypeError("candidate cache fingerprint index must be immutable")
        expected_index = {row[1]: index for index, row in enumerate(binding)}
        if len(expected_index) != len(binding):
            raise ValueError("candidate cache fingerprint index is not unique")
        if dict(self.fingerprint_index) != expected_index:
            raise ValueError("candidate cache fingerprint index differs")
        if type(self.surface_tokenizer) is not FunctionType:
            raise TypeError("candidate cache surface tokenizer must be exact function")
        if type(self.verifier_helpers) is not tuple:
            raise TypeError("candidate cache verifier helpers must be exact tuple")
        if tuple(row[0] for row in self.verifier_helpers) != (
            "surface_data",
            "callable_surface",
            "class_surface",
        ):
            raise ValueError("candidate cache verifier-helper names differ")
        for _name, function, code in self.verifier_helpers:
            if type(function) is not FunctionType:
                raise TypeError("candidate cache verifier helper must be exact function")
            if function.__code__ is not code:
                raise ValueError("candidate cache verifier-helper code drifted")
        if type(self.surface_tokenizer_token) is not tuple:
            raise TypeError("candidate cache tokenizer token must be exact tuple")
        if type(self.execution_surface) is not tuple or not self.execution_surface:
            raise TypeError("candidate cache execution surface must be non-empty")
        if self.execution_surface[0] != _CACHED_DOMAIN_EXECUTION_SURFACE_V1:
            raise ValueError("candidate cache execution-surface version differs")

MIXED_TERM_ACTION_SCORING_DOMAIN_LEASE_V1 = (
    "spinor-mixed-term-action-scoring-domain-lease-v1"
)
_SCORING_DOMAIN_ISSUER_SEAL_V1 = object()
_SCORING_DOMAIN_LEASE_SEAL_V1 = object()


class MixedTermActionScoringDomainLeaseError(MixedTermActionPlanningError):
    """A scoring-domain issuer, lease, or borrowed certificate drifted."""


def _scoring_state_token_v1(
    state: SparseExpression,
) -> tuple[object, object, tuple[object, ...], bytes, bytes]:
    """Bind exact source storage plus freshly rebuilt canonical state bytes."""

    checked, fresh = _validate_sparse_expression_and_fresh_bytes(state)
    if checked is not state:
        raise RuntimeError("scoring-domain validator changed state identity")
    raw_terms = getattr(checked, "_terms", None)
    if type(raw_terms) is not tuple:
        raise TypeError("scoring-domain state terms must be one exact tuple")
    context = checked.context
    context_record = context.record()
    if type(context_record) is not list:
        raise TypeError("scoring-domain context record must be one exact list")
    if type(fresh) is not bytes:
        raise TypeError("scoring-domain canonical payload must be exact bytes")
    canonical = bytes(fresh)
    return (
        raw_terms,
        context,
        tuple(context_record),
        canonical,
        hashlib.sha256(canonical).digest(),
    )


def _same_scoring_state_token_v1(
    current: tuple[object, object, tuple[object, ...], bytes, bytes],
    expected: tuple[object, object, tuple[object, ...], bytes, bytes],
) -> bool:
    if type(current) is not tuple or type(expected) is not tuple:
        raise TypeError("scoring-domain state tokens must be exact tuples")
    if len(current) != 5 or len(expected) != 5:
        raise TypeError("scoring-domain state tokens must have five fields")
    return (
        current[0] is expected[0]
        and current[1] is expected[1]
        and current[2:] == expected[2:]
    )


class MixedTermActionScoringDomainIssuerV1:
    """Environment-owned authority for borrowing an existing cached domain."""

    __slots__ = (
        "_seal",
        "_environment",
        "_environment_nonce",
        "_budget_digest",
    )

    def __init__(
        self,
        seal: object,
        environment: object,
        environment_nonce: object,
        budget_digest: bytes,
    ) -> None:
        if seal is not _SCORING_DOMAIN_ISSUER_SEAL_V1:
            raise TypeError("scoring-domain issuer is environment-internal")
        if type(environment_nonce) is not object:
            raise TypeError("scoring-domain issuer nonce must have exact object type")
        _digest(budget_digest, "scoring-domain issuer budget digest")
        self._seal = seal
        self._environment = environment
        self._environment_nonce = environment_nonce
        self._budget_digest = bytes(budget_digest)

    def _require_live(self):
        if type(self) is not MixedTermActionScoringDomainIssuerV1:
            raise TypeError("scoring-domain issuer must have exact type")
        if self._seal is not _SCORING_DOMAIN_ISSUER_SEAL_V1:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer seal drifted"
            )
        environment = self._environment
        if type(environment) is not MixedTermActionPlanningEnvironmentV1:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer environment drifted"
            )
        if environment._scoring_domain_issuer is not self:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer is no longer active"
            )
        if (
            environment._candidate_environment_nonce
            is not self._environment_nonce
        ):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer environment nonce drifted"
            )
        if environment.budget.digest != self._budget_digest:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer budget drifted"
            )
        return environment

    @property
    def binding_token(self) -> tuple[object, ...]:
        environment = self._require_live()
        return (
            MIXED_TERM_ACTION_SCORING_DOMAIN_LEASE_V1,
            id(self),
            id(environment),
            self._environment_nonce,
            self._budget_digest,
        )

    def acquire(
        self,
        state: SparseExpression,
        candidates: tuple[MixedTermAction, ...],
        *,
        budget: MixedTermActionPlanningBudget,
        remaining_steps: int,
    ) -> "MixedTermActionScoringDomainLeaseV1":
        environment = self._require_live()
        return environment._issue_scoring_domain_lease(
            self,
            state,
            candidates,
            budget=budget,
            remaining_steps=remaining_steps,
        )

    def _validate_lease(
        self,
        lease: "MixedTermActionScoringDomainLeaseV1",
    ) -> None:
        environment = self._require_live()
        environment._validate_scoring_domain_lease(self, lease)

    def __copy__(self):
        raise TypeError("scoring-domain issuer cannot be copied")

    def __deepcopy__(self, memo):
        del memo
        raise TypeError("scoring-domain issuer cannot be deep-copied")

    def __reduce__(self):
        raise TypeError("scoring-domain issuer cannot be pickled")

    def __reduce_ex__(self, protocol):
        del protocol
        raise TypeError("scoring-domain issuer cannot be pickled")


class MixedTermActionScoringDomainLeaseV1:
    """Single-use active certificate over detached scoring inputs."""

    __slots__ = (
        "_seal",
        "_issuer",
        "_environment_nonce",
        "_entry",
        "_budget_digest",
        "_remaining_steps",
        "_source",
        "_source_token",
        "_supplied_candidates",
        "_supplied_binding",
        "_state",
        "_state_token",
        "_actions",
        "_audit",
        "_validator",
        "_validator_code",
        "_active",
        "_closed",
    )

    def __init__(
        self,
        seal: object,
        issuer: MixedTermActionScoringDomainIssuerV1,
        environment_nonce: object,
        entry: _CandidateCacheEntry,
        budget_digest: bytes,
        remaining_steps: int,
        source: SparseExpression,
        source_token: tuple[object, object, tuple[object, ...], bytes, bytes],
        supplied_candidates: tuple[MixedTermAction, ...],
        supplied_binding: tuple[tuple[str, bytes, bytes], ...],
        state: SparseExpression,
        state_token: tuple[object, object, tuple[object, ...], bytes, bytes],
        actions: tuple[MixedTermAction, ...],
        audit: MixedTermActionCandidateDomainAudit,
    ) -> None:
        if seal is not _SCORING_DOMAIN_LEASE_SEAL_V1:
            raise TypeError("scoring-domain lease is issuer-internal")
        if type(issuer) is not MixedTermActionScoringDomainIssuerV1:
            raise TypeError("scoring-domain lease issuer has the wrong exact type")
        if type(environment_nonce) is not object:
            raise TypeError("scoring-domain lease nonce must have exact object type")
        if type(entry) is not _CandidateCacheEntry:
            raise TypeError("scoring-domain lease entry has the wrong exact type")
        _digest(budget_digest, "scoring-domain lease budget digest")
        if type(remaining_steps) is not int:
            raise TypeError("scoring-domain remaining_steps must be exact")
        if type(source) is not SparseExpression or type(state) is not SparseExpression:
            raise TypeError("scoring-domain lease states must have exact type")
        if type(supplied_candidates) is not tuple or type(actions) is not tuple:
            raise TypeError("scoring-domain lease actions must be exact tuples")
        if type(supplied_binding) is not tuple:
            raise TypeError("scoring-domain supplied binding must be an exact tuple")
        if type(audit) is not MixedTermActionCandidateDomainAudit:
            raise TypeError("scoring-domain lease audit has the wrong exact type")
        validator = MixedTermActionScoringDomainIssuerV1._validate_lease
        if type(validator) is not FunctionType:
            raise TypeError("scoring-domain lease validator must be one exact function")
        self._seal = seal
        self._issuer = issuer
        self._environment_nonce = environment_nonce
        self._entry = entry
        self._budget_digest = bytes(budget_digest)
        self._remaining_steps = remaining_steps
        self._source = source
        self._source_token = source_token
        self._supplied_candidates = supplied_candidates
        self._supplied_binding = supplied_binding
        self._state = state
        self._state_token = state_token
        self._actions = actions
        self._audit = audit
        self._validator = validator
        self._validator_code = validator.__code__
        self._active = False
        self._closed = False

    def _bound_validate(self) -> None:
        validator = self._validator
        if (
            type(validator) is not FunctionType
            or validator.__code__ is not self._validator_code
            or MixedTermActionScoringDomainIssuerV1._validate_lease
            is not validator
        ):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease validator drifted"
            )
        validator(self._issuer, self)

    def _require_active(self) -> None:
        if type(self) is not MixedTermActionScoringDomainLeaseV1:
            raise TypeError("scoring-domain lease must have exact type")
        if not self._active or self._closed:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease is not active"
            )

    @property
    def state(self) -> SparseExpression:
        self._require_active()
        return self._state

    @property
    def actions(self) -> tuple[MixedTermAction, ...]:
        self._require_active()
        return self._actions

    @property
    def audit(self) -> MixedTermActionCandidateDomainAudit:
        self._require_active()
        return self._audit

    @property
    def environment_nonce(self) -> object:
        self._require_active()
        return self._environment_nonce

    def __enter__(self) -> "MixedTermActionScoringDomainLeaseV1":
        if type(self) is not MixedTermActionScoringDomainLeaseV1:
            raise TypeError("scoring-domain lease must have exact type")
        if self._active or self._closed:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease is single-use"
            )
        self._bound_validate()
        self._active = True
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        del exc_type, exc_value, traceback
        if type(self) is not MixedTermActionScoringDomainLeaseV1:
            raise TypeError("scoring-domain lease must have exact type")
        if not self._active or self._closed:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease cannot exit twice"
            )
        try:
            self._bound_validate()
        finally:
            self._active = False
            self._closed = True
        return False

    def __copy__(self):
        raise TypeError("scoring-domain lease cannot be copied")

    def __deepcopy__(self, memo):
        del memo
        raise TypeError("scoring-domain lease cannot be deep-copied")

    def __reduce__(self):
        raise TypeError("scoring-domain lease cannot be pickled")

    def __reduce_ex__(self, protocol):
        del protocol
        raise TypeError("scoring-domain lease cannot be pickled")

_SURFACE_SIMPLE_TYPES_V1 = {bool, int, float, str, bytes}


def _surface_data_token_v1(value: object) -> tuple[object, ...]:
    """Tokenize bounded metadata without invoking a user descriptor."""

    if value is None or type(value) in _SURFACE_SIMPLE_TYPES_V1:
        return ("literal", type(value).__module__, type(value).__qualname__, value)
    if type(value) is tuple:
        return ("tuple", tuple(_surface_data_token_v1(item) for item in value))
    if type(value) is frozenset:
        rows = tuple(
            sorted(
                (_surface_data_token_v1(item) for item in value),
                key=repr,
            )
        )
        return ("frozenset", rows)
    if type(value) is dict:
        rows = tuple(
            sorted(
                (
                    (_surface_data_token_v1(key), _surface_data_token_v1(item))
                    for key, item in value.items()
                ),
                key=repr,
            )
        )
        return ("dict", rows)
    if type(value) in {FunctionType, property} or callable(value):
        return ("callable", _callable_surface_token_v1(value))
    return (
        "identity",
        id(value),
        type(value).__module__,
        type(value).__qualname__,
    )


def _callable_surface_token_v1(value: object) -> tuple[object, ...]:
    """Bind Python code/default/closure identity without executing it."""

    if type(value) is property:
        return (
            "property",
            id(value),
            tuple(
                None if function is None else _callable_surface_token_v1(function)
                for function in (value.fget, value.fset, value.fdel)
            ),
        )
    if type(value) is FunctionType:
        closure = []
        for cell in value.__closure__ or ():
            try:
                content = cell.cell_contents
            except ValueError:
                closure.append(("empty", id(cell)))
            else:
                closure.append(
                    (
                        "cell",
                        id(cell),
                        id(content),
                        type(content).__module__,
                        type(content).__qualname__,
                    )
                )
        code = value.__code__
        return (
            "function",
            id(value),
            id(code),
            bytes(code.co_code),
            _surface_data_token_v1(value.__defaults__),
            _surface_data_token_v1(value.__kwdefaults__),
            tuple(closure),
        )
    if not callable(value):
        raise TypeError("cached-domain execution descriptor must be callable")
    return (
        "callable",
        id(value),
        type(value).__module__,
        type(value).__qualname__,
    )


def _class_surface_token_v1(
    owner: type,
    names: tuple[str, ...],
) -> tuple[object, ...]:
    """Bind a bounded exact class namespace without descriptor invocation."""

    if type(owner) is not type:
        raise TypeError("cached-domain class-surface owner must be exact")
    if type(names) is not tuple or not names or len(names) > 64:
        raise TypeError("cached-domain class-surface names must be bounded")
    namespace = vars(owner)
    rows = []
    for name in names:
        if type(name) is not str or not name:
            raise TypeError("cached-domain class-surface name must be text")
        if name not in namespace:
            rows.append((name, "absent"))
            continue
        value = namespace[name]
        if type(value) in {MemberDescriptorType, GetSetDescriptorType}:
            token = (
                "data-descriptor",
                id(value),
                type(value).__module__,
                type(value).__qualname__,
            )
        else:
            token = _surface_data_token_v1(value)
        rows.append((name, "present", token))
    return (
        id(owner),
        owner.__module__,
        owner.__qualname__,
        names,
        tuple(rows),
    )


def _mixed_domain_execution_surface_token_v1() -> tuple[object, ...]:
    """Bind executable aliases trusted by one cached domain certificate."""

    functions = (
        ("surface_token", _mixed_domain_execution_surface_token_v1),
        ("require_exact_domain", require_exact_bracket_context_domain),
        ("core_count", core_action_count_up_to),
        ("core_iter", iter_core_actions),
        ("pair_count", linear_pair_action_count_up_to),
        ("pair_preflight", preflight_linear_pair_action_domain),
        ("pair_iter", iter_linear_pair_actions),
        ("core_rhs_count", action_replacement_term_count),
        ("pair_selected_site", _require_selected_linear_pair_action_site_v1),
        ("pair_public_site", require_legal_linear_pair_action_site),
        ("fresh_sparse_state", _validate_sparse_expression_and_fresh_bytes),
        ("scoring_state_token", _scoring_state_token_v1),
        ("same_scoring_state_token", _same_scoring_state_token_v1),
        ("snapshot_expression", snapshot_sparse_expression),
        ("snapshot_action", _snapshot_action),
        ("action_tag", _action_tag),
        ("action_binding", _action_binding),
        ("candidate_binding", _candidate_binding),
        ("binding_counts", _binding_family_counts),
        ("candidate_digest", _candidate_digest),
        ("detach_candidates", _detached_candidate_set),
        ("detach_candidate_audit", _detached_candidate_audit),
        ("apply_core", apply_action),
        ("apply_pair", apply_linear_pair_action),
        ("sha256", hashlib.sha256),
        ("json_dumps", json.dumps),
    )
    environment_methods = tuple(
        (
            name,
            _callable_surface_token_v1(
                vars(MixedTermActionPlanningEnvironmentV1)[name]
            ),
        )
        for name in (
            "_candidate_limit",
            "_preflight_counts",
            "_enumerate_complete_domain",
            "_candidate_entry",
            "_require_existing_scoring_domain_entry",
            "_issue_scoring_domain_lease",
            "_validate_scoring_domain_lease",
            "_fresh_resolve",
            "_reserve_cached_domain_use",
            "transition",
        )
    )
    class_surfaces = (
        _class_surface_token_v1(
            ActionRef,
            ("__init__", "__post_init__", "scope", "record", "fingerprint"),
        ),
        _class_surface_token_v1(
            LinearPairActionRef,
            (
                "__init__",
                "__post_init__",
                "scope",
                "rule_id",
                "record",
                "fingerprint",
            ),
        ),
        _class_surface_token_v1(
            LinearPairBudget,
            ("__init__", "__post_init__"),
        ),
        _class_surface_token_v1(
            Bracket,
            ("__init__", "__post_init__", "record"),
        ),
        _class_surface_token_v1(
            LaurentMonomial,
            ("__init__", "__post_init__", "term_id", "record", "exponent"),
        ),
        _class_surface_token_v1(
            SparseExpression,
            ("__init__", "terms", "canonical_bytes", "digest", "term_by_id"),
        ),
        _class_surface_token_v1(
            MixedTermActionCandidateSet,
            ("__init__", "__post_init__", "fingerprints"),
        ),
        _class_surface_token_v1(
            MixedTermActionCandidateDomainAudit,
            ("__init__", "__post_init__"),
        ),
        _class_surface_token_v1(
            _CandidateCacheEntry,
            ("__init__", "__post_init__"),
        ),
        _class_surface_token_v1(
            MixedTermActionPlanningBudget,
            ("__init__", "__post_init__", "record", "digest"),
        ),
        _class_surface_token_v1(
            MixedTermActionScoringDomainIssuerV1,
            (
                "__init__",
                "_require_live",
                "binding_token",
                "acquire",
                "_validate_lease",
                "__copy__",
                "__deepcopy__",
                "__reduce__",
                "__reduce_ex__",
            ),
        ),
        _class_surface_token_v1(
            MixedTermActionScoringDomainLeaseV1,
            (
                "__init__",
                "_bound_validate",
                "_require_active",
                "state",
                "actions",
                "audit",
                "environment_nonce",
                "__enter__",
                "__exit__",
                "__copy__",
                "__deepcopy__",
                "__reduce__",
                "__reduce_ex__",
            ),
        ),
    )
    return (
        _CACHED_DOMAIN_EXECUTION_SURFACE_V1,
        id(CORE_RULES),
        tuple(CORE_RULES),
        SHIH_CORE_RULESET,
        LINEAR_PAIR_RULESET_VERSION,
        MIXED_TERM_ACTION_PLANNING_V1_CANDIDATE_DIGEST,
        tuple(
            (name, _callable_surface_token_v1(function))
            for name, function in functions
        ),
        environment_methods,
        class_surfaces,
    )

_PREPARED_ROOT_SEAL_V4 = object()


@dataclass(frozen=True)
class _PreparedPlateauRootV4:
    """Process-local capability issued after native full plateau discovery.

    This is deliberately not a JSON/checkpoint protocol. A caller-provided
    verified flag cannot construct a capability accepted by the environment.
    """
    _seal: object
    source_bytes: bytes
    source_digest: bytes
    closure: ClosureResult
    closure_signature: str
    exact_actions: int


def prepare_plateau_root_v4(root: SparseExpression) -> _PreparedPlateauRootV4:
    owned = snapshot_sparse_expression(root)
    meter = ExactSearchWorkMeter()
    proof = reduce_until_plateau(owned, rules=tuple(CORE_RULES), _work_meter=meter)
    if not proof.reached_plateau or proof.expression != owned:
        raise ValueError("prepared root must already be an exact core plateau")
    detached = _detached_closure(proof)
    return _PreparedPlateauRootV4(_PREPARED_ROOT_SEAL_V4, owned.canonical_bytes,
        owned.digest, detached, hashlib.sha256(repr(detached).encode("utf8")).hexdigest(),
        meter.enumerated_actions)


def _checked_prepared_root_v4(prepared, root, budget):
    if (type(prepared) is not _PreparedPlateauRootV4
            or prepared._seal is not _PREPARED_ROOT_SEAL_V4
            or prepared.source_bytes != root.canonical_bytes
            or prepared.source_digest != root.digest
            or prepared.closure_signature != hashlib.sha256(repr(prepared.closure).encode("utf8")).hexdigest()
            or prepared.closure.rules != tuple(CORE_RULES)
            or not prepared.closure.reached_plateau
            or prepared.closure.expression != root
            or prepared.closure.applied_action_count != 0):
        raise ValueError("prepared plateau capability binding differs")
    if (prepared.exact_actions > budget.max_total_exact_actions
            or len(prepared.closure.rounds) > budget.max_closure_rounds_per_transition):
        raise MixedTermActionPlanningBudgetExceeded("prepared plateau exceeds current admission limits")
    return _detached_closure(prepared.closure)


class MixedTermActionPlanningEnvironmentV1(SparseSimplificationEnv):
    """Complete exact union domain with lazy primitive materialization."""

    def __init__(
        self,
        root: SparseExpression,
        budget: MixedTermActionPlanningBudget = MixedTermActionPlanningBudget(),
        *, _prepared_root=None,
    ) -> None:
        if type(budget) is not MixedTermActionPlanningBudget:
            raise TypeError("budget must have exact MixedTermActionPlanningBudget type")
        checked_budget = deepcopy(budget)
        checked_budget.__post_init__()
        if checked_budget != budget:
            raise ValueError("mixed planning budget is not already canonical")
        self.budget = checked_budget
        self.bound_ruleset = (
            f"{MIXED_TERM_ACTION_PLANNING_V1_RULESET}:"
            f"budget-{checked_budget.digest.hex()}"
        )
        super().__init__(
            max_steps=checked_budget.max_steps,
            ruleset_version=self.bound_ruleset,
            include_whole_actions=False,
            step_penalty=0.0,
        )

        meter_ceiling = max(MAX_CLOSURE_ACTIONS_PER_TRACE, checked_budget.max_total_exact_actions)
        self._work_meter = ExactSearchWorkMeter(maximum_actions=meter_ceiling)
        self._action_offset = meter_ceiling - checked_budget.max_total_exact_actions
        self._retained_offset = (
            MAX_EXACT_SEARCH_RETAINED_STATES
            - checked_budget.max_total_retained_states
        )
        self._materialized_offset = (
            MAX_EXACT_SEARCH_MATERIALIZED_STATES
            - checked_budget.max_total_materialized_states
        )
        self._work_meter.enumerated_actions = self._action_offset
        self._work_meter.retained_states = self._retained_offset
        self._work_meter.materialized_states = self._materialized_offset
        self._work_meter.require_valid()

        self.total_candidate_descriptors = 0
        self.transition_attempts = 0
        self.total_state_bytes = 0
        self._state_payloads: Dict[bytes, bytes] = {}
        self._candidate_environment_nonce = object()
        self._candidate_cache: Dict[bytes, _CandidateCacheEntry] = {}
        self._scoring_domain_issuer = MixedTermActionScoringDomainIssuerV1(
            _SCORING_DOMAIN_ISSUER_SEAL_V1,
            self,
            self._candidate_environment_nonce,
            bytes(self.budget.digest),
        )
        self.transition_records: Dict[
            tuple[bytes, bytes, int], MixedTermActionPlanningTransitionRecord
        ] = {}

        owned_root = self._own_and_admit_state(root, where="mixed planning root")
        self._root_context_binding = tuple(owned_root.context.record())
        self.root = owned_root
        self.root_audit = MixedTermActionStateAudit.of(owned_root)
        try:
            root_closure = (_checked_prepared_root_v4(_prepared_root, owned_root, checked_budget)
                if _prepared_root is not None else reduce_until_plateau(
                    owned_root, rules=tuple(CORE_RULES),
                    max_rounds=checked_budget.max_closure_rounds_per_transition,
                    _work_meter=self._work_meter))
        except ExactSearchWorkBudgetExceeded as error:
            raise MixedTermActionPlanningBudgetExceeded(
                "root plateau proof exceeded the shared exact-work budget"
            ) from error
        if not root_closure.reached_plateau:
            raise MixedTermActionPlanningBudgetExceeded(
                "root plateau proof exceeded its closure-round budget"
            )
        if root_closure.expression != owned_root:
            raise ValueError("mixed planning root must be an exact core plateau")
        self.root_plateau = _detached_closure(root_closure)

    @property
    def candidate_cache_entries(self) -> int:
        return len(self._candidate_cache)

    @property
    def scoring_domain_issuer(self) -> MixedTermActionScoringDomainIssuerV1:
        issuer = self._scoring_domain_issuer
        issuer._require_live()
        return issuer

    @property
    def work_counters(self) -> MixedTermActionWorkCounters:
        self._work_meter.require_valid()
        return MixedTermActionWorkCounters(
            self._work_meter.enumerated_actions - self._action_offset,
            self._work_meter.retained_states - self._retained_offset,
            self._work_meter.materialized_states - self._materialized_offset,
        )

    def _own_and_admit_state(
        self, state: SparseExpression, *, where: str
    ) -> SparseExpression:
        if type(state) is not SparseExpression:
            raise TypeError(f"{where} must have exact SparseExpression type")
        require_exact_bracket_context_domain(state)
        raw_terms = getattr(state, "_terms", None)
        if type(raw_terms) is not tuple:
            raise TypeError(f"{where} raw terms must be one exact tuple")
        if len(raw_terms) > self.budget.max_state_terms:
            raise MixedTermActionStateTermBudgetExceeded(
                where=where, observed=len(raw_terms), limit=self.budget.max_state_terms
            )
        canonical = state.canonical_bytes
        if type(canonical) is not bytes:
            raise TypeError(f"{where} canonical payload must be exact bytes")
        if len(canonical) > self.budget.max_state_bytes:
            raise MixedTermActionPlanningBudgetExceeded(
                f"{where} exceeds the per-state byte budget"
            )
        owned = snapshot_sparse_expression(state)
        root_context = getattr(self, "_root_context_binding", None)
        if root_context is not None and tuple(owned.context.record()) != root_context:
            raise ValueError(f"{where} context differs from mixed planning root")
        digest = bytes(owned.digest)
        previous = self._state_payloads.get(digest)
        if previous is not None and previous != owned.canonical_bytes:
            raise RuntimeError("SHA-256 collision between distinct mixed states")
        if previous is None:
            if len(canonical) > (
                self.budget.max_total_state_bytes - self.total_state_bytes
            ):
                raise MixedTermActionPlanningBudgetExceeded(
                    "mixed tree exceeds its total state-byte budget"
                )
            self._state_payloads[digest] = bytes(canonical)
            self.total_state_bytes += len(canonical)
        return owned

    def is_solved(self, state: SparseExpression) -> bool:
        owned = self._own_and_admit_state(state, where="is_solved state")
        return owned.term_count <= 1 and owned.is_bracket_only

    def node_key(self, state: SparseExpression, remaining_steps: int) -> NodeKey:
        if (
            type(remaining_steps) is not int
            or not 0 <= remaining_steps <= self.max_steps
        ):
            raise ValueError("invalid mixed-planning remaining horizon")
        owned = self._own_and_admit_state(state, where="node-key state")
        return NodeKey.of(owned, remaining_steps, self.bound_ruleset)

    def _require_existing_scoring_domain_entry(
        self,
        state: SparseExpression,
    ) -> tuple[
        _CandidateCacheEntry,
        tuple[object, object, tuple[object, ...], bytes, bytes],
    ]:
        if type(state) is not SparseExpression:
            raise TypeError("scoring-domain state must have exact type")
        if type(self._candidate_cache) is not dict:
            raise TypeError("mixed candidate cache must be one exact dictionary")
        raw_digest = getattr(state, "_digest", None)
        if type(raw_digest) is not bytes or len(raw_digest) != 32:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain state must carry a pre-existing exact digest"
            )
        cached = self._candidate_cache.get(raw_digest)
        if cached is None:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease requires an existing cached domain"
            )
        if type(cached) is not _CandidateCacheEntry:
            raise TypeError("mixed candidate cache entry has the wrong exact type")
        if cached._issuer is not _CANDIDATE_CACHE_ENTRY_ISSUER_V1:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain cache entry issuer drifted"
            )
        if cached.nonce is not self._candidate_environment_nonce:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain cache entry belongs to another environment"
            )
        live_helpers = (
            ("surface_data", _surface_data_token_v1),
            ("callable_surface", _callable_surface_token_v1),
            ("class_surface", _class_surface_token_v1),
        )
        bound_helpers = cached.verifier_helpers
        if type(bound_helpers) is not tuple or len(bound_helpers) != 3:
            raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        for live, bound in zip(live_helpers, bound_helpers):
            if (
                type(bound) is not tuple
                or len(bound) != 3
                or live[0] != bound[0]
                or type(live[1]) is not FunctionType
                or live[1] is not bound[1]
                or live[1].__code__ is not bound[2]
            ):
                raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        tokenizer = cached.surface_tokenizer
        callable_tokenizer = bound_helpers[1][1]
        if (
            _mixed_domain_execution_surface_token_v1 is not tokenizer
            or callable_tokenizer(tokenizer) != cached.surface_tokenizer_token
            or tokenizer() != cached.execution_surface
        ):
            raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        cached.__post_init__()
        if cached.budget_digest != self.budget.digest:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain cache budget differs"
            )
        state_token = _scoring_state_token_v1(state)
        if state_token[4] != raw_digest:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain state digest cache differs from fresh canonical data"
            )
        if cached.canonical_bytes != state_token[3]:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain cache canonical state differs"
            )
        if cached.audit.state != MixedTermActionStateAudit.of(state):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain cache state audit differs"
            )
        return cached, state_token

    def _issue_scoring_domain_lease(
        self,
        issuer: MixedTermActionScoringDomainIssuerV1,
        state: SparseExpression,
        candidates: tuple[MixedTermAction, ...],
        *,
        budget: MixedTermActionPlanningBudget,
        remaining_steps: int,
    ) -> MixedTermActionScoringDomainLeaseV1:
        if type(issuer) is not MixedTermActionScoringDomainIssuerV1:
            raise TypeError("scoring-domain issuer has the wrong exact type")
        if issuer is not self._scoring_domain_issuer:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer belongs to another environment"
            )
        if type(budget) is not MixedTermActionPlanningBudget:
            raise TypeError("scoring-domain budget has the wrong exact type")
        budget.__post_init__()
        if budget.digest != self.budget.digest or budget.record != self.budget.record:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain adapter budget differs from its environment"
            )
        if (
            type(remaining_steps) is not int
            or not 0 <= remaining_steps <= self.max_steps
        ):
            raise ValueError("invalid scoring-domain remaining horizon")
        if type(candidates) is not tuple:
            raise TypeError("scoring-domain candidates must be one exact tuple")
        cached, source_token = self._require_existing_scoring_domain_entry(state)
        supplied_binding = _candidate_binding(candidates)
        if supplied_binding != cached.binding:
            raise MixedTermActionScoringDomainLeaseError(
                "supplied scoring candidates differ from the cached complete domain"
            )
        state_view = snapshot_sparse_expression(state)
        if state_view is state:
            raise RuntimeError("scoring-domain state snapshot retained caller storage")
        state_token = _scoring_state_token_v1(state_view)
        if state_token[0] is source_token[0] or state_token[1] is source_token[1]:
            raise RuntimeError("scoring-domain state snapshot shares caller storage")
        if state_token[2:] != source_token[2:]:
            raise RuntimeError("scoring-domain state snapshot differs from its source")
        action_view = _detached_candidate_set(cached.candidates).actions
        if action_view is candidates or action_view is cached.candidates.actions:
            raise RuntimeError("scoring-domain action snapshot retained caller storage")
        if any(
            detached is supplied or detached is cached_action
            for detached, supplied, cached_action in zip(
                action_view,
                candidates,
                cached.candidates.actions,
            )
        ):
            raise RuntimeError("scoring-domain action snapshot shares caller objects")
        if _candidate_binding(action_view) != supplied_binding:
            raise RuntimeError("scoring-domain action snapshot differs")
        audit = _detached_candidate_audit(cached.audit)
        if audit is cached.audit or audit.state != MixedTermActionStateAudit.of(state_view):
            raise RuntimeError("scoring-domain detached audit differs")
        lease = MixedTermActionScoringDomainLeaseV1(
            _SCORING_DOMAIN_LEASE_SEAL_V1,
            issuer,
            self._candidate_environment_nonce,
            cached,
            bytes(self.budget.digest),
            remaining_steps,
            state,
            source_token,
            candidates,
            supplied_binding,
            state_view,
            state_token,
            action_view,
            audit,
        )
        self._validate_scoring_domain_lease(issuer, lease)
        return lease

    def _validate_scoring_domain_lease(
        self,
        issuer: MixedTermActionScoringDomainIssuerV1,
        lease: MixedTermActionScoringDomainLeaseV1,
    ) -> None:
        if type(issuer) is not MixedTermActionScoringDomainIssuerV1:
            raise TypeError("scoring-domain issuer has the wrong exact type")
        if issuer is not self._scoring_domain_issuer:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain issuer belongs to another environment"
            )
        if type(lease) is not MixedTermActionScoringDomainLeaseV1:
            raise TypeError("scoring-domain lease has the wrong exact type")
        if lease._seal is not _SCORING_DOMAIN_LEASE_SEAL_V1:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease seal drifted"
            )
        if lease._closed:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease is permanently closed"
            )
        if type(lease._active) is not bool or type(lease._closed) is not bool:
            raise TypeError("scoring-domain lease status must be exact booleans")
        if lease._issuer is not issuer:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease issuer identity drifted"
            )
        if lease._environment_nonce is not self._candidate_environment_nonce:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease environment nonce drifted"
            )
        if lease._budget_digest != self.budget.digest:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease budget drifted"
            )
        if (
            type(lease._remaining_steps) is not int
            or not 0 <= lease._remaining_steps <= self.max_steps
        ):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain lease horizon drifted"
            )
        cached, source_token = self._require_existing_scoring_domain_entry(
            lease._source
        )
        if cached is not lease._entry:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain cache entry identity drifted"
            )
        if not _same_scoring_state_token_v1(source_token, lease._source_token):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain source storage or canonical data drifted"
            )
        supplied_binding = _candidate_binding(lease._supplied_candidates)
        if (
            supplied_binding != lease._supplied_binding
            or supplied_binding != cached.binding
        ):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain supplied complete binding drifted"
            )
        state_token = _scoring_state_token_v1(lease._state)
        if not _same_scoring_state_token_v1(state_token, lease._state_token):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain detached state storage or canonical data drifted"
            )
        if state_token[2:] != source_token[2:]:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain detached state differs from its source"
            )
        if lease._state is lease._source:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain detached state aliases its source"
            )
        action_binding = _candidate_binding(lease._actions)
        if action_binding != cached.binding:
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain detached action binding drifted"
            )
        if (
            lease._actions is lease._supplied_candidates
            or lease._actions is cached.candidates.actions
        ):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain detached actions alias source storage"
            )
        lease._audit.__post_init__()
        if (
            lease._audit is cached.audit
            or lease._audit != cached.audit
            or lease._audit.state != MixedTermActionStateAudit.of(lease._state)
        ):
            raise MixedTermActionScoringDomainLeaseError(
                "scoring-domain detached audit drifted"
            )

    def _candidate_limit(self) -> tuple[int, str]:
        global_remaining = (
            self.budget.max_total_candidate_descriptors
            - self.total_candidate_descriptors
        )
        if global_remaining < 0:
            raise RuntimeError("candidate descriptor counter exceeds its budget")
        limits = (
            (self.budget.max_candidates_per_node, "per-node descriptor cap"),
            (global_remaining, "global descriptor cap"),
            (self._work_meter.remaining_actions, "shared exact-action cap"),
        )
        limit = min(value for value, _ in limits)
        reason = "+".join(name for value, name in limits if value == limit)
        return limit, reason

    def _preflight_counts(
        self, state: SparseExpression, *, limit: int, reason: str
    ) -> tuple[int, int]:
        core_count = core_action_count_up_to(
            state,
            limit=limit,
            rules=tuple(CORE_RULES),
            include_whole=False,
        )
        if core_count > limit:
            raise MixedTermActionCandidateDomainBudgetExceeded(
                reason=reason,
                limit=limit,
                observed_lower_bound=core_count,
            )
        remaining = limit - core_count
        pair_limit = min(remaining, self.budget.max_linear_pair_actions)
        pair_count = linear_pair_action_count_up_to(state, limit=pair_limit)
        if pair_count > pair_limit:
            if pair_limit == remaining:
                raise MixedTermActionCandidateDomainBudgetExceeded(
                    reason=reason,
                    limit=limit,
                    observed_lower_bound=core_count + pair_count,
                )
            raise MixedTermActionCandidateDomainBudgetExceeded(
                reason="linear-pair descriptor cap",
                limit=self.budget.max_linear_pair_actions,
                observed_lower_bound=pair_count,
            )
        if pair_count:
            pair_budget = LinearPairBudget(
                max_actions=self.budget.max_linear_pair_actions,
                max_replacement_terms=self.budget.max_linear_pair_replacement_terms,
            )
            try:
                exact_pair_count = preflight_linear_pair_action_domain(
                    state,
                    budget=pair_budget,
                )
            except LinearPairBudgetExceeded as error:
                raise MixedTermActionPlanningBudgetExceeded(
                    "complete linear-pair replacement domain exceeds its budget"
                ) from error
            if exact_pair_count != pair_count:
                raise RuntimeError(
                    "linear-pair bounded and complete preflight counts differ"
                )
        return core_count, pair_count

    def _enumerate_complete_domain(
        self, state: SparseExpression, *, where: str
    ) -> tuple[MixedTermActionCandidateSet, MixedTermActionCandidateDomainAudit]:
        # Authenticate the complete immutable state once at this boundary, then
        # retain the exact tuple object and its canonical commitments.  Action
        # streams below remain public/audited enumerators, but per-action site
        # checks must resolve through this one local index rather than crossing
        # the O(terms) SparseExpression validation boundary again.
        checked_state = require_exact_bracket_context_domain(state)
        if checked_state is not state:
            raise RuntimeError("complete-domain validation replaced the state")
        frozen_terms = getattr(state, "_terms", None)
        if type(frozen_terms) is not tuple or state.terms is not frozen_terms:
            raise TypeError("complete-domain state terms must be one exact tuple")
        frozen_canonical = state.canonical_bytes
        frozen_digest = state.digest
        if type(frozen_canonical) is not bytes:
            raise TypeError("complete-domain canonical payload must be exact bytes")
        if type(frozen_digest) is not bytes or len(frozen_digest) != 32:
            raise TypeError("complete-domain digest must be exact SHA-256 bytes")
        if hashlib.sha256(frozen_canonical).digest() != frozen_digest:
            raise ValueError("complete-domain canonical payload and digest differ")

        term_index: dict[bytes, LaurentMonomial] = {}
        for selected in frozen_terms:
            if type(selected) is not LaurentMonomial:
                raise TypeError(
                    "complete-domain terms must have exact LaurentMonomial type"
                )
            term_id = selected.term_id
            if type(term_id) is not bytes or len(term_id) != 32:
                raise TypeError("complete-domain term id must be exact SHA-256 bytes")
            if term_id in term_index:
                raise RuntimeError(
                    "duplicate or colliding term id in complete-domain state"
                )
            term_index[term_id] = selected

        limit, reason = self._candidate_limit()
        core_count, pair_count = self._preflight_counts(
            state, limit=limit, reason=reason
        )
        predicted = core_count + pair_count

        self.total_candidate_descriptors += predicted
        self._work_meter.charge_actions(predicted, f"{where} candidate enumeration")
        core_actions = tuple(
            _snapshot_action(action)
            for action in iter_core_actions(
                state,
                rules=tuple(CORE_RULES),
                include_whole=False,
            )
        )
        if len(core_actions) != core_count:
            raise RuntimeError("core action count drifted during mixed enumeration")
        if pair_count:
            pair_budget = LinearPairBudget(
                max_actions=self.budget.max_linear_pair_actions,
                max_replacement_terms=self.budget.max_linear_pair_replacement_terms,
            )
            pair_actions = tuple(
                _snapshot_action(action)
                for action in iter_linear_pair_actions(state, budget=pair_budget)
            )
        else:
            pair_actions = ()
        if len(pair_actions) != pair_count:
            raise RuntimeError("linear-pair count drifted during mixed enumeration")
        if any(type(action) is not ActionRef for action in core_actions):
            raise RuntimeError("core stream yielded a non-core exact action")
        if any(type(action) is not LinearPairActionRef for action in pair_actions):
            raise RuntimeError("linear-pair stream yielded a non-pair exact action")
        for action in core_actions:
            action_replacement_term_count(
                state.context,
                action.rule_id,
                action.anchor,
                action.params,
            )
            selected = term_index.get(action.term_id)
            if selected is None:
                raise ValueError("core candidate stream yielded a stale term site")
            if selected.term_id != action.term_id:
                raise ValueError("core candidate stream yielded a mismatched term site")
            if selected.exponent(action.anchor) <= 0:
                raise ValueError(
                    "core candidate stream yielded an absent anchor site"
                )
        for action in pair_actions:
            selected = term_index.get(action.term_id)
            if selected is None:
                raise ValueError("linear-pair action site is stale")
            _require_selected_linear_pair_action_site_v1(
                state,
                action,
                selected,
            )


        actions = core_actions + pair_actions
        binding = _candidate_binding(actions)
        candidates = MixedTermActionCandidateSet(actions)
        if _candidate_binding(candidates.actions) != binding:
            raise RuntimeError("mixed candidate set changed ordering or records")
        audit = MixedTermActionCandidateDomainAudit(
            MixedTermActionStateAudit.of(state),
            core_count,
            pair_count,
            predicted,
            _candidate_digest(actions),
        )

        # Re-attest the complete state after every potentially hostile iterator,
        # record/fingerprint method, and audit constructor has returned.  A
        # reflectively replaced tuple is rejected even when it encodes equal
        # mathematics, while in-place field/cache drift is caught by the exact
        # validator and the canonical commitments.
        final_state = require_exact_bracket_context_domain(state)
        if final_state is not state:
            raise RuntimeError("complete-domain exit validation replaced the state")
        if getattr(state, "_terms", None) is not frozen_terms:
            raise RuntimeError("complete-domain state term tuple drifted")
        if state.terms is not frozen_terms:
            raise RuntimeError("complete-domain state terms identity drifted")
        final_canonical = state.canonical_bytes
        final_digest = state.digest
        if type(final_canonical) is not bytes or final_canonical != frozen_canonical:
            raise RuntimeError("complete-domain state canonical payload drifted")
        if (
            type(final_digest) is not bytes
            or len(final_digest) != 32
            or final_digest != frozen_digest
            or hashlib.sha256(final_canonical).digest() != final_digest
        ):
            raise RuntimeError("complete-domain state digest drifted")
        return candidates, audit

    def _candidate_entry(self, state: SparseExpression) -> _CandidateCacheEntry:
        digest = bytes(state.digest)
        cached = self._candidate_cache.get(digest)
        live_helpers = (
            ("surface_data", _surface_data_token_v1),
            ("callable_surface", _callable_surface_token_v1),
            ("class_surface", _class_surface_token_v1),
        )
        if cached is not None:
            if type(cached) is not _CandidateCacheEntry:
                raise TypeError("mixed candidate cache entry has the wrong exact type")
            if cached.nonce is not self._candidate_environment_nonce:
                raise RuntimeError("mixed candidate cache belongs to another environment")
            bound_helpers = cached.verifier_helpers
            if type(bound_helpers) is not tuple or len(bound_helpers) != 3:
                raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
            for live, bound in zip(live_helpers, bound_helpers):
                if (
                    type(bound) is not tuple
                    or len(bound) != 3
                    or live[0] != bound[0]
                    or type(live[1]) is not FunctionType
                    or live[1] is not bound[1]
                    or live[1].__code__ is not bound[2]
                ):
                    raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
            tokenizer = cached.surface_tokenizer
            callable_tokenizer = bound_helpers[1][1]
            if (
                _mixed_domain_execution_surface_token_v1 is not tokenizer
                or callable_tokenizer(tokenizer) != cached.surface_tokenizer_token
                or tokenizer() != cached.execution_surface
            ):
                raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
            cached.__post_init__()
            if cached.budget_digest != self.budget.digest:
                raise RuntimeError("mixed candidate cache budget differs")
            if cached.canonical_bytes != state.canonical_bytes:
                raise RuntimeError("mixed candidate cache digest collision")
            if cached.audit.state != MixedTermActionStateAudit.of(state):
                raise RuntimeError("mixed candidate cache state audit differs")
            return cached
        if len(self._candidate_cache) >= self.budget.max_candidate_cache_entries:
            raise MixedTermActionPlanningBudgetExceeded(
                "candidate cache entry budget exceeded before enumeration"
            )

        verifier_helpers = tuple(
            (name, function, function.__code__) for name, function in live_helpers
        )
        tokenizer = _mixed_domain_execution_surface_token_v1
        callable_tokenizer = verifier_helpers[1][1]
        tokenizer_token = callable_tokenizer(tokenizer)
        execution_surface = tokenizer()
        candidates, audit = self._enumerate_complete_domain(
            state, where="cached complete mixed domain"
        )
        current_helpers = (
            _surface_data_token_v1,
            _callable_surface_token_v1,
            _class_surface_token_v1,
        )
        if any(
            current is not row[1] or current.__code__ is not row[2]
            for current, row in zip(current_helpers, verifier_helpers)
        ):
            raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        if (
            _mixed_domain_execution_surface_token_v1 is not tokenizer
            or callable_tokenizer(tokenizer) != tokenizer_token
            or tokenizer() != execution_surface
        ):
            raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        binding = _candidate_binding(candidates.actions)
        fingerprint_index = MappingProxyType(
            {row[1]: index for index, row in enumerate(binding)}
        )
        entry = _CandidateCacheEntry(
            _CANDIDATE_CACHE_ENTRY_ISSUER_V1,
            self._candidate_environment_nonce,
            bytes(state.canonical_bytes),
            bytes(self.budget.digest),
            candidates,
            audit,
            binding,
            fingerprint_index,
            tokenizer,
            verifier_helpers,
            tokenizer_token,
            execution_surface,
        )
        current_helpers = (
            _surface_data_token_v1,
            _callable_surface_token_v1,
            _class_surface_token_v1,
        )
        if any(
            current is not row[1] or current.__code__ is not row[2]
            for current, row in zip(current_helpers, verifier_helpers)
        ) or tokenizer() != execution_surface:
            raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        self._candidate_cache[digest] = entry
        return entry

    def candidates(
        self,
        state: SparseExpression,
        *,
        term_ids: Iterable[bytes] | None = None,
    ) -> MixedTermActionCandidateSet:
        if term_ids is not None:
            raise ValueError("mixed v1 always exposes the complete state domain")
        owned = self._own_and_admit_state(state, where="candidate state")
        if owned.term_count <= 1 and owned.is_bracket_only:
            return MixedTermActionCandidateSet(())
        return _detached_candidate_set(self._candidate_entry(owned).candidates)

    def candidate_audit(
        self, state: SparseExpression
    ) -> MixedTermActionCandidateDomainAudit:
        owned = self._own_and_admit_state(state, where="candidate-audit state")
        if owned.term_count <= 1 and owned.is_bracket_only:
            return MixedTermActionCandidateDomainAudit(
                MixedTermActionStateAudit.of(owned),
                0,
                0,
                0,
                mixed_term_action_candidate_digest(()),
            )
        return _detached_candidate_audit(self._candidate_entry(owned).audit)

    def _reserve_cached_domain_use(
        self,
        cached: _CandidateCacheEntry,
        *,
        where: str,
    ) -> None:
        """Charge the old fresh-enumeration budget without rebuilding descriptors."""

        if type(cached) is not _CandidateCacheEntry:
            raise TypeError("cached-domain reservation requires an exact cache entry")
        if type(where) is not str or not where:
            raise TypeError("cached-domain reservation label must be non-empty text")
        limit, reason = self._candidate_limit()
        core_count = cached.audit.core_candidate_count
        pair_count = cached.audit.linear_pair_candidate_count
        if core_count > limit:
            raise MixedTermActionCandidateDomainBudgetExceeded(
                reason=reason,
                limit=limit,
                observed_lower_bound=limit + 1,
            )
        remaining = limit - core_count
        pair_limit = min(remaining, self.budget.max_linear_pair_actions)
        if pair_count > pair_limit:
            if pair_limit == remaining:
                raise MixedTermActionCandidateDomainBudgetExceeded(
                    reason=reason,
                    limit=limit,
                    observed_lower_bound=limit + 1,
                )
            raise MixedTermActionCandidateDomainBudgetExceeded(
                reason="linear-pair descriptor cap",
                limit=self.budget.max_linear_pair_actions,
                observed_lower_bound=pair_limit + 1,
            )
        predicted = core_count + pair_count
        if predicted != cached.audit.candidate_count:
            raise RuntimeError("cached-domain family counts do not sum")
        self.total_candidate_descriptors += predicted
        self._work_meter.charge_actions(
            predicted,
            f"{where} candidate enumeration",
        )

    def _fresh_resolve(
        self,
        state: SparseExpression,
        action: object,
        *,
        _cached_entry: _CandidateCacheEntry | None = None,
        _requested_action: MixedTermAction | None = None,
    ) -> tuple[MixedTermAction, MixedTermActionCandidateDomainAudit]:
        if _cached_entry is None:
            cached = self._candidate_entry(state)
        else:
            cached = _cached_entry
            if type(cached) is not _CandidateCacheEntry:
                raise TypeError("prevalidated cache entry has the wrong exact type")
            if cached.nonce is not self._candidate_environment_nonce:
                raise RuntimeError("prevalidated cache entry belongs to another environment")
            if self._candidate_cache.get(bytes(state.digest)) is not cached:
                raise RuntimeError("prevalidated cache entry is not active for this state")
            if (
                cached.canonical_bytes != state.canonical_bytes
                or cached.audit.state != MixedTermActionStateAudit.of(state)
            ):
                raise RuntimeError("prevalidated cache entry differs from its state")
        if _requested_action is None:
            requested = _snapshot_action(action)
        else:
            if action is not _requested_action:
                raise RuntimeError("prevalidated action identity differs")
            if type(_requested_action) not in {ActionRef, LinearPairActionRef}:
                raise TypeError("prevalidated action has the wrong exact type")
            requested = _requested_action
        self._reserve_cached_domain_use(
            cached,
            where="fresh mixed transition domain",
        )
        requested_binding = _action_binding(requested)
        index = cached.fingerprint_index.get(requested_binding[1])
        if index is None:
            raise ValueError("selected action is absent from the fresh complete domain")
        if type(index) is not int or not 0 <= index < len(cached.binding):
            raise RuntimeError("cached-domain fingerprint index is invalid")
        candidate = cached.candidates.actions[index]
        candidate_binding = cached.binding[index]
        live_candidate_binding = _action_binding(candidate)
        if (
            type(candidate) is not type(requested)
            or candidate_binding[0] != requested_binding[0]
            or candidate_binding[1] != requested_binding[1]
            or candidate_binding[2] != requested_binding[2]
            or live_candidate_binding != candidate_binding
        ):
            raise ValueError("selected action is absent from the fresh complete domain")
        return (
            _snapshot_action(candidate),
            _detached_candidate_audit(cached.audit),
        )

    def transition(
        self,
        state: SparseExpression,
        action: MixedTermAction,
        *,
        step: int = 0,
    ) -> SparseStepResult:
        if type(step) is not int or not 0 <= step < self.max_steps:
            raise ValueError("invalid mixed-planning step")
        if type(self._candidate_cache) is not dict:
            raise TypeError("mixed candidate cache must be one exact dictionary")
        surface_guard = next(iter(self._candidate_cache.values()), None)
        if surface_guard is not None:
            if type(surface_guard) is not _CandidateCacheEntry:
                raise TypeError("mixed candidate cache entry has the wrong exact type")
            if surface_guard._issuer is not _CANDIDATE_CACHE_ENTRY_ISSUER_V1:
                raise RuntimeError("mixed candidate cache entry was not issued here")
            if surface_guard.nonce is not self._candidate_environment_nonce:
                raise RuntimeError("mixed candidate cache belongs to another environment")
            live_helpers = (
                ("surface_data", _surface_data_token_v1),
                ("callable_surface", _callable_surface_token_v1),
                ("class_surface", _class_surface_token_v1),
            )
            bound_helpers = surface_guard.verifier_helpers
            if type(bound_helpers) is not tuple or len(bound_helpers) != 3:
                raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
            for live, bound in zip(live_helpers, bound_helpers):
                if (
                    type(bound) is not tuple
                    or len(bound) != 3
                    or live[0] != bound[0]
                    or type(live[1]) is not FunctionType
                    or live[1] is not bound[1]
                    or live[1].__code__ is not bound[2]
                ):
                    raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
            tokenizer = surface_guard.surface_tokenizer
            callable_tokenizer = bound_helpers[1][1]
            if (
                _mixed_domain_execution_surface_token_v1 is not tokenizer
                or callable_tokenizer(tokenizer)
                != surface_guard.surface_tokenizer_token
                or tokenizer() != surface_guard.execution_surface
            ):
                raise RuntimeError(_CACHED_DOMAIN_SURFACE_DRIFT_MESSAGE)
        requested = _snapshot_action(action)
        if self.transition_attempts >= self.budget.max_transition_attempts:
            raise MixedTermActionPlanningBudgetExceeded(
                "transition-attempt budget exceeded before candidate resolution"
            )
        self.transition_attempts += 1
        owned = self._own_and_admit_state(state, where="transition source")
        cached = self._candidate_entry(owned)
        work_before = self.work_counters
        try:
            resolved, domain = self._fresh_resolve(
                owned,
                requested,
                _cached_entry=cached,
                _requested_action=requested,
            )
            self._work_meter.charge_materialized(1, "mixed primitive child")
            if type(resolved) is ActionRef:
                raw = apply_action(owned, resolved)
            elif type(resolved) is LinearPairActionRef:
                raw = apply_linear_pair_action(
                    owned,
                    resolved,
                    budget=LinearPairBudget(
                        max_actions=self.budget.max_linear_pair_actions,
                        max_replacement_terms=(
                            self.budget.max_linear_pair_replacement_terms
                        ),
                    ),
                )
            else:  # pragma: no cover - guarded by _snapshot_action
                raise TypeError("resolved mixed action has an unsupported type")
            raw = self._own_and_admit_state(raw, where="raw transition child")
            # Linear-pair actions are deliberately not admitted to closure.
            closure = reduce_until_plateau(
                raw,
                rules=tuple(CORE_RULES),
                max_rounds=self.budget.max_closure_rounds_per_transition,
                _work_meter=self._work_meter,
            )
        except ExactSearchWorkBudgetExceeded as error:
            raise MixedTermActionPlanningBudgetExceeded(
                "transition exceeded the shared exact-search work budget"
            ) from error
        if not closure.reached_plateau:
            raise MixedTermActionPlanningBudgetExceeded(
                "transition closure exceeded its reduction-round budget"
            )
        closure = _detached_closure(closure)
        closed = self._own_and_admit_state(
            closure.expression, where="closed transition child"
        )
        solved = closed.term_count <= 1 and closed.is_bracket_only
        horizon = step + 1 >= self.max_steps
        reason, return_closed = mixed_term_action_terminal_decision(
            self.root_audit.complexity,
            SparseComplexity.of(closed),
            solved=solved,
            horizon=horizon,
            terminal_semantics=self.budget.terminal_semantics,
        )
        done = reason is not None
        success = reason in {"solved", "strict_improvement"}
        truncated = reason == "horizon"
        returned = closed if return_closed else raw
        reward = 1.0 if success else -1.0 if truncated else 0.0
        work_after = self.work_counters
        record = MixedTermActionPlanningTransitionRecord(
            version=MIXED_TERM_ACTION_PLANNING_V1_VERSION,
            step=step,
            budget_digest=bytes(self.budget.digest),
            root=self.root_audit,
            source=MixedTermActionStateAudit.of(owned),
            candidates=domain,
            action=_snapshot_action(resolved),
            action_tag=_action_tag(resolved),
            raw_child=MixedTermActionStateAudit.of(raw),
            closure=closure,
            returned=MixedTermActionStateAudit.of(returned),
            work=work_after.delta_from(work_before),
            reward=float(reward),
            done=done,
            success=success,
            solved=solved,
            truncated=truncated,
            terminal_reason=reason,
            terminal_semantics=self.budget.terminal_semantics,
        )
        key = (owned.digest, resolved.fingerprint, step)
        previous = self.transition_records.get(key)
        if previous is not None and previous != record:
            raise RuntimeError("non-deterministic mixed exact transition")
        self.transition_records[key] = record
        return SparseStepResult(
            snapshot_sparse_expression(returned),
            float(reward),
            done,
            success,
            truncated,
        )


def _state_matches(
    state: SparseExpression, audit: MixedTermActionStateAudit
) -> bool:
    if type(audit) is not MixedTermActionStateAudit:
        raise TypeError("state-match audit has the wrong exact type")
    audit.__post_init__()
    owned = snapshot_sparse_expression(state)
    return (
        owned.digest == audit.digest
        and SparseComplexity.of(owned) == audit.complexity
        and len(owned.canonical_bytes) == audit.canonical_bytes
    )


def replay_mixed_term_action_planning_transition(
    root: SparseExpression,
    source: SparseExpression,
    record: MixedTermActionPlanningTransitionRecord,
    budget: MixedTermActionPlanningBudget,
) -> SparseExpression:
    """Fresh model-free replay of one exact mixed-action transition."""

    if type(record) is not MixedTermActionPlanningTransitionRecord:
        raise TypeError("replay record has the wrong exact type")
    checked_record = deepcopy(record)
    checked_record.__post_init__()
    if checked_record != record:
        raise ValueError("mixed transition certificate is not already canonical")
    record = checked_record
    if type(budget) is not MixedTermActionPlanningBudget:
        raise TypeError("replay budget has the wrong exact type")
    checked_budget = deepcopy(budget)
    checked_budget.__post_init__()
    if checked_budget != budget:
        raise ValueError("replay budget is not already canonical")
    budget = checked_budget
    if record.budget_digest != budget.digest:
        raise ValueError("replay budget digest differs")
    if not _state_matches(root, record.root):
        raise ValueError("replay root audit differs")
    if not _state_matches(source, record.source):
        raise ValueError("replay source audit differs")
    environment = MixedTermActionPlanningEnvironmentV1(root, budget)
    result = environment.transition(source, record.action, step=record.step)
    fresh = environment.transition_records[
        (record.source.digest, record.action.fingerprint, record.step)
    ]
    if fresh != record:
        raise ValueError("fresh model-free mixed transition evidence differs")
    if not _state_matches(result.state, record.returned):
        raise ValueError("replay returned-state audit differs")
    return snapshot_sparse_expression(result.state)


__all__ = [
    "MIXED_TERM_ACTION_PLANNING_V1_VERSION",
    "MIXED_TERM_ACTION_PLANNING_V1_RULESET",
    "MIXED_TERM_ACTION_PLANNING_V1_CANDIDATE_DIGEST",
    "MIXED_TERM_ACTION_STATE_AUDIT_V1",
    "MIXED_TERM_ACTION_CANDIDATE_AUDIT_V1",
    "MIXED_TERM_ACTION_WORK_AUDIT_V1",
    "MIXED_TERM_ACTION_DEFAULT_TERMINAL_SEMANTICS",
    "MIXED_TERM_ACTION_EXPERIMENT_TERMINAL_SEMANTICS",
    "MIXED_TERM_ACTION_SCORING_DOMAIN_LEASE_V1",
    "MixedTermActionScoringDomainLeaseError",
    "MixedTermActionScoringDomainIssuerV1",
    "MixedTermActionScoringDomainLeaseV1",
    "MixedTermAction",
    "MixedTermActionTerminalSemantics",
    "MixedTermActionPlanningError",
    "MixedTermActionPlanningBudgetExceeded",
    "MixedTermActionCandidateDomainBudgetExceeded",
    "MixedTermActionPlanningBudget",
    "MixedTermActionCandidateSet",
    "MixedTermActionStateAudit",
    "MixedTermActionCandidateDomainAudit",
    "MixedTermActionWorkCounters",
    "MixedTermActionPlanningTransitionRecord",
    "MixedTermActionPlanningEnvironmentV1",
    "mixed_term_action_candidate_binding",
    "mixed_term_action_candidate_digest",
    "mixed_term_action_terminal_decision",
    "replay_mixed_term_action_planning_transition",
]
