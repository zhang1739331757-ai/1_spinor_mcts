"""Pure-Python hash PUCT with lazy exact successor construction."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import inspect
from math import ceil, fsum, isfinite, sqrt
from typing import Dict, Iterable, Tuple

from ...core.algebra import Bracket
from ...core.ir import SparseExpression
from ...core.rational.ir import RationalExpression
from ...core.factor_search import FactorState, FactorTransition
from ...core.physical_search import FactorState as PhysicalState, FactorTransition as PhysicalTransition
from ...core.snapshots import snapshot_sparse_expression
from ...rewrite.identities import ActionRef
from ..environments.sparse import (
    SearchResourceExhausted,
    SparseStepResult,
    TERMINATION_CYCLE,
    TERMINATION_HORIZON,
    TERMINATION_NO_ACTIONS,
    TERMINATION_RESOURCE,
    TERMINATION_SOLVED,
)
from ..protocols import PolicyValueProvider, SearchAction, SearchEnvironment
from ...rewrite.rational.engine import RationalTransition
from .root_admission import RootAdmission


SPARSE_MCTS_ALGORITHM_VERSION = "sparse-hash-puct-progressive-widening-v2"


def _fingerprint(action: SearchAction) -> bytes:
    try:
        value = action.fingerprint
    except Exception as error:
        raise TypeError("MCTS action must expose a fingerprint") from error
    if type(value) is not bytes or len(value) != 32:
        raise TypeError("MCTS action fingerprint must be exact 32-byte data")
    return value


def _action_signature(action: SearchAction) -> tuple[bytes, object]:
    fingerprint = _fingerprint(action)
    try:
        record = deepcopy(action.record)
    except Exception as error:
        raise TypeError("MCTS action record must support a detached copy") from error
    return fingerprint, record


def _snapshot_action(action: SearchAction) -> SearchAction:
    if type(action) is ActionRef:
        owned: SearchAction = ActionRef(
            action.rule_id,
            Bracket(action.anchor.kind, action.anchor.i, action.anchor.j),
            tuple(action.params),
            None if action.term_id is None else bytes(action.term_id),
            action.scope,
        )
    else:
        try:
            owned = deepcopy(action)
        except Exception as error:
            raise TypeError("MCTS action must support a detached copy") from error
    if owned is action and type(action) is not ActionRef:
        raise ValueError("MCTS action snapshot shares caller storage")
    if _action_signature(owned) != _action_signature(action):
        raise ValueError("MCTS action snapshot differs")
    return owned


def _snapshot_actions(actions: Iterable[SearchAction]) -> Tuple[SearchAction, ...]:
    return tuple(_snapshot_action(action) for action in actions)


def _digest_set(values: Iterable[bytes], name: str) -> frozenset[bytes]:
    if isinstance(values, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be an iterable of 32-byte digests")
    result = tuple(values)
    if any(type(value) is not bytes for value in result):
        raise TypeError(f"{name} entries must have exact type bytes")
    if any(len(value) != 32 for value in result):
        raise ValueError(f"{name} entries must contain 32 bytes")
    return frozenset(result)


class StateArena:
    """Intern canonical states while returning only detached snapshots."""

    def __init__(self, snapshotter=snapshot_sparse_expression) -> None:
        if not callable(snapshotter):
            raise TypeError("arena snapshotter must be callable")
        self._snapshotter = snapshotter
        self._states: Dict[bytes, SparseExpression] = {}

    def put(self, state: SparseExpression) -> bytes:
        owned = self._snapshotter(state)
        if owned is state:
            raise ValueError("arena snapshotter returned shared storage")
        digest = owned.digest
        previous = self._states.get(digest)
        if previous is not None and previous.canonical_bytes != owned.canonical_bytes:
            raise RuntimeError("SHA-256 collision between distinct canonical states")
        if previous is None:
            self._states[digest] = owned
        return digest

    def get(self, digest: bytes) -> SparseExpression:
        if type(digest) is not bytes or len(digest) != 32:
            raise TypeError("arena digest must be exact 32-byte data")
        return self._snapshotter(self._states[digest])

    def __len__(self) -> int:
        return len(self._states)


@dataclass(frozen=True)
class MCTSLimits:
    """Finite resource limits for one retained MCTS tree."""

    maximum_nodes: int = 100_000
    maximum_candidate_descriptors: int = 1_000_000
    maximum_materialized_states: int = 100_000

    def __post_init__(self) -> None:
        for name in (
            "maximum_nodes",
            "maximum_candidate_descriptors",
            "maximum_materialized_states",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise TypeError(f"{name} must be a positive exact integer")


@dataclass
class SparseEdge:
    action: SearchAction
    prior: float
    alias_priors: Dict[bytes, float]
    alias_actions: Dict[bytes, SearchAction]
    visits: int = 0
    value_sum: float = 0.0
    child_expression_digest: bytes | None = None
    reward: float | None = None
    done: bool | None = None
    success: bool | None = None
    truncated: bool | None = None

    @classmethod
    def from_action(cls, action: SearchAction, prior: float) -> "SparseEdge":
        owned = _snapshot_action(action)
        fingerprint = _fingerprint(owned)
        return cls(owned, prior, {fingerprint: prior}, {fingerprint: owned})

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    @property
    def materialized(self) -> bool:
        return self.child_expression_digest is not None


@dataclass
class SparseNode:
    edges: Dict[bytes, SparseEdge] = field(default_factory=dict)
    pending: Tuple[Tuple[SearchAction, float], ...] = ()
    next_pending: int = 0
    expanded: bool = False
    network_value: float = 0.0
    terminal_value: float | None = None
    terminal_reason: str | None = None
    total_candidates: int = 0
    materialized_by_child: Dict[bytes, bytes] = field(default_factory=dict)

    @property
    def visits(self) -> int:
        return sum(edge.visits for edge in self.edges.values())


@dataclass(frozen=True)
class SparsePolicyEntry:
    action: SearchAction
    probability: float
    visits: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", _snapshot_action(self.action))
        if type(self.probability) is not float or not isfinite(self.probability):
            raise TypeError("policy probability must be one finite exact float")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("policy probability must lie in [0,1]")
        if type(self.visits) is not float or not isfinite(self.visits) or self.visits < 0:
            raise TypeError("policy visits must be one finite non-negative exact float")


@dataclass(frozen=True)
class SparseSearchPolicy:
    """Sparse visit policy with explicit terminal/censor semantics."""

    entries: Tuple[SparsePolicyEntry, ...]
    total_candidates: int
    leaf_value: float | None = None
    empty_reason: str | None = None
    censored_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise TypeError("policy entries must be an exact tuple")
        if type(self.total_candidates) is not int or self.total_candidates < 0:
            raise TypeError("total_candidates must be non-negative")
        if self.entries:
            if abs(fsum(entry.probability for entry in self.entries) - 1.0) > 1e-12:
                raise ValueError("policy probabilities must sum to one")
            if self.leaf_value is not None or self.empty_reason is not None:
                raise ValueError("non-empty policy cannot carry empty metadata")
            if self.censored_reason not in {None, TERMINATION_RESOURCE}:
                raise ValueError("unknown non-empty policy censor reason")
            return
        if (
            self.leaf_value is None
            and self.empty_reason is None
            and self.censored_reason is None
        ):
            # Compatibility for synthetic policy stubs.  Production MCTS
            # always supplies explicit empty-result semantics.
            return
        if type(self.leaf_value) is not float or not isfinite(self.leaf_value):
            raise TypeError("empty policy leaf_value must be one finite exact float")
        if self.empty_reason not in {
            TERMINATION_SOLVED,
            TERMINATION_HORIZON,
            TERMINATION_NO_ACTIONS,
            TERMINATION_CYCLE,
            TERMINATION_RESOURCE,
            "horizon-exhausted",
            "exact-empty-domain",
            "path-cycle-exhausted",
        }:
            raise ValueError("unknown empty policy reason")
        if self.censored_reason not in {None, TERMINATION_RESOURCE}:
            raise ValueError("unknown policy censor reason")

    @property
    def best_action(self) -> SearchAction | None:
        if not self.entries:
            return None
        return max(
            self.entries,
            key=lambda entry: (entry.probability, entry.visits, _fingerprint(entry.action)),
        ).action

    @property
    def termination_reason(self) -> str | None:
        return {
            "horizon-exhausted": TERMINATION_HORIZON,
            "exact-empty-domain": TERMINATION_NO_ACTIONS,
            "path-cycle-exhausted": TERMINATION_CYCLE,
        }.get(self.empty_reason, self.empty_reason)

    def as_dict(self) -> Dict[bytes, float]:
        return {_fingerprint(entry.action): entry.probability for entry in self.entries}


@dataclass(frozen=True)
class SparseSearchDiagnostics:
    """Cumulative auditable work counters for one retained tree."""

    # Keep the certified v1 seven-field prefix positional-compatible.  The
    # remaining counters extend, rather than replace, that public DTO.
    simulations: int
    nodes: int
    arena_states: int
    root_candidates: int
    root_widened: int
    root_materialized: int
    max_depth: int
    simulations_requested: int | None = None
    simulations_completed: int | None = None
    candidates_enumerated: int = 0
    candidates_scored: int = 0
    provider_calls: int = 0
    edges_widened: int = 0
    materialized_states: int = 0
    transition_calls: int = 0
    backup_edges: int = 0
    cycle_leaves: int = 0
    no_action_leaves: int = 0
    horizon_leaves: int = 0
    resource_exhaustions: int = 0
    root_visits: int = 0

    def __post_init__(self) -> None:
        if self.simulations_requested is None:
            object.__setattr__(self, "simulations_requested", self.simulations)
        if self.simulations_completed is None:
            object.__setattr__(self, "simulations_completed", self.simulations)
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise TypeError(f"diagnostic {name} must be non-negative")
        if self.simulations_completed > self.simulations_requested:
            raise ValueError("completed simulations exceed requested simulations")
        if self.candidates_scored > self.candidates_enumerated:
            raise ValueError("scored candidate count exceeds enumeration count")
        if self.materialized_states != self.transition_calls:
            raise ValueError("materialized-state and transition counters differ")
        if self.root_materialized > self.root_widened:
            raise ValueError("root materialized edges exceed widened edges")
        if self.root_widened > self.root_candidates:
            raise ValueError("root widened edges exceed candidate count")
        if self.root_visits > self.simulations_completed:
            raise ValueError("root visits exceed completed simulations")


@dataclass(frozen=True)
class MCTSCandidateSnapshot:
    """Immutable statistics for one original candidate in an expanded node.

    Successor-equivalent actions may be coalesced by the search tree.  In that
    case ``statistics_owner_fingerprint`` identifies the representative edge;
    visits/value are stored only on that owner so an offline consumer cannot
    accidentally double count the shared edge statistics.
    """

    action: SearchAction
    prior: float
    widened: bool
    statistics_owner_fingerprint: bytes | None
    visits: int
    value_sum: float
    child_expression_digest: bytes | None
    reward: float | None
    done: bool | None
    success: bool | None
    truncated: bool | None
    alias_fingerprints: Tuple[bytes, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", _snapshot_action(self.action))
        fingerprint = _fingerprint(self.action)
        if type(self.prior) is not float or not isfinite(self.prior) or self.prior < 0:
            raise TypeError("candidate snapshot prior must be finite and non-negative")
        if type(self.widened) is not bool:
            raise TypeError("candidate snapshot widened flag must be boolean")
        owner = self.statistics_owner_fingerprint
        if owner is not None and (type(owner) is not bytes or len(owner) != 32):
            raise TypeError("candidate snapshot owner must be a 32-byte digest")
        if self.widened != (owner is not None):
            raise ValueError("candidate snapshot widened/owner fields differ")
        if type(self.visits) is not int or self.visits < 0:
            raise TypeError("candidate snapshot visits must be non-negative")
        if type(self.value_sum) is not float or not isfinite(self.value_sum):
            raise TypeError("candidate snapshot value_sum must be finite")
        child = self.child_expression_digest
        if child is not None and (type(child) is not bytes or len(child) != 32):
            raise TypeError("candidate snapshot child must be a 32-byte digest")
        fields = (self.reward, self.done, self.success, self.truncated)
        if child is None and any(item is not None for item in fields):
            raise ValueError("unmaterialized candidate snapshot carries transition fields")
        if child is not None:
            if type(self.reward) is not float or not isfinite(self.reward):
                raise TypeError("materialized candidate reward must be finite")
            if any(type(item) is not bool for item in fields[1:]):
                raise TypeError("materialized candidate terminal fields must be boolean")
        if type(self.alias_fingerprints) is not tuple:
            raise TypeError("candidate snapshot aliases must be an exact tuple")
        if tuple(sorted(set(self.alias_fingerprints))) != self.alias_fingerprints:
            raise ValueError("candidate snapshot aliases must be sorted and unique")
        if any(type(item) is not bytes or len(item) != 32 for item in self.alias_fingerprints):
            raise TypeError("candidate snapshot aliases must be 32-byte digests")
        if owner == fingerprint:
            if fingerprint not in self.alias_fingerprints:
                raise ValueError("statistics owner must list itself among aliases")
        elif self.visits != 0 or self.value_sum != 0.0:
            raise ValueError("only the representative candidate may own edge statistics")


@dataclass(frozen=True)
class MCTSNodeSnapshot:
    """One retained transposition node at a committed statistics snapshot."""

    node_key_digest: bytes
    state: SparseExpression
    remaining_steps: int
    expanded: bool
    network_value: float
    terminal_value: float | None
    terminal_reason: str | None
    total_candidates: int
    candidates: Tuple[MCTSCandidateSnapshot, ...]

    def __post_init__(self) -> None:
        if type(self.node_key_digest) is not bytes or len(self.node_key_digest) != 32:
            raise TypeError("node snapshot key must be exact 32-byte data")
        object.__setattr__(self, "state", snapshot_sparse_expression(self.state))
        if type(self.remaining_steps) is not int or self.remaining_steps < 0:
            raise TypeError("node snapshot remaining_steps must be non-negative")
        if type(self.expanded) is not bool:
            raise TypeError("node snapshot expanded flag must be boolean")
        if type(self.network_value) is not float or not isfinite(self.network_value):
            raise TypeError("node snapshot network_value must be finite")
        if self.terminal_value is not None and (
            type(self.terminal_value) is not float or not isfinite(self.terminal_value)
        ):
            raise TypeError("node snapshot terminal_value must be finite or null")
        if self.terminal_reason is not None and (
            type(self.terminal_reason) is not str or not self.terminal_reason
        ):
            raise TypeError("node snapshot terminal_reason must be text or null")
        if type(self.total_candidates) is not int or self.total_candidates < 0:
            raise TypeError("node snapshot candidate count must be non-negative")
        if type(self.candidates) is not tuple or any(
            type(item) is not MCTSCandidateSnapshot for item in self.candidates
        ):
            raise TypeError("node snapshot candidates must be an exact typed tuple")
        if self.expanded and self.terminal_reason is None:
            if len(self.candidates) != self.total_candidates:
                raise ValueError("expanded non-terminal node snapshot lost candidates")
        elif self.candidates:
            raise ValueError("terminal/unexpanded node snapshot cannot carry candidates")
        fingerprints = tuple(_fingerprint(item.action) for item in self.candidates)
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("node snapshot candidate fingerprints repeat")


@dataclass(frozen=True)
class MCTSTreeSnapshot:
    """Immutable retained-tree view after one search decision."""

    simulations_completed: int
    nodes: Tuple[MCTSNodeSnapshot, ...]

    def __post_init__(self) -> None:
        if type(self.simulations_completed) is not int or self.simulations_completed < 0:
            raise TypeError("tree snapshot simulation index must be non-negative")
        if type(self.nodes) is not tuple or any(
            type(item) is not MCTSNodeSnapshot for item in self.nodes
        ):
            raise TypeError("tree snapshot nodes must be an exact typed tuple")
        keys = tuple(item.node_key_digest for item in self.nodes)
        if tuple(sorted(keys)) != keys or len(keys) != len(set(keys)):
            raise ValueError("tree snapshot node keys must be sorted and unique")

class SparseMCTS:
    """One-player PUCT; descriptors are scored lazily and successors are exact."""

    def __init__(
        self,
        env: SearchEnvironment,
        network: PolicyValueProvider,
        *,
        simulations: int = 64,
        c_puct: float = 1.5,
        gamma: float = 0.99,
        cycle_penalty: float = -0.25,
        avoid_path_cycles: bool = True,
        dead_end_value: float = -1.0,
        initial_width: int = 6,
        root_coverage_target: int = 0,
        root_admission: RootAdmission | None = None,
        widening_constant: float = 2.0,
        widening_alpha: float = 0.5,
        seed: int = 0,
        limits: MCTSLimits | None = None,
    ) -> None:
        for name, value in (
            ("simulations", simulations),
            ("initial_width", initial_width),
            ("root_coverage_target", root_coverage_target),
            ("seed", seed),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be one exact integer")
        if simulations < 0:
            raise ValueError("simulations must be non-negative")
        if initial_width <= 0:
            raise ValueError("initial_width must be positive")
        if not 0 <= root_coverage_target <= 16:
            raise ValueError("root_coverage_target must lie in [0,16]")
        if seed < 0 or seed > 2**64 - 1:
            raise ValueError("seed must fit an unsigned 64-bit integer")
        resolved: dict[str, float] = {}
        for name, value in (
            ("c_puct", c_puct),
            ("gamma", gamma),
            ("cycle_penalty", cycle_penalty),
            ("dead_end_value", dead_end_value),
            ("widening_constant", widening_constant),
            ("widening_alpha", widening_alpha),
        ):
            if type(value) is bool:
                raise TypeError(f"{name} cannot be boolean")
            number = float(value)
            if not isfinite(number):
                raise ValueError(f"{name} must be finite")
            resolved[name] = number
        if resolved["c_puct"] < 0.0:
            raise ValueError("c_puct must be non-negative")
        if not 0.0 <= resolved["gamma"] <= 1.0:
            raise ValueError("gamma must lie in [0,1]")
        if not -1.0 <= resolved["cycle_penalty"] <= 1.0:
            raise ValueError("cycle_penalty must lie in [-1,1]")
        if not -1.0 <= resolved["dead_end_value"] <= 1.0:
            raise ValueError("dead_end_value must lie in [-1,1]")
        if resolved["widening_constant"] <= 0.0:
            raise ValueError("widening_constant must be positive")
        if not 0.0 <= resolved["widening_alpha"] <= 1.0:
            raise ValueError("widening_alpha must lie in [0,1]")
        if not callable(getattr(network, "predict", None)):
            raise TypeError("network must implement PolicyValueProvider.predict")
        self.env = env
        self._network = network
        self.simulations = simulations
        self.c_puct = resolved["c_puct"]
        self.gamma = resolved["gamma"]
        if type(avoid_path_cycles) is not bool:
            raise TypeError("avoid_path_cycles must be boolean")
        self.avoid_path_cycles = avoid_path_cycles
        self.cycle_penalty = resolved["cycle_penalty"]
        self.dead_end_value = resolved["dead_end_value"]
        self.initial_width = initial_width
        self.root_coverage_target = root_coverage_target
        if root_admission is not None and type(root_admission) is not RootAdmission:
            raise TypeError('root_admission must be an exact RootAdmission or None')
        self.root_admission = root_admission
        self._root_coverage_node = None
        self.widening_constant = resolved["widening_constant"]
        self.widening_alpha = resolved["widening_alpha"]
        self.seed = seed
        self.limits = limits or MCTSLimits()
        if type(self.limits) is not MCTSLimits:
            raise TypeError("limits must have exact type MCTSLimits")
        self._reset_tree()

    @property
    def network(self) -> PolicyValueProvider:
        return self._network

    @network.setter
    def network(self, replacement: PolicyValueProvider) -> None:
        if not callable(getattr(replacement, "predict", None)):
            raise TypeError("network must implement PolicyValueProvider.predict")
        previous = getattr(self, "_network", None)
        self._network = replacement
        if previous is not replacement and hasattr(self, "nodes"):
            self.invalidate_tree()

    def _provider_token(self) -> object:
        token_getter = getattr(self._network, "version_token", None)
        if token_getter is None:
            return (type(self._network), id(self._network))
        if not callable(token_getter):
            raise TypeError("provider version_token must be callable")
        return deepcopy(token_getter())

    def _tree_config_token(self) -> tuple[object, ...]:
        return (
            id(self.env),
            self.env.max_steps,
            self.env.ruleset_version,
            self.c_puct,
            self.gamma,
            self.cycle_penalty,
            self.avoid_path_cycles,
            self.dead_end_value,
            self.initial_width,
            self.root_coverage_target,
            None if self.root_admission is None else self.root_admission.version_token(),
            self.widening_constant,
            self.widening_alpha,
            self.seed,
            self.limits,
        )

    def _reset_tree(self) -> None:
        self.arena = StateArena(self._snapshot_state)
        self.nodes: Dict[bytes, SparseNode] = {}
        self._node_context: Dict[bytes, tuple[bytes, int]] = {}
        self.max_depth_seen = 0
        self.simulations_requested = 0
        self.simulations_completed = 0
        self.candidates_enumerated = 0
        self.candidates_scored = 0
        self.provider_calls = 0
        self.edges_widened = 0
        self.materialized_states = 0
        self.transition_calls = 0
        self.backup_edges = 0
        self.cycle_leaves = 0
        self.no_action_leaves = 0
        self.horizon_leaves = 0
        self.resource_exhaustions = 0
        self._bound_provider_token = self._provider_token()
        self._bound_tree_config = self._tree_config_token()

    def invalidate_tree(self) -> None:
        self._reset_tree()

    def _ensure_tree_current(self) -> None:
        if (
            self._provider_token() != self._bound_provider_token
            or self._tree_config_token() != self._bound_tree_config
        ):
            self._reset_tree()

    def _snapshot_state(self, state: SparseExpression) -> SparseExpression:
        snapshotter = getattr(self.env, "snapshot_state", snapshot_sparse_expression)
        if not callable(snapshotter):
            raise TypeError("environment snapshot_state must be callable")
        owned = snapshotter(state)
        if owned is state:
            raise ValueError("environment snapshot_state returned shared storage")
        if (
            owned.digest != state.digest
            or owned.canonical_bytes != state.canonical_bytes
        ):
            raise ValueError("environment state snapshot differs")
        return owned

    def _assert_state_fresh(
        self,
        state: SparseExpression,
        expected: tuple[bytes, bytes],
        where: str,
    ) -> None:
        """Rebuild callback input so stale caches cannot hide mutation."""

        try:
            rebuilt = self._snapshot_state(state)
            current = (rebuilt.digest, rebuilt.canonical_bytes)
        except Exception as error:
            raise ValueError(f"{where} mutated its state input") from error
        if current != expected:
            raise ValueError(f"{where} mutated its state input")

    def prepare_for_search(self, state: SparseExpression) -> SparseExpression:
        source = self._snapshot_state(state)
        before = (source.digest, source.canonical_bytes)
        prepared = self.env.prepare_for_search(source)
        self._assert_state_fresh(source, before, "environment preparation")
        return self._snapshot_state(prepared)

    def _is_solved(self, state: SparseExpression) -> bool:
        view = self._snapshot_state(state)
        before = (view.digest, view.canonical_bytes)
        result = self.env.is_solved(view)
        if type(result) is not bool:
            raise TypeError("environment is_solved must return an exact boolean")
        self._assert_state_fresh(view, before, "environment is_solved")
        return result

    def _actions(self, state: SparseExpression) -> Tuple[SearchAction, ...]:
        view = self._snapshot_state(state)
        before = (view.digest, view.canonical_bytes)
        candidate_set = self.env.candidates(view)
        raw = getattr(candidate_set, "actions", None)
        if callable(raw):
            raw = raw()
        if raw is None:
            raise TypeError("environment candidates must expose actions")
        actions = _snapshot_actions(tuple(raw))
        self._assert_state_fresh(view, before, "environment candidates")
        observed = self.candidates_enumerated + len(actions)
        if observed > self.limits.maximum_candidate_descriptors:
            raise SearchResourceExhausted(
                "candidate-descriptors",
                limit=self.limits.maximum_candidate_descriptors,
                observed_at_least=observed,
            )
        self.candidates_enumerated = observed
        return actions

    def _transition(
        self,
        state: SparseExpression,
        action: SearchAction,
        *,
        step: int,
    ) -> SparseStepResult:
        if self.materialized_states >= self.limits.maximum_materialized_states:
            raise SearchResourceExhausted(
                "materialized-states",
                limit=self.limits.maximum_materialized_states,
                observed_at_least=self.materialized_states + 1,
            )
        state_view = self._snapshot_state(state)
        action_view = _snapshot_action(action)
        state_before = (state_view.digest, state_view.canonical_bytes)
        action_before = _action_signature(action_view)
        result = self.env.transition(state_view, action_view, step=step)
        self._assert_state_fresh(
            state_view, state_before, "environment transition"
        )
        if _action_signature(action_view) != action_before:
            raise ValueError("environment transition mutated its action input")
        if not isinstance(result, SparseStepResult) and type(result) not in (RationalTransition, FactorTransition, PhysicalTransition):
            raise TypeError("environment transition returned the wrong result type")
        if type(result) in (RationalTransition, FactorTransition, PhysicalTransition):
            # Rational blocks have their own exact IR and validated result
            # type. Preserve the same detached-state and outcome checks at
            # the common PUCT boundary; never coerce them to SparseExpression.
            result.__post_init__()
            owned_result = type(result)(
                self._snapshot_state(result.state),
                result.reward,
                result.done,
                result.success,
                result.truncated,
            )
            self.transition_calls += 1
            self.materialized_states += 1
            return owned_result
        self.transition_calls += 1
        self.materialized_states += 1
        return SparseStepResult(
            self._snapshot_state(result.state),
            float(result.reward),
            bool(result.done),
            bool(result.success),
            bool(result.truncated),
            result.terminal_reason,
        )

    def _predict(
        self,
        state: SparseExpression,
        actions: Tuple[SearchAction, ...],
        remaining: int,
    ) -> tuple[tuple[float, ...], float]:
        state_view = self._snapshot_state(state)
        action_view = _snapshot_actions(actions)
        state_before = (state_view.digest, state_view.canonical_bytes)
        action_before = tuple(_action_signature(action) for action in action_view)
        predictor = self.network.predict
        try:
            parameters = tuple(inspect.signature(predictor).parameters.values())
        except (TypeError, ValueError):
            parameters = ()
        names = {parameter.name for parameter in parameters}
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        if "remaining_steps" in names or accepts_kwargs:
            output = predictor(
                state_view,
                action_view,
                remaining_steps=remaining,
            )
        elif "remaining" in names:
            output = predictor(state_view, action_view, remaining=remaining)
        else:
            output = predictor(state_view, action_view)
        try:
            raw_priors, raw_value = output
            priors = tuple(float(value) for value in raw_priors)
            value = float(raw_value)
        except Exception as error:
            self._assert_state_fresh(state_view, state_before, "provider")
            if tuple(_action_signature(action) for action in action_view) != action_before:
                raise ValueError("provider mutated its action input") from error
            raise TypeError("provider must return (priors, value)") from error
        self._assert_state_fresh(state_view, state_before, "provider")
        if tuple(_action_signature(action) for action in action_view) != action_before:
            raise ValueError("provider mutated its action input")
        if len(priors) != len(actions):
            raise ValueError("provider returned the wrong prior count")
        if any(not isfinite(prior) or prior < 0.0 for prior in priors):
            raise ValueError("provider priors must be finite and non-negative")
        if not isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("provider value must be finite and lie in [-1,1]")
        total = fsum(priors)
        if priors and total == 0.0:
            priors = (1.0 / len(priors),) * len(priors)
        elif priors:
            priors = tuple(prior / total for prior in priors)
        self.provider_calls += 1
        self.candidates_scored += len(actions)
        return priors, value

    def _node_digest(self, state: SparseExpression, remaining: int) -> bytes:
        view = self._snapshot_state(state)
        node_key = self.env.node_key(view, remaining)
        digest = getattr(node_key, "digest", None)
        if callable(digest):
            digest = digest()
        if type(digest) is not bytes or len(digest) != 32:
            raise TypeError("environment node key must expose a 32-byte digest")
        return digest

    def _tie_key(self, fingerprint: bytes) -> bytes:
        # Preserve the certified v1 deterministic tie break.  ``seed`` remains
        # in the public/config provenance contract for providers that use it,
        # while pure PUCT itself has no stochastic branch.
        return fingerprint

    def _pending_order(
        self,
        actions: Tuple[SearchAction, ...],
        priors: Tuple[float, ...],
    ) -> Tuple[Tuple[SearchAction, float], ...]:
        ranked = sorted(
            zip(actions, priors),
            key=lambda item: (-item[1], self._tie_key(_fingerprint(item[0]))),
        )
        first_by_family: Dict[str, tuple[SearchAction, float]] = {}
        for item in ranked:
            family = str(getattr(item[0], "rule_id", type(item[0]).__name__))
            first_by_family.setdefault(family, item)
        seeded = sorted(
            first_by_family.values(),
            key=lambda item: (
                -item[1],
                str(getattr(item[0], "rule_id", type(item[0]).__name__)),
                self._tie_key(_fingerprint(item[0])),
            ),
        )
        seeded_ids = {_fingerprint(item[0]) for item in seeded}
        return tuple(seeded + [
            item for item in ranked if _fingerprint(item[0]) not in seeded_ids
        ])

    def _expand(
        self,
        state: SparseExpression,
        remaining: int,
    ) -> tuple[SparseNode, float | None]:
        self.arena.put(state)
        node_digest = self._node_digest(state, remaining)
        context = (state.digest, remaining)
        previous_context = self._node_context.get(node_digest)
        if previous_context is not None and previous_context != context:
            raise RuntimeError("node-key collision between distinct state contexts")
        self._node_context[node_digest] = context
        node = self.nodes.get(node_digest)
        if node is None:
            if len(self.nodes) >= self.limits.maximum_nodes:
                raise SearchResourceExhausted(
                    "nodes",
                    limit=self.limits.maximum_nodes,
                    observed_at_least=len(self.nodes) + 1,
                )
            node = SparseNode()
            self.nodes[node_digest] = node
        if node.expanded:
            return node, node.terminal_value
        if self._is_solved(state):
            node.expanded = True
            node.terminal_value = 0.0
            node.terminal_reason = TERMINATION_SOLVED
            return node, 0.0
        actions = self._actions(state)
        admission = self.root_admission
        is_advised_root = admission is not None and (state.digest, remaining) == (
            admission.root_digest, admission.remaining_steps)
        if is_advised_root:
            admission.validate_candidates(tuple(_fingerprint(a) for a in actions))
        node.total_candidates = len(actions)
        if not actions:
            node.expanded = True
            node.network_value = self.dead_end_value
            node.terminal_value = self.dead_end_value
            node.terminal_reason = TERMINATION_NO_ACTIONS
            self.no_action_leaves += 1
            return node, self.dead_end_value
        priors, value = self._predict(state, actions, remaining)
        node.pending = self._pending_order(actions, priors)
        if is_advised_root:
            by_id = {_fingerprint(a): (a, p) for a, p in node.pending}
            reserved = set(admission.reserved_fingerprints)
            node.pending = tuple(by_id[f] for f in admission.reserved_fingerprints) + tuple(
                item for item in node.pending if _fingerprint(item[0]) not in reserved)
        node.network_value = value
        node.expanded = True
        self._widen(node)
        return node, value

    def _widen(self, node: SparseNode, *, force_one: bool = False) -> None:
        if not node.pending:
            return
        visit_width = ceil(
            self.widening_constant * ((node.visits + 1) ** self.widening_alpha)
        )
        target = min(node.total_candidates, max(self.initial_width, visit_width))
        if force_one:
            target = min(node.total_candidates, max(target, len(node.edges) + 1))
        while len(node.edges) < target and node.next_pending < len(node.pending):
            action, prior = node.pending[node.next_pending]
            node.next_pending += 1
            node.edges[_fingerprint(action)] = SparseEdge.from_action(action, prior)
            self.edges_widened += 1

    def _select(
        self,
        node: SparseNode,
        seen: set[bytes],
        hard_blocked: frozenset[bytes] = frozenset(),
    ) -> tuple[bytes, SparseEdge] | None:
        self._widen(node)
        while True:
            candidates = tuple(
                (fingerprint, edge)
                for fingerprint, edge in node.edges.items()
                if edge.child_expression_digest not in hard_blocked
                and (edge.done is True or edge.child_expression_digest not in seen)
            )
            if candidates:
                if node is self._root_coverage_node and self.root_admission is not None:
                    # A reserved edge spends an ordinary simulation/transition.
                    # Main priors and values remain unchanged. A blocked edge is
                    # skipped and never overrides cycle or hard-block rules.
                    available = dict(candidates)
                    widened = False
                    for fingerprint in self.root_admission.reserved_fingerprints:
                        if fingerprint not in node.edges:
                            self._widen(node, force_one=True)
                            widened = True
                            break
                        edge = available.get(fingerprint)
                        if edge is not None and not edge.materialized:
                            return fingerprint, edge
                    if widened:
                        continue
                if (node is self._root_coverage_node and self.root_coverage_target and
                        sum(edge.materialized for _, edge in candidates) < self.root_coverage_target):
                    unseen = tuple(item for item in candidates if not item[1].materialized)
                    if unseen:
                        return max(unseen, key=lambda item: (item[1].prior, self._tie_key(item[0])))
                    if node.next_pending < len(node.pending):
                        self._widen(node, force_one=True)
                        continue
                return max(
                    candidates,
                    key=lambda item: (
                        item[1].q
                        + self.c_puct
                        * item[1].prior
                        * sqrt(node.visits + 1.0)
                        / (1 + item[1].visits),
                        item[1].prior,
                        self._tie_key(item[0]),
                    ),
                )
            if node.next_pending >= len(node.pending):
                return None
            self._widen(node, force_one=True)

    def _materialize(
        self,
        node: SparseNode,
        fingerprint: bytes,
        edge: SparseEdge,
        state: SparseExpression,
        remaining: int,
    ) -> tuple[SparseEdge, SparseStepResult]:
        if edge.materialized:
            if None in (edge.reward, edge.done, edge.success, edge.truncated):
                raise RuntimeError("materialized edge lacks exact transition fields")
            child = self.arena.get(edge.child_expression_digest or b"")
            result_type = PhysicalTransition if type(child) is PhysicalState else FactorTransition if type(child) is FactorState else RationalTransition if type(child) is RationalExpression else SparseStepResult
            result = result_type(
                child,
                float(edge.reward),
                bool(edge.done),
                bool(edge.success),
                bool(edge.truncated),
            )
            return edge, result
        step = self.env.max_steps - remaining
        result = self._transition(state, edge.action, step=step)
        child_digest = self.arena.put(result.state)
        representative_id = node.materialized_by_child.get(child_digest)
        if representative_id is not None:
            representative = node.edges[representative_id]
            representative.prior += edge.prior
            representative.alias_priors.update(edge.alias_priors)
            representative.alias_actions.update(edge.alias_actions)
            del node.edges[fingerprint]
            return representative, result
        edge.child_expression_digest = child_digest
        edge.reward = result.reward
        edge.done = result.done
        edge.success = result.success
        edge.truncated = result.truncated
        node.materialized_by_child[child_digest] = fingerprint
        return edge, result

    def _simulate(
        self,
        root: SparseExpression,
        remaining: int,
        blocked: frozenset[bytes],
        hard_blocked: frozenset[bytes] = frozenset(),
    ) -> None:
        state = root
        left = remaining
        path: list[tuple[SparseEdge, float]] = []
        seen = set(blocked)
        seen.add(state.digest)
        depth = 0
        while True:
            if left <= 0:
                self.horizon_leaves += 1
                value = 0.0
                break
            node, leaf_value = self._expand(state, left)
            if node.terminal_reason is not None:
                value = float(leaf_value or 0.0)
                break
            # A freshly expanded non-terminal node is a value leaf.  Reusing
            # the root in the same invocation still descends on simulation 1.
            if leaf_value is not None and depth > 0:
                value = leaf_value
                break
            selected = self._select(node, seen if self.avoid_path_cycles else set(blocked), hard_blocked)
            if selected is None:
                self.cycle_leaves += 1
                value = self.cycle_penalty
                break
            fingerprint, edge = selected
            edge, result = self._materialize(node, fingerprint, edge, state, left)
            path.append((edge, result.reward))
            state = result.state
            left -= 1
            depth += 1
            if result.done:
                value = 0.0
                break
            if self.avoid_path_cycles and state.digest in seen:
                self.cycle_leaves += 1
                value = self.cycle_penalty
                break
            seen.add(state.digest)
        self.max_depth_seen = max(self.max_depth_seen, depth)
        for edge, reward in reversed(path):
            value = reward + self.gamma * value
            edge.visits += 1
            edge.value_sum += value
            self.backup_edges += 1

    def _allowed_edges(
        self,
        node: SparseNode,
        blocked: frozenset[bytes],
        hard_blocked: frozenset[bytes],
    ) -> tuple[tuple[bytes, SparseEdge], ...]:
        return tuple(
            (fingerprint, edge)
            for fingerprint, edge in node.edges.items()
            if edge.child_expression_digest not in hard_blocked
            and (edge.done is True or edge.child_expression_digest not in blocked)
        )

    def _zero_choice(
        self,
        node: SparseNode,
        state: SparseExpression,
        remaining: int,
        blocked: frozenset[bytes],
        hard_blocked: frozenset[bytes],
    ) -> tuple[SearchAction, float] | None:
        while True:
            allowed = self._allowed_edges(node, blocked, hard_blocked)
            if not allowed:
                if node.next_pending >= len(node.pending):
                    return None
                self._widen(node, force_one=True)
                continue
            _edge_id, edge = max(
                allowed,
                key=lambda item: (
                    item[1].visits,
                    item[1].prior,
                    self._tie_key(item[0]),
                ),
            )
            alias_id = max(
                edge.alias_priors,
                key=lambda item: (edge.alias_priors[item], self._tie_key(item)),
            )
            action = edge.alias_actions[alias_id]
            if edge.child_expression_digest is None and (blocked or hard_blocked):
                located_id = next(
                    fingerprint
                    for fingerprint, candidate in node.edges.items()
                    if candidate is edge
                )
                edge, result = self._materialize(
                    node, located_id, edge, state, remaining
                )
                if result.state.digest in hard_blocked or (
                    not result.done and result.state.digest in blocked
                ):
                    continue
            count = float(edge.visits) if edge.visits else max(edge.prior, 1e-30)
            return _snapshot_action(action), count

    def search(
        self,
        state: SparseExpression,
        *,
        step: int = 0,
        temperature: float = 1.0,
        ancestor_digests: Iterable[bytes] = (),
        forbidden_digests: Iterable[bytes] = (),
        hard_forbidden_digests: Iterable[bytes] = (),
        stop_requested=None,
    ) -> SparseSearchPolicy:
        if stop_requested is not None and not callable(stop_requested):
            raise TypeError("stop_requested must be callable or null")
        if type(step) is not int or not 0 <= step <= self.env.max_steps:
            raise ValueError("invalid episode step")
        if type(temperature) is bool:
            raise TypeError("temperature cannot be boolean")
        temperature = float(temperature)
        if not isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be finite and non-negative")
        blocked = (
            _digest_set(ancestor_digests, "ancestor_digests")
            | _digest_set(forbidden_digests, "forbidden_digests")
        )
        hard_blocked = _digest_set(
            hard_forbidden_digests, "hard_forbidden_digests"
        )
        self._ensure_tree_current()
        state = self._snapshot_state(state)
        if self._is_solved(state):
            return SparseSearchPolicy((), 0, 0.0, TERMINATION_SOLVED)
        if step == self.env.max_steps:
            self.horizon_leaves += 1
            return SparseSearchPolicy((), 0, 0.0, "horizon-exhausted")
        remaining = self.env.max_steps - step
        if self.root_admission is not None:
            self.root_admission.validate_root(state.digest, remaining)
        self.simulations_requested += self.simulations
        try:
            root, _ = self._expand(state, remaining)
        except SearchResourceExhausted as exc:
            self.last_resource_error = str(exc)
            self.resource_exhaustions += 1
            return SparseSearchPolicy(
                (), 0, self.dead_end_value, TERMINATION_RESOURCE, TERMINATION_RESOURCE
            )
        if root.terminal_reason is not None:
            empty_reason = (
                "exact-empty-domain"
                if root.terminal_reason == TERMINATION_NO_ACTIONS
                else root.terminal_reason
            )
            return SparseSearchPolicy(
                (),
                root.total_candidates,
                float(root.terminal_value or 0.0),
                empty_reason,
            )
        censored = None
        self._root_coverage_node = root
        for _ in range(self.simulations):
            try:
                self._simulate(
                    state,
                    remaining,
                    blocked | hard_blocked,
                    hard_blocked,
                )
            except SearchResourceExhausted as exc:
                self.last_resource_error = str(exc)
                self.resource_exhaustions += 1
                censored = TERMINATION_RESOURCE
                break
            self.simulations_completed += 1
            # Inference owner may stop at a complete simulation boundary.
            # No partial transition or unbacked-up node is exposed.
            if stop_requested is not None and stop_requested():
                break
        try:
            if temperature <= 1e-8:
                choice = self._zero_choice(
                    root, state, remaining, blocked, hard_blocked
                )
                if choice is None:
                    return SparseSearchPolicy(
                        (),
                        root.total_candidates,
                        self.cycle_penalty,
                        "path-cycle-exhausted",
                        censored,
                    )
                action, visits = choice
                return SparseSearchPolicy(
                    (SparsePolicyEntry(action, 1.0, float(visits)),),
                    root.total_candidates,
                    censored_reason=censored,
                )
            alias_counts: Dict[bytes, tuple[SearchAction, float]] = {}
            for _fingerprint_key, edge in self._allowed_edges(
                root, blocked, hard_blocked
            ):
                total_prior = max(fsum(edge.alias_priors.values()), 1e-30)
                for alias_id, alias_prior in edge.alias_priors.items():
                    count = edge.visits * alias_prior / total_prior
                    alias_counts[alias_id] = (edge.alias_actions[alias_id], count)
            if not alias_counts:
                choice = self._zero_choice(
                    root, state, remaining, blocked, hard_blocked
                )
                if choice is None:
                    return SparseSearchPolicy(
                        (), root.total_candidates, self.cycle_penalty, "path-cycle-exhausted", censored
                    )
                action, visits = choice
                return SparseSearchPolicy(
                    (SparsePolicyEntry(action, 1.0, float(visits)),),
                    root.total_candidates,
                    censored_reason=censored,
                )
            weighted: list[tuple[bytes, SearchAction, float, float]] = []
            for alias_id, (action, visits) in alias_counts.items():
                if visits <= 0.0:
                    continue
                weight = visits ** (1.0 / temperature)
                if isfinite(weight) and weight > 0.0:
                    weighted.append((alias_id, action, visits, weight))
            if not weighted:
                choice = self._zero_choice(
                    root, state, remaining, blocked, hard_blocked
                )
                if choice is None:
                    return SparseSearchPolicy(
                        (), root.total_candidates, self.cycle_penalty, "path-cycle-exhausted", censored
                    )
                action, visits = choice
                return SparseSearchPolicy(
                    (SparsePolicyEntry(action, 1.0, float(visits)),),
                    root.total_candidates,
                    censored_reason=censored,
                )
            normalizer = fsum(item[3] for item in weighted)
            entries = tuple(
                SparsePolicyEntry(action, float(weight / normalizer), float(visits))
                for _alias_id, action, visits, weight in sorted(weighted)
            )
            return SparseSearchPolicy(
                entries, root.total_candidates, censored_reason=censored
            )
        except SearchResourceExhausted as exc:
            self.last_resource_error = str(exc)
            self.resource_exhaustions += 1
            return SparseSearchPolicy(
                (), root.total_candidates, self.dead_end_value, TERMINATION_RESOURCE, TERMINATION_RESOURCE
            )

    def diagnostics(
        self,
        state: SparseExpression | None = None,
        *,
        step: int = 0,
    ) -> SparseSearchDiagnostics:
        self._ensure_tree_current()
        node = None
        if state is not None:
            if type(step) is not int or not 0 <= step <= self.env.max_steps:
                raise ValueError("invalid episode step")
            remaining = self.env.max_steps - step
            node = self.nodes.get(self._node_digest(state, remaining))
        return SparseSearchDiagnostics(
            simulations=self.simulations,
            simulations_requested=self.simulations_requested,
            simulations_completed=self.simulations_completed,
            nodes=len(self.nodes),
            arena_states=len(self.arena),
            candidates_enumerated=self.candidates_enumerated,
            candidates_scored=self.candidates_scored,
            provider_calls=self.provider_calls,
            edges_widened=self.edges_widened,
            materialized_states=self.materialized_states,
            transition_calls=self.transition_calls,
            backup_edges=self.backup_edges,
            cycle_leaves=self.cycle_leaves,
            no_action_leaves=self.no_action_leaves,
            horizon_leaves=self.horizon_leaves,
            resource_exhaustions=self.resource_exhaustions,
            root_candidates=node.total_candidates if node else 0,
            root_widened=len(node.edges) if node else 0,
            root_materialized=(
                sum(edge.materialized for edge in node.edges.values()) if node else 0
            ),
            root_visits=node.visits if node else 0,
            max_depth=self.max_depth_seen,
        )

    def root_visit_record(
        self,
        state: SparseExpression,
        *,
        step: int = 0,
    ) -> tuple[tuple[str, int], ...]:
        """Return a deterministic fingerprint/visit receipt for replay audits."""

        remaining = self.env.max_steps - step
        node = self.nodes.get(self._node_digest(state, remaining))
        if node is None:
            return ()
        records: list[tuple[str, int]] = []
        for edge in node.edges.values():
            for alias_id in edge.alias_actions:
                records.append((alias_id.hex(), edge.visits))
        return tuple(sorted(records))

    def node_key_digest(
        self,
        state: SparseExpression,
        *,
        step: int = 0,
    ) -> bytes:
        """Return the exact transposition key used for a public episode step."""

        if type(step) is not int or not 0 <= step <= self.env.max_steps:
            raise ValueError("invalid episode step")
        self._ensure_tree_current()
        return self._node_digest(state, self.env.max_steps - step)

    def tree_snapshot(self) -> MCTSTreeSnapshot:
        """Freeze every retained node and its real edge statistics.

        This is an in-memory training export.  It performs no candidate
        enumeration, provider call, transition, or closure operation.
        """

        self._ensure_tree_current()
        snapshots: list[MCTSNodeSnapshot] = []
        for node_key, node in sorted(self.nodes.items()):
            try:
                state_digest, remaining = self._node_context[node_key]
            except KeyError as exc:
                raise RuntimeError("retained MCTS node lacks state context") from exc
            state = self.arena.get(state_digest)
            candidates: list[MCTSCandidateSnapshot] = []
            if node.expanded and node.terminal_reason is None:
                edge_by_alias: dict[bytes, tuple[bytes, SparseEdge]] = {}
                for owner_id, edge in node.edges.items():
                    for alias_id in edge.alias_actions:
                        if alias_id in edge_by_alias:
                            raise RuntimeError("candidate alias belongs to multiple edges")
                        edge_by_alias[alias_id] = (owner_id, edge)
                for action, prior in node.pending:
                    fingerprint = _fingerprint(action)
                    located = edge_by_alias.get(fingerprint)
                    if located is None:
                        candidates.append(
                            MCTSCandidateSnapshot(
                                action=action,
                                prior=float(prior),
                                widened=False,
                                statistics_owner_fingerprint=None,
                                visits=0,
                                value_sum=0.0,
                                child_expression_digest=None,
                                reward=None,
                                done=None,
                                success=None,
                                truncated=None,
                            )
                        )
                        continue
                    owner_id, edge = located
                    aliases = tuple(sorted(edge.alias_actions))
                    owns_statistics = fingerprint == owner_id
                    candidates.append(
                        MCTSCandidateSnapshot(
                            action=action,
                            prior=float(edge.alias_priors[fingerprint]),
                            widened=True,
                            statistics_owner_fingerprint=owner_id,
                            visits=edge.visits if owns_statistics else 0,
                            value_sum=float(edge.value_sum) if owns_statistics else 0.0,
                            child_expression_digest=edge.child_expression_digest,
                            reward=(None if edge.reward is None else float(edge.reward)),
                            done=edge.done,
                            success=edge.success,
                            truncated=edge.truncated,
                            alias_fingerprints=aliases,
                        )
                    )
                if len(candidates) != node.total_candidates:
                    raise RuntimeError("retained MCTS candidate domain is incomplete")
            snapshots.append(
                MCTSNodeSnapshot(
                    node_key_digest=node_key,
                    state=state,
                    remaining_steps=remaining,
                    expanded=node.expanded,
                    network_value=float(node.network_value),
                    terminal_value=(
                        None if node.terminal_value is None else float(node.terminal_value)
                    ),
                    terminal_reason=node.terminal_reason,
                    total_candidates=node.total_candidates,
                    candidates=tuple(candidates),
                )
            )
        return MCTSTreeSnapshot(
            simulations_completed=self.simulations_completed,
            nodes=tuple(snapshots),
        )


__all__ = [
    "MCTSLimits",
    "MCTSCandidateSnapshot",
    "MCTSNodeSnapshot",
    "MCTSTreeSnapshot",
    "SPARSE_MCTS_ALGORITHM_VERSION",
    "SparseEdge",
    "SparseMCTS",
    "SparseNode",
    "SparsePolicyEntry",
    "SparseSearchDiagnostics",
    "SparseSearchPolicy",
    "StateArena",
]
