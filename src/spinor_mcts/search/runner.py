"""Finite target-blind fast-simplification service."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from typing import Tuple

from ..core.complexity import SparseComplexity
from ..core.ir import SparseExpression
from ..core.snapshots import snapshot_sparse_expression
from .environments.sparse import (
    SparseSimplificationEnv,
    TERMINATION_CYCLE,
    TERMINATION_HORIZON,
    TERMINATION_NO_ACTIONS,
    TERMINATION_RESOURCE,
    TERMINATION_SOLVED,
)
from .mcts import MCTSLimits, MCTSTreeSnapshot, SparseMCTS, SparseSearchDiagnostics
from .protocols import PolicyValueProvider, SearchAction, SearchEnvironment


FAST_SEARCH_CONFIG_VERSION = "spinor-fast-search-config-v1"
FAST_SEARCH_RESULT_VERSION = "spinor-fast-search-result-v2"


def _exact_positive(value: object, name: str, *, allow_zero: bool = False) -> int:
    if type(value) is not int or value < (0 if allow_zero else 1):
        qualifier = "non-negative" if allow_zero else "positive"
        raise TypeError(f"{name} must be a {qualifier} exact integer")
    return value


def _finite(value: object, name: str) -> float:
    if type(value) is bool:
        raise TypeError(f"{name} cannot be boolean")
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


@dataclass(frozen=True)
class FastSearchConfig:
    """Finite deterministic configuration for one fast solve."""

    maximum_steps: int = 4
    simulations_per_step: int = 64
    c_puct: float = 1.5
    gamma: float = 0.99
    cycle_penalty: float = -0.25
    dead_end_value: float = -1.0
    initial_widening_width: int = 6
    widening_constant: float = 2.0
    widening_alpha: float = 0.5
    temperature: float = 0.0
    seed: int = 0
    maximum_candidates_per_node: int = 1_000_000
    maximum_nodes: int = 100_000
    maximum_candidate_descriptors: int = 1_000_000
    maximum_materialized_states: int = 100_000
    version: str = FAST_SEARCH_CONFIG_VERSION

    def __post_init__(self) -> None:
        for name in (
            "maximum_steps",
            "initial_widening_width",
            "maximum_candidates_per_node",
            "maximum_nodes",
            "maximum_candidate_descriptors",
            "maximum_materialized_states",
        ):
            _exact_positive(getattr(self, name), name)
        _exact_positive(
            self.simulations_per_step, "simulations_per_step", allow_zero=True
        )
        if type(self.seed) is not int or not 0 <= self.seed <= 2**64 - 1:
            raise TypeError("seed must be an unsigned 64-bit exact integer")
        if type(self.version) is not str or self.version != FAST_SEARCH_CONFIG_VERSION:
            raise ValueError("fast search config version differs")
        resolved = {
            name: _finite(getattr(self, name), name)
            for name in (
                "c_puct",
                "gamma",
                "cycle_penalty",
                "dead_end_value",
                "widening_constant",
                "widening_alpha",
                "temperature",
            )
        }
        if resolved["c_puct"] < 0.0 or resolved["widening_constant"] <= 0.0:
            raise ValueError("PUCT/widening scales are outside their finite domain")
        if not 0.0 <= resolved["gamma"] <= 1.0:
            raise ValueError("gamma must lie in [0,1]")
        if not -1.0 <= resolved["cycle_penalty"] <= 1.0:
            raise ValueError("cycle_penalty must lie in [-1,1]")
        if not -1.0 <= resolved["dead_end_value"] <= 1.0:
            raise ValueError("dead_end_value must lie in [-1,1]")
        if not 0.0 <= resolved["widening_alpha"] <= 1.0:
            raise ValueError("widening_alpha must lie in [0,1]")
        if resolved["temperature"] < 0.0:
            raise ValueError("temperature must be non-negative")

    def to_record(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "c_puct": float(self.c_puct),
            "cycle_penalty": float(self.cycle_penalty),
            "dead_end_value": float(self.dead_end_value),
            "gamma": float(self.gamma),
            "initial_widening_width": self.initial_widening_width,
            "maximum_candidate_descriptors": self.maximum_candidate_descriptors,
            "maximum_candidates_per_node": self.maximum_candidates_per_node,
            "maximum_materialized_states": self.maximum_materialized_states,
            "maximum_nodes": self.maximum_nodes,
            "maximum_steps": self.maximum_steps,
            "seed": self.seed,
            "simulations_per_step": self.simulations_per_step,
            "temperature": float(self.temperature),
            "version": self.version,
            "widening_alpha": float(self.widening_alpha),
            "widening_constant": float(self.widening_constant),
        }

    @property
    def digest(self) -> bytes:
        payload = json.dumps(
            self.to_record(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return hashlib.sha256(payload).digest()


@dataclass(frozen=True)
class FastStepReceipt:
    """Selected edge and exact state transition from one decision step."""

    step_index: int
    before_digest: bytes
    action: SearchAction
    after_digest: bytes
    reward: float
    candidate_count: int
    root_visits: Tuple[Tuple[str, int], ...]

    def __post_init__(self) -> None:
        _exact_positive(self.step_index, "step_index", allow_zero=True)
        for name in ("before_digest", "after_digest"):
            value = getattr(self, name)
            if type(value) is not bytes or len(value) != 32:
                raise TypeError(f"{name} must be exact 32-byte data")
        fingerprint = self.action.fingerprint
        if type(fingerprint) is not bytes or len(fingerprint) != 32:
            raise TypeError("selected action fingerprint must be exact 32-byte data")
        object.__setattr__(self, "action", deepcopy(self.action))
        _finite(self.reward, "reward")
        _exact_positive(self.candidate_count, "candidate_count")
        if type(self.root_visits) is not tuple:
            raise TypeError("root visit receipt must be an exact tuple")
        if tuple(sorted(self.root_visits)) != self.root_visits:
            raise ValueError("root visit receipt must be sorted")
        for fingerprint_hex, visits in self.root_visits:
            if (
                type(fingerprint_hex) is not str
                or len(fingerprint_hex) != 64
                or any(character not in "0123456789abcdef" for character in fingerprint_hex)
            ):
                raise TypeError("root visit fingerprint must be lower-case SHA-256 hex")
            _exact_positive(visits, "root edge visits", allow_zero=True)

    def to_record(self) -> dict[str, object]:
        return {
            "action_fingerprint": self.action.fingerprint.hex(),
            "action_record": deepcopy(self.action.record),
            "after_digest": self.after_digest.hex(),
            "before_digest": self.before_digest.hex(),
            "candidate_count": self.candidate_count,
            "reward": float(self.reward),
            "root_visits": [list(item) for item in self.root_visits],
            "step_index": self.step_index,
        }


@dataclass(frozen=True)
class FastDecisionTreeReceipt:
    """Training-only retained-tree snapshot at one committed decision."""

    step_index: int
    root_node_key_digest: bytes
    root_state_digest: bytes
    selected_action_fingerprint: bytes
    ancestor_digests: Tuple[bytes, ...]
    simulations_completed_before: int
    simulations_completed_after: int
    remaining_budget: Tuple[Tuple[str, int], ...]
    diagnostics_before: SparseSearchDiagnostics
    diagnostics_after: SparseSearchDiagnostics
    tree: MCTSTreeSnapshot

    def __post_init__(self) -> None:
        _exact_positive(self.step_index, "step_index", allow_zero=True)
        for name in (
            "root_node_key_digest",
            "root_state_digest",
            "selected_action_fingerprint",
        ):
            value = getattr(self, name)
            if type(value) is not bytes or len(value) != 32:
                raise TypeError(f"{name} must be exact 32-byte data")
        if type(self.ancestor_digests) is not tuple or any(
            type(item) is not bytes or len(item) != 32
            for item in self.ancestor_digests
        ):
            raise TypeError("ancestor digests must be an exact tuple of SHA-256 data")
        if len(set(self.ancestor_digests)) != len(self.ancestor_digests):
            raise ValueError("ancestor digest history repeats")
        _exact_positive(
            self.simulations_completed_before,
            "simulations_completed_before",
            allow_zero=True,
        )
        _exact_positive(
            self.simulations_completed_after,
            "simulations_completed_after",
            allow_zero=True,
        )
        if self.simulations_completed_after < self.simulations_completed_before:
            raise ValueError("decision simulation index moved backwards")
        if type(self.remaining_budget) is not tuple:
            raise TypeError("remaining budget must be an exact tuple")
        names = []
        for name, value in self.remaining_budget:
            if type(name) is not str or not name:
                raise TypeError("remaining budget names must be text")
            _exact_positive(value, f"remaining budget {name}", allow_zero=True)
            names.append(name)
        if tuple(sorted(set(names))) != tuple(names):
            raise ValueError("remaining budget names must be sorted and unique")
        for name in ("diagnostics_before", "diagnostics_after"):
            diagnostic = getattr(self, name)
            if type(diagnostic) is not SparseSearchDiagnostics:
                raise TypeError(f"{name} has the wrong exact type")
            diagnostic.__post_init__()
        if (
            self.diagnostics_before.simulations_completed
            != self.simulations_completed_before
            or self.diagnostics_after.simulations_completed
            != self.simulations_completed_after
        ):
            raise ValueError("decision diagnostic simulation indices differ")
        cumulative_names = (
            "arena_states",
            "backup_edges",
            "candidates_enumerated",
            "candidates_scored",
            "cycle_leaves",
            "edges_widened",
            "horizon_leaves",
            "materialized_states",
            "max_depth",
            "no_action_leaves",
            "nodes",
            "provider_calls",
            "resource_exhaustions",
            "simulations_completed",
            "simulations_requested",
            "transition_calls",
        )
        if any(
            getattr(self.diagnostics_after, name)
            < getattr(self.diagnostics_before, name)
            for name in cumulative_names
        ):
            raise ValueError("decision cumulative diagnostic moved backwards")
        if type(self.tree) is not MCTSTreeSnapshot:
            raise TypeError("decision tree has the wrong exact type")
        self.tree.__post_init__()
        if self.tree.simulations_completed != self.simulations_completed_after:
            raise ValueError("decision/tree simulation indices differ")
        node_by_key = {node.node_key_digest: node for node in self.tree.nodes}
        try:
            root = node_by_key[self.root_node_key_digest]
        except KeyError as exc:
            raise ValueError("decision tree lacks its root node") from exc
        if root.state.digest != self.root_state_digest:
            raise ValueError("decision root state differs from retained tree")
        fingerprints = {
            candidate.action.fingerprint for candidate in root.candidates
        }
        if self.selected_action_fingerprint not in fingerprints:
            raise ValueError("selected action is absent from retained root domain")


@dataclass(frozen=True)
class FastSearchResult:
    """Replayable in-memory result of one finite fast solve."""

    initial_digest: bytes
    final_state: SparseExpression
    steps: Tuple[FastStepReceipt, ...]
    termination_reason: str
    success: bool
    censored: bool
    diagnostics: SparseSearchDiagnostics
    config: FastSearchConfig
    provider_token: str
    ruleset_version: str
    episode_transition_calls: int
    decision_trees: Tuple[FastDecisionTreeReceipt, ...] = ()
    version: str = FAST_SEARCH_RESULT_VERSION

    def __post_init__(self) -> None:
        if type(self.initial_digest) is not bytes or len(self.initial_digest) != 32:
            raise TypeError("initial digest must be exact 32-byte data")
        object.__setattr__(self, "final_state", snapshot_sparse_expression(self.final_state))
        if type(self.steps) is not tuple:
            raise TypeError("fast result steps must be an exact tuple")
        for index, step in enumerate(self.steps):
            if type(step) is not FastStepReceipt or step.step_index != index:
                raise ValueError("fast result step sequence is not contiguous")
        if self.steps:
            if self.steps[0].before_digest != self.initial_digest:
                raise ValueError("first step does not start at initial digest")
            for left, right in zip(self.steps, self.steps[1:]):
                if left.after_digest != right.before_digest:
                    raise ValueError("fast result state trace is discontinuous")
            if self.steps[-1].after_digest != self.final_state.digest:
                raise ValueError("last step does not end at final digest")
        elif self.initial_digest != self.final_state.digest:
            raise ValueError("empty fast result changed the input state")
        if self.termination_reason not in {
            TERMINATION_SOLVED,
            TERMINATION_NO_ACTIONS,
            TERMINATION_CYCLE,
            TERMINATION_HORIZON,
            TERMINATION_RESOURCE,
        }:
            raise ValueError("unknown fast termination reason")
        if type(self.success) is not bool or type(self.censored) is not bool:
            raise TypeError("success/censored must be exact booleans")
        if self.success != (self.termination_reason == TERMINATION_SOLVED):
            raise ValueError("success and termination reason differ")
        if self.censored != (self.termination_reason == TERMINATION_RESOURCE):
            raise ValueError("censor and termination reason differ")
        if type(self.diagnostics) is not SparseSearchDiagnostics:
            raise TypeError("fast result diagnostics have the wrong type")
        if type(self.config) is not FastSearchConfig:
            raise TypeError("fast result config has the wrong type")
        if type(self.provider_token) is not str or not self.provider_token:
            raise TypeError("provider token must be non-empty text")
        if type(self.ruleset_version) is not str or not self.ruleset_version:
            raise TypeError("ruleset version must be non-empty text")
        _exact_positive(
            self.episode_transition_calls,
            "episode_transition_calls",
            allow_zero=True,
        )
        if self.episode_transition_calls < len(self.steps):
            raise ValueError(
                "actual episode transition calls cannot be smaller than the "
                "published replay path"
            )
        if type(self.decision_trees) is not tuple:
            raise TypeError("decision tree receipts must be an exact tuple")
        if len(self.decision_trees) != len(self.steps):
            raise ValueError("decision tree receipts must align with published steps")
        for index, (tree, step) in enumerate(zip(self.decision_trees, self.steps)):
            if type(tree) is not FastDecisionTreeReceipt or tree.step_index != index:
                raise ValueError("decision tree receipt sequence is not contiguous")
            if (
                tree.root_state_digest != step.before_digest
                or tree.selected_action_fingerprint != step.action.fingerprint
            ):
                raise ValueError("decision tree receipt differs from selected step")
        if type(self.version) is not str or self.version != FAST_SEARCH_RESULT_VERSION:
            raise ValueError("fast search result version differs")

    @property
    def state_digest_trace(self) -> Tuple[bytes, ...]:
        return (self.initial_digest,) + tuple(step.after_digest for step in self.steps)

    def to_record(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "censored": self.censored,
            "config": self.config.to_record(),
            "config_sha256": self.config.digest.hex(),
            "diagnostics": {
                name: getattr(self.diagnostics, name)
                for name in self.diagnostics.__dataclass_fields__
            },
            "episode_transition_calls": self.episode_transition_calls,
            "final_digest": self.final_state.digest.hex(),
            "final_term_count": self.final_state.term_count,
            "initial_digest": self.initial_digest.hex(),
            "provider_token": self.provider_token,
            "published_path_transition_count": len(self.steps),
            "ruleset_version": self.ruleset_version,
            "state_digest_trace": [digest.hex() for digest in self.state_digest_trace],
            "steps": [step.to_record() for step in self.steps],
            "success": self.success,
            "termination_reason": self.termination_reason,
            "version": self.version,
        }


def _provider_token(provider: PolicyValueProvider) -> str:
    getter = getattr(provider, "version_token", None)
    token = getter() if callable(getter) else (type(provider).__name__, id(provider))
    return repr(token)


def _incumbent_key(state: SparseExpression) -> tuple[SparseComplexity, bytes]:
    """Return the target-blind total order used for publishable incumbents."""

    return SparseComplexity.of(state), state.digest


def _run_fast_search(
    state: SparseExpression,
    provider: PolicyValueProvider,
    *,
    config: FastSearchConfig | None = None,
    environment: SearchEnvironment | None = None,
    publish_best_incumbent: bool,
) -> FastSearchResult:
    """Run one finite search, optionally retaining its raw exploration tail.

    The public entry point always publishes the best replayable prefix.  The
    hybrid controller uses the raw tail privately so it can cross a temporary
    complexity increase, while independently retaining a safe handoff state.
    """

    resolved = config or FastSearchConfig()
    if type(resolved) is not FastSearchConfig:
        raise TypeError("config must have exact type FastSearchConfig")
    resolved.__post_init__()
    env = environment or SparseSimplificationEnv(
        max_steps=resolved.maximum_steps,
        maximum_candidates_per_node=resolved.maximum_candidates_per_node,
    )
    if env.max_steps != resolved.maximum_steps:
        raise ValueError("environment horizon differs from fast search config")
    mcts = SparseMCTS(
        env,
        provider,
        simulations=resolved.simulations_per_step,
        c_puct=resolved.c_puct,
        gamma=resolved.gamma,
        cycle_penalty=resolved.cycle_penalty,
        dead_end_value=resolved.dead_end_value,
        initial_width=resolved.initial_widening_width,
        widening_constant=resolved.widening_constant,
        widening_alpha=resolved.widening_alpha,
        seed=resolved.seed,
        limits=MCTSLimits(
            maximum_nodes=resolved.maximum_nodes,
            maximum_candidate_descriptors=resolved.maximum_candidate_descriptors,
            maximum_materialized_states=resolved.maximum_materialized_states,
        ),
    )
    current = mcts.prepare_for_search(snapshot_sparse_expression(state))
    initial_digest = current.digest
    incumbent = env.snapshot_state(current)
    incumbent_key = _incumbent_key(incumbent)
    incumbent_step_count = 0
    trace = [initial_digest]
    receipts: list[FastStepReceipt] = []
    decision_trees: list[FastDecisionTreeReceipt] = []
    termination = TERMINATION_HORIZON
    for step_index in range(resolved.maximum_steps):
        if env.is_solved(current):
            termination = TERMINATION_SOLVED
            break
        diagnostics_before = mcts.diagnostics()
        simulations_before = diagnostics_before.simulations_completed
        policy = mcts.search(
            current,
            step=step_index,
            temperature=resolved.temperature,
            ancestor_digests=trace,
        )
        action = policy.best_action
        if action is None:
            termination = policy.termination_reason or TERMINATION_NO_ACTIONS
            break
        before = current.digest
        tree_snapshot = mcts.tree_snapshot()
        root_node_key = mcts.node_key_digest(current, step=step_index)
        diagnostics_at_decision = mcts.diagnostics(current, step=step_index)
        transition = env.transition(current, action, step=step_index)
        current = env.snapshot_state(transition.state)
        # ``before`` is already preserved by the tree.  The arena returns a
        # detached exact snapshot rather than exposing its retained storage.
        root_visits = mcts.root_visit_record(
            env.snapshot_state(mcts.arena.get(before)),
            step=step_index,
        )
        receipts.append(
            FastStepReceipt(
                step_index=step_index,
                before_digest=before,
                action=action,
                after_digest=current.digest,
                reward=float(transition.reward),
                candidate_count=policy.total_candidates,
                root_visits=root_visits,
            )
        )
        decision_trees.append(
            FastDecisionTreeReceipt(
                step_index=step_index,
                root_node_key_digest=root_node_key,
                root_state_digest=before,
                selected_action_fingerprint=action.fingerprint,
                ancestor_digests=tuple(trace[:-1]),
                simulations_completed_before=simulations_before,
                simulations_completed_after=tree_snapshot.simulations_completed,
                remaining_budget=tuple(
                    sorted(
                        {
                            "candidate_descriptors": max(
                                resolved.maximum_candidate_descriptors
                                - diagnostics_at_decision.candidates_enumerated,
                                0,
                            ),
                            "fast_decisions": max(
                                resolved.maximum_steps - step_index - 1,
                                0,
                            ),
                            "materialized_states": max(
                                resolved.maximum_materialized_states
                                - diagnostics_at_decision.materialized_states,
                                0,
                            ),
                            "nodes": max(
                                resolved.maximum_nodes
                                - diagnostics_at_decision.nodes,
                                0,
                            ),
                            "simulations": max(
                                resolved.simulations_per_step
                                - (
                                    diagnostics_at_decision.simulations_completed
                                    - diagnostics_before.simulations_completed
                                ),
                                0,
                            ),
                        }.items()
                    )
                ),
                diagnostics_before=diagnostics_before,
                diagnostics_after=diagnostics_at_decision,
                tree=tree_snapshot,
            )
        )
        trace.append(current.digest)
        current_key = _incumbent_key(current)
        if current_key < incumbent_key:
            incumbent = env.snapshot_state(current)
            incumbent_key = current_key
            incumbent_step_count = len(receipts)
        if transition.success:
            termination = TERMINATION_SOLVED
            break
        if policy.censored_reason == TERMINATION_RESOURCE:
            termination = TERMINATION_RESOURCE
            break
        if transition.truncated:
            termination = TERMINATION_HORIZON
            break
    else:
        termination = TERMINATION_HORIZON
    diagnostics = mcts.diagnostics()
    if publish_best_incumbent:
        published_state = incumbent
        published_receipts = tuple(receipts[:incumbent_step_count])
        published_trees = tuple(decision_trees[:incumbent_step_count])
    else:
        published_state = current
        published_receipts = tuple(receipts)
        published_trees = tuple(decision_trees)
    return FastSearchResult(
        initial_digest=initial_digest,
        final_state=published_state,
        steps=published_receipts,
        termination_reason=termination,
        success=termination == TERMINATION_SOLVED,
        censored=termination == TERMINATION_RESOURCE,
        diagnostics=diagnostics,
        config=resolved,
        provider_token=_provider_token(provider),
        ruleset_version=env.ruleset_version,
        episode_transition_calls=len(receipts),
        decision_trees=published_trees,
    )


def run_fast_search(
    state: SparseExpression,
    provider: PolicyValueProvider,
    *,
    config: FastSearchConfig | None = None,
    environment: SearchEnvironment | None = None,
) -> FastSearchResult:
    """Run a finite search and publish its best exact-replayable prefix."""

    return _run_fast_search(
        state,
        provider,
        config=config,
        environment=environment,
        publish_best_incumbent=True,
    )


def run_fast_exploration(
    state: SparseExpression,
    provider: PolicyValueProvider,
    *,
    config: FastSearchConfig | None = None,
    environment: SearchEnvironment | None = None,
) -> FastSearchResult:
    """Return the full exact exploration trace for training-label collection.

    Unlike :func:`run_fast_search`, this result is not a solver incumbent and
    may end at a more complex state.  Every selected edge is nevertheless
    exact and fresh-replayable.  Consumers must not publish its final state as
    a simplification result or use it as an exact-fallback handoff.
    """

    return _run_fast_search(
        state,
        provider,
        config=config,
        environment=environment,
        publish_best_incumbent=False,
    )


simplify_fast = run_fast_search


__all__ = [
    "FAST_SEARCH_CONFIG_VERSION",
    "FAST_SEARCH_RESULT_VERSION",
    "FastSearchConfig",
    "FastDecisionTreeReceipt",
    "FastSearchResult",
    "FastStepReceipt",
    "run_fast_exploration",
    "run_fast_search",
    "simplify_fast",
]
