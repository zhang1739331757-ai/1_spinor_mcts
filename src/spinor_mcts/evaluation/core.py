"""Minimal paired fast-search evaluator used by later promotion gates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..core.ir import SparseExpression
from ..core.snapshots import snapshot_sparse_expression
from ..replay.search import SearchReplayReceipt, replay_fast_search
from ..search.protocols import PolicyValueProvider
from ..search.runner import FastSearchConfig, FastSearchResult, run_fast_search


EVALUATION_RESULT_VERSION = "spinor-paired-evaluation-result-v1"


@dataclass(frozen=True)
class SearchRunSummary:
    initial_digest: str
    final_digest: str
    initial_terms: int
    final_terms: int
    success: bool
    censored: bool
    termination_reason: str
    simulations_completed: int
    nodes: int
    candidates_enumerated: int
    materialized_states: int
    episode_transition_calls: int
    replay_semantic_digest: str

    @classmethod
    def from_result(
        cls,
        initial_terms: int,
        result: FastSearchResult,
        receipt: SearchReplayReceipt,
    ) -> "SearchRunSummary":
        return cls(
            initial_digest=result.initial_digest.hex(),
            final_digest=result.final_state.digest.hex(),
            initial_terms=initial_terms,
            final_terms=result.final_state.term_count,
            success=result.success,
            censored=result.censored,
            termination_reason=result.termination_reason,
            simulations_completed=result.diagnostics.simulations_completed,
            nodes=result.diagnostics.nodes,
            candidates_enumerated=result.diagnostics.candidates_enumerated,
            materialized_states=result.diagnostics.materialized_states,
            episode_transition_calls=result.episode_transition_calls,
            replay_semantic_digest=receipt.semantic_digest.hex(),
        )

    def to_record(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class EvaluationResult:
    """Versioned same-root/seed/budget parent-candidate comparison."""

    case_id: str
    seed: int
    config_sha256: str
    parent: SearchRunSummary
    candidate: SearchRunSummary
    version: str = EVALUATION_RESULT_VERSION

    def __post_init__(self) -> None:
        if type(self.case_id) is not str or not self.case_id:
            raise TypeError("case_id must be non-empty exact text")
        if type(self.seed) is not int or self.seed < 0:
            raise TypeError("evaluation seed must be a non-negative exact integer")
        if (
            type(self.config_sha256) is not str
            or len(self.config_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.config_sha256)
        ):
            raise TypeError("config_sha256 must be lower-case SHA-256 hex")
        if type(self.parent) is not SearchRunSummary or type(self.candidate) is not SearchRunSummary:
            raise TypeError("evaluation summaries have the wrong exact type")
        if self.parent.initial_digest != self.candidate.initial_digest:
            raise ValueError("paired runs did not use the same root")
        if self.parent.initial_terms != self.candidate.initial_terms:
            raise ValueError("paired runs did not use the same root term count")
        if self.version != EVALUATION_RESULT_VERSION:
            raise ValueError("evaluation result version differs")

    def to_record(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "candidate": self.candidate.to_record(),
            "case_id": self.case_id,
            "config_sha256": self.config_sha256,
            "parent": self.parent.to_record(),
            "seed": self.seed,
            "version": self.version,
        }


@runtime_checkable
class EvaluationProtocol(Protocol):
    def evaluate(
        self,
        root: SparseExpression,
        parent_provider: PolicyValueProvider,
        candidate_provider: PolicyValueProvider,
        *,
        config: FastSearchConfig,
        case_id: str,
    ) -> EvaluationResult: ...


class PairedEvaluator:
    """Run two providers on detached copies with identical finite settings."""

    def evaluate(
        self,
        root: SparseExpression,
        parent_provider: PolicyValueProvider,
        candidate_provider: PolicyValueProvider,
        *,
        config: FastSearchConfig,
        case_id: str,
    ) -> EvaluationResult:
        if type(config) is not FastSearchConfig:
            raise TypeError("paired evaluation requires an exact FastSearchConfig")
        first_root = snapshot_sparse_expression(root)
        second_root = snapshot_sparse_expression(root)
        parent_result = run_fast_search(
            first_root,
            parent_provider,
            config=config,
        )
        candidate_result = run_fast_search(
            second_root,
            candidate_provider,
            config=config,
        )
        parent_replay = replay_fast_search(root, parent_result)
        candidate_replay = replay_fast_search(root, candidate_result)
        result = EvaluationResult(
            case_id=case_id,
            seed=config.seed,
            config_sha256=config.digest.hex(),
            parent=SearchRunSummary.from_result(
                root.term_count, parent_result, parent_replay
            ),
            candidate=SearchRunSummary.from_result(
                root.term_count, candidate_result, candidate_replay
            ),
        )
        result.__post_init__()
        return result


__all__ = [
    "EVALUATION_RESULT_VERSION",
    "EvaluationProtocol",
    "EvaluationResult",
    "PairedEvaluator",
    "SearchRunSummary",
]
