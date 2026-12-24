"""Two-phase target-blind paired suites and denominator-aware aggregation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from spinor_mcts.dataio.codecs.json import canonical_json_bytes
from spinor_mcts.rewrite.closure import reduce_until_plateau, replay_closure
from spinor_mcts.rewrite.identities import SHIH_CORE_RULESET
from spinor_mcts.search.protocols import PolicyValueProvider

from .benchmark import (
    BenchmarkManifest,
    ReplayCompletionToken,
    SealedReferenceStore,
    load_internal_roots,
)
from .contracts import (
    MODE_CLOSURE,
    MODE_FULL_MCTS,
    MODEL_FREE_CLOSURE_DEPENDENCY,
    ROLE_CANDIDATE,
    ROLE_PARENT,
    ROLES,
    CheckpointSemanticIdentity,
    FastOnlyBudgetProfile,
    PairedSuiteResult,
    RoleResult,
    TaskSpec,
    execution_id,
    role_result_id,
)
from .core import EvaluationResult, PairedEvaluator, SearchRunSummary


class SuiteEvaluationError(ValueError):
    """A suite cannot preserve pairing, replay, or reference isolation."""


def _record_sha(value: Any) -> str:
    return hashlib.sha256(
        canonical_json_bytes(value, allow_floats=True)
    ).hexdigest()


def _effective_config_digest(
    task: TaskSpec, budget: FastOnlyBudgetProfile
) -> str:
    if task.budget_profile_digest != budget.digest:
        raise SuiteEvaluationError("task and budget profile digests differ")
    if task.mode == MODE_FULL_MCTS:
        return budget.config_for_seed(task.seed).digest.hex()
    return _record_sha(
        {
            "budget_profile_digest": budget.digest,
            "mode": MODE_CLOSURE,
            "ruleset": SHIH_CORE_RULESET,
            "seed": task.seed,
            "version": "spinor-mcts-model-free-closure-config-v1",
        }
    )


def _closure_replay_digest(root_digest: str, result: Any) -> str:
    rounds = []
    for round_ in result.rounds:
        rounds.append(
            {
                "action_count": round_.action_count,
                "after_digest": round_.after_digest.hex(),
                "before_digest": round_.before_digest.hex(),
                "improving_action_count": round_.improving_action_count,
                "round_index": round_.round_index,
                "selected_fingerprints": [
                    candidate.fingerprint.hex() for candidate in round_.selected
                ],
            }
        )
    return _record_sha(
        {
            "final_digest": result.expression.digest.hex(),
            "root_digest": root_digest,
            "rounds": rounds,
            "version": "spinor-mcts-closure-fresh-replay-v1",
        }
    )


@dataclass(frozen=True)
class _ClosureExecution:
    task: TaskSpec
    effective_config_digest: str
    final_digest: str
    initial_digest: str
    initial_terms: int
    final_terms: int
    scan_count: int
    applied_actions: int
    replay_digest: str


@dataclass(frozen=True)
class _FullExecution:
    task: TaskSpec
    effective_config_digest: str
    evaluation: EvaluationResult


def _missing_role_result(
    task: TaskSpec,
    *,
    role: str,
    dependency: str,
    config_digest: str,
) -> RoleResult:
    return RoleResult(
        task=task,
        checkpoint_role=role,
        model_dependency_digest=dependency,
        effective_search_config_digest=config_digest,
        execution_id=None,
        role_result_id=role_result_id(
            task, role=role, model_dependency_digest=dependency
        ),
        status="missing_benchmark",
        outcome=None,
        censor_reason=None,
        reference_status="missing_unreviewed",
        reference_revealed_after_replay=False,
        fresh_replay_verified=False,
        fallback_invocations=0,
        training_consumed=False,
        selection_consumed=False,
        metrics={
            "missing_reason": "physical_payload_missing_unreviewed",
            "observational_metrics": {
                "status": "missing",
                "value": None,
            },
        },
    )


def _closure_metrics(
    execution: _ClosureExecution,
    *,
    target_digest: str,
    target_terms: int,
) -> dict[str, Any]:
    matched = execution.final_digest == target_digest
    return {
        "initial_digest": execution.initial_digest,
        "final_digest": execution.final_digest,
        "initial_terms": execution.initial_terms,
        "final_terms": execution.final_terms,
        "term_ratio": execution.final_terms / max(execution.initial_terms, 1),
        "strict_improvement": execution.final_terms < execution.initial_terms,
        "target_match": matched,
        "target_term_count": target_terms,
        "simulations_completed": 0,
        "nodes": 0,
        "candidates_enumerated": 0,
        "materialized_states": 0,
        "episode_transition_calls": 0,
        "closure_scans": execution.scan_count,
        "closure_actions": execution.applied_actions,
        "wall_seconds": {"status": "not_instrumented", "value": None},
        "peak_rss_bytes": {"status": "not_instrumented", "value": None},
    }


def _full_metrics(
    summary: SearchRunSummary,
    *,
    target_digest: str,
    target_terms: int,
) -> dict[str, Any]:
    return {
        "initial_digest": summary.initial_digest,
        "final_digest": summary.final_digest,
        "initial_terms": summary.initial_terms,
        "final_terms": summary.final_terms,
        "term_ratio": summary.final_terms / max(summary.initial_terms, 1),
        "strict_improvement": summary.final_terms < summary.initial_terms,
        "target_match": summary.final_digest == target_digest,
        "target_term_count": target_terms,
        "search_success": summary.success,
        "termination_reason": summary.termination_reason,
        "simulations_completed": summary.simulations_completed,
        "nodes": summary.nodes,
        "candidates_enumerated": summary.candidates_enumerated,
        "materialized_states": summary.materialized_states,
        "episode_transition_calls": summary.episode_transition_calls,
        "replay_semantic_digest": summary.replay_semantic_digest,
        "wall_seconds": {"status": "not_instrumented", "value": None},
        "peak_rss_bytes": {"status": "not_instrumented", "value": None},
    }


def _completed_role_result(
    task: TaskSpec,
    *,
    role: str,
    dependency: str,
    config_digest: str,
    metrics: dict[str, Any],
) -> RoleResult:
    matched = metrics["target_match"] is True
    if matched:
        outcome = "success"
        censor_reason = None
        reference_status = "matched"
    else:
        outcome = "censored"
        termination = metrics.get("termination_reason", "closure_plateau")
        censor_reason = f"operational_budget_miss:{termination}"
        reference_status = "mismatched"
    return RoleResult(
        task=task,
        checkpoint_role=role,
        model_dependency_digest=dependency,
        effective_search_config_digest=config_digest,
        execution_id=execution_id(
            task,
            effective_search_config_digest=config_digest,
            model_dependency_digest=dependency,
        ),
        role_result_id=role_result_id(
            task, role=role, model_dependency_digest=dependency
        ),
        status="completed",
        outcome=outcome,
        censor_reason=censor_reason,
        reference_status=reference_status,
        reference_revealed_after_replay=True,
        fresh_replay_verified=True,
        fallback_invocations=0,
        training_consumed=False,
        selection_consumed=False,
        metrics=metrics,
    )


class FeynCalcSuiteEvaluator:
    """Run search/replay for every task, then reveal sealed references once."""

    def __init__(
        self,
        manifest: BenchmarkManifest,
        budget: FastOnlyBudgetProfile,
        *,
        paired_evaluator: PairedEvaluator | None = None,
    ) -> None:
        if type(manifest) is not BenchmarkManifest:
            raise TypeError("manifest must be BenchmarkManifest")
        if type(budget) is not FastOnlyBudgetProfile:
            raise TypeError("budget must be FastOnlyBudgetProfile")
        manifest.__post_init__()
        budget.__post_init__()
        self.manifest = manifest
        self.budget = budget
        self.paired_evaluator = paired_evaluator or PairedEvaluator()

    def missing_physical_suite(
        self,
        *,
        parent_checkpoint: CheckpointSemanticIdentity,
        candidate_checkpoint: CheckpointSemanticIdentity,
    ) -> PairedSuiteResult:
        """Return the full 24/48 contract without opening absent payloads."""

        parent_checkpoint.__post_init__()
        candidate_checkpoint.__post_init__()
        tasks = self.manifest.task_specs(self.budget, physical=True)
        rows: list[RoleResult] = []
        for task in tasks:
            config_digest = _effective_config_digest(task, self.budget)
            for role, checkpoint in (
                (ROLE_PARENT, parent_checkpoint),
                (ROLE_CANDIDATE, candidate_checkpoint),
            ):
                dependency = (
                    MODEL_FREE_CLOSURE_DEPENDENCY
                    if task.mode == MODE_CLOSURE
                    else checkpoint.semantic_digest
                )
                rows.append(
                    _missing_role_result(
                        task,
                        role=role,
                        dependency=dependency,
                        config_digest=config_digest,
                    )
                )
        return PairedSuiteResult(
            suite_version=self.manifest.suite_version,
            suite_kind="feyncalc_physical",
            task_specs=tasks,
            role_results=tuple(rows),
        )

    def evaluate_internal(
        self,
        parent_provider: PolicyValueProvider,
        candidate_provider: PolicyValueProvider,
        *,
        parent_checkpoint: CheckpointSemanticIdentity,
        candidate_checkpoint: CheckpointSemanticIdentity,
        reference_store: SealedReferenceStore | None = None,
    ) -> PairedSuiteResult:
        """Run the two project-authored nonphysical cases as a plumbing smoke."""

        parent_checkpoint.__post_init__()
        candidate_checkpoint.__post_init__()
        roots = load_internal_roots(self.manifest)
        tasks = self.manifest.task_specs(self.budget, physical=False)
        sealed = reference_store or SealedReferenceStore(
            self.manifest.root / self.manifest.reference_store_path,
            expected_sha256=self.manifest.reference_store_sha256,
        )

        closure_executions: dict[str, _ClosureExecution] = {}
        full_executions: dict[str, _FullExecution] = {}
        replay_digests_by_case: dict[str, list[str]] = {
            case.case_id: [] for case in self.manifest.internal_cases
        }

        # Phase 1: every search and every fresh replay completes while the
        # sealed reference store remains unopened.
        for task in tasks:
            root = roots[task.case_id]
            config_digest = _effective_config_digest(task, self.budget)
            if task.mode == MODE_CLOSURE:
                closure = reduce_until_plateau(root)
                replayed = replay_closure(root, closure)
                if replayed.digest != closure.expression.digest:
                    raise SuiteEvaluationError("closure fresh replay differs")
                replay_digest = _closure_replay_digest(root.digest.hex(), closure)
                closure_executions[task.task_id] = _ClosureExecution(
                    task=task,
                    effective_config_digest=config_digest,
                    final_digest=closure.expression.digest.hex(),
                    initial_digest=root.digest.hex(),
                    initial_terms=root.term_count,
                    final_terms=closure.expression.term_count,
                    scan_count=closure.scan_count,
                    applied_actions=closure.applied_action_count,
                    replay_digest=replay_digest,
                )
                replay_digests_by_case[task.case_id].append(replay_digest)
            else:
                config = self.budget.config_for_seed(task.seed)
                evaluated = self.paired_evaluator.evaluate(
                    root,
                    parent_provider,
                    candidate_provider,
                    config=config,
                    case_id=task.case_id,
                )
                if evaluated.config_sha256 != config_digest:
                    raise SuiteEvaluationError(
                        "M5 evaluator config digest differs from task contract"
                    )
                full_executions[task.task_id] = _FullExecution(
                    task=task,
                    effective_config_digest=config_digest,
                    evaluation=evaluated,
                )
                replay_digests_by_case[task.case_id].extend(
                    (
                        evaluated.parent.replay_semantic_digest,
                        evaluated.candidate.replay_semantic_digest,
                    )
                )

        # Phase 2: only now may references be opened.  One reveal per case is
        # shared by its four already-replayed task specs.
        references: dict[str, dict[str, Any]] = {}
        for case_id, replay_digests in replay_digests_by_case.items():
            if len(replay_digests) != 7:
                raise SuiteEvaluationError(
                    "each internal case requires one closure and six MCTS replay receipts"
                )
            references[case_id] = sealed.reveal(
                case_id,
                completion=ReplayCompletionToken(
                    case_id=case_id,
                    replay_digests=tuple(replay_digests),
                ),
            )

        rows: list[RoleResult] = []
        for task in tasks:
            reference = references[task.case_id]
            if task.mode == MODE_CLOSURE:
                execution = closure_executions[task.task_id]
                metrics = _closure_metrics(
                    execution,
                    target_digest=reference["target_digest"],
                    target_terms=reference["target_term_count"],
                )
                for role in ROLES:
                    rows.append(
                        _completed_role_result(
                            task,
                            role=role,
                            dependency=MODEL_FREE_CLOSURE_DEPENDENCY,
                            config_digest=execution.effective_config_digest,
                            metrics=dict(metrics),
                        )
                    )
            else:
                execution = full_executions[task.task_id]
                for role, checkpoint, summary in (
                    (
                        ROLE_PARENT,
                        parent_checkpoint,
                        execution.evaluation.parent,
                    ),
                    (
                        ROLE_CANDIDATE,
                        candidate_checkpoint,
                        execution.evaluation.candidate,
                    ),
                ):
                    rows.append(
                        _completed_role_result(
                            task,
                            role=role,
                            dependency=checkpoint.semantic_digest,
                            config_digest=execution.effective_config_digest,
                            metrics=_full_metrics(
                                summary,
                                target_digest=reference["target_digest"],
                                target_terms=reference["target_term_count"],
                            ),
                        )
                    )
        return PairedSuiteResult(
            suite_version=self.manifest.suite_version,
            suite_kind="internal_nonphysical",
            task_specs=tasks,
            role_results=tuple(rows),
        )


def aggregate_suite(result: PairedSuiteResult) -> dict[str, Any]:
    """Aggregate without mixing task, role, case, pair, and physical grains."""

    result.__post_init__()
    case_ids = sorted({task.case_id for task in result.task_specs})
    closure_tasks = [task for task in result.task_specs if task.mode == MODE_CLOSURE]
    full_tasks = [task for task in result.task_specs if task.mode == MODE_FULL_MCTS]
    completed = [row for row in result.role_results if row.status == "completed"]
    missing = [row for row in result.role_results if row.status == "missing_benchmark"]
    completed_by_role = {
        role: [row for row in completed if row.checkpoint_role == role]
        for role in ROLES
    }
    outcome_counts = {
        role: {
            outcome: sum(row.outcome == outcome for row in completed_by_role[role])
            for outcome in ("success", "proven_failure", "censored")
        }
        for role in ROLES
    }
    censor_reasons: dict[str, dict[str, int]] = {role: {} for role in ROLES}
    for role in ROLES:
        for row in completed_by_role[role]:
            if row.censor_reason is not None:
                censor_reasons[role][row.censor_reason] = (
                    censor_reasons[role].get(row.censor_reason, 0) + 1
                )

    by_task: dict[str, list[RoleResult]] = {}
    for row in result.role_results:
        by_task.setdefault(row.task.task_id, []).append(row)
    complete_full_pairs = [
        pair
        for pair in by_task.values()
        if pair[0].task.mode == MODE_FULL_MCTS
        and len(pair) == 2
        and all(row.status == "completed" for row in pair)
    ]
    paired_deltas = []
    for pair in complete_full_pairs:
        role_map = {row.checkpoint_role: row for row in pair}
        parent = role_map[ROLE_PARENT]
        candidate = role_map[ROLE_CANDIDATE]
        paired_deltas.append(
            {
                "task_id": parent.task.task_id,
                "case_id": parent.task.case_id,
                "seed": parent.task.seed,
                "success_delta": int(candidate.outcome == "success")
                - int(parent.outcome == "success"),
                "final_terms_delta": candidate.metrics["final_terms"]
                - parent.metrics["final_terms"],
                "nodes_delta": candidate.metrics["nodes"] - parent.metrics["nodes"],
                "candidates_enumerated_delta": candidate.metrics[
                    "candidates_enumerated"
                ]
                - parent.metrics["candidates_enumerated"],
            }
        )

    expected_unique_ids: set[str] = set()
    for row in result.role_results:
        expected_unique_ids.add(
            execution_id(
                row.task,
                effective_search_config_digest=row.effective_search_config_digest,
                model_dependency_digest=row.model_dependency_digest,
            )
        )
    observed_unique_ids = {
        row.execution_id for row in completed if row.execution_id is not None
    }
    complete_case_ids = {
        case_id
        for case_id in case_ids
        if all(
            row.status == "completed"
            for row in result.role_results
            if row.task.case_id == case_id
        )
    }
    paired_conclusion = (
        "descriptive_complete"
        if len(complete_full_pairs) == len(full_tasks)
        else "insufficient_evidence"
    )
    return {
        "suite_version": result.suite_version,
        "suite_kind": result.suite_kind,
        "status": "complete" if not missing else "missing_benchmark",
        "denominators": {
            "closure_only_unique_executions": {
                "aggregation_grain": "unique_execution",
                "expected": len(closure_tasks),
                "observed": len(
                    {
                        row.execution_id
                        for row in completed
                        if row.task.mode == MODE_CLOSURE
                    }
                ),
            },
            "full_mcts_per_role": {
                role: {
                    "aggregation_grain": "role_task",
                    "expected": len(full_tasks),
                    "observed": sum(
                        row.task.mode == MODE_FULL_MCTS
                        for row in completed_by_role[role]
                    ),
                }
                for role in ROLES
            },
            "paired_full_mcts": {
                "aggregation_grain": "paired_task_id",
                "expected": len(full_tasks),
                "observed": len(complete_full_pairs),
            },
            "role_overall": {
                role: {
                    "aggregation_grain": "role_task",
                    "expected": len(result.task_specs),
                    "observed": len(completed_by_role[role]),
                }
                for role in ROLES
            },
            "case_level": {
                "aggregation_grain": "case_after_seed_reduction",
                "expected": len(case_ids),
                "observed": len(complete_case_ids),
            },
            "unique_execution_work": {
                "aggregation_grain": "unique_execution_id",
                "expected": len(expected_unique_ids),
                "observed": len(observed_unique_ids),
            },
        },
        "outcomes_by_role": outcome_counts,
        "censor_reasons_by_role": censor_reasons,
        "missing_role_rows": len(missing),
        "paired_conclusion": paired_conclusion,
        "paired_deltas": paired_deltas,
        "selection_consumed": False,
        "training_consumed": False,
        "fallback_invocations": 0,
        "physical_success_claim": False,
    }


def role_results_jsonl_bytes(result: PairedSuiteResult) -> bytes:
    """Serialize one canonical, finite JSONL record per paired role row."""

    result.__post_init__()
    return b"".join(
        canonical_json_bytes(row.to_record(), allow_floats=True) + b"\n"
        for row in result.role_results
    )


__all__ = [
    "FeynCalcSuiteEvaluator",
    "SuiteEvaluationError",
    "aggregate_suite",
    "role_results_jsonl_bytes",
]
