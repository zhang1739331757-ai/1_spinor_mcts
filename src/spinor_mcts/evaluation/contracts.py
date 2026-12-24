"""Frozen task, dependency, execution, and paired-result contracts for M10."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any

from spinor_mcts.dataio.codecs.json import canonical_json_bytes
from spinor_mcts.search.runner import FastSearchConfig


TASK_SPEC_VERSION = "spinor-mcts-evaluation-task-v1"
ROLE_RESULT_VERSION = "spinor-mcts-evaluation-role-result-v1"
SUITE_RESULT_VERSION = "spinor-mcts-paired-suite-result-v1"
CHECKPOINT_IDENTITY_VERSION = "spinor-mcts-checkpoint-semantic-identity-v1"
MODEL_FREE_CLOSURE_DEPENDENCY = hashlib.sha256(
    b"spinor-mcts-model-free-closure-v1"
).hexdigest()

MODE_CLOSURE = "closure_only"
MODE_FULL_MCTS = "full_mcts"
MODES = (MODE_CLOSURE, MODE_FULL_MCTS)
ROLE_PARENT = "baseline_parent"
ROLE_CANDIDATE = "candidate_best"
ROLES = (ROLE_PARENT, ROLE_CANDIDATE)


class EvaluationContractError(ValueError):
    """Evaluation data violates an identity, pairing, or safety contract."""


def _sha256_record(value: Any) -> str:
    return hashlib.sha256(
        canonical_json_bytes(value, allow_floats=True)
    ).hexdigest()


def _digest(value: object, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise EvaluationContractError(f"{name} must be lowercase SHA-256 hex")
    return value


def _text(value: object, name: str) -> str:
    if type(value) is not str or not value:
        raise EvaluationContractError(f"{name} must be non-empty exact text")
    return value


def _exact_record(
    value: object,
    expected_fields: set[str],
    where: str,
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != expected_fields:
        raise EvaluationContractError(f"{where} fields differ")
    return dict(value)


@dataclass(frozen=True)
class FastOnlyBudgetProfile:
    """One frozen fast-search budget with immutable no-fallback flags."""

    profile_id: str
    base_config: FastSearchConfig
    exact_fallback_enabled: bool = False
    training_consumed: bool = False
    selection_consumed: bool = False
    version: str = "spinor-mcts-fast-only-evaluation-budget-v1"

    def __post_init__(self) -> None:
        _text(self.profile_id, "profile_id")
        if type(self.base_config) is not FastSearchConfig:
            raise EvaluationContractError("base_config must be FastSearchConfig")
        self.base_config.__post_init__()
        if self.base_config.seed != 0:
            raise EvaluationContractError(
                "the frozen base config must use seed=0; task specs supply the seed"
            )
        for name in (
            "exact_fallback_enabled",
            "training_consumed",
            "selection_consumed",
        ):
            if type(getattr(self, name)) is not bool:
                raise EvaluationContractError(f"{name} must be an exact boolean")
        if self.exact_fallback_enabled:
            raise EvaluationContractError("fast-only evaluation forbids exact fallback")
        if self.training_consumed or self.selection_consumed:
            raise EvaluationContractError(
                "FeynCalc evaluation cannot consume training or selection"
            )
        if self.version != "spinor-mcts-fast-only-evaluation-budget-v1":
            raise EvaluationContractError("unsupported budget profile version")

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        search = self.base_config.to_record()
        del search["seed"]
        return {
            "profile_id": self.profile_id,
            "fast_search": search,
            "exact_fallback_enabled": False,
            "training_consumed": False,
            "selection_consumed": False,
            "version": self.version,
        }

    @property
    def digest(self) -> str:
        return _sha256_record(self.to_record())

    def config_for_seed(self, seed: int) -> FastSearchConfig:
        if type(seed) is not int or not 0 <= seed <= 2**64 - 1:
            raise EvaluationContractError("task seed must be unsigned 64-bit int")
        return replace(self.base_config, seed=seed)


@dataclass(frozen=True)
class TaskSpec:
    suite_version: str
    case_id: str
    case_kind: str
    mode: str
    seed: int
    budget_profile_digest: str
    payload_status: str
    version: str = TASK_SPEC_VERSION

    def __post_init__(self) -> None:
        _text(self.suite_version, "suite_version")
        _text(self.case_id, "case_id")
        if self.case_kind not in {"physical_feyncalc", "internal_nonphysical"}:
            raise EvaluationContractError("unknown case_kind")
        if self.mode not in MODES:
            raise EvaluationContractError("unknown evaluation mode")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**64 - 1:
            raise EvaluationContractError("task seed must be unsigned 64-bit int")
        _digest(self.budget_profile_digest, "budget_profile_digest")
        if self.payload_status not in {"available", "missing_unreviewed"}:
            raise EvaluationContractError("unknown payload_status")
        if self.case_kind == "physical_feyncalc" and self.payload_status == "available":
            # This M10 repository contains no reviewed physical payload.  A
            # later manifest version must explicitly implement that release.
            raise EvaluationContractError(
                "physical payload cannot be marked available in the incomplete suite"
            )
        if self.version != TASK_SPEC_VERSION:
            raise EvaluationContractError("unsupported task spec version")

    @property
    def task_id(self) -> str:
        return _sha256_record(
            {
                "budget_profile_digest": self.budget_profile_digest,
                "case_id": self.case_id,
                "mode": self.mode,
                "seed": self.seed,
                "suite_version": self.suite_version,
                "version": self.version,
            }
        )

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "budget_profile_digest": self.budget_profile_digest,
            "case_id": self.case_id,
            "case_kind": self.case_kind,
            "mode": self.mode,
            "payload_status": self.payload_status,
            "seed": self.seed,
            "suite_version": self.suite_version,
            "task_id": self.task_id,
            "version": self.version,
        }

    @classmethod
    def from_record(cls, value: object) -> "TaskSpec":
        row = _exact_record(
            value,
            {
                "budget_profile_digest",
                "case_id",
                "case_kind",
                "mode",
                "payload_status",
                "seed",
                "suite_version",
                "task_id",
                "version",
            },
            "task spec",
        )
        claimed_task_id = row.pop("task_id")
        task = cls(**row)
        if claimed_task_id != task.task_id:
            raise EvaluationContractError("task_id preimage mismatch")
        return task


@dataclass(frozen=True)
class CheckpointSemanticIdentity:
    """All non-path inputs that can change one provider's model behavior."""

    parameter_sha256: str
    model_contract_sha256: str
    architecture_sha256: str
    feature_schema_sha256: str
    action_schema_sha256: str
    rules_schema_sha256: str
    reward_schema_sha256: str
    value_target_contract_sha256: str
    non_tensor_config_sha256: str
    inference_contract_sha256: str
    authentic_checkpoint: bool
    version: str = CHECKPOINT_IDENTITY_VERSION

    def __post_init__(self) -> None:
        for name in (
            "parameter_sha256",
            "model_contract_sha256",
            "architecture_sha256",
            "feature_schema_sha256",
            "action_schema_sha256",
            "rules_schema_sha256",
            "reward_schema_sha256",
            "value_target_contract_sha256",
            "non_tensor_config_sha256",
            "inference_contract_sha256",
        ):
            _digest(getattr(self, name), name)
        if type(self.authentic_checkpoint) is not bool:
            raise EvaluationContractError(
                "authentic_checkpoint must be an exact boolean"
            )
        if self.version != CHECKPOINT_IDENTITY_VERSION:
            raise EvaluationContractError("unsupported checkpoint identity version")

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "action_schema_sha256": self.action_schema_sha256,
            "architecture_sha256": self.architecture_sha256,
            "authentic_checkpoint": self.authentic_checkpoint,
            "feature_schema_sha256": self.feature_schema_sha256,
            "inference_contract_sha256": self.inference_contract_sha256,
            "model_contract_sha256": self.model_contract_sha256,
            "non_tensor_config_sha256": self.non_tensor_config_sha256,
            "parameter_sha256": self.parameter_sha256,
            "reward_schema_sha256": self.reward_schema_sha256,
            "rules_schema_sha256": self.rules_schema_sha256,
            "value_target_contract_sha256": self.value_target_contract_sha256,
            "version": self.version,
        }

    @classmethod
    def from_model_contract(
        cls,
        contract: object,
        *,
        inference_contract_sha256: str,
        authentic_checkpoint: bool,
    ) -> "CheckpointSemanticIdentity":
        """Bind an M7 contract without loading Torch or checkpoint tensors."""

        # Local import keeps the evaluation contract independent of every
        # optional numeric stack.  ModelContract itself is a pure-data module.
        from spinor_mcts.models.contracts import ModelContract

        if type(contract) is not ModelContract:
            raise EvaluationContractError("contract must be an M7 ModelContract")
        contract.__post_init__()
        identity = cls(
            parameter_sha256=contract.parameter_sha256,
            model_contract_sha256=contract.digest,
            architecture_sha256=contract.architecture.digest,
            feature_schema_sha256=contract.feature_schema.digest,
            action_schema_sha256=contract.action_schema_digest,
            rules_schema_sha256=contract.rules_schema_digest,
            reward_schema_sha256=contract.reward_schema_digest,
            value_target_contract_sha256=contract.value_target_contract_digest,
            non_tensor_config_sha256=_sha256_record(contract.non_tensor_config),
            inference_contract_sha256=inference_contract_sha256,
            authentic_checkpoint=authentic_checkpoint,
        )
        identity.__post_init__()
        return identity

    @property
    def semantic_digest(self) -> str:
        return _sha256_record(self.to_record())


def execution_id(
    task: TaskSpec,
    *,
    effective_search_config_digest: str,
    model_dependency_digest: str,
) -> str:
    task.__post_init__()
    _digest(effective_search_config_digest, "effective_search_config_digest")
    _digest(model_dependency_digest, "model_dependency_digest")
    return _sha256_record(
        {
            "effective_search_config_digest": effective_search_config_digest,
            "model_dependency_digest": model_dependency_digest,
            "task_id": task.task_id,
            "version": "spinor-mcts-evaluation-execution-v1",
        }
    )


def role_result_id(
    task: TaskSpec,
    *,
    role: str,
    model_dependency_digest: str,
) -> str:
    task.__post_init__()
    if role not in ROLES:
        raise EvaluationContractError("unknown checkpoint role")
    _digest(model_dependency_digest, "model_dependency_digest")
    return _sha256_record(
        {
            "checkpoint_role": role,
            "model_dependency_digest": model_dependency_digest,
            "task_id": task.task_id,
            "version": "spinor-mcts-evaluation-role-result-id-v1",
        }
    )


@dataclass(frozen=True)
class RoleResult:
    task: TaskSpec
    checkpoint_role: str
    model_dependency_digest: str
    effective_search_config_digest: str
    execution_id: str | None
    role_result_id: str
    status: str
    outcome: str | None
    censor_reason: str | None
    reference_status: str
    reference_revealed_after_replay: bool
    fresh_replay_verified: bool
    fallback_invocations: int
    training_consumed: bool
    selection_consumed: bool
    metrics: dict[str, Any]
    physical_success_claim: bool = False
    version: str = ROLE_RESULT_VERSION

    def __post_init__(self) -> None:
        if type(self.task) is not TaskSpec:
            raise EvaluationContractError("task must be TaskSpec")
        self.task.__post_init__()
        if self.checkpoint_role not in ROLES:
            raise EvaluationContractError("unknown checkpoint_role")
        _digest(self.model_dependency_digest, "model_dependency_digest")
        _digest(
            self.effective_search_config_digest,
            "effective_search_config_digest",
        )
        expected_role_id = role_result_id(
            self.task,
            role=self.checkpoint_role,
            model_dependency_digest=self.model_dependency_digest,
        )
        if self.role_result_id != expected_role_id:
            raise EvaluationContractError("role_result_id preimage mismatch")
        if self.status not in {"completed", "missing_benchmark"}:
            raise EvaluationContractError("unknown role result status")
        if self.status == "missing_benchmark":
            if self.execution_id is not None or self.outcome is not None:
                raise EvaluationContractError(
                    "a missing benchmark cannot claim an execution or outcome"
                )
            if self.reference_status != "missing_unreviewed":
                raise EvaluationContractError(
                    "missing benchmark reference status is inconsistent"
                )
            if self.reference_revealed_after_replay or self.fresh_replay_verified:
                raise EvaluationContractError(
                    "a missing benchmark cannot claim replay or reference reveal"
                )
        else:
            _digest(self.execution_id, "execution_id")
            expected_execution_id = execution_id(
                self.task,
                effective_search_config_digest=self.effective_search_config_digest,
                model_dependency_digest=self.model_dependency_digest,
            )
            if self.execution_id != expected_execution_id:
                raise EvaluationContractError("execution_id preimage mismatch")
            if self.outcome not in {"success", "proven_failure", "censored"}:
                raise EvaluationContractError("completed result has invalid outcome")
            if not self.fresh_replay_verified:
                raise EvaluationContractError("completed result requires fresh replay")
            if not self.reference_revealed_after_replay:
                raise EvaluationContractError(
                    "completed result must reveal reference only after replay"
                )
            if self.reference_status not in {"matched", "mismatched"}:
                raise EvaluationContractError(
                    "completed result has invalid reference status"
                )
        if self.outcome == "censored" and not self.censor_reason:
            raise EvaluationContractError("censored result requires censor_reason")
        if self.outcome != "censored" and self.censor_reason is not None:
            raise EvaluationContractError(
                "only a censored result may carry censor_reason"
            )
        if type(self.fallback_invocations) is not int or self.fallback_invocations != 0:
            raise EvaluationContractError("fast-only fallback_invocations must be zero")
        for name in (
            "training_consumed",
            "selection_consumed",
            "fresh_replay_verified",
            "reference_revealed_after_replay",
            "physical_success_claim",
        ):
            if type(getattr(self, name)) is not bool:
                raise EvaluationContractError(f"{name} must be exact boolean")
        if self.training_consumed or self.selection_consumed:
            raise EvaluationContractError(
                "evaluation cannot consume training or selection"
            )
        if self.physical_success_claim:
            raise EvaluationContractError(
                "the incomplete M10 suite cannot make physical success claims"
            )
        if type(self.metrics) is not dict:
            raise EvaluationContractError("metrics must be a JSON object")
        canonical_json_bytes(self.metrics, allow_floats=True)
        if self.version != ROLE_RESULT_VERSION:
            raise EvaluationContractError("unsupported role result version")

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "censor_reason": self.censor_reason,
            "checkpoint_role": self.checkpoint_role,
            "effective_search_config_digest": self.effective_search_config_digest,
            "execution_id": self.execution_id,
            "fallback_invocations": self.fallback_invocations,
            "fresh_replay_verified": self.fresh_replay_verified,
            "metrics": self.metrics,
            "model_dependency_digest": self.model_dependency_digest,
            "outcome": self.outcome,
            "physical_success_claim": self.physical_success_claim,
            "reference_revealed_after_replay": self.reference_revealed_after_replay,
            "reference_status": self.reference_status,
            "role_result_id": self.role_result_id,
            "selection_consumed": self.selection_consumed,
            "status": self.status,
            "task": self.task.to_record(),
            "training_consumed": self.training_consumed,
            "version": self.version,
        }

    @classmethod
    def from_record(cls, value: object) -> "RoleResult":
        row = _exact_record(
            value,
            {
                "censor_reason",
                "checkpoint_role",
                "effective_search_config_digest",
                "execution_id",
                "fallback_invocations",
                "fresh_replay_verified",
                "metrics",
                "model_dependency_digest",
                "outcome",
                "physical_success_claim",
                "reference_revealed_after_replay",
                "reference_status",
                "role_result_id",
                "selection_consumed",
                "status",
                "task",
                "training_consumed",
                "version",
            },
            "role result",
        )
        row["task"] = TaskSpec.from_record(row["task"])
        if type(row["metrics"]) is not dict:
            raise EvaluationContractError("role result metrics must be an object")
        row["metrics"] = dict(row["metrics"])
        return cls(**row)


@dataclass(frozen=True)
class PairedSuiteResult:
    suite_version: str
    suite_kind: str
    task_specs: tuple[TaskSpec, ...]
    role_results: tuple[RoleResult, ...]
    version: str = SUITE_RESULT_VERSION

    def __post_init__(self) -> None:
        _text(self.suite_version, "suite_version")
        if self.suite_kind not in {"feyncalc_physical", "internal_nonphysical"}:
            raise EvaluationContractError("unknown suite_kind")
        if type(self.task_specs) is not tuple or type(self.role_results) is not tuple:
            raise EvaluationContractError("suite records must be exact tuples")
        if not self.task_specs:
            raise EvaluationContractError("suite must contain task specs")
        task_by_id: dict[str, TaskSpec] = {}
        for task in self.task_specs:
            if type(task) is not TaskSpec:
                raise EvaluationContractError("task spec has wrong exact type")
            task.__post_init__()
            if task.suite_version != self.suite_version:
                raise EvaluationContractError("task suite version mismatch")
            if task.task_id in task_by_id:
                raise EvaluationContractError("duplicate task_id")
            task_by_id[task.task_id] = task
        if len({task.budget_profile_digest for task in self.task_specs}) != 1:
            raise EvaluationContractError(
                "one paired suite must use one frozen budget profile"
            )
        if self.suite_kind == "feyncalc_physical" and len(self.task_specs) != 24:
            raise EvaluationContractError(
                "the frozen physical contract must contain exactly 24 task specs"
            )
        if self.suite_kind == "feyncalc_physical":
            physical_by_case: dict[str, list[TaskSpec]] = {}
            for task in self.task_specs:
                physical_by_case.setdefault(task.case_id, []).append(task)
            if len(physical_by_case) != 6:
                raise EvaluationContractError(
                    "the frozen physical contract must contain six cases"
                )
            closure_seed: int | None = None
            full_seed_set: frozenset[int] | None = None
            for tasks in physical_by_case.values():
                closure = [task for task in tasks if task.mode == MODE_CLOSURE]
                full = [task for task in tasks if task.mode == MODE_FULL_MCTS]
                if len(closure) != 1 or len(full) != 3:
                    raise EvaluationContractError(
                        "each physical case requires one closure and three MCTS tasks"
                    )
                if closure_seed is None:
                    closure_seed = closure[0].seed
                elif closure[0].seed != closure_seed:
                    raise EvaluationContractError(
                        "physical cases must share one closure-only seed"
                    )
                current_full_seeds = frozenset(task.seed for task in full)
                if len(current_full_seeds) != 3:
                    raise EvaluationContractError(
                        "each physical case requires three unique MCTS seeds"
                    )
                if full_seed_set is None:
                    full_seed_set = current_full_seeds
                elif current_full_seeds != full_seed_set:
                    raise EvaluationContractError(
                        "physical cases must share the three frozen MCTS seeds"
                    )
        expected_kind = (
            "physical_feyncalc"
            if self.suite_kind == "feyncalc_physical"
            else "internal_nonphysical"
        )
        if any(task.case_kind != expected_kind for task in self.task_specs):
            raise EvaluationContractError("suite and task case kinds differ")
        grouped: dict[str, list[RoleResult]] = {task_id: [] for task_id in task_by_id}
        seen_role_ids: set[str] = set()
        for result in self.role_results:
            if type(result) is not RoleResult:
                raise EvaluationContractError("role result has wrong exact type")
            result.__post_init__()
            if result.task.task_id not in task_by_id:
                raise EvaluationContractError("role result references unknown task")
            if result.task != task_by_id[result.task.task_id]:
                raise EvaluationContractError(
                    "role result task differs from its canonical task spec"
                )
            if result.role_result_id in seen_role_ids:
                raise EvaluationContractError("duplicate role_result_id")
            seen_role_ids.add(result.role_result_id)
            grouped[result.task.task_id].append(result)
        for task_id, pair in grouped.items():
            if len(pair) != 2 or {row.checkpoint_role for row in pair} != set(ROLES):
                raise EvaluationContractError(
                    f"task {task_id} lacks one complete candidate/parent pair"
                )
            task = task_by_id[task_id]
            if len({row.effective_search_config_digest for row in pair}) != 1:
                raise EvaluationContractError(
                    "paired roles must share one effective search configuration"
                )
            if task.mode == MODE_CLOSURE:
                if any(
                    row.model_dependency_digest != MODEL_FREE_CLOSURE_DEPENDENCY
                    for row in pair
                ):
                    raise EvaluationContractError(
                        "closure-only roles must use the model-free dependency"
                    )
                execution_ids = {row.execution_id for row in pair}
                if len(execution_ids) != 1:
                    raise EvaluationContractError(
                        "closure-only roles must share one physical execution"
                    )
        if self.version != SUITE_RESULT_VERSION:
            raise EvaluationContractError("unsupported suite result version")

    def to_record(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "role_results": [result.to_record() for result in self.role_results],
            "suite_kind": self.suite_kind,
            "suite_version": self.suite_version,
            "task_specs": [task.to_record() for task in self.task_specs],
            "version": self.version,
        }

    @classmethod
    def from_record(cls, value: object) -> "PairedSuiteResult":
        row = _exact_record(
            value,
            {
                "role_results",
                "suite_kind",
                "suite_version",
                "task_specs",
                "version",
            },
            "paired suite result",
        )
        if type(row["task_specs"]) is not list:
            raise EvaluationContractError("suite task_specs must be an array")
        if type(row["role_results"]) is not list:
            raise EvaluationContractError("suite role_results must be an array")
        row["task_specs"] = tuple(
            TaskSpec.from_record(item) for item in row["task_specs"]
        )
        row["role_results"] = tuple(
            RoleResult.from_record(item) for item in row["role_results"]
        )
        return cls(**row)


__all__ = [
    "CHECKPOINT_IDENTITY_VERSION",
    "CheckpointSemanticIdentity",
    "EvaluationContractError",
    "FastOnlyBudgetProfile",
    "MODE_CLOSURE",
    "MODE_FULL_MCTS",
    "MODEL_FREE_CLOSURE_DEPENDENCY",
    "PairedSuiteResult",
    "ROLE_CANDIDATE",
    "ROLE_PARENT",
    "ROLE_RESULT_VERSION",
    "ROLES",
    "RoleResult",
    "SUITE_RESULT_VERSION",
    "TASK_SPEC_VERSION",
    "TaskSpec",
    "execution_id",
    "role_result_id",
]
