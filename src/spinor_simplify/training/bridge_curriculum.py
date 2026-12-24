"""Forward-certified bridge curriculum generator for training GNN-MCTS policy-value bridging.

For each unlabeled source state, evaluates a balanced candidate action pool across
all four registered action families (``schouten.isolate``, ``momentum.signed-pair-v1``,
``collect_common_factor``, ``collect_common_denominator``) by comparing:
  1. Direct tools on root (``direct_only``)
  2. Candidate action alone (``action_only``)
  3. Candidate action followed by direct tools (``action_plus_tool``)

Every retained supervision row requires:
  - Independent step proof (``independent_step``)
  - Exact common-domain nonemptiness across all four states + original/intermediate guards
  - Zero reference answers, zero BCFW/CSW/Parke-Taylor templates, zero leaked trajectories
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, MetricUnavailable, cost, digest, extract_guards, metric
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.search.gnn_models import ACTION_KINDS
from spinor_simplify.core.kernel.core import apply, domain_with_coverage, independent_step  # type: ignore
from spinor_simplify.core.kernel.frontier import PRESENTATION, candidate_rank  # type: ignore
from spinor_egraph_mcts.domain_witness import common_point  # type: ignore


@dataclass(frozen=True)
class BridgeCurriculumConfig:
    seed: int = 20261130
    candidates_per_state: int = 8
    per_kind_quota: int = 2
    structural_limit: int = 12
    max_native_actions: int = 65536
    tool_seconds: float = 1.0
    allow_exact_chart: bool = False
    domain_audit_seconds: float = 2.0


def _action_kind(action: dict[str, Any]) -> str:
    return action["native"][0] if "native" in action else action["method"]


def select_balanced_candidates(
    dag: CutDAG,
    *,
    config: BridgeCurriculumConfig = BridgeCurriculumConfig(),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select up to ``candidates_per_state`` actions with balanced rule-family coverage."""
    actions, cov = domain_with_coverage(
        dag,
        maximum=config.max_native_actions,
        structural_limit=config.structural_limit,
    )
    ordered = sorted(actions, key=lambda a: digest([config.seed, dag.digest, a]))
    chosen: list[dict[str, Any]] = []
    for k in ACTION_KINDS:
        chosen.extend([a for a in ordered if _action_kind(a) == k][: config.per_kind_quota])
    seen = {digest(a) for a in chosen}
    chosen.extend(a for a in ordered if digest(a) not in seen)
    pool = chosen[: config.candidates_per_state]
    meta = {
        "total_legal": len(actions),
        "selected": len(pool),
        "by_kind": {k: sum(_action_kind(a) == k for a in actions) for k in ACTION_KINDS},
        "native_complete": cov["native_declared_domain_complete"],
    }
    return pool, meta


def _run_direct_probe(dag: CutDAG, config: BridgeCurriculumConfig) -> tuple[CutDAG, list[dict[str, Any]]]:
    deadline = time.monotonic() + config.tool_seconds
    tools = DirectDispatcher(
        deadline,
        allow_exact_chart=config.allow_exact_chart,
        leaf_schouten_seconds=config.tool_seconds * 0.4,
        leaf_momentum_seconds=config.tool_seconds * 0.4,
        leaf_chart_seconds=config.tool_seconds * 0.2,
    )
    stages: list[dict[str, Any]] = []
    end = tools.grouped_loop(dag, stages, max_rounds=2, step_seconds=config.tool_seconds * 0.4)
    if config.allow_exact_chart and time.monotonic() < deadline:
        end = tools.chart_step(end, stages, seconds=max(0.1, deadline - time.monotonic()))
    return end, stages


def probe_bridge_state(
    dag: CutDAG,
    *,
    split: str,
    level: int,
    family: str,
    index: int,
    config: BridgeCurriculumConfig = BridgeCurriculumConfig(),
) -> dict[str, Any]:
    """Probe one source state to produce certified forward bridge-supervision labels."""
    if any(n["type"] == "parameter" for n in dag.nodes):
        raise ValueError("bridge curriculum probes require parameter-free bracket DAGs")

    source_m = metric(dag, deadline=time.monotonic() + 2.0)
    if source_m["T"] is None:
        return {
            "schema": "spinor-bridge-curriculum-state-v1",
            "dataset_kind": "bridge_curriculum",
            "heldout_physical_generalization": False,
            "split": split,
            "level": level,
            "family": family,
            "index": index,
            "source_digest": dag.digest,
            "status": "skipped_metric_unavailable",
            "rows": [],
        }

    direct_end, _ = _run_direct_probe(dag, config)
    direct_m = metric(direct_end, deadline=time.monotonic() + 2.0)
    candidates, coverage = select_balanced_candidates(dag, config=config)
    base_guards = [CutDAG(g) for g in extract_guards(dag)]

    rows: list[dict[str, Any]] = []
    for action in candidates:
        row: dict[str, Any] = {
            "action": action,
            "action_kind": _action_kind(action),
            "action_digest": digest(action),
            "source_C": source_m["C"],
            "source_T": source_m["T"],
            "direct_C": direct_m["C"],
            "direct_T": direct_m["T"],
        }
        try:
            child = apply(dag, action)
            independent_step(dag, action, child)
            child_m = metric(child, deadline=time.monotonic() + 2.0)
            if child_m["T"] is None or direct_m["T"] is None:
                raise MetricUnavailable("incomplete T metric")

            child_tool_end, _ = _run_direct_probe(child, config)
            child_tool_m = metric(child_tool_end, deadline=time.monotonic() + 2.0)
            if child_tool_m["T"] is None:
                raise MetricUnavailable("incomplete child_tool T metric")

            # Certify common domain across all 4 states + original guards
            domain_res = common_point([], [dag, direct_end, child, child_tool_end], base_guards)
            if not domain_res.get("exact_common_domain_nonempty"):
                raise ValueError("common domain witness failed")

            rk_source = candidate_rank(
                source_m["C"], source_m["T"], source_C=source_m["C"], source_terms=source_m["T"], objective=PRESENTATION
            )
            rk_direct = candidate_rank(
                direct_m["C"], direct_m["T"], source_C=source_m["C"], source_terms=source_m["T"], objective=PRESENTATION
            )
            rk_action = candidate_rank(
                child_m["C"], child_m["T"], source_C=source_m["C"], source_terms=source_m["T"], objective=PRESENTATION
            )
            rk_bridge = candidate_rank(
                child_tool_m["C"],
                child_tool_m["T"],
                source_C=source_m["C"],
                source_terms=source_m["T"],
                objective=PRESENTATION,
            )
            best_after = min(rk_action, rk_bridge)
            baseline = min(rk_source, rk_direct)

            row.update(
                status="certified",
                action_C=child_m["C"],
                action_T=child_m["T"],
                action_tool_C=child_tool_m["C"],
                action_tool_T=child_tool_m["T"],
                unlocked_direct_tool=bool(rk_bridge < rk_action and rk_bridge < baseline),
                beats_root_and_direct=int(best_after < baseline),
                common_domain_conditions=domain_res["complete_nonzero_conditions"],
            )
        except Exception as exc:
            row.update(status="uncertified", reason=str(exc))
        rows.append(row)

    return {
        "schema": "spinor-bridge-curriculum-state-v1",
        "dataset_kind": "bridge_curriculum",
        "heldout_physical_generalization": False,
        "split": split,
        "level": level,
        "family": family,
        "index": index,
        "source_digest": dag.digest,
        "source_dag": dag.record,
        "coverage": coverage,
        "status": "complete",
        "rows": rows,
    }


def build_bridge_curriculum(
    synthetic_jsonl_path: str | Path,
    output_dir: str | Path,
    *,
    config: BridgeCurriculumConfig = BridgeCurriculumConfig(),
    max_states: int | None = None,
) -> dict[str, Any]:
    """Generate a forward-certified bridge curriculum dataset from an unlabeled synthetic curriculum."""
    src_path = Path(synthetic_jsonl_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    items = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_states is not None:
        items = items[:max_states]

    states: list[dict[str, Any]] = []
    train_digests: set[str] = set()
    cal_digests: set[str] = set()
    certified_rows = 0
    positive_bridges = 0

    for item in items:
        if item.get("dataset_kind") not in ("synthetic_curriculum", "unlabeled_source"):
            raise ValueError("Refusing to build bridge curriculum from non-compliant or answer-derived source")
        dag = CutDAG(item["source_dag"])
        if any(n["type"] == "parameter" for n in dag.nodes):
            continue
        state = probe_bridge_state(
            dag,
            split=item["split"],
            level=int(item.get("level", 1)),
            family=str(item.get("family", "unknown")),
            index=int(item.get("index", 0)),
            config=config,
        )
        if item["split"] == "train":
            train_digests.add(dag.digest)
        else:
            cal_digests.add(dag.digest)
        for r in state["rows"]:
            if r["status"] == "certified":
                certified_rows += 1
                positive_bridges += int(r.get("beats_root_and_direct", 0))
        states.append(state)

    if train_digests & cal_digests:
        raise RuntimeError("Train and calibration splits overlap in bridge curriculum")

    data_path = out / "bridge_curriculum.jsonl"
    with data_path.open("w", encoding="utf-8") as f:
        for st in states:
            f.write(json.dumps(st, sort_keys=True, separators=(",", ":")) + "\n")

    manifest = {
        "schema": "spinor-bridge-curriculum-manifest-v1",
        "dataset_kind": "bridge_curriculum",
        "heldout_physical_generalization": False,
        "source_curriculum": str(src_path),
        "config": asdict(config),
        "counts": {
            "states": len(states),
            "train_states": len(train_digests),
            "calibration_states": len(cal_digests),
            "certified_action_rows": certified_rows,
            "positive_bridge_unlocks": positive_bridges,
        },
        "data_file": data_path.name,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
    }
    (out / "BRIDGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
