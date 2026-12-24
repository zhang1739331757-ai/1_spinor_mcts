"""Two-stage PositionModel trainer (pairwise action ranking + conditional bridge-value readout)."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, digest
from spinor_simplify.search.device import move_position_inputs, resolve_device
from spinor_simplify.search.gnn_models import (
    POSITION_SCHEMA,
    PositionModel,
    position_inputs,
    save_position_model,
    sha256_file,
)
from spinor_simplify.core.kernel.frontier import PRESENTATION, candidate_rank  # type: ignore


@dataclass(frozen=True)
class TrainingConfig:
    model_seed: int = 20261130
    width: int = 32
    policy_epochs: int = 16
    value_epochs: int = 12
    policy_lr: float = 0.002
    value_lr: float = 0.003
    curriculum_level_schedule: bool = True
    device: str = "auto"


def _hash_order(*keys: Any) -> int:
    return int(digest(list(keys))[:16], 16)


def _rank_row(row: dict[str, Any], prefix: str):
    return candidate_rank(
        row[f"{prefix}_C"],
        row[f"{prefix}_T"],
        source_C=row["source_C"],
        source_terms=row["source_T"],
        objective=PRESENTATION,
    )


def train_position_model(
    bridge_jsonl_path: str | Path,
    output_dir: str | Path,
    *,
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Train a ``PositionModel`` from a forward-certified bridge curriculum JSONL file.

    Stage 1 trains the GNN trunk + policy head using pairwise softplus ranking over
    certified action outcomes (ordered progressively by curriculum level when enabled).
    Stage 2 freezes the trunk/policy head and trains the conditional bridge-value
    head (``model.gain``) with binary cross-entropy on ``beats_root_and_direct``.
    """
    src_path = Path(bridge_jsonl_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config.model_seed)
    torch.set_num_threads(1)

    splits: dict[str, list[tuple[Any, list[tuple[int, int]], torch.Tensor, int, str]]] = {
        "train": [],
        "calibration": [],
    }
    identities: dict[str, set[str]] = {"train": set(), "calibration": set()}
    statuses: dict[str, Counter[str]] = {"train": Counter(), "calibration": Counter()}
    action_types: dict[str, Counter[str]] = {"train": Counter(), "calibration": Counter()}

    for line in src_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        state = json.loads(line)
        if state.get("dataset_kind") != "bridge_curriculum":
            raise ValueError("Trainer requires certified bridge_curriculum records")
        split = state["split"]
        if split not in splits:
            continue
        dag = CutDAG(state["source_dag"])
        if dag.digest != state["source_digest"]:
            raise ValueError("bridge state source digest mismatch")
        identities[split].add(dag.digest)

        for r in state["rows"]:
            statuses[split][r["status"]] += 1

        certified = [r for r in state["rows"] if r["status"] == "certified"]
        if not certified:
            continue

        order = [min(_rank_row(r, "action"), _rank_row(r, "action_tool")) for r in certified]
        pairs = [(a, b) for a in range(len(order)) for b in range(len(order)) if order[a] < order[b]]
        gains = [int(r["beats_root_and_direct"]) for r in certified]
        action_types[split].update(r["action_kind"] for r in certified)
        tensors = position_inputs(dag, [r["action"] for r in certified])
        splits[split].append(
            (tensors, pairs, torch.tensor(gains, dtype=torch.float32), int(state.get("level", 1)), state["family"])
        )

    if identities["train"] & identities["calibration"]:
        raise ValueError("overlapping states between train and calibration splits")
    if not splits["train"]:
        raise ValueError("No certified training states found in bridge curriculum")

    target_device = resolve_device(config.device)
    model = PositionModel(config.width).to(target_device)
    policy_params = [p for n, p in model.named_parameters() if not n.startswith("gain.")]
    opt_policy = torch.optim.Adam(policy_params, lr=config.policy_lr)

    levels = sorted({row[3] for row in splits["train"]})

    def scheduled_batches(epoch: int, total_epochs: int):
        pool = splits["train"]
        if config.curriculum_level_schedule and len(levels) > 1:
            # Progressively unlock harder curriculum levels across the first half of epochs
            frac = (epoch + 1) / max(1, (total_epochs + 1) // 2)
            unlocked = max(1, min(len(levels), int(frac * len(levels)) + 1))
            max_level = levels[unlocked - 1]
            pool = [r for r in pool if r[3] <= max_level]
        return sorted(pool, key=lambda r: _hash_order(config.model_seed, epoch, r[4], r[0][0].tolist()))

    # Stage 1: Pairwise policy ranking
    for epoch in range(config.policy_epochs):
        for tensors, pairs, _, _, _ in scheduled_batches(epoch, config.policy_epochs):
            if not pairs:
                continue
            logits, _ = model(move_position_inputs(tensors, target_device))
            left, right = zip(*pairs)
            loss = torch.nn.functional.softplus(logits[list(right)] - logits[list(left)]).mean()
            opt_policy.zero_grad()
            loss.backward()
            opt_policy.step()

    # Stage 2: Conditional bridge-value head (freeze trunk & policy head)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("gain."))
    opt_value = torch.optim.Adam(model.gain.parameters(), lr=config.value_lr)
    for epoch in range(config.value_epochs):
        for tensors, _, targets, _, _ in scheduled_batches(epoch, config.value_epochs):
            _, q = model(move_position_inputs(tensors, target_device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(q, targets.to(target_device))
            opt_value.zero_grad()
            loss.backward()
            opt_value.step()

    for param in model.parameters():
        param.requires_grad_(True)
    model.eval()

    def evaluate_split(subset):
        total = correct = ties = n_actions = positives = 0
        brier = 0.0
        with torch.no_grad():
            for tensors, pairs, labels, _, _ in subset:
                logits, q = model(move_position_inputs(tensors, target_device))
                logits_cpu = logits.detach().cpu()
                q_cpu = q.detach().cpu()
                brier += float(((q_cpu.sigmoid() - labels) ** 2).sum())
                n_actions += len(labels)
                positives += int(labels.sum())
                for a, b in pairs:
                    total += 1
                    correct += int(logits_cpu[a] > logits_cpu[b])
                    ties += int(logits_cpu[a] == logits_cpu[b])
        return {
            "certified_states": len(subset),
            "ranking_pairs": total,
            "rank_concordance": (correct + 0.5 * ties) / total if total else None,
            "value_positives": positives,
            "eligible_actions": n_actions,
            "value_brier": brier / n_actions if n_actions else None,
            "constant_half_brier": 0.25 if n_actions else None,
        }

    ckpt_path = save_position_model(
        model,
        out / "position_whole.pt",
        metadata={
            "curriculum_sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
            "training_config": asdict(config),
        },
    )
    report = {
        "schema": "spinor-position-training-report-v1",
        "model_schema": POSITION_SCHEMA,
        "checkpoint": str(ckpt_path),
        "weights_sha256": sha256_file(ckpt_path),
        "config": asdict(config),
        "unique_sources": {s: len(v) for s, v in identities.items()},
        "statuses": {s: dict(c) for s, c in statuses.items()},
        "action_types": {s: dict(c) for s, c in action_types.items()},
        "metrics": {s: evaluate_split(rows) for s, rows in splits.items()},
        "pretrained_weights_used": False,
        "reference_files_read": False,
        "physical_generalization_measured": False,
    }
    (out / "TRAINING.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
