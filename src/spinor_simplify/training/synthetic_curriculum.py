"""Graded synthetic curriculum generator for spinor-helicity expressions.

All generated samples are strictly forward-constructed algebraic structures
(never derived from saved physics benchmark answers) and are explicitly tagged
``dataset_kind='synthetic_curriculum'`` so they remain strictly separated from
unseen physical-family evaluations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, digest, metric, normalize
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore

CURRICULUM_LEVELS: dict[int, tuple[str, ...]] = {
    1: ("polynomial_blocks", "shared_denominators"),
    2: ("product_of_two_sums", "signed_contractions"),
    3: ("quotient_product_shell", "nested_sum_times_sum"),
    4: ("multi_composite_mix", "parameterized_blocks"),
}


@dataclass(frozen=True)
class SyntheticCurriculumConfig:
    seed: int = 20261130
    levels: tuple[int, ...] = (1, 2, 3)
    train_per_level: int = 24
    calibration_per_level: int = 8
    particle_counts: tuple[int, ...] = (5, 6)
    include_parameters: bool = False


def _hash_seed(*keys: Any) -> int:
    return int(digest(list(keys))[:16], 16)


def generate_synthetic_dag(family: str, index: int, *, seed: int = 20261130, particle_counts: tuple[int, ...] = (5, 6)) -> CutDAG:
    """Deterministically generate one raw synthetic spinor CutDAG for the requested family."""
    rng = random.Random(_hash_seed(seed, family, index))
    n = rng.choice(particle_counts)
    labels = [str(i) for i in range(1, n + 1)]
    base = CutDAG(
        {
            "schema": "spinor-factor-dag-v1",
            "labels": labels,
            "relations": [[1] * n],
            "references": [],
            "nodes": [{"type": "rational", "numerator": "0", "denominator": "1"}],
            "root": 0,
        }
    )
    b = Builder()

    def atom(kind: str | None = None, pair: tuple[str, str] | None = None) -> int:
        chosen_kind = kind or rng.choice(("a", "s"))
        p, q = pair if pair is not None else tuple(rng.sample(labels, 2))
        return b.intern({"type": "bracket", "kind": chosen_kind, "labels": sorted((p, q))})

    def mono() -> int:
        return b.mul(atom() for _ in range(rng.choice((1, 2, 2, 3))))

    def coeff() -> int:
        return b.rat(rng.choice((-3, -2, -1, 1, 2, 3)))

    def schouten_block() -> int:
        p, q, r, s = rng.sample(labels, 4)
        kind = rng.choice(("a", "s"))
        pairs = (((p, q), (r, s)), ((p, r), (q, s)), ((p, s), (q, r)))
        return b.add(
            b.mul([coeff(), atom(kind, a), atom(kind, c)])
            for a, c in rng.sample(pairs, rng.choice((2, 3)))
        )

    def shared_block(den: bool = False) -> int:
        common = atom()
        return b.add(
            b.mul([coeff(), mono(), b.power(common, -1) if den else common]) for _ in range(3)
        )

    def momentum_block() -> int:
        left, right = rng.sample(labels, 2)
        terms = [
            b.mul([coeff(), atom("a", (left, mid)), atom("s", (mid, right))])
            for mid in labels
            if mid not in (left, right)
        ]
        return b.add(terms + [shared_block()])

    if family == "polynomial_blocks":
        root = b.add([schouten_block(), shared_block()])
    elif family == "shared_denominators":
        root = b.add([shared_block(True), b.mul([schouten_block(), b.power(atom(), -1)])])
    elif family == "product_of_two_sums":
        root = b.mul([schouten_block(), shared_block()])
    elif family == "signed_contractions":
        root = momentum_block()
    elif family == "quotient_product_shell":
        root = b.mul([b.add([schouten_block(), shared_block()]), b.power(b.add([mono(), mono()]), -1)])
    elif family == "nested_sum_times_sum":
        root = b.add([b.mul([schouten_block(), b.add([mono(), mono()])]), shared_block(True)])
    elif family == "multi_composite_mix":
        den1 = b.power(b.add([mono(), mono()]), -1)
        den2 = b.power(b.add([mono(), mono()]), -1)
        root = b.add([b.mul([schouten_block(), den1]), b.mul([momentum_block(), den2])])
    elif family == "parameterized_blocks":
        p1 = b.intern({"type": "parameter", "name": "x1[1]"})
        p2 = b.intern({"type": "parameter", "name": "x1[2]"})
        root = b.add([b.mul([p1, schouten_block()]), b.mul([p2, momentum_block()])])
    else:
        raise ValueError(f"Unknown synthetic curriculum family: {family}")

    return normalize(b.export(base, root))


def build_synthetic_curriculum(
    output_dir: str | Path,
    config: SyntheticCurriculumConfig = SyntheticCurriculumConfig(),
) -> dict[str, Any]:
    """Generate a graded, split-disjoint synthetic curriculum dataset on disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_digests: set[str] = set()
    cal_digests: set[str] = set()
    records: list[dict[str, Any]] = []

    for level in config.levels:
        if level not in CURRICULUM_LEVELS:
            raise ValueError(f"Unsupported curriculum level: {level}")
        families = CURRICULUM_LEVELS[level]
        if not config.include_parameters:
            families = tuple(f for f in families if f != "parameterized_blocks")
            if not families:
                continue

        for split, count, salt in (
            ("train", config.train_per_level, 0),
            ("calibration", config.calibration_per_level, 100000),
        ):
            idx = 0
            produced = 0
            while produced < count and idx < count * 8:
                fam = families[idx % len(families)]
                dag = generate_synthetic_dag(
                    fam,
                    salt + idx,
                    seed=config.seed,
                    particle_counts=config.particle_counts,
                )
                idx += 1
                if dag.digest in train_digests or dag.digest in cal_digests:
                    continue
                m = metric(dag)
                if m["T"] is not None and m["T"] <= 1:
                    continue
                if split == "train":
                    train_digests.add(dag.digest)
                else:
                    cal_digests.add(dag.digest)
                records.append(
                    {
                        "schema": "spinor-synthetic-curriculum-item-v1",
                        "dataset_kind": "synthetic_curriculum",
                        "heldout_physical_generalization": False,
                        "split": split,
                        "level": level,
                        "family": fam,
                        "index": produced,
                        "source_digest": dag.digest,
                        "source_metric": m,
                        "source_dag": dag.record,
                    }
                )
                produced += 1

    if train_digests & cal_digests:
        raise RuntimeError("Train and calibration synthetic curriculum splits overlap")

    data_path = out / "synthetic_curriculum.jsonl"
    with data_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")

    manifest = {
        "schema": "spinor-synthetic-curriculum-manifest-v1",
        "dataset_kind": "synthetic_curriculum",
        "heldout_physical_generalization": False,
        "config": asdict(config),
        "counts": {
            "total": len(records),
            "train": len(train_digests),
            "calibration": len(cal_digests),
        },
        "data_file": data_path.name,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
