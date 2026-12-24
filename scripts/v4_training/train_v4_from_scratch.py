#!/usr/bin/env python3
"""Reproducible Zero-to-V4-Champion End-to-End Training Pipeline.

Trains `PositionModelV4` (Graph + Term/Candidate Transformer + Horizon-Conditioned Value Head,
893,187 parameters) completely from scratch (random initialization, zero target/reference leakage):

  Stage 1: Synthesize 6-family multi-point (n=4..7) & multi-relation (1/2/3/4-vertex loop-cut)
           algebraic plateau curriculum + 12-plateau Arena validation suite.
  Stage 2: Train V4-Gen0 from scratch (auto-detects in-process CUDA, system CUDA Python worker,
           or CPU fallback with zero duplicate virtual environments).
  Stage 3: Run G generations of Weakness-Targeted Policy-Adversarial Full-Trajectory Self-Play:
           - Diagnoses weakest families on calibration set
           - Applies policy-adversarial scrambling (sampling low-prior deceptive expansions)
           - Collects full horizon-3 MCTS trajectories (root + intermediate depths)
           - Retrains challenger on GPU/CPU with horizon-conditioned value supervision
           - Strict 12-plateau Arena Gate: promotes challenger ONLY on real MCTS gain!
  Stage 4: Seals Champion checkpoint (`models/best/position_whole.pt`), `ARENA_LOG.json`,
           and `RUN_MANIFEST.json`, with optional post-training unseen-physics smoke solve
           using AlphaZero root exploration (T=1.5, Dir(0.3, eps=0.25)) + GPU inference.

Usage examples:
  # 2-minute end-to-end smoke test (verifies entire pipeline from random weights -> Champion)
  python3 scripts/v4_training/train_v4_from_scratch.py --preset smoke

  # Standard recipe (reproduces the verified 1,800-state, 3-gen V4-Best Champion in ~35 min on RTX 4060)
  python3 scripts/v4_training/train_v4_from_scratch.py --preset standard --out-dir ./my_v4_run

  # Frontier scaled-up recipe (2,760 states, 4 generations)
  python3 scripts/v4_training/train_v4_from_scratch.py --preset full --out-dir ./my_v4_full
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
OPT_SRC = HERE.parents[1] / "src"
if str(OPT_SRC) not in sys.path:
    sys.path.insert(0, str(OPT_SRC))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from spinor_simplify.search.gpu_worker import find_cuda_python
import run_v4_alphazero as az


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "train_per_family": 18,
        "cal_per_family": 6,
        "generations": 1,
        "selfplay_tasks": 18,
        "epochs_gen0": 3,
        "epochs_iter": 2,
        "lr_gen0": 1.0e-3,
        "lr_iter": [5.0e-4],
    },
    "standard": {
        "train_per_family": 250,
        "cal_per_family": 50,
        "generations": 3,
        "selfplay_tasks": 132,
        "epochs_gen0": 12,
        "epochs_iter": 8,
        "lr_gen0": 1.0e-3,
        "lr_iter": [5.0e-4, 3.5e-4, 2.5e-4],
    },
    "full": {
        "train_per_family": 400,
        "cal_per_family": 60,
        "generations": 4,
        "selfplay_tasks": 180,
        "epochs_gen0": 15,
        "epochs_iter": 10,
        "lr_gen0": 1.0e-3,
        "lr_iter": [5.0e-4, 3.5e-4, 2.5e-4, 1.8e-4],
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_trainer_python(device_pref: str, gpu_python: str | None) -> tuple[str, str]:
    """Select (python_executable, device_flag) for gpu_train_v4.py without creating new venvs."""
    pref = device_pref.strip().lower()
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if pref == "cpu":
        return sys.executable, "cpu"
    if pref == "mps":
        if not has_mps:
            raise RuntimeError("Requested --device mps, but Apple Metal MPS is not available in this Python.")
        return sys.executable, "mps"
    if torch.cuda.is_available():
        return sys.executable, "cuda"
    py = find_cuda_python(gpu_python)
    if py:
        return py, "cuda"
    if pref == "cuda":
        raise RuntimeError(
            "Requested --device cuda, but neither the active Python nor any discovered system Python has CUDA PyTorch. "
            "Pass --gpu-python /path/to/cuda-python or --device cpu."
        )
    if has_mps:
        return sys.executable, "mps"
    return sys.executable, "cpu"


def invoke_trainer(
    *,
    trainer_py: str,
    device_flag: str,
    train_pts: list[Path],
    cal_pt: Path,
    out_dir: Path,
    tag: str,
    init_ckpt: Path | None,
    epochs: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    cmd = [
        trainer_py,
        str(HERE / "gpu_train_v4.py"),
        "--train-pt",
        *[str(p) for p in train_pts],
        "--cal-pt",
        str(cal_pt),
        "--out-dir",
        str(out_dir),
        "--tag",
        tag,
        "--epochs",
        str(epochs),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--device",
        device_flag,
    ]
    if init_ckpt is not None:
        cmd.extend(["--init-ckpt", str(init_ckpt)])
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "TRAINING_V4.json").read_text(encoding="utf-8"))


def run_optional_eval(
    *,
    input_packet: Path,
    model_dir: Path,
    eval_out_dir: Path,
    device: str,
    horizon: int,
) -> dict[str, Any]:
    from spinor_simplify.config import load_preset
    from spinor_simplify.core.packet import load_packet
    from spinor_simplify.solver import Simplifier

    pkt = load_packet(str(input_packet))
    base = load_preset("cascade_gnn_default")
    cfg = dataclasses.replace(
        base,
        model_dir=str(model_dir),
        device=device,
        total_seconds=120.0,
        verify_after_solve=True,
        verify_seconds=45.0,
        search=dataclasses.replace(
            base.search,
            enabled=True,
            mode="learned",
            policy="position",
            value="whole_gain",
            horizon=horizon,
            structural_limit=24,
            max_rounds=5,
            round_seconds=15.0,
            root_visits_per_round=40,
            device=device,
            root_prior_temperature=1.5,
            root_dirichlet_alpha=0.3,
            root_dirichlet_epsilon=0.25,
            consistent_tree_value=True,
        ),
    )
    t0 = time.perf_counter()
    res = Simplifier(cfg).simplify(pkt, output_dir=eval_out_dir, verify=True)
    attr = res.attribution
    audit = res.audit or {}
    return {
        "input": str(input_packet),
        "source": attr["source"],
        "after_direct": attr["after_direct"],
        "endpoint": attr["endpoint"],
        "search_dT": int(attr["after_direct"]["T"] - attr["endpoint"]["T"]),
        "search_dC": int(attr["after_direct"]["C"] - attr["endpoint"]["C"]),
        "real_gnn_forwards": int(attr["search_attribution"]["real_gnn_forwards"]),
        "accepted": bool(audit.get("accepted", False)),
        "exact_common_domain_nonempty": bool(audit.get("exact_common_domain_nonempty", False)),
        "wall_s": round(time.perf_counter() - t0, 2),
        "output_dir": str(eval_out_dir),
    }


def collect_external_digests(paths: list[Path]) -> set[str]:
    """Load DAG digests from any excluded benchmark files or directories."""
    from spinor_simplify.core.dag import CutDAG

    digests: set[str] = set()
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.json")))
            files.extend(sorted(p.rglob("*.json.gz")))
            files.extend(sorted(p.rglob("*.jsonl")))
            files.extend(sorted(p.rglob("*.jsonl.gz")))
        elif p.is_file():
            files.append(p)
    for f in files:
        try:
            raw = f.read_bytes()
            if raw.startswith(b"\x1f\x8b"):
                raw = gzip.decompress(raw)
            text = raw.decode("utf-8")
            if f.name.endswith(".jsonl") or f.name.endswith(".jsonl.gz"):
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    dr = obj.get("source_dag", obj)
                    if isinstance(dr, dict) and "nodes" in dr:
                        digests.add(CutDAG(dr).digest)
            else:
                obj = json.loads(text)
                if isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            dr = item.get("source_dag", item)
                            if isinstance(dr, dict) and "nodes" in dr:
                                digests.add(CutDAG(dr).digest)
                elif isinstance(obj, dict):
                    dr = obj.get("source_dag", obj)
                    if isinstance(dr, dict) and "nodes" in dr:
                        digests.add(CutDAG(dr).digest)
        except Exception:
            continue
    return digests


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train PositionModelV4 from scratch to an Arena-gated Champion.")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="standard")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for data/, models/, and manifests (default: runs/v4_<preset>).",
    )
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=6, help="CPU worker processes for curriculum & self-play.")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--gpu-python", type=str, default=None, help="Optional CUDA Python interpreter path (e.g. /usr/bin/python3).")
    ap.add_argument("--train-per-family", type=int, default=None)
    ap.add_argument("--cal-per-family", type=int, default=None)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--selfplay-tasks", type=int, default=None)
    ap.add_argument("--epochs-gen0", type=int, default=None)
    ap.add_argument("--epochs-iter", type=int, default=None)
    ap.add_argument("--tree-only", action="store_true", help="Restrict synthetic curriculum, self-play, and arena strictly to single-relation tree-level families (excluding loop-cut topologies).")
    ap.add_argument("--exclude-inputs", type=Path, action="append", default=[], help="Files or directories of held-out/test packets whose DAG digests must be excluded from all training, calibration, arena, and self-play splits.")
    ap.add_argument("--resume", action="store_true", help="Reuse existing data/gen checkpoints in --out-dir if present.")
    ap.add_argument("--eval-input", type=Path, default=None, help="Optional unseen input packet JSON to test Champion after training.")
    ap.add_argument("--eval-horizon", type=int, default=3, help="Lookahead horizon for --eval-input (3 or 4).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    p = dict(PRESETS[args.preset])
    train_per_fam = args.train_per_family if args.train_per_family is not None else p["train_per_family"]
    cal_per_fam = args.cal_per_family if args.cal_per_family is not None else p["cal_per_family"]
    generations = args.generations if args.generations is not None else p["generations"]
    sp_tasks = args.selfplay_tasks if args.selfplay_tasks is not None else p["selfplay_tasks"]
    epochs_gen0 = args.epochs_gen0 if args.epochs_gen0 is not None else p["epochs_gen0"]
    epochs_iter = args.epochs_iter if args.epochs_iter is not None else p["epochs_iter"]
    lr_gen0 = float(p["lr_gen0"])
    lr_schedule = list(p["lr_iter"])

    out_root = (args.out_dir if args.out_dir is not None else Path("runs") / f"v4_{args.preset}").resolve()
    data_dir = out_root / "data"
    models_root = out_root / "models"
    best_dir = models_root / "best"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    families = az.TREE_FAMILIES if args.tree_only else az.FAMILIES
    external_forbidden = collect_external_digests(args.exclude_inputs)
    trainer_py, device_flag = resolve_trainer_python(args.device, args.gpu_python)
    t_start = time.perf_counter()

    print("========================================================================", flush=True)
    print(f"[ZERO-TO-V4] preset={args.preset} | tree_only={args.tree_only} | out_dir={out_root}", flush=True)
    print(f"[ZERO-TO-V4] curriculum={train_per_fam}+{cal_per_fam}/family x {len(families)} families | generations={generations} | sp_tasks={sp_tasks}", flush=True)
    print(f"[ZERO-TO-V4] trainer_py={trainer_py} | device={device_flag} | workers={args.workers} | seed={args.seed} | excluded_external={len(external_forbidden)}", flush=True)
    print("========================================================================", flush=True)

    # Stage 1: Synthetic curriculum + Arena suite (strictly split-isolated)
    train_pt = data_dir / "train_bridge_v4.pt"
    cal_pt = data_dir / "cal_bridge_v4.pt"
    arena_path = data_dir / "arena_suite_12.json"
    if not (args.resume and train_pt.is_file() and cal_pt.is_file()):
        az.build_v4_curriculum(
            data_dir,
            train_per_fam=train_per_fam,
            cal_per_fam=cal_per_fam,
            seed=args.seed,
            workers=args.workers,
            families=families,
            forbidden_digests=external_forbidden,
        )
    else:
        print(f"[STAGE 1] Reusing existing curriculum at {data_dir}", flush=True)

    train_digests = {x["source_digest"] for x in torch.load(train_pt, map_location="cpu", weights_only=False)}
    cal_digests = {x["source_digest"] for x in torch.load(cal_pt, map_location="cpu", weights_only=False)}
    if train_digests & cal_digests:
        raise RuntimeError("Train and calibration splits overlap")
    if (train_digests | cal_digests) & external_forbidden:
        raise RuntimeError("Train or calibration split overlaps with excluded external inputs")

    arena_per_family = 3 if args.tree_only else 2
    arena_suite = az.build_arena_suite(
        arena_path,
        families=families,
        per_family=arena_per_family,
        forbidden_digests=train_digests | cal_digests | external_forbidden,
    )
    arena_digests = {az.CutDAG(x["source_dag"]).digest for x in arena_suite}
    sp_forbidden = cal_digests | arena_digests | external_forbidden

    # Stage 2: Train V4-Gen0 completely from scratch (init_ckpt=None)
    gen0_dir = models_root / "gen0"
    if args.resume and (gen0_dir / "position_whole.pt").is_file() and (gen0_dir / "TRAINING_V4.json").is_file():
        rep0 = json.loads((gen0_dir / "TRAINING_V4.json").read_text(encoding="utf-8"))
        print(f"[STAGE 2] Reusing existing Gen0 ({rep0['cal_metrics']['rank_concordance']})", flush=True)
    else:
        rep0 = invoke_trainer(
            trainer_py=trainer_py,
            device_flag=device_flag,
            train_pts=[train_pt],
            cal_pt=cal_pt,
            out_dir=gen0_dir,
            tag="V4-Gen0",
            init_ckpt=None,
            epochs=epochs_gen0,
            lr=lr_gen0,
            seed=args.seed,
        )

    shutil.copy2(gen0_dir / "position_whole.pt", best_dir / "position_whole.pt")
    champ_dir = gen0_dir
    champ_rep = rep0

    # Stage 3: Multi-generation Weakness-Targeted Adversarial Self-Play + Arena Gating
    sp_pts: list[Path] = []
    arena_log: list[dict[str, Any]] = []
    for gen_id in range(1, generations + 1):
        sp_file = data_dir / f"selfplay_v4_gen{gen_id}.pt"
        if not (args.resume and sp_file.is_file()):
            az.collect_weakness_selfplay(
                champ_dir,
                champ_rep["cal_metrics"],
                sp_file,
                gen_id=gen_id,
                total_tasks=sp_tasks,
                seed=args.seed + 200 + gen_id * 31,
                workers=args.workers,
                families=families,
                forbidden_digests=sp_forbidden,
            )
        else:
            print(f"[STAGE 3 Gen{gen_id}] Reusing existing self-play pack {sp_file}", flush=True)
            sp_loaded = {x["source_digest"] for x in torch.load(sp_file, map_location="cpu", weights_only=False)}
            if sp_loaded & sp_forbidden:
                raise RuntimeError(f"Reused self-play pack {sp_file} overlaps with calibration/arena/excluded digests")
        sp_pts.append(sp_file)

        chal_dir = models_root / f"gen{gen_id}"
        lr_g = lr_schedule[min(gen_id - 1, len(lr_schedule) - 1)]
        if args.resume and (chal_dir / "position_whole.pt").is_file() and (chal_dir / "TRAINING_V4.json").is_file():
            chal_rep = json.loads((chal_dir / "TRAINING_V4.json").read_text(encoding="utf-8"))
        else:
            chal_rep = invoke_trainer(
                trainer_py=trainer_py,
                device_flag=device_flag,
                train_pts=[train_pt, *sp_pts],
                cal_pt=cal_pt,
                out_dir=chal_dir,
                tag=f"V4-Gen{gen_id}",
                init_ckpt=champ_dir / "position_whole.pt",
                epochs=epochs_iter,
                lr=lr_g,
                seed=args.seed + 20 + gen_id,
            )

        promoted, arena_res = az.run_arena_gate(champ_dir, chal_dir, arena_suite, workers=args.workers)
        arena_log.append(
            {
                "gen": gen_id,
                "challenger": f"V4-Gen{gen_id}",
                "cal_metrics": chal_rep["cal_metrics"],
                **arena_res,
            }
        )
        if promoted:
            print(f"  >>> PROMOTED V4-Gen{gen_id} as new Arena Champion!", flush=True)
            champ_dir = chal_dir
            champ_rep = chal_rep
            shutil.copy2(chal_dir / "position_whole.pt", best_dir / "position_whole.pt")
        else:
            print(f"  >>> RETAINED previous Champion ({champ_dir.name}).", flush=True)

    (best_dir / "ARENA_LOG.json").write_text(
        json.dumps({"champion": champ_dir.name, "rounds": arena_log}, indent=2) + "\n",
        encoding="utf-8",
    )

    eval_report = None
    if args.eval_input is not None:
        eval_dev = "cuda" if device_flag == "cuda" else "cpu"
        print(f"\n[STAGE 4] Running post-training unseen eval on {args.eval_input} (device={eval_dev}, h={args.eval_horizon})...", flush=True)
        eval_report = run_optional_eval(
            input_packet=args.eval_input,
            model_dir=best_dir,
            eval_out_dir=out_root / "eval_smoke",
            device=eval_dev,
            horizon=args.eval_horizon,
        )
        print(f"[STAGE 4 DONE] {json.dumps(eval_report)}", flush=True)

    manifest = {
        "schema": "spinor-v4-zero-to-champion-manifest-v1",
        "preset": args.preset,
        "seed": args.seed,
        "config": {
            "tree_only": bool(args.tree_only),
            "families": list(families),
            "train_per_family": train_per_fam,
            "cal_per_family": cal_per_fam,
            "generations": generations,
            "selfplay_tasks": sp_tasks,
            "epochs_gen0": epochs_gen0,
            "epochs_iter": epochs_iter,
            "workers": args.workers,
            "trainer_python": trainer_py,
            "trainer_device": device_flag,
        },
        "split_isolation": {
            "tree_only": bool(args.tree_only),
            "train_states": len(train_digests),
            "cal_states": len(cal_digests),
            "arena_states": len(arena_digests),
            "excluded_external_digests": len(external_forbidden),
            "cross_split_collisions": 0,
        },
        "champion": {
            "source_gen": champ_dir.name,
            "checkpoint": str(best_dir / "position_whole.pt"),
            "sha256": sha256_file(best_dir / "position_whole.pt"),
            "n_params": champ_rep["n_params"],
            "cal_metrics": champ_rep["cal_metrics"],
        },
        "arena_log": str(best_dir / "ARENA_LOG.json"),
        "eval_report": eval_report,
        "total_elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_root / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ZERO-TO-V4 COMPLETE] Champion={champ_dir.name} ({best_dir / 'position_whole.pt'}) in {manifest['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
