#!/usr/bin/env python3
"""RTX 4060 CUDA GPU Trainer for PositionModelV4 (GNN + Term/Candidate Transformer + Horizon Value Head).

Executed via `/usr/bin/python3` (torch 2.0.1+cu117, CUDA enabled, zero new venvs).
Loads pre-featurized tensor packs saved by `run_v4_alphazero.py` and writes standard
`weights_only=True` checkpoints readable by `.venv-runtime`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

OPT_SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(OPT_SRC / "spinor_simplify/core/kernel"))
sys.path.insert(0, str(OPT_SRC))

from spinor_simplify.core.kernel import position_network  # type: ignore


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _to_device(tensors: tuple[torch.Tensor, ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    return tuple(t.to(device, non_blocking=True) for t in tensors)


def evaluate_v4(model: position_network.PositionModelV4, subset: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    model.eval()
    total = correct = ties = 0
    top1_hits = top1_total = 0
    mse_sum = 0.0
    n_act = 0
    by_fam: dict[str, dict[str, float]] = {}

    with torch.no_grad():
        for ex in subset:
            logits, q = model(_to_device(ex["tensors"], device))
            l_list = logits.detach().cpu().tolist()
            q_sig = q.detach().cpu().sigmoid()
            vt = ex["val_targets"]
            ex_mse = float(((q_sig - vt) ** 2).sum())
            mse_sum += ex_mse
            n_act += len(l_list)

            fam = str(ex.get("family", f"L{ex.get('level', 1)}"))
            fs = by_fam.setdefault(fam, {"states": 0, "top1_hits": 0, "top1_tot": 0, "pairs": 0, "corr": 0, "mse": 0.0, "n_act": 0})
            fs["states"] += 1
            fs["mse"] += ex_mse
            fs["n_act"] += len(l_list)

            gains = ex["gains"]
            best_g = max(gains)
            if best_g > min(gains) + 1e-4:
                top1_total += 1
                fs["top1_tot"] += 1
                pred_top = max(range(len(l_list)), key=lambda i: l_list[i])
                if gains[pred_top] >= best_g - 1e-4:
                    top1_hits += 1
                    fs["top1_hits"] += 1
            for a, b in ex["pairs"]:
                total += 1
                fs["pairs"] += 1
                if l_list[a] > l_list[b]:
                    correct += 1
                    fs["corr"] += 1
                elif l_list[a] == l_list[b]:
                    ties += 1
                    fs["corr"] += 0.5

    fam_summary = {}
    for fam, fs in sorted(by_fam.items()):
        fam_summary[fam] = {
            "states": int(fs["states"]),
            "rank_concordance": round(fs["corr"] / max(1, fs["pairs"]), 4),
            "top1_accuracy": round(fs["top1_hits"] / max(1, fs["top1_tot"]), 4),
            "value_mse": round(fs["mse"] / max(1, fs["n_act"]), 5),
        }

    return {
        "states": len(subset),
        "rank_concordance": round((correct + 0.5 * ties) / max(1, total), 4),
        "top1_accuracy": round(top1_hits / max(1, top1_total), 4),
        "value_mse": round(mse_sum / max(1, n_act), 5),
        "by_family": fam_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pt", nargs="+", required=True)
    ap.add_argument("--cal-pt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--accum", type=int, default=6)
    ap.add_argument("--sp-repeat", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    elif args.device == "mps":
        if not has_mps:
            raise RuntimeError("Requested --device mps, but Apple Metal MPS is not available")
        device = torch.device("mps")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if has_mps else "cpu"))
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    print(f"[GPU TRAIN {args.tag}] device={device} ({dev_label})", flush=True)

    train_examples: list[dict[str, Any]] = []
    for p in args.train_pt:
        items = torch.load(p, map_location="cpu")
        is_sp = any(x.get("kind") == "selfplay" for x in items[:3]) if items else False
        rep = args.sp_repeat if is_sp else 1
        for _ in range(rep):
            train_examples.extend(items)
    cal_examples: list[dict[str, Any]] = torch.load(args.cal_pt, map_location="cpu")

    # Pre-move small tensors? Move per-step on GPU (fast for 1,800 states -> ~3-5s/epoch!)
    model = position_network.PositionModelV4(width=128, num_layers=4, n_heads=4, term_layers=2, cand_layers=2).to(device)
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        spec = torch.load(args.init_ckpt, map_location="cpu")
        model.load_state_dict(spec["weights"])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.08)

    rng = random.Random(args.seed)
    best_score = -1e9
    best_state = None
    best_cal = None

    for ep in range(args.epochs):
        model.train()
        order = list(range(len(train_examples)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        acc = 0
        for idx in order:
            ex = train_examples[idx]
            logits, q = model(_to_device(ex["tensors"], device))
            pre_logits = getattr(model, "_last_pre_logits", None)
            loss = torch.zeros((), device=device)

            if ex["pairs"]:
                left, right = zip(*ex["pairs"])
                l_idx = torch.tensor(left, dtype=torch.long, device=device)
                r_idx = torch.tensor(right, dtype=torch.long, device=device)
                w = ex["pair_weights"].to(device)
                w_sum = w.sum().clamp_min(1e-6)
                loss = loss + (F.softplus(logits[r_idx] - logits[l_idx]) * w).sum() / w_sum
                if pre_logits is not None and len(pre_logits) == len(logits):
                    loss = loss + 0.20 * ((F.softplus(pre_logits[r_idx] - pre_logits[l_idx]) * w).sum() / w_sum)

            if ex.get("kind") == "selfplay":
                vp = ex["visit_probs"].to(device)
                loss = loss + 0.55 * (-(vp * F.log_softmax(logits, dim=0)).sum())
            else:
                g_t = torch.tensor(ex["gains"], dtype=torch.float32, device=device)
                if float(g_t.max() - g_t.min()) > 1e-4:
                    tp = F.softmax(g_t * 6.0, dim=0)
                    loss = loss + 0.35 * (-(tp * F.log_softmax(logits, dim=0)).sum())

            vt = ex["val_targets"].to(device)
            loss = loss + 0.90 * F.binary_cross_entropy_with_logits(q, vt)
            (loss / args.accum).backward()
            acc += 1
            if acc >= args.accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
        if acc > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()

        cal_m = evaluate_v4(model, cal_examples, device)
        score = cal_m["rank_concordance"] + 0.45 * cal_m["top1_accuracy"] - 2.5 * cal_m["value_mse"]
        if score > best_score:
            best_score = score
            best_cal = cal_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) in (1, 4, 8, 12, args.epochs):
            print(
                f"  [{args.tag}] ep {ep+1:2d}/{args.epochs} ({time.monotonic()-t0:5.1f}s) | "
                f"conc={cal_m['rank_concordance']:.4f} top1={cal_m['top1_accuracy']:.4f} mse={cal_m['value_mse']:.5f}",
                flush=True,
            )

    assert best_state is not None and best_cal is not None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "position_whole.pt"
    payload = {
        "schema": position_network.SCHEMA_V4,
        "width": int(model.width),
        "num_layers": int(model.num_layers),
        "n_heads": int(model.n_heads),
        "term_layers": int(model.term_layers),
        "cand_layers": int(model.cand_layers),
        "cand_attn_cap": int(model.cand_attn_cap),
        "weights": best_state,
        "tag": args.tag,
        "training_kind": "synthetic_6family_multirel_plus_adversarial_alphazero_v4",
        "heldout_physical_generalization": False,
        "cal_metrics": best_cal,
    }
    torch.save(payload, ckpt)
    report = {
        "tag": args.tag,
        "checkpoint": str(ckpt),
        "sha256": sha256_file(ckpt),
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_examples": len(train_examples),
        "cal_metrics": best_cal,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "TRAINING_V4.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[GPU DONE {args.tag}] conc={best_cal['rank_concordance']} top1={best_cal['top1_accuracy']} mse={best_cal['value_mse']} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

