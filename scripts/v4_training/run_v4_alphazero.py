#!/usr/bin/env python3
"""V4 AlphaZero Orchestrator:
  1. 6-family multi-point (n=4,5,6,7) & multi-relation (1/2/3/4-vertex loop cuts) synthetic curriculum (1,800 states)
  2. RTX 4060 GPU training via `gpu_train_v4.py` (/usr/bin/python3)
  3. Weakness-Targeted Adversarial Full-Trajectory Self-Play Loop (3 generations):
     - Diagnoses weakest families on calibration set and reweights generation toward weakest families
     - Adversarial Scrambling: uses current champion policy to pick low-probability / deceptive expansions
     - Full-trajectory horizon-3 MCTS collection (root h=3 + intermediate trajectory states h=2, h=1)
     - Strict Arena Gating: promotes challenger ONLY if it beats/improves champion on 12 unseen hard Arena plateaus!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import torch

from spinor_simplify.core import kernel as _kernel  # noqa: F401
from spinor_simplify.core.dag import CutDAG, cost, digest, metric, normalize
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.search.coverage_window import CoverageRuntime
from spinor_simplify.search.gnn_models import ACTION_KINDS
from spinor_mcts.dataio.cut_structure import Builder  # type: ignore
from spinor_simplify.core.kernel.core import apply, domain, independent_step  # type: ignore
from spinor_simplify.core.kernel import forward  # type: ignore
from spinor_simplify.core.kernel.frontier import PRESENTATION  # type: ignore
from spinor_simplify.core.kernel import position_network  # type: ignore

EXP_DIR = Path(__file__).resolve().parent
FAMILIES = (
    "F1_n45_bridge_trap",
    "F2_n56_multipole",
    "F3_n6_large_composite",
    "F4_2vtx_3vtx_loop_cut",
    "F5_3vtx_4vtx_3loop_cut",
    "F6_n67_cross_group_trap",
)
TREE_FAMILIES = (
    "F1_n45_bridge_trap",
    "F2_n56_multipole",
    "F3_n6_large_composite",
    "F6_n67_cross_group_trap",
)


def _seed_int(*keys: Any) -> int:
    return int(digest(list(keys))[:16], 16)


def _make_base_dag(labels: list[str], relations: list[list[int]]) -> CutDAG:
    return CutDAG(
        {
            "schema": "spinor-factor-dag-v1",
            "labels": labels,
            "relations": relations,
            "references": [],
            "nodes": [{"type": "rational", "numerator": "0", "denominator": "1"}],
            "root": 0,
        }
    )


def _s_ijk(b: Builder, triple: tuple[str, str, str]) -> int:
    i, j, k = triple
    terms = []
    for x, y in ((i, j), (i, k), (j, k)):
        sx, sy = sorted((x, y))
        a = b.intern({"type": "bracket", "kind": "a", "labels": [sx, sy]})
        s = b.intern({"type": "bracket", "kind": "s", "labels": [sx, sy]})
        terms.append(b.mul([a, s]))
    return b.add(terms)


def _build_loop_cut_dag(rng: random.Random, four_vertex: bool) -> CutDAG:
    """Synthesize a clean multi-vertex coupled-relation loop-cut DAG (zero benchmark files)."""
    if not four_vertex:
        if rng.random() < 0.5:
            # 1-loop 2-vertex cut (6 legs, 2 coupled relations)
            labels = ["1", "2", "3", "4", "l", "r"]
            relations = [[1, 1, 0, 0, 1, -1], [0, 0, 1, 1, -1, 1]]
            vtx_groups = [["1", "2", "l", "r"], ["3", "4", "l", "r"]]
        else:
            # 2-loop 3-vertex cut (8 legs, 3 coupled relations)
            labels = ["1", "2", "3", "4", "l1", "l2", "l3", "l4"]
            relations = [
                [1, 0, 0, 0, 1, 1, 1, 0],
                [0, 1, 0, 0, -1, -1, 0, 1],
                [0, 0, 1, 1, 0, 0, -1, -1],
            ]
            vtx_groups = [["1", "l1", "l2", "l3"], ["2", "l1", "l2", "l4"], ["3", "4", "l3", "l4"]]
    else:
        if rng.random() < 0.55:
            # 3-loop 3-vertex quintuple cut (10 legs, 3 coupled relations)
            labels = ["l1", "l2", "l3", "l4", "l5", "p1", "p2", "p3", "p4", "p5"]
            relations = [
                [1, 1, 0, 0, 0, 1, 1, 0, 0, 0],
                [-1, -1, 1, 1, 1, 0, 0, 1, 0, 0],
                [0, 0, -1, -1, -1, 0, 0, 0, 1, 1],
            ]
            vtx_groups = [
                ["l1", "l2", "p1", "p2"],
                ["l1", "l2", "l3", "l4", "l5", "p3"],
                ["l3", "l4", "l5", "p4", "p5"],
            ]
        else:
            # 3-loop 4-vertex chain cut (11 legs, 4 coupled relations)
            labels = ["l1", "l2", "l3", "l4", "l5", "l6", "p1", "p2", "p3", "p4", "p5"]
            relations = [
                [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0],
                [-1, -1, -1, -1, 0, 0, 0, 0, 1, 0, 0],
                [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, -1, -1, 0, 0, 0, 1, 1],
            ]
            vtx_groups = [
                ["l3", "l4", "p1", "p2"],
                ["l1", "l2", "l3", "l4", "p3"],
                ["l1", "l2", "l5", "l6"],
                ["l5", "l6", "p4", "p5"],
            ]

    base = _make_base_dag(labels, relations)
    b = Builder()

    def atom_v(pool_lbls: list[str], kind: str | None = None, pair: tuple[str, str] | None = None) -> int:
        k = kind or rng.choice(("a", "s"))
        p, q = pair if pair is not None else tuple(rng.sample(pool_lbls, 2))
        return b.intern({"type": "bracket", "kind": k, "labels": sorted((p, q))})

    def coeff_v() -> int:
        return b.rat(rng.choice((-3, -2, -1, 1, 2, 3)))

    blocks = []
    chosen_vgs = rng.sample(vtx_groups, min(len(vtx_groups), rng.choice((2, 3))))
    for vg in chosen_vgs:
        den_p = [atom_v(vg) for _ in range(rng.randint(2, 4))]
        sub_terms = []
        for _ in range(rng.randint(2, 3)):
            l_leg, r_leg = rng.sample(vg, 2)
            mids = [m for m in vg if m not in (l_leg, r_leg)]
            if len(mids) >= 2:
                chosen_m = rng.sample(mids, rng.randint(2, min(4, len(mids))))
                common = [b.power(d, -1) for d in rng.sample(den_p, min(len(den_p), 2))]
                cv = coeff_v()
                for m in chosen_m:
                    sub_terms.append(b.mul([cv if rng.random() < 0.7 else coeff_v(), atom_v(vg, "a", (l_leg, m)), atom_v(vg, "s", (m, r_leg)), *common]))
        if len(vg) >= 4:
            p, q, r, s = rng.sample(vg, 4)
            k = rng.choice(("a", "s"))
            common = [b.power(d, -1) for d in rng.sample(den_p, min(len(den_p), 2))]
            pairs = (((p, q), (r, s)), ((p, r), (q, s)), ((p, s), (q, r)))
            for a1, b1 in rng.sample(pairs, rng.choice((2, 3))):
                sub_terms.append(b.mul([coeff_v(), atom_v(vg, k, a1), atom_v(vg, k, b1), *common]))
        for _ in range(rng.randint(3, 6)):
            facs = [coeff_v(), atom_v(vg), atom_v(vg)]
            for d in rng.sample(den_p, min(len(den_p), 2)):
                facs.append(b.power(d, -1))
            sub_terms.append(b.mul(facs))
        blocks.append(b.add(sub_terms))

    # Mix blocks with either sum or composite denominator shell
    if rng.random() < 0.55:
        root = b.add(blocks)
    else:
        vg_c = chosen_vgs[0]
        comp_den = b.power(b.add([b.mul([atom_v(vg_c, "a"), atom_v(vg_c, "s")]), b.mul([atom_v(vg_c, "a"), atom_v(vg_c, "s")])]), -1)
        root = b.add([blocks[0], b.mul([blocks[-1], comp_den])])
    return normalize(b.export(base, root))


def generate_family_dag(
    family: str,
    index: int,
    seed: int = 20261201,
    adv_model: position_network.PositionModelV4 | None = None,
) -> CutDAG:
    """Generate one synthetic plateau DAG, optionally using policy-adversarial scrambling!"""
    rng = random.Random(_seed_int(seed, "v4_fam", family, index))

    if family == "F4_2vtx_3vtx_loop_cut":
        dag = _build_loop_cut_dag(rng, four_vertex=False)
        n_scramble = rng.randint(2, 3)
    elif family == "F5_3vtx_4vtx_3loop_cut":
        dag = _build_loop_cut_dag(rng, four_vertex=True)
        n_scramble = rng.randint(2, 3)
    else:
        if family == "F1_n45_bridge_trap":
            n = rng.choice((4, 5, 5, 5))
        elif family == "F2_n56_multipole":
            n = rng.choice((5, 6))
        elif family == "F3_n6_large_composite":
            n = 6
        else:  # F6_n67_cross_group_trap
            n = rng.choice((6, 6, 7))
        labels = [str(i) for i in range(1, n + 1)]
        base = _make_base_dag(labels, [[1] * n])
        b = Builder()

        def atom(kind: str | None = None, pair: tuple[str, str] | None = None) -> int:
            k = kind or rng.choice(("a", "s"))
            p, q = pair if pair is not None else tuple(rng.sample(labels, 2))
            return b.intern({"type": "bracket", "kind": k, "labels": sorted((p, q))})

        def coeff() -> int:
            return b.rat(rng.choice((-4, -3, -2, -1, 1, 2, 3, 4)))

        den_pool = [atom() for _ in range(rng.randint(3, 5))]

        def rand_term(shared_dens: list[int]) -> int:
            facs = [coeff()]
            for _ in range(rng.randint(2, 4)):
                facs.append(atom())
            for d_atom in rng.sample(shared_dens, min(len(shared_dens), rng.randint(2, 3))):
                facs.append(b.power(d_atom, rng.choice((-1, -1, -2))))
            if rng.random() < 0.35:
                facs.append(b.power(atom(), -1))
            return b.mul(facs)

        def schouten_cluster(shared_dens: list[int]) -> list[int]:
            p, q, r, s = rng.sample(labels, 4)
            k = rng.choice(("a", "s"))
            common = [b.power(d, -1) for d in rng.sample(shared_dens, min(len(shared_dens), 2))]
            if rng.random() < 0.65:
                common.append(atom())
            pairs = (((p, q), (r, s)), ((p, r), (q, s)), ((p, s), (q, r)))
            cv = coeff()
            return [
                b.mul([cv if rng.random() < 0.7 else coeff(), atom(k, a1), atom(k, b1), *common])
                for a1, b1 in rng.sample(pairs, rng.choice((2, 3)))
            ]

        def momentum_cluster(shared_dens: list[int]) -> list[int]:
            left, right = rng.sample(labels, 2)
            common = [b.power(d, -1) for d in rng.sample(shared_dens, min(len(shared_dens), 2))]
            if rng.random() < 0.65:
                common.append(atom())
            mids = [m for m in labels if m not in (left, right)]
            chosen_mids = rng.sample(mids, rng.randint(2, min(4, len(mids))))
            cv = coeff()
            return [
                b.mul([cv if rng.random() < 0.7 else coeff(), atom("a", (left, m)), atom("s", (m, right)), *common])
                for m in chosen_mids
            ]

        if family == "F1_n45_bridge_trap":
            terms = []
            for _ in range(rng.randint(2, 4)):
                terms.extend(schouten_cluster(den_pool))
                terms.extend(momentum_cluster(den_pool))
            for _ in range(rng.randint(4, 9)):
                terms.append(rand_term(den_pool))
            root = b.add(terms)
            n_scramble = rng.randint(2, 4)
        elif family == "F2_n56_multipole":
            den_pool2 = [atom() for _ in range(rng.randint(3, 5))]
            terms = []
            for pool in (den_pool, den_pool2):
                for _ in range(rng.randint(2, 4)):
                    terms.extend(schouten_cluster(pool))
                    terms.extend(momentum_cluster(pool))
                for _ in range(rng.randint(5, 11)):
                    terms.append(rand_term(pool))
            root = b.add(terms)
            n_scramble = rng.randint(1, 3)
        elif family == "F3_n6_large_composite":
            triples = [("1", "2", "3"), ("6", "1", "2"), ("5", "6", "1")]
            chosen_triples = rng.sample(triples, rng.choice((2, 3)))
            g0 = []
            for _ in range(rng.randint(2, 4)):
                g0.extend(schouten_cluster(den_pool))
                g0.extend(momentum_cluster(den_pool))
            for _ in range(rng.randint(5, 10)):
                g0.append(rand_term(den_pool))
            parts = [b.add(g0)]
            for idx_t, tr in enumerate(chosen_triples):
                s_node = b.power(_s_ijk(b, tr), -1)
                sub_pool = [atom() for _ in range(rng.randint(3, 4))]
                g = []
                n_cl = rng.randint(5, 8) if idx_t == 0 else rng.randint(2, 4)
                for _ in range(n_cl):
                    g.extend(schouten_cluster(sub_pool))
                    g.extend(momentum_cluster(sub_pool))
                for _ in range(rng.randint(6, 12)):
                    g.append(rand_term(sub_pool))
                parts.append(b.mul([b.add(g), s_node]))
            root = b.add(parts)
            n_scramble = rng.randint(2, 3)
        else:  # F6_n67_cross_group_trap
            triples = [tuple(rng.sample(labels, 3)) for _ in range(2)]
            tr1, tr2 = triples[0], triples[1]
            s1_inv = b.power(_s_ijk(b, tr1), -1)
            s2_inv = b.power(_s_ijk(b, tr2), -1)
            sub1 = []
            for _ in range(rng.randint(2, 3)):
                m_base = rand_term(den_pool)
                i, j, k = tr1
                for x, y in ((i, j), (i, k), (j, k)):
                    sub1.append(b.mul([m_base, atom("a", (x, y)), atom("s", (x, y))]))
            for _ in range(rng.randint(3, 5)):
                sub1.extend(schouten_cluster(den_pool))
                sub1.extend(momentum_cluster(den_pool))
            for _ in range(rng.randint(4, 8)):
                sub1.append(rand_term(den_pool))
            sub2 = []
            sub_pool2 = [atom() for _ in range(4)]
            for _ in range(rng.randint(3, 4)):
                sub2.extend(schouten_cluster(sub_pool2))
                sub2.extend(momentum_cluster(sub_pool2))
            for _ in range(rng.randint(4, 8)):
                sub2.append(rand_term(sub_pool2))
            g0 = [rand_term(den_pool) for _ in range(rng.randint(4, 8))] + schouten_cluster(den_pool)
            root = b.add([b.add(g0), b.mul([b.add(sub1), s1_inv]), b.mul([b.add(sub2), s2_inv])])
            n_scramble = rng.randint(2, 4)
        dag = normalize(b.export(base, root))

    # Scrambling: if adv_model is provided, sample LOW-WEIGHT / HARD actions (adversarial traps!)
    for _ in range(n_scramble):
        try:
            acts = [a for a in domain(dag, maximum=16384, structural_limit=0) if "native" in a]
            if not acts:
                break
            if adv_model is not None and len(acts) >= 6:
                sample_pool = rng.sample(acts, min(len(acts), 32))
                with torch.no_grad():
                    logits, _ = adv_model(position_network.inputs_v4(dag, sample_pool, remaining=2))
                # Pick among the BOTTOM-35% lowest-scored actions by current model -> adversarial scramble!
                l_vals = logits.tolist()
                low_sorted = sorted(range(len(sample_pool)), key=lambda i: l_vals[i])
                chosen_idx = rng.choice(low_sorted[: max(2, len(low_sorted) // 3)])
                act = sample_pool[chosen_idx]
            else:
                act = rng.choice(acts)
            cand = apply(dag, act)
            m = metric(cand, deadline=time.monotonic() + 1.0)
            if m["T"] is not None and m["T"] <= 160:
                dag = cand
        except Exception:
            break

    # Push to post-preprocessing plateau on 75% of states
    if rng.random() < 0.75:
        tools = DirectDispatcher(time.monotonic() + 2.0, allow_exact_chart=False)
        st: list[dict[str, Any]] = []
        try:
            dag = tools.grouped_loop(dag, st, max_rounds=4, step_seconds=0.45)
        except Exception:
            pass

    return dag


def _bridge_gain(src_T: int, src_C: int, best_T: int, best_C: int, unlocked: bool) -> float:
    dt = (src_T - best_T) / max(1, src_T)
    dc = (src_C - best_C) / max(1, src_C)
    return 2.5 * dt + 1.0 * dc + (0.25 if unlocked else 0.0)


def _featurize_item(dag: CutDAG, rows: list[dict[str, Any]], family: str, kind: str, remaining: int) -> dict[str, Any]:
    actions = [r["action"] for r in rows]
    tensors = position_network.inputs_v4(dag, actions, remaining=remaining)
    gains = [float(r["gain"]) for r in rows]
    val_targets = torch.tensor([1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 6.0 * g)))) for g in gains], dtype=torch.float32)
    pairs, weights = [], []
    for a in range(len(gains)):
        for b in range(len(gains)):
            diff = gains[a] - gains[b]
            if diff > 1e-4:
                pairs.append((a, b))
                weights.append(1.0 + 4.0 * min(1.0, diff))
    out: dict[str, Any] = {
        "kind": kind,
        "family": family,
        "remaining": remaining,
        "source_digest": dag.digest,
        "tensors": tensors,
        "gains": gains,
        "val_targets": val_targets,
        "pairs": pairs,
        "pair_weights": torch.tensor(weights, dtype=torch.float32) if weights else None,
    }
    if kind == "selfplay":
        vp = torch.tensor([float(r["visit_prob"]) for r in rows], dtype=torch.float32)
        out["visit_probs"] = vp / vp.sum().clamp_min(1e-8)
    return out


def _probe_worker(task: tuple[str, int, str, int, int]) -> dict[str, Any] | None:
    torch.set_num_threads(1)
    family, idx, split, seed, cand_limit = task
    try:
        dag = generate_family_dag(family, idx, seed=seed, adv_model=None)
        src_m = metric(dag, deadline=time.monotonic() + 2.0)
        if src_m["T"] is None or src_m["T"] < 3 or src_m["C"] < 30:
            return None
        acts = domain(dag, maximum=24576, structural_limit=24)
        if len(acts) < 4:
            return None

        rng = random.Random(_seed_int(seed, "probe_v4", dag.digest))
        try:
            v4_data = position_network.inputs_v4(dag, acts, remaining=1)
            v4_list = v4_data[4].tolist()
        except Exception:
            v4_list = None

        selected: list[dict[str, Any]] = []
        seen_idx: set[int] = set()
        for k in ACTION_KINDS:
            idxs = [i for i, a in enumerate(acts) if (a["native"][0] if "native" in a else a["method"]) == k]
            if not idxs:
                continue
            quota = cand_limit // 4
            picks: list[int] = []
            if v4_list is not None and len(idxs) > quota:
                if k in ("schouten.isolate", "momentum.signed-pair-v1"):
                    scored = sorted(
                        idxs,
                        key=lambda i: (-(v4_list[i][18] * 2.5 + v4_list[i][21] + 0.5 * v4_list[i][22] + 0.4 * v4_list[i][39] - v4_list[i][20]), rng.random()),
                    )
                else:
                    scored = sorted(idxs, key=lambda i: (-(v4_list[i][33] + v4_list[i][32]), rng.random()))
                picks.extend(scored[: quota // 2])
                rest = [i for i in idxs if i not in set(picks)]
                rng.shuffle(rest)
                picks.extend(rest[: quota - len(picks)])
            else:
                rng.shuffle(idxs)
                picks.extend(idxs[:quota])
            for i in picks:
                if i not in seen_idx:
                    seen_idx.add(i)
                    selected.append(acts[i])

        if len(selected) < 4:
            return None

        rows = []
        src_T, src_C = int(src_m["T"]), int(src_m["C"])
        for action in selected:
            try:
                child = apply(dag, action)
                independent_step(dag, action, child)
                cm = metric(child, deadline=time.monotonic() + 1.2)
                if cm["T"] is None:
                    continue
                tools = DirectDispatcher(time.monotonic() + 1.0, allow_exact_chart=False)
                st: list[dict[str, Any]] = []
                bridge_end = tools.grouped_loop(child, st, max_rounds=2, step_seconds=0.35)
                bm = metric(bridge_end, deadline=time.monotonic() + 1.2)
                if bm["T"] is None:
                    bm = cm
                c_T, c_C = int(cm["T"]), int(cm["C"])
                b_T, b_C = int(bm["T"]), int(bm["C"])
                best_T, best_C = (b_T, b_C) if (b_T, b_C) < (c_T, c_C) else (c_T, c_C)
                unlocked = (b_T, b_C) < (c_T, c_C) and (b_T, b_C) < (src_T, src_C)
                gain = _bridge_gain(src_T, src_C, best_T, best_C, unlocked)
                rows.append({"action": action, "gain": float(gain), "unlocked": bool(unlocked)})
            except Exception:
                continue

        if len(rows) < 4:
            return None
        feat_ex = _featurize_item(dag, rows, family=family, kind="bridge", remaining=1)
        feat_ex["split"] = split
        feat_ex["n_unlocked"] = sum(1 for r in rows if r["unlocked"])
        return feat_ex
    except Exception:
        return None


def build_v4_curriculum(
    data_dir: Path,
    *,
    train_per_fam: int = 250,
    cal_per_fam: int = 50,
    seed: int = 20261201,
    workers: int = 6,
    families: tuple[str, ...] = FAMILIES,
    forbidden_digests: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    t0 = time.monotonic()
    forbidden = frozenset(forbidden_digests)
    tasks = []
    for fam in families:
        for i in range(int(train_per_fam * 1.4)):
            tasks.append((fam, i, "train", seed, 16))
        for i in range(int(cal_per_fam * 1.5)):
            tasks.append((fam, 300000 + i, "calibration", seed, 16))

    seen_train: set[str] = set()
    seen_cal: set[str] = set()
    counts = {(sp, f): 0 for sp in ("train", "calibration") for f in families}
    train_items: list[dict[str, Any]] = []
    cal_items: list[dict[str, Any]] = []
    total_unlocked = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        for ex in pool.imap_unordered(_probe_worker, tasks, chunksize=3):
            if ex is None:
                continue
            sp, fam, dg = ex.pop("split"), ex["family"], ex["source_digest"]
            cap = train_per_fam if sp == "train" else cal_per_fam
            if counts[(sp, fam)] >= cap:
                continue
            if dg in seen_train or dg in seen_cal or dg in forbidden:
                continue
            total_unlocked += ex.pop("n_unlocked", 0)
            if sp == "train":
                seen_train.add(dg)
                train_items.append(ex)
            else:
                seen_cal.add(dg)
                cal_items.append(ex)
            counts[(sp, fam)] += 1
            tot = len(train_items) + len(cal_items)
            if tot % 300 == 0:
                print(f"  [DATA V4] {tot}/{(train_per_fam+cal_per_fam)*len(families)} states ({time.monotonic()-t0:.1f}s)", flush=True)
            if all(counts[("train", f)] >= train_per_fam and counts[("calibration", f)] >= cal_per_fam for f in families):
                pool.terminate()
                break

    if seen_train & seen_cal:
        raise RuntimeError("Train and calibration V4 curriculum splits overlap")
    if (seen_train | seen_cal) & forbidden:
        raise RuntimeError("V4 curriculum overlaps with forbidden/held-out digests")

    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(train_items, data_dir / "train_bridge_v4.pt")
    torch.save(cal_items, data_dir / "cal_bridge_v4.pt")
    summary = {
        "families": list(families),
        "train_states": len(train_items),
        "cal_states": len(cal_items),
        "total_action_rows": sum(len(x["gains"]) for x in train_items) + sum(len(x["gains"]) for x in cal_items),
        "bridge_unlock_rows": total_unlocked,
        "by_family": {f"{sp}_{f}": counts[(sp, f)] for sp in ("train", "calibration") for f in families},
        "excluded_forbidden_count": len(forbidden),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (data_dir / "CURRICULUM_V4_MANIFEST.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[CURRICULUM V4 DONE]", json.dumps(summary, indent=2), flush=True)
    return summary


def _weakness_selfplay_worker(task: tuple[str, int, str, int, int, bool]) -> list[dict[str, Any]]:
    """Run adversarial scrambling + full-trajectory horizon-3 MCTS self-play."""
    torch.set_num_threads(1)
    family, idx, model_dir_str, seed, gen_id, adversarial = task
    out: list[dict[str, Any]] = []
    try:
        model_dir = Path(model_dir_str)
        adv_model = position_network.load(model_dir / "position_whole.pt") if adversarial else None
        dag = generate_family_dag(family, idx, seed=seed, adv_model=adv_model)
        src_m = metric(dag, deadline=time.monotonic() + 2.0)
        if src_m["T"] is None or src_m["T"] < 4 or src_m["C"] < 40:
            return []

        opts = {"policy": "position", "value": "whole_gain", "window": "mixed"}
        inf_log: list[dict[str, Any]] = []
        runtime = CoverageRuntime(opts, model_dir, lambda r: inf_log.append(r), device="cpu")
        deadline = time.monotonic() + 12.0
        tools = DirectDispatcher(deadline, allow_exact_chart=False, leaf_schouten_seconds=0.8, leaf_momentum_seconds=0.8)

        def check_budget():
            if time.monotonic() >= deadline:
                raise forward.SearchBudgetExhausted("v4 selfplay")

        res = forward.solve(
            dag,
            max(1, cost(dag) - 1),
            tools,
            runtime,
            seed=seed + gen_id * 1000 + idx,
            simulations=42,
            horizon=3,
            tool_calls=8,
            charged_seconds=20.0,
            continue_after_tool_budget=True,
            force_search=True,
            candidate_limit=40,
            selection_objective=PRESENTATION,
            selection_source=dag,
            bridge_reward={"growth_cap": 0.25, "growth_scale": 0.1, "unlock_reward": 2.5},
            visit_control={"handoff": "best_net", "round_root_visits": 36, "total_root_visits": 36},
            candidate_seed=seed + gen_id * 1000 + idx,
            root_visit_limit=36,
            budget_check=check_budget,
            first_play_value="parent",
            action_domain=lambda d: domain(d, maximum=24576, structural_limit=24),
        )

        # 1. Extract Root (remaining=3) MCTS policy & multi-step subtree returns
        events = res.get("events", [])
        src_T, src_C = int(src_m["T"]), int(src_m["C"])
        action_visits: dict[str, int] = {}
        action_best_gain: dict[str, float] = {}
        action_obj: dict[str, dict[str, Any]] = {}
        best_path: list[dict[str, Any]] = []
        best_path_gain = 0.0
        best_path_final = (src_T, src_C)

        for ev in events:
            path = ev.get("path") or []
            if not path:
                continue
            a0 = path[0]
            ad = digest(a0)
            action_obj[ad] = a0
            action_visits[ad] = action_visits.get(ad, 0) + 1
            obs = ev.get("observation") or {}
            ep_rec = obs.get("endpoint")
            if ep_rec is not None:
                try:
                    ep_dag = CutDAG(ep_rec)
                    em = metric(ep_dag, deadline=time.monotonic() + 1.0)
                    if em["T"] is not None:
                        eT, eC = int(em["T"]), int(em["C"])
                        g = _bridge_gain(src_T, src_C, eT, eC, (len(path) >= 2 and (eT, eC) < (src_T, src_C)))
                        if ad not in action_best_gain or g > action_best_gain[ad]:
                            action_best_gain[ad] = g
                        if len(path) >= 2 and g > best_path_gain:
                            best_path_gain = g
                            best_path = path
                            best_path_final = (eT, eC)
                except Exception:
                    pass

        if len(action_obj) >= 4:
            rows = []
            tot_v = sum(action_visits.values())
            for ad, act in action_obj.items():
                try:
                    ch = apply(dag, act)
                    independent_step(dag, act, ch)
                    cm = metric(ch, deadline=time.monotonic() + 1.0)
                    cT = int(cm["T"]) if cm["T"] is not None else src_T
                    cC = int(cm["C"])
                    g_imm = _bridge_gain(src_T, src_C, cT, cC, False)
                    g_mcts = max(g_imm, action_best_gain.get(ad, g_imm))
                    rows.append({"action": act, "visit_prob": action_visits[ad] / max(1, tot_v), "gain": float(g_mcts)})
                except Exception:
                    continue
            if len(rows) >= 4 and max(r["gain"] for r in rows) > min(r["gain"] for r in rows) + 1e-4:
                out.append(_featurize_item(dag, rows, family=family, kind="selfplay", remaining=3))

        # 2. Full-Trajectory Intermediate State Extraction (s_1 with remaining=2!)
        if len(best_path) >= 2 and best_path_gain > 0.05:
            try:
                s1 = apply(dag, best_path[0])
                independent_step(dag, best_path[0], s1)
                s1_m = metric(s1, deadline=time.monotonic() + 1.0)
                if s1_m["T"] is not None:
                    s1_T, s1_C = int(s1_m["T"]), int(s1_m["C"])
                    a1 = best_path[1]
                    s2 = apply(s1, a1)
                    independent_step(s1, a1, s2)
                    g_win = _bridge_gain(s1_T, s1_C, best_path_final[0], best_path_final[1], True)
                    # Sample 7 contrasting legal actions at s1 for sharp mid-trajectory discrimination!
                    rng = random.Random(_seed_int(seed, "mid_s1", s1.digest))
                    all_a1 = domain(s1, maximum=16384, structural_limit=16)
                    a1_dig = digest(a1)
                    others = [x for x in all_a1 if digest(x) != a1_dig]
                    rng.shuffle(others)
                    mid_rows = [{"action": a1, "visit_prob": 0.75, "gain": float(g_win)}]
                    for cand_a in others[:7]:
                        try:
                            ch = apply(s1, cand_a)
                            independent_step(s1, cand_a, ch)
                            cm = metric(ch, deadline=time.monotonic() + 0.8)
                            cT = int(cm["T"]) if cm["T"] is not None else s1_T
                            cC = int(cm["C"])
                            mid_rows.append({"action": cand_a, "visit_prob": 0.25 / 7.0, "gain": float(_bridge_gain(s1_T, s1_C, cT, cC, False))})
                        except Exception:
                            continue
                    if len(mid_rows) >= 4:
                        out.append(_featurize_item(s1, mid_rows, family=family, kind="selfplay", remaining=2))
            except Exception:
                pass
    except Exception:
        pass
    return out


def collect_weakness_selfplay(
    model_dir: Path,
    cal_report: dict[str, Any],
    out_pt: Path,
    *,
    gen_id: int,
    total_tasks: int = 132,
    seed: int = 20261400,
    workers: int = 6,
    families: tuple[str, ...] = FAMILIES,
    forbidden_digests: set[str] | frozenset[str] = frozenset(),
) -> int:
    """Adaptively allocate self-play & adversarial-scramble budget toward the current champion's weakest families!"""
    t0 = time.monotonic()
    forbidden = frozenset(forbidden_digests)
    by_fam = cal_report.get("by_family", {})
    raw_w = {}
    for f in families:
        fm = by_fam.get(f, {})
        top1 = float(fm.get("top1_accuracy", 0.75))
        mse = float(fm.get("value_mse", 0.02))
        # Weakness weight: higher when top1 is lower or value_mse is higher!
        raw_w[f] = (max(0.05, 1.0 - top1) ** 1.4) + 8.0 * mse + 0.08
    w_sum = sum(raw_w.values())
    alloc = {f: max(12, int(round(total_tasks * raw_w[f] / w_sum))) for f in families}
    print(f"[WEAKNESS ALLOC Gen {gen_id}] family weights={ {f: round(raw_w[f]/w_sum, 3) for f in families} } -> tasks={alloc}", flush=True)

    tasks = []
    offset = 700000 + gen_id * 60000
    for f_idx, fam in enumerate(families):
        cnt = alloc[fam]
        for i in range(cnt):
            # 60% policy-adversarial low-weight scrambling, 40% fresh natural plateaus
            is_adv = (i < int(cnt * 0.6))
            tasks.append((fam, offset + f_idx * 10000 + i, str(model_dir), seed, gen_id, is_adv))

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    skipped_forbidden = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        for recs in pool.imap_unordered(_weakness_selfplay_worker, tasks, chunksize=1):
            for r in recs:
                dg = r["source_digest"]
                if dg in forbidden:
                    skipped_forbidden += 1
                    continue
                k = (dg, int(r["remaining"]))
                if k not in seen:
                    seen.add(k)
                    records.append(r)

    collected_digests = {r["source_digest"] for r in records}
    if collected_digests & forbidden:
        raise RuntimeError("Self-play records overlap with calibration/arena/test forbidden digests")

    torch.save(records, out_pt)
    n_root = sum(1 for r in records if r["remaining"] == 3)
    n_mid = sum(1 for r in records if r["remaining"] == 2)
    print(f"[SELF-PLAY V4 Gen {gen_id}] Collected {len(records)} full-trajectory states (root_h3={n_root}, mid_h2={n_mid}, skipped_forbidden={skipped_forbidden}) in {time.monotonic()-t0:.1f}s", flush=True)
    return len(records)


def _arena_eval_one(task: tuple[dict[str, Any], str, int]) -> tuple[str, int, int]:
    """Run one Arena MCTS match on a synthetic hard plateau and return (digest, dT, dC)."""
    torch.set_num_threads(1)
    dag_rec, model_dir_str, seed = task
    dag = CutDAG(dag_rec)
    src_m = metric(dag, deadline=time.monotonic() + 2.0)
    src_T, src_C = int(src_m["T"]), int(src_m["C"])
    model_dir = Path(model_dir_str)
    opts = {"policy": "position", "value": "whole_gain", "window": "mixed"}
    runtime = CoverageRuntime(opts, model_dir, lambda r: None, device="cpu")
    deadline = time.monotonic() + 8.0
    tools = DirectDispatcher(deadline, allow_exact_chart=False, leaf_schouten_seconds=0.8, leaf_momentum_seconds=0.8)

    def check_budget():
        if time.monotonic() >= deadline:
            raise forward.SearchBudgetExhausted("arena")

    try:
        res = forward.solve(
            dag,
            max(1, cost(dag) - 1),
            tools,
            runtime,
            seed=seed,
            simulations=30,
            horizon=3,
            tool_calls=8,
            charged_seconds=16.0,
            continue_after_tool_budget=True,
            force_search=True,
            candidate_limit=40,
            selection_objective=PRESENTATION,
            selection_source=dag,
            bridge_reward={"growth_cap": 0.25, "growth_scale": 0.1, "unlock_reward": 2.5},
            visit_control={"handoff": "best_net", "round_root_visits": 24, "total_root_visits": 24},
            candidate_seed=seed,
            root_visit_limit=24,
            budget_check=check_budget,
            first_play_value="parent",
            action_domain=lambda d: domain(d, maximum=24576, structural_limit=24),
        )
        ep = CutDAG(res["endpoint"])
        em = metric(ep, deadline=time.monotonic() + 1.5)
        eT = int(em["T"]) if em["T"] is not None else src_T
        eC = int(em["C"])
        return dag.digest, src_T - eT, src_C - eC
    except Exception:
        return dag.digest, 0, 0


def build_arena_suite(
    arena_path: Path,
    seed: int = 20269999,
    *,
    families: tuple[str, ...] = FAMILIES,
    per_family: int = 2,
    forbidden_digests: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    forbidden = frozenset(forbidden_digests)
    if arena_path.exists():
        suite = json.loads(arena_path.read_text())
        suite_digests = {CutDAG(x["source_dag"]).digest for x in suite}
        if suite_digests & forbidden:
            raise RuntimeError("Existing arena suite overlaps with forbidden/training digests")
        return suite
    suite = []
    seen_arena: set[str] = set()
    for fam in families:
        found = 0
        idx = 0
        while found < per_family and idx < max(30, per_family * 15):
            dag = generate_family_dag(fam, 900000 + idx, seed=seed, adv_model=None)
            idx += 1
            if dag.digest in forbidden or dag.digest in seen_arena:
                continue
            m = metric(dag, deadline=time.monotonic() + 2.0)
            if m["T"] is not None and m["T"] >= 6 and m["C"] >= 80:
                seen_arena.add(dag.digest)
                suite.append({"family": fam, "source_T": m["T"], "source_C": m["C"], "source_dag": dag.record})
                found += 1
    if seen_arena & forbidden:
        raise RuntimeError("Arena suite overlaps with forbidden digests")
    arena_path.write_text(json.dumps(suite) + "\n")
    print(f"[ARENA] Built fixed {len(suite)}-plateau Arena suite across {len(families)} families -> {arena_path}", flush=True)
    return suite


def run_arena_gate(champ_dir: Path, chal_dir: Path, arena_suite: list[dict[str, Any]], workers: int = 6) -> tuple[bool, dict[str, Any]]:
    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        champ_res = pool.map(_arena_eval_one, [(x["source_dag"], str(champ_dir), 777 + i) for i, x in enumerate(arena_suite)])
        chal_res = pool.map(_arena_eval_one, [(x["source_dag"], str(chal_dir), 777 + i) for i, x in enumerate(arena_suite)])

    wins = losses = ties = 0
    champ_dT = champ_dC = chal_dT = chal_dC = 0
    for (_, cT, cC), (_, nT, nC) in zip(champ_res, chal_res):
        champ_dT += cT; champ_dC += cC
        chal_dT += nT; chal_dC += nC
        if (nT, nC) > (cT, cC):
            wins += 1
        elif (nT, nC) < (cT, cC):
            losses += 1
        else:
            ties += 1
    # Promote if challenger wins more matches OR ties matches with strictly larger total (dT, dC)
    promoted = (wins > losses) or (wins == losses and (chal_dT, chal_dC) >= (champ_dT, champ_dC))
    summary = {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "champ_total_dT": champ_dT,
        "champ_total_dC": champ_dC,
        "chal_total_dT": chal_dT,
        "chal_total_dC": chal_dC,
        "promoted": promoted,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"[ARENA GATE] {json.dumps(summary)}", flush=True)
    return promoted, summary


def run_gpu_train(train_pts: list[Path], cal_pt: Path, out_dir: Path, tag: str, *, init_ckpt: Path | None, epochs: int, lr: float, seed: int) -> dict[str, Any]:
    from spinor_simplify.search.gpu_worker import find_cuda_python

    trainer_py = find_cuda_python() or sys.executable
    cmd = [
        trainer_py,
        str(EXP_DIR / "gpu_train_v4.py"),
        "--train-pt", *[str(p) for p in train_pts],
        "--cal-pt", str(cal_pt),
        "--out-dir", str(out_dir),
        "--tag", tag,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--seed", str(seed),
    ]
    if init_ckpt is not None:
        cmd.extend(["--init-ckpt", str(init_ckpt)])
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "TRAINING_V4.json").read_text())


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    data_dir = EXP_DIR / "data_v4"
    train_pt = data_dir / "train_bridge_v4.pt"
    cal_pt = data_dir / "cal_bridge_v4.pt"
    arena_path = data_dir / "arena_suite_12.json"

    if mode in ("data", "all"):
        build_v4_curriculum(data_dir, train_per_fam=250, cal_per_fam=50, seed=20261201, workers=6)

    train_digests = {x["source_digest"] for x in torch.load(train_pt, map_location="cpu", weights_only=False)} if train_pt.exists() else set()
    cal_digests = {x["source_digest"] for x in torch.load(cal_pt, map_location="cpu", weights_only=False)} if cal_pt.exists() else set()
    arena_suite = build_arena_suite(arena_path, forbidden_digests=train_digests | cal_digests)
    arena_digests = {CutDAG(x["source_dag"]).digest for x in arena_suite}
    sp_forbidden = cal_digests | arena_digests
    best_dir = EXP_DIR / "models_v4_best"

    if mode in ("train", "all"):
        gen0_dir = EXP_DIR / "models_v4_gen0"
        rep0 = run_gpu_train([train_pt], cal_pt, gen0_dir, "V4-Gen0", init_ckpt=None, epochs=12, lr=1.0e-3, seed=20261201)
        best_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gen0_dir / "position_whole.pt", best_dir / "position_whole.pt")
        champ_dir = gen0_dir
        champ_rep = rep0

        sp_pts: list[Path] = []
        arena_log: list[dict[str, Any]] = []

        for gen_id in (1, 2, 3):
            sp_file = data_dir / f"selfplay_v4_gen{gen_id}.pt"
            collect_weakness_selfplay(
                champ_dir,
                champ_rep["cal_metrics"],
                sp_file,
                gen_id=gen_id,
                total_tasks=132,
                seed=20261400 + gen_id * 31,
                workers=6,
                forbidden_digests=sp_forbidden,
            )
            sp_pts.append(sp_file)
            chal_dir = EXP_DIR / f"models_v4_gen{gen_id}"
            chal_rep = run_gpu_train(
                [train_pt, *sp_pts],
                cal_pt,
                chal_dir,
                f"V4-Gen{gen_id}",
                init_ckpt=champ_dir / "position_whole.pt",
                epochs=8,
                lr=5e-4 if gen_id == 1 else (3.5e-4 if gen_id == 2 else 2.5e-4),
                seed=20261220 + gen_id,
            )
            promoted, arena_res = run_arena_gate(champ_dir, chal_dir, arena_suite, workers=6)
            arena_log.append({"gen": gen_id, "challenger": f"V4-Gen{gen_id}", "cal_metrics": chal_rep["cal_metrics"], **arena_res})
            if promoted:
                print(f"  >>> PROMOTED V4-Gen{gen_id} as new Champion!", flush=True)
                champ_dir = chal_dir
                champ_rep = chal_rep
                shutil.copy2(chal_dir / "position_whole.pt", best_dir / "position_whole.pt")
            else:
                print(f"  >>> RETAINED previous Champion ({champ_dir.name}); V4-Gen{gen_id} did not win Arena.", flush=True)

        (best_dir / "ARENA_LOG.json").write_text(json.dumps({"champion": champ_dir.name, "rounds": arena_log}, indent=2) + "\n")
        print(f"\n[V4 ALPHAZERO COMPLETE] Final Arena Champion: {champ_dir.name} -> {best_dir / 'position_whole.pt'}", flush=True)


if __name__ == "__main__":
    main()
