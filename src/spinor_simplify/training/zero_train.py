"""Small CPU self-play experiment. No teacher trajectories, reference files or target C.

Run under Linux using python -m spinor_simplify.training.zero_train.
The pool is ephemeral. Only selected-action receipts, digests and champion weights persist.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path
import random
import time

import torch

from spinor_simplify.core.cache import cached_metric, clear_metric_cache
from spinor_simplify.core.dag import digest, measure_laurent, metric_key
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.search.mcts_bridge import SearchBudget
from spinor_simplify.search.zero import check, search_root, utility, validate_source
from spinor_simplify.search.zero_net import ZeroNet, load_model, save_model
from spinor_simplify.training.zero_sources import make_source

SERIES = ("large", "bridge")
_ACTORS = {}


def _actors(models):
    global _ACTORS
    _ACTORS = models
    torch.set_num_threads(1)


def source_key(d):
    terms = sorted((list(k), str(c)) for k, c in measure_laurent(d).items())
    return digest([d.constraints.digest, terms])


def episode(job):
    series, level, seed, arm, visits, horizon = job
    training = arm == "selfplay"
    start = time.monotonic()
    clear_metric_cache()
    net = _ACTORS[arm]
    b = SearchBudget(zero_series=series, mode="uniform" if net is None else "learned",
                     value="constant" if arm in ("uniform", "off") else "whole_gain",
                     seed=seed+723, structural_limit=0, root_visits_per_round=visits, max_rounds=1,
                     round_seconds=30, horizon=horizon, tool_calls_per_round=visits, candidate_limit=24,
                     root_dirichlet_alpha=.3, root_dirichlet_epsilon=.65 if training else 0.,
                     device="cpu")
    packet = validate_source(make_source(series, level, seed), b)
    d = packet.source_dag
    tools = DirectDispatcher(start + b.round_seconds, allow_exact_chart=False)
    opening = []
    root = tools.grouped_loop(d, opening, guards=packet.source_nonzero_guards)
    info = dict(level=level, seed=seed, arm=arm, horizon=horizon, series=series,
                source=cached_metric(d), algebra=source_key(d), root=cached_metric(root),
                root_algebra=source_key(root), input_sha=packet.canonical_packet_sha256,
                opening_calls=len(tools.log), opening_steps=len(opening))
    inference = []
    example = None
    if any(r.get("reason") for r in tools.log):
        info.update(status="censored", reason="opening")
    elif arm == "direct" or cached_metric(root)["T"] <= 1:
        end, path = root, []
        info.update(status="direct", visits=0, probes=0, forwards=0, selected_actions=[], unlock=False)
    else:
        end, path, row, example = search_root(root, tools, packet.source_nonzero_guards, b, net,
                                              inference, training=training)
        info.update(row)
    if info["status"] != "censored":
        edges = opening + path
        try:
            cert = check(packet, edges, end)
            m = cached_metric(end)
            info.update(after=m, path_hash=digest(edges), replay=cert["accepted"],
                        domain_ok=cert["exact_common_domain_nonempty"], guards=cert["complete_nonzero_conditions"],
                        dt=info["root"]["T"]-m["T"], dc=info["root"]["C"]-m["C"],
                        target=utility(info["root"], m, series, info["unlock"]))
        except (ValueError, TimeoutError) as exc:
            info.update(status="censored", reason=str(exc))
            example = None
    info["seconds"] = round(time.monotonic()-start, 5)
    info["sample"] = example is not None
    # IPC is bounded to tensors in memory. No pickle input, no on-disk buffer.
    if example is None:
        return info, None
    x, pi, z = example
    return info, ([v.numpy() for v in x], pi.numpy(), z)


def run_panel(out, name, models, args, series, cases, visits, training=False):
    jobs = [(series, level, seed, arm, visits, h) for level, seed, h in cases for arm in models]
    groups = {arm: [] for arm in models}
    examples = []
    use_fork = args.workers > 1 and sys.platform != "darwin" and "fork" in mp.get_all_start_methods()
    with gzip.open(out/(series+"-"+name+".jsonl.gz"), "xt") as f:
        if use_fork:
            with mp.get_context("fork").Pool(args.workers, initializer=_actors, initargs=(models,)) as pool:
                for row, ex in pool.imap(episode, jobs, chunksize=1):
                    f.write(json.dumps(row, separators=(",", ":"))+"\n")
                    groups[row["arm"]].append(row)
                    if training and ex is not None:
                        x, pi, z = ex
                        examples.append((tuple(torch.from_numpy(t) for t in x), torch.from_numpy(pi), z))
        else:
            _actors(models)
            for job in jobs:
                row, ex = episode(job)
                f.write(json.dumps(row, separators=(",", ":"))+"\n")
                groups[row["arm"]].append(row)
                if training and ex is not None:
                    x, pi, z = ex
                    examples.append((tuple(torch.from_numpy(t) for t in x), torch.from_numpy(pi), z))
    report = {arm: summarize(rows) for arm, rows in groups.items()}
    print(series, name, json.dumps(report), flush=True)
    return groups, examples, report


def summarize(rows):
    ok = [r for r in rows if r["status"] != "censored"]
    calibration = [(r["prediction"]-r["target"])**2 for r in ok if r.get("prediction") is not None]
    return dict(n=len(rows), censored=len(rows)-len(ok), retained=sum(r["sample"] for r in rows),
                improved=sum((r["dt"], r["dc"]) > (0,0) for r in ok),
                term_wins=sum(r["dt"]>0 for r in ok), dT=sum(r["dt"] for r in ok),
                dC=sum(r["dc"] for r in ok), unlocks=sum(r["unlock"] for r in ok),
                forwards=sum(r.get("forwards",0) for r in rows),
                selected=sum(len(r["selected_actions"]) for r in ok),
                visits=sum(r.get("visits",0) for r in rows),
                seconds=round(sum(r["seconds"] for r in rows),3),
                value_mse=round(sum(calibration)/len(calibration),6) if calibration else None)


def paired(a,b):
    if len(a) != len(b):
        raise ValueError("unmatched lengths")
    result = dict(win=0, loss=0, tie=0, censored=0)
    for x,y in zip(a,b):
        if (x["seed"], x["input_sha"], x["root"]["digest"]) != (y["seed"], y["input_sha"], y["root"]["digest"]):
            raise ValueError("different starts")
        if "censored" in (x["status"],y["status"]):
            result["censored"] += 1
        else:
            left, right = metric_key(x["after"]), metric_key(y["after"])
            result["win" if left < right else "loss" if left > right else "tie"] += 1
    return result


def promote(series, challenger, incumbent):
    pair = paired(challenger, incumbent)
    a, b = summarize(challenger), summarize(incumbent)
    return bool(not pair["censored"] and pair["win"] > pair["loss"] and a["dT"] >= b["dT"]
                and (series == "large" or a["unlocks"] >= b["unlocks"]))


def fit(model, replay, epochs, seed):
    if not replay or not any(z>0 for _,_,z in replay):
        raise ValueError("no certified policy supervision")
    candidate = deepcopy(model).train()
    opt = torch.optim.AdamW(candidate.parameters(), lr=.003, weight_decay=.001)
    rng = random.Random(seed)
    losses = []
    for _ in range(epochs):
        order = list(replay)
        rng.shuffle(order)
        value_loss = policy_loss = 0.
        for i in range(0,len(order),8):
            opt.zero_grad(set_to_none=True)
            batch = order[i:i+8]
            for x,pi,z in batch:
                logits, value = candidate(x)
                policy = -(pi * logits.log_softmax(0)).sum()
                mse = (value-z).square()
                ((policy + 2*mse)/len(batch)).backward()
                policy_loss += float(policy.detach())
                value_loss += float(mse.detach())
            torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        losses.append([round(policy_loss/len(order),6), round(value_loss/len(order),6)])
    delta = {name:sum(float((v-model.state_dict()[k]).abs().sum()) for k,v in candidate.state_dict().items()
                      if k.startswith(name)) for name in ("up.", "transformer.", "policy.", "value.")}
    if min(delta.values()) <= 0:
        raise ValueError("missing parameter update")
    return candidate.eval(), dict(epochs=losses, parameter_delta_l1=delta, examples=len(replay),
                                  positives=sum(z>0 for _,_,z in replay))


def plan(args, series):
    base = 1000000*(SERIES.index(series)+1)
    return dict(train=[[(i%3 if g==0 else 1+i%3, base+10000*g+i, 1 if i%4==0 else 2)
                        for i in range(args.episodes)] for g in range(args.generations)],
                gate=[(1+i%3,base+800000+i,2) for i in range(args.gate)],
                test=[(2+i%2,base+900000+i,2) for i in range(args.test)])


def disjoint(train, gate, test):
    for k in ("input_sha","algebra","root_algebra"):
        x,y,z = ({r[k] for r in rows} for rows in (train,gate,test))
        if x & y or x & z or y & z:
            raise ValueError("cross-split collision: "+k)


def initial(series):
    torch.manual_seed(13017 + SERIES.index(series))
    return ZeroNet(series).eval()


def hash_sources():
    """Hash only the shipped Spinor packages so unrelated libraries in site-packages never change the pin."""
    root = Path(__file__).resolve().parents[2]
    files = {}
    for pkg in ("spinor_simplify", "spinor_mcts", "spinor_egraph_mcts"):
        pkg_dir = root / pkg
        if pkg_dir.is_dir():
            for p in sorted(pkg_dir.rglob("*.py")):
                files[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digest(files)


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=1)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--episodes",type=int,default=120)
    parser.add_argument("--generations",type=int,default=2)
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--gate",type=int,default=18)
    parser.add_argument("--test",type=int,default=32)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--visits",type=int,default=6)
    parser.add_argument("--self-visits",type=int,default=12)
    args = parser.parse_args()
    if not (1 <= args.generations <= 32 and 1 <= args.episodes <= 4096 and 1 <= args.workers <= 16
            and min(args.epochs,args.visits,args.self_visits,args.gate,args.test)>0):
        parser.error("invalid experiment limits")
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    t0 = time.monotonic()
    cfg = dict(args={k:v for k,v in vars(args).items() if k!="out"},
               code=hash_sources(), torch=str(torch.__version__), plans={s:plan(args,s) for s in SERIES},
               gate_rule="W>L and dT >= incumbent and no censor; bridge also unlocks >= incumbent",
               scope="synthetic, shared grammar; test never used for selection")
    write(out/"protocol.json",cfg)
    manifest = dict(pins={}, results={}, protocol=digest(cfg))
    models = {}
    seen = {}
    for series in SERIES:
        champion = initial(series)
        plans = cfg["plans"][series]
        logs = []
        replay = []
        train_rows = []
        best_generation = 0
        for g, cases in enumerate(plans["train"],1):
            groups, examples, counts = run_panel(out,"self"+str(g),dict(selfplay=champion),args,
                                                 series,cases,args.self_visits,True)
            train_rows.extend(groups["selfplay"])
            replay = (replay+examples)[-256:]
            challenger, progress = fit(champion,replay,args.epochs,700+g)
            gate, _, score = run_panel(out,"gate"+str(g),dict(challenger=challenger,incumbent=champion),
                                       args,series,plans["gate"],args.visits)
            disjoint(train_rows,gate["incumbent"],[])
            advance = promote(series,gate["challenger"],gate["incumbent"])
            logs.append(dict(selfplay=counts["selfplay"],training=progress,gate=score,promoted=advance,
                             paired=paired(gate["challenger"],gate["incumbent"])))
            if advance:
                champion = challenger
                best_generation = g
            print(series,"generation",g,"champion",best_generation,flush=True)
        models[series] = champion
        seen[series] = (train_rows,gate["incumbent"])
        manifest["pins"][series] = save_model(champion,out/(series+".pt"))
        manifest["results"][series] = dict(generations=logs, champion=best_generation)
        write(out/"progress.json",manifest)
    if hash_sources() != cfg["code"]:
        raise ValueError("source drift during training")
    write(out/"manifest.json",manifest)
    (out/"progress.json").unlink()
    results = {}
    for series in SERIES:
        champion = load_model(out/(series+".pt"),series,manifest["pins"][series])
        arms = dict(direct=None,uniform=None,initial=initial(series),off=champion,learned=champion)
        panel, _, score = run_panel(out,"test",arms,args,series,cfg["plans"][series]["test"],args.visits)
        disjoint(*seen[series],panel["learned"])
        results[series] = dict(score=score, pairs={k:paired(panel["learned"],panel[k]) for k in arms if k!="learned"},
                               by_level={k:{l:summarize([r for r in rows if r["level"]==l]) for l in (2,3)}
                                         for k,rows in panel.items()})
    if hash_sources() != cfg["code"]:
        raise ValueError("source drift during test")
    write(out/"test.json",dict(results=results,seconds=time.monotonic()-t0, manifest=digest(manifest),
                               cross_split_collisions=0))
    print("sealed",out,round(time.monotonic()-t0,2),"seconds")


if __name__ == "__main__":
    main()
