"""One CUDA learner and batched inference service for CPU symbolic search actors.

The actor processes are started before initializing CUDA. Only encoded numerical
graphs cross the private pipes for inference. No answer, endpoint or external
dataset is an argument to the game. Samples enter replay only after path checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
import traceback

import torch

from spinor_simplify.core.dag import digest
from spinor_simplify.search.zero_net import SignedZeroNet, load_model, save_model
from spinor_simplify.training import zero_continue as game
from spinor_simplify.training.zero_train import (
    disjoint, hash_sources, paired, promote, summarize, write,
)
from spinor_simplify.training.zero_gpu_batch import forward_batch, prepare_batch, forward_prepared

PINS = {
    "large": "d007548b912ec68ccf93891e7bea652fdf05b2998562feaa5282c5469a1c93a9",
    "bridge": "4762cdb891fd316d2c03986764fbda89bc0ed977f8506b013c4e5f6bd807d333",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def curriculum_plan(series, base, n, gate, test, generations):
    """Complete, nonoverlapping seeds. Different gate each generation."""
    require(series in PINS and 1 <= generations <= 6, "invalid series or generations")
    require(1 <= n <= 2048 and 1 <= gate <= 512 and 1 <= test <= 512, "invalid population")
    offset = base + (100000 if series == "bridge" else 0)
    def cases(start, size, generation=None):
        for i in range(size):
            if generation is None:
                level, depth = 2 + i % 2, 2
            else:
                level = min(3, (i % 3) + min(2, generation + int(series == "large")))
                depth = 3 if generation > 0 and i % 4 == 0 else 2
            yield level, start + i, depth
    return dict(train=[list(cases(offset+g*10000,n,g)) for g in range(generations)],
                gate=[list(cases(offset+g*10000+5000,gate)) for g in range(generations)],
                test=list(cases(offset+90000,test)))


class RemoteNet:
    """CPU-side inference proxy. Never owns weights or a CUDA context."""
    signed = True

    def __init__(self, pipe):
        self.pipe = pipe
        self.calls = 0

    def __call__(self, packet):
        self.pipe.send(("infer", [x.numpy() for x in packet]))
        kind, payload = self.pipe.recv()
        require(kind == "prediction", "unexpected inference response")
        logits, value = payload
        require(logits.shape == (len(packet[4]),), "policy shape mismatch")
        self.calls += 1
        return torch.from_numpy(logits), torch.tensor(value, dtype=torch.float32)


def actor(pipe):
    try:
        require(not torch.cuda.is_initialized(), "CUDA was initialized before fork")
        torch.set_num_threads(1)
        while True:
            job = pipe.recv()
            if job is None:
                break
            arm = job[3]
            proxy = RemoteNet(pipe)
            game._MODELS = {arm: None if arm == "uniform" else proxy}
            row, sample = game.episode(job)
            require(row["forwards"] == proxy.calls, "actor/GPU forward mismatch")
            require(row["status"] != "censored" and row["replay"] and row["domain_ok"],
                    "uncertified game, abort generation")
            row.update(cuda_requests=proxy.calls, horizon=job[-1])
            pipe.send(("complete", (row, sample)))
    except (BrokenPipeError, EOFError):
        return
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Actors:
    """Fixed cohorts give reproducible batch membership independent of timings."""
    def __init__(self, workers):
        require(1 <= workers <= 16 and not torch.cuda.is_initialized(), "invalid actor startup")
        self.pool = []
        ctx = mp.get_context("fork")
        for _ in range(workers):
            local, remote = ctx.Pipe()
            p = ctx.Process(target=actor, args=(remote,), daemon=True)
            p.start()
            remote.close()
            self.pool.append((local, p))

    def close(self):
        for pipe, process in self.pool:
            try:
                pipe.send(None)
            except (OSError, EOFError):
                pass
            pipe.close()
        for _, process in self.pool:
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()

    @torch.no_grad()
    def cohort(self, jobs, net, stats):
        active = {}
        results = [None] * len(jobs)
        for i, job in enumerate(jobs):
            pipe = self.pool[i][0]
            pipe.send(job)
            active[i] = pipe
        while active:
            waiting, packets = [], []
            for i, pipe in list(active.items()):
                if not pipe.poll(100):
                    raise TimeoutError("symbolic worker timeout")
                kind, payload = pipe.recv()
                if kind == "error":
                    raise RuntimeError(payload)
                if kind == "complete":
                    results[i] = payload
                    del active[i]
                else:
                    require(kind == "infer" and net is not None, "invalid inference request")
                    waiting.append(pipe)
                    packets.append(tuple(torch.from_numpy(a) for a in payload))
            if not packets:
                continue
            t0 = time.monotonic()
            logits, values = forward_batch(net, packets)
            require(values.is_cuda and all(v.is_cuda for v in logits), "CPU fallback in self-play")
            flat = torch.cat([*logits, values]).cpu().numpy()
            stats["service_seconds"] += time.monotonic()-t0
            stats["batches"] += 1
            stats["graphs"] += len(packets)
            stats["actions"] += sum(len(x[4]) for x in packets)
            stats["batch_histogram"][len(packets)] += 1
            j = 0
            for i, (pipe, v) in enumerate(zip(waiting, logits)):
                pipe.send(("prediction", (flat[j:j+len(v)], float(flat[len(flat)-len(waiting)+i]))))
                j += len(v)
        return results

    def panel(self, out, series, name, models, cases, visits):
        rows, replay, counts = {}, [], {}
        start = time.monotonic()
        with gzip.open(out/(series+"-"+name+".jsonl.gz"), "xt") as f:
            for arm, net in models.items():
                rows[arm] = []
                stats = dict(service_seconds=0., batches=0, graphs=0, actions=0, batch_histogram=Counter())
                jobs = [(series,l,s,arm,visits,h) for l,s,h in cases]
                for i in range(0,len(jobs),len(self.pool)):
                    cohort = jobs[i:i+len(self.pool)]
                    for row, sample in self.cohort(cohort,net,stats):
                        f.write(json.dumps(row,separators=(",",":"))+"\n")
                        rows[arm].append(row)
                        if sample is not None:
                            require(arm=="selfplay", "evaluation sample in replay")
                            x, pi, z = sample
                            # The search already replays the complete selected path.
                            # Only verified unlocks receive full Bridge policy weight.
                            policy_weight = 1. if series=="large" or row["unlock"] else .25
                            replay.append((tuple(torch.from_numpy(t) for t in x),
                                           torch.from_numpy(pi), z, policy_weight))
                require(stats["graphs"]==sum(r["forwards"] for r in rows[arm]),"GPU count mismatch")
                if net is not None:
                    require(stats["graphs"]>0 and stats["batches"]>0,"empty GPU service")
                counts[arm] = {**summarize(rows[arm]), "cuda":stats,
                               "backups":sum(r["value_backups"] for r in rows[arm])}
        elapsed = round(time.monotonic()-start,3)
        print(series,name,elapsed,"s",json.dumps({a:(r["dT"],r["dC"],r["unlocks"],r["forwards"])
                                                      for a,r in counts.items()}),flush=True)
        return rows,replay,dict(arms=counts,wall_seconds=elapsed)


def losses(logits, values, policies, targets, weights, anchor, series):
    """Search-improved policy, bounded utility and a warm-start trust penalty.

    Centering makes the anchor invariant to additive changes in all logits at
    one state. Large preserves the calibrated spacing of disjoint moves.
    """
    policy, trust = [], []
    for z, pi, w, old in zip(logits, policies, weights, anchor):
        policy.append(-w*(pi*z.log_softmax(0)).sum())
        err = z-old
        trust.append((err-err.mean()).square().mean())
    ce = torch.stack(policy).mean()
    mse = (values-targets).square().mean()
    reg = torch.stack(trust).mean()
    return ce+2*mse+(.65 if series=="large" else .075)*reg, torch.stack((ce,mse,reg))


def fit(net, replay, epochs, seed):
    require(next(net.parameters()).is_cuda, "learner requires CUDA")
    require(any(float(p.sum())>0 for _,p,_,_ in replay), "no verified policy samples")
    start = time.monotonic()
    updated = deepcopy(net).train()
    rate = .00055 if net.series=="large" else .0012
    optimizer = torch.optim.AdamW(updated.parameters(),lr=rate,weight_decay=.001)
    rng = random.Random(seed)
    # Prepare each graph once, grouped by action count to reduce padding.
    order = sorted(replay,key=lambda row:len(row[1]))
    batches = []
    with torch.no_grad():
        for i in range(0,len(order),16):
            packets, pis, targets, w = zip(*order[i:i+16])
            x = prepare_batch(packets,"cuda")
            baseline, _ = forward_prepared(net,x)
            batches.append((x, [pi.cuda() for pi in pis], torch.tensor(targets,device="cuda"),
                            w,baseline))
    steps, curve = 0, []
    for _ in range(epochs):
        rng.shuffle(batches)
        sums = torch.zeros(3,device="cuda")
        for x,pi,target,w,prior in batches:
            optimizer.zero_grad(set_to_none=True)
            logits, values = forward_prepared(updated,x)
            loss, terms = losses(logits,values,pi,target,w,prior,net.series)
            require(loss.is_cuda, "learner CPU fallback")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(updated.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            sums += terms.detach()*len(pi)
            steps += 1
        curve.append((sums/len(replay)).cpu().tolist())
    delta = {prefix:sum(float((v-net.state_dict()[k]).abs().sum())
                       for k,v in updated.state_dict().items() if k.startswith(prefix))
             for prefix in ("up.", "down.", "transformer.", "local.", "policy.", "value.")}
    require(min(delta.values())>0,"incomplete model update")
    torch.cuda.synchronize()
    stats = dict(device=str(values.device),epochs=curve,lr=rate,optimizer_steps=steps,
                 parameter_delta_l1=delta,examples=len(replay),positive=sum(z>0 for _,_,z,_ in replay),
                 train_graphs=epochs*len(replay),seconds=time.monotonic()-start)
    return updated.eval(), stats


def train(args, actors):
    start = time.monotonic()
    require(torch.cuda.is_available(),"CUDA unavailable. No CPU fallback.")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.23,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    out = args.out
    out.mkdir(exist_ok=False)
    plans = {s:curriculum_plan(s,args.seed,args.episodes,args.gate,args.test,args.generations)
             for s in PINS}
    cfg = dict(schema="dual-zero-cuda-v1", source=hash_sources(),initial=PINS,plans=plans,
               gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
               actors=args.workers,epochs=args.epochs,train_visits=args.visits,gate_test_visits=6,
               seed=args.seed, deterministic=True, tf32=False, max_replay=256,
               rule="W>L and dT nondecreasing. Bridge additionally needs no unlock loss. No censor.")
    write(out/"protocol.json",cfg)
    manifest = dict(protocol=digest(cfg),pins={},results={})
    starts, candidates, seen = {}, {}, {}
    for series,pin in PINS.items():
        path = args.large if series=="large" else args.bridge
        model = load_model(path,series,pin)
        if not model.signed:
            model = SignedZeroNet.from_incumbent(model)
        net = starts[series] = model.cuda().eval()
        replay, history, gates, generations, winner = [], [], [], [], 0
        for g, cases in enumerate(plans[series]["train"],1):
            rows, fresh, stats = actors.panel(out,series,f"self{g}",{"selfplay":net},cases,args.visits)
            history.extend(rows["selfplay"])
            replay = (replay+fresh)[-256:]
            proposal, training = fit(net,replay,args.epochs,args.seed+g)
            gate,_,metrics = actors.panel(out,series,f"gate{g}",dict(incumbent=net,challenger=proposal),
                                           plans[series]["gate"][g-1],6)
            gates.extend(gate["incumbent"])
            disjoint(history,gates,[])
            pair = paired(gate["challenger"],gate["incumbent"])
            advance = promote(series,gate["challenger"],gate["incumbent"])
            if advance:
                net,winner = proposal,g
            generations.append(dict(selfplay=stats,training=training,gate=metrics,
                                    paired=pair,promoted=advance))
            print(series,"generation",g,pair,"promoted",advance,flush=True)
        # When no generation qualifies, still test the fixed last challenger
        # as research-only. The promoted model remains the original checkpoint.
        candidates[series] = net if winner else proposal
        manifest["pins"][series] = save_model(deepcopy(candidates[series]).cpu(),out/(series+".pt"))
        manifest["results"][series] = dict(generations=generations,promoted=bool(winner),
                                           evaluated_generation=winner or len(generations),
                                           champion_generation=winner)
        seen[series] = (history,gates)
    require(hash_sources()==cfg["source"],"source drift")
    write(out/"manifest.json",manifest)
    tests = {}
    for series,net in candidates.items():
        rows,_,stats = actors.panel(out,series,"test",
                                    dict(uniform=None,incumbent=starts[series],off=net,value=net),
                                    plans[series]["test"],6)
        disjoint(*seen[series],rows["off"])
        tests[series] = dict(score=stats,pairs={k:paired(rows["off"],rows[k])
                                               for k in ("uniform","incumbent","value")})
    torch.cuda.synchronize()
    require(hash_sources()==cfg["source"],"source drift")
    write(out/"test.json",dict(manifest=digest(manifest),results=tests,seconds=time.monotonic()-start,
                                peak_allocated=torch.cuda.max_memory_allocated(),
                                peak_reserved=torch.cuda.max_memory_reserved()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","large","bridge"):
        parser.add_argument("--"+key,required=True,type=Path)
    for k,v in dict(workers=8,episodes=128,gate=40,test=48,epochs=6,visits=12,
                    generations=2,seed=9100000).items():
        parser.add_argument("--"+k,type=int,default=v)
    args = parser.parse_args()
    require(1<=args.epochs<=40 and 1<=args.visits<=48 and 0<=args.seed<=2**31-200000,
            "out-of-range training options")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    pool = Actors(args.workers)
    try:
        train(args,pool)
    finally:
        pool.close()


if __name__=="__main__":
    main()
