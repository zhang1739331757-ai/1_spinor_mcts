"""Continue both incumbents on source-only curricula. No file input except pinned weights."""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
from pathlib import Path
from random import Random
import time

import torch

from spinor_simplify import SearchBudget, parse_packet
from spinor_simplify.core.cache import cached_metric, clear_metric_cache
from spinor_simplify.core.dag import digest
from spinor_simplify.direct.dispatcher import DirectDispatcher
from spinor_simplify.search.zero import check, search_root, validate_source
from spinor_simplify.search.zero_net import SignedZeroNet, load_model, save_model
from .zero_sources import _coupled, _wide, _angle, _square
from .zero_train import (disjoint, fit, hash_sources, paired, promote, source_key,
                         summarize, write)

PINS = dict(large="f1c35119fae602d24ba8c5ea7f9c52a34745365ef3f5238a0c95bc69898a24ad",
            bridge="4762cdb891fd316d2c03986764fbda89bc0ed977f8506b013c4e5f6bd807d333")
_MODELS = {}


def curriculum(series, level, seed):
    """Correlate products and signs, never compute an endpoint or hide a path."""
    rng = Random(seed)
    n = rng.choice([5, 5, 6])
    labels = [str(i + 1) for i in range(n)]
    row = [rng.choice((-1, 1)) for _ in labels]
    rows = [row]
    if series == "large":
        width = (16, 32, 64, 112)[level]
        terms = _wide(rng, labels, width // 4)
        # Sample mixed determinant supports with both equal and unequal coefficients.
        # All pairings and signs are chosen at the source, without rewriting a seed.
        while len(terms) < width:
            a, b, c, d = rng.sample(labels, 4)
            x, y = rng.sample((_angle, _square), 2)
            tag = y(*rng.sample(labels, 2)) + '^(' + str(rng.choice((-2, -1, 1, 2))) + ')'
            if rng.random() < .5:
                tag += '/' + x(*rng.sample(labels, 2))
            q = rng.choice((-3,-2,-1,1,2,3))
            r = rng.choice((q, -q, -q, 2*q))
            if rng.random() < .55:
                left, right = f'{x(a,b)}*{x(c,d)}', f'{x(a,c)}*{x(b,d)}'
            else:
                left, right = f'{x(a,b)}*{y(b,d)}', f'{x(a,c)}*{y(c,d)}'
            terms += [f'{q}*{left}*{tag}', f'{r}*{right}*{tag}']
    elif series == "bridge":
        terms = _coupled(rng, labels, row, (6, 10, 14, 20)[level])
        if seed % 4:
            # Add coefficient and denominator ambiguity. Some blocks can
            # no longer contract. Selection still requires exact replay.
            group = rng.choice((_angle,_square))(*rng.sample(labels, 2))
            for i, t in enumerate(terms):
                if rng.random() < .32:
                    terms[i] = f"{rng.choice((-2,-1,2))}*{t}"
            clutter = _wide(rng, labels, 4+2*level)
            terms.extend(f"({t})*{group}" for t in clutter)
        if level >= 1 and seed % 3:
            # Several signed momentum rows share legs. No reduction of the
            # original relation set or assumption of an on-shell subamplitude.
            labels += [str(n+1), str(n+2)]
            rows = [row + [0, 0], [1, -1, 1] + [0] * (n-3) + [1, 1]]
            if level >= 2:
                side = labels[:3] + labels[-2:]
                terms += _coupled(rng, side, [1,-1,1,1,1], 6)
    else:
        raise ValueError("unknown curriculum")
    rng.shuffle(terms)
    return parse_packet(" + ".join(terms), labels=labels, relations=rows)


def episode(job):
    series, level, seed, arm, visits, horizon = job
    started = time.monotonic()
    clear_metric_cache()
    net = _MODELS[arm]
    training = arm == "selfplay"
    pure = series == "large"
    b = SearchBudget(zero_series=series, zero_route="pure" if pure else "regions",
                     zero_batch_width=(1, 4, 12, 24)[level] if pure else 1,
                     mode="learned" if net is not None else "uniform", device="cpu",
                     structural_limit=0, max_native_actions=32768, seed=seed+149,
                     value="whole_gain" if arm in ("value", "selfplay") else "constant",
                     root_dirichlet_alpha=.3, root_dirichlet_epsilon=.45 if training else 0.,
                     root_visits_per_round=visits, tool_calls_per_round=0 if pure else visits,
                     max_rounds=1, candidate_limit=24, horizon=horizon)
    packet = validate_source(curriculum(series, level, seed), b)
    tools = DirectDispatcher(started + 45, allow_exact_chart=False)
    d, opening = packet.source_dag, []
    root = d if pure else tools.grouped_loop(d, opening, guards=packet.source_nonzero_guards)
    info = dict(level=level, arm=arm, seed=seed, series=series, source=cached_metric(d),
                root=cached_metric(root), input_sha=packet.canonical_packet_sha256,
                algebra=source_key(d), root_algebra=source_key(root), opening_steps=len(opening))
    end, path, row, sample = search_root(root, tools, packet.source_nonzero_guards, b,
                                         net, [], training=training)
    info.update(row)
    if any(r.get("reason") for r in tools.log) or (pure and tools.log):
        raise ValueError("invalid tool trace")
    if row["status"] == "censored":
        info.update(sample=False, seconds=time.monotonic()-started)
        return info, None
    cert = check(packet, opening+path, end)
    m = cached_metric(end)
    from spinor_simplify.search.zero import utility
    info.update(dt=info["root"]["T"]-m["T"], dc=info["root"]["C"]-m["C"],
                replay=cert["accepted"], domain_ok=cert["exact_common_domain_nonempty"],
                guards=cert["complete_nonzero_conditions"], path_hash=digest(opening+path),
                target=utility(info["root"], m, series, info["unlock"]), sample=sample is not None,
                seconds=round(time.monotonic()-started, 5))
    if sample is None:
        return info, None
    x, pi, z = sample
    if (path and row["selected_actions"] and abs(float(pi.sum())-1.) > 1e-5) or z != info["target"]:
        raise ValueError("invalid improved policy or value")
    return info, ([v.numpy() for v in x], pi.numpy(), z)


def panel(out, series, name, models, cases, visits, workers):
    global _MODELS
    _MODELS = models
    rows, data = {a: [] for a in models}, []
    jobs = [(series, l, s, a, visits, h) for l,s,h in cases for a in models]
    use_fork = workers > 1 and "fork" in mp.get_all_start_methods()
    with gzip.open(out/f"{series}-{name}.jsonl.gz","xt") as f:
        if use_fork:
            with mp.get_context("fork").Pool(workers) as pool:
                for row, ex in pool.imap(episode, jobs):
                    f.write(json.dumps(row, separators=(",",":"))+"\n")
                    rows[row["arm"]].append(row)
                    if ex is not None:
                        x, pi, z = ex
                        data.append((tuple(torch.from_numpy(t) for t in x),torch.from_numpy(pi),z))
        else:
            for job in jobs:
                row, ex = episode(job)
                f.write(json.dumps(row, separators=(",",":"))+"\n")
                rows[row["arm"]].append(row)
                if ex is not None:
                    x, pi, z = ex
                    data.append((tuple(torch.from_numpy(t) for t in x),torch.from_numpy(pi),z))
    _MODELS = {}
    stats = {a:summarize(group) for a,group in rows.items()}
    print(series, name, json.dumps(stats), flush=True)
    return rows, data, stats


def schedule(base, episodes, gate, test):
    return dict(train=[[(i%3+g, base+10000*g+i, 1 if i%4==0 else 2) for i in range(episodes)]
                       for g in range(2)],
                gate=[(2+i%2,base+20000+i,2) for i in range(gate)],
                test=[(2+i%2,base+30000+i,2) for i in range(test)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--gate", type=int, default=32)
    parser.add_argument("--test", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    plans = {s:schedule(7100000+100000*i,args.episodes,args.gate,args.test) for i,s in enumerate(PINS)}
    cfg = dict(code=hash_sources(), plans=plans, torch=str(torch.__version__), incumbents=PINS,
               workers=args.workers, train_visits=10, gate_test_visits=6, epochs=6,
               rule="lexicographic W>L without dT regression or censor, bridge also needs no unlock loss")
    write(out/"protocol.json",cfg)
    manifest = dict(protocol=digest(cfg), pins={}, results={})
    seen, old = {}, {}
    for series, pin in PINS.items():
        old[series] = load_model(args.models/(series+".pt"),series,pin)
        current = SignedZeroNet.from_incumbent(old[series])
        replay, train, logs, champion = [], [], [], 0
        for g, cases in enumerate(plans[series]["train"],1):
            rows, fresh, stats = panel(out,series,f"self{g}",dict(selfplay=current),cases,10,args.workers)
            replay = (replay+fresh)[-192:]
            train += rows["selfplay"]
            proposed, losses = fit(current,replay,6,450+g)
            gate, _, score = panel(out,series,f"gate{g}",dict(incumbent=current,challenger=proposed),
                                   plans[series]["gate"],6,args.workers)
            disjoint(train,gate["incumbent"],[])
            advance = promote(series,gate["challenger"],gate["incumbent"])
            logs.append(dict(selfplay=stats, training=losses, gate=score, promoted=advance,
                             paired=paired(gate["challenger"],gate["incumbent"])))
            if advance:
                current, champion = proposed, g
            print(series, "champion", champion, flush=True)
        seen[series] = train, gate["incumbent"]
        if not champion:
            # Keep the exact v1 schema and bytes if neither contender qualified.
            current = old[series]
        manifest["pins"][series] = save_model(current, out/(series+".pt"))
        manifest["results"][series] = dict(champion=champion, generations=logs)
    if cfg["code"] != hash_sources():
        raise ValueError("runtime drift")
    write(out/"manifest.json",manifest)
    tests = {}
    for series, pin in manifest["pins"].items():
        net = load_model(out/(series+".pt"),series,pin)
        arms = dict(uniform=None, previous=old[series], off=net, value=net)
        rows, _, stats = panel(out,series,"test",arms,plans[series]["test"],6,args.workers)
        disjoint(*seen[series],rows["off"])
        tests[series] = dict(score=stats, pairs={a:paired(rows["off"],rows[a]) for a in arms if a!="off"})
    if cfg["code"] != hash_sources():
        raise ValueError("runtime drift")
    write(out/"test.json",dict(results=tests,seconds=time.monotonic()-start,
                                cross_split_collisions=0,manifest=digest(manifest)))


if __name__ == "__main__":
    main()
