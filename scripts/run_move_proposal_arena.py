#!/usr/bin/env python3
"""Hold search and leaf evaluation fixed while testing root candidate policies."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import chess
import numpy as np
import torch

from flychess.arena import artifact, counts
from flychess.move_proposals import evaluate_features, handmade, shortlist
from flychess.value_search import candidates, choose_two_ply
from label_sibling_pairs import sha
from run_lichess_value_study import arenas, material_base
from run_sibling_arena import fast_encode, timed_game, set_threads, START_SECONDS, INCREMENT_SECONDS, MAX_PLIES
from train_move_proposer import WIDTH, read_model
from train_sibling_ranker import SEEDS, SCALE, init, cluster_interval

N_PER_PHASE = 12
CACHED = {}


def selector(board, which, model=None):
    if which == "legacy":
        return candidates(board,WIDTH)[:WIDTH]
    legal, features, mates = evaluate_features(board)
    if which == "handcrafted":
        scores = [handmade(x) for x in features]
    elif which == "learned":
        scores = model(torch.tensor(features,dtype=torch.float32)).squeeze(-1).tolist()
    else:
        raise ValueError("unknown candidate policy")
    return shortlist(legal,mates,scores,WIDTH)


def policy(which,leaf,model=None):
    @torch.inference_mode()
    def choose(board):
        def values(leaves):
            x = fast_encode(leaves)
            return torch.tanh(material_base(x)+SCALE*leaf.net(x).squeeze(-1)).tolist()
        return choose_two_ply(board,values,width=WIDTH,root_moves=selector(board,which,model))
    return choose


def one_pair(job):
    group,fen,seed,opponent,proposers,baseline = job
    if seed not in CACHED:
        CACHED[seed] = (read_model(proposers/f"mlp-{seed}.safetensors","mlp"),
                        init(baseline/f"{seed}-human_residual.safetensors"))
    model,leaf = CACHED[seed]
    learned, control = policy("learned",leaf,model),policy(opponent,leaf)
    return [timed_game(group,fen,c,seed,learned,control,opponent,candidate_name="learned-proposer",
                       event="Flychess root proposal")
            for c in (chess.WHITE,chess.BLACK)]


@torch.inference_mode()
def latency(starts,model,repeats=5):
    stats = {}
    for name in ("legacy","handcrafted","learned"):
        measurements = []
        for _ in range(repeats):
            for _,fen,_ in starts:
                b = chess.Board(fen)
                before = perf_counter_ns()
                selector(b,name,model)
                measurements.append((perf_counter_ns()-before)/1000)
        stats[name] = {"p50_us":median(measurements),"p95_us":float(np.quantile(measurements,.95)),
                       "roots":len(starts),"repeats":repeats}
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("models","baseline","output"):
        p.add_argument(f"--{opt}",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    set_threads()
    evaluation = json.loads((args.models/"evaluation.json").read_text())
    selected = [x for x in evaluation["models"] if x["architecture"]=="mlp"]
    if len(selected)!=len(SEEDS) or not all(r["interval_vs_legacy"][0] > 0 for r in selected):
        raise ValueError("the proposer must first improve held-out recall in both seeds")
    fit = json.loads((args.models/"fit.json").read_text())
    for row in fit["runs"]:
        if sha(args.models/row["file"])!=row["sha256"]:
            raise ValueError("weights changed after evaluation")
    starts_raw = json.loads((args.models/"arena-roots.json").read_text())
    for r in starts_raw:
        w = round(500+500*r["root_value"])
        r["root_value"] = {"wdl_permille":[w,0,1000-w]}
    starts = list(arenas(starts_raw,N_PER_PHASE,24,6291))
    modeled = read_model(args.models/f"mlp-{SEEDS[0]}.safetensors","mlp")
    latency_result = latency(starts,modeled)
    jobs = [(group,fen,seed,opponent,args.models,args.baseline) for seed in SEEDS
            for opponent in ("legacy","handcrafted") for group,fen,_ in starts]
    matches = {}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=set_threads) as workers:
        for i,(job,go) in enumerate(zip(jobs,workers.map(one_pair,jobs),strict=True),start=1):
            k = job[2],job[3]
            matches.setdefault(k,[]).extend(go)
            if i % len(starts) == 0:
                print(k,counts(matches[k]),flush=True)
    result = {"starts":starts,"width":WIDTH,"plies":2,"clock_seconds":START_SECONDS,
              "increment_seconds":INCREMENT_SECONDS,"max_plies":MAX_PLIES,
              "root_proposal_cpu_latency":latency_result,"leaf_scale":SCALE,"matches":[]}
    for (seed,opp),games in matches.items():
        lo = np.array([{"win":1.,"draw":.5,"loss":0.,"unresolved":0.}[g.status] for g in games])
        hi = lo + np.array([g.status=="unresolved" for g in games])
        groups=[g.opening for g in games]
        result["matches"].append({"seed":seed,"opponent":opp,**counts(games),
             "lower_score_bootstrap":cluster_interval(lo,groups),
             "upper_score_bootstrap":cluster_interval(hi,groups),
             "clock_flags":sum(g.termination=="time_forfeit" for g in games),
             "leaf_checkpoint_sha256":sha(args.baseline/f"{seed}-human_residual.safetensors"),
             "games_detail":artifact(games,args.output/f"{seed}-{opp}"/"games")})
    (args.output/"arena.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
