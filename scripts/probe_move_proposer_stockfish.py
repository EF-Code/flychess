#!/usr/bin/env python3
"""Smoke-test matched proposers against heavily node-limited Stockfish 18."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import chess
import chess.engine
import numpy as np

from flychess.arena import artifact, counts
from label_sibling_pairs import sha
from run_lichess_value_study import arenas
from run_move_proposal_arena import policy
from run_sibling_arena import timed_game, set_threads, START_SECONDS, INCREMENT_SECONDS, MAX_PLIES
from train_move_proposer import WIDTH, read_model
from train_sibling_ranker import SEEDS, init, cluster_interval

NODES = 64


def two_colors(job):
    engine_path, group, fen, seed, paths = job
    models, baseline = paths
    leaf = init(baseline/f"{seed}-human_residual.safetensors")
    m = read_model(models/f"mlp-{seed}.safetensors","mlp")
    results = []
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        if engine.id.get("name")!="Stockfish 18":
            raise ValueError("Expected Stockfish 18")
        engine.configure({"Threads":1,"Hash":16})
        for name in ("legacy","learned"):
            g = []
            for fly_color in (chess.WHITE,chess.BLACK):
                token = object()
                def rival(board):
                    return engine.play(board,chess.engine.Limit(nodes=NODES),game=token).move
                g.append(timed_game(group,fen,fly_color,seed,policy(name,leaf,m),rival,"stockfish64",
                                    candidate_name=name,event="Flychess limited Stockfish probe"))
            results.append((name,g))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("engine","models","baseline","output","prior-arena"):
        p.add_argument(f"--{opt}",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    set_threads()
    prior = json.loads(a.prior_arena.read_text())
    if not all(r["lower_score_bootstrap"][0]>.5 for r in prior["matches"]):
        raise ValueError("paired internal strength gate not met")
    evaluation=json.loads((a.models/"evaluation.json").read_text())
    if sha(a.engine)!=evaluation["april"]["engine_sha256"]:
        raise ValueError("unexpected engine binary")
    rows=json.loads((a.models/"arena-roots.json").read_text())
    for r in rows:
        w=round(500+500*r["root_value"])
        r["root_value"]={"wdl_permille":[w,0,1000-w]}
    starts=list(arenas(rows,4,24,623983))
    jobs=[(str(a.engine.resolve()),group,fen,seed,(a.models,a.baseline))
          for seed in SEEDS for group,fen,_ in starts]
    results={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=set_threads) as workers:
        for (_,_,_,seed,_), pairs in zip(jobs,workers.map(two_colors,jobs),strict=True):
            for arm,games in pairs:
                results.setdefault((seed,arm),[]).extend(games)
    summary={"engine_sha256":sha(a.engine),"stockfish_nodes_requested":NODES,
             "clock_seconds":START_SECONDS,"increment_seconds":INCREMENT_SECONDS,"max_plies":MAX_PLIES,
             "starts":starts,"width":WIDTH,"matches":[]}
    for seed in SEEDS:
        control=results[(seed,"legacy")]
        new=results[(seed,"learned")]
        points=lambda rs: np.array([{"win":1.,"draw":.5,"loss":0.,"unresolved":0.}[r.status] for r in rs])
        low,high=points(new)-points(control)-np.array([r.status=="unresolved" for r in control]),points(new)-points(control)+np.array([r.status=="unresolved" for r in new])
        summary["matches"].append({"seed":seed,"legacy":counts(control),"learned":counts(new),
            "flagged":sum(g.termination=="time_forfeit" for g in control+new),
            "paired_delta_bounds":[float(low.mean()),float(high.mean())],
            "paired_lower_interval":cluster_interval(low,[g.opening for g in new]),
            "games":{"legacy":artifact(control,a.output/f"{seed}-legacy"/"games"),
                     "learned":artifact(new,a.output/f"{seed}-learned"/"games")}})
    (a.output/"stockfish64.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({"matches":[{k:v for k,v in row.items() if k!="games"} for row in summary["matches"]]}),flush=True)


if __name__ == "__main__":
    main()
