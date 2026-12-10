#!/usr/bin/env python3
"""Re-score a game-stratified holdout slice with four times the teacher budget."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random

import chess
import chess.engine
import numpy as np
import torch

from flychess.search_labels import labels_from_pv
from label_sibling_pairs import sha
from run_move_proposal_arena import selector
from train_move_proposer import read_model
from train_sibling_ranker import SEEDS, cluster_interval

DEEP = 131072
SAMPLE = 128
SEED = 82103


def deep_labels(job):
    binary, rows = job
    out = []
    with chess.engine.SimpleEngine.popen_uci(binary) as sf:
        if sf.id.get("name")!="Stockfish 18":
            raise ValueError("Expected Stockfish 18")
        sf.configure({"Threads":1,"Hash":16,"UCI_ShowWDL":True})
        for row in rows:
            b = chess.Board(row["fen"])
            labels = labels_from_pv(b,sf.analyse(b,chess.engine.Limit(nodes=DEEP),multipv=3,game=object()))
            out.append(labels[0]["uci"])
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("engine","models","output"):
        parser.add_argument(f"--{arg}",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluated = json.loads((args.models/"evaluation.json").read_text())
    if sha(args.engine)!=evaluated["april"]["engine_sha256"]:
        raise ValueError("unexpected teacher binary")
    test = json.loads((args.models/"arena-roots.json").read_text())
    Random(SEED).shuffle(test)
    groups, chosen = set(), []
    for root in test:
        if root["game"] not in groups:
            groups.add(root["game"])
            chosen.append(root)
            if len(chosen)==SAMPLE:
                break
    binary = str(args.engine.resolve())
    jobs = [(binary,chosen[i:i+16]) for i in range(0,len(chosen),16)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        keys = [m for batch in pool.map(deep_labels,jobs) for m in batch]
    seq = [r["game"] for r in chosen]
    moves = [chess.Move.from_uci(m) for m in keys]
    boards = [chess.Board(row["fen"]) for row in chosen]
    original = [r["candidates"][0]["uci"] for r in chosen]
    teacher_top3 = [{m["uci"] for m in r["candidates"]} for r in chosen]
    def hits(which,model=None):
        return np.array([move in selector(board,which,model) for board,move in
                         zip(boards,moves,strict=True)],dtype=float)
    legacy, hand = hits("legacy"),hits("handcrafted")
    scores = {}
    for seed in SEEDS:
        m = read_model(args.models/f"mlp-{seed}.safetensors","mlp")
        hit = hits("learned",m)
        scores[str(seed)] = {"recall":float(hit.mean()),"delta_vs_legacy":float((hit-legacy).mean()),
                            "interval_vs_legacy":cluster_interval(hit-legacy,seq),
                            "delta_vs_handcrafted":float((hit-hand).mean()),
                            "interval_vs_handcrafted":cluster_interval(hit-hand,seq)}
    result = {"month":"2013-04","nodes":DEEP,"multipv":3,"seed":SEED,"roots":len(chosen),
              "exact_top_agreement":sum(deep==shallow for deep,shallow in zip(keys,original)),
              "deeper_top_in_shallow_top3":sum(deep in pool for deep,pool in zip(keys,teacher_top3)),
              "legacy":float(legacy.mean()),"handcrafted":float(hand.mean()),"mlp":scores,
              "positions":[{"game":r["game"],"fen":r["fen"],"original_best":orig,"deeper_best":deep}
                           for r,orig,deep in zip(chosen,original,keys,strict=True)]}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="positions"}),flush=True)


if __name__ == "__main__":
    main()
