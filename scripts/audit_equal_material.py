#!/usr/bin/env python3
"""Test learned chess values on equal-material alternatives in a fresh archive."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random

import chess
import numpy as np
import torch
from safetensors.torch import load_file

from flychess.arena import artifact, counts, play
from flychess.value_search import choose_two_ply
from run_lichess_value_study import ValueModel, arenas, encode, load, material_base, wdl


def inventory(board):
    """Exact counts by color and piece type, including promotions."""
    return tuple(len(board.pieces(piece,color)) for color in (chess.WHITE,chess.BLACK)
                 for piece in chess.PIECE_TYPES)


def find_pairs(rows, min_gap=.20):
    """Use one pair per root: the widest teacher gap among equal-inventory moves."""
    items=[]
    for row in rows:
        root=chess.Board(row["fen"])
        children=[]
        for c in row["candidates"]:
            board=root.copy()
            board.push_uci(c["uci"])
            if not board.is_game_over(claim_draw=False):
                children.append((wdl(c),c["uci"],inventory(board),board))
        valid=[(a[0]-b[0],a[1],b[1],a[3],b[3]) for a in children for b in children
               if a[2]==b[2] and a[0]-b[0]>=min_gap]
        if valid:
            gap,better,worse,board_a,board_b=max(valid,key=lambda p:p[:3])
            items.append((row["game"],row["ply"],gap,better,worse,board_a,board_b))
    return items


def cluster_bounds(rows, *, seed=53393, repeats=2000):
    grouped=defaultdict(list)
    for game,score in rows:
        grouped[game].append(score)
    if len(grouped)<2:
        raise ValueError("need at least two game clusters")
    rng=Random(seed)
    groups=[(sum(v),len(v)) for _,v in sorted(grouped.items())]
    boots=[]
    for _ in range(repeats):
        draw=rng.choices(groups,k=len(groups))
        boots.append(sum(p for p,n in draw)/sum(n for p,n in draw))
    return [float(v) for v in np.quantile(boots,[.025,.975])]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh",required=True,type=Path)
    p.add_argument("--exclude",nargs="+",required=True,type=Path)
    p.add_argument("--models",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[1701,2083])
    p.add_argument("--per-phase",type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(1)
    test,_=load(a.fresh)
    excluded={r["board_key"] for f in a.exclude for r in load(f)[0]}
    keep=[r for r in test if r["board_key"] not in excluded]
    items=find_pairs(keep)
    assert len({r[:2] for r in items})==len(items)
    x=encode([b for r in items for b in r[-2:]])
    ids=[r[0] for r in items]
    mat=torch.tanh(material_base(x)).reshape(-1,2)
    assert torch.equal(mat[:,0],mat[:,1])
    out={"protocol":"flynet-equal-material-audit-v1","torch":str(torch.__version__),
         "roots_before_cross_corpus_filter":len(test),"roots_after_filter":len(keep),
         "pairs":len(items),"game_clusters":len(set(ids)),"min_teacher_gap":.2,
         "median_teacher_gap":float(np.median([r[2] for r in items])),
         "material_only_pair_accuracy":.5,"models":{},"material_matches":[]}
    a.output.mkdir(parents=True,exist_ok=True)
    starts=list(arenas(keep,a.per_phase,24,28713))
    out["starts"]=starts
    for seed in a.seeds:
        saved_scores={}
        for arm in ("synthetic","human","human_residual"):
            model=ValueModel(arm=="human_residual")
            model.load_state_dict(load_file(str(a.models/f"{seed}-{arm}.safetensors")))
            model.eval()
            y=torch.cat([model(xs) for xs in x.split(128)]).reshape(-1,2)
            # All children are scored from the opponent's point of view.
            diff=y[:,1]-y[:,0]
            tie=diff.abs()<=1e-8
            score=torch.where(tie,.5,(diff>0).float()).tolist()
            result={"pair_accuracy":float(np.mean(score)),"ci95_game_bootstrap":cluster_bounds(zip(ids,score)),
                    "ties":int(tie.sum()),"correct":int((diff>1e-8).sum())}
            saved_scores[arm]=score
            if arm=="human_residual":
                paired=[r-v for r,v in zip(score,saved_scores["human"])]
                result["paired_gain_over_human"]=float(np.mean(paired))
                result["paired_gain_ci95"]=cluster_bounds(zip(ids,paired))
            out["models"][f"{seed}-{arm}"]=result
            print("PAIRS",seed,arm,result,flush=True)
            if arm!="human_residual":
                continue
            games=[]
            def learned(board):
                return choose_two_ply(board,lambda bs:model(encode(bs)).tolist(),width=4)
            def material(board):
                return choose_two_ply(board,lambda bs:torch.tanh(material_base(encode(bs))).tolist(),width=4)
            for name,fen,_ in starts:
                for color in (chess.WHITE,chess.BLACK):
                    games.append(play((name,""),color,learned,material,opponent_name="material-only",
                                      seed=seed,max_plies=160,start_fen=fen))
            points=counts(games)
            print("MATERIAL_MATCH",seed,points,flush=True)
            out["material_matches"].append({"seed":seed,**points,
                "games":artifact(games,a.output/str(seed)/"games")})
    (a.output/"equal-material.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
