#!/usr/bin/env python3
"""Compare human-game supervision and a material prior at equal update budgets."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
from random import Random
import time

import chess
import numpy as np
import torch
from torch import nn
from torch.nn.functional import mse_loss
from safetensors.torch import save_file

from flychess.arena import artifact, counts, play
from flychess.flynet import FLYNET_FEATURES, encode_flynet_board
from flychess.flynet_training import sha256_file
from flychess.search_labels import verify_rows
from flychess.value_search import choose_two_ply


def material_base(x):
    counts=x[:,:768].reshape(-1,2,6,64).sum(-1)
    piece_values=x.new_tensor([1,3.2,3.3,5,9,0])
    return ((counts[:,0]-counts[:,1])*piece_values).sum(-1)*x[:,768]/4


class ValueModel(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        self.residual=residual
        self.net=nn.Sequential(nn.Linear(FLYNET_FEATURES,38),nn.LayerNorm(38),nn.Tanh(),nn.Linear(38,1))

    def forward(self,x):
        raw=self.net(x).squeeze(-1)
        return torch.tanh(raw + material_base(x) if self.residual else raw)


def encode(boards):
    return torch.from_numpy(np.array([encode_flynet_board(b) for b in boards],dtype=np.float32))


def wdl(row):
    wins,_,losses=row["wdl_permille"]
    return (wins-losses)/1000


def xy(rows):
    return encode([chess.Board(r["fen"]) for r in rows]),torch.tensor(
        [wdl(r["root_value"]) for r in rows],dtype=torch.float32)


def load(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        rows=[json.loads(s) for s in f]
    return rows,verify_rows(rows)


def arenas(rows, per_group, early, seed):
    """Preselect by phase and rough balance, independently of model outputs."""
    rng=Random(seed)
    rows=list(rows)
    rng.shuffle(rows)
    used=set()
    for phase in ("middle","end"):
        selected=0
        for r in rows:
            b=chess.Board(r["fen"])
            pieces=len(b.piece_map())
            if b.ply()<early or r["game"] in used or abs(wdl(r["root_value"]))>.87:
                continue
            if (phase=="middle" and pieces<19) or (phase=="end" and not 7<=pieces<=18):
                continue
            used.add(r["game"])
            selected+=1
            yield (f"{phase}-{selected:02d}",r["fen"],r["game"])
            if selected==per_group:
                break
        if selected!=per_group:
            raise ValueError(f"insufficient held {phase} games: {selected}")


def fit(train, *, seed, steps, batch, residual):
    x,y=train
    torch.manual_seed(seed)
    order=torch.randint(len(x),(steps,batch),generator=torch.Generator().manual_seed(seed+113))
    m=ValueModel(residual)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    start=time.perf_counter()
    for ix in order:
        opt.zero_grad(set_to_none=True)
        mse_loss(m(x[ix]),y[ix]).backward()
        opt.step()
    return m.eval(),time.perf_counter()-start


@torch.inference_mode()
def evaluate(m, pair, child_pair):
    x,y=pair
    vals=torch.cat([m(xi) for xi in x.split(128)])
    feat,signs=child_pair
    ranked=0
    if len(feat):
        predicted=torch.cat([m(xi) for xi in feat.reshape(-1,FLYNET_FEATURES).split(256)])
        # Candidate zero is the better teacher action. Values describe the opponent in the child.
        ranked=float((predicted.reshape(-1,2)[:,0] < predicted.reshape(-1,2)[:,1]).float().sum())
    return {"mae":float((vals-y).abs().mean()),"mse":float(mse_loss(vals,y)),
            "tactical_pairs":len(signs),"tactical_correct":int(ranked)}


def tactical_pairs(rows):
    boards=[]
    for r in rows:
        c=r["candidates"]
        if len(c)<2:
            continue
        a,b=c[0],min(c[1:],key=wdl)
        if wdl(a)-wdl(b)<.20:
            continue
        root=chess.Board(r["fen"])
        children=[]
        for move in (a,b):
            child=root.copy()
            child.push_uci(move["uci"])
            children.append(child)
        if any(x.is_game_over(claim_draw=False) for x in children):
            continue
        boards.extend(children)
    return encode(boards).reshape(-1,2,FLYNET_FEATURES) if boards else torch.zeros((0,2,FLYNET_FEATURES)),range(len(boards)//2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic",required=True,type=Path)
    p.add_argument("--human",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[1701,2083])
    p.add_argument("--steps",type=int,default=384)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--per-phase",type=int,default=8)
    p.add_argument("--plies",type=int,default=160)
    a=p.parse_args()
    if min(a.steps,a.batch,a.per_phase,a.plies)<1 or len(set(a.seeds))!=len(a.seeds):
        p.error("positive settings and distinct seeds required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    synth,synt_stats=load(a.synthetic)
    human,human_stats=load(a.human)
    # Guard cross-corpus overlap with the full human validation/test set.
    eval_keys={r["board_key"] for r in human if r["split"]!="train"}
    old=[r for r in synth if r["split"]=="train" and r["board_key"] not in eval_keys]
    new=[r for r in human if r["split"]=="train"]
    hand=min(len(old),len(new))
    rng=Random(48101)
    if len(old)>hand:
        old=rng.sample(old,hand)
    if len(new)>hand:
        new=rng.sample(new,hand)
    ds={"synthetic":xy(old),"human":xy(new)}
    test=[r for r in human if r["split"]=="test"]
    validation=[r for r in human if r["split"]=="validation"]
    eval_data={"validation":(xy(validation),tactical_pairs(validation)),
               "test":(xy(test),tactical_pairs(test))}
    starts=list(arenas(test,a.per_phase,24,48801))
    assert not (set(r["board_key"] for r in old+new) & {chess.Board(f).epd(en_passant="legal") for _,f,_ in starts})
    a.output.mkdir(parents=True,exist_ok=True)
    scores={}
    arena_results=[]
    for seed in a.seeds:
        models={}
        for name,corpus,res in (("synthetic","synthetic",False),("human","human",False),
                                ("human_residual","human",True)):
            m,seconds=fit(ds[corpus],seed=seed,steps=a.steps,batch=a.batch,residual=res)
            models[name]=m
            vals={k:evaluate(m,*t) for k,t in eval_data.items()}
            dest=a.output/f"{seed}-{name}.safetensors"
            save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(dest))
            scores[f"{seed}-{name}"]={"seed":seed,"arm":name,"wall_seconds":round(seconds,3),
                                      "parameters":sum(p.numel() for p in m.parameters()),
                                      "checkpoint_sha256":sha256_file(dest),"validation":vals["validation"],"test":vals["test"]}
            print("VALUE",seed,name,vals["test"],flush=True)
        for name in ("human","human_residual"):
            results=[]
            old_model=models["synthetic"]
            new_model=models[name]
            for position,fen,game in starts:
                for color in (chess.WHITE,chess.BLACK):
                    @torch.inference_mode()
                    def move(board,m):
                        return choose_two_ply(board,lambda boards:m(encode(boards)).tolist(),width=4)
                    results.append(play((position,""),color,lambda b:move(b,new_model),
                                        lambda b:move(b,old_model),opponent_name="synthetic",
                                        seed=seed,max_plies=a.plies,start_fen=fen))
            counts_row=counts(results)
            print("MATCH",seed,name,counts_row,flush=True)
            pairs=[]
            for i in range(0,len(results),2):
                a1,a2=results[i:i+2]
                assert a1.opening==a2.opening and a1.fly_color!=a2.fly_color
                pts=sum({"win":1,"draw":.5,"loss":0,"unresolved":0}[g.status] for g in (a1,a2))
                high=pts+sum(g.status=="unresolved" for g in (a1,a2))
                pairs.append([a1.opening,pts,high])
            arena_results.append({"seed":seed,"candidate":name,**counts_row,"pair_point_bounds":pairs,
                                  "games":artifact(results,a.output/f"{seed}-{name}"/"games")})
    out={"protocol":"flynet-human-position-study-v1","colab":"COLAB_RELEASE_TAG" in os.environ,
         "torch":str(torch.__version__),"synthetic_sha256":sha256_file(a.synthetic),
         "human_sha256":sha256_file(a.human),"synthetic_source":synt_stats,"human_source":human_stats,
         "training_positions_per_arm":hand,"steps":a.steps,"batch":a.batch,
         "plies":a.plies,"starts":starts,"test_positions":len(test),
         "values":scores,"matches":arena_results}
    (a.output/"study.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
