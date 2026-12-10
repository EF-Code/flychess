#!/usr/bin/env python3
"""Controlled FlyNet value training and a shared two-ply match."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import mean
import time

import chess
import numpy as np
import torch
from torch.nn.functional import mse_loss

from flychess.arena import artifact, counts, material_policy, play
from flychess.flynet import encode_flynet_board
from flychess.flynet_training import sha256_file
from flychess.search_labels import verify_rows
from flychess.value_controls import models
from flychess.value_search import choose_two_ply

OPENINGS = (
    ("italian", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"),
    ("sicilian-alapin", "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5"),
    ("french-tarrasch", "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6"),
    ("queens-indian", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6"),
    ("catalan", "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6 g2g3"),
    ("english-four-knights", "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6"),
)


def encode(boards, device):
    return torch.tensor(np.array([encode_flynet_board(b) for b in boards], dtype=np.float32),device=device)


def dataset(path, device):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    stats = verify_rows(rows)
    # Exact opening positions are reserved from supervised fitting.
    opening_keys = set()
    for _, prefix in OPENINGS:
        b=chess.Board()
        for uci in prefix.split():
            b.push_uci(uci)
            opening_keys.add(b.epd(en_passant="legal"))
    data={}
    for split in ("train","validation","test"):
        chosen=[r for r in rows if r["split"]==split and r["board_key"] not in opening_keys]
        if not chosen:
            raise ValueError(f"{split} is empty")
        x=encode([chess.Board(r["fen"]) for r in chosen],device)
        wdls=[r["root_value"]["wdl_permille"] for r in chosen]
        y=torch.tensor([(w-l)/1000 for w,_d,l in wdls],dtype=torch.float32,device=device)
        data[split]=(x,y)
    return data,stats


@torch.no_grad()
def metrics(model, pair):
    x,y=pair
    p=torch.cat([model(v).float() for v in x.split(128)])
    return {"mae":float((y-p).abs().mean()),"mse":float(mse_loss(p,y)),
            "constant_0_mae":float(y.abs().mean()),"positions":len(y)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[1701,2083])
    p.add_argument("--steps",type=int,default=384)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--max-plies",type=int,default=96)
    p.add_argument("--openings",type=int,choices=range(1,len(OPENINGS)+1),default=len(OPENINGS))
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    if min(a.steps,a.batch,a.max_plies)<1 or len(set(a.seeds))!=len(a.seeds):
        p.error("positive settings and distinct seeds are required")
    torch.set_num_threads(1)
    if a.device=="cpu":
        torch.use_deterministic_algorithms(True)
    data,stats=dataset(a.dataset,a.device)
    a.output.mkdir(parents=True,exist_ok=True)
    x,y=data["train"]
    records=[]
    for seed in a.seeds:
        generator=torch.Generator().manual_seed(seed+113)
        batches=torch.randint(len(x),(a.steps,a.batch),generator=generator).to(a.device)
        arms,arch=models(seed+201,seed,a.device)
        for name,model in arms.items():
            model.train()
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            param=sum(v.numel() for v in model.parameters())
            t=time.perf_counter()
            for ix in batches:
                opt.zero_grad(set_to_none=True)
                loss=mse_loss(model(x[ix]),y[ix])
                loss.backward()
                opt.step()
            if a.device=="cuda":
                torch.cuda.synchronize()
            seconds=time.perf_counter()-t
            model.eval()
            measured={key:metrics(model,data[key]) for key in ("train","validation","test")}
            print("TRAIN",seed,name,param,measured["test"],flush=True)
            from safetensors.torch import save_file
            checkpoint=a.output/f"{seed}-{name}.safetensors"
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(checkpoint))
            model.to("cpu")
            matches=[]
            def eval_leaves(boards):
                with torch.inference_mode():
                    return model(encode(boards,"cpu")).tolist()
            for i,op in enumerate(OPENINGS[:a.openings]):
                op_seed=5507+i
                for color in (chess.WHITE,chess.BLACK):
                    g=play(op,color,lambda b:choose_two_ply(b,eval_leaves,width=4),
                           material_policy(op_seed),opponent_name="material",seed=op_seed,max_plies=a.max_plies)
                    matches.append(g)
            paths=a.output/f"{seed}-{name}"/"games"
            record={"seed":seed,"name":name,"architecture":arch,"parameters":param,
                    "training_seconds":round(seconds,3),"value":measured,
                    "game_score":counts(matches),
                    "median_of_game_p50_us":round(float(np.median([g.fly_p50_us for g in matches if g.fly_p50_us is not None])),1),
                    "games":artifact(matches,paths),"checkpoint":checkpoint.name,
                    "checkpoint_sha256":sha256_file(checkpoint)}
            print("ARENA",seed,name,record["game_score"],flush=True)
            records.append(record)
    out={"protocol":"flynet-matched-value-controls-v1","colab":"COLAB_RELEASE_TAG" in os.environ,
         "torch":str(torch.__version__),"train_device":a.device,"torch_threads":1,
         "dataset_sha256":sha256_file(a.dataset),"dataset":stats,
         "steps":a.steps,"batch":a.batch,"loss":"WDL expected score MSE","seeds":a.seeds,
         "max_plies_after_opening":a.max_plies,"opening_moves":dict(OPENINGS[:a.openings]),
         "search":{"depth":2,"width":4,"move_order":"capture/promotion/check; keep immediate mates","cpu":True},
         "models":records}
    (a.output/"controls.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for name in ("flynet","rewired","dense"):
        m=[r for r in records if r["name"]==name]
        print("SUMMARY",name,"test_mae",round(mean(r["value"]["test"]["mae"] for r in m),6),
              "wins_draws_losses_unresolved",[sum(r["game_score"][k] for r in m) for k in
                                              ("wins","draws","losses","unresolved")],flush=True)


if __name__=="__main__":
    main()
