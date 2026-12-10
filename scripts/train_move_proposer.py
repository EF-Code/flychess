#!/usr/bin/env python3
"""Train and validate a compact listwise proposer before opening April."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import chess
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from flychess.move_proposals import FEATURES, evaluate_features, handmade, shortlist
from flychess.search_labels import position_key
from flychess.value_search import candidates
from label_sibling_pairs import expected, sha
from train_sibling_ranker import SEEDS, cluster_interval

WIDTH = 4
EPOCHS = (3, 8, 16, 32)
BATCH = 64
MINUS_INF = -1e9


def architecture(kind):
    if kind == "linear":
        return nn.Linear(FEATURES,1)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(FEATURES,32),nn.Tanh(),nn.Linear(32,1))
    raise ValueError("unsupported architecture")


def load(path, expected_month):
    header = json.loads(path.with_suffix(".json").read_text())
    if (header["month"] != expected_month or header["dataset_sha256"] != sha(path)
        or not header["unrestricted"] or header["nodes"] != 32768 or header["multipv"] != 3):
        raise ValueError("invalid dataset provenance")
    with gzip.open(path,"rt") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != header["positions"] or any(not r["game"].startswith(expected_month[-2:]+":") for r in rows):
        raise ValueError("invalid row counts or game month")
    return header,rows


def distinct(rows, used):
    result = []
    for r in rows:
        key = position_key(chess.Board(r["fen"]))
        if key not in used:
            result.append(r)
            used.add(key)
    return result


def splits(args):
    h1, j = load(args.january,"2013-01")
    h2, f = load(args.february,"2013-02")
    h3, m = load(args.march,"2013-03")
    meta = [h1,h2,h3]
    if len({h["archive_sha256"] for h in meta}) != len(meta) or len({h["engine_sha256"] for h in meta}) != 1:
        raise ValueError("expected independent archives and one teacher")
    used = set()
    train = distinct(j+f,used)
    val = distinct(m,used)
    return meta, train, val, used


def process(rows):
    result = []
    for row in rows:
        board = chess.Board(row["fen"])
        moves,features,mates = evaluate_features(board)
        indices = {move.uci():i for i,move in enumerate(moves)}
        lab = row["candidates"]
        teacher = [indices[x["uci"]] for x in lab]
        if len(set(teacher)) != 3:
            raise ValueError("duplicate teacher move")
        base = [indices[m.uci()] for m in candidates(board,WIDTH)[:WIDTH]]
        hand = [indices[m.uci()] for m in shortlist(moves,mates,list(map(handmade,features)),WIDTH)]
        quiet = not (board.is_capture(moves[teacher[0]]) or moves[teacher[0]].promotion
                     or board.gives_check(moves[teacher[0]]))
        # Preserve teacher order even when WDL must saturate or round.
        weights = np.array([.65,.25,.10]) * np.exp(
            (np.array([expected(x) for x in lab])-expected(lab[0]))/.35)
        weights /= weights.sum()
        y = np.zeros(len(moves),np.float32)
        y[teacher] = weights
        result.append({"x":features,"y":y,"mate":mates,"base":base,"hand":hand,
                       "teacher":teacher,"quiet":bool(quiet),"game":row["game"]})
    return result


def tensorize(data):
    width = max(len(row["x"]) for row in data)
    x = torch.zeros((len(data),width,FEATURES))
    y = torch.zeros((len(data),width))
    keep = torch.zeros((len(data),width),dtype=torch.bool)
    mate = torch.zeros_like(keep)
    for i,d in enumerate(data):
        n = len(d["x"])
        x[i,:n] = torch.tensor(d["x"])
        y[i,:n] = torch.from_numpy(d["y"])
        keep[i,:n] = True
        mate[i,:n] = torch.tensor(d["mate"])
    top = torch.tensor([d["teacher"][0] for d in data])
    return x,y,keep,mate,top


def scores(net,x,keep):
    return net(x).squeeze(-1).masked_fill(~keep,MINUS_INF)


def sorted_model(net,x,mask,mate):
    # Original arrays are sorted by UCI ascending, so reverse before stable score sort.
    logits = scores(net,x,mask) + 1000*mate
    return (logits.shape[-1]-1-torch.argsort(logits.flip(-1),dim=-1,descending=True,stable=True))[:,:WIDTH]


def read_model(file,kind):
    model = architecture(kind)
    model.load_state_dict(load_file(str(file)))
    return model.eval()


def fit(args):
    meta, train, val, _ = splits(args)
    a,b = process(train),process(val)
    x,y,mask,_,_ = tensorize(a)
    u,q,valid,vm,teacher = tensorize(b)
    args.output.mkdir(exist_ok=True,parents=True)
    runs = []
    for kind in ("linear","mlp"):
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = architecture(kind)
            opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.05)
            rng = torch.Generator().manual_seed(seed+329)
            best = None
            model_file = args.output/f"{kind}-{seed}.safetensors"
            trace = []
            for epoch in range(1,max(EPOCHS)+1):
                for ix in torch.randperm(len(x),generator=rng).split(BATCH):
                    logp = torch.log_softmax(scores(net,x[ix],mask[ix]),dim=-1)
                    loss = -(logp*y[ix]).sum(-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                if epoch not in EPOCHS:
                    continue
                with torch.inference_mode():
                    picked = sorted_model(net,u,valid,vm)
                    hits = float((picked==teacher[:,None]).any(1).float().mean())
                    nll = -float((torch.log_softmax(scores(net,u,valid),dim=-1)*q).sum(-1).mean())
                trace.append({"epoch":epoch,"recall_at_4":hits,"loss":nll})
                order = (hits,-nll)
                if best is None or order > best:
                    best = order
                    selected = epoch
                    save_file(net.state_dict(),str(model_file))
            runs.append({"architecture":kind,"seed":seed,
                         "parameters":sum(p.numel() for p in net.parameters()),"selected_epoch":selected,
                         "validation":trace,"file":model_file.name,"sha256":sha(model_file)})
    report = {"protocol":"flychess-move-proposal-v1","source":meta,"train_roots":len(a),
              "validation_roots":len(b),"width":WIDTH,"torch":str(torch.__version__),"runs":runs}
    (args.output/"fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


@torch.inference_mode()
def evaluate(args):
    report = json.loads((args.output/"fit.json").read_text())
    meta,_,_,used = splits(args)
    if report["source"] != meta:
        raise ValueError("fit data changed")
    test_meta, rows = load(args.april,"2013-04")
    if test_meta["archive_sha256"] in {m["archive_sha256"] for m in meta} or test_meta["engine_sha256"] != meta[0]["engine_sha256"]:
        raise ValueError("April must be independent and use the same teacher")
    new = distinct(rows,used)
    data = process(new)
    x,_,mask,mates,_ = tensorize(data)
    groups = np.array([d["game"] for d in data])
    quiet = np.array([d["quiet"] for d in data])
    best = np.array([d["teacher"][0] for d in data])
    def pack(ids):
        hit = np.array([label in picks for picks,label in zip(ids,best,strict=True)],dtype=float)
        return {"recall_at_4":float(hit.mean()),"recall_interval":cluster_interval(hit,groups),
                "quiet_recall":float(hit[quiet].mean()),"forcing_recall":float(hit[~quiet].mean()),
                "top1":float(np.mean([p[0]==y for p,y in zip(ids,best,strict=True)])),
                "top3_set_recall":float(np.mean([len(set(p)&set(d["teacher"]))/3
                                               for p,d in zip(ids,data,strict=True)]))},hit
    base,base_hits = pack([d["base"] for d in data])
    hand,hand_hits = pack([d["hand"] for d in data])
    runs = []
    for r in report["runs"]:
        fn = args.output/r["file"]
        if sha(fn) != r["sha256"]:
            raise ValueError("checkpoint changed after March selection")
        m = read_model(fn,r["architecture"])
        summary, hit = pack(sorted_model(m,x,mask,mates).tolist())
        for name,control in (("legacy",base_hits),("handcrafted",hand_hits)):
            delta = hit-control
            summary[f"delta_vs_{name}"] = float(delta.mean())
            summary[f"interval_vs_{name}"] = cluster_interval(delta,groups)
        runs.append({**summary,"architecture":r["architecture"],"seed":r["seed"]})
    result = {"april":test_meta,"held_roots":len(data),"held_games":len(set(groups)),
              "quiet_teacher_moves":int(quiet.sum()),"legacy":base,"handcrafted":hand,
              "models":runs,"bootstrap_unit":"archive game"}
    (args.output/"evaluation.json").write_text(json.dumps(result,indent=2)+"\n")
    (args.output/"arena-roots.json").write_text(json.dumps(new,separators=(",",":"))+"\n")
    print(json.dumps(result),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","evaluate"))
    for arg in ("january","february","march","output"):
        p.add_argument(f"--{arg}",required=True,type=Path)
    p.add_argument("--april",type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.stage=="fit":
        if a.april:
            p.error("do not pass April to fit")
        fit(a)
    elif a.april:
        evaluate(a)
    else:
        p.error("evaluation requires April data")


if __name__ == "__main__":
    main()
