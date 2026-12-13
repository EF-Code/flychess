#!/usr/bin/env python3
"""Compare bounded FlyChess PUCT and two-ply with identical frozen weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import chess
import chess.pgn
import numpy as np
from safetensors.numpy import load_file

from flychess.move_proposals import evaluate_features, shortlist
from flychess.puct import choose_puct
from flychess.value_search import choose_two_ply

START = 2_000_000_000
INC = 30_000_000
CAP = 180
CACHE = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(where, seed):
    proposal = where / f"mlp-{seed}.safetensors"
    value = where / f"{seed}-human_residual.safetensors"
    expected = dict(reversed(l.split()[:2]) for l in (where/"SHA256SUMS").read_text().splitlines() if l.strip())
    for f in (proposal, value):
        if sha(f) != expected[f.name]:
            raise ValueError(f"checkpoint digest mismatch: {f.name}")
    return load_file(str(proposal)),load_file(str(value))


def encode(boards):
    out = np.zeros((len(boards), 851), dtype=np.float32)
    for i,b in enumerate(boards):
        for s,p in b.piece_map().items():
            out[i,(int(not p.color)*6+p.piece_type-1)*64+s] = 1.
        out[i,768] = 1 if b.turn else -1
        for j,color in enumerate((chess.WHITE,chess.BLACK)):
            out[i,769+2*j] = b.has_kingside_castling_rights(color)
            out[i,770+2*j] = b.has_queenside_castling_rights(color)
            for p in chess.PIECE_TYPES:
                out[i,838+j*6+p] = min(len(b.pieces(p,color)),8)/8
        if b.ep_square is not None:
            out[i,773+b.ep_square] = 1.
        out[i,837] = min(b.halfmove_clock,100)/100
        out[i,838] = min(b.fullmove_number,200)/200
    return out


def learned(boards, params):
    x = encode(boards)
    counts = x[:,:768].reshape(-1,2,6,64).sum(-1)
    base = ((counts[:,0]-counts[:,1])*np.array([1,3.2,3.3,5,9,0],np.float32)).sum(-1)*x[:,768]/4
    z = x @ params["net.0.weight"].T + params["net.0.bias"]
    z = (z-z.mean(-1,keepdims=True))/np.sqrt(z.var(-1,keepdims=True)+1e-5)
    z = np.tanh(z*params["net.1.weight"]+params["net.1.bias"])
    return np.tanh(base + (z @ params["net.3.weight"].T + params["net.3.bias"])[:,0]/8)


def ranked(board, params):
    moves,raw,mates=evaluate_features(board)
    x=np.asarray(raw,dtype=np.float32)
    scores=(np.tanh(x@params["0.weight"].T+params["0.bias"])@params["2.weight"].T+params["2.bias"])[:,0]
    return moves,mates,scores


def pair(job):
    item,seed,path,nodes = job
    if seed not in CACHE:
        CACHE[seed] = weights(path,seed)
    p,v = CACHE[seed]
    matches = []
    for color in (chess.WHITE,chess.BLACK):
        b = chess.Board(item["fen"])
        g = chess.pgn.Game(); g.setup(b)
        g.headers.update(Event="FlyChess fixed checkpoint PUCT pilot", White="PUCT" if color else "two-ply",
                         Black="two-ply" if color else "PUCT", TimeControl="2+0.03")
        node = g
        clocks = {c:START for c in chess.COLORS}
        times = {"puct": [], "two_ply": []}
        expansion = []
        flagged = None

        def logits(board):
            moves,mates,scores = ranked(board,p)
            # Retain mate-in-one priorities, as the two-ply control already does.
            return {m:float(s)+(20 if mate else 0) for m,mate,s in zip(moves,mates,scores,strict=True)}

        for _ in range(CAP):
            if b.is_game_over(claim_draw=False):
                break
            turn = b.turn
            now=perf_counter_ns()
            if turn == color:
                move,n = choose_puct(b,logits,lambda leaf:float(learned([leaf],v)[0]),nodes=nodes)
                expansion.append(n)
                name="puct"
            else:
                moves,mates,scores=ranked(b,p)
                move=choose_two_ply(b,lambda leaves:learned(leaves,v),width=4,
                                    root_moves=shortlist(moves,mates,scores,4))
                name="two_ply"
            elapsed=perf_counter_ns()-now
            times[name].append(elapsed/1e6)
            if elapsed >= clocks[turn]:
                flagged=turn
                break
            if not b.is_legal(move):
                raise RuntimeError("illegal move")
            clocks[turn] += INC-elapsed
            b.push(move)
            node = node.add_variation(move)
        outcome=b.outcome(claim_draw=False)
        if flagged is not None:
            winner = None if b.has_insufficient_material(not flagged) else not flagged
            reason="time_forfeit"
        elif outcome:
            winner,reason=outcome.winner,outcome.termination.name.lower()
        else:
            winner,reason=None,"ply_cap"
        status="unresolved" if reason=="ply_cap" else "draw" if winner is None else "win" if winner==color else "loss"
        g.headers["Result"]="*" if status=="unresolved" else "1/2-1/2" if winner is None else "1-0" if winner else "0-1"
        g.headers["Termination"]=reason
        matches.append({"game":item["game"],"fen":item["fen"],"seed":seed,"puct_color":chess.COLOR_NAMES[color],
                        "result":status,"termination":reason,"flagged":None if flagged is None else
                        "puct" if flagged==color else "two_ply","plies":len(b.move_stack),
                        "mean_puct_expanded":float(np.mean(expansion)) if expansion else 0.,
                        "move_ms":{k:{"median":float(np.median(a)),"p95":float(np.percentile(a,95))} if a else None
                                   for k,a in times.items()},"pgn":str(g)})
    print(item["game"],seed,[g["result"] for g in matches],flush=True)
    return matches


def starts(rows, count):
    ranks = sorted(rows,key=lambda r:hashlib.sha256(("may-puct-v1:"+r["fen"]).encode()).digest())
    seen, selected = set(), []
    for r in ranks:
        if r["game"] in seen:
            continue
        selected.append(r)
        seen.add(r["game"])
        if len(selected)==count:
            return selected
    raise ValueError("not enough independent games")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("weights","roots","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("--starts",type=int,default=4)
    p.add_argument("--nodes",type=int,default=16)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    items=starts(json.loads(a.roots.read_text()),a.starts)
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(i,seed,a.weights,a.nodes) for i in items for seed in (1701,2083)]
    with ProcessPoolExecutor(a.workers) as w:
        games=[g for pair_games in w.map(pair,jobs) for g in pair_games]
    (a.out/"games.pgn").write_text("\n\n".join(g.pop("pgn") for g in games)+"\n")
    (a.out/"run.json").write_text(json.dumps({"source_roots_sha256":sha(a.roots),"starts":items,
        "puct_nodes":a.nodes,"clock_seconds":2,"increment_seconds":.03,"ply_cap":CAP,"games":games,
        "checkpoints":{file.name:sha(file) for file in a.weights.glob("*.safetensors") if "mlp-" in file.name or
                       "human_residual" in file.name}},indent=2)+"\n")


if __name__=="__main__":
    main()
