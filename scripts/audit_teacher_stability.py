#!/usr/bin/env python3
"""Relabel fixed equal-material pairs at a larger Stockfish 18 node budget."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

import chess
import chess.engine

from audit_equal_material import find_pairs
from run_lichess_value_study import load, wdl
from flychess.search_labels import labels_from_pv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    rows,_=load(a.fresh)
    excluded={r["board_key"] for f in a.exclude for r in load(f)[0]}
    rows=[r for r in rows if r["board_key"] not in excluded]
    fens={(r["game"],r["ply"]):r["fen"] for r in rows}
    pairs=find_pairs(rows)
    Random(442273).shuffle(pairs)
    used=set()
    out=[]
    with chess.engine.SimpleEngine.popen_uci(str(a.engine.resolve())) as engine:
        if engine.id.get("name")!="Stockfish 18":
            p.error("expected Stockfish 18")
        engine.configure({"Threads":1,"Hash":16,"UCI_ShowWDL":True})
        for game,ply,gap,better,worse,*_ in pairs:
            if game in used:
                continue
            used.add(game)
            board=chess.Board(fens[game,ply])
            moves=[chess.Move.from_uci(better),chess.Move.from_uci(worse)]
            pv=engine.analyse(board,chess.engine.Limit(nodes=32768),multipv=2,
                              root_moves=moves,game=object())
            y={r["uci"]:wdl(r) for r in labels_from_pv(board,pv)}
            d=y[better]-y[worse]
            out.append({"game":game,"ply":ply,"shallow_gap":gap,"deep_gap":d,
                        "outcome":"same" if d>=.02 else "reverse" if d<=-.02 else "near_tie"})
            if len(out)==96:
                break
    meta={"protocol":"flynet-equal-material-teacher-stability-v1","seed":442273,
          "nodes_requested":32768,"multipv":2,"fixed_candidates":True,"near_tie_threshold":.02,
          "pairs":len(out),"outcomes":dict(Counter(x["outcome"] for x in out)),"records":out}
    a.output.write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
