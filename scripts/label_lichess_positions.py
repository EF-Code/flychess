#!/usr/bin/env python3
"""Sample anonymized middlegame/endgame positions from a rated PGN archive."""
from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path
from random import Random

import chess
import chess.engine
import chess.pgn
import zstandard

from flychess.flynet_training import sha256_file
from flychess.search_labels import labels_from_pv, position_key, split_game, verify_rows


def eligible(headers, min_rating):
    if headers.get("SetUp", "0") != "0" or headers.get("Variant", "Standard") != "Standard":
        return False
    try:
        ratings = [int(headers.get(k, "")) for k in ("WhiteElo","BlackElo")]
    except ValueError:
        return False
    return min(ratings) >= min_rating and headers.get("Result") in {"1-0","0-1","1/2-1/2"}


def sample_plies(n, size, rng):
    """Stratify by game phase proxy (ply), allowing incomplete late strata."""
    ends = (18, 42, 68, 94, min(150,n+1))
    pools = [list(range(lo, min(hi,n+1))) for lo,hi in zip(ends,ends[1:]) if lo <= n]
    for pool in pools:
        rng.shuffle(pool)
    answer=[]
    while pools and len(answer)<size:
        for pool in pools:
            if len(answer)<size and pool:
                answer.append(pool.pop())
        pools=[p for p in pools if p]
    return set(answer)


def rows(archive, engine, *, games, per_game, min_rating, seed, nodes):
    seen=set()
    accepted=0
    with archive.open("rb") as raw:
        with io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw),encoding="utf-8") as src:
            for index in range(100_000):
                game=chess.pgn.read_game(src)
                if game is None:
                    break
                if game.errors or not eligible(game.headers,min_rating):
                    continue
                moves=list(game.mainline_moves())
                if len(moves)<36:
                    continue
                accepted+=1
                split=split_game(seed,index)
                pick=sample_plies(len(moves),per_game,Random(f"lichess-ply-v1:{seed}:{index}"))
                board=game.board()
                token=object()
                for move in moves:
                    board.push(move)
                    if board.ply() not in pick or board.is_game_over():
                        continue
                    key=position_key(board)
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates=labels_from_pv(board,engine.analyse(board,chess.engine.Limit(nodes=nodes),
                                                                  multipv=3,game=token))
                    yield {"game":index,"split":split,"ply":board.ply(),"board_key":key,
                           "fen":board.fen(en_passant="legal"),
                           "root_value":{k:candidates[0][k] for k in ("cp","mate_in","wdl_permille")},
                           "candidates":candidates}
                if accepted==games:
                    break
    if accepted!=games:
        raise RuntimeError(f"found only {accepted} qualifying games")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--games",type=int,default=640)
    p.add_argument("--positions",type=int,default=8)
    p.add_argument("--seed",type=int,default=41255)
    p.add_argument("--min-rating",type=int,default=1700)
    p.add_argument("--nodes",type=int,default=4096)
    a=p.parse_args()
    if min(a.games,a.positions,a.min_rating,a.nodes)<1:
        p.error("generation settings must be positive")
    a.output.mkdir(parents=True,exist_ok=True)
    with chess.engine.SimpleEngine.popen_uci(str(a.engine.resolve()),timeout=20) as engine:
        engine_id=dict(engine.id)
        if engine_id.get("name")!="Stockfish 18":
            p.error(f"expected Stockfish 18, got {engine_id}")
        engine.configure({"Threads":1,"Hash":16,"UCI_ShowWDL":True})
        records=list(rows(a.archive,engine,games=a.games,per_game=a.positions,min_rating=a.min_rating,
                          seed=a.seed,nodes=a.nodes))
    meta={"protocol":"flynet-game-derived-labels-v1","archive_sha256":sha256_file(a.archive),
          "engine":engine_id,"engine_sha256":sha256_file(a.engine),"source_min_rating":a.min_rating,
          "seed":a.seed,"max_positions_per_game":a.positions,"nodes_requested":a.nodes,"multipv":3,
          "game_order":"first qualifying archive games","headers_exported":False,**verify_rows(records)}
    out=a.output/"positions.jsonl.gz"
    with gzip.GzipFile(filename=str(out),mode="wb",mtime=0) as f:
        for record in records:
            f.write((json.dumps(record,sort_keys=True,allow_nan=False)+"\n").encode())
    meta["positions_sha256"]=sha256_file(out)
    (a.output/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2),flush=True)


if __name__=="__main__":
    main()
