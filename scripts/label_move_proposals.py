#!/usr/bin/env python3
"""Label the full legal root with unrestricted Stockfish 18 MultiPV."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import chess
import chess.engine

from flychess.search_labels import labels_from_pv, position_key
from label_sibling_pairs import expected, sample, sha

NODES = 32768
TOP = 3
MONTHS = {"01": 640, "02": 280, "03": 250, "04": 360}


def label_batch(job):
    executable, batch = job
    results = []
    with chess.engine.SimpleEngine.popen_uci(executable) as sf:
        if sf.id.get("name") != "Stockfish 18":
            raise ValueError("Expected Stockfish 18")
        sf.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})
        for i, game, fen in batch:
            board = chess.Board(fen)
            if board.legal_moves.count() < 5:
                continue
            labels = labels_from_pv(board, sf.analyse(
                board, chess.engine.Limit(nodes=NODES), multipv=TOP, game=object()))
            if len(labels) != TOP:
                raise ValueError("Incomplete teacher top three")
            results.append((i, {"game": game, "fen": fen, "candidates": labels,
                                "root_value": expected(labels[0])}))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--month", choices=MONTHS, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seen = set()
    roots = []
    count = MONTHS[args.month]
    for game_id, fen in sample(args.archive, count, 4, "proposal-2013-"+args.month):
        key = position_key(chess.Board(fen))
        if key not in seen:
            seen.add(key)
            roots.append((len(roots), game_id, fen))
    print(f"{args.month}: labeling {len(roots)} roots",flush=True)
    exe = str(args.engine.resolve())
    slices = [(exe, roots[i:i+40]) for i in range(0,len(roots),40)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, batch in enumerate(pool.map(label_batch,slices),1):
            rows.extend(batch)
            if index % 20 == 0:
                print(f"{args.month}: {index}/{len(slices)} label batches", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(args.output), "wb", mtime=0) as f:
        for _, row in sorted(rows):
            row["game"] = f"{args.month}:{row['game']}"
            f.write((json.dumps(row,sort_keys=True)+"\n").encode())
    metadata = {"month": "2013-"+args.month, "archive_sha256": sha(args.archive),
                "engine_sha256": sha(args.engine), "dataset_sha256": sha(args.output),
                "sampled_roots": len(roots), "positions": len(rows), "sampled_games": count,
                "positions_per_game": 4,"nodes": NODES,"multipv":TOP,"unrestricted":True}
    args.output.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata),flush=True)


if __name__ == "__main__":
    main()
