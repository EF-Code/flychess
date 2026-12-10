#!/usr/bin/env python3
"""Produce a small, auditable Stockfish 18 policy/value supervision dataset."""
import argparse
import gzip
import json
from pathlib import Path

import chess
import chess.engine

from flychess.flynet_training import sha256_file
from flychess.search_labels import generate, verify_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=28187)
    p.add_argument("--games", type=int, default=48)
    p.add_argument("--positions", type=int, default=6, help="Maximum labeled positions per game")
    p.add_argument("--nodes", type=int, default=4096)
    p.add_argument("--multipv", type=int, default=5, choices=range(1, 17))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with chess.engine.SimpleEngine.popen_uci(str(a.engine.resolve()), timeout=20) as engine:
        engine_id = dict(engine.id)
        if engine_id.get("name") != "Stockfish 18":
            p.error(f"expected Stockfish 18, got {engine_id}")
        engine.configure({"Threads":1, "Hash":16, "UCI_ShowWDL":True})
        rows = list(generate(engine, seed=a.seed, games=a.games, positions=a.positions,
                             nodes=a.nodes, multipv=a.multipv))
    meta = {"protocol":"flynet-stockfish18-search-labels-v1", "engine":engine_id,
            "engine_sha256":sha256_file(a.engine), "chess":chess.__version__, "seed":a.seed,
            "games_requested":a.games,"positions_per_game":a.positions,"nodes_requested":a.nodes,
            "multipv":a.multipv,"provenance":"seeded synthetic games; no match PGNs or human games",
            "score_perspective":"side to move at root","threads":1,"hash_mb":16,"show_wdl":True,
            **verify_rows(rows)}
    out = a.output/"positions.jsonl.gz"
    with gzip.GzipFile(filename=str(out), mode="wb", mtime=0) as f:
        for row in rows:
            f.write((json.dumps(row, sort_keys=True, allow_nan=False)+"\n").encode())
    meta["positions_sha256"] = sha256_file(out)
    (a.output/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
