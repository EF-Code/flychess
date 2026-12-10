#!/usr/bin/env python3
"""Build game-grouped, equal-inventory action pairs using deep Stockfish score differences."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
import gzip
import io
import json
from random import Random

import chess
import chess.engine
import chess.pgn
import zstandard

from flychess.search_labels import labels_from_pv, position_key
from label_lichess_positions import eligible, sample_plies

PROBE_NODES = 4096
LABEL_NODES = 65536
MIN_GAP = .12


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def expected(label):
    win, _, loss = label["wdl_permille"]
    return (win - loss) / 1000


def inventory(board):
    return tuple(len(board.pieces(p, c)) for c in chess.COLORS for p in chess.PIECE_TYPES)


def sample(archive, count, samples, seed):
    """Yield positions in archive order, independent of engine scores."""
    yield_game = 0
    with archive.open("rb") as raw, io.TextIOWrapper(
        zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8"
    ) as pgn:
        index = 0
        while (game := chess.pgn.read_game(pgn)) is not None:
            index += 1
            if game.errors or not eligible(game.headers, 1700):
                continue
            moves = list(game.mainline_moves())
            if len(moves) < 36:
                continue
            yield_game += 1
            selected = sample_plies(len(moves), samples, Random(f"sibling-ply-v1:{seed}:{index}"))
            board = game.board()
            for move in moves:
                board.push(move)
                if board.ply() in selected and not board.is_game_over():
                    yield index, board.fen(en_passant="legal")
            if yield_game == count:
                return
    raise ValueError(f"only {yield_game} eligible archive games")


def select_pair(board, proposals):
    """Choose one pair per root; do not look at deep scores when choosing candidates."""
    options = []
    for label in proposals:
        child = board.copy(stack=False)
        child.push_uci(label["uci"])
        if not child.is_game_over(claim_draw=False):
            options.append((label, child, inventory(child)))
    pairs = [(a, b) for a, b in combinations(options, 2) if a[2] == b[2]]
    if not pairs:
        return None
    return max(pairs, key=lambda pair: abs(expected(pair[0][0]) - expected(pair[1][0])))


def label_batch(job):
    exe, rows = job
    output = []
    with chess.engine.SimpleEngine.popen_uci(exe) as engine:
        if engine.id.get("name") != "Stockfish 18":
            raise ValueError(f"unexpected teacher: {engine.id}")
        engine.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})
        for index, game, fen in rows:
            board = chess.Board(fen)
            shallow = labels_from_pv(board, engine.analyse(
                board, chess.engine.Limit(nodes=PROBE_NODES), multipv=5, game=object()))
            pair = select_pair(board, shallow)
            record = {"game": game, "fen": fen, "root_value": expected(shallow[0]), "pair": None}
            if pair is not None:
                moves = sorted(p[0]["uci"] for p in pair)
                deep = labels_from_pv(board, engine.analyse(
                    board, chess.engine.Limit(nodes=LABEL_NODES), multipv=2,
                    root_moves=[chess.Move.from_uci(m) for m in moves], game=object()))
                if sorted(x["uci"] for x in deep) != moves:
                    raise ValueError("teacher did not score both fixed candidates")
                better, worse = sorted(deep, key=expected, reverse=True)
                gap = expected(better) - expected(worse)
                if gap >= MIN_GAP - 1e-10:
                    record["pair"] = [better, worse]
                record["deep_gap"] = gap
            output.append((index, record))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--month", required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--positions", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.games, args.positions, args.workers) < 1:
        parser.error("counts must be positive")
    seen = set()
    roots = []
    for game, fen in sample(args.archive, args.games, args.positions, args.month):
        key = position_key(chess.Board(fen))
        if key not in seen:
            seen.add(key)
            roots.append((len(roots), game, fen))
    print(f"{args.month}: labeling {len(roots)} roots", flush=True)
    jobs = [(str(args.engine.resolve()), roots[i:i+24]) for i in range(0, len(roots), 24)]
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for batch in workers.map(label_batch, jobs):
            all_rows.extend(batch)
    records = [row for _, row in sorted(all_rows)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename=str(args.output), mode="wb", mtime=0) as out:
        for row in records:
            out.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
    meta = {"month": args.month, "archive_sha256": sha(args.archive), "engine_sha256": sha(args.engine),
            "dataset_sha256": sha(args.output), "games_requested": args.games,
            "positions_per_game": args.positions, "roots": len(records),
            "equal_inventory_candidates": sum("deep_gap" in r for r in records),
            "labeled_pairs": sum(r["pair"] is not None for r in records),
            "proposal_nodes": PROBE_NODES, "proposal_multipv": 5,
            "deep_nodes": LABEL_NODES, "deep_multipv": 2, "minimum_wdl_gap": MIN_GAP}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
