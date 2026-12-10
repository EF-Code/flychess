"""Stockfish search supervision with game-group splits and board deduplication."""
from __future__ import annotations

from collections import Counter
from random import Random

import chess
import chess.engine


def position_key(board: chess.Board) -> str:
    """Deduplicate positions across transpositions, conservatively ignoring clocks."""
    return board.epd(en_passant="legal")


def split_game(seed: int, game_index: int) -> str:
    # Separate RNG from position generation so sampling changes do not reshuffle splits.
    draw = Random(f"flysearch-split-v1:{seed}:{game_index}").random()
    return "test" if draw < .1 else "validation" if draw < .2 else "train"


def labels_from_pv(board: chess.Board, analyses: list[dict]) -> list[dict]:
    """Serialize score, mate, and WDL consistently from the root mover's perspective."""
    seen = set()
    labels = []
    for info in sorted(analyses, key=lambda i: i.get("multipv", 1)):
        pv = info["pv"]
        if not pv or not board.is_legal(pv[0]):
            raise ValueError("invalid teacher move")
        move = pv[0].uci()
        if move in seen:
            raise ValueError("duplicate teacher move")
        seen.add(move)
        score = info["score"].pov(board.turn)
        wdl = info["wdl"].pov(board.turn)
        if sum(wdl) != 1000:
            raise ValueError("expected WDL in permille")
        labels.append({"uci": move, "cp": score.score(), "mate_in": score.mate(),
                       "wdl_permille": [wdl.wins, wdl.draws, wdl.losses],
                       "searched_nodes": info.get("nodes"), "depth": info.get("depth")})
    if not labels:
        raise ValueError("empty teacher analysis")
    return labels


def generate(engine, *, seed: int, games: int, positions: int, nodes: int, multipv: int):
    """Yield sparse teacher rows on held-out synthetic games, not arena PGNs."""
    if min(games, positions, nodes, multipv) < 1:
        raise ValueError("generation settings must be positive")
    seen = set()
    for game_index in range(games):
        token = object()
        rng = Random(f"flysearch-play-v1:{seed}:{game_index}")
        board = chess.Board()
        split = split_game(seed, game_index)
        for _ in range(8):
            if board.is_game_over():
                break
            board.push(rng.choice(sorted(board.legal_moves, key=chess.Move.uci)))
        for _ in range(positions):
            if board.is_game_over():
                break
            info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=token,
                                  multipv=multipv)
            moves = labels_from_pv(board, info)
            key = position_key(board)
            if key not in seen:
                seen.add(key)
                yield {"game": game_index, "split": split, "ply": board.ply(),
                       "board_key": key, "fen": board.fen(en_passant="legal"),
                       "root_value": {k: moves[0][k] for k in ("cp","mate_in","wdl_permille")},
                       "candidates": moves}
            # Play one teacher-considered move, not necessarily its first choice.
            board.push_uci(rng.choice(moves[:3])["uci"])


def verify_rows(rows):
    seen = set()
    seen_games = {}
    splits = Counter()
    labels = 0
    for row in rows:
        if row["board_key"] in seen or row["board_key"] != position_key(chess.Board(row["fen"])):
            raise ValueError("duplicate or inconsistent board key")
        seen.add(row["board_key"])
        if seen_games.setdefault(row["game"], row["split"]) != row["split"]:
            raise ValueError("game spans multiple splits")
        splits[row["split"]] += 1
        labels += len(row["candidates"])
    return {"positions": len(seen), "games": len(seen_games),
            "candidates": labels, "positions_by_split": dict(splits)}
