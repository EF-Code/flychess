"""Play reproducible, color-swapped matches without adjudicating ply caps."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter_ns
from typing import Callable

import chess
import chess.pgn

MovePolicy = Callable[[chess.Board], chess.Move]
# Hand-authored opening suite v1: each position is played with both colors.
OPENINGS = (
    ("open", "e2e4 e7e5 g1f3 b8c6"),
    ("sicilian", "e2e4 c7c5 g1f3 d7d6"),
    ("french", "e2e4 e7e6 d2d4 d7d5"),
    ("caro-kann", "e2e4 c7c6 d2d4 d7d5"),
    ("queens-gambit", "d2d4 d7d5 c2c4 e7e6"),
    ("kings-indian", "d2d4 g8f6 c2c4 g7g6"),
    ("english", "c2c4 e7e5 b1c3 g8f6"),
    ("reti", "g1f3 d7d5 c2c4 e7e6"),
    ("scandinavian", "e2e4 d7d5 e4d5 d8d5"),
    ("pirc", "e2e4 d7d6 d2d4 g8f6"),
    ("dutch", "d2d4 f7f5 g2g3 g8f6"),
    ("london", "d2d4 d7d5 c1f4 g8f6"),
)
VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


@dataclass(frozen=True)
class GameResult:
    opening: str
    fly_color: str
    opponent: str
    seed: int
    status: str
    termination: str
    played_plies: int
    fly_moves: int
    fly_min_us: int | None
    fly_p50_us: int | None
    fly_p95_us: int | None
    pgn: str


def random_legal(seed: int) -> MovePolicy:
    rng = Random(seed)
    return lambda board: rng.choice(sorted(board.legal_moves, key=chess.Move.uci))


def material_policy(seed: int) -> MovePolicy:
    """Choose the highest post-move material balance, with seeded ties."""
    rng = Random(seed)

    def move(board: chess.Board) -> chess.Move:
        color = board.turn
        scored = []
        for candidate in sorted(board.legal_moves, key=chess.Move.uci):
            board.push(candidate)
            try:
                final = board.outcome(claim_draw=False)
                if final is None:
                    score = sum(value * (len(board.pieces(piece, color)) -
                                         len(board.pieces(piece, not color)))
                                for piece, value in VALUES.items())
                else:
                    score = 0 if final.winner is None else (100_000 if final.winner == color else -100_000)
                scored.append((score, candidate))
            finally:
                board.pop()
        high = max(score for score, _ in scored)
        return rng.choice([candidate for score, candidate in scored if score == high])
    return move


def percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    seq = sorted(values)
    return seq[round((len(seq) - 1) * fraction)]


def play(opening: tuple[str, str], fly_color: chess.Color, fly: MovePolicy, opponent: MovePolicy, *,
         opponent_name: str, seed: int, max_plies: int, start_fen: str | None = None) -> GameResult:
    if max_plies < 1:
        raise ValueError("max_plies must be positive")
    opening_name, uci = opening
    board = chess.Board() if start_fen is None else chess.Board(start_fen)
    game = chess.pgn.Game()
    if start_fen is not None:
        if not board.is_valid() or board.is_game_over(claim_draw=False):
            raise ValueError("start position must be valid and nonterminal")
        game.setup(board)
    game.headers["Event"] = f"FlyNet paired openings v1: {opening_name}"
    game.headers["White"] = "FlyNet" if fly_color else opponent_name
    game.headers["Black"] = opponent_name if fly_color else "FlyNet"
    node = game
    for token in uci.split():
        move = board.push_uci(token)
        node = node.add_variation(move)
    times = []
    played = 0
    for _ in range(max_plies):
        if board.is_game_over(claim_draw=False):
            break
        fly_turn = board.turn == fly_color
        before = perf_counter_ns()
        selected = (fly if fly_turn else opponent)(board)
        elapsed_us = (perf_counter_ns() - before) // 1000
        if selected not in board.legal_moves:
            raise ValueError(f"illegal move in {opening_name}: {selected}")
        if fly_turn:
            times.append(elapsed_us)
        board.push(selected)
        node = node.add_variation(selected)
        played += 1
    final = board.outcome(claim_draw=False)
    if final is None:
        game.headers["Result"] = "*"
        status, reason = "unresolved", "ply_cap"
    else:
        game.headers["Result"] = final.result()
        status = "draw" if final.winner is None else ("win" if final.winner == fly_color else "loss")
        reason = final.termination.name.lower()
    game.headers["Termination"] = reason
    return GameResult(opening_name, chess.COLOR_NAMES[fly_color], opponent_name, seed, status, reason,
                      played, len(times), min(times) if times else None, percentile(times, .5),
                      percentile(times, .95), str(game))


def counts(results: list[GameResult]) -> dict:
    if not results:
        raise ValueError("at least one result is required")
    counter = Counter(r.status for r in results)
    w, d, l, u = (counter[k] for k in ("win", "draw", "loss", "unresolved"))
    points = w + .5 * d
    return {"games": len(results), "wins": w, "draws": d, "losses": l, "unresolved": u,
            "score_fraction_lower": points / len(results),
            "score_fraction_upper": (points + u) / len(results)}


def artifact(results: list[GameResult], directory: Path) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        row = asdict(r)
        pgn = row.pop("pgn")
        name = f"{r.opponent}-{r.opening}-{r.fly_color}.pgn"
        (directory / name).write_text(pgn + "\n", encoding="utf-8")
        rows.append({**row, "pgn_file": f"games/{name}"})
    return rows
