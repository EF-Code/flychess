#!/usr/bin/env python3
"""Compare frozen Flychess evaluators with identical clocks and paired colors."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import chess
import chess.pgn
import numpy as np
import torch

from flychess.arena import GameResult, artifact, counts, percentile
from flychess.flynet import FLYNET_FEATURES
from flychess.value_search import candidates, choose_two_ply
from label_sibling_pairs import inventory, sha
from run_lichess_value_study import arenas, material_base
from train_sibling_ranker import SEEDS, SCALE, cluster_interval, init

WIDTH = 4
START_SECONDS = 2.
INCREMENT_SECONDS = .03
MAX_PLIES = 260
OPENING_SEED = 9185
OPENINGS_PER_PHASE = 12
MODELS = {}


def fast_encode(boards):
    """Same 851 features as the legacy encoder, without 768 square lookups."""
    x = np.zeros((len(boards), FLYNET_FEATURES), dtype=np.float32)
    for i, board in enumerate(boards):
        for sq, piece in board.piece_map().items():
            x[i, (int(not piece.color)*6 + piece.piece_type-1)*64 + sq] = 1.
        x[i, 768] = 1. if board.turn else -1.
        for j, color in enumerate((chess.WHITE, chess.BLACK)):
            x[i, 769+2*j] = board.has_kingside_castling_rights(color)
            x[i, 770+2*j] = board.has_queenside_castling_rights(color)
            for p in chess.PIECE_TYPES:
                x[i, 838+j*6+p] = min(len(board.pieces(p, color)),8) / 8.
        if board.ep_square is not None:
            x[i, 773+board.ep_square] = 1.
        x[i, 837] = min(board.halfmove_clock,100) / 100.
        x[i, 838] = min(board.fullmove_number,200) / 200.
    return torch.from_numpy(x)


def quiet_shortlist(board, score_children):
    """Replace the last quiet slot only if the sibling evaluator prefers another."""
    shortlist = candidates(board, WIDTH)
    # Replace at most one non-tactical slot by a sibling chosen directly by the ranker.
    quiet = [m for m in sorted(board.legal_moves,key=chess.Move.uci)
             if not board.is_capture(m) and not m.promotion and not board.gives_check(m)]
    slots = [i for i,m in enumerate(shortlist) if m in quiet]
    extras = [m for m in quiet if m not in shortlist]
    if slots and extras:
        slot = slots[-1]
        moves = [shortlist[slot], *extras]
        boards = [board.copy(stack=False) for _ in moves]
        for b,m in zip(boards,moves):
            b.push(m)
        if len({inventory(b) for b in boards}) != 1:
            raise ValueError("quiet replacement changed piece inventory")
        scores = score_children(boards)
        shortlist[slot] = moves[min(range(len(moves)),key=scores.__getitem__)]
    return shortlist


def make_policy(model, search):
    @torch.inference_mode()
    def values(boards, raw=False):
        x = fast_encode(boards)
        correction = x.new_zeros(len(x)) if model is None else model.net(x).squeeze(-1)
        return correction.tolist() if raw else torch.tanh(material_base(x) + SCALE * correction).tolist()

    @torch.inference_mode()
    def policy(board):
        if search == "two-ply":
            return choose_two_ply(board, values, width=WIDTH)
        shortlist = quiet_shortlist(board, lambda states: values(states, raw=True))
        return choose_two_ply(board, values, width=WIDTH, root_moves=shortlist)

    return policy


def timed_game(name, fen, color, seed, challenger, rival, opponent, *, now=time.perf_counter_ns,
               candidate_name="sibling-ranker", event="Flychess sibling ranking"):
    board = chess.Board(fen)
    g = chess.pgn.Game()
    g.setup(board)
    g.headers["Event"] = f"{event}: {name}"
    g.headers["White"] = candidate_name if color else opponent
    g.headers["Black"] = opponent if color else candidate_name
    g.headers["TimeControl"] = f"{START_SECONDS:g}+{INCREMENT_SECONDS:g}"
    transition = g
    clocks = {turn: round(START_SECONDS*1e9) for turn in chess.COLORS}
    durations = []
    flagged = None
    played = 0
    for _ in range(MAX_PLIES):
        if board.is_game_over(claim_draw=False):
            break
        turn = board.turn
        move_policy = challenger if turn == color else rival
        start = now()
        move = move_policy(board)
        elapsed = now() - start
        if turn == color:
            durations.append(elapsed // 1000)
        if elapsed >= clocks[turn]:
            flagged = turn
            break
        if not board.is_legal(move):
            raise ValueError(f"illegal move: {move}")
        clocks[turn] += round(INCREMENT_SECONDS*1e9) - elapsed
        board.push(move)
        transition = transition.add_variation(move)
        transition.set_clock(clocks[turn]/1e9)
        played += 1
    if flagged is not None:
        winner = None if board.has_insufficient_material(not flagged) else not flagged
        reason = "time_forfeit"
    elif (outcome := board.outcome(claim_draw=False)) is not None:
        winner, reason = outcome.winner, outcome.termination.name.lower()
    else:
        winner, reason = None, "ply_cap"
    if reason == "ply_cap":
        status = "unresolved"
        g.headers["Result"] = "*"
    else:
        status = "draw" if winner is None else ("win" if winner == color else "loss")
        g.headers["Result"] = "1/2-1/2" if winner is None else ("1-0" if winner else "0-1")
    g.headers["Termination"] = reason
    return GameResult(name, chess.COLOR_NAMES[color], opponent, seed, status, reason, played,
                      len(durations), min(durations,default=None),
                      percentile(durations,.5),percentile(durations,.95),str(g))


def game_pair(job):
    opening, fen, seed, opponent, search, baseline_dir, outdir = job
    challenger_file = outdir/f"{seed}-rank.safetensors"
    opponent_file = baseline_dir/f"{seed}-human_residual.safetensors"
    for path in (challenger_file,opponent_file):
        if path not in MODELS:
            MODELS[path] = init(path)
    a = make_policy(MODELS[challenger_file], search)
    b = make_policy(None if opponent=="material" else MODELS[opponent_file], search)
    return [timed_game(opening,fen,c,seed,a,b,opponent) for c in (chess.WHITE,chess.BLACK)]


def set_threads():
    torch.set_num_threads(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--search", choices=("two-ply","quiet-slot"), default="two-ply")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    set_threads()
    # Rank results must have been written before the arena is started.
    fit = json.loads((args.models/"fit.json").read_text())
    for run in fit["runs"]:
        for where, key in ((args.baseline,"baseline"),(args.models,"weights")):
            if sha(where/run[key]["file"]) != run[key]["sha256"]:
                raise ValueError("weights changed since fitting")
    read = json.loads((args.models/"test-roots.json").read_text())
    starts = list(arenas([{**r,"root_value":{"wdl_permille":[x,0,1000-x]}}
                         for r in read for x in [round(500+500*r["root_value"])]],
                        OPENINGS_PER_PHASE,24,OPENING_SEED))
    jobs = [(opening,fen,seed,opp,args.search,args.baseline,args.models)
            for seed in SEEDS for opp in ("material","calibrated") for opening,fen,_ in starts]
    all_results = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_threads) as pool:
        for i, (job, results) in enumerate(zip(jobs, pool.map(game_pair,jobs), strict=True), start=1):
            all_results.setdefault((job[2],job[3]),[]).extend(results)
            if i % len(starts) == 0:
                print(i,job[2],job[3],counts(all_results[(job[2],job[3])]),flush=True)
    payload = {"search": args.search,"width": WIDTH,"clock_seconds": START_SECONDS,
               "increment_seconds": INCREMENT_SECONDS,"max_plies": MAX_PLIES,"starts": starts,
               "openings_seed": OPENING_SEED,"matches": []}
    for (seed,opponent), result in all_results.items():
        low = np.array([{"win":1.,"draw":.5,"loss":0.,"unresolved":0.}[g.status] for g in result])
        group = [g.opening for g in result]
        match = {"seed": seed,"opponent": opponent,**counts(result),
                 "clock_flags": sum(g.termination=="time_forfeit" for g in result),
                 "lower_score_bootstrap": cluster_interval(low,group),
                 "games_detail": artifact(result,args.output/f"{seed}-{opponent}"/"games")}
        payload["matches"].append(match)
    (args.output/"arena.json").write_text(json.dumps(payload,indent=2)+"\n")


if __name__ == "__main__":
    main()
