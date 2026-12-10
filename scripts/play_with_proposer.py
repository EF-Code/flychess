#!/usr/bin/env python3
"""Inspect a full-legal-list shortlist, optionally selecting a move via two-ply search."""
import argparse
import json
from pathlib import Path

import chess
import torch

from run_move_proposal_arena import policy, selector
from train_move_proposer import read_model
from train_sibling_ranker import init


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--arch",choices=("mlp","linear"),default="mlp")
    p.add_argument("--leaf",type=Path)
    p.add_argument("--fen",default=chess.STARTING_FEN)
    a = p.parse_args()
    torch.set_num_threads(1)
    board = chess.Board(a.fen)
    if not board.is_valid() or board.is_game_over(claim_draw=False):
        p.error("FEN must describe a valid, nonterminal position")
    m = read_model(a.weights,a.arch)
    output = {"legal_moves":board.legal_moves.count(),
              "shortlist":[{"uci":c.uci(),"san":board.san(c)} for c in selector(board,"learned",m)]}
    if a.leaf:
        move = policy("learned",init(a.leaf),m)(board)
        output["searched_move"] = {"uci":move.uci(),"san":board.san(move)}
    print(json.dumps(output))


if __name__ == "__main__":
    main()
