#!/usr/bin/env python3
"""Run a Flychess game-value checkpoint on a supplied position."""
import argparse
import json
import math
from pathlib import Path

import chess
import torch
from safetensors.torch import load_file

from flychess.value_search import choose_two_ply
from run_lichess_value_study import ValueModel, encode, material_base


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--fen",default=chess.STARTING_FEN)
    p.add_argument("--arch",choices=["dense","material-residual"],default="material-residual")
    p.add_argument("--residual-scale",type=float,default=1.,help="Use 0.125 for the calibrated experiment")
    a=p.parse_args()
    if not math.isfinite(a.residual_scale) or a.residual_scale < 0:
        p.error("residual scale must be finite and nonnegative")
    torch.set_num_threads(1)
    b=chess.Board(a.fen)
    if not b.is_valid() or b.is_game_over():
        p.error("FEN must describe a valid, nonterminal position")
    model=ValueModel(a.arch=="material-residual").eval()
    model.load_state_dict(load_file(str(a.weights)))
    def evaluate(states):
        x=encode(states)
        if not model.residual:
            return model(x).tolist()
        return torch.tanh(material_base(x)+a.residual_scale*model.net(x).squeeze(-1)).tolist()
    root_value=evaluate([b])[0]
    move=choose_two_ply(b,evaluate,width=4)
    print(json.dumps({"move":move.uci(),"san":b.san(move),"side_to_move_value":root_value,
                      "depth_plies":2,"candidate_width":4},allow_nan=False))


if __name__=="__main__":
    main()
