"""Evaluate legal successor positions with the frozen FlyNet value head."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import chess

from .flynet import action_index, encode_flynet_board

Values = Callable[[Sequence[chess.Board]], Sequence[float]]


def rank_children(board: chess.Board, moves: Sequence[chess.Move], evaluate: Values,
                  priors: dict[chess.Move, float]) -> chess.Move:
    """Maximize mover-perspective value, breaking ties using policy logits."""
    if not moves or len(set(moves)) != len(moves):
        raise ValueError("provide distinct legal candidates")
    children = []
    pending = []
    choices = {}
    for move in moves:
        if move not in board.legal_moves:
            raise ValueError(f"illegal candidate {move}")
        child = board.copy()
        child.push(move)
        outcome = child.outcome(claim_draw=False)
        if outcome is None:
            children.append(child)
            pending.append(move)
        else:
            # Terminal wins outrank even saturated neural values; so do terminal
            # losses in the other direction. Draws have zero utility.
            choices[move] = 0.0 if outcome.winner is None else (2.0 if outcome.winner == board.turn else -2.0)
    if children:
        values = list(evaluate(children))
        if len(values) != len(pending):
            raise ValueError("expected one value per nonterminal child")
        for move, value in zip(pending, values):
            if not math.isfinite(value) or abs(value) > 1.00001:
                raise ValueError("FlyNet values must be finite and bounded by one")
            # The model's value is from the side TO MOVE in the child.
            choices[move] = -float(value)
    return max(moves, key=lambda move: (choices[move], priors[move], move.uci()))


class ValueLookahead:
    """Rerank top-k policy moves using batched child value; no engine at inference."""

    def __init__(self, model, top_k: int = 8):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.model = model.eval()
        self.top_k = top_k

    def select_move(self, board: chess.Board) -> chess.Move:
        import torch

        moves = tuple(board.legal_moves)
        if not moves:
            raise ValueError("cannot select a move from a terminal position")
        with torch.inference_mode():
            root = torch.as_tensor([encode_flynet_board(board)], dtype=torch.float32,
                                   device=self.model.device)
            logits = self.model.forward(root).policy_logits[0].cpu()
            priors = {m: float(logits[action_index(m)]) for m in moves}
            ranked = sorted(moves, key=lambda m: (priors[m], m.uci()), reverse=True)
            # Always include mate in one, even when it has a poor network prior.
            # Terminal candidates need no neural value, so the batch stays <= k.
            candidates = ranked[:self.top_k]
            for m in ranked[self.top_k:]:
                board.push(m)
                try:
                    if board.is_checkmate():
                        candidates.append(m)
                finally:
                    board.pop()

            def values(children):
                x = torch.as_tensor([encode_flynet_board(b) for b in children],
                                    dtype=torch.float32, device=self.model.device)
                return self.model.forward(x).value.reshape(-1).cpu().tolist()

            return rank_children(board, candidates, values, priors)
