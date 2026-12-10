"""Identical bounded two-ply minimax for every value evaluator."""
from __future__ import annotations

import math
from .arena import VALUES


def candidates(board, width):
    """Order all legal moves by cheap captures/promotions/checks; retain any mate in one."""
    if width < 1:
        raise ValueError("width must be positive")
    ranked = []
    for m in board.legal_moves:
        victim = board.piece_type_at(m.to_square)
        capture = 100 if board.is_en_passant(m) else VALUES.get(victim, 0)
        promotion = VALUES.get(m.promotion, 0)
        attacker = VALUES.get(board.piece_type_at(m.from_square), 0)
        check = board.gives_check(m)
        mate = False
        if check:
            board.push(m)
            try:
                mate = board.is_checkmate()
            finally:
                board.pop()
        ranked.append((mate, 8*capture+promotion-(attacker if capture else 0)+25*check, m.uci(), m))
    ranked.sort(reverse=True)
    return [row[-1] for i,row in enumerate(ranked) if i < width or row[0]]


def choose_two_ply(board, evaluate, width=4, *, root_moves=None):
    """Evaluate up to width² nonterminal leaves; maximize the worst reply."""
    root = board.turn
    leaves = []
    records = []
    moves = candidates(board,width) if root_moves is None else list(root_moves)
    if root_moves is not None and (len(set(moves)) != len(moves) or any(not board.is_legal(m) for m in moves)):
        raise ValueError("root moves must be distinct and legal")
    if not moves:
        raise ValueError("cannot search a terminal board")

    def store(row, position):
        outcome = position.outcome(claim_draw=False)
        if outcome is not None:
            row.append((None, 0.0 if outcome.winner is None else (2.0 if outcome.winner==root else -2.0)))
        else:
            row.append((len(leaves), 1.0 if position.turn==root else -1.0))
            leaves.append(position)

    for move in moves:
        child = board.copy()
        child.push(move)
        replies = candidates(child,width) if not child.is_game_over(claim_draw=False) else []
        row = []
        if not replies:
            store(row,child)
        for reply in replies:
            leaf = child.copy()
            leaf.push(reply)
            store(row,leaf)
        records.append(row)
    values = list(evaluate(leaves)) if leaves else []
    if len(values)!=len(leaves) or any(not math.isfinite(x) or abs(x)>1.00001 for x in values):
        raise ValueError("expected one finite bounded value per leaf")
    utilities = [min(v if i is None else v*values[i] for i,v in row) for row in records]
    return moves[max(range(len(moves)),key=utilities.__getitem__)]
