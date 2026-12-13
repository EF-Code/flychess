"""Bounded policy/value tree search; values are always side to move."""
from dataclasses import dataclass, field
import math


@dataclass
class Node:
    prior: float = 1.
    visits: int = 0
    total: float = 0.
    children: dict = field(default_factory=dict)
    terminal: float | None = None

    @property
    def mean(self):
        return self.total / self.visits if self.visits else 0.


def choose_puct(board, prior_logits, evaluate, *, nodes=16, exploration=1.25):
    """Return (move, expanded positions); never change the caller's board."""
    if nodes < 2 or exploration <= 0:
        raise ValueError("expected at least two nodes and positive exploration")
    root = Node()
    expanded = 0
    for _ in range(nodes):
        position = board.copy()
        current = root
        path = [root]
        while current.children:
            factor = exploration * math.sqrt(max(1, current.visits))
            move, current = max(current.children.items(),
                                key=lambda pair: (-pair[1].mean +
                                                  factor * pair[1].prior / (1 + pair[1].visits),
                                                  pair[0].uci()))
            position.push(move)
            path.append(current)
        if current.terminal is None:
            outcome = position.outcome(claim_draw=False)
            if outcome is not None:
                current.terminal = (0. if outcome.winner is None else
                                    1. if outcome.winner == position.turn else -1.)
        if current.terminal is not None:
            value = current.terminal
        else:
            logits = prior_logits(position)
            if set(logits) != set(position.legal_moves) or not all(math.isfinite(v) for v in logits.values()):
                raise ValueError("the prior must score every legal move exactly once")
            maximum = max(logits.values())
            unnormalized = {m: math.exp(v-maximum) for m,v in logits.items()}
            total = sum(unnormalized.values())
            current.children = {m:Node(prior=w/total) for m,w in unnormalized.items()}
            value = evaluate(position)
            if not math.isfinite(value) or not -1 <= value <= 1:
                raise ValueError("invalid side-to-move value")
            expanded += 1
        for node in reversed(path):
            node.visits += 1
            node.total += value
            value = -value
    if not root.children:
        raise ValueError("cannot search a terminal board")
    move = max(root.children, key=lambda m:(root.children[m].visits,-root.children[m].mean,
                                           root.children[m].prior,m.uci()))
    return move, expanded
