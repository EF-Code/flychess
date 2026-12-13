#!/usr/bin/env python3
"""Compare unchanged Pawn with and without search on a common FlyChess teacher sample."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from collections import defaultdict
from random import Random

import chess
import numpy as np

from flychess.move_proposals import evaluate_features, handmade, shortlist
from flychess.search_labels import position_key
from flychess.value_search import candidates
from label_move_proposals import NODES, TOP, label_batch
from label_sibling_pairs import sample, sha


def use_pawn_checkout(path):
    """Import the separately installed upstream implementation, without vendoring it."""
    path = path.resolve()
    sys.path.insert(0, str(path))
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Pawn tracked source and weights must match the upstream revision")
    from pawn.engine import Engine, legal_moves
    from pawn.model import load
    from pawn.search import SearchEngine
    return revision, Engine, legal_moves, load, SearchEngine


def bootstrap_delta(a, b, games, repetitions=3000):
    grouped = defaultdict(list)
    for x, y, g in zip(a, b, games, strict=True):
        grouped[g].append(int(x) - int(y))
    clusters = [(sum(v), len(v)) for v in grouped.values()]
    rng = Random("pawn-may-delta-v1")
    samples = []
    for _ in range(repetitions):
        pairs = rng.choices(clusters, k=len(clusters))
        samples.append(sum(x for x, _ in pairs) / sum(n for _, n in pairs))
    return [float(v) for v in np.quantile(samples, [.025, .975])]


def pawn_rank(policy_logits, moves):
    """Follow Pawn's legal-mask behavior, including its promotion vocabulary."""
    return [m for _, m in sorted(moves, key=lambda p: float(policy_logits[p[0]]), reverse=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Lichess standard May 2013 archive")
    parser.add_argument("--pawn", type=Path, required=True, help="clean upstream Pawn checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=48)
    args = parser.parse_args()
    if args.games < 2:
        parser.error("Need at least two source games")
    args.out.mkdir(parents=True, exist_ok=True)
    revision, Engine, pawn_legal, load, SearchEngine = use_pawn_checkout(args.pawn)
    weights = (args.pawn / "weights" / "pawn-1m").resolve()
    model = load(str(weights))
    engine = Engine(model, batch=128)

    roots, seen = [], set()
    for game, fen in sample(args.archive, args.games, 3, "pawn-reference-2013-05-v1"):
        key = position_key(chess.Board(fen))
        if key not in seen:
            seen.add(key)
            roots.append((len(roots), game, fen))
    from concurrent.futures import ProcessPoolExecutor
    # Keep engine configuration identical to the full-legal proposal study.
    with ProcessPoolExecutor(max_workers=4) as pool:
        slices = [(str(args.engine.resolve()), roots[i : i + 24]) for i in range(0, len(roots), 24)]
        labels = [r for batch in pool.map(label_batch, slices) for _, r in batch]
    if not labels:
        raise ValueError("No labeled roots")
    boards = [chess.Board(r["fen"]) for r in labels]
    best = [r["candidates"][0]["uci"] for r in labels]
    groups = [r["game"] for r in labels]
    print(f"{len(labels)} labeled roots across {len(set(groups))} games", flush=True)
    p, _, flips = engine.logits(boards)
    naive, fixed, pawn = [], [], []
    for board, logits, flip in zip(boards, p, flips, strict=True):
        legal, features, mates = evaluate_features(board)
        naive.append(candidates(board, 4))
        fixed.append(shortlist(legal, mates, list(map(handmade, features)), width=4))
        pawn.append(pawn_rank(logits, pawn_legal(board, flip))[:4])

    series = {"legacy": naive, "handcrafted": fixed, "pawn_policy": pawn}
    from time import perf_counter
    timings, searched = {}, {}
    for count in (16, 64):
        search = SearchEngine(model, nodes=count, reuse_tree=False)
        start = perf_counter()
        # Same fixed implementation/checkpoint and evaluation batches at both budgets.
        picks = search.best_moves(boards)
        timings[f"pawn_puct_{count}"] = perf_counter()-start
        assert all(m in b.legal_moves for b,m in zip(boards,picks,strict=True))
        searched[f"pawn_puct_{count}"] = picks
        print(f"finished {count}-node passes", flush=True)
    records = []
    for i, (row, target) in enumerate(zip(labels, best, strict=True)):
        records.append({**row, "choices": {**{k: [m.uci() for m in lists[i]] for k, lists in series.items()},
                                           **{k: m[i].uci() for k, m in searched.items()}}})
    def rate(x):
        return sum(x)/len(x)
    def diff(x,y):
        return {"delta": rate([a-b for a,b in zip(x,y,strict=True)]),
                "paired_game_bootstrap_95": bootstrap_delta(x,y,groups)}
    top4 = {name: [t in [m.uci() for m in row] for t,row in zip(best,lists,strict=True)]
            for name,lists in series.items()}
    heads = {name: [t == row[0].uci() for t,row in zip(best,lists,strict=True)]
             for name,lists in series.items()}
    heads.update({name:[t == move.uci() for t,move in zip(best,moves,strict=True)]
                  for name,moves in searched.items()})
    out = {
        "protocol": "flychess-pawn-reference-2013-05-v1",
        "source_month": "2013-05", "archive_sha256": sha(args.archive),
        "stockfish_18_sha256": sha(args.engine), "stockfish_nodes": NODES, "stockfish_multipv": TOP,
        "pawn_revision": revision, "pawn_weights_sha256": sha(weights.with_suffix(".safetensors")),
        "pawn_config_sha256": sha(weights.with_suffix(".json")),
        "mlx": importlib.metadata.version("mlx"), "numpy": np.__version__,
        "positions": len(boards), "games": len(set(groups)), "requested_games": args.games,
        "search_node_requests": [16, 64], "search_batch_wall_seconds": timings,
        "recall_at_4": {k:rate(x) for k,x in top4.items()},
        "preferred_move_agreement": {k:rate(x) for k,x in heads.items()},
        "recall_gain_pawn_over_legacy":diff(top4["pawn_policy"],top4["legacy"]),
        "recall_gain_pawn_over_handcrafted":diff(top4["pawn_policy"],top4["handcrafted"]),
        "agreement_gain_over_pawn_policy": {k:diff(heads[k],heads["pawn_policy"]) for k in searched},
        "pawn_teacher_underpromotions": sum(bool(t[-1:] in "nbr" and len(t)==5) for t in best),
        "records": records,
    }
    path = args.out / "reference.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k:v for k,v in out.items() if k != "records"},indent=2),flush=True)


if __name__ == "__main__":
    main()
