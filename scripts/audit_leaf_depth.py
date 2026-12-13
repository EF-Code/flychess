#!/usr/bin/env python3
"""Freeze root moves and compare search horizon and a material-only evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import json
from pathlib import Path

import chess
import chess.engine
import numpy as np

from flychess.move_proposals import shortlist
from flychess.value_search import candidates, choose_two_ply
from label_sibling_pairs import sample, sha
from run_puct_pilot import learned, ranked, weights

SEEDS = (1701, 2083)
DEPTHS = (2, 3, 4)
WIDTH = 4
PROBE = 32768
NODES = 65536
GAP = 25


def material(boards):
    points = [(p, v) for p, v in enumerate((1, 3.2, 3.3, 5, 9), 1)]
    return [float(np.tanh(sum(v * (len(b.pieces(p, b.turn)) -
                                  len(b.pieces(p, not b.turn)))
                             for p, v in points) / 4)) for b in boards]


def utilities(board, moves, depth, evaluate):
    root = board.turn
    leaves = []

    def build(b, n):
        outcome = b.outcome(claim_draw=False)
        if outcome is not None:
            return 0. if outcome.winner is None else (2. if outcome.winner == root else -2.)
        if n == 0:
            i = len(leaves)
            leaves.append(b)
            return (i, 1 if b.turn == root else -1)
        branches = []
        for m in candidates(b, WIDTH):
            child = b.copy()
            child.push(m)
            branches.append(build(child, n - 1))
        return branches

    forest = []
    for m in moves:
        child = board.copy()
        child.push(m)
        forest.append(build(child, depth - 1))
    estimates = evaluate(leaves) if leaves else []
    if len(estimates) != len(leaves) or not np.all(np.isfinite(estimates)):
        raise ValueError("invalid leaf estimates")

    def reduce(node, maximize):
        if isinstance(node, float):
            return node
        if isinstance(node, tuple):
            i, sign = node
            return sign * float(estimates[i])
        return (max if maximize else min)(reduce(x, not maximize) for x in node)

    return [reduce(tree, False) for tree in forest]


def is_quiet(board, move):
    return not (board.is_capture(move) or board.gives_check(move) or move.promotion)


def worker(job):
    exe, checkpoint_dir, roots = job
    models = {s: weights(checkpoint_dir, s) for s in SEEDS}
    with chess.engine.SimpleEngine.popen_uci(str(exe)) as teacher:
        if teacher.id["name"] != "Stockfish 18":
            raise ValueError(teacher.id)
        teacher.configure({"Threads": 1, "Hash": 16})
        for game, fen in roots:
            board = chess.Board(fen)
            label = teacher.analyse(board, chess.engine.Limit(nodes=PROBE), game=object())
            target = label["pv"][0]
            if not is_quiet(board, target):
                continue
            slates = {}
            for seed, (p, v) in models.items():
                legal, mates, logits = ranked(board, p)
                moves = shortlist(legal, mates, logits, WIDTH)
                if target in moves:
                    continue
                protected = {m for m, mate in zip(legal, mates, strict=True) if mate}
                j = next((i for i in range(WIDTH - 1, -1, -1) if moves[i] not in protected), None)
                if j is None:
                    continue
                moves[j] = target
                evaluator = lambda positions: learned(positions, v)
                scores = {f"learned_{n}": utilities(board, moves, n, evaluator) for n in DEPTHS}
                scores["material_2"] = utilities(board, moves, 2, material)
                baseline = choose_two_ply(board, evaluator, width=WIDTH, root_moves=moves)
                if moves[int(np.argmax(scores["learned_2"]))] != baseline:
                    raise ValueError("two-ply replay differs from production selector")
                slates[seed] = (moves, scores)
            sf = {}
            for move in sorted({m for moves, _ in slates.values() for m in moves}, key=lambda m: m.uci()):
                info = None
                observed_nodes = 0
                with teacher.analysis(board, chess.engine.Limit(nodes=NODES),
                                      root_moves=[move], game=object()) as analysis:
                    for event in analysis:
                        observed_nodes = max(observed_nodes, event.get("nodes", 0))
                        if (event.get("pv") and event["pv"][0] == move and event.get("score") is not None
                                and not event.get("lowerbound") and not event.get("upperbound")):
                            info = event
                if info is None:
                    raise ValueError(f"no completed exact PV on {fen}: {move.uci()}")
                score = info["score"].pov(board.turn)
                sf[move] = [score.score(), score.mate(), info["depth"], observed_nodes]
            yield {"game": game, "fen": fen, "quiet_target": target.uci(),
                   "sf": {m.uci(): z for m, z in sf.items()},
                   "slates": {s: {"moves": [m.uci() for m in moves], "value": scores}
                              for s, (moves, scores) in slates.items()}}


def batch(job):
    return list(worker(job))


def summarize(records):
    trials = [(r, s) for r in records for s in r["slates"].values()]
    groups = {}
    for arm in ("learned_2", "learned_3", "learned_4", "material_2"):
        regrets = []
        best = within = pairs = concordant = tied = target_picks = 0
        for row, slate in trials:
            teacher = [row["sf"][m][0] for m in slate["moves"]]
            scores = slate["value"][arm]
            pick = int(np.argmax(scores))
            target_picks += slate["moves"][pick] == row["quiet_target"]
            if any(x is None for x in teacher):
                continue
            regret = max(teacher) - teacher[pick]
            regrets.append(regret)
            best += regret == 0
            within += regret <= GAP
            for i, j in combinations(range(len(teacher)), 2):
                gap = teacher[i] - teacher[j]
                if abs(gap) < GAP:
                    continue
                pairs += 1
                delta = scores[i] - scores[j]
                tied += abs(delta) < 1e-7
                concordant += abs(delta) >= 1e-7 and gap * delta > 0
        groups[arm] = dict(cp_trials=len(regrets), best=best, within_25cp=within,
                           regret_mean_cp=float(np.mean(regrets)), regret_median_cp=float(np.median(regrets)),
                           target_picks=target_picks, decisive_pairs=pairs, concordant_pairs=concordant,
                           model_ties=tied)
    return {"quiet_roots": len(records), "trial_roots": sum(bool(r["slates"]) for r in records),
            "trials": len(trials), "arms": groups}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "weights", "engine", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--games", type=int, default=72)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    may_csv = Path(__file__).resolve().parents[1] / "results/pawn-reference/positions.csv"
    from flychess.search_labels import position_key
    with may_csv.open() as stream:
        seen = {position_key(chess.Board(r["fen"])) for r in csv.DictReader(stream)}
    roots = []
    for game, fen in sample(args.archive, args.games, 1, "leaf-depth-june-v1"):
        b = chess.Board(fen)
        key = position_key(b)
        if key not in seen and b.legal_moves.count() >= 5:
            seen.add(key)
            roots.append((game, fen))
    with ProcessPoolExecutor(args.workers) as pool:
        batches = pool.map(batch, [(args.engine, args.weights, roots[i::args.workers])
                                   for i in range(args.workers)])
        records = sorted((r for chunk in batches for r in chunk), key=lambda r: r["game"])
    args.out.mkdir(parents=True, exist_ok=True)
    rows = args.out / "roots.jsonl"
    rows.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
    report = dict(archive=args.archive.name, archive_sha256=sha(args.archive), engine_sha256=sha(args.engine),
                  source_games=args.games, root_candidates=len(roots), probe_nodes=PROBE, per_move_nodes=NODES,
                  minimum_pair_gap_cp=GAP, rows_sha256=sha(rows),
                  checkpoints={p.name: sha(p) for p in args.weights.glob("*.safetensors")
                               if p.name.startswith("mlp-") or "human_residual" in p.name},
                  **summarize(records))
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
