#!/usr/bin/env python3
"""Inject a missing teacher move while holding the frozen search constant."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import chess
import numpy as np

from flychess.move_proposals import shortlist
from flychess.value_search import candidates, choose_two_ply
from run_puct_pilot import learned, ranked, sha, weights


def quiet(board, move):
    return not (board.is_capture(move) or board.gives_check(move) or move.promotion)


def tally(trials, measurement):
    """Resample archive games, keeping both checkpoint seeds together."""
    games = defaultdict(list)
    for row in trials:
        games[row["game"]].append(int(measurement(row)))
    total = sum(map(sum, games.values()))
    samples = list(games.values())
    rng = random.Random(67109)
    estimates = []
    for _ in range(5000):
        draw = rng.choices(samples, k=len(samples))
        estimates.append(sum(map(sum, draw)) / sum(map(len, draw)))
    return {"sum": total, "trials": len(trials), "games": len(samples),
            "game_bootstrap_95": np.percentile(estimates, [2.5, 97.5]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("positions", "weights", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    with args.positions.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    seed_models = {s: weights(args.weights, s) for s in (1701, 2083)}
    trials = []
    recall = Counter()
    for row in rows:
        board = chess.Board(row["fen"])
        teacher_moves = [board.parse_uci(s) for s in row["teacher_top3"].split()]
        teacher = teacher_moves[0]
        kind = "quiet" if quiet(board, teacher) else "forcing"
        recall[kind] += 1
        recall[f"pawn_{kind}"] += teacher.uci() in row["pawn_policy"].split()
        for seed, (proposal, value) in seed_models.items():
            moves, mates, scores = ranked(board, proposal)
            ordered = shortlist(moves, mates, scores, len(moves))
            protected = {m for m, mate in zip(moves, mates, strict=True) if mate}
            root = ordered[:4]
            if [m.uci() for m in root] != row[f"fly_mlp_{seed}"].split():
                raise ValueError(f"Frozen shortlist replay mismatch on {row['fen']}")
            recall[f"{seed}_{kind}"] += teacher in root
            if kind != "quiet" or teacher in root:
                continue
            slot = next((i for i in reversed(range(len(root))) if root[i] not in protected), None)
            ordinary = next((m for m in ordered[4:] if m not in teacher_moves and quiet(board, m)), None)
            if slot is None or ordinary is None:
                raise ValueError(f"No paired intervention available on {row['fen']}")
            def with_move(move):
                return root[:slot] + [move] + root[slot+1:]
            def pick(subset, width):
                return choose_two_ply(board, lambda leaves: learned(leaves, value),
                                      width=width, root_moves=subset).uci()
            insert = with_move(teacher)
            placebo = with_move(ordinary)
            trials.append({
                "game": row["game"], "fen": row["fen"], "seed": seed,
                "in_check": board.is_check(), "root": [m.uci() for m in root],
                "removed": root[slot].uci(), "teacher": teacher.uci(), "ordinary": ordinary.uci(),
                "teacher_prior_rank": ordered.index(teacher) + 1,
                "teacher_top3": [m.uci() for m in teacher_moves],
                "untouched_pick": pick(root, 4), "teacher_pick": pick(insert, 4),
                "ordinary_pick": pick(placebo, 4),
                # No position has more than 218 legal replies. No change to leaf or depth.
                "all_replies_untouched_pick": pick(root, 256),
                "all_replies_teacher_pick": pick(insert, 256),
                "all_replies_ordinary_pick": pick(placebo, 256),
            })
    cohorts = {"combined": trials, **{str(s): [r for r in trials if r["seed"] == s] for s in seed_models}}
    summary = {}
    for name, cohort in cohorts.items():
        summary[name] = {
            "teacher_insert_selected": tally(cohort, lambda r: r["teacher_pick"] == r["teacher"]),
            "ordinary_insert_selected": tally(cohort, lambda r: r["ordinary_pick"] == r["ordinary"]),
            "teacher_insert_selected_all_replies": tally(cohort, lambda r: r["all_replies_teacher_pick"] == r["teacher"]),
            "ordinary_insert_selected_all_replies": tally(cohort, lambda r: r["all_replies_ordinary_pick"] == r["ordinary"]),
            "teacher_top3_untouched": tally(cohort, lambda r: r["untouched_pick"] in r["teacher_top3"]),
            "teacher_top3_after_insertion": tally(cohort, lambda r: r["teacher_pick"] in r["teacher_top3"]),
            "teacher_top3_ordinary_control": tally(cohort, lambda r: r["ordinary_pick"] in r["teacher_top3"]),
            "teacher_choice_with_both_reply_widths": sum(r["teacher"] == r["teacher_pick"] == r["all_replies_teacher_pick"] for r in cohort),
            "insert_selection_delta_vs_ordinary": tally(cohort, lambda r:
                int(r["teacher_pick"] == r["teacher"]) - int(r["ordinary_pick"] == r["ordinary"])),
            "top3_delta_vs_untouched": tally(cohort, lambda r:
                int(r["teacher_pick"] in r["teacher_top3"]) - int(r["untouched_pick"] in r["teacher_top3"])),
            "in_check": sum(r["in_check"] for r in cohort),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps({
        "positions_sha256": sha(args.positions), "positions": len(rows),
        "weights_sha256": {name: sha(args.weights / name) for seed in seed_models
                           for name in (f"mlp-{seed}.safetensors", f"{seed}-human_residual.safetensors")},
        "quiet_and_forcing_top_four": dict(recall), "paired": summary,
    }, indent=2) + "\n")
    (args.out / "trials.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in trials))


if __name__ == "__main__":
    main()
