#!/usr/bin/env python3
"""Fine-tune a frozen-reference value model on within-position move rankings."""
from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path

import chess
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from flychess.search_labels import position_key
from flychess.value_search import candidates
from label_sibling_pairs import expected, inventory, sha
from run_lichess_value_study import ValueModel, encode, material_base

SCALE = .125
SEEDS = (1701, 2083)
STEP_MENU = (128, 384, 768)
BOOTSTRAPS = 5000


def load_month(path):
    manifest = json.loads(path.with_suffix(".json").read_text())
    if manifest["dataset_sha256"] != sha(path):
        raise ValueError(f"dataset checksum mismatch: {path.name}")
    with gzip.open(path, "rt") as f:
        return manifest, [json.loads(line) for line in f]


def children(row):
    root = chess.Board(row["fen"])
    boards = []
    for action in row["pair"]:
        b = root.copy(stack=False)
        b.push_uci(action["uci"])
        boards.append(b)
    if boards[0] == boards[1] or inventory(boards[0]) != inventory(boards[1]):
        raise ValueError("not a distinct, equal-inventory sibling pair")
    return boards


def keys_for(row):
    return {position_key(chess.Board(row["fen"]))} | (
        {position_key(b) for b in children(row)} if row["pair"] else set()
    )


def clean(rows, blocked):
    known = set(blocked)
    out = []
    for r in rows:
        keys = keys_for(r)
        if keys.isdisjoint(known):
            out.append(r)
            known.update(keys)
    return out


def tensors(rows):
    pairs = [r for r in rows if r["pair"]]
    if not pairs:
        raise ValueError("no labeled pairs")
    x = encode([b for r in pairs for b in children(r)]).reshape(len(pairs), 2, -1)
    g = np.array([r["game"] for r in pairs])
    gap = torch.tensor([expected(r["pair"][0])-expected(r["pair"][1]) for r in pairs],
                       dtype=torch.float32)
    return x, g, gap


def margin(model, xs):
    raw = model.net(xs).squeeze(-1)
    # After a root move the opponent is to play. Prefer the smaller child value.
    return raw[:, 1]-raw[:, 0], raw


def tie_score(m):
    return ((m > 0).astype(float) + .5 * (m == 0))


def init(path):
    model = ValueModel(True)
    model.load_state_dict(load_file(str(path)))
    return model.eval()


def sha_model(path):
    return {"file": path.name, "sha256": sha(path)}


def paths(args, seed):
    return args.baseline / f"{seed}-human_residual.safetensors", args.output / f"{seed}-rank.safetensors"


def split(args):
    tr_meta, train_raw = load_month(args.train)
    va_meta, val_raw = load_month(args.validation)
    if (tr_meta["month"], va_meta["month"]) != ("2013-01", "2013-02"):
        raise ValueError("expected January development data and February validation")
    train = clean(train_raw, set())
    val = clean(val_raw, set().union(*(keys_for(r) for r in train_raw)))
    return tr_meta, va_meta, train_raw, val_raw, train, val


def fit(args):
    tr_meta, va_meta, _, _, train, val = split(args)
    tx, tg, gap = tensors(train)
    vx, vg, vgap = tensors(val)
    # Soft targets distinguish near-equal siblings from decisive differences.
    target = torch.sigmoid(gap / .20)
    vtarget = torch.sigmoid(vgap / .20)
    args.output.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in SEEDS:
        baseline_path, out = paths(args, seed)
        base = init(baseline_path)
        model = deepcopy(base).train()
        with torch.no_grad():
            _, anchor = margin(base, tx)
        order = torch.randint(len(tx), (STEP_MENU[-1],64),
                              generator=torch.Generator().manual_seed(seed+7223))
        opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        best = float("inf")
        history = []
        for step, ix in enumerate(order, start=1):
            pred, raw = margin(model, tx[ix])
            loss = binary_cross_entropy_with_logits(pred, target[ix])
            # Preserve absolute value calibration for leaf evaluation.
            loss = loss + .05 * (raw - anchor[ix]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step not in STEP_MENU:
                continue
            with torch.no_grad():
                mv, _ = margin(model, vx)
                metric = float(binary_cross_entropy_with_logits(mv, vtarget))
            history.append({"step": step, "validation_loss": metric,
                            "validation_accuracy": float(tie_score(mv.numpy()).mean())})
            if metric < best:
                best = metric
                selected = step
                save_file(model.state_dict(), str(out))
        runs.append({"seed": seed, "selected_step": selected, "checkpoints": history,
                     "baseline": sha_model(baseline_path), "weights": sha_model(out)})
    data = {"protocol": "flychess-sibling-rank-v1", "torch": str(torch.__version__),
            "residual_scale": SCALE, "train": tr_meta, "validation": va_meta,
            "train_pairs": len(tx), "validation_pairs": len(vx),
            "train_games_with_pairs": len(set(tg)), "validation_games_with_pairs": len(set(vg)),
            "runs": runs}
    (args.output / "fit.json").write_text(json.dumps(data, indent=2)+"\n")
    print(json.dumps(data), flush=True)


def cluster_interval(points, groups, seed=41871):
    _, inverse = np.unique(groups, return_inverse=True)
    numer = np.bincount(inverse, weights=points)
    denom = np.bincount(inverse)
    indices = np.random.default_rng(seed).integers(len(numer), size=(BOOTSTRAPS,len(numer)))
    samples = numer[indices].sum(1) / denom[indices].sum(1)
    return np.quantile(samples, [.025,.975]).tolist()


def legacy_exclusions(archive):
    """All positions reached in the frozen evaluator's first 640 qualifying January games."""
    from label_lichess_positions import eligible
    import io
    import chess.pgn
    import zstandard
    out = set()
    games = 0
    with archive.open("rb") as raw, io.TextIOWrapper(
        zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8"
    ) as pgn:
        while (game := chess.pgn.read_game(pgn)) is not None:
            moves = list(game.mainline_moves())
            if game.errors or not eligible(game.headers, 1700) or len(moves) < 36:
                continue
            games += 1
            board = game.board()
            for move in moves:
                board.push(move)
                out.add(position_key(board))
            if games == 640:
                return out
    raise ValueError("insufficient games to reconstruct frozen-checkpoint exclusions")


@torch.inference_mode()
def evaluate(args):
    tr, va, train_raw, val_raw, _, _ = split(args)
    fitted = json.loads((args.output / "fit.json").read_text())
    if (fitted["train"], fitted["validation"]) != (tr, va):
        raise ValueError("development data changed since fitting")
    meta, raw = load_month(args.test)
    if meta["month"] != "2013-03" or meta["archive_sha256"] in {tr["archive_sha256"], va["archive_sha256"]}:
        raise ValueError("test must use a distinct March archive")
    if sha(args.legacy_archive) != tr["archive_sha256"]:
        raise ValueError("expected the January archive for legacy exclusions")
    blocked = legacy_exclusions(args.legacy_archive)
    blocked.update(set().union(*(keys_for(r) for r in train_raw + val_raw)))
    test = clean(raw, blocked)
    tx, game, gap = tensors(test)
    if not torch.equal(material_base(tx[:,0]), material_base(tx[:,1])):
        raise AssertionError("material control must tie on every retained pair")
    runs = []
    for seed, fit_row in zip(SEEDS, fitted["runs"], strict=True):
        base_path, ranked_path = paths(args, seed)
        if fit_row["seed"] != seed or sha_model(base_path) != fit_row["baseline"] or sha_model(ranked_path) != fit_row["weights"]:
            raise ValueError("checkpoint changed since fitting")
        base, new = init(base_path), init(ranked_path)
        b_margin, b_raw = margin(base, tx)
        n_margin, n_raw = margin(new, tx)
        b, n = tie_score(b_margin.numpy()), tie_score(n_margin.numpy())
        shift = {"delta_vs_material": n-.5, "delta_vs_calibrated": n-b}
        y = -torch.tensor([[expected(action) for action in r["pair"]] for r in test if r["pair"]])
        mae = {name: float((torch.tanh(material_base(tx.flatten(0,1)).reshape(y.shape) +
                                      SCALE * raw)-y).abs().mean())
               for name, raw in (("material", torch.zeros_like(b_raw)),("calibrated", b_raw),("ranked", n_raw))}
        runs.append({"seed": seed,
                     "accuracy": {"material": .5, "calibrated": float(b.mean()), "ranked": float(n.mean())},
                     "intervals": {k: cluster_interval(p, game) for k,p in
                                   {"calibrated": b,"ranked": n,**shift}.items()},
                     "deltas": {k: float(p.mean()) for k,p in shift.items()},
                     "child_wdl_mae": mae})
    # This includes no user identifiers or original PGN headers.
    (args.output/"test-roots.json").write_text(json.dumps(test, separators=(",",":"))+"\n")
    availability = {"both": 0, "teacher_better_only": 0, "other_only": 0, "neither": 0}
    for r in test:
        if r["pair"] is None:
            continue
        board = chess.Board(r["fen"])
        shortlist = {m.uci() for m in candidates(board,4)}
        key = {(True,True): "both", (True,False): "teacher_better_only",
               (False,True): "other_only", (False,False): "neither"}
        availability[key[tuple(m["uci"] in shortlist for m in r["pair"])]] += 1
    record = {"test_manifest": meta, "width_four_pair_availability": availability, "test_roots_after_dedup": len(test),
              "test_pairs": len(tx), "test_games_with_pairs": len(set(game)),
              "bootstrap": {"unit": "archive game", "replicates": BOOTSTRAPS}, "runs": runs}
    (args.output/"ranking.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit","evaluate"))
    for option in ("train","validation","baseline","output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--test", type=Path)
    p.add_argument("--legacy-archive", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.command == "fit":
        if args.test is not None or args.legacy_archive is not None:
            p.error("fit must not receive the test archive or labels")
        fit(args)
    elif args.test and args.legacy_archive:
        evaluate(args)
    else:
        p.error("evaluate requires --test and --legacy-archive")


if __name__ == "__main__":
    main()
