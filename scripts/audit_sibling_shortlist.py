#!/usr/bin/env python3
"""Audit equal-inventory candidate coverage before and after quiet-slot selection."""
import argparse
from collections import Counter
import json
from pathlib import Path

import chess
import torch

from flychess.value_search import candidates
from run_sibling_arena import fast_encode, quiet_shortlist, set_threads, WIDTH
from train_sibling_ranker import SEEDS, init


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    set_threads()
    rows = [r for r in json.loads((a.models/"test-roots.json").read_text()) if r["pair"]]
    out = {}
    for seed in SEEDS:
        for name, file in (("ranked", a.models/f"{seed}-rank.safetensors"),
                           ("calibrated", a.baseline/f"{seed}-human_residual.safetensors")):
            model = init(file)
            counts = Counter()
            for r in rows:
                b = chess.Board(r["fen"])
                better, worse = [chess.Move.from_uci(m["uci"]) for m in r["pair"]]
                before = candidates(b,WIDTH)
                after = quiet_shortlist(b,lambda states: model.net(fast_encode(states)).squeeze(-1).tolist())
                counts["slot_changes"] += before != after
                counts["both"] += better in after and worse in after
                counts["better_present"] += better in after
                counts["better_added"] += better in after and better not in before
                counts["better_removed"] += better in before and better not in after
            out[f"{seed}-{name}"] = dict(counts)
    a.output.write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
