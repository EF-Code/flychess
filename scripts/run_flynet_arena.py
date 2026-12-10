#!/usr/bin/env python3
"""Run the published FlyNet checkpoint against simple chess policies."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import chess
import torch

from flychess.arena import OPENINGS, artifact, counts, material_policy, play, random_legal
from flychess.flynet import FlyNetPolicy
from flychess.flynet_training import load_flynet_model, sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--source-revision", required=True, help="Commit for the released core policy")
    p.add_argument("--model-revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-plies", type=int, default=240)
    p.add_argument("--openings", type=int, choices=range(1, len(OPENINGS)+1), default=len(OPENINGS))
    a = p.parse_args()
    torch.set_num_threads(1)
    filenames = ["flynet.safetensors", "flynet-graph.npz", "flynet-graph.json", "flynet-config.json"]
    weights, graph, metadata, config = (a.model_dir / f for f in filenames)
    model = load_flynet_model(weights, graph, graph_metadata_path=metadata, config_path=config)
    a.output.mkdir(parents=True, exist_ok=True)
    records = []
    aggregates = {}
    for name, factory in (("random", random_legal), ("material", material_policy)):
        matches = []
        for i, opening in enumerate(OPENINGS[:a.openings]):
            seed = 73701 + i
            for color in (chess.WHITE, chess.BLACK):
                policy = FlyNetPolicy(model)
                g = play(opening, color, policy.select_move, factory(seed), opponent_name=name,
                         seed=seed, max_plies=a.max_plies)
                print(name, g.opening, g.fly_color, g.status, g.played_plies, flush=True)
                matches.append(g)
        aggregates[name] = counts(matches)
        records.extend(matches)
    payload = {
        "protocol": "flynet-paired-openings-v1",
        "source_revision": a.source_revision, "model_revision": a.model_revision,
        "artifacts_sha256": {f: sha256_file(a.model_dir / f) for f in filenames},
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "chess": chess.__version__, "device": "cpu", "torch_threads": 1},
        "settings": {"max_plies_after_opening": a.max_plies, "opening_moves": dict(OPENINGS[:a.openings]),
                     "draw_policy": "automatic draws only; no draw claims or cap adjudication"},
        "aggregate": aggregates,
        "games": artifact(records, a.output / "games"),
    }
    (a.output / "arena.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    main()
