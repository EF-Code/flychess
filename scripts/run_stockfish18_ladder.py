#!/usr/bin/env python3
"""Measure FlyNet policies against pinned Stockfish 18 search budgets."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import chess
import chess.engine
import torch

from flychess.arena import artifact, counts, material_policy, play, percentile
from flychess.flynet import FlyNetPolicy
from flychess.flynet_training import load_flynet_model, sha256_file
from flychess.lookahead import ValueLookahead

OPENINGS = (
    ("ruy-lopez", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"),
    ("najdorf", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4"),
    ("french-advance", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5"),
    ("caro-kann-advance", "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5"),
    ("slav", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"),
    ("nimzo-indian", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"),
    ("english-symmetrical", "c2c4 c7c5 b1c3 b8c6 g2g3 g7g6"),
    ("kings-indian-attack", "g1f3 d7d5 g2g3 g8f6 f1g2 c7c5"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nodes", type=int, nargs="+", default=[64, 2048])
    p.add_argument("--max-plies", type=int, default=200)
    a = p.parse_args()
    if any(n < 1 for n in a.nodes) or len(set(a.nodes)) != len(a.nodes):
        p.error("node budgets must be positive and distinct")
    torch.set_num_threads(1)
    files = ("flynet.safetensors", "flynet-graph.npz", "flynet-graph.json", "flynet-config.json")
    weights, graph, metadata, config = (a.model_dir/f for f in files)
    net = load_flynet_model(weights, graph, graph_metadata_path=metadata, config_path=config)
    out = {
        "protocol": "flynet-stockfish18-ladder-v1",
        "engine_sha256": sha256_file(a.engine), "model_revision": a.model_revision,
        "model_artifacts_sha256": {f: sha256_file(a.model_dir/f) for f in files},
        "os": platform.system(), "machine": platform.machine(), "torch": str(torch.__version__),
        "chess": chess.__version__, "opening_moves": dict(OPENINGS),
        "max_plies_after_opening": a.max_plies, "stockfish_threads": 1, "stockfish_hash_mb": 16,
        "stockfish_ponder": False, "stockfish_skill_level": 20, "stockfish_uci_limit_strength": False,
        "torch_threads": 1, "modes": {},
    }
    a.output.mkdir(parents=True, exist_ok=True)
    with chess.engine.SimpleEngine.popen_uci(str(a.engine.resolve()), timeout=20) as engine:
        out["engine_uci_id"] = engine.id
        if engine.id.get("name") != "Stockfish 18":
            p.error(f"expected Stockfish 18, got {engine.id}")
        engine.configure({"Threads":1, "Hash":16, "Skill Level":20, "UCI_LimitStrength":False})
        for mode, factory in (("direct", FlyNetPolicy), ("value_top8", ValueLookahead)):
            modes = {}
            out["modes"][mode] = modes
            for n in [None, *a.nodes]:
                name = "material" if n is None else f"sf18-{n}"
                results = []
                times = []
                engine_times = []
                for i, op in enumerate(OPENINGS):
                    seed = 18731 + i
                    for color in (chess.WHITE, chess.BLACK):
                        player = factory(net)
                        token = object()  # new UCI game: reset history and hash between games
                        if n is None:
                            other = material_policy(seed)
                        else:
                            def other(board):
                                t = perf_counter_ns()
                                reply = engine.play(board, chess.engine.Limit(nodes=n), game=token, ponder=False)
                                engine_times.append((perf_counter_ns()-t)//1000)
                                return reply.move

                        def fly(board):
                            t = perf_counter_ns()
                            reply = player.select_move(board)
                            times.append((perf_counter_ns()-t)//1000)
                            return reply

                        game = play(op, color, fly, other, opponent_name=name, seed=seed,
                                    max_plies=a.max_plies)
                        print(mode, name, game.opening, game.fly_color, game.status, game.played_plies, flush=True)
                        results.append(game)
                modes[name] = {**counts(results),
                               "latency_us": {"fly_p50": percentile(times,.5), "fly_p95": percentile(times,.95),
                                              "sf18_p50": percentile(engine_times,.5), "sf18_p95": percentile(engine_times,.95)},
                               "games": artifact(results, a.output / mode / "games")}
    (a.output/"ladder.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
