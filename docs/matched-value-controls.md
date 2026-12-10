# Matched value comparison

The [Stockfish 18 ladder](stockfish18-ladder.md) showed that changing inference
alone did not let the published checkpoint score against constrained Stockfish.
This experiment trains value estimators from searched state outcomes, then
runs each inside exactly the same small search.

## Design

Generate 3,840 unique positions from 480 seeded synthetic games using
Stockfish 18, MultiPV 3 and a 4,096-node request per position. Group by game
and deduplicate by canonical board state. The held-out 336 positions are used
for value error; none are used for fitting. The exact arena starting positions
are excluded from supervised splits as a safeguard. The random opening
prefixes in training are not a representative sample of competitive play.

The target is Stockfish's mover-perspective `(W − L) / 1000` from its WDL
estimate at the root. It is not a game-outcome label. We do not train a policy
head. Across two seeds the three arms use the same encoder, sample order, 384
optimizer updates, batch size 64, and loss. The graph arms have 32,129 trained
parameters, the dense arm 32,491. Wall-clock training time is not matched.

The control swaps same-sign graph edges, preserving signed degrees and the
input/output ports while breaking the original region connectivity. The arena
uses shared width-four, two-ply minimax with terminal rules and fixed move
ordering. No Stockfish calls are made at play time. Each model plays both
colors on six opening prefixes versus one-ply material. The 96-ply cap is
counted as unresolved, not a draw.

## Colab run and CPU reproduction

| Value evaluator | Test MAE ↓ | Wins | Draws | Losses | Unresolved |
|---|---:|---:|---:|---:|---:|
| FlyNet graph | 0.4850 | 1 | 0 | 6 | 17 |
| Rewired graph | 0.4589 | 1 | 0 | 3 | 20 |
| Dense | 0.4561 | 1 | 0 | 3 | 20 |

A constant train-set median scored 0.5334 MAE. Both controls predicted searched
values better than the original graph in both seeds, but neither won more
games and the score intervals are too wide to rank playing strength. Treat the
dense arm as the reference for the next experiment, not as a replacement for
FlyNet. The experiment compares equal update counts and approximately equal
parameter counts, not equal FLOPs. Its two seeds and synthetic corpus do not
establish a general advantage.

Colab trained all six checkpoints on CPU with PyTorch 2.14.1. The independent
cloud CPU run used PyTorch 2.7.1 and reproduced all 72 Colab PGNs byte for
byte; held-out MAE differed by less than 0.000001. Both used the same dataset
hash and seeds, so this confirms reproducibility, not an independent sample.
See [Colab summary](../results/value-controls/colab-summary.json), [CPU run record](../results/value-controls/cloud-cpu.json),
[PGNs](../results/value-controls/cloud-cpu-games.tar.gz), and
[label manifest](../results/value-controls/cloud-cpu-labels.json).

## Next gate

Keep the dense model as the development reference. Before scaling either
architecture, train on a more representative corpus of game-derived middle-
and endgames, include tactical failures from the development arena, and
freeze a new opening suite with a criterion that limits unresolved games.
Test a material-residual evaluator and a search-only material control under
the same move ordering. Do not claim a playing-strength gain from MAE alone.

## Reproduce

Run the [Colab notebook](../notebooks/matched_value_controls.ipynb) on CPU.
It verifies the official Stockfish binary, generates the searched dataset,
trains six checkpoints, and writes the full game records. Use the same teacher
budget, feature encoder, and batch order for additional arms.
