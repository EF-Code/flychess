# Stockfish 18 search supervision pilot

The [ladder](stockfish18-ladder.md) finds that a shallow value reranker can win
some games against simple material scoring but still loses every game against
even the constrained Stockfish 18 opponent. Before adding search complexity,
measure whether labels from a stronger evaluator improve the value head.

The exporter records the root score and WDL plus up to five engine-ranked
candidate moves. Scores and WDL are always from the root mover's perspective;
mate remains separate from centipawns. The requested 4,096 nodes are the
MultiPV search budget per position, not a guarantee per candidate.

The included schema pilot contains **288 distinct positions from 48 seeded
synthetic games** and **1,429 legal candidate labels**: 252 training, 18
validation, and 18 test positions. No arena or human games fed this pilot.
Game groups are assigned before splitting, and canonical positions are
deduplicated across all groups, including transpositions. The generated
positions are a sanity check, not a representative chess-strength corpus.
For a training release, add strong-game middlegames, tactical failures from a
separate development suite, and balanced endgames; then audit overlap with
the sealed evaluation suite. WDL from Stockfish is a teacher signal, not
observed win probability in FlyNet games.

```sh
python scripts/generate_stockfish18_labels.py \
  --engine /path/to/stockfish --output runs/sf18-labels
```

[Manifest](../results/search-labels/manifest.json) ·
[Compressed training-format rows](../results/search-labels/positions.jsonl.gz)
