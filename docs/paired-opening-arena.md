# FlyNet paired-opening baseline

The public FlyNet checkpoint is a supervised move policy. Its reported agreement with Stockfish on held validation positions is not a measurement of playing strength. This run tests the unchanged checkpoint through the released legal-move policy in complete game rollouts.

## Protocol

Use 12 fixed, hand-authored four-ply opening prefixes. For every opening and opponent, play FlyNet as White and Black. The uniform legal opponent and one-ply material heuristic each use a seeded generator reset at the start of each game. The material heuristic detects terminal outcomes on the candidate move, otherwise ranks by material balance after that move; it does not search the reply. Neither baseline calls Stockfish. The neural policy uses ordinary legal-move masking; these games do not measure pre-mask legality.

A game ends on standard automatic outcomes in python-chess (no optional draw claims) or after 240 plies beyond the prefix. A capped game stays unresolved, not a draw. The score interval below gives all unresolved games zero or one point, respectively. It is not a statistical confidence interval.

## Result

| Opponent | Games | Wins | Draws | Losses | Unresolved | Possible score |
|---|---:|---:|---:|---:|---:|---:|
| Uniform legal | 24 | 1 | 10 | 0 | 13 | 25.0–79.2% |
| One-ply material | 24 | 0 | 0 | 18 | 6 | 0.0–25.0% |

Against uniform legal play, nine draws were by fivefold repetition and one by stalemate. All 18 losses against the material heuristic were by checkmate. We verified every game by replaying its PGN and checked all four model-file SHA-256 digests against the Hugging Face release receipt. These are diagnostic results for one checkpoint and a small opening suite, not a general strength or Elo estimate. The opening prefixes were selected by hand, not verified as absent from training.

**Decision:** Keep this as a baseline and reserve new openings for final evaluation. Before scaling the graph, compare the published architecture with a shuffled-graph control and a feed-forward policy using the same data, encoder, and legal mask. Compare both playing results and latency at matched training budgets.

## Reproduce

The [machine-readable manifest](../results/arena/arena.json) records the exact model revision, engine-free opponents, seeds, opening moves, outcome, and artifact hashes. The [PGN archive](../results/arena/games.tar.gz) includes all 48 games. The [Colab notebook](../notebooks/paired_opening_arena.ipynb) fetches the pinned model artifacts and checks their digests before running the Python entry point. This reference benchmark was run on a cloud CPU; the Colab notebook is a portable reproduction entry point, not the source of the reported run.
