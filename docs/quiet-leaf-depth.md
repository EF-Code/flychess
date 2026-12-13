# Does another ply improve quiet-move selection?

The [May intervention](quiet-candidate-audit.md) showed that the existing
two-ply selector used few of the missing quiet moves even when they were
added to its root shortlist. This study checks horizon and leaf evaluation
separately on a new archive month. It does not change the engine default.

## Protocol

- Sample one position per qualifying game from the first 72 eligible games
  in the [June 2013 Lichess archive](https://database.lichess.org/).
  Reject duplicates within June and against the archived May roots using
  the existing position key, and require at least five legal moves.
- Find the reference move with unrestricted Stockfish 18 at 32,768 nodes.
  Keep roots where this move is quiet (no check, capture or promotion).
  For each frozen checkpoint where the move is missing from the learned
  top four, replace the lowest unprotected root slot with it. Preserve the
  same four moves and their tie order across all arms.
- Compare two, three and four plies using the same learned leaf weights,
  four-way interior move ordering and terminal handling. An additional
  material-only two-ply arm controls for the learned leaf. The replay
  checks that the two-ply learned choice matches the existing selector on
  every trial. The additional plies receive more computation.
- Score each candidate independently with a single restricted Stockfish
  root move and a 65,536-node limit per move. Use one thread, 16 MB hash,
  reset the engine for every search, and keep the last exact completed
  PV score, not an interrupted aspiration bound. Scores are from the
  mover's perspective. No opening history is restored from the FEN.
- Regret is the difference between the highest teacher score on the fixed
  slate and the score of the picked move. The finite-score metrics omit
  any slate with a mate score. Pair rankings require a teacher gap of
  at least 25 cp; model score differences below 1e-7 count as ties.

## Results

69 distinct usable positions included 51 quiet reference moves. The
intervention was applicable in 48 seed-position trials across 25 separate
games; 46 slates had finite scores for all moves. These are paired and
the two seeds are not independent replicates.

| Evaluator and depth | Highest teacher score | Within 25 cp | Mean regret | Median regret | Decisive pairs ordered correctly |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned, 2 plies | 9/46 | 13/46 | 105.2 cp | 49.5 cp | 107/217 |
| Learned, 3 plies | 16/46 | 20/46 | 86.1 cp | 36.0 cp | 123/217 |
| Learned, 4 plies | 8/46 | 14/46 | 86.2 cp | 50.0 cp | 119/217 |
| Material only, 2 plies | 4/46 | 6/46 | 138.1 cp | 70.0 cp | 54/217 |

An exploratory 5,000-resample archive-game bootstrap for three versus
two learned plies gives a within-25-cp difference of +15.2 percentage
points (95% interval −8.9 to +39.6). For mean regret reduction, the point
estimate is 19.1 cp (interval −26.8 to +71.2). Both seeds from a given
game stay together in each draw. Material tied 112 of 217 decisive
teacher pairs; the learned two-ply arm tied none.

The learned leaf beats material here, and holding it fixed while adding a
ply can change which quiet alternatives survive. But the depth gain is
not monotonic, the sample is small, and 65,536-node scores are a teacher
signal, not ground truth. Tests at equal clock time and a fresh archive
month are needed before any default change. A practical next comparison
is a modest quiet-move extension or a material-plus-tactical stabilization
step at the leaf, with the same root list and a fixed latency budget.
This study is not a game-strength or equal-compute result.

[Summary and checksums](../results/leaf-depth/summary.json) ·
[Root records and exact labels](../results/leaf-depth/roots.jsonl)

## Reproduce

Use the checkpoint bundle from the [fixed-weight pilot](fixed-weight-puct-pilot.md)
and the [Stockfish 18 AVX2 release binary](https://github.com/official-stockfish/Stockfish/releases/tag/sf_18).
The executable digest matches the May teacher.

```sh
pip install -e . numpy safetensors zstandard
OPENBLAS_NUM_THREADS=1 python scripts/audit_leaf_depth.py \
  --archive /path/to/lichess_db_standard_rated_2013-06.pgn.zst \
  --weights /path/to/extracted/checkpoints \
  --engine /path/to/stockfish-ubuntu-x86-64-avx2 \
  --out /tmp/flychess-leaf-depth
```

Each `sf` value in the JSONL records centipawns, signed mate distance,
depth of the last exact PV, and final reported node count, in that
order. The two score formats are mutually exclusive.
