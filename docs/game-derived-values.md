# Game-derived value training and an equal-material audit

A model can beat a weak predecessor without adding chess knowledge beyond
piece counting. This experiment checks both claims separately.

## Does human-game supervision help?

We sampled 5,080 distinct middle- and late-game positions from 640 rated
standard games in the [January 2013 Lichess CC0 archive](https://database.lichess.org/).
Both ratings had to be at least 1,700. No player headers were exported.
Stockfish 18 labeled positions at a 4,096-node request with MultiPV 3.
Games stay within a single split, board keys are deduplicated, and all arms
exclude the 525 held January test positions. Every arm uses 3,144 training
positions, 384 updates, batch size 64, and the same 32,491-parameter
dense network. Synthetic training reproduces the previous leading dense arm.
The residual arm adds a signed material score before the final tanh.

The game test starts from 12 held starting positions (six
middlegames and six endgames) selected without candidate outputs, and swaps
colors on every start. All models use identical width-four two-ply search
with no Stockfish at inference. Unfinished games at 160 plies are unresolved.

| Evaluator | January test MAE ↓ | W / D / L / unresolved vs synthetic dense |
|---|---:|---:|
| Synthetic dense | 0.7503 | Reference |
| Human-game dense | 0.7032 | 0 / 13 / 1 / 34 |
| Human-game dense + material prior | 0.5210 | 19 / 6 / 0 / 23 |
| Material-only value | 0.4700 | Separate control below |

The full residual candidate decisively improved the observed resolved games
and lowered held-out error versus the old model. The unresolved results still
leave a possible score from 45.8% to 93.8%; these are outcome bounds, not
confidence intervals. Also, the simple material-only evaluator has lower
error than the full learned residual. This prevents attributing the match
improvement to the learned component.

## Does the model see beyond the inventory?

From **1,897 distinct positions in 240 new February games** (no exact board
overlap with either January or synthetic corpus), find the teacher's
widest-scoring pair of candidate moves that leads to identical counts of
every piece type for both colors. Exclude terminal children and require at
least 0.20 difference in the teacher's expected result on the [-1, 1] scale.
This leaves **358 pairs across 170 games**, and the material-only evaluator
ties by construction. This is a conditional test on the teacher's three
candidates, not all legal moves.

| Residual seed | Pair accuracy | 95% bootstrap interval, resampling games |
|---|---:|---:|
| 1701 | 46.4% | 41.0–51.8% |
| 2083 | 48.9% | 44.3–53.8% |

Neither seed reliably exceeds 50%. The paired difference versus human-game
dense without the material term also spans zero in both seeds. A 32-game
match between the full residual and material only was 2 wins, 11 draws,
1 loss, and 18 unresolved for the learned candidate. This is insufficient
to rank their playing strength. As a label check, restrict Stockfish 18 to
the same two candidates for 96 randomly selected pairs (at most one per
game) at 32,768 nodes. It preserves 82 orderings, reverses six, and scores
eight within 0.02. This is a check on label stability under a larger budget,
not an independent engine or a claim about optimal play.

An exploratory scale calibration selected **one eighth** of the learned
correction for both seeds using January validation only. It slightly improved
held February MAE (0.4970 material-only to 0.4942/0.4949), whereas the full
correction worsened it (0.5346/0.5369). Positive scaling cannot change ordering
within an equal-inventory pair. A better MAE here does not repair the
ranking problem and does not establish stronger game play.

**Next controlled test:** train on equal-inventory sibling rankings with
deeper labels and a distinct archive month kept sealed. Compare the same
material-only search, the calibrated residual, and the ranking-trained
residual. Require paired ranking improvement before trying a stronger
Stockfish ladder. No model in this study is ready to replace the default.

## Reproduce

The [notebook](../notebooks/game_value_study.ipynb) is a portable entry point
for the three training arms. The reference run used cloud CPU. The
[run record](../results/game-value/study.json), [equal-material audit](../results/game-value/equal-material.json),
[teacher stability](../results/game-value/teacher-stability.json),
[scale calibration](../results/game-value/calibration.json), and
[128 PGNs](../results/game-value/games.tar.gz) record the results.
Use the source manifests for the engine and archive hashes. The February
probe uses the [2013-02 standard rated archive](https://database.lichess.org/standard/)
and the same label script with `--games 240 --seed 55061`. The four audit
entry points are under `scripts/`: `run_lichess_value_study.py`,
`audit_equal_material.py`, `audit_teacher_stability.py`, and
`calibrate_material_residual.py`.
