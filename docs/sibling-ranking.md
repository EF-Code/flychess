# Equal-inventory sibling ranking

The prior evaluator beat its old checkpoint but did not reliably distinguish
strong and weak moves that left the same inventory. This experiment isolates
the ranking objective without increasing the network's size.

## Protocol

- **Data:** January 2013 Lichess CC0 rated games for training, February for
  validation, March held out. The deterministic samples contain the first
  640, 240, and 360 eligible games, respectively. Both players rated at least
  1700; games must be standard and at least 36 plies. Sample up to five roots
  across game phases. The training command does not accept the test data.
  Remove canonical root/child overlaps across splits, including all positions
  in the January games available to the previous human-game checkpoint.
- **Labels:** Propose five Stockfish 18 moves at 4,096 nodes. From those, take
  the widest provisional gap among same-inventory siblings. Score those same
  two moves at 65,536 nodes. Keep a pair only if the deeper expected-score
  gap is at least 0.12 on the [-1, 1] scale. This measures ranking among
  teacher-proposed siblings, not top-1 agreement over all legal moves.
- **Training:** Fine-tune the two frozen 32,491-parameter human residual
  checkpoints. Optimize soft pairwise cross-entropy and penalize drift in
  absolute residuals. Choose 128, 384, or 768 updates on February log loss.
  Keep the inference scale at one eighth for both old and new weights. Pair
  accuracy uses the residual logit before tanh so saturation cannot create
  artificial ties. Material-only ties by construction.
- **Competition:** Select 12 middlegames and 12 endgames from distinct
  March games using phase and shallow teacher balance, not model outputs.
  For each seed and opponent, play each start as both colors at 2 seconds
  plus 30 ms per move on the same CPU, using identical width-four two-ply
  minimax. Flag losses follow clock expiration. Positions still in play at
  260 plies are unresolved, not draws. Report bounds for unresolved games.
  Rankings bootstrap by archive game; match intervals bootstrap by start.
- **Contingency:** If the ranking signal improves but does not transfer to
  games, try replacing one quiet root slot using the sibling ranker.
  Apply the same search rule to every evaluator; leave depth, width,
  tactical slots, clocks, and model sizes unchanged. Any follow-up tuned
  using these results requires a different holdout.

## Held-out ranking

The January and February sets contain 899 and 358 usable pairs after
deduplication. Both seeds selected 128 updates on February log loss.
March contributed 497 pairs from 270 games:

| Seed | Material | Calibrated | Rank-trained (95% interval) | Gain over calibrated (paired 95% interval) |
|---|---:|---:|---:|---:|
| 1701 | 50.0% | 51.7% | 54.7% (50.3–59.1%) | +3.0 pp (−1.2 to +7.1) |
| 2083 | 50.0% | 48.9% | 52.5% (48.2–56.9%) | +3.6 pp (−0.8 to +7.9) |

The observed gain is consistent in direction but not conclusive versus the
calibrated checkpoint. These seeds share the same test games; they are not
two independent replications. Only the first seed's nominal interval excludes
chance. Rank training also worsened child-score MAE versus calibrated in both
seeds (0.5029 to 0.5064; 0.5039 to 0.5078), so an improvement in ranking does
not imply better calibrated leaf values.

The existing width-four search included both siblings in only **48/497**
test roots (9.7%). It omitted the teacher-preferred sibling on **402/497**
roots (80.9%). This identifies a search bottleneck on this conditional
benchmark, not the omission rate of optimal moves in general play.

## Timed matches and search intervention

| Search | Seed | Opponent | W / D / L / capped | Possible score |
|---|---:|---|---:|---:|
| two-ply | 1701 | material | 10 / 24 / 7 / 7 | 45.8%–60.4% |
| two-ply | 1701 | calibrated | 5 / 27 / 5 / 11 | 38.5%–61.5% |
| two-ply | 2083 | material | 5 / 27 / 5 / 11 | 38.5%–61.5% |
| two-ply | 2083 | calibrated | 7 / 24 / 4 / 13 | 39.6%–66.7% |
| quiet-slot | 1701 | material | 9 / 26 / 5 / 8 | 45.8%–62.5% |
| quiet-slot | 1701 | calibrated | 4 / 30 / 4 / 10 | 39.6%–60.4% |
| quiet-slot | 2083 | material | 5 / 25 / 6 / 12 | 36.5%–61.5% |
| quiet-slot | 2083 | calibrated | 7 / 27 / 6 / 8 | 42.7%–59.4% |

The first 192 games did not establish an advantage over either control. The
quiet-slot check added 192 exploratory games on the same starting positions;
it is not an independent replication. The bounds above count each capped
game as either a possible loss or win. They are not confidence intervals.
Across all 384 games there were 0 clock flags.

Quiet-slot ordering changed the ranker's shortlist on 369 roots for seed
1701 and 366 for seed 2083. Yet preferred-move inclusion moved from 95/497 to
94/497 and 95/497 respectively. The slot often changed without recovering
the stronger move. This is a negative result for this particular search
change, not evidence that a better candidate generator cannot help.

**Decision:** keep the current default weights. Do not scale the model on
this evidence. The next experiment should give a policy access to the full
legal move list and train it to retrieve strong teacher moves into a fixed
candidate budget. First show retrieval gains on a new month at width four,
then repeat the paired-clock tournament. Use equal width and CPU budgets
when comparing search designs.

Artifacts: [fit log](../results/sibling-ranking/fit.json),
[ranking and uncertainty](../results/sibling-ranking/ranking.json),
[quiet-slot coverage](../results/sibling-ranking/slot-coverage.json),
[original arena](../results/sibling-ranking/two-ply.json) and its
[PGNs](../results/sibling-ranking/two-ply.pgn.gz),
[quiet-slot arena](../results/sibling-ranking/quiet-slot.json) and its
[PGNs](../results/sibling-ranking/quiet-slot.pgn.gz). The PGNs retain game
outcomes but omit wall-clock comments. The reference run used CPU on one
machine; the accompanying Colab notebook is a reproduction entry point,
not a separate reference result.

## Reproduce

Use the [Colab notebook](../notebooks/sibling_ranking.ipynb), or run the commands below.

Use the official [Stockfish 18 binary][sf], [Lichess standard archive][lichess],
and the frozen residual weights from [the previous experiment](game-derived-values.md).
The shipped weights remain unchanged.

```sh
pip install -e '.[flynet]' zstandard
mkdir -p /tmp/flyrank
for spec in 01:640 02:240 03:360; do
  month=${spec%:*}
  games=${spec#*:}
  curl -fL "https://database.lichess.org/standard/lichess_db_standard_rated_2013-${month}.pgn.zst" \
    -o "/tmp/flyrank/${month}.zst"
  python scripts/label_sibling_pairs.py --engine /path/to/stockfish \
    --archive "/tmp/flyrank/${month}.zst" --output "/tmp/flyrank/${month}.jsonl.gz" \
    --month "2013-${month}" --games "$games"
done
```

From the checkout, point the training and evaluation commands to the immutable
month files and the previous experiment's two SafeTensors:

```sh
d=/tmp/flyrank
data=(--train "$d/01.jsonl.gz" --validation "$d/02.jsonl.gz" \
      --baseline "$d/baseline" --output "$d/models")
python scripts/train_sibling_ranker.py fit "${data[@]}"
python scripts/train_sibling_ranker.py evaluate "${data[@]}" \
  --test "$d/03.jsonl.gz" --legacy-archive "$d/01.zst"
python scripts/run_sibling_arena.py --baseline "$d/baseline" \
  --models "$d/models" --output "$d/arena"
```

[sf]: https://github.com/official-stockfish/Stockfish/releases/tag/sf_18
[lichess]: https://database.lichess.org/#standard_chess
