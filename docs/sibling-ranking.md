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

## Reproduce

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
