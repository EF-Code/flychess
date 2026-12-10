# A full-legal-list proposer for width-four search

The previous [sibling-ranking experiment](sibling-ranking.md) found that
Flychess's fixed capture/check ordering dropped the stronger teacher move
from four candidates in 81% of its selected equal-inventory pairs. Here the
score is learned **before** pruning, over every legal root move. The two-ply
minimax algorithm and the calibrated leaf evaluator are unchanged.

## Protocol

- **Teacher.** Unrestricted Stockfish 18 MultiPV 3 at a 32,768-node request,
  one thread and 16 MiB hash reset for each position. The teacher searches
  over the full legal root, not an existing Flychess shortlist. MultiPV
  produces an ordering at a finite budget, not a proof of optimal play.
- **Data.** Up to four phase-stratified roots per qualifying rated standard
  [Lichess game](https://database.lichess.org/), with both players rated at
  least 1700 and at least 36 plies. Exclude duplicate canonical boards
  across archives and roots with fewer than five legal moves. January
  and February train, March selects checkpoints, and the newly introduced
  April archive stays out of fitting and checkpoint selection. Data exports
  contain no original PGN headers.
- **Model.** A color-relative action encoding has 53 features: piece
  identities, destination control and risk, mobility, king distance,
  material signals, and relative square information. The learned model is
  a 1,761-parameter MLP trained listwise against weighted teacher top-three
  targets. Use two seeds, with checkpoint epochs chosen by March recall
  and soft loss as the tiebreaker. A 54-parameter learned linear scorer
  distinguishes a learned order from the contribution of the hidden layer.
- **Controls.** Legacy: capture/check ordering with a four-move cap.
  Handcrafted: fixed weights on positional and tactical features, without
  training. All three retain a mate-in-one before any nonmating move.
  Primary retrieval metric: whether the teacher's preferred move appears
  in the four candidates. Also measure first-move agreement, coverage of
  the teacher's top three, and quiet/forcing recall. Bootstrap deltas by
  Lichess archive game, not by individual roots.
- **Games.** Run only if the learned MLP beats legacy retrieval with a
  positive lower bound in both seeds. Use the same frozen leaf checkpoint
  within each matchup, the same reply policy, width four and depth two.
  Change only what enters the root shortlist. Select 12 middlegames and 12
  endgames using April phase and teacher balance, then play both colors
  against both controls at 2 seconds plus 30 ms per move. Caps at 260 plies
  count as unresolved, not draws. Neither engine calls Stockfish in play.

## Reproduce

From the repository root, install the FlyNet dependencies and zstandard,
and use the official [Stockfish 18 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_18).
Point `--baseline` at the two frozen calibrated leaf weights used in the
[game-value study](game-derived-values.md).

```bash
pip install -e '.[flynet]' zstandard
d=/tmp/flyproposal
mkdir -p "$d"
for m in 01 02 03 04; do
  curl -fL "https://database.lichess.org/standard/lichess_db_standard_rated_2013-${m}.pgn.zst" \
    -o "$d/$m.zst"
  python scripts/label_move_proposals.py --engine /path/to/stockfish --month "$m" \
    --archive "$d/$m.zst" --output "$d/$m.jsonl.gz"
done
params=(--january "$d/01.jsonl.gz" --february "$d/02.jsonl.gz" \
  --march "$d/03.jsonl.gz" --output "$d/models")
python scripts/train_move_proposer.py fit "${params[@]}"
python scripts/train_move_proposer.py evaluate "${params[@]}" --april "$d/04.jsonl.gz"
python scripts/run_move_proposal_arena.py --models "$d/models" --baseline /path/to/leaf-weights \
  --output "$d/arena"
python scripts/play_with_proposer.py --weights "$d/models/mlp-1701.safetensors"
```
