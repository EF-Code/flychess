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

## April retrieval

The distinct development sets contained **3,397 training roots** and **933
validation roots**. The April test used **1,317 roots from 360 games**;
905 preferred moves were quiet (not a capture, check, or promotion).

| Root policy | Preferred move in four | Quiet recall | Forcing recall | First-move agreement |
|---|---:|---:|---:|---:|
| Legacy capture/check | 35.2% | 10.4% | 89.6% | 17.9% |
| Handcrafted features | 42.4% | 25.5% | 79.6% | 23.2% |
| Linear, seed 1701 | 50.3% | 32.4% | 89.8% | 25.0% |
| Linear, seed 2083 | 50.4% | 32.3% | 90.3% | 24.9% |
| MLP, seed 1701 | 59.2% | 43.3% | 94.2% | 28.4% |
| MLP, seed 2083 | 58.7% | 42.2% | 94.9% | 28.2% |

Paired 95% game-bootstrap intervals for the MLP gain over legacy were
**+21.1 to +27.0 percentage points** and **+20.6 to +26.4 points**.
Gains over the fixed feature policy were **+14.0 to +19.5** and
**+13.5 to +18.9 points**. The major change was access to quiet moves:
roughly four times as many preferred quiet moves made it into the four
slots, without a drop in forcing recall on this sample. The linear model
already beats both fixed rules; the small MLP further improves recall.

## Strength at the same search width

| Seed | Opponent | W / D / L / capped | Possible score | 95% lower-score interval |
|---|---|---:|---:|---:|
| 1701 | legacy | 34 / 11 / 0 / 3 | 82.3%–88.5% | 74.0%–89.6% |
| 1701 | handcrafted | 25 / 18 / 4 / 1 | 70.8%–72.9% | 60.4%–80.2% |
| 2083 | legacy | 34 / 8 / 1 / 5 | 79.2%–89.6% | 67.7%–89.6% |
| 2083 | handcrafted | 27 / 17 / 3 / 1 | 74.0%–76.0% | 64.6%–83.3% |

Across 192 games, the learned root policy beat both controls with both
seeds even when every unresolved game was scored as a loss for the
candidate. Both sides used the same 32,491-parameter calibrated leaf
network within a match. There were no time forfeits. The learned proposal
step took 1.14 ms median on the reference CPU, versus 0.30 ms for legacy
and 1.00 ms for the fixed feature policy, measured on the 24 starting
positions. This is a single-host latency check, not a throughput benchmark.

A separate label-stability audit rescored 128 April roots, one per game, at
131,072 Stockfish nodes. Stockfish kept the same first move on 94/128
roots and selected one of its prior top three on 118/128. The MLP's
preferred-move recall on the deeper labels was 62.5% and 64.1%, versus
35.2% for legacy and 47.7% for fixed features on the same slice. This is
a higher-budget label check on a subset, not a new holdout.

## Node-limited Stockfish check

This exploratory check used eight April starts, both colors, both seeds and
unchanged Flychess settings. Stockfish 18 was restricted to 64 nodes per
move. This is a heavily handicapped benchmark, **not** a test of parity.

| Seed | Legacy W / D / L / capped | Learned W / D / L / capped |
|---|---:|---:|
| 1701 | 0 / 2 / 13 / 1 | 1 / 2 / 13 / 0 |
| 2083 | 0 / 2 / 13 / 1 | 0 / 0 / 15 / 1 |

The stronger internal results did not transfer reliably to this opponent.
Across both seeds the learned arm recorded one win, two draws, 28 losses,
and one unresolved game. The two seeds moved in opposite directions relative
to the legacy arm.

See the [node-limited run](../results/move-proposals/stockfish64.json)
and [replayable games](../results/move-proposals/stockfish64.pgn.gz).

## Decision and artifacts

Keep the new root proposer as an explicit research candidate; leave the
release default unchanged. The next comparison should strengthen reply
ordering and depth under a fixed clock, then test a new opening suite
rather than spending the same budget solely on a larger evaluator.

[Fit and source hashes](../results/move-proposals/fit.json),
[held-out recall](../results/move-proposals/evaluation.json),
[deeper teacher audit](../results/move-proposals/deep-audit.json),
[arena outcomes](../results/move-proposals/arena.json) and
[replayable PGNs](../results/move-proposals/arena.pgn.gz).
Reference computation ran on CPU. The archived PGNs omit wall-clock comments.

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
python scripts/audit_proposal_teacher.py --engine /path/to/stockfish \
  --models "$d/models" --output "$d/deep-audit.json"
# Run the diagnostic only after the internal arena clears its strength gate.
python scripts/probe_move_proposer_stockfish.py --engine /path/to/stockfish \
  --models "$d/models" --baseline /path/to/leaf-weights --prior-arena "$d/arena/arena.json" \
  --output "$d/sf64"
python scripts/play_with_proposer.py --weights "$d/models/mlp-1701.safetensors"
```
