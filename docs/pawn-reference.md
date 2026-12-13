# Frozen Pawn reference on the May teacher sample

This compares move retrieval under one teacher, not game strength. The
[original full-legal proposal benchmark](full-legal-move-proposal.md)
used April 2013 Lichess positions for testing. This follow-up sampled
three positions per qualifying game from the first 48 eligible games
in May, deduplicated boards, and kept roots with at least five legal
moves. All **129** retained roots were labeled by unrestricted
Stockfish 18 MultiPV 3 at 32,768 nodes. The executable hash matches
the prior FlyChess trial.

| Root policy | Preferred move in four | Preferred move first |
|---|---:|---:|
| FlyChess legacy capture/check | 38.0% | 24.8% |
| FlyChess fixed positional | 51.9% | 24.8% |
| FlyChess MLP 1701, frozen | 61.2% | 35.7% |
| FlyChess MLP 2083, frozen | 60.5% | 32.6% |
| Pawn, frozen, no tree search | 86.0% | 51.9% |

The checkpoints match their published training provenance. The
paired 95% game-bootstrap intervals for Pawn's recall gains over
FlyChess's learned models were **+16.0 to +34.4 pp** and
**+16.4 to +35.0 pp**, respectively. There were no teacher-preferred
underpromotions on this sample (Pawn's action vocabulary handles
only queen promotions). Its original legal mask was used.

The May source was outside FlyChess's recorded January–April archive
roles, but Pawn was trained from public Lichess evaluations and the
overlap with these exact boards was not checked. The dataset,
architecture, parameter budgets and training exposure differ.
Stockfish's preferred move can also change with its budget.
This is an external reference line for candidate retrieval, **not**
an equal-training comparison, an Elo estimate, or evidence of
Stockfish parity. The runner also supports fixed Pawn search-node
requests; the recorded static result uses none. Equal-clock game
testing is a separate measurement.

[Score summary and hashes](../results/pawn-reference/summary.json) ·
[positions, teacher choices and per-policy moves](../results/pawn-reference/positions.csv)

## Reproduce

Use the [Stockfish 18 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_18),
[May Lichess archive](https://database.lichess.org/standard/lichess_db_standard_rated_2013-05.pgn.zst),
and the FlyChess checkpoint bundle produced by the previous study.
On Linux, install the optional CPU MLX backend for this reference
run. The archived MLPs are evaluated as two float32 affine maps with
an intervening tanh; weights must match the tracked fit report.

```sh
pip install -e . 'mlx[cpu]==0.32.5' numpy safetensors zstandard
git clone https://github.com/d3xvn/pawn.git /tmp/pawn
git -C /tmp/pawn checkout c93ffef83e51498d5139d794e66a58f93e3e614d
python scripts/audit_pawn_reference.py \
  --engine /path/to/stockfish --archive /path/to/may.pgn.zst \
  --pawn /tmp/pawn --fly-proposers /path/to/checkpoints \
  --out /tmp/pawn-reference --search-nodes
```
