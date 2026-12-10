# Stockfish 18 diagnostic ladder

This run uses the same published FlyNet weights in two modes: greedy legal policy
and top-eight successor reranking with the frozen value head. The latter uses
no search engine at inference. It includes immediate mates outside the policy's
top eight, then evaluates nonterminal successors in a batch, reversing the sign
of the child side-to-move value.

Each opponent played 16 games per mode: eight fixed six-ply opening prefixes,
with both colors played. The game cap was 200 plies beyond the prefix. We
recorded only automatic draws; a game at the cap with no outcome is unresolved.
For the official Stockfish 18 opponent, one thread and 16 MiB hash were fixed,
strength limiting and pondering were off, and the request was 64 or 2,048
nodes per move. The official download was checked against the release asset's
SHA-256. A node-limited Stockfish diagnostic is not a clock-matched parity test.
The openings are a small development suite, not verified absent from FlyNet's training.

| FlyNet mode | Opponent | W | D | L | Unresolved |
|---|---|---:|---:|---:|---:|
| Direct | One-ply material | 0 | 0 | 9 | 7 |
| Value top eight | One-ply material | 3 | 2 | 5 | 6 |
| Direct | Stockfish 18, 64 nodes | 0 | 0 | 16 | 0 |
| Value top eight | Stockfish 18, 64 nodes | 0 | 0 | 16 | 0 |
| Direct | Stockfish 18, 2,048 nodes | 0 | 0 | 16 | 0 |
| Value top eight | Stockfish 18, 2,048 nodes | 0 | 0 | 16 | 0 |

The reranker recorded three wins and two draws against the material heuristic
where the direct policy recorded none, but the unresolved games leave the score
intervals overlapping (25.0–62.5% vs. 0–43.75%). It had no measurable score gain
against either Stockfish node budget. On this CPU the median material-match
decision took 10.04 ms with reranking versus 1.80 ms direct. These are per-move
wall measurements for this implementation and host, not an equal-time claim.

We checked all four FlyNet file hashes against its release receipt
and replayed all 96 PGNs to check legality, move counts, and outcomes.

## Reproduce

Use the official [Stockfish 18 release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_18)
and the [pinned FlyNet artifacts](https://huggingface.co/NewSonnet/flychess/tree/28583b7ba98a29275f15bef02b1a2b5fca99c1f6).
On a CPU environment with the project installed and PyTorch and SafeTensors:

```sh
python scripts/run_stockfish18_ladder.py \
  --engine /path/to/stockfish --model-dir /path/to/flynet \
  --model-revision 28583b7ba98a29275f15bef02b1a2b5fca99c1f6 \
  --output runs/stockfish18
```

[Run manifest](../results/stockfish18/ladder.json) ·
[96 PGNs](../results/stockfish18/games.tar.gz) ·
[Search-supervision pilot](stockfish18-search-labels.md)
