# Flychess strength program

The target is a standalone Flychess engine competitive with unmodified
Stockfish 18 at a specified time control on the same hardware. Delegating
moves to Stockfish is not a candidate. Stockfish can provide training labels,
calibration opponents, and independent evaluation.

## What the evidence says to build

| Primary source | What to apply | What not to infer |
|---|---|---|
| [Ruoss et al., *Amortized Planning with Large-Scale Transformers*](https://arxiv.org/html/2402.04494v2#S3.SS4) | Use searched state values, not only single-move classification. Count labels, not boards alone, when comparing state-value and action-value training. Deduplicate canonical positions across splits. | After matching training data points, the reported state/action difference disappeared. Their Lichess result is not a Stockfish 18 match. Their training scale is not a small Colab run. |
| [Stockfish's NNUE training guide](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html) and [trainer](https://github.com/official-stockfish/nnue-pytorch) | Compare FlyNet with a fast, parameter-matched value evaluator; measure node throughput and keep incremental evaluation as a potential optimization. Test exact refresh on captures, promotions, castling, en passant, and undo before claiming an incremental path. | An incremental evaluator helps search throughput; it does not establish that FlyNet's recurrent activation can be updated incrementally. |
| [Silver et al., AlphaZero](https://arxiv.org/abs/1712.01815) and [Lc0's technical notes](https://lczero.org/dev/wiki/technical-explanation-of-leela-chess-zero/) | Treat search as policy improvement and learn from search output. After the evaluator beats simple baselines, compare alpha-beta with policy/value PUCT at the same clock or network evaluation budget. | AlphaZero's reported match was against a much older Stockfish. Distributed self-play is not the starting budget. |
| [Danihelka et al., *Policy improvement by planning with Gumbel*](https://openreview.net/pdf?id=bERaNdoegnO) | Consider a low-simulation alternative only after a competent neural evaluator is in hand; run it against PUCT at matched evaluation counts. | A search procedure cannot repair arbitrary value misranking by itself. |
| [Baxter, Tridgell and Weaver, *KnightCap*](https://arxiv.org/abs/cs/9901002) | Add positions encountered by the actual search loop, especially mistakes on development games, to reduce the mismatch between training boards and searched leaves. | Don't feed the frozen match suite back into training. |
| [Stockfish Fishtest statistics](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html) | Swap colors within each opening and analyze scores by opening pair. Pin engine binaries, hardware, clock, seeds, suite, and PGNs. | A short node ladder or a move-agreement percentage is not an Elo estimate or parity. |

## Gates

1. **Value quality.** With the same board encoder, data, label counts, and
   compute budget, compare current FlyNet, shuffled graph, and a small dense
   baseline. Test side-to-move sign, terminal outcomes, and tactical ordering.
   Measure value error, game performance, and p95 latency. Train and record
   seed replicates in Colab. Prefer the strongest reproducible baseline,
   not necessarily the most interesting architecture.
2. **Standalone search.** Compare the best evaluator in alpha-beta against
   the old evaluator in the identical search, then against a two-ply material
   baseline and constrained Stockfish. Use separately frozen opening pairs and
   report caps as unresolved rather than adjudicating them as draws.
3. **Parity test.** Predeclare a time control on common hardware, for example
   10 seconds plus 0.1 seconds per move as one initial setting, and a margin.
   An example non-inferiority gate is a paired 95% lower bound above 45%
   score against unrestricted Stockfish 18 at that setting. Pick the
   number of pairs from the observed pair variance; publish the estimator,
   failure modes, and PGNs. Passing would apply to that hardware and
   setting only. It is not equal strength at all time controls.

The first two diagnostics are already runnable: [node ladder](stockfish18-ladder.md)
and [search-label exporter](stockfish18-search-labels.md). No trained improvement
or parity result is claimed by either.
