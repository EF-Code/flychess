# Fixed-weight, equal-clock PUCT pilot

**Decision: keep width-four two-ply as the default.** On this small
diagnostic, the initial 16-iteration PUCT configuration lost to the
existing learned-root two-ply policy. The result does not settle
whether PUCT wins at larger budgets or after calibration.

- **Starts:** Four deterministically selected boards from four
  distinct games in the fresh May 2013 pool. Each was played both ways
  with frozen seeds 1701 and 2083. The FENs and full pool are archived.
- **Identical weights:** Both arms used the same existing 1,761-parameter
  move proposer and calibrated 32,491-parameter leaf within each pair.
  Both infer via NumPy FP32. No weights were changed. All four
  checkpoint hashes are recorded and checked on load.
- **Search:** Existing two-ply uses up to four learned root choices and
  legacy reply ordering. PUCT uses the learned prior for all legal
  moves at each expansion, side-to-move leaf values, a fresh tree each
  move, and an exploration constant of 1.25. It runs at most 16
  iterations including the root; revisiting a terminal node need not
  expand another position. This is an end-to-end search comparison,
  not an isolated comparison of one component or equal inference cost.
- **Clock:** Both received 2 seconds plus 30 milliseconds per move on
  the same machine. A position still playing at 180 plies is unresolved,
  not a draw. Use the same CPU/backend for comparisons.

| Frozen seed | PUCT W / D / L / unresolved | PUCT score bounds |
|---|---:|---:|
| 1701 | 1 / 2 / 3 / 2 | 25.0%–50.0% |
| 2083 | 0 / 2 / 5 / 1 | 12.5%–25.0% |
| Total | 1 / 4 / 8 / 3 | 18.8%–37.5% |

There were no clock flags. The median of game-level move-time medians
was 14.5 ms for PUCT and 2.8 ms for two-ply. Even given all three
capped games, PUCT remains below 50% on these starts. With only four
independent openings and a single untuned search budget, this is
a diagnostic, not an Elo estimate or a reason to dismiss PUCT.

[Run, timings, and weights](../results/puct-fixed-pilot/run.json) ·
[Replayable games](../results/puct-fixed-pilot/games.pgn) ·
[Frozen May roots](../results/puct-fixed-pilot/may-roots.json).

With the recorded checkpoint bundle and Python dependencies:

```sh
pip install -e . numpy safetensors
OPENBLAS_NUM_THREADS=1 python scripts/run_puct_pilot.py \
  --weights /path/to/move-proposal-checkpoints \
  --roots results/puct-fixed-pilot/may-roots.json --out /tmp/fly-puct-run
```

## Budget follow-up and fresh-start check

After seeing the 16-iteration result, we doubled PUCT's budget to 32
with the same checkpoints, initial positions, two-ply opponent and game
clock. That repeat is a budget diagnostic, not independent confirmation.
Next we froze the 32-iteration setting and tested it on eight additional
starting games. Their archive game IDs are disjoint from the four pilot
starts. Each start was again tested in both colors and both seeds.

| 32-iteration run | PUCT W / D / L / unresolved | PUCT score bounds | Clock flags |
|---|---:|---:|---:|
| Same four starts | 7 / 5 / 3 / 1 | 59.4%–65.6% | 0 |
| Eight fresh starts | 11 / 4 / 10 / 7 | 40.6%–62.5% | 0 |

The repeated starts reversed the small-budget result. The fresh games
did not establish an edge: the unresolved games allow the score to fall
below or above half. The median of game-level move-time medians on fresh
starts was 31.1 ms for PUCT and 2.9 ms for two-ply. All 64 games across
the three runs were replayed. Keep the two-ply release default and use
the 32-iteration search as the next candidate on a larger independent
suite; report unresolved games and timing rather than an Elo estimate.

[Repeat log and PGNs](../results/puct-fixed-pilot/node32-repeat/) ·
[Fresh starts, log, and PGNs](../results/puct-fixed-pilot/node32-fresh/) ·
[Independent Pawn move-recall comparison](pawn-reference.md).
