# Quiet-move candidate intervention

The [May Pawn comparison](pawn-reference.md) measured which moves made the
shortlist, not whether FlyChess could use a better shortlist. This replay
keeps both learned proposal and value checkpoints frozen and intervenes on
one root slot.

## Cohort and controls

A quiet move is neither a capture, a check, nor a promotion. In the existing
129-position May sample, when Stockfish preferred a quiet move, Pawn's static
top four contained it in 64/81 cases, versus 34/81 and 32/81 for FlyChess's two
learned seeds. When Stockfish preferred a forcing move, the counts were
47/48, 45/48 and 46/48. The archived teacher used MultiPV 3 at 32,768 nodes.

For every quiet miss, replace the lowest-ranked candidate not protected by
mate-in-one priority. As a control, replace the same slot with the
highest-ranked excluded quiet move outside the teacher's top three. Replay
the untouched shortlist as well. Each of these three lists keeps four root
moves, the same FP32 value evaluator and the same terminal handling. The
primary replay uses the existing four-reply ordering. A second replay
allows all legal replies without changing the leaf evaluator or the depth.

The audit reproduces all 258 archived proposal shortlists before applying
the interventions. The analysis contains 96 seed-position trials from
32 games, with repeated positions and seeds kept together when
bootstrapping games. None of the intervention positions is in check.

## Results

| Measurement | 1701 | 2083 | Combined |
| --- | ---: | ---: | ---: |
| Trial count | 47 | 49 | 96 |
| Picks the inserted Stockfish move | 8 | 10 | 18 |
| Picks the inserted control move | 8 | 9 | 17 |
| Picks an archived top-three move, untouched | 12 | 11 | 23 |
| Picks an archived top-three move, Stockfish insertion | 19 | 22 | 41 |
| Picks an archived top-three move, control insertion | 10 | 11 | 21 |
| Picks the inserted Stockfish move, all replies | 8 | 8 | 16 |
| Picks the inserted control move, all replies | 8 | 7 | 15 |

The preferred-move insertion lifted top-three agreement by 18.8 percentage
points over the untouched replay (paired game-bootstrap interval +10.2 to
+28.4). But the new candidate was selected only 18/96 times, close to the
17/96 control selection rate (paired difference +1.0 point, interval −7.4
to +9.5). Evaluating all replies at the same depth did not recover any
additional teacher picks. Better candidates therefore have some value,
but the frozen two-ply selector leaves most of the available gains unused.
This does not distinguish a shallow horizon from leaf evaluation error.
The deeper-teacher instability observed in April also limits conclusions
from exact agreement with a single archived move.

The next diagnostic should score identical root moves using matched-budget
teacher values and compare their ordering with the frozen leaves on a fresh
cohort. Include score gaps or ties and a depth control before training a
new policy or expanding the game search. This replay is not a compute,
strength or held-out generalization result; the default is unchanged.

[Summary and checksums](../results/quiet-candidate-audit/summary.json) ·
[Per-position choices](../results/quiet-candidate-audit/trials.jsonl)

## Reproduce

Use the same checkpoint bundle as the [fixed-weight PUCT pilot](fixed-weight-puct-pilot.md).
The two frozen proposal and value checkpoint digests are recorded in the output.

```sh
pip install -e . numpy safetensors
OPENBLAS_NUM_THREADS=1 python scripts/audit_quiet_candidates.py \
  --positions results/pawn-reference/positions.csv \
  --weights /path/to/extracted/checkpoints \
  --out /tmp/flychess-quiet-audit
```
