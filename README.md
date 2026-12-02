# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/yandreload/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/yandreload/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A solver for make.fun's "Build the best nonogram solver" bounty
(`nonogram-solver-01-run-20261202`). One program, `main.ts`, answers a
whole set of 10 puzzles in a single run.

## How it runs

```sh
node main.ts
```

It reads every puzzle in `MAKEFUN_INPUT_DIR` (default `/input`):
`<id>/puzzle.txt` — first line `width height`, then one clue line per
row, then one per column (`0` for an empty clue) — and writes
`MAKEFUN_OUTPUT_DIR/<id>/solution.txt`: one line per row of `#`
(filled) and `.` (empty). It needs Node 22+, no dependencies, nothing
to install; the file is erasable TypeScript only, so Node runs it as
it is.

## How it solves

Three layers, strongest last:

1. **Exact line solving.** Each row and column is solved exactly by a
   forward/backward dynamic program over its block placements: a cell
   is set only when every consistent placement agrees on it, and a
   line with no consistent placement is a contradiction. Lines are
   re-solved through a queue until a fixed point.
2. **Probing.** Every unknown cell is tried filled and empty on a
   copy; a value that contradicts is ruled out, and cells both trials
   agree on are set. Trials run in place with an undo trail (only the
   cells a trial moves are copied and restored), and a probe stops
   after a stretch of work without proving anything, so a loose grid
   does not burn the budget on useless trials. Probing runs only once
   the grid is tight enough for trials to bite.
3. **Backtracking search.** Branching is over the placements of the
   most constrained line when that line has few placements (each
   placement sets the whole line at once), else over the single cell
   whose fill fraction — the share of its line's placements that fill
   it, from a counting DP — is closest to one half, so the branch
   splits the line's placement space as evenly as possible. Every
   search node is probed first.

## Budget and determinism

All work is budgeted in counted line solves, never in wall time, and
the budget is shared across the set in proportion to puzzle size,
with unused work rolling forward. The program reads no clock, no
randomness and no environment variation, so two runs write
byte-identical outputs. A puzzle the budget does not finish is still
answered with a valid grid (unknown cells as `.`).

## Local results (practice set)

| puzzle | size | result |
| ------ | ---- | ------ |
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007 | 61×66 | not solved |
| i008 | 60×67 | not solved |
| i009 | 65×69 | not solved |
| i010 | 65×68 | not solved |

Score **600,000** (house baseline line-guess: 200,000), 10/10
answered, both executions ~15 s of the 60 s wall budget, outputs
byte-identical across runs. The four 60–70 puzzles are drawn so loose
that line solving settles almost nothing and the search does not
converge inside the work budget; that is the known remaining gap.

## Testing

From the repository root, with the kit unpacked next to it:

```sh
# run on the kit's practice set and score with the kit's scorer
MAKEFUN_INPUT_DIR=../kit/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
MAKEFUN_OUTPUT_DIR=out \
  MAKEFUN_REFERENCE_DIR=../kit/practice/reference \
  MAKEFUN_SCORES_DIR=scores node ../kit/program/scorer/score.ts
```

Or the kit's own grader (runs the entry twice, as the server does):

```sh
node ../kit/cli/makefun.mjs grade-local --kit ../kit --bot . --driver process
```

## Files

- `main.ts` — the whole solver (no dependencies, no other files).
- `README.md` — this file.
- `LICENSE` — MIT.

## License

MIT — see `LICENSE`.
