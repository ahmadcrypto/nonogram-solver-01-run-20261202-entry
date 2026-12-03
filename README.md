# NONO — Nonogram Solver

[![Nonogram solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ahmadcrypto/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ahmadcrypto/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver written from scratch for the make.fun bounty "Nonogram solver" ($150, 50 places), closing 4 December 2026 at 12:00 UTC. One program answers 10 puzzles; each is worth 1,000 points when every row and column clue is satisfied.

## How it solves

- **Exact line solving.** Each row and column is settled by a forward/backward pass over its possible block placements: a cell is filled only when every fitting arrangement fills it, empty only when every one leaves it empty.
- **Probing.** When line reasoning stalls, every unknown cell is tried both ways; a value that contradicts is ruled out, and cells both trials agree on are kept.
- **Line branching.** When probing stalls, the search branches on the most constrained line, trying each of its full assignments in turn — one guess settles a whole line.
- **Trail and undo.** The solver works on a single shared grid and unwinds every branch through a trail, so thousands of trials cost no grid copies.
- **Budgeted work.** Each puzzle gets a fixed amount of line-solving work scaled to its size, so the two grading runs behave the same; a wall-clock deadline exists only as a safety net under the 60-second budget. Probing is skipped while the grid is still nearly blank, where it was measured to burn tens of thousands of line solves and learn a single cell.

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

No dependencies, no network, no build step — plain Node 22.
