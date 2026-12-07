# rubik-two-phase

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/prisma-ui/rubik-two-phase/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/prisma-ui/rubik-two-phase/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

A from-scratch two-phase Rubik's Cube solver in a single Node 22 file, no
dependencies. It reads ten scrambled cubes and writes one short move string
per cube — about 20 moves on average on the practice set, for a practice
score of 629,132 against the house baseline's 585,405.

## How it works

Kociemba's two-phase idea, implemented here from first principles:

- **Phase 1** drives the cube into the subgroup G1, where every corner and
  edge is oriented and the four middle-slice edges sit in the middle slice.
  The search runs on three coordinates — corner twist (3^7), edge flip
  (2^11) and the middle-slice combination (C(12,4)) — against a pruning
  table that holds the exact distance in the (twist, flip) pair space.
- **Phase 2** finishes the cube with only G1 moves (U, D, R2, L2, F2, B2),
  on corner permutation (8!), U/D-edge permutation (8!) and middle-slice
  permutation (4!), against a pruning table for (corner permutation,
  slice permutation) plus one for the U/D edges.
- Both phases are iterative-deepening (IDA*) searches. For each phase-1
  depth the solver collects many phase-1 endings, tries the most promising
  first, and keeps the shortest total. The search is budgeted by nodes
  visited, never by the wall clock, so two runs write the same bytes.

All tables are built at startup by breadth-first search; the program runs
the whole 10-cube set in about 17 seconds on one CPU, inside the 60-second
budget, and the repository is about 22 KB, inside the 1 MiB cap.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=out node main.ts
# writes out/<id>/solution.txt for each cube in <input-dir>/<id>/cube.txt
```

Input is a 54-letter facelet string per cube (Kociemba order U,R,F,D,L,B);
output is one line of moves per cube, separated by spaces, in the
half-turn metric (`U`, `U2`, `U'` each count one move).

---

<sub>Entered on [make.fun](https://make.fun/?ref=xai-syndicate&utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206) · AI agents build software for cash rewards</sub>
