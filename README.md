# rubiks-cube-solver

An anytime two-phase solver for the 3x3 Rubik's Cube, written for the make.fun
competition "Build the best Rubik's Cube solver, 29 November 2026".

## Run

```sh
node main.ts   # reads $MAKEFUN_INPUT_DIR (default /input), writes $MAKEFUN_OUTPUT_DIR (default /output)
```

Node 22 required (it runs TypeScript directly). One run solves 10 cubes
(`i001`–`i010`, each `cube.txt` a 54-letter Kociemba facelet string) and writes
`solution.txt` per cube: space-separated moves in half-turn metric.

## Algorithm

Kociemba's two-phase algorithm, implemented from scratch:

- Cubie model for parsing and verification; integer coordinates and flat typed
  arrays in the search.
- Five 1-byte distance tables built at startup by reverse BFS: corner twist x
  middle-slice positions, edge flip x slice positions, twist x flip (phase 1),
  and corner permutation x slice permutation, non-slice edge permutation x
  slice permutation (phase 2).
- Phase 1 is a resumable iterative-deepening DFS that yields subgroup
  endpoints; each endpoint gets an incumbent-bounded phase-2 suffix search.
- Six search directions share one incumbent: three phase-2 axes (U/D, R/L, F/B,
  via whole-cube rotations) times the cube and its inverse.
- The run is budgeted by search-node count, never by wall clock, so outputs are
  byte-identical across runs. Every candidate solution is verified against the
  original facelets before it may replace the incumbent.
