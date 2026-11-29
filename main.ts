// rubiks-cube-solver: an anytime two-phase 3x3 solver, written from scratch for
// make.fun "Build the best Rubik's Cube solver, 29 November 2026".
//
// Approach (Kociemba two-phase, my own implementation):
//  - Cubie model for parsing/verification; integer coordinates + flat typed arrays
//    in the search. Five 1-byte distance tables built at startup by reverse BFS:
//    twist x slice, flip x slice, twist x flip (phase 1, 18 moves),
//    corner-perm x slice-perm and edge-perm x slice-perm (phase 2, 10 moves).
//  - Phase 1 is an iterative-deepening DFS (explicit stack, resumable) that yields
//    subgroup endpoints; each endpoint gets an incumbent-bounded phase-2 IDA* suffix
//    search. Six directions share one incumbent: three phase-2 axes (U/D, R/L, F/B,
//    reached by whole-cube rotations) times forward/inverse cube.
//  - The whole run is budgeted by SEARCH-NODE COUNT, never by wall clock: no clock
//    reads, no randomness, fixed move orders and tie rules, so two runs of the same
//    inputs produce byte-identical outputs.
//  - Every candidate solution is verified against the original facelets before it
//    may replace the incumbent.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cube model: the six face turns (notation/facelet layout as specified by the
// competition kit's cube header). Moves are numbered face*3+power, power 0 = a
// clockwise quarter turn, 1 = a half turn, 2 = a counter-clockwise quarter.
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const MOVE_NAMES = ['U', 'U2', "U'", 'R', 'R2', "R'", 'F', 'F2', "F'", 'D', 'D2', "D'", 'L', 'L2', "L'", 'B', 'B2', "B'"];
// Phase-2 moves: U/D in all powers, R2/L2/F2/B2.
const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
// Opposite face of each face (U<->D, R<->L, F<->B).
const OPP = [3, 4, 5, 0, 1, 2];

// BASIC[face] = {cp, co, ep, eo} of a clockwise quarter turn of that face.
// Corners URF,UFL,ULB,UBR,DFR,DLF,DBL,DRB; edges UR,UF,UL,UB,DR,DF,DL,DB,FR,FL,BL,BR.
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Facelet layout (Kociemba order U,R,F,D,L,B, nine facelets each, row by row).
const f = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const SOLVED_FACELETS = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }
function solvedCubie(): Cubie {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function cloneCubie(c: Cubie): Cubie {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

// Composed 18-move tables: MCP[m*8+i] etc. Built once from BASIC.
const MCP = new Int8Array(18 * 8);
const MCO = new Int8Array(18 * 8);
const MEP = new Int8Array(18 * 12);
const MEO = new Int8Array(18 * 12);
function buildMoveTables(): void {
  for (let f = 0; f < 6; f++) {
    for (let p = 0; p < 3; p++) {
      const m = f * 3 + p;
      // Start from identity, compose BASIC[f] (p+1) times: M = M . BASIC[f].
      let cp = [0, 1, 2, 3, 4, 5, 6, 7];
      let co = [0, 0, 0, 0, 0, 0, 0, 0];
      let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      let eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      for (let k = 0; k <= p; k++) {
        const ncp = new Array<number>(8);
        const nco = new Array<number>(8);
        const nep = new Array<number>(12);
        const neo = new Array<number>(12);
        for (let i = 0; i < 8; i++) { ncp[i] = cp[BASIC_CP[f][i]]; nco[i] = (co[BASIC_CP[f][i]] + BASIC_CO[f][i]) % 3; }
        for (let i = 0; i < 12; i++) { nep[i] = ep[BASIC_EP[f][i]]; neo[i] = (eo[BASIC_EP[f][i]] + BASIC_EO[f][i]) % 2; }
        cp = ncp; co = nco; ep = nep; eo = neo;
      }
      for (let i = 0; i < 8; i++) { MCP[m * 8 + i] = cp[i]; MCO[m * 8 + i] = co[i]; }
      for (let i = 0; i < 12; i++) { MEP[m * 12 + i] = ep[i]; MEO[m * 12 + i] = eo[i]; }
    }
  }
}

// Apply move m to cubie c in place.
function applyMove(c: Cubie, m: number): void {
  const o8 = m * 8;
  const o12 = m * 12;
  const ncp = new Array<number>(8);
  const nco = new Array<number>(8);
  const nep = new Array<number>(12);
  const neo = new Array<number>(12);
  for (let i = 0; i < 8; i++) { const s = MCP[o8 + i]; ncp[i] = c.cp[s]; nco[i] = (c.co[s] + MCO[o8 + i]) % 3; }
  for (let i = 0; i < 12; i++) { const s = MEP[o12 + i]; nep[i] = c.ep[s]; neo[i] = (c.eo[s] + MEO[o12 + i]) % 2; }
  c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
}
function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
function invertCubie(c: Cubie): Cubie {
  const r = solvedCubie();
  for (let i = 0; i < 8; i++) { r.cp[c.cp[i]] = i; r.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { r.ep[c.ep[i]] = i; r.eo[c.ep[i]] = c.eo[i]; }
  return r;
}

// --- facelets <-> cubie ---
function cubieToFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}
function faceletsToCubie(s: string): Cubie | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  // Defensive legality checks (the generator only makes legal scrambles, so
  // these should never fire): corner-twist sum 0 mod 3, edge-flip sum 0 mod 2,
  // and corner/edge permutation parity must agree.
  let coSum = 0;
  for (let i = 0; i < 8; i++) coSum += c.co[i];
  let eoSum = 0;
  for (let i = 0; i < 12; i++) eoSum += c.eo[i];
  if (coSum % 3 !== 0 || eoSum % 2 !== 0) return null;
  const parity = (a: number[]): number => {
    let inv = 0;
    for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) if (a[j] < a[i]) inv++;
    return inv % 2;
  };
  if (parity(c.cp) !== parity(c.ep)) return null;
  if (cubieToFacelets(c) !== s) return null;
  return c;
}

// ---------------------------------------------------------------------------
// Coordinates. twist in [0,2187), flip in [0,2048), slice in [0,495) with the
// solved slice at 0; phase-2 corner perm / non-slice edge perm in [0,40320),
// slice perm in [0,24).
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM[n] = [];
  for (let k = 0; k <= 12; k++) BINOM[n][k] = k === 0 || k === n ? 1 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POW3[i];
  return t;
}
function flipOf(eo: number[]): number {
  let t = 0;
  for (let i = 0; i < 11; i++) t += eo[i] << i;
  return t;
}
// Slice coordinate: positions of the four middle-slice edges (8..11) in ep.
// Ranked so the solved positions {8,9,10,11} give 0.
function sliceOf(ep: number[]): number {
  const p: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) p.push(i);
  const q0 = 11 - p[3];
  const q1 = 11 - p[2];
  const q2 = 11 - p[1];
  const q3 = 11 - p[0];
  return BINOM[q0][1] + BINOM[q1][2] + BINOM[q2][3] + BINOM[q3][4];
}
function permIndex(a: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function cpIndex(cp: number[]): number { return permIndex(cp, 8); }
function epIndex8(ep: number[]): number { return permIndex(ep.slice(0, 8), 8); }
function slicePerm(ep: number[]): number {
  return permIndex([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4);
}

// Representative cubes for each coordinate value (used to build move tables).
function twistRep(t: number): Cubie {
  const c = solvedCubie();
  let sum = 0;
  for (let i = 0; i < 7; i++) { c.co[i] = Math.floor(t / POW3[i]) % 3; sum += c.co[i]; }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}
function flipRep(t: number): Cubie {
  const c = solvedCubie();
  let sum = 0;
  for (let i = 0; i < 11; i++) { c.eo[i] = (t >> i) & 1; sum += c.eo[i]; }
  c.eo[11] = sum % 2;
  return c;
}
function sliceRep(s: number): Cubie {
  const c = solvedCubie();
  let rem = s;
  const q = [0, 0, 0, 0];
  let hi = 11;
  for (let j = 3; j >= 0; j--) {
    let qq = hi;
    while (qq >= 0 && BINOM[qq][j + 1] > rem) qq--;
    q[j] = qq;
    rem -= BINOM[qq][j + 1];
    hi = qq - 1;
  }
  const p = [11 - q[3], 11 - q[2], 11 - q[1], 11 - q[0]];
  const rest = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 4; i++) c.ep[p[i]] = 8 + i;
  // Fill the non-slice slots with edges 0..7 in order.
  const filled = new Set(p);
  let r = 0;
  for (let i = 0; i < 12; i++) if (!filled.has(i)) c.ep[i] = rest[r++];
  return c;
}
function permRep(idx: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out: number[] = [];
  let rem = idx;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = Math.floor(rem / f);
    rem %= f;
    out.push(avail.splice(d, 1)[0]);
  }
  return out;
}
function cpRep(i: number): Cubie {
  const c = solvedCubie();
  c.cp = permRep(i, 8);
  return c;
}
function epRep(i: number): Cubie {
  const c = solvedCubie();
  const p = permRep(i, 8);
  for (let k = 0; k < 8; k++) c.ep[k] = p[k];
  return c;
}
function slicePermRep(i: number): Cubie {
  const c = solvedCubie();
  const p = permRep(i, 4);
  for (let k = 0; k < 4; k++) c.ep[8 + k] = 8 + p[k];
  return c;
}

// Coordinate move tables.
let TW_M: Uint16Array;
let FL_M: Uint16Array;
let SL_M: Uint16Array;
let CP_M: Uint16Array;
let EP_M: Uint16Array;
let SP_M: Uint16Array;
// Inverse phase-2 coordinate tables: CP_INV[v*10+k] is the coordinate u with
// CP_M[u*10+k] = v (likewise EP_INV/SP_INV). Used to recover the parent
// endpoint of a phase-1 prefix ending in a phase-2-legal move.
let CP_INV: Uint16Array;
let EP_INV: Uint16Array;
let SP_INV: Uint16Array;
// Distance tables (Uint8, 255 = unseen during build). TWFL is the optional
// twist x flip phase-1 table: a third, tighter phase-1 bound.
let TW_SL: Uint8Array;
let FL_SL: Uint8Array;
let TWFL: Uint8Array;
let CP_SL: Uint8Array;
let EP_SL: Uint8Array;

function buildCoordMoveTables(): void {
  TW_M = new Uint16Array(2187 * 18);
  FL_M = new Uint16Array(2048 * 18);
  SL_M = new Uint16Array(495 * 18);
  CP_M = new Uint16Array(40320 * 10);
  EP_M = new Uint16Array(40320 * 10);
  SP_M = new Uint16Array(24 * 10);
  for (let v = 0; v < 2187; v++) {
    const rep = twistRep(v);
    for (let m = 0; m < 18; m++) { const c = cloneCubie(rep); applyMove(c, m); TW_M[v * 18 + m] = twistOf(c.co); }
  }
  for (let v = 0; v < 2048; v++) {
    const rep = flipRep(v);
    for (let m = 0; m < 18; m++) { const c = cloneCubie(rep); applyMove(c, m); FL_M[v * 18 + m] = flipOf(c.eo); }
  }
  for (let v = 0; v < 495; v++) {
    const rep = sliceRep(v);
    for (let m = 0; m < 18; m++) { const c = cloneCubie(rep); applyMove(c, m); SL_M[v * 18 + m] = sliceOf(c.ep); }
  }
  for (let v = 0; v < 40320; v++) {
    const rep = cpRep(v);
    for (let k = 0; k < 10; k++) { const c = cloneCubie(rep); applyMove(c, P2[k]); CP_M[v * 10 + k] = cpIndex(c.cp); }
  }
  for (let v = 0; v < 40320; v++) {
    const rep = epRep(v);
    for (let k = 0; k < 10; k++) { const c = cloneCubie(rep); applyMove(c, P2[k]); EP_M[v * 10 + k] = epIndex8(c.ep); }
  }
  for (let v = 0; v < 24; v++) {
    const rep = slicePermRep(v);
    for (let k = 0; k < 10; k++) { const c = cloneCubie(rep); applyMove(c, P2[k]); SP_M[v * 10 + k] = slicePerm(c.ep); }
  }
  CP_INV = new Uint16Array(40320 * 10);
  EP_INV = new Uint16Array(40320 * 10);
  SP_INV = new Uint16Array(24 * 10);
  for (let v = 0; v < 40320; v++) for (let k = 0; k < 10; k++) {
    CP_INV[CP_M[v * 10 + k] * 10 + k] = v;
    EP_INV[EP_M[v * 10 + k] * 10 + k] = v;
  }
  for (let v = 0; v < 24; v++) for (let k = 0; k < 10; k++) SP_INV[SP_M[v * 10 + k] * 10 + k] = v;
}

// Reverse BFS distance table over a pair of coordinates (a in [0,nA), b in [0,nB))
// with per-coordinate move tables of `moves` moves each. State index a*nB+b.
function buildDist(moveA: Uint16Array, moveB: Uint16Array, nA: number, nB: number, moves: number): Uint8Array {
  const n = nA * nB;
  const dist = new Uint8Array(n).fill(255);
  const q = new Int32Array(n);
  dist[0] = 0;
  q[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = q[head++];
    const d = dist[s] + 1;
    const a = (s / nB) | 0;
    const b = s % nB;
    const baseA = a * moves;
    const baseB = b * moves;
    for (let m = 0; m < moves; m++) {
      const ns = moveA[baseA + m] * nB + moveB[baseB + m];
      if (dist[ns] === 255) { dist[ns] = d; q[tail++] = ns; }
    }
  }
  return dist;
}
function buildDistanceTables(): void {
  TW_SL = buildDist(TW_M, SL_M, 2187, 495, 18);
  FL_SL = buildDist(FL_M, SL_M, 2048, 495, 18);
  TWFL = buildDist(TW_M, FL_M, 2187, 2048, 18);
  CP_SL = buildDist(CP_M, SP_M, 40320, 24, 10);
  EP_SL = buildDist(EP_M, SP_M, 40320, 24, 10);
}
function phase1Bound(tw: number, fl: number, sl: number): number {
  const a = TW_SL[tw * 495 + sl];
  const b = FL_SL[fl * 495 + sl];
  const c = TWFL[tw * 2048 + fl];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, derived from 3D geometry (not hand-written tables).
// A facelet is identified by its position (x,y,z) and outward normal; a rotation
// permutes facelet indices, and the face map follows from where face centres go.
// ---------------------------------------------------------------------------
function faceletGeom(face: number, r: number, c: number): number[] {
  // [x, y, z, nx, ny, nz]
  if (face === 0) return [c - 1, 1, r - 1, 0, 1, 0];       // U
  if (face === 1) return [1, 1 - r, 1 - c, 1, 0, 0];       // R
  if (face === 2) return [c - 1, 1 - r, 1, 0, 0, 1];       // F
  if (face === 3) return [c - 1, -1, 1 - r, 0, -1, 0];     // D
  if (face === 4) return [-1, 1 - r, c - 1, -1, 0, 0];     // L
  return [1 - c, 1 - r, -1, 0, 0, -1];                     // B
}
type RotFn = (p: number[]) => number[];
const ROT_ID: RotFn = (p) => [p[0], p[1], p[2]];
const ROT_X: RotFn = (p) => [p[1], -p[0], p[2]];   // U -> R, R -> D, D -> L, L -> U
const ROT_Y: RotFn = (p) => [p[0], -p[2], p[1]];   // U -> F, F -> D, D -> B, B -> U
function rotationData(rot: RotFn): { perm: Int16Array; faceMap: number[]; rho: number[] } {
  const keyToIdx = new Map<string, number>();
  for (let i = 0; i < 54; i++) {
    const g = faceletGeom((i / 9) | 0, ((i % 9) / 3) | 0, i % 3);
    keyToIdx.set(g.join(','), i);
  }
  const perm = new Int16Array(54);
  for (let i = 0; i < 54; i++) {
    const g = faceletGeom((i / 9) | 0, ((i % 9) / 3) | 0, i % 3);
    const rp = rot([g[0], g[1], g[2]]);
    const rn = rot([g[3], g[4], g[5]]);
    const j = keyToIdx.get([rp[0], rp[1], rp[2], rn[0], rn[1], rn[2]].join(','));
    if (j === undefined) throw new Error('rotation geometry failed');
    perm[j] = i;
  }
  // faceMap[newFace] = old face whose centre rotates onto the new face centre.
  const centres = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
  const faceMap = [0, 0, 0, 0, 0, 0];
  for (let nf = 0; nf < 6; nf++) {
    for (let of = 0; of < 6; of++) {
      const rc = rot(centres[of]);
      if (rc[0] === centres[nf][0] && rc[1] === centres[nf][1] && rc[2] === centres[nf][2]) { faceMap[nf] = of; break; }
    }
  }
  // rho[oldFace] = new face its colour now sits on (inverse of faceMap). Renaming
  // the colours of a rotated facelet string by rho re-labels it into the new
  // frame, so its centres match the face names again and it parses normally.
  const rho = [0, 0, 0, 0, 0, 0];
  for (let nf = 0; nf < 6; nf++) rho[faceMap[nf]] = nf;
  return { perm, faceMap, rho };
}
function rotateFacelets(s: string, perm: Int16Array): string {
  const out = new Array<string>(54);
  for (let j = 0; j < 54; j++) out[j] = s[perm[j]];
  return out.join('');
}
function renameFacelets(s: string, rho: number[]): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[i] = FACES[rho[FACES.indexOf(s[i])]];
  return out.join('');
}

// ---------------------------------------------------------------------------
// Search. One global node counter S; S.limit is the node budget for the work
// currently running (never a clock). Every candidate child evaluated counts.
// ---------------------------------------------------------------------------
interface Shared { nodes: number; limit: number; }
let probeCap = 3000; // nodes allowed per phase-2 probe

interface Endpoint { prefix: number[]; cp: number; ep: number; sp: number; }
interface P1State {
  depth: number; sp: number;
  rem: Int8Array; tw: Int32Array; fl: Int32Array; sl: Int32Array;
  face: Int8Array; nxt: Int8Array; path: Int8Array; ord: Int8Array;
}
function newP1State(c: Cubie, depth: number, dirIdx: number): P1State {
  const n = depth + 1;
  const st: P1State = {
    depth, sp: 1,
    rem: new Int8Array(n), tw: new Int32Array(n), fl: new Int32Array(n), sl: new Int32Array(n),
    face: new Int8Array(n), nxt: new Int8Array(n), path: new Int8Array(n), ord: new Int8Array(18),
  };
  st.rem[0] = depth;
  st.tw[0] = twistOf(c.co);
  st.fl[0] = flipOf(c.eo);
  st.sl[0] = sliceOf(c.ep);
  st.face[0] = -1;
  // Fixed move-iteration order for all directions (rotating it per direction
  // was tried and scored worse on the practice set).
  for (let k = 0; k < 18; k++) st.ord[k] = k;
  return st;
}
// Run the resumable phase-1 DFS until it yields maxEndpoints endpoints, the
// stack empties ('done'), or the node budget runs out ('budget'). Endpoints go
// to onEp synchronously. The DFS cursor is suspension-safe: a node limit
// suspends BEFORE an eligible child is consumed (never after advancing the
// parent cursor), and an endpoint is popped/marked consumed BEFORE the call
// yields, so changing only the slice size cannot change the ordered endpoint
// sequence. stopAfter, when given, ends the slice right after the endpoint
// that triggered it has been consumed.
function p1Step(st: P1State, dirCube: Cubie, S: Shared, onEp: (e: Endpoint) => void, maxEndpoints: number, stopAfter?: () => boolean): string {
  let eps = 0;
  while (st.sp > 0) {
    const i = st.sp - 1;
    const rem = st.rem[i];
    if (rem === 0) {
      if (st.tw[i] === 0 && st.fl[i] === 0 && st.sl[i] === 0) {
        const cc = cloneCubie(dirCube);
        for (let k = 0; k < st.depth; k++) applyMove(cc, st.path[k]);
        onEp({ prefix: Array.from(st.path.subarray(0, st.depth)), cp: cpIndex(cc.cp), ep: epIndex8(cc.ep), sp: slicePerm(cc.ep) });
        eps++;
        st.sp--; // consume the endpoint before yielding: a resume must not re-probe it
        if (eps >= maxEndpoints) return 'slice';
        if (stopAfter !== undefined && stopAfter()) return 'slice';
      } else {
        st.sp--;
      }
      continue;
    }
    if (st.nxt[i] === 0) {
      const h = phase1Bound(st.tw[i], st.fl[i], st.sl[i]);
      if (h > rem) { st.sp--; continue; }
    }
    if (st.nxt[i] < 18) {
      const m = st.ord[st.nxt[i]];
      const f = (m / 3) | 0;
      const lf = st.face[i];
      if (f === lf) { st.nxt[i]++; continue; }
      if (lf >= 0 && OPP[lf] === f && lf < f) { st.nxt[i]++; continue; }
      // Suspend before consuming this child: the cursor advances only once
      // the child is fully recorded on the stack below.
      if (S.nodes >= S.limit) return 'budget';
      st.nxt[i]++;
      S.nodes++;
      const j = st.sp;
      st.rem[j] = rem - 1;
      st.tw[j] = TW_M[st.tw[i] * 18 + m];
      st.fl[j] = FL_M[st.fl[i] * 18 + m];
      st.sl[j] = SL_M[st.sl[i] * 18 + m];
      st.face[j] = f;
      st.nxt[j] = 0;
      st.path[i] = m;
      st.sp++;
    } else {
      st.sp--;
    }
  }
  return 'done';
}

// Phase-2 IDA* over (cp, ep, sp) with the 10 phase-2 moves. Returns the
// shortest suffix up to maxLen, with a status that distinguishes a proof of
// no suffix ('exhausted') from an interruption ('probe-cap': the per-probe
// node cap; 'node-limit': the shared slice/global budget). Callers must not
// treat an interruption as a proof: an interrupted endpoint may still hold
// a suffix and deserves a bounded retry.
type Phase2Result = { suf: number[] | null; status: 'found' | 'exhausted' | 'probe-cap' | 'node-limit' };
function phase2(cp0: number, ep0: number, sp0: number, maxLen: number, S: Shared): Phase2Result {
  const lb = Math.max(CP_SL[cp0 * 24 + sp0], EP_SL[ep0 * 24 + sp0]);
  if (lb > maxLen) return { suf: null, status: 'exhausted' };
  const path = new Int8Array(20);
  let used = 0;
  let hit: 'probe-cap' | 'node-limit' | null = null;
  const dfs = (rem: number, cp: number, ep: number, sp: number, lastFace: number, plen: number): boolean => {
    if (rem === 0) return cp === 0 && ep === 0 && sp === 0;
    const h = Math.max(CP_SL[cp * 24 + sp], EP_SL[ep * 24 + sp]);
    if (h > rem) return false;
    for (let k = 0; k < 10; k++) {
      if (used >= probeCap) { hit = 'probe-cap'; return false; }
      if (S.nodes >= S.limit) { hit = 'node-limit'; return false; }
      const m = P2[k];
      const f = (m / 3) | 0;
      if (f === lastFace) continue;
      if (lastFace >= 0 && OPP[lastFace] === f && lastFace < f) continue;
      used++;
      S.nodes++;
      path[plen] = m;
      if (dfs(rem - 1, CP_M[cp * 10 + k], EP_M[ep * 10 + k], SP_M[sp * 10 + k], f, plen + 1)) return true;
      if (hit !== null) return false;
    }
    return false;
  };
  for (let d = lb; d <= maxLen; d++) {
    if (dfs(d, cp0, ep0, sp0, -1, 0)) return { suf: Array.from(path.subarray(0, d)), status: 'found' };
    if (hit !== null) return { suf: null, status: hit };
  }
  return { suf: null, status: 'exhausted' };
}

// Combine adjacent same-face turns (mod 4 quarters); drop identities.
function simplify(moves: number[]): number[] {
  const faces: number[] = [];
  const pows: number[] = [];
  for (const m of moves) {
    const f = (m / 3) | 0;
    const p = (m % 3) + 1;
    if (faces.length > 0 && faces[faces.length - 1] === f) {
      const np = (pows[pows.length - 1] + p) % 4;
      if (np === 0) { faces.pop(); pows.pop(); } else pows[pows.length - 1] = np;
    } else { faces.push(f); pows.push(p); }
  }
  return faces.map((f, i) => f * 3 + (pows[i] - 1));
}
function invertMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(((m / 3) | 0) * 3 + (2 - (m % 3)));
  }
  return out;
}
function verifyFacelets(facelets: string, moves: number[]): boolean {
  const c = faceletsToCubie(facelets);
  if (c === null) return false;
  for (const m of moves) applyMove(c, m);
  return isSolved(c);
}

// ---------------------------------------------------------------------------
// Per-cube solver: six directions sharing one incumbent.
// ---------------------------------------------------------------------------
interface Dir {
  cube: Cubie; faceMap: number[]; inv: boolean; idx: number;
  depth: number; maxDepth: number; st: P1State | null; done: boolean;
}
// A probe that deserves another look: 'probe-cap'/'node-limit' are
// interruptions (not proofs), 'lowcap' was exhausted under a smaller total
// length cap and may gain a suffix when the cap rises.
interface PendingProbe {
  key: number; ep: Endpoint; dirIdx: number;
  kind: 'probe-cap' | 'node-limit' | 'lowcap';
  allow: number; retries: number; score: number;
}
interface CubeSolver {
  facelets: string; dirs: Dir[]; best: number[] | null; bestLen: number;
  extended: boolean; S: Shared;
  work: number; dirCursor: number;
  pending: PendingProbe[]; pendingKeys: Set<number>;
  exhausted: Map<number, number>;
}
function makeSolver(facelets: string, S: Shared): CubeSolver {
  const axes = [rotationData(ROT_ID), rotationData(ROT_X), rotationData(ROT_Y)];
  const dirs: Dir[] = [];
  for (const ax of axes) {
    const rc = faceletsToCubie(renameFacelets(rotateFacelets(facelets, ax.perm), ax.rho));
    if (rc === null) throw new Error('unparseable cube');
    const lb = phase1Bound(twistOf(rc.co), flipOf(rc.eo), sliceOf(rc.ep));
    dirs.push({ cube: rc, faceMap: ax.faceMap, inv: false, idx: dirs.length, depth: lb, maxDepth: 12, st: null, done: false });
    const inv = invertCubie(rc);
    const lbi = phase1Bound(twistOf(inv.co), flipOf(inv.eo), sliceOf(inv.ep));
    dirs.push({ cube: inv, faceMap: ax.faceMap, inv: true, idx: dirs.length, depth: lbi, maxDepth: 12, st: null, done: false });
  }
  return { facelets, dirs, best: null, bestLen: 31, extended: false, S, work: 0, dirCursor: 0, pending: [], pendingKeys: new Set(), exhausted: new Map() };
}
function finishSolution(prefix: number[], suffix: number[], d: Dir): number[] {
  let moves = prefix.concat(suffix);
  if (d.inv) moves = invertMoves(moves);
  const mapped = moves.map((m) => d.faceMap[(m / 3) | 0] * 3 + (m % 3));
  return simplify(mapped);
}
const P2_SET = new Set(P2);
// Numeric key for an endpoint state in one direction: ((dir*40320+cp)*40320+ep)*24+sp.
function endpointKey(dirIdx: number, cp: number, ep: number, sp: number): number {
  return ((dirIdx * 40320 + cp) * 40320 + ep) * 24 + sp;
}
// The longest raw suffix phase 2 may search for this endpoint. The incumbent
// is the SIMPLIFIED length, but the raw prefix+suffix can merge at the phase
// boundary (e.g. prefix ending R + suffix starting R2 combine to R'), saving
// up to 2 moves in one boundary pair; the raw bound is widened by 2 so a
// merge that beats the incumbent is not cut off. The acceptance check below
// still enforces the simplified length against totalCap.
function probeAllow(sv: CubeSolver, ep: Endpoint, totalCap: number): number {
  return Math.min(sv.bestLen - 1 - ep.prefix.length + 2, totalCap - ep.prefix.length + 2, 18);
}
// Queue an endpoint for a bounded retry/reconsideration. Deduplicated by
// (state, direction, prefix length); when full, only a more promising entry
// (shorter prefix + lower phase-2 bound) displaces the worst one.
function queuePending(sv: CubeSolver, p: PendingProbe): void {
  if (sv.pendingKeys.has(p.key)) return;
  if (sv.pending.length >= 512) {
    let worst = 0;
    for (let i = 1; i < sv.pending.length; i++) if (sv.pending[i].score > sv.pending[worst].score) worst = i;
    if (p.score >= sv.pending[worst].score) return;
    sv.pendingKeys.delete(sv.pending[worst].key);
    sv.pending.splice(worst, 1);
  }
  sv.pending.push(p);
  sv.pendingKeys.add(p.key);
}
// Bounded retry pass, run at the start of each improve() call for this cube:
// interrupted endpoints get a fresh slice (and a raised probe cap when the
// probe cap stopped them); endpoints exhausted under a smaller total cap are
// reconsidered only once the cap has actually grown past their recorded
// allowance. A cube with no answer yet gets a larger retry budget.
function drainPending(sv: CubeSolver, totalCap: number): void {
  if (sv.pending.length === 0) return;
  const S = sv.S;
  let budget = sv.best === null ? 12 : 6;
  sv.pending.sort((a, b) => a.score - b.score);
  while (budget > 0 && sv.pending.length > 0) {
    if (S.nodes >= S.limit) break;
    // Take the most promising entry that can actually gain from a retry now:
    // a 'lowcap' entry only when the current cap allows a longer suffix.
    let take = -1;
    for (let i = 0; i < sv.pending.length; i++) {
      const p = sv.pending[i];
      if (p.kind === 'lowcap' && probeAllow(sv, p.ep, totalCap) <= p.allow) continue;
      take = i;
      break;
    }
    if (take < 0) break;
    const p = sv.pending.splice(take, 1)[0];
    sv.pendingKeys.delete(p.key);
    budget--;
    const d = sv.dirs[p.dirIdx];
    const savedCap = probeCap;
    if (p.kind === 'probe-cap') probeCap = Math.max(probeCap, 20000);
    probeEndpoint(sv, d, p.ep, totalCap, p);
    probeCap = savedCap;
  }
}
function probeEndpoint(sv: CubeSolver, d: Dir, ep: Endpoint, totalCap: number, retry?: PendingProbe): void {
  const allow = probeAllow(sv, ep, totalCap);
  if (allow < 0) return;
  // Prefer the earlier split: when the prefix ends in a phase-2-legal move,
  // the same route was already searched from the parent endpoint (one move
  // earlier), where the suffix allowance was at least one larger. If that
  // parent probe ran to exhaustion with enough allowance, this endpoint
  // cannot add anything. (A parent probe that was interrupted records
  // nothing, so capped probes are never treated as exhausted routes.)
  if (ep.prefix.length > 0) {
    const last = ep.prefix[ep.prefix.length - 1];
    if (P2_SET.has(last)) {
      const k = P2.indexOf(last);
      const parentKey = endpointKey(d.idx, CP_INV[ep.cp * 10 + k], EP_INV[ep.ep * 10 + k], SP_INV[ep.sp * 10 + k]);
      const rec = sv.exhausted.get(parentKey);
      if (rec !== undefined && rec >= allow + 1) return;
    }
  }
  const lb2 = Math.max(CP_SL[ep.cp * 24 + ep.sp], EP_SL[ep.ep * 24 + ep.sp]);
  if (lb2 > allow) return;
  const r = phase2(ep.cp, ep.ep, ep.sp, allow, sv.S);
  if (r.suf !== null) {
    const cand = finishSolution(ep.prefix, r.suf, d);
    if (cand.length < sv.bestLen && cand.length <= totalCap && verifyFacelets(sv.facelets, cand)) {
      sv.best = cand;
      sv.bestLen = cand.length;
    }
    return;
  }
  const key = endpointKey(d.idx, ep.cp, ep.ep, ep.sp) * 32 + ep.prefix.length;
  const retries = retry !== undefined ? retry.retries + 1 : 0;
  if (r.status === 'exhausted') {
    const ekey = endpointKey(d.idx, ep.cp, ep.ep, ep.sp);
    const prev = sv.exhausted.get(ekey);
    if (prev === undefined || allow > prev) sv.exhausted.set(ekey, allow);
    if (sv.exhausted.size > 4096) sv.exhausted.delete(sv.exhausted.keys().next().value);
    // Reconsider once the total cap rises past this allowance.
    if (totalCap < 30 && retries < 2) {
      queuePending(sv, { key, ep, dirIdx: d.idx, kind: 'lowcap', allow, retries, score: ep.prefix.length + lb2 });
    }
    return;
  }
  // Interrupted, not proved: bounded retry (at most two retries per endpoint).
  if (retries < 2) {
    queuePending(sv, { key, ep, dirIdx: d.idx, kind: r.status, allow, retries, score: ep.prefix.length + lb2 });
  }
}
// Spend up to sliceNodes improving this cube; stop when bestLen <= stopLen or
// the total length cap totalCap cannot be beaten. Resumable across calls.
function improve(sv: CubeSolver, sliceNodes: number, stopLen: number, totalCap: number): void {
  const S = sv.S;
  const savedLimit = S.limit;
  S.limit = Math.min(S.nodes + sliceNodes, TOTAL_NODES);
  const startNodes = S.nodes;
  drainPending(sv, totalCap);
  while (S.nodes < S.limit && sv.bestLen > stopLen) {
    let any = false;
    // Rotate the directions from the persisted cursor: each call restarts
    // after the direction it last worked on, so an expensive early direction
    // cannot eat every slice before the later ones get a turn.
    for (let k = 0; k < sv.dirs.length; k++) {
      const di = (sv.dirCursor + k) % sv.dirs.length;
      const d = sv.dirs[di];
      if (d.done) continue;
      if (S.nodes >= S.limit || sv.bestLen <= stopLen) break;
      if (d.st === null) {
        if (d.depth > d.maxDepth) { d.done = true; continue; }
        d.st = newP1State(d.cube, d.depth, d.idx);
      }
      any = true;
      sv.dirCursor = (di + 1) % sv.dirs.length;
      const status = p1Step(d.st, d.cube, S, (ep) => probeEndpoint(sv, d, ep, totalCap), 120, () => sv.bestLen <= stopLen);
      if (status === 'done') {
        d.st = null;
        d.depth++;
        if (d.depth > d.maxDepth) d.done = true;
      }
      if (status === 'budget') break;
    }
    // If every direction has finished depth 12, activate the depth-13
    // extension right now, before the slice budget can end the call and the
    // outer open-filter can exclude the cube while its extension is pending.
    if (!sv.extended && sv.dirs.every((d) => d.depth > 12)) {
      sv.extended = true;
      for (const d of sv.dirs) { d.maxDepth = 13; d.done = false; }
    }
    if (!any) {
      if (!sv.extended) {
        sv.extended = true;
        for (const d of sv.dirs) { d.maxDepth = 13; d.done = false; }
        continue;
      }
      break;
    }
  }
  sv.work += S.nodes - startNodes;
  S.limit = savedLimit;
}
// Last-resort fallback: one direction, generous probe cap, total length <= 30.
// Rescue runs on direction 0 only, so the ordinary six-direction search state
// is snapshotted first and restored afterwards: without the restore, rescue
// would permanently disable five directions and reset the sixth, losing the
// stage-2 search state. The shared incumbent (and any solution rescue finds)
// is deliberately NOT restored.
function rescue(sv: CubeSolver): void {
  const savedCap = probeCap;
  probeCap = 200000;
  const savedDirs = sv.dirs.map((d) => ({ done: d.done, depth: d.depth, maxDepth: d.maxDepth, st: d.st }));
  const savedExtended = sv.extended;
  const savedCursor = sv.dirCursor;
  for (const d of sv.dirs) d.done = d !== sv.dirs[0];
  sv.dirs[0].depth = phase1Bound(twistOf(sv.dirs[0].cube.co), flipOf(sv.dirs[0].cube.eo), sliceOf(sv.dirs[0].cube.ep));
  sv.dirs[0].maxDepth = 12;
  sv.dirs[0].st = null;
  sv.extended = true;
  improve(sv, 5000000, 30, 30);
  sv.dirs.forEach((d, i) => { d.done = savedDirs[i].done; d.depth = savedDirs[i].depth; d.maxDepth = savedDirs[i].maxDepth; d.st = savedDirs[i].st; });
  sv.extended = savedExtended;
  sv.dirCursor = savedCursor;
  probeCap = savedCap;
}

// ---------------------------------------------------------------------------
// Budgets (node counts, tuned from cold-run measurements on this machine).
// ---------------------------------------------------------------------------
const TOTAL_NODES = 120000000;
const STAGE1_NODES = 400000;
const STAGE2_SLICE = 300000;

// "No answer yet" (best === null) is serialized as an empty file, which is
// byte-distinct from a verified zero-move solution (a single '\n'): a failed
// solve must never be mistaken for a solved cube. Both parse to zero moves,
// so the empty file still counts as an answered instance worth 0 points.
const writtenBest = new Map<string, number[] | null>();
const madeDirs = new Set<string>();
function writeSolution(outDir: string, id: string, sv: CubeSolver): void {
  if (writtenBest.get(id) === sv.best) return; // unchanged since last write
  if (!madeDirs.has(id)) { mkdirSync(join(outDir, id), { recursive: true }); madeDirs.add(id); }
  const text = sv.best === null ? '' : sv.best.map((m) => MOVE_NAMES[m]).join(' ') + '\n';
  writeFileSync(join(outDir, id, 'solution.txt'), text);
  writtenBest.set(id, sv.best);
}
function main(): void {
  buildMoveTables();
  buildCoordMoveTables();
  buildDistanceTables();
  const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const S: Shared = { nodes: 0, limit: TOTAL_NODES };
  // Only entries that actually hold a cube.txt are instances; a stray file
  // in the input root must not crash the run before any output is written.
  const ids = readdirSync(IN).sort().filter((id) => {
    try { return statSync(join(IN, id, 'cube.txt')).isFile(); } catch { return false; }
  });
  const solvers: { id: string; sv: CubeSolver; idx: number }[] = [];
  for (const id of ids) {
    const facelets = readFileSync(join(IN, id, 'cube.txt'), 'utf8').trim();
    solvers.push({ id, sv: makeSolver(facelets, S), idx: solvers.length });
  }
  // Stage 1: a verified solution of at most 22 moves for every cube.
  for (const { sv } of solvers) improve(sv, STAGE1_NODES, 22, 22);
  // Write the fallbacks immediately: if the run is ever cut short, the best
  // solutions found so far are already on disk.
  for (const { id, sv } of solvers) writeSolution(OUT, id, sv);
  // Rescue BEFORE improvement: fund a solution for every cube that still
  // lacks one, so stage 2 cannot starve rescue of nodes. Unused rescue
  // nodes stay in the shared counter and flow into the improvement pool.
  for (const { id, sv } of solvers) if (sv.best === null) { rescue(sv); writeSolution(OUT, id, sv); }
  // Stage 2: round-robin improvement, worst cube first, until the budget ends.
  // Unresolved cubes first; then longest incumbent; then least work received,
  // so a tie cannot let one cube keep winning slices while others get none.
  // A rotating cursor breaks any remaining persistent tie.
  let guard = 0;
  let rr = 0;
  while (S.nodes < TOTAL_NODES && guard++ < 100000) {
    const open = solvers.filter(({ sv }) => sv.bestLen > 14 && sv.dirs.some((d) => !d.done));
    if (open.length === 0) break;
    open.sort((a, b) => {
      const ua = a.sv.best === null ? 0 : 1;
      const ub = b.sv.best === null ? 0 : 1;
      if (ua !== ub) return ua - ub;
      if (a.sv.bestLen !== b.sv.bestLen) return b.sv.bestLen - a.sv.bestLen;
      if (a.sv.work !== b.sv.work) return a.sv.work - b.sv.work;
      return 0;
    });
    let end = 1;
    while (end < open.length && (open[end].sv.best === null) === (open[0].sv.best === null) && open[end].sv.bestLen === open[0].sv.bestLen && open[end].sv.work === open[0].sv.work) end++;
    let pick = open[0];
    let bestPos = Infinity;
    for (let i = 0; i < end; i++) {
      const pos = (open[i].idx - rr + solvers.length) % solvers.length;
      if (pos < bestPos) { bestPos = pos; pick = open[i]; }
    }
    rr = (pick.idx + 1) % solvers.length;
    improve(pick.sv, STAGE2_SLICE, 14, 30);
    writeSolution(OUT, pick.id, pick.sv);
  }
  // Rescue anything still unsolved (defensive: normally rescue already ran
  // before stage 2, so this only spends budget stage 2 left unused).
  for (const { id, sv } of solvers) if (sv.best === null) { rescue(sv); writeSolution(OUT, id, sv); }
  for (const { id, sv } of solvers) writeSolution(OUT, id, sv);
}
main();
