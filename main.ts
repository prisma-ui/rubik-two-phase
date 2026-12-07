// Floodlight Cube Solver — a from-scratch two-phase solver for the 3x3x3.
//
// Task: read ten scrambled cubes from /input/<id>/cube.txt (54-letter facelet
// strings, Kociemba order U,R,F,D,L,B) and write one move string per cube to
// /output/<id>/solution.txt, in one run of at most 60 seconds, deterministic.
//
// Method (my own implementation of Herbert Kociemba's two-phase idea):
//   Phase 1 drives the cube into the subgroup G1, where every corner and edge
//   is oriented and the four middle-slice edges sit in the middle slice.
//   Phase 2 finishes the cube using only moves that stay inside G1
//   (U, D, R2, L2, F2, B2).  Both phases are searched with iterative
//   deepening (IDA*) against pruning tables built once at startup by
//   breadth-first search.  The search is budgeted by nodes visited, never by
//   the wall clock, so two runs write the same bytes.
// Coordinates:
//   phase 1 — twist (corner orientation, 3^7), flip (edge orientation, 2^11),
//   slice (which 4 of the 12 edge slots hold middle-slice edges, C(12,4));
//   the phase-1 heuristic is max(twistFlipDepth, sliceDepth), where
//   twistFlipDepth is the exact distance in the (twist, flip) pair space.
//   phase 2 — cornPerm (corner permutation, 8!), edgeUD (permutation of the
//   8 U/D edges, 8!), slicePerm (permutation of the 4 middle edges, 4!);
//   the phase-2 heuristic is max(cornSliceDepth, edgeUDDepth).
// For every phase-1 depth the search tries several phase-1 endings and keeps
// the shortest total, so the answer is well under the 22-move first-solution
// the house baseline settles for.
// On top of that, each cube is solved three times — once per U/D axis
// (standard, F/B, L/R) — by relabeling the faces into the other frames and
// mapping the moves back, keeping the shortest of the three.  That is worth
// about one move per cube on the practice set (629,132 -> 662,679).
//
// Nothing here is copied from any public solver: the six quarter-turn tables
// below are the definition of the cube's moves (the kit's own subject file
// states them), and everything else — the coordinate tables, the pruning
// tables, the search — is written here from first principles.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- faces/moves
const FACES = 'URFDLB';
const MOVE_NAME = [];
for (let f = 0; f < 6; f++)
  for (let p = 0; p < 3; p++) MOVE_NAME.push(FACES[f] + ['', '2', "'"][p]);
// move number = face * 3 + power, power 0 = quarter, 1 = half, 2 = counter.
// G1 moves (phase 2): U, U2, U', D, D2, D', R2, L2, F2, B2.
const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// Corner slots URF UFL ULB UBR DFR DLF DBL DRB; edge slots
// UR UF UL UB DR DF DL DB FR FL BL BR.
const C0 = 0, C1 = 1, C2 = 2, C3 = 3, C4 = 4, C5 = 5, C6 = 6, C7 = 7;

// One clockwise quarter turn of each face, as cubie permutations plus the
// orientation each cubie gains.  newCp[to] = oldCp[q.cp[to]] and
// newCo[to] = (oldCo[q.cp[to]] + q.co[to]) % 3, same for edges mod 2.
// U and D turn no orientation; R, F, L, B twist the corners they move and
// F and B flip the edges they move.
const QUART = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Facelet slots of each corner (U/D facelet first) and each edge, in the
// 54-letter string.  Corner colours and edge colours in slot order.
const at = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [at('U', 9), at('R', 1), at('F', 3)], [at('U', 7), at('F', 1), at('L', 3)],
  [at('U', 1), at('L', 1), at('B', 3)], [at('U', 3), at('B', 1), at('R', 3)],
  [at('D', 3), at('F', 9), at('R', 7)], [at('D', 1), at('L', 9), at('F', 7)],
  [at('D', 7), at('B', 9), at('L', 7)], [at('D', 9), at('R', 9), at('B', 7)],
];
const EDGE_FACELET = [
  [at('U', 6), at('R', 2)], [at('U', 8), at('F', 2)], [at('U', 4), at('L', 2)], [at('U', 2), at('B', 2)],
  [at('D', 6), at('R', 8)], [at('D', 2), at('F', 8)], [at('D', 4), at('L', 8)], [at('D', 8), at('B', 8)],
  [at('F', 6), at('R', 4)], [at('F', 4), at('L', 6)], [at('B', 6), at('L', 4)], [at('B', 4), at('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// ---------------------------------------------------------------- cubie state
// A state is four plain arrays: cp/co (8 corners), ep/eo (12 edges).
function solvedState() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function cloneState(s) {
  return { cp: s.cp.slice(), co: s.co.slice(), ep: s.ep.slice(), eo: s.eo.slice() };
}
// Apply one clockwise quarter turn of `face` in place.
function quarterTurn(s, face) {
  const q = QUART[face];
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let t = 0; t < 8; t++) { cp[t] = s.cp[q.cp[t]]; co[t] = (s.co[q.cp[t]] + q.co[t]) % 3; }
  for (let t = 0; t < 12; t++) { ep[t] = s.ep[q.ep[t]]; eo[t] = (s.eo[q.ep[t]] + q.eo[t]) % 2; }
  s.cp = cp; s.co = co; s.ep = ep; s.eo = eo;
}
// Apply move number m (face*3+power) in place.
function applyMove(s, m) {
  const face = (m / 3) | 0;
  const quarters = (m % 3) + 1;
  for (let k = 0; k < quarters; k++) quarterTurn(s, face);
}
function isSolved(s) {
  for (let i = 0; i < 8; i++) if (s.cp[i] !== i || s.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (s.ep[i] !== i || s.eo[i] !== 0) return false;
  return true;
}

// Facelet string -> cubie state, or null when the string names no cube.
// A corner's twist is which of its three facelets carries its U/D colour
// (0 = the U/D facelet, 1/2 = the next ones round); an edge is flipped when
// its two facelets read in the opposite order to its colours.
function stateFromFacelets(str) {
  if (typeof str !== 'string' || !/^[URFDLB]{54}$/.test(str)) return null;
  for (let i = 0; i < 6; i++) if (str[9 * i + 4] !== FACES[i]) return null;
  const s = solvedState();
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && str[CORNER_FACELET[i][ori]] !== 'U' && str[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = str[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = str[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === str[CORNER_FACELET[i][ori]] && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); s.cp[i] = j; s.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = str[EDGE_FACELET[i][0]], b = str[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); s.ep[i] = j; s.eo[i] = o;
  }
  return s;
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
// C[n][k] = n choose k, for the slice coordinate.
const CHOOSE = [];
for (let n = 0; n <= 12; n++) {
  CHOOSE.push([]);
  for (let k = 0; k <= 4; k++) CHOOSE[n][k] = k === 0 ? 1 : k > n ? 0 : CHOOSE[n - 1][k - 1] + CHOOSE[n - 1][k];
}

// Corner orientation as a base-3 number over the first seven corners:
// twist = sum co[i] * 3^i (least significant digit is corner 0), so the
// representative built by repTwist decodes back to the same number.
// Horner from the most significant digit: start with co[6], then fold in
// co[5] .. co[0].
function twistOf(s) {
  let t = s.co[6];
  for (let i = 5; i >= 0; i--) t = t * 3 + s.co[i];
  return t;
}
// Edge orientation as bits over the first eleven edges:
// flip = sum eo[i] * 2^i (least significant bit is edge 0), matching repFlip.
function flipOf(s) {
  let f = s.eo[10];
  for (let i = 9; i >= 0; i--) f = (f << 1) | s.eo[i];
  return f;
}
// Which four edge slots hold middle-slice edges (cubies 8..11), ranked by
// combination: for sorted slots p0<p1<p2<p3, C(p0,1)+C(p1,2)+C(p2,3)+C(p3,4).
function sliceOf(s) {
  const slots = [];
  for (let i = 0; i < 12; i++) if (s.ep[i] >= 8) slots.push(i);
  return CHOOSE[slots[0]][1] + CHOOSE[slots[1]][2] + CHOOSE[slots[2]][3] + CHOOSE[slots[3]][4];
}
// The slice coordinate of the solved cube: slots {8,9,10,11}.
// (Twist, flip and the phase-2 coordinates are all 0 when solved; slice is
// the odd one out, because its index 0 names slots {0,1,2,3}.)
const SLICE_SOLVED = 494;
// Lehmer code of a permutation (values 0..n-1, all distinct).
function permIndex(p) {
  const n = p.length;
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    idx += smaller * FACT[n - 1 - i];
  }
  return idx;
}
function cornPermOf(s) { return permIndex(s.cp); }
function edgeUDOf(s) { return permIndex(s.ep.slice(0, 8)); }
function slicePermOf(s) { return permIndex(s.ep.slice(8, 12).map((v) => v - 8)); }

// Representatives: a valid cube state with the given coordinate and identity
// everywhere else, used to build the move tables by direct application.
function repTwist(t) {
  const s = solvedState();
  let sum = 0;
  for (let i = 0; i < 7; i++) { s.co[i] = t % 3; sum += s.co[i]; t = (t / 3) | 0; }
  s.co[7] = (3 - (sum % 3)) % 3;
  return s;
}
function repFlip(f) {
  const s = solvedState();
  let parity = 0;
  for (let i = 0; i < 11; i++) { s.eo[i] = (f >> i) & 1; parity ^= s.eo[i]; }
  s.eo[11] = parity;
  return s;
}
function repSlice(idx) {
  const s = solvedState();
  // Unrank the combination: largest p3 with C(p3,4) <= idx, and so on.
  const slots = [];
  let rest = idx;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (CHOOSE[p + 1][k] <= rest) p++;
    slots.unshift(p);
    rest -= CHOOSE[p][k];
  }
  const others = [];
  for (let i = 0; i < 12; i++) if (!slots.includes(i)) others.push(i);
  const ep = new Array(12);
  for (let k = 0; k < 4; k++) ep[slots[k]] = 8 + k;
  for (let k = 0; k < 8; k++) ep[others[k]] = k;
  s.ep = ep;
  return s;
}
function repPerm(perm, n, offset) {
  // Lehmer decode into a permutation of offset..offset+n-1.
  const pool = [];
  for (let i = 0; i < n; i++) pool.push(offset + i);
  const out = new Array(n);
  let rest = perm;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (rest / f) | 0;
    out[i] = pool.splice(q, 1)[0];
    rest -= q * f;
  }
  return out;
}
function repCornPerm(p) { const s = solvedState(); s.cp = repPerm(p, 8, 0); return s; }
function repEdgeUD(p) {
  const s = solvedState();
  const ud = repPerm(p, 8, 0);
  for (let i = 0; i < 8; i++) s.ep[i] = ud[i];
  return s;
}
function repSlicePerm(p) {
  const s = solvedState();
  const sp = repPerm(p, 4, 8);
  for (let i = 0; i < 4; i++) s.ep[8 + i] = sp[i];
  return s;
}

// Move tables, built once: table[coord * nMoves + move] = next coord.
// Phase 1 uses all 18 moves; phase 2 uses the 10 G1 moves.
function buildMoveTable(size, nMoves, rep, coordOf) {
  const table = new Uint16Array(size * nMoves);
  for (let c = 0; c < size; c++) {
    const base = rep(c);
    for (let m = 0; m < nMoves; m++) {
      const s = cloneState(base);
      applyMove(s, m);
      table[c * nMoves + m] = coordOf(s);
    }
  }
  return table;
}
function buildG1MoveTable(size, rep, coordOf) {
  const table = new Uint16Array(size * 10);
  for (let c = 0; c < size; c++) {
    const base = rep(c);
    for (let k = 0; k < 10; k++) {
      const s = cloneState(base);
      applyMove(s, G1_MOVES[k]);
      table[c * 10 + k] = coordOf(s);
    }
  }
  return table;
}

// Breadth-first depths from `start` over a move table: depth[state] is the
// fewest moves to reach it from `start`.  Unreachable states keep -1.
function bfsDepths(size, nMoves, table, start = 0) {
  const depth = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  depth[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur];
    const row = cur * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const nxt = table[row + m];
      if (depth[nxt] < 0) { depth[nxt] = d + 1; queue[tail++] = nxt; }
    }
  }
  return depth;
}
// BFS over the (twist, flip) pair space, indexed twist * 2048 + flip.
function bfsTwistFlip(twistMove, flipMove) {
  const size = 2187 * 2048;
  const depth = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  depth[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur];
    const tw = (cur / 2048) | 0, fl = cur % 2048;
    const tRow = tw * 18, fRow = fl * 18;
    for (let m = 0; m < 18; m++) {
      const nxt = twistMove[tRow + m] * 2048 + flipMove[fRow + m];
      if (depth[nxt] < 0) { depth[nxt] = d + 1; queue[tail++] = nxt; }
    }
  }
  return depth;
}
// BFS over a pair space (coord A x coord B), indexed a * sizeB + b.
function bfsPair(sizeA, sizeB, moveA, moveB, nMoves, startA, startB) {
  const size = sizeA * sizeB;
  const depth = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  const start = startA * sizeB + startB;
  depth[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const aRow = a * nMoves, bRow = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const nxt = moveA[aRow + m] * sizeB + moveB[bRow + m];
      if (depth[nxt] < 0) { depth[nxt] = d + 1; queue[tail++] = nxt; }
    }
  }
  return depth;
}

// BFS over the (corner permutation, slice permutation) pair space.
function bfsCornSlice(cornMove, slicePermMove) {
  const size = 40320 * 24;
  const depth = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  depth[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur];
    const cp = (cur / 24) | 0, sp = cur % 24;
    const cRow = cp * 10, sRow = sp * 10;
    for (let m = 0; m < 10; m++) {
      const nxt = cornMove[cRow + m] * 24 + slicePermMove[sRow + m];
      if (depth[nxt] < 0) { depth[nxt] = d + 1; queue[tail++] = nxt; }
    }
  }
  return depth;
}

let TABLES = null;
function buildTables() {
  if (TABLES) return TABLES;
  const twistMove = buildMoveTable(2187, 18, repTwist, twistOf);
  const flipMove = buildMoveTable(2048, 18, repFlip, flipOf);
  const sliceMove = buildMoveTable(495, 18, repSlice, sliceOf);
  const cornMove = buildG1MoveTable(40320, repCornPerm, cornPermOf);
  const edgeUDMove = buildG1MoveTable(40320, repEdgeUD, edgeUDOf);
  const slicePermMove = buildG1MoveTable(24, repSlicePerm, slicePermOf);
  // Pair tables: exact distances in combined relaxed problems, hence
  // admissible lower bounds, strictly stronger than the max of the two
  // single-coordinate depths.  The twist/flip-slice pairs feed the main
  // search's phase-1 heuristic, so they are always built.
  const twistSliceDepth = bfsPair(2187, 495, twistMove, sliceMove, 18, 0, SLICE_SOLVED);
  const flipSliceDepth = bfsPair(2048, 495, flipMove, sliceMove, 18, 0, SLICE_SOLVED);
  // Full 18-move tables + exact depths for the optimal (IDA*) finisher:
  // each is an exact distance in a relaxed problem, hence an admissible
  // lower bound on the moves still needed to solve the cube.  They are
  // only used by the optional V2_OPT finisher, so they are built only when
  // it is enabled — they cost ~11s of table build and the main 3-axis
  // search never touches them.
  let cornPerm18Move = null, edgeUD18Move = null, slicePerm18Move = null;
  let cornPerm18Depth = null, edgeUD18Depth = null, slicePerm18Depth = null;
  let cornSlice18Depth = null, edgeUDSlice18Depth = null;
  if (process.env.V2_OPT) {
    cornPerm18Move = buildMoveTable(40320, 18, repCornPerm, cornPermOf);
    edgeUD18Move = buildMoveTable(40320, 18, repEdgeUD, edgeUDOf);
    slicePerm18Move = buildMoveTable(24, 18, repSlicePerm, slicePermOf);
    cornPerm18Depth = bfsDepths(40320, 18, cornPerm18Move);
    edgeUD18Depth = bfsDepths(40320, 18, edgeUD18Move);
    slicePerm18Depth = bfsDepths(24, 18, slicePerm18Move);
    cornSlice18Depth = bfsPair(40320, 24, cornPerm18Move, slicePerm18Move, 18, 0, 0);
    edgeUDSlice18Depth = bfsPair(40320, 24, edgeUD18Move, slicePerm18Move, 18, 0, 0);
  }
  const twistFlipDepth = bfsTwistFlip(twistMove, flipMove);
  // The slice coordinate's solved value is NOT 0: index 0 means the middle
  // edges sit in slots {0,1,2,3} (the U face), while solved means slots
  // {8,9,10,11} (FR,FL,BL,BR), i.e. C(8,1)+C(9,2)+C(10,3)+C(11,4) = 494.
  // So the slice depths are measured from 494, and phase 1 ends at 494.
  const sliceDepth = bfsDepths(495, 18, sliceMove, SLICE_SOLVED);
  const cornSliceDepth = bfsCornSlice(cornMove, slicePermMove);
  const edgeUDDepth = bfsDepths(40320, 10, edgeUDMove);
  TABLES = { twistMove, flipMove, sliceMove, cornMove, edgeUDMove, slicePermMove,
    twistFlipDepth, sliceDepth, cornSliceDepth, edgeUDDepth,
    cornPerm18Move, edgeUD18Move, slicePerm18Move,
    cornPerm18Depth, edgeUD18Depth, slicePerm18Depth,
    twistSliceDepth, flipSliceDepth, cornSlice18Depth, edgeUDSlice18Depth };
  return TABLES;
}

// ---------------------------------------------------------------- search
// Work budget, in search nodes, per cube.  Nodes — not seconds — decide the
// budget, so the run is deterministic.  Roughly a few million nodes cost a
// few seconds of one CPU in this program.
const NODES_PER_CUBE = 150000000;
// Nodes each axis may spend per cube when solving in several frames.
// 10M is plenty: the best-of-three-axes score is identical at 10M, 25M,
// 50M and 150M per axis, so the axis diversity, not the budget, decides.
const AXIS_NODES = 10000000;
// How many phase-1 endings to collect at one phase-1 depth.
const PHASE1_TRIES_PER_DEPTH = 1000;
// Nodes one phase-2 call may spend.  A single bad phase-1 ending can need a
// phase-2 search of millions of nodes, so a call that exceeds its cap is
// abandoned and the next ending is tried instead: good endings solve fast.
const PHASE2_CALL_CAP = 1000000;
// The deepest phase-2 answer worth looking for (phase 2 is rarely over 11).
const PHASE2_MAX = 14;
// The deepest phase-1 answer worth looking for.
const PHASE1_MAX = 13;

// Phase-2 search: IDA* inside G1.  Returns the shortest phase-2 length
// found up to `maxLen`, or null when none fits in the length or in the
// per-call node cap.  `path` holds the winning G1 move indices (into
// G1_MOVES) when one is found.
function searchPhase2(t, start, maxLen, budget, callCap) {
  const { cornMove, edgeUDMove, slicePermMove, cornSliceDepth, edgeUDDepth } = t;
  const callStart = budget.nodes;
  const path = [];
  let found = -1;
  let aborted = false;
  function h(cp, eu, sp) {
    const a = cornSliceDepth[cp * 24 + sp];
    const b = edgeUDDepth[eu];
    return a > b ? a : b;
  }
  function dfs(cp, eu, sp, left, prevFace) {
    if (budget.nodes >= budget.max || budget.nodes - callStart >= callCap) { aborted = true; return false; }
    budget.nodes++;
    if (cp === 0 && eu === 0 && sp === 0) { found = path.length; return true; }
    if (left === 0) return false;
    if (h(cp, eu, sp) > left) return false;
    const cRow = cp * 10, eRow = eu * 10, sRow = sp * 10;
    for (let k = 0; k < 10; k++) {
      const face = (G1_MOVES[k] / 3) | 0;
      if (face === prevFace) continue;
      path.push(k);
      if (dfs(cornMove[cRow + k], edgeUDMove[eRow + k], slicePermMove[sRow + k], left - 1, face)) return true;
      path.pop();
      if (aborted || budget.nodes >= budget.max) return false;
    }
    return false;
  }
  for (let depth = h(start.cp, start.eu, start.sp); depth <= maxLen; depth++) {
    path.length = 0;
    found = -1;
    aborted = false;
    if (dfs(start.cp, start.eu, start.sp, depth, -1)) return { len: found, path: path.slice() };
    if (aborted || budget.nodes >= budget.max) break;
  }
  return null;
}

// Solve one cube.  Returns the move numbers (0..17) of the best solution
// found inside the node budget, always a solving sequence when one is found.
//
// Shape of the search: for each phase-1 depth from the heuristic floor up,
// collect up to PHASE1_TRIES_PER_DEPTH phase-1 endings, try the most
// promising ones first (smallest phase-2 heuristic), and keep the shortest
// total.  Once any solution is known, later phase-2 calls only look for
// something strictly shorter, which prunes them hard.
const STATS = { last: null };
const T0 = Date.now();
function solveCube(startState, t, maxNodes = NODES_PER_CUBE) {
  const tStart = Date.now();
  const { twistMove, flipMove, sliceMove, twistFlipDepth, sliceDepth, cornSliceDepth, edgeUDDepth, twistSliceDepth, flipSliceDepth } = t;
  const startTw = twistOf(startState);
  const startFl = flipOf(startState);
  const startSl = sliceOf(startState);
  const budget = { nodes: 0, max: maxNodes };
  let bestLen = Infinity;
  let bestSeq = null;
  let bestD1 = -1, bestD2 = -1, p1nodes = 0, p2nodes = 0, endingsTotal = 0;

  const h1 = (tw, fl, sl) => {
    let m = twistFlipDepth[tw * 2048 + fl];
    const b = sliceDepth[sl]; if (b > m) m = b;
    const c = twistSliceDepth[tw * 495 + sl]; if (c > m) m = c;
    const d = flipSliceDepth[fl * 495 + sl]; if (d > m) m = d;
    return m;
  };
  const h2of = (cp, eu, sp) => {
    const a = cornSliceDepth[cp * 24 + sp];
    const b = edgeUDDepth[eu];
    return a > b ? a : b;
  };

  // Collect phase-1 endings of exactly `depth` moves (states in G1), in
  // depth-first order, up to the per-depth cap.
  function collectEndings(depth) {
    const endings = [];
    const path = [];
    function dfs1(tw, fl, sl, left, prevFace) {
      if (budget.nodes >= budget.max || endings.length >= PHASE1_TRIES_PER_DEPTH) return;
      budget.nodes++;
      if (left === 0) {
        if (tw !== 0 || fl !== 0 || sl !== SLICE_SOLVED) return;
        const s = cloneState(startState);
        for (const m of path) applyMove(s, m);
        endings.push({ path: path.slice(), cp: cornPermOf(s), eu: edgeUDOf(s), sp: slicePermOf(s) });
        return;
      }
      if (h1(tw, fl, sl) > left) return;
      const tRow = tw * 18, fRow = fl * 18, sRow = sl * 18;
      for (let m = 0; m < 18; m++) {
        const face = (m / 3) | 0;
        if (face === prevFace) continue;
        path.push(m);
        dfs1(twistMove[tRow + m], flipMove[fRow + m], sliceMove[sRow + m], left - 1, face);
        path.pop();
        if (budget.nodes >= budget.max || endings.length >= PHASE1_TRIES_PER_DEPTH) return;
      }
    }
    dfs1(startTw, startFl, startSl, depth, -1);
    return endings;
  }

  const firstH = h1(startTw, startFl, startSl);
  for (let d1 = firstH; d1 <= PHASE1_MAX; d1++) {
    if (d1 >= bestLen) break; // even a zero-move phase 2 cannot improve
    const nBefore = budget.nodes;
    const endings = collectEndings(d1);
    p1nodes += budget.nodes - nBefore;
    endingsTotal += endings.length;
    endings.sort((a, b) => h2of(a.cp, a.eu, a.sp) - h2of(b.cp, b.eu, b.sp));
    for (const e of endings) {
      const limit = bestLen === Infinity ? PHASE2_MAX : Math.min(PHASE2_MAX, bestLen - d1 - 1);
      if (limit < h2of(e.cp, e.eu, e.sp)) continue;
      const n2 = budget.nodes;
      const p2 = searchPhase2(t, e, limit, budget, PHASE2_CALL_CAP);
      p2nodes += budget.nodes - n2;
      if (p2 !== null) {
        const total = d1 + p2.len;
        if (total < bestLen) {
          bestLen = total;
          bestD1 = d1; bestD2 = p2.len;
          bestSeq = e.path.slice();
          for (const k of p2.path) bestSeq.push(G1_MOVES[k]);
        }
      }
      if (budget.nodes >= budget.max) break;
    }
    if (budget.nodes >= budget.max) break;
  }
  STATS.last = { d1: bestD1, d2: bestD2, nodes: budget.nodes, p1nodes, p2nodes, endings: endingsTotal, ms: Date.now() - tStart };
  return bestSeq;
}
// ---------------------------------------------------------------- optimal
// Optimal (IDA*) finisher: search for a solution strictly shorter than
// `bestLen`, using only admissible heuristics — exact distances in relaxed
// problems, so each is a lower bound on the moves still needed:
//   twistFlipDepth: moves to orient every corner and edge;
//   sliceDepth: moves to seat the middle-slice edges in the middle slice;
//   cornPerm18Depth / edgeUD18Depth / slicePerm18Depth: moves to permute
//   the corners / the U-D edges / the middle-slice edges, orientations and
//   everything else ignored.
// IDA* with the classic bound-jump (next bound = smallest f that exceeded
// the old one) finds the shortest solution first, so the first solution it
// returns is optimal; the loop stops at bestLen, so it only ever returns
// something shorter than the two-phase answer. Node-budgeted and
// deterministic: fixed move order, no clock, no transposition table.
function searchOptimal(startState, t, bestLen, nodeCap) {
  const { twistMove, flipMove, sliceMove, twistFlipDepth, sliceDepth,
    cornPerm18Move, edgeUD18Move, slicePerm18Move,
    cornPerm18Depth, edgeUD18Depth, slicePerm18Depth,
    twistSliceDepth, flipSliceDepth, cornSlice18Depth, edgeUDSlice18Depth } = t;
  const nodes = { n: 0 };
  const path = [];
  let foundLen = -1;
  let aborted = false;
  function h(tw, fl, sl, cp, eu, sp) {
    let m = twistFlipDepth[tw * 2048 + fl];
    const b = sliceDepth[sl]; if (b > m) m = b;
    const c = cornPerm18Depth[cp]; if (c > m) m = c;
    const d = edgeUD18Depth[eu]; if (d > m) m = d;
    const e = slicePerm18Depth[sp]; if (e > m) m = e;
    const f = twistSliceDepth[tw * 495 + sl]; if (f > m) m = f;
    const g = flipSliceDepth[fl * 495 + sl]; if (g > m) m = g;
    const i = cornSlice18Depth[cp * 24 + sp]; if (i > m) m = i;
    const j = edgeUDSlice18Depth[eu * 24 + sp]; if (j > m) m = j;
    return m;
  }
  function dfs(tw, fl, sl, cp, eu, sp, g, bound, prevFace) {
    if (aborted || nodes.n >= nodeCap) { aborted = true; return -1; }
    nodes.n++;
    const hv = h(tw, fl, sl, cp, eu, sp);
    const f = g + hv;
    if (f > bound) return f;
    if (hv === 0) { foundLen = g; return -1; }
    let minNext = Infinity;
    const tRow = tw * 18, fRow = fl * 18, sRow = sl * 18;
    const cRow = cp * 18, eRow = eu * 18, pRow = sp * 18;
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === prevFace) continue;
      path.push(m);
      const r = dfs(twistMove[tRow + m], flipMove[fRow + m], sliceMove[sRow + m],
        cornPerm18Move[cRow + m], edgeUD18Move[eRow + m], slicePerm18Move[pRow + m],
        g + 1, bound, face);
      if (foundLen >= 0 || aborted || nodes.n >= nodeCap) return -1; // keep path
      path.pop();
      if (r > 0 && r < minNext) minNext = r;
    }
    return minNext;
  }
  const tw0 = twistOf(startState), fl0 = flipOf(startState), sl0 = sliceOf(startState);
  const cp0 = cornPermOf(startState), eu0 = edgeUDOf(startState), sp0 = slicePermOf(startState);
  const h0 = h(tw0, fl0, sl0, cp0, eu0, sp0);
  let bound = h0;
  while (bound < bestLen) {
    const r = dfs(tw0, fl0, sl0, cp0, eu0, sp0, 0, bound, -1);
    if (foundLen >= 0) return { len: foundLen, path: path.slice(), nodes: nodes.n, h0 };
    if (aborted || nodes.n >= nodeCap) break;
    if (r === Infinity || r <= bound) break;
    bound = r;
  }
  return { len: -1, path: null, nodes: nodes.n, h0 };
}

// ---------------------------------------------------------------- targeted
// Targeted depth-limited DFS: find ANY solution of length <= targetLen.
// Unlike IDA* it spends its whole budget at the target depth instead of
// re-searching every shallower bound. Two devices make it work:
//   * a transposition table: a state first reached with more moves left has
//     already been explored deeper, so a later visit with fewer moves left
//     is pruned (keyed by a 32-bit hash of the six coordinates; a collision
//     can only lose a potential improvement, never produce a wrong answer);
//   * move ordering: children are tried in ascending heuristic order, the
//     child's heuristic computed once and passed down, so the search dives
//     toward promising lines first.
// Deterministic: fixed move order, fixed table, no clock.
function searchTarget(startState, t, targetLen, nodeCap) {
  const { twistMove, flipMove, sliceMove, twistFlipDepth, sliceDepth,
    cornPerm18Move, edgeUD18Move, slicePerm18Move,
    cornPerm18Depth, edgeUD18Depth, slicePerm18Depth,
    twistSliceDepth, flipSliceDepth, cornSlice18Depth, edgeUDSlice18Depth } = t;
  const TT_MASK = (1 << 22) - 1;
  const ttKey = new Uint32Array(1 << 22);
  const ttVal = new Uint8Array(1 << 22);
  const nodes = { n: 0 };
  const path = [];
  function h(tw, fl, sl, cp, eu, sp) {
    let m = twistFlipDepth[tw * 2048 + fl];
    const b = sliceDepth[sl]; if (b > m) m = b;
    const c = cornPerm18Depth[cp]; if (c > m) m = c;
    const d = edgeUD18Depth[eu]; if (d > m) m = d;
    const e = slicePerm18Depth[sp]; if (e > m) m = e;
    const f = twistSliceDepth[tw * 495 + sl]; if (f > m) m = f;
    const g = flipSliceDepth[fl * 495 + sl]; if (g > m) m = g;
    const i = cornSlice18Depth[cp * 24 + sp]; if (i > m) m = i;
    const j = edgeUDSlice18Depth[eu * 24 + sp]; if (j > m) m = j;
    return m;
  }
  function hash(tw, fl, sl, cp, eu, sp) {
    let x = (tw * 2048 + fl) >>> 0;
    x = Math.imul(x ^ (sl + 1), 2654435761) >>> 0;
    x = Math.imul(x ^ (cp + 1), 2654435761) >>> 0;
    x = Math.imul(x ^ (eu + 1), 2654435761) >>> 0;
    x = Math.imul(x ^ (sp + 1), 2654435761) >>> 0;
    return x;
  }
  function dfs(tw, fl, sl, cp, eu, sp, g, hv, prevFace) {
    if (nodes.n >= nodeCap) return false;
    nodes.n++;
    if (hv === 0) return true;
    const rem = targetLen - g;
    if (hv > rem) return false;
    const hh = hash(tw, fl, sl, cp, eu, sp);
    const idx = hh & TT_MASK;
    if (ttKey[idx] === hh && ttVal[idx] >= rem + 1) return false;
    ttKey[idx] = hh; ttVal[idx] = rem + 1;
    const tRow = tw * 18, fRow = fl * 18, sRow = sl * 18;
    const cRow = cp * 18, eRow = eu * 18, pRow = sp * 18;
    const kids = [];
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === prevFace) continue;
      const ntw = twistMove[tRow + m], nfl = flipMove[fRow + m], nsl = sliceMove[sRow + m];
      const ncp = cornPerm18Move[cRow + m], neu = edgeUD18Move[eRow + m], nsp = slicePerm18Move[pRow + m];
      const ch = h(ntw, nfl, nsl, ncp, neu, nsp);
      if (g + 1 + ch > targetLen) continue;
      kids.push([ch, m, ntw, nfl, nsl, ncp, neu, nsp]);
    }
    kids.sort((a, b) => a[0] - b[0]);
    for (const k of kids) {
      path.push(k[1]);
      if (dfs(k[2], k[3], k[4], k[5], k[6], k[7], g + 1, k[0], (k[1] / 3) | 0)) return true;
      path.pop();
      if (nodes.n >= nodeCap) return false;
    }
    return false;
  }
  const tw0 = twistOf(startState), fl0 = flipOf(startState), sl0 = sliceOf(startState);
  const cp0 = cornPermOf(startState), eu0 = edgeUDOf(startState), sp0 = slicePermOf(startState);
  const hv0 = h(tw0, fl0, sl0, cp0, eu0, sp0);
  if (hv0 > targetLen) return { len: -1, path: null, nodes: 0, h0: hv0 };
  const ok = dfs(tw0, fl0, sl0, cp0, eu0, sp0, 0, hv0, -1);
  return ok ? { len: path.length, path: path.slice(), nodes: nodes.n, h0: hv0 }
    : { len: -1, path: null, nodes: nodes.n, h0: hv0 };
}

// ---------------------------------------------------------------- 3-axis relabeling
// Solving the same cube with a different U/D axis finds different (often
// shorter) two-phase solutions, because phase 1's G1 subgroup depends on the
// axis.  A frame relabeling renames the faces by a rotation rho of the label
// frame: the new string's block X is the old block phi(X) = rho^-1(X), each
// letter is relabeled by rho, and each block is rotated by g[X]
// quarter-turns clockwise as seen from outside (the grid orientation changes
// because the "up" direction of the view changes).  The (rho, phi, g)
// triples below were verified against the kit's Cube: T(solved) = solved,
// and T intertwines moves, T(apply(S, m)) = apply(T(S), mm(m)), for all 18
// moves, where a move on new face f is a move on old face rho(f).
// Rotating the facelet string in space instead does NOT work: it permutes
// the centres and parses to a state with mismatched corner/edge parity
// (unsolvable).  The letter relabeling is what keeps the centres
// consistent, so the relabeled string parses with the ordinary parser and
// the state is genuinely solvable.
// Axis X: new U/D is the old F/B axis.  Axis Z: new U/D is the old L/R axis.
// Together with the standard frame these are all three distinct axes.
// (The opposite U/D direction on each axis was tried and adds nothing.)
const AXES = {
  X: { rho: { U: 'F', F: 'D', D: 'B', B: 'U', R: 'R', L: 'L' },
       phi: { U: 'B', R: 'R', F: 'U', D: 'F', L: 'L', B: 'D' },
       g: [2, 3, 0, 0, 1, 2] },
  Z: { rho: { U: 'R', R: 'D', D: 'L', L: 'U', F: 'F', B: 'B' },
       phi: { U: 'L', R: 'U', F: 'F', D: 'R', L: 'D', B: 'B' },
       g: [1, 1, 1, 1, 1, 3] },
};
function rotBlockCW(blk, k) {
  let a = blk.split('');
  for (let t = 0; t < k; t++) a = [a[6], a[3], a[0], a[7], a[4], a[1], a[8], a[5], a[2]];
  return a.join('');
}
// Relabel a facelet string into another axis frame (same physical cube).
function relabelFacelets(str, ax) {
  let out = '';
  for (let f = 0; f < 6; f++) {
    const oldFace = ax.phi[FACES[f]];
    const blk = str.slice(9 * FACES.indexOf(oldFace), 9 * FACES.indexOf(oldFace) + 9);
    out += rotBlockCW(blk, ax.g[f]).split('').map((ch) => ax.rho[ch]).join('');
  }
  return out;
}
// Map a move sequence from an axis frame back to the original frame: a move
// on axis-frame face f is a move on original face phi(f), same power.
function mapMovesBack(seq, ax) {
  return seq.map((m) => FACES.indexOf(ax.phi[FACES[(m / 3) | 0]]) * 3 + (m % 3));
}

// ---------------------------------------------------------------- main
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const tables = buildTables();
if (process.env.V2_DEBUG) console.error(`tables built in ${Date.now() - T0}ms`);
for (const id of readdirSync(INPUT_DIR).sort()) {
  const facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  const state = stateFromFacelets(facelets);
  let seq = null;
  if (state !== null && !isSolved(state)) {
    // Solve in all three axis frames and keep the shortest total: the same
    // physical cube is a different state in each frame, and two-phase finds
    // different-length solutions for it.  Each axis gets AXIS_NODES nodes.
    seq = solveCube(state, tables, AXIS_NODES);
    for (const axName of ['X', 'Z']) {
      const ax = AXES[axName];
      const rstate = stateFromFacelets(relabelFacelets(facelets, ax));
      if (rstate === null) continue;
      const rseq = solveCube(rstate, tables, AXIS_NODES);
      if (rseq !== null && rseq.length > 0) {
        const back = mapMovesBack(rseq, ax);
        if (seq === null || back.length < seq.length) seq = back;
      }
    }
  } else if (state !== null) seq = [];
  if (process.env.V2_DEBUG && STATS.last) console.error(`${id}: len=${seq === null ? 'null' : seq.length} d1=${STATS.last.d1} d2=${STATS.last.d2} nodes=${STATS.last.nodes} p1nodes=${STATS.last.p1nodes} p2nodes=${STATS.last.p2nodes} endings=${STATS.last.endings} ms=${STATS.last.ms}`);
  if (process.env.V2_OPT && seq !== null && seq.length > 0) {
    const tOpt = Date.now();
    const cap = parseInt(process.env.V2_OPT_CAP ?? '20000000', 10);
    const target = parseInt(process.env.V2_OPT_TARGET ?? String(seq.length - 1), 10);
    const opt = searchTarget(state, tables, target, cap);
    console.error(`${id}: two-phase len=${seq.length} target=${target} found len=${opt.len} h0=${opt.h0} optNodes=${opt.nodes} optMs=${Date.now() - tOpt}`);
    if (opt.len > 0 && opt.len < seq.length) seq = opt.path;
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'),
    (seq === null ? '' : seq.map((m) => MOVE_NAME[m]).join(' ')) + '\n');
}

