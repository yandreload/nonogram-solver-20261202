// Nonogram solver: exact line solving (DP over placements) to a fixed point,
// then single-cell probing, then depth-first backtracking with propagation.
//
// Reads every puzzle in MAKEFUN_INPUT_DIR (default /input): <id>/puzzle.txt
// ("width height", then one clue line per row, then one per column; an empty
// clue is "0"). Writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt: one line per row
// of '#' (filled) and '.' (empty).
//
// Deterministic by construction: no clock, no randomness, no environment
// variation. All work is budgeted in counted line solves, never in wall
// time, so two runs write byte-identical outputs. A puzzle the budget does
// not finish is still answered with a valid grid (unknown cells as '.').
//
// Node 22+, no dependencies, erasable TypeScript only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total work budget for the whole set, counted in line solves. A line solve
// is one exact DP pass over one row or column. The budget is shared across
// the set in proportion to puzzle size, with unused work rolling forward.
// Sized so a full run stays well inside the 60 s wall even on a slower
// machine than this one: the small puzzles settle for a fraction of it,
// the large ones take the rest and answer with a valid grid either way.
const TOTAL_WORK_BUDGET = 700000;
// A line with at most this many placements is branched over as a whole:
// each placement sets the entire line at once, so contradictions surface
// within a few levels instead of after dozens of single-cell guesses.
const PLACE_LIMIT = 128;
// One probe call may spend at most this much work. Probing a loose grid
// (thousands of unknown cells, every line nearly empty) proves almost
// nothing per trial, so an uncapped probe burns the budget before the
// search has constrained anything. The probe therefore stops after
// PROBE_IDLE_CAP work without setting a single cell — a probe that keeps
// proving things keeps going, one that proves nothing stops early —
// with PROBE_WORK_CAP as an absolute safety net per call.
const PROBE_WORK_CAP = 100000;
const PROBE_IDLE_CAP = 4000;
// Probing only pays once the grid is tight enough for trials to bite.
// Above this many unknown cells a probe proves almost nothing per trial
// and costs thousands of work per node, so the search skips it and
// branches cheaply until the grid tightens up and probing resumes.
const PROBE_MAX_UNKNOWN = 2000;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction';

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Exact line solver.
//
// Given a line (cells UNKNOWN/FILLED/EMPTY) and its clue, compute for every
// cell whether it can be filled and whether it can be empty in some
// placement consistent with the known cells. A cell forced one way is set;
// a cell forced neither way is a contradiction.
//
// Method: forward DP (blocks 0..j-1 fit in the prefix) and backward DP
// (blocks j..k-1 fit in the suffix), both with prefix counts of filled and
// empty cells so a placement test is O(1). Scratch buffers are reused
// across calls; the solver is single-threaded and the function is not
// re-entrant.
// ---------------------------------------------------------------------------
const LMAX = 128;
const KMAX = 80;
const fwd = new Uint8Array((KMAX + 1) * (LMAX + 1));
const bwd = new Uint8Array((KMAX + 1) * (LMAX + 2));
const prefF = new Int32Array(LMAX + 1);
const prefE = new Int32Array(LMAX + 1);
const diff = new Int32Array(LMAX + 1);
const canEmpty = new Uint8Array(LMAX);
// Placement counting scratch: cnt[j][i] counts, saturating, of the ways
// the first j blocks fit inside [0, i).
const cnt = new Int32Array((KMAX + 1) * (LMAX + 1));
const starts = new Int32Array(KMAX);
// Counting-DP scratch for fill fractions: fwdC[j][i] counts (capped) the
// ways the first j blocks fit inside [0, i), bwdC[j][i] the ways blocks
// j..k-1 fit inside [i, L). diffFrac accumulates, per cell, the capped
// count of placements that fill it.
const fwdC = new Float64Array((KMAX + 1) * (LMAX + 1));
const bwdC = new Float64Array((KMAX + 1) * (LMAX + 2));
const diffFrac = new Float64Array(LMAX + 1);

// Forward/backward placement tables for one line: fwd[j][i] says blocks
// 0..j-1 fit inside [0, i), bwd[j][i] says blocks j..k-1 fit inside
// [i, L). Also fills the filled/empty prefix counts. Returns false when
// no placement of the clue fits the known cells at all.
function computeDP(line: Int8Array, clue: number[]): boolean {
  const L = line.length;
  const k = clue.length;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;

  const W1 = LMAX + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;

  const W2 = LMAX + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  return true;
}

// out[c] is written for every cell: the forced value, or UNKNOWN when both
// values are still possible. Returns false on contradiction.
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  if (!computeDP(line, clue)) return false;
  const W1 = LMAX + 1;
  const W2 = LMAX + 2;
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;

  for (let c = 0; c <= L; c++) {
    diff[c] = 0;
    canEmpty[c] = 0;
  }
  // A cell can be empty when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block's feasible placement covers it;
  // a difference array marks every covered cell of every feasible placement.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      continue;
    }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// How many placements of the clue fit the line's known cells, saturating
// at cap + 1 (only "at most cap" matters). A saturating counting DP over
// the blocks: cnt[j][i] counts the ways the first j blocks fit in [0, i).
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const W = LMAX + 1;
  const add = (a: number, b: number): number => {
    const s = a + b;
    return s > cap ? cap + 1 : s;
  };
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    cnt[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = add(v, cnt[base + i - 1]);
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v = add(v, cnt[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) v = add(v, cnt[prev + s - 1]);
      }
      cnt[base + i] = v;
    }
  }
  return cnt[k * W + L];
}

// Every placement of the clue that fits the line's known cells, as full
// lines (FILLED inside blocks, EMPTY outside), at most cap of them, in
// left-to-right order. Blocks are placed in order; a gap skipped before a
// block must hold no filled cell, and the tail after the last block must
// hold none either, so every placement covers exactly the known filled
// cells and no known empty one.
function enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const out: Int8Array[] = [];
  const rec = (j: number, pos: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      // Tail after the last block: empty, unless pos ran past the end
      // (the block ended exactly at L), when there is no tail at all.
      if (pos <= L && !noF(pos, L)) return;
      const pl = new Int8Array(L).fill(EMPTY);
      for (let b = 0; b < k; b++) {
        for (let c = starts[b]; c < starts[b] + clue[b]; c++) pl[c] = FILLED;
      }
      out.push(pl);
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noF(pos, s)) break;
      if (!noE(s, s + len)) continue;
      // The cell right after the block is its separator: it must not be
      // filled, and when more blocks follow there must be room for them.
      if (s + len < L && line[s + len] === FILLED) continue;
      if (j < k - 1 && s + len >= L) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// For each cell of the line, the fraction of the line's placements (by
// capped count) that fill it — 0 when no placement fills it, 1 when every
// placement does. A counting DP both ways: the ways the blocks before a
// placement fit, times the ways the blocks after it fit, summed over the
// placements covering the cell, over the total count. Counts saturate at
// 1e15, so the fractions are approximate, which is all a branching
// heuristic needs. Returns null when the line has no placement at all.
// `frac` is filled with one fraction per cell.
function fillFractions(line: Int8Array, clue: number[], frac: Float64Array): boolean {
  const L = line.length;
  const k = clue.length;
  const CAP = 1e15;
  prefF[0] = 0;
  prefE[0] = 0;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const W1 = LMAX + 1;
  const W2 = LMAX + 2;
  for (let i = 0; i <= L; i++) fwdC[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwdC[base + i - 1];
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += fwdC[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwdC[prev + s - 1];
      }
      fwdC[base + i] = v > CAP ? CAP : v;
    }
  }
  const total = fwdC[k * W1 + L];
  if (total === 0) return false;
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwdC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwdC[base + i + 1];
      const e = i + len;
      if (e <= L && noE(i, e)) {
        if (j === k - 1) v += bwdC[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwdC[next + e + 1];
      }
      bwdC[base + i] = v > CAP ? CAP : v;
    }
  }
  for (let c = 0; c <= L; c++) diffFrac[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left =
        j === 0 ? (noF(0, s) ? 1 : 0) : s >= 1 && line[s - 1] !== FILLED ? fwdC[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? noF(e, L)
            ? 1
            : 0
          : e < L && line[e] !== FILLED
            ? bwdC[(j + 1) * W2 + e + 1]
            : 0;
      if (right === 0) continue;
      const v = left * right;
      diffFrac[s] += v;
      diffFrac[e] -= v;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diffFrac[c];
    frac[c] = run / total;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation, probing, search. One instance per Solver so
// the work budget and scratch line buffers stay local to the puzzle.
// ---------------------------------------------------------------------------
class Solver {
  p: Puzzle;
  W: number;
  H: number;
  work = 0;
  budget: number;
  exhausted = false;
  rowLine = new Int8Array(LMAX);
  rowOut = new Int8Array(LMAX);
  colLine = new Int8Array(LMAX);
  colOut = new Int8Array(LMAX);
  // Propagation queue: one entry per line, encoded y for a row and H+x for
  // a column, plus an in-queue flag per line. Circular, one slot spare: at
  // most W+H lines can be queued at once, and a line re-queued after being
  // popped must not be lost to an overrun.
  queue: Int32Array;
  inQueue: Uint8Array;
  // Scratch: indices of the cells a line solve just changed.
  changed: Int32Array;
  // Trial trace: while tracing, every cell a propagation sets is logged
  // here (each cell once, by stamp). A trial runs in place on the grid
  // and is then undone by resetting exactly the traced cells to UNKNOWN
  // — propagation only ever sets unknown cells, so that restores the
  // grid it started from, with no full-grid copy. savedVals holds one
  // trial's values for its traced cells, traceAList the trial's cell
  // list, so the two trials of a probe can be compared on the cells that
  // actually moved instead of scanning the whole grid.
  tracing = false;
  traceStamp = 0;
  traceLen = 0;
  traceIdx: Int32Array;
  traceMark: Uint32Array;
  savedVals: Int8Array;
  traceAList: Int32Array;
  // Scratch for fill fractions of one line.
  frac: Float64Array;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.budget = budget;
    this.queue = new Int32Array(p.width + p.height + 1);
    this.inQueue = new Uint8Array(p.width + p.height);
    this.changed = new Int32Array(LMAX);
    this.traceIdx = new Int32Array(p.width * p.height);
    this.traceMark = new Uint32Array(p.width * p.height);
    this.savedVals = new Int8Array(p.width * p.height);
    this.traceAList = new Int32Array(p.width * p.height);
    this.frac = new Float64Array(LMAX);
  }

  traceCell(cell: number): void {
    if (this.traceMark[cell] !== this.traceStamp) {
      this.traceMark[cell] = this.traceStamp;
      this.traceIdx[this.traceLen++] = cell;
    }
  }

  startTrace(): void {
    this.traceStamp++;
    this.traceLen = 0;
    this.tracing = true;
  }

  stopTrace(): void {
    this.tracing = false;
  }

  // Reset every traced cell to UNKNOWN: the grid a trial started from.
  undoTrace(grid: Int8Array): void {
    for (let i = 0; i < this.traceLen; i++) grid[this.traceIdx[i]] = UNKNOWN;
  }

  // The clue a full line of cells gives; used to verify a finished grid.
  lineClue(cells: Int8Array, from: number, step: number, n: number): number[] {
    const out: number[] = [];
    let runLen = 0;
    for (let i = 0; i < n; i++) {
      if (cells[from + i * step] === FILLED) runLen++;
      else if (runLen > 0) {
        out.push(runLen);
        runLen = 0;
      }
    }
    if (runLen > 0) out.push(runLen);
    return out;
  }

  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(this.lineClue(grid, y * W, 1, W), this.p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!same(this.lineClue(grid, x, W, H), this.p.cols[x])) return false;
    }
    return true;
  }

  // Solve one row of the grid in place through the scratch buffers.
  // Returns the number of cells changed (their x indices in `changed`),
  // or -1 on contradiction. The pre-solve row stays in rowLine, so the
  // caller can tell which cells moved without a second copy.
  solveRow(grid: Int8Array, y: number): number {
    const { W } = this;
    for (let x = 0; x < W; x++) this.rowLine[x] = grid[y * W + x];
    if (!solveLine(this.rowLine.subarray(0, W), this.p.rows[y], this.rowOut)) return -1;
    let n = 0;
    for (let x = 0; x < W; x++) {
      if (this.rowOut[x] !== this.rowLine[x]) {
        grid[y * W + x] = this.rowOut[x];
        if (this.tracing) this.traceCell(y * W + x);
        this.changed[n++] = x;
      }
    }
    return n;
  }

  solveCol(grid: Int8Array, x: number): number {
    const { W, H } = this;
    for (let y = 0; y < H; y++) this.colLine[y] = grid[y * W + x];
    if (!solveLine(this.colLine.subarray(0, H), this.p.cols[x], this.colOut)) return -1;
    let n = 0;
    for (let y = 0; y < H; y++) {
      if (this.colOut[y] !== this.colLine[y]) {
        grid[y * W + x] = this.colOut[y];
        if (this.tracing) this.traceCell(y * W + x);
        this.changed[n++] = y;
      }
    }
    return n;
  }

  // Line solving to a fixed point. initRows/initCols name the lines that
  // may have changed; null means every line (a fresh grid). Returns the
  // status of the grid after propagation.
  propagate(grid: Int8Array, initRows: number[] | null, initCols: number[] | null): Status {
    const { W, H } = this;
    const N = W + H + 1;
    let head = 0;
    let tail = 0;
    // Fresh queue every call: an earlier call may have returned early on
    // a contradiction with lines still flagged queued, and those flags
    // must not block this call from scheduling the same lines again.
    this.inQueue.fill(0);
    const push = (code: number): void => {
      if (!this.inQueue[code]) {
        this.inQueue[code] = 1;
        this.queue[tail] = code;
        tail = (tail + 1) % N;
      }
    };
    if (initRows === null) {
      for (let y = 0; y < H; y++) push(y);
      for (let x = 0; x < W; x++) push(H + x);
    } else {
      for (const y of initRows) push(y);
      for (const x of initCols!) push(H + x);
    }
    while (head !== tail) {
      const code = this.queue[head];
      head = (head + 1) % N;
      this.inQueue[code] = 0;
      if (code < H) {
        const y = code;
        let unknown = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.exhausted = true;
          return 'stuck';
        }
        const n = this.solveRow(grid, y);
        if (n < 0) return 'contradiction';
        for (let i = 0; i < n; i++) push(H + this.changed[i]);
      } else {
        const x = code - H;
        let unknown = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.exhausted = true;
          return 'stuck';
        }
        const n = this.solveCol(grid, x);
        if (n < 0) return 'contradiction';
        for (let i = 0; i < n; i++) push(this.changed[i]);
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  // Probing: unknown cells are tried filled and empty on a copy, each
  // propagated to a fixed point. A value that contradicts is ruled out;
  // the cells both trials agree on are set. Repeats until a full pass
  // moves nothing. The grid must already be at a fixed point. Trials run
  // in order of how constrained their cell's lines are (fewest unknown
  // cells first), and the call stops spending work past PROBE_WORK_CAP:
  // a partial probe only ever applies deductions it proved, so stopping
  // early is sound, it just proves less. A probe that runs out of budget
  // reports 'stuck' like any other unfinished one.
  probe(grid: Int8Array): Status {
    const { W, H } = this;
    // Unknown counts per line, to order the trials.
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      rowUnk[y] = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      colUnk[x] = n;
    }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) cells.push(i);
    }
    cells.sort((a, b) => {
      const ra = rowUnk[(a / W) | 0] + colUnk[a % W];
      const rb = rowUnk[(b / W) | 0] + colUnk[b % W];
      return ra - rb || a - b;
    });
    const workAtStart = this.work;
    let lastChange = this.work;
    for (let pass = 0; pass < 20; pass++) {
      let changed = false;
      for (let ci = 0; ci < cells.length; ci++) {
        const cell = cells[ci];
        if (grid[cell] !== UNKNOWN) continue;
        if (this.exhausted) return 'stuck';
        if (this.work - lastChange > PROBE_IDLE_CAP) return 'stuck';
        if (this.work - workAtStart > PROBE_WORK_CAP) return 'stuck';
        const y = (cell / W) | 0;
        const x = cell % W;
        // Trial A: the cell filled, run in place on the grid and undone
        // afterwards. When it solves, the grid already holds the solution.
        grid[cell] = FILLED;
        this.startTrace();
        this.traceCell(cell);
        const sA = this.propagate(grid, [y], [x]);
        if (sA === 'solved') {
          this.stopTrace();
          return 'solved';
        }
        if (this.exhausted) {
          this.undoTrace(grid);
          this.stopTrace();
          return 'stuck';
        }
        // Save trial A's values for the cells it moved, then undo it.
        const nA = this.traceLen;
        for (let i = 0; i < nA; i++) {
          const c = this.traceIdx[i];
          this.savedVals[c] = grid[c];
          this.traceAList[i] = c;
        }
        this.undoTrace(grid);
        this.stopTrace();
        if (sA === 'contradiction') {
          // Filled is impossible, so the cell is empty; no need to try
          // the other value separately — propagating the forced cell
          // covers it, and a contradiction there means both fail.
          grid[cell] = EMPTY;
          const s = this.propagate(grid, [y], [x]);
          if (s !== 'stuck') return s;
          lastChange = this.work;
          changed = true;
          continue;
        }
        // Trial B: the cell empty, same in-place treatment.
        grid[cell] = EMPTY;
        this.startTrace();
        this.traceCell(cell);
        const sB = this.propagate(grid, [y], [x]);
        if (sB === 'solved') {
          this.stopTrace();
          return 'solved';
        }
        if (this.exhausted) {
          this.undoTrace(grid);
          this.stopTrace();
          return 'stuck';
        }
        if (sB === 'contradiction') {
          this.undoTrace(grid);
          this.stopTrace();
          grid[cell] = FILLED;
          const s = this.propagate(grid, [y], [x]);
          if (s !== 'stuck') return s;
          lastChange = this.work;
          changed = true;
          continue;
        }
        // Agreement: the cells trial A moved where trial B (the grid as
        // it now stands) holds the same value. Cells trial B did not move
        // are UNKNOWN here, so they can never agree. Collect them, undo
        // trial B, then set them on the restored grid.
        const agreeRows: number[] = [];
        const agreeCols: number[] = [];
        let nAgree = 0;
        for (let i = 0; i < nA; i++) {
          const c = this.traceAList[i];
          if (grid[c] !== UNKNOWN && grid[c] === this.savedVals[c]) {
            this.savedVals[c] = grid[c];
            this.traceAList[nAgree++] = c;
          }
        }
        this.undoTrace(grid);
        this.stopTrace();
        if (nAgree > 0) {
          for (let i = 0; i < nAgree; i++) {
            const c = this.traceAList[i];
            grid[c] = this.savedVals[c];
            agreeRows.push((c / W) | 0);
            agreeCols.push(c % W);
          }
          const s = this.propagate(grid, agreeRows, agreeCols);
          if (s !== 'stuck') return s;
          lastChange = this.work;
          changed = true;
        }
      }
      if (!changed) break;
    }
    return 'stuck';
  }

  // The unknown cell to branch on: the cell of the line (row or column)
  // with the fewest unknown cells whose fill fraction — the share of the
  // line's placements that fill it — is closest to one half, so the branch
  // splits the line's placement space as evenly as possible instead of
  // guessing cells in order down a nearly unconstrained line. The value
  // tried first is the fraction's majority side. Returns the cell and the
  // value to try first, or null when no cell is unknown.
  branchSplit(grid: Int8Array): { cell: number; first: number } | null {
    const { W, H } = this;
    let bestLine = -1;
    let bestIsRow = true;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return null;
    let line: Int8Array;
    let L: number;
    if (bestIsRow) {
      for (let x = 0; x < W; x++) this.rowLine[x] = grid[bestLine * W + x];
      line = this.rowLine.subarray(0, W);
      L = W;
    } else {
      for (let y = 0; y < H; y++) this.colLine[y] = grid[y * W + bestLine];
      line = this.colLine.subarray(0, H);
      L = H;
    }
    const clue = bestIsRow ? this.p.rows[bestLine] : this.p.cols[bestLine];
    if (!fillFractions(line, clue, this.frac)) return null;
    let bestCell = -1;
    let bestGap = Infinity;
    let bestFrac = 0.5;
    for (let i = 0; i < L; i++) {
      if (line[i] !== UNKNOWN) continue;
      const gap = Math.abs(this.frac[i] - 0.5);
      if (gap < bestGap) {
        bestGap = gap;
        bestCell = i;
        bestFrac = this.frac[i];
      }
    }
    if (bestCell < 0) return null;
    const cell = bestIsRow ? bestLine * W + bestCell : bestCell * W + bestLine;
    return { cell, first: bestFrac >= 0.5 ? FILLED : EMPTY };
  }

  // The line to branch over as a whole: among the lines with the fewest
  // unknown cells (within two of the minimum), the one with the fewest
  // placements, when that is more than one and at most PLACE_LIMIT. A
  // fully determined line never branches. Returns null when no line
  // qualifies, and the caller falls back to branching on one cell.
  bestPlacementLine(
    grid: Int8Array,
  ): { isRow: boolean; idx: number; line: Int8Array; clue: number[]; count: number } | null {
    const { W, H } = this;
    let minUnk = Infinity;
    const unkRow = new Int32Array(H);
    const unkCol = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      unkRow[y] = n;
      if (n > 0 && n < minUnk) minUnk = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      unkCol[x] = n;
      if (n > 0 && n < minUnk) minUnk = n;
    }
    if (minUnk === Infinity) return null;
    let best: { isRow: boolean; idx: number; line: Int8Array; clue: number[]; count: number } | null = null;
    let bestCount = Infinity;
    const consider = (isRow: boolean, idx: number, n: number, line: Int8Array, clue: number[]): void => {
      if (n === 0 || n > minUnk + 2) return;
      this.work += 2;
      if (this.work > this.budget) {
        this.exhausted = true;
        return;
      }
      const c = countPlacements(line, clue, PLACE_LIMIT);
      // countPlacements saturates at PLACE_LIMIT + 1, which means "more
      // than the limit": only an exact count at or under the limit may
      // branch, or the enumeration that follows would drop placements
      // and with them the solution.
      if (c > 1 && c <= PLACE_LIMIT && c < bestCount) {
        bestCount = c;
        best = { isRow, idx, line: line.slice(), clue, count: c };
      }
    };
    for (let y = 0; y < H; y++) {
      if (unkRow[y] === 0 || unkRow[y] > minUnk + 2) continue;
      for (let x = 0; x < W; x++) this.rowLine[x] = grid[y * W + x];
      consider(true, y, unkRow[y], this.rowLine.subarray(0, W), this.p.rows[y]);
      if (this.exhausted) return null;
    }
    for (let x = 0; x < W; x++) {
      if (unkCol[x] === 0 || unkCol[x] > minUnk + 2) continue;
      for (let y = 0; y < H; y++) this.colLine[y] = grid[y * W + x];
      consider(false, x, unkCol[x], this.colLine.subarray(0, H), this.p.cols[x]);
      if (this.exhausted) return null;
    }
    return best;
  }

  // Depth-first search over propagated grids. Every node is probed first:
  // probing is what prunes these puzzles — plain branching without it
  // wanders a huge tree, while a probe at each node collapses most
  // branches before they are tried. Branching is over the placements of
  // the most constrained line when that line has few placements, else
  // over one cell, filled first: the puzzles are drawn at a density
  // above one half. Each node also charges a fixed amount of work, so the
  // budget bounds the node count too, not just the line solves (a node
  // does uncounted scans and copies).
  search(grid: Int8Array): Int8Array | null {
    const dfs = (g: Int8Array): Int8Array | null => {
      this.work += 20;
      if (this.work > this.budget) {
        this.exhausted = true;
        return null;
      }
      let unk = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unk++;
      let st: Status = 'stuck';
      if (unk <= PROBE_MAX_UNKNOWN) {
        st = this.probe(g);
        if (this.exhausted) return null;
        if (st === 'contradiction') return null;
        if (st === 'solved') return g;
      }
      const branch = this.bestPlacementLine(g);
      if (this.exhausted) return null;
      if (branch) {
        const pls = enumPlacements(branch.line, branch.clue, PLACE_LIMIT);
        this.work += pls.length;
        for (const pl of pls) {
          const h = g.slice();
          if (branch.isRow) {
            const y = branch.idx;
            for (let x = 0; x < this.W; x++) h[y * this.W + x] = pl[x];
            const s = this.propagate(h, [], Array.from({ length: this.W }, (_, i) => i));
            if (this.exhausted) return null;
            if (s === 'contradiction') continue;
            if (s === 'solved') return h;
          } else {
            const x = branch.idx;
            for (let y = 0; y < this.H; y++) h[y * this.W + x] = pl[y];
            const s = this.propagate(h, Array.from({ length: this.H }, (_, i) => i), []);
            if (this.exhausted) return null;
            if (s === 'contradiction') continue;
            if (s === 'solved') return h;
          }
          const r = dfs(h);
          if (r) return r;
          if (this.exhausted) return null;
        }
        return null;
      }
      const split = this.branchSplit(g);
      if (!split) return this.verify(g) ? g : null;
      const cell = split.cell;
      const y = (cell / this.W) | 0;
      const x = cell % this.W;
      const second = split.first === FILLED ? EMPTY : FILLED;
      for (const v of [split.first, second]) {
        const h = g.slice();
        h[cell] = v;
        const s = this.propagate(h, [y], [x]);
        if (this.exhausted) return null;
        if (s === 'contradiction') continue;
        if (s === 'solved') return h;
        const r = dfs(h);
        if (r) return r;
        if (this.exhausted) return null;
      }
      return null;
    };
    return dfs(grid);
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const st = this.propagate(grid, null, null);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'stuck') {
      const sol = this.search(grid);
      if (sol) return { grid: sol, solved: true };
    }
    return { grid, solved: false };
  }
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set, budget shared by puzzle size.
// ---------------------------------------------------------------------------
function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  const totalCells = puzzles.reduce((s, e) => s + e.p.width * e.p.height, 0);
  let remainingBudget = TOTAL_WORK_BUDGET;
  let remainingCells = totalCells;
  for (const { id, p } of puzzles) {
    const cells = p.width * p.height;
    // This puzzle's share of what is left, by size; leftovers roll forward.
    const share = Math.max(1000, Math.floor((remainingBudget * cells) / remainingCells));
    const solver = new Solver(p, share);
    const { grid, solved } = solver.solve();
    remainingBudget -= solver.work;
    remainingCells -= cells;
    if (!solved) {
      // Still answered, in the stated format: unknown cells as empty.
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

main();
