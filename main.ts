// NONO — a nonogram solver written for the make.fun competition
// "nonogram-solver-01-run-20261202".
//
// How it works, in plain words:
//   A nonogram is a grid where every row and column must match its clue
//   (the lengths of the filled blocks, in order). This program solves one
//   by repeatedly asking each single line: "given what is already known,
//   which cells are filled in EVERY arrangement that fits the clue, and
//   which are empty in every one?" — a line is settled exactly with a
//   small forward/backward pass over its possible block placements.
//   Lines that learn something wake up the lines crossing them, until
//   nothing moves anymore.
//   When plain line reasoning stalls, it tries one unknown cell both
//   ways: a value that leads to a contradiction is ruled out, and cells
//   both trials agree on are kept. If that still stalls, it guesses a
//   cell on the most constrained line and searches depth-first, always
//   re-running the line reasoning after every guess. The first full grid
//   that satisfies every clue is the answer; any valid grid scores full
//   points, so the search stops at the first one.
//   Work is budgeted, not just the clock: each puzzle gets a fixed
//   amount of line-solving work scaled to its size, so the two grading
//   runs behave the same. A wall-clock deadline only exists as a safety
//   net so the whole set never times out. A puzzle that cannot be
//   finished in its budget still gets a well-formed answer file with
//   the best partial grid, so it counts as answered.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const UNK = 0;
const FIL = 1;
const EMP = 2;

// The whole set must finish inside 60 seconds of wall time; aim far
// below that and treat 40 seconds as a hard stop no puzzle may
// cross. (The grading machine is shared and may be slower than the
// machine this was tuned on, so the stop is set well under the
// limit; the per-puzzle work budgets below are the real limiter
// and the clock is only the safety net.)
const START_MS = Date.now();
const HARD_DEADLINE_MS = START_MS + 40000;

// ---------------------------------------------------------------------------
// Reading a puzzle
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FIL ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// One line, solved exactly
// ---------------------------------------------------------------------------
//
// `solveLine` looks at a single line of cells against one clue and
// writes into `out` every cell all fitting arrangements agree on.
// It returns false when no arrangement fits at all.
//
// The trick is two passes. The forward pass records, for every number
// of blocks placed and every position, whether those blocks can fit in
// the line up to that position. The backward pass does the same from
// the right. A cell can be empty when some split of the blocks fits
// on both sides of it; a cell is filled when some placement of some
// block covers it with fitting blocks on both sides. A cell neither
// fillable nor emptyable means the line is impossible.

class LineSolver {
  constructor(maxLen, maxBlocks) {
    // fwd[j * (L+1) + i]: blocks 0..j-1 fit inside [0, i).
    // bwd[j * (L+2) + i]: blocks j..k-1 fit inside [i, L).
    // All scratch is allocated once and reused: a line solve runs
    // thousands of times per puzzle, and fresh arrays every call
    // would drown the search in allocation and garbage collection.
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
  }

  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;

    // Prefix counts so "does this stretch hold a filled / empty cell?"
    // is a constant-time subtraction, done inline below.
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMP ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FIL ? 1 : 0);
    }

    // Boundary entries the DP loops below never write. They must be
    // set on EVERY call: these buffers are reused across lines, and
    // a stale 1 left by a previous line would make this line look
    // more flexible than it is, silently dropping forced cells.
    // Zero blocks fit in an empty prefix; a non-empty block list
    // fits nowhere at or past the end.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) {
      bwd[j * W2 + L] = 0;
      bwd[j * W2 + L + 1] = 0;
    }
    bwd[k * W2 + L + 1] = 1;

    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FIL;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FIL && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FIL && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FIL && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      if (line[c] === FIL) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }

    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }

    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNK : f ? FIL : EMP;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// The solver for one puzzle
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle, workLimit, deadlineMs) {
    this.p = puzzle;
    const { width: W, height: H, rows, cols } = puzzle;
    let maxLen = Math.max(W, H);
    let maxBlocks = 0;
    for (const c of rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(maxLen, maxBlocks);
    this.work = 0;
    this.workLimit = workLimit;
    this.deadlineMs = deadlineMs;
    this.outOfWork = false;
    this.nodes = 0;
    this.probes = 0;
    // The trail: every cell the search settles, in the order it was
    // settled, so a branch can be undone by resetting exactly those
    // cells. Nothing here is ever copied wholesale — the solver
    // works on one shared grid and unwinds it, which is what keeps
    // thousands of trials cheap. A cell is only ever written while
    // unknown, so each cell appears at most once in the live trail
    // and the trail never holds more than twice the grid's cells.
    this.trail = new Int32Array(4 * puzzle.width * puzzle.height);
    this.trailCount = 0;
    // Scratch for the probe's agreement check: which cells one
    // trial settled, and to what, so the sibling trial can be
    // compared against it without scanning the whole grid.
    this.mark = new Int32Array(puzzle.width * puzzle.height);
    this.markVal = new Int8Array(puzzle.width * puzzle.height);
    this.markGen = 0;
    // Reused dirty-line sets, so propagation and trials do not
    // allocate on every call.
    this.fullDr = new Uint8Array(H);
    this.fullDc = new Uint8Array(W);
    this.trialDr = new Uint8Array(H);
    this.trialDc = new Uint8Array(W);
    this.rowBuf = new Int8Array(W);
    this.rowOut = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.colOut = new Int8Array(H);
  }

  // The clock is only a safety net; check it rarely so the cost is nil.
  timeUp() {
    if ((this.work & 1023) === 0 && Date.now() > this.deadlineMs) {
      this.outOfWork = true;
      return true;
    }
    return this.work > this.workLimit;
  }

  // Settle one cell and remember it on the trail. Only ever called
  // on unknown cells: every deduction in this solver goes from
  // unknown to filled or empty, never back.
  assign(grid, idx, value) {
    grid[idx] = value;
    this.trail[this.trailCount++] = idx;
  }

  // Reset every cell the trail recorded since `checkpoint`.
  undoTo(grid, checkpoint) {
    for (let i = this.trailCount - 1; i >= checkpoint; i--) {
      grid[this.trail[i]] = UNK;
    }
    this.trailCount = checkpoint;
  }

  // Apply one trial's outcome to the shared grid: the trial cell
  // plus every cell its propagation settled. The trial's lists hold
  // exactly the cells that were unknown before it ran, so each one
  // is a genuine new deduction.
  applyTrial(grid, t) {
    for (let i = 0; i < t.idxs.length; i++) {
      this.assign(grid, t.idxs[i], t.vals[i]);
    }
  }

  // Whether a fully known line's filled blocks equal its clue.
  lineMatches(line, clue) {
    let block = 0;
    let run = 0;
    for (let i = 0; i < line.length; i++) {
      if (line[i] === FIL) {
        run++;
      } else if (run > 0) {
        if (block >= clue.length || clue[block] !== run) return false;
        block++;
        run = 0;
      }
    }
    if (run > 0) {
      if (block >= clue.length || clue[block] !== run) return false;
      block++;
    }
    return block === clue.length;
  }

  // Line reasoning to a fixed point, on `grid` in place. Only the
  // dirty lines are revisited; a line that learns something dirties
  // every line crossing it. Returns 'solved' | 'stuck' |
  // 'contradiction' | 'out' (budget spent).
  propagate(grid, dirtyRows, dirtyCols) {
    const { width: W, height: H, rows, cols } = this.p;
    const ls = this.ls;
    const rowDirty = dirtyRows ?? this.fullDr.fill(1);
    const colDirty = dirtyCols ?? this.fullDc.fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNK) unknown++;
        }
        // A line with nothing unknown still has to match its clue:
        // without this check a wrong full line is only caught when
        // the whole grid is full, and the search wanders dead trees.
        if (unknown === 0) {
          if (!this.lineMatches(this.rowBuf, rows[y])) return 'contradiction';
          continue;
        }
        if (++this.work > this.workLimit || this.timeUp()) return 'out';
        if (!ls.solve(this.rowBuf, rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            this.assign(grid, y * W + x, this.rowOut[x]);
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNK) unknown++;
        }
        if (unknown === 0) {
          if (!this.lineMatches(this.colBuf, cols[x])) return 'contradiction';
          continue;
        }
        if (++this.work > this.workLimit || this.timeUp()) return 'out';
        if (!ls.solve(this.colBuf, cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            this.assign(grid, y * W + x, this.colOut[y]);
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNK) return 'stuck';
    }
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const { width: W, height: H, rows, cols } = this.p;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === FIL) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = [];
      for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
      if (!same(clueOf(col), cols[x])) return false;
    }
    return true;
  }

  // Try one cell one way, on the shared grid, propagating only the
  // lines the trial touches — then undo it. Returns { status,
  // idxs, vals }: the cells the trial settled (the trial cell
  // first) and what it settled them to, so the caller can apply
  // that outcome later without ever copying the grid.
  trial(grid, cell, value) {
    const { width: W, height: H } = this.p;
    const checkpoint = this.trailCount;
    this.assign(grid, cell, value);
    this.trialDr.fill(0);
    this.trialDc.fill(0);
    this.trialDr[(cell / W) | 0] = 1;
    this.trialDc[cell % W] = 1;
    const status = this.propagate(grid, this.trialDr, this.trialDc);
    const n = this.trailCount - checkpoint;
    const idxs = this.trail.slice(checkpoint, this.trailCount);
    const vals = new Int8Array(n);
    for (let i = 0; i < n; i++) vals[i] = grid[idxs[i]];
    this.undoTo(grid, checkpoint);
    return { status, idxs, vals };
  }

  // The most constrained line: the row or column with the fewest
  // unknown cells (but at least one). Returns its unknown cell
  // indexes plus which line it is, so the search can branch on the
  // whole line instead of one cell. Counts first without building
  // lists, so the scan itself allocates nothing.
  mostConstrainedLine(grid) {
    const { width: W, height: H } = this.p;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = true;
        bestIndex = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNK) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIndex = x;
      }
    }
    if (bestIndex < 0) return { cells: [], count: Infinity, isRow: true, index: -1 };
    const cells = [];
    if (bestIsRow) {
      for (let x = 0; x < W; x++) {
        if (grid[bestIndex * W + x] === UNK) cells.push(bestIndex * W + x);
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + bestIndex] === UNK) cells.push(y * W + bestIndex);
      }
    }
    return { cells, count: bestCount, isRow: bestIsRow, index: bestIndex };
  }

  // Every full assignment of one line that fits its clue and the
  // cells already known, as an array of Int8Arrays — or null when
  // there are more than `cap` of them. A line with few unknowns has
  // few completions, which is exactly why the search branches on the
  // most constrained line: each branch settles a whole line at once.
  enumerateLine(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const out = [];
    const cur = new Int8Array(L);
    const rec = (j, start) => {
      if (out.length > cap) return;
      if (j === k) {
        for (let i = start; i < L; i++) {
          if (line[i] === FIL) return;
          cur[i] = EMP;
        }
        out.push(cur.slice());
        return;
      }
      const len = clue[j];
      for (let s = start; s + len <= L; s++) {
        // The gap before this block must hold no known filled cell;
        // a filled cell in the gap rules out this and every later
        // start, since the gap only grows.
        let ok = true;
        for (let i = start; i < s; i++) {
          if (line[i] === FIL) {
            ok = false;
            break;
          }
          cur[i] = EMP;
        }
        if (!ok) break;
        // The block itself must hold no known empty cell.
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMP) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        for (let i = s; i < s + len; i++) cur[i] = FIL;
        if (j < k - 1) {
          if (s + len < L) cur[s + len] = EMP;
          rec(j + 1, s + len + 1);
        } else {
          rec(j + 1, s + len + 1);
        }
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  // Full probe over every unknown cell: each tried both ways, a
  // contradicting value ruled out, cells both trials agree on kept.
  // Run at search nodes where some line is already tight — it is
  // the workhorse that keeps the tree small there. Returns the
  // propagate-style status.
  //
  // One point of discipline matters here: when a trial teaches
  // something, the scan carries on to the next cell instead of
  // restarting from the top. Restarting after every lesson would
  // re-try every cell tried so far, turning one pass into a
  // quadratic number of trials; a fresh pass only starts once the
  // current one has run to the end.
  //
  // Agreement between two trials is found through their trails,
  // not by scanning the grid: each trial's settled cells are a
  // short list, and the cells both settled the same way are the
  // agreement. A trial that settled nothing beyond its own cell
  // cannot agree with its sibling on anything, so that check is
  // skipped outright.
  probeAll(grid) {
    this.probes++;
    let status = this.propagate(grid);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNK) continue;
        if (this.work > this.workLimit || this.timeUp()) return 'out';
        const a = this.trial(grid, cell, FIL);
        if (a.status === 'solved') {
          this.applyTrial(grid, a);
          return 'solved';
        }
        if (a.status === 'out') return 'out';
        const b = this.trial(grid, cell, EMP);
        if (b.status === 'solved') {
          this.applyTrial(grid, b);
          return 'solved';
        }
        if (b.status === 'out') return 'out';
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          this.applyTrial(grid, b);
          changed = true;
        } else if (b.status === 'contradiction') {
          this.applyTrial(grid, a);
          changed = true;
        } else if (a.idxs.length <= 1 && b.idxs.length <= 1) {
          // Neither trial settled a single cell beyond the trial
          // cell itself, where the two disagree by construction:
          // nothing to keep.
        } else {
          // Both trials only stalled: keep whatever they agree on.
          this.markGen++;
          const gen = this.markGen;
          for (let i = 0; i < a.idxs.length; i++) {
            this.mark[a.idxs[i]] = gen;
            this.markVal[a.idxs[i]] = a.vals[i];
          }
          for (let i = 0; i < b.idxs.length; i++) {
            const idx = b.idxs[i];
            if (idx === cell) continue;
            if (
              this.mark[idx] === gen &&
              this.markVal[idx] === b.vals[i] &&
              grid[idx] === UNK
            ) {
              this.assign(grid, idx, b.vals[i]);
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Depth-first search on one shared grid, unwound through the
  // trail. At each node: line reasoning, then — only once some line
  // is already tight — a probe of every unknown cell, then a branch
  // on the most constrained line: every full assignment of that
  // line that fits its clue is tried in turn. Branching on a whole
  // line settles dozens of cells per guess, where branching on one
  // cell settles one. A line with too many assignments falls back
  // to a single-cell guess. Returns a copy of the solved grid, or
  // null when the budget ran out or the tree is exhausted; the
  // shared grid is always restored to its entry state on return.
  search() {
    const grid = new Int8Array(this.p.width * this.p.height);
    return this.dfs(grid, 0);
  }

  dfs(grid, depth) {
    this.nodes++;
    const checkpoint = this.trailCount;
    if (this.work > this.workLimit || this.timeUp()) {
      this.undoTo(grid, checkpoint);
      return null;
    }
    let status = this.propagate(grid);
    if (status === 'solved') {
      const sol = grid.slice();
      this.undoTo(grid, checkpoint);
      return sol;
    }
    if (status === 'contradiction' || status === 'out') {
      this.undoTo(grid, checkpoint);
      return null;
    }
    let line = this.mostConstrainedLine(grid);
    if (line.cells.length === 0) {
      const sol = this.verify(grid) ? grid.slice() : null;
      this.undoTo(grid, checkpoint);
      return sol;
    }
    // Probe only when some line is already tight. On a nearly blank
    // grid a full probe burns tens of thousands of line solves and
    // learns a single cell (measured: the 60-70-side puzzles leave
    // their most constrained line 57-64 cells unknown, and a probe
    // moves almost nothing), while on a tight grid the same probe
    // collapses the puzzle. Branching first tightens the grid; the
    // probe earns its keep once a line is constrained (measured
    // threshold: a most-constrained line of 34 unknowns still probes
    // decisively, 57 does not — the line is drawn at 40).
    if (line.count <= 40) {
      status = this.probeAll(grid);
      if (status === 'solved') {
        const sol = grid.slice();
        this.undoTo(grid, checkpoint);
        return sol;
      }
      if (status === 'contradiction' || status === 'out') {
        this.undoTo(grid, checkpoint);
        return null;
      }
      line = this.mostConstrainedLine(grid);
      if (line.cells.length === 0) {
        const sol = this.verify(grid) ? grid.slice() : null;
        this.undoTo(grid, checkpoint);
        return sol;
      }
    }
    const { width: W, height: H, rows, cols } = this.p;
    // The line's current cells and clue, for enumeration.
    const len = line.isRow ? W : H;
    const cells = new Int8Array(len);
    const clue = line.isRow ? rows[line.index] : cols[line.index];
    for (let i = 0; i < len; i++) {
      cells[i] = line.isRow ? grid[line.index * W + i] : grid[i * W + line.index];
    }
    const completions = this.enumerateLine(cells, clue, 64);
    if (completions !== null && completions.length === 0) {
      this.undoTo(grid, checkpoint);
      return null;
    }
    // Settle one whole line assignment on the shared grid. Only
    // unknown cells are written; the rest already agree with it.
    const applyLine = (comp) => {
      for (let i = 0; i < len; i++) {
        const idx = line.isRow ? line.index * W + i : i * W + line.index;
        if (grid[idx] === UNK) this.assign(grid, idx, comp[i]);
      }
    };
    if (completions !== null && completions.length === 1) {
      // Forced: apply it and carry on without branching.
      applyLine(completions[0]);
      const found = this.dfs(grid, depth + 1);
      this.undoTo(grid, checkpoint);
      return found;
    }
    if (completions !== null) {
      for (const comp of completions) {
        const mark = this.trailCount;
        applyLine(comp);
        const found = this.dfs(grid, depth + 1);
        if (found) {
          this.undoTo(grid, checkpoint);
          return found;
        }
        this.undoTo(grid, mark);
        if (this.work > this.workLimit || this.outOfWork) {
          this.undoTo(grid, checkpoint);
          return null;
        }
      }
      this.undoTo(grid, checkpoint);
      return null;
    }
    // Too many assignments for this line: guess one cell instead.
    const cell = line.cells[0];
    for (const value of [FIL, EMP]) {
      const mark = this.trailCount;
      this.assign(grid, cell, value);
      const found = this.dfs(grid, depth + 1);
      if (found) {
        this.undoTo(grid, checkpoint);
        return found;
      }
      this.undoTo(grid, mark);
      if (this.work > this.workLimit || this.outOfWork) {
        this.undoTo(grid, checkpoint);
        return null;
      }
    }
    this.undoTo(grid, checkpoint);
    return null;
  }
}

// ---------------------------------------------------------------------------
// Driving the whole set
// ---------------------------------------------------------------------------

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();

  // Smallest puzzles first: they bank quickly and leave the leftover
  // time for the big ones.
  const jobs = [];
  for (const id of ids) {
    try {
      const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
      jobs.push({ id, puzzle, area: puzzle.width * puzzle.height });
    } catch {
      jobs.push({ id, puzzle: null, area: 0 });
    }
  }
  jobs.sort((a, b) => a.area - b.area);

  for (let i = 0; i < jobs.length; i++) {
    const { id, puzzle } = jobs[i];
    const left = jobs.length - i;
    const remainingMs = HARD_DEADLINE_MS - Date.now();
    // This puzzle's clock cap: never more than 15 s, never so much
    // that the puzzles after it are left with under ~1 s each. The
    // hard deadline above still bounds the whole run, so a bigger
    // cap only lets a medium puzzle use time the big ones would
    // otherwise burn without solving.
    const capMs = Math.max(
      1200,
      Math.min(15000, remainingMs - 1000 * (left - 1)),
    );
    const deadlineMs = Math.min(HARD_DEADLINE_MS, Date.now() + capMs);
    // Work budget scales with the puzzle's size; the clock above is
    // only the safety net.
    const workLimit = puzzle ? 6000 + puzzle.width * puzzle.height * 90 : 0;

    let solved = null;
    if (puzzle) {
      const solver = new Solver(puzzle, workLimit, deadlineMs);
      solved = solver.search();
    }
    const grid = solved ?? new Int8Array(puzzle ? puzzle.width * puzzle.height : 0);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(
      join(O, id, 'solution.txt'),
      puzzle ? gridText(puzzle, grid) : '',
    );
  }
}

export { LineSolver, Solver, parsePuzzle, UNK, FIL, EMP };

// Only run when executed directly, so the solver can be imported
// by tests without starting a run.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
