/* Mühle rules + minimax, a line-for-line port of muehle/game.py and
   muehle/players.py. tests/test_js_parity.py checks the two agree.
   Works in the browser (window.Muehle) and in Node (require). */
(function (root) {
  "use strict";
  const N = 24, EMPTY = 0, WHITE = 1, BLACK = 2, PIECES = 9;
  const MOVE_OFFSET = 24, REMOVE_OFFSET = 24 + 24 * 24, N_ACTIONS = REMOVE_OFFSET + 24;

  const ringXY = (r, k) => { const lo = r, hi = 6 - r;
    return [[lo, lo], [3, lo], [hi, lo], [hi, 3], [hi, hi], [3, hi], [lo, hi], [lo, 3]][k]; };
  const COORDS = Array.from({ length: N }, (_, i) => ringXY(Math.floor(i / 8), i % 8));
  const LABELS = COORDS.map(([x, y]) => "abcdefg"[x] + (7 - y));
  const ADJACENT = Array.from({ length: N }, (_, i) => {
    const r = Math.floor(i / 8), k = i % 8, out = [8 * r + (k + 1) % 8, 8 * r + (k + 7) % 8];
    if (k % 2 === 1) { if (r > 0) out.push(i - 8); if (r < 2) out.push(i + 8); }
    return out.sort((a, b) => a - b);
  });
  const MILLS = [];
  for (let r = 0; r < 3; r++) for (const k of [0, 2, 4, 6])
    MILLS.push([0, 1, 2].map(d => 8 * r + (k + d) % 8).sort((a, b) => a - b));
  for (const k of [1, 3, 5, 7]) MILLS.push([k, k + 8, k + 16]);
  const MILLS_BY_POINT = Array.from({ length: N }, (_, i) => MILLS.filter(m => m.includes(i)));

  const opponent = p => (p === WHITE ? BLACK : WHITE);
  const placeAction = to => to;
  const moveAction = (f, t) => MOVE_OFFSET + f * N + t;
  const removeAction = p => REMOVE_OFFSET + p;
  function decode(a) {
    if (a < MOVE_OFFSET) return { kind: "place", from: null, to: a };
    if (a < REMOVE_OFFSET) return { kind: "move", from: Math.floor((a - MOVE_OFFSET) / N), to: (a - MOVE_OFFSET) % N };
    return { kind: "remove", from: null, to: a - REMOVE_OFFSET };
  }
  function actionToStr(a) {
    const d = decode(a);
    return d.kind === "place" ? LABELS[d.to] : d.kind === "move" ? LABELS[d.from] + "-" + LABELS[d.to] : "x" + LABELS[d.to];
  }

  function newGame(rules) {
    return { board: Array(N).fill(EMPTY), toMove: WHITE, inHand: [PIECES, PIECES], pending: false,
             sinceRemoval: 0, ply: 0, rules: Object.assign({ flying: true, drawPlies: 100 }, rules || {}) };
  }
  const hand = (s, p) => s.inHand[p - 1];
  const onBoard = (s, p) => { let n = 0; for (const v of s.board) if (v === p) n++; return n; };
  const total = (s, p) => hand(s, p) + onBoard(s, p);
  function phase(s, p) {
    p = p || s.toMove;
    if (hand(s, p) > 0) return "place";
    if (s.rules.flying && onBoard(s, p) === 3) return "fly";
    return "move";
  }
  function inMill(s, i) {
    const p = s.board[i];
    return p !== EMPTY && MILLS_BY_POINT[i].some(m => m.every(q => s.board[q] === p));
  }
  function removable(s) {
    const opp = opponent(s.toMove), theirs = [];
    for (let i = 0; i < N; i++) if (s.board[i] === opp) theirs.push(i);
    const free = theirs.filter(i => !inMill(s, i));
    return free.length ? free : theirs;
  }
  function candidates(s) {
    if (s.pending) return removable(s).map(removeAction);
    const b = s.board, me = s.toMove, empties = [], mine = [];
    for (let i = 0; i < N; i++) { if (b[i] === EMPTY) empties.push(i); else if (b[i] === me) mine.push(i); }
    const ph = phase(s);
    if (ph === "place") return empties.map(placeAction);
    const out = [];
    if (ph === "fly") { for (const f of mine) for (const t of empties) out.push(moveAction(f, t)); }
    else { for (const f of mine) for (const t of ADJACENT[f]) if (b[t] === EMPTY) out.push(moveAction(f, t)); }
    return out;
  }
  function result(s) {
    if (s.pending) return null;
    for (const p of [WHITE, BLACK]) if (total(s, p) < 3) return opponent(p);
    if (candidates(s).length === 0) return opponent(s.toMove);
    if (s.sinceRemoval >= s.rules.drawPlies) return 0;
    return null;
  }
  const legalActions = s => (result(s) !== null ? [] : candidates(s));

  function apply(s, a, unchecked) {
    if (!unchecked && !legalActions(s).includes(a)) throw new Error("illegal action " + actionToStr(a));
    const d = decode(a), board = s.board.slice(), me = s.toMove, inHand = s.inHand.slice();
    if (d.kind === "remove") {
      board[d.to] = EMPTY;
      return Object.assign({}, s, { board, toMove: opponent(me), pending: false, sinceRemoval: 0, ply: s.ply + 1 });
    }
    if (d.kind === "place") inHand[me - 1]--; else board[d.from] = EMPTY;
    board[d.to] = me;
    const mill = MILLS_BY_POINT[d.to].some(m => m.every(q => board[q] === me));
    if (mill && board.includes(opponent(me)))
      return Object.assign({}, s, { board, inHand, pending: true, ply: s.ply + 1 });
    return Object.assign({}, s, { board, inHand, toMove: opponent(me), sinceRemoval: s.sinceRemoval + 1, ply: s.ply + 1 });
  }

  // ----- AI -------------------------------------------------------------
  const WIN = 100000;
  function mobility(s, p) {
    let n = 0;
    for (let i = 0; i < N; i++) if (s.board[i] === p) for (const t of ADJACENT[i]) if (s.board[t] === EMPTY) n++;
    return n;
  }
  function evaluate(s) {
    const r = result(s);
    if (r !== null) return r === 0 ? 0 : r === WHITE ? WIN : -WIN;
    let score = 0;
    for (const [p, sign] of [[WHITE, 1], [BLACK, -1]]) {
      score += sign * 100 * total(s, p);
      for (const m of MILLS) {
        let mine = 0, empty = 0;
        for (const q of m) { if (s.board[q] === p) mine++; else if (s.board[q] === EMPTY) empty++; }
        if (mine === 3) score += sign * 8; else if (mine === 2 && empty === 1) score += sign * 4;
      }
      if (hand(s, p) === 0 && phase(s, p) === "move") score += sign * 2 * mobility(s, p);
    }
    if (s.pending) score += s.toMove === WHITE ? 100 : -100;
    return score;
  }
  function search(s, depth, alpha, beta) {
    const r = result(s);
    if (r !== null) return r === 0 ? 0 : r === WHITE ? WIN + depth : -WIN - depth;
    if (depth <= 0) return evaluate(s);
    const max = s.toMove === WHITE;
    let val = max ? -Infinity : Infinity;
    for (const a of candidates(s)) {
      const v = search(apply(s, a, true), depth - 1, alpha, beta);
      if (max) { val = Math.max(val, v); alpha = Math.max(alpha, v); }
      else { val = Math.min(val, v); beta = Math.min(beta, v); }
      if (alpha >= beta) break;
    }
    return val;
  }
  const LEVELS = { easy: [1, 0.35], medium: [2, 0.1], hard: [4, 0] };
  function chooseMove(s, level, rand) {
    rand = rand || Math.random;
    const [depth, blunder] = LEVELS[level] || LEVELS.medium;
    const actions = legalActions(s);
    if (rand() < blunder) return actions[Math.floor(rand() * actions.length)];
    for (let i = actions.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [actions[i], actions[j]] = [actions[j], actions[i]]; }
    const max = s.toMove === WHITE;
    let best = actions[0], bestVal = null, alpha = -Infinity, beta = Infinity;
    for (const a of actions) {
      const v = search(apply(s, a, true), depth - 1, alpha, beta);
      if (bestVal === null || (max ? v > bestVal : v < bestVal)) { best = a; bestVal = v; }
      if (max) alpha = Math.max(alpha, v); else beta = Math.min(beta, v);
    }
    return best;
  }

  // ----- trained DQN (exported by muehle/export_model.py) ----------------
  // Same observation as muehle/env.py encode(): 24 x mine, 24 x theirs, 24 x empty,
  // then 9 scalars, always from the point of view of the side to move.
  function encode(s) {
    const me = s.toMove, them = opponent(me), x = new Float32Array(3 * N + 9), ph = phase(s);
    for (let i = 0; i < N; i++) {
      const v = s.board[i];
      x[i] = v === me ? 1 : 0; x[N + i] = v === them ? 1 : 0; x[2 * N + i] = v === EMPTY ? 1 : 0;
    }
    const sc = [hand(s, me) / PIECES, hand(s, them) / PIECES, onBoard(s, me) / PIECES, onBoard(s, them) / PIECES,
      s.pending ? 1 : 0, ph === "place" ? 1 : 0, ph === "move" ? 1 : 0, ph === "fly" ? 1 : 0,
      s.sinceRemoval / s.rules.drawPlies];
    for (let k = 0; k < 9; k++) x[3 * N + k] = sc[k];
    return x;
  }
  function loadModel(json) {
    const m = typeof json === "string" ? JSON.parse(json) : json;
    if (!m || m.format !== "muehle-dqn-mlp-v1" || !Array.isArray(m.layers) || !m.layers.length)
      throw new Error("not a Mühle model file");
    const layers = m.layers.map(l => {
      if (l.w.length !== l.in * l.out || l.b.length !== l.out) throw new Error("broken layer sizes");
      return { in: l.in, out: l.out, w: Float32Array.from(l.w), b: Float32Array.from(l.b) };
    });
    if (layers[0].in !== 3 * N + 9 || layers[layers.length - 1].out !== N_ACTIONS)
      throw new Error("model does not fit this board (" + layers[0].in + " inputs, " + layers[layers.length - 1].out + " outputs)");
    return { step: m.step, layers };
  }
  function qValues(model, s) {
    let x = encode(s);
    model.layers.forEach((l, k) => {
      const y = new Float32Array(l.out), last = k === model.layers.length - 1;
      for (let o = 0; o < l.out; o++) {
        let acc = l.b[o]; const row = o * l.in;
        for (let i = 0; i < l.in; i++) acc += l.w[row + i] * x[i];
        y[o] = last || acc > 0 ? acc : 0;                       // ReLU except after the last layer
      }
      x = y;
    });
    return x;
  }
  function modelChoose(model, s, epsilon, rand) {
    rand = rand || Math.random;
    const legal = legalActions(s);
    if (epsilon && rand() < epsilon) return legal[Math.floor(rand() * legal.length)];
    const q = qValues(model, s);
    let best = legal[0];
    for (const a of legal) if (q[a] > q[best]) best = a;    // argmax over legal actions only
    return best;
  }

  const api = { N, EMPTY, WHITE, BLACK, PIECES, N_ACTIONS, COORDS, LABELS, ADJACENT, MILLS, LEVELS,
    opponent, placeAction, moveAction, removeAction, decode, actionToStr, newGame, hand, onBoard, total,
    phase, inMill, removable, legalActions, result, apply, evaluate, chooseMove,
    encode, loadModel, qValues, modelChoose };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Muehle = api;
})(typeof self !== "undefined" ? self : this);
