// Reads JSON states on stdin, prints legal actions, result and evaluation for each.
const M = require("../web/engine.js");
const states = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = states.map(st => {
  const s = Object.assign(M.newGame({ flying: st.flying, drawPlies: st.draw_plies }), {
    board: st.board, toMove: st.to_move, inHand: st.in_hand, pending: st.pending, sinceRemoval: st.since, ply: st.ply });
  return { legal: M.legalActions(s).sort((a, b) => a - b), result: M.result(s), eval: M.evaluate(s) };
});
process.stdout.write(JSON.stringify(out));
