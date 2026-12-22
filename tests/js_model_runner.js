// argv[2] = model.json; stdin = JSON states. Prints Q-values and the greedy action per state.
const fs = require("fs");
const M = require("../web/engine.js");
const model = M.loadModel(fs.readFileSync(process.argv[2], "utf8"));
const states = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(states.map(st => {
  const s = Object.assign(M.newGame({ flying: st.flying, drawPlies: st.draw_plies }), {
    board: st.board, toMove: st.to_move, inHand: st.in_hand, pending: st.pending, sinceRemoval: st.since, ply: st.ply });
  return { obs: Array.from(M.encode(s)), q: Array.from(M.qValues(model, s)), action: M.modelChoose(model, s, 0) };
})));
