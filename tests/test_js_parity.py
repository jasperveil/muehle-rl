"""The browser engine (web/engine.js) must follow exactly the same rules as Python."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from muehle.board import ADJACENT, LABELS, MILLS
from muehle.game import new_game
from muehle.players import evaluate

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_node(states):
    out = subprocess.run(["node", str(ROOT / "tests/js_parity_runner.js")], input=json.dumps(states),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_geometry_matches():
    js = subprocess.run(["node", "-e", "const M=require('./web/engine.js');"
                         "console.log(JSON.stringify([M.LABELS,M.ADJACENT,M.MILLS]))"],
                        cwd=ROOT, capture_output=True, text=True, check=True)
    labels, adj, mills = json.loads(js.stdout)
    assert labels == list(LABELS)
    assert adj == [list(a) for a in ADJACENT]
    assert sorted(map(tuple, mills)) == sorted(MILLS)


@pytest.mark.parametrize("flying", [True, False])
def test_rules_match_over_random_games(flying):
    rng = random.Random(1 if flying else 2)
    pystates, payload = [], []
    for _ in range(60):
        s = new_game(flying=flying, draw_plies=rng.choice([40, 100]))
        while True:
            pystates.append(s)
            payload.append({"board": list(s.board), "to_move": s.to_move, "in_hand": list(s.in_hand),
                            "pending": s.pending_removal, "since": s.plies_since_removal, "ply": s.ply,
                            "flying": flying, "draw_plies": s.rules.draw_plies})
            if s.is_over():
                break
            s = s.apply(rng.choice(s.legal_actions()))
    js = run_node(payload)
    assert len(js) == len(pystates) > 1000
    for s, j in zip(pystates, js):
        assert j["legal"] == sorted(s.legal_actions())
        assert j["result"] == s.result()
        assert j["eval"] == evaluate(s)
