"""The browser (web/engine.js) must run an exported model exactly like PyTorch does."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from muehle.env import action_mask, encode
from muehle.export_model import export
from muehle.game import new_game
from muehle.qnet import QNetwork

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_browser_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    net = QNetwork()
    with torch.no_grad():                       # spread the outputs so the argmax is not a near-tie
        for p in net.parameters():
            p.mul_(3.0)
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"model": net.state_dict(), "step": 1}, ckpt)
    export(str(ckpt), str(tmp_path / "model.json"))

    rng, states, payload = random.Random(0), [], []
    for _ in range(8):
        s = new_game(flying=True, draw_plies=100)
        while not s.is_over():
            states.append(s)
            payload.append({"board": list(s.board), "to_move": s.to_move, "in_hand": list(s.in_hand),
                            "pending": s.pending_removal, "since": s.plies_since_removal, "ply": s.ply,
                            "flying": True, "draw_plies": 100})
            s = s.apply(rng.choice(s.legal_actions()))
    out = subprocess.run(["node", str(ROOT / "tests/js_model_runner.js"), str(tmp_path / "model.json")],
                         input=json.dumps(payload), capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    assert len(js) == len(states) > 300

    agree = 0
    for s, j in zip(states, js):
        obs = encode(s)
        assert np.allclose(j["obs"], obs)                                # same board encoding
        with torch.no_grad():
            q = net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        mask = action_mask(s)
        assert np.allclose(np.array(j["q"])[mask], q[mask], atol=1e-3)  # same Q-values
        legal_q = np.where(mask, q, -np.inf)
        best = int(legal_q.argmax())
        second = np.sort(legal_q[mask])[-2] if mask.sum() > 1 else -np.inf
        if j["action"] == best:
            agree += 1
        else:                                                            # only allowed on a near-tie
            assert legal_q[best] - second < 1e-3
    assert agree / len(states) > 0.99


def test_rejects_wrong_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"hello": 1}')
    r = subprocess.run(["node", str(ROOT / "tests/js_model_runner.js"), str(bad)], input="[]",
                       capture_output=True, text=True)
    assert r.returncode != 0 and "not a Mühle model file" in r.stderr
