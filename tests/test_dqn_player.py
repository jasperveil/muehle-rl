import pytest

torch = pytest.importorskip("torch")

from muehle.dqn_player import DQNPlayer
from muehle.game import BLACK, WHITE, new_game
from muehle.players import RandomPlayer
from muehle.qnet import QNetwork


@pytest.mark.parametrize("wrapped", [True, False])
def test_loads_checkpoint_and_plays_legal_moves_as_both_colours(tmp_path, wrapped):
    net = QNetwork(hidden=64)
    path = tmp_path / "ckpt.pt"
    torch.save({"model": net.state_dict(), "step": 5} if wrapped else net.state_dict(), path)
    ai = DQNPlayer(str(path))
    for ai_colour in (WHITE, BLACK):
        s, other = new_game(), RandomPlayer(seed=0)
        while not s.is_over():
            a = (ai if s.to_move == ai_colour else other).choose(s)
            assert a in s.legal_actions()
            s = s.apply(a)
