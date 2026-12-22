import random

import numpy as np
import pytest

from muehle.board import LABEL_TO_INDEX as L
from muehle.game import BLACK, EMPTY, WHITE, State, move_action, opponent, remove_action
from muehle.players import RandomPlayer
from muehle.vs_env import VsOpponentEnv


def play_random_episode(env, rng):
    obs, mask = env.reset()
    total, done = 0.0, False
    while not done:
        assert env.state.to_move == env.agent           # always the agent's decision
        assert mask.any()
        a = rng.choice(np.flatnonzero(mask).tolist())
        obs, r, done, mask = env.step(a)
        assert obs.shape == (81,) and mask.shape == (624,)
        total += r
    assert not mask.any()                               # finished game: no legal actions
    return total, env.outcome()


def test_random_vs_random_is_even():
    env = VsOpponentEnv(RandomPlayer(seed=0), agent_color=None, seed=0)
    rng = random.Random(1)
    outcomes = [play_random_episode(env, rng)[1] for _ in range(300)]
    assert set(outcomes) <= {-1, 0, 1}
    win = outcomes.count(1) / len(outcomes)
    assert 0.3 < win < 0.7, win


@pytest.mark.parametrize("color", [WHITE, BLACK])
def test_agent_always_gets_its_colour(color):
    env = VsOpponentEnv(RandomPlayer(seed=0), agent_color=color, seed=0)
    env.reset()
    assert env.agent == color and env.state.to_move == color
    if color == BLACK:
        assert env.state.ply == 1                       # White (the opponent) already placed


def test_random_colour_uses_both():
    env = VsOpponentEnv(RandomPlayer(seed=0), agent_color=None, seed=3)
    colours = set()
    for _ in range(20):
        env.reset()
        colours.add(env.agent)
    assert colours == {WHITE, BLACK}


def test_without_shaping_return_equals_outcome():
    env = VsOpponentEnv(RandomPlayer(seed=2), agent_color=None, seed=2, capture_reward=0.0)
    rng = random.Random(2)
    for _ in range(50):
        total, outcome = play_random_episode(env, rng)
        assert total == outcome


def test_shaping_return_is_outcome_plus_material():
    c = 0.1
    env = VsOpponentEnv(RandomPlayer(seed=4), agent_color=None, seed=4, capture_reward=c)
    rng = random.Random(4)
    for _ in range(50):
        total, outcome = play_random_episode(env, rng)
        taken = 9 - env.state.total(opponent(env.agent))
        lost = 9 - env.state.total(env.agent)
        assert total == pytest.approx(outcome + c * (taken - lost))


def board(white=(), black=()):
    b = [EMPTY] * 24
    for p in white:
        b[L[p]] = WHITE
    for p in black:
        b[L[p]] = BLACK
    return tuple(b)


class Scripted:
    """Opponent that must never be asked to move."""
    def choose(self, state):
        raise AssertionError("opponent asked to move during the agent's turn")


def test_mill_gives_agent_another_turn_and_capture_reward():
    env = VsOpponentEnv(Scripted(), agent_color=WHITE)
    env.agent = WHITE
    env.state = State(board=board(["a7", "d7", "g1"], ["a1", "d1", "b2", "f2"]), in_hand=(0, 0))
    obs, r, done, mask = env.step(move_action(L["g1"], L["g7"]))    # closes a7-d7-g7
    assert env.state.pending_removal and env.state.to_move == WHITE
    assert r == 0.0 and not done
    assert mask.sum() == 4                                           # four stones to choose from
    env.opponent = RandomPlayer(seed=0)
    obs, r, done, mask = env.step(remove_action(L["f2"]))
    assert r == pytest.approx(0.1) and not done                      # 4 -> 3 black stones, game goes on


def test_winning_capture_gives_win_plus_shaping():
    env = VsOpponentEnv(Scripted(), agent_color=WHITE)
    env.agent = WHITE
    env.state = State(board=board(["a7", "d7", "g1"], ["a1", "d1", "f2"]), in_hand=(0, 0))
    env.step(move_action(L["g1"], L["g7"]))
    obs, r, done, mask = env.step(remove_action(L["f2"]))
    assert done and r == pytest.approx(1.1) and env.outcome() == 1


def test_illegal_action_raises():
    env = VsOpponentEnv(RandomPlayer(seed=0))
    obs, mask = env.reset()
    illegal = int(np.flatnonzero(~mask)[0])
    with pytest.raises(ValueError):
        env.step(illegal)
