import random

import numpy as np
import pytest

from muehle.board import ADJACENT, LABEL_TO_INDEX as L, MILLS
from muehle.env import OBS_SIZE, MuehleEnv, action_mask, encode
from muehle.game import (BLACK, EMPTY, N_ACTIONS, WHITE, Rules, State, decode_action, move_action,
                         new_game, place_action, remove_action)
from muehle.players import MinimaxPlayer, RandomPlayer


def board(white=(), black=()):
    b = [EMPTY] * 24
    for p in white:
        b[L[p]] = WHITE
    for p in black:
        b[L[p]] = BLACK
    return tuple(b)


def test_geometry():
    assert len(MILLS) == 16
    assert sum(len(a) for a in ADJACENT) == 64  # 32 lines, counted twice
    assert all(i in ADJACENT[j] for i in range(24) for j in ADJACENT[i])
    assert set(ADJACENT[L["d6"]]) == {L["b6"], L["f6"], L["d7"], L["d5"]}
    assert set(ADJACENT[L["a7"]]) == {L["d7"], L["a4"]}


def test_action_roundtrip():
    for a in range(N_ACTIONS):
        kind, f, t = decode_action(a)
        back = {"place": lambda: place_action(t), "move": lambda: move_action(f, t),
                "remove": lambda: remove_action(t)}[kind]()
        assert back == a


def test_mill_in_placing_phase_triggers_removal():
    s = State(board=board(["a7", "d7"], ["a1", "b2"]), in_hand=(7, 7))
    s = s.apply(place_action(L["g7"]))
    assert s.pending_removal and s.to_move == WHITE
    assert sorted(s.legal_actions()) == sorted(remove_action(L[p]) for p in ("a1", "b2"))
    s = s.apply(remove_action(L["a1"]))
    assert s.to_move == BLACK and s.board[L["a1"]] == EMPTY and not s.pending_removal


def test_pieces_in_mill_are_protected_unless_all_are():
    s = State(board=board(["a7", "d7", "g7"], ["a1", "d1", "g1", "f2"]), in_hand=(0, 0),
              pending_removal=True)
    assert s.legal_actions() == [remove_action(L["f2"])]
    s2 = State(board=board(["a7", "d7", "g7"], ["a1", "d1", "g1"]), in_hand=(0, 0), pending_removal=True)
    assert len(s2.legal_actions()) == 3


def test_moving_only_to_adjacent_empty():
    s = State(board=board(["a7", "b6", "c5", "e3"], ["d7", "a4", "d1", "g1"]), in_hand=(0, 0))
    moves = {(decode_action(a)[1], decode_action(a)[2]) for a in s.legal_actions()}
    assert (L["a7"], L["d7"]) not in moves  # occupied
    assert (L["b6"], L["d6"]) in moves
    assert all(t in ADJACENT[f] for f, t in moves)


def test_flying_with_three_pieces():
    s = State(board=board(["a7", "d7", "g1"], ["a1", "d1", "b2", "f2"]), in_hand=(0, 0))
    assert s.phase() == "fly"
    assert len(s.legal_actions()) == 3 * (24 - 7)
    no_fly = State(board=s.board, in_hand=(0, 0), rules=Rules(flying=False))
    assert no_fly.phase() == "move"


def test_loss_by_two_pieces():
    s = State(board=board(["a7", "d7", "g1"], ["a1", "d1", "f2"]), in_hand=(0, 0), to_move=WHITE)
    s = s.apply(move_action(L["g1"], L["g7"]))  # closes a7-d7-g7
    s = s.apply(remove_action(L["f2"]))
    assert s.result() == WHITE and s.legal_actions() == []


def test_loss_by_blockade():
    # White's 4 pieces fully hemmed in on the outer ring corner area.
    s = State(board=board(["a7", "d7", "a4", "g7"], ["d6", "b4", "g4", "a1", "b6"]), in_hand=(0, 0),
              to_move=WHITE)
    assert s._candidate_actions() == []
    assert s.result() == BLACK


def test_draw_rule():
    s = State(board=board(["a7", "d7", "g1"], ["a1", "d1", "f2"]), in_hand=(0, 0),
              plies_since_removal=100)
    assert s.result() == 0


def test_illegal_move_rejected():
    s = new_game()
    s = s.apply(place_action(0))
    with pytest.raises(ValueError):
        s.apply(place_action(0))


@pytest.mark.parametrize("seed", range(20))
def test_random_games_terminate_with_consistent_state(seed):
    rng = random.Random(seed)
    s = new_game()
    while not s.is_over():
        assert s.total(WHITE) >= 3 or s.pending_removal
        s = s.apply(rng.choice(s.legal_actions()))
        assert s.on_board(WHITE) + s.hand(WHITE) <= 9
        assert s.ply < 2000
    assert s.result() in (0, WHITE, BLACK)


def test_env_and_encoding():
    env = MuehleEnv()
    obs, info = env.reset()
    assert obs.shape == (OBS_SIZE,) and info["mask"].sum() == 24
    done, rng, total = False, np.random.default_rng(0), 0
    while not done:
        a = rng.choice(np.flatnonzero(info["mask"]))
        obs, r, done, _, info = env.step(int(a))
        total += 1
    assert r in (-1.0, 0.0, 1.0)


def test_encoding_is_from_side_to_move():
    s = State(board=board(["a7"], ["g1"]), in_hand=(8, 8), to_move=BLACK)
    x = encode(s)
    assert x[L["g1"]] == 1 and x[24 + L["a7"]] == 1


def test_minimax_takes_a_winning_mill():
    s = State(board=board(["a7", "d7", "g1"], ["a1", "d1", "f2"]), in_hand=(0, 0), to_move=WHITE)
    ai = MinimaxPlayer(depth=2, seed=0)
    a = ai.choose(s)
    s = s.apply(a)
    assert s.pending_removal


def test_minimax_beats_random():
    wins = 0
    for g in range(6):
        ai, rnd = MinimaxPlayer(depth=2, seed=g), RandomPlayer(seed=g)
        players = {WHITE: ai, BLACK: rnd} if g % 2 == 0 else {WHITE: rnd, BLACK: ai}
        s = new_game()
        while not s.is_over():
            s = s.apply(players[s.to_move].choose(s))
        ai_color = WHITE if g % 2 == 0 else BLACK
        wins += s.result() == ai_color
    assert wins >= 5
