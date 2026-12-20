"""Reinforcement-learning interface: observation tensor, action mask, env.

Observations are always from the point of view of the side to move
("me" vs "them"), so one network can play both colours.
"""

from __future__ import annotations

import numpy as np

from .board import N_POINTS
from .game import N_ACTIONS, PIECES_PER_PLAYER, State, new_game, opponent

# 24 points x (mine, theirs, empty) + 9 scalar features
OBS_SIZE = 3 * N_POINTS + 9


def encode(s: State) -> np.ndarray:
    me, them = s.to_move, opponent(s.to_move)
    b = np.array(s.board)
    phase = s.phase()
    scalars = [
        s.hand(me) / PIECES_PER_PLAYER,
        s.hand(them) / PIECES_PER_PLAYER,
        s.on_board(me) / PIECES_PER_PLAYER,
        s.on_board(them) / PIECES_PER_PLAYER,
        float(s.pending_removal),
        float(phase == "place"),
        float(phase == "move"),
        float(phase == "fly"),
        s.plies_since_removal / s.rules.draw_plies,
    ]
    return np.concatenate([(b == me), (b == them), (b == 0), scalars]).astype(np.float32)


def action_mask(s: State) -> np.ndarray:
    m = np.zeros(N_ACTIONS, dtype=bool)
    m[s.legal_actions()] = True
    return m


class MuehleEnv:
    """Two-player, gym-style env. ``step`` returns the reward for the player
    who just acted: +1 win, -1 loss, 0 otherwise. Note that after a mill the
    same player acts again (the removal step), so check ``state.to_move``."""

    def __init__(self, flying: bool = True, draw_plies: int = 100):
        self.flying, self.draw_plies = flying, draw_plies
        self.state = new_game(flying, draw_plies)

    def reset(self) -> tuple[np.ndarray, dict]:
        self.state = new_game(self.flying, self.draw_plies)
        return encode(self.state), {"mask": action_mask(self.state), "to_move": self.state.to_move}

    def step(self, action: int):
        actor = self.state.to_move
        self.state = self.state.apply(action)
        r = self.state.result()
        reward = 0.0 if r in (None, 0) else (1.0 if r == actor else -1.0)
        done = r is not None
        info = {"mask": action_mask(self.state), "to_move": self.state.to_move, "result": r}
        return encode(self.state), reward, done, False, info
