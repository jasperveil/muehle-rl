"""Single-agent view of Mühle: the opponent is part of the environment.

Every observation the agent receives is a position where the agent is to move
(or the game is over). After the agent acts, the opponent replies, possibly
several times (closing a mill and then removing a stone), until it is the
agent's turn again. With a fixed opponent this is a stationary MDP, so plain
DQN applies unchanged.

Reward (from the agent's point of view):
* +1 win, -1 loss, 0 draw, at the end of the game;
* shaping: +capture_reward per opponent stone taken and -capture_reward per
  own stone lost during the step. Set ``capture_reward=0`` to switch it off.
"""

from __future__ import annotations

import random

import numpy as np

from .env import action_mask, encode
from .game import BLACK, WHITE, new_game, opponent


class VsOpponentEnv:
    def __init__(self, opponent_player, agent_color: int | None = WHITE, seed: int | None = None,
                 capture_reward: float = 0.1, **rules):
        self.opponent = opponent_player     # anything with .choose(state) -> action
        self.agent_color = agent_color      # WHITE, BLACK, or None = random each episode
        self.capture_reward = capture_reward
        self.rules = rules                  # passed to new_game, e.g. flying=True, draw_plies=100
        self.rng = random.Random(seed)
        self.state = None
        self.agent = None

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Start a game and return (obs, mask) at the agent's first decision."""
        self.agent = self.rng.choice([WHITE, BLACK]) if self.agent_color is None else self.agent_color
        self.state = new_game(**self.rules)
        self._opponent_until_agent_turn()
        return encode(self.state), action_mask(self.state)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, np.ndarray]:
        """Agent plays ``action``; the opponent replies until it is the agent's
        turn again or the game is over. Returns (obs, reward, done, mask)."""
        me, them = self.agent, opponent(self.agent)
        mine_before, theirs_before = self.state.total(me), self.state.total(them)

        self.state = self.state.apply(action)   # raises ValueError if illegal
        self._opponent_until_agent_turn()

        # total() counts board + hand, so only captures change it
        taken = theirs_before - self.state.total(them)
        lost = mine_before - self.state.total(me)
        reward = self.capture_reward * (taken - lost)

        result = self.state.result()
        if result == me:
            reward += 1.0
        elif result == them:
            reward -= 1.0
        done = result is not None
        # When done the mask is all False: no legal actions in a finished game.
        return encode(self.state), reward, done, action_mask(self.state)

    def outcome(self) -> int:
        """+1 agent won, -1 lost, 0 draw or still playing. Use this, not the
        return, to measure win rates: the return mixes in the shaping."""
        r = self.state.result()
        return 0 if r in (None, 0) else (1 if r == self.agent else -1)

    def _opponent_until_agent_turn(self) -> None:
        while self.state.result() is None and self.state.to_move != self.agent:
            self.state = self.state.apply(self.opponent.choose(self.state))
