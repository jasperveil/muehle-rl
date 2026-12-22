"""Single-agent view of Mühle: the opponent is part of the environment."""
import random
from muehle.env import encode, action_mask
from muehle.game import new_game, WHITE, BLACK
from muehle.players import RandomPlayer


class VsOpponentEnv:
    def __init__(self, opponent, agent_color=WHITE, seed=None, **rules):
        self.opponent = opponent        # anything with .choose(state) -> action
        self.agent_color = agent_color  # WHITE, BLACK, or None = random each episode
        self.rules = rules              # e.g. flying=True, draw_plies=100
        self.rng = random.Random(seed)
        self.state = None
        self.agent = None

    def reset(self):
        """Start a game and return (obs, mask) at the agent's first decision."""
        # TODO 1: pick self.agent (fixed colour, or random if agent_color is None)
        if self.agent_color is None:
             self.agent = self.rng.choice([WHITE, BLACK])
        else:
            self.agent = self.agent_color
        # TODO 2: self.state = new_game(**self.rules)
        env = VsOpponentEnv(RandomPlayer(), flying=True, draw_plies=60)
        # -> self.rules == {"flying": False, "draw_plies": 60}
        # TODO 3: if the opponent moves first, let it play until it's the agent's turn
        self._opponent_until_agent_turn()
        return encode(self.state), action_mask(self.state)

    def step(self, action):
        """Agent plays `action`; the opponent replies until it's the agent's turn
        again or the game is over. Returns (obs, reward, done, mask)."""
        # TODO 4: apply the agent's action
        self.state = self.state.apply(action)
        # TODO 5: while the game isn't over and it's not the agent's turn: opponent moves
        self._opponent_until_agent_turn()
        # TODO 6: reward = +1 agent won, -1 agent lost, 0 otherwise (also for draws)
        result = self.state.result()
        if result is None or result == 0:
            reward = 0.0              # still playing, or draw
        elif result == self.agent:
            reward = 1.0              # agent won
        else:
            reward = -1.0             # agent lost
        # TODO 7: done = game over
        done = result is not None
        return encode(self.state), reward, done, action_mask(self.state)

    def _opponent_until_agent_turn(self):
        ...  # handy helper for TODO 3 and TODO 5