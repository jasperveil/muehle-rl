"""A trained DQN agent as a player: anything with .choose(state) -> action.

Works for either colour, because the observation is encoded from the point of
view of the side to move. Plays greedily (epsilon = 0) unless told otherwise.
"""

from __future__ import annotations

import random

import torch

from .env import action_mask, encode
from .policy import select_action
from .qnet import QNetwork


class DQNPlayer:
    def __init__(self, path: str = "checkpoint.pt", epsilon: float = 0.0, seed: int | None = None):
        ckpt = torch.load(path, map_location="cpu")
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        hidden = state_dict["net.0.weight"].shape[0]          # read the layer size from the weights
        self.net = QNetwork(hidden=hidden)
        self.net.load_state_dict(state_dict)
        self.net.eval()
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        step = ckpt.get("step") if isinstance(ckpt, dict) else None
        self.name = f"dqn ({path}" + (f", step {step})" if step else ")")

    def choose(self, state) -> int:
        return select_action(self.net, encode(state), action_mask(state), self.epsilon, self.rng)
