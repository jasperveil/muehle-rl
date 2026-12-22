"""Action selection for DQN: epsilon-greedy over legal actions only."""
import random

import numpy as np
import torch


def select_action(net, obs: np.ndarray, mask: np.ndarray, epsilon: float,
                  rng: random.Random) -> int:
    """obs: (81,) float32, mask: (624,) bool. Returns a legal action index."""
    legal = np.flatnonzero(mask)
    if rng.random() < epsilon:
        return int(rng.choice(legal))

    # TODO 2: exploit, Q-values for all 624 actions in one pass
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)   # (81,) -> (1, 81)
        q = net(x)[0]                                                # (1, 624) -> (624,)

    # TODO 3: illegal actions can never win the argmax
    q = q.masked_fill(~torch.as_tensor(mask), float("-inf"))

    # TODO 4
    return int(q.argmax())


def epsilon_at(step: int, start: float = 1.0, end: float = 0.05,
               decay_steps: int = 50_000) -> float:
    """Linear decay from `start` to `end` over `decay_steps`, then stay at `end`."""
    # TODO 5
    fraction = min(1.0, step / decay_steps)        # 0.0 at the start, 1.0 once decayed
    return start + fraction * (end - start)