"""Experience replay buffer for DQN (fixed size, oldest entries overwritten)."""
import numpy as np
import torch

from muehle.env import OBS_SIZE      # 81
from muehle.game import N_ACTIONS    # 624


class ReplayBuffer:
    """Ring buffer of transitions (s, a, r, s', d) plus the legal-action mask of s'.

    The mask of s' is needed for the DQN target max_a' Q(s', a'), which must
    only consider legal actions. Memory at capacity 50_000: about 95 MB, most
    of it the masks (624 bytes each) and the two observation arrays.
    """

    def __init__(self, capacity: int = 50_000, seed: int | None = None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((capacity, OBS_SIZE), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.next_obs = np.zeros((capacity, OBS_SIZE), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.next_mask = np.zeros((capacity, N_ACTIONS), bool)
        self.pos = 0      # where the next transition is written
        self.size = 0     # how many rows hold real data

    def add(self, obs, action, reward, next_obs, done, next_mask) -> None:
        i = self.pos
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.done[i] = float(done)
        self.next_mask[i] = next_mask
        self.pos = (self.pos + 1) % self.capacity        # wrap around: overwrite the oldest
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Uniform random mini-batch (with replacement) from the filled rows."""
        if self.size == 0:
            raise ValueError("cannot sample from an empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "action": torch.from_numpy(self.action[idx]),
            "reward": torch.from_numpy(self.reward[idx]),
            "next_obs": torch.from_numpy(self.next_obs[idx]),
            "done": torch.from_numpy(self.done[idx]),
            "next_mask": torch.from_numpy(self.next_mask[idx]),
        }
