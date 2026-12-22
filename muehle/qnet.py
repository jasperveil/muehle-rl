"""Q-network: maps an encoded state (81 floats) to one Q-value per action (624)."""
import torch
from torch import nn

from muehle.env import OBS_SIZE      # 81
from muehle.game import N_ACTIONS    # 624


class QNetwork(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        # TODO 1: build self.net as an nn.Sequential:
        #   OBS_SIZE -> hidden -> ReLU -> hidden -> ReLU -> N_ACTIONS
        #   (no activation after the last layer!)
        self.net = nn.Sequential(
            nn.Linear(OBS_SIZE, hidden),   # 81  -> 256
            nn.ReLU(),
            nn.Linear(hidden, hidden),     # 256 -> 256
            nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),  # 256 -> 624, no activation: Q-values can be any real number
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (batch, 81) float32  ->  Q-values: (batch, 624)"""
        # TODO 2
        return self.net(obs)
