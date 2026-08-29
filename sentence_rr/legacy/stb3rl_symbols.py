"""Minimal symbols needed to deserialize the legacy sentence policy.

The class block below is copied line-for-line from ``step5/STB3RL.py:186-198``
at commit ``f8425d69b2d3e42af04166d7b0959821e22a003c`` (the class was introduced
by commit ``541ca816``).  Keep the block in sync with that source; this module
is only the fallback for environments where importing the full legacy module
fails.
"""

import gymnasium as gym
import torch as th
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class StatefulInformationExtractor(BaseFeaturesExtractor):

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        # We assume a 1D tensor

        self.net = nn.Sequential(
            nn.Linear(in_features=observation_space.shape[0], out_features=features_dim),
            nn.LeakyReLU(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.net(observations)
