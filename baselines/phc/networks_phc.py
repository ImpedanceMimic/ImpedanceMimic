"""
Networks of the PHC port: rl_games AMPBuilder (phc/learning/amp_network_builder.py) with phc/data/cfg/learning/im.yaml.
  actor   separate MLP [1024, 512] relu → mu (default init); sigma = constant exp(-2.9), fixed (learn_sigma False),
          Gaussian N(mu, sigma), actions clipped to [-1, 1] before the env (rl_games clip_actions)
  critic  separate MLP [1024, 512] relu → value (normalize_value: RunningMeanStd)
  disc    MLP [1024, 512] relu → logit; logit layer with uniform(-1, 1) weights (DISC_LOGIT_INIT_SCALE), zero biases on
          every layer
The observation and AMP-observation normalisers are RunningMeanStd of rl/networks.py (Welford statistics, clip ±5, the
same as RunningMeanStd of rl_games). The SimPoE port uses the same classes with the layer sizes of its configs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / 'rl'))
from networks import RunningMeanStd  # noqa: E402,F401  (re-exported)


def _mlp(in_dim, units, activation='relu'):
    act = {'relu': nn.ReLU, 'elu': nn.ELU, 'tanh': nn.Tanh, 'silu': nn.SiLU}[activation]
    layers, prev = [], in_dim
    for h in units:
        layers += [nn.Linear(prev, h), act()]
        prev = h
    return nn.Sequential(*layers), prev


class Actor(nn.Module):
    """forward(obs) → (mu, sigma). The deterministic action is mu: rl/validation/validate.py and eval_episodes call
    `mean, _ = policy(obs)`. sigma is exp of a per-action log standard deviation, fixed at sigma_init."""

    def __init__(self, obs_size, action_size, units=(1024, 512), activation='relu', sigma_init=-2.9):
        super().__init__()
        self.trunk, last = _mlp(obs_size, units, activation)
        self.mu = nn.Linear(last, action_size)
        self.sigma = nn.Parameter(torch.full((action_size,), float(sigma_init)), requires_grad=False)

    def forward(self, obs):
        mu = self.mu(self.trunk(obs))
        return mu, torch.exp(self.sigma).expand_as(mu)

    def sample(self, obs):
        mu, sigma = self(obs)
        dist = torch.distributions.Normal(mu, sigma)
        action = dist.sample()
        return action, dist.log_prob(action).sum(-1)

    def action_log_prob(self, obs, action):
        mu, sigma = self(obs)
        return torch.distributions.Normal(mu, sigma).log_prob(action).sum(-1)

    def entropy(self, obs):
        mu, sigma = self(obs)
        return torch.distributions.Normal(mu, sigma).entropy().sum(-1)


class Critic(nn.Module):
    def __init__(self, obs_size, units=(1024, 512), activation='relu'):
        super().__init__()
        self.trunk, last = _mlp(obs_size, units, activation)
        self.value = nn.Linear(last, 1)

    def forward(self, obs):
        return self.value(self.trunk(obs)).squeeze(-1)


class Discriminator(nn.Module):
    DISC_LOGIT_INIT_SCALE = 1.0

    def __init__(self, amp_obs_size, units=(1024, 512), activation='relu'):
        super().__init__()
        self._disc_mlp, last = _mlp(amp_obs_size, units, activation)
        self._disc_logits = nn.Linear(last, 1)
        for m in self._disc_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)                      # rl_games 'default' weight init, zero bias
        nn.init.uniform_(self._disc_logits.weight, -self.DISC_LOGIT_INIT_SCALE, self.DISC_LOGIT_INIT_SCALE)
        nn.init.zeros_(self._disc_logits.bias)

    def forward(self, amp_obs):
        return self._disc_logits(self._disc_mlp(amp_obs))

    def get_disc_logit_weights(self):
        return torch.flatten(self._disc_logits.weight)

    def get_disc_weights(self):
        ws = [torch.flatten(m.weight) for m in self._disc_mlp.modules() if isinstance(m, nn.Linear)]
        ws.append(torch.flatten(self._disc_logits.weight))
        return ws


class ValueNorm(RunningMeanStd):
    """rl_games RunningMeanStd for values: normalize clamps ±5, unnormalize clamps the
    input ±5 first (forward(input, unnorm=True))."""

    def normalize(self, x, clip: float = 5.0):
        return super().normalize(x, clip=clip)

    def unnormalize(self, y, clip: float = 5.0):
        std = (self.var + 1e-8).sqrt()
        return torch.clamp(y, -clip, clip) * std + self.mean
