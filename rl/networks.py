"""
Policy and value networks for the PPO trainer (rl/ppo.py).

MLPs with SiLU activations, a tanh-squashed Gaussian action distribution (actions in (-1, 1)) and a running
observation normaliser.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

_EPS = 1e-6


def _mlp(sizes, activation=nn.SiLU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class RunningMeanStd(nn.Module):
    """Running mean and variance, updated batch by batch (Welford-style online update, numerically stable)."""

    def __init__(self, shape):
        super().__init__()
        self.register_buffer('mean',  torch.zeros(shape))
        self.register_buffer('var',   torch.ones(shape))
        self.register_buffer('count', torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        """x: (batch, *shape)"""
        batch_mean = x.mean(dim=0)
        batch_var  = x.var(dim=0, unbiased=False)
        batch_n    = x.shape[0]

        delta   = batch_mean - self.mean
        tot_n   = self.count + batch_n
        new_mean = self.mean + delta * batch_n / tot_n
        m_a = self.var  * self.count
        m_b = batch_var * batch_n
        new_var = (m_a + m_b + delta ** 2 * self.count * batch_n / tot_n) / tot_n

        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(tot_n)

    def normalize(self, x: torch.Tensor, clip: float = 5.0):
        """(x - mean) / std, clipped to [-clip, clip]."""
        std = (self.var + 1e-8).sqrt()
        return torch.clamp((x - self.mean) / std, -clip, clip)


class Policy(nn.Module):
    """
    Tanh-Gaussian policy: z ~ Normal(mean(obs), std), action = tanh(z).

    The tanh squashing bounds the actions to (-1, 1) and caps the entropy, since tanh saturation reduces the
    entropy at large std. The std is a global learned parameter exp(log_std) or, with state_dep_std, an
    observation-conditioned head. aux_size > 0 adds an auxiliary regression head on the shared trunk.
    """

    def __init__(self, obs_size: int, action_size: int, hidden=(512, 256, 128),
                 state_dep_std: bool = False, min_std: float = 0.05, aux_size: int = 0):
        super().__init__()
        sizes = [obs_size] + list(hidden)
        self.trunk    = _mlp(sizes)
        self.mean_head = nn.Linear(hidden[-1], action_size)
        # Auxiliary head (aux_size > 0): regresses privileged targets (env.aux_obs, e.g. the measured reference
        # GRF) from the shared trunk during PPO. It is not used at inference.
        self.aux_size = int(aux_size)
        if self.aux_size > 0:
            self.aux_head = nn.Linear(hidden[-1], self.aux_size)

        # state_dep_std=False (default): one global log_std per action, shared across all states.
        # state_dep_std=True: an observation-conditioned head (std = softplus(·) + min_std), initialised so that
        # std(obs) = 1 everywhere at step 0, like the global log_std.
        self.state_dep_std = bool(state_dep_std)
        self.min_std = float(min_std)
        if self.state_dep_std:
            self.std_head = nn.Linear(hidden[-1], action_size)
            nn.init.zeros_(self.std_head.weight)
            b0 = math.log(math.expm1(1.0 - self.min_std))  # softplus^-1(1 - min_std)
            nn.init.constant_(self.std_head.bias, b0)
        else:
            self.log_std = nn.Parameter(torch.zeros(action_size))

        nn.init.uniform_(self.mean_head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.mean_head.bias)

        # Optional soft bound c on the pre-tanh mean of the first n actions: mean <- c * tanh(mean / c). It is
        # inactive unless set_mean_bound() is called (train.py does so for ppo.muscle_mean_bound, muscle actuation
        # only). With a zero entropy cost the muscle policy can drive its pre-activations into tanh saturation
        # (excitations 0 or 1) and stop learning; |mean| <= c keeps the tanh out of saturation. The bound is
        # stored as a buffer, absent from the state dict unless set, and adopted by load_state_dict, so every
        # loader (resume, validate.py) rebuilds the same action map from the checkpoint.
        self.register_buffer('mean_bound', None)
        self._mb = None

    def set_mean_bound(self, n: int, c: float):
        """Softly bound the pre-tanh mean of the first n actions to (-c, c)."""
        self.mean_bound = torch.tensor([float(n), float(c)], device=self.mean_head.weight.device)
        self._mb = (int(n), float(c))

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Adopt a mean bound stored in the checkpoint, then load as usual."""
        if 'mean_bound' in state_dict and self._mb is None:
            _n, _c = state_dict['mean_bound'].tolist()
            self.set_mean_bound(int(_n), float(_c))
        return super().load_state_dict(state_dict, *args, **kwargs)

    def _mean_std(self, obs: torch.Tensor):
        feat = self.trunk(obs)
        mean = self.mean_head(feat)
        if self._mb is not None:
            _n, _c = self._mb
            mean = torch.cat([_c * torch.tanh(mean[..., :_n] / _c), mean[..., _n:]], dim=-1)
        if self.state_dep_std:
            std = nn.functional.softplus(self.std_head(feat)) + self.min_std
        else:
            std = self.log_std.exp().expand_as(mean)
        return mean, std

    def forward(self, obs: torch.Tensor):
        """Deterministic action for evaluation. Returns (tanh(mean), std)."""
        mean, std = self._mean_std(obs)
        return torch.tanh(mean), std

    def aux(self, obs: torch.Tensor):
        """Auxiliary prediction from the shared trunk, (batch, aux_size), in normalised target units."""
        return self.aux_head(self.trunk(obs))

    def sample(self, obs: torch.Tensor):
        """Sample action = tanh(z). Returns (action, log_prob) with the tanh Jacobian correction."""
        mean, std = self._mean_std(obs)
        dist  = torch.distributions.Normal(mean, std)
        z     = dist.rsample()
        action = torch.tanh(z)
        log_prob = (dist.log_prob(z)
                    - torch.log(1.0 - action.pow(2) + _EPS)).sum(-1)
        return action, log_prob

    def action_log_prob(self, obs: torch.Tensor, action: torch.Tensor):
        """Log-probability of a stored action (already tanh-squashed), (batch,)."""
        mean, std = self._mean_std(obs)
        z     = torch.atanh(action.clamp(-1 + _EPS, 1 - _EPS))
        dist  = torch.distributions.Normal(mean, std)
        return (dist.log_prob(z)
                - torch.log(1.0 - action.pow(2) + _EPS)).sum(-1)

    def entropy(self, obs: torch.Tensor):
        """Single-sample Monte-Carlo estimate of the entropy of the tanh-Gaussian distribution, (batch,)."""
        mean, std = self._mean_std(obs)
        dist  = torch.distributions.Normal(mean, std)
        z     = dist.rsample()
        a     = torch.tanh(z)
        log_p = dist.log_prob(z) - torch.log(1.0 - a.pow(2) + _EPS)
        return -log_p.sum(-1)


class Value(nn.Module):
    """State-value MLP: forward returns V(obs) with shape (batch,)."""

    def __init__(self, obs_size: int, hidden=(512, 256, 128)):
        super().__init__()
        sizes = [obs_size] + list(hidden) + [1]
        self.net = _mlp(sizes)
        nn.init.uniform_(self.net[-1].weight, -3e-3, 3e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor):
        return self.net(obs).squeeze(-1)   # (batch,)
