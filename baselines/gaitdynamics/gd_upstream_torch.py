"""
Vendored GaitDynamics model / optimizer / normaliser code (torch).

Source: stanfordnmbl/GaitDynamics, commit 8dc5aed58161a129fd2d58ff071cb802f2654be9
(MIT license, Copyright (c) 2023 Jonathan Tseng). Files vendored:
  model/adan.py                  Adan optimizer (verbatim)
  data/scaler.py                 MinMaxScaler (verbatim, torch)
  data/preprocess.py             Normalizer (verbatim; feature_range (-10, 10))
  model/rotary_embedding_torch.py RotaryEmbedding (einops calls replaced by the
                                 equivalent plain-torch reshapes)
  model/model.py                 PositionWiseFeedForward, EncoderLayer,
                                 TransformerEncoderArchitecture (the GRF refinement
                                 model: 6 x EncoderLayer(192, 8 heads, d_ff 512,
                                 dropout 0.1), Adan lr 4e-4 wd 0.02, MSE), EMA(0.999)

Module / parameter names are kept identical to upstream so an upstream
checkpoint (`ema_state_dict`) loads with load_state_dict.
"""
from __future__ import annotations

from inspect import isfunction

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer


# ── model/adan.py ─────────────────────────────────────────────────────────────

def exists(val):
    return val is not None


class Adan(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.02, 0.08, 0.01),
        eps=1e-8,
        weight_decay=0,
        restart_cond: callable = None,
    ):
        assert len(betas) == 3

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            restart_cond=restart_cond,
        )

        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None

        if exists(closure):
            loss = closure()

        for group in self.param_groups:

            lr = group["lr"]
            beta1, beta2, beta3 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            restart_cond = group["restart_cond"]

            for p in group["params"]:
                if not exists(p.grad):
                    continue

                data, grad = p.data, p.grad.data
                assert not grad.is_sparse

                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["prev_grad"] = torch.zeros_like(grad)
                    state["m"] = torch.zeros_like(grad)
                    state["v"] = torch.zeros_like(grad)
                    state["n"] = torch.zeros_like(grad)

                step, m, v, n, prev_grad = (
                    state["step"],
                    state["m"],
                    state["v"],
                    state["n"],
                    state["prev_grad"],
                )

                if step > 0:
                    prev_grad = state["prev_grad"]
                    m.mul_(1 - beta1).add_(grad, alpha=beta1)
                    grad_diff = grad - prev_grad
                    v.mul_(1 - beta2).add_(grad_diff, alpha=beta2)
                    next_n = (grad + (1 - beta2) * grad_diff) ** 2
                    n.mul_(1 - beta3).add_(next_n, alpha=beta3)
                step += 1

                correct_m, correct_v, correct_n = map(
                    lambda n: 1 / (1 - (1 - n) ** step), (beta1, beta2, beta3)
                )

                def grad_step_(data, m, v, n):
                    weighted_step_size = lr / (n * correct_n).sqrt().add_(eps)

                    denom = 1 + weight_decay * lr

                    data.addcmul_(
                        weighted_step_size,
                        (m * correct_m + (1 - beta2) * v * correct_v),
                        value=-1.0,
                    ).div_(denom)

                grad_step_(data, m, v, n)

                if exists(restart_cond) and restart_cond(state):
                    m.data.copy_(grad)
                    v.zero_()
                    n.data.copy_(grad ** 2)

                    grad_step_(data, m, v, n)

                prev_grad.copy_(grad)
                state["step"] = step

        return loss


# ── data/scaler.py ────────────────────────────────────────────────────────────

def _handle_zeros_in_scale(scale, copy=True, constant_mask=None):
    if constant_mask is None:
        constant_mask = scale < 10 * torch.finfo(scale.dtype).eps

    if copy:
        scale = scale.clone()
    scale[constant_mask] = 1.0
    return scale


class MinMaxScaler:
    def __init__(self, feature_range=(-1, 1), *, copy=True, clip=True):
        self.feature_range = feature_range
        self.copy = copy
        self.clip = clip

    def _reset(self):
        if hasattr(self, "scale_"):
            del self.scale_
            del self.min_
            del self.n_samples_seen_
            del self.data_min_
            del self.data_max_
            del self.data_range_

    def fit(self, X):
        self._reset()
        return self.partial_fit(X)

    def partial_fit(self, X):
        feature_range = self.feature_range
        if feature_range[0] >= feature_range[1]:
            raise ValueError(
                "Minimum of desired feature range must be smaller than maximum. Got %s."
                % str(feature_range)
            )

        data_min = torch.min(X, axis=0)[0]
        data_max = torch.max(X, axis=0)[0]

        self.n_samples_seen_ = X.shape[0]

        data_range = data_max - data_min
        self.scale_ = (feature_range[1] - feature_range[0]) / _handle_zeros_in_scale(
            data_range, copy=True
        )
        self.min_ = feature_range[0] - data_min * self.scale_
        self.data_min_ = data_min
        self.data_max_ = data_max
        self.data_range_ = data_range
        return self

    def transform(self, X):
        X *= self.scale_.to(X.device)
        X += self.min_.to(X.device)
        return X

    def inverse_transform(self, X):
        X -= self.min_.to(X.device)
        X /= self.scale_.to(X.device)
        return X

    # checkpoint (de)serialisation, not part of upstream (which pickles the object)
    def state_dict(self):
        return {k: getattr(self, k).cpu() for k in ('scale_', 'min_', 'data_min_', 'data_max_', 'data_range_')} | \
               {'n_samples_seen_': int(self.n_samples_seen_), 'feature_range': tuple(self.feature_range)}

    @classmethod
    def from_state_dict(cls, sd):
        s = cls(feature_range=tuple(sd['feature_range']))
        for k in ('scale_', 'min_', 'data_min_', 'data_max_', 'data_range_'):
            setattr(s, k, sd[k])
        s.n_samples_seen_ = sd['n_samples_seen_']
        return s


# ── data/preprocess.py ────────────────────────────────────────────────────────

class Normalizer:
    def __init__(self, data, cols_to_normalize):
        flat = data.reshape(-1, data.shape[-1])
        self.scaler = MinMaxScaler(feature_range=(-10, 10))      # MinMaxScaler allows clipping
        self.scaler.fit(flat[:, cols_to_normalize])
        self.cols_to_normalize = cols_to_normalize

    def normalize(self, x):
        x = x.clone()
        x[:, self.cols_to_normalize] = self.scaler.transform(x[:, self.cols_to_normalize])
        return x

    def unnormalize(self, x):
        batch, seq, ch = x.shape
        x = x.clone()
        x = x.reshape(-1, ch)
        x[:, self.cols_to_normalize] = self.scaler.inverse_transform(x[:, self.cols_to_normalize])
        return x.reshape((batch, seq, ch))

    def state_dict(self):
        return {'scaler': self.scaler.state_dict(), 'cols_to_normalize': list(self.cols_to_normalize)}

    @classmethod
    def from_state_dict(cls, sd):
        n = cls.__new__(cls)
        n.scaler = MinMaxScaler.from_state_dict(sd['scaler'])
        n.cols_to_normalize = list(sd['cols_to_normalize'])
        return n


# ── model/rotary_embedding_torch.py (einops-free) ─────────────────────────────

def rotate_half(x):
    # einops: rearrange(x, "... (d r) -> ... d r", r=2) → unbind → stack(-x2, x1) → "... d r -> ... (d r)"
    x = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return x.reshape(*x.shape[:-2], x.shape[-2] * 2)


def apply_rotary_emb(freqs, t, start_index=0):
    freqs = freqs.to(t)
    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim
    assert (
        rot_dim <= t.shape[-1]
    ), f"feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}"
    t_left, t, t_right = (
        t[..., :start_index],
        t[..., start_index:end_index],
        t[..., end_index:],
    )
    t = (t * freqs.cos()) + (rotate_half(t) * freqs.sin())
    return torch.cat((t_left, t, t_right), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        custom_freqs=None,
        freqs_for="lang",
        theta=10000,
        max_freq=10,
        num_freqs=1,
        learned_freq=False,
    ):
        super().__init__()
        if exists(custom_freqs):
            freqs = custom_freqs
        elif freqs_for == "lang":
            freqs = 1.0 / (
                theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)
            )
        elif freqs_for == "pixel":
            freqs = torch.linspace(1.0, max_freq / 2, dim // 2) * torch.pi
        elif freqs_for == "constant":
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f"unknown modality {freqs_for}")

        self.cache = dict()

        if learned_freq:
            self.freqs = nn.Parameter(freqs)
        else:
            self.register_buffer("freqs", freqs)

    def rotate_queries_or_keys(self, t, seq_dim=-2):
        device = t.device
        seq_len = t.shape[seq_dim]
        freqs = self.forward(
            lambda: torch.arange(seq_len, device=device), cache_key=seq_len
        )
        return apply_rotary_emb(freqs, t)

    def forward(self, t, cache_key=None):
        if exists(cache_key) and cache_key in self.cache:
            return self.cache[cache_key]

        if isfunction(t):
            t = t()

        freqs = self.freqs

        freqs = torch.einsum("..., f -> ... f", t.type(freqs.dtype), freqs)
        # einops: repeat(freqs, "... n -> ... (n r)", r=2)
        freqs = freqs.repeat_interleave(2, dim=-1)

        if exists(cache_key):
            self.cache[cache_key] = freqs

        return freqs


# ── model/model.py ────────────────────────────────────────────────────────────

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads=8, d_ff=512, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.rotary = RotaryEmbedding(dim=d_model)
        self.use_rotary = self.rotary is not None

        self.self_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        qk = self.rotary.rotate_queries_or_keys(x) if self.use_rotary else x
        attn_output, _ = self.self_attn(qk, qk, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x


class TransformerEncoderArchitecture(nn.Module):
    """GRF refinement model. Upstream signature is (repr_dim, opt, nlayers=6) with
    the column locations read from opt; here they are passed explicitly."""

    def __init__(self, repr_dim, input_col_loc, nlayers=6):
        super(TransformerEncoderArchitecture, self).__init__()
        self.input_dim = len(input_col_loc)
        self.output_dim = repr_dim - self.input_dim
        embedding_dim = 192
        self.input_to_embedding = nn.Linear(self.input_dim, embedding_dim)
        self.encoder_layers = nn.Sequential(*[EncoderLayer(embedding_dim) for _ in range(nlayers)])
        self.embedding_to_output = nn.Linear(embedding_dim, self.output_dim)
        self.input_col_loc = list(input_col_loc)
        self.output_col_loc = [i for i in range(repr_dim) if i not in self.input_col_loc]

    def get_optimizer(self):
        return Adan(self.parameters(), lr=4e-4, weight_decay=0.02)

    def loss_fun(self, output_pred, output_true):
        return F.mse_loss(output_pred, output_true, reduction='none')

    def end_to_end_prediction(self, x):
        input = x[0][:, :, self.input_col_loc]
        sequence = self.input_to_embedding(input)
        sequence = self.encoder_layers(sequence)
        output_pred = self.embedding_to_output(sequence)
        return output_pred

    def predict_samples(self, x, constraint):
        x[0] = x[0] * constraint['mask']
        output_pred = self.end_to_end_prediction(x)
        x[0][:, :, self.output_col_loc] = output_pred
        return x[0]

    def __str__(self):
        return 'tf'


def shell_loss(model: TransformerEncoderArchitecture, x_batch: torch.Tensor):
    """DiffusionShellForAdaptingTheOriginalFramework.forward: MSE on the output
    columns placed in a (B, T, repr_dim) tensor of zeros and averaged over all
    entries (i.e. mean over the kinetic columns x n_kinetic / repr_dim)."""
    output_true = x_batch[:, :, model.output_col_loc]
    output_pred = model.end_to_end_prediction([x_batch])
    loss_simple = torch.zeros(x_batch.shape).to(x_batch.device)
    loss_simple[:, :, model.output_col_loc] = model.loss_fun(output_pred, output_true)
    return loss_simple.mean(), loss_simple


class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(
                current_model.parameters(), ma_model.parameters()
        ):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new
