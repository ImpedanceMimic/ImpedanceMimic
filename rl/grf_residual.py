"""GRF estimator: a kinematics → GRF residual model on top of a physics prior.

ĝ = kinematic_grf (Newton on the reference CoM + leg line, reference_np.py) + f_φ(window of heading-invariant
reference features). f_φ is fitted once, supervised on the plate-valid frames of the training reference. The force
plates enter here, at training time only. The fitted model is saved next to the checkpoints (<run_dir>/grf_res.pt)
and kept fixed; rl/validation/validate.py applies the saved model to the kinematics of the evaluation clips. The
actor observes ĝ through the `ref_grf_res` observation key.

Frame features (heading-local, root translation dropped): pelvis height, tilt, list, joint angles, root angular and
joint velocities, root and CoM linear velocity, CoM height, foot heights / speeds / horizontal offsets from the CoM,
the prior (rotated into the per-frame heading frame) and its contact weight. The window holds the frames at OFFSETS
around t, clamped inside the clip. Targets and outputs are in the heading frame and are rotated back into the
ref.grf (heading-0 / pelvis-slide) frame.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn

OFFSETS = (-25, -10, -5, 0, 1, 5, 10, 25)
_HID = 512


def _segments(frames_left):
    """(starts, ends, seg_start): first and last frame index of every segment, and for every frame the first frame
    of its segment."""
    ends = np.flatnonzero(np.asarray(frames_left) == 0)
    starts = np.concatenate([[0], ends[:-1] + 1])
    seg_start = np.zeros(len(frames_left), np.int64)
    for s, e in zip(starts, ends):
        seg_start[s:e + 1] = s
    return starts, ends, seg_start


def _sdiff(x, dt, starts, ends):
    """Time derivative of x (N, ...) by central differences, one-sided at the first and last frame of a segment."""
    v = np.zeros_like(x)
    v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    s1 = starts[starts + 1 < len(x)]; v[s1] = (x[s1 + 1] - x[s1]) / dt
    e1 = ends[ends >= 1];              v[e1] = (x[e1] - x[e1 - 1]) / dt
    return v


def _to_local(c, s, x, z):
    """Heading-0 frame (fwd, right) → per-frame heading frame; inverse of reference_np.heading_to_world."""
    return c * x - s * z, s * x + c * z


def _to_world(c, s, x, z):
    """Per-frame heading frame (fwd, right) → heading-0 frame; inverse of _to_local."""
    return c * x + s * z, -s * x + c * z


def _smooth_segments(x, frames_left, k=None):
    """Per-segment 5-tap binomial smoothing of (N, C)."""
    k = np.array([1, 4, 6, 4, 1], np.float64) / 16 if k is None else k
    starts, ends, _ = _segments(frames_left)
    y = x.copy()
    for s, e in zip(starts, ends):
        if e - s + 1 >= 5:
            pad = np.concatenate([x[s:s + 1].repeat(2, 0), x[s:e + 1], x[e:e + 1].repeat(2, 0)])
            for c in range(x.shape[1]):
                y[s:e + 1, c] = np.convolve(pad[:, c], k, mode='valid')
    return y


def mirrored_reference(mj_model, ref):
    """Left/right-mirrored twin of a Reference (reference_np.mirror_map convention)."""
    from reference_np import mirror_map, mirror_grf, mirror_cop, mirror_xpos, mirror_com
    perm, sign = mirror_map(mj_model)
    return ref._replace(qpos=ref.qpos[:, perm] * sign, qvel=ref.qvel[:, perm] * sign,
                        tau=ref.tau[:, perm] * sign, grf=mirror_grf(ref.grf), cop=mirror_cop(ref.cop),
                        xpos=mirror_xpos(ref.xpos), com=mirror_com(ref.com))


def frame_features(mj_model, ref, prior, contact_w, anthro=False, v2=False):
    """Returns (feats (N, F) float32, prior_local (N, 6) float64, cos (N,), sin (N,)); cos / sin are those of the
    pelvis yaw.
    v2=True appends per foot: the toes horizontal offset from the CoM (heading-local), the calcn→toes direction
    (heading-local, unit) and the foot pitch (toes z − calcn z). These describe the statics of double support
    (where the CoM sits inside the support polygon), which the calcn-only offsets under-determine.
    anthro=True appends the per-frame body-mass fractions."""
    qpos = np.asarray(ref.qpos, np.float32); qvel = np.asarray(ref.qvel, np.float32)
    N = len(qpos); dt = float(ref.dt)
    starts, ends, _ = _segments(ref.frames_left)
    yaw = qpos[:, 5].astype(np.float64)                # pelvis_rotation about the up axis
    c, s = np.cos(yaw), np.sin(yaw)
    # root linear velocity in slide coords (tx = fwd0, ty = up, tz = right0)
    vf, vr = _to_local(c, s, qvel[:, 0], qvel[:, 2]); vu = qvel[:, 1]
    # CoM: world (x, y, z-up) → slide coords (fwd0 = x, up = z, right0 = −y)
    com = np.asarray(ref.com, np.float32)
    com_s = np.stack([com[:, 0], com[:, 2], -com[:, 1]], 1)
    vcom = _sdiff(com_s, dt, starts, ends)
    cf, cr = _to_local(c, s, vcom[:, 0], vcom[:, 2])
    xp = np.asarray(ref.xpos, np.float32)              # (N, 4, 3) world
    hh = xp[:, :, 2]
    spd = np.linalg.norm(_sdiff(xp.reshape(N, -1), dt, starts, ends).reshape(N, 4, 3), axis=2)
    # foot horizontal offsets from the CoM (calcn R/L), heading-local
    off = []
    for i in (0, 2):
        dx = xp[:, i, 0] - com[:, 0]; dz = -(xp[:, i, 1] - com[:, 1])
        of, orr = _to_local(c, s, dx, dz)
        off += [of, orr]
    pr = np.asarray(prior, np.float64).copy()
    pl = pr.copy()
    for b in (0, 3):
        pl[:, b], pl[:, b + 2] = _to_local(c, s, pr[:, b], pr[:, b + 2])
    extra = []
    if v2:
        for i in (1, 3):                                   # toes R / L: offsets from the CoM
            dx = xp[:, i, 0] - com[:, 0]; dz = -(xp[:, i, 1] - com[:, 1])
            of, orr = _to_local(c, s, dx, dz)
            extra += [of, orr]
        for a, b in ((0, 1), (2, 3)):                      # foot direction + pitch
            dx = xp[:, b, 0] - xp[:, a, 0]; dz = -(xp[:, b, 1] - xp[:, a, 1])
            df, dr = _to_local(c, s, dx, dz)
            n = np.sqrt(df ** 2 + dr ** 2) + 1e-6
            extra += [df / n, dr / n, xp[:, b, 2] - xp[:, a, 2]]
    feats = np.concatenate([
        qpos[:, 1:2], qpos[:, 3:5], qpos[:, 6:],                # height, tilt, list, joints
        qvel[:, 3:6], qvel[:, 6:],                              # root ang vel, joint vel
        np.stack([vf, vu, vr], 1),                              # root lin vel (heading)
        np.stack([cf, vcom[:, 1], cr], 1), com_s[:, 1:2],       # CoM vel (heading), CoM height
        hh, spd, np.stack(off, 1),                              # feet
        pl, np.asarray(contact_w, np.float64),                  # prior (heading), contact weight
    ] + ([np.stack(extra, 1)] if v2 else [])
      + ([np.asarray(ref.anthro, np.float64)] if anthro else []), axis=1).astype(np.float32)
    return feats, pl, c, s


class _MLP(nn.Module):
    """MLP on the concatenated window → residual. The output layer is zero-initialised."""
    def __init__(self, din, hid, dout, layers=2, dropout=0.0):
        super().__init__()
        mods, d = [], din
        for _ in range(int(layers)):
            mods += [nn.Linear(d, hid), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = hid
        mods.append(nn.Linear(d, dout))
        self.net = nn.Sequential(*mods)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)   # start at the prior

    def forward(self, x):
        return self.net(x)


class _Transformer(nn.Module):
    """Tokens = frames of the window; readout = centre token ⊕ mean-pool → residual."""
    def __init__(self, F, ntok, center, d=128, nlayers=4, nhead=4, dff=256):
        super().__init__()
        self.proj = nn.Linear(F, d)
        self.pos = nn.Parameter(torch.zeros(1, ntok, d)); nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, nhead, dff, dropout=0.0, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, nlayers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(2 * d, 6)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # start at the prior
        self.center = int(center)

    def forward(self, x):                                   # (B, ntok, F)
        h = self.norm(self.enc(self.proj(x) + self.pos))
        return self.head(torch.cat([h[:, self.center], h.mean(1)], dim=1))


def _window(feats_t, idx, offsets, since_t, left_t, tokens=False):
    """Gather the clamped window: feats_t (N, F), idx (B,) → (B, len(offsets)·F), or
    (B, len(offsets), F) with tokens=True."""
    cols = []
    for o in offsets:
        o_t = torch.full_like(idx, o)
        o_t = torch.maximum(o_t, -since_t[idx]); o_t = torch.minimum(o_t, left_t[idx])
        cols.append(feats_t[idx + o_t])
    return torch.stack(cols, dim=1) if tokens else torch.cat(cols, dim=1)


def _build(kind, F, offsets, hidden, layers=2, dropout=0.0):
    if kind == 'mlp':
        return _MLP(len(offsets) * F, hidden, 6, layers=layers, dropout=dropout)
    if kind == 'transformer':
        return _Transformer(F, len(offsets), center=list(offsets).index(0), d=hidden)
    raise ValueError(f'grf_res model must be mlp or transformer, got {kind!r}')


@torch.no_grad()
def _apply(models, feats_t, mu, sd, offsets, since_t, left_t, tokens, chunk=None):
    """Mean prediction of an ensemble (list of models) over all frames of feats_t."""
    out = []
    N = feats_t.shape[0]
    chunk = chunk or (8192 if tokens else 65536)
    for a in range(0, N, chunk):
        idx = torch.arange(a, min(a + chunk, N), device=feats_t.device)
        x = (_window(feats_t, idx, offsets, since_t, left_t, tokens) - mu) / sd
        out.append(torch.stack([m(x) for m in models], 0).mean(0))
    return torch.cat(out, 0)


def residual_grf(mj_model, ref, prior, contact_w, ckpt=None, device='cuda', epochs=4,
                 batch=4096, lr=None, wd=None, train_mask=None, holdout_every=20, seed=0,
                 model='mlp', win=None, hidden=None, layers=2, dropout=0.0, noise=0.0,
                 loss='mse', ensemble=1, anthro=False, mirror=False, smooth=0, max_steps=None,
                 feat_v2=False, seg_norm_w=0.0, seg_norm_floor=0.02, act_balance=False):
    """Returns (grf_res (N, 6) float32 in BW, in the ref.grf frame, message).

    Loads `ckpt` if it exists. Otherwise fits on the plate-valid frames (optionally restricted to train_mask),
    saves to `ckpt` (if given) and applies the model. Every `holdout_every`-th segment is left out of the fit and
    used for the held-out correlation reported in the message.
    model: 'mlp' (window = OFFSETS or the list `win`, concatenated) or 'transformer' (frames win=(lo, hi, stride)
    as tokens, default (-40, 40, 4)).
    Fit-time options:
      dropout, noise  dropout rate; std of the input noise (in normalised units)
      loss            'mse' or 'huber'
      ensemble        K models fitted with different seeds, predictions averaged
      anthro          body-mass fractions as inputs
      mirror          adds the left/right-mirrored twin of the training frames
      smooth          5-tap per-segment smoothing of the predicted residual
      feat_v2         toes / foot-direction features (stored in the checkpoint and honoured on load)
      seg_norm_w      λ adds λ · (σ_ch / max(σ_seg,ch, seg_norm_floor))² to the loss weight of each frame, with σ_seg
                      the std of the measured channel over the frame's segment, so that low-variance clips (quiet
                      standing) count as they do in the per-clip Pearson metric
      act_balance     samples the fit batches with per-activity weights ∝ 1 / frame count (ratio capped at 20)
    """
    t0 = time.time()
    dev = torch.device(device)
    if ckpt and os.path.exists(ckpt):
        _st0 = torch.load(ckpt, map_location='cpu')
        feat_v2 = bool(_st0.get('feat_v2', feat_v2)); del _st0
    feats, prior_local, c, s = frame_features(mj_model, ref, prior, contact_w, anthro=anthro, v2=feat_v2)
    N, F = feats.shape
    _, _, seg_start = _segments(ref.frames_left)
    since = np.arange(N) - seg_start
    left = np.asarray(ref.frames_left, np.int64)
    feats_t = torch.from_numpy(feats).to(dev)
    since_t = torch.from_numpy(since).to(dev); left_t = torch.from_numpy(left).to(dev)
    kind = str(model)
    tokens = kind == 'transformer'
    if tokens:
        lo, hi, st_ = win or (-40, 40, 4)
        offsets = tuple(range(int(lo), int(hi) + 1, int(st_)))
        assert 0 in offsets, 'transformer window must contain offset 0'
        hidden = int(hidden or 128); lr = lr or 3e-4; wd = 0.02 if wd is None else wd
    else:
        offsets = tuple(int(o) for o in win) if win else OFFSETS
        hidden = int(hidden or _HID); lr = lr or 1e-3; wd = 1e-4 if wd is None else wd
    din = len(offsets) * F

    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        kind = st.get('model', 'mlp'); tokens = kind == 'transformer'
        offsets = tuple(st['offsets']); din = len(offsets) * F
        assert st.get('feat_dim', F) == F, f'grf_res ckpt feat_dim {st.get("feat_dim")} != {F} (anthro flag?)'
        assert st['in_dim'] == din, f'grf_res ckpt in_dim {st["in_dim"]} != {din}'
        states = st.get('states') or [st['state']]
        models = []
        for sd_ in states:
            m = _build(kind, F, offsets, st['hidden'], st.get('layers', 2), st.get('dropout', 0.0)).to(dev)
            m.load_state_dict(sd_); m.eval(); models.append(m)
        mu, sd = st['mu'].to(dev), st['sd'].to(dev)
        smooth = int(st.get('smooth', smooth))
        msg = f'loaded {ckpt} ({kind}, {len(offsets)} frames, ensemble {len(models)})'
    else:
        torch.manual_seed(seed); np.random.seed(seed)
        grf = np.asarray(ref.grf, np.float64)
        valid = np.isfinite(grf).all(1)
        if train_mask is not None:
            valid &= np.asarray(train_mask, bool)
        # heading-local target residual
        tl = grf.copy()
        for b in (0, 3):
            tl[:, b], tl[:, b + 2] = _to_local(c, s, grf[:, b], grf[:, b + 2])
        tgt = np.nan_to_num(tl - prior_local).astype(np.float32)
        seg_id = np.cumsum(np.concatenate([[0], (np.asarray(ref.frames_left)[:-1] == 0)]))
        hold = (seg_id % holdout_every) == 0
        tr_idx = np.flatnonzero(valid & ~hold); ho_idx = np.flatnonzero(valid & hold)
        wts = None
        if seg_norm_w > 0:
            # per-(segment, channel) std of the measured heading-local GRF → frame weights
            _tl = np.where(valid[:, None], tl, np.nan)
            _n = int(seg_id.max()) + 1
            _sd = np.full((_n, 6), np.nan)
            for ch in range(6):
                _sum = np.bincount(seg_id, weights=np.nan_to_num(_tl[:, ch]), minlength=_n)
                _sq = np.bincount(seg_id, weights=np.nan_to_num(_tl[:, ch] ** 2), minlength=_n)
                _cnt = np.bincount(seg_id, weights=valid.astype(float), minlength=_n)
                _m = _sum / np.maximum(_cnt, 1)
                _sd[:, ch] = np.sqrt(np.maximum(_sq / np.maximum(_cnt, 1) - _m ** 2, 0.0))
            _sref = np.nanstd(_tl[valid], axis=0)                                   # (6,)
            _w = (_sref[None, :] / np.maximum(_sd, seg_norm_floor)) ** 2             # (nseg, 6)
            wts = (1.0 + seg_norm_w * np.clip(_w, 0.0, 100.0)[seg_id]).astype(np.float32)   # (N, 6)
            wts /= wts[tr_idx].mean()
        act_np = np.asarray(getattr(ref, 'activity', np.zeros(N, np.int8)), np.int64)
        samp_w = None
        if act_balance:
            _cnt = np.bincount(act_np[tr_idx], minlength=int(act_np.max()) + 1).astype(np.float64)
            _pw = np.where(_cnt > 0, _cnt.max() / np.maximum(_cnt, 1), 0.0)
            samp_w = np.minimum(_pw, 20.0)[act_np[tr_idx]]                          # per training frame
        if mirror:
            # append the mirrored twin of every training frame (features, prior and targets
            # recomputed on the mirrored reference); evaluation stays on the original frames
            from reference_np import kinematic_grf
            ref_m = mirrored_reference(mj_model, ref)
            prior_m, w_m = kinematic_grf(mj_model, ref_m)
            feats_m, pl_m, c_m, s_m = frame_features(mj_model, ref_m, prior_m, w_m, anthro=anthro, v2=feat_v2)
            grf_m = np.asarray(ref_m.grf, np.float64); tl_m = grf_m.copy()
            for b in (0, 3):
                tl_m[:, b], tl_m[:, b + 2] = _to_local(c_m, s_m, grf_m[:, b], grf_m[:, b + 2])
            tgt_m = np.nan_to_num(tl_m - pl_m).astype(np.float32)
            feats_t = torch.from_numpy(np.concatenate([feats, feats_m])).to(dev)
            since_t = torch.from_numpy(np.concatenate([since, since])).to(dev)
            left_t = torch.from_numpy(np.concatenate([left, left])).to(dev)
            tgt = np.concatenate([tgt, tgt_m])
            if wts is not None:
                wts = np.concatenate([wts, wts[:, [3, 4, 5, 0, 1, 2]]])            # feet swapped
            if samp_w is not None:
                samp_w = np.concatenate([samp_w, samp_w])
            tr_idx = np.concatenate([tr_idx, tr_idx + N])
        tgt_t = torch.from_numpy(tgt).to(dev)
        tr_t = torch.from_numpy(tr_idx).to(dev)
        wts_t = torch.from_numpy(wts).to(dev) if wts is not None else None
        # act_balance: inverse-CDF draw (searchsorted). Same distribution as a multinomial draw over the
        # per-frame weight vector, without its O(N) cost per step.
        cdf_t = torch.cumsum(torch.from_numpy(samp_w / samp_w.sum()).to(dev), 0) if samp_w is not None else None
        # normaliser from a sample of training windows (per window column for the MLP,
        # per feature shared across tokens for the transformer)
        samp = tr_t[torch.randperm(len(tr_t), device=dev)[:min(50000 if tokens else 200000, len(tr_t))]]
        xs = _window(feats_t, samp, offsets, since_t, left_t, tokens)
        if tokens:
            mu = xs.mean((0, 1), keepdim=True); sd = xs.std((0, 1), keepdim=True).clamp_min(1e-3)
        else:
            mu = xs.mean(0, keepdim=True); sd = xs.std(0, keepdim=True).clamp_min(1e-3)
        del xs
        steps = max(1, epochs * len(tr_idx) // batch)
        if max_steps:
            steps = min(steps, int(max_steps))     # per model; bounds the fitting time on large references
        models = []
        for k in range(int(ensemble)):
            torch.manual_seed(seed + k)
            model = _build(kind, F, offsets, hidden, layers, dropout).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
            model.train()
            for it in range(steps):
                if cdf_t is not None:
                    idx = tr_t[torch.searchsorted(cdf_t, torch.rand(batch, device=dev)).clamp_(max=len(tr_t) - 1)]
                else:
                    idx = tr_t[torch.randint(len(tr_t), (batch,), device=dev)]
                x = (_window(feats_t, idx, offsets, since_t, left_t, tokens) - mu) / sd
                if noise > 0:
                    x = x + noise * torch.randn_like(x)
                pred = model(x)
                if loss == 'huber':
                    l = nn.functional.huber_loss(pred, tgt_t[idx], delta=0.1, reduction='none')
                else:
                    l = (pred - tgt_t[idx]) ** 2
                l = (l * wts_t[idx]).mean() if wts_t is not None else l.mean()
                opt.zero_grad(set_to_none=True); l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            model.eval(); models.append(model)
        with torch.no_grad():
            res_all = _apply(models, feats_t[:N], mu, sd, offsets, since_t[:N], left_t[:N], tokens).cpu().numpy()
        tr_orig = tr_idx[tr_idx < N]
        def _r(idx):
            if len(idx) < 200:
                return float('nan'), float('nan')
            e = prior_local[idx] + res_all[idx]; t = tl[idx]
            r_fit = np.mean([np.corrcoef(e[:, k], t[:, k])[0, 1] for k in (1, 4)])
            r_pri = np.mean([np.corrcoef(prior_local[idx, k], t[:, k])[0, 1] for k in (1, 4)])
            return r_fit, r_pri
        rf_tr, rp_tr = _r(tr_orig); rf_ho, rp_ho = _r(ho_idx)
        nparam = sum(p.numel() for p in models[0].parameters())
        msg = (f'fitted {kind} ({len(offsets)} frames, {nparam / 1e6:.2f} M params × {len(models)}) {steps} steps × {batch} '
               f'on {len(tr_idx)} frames ({time.time() - t0:.0f} s): r(Fz) train {rf_tr:.3f} '
               f'(prior {rp_tr:.3f}), held-out segments {rf_ho:.3f} (prior {rp_ho:.3f})')
        if ckpt:
            os.makedirs(os.path.dirname(ckpt) or '.', exist_ok=True)
            torch.save({'states': [m.state_dict() for m in models], 'mu': mu.cpu(), 'sd': sd.cpu(),
                        'model': kind, 'offsets': list(offsets), 'in_dim': din, 'hidden': hidden,
                        'layers': int(layers), 'dropout': float(dropout), 'feat_dim': F,
                        'smooth': int(smooth), 'feat_v2': bool(feat_v2)}, ckpt)
            msg += f'; saved {ckpt}'
    res = _apply(models, feats_t[:N], mu, sd, offsets, since_t[:N], left_t[:N], tokens).cpu().numpy().astype(np.float64)
    if smooth:
        res = _smooth_segments(res, ref.frames_left)
    out = prior_local + res                                    # heading-local
    for b in (0, 3):
        out[:, b], out[:, b + 2] = _to_world(c, s, out[:, b], out[:, b + 2])
    out[:, [1, 4]] = np.clip(out[:, [1, 4]], 0.0, None)
    return out.astype(np.float32), msg
