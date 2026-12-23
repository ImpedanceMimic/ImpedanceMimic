"""Train the gain schedule baseline: a network that outputs only the joint-angle offsets δq, on top of
a fixed, phase-indexed table of joint gains.

The gain channels of the impedance action come from the table (ScheduledPolicy, table built by
extract_schedules.py). The δq network is trained with PPO (rl/ppo.py) in the environment of the
given config, built as in rl/train.py, and can be distilled from a trained policy (--teacher).

  python baselines/gain_schedule/train_gain_schedule.py --config rl/configs/impedancemimic_seen.yaml \
      --schedule <table.npz> [--teacher <run>] [--hidden 64 32] [--seed 0] [--tag bal]

Output: baselines/gain_schedule/runs/<run_id>/ with manifest.json and checkpoints/. The manifest
records balance_hidden and schedule_path, by which rl/validation/validate.py recognises and loads
a gain-schedule run. The released table is stored next to the gain-schedule checkpoints.
"""
import argparse
import datetime
import json
import math
import os
import pathlib
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_RL = os.path.join(_REPO, 'rl')
sys.path.insert(0, _RL)
sys.path.insert(0, _REPO)

from lib import paths
from networks import RunningMeanStd, _mlp
from scheduled_policy import ScheduledPolicy, REFLEX_SLOT


_EPS = 1e-6


class BalancePolicy(nn.Module):
    """MLP from the observation to the joint-angle offsets a_dq (nu dims), a tanh-squashed
    Gaussian policy. HybridPolicy builds the full action.

    Optional gain reflex: the aux head carries reflex_n extra outputs after the environment's
    aux targets. forward() leaves the whole aux output in scheduled_policy.REFLEX_SLOT, where
    ScheduledPolicy.gains_at reads it (the loader of rl/validation/validate.py calls forward,
    then gains_at). The checkpoint keys do not depend on the reflex, so every run loads with
    this class."""
    reflex_offset = 0
    reflex_n = 0

    def __init__(self, obs_size, dq_size, hidden=(64, 32), aux_size=0):
        super().__init__()
        # A hidden size of 0 means no hidden layer (a linear actor: obs -> heads). The sentinel
        # [0] instead of [] keeps manifest['balance_hidden'] truthy, which is how
        # rl/validation/validate.py recognises a gain-schedule run. _mlp([obs_size]) is an empty
        # Sequential (identity).
        hidden = tuple(int(h) for h in hidden if int(h) > 0)
        feat = hidden[-1] if hidden else obs_size
        self.trunk = _mlp([obs_size] + list(hidden))
        self.mean_head = nn.Linear(feat, dq_size)
        self.log_std = nn.Parameter(torch.zeros(dq_size))
        nn.init.uniform_(self.mean_head.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mean_head.bias)
        if aux_size > 0:
            self.aux_head = nn.Linear(feat, aux_size)

    def aux(self, obs):
        return self.aux_head(self.trunk(obs))

    def reflex(self, obs):
        """(N, reflex_n) gain-reflex scalars in action units (tanh-squashed)."""
        o = self.reflex_offset
        return torch.tanh(self.aux_head(self.trunk(obs))[:, o:o + self.reflex_n])

    def _mean_std(self, obs):
        feat = self.trunk(obs)
        return self.mean_head(feat), self.log_std.exp().expand(obs.shape[0], -1)

    def forward(self, obs):
        """Deterministic action tanh(mean) and the std. Also stores the aux output in REFLEX_SLOT."""
        feat = self.trunk(obs)
        if hasattr(self, 'aux_head'):
            REFLEX_SLOT['aux'] = self.aux_head(feat)
        return torch.tanh(self.mean_head(feat)), self.log_std.exp().expand(obs.shape[0], -1)

    def sample(self, obs):
        """a = tanh(z), z ~ N(mean, std). Returns (a, log-probability with the tanh correction)."""
        m, s = self._mean_std(obs)
        z = torch.distributions.Normal(m, s).rsample()
        a = torch.tanh(z)
        lp = (torch.distributions.Normal(m, s).log_prob(z) -
              torch.log(1 - a.pow(2) + _EPS)).sum(-1)
        return a, lp

    def action_log_prob(self, obs, action):
        m, s = self._mean_std(obs)
        z = torch.atanh(action.clamp(-1 + _EPS, 1 - _EPS))
        return (torch.distributions.Normal(m, s).log_prob(z) -
                torch.log(1 - action.pow(2) + _EPS)).sum(-1)

    def entropy(self, obs):
        """Single-sample estimate of the entropy of the tanh-squashed Gaussian."""
        m, s = self._mean_std(obs)
        z = torch.distributions.Normal(m, s).rsample()
        a = torch.tanh(z)
        return -(torch.distributions.Normal(m, s).log_prob(z) -
                 torch.log(1 - a.pow(2) + _EPS)).sum(-1)


class ActionExtEnv:
    """Environment proxy for the 'rl' gain reflex. It reports action_size = env.action_size + n,
    so that the action buffer of ppo.train carries the reflex action h (n scalars, already
    bounded) next to the environment action. The log-probability of a stored action is then
    exact, with no inversion through the table. step() forwards the first env.action_size
    columns, and every other attribute read or write goes to the wrapped environment."""

    def __init__(self, env, n_extra):
        object.__setattr__(self, '_env', env)
        object.__setattr__(self, '_n_core', int(env.action_size))
        object.__setattr__(self, 'action_size', int(env.action_size) + int(n_extra))

    def step(self, action):
        return self._env.step(action[:, :self._n_core])

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)


class HybridPolicy(nn.Module):
    """Full impedance action from the gain table (not trained) and the learned δq.

    Implements the policy interface of ppo.train(): forward, sample, action_log_prob, entropy.
    Without a gain reflex in the table, the gain actions are the table lookup. Reflex modes
    (declared by the table, ScheduledPolicy.gain_reflex_mode):
      imitation  the aux-head slice sets the block level. It is trained by regression on the
                 teacher's gains (distill in main), not by the PPO objective.
      rl         h = bound * tanh(z), z ~ N(aux slice, exp(log_std_reflex)), is a PPO action
                 added to the block level of the table. The action tensor is
                 [kp (nu), kd (nu), dq (nu), h (n)] (see ActionExtEnv).
    """

    def __init__(self, balance, sched_policy, nu, aux_env=0, reflex_std0=1.0):
        super().__init__()
        self.balance = balance
        self.sched = sched_policy
        self.nu = nu
        self.aux_env = aux_env
        self.rl = bool(sched_policy.gain_reflex_n) and sched_policy.gain_reflex_mode == 'rl'
        self.n_h = int(sched_policy.gain_reflex_n) if self.rl else 0
        self.bound = float(sched_policy.gain_reflex_bound)
        if self.rl:
            self.log_std_reflex = nn.Parameter(torch.full((self.n_h,), math.log(float(reflex_std0))))

    def _table(self):
        """Table gain actions [a_kp, a_kd] of the current reference frames."""
        with torch.no_grad():
            return self.sched.gains_base(self.sched.env._frames)  # (nworld, 2*nu)

    def _h_raw(self, feat):
        o = self.balance.reflex_offset
        return self.balance.aux_head(feat)[:, o:o + self.n_h]

    def _gains(self, obs):
        """Deterministic gain actions (a_kp, a_kd), used by forward."""
        with torch.no_grad():
            g = self._table()
            if self.rl:
                g = self.sched.apply_reflex_residual(g, self.bound * torch.tanh(self._h_raw(self.balance.trunk(obs))))
            elif self.sched.gain_reflex_n:
                g = self.sched.apply_reflex(g, self.balance.reflex(obs))
        return g[:, :self.nu], g[:, self.nu:2*self.nu]

    def forward(self, obs):
        kp, kd = self._gains(obs)
        dq, std = self.balance.forward(obs)
        a = torch.cat([kp, kd, dq], 1)
        if self.rl:
            with torch.no_grad():
                a = torch.cat([a, self.bound * torch.tanh(self._h_raw(self.balance.trunk(obs)))], 1)
        return a, std

    def sample(self, obs):
        if not self.rl:
            kp, kd = self._gains(obs)
            dq, lp = self.balance.sample(obs)
            return torch.cat([kp, kd, dq], 1), lp
        feat = self.balance.trunk(obs)
        m = self.balance.mean_head(feat)
        s = self.balance.log_std.exp().expand_as(m)
        d = torch.distributions.Normal(m, s)
        z = d.rsample()
        dq = torch.tanh(z)
        lp = (d.log_prob(z) - torch.log(1 - dq.pow(2) + _EPS)).sum(-1)
        raw = self._h_raw(feat)
        sh = self.log_std_reflex.exp().expand_as(raw)
        dh = torch.distributions.Normal(raw, sh)
        zh = dh.rsample()
        u = torch.tanh(zh)
        lp = lp + (dh.log_prob(zh) - torch.log(1 - u.pow(2) + _EPS)).sum(-1)
        h = self.bound * u
        g = self.sched.apply_reflex_residual(self._table(), h.detach())
        return torch.cat([g, dq, h], 1), lp

    def action_log_prob(self, obs, action):
        nu = self.nu
        lp = self.balance.action_log_prob(obs, action[:, 2*nu:3*nu])
        if self.rl:
            u = (action[:, 3*nu:3*nu + self.n_h] / self.bound).clamp(-1 + _EPS, 1 - _EPS)
            raw = self._h_raw(self.balance.trunk(obs))
            sh = self.log_std_reflex.exp().expand_as(raw)
            zh = torch.atanh(u)
            lp = lp + (torch.distributions.Normal(raw, sh).log_prob(zh)
                       - torch.log(1 - u.pow(2) + _EPS)).sum(-1)
        return lp

    def entropy(self, obs):
        e = self.balance.entropy(obs)
        if self.rl:
            raw = self._h_raw(self.balance.trunk(obs))
            sh = self.log_std_reflex.exp().expand_as(raw)
            dh = torch.distributions.Normal(raw, sh)
            zh = dh.rsample()
            u = torch.tanh(zh)
            e = e - (dh.log_prob(zh) - torch.log(1 - u.pow(2) + _EPS)).sum(-1)
        return e

    def aux(self, obs):
        return self.balance.aux(obs)[:, :self.aux_env]   # the env's aux targets only

    def parameters(self, recurse=True):
        """Trainable parameters: the δq network and, in 'rl' reflex mode, the reflex log-std."""
        ps = list(self.balance.parameters(recurse=recurse))
        if self.rl:
            ps.append(self.log_std_reflex)
        return iter(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--schedule', default=os.path.join(_HERE, 'data', 'schedules.npz'))
    ap.add_argument('--hidden', nargs='+', type=int, default=[64, 32])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='bal')
    ap.add_argument('--num-envs', type=int, default=4096)
    ap.add_argument('--total-steps', type=int, default=200_000_000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--no-aux', action='store_true',
                    help='drop the auxiliary head (default: keep it, weighted by cfg.ppo.aux_w)')
    ap.add_argument('--obs-activity', action='store_true',
                    help="append the 'activity' observation (7-dim one-hot of the reference clip's "
                         "activity) to the observations of the config")
    ap.add_argument('--teacher', default=None,
                    help='run (directory or id) of a trained policy: the δq network is distilled toward the '
                         'teacher δq (MSE on the states visited by the student), and the observation '
                         'normaliser of the student is initialised from the teacher')
    ap.add_argument('--distill-w', type=float, default=1.0)
    ap.add_argument('--distill-frac', type=float, default=0.3,
                    help='the distillation weight decays linearly to 0 over this fraction of training')
    ap.add_argument('--distill-floor', type=float, default=0.0,
                    help='the distillation weight never drops below this (0 = anneal to zero)')
    ap.add_argument('--reflex-w', type=float, default=1.0,
                    help="weight of the gain-reflex imitation loss (tables with gain_reflex_n > 0): "
                         "the reflex outputs of the aux head regress the teacher's per-block mean "
                         "gain action; needs a full-policy --teacher")
    ap.add_argument('--grf-res-ckpt', default=None,
                    help="checkpoint of the GRF estimator behind the ref_grf_res observation. Default: "
                         "the one recorded in the teacher's manifest, else the estimator of the "
                         "config's split. The estimator is fitted per benchmark on its training "
                         "subjects, so the seen estimator must not be used on the unseen benchmark.")
    ap.add_argument('--reflex-std0', type=float, default=1.0,
                    help='tables with gain_reflex_mode=rl: initial standard deviation of the pre-tanh '
                         'reflex action')
    args = ap.parse_args()

    import yaml
    from train import load_config

    cfg = load_config(args.config)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    # Command-line overrides of the PPO settings
    cfg['ppo']['num_envs'] = args.num_envs
    cfg['ppo']['num_timesteps'] = args.total_steps
    if args.obs_activity:
        obs_keys = list(cfg['env'].get('observations', ['proprio', 'ref_lookahead']))
        if 'activity' not in obs_keys:
            obs_keys.append('activity')            # appended last: the teacher reads obs[:, :t_obs]
        cfg['env']['observations'] = obs_keys

    # ── environment (built as in rl/train.py) ──────────────────────────────
    from reference_np import load_reference, load_split, merge_references, trials_for_subject
    from model_utils import load_canonical, make_subject_model, set_mtp_passive, subject_idx_from_key
    from env import WarpMimicEnv

    lm = load_canonical(cfg['fm_id'], cfg['material_run'])
    tc = cfg['env'].get('solref_tc')
    split = load_split(cfg.get('split'))
    subjects = list(split['subjects'])
    holdout_clips = split['holdout_clips']
    nworld = args.num_envs

    print(f'Building env: {len(subjects)} subjects, {nworld} worlds')

    subject_data = []
    for subj in subjects:
        idx_s = subject_idx_from_key(lm, subj)
        m_s = make_subject_model(lm, idx_s)
        if tc is not None:
            m_s.geom_solref[lm.sphere_gids, 0] = float(tc)
        mtp_k = cfg['env'].get('mtp_stiffness')
        if mtp_k is not None:
            set_mtp_passive(m_s, mtp_k, cfg['env'].get('mtp_damping'))

        h5s = trials_for_subject(subj, cfg['activities'],
                                 exclude=split.get('exclude_clips', ()))
        ho = holdout_clips.get(subj, set())
        h5s_train = [h for h in h5s if os.path.basename(h) not in ho]
        if not h5s_train:
            continue
        ref, bw = load_reference(m_s, h5s_train, fm_id=cfg['fm_id'])
        subject_data.append((m_s, ref, bw, subj))

    # Merge into one multi-subject env
    models = [d[0] for d in subject_data]
    refs = [d[1] for d in subject_data]
    bws = [d[2] for d in subject_data]
    names = [d[3] for d in subject_data]

    # Teacher manifest, read before the environment is built so that the teacher's GRF estimator
    # checkpoint can be passed to it
    t_dir = t_man = None
    if args.teacher:
        sys.path.insert(0, os.path.join(_RL, 'validation'))
        from validate import resolve_run
        t_dir = resolve_run(args.teacher)
        with open(os.path.join(t_dir, 'manifest.json')) as f:
            t_man = json.load(f)
        t_split = t_man.get('cfg', {}).get('split')
        assert t_split is None or t_split == cfg.get('split'), \
            f"teacher split {t_split!r} != config split {cfg.get('split')!r} (unseen rows need the unseen teacher)"

    # Checkpoint of the GRF estimator behind the ref_grf_res observation. The estimator is fitted
    # per benchmark on its training subjects, so it must match the split: with a teacher it is the
    # teacher's own estimator (the seen estimator was fitted on subjects that the unseen benchmark
    # holds out). Without a teacher it is looked up from the split of the config.
    if 'ref_grf_res' in (cfg['env'].get('observations') or []):
        ck = args.grf_res_ckpt or (t_man or {}).get('cfg', {}).get('env', {}).get('grf_res_ckpt')
        if not ck:
            split_name = str(cfg.get('split') or 'allact_seen')
            suffix = split_name[len('allact_'):] if split_name.startswith('allact_') else split_name
            ck = os.path.join('checkpoints', 'grf_estimator', suffix, 'grf_res.pt')
        assert os.path.exists(ck), f'grf_res checkpoint not found: {ck}'
        cfg['env']['grf_res_ckpt'] = ck
        print(f'grf_res estimator: {ck}')

    if len(models) == 1:
        env = WarpMimicEnv(models[0], refs[0], bws[0], cfg['env'],
                           nworld=nworld, device=args.device)
    else:
        merged_ref, frame_off = merge_references(refs)
        env = WarpMimicEnv(
            models[0], merged_ref, bws[0], cfg['env'],
            nworld=nworld, device=args.device,
            subject_models=models,
            subject_bws=bws,
            subject_frame_offsets=frame_off)
    env.subject_names = names

    obs_size = env.observation_size
    act_size = env.action_size
    nu = env.nu
    priv_size = env.priv_size

    print(f'obs_size={obs_size}, act_size={act_size}, nu={nu}, priv_size={priv_size}')

    # ── policies ──────────────────────────────────────────────────────────
    activity = cfg.get('activities', ['walk'])[0]
    sched = ScheduledPolicy(args.schedule, env, activity, device=args.device,
                            balance_gain=0.0, balance_damp=0.0)

    aux_index = None if args.no_aux else getattr(env, 'aux_index', None)
    aux_env = 0 if aux_index is None else len(aux_index)
    reflex_n = int(sched.gain_reflex_n)
    reflex_rl = bool(reflex_n) and sched.gain_reflex_mode == 'rl'
    if reflex_n:
        if not reflex_rl:
            assert args.teacher, 'imitation gain reflex needs a full-policy --teacher for its targets'
        assert sched.gain_reflex_aux_offset == aux_env, \
            f'table gain_reflex_aux_offset {sched.gain_reflex_aux_offset} != env aux size {aux_env}'
    aux_size = aux_env + reflex_n
    balance = BalancePolicy(obs_size, nu, tuple(args.hidden), aux_size=aux_size).to(dev)
    balance.reflex_offset, balance.reflex_n = aux_env, reflex_n
    hybrid = HybridPolicy(balance, sched, nu, aux_env=aux_env, reflex_std0=args.reflex_std0).to(dev)
    # 'rl' reflex: PPO sees an action of width act_size + reflex_n through the environment proxy
    ppo_env = ActionExtEnv(env, reflex_n) if reflex_rl else env
    if reflex_n:
        print(f'Gain reflex: {reflex_n} outputs, mode {sched.gain_reflex_mode}'
              + (f', bound ±{sched.gain_reflex_bound:g} (residual on the program), std0 {args.reflex_std0:g}, '
                 f'PPO action width {ppo_env.action_size}' if reflex_rl else ' (teacher block means)'))

    critic_priv_size = int(getattr(env, 'critic_priv_size', priv_size))
    value_hidden = cfg.get('networks', {}).get('value', [512, 256, 128])
    value_in = obs_size + critic_priv_size

    class _Value(nn.Module):
        def __init__(self, in_size, hidden):
            super().__init__()
            self.net = nn.Sequential(
                _mlp([in_size] + list(hidden)),
                nn.Linear(hidden[-1], 1))
        def forward(self, x):
            return self.net(x).squeeze(-1)

    value_net = _Value(value_in, value_hidden).to(dev)

    obs_norm = RunningMeanStd((obs_size,)).to(dev)
    priv_norm = RunningMeanStd((priv_size,)).to(dev) if priv_size > 0 else None

    n_bal = sum(p.numel() for p in balance.parameters())
    n_val = sum(p.numel() for p in value_net.parameters())
    print(f'\nBalance network: {n_bal:,} params (hidden {args.hidden}, aux_size {aux_size}'
          f'{f" = {aux_env} env + {reflex_n} gain reflex" if reflex_n else ""})')
    print(f'Value network:   {n_val:,} params (critic_priv={critic_priv_size})')
    print(f'Gain schedule:   {nu * 2 * 101:,} params (frozen)')
    print(f'Total trainable: {n_bal + n_val:,}')

    # ── teacher (distillation) ────────────────────────────────────────────
    distill = None
    if args.teacher:
        from validate import load_policy_from_ckpt
        t_obs = int(t_man['observation_size'])
        assert t_obs <= obs_size and (obs_size - t_obs) in (0, 7), (t_obs, obs_size)
        t_ckpt = os.path.join(t_dir, 'checkpoints', 'final.pt')
        if t_man.get('balance_hidden'):
            # the teacher is itself a gain-schedule run: its δq network is the target
            t_state = torch.load(t_ckpt, map_location=dev)
            _taux = t_state['balance'].get('aux_head.weight')
            t_net = BalancePolicy(t_obs, nu, tuple(t_man['balance_hidden']),
                                  aux_size=int(_taux.shape[0]) if _taux is not None else 0).to(dev)
            t_net.load_state_dict(t_state['balance'])
            t_net.eval()
            t_norm = RunningMeanStd((t_obs,)).to(dev)
            t_norm.load_state_dict(t_state['obs_norm'])
            teacher_dq = lambda o: t_net.forward(o)[0]
            t_kind = f'hybrid δq net {t_man["balance_hidden"]}'
        else:
            t_pol, t_norm = load_policy_from_ckpt(t_man['cfg'], t_obs, t_man['action_size'],
                                                  t_ckpt, device=args.device)
            teacher_dq = lambda o: t_pol.forward(o)[0][:, 2 * nu:]
            teacher_gains = lambda o: t_pol.forward(o)[0][:, :2 * nu]
            t_kind = 'full policy (δq block)'
        if reflex_n and not reflex_rl:
            assert not t_man.get('balance_hidden'), 'gain reflex targets need the full-policy teacher'
        with torch.no_grad():
            obs_norm.mean[:t_obs] = t_norm.mean
            obs_norm.var[:t_obs] = t_norm.var
            obs_norm.count.copy_(t_norm.count)
        print(f'Teacher: {t_dir} ({t_kind}; distill_w {args.distill_w} → {args.distill_floor} over '
              f'{args.distill_frac:.0%}; teacher obs {t_obs}/{obs_size}'
              f'{f"; gain reflex ×{reflex_n} imitation w {args.reflex_w}" if reflex_n else ""})')

        def distill(obs_n, frac):
            """Extra loss for ppo.train at training fraction frac: annealed MSE to the teacher δq,
            plus the gain-reflex imitation loss. Returns None when no term is active."""
            w = max(args.distill_floor,
                    args.distill_w * max(0.0, 1.0 - frac / max(args.distill_frac, 1e-9)))
            loss, used = 0.0, False
            if w > 0.0:
                with torch.no_grad():
                    target = teacher_dq(obs_n[:, :t_obs])
                dq = balance.forward(obs_n)[0]
                loss = loss + w * nn.functional.mse_loss(dq, target)
                used = True
            if reflex_n and not reflex_rl:
                # Imitation-mode gain reflex: the reflex outputs regress the teacher's per-block
                # mean gain action. At act time the table keeps the within-block shape and the
                # reflex sets the level (ScheduledPolicy.apply_reflex).
                with torch.no_grad():
                    tg = sched.leg_means(teacher_gains(obs_n[:, :t_obs]))
                loss = loss + args.reflex_w * nn.functional.mse_loss(balance.reflex(obs_n), tg)
                used = True
            return loss if used else None

    # ── run directory ─────────────────────────────────────────────────────
    run_id = (f'{datetime.date.today():%y%m%d}_balance_'
              f'{"x".join(str(h) for h in args.hidden)}_s{args.seed}_{args.tag}')
    run_dir = pathlib.Path(_HERE) / 'runs' / run_id
    ckpt_dir = run_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / 'manifest.json', 'w') as f:
        json.dump(dict(
            cfg=cfg, observation_size=obs_size, action_size=act_size,
            balance_hidden=args.hidden, balance_params=n_bal, aux_size=aux_size,
            aux_env_size=aux_env, gain_reflex_n=reflex_n, reflex_w=args.reflex_w,
            gain_reflex_blocks=sched.reflex_blocks.tolist() if reflex_n else None,
            schedule_path=args.schedule, run_id=run_id,
            gain_reflex_mode=sched.gain_reflex_mode if reflex_n else None,
            gain_reflex_bound=sched.gain_reflex_bound if reflex_rl else None,
            reflex_std0=args.reflex_std0 if reflex_rl else None,
            grf_res_ckpt=cfg['env'].get('grf_res_ckpt'),
            teacher=args.teacher, teacher_dir=t_dir,
            distill_w=args.distill_w, distill_frac=args.distill_frac,
            distill_floor=args.distill_floor,
            obs_activity=bool(args.obs_activity),
        ), f, indent=2)

    print(f'Run: {run_dir}\n')

    if aux_env == 0:
        cfg['ppo']['aux_w'] = 0.0

    # ── PPO ───────────────────────────────────────────────────────────────
    from ppo import train as ppo_train

    _ckpt_every = 50_000_000   # progress_fn runs every total/num_evals steps; save on each crossing
    _last_ckpt = [0]

    def progress_fn(step, metrics):
        parts = [f'  step={step:>12,}',
                 f'rew={metrics.get("training/reward_mean", 0):.4f}',
                 f'ent={metrics.get("training/entropy", 0):.3f}']
        for k, lab in (('training/extra_loss', 'distill'), ('training/aux_loss', 'aux'),
                       ('training/policy_loss', 'pi'), ('training/value_loss', 'v')):
            if k in metrics:
                parts.append(f'{lab}={metrics[k]:.4f}')
        print('  '.join(parts), flush=True)
        if step // _ckpt_every > _last_ckpt[0]:
            _last_ckpt[0] = step // _ckpt_every
            torch.save(dict(_ckpt_state(), step=step),
                       ckpt_dir / f'{step:012d}.pt')      # named by step: validate.py --ckpt <step>

    def _ckpt_state():
        # 'balance' holds exactly the keys that the loader of rl/validation/validate.py expects
        # (strict load). The log-std of the 'rl' reflex is stored under its own top-level key.
        st = {'balance': balance.state_dict(), 'value': value_net.state_dict(),
              'obs_norm': obs_norm.state_dict()}
        if reflex_rl:
            st['reflex_log_std'] = hybrid.log_std_reflex.detach().cpu()
        return st

    ppo_train(ppo_env, hybrid, value_net, obs_norm, cfg['ppo'],
              eval_env=None, progress_fn=progress_fn, device=args.device,
              priv_norm=priv_norm, extra_loss_fn=distill)

    torch.save(_ckpt_state(), ckpt_dir / 'final.pt')
    print(f'\nDone. {run_dir}')


if __name__ == '__main__':
    main()
