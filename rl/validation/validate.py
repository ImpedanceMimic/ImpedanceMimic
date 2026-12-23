"""
Benchmark evaluator: rolls a trained policy out on reference clips in simulation and scores it against the
measured kinematics, ground reaction forces (GRF), centre of pressure (CoP) and inverse-dynamics joint torques.

For every evaluation set of a run it writes one metrics.csv (one row per clip, then MEAN, STD and CONFIG rows) and,
unless disabled, interactive HTML dashboards and rollout videos. `evaluate.py` at the repository root scores the
released checkpoints through this script, with `--no-html --no-video --set-env et_root_m=0`.

Usage:
  # Run trained on a split (cfg.split): scores the whole evaluation set the split defines, read from the run's
  # manifest. Every training subject with held-out clips is scored on exactly those clips (seen benchmark) and
  # every evaluation subject of the split, absent from training, on all its clips (unseen benchmark).
  # One directory per evaluation set: <run_dir>/eval_<Dataset>_<subject>/
  python rl/validation/validate.py --run <run_dir or run_id>
  python rl/validation/validate.py --runs <run_dir> <run_dir> ... --no-html --no-video
  # Ad-hoc evaluation set: --subject is repeatable. A training subject resolves to its held-out clips, or with
  # --in-dist to its training clips (eval_<Dataset>_<subject>_train/); any other subject to all its clips.
  python rl/validation/validate.py --run <run> --subject Moore2015/subject5 --in-dist
  # Run trained without a split (subject / extra_subjects / holdout_stems configs): the held-out clips of the
  # primary subject go to eval/, and --subject X scores all clips of X in eval_<subject>/.
  python rl/validation/validate.py --run <run> [--trials <h5> ...] [--ckpt final] [--max-trials 2]

A run directory holds manifest.json and checkpoints/<ckpt>.pt. A bare run id is looked up under
$IMPEDANCEMIMIC_SCRATCH/runs/*/<run_id>.

Conventions:
  - Physics: WarpMimicEnv (MuJoCo Warp, GPU), one world per (clip, segment) episode, deterministic policy (mean
    action). Checkpoints are PyTorch state dicts (policy, value, obs_norm).
  - GRF and CoP are read on the GPU from the environment's own post-step contact forces. Forces are reported in
    body weights (BW) in the simulation world frame: x = initial heading of the clip (AP), y = lateral (ML), z = up.
  - --warmup-s (default 0.1): the first 0.1 s after every reset is excluded from every fidelity metric. A reset
    places the body at the reference pose without settling, which gives a 1-2 BW spike on one foot in the first
    1-3 frames. Survival, completion and n_falls use every frame. Every row records warmup_frames.
  - --ckpt <step> (other than final) writes to directories suffixed _ckpt<step>, so the metrics of the final
    checkpoint are never overwritten.
  - Dashboards and videos: up to --max-html dashboards per evaluation set, evenly spaced over the clip list, a
    video of the first clip, and one dashboard and one video per activity present. The held-out clips of a seen
    split are budgeted per dataset instead (see _plan_media).
  - Gain-range columns (impedance policies): kp_res_* / kd_res_* are the mean log-gain residual in units of the
    gain range (-1 ... +1); *_hi_frac / *_lo_frac are the fractions of frames within 5 % of the top / bottom of
    the range. They are split by stance (simulated Fz > 0.1 BW on the joint's foot) and swing, and given over
    all leg joints and per joint group (ankle_angle_, knee_angle_, hip_flexion_).

Outputs in each evaluation directory:
  metrics.csv                 one row per clip, then MEAN, STD and CONFIG rows
  <clip>.html                 self-contained interactive dashboard
  policy_<ckpt>_<clip>.mp4    rollout video (simulated body and reference ghost)
  traj/<clip>.npz             per-frame arrays, with --dump-traj
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

import h5py
import mujoco
import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_SCRIPT_DIR))   # validation/ → rl/ → repository root
_TRAIN_DIR = os.path.dirname(_SCRIPT_DIR)   # rl/: env, model_utils, reference_np and networks are imported from here
sys.path.insert(0, _TRAIN_DIR)
sys.path.insert(0, _REPO)

from lib import paths
from lib.contact import metrics as M
from reference_np import (_valid_segments, build_qpos_map, heading_to_world, load_split,
                          qpos_from_h5, root_theta, split_eval_protocol)
from model_utils import load_canonical, make_subject_model, set_mtp_passive, subject_idx_from_key
from env import WarpMimicEnv

MIN_SEG_LEN = 25

_PELVIS_DOFS = [('pelvis_tx (m)', 0, 1.0), ('pelvis_ty (m)', 1, 1.0),
                ('pelvis_tz (m)', 2, 1.0), ('pelvis_tilt', 3, np.degrees(1)),
                ('pelvis_list', 4, np.degrees(1)),
                ('pelvis_rotation', 5, np.degrees(1))]
_PELVIS_CSV = [
    ('pelvis_tx_rmse_m',       0, 1.0),
    ('pelvis_ty_rmse_m',       1, 1.0),
    ('pelvis_tz_rmse_m',       2, 1.0),
    ('pelvis_tilt_rmse_deg',   3, np.degrees(1)),
    ('pelvis_list_rmse_deg',   4, np.degrees(1)),
    ('pelvis_rotation_rmse_deg', 5, np.degrees(1)),
]

def resolve_run(run: str):
    """Run directory for a path or a run id (a run id is looked up under <scratch>/runs/*/<run_id>)."""
    if os.path.isdir(run):
        return run
    hits = glob.glob(str(paths.SCRATCH / 'runs' / '*' / run))
    if len(hits) != 1:
        sys.exit(f'--run {run}: {len(hits)} matches under {paths.SCRATCH / "runs"}')
    return hits[0]


def load_policy_from_ckpt(cfg: dict, obs_size: int, act_size: int, ckpt_path: str, device='cuda'):
    """Load the policy and its observation normaliser from a .pt checkpoint. Returns (policy, obs_norm)."""
    from networks import Policy, RunningMeanStd
    dev = torch.device(device)
    state = torch.load(ckpt_path, map_location=dev)
    _aux = state['policy'].get('aux_head.weight')          # auxiliary head present in the checkpoint?
    policy   = Policy(obs_size, act_size, hidden=tuple(cfg['networks']['policy']),
                      state_dep_std=bool(cfg.get('ppo', {}).get('state_dep_std', False)),
                      min_std=float(cfg.get('ppo', {}).get('min_std', 0.05)),
                      aux_size=int(_aux.shape[0]) if _aux is not None else 0).to(dev)
    obs_norm = RunningMeanStd((obs_size,)).to(dev)
    policy.load_state_dict(state['policy'])
    obs_norm.load_state_dict(state['obs_norm'])
    policy.eval()
    return policy, obs_norm


class _GainOverridePolicy:
    """Policy wrapper for --gain-override: keeps the checkpoint's own δq and replaces its gain actions
    [a_kp, a_kd] with a frozen phase-indexed schedule (an .npz of baselines/gain_schedule) or with zeros
    (nominal gains)."""
    def __init__(self, base, env, spec, activity, device):
        self.base, self.nu, self.dev = base, int(env.nu), torch.device(device)
        self.env = env
        if spec == 'nominal':
            self.sched = None
        else:
            kind, _, path = spec.partition(':')
            if kind != 'schedule' or not path:
                raise ValueError(f"--gain-override expects 'nominal' or 'schedule:<npz>', got {spec!r}")
            sys.path.insert(0, os.path.join(_REPO, 'baselines/gain_schedule'))
            from scheduled_policy import ScheduledPolicy
            self.sched = ScheduledPolicy(path, env, activity, device=device)

    def __call__(self, obs_n):
        a, extra = self.base(obs_n)
        a = a.clone()
        if self.sched is None:
            a[:, :2 * self.nu] = 0.0
        else:
            a[:, :2 * self.nu] = self.sched.gains_at(self.env._frames)
        return a, extra


def _load_hybrid_policy(cfg, manifest, ckpt_path, env, device):
    """Load a gain-schedule run (baselines/gain_schedule/train_gain_schedule.py): a frozen phase-indexed gain
    table plus a δq network. The run's manifest carries balance_hidden and schedule_path; the checkpoint holds
    'balance' and 'obs_norm'. Returns (policy, obs_norm) with the same call convention as a trained policy."""
    sys.path.insert(0, os.path.join(_REPO, 'baselines/gain_schedule'))
    from scheduled_policy import ScheduledPolicy
    from train_gain_schedule import BalancePolicy
    from networks import RunningMeanStd
    dev = torch.device(device)
    state = torch.load(ckpt_path, map_location=dev)
    obs_size, nu = int(manifest['observation_size']), int(env.nu)
    _aux = state['balance'].get('aux_head.weight')
    balance = BalancePolicy(obs_size, nu, tuple(manifest['balance_hidden']),
                            aux_size=int(_aux.shape[0]) if _aux is not None else 0).to(dev)
    balance.load_state_dict(state['balance'])
    balance.eval()
    obs_norm = RunningMeanStd((obs_size,)).to(dev)
    obs_norm.load_state_dict(state['obs_norm'])
    sched_path = manifest['schedule_path']
    if not os.path.isabs(sched_path):
        sched_path = os.path.join(_REPO, sched_path)
    sched = ScheduledPolicy(sched_path, env, cfg.get('activities', ['walk'])[0], device=device)

    class _Hybrid:
        def __call__(self, obs_n):
            with torch.no_grad():
                dq, _ = balance.forward(obs_n)
                return torch.cat([sched.gains_at(env._frames), dq], dim=1), None
    return _Hybrid(), obs_norm


class _ZeroPolicy:
    """Policy for --zero-policy: the action is zero, i.e. nominal gains and setpoint q_cmd = q* (plus the
    feedforward torque when --set-env ff_tau_scale=... is given). This is the open-loop PD replay of the
    reference through the training environment, scored like a checkpoint."""
    def __init__(self, act_size, device):
        self.act_size, self.dev = int(act_size), torch.device(device)

    def __call__(self, obs):
        return torch.zeros(obs.shape[0], self.act_size, device=self.dev), None


class _IdentityNorm:
    """Pass-through observation normaliser, used with _ZeroPolicy."""
    def normalize(self, x):
        return x


def _scored_torque(env):
    """Joint torque recorded for the torque metrics, (nworld, n_joints) in N·m."""
    return env.joint_torque()


def build_env(cfg: dict, mj_model, ref, bw: float, device='cuda',
              nworld: int = 1, gain_ref_model=None) -> WarpMimicEnv:
    """Build a WarpMimicEnv for evaluation rollouts (one world per episode).

    gain_ref_model: only for runs whose config has no env.inertia_ref. Their nominal gains are anchored at the
    joint-space inertia M_jj of the first training subject, so an evaluation on another body must pass that
    model to scale kp / kd by M_jj(subject) / M_jj(first training subject), as a training world does.
    Runs trained with the constant env.inertia_ref need nothing."""
    # perturb_bw is a training-only random force on the pelvis: it would enter the simulated-vs-measured GRF
    # comparison directly, so it is switched off for scoring. The observation noise and bias on the GRF estimate
    # (ref_grf_res) are training-only augmentations as well.
    env_cfg = dict(cfg['env'], perturb_bw=0.0, grf_res_obs_noise=0.0, grf_res_obs_bias=0.0)
    return WarpMimicEnv(mj_model, ref, bw, env_cfg, nworld=nworld,
                        device=device, gain_ref_model=gain_ref_model)


def read_trial_data(mj_model_cpu, env, h5_path):
    """Load the reference-side arrays of one clip (kinematics, GRF, CoP, inverse-dynamics torques, valid
    segments) for metric assembly."""
    with h5py.File(h5_path, 'r') as f:
        cop_is_local = 'cop_local' in f
        cop_meas = (f['cop_local'] if cop_is_local else f['cop'])[:]
        heading = f['heading'][:] if (cop_is_local and 'heading' in f) else None
        tau_all = f['tau'][:]
        dof_names = [n.decode() if isinstance(n, bytes) else str(n)
                     for n in f.attrs['dof_names']]
        activity = str(f.attrs.get('activity_main', 'other'))
    qpos_trial, _, grf_trial, _, is_valid, dt, bw, _ = qpos_from_h5(mj_model_cpu, h5_path)
    if heading is not None:
        # cop_local is stored in the per-frame heading frame. Rotate it by the root yaw θ(t) into the simulation
        # world frame, as qpos_from_h5 does for the GRF. The root translation (tx, tz) is added in build_trial_arrs.
        theta = root_theta(heading, dt)
        for xc, zc in ((0, 2), (3, 5)):
            cop_meas[:, xc], cop_meas[:, zc] = heading_to_world(theta, cop_meas[:, xc], cop_meas[:, zc])
    segs = _valid_segments(is_valid, MIN_SEG_LEN)
    free_map, _ = build_qpos_map(mj_model_cpu, dof_names)
    adr2col = {adr: col for col, adr in free_map.items()}
    tau_cols = np.array([adr2col[int(a)] for a in env.act_qpa])
    ee_ref = M.ref_foot_positions(mj_model_cpu, qpos_trial)   # lib.contact.metrics
    return dict(qpos_trial=qpos_trial, grf_trial=grf_trial, cop_meas=cop_meas,
                tau_all=tau_all, tau_cols=tau_cols, segs=segs, dt=dt, bw=bw,
                cop_is_local=cop_is_local, activity=activity, ee_ref=ee_ref,
                ref_frames_total=sum(len(s) for s in segs))


def rollout_batched(env, policy, obs_norm, episodes):
    """Roll out episodes in parallel worlds, in waves of env.nworld.

    The cost of one env.step is dominated by kernel launches and barely depends on the number of worlds, so
    batching clips across worlds divides the wall-clock time by nworld. Each episode is one (clip, segment) with
    its global start frame in the environment's concatenated reference. Data recorded after a world's first done
    flag is discarded. The flags accumulate on the GPU and are transferred every CHECK steps (no per-step
    sync); the step of each fall is recovered exactly from the accumulated flags afterwards.

    Returns one dict per episode: n_steps, fell, and the per-step arrays qpos, ctrl (joint torque), act (gain
    residuals), F (foot forces, N), cop, ee (foot body positions) and anchor (root-anchor wrench, or None).
    """
    import warp as wp
    W = env.nworld
    results = [None] * len(episodes)
    CHECK = 32

    for w0 in range(0, len(episodes), W):
        chunk = episodes[w0:w0 + W]
        n = len(chunk)
        starts = torch.zeros(W, dtype=torch.long)
        for i, ep in enumerate(chunk):
            starts[i] = ep['ref_start']
        obs = env.reset_to(starts)
        S_max = max(len(ep['seg']) - 1 for ep in chunk)

        _anchor = getattr(env, 'root_anchor_w', 0.0) > 0.0        # root-anchor diagnostic enabled
        g = {k: [] for k in ('qpos', 'ctrl', 'act', 'F', 'cop', 'ee',
                             'done', 'trunc') + (('anchor',) if _anchor else ())}
        s = 0
        while s < S_max:
            with torch.no_grad():
                mean, _ = policy(obs_norm.normalize(obs))
            obs, _, done, info = env.step(mean)
            F, cop = env._foot_force_cop()
            g['qpos'].append(wp.to_torch(env.wd.qpos).clone())
            g['ctrl'].append(_scored_torque(env).clone())       # = wd.ctrl except for muscle actuation
            g['ee'].append(wp.to_torch(env.wd.xpos)[:, env._ee_ids_t].clone())
            g['act'].append(env._gain_res.clone())   # realized gain residuals
            g['F'].append(F.clone())
            g['cop'].append(cop.clone())
            if _anchor:
                g['anchor'].append(env._root_anchor_last.clone())   # (W, 6) N / N·m
            g['done'].append(done.float().clone())
            g['trunc'].append(info['truncation'][:].float().clone())
            s += 1
            if s % CHECK == 0 or s >= S_max:
                dn = torch.stack(g['done']).cpu().numpy()[:, :n]
                if (dn.max(0) > 0.5).all():
                    break

        stk = {k: torch.stack(g[k]).cpu().numpy() for k in g}
        dn, tr = stk['done'], stk['trunc']                      # (S, W)
        for i, ep in enumerate(chunk):
            L = len(ep['seg'])
            hits = np.flatnonzero(dn[:, i] > 0.5)
            n_steps = int(hits[0]) + 1 if len(hits) else stk['qpos'].shape[0]
            n_steps = min(n_steps, L - 1)
            fell = bool(len(hits)) and tr[hits[0], i] < 0.5
            results[w0 + i] = dict(
                n_steps=n_steps, fell=fell,
                qpos=stk['qpos'][:n_steps, i], ctrl=stk['ctrl'][:n_steps, i],
                act=stk['act'][:n_steps, i], F=stk['F'][:n_steps, i],
                cop=stk['cop'][:n_steps, i], ee=stk['ee'][:n_steps, i],
                anchor=stk['anchor'][:n_steps, i] if _anchor else None)
    return results


def build_trial_arrs(env, td, ep_results):
    """Assemble the per-frame arrays of one clip from the batched results of its episodes.

    Segments are concatenated with one NaN row between them. Returns (arrs, info): arrs maps a column name to a
    (frames, ...) array (GRF in BW, CoP and foot positions in m, torques in N·m, gains in N·m/rad and
    N·m·s/rad); info holds the clip-level counts (segments, falls, frames completed and in the reference)."""
    kp_nom_np = env.kp_t.cpu().numpy()
    kd_nom_np = env.kd_t.cpu().numpy()
    gain_scale = float(getattr(env, 'gain_log_scale', 1.0))
    _gk = getattr(env, 'gain_log_scale_kd', None)            # optional separate log-range for kd
    gain_scale_kd = gain_scale if _gk is None else float(_gk)
    # Number of joints in the gain columns. It equals env.nu for every action space except muscle actuation, where
    # nu counts the 80 muscles + 3 lumbar motors while kp_t, kd_t and _gain_res[:, :2 * nj] stay per joint (zeros,
    # i.e. nominal gains).
    nu = env.nj if getattr(env, '_muscle', False) else env.nu

    qpos_trial = td['qpos_trial']
    cop_is_local = td['cop_is_local']
    dt, bw = td['dt'], td['bw']

    cols = ('time', 'qpos_sim', 'qpos_ref', 'ctrl', 'tau_ref',
            'grf_sim_r', 'grf_sim_l', 'grf_meas_r', 'grf_meas_l',
            'cop_sim_r', 'cop_sim_l', 'cop_meas_r', 'cop_meas_l',
            'ee_sim_r', 'ee_sim_l', 'ee_ref_r', 'ee_ref_l',
            'cop_foot_sim_r', 'cop_foot_sim_l', 'cop_foot_meas_r', 'cop_foot_meas_l',
            'kp_gains', 'kd_gains', 'root_anchor')
    out = {c: [] for c in cols}
    n_falls = 0
    frames_done = 0
    frames_ref = 0
    seg_survived = []

    for seg, res in zip(td['segs'], ep_results):
        L = len(seg)
        frames_ref += L - 1
        T = res['n_steps']
        frames_done += T
        if res['fell']:
            n_falls += 1
        seg_survived.append(not res['fell'])

        orig = np.asarray(seg[1:1 + T])
        F_s, cop_s, ee_s = res['F'], res['cop'].copy(), res['ee']

        # The env clamps Fz at 1 N in the CoP division. Below that load the CoP is undefined: set it to NaN.
        for k in range(2):
            cop_s[F_s[:, k, 2] <= 1.0, k, :] = np.nan

        # res['act'] holds env._gain_res: the realized gain residuals in action units (lagged when
        # gain_tau_act > 0; zeros, i.e. nominal gains, for action spaces without learned gains).
        # Reconstruct the gains the torque law applied: nominal gains × GRF-gate σ (kp) or sqrt(σ) (kd)
        # × exp(scale · residual), then the gain_hard_cap clamp.
        kp0_seg, kd0_seg = kp_nom_np, kd_nom_np
        if getattr(env, 'grf_gate_kp', False):
            jft = env._jft.cpu().numpy()                       # (nu,) +1 right leg, -1 left leg, 0 otherwise
            if getattr(env, 'grf_gate_source', 'ref') == 'sim':
                # the sim-sourced gate reads the simulated foot Fz of the previous step
                fz = np.maximum(F_s[:, :, 2] / bw, 0.0)        # (T, 2) BW
                fz = np.vstack([fz[:1], fz[:-1]])
            else:
                curr = np.asarray(seg[0:T])                    # frames the gate read
                fz = np.nan_to_num(td['grf_trial'][curr][:, [1, 4]])  # (T,2) R/L BW
            fz_j = np.where(jft > 0, fz[:, 0:1],
                            np.where(jft < 0, fz[:, 1:2],
                                     fz.mean(1, keepdims=True)))       # (T, nu)
            sig = 1.0 / (1.0 + np.exp(-(env.grf_kp_alpha * fz_j + env.grf_kp_beta)))
            kp0_seg = kp_nom_np * sig
            kd0_seg = kd_nom_np * np.sqrt(sig)
        kp_s = kp0_seg * np.exp(gain_scale * res['act'][:, :nu])
        kd_s = kd0_seg * np.exp(gain_scale_kd * res['act'][:, nu:2 * nu])
        if getattr(env, 'kd_crit_t', None) is not None:
            kd_s = np.minimum(kd_s, env.kd_crit_t[0].cpu().numpy())
            kp_s = np.minimum(kp_s, env._kp_cap_margin
                              * (env._kp_cap_4mh2[0].cpu().numpy()
                                 - env._kp_cap_2oh * kd_s))

        gm = td['grf_trial'][orig]
        cm = td['cop_meas'][orig]
        # cop_local has the canonical orientation but a belt-fixed origin: add the reconstructed reference root
        # translation (OpenSim tx / tz).
        tx = qpos_trial[orig, 0] if cop_is_local else np.zeros(T, np.float32)
        tz = qpos_trial[orig, 2] if cop_is_local else np.zeros(T, np.float32)

        out['time'].extend(orig * dt)
        out['qpos_sim'].extend(res['qpos'])
        out['qpos_ref'].extend(qpos_trial[orig])
        out['ctrl'].extend(res['ctrl'])
        out['tau_ref'].extend(td['tau_all'][orig][:, td['tau_cols']])
        out['grf_sim_r'].extend(F_s[:, 0, :] / bw)
        out['grf_sim_l'].extend(F_s[:, 1, :] / bw)
        out['grf_meas_r'].extend(np.stack([gm[:, 0], -gm[:, 2], gm[:, 1]], axis=1))
        out['grf_meas_l'].extend(np.stack([gm[:, 3], -gm[:, 5], gm[:, 4]], axis=1))
        out['cop_sim_r'].extend(cop_s[:, 0, :])
        out['cop_sim_l'].extend(cop_s[:, 1, :])
        out['cop_meas_r'].extend(np.stack([cm[:, 0] + tx, -(cm[:, 2] + tz)], axis=1))
        out['cop_meas_l'].extend(np.stack([cm[:, 3] + tx, -(cm[:, 5] + tz)], axis=1))
        out['ee_sim_r'].extend(ee_s[:, :2, :].reshape(T, 6))
        out['ee_sim_l'].extend(ee_s[:, 2:, :].reshape(T, 6))
        # Foot-frame CoP (simulation: foot bodies of the env; measured: forward kinematics of the reference
        # qpos on the same model), see lib.contact.metrics.foot_frame_cop.
        ee_r = td['ee_ref'][orig]                                   # (T, 4, 3)
        cm_r = np.stack([cm[:, 0] + tx, -(cm[:, 2] + tz)], axis=1)
        cm_l = np.stack([cm[:, 3] + tx, -(cm[:, 5] + tz)], axis=1)
        out['ee_ref_r'].extend(ee_r[:, :2, :].reshape(T, 6))
        out['ee_ref_l'].extend(ee_r[:, 2:, :].reshape(T, 6))
        out['cop_foot_sim_r'].extend(M.foot_frame_cop(cop_s[:, 0, :2], ee_s[:, 0], ee_s[:, 1], 'r'))
        out['cop_foot_sim_l'].extend(M.foot_frame_cop(cop_s[:, 1, :2], ee_s[:, 2], ee_s[:, 3], 'l'))
        out['cop_foot_meas_r'].extend(M.foot_frame_cop(cm_r, ee_r[:, 0], ee_r[:, 1], 'r'))
        out['cop_foot_meas_l'].extend(M.foot_frame_cop(cm_l, ee_r[:, 2], ee_r[:, 3], 'l'))
        out['kp_gains'].extend(kp_s)
        out['kd_gains'].extend(kd_s)
        # root-anchor wrench per control step (NaN when the anchor is off)
        out['root_anchor'].extend(res['anchor'] if res.get('anchor') is not None
                                  else np.full((T, 6), np.nan, dtype=np.float32))

        for c in cols:
            out[c].append(np.full_like(np.asarray(out[c][-1], dtype=np.float64), np.nan))

    arrs = {c: np.array(out[c][:-1]) for c in cols}
    return arrs, dict(activity=td['activity'], bw=bw, dt=dt,
                      n_segments=len(td['segs']), n_falls=n_falls,
                      frames_done=frames_done, frames_ref=frames_ref,
                      seg_survived=seg_survived,
                      ref_frames_total=td['ref_frames_total'])


# ── Video rendering ──

_VID_W, _VID_H = 960, 720
_VID_FPS = 30
_VID_SPHERES = False   # --video-spheres: draw the Falisse contact spheres on the simulated feet
_ARROW_SCALE = 0.0012
_ARROW_RADIUS = 0.012
_FORCE_THRESH = 20.0
_RGBA_GHOST = np.array([0.2, 0.85, 0.3, 0.4], dtype=np.float32)
_RGBA_SIM   = np.array([0.25, 0.3, 0.4, 1.0], dtype=np.float32)
_RGBA_ARR   = dict(r=(0.85, 0.19, 0.31, 1.0), l=(0.85, 0.19, 0.31, 1.0))  # #D93050


def _vid_add_skel(scn, m, data, rgba, radius=0.02):
    for b in range(1, m.nbody):
        p = m.body_parentid[b]
        if p == 0:
            continue
        a, c = data.xpos[p], data.xpos[b]
        if np.linalg.norm(c - a) < 1e-4 or scn.ngeom >= scn.maxgeom:
            continue
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                            size=np.zeros(3), pos=np.zeros(3),
                            mat=np.eye(3).flatten(), rgba=rgba)
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE,
                             radius, a.astype(np.float64), c.astype(np.float64))
        scn.ngeom += 1


def _vid_add_arrow(scn, pos, force, rgba):
    if np.linalg.norm(force) < _FORCE_THRESH or scn.ngeom >= scn.maxgeom:
        return
    end = pos + force * _ARROW_SCALE
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], type=mujoco.mjtGeom.mjGEOM_ARROW,
                        size=np.zeros(3), pos=np.zeros(3),
                        mat=np.eye(3).flatten(), rgba=np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW,
                         _ARROW_RADIUS, pos.astype(np.float64), end.astype(np.float64))
    scn.ngeom += 1


# ── Visual model (xml_simplified meshes, grid floor) ──

_RGBA_ARR_REF = dict(r=(0.08, 0.08, 0.15, 1.0), l=(0.08, 0.08, 0.15, 1.0))  # near-black

# Scene style: white floor with a mid-gray edge grid on a 64-texel texture (one-texel marks on a larger texture
# vanish under mipmapping) and a flat white sky.
_FLOOR_ASSETS = """\
    <texture name="_floor_tex" type="2d" builtin="checker" mark="edge"
             rgb1="0.96 0.96 0.96" rgb2="0.96 0.96 0.96"
             markrgb="0.50 0.50 0.50" width="64" height="64"/>
    <material name="_floor_mat" texture="_floor_tex" texrepeat="8 8"
              reflectance="0" specular="0" shininess="0"/>
"""
_SKYBOX = ('<texture type="skybox" builtin="flat" rgb1="0.98 0.98 0.98" rgb2="0.98 0.98 0.98" '
           'width="32" height="32"/>')


def _load_vis_model(xml_path):
    """Load the visual model (xml_simplified) with the video floor, skybox and lighting; geoms of group 2 are
    hidden."""
    with open(xml_path) as f:
        xml = f.read()
    xml = xml.replace('</asset>', _FLOOR_ASSETS + '</asset>', 1)
    xml = xml.replace('name="floor"', 'name="floor" material="_floor_mat"', 1)
    xml = re.sub(r'<texture type="skybox"[^>]*/>', _SKYBOX, xml, count=1)
    orig = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(xml_path)))
    try:
        m = mujoco.MjModel.from_xml_string(xml)
    finally:
        os.chdir(orig)
    for i in range(m.ngeom):
        if m.geom_group[i] == 2:
            m.geom_rgba[i, 3] = 0.0
    floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    if floor_id >= 0:
        m.geom_rgba[floor_id] = [1.0, 1.0, 1.0, 1.0]
        m.geom_size[floor_id] = [0, 0, 2.0]
    # Lighting: dim the camera headlight so that the directional light carries the scene; oblique light direction.
    _d = np.array([-0.35, 0.25, -1.0]); m.light_dir[0] = _d / np.linalg.norm(_d)
    m.light_castshadow[0] = 1; m.vis.quality.shadowsize = 4096
    m.vis.map.shadowclip = 2.0; m.vis.map.shadowscale = 1.0
    m.vis.headlight.ambient[:] = 0.15; m.vis.headlight.diffuse[:] = 0.25; m.vis.headlight.specular[:] = 0.1
    m.light_ambient[0] = [0.10, 0.10, 0.10]; m.light_diffuse[0] = [0.65, 0.65, 0.65]; m.light_specular[0] = [0.1, 0.1, 0.1]
    return m


def _save_geoms(scene, n):
    """Deep-copy the first n mjvGeoms in scene as a list of field dicts."""
    out = []
    for i in range(n):
        g = scene.geoms[i]
        d = {
            'type':        int(g.type),
            'dataid':      int(g.dataid),
            'objtype':     int(g.objtype),
            'objid':       int(g.objid),
            'category':    int(g.category),
            'segid':       int(g.segid) if hasattr(g, 'segid') else -1,
            'texrepeat':   np.array(g.texrepeat),
            'size':        np.array(g.size),
            'pos':         np.array(g.pos),
            'mat':         np.array(g.mat),
            'rgba':        np.array(g.rgba),
            'emission':    float(g.emission),
            'specular':    float(g.specular),
            'shininess':   float(g.shininess),
            'reflectance': float(g.reflectance),
        }
        for attr in ('matid', 'texcoord'):
            if hasattr(g, attr):
                d[attr] = int(getattr(g, attr))
        for attr in ('camdist', 'modelrnd'):
            if hasattr(g, attr):
                d[attr] = float(getattr(g, attr))
        out.append(d)
    return out


def _inject_geoms(scene, geom_data):
    """Append saved geom field-dicts into scene as new geoms."""
    for gd in geom_data:
        if scene.ngeom >= scene.maxgeom:
            break
        g = scene.geoms[scene.ngeom]
        g.type        = gd['type']
        g.dataid      = gd['dataid']
        g.objtype     = gd['objtype']
        g.objid       = gd['objid']
        g.category    = gd['category']
        g.size[:]     = gd['size']
        g.pos[:]      = gd['pos']
        g.mat[:]      = gd['mat']
        g.rgba[:]     = gd['rgba']
        g.emission    = gd['emission']
        g.specular    = gd['specular']
        g.shininess   = gd['shininess']
        g.reflectance = gd['reflectance']
        for attr in ('segid', 'matid', 'texcoord'):
            if hasattr(g, attr) and attr in gd:
                setattr(g, attr, gd[attr])
        if hasattr(g, 'texrepeat'):
            g.texrepeat[:] = gd['texrepeat']
        for attr in ('camdist', 'modelrnd'):
            if hasattr(g, attr) and attr in gd:
                setattr(g, attr, gd[attr])
        try:
            g.label = ''  # clear stale label from previous frame's slot
        except Exception:
            pass
        scene.ngeom += 1


def _get_falisse_gids(m_train):
    """Ids of the Falisse contact sphere geoms (named cf_*) in the training model."""
    return [g for g in range(m_train.ngeom)
            if (mujoco.mj_id2name(m_train, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('cf_')]


def _vid_add_falisse_feet(scn, m_train, d_train, falisse_gids):
    """Draw the Falisse contact spheres at the current body positions of the training model."""
    rgba = np.array([0.9, 0.45, 0.1, 0.85], dtype=np.float32)
    for g in falisse_gids:
        if scn.ngeom >= scn.maxgeom:
            break
        body_id = m_train.geom_bodyid[g]
        xmat = d_train.xmat[body_id].reshape(3, 3)
        pos = d_train.xpos[body_id] + xmat @ m_train.geom_pos[g]
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([m_train.geom_size[g, 0], 0.0, 0.0]),
            pos=pos.astype(np.float64),
            mat=np.eye(3).flatten().astype(np.float64),
            rgba=rgba)
        scn.ngeom += 1


def render_policy_video(mj_model_cpu, arrs, info, eval_dir, stem, ckpt, xml_vis_path):
    """Render the rollout video of one clip: the simulated body (opaque mesh) and the reference pose (slate
    semi-transparent ghost), with GRF arrows for both and, with --video-spheres, the Falisse contact spheres of
    the simulated feet.

    Two update_scene calls per frame: the ghost geoms are saved from the reference scene and appended to the
    policy scene, so both bodies render in one pass with correct depth testing and alpha blending.
    """
    import imageio

    m_train = mj_model_cpu
    d_train = mujoco.MjData(m_train)
    falisse_gids = _get_falisse_gids(m_train)

    m_vis = _load_vis_model(xml_vis_path)
    m_vis.vis.global_.offwidth  = max(m_vis.vis.global_.offwidth,  _VID_W)
    m_vis.vis.global_.offheight = max(m_vis.vis.global_.offheight, _VID_H)

    orig_rgba = m_vis.geom_rgba.copy()
    floor_id  = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_GEOM, 'floor')

    # ghost (reference pose, same frame as the policy): slate semi-transparent mesh
    ghost_rgba = orig_rgba.copy()
    for g in range(m_vis.ngeom):
        if g == floor_id or orig_rgba[g, 3] < 0.01:
            continue
        ghost_rgba[g] = [0.45, 0.50, 0.58, 0.45]

    d_vis = mujoco.MjData(m_vis)
    d_ref = mujoco.MjData(m_vis)
    renderer = mujoco.Renderer(m_vis, height=_VID_H, width=_VID_W)

    # Suppress all text labels; re-applied after every update_scene in case it resets flags
    opt = mujoco.MjvOption()
    opt.label = 0

    pelvis_id = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.0, 135, -25

    dt = info['dt']
    bw = info['bw']
    render_every = max(1, round(1.0 / (_VID_FPS * dt)))

    out_path = os.path.join(eval_dir, f'policy_{ckpt}_{stem}.mp4')
    writer = imageio.get_writer(out_path, fps=_VID_FPS, codec='libx264', quality=7)

    for t in range(len(arrs['qpos_sim'])):
        if np.isnan(arrs['qpos_sim'][t, 0]):
            continue
        if t % render_every:
            continue

        d_vis.qpos[:] = arrs['qpos_sim'][t]
        mujoco.mj_kinematics(m_vis, d_vis)
        mujoco.mj_camlight(m_vis, d_vis)
        cam.lookat[:] = d_vis.xpos[pelvis_id]

        has_ref = not np.isnan(arrs['qpos_ref'][t, 0])

        if has_ref:
            # Ghost scene first — save transparent geoms, then make policy the master
            d_ref.qpos[:] = arrs['qpos_ref'][t]
            mujoco.mj_kinematics(m_vis, d_ref)
            m_vis.geom_rgba[:] = ghost_rgba
            renderer.update_scene(d_ref, camera=cam, scene_option=opt)
            _geom_obj = int(mujoco.mjtObj.mjOBJ_GEOM)
            ghost_geom_data = [gd for gd in _save_geoms(renderer.scene, renderer.scene.ngeom)
                               if not (gd['objtype'] == _geom_obj and gd['objid'] == floor_id)]

        # Policy scene is always the master (opaque geoms at indices 0..n_pol)
        m_vis.geom_rgba[:] = orig_rgba
        renderer.update_scene(d_vis, camera=cam, scene_option=opt)
        # Re-assert render flags in case update_scene reset them
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]  = True

        if has_ref:
            # Transparent ghost geoms injected after opaque policy — correct blending order
            _inject_geoms(renderer.scene, ghost_geom_data)

        scn = renderer.scene

        # Falisse contact spheres of the simulated feet (diagnostic view, off by default)
        if _VID_SPHERES:
            d_train.qpos[:] = arrs['qpos_sim'][t]
            mujoco.mj_kinematics(m_train, d_train)
            _vid_add_falisse_feet(scn, m_train, d_train, falisse_gids)

        # GRF arrows: red for the simulation, near-black for the reference
        for side in ('r', 'l'):
            cop = arrs[f'cop_sim_{side}'][t]
            if not np.isnan(cop[0]):
                _vid_add_arrow(scn, np.array([cop[0], cop[1], 0.0]),
                               arrs[f'grf_sim_{side}'][t] * bw, _RGBA_ARR[side])
            if has_ref:
                cop_ref = arrs[f'cop_meas_{side}'][t]
                if not np.isnan(cop_ref[0]):
                    _vid_add_arrow(scn, np.array([cop_ref[0], cop_ref[1], 0.0]),
                                   arrs[f'grf_meas_{side}'][t] * bw, _RGBA_ARR_REF[side])

        frame = renderer.render().copy()
        # Gamma correction: the offscreen renderer outputs linear RGB; apply the display gamma (~2.2)
        frame_out = (np.clip(frame.astype(np.float32) / 255.0, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)
        writer.append_data(frame_out)

    writer.close()
    print(f'    wrote {out_path}')


def _split_on_nan(arrs, skip=0):
    """Contiguous non-NaN runs (one per episode segment); `skip` drops the first
    `skip` frames of every run (the post-reset transient, --warmup-s)."""
    ok = ~np.isnan(arrs['time'])
    segs, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if j - i > skip:
                segs.append({k: v[i + skip:j] for k, v in arrs.items()})
            i = j
        else:
            i += 1
    return segs


def _warmup_mask(ok, skip):
    """True where a valid frame is at least `skip` frames after the start of its
    contiguous valid run (each run = one episode segment, starting at a reset)."""
    warm = np.array(ok, dtype=bool)
    if skip <= 0:
        return warm
    run = 0
    for i, v in enumerate(ok):
        run = run + 1 if v else 0
        warm[i] = v and run > skip
    return warm


_WARMUP_S = 0.1        # set from --warmup-s in main()


def compute_metrics(arrs, info, act_qpa, joint_names=None, actuation='pd_fixed',
                    warmup_frames=0, gain_nom=None):
    """Metrics of one clip, as the dict written to one row of metrics.csv.

    arrs, info: output of build_trial_arrs. act_qpa: qpos addresses of the actuated joints.
    warmup_frames: frames dropped after every reset for all fidelity metrics (the survival fields keep every
    frame). gain_nom: (kp_nom, kd_nom, log-range of kp, log-range of kd) for the gain-range columns
    (impedance only)."""
    ok_all = ~np.isnan(arrs['time'])
    warm = _warmup_mask(ok_all, int(warmup_frames))
    ok = ok_all & warm
    bw = info['bw']
    q_sim = arrs['qpos_sim'][ok]
    q_ref = arrs['qpos_ref'][ok]
    ctrl = arrs['ctrl'][ok]
    tau_ref = arrs['tau_ref'][ok]

    fz_sim_both  = np.concatenate([arrs['grf_sim_r'][ok, 2], arrs['grf_sim_l'][ok, 2]])
    fz_meas_both = np.concatenate([arrs['grf_meas_r'][ok, 2], arrs['grf_meas_l'][ok, 2]])
    # Horizontal components: simulation-world x (index 0) is the clip's initial heading (AP) and y (index 1) is
    # lateral (ML): reference_np.root_theta gives θ(0) = 0 and build_trial_arrs maps grf_meas to [fwd, left, up].
    # The grf_ap_col = 0 column of the CSV records this convention.
    fap_sim_both  = np.concatenate([arrs['grf_sim_r'][ok, 0], arrs['grf_sim_l'][ok, 0]])
    fap_meas_both = np.concatenate([arrs['grf_meas_r'][ok, 0], arrs['grf_meas_l'][ok, 0]])
    fml_sim_both  = np.concatenate([arrs['grf_sim_r'][ok, 1], arrs['grf_sim_l'][ok, 1]])
    fml_meas_both = np.concatenate([arrs['grf_meas_r'][ok, 1], arrs['grf_meas_l'][ok, 1]])

    kin_pearson_per = [M.pearson_r(q_sim[:, act_qpa[j]], q_ref[:, act_qpa[j]])
                       for j in range(len(act_qpa))]
    tau_pearson_per = [M.pearson_r(ctrl[:, j], tau_ref[:, j])
                       for j in range(ctrl.shape[1])]

    row = dict(
        frames=int(ok_all.sum()),
        warmup_frames=int(warmup_frames),
        grf_ap_col=0,   # convention marker: fap_* = component 0 (AP), fml_* = component 1 (ML)
        survival_rate=1.0 - info['n_falls'] / max(1, info['n_segments']),
        mean_ep_len_sec=(info['frames_done'] / max(1, info['n_segments'])) * info['dt'],
        survival_sec=float(ok_all.sum() * info['dt']),
        completion_pct=100.0 * info['frames_done'] / max(1, info['frames_ref']),
        n_falls=info['n_falls'],
        kin_rmse_deg=M.kinematics_rmse_deg(q_sim[:, act_qpa], q_ref[:, act_qpa]),
        # nanmean: a joint with a constant reference (e.g. the subtalar joint of Scherpereel2023) has an undefined r
        kin_pearson_r=float(np.nanmean(kin_pearson_per)),
        grf_r=M.pearson_r(fz_sim_both, fz_meas_both),
        fap_pearson_r=M.pearson_r(fap_sim_both, fap_meas_both),
        fml_pearson_r=M.pearson_r(fml_sim_both, fml_meas_both),
        fz_nrmse_pctbw=M.grf_nrmse_pct_bw(fz_sim_both, fz_meas_both),
        residual_pct_bw=M.grf_residual_pct_bw(fz_sim_both, fz_meas_both),
        tau_rmse_nm=float(np.sqrt(np.mean((ctrl - tau_ref) ** 2))),
        tau_rmse_nmkg=float(np.sqrt(np.mean((ctrl - tau_ref) ** 2)) / (bw / 9.81)),
        tau_pearson_r=float(np.mean(tau_pearson_per)),
        tau_residual_nm=float(np.mean(ctrl - tau_ref)),
    )

    row['fz_nrmse_bw'] = row['fz_nrmse_pctbw'] / 100.0

    # Flight frames: both feet under 0.1 BW, counted for the simulation and for the reference. Reference frames
    # without force-plate data are NaN and never count.
    _fzr_s, _fzl_s = arrs['grf_sim_r'][ok, 2],  arrs['grf_sim_l'][ok, 2]
    _fzr_m, _fzl_m = arrs['grf_meas_r'][ok, 2], arrs['grf_meas_l'][ok, 2]
    row['flight_frames_sim'] = int(((_fzr_s < 0.1) & (_fzl_s < 0.1)).sum())
    row['flight_frames_ref'] = int(((_fzr_m < 0.1) & (_fzl_m < 0.1)).sum())

    # Root-anchor residual wrench (only when scored with --set-env root_anchor_w=...): RMS of the anchor force
    # (BW) and of the anchor torque (N·m), i.e. what the legs fail to supply along the reference root motion.
    _ra = arrs.get('root_anchor')
    if _ra is not None and np.isfinite(_ra[ok]).any():
        _ra = _ra[ok]
        row['root_anchor_f_rms_bw']  = float(np.sqrt(np.nanmean(np.sum(_ra[:, :3] ** 2, axis=1))) / bw)
        row['root_anchor_tau_rms_nm'] = float(np.sqrt(np.nanmean(np.sum(_ra[:, 3:] ** 2, axis=1))))

    for col, qidx, scale in _PELVIS_CSV:
        row[col] = float(np.sqrt(np.mean((scale * (q_sim[:, qidx] - q_ref[:, qidx])) ** 2)))

    # Joint velocity RMSE (deg/s): finite differences within each segment, never across the NaN row between
    # two segments.
    _segs = _split_on_nan(arrs, skip=int(warmup_frames))
    _dq_chunks = []
    for _s in _segs:
        _qs = _s['qpos_sim'][:, act_qpa]
        _qr = _s['qpos_ref'][:, act_qpa]
        if len(_qs) < 2:
            continue
        _dq_chunks.append(np.diff(_qs, axis=0) / info['dt'] - np.diff(_qr, axis=0) / info['dt'])
    if _dq_chunks:
        row['vel_rmse_degps'] = float(np.degrees(np.sqrt(np.mean(np.concatenate(_dq_chunks) ** 2))))
    else:
        row['vel_rmse_degps'] = float('nan')

    # Peak vertical GRF per side (grf_sim / grf_meas are already in BW)
    row['peak_fz_bw_r']     = float(np.nanmax(arrs['grf_sim_r'][ok, 2]))  if ok.any() else float('nan')
    row['peak_fz_bw_l']     = float(np.nanmax(arrs['grf_sim_l'][ok, 2]))  if ok.any() else float('nan')
    row['peak_fz_bw']       = (row['peak_fz_bw_r'] + row['peak_fz_bw_l']) / 2
    row['peak_fz_ref_bw_r'] = float(np.nanmax(arrs['grf_meas_r'][ok, 2])) if ok.any() else float('nan')
    row['peak_fz_ref_bw_l'] = float(np.nanmax(arrs['grf_meas_l'][ok, 2])) if ok.any() else float('nan')

    # arrs['ctrl'] is the applied joint torque (N·m) for every actuation mode (env.joint_torque): the torque
    # action space outputs it directly, pd_fixed / impedance compute the PD torque inside the env, and muscle
    # actuation reports the actuator force at the joints. tau_rmse_nm / tau_rmse_nmkg above hold for all modes.

    if joint_names is not None:
        for j, name in enumerate(joint_names):
            qidx = int(act_qpa[j])
            row[f'{name}_kin_rmse_deg'] = float(np.degrees(
                np.sqrt(np.mean((q_sim[:, qidx] - q_ref[:, qidx]) ** 2))))
            row[f'{name}_kin_pearson_r'] = float(kin_pearson_per[j])
            row[f'{name}_tau_rmse_nm'] = float(
                np.sqrt(np.mean((ctrl[:, j] - tau_ref[:, j]) ** 2)))
            row[f'{name}_tau_pearson_r'] = float(tau_pearson_per[j])

    # ── Jerk metrics over the whole clip (differences within segments only) ──
    _dt = info['dt']
    _mass_kg = bw / 9.81
    _grf_jerk_r, _grf_jerk_l = [], []
    _fap_jerk_r, _fap_jerk_l = [], []
    _fml_jerk_r, _fml_jerk_l = [], []
    _tau_jerk = [[] for _ in range(ctrl.shape[1])]
    _kin_jerk  = [[] for _ in range(len(act_qpa))]

    for _s in _segs:
        if len(_s['time']) < 3:
            continue
        _grf_jerk_r.append(np.abs(np.diff(_s['grf_sim_r'][:, 2]) / _dt))
        _grf_jerk_l.append(np.abs(np.diff(_s['grf_sim_l'][:, 2]) / _dt))
        _fap_jerk_r.append(np.abs(np.diff(_s['grf_sim_r'][:, 0]) / _dt))
        _fap_jerk_l.append(np.abs(np.diff(_s['grf_sim_l'][:, 0]) / _dt))
        _fml_jerk_r.append(np.abs(np.diff(_s['grf_sim_r'][:, 1]) / _dt))
        _fml_jerk_l.append(np.abs(np.diff(_s['grf_sim_l'][:, 1]) / _dt))
        for _ji, _qidx in enumerate(act_qpa):
            _q_deg = np.degrees(_s['qpos_sim'][:, int(_qidx)])
            _kin_jerk[_ji].append(np.abs(np.diff(_q_deg, n=2) / _dt ** 2))
        _dtau = np.diff(_s['ctrl'], axis=0) / _dt
        for _j in range(ctrl.shape[1]):
            _tau_jerk[_j].append(np.abs(_dtau[:, _j]))

    if _grf_jerk_r:
        row['grf_jerk_bwps_r'] = float(np.mean(np.concatenate(_grf_jerk_r)))
        row['grf_jerk_bwps_l'] = float(np.mean(np.concatenate(_grf_jerk_l)))
        row['grf_jerk_bwps']   = (row['grf_jerk_bwps_r'] + row['grf_jerk_bwps_l']) / 2
        row['fap_jerk_bwps_r'] = float(np.mean(np.concatenate(_fap_jerk_r)))
        row['fap_jerk_bwps_l'] = float(np.mean(np.concatenate(_fap_jerk_l)))
        row['fap_jerk_bwps']   = (row['fap_jerk_bwps_r'] + row['fap_jerk_bwps_l']) / 2
        row['fml_jerk_bwps_r'] = float(np.mean(np.concatenate(_fml_jerk_r)))
        row['fml_jerk_bwps_l'] = float(np.mean(np.concatenate(_fml_jerk_l)))
        row['fml_jerk_bwps']   = (row['fml_jerk_bwps_r'] + row['fml_jerk_bwps_l']) / 2

    if joint_names is not None:
        _jk_vals, _tj_vals = [], []
        for _j, _name in enumerate(joint_names):
            if _kin_jerk[_j]:
                _v = float(np.mean(np.concatenate(_kin_jerk[_j])))
                row[f'{_name}_kin_jerk_degps2'] = _v
                _jk_vals.append(_v)
            if _tau_jerk[_j]:
                _v = float(np.mean(np.concatenate(_tau_jerk[_j]))) / _mass_kg
                row[f'{_name}_tau_jerk_nmkgps'] = _v
                _tj_vals.append(_v)
        row['kin_jerk_degps2'] = float(np.mean(_jk_vals)) if _jk_vals else float('nan')
        row['tau_jerk_nmkgps'] = float(np.mean(_tj_vals)) if _tj_vals else float('nan')

        # Same metrics restricted to 9 joints (hip flexion / adduction, knee and ankle on both sides, lumbar extension)
        _9J = {'hip_flexion_r', 'hip_adduction_r', 'knee_angle_r', 'ankle_angle_r',
               'hip_flexion_l', 'hip_adduction_l', 'knee_angle_l', 'ankle_angle_l',
               'lumbar_extension'}
        _9j_idxs = [j for j, n in enumerate(joint_names) if n in _9J]
        if _9j_idxs:
            _ctrl_9j = ctrl[:, _9j_idxs]
            _tau_9j  = tau_ref[:, _9j_idxs]
            row['tau_rmse_nmkg_9j']  = float(
                np.sqrt(np.mean((_ctrl_9j - _tau_9j) ** 2)) / (bw / 9.81))
            row['tau_pearson_r_9j']  = float(np.mean(
                [M.pearson_r(_ctrl_9j[:, j], _tau_9j[:, j])
                 for j in range(len(_9j_idxs))]))
            _names_9j = [joint_names[j] for j in _9j_idxs]
            _9j_kj = [row[f'{n}_kin_jerk_degps2'] for n in _names_9j
                      if f'{n}_kin_jerk_degps2' in row]
            _9j_tj = [row[f'{n}_tau_jerk_nmkgps'] for n in _names_9j
                      if f'{n}_tau_jerk_nmkgps' in row]
            row['kin_jerk_degps2_9j'] = float(np.mean(_9j_kj)) if _9j_kj else float('nan')
            row['tau_jerk_nmkgps_9j'] = float(np.mean(_9j_tj)) if _9j_tj else float('nan')

    # Gain-range columns: where the policy sits in its gain range, by gait phase. Log-residual
    # r = log(k / k_nom) / gain_log_scale, clipped to [−1, 1]. Stance = simulated Fz > 0.1 BW on the joint's own
    # foot. hi / lo = within 5 % of the top / bottom of the range. Overall = all leg joints; per group =
    # ankle_angle / knee_angle / hip_flexion (both sides).
    if (actuation == 'impedance' and gain_nom is not None and joint_names is not None
            and arrs.get('kp_gains') is not None and len(arrs['kp_gains']) == len(ok)):
        _kp_nom, _kd_nom, _gls_kp, _gls_kd = gain_nom
        _kpa = arrs['kp_gains'][ok]
        _kda = arrs['kd_gains'][ok]
        with np.errstate(divide='ignore', invalid='ignore'):
            _rk = np.clip(np.log(_kpa / np.asarray(_kp_nom)[None, :]) / float(_gls_kp), -1.0, 1.0)
            _rd = np.clip(np.log(_kda / np.asarray(_kd_nom)[None, :]) / float(_gls_kd), -1.0, 1.0)
        _fzr = arrs['grf_sim_r'][ok, 2] > 0.1
        _fzl = arrs['grf_sim_l'][ok, 2] > 0.1
        _acc = {}
        def _push(key, st, rk, rd):
            d = _acc.setdefault(key, dict(rk_st=[], rk_sw=[], rd_st=[], rd_sw=[]))
            d['rk_st'].append(rk[st]); d['rk_sw'].append(rk[~st])
            d['rd_st'].append(rd[st]); d['rd_sw'].append(rd[~st])
        for j, name in enumerate(joint_names):
            if name.endswith('_r'):
                st = _fzr
            elif name.endswith('_l'):
                st = _fzl
            else:
                continue                                   # lumbar: not a leg joint
            rk, rd = _rk[:, j], _rd[:, j]
            _push('', st, rk, rd)
            for grp in ('ankle_angle', 'knee_angle', 'hip_flexion'):
                if name.startswith(grp):
                    _push(grp + '_', st, rk, rd)
        def _stat(chunks, fn):
            v = np.concatenate(chunks) if chunks else np.zeros(0)
            v = v[np.isfinite(v)]
            return float(fn(v)) if v.size else float('nan')
        for key, d in _acc.items():
            row[f'{key}kp_res_stance']     = _stat(d['rk_st'], np.mean)
            row[f'{key}kp_res_swing']      = _stat(d['rk_sw'], np.mean)
            row[f'{key}kd_res_stance']     = _stat(d['rd_st'], np.mean)
            row[f'{key}kd_res_swing']      = _stat(d['rd_sw'], np.mean)
            row[f'{key}kp_hi_frac_stance'] = _stat(d['rk_st'], lambda v: np.mean(v > 0.95))
            row[f'{key}kp_lo_frac_stance'] = _stat(d['rk_st'], lambda v: np.mean(v < -0.95))
            row[f'{key}kd_hi_frac_swing']  = _stat(d['rd_sw'], lambda v: np.mean(v > 0.95))
            row[f'{key}kd_lo_frac_swing']  = _stat(d['rd_sw'], lambda v: np.mean(v < -0.95))
            row[f'{key}kd_lo_frac_stance'] = _stat(d['rd_st'], lambda v: np.mean(v < -0.95))
            row[f'{key}kp_lo_frac_swing']  = _stat(d['rk_sw'], lambda v: np.mean(v < -0.95))

    # Stance-phase foot slip: horizontal speed of the loaded foot in the world frame (z up, horizontal = xy).
    # Per frame, the smaller of the calcaneus and toes speeds is taken, so that heel rise during push-off does not
    # count as slip: a planted foot has at least one near-stationary contact body. The reference motion itself
    # scores about 0.05-0.1 m/s.
    for side in ('r', 'l'):
        ee = arrs[f'ee_sim_{side}']              # (T, 6): calcn xyz, toes xyz
        v_c = np.diff(ee[:, 0:2], axis=0) / info['dt']
        v_t = np.diff(ee[:, 3:5], axis=0) / info['dt']
        sp = np.minimum(np.linalg.norm(v_c, axis=1), np.linalg.norm(v_t, axis=1))
        loaded = arrs[f'grf_sim_{side}'][1:, 2] > 0.1   # sim Fz, BW units
        valid = loaded & ~np.isnan(sp) & warm[1:]
        row[f'foot_slip_mps_{side}'] = (float(sp[valid].mean())
                                        if valid.any() else float('nan'))

    for side in ('r', 'l'):
        fs = arrs[f'grf_sim_{side}'][ok, 2] * bw
        fm = arrs[f'grf_meas_{side}'][ok, 2] * bw
        cs = arrs[f'cop_sim_{side}'][ok]
        cm = arrs[f'cop_meas_{side}'][ok]
        mask = (M.fz_contact_mask(fm, bw) & (fs > 0)
                & ~np.any(np.isnan(cs), axis=1) & ~np.any(np.isnan(cm), axis=1))
        row[f'fz_nrmse_pctbw_{side}'] = M.grf_nrmse_pct_bw(fs / bw, fm / bw)
        row[f'fz_pearson_{side}'] = M.pearson_r(fs / bw, fm / bw)
        row[f'fz_residual_pctbw_{side}'] = M.grf_residual_pct_bw(fs / bw, fm / bw)
        if mask.any():
            row[f'cop_ap_rmse_mm_{side}'] = float(
                1000 * np.sqrt(np.mean((cs[mask, 0] - cm[mask, 0]) ** 2)))
            row[f'cop_ml_rmse_mm_{side}'] = float(
                1000 * np.sqrt(np.mean((cs[mask, 1] - cm[mask, 1]) ** 2)))
        else:
            row[f'cop_ap_rmse_mm_{side}'] = float('nan')
            row[f'cop_ml_rmse_mm_{side}'] = float('nan')
        row[f'cop_diff_mm_{side}'] = M.cop_diff_mm(cs, cm, mask)
        # Foot-frame CoP error (origin at the calcaneus, AP along the foot, ML positive laterally). The
        # world-frame values above also include root drift and foot placement error.
        cfs = arrs[f'cop_foot_sim_{side}'][ok]
        cfm = arrs[f'cop_foot_meas_{side}'][ok]
        fmask = mask & ~np.any(np.isnan(cfs), axis=1) & ~np.any(np.isnan(cfm), axis=1)
        # Plausibility gate on the measured CoP: the CoP of one foot cannot lie more than 8 cm off the foot.
        # Frames outside this box are plate-crossover or low-load artifacts of the dual-belt treadmills.
        plaus = ((cfm[:, 0] > -0.08) & (cfm[:, 0] < 0.30) & (np.abs(cfm[:, 1]) < 0.08))
        row[f'cop_foot_valid_frac_{side}'] = (float((fmask & plaus).sum() / fmask.sum())
                                             if fmask.any() else float('nan'))
        fmask = fmask & plaus
        if fmask.any():
            row[f'cop_ap_rmse_foot_mm_{side}'] = float(
                1000 * np.sqrt(np.mean((cfs[fmask, 0] - cfm[fmask, 0]) ** 2)))
            row[f'cop_ml_rmse_foot_mm_{side}'] = float(
                1000 * np.sqrt(np.mean((cfs[fmask, 1] - cfm[fmask, 1]) ** 2)))
        else:
            row[f'cop_ap_rmse_foot_mm_{side}'] = float('nan')
            row[f'cop_ml_rmse_foot_mm_{side}'] = float('nan')

        # Shear force RMSE (BW) over the frames with measured contact (fz_contact_mask)
        fz_mask = M.fz_contact_mask(fm, bw)
        for _comp_idx, _comp_key in [(0, 'fap'), (1, 'fml')]:
            _fs_sh = arrs[f'grf_sim_{side}'][ok, _comp_idx]
            _fm_sh = arrs[f'grf_meas_{side}'][ok, _comp_idx]
            if fz_mask.any():
                row[f'{_comp_key}_rmse_bw_{side}'] = float(
                    np.sqrt(np.mean((_fs_sh[fz_mask] - _fm_sh[fz_mask]) ** 2)))
            else:
                row[f'{_comp_key}_rmse_bw_{side}'] = float('nan')

    # Bilateral aggregates (mean of R and L per-side values)
    row['cop_ap_rmse_mm'] = float(np.nanmean([row['cop_ap_rmse_mm_r'], row['cop_ap_rmse_mm_l']]))
    row['cop_ml_rmse_mm'] = float(np.nanmean([row['cop_ml_rmse_mm_r'], row['cop_ml_rmse_mm_l']]))
    row['cop_ap_rmse_foot_mm'] = float(np.nanmean([row['cop_ap_rmse_foot_mm_r'], row['cop_ap_rmse_foot_mm_l']]))
    row['cop_ml_rmse_foot_mm'] = float(np.nanmean([row['cop_ml_rmse_foot_mm_r'], row['cop_ml_rmse_foot_mm_l']]))
    row['fap_rmse_bw']    = (row['fap_rmse_bw_r'] + row['fap_rmse_bw_l']) / 2
    row['fml_rmse_bw']    = (row['fml_rmse_bw_r'] + row['fml_rmse_bw_l']) / 2

    return row


def build_html(run_id, trial_stem, arrs, info, row, joint_names, act_qpa, ckpt,
               actuation='pd_fixed', kp_nom=None, kd_nom=None, html_decim=1):
    """Return the self-contained HTML dashboard of one clip: GRF, CoP, kinematics, joint torques and gains over
    time, simulation against reference, with the key metrics of `row` in a header table."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # Display decimation only: plotly serialization dominates the cost of a dashboard. Metrics are computed
    # upstream on the full-rate arrays, never on these. html_decim = 1 keeps the full time resolution.
    decim = html_decim
    arrs = {k: v[::decim] for k, v in arrs.items()}

    t = arrs['time']
    ncols = 3

    kin_entries = list(_PELVIS_DOFS) + [
        (joint_names[j], int(act_qpa[j]), float(np.degrees(1)))
        for j in range(len(joint_names))]
    nk = len(kin_entries)
    krows = -(-nk // ncols)
    fig_kin = make_subplots(rows=krows, cols=ncols, shared_xaxes=True,
                            subplot_titles=[e[0] for e in kin_entries],
                            vertical_spacing=0.04)
    for j, (name, adr, scale) in enumerate(kin_entries):
        r, c = j // ncols + 1, j % ncols + 1
        fig_kin.add_trace(go.Scatter(
            x=t, y=scale * arrs['qpos_ref'][:, adr], name='ref',
            line=dict(color='#888', dash='dash', width=1.2),
            legendgroup='ref', showlegend=(j == 0)), row=r, col=c)
        fig_kin.add_trace(go.Scatter(
            x=t, y=scale * arrs['qpos_sim'][:, adr], name='sim',
            line=dict(color='#1f77b4', width=1.4),
            legendgroup='sim', showlegend=(j == 0)), row=r, col=c)
    fig_kin.update_layout(height=200 * krows,
                          title='Kinematics: sim vs reference (deg; pelvis translations m)',
                          margin=dict(t=60, b=30))

    nj = len(joint_names)
    trows = -(-nj // ncols)
    fig_tau = make_subplots(rows=trows, cols=ncols, shared_xaxes=True,
                            subplot_titles=joint_names, vertical_spacing=0.05)
    for j in range(nj):
        r, c = j // ncols + 1, j % ncols + 1
        fig_tau.add_trace(go.Scatter(
            x=t, y=arrs['tau_ref'][:, j], name='ID ref',
            line=dict(color='#888', dash='dash', width=1.2),
            legendgroup='id', showlegend=(j == 0)), row=r, col=c)
        fig_tau.add_trace(go.Scatter(
            x=t, y=arrs['ctrl'][:, j], name='policy',
            line=dict(color='#d62728', width=1.2),
            legendgroup='pol', showlegend=(j == 0)), row=r, col=c)
    fig_tau.update_layout(height=220 * trows,
                          title='Joint torque (N·m): policy PD output vs inverse dynamics',
                          margin=dict(t=60, b=30))

    comp = (('vertical', 2), ('AP', 0), ('ML', 1))
    fig_grf = make_subplots(
        rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=[f'{n} — {s}' for n, _ in comp for s in ('right', 'left')])
    for rr, (cname, ax) in enumerate(comp, start=1):
        for cc, side, meas_c, sim_c in ((1, 'r', '#d62728', '#ff7f0e'),
                                        (2, 'l', '#1f77b4', '#17becf')):
            fig_grf.add_trace(go.Scatter(
                x=t, y=arrs[f'grf_meas_{side}'][:, ax], name='measured',
                line=dict(color=meas_c, width=1.4),
                legendgroup=f'm{side}', showlegend=(rr == 1)), row=rr, col=cc)
            fig_grf.add_trace(go.Scatter(
                x=t, y=arrs[f'grf_sim_{side}'][:, ax], name='sim',
                line=dict(color=sim_c, width=1.4, dash='dot'),
                legendgroup=f's{side}', showlegend=(rr == 1)), row=rr, col=cc)
    fig_grf.update_layout(height=760, title='GRF tracking (BW)', margin=dict(t=60, b=30))

    fig_cop = make_subplots(rows=2, cols=2, shared_xaxes=True,
                            subplot_titles=('CoP AP — right', 'CoP AP — left',
                                            'CoP ML — right', 'CoP ML — left'))
    for col, side in ((1, 'r'), (2, 'l')):
        for rr, ax in ((1, 0), (2, 1)):
            fig_cop.add_trace(go.Scatter(
                x=t, y=arrs[f'cop_meas_{side}'][:, ax], name='measured',
                line=dict(color='#888', width=1.4),
                legendgroup='cm', showlegend=(col == 1 and rr == 1)), row=rr, col=col)
            fig_cop.add_trace(go.Scatter(
                x=t, y=arrs[f'cop_sim_{side}'][:, ax], name='sim',
                line=dict(color='#2ca02c', width=1.4, dash='dot'),
                legendgroup='cs', showlegend=(col == 1 and rr == 1)), row=rr, col=col)
    fig_cop.update_layout(height=520, title='CoP tracking (m, world frame)',
                          margin=dict(t=60, b=30))

    key_metrics = [
        ('survival (s)', f"{row['survival_sec']:.2f}s ({row['n_falls']} falls)"),
        ('kin RMSE (deg)', f"{row['kin_rmse_deg']:.2f}"),
        ('kin Pearson r', f"{row['kin_pearson_r']:.3f}"),
        ('GRF Pearson r', f"{row['grf_r']:.3f}"),
        ('GRF nRMSE (%BW)', f"{row['fz_nrmse_pctbw']:.1f}"),
        ('GRF residual (%BW)', f"{row['residual_pct_bw']:+.1f}"),
        ('τ RMSE vs ID (N·m/kg)', f"{row['tau_rmse_nmkg']:.2f}"),
        ('τ Pearson r', f"{row['tau_pearson_r']:.3f}"),
        ('CoP diff R/L (mm)',
         f"{row['cop_diff_mm_r']:.0f} / {row['cop_diff_mm_l']:.0f}"),
        ('foot slip R/L (m/s)',
         f"{row['foot_slip_mps_r']:.2f} / {row['foot_slip_mps_l']:.2f}"),
    ]
    cells = ''.join(f'<td><div class="k">{k}</div><div class="v">{v}</div></td>'
                    for k, v in key_metrics)
    # ── Gain schedule (kp / kd over time) ──
    # Key joints: ankle, knee and hip flexion on both sides (the most contact-relevant ones).
    _KEY_JOINTS = ('ankle_angle_r', 'knee_angle_r', 'hip_flexion_r',
                   'ankle_angle_l', 'knee_angle_l', 'hip_flexion_l')
    key_idxs = [(j, name) for j, name in enumerate(joint_names)
                if name in _KEY_JOINTS]
    if not key_idxs:  # fallback: first 6 joints
        key_idxs = list(enumerate(joint_names))[:6]

    kp_arr = arrs.get('kp_gains')   # (T, nu) or None
    kd_arr = arrs.get('kd_gains')

    if kp_arr is not None and len(kp_arr) > 0 and not np.all(np.isnan(kp_arr)):
        nk = len(key_idxs)
        fig_gains = make_subplots(
            rows=2, cols=nk, shared_xaxes=True, vertical_spacing=0.08,
            subplot_titles=[f'kp — {nm}' for _, nm in key_idxs] +
                           [f'kd — {nm}' for _, nm in key_idxs])
        # Simulated vertical GRF of each foot, for the stance shading (Fz > 0.1 BW)
        fz_r = arrs['grf_sim_r'][:, 2]
        fz_l = arrs['grf_sim_l'][:, 2]
        for jj, (ji, jname) in enumerate(key_idxs, start=1):
            for row_fig, (arr2d, nom, ytitle) in enumerate(
                    [(kp_arr, kp_nom, 'kp (N·m/rad)'),
                     (kd_arr, kd_nom, 'kd (N·m·s/rad)')], start=1):
                col_vals = arr2d[:, ji] if arr2d is not None else np.full(len(t), np.nan)
                color = '#e377c2' if actuation == 'impedance' else '#7f7f7f'
                fig_gains.add_trace(go.Scatter(
                    x=t, y=col_vals, name=jname,
                    line=dict(color=color, width=1.4),
                    legendgroup=jname, showlegend=(row_fig == 1)),
                    row=row_fig, col=jj)
                if nom is not None:
                    fig_gains.add_trace(go.Scatter(
                        x=t, y=np.full(len(t), nom[ji]), name='nominal',
                        line=dict(color='#aaa', dash='dash', width=1.0),
                        legendgroup='nom', showlegend=(row_fig == 1 and jj == 1)),
                        row=row_fig, col=jj)
                # stance shading (right foot for r-joints, left for l-joints)
                fz_side = fz_l if 'l' in jname.split('_')[-1] else fz_r
                in_stance = fz_side > 0.1
                ymin = float(np.nanmin(col_vals)) * 0.95
                ymax = float(np.nanmax(col_vals)) * 1.05
                shade_segs, start = [], None
                for k, v in enumerate(in_stance):
                    if v and start is None:
                        start = k
                    elif not v and start is not None:
                        shade_segs.append((start, k - 1)); start = None
                if start is not None:
                    shade_segs.append((start, len(in_stance) - 1))
                for s0, s1 in shade_segs:
                    fig_gains.add_vrect(
                        x0=float(t[s0]) if not np.isnan(t[s0]) else 0,
                        x1=float(t[s1]) if not np.isnan(t[s1]) else 0,
                        fillcolor='rgba(255,200,100,0.18)', line_width=0,
                        row=row_fig, col=jj)
        fig_gains.update_layout(
            height=520,
            title=f'Gain schedule — {"learned (shading=stance)" if actuation == "impedance" else "nominal (fixed)"}',
            margin=dict(t=60, b=30))
    else:
        fig_gains = None

    figs_html = []
    figs_to_render = [fig_grf, fig_cop, fig_kin, fig_tau]
    if fig_gains is not None:
        figs_to_render.append(fig_gains)
    for i, fig in enumerate(figs_to_render):
        figs_html.append(fig.to_html(full_html=False, include_plotlyjs=(i == 0)))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>{run_id} — {trial_stem}</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 24px; }}
 h1 {{ font-size: 1.2em; }} .sub {{ color: #666; margin-bottom: 16px; }}
 table.m {{ border-collapse: collapse; margin-bottom: 24px; }}
 table.m td {{ border: 1px solid #ddd; padding: 8px 14px; text-align: center; }}
 .k {{ font-size: 0.75em; color: #666; }} .v {{ font-size: 1.1em; font-weight: 600; }}
</style></head><body>
<h1>{run_id} — {trial_stem}</h1>
<div class="sub">activity: {info['activity']} · ckpt: {ckpt} · backend: mujoco_warp ·
 {info['n_segments']} segments · {row['frames']} frames · BW {info['bw']:.0f} N</div>
<table class="m"><tr>{cells}</tr></table>
{''.join(figs_html)}
</body></html>"""


def validate_run(run: str, args, cache: dict):
    """Evaluate one run on all its evaluation sets.

    `cache` shares the subject model, the reference and the clip data across the runs of one invocation that
    have the same (foot model, contact material, subject, contact time constant, MTP stiffness, clips). The
    environment itself is rebuilt per run, because observation and action sizes depend on the config."""
    run_dir = resolve_run(run)
    with open(os.path.join(run_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    cfg = manifest['cfg']
    if getattr(args, 'set_env', None):
        # Scoring-time env overrides (e.g. --set-env fall_ref_frac=0.7 to score a checkpoint under another
        # termination rule). Pair them with --eval-prefix so that the output directories stay apart.
        import yaml as _yaml
        _ov = {}
        for kv in args.set_env:
            k, v = kv.split('=', 1)
            _ov[k] = _yaml.safe_load(v)
        cfg = dict(cfg, env={**cfg['env'], **_ov})
        print(f'  env overrides at scoring time: {_ov}')
    if getattr(args, 'model_variant', None):
        # Score the policy on a model variant, e.g. a robot embodiment built with the human joint layout
        # (xml_train/<fm_id>_<variant>/). Its meta.json may carry the robot's torque limits (keyed by joint
        # family), which then replace the human ctrl_limit.
        import model_utils as _mu
        _meta_p = _mu.xml_train_dir(cfg['fm_id'], args.model_variant) / 'meta.json'
        _meta = json.load(open(_meta_p)) if _meta_p.exists() else {}
        cfg = dict(cfg, model_variant=args.model_variant)
        if _meta.get('torque_limits'):
            cfg = dict(cfg, env={**cfg['env'], 'ctrl_limit': dict(_meta['torque_limits'])})
        print(f'  model variant: {args.model_variant} (ctrl_limit {"from its meta.json" if _meta.get("torque_limits") else "unchanged"})')
    run_id = manifest['run_id']
    # A manifest without the ctrl_semantics marker comes from an older control law (GRF gate on the mean of
    # both feet, gains not scaled by inertia). This code applies a per-leg gate and scales kp / kd by M_jj
    # ratios, so the scores of such a run do not reflect its trained policy. Warn rather than refuse.
    if (not manifest.get('ctrl_semantics')
            and (cfg['env'].get('grf_gate_kp')
                 or cfg['env'].get('inertia_scale_gains'))):
        print('!' * 78)
        print(f'!! {run_id}: the manifest has no ctrl_semantics marker (older control law).')
        print('!! Re-validation applies a per-leg gate and linear M_jj gain')
        print('!! scaling this policy never trained under — results are NOT')
        print('!! comparable to its original eval outputs. Prefer the eval dirs')
        print('!! produced at training time, or retrain.')
        print('!' * 78)
    ckpt_path = os.path.join(run_dir, 'checkpoints', args.ckpt + '.pt')
    if not os.path.exists(ckpt_path):
        # fall back to the name without the .pt extension
        ckpt_path = os.path.join(run_dir, 'checkpoints', args.ckpt)
    if not os.path.exists(ckpt_path):
        sys.exit(f'checkpoint not found: {ckpt_path}')

    # Evaluation protocol. Runs trained on a split: the split named in the manifest defines the evaluation sets
    # (cfg['subject'] is always present through _base.yaml and is not the evaluation subject of such a run).
    # Runs trained without a split: see _legacy_entry.
    split = load_split(cfg.get('split')) if cfg.get('split') else None
    if split:
        training_subjects = list(split['subjects'])
        if args.trials:
            subj = (args.subject or [training_subjects[0]])[0]
            entries = [dict(subject=subj, trials=list(args.trials),
                            name=args.eval_prefix + subj.replace('/', '_'), mode='trials')]
        else:
            entries = split_eval_protocol(split, cfg['activities'],
                                          subjects=args.subject,
                                          in_dist=args.in_dist,
                                          max_trials=args.max_trials)
        if getattr(args, 'eval_prefix', 'eval_') != 'eval_':
            # --eval-prefix: split_eval_protocol names its sets eval_<Dataset>_<subject>. Rename them here so
            # that scoring-time variants (--set-env) never overwrite eval_*/.
            for _e in entries:
                if _e['name'].startswith('eval_'):
                    _e['name'] = args.eval_prefix + _e['name'][len('eval_'):]
        print(f'{run_id}: split "{cfg["split"]}" → {len(entries)} eval set(s): '
              + ', '.join(f'{e["subject"]} [{e["mode"]}, {len(e["trials"])} clips]'
                          for e in entries))
    else:
        training_subjects = [cfg['subject']] + (cfg.get('extra_subjects') or [])
        entries = [_legacy_entry(cfg, run_id, args)]
    _plan_media(entries, args)
    if not args.no_video:
        # Pre-flight check: every video needs xml_simplified/<Dataset>/<subject>.xml. Stop before any rollout
        # when one is missing.
        missing = sorted({_vis_xml_path(e['subject']) for e in entries
                          if e.get('video_trials')
                          and not os.path.exists(_vis_xml_path(e['subject']))})
        if missing:
            sys.exit(f'{run_id}: {len(missing)} visual model(s) missing under '
                     f'{paths.XML_SIMPLIFIED} — sync xml_simplified or pass '
                     f'--no-video:\n  ' + '\n  '.join(missing))
    for e in entries:
        _validate_entry(run_dir, manifest, cfg, run_id, ckpt_path, e,
                        training_subjects, args, cache)


def _vis_xml_path(subject: str) -> str:
    """Path of the visual model (xml_simplified) of 'Dataset/subject'."""
    ds, sj = subject.split('/', 1)
    return str(paths.XML_SIMPLIFIED / ds / (sj + '.xml'))


def _spread(seq, k):
    """k items evenly spaced over seq (all of them when k >= len or k == 0)."""
    if k <= 0 or k >= len(seq):
        return list(seq)
    return [seq[i] for i in np.linspace(0, len(seq) - 1, k).round().astype(int)]


_activity_cache = {}

def _trial_activity(h5_path):
    """Activity label of a clip (the activity_main attribute of its h5 file; cached)."""
    if h5_path not in _activity_cache:
        with h5py.File(h5_path, 'r') as f:
            _activity_cache[h5_path] = str(f.attrs.get('activity_main', 'other'))
    return _activity_cache[h5_path]


def _cover_activities(trials, already_covered, prefer=()):
    """One clip per activity present in `trials` but absent from `already_covered` (h5 paths). For each such
    activity the earliest clip in `prefer` wins (a video can then reuse a clip that already has a dashboard),
    else the earliest in `trials`."""
    seen_acts = {_trial_activity(h) for h in already_covered}
    prefer = set(prefer)
    extra = []
    for h in [h for h in trials if h in prefer] + list(trials):
        act = _trial_activity(h)
        if act not in seen_acts:
            extra.append(h)
            seen_acts.add(act)
    return extra


def _plan_media(entries, args):
    """Decide which clips get an HTML dashboard and which get a video. Sets entry['html_trials'] and
    entry['video_trials'] (sets of h5 paths).

    Per evaluation set (held-out subject, in-distribution, ad-hoc, run without a split): --max-html clips evenly
    spaced over its clip list, plus a video of its first clip. One more dashboard and video are then added for
    each activity not yet covered within that evaluation set.

    The held-out clips of a seen split ('holdout' entries, one per training subject) are budgeted per dataset
    instead, to keep the output small with many training subjects: --max-html clips spread over different
    subjects (evenly spaced over the subjects of the dataset, the clip evenly spaced within each subject so that
    trial types vary) and one video per dataset (the first dashboard pick, so the video clip has a dashboard
    too). The activity coverage applies at the dataset level as well.
    """
    k = int(args.max_html or 0)
    by_ds = {}
    for e in entries:
        if e['mode'] == 'holdout':
            by_ds.setdefault(e['subject'].split('/', 1)[0], []).append(e)
        else:
            e['html_trials'] = set(_spread(e['trials'], k))
            e['video_trials'] = {e['trials'][0]}
            # Guarantee one HTML and one video per activity in this evaluation set, each checked against its own
            # picks: an activity that already has a dashboard still needs its own video.
            e['html_trials'].update(_cover_activities(e['trials'], e['html_trials']))
            vid = _cover_activities(e['trials'], e['video_trials'], prefer=e['html_trials'])
            e['video_trials'].update(vid)
            e['html_trials'].update(vid)              # every video clip has a dashboard
    for ds, es in by_ds.items():
        for e in es:
            e['html_trials'], e['video_trials'] = set(), set()
        if k <= 0:                                   # unlimited HTML
            for e in es:
                e['html_trials'] = set(e['trials'])
            picks = [(es[0], es[0]['trials'][0])]
        elif len(es) >= k:                           # k distinct subjects
            picks = []
            for j, e in enumerate(_spread(es, k)):
                pos = j / max(k - 1, 1)              # walk the clip list too
                picks.append((e, e['trials'][int(round(pos * (len(e['trials']) - 1)))]))
        else:                                        # fewer subjects than k
            picks = []
            for i, e in enumerate(es):
                n_i = k // len(es) + (1 if i < k % len(es) else 0)
                picks += [(e, h) for h in _spread(e['trials'], n_i)]
        for e, h in picks:
            e['html_trials'].add(h)
        picks[0][0]['video_trials'].add(picks[0][1])
        # Guarantee one HTML and one video per activity across this dataset (each checked against its own
        # picks, as in the per-set branch above)
        all_ds_trials = [h for e in es for h in e['trials']]
        all_html  = {h for e in es for h in e['html_trials']}
        all_video = {h for e in es for h in e['video_trials']}
        html_x = _cover_activities(all_ds_trials, all_html)
        vid_x  = _cover_activities(all_ds_trials, all_video, prefer=all_html | set(html_x))
        for h in html_x + vid_x:
            for e2 in es:
                if h in e2['trials']:
                    e2['html_trials'].add(h)
                    if h in vid_x:
                        e2['video_trials'].add(h)
                    break
        vids = [(e, h) for e in es for h in sorted(e['video_trials'])]
        print(f'  media plan {ds} [holdout, {len(es)} subjects]: '
              + ', '.join(f'{e["subject"].split("/", 1)[1]}/'
                          f'{os.path.splitext(os.path.basename(h))[0]}'
                          for e, h in picks)
              + ' | video ' + ', '.join(
                    f'{e["subject"].split("/", 1)[1]}/'
                    f'{os.path.splitext(os.path.basename(h))[0]} ({_trial_activity(h)})'
                    for e, h in vids))


def _legacy_entry(cfg, run_id, args):
    """Evaluation set of a run trained without a split (subject / extra_subjects / holdout_stems configs).

    --trials is used as given. --subject X selects all clips of X. Otherwise the held-out clips of the primary
    subject (file names matching holdout_stems, 5 by default) or, without a holdout, one clip per activity of
    the primary subject. --max-trials changes the number of clips."""
    if args.subject and len(args.subject) > 1:
        sys.exit('legacy (non-split) runs take a single --subject')
    override = args.subject[0] if args.subject else None
    subject = override or cfg['subject']
    trials = args.trials
    if not trials and override:
        # Cross-subject evaluation: every clip of the override subject is scored
        from reference_np import trials_for_subject
        trials = trials_for_subject(subject, tuple(cfg['activities']))
        if args.max_trials is not None:
            trials = trials[:args.max_trials]
        print(f'cross-subject eval on {subject}: {len(trials)} clips')
    holdout = cfg.get('holdout_stems') or []
    if not trials and holdout:
        # Evaluate on the held-out clips, which the run never trained on
        from reference_np import trials_for_subject
        all_trials = trials_for_subject(cfg['subject'], tuple(cfg['activities']))
        held = [h for h in all_trials
                if any(s in os.path.basename(h) for s in holdout)]
        trials = held[:(args.max_trials if args.max_trials is not None else 5)]
        print(f'holdout eval: {len(held)} held-out clips, validating up to {len(trials)}')
    if not trials:
        from reference_np import trials_for_subject
        all_trials = trials_for_subject(cfg['subject'], tuple(cfg['activities']))
        by_act = {}
        for h5_path in all_trials:
            with h5py.File(h5_path, 'r') as f:
                act = str(f.attrs.get('activity_main', 'other'))
            by_act.setdefault(act, []).append(h5_path)
        trials = [by_act[a][i]
                  for i in range(max(len(v) for v in by_act.values()))
                  for a in sorted(by_act) if i < len(by_act[a])]
        trials = trials[:(args.max_trials if args.max_trials is not None
                          else len(by_act))]
    # A cross-subject evaluation gets its own directory, so that it never overwrites the metrics.csv of the
    # primary holdout in eval/
    name = ('eval_' + subject.split('/', 1)[1]) if override else 'eval'
    return dict(subject=subject, trials=list(trials), name=name,
                mode='cross-subject' if override else 'primary')


def _validate_entry(run_dir, manifest, cfg, run_id, ckpt_path, entry,
                    training_subjects, args, cache):
    """Roll out one run on one evaluation set (a subject and its clip list) and write
    run_dir/<entry name>/{metrics.csv, *.html, *.mp4}."""
    subject, trials, eval_name = entry['subject'], entry['trials'], entry['name']
    if args.ckpt != 'final':
        # an intermediate checkpoint gets its own directory, so the results of the final one stay intact
        eval_name = f'{eval_name}_ckpt{args.ckpt}'
    cfg = dict(cfg, env=dict(cfg['env']))      # per-entry copy (alpha_j patch below)
    xml_vis_path = _vis_xml_path(subject)
    print(f'{run_id}: {subject} [{entry["mode"]}] {len(trials)} trial(s), '
          f'ckpt={args.ckpt} → {eval_name}/')
    eval_dir = os.path.join(run_dir, eval_name)
    os.makedirs(eval_dir, exist_ok=True)

    # Model, reference and clip data are shared across runs with the same physics and data signature. The
    # contact time constant and the MTP stiffness modify the model, so they are part of the key.
    tc = cfg['env'].get('solref_tc')
    mtp_k = cfg['env'].get('mtp_stiffness')
    key = (cfg['fm_id'], cfg['material_run'], subject,
           float(tc) if tc is not None else None,
           float(mtp_k) if mtp_k is not None else None, tuple(trials))
    if key not in cache:
        lm = load_canonical(cfg['fm_id'], cfg['material_run'], variant=cfg.get('model_variant'))
        idx = subject_idx_from_key(lm, subject)
        mj_model = make_subject_model(lm, idx)
        if tc is not None:
            # contact time constant of the foot spheres: must match the training physics (see train.py)
            mj_model.geom_solref[lm.sphere_gids, 0] = float(tc)
            print(f'solref_tc override: {float(tc)}')
        if mtp_k is not None:
            set_mtp_passive(mj_model, mtp_k, cfg['env'].get('mtp_damping'))
            print(f'mtp_stiffness override: {float(mtp_k)}')
        from reference_np import load_reference
        ref, bw = load_reference(mj_model, list(trials), min_seg_len=MIN_SEG_LEN,
                                  fm_id=cfg['fm_id'])
        cache[key] = dict(mj_model=mj_model, ref=ref, bw=bw, trial_datas=None)
    c = cache[key]
    mj_model, ref, bw = c['mj_model'], c['ref'], c['bw']

    # One world per (clip, segment) episode: all clips are rolled out in batch, in waves of 16 worlds. The
    # environment is built per run (observation and action spaces differ), with auto-reset off so that the
    # final step of each episode stays readable (see auto_reset in env.py).
    # Training subject under calibrate_action_scale: reuse its training action scale alpha_j from the manifest
    # instead of recalibrating on the evaluation clips, so that training and evaluation use the same scale. A
    # subject the run never trained on is calibrated on its own clips, as is any subject when the manifest
    # carries no alpha_j.
    if (subject in training_subjects
            and bool(cfg['env'].get('calibrate_action_scale', False))
            and manifest.get('alpha_j', {}).get(subject)):
        cfg['env'] = dict(cfg['env'],
                          calibrate_action_scale=False,
                          action_scale_per_joint=manifest['alpha_j'][subject])
        print('alpha_j: reusing training calibration from manifest')

    # Anchor of inertia_scale_gains. Runs trained with the constant env.inertia_ref need nothing. Without it
    # the gains are anchored at the body of the first training subject, so evaluating any other body rebuilds
    # that model as the gain reference.
    gain_ref_model = None
    if (bool(cfg['env'].get('inertia_scale_gains', False))
            and cfg['env'].get('inertia_ref') is None
            and subject != training_subjects[0]):
        _lm_ref = load_canonical(cfg['fm_id'], cfg['material_run'], variant=cfg.get('model_variant'))
        gain_ref_model = make_subject_model(
            _lm_ref, subject_idx_from_key(_lm_ref, training_subjects[0]))
        print(f'gain reference: {training_subjects[0]} (legacy training primary)')
    env = build_env(cfg, mj_model, ref, bw, device=args.device, nworld=16,
                    gain_ref_model=gain_ref_model)
    env.auto_reset = False
    trial_datas = []
    episodes = []
    base = 0
    for h5 in trials:
        if c['trial_datas'] is None:
            td = read_trial_data(mj_model, env, h5)
        else:
            td = c['trial_datas'][len(trial_datas)]
        off = base
        for seg in td['segs']:
            episodes.append(dict(seg=seg, ref_start=off))
            off += len(seg)
        base += td['ref_frames_total']
        trial_datas.append(td)
    if c['trial_datas'] is None:
        c['trial_datas'] = trial_datas

    if getattr(args, 'zero_policy', False):
        # no checkpoint: zero actions through the environment of the manifest (plus --set-env overrides)
        policy, obs_norm = _ZeroPolicy(env.action_size, args.device), _IdentityNorm()
        print(f'[zero-policy] actions = 0: nominal gains, setpoint = reference, '
              f'ff_tau_scale={getattr(env, "ff_tau_scale", 0.0)}, '
              f'damp_ref_vel={getattr(env, "damp_ref_vel", False)} (checkpoint not loaded)')
    elif manifest.get('balance_hidden'):
        policy, obs_norm = _load_hybrid_policy(cfg, manifest, ckpt_path, env, args.device)
        print(f'[hybrid] δq net {manifest["balance_hidden"]} ({manifest.get("balance_params")} params) '
              f'+ frozen gain table {manifest["schedule_path"]}')
    else:
        policy, obs_norm = load_policy_from_ckpt(
            cfg, manifest['observation_size'], manifest['action_size'],
            ckpt_path, device=args.device)
        if getattr(args, 'gain_override', None):
            policy = _GainOverridePolicy(policy, env, args.gain_override,
                                         cfg.get('activities', ['walk'])[0], args.device)
            print(f'[gain-override] {args.gain_override}: checkpoint δq, gains from '
                  f'{"nominal (a_kp = a_kd = 0)" if policy.sched is None else "frozen schedule"}')

    joint_names = [
        mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
                          ).removesuffix('_motor')
        for i in range(mj_model.nu)]
    act_qpa = env.act_qpa
    if getattr(env, '_muscle', False):
        # muscle actuation: 83 actuators, but the per-joint columns are the 15 joints of the other action
        # spaces (env.act_qpa)
        joint_names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT,
                                         int(np.flatnonzero(mj_model.jnt_qposadr == int(a))[0]))
                       for a in act_qpa]

    print(f'batched rollout: {len(episodes)} episodes across {env.nworld} worlds')
    ep_results = rollout_batched(env, policy, obs_norm, episodes)

    all_clip_rows = []
    ep_i = 0

    # Which clips get an HTML dashboard and which a video is decided up front by _plan_media (per evaluation
    # set, or per dataset for the held-out clips of a seen split).
    html_trials = entry['html_trials']
    video_trials = entry['video_trials']

    for h5, td in zip(trials, trial_datas):
        stem = os.path.splitext(os.path.basename(h5))[0]
        n_eps = len(td['segs'])
        arrs, info = build_trial_arrs(env, td, ep_results[ep_i:ep_i + n_eps])
        ep_i += n_eps
        if args.dump_traj:
            _td = os.path.join(eval_dir, 'traj')
            os.makedirs(_td, exist_ok=True)
            np.savez_compressed(os.path.join(_td, f'{stem}.npz'), **arrs,
                                seg_survived=np.array(info['seg_survived']),
                                activity=info['activity'], dt=info['dt'], bw=info['bw'])

        trial_info = dict(info, frames_done=info['frames_done'],
                          frames_ref=info['frames_ref'], n_falls=info['n_falls'])
        _act = cfg['env'].get('actuation', 'pd_fixed')
        _gain_nom = None
        if _act == 'impedance':
            _gls_kp = float(getattr(env, 'gain_log_scale', 1.0))
            _gk = getattr(env, 'gain_log_scale_kd', None)
            _gain_nom = (env.kp_t.cpu().numpy(), env.kd_t.cpu().numpy(),
                         _gls_kp, _gls_kp if _gk is None else float(_gk))
        trial_row = compute_metrics(arrs, trial_info, act_qpa, joint_names, actuation=_act,
                                    warmup_frames=int(round(_WARMUP_S / info['dt'])),
                                    gain_nom=_gain_nom)
        trial_row = {'trial': stem, 'segment': 'ALL', 'activity': info['activity'],
                     'survived': info['n_falls'] == 0, **trial_row}

        # One row per clip (metrics over the whole clip; falls are counted in n_falls / completion_pct instead
        # of splitting the clip into segment rows). MEAN / STD aggregate over clips.
        all_clip_rows.append(trial_row)

        print(f'    completion {trial_row["completion_pct"]:.0f}%  '
              f'kin {trial_row["kin_rmse_deg"]:.2f}°  '
              f'r {trial_row["grf_r"]:.3f}  '
              f'nRMSE {trial_row["fz_nrmse_pctbw"]:.1f}%BW')

        # HTML dashboards dominate the run time on large clip sets (several MB of plotly page per clip) and
        # are capped by --max-html (see _plan_media). Metrics are always computed for every clip.
        if not args.no_html and h5 in html_trials:
            html = build_html(run_id, stem, arrs, info, trial_row, joint_names,
                              act_qpa, args.ckpt,
                              actuation=cfg['env'].get('actuation', 'pd_fixed'),
                              kp_nom=env.kp_t.cpu().numpy(),
                              kd_nom=env.kd_t.cpu().numpy(),
                              html_decim=args.html_decim)
            out_html = os.path.join(eval_dir, f'{stem}.html')
            with open(out_html, 'w') as f:
                f.write(html)
            print(f'    wrote {out_html}')

        if not args.no_video and h5 in video_trials:
            render_policy_video(mj_model, arrs, info, eval_dir, stem, args.ckpt, xml_vis_path)

    if not all_clip_rows:
        return

    numeric_cols = [k for k, v in all_clip_rows[0].items()
                    if isinstance(v, (int, float, bool)) and k not in ('segment',)]
    vals = {c: np.array([r.get(c, float('nan')) for r in all_clip_rows], dtype=float)
            for c in numeric_cols}
    mean_row = {'trial': 'MEAN', 'segment': '', 'activity': '',
                'survived': '', **{c: float(np.nanmean(vals[c])) for c in numeric_cols}}
    std_row  = {'trial': 'STD',  'segment': '', 'activity': '',
                'survived': '', **{c: float(np.nanstd(vals[c]))  for c in numeric_cols}}

    # CONFIG row: static per-joint kp_nom, kd_nom and action scale (set when the env is built, constant during
    # training). In a multi-subject env action_scale_t is (nworld, nu): take world 0, since all worlds of this
    # evaluation set carry the same subject.
    _as = env.action_scale_t.cpu().numpy()
    _as_row = _as[0] if _as.ndim == 2 else _as          # (nu,)
    if getattr(env, '_muscle', False):                   # muscle actuation: the action scale is per actuator
        _as_row = np.full(len(joint_names), np.nan)
    _kp_row = env.kp_t.cpu().numpy()                     # (nu,)
    _kd_row = env.kd_t.cpu().numpy()                     # (nu,)
    config_cols = (
        {f'{n}_kp_nom': float(_kp_row[j])     for j, n in enumerate(joint_names)} |
        {f'{n}_kd_nom': float(_kd_row[j])     for j, n in enumerate(joint_names)} |
        {f'{n}_alpha':  float(_as_row[j])     for j, n in enumerate(joint_names)}
    )
    config_row = {'trial': 'CONFIG', 'segment': '', 'activity': '', 'survived': '',
                  **config_cols}

    fieldnames = list(all_clip_rows[0].keys()) + list(config_cols.keys())
    csv_path = os.path.join(eval_dir, 'metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(all_clip_rows)
        w.writerow(mean_row)
        w.writerow(std_row)
        w.writerow(config_row)
    print(f'Wrote {csv_path}  ({len(all_clip_rows)} segments + MEAN + STD + CONFIG)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None, help='run directory, or run id under $IMPEDANCEMIMIC_SCRATCH/runs/*/')
    ap.add_argument('--runs', nargs='*', default=None,
                    help='several run directories scored in one process with a shared model / reference cache')
    ap.add_argument('--trials', nargs='*', default=None, help='clips to score (h5 paths)')
    ap.add_argument('--subject', action='append', default=None,
                    help="override the evaluation set with 'Dataset/subject' (repeatable). Runs trained on a "
                         'split: a training subject resolves to its held-out clips, any other subject to all '
                         'its clips; the default is the whole evaluation set of the split. Runs trained '
                         'without a split: all clips of that subject, written to eval_<subject>/')
    ap.add_argument('--in-dist', action='store_true',
                    help='with --subject, for runs trained on a split: score a training subject on all its '
                         'training clips, written to eval_<Dataset>_<subject>_train/')
    ap.add_argument('--ckpt', default='final')
    ap.add_argument('--max-trials', type=int, default=None)
    ap.add_argument('--no-html', action='store_true')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--video-spheres', action='store_true',
                    help='draw the Falisse contact spheres on the simulated feet in videos (diagnostic; default off)')
    ap.add_argument('--dump-traj', action='store_true',
                    help='write the per-frame arrays of every clip (simulated and reference qpos, feet, GRF, CoP, '
                         'gains; NaN rows separate segments) to <eval_dir>/traj/<clip>.npz')
    ap.add_argument('--max-html', type=int, default=5,
                    help='cap on HTML dashboards per evaluation set (per dataset for the held-out clips of a '
                         'seen split), evenly spaced over the clip list; metrics always cover all clips; '
                         '0 = unlimited')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--set-env', action='append', default=[], metavar='KEY=VAL',
                    help='override keys of cfg.env at scoring time (repeatable; the value is parsed as YAML)')
    ap.add_argument('--model-variant', default=None, metavar='NAME',
                    help='evaluate on the model variant xml_train/<fm_id>_<NAME> (e.g. a robot embodiment), with '
                         'its torque limits')
    ap.add_argument('--eval-prefix', default='eval_',
                    help='prefix of the evaluation directories of runs trained on a split (default eval_); use '
                         'another prefix with --set-env so that the results stay apart')
    ap.add_argument('--zero-policy', action='store_true',
                    help='score zero actions (nominal gains, setpoint = reference, no checkpoint) through the '
                         'environment of the run manifest: the open-loop PD replay of the reference, with '
                         'feedforward when --set-env ff_tau_scale=... is given; pair with --eval-prefix')
    ap.add_argument('--gain-override', default=None, metavar='SPEC',
                    help="score the checkpoint's own δq with its gain outputs replaced: "
                         "'nominal' (a_kp = a_kd = 0) or 'schedule:<npz of baselines/gain_schedule>' "
                         "(frozen phase-indexed kp / kd table); pair with --eval-prefix")
    ap.add_argument('--warmup-s', type=float, default=0.1,
                    help='seconds after every reset excluded from all fidelity metrics (default 0.1; 0 keeps '
                         'every frame)')
    ap.add_argument('--html-decim', type=int, default=1,
                    help='display decimation factor of the HTML dashboards (1 = every frame, the default; '
                         '2 = every second frame)')
    args = ap.parse_args()
    global _VID_SPHERES
    _VID_SPHERES = bool(args.video_spheres)
    global _WARMUP_S
    _WARMUP_S = float(args.warmup_s)

    run_list = args.runs if args.runs else ([args.run] if args.run else [])
    if not run_list:
        sys.exit('need --run or --runs')

    import datetime
    import traceback
    cache = {}
    for rd in run_list:
        print(f'===== {datetime.datetime.now():%H:%M:%S}  {rd}')
        try:
            validate_run(rd, args, cache)
        except Exception as e:
            print(f'!! validate failed for {rd}: {e}')
            traceback.print_exc()


if __name__ == '__main__':
    main()
