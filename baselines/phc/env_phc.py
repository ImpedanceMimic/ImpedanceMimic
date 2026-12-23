"""
PHCEnv: Perpetual Humanoid Control (Luo et al. 2023; ZhengyiLuo/PHC @ 846988d) ported to WarpMimicEnv (rl/env.py), so
that PHC is trained and scored on the same data, physics, subject models and metrics as the other methods.

Parts taken from the upstream code (function here: upstream source):
  phc_task_obs          compute_imitation_observations_v6 (humanoid_im.py), 1 future step
  phc_self_obs          compute_humanoid_observations_smpl_max (humanoid.py), local_root_obs + root_height_obs,
                        no shape / limb-weight parameters
  phc_imitation_reward  compute_imitation_reward (humanoid_im.py) with the default reward_specs
                        {k 100/10/0.1/0.1, w 0.5/0.3/0.1/0.1}
  power penalty         -power_coefficient·Σ|τ·q̇|, zero for the first 3 steps (humanoid_im.py)
  phc_terminated        compute_humanoid_im_reset(use_mean): mean body distance to the reference over the reset bodies
                        (all except ankle / toe bodies) > terminationDistance (0.25 m), after the first step
  action                absolute PD target = offset + scale·a, offset = joint mid-range, scale = 0.7·(range):
                        humanoid.py _build_pd_action_offset_scale, 1-dof branch (every joint of this model is a hinge)
  phc_amp_obs           build_amp_observations (humanoid_amp.py) with the 1-dof rule of dof_to_obs (humanoid.py):
                        [root_h, root_rot tan-norm, local root vel, local root ang vel, 6D per dof, dof vel,
                        local key-body pos], numAMPObsSteps = 10 (newest first), history initialised from the
                        reference motion on reset (_init_amp_obs_ref)
  fetch_amp_obs_demo    10-step reference sequences at random (clip, time)
  clip sampling         motion sampled uniformly (sample_motions), then a uniform start time (stateInit Random);
                        auto-PMCP soft curriculum: sampling probability ∝ cumulative per-clip failure counts of the
                        periodic full-clip evaluation (update_soft_sampling_weight), uniform while nothing has failed

Differences from upstream: MuJoCo Warp with 100 Hz reference frames and 500 Hz physics (PHC: Isaac Gym, 30 / 60 Hz), the
Rajagopal no-arm model (14 bodies, 15 hinge actuators; PHC: SMPL, 24 bodies), the inertia-scaled PD gains of
rl/configs/_base.yaml, key bodies = calcn + toes (no wrists), one primitive (no PNN / MCP).

Quaternions are MuJoCo (w, x, y, z) throughout; PHC's torch_utils use (x, y, z, w).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_REPO / 'rl'))
sys.path.insert(0, str(_REPO))

from env import WarpMimicEnv   # noqa: E402

PHC_REWARD_SPECS = {"k_pos": 100, "k_rot": 10, "k_vel": 0.1, "k_ang_vel": 0.1,
                    "w_pos": 0.5, "w_rot": 0.3, "w_vel": 0.1, "w_ang_vel": 0.1}
KEY_BODIES = ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')          # PHC: ankles + wrists
RESET_EXCLUDE = ('talus_r', 'calcn_r', 'toes_r', 'talus_l', 'calcn_l', 'toes_l')   # PHC reset_bodies: no ankle / toe
NON_BODIES = ('world', 'ground')


# --- Quaternion helpers (w, x, y, z) ---

def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dim=-1)


def quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_rotate(q, v):
    w = q[..., :1]
    u = q[..., 1:]
    return v * (2.0 * w * w - 1.0) + torch.cross(u, v, dim=-1) * w * 2.0 + u * (u * v).sum(-1, keepdim=True) * 2.0


def quat_from_angle_axis(angle, axis):
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    half = 0.5 * angle
    return torch.cat([torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)], dim=-1)


def quat_angle(q):
    """Minimal rotation angle |θ| ∈ [0, π], equal to |normalize_angle(2·acos(w))| of PHC's quat_to_angle_axis."""
    return 2.0 * torch.acos(q[..., 0].abs().clamp(max=1.0))


def _unit(v, shape_like, i):
    e = torch.zeros_like(shape_like[..., :3])
    e[..., i] = 1.0
    return e


def quat_to_tan_norm(q):
    """PHC quat_to_tan_norm: rotated x-axis (tangent) and z-axis (normal)."""
    return torch.cat([quat_rotate(q, _unit(q, q, 0)), quat_rotate(q, _unit(q, q, 2))], dim=-1)


def calc_heading(q):
    d = quat_rotate(q, _unit(q, q, 0))
    return torch.atan2(d[..., 1], d[..., 0])


def calc_heading_quat(q):
    return quat_from_angle_axis(calc_heading(q), _unit(q, q, 2))


def calc_heading_quat_inv(q):
    return quat_from_angle_axis(-calc_heading(q), _unit(q, q, 2))


# --- PHC observation, reward and termination (batched tensor functions) ---

def phc_task_obs(root_pos, root_rot, body_pos, body_rot, body_vel, body_ang_vel,
                 ref_pos, ref_rot, ref_vel, ref_ang_vel):
    """compute_imitation_observations_v6 with time_steps = 1: per-body differences to the reference (position,
    rotation, linear and angular velocity) and the reference position / rotation, all in the heading frame of the root.
    Bodies are (B, J, 3) positions / velocities and (B, J, 4) quaternions. Returns (B, 24·J)."""
    B, J, _ = body_pos.shape
    hi = calc_heading_quat_inv(root_rot)[:, None].expand(B, J, 4)
    h = calc_heading_quat(root_rot)[:, None].expand(B, J, 4)
    diff_local_pos = quat_rotate(hi, ref_pos - body_pos)
    diff_rot = quat_mul(ref_rot, quat_conj(body_rot))
    diff_local_rot = quat_mul(quat_mul(hi, diff_rot), h)                # change of basis
    diff_local_vel = quat_rotate(hi, ref_vel - body_vel)
    diff_local_ang = quat_rotate(hi, ref_ang_vel - body_ang_vel)
    local_ref_pos = quat_rotate(hi, ref_pos - root_pos[:, None])
    local_ref_rot = quat_to_tan_norm(quat_mul(hi, ref_rot))
    return torch.cat([diff_local_pos.reshape(B, -1), quat_to_tan_norm(diff_local_rot).reshape(B, -1),
                      diff_local_vel.reshape(B, -1), diff_local_ang.reshape(B, -1),
                      local_ref_pos.reshape(B, -1), local_ref_rot.reshape(B, -1)], dim=-1)


def phc_self_obs(body_pos, body_rot, body_vel, body_ang_vel):
    """compute_humanoid_observations_smpl_max(local_root_obs=True, root_height_obs=True): root height, then body
    positions (root excluded), rotations (6D) and linear / angular velocities in the heading frame of the root.
    Body 0 is the root. Returns (B, 1 + 3·(J − 1) + 12·J)."""
    B, J, _ = body_pos.shape
    root_pos, root_rot = body_pos[:, 0], body_rot[:, 0]
    hi = calc_heading_quat_inv(root_rot)[:, None].expand(B, J, 4)
    local_body_pos = quat_rotate(hi, body_pos - root_pos[:, None]).reshape(B, -1)[:, 3:]   # remove root pos
    local_body_rot = quat_to_tan_norm(quat_mul(hi, body_rot)).reshape(B, -1)
    local_body_vel = quat_rotate(hi, body_vel).reshape(B, -1)
    local_body_ang = quat_rotate(hi, body_ang_vel).reshape(B, -1)
    return torch.cat([root_pos[:, 2:3], local_body_pos, local_body_rot, local_body_vel, local_body_ang], dim=-1)


def phc_imitation_reward(body_pos, body_rot, body_vel, body_ang_vel,
                         ref_pos, ref_rot, ref_vel, ref_ang_vel, specs=PHC_REWARD_SPECS):
    """compute_imitation_reward: exp(-k·mean-squared error) per quantity (position, rotation, linear and angular
    velocity), weighted sum. Returns (reward (B,), the four unweighted terms (B, 4))."""
    pos_dist = ((ref_pos - body_pos) ** 2).mean(-1).mean(-1)
    r_pos = torch.exp(-specs['k_pos'] * pos_dist)
    ang = quat_angle(quat_mul(ref_rot, quat_conj(body_rot)))
    r_rot = torch.exp(-specs['k_rot'] * (ang ** 2).mean(-1))
    r_vel = torch.exp(-specs['k_vel'] * ((ref_vel - body_vel) ** 2).mean(-1).mean(-1))
    r_ang = torch.exp(-specs['k_ang_vel'] * ((ref_ang_vel - body_ang_vel) ** 2).mean(-1).mean(-1))
    reward = specs['w_pos'] * r_pos + specs['w_rot'] * r_rot + specs['w_vel'] * r_vel + specs['w_ang_vel'] * r_ang
    return reward, torch.stack([r_pos, r_rot, r_vel, r_ang], dim=-1)


def phc_terminated(body_pos, ref_pos, term_dist):
    """compute_humanoid_im_reset(use_mean=True): mean over bodies of ‖p − p_ref‖ > d."""
    return torch.norm(body_pos - ref_pos, dim=-1).mean(-1) > term_dist


def phc_amp_obs(root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel, key_body_pos):
    """build_amp_observations (local_root_obs, root_height_obs) with dof_to_obs' 1-dof
    rule: each hinge angle → quaternion about (0, 1, 0) → tan-norm 6D."""
    B, K, _ = key_body_pos.shape
    hi = calc_heading_quat_inv(root_rot)
    root_rot_obs = quat_to_tan_norm(quat_mul(hi, root_rot))
    local_root_vel = quat_rotate(hi, root_vel)
    local_root_ang_vel = quat_rotate(hi, root_ang_vel)
    local_key = quat_rotate(hi[:, None].expand(B, K, 4), key_body_pos - root_pos[:, None]).reshape(B, -1)
    axis = torch.zeros(dof_pos.shape + (3,), device=dof_pos.device, dtype=dof_pos.dtype)
    axis[..., 1] = 1.0
    dof_obs = quat_to_tan_norm(quat_from_angle_axis(dof_pos, axis)).reshape(B, -1)
    return torch.cat([root_pos[:, 2:3], root_rot_obs, local_root_vel, local_root_ang_vel,
                      dof_obs, dof_vel, local_key], dim=-1)


def amp_obs_dim(nu: int, n_key: int = 4) -> int:
    return 1 + 6 + 3 + 3 + 6 * nu + nu + 3 * n_key


# --- Reference body kinematics (numpy, CPU, per subject) ---

def tracked_body_ids(mj_model):
    """(ids, names) of the bodies of the model, without the world and ground bodies."""
    import mujoco
    ids, names = [], []
    for b in range(mj_model.nbody):
        n = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b)
        if n not in NON_BODIES:
            ids.append(b); names.append(n)
    return ids, names


def _quat_angvel(q_next, q_prev, dt):
    """World-frame angular velocity from q_next ⊗ conj(q_prev) over dt (numpy, (T, nb, 4))."""
    w1, x1, y1, z1 = np.moveaxis(q_next, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q_prev, -1, 0)
    w2, x2, y2, z2 = w2, -x2, -y2, -z2                       # conj
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    sgn = np.where(w < 0, -1.0, 1.0)
    w, x, y, z = w * sgn, x * sgn, y * sgn, z * sgn
    v = np.stack([x, y, z], -1)
    n = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(n, w)
    axis = v / np.maximum(n, 1e-12)[..., None]
    return axis * (angle / dt)[..., None]


def precompute_ref_bodies(mj_model, ref, body_ids, dt=None):
    """Forward kinematics of every reference frame on the subject's own model: xpos (N, nb, 3), xquat (N, nb, 4), and
    linear / angular body velocities (world frame) by central differences inside each segment, as PHC's motion library
    differentiates its motion frames. Frames with NaN keep zero position and identity rotation. float32 arrays."""
    import mujoco
    dt = float(ref.dt if dt is None else dt)
    N, nb = ref.n_frames, len(body_ids)
    qpos = np.asarray(ref.qpos, dtype=np.float64)
    xpos = np.zeros((N, nb, 3), dtype=np.float64)
    xquat = np.zeros((N, nb, 4), dtype=np.float64)
    xquat[..., 0] = 1.0
    d = mujoco.MjData(mj_model)
    ids = np.asarray(body_ids)
    for t in range(N):
        if np.any(np.isnan(qpos[t])):
            continue
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(mj_model, d)
        xpos[t] = d.xpos[ids]
        xquat[t] = d.xquat[ids]
    fl = np.asarray(ref.frames_left, dtype=np.int64)
    last = fl == 0                                          # last frame of a segment
    first = np.concatenate([[True], last[:-1]])             # first frame of a segment
    nxt = np.arange(N) + 1
    prv = np.arange(N) - 1
    nxt[last] = np.arange(N)[last]                          # clamp inside the segment
    prv[first] = np.arange(N)[first]
    span = (nxt - prv).astype(np.float64) * dt
    span[span == 0] = dt
    vel = (xpos[nxt] - xpos[prv]) / span[:, None, None]
    angvel = _quat_angvel(xquat[nxt], xquat[prv], 1.0) / span[:, None, None]
    return dict(xpos=xpos.astype(np.float32), xquat=xquat.astype(np.float32),
                vel=vel.astype(np.float32), angvel=angvel.astype(np.float32))


def concat_ref_bodies(parts):
    """Concatenate the precompute_ref_bodies outputs of several subjects along the frame axis."""
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


# --- Environment ---

class PHCEnv(WarpMimicEnv):
    """PHC on WarpMimicEnv. Extra constructor argument `ref_bodies` = the output of precompute_ref_bodies (concatenated
    in merged-reference order for multi-subject envs). Config keys (env section) beyond WarpMimicEnv's:
      phc_term_dist      0.25    mean body-position error (m) that ends an episode (0 = off)
      power_coeff        0.0005  power penalty coefficient
      phc_reward_specs   {}      overrides of PHC_REWARD_SPECS
      phc_action_scale   0.7     PD target range = offset ± scale·(hi − lo)
      amp_obs_steps      10      AMP observation history length
      phc_ctrl_repeat    1       reference frames per policy step
      phc_step_mode      policy  'policy' (training) or 'frame' (scoring), see __init__
    Base keys that must stay off: phase_action, phase_resync, scheduled_gains, rsi_fail_weight, rsi_activity_balance,
    damp_ref_vel, ff_tau_scale, perturb_bw."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, device='cuda', ref_bodies=None,
                 subject_models=None, **kw):
        import mujoco
        cfg = dict(cfg, actuation='pd_fixed', observations=['proprio'], rewards={})
        super().__init__(mj_model, ref, bw, cfg, nworld, device=device, subject_models=subject_models, **kw)
        for k in ('phase_action', 'phase_resync', 'scheduled_gains', 'rsi_activity_balance', 'damp_ref_vel'):
            assert not getattr(self, k), f'PHCEnv: {k} must be off'
        assert self.rsi_fail_weight == 0.0 and self.ff_tau_scale == 0.0 and self.perturb_bw == 0.0
        if ref_bodies is None:
            raise ValueError('PHCEnv needs ref_bodies=precompute_ref_bodies(...)')
        dev = self.device
        self._phc_specs = dict(PHC_REWARD_SPECS, **(cfg.get('phc_reward_specs') or {}))
        self._phc_term_dist = float(cfg.get('phc_term_dist', 0.25))
        self._power_coeff = float(cfg.get('power_coeff', 0.0005))
        self._amp_steps = int(cfg.get('amp_obs_steps', 10))
        act_scale = float(cfg.get('phc_action_scale', 0.7))

        # bodies
        ids, names = tracked_body_ids(mj_model)
        self.body_ids, self.body_names = ids, names
        self._tb_t = torch.tensor(ids, dtype=torch.long, device=dev)
        nb = len(ids)
        self.nb = nb
        assert names[0] == 'pelvis' and ids[0] == self._root_bid
        self._term_mask_t = torch.tensor([n not in RESET_EXCLUDE for n in names], dtype=torch.bool, device=dev)
        self._key_local_t = torch.tensor([names.index(n) for n in KEY_BODIES], dtype=torch.long, device=dev)

        # absolute PD target range from the subject's joint limits (1-dof rule)
        models = subject_models if self._multi else [mj_model]
        jids = mj_model.actuator_trnid[:, 0]
        lo = np.stack([m.jnt_range[jids, 0] for m in models]).astype(np.float32)   # (S, nu)
        hi = np.stack([m.jnt_range[jids, 1] for m in models]).astype(np.float32)
        ws = self._world_subj.cpu().numpy()
        self._act_offset = torch.from_numpy((0.5 * (hi + lo))[ws]).to(dev)         # (nworld, nu)
        self._act_scale = torch.from_numpy((act_scale * (hi - lo))[ws]).to(dev)

        # Policy rate: phc_ctrl_repeat = k reference frames per policy step (k = 3: 33 Hz; upstream PHC runs at 30 Hz).
        # 'policy' mode (training): one env.step advances k frames with the PD target held, and the observation
        # lookahead, reward, termination, AMP history and AMP demo windows are spaced k frames apart, so the constants
        # of PHC's im.yaml / env_im.yaml keep their meaning. 'frame' mode (scoring, set by phc_validation.py): env.step
        # advances one frame; the action is applied on every k-th frame of an episode and held in between, so the
        # controller is the trained one while the per-frame metrics stay at 100 Hz. With k = 1 (default) the two modes
        # coincide.
        self._k = max(1, int(cfg.get('phc_ctrl_repeat', 1)))
        self._frame_mode = str(cfg.get('phc_step_mode', 'policy')) == 'frame'
        self._hold_ctr = torch.zeros(nworld, dtype=torch.long, device=dev)   # frames since the last decision
        self._held_target = None                                               # (nworld, nu), frame mode

        # reference body kinematics
        N = ref.n_frames
        for k in ('xpos', 'xquat', 'vel', 'angvel'):
            arr = np.asarray(ref_bodies[k], dtype=np.float32)
            assert arr.shape[0] == N and arr.shape[1] == nb, (k, arr.shape, N, nb)
            setattr(self, f'_rb_{k}', torch.from_numpy(arr).to(dev))

        # segments (clips): PHC samples motions uniformly, then a start time
        fl = np.asarray(ref.frames_left, dtype=np.int64)
        seg_id = np.concatenate([[0], np.cumsum(fl[:-1] == 0)]).astype(np.int64)
        n_seg = int(seg_id[-1]) + 1
        seg_start = np.flatnonzero(np.concatenate([[True], fl[:-1] == 0]))
        seg_len = np.diff(np.concatenate([seg_start, [N]]))
        starts = np.asarray(ref.start_frames, dtype=np.int64)
        seg_of_start = seg_id[starts]
        first = np.full(n_seg, 0, dtype=np.int64)
        count = np.zeros(n_seg, dtype=np.int64)
        u, i0, c = np.unique(seg_of_start, return_index=True, return_counts=True)
        first[u], count[u] = i0, c
        off = self._frame_off.cpu().numpy()
        seg_subj = np.searchsorted(off, seg_start, side='right') - 1
        self.n_seg = n_seg
        self._seg_id_t = torch.from_numpy(seg_id).to(dev)
        self._seg_start_t = torch.from_numpy(seg_start).to(dev)
        self._seg_len_t = torch.from_numpy(seg_len).to(dev)
        self._seg_first_start_t = torch.from_numpy(first).to(dev)
        self._seg_n_starts_t = torch.from_numpy(count).to(dev)
        self._seg_subj_t = torch.from_numpy(seg_subj).to(dev)
        S = len(off) - 1
        self._seg_lo_t = torch.from_numpy(np.searchsorted(seg_subj, np.arange(S), side='left')).to(dev)
        self._seg_hi_t = torch.from_numpy(np.searchsorted(seg_subj, np.arange(S), side='right')).to(dev)
        self._seg_start_of_frame_t = self._seg_start_t[self._seg_id_t]                 # (N,)
        self._clip_counts = torch.zeros(n_seg, dtype=torch.float64, device=dev)       # termination history
        self._demo_ok = (self._seg_len_t >= self._amp_steps * self._k)
        self._refresh_clip_sampling()

        # AMP history, episode step counter
        self.amp_dim = amp_obs_dim(self.nu, len(KEY_BODIES))
        self.amp_obs_size = self._amp_steps * self.amp_dim
        self._amp_hist = torch.zeros(nworld, self._amp_steps, self.amp_dim, device=dev)
        self._phc_ep_step = torch.zeros(nworld, dtype=torch.long, device=dev)

        # sizes: self obs + task obs (obs_v6, 1 step)
        self.observation_size = (1 + 3 * (nb - 1) + 6 * nb + 3 * nb + 3 * nb) + 24 * nb
        self._act_core = self.nu
        self.action_size = self.nu
        print(f'[PHCEnv] {nb} tracked bodies, {int(self._term_mask_t.sum())} reset bodies, term_dist '
              f'{self._phc_term_dist} m, power_coeff {self._power_coeff}, obs {self.observation_size}, '
              f'amp obs {self._amp_steps}×{self.amp_dim}, {n_seg} clips ({int(self._demo_ok.sum())} demo-eligible), '
              f'action = mid ± {act_scale}·range, policy step = {self._k} frame(s) '
              f'({"frame" if self._frame_mode else "policy"} mode)', flush=True)

    # --- Clip sampling (uniform over clips; auto-PMCP soft curriculum) ---

    def _refresh_clip_sampling(self):
        """P(seg) ∝ failure counts if the subject has any failed clip, else uniform (update_soft_sampling_weight /
        update_sampling_prob); segments without a start frame get 0. Cumulative weights live in (s, s+1] per subject,
        so one searchsorted on s + u lands in the world's own subject block."""
        has = (self._seg_n_starts_t > 0).double()
        w = torch.where(self._clip_counts > 0, self._clip_counts, torch.zeros_like(self._clip_counts)) * has
        S = len(self._seg_lo_t)
        cw = torch.zeros(self.n_seg, dtype=torch.float64, device=self.device)
        for s in range(S):
            lo, hi = int(self._seg_lo_t[s]), int(self._seg_hi_t[s])
            ws = w[lo:hi]
            if ws.sum() <= 0:
                ws = has[lo:hi]
            ws = ws / ws.sum().clamp(min=1e-12)
            cw[lo:hi] = s + torch.cumsum(ws, 0)
        self._clip_cw = cw
        dw = torch.where(self._clip_counts > 0, self._clip_counts, torch.zeros_like(self._clip_counts))
        if dw.sum() <= 0:
            dw = torch.ones_like(dw)
        self._demo_w = dw * self._demo_ok.double()

    def update_clip_failures(self, failed: torch.Tensor):
        """After a full-clip evaluation pass: add `failed` (n_seg,) to the per-clip failure counts and refresh the
        sampling weights. Returns the number of clips that have failed at least once."""
        self._clip_counts += failed.to(self.device).double()
        self._refresh_clip_sampling()
        return int((self._clip_counts > 0).sum())

    def _sample_frames(self, world_idx, balanced=False):
        s = self._world_subj[world_idx]
        u1 = torch.rand(len(world_idx), device=self.device, dtype=torch.float64)
        u2 = torch.rand(len(world_idx), device=self.device)
        v = s.double() + u1 * (1.0 - 1e-9)
        seg = torch.searchsorted(self._clip_cw, v.contiguous())
        seg = torch.minimum(torch.maximum(seg, self._seg_lo_t[s]), self._seg_hi_t[s] - 1)
        n = self._seg_n_starts_t[seg]
        k = torch.minimum((u2 * n).long(), (n - 1).clamp(min=0))
        return self.ref_starts_gpu[self._seg_first_start_t[seg] + k]

    def segment_table(self):
        """(seg_start_frame, seg_len, seg_subject) numpy arrays, one entry per clip, for the curriculum evaluation."""
        return (self._seg_start_t.cpu().numpy(), self._seg_len_t.cpu().numpy(), self._seg_subj_t.cpu().numpy())

    # --- Simulation and reference state ---

    def _refresh_kinematics(self):
        """Body positions / velocities of the integrated state (mjwarp.step leaves xpos / cvel at the pre-integration
        state)."""
        self._mjwarp.kinematics(self.wm, self.wd)
        self._mjwarp.com_pos(self.wm, self.wd)
        self._mjwarp.com_vel(self.wm, self.wd)

    def _body_state(self):
        """xpos (nworld, nb, 3), xquat (nworld, nb, 4), body-origin linear velocity and angular velocity in the world
        frame (cvel is expressed at the subtree CoM; v_origin = v_com + ω × (x − c), i.e. mj_objectVelocity with
        flg_local = 0)."""
        xpos = wp.to_torch(self.wd.xpos)[:, self._tb_t]
        xquat = wp.to_torch(self.wd.xquat)[:, self._tb_t]
        cvel = wp.to_torch(self.wd.cvel)[:, self._tb_t]
        com = wp.to_torch(self.wd.subtree_com)[:, self._root_bid]
        ang = cvel[..., :3]
        lin = cvel[..., 3:] + torch.cross(ang, xpos - com[:, None, :], dim=-1)
        return xpos, xquat, lin, ang

    def _ref_state(self, frames):
        return self._rb_xpos[frames], self._rb_xquat[frames], self._rb_vel[frames], self._rb_angvel[frames]

    # --- Observations ---

    def _obs(self):
        xpos, xquat, vel, angvel = self._body_state()
        left = self.ref_left_gpu[self._frames]
        fut = self._frames + torch.clamp(left, max=self._k)               # next policy frame (PHC: progress + 1)
        ref_pos, ref_rot, ref_vel, ref_ang = self._ref_state(fut)
        self_obs = phc_self_obs(xpos, xquat, vel, angvel)
        task_obs = phc_task_obs(xpos[:, 0], xquat[:, 0], xpos, xquat, vel, angvel, ref_pos, ref_rot, ref_vel, ref_ang)
        obs = torch.cat([self_obs, task_obs], dim=1)
        return torch.clamp(torch.nan_to_num(obs), -self.obs_clip, self.obs_clip)

    def _amp_obs_sim(self):
        """AMP observation of the current simulation state. NaN-guarded like _obs(): a world that diverges (non-finite
        state → done → reset) must not put NaN into the AMP buffers, the discriminator reward and, through the
        returns, the networks."""
        xpos, xquat, vel, angvel = self._body_state()
        qpos, qvel = self._qpos(), self._qvel()
        a = phc_amp_obs(xpos[:, 0], xquat[:, 0], vel[:, 0], angvel[:, 0],
                        qpos[:, self.act_qpa_t], qvel[:, self.act_vla_t], xpos[:, self._key_local_t])
        return torch.clamp(torch.nan_to_num(a), -self.obs_clip, self.obs_clip)

    def _amp_obs_ref(self, frames):
        xpos, xquat, vel, angvel = self._ref_state(frames)
        qpos, qvel = self.ref_qpos_gpu[frames], self.ref_qvel_gpu[frames]
        return phc_amp_obs(xpos[:, 0], xquat[:, 0], vel[:, 0], angvel[:, 0],
                           qpos[:, self.act_qpa_t], qvel[:, self.act_vla_t], xpos[:, self._key_local_t])

    def _init_amp_hist(self, mask):
        """_init_amp_obs_ref: history = the reference at t, t−dt, … (clamped to the clip start)."""
        f = self._frames
        s0 = self._seg_start_of_frame_t[f]
        m = mask.unsqueeze(1)
        for i in range(self._amp_steps):
            fi = torch.maximum(f - i * self._k, s0)
            self._amp_hist[:, i] = torch.where(m, self._amp_obs_ref(fi), self._amp_hist[:, i])

    def amp_obs(self):
        return self._amp_hist.flatten(1)

    @torch.no_grad()
    def fetch_amp_obs_demo(self, n: int):
        """n reference sequences of amp_obs_steps frames (newest first), flattened."""
        seg = torch.multinomial(self._demo_w, n, replacement=True)
        lo = self._seg_start_t[seg] + (self._amp_steps - 1) * self._k
        hi = self._seg_start_t[seg] + self._seg_len_t[seg] - 1
        f = lo + torch.minimum((torch.rand(n, device=self.device) * (hi - lo + 1)).long(), hi - lo)
        return torch.stack([self._amp_obs_ref(f - i * self._k) for i in range(self._amp_steps)], dim=1).flatten(1)

    # --- Resets ---

    def reset(self):
        obs = super().reset()
        self._phc_ep_step.zero_()
        self._hold_ctr.zero_()
        self._init_amp_hist(torch.ones(self.nworld, dtype=torch.bool, device=self.device))
        return obs

    def reset_to(self, frame):
        obs = super().reset_to(frame)
        self._phc_ep_step.zero_()
        self._hold_ctr.zero_()
        self._init_amp_hist(torch.ones(self.nworld, dtype=torch.bool, device=self.device))
        return obs

    # --- Reward ---

    def _phc_reward(self, frames):
        xpos, xquat, vel, angvel = self._body_state()
        ref_pos, ref_rot, ref_vel, ref_ang = self._ref_state(frames)
        r_imit, raw = phc_imitation_reward(xpos, xquat, vel, angvel, ref_pos, ref_rot, ref_vel, ref_ang, self._phc_specs)
        power = (self._ctrl() * self._qvel()[:, self.act_vla_t]).abs().sum(-1)
        r_power = -self._power_coeff * power
        r_power = torch.where(self._phc_ep_step <= 3, torch.zeros_like(r_power), r_power)
        total = r_imit + r_power
        metrics = {'reward_imit': r_imit, 'reward_pos': raw[:, 0], 'reward_rot': raw[:, 1],
                   'reward_vel': raw[:, 2], 'reward_ang_vel': raw[:, 3], 'reward_power': r_power}
        return total, metrics

    # --- Step ---

    def step(self, action: torch.Tensor):
        action = action.clamp(-1.0, 1.0)                                    # rl_games clip_actions
        qpos_t, qvel_t, ctrl_t = self._qpos(), self._qvel(), self._ctrl()
        target = self._act_offset + self._act_scale * action                 # absolute PD targets
        kp, kd = self.kp_t, self.kd_t
        if self._frame_mode:
            # frame mode: a new decision on every k-th frame of the episode, held in between
            if self._held_target is None:
                self._held_target = target.clone()
            decide = (self._hold_ctr % self._k == 0).unsqueeze(1)
            self._held_target = torch.where(decide, target, self._held_target)
            target = self._held_target
            n_adv = 1
        else:
            n_adv = self._k
        seg_end = self._frames + self.ref_left_gpu[self._frames]            # last frame of each world's clip
        frame_next = self._frames
        for _ in range(n_adv):                                              # the target is held across the frames
            frame_next = torch.minimum(frame_next + 1, seg_end)
            if self.cuda_graph:
                self._substeps_graph(action, kp, kd, target)
            else:
                self._substeps_body(action, kp, kd, target, qpos_t, qvel_t, ctrl_t)
        self._frames = frame_next
        self._phc_ep_step += 1
        self._hold_ctr += 1
        self._refresh_kinematics()
        qpos_t, qvel_t = self._qpos(), self._qvel()

        reward, metrics = self._phc_reward(frame_next)
        reward = torch.nan_to_num(reward)

        qvel_max = qvel_t.abs().max(dim=1).values
        blowup = ((~torch.isfinite(qpos_t)).any(dim=1) | (~torch.isfinite(qvel_t)).any(dim=1)
                  | (qvel_max > self.qvel_limit))
        fall = (qpos_t[:, 1] < self.fall_height) | blowup
        if self._phc_term_dist > 0.0:
            xpos = wp.to_torch(self.wd.xpos)[:, self._tb_t]
            far = phc_terminated(xpos[:, self._term_mask_t], self._rb_xpos[frame_next][:, self._term_mask_t],
                                 self._phc_term_dist)
            fall = fall | (far & (self._phc_ep_step > 1))
        trunc = self.ref_left_gpu[frame_next] == 0
        done = fall | trunc
        time_out = trunc & ~fall

        # AMP observation of the transition (post-physics state, before any reset)
        amp_now = self._amp_obs_sim()
        self._amp_hist = torch.cat([amp_now.unsqueeze(1), self._amp_hist[:, :-1]], dim=1)
        amp_obs = self._amp_hist.flatten(1).clone()

        if self.auto_reset:
            self._auto_reset(done)
            self._phc_ep_step = torch.where(done, torch.zeros_like(self._phc_ep_step), self._phc_ep_step)
            self._hold_ctr = torch.where(done, torch.zeros_like(self._hold_ctr), self._hold_ctr)
            self._init_amp_hist(done)
        obs = self._obs()
        info = {'time_out': time_out.float(), 'truncation': time_out.float(), 'amp_obs': amp_obs,
                'fall': fall.float()}
        info.update({k: torch.nan_to_num(v) for k, v in metrics.items()})
        return obs, reward, done.float(), info
