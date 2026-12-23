"""SimPoE (Yuan et al., CVPR 2021) on our benchmark: its observations, action, PD law and episode logic, on our data,
physics and subject models.

SimPoEEnv subclasses PHCEnv (env_phc.py) for its infrastructure only: subject models and batched reference, reference
body kinematics, decisions every phc_ctrl_repeat frames (3 = 33 Hz) with the 'frame' scoring mode, and uniform clip
sampling without curriculum. train_simpoe.py installs SimPoEEnv as env_phc.PHCEnv before it runs phc_trainer.py, and
validate_simpoe.py builds it through phc_validation.py. In frame mode (scoring) the training-time termination is off and
an episode ends only on the benchmark's fall rule (pelvis below fall_height, divergence) or at the clip end, as for
every method.

SimPoE (Sec. 3.2-3.4, App. B of the paper)
  obs      Sec. 3.3 feature layer, root (heading) frame: q_t, qd_t, 3D joint positions X_t, pose difference
           q~_{t+1} - q_t, joint position difference X~_{t+1} - X_t. q~_{t+1} = the reference at the next decision
           (their kinematic pose estimate; here the ground truth). Keypoints and the refinement unit need images: not
           used.
  action   u = q~_{t+1} + du (Eq. 10) for the 15 actuated joints; meta-PD scales lambda^p, lambda^d, one per PD step,
           shared by all joints, k = lambda k' (Eq. 14), lambda = a + 1 (UHC meta_pd); 3 frames x 5 PD steps = 15 per
           decision (their 15 at 450 Hz).
  PD       tau = kp (u - q) - kd qd (Eq. 1, damping toward zero), stable PD (Tan et al. 2011) as in their code lineage
           (RFC / UHC).
  root     residual force eta (env.simpoe_root_force): 6 generalized forces on the root dofs, x 500 (App. B), held per
           decision and included in the stable-PD solve. Off (configs/simpoe_no_root_force_*.yaml): no residual force.
  reward   env.native_reward own: r_pose (local joint orientation) x r_vel x r_joint3D (Eqs. 2-5) with the weights
           (60, 0.2, 300) of their mocap dataset, multiplied by the force terms named in env.native_force_w
           (WarpMimicEnv._grf_cop_reward / _grf_shear_reward, rl/env.py). The keypoint term needs a camera: not used.
           env.native_reward ours: the ImpedanceMimic reward (WarpMimicEnv._compute_reward with env.rewards:
           imitation_full, ee, grf_cop, grf_shear and their schedule), as in configs/simpoe_*.yaml.
  episode  200 policy steps from a random reference frame, initialised at the reference pose / velocity; terminates
           when the root height is 0.5 m below the reference root height (App. B).

Quaternions are (w, x, y, z). The world z axis points up.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp
from mujoco_warp._src import smooth as _smooth

import env_phc
from env_phc import (calc_heading, calc_heading_quat, calc_heading_quat_inv, quat_angle, quat_conj, quat_mul, quat_rotate,
                     quat_to_tan_norm)

_PHC = env_phc.PHCEnv           # captured at import, before an entry point replaces env_phc.PHCEnv
FOOT_BODIES = ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')


def _axis(like, i):
    e = torch.zeros(like.shape[:-1] + (3,), device=like.device, dtype=like.dtype)
    e[..., i] = 1.0
    return e


class _RewardPassThrough(env_phc.WarpMimicEnv):
    """Sits between PHCEnv and WarpMimicEnv in the MRO. PHCEnv blanks env.rewards before building WarpMimicEnv. When a
    subclass has stored the rewards in self._native_rewards (native_reward ours, PHCOursEnv), they are put back here, so
    that WarpMimicEnv builds their buffers (ee) and computes them."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, **kw):
        if getattr(self, '_native_rewards', None):
            cfg = dict(cfg, rewards=self._native_rewards)
        super().__init__(mj_model, ref, bw, cfg, nworld, **kw)


class _NativeBase(_PHC, _RewardPassThrough):
    """Base of SimPoEEnv: force reward terms, the common parts of step() and the termination rule at scoring time."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, device='cuda', ref_bodies=None, subject_models=None, **kw):
        cfg = dict(cfg)
        self._force_w = {k: float(v) for k, v in (cfg.get('native_force_w') or {}).items()}
        assert set(self._force_w) <= {'grf_cop', 'grf_shear'}, self._force_w
        # native_reward 'ours': the task reward is the ImpedanceMimic reward (env.rewards), force terms included
        self._our_reward = str(cfg.get('native_reward', 'own')) == 'ours'
        assert not (self._our_reward and self._force_w), 'native_reward ours takes its force terms from env.rewards'
        self._native_rewards = dict(cfg['rewards']) if self._our_reward else None
        super().__init__(mj_model, ref, bw, cfg, nworld, device=device, ref_bodies=ref_bodies,
                         subject_models=subject_models, **kw)
        assert (self.cfg.get('rewards') or None) == self._native_rewards, (self.cfg.get('rewards'), self._native_rewards)
        par = mj_model.body_parentid
        idx = {b: i for i, b in enumerate(self.body_ids)}
        self._par_t = torch.tensor([idx.get(int(par[b]), -1) if i else -1 for i, b in enumerate(self.body_ids)],
                                   dtype=torch.long, device=self.device)
        self._foot_t = torch.tensor([self.body_names.index(n) for n in FOOT_BODIES], dtype=torch.long, device=self.device)
        self._torso_i = self.body_names.index('torso')
        self._ep_step = torch.zeros(nworld, dtype=torch.long, device=self.device)

    # force reward terms of WarpMimicEnv (rl/env.py) and their schedule
    def _force_terms(self, frames):
        out = {}
        if 'grf_cop' in self._force_w:
            out['grf_cop'] = self._grf_cop_reward(frames)
        if 'grf_shear' in self._force_w:
            out['grf_shear'] = self._grf_shear_reward(frames)
        return out

    def _force_weight(self, name):
        return self._reward_weight(name, self._force_w[name])

    def _our_reward_terms(self, frames):
        """Our reward = WarpMimicEnv._compute_reward. Its root low-pass EMA assumes one reward per 100 Hz frame and
        restarts whenever the frame pointer does not advance by exactly 1. Here one reward spans a decision (k frames),
        so continuing episodes are marked as advancing by one frame and the EMA rate is set to the interval the reward
        spans. Returns (reward (nworld,), metrics dict)."""
        if self.root_lp_w > 0.0:
            dt = self.ctrl_dt * (1 if self._frame_mode else self._k)
            self._lp_beta = 1.0 - float(np.exp(-dt / self.root_lp_tau))
            self._vbar_prev_frame.copy_(torch.where(self._ep_step > 1, frames - 1, frames))
        return self._compute_reward(self._qpos(), self._qvel(), frames)

    def _ref_offsets(self, xpos, xquat, fut):
        """SimPoE's reference features (Sec. 3.3), heading frame: root position / orientation offset and joint angle /
        position offsets to the reference at frame fut. Returns (B, 3 + 6 + nu + 3·nb)."""
        B, nb = xpos.shape[:2]
        rpos, rquat, rq = self._rb_xpos[fut], self._rb_xquat[fut], self.ref_qpos_gpu[fut]
        root_p, root_q = xpos[:, 0], xquat[:, 0]
        hi, h = calc_heading_quat_inv(root_q), calc_heading_quat(root_q)
        droot_p = quat_rotate(hi, rpos[:, 0] - root_p)
        droot_q = quat_to_tan_norm(quat_mul(quat_mul(hi, quat_mul(rquat[:, 0], quat_conj(root_q))), h))
        dq = rq[:, self.act_qpa_t] - self._qpos()[:, self.act_qpa_t]
        dX = quat_rotate(hi[:, None].expand(B, nb, 4), rpos - xpos).reshape(B, -1)
        return torch.cat([droot_p, droot_q, dq, dX], dim=1)

    # no curriculum: the trainer's auto-PMCP is off (pmcp_eval_interval 0); clip sampling stays uniform per subject

    def _scoring(self):
        return self._frame_mode

    def reset(self):
        obs = super().reset()
        self._ep_step.zero_()
        return self._obs()

    def reset_to(self, frame):
        super().reset_to(frame)
        self._ep_step.zero_()
        return self._obs()

    def _after_step(self, frame_next, reward, metrics, method_fall):
        """Common tail of step(): termination (method rule in training, benchmark rule when scoring), AMP history,
        auto-reset. Returns (obs, reward, done, info) like PHCEnv.step."""
        qpos_t, qvel_t = self._qpos(), self._qvel()
        qvel_max = qvel_t.abs().max(dim=1).values
        blowup = ((~torch.isfinite(qpos_t)).any(dim=1) | (~torch.isfinite(qvel_t)).any(dim=1) | (qvel_max > self.qvel_limit))
        if self._scoring():
            fall = (qpos_t[:, 1] < self.fall_height) | blowup                   # benchmark rule, as for every method
        else:
            fall = method_fall | blowup
        trunc = self.ref_left_gpu[frame_next] == 0
        if not self._scoring() and self._max_ep_steps > 0:
            trunc = trunc | (self._ep_step >= self._max_ep_steps)
        done = fall | trunc
        time_out = trunc & ~fall
        amp_now = self._amp_obs_sim()
        self._amp_hist = torch.cat([amp_now.unsqueeze(1), self._amp_hist[:, :-1]], dim=1)
        amp_obs = self._amp_hist.flatten(1).clone()
        if self.auto_reset:
            self._auto_reset(done)
            z = torch.zeros_like(self._ep_step)
            self._phc_ep_step = torch.where(done, z, self._phc_ep_step)
            self._ep_step = torch.where(done, z, self._ep_step)
            self._hold_ctr = torch.where(done, z, self._hold_ctr)
            self._init_amp_hist(done)
        obs = self._obs()
        info = {'time_out': time_out.float(), 'truncation': time_out.float(), 'amp_obs': amp_obs, 'fall': fall.float()}
        info.update({k: torch.nan_to_num(v) for k, v in metrics.items()})
        return obs, torch.nan_to_num(reward), done.float(), info

    def _advance(self, frames_to_run, run_frame):
        """Advance n reference frames (policy mode: k, frame mode: 1); run_frame(i) runs the physics of frame i."""
        seg_end = self._frames + self.ref_left_gpu[self._frames]
        frame_next = self._frames
        for i in frames_to_run:
            frame_next = torch.minimum(frame_next + 1, seg_end)
            run_frame(i)
        self._frames = frame_next
        self._phc_ep_step += 1
        self._ep_step += 1
        self._hold_ctr += 1
        self._refresh_kinematics()
        return frame_next

    def _next_decision_frame(self):
        left = self.ref_left_gpu[self._frames]
        return self._frames + torch.clamp(left, max=self._k)


# --- SimPoE ---

class SimPoEEnv(_NativeBase):
    """SimPoE controller on the benchmark, see the module docstring. Config keys (env section) beyond PHCEnv's:
      simpoe_alpha             (60, 0.2, 300)  reward weights (pose, velocity, joint 3D position)
      simpoe_episode_steps     200             policy steps per training episode
      simpoe_root_drop         0.5             root height (m) below the reference that ends a training episode
      simpoe_root_force        false           residual force eta on the 6 root dofs
      simpoe_root_force_scale  500             scale of eta
      native_reward            own             'own' (SimPoE's reward) or 'ours' (env.rewards)
      native_force_w           {}              force terms multiplied into SimPoE's own reward: grf_cop, grf_shear
    Action = nu residual targets + 2 x (PD steps per decision) meta-PD scales (+ 6 root forces)."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, device='cuda', ref_bodies=None, subject_models=None, **kw):
        super().__init__(mj_model, ref, bw, cfg, nworld, device=device, ref_bodies=ref_bodies,
                         subject_models=subject_models, **kw)
        dev, nu = self.device, self.nu
        self._alpha = [float(x) for x in cfg.get('simpoe_alpha', (60.0, 0.2, 300.0))]          # (pose, vel, joint 3D)
        self._max_ep_steps = int(cfg.get('simpoe_episode_steps', 200))
        self._root_drop = float(cfg.get('simpoe_root_drop', 0.5))
        self._rf_on = bool(cfg.get('simpoe_root_force', False))                                 # root force (Sec. 3.2)
        self._rf_scale = float(cfg.get('simpoe_root_force_scale', 500.0))                        # App. B: eta x 500
        self._m = self._k * self.n_substeps                                                     # PD steps per decision
        self.action_size = nu + 2 * self._m + (6 if self._rf_on else 0)
        self._rf = torch.zeros(nworld, 6, device=dev)                                           # held per decision
        self._t_app = wp.to_torch(self.wd.qfrc_applied)                                         # made outside a capture
        self._lam_all = torch.ones(nworld, 2 * self._m, device=dev)                             # held per decision
        self._lam_cur = torch.ones(nworld, 2 * self.n_substeps, device=dev)                     # this frame's slice
        self._held_du = torch.zeros(nworld, nu, device=dev)
        self._zero_qd = torch.zeros(nworld, nu, device=dev)
        # stable PD buffers (as the stable_pd branch of VariantEnv._init_integrator, baselines/action_variants)
        self._h = float(mj_model.opt.timestep)
        d, nv = self.wd, int(self.wm.nv)
        devw = d.M.device
        self._spd_M = wp.clone(d.M)
        self._spd_L = wp.empty_like(d.qLD)
        self._spd_D = wp.zeros((nworld, nv), dtype=float, device=devw)
        self._spd_qdd = wp.zeros((nworld, nv), dtype=float, device=devw)
        self._spd_rhs = wp.zeros((nworld, nv), dtype=float, device=devw)
        adr = self.wm.M_rowadr.numpy() + self.wm.M_rownnz.numpy() - 1
        self._spd_diag = torch.from_numpy(adr[self.act_vla_t.cpu().numpy()].astype(np.int64)).to(dev)
        self._spd_diag_all = torch.from_numpy(adr.astype(np.int64)).to(dev)
        self._spd_hD = self._h * wp.to_torch(self.wm.dof_damping).clone()
        self._t_M, self._t_Mp = wp.to_torch(d.M), wp.to_torch(self._spd_M)
        self._t_rhs, self._t_qdd = wp.to_torch(self._spd_rhs), wp.to_torch(self._spd_qdd)
        self._t_bias = wp.to_torch(d.qfrc_bias)
        self._t_pas = wp.to_torch(d.qfrc_passive)
        self._t_con = wp.to_torch(d.qfrc_constraint)
        # no discriminator: a 1-dim placeholder for the trainer's buffers (disc_reward_w = disc_coef = 0)
        self.amp_dim = 1
        self.amp_obs_size = self._amp_steps
        self._amp_hist = torch.zeros(nworld, self._amp_steps, 1, device=dev)
        self.observation_size = int(self._obs().shape[1])
        print(f'[SimPoE] obs {self.observation_size}, action {self.action_size} = {nu} residual targets + 2 x {self._m} '
              f'meta-PD scales (one per PD step, shared by all joints)'
              + (f' + 6 root residual forces x {self._rf_scale}' if self._rf_on else ', no root residual force')
              + ', stable PD toward zero velocity, '
              + (f'reward ours {dict(self.cfg["rewards"])}' if self._our_reward
                 else f'reward weights {self._alpha} x force {sorted(self._force_w)}')
              + f', episodes {self._max_ep_steps} steps, root drop {self._root_drop} m',
              flush=True)

    def _amp_obs_sim(self):
        return torch.zeros(self.nworld, 1, device=self.device)

    def _amp_obs_ref(self, frames):
        return torch.zeros(len(frames), 1, device=self.device)

    def fetch_amp_obs_demo(self, n):
        return torch.zeros(n, self.amp_obs_size, device=self.device)

    def _obs(self):
        xpos, xquat, vel, angvel = self._body_state()
        qpos, qvel = self._qpos(), self._qvel()
        B, nb = xpos.shape[:2]
        fut = self._next_decision_frame()
        root_p, root_q = xpos[:, 0], xquat[:, 0]
        hi = calc_heading_quat_inv(root_q)
        hib = hi[:, None].expand(B, nb, 4)
        q_t = torch.cat([root_p[:, 2:3], quat_to_tan_norm(quat_mul(hi, root_q)), qpos[:, self.act_qpa_t]], dim=1)
        qd_t = torch.cat([quat_rotate(hi, vel[:, 0]), quat_rotate(hi, angvel[:, 0]), qvel[:, self.act_vla_t]], dim=1)
        X_t = quat_rotate(hib[:, 1:], xpos[:, 1:] - root_p[:, None]).reshape(B, -1)
        obs = torch.cat([q_t, qd_t, X_t, self._ref_offsets(xpos, xquat, fut)], dim=1)
        return torch.clamp(torch.nan_to_num(obs), -self.obs_clip, self.obs_clip)

    def _substeps_body(self, action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref=None, ff=None, root_ref=None):
        """n_substeps stable-PD steps with this frame's meta-PD scales (self._lam_cur), damping toward zero velocity.
        Same solve as the simpoe branch of GainMapEnv (baselines/action_variants/env_gainmaps.py) with qd* = 0."""
        lim, m = self.ctrl_limit_t, self.n_substeps
        for i in range(m):
            kp_i = kp * self._lam_cur[:, i:i + 1]
            kd_i = kd * self._lam_cur[:, m + i:m + i + 1]
            q = qpos_t[:, self.act_qpa_t]
            v = qvel_t[:, self.act_vla_t]
            e = q + self._h * v - target
            if self._rf_on:
                self._t_app[:, :6] = self._rf                                                    # eta on the root dofs
                self._t_rhs.copy_(self._t_con + self._t_pas - self._t_bias + self._t_app)       # all external forces
            else:
                self._t_rhs.copy_(self._t_con + self._t_pas - self._t_bias)
            self._t_rhs[:, self.act_vla_t] += -kp_i * e - kd_i * v
            self._t_Mp.copy_(self._t_M)
            self._t_Mp[:, self._spd_diag_all] += self._spd_hD
            self._t_Mp[:, self._spd_diag] += self._h * kd_i
            _smooth.factor_solve_i(self.wm, self.wd, self._spd_M, self._spd_L, self._spd_D, self._spd_qdd, self._spd_rhs)
            ctrl = (-kp_i * e - kd_i * (v + self._h * self._t_qdd[:, self.act_vla_t])).clamp(-lim, lim)
            ctrl_t.copy_(ctrl)
            self._mjwarp.step(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)

    def _reward(self, frames):
        if self._our_reward:
            return self._our_reward_terms(frames)
        xpos, xquat, vel, angvel = self._body_state()
        qpos, qvel = self._qpos(), self._qvel()
        rq, rqd, rpos, rquat = self.ref_qpos_gpu[frames], self.ref_qvel_gpu[frames], self._rb_xpos[frames], self._rb_xquat[frames]
        e_joint = qpos[:, self.act_qpa_t] - rq[:, self.act_qpa_t]                               # hinge: local angle
        e_root = quat_angle(quat_mul(rquat[:, 0], quat_conj(xquat[:, 0])))                      # root orientation
        r_pose = torch.exp(-self._alpha[0] * ((e_joint ** 2).sum(1) + e_root ** 2))
        r_vel = torch.exp(-self._alpha[1] * ((qvel - rqd) ** 2).sum(1))
        r_j3d = torch.exp(-self._alpha[2] * ((xpos - rpos) ** 2).sum(-1).sum(1))
        f = self._force_terms(frames)
        r = r_pose * r_vel * r_j3d
        for k, v in f.items():
            r = r * v
        metrics = {'reward_pose': r_pose, 'reward_vel': r_vel, 'reward_joint3d': r_j3d, **{f'reward_{k}': v for k, v in f.items()}}
        return r, metrics

    def step(self, action: torch.Tensor):
        action = action.clamp(-1.0, 1.0)
        nu, k, m1 = self.nu, self._k, self.n_substeps
        qpos_t, qvel_t, ctrl_t = self._qpos(), self._qvel(), self._ctrl()
        fut = self._next_decision_frame()
        target_new = self.ref_qpos_gpu[fut][:, self.act_qpa_t] + action[:, :nu]               # u = q~_{t+1} + du
        lam_new = action[:, nu:nu + 2 * self._m] + 1.0
        rf_new = self._rf_scale * action[:, nu + 2 * self._m:] if self._rf_on else None
        if self._frame_mode:
            if self._held_target is None:
                self._held_target = target_new.clone()
            decide = (self._hold_ctr % k == 0).unsqueeze(1)
            self._held_target = torch.where(decide, target_new, self._held_target)
            self._lam_all = torch.where(decide, lam_new, self._lam_all)
            if self._rf_on:
                self._rf.copy_(torch.where(decide, rf_new, self._rf))
            target = self._held_target
            frames = [None]
        else:
            target = target_new
            self._lam_all = lam_new
            if self._rf_on:
                self._rf.copy_(rf_new)
            frames = list(range(k))
        kp, kd = self.kp_t.expand(self.nworld, nu), self.kd_t.expand(self.nworld, nu)
        lam_p, lam_d = self._lam_all[:, :self._m], self._lam_all[:, self._m:]

        def run_frame(i):
            j = (self._hold_ctr % k) if i is None else torch.full_like(self._hold_ctr, i)      # frame in the decision
            cols = j.unsqueeze(1) * m1 + torch.arange(m1, device=self.device)                   # (nworld, m1)
            self._lam_cur[:, :m1] = torch.gather(lam_p, 1, cols)
            self._lam_cur[:, m1:] = torch.gather(lam_d, 1, cols)
            if self.cuda_graph:
                self._substeps_graph(action[:, :nu], kp, kd, target)
            else:
                self._substeps_body(action[:, :nu], kp, kd, target, qpos_t, qvel_t, ctrl_t)

        frame_next = self._advance(frames, run_frame)
        reward, metrics = self._reward(frame_next)
        root_h, ref_h = self._qpos()[:, 1], self.ref_qpos_gpu[frame_next][:, 1]
        method_fall = (root_h < ref_h - self._root_drop) & (self._ep_step > 1)
        return self._after_step(frame_next, reward, metrics, method_fall)
