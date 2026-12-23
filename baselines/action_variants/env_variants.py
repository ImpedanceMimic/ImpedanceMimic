"""
VariantEnv: WarpMimicEnv (rl/env.py) with a selectable PD integration scheme and policy rate, for the Fixed-PD and
Torque variants. Each option is selected by a config key. With none of them set, VariantEnv takes the parent's code
path.

train_variant.py / validate_variant.py install VariantEnv in place of env.WarpMimicEnv and then run rl/train.py /
rl/validation/validate.py.

env.pd_integrator (Fixed-PD; GainMapEnv in env_gainmaps.py extends it to learned gains)
  explicit          explicit PD: tau(t) applied as an explicit force at every physics step h (parent code).
  implicit_damping  the velocity term is integrated implicitly. k^d goes into model dof_damping, which the MuJoCo Euler
                    integrator solves as (M + h D) qacc = ..., and the actuator force keeps the spring and +k^d qd*.
  stable_pd         Tan, Liu, Turk 2011 (IEEE CG&A 31(4)): tau = -Kp(q + h qd - qbar) - Kd(qd + h qdd - qd*), with
                    qdd = (M + h Kd + h D)^-1 (-C - Kp(q + h qd - qbar) - Kd(qd - qd*) + tau_ext), tau_ext = passive +
                    constraint. D = the model's passive dof_damping, which MuJoCo's Euler step already solves
                    implicitly, so that qdd is the acceleration the simulator integrates. Tan's formula is the case
                    D = 0.

env.policy_rate_factor F (default 1; Torque only)
  The policy acts F times per 10 ms reference frame (F = 5: 500 Hz, one physics step per action). The reference is
  splined up to the policy rate, the GRF estimator stays the 100 Hz estimator (its windows are in 100 Hz frames) and is
  interpolated, and the per-step reward is divided by F so that returns keep their scale. validate_variant.py runs F
  policy queries inside each 100 Hz step, so that every metric, jerk included, is computed at 100 Hz as for the other
  methods.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline

import env as _env_module
from mujoco_warp._src import smooth as _smooth

_BaseEnv = _env_module.WarpMimicEnv
_INTEGRATORS = ('explicit', 'implicit_damping', 'stable_pd')


def upsample_reference(ref, F: int):
    """Reference at F times the frame rate, segment by segment. Returns (ref_up, helpers) with helpers['hi'] mapping
    each original frame to its frame in ref_up and helpers['lin'] the same linear interpolation for any (N, ...)
    array. Kinematics use a cubic spline (rl/env.py differentiates the foot heights twice, which a piecewise-linear
    signal would turn into spikes at the knots). Forces, torques and CoP are linear, so an unloaded (NaN) CoP stays
    NaN across its frames."""
    N = int(ref.n_frames)
    left = np.asarray(ref.frames_left).astype(np.int64)
    ends = np.flatnonzero(left == 0)
    assert len(ends) and ends[-1] == N - 1, 'frames_left must reach 0 at every segment end'
    starts = np.r_[0, ends[:-1] + 1]
    L = ends - starts + 1
    assert np.all(left[starts] == L - 1), 'frames_left must count down over each segment'
    L_up = (L - 1) * F + 1
    start_up = np.r_[0, np.cumsum(L_up)[:-1]]
    N_up = int(L_up.sum())

    base = np.empty(N_up, dtype=np.int64)      # frame below each new frame
    w = np.empty(N_up, dtype=np.float32)       # weight of the frame above it
    hi = np.empty(N, dtype=np.int64)           # original frame -> new frame
    left_up = np.empty(N_up, dtype=np.int64)
    for a, l, u, lu in zip(starts, L, start_up, L_up):
        j = np.arange(lu)
        base[u:u + lu] = a + j // F
        w[u:u + lu] = (j % F) / F
        hi[a:a + l] = u + np.arange(l) * F
        left_up[u:u + lu] = lu - 1 - j
    above = np.minimum(base + 1, N - 1)

    def lin(x):
        x = np.asarray(x)
        wv = w.reshape((-1,) + (1,) * (x.ndim - 1))
        return (x[base] * (1.0 - wv) + x[above] * wv).astype(x.dtype)

    def spline(x):
        x = np.asarray(x)
        out = np.empty((N_up,) + x.shape[1:], dtype=x.dtype)
        for a, l, u, lu in zip(starts, L, start_up, L_up):
            out[u:u + lu] = CubicSpline(np.arange(l), x[a:a + l], axis=0)(np.arange(lu) / F)
        return out

    is_start = np.zeros(N, dtype=bool)
    is_start[np.asarray(ref.start_frames).astype(np.int64)] = True
    ref_up = ref._replace(
        qpos=spline(ref.qpos), qvel=spline(ref.qvel), xpos=spline(ref.xpos), com=spline(ref.com),
        tau=lin(ref.tau), grf=lin(ref.grf), cop=lin(ref.cop), phase=lin(ref.phase),
        frames_left=left_up.astype(np.asarray(ref.frames_left).dtype),
        start_frames=np.flatnonzero(is_start[base]).astype(np.asarray(ref.start_frames).dtype),
        dt=float(ref.dt) / F, n_frames=N_up,
        anthro=np.asarray(ref.anthro)[base], activity=np.asarray(ref.activity)[base])
    return ref_up, dict(hi=hi, lin=lin, N_up=N_up)


class VariantEnv(_BaseEnv):
    """WarpMimicEnv with the config keys pd_integrator and policy_rate_factor, see the module docstring."""

    eval_composite = False        # set by validate_variant.py: one env.step = F policy queries = one 100 Hz frame

    def __init__(self, mj_model, ref, bw: float, cfg: dict, nworld: int, device: str = 'cuda', nconmax: int = 32,
                 njmax: int = 200, subject_models=None, subject_bws=None, subject_frame_offsets=None, gain_ref_model=None):
        self.pd_integrator = str(cfg.get('pd_integrator', 'explicit'))
        self.F = int(cfg.get('policy_rate_factor', 1))
        if self.pd_integrator not in _INTEGRATORS:
            raise ValueError(f'pd_integrator must be one of {_INTEGRATORS}, got {self.pd_integrator!r}')
        kw = dict(device=device, nconmax=nconmax, njmax=njmax, subject_models=subject_models, subject_bws=subject_bws,
                  subject_frame_offsets=subject_frame_offsets, gain_ref_model=gain_ref_model)
        if self.F == 1:
            super().__init__(mj_model, ref, bw, cfg, nworld, **kw)
        else:
            self._init_upsampled(mj_model, ref, bw, cfg, nworld, kw)
        if self.pd_integrator != 'explicit':
            self._init_integrator(mj_model, nworld)

    # --- Policy rate ---

    def _init_upsampled(self, mj_model, ref, bw, cfg, nworld, kw):
        """Build the parent on the reference upsampled F times. The kinematic GRF and the GRF estimate are computed on
        the 100 Hz reference and interpolated to the policy rate."""
        import grf_residual
        import reference_np
        assert str(cfg.get('actuation')) == 'torque', 'policy_rate_factor is defined for the Torque baseline'
        ref_up, h = upsample_reference(ref, self.F)
        if kw['subject_frame_offsets'] is not None:
            off = np.asarray(kw['subject_frame_offsets'])
            kw['subject_frame_offsets'] = np.r_[h['hi'][off[:-1]], h['N_up']].astype(off.dtype)
        kin, res = reference_np.kinematic_grf, grf_residual.residual_grf
        lo = {}

        def kin_lo(m, _r, **k):
            lo['gk'], lo['wk'] = kin(m, ref, **k)
            return h['lin'](lo['gk']), h['lin'](lo['wk'])

        def res_lo(m, _r, _gk, _wk, **k):
            out, msg = res(m, ref, lo['gk'], lo['wk'], **k)
            return h['lin'](out), msg + f' (100 Hz estimate, interpolated to {self.F}x)'

        reference_np.kinematic_grf, grf_residual.residual_grf = kin_lo, res_lo
        try:
            super().__init__(mj_model, ref_up, bw, cfg, nworld, **kw)
        finally:
            reference_np.kinematic_grf, grf_residual.residual_grf = kin, res
        assert self.n_substeps == 1, f'expected one physics step per action, got {self.n_substeps}'
        self._lo2hi = torch.from_numpy(h['hi']).to(self.device)
        print(f'[policy_rate_factor] {self.F}: {ref.n_frames} -> {ref_up.n_frames} frames, dt {ref_up.dt:.4f} s, '
              f'reward / {self.F}', flush=True)

    def reset_to(self, frame):
        if self.F > 1 and self.eval_composite:                    # the evaluator indexes 100 Hz frames
            frame = self._lo2hi[frame.to(self.device, dtype=torch.long)] if torch.is_tensor(frame) \
                else self._lo2hi[torch.full((self.nworld,), int(frame), dtype=torch.long, device=self.device)]
        return super().reset_to(frame)

    def step(self, action):
        """F = 1: the parent's step. F > 1 in training: one policy step, with the reward divided by F. F > 1 at scoring
        time (eval_composite): F policy steps, i.e. one 100 Hz frame, with the policy queried again between them."""
        if self.F == 1:
            return super().step(action)
        if not self.eval_composite:
            obs, reward, done, info = super().step(action)
            return obs, reward / self.F, done, info
        policy, obs_norm = self._eval_policy
        done_any = trunc_first = None
        for i in range(self.F):
            obs, reward, done, info = super().step(action)
            if done_any is None:
                done_any, trunc_first = done.clone(), info['truncation'].clone()
            else:                                                  # each world's first done decides fall vs clip end
                new = (done > 0.5) & (done_any < 0.5)
                trunc_first = torch.where(new, info['truncation'], trunc_first)
                done_any = torch.maximum(done_any, done)
            if i < self.F - 1:
                with torch.no_grad():
                    action, _ = policy(obs_norm.normalize(obs))
        return obs, reward, done_any, dict(info, truncation=trunc_first, time_out=trunc_first)

    # --- Integrators ---

    def _init_integrator(self, mj_model, nworld):
        """Check the config, then add k^d to dof_damping (implicit_damping) or allocate the buffers of the stable PD
        solve (stable_pd)."""
        for bad, name in ((self.actuation != 'pd_fixed', 'actuation: pd_fixed'), (not self.damp_ref_vel, 'damp_ref_vel'),
                          (self.ff_tau_scale != 0.0, 'no ff_tau_scale'), (self.scheduled_gains, 'no scheduled_gains'),
                          (self.root_anchor_w > 0.0, 'no root anchor'), (self._track_sat, 'no sat_clip reward'),
                          (self._muscle, 'no muscles')):
            if bad:
                raise ValueError(f'pd_integrator {self.pd_integrator} needs {name}')
        self._h = float(mj_model.opt.timestep)
        self._kd_world = self.kd_t.expand(nworld, self.nu).clone()         # (nworld, nu)
        nv = int(self.wm.nv)
        if self.pd_integrator == 'implicit_damping':
            old = wp.to_torch(self.wm.dof_damping)                         # (1 or nworld, nv)
            dmp = old.expand(nworld, nv).clone()
            dmp[:, self.act_vla_t] += self._kd_world
            self.wm.dof_damping = wp.array(dmp.cpu().numpy(), dtype=wp.float32, device=self.wm.dof_damping.device)
            print(f'[implicit_damping] k^d in dof_damping, world 0: {dmp[0, self.act_vla_t[:6]].tolist()}', flush=True)
        else:
            d = self.wd
            dev = d.M.device
            self._spd_M = wp.clone(d.M)
            self._spd_L = wp.empty_like(d.qLD)
            self._spd_D = wp.zeros((nworld, nv), dtype=float, device=dev)
            self._spd_qdd = wp.zeros((nworld, nv), dtype=float, device=dev)
            self._spd_rhs = wp.zeros((nworld, nv), dtype=float, device=dev)
            adr = self.wm.M_rowadr.numpy() + self.wm.M_rownnz.numpy() - 1   # diagonal of each row of the CSR M
            self._spd_diag = torch.from_numpy(adr[self.act_vla_t.cpu().numpy()].astype(np.int64)).to(self.device)
            self._spd_diag_all = torch.from_numpy(adr.astype(np.int64)).to(self.device)            # (nv,)
            self._spd_hD = self._h * wp.to_torch(self.wm.dof_damping).clone()                       # (1 or nworld, nv)
            # stable addresses, made outside any capture (wp.to_torch performs a stream handshake)
            self._t_M, self._t_Mp = wp.to_torch(d.M), wp.to_torch(self._spd_M)
            self._t_rhs, self._t_qdd = wp.to_torch(self._spd_rhs), wp.to_torch(self._spd_qdd)
            self._t_bias = wp.to_torch(d.qfrc_bias)
            self._t_pas = wp.to_torch(d.qfrc_passive)
            self._t_con = wp.to_torch(d.qfrc_constraint)
            print('[stable_pd] Tan 2011, solve (M + h Kd + h D), tau_ext = qfrc_passive + qfrc_constraint', flush=True)

    def _substeps_body(self, action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref=None, ff=None, root_ref=None):
        if self.pd_integrator == 'explicit':
            return super()._substeps_body(action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref, ff, root_ref)
        lim = self.ctrl_limit_t
        for _ in range(self.n_substeps):
            q = qpos_t[:, self.act_qpa_t]
            v = qvel_t[:, self.act_vla_t]
            if self.pd_integrator == 'implicit_damping':
                # Same law and same clip as the explicit PD at the current state. passive() applies -k^d qd and Euler
                # then solves it implicitly, so the actuator adds +k^d qd back: without the clip this is
                # k^p e + k^d qd*.
                ctrl = (kp * (target - q) - kd * (v - qd_ref)).clamp(-lim, lim) + kd * v
            else:
                e = q + self._h * v - target
                self._t_rhs.copy_(self._t_con + self._t_pas - self._t_bias)
                self._t_rhs[:, self.act_vla_t] += -kp * e - kd * (v - qd_ref)
                self._t_Mp.copy_(self._t_M)
                self._t_Mp[:, self._spd_diag_all] += self._spd_hD
                self._t_Mp[:, self._spd_diag] += self._h * kd
                _smooth.factor_solve_i(self.wm, self.wd, self._spd_M, self._spd_L, self._spd_D, self._spd_qdd, self._spd_rhs)
                ctrl = (-kp * e - kd * (v + self._h * self._t_qdd[:, self.act_vla_t] - qd_ref)).clamp(-lim, lim)
            ctrl_t.copy_(ctrl)
            self._mjwarp.step(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)

    def joint_torque(self):
        """The torque the actuator plus its implicit damper applied at the end of the step, so that the evaluator scores
        the same quantity for every integrator. Implicit damping: ctrl - k^d qd(t+1), the force the Euler solve used."""
        if self.pd_integrator == 'implicit_damping':
            return self._ctrl() - self._kd_world * self._qvel()[:, self.act_vla_t]
        return super().joint_torque()
