"""GainMapEnv: the ImpedanceMimic recipe with learned gains under stable PD or implicit damping (VariantEnv,
env_variants.py), and with a selectable map from action to gains. Targets, reward, observations and the GRF estimator
stay those of ImpedanceMimic.

train_gainmap.py / validate_gainmap.py install GainMapEnv in place of env.WarpMimicEnv and then run rl/train.py /
rl/validation/validate.py.

env.gain_map
  exp     ImpedanceMimic's own map, including its gain lag, with pd_integrator stable_pd or implicit_damping
          (rl/configs/impedancemimic_stable_*.yaml and impedancemimic_implicit_*.yaml).
  simpoe  meta-PD: one scale per PD step shared by all joints, separate for kp and kd. Eq. 14 of SimPoE (Yuan et al.
          2021), in the form of UHC's meta_pd (ZhengyiLuo/UHC humanoid_im.py compute_torque): k = (a + 1) k0.
          Action = nu targets + 2 n_substeps scales. SimPoE's residual root force is left out.
  regail  per-joint kp and kd, each mapped linearly from [-1, 1] to [0, k_max] (ReGAIL, Boursin et al. 2024, Sec. 3.1),
          k_max = 2 k0 since its fixed-gain ablation sits at half the maximum. Action = 3 nu, as ImpedanceMimic. The
          adversarial objective is left out.

simpoe and regail run on stable PD (Tan et al. 2011), which UHC and RFC use for this gain action. They need
gain_tau_act 0: neither method has ImpedanceMimic's gain lag. Implicit damping with learned gains writes the current
k^d into dof_damping before each physics block, so that the integrator solves (M + h D) with the gains of this action.
"""
from __future__ import annotations

import torch
import warp as wp
from mujoco_warp._src import smooth as _smooth

from env_variants import VariantEnv

_MAPS = ('simpoe', 'regail', 'exp')


class GainMapEnv(VariantEnv):
    """VariantEnv with impedance actuation and the config key gain_map, see the module docstring."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, *args, **kwargs):
        self.gain_map = str(cfg.get('gain_map', ''))
        if self.gain_map not in _MAPS:
            raise ValueError(f'gain_map must be one of {_MAPS}, got {self.gain_map!r}')
        integrator = str(cfg.get('pd_integrator', ''))
        if self.gain_map == 'exp':
            if integrator not in ('stable_pd', 'implicit_damping'):
                raise ValueError('gain_map exp needs pd_integrator stable_pd or implicit_damping')
        elif integrator != 'stable_pd' or float(cfg.get('gain_tau_act', 0.0)) != 0.0:
            raise ValueError('simpoe and regail need pd_integrator: stable_pd and gain_tau_act: 0')
        super().__init__(mj_model, ref, bw, cfg, nworld, *args, **kwargs)
        if self.actuation != 'impedance' or self.kd_crit_t is not None or self.scheduled_gains:
            raise ValueError('GainMapEnv needs impedance actuation without gain caps or scheduled gains')
        self._gls_p = self.gain_log_scale
        self._gls_d = self.gain_log_scale if self.gain_log_scale_kd is None else self.gain_log_scale_kd
        m = self.n_substeps
        if self.gain_map == 'simpoe':
            self.action_size = self.nu + 2 * m
            self._lam = torch.ones(nworld, 2 * m, device=self.device)
        print(f'[gain_map] {self.gain_map}: action {self.action_size}, {m} PD steps per action', flush=True)

    def _init_integrator(self, mj_model, nworld):
        actuation, self.actuation = self.actuation, 'pd_fixed'     # only to pass the parent's actuation check
        try:
            super()._init_integrator(mj_model, nworld)
        finally:
            self.actuation = actuation
        if self.pd_integrator == 'implicit_damping':
            self._t_damp = wp.to_torch(self.wm.dof_damping)        # (nworld, nv), stable address for the capture
            self._damp0 = (self._t_damp[:, self.act_vla_t] - self._kd_world).clone()

    def step(self, action):
        """Convert the action of the selected gain map into the parent's impedance action (nu k^p residuals, nu k^d
        residuals, nu targets) and step."""
        nu = self.nu
        if self.gain_map == 'exp':
            return super().step(action)
        if self.gain_map == 'simpoe':
            self._lam.copy_(action[:, nu:] + 1.0)
            zero = torch.zeros(self.nworld, 2 * nu, device=action.device)
            return super().step(torch.cat([zero, action[:, :nu]], dim=1))
        lp = torch.log((action[:, :nu] + 1.0).clamp(min=1e-6)) / self._gls_p      # exp(gls a') = a + 1 in the parent
        ld = torch.log((action[:, nu:2 * nu] + 1.0).clamp(min=1e-6)) / self._gls_d
        return super().step(torch.cat([lp, ld, action[:, 2 * nu:]], dim=1))

    def _substeps_body(self, action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref=None, ff=None, root_ref=None):
        """The parent's physics block with the gains of this action. The simpoe map runs its own stable PD solve, with
        the meta-PD scales of each physics step."""
        if self.pd_integrator == 'implicit_damping':
            self._t_damp[:, self.act_vla_t] = self._damp0 + kd
            self._kd_world.copy_(kd)                               # joint_torque() returns ctrl - k^d qd
        if self.gain_map != 'simpoe':
            return super()._substeps_body(action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref, ff, root_ref)
        lim, m = self.ctrl_limit_t, self.n_substeps
        for i in range(m):
            kp_i = kp * self._lam[:, i:i + 1]
            kd_i = kd * self._lam[:, m + i:m + i + 1]
            q = qpos_t[:, self.act_qpa_t]
            v = qvel_t[:, self.act_vla_t]
            e = q + self._h * v - target
            self._t_rhs.copy_(self._t_con + self._t_pas - self._t_bias)
            self._t_rhs[:, self.act_vla_t] += -kp_i * e - kd_i * (v - qd_ref)
            self._t_Mp.copy_(self._t_M)
            self._t_Mp[:, self._spd_diag_all] += self._spd_hD
            self._t_Mp[:, self._spd_diag] += self._h * kd_i
            _smooth.factor_solve_i(self.wm, self.wd, self._spd_M, self._spd_L, self._spd_D, self._spd_qdd, self._spd_rhs)
            ctrl = (-kp_i * e - kd_i * (v + self._h * self._t_qdd[:, self.act_vla_t] - qd_ref)).clamp(-lim, lim)
            ctrl_t.copy_(ctrl)
            self._mjwarp.step(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)
