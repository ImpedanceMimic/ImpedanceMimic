"""PHCImplEnv: PHCEnv (env_phc.py) with implicit-damping PD and the upstream training termination rule. This is the
environment of the PHC baseline (configs/phc_seen.yaml, configs/phc_unseen.yaml).

train_phc.py installs PHCImplEnv as env_phc.PHCEnv before it runs phc_trainer.py, and validate_phc.py builds it through
phc_validation.py. Two env keys select the behaviour, and both default to PHCEnv's:

  phc_pd_integrator  'explicit'          PHCEnv: the PD torque is applied as an explicit force at every physics step.
                     'implicit_damping'  k^d goes into dof_damping, which the MuJoCo Euler step solves implicitly, and
                                         the actuator applies (k^p (qbar - q) - k^d qd).clamp(-lim, lim) + k^d qd. This
                                         is VariantEnv's implicit_damping (baselines/action_variants/env_variants.py)
                                         with qd* = 0, the PD that PHC uses (Isaac Gym position drive, damper toward
                                         zero velocity).
  phc_term_rule      'mean'              PHCEnv: the episode ends when the mean reset-body distance exceeds
                                         phc_term_dist.
                     'any'               upstream training rule (compute_humanoid_im_reset, use_mean = False outside
                                         im_eval): any reset body farther than phc_term_dist.

The control rate is PHCEnv's key phc_ctrl_repeat (3 = 33 Hz). At scoring time phc_validation.py sets phc_term_dist to
phc_term_dist_eval (0 = the benchmark's fall rule) and selects frame mode.
"""
from __future__ import annotations

import torch
import warp as wp

import env_phc

_PHCEnv = env_phc.PHCEnv
_MEAN_RULE = env_phc.phc_terminated
_INTEGRATORS = ('explicit', 'implicit_damping')
_RULES = ('mean', 'any')


def phc_terminated_any(body_pos, ref_pos, term_dist):
    """compute_humanoid_im_reset(use_mean=False): any body with ||p - p_ref|| > d."""
    return (torch.norm(body_pos - ref_pos, dim=-1) > term_dist).any(-1)


class PHCImplEnv(_PHCEnv):
    """PHCEnv with a selectable PD integration (phc_pd_integrator) and termination rule (phc_term_rule)."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, device='cuda', ref_bodies=None, subject_models=None, **kw):
        self.phc_pd_integrator = str(cfg.get('phc_pd_integrator', 'explicit'))
        self.phc_term_rule = str(cfg.get('phc_term_rule', 'mean'))
        if self.phc_pd_integrator not in _INTEGRATORS:
            raise ValueError(f'phc_pd_integrator must be one of {_INTEGRATORS}, got {self.phc_pd_integrator!r}')
        if self.phc_term_rule not in _RULES:
            raise ValueError(f'phc_term_rule must be one of {_RULES}, got {self.phc_term_rule!r}')
        # PHCEnv.step calls the module-level env_phc.phc_terminated: one rule per process (train and eval envs share it)
        rule = phc_terminated_any if self.phc_term_rule == 'any' else _MEAN_RULE
        if env_phc.phc_terminated not in (_MEAN_RULE, rule):
            raise RuntimeError('PHCImplEnv: two instances with different phc_term_rule in one process')
        env_phc.phc_terminated = rule
        super().__init__(mj_model, ref, bw, cfg, nworld, device=device, ref_bodies=ref_bodies,
                         subject_models=subject_models, **kw)
        if self.phc_pd_integrator == 'implicit_damping':
            nv = int(self.wm.nv)
            self._kd_world = self.kd_t.expand(nworld, self.nu).clone()          # (nworld, nu), inertia-scaled k^d
            old = wp.to_torch(self.wm.dof_damping)                              # (1 or nworld, nv), passive damping
            dmp = old.expand(nworld, nv).clone()
            dmp[:, self.act_vla_t] += self._kd_world
            self.wm.dof_damping = wp.array(dmp.cpu().numpy(), dtype=wp.float32, device=self.wm.dof_damping.device)
            chk = wp.to_torch(self.wm.dof_damping)[:, self.act_vla_t] - old.expand(nworld, nv)[:, self.act_vla_t]
            assert torch.allclose(chk, self._kd_world, atol=1e-4), 'dof_damping does not hold k^d'
        print(f'[phc_impl] pd_integrator={self.phc_pd_integrator} term_rule={self.phc_term_rule} '
              f'ctrl_repeat={self._k} term_dist={self._phc_term_dist}'
              + (f' k^d in dof_damping, world 0: {[round(x, 2) for x in self._kd_world[0, :6].tolist()]}'
                 if self.phc_pd_integrator == 'implicit_damping' else ''), flush=True)

    def _substeps_body(self, action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref=None, ff=None, root_ref=None):
        if self.phc_pd_integrator == 'explicit':
            return super()._substeps_body(action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref, ff, root_ref)
        assert qd_ref is None and ff is None and root_ref is None   # PHCEnv: damp toward 0, no feedforward, no anchor
        lim = self.ctrl_limit_t
        for _ in range(self.n_substeps):
            q = qpos_t[:, self.act_qpa_t]
            v = qvel_t[:, self.act_vla_t]
            # passive() applies -k^d qd from dof_damping and the Euler step solves it implicitly, so the actuator adds
            # +k^d qd back. Inside the clip this is k^p (qbar - q). The clip acts on the full PD torque, as in the
            # explicit law.
            ctrl_t.copy_((kp * (target - q) - kd * v).clamp(-lim, lim) + kd * v)
            self._mjwarp.step(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)

    def joint_torque(self):
        """Joint torque applied over the last step. Implicit damping: ctrl - k^d qd(t+1), the torque of the actuator
        plus its implicit damper (as VariantEnv.joint_torque). The scoring of these ports records the actuator
        command instead (phc_validation.py)."""
        if self.phc_pd_integrator == 'implicit_damping':
            return self._ctrl() - self._kd_world * self._qvel()[:, self.act_vla_t]
        return super().joint_torque()
