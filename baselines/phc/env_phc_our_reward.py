"""PHCOursEnv: the PHC baseline (PHCImplEnv, env_phc_implicit.py) trained on the ImpedanceMimic reward
(configs/phc_our_reward_seen.yaml, configs/phc_our_reward_unseen.yaml).

PHC's task reward (imitation kernels + power term) is replaced by WarpMimicEnv._compute_reward (rl/env.py) with the
reward keys of the ImpedanceMimic configuration: imitation_full, ee, grf_cop, grf_shear, the root low-pass term and the
reward schedule. Everything else stays PHC: observation, absolute PD targets, inertia-scaled gains, termination, PMCP
curriculum, AMP discriminator with the upstream weights r = 0.5 r_task + 0.5 r_disc, networks and PPO.

train_phc_our_reward.py installs PHCOursEnv as env_phc.PHCEnv before it runs phc_trainer.py. Scoring uses
validate_phc.py, which builds PHCImplEnv: observation and actuation are identical, and the reward is not used.
"""
from __future__ import annotations

import numpy as np
import torch

import env_simpoe
import env_phc_implicit


class PHCOursEnv(env_phc_implicit.PHCImplEnv, env_simpoe._RewardPassThrough):
    """MRO: PHCOursEnv, PHCImplEnv, PHCEnv, _RewardPassThrough, WarpMimicEnv. PHCEnv blanks env.rewards before building
    WarpMimicEnv; _RewardPassThrough puts them back (as for SimPoEEnv), so the reward buffers are built."""

    def __init__(self, mj_model, ref, bw, cfg, nworld, device='cuda', ref_bodies=None, subject_models=None, **kw):
        if str(cfg.get('phc_reward', 'own')) != 'ours':
            raise ValueError('PHCOursEnv needs env.phc_reward: ours')
        self._native_rewards = dict(cfg['rewards'])
        super().__init__(mj_model, ref, bw, cfg, nworld, device=device, ref_bodies=ref_bodies,
                         subject_models=subject_models, **kw)
        assert self.cfg.get('rewards') == self._native_rewards, (self.cfg.get('rewards'), self._native_rewards)
        print(f'[phc_ours] reward ours {sorted(self._native_rewards.items())} root_lp_w={self.root_lp_w}', flush=True)

    def _phc_reward(self, frames):
        """Our reward, as env_simpoe._NativeBase._our_reward_terms: one reward spans a decision (k frames), so the root
        low-pass EMA rate is set to that interval and continuing episodes are marked as advancing by one frame.
        Returns (reward (nworld,), metrics dict) like PHCEnv._phc_reward."""
        if self.root_lp_w > 0.0:
            dt = self.ctrl_dt * (1 if self._frame_mode else self._k)
            self._lp_beta = 1.0 - float(np.exp(-dt / self.root_lp_tau))
            self._vbar_prev_frame.copy_(torch.where(self._phc_ep_step > 1, frames - 1, frames))
        return self._compute_reward(self._qpos(), self._qvel(), frames)
