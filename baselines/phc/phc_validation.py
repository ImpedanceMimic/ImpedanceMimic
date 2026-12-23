"""Scoring of the PHC and SimPoE ports with the benchmark evaluator (rl/validation/validate.py).

The evaluator runs unchanged. Three of its functions are replaced for these ports: the environment builder, the policy
loader and the torque recorded for the torque metrics.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
for _p in (_REPO, os.path.join(_REPO, 'rl'), os.path.join(_REPO, 'rl', 'validation'), _HERE):
    sys.path.insert(0, _p)
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')


def install(env_class):
    """Return the evaluator module, set up to build `env_class` and to load the actor of these ports."""
    import torch
    import warp as wp

    import validate
    from env_phc import precompute_ref_bodies, tracked_body_ids

    def build_env(cfg, mj_model, ref, bw, device='cuda', nworld=1, gain_ref_model=None):
        # As validate.build_env: the training-only pelvis perturbation and estimate noise are off at scoring time.
        env_cfg = dict(cfg['env'], perturb_bw=0.0, grf_res_obs_noise=0.0, grf_res_obs_bias=0.0)
        # One reference frame per env.step; the action is applied at each policy decision and held in between.
        env_cfg['phc_step_mode'] = 'frame'
        # Termination at scoring time: 0 = the benchmark rule (fall height and divergence only).
        env_cfg['phc_term_dist'] = float(env_cfg.get('phc_term_dist_eval', 0.0))
        body_ids, _ = tracked_body_ids(mj_model)
        ref_bodies = precompute_ref_bodies(mj_model, ref, body_ids)
        return env_class(mj_model, ref, bw, env_cfg, nworld=nworld,
                         device=device, gain_ref_model=gain_ref_model, ref_bodies=ref_bodies)

    def load_policy_from_ckpt(cfg, obs_size, act_size, ckpt_path, device='cuda'):
        from networks_phc import Actor, RunningMeanStd
        dev = torch.device(device)
        net = cfg['networks']
        policy = Actor(obs_size, act_size, units=tuple(net['actor']), activation=net['activation'],
                       sigma_init=float(net['sigma_init'])).to(dev)
        obs_norm = RunningMeanStd((obs_size,)).to(dev)
        state = torch.load(ckpt_path, map_location=dev)
        policy.load_state_dict(state['policy'])
        obs_norm.load_state_dict(state['obs_norm'])
        policy.eval()
        return policy, obs_norm

    validate.build_env = build_env
    validate.load_policy_from_ckpt = load_policy_from_ckpt
    # The torque metrics of these ports are computed on the actuator command, as in the paper.
    validate._scored_torque = lambda env: wp.to_torch(env.wd.ctrl)
    return validate
