"""Train PHC on the ImpedanceMimic reward: phc_trainer.py with PHCOursEnv (env_phc_our_reward.py) as environment.

    python baselines/phc/train_phc_our_reward.py --config phc_our_reward_seen --seed 0

Same arguments as phc_trainer.py. The config must set env.phc_reward: ours, env.rewards, env.phc_pd_integrator and
env.phc_term_rule, so that a run never falls back to PHC's own reward or to the defaults of PHCEnv.
"""
import os
import runpy
import sys

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
for p in (_REPO, os.path.join(_REPO, 'rl'), _HERE):
    sys.path.insert(0, p)
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')


def _config_name(argv):
    for i, a in enumerate(argv):
        if a == '--config':
            return argv[i + 1]
        if a.startswith('--config='):
            return a.split('=', 1)[1]
    raise SystemExit('train_phc_our_reward.py: --config is required')


if __name__ == '__main__':
    env_cfg = (yaml.safe_load(open(os.path.join(_HERE, 'configs', f'{_config_name(sys.argv[1:])}.yaml'))) or {}).get('env', {})
    for k in ('phc_pd_integrator', 'phc_term_rule', 'phc_reward', 'rewards'):
        if k not in env_cfg:
            raise SystemExit(f'train_phc_our_reward.py: config must set env.{k}')
    if env_cfg['phc_reward'] != 'ours':
        raise SystemExit('train_phc_our_reward.py: env.phc_reward must be ours')
    import env_phc
    import env_phc_our_reward
    env_phc.PHCEnv = env_phc_our_reward.PHCOursEnv
    sys.argv[0] = os.path.join(_HERE, 'phc_trainer.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
