"""Train the SimPoE port: phc_trainer.py with SimPoEEnv as environment and ppo_simpoe.train as optimizer.

Same arguments as phc_trainer.py. The actor's log standard deviation is trainable when networks.learn_sigma is set,
and capped at networks.sigma_max_log when that key is given.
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


def _merged(name):
    def dm(a, b):
        out = dict(a)
        for k, v in b.items():
            out[k] = dm(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return out
    base = yaml.safe_load(open(os.path.join(_HERE, 'configs', '_base.yaml')))
    return dm(base, yaml.safe_load(open(os.path.join(_HERE, 'configs', f'{name}.yaml'))) or {})


if __name__ == '__main__':
    argv = sys.argv[1:]
    name = argv[argv.index('--config') + 1]
    cfg = _merged(name)
    if cfg['env'].get('native_method') != 'simpoe':
        raise SystemExit(f'train_simpoe.py: {name} must set env.native_method: simpoe')
    import env_phc
    import env_simpoe
    import networks_phc
    import ppo_phc
    import ppo_simpoe
    env_phc.PHCEnv = env_simpoe.SimPoEEnv
    ppo_phc.train = ppo_simpoe.train
    learn = bool(cfg['networks'].get('learn_sigma', False))
    smax = cfg['networks'].get('sigma_max_log')
    if learn or smax is not None:
        import torch
        _Actor = networks_phc.Actor

        class Actor(_Actor):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.sigma.requires_grad_(learn)

            def forward(self, obs):
                mu = self.mu(self.trunk(obs))
                ls = self.sigma if smax is None else self.sigma.clamp(max=float(smax))
                return mu, torch.exp(ls).expand_as(mu)
        networks_phc.Actor = Actor
    print(f'[train_simpoe] {name}: learn_sigma {learn}, sigma_max_log {smax}', flush=True)
    sys.argv[0] = os.path.join(_HERE, 'phc_trainer.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
