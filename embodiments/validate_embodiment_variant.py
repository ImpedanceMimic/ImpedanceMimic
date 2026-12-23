#!/usr/bin/env python
"""Run rl/validation/validate.py on an embodiment variant for the Fixed-PD policies trained with stable PD or implicit
damping. It combines baselines/action_variants/validate_variant.py (VariantEnv in place of WarpMimicEnv, with its
composite evaluation step and rollout hook) with emb_runtime.activate(body), the redirection that
validate_embodiment.py uses. These runs cannot go through validate_embodiment_gainmap.py: GainMapEnv requires
impedance actuation and a gain_map key. Same arguments as validate_embodiment.py:

    python embodiments/validate_embodiment_variant.py --body g1 --runs <run directories> --no-html --no-video
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, 'baselines', 'action_variants'))
import emb_runtime                        # noqa: E402  (puts rl, rl/validation, the repo on sys.path)
import env                                # noqa: E402
from env_variants import VariantEnv       # noqa: E402

if __name__ == '__main__':
    env.WarpMimicEnv = VariantEnv         # before validate is imported (emb_runtime.activate imports it)
    VariantEnv.eval_composite = True      # as in validate_variant.py
    body, rest = emb_runtime.pop_body(sys.argv[1:])
    meta, validate = emb_runtime.activate(body)
    assert validate.WarpMimicEnv is VariantEnv, 'validate was imported before the VariantEnv swap'
    _rollout = validate.rollout_batched

    def rollout_batched(e, policy, obs_norm, episodes):       # as in validate_variant.py (for policy_rate_factor > 1)
        e._eval_policy = (policy, obs_norm)
        return _rollout(e, policy, obs_norm, episodes)

    validate.rollout_batched = rollout_batched
    sys.argv = [validate.__file__] + rest
    validate.main()
