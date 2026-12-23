"""Score a run trained with train_variant.py: rl/validation/validate.py with VariantEnv (env_variants.py) in place of
WarpMimicEnv. Same arguments as validate.py.

With env.policy_rate_factor F > 1 the environment takes F policy queries inside each 100 Hz step, so rollout_batched
hands it the policy.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / 'rl' / 'validation'), str(REPO / 'rl'), str(REPO), str(HERE)]
import env                                # noqa: E402
from env_variants import VariantEnv       # noqa: E402

env.WarpMimicEnv = VariantEnv
VariantEnv.eval_composite = True
import validate                           # noqa: E402

assert validate.WarpMimicEnv is VariantEnv
_rollout = validate.rollout_batched


def rollout_batched(e, policy, obs_norm, episodes):
    e._eval_policy = (policy, obs_norm)
    return _rollout(e, policy, obs_norm, episodes)


validate.rollout_batched = rollout_batched
validate.main()
