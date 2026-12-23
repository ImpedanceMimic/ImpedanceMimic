"""Train the Fixed-PD and Torque variants: rl/train.py with VariantEnv (env_variants.py) in place of WarpMimicEnv.

    python baselines/action_variants/train_variant.py --config fixed_pd_stable_seen --seed 0

Same arguments as rl/train.py.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / 'rl'), str(REPO), str(HERE)]
import env                                # noqa: E402
from env_variants import VariantEnv       # noqa: E402

env.WarpMimicEnv = VariantEnv
sys.argv[0] = str(REPO / 'rl' / 'train.py')
runpy.run_path(sys.argv[0], run_name='__main__')
