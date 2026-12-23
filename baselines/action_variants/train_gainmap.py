"""Train ImpedanceMimic under stable PD or implicit damping: rl/train.py with GainMapEnv (env_gainmaps.py) in place of
WarpMimicEnv.

    python baselines/action_variants/train_gainmap.py --config impedancemimic_stable_seen --seed 0

Same arguments as rl/train.py.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / 'rl'), str(REPO), str(HERE)]
import env                                # noqa: E402
from env_gainmaps import GainMapEnv       # noqa: E402

env.WarpMimicEnv = GainMapEnv
sys.argv[0] = str(REPO / 'rl' / 'train.py')
runpy.run_path(sys.argv[0], run_name='__main__')
