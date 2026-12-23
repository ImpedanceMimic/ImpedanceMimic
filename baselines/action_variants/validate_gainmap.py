"""Score a run trained with train_gainmap.py: rl/validation/validate.py with GainMapEnv (env_gainmaps.py) in place of
WarpMimicEnv. Same arguments as validate.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / 'rl' / 'validation'), str(REPO / 'rl'), str(REPO), str(HERE)]
import env                                # noqa: E402
from env_gainmaps import GainMapEnv       # noqa: E402

env.WarpMimicEnv = GainMapEnv
import validate                           # noqa: E402

assert validate.WarpMimicEnv is GainMapEnv
validate.main()
