#!/usr/bin/env python
"""Run rl/validation/validate.py on an embodiment variant for the policies trained with GainMapEnv (learned gains
with a selectable map from action to gains, baselines/action_variants/env_gainmaps.py). It combines
baselines/action_variants/validate_gainmap.py (GainMapEnv in place of WarpMimicEnv) with emb_runtime.activate(body),
the redirection that validate_embodiment.py uses. Same arguments as validate_embodiment.py:

    python embodiments/validate_embodiment_gainmap.py --body g1 --runs <run directories> --no-html --no-video
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, 'baselines', 'action_variants'))
import emb_runtime                        # noqa: E402  (puts rl, rl/validation, the repo on sys.path)
import env                                # noqa: E402
from env_gainmaps import GainMapEnv       # noqa: E402

if __name__ == '__main__':
    env.WarpMimicEnv = GainMapEnv         # before validate is imported (emb_runtime.activate imports it)
    body, rest = emb_runtime.pop_body(sys.argv[1:])
    meta, validate = emb_runtime.activate(body)
    assert validate.WarpMimicEnv is GainMapEnv, 'validate was imported before the GainMapEnv swap'
    sys.argv = [validate.__file__] + rest
    validate.main()
