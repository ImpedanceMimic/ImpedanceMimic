"""Single source of truth for data paths.

The data root is machine-specific configuration (an environment variable, or machine.env at the repository root).
The tree layout below is code, shared by every machine: other modules take their data paths from here instead of
building them from string literals.

Resolution order: $IMPEDANCEMIMIC_DATA, then machine.env, else an error. $IMPEDANCEMIMIC_SCRATCH (the output root)
is resolved the same way and defaults to the data root.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _machine_env():
    """KEY=VALUE entries of machine.env at the repository root ({} when the file is missing). `~` and environment
    variables in the values are expanded."""
    f = REPO / 'machine.env'
    if not f.is_file():
        return {}
    out = {}
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        out[k.strip()] = os.path.expandvars(os.path.expanduser(v.strip()))
    return out


_ENV = _machine_env()


def _resolve(key, default=None):
    """The environment variable `key`, else its machine.env entry, else `default`."""
    return os.environ.get(key) or _ENV.get(key) or default


_data = _resolve('IMPEDANCEMIMIC_DATA')
if _data is None:
    raise RuntimeError(
        'IMPEDANCEMIMIC_DATA is not set. Export it, or copy machine.env.example '
        f'to {REPO}/machine.env and edit the path.')

DATA = Path(_data)
# output root for runs and derived tables; defaults to DATA
SCRATCH = Path(_resolve('IMPEDANCEMIMIC_SCRATCH', _data))

# Body models used for the videos of rl/validation/validate.py (bone meshes), one XML per subject.
XML_SIMPLIFIED = DATA / 'xml_simplified'
# Motion clips: clips/<activity>/<Dataset>/<clip>.h5
CLIPS = DATA / 'clips'


# Simulation body models: xml_train/<foot model id>[_<variant>]/{canonical.xml, subject_params.npz, meta.json}
def xml_train(foot_model):
    return DATA / 'xml_train' / foot_model


# Fitted parameters of the foot contact model; they live in the repository.
def contact_fit(foot_model, run_id):
    return REPO / 'contact_model' / 'contact_fit' / foot_model / run_id


def run_dir(config, run_id):
    return SCRATCH / 'runs' / config / run_id


# Derived analysis tables (e.g. the cycle-segmented traces of baselines/gain_schedule).
def analysis(batch):
    return SCRATCH / 'analysis' / batch
