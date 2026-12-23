"""
Eight-sphere foot contact model, building on the contact spheres of Falisse et al. 2019 (PredSim).

Sphere layout per foot, body-local frame (x = forward, y = up):
  The calcn and toes bodies share local z = world -Y:
    right foot: z > 0 = lateral,  z < 0 = medial
    left  foot: z > 0 = medial,   z < 0 = lateral
  The left-foot specs negate z from the right-foot reference.

Of the eight spheres, six sit on calcn and two on toes. Positions follow Falisse 2019, Table S1, with two calcn
spheres added for medio-lateral coverage:

  heel_lat  (0.0100, -0.0219, +0.0210)  posterolateral heel, the heel-strike site. 26 mm from 'heel' at
            r = 32 mm, so the pair overlaps and acts as one wider heel pad (geoms of the same body never
            collide).
  met3      (0.1450, -0.0219, +0.0120)  centre of the metatarsal-head line, 4 mm anterior of the met1-met5
            midpoint.

Geom name prefix: cf_r_* / cf_l_*
"""
from __future__ import annotations
import numpy as np

VERSION = 1
RADIUS = 0.032  # m

# Initial MuJoCo material parameters (Falisse 2019 / PredSim defaults). rl/model_utils.py replaces the solref time
# constant with the fitted one (contact_model/contact_fit/<fm_id>/<run_id>/theta.json) when it loads a model, and
# the env.solref_tc option overrides it when an environment is built.
SOLREF   = [0.005, 1.0]       # 5 ms time constant, critically damped
SOLIMP   = [0.9, 0.95, 0.001, 0.5, 2.0]
# Sliding friction μ = 1.0: the measured shear / normal force demand peaks at 0.78 over the trials
# (99th percentile per trial, reached in lateral tasks), so 1.0 leaves a 1.28x margin and the
# model does not slip where the human did not. Torsional and rolling friction: no free-moment
# data bounds them, so the PredSim defaults are kept.
FRICTION = [1.0, 0.8, 0.005]  # slide, torsion, roll
CONDIM   = 6                  # full elliptic cone (normal + tangential + torsional + rolling)

# Right-foot reference positions (body-local).
_R_CALCN: dict[str, tuple[float, float, float]] = {
    'heel':     ( 0.0019, -0.0219, -0.0038),
    'midfoot':  ( 0.0662, -0.0219,  0.0264),
    'met5':     ( 0.1330, -0.0219,  0.0516),
    'met1':     ( 0.1484, -0.0219, -0.0287),
    'heel_lat': ( 0.0100, -0.0219,  0.0210),
    'met3':     ( 0.1450, -0.0219,  0.0120),
}
_R_TOES: dict[str, tuple[float, float, float]] = {
    'hallux': (0.0600, -0.0214, -0.0188),
    'lattoe': (0.0450, -0.0214,  0.0619),
}


def sphere_specs(side: str) -> list[dict]:
    """
    Placement specs of the spheres of one foot: the calcn spheres, then the toes spheres.

    Returns a list of dicts {name, body, pos: np.ndarray(3,) body-local in metres, radius}.
    side: 'r' or 'l'
    """
    assert side in ('r', 'l'), f"side must be 'r' or 'l', got {side!r}"
    sz = 1.0 if side == 'r' else -1.0
    prefix = f'cf_{side}_'
    specs = []
    for name, (x, y, z) in _R_CALCN.items():
        specs.append(dict(name=f'{prefix}{name}', body=f'calcn_{side}',
                          pos=np.array([x, y, z * sz]), radius=RADIUS))
    for name, (x, y, z) in _R_TOES.items():
        specs.append(dict(name=f'{prefix}{name}', body=f'toes_{side}',
                          pos=np.array([x, y, z * sz]), radius=RADIUS))
    return specs


def all_sphere_specs() -> list[dict]:
    """Placement specs of both feet, right foot first."""
    return sphere_specs('r') + sphere_specs('l')


def contact_geom_names(side: str | None = None) -> list[str]:
    """Names of all injected contact geoms, optionally filtered by side."""
    sides = [side] if side in ('r', 'l') else ['r', 'l']
    return [s['name'] for sd in sides for s in sphere_specs(sd)]
