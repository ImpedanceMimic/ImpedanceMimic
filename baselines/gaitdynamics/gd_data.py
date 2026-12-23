"""
Stage 1 of the GaitDynamics baseline (Tan et al.; upstream repository
stanfordnmbl/GaitDynamics): canonical h5 clip -> GaitDynamics model states.
Replicates what the upstream b3d loader does (data/addb_dataset.py::
MotionDataset.load_addb + model/utils.py) on the clips of the paper's dataset
(CLIPS in lib/paths.py). Needs numpy, scipy, mujoco and h5py, not torch.

Per clip (upstream step in brackets):
  1. states = [q (23 OpenSim dofs), F_r, CoP_r, F_l, CoP_l] in OpenSim world
     axes (y up). Forces stay in the BW units of the h5 (BW = grf_norm_mass * g,
     the force-plate-calibrated body weight that the RL methods use). Upstream
     uses N per kg of the same plate-calibrated mass, a global constant factor
     that the MinMax normaliser removes.              [load_addb: poses/forces/cops]
  2. lumbar flag: |mean(lumbar_rotation)| > 45 deg      [is_lumbar_rotation_reasonable]
  3. normed CoP = (CoP - calcn_origin) * Fy / height_m, zeroed below 20 N. The
     calcaneus origin comes from MuJoCo forward kinematics of the subject's own
     fitted model (upstream: nimblephysics FK of the subject's b3d skeleton),
     rotated back to the OpenSim world (the MuJoCo root is the OpenSim world
     turned +90 deg about x, and the pelvis body axes coincide). Wrong-CoP flag:
     more than 0.2 % of stance frames with |CoP - calcn| > 0.3 m.     [norm_cops]
  4. heading alignment: rotate about y so that the median pelvis heading of the
     trial faces +x. Trials whose heading range exceeds 45 deg are flagged.
                                                         [align_moving_direction]
  5. Euler -> 6D (matrix rows), joint angular velocities (upstream formula,
     15 Hz Butterworth), 1-dof joint velocities (15 Hz Butterworth + cubic
     spline derivative per frame), mtp dofs dropped.
                                             [convert_addb_state_to_model_input]
  6. jitter break points on the converted states (positions still in
     pelvis_tx/ty/tz)                                    [divide_jittery_trials]
  7. pelvis_tx/ty/tz -> body-centre velocity / height (10 Hz Butterworth,
     forward difference). The treadmill clips of this dataset are already
     belt-unrolled (pelvis_tx integrates the belt speed), so
     the foot-velocity belt estimate that upstream adds for treadmill trials
     is not needed.                              [guess_vel_and_replace_txtytz]

The training-time exclusions (steps 2, 3, 4, length < window + 2, jitter
division) are only flags here. train_gaitdynamics.py applies them, and
eval_gaitdynamics.py never drops a clip (the RL methods are scored on every
clip of the eval set).

Frame convention: rotating the world-frame `grf`, the pelvis velocity and
`cop - pelvis` by R_y(-heading) gives the h5 fields `grf_local`,
`pelvis_vel_local` and `cop_local`.

Cache: one .npz per clip under $IMPEDANCEMIMIC_SCRATCH/gd_features/<CACHE_VERSION>/
<activity>/<dataset>/<clip>.npz (see clip_cache_path / load_clip_features).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_REPO / 'rl'))
sys.path.insert(0, str(_REPO))
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

from gd_upstream_np import (COP_OSIM_COL_LOC, GRF_OSIM_COL_LOC, JOINTS_3D, MODEL_STATES_COLUMNS,
                            OSIM_DOF_ALL, OSIM_DOF_COLUMNS, align_moving_direction,
                            convert_addb_state_to_model_input, is_lumbar_rotation_reasonable,
                            jitter_break_points, walking_velocity_from_position)

G = 9.81
WINDOW_LEN = 150            # opt.window_len (1.5 s at 100 Hz)
CACHE_VERSION = 'v1'        # bump when anything in clip_to_gd_states changes

# norm_cops / inverse_norm_cops thresholds (newtons, upstream)
STANCE_N = 50.0             # stance_phase = Fy > 50 N (wrong-CoP check)
ZERO_COP_N = 20.0           # grf_thd_to_zero_vector / grf_thd_to_zero_cop
WRONG_COP_M = 0.3
WRONG_COP_RATIO = 0.002


# ── paths and clip lists (through the loaders of the RL pipeline, so the clip sets are identical) ──

def cache_root():
    """Cache root: $IMPEDANCEMIMIC_GD_FEATURES if set, else $IMPEDANCEMIMIC_SCRATCH/gd_features,
    followed by the cache version."""
    from lib import paths
    root = os.environ.get('IMPEDANCEMIMIC_GD_FEATURES')
    return (Path(root) if root else paths.SCRATCH / 'gd_features') / CACHE_VERSION


def clip_cache_path(h5_path: str) -> Path:
    """Feature file of a clip: <cache root>/<activity>/<dataset>/<clip>.npz."""
    p = Path(h5_path)
    return cache_root() / p.parents[1].name / p.parent.name / (p.stem + '.npz')


def load_gd_config(name: str) -> dict:
    """configs/_base.yaml updated with configs/<name>.yaml."""
    import yaml
    with open(_HERE / 'configs' / '_base.yaml') as f:
        base = yaml.safe_load(f) or {}
    with open(_HERE / 'configs' / f'{name}.yaml') as f:
        over = yaml.safe_load(f) or {}
    base.update(over)
    return base


def training_clips(cfg: dict):
    """Training clip list as rl/train.py builds it for the split: the clips of
    cfg['activities'] of every training subject, minus the holdout_clips and the
    exclude_clips of the split. Returns (h5 paths, split)."""
    from reference_np import load_split, trials_for_subject
    split = load_split(cfg['split'])
    out = []
    for subj in split['subjects']:
        h5s = trials_for_subject(subj, cfg['activities'], exclude=split['exclude_clips'])
        held = split['holdout_clips'].get(subj)
        if held:
            all_clips = trials_for_subject(subj, None, exclude=split['exclude_clips'])
            missing = held - {os.path.basename(h) for h in all_clips}
            if missing:
                raise RuntimeError(f'{subj}: {len(missing)} holdout_clips not on disk, e.g. {sorted(missing)[:3]}')
            h5s = [h for h in h5s if os.path.basename(h) not in held]
        out.extend(h5s)
    return out, split


def eval_sets(cfg: dict):
    """The eval sets that rl/validation/validate.py runs for a run trained on the split
    (reference_np.split_eval_protocol): [{subject, trials, name, mode}]."""
    from reference_np import load_split, split_eval_protocol
    split = load_split(cfg['split'])
    return split_eval_protocol(split, cfg['activities'])


# ── forward kinematics of the calcaneus / toes in the OpenSim world ───────────

class _SubjectFK:
    """MuJoCo FK of the subject's fitted model with the root set from the
    OpenSim q (no floor offset, no heading reconstruction) so every body lands
    in the OpenSim world rotated +90 deg about x: os = (x_mj, z_mj, -y_mj)."""

    def __init__(self, lm, subject_key: str):
        import mujoco
        from model_utils import make_subject_model, subject_idx_from_key
        from reference_np import build_qpos_map
        self.mujoco = mujoco
        self.m = make_subject_model(lm, subject_idx_from_key(lm, subject_key))
        self.d = mujoco.MjData(self.m)
        self.free_map, self.coupled = build_qpos_map(self.m, OSIM_DOF_ALL[:23])
        self.bids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
                     for n in ('calcn_r', 'calcn_l', 'toes_r', 'toes_l')]

    def __call__(self, q: np.ndarray):
        """q (T, 23) OpenSim dofs → calcn (T, 2, 3), toes (T, 2, 3) in the OpenSim world."""
        T = len(q)
        qpos = np.zeros((T, self.m.nq), dtype=np.float64)
        for col, adr in self.free_map.items():
            qpos[:, adr] = q[:, col]
        for a1, a2, coef in self.coupled:
            if a2 is not None:
                x = qpos[:, a2]
                qpos[:, a1] = sum(c * x ** k for k, c in enumerate(coef))
        out = np.zeros((T, 4, 3))
        for t in range(T):
            self.d.qpos[:] = qpos[t]
            self.mujoco.mj_kinematics(self.m, self.d)
            out[t] = self.d.xpos[self.bids]
        os_xyz = np.stack([out[..., 0], out[..., 2], -out[..., 1]], axis=-1)   # mj → OpenSim
        return os_xyz[:, :2], os_xyz[:, 2:]


# ── per-clip conversion ───────────────────────────────────────────────────────

def norm_cops(states: np.ndarray, calcn: np.ndarray, mass_kg: float, height_m: float):
    """model/utils.py::norm_cops on BW-unit forces. Returns (states, wrong_cop_flag,
    n_wrong_frames). CoP NaN (foot unloaded, or a source-inconsistent frame) is
    treated as upstream's b3d zero vector: it counts toward the wrong-CoP check
    when loaded, and the normed vector is zero when unloaded."""
    states = np.array(states, dtype=np.float64, copy=True)
    forces = states[:, GRF_OSIM_COL_LOC]
    cops = states[:, COP_OSIM_COL_LOC]
    wrong = False
    n_wrong = 0
    stance_thr = STANCE_N / (mass_kg * G)
    zero_thr = ZERO_COP_N / (mass_kg * G)
    for i_plate in range(2):
        force_vector = forces[:, 3 * i_plate:3 * (i_plate + 1)]
        cop_v = cops[:, 3 * i_plate:3 * (i_plate + 1)]
        vector = cop_v - calcn[:, i_plate]
        stance_phase = force_vector[:, 1] > stance_thr
        bad = np.isnan(vector).any(1) | (np.abs(np.nan_to_num(vector)) > WRONG_COP_M).any(1)
        n_bad = int((bad & stance_phase).sum())
        n_wrong += n_bad
        # upstream: ((|vector[stance]| > 0.3).sum() / 3) > wrong_cop_ratio * T
        if ((np.abs(np.nan_to_num(vector[stance_phase])) > WRONG_COP_M).sum() / 3
                + np.isnan(vector[stance_phase]).any(1).sum()) > WRONG_COP_RATIO * len(stance_phase):
            wrong = True
        normed_vector = np.nan_to_num(vector) * force_vector[:, 1:2] / height_m
        normed_vector[force_vector[:, 1] < zero_thr] = 0
        states[:, COP_OSIM_COL_LOC[3 * i_plate:3 * (i_plate + 1)]] = normed_vector
    return states, wrong, n_wrong


def _convert(states35: np.ndarray, fs: float, height_m: float, dt: float):
    """Steps 5–7 for one (aligned or not) 35-column state array."""
    conv, pos_vec = convert_addb_state_to_model_input(states35, OSIM_DOF_COLUMNS, JOINTS_3D, fs)
    breaks = jitter_break_points(conv, MODEL_STATES_COLUMNS, dt)
    conv[:, 0:3] = walking_velocity_from_position(conv[:, 0:3], fs, height_m)
    return conv.astype(np.float32), breaks, pos_vec


def clip_to_gd_states(h5_path: str, fk: _SubjectFK) -> dict:
    """Steps 1-7 for one clip. Returns the content of its feature file: states (T, 63), rot_mat,
    breaks, missing, calcn / toes (T, 2, 3), cop_os, grf_bw, heading0, states_noalign (large-turn
    clips only) and meta (clip attributes and the training-filter flags)."""
    with h5py.File(h5_path, 'r') as f:
        q = f['q'][:].astype(np.float64)
        grf = f['grf'][:].astype(np.float64)
        cop = f['cop'][:].astype(np.float64)
        heading = f['heading'][:].astype(np.float64)
        a = dict(f.attrs)
        dof_names = [n.decode() if isinstance(n, bytes) else str(n) for n in a['dof_names']]
    assert dof_names == OSIM_DOF_ALL[:23], f'{h5_path}: dof order {dof_names}'
    T = len(q)
    dt = float(a.get('dt', 0.01))
    fs = 1.0 / dt
    height_m = float(a['height_m'])
    mass_kg = float(a.get('grf_norm_mass', a['body_mass']))   # plate-calibrated mass (BW of the RL methods)
    missing = np.isnan(grf).any(1)                              # upstream probably_missing
    grf0 = np.nan_to_num(grf)

    calcn, toes = fk(q)                                         # (T, 2, 3) OpenSim world
    states = np.concatenate([q, grf0[:, 0:3], cop[:, 0:3], grf0[:, 3:6], cop[:, 3:6]], axis=1)  # (T, 35)
    bad_lumbar = not is_lumbar_rotation_reasonable(states, OSIM_DOF_COLUMNS)
    states, bad_cop, n_wrong_cop = norm_cops(states, calcn, mass_kg, height_m)

    aligned, rot_mat = align_moving_direction(states, OSIM_DOF_COLUMNS, exclude_trial_with_large_angle_diff=True)
    large_turn = aligned is False
    if large_turn:
        aligned, rot_mat = align_moving_direction(states, OSIM_DOF_COLUMNS, exclude_trial_with_large_angle_diff=False)
    conv, breaks, pos_vec = _convert(aligned, fs, height_m, dt)
    out = dict(
        states=conv, rot_mat=rot_mat.astype(np.float64), breaks=np.array(breaks, dtype=np.int64),
        missing=missing, calcn=calcn.astype(np.float32), toes=toes.astype(np.float32),
        cop_os=cop.astype(np.float32), grf_bw=grf.astype(np.float32),
        heading0=np.float64(heading[0]),
    )
    if large_turn:
        # upstream inference keeps such a trial unaligned (rot_mat = identity)
        conv_id, _, _ = _convert(states, fs, height_m, dt)
        out['states_noalign'] = conv_id
    meta = dict(
        path=str(h5_path), dataset=str(a.get('dataset', '')), subject=str(a.get('subject_id', '')),
        subject_key=f"{a.get('dataset', '')}/{a.get('subject_id', '')}",
        activity=str(a.get('activity_main', 'other')), T=int(T), dt=dt, height_m=height_m,
        mass_kg=mass_kg, bw_N=mass_kg * G, treadmill=bool(a.get('treadmill', False)),
        bad_lumbar=bool(bad_lumbar), bad_cop=bool(bad_cop), n_wrong_cop=int(n_wrong_cop),
        large_turn=bool(large_turn), short=bool(T < WINDOW_LEN + 2), n_missing=int(missing.sum()),
        n_breaks=len(breaks), pos_vec=[float(v) for v in pos_vec], cache_version=CACHE_VERSION,
    )
    out['meta'] = meta
    return out


def save_clip_features(h5_path: str, feat: dict):
    p = clip_cache_path(h5_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in feat.items() if k != 'meta'}
    np.savez_compressed(str(p) + '.tmp.npz', meta=json.dumps(feat['meta']), **arrays)
    os.replace(str(p) + '.tmp.npz', str(p))


def load_clip_features(h5_path: str) -> dict:
    with np.load(clip_cache_path(h5_path)) as z:
        out = {k: z[k] for k in z.files if k != 'meta'}
        out['meta'] = json.loads(str(z['meta']))
    return out


def build_cache(h5_paths, fm_id: str, material_run: str, overwrite: bool = False, log_every: int = 200):
    """Convert every clip that is not cached yet. Clips are grouped by subject, so that each
    fitted model is built once. Returns the tally of the filter flags."""
    from model_utils import load_canonical
    from reference_np import _subject_key_from_h5
    lm = load_canonical(fm_id, material_run)
    todo = [h for h in h5_paths if overwrite or not clip_cache_path(h).exists()]
    print(f'[gd_features] {len(h5_paths)} clips, {len(todo)} to convert '
          f'→ {cache_root()}', flush=True)
    by_subj: dict[str, list] = {}
    for h in todo:
        by_subj.setdefault(_subject_key_from_h5(h), []).append(h)
    n = 0
    flags = dict(bad_lumbar=0, bad_cop=0, large_turn=0, short=0, n_breaks=0, n_missing=0)
    for subj, hs in by_subj.items():
        fk = _SubjectFK(lm, subj)
        for h in hs:
            feat = clip_to_gd_states(h, fk)
            save_clip_features(h, feat)
            m = feat['meta']
            for k in ('bad_lumbar', 'bad_cop', 'large_turn', 'short'):
                flags[k] += int(m[k])
            flags['n_breaks'] += m['n_breaks']
            flags['n_missing'] += m['n_missing']
            n += 1
            if n % log_every == 0:
                print(f'[gd_features] {n}/{len(todo)}  flags so far {flags}', flush=True)
    print(f'[gd_features] done: {n} converted; flags {flags}', flush=True)
    return flags
