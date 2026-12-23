"""Reference-motion bank for the Warp environment, stored as numpy arrays.

Reads the clip .h5 files (joint angles, inverse-dynamics torques, ground reaction forces, centre of pressure),
rebuilds the pelvis pose in the simulation world and concatenates the valid segments of all clips into one
`Reference`. Also parses the split files of rl/splits/ (`load_split`, `split_eval_protocol`), builds the
left/right mirror of a reference (`mirror_map`) and a motion-only GRF estimate (`kinematic_grf`).

Conventions:
  qpos, qvel, tau  (N, nq) in the MuJoCo joint order; every joint is 1-DOF, so nq == nv
  grf              (N, 6) in body weights, [forward, up, right] x (right foot, left foot)
  cop              (N, 4) world-frame centre of pressure [r_x, r_y, l_x, l_y], NaN when the foot is unloaded
  frames_left      (N,) frames to the end of the segment; 0 marks the last frame of a segment
"""
from __future__ import annotations

import os
from collections import namedtuple
from pathlib import Path

import h5py
import mujoco
import numpy as np

G = 9.81

Reference = namedtuple('Reference', [
    'qpos', 'qvel', 'tau', 'grf', 'cop', 'xpos', 'phase', 'frames_left',
    'start_frames', 'dt', 'n_frames', 'n_segments',
    'anthro',    # (N, n_bodies) per-frame body-mass fractions (constant per subject)
    'activity',  # (N,) int8 activity id per frame (ACTIVITY_IDS; used by the rsi_activity_balance option)
    'com',       # (N, 3) world whole-body CoM per frame (mj_comPos; used by kinematic_grf)
])
# Activity ids are global (shared across subjects) so merged banks stay consistent.
ACTIVITY_IDS = {'walk': 0, 'stand': 1, 'run': 2, 'lateral': 3, 'flexion': 4, 'jump': 5}
ACTIVITY_OTHER = 6
# cop: (N, 4) world-frame measured CoP [r_x, r_y, l_x, l_y] (z-up world, x forward, y lateral). NaN when the foot
# is unloaded. Built from cop_local (canonical rotation) plus the reconstructed reference root translation.

_EE_BODY_NAMES = ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')


def _precompute_xpos(mj_model, qpos_segs):
    """World positions of the end-effector bodies (calcn_r, toes_r, calcn_l, toes_l) and of the whole-body CoM,
    per frame of every segment. Returns (xpos_list, com_list) with one (L, 4, 3) and one (L, 3) array per segment."""
    import mujoco as _mujoco
    ee_ids = np.array([
        _mujoco.mj_name2id(mj_model, _mujoco.mjtObj.mjOBJ_BODY, n)
        for n in _EE_BODY_NAMES
    ])
    d = _mujoco.MjData(mj_model)
    out, coms = [], []
    for qp in qpos_segs:
        xpos = np.zeros((len(qp), len(ee_ids), 3), dtype=np.float32)
        com = np.zeros((len(qp), 3), dtype=np.float32)
        for t in range(len(qp)):
            d.qpos[:] = qp[t]
            _mujoco.mj_kinematics(mj_model, d)
            _mujoco.mj_comPos(mj_model, d)
            xpos[t] = d.xpos[ee_ids]
            com[t] = d.subtree_com[0]
        out.append(xpos)
        coms.append(com)
    return out, coms


def build_qpos_map(m, dof_names):
    """Map the columns of a clip's `q` to qpos addresses of model `m`.

    Returns (free_map, coupled): free_map is {column: qpos address} for every DOF name that is a joint of the model;
    coupled lists (qpos address of the dependent joint, qpos address of the driving joint or None, polynomial
    coefficients c0..c4) for every joint-equality constraint."""
    jnt_qposadr = {
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j]
        for j in range(m.njnt)
    }
    free_map = {col: jnt_qposadr[n] for col, n in enumerate(dof_names) if n in jnt_qposadr}
    coupled = []
    for i in range(m.neq):
        if m.eq_type[i] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        j1, j2 = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
        coupled.append((m.jnt_qposadr[j1],
                        m.jnt_qposadr[j2] if j2 >= 0 else None,
                        m.eq_data[i, :5].copy()))
    return free_map, coupled


def root_theta(heading, dt):
    """Reference pelvis yaw in the sim world (θ(0) = 0): the heading rate integrated with the trapezoid rule, as for
    the root translation."""
    h = heading.astype(np.float64)
    dtheta = np.diff(np.unwrap(h)) / dt
    yaw_rate = np.concatenate([[dtheta[0]], dtheta])
    return np.concatenate([[0.0], np.cumsum((yaw_rate[:-1] + yaw_rate[1:]) / 2 * dt)])


def heading_to_world(theta, x, z):
    """Rotate a horizontal vector from the per-frame heading frame (x forward, z right) to the sim world at pelvis
    yaw theta, the inverse of the transform that wrote the clips' heading-frame quantities."""
    c, s = np.cos(theta), np.sin(theta)
    return c * x + s * z, -s * x + c * z


def _reconstruct_root_qpos(qpos, heading, up_in_pelvis, pelvis_vel_local, dt):
    """Fill the pelvis rotations (qpos[:, 3:6]) and horizontal translations (qpos[:, 0] and qpos[:, 2]) in place
    from the heading-invariant clip fields: yaw from the integrated heading rate, tilt and list from the up vector
    expressed in the pelvis frame, translation from the integrated heading-frame pelvis velocity. Returns the yaw
    θ(t), shape (T,)."""
    T = len(qpos)
    theta = root_theta(heading, dt)

    up = up_in_pelvis.astype(np.float64)
    tilt_r = np.arcsin(np.clip(up[:, 0], -1.0, 1.0))
    lst_r  = np.arctan2(-up[:, 2], up[:, 1])
    ct, st = np.cos(tilt_r), np.sin(tilt_r)
    cl, sl = np.cos(lst_r),  np.sin(lst_r)
    R_res = np.zeros((T, 3, 3))
    R_res[:, 0, 0] = ct;  R_res[:, 0, 1] = -st*cl;  R_res[:, 0, 2] = st*sl
    R_res[:, 1, 0] = st;  R_res[:, 1, 1] =  ct*cl;  R_res[:, 1, 2] = -ct*sl
    R_res[:, 2, 1] = sl;  R_res[:, 2, 2] = cl

    c, s = np.cos(theta), np.sin(theta)
    Ry = np.zeros((T, 3, 3))
    Ry[:, 0, 0] = c;  Ry[:, 0, 2] = s
    Ry[:, 1, 1] = 1.0
    Ry[:, 2, 0] = -s; Ry[:, 2, 2] = c
    R = np.einsum('tij,tjk->tik', Ry, R_res)

    lst  = np.arcsin(np.clip(R[:, 2, 1], -1.0, 1.0))
    tilt = np.arctan2(-R[:, 0, 1], R[:, 1, 1])
    rot  = np.arctan2(-R[:, 2, 0], R[:, 2, 2])
    qpos[:, 3] = tilt.astype(np.float32)
    qpos[:, 4] = lst.astype(np.float32)
    qpos[:, 5] = rot.astype(np.float32)

    vl = pelvis_vel_local.astype(np.float64)
    vwx, vwz = heading_to_world(theta, vl[:, 0], vl[:, 2])
    qpos[:, 0] = np.concatenate([[0.0], np.cumsum((vwx[:-1]+vwx[1:])/2*dt)]).astype(np.float32)
    qpos[:, 2] = np.concatenate([[0.0], np.cumsum((vwz[:-1]+vwz[1:])/2*dt)]).astype(np.float32)
    return theta


def qpos_from_h5(mj_model, h5_path):
    """Load one clip and express it in the simulation world.

    Returns (qpos (T, nq), tau (T, nq), grf (T, 6), cop (T, 4), is_valid (T,) bool, dt [s], body weight [N],
    activity name). The root pose is rebuilt from the heading-invariant fields when the clip carries them, and the
    floor offset of the clip is subtracted from the pelvis height."""
    os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
    with h5py.File(h5_path, 'r') as f:
        q = f['q'][:]
        tau_h5 = f['tau'][:]
        grf_is_local = 'grf_local' in f
        grf = (f['grf_local'] if grf_is_local else f['grf'])[:].astype(np.float32)
        cop_raw = (f['cop_local'] if 'cop_local' in f else f['cop'])[:].astype(np.float32)
        cop_is_local = 'cop_local' in f
        is_valid = f['is_valid'][:] if 'is_valid' in f else np.ones(len(q), dtype=bool)
        dt = float(f.attrs.get('dt', 0.02))
        bw = float(f.attrs.get('grf_norm_mass', f.attrs['body_mass'])) * G
        dof_names = [n.decode() if isinstance(n, bytes) else str(n)
                     for n in f.attrs['dof_names']]
        activity = str(f.attrs.get('activity_main', 'other'))
        floor_offset_m = float(f.attrs.get('floor_offset_m', 0.0))
        heading          = f['heading'][:].astype(np.float64)          if 'heading'          in f else None
        up_in_pelvis     = f['up_in_pelvis'][:].astype(np.float32)     if 'up_in_pelvis'     in f else None
        pelvis_vel_local = f['pelvis_vel_local'][:].astype(np.float32) if 'pelvis_vel_local' in f else None

    free_map, coupled = build_qpos_map(mj_model, dof_names)
    qpos = np.zeros((len(q), mj_model.nq), dtype=np.float32)
    tau  = np.zeros((len(q), mj_model.nq), dtype=np.float32)
    for col, adr in free_map.items():
        qpos[:, adr] = q[:, col]
        tau[:, adr]  = tau_h5[:, col]
    for a1, a2, coef in coupled:
        if a2 is not None:
            x = qpos[:, a2].astype(np.float64)
            qpos[:, a1] = sum(c * x**k for k, c in enumerate(coef)).astype(np.float32)

    if heading is not None and up_in_pelvis is not None and pelvis_vel_local is not None:
        theta = _reconstruct_root_qpos(qpos, heading, up_in_pelvis, pelvis_vel_local, dt)
        # grf_local / cop_local are expressed in the per-frame heading frame (build_local_frame.to_local), not in
        # the heading(0) frame the sim world is built in. Rotate them by θ(t), exactly as the root velocity is.
        # Without this rotation the horizontal force targets and the CoP are misaligned on clips with turns.
        for xc, zc in ((0, 2), (3, 5)):
            if grf_is_local:
                grf[:, xc], grf[:, zc] = heading_to_world(theta, grf[:, xc], grf[:, zc])
            if cop_is_local:
                cop_raw[:, xc], cop_raw[:, zc] = heading_to_world(theta, cop_raw[:, xc], cop_raw[:, zc])

    qpos[:, 1] -= floor_offset_m

    # Measured CoP → world frame (z-up: x forward, y lateral). cop_local carries the canonical rotation but is
    # belt-frame in translation, so the reconstructed root translation (OpenSim pelvis tx / tz) is added.
    # NaN (unloaded foot) propagates.
    cop = np.full((len(q), 4), np.nan, dtype=np.float32)
    tx = qpos[:, 0] if cop_is_local else 0.0
    tz = qpos[:, 2] if cop_is_local else 0.0
    cop[:, 0] = cop_raw[:, 0] + tx
    cop[:, 1] = -(cop_raw[:, 2] + tz)
    cop[:, 2] = cop_raw[:, 3] + tx
    cop[:, 3] = -(cop_raw[:, 5] + tz)
    return qpos, tau, grf, cop, is_valid.astype(bool), dt, bw, activity


def _valid_segments(is_valid, min_len, max_len=None):
    """Frame-index arrays of the contiguous valid runs of at least min_len frames, cut into chunks of at most
    max_len frames when max_len is given (chunks shorter than min_len are dropped)."""
    idx = np.flatnonzero(is_valid)
    if len(idx) == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    segs = [seg for seg in np.split(idx, splits) if len(seg) >= min_len]
    if max_len is None:
        return segs
    result = []
    for seg in segs:
        for i in range(0, len(seg), max_len):
            chunk = seg[i: i + max_len]
            if len(chunk) >= min_len:
                result.append(chunk)
    return result


def clip_excluded(name, exclude=()):
    """True when a clip filename matches one of the split's `exclude_clips` substrings."""
    base = os.path.basename(str(name))
    return any(pat in base for pat in exclude)


def trials_for_subject(subject_key, activities=None, exclude=()):
    """Paths of all clip .h5 files of 'dataset/subject', optionally restricted to `activities`. `exclude` holds the
    split's `exclude_clips` substrings (e.g. ['lift_weight']); clips whose filename contains one are skipped."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from lib import paths

    dataset, subject = subject_key.split('/', 1)
    prefix = f'{dataset}_{subject}_'
    act_names = (list(activities) if activities is not None
                 else sorted(p.name for p in paths.CLIPS.iterdir() if p.is_dir()))
    out = []
    for act in act_names:
        act_dir = paths.CLIPS / act / dataset
        if act_dir.is_dir():
            out.extend(sorted(str(f) for f in act_dir.glob(f'{prefix}*.h5')
                              if not clip_excluded(f, exclude)))
    return out


_SPLITS_DIR = Path(__file__).parent / 'splits'


def load_split(name):
    """Parse rl/splits/<name>.yaml.

    Returns None for a falsy name, else a dict:
      name             split name
      subjects         ['Dataset/subject', ...] training subjects, YAML order
      holdout_clips    {'Dataset/subject': set(filenames)} withheld from training
      eval_subjects    ['Dataset/subject', ...] zero-shot subjects
      eval_activities  {'Dataset/subject': [activities] or None} per eval subject
                       (None → the config's activities)
      eval_tasks       [activity, ...] held-out activities, when the split lists any
      exclude_clips    [substring, ...] clips whose filename contains one are dropped from training and evaluation
    """
    if not name:
        return None
    import yaml
    with open(_SPLITS_DIR / f'{name}.yaml') as f:
        data = yaml.safe_load(f) or {}
    exclude = [str(p) for p in (data.get('exclude_clips') or [])]
    subjects, holdout_clips = [], {}
    for dataset, ds_cfg in (data.get('training') or {}).items():
        for subj, subj_cfg in ((ds_cfg or {}).get('subjects') or {}).items():
            key = f'{dataset}/{subj}'
            subjects.append(key)
            clips = [c for c in ((subj_cfg or {}).get('holdout_clips') or [])
                     if not clip_excluded(c, exclude)]
            if clips:
                holdout_clips[key] = set(clips)
    eval_subjects, eval_activities = [], {}
    for dataset, ds_cfg in (data.get('eval_subjects') or {}).items():
        for subj in (ds_cfg or {}).get('subjects') or []:
            key = f'{dataset}/{subj}'
            eval_subjects.append(key)
            eval_activities[key] = (ds_cfg or {}).get('activities')
    return dict(name=name, subjects=subjects, holdout_clips=holdout_clips,
                eval_subjects=eval_subjects, eval_activities=eval_activities,
                eval_tasks=list(data.get('eval_activities') or []),
                exclude_clips=exclude)


def split_eval_keys(split):
    """The subjects whose eval sets a split defines by default, in protocol order: training subjects with
    holdout_clips ('holdout'), then the zero-shot eval subjects. Each maps to run_dir/eval_<Dataset>_<subject>/."""
    return ([s for s in split['subjects'] if split['holdout_clips'].get(s)]
            + list(split['eval_subjects']))


def split_eval_protocol(split, activities, subjects=None, in_dist=False,
                        max_trials=None):
    """The eval sets a split defines for a run trained on it. This is what rl/validation/validate.py runs when
    given only the run.

    Returns [{'subject', 'trials', 'name', 'mode'}], one per eval set:
      default (subjects=None): every training subject that has holdout_clips →
        those clips ('holdout', eval_<Dataset>_<subj>/), then every eval
        subject → all its clips ('zero-shot', eval_<Dataset>_<subj>/).
      subjects=[...] (ad-hoc override): a training subject → its held-out
        clips, or ALL its clips when in_dist=True ('in-dist',
        eval_<Dataset>_<subj>_train/); any other subject → all its clips
        ('zero-shot'; warned if it is not an eval subject of the split).
    Raises if a held-out filename is missing on disk, if a training subject
    without holdout_clips is requested without in_dist, or if nothing is
    defined.
    """
    train = list(split['subjects'])
    keys = list(subjects) if subjects else split_eval_keys(split)
    if not keys:
        raise ValueError(f'split {split["name"]} defines no eval set (no '
                         f'holdout_clips, no eval_subjects); pass --subject')
    entries = []
    for key in keys:
        acts = split['eval_activities'].get(key) or list(activities)
        tag = key.replace('/', '_')
        if key in train and not in_dist:
            held = split['holdout_clips'].get(key)
            if not held:
                raise ValueError(
                    f'{key} is a training subject of split {split["name"]} '
                    f'with no holdout_clips — nothing is held out; use '
                    f'--in-dist to score it on its training clips')
            # Search all activities on disk so that held-out clips are found even when the config's activities
            # list does not include their activity.
            all_clips = trials_for_subject(key, None, exclude=split.get('exclude_clips', ()))
            trials = [h for h in all_clips if os.path.basename(h) in held]
            missing = held - {os.path.basename(h) for h in trials}
            if missing:
                raise ValueError(f'{key}: {len(missing)} holdout_clips not '
                                 f'found on disk, e.g. '
                                 f'{sorted(missing)[:3]}')
            mode, name = 'holdout', f'eval_{tag}'
        elif key in train:
            clips = trials_for_subject(key, acts, exclude=split.get('exclude_clips', ()))
            trials, mode, name = clips, 'in-dist', f'eval_{tag}_train'
        else:
            clips = trials_for_subject(key, acts, exclude=split.get('exclude_clips', ()))
            trials, mode, name = clips, 'zero-shot', f'eval_{tag}'
            if key not in split['eval_subjects']:
                print(f'warning: {key} is not an eval subject of split '
                      f'{split["name"]} (ad-hoc zero-shot eval)')
        if not trials:
            raise ValueError(f'{key}: no clips for activities {acts}')
        if max_trials is not None:
            trials = trials[:max_trials]
        entries.append(dict(subject=key, trials=list(trials), name=name,
                            mode=mode))
    return entries


def _anthro_fracs(fm_id: str, subject_key: str) -> np.ndarray:
    """Per-body mass fractions (n_bodies,) for this subject, summing to 1."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from lib import paths
    npz = np.load(paths.xml_train(fm_id) / 'subject_params.npz', allow_pickle=True)
    subjects = [s.decode() if isinstance(s, bytes) else str(s) for s in npz['subjects']]
    idx = subjects.index(subject_key)
    bm = npz['body_mass'][idx].astype(np.float32)
    return (bm / bm.sum()).astype(np.float32)


def _subject_key_from_h5(h5_path: str) -> str:
    """Infer 'Dataset/subjectXX' from an h5 filename like 'Dataset_subjectXX_T...'."""
    stem = Path(h5_path).stem  # e.g. Moore2015_subject10_T062_segment_0
    parts = stem.split('_')
    # first part = dataset, second = subject label (subjectXX, or sXX, etc.)
    return f'{parts[0]}/{parts[1]}'


def mirror_map(mj_model):
    """(perm, sign) such that q[:, perm] * sign is the left/right-mirrored pose.

    Body frames are canonical (x forward, y up, z right), so the mirror is
    M = diag(1, 1, -1) on joint axes. A rotation by θ about a mirrors to a
    rotation by -θ about M·a; a translation d along a mirrors to d along M·a.
    Joints carrying a _r / _l token swap with their counterpart; the sign of the
    value follows from how the counterpart's axis a_l relates to M·a_r
    (hinge: negate iff a_l = +M·a_r; slide: negate iff a_l = -M·a_r; the dependent
    joints of the walker knee mix both conventions). Single joints keep their axis a:
    a hinge negates iff a lies in the mirror plane (M·a = a), a slide negates
    iff M·a = -a. Valid for qvel and tau too (every joint is 1-DOF: nq == nv)."""
    import mujoco
    assert mj_model.nq == mj_model.nv, 'mirror_map assumes 1-DOF joints only'
    M = np.array([1.0, 1.0, -1.0])
    names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(mj_model.njnt)]
    jid = {n: j for j, n in enumerate(names)}
    perm = np.arange(mj_model.nq)
    sign = np.ones(mj_model.nq, dtype=np.float32)
    same = lambda a, b: np.allclose(a, b, atol=1e-3)
    for n in names:
        j = jid[n]
        adr = int(mj_model.jnt_qposadr[j])
        hinge = int(mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        a = np.asarray(mj_model.jnt_axis[j], dtype=float)
        if n.endswith('_r'):
            other = n[:-2] + '_l'
        elif '_r_' in n:
            other = n.replace('_r_', '_l_', 1)
        elif n.endswith('_l'):
            other = n[:-2] + '_r'
        elif '_l_' in n:
            other = n.replace('_l_', '_r_', 1)
        else:
            other = None
        if other is not None:
            if other not in jid:
                raise ValueError(f'mirror_map: no counterpart for joint {n!r}')
            jo = jid[other]
            perm[adr] = int(mj_model.jnt_qposadr[jo])
            ao = np.asarray(mj_model.jnt_axis[jo], dtype=float)   # value comes FROM the counterpart
            if same(a, M * ao):
                sign[adr] = -1.0 if hinge else 1.0
            elif same(a, -M * ao):
                sign[adr] = 1.0 if hinge else -1.0
            else:
                raise ValueError(f'mirror_map: axes of {n!r} / {other!r} are not mirror images')
        else:
            if same(M * a, a):
                sign[adr] = -1.0 if hinge else 1.0
            elif same(M * a, -a):
                sign[adr] = 1.0 if hinge else -1.0
            else:
                raise ValueError(f'mirror_map: axis of {n!r} is neither in nor normal to the mirror plane')
    return perm, sign


def mirror_grf(grf):
    """(N, 6) canonical [fx, fy(up), fz(right)] × (R, L) → feet swapped, lateral negated."""
    g = grf[:, [3, 4, 5, 0, 1, 2]].copy()
    g[:, [2, 5]] *= -1.0
    return g


def mirror_cop(cop):
    """(N, 4) world [rx, ry, lx, ly] (y = world lateral) → feet swapped, y negated."""
    c = cop[:, [2, 3, 0, 1]].copy()
    c[:, [1, 3]] *= -1.0
    return c


def mirror_xpos(xpos):
    """(N, 4, 3) world xyz of [calcn_r, toes_r, calcn_l, toes_l] → feet swapped, y negated."""
    x = xpos[:, [2, 3, 0, 1], :].copy()
    x[:, :, 1] *= -1.0
    return x


def mirror_com(com):
    """(N, 3) world CoM → y (lateral) negated."""
    c = com.copy()
    c[:, 1] *= -1.0
    return c


def kinematic_grf(mj_model, ref, h_top=0.10, h_ramp=0.04, v_top=1.0, v_ramp=0.6, min_leg=0.3):
    """Motion-only GRF estimate; the force plates are not used.

    Returns (grf_kin (N, 6) float32 in BW, in the ref.grf layout [fwd, up, right] × (R, L),
    contact_w (N, 2) float32 in [0, 1]).
    Vertical: Newton on the reference whole-body CoM (mj_comPos with the model's masses),
    F/BW = (a_com + g)/g projected on the pelvis slide axes, split per foot by a
    foot-height ramp (1 below h_top − h_ramp, 0 above h_top) × a foot-speed gate
    (1 below v_top − v_ramp, 0 above v_top) × the horizontal distance from the CoM to the other foot's calcn.
    Horizontal: the leg-line (SLIP) direction from the lowest foot point to the CoM,
    scaled by that foot's vertical estimate.
    Accuracy against the force plates (one subject per dataset, seen split): per-foot Pearson r 0.96 vertical,
    0.83 forward, 0.77 right; contact_w > 0.5 agrees with the plate contact flag (Fz > 0.1 BW) on 95 % of frames."""
    N = int(ref.n_frames); dt = float(ref.dt)
    com = np.asarray(ref.com, np.float64)                      # (N, 3) world
    xp  = np.asarray(ref.xpos, np.float64)                     # (N, 4, 3) calcn_r, toes_r, calcn_l, toes_l
    ends   = np.flatnonzero(np.asarray(ref.frames_left) == 0)
    starts = np.concatenate([[0], ends[:-1] + 1])

    def sdiff(x):
        v = np.zeros_like(x)
        v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
        s1 = starts[starts + 1 < len(x)]; v[s1] = (x[s1 + 1] - x[s1]) / dt
        e1 = ends[ends >= 1];              v[e1] = (x[e1] - x[e1 - 1]) / dt
        return v

    k5 = np.array([1, 4, 6, 4, 1], np.float64) / 16
    cs = com.copy()
    for s, e in zip(starts, ends):
        if e - s + 1 >= 5:
            pad = np.concatenate([com[s:s + 1].repeat(2, 0), com[s:e + 1], com[e:e + 1].repeat(2, 0)])
            for c in range(3):
                cs[s:e + 1, c] = np.convolve(pad[:, c], k5, mode='valid')
    acc = sdiff(sdiff(cs))                                     # (N, 3) m/s²

    up_i = int(np.argmax(np.abs(np.asarray(mj_model.opt.gravity))))
    upv = np.zeros(3); upv[up_i] = 1.0
    hor = [i for i in range(3) if i != up_i]
    rb = int(mj_model.body_rootid[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'calcn_r')])
    Rq = np.zeros(9); mujoco.mju_quat2Mat(Rq, mj_model.body_quat[rb])
    jid = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
           for n in ('pelvis_tx', 'pelvis_ty', 'pelvis_tz')]
    A = Rq.reshape(3, 3) @ np.stack([mj_model.jnt_axis[j] for j in jid], axis=1)   # cols = world dirs
    e_f, e_u, e_r = A[:, 0], A[:, 1], A[:, 2]
    F_up = np.clip(((acc + G * upv) / G) @ e_u, 0.0, None)     # (N,) total vertical, BW

    hh = xp[:, :, up_i]
    hmin = np.stack([hh[:, :2].min(axis=1), hh[:, 2:].min(axis=1)], axis=1)
    spd = np.linalg.norm(sdiff(xp.reshape(N, -1)).reshape(N, 4, 3), axis=2)
    spmin = np.stack([spd[:, :2].min(axis=1), spd[:, 2:].min(axis=1)], axis=1)
    w = (np.clip((h_top - hmin) / h_ramp, 0.0, 1.0)
         * np.clip((v_top - spmin) / v_ramp, 0.0, 1.0))        # (N, 2) contact weight
    d_r = np.linalg.norm(com[:, hor] - xp[:, 0, hor], axis=1) + 1e-3
    d_l = np.linalg.norm(com[:, hor] - xp[:, 2, hor], axis=1) + 1e-3
    wr = w[:, 0] * d_l; wl = w[:, 1] * d_r; ws = wr + wl
    wr = np.where(ws > 0, wr / np.maximum(ws, 1e-9), 0.0)
    wl = np.where(ws > 0, wl / np.maximum(ws, 1e-9), 0.0)

    out = np.zeros((N, 6), np.float64)
    for i, (wf, ci, ti) in enumerate(((wr, 0, 1), (wl, 2, 3))):
        Fz = wf * F_up
        p = np.where((hh[:, ci] <= hh[:, ti])[:, None], xp[:, ci], xp[:, ti])   # lowest foot point
        d = com - p
        hz = np.maximum(d @ e_u, min_leg)
        out[:, 3 * i + 0] = Fz * (d @ e_f) / hz
        out[:, 3 * i + 1] = Fz
        out[:, 3 * i + 2] = Fz * (d @ e_r) / hz
    return out.astype(np.float32), w.astype(np.float32)


def merge_references(refs):
    """Concatenate per-subject References into one bank for the batched
    multi-subject env (one WarpMimicEnv, per-world model params).

    Returns (merged_ref, frame_offsets) with frame_offsets shape (S+1,):
    subject s owns merged frames [frame_offsets[s], frame_offsets[s+1]).

    Frame-indexed fields concatenate directly: segments never span subjects
    because frames_left → 0 at every segment end, so stepping and reference-state
    initialization can never cross a subject boundary (the same invariant prevents
    crossing clip boundaries within one subject). start_frames shift by each
    subject's offset; per-frame anthro already carries subject identity.
    """
    assert len({r.dt for r in refs}) == 1, 'dt mismatch across subjects'
    offsets = np.concatenate(
        [[0], np.cumsum([r.n_frames for r in refs])]).astype(np.int64)
    cat = lambda key: np.concatenate([getattr(r, key) for r in refs])
    merged = Reference(
        qpos=cat('qpos'), qvel=cat('qvel'), tau=cat('tau'), grf=cat('grf'),
        cop=cat('cop'), xpos=cat('xpos'), phase=cat('phase'),
        frames_left=cat('frames_left'),
        start_frames=np.concatenate(
            [r.start_frames.astype(np.int64) + off
             for r, off in zip(refs, offsets[:-1])]),
        dt=refs[0].dt,
        n_frames=int(offsets[-1]),
        n_segments=sum(r.n_segments for r in refs),
        anthro=cat('anthro'),
        activity=cat('activity'),
        com=cat('com'),
    )
    return merged, offsets


def load_reference(mj_model, h5_paths, min_seg_len=25,
                   min_rsi_frames_left=10, max_seg_len=None, fm_id='falisse8-v1',
                   mirror=False):
    """Build a Reference (numpy arrays) from clip .h5 files. Returns (ref, bw), bw being the body weight [N] of the
    first clip. Segments shorter than min_seg_len frames are dropped; start_frames lists the frames with at least
    min_rsi_frames_left frames left in their segment (the reference-state-initialization candidates).
    mirror=True appends a left/right-mirrored twin of every segment (mirror_map). It is used for training only:
    rl/validation/validate.py scores the measured clips as recorded."""
    qpos_l, qvel_l, tau_l, grf_l, cop_l, xpos_l, phase_l, left_l, anthro_l = \
        [], [], [], [], [], [], [], [], []
    act_l = []
    dt_ref, bw_ref = None, None
    _anthro_cache: dict[str, np.ndarray] = {}

    for f5 in h5_paths:
        qpos, tau, grf, cop, is_valid, dt, bw, activity = qpos_from_h5(mj_model, f5)
        act_id = ACTIVITY_IDS.get(activity, ACTIVITY_OTHER)
        if dt_ref is None:
            dt_ref, bw_ref = dt, bw
        assert abs(dt - dt_ref) < 1e-9, f'dt mismatch: {f5}'

        subj_key = _subject_key_from_h5(f5)
        if subj_key not in _anthro_cache:
            try:
                _anthro_cache[subj_key] = _anthro_fracs(fm_id, subj_key)
            except (ValueError, KeyError):
                # Subject not in subject_params.npz: fall back to uniform fractions
                n_bodies = mj_model.nbody
                _anthro_cache[subj_key] = np.full(n_bodies, 1.0 / n_bodies, np.float32)
        anthro = _anthro_cache[subj_key]  # (n_bodies,)

        for seg in _valid_segments(is_valid, min_seg_len, max_len=max_seg_len):
            qp = qpos[seg]
            L  = len(qp)
            qv = np.zeros_like(qp)
            qv[1:-1] = (qp[2:] - qp[:-2]) / (2 * dt)
            qv[0]    = (qp[1]  - qp[0])   / dt
            qv[-1]   = (qp[-1] - qp[-2])  / dt

            qpos_l.append(qp)
            qvel_l.append(qv)
            tau_l.append(tau[seg])
            grf_l.append(grf[seg])
            cop_l.append(cop[seg])
            phase_l.append(np.arange(L, dtype=np.float32) / (L - 1))
            left_l.append(np.arange(L - 1, -1, -1, dtype=np.int32))
            anthro_l.append(np.tile(anthro, (L, 1)))  # (L, n_bodies)
            act_l.append(np.full(L, act_id, dtype=np.int8))

    if not qpos_l:
        raise ValueError('No valid segments found')

    xpos_l, com_l = _precompute_xpos(mj_model, qpos_l)
    if mirror:
        perm, sign = mirror_map(mj_model)
        n0 = len(qpos_l)
        for i in range(n0):
            qpos_l.append(qpos_l[i][:, perm] * sign)
            qvel_l.append(qvel_l[i][:, perm] * sign)
            tau_l.append(tau_l[i][:, perm] * sign)
            grf_l.append(mirror_grf(grf_l[i]))
            cop_l.append(mirror_cop(cop_l[i]))
            xpos_l.append(mirror_xpos(xpos_l[i]))
            com_l.append(mirror_com(com_l[i]))
            phase_l.append(phase_l[i])
            left_l.append(left_l[i])
            anthro_l.append(anthro_l[i])
            act_l.append(act_l[i])
    frames_left  = np.concatenate(left_l)
    start_frames = np.flatnonzero(frames_left >= min_rsi_frames_left).astype(np.int32)

    ref = Reference(
        qpos=np.concatenate(qpos_l),
        qvel=np.concatenate(qvel_l),
        tau=np.concatenate(tau_l),
        grf=np.concatenate(grf_l),
        cop=np.concatenate(cop_l),
        xpos=np.concatenate(xpos_l),
        phase=np.concatenate(phase_l),
        frames_left=frames_left,
        start_frames=start_frames,
        dt=dt_ref,
        n_frames=int(len(frames_left)),
        n_segments=len(qpos_l),
        anthro=np.concatenate(anthro_l),  # (N, n_bodies)
        activity=np.concatenate(act_l),   # (N,) int8
        com=np.concatenate(com_l),        # (N, 3) world
    )
    return ref, bw_ref
