"""Model loading for the Warp pipeline.

`load_canonical` reads xml_train/<fm_id>/canonical.xml, applies the contact material fit and returns a LoadedModel.
`make_subject_model` returns a plain mujoco.MjModel for one subject, ready for mjwarp.put_model().

Per-subject patching writes both the user-settable fields (body_mass, geom_pos, …) and the derived fields saved in
subject_params.npz (body_subtreemass, dof_M0, …), so the model uploaded to Warp is consistent without an
mj_setConst call.
"""
from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib import paths

G = 9.81

LoadedModel = namedtuple('LoadedModel', [
    'mj_model',    # canonical mujoco.MjModel, material fit applied
    'npz',         # subject_params.npz
    'sphere_gids', # (n_spheres,) contact-sphere geom ids (16 for falisse8);
                   # every solref_tc override indexes this
    'dz',          # float, sphere Y offset from the material fit (m)
    'bw_mean',     # float, mean body weight over the subjects of subject_params.npz (N)
    'run_id',      # str, material run id, for re-reading theta in make_subject_model
    'fm_id',       # str, foot model id
    'variant',     # str | None, model variant: 'muscle' → xml_train/<fm_id>_muscle; None = default
])
LoadedModel.__new__.__defaults__ = (None,)


def xml_train_dir(fm_id: str, variant: str | None = None):
    """xml_train/<fm_id> for the default model, xml_train/<fm_id>_<variant> for a model variant built on the same
    foot model (same sphere names, material fit and subject list; e.g. the muscle-actuated model)."""
    return paths.xml_train(fm_id if not variant else f'{fm_id}_{variant}')


def load_canonical(fm_id: str = 'falisse8-v1',
                   run_id: str = 'material-run-003',
                   variant: str | None = None) -> LoadedModel:
    """Load canonical.xml with the material fit applied. Returns a LoadedModel.
    variant: read the model files from xml_train/<fm_id>_<variant>/ instead of xml_train/<fm_id>/;
    the material fit, sphere names and subject order stay those of fm_id."""
    from lib.contact import foot_models

    xml_path   = xml_train_dir(fm_id, variant) / 'canonical.xml'
    theta_path = paths.contact_fit(fm_id, run_id) / 'theta.json'

    m = mujoco.MjModel.from_xml_path(str(xml_path))

    sphere_names = foot_models.get(fm_id).contact_geom_names()
    sphere_gids  = np.array([
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in sphere_names
    ])
    if (sphere_gids < 0).any():
        missing = [n for n, g in zip(sphere_names, sphere_gids) if g < 0]
        raise ValueError(f'{xml_path}: contact geoms of {fm_id} missing: {missing}')

    # No silent fallback: without theta.json the model would keep dz = 0 and the attach-time solref,
    # which is not the configured material run.
    if not theta_path.exists():
        raise FileNotFoundError(f'material fit not found for {fm_id}/{run_id}: {theta_path}')
    with open(theta_path) as f:
        td = json.load(f)
    m.geom_solref[sphere_gids, 0] = td['solref'][0]
    dz = float(td['dz'])

    npz     = np.load(xml_train_dir(fm_id, variant) / 'subject_params.npz', allow_pickle=True)
    bw_mean = float(npz['body_mass'].sum(axis=1).mean()) * G

    return LoadedModel(mj_model=m, npz=npz, sphere_gids=sphere_gids,
                       dz=dz, bw_mean=bw_mean, run_id=run_id, fm_id=fm_id, variant=variant)


def subject_idx_from_key(lm: LoadedModel, subject_key: str) -> int:
    """Row of 'Dataset/subject' in subject_params.npz. Raises ValueError for an unknown subject."""
    subjects = [s.decode() if isinstance(s, bytes) else str(s) for s in lm.npz['subjects']]
    return subjects.index(subject_key)


def actuated_joints(m: mujoco.MjModel):
    """(names, qposadr, dofadr) of the joint each actuator drives, in actuator order."""
    jids = m.actuator_trnid[:, 0]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in jids]
    return names, m.jnt_qposadr[jids].copy(), m.jnt_dofadr[jids].copy()


def dof_inertia(m: mujoco.MjModel, dofadr=None) -> np.ndarray:
    """Joint-space inertia M_jj (kg·m²) at qpos0, the diagonal of mj_fullM, for the
    given dof addresses (default: every actuated joint, in actuator order).

    This is the quantity the inertia_scale_gains option of rl/env.py scales the nominal kp / kd with, and that
    rl/gen_inertia_ref.py computes for env.inertia_ref of rl/configs/_base.yaml."""
    if dofadr is None:
        dofadr = actuated_joints(m)[2]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv), dtype=np.float64)
    # The mj_fullM signature differs across MuJoCo versions (environment.yml pins 3.11):
    # older releases take mj_fullM(m, dst, d.qM), newer ones mj_fullM(m, d, dst).
    if hasattr(d, 'qM'):
        mujoco.mj_fullM(m, M, d.qM)
    else:
        mujoco.mj_fullM(m, d, M)
    return M[dofadr, dofadr].astype(np.float32)


def com_height(m: mujoco.MjModel) -> float:
    """Whole-body CoM height above the lowest geom at qpos0 (m; world z-up).

    Stance anchor h_CoM of the scheduled_gains option of rl/env.py (kp_stance = m·g·h_CoM,
    the gravitational stiffness of the body about the stance ankle) and input of the
    anthro_scale observation. The subtree_com of the kinematic root (pelvis) is the
    whole-body CoM."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    root = int(m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'calcn_r')])
    return float(d.subtree_com[root][2] - d.geom_xpos[:, 2].min())


def per_world_fields(warp_models) -> list[str]:
    """Names of batchable mjwarp Model fields whose values differ across the
    given single-subject warp models.

    mjwarp ≥ 3.11 declares batchable fields with a '*' leading dim and every
    kernel indexes them as field[worldid % field.shape[0], ...], so exactly these
    fields need a (nworld, ...) batch in the merged multi-subject env. Diffing the
    put_model() outputs, instead of hardcoding the patch list of make_subject_model,
    also catches the derived fields put_model computes itself and stays correct
    if the per-subject patch list grows.
    """
    import dataclasses
    import mujoco_warp as mjwarp
    out = []
    for f in dataclasses.fields(mjwarp.Model):
        shape = getattr(f.type, 'shape', None)
        if not shape or shape[0] != '*':
            continue
        arrs = [getattr(w, f.name) for w in warp_models]
        if any(a is None for a in arrs) or arrs[0].size == 0:
            continue
        base = arrs[0].numpy()
        if any(not np.array_equal(a.numpy(), base) for a in arrs[1:]):
            out.append(f.name)
    return out


MTP_JOINTS = ('mtp_angle_r', 'mtp_angle_l')


def set_mtp_passive(m: mujoco.MjModel, stiffness: float, damping: float | None = None) -> None:
    """Override the passive MTP spring-damper built into the xml_train models (25 N·m/rad, 2 N·m·s/rad). The AddBiomechanics inverse kinematics ran with the MTP joint locked (the reference
    MTP angle is 0 everywhere), so a stiff toe makes the simulation consistent with the reference."""
    for jn in MTP_JOINTS:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j < 0:
            raise KeyError(f'{jn} not in the model — foot model without a passive MTP')
        m.jnt_stiffness[j] = float(stiffness)
        if damping is not None:
            m.dof_damping[m.jnt_dofadr[j]] = float(damping)


def make_subject_model(lm: LoadedModel, subject_idx: int) -> mujoco.MjModel:
    """Return a fresh mujoco.MjModel with the inertial and placement parameters of one subject.

    Writes the user-settable fields and the derived fields (body_subtreemass, dof_M0, …) directly from
    subject_params.npz. The material-fit offset dz is applied on top of the per-subject geom_pos.
    """
    i   = int(subject_idx)
    npz = lm.npz

    # Load a fresh model from disk so that the canonical model is not mutated
    xml_path = xml_train_dir(lm.fm_id, lm.variant) / 'canonical.xml'
    m = mujoco.MjModel.from_xml_path(str(xml_path))

    # Re-apply the material fit (solref time constant), from the file load_canonical reads
    theta_path = paths.contact_fit(lm.fm_id, lm.run_id) / 'theta.json'
    with open(theta_path) as f:
        td = json.load(f)
    m.geom_solref[lm.sphere_gids, 0] = td['solref'][0]

    # ── user-settable inertial fields ─────────────────────────────────────────
    m.body_mass[:]    = npz['body_mass'][i]
    m.body_pos[:]     = npz['body_pos'][i]
    m.body_ipos[:]    = npz['body_ipos'][i]
    m.body_iquat[:]   = npz['body_iquat'][i]
    m.body_inertia[:] = npz['body_inertia'][i]
    m.eq_data[:]      = npz['eq_data'][i]
    m.jnt_range[:]    = npz['jnt_range'][i]

    # Per-subject sphere placement plus the material-fit dz offset
    geom_pos = npz['geom_pos'][i].astype(np.float32).copy()
    geom_pos[lm.sphere_gids, 1] -= lm.dz
    m.geom_pos[:] = geom_pos

    # ── derived fields (saved in the npz so Warp gets consistent values) ──────
    m.body_subtreemass[:] = npz['body_subtreemass'][i]
    m.body_invweight0[:]  = npz['body_invweight0'][i]
    m.dof_M0[:]           = npz['dof_M0'][i]
    m.dof_invweight0[:]   = npz['dof_invweight0'][i]
    m.actuator_acc0[:]    = npz['actuator_acc0'][i]
    # Model variants list every further per-subject array (site_pos, wrap geom quat/size, muscle
    # gainprm/biasprm/lengthrange, tendon_length0, …; all mjwarp-batchable, checked at build time) in extra_fields.
    if 'extra_fields' in npz.files:
        for f in npz['extra_fields']:
            getattr(m, str(f))[:] = npz[str(f)][i]

    # stat struct (scalar fields)
    m.stat.meaninertia = float(npz['stat_meaninertia'][i])

    # Solver iterations used by the RL pipeline
    m.opt.iterations    = 6
    m.opt.ls_iterations = 6

    return m
