"""
NumPy ports of the GaitDynamics data-conversion code.

Source: stanfordnmbl/GaitDynamics, commit 8dc5aed58161a129fd2d58ff071cb802f2654be9
(MIT license, Copyright (c) 2023 Jonathan Tseng). Files ported:
  consts.py                       column lists (no-arm model)
  data/rotation_conversions.py    pytorch3d copy: euler <-> matrix, matrix -> 6D
  data/quaternion.py              euler_to_6v, euler_to_angular_velocity
  model/utils.py                  data_filter, spline_fitting_1d, update_d_dd,
                                  align_moving_direction,
                                  convert_addb_state_to_model_input (pandas-free)
  data/addb_dataset.py            is_lumbar_rotation_reasonable, divide_jittery_trials
                                  (break-point rule), guess_vel_and_replace_txtytz

Everything here is torch-free, so the h5 -> model-state stage runs without
torch. Each function keeps the upstream name and semantics. Where torch
semantics differ from numpy (torch.median returns the lower median), the torch
behaviour is reproduced.
"""
from __future__ import annotations

import numpy as np

# scipy is only needed by data_filter / spline_fitting_1d and is imported lazily, so the
# constants and the pure-numpy helpers stay importable without it.

# ── consts.py ────────────────────────────────────────────────────────────────
JOINTS_3D_ALL = {
    'pelvis': ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation'],
    'hip_r': ['hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r'],
    'hip_l': ['hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l'],
    'lumbar': ['lumbar_extension', 'lumbar_bending', 'lumbar_rotation'],
    'arm_r': ['arm_flex_r', 'arm_add_r', 'arm_rot_r'],
    'arm_l': ['arm_flex_l', 'arm_add_l', 'arm_rot_l']}

OSIM_DOF_ALL = [
    'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz', 'hip_flexion_r',
    'hip_adduction_r', 'hip_rotation_r', 'knee_angle_r', 'ankle_angle_r', 'subtalar_angle_r', 'mtp_angle_r',
    'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l', 'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l',
    'mtp_angle_l', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_r', 'arm_add_r', 'arm_rot_r',
    'elbow_flex_r', 'pro_sup_r', 'wrist_flex_r', 'wrist_dev_r', 'arm_flex_l', 'arm_add_l', 'arm_rot_l',
    'elbow_flex_l', 'pro_sup_l', 'wrist_flex_l', 'wrist_dev_l']

KINETICS_ALL = [body + modality for body in ['calcn_r', 'calcn_l'] for modality in
                ['_force_vx', '_force_vy', '_force_vz', '_force_normed_cop_x', '_force_normed_cop_y', '_force_normed_cop_z']]
# normed_cop meaning cop = (cop - calcn_loc) * force_vy

MODEL_STATES_COLUMN_NAMES_WITH_ARM = [
    'pelvis_tx', 'pelvis_ty', 'pelvis_tz', 'knee_angle_r', 'ankle_angle_r', 'subtalar_angle_r',
    'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l', 'elbow_flex_r', 'pro_sup_r', 'elbow_flex_l', 'pro_sup_l'
                                     ] + KINETICS_ALL + [
    'pelvis_0', 'pelvis_1', 'pelvis_2', 'pelvis_3', 'pelvis_4', 'pelvis_5',
    'hip_r_0', 'hip_r_1', 'hip_r_2', 'hip_r_3', 'hip_r_4', 'hip_r_5',
    'hip_l_0', 'hip_l_1', 'hip_l_2', 'hip_l_3', 'hip_l_4', 'hip_l_5',
    'lumbar_0', 'lumbar_1', 'lumbar_2', 'lumbar_3', 'lumbar_4', 'lumbar_5',
    'arm_r_0', 'arm_r_1', 'arm_r_2', 'arm_r_3', 'arm_r_4', 'arm_r_5',
    'arm_l_0', 'arm_l_1', 'arm_l_2', 'arm_l_3', 'arm_l_4', 'arm_l_5'
]
MODEL_STATES_COLUMN_NAMES_NO_ARM = [c for c in MODEL_STATES_COLUMN_NAMES_WITH_ARM if c not in (
    'elbow_flex_r', 'pro_sup_r', 'elbow_flex_l', 'pro_sup_l', 'arm_r_0', 'arm_r_1', 'arm_r_2', 'arm_r_3',
    'arm_r_4', 'arm_r_5', 'arm_l_0', 'arm_l_1', 'arm_l_2', 'arm_l_3', 'arm_l_4', 'arm_l_5')]

FROZEN_DOFS = ['mtp_angle_r', 'mtp_angle_l',
               'wrist_flex_r', 'wrist_dev_r', 'wrist_flex_l', 'wrist_dev_l']

# args.py parse_opt() for the no-arm model
OSIM_DOF_COLUMNS = OSIM_DOF_ALL[:23] + KINETICS_ALL                       # 35 = b3d state layout
JOINTS_3D = {k: v for k, v in JOINTS_3D_ALL.items() if k in ['pelvis', 'hip_r', 'hip_l', 'lumbar']}


def _vel_col_filter(col: str) -> bool:
    """args.py / convert_addb_state_to_model_input: columns that get a `_vel` twin."""
    return not sum(term in col for term in ['force', 'pelvis_', '_vel', '_0', '_1', '_2', '_3', '_4', '_5'])


def model_states_column_names() -> list[str]:
    """opt.model_states_column_names for the no-arm model with kinematic velocities (63)."""
    cols = list(MODEL_STATES_COLUMN_NAMES_NO_ARM)
    for joint_name in JOINTS_3D:
        cols += [joint_name + '_' + axis + '_angular_vel' for axis in ['x', 'y', 'z']]
    cols += [f'{col}_vel' for col in cols if _vel_col_filter(col)]
    return cols


MODEL_STATES_COLUMNS = model_states_column_names()
KINEMATIC_COL_LOC = [i for i, c in enumerate(MODEL_STATES_COLUMNS) if 'force' not in c]     # 51 inputs
KINETIC_COL_LOC = [i for i, c in enumerate(MODEL_STATES_COLUMNS) if i not in KINEMATIC_COL_LOC]  # 12 outputs
GRF_OSIM_COL_LOC = [i for i, c in enumerate(OSIM_DOF_COLUMNS) if 'force' in c and '_cop_' not in c]
COP_OSIM_COL_LOC = [i for i, c in enumerate(OSIM_DOF_COLUMNS) if '_cop_' in c]
KINEMATIC_OSIM_COL_LOC = [i for i, c in enumerate(OSIM_DOF_COLUMNS) if 'force' not in c]
assert len(MODEL_STATES_COLUMNS) == 63 and len(KINEMATIC_COL_LOC) == 51 and len(KINETIC_COL_LOC) == 12


# ── data/rotation_conversions.py (pytorch3d) ──────────────────────────────────

def _axis_angle_rotation(axis: str, angle: np.ndarray) -> np.ndarray:
    cos, sin = np.cos(angle), np.sin(angle)
    one, zero = np.ones_like(angle), np.zeros_like(angle)
    if axis == 'X':
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == 'Y':
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == 'Z':
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError('letter must be either X, Y or Z.')
    return np.stack(R_flat, -1).reshape(angle.shape + (3, 3))


def euler_angles_to_matrix(euler_angles: np.ndarray, convention: str) -> np.ndarray:
    euler_angles = np.asarray(euler_angles, dtype=np.float64)
    if euler_angles.ndim == 0 or euler_angles.shape[-1] != 3:
        raise ValueError('Invalid input euler angles.')
    if len(convention) != 3 or convention[1] in (convention[0], convention[2]):
        raise ValueError(f'Invalid convention {convention}.')
    matrices = [_axis_angle_rotation(c, euler_angles[..., i]) for i, c in enumerate(convention)]
    return np.matmul(np.matmul(matrices[0], matrices[1]), matrices[2])


def _angle_from_tan(axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool):
    i1, i2 = {'X': (2, 1), 'Y': (0, 2), 'Z': (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in ['XY', 'YZ', 'ZX']
    if horizontal == even:
        return np.arctan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return np.arctan2(-data[..., i2], data[..., i1])
    return np.arctan2(data[..., i2], -data[..., i1])


def _index_from_letter(letter: str) -> int:
    return {'X': 0, 'Y': 1, 'Z': 2}[letter]


def matrix_to_euler_angles(matrix: np.ndarray, convention: str) -> np.ndarray:
    i0 = _index_from_letter(convention[0])
    i2 = _index_from_letter(convention[2])
    tait_bryan = i0 != i2
    if tait_bryan:
        central_angle = np.arcsin(matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0))
    else:
        central_angle = np.arccos(matrix[..., i0, i0])
    o = (_angle_from_tan(convention[0], convention[1], matrix[..., i2], False, tait_bryan),
         central_angle,
         _angle_from_tan(convention[2], convention[1], matrix[..., i0, :], True, tait_bryan))
    return np.stack(o, -1)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """First two rows of the rotation matrix (pytorch3d convention)."""
    batch_dim = matrix.shape[:-2]
    return matrix[..., :2, :].reshape(batch_dim + (6,))


def rotation_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


# ── data/quaternion.py ────────────────────────────────────────────────────────

def euler_to_6v(q: np.ndarray, convention: str = 'XYZ') -> np.ndarray:
    assert q.shape[-1] == 3
    return matrix_to_rotation_6d(euler_angles_to_matrix(q, convention))


def euler_to_angular_velocity(q: np.ndarray, sampling_fre: float, convention: str = 'XYZ') -> np.ndarray:
    """Upstream formula verbatim: difference of consecutive rotation matrices
    (R_t - R_{t+1}, last row repeated), skew part x fs x 0.5. The formula and its sign
    are kept so that the features match the upstream ones."""
    assert q.shape[-1] == 3
    mat = euler_angles_to_matrix(q, convention)
    mat_diff = mat.copy()
    mat_diff[:-1] = mat_diff[:-1] - mat_diff[1:]
    mat_diff[-1] = mat_diff[-2]
    angular_velocity = np.stack([mat_diff[:, 2, 1] - mat_diff[:, 1, 2],
                                 mat_diff[:, 0, 2] - mat_diff[:, 2, 0],
                                 mat_diff[:, 1, 0] - mat_diff[:, 0, 1]], axis=1) * sampling_fre * 0.5
    return angular_velocity


# ── model/utils.py ────────────────────────────────────────────────────────────

def data_filter(data, cut_off_fre, sampling_fre, filter_order=4):
    from scipy.signal import butter, filtfilt
    fre = cut_off_fre / (sampling_fre / 2)
    b, a = butter(filter_order, fre, 'lowpass')
    if len(data.shape) == 1:
        return filtfilt(b, a, data)
    return filtfilt(b, a, data, axis=0)


def spline_fitting_1d(data_, step_to_resample, der=0):
    from scipy import interpolate as interpo
    assert len(data_.shape) == 1
    data_ = data_.reshape(1, -1)
    tck, step = interpo.splprep(data_, u=range(data_.shape[1]), s=0)
    data_resampled = interpo.splev(step_to_resample, tck, der=der)
    return np.column_stack(data_resampled)


def update_d_dd(q, dt):
    dq = np.zeros(q.shape)
    dq[1:] = (q[1:] - q[:-1]) / dt
    ddq = np.zeros(q.shape)
    ddq[1:-1] = (q[2:] - 2 * q[1:-1] + q[:-2]) / (dt * dt)
    return dq, ddq


def _torch_median(x: np.ndarray) -> float:
    """torch.Tensor.median(): the lower median for even counts (numpy averages the two)."""
    s = np.sort(np.asarray(x).ravel())
    return float(s[(len(s) - 1) // 2])


def align_moving_direction(poses: np.ndarray, column_names: list[str],
                           exclude_trial_with_large_angle_diff: bool = True):
    """Rotate the trial about the vertical (y) axis so the median pelvis heading
    faces +x. Returns (poses_aligned, rot_mat) or (False, None) when the
    pelvis heading range exceeds 45 deg (training exclusion). Applied to pelvis
    orientation, pelvis position, both GRF vectors and both normed CoP vectors,
    exactly as upstream."""
    pose_clone = np.array(poses, dtype=np.float64, copy=True)
    pelvis_orientation_col_loc = [column_names.index(col) for col in JOINTS_3D_ALL['pelvis']]
    p_pos_col_loc = [column_names.index(col) for col in [f'pelvis_t{x}' for x in ['x', 'y', 'z']]]
    r_grf_col_loc = [column_names.index(col) for col in ['calcn_r_force_vx', 'calcn_r_force_vy', 'calcn_r_force_vz']]
    l_grf_col_loc = [column_names.index(col) for col in ['calcn_l_force_vx', 'calcn_l_force_vy', 'calcn_l_force_vz']]
    r_cop_col_loc = [column_names.index(col) for col in [f'calcn_r_force_normed_cop_{x}' for x in ['x', 'y', 'z']]]
    l_cop_col_loc = [column_names.index(col) for col in [f'calcn_l_force_normed_cop_{x}' for x in ['x', 'y', 'z']]]

    pelvis_orientation = euler_angles_to_matrix(pose_clone[:, pelvis_orientation_col_loc], 'ZXY')
    angles = np.arctan2(-pelvis_orientation[:, 0, 2], pelvis_orientation[:, 2, 2])
    if exclude_trial_with_large_angle_diff and np.rad2deg(angles.max() - angles.min()) > 45:
        return False, None
    angle = _torch_median(angles)
    rot_mat = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])

    pose_clone[:, pelvis_orientation_col_loc] = matrix_to_euler_angles(rot_mat[None] @ pelvis_orientation, 'ZXY')
    for loc in (p_pos_col_loc, r_grf_col_loc, l_grf_col_loc, r_cop_col_loc, l_cop_col_loc):
        pose_clone[:, loc] = pose_clone[:, loc] @ rot_mat.T
    return pose_clone, rot_mat


def is_lumbar_rotation_reasonable(states: np.ndarray, column_names: list[str]) -> bool:
    lumbar_rotation_col_loc = column_names.index('lumbar_rotation')
    return not (np.abs(np.mean(states[:, lumbar_rotation_col_loc])) > np.deg2rad(45))


def convert_addb_state_to_model_input(states: np.ndarray, osim_columns: list[str],
                                      joints_3d: dict, sampling_fre: float):
    """model/utils.py::convert_addb_state_to_model_input without pandas.

    states: (T, 35) in OSIM_DOF_COLUMNS order (aligned). Returns
    (model_states (T, 63) in MODEL_STATES_COLUMNS order, pos_vec) with the
    pelvis translation still a position (guess_vel_and_replace_txtytz replaces
    it with a velocity afterwards, as upstream)."""
    cols: dict[str, np.ndarray] = {c: np.array(states[:, i], dtype=np.float64) for i, c in enumerate(osim_columns)}
    order = list(osim_columns)

    # shift root position to start in (x,y) = (0,0)
    pos_vec = [cols['pelvis_tx'][0], cols['pelvis_ty'][0], cols['pelvis_tz'][0]]
    for c in ('pelvis_tx', 'pelvis_ty', 'pelvis_tz'):
        cols[c] = cols[c] - cols[c][0]

    # remove frozen dof
    for frozen_col in FROZEN_DOFS:
        if frozen_col in cols:
            del cols[frozen_col]
            order.remove(frozen_col)

    # convert euler to 6v
    for joint_name, joints_with_3_dof in joints_3d.items():
        joint_6v = euler_to_6v(np.stack([cols[c] for c in joints_with_3_dof], axis=1), 'ZXY')
        for i in range(6):
            cols[joint_name + '_' + str(i)] = joint_6v[:, i]
            order.append(joint_name + '_' + str(i))

    for joint_name, joints_with_3_dof in joints_3d.items():
        joint_angular_v = euler_to_angular_velocity(np.stack([cols[c] for c in joints_with_3_dof], axis=1),
                                                    sampling_fre, 'ZXY')
        joint_angular_v = data_filter(joint_angular_v, 15, sampling_fre, 4)
        for joints_euler_name in joints_with_3_dof:
            del cols[joints_euler_name]
            order.remove(joints_euler_name)
        for i, axis in enumerate(['x', 'y', 'z']):
            cols[joint_name + '_' + axis + '_angular' + '_vel'] = joint_angular_v[:, i]
            order.append(joint_name + '_' + axis + '_angular' + '_vel')

    vel_col_names = [f'{col}_vel' for col in order if _vel_col_filter(col)]
    kinematics_np = np.stack([cols[col] for col in order if _vel_col_filter(col)], axis=1)
    kinematics_np_filtered = data_filter(kinematics_np, 15, sampling_fre, 4)
    kinematics_vel = np.stack([spline_fitting_1d(kinematics_np_filtered[:, i_col],
                                                 range(kinematics_np_filtered.shape[0]), 1).ravel()
                               for i_col in range(kinematics_np_filtered.shape[1])]).T
    for name, i in zip(vel_col_names, range(kinematics_vel.shape[1])):
        cols[name] = kinematics_vel[:, i]
        order.append(name)

    assert order == MODEL_STATES_COLUMNS, f'column order mismatch:\n{order}\n{MODEL_STATES_COLUMNS}'
    out = np.stack([cols[c] for c in order], axis=1)
    return out, pos_vec


# ── data/addb_dataset.py ──────────────────────────────────────────────────────

def jitter_break_points(converted_pose: np.ndarray, converted_column_names: list[str], dt: float) -> list[int]:
    """divide_jittery_trials(): frame indices whose linear acceleration / angular
    velocity exceed the upstream limits. Applied to the converted states while
    pelvis_tx/ty/tz are still positions (upstream order)."""
    linear_acc_limit = 320          # 320 m/s^2
    angular_v_limit = np.deg2rad(2000)          # 2000 deg/s
    rot_mat_angular_v_limit = angular_v_limit

    pos_col = ['pelvis_tx', 'pelvis_ty', 'pelvis_tz']
    pos_col_loc = [converted_column_names.index(col) for col in pos_col]
    rot_mat_col = [col for col in converted_column_names if '_vel' not in col and
                   ('_0' in col or '_1' in col or '_2' in col or '_3' in col or '_4' in col or '_5' in col)]
    rot_mat_col_loc = [converted_column_names.index(col) for col in rot_mat_col]
    euler_angle_col = [col for col in converted_column_names if '_vel' not in col and
                       ('angle' in col or 'elbow' in col or 'pro_sup' in col or 'wrist' in col)]
    euler_angle_col_loc = [converted_column_names.index(col) for col in euler_angle_col]

    vel, acc = update_d_dd(converted_pose, dt)
    pos_break_point = np.where(acc[:, pos_col_loc] > linear_acc_limit)[0]
    euler_angle_break_point = np.where(vel[:, euler_angle_col_loc] > angular_v_limit)[0]
    rot_mat_break_point = np.where(vel[:, rot_mat_col_loc] > rot_mat_angular_v_limit)[0]
    break_point_list = list(set(np.concatenate([pos_break_point, euler_angle_break_point, rot_mat_break_point]).flatten()))
    break_point_list.sort()
    return [int(b) for b in break_point_list]


def jitter_sub_trials(T: int, break_point_list: list[int]) -> list[tuple[int, int]]:
    """[start, end) ranges divide_jittery_trials() keeps: when there are break
    points, [b_i + 2, b_{i+1} - 2) between consecutive points (0 and T
    included); without break points the whole trial."""
    if not break_point_list:
        return [(0, T)]
    pts = [0] + list(break_point_list) + [T]
    return [(pts[i] + 2, pts[i + 1] - 2) for i in range(len(pts) - 1) if pts[i + 1] - 2 > pts[i] + 2]


def walking_velocity_from_position(body_center: np.ndarray, sampling_rate: float, height_m: float) -> np.ndarray:
    """guess_vel_and_replace_txtytz() for an overground / belt-unrolled trial:
    10 Hz low-pass of the pelvis position, forward difference x fs (last sample
    repeated), divided by the subject height."""
    body_center = data_filter(body_center, 10, sampling_rate).astype(np.float32)
    vel_from_t_trial = np.diff(body_center, axis=0) * sampling_rate
    vel_from_t_trial = np.concatenate([vel_from_t_trial, vel_from_t_trial[-1][None, :]], axis=0)
    return vel_from_t_trial / height_m
