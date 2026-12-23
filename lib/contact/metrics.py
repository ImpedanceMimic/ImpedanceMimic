"""Ground-reaction-force, centre-of-pressure and kinematics metrics used by the evaluation scripts.

All functions operate on numpy arrays of shape (T,) or (T, k).
BW = body weight in newtons.
Contact mask: bool array (T,), True where the foot is in ground contact.
"""
from __future__ import annotations
import numpy as np

FOOT_BODIES = ('calcn_r', 'toes_r', 'calcn_l', 'toes_l')   # same order as the end-effector ids of rl/env.py


def ref_foot_positions(mj_model, qpos: np.ndarray) -> np.ndarray:
    """World xyz of calcn / toes (both feet) for every reference frame, by forward
    kinematics of the reference qpos on the same per-subject model the policy
    runs in. Returns (T, 4, 3) in FOOT_BODIES order; NaN rows for NaN frames."""
    import mujoco
    d = mujoco.MjData(mj_model)
    ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES]
    out = np.full((len(qpos), 4, 3), np.nan)
    for t in range(len(qpos)):
        if np.any(np.isnan(qpos[t])):
            continue
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(mj_model, d)
        out[t] = d.xpos[ids]
    return out


def foot_frame_cop(cop_xy: np.ndarray, calcn_xyz: np.ndarray, toes_xyz: np.ndarray,
                   side: str) -> np.ndarray:
    """CoP relative to the foot: origin at the calcaneus, AP axis along the horizontal
    calcn → toes heading (positive forward), ML axis positive laterally for either foot.
    This removes root drift and foot-placement error from the CoP comparison: a
    world-frame CoP error follows the horizontal drift of the pelvis and says little
    about the contact model.
    cop_xy (T, >=2) world horizontal; calcn_xyz / toes_xyz (T, 3) world. Returns (T, 2) [AP, ML] in metres."""
    h = toes_xyz[:, :2] - calcn_xyz[:, :2]
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
    dlt = cop_xy[:, :2] - calcn_xyz[:, :2]
    ap = (dlt * h).sum(1)
    left = dlt[:, 1] * h[:, 0] - dlt[:, 0] * h[:, 1]    # along (-h_y, h_x): left of heading
    ml = -left if side == 'r' else left                  # lateral +
    return np.stack([ap, ml], axis=1)


def bw_fz_rmse(fz_sim: np.ndarray, fz_ref: np.ndarray, bw: float) -> float:
    """RMS error of the vertical GRF, normalised by body weight. fz arrays in newtons."""
    return float(np.sqrt(np.mean((fz_sim - fz_ref) ** 2)) / bw)


def bw_fz_peak_err(fz_sim: np.ndarray, fz_ref: np.ndarray, bw: float) -> float:
    """Absolute error of the peak vertical GRF, normalised by body weight. fz arrays in newtons."""
    return float(abs(fz_sim.max() - fz_ref.max()) / bw)


def cop_rmse(
    cop_sim: np.ndarray,
    cop_ref: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    RMS CoP error over the masked frames, per axis.

    cop_sim, cop_ref: (T, 2) or (T, 3), world x / y (AP, ML)
    mask: (T,) bool, True on the frames to score (foot in contact, CoP defined)
    Returns (2,) [AP_rmse, ML_rmse] in metres.
    """
    diff = cop_sim[mask, :2] - cop_ref[mask, :2]
    return np.sqrt(np.mean(diff ** 2, axis=0))


def contact_timing_err(
    contact_sim: np.ndarray,
    contact_ref: np.ndarray,
    dt: float,
) -> dict[str, float]:
    """
    Contact onset / offset timing errors in seconds.

    contact_sim, contact_ref: (T,) bool, True when the foot is in contact
    Returns {'onset_rmse_s', 'offset_rmse_s'}: RMS of the per-event timing errors. Events are paired in order of
    occurrence (the k-th simulated onset with the k-th reference onset); NaN when either signal has no event.
    """
    def _events(mask):
        onsets  = np.where(np.diff(mask.astype(int)) ==  1)[0] + 1
        offsets = np.where(np.diff(mask.astype(int)) == -1)[0] + 1
        return onsets, offsets

    on_s, off_s = _events(contact_sim)
    on_r, off_r = _events(contact_ref)

    def _pair_rmse(a, b):
        n = min(len(a), len(b))
        if n == 0:
            return float('nan')
        return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)) * dt)

    return {
        'onset_rmse_s':  _pair_rmse(on_s, on_r),
        'offset_rmse_s': _pair_rmse(off_s, off_r),
    }


def fz_contact_mask(fz: np.ndarray, bw: float, thresh_bw: float = 0.02) -> np.ndarray:
    """Bool mask: True where Fz > thresh_bw * BW."""
    return fz > thresh_bw * bw


def pearson_r(sim: np.ndarray, ref: np.ndarray) -> float:
    """
    Pearson correlation between two signals over all frames.
    Bounded in [-1, 1]. It measures how well the waveform shape is tracked and ignores an additive bias.
    Returns NaN if either signal is constant.
    """
    if sim.std() == 0 or ref.std() == 0:
        return float('nan')
    return float(np.corrcoef(sim, ref)[0, 1])


def grf_nrmse_pct_bw(fz_sim_bw: np.ndarray, fz_ref_bw: np.ndarray) -> float:
    """
    GRF RMSE in %BW over all frames. Inputs are already normalised by body weight.
    Swing contributes 0 when both signals are ≈ 0; false contact is penalised.
    """
    return float(np.sqrt(np.mean((fz_sim_bw - fz_ref_bw) ** 2)) * 100)


def grf_residual_pct_bw(fz_sim_bw: np.ndarray, fz_ref_bw: np.ndarray) -> float:
    """Mean signed bias (sim − ref) in %BW over all frames. Negative = under-prediction."""
    return float(np.mean(fz_sim_bw - fz_ref_bw) * 100)


def cop_diff_mm(cop_sim: np.ndarray, cop_ref: np.ndarray, mask: np.ndarray) -> float:
    """
    Mean Euclidean CoP error in mm on the frames where mask is True
    (measurement and simulation both in contact; the CoP is undefined in swing).
    cop arrays: (T, 2) horizontal-plane coordinates in metres. Returns NaN for an empty mask.
    """
    if not mask.any():
        return float('nan')
    d = np.linalg.norm(cop_sim[mask, :2] - cop_ref[mask, :2], axis=1)
    return float(np.mean(d) * 1000)


def kinematics_rmse_deg(q_sim: np.ndarray, q_ref: np.ndarray) -> float:
    """
    Joint-angle RMSE in degrees over all joints and frames.
    q arrays: (T, njoint) in radians. Zero by definition for a kinematic replay.
    """
    return float(np.degrees(np.sqrt(np.mean((q_sim - q_ref) ** 2))))


def summary(
    fz_sim: np.ndarray,
    fz_ref: np.ndarray,
    cop_sim: np.ndarray,
    cop_ref: np.ndarray,
    bw: float,
    dt: float,
) -> dict[str, float]:
    """
    Vertical-GRF, CoP and contact-timing metrics in one call.
    fz arrays are (T,) in newtons, cop arrays (T, 2) [x, y] in metres, bw in newtons, dt in seconds.
    Returns a flat dict suitable for logging.
    """
    mask = fz_contact_mask(fz_ref, bw) & (fz_sim > 0) & ~np.any(np.isnan(cop_sim), axis=1)

    cop_err = cop_rmse(cop_sim, cop_ref, mask) if mask.any() else np.array([np.nan, np.nan])
    timing   = contact_timing_err(fz_sim > 0.02 * bw, fz_ref > 0.02 * bw, dt)

    return {
        'fz_rmse_bw':      bw_fz_rmse(fz_sim, fz_ref, bw),
        'fz_peak_err_bw':  bw_fz_peak_err(fz_sim, fz_ref, bw),
        'cop_ap_rmse_m':   float(cop_err[0]),
        'cop_ml_rmse_m':   float(cop_err[1]),
        **timing,
    }
