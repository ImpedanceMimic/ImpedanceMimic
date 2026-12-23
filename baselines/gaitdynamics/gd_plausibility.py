"""
Physical plausibility of the forces predicted by GaitDynamics on the eval sets of
a run. Each quantity counts violations that a contact simulator excludes by
construction:
  neg        vertical force < -0.02 BW on a foot (the ground can only push)
  phantom    predicted Fy > 0.05 BW while the plates say the foot is unloaded (< 0.02 BW)
  missed     predicted Fy < 0.02 BW while the plates say the foot carries > 0.2 BW
  flight     frames where the measured total vertical force is < 0.05 BW (airborne):
             mean predicted total Fy and fraction of these frames predicted > 0.1 BW
  cone       |F_horizontal| / Fy above the friction coefficient of the simulation
             model (1.0) and above 0.8, on frames with predicted Fy > 0.05 BW
  cop_out    predicted CoP outside the foot box of rl/validation/validate.py (AP -8..30 cm
             from the calcaneus, |ML| < 8 cm) on loaded frames
  jerk       mean |dFy|/dt per foot in BW/s (the grf_jerk_bwps definition of validate.py)
  newton     RMS over frames of sum(Fy) - m (a_CoM + g) in BW, i.e. how consistent the
             predicted total vertical force is with the body's own motion
             (the kinematics are AddBiomechanics pass 2, so the measured force is
             consistent by construction; a simulated force is consistent with the
             simulated motion by construction)
The table has one line per activity. Columns marked p/m give the value for the
predicted forces next to the same quantity for the measured forces.

  python baselines/gaitdynamics/gd_plausibility.py --run <run_dir> [--max-trials N] [--no-newton]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO / 'rl'))
sys.path.insert(0, str(_REPO))
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

from lib.contact import metrics as M
from gd_data import G, clip_cache_path, eval_sets, load_clip_features
from eval_gaitdynamics import clip_arrays, load_model, predict_clip, resolve_run

BOX = dict(ap_lo=-0.08, ap_hi=0.30, ml=0.08)


def com_accel_bw(h5_path, mass_kg, dt):
    """Vertical force implied by the motion, m (a_CoM,vertical + g) / BW per frame, from the
    kinematics of the clip (MuJoCo forward kinematics, CoM height low-passed at 15 Hz)."""
    import h5py, mujoco
    from scipy.signal import butter, filtfilt
    from model_utils import load_canonical, make_subject_model, subject_idx_from_key
    from reference_np import _subject_key_from_h5, build_qpos_map
    global _LM, _MODELS
    if '_LM' not in globals():
        _LM, _MODELS = load_canonical('falisse8-v1', 'material-run-003'), {}
    key = _subject_key_from_h5(h5_path)
    if key not in _MODELS:
        _MODELS[key] = make_subject_model(_LM, subject_idx_from_key(_LM, key))
    ms = _MODELS[key]
    with h5py.File(h5_path) as h:
        q = h['q'][:].astype(np.float64)
        dof = [n.decode() if isinstance(n, bytes) else str(n) for n in h.attrs['dof_names']]
    fm, coupled = build_qpos_map(ms, dof)
    d = mujoco.MjData(ms)
    z = np.zeros(len(q))
    root = ms.body_rootid[2]
    for t in range(len(q)):
        qp = np.zeros(ms.nq)
        for col, adr in fm.items():
            qp[adr] = q[t, col]
        for a1, a2, coef in coupled:
            if a2 is not None:
                qp[a1] = sum(c * qp[a2] ** k for k, c in enumerate(coef))
        d.qpos[:] = qp
        mujoco.mj_kinematics(ms, d)
        mujoco.mj_comPos(ms, d)
        z[t] = d.subtree_com[root, 2]
    b, c = butter(4, 15 / (0.5 / dt), 'low')
    acc = np.gradient(np.gradient(filtfilt(b, c, z), dt), dt)
    m_model = float(ms.body_subtreemass[root])
    return m_model * (acc + G) / (mass_kg * G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--max-trials', type=int, default=None)
    ap.add_argument('--no-newton', action='store_true')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    run_dir = resolve_run(args.run)
    import json
    cfg = json.load(open(os.path.join(run_dir, 'manifest.json')))['cfg']
    model, norm, _ = load_model(os.path.join(run_dir, 'checkpoints', 'final.pt'), args.device)
    eval_large_turn = str(cfg.get('eval_large_turn', 'identity'))
    acc = defaultdict(lambda: defaultdict(float))
    n_clips = 0
    for entry in eval_sets(cfg):
        trials = entry['trials'][:args.max_trials] if args.max_trials else entry['trials']
        for h5 in trials:
            if not clip_cache_path(h5).exists():
                continue
            feat = load_clip_features(h5)
            m = feat['meta']
            states = feat['states_noalign'] if (m['large_turn'] and eval_large_turn == 'identity' and 'states_noalign' in feat) else feat['states']
            pred = predict_clip(states, model, norm, args.device)
            arrs = clip_arrays(feat, pred, eval_large_turn)
            ok = arrs['ok']
            act = m['activity']
            a = acc[act]
            n_clips += 1
            dt = m['dt']
            fy_tot_pred = np.zeros(ok.sum()); fy_tot_meas = np.zeros(ok.sum())
            for side in ('r', 'l'):
                Fp = arrs[f'grf_sim_{side}'][ok]; Fm = arrs[f'grf_meas_{side}'][ok]
                fy_p, fy_m = Fp[:, 2], Fm[:, 2]
                fy_tot_pred += fy_p; fy_tot_meas += fy_m
                a['frames'] += len(fy_p)
                a['neg'] += float((fy_p < -0.02).sum())
                a['phantom'] += float(((fy_p > 0.05) & (fy_m < 0.02)).sum())
                a['unloaded'] += float((fy_m < 0.02).sum())
                a['missed'] += float(((fy_p < 0.02) & (fy_m > 0.2)).sum())
                a['loaded'] += float((fy_m > 0.2).sum())
                lp = fy_p > 0.05; lm = fy_m > 0.05
                hp = np.linalg.norm(Fp[:, :2], axis=1); hm = np.linalg.norm(Fm[:, :2], axis=1)
                a['cone_n'] += float(lp.sum()); a['cone_1.0'] += float((hp[lp] > 1.0 * fy_p[lp]).sum()); a['cone_0.8'] += float((hp[lp] > 0.8 * fy_p[lp]).sum())
                a['mcone_n'] += float(lm.sum()); a['mcone_1.0'] += float((hm[lm] > 1.0 * fy_m[lm]).sum()); a['mcone_0.8'] += float((hm[lm] > 0.8 * fy_m[lm]).sum())
                cfs = arrs[f'cop_foot_sim_{side}'][ok]; cfm = arrs[f'cop_foot_meas_{side}'][ok]
                vp = lp & ~np.isnan(cfs).any(1); vm = lm & ~np.isnan(cfm).any(1)
                outp = (cfs[vp, 0] < BOX['ap_lo']) | (cfs[vp, 0] > BOX['ap_hi']) | (np.abs(cfs[vp, 1]) > BOX['ml'])
                outm = (cfm[vm, 0] < BOX['ap_lo']) | (cfm[vm, 0] > BOX['ap_hi']) | (np.abs(cfm[vm, 1]) > BOX['ml'])
                a['cop_n'] += float(vp.sum()); a['cop_out'] += float(outp.sum())
                a['mcop_n'] += float(vm.sum()); a['mcop_out'] += float(outm.sum())
                a['jerk_p'] += float(np.abs(np.diff(fy_p) / dt).sum()); a['jerk_m'] += float(np.abs(np.diff(fy_m) / dt).sum()); a['jerk_n'] += len(fy_p) - 1
            flight = fy_tot_meas < 0.05
            a['flight_n'] += float(flight.sum()); a['flight_pred_sum'] += float(fy_tot_pred[flight].sum())
            a['flight_over'] += float((fy_tot_pred[flight] > 0.1).sum())
            if not args.no_newton:
                nw = com_accel_bw(h5, m['mass_kg'], dt)[ok]
                a['newton_p'] += float(((fy_tot_pred - nw) ** 2).sum()); a['newton_m'] += float(((fy_tot_meas - nw) ** 2).sum()); a['newton_n'] += len(nw)
    print(f'{run_dir}: {n_clips} clips')
    hdr = f"{'activity':9s} {'frames':>7s} {'neg%':>6s} {'phantom%':>9s} {'missed%':>8s} {'flight: n':>9s} {'meanFy':>7s} {'>0.1BW%':>8s} {'cone>1 p/m %':>13s} {'cone>.8 p/m %':>14s} {'CoP out p/m %':>14s} {'jerk p/m BW/s':>14s} {'newton p/m BW':>14s}"
    print(hdr)
    tot = defaultdict(float)
    for act in ['walk', 'stand', 'run', 'lateral', 'flexion', 'jump'] + sorted(k for k in acc if k not in ('walk', 'stand', 'run', 'lateral', 'flexion', 'jump')):
        if act not in acc:
            continue
        a = acc[act]
        for k, v in a.items():
            tot[k] += v
        for name, a_ in ((act, a),):
            pc = lambda x, n: 100 * x / max(1, n)
            print(f"{name:9s} {int(a_['frames']):7d} {pc(a_['neg'], a_['frames']):6.2f} {pc(a_['phantom'], a_['unloaded']):9.1f} {pc(a_['missed'], a_['loaded']):8.1f} "
                  f"{int(a_['flight_n']):9d} {a_['flight_pred_sum'] / max(1, a_['flight_n']):7.3f} {pc(a_['flight_over'], a_['flight_n']):8.1f} "
                  f"{pc(a_['cone_1.0'], a_['cone_n']):6.2f}/{pc(a_['mcone_1.0'], a_['mcone_n']):5.2f} {pc(a_['cone_0.8'], a_['cone_n']):6.2f}/{pc(a_['mcone_0.8'], a_['mcone_n']):6.2f} "
                  f"{pc(a_['cop_out'], a_['cop_n']):6.1f}/{pc(a_['mcop_out'], a_['mcop_n']):6.1f} "
                  f"{a_['jerk_p'] / max(1, a_['jerk_n']):6.2f}/{a_['jerk_m'] / max(1, a_['jerk_n']):6.2f} "
                  + (f"{np.sqrt(a_['newton_p'] / max(1, a_['newton_n'])):6.3f}/{np.sqrt(a_['newton_m'] / max(1, a_['newton_n'])):6.3f}" if a_['newton_n'] else '     –'))
    a_ = tot; pc = lambda x, n: 100 * x / max(1, n)
    print(f"{'ALL':9s} {int(a_['frames']):7d} {pc(a_['neg'], a_['frames']):6.2f} {pc(a_['phantom'], a_['unloaded']):9.1f} {pc(a_['missed'], a_['loaded']):8.1f} "
          f"{int(a_['flight_n']):9d} {a_['flight_pred_sum'] / max(1, a_['flight_n']):7.3f} {pc(a_['flight_over'], a_['flight_n']):8.1f} "
          f"{pc(a_['cone_1.0'], a_['cone_n']):6.2f}/{pc(a_['mcone_1.0'], a_['mcone_n']):5.2f} {pc(a_['cone_0.8'], a_['cone_n']):6.2f}/{pc(a_['mcone_0.8'], a_['mcone_n']):6.2f} "
          f"{pc(a_['cop_out'], a_['cop_n']):6.1f}/{pc(a_['mcop_out'], a_['mcop_n']):6.1f} "
          f"{a_['jerk_p'] / max(1, a_['jerk_n']):6.2f}/{a_['jerk_m'] / max(1, a_['jerk_n']):6.2f} "
          + (f"{np.sqrt(a_['newton_p'] / max(1, a_['newton_n'])):6.3f}/{np.sqrt(a_['newton_m'] / max(1, a_['newton_n'])):6.3f}" if a_['newton_n'] else '     –'))


if __name__ == '__main__':
    main()
