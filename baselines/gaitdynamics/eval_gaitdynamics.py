"""
Stage 3: run a trained GaitDynamics refinement model on the eval sets of its
split and write metrics.csv files in the layout of rl/validation/validate.py
(one row per clip, segment ALL, plus the MEAN / STD rows), one
eval_<Dataset>_<subject>/ folder per set, so that summarize.py pools
GaitDynamics like the RL methods.

Inference replicates example_usage/gait_dynamics.py::predict_grf_and_missing_kinematics
of the upstream repository (stanfordnmbl/GaitDynamics):
  windows      stride-150 windows over the clip, the last one zero-padded and
               masked (get_overlapping_wins(..., including_shorter_than_window_len)).
               A clip shorter than 150 frames is one padded window (the RL methods
               are scored on every clip; the upstream demo script would skip it).
  model        EMA weights, eval mode. Input = normalised states x mask
               (kinetic columns and padded frames zero), output columns
               un-normalised.
  inverse      forces rotated back to the world (inverse_align_moving_direction).
               CoP = normed_cop * height / Fy_pred + calcaneus (inverse_norm_cops),
               invalid below 20 N of predicted vertical force.
  large turns  cfg eval_large_turn (or --eval-large-turn) sets how a clip whose
               heading range exceeds 45 deg is evaluated. 'identity' leaves it
               unaligned (identity rotation), as upstream inference does. 'align'
               aligns it like every other clip, which is the setting of
               configs/_base.yaml.

Metrics: the GRF / CoP subset of validate.compute_metrics with identical
definitions (Pearson r over both feet concatenated, NRMSE in BW, contact-masked
shear RMSE, world-frame and foot-frame CoP RMSE with the 8 cm plausibility gate)
and the same mapping of components to columns (fap_* = walking axis, fml_* =
lateral, marker grf_ap_col = 0). `f_fwd_*` / `f_lat_*` duplicate them under
unambiguous names.

  python baselines/gaitdynamics/eval_gaitdynamics.py --run <run_id or dir> [--ckpt final] [--max-trials N]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO / 'rl'))
sys.path.insert(0, str(_REPO))
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

from lib import paths
from lib.contact import metrics as M
from gd_data import G, WINDOW_LEN, ZERO_COP_N, clip_cache_path, eval_sets, load_clip_features
from gd_upstream_np import KINEMATIC_COL_LOC, KINETIC_COL_LOC, MODEL_STATES_COLUMNS
from gd_upstream_torch import Normalizer, TransformerEncoderArchitecture


def resolve_run(run: str):
    """Run directory from a path, or from a run id searched under $IMPEDANCEMIMIC_SCRATCH/runs/*/."""
    if os.path.isdir(run):
        return run
    hits = glob.glob(str(paths.SCRATCH / 'runs' / '*' / run))
    if len(hits) != 1:
        sys.exit(f'--run {run}: {len(hits)} matches under {paths.SCRATCH / "runs"}')
    return hits[0]


def load_model(ckpt_path, device):
    """Returns (model with the EMA weights in eval mode, normalizer, checkpoint dict)."""
    st = torch.load(ckpt_path, map_location=device)
    model = TransformerEncoderArchitecture(len(st['columns']), st['kinematic_col_loc']).to(device)
    model.load_state_dict(st['ema_state_dict'])
    model.eval()
    return model, Normalizer.from_state_dict(st['normalizer']), st


@torch.no_grad()
def predict_clip(states: np.ndarray, model, normalizer, device, batch_size=128):
    """(T, 63) raw states -> (T, 12) predicted kinetic columns (un-normalised)."""
    T = len(states)
    x = normalizer.normalize(torch.from_numpy(np.asarray(states, dtype=np.float32)))
    wins, masks, spans = [], [], []
    for s in range(0, T, WINDOW_LEN):
        e = min(T, s + WINDOW_LEN)
        data = torch.zeros(WINDOW_LEN, x.shape[1])
        mask = torch.zeros(WINDOW_LEN, x.shape[1])
        data[:e - s] = x[s:e]
        mask[:e - s, KINEMATIC_COL_LOC] = 1
        wins.append(data); masks.append(mask); spans.append((s, e))
    pred = np.zeros((T, len(KINETIC_COL_LOC)), dtype=np.float32)
    for i in range(0, len(wins), batch_size):
        xb = torch.stack(wins[i:i + batch_size]).to(device)
        mb = torch.stack(masks[i:i + batch_size]).to(device)
        out = model.predict_samples([xb], {'mask': mb})          # (B, 150, 63) normalised
        out = normalizer.unnormalize(out.cpu())
        for (s, e), o in zip(spans[i:i + batch_size], out):
            pred[s:e] = o[:e - s, KINETIC_COL_LOC].numpy()
    return pred


def _rot_y(h):
    """R_y(-h): OpenSim world (x, z) -> (forward, right) of heading h, the
    convention of the dataset fields grf_local / cop_local."""
    c, s = np.cos(h), np.sin(h)
    return lambda vx, vz: (c * vx - s * vz, s * vx + c * vz)


def to_sim_layout(v_os: np.ndarray, rot):
    """(T, 3) OpenSim-world vectors -> the sim-world columns of validate.py
    [x_mj = forward, y_mj = left, z_mj = up]."""
    fwd, right = rot(v_os[..., 0], v_os[..., 2])
    return np.stack([fwd, -right, v_os[..., 1]], axis=-1)


def clip_arrays(feat: dict, pred: np.ndarray, eval_large_turn: str):
    """Inverse-align the prediction, reconstruct the CoP, and lay everything out
    like validate.build_trial_arrs (per side, sim-world columns, BW units)."""
    m = feat['meta']
    R = feat['rot_mat']
    if m['large_turn'] and eval_large_turn == 'identity':
        R = np.eye(3)
    mass, height = m['mass_kg'], m['height_m']
    rot = _rot_y(float(feat['heading0']))
    arrs = {}
    for k, side in ((0, 'r'), (1, 'l')):
        F_al = pred[:, 6 * k:6 * k + 3].astype(np.float64)          # aligned frame, BW
        C_al = pred[:, 6 * k + 3:6 * k + 6].astype(np.float64)      # normed CoP, aligned frame
        F_w = F_al @ R                                              # inverse_align: R^T v
        C_w = C_al @ R
        # inverse_norm_cops
        fy = F_al[:, 1].copy()
        fy[fy == 0] = 1e-6
        vector = np.nan_to_num(C_w / fy[:, None] * height, posinf=0, neginf=0)
        cop_pred = vector + feat['calcn'][:, k].astype(np.float64)
        valid = F_al[:, 1] * mass * G >= ZERO_COP_N
        cop_pred[~valid] = np.nan
        grf_meas = feat['grf_bw'][:, 3 * k:3 * k + 3].astype(np.float64)
        cop_meas = feat['cop_os'][:, 3 * k:3 * k + 3].astype(np.float64)
        arrs[f'grf_sim_{side}'] = to_sim_layout(F_w, rot)
        arrs[f'grf_meas_{side}'] = to_sim_layout(grf_meas, rot)
        arrs[f'cop_sim_{side}'] = to_sim_layout(cop_pred, rot)[:, :2]
        arrs[f'cop_meas_{side}'] = to_sim_layout(cop_meas, rot)[:, :2]
        calcn = to_sim_layout(feat['calcn'][:, k].astype(np.float64), rot)
        toes = to_sim_layout(feat['toes'][:, k].astype(np.float64), rot)
        arrs[f'cop_foot_sim_{side}'] = M.foot_frame_cop(arrs[f'cop_sim_{side}'], calcn, toes, side)
        arrs[f'cop_foot_meas_{side}'] = M.foot_frame_cop(arrs[f'cop_meas_{side}'], calcn, toes, side)
    arrs['ok'] = ~np.isnan(feat['grf_bw']).any(1)
    return arrs


def compute_metrics(arrs: dict, bw: float) -> dict:
    """The GRF / CoP part of validate.compute_metrics, with the same definitions and the same
    mapping of components to columns (fap_* = component 0 = walking axis, fml_* = component 1)."""
    ok = arrs['ok']
    fz_sim_both = np.concatenate([arrs['grf_sim_r'][ok, 2], arrs['grf_sim_l'][ok, 2]])
    fz_meas_both = np.concatenate([arrs['grf_meas_r'][ok, 2], arrs['grf_meas_l'][ok, 2]])
    c1_sim = np.concatenate([arrs['grf_sim_r'][ok, 1], arrs['grf_sim_l'][ok, 1]])
    c1_meas = np.concatenate([arrs['grf_meas_r'][ok, 1], arrs['grf_meas_l'][ok, 1]])
    c0_sim = np.concatenate([arrs['grf_sim_r'][ok, 0], arrs['grf_sim_l'][ok, 0]])
    c0_meas = np.concatenate([arrs['grf_meas_r'][ok, 0], arrs['grf_meas_l'][ok, 0]])
    row = dict(
        frames=int(ok.sum()), warmup_frames=0,
        grf_r=M.pearson_r(fz_sim_both, fz_meas_both),
        grf_ap_col=0,                                    # convention marker, as in validate.py
        fap_pearson_r=M.pearson_r(c0_sim, c0_meas),      # component 0 = walking axis (AP)
        fml_pearson_r=M.pearson_r(c1_sim, c1_meas),      # component 1 = lateral (ML)
        f_fwd_pearson_r=M.pearson_r(c0_sim, c0_meas),    # unambiguous: walking-axis component
        f_lat_pearson_r=M.pearson_r(c1_sim, c1_meas),    # unambiguous: lateral component
        fz_nrmse_pctbw=M.grf_nrmse_pct_bw(fz_sim_both, fz_meas_both),
        residual_pct_bw=M.grf_residual_pct_bw(fz_sim_both, fz_meas_both),
    )
    row['fz_nrmse_bw'] = row['fz_nrmse_pctbw'] / 100.0
    _fzr_s, _fzl_s = arrs['grf_sim_r'][ok, 2], arrs['grf_sim_l'][ok, 2]
    _fzr_m, _fzl_m = arrs['grf_meas_r'][ok, 2], arrs['grf_meas_l'][ok, 2]
    row['flight_frames_sim'] = int(((_fzr_s < 0.1) & (_fzl_s < 0.1)).sum())
    row['flight_frames_ref'] = int(((_fzr_m < 0.1) & (_fzl_m < 0.1)).sum())
    for side in ('r', 'l'):
        row[f'peak_fz_bw_{side}'] = float(np.nanmax(arrs[f'grf_sim_{side}'][ok, 2])) if ok.any() else float('nan')
        row[f'peak_fz_ref_bw_{side}'] = float(np.nanmax(arrs[f'grf_meas_{side}'][ok, 2])) if ok.any() else float('nan')
    row['peak_fz_bw'] = float(np.nanmean([row['peak_fz_bw_r'], row['peak_fz_bw_l']]))

    for side in ('r', 'l'):
        fs = arrs[f'grf_sim_{side}'][ok, 2] * bw
        fm = arrs[f'grf_meas_{side}'][ok, 2] * bw
        cs = arrs[f'cop_sim_{side}'][ok]
        cm = arrs[f'cop_meas_{side}'][ok]
        mask = (M.fz_contact_mask(fm, bw) & (fs > 0)
                & ~np.any(np.isnan(cs), axis=1) & ~np.any(np.isnan(cm), axis=1))
        row[f'fz_nrmse_pctbw_{side}'] = M.grf_nrmse_pct_bw(fs / bw, fm / bw)
        row[f'fz_pearson_{side}'] = M.pearson_r(fs / bw, fm / bw)
        row[f'fz_residual_pctbw_{side}'] = M.grf_residual_pct_bw(fs / bw, fm / bw)
        if mask.any():
            row[f'cop_ap_rmse_mm_{side}'] = float(1000 * np.sqrt(np.mean((cs[mask, 0] - cm[mask, 0]) ** 2)))
            row[f'cop_ml_rmse_mm_{side}'] = float(1000 * np.sqrt(np.mean((cs[mask, 1] - cm[mask, 1]) ** 2)))
        else:
            row[f'cop_ap_rmse_mm_{side}'] = float('nan')
            row[f'cop_ml_rmse_mm_{side}'] = float('nan')
        row[f'cop_diff_mm_{side}'] = M.cop_diff_mm(cs, cm, mask)
        cfs = arrs[f'cop_foot_sim_{side}'][ok]
        cfm = arrs[f'cop_foot_meas_{side}'][ok]
        fmask = mask & ~np.any(np.isnan(cfs), axis=1) & ~np.any(np.isnan(cfm), axis=1)
        plaus = ((cfm[:, 0] > -0.08) & (cfm[:, 0] < 0.30) & (np.abs(cfm[:, 1]) < 0.08))
        row[f'cop_foot_valid_frac_{side}'] = (float((fmask & plaus).sum() / fmask.sum()) if fmask.any() else float('nan'))
        fmask = fmask & plaus
        if fmask.any():
            row[f'cop_ap_rmse_foot_mm_{side}'] = float(1000 * np.sqrt(np.mean((cfs[fmask, 0] - cfm[fmask, 0]) ** 2)))
            row[f'cop_ml_rmse_foot_mm_{side}'] = float(1000 * np.sqrt(np.mean((cfs[fmask, 1] - cfm[fmask, 1]) ** 2)))
        else:
            row[f'cop_ap_rmse_foot_mm_{side}'] = float('nan')
            row[f'cop_ml_rmse_foot_mm_{side}'] = float('nan')
        fz_mask = M.fz_contact_mask(fm, bw)
        for _comp_idx, _comp_key in [(0, 'fap'), (1, 'fml'), (0, 'f_fwd'), (1, 'f_lat')]:
            _fs_sh = arrs[f'grf_sim_{side}'][ok, _comp_idx]
            _fm_sh = arrs[f'grf_meas_{side}'][ok, _comp_idx]
            row[f'{_comp_key}_rmse_bw_{side}'] = (float(np.sqrt(np.mean((_fs_sh[fz_mask] - _fm_sh[fz_mask]) ** 2)))
                                                  if fz_mask.any() else float('nan'))
    for k in ('cop_ap_rmse_mm', 'cop_ml_rmse_mm', 'cop_ap_rmse_foot_mm', 'cop_ml_rmse_foot_mm'):
        row[k] = float(np.nanmean([row[f'{k}_r'], row[f'{k}_l']]))
    for k in ('fap_rmse_bw', 'fml_rmse_bw', 'f_fwd_rmse_bw', 'f_lat_rmse_bw'):
        row[k] = (row[f'{k}_r'] + row[f'{k}_l']) / 2
    return row


def write_metrics_csv(rows, csv_path):
    """One row per clip, then the MEAN and STD rows over the numeric columns (NaN ignored)."""
    numeric_cols = [k for k, v in rows[0].items() if isinstance(v, (int, float, bool)) and k != 'segment']
    vals = {c: np.array([r.get(c, float('nan')) for r in rows], dtype=float) for c in numeric_cols}
    mean_row = {'trial': 'MEAN', 'segment': '', 'activity': '', 'survived': '',
                **{c: float(np.nanmean(vals[c])) for c in numeric_cols}}
    std_row = {'trial': 'STD', 'segment': '', 'activity': '', 'survived': '',
               **{c: float(np.nanstd(vals[c])) for c in numeric_cols}}
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows)
        w.writerow(mean_row)
        w.writerow(std_row)


def validate_run(run_dir, args):
    """Score one run on every eval set of its split and write <run_dir>/<eval set>/metrics.csv."""
    with open(os.path.join(run_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    cfg = manifest['cfg']
    ckpt = os.path.join(run_dir, 'checkpoints', f'{args.ckpt}.pt')
    device = torch.device(args.device)
    model, normalizer, _ = load_model(ckpt, device)
    eval_large_turn = args.eval_large_turn or str(cfg.get('eval_large_turn', 'identity'))
    sets = eval_sets(cfg)
    if args.subject:
        sets = [e for e in sets if e['subject'] in args.subject]
    run_id = os.path.basename(run_dir)
    print(f'{run_id}: {len(sets)} eval set(s) for split {cfg["split"]}', flush=True)
    for entry in sets:
        trials = entry['trials'][:args.max_trials] if args.max_trials else entry['trials']
        eval_name = args.eval_prefix + entry['name'][len('eval_'):] + (f'_ckpt{args.ckpt}' if args.ckpt != 'final' else '')
        eval_dir = os.path.join(run_dir, eval_name)
        os.makedirs(eval_dir, exist_ok=True)
        rows = []
        missing = [h for h in trials if not clip_cache_path(h).exists()]
        if missing:
            raise RuntimeError(f'{entry["subject"]}: {len(missing)} eval clips have no feature cache — run '
                               f'gd_features.py --config {manifest["config"]}')
        for h5 in trials:
            feat = load_clip_features(h5)
            m = feat['meta']
            states = feat['states']
            if m['large_turn'] and eval_large_turn == 'identity' and 'states_noalign' in feat:
                states = feat['states_noalign']
            pred = predict_clip(states, model, normalizer, device)
            arrs = clip_arrays(feat, pred, eval_large_turn)
            row = compute_metrics(arrs, m['bw_N'])
            stem = os.path.splitext(os.path.basename(h5))[0]
            rows.append({'trial': stem, 'segment': 'ALL', 'activity': m['activity'], 'survived': '',
                         'large_turn': bool(m['large_turn']), 'short': bool(m['short']), **row})
            if args.dump_pred:
                pdir = os.path.join(eval_dir, 'pred')
                os.makedirs(pdir, exist_ok=True)
                np.savez_compressed(os.path.join(pdir, f'{stem}.npz'), pred_kinetic=pred,
                                    **{k: v for k, v in arrs.items()})
        if not rows:
            continue
        write_metrics_csv(rows, os.path.join(eval_dir, 'metrics.csv'))
        g = np.nanmean([r['grf_r'] for r in rows]); n = np.nanmean([r['fz_nrmse_pctbw'] for r in rows])
        c = np.nanmean([r['cop_ap_rmse_foot_mm'] for r in rows])
        print(f'  {entry["subject"]} [{entry["mode"]}] {len(rows)} clips: GRF_r {g:.3f}  '
              f'nRMSE {n:.1f} %BW  CoP_AP(foot) {c:.0f} mm → {eval_name}/metrics.csv', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--runs', nargs='*', default=None)
    ap.add_argument('--ckpt', default='final')
    ap.add_argument('--subject', action='append', default=None)
    ap.add_argument('--max-trials', type=int, default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dump-pred', action='store_true', help='write pred/<clip>.npz per eval set')
    ap.add_argument('--eval-large-turn', choices=['identity', 'align'], default=None,
                    help="override cfg eval_large_turn: 'identity' = upstream inference (clips with a heading "
                         "range above 45 deg are not aligned), 'align' = align them like every other clip")
    ap.add_argument('--eval-prefix', default='eval_', help='prefix of the result folders (default: eval_)')
    args = ap.parse_args()
    run_list = args.runs if args.runs else ([args.run] if args.run else [])
    if not run_list:
        sys.exit('need --run or --runs')
    for rd in run_list:
        validate_run(resolve_run(rd), args)


if __name__ == '__main__':
    main()
