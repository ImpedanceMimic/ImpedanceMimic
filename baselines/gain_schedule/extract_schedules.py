"""Build the phase-indexed gain table from cycle-normalised gain traces.

Reads the per-activity cycle files written by segment_traces.py (gains of a trained ImpedanceMimic
policy, resampled per cycle) and writes the table (NPZ) that ScheduledPolicy replays through the
impedance actuation of the environment.

  python baselines/gain_schedule/extract_schedules.py [--cycles DIR] [--out PATH]
      [--v3 --base PATH] [--subjects-split SPLIT]

Table formats (key `version`):
  v2 (default)
    * Cycles are per leg (phase 0 = heel strike of the cycle leg). Left-leg cycles are mirrored
      into the right-leg convention (right and left joint blocks swapped), the convention
      ScheduledPolicy uses at replay (phase from right-foot heel strikes).
    * Gains are averaged in log space, which is the action space.
    * The traces hold the realized gains, i.e. the commanded log-gain after the first-order lag
      of the environment (gain_tau_act). Replaying them as commands would lag them a second
      time, so the lag is inverted on the mean walk / run cycle (circular, at the activity's
      median cycle duration). kp_norm_mean / kd_norm_mean are the commanded ratios, the
      realized ones are stored as *_realized.
    * Stand, lateral, flexion and jump rows are flat (phase mean): their extraction phase comes
      from activity-specific event detectors, not from the heel-strike phase used at replay.
  v3 (--v3), the format of the released gain schedule
    Walk and run as in v2. Jump, flexion and lateral keep their event-phase curves
    (segment_traces.py knots: jump onset 0 / take-off 35 / landing 55 / recovery 100, flexion
    trough 0 / peak 50 / trough 100, lateral plant stance heel strike 0 / toe-off 100), and
    ScheduledPolicy rebuilds the same knots from the reference (event_index.py). Their lag
    inversion is open (not circular) and starts from the first sample of the curve. The stand
    row stays flat and is copied from --base.
  v1 (--v1)
    Plain mean of the gain ratios: right and left cycles pooled without mirroring, no lag
    inversion.

Output keys (n_act = activities present):
  version, activities, grid, flat (bool per activity), cycle_T_median (s), n_cycles
  kp_norm_mean, kd_norm_mean         (n_act, 101, 15) commanded kp/kp0, kd/kd0
  kp_norm_realized, kd_norm_realized (n_act, 101, 15) realized ratios
  kp_mean, kd_mean                   (n_act, 101, 15) realized gains in Nm/rad and Nm s/rad
  kp_nom_mean, kd_nom_mean           (n_act, 15) mean nominal gains
  r2_kp, r2_kd                       (n_act, 15) variance of the log-gain explained by the mean cycle
  tau_ref_mean_naive                 (n_act, 101, 15) unmirrored mean reference torque (not read at replay)
  flat_kp_norm, flat_kd_norm         (n_act, 15) flat fallback rows
  index_kind                         gait | event | flat, per activity
  knots_pct                          (n_act, 4) knot positions in %, NaN-padded
  accept_dur_s (n_act, 2), accept_peak_fz (n_act,), accept_ml_ratio (n_act,)
                                     replay guard that stands in for the task filter of the extraction
                                     (lateral only, NaN elsewhere)
  jump_landing_only                  see --no-landing-only
  subjects_split, n_subjects         only with --subjects-split
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)
from lib import paths  # noqa: E402
from event_index import EVENT_ACTIVITIES, KNOTS_PCT  # noqa: E402

ACTIVITIES = ['walk', 'run', 'stand', 'lateral', 'flexion', 'jump']
FLAT = {'stand', 'lateral', 'flexion', 'jump'}
GAIT = {'walk', 'run'}
GAIN_TAU_ACT = 0.05          # env gain_tau_act (s)
GAIN_LOG_SCALE = 1.25        # env gain_log_scale (kp)
GAIN_LOG_SCALE_KD = 1.5      # env gain_log_scale_kd
# joint order: 0-5 right leg, 6-11 left leg, 12-14 lumbar
MIRROR = np.r_[6:12, 0:6, 12:15]


def circ_smooth(x, sigma=1.0, half=3):
    """Circular Gaussian smoothing along axis 0 (x periodic, no duplicate endpoint)."""
    k = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    return sum(wi * np.roll(x, -ki, axis=0) for ki, wi in zip(k, w))


def invert_ema_circular(r, beta):
    """Commanded log-gain c such that the first-order lag r[t] = r[t-1] + beta (c[t] - r[t-1])
    reproduces the periodic realized mean r."""
    rp = np.roll(r, 1, axis=0)
    return rp + (r - rp) / beta


def command_from_realized(r101, beta, sigma=1.0):
    """101-point realized mean (0 % and 100 % are both the heel strike) -> (101-point commanded
    log-gain, smoothed realized mean). Works on the 100 unique periodic samples: smooth (the
    inversion amplifies sample-to-sample noise by 1/beta), invert, then repeat the first sample
    at 100 %."""
    r = circ_smooth(r101[:100], sigma)
    c = invert_ema_circular(r, beta)
    return np.vstack([c, c[:1]]), np.vstack([r, r[:1]])


def forward_ema_circular(c, beta, n_wrap=5):
    """Realized log-gain of the periodic command c after n_wrap passes of the lag."""
    r = np.zeros_like(c)
    state = c[0].copy()
    for _ in range(n_wrap):
        for t in range(len(c)):
            state = state + beta * (c[t] - state)
            r[t] = state
    return r


def smooth_open(x, sigma=1.0):
    """Edge-padded Gaussian smoothing along axis 0 (non-periodic curve)."""
    half = int(np.ceil(3 * sigma))
    k = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    xp = np.pad(x, ((half, half),) + ((0, 0),) * (x.ndim - 1), mode='edge')
    return sum(wi * xp[half + ki: half + ki + len(x)] for ki, wi in zip(k, w))


def command_open(r101, beta, sigma):
    """Non-periodic realized curve -> (commanded log-gain, smoothed realized curve). The
    inversion starts from the first sample of the curve itself. Starting it from the flat row
    that the policy holds before the cycle would put a one-frame command at the action bound.
    The transition from the flat row to the curve is left to the lag, and main() reports how
    long it takes."""
    rs = smooth_open(r101, sigma)
    rp = np.vstack([rs[:1], rs[:-1]])
    return rp + (rs - rp) / beta, rs


def forward_ema_open(c, beta, r_prev):
    """Realized log-gain of the command c when the lag starts from the state r_prev."""
    r = np.zeros_like(c)
    state = r_prev.copy()
    for t in range(len(c)):
        state = state + beta * (c[t] - state)
        r[t] = state
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cycles', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--v1', action='store_true', help='v1 table: plain mean of the gain ratios, legs pooled')
    ap.add_argument('--v3', action='store_true', help='v3 table: event-indexed jump / flexion / lateral rows')
    ap.add_argument('--base', default=os.path.join(_HERE, 'data', 'schedules_v2_standstiff.npz'),
                    help='with --v3: table whose stand row is copied')
    ap.add_argument('--no-landing-only', action='store_true',
                    help='with --v3: at replay, impacts without a full jump cycle (drop landings) stay on '
                         'the flat jump row')
    ap.add_argument('--subjects-split', default=None,
                    help="keep only the cycles of the training subjects of this split (reference_np."
                         "load_split, e.g. allact_unseen), so that held-out subjects never enter the "
                         "table. With --v3, --base must carry the same subjects_split.")
    args = ap.parse_args()

    keep_subjects = None
    if args.subjects_split:
        sys.path.insert(0, os.path.join(_REPO, 'rl'))
        from reference_np import load_split
        keep_subjects = set(load_split(args.subjects_split)['subjects'])
        print(f'subjects: {len(keep_subjects)} training subjects of split {args.subjects_split}')

    cycles_dir = args.cycles or str(paths.analysis('learnedPD') / 'cycles')
    out_path = args.out or os.path.join(
        _HERE, 'data', 'schedules.npz' if args.v1 else 'schedules_v3.npz' if args.v3 else 'schedules_v2.npz')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    version = 'v1' if args.v1 else 'v3' if args.v3 else 'v2'

    import pandas as pd
    out = {k: [] for k in ['activities', 'flat', 'cycle_T_median', 'n_cycles',
                           'kp_norm_mean', 'kd_norm_mean', 'kp_norm_realized', 'kd_norm_realized',
                           'kp_mean', 'kd_mean', 'kp_nom_mean', 'kd_nom_mean',
                           'r2_kp', 'r2_kd', 'tau_ref_mean_naive',
                           'flat_kp_norm', 'flat_kd_norm', 'index_kind', 'knots_pct',
                           'accept_dur_s', 'accept_peak_fz', 'accept_ml_ratio']}
    base = np.load(args.base, allow_pickle=True) if args.v3 else None
    if base is not None:
        base_split = str(base['subjects_split']) if 'subjects_split' in base.files else None
        assert base_split == args.subjects_split, \
            f'--base subjects_split {base_split!r} != --subjects-split {args.subjects_split!r}'

    for act in ACTIVITIES:
        if args.v3 and act == 'stand':
            bi = list(base['activities']).index('stand')
            assert bool(base['flat'][bi]), 'v3 expects a flat stand row in --base'
            for k in out:
                if k in base.files:
                    out[k].append(base[k][bi])
            if 'flat_kp_norm' not in base.files:
                out['flat_kp_norm'].append(base['kp_norm_mean'][bi, 0])
                out['flat_kd_norm'].append(base['kd_norm_mean'][bi, 0])
                out['index_kind'].append('flat')
                out['knots_pct'].append(np.r_[0.0, 100.0, np.nan, np.nan])
                out['accept_dur_s'].append(np.r_[np.nan, np.nan]); out['accept_peak_fz'].append(np.nan)
                out['accept_ml_ratio'].append(np.nan)
            print(f'{act:8s} row copied from {os.path.basename(args.base)} (flat, ankle kp '
                  f'{base["kp_norm_mean"][bi, 0, 4]:.2f}×)')
            continue
        npz_path = os.path.join(cycles_dir, f'cycles_{act}.npz')
        idx_path = os.path.join(cycles_dir, f'index_{act}.csv')
        if not os.path.exists(npz_path):
            print(f'{act}: not found, skipping')
            continue
        npz = np.load(npz_path, allow_pickle=True)
        idx = pd.read_csv(idx_path)
        ok = idx['valid'].values.astype(bool)
        if keep_subjects is not None:
            in_split = idx['subject'].isin(keep_subjects).values
            print(f'{act:8s} subjects filter: {int((ok & ~in_split).sum())} valid cycles of '
                  f'{idx.loc[ok & ~in_split, "subject"].nunique()} held-out subjects dropped')
            ok = ok & in_split
        if ok.sum() == 0:
            print(f'{act}: no valid cycles')
            continue
        idx = idx[ok].reset_index(drop=True)
        kp = npz['kp'][ok].astype(np.float64)          # (n, 101, 15) realized Nm/rad
        kd = npz['kd'][ok].astype(np.float64)
        kp_nom = npz['kp_nom'][ok].astype(np.float64)  # (n, 15)
        kd_nom = npz['kd_nom'][ok].astype(np.float64)
        tau_ref = npz['tau_ref'][ok].astype(np.float64)
        T = float(idx['duration_s'].median())

        if args.v1:
            kp_n = np.nanmean(kp / kp_nom[:, None, :], 0)
            kd_n = np.nanmean(kd / kd_nom[:, None, :], 0)
            out['kp_norm_mean'].append(kp_n); out['kd_norm_mean'].append(kd_n)
            out['kp_norm_realized'].append(kp_n); out['kd_norm_realized'].append(kd_n)
            out['kp_mean'].append(np.nanmean(kp, 0)); out['kd_mean'].append(np.nanmean(kd, 0))
            out['r2_kp'].append(np.full(15, np.nan)); out['r2_kd'].append(np.full(15, np.nan))
            flat = False
            out['flat_kp_norm'].append(np.nanmean(kp_n, 0)); out['flat_kd_norm'].append(np.nanmean(kd_n, 0))
            out['index_kind'].append('gait'); out['knots_pct'].append(np.r_[0.0, 100.0, np.nan, np.nan])
            out['accept_dur_s'].append(np.r_[np.nan, np.nan]); out['accept_peak_fz'].append(np.nan)
            out['accept_ml_ratio'].append(np.nan)
        else:
            lkp = np.log(kp / kp_nom[:, None, :])
            lkd = np.log(kd / kd_nom[:, None, :])
            if 'leg' in idx and idx['leg'].notna().any():
                l = (idx['leg'].values == 'l')
                lkp[l] = lkp[l][:, :, MIRROR]
                lkd[l] = lkd[l][:, :, MIRROR]
                kp = kp.copy(); kd = kd.copy()
                kp[l] = kp[l][:, :, MIRROR]; kd[l] = kd[l][:, :, MIRROR]
            flat = (act == 'stand') if args.v3 else (act in FLAT)
            event = args.v3 and act in EVENT_ACTIVITIES
            r_kp = np.nanmean(lkp, 0)                   # (101, 15) realized mean log-ratio
            r_kd = np.nanmean(lkd, 0)
            f_kp, f_kd = np.nanmean(lkp, (0, 1)), np.nanmean(lkd, (0, 1))   # flat rows
            if flat:
                r_kp = np.broadcast_to(f_kp, r_kp.shape).copy()
                r_kd = np.broadcast_to(f_kd, r_kd.shape).copy()
                c_kp, c_kd = r_kp, r_kd                 # constant curve: the lag leaves it unchanged
            elif event:
                beta = 1.0 - np.exp(-(T / 100.0) / GAIN_TAU_ACT)
                # smoothing width of about half the lag time constant, in grid samples (at least 1)
                sigma = max(1.0, 0.5 * GAIN_TAU_ACT * 100.0 / T)
                c_kp, rs_kp = command_open(r_kp, beta, sigma)
                c_kd, rs_kd = command_open(r_kd, beta, sigma)
                rt_kp = forward_ema_open(c_kp, beta, rs_kp[0])
                rt_kd = forward_ema_open(c_kd, beta, rs_kd[0])
                lim_kp, lim_kd = GAIN_LOG_SCALE, GAIN_LOG_SCALE_KD          # action bound |a| <= 1
                clip_frac = float(np.mean(np.abs(c_kp) > lim_kp)), float(np.mean(np.abs(c_kd) > lim_kd))
                c_kp = np.clip(c_kp, -lim_kp, lim_kp); c_kd = np.clip(c_kd, -lim_kd, lim_kd)
                # replay condition: the lag state enters the cycle on the flat row
                rf_kp = forward_ema_open(c_kp, beta, f_kp); rf_kd = forward_ema_open(c_kd, beta, f_kd)
                lag = int(np.argmax(np.all(np.abs(rf_kp - rs_kp) < 0.05, axis=1)))
                print(f'{act:8s} open EMA inversion: T {T:.2f}s beta {beta:.3f} sigma {sigma:.1f}; '
                      f'round-trip max|err| kp {np.abs(rt_kp - rs_kp).max():.2e} kd {np.abs(rt_kd - rs_kd).max():.2e}; '
                      f'smoothing max|Δ| kp {np.abs(rs_kp - r_kp).max():.3f} kd {np.abs(rs_kd - r_kd).max():.3f}; '
                      f'clipped to |a|≤1: kp {clip_frac[0]:.1%} kd {clip_frac[1]:.1%}; from the flat row: '
                      f'|err| < 0.05 after {lag} grid steps ({lag * T / 100:.2f}s), max|err| '
                      f'kp {np.abs(rf_kp - rs_kp).max():.3f} kd {np.abs(rf_kd - rs_kd).max():.3f}')
                r_kp, r_kd = rs_kp, rs_kd
            else:
                beta = 1.0 - np.exp(-(T / 100.0) / GAIN_TAU_ACT)
                c_kp, rs_kp = command_from_realized(r_kp, beta)
                c_kd, rs_kd = command_from_realized(r_kd, beta)
                rt_kp = forward_ema_circular(c_kp[:100], beta)
                rt_kd = forward_ema_circular(c_kd[:100], beta)
                print(f'{act:8s} EMA inversion: beta {beta:.3f}, round-trip max|err| vs smoothed mean '
                      f'kp {np.abs(rt_kp - rs_kp[:100]).max():.2e} kd {np.abs(rt_kd - rs_kd[:100]).max():.2e}; '
                      f'smoothing max|Δ| kp {np.abs(rs_kp - r_kp).max():.3f} kd {np.abs(rs_kd - r_kd).max():.3f}; '
                      f'commanded |a| max kp {np.abs(c_kp).max() / GAIN_LOG_SCALE:.2f} '
                      f'kd {np.abs(c_kd).max() / GAIN_LOG_SCALE_KD:.2f} (limit 1)')
            out['flat_kp_norm'].append(np.exp(f_kp)); out['flat_kd_norm'].append(np.exp(f_kd))
            out['index_kind'].append('flat' if flat else 'event' if event else 'gait')
            kn = np.full(4, np.nan); kn[:len(KNOTS_PCT[act])] = KNOTS_PCT[act]
            out['knots_pct'].append(kn)
            if event and act == 'lateral':
                # Replay guard that stands in for the task filter of the extraction (cutting only):
                # 0.8 x the shortest to 1.25 x the longest extracted stance duration, 0.8 x the
                # smallest peak load, and the 5th percentile of the |ML| / vertical impulse ratio,
                # which identifies a change of direction without a task label.
                gr = npz['grf_ref_r'][ok]; gl = npz['grf_ref_l'][ok]          # (n, 101, 3) [AP, -ML, V]
                g = np.where((idx['leg'].values == 'l')[:, None, None], gl, gr)
                ml_ratio = np.abs(np.nansum(g[:, :, 1], 1)) / np.maximum(np.nansum(g[:, :, 2], 1), 1e-6)
                out['accept_dur_s'].append(np.r_[0.8 * idx['duration_s'].min(), 1.25 * idx['duration_s'].max()])
                out['accept_peak_fz'].append(0.8 * idx['peak_fz_bw'].min())
                out['accept_ml_ratio'].append(float(np.percentile(ml_ratio, 5)))
                print(f'{act:8s} replay guard: duration {out["accept_dur_s"][-1][0]:.2f}–'
                      f'{out["accept_dur_s"][-1][1]:.2f} s, peak F_z ≥ {out["accept_peak_fz"][-1]:.2f} BW, '
                      f'|ML|/V impulse ≥ {out["accept_ml_ratio"][-1]:.3f} (cycles 5th pct; '
                      f'median {np.median(ml_ratio):.3f})')
            else:
                out['accept_dur_s'].append(np.r_[np.nan, np.nan]); out['accept_peak_fz'].append(np.nan)
                out['accept_ml_ratio'].append(np.nan)
            tot = np.nanvar(lkp, axis=(0, 1)); res = np.nanmean(np.nanvar(lkp, 0), 0)
            out['r2_kp'].append(1.0 - res / tot)
            tot = np.nanvar(lkd, axis=(0, 1)); res = np.nanmean(np.nanvar(lkd, 0), 0)
            out['r2_kd'].append(1.0 - res / tot)
            out['kp_norm_mean'].append(np.exp(c_kp)); out['kd_norm_mean'].append(np.exp(c_kd))
            out['kp_norm_realized'].append(np.exp(r_kp)); out['kd_norm_realized'].append(np.exp(r_kd))
            out['kp_mean'].append(np.nanmean(kp, 0)); out['kd_mean'].append(np.nanmean(kd, 0))

        out['activities'].append(act)
        out['flat'].append(flat)
        out['cycle_T_median'].append(T)
        out['n_cycles'].append(int(len(idx)))
        out['kp_nom_mean'].append(np.nanmean(kp_nom, 0))
        out['kd_nom_mean'].append(np.nanmean(kd_nom, 0))
        out['tau_ref_mean_naive'].append(np.nanmean(tau_ref, 0))
        kpn = out['kp_norm_mean'][-1]
        print(f'{act:8s} {len(idx):5d} cycles  {"flat" if flat else "phase"}  T {T:.2f}s  '
              f'commanded kp/kp0 [{kpn.min():.2f}, {kpn.max():.2f}]  '
              f'R2 kp {np.nanmean(out["r2_kp"][-1]):.2f} kd {np.nanmean(out["r2_kd"][-1]):.2f}')

    provenance = ({'subjects_split': args.subjects_split, 'n_subjects': len(keep_subjects)}
                  if keep_subjects is not None else {})
    np.savez_compressed(
        out_path,
        version=version,
        jump_landing_only=not args.no_landing_only,
        grid=np.linspace(0, 100, 101),
        **provenance,
        **{k: np.array(v) if k in ('activities', 'flat', 'cycle_T_median', 'n_cycles', 'index_kind')
           else np.stack(v) for k, v in out.items()})
    print(f'\n→ {out_path}  ({len(out["activities"])} activities)')


if __name__ == '__main__':
    main()
