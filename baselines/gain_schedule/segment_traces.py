"""Cycle segmentation of rollout traces, the first step of the gain schedule extraction.

Detects cycles (strides, cutting stances, knee-flexion repetitions, jumps, quiet standing) from the
reference channels of each trace file, then resamples the reference and simulated channels of
every cycle (gains, controls, GRF, kinematics) to a normalised grid of 101 samples.

  python baselines/gain_schedule/segment_traces.py [--traces DIR] [--activities walk run ...]
      [--out DIR]

Input: <traces>/<activity>/<clip>.npz, one file per rolled-out clip, with the rollout arrays of
rl/validation/validate.py (time, qpos_ref, qpos_sim, ctrl, tau_ref, kp_gains, kd_gains,
grf_sim_r/l, grf_meas_r/l) and dt, bw, activity, dataset, subject, joint_names, act_qpa, kp_nom,
kd_nom.

Output per activity:
  cycles_<act>.npz   resampled channels (n_cycles, 101, ...)
  index_<act>.csv    one row per cycle (valid or not) with its metadata and rejection reason
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.signal import find_peaks

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO, 'rl'))
sys.path.insert(0, _REPO)

from lib import paths  # noqa: E402
from ref_events import contact_states, transition_frames  # noqa: E402

ACTIVITIES = ['walk', 'run', 'stand', 'lateral', 'flexion', 'jump']
GRID = np.linspace(0.0, 100.0, 101)
WARMUP_S = 0.1
CONTACT_ON, CONTACT_OFF = 0.1, 0.05     # BW, hysteresis on the vertical force of one foot
FLIGHT_ON, FLIGHT_OFF = 0.05, 0.03      # BW, hysteresis on the total vertical force
LIMITS = dict(walk=dict(dur=(0.6, 3.0), stance=(50, 75)),      # stride duration (s), stance (% of stride)
              run=dict(dur=(0.5, 1.0), stance=(25, 55)))
FEET = ('r', 'l')

INDEX_COLS = [
    'activity', 'dataset', 'subject', 'clip', 'task', 'leg',
    'seg_k', 'start', 'end', 'knots', 'duration_s', 'stance_pct',
    'peak_fz_bw', 'speed_ms', 'mass_kg', 'valid', 'reason',
]

# Channels resampled per cycle (keys of the clip dict built by load_trace)
SIM_CHANNELS = ['kp', 'kd', 'ctrl', 'tau_ref', 'q_sim', 'q_ref',
                'grf_sim_r', 'grf_sim_l', 'grf_ref_r', 'grf_ref_l']


# ── load trace NPZ into a clip dict ──────────────────────────────────────────

def _task_name(dataset, subject, clip_stem):
    """Task name of a clip: its file stem without the dataset / subject prefix, the segment
    suffix and trailing numbers."""
    trial = clip_stem
    subj_short = subject.split('/')[-1]
    for pre in (f'{dataset}_{subj_short}_{subj_short}_', f'{dataset}_{subj_short}_', f'{subj_short}_'):
        if trial.startswith(pre):
            trial = trial[len(pre):]
            break
    parts = trial.split('_')
    # strip trailing segment_N_clip_NNNN
    try:
        si = parts.index('segment')
        parts = parts[:si]
    except ValueError:
        pass
    while len(parts) > 1 and (parts[-1].isdigit() or parts[-1] == 'part'):
        parts.pop()
    return '_'.join(parts)


def load_trace(npz_path):
    """Load a trace NPZ into a clip dict for cycle detection (None for fewer than three frames).

    The trace stores the GRF of each foot as [AP, -ML, V], the layout of validate.build_trial_arrs.
    It is remapped to [AP, V, ML], the layout the detectors use.
    """
    d = np.load(npz_path, allow_pickle=True)
    T = len(d['time'])
    dt = float(d['dt'])
    bw = float(d['bw'])
    activity = str(d['activity'])
    dataset = str(d['dataset'])
    subject = str(d['subject'])
    clip_stem = os.path.splitext(os.path.basename(npz_path))[0]
    joint_names = [str(n) for n in d['joint_names']]
    act_qpa = d['act_qpa'].astype(int)

    # GRF: trace [AP, -ML, V] → clip [AP, V, ML] per foot
    grf_r_raw = d['grf_meas_r']  # (T, 3)
    grf_l_raw = d['grf_meas_l']
    grf = np.zeros((T, 2, 3), dtype=np.float64)
    for fi, raw in enumerate([grf_r_raw, grf_l_raw]):
        grf[:, fi, 0] = raw[:, 0]     # AP
        grf[:, fi, 1] = raw[:, 2]     # V (trace column 2)
        grf[:, fi, 2] = -raw[:, 1]    # ML (sign flip of trace column 1)

    # Joint angles in degrees for the 15 actuated DOFs
    q_ref_rad = d['qpos_ref']  # (T, nq)
    q_act = np.degrees(q_ref_rad[:, act_qpa])  # (T, 15) degrees

    # Single segment spanning the whole clip
    warmup = int(round(WARMUP_S / dt))
    seg = np.arange(T)
    seg_ids = np.zeros(T, dtype=np.int32)

    # Forward pelvis velocity for speed estimation (pelvis tx = qpos col 0)
    pelvis_tx = q_ref_rad[:, 0]
    if T < 3:   # a rollout that fell within two frames leaves nothing to segment
        return None
    pelvis_vx = np.gradient(pelvis_tx, dt)

    clip = dict(
        grf=grf, q=q_act, joint_names=joint_names,
        seg_ids=seg_ids, segs=[seg], dt=dt, warmup=warmup,
        activity=activity, dataset=dataset, subject=subject,
        clip=clip_stem, task=_task_name(dataset, subject, clip_stem),
        bw=bw, mass=bw / 9.81, pelvis_vx=pelvis_vx,
        # Raw trace arrays for resampling
        kp=d['kp_gains'], kd=d['kd_gains'],
        ctrl=d['ctrl'], tau_ref=d['tau_ref'],
        q_sim=np.degrees(d['qpos_sim'][:, act_qpa]),
        q_ref=q_act,
        grf_sim_r=d['grf_sim_r'], grf_sim_l=d['grf_sim_l'],
        grf_ref_r=d['grf_meas_r'], grf_ref_l=d['grf_meas_l'],
        kp_nom=d['kp_nom'], kd_nom=d['kd_nom'],
    )
    return clip


def col(clip, name):
    """Column of a joint in clip['q']."""
    return clip['joint_names'].index(name)


# ── cycle detectors ──────────────────────────────────────────────────────────
# Each detector returns a list of cycle dicts: leg, start / end frames, knots [(frame, % of cycle)],
# duration_s, stance_pct, peak_fz_bw and reason ('' for a valid cycle, else why it is rejected).

def _in_one_segment(clip, start, end):
    """Segment index if [start, end] lies in one valid segment and after its warm-up, else None."""
    if start < 0 or end >= len(clip['q']):
        return None
    k = clip['seg_ids'][start]
    if k < 0 or clip['seg_ids'][end] != k:
        return None
    if start < clip['segs'][k][0] + clip['warmup']:
        return None
    return int(k)


def _contacts(clip):
    """{foot: (contact state per frame, heel-strike frames, toe-off frames)} from the vertical GRF."""
    out = {}
    for i, foot in enumerate(FEET):
        st = contact_states(clip['grf'][:, i, 1], np.maximum(clip['seg_ids'], 0),
                            on=CONTACT_ON, off=CONTACT_OFF)
        hs, to = transition_frames(st, np.maximum(clip['seg_ids'], 0))
        out[foot] = (st, hs, to)
    return out


def cycles_gait(clip, activity):
    """Strides between consecutive heel strikes of the same foot (0 -> 100 %), for both feet. A
    stride is valid with exactly one toe-off, a duration and a stance fraction within
    LIMITS[activity], and a heel strike of the other foot inside it."""
    lim = LIMITS[activity]
    cons = _contacts(clip)
    dt = clip['dt']
    cycles = []
    for i, foot in enumerate(FEET):
        st, hs, to = cons[foot]
        other = FEET[1 - i]
        for a, b in zip(hs[:-1], hs[1:]):
            c = dict(leg=foot, start=int(a), end=int(b),
                     knots=[(int(a), 0.0), (int(b), 100.0)])
            tos = to[(to > a) & (to < b)]
            dur = (b - a) * dt
            c['duration_s'] = dur
            c['stance_pct'] = float((tos[0] - a) / (b - a) * 100) if len(tos) else np.nan
            c['peak_fz_bw'] = float(np.nanmax(clip['grf'][a:b, i, 1]))
            reason = ''
            if _in_one_segment(clip, a, b) is None:
                reason = 'segment'
            elif len(tos) != 1:
                reason = 'no_TO' if len(tos) == 0 else 'multi_TO'
            elif not lim['dur'][0] <= dur <= lim['dur'][1]:
                reason = 'duration'
            elif not lim['stance'][0] <= c['stance_pct'] <= lim['stance'][1]:
                reason = 'stance_pct'
            elif not np.any((cons[other][1] > a) & (cons[other][1] < b)):
                reason = 'no_contra_HS'
            c['reason'] = reason
            cycles.append(c)
    return cycles


LATERAL_KEEP_TASKS = {'cutting'}

def cycles_lateral(clip):
    """Cutting clips only: the stance with the largest mediolateral impulse of the clip (heel
    strike 0 % -> toe-off 100 %)."""
    if clip['task'] not in LATERAL_KEEP_TASKS:
        return []
    cons = _contacts(clip)
    best, best_imp = None, -1.0
    for i, foot in enumerate(FEET):
        st, hs, to = cons[foot]
        for a in hs:
            tos = to[to > a]
            if not len(tos):
                continue
            b = int(tos[0])
            imp = abs(np.nansum(clip['grf'][a:b, i, 2])) * clip['dt']
            if imp > best_imp:
                best_imp, best = imp, (foot, i, int(a), b)
    if best is None:
        return []
    foot, i, a, b = best
    c = dict(leg=foot, start=a, end=b, knots=[(a, 0.0), (b, 100.0)],
             duration_s=(b - a) * clip['dt'], stance_pct=100.0,
             peak_fz_bw=float(np.nanmax(clip['grf'][a:b, i, 1])))
    reason = ''
    if _in_one_segment(clip, a - 5, b + 5) is None:
        reason = 'segment'
    c['reason'] = reason
    return [c]


def cycles_flexion(clip):
    """Knee-flexion repetitions around each peak of the larger knee angle (prominence 30 deg, at
    least 1 s apart), on the leg that flexes most: trough 0 % -> peak 50 % -> trough 100 %. Valid
    with a peak of at least 60 deg and both troughs below 25 deg."""
    dt = clip['dt']
    kn = np.stack([clip['q'][:, col(clip, 'knee_angle_r')],
                   clip['q'][:, col(clip, 'knee_angle_l')]], 1)
    kmax = np.nanmax(kn, axis=1)
    peaks, _ = find_peaks(np.nan_to_num(kmax, nan=-1e9), prominence=30.0,
                          distance=int(1.0 / dt))
    cycles = []
    seg_ids = clip['seg_ids']
    for j, p in enumerate(peaks):
        k_seg = seg_ids[p]
        if k_seg < 0:
            continue
        seg = clip['segs'][k_seg]
        lo = max(peaks[j - 1] if j > 0 else 0, int(seg[0]) + clip['warmup'])
        hi = min(peaks[j + 1] if j + 1 < len(peaks) else len(kmax) - 1, int(seg[-1]))
        leg_i = int(np.argmax(kn[p]))
        k = kn[:, leg_i]
        if lo >= p or hi <= p:
            continue
        t0 = int(lo + np.nanargmin(k[lo:p + 1]))
        t1 = int(p + np.nanargmin(k[p:hi + 1]))
        c = dict(leg=FEET[leg_i], start=t0, end=t1,
                 knots=[(t0, 0.0), (int(p), 50.0), (t1, 100.0)],
                 duration_s=(t1 - t0) * dt, stance_pct=np.nan,
                 peak_fz_bw=float(np.nanmax(clip['grf'][t0:t1 + 1, :, 1].sum(1))))
        reason = ''
        if t1 <= p or p <= t0:
            reason = 'degenerate'
        elif _in_one_segment(clip, t0, t1) is None:
            reason = 'segment'
        elif k[p] < 60.0:
            reason = 'peak_flexion'
        elif k[t0] >= 25.0 or k[t1] >= 25.0:
            reason = 'trough'
        c['reason'] = reason
        cycles.append(c)
    return cycles


def cycles_jump(clip):
    """Flight-centred jump cycles: each flight window (no foot contact) is extended backward
    and forward to the nearest minimum of knee flexion.
    Cycle: straight knee -> countermovement -> push-off -> flight -> landing -> absorption -> straight knee.
    Knots: onset 0 % -> take-off 35 % -> landing 55 % -> recovery 100 %.
    Valid with a flight time of 0.08-0.8 s, a duration of at least 0.3 s and a countermovement:
    the knee is at least 10 deg more flexed at take-off than at onset."""
    dt = clip['dt']
    fz = np.nan_to_num(clip['grf'][:, :, 1].sum(1), nan=0.0)
    seg = np.maximum(clip['seg_ids'], 0)
    contact = contact_states(fz, seg, on=FLIGHT_ON, off=FLIGHT_OFF)
    land, toff = transition_frames(contact, seg)

    kn = np.stack([clip['q'][:, col(clip, 'knee_angle_r')],
                   clip['q'][:, col(clip, 'knee_angle_l')]], 1)
    knee_mean = np.nanmean(kn, axis=1)
    knee_smooth = np.convolve(np.nan_to_num(knee_mean), np.ones(5) / 5, mode='same')

    search_window = int(1.5 / dt)
    min_flight = 0.08
    max_flight = 0.8

    cycles = []
    prev_recovery = -1
    for to_f in toff:
        lands = land[land > to_f]
        if not len(lands):
            continue
        ld = int(lands[0])
        flight = (ld - to_f) * dt

        # Search backward from take-off for knee extension minimum (onset)
        search_lo = max(int(clip['segs'][0][0]) + clip['warmup'], prev_recovery + 1,
                        int(to_f) - search_window)
        onset = None
        if search_lo < int(to_f):
            seg_knee = knee_smooth[search_lo:int(to_f)]
            troughs, _ = find_peaks(-seg_knee, prominence=5.0)
            if len(troughs):
                onset = int(search_lo + troughs[-1])
            else:
                onset = int(search_lo + np.argmin(seg_knee))

        # Search forward from landing for knee extension minimum (recovery)
        search_hi = min(len(knee_smooth), ld + search_window)
        recovery = None
        if ld < search_hi:
            seg_knee = knee_smooth[ld:search_hi]
            troughs, _ = find_peaks(-seg_knee, prominence=5.0)
            if len(troughs):
                recovery = int(ld + troughs[0])
            else:
                recovery = int(ld + np.argmin(seg_knee))

        if onset is None or recovery is None:
            continue

        knots = [(onset, 0.0), (int(to_f), 35.0), (ld, 55.0), (recovery, 100.0)]
        c = dict(leg='', start=onset, end=recovery, knots=knots,
                 duration_s=(recovery - onset) * dt, stance_pct=np.nan,
                 peak_fz_bw=float(np.nanmax(fz[ld:recovery + 1])),
                 flight_s=flight)
        reason = ''
        if _in_one_segment(clip, onset, recovery) is None:
            reason = 'segment'
        elif not min_flight <= flight <= max_flight:
            reason = 'flight_time'
        elif recovery - onset < int(0.3 / dt):
            reason = 'too_short'
        elif knee_smooth[int(to_f)] - knee_smooth[onset] < 10.0:
            reason = 'no_countermovement'
        c['reason'] = reason
        cycles.append(c)
        prev_recovery = recovery
    return cycles


def cycles_stand(clip):
    """One cycle per segment of at least 1 s, after the warm-up. Valid only for the datasets of
    quiet standing."""
    quiet = clip['dataset'] in ('Santos2017', 'Moore2015')
    out = []
    for k, s in enumerate(clip['segs']):
        a, b = int(s[0] + clip['warmup']), int(s[-1])
        if b - a < int(1.0 / clip['dt']):
            continue
        out.append(dict(leg='', start=a, end=b, knots=[(a, 0.0), (b, 100.0)],
                        duration_s=(b - a) * clip['dt'], stance_pct=np.nan,
                        peak_fz_bw=float(np.nanmax(clip['grf'][a:b, :, 1].sum(1))),
                        reason='' if quiet else 'not_quiet_stand'))
    return out


JUMP_EXCLUDE_TASKS = {'land'}

def cycles_jump_filtered(clip):
    """cycles_jump, except for the clips of landing-only tasks, which give no cycle."""
    if clip['task'] in JUMP_EXCLUDE_TASKS:
        return []
    return cycles_jump(clip)

ACTIVITY_CFG = dict(
    walk=dict(detect=lambda c: cycles_gait(c, 'walk'), traces_dir='walk'),
    run=dict(detect=lambda c: cycles_gait(c, 'run'), traces_dir='run'),
    stand=dict(detect=cycles_stand, traces_dir='stand'),
    lateral=dict(detect=cycles_lateral, traces_dir='lateral'),
    flexion=dict(detect=cycles_flexion, traces_dir='flexion'),
    jump=dict(detect=cycles_jump_filtered, traces_dir='jump'),
)


# ── resampling ────────────────────────────────────────────────────────────────

def frames_at(knots, grid=GRID):
    """Fractional frame of every grid sample, piecewise linear through the knots (NaN outside)."""
    fr = np.array([k[0] for k in knots], dtype=np.float64)
    pc = np.array([k[1] for k in knots], dtype=np.float64)
    return np.interp(grid, pc, fr, left=np.nan, right=np.nan)


def resample(x, knots, grid=GRID):
    """x (T, ...) linearly interpolated at the grid samples of a cycle -> (len(grid), ...)."""
    f = frames_at(knots, grid)
    out = np.full((len(grid),) + x.shape[1:], np.nan)
    ok = np.isfinite(f)
    i0 = np.clip(np.floor(f[ok]).astype(int), 0, len(x) - 1)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    w = (f[ok] - i0).reshape((-1,) + (1,) * (x.ndim - 1))
    out[ok] = x[i0] * (1 - w) + x[i1] * w
    return out


def export_cycle(clip, c):
    """Resample all channels of one cycle. Returns (index row, {channel: resampled array})."""
    arrs = {}
    for ch in SIM_CHANNELS:
        arrs[ch] = resample(clip[ch].astype(np.float64), c['knots'])
    arrs['time_s'] = (frames_at(c['knots']) - c['start']) * clip['dt']
    arrs['kp_nom'] = clip['kp_nom'].astype(np.float64)
    arrs['kd_nom'] = clip['kd_nom'].astype(np.float64)

    a, b = c['start'], c['end']
    speed = float(np.nanmean(clip['pelvis_vx'][a:b + 1]))
    row = dict(
        activity=clip['activity'], dataset=clip['dataset'],
        subject=clip['subject'], clip=clip['clip'], task=clip['task'],
        leg=c['leg'], seg_k=0, start=a, end=b,
        knots=json.dumps(c['knots']), duration_s=c['duration_s'],
        stance_pct=c.get('stance_pct', np.nan),
        peak_fz_bw=c.get('peak_fz_bw', np.nan),
        speed_ms=speed, mass_kg=clip['mass'],
        valid=c['reason'] == '', reason=c['reason'],
    )
    return row, arrs


# ── main ──────────────────────────────────────────────────────────────────────

def run_activity(act, traces_dir, out_dir):
    """Segment every trace of one activity and write cycles_<act>.npz and index_<act>.csv."""
    cfg = ACTIVITY_CFG[act]
    act_dir = os.path.join(traces_dir, cfg['traces_dir'])
    if not os.path.isdir(act_dir):
        print(f'{act}: no traces directory ({cfg["traces_dir"]}/), skipping')
        return
    files = sorted(f for f in os.listdir(act_dir) if f.endswith('.npz'))
    if not files:
        print(f'{act}: no NPZ files')
        return

    detect = cfg['detect']
    rows = []
    out_keys = SIM_CHANNELS + ['time_s', 'kp_nom', 'kd_nom']
    stacks = {ch: [] for ch in out_keys}

    for fname in files:
        clip = load_trace(os.path.join(act_dir, fname))
        if clip is None:
            continue
        for c in detect(clip):
            row, arrs = export_cycle(clip, c)
            rows.append(row)
            for ch in stacks:
                stacks[ch].append(arrs[ch])

    import pandas as pd
    df = pd.DataFrame(rows, columns=INDEX_COLS)
    df.to_csv(os.path.join(out_dir, f'index_{act}.csv'), index=False)

    npz_data = dict(grid=GRID)
    for ch in out_keys:
        if stacks[ch]:
            npz_data[ch] = np.stack(stacks[ch]).astype(np.float32)
        else:
            npz_data[ch] = np.zeros((0, len(GRID)) if ch not in ('kp_nom', 'kd_nom') else (0, 15))
    npz_data['joint_names'] = np.array(clip['joint_names']) if files else np.array([])
    np.savez_compressed(os.path.join(out_dir, f'cycles_{act}.npz'), **npz_data)

    n_ok = int(df['valid'].sum()) if len(df) else 0
    n_rej = len(df) - n_ok
    reasons = df.loc[~df['valid'], 'reason'].value_counts().to_dict() if n_rej else {}
    n_subj = df.loc[df.valid, 'subject'].nunique() if n_ok else 0
    print(f'{act:8s}  {len(files):4d} clips → {len(df):5d} cycles, '
          f'{n_ok:5d} valid ({n_subj} subjects); rejected {reasons}')

    # Per-task breakdown
    if len(df):
        tasks = df.groupby('task').agg(
            total=('valid', 'size'), valid=('valid', 'sum'),
            subjects=('subject', 'nunique')
        ).sort_values('total', ascending=False)
        for task, r in tasks.iterrows():
            tag = '✓' if r.valid > 0 else '✗'
            print(f'    {tag} {task:30s}  {int(r.valid):4d}/{int(r.total):4d} valid  '
                  f'({int(r.subjects)} subjects)')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--traces', default=None,
                    help='root of the trace files (default: paths.analysis("learnedPD")/traces)')
    ap.add_argument('--activities', nargs='+', default=ACTIVITIES, choices=ACTIVITIES)
    ap.add_argument('--out', default=None,
                    help='output directory (default: paths.analysis("learnedPD")/cycles)')
    args = ap.parse_args()

    traces_dir = args.traces or str(paths.analysis('learnedPD') / 'traces')
    out_dir = args.out or str(paths.analysis('learnedPD') / 'cycles')
    os.makedirs(out_dir, exist_ok=True)

    print(f'Traces:  {traces_dir}')
    print(f'Output:  {out_dir}')
    print()

    for act in args.activities:
        run_activity(act, traces_dir, out_dir)
    print(f'\n→ {out_dir}')


if __name__ == '__main__':
    main()
