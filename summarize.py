#!/usr/bin/env python
"""Summarize the results of evaluate.py into the main columns of the paper's tables.

    python summarize.py                                        # every method found under results/
    python summarize.py --method action_spaces/impedancemimic

Per run, clips are pooled within each of the six activities and the activity values are averaged. Clips whose
simulation diverged (peak vertical force above 50 body weights or joint-velocity error above 1e4 deg/s) are left out
of the error columns and kept in survival. Each line is the mean and standard deviation over the seeds found.
"""
import argparse
import csv
import glob
import os

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
ACTIVITIES = ['walk', 'stand', 'run', 'lateral', 'flexion', 'jump']
COLUMNS = [('Ep. %', 'completion_pct', '{:5.1f}'), ('q deg', 'kin_rmse_deg', '{:5.2f}'), ('F_Z r', 'grf_r', '{:5.2f}'),
           ('F_AP r', 'fap_pearson_r', '{:5.2f}'), ('F_ML r', 'fml_pearson_r', '{:5.2f}')]
SURVIVAL = ('completion_pct',)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def clips(run_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, 'eval_*', 'metrics.csv'))):
        with open(path, newline='') as f:
            rows += [r for r in csv.DictReader(f) if r.get('segment') == 'ALL']
    return rows


def diverged(r):
    return num(r.get('peak_fz_bw')) > 50.0 or num(r.get('vel_rmse_degps')) > 1e4


def run_values(run_dir):
    """{column: mean over the activities present} for one seed, or None without results."""
    rows = clips(run_dir)
    if not rows:
        return None, 0
    out = {}
    for _, col, _ in COLUMNS:
        per_activity = []
        for a in ACTIVITIES:
            ra = [r for r in rows if r.get('activity') == a]
            if col not in SURVIVAL:
                ra = [r for r in ra if not diverged(r)]
            v = np.array([num(r.get(col)) for r in ra], dtype=float)
            if np.isfinite(v).any():
                per_activity.append(float(np.nanmean(v)))
        out[col] = float(np.mean(per_activity)) if per_activity else float('nan')
    return out, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.path.join(REPO, 'results'))
    ap.add_argument('--method', action='append', help='<group>/<method>; repeatable (default: all found)')
    args = ap.parse_args()
    root = os.path.abspath(args.results)
    found = sorted({os.path.relpath(os.path.dirname(d), root) for d in glob.glob(os.path.join(root, '*', '*', '*', 'seed*'))})
    if args.method:
        found = [m for m in found if os.path.dirname(m) in args.method]
    print(f'{"method":52s} {"split":7s} seeds  clips  ' + '  '.join(f'{h:>12s}' for h, _, _ in COLUMNS))
    for m in found:
        vals, n_clips = [], 0
        for d in sorted(glob.glob(os.path.join(root, m, 'seed*'))):
            v, n = run_values(d)
            if v is not None:
                vals.append(v); n_clips = max(n_clips, n)
        if not vals:
            continue
        cells = []
        for _, col, fmt in COLUMNS:
            x = np.array([v[col] for v in vals], dtype=float)
            if not np.isfinite(x).any():
                cells.append(f'{"-":>12s}')
            else:
                sd = fmt.format(np.nanstd(x, ddof=1)).strip() if np.isfinite(x).sum() > 1 else '-'
                cells.append(f'{fmt.format(np.nanmean(x))} ±{sd:>5s}')
        print(f'{os.path.dirname(m):52s} {os.path.basename(m):7s} {len(vals):5d} {n_clips:6d}  ' + '  '.join(cells))


if __name__ == '__main__':
    main()
