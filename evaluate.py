#!/usr/bin/env python
"""Evaluate the released ImpedanceMimic checkpoints on the released evaluation set.

Expected layout (defaults, relative to the repository root):

    checkpoints/   the Hugging Face model repository
                   (index.csv, <group>/<method>/<split>/seed<k>/{final.pt, manifest.json}, grf_estimator/)
    data/          the evaluation set (clips/, xml_train/)
    results/       written by this script:
                   results/<group>/<method>/<split>/seed<k>/eval_<Dataset>_<subject>/metrics.csv

Examples

    python evaluate.py --list
    python evaluate.py --method action_spaces/impedancemimic --split seen --seed 0
    python evaluate.py --method existing_controllers/phc_our_reward      # both splits, five seeds
    python evaluate.py --method action_spaces/impedancemimic --split g1  # zero-shot on the Unitree G1
    python evaluate.py --all --jobs 3

Every method is scored with the evaluator and the flags used for the paper (column `evaluator` of index.csv).
One row of metrics.csv is one clip; the MEAN / STD rows pool the clips of that subject.

`--split g1` scores the unseen-split policies, without retraining, on the unseen clips retargeted to the Unitree G1
(the methods of the paper's two G1 tables, G1_METHODS below). It is only run when asked for.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))

# evaluator -> (script, flags, takes several runs in one process)
SCORER = ['--no-html', '--no-video']
EVALUATORS = {
    'validate': ('rl/validation/validate.py', SCORER, True),
    'validate_variant': ('baselines/action_variants/validate_variant.py', SCORER, True),
    'validate_gainmap': ('baselines/action_variants/validate_gainmap.py', SCORER, True),
    'validate_phc': ('baselines/phc/validate_phc.py', SCORER, False),
    'validate_simpoe': ('baselines/phc/validate_simpoe.py', SCORER, False),
    'eval_gaitdynamics': ('baselines/gaitdynamics/eval_gaitdynamics.py', [], True),
}


# Zero-shot transfer to the Unitree G1: evaluator -> the wrapper that runs it on the robot body
G1_BODY = 'falisse8-v1_g1'
G1_EVALUATORS = {
    'validate': 'embodiments/validate_embodiment.py',
    'validate_variant': 'embodiments/validate_embodiment_variant.py',
    'validate_gainmap': 'embodiments/validate_embodiment_gainmap.py',
}
G1_METHODS = (
    'action_spaces/fixed_pd', 'action_spaces/torque', 'action_spaces/impedancemimic',
    'existing_controllers/fixed_pd_2x_kp', 'existing_controllers/impedancemimic_2x_kp',
    'existing_controllers/fixed_pd_stable', 'existing_controllers/fixed_pd_stable_2x',
    'existing_controllers/impedancemimic_stable', 'existing_controllers/impedancemimic_stable_2x',
    'existing_controllers/fixed_pd_implicit', 'existing_controllers/fixed_pd_implicit_2x',
    'existing_controllers/impedancemimic_implicit', 'existing_controllers/impedancemimic_implicit_2x',
)


def load_index(ck_root):
    path = os.path.join(ck_root, 'index.csv')
    if not os.path.isfile(path):
        sys.exit(f'{path} not found: download the checkpoints first (see README.md)')
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['policy_split'] = r['split']
    # the G1 benchmark reuses the unseen-split checkpoints
    g1 = [dict(r, split='g1') for r in rows if r['split'] == 'unseen' and f'{r["group"]}/{r["name"]}' in G1_METHODS]
    return rows + g1


def select(rows, args):
    if args.all:
        out = rows
    else:
        if not args.method:
            sys.exit('give --method <group>/<method> (see --list) or --all')
        wanted = set(args.method)
        out = [r for r in rows if f'{r["group"]}/{r["name"]}' in wanted or r['name'] in wanted]
        missing = wanted - {f'{r["group"]}/{r["name"]}' for r in out} - {r['name'] for r in out}
        if missing:
            sys.exit(f'unknown method(s): {sorted(missing)} (see --list)')
    splits = args.split or ['seen', 'unseen']
    out = [r for r in out if r['split'] in splits]
    if args.seed is not None:
        out = [r for r in out if int(r['seed']) in args.seed]
    if not out:
        sys.exit('nothing selected' + (' (g1 covers the methods listed in G1_METHODS)' if 'g1' in splits else ''))
    return out


def rel(r):
    return os.path.join(r['group'], r['name'], r['split'], f'seed{r["seed"]}')


def absolutize(o, ck_root):
    """manifest.json stores paths relative to the checkpoint root (GRF estimator, gain table, teacher)."""
    if isinstance(o, dict):
        return {k: absolutize(v, ck_root) for k, v in o.items()}
    if isinstance(o, list):
        return [absolutize(v, ck_root) for v in o]
    if isinstance(o, str) and '/' in o and not os.path.isabs(o) and os.path.exists(os.path.join(ck_root, o)):
        return os.path.join(ck_root, o)
    return o


def prepare(r, ck_root, out_root):
    """Run directory the evaluators expect: manifest.json + checkpoints/final.pt; results are written next to them."""
    src = os.path.join(ck_root, r['group'], r['name'], r['policy_split'], f'seed{r["seed"]}')
    dst = os.path.join(out_root, rel(r))
    for f in ('final.pt', 'manifest.json'):
        if not os.path.isfile(os.path.join(src, f)):
            sys.exit(f'missing {os.path.join(src, f)}')
    os.makedirs(os.path.join(dst, 'checkpoints'), exist_ok=True)
    with open(os.path.join(src, 'manifest.json')) as f:
        manifest = absolutize(json.load(f), ck_root)
    with open(os.path.join(dst, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    link = os.path.join(dst, 'checkpoints', 'final.pt')
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.realpath(os.path.join(src, 'final.pt')), link)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoints', default=os.path.join(REPO, 'checkpoints'))
    ap.add_argument('--data', default=os.path.join(REPO, 'data'))
    ap.add_argument('--out', default=os.path.join(REPO, 'results'))
    ap.add_argument('--method', action='append', help='<group>/<method> or <method>; repeatable')
    ap.add_argument('--split', action='append', choices=['seen', 'unseen', 'g1'],
                    help='default: seen and unseen, where the method has them; g1 = Unitree G1, only when given')
    ap.add_argument('--seed', action='append', type=int, help='default: all five seeds')
    ap.add_argument('--all', action='store_true', help='every checkpoint of index.csv')
    ap.add_argument('--list', action='store_true', help='list the methods and exit')
    ap.add_argument('--jobs', type=int, default=1, help='evaluator processes run side by side on the GPU')
    ap.add_argument('--subject', action='append',
                    help='only this eval subject, e.g. Moore2015/subject5 (G1/Moore2015_subject5 with --split g1); repeatable')
    ap.add_argument('--max-trials', type=int, default=None, help='first N clips of every subject (quick check)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--log-dir', default=None, help='default: <out>/logs')
    ap.add_argument('--dry-run', action='store_true', help='print the commands and exit')
    args = ap.parse_args()

    ck_root, data_root, out_root = (os.path.abspath(p) for p in (args.checkpoints, args.data, args.out))
    rows = load_index(ck_root)
    if args.list:
        seen = {}
        for r in rows:
            seen.setdefault((r['group'], r['name'], r['paper_row'], r['evaluator']), set()).add(r['split'])
        for (g, n, lab, ev), sp in seen.items():
            print(f'{g + "/" + n:58s} {"+".join(x for x in ("seen", "unseen", "g1") if x in sp):15s} {ev:18s} {lab}')
        return
    rows = select(rows, args)
    if not os.path.isdir(os.path.join(data_root, 'clips')):
        sys.exit(f'{data_root}/clips not found: download the evaluation set first (see README.md)')

    env = dict(os.environ, IMPEDANCEMIMIC_DATA=data_root, IMPEDANCEMIMIC_SCRATCH=out_root, HDF5_USE_FILE_LOCKING='FALSE')
    extra = []
    for s in args.subject or []:
        extra += ['--subject', s]
    if args.max_trials is not None:
        extra += ['--max-trials', str(args.max_trials)]
    if args.device:
        extra += ['--device', args.device]
    if any(r['split'] == 'g1' for r in rows) and not os.path.isfile(os.path.join(data_root, 'xml_train', G1_BODY, 'canonical.xml')):
        sys.exit(f'{data_root}/xml_train/{G1_BODY}/canonical.xml not found: the evaluation set holds the G1 body model')

    # One evaluator process never mixes methods: the evaluators cache the subject models across the runs they are
    # given, and that cache is only valid within one method (e.g. the muscle rows use a different body model).
    units = {}
    for r in rows:
        if r['evaluator'] not in EVALUATORS:
            sys.exit(f'unknown evaluator {r["evaluator"]!r} in index.csv')
        units.setdefault((r['evaluator'], r['group'], r['name'], r['split']), []).append(r)

    cmds = []      # (label, command)
    for (ev, g, name, split), rs in units.items():
        script, flags, multi = EVALUATORS[ev]
        if split == 'g1':
            script, flags = G1_EVALUATORS[ev], ['--body', 'g1'] + flags
        dirs = [os.path.join(out_root, rel(r)) if args.dry_run else prepare(r, ck_root, out_root) for r in rs]
        if multi:
            n = max(1, min(args.jobs, len(dirs)))
            chunk = (len(dirs) + n - 1) // n
            for i in range(0, len(dirs), chunk):
                seeds = '-'.join(r['seed'] for r in rs[i:i + chunk])
                cmds.append((f'{name}_{split}_s{seeds}', [sys.executable, '-u', os.path.join(REPO, script), '--runs', *dirs[i:i + chunk], *flags, *extra]))
        else:
            for d, r in zip(dirs, rs):
                cmds.append((f'{name}_{split}_s{r["seed"]}', [sys.executable, '-u', os.path.join(REPO, script), '--run', d, *flags, *extra]))

    if args.dry_run:
        for label, c in cmds:
            print(label + ':', ' '.join(c))
        return

    log_dir = os.path.abspath(args.log_dir) if args.log_dir else os.path.join(out_root, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    if any(k[0] == 'eval_gaitdynamics' for k in units):
        # GaitDynamics reads one feature file per clip; they are derived from the clips and cached under <out>/gd_features
        log = os.path.join(log_dir, 'gd_features.log')
        print(f'building the GaitDynamics feature cache -> {log}', flush=True)
        with open(log, 'w') as fh:
            only = [x for s in args.subject or [] for x in ('--filter', '/{0}/{0}_{1}_'.format(*s.split('/', 1)))]
            rc = subprocess.call([sys.executable, '-u', os.path.join(REPO, 'baselines/gaitdynamics/gd_features.py'), '--all', *only],
                                 cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if rc:
            sys.exit(f'feature cache failed, see {log}')

    failed, running = [], []

    def reap(block):
        for item in list(running):
            label, proc, fh, log = item
            if block:
                proc.wait()
            if proc.poll() is None:
                continue
            fh.close()
            running.remove(item)
            txt = open(log, errors='replace').read()
            # the evaluators catch a failing run and carry on, so the log is checked as well as the exit status
            bad = proc.returncode != 0 or 'validate failed' in txt or 'Traceback' in txt
            print(f'{"FAILED" if bad else "done  "} {label}  ({log})', flush=True)
            if bad:
                failed.append(label)

    import time
    for label, c in cmds:
        while len(running) >= max(1, args.jobs):
            reap(False)
            time.sleep(2)
        log = os.path.join(log_dir, label + '.log')
        fh = open(log, 'w')
        print(f'start  {label}', flush=True)
        running.append((label, subprocess.Popen(c, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT), fh, log))
    while running:
        reap(True)

    n_ok = 0
    for r in rows:
        d = os.path.join(out_root, rel(r))
        n = sum(os.path.isfile(os.path.join(d, e, 'metrics.csv')) for e in os.listdir(d) if e.startswith('eval_'))
        n_ok += n > 0
        print(f'{rel(r):70s} {n:4d} eval set(s)')
    print(f'{n_ok} of {len(rows)} checkpoints scored; results in {out_root}')
    sys.exit(1 if failed or n_ok < len(rows) else 0)


if __name__ == '__main__':
    main()
