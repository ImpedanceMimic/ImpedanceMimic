"""
Stage 1 command line: build the GaitDynamics feature cache (gd_data.py) for the
split of a config (its training clips and every clip of its eval sets) or for
every clip on disk. Needs numpy, scipy, mujoco and h5py, not torch.

  python baselines/gaitdynamics/gd_features.py --config gaitdynamics_seen
  python baselines/gaitdynamics/gd_features.py --all            # every clip of a subject with a body model
  python baselines/gaitdynamics/gd_features.py --config gaitdynamics_seen --limit 6   # quick test

The cache is keyed by clip, not by split, so converting all clips once serves
every split. Existing files are skipped unless --overwrite is given.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

from gd_data import build_cache, cache_root, clip_cache_path, eval_sets, load_gd_config, training_clips


def clips_for_config(cfg: dict):
    """(training clips, eval clips) of the split of a config, as h5 paths."""
    train, _ = training_clips(cfg)
    ev = [h for e in eval_sets(cfg) for h in e['trials']]
    return train, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='configs/<name>.yaml (split + activities)')
    ap.add_argument('--all', action='store_true', help='every clip under paths.CLIPS of a subject with a body model')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='first N clips only (quick test)')
    ap.add_argument('--filter', action='append', default=[], help='keep clips whose path contains this (repeatable)')
    ap.add_argument('--fm-id', default=None)
    ap.add_argument('--material-run', default=None)
    args = ap.parse_args()

    base = load_gd_config(args.config) if args.config else load_gd_config('gaitdynamics_unseen')
    fm_id = args.fm_id or base['fm_id']
    material_run = args.material_run or base['material_run']

    if args.all:
        import numpy as np
        from lib import paths
        from reference_np import _subject_key_from_h5
        # clips retargeted to a robot have no subject model of this foot model and are left out
        known = {str(s) for s in np.load(paths.xml_train(fm_id) / 'subject_params.npz', allow_pickle=True)['subjects']}
        h5s = sorted(str(p) for p in paths.CLIPS.glob('*/*/*.h5') if _subject_key_from_h5(str(p)) in known)
        print(f'[gd_features] all clips on disk: {len(h5s)}')
    else:
        if not args.config:
            sys.exit('need --config or --all')
        train, ev = clips_for_config(base)
        h5s = sorted(set(train) | set(ev))
        print(f'[gd_features] {args.config}: {len(train)} training clips, {len(ev)} eval clips, '
              f'{len(h5s)} unique')
    if args.filter:
        h5s = [h for h in h5s if any(f in h for f in args.filter)]
    if args.limit:
        h5s = h5s[:args.limit]
    build_cache(h5s, fm_id, material_run, overwrite=args.overwrite)
    print(f'[gd_features] cache: {cache_root()}  e.g. {clip_cache_path(h5s[0]) if h5s else "-"}')


if __name__ == '__main__':
    main()
