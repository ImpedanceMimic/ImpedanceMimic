"""
Stage 2: train the GRF refinement model of GaitDynamics (Tan et al.;
TransformerEncoderArchitecture) on the cached features of a split. Replicates
upstream train_models.py -> BaselineModel.train_loop
(stanfordnmbl/GaitDynamics, model/model.py @ 8dc5aed):

  data      MotionDataset: trials that pass the training filters (lumbar,
            wrong CoP, heading range, length, jitter division). MinMaxScaler
            (-10, 10) fitted on the concatenation of the kept trials.
  sampling  __len__ = pseudo_dataset_len. Every item = uniform dataset ->
            uniform trial of that dataset -> uniform 150-frame window start
            (dataset-balanced, as upstream).
  loss      MSE on the 12 kinetic columns inside a (B, T, 63) zero tensor,
            averaged over all entries (DiffusionShellForAdaptingTheOriginalFramework)
  optim     Adan lr 4e-4 wd 0.02 (model.get_optimizer), batch 32, drop_last
  EMA       beta 0.999, updated every step. Inference uses the EMA weights.
  budget    epochs x pseudo_dataset_len x batch_size windows (upstream
            defaults 7680 x 100 x 32). Upstream has no validation-based
            selection and neither does this script: the final EMA checkpoint
            is the model.

  python baselines/gaitdynamics/train_gaitdynamics.py --config gaitdynamics_seen [--seed 0]

Needs the feature cache of gd_features.py. The output layout is that of rl/train.py:
  $IMPEDANCEMIMIC_SCRATCH/runs/<config>/<YYMMDD>_<config>_gd_s<seed>[_<tag>]/
    manifest.json  progress.jsonl  checkpoints/final.pt  (+ periodic epoch checkpoints)
eval_gaitdynamics.py then writes eval_<Dataset>_<subject>/metrics.csv next to them, so
that summarize.py pools GaitDynamics like every RL method.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO / 'rl'))
sys.path.insert(0, str(_REPO))
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

from gd_data import (CACHE_VERSION, WINDOW_LEN, clip_cache_path, load_clip_features, load_gd_config,
                     training_clips)
from gd_upstream_np import KINEMATIC_COL_LOC, KINETIC_COL_LOC, MODEL_STATES_COLUMNS, jitter_sub_trials
from gd_upstream_torch import EMA, Normalizer, TransformerEncoderArchitecture, shell_loss


def git_commit():
    """Short hash of the checked-out commit, 'unknown' outside a git checkout."""
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=_REPO, text=True).strip()
    except Exception:
        return 'unknown'


def available_win_starts(missing: np.ndarray, window_len: int) -> list[int]:
    """TrialData.set_available_win_start: window starts fully inside a run of
    frames with GRF present (upstream probably_missing run-length rule)."""
    out = []
    T = len(missing)
    i = 0
    while i < T:
        if missing[i]:
            i += 1
            continue
        j = i
        while j < T and not missing[j]:
            j += 1
        if j - i >= window_len:
            out.extend(range(i, j - window_len + 1))
        i = j
    return out


def build_trials(h5s, cfg, log):
    """Load the cached features, apply the upstream training filters and split the
    trials at the jitter break points. Returns the list of trials, each a dict with
    states (L, 63) float32, dataset, subject, activity, path and starts (valid window
    starts), and the filter tally."""
    filt = cfg.get('train_filters', {})
    tally = dict(clips=len(h5s), missing_cache=0, bad_lumbar=0, bad_cop=0, large_turn=0, short=0,
                 divided=0, no_window=0, kept=0)
    trials = []
    for h in h5s:
        if not clip_cache_path(h).exists():
            tally['missing_cache'] += 1
            continue
        f = load_clip_features(h)
        m = f['meta']
        if m['cache_version'] != CACHE_VERSION:
            raise RuntimeError(f'{h}: cache version {m["cache_version"]} != {CACHE_VERSION}; rebuild')
        # load_addb exclusions (order as upstream)
        if filt.get('lumbar', True) and m['bad_lumbar']:
            tally['bad_lumbar'] += 1; continue
        if filt.get('wrong_cop', True) and m['bad_cop']:
            tally['bad_cop'] += 1; continue
        if filt.get('large_turn', True) and m['large_turn']:
            tally['large_turn'] += 1; continue
        if filt.get('short', True) and m['short']:
            tally['short'] += 1; continue
        states, missing = f['states'], f['missing']
        ranges = jitter_sub_trials(len(states), list(f['breaks'])) if filt.get('jitter', True) else [(0, len(states))]
        if len(ranges) != 1 or ranges[0] != (0, len(states)):
            tally['divided'] += 1
        kept_any = False
        for s, e in ranges:
            starts = available_win_starts(missing[s:e], WINDOW_LEN)
            if not starts:
                continue
            trials.append(dict(states=states[s:e], dataset=m['dataset'], subject=m['subject_key'],
                               activity=m['activity'], path=m['path'], starts=starts))
            kept_any = True
        if kept_any:
            tally['kept'] += 1
        else:
            tally['no_window'] += 1
    if tally['missing_cache']:
        raise RuntimeError(f'{tally["missing_cache"]} training clips have no feature cache — run '
                           f'gd_features.py --config <config> first')
    log(f'[train_gaitdynamics] training filters: {tally}; {len(trials)} trials after jitter division')
    return trials, tally


class MotionDataset(torch.utils.data.Dataset):
    """Upstream MotionDataset sampling: uniform dataset -> uniform trial -> uniform window.
    The index passed to __getitem__ is ignored."""

    def __init__(self, trials, pseudo_dataset_len, window_len, seed):
        self.trials = trials
        self.window_len = window_len
        self.pseudo_dataset_len = int(pseudo_dataset_len)
        self.dset_and_trials = {}
        for i, t in enumerate(trials):
            self.dset_and_trials.setdefault(t['dataset'], []).append(i)
        self.dsets = sorted(self.dset_and_trials)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.pseudo_dataset_len

    def __getitem__(self, _):
        dset = self.dsets[self.rng.integers(len(self.dsets))]
        ids = self.dset_and_trials[dset]
        i_trial = ids[self.rng.integers(len(ids))]
        t = self.trials[i_trial]
        s = t['starts'][self.rng.integers(len(t['starts']))]
        return t['states_n'][s:s + self.window_len], i_trial, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VAL')
    ap.add_argument('--run-id', default='')
    ap.add_argument('--run-id-file', default='')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-clips', type=int, default=None, help='quick test: first N training clips')
    ap.add_argument('--clip-filter', action='append', default=[], help='keep training clips whose path contains this')
    args = ap.parse_args()

    cfg = load_gd_config(args.config)
    for kv in args.set:
        k, v = kv.split('=', 1)
        cfg[k] = yaml.safe_load(v)

    # upstream fix_seed()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from lib import paths
    run_id = args.run_id or (f'{datetime.date.today():%y%m%d}_{args.config}_gd_s{args.seed}'
                             + (f'_{args.tag}' if args.tag else ''))
    if args.run_id_file:
        rf = Path(args.run_id_file)
        if rf.exists():
            run_id = rf.read_text().strip()
        else:
            rf.parent.mkdir(parents=True, exist_ok=True)
            rf.write_text(run_id)
    run_dir = paths.run_dir(args.config, run_id)
    ckpt_dir = run_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / 'train.log'

    def log(msg):
        print(msg, flush=True)
        with open(log_path, 'a') as f:
            f.write(msg + '\n')

    log(f'Run: {run_dir}')

    # ── data ─────────────────────────────────────────────────────────────────
    h5s, split = training_clips(cfg)
    if args.clip_filter:
        h5s = [h for h in h5s if any(f in h for f in args.clip_filter)]
    if args.max_clips:
        h5s = h5s[:args.max_clips]
    log(f'[train_gaitdynamics] split {cfg["split"]}: {len(split["subjects"])} training subjects, '
        f'{len(h5s)} training clips (activities {cfg["activities"]}, exclude {split["exclude_clips"]})')
    trials, tally = build_trials(h5s, cfg, log)
    if not trials:
        sys.exit('no training trials')
    per_dset = {}
    for t in trials:
        per_dset[t['dataset']] = per_dset.get(t['dataset'], 0) + 1
    log(f'[train_gaitdynamics] trials per dataset (uniform dataset sampling): {per_dset}')
    total_frames = sum(len(t['states']) for t in trials)
    log(f'[train_gaitdynamics] {total_frames} frames = {total_frames / 100 / 3600:.2f} h')

    data_concat = torch.cat([torch.from_numpy(t['states']) for t in trials], dim=0)
    normalizer = Normalizer(data_concat, list(range(data_concat.shape[1])))
    for t in trials:
        t['states_n'] = normalizer.normalize(torch.from_numpy(t['states'])).clone().detach().float()
    del data_concat

    dataset = MotionDataset(trials, cfg['pseudo_dataset_len'], WINDOW_LEN, args.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(cfg['batch_size']), shuffle=True,
                                         pin_memory=(args.device == 'cuda'), drop_last=True, num_workers=0)

    # ── model ────────────────────────────────────────────────────────────────
    dev = torch.device(args.device)
    model = TransformerEncoderArchitecture(len(MODEL_STATES_COLUMNS), KINEMATIC_COL_LOC,
                                           nlayers=int(cfg['nlayers'])).to(dev)
    master_model = copy.deepcopy(model)
    ema = EMA(float(cfg['ema_beta']))
    optim = model.get_optimizer()
    for g in optim.param_groups:
        g['lr'] = float(cfg['lr']); g['weight_decay'] = float(cfg['weight_decay'])
    n_params = sum(p.numel() for p in model.parameters())
    log(f'[train_gaitdynamics] TransformerEncoderArchitecture: {n_params:,} params, input {model.input_dim} '
        f'kinematic → output {model.output_dim} kinetic; Adan lr {cfg["lr"]} wd {cfg["weight_decay"]}, '
        f'EMA {cfg["ema_beta"]}; {cfg["epochs"]} epochs × {cfg["pseudo_dataset_len"]} × {cfg["batch_size"]} '
        f'= {int(cfg["epochs"]) * int(cfg["pseudo_dataset_len"]) * int(cfg["batch_size"]):,} windows')

    def ckpt_state(epoch):
        return {'epoch': int(epoch),
                'ema_state_dict': master_model.state_dict(),
                'model_state_dict': model.state_dict(),
                'normalizer': normalizer.state_dict(),
                'columns': list(MODEL_STATES_COLUMNS),
                'kinematic_col_loc': list(KINEMATIC_COL_LOC),
                'kinetic_col_loc': list(KINETIC_COL_LOC)}

    manifest = dict(
        config=args.config, run_id=run_id, seed=args.seed, commit=git_commit(),
        created=datetime.datetime.now().isoformat(), backend='gaitdynamics',
        cfg=dict(cfg, env={'actuation': 'gaitdynamics', 'rewards': {}}),   # env stub, as in the RL manifests
        subjects=list(split['subjects']), n_train_clips=len(h5s), filters=tally,
        trials_per_dataset=per_dset, n_params=n_params, upstream='stanfordnmbl/GaitDynamics@8dc5aed',
        cache_version=CACHE_VERSION,
    )
    with open(run_dir / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)

    # ── training loop (upstream train_loop) ──────────────────────────────────
    epochs = int(cfg['epochs'])
    ema_interval = int(cfg.get('ema_interval', 1))
    ckpt_every = int(cfg.get('ckpt_every', 997))
    progress_path = run_dir / 'progress.jsonl'
    t0 = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        avg_loss = 0.0
        n_steps = 0
        for step, (x, _, _) in enumerate(loader):
            x = x.to(dev, non_blocking=True)
            total_loss, _ = shell_loss(model, x)
            optim.zero_grad()
            total_loss.backward()
            optim.step()
            avg_loss += float(total_loss.detach())
            n_steps += 1
            if step % ema_interval == 0:
                ema.update_model_average(master_model, model)
        row = {'epoch': epoch, 'loss_simple': avg_loss / max(1, n_steps), 'walltime': time.monotonic() - t0}
        with open(progress_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            log(f'[train_gaitdynamics] epoch {epoch}/{epochs}  loss {row["loss_simple"]:.6f}  '
                f'{row["walltime"] / 60:.1f} min')
        if epoch % ckpt_every == 0 and epoch != epochs:
            torch.save(ckpt_state(epoch), ckpt_dir / f'{epoch:06d}.pt')
    torch.save(ckpt_state(epochs), ckpt_dir / 'final.pt')
    log(f'Done. Final checkpoint: {ckpt_dir / "final.pt"}')


if __name__ == '__main__':
    main()
