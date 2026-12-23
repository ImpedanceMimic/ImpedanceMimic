"""
Shared training script of the PHC and SimPoE ports. It follows rl/train.py (same data loading, subject models, split
handling, run directory layout, manifest, resume, wandb), builds env_phc.PHCEnv with the networks of networks_phc.py and
runs ppo_phc.train.

Run it through an entry point, which first installs the environment class (and, for SimPoE, the optimizer):

  python baselines/phc/train_phc.py            --config phc_seen --seed 0 [--tag t] [--set ppo.num_timesteps=…]
  python baselines/phc/train_phc_our_reward.py --config phc_our_reward_seen --seed 0
  python baselines/phc/train_simpoe.py         --config simpoe_seen --seed 0

Configs live in baselines/phc/configs. _base.yaml holds the physics and gain keys of rl/configs/_base.yaml and PHC's
env / network / PPO settings. Output: runs/<config>/<YYMMDD>_<config>_<fm_id>_warp_s<seed>[_<tag>]/ with manifest.json,
progress.jsonl and checkpoints/*.pt {policy, value, disc, obs_norm, amp_norm, value_norm}. validate_phc.py and
validate_simpoe.py score a run with the benchmark evaluator (rl/validation/validate.py).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_RL = os.path.join(_REPO, 'rl')
_CFG_DIR = os.path.join(_HERE, 'configs')
sys.path.insert(0, _HERE)
sys.path.insert(0, _RL)
sys.path.insert(0, _REPO)
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

from lib import paths  # noqa: E402


def _deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = (_deep_merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v)
    return out


def load_config(name: str) -> dict:
    """configs/<name>.yaml merged over configs/_base.yaml (nested dicts are merged key by key)."""
    with open(os.path.join(_CFG_DIR, '_base.yaml')) as f:
        base = yaml.safe_load(f)
    with open(os.path.join(_CFG_DIR, f'{name}.yaml')) as f:
        over = yaml.safe_load(f) or {}
    return _deep_merge(base, over)


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=_REPO, text=True).strip()
    except Exception:
        return 'unknown'


def _latest_ckpt(ckpt_dir):
    """Path of the checkpoint <step>.pt with the highest step, or None."""
    p = pathlib.Path(ckpt_dir)
    if not p.exists():
        return None
    best = None
    for f in p.iterdir():
        if f.suffix == '.pt':
            try:
                n = int(f.stem)
                if best is None or n > best[0]:
                    best = (n, str(f))
            except ValueError:
                pass
    return best[1] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VAL')
    ap.add_argument('--no-wandb', action='store_true')
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--run-id', default='')
    ap.add_argument('--run-id-file', default='')
    args = ap.parse_args()

    cfg = load_config(args.config)
    for kv in args.set:
        k, v = kv.split('=', 1)
        v = yaml.safe_load(v)
        if k.startswith('ppo.'):
            cfg['ppo'][k.removeprefix('ppo.')] = v
        elif k.startswith('env.'):
            cfg['env'][k.removeprefix('env.')] = v
        else:
            cfg[k] = v

    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_id = args.run_id or (f'{datetime.date.today():%y%m%d}_{args.config}_{cfg["fm_id"]}_warp_s{args.seed}'
                             + (f'_{args.tag}' if args.tag else ''))
    if args.run_id_file:
        rf = pathlib.Path(args.run_id_file)
        if rf.exists():
            run_id = rf.read_text().strip()
            print(f'Resuming persisted run id from {rf}')
        else:
            rf.parent.mkdir(parents=True, exist_ok=True)
            rf.write_text(run_id)
    run_dir = paths.run_dir(args.config, run_id)
    ckpt_dir = run_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f'Run: {run_dir}')

    # --- Environments (as rl/train.py, with env_phc.PHCEnv instead of WarpMimicEnv) ---
    from reference_np import load_reference, load_split, merge_references, trials_for_subject
    from model_utils import load_canonical, make_subject_model, set_mtp_passive, subject_idx_from_key
    from env_phc import PHCEnv, concat_ref_bodies, precompute_ref_bodies, tracked_body_ids

    lm = load_canonical(cfg['fm_id'], cfg['material_run'])
    tc = cfg['env'].get('solref_tc')
    split = load_split(cfg.get('split'))
    if not split:
        raise SystemExit('PHC configs must name a split')
    subjects = split['subjects']
    holdout_clips = split['holdout_clips']
    print(f'Split "{cfg["split"]}": {len(subjects)} training subjects, {len(split["eval_subjects"])} eval subject(s)'
          + (f'; excluding clips matching {split["exclude_clips"]}' if split['exclude_clips'] else ''))
    nworld = int(cfg['ppo']['num_envs'])
    print(f'Building {len(subjects)} subject(s): {nworld} worlds total (~{nworld // len(subjects)} per subject, one batched env)')

    body_ids, body_names = tracked_body_ids(lm.mj_model)
    subject_data = []
    for subj in subjects:
        idx_s = subject_idx_from_key(lm, subj)
        m_s = make_subject_model(lm, idx_s)
        if tc is not None:
            m_s.geom_solref[lm.sphere_gids, 0] = float(tc)
        mtp_k = cfg['env'].get('mtp_stiffness')
        if mtp_k is not None:
            set_mtp_passive(m_s, mtp_k, cfg['env'].get('mtp_damping'))
        h5s_s = trials_for_subject(subj, cfg['activities'], exclude=split['exclude_clips'])
        if holdout_clips.get(subj):
            held = holdout_clips[subj]
            all_clips = trials_for_subject(subj, None, exclude=split['exclude_clips'])
            missing = held - {os.path.basename(h) for h in all_clips}
            if missing:
                raise RuntimeError(f'{subj}: {len(missing)} holdout_clips not found on disk, e.g. {sorted(missing)[:3]}')
            n0 = len(h5s_s)
            h5s_s = [h for h in h5s_s if os.path.basename(h) not in held]
            print(f'  {subj}: holdout {n0 - len(h5s_s)} clips ({n0} -> {len(h5s_s)} training clips)')
        if not h5s_s:
            raise RuntimeError(f'No H5 files for {subj} {cfg["activities"]}')
        ref_s, bw_s = load_reference(m_s, h5s_s, min_seg_len=cfg['min_seg_len'], max_seg_len=cfg.get('max_seg_len'),
                                     fm_id=cfg['fm_id'])
        rb_s = precompute_ref_bodies(m_s, ref_s, body_ids)
        print(f'  {subj}: {ref_s.n_frames} frames / {ref_s.n_segments} segs, bw={bw_s:.0f} N')
        subject_data.append((m_s, ref_s, bw_s, rb_s))

    if len(subjects) == 1:
        m0, ref0, bw0, rb0 = subject_data[0]
        env = PHCEnv(m0, ref0, bw0, cfg['env'], nworld=nworld, device='cuda', ref_bodies=rb0)
    else:
        merged_ref, frame_off = merge_references([r for _, r, _, _ in subject_data])
        m0, _, bw0, _ = subject_data[0]
        env = PHCEnv(m0, merged_ref, bw0, cfg['env'], nworld=nworld, device='cuda',
                     ref_bodies=concat_ref_bodies([rb for _, _, _, rb in subject_data]),
                     subject_models=[m for m, _, _, _ in subject_data],
                     subject_bws=[b for _, _, b, _ in subject_data], subject_frame_offsets=frame_off)
        print(f'  per-world batched fields: {env._batched_fields}')
    env.subject_names = list(subjects)
    print(f'  obs={env.observation_size} act={env.action_size} amp_obs={env.amp_obs_size} substeps={env.n_substeps}')

    num_eval_envs = int(cfg['ppo'].get('num_eval_envs', 128))
    eval_keys = list(cfg['ppo'].get('eval_subjects_inloop') or subjects)
    eval_data = [subject_data[subjects.index(k)] for k in eval_keys]
    if len(eval_data) == 1:
        m_e, ref_e, bw_e, rb_e = eval_data[0]
        eval_env = PHCEnv(m_e, ref_e, bw_e, cfg['env'], nworld=num_eval_envs, device='cuda', ref_bodies=rb_e)
    else:
        ref_e, off_e = merge_references([r for _, r, _, _ in eval_data])
        eval_env = PHCEnv(eval_data[0][0], ref_e, eval_data[0][2], cfg['env'], nworld=num_eval_envs, device='cuda',
                          ref_bodies=concat_ref_bodies([rb for _, _, _, rb in eval_data]),
                          subject_models=[m for m, _, _, _ in eval_data],
                          subject_bws=[b for _, _, b, _ in eval_data], subject_frame_offsets=off_e)
    eval_env.subject_names = list(eval_keys)
    print(f'  eval_env: {num_eval_envs} worlds over {len(eval_keys)} training subject(s), training clips')

    # --- Networks (rl_games AMP builder, im.yaml) ---
    from networks_phc import Actor, Critic, Discriminator, RunningMeanStd, ValueNorm
    dev = torch.device('cuda')
    net = cfg['networks']
    actor = Actor(env.observation_size, env.action_size, units=tuple(net['actor']), activation=net['activation'],
                  sigma_init=float(net['sigma_init'])).to(dev)
    critic = Critic(env.observation_size, units=tuple(net['critic']), activation=net['activation']).to(dev)
    disc = Discriminator(env.amp_obs_size, units=tuple(net['disc']), activation=net['activation']).to(dev)
    obs_norm = RunningMeanStd((env.observation_size,)).to(dev)
    amp_norm = RunningMeanStd((env.amp_obs_size,)).to(dev)
    value_norm = ValueNorm((1,)).to(dev)
    n_par = {k: sum(p.numel() for p in m.parameters()) for k, m in (('actor', actor), ('critic', critic), ('disc', disc))}
    print(f'  networks: {n_par}')

    def _ckpt_state(step):
        return {'step': step, 'policy': actor.state_dict(), 'value': critic.state_dict(), 'disc': disc.state_dict(),
                'obs_norm': obs_norm.state_dict(), 'amp_norm': amp_norm.state_dict(),
                'value_norm': value_norm.state_dict(), 'clip_counts': env._clip_counts.cpu()}

    start_step = 0
    if not args.no_resume:
        latest = _latest_ckpt(ckpt_dir)
        if latest:
            print(f'Resuming from {latest}')
            state = torch.load(latest, map_location=dev)
            actor.load_state_dict(state['policy']); critic.load_state_dict(state['value']); disc.load_state_dict(state['disc'])
            obs_norm.load_state_dict(state['obs_norm']); amp_norm.load_state_dict(state['amp_norm'])
            value_norm.load_state_dict(state['value_norm'])
            if 'clip_counts' in state and len(state['clip_counts']) == env.n_seg:
                env._clip_counts.copy_(state['clip_counts'].to(dev)); env._refresh_clip_sampling()
            start_step = state.get('step', 0)

    manifest = dict(
        config=args.config, run_id=run_id, seed=args.seed, commit=git_commit(),
        created=datetime.datetime.now().isoformat(), backend='mujoco_warp', method='phc',
        upstream='ZhengyiLuo/PHC@846988d', cfg=cfg, subjects=subjects, eval_subjects_inloop=eval_keys,
        observation_size=env.observation_size, action_size=env.action_size, amp_obs_size=env.amp_obs_size,
        tracked_bodies=body_names, n_ref_frames=sum(r.n_frames for _, r, _, _ in subject_data),
        n_ref_segments=sum(r.n_segments for _, r, _, _ in subject_data), bw=float(bw0),
        ctrl_semantics='v2-20260823',
    )
    with open(run_dir / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)

    wb = None
    if not args.no_wandb:
        try:
            import wandb
            wb = wandb.init(project='impedancemimic', group=args.config, name=run_id, config=manifest, dir=str(run_dir))
        except Exception as e:
            print(f'wandb disabled: {e}')
    progress_path = run_dir / 'progress.jsonl'

    def progress_fn(step, metrics):
        row = {'step': int(step), **{k: float(v) for k, v in metrics.items()}}
        with open(progress_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        if wb is not None:
            wb.log(row, step=row['step'])
        torch.save(_ckpt_state(step), ckpt_dir / f'{step:012d}.pt')

    from ppo_phc import train as ppo_train
    ppo_cfg = dict(cfg['ppo'])
    if start_step > 0:
        ppo_cfg['num_timesteps'] = max(0, ppo_cfg['num_timesteps'] - start_step)
    print(f'PPO: {ppo_cfg}')
    ppo_train(env, actor, critic, disc, obs_norm, amp_norm, value_norm, ppo_cfg,
              eval_env=eval_env, progress_fn=progress_fn, device='cuda')
    final_path = ckpt_dir / 'final.pt'
    torch.save(_ckpt_state(int(ppo_cfg['num_timesteps']) + start_step), final_path)
    print(f'Done. Final checkpoint: {final_path}')
    if wb is not None:
        wb.finish()


if __name__ == '__main__':
    main()
