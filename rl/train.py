"""
Train one config with MuJoCo Warp and PyTorch PPO.

  python rl/train.py --config impedancemimic_seen
  python rl/train.py --config fixed_pd_stable_unseen --seed 1 --no-wandb
  python rl/train.py --config impedancemimic_seen --set ppo.num_timesteps=100000000

A config is rl/configs/<name>.yaml merged over rl/configs/_base.yaml; --set KEY=VAL overrides single keys
(prefix ppo. or env. for the nested blocks). The run is written to
$IMPEDANCEMIMIC_SCRATCH/runs/<config>/<YYMMDD>_<config>_<fm_id>_warp_s<seed>[_<tag>]/:
  manifest.json   config and provenance, read by rl/validation/validate.py
  progress.jsonl  one row per in-loop evaluation
  checkpoints/    PyTorch state dicts (policy, value, obs_norm): <step>.pt and final.pt
  grf_res.pt      the fitted GRF estimator, when the policy observes ref_grf_res

A start in an existing run directory resumes from its latest checkpoint unless --no-resume is given.

Multi-subject training (split: <name> in the config, or extra_subjects) uses one WarpMimicEnv with per-world
model parameters: all worlds run in a single kernel batch and each world carries the fitted parameters of its own
subject. The in-loop evaluation env holds the training subjects on their training clips
(ppo.eval_subjects_inloop restricts it). It is a diagnostic only and PPO never reads it. Held-out clips and
held-out subjects are scored by rl/validation/validate.py.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys

import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_SCRIPT_DIR)
_CFG_DIR = os.path.join(_SCRIPT_DIR, 'configs')
# Import from the repository root (lib.*) and from this directory (reference_np, model_utils, env, ...)
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _REPO)

from lib import paths


def _deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = (_deep_merge(a[k], v)
                  if isinstance(v, dict) and isinstance(a.get(k), dict) else v)
    return out


def load_config(name: str) -> dict:
    """rl/configs/<name>.yaml merged over rl/configs/_base.yaml (nested dicts are merged key by key)."""
    with open(os.path.join(_CFG_DIR, '_base.yaml')) as f:
        base = yaml.safe_load(f)
    with open(os.path.join(_CFG_DIR, f'{name}.yaml')) as f:
        over = yaml.safe_load(f) or {}
    return _deep_merge(base, over)


def git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=_REPO, text=True).strip()
    except Exception:
        return 'unknown'


def _latest_ckpt(ckpt_dir):
    """Path of the numbered checkpoint (<step>.pt) with the highest step, or None."""
    import pathlib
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
    ap.add_argument('--run-id-file', default='',
                    help='file that stores the run id on the first start and is read on later starts, so '
                         'that a job restarted on a later day resumes the same run directory instead '
                         'of opening a new dated one')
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

    run_id = args.run_id or (
        f'{datetime.date.today():%y%m%d}_{args.config}_{cfg["fm_id"]}_warp_s{args.seed}'
        + (f'_{args.tag}' if args.tag else '')
    )
    if args.run_id_file:
        rf = pathlib.Path(args.run_id_file)
        if rf.exists():
            run_id = rf.read_text().strip()
            print(f'Resuming persisted run id from {rf}')
        else:
            rf.parent.mkdir(parents=True, exist_ok=True)
            rf.write_text(run_id)
    run_dir  = paths.run_dir(args.config, run_id)
    ckpt_dir = run_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f'Run: {run_dir}')
    if 'ref_grf_res' in (cfg['env'].get('observations') or []):
        # The GRF estimator (rl/grf_residual.py) is fitted by the first env built here and saved in the run
        # directory. The in-loop evaluation env, a resumed run and validate.py load it from this path.
        cfg['env']['grf_res_ckpt'] = str(run_dir / 'grf_res.pt')
        # grf_res_ckpt_src: an existing fit (e.g. checkpoints/grf_estimator/<seen|unseen>/grf_res.pt) is copied
        # in, so that the policy uses exactly that estimator and the refit is skipped. The path is used as
        # given, so a relative path is resolved from the working directory.
        _src = cfg['env'].get('grf_res_ckpt_src')
        if _src and not (run_dir / 'grf_res.pt').exists():
            import shutil
            shutil.copy(str(_src), run_dir / 'grf_res.pt')
            print(f'grf_res_ckpt_src: copied {_src} → {run_dir / "grf_res.pt"}')

    # ── Build envs ──
    from reference_np import (load_reference, load_split, merge_references,
                              trials_for_subject)
    from model_utils import load_canonical, make_subject_model, set_mtp_passive, subject_idx_from_key
    from env import WarpMimicEnv

    lm  = load_canonical(cfg['fm_id'], cfg['material_run'], variant=cfg.get('model_variant'))   # e.g. 'muscle'
    tc  = cfg['env'].get('solref_tc')

    split = load_split(cfg.get('split'))
    if split:
        subjects        = split['subjects']
        holdout_clips   = split['holdout_clips']   # 'Dataset/subject' -> set of filenames
        holdout         = []                        # holdout_stems is not used with a split
        print(f'Split "{cfg["split"]}": {len(subjects)} training subjects, '
              f'{len(split["eval_subjects"])} eval subject(s)'
              + (f'; excluding clips matching {split["exclude_clips"]}'
                 if split['exclude_clips'] else ''))
    else:
        subjects      = [cfg['subject']] + (cfg.get('extra_subjects') or [])
        holdout_clips = {}
        holdout       = cfg.get('holdout_stems') or []
    nworld   = int(cfg['ppo']['num_envs'])

    print(f'Building {len(subjects)} subject(s): {nworld} worlds total '
          f'(~{nworld // len(subjects)} per subject, one batched env)')

    subject_data = []  # (mj_model, ref, bw), one per subject
    for subj in subjects:
        idx_s = subject_idx_from_key(lm, subj)
        m_s   = make_subject_model(lm, idx_s)
        if tc is not None:
            m_s.geom_solref[lm.sphere_gids, 0] = float(tc)
            if subj == subjects[0]:
                print(f'  solref_tc override: {float(tc)} (material fit was '
                      f'{lm.mj_model.geom_solref[lm.sphere_gids[0], 0]:.4f})')
        mtp_k = cfg['env'].get('mtp_stiffness')
        if mtp_k is not None:
            set_mtp_passive(m_s, mtp_k, cfg['env'].get('mtp_damping'))
            if subj == subjects[0]:
                print(f'  mtp_stiffness override: {float(mtp_k)} N·m/rad (xml_train 25)')

        h5s_s = trials_for_subject(subj, cfg['activities'],
                                   exclude=split['exclude_clips'] if split else ())
        if holdout_clips.get(subj):
            held = holdout_clips[subj]
            # Look the held-out clips up among all activities on disk: a held-out clip may belong to an
            # activity that is not in cfg['activities'].
            all_clips = trials_for_subject(subj, None,
                                           exclude=split['exclude_clips'] if split else ())
            missing = held - {os.path.basename(h) for h in all_clips}
            if missing:
                raise RuntimeError(f'{subj}: {len(missing)} holdout_clips not '
                                   f'found on disk, e.g. '
                                   f'{sorted(missing)[:3]} — split/data mismatch')
            n0 = len(h5s_s)
            h5s_s = [h for h in h5s_s if os.path.basename(h) not in held]
            print(f'  {subj}: holdout {n0 - len(h5s_s)} clips '
                  f'({n0} -> {len(h5s_s)} training clips)')
        elif subj == cfg.get('subject') and holdout:
            n0 = len(h5s_s)
            h5s_s = [h for h in h5s_s
                     if not any(s in os.path.basename(h) for s in holdout)]
            print(f'  holdout {holdout}: {n0} -> {len(h5s_s)} training clips')
        _pat = cfg.get('train_clip_patterns')
        if _pat:
            # train_clip_patterns: keep the clips whose path contains one of the patterns (task names such as
            # 'lunges', or activity directories such as '/jump/'). train_replay_frac keeps every N-th of the
            # other clips as replay (deterministic). A subject left with nothing keeps its first clip, so that
            # the per-subject world allocation does not change.
            _frac = float(cfg.get('train_replay_frac', 0.0))
            _every = int(round(1.0 / _frac)) if _frac > 0.0 else 0
            n0 = len(h5s_s)
            _kept = [h for i, h in enumerate(h5s_s)
                     if any(p in h for p in _pat) or (_every and i % _every == 0)]
            h5s_s = _kept if _kept else h5s_s[:1]
            print(f'  {subj}: train_clip_patterns {list(_pat)} replay {_frac}: {n0} -> {len(h5s_s)} clips'
                  + ('' if _kept else ' (none matched: first clip kept)'))
        if not h5s_s:
            raise RuntimeError(f'No H5 files for {subj} {cfg["activities"]}')

        ref_s, bw_s = load_reference(m_s, h5s_s,
                                      min_seg_len=cfg['min_seg_len'],
                                      max_seg_len=cfg.get('max_seg_len'),
                                      fm_id=cfg['fm_id'],
                                      mirror=bool(cfg['env'].get('mirror_augment', False)))
        print(f'  {subj}: {ref_s.n_frames} frames / {ref_s.n_segments} segs, '
              f'bw={bw_s:.0f} N')
        subject_data.append((m_s, ref_s, bw_s))

    if len(subjects) == 1:
        m0, ref0, bw0 = subject_data[0]
        env = WarpMimicEnv(m0, ref0, bw0, cfg['env'], nworld=nworld,
                           device='cuda')
    else:
        # One env with per-world model parameters: all subjects in a single kernel batch. Reference state
        # initialization keeps every world inside the frame range of its own subject.
        merged_ref, frame_off = merge_references([r for _, r, _ in subject_data])
        m0, _, bw0 = subject_data[0]
        env = WarpMimicEnv(
            m0, merged_ref, bw0, cfg['env'], nworld=nworld, device='cuda',
            subject_models=[m for m, _, _ in subject_data],
            subject_bws=[b for _, _, b in subject_data],
            subject_frame_offsets=frame_off)
        print(f'  per-world batched fields: {env._batched_fields}')
    env.subject_names = list(subjects)      # 'Dataset/subject' per subject index (metric names in ppo.py)
    all_envs = [env]
    print(f'  obs={env.observation_size} act={env.action_size} '
          f'substeps={env.n_substeps}')

    # ── In-loop evaluation env ──
    # Diagnostic only (PPO never reads it): reward and survival of the deterministic policy on the training
    # clips of every training subject. Episodes start by reference state initialization, so each one is a
    # random (subject, clip, start frame) of the training set, never of the test set.
    # ppo.eval_subjects_inloop restricts it to a subset of the training subjects. Per-dataset aggregates are
    # logged as eval/rps_<Dataset>. Across clips of different length, compare eval/reward_per_step rather
    # than eval/episode_reward.
    num_eval_envs = int(cfg['ppo'].get('num_eval_envs', 128))
    eval_keys = list(cfg['ppo'].get('eval_subjects_inloop') or subjects)
    bad = [k for k in eval_keys if k not in subjects]
    if bad:
        raise ValueError(f'ppo.eval_subjects_inloop not training subjects: {bad}')
    eval_data = [subject_data[subjects.index(k)] for k in eval_keys]
    # The in-loop evaluation sees the clean GRF estimate (observation noise / bias are training-only).
    eval_cfg = dict(cfg['env'], grf_res_obs_noise=0.0, grf_res_obs_bias=0.0)
    if len(eval_data) == 1:
        m_e, ref_e, bw_e = eval_data[0]
        eval_env = WarpMimicEnv(m_e, ref_e, bw_e, eval_cfg,
                                nworld=num_eval_envs, device='cuda')
    else:
        ref_e, off_e = merge_references([r for _, r, _ in eval_data])
        eval_env = WarpMimicEnv(
            eval_data[0][0], ref_e, eval_data[0][2], eval_cfg,
            nworld=num_eval_envs, device='cuda',
            subject_models=[m for m, _, _ in eval_data],
            subject_bws=[b for _, _, b in eval_data],
            subject_frame_offsets=off_e)
    eval_env.subject_names = list(eval_keys)
    print(f'  eval_env: {num_eval_envs} worlds over {len(eval_keys)} training '
          f'subject(s), training clips: {eval_keys}')

    # ── Networks ──
    from networks import Policy, Value, RunningMeanStd

    dev = torch.device('cuda')
    aux_size  = int(getattr(env, 'aux_size', 0)) if float(cfg.get('ppo', {}).get('aux_w', 0.0)) > 0 else 0
    policy    = Policy(env.observation_size, env.action_size,
                       hidden=tuple(cfg['networks']['policy']),
                       state_dep_std=bool(cfg.get('ppo', {}).get('state_dep_std', False)),
                       min_std=float(cfg.get('ppo', {}).get('min_std', 0.05)),
                       aux_size=aux_size).to(dev)
    # Muscle actuation, optional (ppo.muscle_init_excitation / ppo.muscle_init_std): start the muscle actions
    # near rest with small exploration noise instead of 50 % excitation and std 1. The excitation is
    # u = (tanh z + 1) / 2, so the bias for an initial excitation u0 is atanh(2 u0 − 1). A resumed run overwrites
    # both with the values of the checkpoint, as for every other parameter.
    _pp = cfg.get('ppo', {})
    if _pp.get('muscle_mean_bound') is not None:
        # soft bound on the muscle pre-activations (networks.Policy.set_mean_bound)
        if not getattr(env, '_muscle', False):
            raise ValueError('ppo.muscle_mean_bound needs actuation: muscle')
        policy.set_mean_bound(int(env.n_muscle), float(_pp['muscle_mean_bound']))
        print(f'  [muscle] pre-activation mean bounded at +-{float(_pp["muscle_mean_bound"]):g} on {int(env.n_muscle)} muscle actions')
    if _pp.get('muscle_init_excitation') is not None or _pp.get('muscle_init_std') is not None:
        if not getattr(env, '_muscle', False) or policy.state_dep_std:
            raise ValueError('ppo.muscle_init_excitation / muscle_init_std need actuation: muscle and a global log_std')
        import math as _math
        with torch.no_grad():
            _nm = int(env.n_muscle)
            if _pp.get('muscle_init_excitation') is not None:
                _z0 = _math.atanh(2.0 * float(_pp['muscle_init_excitation']) - 1.0)
                if policy._mb is not None:                       # bias that gives z0 after the mean bound
                    _z0 = policy._mb[1] * _math.atanh(_z0 / policy._mb[1])
                policy.mean_head.bias[:_nm] = _z0
            if _pp.get('muscle_init_std') is not None:
                policy.log_std[:_nm] = _math.log(float(_pp['muscle_init_std']))
        print(f'  [muscle] policy init: mean bias {float(policy.mean_head.bias[0]):+.3f} '
              f'(excitation {(_math.tanh(float(policy.mean_head.bias[0])) + 1) / 2:.3f}), '
              f'std {float(policy.log_std[0].exp()):.3f} on {_nm} muscle actions')
    # Asymmetric critic (env.priv_obs): the critic input is the observation plus privileged features, which
    # have their own running normaliser. With priv_size 0 (default) the critic sees the observation only. The
    # env.aux_obs targets share the privileged channel after the critic keys (critic_priv_size) and are the
    # regression targets of the actor's auxiliary head.
    priv_size = int(getattr(env, 'priv_size', 0))
    critic_priv_size = int(getattr(env, 'critic_priv_size', priv_size))
    value_net = Value(env.observation_size + critic_priv_size,
                      hidden=tuple(cfg['networks']['value'])).to(dev)
    obs_norm  = RunningMeanStd((env.observation_size,)).to(dev)
    priv_norm = RunningMeanStd((priv_size,)).to(dev) if priv_size > 0 else None
    if critic_priv_size > 0:
        print(f'  asymmetric critic: priv_obs={env.priv_keys[:len(cfg["env"].get("priv_obs") or [])]} (+{critic_priv_size} critic inputs)')
    if aux_size > 0:
        print(f'  aux head: aux_obs={env.aux_keys} ({aux_size} targets, aux_w {cfg["ppo"]["aux_w"]})')

    def _ckpt_state(step):
        st = {'step': step,
              'policy':   policy.state_dict(),
              'value':    value_net.state_dict(),
              'obs_norm': obs_norm.state_dict()}
        if priv_norm is not None:
            st['priv_norm'] = priv_norm.state_dict()
        return st

    # ── Resume ──
    start_step = 0
    if not args.no_resume:
        latest = _latest_ckpt(ckpt_dir)
        if latest:
            print(f'Resuming from {latest}')
            state = torch.load(latest, map_location=dev)
            policy.load_state_dict(state['policy'])
            value_net.load_state_dict(state['value'])
            obs_norm.load_state_dict(state['obs_norm'])
            if priv_norm is not None and 'priv_norm' in state:
                priv_norm.load_state_dict(state['priv_norm'])
            start_step = state.get('step', 0)
    if start_step == 0 and cfg.get('init_ckpt'):
        # init_ckpt: warm start of policy / value / obs_norm from the checkpoint of another run, with a fresh
        # optimiser, the step count from 0 and its own run directory. On a restart the resume above takes over.
        _ip = str(cfg['init_ckpt']).format(seed=args.seed)   # '{seed}' in the path → one config serves all seeds
        state = torch.load(_ip, map_location=dev)
        policy.load_state_dict(state['policy'])
        value_net.load_state_dict(state['value'])
        obs_norm.load_state_dict(state['obs_norm'])
        if priv_norm is not None and 'priv_norm' in state:
            priv_norm.load_state_dict(state['priv_norm'])
        print(f'init_ckpt: warm start from {_ip} (step {state.get("step", "?")} there; counting from 0 here)')

    # ── Manifest ──
    manifest = dict(
        config=args.config, run_id=run_id, seed=args.seed,
        commit=git_commit(), created=datetime.datetime.now().isoformat(),
        backend='mujoco_warp', cfg=cfg,
        subjects=subjects,
        eval_subjects_inloop=eval_keys,
        observation_size=env.observation_size,
        action_size=env.action_size,
        priv_size=priv_size,
        critic_priv_size=critic_priv_size,
        aux_size=aux_size,
        n_ref_frames=sum(ref.n_frames for _, ref, _ in subject_data),
        n_ref_segments=sum(ref.n_segments for _, ref, _ in subject_data),
        bw=float(bw0),
        # Version marker of the control law (per-leg GRF gate, linear M_jj gain scaling, gain_hard_cap).
        # validate.py warns when it scores a manifest without this marker.
        ctrl_semantics='v2-20260823',
    )
    # Store the training calibration of the per-joint action scale alpha_j, so that validate.py reuses it when
    # it scores a training subject: recalibrating on the evaluation clips would give different action scales
    # in training and evaluation.
    _alpha = getattr(env, 'alpha_by_subject', None)
    if _alpha is not None:
        manifest['alpha_j'] = dict(zip(subjects, _alpha))
    with open(run_dir / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)

    # ── Weights & Biases logging (optional) ──
    wb = None
    if not args.no_wandb:
        try:
            import wandb
            wb = wandb.init(project='impedancemimic', group=args.config,
                            name=run_id, config=manifest, dir=str(run_dir))
        except Exception as e:
            print(f'wandb disabled: {e}')

    progress_path = run_dir / 'progress.jsonl'

    def progress_fn(step, metrics):
        row = {'step': int(step), **{k: float(v) for k, v in metrics.items()}}
        with open(progress_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        if wb is not None:
            wb.log(row, step=row['step'])
        # checkpoint
        ckpt_path = ckpt_dir / f'{step:012d}.pt'
        torch.save(_ckpt_state(step), ckpt_path)

    # ── Train ──
    from ppo import train as ppo_train

    # A resumed run trains the remaining steps only
    ppo_cfg = dict(cfg['ppo'])
    if start_step > 0:
        ppo_cfg['num_timesteps'] = max(0, ppo_cfg['num_timesteps'] - start_step)

    print(f'PPO: {ppo_cfg}')
    ppo_train(all_envs, policy, value_net, obs_norm, ppo_cfg,
              eval_env=eval_env, progress_fn=progress_fn, device='cuda',
              priv_norm=priv_norm)

    # Final checkpoint
    final_path = ckpt_dir / 'final.pt'
    torch.save(_ckpt_state(int(ppo_cfg['num_timesteps']) + start_step), final_path)
    print(f'Done. Final checkpoint: {final_path}')

    if wb is not None:
        wb.finish()


if __name__ == '__main__':
    main()
