"""
PPO trainer for WarpMimicEnv.

Each iteration collects `unroll_length` steps from all worlds, computes GAE(λ) advantages, and runs
`num_updates_per_batch` epochs over `num_minibatches` shuffled minibatches of the rollout.
bootstrap_on_timeout: an episode that ends by truncation (time-out, not a fall) is not treated as terminal and
its return bootstraps from the value estimate.

Multi-subject training uses one WarpMimicEnv with per-world model parameters (see env.py), so train() normally
receives a single env. One policy is shared by all subjects.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


@torch.no_grad()
def compute_gae(rewards, values, dones, next_value, time_outs,
                gamma=0.97, lam=0.95, bootstrap_on_timeout=True):
    """
    GAE(λ) advantage estimation.

    Args:
        rewards:    (T, N) float32
        values:     (T, N) float32   V(s_t)
        dones:      (T, N) float32   1 if the episode ended at this step (fall or truncation)
        next_value: (N,)  float32    V(s_{T+1})
        time_outs:  (T, N) float32   1 if the episode was truncated (not a fall)

    Returns (advantages, returns), both (T, N), with returns = advantages + values.
    """
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(N, device=rewards.device, dtype=torch.float32)

    for t in reversed(range(T)):
        next_val = next_value if t == T - 1 else values[t + 1]
        if bootstrap_on_timeout:
            non_terminal = 1.0 - dones[t] + time_outs[t]
        else:
            non_terminal = 1.0 - dones[t]
        delta       = rewards[t] + gamma * next_val * non_terminal - values[t]
        gae         = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae

    return advantages, advantages + values


def ppo_update(policy, value_net, obs_norm, optimizer,
               obs_b, actions_b, old_log_probs_b,
               advantages_b, returns_b,
               clip_eps=0.3, entropy_cost=1e-2, value_loss_coef=0.5,
               priv_norm=None, priv_b=None, critic_priv=None, aux_w=0.0, aux_index=None,
               extra_loss=None):
    """One gradient step on a minibatch. Returns the loss terms as a dict of floats.

    priv_b (asymmetric critic): privileged features appended to the critic input only, the first critic_priv
    columns of them (all when None). aux_w > 0 adds aux_w · Huber(policy.aux(obs), priv_norm(priv_b)[:, aux_index]):
    the actor's auxiliary head regresses the privileged targets (env.aux_obs) in normalised units.
    extra_loss(obs_norm_b) returns a scalar (or None) that is added to the loss (e.g. distillation to a teacher)."""
    obs_norm_b   = obs_norm.normalize(obs_b)
    priv_n_b     = None if priv_b is None else priv_norm.normalize(priv_b)
    vin          = (obs_norm_b if priv_b is None
                    else torch.cat([obs_norm_b, priv_n_b[:, :critic_priv] if critic_priv is not None else priv_n_b], dim=1))
    new_log_probs = policy.action_log_prob(obs_norm_b, actions_b)
    entropy       = policy.entropy(obs_norm_b)
    ratio         = torch.exp(new_log_probs - old_log_probs_b)
    adv_norm      = (advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)
    surr1 = ratio * adv_norm
    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_norm
    policy_loss  = -torch.min(surr1, surr2).mean()
    value_loss   = 0.5 * (value_net(vin) - returns_b).pow(2).mean()
    loss = policy_loss + value_loss_coef * value_loss - entropy_cost * entropy.mean()
    aux_loss = None
    if aux_w > 0.0 and aux_index is not None and priv_n_b is not None:
        aux_loss = nn.functional.huber_loss(policy.aux(obs_norm_b), priv_n_b[:, aux_index].detach(), delta=1.0)
        loss = loss + aux_w * aux_loss
    extra = None if extra_loss is None else extra_loss(obs_norm_b)
    if extra is not None:
        loss = loss + extra
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(
        list(policy.parameters()) + list(value_net.parameters()), max_norm=0.5)
    optimizer.step()
    out = {'policy_loss': float(policy_loss),
           'value_loss':  float(value_loss),
           'entropy':     float(entropy.mean())}
    if aux_loss is not None:
        out['aux_loss'] = float(aux_loss)
    if extra is not None:
        out['extra_loss'] = float(extra)
    return out


def _subject_tags(env, S: int):
    """(dataset, slug) per subject index of a multi-subject env. train.py sets
    env.subject_names = ['Dataset/subject', ...]; without it the slug is
    'subj{i}' and dataset is None (no per-dataset aggregates)."""
    names = getattr(env, 'subject_names', None)
    if not names or len(names) != S:
        return [(None, f'subj{s}') for s in range(S)]
    return [(k.split('/', 1)[0], k.replace('/', '_')) for k in names]


@torch.no_grad()
def eval_episodes(eval_env, policy, obs_norm, episode_length: int):
    """
    Run eval_env with the deterministic policy for up to `episode_length` steps, collecting one episode per
    world (completed, or cut at the step cap). Returns a metrics dict with keys:
        eval/episode_reward       mean total reward per episode
        eval/avg_episode_length   mean steps per episode
        eval/sps                  evaluation steps per second (measured here)
        eval/reward_per_step      mean over worlds of reward / length. Comparable across clips of different
                                  length, whereas the summed reward is capped by the clip length
        eval/rps_{Dataset}        reward_per_step per dataset (multi-subject env with subject_names set and
                                  more than one dataset)
    """
    policy.eval()
    dev  = next(policy.parameters()).device
    N    = eval_env.nworld

    obs           = eval_env.reset()
    ep_reward_acc = torch.zeros(N, device=dev)
    ep_len_acc    = torch.zeros(N, device=dev)
    ep_done       = torch.zeros(N, dtype=torch.bool, device=dev)

    t0 = time.monotonic()
    total_steps = 0

    for _ in range(episode_length):
        mean, _ = policy(obs_norm.normalize(obs))   # deterministic: mean action
        obs, reward, done, _ = eval_env.step(mean)
        total_steps += N

        active = ~ep_done
        ep_reward_acc += reward * active.float()
        ep_len_acc    += active.float()
        ep_done |= done.bool() & active

        if ep_done.all():
            break

    # Every world contributes exactly one episode (finished, or truncated at episode_length): the accumulators
    # stop at done, so they already hold the per-world episode totals.
    elapsed = time.monotonic() - t0
    out = {
        'eval/episode_reward':     float(ep_reward_acc.mean()),
        'eval/avg_episode_length': float(ep_len_acc.mean()),
        'eval/sps':                total_steps / max(elapsed, 1e-6),
    }
    rps = ep_reward_acc / ep_len_acc.clamp(min=1.0)
    out['eval/reward_per_step'] = float(rps.mean())
    ws = getattr(eval_env, '_world_subj', None)
    if getattr(eval_env, '_multi', False) and ws is not None:
        S = int(ws.max()) + 1
        tags = _subject_tags(eval_env, S)
        ds_rps = {}
        for s, (ds, _) in enumerate(tags):
            if ds is not None:
                ds_rps.setdefault(ds, []).append(rps[ws == s])
        if len(ds_rps) > 1:
            for ds, chunks in ds_rps.items():
                out[f'eval/rps_{ds}'] = float(torch.cat(chunks).mean())
    return out


def train(envs, policy, value_net, obs_norm, cfg: dict,
          eval_env=None, progress_fn=None, device='cuda', priv_norm=None,
          extra_loss_fn=None):
    """
    Full PPO training loop. Returns (policy, value_net, obs_norm).

    Args:
        envs:        WarpMimicEnv or list of WarpMimicEnv. With a list, the rollouts of all envs are
                     concatenated before the PPO update.
        policy / value_net / obs_norm: networks and observation normaliser (updated in place)
        cfg:         the ppo block of the YAML config
        eval_env:    WarpMimicEnv for the in-loop evaluation (nworld = num_eval_envs): the training subjects
                     on their training clips (train.py). Diagnostic only, its metrics are logged and never
                     used for training. If None, the evaluation metrics are skipped.
        progress_fn: callable(step, metrics), called at each evaluation point (about num_evals over the run)
        priv_norm:   RunningMeanStd for the env.priv() features (asymmetric critic; required iff
                     env.priv_size > 0). The critic sees [obs_norm, priv_norm]; the policy sees obs_norm only.
        extra_loss_fn: optional (obs_norm_b, train_frac) → scalar loss or None, added to every minibatch loss
                     (e.g. distillation to a teacher). train_frac is the fraction of training done, in [0, 1].
    """
    if not isinstance(envs, list):
        envs = [envs]

    dev = torch.device(device)
    total_nworld  = sum(e.nworld for e in envs)
    obs_size      = envs[0].observation_size
    act_size      = envs[0].action_size
    priv_size     = int(getattr(envs[0], 'priv_size', 0))
    use_priv      = priv_size > 0
    if use_priv and priv_norm is None:
        raise ValueError('env.priv_obs is set but ppo.train got no priv_norm')

    critic_priv   = int(getattr(envs[0], 'critic_priv_size', priv_size))
    aux_w         = float(cfg.get('aux_w', 0.0))
    aux_index     = getattr(envs[0], 'aux_index', None) if aux_w > 0.0 else None
    if aux_w > 0.0 and aux_index is None:
        raise ValueError('ppo.aux_w > 0 needs env.aux_obs (privileged targets for the aux head)')
    if aux_index is not None:
        print(f'[aux_head] {len(aux_index)} targets {envs[0].aux_keys}, aux_w {aux_w}; critic priv {critic_priv}/{priv_size}', flush=True)

    def _vin(obs_n, priv):
        return obs_n if not use_priv else torch.cat(
            [obs_n, priv_norm.normalize(priv)[:, :critic_priv]], dim=1)

    unroll_length = int(cfg.get('unroll_length', 20))
    batch_size    = int(cfg.get('batch_size', 1024))
    n_epochs      = int(cfg.get('num_updates_per_batch', 4))
    num_evals     = int(cfg.get('num_evals', 20))
    gamma         = float(cfg.get('discounting', 0.97))
    lam           = float(cfg.get('gae_lambda', 0.95))
    lr            = float(cfg.get('learning_rate', 3e-4))
    lr_final      = cfg.get('lr_final')          # optional linear decay lr -> lr_final over num_timesteps
    lr_final      = float(lr_final) if lr_final is not None else None
    entropy_cost  = float(cfg.get('entropy_cost', 1e-2))
    clip_eps      = float(cfg.get('clipping_epsilon', 0.3))
    bootstrap_to  = bool(cfg.get('bootstrap_on_timeout', True))
    total_steps   = int(cfg.get('num_timesteps', 400_000_000))
    episode_len   = int(cfg.get('episode_length', 500))

    optimizer    = optim.Adam(
        list(policy.parameters()) + list(value_net.parameters()), lr=lr)
    rollout_size  = total_nworld * unroll_length
    n_minibatches = int(cfg.get('num_minibatches', 32))
    minibatch_size = rollout_size // n_minibatches

    obs_buf     = torch.zeros((unroll_length, total_nworld, obs_size),
                              dtype=torch.float32, device=dev)
    action_buf  = torch.zeros((unroll_length, total_nworld, act_size),
                              dtype=torch.float32, device=dev)
    logp_buf    = torch.zeros((unroll_length, total_nworld), dtype=torch.float32, device=dev)
    reward_buf  = torch.zeros((unroll_length, total_nworld), dtype=torch.float32, device=dev)
    done_buf    = torch.zeros((unroll_length, total_nworld), dtype=torch.float32, device=dev)
    timeout_buf = torch.zeros((unroll_length, total_nworld), dtype=torch.float32, device=dev)
    value_buf   = torch.zeros((unroll_length, total_nworld), dtype=torch.float32, device=dev)
    priv_buf    = (torch.zeros((unroll_length, total_nworld, priv_size),
                               dtype=torch.float32, device=dev) if use_priv else None)

    # Reset all envs and keep the current observation of each
    obs_per_env = [e.reset() for e in envs]
    priv_per_env = [e.priv() for e in envs] if use_priv else None

    t_start     = time.monotonic()
    steps_done  = 0
    eval_interval = max(1, total_steps // (num_evals * rollout_size)) * rollout_size
    next_eval   = eval_interval

    n_envs_str = (f'{len(envs)} subjects × {envs[0].nworld} worlds'
                  if len(envs) > 1 else f'{total_nworld} worlds')
    print(f'[ppo] {total_steps:,} timesteps | '
          f'{n_envs_str} × {unroll_length} steps = {rollout_size:,} per collect | '
          f'{n_minibatches} minibatches × {n_epochs} epochs')

    rew_comp_acc = {}   # per-term reward sums (GPU tensors), reset at each evaluation point
    rew_comp_n   = {}

    while steps_done < total_steps:
        # ── Collect rollout ──
        policy.eval(); value_net.eval()
        with torch.no_grad():
            for t in range(unroll_length):
                # Observations of all envs, concatenated
                obs = torch.cat(obs_per_env, dim=0)  # (total_nworld, obs_size)
                obs_norm_t = obs_norm.normalize(obs)
                action, logp = policy.sample(obs_norm_t)
                priv = torch.cat(priv_per_env, dim=0) if use_priv else None
                v = value_net(_vin(obs_norm_t, priv))

                obs_buf[t]    = obs
                if use_priv:
                    priv_buf[t] = priv
                action_buf[t] = action
                logp_buf[t]   = logp
                value_buf[t]  = v

                step_results = []
                off = 0
                for e in envs:
                    step_results.append((off, e.nworld,
                                         e.step(action[off:off + e.nworld])))
                    off += e.nworld
                new_obs_per_env = []
                new_priv_per_env = []
                for off_i, n_i, (obs_i, rew_i, done_i, info_i) in step_results:
                    reward_buf[t, off_i:off_i + n_i]  = rew_i
                    done_buf[t, off_i:off_i + n_i]    = done_i
                    timeout_buf[t, off_i:off_i + n_i] = info_i['time_out']
                    # Per-term reward components (env metrics 'reward_<name>'): running sums kept on the
                    # GPU and converted to floats only at the evaluation point, so the rollout loop never syncs.
                    for k, v in info_i.items():
                        if k.startswith('reward_'):
                            rew_comp_acc[k] = rew_comp_acc.get(k, 0.0) + v.sum()
                            rew_comp_n[k]   = rew_comp_n.get(k, 0) + v.numel()
                    new_obs_per_env.append(obs_i)
                    if use_priv:
                        new_priv_per_env.append(info_i['priv'])
                obs_per_env = new_obs_per_env
                if use_priv:
                    priv_per_env = new_priv_per_env

            obs_last = torch.cat(obs_per_env, dim=0)
            priv_last = torch.cat(priv_per_env, dim=0) if use_priv else None
            next_v = value_net(_vin(obs_norm.normalize(obs_last), priv_last))

        # ── GAE ──
        advantages, returns = compute_gae(
            reward_buf, value_buf, done_buf, next_v, timeout_buf,
            gamma=gamma, lam=lam, bootstrap_on_timeout=bootstrap_to)

        flat_obs  = obs_buf.flatten(0, 1)
        flat_act  = action_buf.flatten(0, 1)
        flat_logp = logp_buf.flatten(0, 1)
        flat_adv  = advantages.flatten(0, 1)
        flat_ret  = returns.flatten(0, 1)
        obs_norm.update(flat_obs)
        flat_priv = priv_buf.flatten(0, 1) if use_priv else None
        if use_priv:
            priv_norm.update(flat_priv)

        # ── PPO updates ──
        policy.train(); value_net.train()
        stats_acc = {}
        _frac_now = steps_done / max(1, total_steps)
        _extra = ((lambda ob: extra_loss_fn(ob, _frac_now))
                  if extra_loss_fn is not None else None)
        for _epoch in range(n_epochs):
            perm = torch.randperm(rollout_size, device=dev)
            for mb in range(n_minibatches):
                idx = perm[mb * minibatch_size: (mb + 1) * minibatch_size]
                s = ppo_update(policy, value_net, obs_norm, optimizer,
                               flat_obs[idx], flat_act[idx], flat_logp[idx],
                               flat_adv[idx], flat_ret[idx],
                               clip_eps=clip_eps, entropy_cost=entropy_cost,
                               priv_norm=priv_norm if use_priv else None,
                               priv_b=flat_priv[idx] if use_priv else None,
                               critic_priv=critic_priv if use_priv else None,
                               aux_w=aux_w, aux_index=aux_index,
                               extra_loss=_extra)
                for k, v in s.items():
                    stats_acc.setdefault(k, []).append(v)

        steps_done += rollout_size
        if lr_final is not None:
            _f = min(1.0, steps_done / max(1, total_steps))
            for _g in optimizer.param_groups:
                _g['lr'] = lr + (lr_final - lr) * _f
        _frac = steps_done / max(1, total_steps)
        for _e in (envs if isinstance(envs, list) else [envs]):
            _e.set_training_progress(_frac)

        # ── Evaluation and progress ──
        if steps_done >= next_eval or steps_done >= total_steps:
            elapsed = time.monotonic() - t_start
            sps     = steps_done / elapsed
            metrics = {
                'training/sps':         sps,
                'training/total_steps': steps_done,
                'training/walltime':    elapsed,
                'training/reward_mean': float(reward_buf.mean()),
            }
            for k, vs in stats_acc.items():
                metrics[f'training/{k}'] = float(np.mean(vs))
            # Per-term reward components, averaged over the interval
            for k in sorted(rew_comp_acc):
                metrics[f'training/{k}'] = (
                    float(rew_comp_acc[k]) / max(1, rew_comp_n[k]))
            rew_comp_acc.clear(); rew_comp_n.clear()
            if eval_env is not None:
                eval_m = eval_episodes(eval_env, policy, obs_norm, episode_len)
                metrics.update(eval_m)
                print(f'[ppo] {steps_done:>12,} steps | {sps:>8,.0f} sps | '
                      f'eval_rew={eval_m["eval/episode_reward"]:.2f} '
                      f'rps={eval_m["eval/reward_per_step"]:.3f} '
                      f'ep_len={eval_m["eval/avg_episode_length"]:.1f}')
            else:
                print(f'[ppo] {steps_done:>12,} steps | {sps:>8,.0f} sps | '
                      f'rew={float(reward_buf.mean()):.4f}')

            if progress_fn:
                progress_fn(steps_done, metrics)
            next_eval += eval_interval
            stats_acc.clear()

    return policy, value_net, obs_norm
