"""
PPO trainer of the SimPoE port (env_simpoe.py): the trainer of ppo_phc.py with the options below. With every option at
its default, train() behaves as ppo_phc.train. train_simpoe.py installs it as ppo_phc.train before it runs
phc_trainer.py.

  actor_lr / critic_lr / disc_lr    separate Adam learning rates (SimPoE: policy 5e-5, value 3e-4); default
                                    learning_rate
  lr_schedule                       constant | linear decay to 0 over num_timesteps
  entropy_schedule / clip_schedule  constant | linear decay of entropy_coef / e_clip to entropy_min / clip_min
  normalize_value                   True | False (critic trained on raw returns)
  discriminator off                 disc_reward_w = disc_coef = 0: no demo / replay buffers, no discriminator loss
                                    (SimPoE)
A learned exploration standard deviation is a trainable actor.sigma (train_simpoe.py sets requires_grad from
networks.learn_sigma).

The rollout, reward, GAE, value normalisation, losses, AMP buffers and clip curriculum are described in ppo_phc.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / 'rl'))
from ppo import compute_gae, eval_episodes  # noqa: E402  (helpers of rl/ppo.py)


class RingBuffer:
    """rl_games replay_buffer.ReplayBuffer: fixed-size FIFO, uniform sampling."""

    def __init__(self, size: int, dim: int, device):
        self.size, self.head, self.total = int(size), 0, 0
        self.buf = torch.zeros(self.size, dim, device=device)

    def store(self, x: torch.Tensor):
        n = x.shape[0]
        if n > self.size:
            x = x[torch.randperm(n, device=x.device)[:self.size]]
            n = self.size
        end = self.head + n
        if end <= self.size:
            self.buf[self.head:end] = x
        else:
            k = self.size - self.head
            self.buf[self.head:] = x[:k]
            self.buf[:n - k] = x[k:]
        self.head = end % self.size
        self.total += n

    def sample(self, n: int):
        filled = min(self.total, self.size)
        idx = torch.randint(0, filled, (n,), device=self.buf.device)
        return self.buf[idx]

    def __len__(self):
        return min(self.total, self.size)


def bound_loss(mu, soft_bound=1.0):
    """rl_games bound_loss: squared excess of the action mean beyond ±soft_bound, summed over actions. Returns (B,)."""
    mu_loss_high = torch.clamp_min(mu - soft_bound, 0.0) ** 2
    mu_loss_low = torch.clamp_max(mu + soft_bound, 0.0) ** 2
    return (mu_loss_low + mu_loss_high).sum(axis=-1)


def disc_loss_fn(disc, amp_norm, agent_obs, replay_obs, demo_obs, logit_reg, grad_penalty, weight_decay):
    """amp_agent._disc_loss on normalised AMP observations (the gradient penalty is taken with respect to the normalised
    demo observations, as upstream). Returns (loss, dict of logged scalars)."""
    agent_cat = amp_norm.normalize(torch.cat([agent_obs, replay_obs], dim=0))
    demo = amp_norm.normalize(demo_obs).detach().requires_grad_(True)
    disc_agent_logit = disc(agent_cat)
    disc_demo_logit = disc(demo)
    loss_agent = F.binary_cross_entropy_with_logits(disc_agent_logit, torch.zeros_like(disc_agent_logit))
    loss_demo = F.binary_cross_entropy_with_logits(disc_demo_logit, torch.ones_like(disc_demo_logit))
    loss = 0.5 * (loss_agent + loss_demo)
    logit_w = disc.get_disc_logit_weights()
    loss = loss + logit_reg * torch.sum(torch.square(logit_w))
    grad = torch.autograd.grad(disc_demo_logit, demo, grad_outputs=torch.ones_like(disc_demo_logit),
                               create_graph=True, retain_graph=True, only_inputs=True)[0]
    gp = torch.mean(torch.sum(torch.square(grad), dim=-1))
    loss = loss + grad_penalty * gp
    if weight_decay != 0:
        loss = loss + weight_decay * torch.sum(torch.square(torch.cat(disc.get_disc_weights(), dim=-1)))
    with torch.no_grad():
        acc_agent = (disc_agent_logit < 0).float().mean()
        acc_demo = (disc_demo_logit > 0).float().mean()
    return loss, {'disc_loss': float(loss), 'disc_gp': float(gp), 'disc_agent_acc': float(acc_agent),
                  'disc_demo_acc': float(acc_demo)}


@torch.no_grad()
def disc_reward(disc, amp_norm, amp_obs, scale):
    """AMP reward -log(max(1 − sigmoid(D(amp_obs)), 1e-4)) · scale. Returns (B,)."""
    logits = disc(amp_norm.normalize(amp_obs))
    prob = 1.0 / (1.0 + torch.exp(-logits))
    r = -torch.log(torch.maximum(1.0 - prob, torch.tensor(0.0001, device=amp_obs.device)))
    return torch.nan_to_num((r * scale).squeeze(-1))


@torch.no_grad()
def evaluate_clips(env, actor, obs_norm, term_dist: float, max_steps: int = 2000):
    """Auto-PMCP evaluation pass (im_amp.py eval): every training clip of every subject once, from its first frame,
    with the deterministic policy, terminated by the PHC distance rule at `term_dist` (0.5 upstream). Worlds only
    replay clips of their own subject (per-world model parameters). Returns failed (n_seg,) bool.
    auto_reset stays on: only the first done of each world counts, and a world that fell is re-initialised at once.
    A fallen body left to integrate for the rest of the wave can make the contact solver diverge and put NaN into the
    AMP buffers."""
    seg_start, seg_len, seg_subj = env.segment_table()
    ws = env._world_subj.cpu().numpy()
    S = int(ws.max()) + 1
    worlds_of = [np.flatnonzero(ws == s) for s in range(S)]
    segs_of = [np.flatnonzero(seg_subj == s) for s in range(S)]
    n_waves = max(int(np.ceil(len(segs_of[s]) / max(1, len(worlds_of[s])))) for s in range(S))
    failed = np.zeros(len(seg_start), dtype=bool)
    saved = env._phc_term_dist
    env._phc_term_dist = float(term_dist)
    actor.eval()
    dev = env.device
    for wave in range(n_waves):
        frames = torch.zeros(env.nworld, dtype=torch.long)
        owner = np.full(env.nworld, -1, dtype=np.int64)
        for s in range(S):
            w, g = worlds_of[s], segs_of[s]
            chunk = g[wave * len(w):(wave + 1) * len(w)]
            frames[w] = int(seg_start[g[0]]) if len(g) else 0        # idle worlds replay something valid
            frames[w[:len(chunk)]] = torch.from_numpy(seg_start[chunk])
            owner[w[:len(chunk)]] = chunk
        obs = env.reset_to(frames.to(dev))
        fell = torch.zeros(env.nworld, dtype=torch.bool, device=dev)
        finished = torch.zeros(env.nworld, dtype=torch.bool, device=dev)
        L = int(seg_len[owner[owner >= 0]].max()) if (owner >= 0).any() else 1
        for _ in range(min(L, max_steps)):
            mu, _ = actor(obs_norm.normalize(obs))
            obs, _, done, info = env.step(mu.clamp(-1.0, 1.0))
            d = done.bool() & ~finished
            fell |= d & (info['fall'] > 0.5)
            finished |= d
            if bool(finished.all()):
                break
        f = fell.cpu().numpy()
        m = owner >= 0
        failed[owner[m]] = f[m]
    env._phc_term_dist = saved
    actor.train()
    return torch.from_numpy(failed)


def train(env, actor, critic, disc, obs_norm, amp_norm, value_norm, cfg: dict,
          eval_env=None, progress_fn=None, device='cuda'):
    """Run PPO for cfg['num_timesteps'] environment steps (cfg = the ppo section of the config), with the discriminator
    only when disc_reward_w or disc_coef is non-zero. progress_fn(step, metrics) is called at each logging point (about
    num_evals over the run). Returns (actor, critic, disc)."""
    dev = torch.device(device)
    N = env.nworld
    obs_size, act_size, amp_size = env.observation_size, env.action_size, env.amp_obs_size

    horizon = int(cfg.get('horizon_length', 32))
    minibatch_size = int(cfg.get('minibatch_size', 16384))
    mini_epochs = int(cfg.get('mini_epochs', 6))
    gamma = float(cfg.get('gamma', 0.99))
    tau = float(cfg.get('tau', 0.95))
    lr = float(cfg.get('learning_rate', 2e-5))
    actor_lr = float(cfg.get('actor_lr', lr)); critic_lr = float(cfg.get('critic_lr', lr)); disc_lr = float(cfg.get('disc_lr', lr))
    lr_schedule = str(cfg.get('lr_schedule', 'constant'))
    assert lr_schedule in ('constant', 'linear'), lr_schedule
    normalize_value = bool(cfg.get('normalize_value', True))
    # Optional schedules of the entropy coefficient and the clip range, as in ML-Agents PPO: linear = decay from the
    # initial value to a floor over num_timesteps (ML-Agents DecayedValue floors: beta 1e-5, epsilon 0.1).
    entropy_schedule = str(cfg.get('entropy_schedule', 'constant')); entropy_min = float(cfg.get('entropy_min', 1e-5))
    clip_schedule = str(cfg.get('clip_schedule', 'constant')); clip_min = float(cfg.get('clip_min', 0.1))
    assert entropy_schedule in ('constant', 'linear') and clip_schedule in ('constant', 'linear')
    entropy_coef0, e_clip0 = None, None
    e_clip = float(cfg.get('e_clip', 0.2))
    critic_coef = float(cfg.get('critic_coef', 5.0))
    bounds_coef = float(cfg.get('bounds_loss_coef', 10.0))
    entropy_coef = float(cfg.get('entropy_coef', 0.0))
    grad_norm = float(cfg.get('grad_norm', 50.0))
    task_w = float(cfg.get('task_reward_w', 0.5))
    disc_w = float(cfg.get('disc_reward_w', 0.5))
    disc_coef = float(cfg.get('disc_coef', 5.0))
    disc_logit_reg = float(cfg.get('disc_logit_reg', 0.01))
    disc_gp = float(cfg.get('disc_grad_penalty', 5.0))
    disc_scale = float(cfg.get('disc_reward_scale', 2.0))
    disc_wd = float(cfg.get('disc_weight_decay', 1e-4))
    amp_batch = int(cfg.get('amp_batch_size', 512))
    amp_mb = min(int(cfg.get('amp_minibatch_size', 4096)), minibatch_size)
    demo_size = int(cfg.get('amp_obs_demo_buffer_size', 200_000))
    replay_size = int(cfg.get('amp_replay_buffer_size', 200_000))
    replay_keep = float(cfg.get('amp_replay_keep_prob', 0.01))
    total_steps = int(cfg.get('num_timesteps', 2_000_000_000))
    num_evals = int(cfg.get('num_evals', 20))
    episode_len = int(cfg.get('episode_length', 500))
    pmcp_interval = int(cfg.get('pmcp_eval_interval', 0))
    pmcp_term = float(cfg.get('pmcp_term_dist', 0.5))
    bootstrap_to = bool(cfg.get('bootstrap_on_timeout', True))

    use_disc = not (disc_w == 0.0 and disc_coef == 0.0)
    groups = [(actor, actor_lr), (critic, critic_lr)] + ([(disc, disc_lr)] if use_disc else [])
    param_groups = [{'params': [p for p in m.parameters() if p.requires_grad], 'lr': g_lr, 'base_lr': g_lr} for m, g_lr in groups]
    params = [p for g in param_groups for p in g['params']]
    optimizer = optim.Adam(param_groups, lr=lr, eps=1e-8)
    if not normalize_value:                                   # identity value normaliser
        value_norm.normalize = lambda x, clip=5.0: x
        value_norm.unnormalize = lambda x: x
        value_norm.update = lambda x: None
    rollout_size = N * horizon
    n_mb = max(1, rollout_size // minibatch_size)

    obs_buf = torch.zeros((horizon, N, obs_size), device=dev)
    act_buf = torch.zeros((horizon, N, act_size), device=dev)
    logp_buf = torch.zeros((horizon, N), device=dev)
    rew_buf = torch.zeros((horizon, N), device=dev)
    done_buf = torch.zeros((horizon, N), device=dev)
    to_buf = torch.zeros((horizon, N), device=dev)
    val_buf = torch.zeros((horizon, N), device=dev)
    amp_buf = torch.zeros((horizon, N, amp_size), device=dev)

    if use_disc:
        demo_buf = RingBuffer(demo_size, amp_size, dev)
        replay_buf = RingBuffer(replay_size, amp_size, dev)
        while len(demo_buf) < demo_size:                       # upstream _init_amp_demo_buf
            demo_buf.store(env.fetch_amp_obs_demo(amp_batch))
        amp_norm.update(demo_buf.buf)

    obs = env.reset()
    t_start = time.monotonic()
    steps_done = 0
    eval_interval = max(1, total_steps // (num_evals * rollout_size)) * rollout_size
    next_eval = eval_interval
    next_pmcp = pmcp_interval if pmcp_interval > 0 else None
    print(f'[ppo_phc] {total_steps:,} timesteps | {N} worlds × {horizon} steps = {rollout_size:,} per collect | '
          f'{n_mb} minibatches of {minibatch_size} × {mini_epochs} epochs | amp mb {amp_mb} | '
          f'lr actor {actor_lr} critic {critic_lr} ({lr_schedule}) γ {gamma} τ {tau} clip {e_clip} | disc {use_disc} | '
          f'value norm {normalize_value} | curriculum every '
          f'{pmcp_interval:,} samples (term {pmcp_term} m)' if pmcp_interval else
          f'[ppo_phc] {total_steps:,} timesteps | {N} worlds × {horizon} = {rollout_size:,} | no curriculum',
          flush=True)

    rew_comp_acc, rew_comp_n = {}, {}
    stats_acc = {}
    while steps_done < total_steps:
        actor.eval(); critic.eval(); disc.eval()
        with torch.no_grad():
            for t in range(horizon):
                obs_n = obs_norm.normalize(obs)
                action, logp = actor.sample(obs_n)
                v = value_norm.unnormalize(critic(obs_n))
                obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, v
                obs, rew, done, info = env.step(action.clamp(-1.0, 1.0))
                rew_buf[t], done_buf[t], to_buf[t] = rew, done, info['time_out']
                amp_buf[t] = info['amp_obs']
                for k, val in info.items():
                    if k.startswith('reward_'):
                        rew_comp_acc[k] = rew_comp_acc.get(k, 0.0) + val.sum()
                        rew_comp_n[k] = rew_comp_n.get(k, 0) + val.numel()
            next_v = value_norm.unnormalize(critic(obs_norm.normalize(obs)))
            flat_amp = amp_buf.flatten(0, 1)
            r_disc = (disc_reward(disc, amp_norm, flat_amp, disc_scale).view(horizon, N) if use_disc
                      else torch.zeros_like(rew_buf))
            combined = torch.nan_to_num(task_w * rew_buf + disc_w * r_disc)
            rew_comp_acc['reward_disc'] = rew_comp_acc.get('reward_disc', 0.0) + r_disc.sum()
            rew_comp_n['reward_disc'] = rew_comp_n.get('reward_disc', 0) + r_disc.numel()

        advantages, returns = compute_gae(combined, val_buf, done_buf, next_v, to_buf,
                                          gamma=gamma, lam=tau, bootstrap_on_timeout=bootstrap_to)
        flat_obs = obs_buf.flatten(0, 1)
        flat_act = act_buf.flatten(0, 1)
        flat_logp = logp_buf.flatten(0, 1)
        flat_ret = returns.flatten(0, 1)
        flat_adv = advantages.flatten(0, 1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)     # upstream normalize_advantage
        obs_norm.update(flat_obs)
        value_norm.update(flat_ret)
        flat_ret_n = value_norm.normalize(flat_ret)
        if use_disc:
            amp_norm.update(flat_amp)
            demo_buf.store(env.fetch_amp_obs_demo(amp_batch))                    # upstream _update_amp_demos
            if replay_buf.total > replay_size:                                     # upstream _store_replay_amp_obs
                keep = torch.rand(flat_amp.shape[0], device=dev) < replay_keep
                replay_buf.store(flat_amp[keep])
            else:
                replay_buf.store(flat_amp)
        frac = max(0.0, 1.0 - steps_done / max(1, total_steps))
        if lr_schedule == 'linear':
            for g in optimizer.param_groups:
                g['lr'] = g['base_lr'] * frac
        if entropy_coef0 is None:
            entropy_coef0, e_clip0 = entropy_coef, e_clip
        if entropy_schedule == 'linear':
            entropy_coef = entropy_min + (entropy_coef0 - entropy_min) * frac
        if clip_schedule == 'linear':
            e_clip = clip_min + (e_clip0 - clip_min) * frac

        actor.train(); critic.train(); disc.train()
        for _ in range(mini_epochs):
            perm = torch.randperm(rollout_size, device=dev)
            for mb in range(n_mb):
                idx = perm[mb * minibatch_size:(mb + 1) * minibatch_size]
                obs_b = obs_norm.normalize(flat_obs[idx])
                mu, sigma = actor(obs_b)
                dist = torch.distributions.Normal(mu, sigma)
                logp = dist.log_prob(flat_act[idx]).sum(-1)
                ratio = torch.exp(logp - flat_logp[idx])
                adv = flat_adv[idx]
                a_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - e_clip, 1.0 + e_clip)).mean()
                values = critic(obs_b)
                c_loss = ((flat_ret_n[idx] - values) ** 2).mean()
                b_loss = bound_loss(mu).mean()
                entropy = dist.entropy().sum(-1).mean()
                if use_disc:
                    d_loss, d_info = disc_loss_fn(disc, amp_norm, flat_amp[idx][:amp_mb], replay_buf.sample(amp_mb),
                                                  demo_buf.sample(amp_mb), disc_logit_reg, disc_gp, disc_wd)
                else:
                    d_loss, d_info = torch.zeros((), device=dev), {}
                loss = a_loss + critic_coef * c_loss - entropy_coef * entropy + bounds_coef * b_loss + disc_coef * d_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, grad_norm)
                optimizer.step()
                s = {'policy_loss': float(a_loss), 'value_loss': float(c_loss), 'bounds_loss': float(b_loss),
                     'entropy': float(entropy), 'clip_frac': float((torch.abs(ratio - 1.0) > e_clip).float().mean()),
                     **d_info}
                for k, val in s.items():
                    stats_acc.setdefault(k, []).append(val)

        steps_done += rollout_size
        env.set_training_progress(steps_done / max(1, total_steps))

        if next_pmcp is not None and steps_done >= next_pmcp:
            t0 = time.monotonic()
            failed = evaluate_clips(env, actor, obs_norm, pmcp_term)
            n_hist = env.update_clip_failures(failed)
            obs = env.reset()
            print(f'[ppo_phc] auto-PMCP eval at {steps_done:,}: {int(failed.sum())}/{len(failed)} clips failed '
                  f'(term {pmcp_term} m); {n_hist} clips in the termination history; {time.monotonic() - t0:.0f} s',
                  flush=True)
            stats_acc.setdefault('pmcp_failed_frac', []).append(float(failed.float().mean()))
            next_pmcp += pmcp_interval

        if steps_done >= next_eval or steps_done >= total_steps:
            elapsed = time.monotonic() - t_start
            sps = steps_done / elapsed
            metrics = {'training/sps': sps, 'training/total_steps': steps_done, 'training/walltime': elapsed,
                       'training/entropy_coef': entropy_coef, 'training/e_clip': e_clip,
                       'training/reward_mean': float(combined.mean()), 'training/task_reward_mean': float(rew_buf.mean()),
                       'training/disc_reward_mean': float(r_disc.mean())}
            for k, vs in stats_acc.items():
                metrics[f'training/{k}'] = float(np.mean(vs))
            for k in sorted(rew_comp_acc):
                metrics[f'training/{k}'] = float(rew_comp_acc[k]) / max(1, rew_comp_n[k])
            rew_comp_acc.clear(); rew_comp_n.clear()
            if eval_env is not None:
                eval_m = eval_episodes(eval_env, actor, obs_norm, episode_len)
                metrics.update(eval_m)
                print(f'[ppo_phc] {steps_done:>12,} steps | {sps:>8,.0f} sps | eval_rew={eval_m["eval/episode_reward"]:.2f} '
                      f'rps={eval_m["eval/reward_per_step"]:.3f} ep_len={eval_m["eval/avg_episode_length"]:.1f} | '
                      f'train imit {metrics.get("training/reward_imit", 0):.3f} power {metrics.get("training/reward_power", 0):.3f} '
                      f'disc {metrics.get("training/reward_disc", 0):.3f} | disc acc {metrics.get("training/disc_agent_acc", 0):.2f}/'
                      f'{metrics.get("training/disc_demo_acc", 0):.2f}', flush=True)
                obs = env.reset() if eval_env is env else obs
            else:
                print(f'[ppo_phc] {steps_done:>12,} steps | {sps:>8,.0f} sps | rew={float(combined.mean()):.4f}', flush=True)
            if progress_fn:
                progress_fn(steps_done, metrics)
            next_eval += eval_interval
            stats_acc.clear()

    return actor, critic, disc
