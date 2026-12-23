"""ScheduledPolicy: the gain table of extract_schedules.py replayed as a policy.

Looks up precomputed joint gains by the gait phase or event phase of the reference and returns
the corresponding action vector. It has the call signature of the trained policy, so
rl/validation/validate.py rolls it out like a network.

Table formats (key `version`): v1 and v2 tables index every frame by the right-foot heel-strike
phase, with flat rows for the non-gait activities. v3 tables keep that for walk and run, and
index jump, flexion and lateral frames by event knots rebuilt from the reference at construction
(event_index.py). Frames of those activities outside a detected cycle use the activity's flat
row, and cycles on the left leg read the table mirrored.

Usage:
    from scheduled_policy import ScheduledPolicy
    policy = ScheduledPolicy(schedule_path, env, activity, device)
    mean, _ = policy(obs_norm.normalize(obs))
"""
import numpy as np
import torch

# Side channel of the optional gain reflex. The gain-schedule loader of rl/validation/validate.py
# calls BalancePolicy.forward and then ScheduledPolicy.gains_at without passing tensors between
# them, so forward leaves its aux-head output here and gains_at reads it when the table declares
# a gain reflex.
REFLEX_SLOT = {}
LEG_OF_JOINT = np.r_[np.zeros(6, int), np.ones(6, int), np.full(3, 2)]   # R leg, L leg, lumbar


class ScheduledPolicy:
    """Phase-indexed gain table as a policy.

    Action layout of the impedance actuation: [a_kp (nu), a_kd (nu), a_dq (nu)], with
    kp = kp0 * exp(gain_log_scale * a_kp) and kd = kd0 * exp(gain_log_scale_kd * a_kd).

    At construction every reference frame is indexed (gait phase from the right-foot heel
    strikes; v3 tables: event knots for jump, flexion and lateral) and its gain actions are
    precomputed from the table: a_kp = log(kp / kp0) / gain_log_scale, likewise a_kd.

    gains_base / gains_at return these gain actions. The gain schedule baseline combines them
    with the a_dq of a trained network (train_gain_schedule.py). Called directly, the policy
    computes a_dq itself as a feedforward of the reference torques, plus an optional pelvis-pitch
    feedback.

    A table may declare a gain reflex: a few scalars output by the a_dq network that shift the
    gain level of each joint block (see apply_reflex and apply_reflex_residual). The released
    gain schedule declares none.
    """

    def __init__(self, schedule_path, env, activity, device='cuda',
                 balance_gain=0.0, balance_damp=0.0):
        """
        Args:
            schedule_path: gain table (NPZ) written by extract_schedules.py
            env: WarpMimicEnv instance (nominal gains, reference, contact flags, action scales)
            activity: table row for reference frames whose activity is not in the table
            device: torch device
            balance_gain: proportional gain of the pelvis-pitch feedback added to the ankle and
                hip-flexion offsets; 0 disables the feedback
            balance_damp: derivative gain of that feedback (on the pitch-rate error)
        """
        self.env = env
        self.dev = torch.device(device)
        self.nu = env.nu
        self.balance_gain = float(balance_gain)
        self.balance_damp = float(balance_damp)

        data = np.load(schedule_path, allow_pickle=True)
        self.sched_activities = list(data['activities'])
        self.version = str(data['version']) if 'version' in data.files else 'v1'
        # median cycle duration per activity (s): the fallback cycle length for a reference
        # segment that holds a single right heel strike (see _build_gait_phase)
        self.cycle_T_median = (dict(zip(self.sched_activities, [float(x) for x in data['cycle_T_median']]))
                               if 'cycle_T_median' in data.files else {})
        # Optional gain reflex, declared by the table: the aux head of the δq network carries
        # n = 2 x B scalars ([kp block 0..B-1, kd block 0..B-1], action units) starting at
        # gain_reflex_aux_offset. The table key gain_reflex_blocks gives the block id of each joint;
        # without it the blocks are right leg / left leg / lumbar (B = 3, n = 6).
        self.gain_reflex_n = int(data['gain_reflex_n']) if 'gain_reflex_n' in data.files else 0
        self.gain_reflex_aux_offset = int(data['gain_reflex_aux_offset']) if self.gain_reflex_n else 0
        blocks = (np.asarray(data['gain_reflex_blocks'], dtype=int) if 'gain_reflex_blocks' in data.files
                  else LEG_OF_JOINT)
        assert blocks.shape == (self.nu,) and blocks.min() == 0, blocks
        self.reflex_blocks = blocks
        self.n_reflex_blocks = int(blocks.max()) + 1
        if self.gain_reflex_n:
            assert self.gain_reflex_n == 2 * self.n_reflex_blocks, \
                f'gain_reflex_n {self.gain_reflex_n} != 2 × {self.n_reflex_blocks} blocks'
        self._leg_of_joint = torch.from_numpy(blocks).to(self.dev)
        # Reflex mode, declared by the table. 'imitation' (default when the key is absent): the aux
        # slice is tanh-squashed and sets the level of each block (apply_reflex). 'rl': the slice
        # is the mean of a PPO action h = bound * tanh(z) that is added to the block level of the
        # table (apply_reflex_residual; h = 0 leaves the table unchanged).
        self.gain_reflex_mode = (str(data['gain_reflex_mode']) if 'gain_reflex_mode' in data.files
                                 else 'imitation')
        self.gain_reflex_bound = (float(data['gain_reflex_bound']) if 'gain_reflex_bound' in data.files
                                  else 1.0)
        assert self.gain_reflex_mode in ('imitation', 'rl'), self.gain_reflex_mode

        # All activity schedules: (n_act, 101, 15)
        self.all_kp_norm = torch.from_numpy(
            data['kp_norm_mean'].astype(np.float32)).to(self.dev)
        self.all_kd_norm = torch.from_numpy(
            data['kd_norm_mean'].astype(np.float32)).to(self.dev)
        if self.version == 'v3':
            import os, sys
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from event_index import rules_from_table
            self.flat_kp_norm = torch.from_numpy(data['flat_kp_norm'].astype(np.float32)).to(self.dev)
            self.flat_kd_norm = torch.from_numpy(data['flat_kd_norm'].astype(np.float32)).to(self.dev)
            self.event_activities = [a for a, k in zip(self.sched_activities, data['index_kind'])
                                     if str(k) == 'event']
            self.event_rules = rules_from_table(data)

        # Build mapping from env activity IDs → schedule index
        from reference_np import ACTIVITY_IDS
        self._act_to_sched = torch.zeros(max(ACTIVITY_IDS.values()) + 2,
                                         dtype=torch.long, device=self.dev)
        default_ai = self.sched_activities.index(activity) if activity in self.sched_activities else 0
        self._act_to_sched[:] = default_ai  # fallback
        for name, env_id in ACTIVITY_IDS.items():
            if name in self.sched_activities:
                self._act_to_sched[env_id] = self.sched_activities.index(name)

        # Per-frame activity IDs from the reference
        if hasattr(env.ref, 'activity') and env.ref.activity is not None:
            self.ref_act_gpu = torch.from_numpy(
                np.asarray(env.ref.activity, dtype=np.int64)).to(self.dev)
        else:
            self.ref_act_gpu = None

        self.tau_ref_schedule = None  # unused: the feedforward reads the per-frame reference torques

        # Env gain scales for converting to action space
        self.gain_log_scale = float(getattr(env, 'gain_log_scale', 1.0))
        _glk = getattr(env, 'gain_log_scale_kd', None)
        self.gain_log_scale_kd = self.gain_log_scale if _glk is None else float(_glk)

        # Action scale (alpha) for computing a_dq from feedforward torque
        self.action_scale = env.action_scale_t.clone()  # (1, nu) or (nworld, nu)

        self.act_size = 3 * self.nu

        # Load per-frame reference torques for feedforward
        self._build_ref_tau(env)

        # Precompute gait-cycle phase from reference contact flags.
        self._build_gait_phase(env)
        if self.version == 'v3':
            self._build_event_index(env)

        # Precompute [a_kp, a_kd] for every reference frame, so that a lookup is a single
        # tensor index.
        self._precompute_gain_actions()

    def _build_ref_tau(self, env):
        """Per-frame inverse-dynamics torques of the actuated joints from the reference
        (ref_tau_gpu, None when the reference carries no torques)."""
        ref = env.ref  # the Reference namedtuple
        act_qpa = env.act_qpa
        if hasattr(ref, 'tau') and ref.tau is not None:
            tau = np.nan_to_num(ref.tau[:, act_qpa]).astype(np.float32)
            self.ref_tau_gpu = torch.from_numpy(tau).to(self.dev)
        else:
            self.ref_tau_gpu = None

    @staticmethod
    def _phase_from_hs(hs, n):
        """Phase 0 -> 1 between consecutive heel strikes (frame indices hs, at least two, inside a
        segment of n frames). Before the first and after the last heel strike the phase is
        extrapolated with the first / last cycle length of the segment, anchored at the heel strike."""
        ph = np.zeros(n, dtype=np.float32)
        for i in range(len(hs) - 1):
            a, b = int(hs[i]), int(hs[i + 1])
            ph[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False)
        c0, cl = int(hs[1] - hs[0]), int(hs[-1] - hs[-2])
        f = np.arange(n)
        if c0 > 0:
            ph[:hs[0]] = ((f[:hs[0]] - int(hs[0])) % c0) / c0
        if cl > 0:
            ph[hs[-1]:] = ((f[hs[-1]:] - int(hs[-1])) % cl) / cl
        return ph

    @staticmethod
    def _phase_bank(contact_r, clip_phase):
        """Bank-level index, selected with IM_SCHED_PHASE=bank: heel strikes are detected over the
        whole concatenated reference bank, so a cycle can cross clip and subject boundaries, and
        the frames before the first heel strike of the bank are anchored at frame 0. The default
        is the per-segment index of _build_gait_phase."""
        N = len(contact_r)
        hs = np.where(np.diff(contact_r) == 1)[0] + 1
        if len(hs) < 2:
            return clip_phase.copy()
        ph = np.zeros(N, dtype=np.float32)
        for i in range(len(hs) - 1):
            a, b = int(hs[i]), int(hs[i + 1])
            ph[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False)
        cycle0 = int(hs[1] - hs[0])
        if cycle0 > 0:
            for f in range(int(hs[0])):
                ph[f] = (f % cycle0) / cycle0
        cycle_last = int(hs[-1] - hs[-2])
        if cycle_last > 0:
            for f in range(int(hs[-1]), N):
                ph[f] = ((f - int(hs[-1])) % cycle_last) / cycle_last
        return ph

    def _build_gait_phase(self, env):
        """Per-frame gait-cycle phase from the reference contact flags, segment by segment.

        Right-foot heel strikes (contact 0 -> 1) are detected inside each reference segment
        (env.ref.frames_left == 0 marks a segment end), so a cycle never spans two clips or
        two subjects. Before the first and after the last heel strike of a segment the phase
        is extrapolated with that segment's own cycle length, anchored at the heel strike. A
        segment with one heel strike takes its cycle length from the left-foot heel strike
        (half a cycle away), else from the activity's median cycle in the table. A segment
        with no heel strike keeps the clip phase. IM_SCHED_PHASE=bank selects the bank-level
        index of _phase_bank instead.
        """
        import os
        cflag = env.ref_cflag_gpu.cpu().numpy()  # (N, 2) right, left
        clip_phase = env.ref_phase_gpu.cpu().numpy().astype(np.float32)
        if os.environ.get('IM_SCHED_PHASE', 'segment') == 'bank':
            print('[schedule] gait phase: BANK-level index (IM_SCHED_PHASE=bank)', flush=True)
            self.gait_phase_gpu = torch.from_numpy(
                self._phase_bank(cflag[:, 0].astype(np.int32), clip_phase)).to(self.dev)
            return
        fl = np.asarray(env.ref.frames_left)
        ends = np.flatnonzero(fl == 0) + 1
        if len(ends) == 0 or ends[-1] != len(fl):
            ends = np.r_[ends, len(fl)]
        starts = np.r_[0, ends[:-1]]
        act = (np.asarray(env.ref.activity) if getattr(env.ref, 'activity', None) is not None
               else None)
        dt = float(env.ref.dt)
        gait_phase = clip_phase.copy()
        n_one = n_zero = n_median = 0
        for s, e in zip(starts, ends):
            c_r = cflag[s:e, 0].astype(np.int32)
            hs = np.where(np.diff(c_r) == 1)[0] + 1
            if len(hs) >= 2:
                gait_phase[s:e] = self._phase_from_hs(hs, e - s)
                continue
            if len(hs) == 0:
                n_zero += 1
                continue
            n_one += 1
            T = None
            hs_l = np.where(np.diff(cflag[s:e, 1].astype(np.int32)) == 1)[0] + 1
            d = np.abs(hs_l - hs[0]); d = d[d > 0]
            if len(d):
                T = 2 * int(d.min())                       # contralateral heel strike ≈ half a cycle
            if T is None or not (0.4 <= T * dt <= 2.5):
                name = None
                if act is not None:
                    si = int(self._act_to_sched[int(act[s])].item())
                    name = self.sched_activities[si]
                T_s = self.cycle_T_median.get(name)
                T = int(round(T_s / dt)) if T_s and 0.4 <= T_s <= 2.5 else None
                n_median += 1
            if T:
                f = np.arange(e - s)
                gait_phase[s:e] = (((f - int(hs[0])) % T) / T).astype(np.float32)
        print(f'[schedule] gait phase per segment: {len(starts)} segments, {n_one} with one heel '
              f'strike ({n_median} on the median cycle), {n_zero} without (clip phase)', flush=True)
        self.gait_phase_gpu = torch.from_numpy(gait_phase).to(self.dev)

    def _build_event_index(self, env):
        """v3 tables: per-frame grid sample, mirror flag and flat-row fallback of the event
        activities, from the cycle detectors of event_index.py run on the reference bank."""
        from event_index import index_from_reference, MIRROR
        from reference_np import ACTIVITY_IDS
        ref = env.ref
        dt = float(ref.dt)
        lead = int(round(float(getattr(env, 'gain_tau_act', 0.05)) / dt))
        qpos_act = np.asarray(ref.qpos)[:, env.act_qpa]
        grid, mirror, stats = index_from_reference(
            qpos_act, np.asarray(ref.grf), np.asarray(ref.frames_left),
            np.asarray(ref.activity), dt, rules=self.event_rules, lead=lead)
        act = np.asarray(ref.activity)
        is_event = np.isin(act, [ACTIVITY_IDS[a] for a in self.event_activities])
        self.event_grid_gpu = torch.from_numpy(grid.astype(np.int64)).to(self.dev)
        self.event_mirror_gpu = torch.from_numpy(mirror).to(self.dev)
        self.event_fallback_gpu = torch.from_numpy(is_event & (grid < 0)).to(self.dev)
        self.mirror_idx_gpu = torch.from_numpy(MIRROR).to(self.dev)
        print('[schedule v3] event index (lead %d frames): ' % lead + '; '.join(
            f"{a}: {s['cycles']} cycles in {s['segments']} segments, "
            f"{s['covered'] / max(1, s['frames']):.0%} of frames" for a, s in stats.items()),
            flush=True)

    def _precompute_gain_actions(self):
        """Precompute the gain ratios and [a_kp, a_kd] for every reference frame."""
        N = len(self.gait_phase_gpu)
        grid_idx = (self.gait_phase_gpu * 100.0).clamp(0, 100).long()

        if self.ref_act_gpu is not None:
            act_ids = self.ref_act_gpu[:N]
            sched_idx = self._act_to_sched[act_ids]
        else:
            sched_idx = torch.zeros(N, dtype=torch.long, device=self.dev)

        kp_ratio = self.all_kp_norm[sched_idx, grid_idx]
        kd_ratio = self.all_kd_norm[sched_idx, grid_idx]
        if self.version == 'v3':
            in_cycle = self.event_grid_gpu >= 0
            g = self.event_grid_gpu.clamp(min=0)
            kp_ev = self.all_kp_norm[sched_idx, g]
            kd_ev = self.all_kd_norm[sched_idx, g]
            m = self.event_mirror_gpu[:, None]
            kp_ev = torch.where(m, kp_ev[:, self.mirror_idx_gpu], kp_ev)
            kd_ev = torch.where(m, kd_ev[:, self.mirror_idx_gpu], kd_ev)
            kp_ratio = torch.where(in_cycle[:, None], kp_ev, kp_ratio)
            kd_ratio = torch.where(in_cycle[:, None], kd_ev, kd_ratio)
            fb = self.event_fallback_gpu[:, None]
            kp_ratio = torch.where(fb, self.flat_kp_norm[sched_idx], kp_ratio)
            kd_ratio = torch.where(fb, self.flat_kd_norm[sched_idx], kd_ratio)
        self.kp_ratio_gpu = kp_ratio                                   # (N, nu)
        a_kp = torch.log(kp_ratio.clamp(min=1e-6)) / self.gain_log_scale
        a_kd = torch.log(kd_ratio.clamp(min=1e-6)) / self.gain_log_scale_kd
        self.gain_actions_gpu = torch.cat([a_kp, a_kd], dim=1)  # (N, 2*nu)

    def gains_base(self, frames):
        """Table only: precomputed [a_kp, a_kd] for the given frame indices."""
        return self.gain_actions_gpu[frames]  # (nworld, 2*nu)

    def leg_means(self, g):
        """(N, 2*nu) gain actions -> (N, 2*B) per-block means [kp block 0..B-1, kd block 0..B-1].
        With the default blocks: [kp R leg, kp L leg, kp lumbar, kd R leg, kd L leg, kd lumbar]."""
        out = []
        for blk in (g[:, :self.nu], g[:, self.nu:]):
            for b in range(self.n_reflex_blocks):
                out.append(blk[:, self._leg_of_joint == b].mean(1))
        return torch.stack(out, 1)

    def apply_reflex(self, g, h):
        """Imitation-mode reflex: shift every joint of a block so that the block mean equals the
        reflex output h (N, 2*B). The table keeps the within-block shape and timing, the reflex
        sets the block level. The result is clamped to the action range."""
        delta = h - self.leg_means(g)                                  # (N, 2*B)
        idx = torch.cat([self._leg_of_joint, self._leg_of_joint + self.n_reflex_blocks])  # (2*nu,)
        return (g + delta[:, idx]).clamp(-1.0, 1.0)

    def apply_reflex_residual(self, g, h):
        """RL-mode reflex: add the block-level offsets h (N, 2*B, action units, already bounded)
        to every joint of the block. The table keeps its shape, timing and level, and h = 0
        leaves it unchanged. The sum is not clamped (the environment does not clamp gain
        actions), so h can be recovered exactly from the composed gains."""
        idx = torch.cat([self._leg_of_joint, self._leg_of_joint + self.n_reflex_blocks])  # (2*nu,)
        return g + h[:, idx]

    def reflex_from_aux(self, aux):
        """Reflex vector (N, 2*B) encoded by an aux-head output, by mode (deterministic)."""
        o = self.gain_reflex_aux_offset
        raw = aux[:, o:o + self.gain_reflex_n]
        return self.gain_reflex_bound * torch.tanh(raw) if self.gain_reflex_mode == 'rl' else torch.tanh(raw)

    def compose(self, g, h):
        """Table gains g combined with the reflex h according to the table's mode."""
        return self.apply_reflex_residual(g, h) if self.gain_reflex_mode == 'rl' else self.apply_reflex(g, h)

    def gains_at(self, frames):
        """[a_kp, a_kd] for the given frame indices. With a declared gain reflex, the reflex
        scalars come from the aux output that BalancePolicy.forward left in REFLEX_SLOT."""
        g = self.gain_actions_gpu[frames]  # (nworld, 2*nu)
        if self.gain_reflex_n:
            aux = REFLEX_SLOT.get('aux')
            if aux is None or aux.shape[0] != g.shape[0]:
                raise RuntimeError('gain reflex declared by the table but no aux output in REFLEX_SLOT')
            g = self.compose(g, self.reflex_from_aux(aux))
        return g

    def __call__(self, obs):
        """Returns (mean_action, None), the signature of the trained policy."""
        nworld = obs.shape[0]

        # Per-frame precomputed table lookup (activity row, phase / event sample, mirror)
        frames = self.env._frames
        kp_ratio = self.kp_ratio_gpu[frames]                  # (nworld, 15)
        a_gains = self.gains_base(frames)                     # (nworld, 2*nu), table only
        a_kp, a_kd = a_gains[:, :self.nu], a_gains[:, self.nu:]

        # Feedforward from the reference torques, gated by sim contact
        if self.ref_tau_gpu is not None:
            frame_next = self.env._frames + 1
            frame_next = frame_next.clamp(max=len(self.ref_tau_gpu) - 1)
            tau_ff = self.ref_tau_gpu[frame_next]  # (nworld, nu) Nm

            # The full feedforward is applied only while the simulated contact state matches
            # the reference. On a mismatch (e.g. the foot is airborne while the reference is in
            # stance) the reference torques do not apply and are scaled to 30 %.
            import warp as wp
            F_sim, _ = self.env._foot_force_cop()  # (nworld, 2, 3)
            fz_sim = F_sim[:, :, 2] / self.env.bw_w[:, None]  # (nworld, 2) vertical BW
            sim_contact = (fz_sim > 0.05)  # (nworld, 2) R, L
            ref_contact = self.env.ref_cflag_gpu[self.env._frames] > 0.5  # (nworld, 2)
            # Per-joint contact gate: use the foot that drives each joint
            # R joints (0-5): right foot, L joints (6-11): left foot, lumbar (12-14): mean
            gate = torch.ones(nworld, self.nu, device=self.dev)
            match_r = (sim_contact[:, 0] == ref_contact[:, 0]).float()
            match_l = (sim_contact[:, 1] == ref_contact[:, 1]).float()
            gate[:, :6] *= (0.3 + 0.7 * match_r.unsqueeze(1))
            gate[:, 6:12] *= (0.3 + 0.7 * match_l.unsqueeze(1))
            gate[:, 12:] *= (0.3 + 0.7 * ((match_r + match_l) / 2).unsqueeze(1))

            kp_nom = self.env.kp_t
            if kp_nom.dim() == 1:
                kp_nom = kp_nom.unsqueeze(0)
            kp_approx = kp_nom * kp_ratio
            alpha = self.action_scale
            if alpha.dim() == 1:
                alpha = alpha.unsqueeze(0)
            denom = (kp_approx * alpha).clamp(min=1.0)
            a_dq = (tau_ff * gate) / denom
        else:
            a_dq = torch.zeros(nworld, self.nu, device=self.dev)

        # Balance feedback: ankle strategy (pelvis tilt → ankle/hip correction)
        if self.balance_gain > 0:
            import warp as wp
            qpos = wp.to_torch(self.env.wd.qpos)  # (nworld, nq)
            qvel = wp.to_torch(self.env.wd.qvel)  # (nworld, nv)
            # Pelvis quaternion: qpos[:, 3:7] = [w, x, y, z]
            # Pelvis pitch (sagittal tilt) ≈ 2 * qx for small angles
            quat_sim = qpos[:, 3:7]
            # Reference pelvis quat at current frame
            ref_qpos = self.env.ref_qpos_gpu[self.env._frames]  # (nworld, nq)
            quat_ref = ref_qpos[:, 3:7]
            # Pitch error: 2*(qx_sim - qx_ref) ≈ tilt error in radians
            pitch_err = 2.0 * (quat_sim[:, 1] - quat_ref[:, 1])  # (nworld,)
            # Pitch velocity error (from qvel): angular vel around x
            pitch_vel = qvel[:, 3]  # (nworld,) base angular vel x
            ref_qvel = self.env.ref_qvel_gpu[self.env._frames]
            pitch_vel_ref = ref_qvel[:, 3]
            pitch_vel_err = pitch_vel - pitch_vel_ref
            # Apply correction to ankle (idx 4, 10) and hip flexion (idx 0, 6)
            correction = self.balance_gain * pitch_err + self.balance_damp * pitch_vel_err
            for ji in [4, 10]:  # ankle_angle_r, ankle_angle_l
                a_dq[:, ji] += correction / alpha[0, ji].clamp(min=0.01)
            for ji in [0, 6]:   # hip_flexion_r, hip_flexion_l
                a_dq[:, ji] -= 0.5 * correction / alpha[0, ji].clamp(min=0.01)

        a_dq = a_dq.clamp(-3.0, 3.0)

        action = torch.cat([a_kp, a_kd, a_dq], dim=1)
        return action, None


class ZeroPolicy:
    """Nominal gains and zero setpoint offset. Equivalent to validate.py --zero-policy."""

    def __init__(self, act_size, device='cuda'):
        self.act_size = int(act_size)
        self.dev = torch.device(device)

    def __call__(self, obs):
        return torch.zeros(obs.shape[0], self.act_size, device=self.dev), None
