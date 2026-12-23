"""
WarpMimicEnv: batched motion-imitation environment on MuJoCo Warp, with PyTorch tensors in and out.

All nworld environments live in one MuJoCo Warp data object. The simulation state is accessed through zero-copy
wp.to_torch() views; observations, control laws, rewards and resets are plain PyTorch on the GPU. The environment is
built by rl/train.py for training and by rl/validation/validate.py for scoring, and it is the base class of the
controller variants in baselines/action_variants/ and of the PHC and SimPoE ports in baselines/phc/.

Interface used by the PPO in ppo.py:
    env.reset()            → obs (nworld, observation_size)
    env.step(action)       → obs, reward, done, info   (GPU tensors; info is a dict of tensors)
    env.observation_size, env.action_size, env.nworld

Action spaces (env.actuation in the config):
    impedance   ImpedanceMimic: per-joint log-residuals of the gains kp and kd plus a setpoint offset (3·nu values)
    pd_fixed    Fixed-PD: per-joint setpoint offset around the reference pose, constant gains (nu values)
    torque      Torque: per-joint torques (nu values)
    muscle      Muscle: excitations of the tendon-driven muscles plus the torques of the three lumbar motors

Conventions:
    - The world is z-up. qpos follows the OpenSim model: qpos[0:3] = pelvis tx, ty, tz (ty is the height),
      qpos[3:6] = pelvis tilt, list, rotation, then the joint angles.
    - ref.grf is [forward, vertical, right] × (right foot, left foot), in body weights (BW).
    - The policy acts at the reference frame rate (ctrl_dt = ref.dt). Each control step runs n_substeps physics
      steps, and the PD law is explicit: it is re-evaluated with the current state at every substep.
    - A reference concatenates clips; ref.frames_left is the number of frames to the end of the clip. Episodes
      start at random reference frames (reference state initialization, RSI) and end on a fall or at the clip end.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp

# MuJoCo body ids of the (calcaneus, toes) bodies of the right and left foot.
FOOT_BODY_IDS = {'r': (6, 7), 'l': (12, 13)}
_CALCN_R, _TOES_R = FOOT_BODY_IDS['r']
_CALCN_L, _TOES_L = FOOT_BODY_IDS['l']
# Muscle action space: the joints behind the per-joint arrays when the actuators are muscles. These are the 15
# actuated joints of the other action spaces, in their actuator order.
MUSCLE_JOINT_NAMES = ('hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'knee_angle_r', 'ankle_angle_r', 'subtalar_angle_r',
                      'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l', 'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l',
                      'lumbar_extension', 'lumbar_bending', 'lumbar_rotation')
# Options and reward terms that act on PD gains, setpoints or joint torques; they are rejected with actuation: muscle.
_MUSCLE_UNSUPPORTED_KEYS = ('calibrate_action_scale', 'scheduled_gains', 'grf_gate_kp', 'grf_gate_dq', 'damp_ref_vel',
                            'anthro_scale', 'torque_scale_prior', 'ff_tau_scale', 'phase_action')
_MUSCLE_UNSUPPORTED_REWARDS = ('gain_prior', 'gain_smooth', 'kd_floor', 'sat_clip', 'swing_dq', 'swing_effort')
_GRF_FZ_COLS = [1, 4]   # columns of ref.grf holding the vertical force of the right and left foot (BW)


def _per_joint(spec, names):
    """Expand a per-joint spec into a (len(names),) float32 array.

    spec is a scalar (the same value for every joint) or a {name prefix: value} mapping (or a list of such pairs).
    Every joint name must start with exactly one of the prefixes."""
    if isinstance(spec, (int, float)):
        return np.full(len(names), float(spec), dtype=np.float32)
    spec = spec.items() if isinstance(spec, dict) else spec
    out = []
    for nm in names:
        hits = [v for p, v in spec if nm.startswith(p)]
        if len(hits) != 1:
            raise ValueError(f'joint {nm!r} matches {len(hits)} gain entries in spec')
        out.append(float(hits[0]))
    return np.array(out, dtype=np.float32)


class WarpMimicEnv:
    """
    Batched motion-imitation environment backed by MuJoCo Warp.

    All nworld environments share one mjwarp Data object. The PyTorch tensors returned by wp.to_torch() are zero-copy
    GPU views of it, so writing to them writes the simulation state.
    """

    def __init__(self, mj_model, ref, bw: float, cfg: dict, nworld: int,
                 device: str = 'cuda', nconmax: int = 32, njmax: int = 200,
                 subject_models=None, subject_bws=None,
                 subject_frame_offsets=None, gain_ref_model=None):
        """
        Single subject (default): mj_model is the subject's fitted model, ref that subject's Reference
        (reference_np) and bw the body weight (N).

        Multi-subject (all three subject_* arguments given): one environment simulates every subject with per-world
        model parameters. mj_model is the first subject's model (the source of the fields shared by all worlds), ref
        the merged Reference from reference_np.merge_references, and
          subject_models:        list of per-subject fitted mujoco.MjModel
          subject_bws:           per-subject body weight (N), same order
          subject_frame_offsets: (S+1,) frame range of each subject in the merged reference
        Worlds are split into contiguous per-subject blocks. Start frames are always drawn inside the world's own
        subject range, so each world simulates the subject whose model parameters it carries.

        cfg is the env section of the run config. Every option below is read from it with a default, and the
        optional mechanisms default to off; rl/configs/impedancemimic_seen.yaml shows the ones that the released
        method enables. nconmax and njmax size the Warp contact and constraint buffers. gain_ref_model is only read
        when the config has no inertia_ref (see the inertia-scaled gains below).
        """
        import mujoco
        import mujoco_warp as mjwarp
        self._mjwarp = mjwarp

        self.nworld = nworld
        self.device = torch.device(device)
        self._train_frac = 0.0    # training progress in [0, 1], set by ppo.py through set_training_progress()
        self.ref    = ref
        self.cfg    = cfg

        self._multi = subject_models is not None and len(subject_models) > 1
        if self._multi:
            S = len(subject_models)
            counts = np.full(S, nworld // S, dtype=np.int64)
            counts[:nworld % S] += 1
            self._world_subj = torch.repeat_interleave(
                torch.arange(S, device=self.device),
                torch.tensor(counts, device=self.device))          # (nworld,)
            self.bw_w = torch.tensor(
                np.asarray(subject_bws, dtype=np.float32),
                device=self.device)[self._world_subj]              # (nworld,)
            self._frame_off = torch.tensor(
                np.asarray(subject_frame_offsets, dtype=np.int64),
                device=self.device)                                # (S+1,)
        else:
            self._world_subj = torch.zeros(nworld, dtype=torch.long,
                                           device=self.device)
            self.bw_w = torch.full((nworld,), float(bw), device=self.device)
            self._frame_off = torch.tensor([0, ref.n_frames],
                                           dtype=torch.long, device=self.device)

        self.nq = mj_model.nq
        self.nv = mj_model.nv
        self.nu = mj_model.nu

        # Muscle action space (actuation: muscle). The model carries n_muscle tendon-driven <muscle> actuators
        # followed by the 3 lumbar motors, so actuator_trnid holds tendon ids for the muscles and cannot index joints.
        # The per-joint arrays (nominal gains, control limits, inertia anchor, foot side, pose and torque metrics)
        # are built from the 15 joint names of the other action spaces instead. Per-actuator quantities keep
        # self.nu (= n_muscle + 3); self.nj is the number of per-joint entries.
        self._muscle = str(cfg.get('actuation', 'pd_fixed')) == 'muscle'
        if self._muscle:
            _trn = np.asarray(mj_model.actuator_trntype)
            self.n_muscle = int((_trn == mujoco.mjtTrn.mjTRN_TENDON).sum())
            if not (self.n_muscle > 0 and mj_model.na == self.n_muscle
                    and (_trn[:self.n_muscle] == mujoco.mjtTrn.mjTRN_TENDON).all()):
                raise ValueError('actuation: muscle needs a muscle model (tendon actuators first, then the lumbar motors)')
            _jids = np.array([mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in MUSCLE_JOINT_NAMES])
            if (_jids < 0).any():
                raise KeyError(f'muscle model: joints missing {[n for n, j in zip(MUSCLE_JOINT_NAMES, _jids) if j < 0]}')
            self.act_qpa = mj_model.jnt_qposadr[_jids].copy()
            self.act_vla = mj_model.jnt_dofadr[_jids].copy()
            act_names = list(MUSCLE_JOINT_NAMES)
            _lumbar = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, int(mj_model.actuator_trnid[i, 0]))
                       for i in range(self.n_muscle, self.nu)]
            if _lumbar != act_names[-3:]:
                raise ValueError(f'muscle model: expected the 3 lumbar motors after the muscles, got {_lumbar}')
            _bad = [k for k in _MUSCLE_UNSUPPORTED_KEYS if cfg.get(k, 0)]
            _bad += [k for k in (cfg.get('rewards') or {}) if k in _MUSCLE_UNSUPPORTED_REWARDS]
            if _bad:
                raise ValueError(f'actuation: muscle does not support {_bad}')
        else:
            # qpos and dof address of the joint each actuator drives
            self.act_qpa = mj_model.jnt_qposadr[mj_model.actuator_trnid[:, 0]].copy()
            self.act_vla = mj_model.jnt_dofadr[mj_model.actuator_trnid[:, 0]].copy()
            act_names = [
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT,
                                  int(mj_model.actuator_trnid[i, 0]))
                for i in range(self.nu)
            ]
        self.nj = len(act_names)
        # qpos entries of the proprio observation: pelvis height (index 1) and all angles (3..nq-1). The horizontal
        # pelvis position (tx = 0, tz = 2) is dropped.
        self._proprio_idx = np.array([1] + list(range(3, self.nq)))

        kp_np = _per_joint(cfg.get('kp', {}), act_names)
        kd_np = _per_joint(cfg.get('kd', {}), act_names)
        cl_np = _per_joint(cfg.get('ctrl_limit', {}), act_names)

        # Inertia-scaled nominal gains (inertia_scale_gains): kp_0,j and kd_0,j are both proportional to M_jj, the
        # joint-space inertia of joint j (diagonal of the mass matrix at qpos0). With explicit PD re-evaluated at
        # every substep of length h, the discrete-time stability margins h²·kp/M_jj and h·kd/M_jj are the same for
        # every subject only when both gains scale linearly with M_jj. Scaling kd with √M_jj would move light-limbed
        # subjects toward the damping bound kd < 2·M_jj/h. Child-body inertia sums are not used, because the MuJoCo
        # compiler's boundinertia floor clamps the talus inertia of light subjects.
        # The nominal gains of the config are defined at a reference body's M_jj, the constant cfg['inertia_ref']
        # (rl/configs/_base.yaml, generated by rl/gen_inertia_ref.py). The effective gains kp·M_jj(s)/inertia_ref
        # are then identical at training and evaluation time for any subject, and no reference subject is needed.
        # Without inertia_ref in the config, the anchor is gain_ref_model if given, else the first subject.
        from model_utils import dof_inertia
        _sim_dt_g = float(mj_model.opt.timestep)
        _models_g = subject_models if self._multi else [mj_model]
        _I_subj   = np.stack([dof_inertia(_m, self.act_vla)
                              for _m in _models_g])                    # (S, nu)
        if bool(cfg.get('inertia_scale_gains', False)):
            if cfg.get('inertia_ref') is not None:
                _I_ref, _src = _per_joint(cfg['inertia_ref'], act_names), 'inertia_ref (config constant)'
            elif gain_ref_model is not None:
                _I_ref, _src = dof_inertia(gain_ref_model, self.act_vla), 'gain_ref_model (legacy)'
            else:
                _I_ref, _src = _I_subj[0], 'subjects[0] (legacy)'
            print(f'[inertia_scale_gains] anchor: {_src}', flush=True)
            _scale_k = _I_subj / _I_ref[None, :]                       # (S, nu)
            if self._multi:
                _ws_np_g = self._world_subj.cpu().numpy()
                kp_np = kp_np[None, :] * _scale_k[_ws_np_g]            # (nworld, nu)
                kd_np = kd_np[None, :] * _scale_k[_ws_np_g]
            else:
                kp_np = kp_np * _scale_k[0]
                kd_np = kd_np * _scale_k[0]
            for _i in range(len(_models_g)):
                _pairs = ', '.join(f'{n}:{v:.3f}'
                                   for n, v in zip(act_names, _scale_k[_i]))
                print(f'[inertia_scale_gains] subj{_i}: {_pairs}', flush=True)

        dev = self.device
        self.kp_t          = torch.from_numpy(kp_np).to(dev)
        self.kd_t          = torch.from_numpy(kd_np).to(dev)
        self.ctrl_limit_t  = torch.from_numpy(cl_np).to(dev)
        if self._muscle:
            # Control limits of the 3 lumbar motors (the last per-joint entries) and the knee couplings: the knee
            # model drives slave dofs through polynomial joint-equality constraints. Each entry is (slave dof
            # address, knee index in the per-joint list, knee qpos address, polynomial coefficients); joint_torque()
            # uses them to fold the muscle forces on the slave dofs into the knee torque.
            self._lumbar_cl_t = self.ctrl_limit_t[-3:].clone()
            self._mus_couple = []
            _qa2k = {int(a): k for k, a in enumerate(self.act_qpa)}
            for _e in range(mj_model.neq):
                if mj_model.eq_type[_e] != mujoco.mjtEq.mjEQ_JOINT or mj_model.eq_obj2id[_e] < 0:
                    continue
                _j1, _j2 = int(mj_model.eq_obj1id[_e]), int(mj_model.eq_obj2id[_e])
                if int(mj_model.jnt_qposadr[_j2]) in _qa2k:
                    self._mus_couple.append((int(mj_model.jnt_dofadr[_j1]), _qa2k[int(mj_model.jnt_qposadr[_j2])],
                                             int(mj_model.jnt_qposadr[_j2]),
                                             np.array(mj_model.eq_data[_e, :5], dtype=np.float32)))
            self._mus_qpos0 = torch.from_numpy(np.asarray(mj_model.qpos0, dtype=np.float32)).to(dev)
            print(f'[muscle] {self.n_muscle} muscles + {self.nu - self.n_muscle} lumbar motors; per-joint arrays over '
                  f'{self.nj} joints; {len(self._mus_couple)} coupled slave dofs folded into their knee', flush=True)
        self.act_qpa_t     = torch.tensor(self.act_qpa, dtype=torch.long, device=dev)
        self.act_vla_t     = torch.tensor(self.act_vla, dtype=torch.long, device=dev)
        self.proprio_idx_t = torch.tensor(self._proprio_idx, dtype=torch.long, device=dev)
        self._grf_cols_t   = torch.tensor(_GRF_FZ_COLS, dtype=torch.long, device=dev)

        # GRF-gated nominal gains (grf_gate_kp): per leg, σ = sigmoid(grf_kp_alpha·Fz/BW + grf_kp_beta) scales kp_0
        # and √σ scales kd_0, which lowers the gains of the unloaded (swing) leg. The stabilising effect comes
        # through kd: the nominal kd exceeds the discrete bound kd < 2·M_jj/h at distal joints, and the gate brings
        # the swing kd under it.
        # grf_gate_source: 'ref' reads the reference GRF of the current frame (default); 'sim' reads the simulated
        # foot force of the previous step, which needs no reference GRF at inference.
        self.grf_gate_kp     = bool(cfg.get('grf_gate_kp', False))
        self.grf_kp_alpha    = float(cfg.get('grf_kp_alpha', 8.0))
        self.grf_kp_beta     = float(cfg.get('grf_kp_beta', -4.0))
        self.grf_gate_source = str(cfg.get('grf_gate_source', 'ref'))
        # Setpoint-offset gate (grf_gate_dq): the same per-leg sigmoid, with its own alpha and beta, multiplies the
        # setpoint offset, so the offset is suppressed in swing (σ(−3) ≈ 0.047 on an unloaded leg) and the swing
        # torques do not saturate. The gains are not affected.
        self.grf_gate_dq  = bool(cfg.get('grf_gate_dq', False))
        self.grf_dq_alpha = float(cfg.get('grf_dq_alpha', 8.0))
        self.grf_dq_beta  = float(cfg.get('grf_dq_beta', -3.0))
        # Foot side of each joint: +1 right, −1 left, 0 axial (lumbar). Joint names end in _r / _l
        # ('ankle_angle_r'), the same test as for the per-leg reward masks.
        _jft_np = np.array(
            [1.0 if nm.endswith('_r') else (-1.0 if nm.endswith('_l') else 0.0)
             for nm in act_names], dtype=np.float32)
        self._jft = torch.from_numpy(_jft_np).to(dev)  # (nu,)

        # Hard gain caps (gain_hard_cap) at the discrete-time stability bounds of semi-implicit Euler with explicit
        # PD re-evaluated at every substep of length h (Jury conditions): kd < 2·M_jj/h and
        # kp < 4·M_jj/h² − 2·kd/h. The kd bound is the binding one at the nominal gains (ankle: kd_0 = 30 against
        # 2·M_jj/h ≈ 14–23 N·m·s/rad); beyond it the joint velocity flips sign at every substep with growing
        # amplitude. gain_cap_margin leaves headroom below the exact bounds. When no gate lowers the swing gains,
        # the kd cap is already active at the nominal gains of the distal joints, which is intended.
        if bool(cfg.get('gain_hard_cap', False)):
            _margin = float(cfg.get('gain_cap_margin', 0.9))
            _M_w = _I_subj[self._world_subj.cpu().numpy()]     # (nworld, nu)
            self.kd_crit_t = torch.from_numpy(
                (_margin * 2.0 * _M_w / _sim_dt_g).astype(np.float32)).to(dev)
            self._kp_cap_4mh2 = torch.from_numpy(
                (4.0 * _M_w / _sim_dt_g ** 2).astype(np.float32)).to(dev)
            self._kp_cap_margin = _margin
            self._kp_cap_2oh = 2.0 / _sim_dt_g
            _kd_eff = kd_np if kd_np.ndim == 2 else kd_np[None, :]
            _r = (_kd_eff * _sim_dt_g / (2.0 * _M_w)).max(axis=0)
            _pairs = ', '.join(f'{n}:{v:.2f}' for n, v in zip(act_names, _r))
            print(f'[gain_hard_cap] margin={_margin} worst kd/kd_crit: {_pairs}',
                  flush=True)
        else:
            self.kd_crit_t = None

        # Load-scheduled nominal gains and body-scale observation (both off by default).
        # scheduled_gains: per-leg nominal gains blended in log space by the measured load,
        #   log k_0 = (1 − σ)·log k_swing + σ·log k_stance,
        #   σ = sigmoid(grf_kp_alpha·Fz_sim/BW + grf_kp_beta), with Fz_sim the simulated foot force of the previous
        #   step (no reference GRF, so no force plates are needed at inference).
        #   k_swing  = the inertia-scaled nominal gains with kd held under the discrete bound:
        #              min(kd_0, swing_kd_margin·2·M_jj/h).
        #   k_stance = the same nominal gains, except for stance_mgh_joints, whose kp is the gravitational
        #              stiffness stance_mgh_scale·m·g·h_CoM of the supported body.
        #   The learned log-residuals apply on top of these nominal gains as usual.
        # anthro_scale: appends [m/m_ref, h_CoM/h_ref, M_jj/M_ref per joint] to the 'anthro' observation (body-mass
        #   fractions), so the policy sees the body scale. The reference values come from anthro_ref.
        self.scheduled_gains = bool(cfg.get('scheduled_gains', False))
        self.anthro_scale    = bool(cfg.get('anthro_scale', False))
        # Capture-point perturbed resets (cp_rsi_scale > 0): training resets add a horizontal root velocity such that
        # the extrapolated centre of mass (XCoM = x + v/ω0, ω0 = sqrt(g/h_CoM)) lands uniformly in a disc of radius
        # cp_rsi_scale·cp_rsi_bos (m) around the reference XCoM, plus Gaussian angular velocity of standard
        # deviation cp_rsi_ang (rad/s) on the pelvis rotations. The velocity scales with the body through ω0
        # (per-world h_CoM below). 0 (default) = off, no random draw. reset() and reset_to() stay exact.
        self.cp_rsi_scale = float(cfg.get('cp_rsi_scale', 0.0))
        self.cp_rsi_bos   = float(cfg.get('cp_rsi_bos', 0.08))
        self.cp_rsi_ang   = float(cfg.get('cp_rsi_ang', 0.0))
        if self.scheduled_gains or self.anthro_scale or self.cp_rsi_scale > 0.0:
            from model_utils import com_height
            _ws_pp     = self._world_subj.cpu().numpy()                       # (nworld,)
            _h_subj    = np.array([com_height(_m) for _m in _models_g],
                                  dtype=np.float32)                            # (S,)
            _mass_subj = (np.asarray(subject_bws, dtype=np.float32) if self._multi
                          else np.array([bw], dtype=np.float32)) / 9.81        # (S,) kg
            _h_w, _mass_w = _h_subj[_ws_pp], _mass_subj[_ws_pp]                # (nworld,)
            _I_ref_pp  = (_per_joint(cfg['inertia_ref'], act_names)
                          if cfg.get('inertia_ref') is not None else _I_subj[0])
            _ratio_w   = (_I_subj / _I_ref_pp[None, :])[_ws_pp]                # (nworld, nu)
            _aref      = dict(cfg.get('anthro_ref') or {})
            _m_ref     = float(_aref.get('mass', 98.0))     # reference body: mass (kg)
            _h_ref     = float(_aref.get('h_com', 1.0302))  # and CoM height at qpos0 (m)
            for _i in range(min(3, len(_models_g))):
                print(f'[anthro] subj{_i}: mass={_mass_subj[_i]:.1f} kg  '
                      f'h_com={_h_subj[_i]:.3f} m  m*g*h={9.81 * _mass_subj[_i] * _h_subj[_i]:.0f}',
                      flush=True)
        if self.scheduled_gains:
            _kp_w = np.array(kp_np if kp_np.ndim == 2
                             else np.broadcast_to(kp_np, (nworld, self.nu)), dtype=np.float32)
            _kd_w = np.array(kd_np if kd_np.ndim == 2
                             else np.broadcast_to(kd_np, (nworld, self.nu)), dtype=np.float32)
            _M_w_pp    = _I_subj[_ws_pp]                                       # (nworld, nu)
            _margin_sw = float(cfg.get('swing_kd_margin', 0.9))
            kp_sw = _kp_w.copy()
            kd_sw = np.minimum(_kd_w, _margin_sw * 2.0 * _M_w_pp / _sim_dt_g)
            kp_st = _kp_w.copy()
            kd_st = _kd_w.copy()
            _mgh_pref  = [str(p) for p in (cfg.get('stance_mgh_joints') or ['ankle'])]
            _mgh_scale = float(cfg.get('stance_mgh_scale', 1.0))
            _mgh_w     = (_mgh_scale * _mass_w * 9.81 * _h_w).astype(np.float32)  # (nworld,)
            _mgh_mask  = np.array([any(nm.startswith(p) for p in _mgh_pref)
                                   for nm in act_names])
            assert _mgh_mask.any(), f'stance_mgh_joints {_mgh_pref} match no actuator'
            kp_st[:, _mgh_mask] = _mgh_w[:, None]
            self._log_kp_sw = torch.from_numpy(np.log(kp_sw)).to(dev)
            self._log_kd_sw = torch.from_numpy(np.log(kd_sw)).to(dev)
            self._log_kp_st = torch.from_numpy(np.log(kp_st)).to(dev)
            self._log_kd_st = torch.from_numpy(np.log(kd_st)).to(dev)
            _ja = int(np.flatnonzero(_mgh_mask)[0])
            for _i in range(min(3, len(_models_g))):
                _w0 = int(np.flatnonzero(_ws_pp == _i)[0])
                print(f'[scheduled_gains] subj{_i} {act_names[_ja]}: kp swing/stance '
                      f'{kp_sw[_w0, _ja]:.0f}/{kp_st[_w0, _ja]:.0f}  kd swing/stance '
                      f'{kd_sw[_w0, _ja]:.1f}/{kd_st[_w0, _ja]:.1f}  '
                      f'(bound 2M/h={2.0 * _M_w_pp[_w0, _ja] / _sim_dt_g:.1f})', flush=True)
        if self.anthro_scale:
            _as = np.concatenate([(_mass_w / _m_ref)[:, None], (_h_w / _h_ref)[:, None],
                                  _ratio_w], axis=1).astype(np.float32)
            self._anthro_scale_w = torch.from_numpy(_as).to(dev)               # (nworld, 2+nu)
        if self.cp_rsi_scale > 0.0:
            # The root dofs are read from the model: the pelvis slides whose axis is not the gravity axis carry the
            # horizontal velocity, and the pelvis hinges carry the angular noise. All subject models share the
            # joint layout.
            import mujoco
            _up   = int(np.argmax(np.abs(np.asarray(mj_model.opt.gravity))))
            _root = [j for j in range(min(6, mj_model.njnt))
                     if mj_model.jnt_bodyid[j] == mj_model.jnt_bodyid[0]]
            _hor  = [int(mj_model.jnt_dofadr[j]) for j in _root
                     if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
                     and int(np.argmax(np.abs(mj_model.jnt_axis[j]))) != _up]
            assert len(_hor) == 2, f'cp_rsi: expected 2 horizontal root slides, got {_hor}'
            self._cp_rsi_dof = _hor
            self._cp_rsi_rot = [int(mj_model.jnt_dofadr[j]) for j in _root
                                if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
            _omega0 = np.sqrt(9.81 / _h_w)                                     # (nworld,)
            self._cp_rsi_v = torch.from_numpy(
                (self.cp_rsi_scale * self.cp_rsi_bos * _omega0).astype(np.float32)).to(dev)
            print(f'[cp_rsi] horizontal root dofs {_hor} (up axis {_up}), hinge dofs '
                  f'{self._cp_rsi_rot}; |Δv| ≤ {self.cp_rsi_scale}·{self.cp_rsi_bos} m·ω0 = '
                  f'{float(self._cp_rsi_v.min()):.2f}–{float(self._cp_rsi_v.max()):.2f} m/s '
                  f'(ω0 {_omega0.min():.2f}–{_omega0.max():.2f} rad/s); ang σ {self.cp_rsi_ang} rad/s',
                  flush=True)

        # Action scale α_j (rad of setpoint offset per unit action): a scalar (action_scale) or a per-joint dict
        # (action_scale_per_joint: {hip: 0.3, ankle: 0.6, ...}).
        _as_pj = cfg.get('action_scale_per_joint', None)
        if _as_pj is not None:
            _as_np = _per_joint(_as_pj, act_names)
        else:
            _as_np = np.full(self.nu, float(cfg.get('action_scale', 0.5)), dtype=np.float32)
        # Per-subject action-scale calibration (calibrate_action_scale): overrides the two options above with
        # α_j = standard deviation of the subject's reference joint angle, normalised so that the mean over the
        # joints equals action_scale_target_mean. The result is (nworld, nu): each world uses the scale of its own
        # subject and the policy acts in a normalised space, the same principle as inertia_scale_gains.
        if bool(cfg.get('calibrate_action_scale', False)):
            _target = float(cfg.get('action_scale_target_mean', 0.35))
            _off = (np.asarray(subject_frame_offsets, dtype=np.int64)
                    if subject_frame_offsets is not None
                    else np.array([0, ref.n_frames], dtype=np.int64))
            S = len(_off) - 1
            _alpha_subj = np.empty((S, self.nu), dtype=np.float32)
            for i in range(S):
                _q = np.array(ref.qpos[_off[i]:_off[i+1], self.act_qpa], dtype=np.float32)
                _s = _q.std(axis=0).clip(min=1e-6)   # (nu,), floored for locked joints
                _alpha_subj[i] = _s / _s.mean() * _target
            _ws_np = self._world_subj.cpu().numpy()   # (nworld,)
            _as_np = _alpha_subj[_ws_np]              # (nworld, nu)
            # Per-subject scales as {joint: value} dicts. train.py stores them in the run manifest, so that the
            # evaluation on held-out clips reuses the training calibration instead of recalibrating on those clips.
            self.alpha_by_subject = [
                {n: float(v) for n, v in zip(act_names, _alpha_subj[i])}
                for i in range(S)]
            # Log the calibrated scales of every subject.
            for i in range(S):
                _pairs = ', '.join(f'{n}:{v:.3f}' for n, v in zip(act_names, _alpha_subj[i]))
                print(f'[calibrate_action_scale] subj{i}: {_pairs}', flush=True)
        self.action_scale_t = torch.from_numpy(_as_np).to(dev)   # (nu,) or (nworld, nu)
        self.fall_height  = float(cfg.get('fall_height', 0.4))
        # Early termination on tracking error (as in DeepMimic and PHC): states far from the reference end the
        # episode instead of collecting reward. Counted as a fall (no value bootstrap). 0 = off. The scoring in
        # evaluate.py passes et_root_m=0.
        self.et_pose = float(cfg.get('et_pose_rad', 0.0))   # rad, mean |q − q_ref| over the actuated joints
        self.et_root = float(cfg.get('et_root_m', 0.0))     # m, horizontal pelvis distance to the reference
        # Two-sided force gate (grf_gate_sim): the force rewards also score frames where the simulated foot is
        # loaded while the reference foot is in swing, so early touchdown and late toe-off are penalised.
        self.grf_gate_sim = bool(cfg.get('grf_gate_sim', False))
        # Clip-relative fall threshold (fall_ref_frac > 0): a fall is a pelvis height below
        # min(fall_height, fall_ref_frac · reference pelvis height at the current frame), so clips whose reference
        # goes low (sitting, lunging, squatting) are not terminated at the bottom. 0 (default) = fixed threshold.
        self.fall_ref_frac = float(cfg.get('fall_ref_frac', 0.0))
        self.qvel_limit   = float(cfg.get('qvel_limit', 100.0))
        self.obs_clip     = float(cfg.get('obs_clip', 100.0))
        self.lookahead                   = list(cfg.get('lookahead', [1, 5, 25]))
        self.contact_lookahead_offsets   = list(cfg.get('contact_lookahead_offsets', [0, 1, 5, 25]))
        self.obs_keys     = list(cfg.get('observations',
                                         ['proprio', 'ref_lookahead']))
        self.actuation    = str(cfg.get('actuation', 'pd_fixed'))
        # Training resets finished worlds in place. Validation sets auto_reset to False so that the last step of an
        # episode stays readable after step() returns; otherwise the reset overwrites that state and its contact
        # forces before the caller can read them.
        self.auto_reset   = True
        self.torque_scale = float(cfg.get('torque_scale', 100.0))
        # torque_scale_prior (torque actuation only): per-joint, per-subject torque scale equal to the torque that
        # a unit action produces under Fixed-PD, action_scale·kp_0·M_jj(s)/inertia_ref. torque_scale becomes a
        # (nworld, nu) tensor that broadcasts in the control law ctrl = torque_scale · action.
        if bool(cfg.get('torque_scale_prior', False)):
            assert self.actuation == 'torque', 'torque_scale_prior needs actuation: torque'
            _tsp_ref = _per_joint(cfg['inertia_ref'], act_names)
            _tsp = (float(cfg.get('action_scale', 0.5)) * kp_np[None, :]
                    * (_I_subj / _tsp_ref[None, :]))                    # (S, nu)
            _tsp_w = (_tsp[self._world_subj.cpu().numpy()] if self._multi
                      else np.broadcast_to(_tsp[0], (self.nworld, _tsp.shape[1])))
            self.torque_scale = torch.from_numpy(
                np.ascontiguousarray(_tsp_w, dtype=np.float32)).to(self.device)
            print('[torque_scale_prior] tau_scale = alpha*kp0(s); subj0: '
                  + ', '.join(f'{n}:{v:.0f}' for n, v in zip(act_names, _tsp[0])), flush=True)
        # Impedance action: the gains are log-residuals around the nominal values, kp = kp_0·exp(s·a) with
        # s = gain_log_scale and a ∈ (−1, 1) from the tanh policy, so the gains span kp_0·e^±s. The PD law itself
        # is the one of pd_fixed, so the state-dependent gains are the only difference from Fixed-PD.
        self.gain_log_scale = float(cfg.get('gain_log_scale', 1.0))
        # gain_log_scale_kd: separate log-range for kd. None (default) → kp and kd share gain_log_scale.
        _glk = cfg.get('gain_log_scale_kd')
        self.gain_log_scale_kd = None if _glk is None else float(_glk)
        # Force-reward scales (GRF error in BW, CoP error in m) and gain-prior weights.
        self.alpha_f      = float(cfg.get('alpha_f', 2.0))
        # alpha_f_per_activity: {walk: 2.0, flexion: 4.0, jump: 1.5, ...}. If set, a per-frame alpha_f replaces the
        # scalar in _grf_cop_reward; activities that are not listed keep the scalar alpha_f.
        self._alpha_f_per_act = cfg.get('alpha_f_per_activity')  # turned into a per-frame table below
        self.alpha_c      = float(cfg.get('alpha_c', 5.0))
        self.grf_rel        = bool(cfg.get('grf_rel', False))
        self.grf_rel_floor  = float(cfg.get('grf_rel_floor', 0.5))
        # grf_shear reward: a separate exponential kernel on the horizontal force components only (stance-gated).
        # Shear forces (about 0.2 BW anterior-posterior and 0.05 BW medio-lateral) weigh little next to the
        # vertical force in the grf_cop error; this term weights them independently.
        self.alpha_shear  = float(cfg.get('alpha_shear', 5.0))
        self.w_reg_global = float(cfg.get('w_reg_global', 0.0))
        self.w_reg_swing  = float(cfg.get('w_reg_swing', 0.0))
        # Activation dynamics: first-order lag on the log-gain residuals (gain_tau_act, s) and on the setpoint
        # offset (dq_tau_act, s). 0 applies the action instantaneously.
        self.gain_tau_act = float(cfg.get('gain_tau_act', 0.0))
        self.dq_tau_act   = float(cfg.get('dq_tau_act',   0.0))
        # Kernel scales of the optional regularisation rewards swing_effort, gain_smooth and kd_floor (each is
        # enabled by listing it in rewards).
        self.alpha_effort   = float(cfg.get('alpha_effort', 1e-4))
        self.alpha_smooth   = float(cfg.get('alpha_smooth', 1.0))
        self.alpha_kdfloor  = float(cfg.get('alpha_kdfloor', 1.0))
        # Kernel scale of the swing_dq reward (setpoint offset in swing).
        self.alpha_dq       = float(cfg.get('alpha_dq', 1.0))
        # sat_clip reward: penalises only the commanded torque beyond ctrl_limit. It is zero for every realizable
        # torque, so it does not restrict the behaviour; it only removes the reward-flat directions that the torque
        # clamp creates.
        self.alpha_sat_clip = float(cfg.get('alpha_sat_clip', 10.0))
        # Pelvis position term inside imitation_full (drift_kw > 0): adds r_drift = exp(−drift_k·||Δx||²) with
        # weight drift_kw, taken in equal halves from r_pose and r_root. drift_kw = 0 keeps the weights
        # 0.65 / 0.10 / 0.25. With drift_k = 1 the kernel falls to 1/e at 1 m, with 10 at about 0.3 m. drift_y adds
        # the pelvis height to the horizontal position.
        self.drift_kw = float(cfg.get('drift_kw', 0.0))
        self.drift_k = float(cfg.get('drift_k', 1.0))
        self._drift_idx = [0, 1, 2] if cfg.get('drift_y', False) else [0, 2]
        # Root-drift terms inside imitation_full (both off by default). A steady speed deficit makes the pelvis
        # drift away from the reference, but the instantaneous kernel r_root = exp(−alpha_root·|Δv|²) hardly sees
        # it: the within-stride velocity fluctuation dominates the error. The Gaussian position kernel of drift_kw
        # is flat for small drifts and vanishes for large ones.
        #   root_lp_w, alpha_root_lp, root_lp_tau (s): r_vbar = exp(−alpha_root_lp·|v̄_e|²) on the exponentially
        #   low-passed horizontal pelvis-velocity error (pelvis tx and tz, time constant root_lp_tau). The stride
        #   oscillation averages out (filter gain ≈ 0.12 at 1.3 Hz for a time constant of 1 s) and a speed bias
        #   passes unchanged. The term scores the current drift rate, not the accumulated offset, so it does not
        #   saturate with the offset. Its weight root_lp_w is taken from the 0.25 of r_root, never from r_pose.
        #   root_pos_w, root_pos_dmax (m): r_pos = 1 − min(|Δx_h|/root_pos_dmax, 1), linear in the horizontal
        #   pelvis position error, with a constant gradient up to root_pos_dmax. Its weight also comes from r_root.
        self.root_lp_w     = float(cfg.get('root_lp_w', 0.0))
        self.alpha_root_lp = float(cfg.get('alpha_root_lp', 30.0))
        self.root_lp_tau   = float(cfg.get('root_lp_tau', 1.0))
        self.root_pos_w    = float(cfg.get('root_pos_w', 0.0))
        self.root_pos_dmax = float(cfg.get('root_pos_dmax', 1.0))
        if self.root_lp_w + self.root_pos_w > 0.25 + 1e-9:
            raise ValueError('root_lp_w + root_pos_w must not exceed the r_root weight 0.25')
        if self.drift_kw > 0.0 and (self.root_lp_w > 0.0 or self.root_pos_w > 0.0):
            raise ValueError('drift_kw cannot be combined with root_lp_w / root_pos_w')
        self._vbar_err = None                        # (nworld, 2) EMA state, allocated below
        # alpha_vel: r_vel = exp(−alpha_vel·Σ q̇_e²) on the joint-velocity error. At 0.1 the term is close to 0 on
        # running, jumping and lateral clips (Σ q̇_e² ≈ 40–80 rad²/s²) and only active on walking and standing.
        # alpha_vel_final and alpha_f_final, if set, are reached linearly over training.
        self.alpha_vel = float(cfg.get('alpha_vel', 0.1))
        self._alpha_vel_final = cfg.get('alpha_vel_final')
        if self._alpha_vel_final is not None:
            self._alpha_vel_final = float(self._alpha_vel_final)
        self._alpha_f_final = cfg.get('alpha_f_final')
        if self._alpha_f_final is not None:
            self._alpha_f_final = float(self._alpha_f_final)
        # cop_foot_frame: the CoP error is measured relative to each calcaneus (simulated and reference) instead
        # of in world xy, where it is dominated by pelvis drift.
        self.cop_foot_frame = bool(cfg.get('cop_foot_frame', False))
        # pose_amp_norm: each joint's pose error is divided by the amplitude of that joint in the clip (standard
        # deviation, floored at pose_amp_floor rad), so joints with a small range of motion (lumbar, hip rotation
        # and adduction) count as much as the others. alpha_pose_norm replaces the factor 2.0 on the joint sum
        # only; the pelvis-orientation part keeps 2.0.
        self.pose_amp_norm = bool(cfg.get('pose_amp_norm', False))
        self.pose_amp_floor = float(cfg.get('pose_amp_floor', 0.05))
        # pose_amp_cap: upper clip on that amplitude, so joints with a wide range are never weighted below
        # alpha_pose_norm/cap² (cap = sqrt(alpha_pose_norm/2) keeps at least the unnormalised 2.0/rad²).
        self.pose_amp_cap = float(cfg.get('pose_amp_cap', float('inf')))
        self.alpha_pose_norm = float(cfg.get('alpha_pose_norm', 0.06))
        # 'ee' reward: foot positions relative to the pelvis in world axes. This is DeepMimic's end-effector
        # term (alpha_ee in 1/m²) without the coupling to the world position of the root. No other reward term
        # scores foot placement directly.
        self.alpha_ee = float(cfg.get('alpha_ee', 40.0))
        # pose_joint_weights: {substring: weight} matched against the actuated joint names. Each joint's squared
        # pose error is multiplied by the product of its matching weights, in both branches of the pose term (e.g.
        # to emphasise the frontal-plane joints: hip adduction, subtalar, lumbar bending). Unset = no weighting.
        _pjw = cfg.get('pose_joint_weights') or {}
        self.pose_w_t = None
        if _pjw:
            _w = np.array([float(np.prod([float(v) for k, v in _pjw.items() if k in n]))
                           for n in act_names], dtype=np.float32)
            self.pose_w_t = torch.from_numpy(_w).to(dev)
            print('[pose_joint_weights] ' + ', '.join(f'{n}:{w:g}' for n, w in zip(act_names, _w) if w != 1.0),
                  flush=True)
        # alpha_root: r_root = exp(−alpha_root·|Δv_pelvis|²) on the pelvis linear velocity (m/s). At 5, a 0.3 m/s
        # error still scores 0.64.
        self.alpha_root = float(cfg.get('alpha_root', 5.0))
        # 'impact' reward: exp(−alpha_impact·(Σ_feet relu(Fz_sim/BW − impact_ratio·peak Fz_ref of the clip))²),
        # a penalty on landing forces above impact_ratio times the reference peak.
        self.impact_ratio = float(cfg.get('impact_ratio', 0.0))
        self.alpha_impact = float(cfg.get('alpha_impact', 4.0))
        # 'contact_match' reward: exp(−alpha_ct·Σ_feet |c_sim − c_ref|) with c = (Fz > 0.1 BW). A bounded
        # contact-timing term: on an early or late landing the force kernel is close to 0 and gives no signal.
        self.alpha_ct = float(cfg.get('alpha_ct', 2.0))
        # 'yaw' reward: exp(−alpha_yaw·Δyaw²) on the pelvis rotation alone (16 corresponds to σ ≈ 10°). Inside
        # r_pose a 20° yaw error only costs a factor 0.8.
        self.alpha_yaw = float(cfg.get('alpha_yaw', 16.0))
        # Push perturbations (perturb_bw > 0): a random world-frame force on the pelvis, with magnitude
        # U(0, perturb_bw)·body weight and uniform direction, held for perturb_period seconds.
        self.perturb_bw       = float(cfg.get('perturb_bw', 0.0))
        if self.perturb_bw <= 0.0:
            # Robustness scoring: rl/validation/validate.py builds its environment with perturb_bw = 0, so the
            # standard scores are unperturbed. perturb_bw_eval applies the same random pelvis push for a push
            # test; it is passed at scoring time with --set-env perturb_bw_eval=<value>.
            self.perturb_bw = float(cfg.get('perturb_bw_eval', 0.0))
        self.perturb_period_s = float(cfg.get('perturb_period', 0.2))
        # perturb_duty: fraction of the periods that carry a push; the others are force-free.
        self.perturb_duty     = float(cfg.get('perturb_duty', 1.0))
        # rsi_noise_qpos / rsi_noise_qvel: standard deviation of the Gaussian noise added to the reference state
        # at every training reset. The qpos noise covers the pelvis orientation and the joints (never the pelvis
        # position), the qvel noise all dofs. reset() and reset_to() stay exact. 0 (default) = no noise and no
        # random draw.
        self.rsi_noise_qpos = float(cfg.get('rsi_noise_qpos', 0.0))
        self.rsi_noise_qvel = float(cfg.get('rsi_noise_qvel', 0.0))
        if self.rsi_noise_qpos > 0.0:
            _sc = np.full(self.nq, self.rsi_noise_qpos, dtype=np.float32)
            _sc[:3] = 0.0
            self._rsi_qpos_scale = torch.from_numpy(_sc).to(dev)
        # Control-law, observation and sampling options:
        # damp_ref_vel: velocity-error damping, τ = kp·(q_cmd − q) + kd·(q̇* − q̇), instead of −kd·q̇. q̇* is the
        #   reference joint velocity of the next frame, held across the substeps like the setpoint. The feedback
        #   gain is the same, so the discrete stability bounds are unchanged; kd·q̇* acts as a feedforward term.
        #   With −kd·q̇ the damper brakes fast reference motion and the setpoint must lead the reference to
        #   compensate. Applies to impedance and pd_fixed.
        # 'contact_sim' observation: per-foot simulated Fz/BW and calcaneus height, i.e. the realized contact
        #   state. It uses no reference quantity, so it is available at deployment.
        # phase_action: one extra action a_φ moves a bounded offset (±phase_max_s) of the reference pointer.
        #   Observations, targets and rewards index the shifted frame; truncation stays on the true clock.
        # rsi_activity_balance: _auto_reset draws start frames with per-subject weights ∝ 1/(frame share of the
        #   activity), so that every activity of a subject is started equally often. reset() and reset_to() stay
        #   uniform, which keeps the in-loop evaluation comparable across runs. Needs Reference.activity.
        self.damp_ref_vel = bool(cfg.get('damp_ref_vel', False))
        self.phase_action = bool(cfg.get('phase_action', False))
        self.phase_max    = max(1, int(round(float(cfg.get('phase_max_s', 0.1)) / float(ref.dt))))
        self.phase_rate   = float(cfg.get('phase_rate', 0.5))   # frames per step per unit a_φ
        self.rsi_activity_balance = bool(cfg.get('rsi_activity_balance', False))
        # Options that use per-clip reference tables (all off by default; the tables come from ref_events.py and
        # are built only when an option is on):
        # grf_err_norm 'seg_peak': the grf_cop force error is divided by the square of the clip's peak per-foot
        #   vertical GRF (BW, floored at grf_norm_floor). The reward tolerance then scales with the force level of
        #   the task, and high-force landings no longer saturate the exponential. 'seg_range' divides by the
        #   per-foot range of the vertical GRF over the clip instead.
        # phase_resync: contact-event re-synchronisation of the reference pointer. At a simulated touchdown or
        #   take-off (per foot, hysteresis resync_fz_on / resync_fz_off in BW) the pointer jumps to the nearest
        #   reference event of that foot within ±phase_max_s in the same clip. The clock (truncation) is untouched
        #   and there is no extra action or observation. It shares the pointer bookkeeping of phase_action
        #   (_frames_true, _phase_off, _ep_step).
        # rsi_fail_weight w: failure-weighted start frames. _auto_reset draws start frames with weight
        #   ∝ base × (1 + w · fall rate of the start frame's clip), a Laplace estimate over decayed per-clip counts
        #   that is refreshed every rsi_fail_refresh steps (hard-negative sampling as in PHC). reset() and
        #   reset_to() stay uniform.
        self.grf_err_norm     = str(cfg.get('grf_err_norm', '') or '')
        self.grf_norm_floor   = float(cfg.get('grf_norm_floor', 1.0))
        self.phase_resync     = bool(cfg.get('phase_resync', False))
        self.resync_fz_on     = float(cfg.get('resync_fz_on', 0.1))
        self.resync_fz_off    = float(cfg.get('resync_fz_off', 0.05))
        self.rsi_fail_weight  = float(cfg.get('rsi_fail_weight', 0.0))
        self.rsi_fail_refresh = max(1, int(cfg.get('rsi_fail_refresh', 50)))
        self.rsi_fail_decay   = float(cfg.get('rsi_fail_decay', 0.995))
        self._warp_ptr = self.phase_action or self.phase_resync   # the reference pointer can differ from the clock
        self._fw_step  = 0
        if self.grf_err_norm and self.grf_err_norm not in ('seg_peak', 'seg_range'):
            raise ValueError(f"grf_err_norm {self.grf_err_norm!r}: 'seg_peak' or 'seg_range'")
        if self.phase_action and self.phase_resync:
            raise ValueError('phase_action and phase_resync both move the pointer; pick one')
        if self.damp_ref_vel:
            print(f'[damp_ref_vel] kd·(q̇* − q̇) damping (actuation={self.actuation})', flush=True)
        if self._alpha_vel_final is not None:
            print(f'[alpha_vel_schedule] {self.alpha_vel} → {self._alpha_vel_final} over training', flush=True)
        if self._alpha_f_final is not None:
            print(f'[alpha_f_schedule] {self.alpha_f} → {self._alpha_f_final} over training', flush=True)
        if self.phase_action:
            print(f'[phase_action] bounded reference-time offset ±{self.phase_max} frames, '
                  f'{self.phase_rate} frames/step per unit action', flush=True)
        # ff_tau_scale: torque feedforward, τ = ff_tau_scale·τ*(t+1) + PD torque. τ* is the inverse-dynamics torque
        #   of the reference clip (Reference.tau, N·m, computed with the measured GRF; it is stored in qpos layout,
        #   so act_qpa indexes it like the setpoint). It is held across the substeps like the setpoint and added
        #   before the ctrl_limit clamp. Impedance and pd_fixed only. 0.0 (default) = no term, nothing uploaded.
        self.ff_tau_scale = float(cfg.get('ff_tau_scale', 0.0))
        if self.ff_tau_scale != 0.0 and self.actuation in ('torque', 'muscle'):
            raise ValueError('ff_tau_scale needs a PD-type actuation (impedance / pd_fixed)')
        if self.ff_tau_scale != 0.0:
            print(f'[ff_tau_scale] τ = {self.ff_tau_scale} · τ*_ID + PD (actuation={self.actuation})',
                  flush=True)
        # root_anchor_w (scoring-time diagnostic, set with validate.py --set-env): spring-damper on the six root
        #   dofs (pelvis tx, ty, tz and tilt, list, rotation) toward the reference root state, written to
        #   qfrc_applied at every substep: f = kp·(q*₆ − q₆) + kd·(q̇*₆ − q̇₆) with kp = M·ω², kd = 2·M·ω (critical
        #   damping), ω = root_anchor_w (rad/s), M = subject mass for the translations and 0.14·mass kg·m² for the
        #   rotations. It takes the balance task away, so that the force production of the joints can be measured
        #   on its own. The anchor wrench (mean over the substeps, self._root_anchor_last) is the part of the root
        #   wrench that the legs do not supply. Eager path only (raises with cuda_graph). 0 (default) = off.
        self.root_anchor_w = float(cfg.get('root_anchor_w', 0.0))
        if self.root_anchor_w > 0.0:
            if bool(cfg.get('cuda_graph', False)):
                raise ValueError('root_anchor_w needs cuda_graph: false (scoring-time diagnostic)')
            _m = (self.bw_w / 9.81).unsqueeze(1)                              # (nworld, 1) kg
            _M6 = torch.cat([_m.expand(-1, 3), 0.14 * _m.expand(-1, 3)], dim=1)   # (nworld, 6)
            self._anchor_kp = _M6 * self.root_anchor_w ** 2
            self._anchor_kd = 2.0 * _M6 * self.root_anchor_w
            self._root_anchor_last = torch.zeros(nworld, 6, device=dev)
            print(f'[root_anchor_w] {self.root_anchor_w} rad/s root spring-damper on dofs 0–5 '
                  f'(diagnostic; kp_lin {float(self._anchor_kp[0, 0]):.0f} N/m, '
                  f'kp_rot {float(self._anchor_kp[0, 3]):.0f} N·m/rad on world 0)', flush=True)
        # cuda_graph: capture the physics substep block in a CUDA graph. The graph replays the same kernels in the
        # same order as the eager path, with one launch per control step instead of several hundred, which matters
        # because the step loop is bound by kernel-launch overhead.
        self.cuda_graph = bool(cfg.get('cuda_graph', False))

        sim_dt = float(mj_model.opt.timestep)
        self.n_substeps = max(1, round(ref.dt / sim_dt))
        self.ctrl_dt = float(ref.dt)
        if self.root_lp_w > 0.0:                     # EMA of the horizontal root-velocity error
            self._vbar_err = torch.zeros(nworld, 2, device=dev)
            # Reference frame at which the EMA was last updated. Within an episode it advances by exactly one per
            # step, so any other change (a reset draws a new frame) marks an episode start and restarts the EMA.
            self._vbar_prev_frame = torch.full((nworld,), -2, dtype=torch.long, device=dev)
            self._lp_beta = 1.0 - float(np.exp(-self.ctrl_dt / self.root_lp_tau))
            print(f'[root_lp] w {self.root_lp_w} from r_root, alpha {self.alpha_root_lp}, tau {self.root_lp_tau} s '
                  f'(beta {self._lp_beta:.4f}/step)', flush=True)
        if self.root_pos_w > 0.0:
            print(f'[root_pos] w {self.root_pos_w} from r_root, bounded-linear dmax {self.root_pos_dmax} m', flush=True)

        # Upload the full reference to the GPU (N frames, all clips of all subjects concatenated).
        self.ref_qpos_gpu  = torch.from_numpy(ref.qpos.astype(np.float32)).to(dev)
        self.ref_qvel_gpu  = torch.from_numpy(ref.qvel.astype(np.float32)).to(dev)
        self.ref_grf_gpu   = torch.from_numpy(ref.grf.astype(np.float32)).to(dev)
        self.ref_anthro_gpu = torch.from_numpy(ref.anthro.astype(np.float32)).to(dev)
        self.ref_cop_gpu   = (torch.from_numpy(ref.cop.astype(np.float32)).to(dev)
                              if getattr(ref, 'cop', None) is not None else None)
        # Reference inverse-dynamics torque on the actuated dofs (N·m), uploaded only when the feedforward is on.
        # ff_tau_exclude lists joint-name substrings whose τ* is not fed forward. The model has no arms, which
        # makes the reference lumbar torque unreliable; [lumbar] restricts the feedforward to the 12 leg joints.
        self.ff_tau_exclude = [str(s) for s in (cfg.get('ff_tau_exclude') or [])]
        if self.ff_tau_scale != 0.0:
            _ff_mask = np.array([0.0 if any(s in n for s in self.ff_tau_exclude) else 1.0
                                 for n in act_names], dtype=np.float32)          # (nu,)
            self.ref_tau_gpu = torch.from_numpy(np.nan_to_num(np.ascontiguousarray(
                ref.tau[:, self.act_qpa])).astype(np.float32) * _ff_mask[None, :]).to(dev)
            _excl = [n for n, k in zip(act_names, _ff_mask) if k == 0.0]
            print(f'[ff_tau_scale] feedforward on {int(_ff_mask.sum())}/{self.nu} actuators'
                  + (f', excluded {_excl}' if _excl else ''), flush=True)
        else:
            self.ref_tau_gpu = None

        # Reference foot signals for the contact_lookahead observation. ref.xpos is (N, 4, 3), ordered
        # [calcn_r, toes_r, calcn_l, toes_l]. The finite differences run across clip boundaries, which only
        # affects single frames at the boundaries.
        _xp   = np.array(ref.xpos, dtype=np.float32)   # (N, 4, 3)
        _hh   = _xp[:, :, 2]                            # (N, 4) heights (world z)
        _rdt  = float(ref.dt)
        _vz   = np.empty_like(_hh)
        _vz[1:-1] = (_hh[2:] - _hh[:-2]) / (2 * _rdt)
        _vz[0]    = (_hh[1]  - _hh[0])  / _rdt
        _vz[-1]   = (_hh[-1] - _hh[-2]) / _rdt
        _az   = np.empty_like(_hh)
        _az[1:-1] = (_hh[2:] - 2*_hh[1:-1] + _hh[:-2]) / (_rdt**2)
        _az[0], _az[-1] = _az[1], _az[-2]
        _grf_np = np.array(ref.grf, dtype=np.float32)  # (N, 6)
        _cf = np.stack([(_grf_np[:, 1] > 0.1).astype(np.float32),   # right foot loaded (Fz > 0.1 BW)
                        (_grf_np[:, 4] > 0.1).astype(np.float32)],  # left foot loaded
                       axis=1)                           # (N, 2)
        self.ref_foot_h_gpu   = torch.from_numpy(_hh).to(dev)               # (N,4) heights of the 4 foot bodies
        self.ref_calcn_vz_gpu = torch.from_numpy(_vz[:, [0, 2]]).to(dev)   # (N,2) R,L calcn vertical velocity
        self.ref_calcn_az_gpu = torch.from_numpy(_az[:, [0, 2]]).to(dev)   # (N,2) R,L calcn vertical acceleration
        self.ref_cflag_gpu    = torch.from_numpy(_cf).to(dev)               # (N,2) R,L contact flag
        # Motion-only contact weight and GRF estimate (reference_np.kinematic_grf: Newton's law on the centre of
        # mass for the vertical force, leg-line direction for the horizontal force, foot height and speed for the
        # contact weight; no measured force enters). The contact flag above comes from the measured force, which
        # requires force plates at inference. cflag_source: 'kin' replaces it with contact_w > 0.5, and 'res'
        # with the fitted GRF estimate (below).
        self.kin_contact_h = float(cfg.get('kin_contact_h', 0.10))
        self.kin_contact_v = float(cfg.get('kin_contact_v', 1.0))
        self.cflag_source = str(cfg.get('cflag_source', 'grf'))
        if self.cflag_source not in ('grf', 'kin', 'res'):
            raise ValueError(f'cflag_source must be grf, kin or res, got {self.cflag_source!r}')
        if self.cflag_source == 'res' and 'ref_grf_res' not in self.obs_keys:
            raise ValueError('cflag_source: res needs ref_grf_res in observations (the fitted estimate)')
        # Training-only Gaussian noise on the ref_grf_res observation: white noise at every step
        # (grf_res_obs_noise) and a per-world bias redrawn at every training reset (grf_res_obs_bias). Each is a
        # scalar or [fwd, up, right] in BW, applied to both feet. 0 = off. validate.py and the in-loop evaluation
        # environment set both to 0.
        def _noise6(v):
            v = [float(v)] * 3 if np.isscalar(v) else [float(x) for x in v]
            assert len(v) == 3, 'grf_res_obs_{noise,bias}: scalar or [fwd, up, right]'
            return torch.tensor(v * 2, dtype=torch.float32, device=dev)          # (6,)
        self.grf_res_obs_noise = _noise6(cfg.get('grf_res_obs_noise', 0.0))
        self.grf_res_obs_bias = _noise6(cfg.get('grf_res_obs_bias', 0.0))
        self._grf_res_noise_on = bool((self.grf_res_obs_noise > 0).any())
        self._grf_res_bias_on = bool((self.grf_res_obs_bias > 0).any())
        self._grf_res_bias = (torch.randn(nworld, 6, device=dev) * self.grf_res_obs_bias
                              if self._grf_res_bias_on else None)
        if self._grf_res_noise_on or self._grf_res_bias_on:
            print(f'[grf_res_obs_noise] white {self.grf_res_obs_noise[:3].tolist()} BW, '
                  f'per-reset bias {self.grf_res_obs_bias[:3].tolist()} BW (training only)', flush=True)
        if self.cflag_source in ('kin', 'res') or any(k in self.obs_keys for k in ('ref_grf_kin', 'ref_grf_res')):
            from reference_np import kinematic_grf
            _gk, _wk = kinematic_grf(mj_model, ref, h_top=self.kin_contact_h, v_top=self.kin_contact_v)
            _cf_kin = (_wk > 0.5).astype(np.float32)
            _ok = np.isfinite(_grf_np).all(axis=1)
            _rvs = lambda g: (f'r Fz {np.corrcoef(g[_ok, 1], _grf_np[_ok, 1])[0, 1]:.3f}/{np.corrcoef(g[_ok, 4], _grf_np[_ok, 4])[0, 1]:.3f}  '
                              f'F_fwd {np.corrcoef(g[_ok, 0], _grf_np[_ok, 0])[0, 1]:.3f}/{np.corrcoef(g[_ok, 3], _grf_np[_ok, 3])[0, 1]:.3f}  '
                              f'F_right {np.corrcoef(g[_ok, 2], _grf_np[_ok, 2])[0, 1]:.3f}/{np.corrcoef(g[_ok, 5], _grf_np[_ok, 5])[0, 1]:.3f} (R/L)')
            if self.cflag_source == 'kin':
                self.ref_cflag_gpu = torch.from_numpy(_cf_kin).to(dev)
                print(f'[cflag_source] kin: contact_w > 0.5 (h {self.kin_contact_h} m, v {self.kin_contact_v} m/s) '
                      f'agrees with the plate flag on {float((_cf_kin == _cf)[_ok].mean()):.3f} of frames', flush=True)
            if 'ref_grf_kin' in self.obs_keys:
                self.ref_grf_kin_gpu = torch.from_numpy(_gk).to(dev)            # (N,6) BW
                print(f'[ref_grf_kin] motion-only GRF estimate vs the plates over {int(_ok.sum())} frames: '
                      + _rvs(_gk), flush=True)
            if 'ref_grf_res' in self.obs_keys:
                # GRF estimator (grf_residual.py): the motion-only estimate plus a residual network, fitted once on
                # the measured forces of the training reference. train.py sets grf_res_ckpt to
                # <run_dir>/grf_res.pt; an existing file is loaded and applied as is (resumed run, evaluation
                # environment, validate.py), so the estimator is only ever fitted on the training reference.
                from grf_residual import residual_grf
                self.grf_res_ckpt = cfg.get('grf_res_ckpt')
                _ropts = dict(cfg.get('grf_res_opts') or {})
                _rwin = _ropts.pop('win', cfg.get('grf_res_win'))
                _gres, _msg = residual_grf(mj_model, ref, _gk, _wk, ckpt=self.grf_res_ckpt, device=dev,
                                           epochs=int(cfg.get('grf_res_epochs', 4)),
                                           model=str(cfg.get('grf_res_model', 'mlp')),
                                           win=_rwin, **_ropts)
                self.ref_grf_res_gpu = torch.from_numpy(_gres).to(dev)          # (N,6) BW
                print(f'[ref_grf_res] {_msg}; vs the plates over {int(_ok.sum())} frames: '
                      + _rvs(_gres), flush=True)
                if self.cflag_source == 'res':
                    # Contact flag from the fitted estimate (Fz_res > 0.1 BW, the rule used on the measured
                    # force), so no measured force enters the actor.
                    _cf_res = (_gres[:, [1, 4]] > 0.1).astype(np.float32)
                    self.ref_cflag_gpu = torch.from_numpy(_cf_res).to(dev)
                    print(f'[cflag_source] res: Fz_res > 0.1 BW agrees with the plate flag on '
                          f'{float((_cf_res == _cf)[_ok].mean()):.3f} of frames '
                          f'(kin flag: {float((_cf_kin == _cf)[_ok].mean()):.3f})', flush=True)
        if self.cop_foot_frame:
            self.ref_calcn_xy_gpu = torch.from_numpy(_xp[:, [0, 2], :2].copy()).to(dev)  # (N,2,2) R/L calcn xy
        if 'ee' in cfg.get('rewards', {}):
            self.ref_xpos_gpu = torch.from_numpy(_xp.copy()).to(dev)                    # (N,4,3) world
        del _xp, _hh, _vz, _az, _grf_np, _cf

        # Per-frame alpha_f table from alpha_f_per_activity.
        if self._alpha_f_per_act:
            from reference_np import ACTIVITY_IDS, ACTIVITY_OTHER
            _act_np = np.asarray(getattr(ref, 'activity', None), dtype=np.int8)
            if _act_np is None:
                raise ValueError('alpha_f_per_activity needs Reference.activity')
            _n_acts = max(ACTIVITY_OTHER + 1, int(_act_np.max()) + 1)
            _lut = np.full(_n_acts, self.alpha_f, dtype=np.float32)
            for name, val in self._alpha_f_per_act.items():
                _lut[ACTIVITY_IDS[name]] = float(val)
            _af = _lut[_act_np]
            self.ref_alpha_f_gpu = torch.from_numpy(_af).to(dev)     # (N,) per-frame alpha_f
            print(f'[alpha_f_per_activity] '
                  + ', '.join(f'{n}={_lut[ACTIVITY_IDS[n]]:.1f}' for n in ACTIVITY_IDS)
                  + f', default={self.alpha_f}', flush=True)
        else:
            self.ref_alpha_f_gpu = None

        self.ref_phase_gpu = torch.from_numpy(ref.phase.astype(np.float32)).to(dev)
        self.ref_left_gpu  = torch.from_numpy(
            ref.frames_left.astype(np.int64)).to(dev)
        self.ref_starts_gpu = torch.from_numpy(
            ref.start_frames.astype(np.int64)).to(dev)

        _ee_ids = [_CALCN_R, _TOES_R, _CALCN_L, _TOES_L]
        self._ee_ids_t = torch.tensor(_ee_ids, dtype=torch.long, device=dev)
        self._root_bid = int(mj_model.body_rootid[_CALCN_R])
        if 'ee' in cfg.get('rewards', {}):
            # Pelvis world position = A · (pelvis_tx, ty, tz), with A = R(pelvis body quaternion) · slide axes.
            # This is exact, because the pelvis joints have jnt_pos = 0.
            _R = np.zeros(9); mujoco.mju_quat2Mat(_R, mj_model.body_quat[self._root_bid])
            _jid = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)
                    for n in ('pelvis_tx', 'pelvis_ty', 'pelvis_tz')]
            _A = _R.reshape(3, 3) @ np.stack([mj_model.jnt_axis[j] for j in _jid], axis=1)
            self._root_AT_t = torch.from_numpy(np.ascontiguousarray(_A.T, dtype=np.float32)).to(dev)

        # Per-subject slices of start_frames, which is sorted globally because the merged per-subject references
        # are contiguous: the start frames of subject s are start_frames[starts_ptr[s]:starts_ptr[s+1]].
        self._starts_ptr = torch.searchsorted(self.ref_starts_gpu,
                                              self._frame_off)     # (S+1,)
        assert (self._starts_ptr[1:] > self._starts_ptr[:-1]).all(), \
            'subject with no RSI start frames'
        if self.rsi_activity_balance:
            # Per-subject cumulative sampling weights over start_frames. Within a subject, every activity present
            # gets the same total mass (1/n_act), spread uniformly over its start frames. Block s lives in
            # (s, s+1], so one global searchsorted on (s + u) lands inside the world's own subject block.
            _act = getattr(ref, 'activity', None)
            if _act is None:
                raise ValueError('rsi_activity_balance needs Reference.activity '
                                 '(rebuild references with the current reference_np)')
            _act_s = np.asarray(_act)[np.asarray(ref.start_frames, dtype=np.int64)]
            _ptr   = self._starts_ptr.cpu().numpy()
            _cw    = np.zeros(len(_act_s), dtype=np.float64)
            _log   = []
            for s in range(len(_ptr) - 1):
                a = _act_s[_ptr[s]:_ptr[s + 1]]
                ids, cnt = np.unique(a, return_counts=True)
                w = np.zeros(len(a), dtype=np.float64)
                for i, c in zip(ids, cnt):
                    w[a == i] = 1.0 / (len(ids) * c)
                _cw[_ptr[s]:_ptr[s + 1]] = s + np.cumsum(w) / w.sum()
                if s < 3:
                    _log.append(f'subj{s}: ' + ', '.join(
                        f'act{int(i)} {c / len(a):.2f}→{1 / len(ids):.2f}' for i, c in zip(ids, cnt)))
            self._rsi_cw = torch.from_numpy(_cw).to(dev)                  # (n_starts,) float64
            print('[rsi_activity_balance] start-frame share → balanced share; '
                  + ' | '.join(_log), flush=True)

        # Per-clip reference tables (ref_events.py; numpy on the merged reference).
        if self.grf_err_norm or self.phase_resync or self.rsi_fail_weight > 0.0 or self.impact_ratio > 0.0:
            from ref_events import (segment_ids, segment_peak_scale, segment_range_scale,
                                    contact_states, transition_frames, nearest_event_table)
            _fl_np  = np.asarray(ref.frames_left, dtype=np.int64)
            _seg_np = segment_ids(_fl_np)                                   # (N,) int32 clip index per frame
            _grf_np = np.nan_to_num(np.asarray(ref.grf, dtype=np.float32))  # (N, 6) BW
            _act_np = getattr(ref, 'activity', None)
        if self.impact_ratio > 0.0:
            _pk = _grf_np[:, _GRF_FZ_COLS].max(axis=1)
            _fp = segment_peak_scale(_pk, _seg_np, floor=1.0)               # (N,) clip peak Fz, ≥ 1 BW
            self.ref_fpeak_gpu = torch.from_numpy(np.asarray(_fp, dtype=np.float32)).to(dev)
            print(f'[impact] cap {self.impact_ratio} × clip peak Fz (median peak {np.median(_fp):.2f} BW), '
                  f'alpha {self.alpha_impact}', flush=True)
        if self.grf_err_norm == 'seg_peak':
            _pk = _grf_np[:, _GRF_FZ_COLS].max(axis=1)                      # per-frame max foot Fz
            _fs = segment_peak_scale(_pk, _seg_np, floor=self.grf_norm_floor)
            self.ref_fscale_gpu = torch.from_numpy(_fs).to(dev)             # (N,) float32
            _msg = f'[grf_err_norm] seg_peak floor {self.grf_norm_floor} BW; frame-weighted scale median {np.median(_fs):.2f}'
            if _act_np is not None:
                _a = np.asarray(_act_np)
                _msg += ' | ' + ', '.join(f'act{int(i)} {np.median(_fs[_a == i]):.2f}' for i in np.unique(_a))
            print(_msg, flush=True)
        elif self.grf_err_norm == 'seg_range':
            # Per-foot range of Fz over the clip (max − min), floored at grf_norm_floor.
            _fs = segment_range_scale(_grf_np[:, _GRF_FZ_COLS], _seg_np, floor=self.grf_norm_floor)
            self.ref_fscale_gpu = torch.from_numpy(_fs).to(dev)             # (N, 2) float32 R/L
            _msg = f'[grf_err_norm] seg_range floor {self.grf_norm_floor} BW; per-foot Fz range median {np.median(_fs):.2f}'
            if _act_np is not None:
                _a = np.asarray(_act_np)
                _msg += ' | ' + ', '.join(f'act{int(i)} {np.median(_fs[_a == i]):.2f}' for i in np.unique(_a))
            print(_msg, flush=True)
        if self.phase_resync:
            _tabs, _n_ev = [], []
            for _c in _GRF_FZ_COLS:                                          # right, left
                _st = contact_states(_grf_np[:, _c], _seg_np, self.resync_fz_on, self.resync_fz_off)
                _td, _to = transition_frames(_st, _seg_np)
                _tabs += [nearest_event_table(_td, _seg_np, self.phase_max),
                          nearest_event_table(_to, _seg_np, self.phase_max)]
                _n_ev += [len(_td), len(_to)]
            self._resync_tab = torch.from_numpy(
                np.stack(_tabs, axis=1).astype(np.int32)).to(dev)            # (N, 4): td_r, to_r, td_l, to_l
            self._foot_on = torch.zeros(nworld, 2, dtype=torch.bool, device=dev)
            print(f'[phase_resync] window ±{self.phase_max} frames, hysteresis {self.resync_fz_on}/'
                  f'{self.resync_fz_off} BW; reference events td_r {_n_ev[0]} to_r {_n_ev[1]} '
                  f'td_l {_n_ev[2]} to_l {_n_ev[3]} over {int(_seg_np.max()) + 1} clips', flush=True)
        if self.pose_amp_norm:
            from ref_events import segment_ids as _segment_ids
            _seg = _segment_ids(np.asarray(ref.frames_left, dtype=np.int64))       # (N,) clip index per frame
            _q = np.asarray(ref.qpos, dtype=np.float32)[:, np.asarray(self.act_qpa)]  # (N, nu)
            _b = np.flatnonzero(np.diff(_seg) != 0) + 1
            _sc = np.empty_like(_q)
            for _s, _e in zip(np.concatenate([[0], _b]), np.concatenate([_b, [len(_q)]])):
                _sc[_s:_e] = _q[_s:_e].std(axis=0)
            _sc = np.clip(_sc, self.pose_amp_floor, self.pose_amp_cap)
            self.ref_qscale_gpu = torch.from_numpy(_sc).to(dev)                      # (N, nu) rad
            print(f'[pose_amp_norm] floor {self.pose_amp_floor} cap {self.pose_amp_cap} rad, alpha {self.alpha_pose_norm}; '
                  f'median per-joint amplitude (deg): '
                  + ' '.join(f'{np.degrees(np.median(_sc[:, j])):.1f}' for j in range(_sc.shape[1]))
                  + f'; frames at floor {100 * np.mean(_sc <= self.pose_amp_floor):.0f} %', flush=True)
        if self.rsi_fail_weight > 0.0:
            _n_seg = int(_seg_np.max()) + 1
            self._seg_gpu   = torch.from_numpy(_seg_np.astype(np.int32)).to(dev)   # (N,)
            self._fail_cnt  = torch.zeros(_n_seg, dtype=torch.float32, device=dev)
            self._ep_cnt    = torch.zeros(_n_seg, dtype=torch.float32, device=dev)
            self._ep_seg    = torch.zeros(nworld, dtype=torch.long, device=dev)
            _st_np = np.asarray(ref.start_frames, dtype=np.int64)
            self._start_seg = torch.from_numpy(_seg_np[_st_np].astype(np.int64)).to(dev)  # (n_starts,)
            _S = len(self._starts_ptr) - 1
            self._start_subj = torch.repeat_interleave(
                torch.arange(_S, device=dev), self._starts_ptr[1:] - self._starts_ptr[:-1])
            if self.rsi_activity_balance:
                # Per-start base weights recovered from the activity-balanced cumulative (block s in (s, s+1]).
                _w0 = np.diff(np.concatenate([[0.0], _cw]))
                _w0[_ptr[:-1]] = _cw[_ptr[:-1]] - np.arange(_S)
                self._rsi_w0 = torch.from_numpy(_w0).to(dev)                 # (n_starts,) float64
            else:
                self._rsi_w0 = torch.ones(len(_st_np), dtype=torch.float64, device=dev)
            self._refresh_fail_weights()
            print(f'[rsi_fail_weight] w {self.rsi_fail_weight}, refresh every {self.rsi_fail_refresh} '
                  f'steps, decay {self.rsi_fail_decay}; {_n_seg} clips, {len(_st_np)} start frames',
                  flush=True)

        # Per-leg actuator masks for the swing-gated rewards.
        import mujoco as _mj
        _act_names = [_mj.mj_id2name(mj_model, _mj.mjtObj.mjOBJ_ACTUATOR, i)
                      for i in range(self.nu)]
        self._leg_r_mask = torch.tensor(
            [n.removesuffix('_motor').endswith('_r') for n in _act_names],
            dtype=torch.bool, device=dev)
        self._leg_l_mask = torch.tensor(
            [n.removesuffix('_motor').endswith('_l') for n in _act_names],
            dtype=torch.bool, device=dev)

        # Contact-model perturbations for robustness scoring (friction_scale, sphere_radius_scale,
        # disable_contact_geoms; all neutral by default). They are applied to copies, so a cached MjModel is never
        # modified in place.
        if any(k in cfg for k in ('friction_scale', 'sphere_radius_scale', 'disable_contact_geoms')):
            mj_model = self._contact_overrides(mj_model, cfg)
            if self._multi:
                subject_models = [self._contact_overrides(m_s, cfg) for m_s in subject_models]

        # Warp model and batched data.
        # Multi-subject: per-world model parameters. The kernels of mujoco_warp ≥ 3.11 index every batchable Model
        # field as field[worldid % field.shape[0], ...], so put_model(batch_sizes={f: nworld}) gives each world its
        # own copy without any kernel change. The rows of each subject block are copied from that subject's own
        # put_model() output, not from the MjModel arrays, so the value layout (quaternion order, derived fields,
        # dtype) is the one of a dedicated single-subject environment.
        if self._multi:
            from model_utils import per_world_fields
            wms = [mjwarp.put_model(m_s) for m_s in subject_models]
            batched = per_world_fields(wms)
            self.wm = mjwarp.put_model(
                mj_model, batch_sizes={f: nworld for f in batched})
            ws_cpu = self._world_subj.cpu()
            for f in batched:
                rows = torch.stack(
                    [wp.to_torch(getattr(w, f))[0].cpu() for w in wms])
                wp.to_torch(getattr(self.wm, f)).copy_(
                    rows[ws_cpu].to(self.device))
            # stat.meaninertia scales the solver regularisation. put_model fixes its batch dimension to 1, but the
            # solver indexes it modulo shape[0], so a (nworld,) replacement array makes it per-world as well.
            mi = np.array([float(wp.to_torch(w.stat.meaninertia)[0])
                           for w in wms], dtype=np.float32)
            self.wm.stat.meaninertia = wp.array(mi[ws_cpu.numpy()],
                                                dtype=wp.float32)
            self._batched_fields = batched
            del wms
        else:
            self.wm = mjwarp.put_model(mj_model)
        self.wd = mjwarp.make_data(mj_model, nworld=nworld,
                                   nconmax=nconmax, njmax=njmax)

        # Per-world reference frame index. With phase_action or phase_resync, _frames is the shifted pointer
        # (observations, targets, reward), _frames_true the clock, _phase_off their difference in frames and
        # _ep_step the number of steps since the episode start. Otherwise only _frames is used.
        self._frames      = torch.zeros(nworld, dtype=torch.int64, device=dev)
        self._frames_true = torch.zeros(nworld, dtype=torch.int64, device=dev)
        self._phase_off   = torch.zeros(nworld, dtype=torch.float32, device=dev)
        self._ep_step     = torch.zeros(nworld, dtype=torch.int64, device=dev)

        # Observation and action sizes.
        self._act_core   = 3 * self.nu if self.actuation == 'impedance' else self.nu
        self.action_size = self._act_core + (1 if self.phase_action else 0)
        # 'proprio_hist' observation: the previous proprio_hist_frames proprio vectors (default 3, a 4-frame stack
        # together with the current one). The buffer is shifted once per _obs() call; reset worlds start with a
        # constant history.
        self.proprio_hist_frames = int(cfg.get('proprio_hist_frames', 3))
        _prop_dim = len(self._proprio_idx) + self.nv
        # 'ref_grf' observation: the measured reference GRF, (6,) in BW as the reward and the critic see it, at
        # each of grf_lookahead_offsets frames ahead.
        self.grf_lookahead_offsets = list(cfg.get('grf_lookahead_offsets', [1, 5, 25]))
        obs_dim = {
            'proprio':            _prop_dim,
            'proprio_hist':       self.proprio_hist_frames * _prop_dim,
            'phase':              1,
            'ref_lookahead':      len(self.lookahead) * self.nq,
            'kappa':              4,   # simulated heights of the calcaneus and toe bodies of both feet
            'gain_state':         2 * self.nu,
            'anthro':             mj_model.nbody + (2 + self.nu if self.anthro_scale else 0),
            # reference [heel_z, toe_z, heel_vz, heel_az, contact_flag] × 2 feet × n_offsets
            'contact_lookahead':  5 * 2 * len(self.contact_lookahead_offsets),
            # [Fz_r/BW, Fz_l/BW, calcn_r z, calcn_l z] from the realized simulation state
            'contact_sim':        4,
            # measured reference GRF (6, BW) × len(grf_lookahead_offsets)
            'ref_grf':            6 * len(self.grf_lookahead_offsets),
            # motion-only GRF estimate, same layout and offsets as ref_grf
            'ref_grf_kin':        6 * len(self.grf_lookahead_offsets),
            # GRF estimator: motion-only estimate + fitted residual (grf_residual.py), same layout
            'ref_grf_res':        6 * len(self.grf_lookahead_offsets),
            # one-hot of the reference clip's activity (ACTIVITY_IDS + other), used by baselines/gain_schedule
            'activity':           7,
            # muscle activations (MuJoCo act state, in [0, 1]); size 0 for a model without muscles
            'muscle_act':         mj_model.na,
            # muscle-tendon length, velocity and force per muscle (actuation: muscle only)
            'muscle_state':       3 * mj_model.na,
        }
        if 'muscle_state' in self.obs_keys and not self._muscle:
            raise ValueError("observation 'muscle_state' needs actuation: muscle")
        if 'activity' in self.obs_keys:
            self._ref_act_gpu = torch.from_numpy(
                np.asarray(ref.activity, dtype=np.int64)).clamp(0, 6).to(dev)
        # phase_action appends the normalised pointer offset (1 value) after the configured keys.
        self.observation_size = (sum(obs_dim[k] for k in self.obs_keys)
                                 + (1 if self.phase_action else 0))
        self._prop_hist = (torch.zeros(nworld, self.proprio_hist_frames, _prop_dim, device=dev)
                           if 'proprio_hist' in self.obs_keys else None)
        # Observation delay for robustness scoring (obs_delay_steps, default 0 = no delay). The simulator-derived
        # parts of the observation (qpos and qvel in proprio, the qpos inside ref_lookahead, contact_sim) are read
        # obs_delay_steps control steps late, like a delayed state estimate; the reference-derived parts stay
        # current. The ring buffers are refilled with the current state at every episode start, detected as a
        # discontinuity of the reference pointer. proprio_hist and kappa are not supported with a delay.
        self.obs_delay_steps = int(cfg.get('obs_delay_steps', 0))
        if self.obs_delay_steps > 0:
            if any(k in self.obs_keys for k in ('proprio_hist', 'kappa')):
                raise ValueError('obs_delay_steps: proprio_hist / kappa observations are not supported')
            _D = self.obs_delay_steps + 1
            self._delay_q  = torch.zeros(nworld, _D, self.nq, device=dev)
            self._delay_v  = torch.zeros(nworld, _D, self.nv, device=dev)
            self._delay_cs = torch.zeros(nworld, _D, 4, device=dev)
            self._delay_prev_frame = torch.full((nworld,), -2, dtype=torch.int64, device=dev)
            print(f'[obs_delay] {self.obs_delay_steps} control steps ({self.obs_delay_steps * 1000.0 / 100:.0f} ms at 100 Hz) '
                  f'on proprio / ref_lookahead qpos / contact_sim', flush=True)
        # priv_obs: privileged features for an asymmetric critic (priv(), returned as info['priv'] after each
        # step). They are never part of the policy observation. Empty list (default) → priv_size 0, nothing
        # returned.
        _critic_keys = [str(k) for k in (cfg.get('priv_obs') or [])]
        # aux_obs: privileged targets for the actor's auxiliary GRF head (ppo: aux_w). They go through the same
        # priv() channel, after the critic keys, so the critic reads priv[:, :critic_priv_size] and the targets
        # of the head are the columns aux_index.
        self.aux_keys = [str(k) for k in (cfg.get('aux_obs') or [])]
        self.priv_keys = _critic_keys + [k for k in self.aux_keys if k not in _critic_keys]
        _priv_dim = {'ref_grf': 6, 'fz_sim': 2, 'frames_left': 1,
                     'anthro': mj_model.nbody, 'phase': 1,
                     # measured reference GRF at the grf_lookahead_offsets (the ref_grf obs layout)
                     'ref_grf_la': 6 * len(self.grf_lookahead_offsets)}
        _bad = [k for k in self.priv_keys if k not in _priv_dim]
        if _bad:
            raise ValueError(f'unknown priv_obs / aux_obs keys {_bad}; known: {sorted(_priv_dim)}')
        self.priv_size = sum(_priv_dim[k] for k in self.priv_keys)
        self.critic_priv_size = sum(_priv_dim[k] for k in _critic_keys)
        _off, _aux_cols = 0, []
        for k in self.priv_keys:
            if k in self.aux_keys:
                _aux_cols += list(range(_off, _off + _priv_dim[k]))
            _off += _priv_dim[k]
        self.aux_size = len(_aux_cols)
        self.aux_index = torch.tensor(_aux_cols, dtype=torch.long, device=dev) if _aux_cols else None
        # Gain log-residuals of the current step, in action units [kp (nu), kd (nu)], read by the gain_prior reward
        # and the gain_state observation. Set in step(); zeros for non-impedance actuations. With
        # gain_tau_act > 0 this holds the realized (lagged) residual.
        self._gain_res = torch.zeros(nworld, 2 * self.nu, device=dev)
        # State of the activation lag: realized log-gain residuals (log units) and setpoint offset (action units).
        self._log_gain_state = torch.zeros(nworld, 2 * self.nu, device=dev)
        self._dq_lag_state   = torch.zeros(nworld, self.nu,     device=dev)
        # Gain and setpoint actions of the previous and current step, read by the regularisation rewards.
        self._prev_gain_action = torch.zeros(nworld, 2 * self.nu, device=dev)
        self._cur_gain_action  = torch.zeros(nworld, 2 * self.nu, device=dev)
        self._cur_dq_action    = torch.zeros(nworld, self.nu, device=dev)
        # Torque excess over ctrl_limit, accumulated over the substeps (only with the sat_clip reward).
        self._track_sat = 'sat_clip' in cfg.get('rewards', {})
        self._sat_excess = torch.zeros(nworld, device=dev)
        # CUDA-graph state: the captured graph and the fixed-address input buffers that are filled at every step.
        self._graph = None
        self._graph_warm = False
        if self.cuda_graph:
            self._g_action = torch.zeros(nworld, self._act_core, device=dev)
            self._g_kp     = torch.zeros(nworld, self.nu, device=dev)
            self._g_kd     = torch.zeros(nworld, self.nu, device=dev)
            self._g_target = torch.zeros(nworld, self.nu, device=dev)
            self._g_qdref  = torch.zeros(nworld, self.nu, device=dev)   # reference joint velocity q̇*
            self._g_ff     = (torch.zeros(nworld, self.nu, device=dev)   # feedforward torque
                              if self.ff_tau_scale != 0.0 else None)
        if self.perturb_bw > 0.0:
            # Current push force (N, world frame) and number of control steps before it is redrawn.
            self._perturb_force = torch.zeros(nworld, 3, device=dev)
            self._perturb_left  = torch.zeros(nworld, dtype=torch.long, device=dev)

    # ── Warp tensor views (zero-copy, on the GPU) ──

    def _qpos(self):  return wp.to_torch(self.wd.qpos)      # (nworld, nq)
    def _qvel(self):  return wp.to_torch(self.wd.qvel)      # (nworld, nv)
    def _ctrl(self):  return wp.to_torch(self.wd.ctrl)      # (nworld, nu)

    def joint_torque(self):
        """(nworld, nj) torque at the actuated joints (N·m).

        Impedance, Fixed-PD and Torque action spaces: the applied ctrl (nj == nu). Muscle action space: the
        generalized actuator force of the muscles and lumbar motors at those joints (qfrc_actuator), with the force
        on the polynomial-coupled slave dofs of each knee folded into that knee, τ_knee + Σ τ_slave · dq_slave/dq_knee.
        This is the torque the reference inverse dynamics is defined on, so the torque metrics of validate.py
        compare like with like."""
        if not self._muscle:
            return self._ctrl()
        qfrc = wp.to_torch(self.wd.qfrc_actuator)                        # (nworld, nv)
        tau = qfrc[:, self.act_vla_t].clone()                             # (nworld, nj)
        if self._mus_couple:
            q = self._qpos()
            for _sd, _k, _qa, _c in self._mus_couple:
                x = q[:, _qa] - self._mus_qpos0[_qa]
                tau[:, _k] += qfrc[:, _sd] * (float(_c[1]) + 2.0 * float(_c[2]) * x + 3.0 * float(_c[3]) * x ** 2
                                              + 4.0 * float(_c[4]) * x ** 3)
        return tau
    @staticmethod
    def _contact_overrides(mj_model, cfg):
        """Deep copy of mj_model with the contact perturbations used for robustness scoring.

        friction_scale        multiplies the sliding friction of every geom (the friction of a contact pair is the
                              max of its two geoms, so it scales too)
        sphere_radius_scale   multiplies the radius of every contact sphere; the centre moves along the foot's local
                              y so that the sole height is unchanged and only the contact patch changes
        disable_contact_geoms list of name substrings; matching spheres get contype = conaffinity = 0
                              (e.g. [midfoot, heel_lat, met3, lattoe] leaves the 4 spheres heel, met1, met5, hallux)"""
        import copy
        m = copy.deepcopy(mj_model)
        fs = float(cfg.get('friction_scale', 1.0))
        rs = float(cfg.get('sphere_radius_scale', 1.0))
        dis = list(cfg.get('disable_contact_geoms', []) or [])
        sph = [g for g in range(m.ngeom) if int(m.geom_type[g]) == 2 and int(m.geom_contype[g]) != 0]   # mjGEOM_SPHERE
        assert sph, 'no contact spheres in the model'
        if fs != 1.0:
            m.geom_friction[:, 0] *= fs
        if rs != 1.0:
            for g in sph:
                r0 = float(m.geom_size[g, 0]); m.geom_size[g, 0] = r0 * rs; m.geom_pos[g, 1] += r0 * rs - r0
        for pat in dis:
            hit = [g for g in sph if pat in m.geom(g).name]
            if not hit:
                raise ValueError(f'disable_contact_geoms: {pat!r} matches no contact sphere')
            for g in hit:
                m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
        print(f'[contact_overrides] friction x{fs}, sphere radius x{rs}, disabled {dis} '
              f'({sum(int(m.geom_contype[g]) == 0 for g in sph)}/{len(sph)} spheres off)', flush=True)
        return m

    def _cfrc(self):  return wp.to_torch(self.wd.cfrc_ext)  # (nworld, nbody, 6)

    def _foot_fz(self):
        """Vertical contact force per foot (N), calcaneus + toes: (nworld, 2), ordered right, left."""
        cfrc = self._cfrc()
        r = cfrc[:, _CALCN_R, 5] + cfrc[:, _TOES_R, 5]
        l = cfrc[:, _CALCN_L, 5] + cfrc[:, _TOES_L, 5]
        return torch.stack([r, l], dim=1)                   # (nworld, 2)

    # ── Observation ──

    def _obs(self):
        """Policy observation (nworld, observation_size): the configured observation keys, concatenated in order,
        with NaN replaced by 0 and values clipped to ±obs_clip."""
        qpos = self._qpos()
        qvel = self._qvel()
        qpos_now, qvel_now = qpos, qvel
        _delay = self.obs_delay_steps > 0
        if _delay:
            # Observation delay: push the current state and read the one from obs_delay_steps calls ago. A new
            # episode (discontinuity of the reference pointer) refills its buffers, so no state leaks across
            # episodes.
            _fresh = (self._frames != self._delay_prev_frame + 1).view(-1, 1, 1)
            self._delay_prev_frame.copy_(self._frames)
            self._delay_q = torch.where(_fresh, qpos.unsqueeze(1).expand_as(self._delay_q),
                                        torch.cat([self._delay_q[:, 1:], qpos.unsqueeze(1)], dim=1))
            self._delay_v = torch.where(_fresh, qvel.unsqueeze(1).expand_as(self._delay_v),
                                        torch.cat([self._delay_v[:, 1:], qvel.unsqueeze(1)], dim=1))
            qpos, qvel = self._delay_q[:, 0], self._delay_v[:, 0]
        parts = []
        for key in self.obs_keys:
            if key == 'proprio':
                parts.append(torch.cat(
                    [qpos[:, self.proprio_idx_t], qvel], dim=1))   # (nworld, nq-2+nv)

            elif key == 'proprio_hist':
                # The previous proprio_hist_frames proprio vectors, oldest first.
                parts.append(self._prop_hist.flatten(1))           # (nworld, k·(nq-2+nv))

            elif key == 'phase':
                ph = self.ref_phase_gpu[self._frames]              # (nworld,)
                parts.append(ph.unsqueeze(1))

            elif key == 'activity':
                parts.append(torch.nn.functional.one_hot(
                    self._ref_act_gpu[self._frames], 7).float())    # (nworld, 7)

            elif key == 'ref_lookahead':
                # Reference qpos at each lookahead offset minus the current qpos. The advance is clamped at the
                # end of the clip.
                left = self.ref_left_gpu[self._frames]             # (nworld,)
                chunks = []
                for k in self.lookahead:
                    advance = torch.clamp(left, max=k)
                    fut = self._frames + advance
                    chunks.append(self.ref_qpos_gpu[fut] - qpos)   # (nworld, nq)
                parts.append(torch.cat(chunks, dim=1))

            elif key == 'kappa':
                # Kinematic contact state: heights (world z) of the calcaneus and toe bodies of both feet. No force
                # and no penetration depth, which would reveal the contact force through the solver parameters.
                xpos = wp.to_torch(self.wd.xpos)                   # (nworld, nbody, 3)
                parts.append(xpos[:, self._ee_ids_t, 2])           # (nworld, 4)

            elif key == 'contact_lookahead':
                # Reference foot kinematics at future offsets: a preview of the upcoming contact, which the policy
                # can use to adapt its impedance ahead of time. Per offset and per foot:
                # [heel_z, toe_z, heel_vz, heel_az, contact_flag].
                _left = self.ref_left_gpu[self._frames]              # (nworld,)
                _chunks = []
                for _k in self.contact_lookahead_offsets:
                    _adv = torch.clamp(_left, max=_k)
                    _fut = self._frames + _adv                       # (nworld,)
                    _fh  = self.ref_foot_h_gpu[_fut]                 # (nworld,4)
                    _vz  = self.ref_calcn_vz_gpu[_fut]               # (nworld,2)
                    _az  = self.ref_calcn_az_gpu[_fut]               # (nworld,2)
                    _cf  = self.ref_cflag_gpu[_fut]                  # (nworld,2)
                    _r = torch.stack([_fh[:,0], _fh[:,1], _vz[:,0], _az[:,0], _cf[:,0]], dim=1)
                    _l = torch.stack([_fh[:,2], _fh[:,3], _vz[:,1], _az[:,1], _cf[:,1]], dim=1)
                    _chunks.append(torch.cat([_r, _l], dim=1))      # (nworld,10)
                parts.append(torch.cat(_chunks, dim=1))             # (nworld,10*n_offsets)

            elif key == 'gain_state':
                # Realized log-gain residuals, in the units of the policy action. With gain_tau_act > 0 they show
                # the policy where its lagged impedance currently is.
                parts.append(self._gain_res)                        # (nworld, 2*nu)

            elif key == 'anthro':
                # Per-body mass fractions of the current subject (they sum to 1), so that one policy can adapt
                # to the body it controls.
                parts.append(self.ref_anthro_gpu[self._frames])     # (nworld, n_bodies)
                if self.anthro_scale:
                    parts.append(self._anthro_scale_w)               # (nworld, 2+nu)

            elif key == 'contact_sim':
                # Realized contact state: per-foot vertical contact force of the simulation (cfrc_ext after the
                # step, in BW, clamped at 0) and calcaneus height. Simulation quantities only: no reference GRF is
                # needed, so the observation is available at deployment.
                _fz = (self._foot_fz() / self.bw_w[:, None]).clamp(min=0.0)   # (nworld, 2)
                _xp = wp.to_torch(self.wd.xpos)                                # (nworld, nbody, 3)
                _hz = _xp[:, self._ee_ids_t[[0, 2]], 2]                        # calcn_r, calcn_l z
                _cs = torch.cat([_fz, _hz], dim=1)                             # (nworld, 4)
                if _delay:                                                     # observation delay
                    self._delay_cs = torch.where(_fresh, _cs.unsqueeze(1).expand_as(self._delay_cs),
                                                 torch.cat([self._delay_cs[:, 1:], _cs.unsqueeze(1)], dim=1))
                    _cs = self._delay_cs[:, 0]
                parts.append(_cs)

            elif key == 'muscle_act':
                # Activation state of the muscles (not delayed by obs_delay_steps).
                parts.append(wp.to_torch(self.wd.act))                         # (nworld, na)

            elif key == 'muscle_state':
                # Muscle proprioception: muscle-tendon length (m), lengthening velocity (m/s) and actuator force
                # (kN, negative = pulling) of the n_muscle tendon actuators, as MuJoCo holds them after the last
                # substep (computed at its start, so one substep old). Not delayed by obs_delay_steps.
                _nm = self.n_muscle
                parts.append(torch.cat([wp.to_torch(self.wd.actuator_length)[:, :_nm],
                                        wp.to_torch(self.wd.actuator_velocity)[:, :_nm],
                                        1e-3 * wp.to_torch(self.wd.actuator_force)[:, :_nm]], dim=1))   # (nworld, 3 na)

            elif key == 'ref_grf':
                # Measured reference GRF (6, BW) at each of grf_lookahead_offsets frames ahead. The advance is
                # clamped at the end of the clip like ref_lookahead; NaN (no force-plate data) → 0.
                _left = self.ref_left_gpu[self._frames]                        # (nworld,)
                _chunks = []
                for _k in self.grf_lookahead_offsets:
                    _fut = self._frames + torch.clamp(_left, max=_k)
                    _chunks.append(torch.nan_to_num(self.ref_grf_gpu[_fut]))   # (nworld, 6)
                parts.append(torch.cat(_chunks, dim=1))                        # (nworld, 6·n)

            elif key in ('ref_grf_kin', 'ref_grf_res'):
                # GRF estimated from the motion alone (ref_grf_kin: physics-based estimate; ref_grf_res: the same
                # plus the fitted residual), in the layout and at the offsets of ref_grf.
                _src = self.ref_grf_kin_gpu if key == 'ref_grf_kin' else self.ref_grf_res_gpu
                _left = self.ref_left_gpu[self._frames]                        # (nworld,)
                _chunks = []
                for _k in self.grf_lookahead_offsets:
                    _fut = self._frames + torch.clamp(_left, max=_k)
                    _chunks.append(_src[_fut])                                 # (nworld, 6)
                _blk = torch.cat(_chunks, dim=1)                               # (nworld, 6·n)
                if key == 'ref_grf_res' and self._grf_res_noise_on:            # training only
                    _blk = _blk + torch.randn_like(_blk) * self.grf_res_obs_noise.repeat(len(self.grf_lookahead_offsets))
                if key == 'ref_grf_res' and self._grf_res_bias_on:
                    _blk = _blk + self._grf_res_bias.repeat(1, len(self.grf_lookahead_offsets))
                parts.append(_blk)

        if self.phase_action:
            # The policy sees where its reference pointer sits relative to the clock.
            parts.append((self._phase_off / float(self.phase_max)).unsqueeze(1))

        if self._prop_hist is not None:
            # Push the current proprio into the history, after the history was read above.
            _cur = torch.cat([qpos_now[:, self.proprio_idx_t], qvel_now], dim=1)
            self._prop_hist = torch.cat([self._prop_hist[:, 1:], _cur.unsqueeze(1)], dim=1)

        obs = torch.cat(parts, dim=1)                              # (nworld, obs_size)
        return torch.clamp(torch.nan_to_num(obs), -self.obs_clip, self.obs_clip)

    def priv(self):
        """Privileged features for the asymmetric critic and the auxiliary head (priv_obs, aux_obs), with the timing
        of _obs(): call after reset() or step(). Returns (nworld, priv_size), or (nworld, 0) when no key is set."""
        parts = []
        for key in self.priv_keys:
            if key == 'ref_grf':
                parts.append(torch.nan_to_num(self.ref_grf_gpu[self._frames]))   # (nworld, 6) BW
            elif key == 'fz_sim':
                F, _ = self._foot_force_cop()
                parts.append((F[..., 2] / self.bw_w[:, None]).clamp(min=0.0))  # (nworld, 2) BW
            elif key == 'frames_left':
                parts.append(self.ref_left_gpu[self._frames].float().unsqueeze(1) / 500.0)
            elif key == 'anthro':
                parts.append(self.ref_anthro_gpu[self._frames])
            elif key == 'phase':
                parts.append(self.ref_phase_gpu[self._frames].unsqueeze(1))
            elif key == 'ref_grf_la':
                _left = self.ref_left_gpu[self._frames]
                for _k in self.grf_lookahead_offsets:
                    _fut = self._frames + torch.clamp(_left, max=_k)
                    parts.append(torch.nan_to_num(self.ref_grf_gpu[_fut]))          # (nworld, 6)
        if not parts:
            return torch.zeros(self.nworld, 0, device=self.device)
        p = torch.cat(parts, dim=1)
        return torch.clamp(torch.nan_to_num(p), -self.obs_clip, self.obs_clip)

    def _load_sigma(self):
        """Per-actuator load gate σ ∈ (0, 1) for scheduled_gains, (nworld, nu), from the simulated foot force of the
        previous step (no reference GRF). Right-leg joints read the right foot, left-leg joints the left foot and
        axial joints the mean of both."""
        F, _ = self._foot_force_cop()                                   # (nworld, 2, 3)
        gfz = (F[..., 2] / self.bw_w[:, None]).clamp(min=0.0)            # (nworld, 2) BW
        gj = torch.where(self._jft > 0, gfz[:, 0:1],
             torch.where(self._jft < 0, gfz[:, 1:2], gfz.mean(1, keepdim=True)))
        return torch.sigmoid(self.grf_kp_alpha * gj + self.grf_kp_beta)  # (nworld, nu)

    def _scheduled_nominal(self):
        """Nominal gains (kp_0, kd_0) blended in log space between the swing and stance values by the measured load
        (scheduled_gains, see __init__)."""
        s = self._load_sigma()
        kp0 = torch.exp((1.0 - s) * self._log_kp_sw + s * self._log_kp_st)
        kd0 = torch.exp((1.0 - s) * self._log_kd_sw + s * self._log_kd_st)
        return kp0, kd0

    # ── Reward ──

    def _imitation_full_reward(self, qpos, qvel, frames):
        """Motion-tracking reward, 0.65·r_pose + 0.10·r_vel + 0.25·r_root, each term an exponential kernel in (0, 1].

        r_pose   angles of the actuated joints and pelvis orientation (as in DeepMimic, the root rotation is part of
                 the pose term)
        r_vel    velocities of the actuated joints
        r_root   pelvis linear velocity. Velocity is tracked instead of position because it does not depend on the
                 body size; position tracking would impose a height offset across subjects with different leg
                 lengths.
        The optional pelvis-drift terms (drift_kw, root_lp_w, root_pos_w) take their weight from these terms, see
        __init__."""
        ref_qp   = self.ref_qpos_gpu[frames][:, self.act_qpa_t]
        ref_qv   = self.ref_qvel_gpu[frames][:, self.act_vla_t]
        ref_vroot = self.ref_qvel_gpu[frames][:, :3]   # pelvis linear velocity
        ref_rot  = self.ref_qpos_gpu[frames][:, 3:6]

        qe      = qpos[:, self.act_qpa_t] - ref_qp
        qde     = qvel[:, self.act_vla_t] - ref_qv
        vroot_e = qvel[:, :3] - ref_vroot
        rot_e   = qpos[:, 3:6] - ref_rot   # tilt/list/rotation, rad
        if self.pose_amp_norm:
            _qn2 = (qe / self.ref_qscale_gpu[frames]) ** 2
            if self.pose_w_t is not None:
                _qn2 = _qn2 * self.pose_w_t
            r_pose = torch.exp(-self.alpha_pose_norm * _qn2.sum(1) - 2.0 * (rot_e ** 2).sum(1))
        else:
            _qe2 = qe ** 2
            if self.pose_w_t is not None:
                _qe2 = _qe2 * self.pose_w_t
            r_pose = torch.exp(-2.0 * (_qe2.sum(1) + (rot_e ** 2).sum(1)))
        _av = self.alpha_vel
        if self._alpha_vel_final is not None:
            _av = _av + (self._alpha_vel_final - _av) * self._train_frac
        r_vel   = torch.exp(-_av * (qde ** 2).sum(1))
        r_root  = torch.exp(-self.alpha_root * (vroot_e ** 2).sum(1))
        if self.drift_kw > 0.0:
            # Pelvis position error: x forward, z lateral (and y, the height, with drift_y).
            drift_e = qpos[:, self._drift_idx] - self.ref_qpos_gpu[frames][:, self._drift_idx]
            r_drift = torch.exp(-self.drift_k * (drift_e ** 2).sum(1))
            w = self.drift_kw
            return (0.65 - 0.5 * w) * r_pose + 0.10 * r_vel + (0.25 - 0.5 * w) * r_root + w * r_drift
        if self.root_lp_w > 0.0 or self.root_pos_w > 0.0:
            # Root-drift terms. Their weight is taken from r_root only; the pose and velocity weights stay.
            w_root, extra = 0.25, 0.0
            if self.root_lp_w > 0.0:
                # EMA of the horizontal (x, z) velocity error, restarted at 0 at every episode start. The start is
                # detected as a discontinuity of the reference pointer, which is exact as long as the pointer
                # advances by one frame per step (i.e. without phase_action).
                _fresh = frames != self._vbar_prev_frame + 1
                self._vbar_err.masked_fill_(_fresh.unsqueeze(1), 0.0)
                self._vbar_prev_frame.copy_(frames)
                self._vbar_err.mul_(1.0 - self._lp_beta).add_(vroot_e[:, [0, 2]], alpha=self._lp_beta)
                self._r_root_lp = torch.exp(-self.alpha_root_lp * (self._vbar_err ** 2).sum(1))
                w_root -= self.root_lp_w
                extra = extra + self.root_lp_w * self._r_root_lp
            if self.root_pos_w > 0.0:
                _dx = qpos[:, [0, 2]] - self.ref_qpos_gpu[frames][:, [0, 2]]
                self._r_root_pos = torch.clamp(1.0 - _dx.norm(dim=1) / self.root_pos_dmax, min=0.0)
                w_root -= self.root_pos_w
                extra = extra + self.root_pos_w * self._r_root_pos
            return 0.65 * r_pose + 0.10 * r_vel + w_root * r_root + extra
        return 0.65 * r_pose + 0.10 * r_vel + 0.25 * r_root

    def _foot_force_cop(self):
        """Per-foot 3D world force (N) and centre of pressure (world x, y, on the plane z = 0) from cfrc_ext.

        cfrc_ext wrenches are expressed about subtree_com[body_rootid], not about the body's own centre of mass
        (xipos). The moment is therefore transported from that point to the world origin before the CoP is taken.
        Returns F (nworld, 2, 3) and cop (nworld, 2, 2), ordered right, left. The CoP is meaningless when the foot
        is unloaded, so callers must gate on the force.
        """
        cfrc = self._cfrc()                                    # (nworld, nbody, 6)
        com  = wp.to_torch(self.wd.subtree_com)[:, self._root_bid]  # (nworld, 3)
        F, tau = [], []
        for ids in ((_CALCN_R, _TOES_R), (_CALCN_L, _TOES_L)):
            f_b   = cfrc[:, ids, 3:6]                          # (nworld, 2, 3)
            t_b   = cfrc[:, ids, 0:3]
            F.append(f_b.sum(1))
            tau.append((t_b + torch.cross(
                com[:, None, :].expand_as(f_b), f_b, dim=2)).sum(1))
        F   = torch.stack(F, dim=1)                            # (nworld, 2, 3)
        tau = torch.stack(tau, dim=1)
        fz  = F[..., 2].clamp(min=1.0)                         # floor of 1 N against division by zero
        cop = torch.stack([-tau[..., 1] / fz, tau[..., 0] / fz], dim=-1)
        return F, cop

    def _grf_cop_reward(self, frames):
        """Per-foot 3D GRF and CoP error against the measurement, stance-gated by the measured vertical force:
        exp(−alpha_f · Σ_feet |ΔF|² − alpha_c · Σ_feet |ΔCoP|²), with forces in BW and the CoP in m.

        The measured GRF is stored per foot as [forward, vertical, right] in BW; in the z-up world this is
        (x, y, z) = [g0, −g2, g1]. The options grf_err_norm and grf_rel rescale the force error (see __init__).
        """
        F_sim, cop_sim = self._foot_force_cop()
        g = self.ref_grf_gpu[frames]                           # (nworld, 6) BW
        F_meas = torch.stack([
            torch.stack([g[:, 0], -g[:, 2], g[:, 1]], dim=1),  # right
            torch.stack([g[:, 3], -g[:, 5], g[:, 4]], dim=1),  # left
        ], dim=1)                                              # (nworld, 2, 3)
        gate_f = F_meas[..., 2] > 0.1                          # (nworld, 2)
        if self.grf_gate_sim:
            gate_f = gate_f | (F_sim[..., 2] / self.bw_w[:, None] > 0.1)
        gate_f = gate_f.float()
        ferr = ((F_sim / self.bw_w[:, None, None] - F_meas) ** 2).sum(-1) * gate_f
        if self.grf_err_norm == 'seg_peak':
            # Error relative to the clip's peak per-foot vertical GRF (squared).
            ferr = ferr / (self.ref_fscale_gpu[frames] ** 2).unsqueeze(1)
        elif self.grf_err_norm == 'seg_range':
            # Error relative to the per-foot range of Fz over the clip (squared). It combines with grf_rel
            # (per-frame level) if both are on.
            ferr = ferr / self.ref_fscale_gpu[frames] ** 2                 # (nworld, 2)
        if self.grf_rel:
            # grf_rel: per-frame relative error, (ΔF / max(Fz_ref, grf_rel_floor))². In absolute BW² the kernel
            # hardly scores a 0.1 BW per-foot error in quiet stance and saturates on a 1.5 BW landing error.
            # Dividing by the per-foot reference Fz (floored, 0.5 BW by default) multiplies the error of a
            # lightly loaded foot by up to 4 and divides a 3 BW landing error by 9.
            ferr = ferr / torch.clamp(F_meas[..., 2], min=self.grf_rel_floor) ** 2

        c = self.ref_cop_gpu[frames]                           # (nworld, 4) world
        cop_meas = torch.stack([c[:, 0:2], c[:, 2:4]], dim=1)  # (nworld, 2, 2)
        if self.cop_foot_frame:
            _xs = wp.to_torch(self.wd.xpos)[:, self._ee_ids_t[[0, 2]], :2]   # (nworld, 2, 2) sim calcn xy
            cop_sim = cop_sim - _xs
            cop_meas = cop_meas - self.ref_calcn_xy_gpu[frames]
        # The CoP is scored only in stance, where the measured CoP is finite and the simulated foot carries more
        # than 0.05 BW.
        finite = torch.isfinite(cop_meas).all(-1).float()
        gate_c = gate_f * finite * (F_sim[..., 2] / self.bw_w[:, None] > 0.05).float()
        cop_err = (cop_sim - torch.nan_to_num(cop_meas)) * gate_c.unsqueeze(-1)  # (nworld, 2, 2)
        cerr = (cop_err ** 2).sum(dim=(1, 2))     # both horizontal axes, summed over the feet

        _af = self.ref_alpha_f_gpu[frames] if self.ref_alpha_f_gpu is not None else self.alpha_f
        if self._alpha_f_final is not None:
            _af = _af + (self._alpha_f_final - _af) * self._train_frac
        return torch.exp(-_af * ferr.sum(1) - self.alpha_c * cerr)

    def _grf_shear_reward(self, frames):
        """Separate term on the horizontal GRF components only (anterior-posterior and medio-lateral),
        exp(−alpha_shear · Σ_feet |ΔF_xy|²) in BW, stance-gated by the measured Fz > 0.1 BW. It weights the shear
        forces independently; in grf_cop they weigh little next to the vertical force."""
        F_sim, _ = self._foot_force_cop()
        g = self.ref_grf_gpu[frames]
        F_meas = torch.stack([
            torch.stack([g[:, 0], -g[:, 2], g[:, 1]], dim=1),  # right foot, world [x, y, z]
            torch.stack([g[:, 3], -g[:, 5], g[:, 4]], dim=1),  # left
        ], dim=1)                                               # (nworld, 2, 3)
        F_sim_bw = F_sim / self.bw_w[:, None, None]
        gate_f   = F_meas[..., 2] > 0.1                        # stance gate on the measured Fz
        if self.grf_gate_sim:
            gate_f = gate_f | (F_sim_bw[..., 2] > 0.1)
        gate_f = gate_f.float()
        shear_err = ((F_sim_bw[..., :2] - F_meas[..., :2]) ** 2).sum(-1) * gate_f
        return torch.exp(-self.alpha_shear * shear_err.sum(1))

    def _impact_reward(self, frames):
        """Penalty on the per-foot vertical GRF above impact_ratio × the peak reference Fz of the clip:
        exp(−alpha_impact · (Σ_feet excess)²), with the excess in BW."""
        fz = self._foot_fz() / self.bw_w[:, None]                          # (nworld, 2) BW
        cap = self.impact_ratio * self.ref_fpeak_gpu[frames]                # (nworld,)
        excess = torch.relu(fz - cap[:, None]).sum(1)
        return torch.exp(-self.alpha_impact * excess ** 2)

    def _contact_match_reward(self, frames):
        """Agreement of the per-foot contact state with the reference contact flag (simulated Fz > 0.1 BW):
        exp(−alpha_ct · Σ_feet |c_sim − c_ref|) ∈ {1, e^−α, e^−2α}. The term is bounded, so an early or late
        landing still changes the reward where the force kernel has saturated."""
        c_sim = (self._foot_fz() / self.bw_w[:, None] > 0.1).float()       # (nworld, 2)
        c_ref = self.ref_cflag_gpu[frames]                                  # (nworld, 2)
        return torch.exp(-self.alpha_ct * (c_sim - c_ref).abs().sum(1))

    def _yaw_reward(self, qpos, frames):
        """exp(−alpha_yaw · Δyaw²) on the pelvis rotation (qpos[5], rad)."""
        e = qpos[:, 5] - self.ref_qpos_gpu[frames][:, 5]
        return torch.exp(-self.alpha_yaw * e ** 2)

    def _gain_prior_reward(self):
        """L2 penalty on the gain log-residuals, which pulls the gains toward their nominal values (residual 0).
        w_reg_swing adds weight in proportion to the fraction of unloaded feet, since the tracking and force
        rewards constrain the gains least in swing. The gate is the contact fraction of both feet, not per leg.
        Returns a penalty (≤ 0)."""
        contact_frac = (self._foot_fz() / self.bw_w[:, None] > 0.1).float().mean(1)  # (nworld,)
        res = self._gain_res
        pen_g = self.w_reg_global * (res ** 2).mean(1)
        pen_s = self.w_reg_swing * (1.0 - contact_frac) * (res ** 2).mean(1)
        return -(pen_g + pen_s)

    def _swing_effort_reward(self, frames):
        """Minimum-effort penalty in swing: exp(−alpha_effort · mean over the gated joints of (τ/τ_lim)²).

        Torques are normalised by the per-joint ctrl_limit, so the penalty is the same at the actuator limit of
        every joint (subtalar at 50 N·m like the ankle at 150 N·m). Gate: reference Fz < 0.02 BW on the joint's
        leg; the lumbar joints are never gated in. The target is zero torque, not the inverse-dynamics torque."""
        ctrl    = self._ctrl()                                       # (nworld, nu)
        g       = torch.nan_to_num(self.ref_grf_gpu[frames])        # (nworld, 6) BW
        swing_r = (g[:, _GRF_FZ_COLS[0]] < 0.02).float()[:, None]  # (nworld, 1)
        swing_l = (g[:, _GRF_FZ_COLS[1]] < 0.02).float()[:, None]  # (nworld, 1)
        gate    = (swing_r * self._leg_r_mask.float()
                   + swing_l * self._leg_l_mask.float())            # (nworld, nu)
        norm_sq = (ctrl / self.ctrl_limit_t) ** 2                   # (nworld, nu) in [0, 1], 1 at the limit
        sq      = norm_sq * gate
        denom   = gate.sum(1).clamp(min=1.0)
        return torch.exp(-self.alpha_effort * sq.sum(1) / denom)

    def _gain_smooth_reward(self):
        """Penalises fast changes of the log-gain actions between consecutive steps:
        exp(−alpha_smooth · mean squared change). With alpha_smooth = 1 the reward is exp(−1) ≈ 0.37 at a unit
        mean squared change. Smooth gains give a smooth control law, hence smooth torques and forces."""
        diff = self._cur_gain_action - self._prev_gain_action  # (nworld, 2*nu)
        return torch.exp(-self.alpha_smooth * (diff ** 2).mean(1))

    def _kd_floor_reward(self):
        """One-sided penalty on a commanded kd below nominal (log-residual a_kd < 0):
        exp(−alpha_kdfloor · mean relu(−a_kd)²). It keeps effort penalties from removing the velocity damping.
        There is no gate, so kd is held at or above nominal in stance as well as in swing."""
        a_kd = self._cur_gain_action[:, self.nu:]        # (nworld, nu)
        violation = torch.clamp(-a_kd, min=0.0)         # > 0 only below nominal
        return torch.exp(-self.alpha_kdfloor * (violation ** 2).mean(1))

    def _swing_dq_reward(self, frames):
        """Penalty on the setpoint-offset action in swing: exp(−alpha_dq · mean over the gated joints of a_δq²).

        Without it, the swing setpoint can sit far from the reference while the torque saturates at ctrl_limit.
        With the offset near zero, the swing law reduces to PD tracking of the reference at the commanded gains.
        The term uses no inverse-dynamics torque. Gate: reference Fz < 0.02 BW on the joint's leg. The stance
        offset is the means of force control and is never penalised."""
        g       = torch.nan_to_num(self.ref_grf_gpu[frames])
        swing_r = (g[:, _GRF_FZ_COLS[0]] < 0.02).float()[:, None]
        swing_l = (g[:, _GRF_FZ_COLS[1]] < 0.02).float()[:, None]
        gate    = (swing_r * self._leg_r_mask.float()
                   + swing_l * self._leg_l_mask.float())
        sq      = (self._cur_dq_action ** 2) * gate
        denom   = gate.sum(1).clamp(min=1.0)
        return torch.exp(-self.alpha_dq * sq.sum(1) / denom)

    def _muscle_effort_reward(self):
        """Activation effort (rewards: {muscle_effort: w}, actuation: muscle only): −mean activation over the
        muscles, in [−1, 0]. Without such a cost, nothing separates the low activation that the reference torques
        require from heavy co-contraction (Kinesis uses an L1 + L2 activation term for the same reason)."""
        if not self._muscle:
            raise ValueError('rewards.muscle_effort needs actuation: muscle')
        return -wp.to_torch(self.wd.act)[:, :self.n_muscle].mean(dim=1)

    def _sat_clip_reward(self):
        """Saturation penalty on the torque before the clamp:
        exp(−alpha_sat_clip · mean over substeps and joints of relu(|τ_raw|/τ_lim − 1)²).

        The excess is exactly zero whenever every commanded torque is realizable, so the term does not trade
        against tracking or force accuracy. It only breaks the tie between commands that the clamp maps to the
        same torque. It is defined by the actuator limits alone, with no gait, contact or subject knowledge."""
        return torch.exp(-self.alpha_sat_clip * self._sat_excess)

    def _ee_reward(self, qpos, frames):
        """End-effector term: exp(−alpha_ee · Σ |Δ(p_foot − p_pelvis)|²) over the calcaneus and toe bodies of both
        feet, in world axes (m). Being relative to the pelvis, it is invariant to pelvis drift, but unlike the
        joint-angle pose term it is sensitive to yaw."""
        p_sim = (wp.to_torch(self.wd.xpos)[:, self._ee_ids_t]
                 - (qpos[:, :3] @ self._root_AT_t)[:, None])                     # (nworld,4,3)
        ref_q = self.ref_qpos_gpu[frames]
        p_ref = self.ref_xpos_gpu[frames] - (ref_q[:, :3] @ self._root_AT_t)[:, None]
        return torch.exp(-self.alpha_ee * ((p_sim - p_ref) ** 2).sum(dim=(1, 2)))

    def set_training_progress(self, frac: float):
        """Called by ppo.py at every update with steps_done / total_steps ∈ [0, 1]. Drives the schedules of the
        reward weights (rewards_schedule) and kernel scales (alpha_vel_final, alpha_f_final)."""
        self._train_frac = min(1.0, max(0.0, frac))

    def _reward_weight(self, name: str, base_weight: float) -> float:
        """Weight of reward `name` at the current training progress: linear interpolation from base_weight to
        rewards_schedule[name] if the schedule lists it, else base_weight."""
        sched = self.cfg.get('rewards_schedule', {})
        final = sched.get(name)
        if final is None:
            return base_weight
        return base_weight + (float(final) - base_weight) * self._train_frac

    def _compute_reward(self, qpos, qvel, frames):
        """Weighted sum of the reward terms listed in cfg['rewards'], evaluated against reference frame `frames`.
        Returns (total (nworld,), {'reward_<name>': per-term value (nworld,)})."""
        rewards_cfg = self.cfg['rewards']
        total = torch.zeros(self.nworld, dtype=torch.float32, device=self.device)
        metrics = {}
        for name, weight in rewards_cfg.items():
            if name == 'imitation_full':
                r = self._imitation_full_reward(qpos, qvel, frames)
                if self.root_lp_w > 0.0:             # diagnostics, logged like every reward_<name>
                    metrics['reward_root_lp'] = self._r_root_lp
                if self.root_pos_w > 0.0:
                    metrics['reward_root_pos'] = self._r_root_pos
            elif name == 'grf_cop':
                r = self._grf_cop_reward(frames)
            elif name == 'grf_shear':
                r = self._grf_shear_reward(frames)
            elif name == 'impact':
                r = self._impact_reward(frames)
            elif name == 'contact_match':
                r = self._contact_match_reward(frames)
            elif name == 'yaw':
                r = self._yaw_reward(qpos, frames)
            elif name == 'ee':
                r = self._ee_reward(qpos, frames)
            elif name == 'swing_effort':
                r = self._swing_effort_reward(frames)
            elif name == 'gain_smooth':
                r = self._gain_smooth_reward()
            elif name == 'swing_dq':
                r = self._swing_dq_reward(frames)
            elif name == 'kd_floor':
                r = self._kd_floor_reward()
            elif name == 'sat_clip':
                r = self._sat_clip_reward()
            elif name == 'gain_prior':
                r = self._gain_prior_reward()
            elif name == 'muscle_effort':
                r = self._muscle_effort_reward()
            else:
                raise ValueError(f'Unknown reward: {name!r}')
            metrics[f'reward_{name}'] = r
            total = total + self._reward_weight(name, float(weight)) * r
        return total, metrics

    # ── Reference state initialization (RSI) ──

    def _sample_frames(self, world_idx, balanced=False):
        """Random start frames for the given worlds (long tensor of world ids), drawn among the start frames of
        each world's own subject: a world carries its subject's model parameters, so its episodes must replay that
        subject's clips. Single-subject environments take the same path with one range for all worlds.

        balanced=True (training resets in _auto_reset only): weighted draw within the subject, with the cumulative
        weights of rsi_activity_balance or rsi_fail_weight. Otherwise the draw is uniform over the start frames."""
        s = self._world_subj[world_idx]                            # (n,)
        u = torch.rand(len(world_idx), device=self.device)
        if balanced and (self.rsi_activity_balance or self.rsi_fail_weight > 0.0):
            # The failure-weighted cumulative (refreshed in step()) replaces the static activity-balanced one.
            _cw = self._rsi_cw_dyn if self.rsi_fail_weight > 0.0 else self._rsi_cw
            v = s.to(torch.float64) + u.to(torch.float64) * (1.0 - 1e-9)
            r = torch.searchsorted(_cw, v.contiguous())            # global start index
            r = torch.minimum(torch.maximum(r, self._starts_ptr[s]),
                              self._starts_ptr[s + 1] - 1)
            return self.ref_starts_gpu[r]
        cnt = self._starts_ptr[s + 1] - self._starts_ptr[s]        # (n,)
        r   = torch.minimum((u * cnt).long(), cnt - 1)
        return self.ref_starts_gpu[self._starts_ptr[s] + r]        # (n,) frames

    def _apply_resync(self):
        """phase_resync: the per-foot contact transitions of the step just simulated (hysteresis on the simulated
        Fz) move the reference pointer to the nearest reference event of that foot within ±phase_max frames in the
        same clip (transitions on both feet → mean shift). Bounds as in step(): offset within ±phase_max, pointer
        never before the first frame of the episode nor past the end of the clip. Fixed-shape tensor operations
        without host synchronisation, run outside the physics graph."""
        fz = self._foot_fz() / self.bw_w[:, None]                                    # (nworld, 2) BW
        on_new = torch.where(self._foot_on, fz > self.resync_fz_off, fz > self.resync_fz_on)
        td = on_new & ~self._foot_on
        to = self._foot_on & ~on_new
        self._foot_on = on_new
        f   = self._frames
        tab = self._resync_tab[f].long()                                             # (nworld, 4)
        ev  = torch.stack([td[:, 0], to[:, 0], td[:, 1], to[:, 1]], dim=1)          # (nworld, 4)
        valid = ev & (tab >= 0)
        delta = (tab - f.unsqueeze(1)).float() * valid.float()
        d = delta.sum(1) / valid.float().sum(1).clamp(min=1.0)
        off = (self._phase_off + d).clamp(-float(self.phase_max), float(self.phase_max))
        off = torch.maximum(off, -self._ep_step.float())
        off = torch.minimum(off, self.ref_left_gpu[self._frames_true].float())
        self._phase_off = off
        self._frames = self._frames_true + torch.round(off).long()

    def _refresh_fail_weights(self):
        """rsi_fail_weight: rebuild the per-subject cumulative start-frame weights from the decayed per-clip fall
        counts, w_start = base × (1 + w · (falls + 1) / (episodes + 2)). Block s lives in (s, s+1], as for
        rsi_activity_balance, so one searchsorted on (s + u) lands inside the world's subject. The counts are
        then decayed by rsi_fail_decay."""
        rate = (self._fail_cnt + 1.0) / (self._ep_cnt + 2.0)                          # (n_clips,)
        w  = self._rsi_w0 * (1.0 + self.rsi_fail_weight * rate[self._start_seg].double())
        cw = torch.cumsum(w, 0)
        p0, p1 = self._starts_ptr[:-1], self._starts_ptr[1:] - 1
        base = cw[p0] - w[p0]
        tot  = (cw[p1] - base).clamp(min=1e-12)
        s = self._start_subj
        self._rsi_cw_dyn = s.double() + (cw - base[s]) / tot[s]                        # (n_starts,)
        self._fail_cnt.mul_(self.rsi_fail_decay)
        self._ep_cnt.mul_(self.rsi_fail_decay)

    def _write_ref_state(self, env_mask, frames, carry_gains=False, noise=False):
        """Overwrite qpos and qvel with the reference state of `frames`, and zero ctrl, for the worlds where env_mask
        is True; reset the per-episode buffers of those worlds.

        `frames` is (nworld,), a candidate frame for every world, and all writes are masked blends. Boolean-index
        writes (`x[mask] = y`) call nonzero() internally, a device-to-host synchronisation that stalls the kernel
        launch queue at every control step.
        carry_gains=True keeps the state of the gain and setpoint lags across the reset. noise=True adds the
        training-only start-state perturbations (rsi_noise_qpos, rsi_noise_qvel, cp_rsi_scale).
        """
        m = env_mask.unsqueeze(1)
        qpos_t = self._qpos()
        qvel_t = self._qvel()
        ctrl_t = self._ctrl()
        qpos_t.copy_(torch.where(m, self.ref_qpos_gpu[frames], qpos_t))
        qvel_t.copy_(torch.where(m, self.ref_qvel_gpu[frames], qvel_t))
        if noise and self.rsi_noise_qpos > 0.0:      # training resets only
            _nq = torch.randn_like(qpos_t) * self._rsi_qpos_scale
            qpos_t.add_(torch.where(m, _nq, torch.zeros_like(_nq)))
        if noise and self.rsi_noise_qvel > 0.0:
            _nv = torch.randn_like(qvel_t) * self.rsi_noise_qvel
            qvel_t.add_(torch.where(m, _nv, torch.zeros_like(_nv)))
        if noise and self.cp_rsi_scale > 0.0:        # root velocity drawn uniformly in a disc
            _th = torch.rand(self.nworld, device=qvel_t.device) * 6.283185307179586
            _r  = torch.sqrt(torch.rand(self.nworld, device=qvel_t.device)) * self._cp_rsi_v
            _dv = torch.zeros_like(qvel_t)
            _dv[:, self._cp_rsi_dof[0]] = _r * torch.cos(_th)
            _dv[:, self._cp_rsi_dof[1]] = _r * torch.sin(_th)
            if self.cp_rsi_ang > 0.0 and self._cp_rsi_rot:
                _dv[:, self._cp_rsi_rot] = torch.randn(
                    self.nworld, len(self._cp_rsi_rot), device=qvel_t.device) * self.cp_rsi_ang
            qvel_t.add_(torch.where(m, _dv, torch.zeros_like(_dv)))
        ctrl_t.masked_fill_(m, 0.0)
        if getattr(self, '_prop_hist', None) is not None:   # constant history at the episode start
            _cur = torch.cat([qpos_t[:, self.proprio_idx_t], qvel_t], dim=1)
            self._prop_hist = torch.where(m.unsqueeze(2),
                                          _cur.unsqueeze(1).expand_as(self._prop_hist),
                                          self._prop_hist)
        self._frames = torch.where(env_mask, frames, self._frames)
        if self._warp_ptr:                           # a new episode starts with pointer = clock
            self._frames_true = torch.where(env_mask, frames, self._frames_true)
            self._phase_off.masked_fill_(env_mask, 0.0)
            self._ep_step.masked_fill_(env_mask, 0)
        if self.phase_resync:                        # initial contact state = the reference's
            self._foot_on = torch.where(m, self.ref_cflag_gpu[frames] > 0.5, self._foot_on)
        if self.rsi_fail_weight > 0.0:               # clip to which the episode's outcome is attributed
            self._ep_seg = torch.where(env_mask, self._seg_gpu[frames].long(), self._ep_seg)
        if not carry_gains:
            self._log_gain_state.masked_fill_(m, 0.0)
            self._dq_lag_state.masked_fill_(m, 0.0)
        if self.perturb_bw > 0.0:
            # New episode: clear the push; a new one is drawn at the next step.
            self._perturb_force.masked_fill_(m, 0.0)
            self._perturb_left.masked_fill_(env_mask, 0)

    # ── Reset ──

    def reset(self):
        """Reset all environments to random reference start frames. Returns the initial obs
        (nworld, observation_size)."""
        frames = self._sample_frames(
            torch.arange(self.nworld, device=self.device))
        mask   = torch.ones(self.nworld, dtype=torch.bool, device=self.device)
        # Start-state noise is applied in _auto_reset only. reset() runs once at the start of training and once
        # per in-loop evaluation, which must start from the exact reference state so that the evaluation reward
        # stays comparable across runs.
        self._write_ref_state(mask, frames)
        if self._muscle:
            wp.to_torch(self.wd.act).zero_()                      # muscle activations at rest
        self._mjwarp.forward(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)
        return self._obs()

    def reset_to(self, frame):
        """Deterministic reset at absolute reference frame(s), used for validation. Returns the obs.

        frame: int → all worlds at that frame; (nworld,) long tensor → per-world frames (batched validation of
        several clips).
        """
        if torch.is_tensor(frame):
            frames = frame.to(self.device, dtype=torch.long)
        else:
            frames = torch.full((self.nworld,), int(frame), dtype=torch.long,
                                device=self.device)
        mask = torch.ones(self.nworld, dtype=torch.bool, device=self.device)
        self._write_ref_state(mask, frames)
        if self._muscle:
            wp.to_torch(self.wd.act).zero_()                      # muscle activations at rest
        self._mjwarp.forward(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)
        return self._obs()

    def _auto_reset(self, done_mask):
        """In-place reset of the finished worlds to new reference start frames; runs forward() for all worlds.

        Branchless: a candidate start frame is sampled for every world and blended in by the mask, with no
        nonzero() and no host synchronisation. With thousands of worlds, some world finishes at essentially every
        step, so the unconditional forward() is not extra work. The random draws are made for all nworld worlds
        at every step, not only for the finished ones.
        """
        self._prev_gain_action.masked_fill_(done_mask.unsqueeze(1), 0.0)
        if self._grf_res_bias_on:                                 # new estimate bias for each episode
            self._grf_res_bias = torch.where(done_mask.unsqueeze(1),
                                             torch.randn_like(self._grf_res_bias) * self.grf_res_obs_bias,
                                             self._grf_res_bias)
        frames = self._sample_frames(torch.arange(self.nworld, device=self.device),
                                     balanced=True)               # weighted draw: training resets only
        self._write_ref_state(done_mask, frames, carry_gains=True, noise=True)
        if self._muscle:
            # Muscle activations are episode state like qpos: the reset worlds restart at rest.
            wp.to_torch(self.wd.act).masked_fill_(done_mask.unsqueeze(1), 0.0)
        # forward() runs for all worlds. The state of the worlds that continue is unchanged, so recomputing
        # their kinematics is harmless.
        self._mjwarp.forward(self.wm, self.wd)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)

    # ── Physics substeps (eager or CUDA graph) ──

    def _substeps_body(self, action, kp, kd, target, qpos_t, qvel_t, ctrl_t,
                       qd_ref=None, ff=None, root_ref=None):
        """n_substeps × (control law → torque clamp → mjwarp.step), then rne_postconstraint (contact forces).

        This is the only code that advances the physics. The CUDA-graph path records exactly this function, so
        eager and graph execution run the same operations.
        kp, kd, target: (nworld, nu) gains and setpoint, held across the substeps (None for torque and muscle).
            The PD torque kp·(target − q) − kd·q̇ is recomputed from the current state at every substep
            (explicit PD).
        qpos_t, qvel_t, ctrl_t: the Warp views, created by the caller and never inside a capture (the torch–Warp
            handshake synchronises streams).
        qd_ref (damp_ref_vel): reference joint velocity q̇*, held across the substeps; None → damping −kd·q̇.
        ff (ff_tau_scale): feedforward torque per actuator (N·m), added to the PD torque before the clamp;
            None → no feedforward.
        root_ref (root_anchor_w): reference root state (q₆, q̇₆) for the diagnostic root spring-damper; None → off.
        """
        if self._track_sat:
            self._sat_excess.zero_()
        if root_ref is not None:
            # View created outside any capture (this path is eager only). The accumulator restarts at every
            # control step.
            qfrc_t = wp.to_torch(self.wd.qfrc_applied)                 # (nworld, nv)
            _anchor_acc = torch.zeros_like(self._root_anchor_last)
        for _ in range(self.n_substeps):
            if root_ref is not None:
                _f6 = (self._anchor_kp * (root_ref[:, :6] - qpos_t[:, :6])
                       + self._anchor_kd * (root_ref[:, 6:] - qvel_t[:, :6]))
                qfrc_t[:, :6] = _f6
                _anchor_acc += _f6
            if self._muscle:
                # Muscle: excitation u = (a + 1) / 2 ∈ [0, 1] for the tendon actuators (MuJoCo's muscle activation
                # dynamics run inside mjwarp.step) and torque_scale·a, clamped at ctrl_limit, for the 3 lumbar
                # motors.
                _nm = self.n_muscle
                ctrl = torch.cat([(0.5 * (action[:, :_nm] + 1.0)).clamp(0.0, 1.0),
                                  (self.torque_scale * action[:, _nm:]).clamp(-self._lumbar_cl_t, self._lumbar_cl_t)],
                                 dim=1)
            elif self.actuation == 'torque':
                ctrl = self.torque_scale * action
            else:
                qv = qvel_t[:, self.act_vla_t]
                if qd_ref is not None:
                    qv = qv - qd_ref                 # −kd·(q̇ − q̇*) = kd·(q̇* − q̇)
                ctrl = (kp * (target - qpos_t[:, self.act_qpa_t]) - kd * qv)
                if ff is not None:
                    ctrl = ctrl + ff                # feedforward torque, before the clamp
            if self._track_sat:
                _exc = (ctrl.abs() / self.ctrl_limit_t - 1.0).clamp(min=0.0)
                self._sat_excess += (_exc ** 2).mean(1) / self.n_substeps
            if not self._muscle:
                ctrl = ctrl.clamp(-self.ctrl_limit_t, self.ctrl_limit_t)
            ctrl_t.copy_(ctrl)                                    # writes into wd.ctrl
            self._mjwarp.step(self.wm, self.wd)                  # advances qpos / qvel in place
        if root_ref is not None:
            self._root_anchor_last = _anchor_acc / self.n_substeps   # (nworld, 6) N / N·m
            import os as _os
            if _os.environ.get('IM_ANCHOR_DEBUG'):
                # Debug print for the first steps of world 0: anchor force, root error and state health.
                self._dbg_n = getattr(self, '_dbg_n', 0) + 1
                if self._dbg_n <= 12:
                    _q0, _v0 = qpos_t[0, :6], qvel_t[0, :6]
                    print(f'[anchor-dbg] step {self._dbg_n}: f6={self._root_anchor_last[0].tolist()} '
                          f'err6={(root_ref[0, :6] - _q0).tolist()} '
                          f'verr6={(root_ref[0, 6:] - _v0).tolist()} '
                          f'kp6={self._anchor_kp[0].tolist()} '
                          f'max|qvel|={float(qvel_t[0].abs().max()):.2f} '
                          f'finite={bool(torch.isfinite(qpos_t[0]).all() and torch.isfinite(qvel_t[0]).all())} '
                          f'pelv_y={float(qpos_t[0, 1]):.3f} ctrl_max={float(ctrl_t[0].abs().max()):.0f}',
                          flush=True)
        self._mjwarp.rne_postconstraint(self.wm, self.wd)

    def _substeps_graph(self, action, kp, kd, target, qd_ref=None, ff=None):
        """Replay the captured substep block; the capture happens on the second call.

        Call 1 runs eagerly, because Warp must not load its modules inside a capture. Call 2 captures: torch owns
        the capture (with a private allocator pool for the torch temporaries) and Warp joins on the same stream
        through ScopedCapture(external=True). Eager code runs on the default stream, which torch and Warp share,
        so replaying on the current stream keeps the ordering with everything around it. The inputs are copied
        into fixed buffers, so that replays read stable addresses.
        """
        self._g_action.copy_(action)
        if kp is not None:
            self._g_kp.copy_(kp)
            self._g_kd.copy_(kd)
            self._g_target.copy_(target)
        if qd_ref is not None:
            self._g_qdref.copy_(qd_ref)
        if ff is not None:
            self._g_ff.copy_(ff)
        if self._graph is not None:
            self._graph.replay()
            return
        # The views are stable addresses into Warp memory. They are created outside any capture, because
        # wp.to_torch performs a stream handshake with torch.
        args = (self._g_action, self._g_kp, self._g_kd, self._g_target,
                self._qpos(), self._qvel(), self._ctrl(),
                self._g_qdref if qd_ref is not None else None,
                self._g_ff if ff is not None else None)
        if not self._graph_warm:
            self._graph_warm = True
            self._substeps_body(*args)
            return
        s  = torch.cuda.Stream(device=self.device)
        ws = wp.stream_from_torch(s)
        s.wait_stream(torch.cuda.current_stream(self.device))
        g = torch.cuda.CUDAGraph()
        # ScopedStream must be entered before the capture begins: its enter and exit synchronisations record
        # events on the default stream, which is fine outside a capture and fatal inside (Warp error 905,
        # "dependency on uncaptured work").
        with wp.ScopedStream(ws):
            with torch.cuda.graph(g, stream=s):
                with wp.ScopedCapture(stream=ws, external=True):
                    self._substeps_body(*args)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self._graph = g
        self._graph.replay()

    # ── Step ──

    def step(self, action: torch.Tensor):
        """
        Advance every world by one control step (n_substeps physics steps) toward the next reference frame.

        action: (nworld, action_size) float32 GPU tensor in (−1, 1), in the layout of the actuation. For impedance it
            is [a_kp (nu), a_kd (nu), a_δq (nu)], with gains kp = kp_0·exp(gain_log_scale·a_kp) and
            kd = kd_0·exp(gain_log_scale_kd·a_kd), both after the optional lag gain_tau_act, and setpoint
            q_cmd = q_ref(t+1) + action_scale·a_δq.
        Returns obs, reward, done, info:
            obs     (nworld, observation_size); for a world that finished, the first observation of its new episode
                    (when auto_reset is on)
            reward  (nworld,), computed on the state reached by this step, before any reset
            done    (nworld,) float, 1 after a fall or at the end of the clip
            info    dict: 'time_out' / 'truncation' (end of the clip without a fall), the per-term rewards
                    'reward_<name>' and, if configured, 'priv'
        """
        qpos_t = self._qpos()    # zero-copy views of the Warp data
        qvel_t = self._qvel()
        ctrl_t = self._ctrl()

        # Next reference frame (clamped at the last frame of the reference).
        if self.phase_action:
            # phase_action: the last action dimension moves a bounded offset of the reference pointer. Bounds:
            # ±phase_max frames, never before the first frame of the episode (−(steps so far + 1)) and never
            # past the end of the clip (frames left on the clock). Truncation uses the clock (trunc_frames);
            # everything else uses the shifted pointer.
            a_phi  = action[:, self._act_core]
            action = action[:, :self._act_core]
            ft_next = torch.clamp(self._frames_true + 1, max=self.ref.n_frames - 1)
            off = (self._phase_off + self.phase_rate * a_phi).clamp(
                -float(self.phase_max), float(self.phase_max))
            off = torch.maximum(off, -(self._ep_step + 1).float())
            off = torch.minimum(off, self.ref_left_gpu[ft_next].float())
            self._phase_off   = off
            self._frames_true = ft_next
            frame_next   = ft_next + torch.round(off).long()
            trunc_frames = ft_next
        elif self.phase_resync:
            # phase_resync: pointer = clock + the offset set by the last contact-event re-synchronisation,
            # bounded as for phase_action (never before the first frame of the episode, never past the clip end).
            ft_next = torch.clamp(self._frames_true + 1, max=self.ref.n_frames - 1)
            off = torch.maximum(self._phase_off, -(self._ep_step + 1).float())
            off = torch.minimum(off, self.ref_left_gpu[ft_next].float())
            self._phase_off   = off
            self._frames_true = ft_next
            frame_next   = ft_next + torch.round(off).long()
            trunc_frames = ft_next
        else:
            frame_next   = torch.clamp(self._frames + 1, max=self.ref.n_frames - 1)
            trunc_frames = frame_next
        ref_qpos_next = self.ref_qpos_gpu[frame_next]             # (nworld, nq)

        # Turn the action into the per-substep control law. Gains and setpoints are held constant across the
        # substeps; the law is re-evaluated with the current state at each substep.
        if self.actuation == 'impedance':
            nu = self.nu
            a_kp, a_kd, a_dq = action[:, :nu], action[:, nu:2*nu], action[:, 2*nu:]
            # Nominal gains kp_0, kd_0 of this step: load-scheduled, GRF-gated or constant.
            if self.scheduled_gains:
                # Swing and stance values blended by the measured load.
                _kp0, _kd0 = self._scheduled_nominal()
            elif self.grf_gate_kp:
                # GRF gate: per leg, σ scales kp_0 and √σ scales kd_0, which brings the kd of the unloaded leg
                # under the discrete bound 2·M_jj/h (a foot in contact tolerates the nominal kd).
                if self.grf_gate_source == 'sim':
                    # Reactive gate: simulated Fz from the cfrc_ext of the previous step (one-frame lag). It
                    # needs no reference GRF at inference.
                    _F_sim, _ = self._foot_force_cop()           # (nworld, 2, 3)
                    _gfz = (_F_sim[..., 2] / self.bw_w[:, None]).clamp(min=0.0)  # (nworld,2) BW
                else:
                    _gfz = self.ref_grf_gpu[self._frames][:, self._grf_cols_t]   # (nworld,2) R/L
                _gj  = torch.where(self._jft > 0, _gfz[:, 0:1],
                        torch.where(self._jft < 0, _gfz[:, 1:2],
                        _gfz.mean(1, keepdim=True)))                              # (nworld,nu)
                _sig  = torch.sigmoid(self.grf_kp_alpha * _gj + self.grf_kp_beta)
                _kp0  = self.kp_t * _sig
                _kd0  = self.kd_t * _sig.sqrt()
            else:
                _kp0, _kd0 = self.kp_t, self.kd_t
            if self.gain_tau_act > 0.0:
                # First-order activation lag on the log-gains: the policy commands a target residual and the
                # realized gains follow it with time constant gain_tau_act, which keeps the gains continuous in
                # time, as muscle activation is.
                beta_g = 1.0 - float(np.exp(-self.ctrl_dt / self.gain_tau_act))
                _gls_kd = self.gain_log_scale_kd                   # None → shared scale
                if _gls_kd is None:
                    target_log = self.gain_log_scale * torch.cat([a_kp, a_kd], dim=1)
                else:                                              # kd on its own range
                    target_log = torch.cat([self.gain_log_scale * a_kp, _gls_kd * a_kd], dim=1)
                self._log_gain_state += beta_g * (target_log - self._log_gain_state)
                lg = self._log_gain_state
                kp = _kp0 * torch.exp(lg[:, :nu])
                kd = _kd0 * torch.exp(lg[:, nu:])
                if _gls_kd is None:
                    self._gain_res = (lg / self.gain_log_scale).detach()
                else:
                    self._gain_res = torch.cat([lg[:, :nu] / self.gain_log_scale,
                                                lg[:, nu:] / _gls_kd], dim=1).detach()
            else:
                _gls_kd = self.gain_log_scale if self.gain_log_scale_kd is None else self.gain_log_scale_kd
                kp = _kp0 * torch.exp(self.gain_log_scale * a_kp)
                kd = _kd0 * torch.exp(_gls_kd * a_kd)
                self._gain_res = torch.cat([a_kp, a_kd], dim=1).detach()
            if self.kd_crit_t is not None:
                # Hard caps: kd first (the binding bound), then the kd-dependent kp bound.
                kd = kd.clamp(max=self.kd_crit_t)
                kp = torch.minimum(kp, self._kp_cap_margin
                                   * (self._kp_cap_4mh2 - self._kp_cap_2oh * kd))
            if self.dq_tau_act > 0.0:
                # First-order lag on the setpoint offset.
                beta_dq = 1.0 - float(np.exp(-self.ctrl_dt / self.dq_tau_act))
                self._dq_lag_state += beta_dq * (a_dq - self._dq_lag_state)
                a_dq = self._dq_lag_state
            if self.grf_gate_dq:
                # Setpoint-offset gate: the offset is scaled by a sigmoid of the load on the joint's leg.
                if self.grf_gate_source == 'sim':
                    _F_dq, _ = self._foot_force_cop()
                    _gfz_dq = (_F_dq[..., 2] / self.bw_w[:, None]).clamp(min=0.0)
                else:
                    _gfz_dq = self.ref_grf_gpu[self._frames][:, self._grf_cols_t]
                _gj_dq = torch.where(self._jft > 0, _gfz_dq[:, 0:1],
                         torch.where(self._jft < 0, _gfz_dq[:, 1:2],
                         _gfz_dq.mean(1, keepdim=True)))
                a_dq = a_dq * torch.sigmoid(self.grf_dq_alpha * _gj_dq + self.grf_dq_beta)
            # Setpoint: reference pose of the next frame plus the scaled offset.
            target = ref_qpos_next[:, self.act_qpa_t] + self.action_scale_t * a_dq
            self._cur_gain_action = torch.cat([a_kp, a_kd], dim=1).detach()
            self._cur_dq_action   = a_dq.detach()
        elif self.actuation in ('torque', 'muscle'):
            pass
        else:  # pd_fixed
            if self.scheduled_gains:
                kp, kd = self._scheduled_nominal()      # load-scheduled gains, no learned residual
            else:
                kp, kd = self.kp_t, self.kd_t
            target = (ref_qpos_next[:, self.act_qpa_t]
                      + self.action_scale_t * action)             # (nworld, nu)

        if self.perturb_bw > 0.0:
            # Push perturbation: redraw the expired forces and write them into xfrc_applied ([force(3), torque(3)],
            # world frame) at the root (pelvis) body. The redraw is fixed-shape, without `if renew.any()` or
            # boolean indexing, which would force a host synchronisation.
            self._perturb_left -= 1
            renew = self._perturb_left <= 0                                        # (nworld,)
            dirn = torch.randn(self.nworld, 3, device=self.device)
            dirn = dirn / dirn.norm(dim=1, keepdim=True).clamp(min=1e-6)
            mag  = torch.rand(self.nworld, device=self.device) * self.perturb_bw * self.bw_w
            if self.perturb_duty < 1.0:
                mag = mag * (torch.rand(self.nworld, device=self.device) < self.perturb_duty).float()
            self._perturb_force = torch.where(renew[:, None], dirn * mag[:, None], self._perturb_force)
            self._perturb_left = torch.where(
                renew, torch.full_like(self._perturb_left,
                                       max(1, int(round(self.perturb_period_s / self.ctrl_dt)))),
                self._perturb_left)
            xfrc_t = wp.to_torch(self.wd.xfrc_applied)
            xfrc_t[:, self._root_bid, :3] = self._perturb_force

        if self.actuation in ('torque', 'muscle'):
            kp = kd = target = None
        # Reference joint velocity for velocity-error damping (None → damping −kd·q̇).
        qd_ref = (self.ref_qvel_gpu[frame_next][:, self.act_vla_t]
                  if (self.damp_ref_vel and self.actuation != 'torque') else None)
        # Feedforward inverse-dynamics torque of the frame being tracked (None → off).
        ff = (self.ff_tau_scale * self.ref_tau_gpu[frame_next]
              if self.ref_tau_gpu is not None else None)
        # Reference root state (q₆, q̇₆) for the diagnostic root anchor (None → off).
        root_ref = (torch.cat([ref_qpos_next[:, :6], self.ref_qvel_gpu[frame_next][:, :6]], dim=1)
                    if self.root_anchor_w > 0.0 else None)
        if self.cuda_graph:
            self._substeps_graph(action, kp, kd, target, qd_ref, ff)
        else:
            self._substeps_body(action, kp, kd, target, qpos_t, qvel_t, ctrl_t, qd_ref, ff,
                                root_ref)
        # qpos_t, qvel_t and ctrl_t still view the same GPU memory, which now holds the new state.
        self._frames = frame_next
        if self._warp_ptr:
            self._ep_step += 1                       # zeroed for finished worlds at their reset
        if self.phase_resync:
            # The contact events of the step just simulated move the pointer used from the next step on. The
            # reward and termination below still use frame_next.
            self._apply_resync()

        # Re-read the views after the step (the earlier ones remain valid; this keeps the intent explicit).
        qpos_t = self._qpos()
        qvel_t = self._qvel()

        # Reward, computed before any reset so that it sees the terminal state.
        reward, metrics = self._compute_reward(qpos_t, qvel_t, frame_next)
        self._prev_gain_action.copy_(self._cur_gain_action)
        reward = torch.nan_to_num(reward)

        # Termination: fall (pelvis too low, non-finite state or a velocity above qvel_limit) or end of the clip.
        qvel_max = qvel_t.abs().max(dim=1).values
        blowup = (
            (~torch.isfinite(qpos_t)).any(dim=1)
            | (~torch.isfinite(qvel_t)).any(dim=1)
            | (qvel_max > self.qvel_limit)
        )
        if self.fall_ref_frac > 0.0:
            # Clip-relative threshold: never above fall_height, and lower only where the reference pelvis itself
            # is low (bottom of a sit-to-stand, deep lunge or squat).
            _thr = torch.clamp(self.fall_ref_frac * ref_qpos_next[:, 1], max=self.fall_height)
            fall = (qpos_t[:, 1] < _thr) | blowup
        else:
            fall = (qpos_t[:, 1] < self.fall_height) | blowup
        # Early termination on tracking error (et_pose_rad, et_root_m), counted as a fall.
        if self.et_pose > 0.0:
            _ref_q = self.ref_qpos_gpu[frame_next]
            _qe = (qpos_t[:, self.act_qpa_t] - _ref_q[:, self.act_qpa_t]).abs().mean(1)
            fall = fall | (_qe > self.et_pose)
        if self.et_root > 0.0:
            _de = qpos_t[:, [0, 2]] - self.ref_qpos_gpu[frame_next][:, [0, 2]]
            fall = fall | ((_de ** 2).sum(1) > self.et_root ** 2)
        trunc = self.ref_left_gpu[trunc_frames] == 0             # end of the clip, on the clock
        done  = (fall | trunc)                                    # (nworld,) bool
        time_out = (trunc & ~fall)

        # Reset the finished worlds in place; the obs returned for them is the first one of the new episode.
        if self.auto_reset:
            if self.rsi_fail_weight > 0.0:
                # Failure-weighted start frames: per-clip fall and episode counts (training only); the
                # sampling weights are refreshed every rsi_fail_refresh steps.
                self._fail_cnt.index_add_(0, self._ep_seg, fall.float())
                self._ep_cnt.index_add_(0, self._ep_seg, done.float())
                self._fw_step += 1
                if self._fw_step % self.rsi_fail_refresh == 0:
                    self._refresh_fail_weights()
            self._auto_reset(done)
        obs = self._obs()

        info = {'time_out': time_out.float(), 'truncation': time_out.float()}
        info.update({k: torch.nan_to_num(v) for k, v in metrics.items()})
        if self.priv_size:
            info['priv'] = self.priv()                  # same timing as obs

        return obs, reward, done.float(), info
