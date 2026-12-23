"""Runtime redirection that runs the rl evaluation code, as it is, on an embodiment variant.

activate(body) redirects, for the current process only:
  * lib.paths.xml_train('falisse8-v1') → xml_train/falisse8-v1_<body>/ (canonical.xml, subject_params.npz).
    model_utils.load_canonical, make_subject_model and reference_np then load that body. The material fit
    (contact_fit/falisse8-v1/<run>) and the sphere names stay those of the foot model.
  * Evaluation sets: a body is one model, used for every evaluation key <BODY>/<Dataset>_<subject>. The key names
    the human subject whose clips were retargeted (clips/<activity>/<BODY>/<BODY>_<Dataset>_<subject>_*.h5).
    Without --subject, the sets are the zero-shot subjects of the split the run was trained on.
  * validate._vis_xml_path(subject) → the visual.xml of the variant (robot meshes) for the videos.
  * validate.build_env(cfg, …) → the same call with the torque limits of the body as ctrl_limit (meta.json:
    torque_limits, keyed by joint family) and with early termination on tracking error switched off
    (et_root_m = et_pose_rad = 0).
Three optional environment variables change the controller-side setup: EMB_TORQUE_OVERRIDE, EMB_GAIN_INERTIA and
EMB_JNT_MIN (see the comments in activate).
Used by validate_embodiment.py, validate_embodiment_variant.py and validate_embodiment_gainmap.py.
"""
import json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO, 'rl', 'validation'), os.path.join(REPO, 'rl'), REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
BASE_FM = 'falisse8-v1'


def activate(body):
    """Install the redirections for `body` (see the module docstring). Returns (meta dict of the variant, the
    validate module)."""
    from lib import paths
    orig = paths.xml_train
    vdir = orig(f'{BASE_FM}_{body}')
    for f in ('canonical.xml', 'subject_params.npz', 'meta.json', 'visual.xml'):
        if not (vdir / f).exists():
            raise FileNotFoundError(f'{vdir / f} not found: the evaluation set holds the model files of {body}')
    meta = json.load(open(vdir / 'meta.json'))
    paths.xml_train = lambda fm: vdir if fm == BASE_FM else orig(fm)
    import validate
    # EMB_TORQUE_OVERRIDE="ankle_angle=77[,knee_angle=…]" replaces single torque limits of the body. Use it with its
    # own --eval-prefix.
    override = {k: float(v) for k, v in (kv.split('=') for kv in os.environ.get('EMB_TORQUE_OVERRIDE', '').split(',') if kv)}
    unknown = [k for k in override if k not in (meta.get('torque_limits') or {})]
    if unknown:
        raise KeyError(f'EMB_TORQUE_OVERRIDE: {unknown} not in the torque limits of {body}')
    validate._vis_xml_path = lambda subject: str(vdir / 'visual.xml')
    # EMB_GAIN_INERTIA=link. The method scales the nominal gains, the torque scale and the inertia-ratio observation
    # by the joint-space inertia M_jj. Humans have no rotors. The reflected rotor inertia of a robot (armature,
    # 0.01 kg m2 on the G1) is added to M_jj, which raises the gains of the distal joints and moves their inertia
    # ratio away from the training range. 'link' computes M_jj for that scaling from the link inertias only. The
    # simulated model keeps its armature.
    if os.environ.get('EMB_GAIN_INERTIA', '') == 'link':
        import copy
        import model_utils
        _dof_inertia = model_utils.dof_inertia

        def dof_inertia_link(m, dofadr=None):
            m2 = copy.copy(m); m2.dof_armature[:] = 0.0
            return _dof_inertia(m2, dofadr)
        model_utils.dof_inertia = dof_inertia_link
        print('[embodiment] gain / action scaling from LINK inertia (rotor armature excluded)', flush=True)
    elif os.environ.get('EMB_GAIN_INERTIA'):
        raise ValueError('EMB_GAIN_INERTIA: only "link" is known')
    # EMB_JNT_MIN="knee_angle=0[,…]" sets software joint limits (lower bound in degrees, both sides). The human
    # models stop the knee at 0 deg (full extension) and the policies are trained against that stop. The G1 knee
    # runs to -5 deg, so the same extension torque can fold the knee backwards. This is a controller-side limit and
    # not a change of the robot model.
    jmin = {k: float(v) for k, v in (kv.split('=') for kv in os.environ.get('EMB_JNT_MIN', '').split(',') if kv)}
    if jmin:
        import math
        import mujoco
        _msm = validate.make_subject_model

        def make_subject_model(lm, idx):
            m = _msm(lm, idx)
            for name, lo in jmin.items():
                for side in 'rl':
                    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'{name}_{side}')
                    if j < 0:
                        raise KeyError(f'EMB_JNT_MIN: no joint {name}_{side}')
                    m.jnt_range[j, 0] = max(float(m.jnt_range[j, 0]), math.radians(lo))
            return m
        validate.make_subject_model = make_subject_model
        print(f'[embodiment] software joint lower limits (deg): {jmin}', flush=True)
    _idx_from_key = validate.subject_idx_from_key
    validate.subject_idx_from_key = lambda lm, key: 0 if len(lm.npz['subjects']) == 1 else _idx_from_key(lm, key)
    _protocol = validate.split_eval_protocol

    def split_eval_protocol(split, activities, subjects=None, **k):
        if not subjects:
            subjects = [f'{body.upper()}/{s.replace("/", "_")}' for s in split['eval_subjects']]
            if not subjects:
                sys.exit(f'split {split["name"]} has no zero-shot subjects: give --subject {body.upper()}/<Dataset>_<subject>')
        return _protocol(split, activities, subjects=subjects, **k)
    validate.split_eval_protocol = split_eval_protocol
    _build_env = validate.build_env

    def build_env(cfg, *a, **k):
        env = dict(cfg['env'], et_root_m=0, et_pose_rad=0)
        if meta.get('torque_limits'):
            env['ctrl_limit'] = dict(meta['torque_limits'], **override)
        return _build_env(dict(cfg, env=env), *a, **k)
    validate.build_env = build_env
    print(f'[embodiment] {body}: models from {vdir} ({meta.get("total_mass_kg", 0):.1f} kg, standing pelvis '
          f'{meta.get("standing_pelvis_height_m", 0):.2f} m); ctrl_limit '
          f'{"= robot torque limits " + str(dict(meta["torque_limits"], **override)) if meta.get("torque_limits") else "unchanged (human)"}'
          + (f'  [override {override}]' if override else ''), flush=True)
    return meta, validate


def pop_body(argv):
    """Remove `--body <name>` from argv. Returns (body, remaining arguments)."""
    if '--body' not in argv:
        sys.exit('usage: … --body g1 <arguments of the wrapped tool>')
    i = argv.index('--body'); body = argv[i + 1]
    return body, argv[:i] + argv[i + 2:]
