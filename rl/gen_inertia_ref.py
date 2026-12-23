"""Compute env.inertia_ref of rl/configs/_base.yaml: the joint-space inertia M_jj (kg·m², diagonal of mj_fullM at
qpos0) of every actuated joint, for the body the nominal kp / kd were tuned on.

The inertia_scale_gains option scales the gains of every subject by M_jj(s) / inertia_ref. With this constant the
nominal gains mean the same thing for any subject of any dataset, and no reference subject is needed at training
or evaluation time.

  python rl/gen_inertia_ref.py                             # print the YAML line for _base.yaml
  python rl/gen_inertia_ref.py --check Moore2015/subject5  # M_jj(subject) / M_jj(anchor) per joint
  python rl/gen_inertia_ref.py --verify                    # check that the value in _base.yaml still matches

Regenerate only if the skeleton (fm_id) or the anchor subject changes. Changing the anchor without rescaling
kp / kd changes the effective stiffness of every joint.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from model_utils import (actuated_joints, dof_inertia, load_canonical,  # noqa: E402
                         make_subject_model, subject_idx_from_key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', default='Moore2015/subject10',
                    help='anchor subject (the body the nominal kp / kd were tuned on)')
    ap.add_argument('--check', action='append', default=[], metavar='SUBJ',
                    help='print M_jj(SUBJ)/M_jj(anchor) per joint (repeatable)')
    ap.add_argument('--verify', action='store_true',
                    help='exit with status 1 if env.inertia_ref of _base.yaml differs by more than 1e-4 (relative)')
    args = ap.parse_args()

    with open(os.path.join(_HERE, 'configs', '_base.yaml')) as f:
        base = yaml.safe_load(f)
    lm = load_canonical(base['fm_id'], base['material_run'])
    m = make_subject_model(lm, subject_idx_from_key(lm, args.subject))
    names, _, dofadr = actuated_joints(m)
    I_ref = dof_inertia(m, dofadr)

    print(f'# {base["fm_id"]}, {args.subject}, M_jj at qpos0 (kg·m²)')
    print('inertia_ref: {' + ', '.join(f'{n}: {v:.6g}' for n, v in zip(names, I_ref)) + '}')

    for s in args.check:
        ms = make_subject_model(lm, subject_idx_from_key(lm, s))
        r = dof_inertia(ms, dofadr) / I_ref
        print(f'{s}: ' + ', '.join(f'{n}:{v:.3f}' for n, v in zip(names, r)))

    if args.verify:
        cur = base.get('env', {}).get('inertia_ref')
        if cur is None:
            sys.exit('_base.yaml has no env.inertia_ref')
        cur_v = np.array([float(cur[n]) for n in names], dtype=np.float32)
        rel = np.abs(cur_v - I_ref) / I_ref
        print(f'max rel diff vs _base.yaml: {rel.max():.2e}')
        if rel.max() > 1e-4:
            sys.exit('MISMATCH: regenerate env.inertia_ref')
        print('OK')


if __name__ == '__main__':
    main()
