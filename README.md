# ImpedanceMimic

**ImpedanceMimic: Learned Impedance as Action Space for Force-Accurate Motion Imitation** (ICLR 2027).

[![arXiv](https://img.shields.io/badge/arXiv-2611.19153-b31b1b.svg)](https://arxiv.org/abs/2611.19153)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://impedancemimic.github.io/ImpedanceMimic/)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97-Checkpoints-yellow.svg)](https://huggingface.co/matthiasjammot/ImpedanceMimic)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97-Dataset-yellow.svg)](https://huggingface.co/datasets/matthiasjammot/ImpedanceMimic-data)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

<p align="center">
  <a href="https://impedancemimic.github.io/ImpedanceMimic/#video">
    <img src="assets/readme/teaser.webp" width="100%" alt="ImpedanceMimic tracking a running clip, with joint angles, vertical ground reaction force and joint gains over time">
  </a>
</p>
<p align="center"><em>
ImpedanceMimic (white, red force arrows) tracks a running reference (pink, black force arrows).
Left: hip, knee and ankle angles and the vertical ground reaction force.
Right: joint stiffness against damping at the hip, knee and ankle.
</em></p>

## Method

<p align="center">
  <img src="assets/fig1_overview.png" width="100%" alt="Overview of ImpedanceMimic: motion-force corpus, policy with learned impedance, PD control and simulator">
</p>

ImpedanceMimic learns joint impedance to reproduce measured contact forces. From a reference motion and a frozen
kinematics-to-GRF estimate, the policy modulates inertia-scaled nominal gains into time-varying stiffness and damping
per joint. These gains set a PD law whose torques drive each participant's scaled model in its own MuJoCo Warp world,
producing contact forces. PPO trains on kinematic and force rewards, and dashed lines mark training-only signals.

## Examples

<p align="center">
  <img src="assets/readme/comparison_walk.webp" width="100%" alt="A walking clip tracked with four action spaces: Fixed-PD, Muscle, ImpedanceMimic and Torque">
</p>
<p align="center"><em>
A walking clip tracked with each action space, drawn over the reference motion (blue).
Arrows show the ground reaction forces, in black for the reference.
</em></p>

<p align="center">
  <img src="assets/readme/g1_walk.webp" width="100%" alt="A walking clip retargeted to the Unitree G1, tracked by Fixed-PD, ImpedanceMimic and Torque">
</p>
<p align="center"><em>
A walking clip retargeted to the Unitree G1, tracked by the policies trained on humans, without retraining.
</em></p>

The project page of the paper lives in this repository (`index.html`, `assets/`).

## Install

```bash
conda env create -f environment.yml
conda activate impedancemimic
```

The simulation runs on a GPU with MuJoCo Warp. The pinned versions are the ones used for the paper.

## Evaluate the released checkpoints

Download the checkpoints and the dataset into the repository, then run `evaluate.py` from its root.

```bash
hf download matthiasjammot/ImpedanceMimic --local-dir checkpoints
hf download matthiasjammot/ImpedanceMimic-data --repo-type dataset --local-dir data

python evaluate.py --list                                                   # every method and its row in the paper
python evaluate.py --method action_spaces/impedancemimic --split seen --seed 0
python evaluate.py --method action_spaces/impedancemimic --jobs 5           # both benchmarks, five seeds side by side
python evaluate.py --method action_spaces/impedancemimic --split g1         # zero-shot on the Unitree G1
python summarize.py                                                         # the paper's main columns from results/
```

`evaluate.py` scores each method with the evaluator and the flags used for the paper. Results are written to
`results/<group>/<method>/<split>/seed<k>/eval_<Dataset>_<subject>/metrics.csv`, one line per clip. The README of
the checkpoint repository lists the methods, the benchmarks and the columns behind the paper's tables.

`--split g1` scores the policies of the `unseen` benchmark, without retraining, on the same clips retargeted to the
Unitree G1. It covers the 13 methods of the paper's two G1 tables, which `--list` marks with `g1`.

Several evaluator processes can share one GPU (`--jobs`). Start an NVIDIA MPS daemon first if you want them to run
concurrently rather than time-sliced.

## Repository layout

| Path | Content |
|---|---|
| `evaluate.py`, `summarize.py` | score the released checkpoints, summarize the results |
| `rl/` | simulation environment (`env.py`), PPO (`ppo.py`, `train.py`), networks, GRF estimator (`grf_residual.py`), evaluator (`validation/validate.py`), `configs/`, `splits/` |
| `baselines/action_variants/` | Fixed-PD and ImpedanceMimic under stable PD and implicit damping, Torque variants |
| `baselines/phc/` | ports of PHC and SimPoE |
| `baselines/gaitdynamics/` | GaitDynamics force model, retrained on our data |
| `baselines/gain_schedule/` | gain-schedule baseline |
| `contact_model/contact_fit/` | fitted parameters of the foot contact model |
| `embodiments/` | evaluation on the Unitree G1 body |
| `lib/` | data paths, foot contact model, metrics |

## Data format

The code reads everything from one folder, set with `IMPEDANCEMIMIC_DATA` or `evaluate.py --data`. The released
dataset has this layout, and data in the same format can be used in its place.

```
<data>/
  clips/<activity>/<Dataset>/<Dataset>_<subject>_<trial>.h5    motion clips
  xml_train/falisse8-v1/canonical.xml                           body model, joint-actuated
  xml_train/falisse8-v1/subject_params.npz                      its parameters for every subject
  xml_train/falisse8-v1_muscle/                                 the same subjects with 80 muscles (Muscle rows)
  xml_train/falisse8-v1_g1/                                     Unitree G1 (--split g1)
  xml_simplified/<Dataset>/<subject>.xml                        only needed to render videos, not in the released set
```

### Clips

One HDF5 file per clip. `<activity>` is one of `walk`, `run`, `stand`, `lateral`, `flexion`, `jump`. The subject of
a clip is read from its file name: `<Dataset>_<subject>_...` gives the key `<Dataset>/<subject>`, so neither name may
contain an underscore. Axes follow OpenSim: x forward, y up, z to the right.

| Dataset | Shape | Content |
|---|---|---|
| `q` | (T, 23) | generalized coordinates, in the order of the attribute `dof_names` (rad, m) |
| `tau` | (T, 23) | joint torques from inverse dynamics, same order (N m) |
| `grf` | (T, 6) | ground reaction force of the right then the left foot, in body weights |
| `cop` | (T, 6) | centre of pressure of the right then the left foot (m) |
| `is_valid` | (T,) | frames that may serve as reference. Optional, every frame counts as valid without it |

The 23 coordinates are those of the no-arm Rajagopal model: `pelvis_tilt`, `pelvis_list`, `pelvis_rotation`,
`pelvis_tx`, `pelvis_ty`, `pelvis_tz`, then `hip_flexion`, `hip_adduction`, `hip_rotation`, `knee_angle`,
`ankle_angle`, `subtalar_angle` and `mtp_angle` for the right and the left leg, then `lumbar_extension`,
`lumbar_bending` and `lumbar_rotation`.

A clip may also store its root motion independently of the heading, with `heading` (T,), `up_in_pelvis` (T, 3) and
`pelvis_vel_local` (T, 3). When all three are present the loader rebuilds the pelvis pose from them, and the clip
starts at the origin facing forward. `grf_local` and `cop_local` (T, 6) then replace `grf` and `cop`. They are
expressed in the heading frame of each frame. Without these fields the pelvis coordinates of `q` are used as they are.

| Attribute | Content |
|---|---|
| `dof_names` | names of the 23 columns of `q` and `tau` |
| `dt` | sampling period in seconds (0.01 in the released clips) |
| `body_mass` | subject mass in kg |
| `grf_norm_mass` | mass that normalizes `grf` when it differs from `body_mass`. Optional |
| `height_m` | subject height in m. Only read by the GaitDynamics baseline |
| `activity_main` | activity used for the per-activity results |
| `floor_offset_m` | subtracted from the pelvis height so that the feet meet the floor. Optional |

The loader is `qpos_from_h5` in `rl/reference_np.py`.

### Body models

`xml_train/<model>/canonical.xml` is one MuJoCo model with 31 coordinates, of which 15 are actuated, and eight
contact spheres per foot named as in `lib/contact/foot_models/falisse8.py`. `subject_params.npz` holds what differs
between subjects. Its entry `subjects` lists the keys `<Dataset>/<subject>`, and every other entry has one row per
subject: `body_mass`, `body_pos`, `body_ipos`, `body_iquat`, `body_inertia`, `eq_data`, `jnt_range`, `geom_pos`,
`body_subtreemass`, `body_invweight0`, `dof_M0`, `dof_invweight0`, `actuator_acc0` and `stat_meaninertia`.
Each is the field of the same name of that subject's compiled `mujoco.MjModel` (`stat_meaninertia` is
`model.stat.meaninertia`), and `geom_pos` holds the sphere positions before the offset `dz` is applied.
`make_subject_model` in `rl/model_utils.py` writes one row into the canonical model.

A variant folder (`_muscle`, `_g1`) has the same two files. Its `subject_params.npz` may name further model arrays
in `extra_fields`, and its `meta.json` may give `torque_limits`, which are then used as control limits.

### Contact parameters and splits

`contact_model/contact_fit/falisse8-v1/material-run-003/theta.json` holds the fitted contact parameters: the time
constant `solref` and the vertical offset `dz` of the spheres.

A split is a file `rl/splits/<name>.yaml`, named by the key `split` of a configuration. `training` lists the
subjects per dataset, each with optional `holdout_clips` (file names withheld from training and used for
evaluation). `eval_subjects` lists the subjects that are only evaluated. Clips whose name contains an entry of
`exclude_clips` are left out.

## Training

The dataset holds the training clips of both benchmarks next to the evaluation clips, 8,493 human clips in total. Its
`clips.csv` marks every clip as `train` or `eval` for each benchmark, and the split files in `rl/splits/` make the same
selection from the subject and file names. Point `IMPEDANCEMIMIC_DATA` to the dataset folder (see
`machine.env.example`), or to your own clips and body models in the format above.

```bash
python rl/train.py --config impedancemimic_seen --seed 0
```

Each released checkpoint has a configuration named after its method and benchmark. The column `config` of the
checkpoints' `index.csv` gives the file, and the table below the script that trains it.

| Methods | Configurations | Training script |
|---|---|---|
| ImpedanceMimic, Fixed-PD, Torque, Muscle, ablations, sensitivity | `rl/configs/` | `rl/train.py` |
| Fixed-PD under stable PD or implicit damping, Torque variants | `rl/configs/` | `baselines/action_variants/train_variant.py` |
| ImpedanceMimic under stable PD or implicit damping | `rl/configs/` | `baselines/action_variants/train_gainmap.py` |
| PHC | `baselines/phc/configs/` | `baselines/phc/train_phc.py`, `train_phc_our_reward.py` |
| SimPoE | `baselines/phc/configs/` | `baselines/phc/train_simpoe.py` |
| GaitDynamics | `baselines/gaitdynamics/configs/` | `baselines/gaitdynamics/train_gaitdynamics.py` |
| Gain schedule | built on a trained ImpedanceMimic policy | `baselines/gain_schedule/extract_schedules.py`, `train_gain_schedule.py` |

Configurations that reuse the frozen GRF estimator read it from `checkpoints/grf_estimator/`.

## Acknowledgements

This work has been made possible in part by a gift from the Chan Zuckerberg Initiative Foundation to establish the
Kempner Institute for the Study of Natural and Artificial Intelligence at Harvard University.

Matthias Jammot is supported by the Luxembourg National Research Fund (FNR) through an AFR PhD Fellowship.

## License

The code is released under the Apache License 2.0 (`LICENSE`). The parts ported from PHC and GaitDynamics keep their
licences, reproduced in `THIRD_PARTY_NOTICES.md`. The checkpoints are released under CC BY 4.0. The dataset
keeps the terms of its source datasets, which its dataset card lists.

## Citation

```bibtex
@inproceedings{jammot2026impedancemimic,
  title     = {ImpedanceMimic: Learned Impedance as Action Space for Force-Accurate Motion Imitation},
  author    = {Jammot, Matthias and {\"O}zdil, Pembe Gizem},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2611.19153}
}
```
