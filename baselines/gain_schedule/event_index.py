"""Per-frame event-phase index for the event-indexed rows of the gain table (jump, flexion, lateral).

Runs the cycle detectors of segment_traces.py on reference channels only (the 15 actuated joint
angles and the measured ground reaction force) and maps every frame of a detected cycle to its
sample on the 0-100 % grid through the cycle's knots. Frames outside a cycle get -1, and
ScheduledPolicy then uses the activity's flat row. Cycles on the left leg are flagged for
mirroring, because the table is stored in the right-leg convention.

The table is built with the same detectors, so a frame is indexed at replay the way its cycle
was indexed at extraction. The extraction keeps lateral cycles by task name (cutting only). The
reference bank carries no task names, so replay uses a physics guard instead: bounds on the
stance duration, the peak vertical load and the mediolateral impulse ratio, derived from the
extracted cutting stances (table keys accept_dur_s, accept_peak_fz, accept_ml_ratio).
"""
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in ('rl', 'baselines/gain_schedule'):
    _p = os.path.join(_REPO, _p)
    if _p not in sys.path:
        sys.path.insert(0, _p)
import segment_traces as st  # noqa: E402
from ref_events import segment_ids  # noqa: E402
from reference_np import ACTIVITY_IDS  # noqa: E402

EVENT_ACTIVITIES = ('jump', 'flexion', 'lateral')
JOINT_NAMES = ['hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'knee_angle_r',
               'ankle_angle_r', 'subtalar_angle_r', 'hip_flexion_l', 'hip_adduction_l',
               'hip_rotation_l', 'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l',
               'lumbar_extension', 'lumbar_bending', 'lumbar_rotation']   # actuator order
KNOTS_PCT = {'jump': (0.0, 35.0, 55.0, 100.0), 'flexion': (0.0, 50.0, 100.0),
             'lateral': (0.0, 100.0), 'walk': (0.0, 100.0), 'run': (0.0, 100.0),
             'stand': (0.0, 100.0)}
MIRROR = np.r_[6:12, 0:6, 12:15]   # swaps the right-leg and left-leg joint blocks
LANDING_PEAK_FZ = 1.2          # BW: an impact, not a foot set down
LANDING_MIN_S = 0.1


def cycles_jump_replay(clip, landing_only=True):
    """Cycles of segment_traces.cycles_jump. With landing_only, every impact that those rules
    leave uncovered also gets a landing-to-recovery cycle (knots 55 -> 100): a drop landing has
    no countermovement (step-off from a box) or no take-off on the plates."""
    from scipy.signal import find_peaks
    cycles = st.cycles_jump(clip)
    if not landing_only:
        return cycles
    dt = clip['dt']
    fz = np.nan_to_num(clip['grf'][:, :, 1].sum(1), nan=0.0)
    seg = np.maximum(clip['seg_ids'], 0)
    contact = st.contact_states(fz, seg, on=st.FLIGHT_ON, off=st.FLIGHT_OFF)
    land, _ = st.transition_frames(contact, seg)
    covered = [(c['start'], c['end']) for c in cycles if not c['reason']]
    knee = np.nanmean(clip['q'][:, [3, 9]], axis=1)
    knee_smooth = np.convolve(np.nan_to_num(knee), np.ones(5) / 5, mode='same')
    for ld in land:
        ld = int(ld)
        if any(a <= ld <= b for a, b in covered):
            continue
        hi = min(len(knee_smooth), ld + int(1.5 / dt))
        if hi <= ld + 1:
            continue
        seg_knee = knee_smooth[ld:hi]
        troughs, _ = find_peaks(-seg_knee, prominence=5.0)
        recovery = int(ld + (troughs[0] if len(troughs) else np.argmax(seg_knee) + np.argmin(seg_knee[np.argmax(seg_knee):])))
        c = dict(leg='', start=ld, end=recovery, knots=[(ld, 55.0), (recovery, 100.0)],
                 duration_s=(recovery - ld) * dt, stance_pct=np.nan,
                 peak_fz_bw=float(np.nanmax(fz[ld:recovery + 1])), flight_s=np.nan, landing_only=True)
        if st._in_one_segment(clip, ld, recovery) is None:
            c['reason'] = 'segment'
        elif recovery - ld < int(LANDING_MIN_S / dt):
            c['reason'] = 'too_short'
        elif c['peak_fz_bw'] < LANDING_PEAK_FZ:
            c['reason'] = 'no_impact'
        else:
            c['reason'] = ''
        cycles.append(c)
    return cycles


def cycles_lateral_replay(clip):
    """Cycles of segment_traces.cycles_lateral with the |ML| / vertical impulse ratio of the
    stance attached. The ratio is the change-of-direction signature that separates a cutting
    plant from the lateral-most stance of a forward run, which the extraction excludes by task."""
    cycles = st.cycles_lateral(clip)
    for c in cycles:
        g = clip['grf'][c['start']:c['end'], 0 if c['leg'] == 'r' else 1]
        c['ml_ratio'] = float(np.abs(np.nansum(g[:, 2])) / max(np.nansum(g[:, 1]), 1e-6))
    return cycles


DETECT = {'jump': cycles_jump_replay, 'flexion': st.cycles_flexion, 'lateral': cycles_lateral_replay}


def clip_dict(q_deg, grf_bw, dt, activity):
    """Clip dict of one valid segment, as the detectors expect it. q_deg (N, 15) actuated joint
    angles in degrees; grf_bw (N, 2, 3) [r, l] x [AP, V, ML] in BW."""
    n = len(q_deg)
    return dict(q=np.asarray(q_deg, np.float64), grf=np.asarray(grf_bw, np.float64),
                joint_names=JOINT_NAMES, seg_ids=np.zeros(n, np.int32), segs=[np.arange(n)],
                dt=float(dt), warmup=int(round(st.WARMUP_S / dt)), activity=activity,
                dataset='', subject='', clip='',
                task='cutting' if activity == 'lateral' else 'replay')


def accepted(c, rules):
    """True for a valid cycle (reason == '') that also passes the table's physics guard, if any."""
    if c['reason']:
        return False
    if rules is None:
        return True
    dur, peak, ml = rules.get('dur'), rules.get('peak'), rules.get('ml_ratio')
    if dur is not None and not dur[0] <= c['duration_s'] <= dur[1]:
        return False
    if peak is not None and not c['peak_fz_bw'] >= peak:
        return False
    if ml is not None and not c.get('ml_ratio', np.inf) >= ml:
        return False
    return True


def frame_index(cycles, n_frames, rules=None, lead=0):
    """Returns (grid (N,) int16 with -1 outside cycles, mirror (N,) bool, number of cycles used).
    lead: number of frames before a cycle's first knot that already command its first sample.
    The first-order lag on the gains needs about one time constant to leave the flat row, and
    the reference is known in advance."""
    grid = np.full(n_frames, -1, np.int16)
    mirror = np.zeros(n_frames, bool)
    used = 0
    for c in cycles:
        if not accepted(c, rules):
            continue
        kf = np.array([k[0] for k in c['knots']], np.float64)
        kp = np.array([k[1] for k in c['knots']], np.float64)
        a, b = int(kf[0]), int(kf[-1])
        fr = np.arange(a, b + 1)
        grid[a:b + 1] = np.rint(np.interp(fr, kf, kp)).astype(np.int16)
        mirror[a:b + 1] = (c['leg'] == 'l')
        if lead:
            a0 = max(0, a - lead)
            free = grid[a0:a] < 0
            grid[a0:a][free] = int(round(kp[0]))
            mirror[a0:a][free] = (c['leg'] == 'l')
        used += 1
    return grid, mirror, used


def detect(activity, clip, rules=None):
    """Cycles of one clip for an event activity."""
    if activity == 'jump':
        return cycles_jump_replay(clip, landing_only=(rules or {}).get('landing_only', True))
    return DETECT[activity](clip)


def segment_index(q_deg, grf_bw, dt, activity, rules=None, lead=0):
    """frame_index of one reference segment (inputs as in clip_dict)."""
    cycles = detect(activity, clip_dict(q_deg, grf_bw, dt, activity), rules)
    return frame_index(cycles, len(q_deg), rules, lead)


def rules_from_table(data):
    """Physics guard stored in a table: {activity: {'dur': (lo, hi) | None, 'peak': min | None,
    'ml_ratio': min | None, 'landing_only': bool}}. Empty for a table without guard keys."""
    if 'accept_dur_s' not in data.files:
        return {}
    out = {}
    for i, a in enumerate(data['activities']):
        d, p = data['accept_dur_s'][i], float(data['accept_peak_fz'][i])
        ml = float(data['accept_ml_ratio'][i]) if 'accept_ml_ratio' in data.files else np.nan
        out[str(a)] = dict(dur=None if np.isnan(d[0]) else (float(d[0]), float(d[1])),
                           peak=None if np.isnan(p) else p,
                           ml_ratio=None if np.isnan(ml) else ml,
                           landing_only=bool(data['jump_landing_only']) if 'jump_landing_only' in data.files else True)
    return out


def index_from_reference(qpos_act, grf6, frames_left, activity_ids, dt, rules=None, lead=0):
    """Reference bank -> (grid, mirror, stats). qpos_act (N, nu) in rad, actuator order;
    grf6 (N, 6) [r xyz, l xyz] in BW with the h5 axes x forward, y up, z right (AP, V, ML)."""
    n = len(qpos_act)
    q_deg = np.degrees(np.asarray(qpos_act, np.float64))
    grf = np.asarray(grf6, np.float64).reshape(n, 2, 3)
    seg = segment_ids(np.asarray(frames_left))
    act = np.asarray(activity_ids)
    rules = rules or {}
    grid = np.full(n, -1, np.int16)
    mirror = np.zeros(n, bool)
    stats = {a: dict(segments=0, cycles=0, frames=0, covered=0) for a in EVENT_ACTIVITIES}
    for k in np.unique(seg):
        fr = np.flatnonzero(seg == k)
        aid = int(act[fr[0]])
        name = next((a for a in EVENT_ACTIVITIES if ACTIVITY_IDS[a] == aid), None)
        if name is None:
            continue
        g, m, used = segment_index(q_deg[fr], grf[fr], dt, name, rules.get(name), lead)
        grid[fr], mirror[fr] = g, m
        s = stats[name]
        s['segments'] += 1; s['cycles'] += used; s['frames'] += len(fr); s['covered'] += int((g >= 0).sum())
    return grid, mirror, stats
