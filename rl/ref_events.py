"""Per-frame tables derived from the reference: segment indices, per-segment scales, contact states and events.

numpy only. rl/env.py imports this module lazily, only when an option that needs one of the tables is enabled
(grf_err_norm, phase_resync, rsi_fail_weight, impact_ratio, pose_amp_norm).

  segment_ids          per-frame segment index from Reference.frames_left (0 at the last frame of each segment)
  segment_peak_scale   per-frame scale = max of a per-frame value over its segment, floored
  segment_range_scale  per-frame scale = (max − min) of each column over its segment, floored
  contact_states       per-frame contact bool with hysteresis, restarted at segment starts
  transition_frames    touchdown / takeoff frame indices of a contact-state array
  nearest_event_table  per frame: nearest event frame in the same segment within ±window, else −1
"""
from __future__ import annotations

import numpy as np


def segment_ids(frames_left) -> np.ndarray:
    """(N,) int32 segment index. frames_left is 0 exactly at the last frame of every segment
    (reference_np.load_reference), so a new segment starts right after each 0."""
    fl = np.asarray(frames_left)
    ids = np.zeros(len(fl), dtype=np.int32)
    if len(fl) > 1:
        ids[1:] = np.cumsum(fl[:-1] == 0).astype(np.int32)
    return ids


def segment_peak_scale(values, seg_ids, floor: float = 1.0) -> np.ndarray:
    """(N,) float32: max of `values` over the frame's segment, floored at `floor`.
    NaN values count as 0."""
    v = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    seg = np.asarray(seg_ids)
    n_seg = int(seg.max()) + 1 if len(seg) else 0
    peak = np.zeros(n_seg, dtype=np.float64)
    np.maximum.at(peak, seg, v)
    return np.maximum(peak[seg], float(floor)).astype(np.float32)


def segment_range_scale(values, seg_ids, floor: float = 0.3) -> np.ndarray:
    """(N, k) float32: per-column (max − min) of `values` (N, k) over the frame's segment,
    floored at `floor`. NaN values are ignored; a column with no finite value in a segment
    (or a constant one) gets the floor."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    seg = np.asarray(seg_ids)
    n_seg = int(seg.max()) + 1 if len(seg) else 0
    hi = np.full((n_seg, v.shape[1]), -np.inf)
    lo = np.full((n_seg, v.shape[1]), np.inf)
    ok = np.isfinite(v)
    np.maximum.at(hi, seg, np.where(ok, v, -np.inf))
    np.minimum.at(lo, seg, np.where(ok, v, np.inf))
    rng = hi - lo
    rng[~np.isfinite(rng)] = 0.0
    return np.maximum(rng[seg], float(floor)).astype(np.float32)


def contact_states(fz, seg_ids, on: float = 0.1, off: float = 0.05) -> np.ndarray:
    """(N,) bool contact state with hysteresis: off→on when fz > on, on→off when fz < off,
    carried forward through the ambiguous band [off, on]. Vectorised: the state at a frame
    is the sign of the most recent decisive frame (fz > on or fz < off) in the same segment;
    a segment whose first frames are ambiguous starts from fz > (on + off) / 2."""
    fz = np.nan_to_num(np.asarray(fz, dtype=np.float64), nan=0.0)
    seg = np.asarray(seg_ids)
    n = len(fz)
    if n == 0:
        return np.zeros(0, dtype=bool)
    set_ = fz > on
    clr = fz < off
    idx = np.where(set_ | clr, np.arange(n), -1)
    last = np.maximum.accumulate(idx)                       # most recent decisive frame
    # first frame of each frame's segment
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    seg_start = starts[np.searchsorted(starts, np.arange(n), side='right') - 1]
    in_seg = last >= seg_start
    state = np.where(in_seg, set_[np.maximum(last, 0)], fz > 0.5 * (on + off))
    return state.astype(bool)


def transition_frames(state, seg_ids):
    """(touchdown, takeoff) int64 frame arrays: touchdown at f when state[f] & ~state[f−1],
    takeoff when ~state[f] & state[f−1], both only within one segment (no event at a
    segment's first frame)."""
    st = np.asarray(state, dtype=bool)
    seg = np.asarray(seg_ids)
    if len(st) < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    same = seg[1:] == seg[:-1]
    td = np.flatnonzero(st[1:] & ~st[:-1] & same) + 1
    to = np.flatnonzero(~st[1:] & st[:-1] & same) + 1
    return td.astype(np.int64), to.astype(np.int64)


def nearest_event_table(events, seg_ids, window: int) -> np.ndarray:
    """(N,) int32: for every frame the nearest event frame (sorted `events`) that lies in
    the same segment and within ±window frames; −1 where none. Ties go to the earlier."""
    seg = np.asarray(seg_ids)
    n = len(seg)
    out = np.full(n, -1, dtype=np.int32)
    ev = np.asarray(events, dtype=np.int64)
    if n == 0 or len(ev) == 0:
        return out
    ev = np.sort(ev)
    f = np.arange(n, dtype=np.int64)
    i = np.searchsorted(ev, f, side='left')                  # ev[i] ≥ f
    lo = ev[np.clip(i - 1, 0, len(ev) - 1)]                  # ≤ f (when i > 0)
    hi = ev[np.clip(i, 0, len(ev) - 1)]                      # ≥ f (when i < len)
    lo_ok = (i > 0) & (seg[np.clip(lo, 0, n - 1)] == seg) & ((f - lo) <= window)
    hi_ok = (i < len(ev)) & (seg[np.clip(hi, 0, n - 1)] == seg) & ((hi - f) <= window)
    d_lo = np.where(lo_ok, f - lo, np.iinfo(np.int64).max)
    d_hi = np.where(hi_ok, hi - f, np.iinfo(np.int64).max)
    pick_lo = lo_ok & (d_lo <= d_hi)
    pick_hi = hi_ok & ~pick_lo
    out[pick_lo] = lo[pick_lo]
    out[pick_hi] = hi[pick_hi]
    return out
