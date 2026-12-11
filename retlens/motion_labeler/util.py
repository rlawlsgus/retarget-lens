"""Frame runs and hysteresis on 30 fps frames, shared by the motion labeler's modules."""

from __future__ import annotations

import numpy as np


FPS = 30.0


def runs(mask):
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def drop_short(mask, n):
    out = np.asarray(mask, dtype=bool).copy()
    for s, e in runs(out):
        if e - s < n:
            out[s:e] = False
    return out


def fill_gaps(mask, n, allow=None):
    """True 사이의 n프레임 미만 False 틈을 메운다. allow가 있으면 틈 전체가 allow일 때만."""
    out = np.asarray(mask, dtype=bool).copy()
    T = len(out)
    for s, e in runs(~out):
        if s == 0 or e == T or e - s >= n:
            continue
        if allow is None or allow[s:e].all():
            out[s:e] = True
    return out


def sec(x):
    return max(1, int(round(x * FPS)))


def _hyst(x, on, off):
    """x ≤ on에서 켜지고 x > off가 될 때까지 유지."""
    out = np.zeros(len(x), dtype=bool)
    state = False
    for t, v in enumerate(x):
        state = v <= on if not state else v <= off
        out[t] = state
    return out
