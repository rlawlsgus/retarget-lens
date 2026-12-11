"""The 22 body joints (SMPL-X body order) the contact measures use, and the floor height from the feet."""

from __future__ import annotations

import numpy as np


JOINTS = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle",
          "spine3", "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder",
          "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]
J = {name: i for i, name in enumerate(JOINTS)}


def _floor(sole_l, sole_r, spd_l, spd_r):
    """발이 거의 멈춰 있는 프레임의 발바닥 높이 중 가장 흔한 값(1 cm 구간)을 바닥으로 본다."""
    cand = np.concatenate([sole_l[spd_l < 0.2], sole_r[spd_r < 0.2]])
    if len(cand) < 10:
        return float(np.percentile(np.minimum(sole_l, sole_r), 5))
    lo = np.percentile(cand, 1)
    hist, edges = np.histogram(cand, bins=np.arange(lo - 0.005, cand.max() + 0.02, 0.01))
    k = int(np.argmax(hist))
    sel = cand[(cand >= edges[k]) & (cand < edges[k + 1])]
    return float(np.median(sel))
