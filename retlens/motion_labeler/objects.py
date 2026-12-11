"""물체 하나(표면 점과 프레임별 자세)와 그 움직임 속력."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from .util import FPS, sec


SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


@dataclass
class Obj:
    """물체 하나. pts는 물체 좌표계 표면 점, pos·R은 프레임별 월드 위치·회전 (z 위, m)."""
    id: str
    kind: str                   # free | articulated | button
    pos: np.ndarray             # (T, 3)
    R: np.ndarray               # (T, 3, 3)
    pts: np.ndarray             # (M, 3)
    q: np.ndarray = None        # articulated: 닫힌 상태에서 열린 정도 (T,). 없으면 첫 프레임 자세에서의 변위로 계산

    def __post_init__(self):
        self.tree = cKDTree(self.pts)
        lo, hi = self.pts.min(axis=0), self.pts.max(axis=0)
        self.box = (lo + hi) / 2 + SIGNS * (hi - lo) / 2           # (8, 3) 물체 좌표계 상자 꼭짓점

    def to_world(self, pts, t=None):
        if t is None:
            return np.einsum("tij,kj->tki", self.R, pts) + self.pos[:, None, :]
        return pts @ self.R[t].T + self.pos[t]

    def to_local(self, p):
        """p (..., T, 3) → 물체 좌표계"""
        return np.einsum("tji,...tj->...ti", self.R, p - self.pos)


# ---------------------------------------------------------------- 물체 상태
def object_speed(o):
    """상자 꼭짓점 최대 속력 (T,)"""
    cr = uniform_filter1d(o.to_world(o.box), sec(0.1), axis=0, mode="nearest")
    return np.linalg.norm(np.gradient(cr, 1 / FPS, axis=0), axis=2).max(axis=1)
