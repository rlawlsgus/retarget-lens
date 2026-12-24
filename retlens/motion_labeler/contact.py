"""몸 부위 ~ 물체·바닥, 물체 ~ 물체·바닥의 거리와 닿음 판정.

부위 점(Bones): 몸 메시 없이 관절과 뼈를 따라 놓은 점 + 살 두께. 손은 손바닥 중심과 손가락 마디다.
문턱값은 configs/motion_labeler/contact.yaml.

값
- contact: 가까움 가운데 닿았다고 볼 근거가 있는 프레임. 근거는 셋이다
  ① 같이 움직임: 닿은 자리의 부위 점이 물체 좌표계에서 거의 멈춰 있는 동안 그 자리 물체 점이 움직인다 (들기·밀기·여닫기)
  ② 멈춰 닿음: 닿을 만큼 가깝고(touch) 부위 점이 물체에 대해 거의 멈춰 있다 (쥐고 있기, 얹고 있기). 설정에 touch가 있을 때만
  ③ 모양 밖 같이 움직임: 표면에서 조금 떨어져 있어도 물체와 붙어 움직인다 (모양에 없는 손잡이). 손만, 설정에 loose가 있을 때만
  바닥은 닿은 자리의 부위 점이 멈춰 있음 (디딤·짚음)
- near: 가까움만 (다가가는 중, 스쳐 지나감, 놓은 직후)
- unknown: 부위나 물체 추적이 끊긴 프레임 (거리가 NaN)
- 물체 ~ 물체·바닥: 표면이 가까우면 contact. 위 물체의 바닥 면이 닿았으면 받침
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from .util import FPS, _hyst, drop_short, fill_gaps, sec


PARTS = ("왼손", "오른손", "왼팔", "오른팔", "몸통", "머리", "왼다리", "오른다리", "왼발", "오른발")


@dataclass
class Bones:
    """몸 메시가 없을 때의 부위 점: 관절과 뼈를 따라 놓은 점 + 점마다 살 두께(반지름).
    거리는 "점 ~ 표면 거리 − 반지름"이다 (part_distances).
    P (T, 22, 3)은 joints.JOINTS 순서, hand (2, 21, T, 3)은 손바닥 중심 + 손가락 4마디 × 5 (엄지부터).
    radius는 부위 치수 [m] (config의 bones). 발은 dims의 발목·발끝 높이를 반지름으로 써서, 디디면 바닥 거리가 0이 된다."""
    P: np.ndarray
    hand: np.ndarray
    dims: dict
    radius: dict
    step: float = 0.03

    def __post_init__(self):
        from .joints import JOINTS
        J = {n: i for i, n in enumerate(JOINTS)}
        self.G = np.concatenate([self.P, self.hand[0].transpose(1, 0, 2), self.hand[1].transpose(1, 0, 2)], axis=1)   # (T, 64, 3)
        L = lambda a, b: float(np.median(np.linalg.norm(self.G[:, a] - self.G[:, b], axis=1)))  # noqa: E731
        n_of = lambda a, b: max(2, int(np.ceil(L(a, b) / self.step)) + 1)  # noqa: E731
        r = self.radius
        part = {p: [] for p in PARTS}                               # 부위 → [(a, b, w, 반지름)]

        def add(p, a, b, rad, lo=0.0, hi=1.0):
            a, b = (J[a] if isinstance(a, str) else a), (J[b] if isinstance(b, str) else b)
            for w in np.linspace(lo, hi, n_of(a, b)):
                part[p].append((a, b, float(w), rad))

        for s, side, h0 in (("l", "왼", 22), ("r", "오른", 43)):
            hp = part[side + "손"]
            hp.append((h0, h0, 0.0, r["palm"]))
            for f in range(5):
                c = [h0 + 1 + 4 * f + k for k in range(4)]          # 뿌리, 첫 마디, 둘째 마디, 끝
                hp.append((h0, c[0], 0.5, r["palm"]))
                for k in range(4):
                    hp.append((c[k], c[k], 0.0, r["finger"]))
                    if k < 3:
                        hp.append((c[k], c[k + 1], 0.5, r["finger"]))
            add(side + "팔", f"{s}_shoulder", f"{s}_elbow", r["upper_arm"])
            add(side + "팔", f"{s}_elbow", f"{s}_wrist", r["forearm"])
            add(side + "다리", f"{s}_hip", f"{s}_knee", r["thigh"])
            add(side + "다리", f"{s}_knee", f"{s}_ankle", r["shank"], hi=0.85)
            fp = part[side + "발"]
            a, t = J[f"{s}_ankle"], J[f"{s}_foot"]
            ha, ht = float(self.dims["h_ankle"]), float(self.dims["h_toe"])
            fp += [(a, a, 0.0, ha), (a, t, 0.5, (ha + ht) / 2), (t, t, 0.0, ht), (a, t, 1.35, ht), (a, t, -0.35, ha)]   # 발목, 발등, 발끝 관절, 발가락 끝, 뒤꿈치
            add("몸통", "spine3", f"{s}_shoulder", r["shoulder"])
            add("몸통", "pelvis", f"{s}_hip", r["hip"])
            add("몸통", f"{s}_hip", f"{s}_shoulder", r["side"], lo=0.15, hi=0.85)
        for a, b in (("pelvis", "spine1"), ("spine1", "spine2"), ("spine2", "spine3"), ("spine3", "neck")):
            add("몸통", a, b, r["torso"])
        k = r["head_len"] / max(L(J["neck"], J["head"]), 1e-6)       # 머리 관절(턱 높이)에서 정수리까지를 목 → 머리 방향으로 늘인다
        part["머리"] += [(J["neck"], J["head"], w, r["head"]) for w in (1.0, 1.0 + 0.5 * k, 1.0 + k)]
        self.ia = [np.array([x[0] for x in part[p]]) for p in PARTS]
        self.ib = [np.array([x[1] for x in part[p]]) for p in PARTS]
        self.w = [np.array([x[2] for x in part[p]], np.float64)[None, :, None] for p in PARTS]
        self.rad = [np.array([x[3] for x in part[p]], np.float64) for p in PARTS]

    @property
    def T(self):
        return self.G.shape[0]

    def points(self, t):
        """프레임 t (C,)의 부위별 점 (C, K, 3)"""
        G = self.G[t]
        return [G[:, a] * (1 - w) + G[:, b] * w for a, b, w in zip(self.ia, self.ib, self.w)]
FINE_R = 0.1                    # 성긴 점 거리가 이 안인 점만 촘촘한 점으로 다시 잰다 (문턱값 조사 범위까지)


def _tree_box(o):
    """(촘촘한 표면 점 트리, 상자 아래·위, 성긴 표면 점 트리). 성긴 점으로 먼 점을 먼저 거른다.
    속이 찬 물체(o.fill = 속 점)는 속 점도 넣는다: 표면을 파고든 점의 거리가 0에 가깝게 나온다."""
    fine = getattr(o, "fine", None)
    pts = o.pts if fine is None else fine
    fill = getattr(o, "fill", None)
    if fill is not None and len(fill):
        pts = np.concatenate([pts, fill])
    return cKDTree(pts), pts.min(axis=0), pts.max(axis=0), (o.tree if fine is not None else None)


def _workers(n):
    return -1 if n > 20000 else 1                                   # 적은 점은 스레드 띄우는 비용이 더 크다


def _query(L, tree, lo, hi, coarse, cap):
    """L (..., 3) 물체 좌표계 점 → 표면 거리 (...). cap보다 멀면 inf."""
    d = np.full(L.shape[:-1], np.inf)
    m = np.all((L > lo - cap) & (L < hi + cap), axis=-1)
    if not m.any():
        return d
    q = L[m]
    if coarse is None:
        d[m] = tree.query(q, distance_upper_bound=cap, workers=_workers(len(q)))[0]
        return d
    dm = coarse.query(q, distance_upper_bound=cap, workers=_workers(len(q)))[0]
    need = dm <= FINE_R
    if need.any():
        dm[need] = tree.query(q[need], distance_upper_bound=cap, workers=_workers(int(need.sum())))[0]
    d[m] = dm
    return d


def _zone_median(x, d, band):
    """닿은 자리(가장 가까운 거리 + band 안의 점)에서 x의 중앙값 (C,). 가까운 점이 없으면 NaN."""
    dmin = d.min(axis=1, keepdims=True)
    m = np.isfinite(d) & (d <= dmin + band)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.where(m, x, np.nan), axis=1)


def part_distances(bones, objs, floor, cfg, chunk=48, only=None):
    """부위 ~ 물체·바닥 거리와 닿은 자리의 속도.
    반환 dict
    - dist (P, N, T): 부위 점 ~ 물체 표면 최소 거리 (살 두께를 뺌). cap보다 멀면 cap
    - rel (P, N, T): 닿은 자리 부위 점의 물체 좌표계 속력 [m/s]
    - objv (P, N, T): 닿은 자리의 물체 점 속력 [m/s]
    - floor_h (P, T): 부위 가장 낮은 점 높이 − 바닥, floor_v (P, T): 바닥에 가장 가까운 자리 부위 점 속력
    물체 pos·R이 NaN인 프레임은 NaN (추적 끊김). only = 잴 부위 번호들 (없으면 전부, 나머지 부위는 NaN)."""
    P, N, T = len(PARTS), len(objs), bones.T
    cap, band = cfg["cap"], cfg["couple"]["band"]
    out = {k: np.full((P, N, T), np.nan, np.float32) for k in ("dist", "rel", "objv")}
    out["floor_h"] = np.full((P, T), np.nan, np.float32)
    out["floor_v"] = np.full((P, T), np.nan, np.float32)
    trees = [_tree_box(o) for o in objs]
    lost = [~(np.isfinite(o.pos).all(axis=1) & np.isfinite(o.R).all(axis=(1, 2))) for o in objs]
    rad = bones.rad                                                  # 점마다 살 두께
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        ip = np.clip(np.arange(t0 - 1, t1 + 1), 0, T - 1)                 # 앞뒤 한 프레임씩 더 (중앙 차분)
        dt = (ip[2:] - ip[:-2]) / FPS
        dt[dt == 0] = 1 / FPS
        pts = bones.points(ip)
        c = slice(1, len(ip) - 1)
        for p, X in enumerate(pts):
            if X.shape[1] == 0 or (only is not None and p not in only):
                continue
            r = rad[p][None, :]
            h = X[c, :, 2] - floor - r
            out["floor_h"][p, t0:t1] = h.min(axis=1)
            sp = np.linalg.norm(X[2:] - X[:-2], axis=2) / dt[:, None]
            out["floor_v"][p, t0:t1] = _zone_median(sp, h, band)
            for i, o in enumerate(objs):
                R, pos = o.R[ip], o.pos[ip]
                L = (X - pos[:, None]) @ R                                  # 물체 좌표계
                d = np.maximum(_query(L[c], *trees[i], cap + float(rad[p].max())) - r, 0.0)   # 살 두께를 뺀 거리
                d[d > cap] = np.inf                                         # cap보다 멀면 inf
                out["dist"][p, i, t0:t1] = np.minimum(d.min(axis=1), cap)
                if not np.isfinite(d).any():
                    continue
                rel = np.linalg.norm(L[2:] - L[:-2], axis=2) / dt[:, None]
                Lc = L[c]
                w2 = Lc @ R[2:].transpose(0, 2, 1) + pos[2:, None]
                w0 = Lc @ R[:-2].transpose(0, 2, 1) + pos[:-2, None]
                ov = np.linalg.norm(w2 - w0, axis=2) / dt[:, None]
                out["rel"][p, i, t0:t1] = _zone_median(rel, d, band)
                out["objv"][p, i, t0:t1] = _zone_median(ov, d, band)
    for i in range(N):
        for k in ("dist", "rel", "objv"):
            out[k][:, i, lost[i]] = np.nan
    return out


def object_distances(objs, fixed, floor, cfg, chunk=64, pairs=True):
    """물체 ~ 물체 표면 최소 거리 pair (N, N, T)와 받침 on (N, N, T): i의 닿은 자리가 i의 바닥 면이면 i가 j 위에 놓임.
    물체 ~ 바닥 low (N, T): 물체 가장 낮은 점 − 바닥. 둘 다 고정물인 쌍은 재지 않는다 (inf).
    pairs=False: low만 잼 (pair·on은 None, 물체가 많을 때 시간 대부분이 쌍 거리)."""
    oc = cfg["object"]
    N = len(objs)
    T = objs[0].pos.shape[0] if N else 0
    rng = np.random.default_rng(0)
    pair = np.full((N, N, T), np.inf, np.float32) if pairs else None
    on = np.zeros((N, N, T), dtype=bool) if pairs else None
    low = np.full((N, T), np.inf, np.float32)
    src = [o.pts if getattr(o, "fine", None) is None else o.fine for o in objs]
    samp = [s if len(s) <= oc["sample"] else s[rng.choice(len(s), oc["sample"], replace=False)] for s in src]
    trees = [_tree_box(o) for o in objs]
    cap = cfg["cap"]
    for t0 in range(0, T, chunk):
        t = np.arange(t0, min(T, t0 + chunk))
        W = [samp[i] @ o.R[t].transpose(0, 2, 1) + o.pos[t][:, None] for i, o in enumerate(objs)]
        zmin = [w[:, :, 2].min(axis=1) for w in W]
        for i in range(N):
            low[i, t] = zmin[i] - floor
        if not pairs:
            continue
        still = [np.ptp(o.pos[t], axis=0).max() < 1e-4 and np.ptp(o.R[t], axis=0).max() < 1e-4 for o in objs]
        for i in range(N):
            for j in range(N):
                if i == j or (fixed[i] and fixed[j]):
                    continue
                k = slice(0, 1) if still[i] and still[j] else slice(None)     # 둘 다 멈춰 있으면 첫 프레임만 잰다
                o = objs[j]
                L = (W[i][k] - o.pos[t[k]][:, None]) @ o.R[t[k]]
                d = _query(L, *trees[j], cap)
                dmin = d.min(axis=1)
                pair[i, j, t] = np.minimum(pair[i, j, t], dmin)
                pair[j, i, t] = np.minimum(pair[j, i, t], dmin)
                close = np.isfinite(d) & (d <= dmin[:, None] + cfg["couple"]["band"])
                bottom = W[i][k][:, :, 2] <= zmin[i][k][:, None] + oc["band"]
                on[i, j, t] = (close & bottom).sum(axis=1) >= 0.5 * close.sum(axis=1).clip(1)
    for i, o in enumerate(objs):                                   # 추적이 끊긴 프레임은 NaN
        lost = ~(np.isfinite(o.pos).all(axis=1) & np.isfinite(o.R).all(axis=(1, 2)))
        if pairs:
            pair[i, :, lost] = np.nan
            pair[:, i, lost] = np.nan
        low[i, lost] = np.nan
    return pair, on, low


# ---------------------------------------------------------------- 라벨
def _ffill(x, fill):
    """NaN을 앞뒤 값으로 채운다. 전부 NaN이면 fill."""
    x = np.asarray(x, float).copy()
    ok = np.isfinite(x)
    if not ok.any():
        return np.full(len(x), fill)
    i = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(i, out=i)
    x = x[i]
    first = np.argmax(ok)
    x[:first] = x[first]
    return x


def close_mask(dist, near, far, c):
    """가까움 (T,): 히스테리시스 → 짧은 떨어짐 잇기 → 짧은 가까움 버리기"""
    m = _hyst(np.nan_to_num(dist, nan=np.inf), near, far)
    return drop_short(fill_gaps(m, sec(c["gap"])), sec(c["min_dur"]))


def coupled_mask(rel, objv, close, cc):
    """같이 움직임 (T,): 닿은 자리 물체 점이 move_on 이상으로 움직이고, 부위 점의 물체 좌표계 속력이 그 slip배 아래."""
    n = sec(cc["smooth"])
    r = uniform_filter1d(_ffill(rel, 0.0), n, mode="nearest")
    v = uniform_filter1d(_ffill(objv, 0.0), n, mode="nearest")
    m = close & (v >= cc["move_on"]) & (r <= cc["slip"] * v)
    return drop_short(fill_gaps(m, sec(cc["gap"]), allow=close), sec(cc["min_dur"]))


def loose_mask(dist, rel, objv, cfg):
    """모양 밖 같이 움직임 (T,): 표면에서 조금 떨어져 있어도(loose.near) 물체가 움직이는 내내 부위 점이 물체에 붙어 움직인다.
    물체 모양이 덜 맞거나 모양에 없는 부분(손잡이)을 잡았을 때를 잡는다. 설정에 loose가 없으면 쓰지 않는다."""
    lc = cfg.get("loose")
    if not lc:
        return np.zeros(len(dist), dtype=bool)
    wide = close_mask(dist, lc["near"], lc["far"], cfg)
    return coupled_mask(rel, objv, wide, {**cfg["couple"], "slip": lc["slip"], "min_dur": lc["min_dur"]})
