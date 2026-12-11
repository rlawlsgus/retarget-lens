r"""단계 점수용 프레임 특징 (17관절, 30 fps, z 위, 미터).

- 방향 불변: 골반 진행 방향 좌표(앞·옆·위)로 잰다 → 제자리 회전·이동에 그대로
- 좌우 대칭: 왼손·오른손 값은 작은 값·큰 값으로만 쓴다 → 좌우 반전에 그대로 (단계 라벨에는 좌우가 없음)
- 체격 정규화: 길이는 키(stature)로 나눔
- 앞뒤 맥락: 각 신호의 ±0.25초·±1초 평균, ±0.5초 표준편차, 앞 0.5초 평균 − 뒤 0.5초 평균(올라가는지 내려가는지)
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import uniform_filter1d


FPS = 30.0


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _angle(a, b, c):
    u, w = _unit(a - b), _unit(c - b)
    return np.degrees(np.arccos(np.clip((u * w).sum(-1), -1, 1)))


def base_signals(P: dict, dims: dict, L: dict | None = None) -> tuple[np.ndarray, list[str]]:
    S = float(dims["stature"])
    pel = P["pelvis"]
    lr = P["l_hip"] - P["r_hip"]
    lr[:, 2] = 0
    lr = uniform_filter1d(lr, 15, axis=0)
    fwd = _unit(np.cross(lr, np.array([0.0, 0.0, 1.0])))
    side = _unit(np.cross(np.array([0.0, 0.0, 1.0]), fwd))
    d = lambda x: np.gradient(x, 1 / FPS, axis=0)  # noqa: E731
    cols, names = [], []

    def add(n, v):
        cols.append(np.asarray(v, float))
        names.append(n)

    vp = d(pel)
    add("골반 수평 속도", np.linalg.norm(vp[:, :2], axis=1) / S)
    add("골반 높이", pel[:, 2] / S)
    add("골반 수직 속도", vp[:, 2] / S)
    yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    add("몸 돌기 속도", np.abs(d(yaw)))
    tr = P["spine3"] - pel
    add("몸통 굽힘", np.degrees(np.arccos(np.clip(tr[:, 2] / (np.linalg.norm(tr, axis=1) + 1e-9), -1, 1))) / 90)
    add("머리 높이", P["head"][:, 2] / S)
    per = {}
    for s in "lr":
        w = P[f"{s}_wrist"]
        rel = w - pel
        vr = d(rel)
        sh = P[f"{s}_shoulder"]
        arm = np.linalg.norm(sh - P[f"{s}_elbow"], axis=1) + np.linalg.norm(P[f"{s}_elbow"] - w, axis=1)
        per[s] = {
            "손목 높이": w[:, 2] / S,
            "손목 앞": (rel * fwd).sum(1) / S,
            "손목 옆": np.abs((rel * side).sum(1)) / S,
            "손목 상대 속도": np.linalg.norm(vr, axis=1) / S,
            "손목 수직 속도": d(w[:, 2]) / S,
            "팔 뻗음": np.linalg.norm(w - sh, axis=1) / (arm + 1e-9),
            "팔꿈치 각": _angle(sh, P[f"{s}_elbow"], w) / 180,
            "무릎 각": _angle(P[f"{s}_hip"], P[f"{s}_knee"], P[f"{s}_ankle"]) / 180,
        }
    for k in per["l"]:
        add(k + " 작은", np.minimum(per["l"][k], per["r"][k]))
        add(k + " 큰", np.maximum(per["l"][k], per["r"][k]))
    add("두 손 거리", np.linalg.norm(P["l_wrist"] - P["r_wrist"], axis=1) / S)
    mid = (P["l_wrist"] + P["r_wrist"]) / 2 - pel
    add("두 손 가운데 앞", (mid * fwd).sum(1) / S)
    add("두 손 가운데 높이", (mid[:, 2] + pel[:, 2]) / S)
    if L is not None:
        add("걷기", L["이동"] == "걷기")
        add("손 작업 수", (L["왼손"] == "작업").astype(float) + (L["오른손"] == "작업"))
    X = np.stack(cols, 1)
    return np.nan_to_num(X), names


def context(X: np.ndarray) -> np.ndarray:
    """(T, F) → (T, 5F): ±0.25초 평균, ±1초 평균, ±0.5초 표준편차, 앞−뒤 0.5초 평균 차, 원래 값."""
    m1 = uniform_filter1d(X, 15, axis=0, mode="nearest")
    m2 = uniform_filter1d(X, 61, axis=0, mode="nearest")
    m3 = uniform_filter1d(X, 31, axis=0, mode="nearest")
    sd = np.sqrt(np.maximum(uniform_filter1d(X ** 2, 31, axis=0, mode="nearest") - m3 ** 2, 0))
    h = 15
    pad = np.pad(X, ((h, h), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), pad]), 0)
    T = len(X)
    t = np.arange(T) + h
    fut = (c[t + h + 1] - c[t + 1]) / h
    past = (c[t] - c[t - h]) / h
    return np.hstack([X, m1, m2, sd, fut - past])


def frame_features(P: dict, dims: dict, L: dict | None = None) -> np.ndarray:
    X, _ = base_signals(P, dims, L)
    return context(X)
