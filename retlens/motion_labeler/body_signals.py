"""30fps 프레임별 신호. 관절 위치(T, 22, 3)에서 바로 계산한다.

변환 시험(좌우 반전, 회전, 프레임 수 변경 등)도 같은 함수를 거치도록, 파일 읽기와 신호 계산을 나눴다.
높이는 시퀀스별로 추정한 바닥 기준이고, 길이 비율은 체형(키, 다리, 팔, 허벅지)으로 나눈 값이다.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from .joints import J, _floor


FPS = 30.0
UP = np.array([0.0, 0.0, 1.0])


def _smooth(x, sec):
    n = max(1, int(round(sec * FPS)))
    return uniform_filter1d(x, size=n, axis=0, mode="nearest") if n > 1 else x


def _vel(x, sec):
    return np.gradient(_smooth(x, sec), 1.0 / FPS, axis=0)


def _angle(a, b):
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def support_velocity(P, dims, low=0.03, min_speed=0.2):
    """지지면의 수평 속도. 바닥 가까이 있는 발 점들의 수평 속도 중앙값: 땅이면 0, 트레드밀이면 벨트 속도.
    발 점은 대부분의 시간 동안 지지면에 붙어 있으므로 중앙값은 지지면 속도가 된다."""
    vs, hs = [], []
    for s in ("l", "r"):
        for name, off in ((f"{s}_ankle", dims["h_ankle"]), (f"{s}_foot", dims["h_toe"])):
            x = P[:, J[name]]
            hs.append(x[:, 2] - off)
            vs.append(_vel(x, 0.1)[:, :2])
    h = np.concatenate(hs)
    v = np.concatenate(vs)
    m = h < np.percentile(h, 5) + low
    if m.sum() < 10:
        return np.zeros(2)
    belt = np.median(v[m], axis=0)
    return belt if np.linalg.norm(belt) >= min_speed else np.zeros(2)


def from_joints(P, dims):
    """P: (T, 22, 3) 30fps 월드 관절 위치(z 위, m). 반환: (dict of (T,) 배열, 바닥 높이, 지지면 속도).
    지지면이 움직이면(트레드밀) 지지면과 함께 움직이는 좌표계로 옮겨 계산한다: 디딘 발이 멈춰 있고 몸이 나아간다."""
    belt = support_velocity(P, dims)
    if belt.any():
        P = P.copy()
        t = np.arange(P.shape[0]) / FPS
        P[:, :, :2] -= belt[None, None, :] * t[:, None, None]
    f, floor = _from_joints(P, dims)
    return f, floor, belt


def _from_joints(P, dims):
    jp = lambda n: P[:, J[n]]
    S, A = dims["stature"], dims["arm"]

    # 발: 발뒤꿈치 쪽(발목 관절을 발바닥으로 내린 점)과 발끝. 둘 중 하나라도 멈춰 있으면 디딘 것으로 본다
    raw = {}
    for s in ("l", "r"):
        ank, toe = jp(f"{s}_ankle"), jp(f"{s}_foot")
        raw[s] = (ank[:, 2] - dims["h_ankle"], toe[:, 2] - dims["h_toe"],
                  np.linalg.norm(_vel(ank, 0.1), axis=1), np.linalg.norm(_vel(toe, 0.1), axis=1),
                  (ank + toe) / 2)
    floor = _floor(np.minimum(raw["l"][0], raw["l"][1]), np.minimum(raw["r"][0], raw["r"][1]),
                   np.minimum(raw["l"][2], raw["l"][3]), np.minimum(raw["r"][2], raw["r"][3]))

    pel = jp("pelvis")
    v_pel = _vel(pel, 0.33)
    left = jp("l_hip") - jp("r_hip")
    fwd = np.cross(left, UP)
    fwd[:, 2] = 0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    lft = np.cross(UP, fwd)
    yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))

    f = {
        "pelvis_x": pel[:, 0], "pelvis_y": pel[:, 1],
        "pelvis_h": (pel[:, 2] - floor) / dims["pelvis_h"],          # 1.0 = 선 자세 골반(엉덩관절) 높이
        "pelvis_vz": v_pel[:, 2],
        "speed": np.linalg.norm(v_pel[:, :2], axis=1),
        "v_fwd": (v_pel[:, :2] * fwd[:, :2]).sum(1),
        "yaw": np.degrees(yaw),
        "yaw_rate": np.degrees(np.gradient(_smooth(yaw, 0.33), 1.0 / FPS)),
        # 몸통 굽힘: 골반 → 가슴(spine3) 벡터가 연직에서 기운 각 (쉬는 자세에서 1.3°)
        "trunk": _angle(jp("spine3") - pel, np.broadcast_to(UP, pel.shape)),
        "head_rel": jp("head")[:, 2] - pel[:, 2],
    }
    feet_mid = (jp("l_ankle") + jp("r_ankle")) / 2
    # 골반이 두 발목 중앙보다 뒤에 있는 거리 / 허벅지 길이 (의자에 앉으면 약 1, 쪼그리면 0 근처)
    f["pelvis_behind"] = -((pel - feet_mid)[:, :2] * fwd[:, :2]).sum(1) / dims["thigh"]
    for s in ("l", "r"):
        heel_h, toe_h, heel_v, toe_v, mid = raw[s]
        f[f"heel_h_{s}"] = heel_h - floor
        f[f"toe_h_{s}"] = toe_h - floor
        f[f"heel_v_{s}"] = heel_v
        f[f"toe_v_{s}"] = toe_v
        f[f"foot_x_{s}"], f[f"foot_y_{s}"], f[f"foot_z_{s}"] = mid[:, 0], mid[:, 1], mid[:, 2] - floor
        hip, knee, ank = jp(f"{s}_hip"), jp(f"{s}_knee"), jp(f"{s}_ankle")
        f[f"knee_flex_{s}"] = 180.0 - _angle(hip - knee, ank - knee)   # 0 = 무릎 폄
        f[f"knee_h_{s}"] = knee[:, 2] - floor
        sh, el, w = jp(f"{s}_shoulder"), jp(f"{s}_elbow"), jp(f"{s}_wrist")
        # 위팔 올림각: 위팔(어깨 → 팔꿈치)과 몸통 아래 방향(가슴 → 골반) 사이 각. 0 = 팔을 몸통 옆에 내림
        f[f"arm_elev_{s}"] = _angle(el - sh, pel - jp("spine3"))
        f[f"hand_h_{s}"] = (w[:, 2] - floor) / S                      # 0 = 바닥, 1 = 키
        f[f"hand_below_pelvis_{s}"] = (pel[:, 2] - w[:, 2]) / S
        f[f"hand_fwd_{s}"] = ((w - jp("spine3"))[:, :2] * fwd[:, :2]).sum(1)
        f[f"hand_v_{s}"] = np.linalg.norm(_vel(w - pel, 0.1), axis=1)  # 골반 기준 손목 속도
        f[f"hand_wv_{s}"] = np.linalg.norm(_vel(w, 0.1), axis=1)       # 월드 손목 속도
    f["hands_dist"] = np.linalg.norm(jp("l_wrist") - jp("r_wrist"), axis=1)
    return {k: np.asarray(v, dtype=np.float32) for k, v in f.items()}, floor
