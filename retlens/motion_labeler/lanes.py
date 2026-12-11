r"""부위 레인: RetLens 동작 트랙 → 라벨러의 레인 이름 + EAWS 자세 격자 속성.

레인과 값
- 이동: 서 있음 / 걷기 / 제자리 돌기 / 발 옮기기 / 기타(달리기·점프·매달림)
- 자세(받침 형태): 서기 / 앉기 / 쪼그림 / 무릎 꿇음 / 눕기 / 낮추기 / 높이기 / 기타(네발·거꾸로).
  RetLens가 앉음으로 본 프레임이라도 몸 질량중심(Winter 2009 체절 질량비)이 발뒤꿈치보다 앞이면 쪼그림
- 굽힘(자세 속성): U(0~20°) / BF(20~60°) / BS(60° 초과) — EAWS 자세 절의 몸통 굽힘 구간.
  골반→가슴 벡터가 수직과 이루는 각
- 왼손·오른손: 휴지 / 작업. 작업 여부는 단계 층과 맞춤(손 단계 구간에서만 작업, hands_with_phase).
  어느 손인지는 운동학: RetLens 손 트랙(위팔 45° 이상·바닥 높이 손) 또는 팔꿈치 굽힘 60° 이상
  (RULA 아래팔 작업 범위 60~100°의 하한). 손 단계인데 어느 손도 해당하지 않으면 두 손 모두 작업
- 팔 높이(손 속성): 보통 / OS(팔꿈치가 어깨 높이 이상) / OH(손목이 머리 위) — EAWS 5·6번 구분
- 발 지지: 양발 / 왼발 / 오른발 / 없음 (RetLens stance: 발뒤꿈치나 발끝이 0.3 m/s보다 느리고 받침 위 0.2 m 안)
"""

from __future__ import annotations

import numpy as np

from ..autolabel import segment, signals


MOVE = {"정지": "서 있음", "발 옮기기": "발 옮기기", "걷기": "걷기", "계단 오르기": "걷기", "계단 내리기": "걷기",
        "제자리 회전": "제자리 돌기", "달리기": "기타", "점프": "기타", "매달림": "기타"}
BASE = {"선 자세": "서기", "허리 굽힘": "서기", "쪼그림": "쪼그림", "앉음": "앉기", "무릎 꿇기": "무릎 꿇음",
        "누움": "눕기", "네발 자세": "기타", "거꾸로": "기타"}
EAWS_BEND = (20.0, 60.0)  # EAWS 자세 절: 앞으로 20~60° (3번), 60° 넘게 (4번)


def trunk_angle(P):
    v = P["spine3"] - P["pelvis"]
    return np.degrees(np.arccos(np.clip(v[:, 2] / (np.linalg.norm(v, axis=1) + 1e-9), -1, 1)))


def lanes(P, dims):
    """{레인: (T,) 값} 과 보조 신호(단계 정렬에 씀)."""
    cfg = segment.params()
    f, _, _ = signals.from_joints(P, dims)
    tr, steps = segment.tracks(f, dims, cfg)
    st = segment.stance(f, cfg["contact"])
    T = len(tr["이동"])
    move = np.array([MOVE.get(x, "기타") for x in tr["이동"]], dtype=object)
    base = []
    for x, k in zip(tr["자세"], tr["자세전환"]):
        if "→" in x:
            a, b = x.split("→", 1)
            if BASE.get(a) == BASE.get(b):   # 선 자세↔허리 굽힘: 받침 형태는 그대로(서기), 굽힘 속성만 바뀜
                base.append(BASE.get(a, "기타"))
            else:
                base.append("낮추기" if k in ("앉기", "낮추기") else "높이기")
        else:
            base.append(BASE.get(x, "기타"))
    # 받침 없이 쪼그린 자세는 몸 질량중심이 발 위에 있어야 균형이 맞음 → 앉음으로 나왔어도 질량중심이 발뒤꿈치보다
    # 앞이면 쪼그림 (RetLens 앉음 규칙 "골반이 발 뒤"는 깊은 쪼그림에서도 참이 됨)
    base = np.array(base, dtype=object)
    base[(base == "앉기") & com_over_feet(P)] = "쪼그림"
    ang = trunk_angle(P)
    bend = np.where(ang < EAWS_BEND[0], "U", np.where(ang <= EAWS_BEND[1], "BF", "BS")).astype(object)
    out = {"이동": move, "자세": np.array(base, dtype=object), "굽힘": bend}
    for s, name in (("l", "왼손"), ("r", "오른손")):
        out[name] = np.where(tr[name] == "휴지", "휴지", "작업").astype(object)
        oh = P[f"{s}_wrist"][:, 2] > P["head"][:, 2]
        os_ = P[f"{s}_elbow"][:, 2] >= P[f"{s}_shoulder"][:, 2]
        out[name + " 높이"] = np.where(oh, "OH", np.where(os_, "OS", "보통")).astype(object)
    l, r = st["l"], st["r"]
    out["발 지지"] = np.where(l & r, "양발", np.where(l, "왼발", np.where(r, "오른발", "없음"))).astype(object)
    # 레인 최소 길이 0.5초 (계획 2.3): 더 짧은 구간은 긴 이웃에 합침. 발 지지는 프레임 값이라 그대로
    for k in ("이동", "자세", "굽힘", "왼손", "오른손", "왼손 높이", "오른손 높이"):
        out[k] = segment.smooth_labels(out[k], 0.5)
    aux = {"trunk_angle": ang, "carry2": tr["양손"] == "들기", "walking": move == "걷기",
           "hand_raw_l": tr["왼손"], "hand_raw_r": tr["오른손"], "T": T}
    return out, aux
HAND_PHASES = ("집기", "운반", "놓기", "조작", "밀고 끌기", "건네기")
ELBOW_WORK = 60.0  # RULA 아래팔: 팔꿈치 굽힘 60~100°가 작업 자세 범위 (McAtamney & Corlett 1993)


def _elbow_flex(P, s):
    a, b, c = P[f"{s}_shoulder"], P[f"{s}_elbow"], P[f"{s}_wrist"]
    u = (a - b) / (np.linalg.norm(a - b, axis=1, keepdims=True) + 1e-9)
    w = (c - b) / (np.linalg.norm(c - b, axis=1, keepdims=True) + 1e-9)
    return 180.0 - np.degrees(np.arccos(np.clip((u * w).sum(1), -1, 1)))


def hands_with_phase(L, aux, P, phase):
    """왼손·오른손 레인을 단계 층에 맞춰 다시 정함 (위 설명). L을 고쳐서 돌려줌."""
    hc = segment.params()["hand"]
    fps = 30.0
    flags = {}
    for s, name in (("l", "왼손"), ("r", "오른손")):
        e = _elbow_flex(P, s) >= ELBOW_WORK
        e = segment.drop_short(segment.fill_gaps(e, int(hc["min_gap"] * fps)), int(hc["min_ext"] * fps))
        flags[name] = e | (aux[f"hand_raw_{s}"] != "휴지")
    hp = np.isin(phase, HAND_PHASES)
    none = ~flags["왼손"] & ~flags["오른손"]
    for name in ("왼손", "오른손"):
        v = hp & (flags[name] | none)
        L[name] = segment.smooth_labels(np.where(v, "작업", "휴지").astype(object), 0.5)
    return L
# Winter 2009 (Biomechanics and Motor Control of Human Movement, 4판 표 4.1): 체절 질량비와 몸쪽 끝에서 질량중심까지의 비율
SEGMENTS = [  # (몸쪽 관절, 먼쪽 관절, 질량비, 질량중심 위치비)
    ("l_hip", "l_knee", 0.100, 0.433), ("r_hip", "r_knee", 0.100, 0.433),
    ("l_knee", "l_ankle", 0.0465, 0.433), ("r_knee", "r_ankle", 0.0465, 0.433),
    ("l_ankle", "l_foot", 0.0145, 0.50), ("r_ankle", "r_foot", 0.0145, 0.50),
    ("l_shoulder", "l_elbow", 0.028, 0.436), ("r_shoulder", "r_elbow", 0.028, 0.436),
    ("l_elbow", "l_wrist", 0.022, 0.682), ("r_elbow", "r_wrist", 0.022, 0.682),   # 아래팔+손
    ("pelvis", "spine3", 0.497, 0.50), ("head", "head", 0.081, 0.0)]           # 몸통, 머리·목


def body_com(P):
    tot = sum(m for _, _, m, _ in SEGMENTS)
    return sum(m * (P[a] + f * (P[b] - P[a])) for a, b, m, f in SEGMENTS) / tot


def com_margin(P):
    """질량중심의 수평 투영이 발뒤꿈치 선보다 앞에 있는 거리(m, 뒤면 음수). 앞쪽 = 엉덩 관절 좌우 축에 수직인 수평 방향.
    발뒤꿈치 = 발목에서 발목→발끝 길이의 1/3만큼 뒤 (발목은 발 길이의 약 1/4 지점)."""
    lr = P["l_hip"] - P["r_hip"]
    fwd = np.stack([lr[:, 1], -lr[:, 0], np.zeros(len(lr))], 1)   # 왼쪽 × 위 = 앞
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    c = (body_com(P) * fwd).sum(1)
    heel = np.minimum(*[((P[f"{s}_ankle"] - (P[f"{s}_foot"] - P[f"{s}_ankle"]) / 3) * fwd).sum(1) for s in "lr"])
    return c - heel


def com_over_feet(P):
    """질량중심의 수평 투영이 발뒤꿈치 선보다 앞(발 위)인지 (com_margin ≥ 0)."""
    return com_margin(P) >= 0


def eaws_code(base, bend, arm_l, arm_r):
    """프레임별 EAWS 자세 번호 (1·3·4·5·6 서기, 7~11 앉기, 12~14 무릎 꿇기·쪼그리기, 15 눕기, 0 = 해당 없음).
    팔 높이가 굽힘보다 앞섬 (손이 머리 위면 6, 팔꿈치가 어깨 위면 5)."""
    T = len(base)
    out = np.zeros(T, dtype=np.int16)
    oh = (arm_l == "OH") | (arm_r == "OH")
    os_ = (arm_l == "OS") | (arm_r == "OS")
    stand = base == "서기"
    out[stand] = np.where(bend[stand] == "BS", 4, np.where(bend[stand] == "BF", 3, 1))
    out[stand & os_] = 5
    out[stand & oh] = 6
    sit = base == "앉기"
    out[sit] = np.where(bend[sit] == "U", 8, 9)
    out[sit & os_] = 10
    out[sit & oh] = 11
    kn = (base == "쪼그림") | (base == "무릎 꿇음")
    out[kn] = np.where(bend[kn] == "U", 12, 13)
    out[kn & (os_ | oh)] = 14
    out[base == "눕기"] = 15
    return out
