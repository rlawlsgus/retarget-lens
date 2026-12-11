r"""단계 층: 작업별 순서 문법에 맞춰 단계 경계를 정렬한다 (하이브리드 HSMM의 구간 Viterbi).

- 문법: 작업마다 쓰는 단계, 허용 전이(같은 단계 반복 포함), 시작·끝 단계. 작업 이름(공개 데이터셋의 파일 이름)에서 고르고,
  모르면 manipulate.
  전이는 조정용 정답에 나타난 단계 전이를 덮도록 정함
- 점수(방출): 프레임 특징(features.py)에 다항 로지스틱 회귀를 학습한 사후확률 ÷ 사전확률의 로그 (emission.py).
  학습은 조정용 분할 정답만 씀 (configs/motion_labeler/phase_emission.npz, 학습 데이터는 그 폴더의 README)
- 정답이 없는 단계는 가까운 단계의 점수를 빌림: 밀고 끌기 ← 운반(걸으며 손이 몸 앞에 고정), 건네기 ← 놓기, 접근 ← 이동
- 구간: 최소 길이와 구간 하나당 비용(과분할 억제)을 둔다. 최대 길이 10초, 같은 단계가 이어지면 합친다
- 최소 길이·구간 비용·규제 세기는 조정용 분할 안에서 참가자를 나눈 교차검증으로 정한다
"""

from __future__ import annotations

import numpy as np

from .. import paths
from .emission import Emission
from .features import frame_features


FPS = 30.0
# 작업 묶음별 문법: (쓰는 단계, 전이 {앞: [뒤...]}, 시작, 끝)
_HAND_CYCLE = {"대기": ["이동", "집기", "조작"], "이동": ["대기", "집기", "조작"], "집기": ["운반", "놓기", "조작"],
               "운반": ["놓기", "조작"], "놓기": ["대기", "이동", "집기", "조작"], "조작": ["대기", "이동", "집기", "놓기"]}
GRAMMARS = {
    "pick_place": (["대기", "이동", "집기", "운반", "놓기"],
                   {"대기": ["이동", "집기"], "이동": ["대기", "집기"], "집기": ["운반", "놓기"], "운반": ["놓기"],
                    "놓기": ["대기", "이동", "집기"]}, ["대기", "이동", "집기"], ["대기", "이동", "놓기"]),
    "manipulate": (["대기", "이동", "집기", "운반", "놓기", "조작"], _HAND_CYCLE, ["대기", "이동", "집기", "조작"],
                   ["대기", "이동", "놓기", "조작"]),
    "push_pull": (["대기", "이동", "밀고 끌기"], {"대기": ["이동", "밀고 끌기"], "이동": ["대기", "밀고 끌기"],
                                             "밀고 끌기": ["대기", "이동"]}, ["대기", "이동", "밀고 끌기"],
                  ["대기", "이동", "밀고 끌기"]),
    # 문 통과·건네기·손 바꾸기·닦기는 들고 지나가기·받아서 놓기가 섞여 손 단계 전체를 허용 (조작 문법과 같음).
    # 건네기는 한 사람 몸만으로 놓기와 가를 신호와 정답이 없어 이번 판에서는 놓기로 붙음
    "door": (["대기", "이동", "집기", "운반", "놓기", "조작"], _HAND_CYCLE, ["대기", "이동", "집기", "조작"],
             ["대기", "이동", "놓기", "조작"]),
    "handover": (["대기", "이동", "집기", "운반", "놓기", "조작"], _HAND_CYCLE, ["대기", "이동", "집기", "조작"],
                 ["대기", "이동", "놓기", "조작", "운반"]),
    "walk": (["대기", "이동"], {"대기": ["이동"], "이동": ["대기"]}, ["대기", "이동"], ["대기", "이동"]),
    # 들고 가는 물건 없이 문만 여닫는 작업 (CeTI o01~o06). 집기·운반·놓기가 붙지 않게 함
    "door_open": (["대기", "이동", "조작"], {"대기": ["이동", "조작"], "이동": ["대기", "조작"], "조작": ["대기", "이동"]},
                  ["대기", "이동", "조작"], ["대기", "이동", "조작"]),
}
# CeTI-Age 작업 코드 첫 글자 → 문법
# o 문 열고 닫기·지나가기 (진짜 문, 상상의 문) / e 여행가방 바닥↔탁자 / g 캔 옮기기 / h 캔을 두 손 사이로 건네 옮기기
# r 수건·옷을 고리에 걸고 다시 들기 / u 의자 위 캔 들어 올렸다 놓기 / w 걷기 (가방 메고, 상자 들고 포함) / s 앉았다 일어서기 / c 보정 자세
CETI_GROUP = {"o": "door_open", "e": "pick_place", "g": "pick_place", "h": "pick_place", "r": "pick_place",
              "u": "pick_place", "w": "walk", "s": "walk", "c": "walk"}


def task_group(dataset: str, task: str, task_group_hint: str = "") -> str:
    """작업 이름 → 문법 묶음."""
    t = (task or "").lower()
    g = (task_group_hint or "").lower()
    if dataset == "CeTI_Age" and t[:1] in CETI_GROUP:
        return CETI_GROUP[t[:1]]
    if dataset == "SSSA_MMH" or dataset == "Hlucny" or g in ("carry", "place") or "lift" in t or "carry" in t:
        return "pick_place"
    if g in ("push_object", "pull_object") or "cart" in t or "walker" in t or "wheelbarrow" in t or "luggage" in t:
        return "push_pull"
    if g == "pass_door" or "door" in t:
        return "door"
    if g == "handover":
        return "handover"
    if dataset in ("100STYLE",) or g == "walk" or t.startswith("gait") or t.startswith("w0"):
        return "walk"
    return "manipulate"
EMISSION = paths.resource("configs", "motion_labeler", "phase_emission.npz")
ALIAS = {"밀고 끌기": "운반", "건네기": "놓기", "접근": "이동"}
_MODEL = {}


def emission_model(path: str = EMISSION) -> Emission:
    if path not in _MODEL:
        _MODEL[path] = Emission.load(path)
    return _MODEL[path]


def phase_scores(L: dict, aux: dict, P: dict, dims: dict, params: dict, model: Emission | None = None) -> dict:
    """{단계: (T,) 점수}."""
    model = model or emission_model()
    sc = model.scores(frame_features(P, dims, L), params.get("scale", 1.0))
    for k, src in ALIAS.items():
        sc.setdefault(k, sc[src])
    return sc


def decode(scores: dict, grammar: str, min_s=0.5, max_s=10.0, seg_cost=2.0):
    """구간 Viterbi (단계 축으로 벡터화). (T,) 단계 이름 배열."""
    phases, trans, starts, ends = GRAMMARS[grammar]
    K = len(phases)
    T = len(next(iter(scores.values())))
    dmin, dmax = max(1, int(round(min_s * FPS))), int(max_s * FPS)
    if T < dmin:
        return np.full(T, phases[0], dtype=object)
    C = np.stack([np.concatenate([[0.0], np.cumsum(scores[p])]) for p in phases])   # (K, T+1)
    logA = np.full((K, K), -np.inf)  # [앞 q, 뒤 k]
    for q, nxt in trans.items():
        if q in phases:
            for p in nxt + [q]:
                if p in phases:
                    logA[phases.index(q), phases.index(p)] = 0.0
    st = np.where([p in starts for p in phases], 0.0, -np.inf)
    end = np.array([p in ends for p in phases])
    V = np.full((T + 1, K), -np.inf)
    bs = np.zeros((T + 1, K), dtype=np.int64)
    bq = np.zeros((T + 1, K), dtype=np.int64)
    ar = np.arange(K)
    with np.errstate(invalid="ignore"):
        for t in range(dmin, T + 1):
            s0 = t - np.arange(dmin, min(dmax, t) + 1)                  # (D,) 구간 시작 후보
            emit = C[:, t][:, None] - C[:, s0] - seg_cost                 # (K, D)
            cand = V[s0][:, :, None] + logA[None]                         # (D, q, k)
            q = cand.argmax(1)                                            # (D, k)
            pm = np.take_along_axis(cand, q[:, None, :], 1)[:, 0, :]
            pm = np.where((s0 == 0)[:, None], st[None, :], pm)
            tot = pm.T + emit                                             # (K, D)
            i = tot.argmax(1)
            V[t] = tot[ar, i]
            bs[t] = s0[i]
            bq[t] = q[i, ar]
    k = int(np.argmax(np.where(end, V[T], -np.inf)))
    if not np.isfinite(V[T, k]):
        k = int(np.argmax(V[T]))
    out = np.empty(T, dtype=object)
    t = T
    while t > 0:
        s, q = int(bs[t, k]), int(bq[t, k])
        out[s:t] = phases[k]
        t, k = s, q
    return out


def _segments(lab):
    b = np.concatenate([[0], np.flatnonzero(lab[1:] != lab[:-1]) + 1, [len(lab)]])
    return [[lab[b[i]], int(b[i]), int(b[i + 1])] for i in range(len(b) - 1)]


def _work_hand_z(P, lo, hi):
    """창 안에서 높이 변화가 큰 손의 손목 높이 (한 손 작업이면 그 손, 두 손이면 둘 중 더 움직인 손)."""
    zl, zr = P["l_wrist"][lo:hi, 2], P["r_wrist"][lo:hi, 2]
    return zl if np.ptp(zl) >= np.ptp(zr) else zr


def refine_object_boundaries(phase, P, win_s=1.0):
    """계획 2.3 경계 규칙으로 물체 사건 경계를 다듬는다.
    - 집기 끝(물체가 받침에서 떨어짐) = 쥔 뒤 손 높이 상승 시작 = 경계 ±win_s 안 손목 높이 최저점
    - 놓기 시작(물체가 받침에 닿음) = 손 하강 끝 = 경계 ±win_s 안 손목 높이 최저점
    - 집기 바로 뒤 놓기(운반 없음)면 두 최저점 사이를 운반으로 둠 (운반 = 받침에서 떨어진 뒤 닿기 전)
    이웃 구간의 길이는 1프레임 이상 남긴다."""
    lab = np.asarray(phase, dtype=object).copy()
    w = int(round(win_s * FPS))
    segs = _segments(lab)
    i = 0
    while i + 1 < len(segs):
        i += 1
        prev, cur = segs[i - 1], segs[i]
        b = cur[1]
        if prev[0] == "집기" and cur[0] == "놓기":
            lo, hi = prev[1] + 1, cur[2] - 1
            if hi - lo < 4:
                continue
            z = _work_hand_z(P, lo, hi)
            mid = (hi - lo) // 2
            g = lo + int(np.argmin(z[:mid]))           # 쥠 (들기 직전 최저점)
            st = lo + mid + int(np.argmin(z[mid:]))   # 닿음 (내려놓은 최저점)
            if st - g >= int(0.3 * FPS):
                prev[2], cur[1] = g, st
                segs.insert(i, ["운반", g, st])
                i += 1
            continue
        if prev[0] == "집기" or cur[0] == "놓기":
            lo, hi = max(prev[1] + 1, b - w), min(cur[2] - 1, b + w)
            if hi - lo < 2:
                continue
            t = lo + int(np.argmin(_work_hand_z(P, lo, hi)))
            prev[2], cur[1] = t, t
    out = np.empty(len(lab), dtype=object)
    for name, a, e in segs:
        out[a:e] = name
    return out


def object_event_times(phase, P, win_s=1.0):
    """물체 사건 시각 추정 (계획 2.3): 단계 구간은 그대로 두고, 경계 규칙으로 다듬은 순서에서
    들림 = 집기가 끝나는 프레임, 놓임 = 놓기가 시작하는 프레임. [(종류, 프레임)]."""
    ref = refine_object_boundaries(phase, P, win_s)
    out = []
    for t in range(1, len(ref)):
        if ref[t - 1] == "집기" and ref[t] != "집기":
            out.append(("lift", t))
        if ref[t] == "놓기" and ref[t - 1] != "놓기":
            out.append(("set", t))
    return out


def label_phases(L, aux, P, dims, grammar, params, model: Emission | None = None):
    sc = phase_scores(L, aux, P, dims, params, model)
    ph = decode(sc, grammar, params["min_s"], params["max_s"], params["seg_cost"])
    if params.get("refine", False):
        ph = refine_object_boundaries(ph, P, params.get("refine_win_s", 1.0))
    return ph
DEFAULT = {"min_s": 0.5, "max_s": 10.0, "seg_cost": 2.0, "scale": 1.0, "l2": 1.0}  # 조정용 분할에서 다시 정함
