"""라벨러 한 클립 계산: 몸 라벨, 물체가 있는 모션의 최종 라벨(몸 + 물체 상태 덮기), 라벨 구간 행."""

from __future__ import annotations

import json
import os

import numpy as np

from .. import paths
from . import phases as ph
from ..autolabel.signals import JOINTS
from .lanes import eaws_code, hands_with_phase, lanes


LANES = ["이동", "자세", "굽힘", "왼손", "오른손", "왼손 높이", "오른손 높이", "발 지지"]
FINAL_KEEP = ["이동", "자세", "굽힘", "왼손 높이", "오른손 높이", "발 지지", "EAWS"]
PARAMS = paths.resource("configs", "motion_labeler", "phase_params.json")
FPS = 30.0


def load_params(path=PARAMS):
    params = dict(ph.DEFAULT)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        params.update(cfg.get("params", cfg))
    return params


def body_labels(pos, dims, info, params, model=None):
    """공통 형식 위치 (T, 17, 3) (저장본처럼 float32) + dims + info{dataset, task_raw, task_group} → (레인 dict, 문법).
    레인 dict에는 단계·부위 레인·EAWS와 _ev_lift·_ev_set(물체 사건 프레임)이 있다."""
    pos = np.asarray(pos)
    P = {k: pos[:, i].astype(np.float64) for i, k in enumerate(JOINTS)}
    dims = json.loads(json.dumps(dims))
    L, aux = lanes(P, dims)
    grammar = ph.task_group(info.get("dataset", ""), info.get("task_raw", ""), info.get("task_group", ""))
    L["단계"] = ph.label_phases(L, aux, P, dims, grammar, params, model)
    L = hands_with_phase(L, aux, P, L["단계"])
    ev = ph.object_event_times(L["단계"], P)
    L["_ev_lift"] = np.array([t for k, t in ev if k == "lift"], dtype=np.int32)
    L["_ev_set"] = np.array([t for k, t in ev if k == "set"], dtype=np.int32)
    L["EAWS"] = eaws_code(L["자세"], L["굽힘"], L["왼손 높이"], L["오른손 높이"]).astype(str).astype(object)
    return L, grammar


def merge_final(B, O):
    """물체가 있는 모션의 최종 라벨: 몸 라벨 B에 물체 상태 O를 덮음.
    그대로 = FINAL_KEEP, 왼손·오른손 = 물체를 다루는 프레임은 손별 subtask, 단계 = O의 단계, 사건 = O의 사건.
    → (레인 dict, 들림 프레임, 놓임 프레임)"""
    T = min(len(B["단계"]), len(O["단계"]))
    L = {k: np.asarray(B[k])[:T].astype(object) for k in FINAL_KEEP}
    L["단계"] = np.asarray(O["단계"])[:T].astype(object)
    for h in ("왼손", "오른손"):
        sub = np.asarray(O[f"{h} subtask"])[:T].astype(object)
        L[h] = np.where(sub != "", sub, np.asarray(B[h])[:T].astype(object))
    return L, np.asarray(O["event_lift"]).astype(np.int32), np.asarray(O["event_set"]).astype(np.int32)


def segments(lab):
    lab = np.asarray(lab, dtype=object)
    b = np.concatenate([[0], np.where(lab[1:] != lab[:-1])[0] + 1, [len(lab)]])
    return [(lab[b[i]], int(b[i]), int(b[i + 1])) for i in range(len(b) - 1)]


def label_rows(L, lift, put, digits=3):
    """라벨 CSV 행 [track, label, start_s, end_s]: 단계 + 부위 레인, 물체 사건(들림·놓임)은 1프레임 구간.
    digits=None이면 반올림하지 않음 (RetLens 라벨러: RetLens가 시각을 반올림 없이 저장해 경계 프레임이 그대로 남게)."""
    sec = (lambda f: f / FPS) if digits is None else (lambda f: round(f / FPS, digits))  # noqa: E731
    rows = []
    for track in ["단계"] + LANES:
        for lab, s, e in segments(L[track]):
            rows.append([track, lab, sec(s), sec(e)])
    for name, ts in (("들림", lift), ("놓임", put)):    # 사건 = 1프레임 구간 (RetLens는 끝 > 시작인 구간만 받음)
        for t in ts:
            rows.append(["물체 사건", name, sec(int(t)), sec(int(t) + 1)])
    return rows
