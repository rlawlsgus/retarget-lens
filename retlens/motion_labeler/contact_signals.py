"""손·몸 ~ 물체 거리·속력 신호 (판정 전): 한 사람의 입력 dict(core.object_input)에서 잰다. 설정 = contact.yaml.

- 부위 점: 손 = 손바닥 중심 + 손가락 마디, 나머지 = 뼈를 따라 놓은 점. 점마다 살 두께(키에 비례)를 뺀 거리
- 물체: 표면 점. 속이 찬 물체(닫힌 메시)는 속 점도 써서, 표면을 파고든 손가락의 거리가 0에 가깝게 나온다
"""

from __future__ import annotations

import json

import numpy as np

from . import body_signals as signals, contact as ct, objects as ol
from .util import _hyst, drop_short, sec


def load_parts(d, cfg):
    """입력 dict → (물체 목록, 몸 부위 점, 바닥 높이)"""
    off, fo = d["obj_off"], d["obj_off_fine"]
    solid = d["obj_solid"] if "obj_solid" in d else np.zeros(len(d["obj_ids"]), bool)
    objs = []
    for i, n in enumerate(d["obj_ids"]):
        o = ol.Obj(str(n), "free", d["obj_pos"][i].astype(np.float64), d["obj_rot"][i].astype(np.float64),
                   d["obj_pts"][off[i]:off[i + 1]].astype(np.float64))
        o.fine = d["obj_pts_fine"][fo[i]:fo[i + 1]].astype(np.float64)
        if solid[i]:
            ff = d["obj_off_fill"]
            o.fill = d["obj_fill"][ff[i]:ff[i + 1]].astype(np.float64)
        objs.append(o)
    P = d["P"].astype(np.float64)
    dims = json.loads(str(d["dims"]))
    _, floor, _ = signals.from_joints(P, dims)
    k = dims["stature"] / 1.70                                       # 살 두께는 키에 비례
    rad = {a: (v * k if a != "head_len" else v * k) for a, v in cfg["bones"].items()}
    bones = ct.Bones(P, d["hand"].astype(np.float64), dims, rad)
    return objs, bones, floor


def object_motion(objs, oc):
    fixed, moving = [], []
    for o in objs:
        w = o.to_world(o.box)
        fixed.append(np.linalg.norm(w - w[0], axis=2).max() < oc["fixed_move"])
        moving.append(drop_short(_hyst(-ol.object_speed(o), -oc["move_on"], -oc["move_off"]), sec(oc["min_move"])))
    T = len(objs[0].pos) if objs else 0
    return np.array(fixed, dtype=bool), np.array(moving, dtype=bool).reshape(len(objs), T)


def measure(d, cfg, seq="", hands_only=False):
    """거리·속력 신호 dict. hands_only: 물체 상태(object_state)가 읽는 것만 잰다 (두 손의 거리·속력과 물체 low;
    다른 부위는 NaN, 물체끼리의 pair·on은 없음). 물체가 많을 때 몇 배 빠르다."""
    objs, bones, floor = load_parts(d, cfg)
    fixed, moving = object_motion(objs, cfg["object"])
    D = ct.part_distances(bones, objs, floor, cfg, only=(0, 1) if hands_only else None)
    pair, on, low = ct.object_distances(objs, fixed, floor, cfg, pairs=not hands_only) if objs else \
        (np.zeros((0, 0, bones.T)),) * 3
    out = {"seq": seq, "ids": np.array([o.id for o in objs]), "fixed": fixed, "moving": moving,
           "floor": np.float32(floor), "dist": D["dist"], "rel": D["rel"], "objv": D["objv"], "floor_h": D["floor_h"],
           "floor_v": D["floor_v"], "low": low.astype(np.float32)}
    if pair is not None:
        out.update(pair=pair.astype(np.float32), on=on)
    return out
