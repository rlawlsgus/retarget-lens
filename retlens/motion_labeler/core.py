"""모션 라벨러의 진입: label(human, context) → {"segments": [(트랙, 라벨, 시작 s, 끝 s)], "notes": [...]}.

- 몸 라벨 (모든 사람 모션): 단계(학습한 점수 모델 + 작업별 순서 문법), 이동, 자세, 굽힘, 왼손·오른손, 손 높이, 발 지지.
  작업은 공개 데이터셋의 파일 이름으로 알아내고(CeTI-Age, AnDy, 100STYLE), 모르면 기본 문법(manipulate)
- 물체 상태 (움직이는 물체가 함께 기록된 모션): RetLens가 모션과 함께 읽은 물체(FBX 안의 물체, 같은 테이크의 소품 파일:
  retlens.props. 모양은 메시나 모양 파일 props.yaml)의 자세와 모양으로 손마다 집기·운반·놓기·밀고 끌기·열기·닫기와
  들림·놓임을 붙이고, 단계도 그것으로 정한다 (object_state). 어느 물체에나 같은 규칙이다. 모양이 없는 물체는 쓰지 않는다
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import re
import warnings

import numpy as np
import yaml

from .. import paths
from ..autolabel import body as autolabel_body
from ..autolabel.signals import FPS, JOINTS as JOINTS17, resample
from .common import add_head_from_neck_end, common_format, rename_mvn_bvh
from .joints import JOINTS as JOINTS22

CONTACT = paths.resource("configs", "motion_labeler", "contact.yaml")
STYLE_CODES = {"FW", "BW", "SW", "FR", "BR", "SR", "ID", "TR1", "TR2", "TR3"}
FINE_STEP = 0.005     # m: 촘촘한 표면 점 간격 (물체 겉넓이로 개수를 정함)
MAX_FINE = 40000      # 물체 하나의 촘촘한 표면 점 상한
COARSE = 2000         # 성긴 표면 점 (꼭짓점에 더해 겉넓이로 고르게)
FILL_STEP = 0.01      # m: 닫힌 메시 속 점 간격 (큰 물체는 MAX_FILL에 맞춰 넓힘)
MAX_FILL = 30000
FINGER_REACH = 0.30   # m (키 1.70 m 기준): 손목에서 이보다 먼 손 아래 관절은 손가락이 아님 (손에 붙인 도구 뼈 등)
_SHAPES: dict = {}


@functools.lru_cache(maxsize=1)
def contact_cfg() -> dict:
    with open(CONTACT, encoding="utf-8") as f:
        return yaml.safe_load(f)


def label(human, context):
    from . import contact_signals as cs, object_state as obs, pipeline as pl

    src = os.path.abspath(getattr(human, "source", "") or "")
    stem = os.path.splitext(os.path.basename(src))[0]
    h = copy.copy(human)                       # RetLens가 그리는 골격은 그대로 두고 이름만 고친 사본
    h.joint_names = list(human.joint_names)
    fixes = add_head_from_neck_end(h) + rename_mvn_bvh(h)
    pos, dims, notes, floor, _ = common_format(h, fixes)
    info = dataset_info(src, stem)
    B, grammar = pl.body_labels(pos, dims, info, pl.load_params())
    objs, onotes = usable_objects(human)
    if objs:
        cfg = contact_cfg()
        d, dnotes = object_input(h, objs, pos, dims, floor)
        res = obs.label_arrays(d, cs.measure(d, cfg, hands_only=True), None, cfg)
        O, lift, put = obs.take_lanes(res, B["이동"] == "걷기")
        L, lift, put = pl.merge_final(B, {**O, "event_lift": lift, "event_set": put})
        head = f"몸 라벨 + 물체 상태 (물체 {len(objs)}개: {_names([str(x) for x in d['obj_ids']])})"
        onotes += dnotes
    else:
        lift, put = B.pop("_ev_lift"), B.pop("_ev_set")
        L = B
        what = f"데이터셋 {info['dataset']}, 작업 {info['task_raw']}" if info["dataset"] else "데이터셋을 이름으로 알 수 없음"
        head = f"몸 라벨 ({what}, 단계 문법 {grammar})"
    segs = [(t, lab, s, e) for t, lab, s, e in pl.label_rows(L, lift, put, digits=None) if lab]
    return {"segments": segs, "notes": [head] + onotes + notes}


def dataset_info(src, stem):
    """파일 이름 → {dataset, task_raw}: 단계 문법을 고르는 데 쓴다 (phases.task_group)."""
    m = re.search(r"_task-([A-Za-z0-9]+)_", stem)
    if m and "_tracksys-" in stem:
        return {"dataset": "CeTI_Age", "task_raw": m.group(1)}
    base = os.path.basename(src)
    if re.match(r"Participant_\d+_Setup_", base):
        parts = base.replace(".xsens.bvh", "").replace(".bvh", "").split("_")
        return {"dataset": "AnDy", "task_raw": "_".join(parts[2:6])}
    style = os.path.basename(os.path.dirname(src))
    if "_" in stem:
        st, code = stem.rsplit("_", 1)
        if st == style and code in STYLE_CODES:
            return {"dataset": "100STYLE", "task_raw": code}
    return {"dataset": "", "task_raw": stem}


def _names(names, n=3):
    return ", ".join(names[:n]) + (" …" if len(names) > n else "")


def _moves(o) -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a prop lost for the whole clip: all NaN
        return bool(o.moves)


def usable_objects(human):
    """(물체 상태를 잴 물체, 메모): 모양(꼭짓점 4개 이상)이 있는 물체. 그 가운데 하나라도 움직여야 쓴다
    (가구만 있는 모션은 몸 라벨만). 마커(소품 아래의 빈 노드)는 세지 않는다."""
    allo = list(getattr(human, "objects", None) or [])
    if not allo:
        return [], []
    shaped = [o for o in allo if len(o.vertices) >= 4]
    bare = [o.name for o in allo if len(o.vertices) < 4 and not (o.kind == "empty" and o.group)]
    notes = []
    if bare:
        notes.append(f"모양이 없는 물체 {len(bare)}개는 뺌 ({_names(bare)}): 메시나 모양 파일(props.yaml)이 있어야 "
                     "손이 닿았는지 잼")
    if not any(_moves(o) for o in shaped):
        if shaped:
            notes.append("움직이는 물체가 없어 몸 라벨만 붙임")
        return [], notes
    return shaped, notes


# ---------------------------------------------------------------- 물체 상태의 입력
def object_input(h, objs, pos, dims, floor):
    """object_state·contact_signals의 입력 dict (30 fps, z 위, m, 바닥 z = 0)와 메모.
    P (T, 22, 3) joints.JOINTS 순서, hand (2, 21, T, 3) 손바닥 중심 + 손가락 4점 × 5, dims (json),
    obj_ids·obj_pos (N, T, 3)·obj_rot (N, T, 3, 3), 물체 좌표계의 성긴·촘촘한 표면 점과 속 점(이어 붙이고 off로 나눔)."""
    T = len(pos)
    shift = floor if abs(floor) > 0.02 else 0.0     # common_format이 바닥을 옮긴 만큼 (2 cm 안이면 그대로)
    idx = autolabel_body.joint_index(h)
    X = np.asarray(h.positions, dtype=np.float64)

    def at(j):
        """골격 관절 j를 30 fps, 바닥 기준으로."""
        x = resample(X[:, j], h.fps, FPS)[:T].copy()
        x[:, 2] -= shift
        return x

    P = {k: pos[:, i].astype(np.float64) for i, k in enumerate(JOINTS17)}
    P.update(extra_joints(h, idx, P, at))
    hand, notes = hand_points(h, idx, P, dims, at)
    ids, opos, orot, coarse, fine, fill, solid = [], [], [], [], [], [], []
    for o in objs:
        p, R = object_pose(o, h.num_frames, h.fps, T)
        p[:, 2] -= shift
        c, f, inside, s = shape_points(o.vertices, o.faces)
        name, k = o.name, 2
        while name in ids:
            name, k = f"{o.name} ({k})", k + 1
        ids.append(name)
        opos.append(p)
        orot.append(R)
        coarse.append(c)
        fine.append(f)
        fill.append(inside)
        solid.append(s)
    off = lambda x: np.cumsum([0] + [len(v) for v in x])  # noqa: E731
    cat = lambda x: np.concatenate(x).astype(np.float32) if x else np.zeros((0, 3), np.float32)  # noqa: E731
    d = dict(fps=FPS, P=np.stack([P[k] for k in JOINTS22], axis=1).astype(np.float32), hand=hand.astype(np.float32),
             dims=json.dumps(dims), obj_ids=np.array(ids), obj_pos=np.array(opos, np.float32).reshape(len(ids), T, 3),
             obj_rot=np.array(orot, np.float32).reshape(len(ids), T, 3, 3), obj_pts=cat(coarse), obj_off=off(coarse),
             obj_pts_fine=cat(fine), obj_off_fine=off(fine), obj_fill=cat(fill), obj_off_fill=off(fill),
             obj_solid=np.array(solid, bool))
    return d, notes


def extra_joints(h, idx, P, at):
    """17관절에 없는 목·척추 둘·빗장뼈 (몸통 점을 놓는 데만 씀): 목은 머리의 부모 관절(가슴이 아니면),
    척추는 골반 ~ 가슴의 1/3·2/3, 빗장뼈는 가슴 ~ 어깨의 가운데."""
    par = np.asarray(h.parents)
    hp = int(par[idx["head"]])
    out = {"neck": at(hp) if hp >= 0 and hp != idx["spine3"] else (P["spine3"] + P["head"]) / 2,
           "spine1": P["pelvis"] + (P["spine3"] - P["pelvis"]) / 3,
           "spine2": P["pelvis"] + 2 * (P["spine3"] - P["pelvis"]) / 3}
    for s in ("l", "r"):
        out[f"{s}_collar"] = (P["spine3"] + P[f"{s}_shoulder"]) / 2
    return out


def _finger_paths(h, wrist, reach):
    """손목 아래 관절을 따라 끝까지 간 길들 (손목에서 reach보다 먼 관절은 뺌), 긴 것부터."""
    par = np.asarray(h.parents)
    kids: dict[int, list[int]] = {}
    for j, p in enumerate(par):
        kids.setdefault(int(p), []).append(j)
    X0 = np.asarray(h.positions[0], dtype=np.float64)
    near = lambda j: np.isfinite(X0[j]).all() and np.linalg.norm(X0[j] - X0[wrist]) <= reach  # noqa: E731
    paths, todo = [], [[c] for c in kids.get(wrist, []) if near(c)]
    while todo:
        path = todo.pop()
        nxt = [c for c in kids.get(path[-1], []) if near(c)]
        if nxt:
            todo += [path + [c] for c in nxt]
        else:
            paths.append(path)
    return sorted(paths, key=len, reverse=True)


def _four(wrist, chain):
    """손가락 하나의 네 점 (뿌리 → 끝): 관절이 넷 이상이면 끝의 넷, 모자라면 이어서 늘림."""
    if len(chain) >= 4:
        return chain[-4:]
    if len(chain) == 3:
        return chain + [chain[2] + 0.8 * (chain[2] - chain[1])]
    a = chain[0]
    b = chain[1] if len(chain) == 2 else a + 0.8 * (a - wrist)
    return [a + (b - a) * t for t in (0.0, 1 / 3, 2 / 3, 1.0)]


def hand_points(h, idx, P, dims, at):
    """(2, 21, T, 3) 왼손·오른손: 손바닥 중심 + 손가락 다섯의 네 점, 메모. 골격에 손가락 관절이 있으면 그것을 쓰고
    (다섯보다 적으면 있는 것을 되풀이), 없으면 아래팔 방향으로 손목 너머에 손을 한 줄로 어림한다."""
    k = float(dims["stature"]) / 1.70
    T = len(P["pelvis"])
    out = np.empty((2, 21, T, 3))
    guessed = []
    for hi, (s, side) in enumerate((("l", "왼손"), ("r", "오른손"))):
        wrist = P[f"{s}_wrist"]
        paths = _finger_paths(h, idx[f"{s}_wrist"], FINGER_REACH * k)[:5]
        if paths:
            fingers = [_four(wrist, [at(j) for j in path]) for path in paths]
            fingers = [fingers[i % len(fingers)] for i in range(5)]
            palm = wrist + 0.5 * (np.mean([f[0] for f in fingers], axis=0) - wrist)
        else:
            u = wrist - P[f"{s}_elbow"]
            u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
            palm = wrist + u * 0.04 * k
            fingers = [[wrist + u * t * k for t in (0.08, 0.11, 0.14, 0.17)]] * 5
            guessed.append(side)
        out[hi, 0] = palm
        for fi, f in enumerate(fingers):
            out[hi, 1 + 4 * fi:5 + 4 * fi] = np.stack(f)
    notes = [f"손가락 관절이 없어 {'·'.join(guessed)}을 아래팔 방향의 선으로 어림함 (손 ~ 물체 거리가 덜 정확)"] \
        if guessed else []
    return out, notes


def _orthonormal(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.ones(M.shape[:-1])
    D[..., -1] = np.sign(np.linalg.det(U @ Vt))
    return (U * D[..., None, :]) @ Vt


def object_pose(o, n, fps, T):
    """물체 위치 (T, 3)·회전 (T, 3, 3)을 30 fps로: 위치는 선형, 회전은 섞은 뒤 다시 직교화. 앞뒤 프레임 가운데 하나라도
    추적이 끊겼으면(NaN) 그 프레임은 NaN."""
    p = np.asarray(o.positions, dtype=np.float64)[:n]
    R = np.asarray(o.rotations, dtype=np.float64)[:n]
    ok = np.isfinite(p).all(1) & np.isfinite(R).all((1, 2))
    t_src, t_dst = np.arange(len(p)) / fps, np.arange(T) / FPS
    x = np.clip(t_dst, t_src[0], t_src[-1])
    i = np.clip(np.searchsorted(t_src, x, side="right") - 1, 0, max(len(t_src) - 2, 0))
    j = np.minimum(i + 1, len(t_src) - 1)
    w = (x - t_src[i]) / np.maximum(t_src[j] - t_src[i], 1e-12)
    good = ok[i] & ok[j]
    pos = (1 - w)[:, None] * np.nan_to_num(p[i]) + w[:, None] * np.nan_to_num(p[j])
    M = (1 - w)[:, None, None] * np.nan_to_num(R[i]) + w[:, None, None] * np.nan_to_num(R[j])
    M[~good] = np.eye(3)
    rot = _orthonormal(M)
    pos[~good] = np.nan
    rot[~good] = np.nan
    return pos, rot


def shape_points(vertices, faces):
    """물체 좌표계의 (성긴 표면 점, 촘촘한 표면 점, 속 점, 속이 찼는지). 겉넓이로 고르게 뽑아 탁자 윗면처럼 꼭짓점이
    모서리에만 있는 면도 잰다. 속 점은 닫힌 메시만 (손가락이 표면을 파고들어도 거리가 0에 가깝게). 같은 모양은 한 번만 계산."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    key = hashlib.sha1(np.ascontiguousarray(v).tobytes() + np.ascontiguousarray(f).tobytes()).hexdigest()
    if key in _SHAPES:
        return _SHAPES[key]
    coarse, fine, fill, solid = v, v, np.zeros((0, 3)), False
    if len(f):
        import trimesh

        mesh = trimesh.Trimesh(v, f, process=False)
        if mesh.area > 0:
            n = int(np.clip(mesh.area / FINE_STEP ** 2, 1000, MAX_FINE))
            fine = np.concatenate([v, trimesh.sample.sample_surface(mesh, n, seed=0)[0]])
            coarse = np.concatenate([v[::max(1, len(v) // COARSE)], trimesh.sample.sample_surface(mesh, COARSE, seed=1)[0]])
            fill = _inside_points(trimesh.Trimesh(v, f, process=True))
            solid = len(fill) > 0
    if len(_SHAPES) >= 64:
        _SHAPES.clear()
    _SHAPES[key] = out = (coarse, fine, fill, solid)
    return out


def _inside_points(mesh):
    """닫힌 메시 속의 격자 점 (닫히지 않았거나 잴 수 없으면 빈 배열)."""
    try:
        if not mesh.is_watertight or mesh.volume <= 0:
            return np.zeros((0, 3))
        lo, hi = mesh.bounds
        step = max(FILL_STEP, (float(np.prod(hi - lo)) / (2 * MAX_FILL)) ** (1 / 3))
        g = np.stack(np.meshgrid(*[np.arange(a + step / 2, b, step) for a, b in zip(lo, hi)], indexing="ij"), -1)
        g = g.reshape(-1, 3)
        return g[mesh.contains(g)] if len(g) else np.zeros((0, 3))
    except Exception:  # noqa: BLE001 - an inside test that cannot run (no ray backend): surface points only
        return np.zeros((0, 3))
