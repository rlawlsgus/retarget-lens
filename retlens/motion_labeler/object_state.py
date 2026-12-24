r"""물체 상태 라벨: 물체의 자세와 모양으로 손마다 동작을 붙인다 (물체가 함께 기록된 모션용). 어느 물체에나 같은 규칙.

| 동작              | 시작                              | 끝                                   |
| 집기 (pick)       | 손이 물체 쪽으로 움직이기 시작     | 물체가 받침에서 떨어짐               |
| 운반 (hold)       | 물체가 받침에서 떨어짐             | 물체가 받침에 다시 닿음              |
| 놓기 (place)      | 물체가 받침에 닿음                 | 손이 물체에서 떨어짐                 |
| 밀고 끌기 (slide) | 손이 닿은 채 물체가 움직이기 시작  | 물체가 멈추거나 손이 떨어짐          |
| 열기·닫기         | 손이 손잡이에 닿음                 | 손이 손잡이에서 떨어짐 (문 각도·서랍이 빠져나온 거리가 커지면 열기, 작아지면 닫기) |

측정값과 문턱 (configs/motion_labeler/contact.yaml)
- 손 ~ 물체 거리: 손 점(손바닥 중심 + 손가락 마디, 살 두께를 뺌) ~ 물체 표면 (RetLens가 읽은 메시나 모양 파일).
  접촉 신호(contact_signals)의 거리를 쓰고, 그 신호가 재지 않은 0.15 m 넘는 거리만 성긴 표면 점으로 더 잼
- 닿음 = contact.close_mask(hand.near 4 cm 안에서 켜짐, hand.far 5.6 cm 밖에서 꺼짐) 또는
  loose_mask(10 cm 안에서 물체와 같이 움직임: 물체 모양이 덜 맞거나 모양에 없는 부분을 잡았을 때)
- 물체 움직임 = 상자 꼭짓점 속력 0.05 m/s에서 켜지고 0.03 m/s 아래로 꺼짐, 0.2초 미만은 버림 (object.move_on·move_off·min_move)
- 받침 위 = 물체가 멈춰 있고 손이 가깝지 않은 구간. 그때 물체 가장 낮은 점 높이를 받침 높이로 씀
  (탁자가 기록되지 않았을 수 있음)
- 받침에서 떨어짐 = 가장 낮은 점이 앞 받침 높이에서 object.far(2.5 cm) 넘게 벗어남 (위로, 또는 모서리로 끌어 내려
  받침 면 아래로). 떨어진 순간은 그 높이 차가 object.near(1.5 cm)를 처음 넘은 프레임으로 거슬러 감. min_dur(0.2초)보다
  짧게 떴다 앉은 것은 들림으로 세지 않음. 받침에 닿음 = 다음 받침 높이 object.near 안으로 내려와
  멈춘 채(물체 움직임 꺼짐) min_dur(0.2초) 넘게 머묾. 멈춤을 함께 보는 것은 탁자 높이로 들고 걷는 동안을 닿음으로
  보지 않기 위함 (탁자가 기록되지 않으면 높이만으로는 구분 안 됨). 다음 받침이 바닥(z = 0, object.near 안)이면 높이를
  알고 있으므로 멈춤은 보지 않음
- 집기 시작 = 손이 닿기 시작한 프레임에서 거슬러 올라가며 손 ~ 물체 거리(couple.smooth 0.1초 평균)가 줄어들던 구간의 처음
- 밀림(밀고 끌기의 물체 쪽 조건) = 받침 위에서 움직인 구간 가운데 물체가 수평으로 object.far(2.5 cm) 넘게 옮겨진 것
  (받침 간격 문턱을 옮겨진 거리 문턱으로 다시 씀: 직접 정한 대응)
- 문: 이름에 door가 든 물체(대소문자 무관). 문짝 자세의 수평 회전각이 커지면 열기, 작아지면 닫기.
  모션 첫 프레임 각도를 닫힌 각도로 봄 (직접 정한 가정)
- 서랍: 이름에 drawer가 든 물체(대소문자 무관). 문처럼 다룸 (들림·놓임 없음): 첫 프레임 자리에서 수평으로 빠져나온
  거리가 커지면 열기, 작아지면 닫기. 첫 프레임을 닫힌 자리로 봄 (직접 정한 가정)
- 한 사람의 손만 본다: 다른 사람이 물체를 들고 있으면 받침 위인지가 덜 정확할 수 있음
"""

from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from . import contact as ct
from .util import drop_short, runs, sec


TO_PHASE = {"집기": "집기", "운반": "운반", "놓기": "놓기", "밀고 끌기": "밀고 끌기", "열기": "조작", "닫기": "조작"}
PRIORITY = ["놓기", "집기", "열기", "닫기", "밀고 끌기", "운반"]   # 단계 레인에서 두 손이 다를 때 (짧은 전이 동작 먼저)
HANDS = ("왼손", "오른손")
FLOOR_Z = 0.0   # 바닥 높이 (core가 바닥을 z = 0에 맞춤)


def far_hand_distance(d, cfg):
    """손 점 ~ 물체 성긴 표면 점 거리 (2, N, T), 살 두께를 뺌, 상한 없음 (집기 시작을 찾을 때만 씀)."""
    P = d["P"].astype(np.float64)
    dims = json.loads(str(d["dims"]))
    k = dims["stature"] / 1.70                                     # 살 두께는 키에 비례 (contact_signals와 같음)
    bones = ct.Bones(P, d["hand"].astype(np.float64), dims, {a: v * k for a, v in cfg["bones"].items()})
    pts = bones.points(np.arange(bones.T))
    off = d["obj_off"]
    N, T = len(d["obj_ids"]), bones.T
    out = np.full((2, N, T), np.nan, np.float32)
    for i in range(N):
        tree = cKDTree(d["obj_pts"][off[i]:off[i + 1]].astype(np.float64))
        pos, R = d["obj_pos"][i].astype(np.float64), d["obj_rot"][i].astype(np.float64)
        ok = np.isfinite(pos).all(1) & np.isfinite(R).all((1, 2))
        if not ok.any():
            continue
        for h in (0, 1):
            X = pts[h][ok]
            L = np.einsum("tkj,tji->tki", X - pos[ok][:, None], R[ok])
            dd, _ = tree.query(L.reshape(-1, 3))
            dd = dd.reshape(L.shape[:2]) - bones.rad[h][None, :]
            out[h, i, ok] = np.maximum(dd.min(axis=1), 0.0)
    return out


def touch_masks(s, cfg):
    """한 사람의 손별 닿음 (2, N, T)과 가까움만 (2, N, T)."""
    N, T = s["moving"].shape
    touch = np.zeros((2, N, T), bool)
    close = np.zeros((2, N, T), bool)
    for h in (0, 1):
        for i in range(N):
            dist, rel, objv = s["dist"][h, i], s["rel"][h, i], s["objv"][h, i]
            close[h, i] = ct.close_mask(dist, cfg["hand"]["near"], cfg["hand"]["far"], cfg)
            touch[h, i] = close[h, i] | ct.loose_mask(dist, rel, objv, cfg)
    return touch, close


def is_door(name):
    return "door" in str(name).lower()


def is_drawer(name):
    return "drawer" in str(name).lower()


def opening(name, pos, R):
    """How far a door or drawer is open at each frame: the door's horizontal turn (rad), the drawer's horizontal way
    along the line it slides on (m), from its most closed place. NaN where it was not tracked."""
    if is_door(name):
        yaw = door_yaw(R.astype(np.float64))
        ok = np.isfinite(yaw)
        return _from_closed(yaw - (yaw[ok][0] if ok.any() else 0.0), DOOR_BOTH_WAYS)
    xy = pos[:, :2].astype(np.float64)
    ok = np.isfinite(xy).all(1)
    if not ok.any():
        return np.full(len(xy), np.nan)
    xy = xy - xy[ok][0]
    far = xy[ok][int(np.argmax(np.linalg.norm(xy[ok], axis=1)))]
    n = float(np.linalg.norm(far))
    return _from_closed(xy @ (far / n), np.inf) if n > 0 else np.where(ok, 0.0, np.nan)


def _from_closed(x, both_ways):
    """x (signed, 0 at the first frame) as how far from the closed end: the end on the side it moves less to, so one
    not quite closed at the first frame does not read as opened again when it is closed past there. A door that
    swings more than both_ways to each side is closed at the first frame (both sides open it)."""
    ok = np.isfinite(x)
    if not ok.any():
        return x
    hi, lo = float(x[ok].max()), float(x[ok].min())
    if min(hi, -lo) > both_ways:
        return np.abs(x)
    x = x if hi >= -lo else -x
    return x - x[ok].min()


def door_yaw(R):
    return np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))


DOOR_TURN = 0.1  # rad (about 6°): a door that came back less than this in one grip was not opened and closed in it
DOOR_BOTH_WAYS = 0.5  # rad (about 30°)
TURN_BACK = 0.5  # of the way it went: a drawer pulled to its end springs back a few cm and stays open


def open_close(op, turn):
    """열기 / 닫기 for each frame of one grip, op = how far open (opening). Opened, then closed again without letting go
    (or closed, then opened again): split where it turned back, each part by what it did; else what the grip did.
    Both ways must be more than turn, and the shorter at least TURN_BACK of the longer (a nudge before closing, or a
    drawer's spring back at its end, is not one)."""
    out = np.empty(len(op), dtype=object)
    idx = np.flatnonzero(np.isfinite(op))
    v = op[idx]
    hi, lo = int(np.argmax(v)), int(np.argmin(v))

    def turned(k):
        a, b = sorted((abs(v[k] - v[0]), abs(v[k] - v[-1])))
        return a > turn and a >= TURN_BACK * b

    if turned(hi):
        out[:idx[hi]], out[idx[hi]:] = "열기", "닫기"
    elif turned(lo):
        out[:idx[lo]], out[idx[lo]:] = "닫기", "열기"
    else:
        out[:] = "열기" if v[-1] > v[0] else "닫기"
    return out


def _lifts(low, mov, h0, h1, la, lb, oc, mind):
    """[h0, h1) 안의 (떨어짐, 닿음 또는 None). la·lb = 앞뒤 받침 높이 (없으면 NaN), mov = 물체 움직임.
    닿음은 받침 높이로 내려와 멈춘 것 (탁자 높이로 들고 걷는 동안을 닿음으로 보지 않도록 멈춤을 함께 봄)."""
    near, far = oc["near"], oc["far"]
    z = low
    # 받침 높이를 모르면(모션 내내 손에 있어 멈춰 쉰 적이 없음) 바닥(0)을 받침으로 봄
    ref = la if np.isfinite(la) else (lb if np.isfinite(lb) else 0.0)
    out, up, t_up = [], False, None
    if not np.isfinite(la) and np.isfinite(z[h0]) and abs(z[h0] - ref) > far:   # 모션 시작부터 들려 있음
        up, t_up = True, h0
    for t in range(h0, h1):
        if not np.isfinite(z[t]):
            continue
        if not up:
            if abs(z[t] - ref) > far:            # 받침보다 올라가거나, 받침 면 아래로 내려감(모서리로 끌어 내림) = 받침을 떠남
                s = t
                while s > h0 and np.isfinite(z[s - 1]) and abs(z[s - 1] - ref) > near:
                    s -= 1
                up, t_up = True, s
        else:
            tgt = lb if np.isfinite(lb) else ref
            w = z[t:min(len(z), t + mind)]
            still = ~mov[t:min(len(z), t + mind)]
            # 멈춤은 탁자(추적 안 됨) 높이로 들고 걷는 것을 닿음으로 보지 않으려고 보는 것. 다음 받침이 바닥이면 높이를
            # 알고 있으므로 멈춤 없이 닿음으로 봄 (바닥에 닿은 채 미는 밀대·끄는 상자)
            floor = abs(tgt - FLOOR_Z) <= near
            if abs(z[t] - tgt) <= near and np.all(~np.isfinite(w) | (np.abs(w - tgt) <= near)) and (still.all() or floor):
                if t - t_up >= mind:                 # min_dur(0.2초)보다 짧게 떴다 앉은 것은 들림으로 세지 않음
                    out.append((t_up, t))
                up, ref = False, tgt
    if up:
        out.append((t_up, None))
    return out


def _approach_start(dfar, c, lo, n_smooth):
    """닿기 시작 c에서 거슬러 올라가며 거리가 줄어들던 구간의 처음 (lo보다 앞으로 가지 않음)."""
    x = ct._ffill(dfar, np.inf)
    if not np.isfinite(x).all():
        return c
    xs = uniform_filter1d(x, n_smooth, mode="nearest")
    t = c
    while t - 1 >= lo and xs[t - 1] > xs[t]:
        t -= 1
    return t


def _run_at(mask, t, tol):
    """t ± tol 안에 걸친 True 구간 (a, b) 또는 None."""
    for a, b in runs(mask):
        if a <= t + tol and b >= t - tol:
            return a, b
    return None


def label_arrays(d, s, so, cfg):
    """물체 상태 계산. d = 입력 dict(core.object_input), s = 이 사람의 접촉 신호(contact_signals.measure),
    so = 같은 물체를 다루는 다른 사람의 접촉 신호 (없으면 None)."""
    oc = cfg["object"]
    ids = [str(x) for x in d["obj_ids"]]
    T = len(d["P"])
    N = len(ids)
    out = {"ids": ids, "T": T}
    lab = np.full((2, T), "", dtype=object)
    obj_of = np.full((2, T), "", dtype=object)
    best = np.full((2, T), np.inf)
    state = np.full((N, T), "", dtype=object)
    events = []
    if N == 0:
        return _finish(out, lab, obj_of, state, events)
    touch, close = touch_masks(s, cfg)
    oclose = np.zeros_like(close)
    if so is not None and [str(x) for x in so["ids"]] == ids:
        _, oclose = touch_masks(so, cfg)
    dfar = far_hand_distance(d, cfg)
    dist = np.where(np.isfinite(s["dist"][:2]) & (s["dist"][:2] < cfg["cap"]), s["dist"][:2], dfar)   # (2, N, T)
    mind = sec(cfg["min_dur"])
    nsm = sec(cfg["couple"]["smooth"])
    for i, name in enumerate(ids):
        mov, low = s["moving"][i].astype(bool), s["low"][i].astype(np.float64)
        lost = ~np.isfinite(low)
        anyhand = close[:, i].any(0) | oclose[:, i].any(0)
        rest = drop_short(~mov & ~anyhand & ~lost, sec(oc["min_move"]))
        state[i, rest] = "받침"
        state[i, lost] = "끊김"
        cand = np.full((2, T), "", dtype=object)
        if is_door(name) or is_drawer(name):
            op = opening(name, d["obj_pos"][i], d["obj_rot"][i])
            state[i, mov] = "움직임"
            turn = DOOR_TURN if is_door(name) else oc["far"]
            for h in (0, 1):
                for a, b in runs(touch[h, i]):
                    if not mov[a:b].any() or not np.isfinite(op[a:b]).any():
                        continue
                    cand[h, a:b] = open_close(op[a:b], turn)
        else:
            rr = runs(rest)
            gaps = [(rr[k][1] if k >= 0 else 0, rr[k + 1][0] if k + 1 < len(rr) else T) for k in range(-1, len(rr))]
            lifted = np.zeros(T, bool)
            for h0, h1 in gaps:
                if h1 <= h0:
                    continue
                la = np.nanmedian(low[[a for a, b in rr if b == h0][0]:h0]) if h0 > 0 and any(b == h0 for a, b in rr) else np.nan
                lb = np.nanmedian(low[h1:[b for a, b in rr if a == h1][0]]) if h1 < T and any(a == h1 for a, b in rr) else np.nan
                for l, st in _lifts(low, mov, h0, h1, la, lb, oc, mind):
                    e = st if st is not None else h1
                    lifted[l:e] = True
                    for h in (0, 1):
                        if not touch[h, i, l:e].any():
                            continue
                        hold = touch[h, i, l:e]
                        cand[h, l:e][hold] = "운반"
                        r = _run_at(touch[h, i], l, mind)
                        # 첫 프레임부터 들려 있으면(처음부터 손에 든 물체) 받침에서 떨어진 순간이 없으므로 들림·집기를 붙이지 않음
                        if r is not None and r[0] <= l and l > 0:
                            prev = np.flatnonzero(cand[h, :r[0]] != "")
                            lo = prev[-1] + 1 if len(prev) else 0
                            a0 = _approach_start(dist[h, i], r[0], lo, nsm)
                            cand[h, a0:l][cand[h, a0:l] == ""] = "집기"
                            events.append({"kind": "lift", "t": int(l), "obj": name, "hand": HANDS[h]})
                        if st is not None:
                            r = _run_at(touch[h, i], st, mind)
                            if r is not None and r[0] < st + mind:
                                cand[h, st:r[1]][cand[h, st:r[1]] == ""] = "놓기"
                                events.append({"kind": "set", "t": int(st), "obj": name, "hand": HANDS[h]})
            state[i, lifted] = "들림"
            # 받침 위 움직임 가운데 물체가 받침을 따라 object.far(2.5 cm, 받침 간격 문턱과 같은 값) 넘게 옮겨진 것만 밀림.
            # 들어 올리기 직전의 기울임·놓은 직후의 흔들림처럼 제자리에서 움직인 것은 집기·놓기에 남김
            pos = d["obj_pos"][i].astype(np.float64)
            slide = np.zeros(T, bool)
            for a, b in runs(mov & ~lifted & ~lost):
                xy = pos[a:b, :2]
                ok = np.isfinite(xy).all(1)
                if ok.any() and np.linalg.norm(xy[ok] - xy[ok][0], axis=1).max() > oc["far"]:
                    slide[a:b] = True
            state[i, slide & (state[i] == "")] = "밀림"
            # 받침에 닿은 채 손과 함께 움직이는 동안은 밀고 끌기 (표의 시작 정의). 집기·놓기보다 앞섬:
            # 놓은 물체를 손을 떼지 않고 밀거나(밀대), 밀던 물체를 그대로 들어 올리는 경우
            for h in (0, 1):
                m = slide & touch[h, i]
                cand[h, m] = "밀고 끌기"
        # 한 손이 같은 시간에 여러 물체에 붙으면 가장 가까운 물체
        for h in (0, 1):
            m = (cand[h] != "") & (dist[h, i] < best[h])
            lab[h, m] = cand[h, m]
            obj_of[h, m] = name
            best[h, m] = dist[h, i, m]
    out["dist"] = dist.astype(np.float32)
    # 같은 손·물체·순간의 사건은 하나로 (두 손이 함께 든 경우 손 이름을 합침)
    merged = {}
    for e in events:
        k = (e["kind"], e["t"], e["obj"])
        merged[k] = merged.get(k, []) + [e["hand"]]
    events = [{"kind": k[0], "t": k[1], "obj": k[2], "hands": sorted(set(v))} for k, v in sorted(merged.items(), key=lambda x: x[0][1])]
    return _finish(out, lab, obj_of, state, events)


def _finish(out, lab, obj_of, state, events):
    T = out["T"]
    phase = np.full(T, "", dtype=object)
    for p in reversed(PRIORITY):
        m = (lab[0] == p) | (lab[1] == p)
        phase[m] = TO_PHASE[p]
    out.update({"hand_subtask": lab, "hand_object": obj_of, "object_state": state, "events": events, "phase_obj": phase})
    return out


def take_lanes(res, walking):
    """label_arrays 결과 + 몸 라벨러의 걷기 → 프레임 레인 {단계, 왼손·오른손 subtask·물체, 왼손·오른손}과
    이 사람의 들림·놓임 프레임."""
    T = res["T"]
    L = {"단계": phase_lane(res, walking[:T])}
    for h, name in enumerate(HANDS):
        L[f"{name} subtask"] = res["hand_subtask"][h]
        L[f"{name} 물체"] = res["hand_object"][h]
        L[name] = np.where(res["hand_subtask"][h] != "", "작업", "휴지").astype(object)
    ev = res["events"]
    lift = np.array(sorted({e["t"] for e in ev if e["kind"] == "lift"}), dtype=np.int32)
    put = np.array(sorted({e["t"] for e in ev if e["kind"] == "set"}), dtype=np.int32)
    return L, lift, put


def phase_lane(res, walking):
    """단계 레인: 손 subtask가 있는 프레임은 그 단계, 없으면 걷는 중이면 이동, 아니면 대기."""
    ph = res["phase_obj"].copy()
    empty = ph == ""
    ph[empty & walking] = "이동"
    ph[empty & ~walking] = "대기"
    return ph
