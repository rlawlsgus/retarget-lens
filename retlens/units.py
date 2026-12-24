"""최소 단위 찾기: a person's motion cut into the smallest pieces that still make sense on their own, one carry each
(for motions captured with their objects).

The rules (the ones the first shoots' units were cut by):
- A unit is one carry: from reaching for an object to letting go of it after putting it down. Two objects carried
  at the same time (their carries overlap) make one unit. Pauses while holding, re-grips (hands off the object for
  less than MERGE_GAP_S, or longer while it stays lifted) and pushing the object after putting it down stay in the
  unit.
- Two units meet in the free time between their carries (no hand on any object): at the moment the body moves least
  (joint speed averaged over STILL_SMOOTH_S) in the middle half of that time. The units cover the whole motion (or
  the span given: the part kept after trimming), so put back together they are the motion again.
- Pushing, pulling, doors and drawers alone are not cut: the motion is one unit. Except going through a door again: a
  door opening that starts with free hands after an earlier opening begins a new unit (one unit per pass). A door or
  a drawer is never carried, even when the labeler calls its handling a carry: opening or closing a drawer stays in
  the unit of the carry next to it (closing the drawer the object was just put in).
- Hands per unit, from the hand-object surface distance (HAND_NEAR_M) while the object moves: 두 손, 오른손, 왼손,
  양손 따로 (two objects, one in each hand), 오른손→왼손 / 왼손→오른손 (handed over); HANDS_ID gives the short
  names used in unit file names.

It reads the bundled labeler's object states (retlens.motion_labeler.object_state, 30 fps): the objects need shapes
(meshes, or props.yaml) and one of them has to move. Without that the motion is one unit and the notes say why.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

from .motion_labeler.util import FPS, fill_gaps, runs

TRACK = "최소단위"  # the label track the units are put on (and split by)
MERGE_GAP_S = 0.5  # hands off an object for less than this: the same handling (a re-grip)
HAND_NEAR_M = 0.10  # a hand within this of the object's surface holds it (for which hands carried it)
STILL_SMOOTH_S = 0.5  # body speed averaged over this to find the stillest moment
MOVING = ("들림", "밀림", "움직임")  # object states while it moves (object_state)
HANDS_ID = {"두 손": "twohand", "양손 따로": "eachhand", "오른손": "righthand", "왼손": "lefthand",
            "오른손→왼손": "r2l", "왼손→오른손": "l2r"}


def object_states(human) -> tuple[dict | None, np.ndarray, list[str]]:
    """(the labeler's object-state arrays, or None when it has no usable object; the body's 17 joint positions
    (T, 17, 3) at 30 fps, floor at z = 0; notes on the objects): the same measurement 자동 라벨 makes
    (retlens.motion_labeler)."""
    from .motion_labeler import contact_signals as cs
    from .motion_labeler import object_state as obs
    from .motion_labeler.core import (add_head_from_neck_end, common_format, contact_cfg, object_input,
                                      rename_mvn_bvh, usable_objects)

    h = copy.copy(human)  # the skeleton the window draws stays as it is: its names are fixed on a copy
    h.joint_names = list(human.joint_names)
    fixes = add_head_from_neck_end(h) + rename_mvn_bvh(h)
    pos, dims, _body_notes, floor, _ = common_format(h, fixes)  # notes on the body labels: not about units
    objs, onotes = usable_objects(human)
    notes = list(onotes)
    if not objs:
        if not getattr(human, "objects", None):
            notes.insert(0, "모션에 함께 기록된 물체가 없습니다")
        return None, pos, notes
    cfg = contact_cfg()
    d, dnotes = object_input(h, objs, pos, dims, floor)
    res = obs.label_arrays(d, cs.measure(d, cfg, hands_only=True), None, cfg)
    return res, pos, notes + list(dnotes)


def find_units(human, duration: float | None = None, span=None) -> dict:
    """The units of a person's motion (see the module's docstring): {"units": [unit], "kind", "notes"}; a unit is
    {start_s, end_s, label, kind, objects, hands, hands_id, note}, in the motion's time from its first frame. span:
    (start_s, end_s) the units cover (default the whole motion)."""
    res, pos, notes = object_states(human)
    dur = float(duration if duration is not None else getattr(human, "duration", len(pos) / FPS))
    out = units_from_states(res, pos, dur, span)
    out["notes"] = notes + out["notes"]
    return out


def units_from_states(res: dict | None, pos: np.ndarray, duration: float, span=None, fps: float = FPS) -> dict:
    """find_units on measured object states (object_state.label_arrays: hand_subtask, hand_object (2, T, left
    hand first), object_state (N, T), events, dist (2, N, T), ids) and body joint positions (T, J, 3), both at fps."""
    lo, hi = (0.0, duration) if span is None else (max(0.0, float(span[0])), min(duration, float(span[1])))
    if hi - lo < 1.0 / fps:
        return {"units": [], "kind": "none", "notes": ["남은 시간이 없습니다"]}
    if res is None:
        return {"units": [_unit(lo, hi, "전체", "none")], "kind": "none",
                "notes": ["물체 상태를 잴 수 없어 모션 전체를 한 단위로 둡니다"]}
    T = int(res["T"])
    f0, f1 = int(np.clip(round(lo * fps), 0, T)), int(np.clip(round(hi * fps), 0, T))
    found = _interactions(res, f0, f1, fps)
    still = _stillness(pos, fps)
    carries = [g for g in found if g["carry"]]
    others = [g for g in found if not g["carry"]]
    if carries:
        groups = _held_groups(res, _groups(carries))
        cuts = [_cut_between(groups[k], groups[k + 1], others, still, fps) for k in range(len(groups) - 1)]
        kind = "carry"
    else:
        doors = [g for g in found if g["door"]]
        groups = _passes(doors, fps) if doors else []
        if len(groups) > 1:
            cuts = [_cut_before(groups[k + 1], found, still, fps) for k in range(len(groups) - 1)]
            kind = "door"
        else:
            groups = [_merge(found)] if found else []
            cuts, kind = [], "whole"
    found_n = len(groups)
    if groups:  # a cut with no time on one side (the span trimmed close to a carry): its two units are one
        kept, joined = [], [groups[0]]
        for k, c in enumerate(cuts):
            t = c / fps
            if t - (kept[-1] if kept else lo) >= 1.0 / fps and hi - t >= 1.0 / fps:
                kept.append(t)
                joined.append(groups[k + 1])
            else:
                joined[-1] = _merge([joined[-1], groups[k + 1]])
        groups, cuts = joined, kept
    edges = [lo] + list(cuts) + [hi]
    units, notes = [], []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        g = groups[k] if k < len(groups) else None
        if g is None:
            units.append(_unit(a, b, "전체", "none"))
            continue
        objects = sorted(g["objects"])
        hands = _unit_hands(res, objects, int(round(a * fps)), int(round(b * fps)),
                            lifted_only=kind == "carry")
        if kind == "carry":
            label = "운반" if len(objects) == 1 else f"운반 {len(objects)}개"
        elif kind == "door" or g.get("door"):
            label = "문 통과"
        else:
            label = "밀고 끌기" if "밀고 끌기" in g["kinds"] else "물체 다루기"
        units.append(_unit(a, b, label, kind, objects, hands))
    if kind == "carry":
        notes.append(f"운반 {found_n}번을 찾아 {len(units)}단위로 나눕니다")
    elif kind == "door":
        notes.append(f"문을 {found_n}번 지나 지날 때마다 나눕니다")
    elif found:
        notes.append("물건을 들어 옮기지 않아(밀기, 끌기, 문) 모션 전체를 한 단위로 둡니다")
    else:
        notes.append("손이 물체를 다룬 구간이 없어 모션 전체를 한 단위로 둡니다")
    return {"units": units, "kind": kind, "notes": notes}


def segments(units, track: str = TRACK) -> list:
    """The units as label segments of one track (retlens.motion_labels.Segment): the label, the objects and hands
    in the note."""
    from .motion_labels import Segment

    return [Segment(label=u["label"], start=u["start_s"], end=u["end_s"], track=track, note=u["note"])
            for u in units]


def _unit(a: float, b: float, label: str, kind: str, objects=(), hands: str = "") -> dict:
    parts = []
    if objects:
        parts.append("물체 " + ", ".join(objects))
    if hands:
        parts.append(hands)
    return {"start_s": round(float(a), 6), "end_s": round(float(b), 6), "label": label, "kind": kind,
            "objects": list(objects), "hands": hands, "hands_id": HANDS_ID.get(hands, ""), "note": ", ".join(parts)}


def _interactions(res: dict, f0: int, f1: int, fps: float) -> list[dict]:
    """Per object, the runs of frames some hand handles it (hand_subtask set on that object), joined across
    gaps shorter than MERGE_GAP_S, inside [f0, f1): {a, b, objects, kinds, carry, door, opens}."""
    from .motion_labeler.object_state import is_door

    lab, obj = np.asarray(res["hand_subtask"], dtype=object), np.asarray(res["hand_object"], dtype=object)
    lifts = [(e["obj"], int(e["t"])) for e in res.get("events") or [] if e["kind"] == "lift"]
    out = []
    for name in [str(x) for x in res["ids"]]:
        on = (obj == name) & (lab != "")
        m = on.any(axis=0)
        m[:f0] = False
        m[f1:] = False
        m = fill_gaps(m, max(1, int(round(MERGE_GAP_S * fps))))
        for a, b in runs(m):
            kinds = {str(k) for k in lab[:, a:b][on[:, a:b]]}
            door = is_door(name)
            carry = not door and not is_drawer(name) and ("운반" in kinds or any(o == name and a <= t < b
                                                                                 for o, t in lifts))
            opens = [a + int(r[0]) for r in runs((lab[:, a:b] == "열기").any(axis=0) & on[:, a:b].any(axis=0))]
            out.append({"a": a, "b": b, "objects": {name}, "kinds": kinds, "carry": carry, "door": door,
                        "opens": opens})
    return sorted(out, key=lambda g: (g["a"], g["b"]))


def is_drawer(name) -> bool:
    """A drawer (its name says so): handled like a door, opened and closed in place, never carried."""
    return "drawer" in str(name).lower()


def _merge(gs: list[dict]) -> dict:
    return {"a": min(g["a"] for g in gs), "b": max(g["b"] for g in gs),
            "objects": set().union(*(g["objects"] for g in gs)), "kinds": set().union(*(g["kinds"] for g in gs)),
            "carry": any(g["carry"] for g in gs), "door": any(g["door"] for g in gs),
            "opens": sorted(t for g in gs for t in g["opens"])}


def _groups(carries: list[dict]) -> list[dict]:
    """Carries that overlap in time joined (two objects carried together), in time order."""
    out: list[list[dict]] = []
    for g in sorted(carries, key=lambda g: g["a"]):
        if out and g["a"] < max(x["b"] for x in out[-1]):
            out[-1].append(g)
        else:
            out.append([g])
    return [_merge(gs) for gs in out]


def _held_groups(res: dict, groups: list[dict]) -> list[dict]:
    """Carry groups in a row joined when an object of both stays lifted (들림) through the time between them: the
    hands lost it for a moment (a hand off a handle) while it was still held up, a pause in one carry, not two."""
    ids = [str(x) for x in res["ids"]]
    out = groups[:1]
    for g in groups[1:]:
        a, b = out[-1]["b"], g["a"]
        held = False
        for o in out[-1]["objects"] & g["objects"]:
            if o in ids and b > a:
                st = np.asarray(res["object_state"][ids.index(o)][a:b], dtype=object)
                held = held or bool(len(st) and (st == "들림").mean() >= 0.9)
        if held:
            out[-1] = _merge([out[-1], g])
        else:
            out.append(g)
    return out


def _passes(doors: list[dict], fps: float = FPS) -> list[dict]:
    """Door handling split into passes: a door opening that starts a handling run, after an earlier opening and once
    the pass before it has ended, begins the next pass (closing behind oneself stays in the pass; two doors opened
    together are one pass)."""
    out: list[list[dict]] = []
    opened, end = False, -1
    for g in sorted(doors, key=lambda g: g["a"]):
        starts_open = bool(g["opens"]) and g["opens"][0] - g["a"] <= int(round(MERGE_GAP_S * fps))
        if out and opened and starts_open and g["a"] >= end:
            out.append([g])
        elif out:
            out[-1].append(g)
        else:
            out.append([g])
        opened = opened or bool(g["opens"])
        end = max(end, g["b"])
    return [_merge(gs) for gs in out]


def _cut_between(g0: dict, g1: dict, others: list[dict], still: np.ndarray, fps: float) -> int:
    """The frame two carry groups meet at: in the free time between them, after the handling that belongs to the
    first (the same objects: pushing what was just put down) and before what belongs to the second; other handling
    in between goes with the nearer group."""
    e, s = g0["b"], g1["a"]
    for o in others:
        if o["b"] <= e or o["a"] >= s:
            continue
        if o["objects"] & g0["objects"]:
            e = max(e, o["b"])
        elif o["objects"] & g1["objects"]:
            s = min(s, o["a"])
        elif o["a"] - g0["b"] <= g1["a"] - o["b"]:
            e = max(e, o["b"])
        else:
            s = min(s, o["a"])
    if s <= e:  # the handling in between reaches from one carry to the next: between the carries themselves
        e, s = g0["b"], g1["a"]
    return _stillest(still, e, s)


def _cut_before(g: dict, found: list[dict], still: np.ndarray, fps: float) -> int:
    """The frame a door pass begins at: in the free time before its first handling."""
    s = g["a"]
    e = max([o["b"] for o in found if o["b"] <= s] or [s])
    return _stillest(still, e, s)


def _stillest(still: np.ndarray, e: int, s: int) -> int:
    """The frame in the middle half of [e, s] where the body moves least (s itself when there is no time)."""
    if s - e < 2:
        return int(s)
    a, b = e + (s - e) // 4, e + (3 * (s - e) + 3) // 4
    a, b = max(0, min(a, len(still) - 1)), max(0, min(b, len(still)))
    if b <= a:
        return int((e + s) // 2)
    return int(a + np.argmin(still[a:b]))


def _stillness(pos: np.ndarray, fps: float) -> np.ndarray:
    """Body speed per frame (mean joint speed, m/s) averaged over STILL_SMOOTH_S."""
    P = np.asarray(pos, dtype=np.float64)
    if len(P) < 2:
        return np.zeros(len(P))
    v = np.linalg.norm(np.diff(P, axis=0), axis=2) * fps
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sp = np.nanmean(v, axis=1)
    sp = np.concatenate([sp[:1], sp])
    sp = np.where(np.isfinite(sp), sp, np.nanmax(sp) if np.isfinite(sp).any() else 0.0)
    from scipy.ndimage import uniform_filter1d  # here: the window imports this module at start (0.7 s)

    return uniform_filter1d(sp, max(1, int(round(STILL_SMOOTH_S * fps))), mode="nearest")


def _unit_hands(res: dict, objects, a: int, b: int, lifted_only: bool) -> str:
    """Which hands handled the unit's objects (see HANDS_ID), from the hand-object distance while each moves."""
    per = [h for h in (_object_hands(res, o, a, b, lifted_only) for o in objects) if h]
    if not per:
        return ""
    if len(per) > 1 and set(per) == {"오른손", "왼손"}:
        return "양손 따로"
    return per[0] if len(set(per)) == 1 else ", ".join(dict.fromkeys(per))


def _object_hands(res: dict, name: str, a: int, b: int, lifted_only: bool) -> str:
    ids = [str(x) for x in res["ids"]]
    if name not in ids or "dist" not in res:
        return ""
    i = ids.index(name)
    state = np.asarray(res["object_state"][i][a:b], dtype=object)
    m = state == "들림" if lifted_only else np.isin(state, MOVING)
    if not m.any():  # not seen moving (held from the start, lost): while a hand handles it
        m = (np.asarray(res["hand_object"], dtype=object)[:, a:b] == name).any(axis=0)
    if not m.any():
        return ""
    dist = np.asarray(res["dist"], dtype=np.float64)[:, i, a:b][:, m]
    near = np.isfinite(dist) & (dist < HAND_NEAR_M)
    left, right = near[0], near[1]  # object_state.HANDS: left hand first
    both, only_l, only_r = (left & right).mean(), (left & ~right).mean(), (~left & right).mean()
    if both == only_l == only_r == 0:
        return ""
    if both >= 0.5 or both >= max(only_l, only_r):
        return "두 손"
    if only_l >= 0.2 and only_r >= 0.2:
        tl, tr = np.flatnonzero(left & ~right).mean(), np.flatnonzero(~left & right).mean()
        return "오른손→왼손" if tr < tl else "왼손→오른손"
    return "오른손" if only_r >= only_l else "왼손"
