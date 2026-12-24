"""최소 단위 찾기 (retlens.units): a person's motion cut into carries (one object picked up and put down each), cut
where the body is stillest between them, with the objects and hands of each; and the window's step that puts them
on a label track and splits the motion by it."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retlens import units  # noqa: E402
from retlens.motion import ObjectTrack, SkeletonMotion  # noqa: E402
from test_autolabel import FPS, SMPL, _joints  # noqa: E402
from test_motion_labeler import _box, _pick_and_place  # noqa: E402


def _two_carries(seconds=13.0):
    """The right hand carries box_a 0.35 m to the left (picked 2.2 s, set 4.2 s), comes back, then carries box_b,
    which waited where box_a was, the same way (picked 8.2 s, set 10.2 s on top of box_a)."""
    T = int(seconds * FPS)
    t = np.arange(T) / FPS
    s = lambda a, b: (0.5 - 0.5 * np.cos(np.pi * np.clip((t - a) / (b - a), 0, 1)))[:, None]  # noqa: E731
    rest = np.array([0.08, -0.18, 0.95])
    a, b, up = np.array([0.40, -0.25, 0.92]), np.array([0.40, 0.10, 0.92]), np.array([0, 0, 0.15])
    w = rest.copy()
    for k in (0.0, 6.0):
        w = w + (a - rest) * s(0.8 + k, 1.8 + k) + up * s(2.2 + k, 2.7 + k) + (b - a) * s(2.7 + k, 3.7 + k) \
            - up * s(3.7 + k, 4.2 + k) + (rest - b) * s(4.8 + k, 5.8 + k)
    P = _joints(np.tile([0.0, 0.0, 0.95], (T, 1)), np.tile([0.0, 0.09, 0.08], (T, 1)),
                np.tile([0.0, -0.09, 0.08], (T, 1)), wrists=(np.tile([0.08, 0.18, 0.95], (T, 1)), w))
    h = SkeletonMotion("synth_two", SMPL, np.full(len(SMPL), -1), P, FPS)
    v, f = _box(0.10)
    box = a + [0.05, 0, -0.11]
    pa = np.tile(box, (T, 1))
    m = (t >= 2.2) & (t <= 4.2)
    pa[m] = box + (w[m] - a)
    pa[t > 4.2] = box + (b - a)
    pb = np.tile(box, (T, 1)).astype(float)
    pb[t < 4.3] = box + [0, 0, -5]  # not in the volume until box_a is away
    m = (t >= 8.2) & (t <= 10.2)
    pb[m] = box + (w[m] - a)
    pb[t > 10.2] = box + (b - a) + [0, 0, 0.2]  # on top of box_a
    eye = np.tile(np.eye(3), (T, 1, 1))
    h.objects = [ObjectTrack("box_a", pa, eye, v, f), ObjectTrack("box_b", pb, eye.copy(), v, f)]
    return h


def test_two_carries_make_two_units_cut_while_the_body_rests():
    out = units.find_units(_two_carries())
    assert out["kind"] == "carry" and len(out["units"]) == 2, out
    a, b = out["units"]
    assert a["start_s"] == 0.0 and b["end_s"] == 13.0 and a["end_s"] == b["start_s"]  # they join back into the motion
    assert 5.8 <= a["end_s"] <= 6.8  # after coming back from the first, before reaching for the second
    assert (a["objects"], b["objects"]) == (["box_a"], ["box_b"])
    assert a["hands"] == b["hands"] == "오른손" and a["hands_id"] == "righthand"
    assert a["label"] == "운반" and a["note"] == "물체 box_a, 오른손"
    assert any("운반 2번" in n for n in out["notes"])
    trimmed = units.find_units(_two_carries(), span=(0.5, 12.0))  # only the part kept after trimming
    assert trimmed["units"][0]["start_s"] == 0.5 and trimmed["units"][-1]["end_s"] == 12.0


def test_one_carry_and_no_objects_keep_the_motion_whole():
    one = units.find_units(_pick_and_place())
    assert [u["label"] for u in one["units"]] == ["운반"] and one["units"][0]["end_s"] == 7.0
    bare = units.find_units(_pick_and_place(shape=False))
    assert [(u["label"], u["kind"]) for u in bare["units"]] == [("전체", "none")]
    assert any("모양이 없는 물체" in n for n in bare["notes"])


def _states(T, hands, objects=("box_a", "box_b"), lifts=(), states=None, dist=None):
    """object_state.label_arrays-like arrays from [(hand 0 = left / 1 = right, object, subtask, start, end)]."""
    lab = np.full((2, T), "", dtype=object)
    obj = np.full((2, T), "", dtype=object)
    for h, o, sub, a, b in hands:
        lab[h, a:b], obj[h, a:b] = sub, o
    return {"T": T, "ids": list(objects), "hand_subtask": lab, "hand_object": obj,
            "object_state": states if states is not None else np.full((len(objects), T), "", dtype=object),
            "events": [{"kind": "lift", "t": t, "obj": o, "hands": []} for o, t in lifts],
            "dist": dist if dist is not None else np.full((2, len(objects), T), np.inf)}


def test_carries_overlapping_are_one_unit_and_pushing_stays_with_its_carry():
    T, fps = 300, 30.0
    pos = np.zeros((T, 17, 3))
    pos[:, :, 0] = np.cumsum(np.ones(T))[:, None] * 0.01  # walking at 0.3 m/s ...
    pos[150:170, :, 0] = pos[150, 0, 0]  # ... stopping at 5.0-5.67 s
    res = _states(T, [(1, "box_a", "운반", 30, 90), (0, "box_b", "운반", 60, 110),  # both carried at once
                      (1, "box_a", "밀고 끌기", 120, 140),  # pushing box_a after it was set down
                      (1, "box_a", "운반", 200, 260)], lifts=[("box_a", 30), ("box_b", 60), ("box_a", 200)])
    out = units.units_from_states(res, pos, T / fps)
    assert [u["label"] for u in out["units"]] == ["운반 2개", "운반"]
    assert out["units"][0]["objects"] == ["box_a", "box_b"]
    cut = out["units"][0]["end_s"]
    assert 140 / fps < cut < 200 / fps and 150 / fps <= cut <= 170 / fps  # after the push, where the body stopped


def test_doors_split_per_pass_and_the_hands_of_a_carry():
    T, fps = 400, 30.0
    pos = np.zeros((T, 17, 3))
    res = _states(T, [(1, "door_1", "열기", 30, 60), (0, "door_1", "닫기", 100, 130),  # pass 1, closing behind
                      (1, "door_1", "열기", 250, 280), (1, "door_1", "닫기", 330, 360)], objects=("door_1",))
    out = units.units_from_states(res, pos, T / fps)
    assert out["kind"] == "door" and [u["label"] for u in out["units"]] == ["문 통과", "문 통과"]
    assert 130 / fps < out["units"][0]["end_s"] < 250 / fps
    res = _states(T, [(1, "door_left", "열기", 30, 90), (0, "door_right", "열기", 31, 90),  # a double door: one pass
                      (1, "door_left", "닫기", 120, 150), (0, "door_right", "닫기", 121, 150)],
                  objects=("door_left", "door_right"))
    out = units.units_from_states(res, pos, T / fps)
    assert [u["label"] for u in out["units"]] == ["문 통과"], out
    T = 100
    near = np.full((2, 1, T), 0.3)
    near[1, 0, 10:60] = 0.02  # the right hand holds it first ...
    near[0, 0, 50:90] = 0.02  # ... then the left (handed over)
    st = np.full((1, T), "들림", dtype=object)
    res = _states(T, [(1, "box_a", "운반", 10, 60), (0, "box_a", "운반", 50, 90)], objects=("box_a",),
                  lifts=[("box_a", 10)], states=st, dist=near)
    (u,) = units.units_from_states(res, np.zeros((T, 17, 3)), T / fps)["units"]
    assert u["hands"] == "오른손→왼손" and u["hands_id"] == "r2l"


def test_a_drawer_is_never_carried_its_closing_stays_with_the_carry():
    """Putting box_a into drawer_1 and closing it: one unit, even when the labeler calls moving the drawer a carry
    (lifted, 운반); with no carry at all, drawer handling alone is one unit."""
    T, fps = 300, 30.0
    res = _states(T, [(1, "box_a", "운반", 30, 150), (1, "drawer_1", "운반", 170, 200)],
                  objects=("box_a", "drawer_1"), lifts=[("box_a", 30), ("drawer_1", 170)])
    out = units.units_from_states(res, np.zeros((T, 17, 3)), T / fps)
    assert out["kind"] == "carry" and [u["label"] for u in out["units"]] == ["운반"], out
    assert out["units"][0]["objects"] == ["box_a"]
    res = _states(T, [(1, "drawer_1", "열기", 30, 60), (1, "drawer_1", "닫기", 200, 230)], objects=("drawer_1",),
                  lifts=[("drawer_1", 30)])
    out = units.units_from_states(res, np.zeros((T, 17, 3)), T / fps)
    assert out["kind"] == "whole" and len(out["units"]) == 1
    assert units.is_drawer("Drawer_2") and not units.is_drawer("box_a")


def test_hands_off_a_still_lifted_object_do_not_split_its_carry():
    """The hands lose box_a for 1 s mid-carry (a hand off a handle) while it stays lifted: one unit. Set down in
    between (not lifted): two."""
    T, fps = 300, 30.0
    hands = [(1, "box_a", "운반", 30, 120), (1, "box_a", "운반", 150, 240)]
    st = np.full((1, T), "받침", dtype=object)
    st[0, 30:240] = "들림"
    res = _states(T, hands, objects=("box_a",), lifts=[("box_a", 30)], states=st)
    out = units.units_from_states(res, np.zeros((T, 17, 3)), T / fps)
    assert [u["label"] for u in out["units"]] == ["운반"], out
    st[0, 120:150] = "받침"
    res = _states(T, hands, objects=("box_a",), lifts=[("box_a", 30), ("box_a", 150)], states=st)
    assert len(units.units_from_states(res, np.zeros((T, 17, 3)), T / fps)["units"]) == 2


def test_the_window_puts_units_on_a_track_and_splits_by_them():
    """최소 단위로 나누기 in the window: the units on their own label track (the other tracks kept), the motion split
    at their edges, one undo step for both; the same units again change nothing."""
    import threading

    from retlens.app.scene import MotionScene, SceneOptions
    from retlens.compare import Item
    from retlens.motion_labels import MotionLabels, Segment
    from retlens.synthetic import g1_motion

    sc = MotionScene.__new__(MotionScene)  # the label and trim state alone (no viser, no robot model)
    sc.lock, sc.items, sc.cuts, sc.splits, sc.label_history = threading.RLock(), [], {}, {}, {}
    sc.opts = SceneOptions()
    sc._labels_changed = lambda it: None
    sc._record = lambda step: None
    it = Item(label="demo", source="demo.npz", kind="npz", robot=g1_motion(seconds=3.0, fps=30.0),
              labels=MotionLabels(path="", segments=[Segment("걷기", 0.0, 1.0, "이동")]))
    sc.items.append(it)
    found = [units._unit(0.0, 1.2, "운반", "carry", ["box_a"], "두 손"),
             units._unit(1.2, 3.0, "운반", "carry", ["box_b"], "오른손")]
    assert sc.apply_units(it, units.segments(found), units.TRACK)
    assert [(s.label, s.note) for s in it.labels.segments if s.track == units.TRACK] == [
        ("운반", "물체 box_a, 두 손"), ("운반", "물체 box_b, 오른손")]
    assert [s.track for s in it.labels.segments if s.track != units.TRACK] == ["이동"]  # other tracks kept
    assert sc.split_points(it) == (1.2,) and sc.parts(it) == [(0.0, 1.2), (1.2, 3.0)] and it.labels.edited
    assert not sc.apply_units(it, units.segments(found), units.TRACK)  # the same again: nothing to do
    assert sc.undo_labels(it)[0] == "최소 단위로 나누기"  # one step brings back the labels and the splits
    assert sc.split_points(it) == () and {s.track for s in it.labels.segments} == {"이동"}
    assert not sc.label_history[it]["undo"]
