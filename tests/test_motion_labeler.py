"""The bundled 모션 라벨러 (retlens/motion_labeler, configs/motion_labeler): the default rule file, body labels of
any motion, and hand and object labels from an object RetLens loaded with the motion."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retlens import __version__, autolabel, settings  # noqa: E402
from retlens.autolabel import rules  # noqa: E402
from retlens.motion import ObjectTrack, SkeletonMotion  # noqa: E402
from retlens.motion_labeler import core  # noqa: E402
from test_autolabel import FPS, SMPL, _joints, _reach  # noqa: E402


def _box(half):
    v = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def _pick_and_place(seconds=7.0, shape=True):
    """Standing; the right hand reaches a 20 cm box on a table (0.8-1.8 s), lifts it (2.2-2.7 s), carries it
    0.35 m to the left (2.7-3.7 s), sets it down (3.7-4.2 s) and comes back (4.8-5.8 s). The left arm hangs."""
    T = int(seconds * FPS)
    t = np.arange(T) / FPS
    s = lambda a, b: (0.5 - 0.5 * np.cos(np.pi * np.clip((t - a) / (b - a), 0, 1)))[:, None]  # noqa: E731
    rest = np.array([0.08, -0.18, 0.95])
    a, b, up = np.array([0.40, -0.25, 0.92]), np.array([0.40, 0.10, 0.92]), np.array([0, 0, 0.15])
    w = rest + (a - rest) * s(0.8, 1.8) + up * s(2.2, 2.7) + (b - a) * s(2.7, 3.7) - up * s(3.7, 4.2) \
        + (rest - b) * s(4.8, 5.8)
    left = np.tile([0.08, 0.18, 0.95], (T, 1))
    P = _joints(np.tile([0.0, 0.0, 0.95], (T, 1)), np.tile([0.0, 0.09, 0.08], (T, 1)),
                np.tile([0.0, -0.09, 0.08], (T, 1)), wrists=(left, w))
    h = SkeletonMotion("synth_pick", SMPL, np.full(len(SMPL), -1), P, FPS)
    box = a + [0.05, 0, -0.11]  # under the hand and a little ahead of the wrist
    pos = np.tile(box, (T, 1))
    pos[t >= 2.2] = box + (w[t >= 2.2] - a)
    pos[t > 4.2] = box + (b - a)
    v, f = _box(0.10) if shape else (np.zeros((0, 3)), np.zeros((0, 3), int))
    h.objects = [ObjectTrack("box_a", pos, np.tile(np.eye(3), (T, 1, 1)), v, f)]
    return h


def _at(lab, track, time):
    return next((s.label for s in lab.segments if s.track == track and s.start <= time < s.end), None)


def test_the_bundled_labeler_is_the_default(monkeypatch):
    monkeypatch.delenv(autolabel.ENV, raising=False)
    monkeypatch.setattr(settings, "load", lambda *a, **k: settings.Settings())
    assert autolabel.rules_file() == autolabel.DEFAULT and autolabel.is_default(autolabel.DEFAULT)
    rs = rules.load(autolabel.DEFAULT)
    assert rs["labeler"]["function"] == "label"
    assert {"단계", "왼손", "오른손", "물체 사건"} <= {t["track"] for t in rs["tracks"]}
    assert __version__ in autolabel.rules_stamp(autolabel.DEFAULT)  # a new RetLens labels again
    monkeypatch.setattr(settings, "load", lambda *a, **k: settings.Settings(label_rules="D:/mine.yaml"))
    assert autolabel.rules_file() == "D:/mine.yaml"  # the user's own rule file wins


def test_body_labels_of_a_motion_without_objects():
    lab = autolabel.label_motion(_reach(), autolabel.DEFAULT)
    assert not lab.error and lab.auto == "모션 라벨러"
    assert lab.notes[0].startswith("몸 라벨")
    assert {"단계", "이동", "자세", "왼손", "오른손"} <= {s.track for s in lab.segments}
    assert _at(lab, "이동", 2.0) == "서 있음" and _at(lab, "자세", 2.0) == "서기"
    assert not [s for s in lab.segments if s.track == "물체 사건"]


def test_pick_and_place_of_an_object_loaded_with_the_motion():
    lab = autolabel.label_motion(_pick_and_place(), autolabel.DEFAULT)
    assert not lab.error, lab.error
    assert "물체 상태" in lab.notes[0] and "box_a" in lab.notes[0]
    assert any("손가락 관절이 없어" in n for n in lab.notes)  # the hands were guessed along the forearms
    assert _at(lab, "오른손", 1.5) == "집기" and _at(lab, "오른손", 3.2) == "운반" and _at(lab, "오른손", 4.6) == "놓기"
    assert _at(lab, "오른손", 6.5) == "휴지" and {s.label for s in lab.segments if s.track == "왼손"} == {"휴지"}
    assert _at(lab, "단계", 3.2) == "운반" and _at(lab, "단계", 6.5) == "대기"
    events = [(s.label, s.start) for s in lab.segments if s.track == "물체 사건"]
    assert [e for e, _ in events] == ["들림", "놓임"]
    assert 2.1 < events[0][1] < 2.6 and 4.1 < events[1][1] < 4.5


def test_an_object_without_a_shape_is_left_out():
    lab = autolabel.label_motion(_pick_and_place(shape=False), autolabel.DEFAULT)
    assert not lab.error and lab.notes[0].startswith("몸 라벨")
    assert any("모양이 없는 물체 1개" in n and "box_a" in n for n in lab.notes)
    assert not [s for s in lab.segments if s.track == "물체 사건"]


def test_object_poses_at_30_fps_keep_tracking_gaps():
    n, fps = 9, 60.0
    p = np.zeros((n, 3))
    p[:, 0] = np.arange(n) / fps
    p[4] = np.nan
    a = np.radians(10) * np.arange(n)
    R = np.zeros((n, 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1
    o = ObjectTrack("box_b", p, R, *_box(0.1))
    pos, rot = core.object_pose(o, n, fps, 5)
    assert np.allclose(pos[[0, 1, 3, 4], 0], [0, 2 / fps, 6 / fps, 8 / fps]) and np.isnan(pos[2]).all()
    assert np.allclose(rot[1], R[2], atol=1e-9) and np.isnan(rot[2]).all()
    assert np.allclose(rot[3] @ rot[3].T, np.eye(3), atol=1e-9)
