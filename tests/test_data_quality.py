"""데이터 품질 (retlens/data_quality.py): each paper-based criterion on a made-up motion, 무결함 프레임 as the frames
failing none, the person's planted feet deciding when floating and sliding count, and no numbers without a person."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retlens import data_quality as dq  # noqa: E402
from retlens.motion import RobotMotion  # noqa: E402

T = 100


def _motion(q):
    q = np.asarray(q, float)
    return RobotMotion("m", ["knee", "finger"], np.tile([0.0, 0.0, 0.8], (len(q), 1)), np.tile([1.0, 0, 0, 0], (len(q), 1)),
                       q, 30.0)


def _inputs():
    sole = np.full((T, 2), 0.002)
    speed = np.zeros((T, 2))
    contact = np.ones((T, 2), bool)
    foot_speed = np.zeros((T, 2))
    pose = np.full(T, 3.0)
    coll = np.zeros(T, bool)
    return sole, speed, contact, foot_speed, pose, coll


LIMITS = {"knee": (-0.1, 2.0, 40.0), "finger": (0.0, 1.0, 1.0)}


def test_clean_motion_is_all_good():
    m, frames = dq.measure(_motion(np.full((T, 2), [1.0, 0.5])), *_inputs(), LIMITS, skip={"finger"})
    assert m[dq.GOOD] == 100.0 and all(m[k] == 0.0 for k in dq.KEYS.values())
    assert set(frames) == set(dq.KEYS)


def test_each_criterion_and_good_frames():
    q = np.full((T, 2), [1.0, 0.5])
    q[0:10, 0] = 1.99  # within 2 % of the knee's upper limit
    sole, speed, contact, foot_speed, pose, coll = _inputs()
    pose[10:20] = 15.0  # a limb 15 deg off
    sole[20:30, 0] = 0.03  # the planted foot 3 cm up
    sole[30:40, 1] = -0.02  # 2 cm into the floor
    speed[40:50, 0] = 0.3  # the planted foot slides
    coll[50:60] = True
    sole[60:70, 0] = 0.05  # up, but the person lifts that foot: not floating
    contact[60:70, 0] = False
    speed[70:80, 1] = 0.3  # sliding while the person's ankle moves (a heel strike): not skating
    foot_speed[70:80, 1] = 0.5
    m, frames = dq.measure(_motion(q), sole, speed, contact, foot_speed, pose, coll, LIMITS, skip={"finger"})
    for key in ("joint", "pose", "floating", "penetration", "skating", "collision"):
        assert m[dq.KEYS[key]] == pytest.approx(10.0), key
    assert m[dq.GOOD] == pytest.approx(40.0)  # 60 frames fail one criterion each
    assert frames["pose"][10:20].all() and not frames["pose"][:10].any()


def test_joint_speed_and_skipped_joints():
    q = np.full((T, 2), [1.0, 0.5])
    q[:50, 0], q[50:, 0] = 0.0, 1.5  # a 1.5 rad jump in one frame: 45 rad/s against a 40 rad/s limit
    q[:, 1] = np.linspace(0, 1, T)  # the finger at its limits, but fingers are skipped
    bad = dq.joint_frames(_motion(q), LIMITS, skip={"finger"})
    assert bad.sum() == 1 and bad[50]
    assert dq.joint_frames(_motion(q), LIMITS).sum() > 1


def test_without_a_person_nothing_is_measured():
    sole, speed, *_ = _inputs()
    assert dq.measure(_motion(np.ones((T, 2))), sole, speed, None, None, None, None, LIMITS) == ({}, {})


def test_fmt():
    assert dq.fmt(61.2) == "61" and dq.fmt(7.34) == "7.3" and dq.fmt(0.0) == "0" and dq.fmt(None) == "–" and dq.fmt(float("nan")) == "–"
