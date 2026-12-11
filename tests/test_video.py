"""동영상 저장 drawn with MuJoCo (retlens/video.py): the robot on its own model, the human skeleton beside it, a
caption with the time, the labels and the problems; an MP4 through ffmpeg, a GIF without it."""

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retlens import video  # noqa: E402
from retlens.motion_labels import Segment  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "samples")


class _Labels:
    def __init__(self, segments):
        self.segments = segments

    def at(self, t):
        return [s for s in self.segments if s.start <= t < s.end]


def _spec(seconds: float = 1.0) -> video.VideoSpec:
    from retlens import compare, robot_profile

    prof = robot_profile.load("unitree_g1")
    if not os.path.isfile(prof.mjcf):
        pytest.skip("needs the GMR G1 assets")
    it = compare.load_item(os.path.join(SAMPLES, "synthetic_walk.bvh"), robot="unitree_g1", log=lambda *_: None)
    n = int(seconds * it.robot.fps) + 1
    robot = replace(it.robot, root_pos=it.robot.root_pos[:n], root_quat=it.robot.root_quat[:n],
                    dof_pos=it.robot.dof_pos[:n])
    return video.VideoSpec(title="synthetic", robot=robot, model=prof.mjcf, model_digest=prof.digest, human=it.human,
                           ref=it.robot, labels=_Labels([Segment("걷기", 0.0, 0.5, "이동")]),
                           problems={"slip": [(0.2, 0.4)], "fall": [(0.6, 0.6)]},
                           problem_names={"slip": "발 미끄러짐", "fall": "넘어짐"})


def test_caption_says_what_is_under_way():
    spec = video.VideoSpec(title="clip", robot=None, model="", human=None, what="물리: 보조 힘 (MuJoCo)",
                           labels=_Labels([Segment("걷기", 0.0, 1.0, "이동"), Segment("뻗기", 0.5, 2.0, "손")]),
                           problems={"slip": [(0.2, 0.4)], "fall": [(1.0, 1.0)]},
                           problem_names={"slip": "발 미끄러짐", "fall": "넘어짐"})
    text = lambda t: [s for s, _ in video._caption_lines(spec, t, 3.0)]  # noqa: E731
    assert text(0.3) == ["clip      0.30 / 3.00 s", "로봇: 물리: 보조 힘 (MuJoCo)", "라벨: 이동: 걷기", "문제: 발 미끄러짐"]
    assert text(0.7)[2] == "라벨: 이동: 걷기  ·  손: 뻗기" and len(text(0.7)) == 3
    assert text(1.5)[-1] == "문제: 넘어짐"  # a fall (an instant) stays a second
    assert not any(s.startswith("문제") for s in text(2.1))


def test_video_key_follows_what_is_drawn():
    spec = _spec(0.5)
    k = video.video_key(spec)
    assert video.video_key(replace(spec)) == k
    assert video.video_key(replace(spec, what="물리: 보조 힘 (MuJoCo)")) != k
    assert video.video_key(replace(spec, problems={})) != k
    assert video.video_key(replace(spec, labels=None)) != k
    moved = replace(spec.robot, dof_pos=spec.robot.dof_pos + 0.01)
    assert video.video_key(replace(spec, robot=moved)) != k


def test_mujoco_draws_an_mp4_and_a_gif_without_ffmpeg(tmp_path, monkeypatch):
    """A real video (the GPU draws it), through the runner: the file appears once done, a second request hands it
    back as done; without ffmpeg a smaller GIF of the same frames is written."""
    from PIL import Image

    spec = _spec(1.0)
    runner = video.VideoRunner()
    try:
        out = str(tmp_path / "clip.mp4")
        if video.find_ffmpeg():
            job = runner.request(spec, out)
            assert runner.wait(job, 120) and job.state == "done", job.message
            assert job.result == out and os.path.getsize(out) > 10_000
            again = runner.request(spec, out)
            assert again.state == "done" and again.stage.startswith("완료 (이미")
        monkeypatch.setattr(video, "find_ffmpeg", lambda: None)
        job = runner.request(spec, str(tmp_path / "nogif.mp4"))
        assert runner.wait(job, 120) and job.state == "done", job.message
        assert job.result.endswith("nogif.gif") and not os.path.exists(tmp_path / "nogif.mp4")
        with Image.open(job.result) as im:
            assert im.size == (video.GIF_SIZE[1], video.GIF_SIZE[0]) and im.n_frames == 11  # 1 s at 10 fps
            frame = np.asarray(im.convert("RGB"))
        assert frame.std() > 10  # a picture, not a blank frame
        assert not [f for f in os.listdir(tmp_path) if ".part" in f]  # no half-written files left
    finally:
        runner.shutdown()


def test_cancel_stops_a_video(tmp_path):
    """Cancelled while queued or while drawing (it stops at the next frame): no file is left."""
    spec = _spec(3.0)
    runner = video.VideoRunner()
    try:
        job = runner.request(spec, str(tmp_path / "c.mp4"))
        runner.cancel(job)
        assert runner.wait(job, 60) and job.state == "cancelled"
        assert not os.path.exists(tmp_path / "c.mp4") and not os.path.exists(tmp_path / "c.gif")
    finally:
        runner.shutdown()
