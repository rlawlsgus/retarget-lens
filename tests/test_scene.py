"""The shared motion scene (retlens/app/scene.py) without any front end."""

import os
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retlens.app.scene import DEFAULT_URDF, MotionScene, SceneOptions, load_robot_urdf  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "samples", "synthetic_g1_walk.npz")
pytestmark = pytest.mark.skipif(not (os.path.isfile(DEFAULT_URDF) and os.path.isfile(SAMPLE)),
                                reason="needs the GMR G1 assets and data/samples (tools/make_samples.py)")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    import viser

    server = viser.ViserServer(host="127.0.0.1", port=_free_port(), verbose=False)
    sc = MotionScene(server, load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                     SceneOptions(video_dir=str(tmp_path_factory.mktemp("videos"))), log=lambda *_: None)
    yield sc
    sc.runner.shutdown()
    server.stop()


@pytest.fixture(autouse=True)
def _no_label_rules(monkeypatch):
    """No 자동 라벨 규칙 setting of the user's (its labels could differ, and a failed assert would print them)."""
    from retlens import autolabel

    monkeypatch.setattr(autolabel, "rules_file", lambda: "")


def test_add_play_measure_remove(scene):
    events = []
    scene.listen(lambda e, p: events.append(e))
    a = scene.add(SAMPLE)
    b = scene.add(SAMPLE)
    assert b.label.endswith("(2)") and a.color != b.color and "items" in events
    lo, hi = scene.time_range()
    assert lo == 0.0 and abs(hi - a.robot.duration) < 1e-6

    scene.set_offset(b, 0.5)
    assert scene.time_range()[1] == pytest.approx(b.robot.duration + 0.5)
    scene.set_playing(True)
    scene.tick(0.2)
    assert scene.t == pytest.approx(0.2)
    scene.view.side_by_side = True
    scene.tick(0.0)
    ya, yb = a.handles["pos"][1], b.handles["pos"][1]
    assert yb - ya == pytest.approx(-scene.view.spacing, abs=1e-6)  # second lane
    assert len(scene.robots.handles) == len(scene.robots.meshes) and scene.robots.colors == [a.color, b.color]
    assert set(scene.overlays.handles) == {"support", "com", "zmp"}  # robot npz inputs have no skeleton
    assert list(scene.overlays.handles["com"].batched_scales) == [1.0, 1.0]  # both show their CoM
    scene.set_visible(a, False)
    scene.tick(0.0)
    assert scene.robots._scales[:, 0].max() == 0.0 and scene.robots._scales[:, 1].min() == 1.0  # hidden robot scaled away
    scene.set_visible(a, True)

    keys = scene.graph_keys()
    assert keys[0].startswith("골반 높이") and any("knee" in k for k in keys)
    series = scene.series(keys[0])
    assert len(series) == 2 and np.allclose(series[1][1][0], 0.5)  # b's time axis starts at its offset
    names, cols = scene.metric_table(a)
    assert len(names) == len(cols[0][1]) and cols[0][1][0] == "기구학" and cols[0][1][names.index("기준 대비 다리 RMSE (°)")] == "기준"
    assert dict(scene.item_facts(a))["QC"] in ("PASS", "WARN", "FAIL")
    assert cols[0][1][names.index("리타게팅 점수")] == "-"  # a robot motion: no human to compare with

    scene.view.robot_translucent = True
    scene.view_changed("robot_translucent")
    scene.tick(0.0)
    scene.remove(a)
    assert scene.items == [b] and b.handles["index"] == 0 and scene.robots.colors == [b.color]
    scene.remove(b)
    assert scene.items == [] and scene.robots.handles == []


def test_floor_grows_with_the_motions(scene):
    from retlens.app.scene import FLOOR_MIN_M

    scene.tick(0.0)
    assert scene.floor_box() == (-FLOOR_MIN_M / 2, -FLOOR_MIN_M / 2, FLOOR_MIN_M / 2, FLOOR_MIN_M / 2)  # nothing open
    scene.view.side_by_side, scene.view.align = True, True
    items = [scene.add(SAMPLE) for _ in range(30)]  # 30 lanes of 1.8 m: 52 m, past the 40 m floor
    try:
        scene.tick(0.0)
        x0, y0, x1, y1 = scene.floor_box()
        for it in items:
            b = scene._path_box(it)
            assert x0 < b[0] and b[2] < x1 and y0 < b[1] and b[3] < y1  # every robot path is on the floor
        assert y1 - y0 > FLOOR_MIN_M and x1 - x0 >= FLOOR_MIN_M and (x1 - x0) % 2 == 0 and (y1 - y0) % 2 == 0
        assert all(float(v).is_integer() for v in (x0, y0, x1, y1))  # whole metres: grid lines stay put
        for it in items[1:]:
            scene.remove(it)
        scene.tick(0.0)
        assert scene.floor_box()[3] - scene.floor_box()[1] == FLOOR_MIN_M  # shrinks back with one motion
    finally:
        for it in list(scene.items):
            scene.remove(it)
    scene.tick(0.0)
    assert scene.floor_box() == (-FLOOR_MIN_M / 2, -FLOOR_MIN_M / 2, FLOOR_MIN_M / 2, FLOOR_MIN_M / 2)


def test_name_tags_stay_over_the_robot(scene):
    from retlens.app.scene import TAG_GAP_M

    a = scene.add(SAMPLE)
    try:
        for t in np.linspace(0.0, a.robot.duration, 9):
            scene.seek(float(t))
            scene.tick(0.0)
            T_base, cfg = scene._pose(a)[:2]
            T = scene.robots.forward(T_base[None], cfg[None])
            top = float(scene.robots.top_z(T)[0])
            assert top > a.handles["pos"][2]  # the head is above the pelvis
            tag = np.asarray(a.handles["label"].position)
            assert tag[2] >= top + TAG_GAP_M - 1e-4 and np.allclose(tag[:2], a.handles["pos"][:2], atol=1e-4)
    finally:
        scene.remove(a)


def test_long_tag_lines_wrap():
    """A tag line wider than TAG_WRAP_EM (Hangul counted wider than Latin) wraps at a break (' · ', ' + ', '/',
    '_', ' '), kept at the line's end; a run with no break is cut; short lines stay."""
    from retlens.app.scene import TAG_WRAP_EM, _text_width, tag_lines

    name = "demo/a_very_long_motion_name_with_many_words_in_it_01"
    lines = tag_lines(name).split("\n")
    assert len(lines) > 1 and all(_text_width(x) <= TAG_WRAP_EM for x in lines) and "".join(lines) == name
    assert lines[0].endswith(("/", "_"))
    both = tag_lines("운반: Crate_Blue_01 + Crate_Blue_02").split("\n")
    assert both == ["운반: Crate_Blue_01 +", "Crate_Blue_02"]
    assert tag_lines("이동: 걷기\n왼손: 뻗기") == "이동: 걷기\n왼손: 뻗기"
    assert all(_text_width(x) <= 5 for x in tag_lines("x" * 30, 5).split("\n"))
    assert _text_width("가나") > _text_width("ab")  # Hangul counts wider


def test_tags_go_to_the_page_with_the_selected_in_front(scene):
    """The viser label nodes stay hidden; the tags the view page draws (TAG_NODE's JSON) list each shown motion's
    tag node and text, and the selected motion; a hidden motion's tag is left out."""
    import json

    a, b = scene.add(SAMPLE), scene.add(SAMPLE)
    try:
        scene.select_tag(b)
        scene.tick(0.0)
        state = json.loads(scene._tags_sent)
        assert [t["m"] for t in state["tags"]] == [a.handles["tag_node"], b.handles["tag_node"]]
        assert state["sel"] == b.handles["tag_node"] and all(t["n"].endswith("/label") for t in state["tags"])
        assert not a.handles["label"].visible and scene._tag_state.text == scene._tags_sent
        a.visible = False
        scene.emit("item", a)
        scene.tick(0.0)
        assert [t["m"] for t in json.loads(scene._tags_sent)["tags"]] == [b.handles["tag_node"]]
    finally:
        scene.select_tag(None)
        scene.remove(a)
        scene.remove(b)


def test_tag_shows_the_chosen_tracks(scene, tmp_path):
    """The name tag shows the labels' first track by default, the tracks listed in label_tracks, or every one
    with '*'; a segment named like the motion itself is left out."""
    from retlens.app.scene import tag_tracks

    assert tag_tracks("", ["단계", "왼손"]) == ["단계"] and tag_tracks("*", ["단계"]) is None
    assert tag_tracks("오른손, 왼손", ["단계", "왼손", "오른손"]) == ["왼손", "오른손"]
    assert tag_tracks("", []) == []
    src = tmp_path / "walk.npz"
    src.write_bytes(open(SAMPLE, "rb").read())
    (tmp_path / "walk.labels.csv").write_text(
        "track,label,start_s,end_s\n단계,대기,0,100\n왼손,휴지,0,100\n최소단위,walk,0,100\n", encoding="utf-8")
    a = scene.add(str(src))
    try:
        assert a.labels is not None and a.labels.tracks == ["단계", "왼손", "최소단위"]
        scene.seek(0.1)
        scene.tick(0.0)
        assert a.handles["now_text"] == "단계: 대기"
        scene.view.label_tracks = "*"
        scene.tick(0.0)
        assert a.handles["now_text"] == "단계: 대기\n왼손: 휴지"  # the 최소단위 lane names the motion itself
        scene.view.label_tracks = "왼손"
        scene.tick(0.0)
        assert a.handles["now_text"] == "왼손: 휴지"
    finally:
        scene.view.label_tracks = ""
        scene.remove(a)


def test_labels_are_optional(scene, tmp_path):
    """A motion opens with or without a label file next to it; a broken one is kept with its error;
    labels can be put on, taken off and read again (inspector, timeline menu, /api/labels)."""
    import shutil

    from retlens.app import api_core

    src = shutil.copy(SAMPLE, tmp_path / "walk.npz")
    plain = scene.add(src)
    assert plain.labels is None and api_core.item_info(scene, plain)["labels"] is None
    (tmp_path / "walk.labels.csv").write_text("label,start_s,end_s\nidle,0,0.5\nwalk,0.5,99\n", encoding="utf-8")
    labelled = scene.add(src)
    try:
        lab = labelled.labels
        assert [s.label for s in lab.segments] == ["idle", "walk"] and lab.segments[-1].end == labelled.robot.duration
        scene.set_offset(labelled, 1.0)
        scene.seek(1.2)  # 0.2 s into the motion
        info = api_core.item_info(scene, labelled)["labels"]
        assert info["now"] == [{"track": "", "label": "idle"}] and info["count"] == 2 and len(info["segments"]) == 2
        assert "segments" not in api_core.status(scene)["motions"][1]["labels"]  # the overview stays short
        scene.tick(0.0)  # the 3D view: the label being played in the robot's name tag, which grows upwards
        h = labelled.handles
        assert h["now_text"] == "idle" and h["label_text"].endswith("\nidle") and h["now_visible"] is False
        assert plain.handles["now_text"] == "" and plain.handles["now_visible"] is False  # no labels
        scene.view.show_label_now = False
        scene.tick(0.0)
        assert labelled.handles["now_text"] == "" and not labelled.handles["label_text"].endswith("idle")
        scene.view.show_label_now = True
        scene.set_labels(labelled, None)
        scene.tick(0.0)
        assert labelled.labels is None and labelled.handles["now_visible"] is False
        scene.reload_labels(labelled)  # looks next to the motion again
        assert len(labelled.labels.segments) == 2
        bad = tmp_path / "other.csv"
        bad.write_text("label\nwalk\n", encoding="utf-8")
        assert "시간 열" in scene.set_labels(plain, str(bad)).error and not plain.labels.segments
        typed = tmp_path / "typed.csv"  # more values than columns: read, not an exception (window, API)
        typed.write_text("label,start_s,end_s\nidle,0,0.5,\nwalk,0.5,1,oops\n", encoding="utf-8")
        assert [s.label for s in scene.set_labels(plain, str(typed)).segments] == ["idle", "walk"]

        # overlay comparison: B is drawn on A, and its segment label goes with it, in its name tag
        scene.set_compare(on=True, ref=plain, item=labelled)
        scene.seek(1.2)
        scene.tick(0.0)
        h = labelled.handles
        assert scene.compare_role(labelled) == "B" and h["now_visible"] is False
        assert h["label_text"].endswith("비교 대상 (벗어난 부위만 색칠)\nidle")
        from retlens.app.scene import TAG_COMPARE_UP_M

        assert np.allclose(h["label"].position, plain.handles["label"].position + np.array([0, 0, TAG_COMPARE_UP_M]))
        scene.view.show_labels = False  # names hidden: the segment label alone, moved there too
        scene.tick(0.0)
        assert h["now_visible"] and h["now_text"] == "idle" and np.allclose(h["now"].position, h["label"].position)
        scene.view.show_labels = True
        scene.set_compare(on=False)
        scene.tick(0.0)
        assert h["label_text"].endswith("\nidle") and "비교 대상" not in h["label_text"]
    finally:
        scene.remove(plain)
        scene.remove(labelled)


def test_reading_found_labels_again_looks_again(scene, tmp_path):
    """다시 읽기 of labels found next to the motion looks again as opening does: a folder table without
    seq stays an error (not put on the motion whole), and renamed to the motion's own label file it is
    found; a file picked by hand is read again as it is."""
    import shutil

    src = shutil.copy(SAMPLE, tmp_path / "walk.npz")
    table = tmp_path / "labels.csv"
    table.write_text("label,start_s,end_s\nidle,0,0.5\nwalk,0.5,1.0\n", encoding="utf-8")  # no seq
    it = scene.add(src)
    try:
        assert it.labels.error and "seq" in it.labels.error and it.labels.found
        assert scene.reload_labels(it).error and not it.labels.segments
        os.replace(table, tmp_path / "walk.labels.csv")  # as the error says
        lab = scene.reload_labels(it)
        assert not lab.error and [s.label for s in lab.segments] == ["idle", "walk"]
        hand = tmp_path / "picked.csv"
        hand.write_text("label,start_s,end_s\nstand,0,1\n", encoding="utf-8")
        assert not scene.set_labels(it, str(hand)).found
        hand.write_text("label,start_s,end_s\nsit,0,1\n", encoding="utf-8")
        assert [s.label for s in scene.reload_labels(it).segments] == ["sit"]  # that file, not walk.labels.csv
    finally:
        scene.remove(it)


def test_auto_labels_by_a_rule_file(scene, tmp_path):
    """자동 라벨: a human motion gets its rule file's labels, made again by 다시 읽기 after the rules change;
    a robot motion (no skeleton) says why it gets none."""
    from retlens.app import api_core
    from retlens.synthetic import walking_bvh_text

    bvh = tmp_path / "walk.bvh"
    bvh.write_text(walking_bvh_text(seconds=3.0))
    rules = tmp_path / "r.yaml"
    rules.write_text("name: 시험\nrules:\n  - {label: 서기}\n", encoding="utf-8")
    human, robot = scene.add(str(bvh)), scene.add(SAMPLE)
    try:
        lab = scene.auto_label(human, str(rules))
        assert lab.auto == "시험" and not lab.error and [s.label for s in lab.segments] == ["서기"]
        assert lab.segments[0].start == 0 and lab.segments[-1].end <= human.robot.duration + 1e-9
        assert api_core.item_info(scene, human)["labels"]["auto"] == "시험"
        rules.write_text("name: 시험\nrules:\n  - {label: 다시}\n", encoding="utf-8")
        assert [s.label for s in scene.reload_labels(human).segments] == ["다시"]
        # when it cannot be done, the motion keeps the labels it has
        kept = human.labels
        rules.write_text("rules:\n  - {label: x, when: {이동: [걷기\n", encoding="utf-8")  # broken now
        failed = scene.reload_labels(human)
        assert failed.error.startswith("읽지 못함") and human.labels is kept
        hand = tmp_path / "hand.csv"
        hand.write_text("label,start_s,end_s\nstand,0,1\n", encoding="utf-8")
        scene.set_labels(robot, str(hand))
        assert "로봇 모션" in scene.auto_label(robot, str(rules)).error
        assert [s.label for s in robot.labels.segments] == ["stand"] and not scene.has_skeleton(robot)
        assert scene.has_skeleton(human)
    finally:
        scene.remove(human)
        scene.remove(robot)


def test_videos_are_named_by_what_they_record(scene, monkeypatch):
    """동영상 저장 (MuJoCo): the same clip retargeted another way is drawn to its own file - an existing file is
    handed back as done (retlens.video), so the old video must not sit at the new one's path. Isaac's recording is
    a developer option: refused while 환경 설정 > 개발용 is off."""
    from retlens import settings
    from retlens.physics_runner import PhysicsJob

    paths, specs = [], []

    def request(spec, video, on_done=None):  # nothing drawn: the job is taken as done
        paths.append(os.path.abspath(video))
        specs.append(spec)
        return PhysicsJob(key=video, name="v", assist=-1.0, out_dir="", kind="video", state="done", result=video)

    monkeypatch.setattr(scene.videos, "request", request)
    a = scene.add(SAMPLE)
    try:
        scene.save_video(a)
        first = paths[-1]
        assert os.path.dirname(first) == os.path.abspath(scene.opts.video_dir) and first.endswith(".mp4")
        assert os.path.basename(first).startswith("samples_synthetic_g1_walk_kinematic_")
        assert specs[-1].robot is a.robot and specs[-1].model == scene.robot_profile.mjcf
        scene.save_video(a)
        assert paths[-1] == first  # the same motion: the same file, reused
        a.robot.dof_pos[:, 0] += 0.05  # as if retargeted with other settings
        scene.save_video(a)
        assert paths[-1] != first
        monkeypatch.setattr(settings.load(), "dev_isaac", False)
        with pytest.raises(RuntimeError, match="개발용"):
            scene.save_video(a, "isaac")
        assert "개발용" in scene.balance_problem("isaac")
    finally:
        scene.remove(a)


def test_retarget_settings_apply_to_motions_opened_next(scene, tmp_path, monkeypatch):
    """리타게팅 보정 (RetLens's 리타게팅 menu, the viewer's checkboxes, /api/retarget): human
    motions opened after a change are retargeted with it, each setting in its own cache entry;
    the motions already open keep how they were made."""
    from retlens import compare

    monkeypatch.setattr(compare, "CACHE", str(tmp_path))  # not the user's retarget cache
    bvh = os.path.join(os.path.dirname(SAMPLE), "synthetic_walk.bvh")
    off = {"smooth_hz": 6.0, "foot_flat": False, "swing_clearance_cm": 0.0, "self_collision": False,
           "optimize": False}
    assert scene.retarget_settings() == off
    plain = scene.add(bvh)
    events = []
    scene.listen(lambda e, p: events.append(e))
    assert scene.set_retarget(foot_flat=True, swing_clearance_cm=2.0) == {**off, "foot_flat": True, "swing_clearance_cm": 2.0}
    assert "status" in events  # front ends redraw their controls
    flat = scene.add(bvh)
    try:
        assert plain.retarget == off and plain.info["foot_flat"] is None and "foot-flat" not in plain.kind
        assert flat.retarget == scene.retarget_settings() and isinstance(flat.info["foot_flat"], dict)
        assert flat.kind.endswith("smooth 6 Hz, foot-flat, swing >= 2 cm") and flat.label.endswith("(2)")
        assert len([f for f in os.listdir(tmp_path) if f.endswith(".npz")]) == 2  # one cache entry per setting
        assert "디딤발 평평" in dict(scene.item_facts(flat)) and "디딤발 평평" not in dict(scene.item_facts(plain))
        names, cols = scene.metric_table(None)  # 리타게팅 점수: human inputs only
        row = names.index("리타게팅 점수")
        assert all(v[row] == it.metrics["retarget_grade"] != "-" for it, v in cols)
        assert "리타게팅 점수" in dict(scene.item_facts(plain)) and "많이 어긋난 부위" in dict(scene.item_facts(plain))
        with pytest.raises(ValueError):
            scene.set_retarget(swing_clearance_cm=-1.0)
        assert scene.set_retarget(foot_flat=False)["swing_clearance_cm"] == 2.0  # each setting on its own
        assert scene.set_retarget(self_collision=True) == {**off, "swing_clearance_cm": 2.0, "self_collision": True}
        sep = scene.add(bvh)
        assert sep.retarget["self_collision"] is True and isinstance(sep.info["self_collision"], dict)
        assert sep.kind.endswith("swing >= 2 cm, self-collision") and "자기 관통 보정" in dict(scene.item_facts(sep))
        scene.remove(sep)
    finally:
        scene.set_retarget(foot_flat=False, swing_clearance_cm=0.0, self_collision=False)
        scene.remove(plain)
        scene.remove(flat)


def test_retarget_one_motion_again(scene, tmp_path, monkeypatch):
    """이 모션의 보정: one open motion retargeted again with other corrections takes its own place (name, colour,
    offset, labels kept) and remembers the score it replaced; 추천 보정 ranks the 8 combinations by score."""
    from retlens import compare
    from retlens.app import api_core
    from retlens.motion_labels import MotionLabels, Segment

    monkeypatch.setattr(compare, "CACHE", str(tmp_path))
    bvh = os.path.join(os.path.dirname(SAMPLE), "synthetic_walk.bvh")
    first = scene.add(bvh)
    other = scene.add(SAMPLE)
    try:
        scene.set_offset(first, 0.5)
        first.labels = MotionLabels(path="x.csv", segments=[Segment(label="walk", start=0.0, end=1.0)])
        before, good = first.metrics["retarget_score"], first.metrics["good_frames_pct"]
        new = scene.retarget_again(first, swing_clearance_cm=2.0)
        assert first not in scene.items and scene.items.index(new) == 0 and scene.items[1] is other  # same place
        assert (new.label, new.color, new.offset) == (first.label, first.color, 0.5) and new.labels is first.labels
        assert new.retarget["swing_clearance_cm"] == 2.0 and not new.retarget["foot_flat"]  # the rest: its own
        assert new.info["previous_retarget"] == {"foot_flat": False, "swing_clearance_cm": 0.0, "self_collision": False,
                                                 "optimize": False, "score": before, "good": good}
        assert dict(scene.item_facts(new))["다시 리타게팅"].startswith("보정 없음 → 스윙 발 2 cm")
        with pytest.raises(ValueError):
            scene.retarget_again(other)  # a robot motion: nothing to retarget
        assert api_core.item_info(scene, new)["retarget"]["swing_clearance_cm"] == 2.0
    finally:
        for it in list(scene.items):
            scene.remove(it)


def test_correction_effect(scene, tmp_path, monkeypatch):
    """보정 효과 and 추천 보정: each human motion in each setting (보정 없음 first) and its 무결함 프레임, the pick (the
    most 무결함 프레임, fewest corrections within the noise), then 부가 physics on 보정 없음 and the pick only; the rows,
    the summary and its words; a setting that fails is said and the rest go on; a stop drops the motion under way;
    robot motions are left out. A run is the physics mode's (here a stand-in simulation)."""
    import time

    from retlens import correction_effect as ce
    from retlens import data_quality as dq
    from retlens import policy_replay as pr
    from retlens.policy_runner import Cancelled, PolicyRunner

    human = SimpleNamespace(label="walk", source="walk.bvh", retarget={"foot_flat": False}, robot=None)
    robot = SimpleNamespace(label="robot", source="robot.npz", retarget={}, robot=None)
    made = []

    def load_with(item, ff, sw, scol, opt):  # no real retargets: the swing correction fixes the floor, at any height
        made.append((ff, sw, scol, opt))
        if (ff, sw, scol, opt) == (True, 0.0, False, False):
            raise ValueError("no feet")
        good = 60.0 if not sw else 70.5 if scol else 70.0
        return SimpleNamespace(robot=SimpleNamespace(num_frames=90, corr=(ff, sw, scol, opt)), metrics={
            "retarget_score": 90.0, dq.GOOD: good, **{k: 0.0 for k in dq.KEYS.values()},
            dq.KEYS["penetration"]: 0.0 if sw else 12.0})

    def physics(item, c, cancel=None):  # and lowers the harness force
        sw = item.robot.corr[1]
        if c == "harness":
            return {"falls": 0 if sw else 1, "harness_force_per_body_weight": {"mean": 0.1 if sw else 0.3}}
        return {"falls": 1, "body_error_cm": 8.0}

    monkeypatch.setattr(scene, "_load_with", load_with)
    monkeypatch.setattr(scene, "_physics_metrics", physics)
    steps = []
    every = "foot_flat_swing_self_collision"
    res = scene.correction_effect([robot, human], [every, "foot_flat", "swing", every], ["pd", "harness", "isaac"],
                                  progress=lambda k, n, text: steps.append((k, n)))
    assert res["settings"] == ["none", every, "foot_flat", "swing"] and res["controllers"] == ["harness", "pd"]
    assert res["skipped"] == ["robot"] and res["unavailable"] == {"isaac": "알 수 없는 물리"} and not res["cancelled"]
    grid = lambda ff: [(ff, cm, False, False) for cm in (0.5, 1.0, 2.0, 3.0, 4.0)]  # noqa: E731
    assert made == [(False, 0.0, False, False), *grid(True), (True, 0.5, True, False), (True, 0.0, False, False),
                    *grid(False)]  # each swing height tried with and without 디딤발 평평; the lowest as good wins
    assert steps[0] == (0, 17) and steps[-1] == (17, 17)  # 13 loads + 2 controllers x (보정 없음, 추천)
    rows = {r["setting"]: r for r in res["rows"]}
    assert rows["none"][dq.GOOD] == 60.0 and rows["none"]["harness_pct"] == 30.0 and rows["none"]["pd_falls"] == 1
    assert rows["foot_flat"]["error"] == "ValueError: no feet" and "harness_pct" not in rows[every]  # 부가: none, pick
    assert rows[every]["text"] == "디딤발 평평 + 스윙 발 0.5 cm + 자기 관통"
    assert res["picks"]["walk"] == {"setting": "swing", "corrections": [False, 0.5, False, False],
                                    "text": "스윙 발 0.5 cm", "excluded": {}}  # every: 0.5 more, two corrections more
    assert rows["swing"]["picked"] and rows["swing"]["harness_pct"] == 10.0
    assert rows["pick"]["picked_setting"] == "swing" and rows["pick"][dq.GOOD] == 70.0
    assert res["keys"] == ["harness_pct", "harness_falls", "pd_falls", "pd_body_err_cm"]
    assert res["sentences"][:2] == ["추천: 스윙 발 0.5 cm. 무결함 프레임 60% → 70%.", "줄어든 문제: 바닥 뚫림 12% → 0%."]
    assert res["sentences"][-1].startswith("부가 (물리, 동작 종류에 따라 달라 추천에는 쓰지 않음): 보조 힘 체중의 30.0% → 10.0%")
    bare = scene.correction_effect([human], ["swing"], [])
    assert bare["controllers"] == [] and bare["keys"] == [] and "harness_pct" not in bare["rows"][0]
    with pytest.raises(ValueError):
        scene.correction_effect([robot])
    with pytest.raises(ValueError):
        scene.correction_effect([human], ["sideways"])

    def stop_on_pick(item, c, cancel=None):  # a stop during the pick's run: the motion is dropped
        if item.robot.corr[1]:
            raise Cancelled()
        return physics(item, c)

    monkeypatch.setattr(scene, "_physics_metrics", stop_on_pick)
    res = scene.correction_effect([human], ["swing"], ["harness"])
    assert res["cancelled"] and res["rows"] == [] and res["picks"] == {} and res["sentences"] == []
    monkeypatch.undo()

    # one run on the physics mode's runner: queued, then read from its saved result (cached after)
    def sim(motion, controller, progress):
        n = int(round(motion.duration * 50)) + 1
        idx = np.clip(np.round(np.arange(n) / 50 * motion.fps).astype(int), 0, motion.num_frames - 1)
        col = [motion.joint_names.index(j) for j in pr.GMT_DOFS]
        runs.append(controller)
        return pr.Result(controller, np.arange(n) / 50, motion.root_pos[idx], motion.root_quat[idx],
                         motion.dof_pos[idx][:, col],
                         {"controller": controller, "falls": 0, "fall_times_s": [], "fall_causes": [], "hold_falls": 0,
                          "hold_fall_times_s": [], "body_error_cm": 4.0, "torque_saturated_ratio": 0.0,
                          "harness_force_per_body_weight": {"mean": 0.12, "p95": 0.2, "max": 0.3}})

    runs = []
    old = scene.policy
    scene.policy = PolicyRunner(str(tmp_path / "policy"), gmt_root=str(tmp_path / "GMT"), simulate=sim, log=lambda *_: None)
    scene.policy.problem = lambda controller: ""
    a = scene.add(SAMPLE)
    try:
        t0 = time.time()
        m = scene._physics_metrics(a, "harness")
        assert m["harness_force_per_body_weight"]["mean"] == 0.12
        assert ce_outcomes(m) == {"harness_falls": 0, "harness_fall_notes": [], "harness_pct": 12.0}
        assert scene._physics_metrics(a, "harness") == m and runs == ["harness"] and time.time() - t0 < 30
    finally:
        scene.remove(a)
        scene.policy.shutdown()
        scene.policy = old


def ce_outcomes(m):
    from retlens.correction_effect import outcomes_of

    return outcomes_of(m, "harness")


def test_problems_and_label_segments(scene, tmp_path):
    """문제 구간: the per-frame flags as spans per motion, falls among them, and stepping from one to the next;
    유형별 재생: the open motions' labels by 'track: label', and one label's segments played one after another
    (solo shows only the motion being played, and gives the others back at the end)."""
    from retlens.motion_labels import MotionLabels, Segment

    a, b = scene.add(SAMPLE), scene.add(SAMPLE)
    try:
        a.metrics["_problems"] = {"slip": [(0.5, 0.8)], "joint_limit": [(1.5, 1.6)]}
        b.metrics["_problems"] = {"penetration": [(0.2, 0.3)]}
        scene.set_offset(b, 1.0)
        assert scene.problems(a) == {"slip": [(0.5, 0.8)], "joint_limit": [(1.5, 1.6)]}
        assert [(t, k) for t, k, _ in scene.problem_stops()] == [(0.5, "slip"), (1.2, "penetration"), (1.5, "joint_limit")]
        scene.seek(0.0)
        assert scene.next_problem(1)[:2] == (0.5, "slip") and scene.t == 0.5 and not scene.playing
        assert scene.next_problem(1)[:2] == (1.2, "penetration")
        assert scene.next_problem(-1)[:2] == (0.5, "slip")
        assert scene.next_problem(-1) is None  # nothing before
        assert scene.next_problem(1, item=a)[:2] == (1.5, "joint_limit")  # one motion's only
        scene.set_visible(b, False)
        assert [k for _, k, _ in scene.problem_stops()] == ["slip", "joint_limit"]  # hidden motions are skipped
        scene.set_visible(b, True)

        a.labels = MotionLabels(path="a.csv", segments=[Segment(label="걷기", start=0.0, end=0.5, track="동작"),
                                                         Segment(label="서기", start=0.5, end=1.0, track="동작")])
        b.labels = MotionLabels(path="b.csv", segments=[Segment(label="걷기", start=0.2, end=0.4, track="동작")])
        cat = {c["key"]: c for c in scene.label_catalog()}
        assert cat["동작: 걷기"]["segments"] == 2 and cat["동작: 걷기"]["seconds"] == pytest.approx(0.7)
        assert cat["동작: 걷기"]["motions"] == [a.label, b.label] and cat["동작: 서기"]["segments"] == 1
        scene.view.loop = False
        assert scene.play_segments("동작: 걷기", solo=True) == 2 and scene.playing
        assert scene.t == pytest.approx(0.0) and a.visible and not b.visible  # solo: only the motion being played
        scene.tick(0.6)  # past the first segment's end (0.5): on to b's at 1.0 + 0.2
        assert scene.t == pytest.approx(1.2) and b.visible and not a.visible
        assert scene.playlist_state()["index"] == 1 and scene.playlist_state()["id"] == b.label
        scene.tick(0.3)  # past the last one's end without looping: stops there
        assert not scene.playing and scene.t == pytest.approx(1.4)
        assert scene.step_segment(1)[0] is a and scene.t == pytest.approx(0.0)  # round to the first
        scene.stop_segments()
        assert scene.playlist is None and a.visible and b.visible  # both back
        assert scene.play_segments("동작: 없음") == 0 and scene.playlist is None
    finally:
        scene.view.loop = True
        scene.stop_segments()
        scene.remove(a)
        scene.remove(b)


def test_overlay_comparison(scene):
    """겹쳐 비교: B on A's pelvis, A a ghost, only B's parts beyond the tolerance drawn and coloured."""
    from retlens.app.robots import REGIONS
    from retlens.app.scene import GHOST_COLOR, diff_colors

    assert set(scene.robots.part_regions) == set(REGIONS)  # every G1 part has a body region
    assert diff_colors(np.array([3.0, 9.0, 30.0]), 3.0).tolist() == [[245, 205, 40], [220, 40, 35], [220, 40, 35]]
    scene.view.robot_translucent = False
    a = scene.add(SAMPLE)
    b = scene.add(SAMPLE)
    scene.set_compare(on=True, ref=a, item=b, tol_cm=3.0)
    assert scene.compare_pair() == (0, 1) and scene.compare_role(b) == "B"
    assert scene.robots.colors[0] == GHOST_COLOR and scene.robots._opac == (0.3, 1.0)
    scene.seek(0.6)
    scene.tick(0.0)
    now = scene.compare_now
    assert now["mean"] < 1e-6 and now["over"] == 0  # the same motion: nothing differs
    assert scene.robots._scales[:, 1].max() == 0.0 and scene.robots._scales[:, 0].min() == 1.0  # B hidden, A ghost
    assert "비교 기준" in a.handles["label_text"] and "비교 대상" in b.handles["label_text"]

    scene.set_offset(b, 0.4)  # same motion 0.4 s later: limbs differ, the pelvis is put on A's
    scene.tick(0.0)
    now = scene.compare_now
    assert now["over"] > 0 and now["worst"] in REGIONS
    pelvis = scene.robots.part_names.index(scene.robots.links[0])
    assert scene.robots._scales[pelvis, 1] == 0.0  # the pelvis itself lines up
    shown = scene.robots._scales[:, 1] > 0
    assert (scene.robots._sent_colors[shown, 1] != np.array(b.color, np.uint8)).any(axis=-1).all()  # painted
    s = scene.compare_series()
    assert len(s["t"]) and s["t"][0] == pytest.approx(0.4) and s["parts"].shape[1] == len(scene.robots.meshes)
    assert s["mean"].max() > 0.5 and set(s["regions"]) == set(REGIONS)
    rows = scene.compare_table()
    assert rows[0][0].startswith("전체") and len(rows) == 1 + len(REGIONS)

    scene.set_compare(on=False)
    scene.tick(0.0)
    assert scene.robots._opac is None and scene.robots._sent_colors is None and scene.compare_now is None
    assert scene.robots.colors == [a.color, b.color]
    scene.remove(a)
    scene.remove(b)


def test_balance_modes(scene, tmp_path):
    """균형 제어 in physics mode: MuJoCo runs (here a stand-in simulation) in the background, shown,
    measured and labelled per mode; every mode's result is kept, so switching back is instant."""
    import time

    from retlens import policy_replay as pr
    from retlens.policy_runner import PolicyRunner

    root = tmp_path / "GMT"
    for p in pr.gmt_paths(str(root)).values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("stand-in")
    calls = []

    def sim(motion, controller, progress):  # the reference at 50 Hz; "pd" falls twice, "harness" pulls 12 %
        calls.append(controller)
        progress(0, 1)
        n = int(round(motion.duration * 50)) + 1
        idx = np.clip(np.round(np.arange(n) / 50 * motion.fps).astype(int), 0, motion.num_frames - 1)
        col = [motion.joint_names.index(j) for j in pr.GMT_DOFS]
        falls = [0.5, 1.5] if controller == "pd" else []
        pull = {"harness_force_per_body_weight": {"mean": 0.12, "p95": 0.3, "max": 0.4}, "consistent": False,
                "issues": ["harness > 20% body weight in 30.0% of frames"]} if controller == "harness" else {}
        return pr.Result(controller, np.arange(n) / 50, motion.root_pos[idx], motion.root_quat[idx],
                         motion.dof_pos[idx][:, col],
                         {"controller": controller, "falls": len(falls), "fall_times_s": falls,
                          "fall_causes": ["tilt", "drop"][:len(falls)], "hold_falls": 0, "hold_fall_times_s": [],
                          "body_error_cm": 9.0 if controller == "pd" else 4.0, "torque_saturated_ratio": 0.2, **pull})

    def wait(item, key):
        end = time.time() + 30
        while key not in item.handles.get("phys", {}) and time.time() < end:
            time.sleep(0.02)
        return item.handles["phys"][key]

    old = scene.policy
    scene.policy = PolicyRunner(str(tmp_path / "policy"), gmt_root=str(root), simulate=sim, log=lambda *_: None)
    scene.policy.problem = lambda controller: ""  # the stand-in needs neither MuJoCo nor PyTorch
    try:
        assert SceneOptions().balance == "harness" and scene.balance == "harness"  # MuJoCo's harness by default
        a = scene.add(SAMPLE)
        scene.set_balance("pd")
        assert scene.phys_key == "pd" and scene.mode_label() == "없음 (MuJoCo)" and scene.balance_problem("pd") == ""
        scene.set_physics(True, "test")  # no Isaac needed
        pd = wait(a, "pd")
        assert scene.shown(a) is pd and scene.is_policy_result(pd) and not scene.runner.busy()
        assert scene.falls(a) == [(0.5, "기울어짐"), (1.5, "원본보다 낮음")]
        assert scene.job_text(a) == "완료 · 넘어짐 2 · 몸 위치 오차 9.0 cm · 토크 한계 초과 20.0%"
        assert scene.physics_status() == "물리 모드: 없음 (MuJoCo) · 넘어짐 2회 · 몸 위치 오차 9.0 cm"
        names, cols = scene.metric_table(None)
        vals = dict(zip(names, cols[0][1]))
        assert vals["재생 방식"] == "MuJoCo · 없음" and vals["물리: 넘어짐"] == "2" and vals["물리: 몸 위치 오차 (cm)"] == "9.0"
        assert vals["물리 판정"] == "넘어짐 2회" and vals["물리: 보조 힘 (체중 %)"] == "0.0"
        scene.seek(0.6)
        scene.tick(0.0)
        assert a.handles["label_text"].endswith(" · MuJoCo 제어 없음 · 넘어짐 2회 · 몸 오차 9.0 cm · 넘어짐 0.50s · 기울어짐")

        scene.set_balance("gmt")
        gmt = wait(a, "gmt")
        scene.tick(0.0)
        assert scene.shown(a) is gmt and scene.falls(a) == [] and " · GMT · 넘어짐 0회 · 몸 오차 4.0 cm" in a.handles["label_text"]

        scene.set_balance("harness")
        harness = wait(a, "harness")
        scene.tick(0.0)
        assert scene.shown(a) is harness and scene.mode_label() == "보조 힘 (MuJoCo)"
        assert scene.job_text(a) == "완료 · 넘어짐 0 · 보조 힘 12% 체중 · 몸 위치 오차 4.0 cm · 토크 한계 초과 20.0%"
        assert " · MuJoCo 보조 힘 · 넘어짐 0회 · 몸 오차 4.0 cm" in a.handles["label_text"]
        names, cols = scene.metric_table(None)
        vals = dict(zip(names, cols[0][1]))
        assert vals["재생 방식"] == "MuJoCo · 보조 힘" and vals["물리: 보조 힘 (체중 %)"] == "12.0"
        assert vals["물리 판정"] == "보조 힘 > 체중 20%: 프레임 30.0%"

        scene.set_balance("pd")  # kept: no new run
        assert scene.shown(a) is pd and calls == ["pd", "gmt", "harness"]
        assert [m for m, _ in scene.results_overview(a)] == ["보조 힘 (MuJoCo)", "없음 (MuJoCo)", "추적 정책 (GMT)"]
        b = scene.add(SAMPLE)  # added while physics mode is on: computed in the current mode (same motion: cached)
        assert wait(b, "pd") is not pd and calls == ["pd", "gmt", "harness"]
        scene.set_physics(False, "test")
        assert scene.shown(a) is a and scene.physics_status() == "물리 모드: 꺼짐"
    finally:
        scene.set_physics(False, "test")
        scene.set_balance("harness")
        for it in list(scene.items):
            scene.remove(it)
        scene.policy.shutdown()
        scene.policy = old


def test_batched_kinematics_match_the_urdf(scene):
    """RobotBatch's numpy forward kinematics against yourdfpy, link by link (the scene draws from a Drawing, the
    URDF's joints as plain data: yourdfpy itself moves the links here)."""
    import yourdfpy

    rb = scene.robots
    urdf = yourdfpy.URDF.load(DEFAULT_URDF, build_scene_graph=True, load_meshes=False)
    rng = np.random.default_rng(0)
    cfg = rng.uniform(-0.8, 0.8, (3, len(rb.joint_names)))
    T_base = np.tile(np.eye(4), (3, 1, 1))
    T_base[1, :3, 3] = [0.3, -1.0, 0.8]
    T = rb.forward(T_base, cfg)
    for k in range(3):
        urdf.update_cfg(cfg[k])
        for li, link in enumerate(rb.links):
            ref = T_base[k] @ urdf.get_transform(link, urdf.base_link)
            assert np.allclose(T[li, k], ref, atol=1e-9), link


def test_label_edits_undo_and_save(scene, tmp_path, monkeypatch):
    """라벨 편집: each edit (and a file's labels replacing them) is one undo step of its motion; an edit made from
    labels that changed meanwhile is refused; saved edits become the file's labels; the history follows the motion
    when it is retargeted again and goes when it is removed."""
    from retlens import motion_labels as ml

    a = scene.add(SAMPLE)
    events = []
    scene.listen(lambda e, p: events.append(e))
    try:
        base = ml.MotionLabels(path="a.labels.csv", segments=[ml.Segment(label="걷기", start=0.0, end=0.5),
                                                               ml.Segment(label="서기", start=0.5, end=1.0)])
        a.labels = base
        new, seg = ml.split(base, base.segments[0], 0.2, a.robot.fps)
        assert scene.edit_labels(a, base, new, "구간 나누기", before=base.segments[0], after=seg)
        assert a.labels is new and scene.labels_dirty(a) and "labels" in events
        assert scene.label_undo_text(a) == ("구간 나누기", None)
        assert not scene.edit_labels(a, base, new, "다시")  # made from labels that are no longer there: refused
        assert scene.edit_labels(a, new, new, "그대로") and scene.label_undo_text(a)[0] == "구간 나누기"  # no step
        assert scene.undo_labels(a) == ("구간 나누기", base.segments[0]) and a.labels is base
        assert not scene.labels_dirty(a) and scene.label_undo_text(a) == (None, "구간 나누기")
        assert scene.undo_labels(a, redo=True) == ("구간 나누기", seg) and a.labels is new
        path = str(tmp_path / "a.labels.csv")
        ml.save_csv(new, path)
        saved = scene.labels_saved(a, new, path)
        assert not scene.labels_dirty(a) and saved.path == os.path.abspath(path) and not saved.edited
        assert scene.labels_saved(a, new, path) is None  # not those labels any more
        scene.set_labels(a, None)  # 빼기 is a step too
        assert a.labels is None and scene.undo_labels(a) == ("라벨 빼기", None) and a.labels is saved
        assert set(scene.label_names()) == {"걷기", "서기"}
        hist = scene.label_history[a]
        a.retarget = {"foot_flat": False, "swing_clearance_cm": 0.0, "self_collision": False}
        monkeypatch.setattr(scene, "_load_with", lambda item, ff, sw, sc, opt=False: scene_module_load(item))
        b = scene.retarget_again(a, foot_flat=True)
        assert b.labels is saved and scene.label_history.get(b) is hist and a not in scene.label_history
        scene.remove(b)
        assert b not in scene.label_history
    finally:
        scene._listeners.pop()
        for it in list(scene.items):
            scene.remove(it)


def test_cut_time_is_an_undo_step(scene, monkeypatch):
    """시간 잘라내기: spans on frames, joined when they touch, an undo step with the label edits; kept_spans is the
    rest; it follows the motion when retargeted again and goes when it is removed."""
    a = scene.add(SAMPLE)
    try:
        dur, fps = a.robot.duration, a.robot.fps
        assert scene.cut_spans(a) == () and scene.kept_spans(a) == [(0.0, dur)]
        assert scene.cut_time(a, dur - 0.5, dur + 3.0, "끝 잘라내기")  # past the end: up to the end
        assert scene.cut_spans(a) == ((round(round((dur - 0.5) * fps) / fps, 6), round(dur, 6)),)
        assert not scene.cut_time(a, dur - 0.4, dur - 0.2)  # inside what is cut: nothing changes, no step
        assert not scene.cut_time(a, 0.2, 0.2 + 0.2 / fps)  # less than a frame
        assert scene.cut_time(a, 0.2, 0.4)
        assert scene.cut_time(a, 0.4, 0.6)  # touches the one before: one span
        (s0, e0), (s1, _e1) = scene.cut_spans(a)
        assert (s0, e0) == (0.2, 0.6) and s1 == scene.cut_spans(a)[1][0]
        assert scene.kept_spans(a) == [(0.0, 0.2), (0.6, s1)]
        assert scene.label_undo_text(a) == ("시간 잘라내기", None)
        assert scene.undo_labels(a) == ("시간 잘라내기", None)
        assert scene.cut_spans(a) == ((0.2, 0.4), (s1, round(dur, 6)))
        scene.undo_labels(a, redo=True)
        assert scene.cut_spans(a)[0] == (0.2, 0.6)
        a.retarget = {"foot_flat": False, "swing_clearance_cm": 0.0, "self_collision": False}
        monkeypatch.setattr(scene, "_load_with", lambda item, ff, sw, sc, opt=False: scene_module_load(item))
        cuts = scene.cut_spans(a)
        b = scene.retarget_again(a, foot_flat=True)
        assert scene.cut_spans(b) == cuts and a not in scene.cuts
        assert scene.clear_cuts(b) and scene.cut_spans(b) == () and not scene.clear_cuts(b)
        assert scene.undo_labels(b) == ("시간 잘라내기 모두 취소", None) and scene.cut_spans(b) == cuts
        scene.remove(b)
        assert b not in scene.cuts
    finally:
        for it in list(scene.items):
            scene.remove(it)


def test_split_file_is_an_undo_step(scene):
    """파일 나누기: points on frames inside the motion, an undo step with the cuts; parts() is the kept time cut at
    them (a point inside cut time does nothing); it goes when the motion is removed."""
    a = scene.add(SAMPLE)
    try:
        dur, fps = a.robot.duration, a.robot.fps
        assert scene.parts(a) == [(0.0, dur)]
        assert not scene.split_file(a, 0.0) and not scene.split_file(a, dur)  # at the ends: nothing to split
        assert scene.split_file(a, 1.0) and not scene.split_file(a, 1.0 + 0.2 / fps)  # already there
        assert scene.split_file(a, 0.5)
        assert scene.split_points(a) == (0.5, 1.0) and scene.parts(a) == [(0.0, 0.5), (0.5, 1.0), (1.0, dur)]
        assert scene.cut_time(a, 0.8, 1.2)  # the split at 1.0 is inside the cut: two parts
        assert scene.parts(a) == [(0.0, 0.5), (0.5, 0.8), (1.2, dur)]
        assert scene.undo_labels(a) == ("시간 잘라내기", None) and scene.split_points(a) == (0.5, 1.0)
        assert scene.undo_labels(a) == ("파일 나누기", None) and scene.split_points(a) == (1.0,)
        assert scene.unsplit(a, 0.9) and scene.split_points(a) == ()
        assert not scene.unsplit(a)
        scene.undo_labels(a)
        assert scene.split_points(a) == (1.0,)
        scene.remove(a)
        assert a not in scene.splits
    finally:
        for it in list(scene.items):
            scene.remove(it)


def scene_module_load(item):
    """A retarget stand-in: the same motion again (test_label_edits_undo_and_save)."""
    import copy

    new = copy.copy(item)
    new.handles, new.info, new.metrics = {}, dict(item.info), dict(item.metrics)
    return new


def test_one_history_undoes_the_work(scene, monkeypatch):
    """되돌리기 / 다시 실행: one history of the work, last first, whichever motion: opening and closing motions (a
    closed one comes back as it was: place, offset, labels and their history, the overlay comparison), a motion's
    offset (a box's quick changes one step), visibility and 다시 리타게팅, label edits, 시간 자동 정렬 (one step);
    something new done after undoing drops what could be redone."""
    from retlens import motion_labels as ml

    scene.clear_history()
    a = scene.add(SAMPLE)
    b = scene.add(SAMPLE)
    try:
        assert scene.undo_text() == (f"모션 열기 ({b.label})", None)
        scene.set_offset(b, 0.3)
        scene.set_offset(b, 0.5)  # the box's arrows held: one step
        assert scene.undo_text()[0] == f"시간 오프셋 ({b.label})" and len(scene.history["undo"]) == 3
        scene.set_visible(a, False)
        scene.set_visible(a, False)  # nothing changed: no step
        base = ml.MotionLabels(path="a.labels.csv", segments=[ml.Segment(label="걷기", start=0.0, end=1.0)])
        b.labels = base
        new, seg = ml.split(base, base.segments[0], 0.4, b.robot.fps)
        assert scene.edit_labels(b, base, new, "구간 나누기", before=base.segments[0], after=seg)
        scene.set_compare(on=True, ref=a, item=b)
        scene.remove(b)
        assert b not in scene.items and not scene.compare.on
        assert scene.undo_text()[0] == f"모션 닫기 ({b.label})"

        done = scene.undo()  # 닫기 undone: b back in its place, as it was
        assert done["item"] is b and scene.items == [a, b] and b.offset == 0.5 and b.labels is new
        assert scene.compare.on and scene.compare.ref is a and scene.compare.item is b
        assert "label" in b.handles and scene.undo_text() == (f"구간 나누기 ({b.label})", f"모션 닫기 ({b.label})")
        done = scene.undo()  # the label edit, on the motion that came back
        assert done["kind"] == "labels" and done["segment"] == base.segments[0] and b.labels is base
        scene.undo()
        assert a.visible
        scene.undo()
        assert b.offset == 0.0
        scene.undo()  # 열기 undone
        assert scene.items == [a] and scene.undo_text() == (f"모션 열기 ({a.label})", f"모션 열기 ({b.label})")
        for _ in range(4):  # and done again: b opened, offset, a hidden, the label edit
            assert scene.undo(redo=True) is not None
        assert scene.items == [a, b] and b.offset == 0.5 and not a.visible and b.labels is new
        assert scene.undo_text()[1] == f"모션 닫기 ({b.label})"
        scene.set_offset(a, 1.0)  # something new: what was undone is gone
        assert scene.undo_text() == (f"시간 오프셋 ({a.label})", None) and scene.undo(redo=True) is None
        assert not scene.label_history[b]["redo"]

        scene.auto_align(a)  # every other motion's offset: one step
        assert scene.undo_text()[0] == f"시간 자동 정렬 (기준 {a.label})"
        scene.set_offset(b, 0.25)
        scene.undo()
        scene.undo()
        assert b.offset == 0.5

        b.retarget = {"foot_flat": False, "swing_clearance_cm": 0.0, "self_collision": False}
        monkeypatch.setattr(scene, "_load_with", lambda item, ff, sw, sc, opt=False: scene_module_load(item))
        c = scene.retarget_again(b, foot_flat=True)
        assert scene.items == [a, c] and scene.undo_text()[0] == f"다시 리타게팅 ({c.label})"
        scene.set_offset(c, 2.0)
        done = scene.undo()  # the step made on the new one
        assert c.offset == 0.5
        done = scene.undo()  # back to the motion it replaced, with what it has now
        assert done["item"] is b and done["replaced"] is c and scene.items == [a, b] and b.labels is new
        assert scene.label_history.get(b) is not None and scene.compare.item is b
        scene.undo()
        assert a.offset == 0.0
        scene.undo()  # b's label edit, made before the retarget: still b's
        assert b.labels is base

        scene.clear_history()  # a new work
        assert scene.undo_text() == (None, None) and scene.undo() is None
    finally:
        scene.set_compare(on=False)
        for it in list(scene.items):
            scene.remove(it)
        scene.clear_history()


def test_undo_after_saving_over_the_file_is_unsaved(scene, tmp_path):
    """Saved over the file the labels came from, then undone: what comes back is no longer in that file."""
    from retlens import motion_labels as ml

    a = scene.add(SAMPLE)
    try:
        path = str(tmp_path / "x.labels.csv")
        ml.save_csv(ml.MotionLabels(path="", segments=[ml.Segment("a", 0.0, 1.0)]), path)
        loaded = scene.set_labels(a, path)
        new, _seg = ml.relabeled(loaded, loaded.segments[0], "b")
        assert scene.edit_labels(a, loaded, new, "라벨 바꾸기")
        ml.save_csv(new, path)
        scene.labels_saved(a, new, path)
        assert not scene.labels_dirty(a)
        scene.undo_labels(a)
        assert a.labels.segments[0].label == "a" and scene.labels_dirty(a)
    finally:
        scene.remove(a)


def test_fall_causes_shown(scene):
    """넘어짐 원인: a MuJoCo result's falls with their first causes (clip and after it), the name tag from the onset
    (at most FALL_NOTE_LEAD_S before), the hover text, the result line, the API's falls; a failed diagnosis, an
    older result and Isaac's first 20 say so."""
    from types import SimpleNamespace as NS

    from retlens.app import api_core

    toe = {"fall_time_s": 0.5, "primary_cause": "toe_catch", "primary_onset_s": 0.3,
           "primary_evidence": {"feet": ["left_ankle_roll_link"], "clip_foot_speed_mps": [0.9],
                                "clip_clearance_cm": [3.0], "sim_sole_height_cm": [0.2], "contact_force_n": [310]},
           "candidates": [{"cause": "toe_catch", "onset_s": 0.3, "active_at_window_start": False, "active_since_s": 0.3},
                          {"cause": "support_exit", "onset_s": 0.2, "active_at_window_start": True,
                           "active_since_s": 0.05}], "rule": "tilt"}
    exit_ = {"fall_time_s": 2.5, "primary_cause": "support_exit", "primary_onset_s": 1.2, "primary_evidence": {},
             "candidates": [], "rule": "drop"}
    slip = {"fall_time_s": 3.2, "primary_cause": "foot_slip", "primary_onset_s": 3.0, "primary_evidence": {},
            "candidates": [], "rule": "low"}
    pol = {"controller": "pd", "falls": 2, "fall_times_s": [0.5, 2.5], "fall_causes": ["tilt", "drop"], "hold_falls": 1,
           "hold_fall_times_s": [3.2], "hold_fall_causes": ["low"], "first_fall_cause": "toe_catch",
           "fall_diagnosis": [toe, exit_], "hold_fall_diagnosis": [slip]}
    src = NS(info={"policy_replay": pol}, metrics={"phys_falls": 2, "phys_body_error_cm": 9.0, "phys_saturated_pct": 20.0})
    assert scene.falls_of(src) == [(0.5, "발끝 걸림"), (2.5, "지지면 이탈"), (3.2, "클립이 끝난 뒤 · 발 미끄러짐")]
    assert scene.fall_note(src, 0.35) == "넘어짐 0.50s · 발끝 걸림 0.30s부터" and scene.fall_note(src, 0.1) == ""
    assert scene.fall_note(src, 1.5) == "" and scene.fall_note(src, 1.8) == "넘어짐 2.50s · 지지면 이탈 1.20s부터"
    assert scene.fall_note(src, 3.1) == "넘어짐 3.20s (클립이 끝난 뒤) · 발 미끄러짐 3.00s부터"
    tip = scene.fall_tip(src, scene.fall_details(src)[0])
    assert tip.splitlines()[0] == "넘어짐 0.50s · 1차 원인 발끝 걸림 (0.30s부터, 0.20초 전)"
    assert "근거: 왼발" in tip and "함께: 지지면 이탈 (0.05s부터 계속)" in tip and tip.endswith("넘어짐 판정: 기울어짐")
    assert scene.result_text(src).startswith("넘어짐 2 (발끝 걸림 1 · 지지면 이탈 1) (+1 끝난 뒤)")
    falls = api_core.falls_info(scene, src)
    assert [(f["time_s"], f["cause_id"], f["rule"], f["after_clip"]) for f in falls] == [
        (0.5, "toe_catch", "tilt", False), (2.5, "support_exit", "drop", False), (3.2, "foot_slip", "low", True)]
    assert falls[0]["others"][0]["since_s"] == 0.05 and falls[2]["cause"] == "클립이 끝난 뒤 · 발 미끄러짐"
    failed = NS(info={"policy_replay": {**pol, "fall_diagnosis": [], "hold_fall_diagnosis": [],
                                        "fall_diagnosis_error": "ValueError: x"}}, metrics={})
    assert scene.falls_of(failed)[0] == (0.5, "기울어짐")
    assert "원인 분석 실패: ValueError: x" in scene.fall_tip(failed, scene.fall_details(failed)[0])
    old = NS(info={"policy_replay": {"fall_times_s": [0.5], "fall_causes": ["tilt"]}}, metrics={})
    assert scene.fall_tip(old, scene.fall_details(old)[0]).endswith("판정 기울어짐 (원인 분석이 없는 이전 결과)")
    isaac = NS(info={"physics": {"fall_times_s": [float(t) for t in range(25)], "harness_scale": 1.0, "fall_diagnosis": [
        {"fall_time_s": float(t), "primary_cause": "support_exit", "primary_onset_s": t - 0.2} for t in range(20)]}},
        metrics={"phys_falls": 25})
    assert "(지지면 이탈 20, 앞 20회)" in scene.result_text(isaac)
    assert scene.fall_details(isaac)[22]["why_none"] == "원인 분석은 앞 20회만"



def test_label_choices_come_from_the_label_definition_files(scene, tmp_path, monkeypatch):
    """라벨 바꾸기 / 구간 추가 offer every label the label definition files (자동 라벨 rule files) give: the
    segment's track first, then the labels in use; read again when the file changes, left out when it is broken.
    The rule file a motion's automatic labels came from counts without the setting."""
    from retlens import autolabel
    from retlens.app import api_core
    from retlens.synthetic import walking_bvh_text

    rules = tmp_path / "defs.yaml"
    rules.write_text("name: 정의\ntracks:\n  - track: 작업\n    rules:\n"
                     "      - {label: 집기, name: 물건 집기, color: '#112233', when: {손: 뻗기}}\n"
                     "      - {label: 놓기, when: {손: 작업}}\n      - {label: 서기}\n"
                     "  - {track: 이동, axis: 이동, skip: [정지]}\n", encoding="utf-8")
    monkeypatch.setattr(autolabel, "rules_file", lambda: "")
    a = scene.add(SAMPLE)
    human = None
    try:
        hand = tmp_path / "a.labels.csv"
        hand.write_text("label,start_s,end_s,track\n쓰기,0,0.5,작업\n쓰기,0.5,1,작업\n다른,0,1,기타\n", encoding="utf-8")
        scene.set_labels(a, str(hand))
        assert scene.label_names("작업", a) == ["쓰기", "다른"]  # no definition file: the labels in use
        assert scene.label_definitions(a) == ({}, []) and "label_definitions" not in api_core.item_info(scene, a)
        monkeypatch.setattr(autolabel, "rules_file", lambda: str(rules))
        names = scene.label_names("작업", a)
        assert names[:4] == ["집기", "놓기", "서기", "쓰기"]  # the track's definitions first, then the ones in use
        assert names.index("발 옮기기") < names.index("다른") and "정지" not in names
        defined, files = scene.label_definitions(a)
        assert files == [str(rules)] and list(defined) == ["작업", "이동"]
        assert scene.label_definition("집기", "작업", a) == ("물건 집기", (0x11, 0x22, 0x33))
        assert scene.label_definition("없음", "작업", a) is None
        info = api_core.item_info(scene, a)["label_definitions"]
        assert info["files"] == [str(rules)] and info["tracks"]["작업"] == ["집기", "놓기", "서기"]
        st = rules.stat()
        rules.write_text("name: 정의\nrules:\n  - {label: 새것}\n", encoding="utf-8")  # changed: read again
        os.utime(rules, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        assert scene.label_names("", a)[0] == "새것"
        st = rules.stat()
        rules.write_text("rules: [broken\n", encoding="utf-8")
        os.utime(rules, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        assert scene.label_definitions(a) == ({}, []) and scene.label_names("작업", a) == ["쓰기", "다른"]
        # automatic labels: their own rule file, with no setting
        monkeypatch.setattr(autolabel, "rules_file", lambda: "")
        bvh = tmp_path / "walk.bvh"
        bvh.write_text(walking_bvh_text(seconds=2.0))
        own = tmp_path / "own.yaml"
        own.write_text("name: 자기\nrules:\n  - {label: 걷기2, when: {이동: 걷기}}\n  - {label: 그밖}\n", encoding="utf-8")
        human = scene.add(str(bvh))
        assert not scene.auto_label(human, str(own)).error
        assert scene.label_definitions(human)[1] == [str(own)]
        assert scene.label_names("", human)[:2] == ["걷기2", "그밖"]
    finally:
        scene.remove(a)
        if human is not None:
            scene.remove(human)


def test_trimming_a_motion_end(scene):
    """트리밍 (a bar's end dragged): the cut from that end set to the edge, on frames, a frame kept at least; dragged
    back out it gives the time back; dragged in past a middle cut it takes it in; one undo step each."""
    a = scene.add(SAMPLE)
    try:
        dur, fps = a.robot.duration, a.robot.fps
        f = lambda t: round(round(t * fps) / fps, 6)  # noqa: E731
        assert scene.kept_bounds(a) == (0.0, dur)
        assert scene.trim(a, "end", dur - 0.5)
        assert scene.cut_spans(a) == ((f(dur - 0.5), round(dur, 6)),) and scene.kept_bounds(a)[1] == f(dur - 0.5)
        assert scene.undo_text()[0] == f"끝 트리밍 ({a.label})"
        assert scene.trim(a, "end", dur - 0.2)  # back out: less is cut
        assert scene.cut_spans(a) == ((f(dur - 0.2), round(dur, 6)),)
        assert scene.trim(a, "end", dur + 5)  # past the end: nothing cut from it
        assert scene.cut_spans(a) == () and not scene.trim(a, "end", dur)
        assert scene.trim(a, "start", 0.3) and scene.kept_bounds(a) == (f(0.3), dur)
        assert scene.cut_time(a, 0.6, 0.8)  # a cut in the middle stays while the end is trimmed apart from it
        assert scene.trim(a, "end", 1.0) and scene.cut_spans(a) == ((0.0, f(0.3)), (0.6, 0.8), (1.0, round(dur, 6)))
        assert scene.trim(a, "end", 0.7, scene.cut_spans(a))  # in past it: joined with it
        assert scene.cut_spans(a) == ((0.0, f(0.3)), (0.6, round(dur, 6)))
        assert scene.trim(a, "start", 5.0)  # never past the other edge: a frame stays
        assert scene.kept_spans(a) == [(round(0.6 - 1 / fps, 6), 0.6)]
        scene.undo()
        assert scene.kept_bounds(a) == (f(0.3), 0.6)
    finally:
        for it in list(scene.items):
            scene.remove(it)


def test_moving_a_motion_in_the_list(scene):
    """순서 바꾸기: the motion's place in the list is its lane in the 3D view side by side (and the timeline row);
    an undo step."""
    scene.clear_history()
    a, b, c = scene.add(SAMPLE), scene.add(SAMPLE), scene.add(SAMPLE)
    try:
        assert scene.move_item(c, 0) and scene.items == [c, a, b]
        assert [it.handles["index"] for it in scene.items] == [0, 1, 2]
        assert not scene.move_item(c, 0) and not scene.move_item(c, -5)  # already there
        assert scene.undo_text()[0] == f"순서 바꾸기 ({c.label})"
        scene.tick(0.0)
        lanes = {id(it): float(np.asarray(it.handles["pos"])[1]) for it in scene.items}
        assert lanes[id(c)] > lanes[id(a)] > lanes[id(b)]  # side by side in list order (-index * spacing)
        scene.undo()
        assert scene.items == [a, b, c] and c.handles["index"] == 2
        scene.undo(redo=True)
        assert scene.items == [c, a, b]
    finally:
        for it in list(scene.items):
            scene.remove(it)
        scene.clear_history()


def test_hidden_robots_are_not_posed(scene, monkeypatch):
    """Hidden robots keep the transforms they had (no forward kinematics for them), and nothing is sent once all
    are hidden; shown again, they are posed at the time shown."""
    a, b = scene.add(SAMPLE), scene.add(SAMPLE)
    try:
        scene.seek(0.5)
        scene.tick(0.0)
        posed = []
        real = scene.robots.forward
        monkeypatch.setattr(scene.robots, "forward", lambda T, cfg: posed.append(len(T)) or real(T, cfg))
        scene.set_visible(b, False)
        scene.seek(1.0)
        scene.tick(0.0)
        assert posed == [1]  # a only
        sent = []
        monkeypatch.setattr("retlens.app.robots.set_props", lambda h, **kw: sent.append(kw))
        scene.set_visible(a, False)
        scene.seek(1.2)
        scene.tick(0.0)  # all hidden: hidden once more (scales), then nothing
        scene.seek(1.4)
        n = len(sent)
        scene.tick(0.0)
        assert len(sent) == n
        scene.set_visible(b, True)
        scene.seek(1.6)
        scene.tick(0.0)
        assert posed[-1] == 1 and len(sent) > n
    finally:
        for it in list(scene.items):
            scene.remove(it)
