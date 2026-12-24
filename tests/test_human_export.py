"""사람 모션 저장 (retlens.human_export): a person's file cut to parts in its own format, frames exactly those of the
source, labels and a json each, never over the source; retlens-cli cut; 라벨 구간마다 나누기; an FBX through Blender
keeping its rest pose and its take's prop file in step."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from retlens import human_export as hx  # noqa: E402
from retlens import motion_labels  # noqa: E402
from retlens.io.bvh import load_bvh  # noqa: E402
from retlens.motion import SkeletonMotion  # noqa: E402
from retlens.motion_labels import MotionLabels, Segment  # noqa: E402
from retlens.synthetic import walking_bvh_text  # noqa: E402


def _bvh(tmp_path, name="walk_demo.bvh", seconds=4.0, fps=60.0):
    p = tmp_path / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(walking_bvh_text(seconds=seconds, fps=fps), encoding="utf-8")
    return str(p)


def _labels():
    return MotionLabels(path="", segments=[Segment("go", 0.5, 1.5, "unit"), Segment("back", 1.5, 2.5, "unit"),
                                           Segment("stand", 0.0, 0.5, "phase")])


def test_bvh_parts_are_the_source_frames(tmp_path):
    src = _bvh(tmp_path)
    human = load_bvh(src)
    out = str(tmp_path / "out")
    res = hx.save_human(human, out, ["a", "b"], [(0.5, 1.5), (1.5, 2.5)], labels=_labels(), removed=[(0.0, 0.5)],
                        splits=[1.5])
    assert res["format"] == "bvh" and [p["name"] for p in res["pieces"]] == ["a", "b"]
    for p, t0 in zip(res["pieces"], (0.5, 1.5)):
        m = load_bvh(os.path.join(out, p["name"] + ".bvh"))
        i0 = int(round(t0 * human.fps))
        assert m.num_frames == p["frames"] == 60 and np.isclose(m.fps, human.fps)
        assert np.allclose(m.positions, human.positions[i0:i0 + m.num_frames])  # the same frames, nothing resampled
        assert m.joint_names == human.joint_names
        j = json.load(open(p["info"], encoding="utf-8"))
        assert j["source"] == os.path.abspath(src) and j["human"]["source_frames"] == [i0, i0 + 60]
        assert j["removed_s"] == [[0.0, 0.5]] and j["splits_s"] == [1.5] and j["human"]["file"] == p["name"] + ".bvh"
    lab = motion_labels.load(os.path.join(out, "a.labels.csv"), os.path.join(out, "a.bvh"), human.fps, 1.0)
    assert sorted((s.track, s.label, round(s.start, 3), round(s.end, 3)) for s in lab.segments) == [("unit", "go", 0.0, 1.0)]
    assert not os.path.exists(os.path.join(out, "b_Prop.fbx"))  # a BVH has no prop files


def test_bvh_with_a_reader_rate_keeps_its_duration(tmp_path):
    """A BVH whose reader rate differs from its frame time (a cgspeed CMU trial) gets the reader's frame time and
    loses the T-pose frame the reader dropped."""
    src = _bvh(tmp_path, seconds=2.0)
    human = load_bvh(src)
    human.fps = 30.0  # as if the reader knew the file's 60 fps frame time was wrong
    human.positions = human.positions[1:]
    human.meta["dropped_frames"] = 1
    hx.save_human(human, str(tmp_path / "out"), ["p"], [(0.0, 1.0)])
    text = open(tmp_path / "out" / "p.bvh", encoding="utf-8").read()
    assert "Frames: 30" in text and "Frame Time: 0.0333333" in text
    m = load_bvh(str(tmp_path / "out" / "p.bvh"))
    full = load_bvh(src)
    assert np.allclose(m.positions, full.positions[1:31])


def test_amass_rows_are_cut_and_the_rest_kept(tmp_path):
    T = 50
    src = tmp_path / "subject_stageii.npz"
    np.savez(src, poses=np.arange(T * 165, dtype=float).reshape(T, 165), trans=np.arange(T * 3.0).reshape(T, 3),
             betas=np.arange(16.0), gender=np.array("female"), mocap_frame_rate=np.array(50.0),
             mocap_time_length=np.array(1.0), markers=np.zeros((T, 4, 3)), labels=np.array(["a", "b", "c", "d"]))
    human = SkeletonMotion(name="s", joint_names=["pelvis"], parents=np.array([-1]), positions=np.zeros((T, 1, 3)),
                           fps=50.0, source=str(src), meta={"format": "amass_npz"})
    res = hx.save_human(human, str(tmp_path / "out"), ["p"], [(0.2, 0.6)])
    with np.load(res["pieces"][0]["files"][0], allow_pickle=True) as d:
        assert np.array_equal(d["poses"], np.arange(T * 165, dtype=float).reshape(T, 165)[10:30])
        assert d["trans"].shape == (20, 3) and d["markers"].shape == (20, 4, 3)
        assert np.array_equal(d["betas"], np.arange(16.0)) and str(d["gender"]) == "female"
        assert list(d["labels"]) == ["a", "b", "c", "d"] and np.isclose(float(d["mocap_time_length"]), 0.4)


def test_never_over_the_source_and_counts_checked(tmp_path):
    src = _bvh(tmp_path)
    human = load_bvh(src)
    folder = os.path.dirname(src)
    with pytest.raises(ValueError, match="원본"):
        hx.save_human(human, folder, ["walk_demo"], [(0.0, 1.0)])
    assert sorted(os.listdir(folder)) == ["walk_demo.bvh"]  # nothing written
    with pytest.raises(ValueError, match="수가 다릅니다"):
        hx.save_human(human, str(tmp_path / "o"), ["a", "b"], [(0.0, 1.0)])
    with pytest.raises(ValueError, match="다시 쓸 수 없는|BVH"):
        hx.save_human(SkeletonMotion(name="m", joint_names=["a"], parents=np.array([-1]), positions=np.zeros((5, 1, 3)),
                                     fps=30.0, source=str(tmp_path / "x.c3d"), meta={"format": "c3d"}),
                      str(tmp_path / "o"), ["a"], [(0.0, 0.1)])
    assert hx.why_not(None) and hx.kind_of(human) == "bvh"


def test_parts_names_and_track_parts():
    assert hx.parts_from(100, 10.0, None, [(0.0, 1.0)], [5.0]) == [(1.0, 5.0), (5.0, 10.0)]
    assert hx.parts_from(100, 10.0, (2.0, 4.0)) == [(2.0, 4.0)]
    assert hx.numbered("x", 1) == ["x"] and hx.numbered("x", 3) == ["x_01", "x_02", "x_03"]
    assert hx.label_names(["go: a/b", "go: a/b", "go: a/b_01"]) == ["go_a_b_01", "go_a_b_02", "go_a_b_01_2"]
    assert hx.track_parts(_labels(), "unit", 30.0, 2.0) == [(0.5, 1.5, "go"), (1.5, 2.0, "back")]
    assert hx.track_parts(_labels(), "none", 30.0, 2.0) == [] and hx.track_parts(None, "unit", 30.0, 2.0) == []
    assert hx.frame_span(1.0, 2.0, 120.0, 10_000) == (120, 240)
    for fps in (25.0, 29.97, 30.0, 59.94, 120.0):  # units meet at a time a frame is not exactly on
        edges = [round(k * 1.0333333 + 0.0137, 6) for k in range(12)]
        spans = [hx.frame_span(a, b, fps, 100_000) for a, b in zip(edges, edges[1:])]
        assert all(s1[0] == s0[1] for s0, s1 in zip(spans, spans[1:])), (fps, spans)
    assert hx.prop_names("p", 2) == ["p_Prop.fbx", "p_Prop2.fbx"]


def test_split_by_track_on_the_timeline():
    """라벨 구간마다 나누기: the time outside the track's segments cut (with the cuts there before), a split where
    segments meet, one undo step; the parts are the segments."""
    from retlens.app.scene import MotionScene, SceneOptions
    from retlens.compare import Item
    from retlens.synthetic import g1_motion

    sc = MotionScene.__new__(MotionScene)  # the trim state alone (no viser, no robot model)
    import threading

    sc.lock, sc.items, sc.cuts, sc.splits, sc.label_history = threading.RLock(), [], {}, {}, {}
    sc.opts = SceneOptions()
    calls = []
    sc._labels_changed = lambda it: calls.append(it)
    sc._push_undo = lambda it, lab, a, b, what: calls.append(what)
    robot = g1_motion(seconds=3.0, fps=30.0)
    it = Item(label="demo", source="demo.npz", kind="npz", robot=robot, labels=_labels())
    sc.items.append(it)
    sc.cuts[it] = ((2.8, 3.0),)
    assert sc.split_by_track(it, "unit")
    assert sc.cut_spans(it) == ((0.0, 0.5), (2.5, 3.0)) and sc.split_points(it) == (1.5,)
    assert sc.parts(it) == [(0.5, 1.5), (1.5, 2.5)]
    assert "라벨 구간마다 나누기: unit" in calls
    assert not sc.split_by_track(it, "unit")  # nothing changes the second time
    assert not sc.split_by_track(it, "missing")


def _cli(*args, tmp_path):
    env = dict(os.environ, RETLENS_USER_DIR=str(tmp_path / "user"))
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "retlens_cli.py"), *args], env=env,
                         capture_output=True, timeout=300, cwd=ROOT)
    text = out.stdout.decode("utf-8").strip().splitlines()
    assert len(text) <= 1, text[:3]
    return out.returncode, json.loads(text[-1]) if text else None


def test_cli_cut(tmp_path):
    src = _bvh(tmp_path)
    with open(os.path.splitext(src)[0] + ".labels.csv", "w", encoding="utf-8") as f:
        f.write("label,start_s,end_s,track\ngo,0.5,1.5,unit\nback,1.5,2.5,unit\n")
    code, out = _cli("cut", src, "--out", str(tmp_path / "a"), "--remove", "0", "0.5", "--split", "1.5,3",
                     tmp_path=tmp_path)
    assert code == 0, out
    assert [(p["name"], p["start_s"], p["end_s"]) for p in out["motions"][0]["pieces"]] == \
        [("walk_demo_01", 0.5, 1.5), ("walk_demo_02", 1.5, 3.0), ("walk_demo_03", 3.0, 4.0)]
    assert os.path.isfile(tmp_path / "a" / "walk_demo_01.labels.csv")
    code, out = _cli("cut", src, "--out", str(tmp_path / "b"), "--by-track", "unit", tmp_path=tmp_path)
    assert code == 0 and [p["name"] for p in out["motions"][0]["pieces"]] == ["go", "back"]
    assert out["pieces"] == 2 and np.isclose(out["seconds"], 2.0)
    code, out = _cli("cut", src, "--out", str(tmp_path / "c"), "--by-track", "nothing", tmp_path=tmp_path)
    assert code == 1 and "구간이 없습니다" in out["motions"][0]["error"]
    code, out = _cli("cut", src, "--out", os.path.dirname(src), tmp_path=tmp_path)
    assert code == 1 and "원본" in out["motions"][0]["error"]


def test_cli_units(tmp_path):
    """최소 단위 찾기 on the command line: a motion without objects is one unit (the notes say why); cut --units
    writes a piece per unit with the units in their own label track."""
    from retlens import motion_labels, units

    src = _bvh(tmp_path)
    code, out = _cli("units", src, "--range", "0.5", "3.5", tmp_path=tmp_path)
    assert code == 0, out
    (m,) = out["motions"]
    assert out["track"] == units.TRACK and m["kind"] == "none" and m["duration_s"] == 4.0
    assert [(u["label"], u["start_s"], u["end_s"]) for u in m["units"]] == [("전체", 0.5, 3.5)]
    assert any("물체가 없습니다" in n for n in m["notes"])
    code, out = _cli("cut", src, "--out", str(tmp_path / "u"), "--units", tmp_path=tmp_path)
    assert code == 0 and [p["name"] for p in out["motions"][0]["pieces"]] == ["walk_demo"], out
    lab = motion_labels.load(str(tmp_path / "u" / "walk_demo.labels.csv"), str(tmp_path / "u" / "walk_demo.bvh"), 60.0)
    assert [(s.track, s.label) for s in lab.segments] == [(units.TRACK, "전체")]
    code, out = _cli("cut", src, "--out", str(tmp_path / "v"), "--units", "--split", "1", tmp_path=tmp_path)
    assert code == 1 and "--units" in out["error"]


# --------------------------------------------------------------------------- with Blender
def _blender():
    from retlens.io.fbx import find_blender

    try:
        return find_blender()
    except FileNotFoundError:
        return None


# a person whose armature object itself moves and turns (as a Biped's root does) and whose bones bend, at 30 fps;
# its take's props in a file of their own at 120 fps (a box rising 1 m over 4 s). The person's own export is made at
# frame 1, where the pose is the rest pose, so the file's rest is that (Blender writes the current pose as the rest).
MAKE_PERSON = r"""
import bpy, math, sys
person, prop = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 30
arm = bpy.data.objects.new("Body", bpy.data.armatures.new("Body"))
sc.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
hips = eb.new("Hips"); hips.head = (0, 0, 1.0); hips.tail = (0, 0, 1.1)
spine = eb.new("Spine"); spine.head = (0, 0, 1.1); spine.tail = (0, 0, 1.5); spine.parent = hips
head = eb.new("Head"); head.head = (0, 0, 1.5); head.tail = (0, 0, 1.75); head.parent = spine
arm_r = eb.new("ArmR"); arm_r.head = (0.2, 0, 1.45); arm_r.tail = (0.75, 0, 1.45); arm_r.parent = spine
leg = eb.new("LegL"); leg.head = (0.1, 0, 1.0); leg.tail = (0.1, 0, 0.05); leg.parent = hips
bpy.ops.object.mode_set(mode="POSE")
for b in arm.pose.bones:
    b.rotation_mode = "XYZ"
for f in range(1, 122, 5):
    t = (f - 1) / 30.0
    arm.location = (0.5 * t, 0.2 * t, 0.0)
    arm.rotation_euler = (0.0, 0.0, 0.3 * t)
    arm.keyframe_insert("location", frame=f); arm.keyframe_insert("rotation_euler", frame=f)
    arm.pose.bones["ArmR"].rotation_euler = (0.0, 0.0, 0.8 * math.sin(t))
    arm.pose.bones["LegL"].rotation_euler = (0.6 * math.sin(2 * t), 0.0, 0.0)
    arm.pose.bones["Spine"].rotation_euler = (0.3 * math.sin(t), 0.0, 0.0)
    for n in ("ArmR", "LegL", "Spine"):
        arm.pose.bones[n].keyframe_insert("rotation_euler", frame=f)
bpy.ops.object.mode_set(mode="OBJECT")
sc.frame_start, sc.frame_end = 1, 121
sc.frame_set(1)
bpy.ops.export_scene.fbx(filepath=person, object_types={"ARMATURE"}, add_leaf_bones=False, bake_anim=True,
                         bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 120
e = bpy.data.objects.new("Box_1", None)
sc.collection.objects.link(e)
for f, z in ((4, 0.0), (484, 1.0)):
    e.location = (1.0, 0.0, z); e.keyframe_insert("location", frame=f)
sc.frame_start, sc.frame_end = 4, 484
bpy.ops.export_scene.fbx(filepath=prop, object_types={"EMPTY"}, bake_anim=True, bake_anim_use_all_actions=False,
                         bake_anim_use_nla_strips=False)
"""


def _distances(p):
    return np.linalg.norm(p[:, None] - p[None], axis=-1)


@pytest.mark.skipif(_blender() is None, reason="needs Blender")
def test_fbx_parts_keep_rest_pose_and_props(tmp_path, monkeypatch):
    import retlens.io.fbx as fbx
    from retlens.compare import load_skeleton

    monkeypatch.setattr(fbx, "CACHE_DIR", str(tmp_path / "cache"))
    src_dir = tmp_path / "take"
    src_dir.mkdir()
    person, prop = str(src_dir / "demo_M1.fbx"), str(src_dir / "demo_M1_Prop.fbx")
    (src_dir / "props.yaml").write_text("Box_1: {shape: box, size: [40, 30, 20]}\n", encoding="utf-8")
    script = tmp_path / "make.py"
    script.write_text(MAKE_PERSON, encoding="utf-8")
    subprocess.run([_blender(), "-b", "--factory-startup", "--python-exit-code", "2", "--python", str(script), "--",
                    person, prop], check=True, capture_output=True, timeout=600)
    human = load_skeleton(person)
    assert [o.name for o in human.objects] == ["Box_1"]
    out = str(tmp_path / "out")
    res = hx.save_human(human, out, ["a", "b"], [(1.0, 2.0), (2.0, 3.5)], labels=_labels())
    assert sorted(os.listdir(out)) == ["a.fbx", "a.json", "a.labels.csv", "a_Prop.fbx", "b.fbx", "b.json",
                                       "b.labels.csv", "b_Prop.fbx", "props.yaml"]
    rest = _distances(human.meta["rest_pose"][0])
    for p, t0 in zip(res["pieces"], (1.0, 2.0)):
        m = load_skeleton(os.path.join(out, p["name"] + ".fbx"))
        i0 = int(round(t0 * human.fps))
        assert m.num_frames == p["frames"] and m.joint_names == human.joint_names
        assert np.allclose(m.positions, human.positions[i0:i0 + m.num_frames], atol=1e-4)
        # the file's rest pose, not the pose of some frame of the piece (the bones bend there)
        assert np.allclose(_distances(m.meta["rest_pose"][0]), rest, atol=1e-4)
        assert m.meta["unit_scale"] == human.meta["unit_scale"]  # read at the same size
        box = m.objects[0]
        assert box.name == "Box_1" and "40×30×20" in box.shape  # the props.yaml copied beside it
        assert np.allclose(box.positions, human.objects[0].positions[i0:i0 + m.num_frames], atol=1e-4)
        j = json.load(open(p["info"], encoding="utf-8"))
        assert j["human"]["props_files"] == [p["name"] + "_Prop.fbx"] and j["human"]["format"] == "fbx"
