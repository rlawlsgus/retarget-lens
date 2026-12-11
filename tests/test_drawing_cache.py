"""The robot the window draws, without trimesh at start-up: a URDF's drawing is kept in the drawing cache
(retlens.app.scene.load_robot_urdf), an MJCF's meshes are plain vertex tables (retlens.app.mjcf_draw.Mesh).
Both must give RobotBatch exactly what the URDF itself gives."""

import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retlens.app import mjcf_draw  # noqa: E402
from retlens.app import scene as scmod  # noqa: E402
from retlens.app.robots import RobotBatch  # noqa: E402

needs_g1 = pytest.mark.skipif(not os.path.isfile(scmod.DEFAULT_URDF), reason="needs the GMR G1 assets")


def _same(a: RobotBatch, b: RobotBatch) -> None:
    assert a.joint_names == b.joint_names and a.links == b.links and a.part_names == b.part_names
    assert len(a.meshes) == len(b.meshes)
    for (la, va, fa), (lb, vb, fb) in zip(a.meshes, b.meshes):
        assert la == lb
        np.testing.assert_array_equal(fa, fb)
        np.testing.assert_allclose(va, vb, atol=1e-6)
    q = np.random.default_rng(0).uniform(-0.6, 0.6, (3, len(a.joint_names)))
    root = np.repeat(np.eye(4)[None], 3, axis=0)
    np.testing.assert_allclose(a.forward(root, q), b.forward(root, q), atol=1e-12)


@needs_g1
def test_cached_g1_drawing_is_the_urdf(tmp_path, monkeypatch):
    """The first start reads the URDF and keeps its drawing; the next one reads only the cache. Both draw the
    robot as yourdfpy's own URDF does; another grid, or a changed file, is drawn from the URDF again."""
    import yourdfpy

    monkeypatch.setattr(scmod, "DRAWING_CACHE", str(tmp_path / "cache"))
    logs = []
    urdf = yourdfpy.URDF.load(scmod.DEFAULT_URDF, build_scene_graph=True, load_meshes=True,
                              build_collision_scene_graph=False, load_collision_meshes=False)
    direct = RobotBatch(None, scmod._simplified(urdf, 0.02, lambda *_: None))  # what the window drew so far
    first = scmod.load_robot_urdf(scmod.DEFAULT_URDF, 0.02, log=logs.append)
    assert isinstance(first, mjcf_draw.Drawing) and not any("cache:" in m for m in logs)
    assert len(os.listdir(tmp_path / "cache")) == 1
    second = scmod.load_robot_urdf(scmod.DEFAULT_URDF, 0.02, log=logs.append)
    assert any("drawing cache" in m for m in logs)
    _same(direct, RobotBatch(None, first))
    _same(direct, RobotBatch(None, second))
    assert scmod.drawing_cache_key(scmod.DEFAULT_URDF, 0.02) != scmod.drawing_cache_key(scmod.DEFAULT_URDF, 0.004)
    copy = tmp_path / "robot" / os.path.basename(scmod.DEFAULT_URDF)  # same text, its meshes not beside it
    os.makedirs(copy.parent)
    shutil.copy(scmod.DEFAULT_URDF, copy)
    assert scmod.drawing_cache_key(str(copy), 0.02) != scmod.drawing_cache_key(scmod.DEFAULT_URDF, 0.02)


def test_unreadable_drawing_cache_is_read_again(tmp_path, monkeypatch):
    """A cache file of another version, for another key, or broken is not used (the URDF is read instead)."""
    d = mjcf_draw.Drawing(["j"], "base", {"j": mjcf_draw._Joint("j", "base", "arm", np.eye(4), np.array([0, 0, 1.0]),
                                                                "revolute", mjcf_draw._Mimic("k", None, 0.1))},
                          {"g": mjcf_draw.Mesh(np.eye(3), [[0, 1, 2]])}, {"g": "arm"}, {"g": np.eye(4)})
    p = str(tmp_path / "d.npz")
    mjcf_draw.save_drawing(d, p, "key1")
    back = mjcf_draw.load_drawing(p, "key1")
    assert back.actuated_joint_names == ["j"] and back.base_link == "base"
    j = back.joint_map["j"]
    assert (j.parent, j.child, j.type, j.mimic.joint, j.mimic.multiplier, j.mimic.offset) == \
        ("base", "arm", "revolute", "k", None, 0.1)
    np.testing.assert_array_equal(back.scene.geometry["g"].faces, [[0, 1, 2]])
    assert back.scene.graph.transforms.parents == {"g": "arm"}
    assert mjcf_draw.load_drawing(p, "key2") is None
    monkeypatch.setattr(mjcf_draw, "DRAWING_VERSION", mjcf_draw.DRAWING_VERSION + 1)
    assert mjcf_draw.load_drawing(p, "key1") is None


def test_mesh_moves_as_trimesh_does():
    """Mesh.apply_transform is trimesh's: rotate + move, and a mirror flips the triangles' winding."""
    trimesh = pytest.importorskip("trimesh")
    box = trimesh.creation.box(extents=[1, 2, 3])
    for T in (np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1.0]]), np.diag([-1.0, 1, 1, 1])):
        a = box.copy().apply_transform(T)
        b = mjcf_draw.Mesh(box.vertices, box.faces).apply_transform(T)
        np.testing.assert_allclose(b.vertices, a.vertices, atol=1e-12)
        np.testing.assert_array_equal(b.faces, a.faces)


def test_mjcf_drawing_needs_no_trimesh_for_meshes():
    """An MJCF robot whose geoms are meshes is drawn from the model's vertex tables (primitives use trimesh)."""
    mj = pytest.importorskip("mujoco")
    xml = """<mujoco><asset><mesh name="m" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset><worldbody>
      <body name="base"><freejoint/><geom type="mesh" mesh="m" contype="0" conaffinity="0"/>
        <body name="arm" pos="0 0 1"><joint name="j" axis="0 0 1"/><geom type="box" size=".1 .2 .3"/></body>
      </body></worldbody></mujoco>"""
    d = mjcf_draw.MjcfDrawing(mj.MjModel.from_xml_string(xml))
    meshes = list(d.scene.geometry.values())
    assert all(isinstance(m, mjcf_draw.Mesh) for m in meshes) and len(meshes) == 2
    assert sorted(len(m.faces) for m in meshes) == [4, 12]  # the tetrahedron, the box
