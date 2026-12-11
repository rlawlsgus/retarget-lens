"""A robot drawn from its MuJoCo model, for RobotBatch (which otherwise takes a yourdfpy URDF).

RobotBatch reads a handful of things from a URDF: the actuated joint names (its cfg columns),
the joints (parent / child link, origin, axis, type), the base link and the visual meshes with
their links. :class:`MjcfDrawing` provides the same from a compiled MjModel, so a robot given
only as an MJCF (or a URDF MuJoCo converted) is drawn from the very model it is retargeted
with:

- every body of the floating base's subtree is a link; a body's pose relative to its parent is
  the joint origin; a hinge with an anchor off the body origin, or a body with several hinges,
  becomes a short chain of virtual links (rotation about the anchor);
- per body, its visual geoms (the ones that collide with nothing, MJCF's usual visual class),
  or its collision geoms when it has no visual one; meshes come from the model's own vertex
  tables, primitives (box, sphere, capsule, cylinder, ellipsoid) are tessellated;
- a joint with a reference angle (MJCF ``ref``, qpos0) turns by q - ref, as in MuJoCo: drawn as
  its own mimic with that offset.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np


class Mesh:
    """Vertices and triangles: all RobotBatch reads from a drawing's meshes (copy, apply_transform, vertices,
    faces), standing in for trimesh.Trimesh. Importing trimesh pulls in scipy and networkx, a few seconds at
    start-up, so the robot the window shows first is built without it."""

    __slots__ = ("vertices", "faces")

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy())

    def apply_transform(self, T) -> "Mesh":
        """In place, as trimesh does (a mirroring transform also flips the triangles' winding)."""
        T = np.asarray(T, dtype=np.float64)
        self.vertices = self.vertices @ T[:3, :3].T + T[:3, 3]
        if np.linalg.det(T[:3, :3]) < 0:
            self.faces = self.faces[:, ::-1].copy()
        return self


@dataclass
class _Mimic:
    joint: str
    multiplier: float = 1.0
    offset: float = 0.0


@dataclass
class _Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray | None
    type: str  # "revolute" / "fixed"
    mimic: object = None


class _Graph:
    def __init__(self, parents: dict):
        self.transforms = type("T", (), {"parents": parents})()


class _Scene:
    def __init__(self, geometry: dict, parents: dict):
        self.geometry = geometry
        self.graph = _Graph(parents)


def _pose(pos, quat) -> np.ndarray:
    from ..rotations import quat_to_matrix

    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(np.asarray(quat, dtype=np.float64))
    T[:3, 3] = pos
    return T


def _translate(p) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = p
    return T


def _geom_mesh(model, g: int):
    """The geom as a Mesh in its own frame, or None (planes, height fields). Mesh geoms come from the model's
    own vertex tables; only primitives need trimesh (imported then)."""
    import mujoco as mj

    t = model.geom_type[g]
    s = model.geom_size[g]
    if t == mj.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[g]
        v0, nv = model.mesh_vertadr[m], model.mesh_vertnum[m]
        f0, nf = model.mesh_faceadr[m], model.mesh_facenum[m]
        return Mesh(model.mesh_vert[v0:v0 + nv].copy(), model.mesh_face[f0:f0 + nf].copy())
    if t not in (mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE,
                 mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_ELLIPSOID):
        return None
    import trimesh

    if t == mj.mjtGeom.mjGEOM_BOX:
        p = trimesh.creation.box(extents=2 * s[:3])
    elif t == mj.mjtGeom.mjGEOM_SPHERE:
        p = trimesh.creation.icosphere(subdivisions=2, radius=float(s[0]))
    elif t == mj.mjtGeom.mjGEOM_CAPSULE:
        p = trimesh.creation.capsule(height=2 * float(s[1]), radius=float(s[0]), count=[12, 12])
    elif t == mj.mjtGeom.mjGEOM_CYLINDER:
        p = trimesh.creation.cylinder(radius=float(s[0]), height=2 * float(s[1]), sections=16)
    else:
        p = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        p.apply_scale(s[:3])
    return Mesh(p.vertices, p.faces)


class MjcfDrawing:
    """yourdfpy-like view of a compiled MjModel (see the module docstring)."""

    def __init__(self, model):
        import mujoco as mj

        def name(kind, i, fallback):
            return mj.mj_id2name(model, kind, i) or fallback

        free = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE]
        root = int(model.jnt_bodyid[free[0]]) if free else 1
        hinges = [j for j in range(model.njnt) if model.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)]
        hinges.sort(key=lambda j: model.jnt_qposadr[j])
        self.actuated_joint_names = [name(mj.mjtObj.mjOBJ_JOINT, j, f"joint{j}") for j in hinges]
        body = {b: name(mj.mjtObj.mjOBJ_BODY, b, f"body{b}") for b in range(model.nbody)}
        self.base_link = body[root]
        children = collections.defaultdict(list)
        for b in range(1, model.nbody):
            children[int(model.body_parentid[b])].append(b)
        self.joint_map: dict = {}
        keep = set()
        stack = [root]
        while stack:
            b = stack.pop()
            keep.add(b)
            stack.extend(children[b])
        for b in sorted(keep - {root}):
            parent = body[int(model.body_parentid[b])]
            T = _pose(model.body_pos[b], model.body_quat[b])
            js = [j for j in range(model.jnt_bodyid.size) if model.jnt_bodyid[j] == b
                  and model.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)]
            if not js:
                self.joint_map[f"{body[b]}__fixed"] = _Joint(f"{body[b]}__fixed", parent, body[b], T, None, "fixed")
                continue
            link, origin = parent, T
            for k, j in enumerate(js):
                jn = name(mj.mjtObj.mjOBJ_JOINT, j, f"joint{j}")
                p = np.asarray(model.jnt_pos[j], dtype=np.float64)
                kind = "revolute" if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE else "prismatic"
                last = k == len(js) - 1
                ref = float(model.qpos0[model.jnt_qposadr[j]])
                mimic = _Mimic(jn, 1.0, -ref) if abs(ref) > 1e-12 else None  # turns by q - ref
                if np.linalg.norm(p) < 1e-9 and last:
                    self.joint_map[jn] = _Joint(jn, link, body[b], origin, np.asarray(model.jnt_axis[j], float), kind, mimic)
                    break
                # rotation about the anchor p (child frame): origin @ T(p) @ R(q) @ T(-p)
                v = f"{body[b]}__{jn}"
                self.joint_map[jn] = _Joint(jn, link, v, origin @ _translate(p), np.asarray(model.jnt_axis[j], float), kind,
                                            mimic)
                link, origin = v, _translate(-p)
                if last:
                    self.joint_map[f"{v}__back"] = _Joint(f"{v}__back", link, body[b], origin, None, "fixed")
        # visual geometry
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in keep]
        visual = {g for g in geoms if not model.geom_contype[g] and not model.geom_conaffinity[g]}
        with_visual = {int(model.geom_bodyid[g]) for g in visual}
        draw = [g for g in geoms if g in visual or int(model.geom_bodyid[g]) not in with_visual]
        geometry, parents, self._T = {}, {}, {}
        for g in draw:
            mesh = _geom_mesh(model, g)
            if mesh is None or not len(mesh.faces):
                continue
            n = f"geom{g}"
            geometry[n] = mesh
            parents[n] = body[int(model.geom_bodyid[g])]
            self._T[n] = _pose(model.geom_pos[g], model.geom_quat[g])
        self.scene = _Scene(geometry, parents)

    def get_transform(self, frame_to: str, frame_from: str) -> np.ndarray:
        """Pose of geometry node `frame_to` in its link `frame_from` (the only use RobotBatch has)."""
        return self._T[frame_to]


DRAWING_VERSION = 1  # bump when what a drawing holds (or how it is made) changes: older saved drawings are not used


class Drawing:
    """A robot drawing as plain data: what RobotBatch reads from a yourdfpy URDF or an MjcfDrawing (actuated joint
    names, base link, joints, meshes with their links and poses). save_drawing / load_drawing keep it in an .npz,
    so the window draws a robot it has drawn before without yourdfpy and trimesh (seconds at start-up)."""

    def __init__(self, actuated_joint_names, base_link, joint_map, geometry, parents, transforms):
        self.actuated_joint_names = list(actuated_joint_names)
        self.base_link = base_link
        self.joint_map = dict(joint_map)
        self.scene = _Scene(dict(geometry), dict(parents))
        self._T = dict(transforms)

    def get_transform(self, frame_to: str, frame_from: str) -> np.ndarray:
        return self._T[frame_to]


def freeze(urdf) -> Drawing:
    """The Drawing of a yourdfpy URDF (or MjcfDrawing): the same joints, meshes and poses, as plain data."""
    parents_all = urdf.scene.graph.transforms.parents
    joints = {}
    for key, j in urdf.joint_map.items():
        m = getattr(j, "mimic", None)
        joints[key] = _Joint(j.name, j.parent, j.child, None if j.origin is None else np.asarray(j.origin, np.float64),
                             None if j.axis is None else np.asarray(j.axis, np.float64), j.type,
                             None if m is None else _Mimic(m.joint, m.multiplier, m.offset))
    geometry, parents, transforms = {}, {}, {}
    for name, mesh in urdf.scene.geometry.items():
        link = parents_all.get(name)
        if link is None:
            continue
        geometry[name] = Mesh(mesh.vertices, mesh.faces)
        parents[name] = link
        transforms[name] = np.asarray(urdf.get_transform(name, link), np.float64)
    return Drawing(urdf.actuated_joint_names, urdf.base_link, joints, geometry, parents, transforms)


def save_drawing(d: Drawing, path: str, key: str = "") -> None:
    """d as an .npz (written beside, then moved into place: a half-written file is never read)."""
    import json
    import os

    names = list(d.scene.geometry)
    meta = {"version": DRAWING_VERSION, "key": key, "actuated": d.actuated_joint_names, "base": d.base_link,
            "joints": [{"key": k, "name": j.name, "parent": j.parent, "child": j.child, "type": j.type,
                        "origin": None if j.origin is None else np.asarray(j.origin).tolist(),
                        "axis": None if j.axis is None else np.asarray(j.axis).tolist(),
                        "mimic": None if j.mimic is None else [j.mimic.joint, j.mimic.multiplier, j.mimic.offset]}
                       for k, j in d.joint_map.items()],
            "geoms": [{"name": n, "parent": d.scene.graph.transforms.parents[n]} for n in names]}
    arrays = {"meta": np.array(json.dumps(meta))}
    for i, n in enumerate(names):
        m = d.scene.geometry[n]
        arrays[f"v{i}"], arrays[f"f{i}"], arrays[f"T{i}"] = m.vertices, m.faces, d._T[n]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_drawing(path: str, key: str = "") -> Drawing | None:
    """The Drawing save_drawing wrote, or None when it was written by another version or for another key."""
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != DRAWING_VERSION or meta.get("key") != key:
            return None
        joints = {}
        for j in meta["joints"]:
            mm = j["mimic"]
            joints[j["key"]] = _Joint(j["name"], j["parent"], j["child"],
                                      None if j["origin"] is None else np.asarray(j["origin"], np.float64),
                                      None if j["axis"] is None else np.asarray(j["axis"], np.float64), j["type"],
                                      None if mm is None else _Mimic(*mm))
        geometry, parents, transforms = {}, {}, {}
        for i, g in enumerate(meta["geoms"]):
            geometry[g["name"]] = Mesh(z[f"v{i}"], z[f"f{i}"])
            parents[g["name"]] = g["parent"]
            transforms[g["name"]] = np.asarray(z[f"T{i}"], np.float64)
    return Drawing(meta["actuated"], meta["base"], joints, geometry, parents, transforms)
