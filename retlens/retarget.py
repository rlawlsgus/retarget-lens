"""Human mocap -> humanoid robot retargeting with GMR (General Motion Retargeting).

GMR (MIT, github.com/YanjieZe/GMR) solves per-frame differential IK with mink
on a MuJoCo robot model. Its solver and G1 configs are vendored in retlens/gmr
(without GMR's torch-importing package); the robot meshes come from
retlens.paths.robot_assets_dir() (``scripts/install_gmr.ps1`` puts them next to
the repository). mink, mujoco and scipy are imported inside functions, so
``retlens`` itself still imports without them (e.g. from Isaac Sim's Python).

Source formats:
  ``lafan1`` / ``nokov``  GMR's BVH frame convention (read with retlens.io.bvh) and IK configs.
  ``tpose``   Any BVH whose reference pose is a T-pose: CMU (cgspeed conversion,
              frame 0) and the usual Vicon / OptiTrack / Xsens / Rokoko exports
              (rest pose). GMR ships no config for these skeletons, so one is
              derived per clip: GMR's LAFAN1 task list and weights for the
              robot, with rotation offsets, per-body scales and ground height
              computed from the T-pose and the robot model.
  ``fbx``     FBX skeleton animation (read with Blender, retlens.io.fbx) with
              the same derived config: the armature's rest pose, or frame 0 when
              that is the inserted T-pose of a cgspeed CMU conversion.
  ``smplx``   AMASS SMPL / SMPL-X npz with the same derived config as ``tpose``
              (the body model's zero pose is a T-pose), so BVH and SMPL-X
              retargets of one clip are comparable. Needs the licence-gated
              body model files.
  ``smplx-gmr``  AMASS SMPL-X through GMR's own loader and smplx_to_<robot> config
              (it matches the robot toe link to the SMPL-X toe joint; on AMASS CMU
              the feet end up pitched 3-5 cm into the floor).

GMR's robot configuration is MuJoCo qpos: root xyz, root quaternion **wxyz**,
then joints in MJCF order. Only GMR's pkl files store the root as xyzw.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import pickle
import re
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import robot_profile
from .motion import RobotMotion
from .robot_profile import HUMAN_SIDE, SIDES, RobotError, sole_world
from .rotations import matrix_to_quat, quat_normalize, quat_to_matrix

# GMR's own tuned configs (formats lafan1 / nokov / smplx-gmr) exist for the built-in G1 only;
# every other robot goes through the configs derived from its model (robot_profile).
FIXED_CONFIG_FORMATS = ("lafan1", "nokov", "smplx-gmr")

# Human bodies of GMR's LAFAN1 configs. The T-pose path fills the same names.
TPOSE_BODIES = (
    "Hips", "Spine2",
    "LeftUpLeg", "LeftLeg", "LeftFootMod", "RightUpLeg", "RightLeg", "RightFootMod",
    "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand",
)

# Joint names of common BVH / FBX exporters (MotionBuilder / CMU cgspeed / Mixamo,
# Xsens MVN, OptiTrack Motive, Daz / Poser, 3ds Max Biped) and of SMPL / SMPL-X for each
# body. Right side is derived from the left. A namespace ("mixamorig:") or a prefix that
# every joint shares ("Skeleton1_", Biped's "Bip001 ") is ignored.
_LEFT_ALIASES = {
    "UpLeg": ("LeftUpLeg", "LeftUpperLeg", "LeftThigh", "LThigh", "lThigh", "left_hip", "L Thigh"),
    "Leg": ("LeftLeg", "LeftLowerLeg", "LeftShin", "LShin", "lShin", "left_knee", "L Calf"),
    "Foot": ("LeftFoot", "LFoot", "lFoot", "left_ankle", "L Foot"),
    "Arm": ("LeftArm", "LeftUpperArm", "LUArm", "lShldr", "left_shoulder", "L UpperArm"),
    "ForeArm": ("LeftForeArm", "LeftLowerArm", "LFArm", "lForeArm", "left_elbow", "L Forearm"),
    "Hand": ("LeftHand", "LHand", "lHand", "left_wrist", "L Hand"),
}


def _right_alias(name: str) -> str:
    if name.startswith("Left"):
        return "Right" + name[4:]
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("l"):
        return "r" + name[1:]  # Daz: lThigh -> rThigh
    return "R" + name[1:]  # OptiTrack: LThigh -> RThigh, Biped: L Thigh -> R Thigh


def _strip_common_prefix(names: list[str]) -> list[str]:
    """Drop a namespace ("mixamorig:Hips") or a prefix every joint shares ("Skeleton1_Hips", Biped's
    "Bip001 Pelvis"), also one inside the other ("take:Bip001 Pelvis"). A joint named the prefix itself
    (Biped's centre-of-mass bone "Bip001") keeps its name."""
    names = list(names)
    for _ in range(3):
        for sep in (":", "_", " "):
            heads = {n.split(sep, 1)[0] for n in names}
            if len(heads) == 1 and any(sep in n for n in names):
                names = [n.split(sep, 1)[1] if sep in n else n for n in names]
                break
        else:
            break
    return names
_HIPS_ALIASES = ("Hips", "Hip", "Pelvis", "hip", "pelvis")

# The robot's T-pose is built from its parts (robot_profile), matched to the human's reference
# frame: first one joint at a time, parents first (the hip / shoulder abduction joint points the
# thigh / upper arm, the knee / elbow the shank / forearm; segments run between joint centres);
# then each limb is refined with its swing joints together. Twist joints (hip / shoulder yaw)
# stay out: matching a few degrees of kink in the reference skeleton with them gave 75 deg
# twists that then skewed every frame. The feet are levelled with the ankle joints.
# Each elbow is then turned to bend in the human's plane: the shoulder's twist joint puts the
# robot's bend axis (the elbow axis, in its flexing sense) on the human's. A straight arm in the
# reference pose shows no twist, so the human axis comes from the clip's own bends
# (_human_bend_axes); left at 0, CMU BVH elbows bent in a plane 38 deg off the human's and the
# hands went through the hips (retarget_quality found it). Knees are left out: their axes
# already matched in the reference (CMU BVH, 0.2 deg), and twisting the hips for SMPL-X pinned
# the ankle roll without bending the knees any truer.
TPOSE_SEGMENTS = (("UpLeg", "Leg"), ("Leg", "Foot"), ("Arm", "ForeArm"), ("ForeArm", "Hand"))
BEND_AXIS_MIN_DEG = 20.0  # frames bent at least this much show the bend axis
BEND_AXIS_MIN_FRAMES = 10
BEND_AXIS_CONSISTENCY = 0.7  # mean resultant length of the per-frame axes: lower = no steady hinge

# Human body whose position is the robot's joint centre (robot_profile: where the joint axes
# meet), where the IK body's origin need not be (G1 hip_yaw_link is mid-thigh,
# shoulder_yaw_link mid-upper-arm): the difference becomes GMR's per-body position offset.
CENTRE_OF = {"UpLeg": ("leg", "proximal"), "Leg": ("leg", "bend"), "FootMod": ("leg", "distal"),
             "Arm": ("arm", "proximal"), "ForeArm": ("arm", "bend"), "Hand": ("arm", "distal")}

# Segment-wise rescale of the human (derive_tpose_config): body -> the body its segment starts
# from, parents first. The hips and shoulders hang from the pelvis: their place is the robot's
# own (its offset from the root turned with the human pelvis / chest, the girdle), the limbs'
# segments keep the human's direction at the robot's length.
SEGMENT_PARENT = {
    **{f"{S}{b}": f"{S}{p}" if p != "Hips" else "Hips" for S in ("Left", "Right")
       for b, p in (("UpLeg", "Hips"), ("Leg", "UpLeg"), ("FootMod", "Leg"),
                    ("Arm", "Hips"), ("ForeArm", "Arm"), ("Hand", "ForeArm"))},
    "Spine2": "Hips",
}


def rescale_frame(fr: dict, ratios: dict, girdle: dict | None = None) -> dict:
    """One GMR human frame resized to the robot (SEGMENT_PARENT, parents first): a body in
    ``girdle`` {body: (human body whose rotation carries it, offset in that body's frame)} goes
    to the root + that offset turned with the body; any other moves to its parent's new
    position + ratio x (its position - its parent's) (ratio 1 when it has none). Rotations
    stay; the input is not changed. GMR then scales only the root's path."""
    out = dict(fr)
    new = {"Hips": np.asarray(fr["Hips"][0], dtype=np.float64)}
    for b, parent in SEGMENT_PARENT.items():
        if b not in fr or parent not in new:
            continue
        g = (girdle or {}).get(b)
        if g is not None and g[0] in fr:
            p = new["Hips"] + quat_to_matrix(np.asarray(fr[g[0]][1], dtype=np.float64)) @ np.asarray(g[1], dtype=np.float64)
        else:
            p = new[parent] + ratios.get(b, 1.0) * (np.asarray(fr[b][0], dtype=np.float64)
                                                    - np.asarray(fr[parent][0], dtype=np.float64))
        new[b] = p
        out[b] = [p, fr[b][1]]
    return out


def profile(robot: str) -> robot_profile.RobotProfile:
    """The robot (registry key or model path) with its parts."""
    return robot_profile.load(robot)


def limb_segments(prof: robot_profile.RobotProfile):
    """(name, robot (from point, to point), human (from body, to body)) of each limb segment:
    thigh, shank, upper arm, forearm per side; robot points are robot_profile.Point."""
    out = []
    p = prof.parts
    for side in SIDES:
        S = HUMAN_SIDE[side]
        for kind, limb, (h0, h1, h2) in (("leg", p.legs[side], ("UpLeg", "Leg", "Foot")),
                                         ("arm", p.arms[side], ("Arm", "ForeArm", "Hand"))):
            c = limb.centres
            out.append((f"{side} {kind} upper", (c["proximal"], c["bend"]), (f"{S}{h0}", f"{S}{h1}")))
            out.append((f"{side} {kind} lower", (c["bend"], c["distal"]), (f"{S}{h1}", f"{S}{h2}")))
    return out


_QUIET_LOCK = threading.Lock()
_quiet_depth = 0
_quiet_saved = None


@contextlib.contextmanager
def _quiet():
    """GMR prints model tables and banners on import / construction; keep stdout clean. sys.stdout is the
    process's, so retargets on several threads share one redirect: the first in replaces it, the last out puts
    it back (with contextlib.redirect_stdout on each, overlapping ones left it on a buffer for good and every
    later print was lost). Prints of other threads meanwhile are dropped too, so it is kept short."""
    global _quiet_depth, _quiet_saved
    with _QUIET_LOCK:
        if _quiet_depth == 0:
            _quiet_saved = sys.stdout
            sys.stdout = io.StringIO()
        _quiet_depth += 1
    try:
        yield
    finally:
        with _QUIET_LOCK:
            _quiet_depth -= 1
            if _quiet_depth == 0:
                sys.stdout, _quiet_saved = _quiet_saved, None


def _gmr():
    """GMR's IK solver and config tables, vendored in retlens.gmr (no torch); needs mink and mujoco."""
    try:
        with _quiet():
            from . import gmr
    except ImportError as e:
        raise ImportError(f"retargeting needs mink and mujoco ({e})") from e
    return gmr


def unavailable(robot: str = "unitree_g1") -> str | None:
    """Why retargeting cannot run here (mink / mujoco missing, no robot model, a model whose
    legs / arms cannot be found), or None."""
    import importlib.util

    missing = [m for m in ("mink", "mujoco", "scipy") if importlib.util.find_spec(m) is None]
    if missing:
        return f"retargeting needs {', '.join(missing)}"
    try:
        profile(robot).parts
    except RobotError as e:
        return str(e)
    except Exception as e:  # a model MuJoCo cannot compile
        return f"robot model {robot}: {type(e).__name__}: {e}"
    return None


def gmr_version() -> str:
    """'gmr@<commit>' of the vendored GMR code (retlens/gmr)."""
    from .gmr import GMR_COMMIT

    return "gmr@" + GMR_COMMIT[:12]


def robot_model(robot: str):
    """The robot's kinematic MuJoCo model (shared: make your own MjData; copy it to change it)."""
    return profile(robot).model()


def robot_joint_names(model) -> list[str]:
    """Names of the non-free joints in qpos order (= GMR dof_pos columns)."""
    import mujoco as mj

    joints = [j for j in range(model.njnt) if model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE]
    joints.sort(key=lambda j: model.jnt_qposadr[j])
    return [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in joints]


# --------------------------------------------------------------------------- output
def qpos_to_motion(qpos, joint_names, fps: float, name: str, source: str = "", meta=None) -> RobotMotion:
    """GMR/MuJoCo qpos rows (root xyz, root quat wxyz, joints) -> RobotMotion."""
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != 7 + len(joint_names):
        raise ValueError(f"qpos shape {qpos.shape} does not match 7 + {len(joint_names)} joints")
    return RobotMotion(
        name=name,
        joint_names=list(joint_names),
        root_pos=qpos[:, :3].copy(),
        root_quat=quat_normalize(qpos[:, 3:7]),
        dof_pos=qpos[:, 7:].copy(),
        fps=float(fps),
        source=source,
        meta=dict(meta or {}),
    )


def save_gmr_pkl(motion: RobotMotion, path: str) -> None:
    """GMR's pkl layout (read by TWIST / GMT); root_rot is xyzw there."""
    with open(path, "wb") as f:
        pickle.dump({
            "fps": motion.fps,
            "root_pos": motion.root_pos,
            "root_rot": motion.root_quat[:, [1, 2, 3, 0]],
            "dof_pos": motion.dof_pos,
            "local_body_pos": None,
            "link_body_list": None,
        }, f)


# --------------------------------------------------------------------------- human input
@dataclass
class HumanClip:
    """Per-frame GMR human data: body name -> [position (3,), quaternion wxyz (4,)]."""

    frames: list
    fps: float
    fmt: str
    height_m: float | None = None
    info: dict = field(default_factory=dict)


def bvh_joint_names(path: str) -> list[str]:
    """The ROOT / JOINT names of a BVH, read as retlens.io.bvh reads them (names may hold spaces, a BOM is fine)."""
    from .io.bvh import _tokens

    head = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            if re.match(r"\s*MOTION\b", line, re.IGNORECASE):
                break
            head.append(line)
    tok = _tokens("".join(head))
    return [tok[i + 1] for i in range(len(tok) - 1) if tok[i].upper() in ("ROOT", "JOINT")]


def detect_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as d:
            keys = set(d.files)
        if "pose_body" in keys:
            return "smplx"
        raise ValueError(f"{path}: not an AMASS SMPL-X npz (no 'pose_body'; keys {sorted(keys)[:8]})")
    if ext == ".fbx":
        return "fbx"
    if ext != ".bvh":
        raise ValueError(f"unsupported input {path!r} (expected .bvh, .fbx or AMASS SMPL-X .npz)")
    names = set(bvh_joint_names(path))
    if {"LeftToe", "Spine2", "LeftUpLeg"} <= names and "LeftToeBase" not in names:
        return "lafan1"
    return "tpose"


def _resolve_bvh_bodies(names: list[str], parents: np.ndarray) -> dict[str, int]:
    """Our joint index for each body the T-pose config needs (+ the two feet)."""
    names = _strip_common_prefix(names)
    lookup = {n: i for i, n in enumerate(names)}
    idx = {}
    hips = next((lookup[a] for a in _HIPS_ALIASES if a in lookup), None)
    if hips is None:
        roots = [i for i, p in enumerate(parents) if p < 0]
        hips = roots[0]
    idx["Hips"] = hips
    for part, aliases in _LEFT_ALIASES.items():
        for side in ("Left", "Right"):
            cands = list(aliases) if side == "Left" else [_right_alias(a) for a in aliases]
            j = next((lookup[c] for c in cands if c in lookup), None)
            if j is None:
                raise ValueError(f"skeleton has no {side} {part} joint (tried {cands}); use --format or add an alias")
            idx[f"{side}{part}"] = j
    idx["Spine2"] = _arm_chest(names, parents, idx["LeftArm"])
    return idx


def _arm_chest(names: list[str], parents, arm: int) -> int:
    """The chest: the spine joint an upper arm hangs from, up past clavicle / shoulder / collar joints and a
    neck they hang from (3ds Max Biped's classic layout puts the clavicles under 'Bip001 Neck')."""
    p = int(parents[arm])
    while parents[p] >= 0 and any(k in names[p].lower() for k in ("shoulder", "clavicle", "collar", "neck")):
        p = int(parents[p])
    return p


def _resample(P: np.ndarray, R: np.ndarray, fps_in: float, fps_out: float | None):
    """Positions (T, J, 3) linearly, frames (T, J, 3, 3) by slerp."""
    T = len(P)
    if not fps_out or T < 2:
        return P, R, fps_in
    if abs(fps_in - fps_out) < 1e-3 * fps_in:  # same rate; BVH frame times are rounded (.0333333)
        return P, R, float(fps_out)
    ratio = fps_in / fps_out
    if ratio > 1 and abs(ratio - round(ratio)) < 1e-3:
        k = int(round(ratio))
        return P[::k], R[::k], float(fps_out)  # 120.0005 fps (rounded frame time) / 4 -> 30
    from scipy.spatial.transform import Rotation, Slerp

    t_in = np.arange(T) / fps_in
    t_out = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / fps_out)
    P_out = np.empty((len(t_out),) + P.shape[1:])
    R_out = np.empty((len(t_out),) + R.shape[1:])
    for j in range(P.shape[1]):
        for c in range(3):
            P_out[:, j, c] = np.interp(t_out, t_in, P[:, j, c])
        R_out[:, j] = Slerp(t_in, Rotation.from_matrix(R[:, j]))(t_out).as_matrix()
    return P_out, R_out, fps_out


def load_bvh_tpose(path: str, up_axis: str = "y", ref: str | int = "auto", fps: float | None = 30.0) -> HumanClip:
    """BVH -> GMR human frames for the T-pose config, plus the reference pose.

    ref: "auto" (CMU cgspeed files: their inserted frame-0 T-pose, which is then
    dropped from the motion; anything else: the rest pose), "rest", or a frame
    index of the clip that shows a T-pose.
    """
    from .io.bvh import bvh_rest_pose, load_bvh

    m = load_bvh(path, up_axis=up_axis, with_rotations=True, drop_tpose=False)
    idx = _resolve_bvh_bodies(m.joint_names, m.parents)
    P, R = m.positions, m.rotations
    cgspeed = m.meta["cgspeed_tpose_frame0"]
    dropped = 0
    if ref == "auto":
        ref = 0 if cgspeed else "rest"
        dropped = 1 if cgspeed else 0
    if ref == "rest":
        _, ref_P, ref_R = bvh_rest_pose(path, up_axis=up_axis, scale=m.meta["unit_scale"])
    else:
        k = int(ref)
        ref_P, ref_R = P[k], R[k]
    end = m.joint_names.index("Head_end") if "Head_end" in m.joint_names else None
    height = None
    if end is not None:
        height = float(ref_P[end, 2] - min(ref_P[idx["LeftFoot"], 2], ref_P[idx["RightFoot"], 2]))
    info = {
        "reference": "rest pose" if ref == "rest" else f"frame {ref}",
        "dropped_leading_frames": dropped,
        "source_fps_note": m.meta.get("fps_note") or None,
        "unit_scale": m.meta["unit_scale"],
    }
    return _tpose_clip(m.joint_names, idx, P[dropped:], R[dropped:], m.fps, fps, ref_P, ref_R, "tpose", height, info)


def load_fbx_tpose(path: str, ref: str | int = "auto", fps: float | None = 30.0, take: str | None = None) -> HumanClip:
    """FBX -> GMR human frames for the T-pose config, plus the reference pose.

    ref: "auto" (frame 0 when it is the rest pose and the motion starts after it,
    as in cgspeed CMU conversions; it is then dropped; otherwise the armature's
    rest pose), "rest", or a frame index of the clip that shows a T-pose.
    """
    from .io.fbx import load_fbx

    m = load_fbx(path, with_rotations=True, drop_tpose=False, take=take)
    if len(m.joint_names) < 8:  # a prop's segment bones, not a person
        raise ValueError(f"{os.path.basename(path)}: 관절이 {len(m.joint_names)}개뿐이라 사람 골격으로 리타게팅할 수 없습니다. "
                         "물체만 든 FBX면 같은 촬영의 사람 모션 FBX를 여세요. 이름이 규칙에 맞으면 함께 그립니다"
                         "(사용 설명서 '따로 받은 물체 FBX')")
    try:
        idx = _resolve_bvh_bodies(m.joint_names, m.parents)
    except ValueError as e:
        from .props import is_prop_folder, prop_head

        stem = os.path.splitext(os.path.basename(path))[0]
        if prop_head(stem) is None and not is_prop_folder(os.path.dirname(os.path.abspath(path))):
            raise
        raise ValueError(f"{os.path.basename(path)}: 사람 골격이 아닙니다({e}). 물체만 든 FBX면 같은 촬영의 사람 모션 FBX를 "
                         "여세요. 이름이 규칙에 맞으면 함께 그립니다(사용 설명서 '따로 받은 물체 FBX')") from e
    P, R = m.positions, m.rotations
    tpose0 = m.meta["tpose_frame0"]
    dropped = 0
    if ref == "auto":
        ref = 0 if tpose0 else "rest"
        dropped = 1 if tpose0 else 0
    ref_P, ref_R = m.meta["rest_pose"] if ref == "rest" else (P[int(ref)], R[int(ref)])
    info = {
        "reference": "rest pose" if ref == "rest" else f"frame {ref}",
        "dropped_leading_frames": dropped,
        "source_fps_note": m.meta.get("fps_note") or None,
        "unit_scale": m.meta["unit_scale"],
        "fbx_take": m.meta["take"],
        "fbx_reader": m.meta["reader"],
    }
    return _tpose_clip(m.joint_names, idx, P[dropped:], R[dropped:], m.fps, fps, ref_P, ref_R, "fbx", None, info)


def _tpose_clip(names, idx, P, R, fps_in, fps, ref_P, ref_R, fmt, height, info) -> HumanClip:
    """GMR human frames (TPOSE_BODIES) from world joint positions / frames + the reference pose."""
    P, R, fps_out = _resample(P, R, fps_in, fps)
    Q = matrix_to_quat(R)

    def body(name: str) -> str:  # FootMod -> Foot joint (in a T-pose skeleton the foot frame is usable as is)
        return name.replace("FootMod", "Foot")

    frames = [{b: [P[t, idx[body(b)]], Q[t, idx[body(b)]]] for b in TPOSE_BODIES} for t in range(len(P))]
    return HumanClip(
        frames=frames, fps=fps_out, fmt=fmt, height_m=height,
        info={
            **info,
            "source_fps": fps_in,
            "joint_map": {b: names[i] for b, i in idx.items()},
            "_ref_pose": {b: (ref_P[i], ref_R[i]) for b, i in idx.items()},
            "_hips_z": P[:, idx["Hips"], 2],
            "_feet": P[:, [idx["LeftFoot"], idx["RightFoot"]]],
        },
    )


def load_smplx_tpose(path: str, model_dir: str | None, fps: float | None = 30.0) -> HumanClip:
    """AMASS SMPL / SMPL-X npz -> GMR human frames for the T-pose config.

    The body model's zero pose is a T-pose, so the same per-clip derivation as for
    T-pose BVH applies (rotation offsets, scales, ground from that pose and the
    robot), which keeps BVH and SMPL-X retargets of a clip directly comparable.
    Joint positions and frames come from retlens.io.smpl (numpy FK of the body
    model; hands, face and the toe joints are not used).
    """
    from .io.smpl import load_amass_npz

    model_dir = model_dir or os.environ.get("SMPL_MODEL_DIR")
    if not model_dir:
        raise FileNotFoundError("SMPL-X retargeting needs the body model: pass --smpl-model-dir or set SMPL_MODEL_DIR")
    m = load_amass_npz(path, model_dir=model_dir, body_only=True, with_rotations=True)
    if m.fps <= 0:
        raise ValueError(f"{path}: no mocap frame rate in the file")
    idx = _resolve_bvh_bodies(m.joint_names, m.parents)
    ref_P, ref_R = m.meta["rest_pose"]
    info = {"reference": f"{m.meta['model_type']} zero pose ({m.meta['gender']})", "dropped_leading_frames": 0}
    return _tpose_clip(m.joint_names, idx, m.positions, m.rotations, m.fps, fps, ref_P, ref_R, "smplx", None, info)


def gmr_bvh_frames(path: str, fmt: str) -> tuple[list[dict], float, float]:
    """LAFAN1 / Nokov BVH as GMR's own loader returns it (utils/lafan1.load_bvh_file):
    {joint: [position (m, Z-up), world orientation wxyz]} per frame with the joint's axes as in
    the file, plus <Side>FootMod (the foot's position with the toe's orientation), the fixed
    human height 1.75 m and the file's frame rate. Read with retlens.io.bvh, which uses the
    same frame convention, instead of the LAFAN1 reader GMR bundles."""
    from .io.bvh import load_bvh

    toe = {"lafan1": "Toe", "nokov": "ToeBase"}.get(fmt)
    if toe is None:
        raise ValueError(f"Invalid format: {fmt}")
    m = load_bvh(path, scale=0.01, include_end_sites=False, with_rotations=True, drop_tpose=False)  # cm -> m like GMR
    q = matrix_to_quat(m.rotations)  # (T, J, 4) wxyz
    names = m.joint_names
    frames = []
    for f in range(m.num_frames):
        result = {n: [m.positions[f, j], q[f, j]] for j, n in enumerate(names)}
        for s in ("Left", "Right"):
            result[f"{s}FootMod"] = [result[f"{s}Foot"][0], result[f"{s}{toe}"][1]]
        frames.append(result)
    return frames, 1.75, float(m.meta["file_fps"])


def _upsample_frames(frames: list[dict], src_fps: float, fps: float) -> list[dict]:
    """GMR human frames at a higher rate: between two source frames positions linearly, orientations by slerp
    (picking the nearest frame held each target for several frames: stair-stepped motion)."""
    from scipy.spatial.transform import Rotation, Slerp

    N = len(frames)
    r = fps / src_fps
    step = 1.0 / round(r) if abs(r - round(r)) < 1e-3 else 1.0 / r  # 30.0003 fps (rounded frame time) x 2 -> 60
    t = np.minimum(np.arange(int(np.floor((N - 1) / step + 1e-3)) + 1) * step, N - 1)  # in source frames
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, N - 1)
    w = (t - i0)[:, None]
    out = [{} for _ in t]
    for k in frames[0]:
        P = np.array([fr[k][0] for fr in frames], dtype=np.float64)
        Q = np.array([fr[k][1] for fr in frames], dtype=np.float64)  # wxyz
        p = (1.0 - w) * P[i0] + w * P[i1]
        q = Slerp(np.arange(N), Rotation.from_quat(Q[:, [1, 2, 3, 0]]))(t).as_quat()[:, [3, 0, 1, 2]]
        for j, fr in enumerate(out):
            fr[k] = [p[j], q[j]]
    return out


def load_bvh_gmr(path: str, fmt: str, fps: float | None = 30.0) -> HumanClip:
    """LAFAN1 / Nokov BVH in GMR's convention (gmr_bvh_frames): to a lower rate by the nearest frame (GMR's way),
    to a higher one interpolated (_upsample_frames)."""
    frames, height, src_fps = gmr_bvh_frames(path, fmt)
    if fps and fps > src_fps * (1 + 1e-3) and len(frames) > 1:
        frames = _upsample_frames(frames, src_fps, fps)
    elif fps and abs(fps - src_fps) > 1e-3 * src_fps:
        n = int(len(frames) / src_fps * fps)
        frames = [frames[min(int(round(k * src_fps / fps)), len(frames) - 1)] for k in range(n)]
    elif not fps:
        fps = src_fps  # else: same rate up to the rounded frame time, keep the requested value
    return HumanClip(frames=frames, fps=fps, fmt=fmt, height_m=height, info={"source_fps": src_fps})


def load_smplx_gmr(path: str, model_dir: str | None, fps: float | None = 30.0) -> HumanClip:
    """AMASS SMPL-X npz through GMR's own loader (body model: <model_dir>/smplx/SMPLX_<GENDER>.npz).

    Development comparison only (``--format smplx-gmr``): it needs the GMR checkout's
    utils/smpl.py, the ``smplx`` package (MPI non-commercial licence) and torch, none of which
    the packaged program ships. The default SMPL-X path (``smplx``) uses retlens.io.smpl."""
    model_dir = model_dir or os.environ.get("SMPL_MODEL_DIR")
    if not model_dir or not os.path.isdir(os.path.join(model_dir, "smplx")):
        raise FileNotFoundError(
            "SMPL-X retargeting needs the SMPL-X body model (licence-gated, https://smpl-x.is.tue.mpg.de): "
            "pass --smpl-model-dir or set SMPL_MODEL_DIR to the folder holding smplx/SMPLX_NEUTRAL.npz")
    try:
        with _quiet():
            import smplx
            import torch
            from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast
    except ImportError as e:
        raise ImportError("--format smplx-gmr is a development path: it needs the GMR checkout "
                          "(scripts\\install_gmr.ps1), smplx and torch; use the default smplx format") from e

    data = dict(np.load(path, allow_pickle=True))
    gender = data.get("gender", "neutral")
    gender = gender.item() if hasattr(gender, "item") else gender
    gender = (gender.decode() if isinstance(gender, bytes) else str(gender)).lower()
    betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)
    # GMR's load_smplx_file builds the model with smplx's default 10 shape coefficients;
    # AMASS SMPL-X files carry 16, so build it to match the file (smplx caps it at what
    # the model file has).
    with _quiet():
        body_model = smplx.create(model_dir, "smplx", gender=gender, use_pca=False, num_betas=len(betas), ext="npz")
    nb = body_model.num_betas
    # Frame rate: GMR interpolates onto a grid that is not exactly tgt_fps and reports
    # a rate that differs from the sample spacing (02_01: 29.74 reported, 29.47 actual).
    # For integer ratios (AMASS 120 -> 30) take every k-th frame instead, like the BVH
    # path, so both retargets share the same time base.
    src_fps = float(np.asarray(data["mocap_frame_rate"]))
    n_src = len(data["pose_body"])
    ratio = src_fps / fps if fps else 1.0
    stride = int(round(ratio)) if ratio > 1 and abs(ratio - round(ratio)) < 1e-3 else 1
    for key in ("root_orient", "pose_body", "trans"):
        data[key] = np.asarray(data[key])[::stride]
    data["mocap_frame_rate"] = np.array(src_fps / stride)
    n = len(data["pose_body"])

    def tensor(x):
        return torch.tensor(np.asarray(x, dtype=np.float32))

    with torch.no_grad():
        output = body_model(
            betas=tensor(betas[:nb]).view(1, -1),
            global_orient=tensor(data["root_orient"]),
            body_pose=tensor(data["pose_body"]),
            transl=tensor(data["trans"]),
            left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
            jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3), reye_pose=torch.zeros(n, 3),
            expression=torch.zeros(n, body_model.num_expression_coeffs),
            return_full_pose=True,
        )
        cur_fps = src_fps / stride
        interpolate = bool(fps) and fps < cur_fps * (1 - 1e-3)  # non-integer downsampling only
        with _quiet():
            frames, _ = get_smplx_data_offline_fast(data, body_model, output, tgt_fps=fps if interpolate else cur_fps)
    # GMR's interpolation grid is linspace(0, n - 1, n // int(src / tgt)): use its true spacing
    fps_out = (len(frames) - 1) / ((n - 1) / cur_fps) if interpolate and len(frames) > 1 else cur_fps
    height = 1.66 + 0.1 * float(betas[0])  # GMR's estimate, matched by its smplx IK config
    return HumanClip(frames=frames, fps=float(fps_out), fmt="smplx", height_m=height,
                     info={"source_fps": src_fps, "source_frames": n_src, "stride": stride, "gender": gender,
                           "num_betas_file": int(len(betas)), "num_betas_model": int(nb)})


# --------------------------------------------------------------------------- T-pose config
def _facing_frame(ref_pose: dict) -> np.ndarray:
    """World frame of the human's reference pose with robot axes: x fwd, y left, z up."""
    left = ref_pose["LeftUpLeg"][0] - ref_pose["RightUpLeg"][0]
    left[2] = 0.0
    left /= np.linalg.norm(left)
    up = np.array([0.0, 0.0, 1.0])
    return np.stack([np.cross(left, up), left, up], axis=1)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    c = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def _human_bend_axes(robot: str, clip: HumanClip) -> dict[str, tuple[np.ndarray | None, dict]]:
    """Bend axis of each elbow in the reference pose, world coordinates.

    For a hinge, upper x lower segment stays fixed in the upper segment's own frame, so the
    clip's bent frames (>= BEND_AXIS_MIN_DEG) give it: their axes in that frame, averaged
    weighted by sin(bend), then carried into the reference pose. {side: (axis, info)};
    axis None when the clip hardly bends the limb or the axis wanders (no steady hinge).
    (`robot` is unused: the human side does not depend on it.)"""
    ref = clip.info["_ref_pose"]
    out = {}
    for twist, (a, b, c) in ((s, tuple(f"{HUMAN_SIDE[s]}{n}" for n in ("Arm", "ForeArm", "Hand"))) for s in SIDES):
        key = [n + "Mod" if n.endswith("Foot") else n for n in (a, b, c)]  # a leg's: clip frames carry <Side>FootMod
        P = np.array([[fr[k][0] for k in key] for fr in clip.frames], dtype=np.float64)
        Ra = quat_to_matrix(np.array([fr[a][1] for fr in clip.frames], dtype=np.float64))
        u, f = P[:, 1] - P[:, 0], P[:, 2] - P[:, 1]
        n = np.cross(u, f)
        sin = np.linalg.norm(n, axis=1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(f, axis=1), 1e-12)
        bend = np.degrees(np.arctan2(sin, np.einsum("ij,ij->i", u, f) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(f, axis=1), 1e-12)))
        bent = np.isfinite(bend) & (bend >= BEND_AXIS_MIN_DEG)
        info = {"bent_frames": int(bent.sum())}
        if bent.sum() < BEND_AXIS_MIN_FRAMES:
            out[twist] = (None, info)
            continue
        local = np.einsum("tji,tj->ti", Ra[bent], n[bent] / np.linalg.norm(n[bent], axis=1, keepdims=True))  # R^T n
        mean = (local * sin[bent, None]).sum(0) / sin[bent].sum()
        info["consistency"] = round(float(np.linalg.norm(mean)), 3)
        if info["consistency"] < BEND_AXIS_CONSISTENCY:
            out[twist] = (None, info)
            continue
        out[twist] = (ref[a][1] @ (mean / np.linalg.norm(mean)), info)
    return out


def _robot_bend_axis(data, limb) -> np.ndarray:
    """The robot limb's bend axis in the human's sense (upper x lower segment while flexing):
    the bend joint's world axis times its flex sign (robot_profile), whatever the joint angle."""
    return limb.flex_sign * data.xaxis[limb.bend].copy()


def _jrange(model, j: int) -> tuple[float, float]:
    return tuple(model.jnt_range[j]) if model.jnt_limited[j] else (-np.pi, np.pi)


def _robot_tpose(model, prof, ref_pose: dict, face: np.ndarray, bend_axes: dict | None = None):
    """Robot qpos (root at origin, identity) whose limbs point like the human's and whose
    elbows bend about the human's axes (bend_axes: side -> world axis)."""
    import mujoco as mj

    parts = prof.parts
    data = mj.MjData(model)
    q = model.qpos0.copy()
    q[:3], q[3:7] = 0.0, [1.0, 0.0, 0.0, 0.0]
    chosen = {}

    def seg_target(h0, h1):
        return face.T @ (ref_pose[h1][0] - ref_pose[h0][0])

    limbs = []  # (limb, [(point 0, point 1, human 0, human 1)] upper and lower segment)
    for side in SIDES:
        S = HUMAN_SIDE[side]
        for limb, names in ((parts.legs[side], ("UpLeg", "Leg", "Foot")), (parts.arms[side], ("Arm", "ForeArm", "Hand"))):
            c = limb.centres
            limbs.append((limb, [(c["proximal"], c["bend"], S + names[0], S + names[1]),
                                 (c["bend"], c["distal"], S + names[1], S + names[2])]))
    # one joint at a time, parents first: the abduction joint points the upper segment, the
    # bend joint the lower one
    for limb, segs in limbs:
        for j, (p0, p1, h0, h1) in ((limb.abduction, segs[0]), (limb.bend, segs[1])):
            if j is None:
                continue
            target = seg_target(h0, h1)
            lo, hi = _jrange(model, j)
            best = (np.inf, 0.0)
            for v in np.linspace(lo, hi, 721):
                q[model.jnt_qposadr[j]] = v
                data.qpos[:] = q
                mj.mj_kinematics(model, data)
                best = min(best, (_angle(p1.world(data) - p0.world(data), target), v))
            q[model.jnt_qposadr[j]] = best[1]
            chosen[prof.joint(j)] = {"rad": round(float(best[1]), 4), "residual_deg": round(float(np.degrees(best[0])), 1)}

    # Twist each arm about itself so its bend axis matches the human's (the limb directions
    # stay: the twist joint turns about the upper segment). Arms the clip hardly bends keep 0.
    twists = []
    for side in SIDES:
        limb = parts.arms[side]
        axis = (bend_axes or {}).get(side)
        if axis is None or limb.twist_joint is None:
            continue
        jt = limb.twist_joint
        target = face.T @ axis
        lo, hi = _jrange(model, jt)
        best = (np.inf, 0.0)
        for v in np.linspace(lo, hi, 721):
            q[model.jnt_qposadr[jt]] = v
            data.qpos[:] = q
            mj.mj_kinematics(model, data)
            best = min(best, (_angle(_robot_bend_axis(data, limb), target), v))
        q[model.jnt_qposadr[jt]] = best[1]
        chosen[prof.joint(jt)] = {"rad": round(float(best[1]), 4)}
        twists.append((limb, target))

    # Refine each limb with all its swing joints at once: one axis per joint cannot follow a
    # limb that also points forward (SMPL-X zero pose: arms forward and down, knees
    # slightly bent). A small pull towards the 1-D solution keeps the free twist at 0,
    # unless the limb's bend axis is known: then its twist joint joins in and the axis is
    # matched too (on its own the twist cannot reach an axis tilted off the robot's limb).
    from scipy.optimize import minimize

    refined = {}
    for limb, segs in limbs:
        hinge = next((t for t in twists if t[0] is limb), None)
        ids = [j for j in limb.proximal if not limb.twist[j]] + [limb.bend] + ([limb.twist_joint] if hinge else [])
        adr = [model.jnt_qposadr[j] for j in ids]
        bounds = [_jrange(model, j) for j in ids]
        targets = [(p0, p1, seg_target(h0, h1)) for p0, p1, h0, h1 in segs]
        x0 = q[adr].copy()

        def cost(x):
            q[adr] = x
            data.qpos[:] = q
            mj.mj_kinematics(model, data)
            c = 0.0
            for p0, p1, target in targets:
                v = p1.world(data) - p0.world(data)
                c += 1.0 - np.dot(v, target) / max(np.linalg.norm(v) * np.linalg.norm(target), 1e-12)
            if hinge:
                n = _robot_bend_axis(data, limb)
                c += 1.0 - np.dot(n, hinge[1]) / max(np.linalg.norm(n) * np.linalg.norm(hinge[1]), 1e-12)
            return c + 0.02 * float(np.sum((x - x0) ** 2))

        res = minimize(cost, x0, method="L-BFGS-B", bounds=bounds)
        q[adr] = res.x
        cost(res.x)
        for (p0, p1, h0, h1), (_, _, target) in zip(segs, targets):
            refined[f"{h0}->{h1}"] = round(float(np.degrees(_angle(p1.world(data) - p0.world(data), target))), 1)
        for j, v in zip(ids, res.x):
            chosen[prof.joint(j)] = {"rad": round(float(v), 4)}

    # The reference skeletons stand flat-footed (cgspeed T-pose frame, SMPL-X zero pose),
    # so level the robot's feet with the ankles; otherwise the foot would copy the
    # shin's tilt into every frame's foot target.
    for side in SIDES:
        leg = parts.legs[side]
        ids = list(leg.distal)
        if not ids:
            continue
        adr = [model.jnt_qposadr[j] for j in ids]
        bounds = [_jrange(model, j) for j in ids]
        fb, up = leg.end_body, parts.foot_up[side]

        def tilt(x):
            q[adr] = x
            data.qpos[:] = q
            mj.mj_kinematics(model, data)
            return 1.0 - float((data.xmat[fb].reshape(3, 3) @ up)[2])

        res = minimize(tilt, q[adr].copy(), method="L-BFGS-B", bounds=bounds)
        q[adr] = res.x
        refined[f"{side} foot tilt"] = round(float(np.degrees(np.arccos(np.clip(1.0 - tilt(res.x), -1, 1)))), 1)
        for j, v in zip(ids, res.x):
            chosen[prof.joint(j)] = {"rad": round(float(v), 4)}
    data.qpos[:] = q
    mj.mj_kinematics(model, data)
    for limb, target in twists:  # after the refinement moved the limbs a little
        refined[f"{limb.side} elbow bend axis"] = round(float(np.degrees(_angle(_robot_bend_axis(data, limb), target))), 1)
    if refined:
        chosen["segment_residual_deg"] = refined
    return data, chosen


def _ankle_height(model, data, prof) -> float:
    """Height of the ankle centres above the lowest sole geometry, both feet (the posed robot)."""
    from .robot_profile import _geom_low

    parts = prof.parts
    h = []
    for side in SIDES:
        geoms = parts.sole_geoms[side]
        if geoms:
            h.append(float(parts.legs[side].centres["distal"].world(data)[2]) - min(_geom_low(model, data, g) for g in geoms))
    return float(np.mean(h)) if h else 0.0


# Human feet standing flat (_canonical_feet): ankle slower than this, the foot's up direction
# turning slower than this (not rolling over heel or toe), ankle this close to the floor (not on
# tiptoe), pelvis at least this share of its reference height above it (not kneeling or
# sitting), held this long. The floor is the one tracked under the still ankles, but never more
# than FOOT_STANCE_FLOOR_DRIFT above the clip's lowest still ankles: clips drift that much (CMU
# 02_01's floor rises ~4 cm), while stance on tiptoe (ankles 14 cm up) or on a stool rung (31 cm)
# would otherwise raise the floor with it and pass as standing flat.
FOOT_STANCE_SPEED = 0.25  # m/s
FOOT_STANCE_TURN_DEG_S = 40.0
FOOT_STANCE_HEIGHT = 0.03  # m
FOOT_STANCE_FLOOR_DRIFT = 0.05  # m
FOOT_STANCE_HIPS = 0.6
FOOT_STANCE_HOLD_S = 0.15
# A foot keeps its reference rotation with less stance than this (a jog); when fewer than
# FOOT_STANCE_KEEP of its stance frames lie within 15 deg of their median direction, or they
# spread more than FOOT_STANCE_SPREAD_DEG about it (median), i.e. there is no one flat stance;
# or when the correction would exceed FOOT_STANCE_MAX_TURN_DEG.
FOOT_STANCE_MIN_S = 0.4
FOOT_STANCE_KEEP = 0.5
FOOT_STANCE_SPREAD_DEG = 10.0
FOOT_STANCE_MAX_TURN_DEG = 90.0  # references caught mid-step need 60-78 deg; clips standing flat 4-16


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation matrix taking direction a to direction b (not opposite)."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = float(np.linalg.norm(v)), float(np.dot(a, b))
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / s ** 2)


def _canonical_feet(clip: HumanClip, robot_up: dict | None = None) -> tuple[dict, dict]:
    """Foot rotations for the reference pose from how the feet stand in the clip itself:
    ({"LeftFoot": R, "RightFoot": R}, report).

    The robot foot's rotation offset maps the human foot frame of the reference pose onto the
    robot's T-pose foot, which _robot_tpose levels: the reference foot is what "flat" means.
    A reference foot tilted against how the person really stands (the T-pose feet of CMU
    subject 143, toe-up 4-16 deg in every standing frame; a reference frame caught mid-step)
    tilts every frame's foot target by as much. A foot planted and still on the floor stands
    flat, so world up in the foot's own axes (R^T e_z, the same whatever the heading) over the
    clip's stance frames is that foot's own up. Each reference foot gets the smallest world
    tilt that turns this direction onto the robot T-pose foot's up, ``robot_up``
    {"Left" / "Right": world direction}, default vertical (an ankle at its limit can leave the
    T-pose foot tilted when the reference leg is mid-step); its heading (toe-out) stays.
    Stance and fallbacks: the FOOT_STANCE_* constants."""
    from .analysis import floor_track
    from .qc import _sustained

    ref = clip.info["_ref_pose"]
    face = _facing_frame(ref)
    fps = clip.fps
    sides = ("Left", "Right")
    feet = {f"{s}Foot": np.asarray(ref[f"{s}Foot"][1], dtype=np.float64) for s in sides}
    P = np.asarray(clip.info["_feet"], dtype=np.float64)  # ankles (T, 2, 3)
    T = len(P)
    if T < 3:
        return feet, {s: {"stance_frames": 0, "used": "reference (too little stance)"} for s in sides}
    R = np.stack([quat_to_matrix(np.array([fr[f"{s}FootMod"][1] for fr in clip.frames], dtype=np.float64))
                  for s in sides], 1)
    up = R[..., 2, :]  # (T, 2, 3)
    v = np.gradient(P, axis=0) * fps
    n = min(max(1, int(round(fps / 30.0))), T - 1)  # turn rate over ~1/30 s whatever the frame rate
    turn = np.degrees(np.arccos(np.clip(np.einsum("tki,tki->tk", up[n:], up[:-n]), -1.0, 1.0))) * fps / n
    turn = np.concatenate([turn, np.repeat(turn[-1:], n - 1, axis=0)])  # (T - 1, 2)
    turn = np.maximum(np.concatenate([turn[:1], turn]), np.concatenate([turn, turn[-1:]]))  # either side of a frame
    hspeed = np.linalg.norm(v[..., :2], axis=-1)
    still = hspeed < FOOT_STANCE_SPEED
    lowest = float(np.percentile(P[..., 2][still] if still.any() else P[..., 2], 2))
    floor = np.minimum(floor_track(P[..., 2], hspeed, fps), lowest + FOOT_STANCE_FLOOR_DRIFT)
    hips_ref = float(ref["Hips"][0][2] - min(ref["LeftFoot"][0][2], ref["RightFoot"][0][2]))
    upright = np.asarray(clip.info["_hips_z"]) - floor > FOOT_STANCE_HIPS * hips_ref
    stance = ((np.linalg.norm(v, axis=-1) < FOOT_STANCE_SPEED) & (turn < FOOT_STANCE_TURN_DEG_S)
              & (P[..., 2] - floor[:, None] < FOOT_STANCE_HEIGHT) & upright[:, None])
    hold = max(1, int(round(FOOT_STANCE_HOLD_S * fps)))

    def pitch_roll(d: np.ndarray) -> np.ndarray:
        d = face.T @ d  # facing axes: x forward, y left
        return np.degrees([np.arctan2(d[0], d[2]), np.arctan2(d[1], d[2])])

    report = {}
    for k, s in enumerate(sides):
        st = _sustained(stance[:, k], hold)
        r = report[s] = {"stance_frames": int(st.sum())}
        if st.sum() < max(5, round(FOOT_STANCE_MIN_S * fps)):
            r["used"] = "reference (too little stance)"
            continue
        w = up[st, k]
        m = np.median(w, axis=0)
        m /= np.linalg.norm(m)
        keep = np.degrees(np.arccos(np.clip(w @ m, -1.0, 1.0))) < 15.0  # outliers out, then again
        if keep.any():
            m = np.median(w[keep], axis=0)
            m /= np.linalg.norm(m)
        spread = np.degrees(np.arccos(np.clip(w @ m, -1.0, 1.0)))  # over every stance frame
        r["spread_deg"] = {"p50": round(float(np.median(spread)), 2), "p90": round(float(np.percentile(spread, 90)), 2)}
        r["kept"] = round(float(keep.mean()), 2)
        a = feet[f"{s}Foot"] @ m  # the stance foot's up placed in the reference foot (world)
        u = np.asarray((robot_up or {}).get(s, (0.0, 0.0, 1.0)), dtype=np.float64)
        u = u / np.linalg.norm(u)
        tilt = float(np.degrees(_angle(a, u)))
        # how the robot foot would stand with the reference foot as is: + toe_up = toe up,
        # + roll = left edge up
        toe_up, roll = pitch_roll(a) - pitch_roll(u)
        r["reference_vs_stance_deg"] = {"toe_up": round(float(toe_up), 2), "roll": round(float(roll), 2),
                                        "total": round(tilt, 2)}
        if r["kept"] < FOOT_STANCE_KEEP or r["spread_deg"]["p50"] > FOOT_STANCE_SPREAD_DEG:
            r["used"] = "reference (stance frames disagree)"
        elif tilt > FOOT_STANCE_MAX_TURN_DEG:
            r["used"] = "reference (correction too large)"
        else:
            feet[f"{s}Foot"] = _rot_between(a, u) @ feet[f"{s}Foot"]
            r["used"] = "stance"
    return feet, report


def derive_tpose_config(robot: str, clip: HumanClip) -> tuple[dict, float, dict]:
    """GMR IK config for a clip with a T-pose reference (BVH, FBX, SMPL-X): (config, ground
    offset, info).

    The task list is GMR's LAFAN1 one (bodies and weights of its G1 config) on the robot's own
    parts (robot_profile.RobotProfile.task_tables), and
    - rotation offsets: human frame at the reference T-pose -> robot body frame in
      the robot posed the same way (limb directions matched joint by joint, each arm
      twisted so its elbow bends about the human's axis, from the clip's bends);
      the feet are levelled as the human feet stand flat in the clip (_canonical_feet),
      not as they happen to be in the reference pose;
    - position offsets: the human joint goes to the robot's joint centre (where its joint
      axes meet), not to the IK body's origin;
    - sizes: each limb segment of the human keeps its direction at the robot's length, the hips
      and shoulders go to the robot's place (``retlens_segment_ratios`` / ``retlens_girdle``,
      applied by run_gmr through rescale_frame); GMR's scale table scales only the root's path,
      by the robot / human root-to-ankle distance;
    - ground: a constant shift so the scaled feet stand at the robot's ankle
      height in the lowest 5 % of frames.
    """
    prof = profile(robot)
    parts = prof.parts
    t1, t2 = prof.task_tables()
    cfg = {"robot_root_name": prof.body(parts.root), "human_root_name": "Hips", "ground_height": 0.0,
           "human_height_assumption": 1.8, "use_ik_match_table1": True, "use_ik_match_table2": True,
           "human_scale_table": {}, "ik_match_table1": t1, "ik_match_table2": t2}
    model = prof.model()
    ref = clip.info["_ref_pose"]
    face = _facing_frame(ref)
    bend_axes = _human_bend_axes(robot, clip)
    data, chosen = _robot_tpose(model, prof, ref, face, {k: a for k, (a, _) in bend_axes.items() if a is not None})

    import mujoco as mj

    def body_pose(name):
        b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()

    robot_of = {e[0]: frame for frame, e in t1.items()}  # human body -> robot body
    # the reference feet as the clip's feet stand, onto the robot T-pose feet (_robot_tpose and the
    # bend axes read no foot rotation, so only the foot offsets below change)
    feet, foot_report = _canonical_feet(clip, {
        HUMAN_SIDE[s]: face @ (data.xmat[parts.legs[s].end_body].reshape(3, 3) @ parts.foot_up[s]) for s in SIDES})
    ref = {**ref, **{b: (ref[b][0], R) for b, R in feet.items()}}
    root_r = body_pose(cfg["robot_root_name"])[0]
    root_h = ref["Hips"][0]

    def ref_human(b):
        return ref[b.replace("FootMod", "Foot")]

    def centre(hb):  # the robot joint centre at the human body hb, or None
        part = hb[4:] if hb.startswith("Left") else hb[5:]
        if part not in CENTRE_OF:
            return None
        kind, which = CENTRE_OF[part]
        side = "left" if hb.startswith("Left") else "right"
        return (parts.legs if kind == "leg" else parts.arms)[side].centres[which].world(data)

    offsets, pos_offsets = {}, {}
    for hb, rb in robot_of.items():
        pr, Rr = body_pose(rb)
        offsets[hb] = matrix_to_quat(ref_human(hb)[1].T @ face @ Rr)
        # GMR adds R_target @ offset to the human joint position: body origin relative to the joint centre
        c = centre(hb)
        pos_offsets[hb] = Rr.T @ (pr - c) if c is not None else np.zeros(3)

    # Sizes: each segment of the human (pelvis -> hip, thigh, shank; pelvis -> shoulder, upper
    # arm, forearm) is stretched to the robot's between its joint centres (segment_ratios,
    # applied to every frame before GMR, which then scales nothing but the root's path: by the
    # root-to-ankle ratio, so steps are as long as the legs). One scale per region (GMR's own
    # tables) put the arms' targets out of reach on a robot whose trunk is long for its arms
    # (hands 26 cm off, arms stretched straight) and its feet under the hips of a robot wider at
    # the hips than the scaled human (legs pressed against the hip roll limit, feet sunk).
    ratios, girdle = {}, {}
    for hb, parent in SEGMENT_PARENT.items():
        if hb not in robot_of or parent not in robot_of or hb == "Spine2":
            continue
        if parent == "Hips":  # hip / shoulder: the robot's place, carried by the pelvis / chest
            carrier = "Spine2" if hb[4 if hb.startswith("Left") else 5:] == "Arm" and "Spine2" in robot_of else "Hips"
            girdle[hb] = (carrier, ref_human(carrier)[1].T @ face @ (centre(hb) - root_r))
            continue
        lh = np.linalg.norm(ref_human(hb)[0] - ref_human(parent)[0])
        lr = np.linalg.norm(centre(hb) - centre(parent))
        ratios[hb] = float(np.clip(lr / max(lh, 1e-6), 0.2, 5.0))
    s_root = float(np.clip(np.mean([np.linalg.norm(centre(f"{S}FootMod") - root_r)
                                    / max(np.linalg.norm(ref_human(f"{S}FootMod")[0] - root_h), 1e-6)
                                    for S in ("Left", "Right")]), 0.3, 1.5))
    scales = {hb: (s_root if hb == "Hips" else 1.0) for hb in robot_of}

    for table in (t1, t2):
        for frame, e in table.items():
            e[3] = [round(float(v), 4) for v in pos_offsets[e[0]]]
            e[4] = [round(float(v), 6) for v in offsets[e[0]]]
    cfg["human_scale_table"] = {k: round(v, 4) for k, v in scales.items()}
    cfg["retlens_segment_ratios"] = {k: round(v, 4) for k, v in ratios.items()}
    cfg["retlens_girdle"] = {k: [c, [round(float(v), 5) for v in off]] for k, (c, off) in girdle.items()}

    # ground: the feet as GMR will get them (rescaled, root path scaled) -> foot height per frame
    hips_z = clip.info["_hips_z"]
    feet = (rescale_frame(fr, ratios, girdle) for fr in clip.frames)  # once a frame (each foot did it again)
    foot_z = np.array([[fr[f"{S}FootMod"][0][2] for S in ("Left", "Right")]
                       for fr in feet]) - hips_z[:, None] + s_root * hips_z[:, None]
    stance = float(np.percentile(foot_z.min(axis=1), 5))
    ankle_h = _ankle_height(model, data, prof)
    ground = stance - ankle_h
    info = {
        "robot_parts": {"tasks": prof.task_bodies(), "waist_pitch": parts.waist_pitch,
                        "elbow_flex_sign": {s: int(parts.arms[s].flex_sign) for s in SIDES}},
        "robot_tpose": chosen,
        "bend_axes": {k: info for k, (_, info) in bend_axes.items()},  # human elbow axes from the clip, per side
        "foot_reference": foot_report,  # foot levelling from the clip's stance (_canonical_feet)
        "scales": cfg["human_scale_table"],
        "segment_ratios": cfg["retlens_segment_ratios"],
        "ground_offset_m": round(ground, 4),
        "robot_ankle_height_m": round(ankle_h, 4),
    }
    return cfg, ground, info


# --------------------------------------------------------------------------- IK
def run_gmr(clip: HumanClip, robot: str, src_human: str, config: dict | None = None,
            ground_offset: float = 0.0, velocity_limit: bool = False, warmup: int = 50,
            log=print) -> tuple[np.ndarray, dict]:
    """Retarget every frame. Returns qpos (T, 7 + D) and the position targets of the
    bodies GMR tracks by position ({"bodies": [(human, robot body)], "targets": (T, B, 3)}),
    for :func:`position_residuals`. ``config`` None: GMR's own config of the format (G1 only)."""
    gmr = _gmr()
    prof = profile(robot)
    if config is None:
        if not prof.builtin:
            raise ValueError(f"GMR's {src_human} config exists only for the Unitree G1; {prof.name} retargets "
                             "BVH / FBX / SMPL-X through its derived config (formats tpose / fbx / smplx)")
        if prof.key not in gmr.IK_CONFIG_DICT.get(src_human, {}):
            raise ValueError(f"GMR has no {src_human} config for {prof.name}")
        with open(gmr.IK_CONFIG_DICT[src_human][prof.key], encoding="utf-8") as f:
            config, height = json.load(f), clip.height_m
    else:
        height = None
    with _quiet():
        ret = gmr.GeneralMotionRetargeting(
            src_human=src_human, tgt_robot=prof.key, actual_human_height=height, verbose=False,
            use_velocity_limit=velocity_limit, model=prof.model(), ik_config=config)
    ret.set_ground_offset(ground_offset)
    bodies = [(h, frame) for frame, (h, pw, *_rest) in ret.ik_match_table2.items() if pw > 0]
    ratios, girdle = config.get("retlens_segment_ratios") or {}, config.get("retlens_girdle") or {}

    def copy_frame(fr):
        fr = rescale_frame(fr, ratios, girdle) if ratios or girdle else fr
        return {k: [np.array(v[0], dtype=np.float64), np.array(v[1], dtype=np.float64)] for k, v in fr.items()}

    # Start from the first frame's root target: differential IK cannot swing the
    # floating base around from the default heading (a clip starting ~180 deg away
    # stays tens of degrees off), then converge the limbs on frame 0 so the clip
    # does not start with a jump.
    frames = [copy_frame(fr) for fr in clip.frames]  # rescaled once; GMR's update_targets never changes the arrays
    pre = ret.offsets_for(frames)  # every frame's rotation offsets at once (offset_human_data, the same numbers)

    def frame(i):
        ret.offset_frame = (pre, i)
        return dict(frames[i])

    try:
        ret.update_targets(frame(0))
        root_pos, root_quat = ret.scaled_human_data[ret.human_root_name]
        q = ret.configuration.q.copy()
        q[:3], q[3:7] = root_pos, quat_normalize(np.asarray(root_quat))
        ret.configuration.update(q)
        for _ in range(warmup):  # GMR prints only while it is built, not here
            ret.retarget(frame(0))
        qpos, targets = [], []
        t0 = time.perf_counter()
        for i in range(len(frames)):
            qpos.append(ret.retarget(frame(i)))
            targets.append([ret.scaled_human_data[h][0] for h, _ in bodies])
            if log and (i + 1) % 300 == 0:
                log(f"  {i + 1}/{len(frames)} frames ({(i + 1) / (time.perf_counter() - t0):.0f} fps)")
    finally:
        ret.offset_frame = None
    return np.array(qpos), {"bodies": bodies, "targets": np.array(targets)}


def position_residuals(model, qpos: np.ndarray, track: dict) -> dict:
    """Distance between tracked robot bodies (MuJoCo FK of qpos) and GMR's position
    targets, worst body per group and frame: {group: {mean_cm, p95_cm, max_cm}}."""
    import mujoco as mj

    data = mj.MjData(model)
    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for _, b in track["bodies"]]
    err = np.zeros((len(qpos), len(ids)))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        err[t] = np.linalg.norm(data.xpos[ids] - track["targets"][t], axis=1)
    groups = {"pelvis": ["Hips", "pelvis"], "feet": ["Foot", "foot", "ankle"], "hands": ["Hand", "hand", "wrist"]}
    resid = {}
    for g, keys in groups.items():
        cols = [k for k, (h, _) in enumerate(track["bodies"]) if any(s in h for s in keys)]
        if cols:
            e = err[:, cols].max(axis=1)
            resid[g] = {"mean_cm": round(100 * float(e.mean()), 2), "p95_cm": round(100 * float(np.percentile(e, 95)), 2),
                        "max_cm": round(100 * float(e.max()), 2)}
    return resid


def robot_joint_ranges(model) -> tuple[np.ndarray, np.ndarray]:
    """Lower / upper limits of the non-free joints in qpos order (±inf if unlimited)."""
    import mujoco as mj

    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in robot_joint_names(model)]
    lo = np.array([model.jnt_range[j][0] if model.jnt_limited[j] else -np.inf for j in ids])
    hi = np.array([model.jnt_range[j][1] if model.jnt_limited[j] else np.inf for j in ids])
    return lo, hi


def smooth_motion(m: RobotMotion, cutoff_hz: float, order: int = 4, limits=None) -> RobotMotion:
    """Zero-phase Butterworth low-pass (filtfilt) of joints, root position and root
    orientation; joints are clipped back into ``limits`` (lo, hi) afterwards.

    GMR solves every frame on its own, so its output carries frame-to-frame jitter
    that a low-pass removes without lag. Quaternions are made sign-continuous,
    filtered per component and renormalised (fine for the small per-frame steps
    of mocap). 6 Hz was chosen by comparing cut-offs on CMU clips.
    """
    from scipy.signal import butter, filtfilt

    if cutoff_hz <= 0 or m.num_frames < 4:
        return m
    if cutoff_hz >= 0.5 * m.fps:
        raise ValueError(f"cutoff {cutoff_hz} Hz must be below Nyquist ({0.5 * m.fps:g} Hz at {m.fps:g} fps)")
    b, a = butter(order, cutoff_hz / (0.5 * m.fps))
    padlen = min(3 * max(len(a), len(b)), m.num_frames - 1)

    def lowpass(x):
        return filtfilt(b, a, x, axis=0, padlen=padlen)

    quat = m.root_quat.copy()
    flip = np.cumsum(np.concatenate([[0], (np.sum(quat[1:] * quat[:-1], axis=1) < 0).astype(int)])) % 2 == 1
    quat[flip] *= -1
    dof = lowpass(m.dof_pos)
    if limits is not None:
        dof = np.clip(dof, limits[0], limits[1])
    return RobotMotion(
        name=m.name, joint_names=list(m.joint_names), root_pos=lowpass(m.root_pos),
        root_quat=quat_normalize(lowpass(quat)), dof_pos=dof, fps=m.fps, source=m.source,
        meta={**m.meta, "smoothing": {"filter": "butterworth, zero-phase (filtfilt)", "order": order,
                                      "cutoff_hz": cutoff_hz}},
    )


class _FeetFK:
    """The robot model posed at the frames of a motion, for the foot post-processing.
    ``feet``: (body id, sole points, leg joints hip -> ankle) per leg (robot_profile: a sole
    point is (geom, point in its frame, radius), robot_profile.sole_world gives its bottom);
    empty when the motion lacks one of the leg joints."""

    def __init__(self, m: RobotMotion, robot: str):
        import mujoco as mj

        self.mj, self.m = mj, m
        prof = profile(robot)
        self.model = model = prof.model()
        self.data = mj.MjData(model)
        self.names = robot_joint_names(model)
        self.col = {n: i for i, n in enumerate(m.joint_names)}
        self.jid = {n: mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in self.names}
        lo, hi = robot_joint_ranges(model)
        self.rng = {n: (lo[i], hi[i]) for i, n in enumerate(self.names)}
        self.sides = list(SIDES)
        self.feet = []
        parts = prof.parts
        for side in SIDES:
            leg = parts.legs[side]
            soles = list(parts.sole_points[side])
            joints = prof.leg_joints(side)
            if not soles or any(j not in self.col for j in joints):
                self.feet = []
                break
            self.feet.append((leg.end_body, soles, joints))
        self.sole_local = [parts.sole_local[s] for s in SIDES] if self.feet else []
        self.rolls = {prof.joint(parts.legs[s].distal_roll) for s in SIDES if parts.legs[s].distal_roll is not None}
        self.G = max((len(f[1]) for f in self.feet), default=0)

    def set_pose(self, dof_row: np.ndarray, t: int) -> None:
        model, m = self.model, self.m
        q = model.qpos0.copy()
        q[:3], q[3:7] = m.root_pos[t], m.root_quat[t]
        for n in self.names:
            if n in self.col:
                q[model.jnt_qposadr[self.jid[n]]] = dof_row[self.col[n]]
        self.data.qpos[:] = q

    def poses(self, dof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bottom of every sole point (T, feet, G, 3; inf-padded) and foot body rotations
        (T, feet, 3, 3) with the joints ``dof``."""
        model, data = self.model, self.data
        T = self.m.num_frames
        P = np.full((T, len(self.feet), self.G, 3), np.inf)
        R = np.zeros((T, len(self.feet), 3, 3))
        for t in range(T):
            self.set_pose(dof[t], t)
            self.mj.mj_kinematics(model, data)
            for k, (b, soles, _) in enumerate(self.feet):
                P[t, k, :len(soles)] = sole_world(data, soles)
                R[t, k] = data.xmat[b].reshape(3, 3)
        return P, R


def _rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking R to R_target (small-angle form)."""
    D = R_target @ R.T
    return 0.5 * np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])


# m: a foot standing still is the floor only this close to the lowest foot within 1 s (analysis.floor_track near)
SWING_FLOOR_NEAR = 0.03
# bump when a correction's result changes for the same input (compare.cache_path keys corrected retargets by it)
CORRECTIONS_VERSION = 2  # 2: the swing correction keeps feet the person keeps low, a foot held up is no floor, and
# no knee or ankle moves more than 8 cm for it (품질 최적화 has its own: retlens.quality_opt.VERSION)


def apply_corrections(motion: RobotMotion, robot: str = "unitree_g1", foot_flat: bool = False,
                      swing_clearance: float = 0.0, self_collision: bool = False, human=None,
                      residual=None, resid=None, optimize: bool = False) -> tuple[RobotMotion, dict, dict | None]:
    """The 리타게팅 보정 on a retargeted (and smoothed) motion, in retarget_file's order: 디딤발 평평 (foot_flat),
    스윙 발 보정 (swing_clearance m, 0 = off; with the person's skeleton `human`, a foot is lifted no higher than
    the person lifted theirs: human_ankle_rise), 품질 최적화 (optimize: every frame moved a little towards the
    데이터 품질 criteria, retlens.quality_opt; needs `human`), then 자기 관통 보정 last (it keeps standing legs still
    and moving feet off the floor, which a later pass could undo). The corrections only read the motion, so a cached
    retarget with none of them gives the same result as retargeting with them (compare.load_item does that, without
    the IK).

    Returns the motion, {"foot_flat", "swing_clearance", "optimize", "self_collision"}: each correction's summary
    (None when off; 품질 최적화 without a person: {"skipped": why}) and the IK position residual after them:
    residual(motion) -> dict, when given, is recorded in each summary as it was before that correction (resid: the
    motion's own, as it comes in)."""
    out = {"foot_flat": None, "swing_clearance": None, "optimize": None, "self_collision": None}

    def step(key, fn):
        nonlocal motion, resid
        motion, info = fn(motion)
        out[key] = info
        if info and residual is not None:
            info["ik_position_residual_before"] = resid
            resid = residual(motion)

    if foot_flat:
        step("foot_flat", lambda mo: flatten_stance_feet(mo, robot))
    if swing_clearance:
        rise = None
        if human is not None:
            from .retarget_quality import human_ankle_rise

            rise = human_ankle_rise(human, motion.num_frames, motion.fps)
        step("swing_clearance", lambda mo: ensure_swing_clearance(mo, robot, clearance=swing_clearance, rise=rise))
    if optimize:
        if human is None or getattr(human, "kind", "skeleton") != "skeleton":
            out["optimize"] = {"skipped": "사람 스켈레톤이 없어 하지 않음"}
        else:
            from .quality_opt import optimize as quality_optimize

            step("optimize", lambda mo: quality_optimize(mo, human, robot))
    if self_collision:
        step("self_collision", lambda mo: separate_self_collisions(mo, robot))
    return motion, out, resid


def ensure_swing_clearance(m: RobotMotion, robot: str = "unitree_g1", clearance: float = 0.02, slow: float = 0.3,
                           fast: float = 1.0, rot_weight: float = 0.2,
                           max_change_deg: float = 20.0, rise: np.ndarray | None = None,
                           max_move: float | None = 0.08) -> tuple[RobotMotion, dict]:
    """Lift moving feet that skim the floor; returns the motion and a summary.

    The floor under the robot is tracked through the clip (``analysis.floor_track``: the
    lower of the feet standing still, i.e. whose slowest sole contact point moves slower
    than ``slow`` m/s horizontally, interpolated between those frames; a still foot more than
    SWING_FLOOR_NEAR above the lowest foot around it is held up, not standing). A clip whose
    floor drifts (CMU 02_01 rises ~4 cm) keeps a local reference this way. A moving foot must
    keep every sole point above that floor by a margin that grows with its speed: 0 at
    ``slow``, ``clearance`` from ``fast`` m/s on. A foot sliding fast close to the floor
    catches it in physics; one slowing down into touch-down may come close.

    rise: (T, 2) how high the person's ankles are above where they stand (retarget_quality.human_ankle_rise),
    when the person is known: the margin is never more than that, so a foot the person plants or slides along
    the floor on purpose (a dance step) is not lifted, while a walking swing (the ankle a few cm up) still is.

    Shortfalls are taken up by the moving foot's leg (feet standing still are never
    changed). Weighted damped least squares on its six joints lifts the sole points
    that are too low, keeps the foot's horizontal position, and keeps its orientation
    only softly (``rot_weight``). No joint moves more than ``max_change_deg``: a foot
    that reaches below the floor on a nearly straight leg (late touch-down in the clip)
    would need the knee bent by tens of degrees, so it is lifted only partly and the
    rest is reported. The joint changes are smoothed over time.

    max_move (m): no knee or ankle moves further than this for the lift; a frame whose lift would move them more is
    lifted that much less. A toe pointing down is lifted by the ankle (the knee stays), a foot under a straight leg
    would need the knee bent forward: at 20 deg a 1.4 cm lift moved CMU 05_20's leg 18 cm (8 cm: 5 cm; the HF FBX
    of 02_01, whose toes dip 4 cm under the floor at toe-off, is lifted as before; 5 cm would leave half of it).

    Why: retargets of one walk differ here. On CMU 02_01 the SMPL-X retarget swings with
    less knee flexion (heel 0.8 cm above the floor before touch-down) and the FBX retarget
    toes off pointing 71 deg down (toe 0.6 cm). Kinematic replay shows nothing wrong, but
    in PhysX both catch the floor, stumble, and the SMPL-X one falls.
    """
    import mujoco as mj
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    from .analysis import floor_track, slowest_sole_speed

    T = m.num_frames
    if clearance <= 0 or T < 4:
        return m, {}
    fk = _FeetFK(m, robot)
    if not fk.feet:
        return m, {}
    model, data, col, jid, rng, feet, set_pose = fk.model, fk.data, fk.col, fk.jid, fk.rng, fk.feet, fk.set_pose

    def sole_points(dof: np.ndarray) -> np.ndarray:
        return fk.poses(dof)[0]

    P = sole_points(m.dof_pos)
    low = P[..., 2].min(-1)  # (T, feet)
    speed = slowest_sole_speed(P, m.fps)
    still = speed < slow
    floor = floor_track(low, speed, m.fps, still=slow, near=SWING_FLOOR_NEAR)
    margin = clearance * np.clip((speed - slow) / (fast - slow), 0.0, 1.0)
    capped = np.zeros(margin.shape, dtype=bool)
    if rise is not None and rise.shape == margin.shape:  # never higher than the person lifted the foot
        capped = margin > rise + 1e-4
        margin = np.minimum(margin, rise)
    margin = np.stack([gaussian_filter1d(maximum_filter1d(margin[:, k], size=3), 1.0) for k in range(len(feet))], 1)
    if rise is not None and rise.shape == margin.shape:  # the smoothing must not lift it there either
        margin = np.minimum(margin, rise)
    margin[still] = 0.0
    need = floor[:, None] + margin  # required height of every sole point (T, feet)
    short = np.where(still, 0.0, np.maximum(need - low, 0.0))

    dof = m.dof_pos.copy()
    lam = 1e-4
    cap = np.radians(max_change_deg)
    for t in np.flatnonzero((short > 1e-3).any(1)):
        for k, (body, soles, joints) in enumerate(feet):
            if short[t, k] <= 1e-3:
                continue
            set_pose(dof[t], t)
            mj.mj_kinematics(model, data)
            xy0 = data.xpos[body][:2].copy()
            R0 = data.xmat[body].reshape(3, 3).copy()
            dofs = [model.jnt_dofadr[jid[j]] for j in joints]
            for _ in range(8):
                set_pose(dof[t], t)
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                rows, errs, w = [], [], []
                jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                for g, p, r in soles:
                    c = data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ p
                    z = c[2] - r
                    if z < need[t, k] - 1e-4:
                        mj.mj_jac(model, data, jacp, jacr, c, int(model.geom_bodyid[g]))
                        rows.append(jacp[2, dofs].copy())
                        errs.append(need[t, k] - z)
                        w.append(1.0)
                if not rows:
                    break
                mj.mj_jacBody(model, data, jacp, jacr, body)
                rows += list(jacp[:2, dofs]) + list(jacr[:, dofs])
                errs += list(xy0 - data.xpos[body][:2]) + list(_rot_err(R0, data.xmat[body].reshape(3, 3)))
                w += [1.0, 1.0] + [rot_weight] * 3
                J, e, W = np.array(rows), np.array(errs), np.array(w)
                dq = np.linalg.solve(J.T @ (W[:, None] * J) + lam * np.eye(len(dofs)), J.T @ (W * e))
                dq = np.clip(dq, -0.05, 0.05)  # small steps: the active sole points change as the foot moves
                for j, d in zip(joints, dq):
                    q0 = m.dof_pos[t, col[j]]
                    dof[t, col[j]] = np.clip(np.clip(dof[t, col[j]] + d, q0 - cap, q0 + cap), *rng[j])

    leg_joints = [j for _, _, joints in feet for j in joints]
    leg_cols = [col[j] for j in leg_joints]
    n_leg = len(feet[0][2])
    scaled = 0
    if max_move is not None:  # the lift's own budget: knees and ankles move at most max_move
        bodies = [[int(model.jnt_bodyid[jid[j]]) for j in joints] for _, _, joints in feet]
        for t in np.flatnonzero((np.abs(dof[:, leg_cols] - m.dof_pos[:, leg_cols]) > 1e-9).any(1)):
            set_pose(m.dof_pos[t], t)
            mj.mj_kinematics(model, data)
            before = data.xpos.copy()
            set_pose(dof[t], t)
            mj.mj_kinematics(model, data)
            for k, (_body, _soles, joints) in enumerate(feet):
                moved = float(np.linalg.norm(data.xpos[bodies[k]] - before[bodies[k]], axis=1).max())
                if moved > max_move:
                    cs = [col[j] for j in joints]
                    dof[t, cs] = m.dof_pos[t, cs] + (dof[t, cs] - m.dof_pos[t, cs]) * (max_move / moved)
                    scaled += 1
    delta = gaussian_filter1d(dof[:, leg_cols] - m.dof_pos[:, leg_cols], 1.0, axis=0)
    for k in range(len(feet)):  # the smoothing must not reach a foot standing still
        delta[still[:, k], k * n_leg:(k + 1) * n_leg] = 0.0
    dof[:, leg_cols] = np.clip(m.dof_pos[:, leg_cols] + delta, [rng[j][0] for j in leg_joints],
                               [rng[j][1] for j in leg_joints])
    after = sole_points(dof)[..., 2].min(-1)
    moving = speed >= fast
    changed = (np.abs(dof[:, leg_cols] - m.dof_pos[:, leg_cols]) > np.radians(0.1)).any(1)
    change = np.degrees(np.abs(dof[:, leg_cols] - m.dof_pos[:, leg_cols]))

    def fast_min(z: np.ndarray) -> float | None:
        return round(100 * float((z - floor[:, None])[moving].min()), 2) if moving.any() else None

    info = {
        "clearance_cm": round(100 * clearance, 2),
        "speed_for_full_clearance_mps": fast,
        "frames_changed": int(changed.sum()),
        "shortfall_cm": {"mean": round(100 * float(short[short > 1e-3].mean()), 2) if (short > 1e-3).any() else 0.0,
                         "max": round(100 * float(short.max()), 2)},
        "remaining_shortfall_cm_max": round(100 * float(np.where(still, 0.0, np.maximum(need - after, 0.0)).max()), 2),
        "leg_joint_change_deg": {"rmse": round(float(np.sqrt((change ** 2).mean())), 2),
                                 "max": round(float(change.max()), 2)},
        "fast_foot_min_clearance_cm": {"before": fast_min(low), "after": fast_min(after)},
        "floor_drift_cm": round(100 * float(floor.max() - floor.min()), 2),
        "lift_scaled_back_frames": scaled,  # (frame, foot) lifts cut back to keep knee and ankle within max_move
        # moving-foot frames lifted less (or not at all) because the person's foot was that low there
        "kept_low_like_person_frames": int((capped & ~still).any(1).sum()) if rise is not None else None,
    }
    out = RobotMotion(name=m.name, joint_names=list(m.joint_names), root_pos=m.root_pos.copy(),
                      root_quat=m.root_quat.copy(), dof_pos=dof, fps=m.fps, source=m.source,
                      meta={**m.meta, "swing_clearance": info})
    return out, info


def flatten_stance_feet(m: RobotMotion, robot: str = "unitree_g1", still: float = 0.2, contact: float = 0.03,
                        min_duration: float = 0.1, max_tilt_deg: float = 25.0, blend: float = 0.15,
                        floor_min: float = 0.0, joint_sigma_deg: float = 5.0, root_sigma: float = 0.05,
                        max_root_drop: float = 0.06, max_root_rise: float = 0.005,
                        roll_comfort_deg: float = 2.0, iters: int = 12) -> tuple[RobotMotion, dict]:
    """Stand the feet that stand still flat on the floor with both legs and the pelvis height;
    returns the motion and a summary.

    A foot stands still when every sole contact point moves slower than ``still`` m/s and
    the lowest one is within ``contact`` of the floor tracked through the clip
    (``analysis.floor_track``, never below ``floor_min``, the ground the retarget stands on:
    a foot sinking through it would otherwise drag the other standing foot down with it), for
    at least ``min_duration``. On those frames its sole is turned parallel to the floor and
    lowered onto it, keeping the ankle's horizontal position and the foot's heading; a foot
    sunk below the floor is raised by at most ``max_root_rise`` (more would need knee and
    ankle changes a deep crouch cannot make: the solver then twisted and slid the foot
    instead, 12 deg and 1 cm on CMU 143_13). A foot standing on its forefoot (toe down:
    heel-off, tiptoe) only has its roll levelled and keeps its pitch. Stance frames tilted
    more than ``max_tilt_deg`` (kneeling on the toes) are left alone. The correction fades in
    and out over ``blend`` s inside each stance, so a foot landing toe-up rolls flat like a
    heel strike and is back to its own angle when it lifts off.

    Per frame a bounded least-squares IK (Gauss-Newton) moves the 12 leg joints and the root
    height: the stance foot's sole points to their levelled heights on the floor, its ankle
    xy and heading kept; every other foot kept where it was in the world (a swing foot makes
    up for the root moving); joints held near their own angles (``joint_sigma_deg``; the
    root height ``root_sigma`` m costs as much), within their ranges, the root between
    ``max_root_drop`` below and ``max_root_rise`` above its own height. An ankle roll that
    would end within ``roll_comfort_deg`` of its limit (G1: +-15 deg) is pulled back, so
    hip roll, knee and pelvis take the rest. Arms, waist, root xy and orientation are not
    touched. The changes are smoothed over time.

    Why: the retargets of CMU subject 143 (BVH, FBX and AMASS SMPL-X alike) stand with the
    feet pitched toe-up 4-16 deg, on the heel edge only. The support polygon then is a line
    behind the ankles, so standing still reads as unbalanced (static_unbalanced 22-39 %),
    and the physics replay stands on its heels. Most of that tilt was the T-pose foot
    reference (_canonical_feet levels it now); what is left changes within a clip (the
    143 BVH feet read 7-14 deg more toe-up standing upright than crouched). The ankle-only
    version of this pass levelled the sole about the ankle: the heel came off the floor
    0.5-1.9 cm, the floor tracked from those soles rose and pulled slow swing feet to it
    (143_28 swing_low 3.7 -> 17 %), the ankle roll stopped at its limit, and a foot standing
    higher than the other (FBX 143_13, 2.3-2.9 cm) could not be lowered.
    """
    import mujoco as mj
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import lsq_linear
    from scipy.spatial.transform import Rotation

    from .analysis import floor_track, slowest_sole_speed
    from .qc import _sustained

    T = m.num_frames
    if T < 4:
        return m, {}
    fk = _FeetFK(m, robot)
    if not fk.feet or any(len(soles) < 3 for _, soles, _ in fk.feet):
        return m, {}
    model, data, feet = fk.model, fk.data, fk.feet
    F = len(feet)
    # sole plane in the foot body frame: normal pointing into the foot, forward axis heel -> toe
    axes = []
    for c in fk.sole_local:
        vt = np.linalg.svd(c - c.mean(0))[2]
        normal = vt[2] if vt[2] @ c.mean(0) < 0 else -vt[2]
        fwd = vt[0] if (c @ vt[0]).max() > -(c @ vt[0]).min() else -vt[0]
        axes.append((normal, fwd))
    sole_pos = [c.copy() for c in fk.sole_local]
    sole_rad = [np.array([r for _, _, r in soles]) for _, soles, _ in feet]

    def angles(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, feet) sole tilt from horizontal and pitch (+ toe up), degrees."""
        n = np.stack([R[:, k] @ axes[k][0] for k in range(F)], 1)
        f = np.stack([R[:, k] @ axes[k][1] for k in range(F)], 1)
        return np.degrees(np.arccos(np.clip(n[..., 2], -1, 1))), np.degrees(np.arcsin(np.clip(f[..., 2], -1, 1)))

    P, R = fk.poses(m.dof_pos)
    low = P[..., 2].min(-1)
    floor = np.maximum(floor_track(low, slowest_sole_speed(P, m.fps), m.fps), floor_min)
    fastest = np.linalg.norm(np.diff(P, axis=0), axis=-1).max(-1) * m.fps
    fastest = np.concatenate([fastest[:1], fastest])
    tilt, pitch = angles(R)
    n_min = max(1, int(round(min_duration * m.fps)))
    planted = (fastest < still) & (low - floor[:, None] < contact)
    planted = np.stack([_sustained(planted[:, k], n_min) for k in range(F)], 1)
    stance = planted & (tilt <= max_tilt_deg)

    # weight: 1 inside a stance, ramping down towards the frames outside it (not at the clip's ends)
    ramp = max(1, int(round(blend * m.fps)))
    w = np.zeros((T, F))
    for k in range(F):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], stance[:, k].astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            t = np.arange(a, b)
            d = np.minimum(t - a + 1 if a > 0 else np.inf, b - t if b < T else np.inf)
            w[a:b, k] = np.minimum(1.0, d / (ramp + 1))

    # unknowns: the leg joints (hip -> ankle, per foot), then the root height
    leg_joints = [j for _, _, joints in feet for j in joints]
    of_foot = [[leg_joints.index(j) for j in joints] for _, _, joints in feet]
    cols = [fk.col[j] for j in leg_joints]
    adr = np.array([model.jnt_qposadr[fk.jid[j]] for j in leg_joints])
    V = [model.jnt_dofadr[fk.jid[j]] for j in leg_joints] + [2]  # root z: free joint dof 2
    nJ = len(leg_joints)
    lo = np.array([fk.rng[j][0] for j in leg_joints])
    hi = np.array([fk.rng[j][1] for j in leg_joints])
    margin = np.radians(1.5)
    sigma = np.concatenate([np.full(nJ, np.radians(joint_sigma_deg)), [root_sigma]])
    s_pos, s_rot, s_sole, s_yaw = 1e-3, np.radians(0.5), 2e-3, np.radians(1.0)  # task tolerances
    rolls = [i for i, j in enumerate(leg_joints) if j in fk.rolls]
    comfort, s_comfort = np.radians(roll_comfort_deg), np.radians(1.0)
    up = np.array([0.0, 0.0, 1.0])

    delta = np.zeros((T, nJ + 1))
    limited = np.zeros((T, F), dtype=bool)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    qvel = np.zeros(model.nv)
    for t in np.flatnonzero((w > 0).any(1)):
        fk.set_pose(m.dof_pos[t], t)
        q0 = data.qpos.copy()
        mj.mj_kinematics(model, data)
        targets = []  # per foot: (position, rotation) of the foot body
        for k, (body, _, _) in enumerate(feet):
            p0, R0 = data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()
            if w[t, k] <= 0:
                targets.append((p0, R0))
                continue
            f0 = R0 @ axes[k][1]
            # level: the sole normal up (toe down: only the roll levelled) and the heel -> toe
            # axis keeping its heading
            n1 = up if f0[2] >= 0 else (up - f0[2] * f0) / np.linalg.norm(up - f0[2] * f0)
            f1 = f0 if f0[2] < 0 else f0 - f0[2] * up
            f1 = f1 - (f1 @ n1) * n1
            f1 /= np.linalg.norm(f1)
            nb, fb = axes[k]
            R1 = np.stack([f1, np.cross(n1, f1), n1], 1) @ np.stack([fb, np.cross(nb, fb), nb], 1).T
            fz = min(floor[t], low[t, k] + max_root_rise)  # a sunk foot comes up only so far
            p1 = np.array([p0[0], p0[1], fz - ((sole_pos[k] @ R1.T)[:, 2] - sole_rad[k]).min()])
            rv = Rotation.from_matrix(R1 @ R0.T).as_rotvec() * w[t, k]
            targets.append((p0 + w[t, k] * (p1 - p0), Rotation.from_rotvec(rv).as_matrix() @ R0))
        q = q0.copy()
        lo_b, hi_b = np.minimum(lo + margin, q0[adr]), np.maximum(hi - margin, q0[adr])  # never pushed into a limit
        for _ in range(iters):
            data.qpos[:] = q
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            rows, errs = [], []
            for k, (body, _, _) in enumerate(feet):
                mj.mj_jacBody(model, data, jacp, jacr, body)
                Jp, Jr = jacp[:, V], jacr[:, V]
                pb, Rb = data.xpos[body], data.xmat[body].reshape(3, 3)
                p1, R1 = targets[k]
                if w[t, k] <= 0:  # any other foot stays where it is
                    rows += [Jp / s_pos, Jr / s_rot]
                    errs += [(p1 - pb) / s_pos, _rot_err(R1, Rb) / s_rot]
                    continue
                rows += [Jp[:2] / s_pos, Jr[2:3] / s_yaw]  # ankle xy, heading
                errs += [(p1[:2] - pb[:2]) / s_pos, _rot_err(R1, Rb)[2:3] / s_yaw]
                z1 = p1[2] + (sole_pos[k] @ R1.T)[:, 2]  # sole point heights of the levelled foot on the floor
                for g, c in enumerate(sole_pos[k]):
                    o = Rb @ c
                    rows.append(((Jp[2] + Jr[0] * o[1] - Jr[1] * o[0]) / s_sole)[None])  # z of (Jp + Jr x o)
                    errs.append(np.array([(z1[g] - pb[2] - o[2]) / s_sole]))
            dev = np.concatenate([q[adr] - q0[adr], [q[2] - q0[2]]])
            rows.append(np.diag(1.0 / sigma))
            errs.append(-dev / sigma)
            for i in rolls:  # an ankle roll near its limit hands over to hip, knee and pelvis
                qc = np.clip(q[adr[i]], lo[i] + comfort, hi[i] - comfort)
                if abs(q[adr[i]] - qc) > 1e-9:
                    r = np.zeros(nJ + 1)
                    r[i] = 1.0 / s_comfort
                    rows.append(r[None])
                    errs.append(np.array([(qc - q[adr[i]]) / s_comfort]))
            lb = np.minimum(np.concatenate([lo_b - q[adr], [-max_root_drop - dev[-1]]]), 0.0)
            ub = np.maximum(np.concatenate([hi_b - q[adr], [max_root_rise - dev[-1]]]), 0.0)
            A, free, dx = np.vstack(rows), ub > lb, np.zeros(nJ + 1)  # a column its bounds pin stays put
            if free.any():
                dx[free] = lsq_linear(A[:, free], np.concatenate(errs), bounds=(lb[free], ub[free]), method="bvls").x
            dx = np.clip(dx, -0.1, 0.1)
            qvel[:] = 0.0
            qvel[V] = dx
            mj.mj_integratePos(model, q, qvel, 1.0)
            if np.abs(dx).max() < 1e-6:
                break
        at = (q[adr] <= lo_b + 1e-5) | (q[adr] >= hi_b - 1e-5)
        limited[t] = [bool(at[i].any()) for i in of_foot]
        delta[t] = np.concatenate([q[adr] - q0[adr], [q[2] - q0[2]]])

    delta = gaussian_filter1d(delta, 1.0, axis=0)
    dof = m.dof_pos.copy()
    dof[:, cols] = np.where(delta[:, :nJ] != 0.0, np.clip(m.dof_pos[:, cols] + delta[:, :nJ], lo, hi),
                            m.dof_pos[:, cols])  # frames far from a stance stay exactly as they were
    root = m.root_pos.copy()
    root[:, 2] += delta[:, -1]
    out = RobotMotion(name=m.name, joint_names=list(m.joint_names), root_pos=root,
                      root_quat=m.root_quat.copy(), dof_pos=dof, fps=m.fps, source=m.source, meta=dict(m.meta))

    P1, R1 = _FeetFK(out, robot).poses(dof)
    tilt1, pitch1 = angles(R1)
    low1 = P1[..., 2].min(-1)
    change = np.degrees(np.abs(dof[:, cols] - m.dof_pos[:, cols]))
    lift = (low1 - low)[w > 0]
    both = stance.all(1)
    sides = fk.sides

    def dist(x: np.ndarray) -> dict | None:
        return {"median": round(float(np.median(x)), 2), "p95": round(float(np.percentile(x, 95)), 2),
                "max": round(float(x.max()), 2)} if len(x) else None

    def median(x: np.ndarray) -> float | None:
        return round(float(np.median(x)), 2) if len(x) else None

    info = {
        "still_speed_mps": still,
        "contact_cm": round(100 * contact, 2),
        "max_tilt_deg": max_tilt_deg,
        "blend_s": blend,
        "frames_changed": int(((change > 0.1).any(1) | (np.abs(delta[:, -1]) > 1e-3)).sum()),
        "stance_pct": {s: round(100 * float(stance[:, k].mean()), 1) for k, s in enumerate(sides)},
        # medians over the stance frames, + = toe up
        "stance_pitch_deg": {s: {"before": median(pitch[stance[:, k], k]), "after": median(pitch1[stance[:, k], k])}
                             for k, s in enumerate(sides)},
        "stance_tilt_deg": {"before": dist(tilt[stance]), "after": dist(tilt1[stance])},
        "too_tilted_frames": int((planted & ~stance).sum()),
        "joint_limit_frames": int(limited.any(1).sum()),
        "leg_change_deg": {"rmse": round(float(np.sqrt((change ** 2).mean())), 2), "max": round(float(change.max()), 2)},
        # lowest sole point, after - before (the ankle-only pass lifted heels 0.5-1.9 cm)
        "sole_lift_cm": {"mean": round(100 * float(lift.mean()), 2) if len(lift) else 0.0,
                         "max": round(100 * float(lift.max()), 2) if len(lift) else 0.0},
        "root_drop_cm": {"mean": round(-100 * float(delta[(w > 0).any(1), -1].mean()), 2) if (w > 0).any() else 0.0,
                         "max": round(max(0.0, -100 * float(delta[:, -1].min())), 2)},
        # both feet standing: height difference of their lowest sole points
        "two_feet_height_diff_cm": {"before": dist(100 * np.abs(low[both, 0] - low[both, 1])) if F == 2 else None,
                                    "after": dist(100 * np.abs(low1[both, 0] - low1[both, 1])) if F == 2 else None},
    }
    out.meta = {**m.meta, "foot_flat": info}
    return out, info


# Self-collision repair (separate_self_collisions): the hands and feet whose collision geometry
# is only soles or nothing collide through their visual meshes there too. The G1 model's hands
# collide with nothing and its feet only through four 5 mm sole spheres, so a hand inside a
# thigh or feet through each other went unseen.
SELF_MESH_MAX_PRIMITIVES = 1  # a hand / foot with more non-sole collision geoms than this keeps its own
# The trunk and a shoulder link: their hulls overlap up to ~2.3 cm in ordinary poses, so an
# upper arm in the torso counts only deeper than this.
SELF_SHOULDER_DEPTH = 0.025


def _self_mesh_bodies(prof) -> list[int]:
    """Hand and foot bodies (robot_profile) whose visual meshes stand in for missing collision
    geometry in the self-collision repair."""
    model, parts = prof.model(), prof.parts
    soles = {g for s in SIDES for g in parts.sole_geoms[s]}
    out = []
    for b in [parts.arms[s].tip_body for s in SIDES] + [parts.legs[s].end_body for s in SIDES]:
        own = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b
               and (model.geom_contype[g] or model.geom_conaffinity[g]) and g not in soles]
        if len(own) <= SELF_MESH_MAX_PRIMITIVES:
            out.append(b)
    return out


class _SelfCollisionModel:
    """The robot model where every robot collision geom collides with every other, the hand and
    foot meshes (_self_mesh_bodies) included (MuJoCo collides their convex hulls), posed at the
    frames of a motion."""

    def __init__(self, m: RobotMotion, robot: str):
        import mujoco as mj

        self.mj = mj
        prof = profile(robot)
        self.parts = prof.parts
        # compiled with those meshes colliding: MuJoCo builds the convex hull of a mesh only
        # for geoms that collide when the model is compiled
        spec = prof.spec()
        names = {prof.body(b) for b in _self_mesh_bodies(prof)}
        for name in names:
            body = spec.body(name)
            for g in body.geoms if body is not None else ():
                if g.type == mj.mjtGeom.mjGEOM_MESH:
                    g.contype, g.conaffinity = 1, 1
        self.model = model = spec.compile()
        robot_geom = (model.geom_bodyid > 0) & ((model.geom_contype > 0) | (model.geom_conaffinity > 0))
        model.geom_contype[:] = np.where(robot_geom, 1, 0)
        model.geom_conaffinity[:] = np.where(robot_geom, 1, 0)
        self.data = mj.MjData(model)
        self.m = m
        self.names = robot_joint_names(model)
        self.col = {n: i for i, n in enumerate(m.joint_names)}
        jid = {n: mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n) for n in self.names}
        self.qadr = {n: model.jnt_qposadr[jid[n]] for n in self.names}
        self.dadr = {n: model.jnt_dofadr[jid[n]] for n in self.names}
        lo, hi = robot_joint_ranges(model)
        self.rng = {n: (lo[i], hi[i]) for i, n in enumerate(self.names)}
        self.body = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
        of_body = {}
        for n in self.names:
            of_body.setdefault(int(model.jnt_bodyid[jid[n]]), []).append(n)
        self.ancestors, self.chain = [], []  # per body: bodies above it; hinge joints from it to the root
        for b in range(model.nbody):
            up, js, x = set(), set(), b
            while x > 0:
                js.update(of_body.get(x, ()))
                x = int(model.body_parentid[x])
                up.add(x)
            self.ancestors.append(up)
            self.chain.append(js)

    def pose(self, dof_row: np.ndarray, t: int) -> None:
        q = self.model.qpos0.copy()
        q[:3], q[3:7] = self.m.root_pos[t], self.m.root_quat[t]
        for n in self.names:
            if n in self.col:
                q[self.qadr[n]] = dof_row[self.col[n]]
        self.data.qpos[:] = q
        self.mj.mj_kinematics(self.model, self.data)

    def contacts(self, depth: float) -> list:
        """Robot-robot contacts deeper than ``depth`` at the posed frame, (body 1, body 2, point,
        normal from 1 to 2, distance). Left out, as they touch by design: siblings, bodies of one
        limb (a hand and its wrist), the trunk with a hip link, and the trunk with a shoulder link
        unless deeper than SELF_SHOULDER_DEPTH. The trunk against a forearm, hand, knee or foot counts."""
        model, data = self.model, self.data
        self.mj.mj_collision(model, data)
        out = []
        for c in data.contact[:data.ncon]:
            if c.dist > -depth:
                continue
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if model.body_parentid[b1] == model.body_parentid[b2]:
                continue
            if any(b1 in h and b2 in h for h in self.parts.hand_bodies.values()):  # fingers / palm of one hand
                continue
            if b1 in self.ancestors[b2] or b2 in self.ancestors[b1]:
                top, low = (b1, b2) if b1 in self.ancestors[b2] else (b2, b1)
                if self.part(top) != "trunk":
                    continue
                reg = self.parts.region.get(low)
                if reg is None:  # trunk against trunk (waist, neck, head)
                    continue
                if reg[2] == "upper" and (reg[1] == "leg" or c.dist > -max(depth, SELF_SHOULDER_DEPTH)):
                    continue  # a hip link always, a shoulder / upper arm link unless deep
            out.append((b1, b2, c.pos.copy(), c.frame[:3].copy(), float(c.dist)))
        return out

    def part(self, b: int) -> str:
        """"arm" / "leg" / "trunk" (robot_profile: the limb subtrees)."""
        reg = self.parts.region.get(b)
        return reg[1] if reg else "trunk"

    def side(self, b: int) -> str | None:
        reg = self.parts.region.get(b)
        return reg[0] if reg else None


def separate_self_collisions(m: RobotMotion, robot: str = "unitree_g1", target: float = 0.015,
                             arm_cap_deg: float = 25.0, leg_cap_deg: float = 10.0, smooth_s: float = 0.1,
                             spread_s: float = 0.1, leg_fade_s: float = 0.2, rounds: int = 8,
                             iters: int = 12) -> tuple[RobotMotion, dict]:
    """Push apart robot parts that go through each other; returns the motion and a summary.

    Every frame is checked with MuJoCo collision on the robot model where all collision
    geoms collide (as retarget_quality measures self-collision), the hand and foot meshes too
    (_SelfCollisionModel). For each contact deeper than ``target`` a damped least-squares step
    moves the two bodies apart along the contact normal, with only the joints allowed for that pair:
    - an arm (or hand) against anything: that arm's shoulder and elbow joints (both arms when
      they touch each other); not the wrists, which 23-DoF consumers (GMT's G1) fix, so a
      separation made with them would be undone there;
    - leg against leg: hip roll and yaw (ankle roll too for the feet) of a leg whose foot is
      not standing (slowest sole point slower than 0.3 m/s within 3 cm of the floor);
    - nothing else moves: not the root, the waist, or a standing foot's leg.
    Each joint stays within ``arm_cap_deg`` / ``leg_cap_deg`` of its own angle and its range.
    The changes are spread over +-``spread_s`` (keeping the largest), smoothed over
    ``smooth_s``, faded out over ``leg_fade_s`` towards a standing foot, then the clip is
    checked again; frames still too deep get up to ``rounds`` rounds. Afterwards
    - a moving foot never ends lower than it was or than 2 cm above the floor, whichever is
      lower (swing clearance runs before this pass): that leg's change is scaled back there;
    - frames the spreading left deeper than they were (fast, twisted motion) get their own
      pose back, tapered, and are counted in ``frames_made_deeper``.
    What stays deeper than the target is reported per pair, in frames (``unresolved_pairs``):
    knees touching with both feet down, a thigh in the torso, a joint at its cap.
    ``target`` 1.5 cm leaves the convex hulls touching a little (they are larger than the
    links); 0 gives a reference physics replays with self-collision on can follow without the
    limbs pushing on each other.

    Why: hands and wrists went 1-4 cm (up to 7.5) into the hip housings in 80-90 % of
    colliding frames, real overlaps of the link meshes; in physics with self-collision off (the
    Isaac replay) the limbs pass through each other, with it on stiff PD tracking jams.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d, maximum_filter1d, minimum_filter1d

    from .analysis import SLIDE_SPEED, floor_track, slowest_sole_speed

    T = m.num_frames
    if T < 2:
        return m, {}
    t0 = time.perf_counter()
    S = _SelfCollisionModel(m, robot)
    mj = S.mj
    prof = profile(robot)
    parts = prof.parts
    legs = [prof.leg_joints(s) for s in SIDES]
    sides = list(SIDES)
    # joints the repair may move: an arm's shoulder and elbow joints (not the wrists); between
    # two legs, a free leg's hip abduction and twist, and the ankle roll for foot against foot
    arm_joints = {prof.joint(j) for s in SIDES for j in [*parts.arms[s].proximal, parts.arms[s].bend]}
    leg_free = {s: {prof.joint(j) for j in (parts.legs[s].abduction, parts.legs[s].twist_joint) if j is not None}
                for s in SIDES}
    leg_roll = {s: prof.joint(parts.legs[s].distal_roll) for s in SIDES if parts.legs[s].distal_roll is not None}
    foot_bodies = {parts.legs[s].end_body for s in SIDES}
    leg_names = {n for js in legs for n in js}
    standing = np.zeros((T, len(legs)), dtype=bool)
    fk = _FeetFK(m, robot)
    if fk.feet:
        P = fk.poses(m.dof_pos)[0]
        low, speed = P[..., 2].min(-1), slowest_sole_speed(P, m.fps)
        floor = floor_track(low, speed, m.fps)
        standing = (speed < SLIDE_SPEED) & (low - floor[:, None] < 0.03)
        lowest_ok = np.minimum(low, floor[:, None] + 0.02)  # a moving foot ends no lower than this
    nfade = max(1.0, leg_fade_s * m.fps + 1)
    leg_w = np.stack([np.clip(distance_transform_edt(~standing[:, k]) / nfade, 0, 1) if standing[:, k].any()
                      else np.ones(T) for k in range(len(legs))], 1)
    leg_cols = [[S.col[j] for j in joints if j in S.col] for joints in legs]
    cap = np.array([np.radians(leg_cap_deg if n in leg_names else arm_cap_deg) for n in m.joint_names])
    lo = np.array([S.rng.get(n, (-np.inf, np.inf))[0] for n in m.joint_names])
    hi = np.array([S.rng.get(n, (-np.inf, np.inf))[1] for n in m.joint_names])
    q0, dof = m.dof_pos, m.dof_pos.copy()
    jacp1, jacp2, jacr = np.zeros((3, S.model.nv)), np.zeros((3, S.model.nv)), np.zeros((3, S.model.nv))
    spread = int(round(spread_s * m.fps))
    deep = -target - 5e-4  # deeper than the target (by more than the solver's 0.5 mm landing)

    def foot(b: int) -> bool:  # the foot body or a body fixed below it
        while b > 0 and b not in foot_bodies and not S.model.body_jntnum[b]:
            b = int(S.model.body_parentid[b])
        return b in foot_bodies

    def allowed(b1: int, b2: int, free: list[str]) -> list[str]:
        out = []
        for j in S.chain[b1] ^ S.chain[b2]:  # the joints that move one body against the other
            if j not in S.col:
                continue
            if j in arm_joints:
                out.append(j)
            elif S.part(b1) == S.part(b2) == "leg":
                s = next((x for x in free if j in leg_free[x] or j == leg_roll.get(x)), None)
                if s is not None and (j in leg_free[s] or (foot(b1) and foot(b2))):
                    out.append(j)
        return out

    def deepest(d: np.ndarray) -> np.ndarray:
        out = np.zeros(T)
        for t in range(T):
            S.pose(d[t], t)
            out[t] = min((c[4] for c in S.contacts(0.0)), default=0.0)
        return out

    def sole_heights(d: np.ndarray, frames: np.ndarray) -> np.ndarray:
        out = np.empty((len(frames), len(fk.feet)))
        for i, t in enumerate(frames):
            fk.set_pose(d[t], t)
            mj.mj_kinematics(fk.model, fk.data)
            for k, (_, soles, _) in enumerate(fk.feet):
                out[i, k] = sole_world(fk.data, soles)[:, 2].min()
        return out

    worst = before = deepest(dof)
    done = 0
    for _ in range(rounds):
        todo = np.flatnonzero(worst < deep)
        if not len(todo):
            break
        done += 1
        new = dof.copy()
        for t in todo:
            free = [s for k, s in enumerate(sides) if not standing[t, k]]
            row = dof[t].copy()
            for _ in range(iters):
                S.pose(row, t)
                cs = S.contacts(0.999 * target)
                if not cs:
                    break
                mj.mj_comPos(S.model, S.data)
                rows, used = [], set()
                for b1, b2, p, n, dist in cs:
                    js = allowed(b1, b2, free)
                    if not js:
                        continue
                    mj.mj_jac(S.model, S.data, jacp1, jacr, p, b1)
                    mj.mj_jac(S.model, S.data, jacp2, jacr, p, b2)
                    rows.append((n @ (jacp2 - jacp1), -target - dist, set(js)))
                    used.update(js)
                if not rows:
                    break
                js = sorted(used)
                A = np.array([[g[S.dadr[j]] if j in ok else 0.0 for j in js] for g, _, ok in rows])
                e = np.array([x for _, x, _ in rows])
                dq = np.clip(A.T @ np.linalg.solve(A @ A.T + 1e-3 * np.eye(len(e)), e), -0.05, 0.05)
                for j, d in zip(js, dq):
                    c = S.col[j]
                    row[c] = np.clip(np.clip(row[c] + d, q0[t, c] - cap[c], q0[t, c] + cap[c]), *S.rng[j])
            new[t] = row
        delta = new - dof  # spread each change (keeping the largest) so smoothing leaves the peak
        delta = (maximum_filter1d(np.maximum(delta, 0.0), 2 * spread + 1, axis=0)
                 + minimum_filter1d(np.minimum(delta, 0.0), 2 * spread + 1, axis=0))
        delta = gaussian_filter1d(delta, smooth_s * m.fps, axis=0)
        for k, cols in enumerate(leg_cols):  # never a standing foot's leg, fading in and out around it
            delta[:, cols] *= leg_w[:, k, None]
        dof = np.clip(np.clip(dof + delta, q0 - cap, q0 + cap), lo, hi)
        worst = deepest(dof)

    # a moving foot may not end lower than lowest_ok: scale that leg's change back where it would
    held = np.zeros(T, dtype=bool)
    if done and fk.feet:
        scale = np.ones((T, len(legs)))
        for k, cols in enumerate(leg_cols):
            bad = np.flatnonzero(sole_heights(dof, np.arange(T))[:, k] < lowest_ok[:, k] - 1e-3)
            for s in (0.75, 0.5, 0.25, 0.0):
                if not len(bad):
                    break
                trial = dof.copy()
                trial[np.ix_(bad, cols)] = q0[np.ix_(bad, cols)] + s * (dof - q0)[np.ix_(bad, cols)]
                scale[bad, k] = s
                bad = bad[sole_heights(trial, bad)[:, k] < lowest_ok[bad, k] - 1e-3]
            scale[:, k] = gaussian_filter1d(minimum_filter1d(scale[:, k], 7), 1.5)
            held |= scale[:, k] < 1.0 - 1e-6
            dof[:, cols] = q0[:, cols] + scale[:, k, None] * (dof - q0)[:, cols]
        if held.any():
            worst = deepest(dof)
    # frames the spreading left deeper than they were get their own pose back (tapered)
    for _ in range(3):
        worse = (worst < deep) & (worst < np.minimum(before, -target) - 0.01)
        if not worse.any():
            break
        keep = 1.0 - np.clip(2.0 * gaussian_filter1d(maximum_filter1d(worse.astype(float), 2 * spread + 1),
                                                     smooth_s * m.fps), 0.0, 1.0)
        dof = q0 + (dof - q0) * keep[:, None]
        worst = deepest(dof)
    unresolved: dict = {}  # pairs still deeper than the target, in frames
    for t in np.flatnonzero(worst < deep):
        S.pose(dof[t], t)
        for key in {" / ".join(sorted((S.body[b1], S.body[b2]))) for b1, b2, *_ in S.contacts(-deep)}:
            unresolved[key] = unresolved.get(key, 0) + 1

    change = np.degrees(np.abs(dof - q0))
    changed = (change > 0.1).any(1)
    info = {
        "target_cm": round(100 * target, 2),
        "rounds": done,
        "frames_changed": int(changed.sum()),
        # frames with robot parts (hands and feet included) deeper in each other than the target / than 3 cm
        "frames_deeper_than_target": {"before": int((before < deep).sum()), "after": int((worst < deep).sum())},
        "frames_deeper_than_3cm": {"before": int((before < -0.03).sum()), "after": int((worst < -0.03).sum())},
        "deepest_cm": {"before": round(max(0.0, -100 * float(before.min())), 2),
                       "after": round(max(0.0, -100 * float(worst.min())), 2)},
        "frames_made_deeper": int(((worst < before - 0.01) & (worst < deep)).sum()),
        "frames_leg_held_by_floor": int(held.sum()),
        "joint_change_deg": {"max": round(float(change.max()), 2),
                             "rms_changed_frames": round(float(np.sqrt((change[changed] ** 2).mean())), 2)
                             if changed.any() else 0.0},
        "unresolved_pairs": dict(sorted(unresolved.items(), key=lambda kv: -kv[1])[:5]),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    out = RobotMotion(name=m.name, joint_names=list(m.joint_names), root_pos=m.root_pos.copy(),
                      root_quat=m.root_quat.copy(), dof_pos=dof, fps=m.fps, source=m.source,
                      meta={**m.meta, "self_collision": info})
    return out, info


def _retarget_fingers(motion: RobotMotion, path: str, fmt: str, up_axis: str, clip: HumanClip, prof) -> dict:
    """retlens.fingers.retarget_fingers on the file's full skeleton (the IK clip has no finger joints): its info,
    with the new motion under "_motion". The skeleton is read with every frame and offset by the frames the clip
    dropped, so frame i of the motion pairs with the clip's."""
    from .fingers import VERSION, retarget_fingers

    try:
        if fmt == "fbx":
            from .io.fbx import load_fbx

            human = load_fbx(path, drop_tpose=False)
        elif fmt in ("tpose", "lafan1", "nokov"):
            from .io.bvh import load_bvh

            human = load_bvh(path, up_axis=up_axis, drop_tpose=False)
        else:  # AMASS SMPL-X is read as its body only (retlens.io.smpl)
            return {"version": VERSION, "fingers": {}, "notes": ["SMPL-X는 몸 관절만 읽어 손가락을 따르지 않음"]}
        dropped = int(clip.info.get("dropped_leading_frames") or 0)
        if dropped:
            from dataclasses import replace

            human = replace(human, positions=human.positions[dropped:])
        out, info = retarget_fingers(motion, human, prof)
    except Exception as e:  # the body's retarget stands without them
        return {"version": VERSION, "fingers": {}, "error": f"{type(e).__name__}: {e}"}
    return {**(info or {}), "_motion": out}


def retarget_file(path: str, robot: str = "unitree_g1", fmt: str = "auto", fps: float | None = 30.0,
                  up_axis: str = "y", ref: str | int = "auto", smpl_model_dir: str | None = None,
                  velocity_limit: bool = False, smooth_hz: float = 0.0, swing_clearance: float = 0.0,
                  foot_flat: bool = False, self_collision: bool = False, log=print,
                  optimize: bool = False) -> tuple[RobotMotion, dict]:
    """Retarget one human motion file. Returns the robot motion and a provenance dict.

    smooth_hz > 0 low-passes the result (:func:`smooth_motion`); 6 Hz is the tested
    setting. foot_flat then stands feet that stand still flat on the floor with the legs and
    pelvis height (:func:`flatten_stance_feet`), swing_clearance > 0 (meters) lifts swing feet that
    skim the floor (:func:`ensure_swing_clearance`), optimize moves every frame a little towards the 데이터 품질
    criteria (retlens.quality_opt), and self_collision pushes apart robot parts that go through each other, last
    (:func:`separate_self_collisions`). velocity_limit is GMR's own option: joint
    speeds of 3 pi rad/s over each IK iteration's model timestep (2 ms), not over the frame, so
    the IK falls behind fast motions (CMU 143_11: up to 34 deg, mean 1.1 deg off). It did nothing
    until 2026-10-28: the vendored GMR passed its limits to mink in the wrong argument.
    """
    log = log or (lambda *_: None)
    prof = profile(robot)
    notes = []
    fmt = detect_format(path) if fmt == "auto" else fmt
    if fmt in FIXED_CONFIG_FORMATS and not prof.builtin:
        # their skeletons have no T-pose to derive a config from (LAFAN1's rest pose has every bone
        # along one axis), and GMR's tuned configs are the G1's
        raise ValueError(f"{fmt} input retargets only to the Unitree G1 (GMR's tuned config; its reference pose "
                         f"is not a T-pose); for {prof.name} use a BVH / FBX with a T-pose, or AMASS SMPL-X")
    config, ground, cfg_info = None, 0.0, {}
    if fmt in ("tpose", "fbx", "smplx"):
        if fmt == "tpose":
            clip = load_bvh_tpose(path, up_axis=up_axis, ref=ref, fps=fps)
        elif fmt == "fbx":
            clip = load_fbx_tpose(path, ref=ref, fps=fps)
        else:
            clip = load_smplx_tpose(path, smpl_model_dir, fps=fps)
        config, ground, cfg_info = derive_tpose_config(robot, clip)
        src_human = f"{fmt}_derived"
    elif fmt in ("lafan1", "nokov"):
        clip = load_bvh_gmr(path, fmt, fps=fps)
        src_human = f"bvh_{fmt}"
    elif fmt == "smplx-gmr":
        clip = load_smplx_gmr(path, smpl_model_dir, fps=fps)
        src_human = "smplx"
    else:
        raise ValueError(f"unknown format {fmt!r}")
    log(f"{os.path.basename(path)}: {fmt}, {len(clip.frames)} frames @ {clip.fps:g} fps -> {prof.name}")
    if smooth_hz and smooth_hz >= 0.5 * clip.fps:  # smooth_motion's check, before the IK rather than after it
        raise ValueError(f"cutoff {smooth_hz} Hz must be below Nyquist ({0.5 * clip.fps:g} Hz at {clip.fps:g} fps)")
    t0 = time.perf_counter()
    qpos, track = run_gmr(clip, robot, src_human, config, ground, velocity_limit, log=log)
    elapsed = time.perf_counter() - t0

    name = os.path.splitext(os.path.basename(path))[0]
    model = prof.model()
    joints = robot_joint_names(model)
    motion = qpos_to_motion(qpos, joints, clip.fps, name, os.path.abspath(path))
    resid = position_residuals(model, qpos, track)
    fingers = None
    if prof.has_fingers():  # a hand with jointed fingers follows the person's (retlens.fingers); before the smoothing
        fingers = _retarget_fingers(motion, path, fmt, up_axis, clip, prof)
        motion = fingers.pop("_motion", motion)
    smoothing = None
    if smooth_hz and smooth_hz > 0:
        smoothed = smooth_motion(motion, smooth_hz, limits=robot_joint_ranges(model))
        if smoothed is motion:  # under 4 frames: nothing to filter
            notes.append(f"{motion.num_frames}프레임뿐이라 부드럽게 하지 않음 (4프레임 이상 필요)")
        else:
            motion = smoothed
            smoothing = {**motion.meta["smoothing"], "ik_position_residual_before": resid}
            resid = position_residuals(model, np.concatenate([motion.root_pos, motion.root_quat, motion.dof_pos], 1),
                                       track)
    human = None
    if swing_clearance or optimize:  # the person's ankles: the swing correction lifts no foot higher than they lifted
        # theirs; 품질 최적화 follows the person's limbs and standing feet
        try:
            from .compare import load_skeleton

            human = load_skeleton(path, "smplx" if fmt.startswith("smplx") else fmt, smpl_model_dir, props=False)
        except Exception as e:
            notes.append(f"사람 스켈레톤을 읽지 못해 스윙 발 보정이 사람 발 높이를 보지 않고 품질 최적화를 하지 않음 "
                         f"({type(e).__name__}: {e})")

    def residual(mo):
        return position_residuals(model, np.concatenate([mo.root_pos, mo.root_quat, mo.dof_pos], 1), track)

    motion, corr, resid = apply_corrections(motion, robot, foot_flat, swing_clearance, self_collision, human=human,
                                            residual=residual, resid=resid, optimize=optimize)
    flat, clearance, separation = corr["foot_flat"], corr["swing_clearance"], corr["self_collision"]
    if fingers and fingers.get("fingers"):  # how far they bend in the end (after the smoothing; the corrections
        col = {n: i for i, n in enumerate(motion.joint_names)}  # move no finger)
        for fs in fingers["fingers"].values():
            for f in fs.values():
                f["max_deg"] = [round(float(np.degrees(np.abs(motion.dof_pos[:, col[n]]).max())), 1) for n in f["joints"]]
    info = {
        "source": os.path.abspath(path),
        "source_format": fmt,
        "robot": prof.key if prof.builtin else prof.name,
        "robot_ident": prof.ident,
        "retargeter": gmr_version(),
        "fps": clip.fps,
        "frames": len(qpos),
        "human_height_m": None if clip.height_m is None else round(clip.height_m, 3),
        **{k: v for k, v in clip.info.items() if not k.startswith("_")},
        **cfg_info,
        "ik_position_residual": resid,
        "smoothing": smoothing,
        "foot_flat": flat,
        "swing_clearance": clearance,
        "self_collision": separation,
        "optimize": corr["optimize"],
        "fingers": fingers,
        "ik_seconds": round(elapsed, 1),
        "root_quat": "wxyz",
    }
    if notes:
        info["notes"] = notes
    if config is not None:
        info["ik_config"] = config
    motion.meta = {"format": "retarget", **info}
    return motion, info
