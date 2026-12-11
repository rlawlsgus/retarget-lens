"""Motion videos drawn with MuJoCo (동영상 저장): the robot on its own model (any robot RetLens draws), the human
skeleton beside it at the robot's size, and a caption (the clip, the time, the labels under way, the problems).

    runner = VideoRunner()
    job = runner.request(VideoSpec(title="02_01", robot=motion, model=profile.mjcf, ...), "videos/02_01.mp4")
    job.state, job.stage, job.progress   # "running", "렌더링", 0.4
    job.result                           # the .mp4 (a .gif when there is no ffmpeg), once done

One worker thread makes one video at a time. MuJoCo draws about 200 frames a second at 1280x720 on a desktop GPU,
so a clip takes seconds, not the minute an Isaac Sim start takes. The MP4 is written by ffmpeg (on PATH, or
C:\\ffmpeg\\bin); without it a smaller GIF of the first VIDEO_GIF_MAX_S seconds is written instead. A video that
already exists is returned as is: its name holds video_key, a hash of everything drawn.

Isaac Sim recordings (retlens/physics_runner.py, tools/isaac_replay.py) are a developer option (환경 설정 > 개발용).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .motion import RobotMotion, SkeletonMotion
from .physics_runner import PhysicsJob, motion_key
from .settings import find_ffmpeg  # noqa: F401  (re-exported)

VIDEO_VERSION = 1  # bump when what a video shows changes: older files are made again
SIZE = (720, 1280)  # height, width
FPS = 30.0
GIF_SIZE = (270, 480)
GIF_FPS = 10.0
VIDEO_GIF_MAX_S = 120.0  # a GIF keeps every frame in memory until it is written
HUMAN_RGBA = (0.25, 0.55, 1.0, 1.0)
JOINT_RGBA = (0.95, 0.8, 0.35, 1.0)
FALL_SHOWN_S = 1.0  # a fall (an instant) stays in the caption this long


class Cancelled(Exception):
    pass


_ENCODERS: dict[str, list[str]] = {}


def _encoder(ffmpeg: str) -> list[str]:
    """H.264 arguments this ffmpeg can write: libx264, else Windows' own encoder, else MPEG-4 part 2."""
    if ffmpeg not in _ENCODERS:
        try:
            out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        names = {ln.split()[1] for ln in out.splitlines() if len(ln.split()) > 1 and ln.startswith(" V")}
        _ENCODERS[ffmpeg] = (["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"] if "libx264" in names else
                             ["-c:v", "h264_mf", "-b:v", "6M"] if "h264_mf" in names else
                             ["-c:v", "mpeg4", "-q:v", "3"])
    return _ENCODERS[ffmpeg]


@dataclass
class VideoSpec:
    """What one video shows. robot: the motion drawn (a physics result too); ref: the motion the human was
    retargeted to (where the skeleton stands and how it is scaled; default robot)."""
    title: str
    robot: RobotMotion
    model: str  # the robot's MJCF / URDF (retlens.robot_profile)
    model_digest: str = ""
    what: str = "기구학 재생"  # caption: how the robot moves
    human: SkeletonMotion | None = None
    ref: RobotMotion | None = None
    labels: object = None  # retlens.motion_labels.MotionLabels (at(t))
    problems: dict = field(default_factory=dict)  # {kind: [(start_s, end_s)]}, retlens.app.scene.problems
    problem_names: dict = field(default_factory=dict)  # kind -> Korean name


def video_key(spec: VideoSpec, size=SIZE, fps: float = FPS) -> str:
    """Hash of everything a video shows (its file name holds it)."""
    h = hashlib.sha1(json.dumps([VIDEO_VERSION, list(size), fps, spec.title, spec.what, spec.model_digest or
                                 os.path.basename(spec.model)]).encode())
    h.update(motion_key(spec.robot, -1.0).encode())
    if spec.ref is not None and spec.ref is not spec.robot:
        h.update(motion_key(spec.ref, -1.0).encode())
    if spec.human is not None:
        h.update(np.ascontiguousarray(spec.human.positions, dtype=np.float32).tobytes())
        h.update(json.dumps([spec.human.fps, list(map(int, spec.human.parents))]).encode())
    segs = getattr(spec.labels, "segments", None) or []
    h.update(json.dumps([[s.track, s.label, round(s.start, 4), round(s.end, 4)] for s in segs]).encode())
    h.update(json.dumps({k: [[round(a, 4), round(b, 4)] for a, b in v] for k, v in sorted(spec.problems.items())},
                        ensure_ascii=False).encode())
    return h.hexdigest()[:12]


# ------------------------------------------------------------------------------------------------ drawing
def _scene_model(path: str):
    """The robot's kinematic model (retlens.robot_profile.kinematic_spec) with a floor, a sky and a light when it
    has none, and only the geometry the window draws visible (group 5 holds the rest: collision shapes)."""
    import mujoco as mj

    from .robot_profile import kinematic_spec

    spec = kinematic_spec(path)
    wb = spec.worldbody
    if not any(g.type == mj.mjtGeom.mjGEOM_PLANE for g in wb.geoms):
        spec.add_texture(name="_rl_grid", type=mj.mjtTexture.mjTEXTURE_2D, builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
                         width=512, height=512, rgb1=[0.33, 0.35, 0.38], rgb2=[0.27, 0.29, 0.31],
                         mark=mj.mjtMark.mjMARK_EDGE, markrgb=[0.45, 0.47, 0.5])
        mat = spec.add_material(name="_rl_floor", texrepeat=[1, 1], texuniform=True, reflectance=0.1)
        mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "_rl_grid"
        wb.add_geom(name="_rl_floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="_rl_floor",
                    contype=0, conaffinity=0)
    if not any(t.type == mj.mjtTexture.mjTEXTURE_SKYBOX for t in spec.textures):
        spec.add_texture(name="_rl_sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                         width=512, height=3072, rgb1=[0.86, 0.89, 0.93], rgb2=[0.55, 0.6, 0.68])
    if not spec.lights:
        wb.add_light(pos=[0, 0, 5], dir=[0.3, 0.3, -1], type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
                     diffuse=[0.7, 0.7, 0.7])
    model = spec.compile()
    model.vis.global_.offheight = max(model.vis.global_.offheight, SIZE[0])
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, SIZE[1])
    robot = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) != 0]
    visual = {g for g in robot if not model.geom_contype[g] and not model.geom_conaffinity[g]}
    with_visual = {int(model.geom_bodyid[g]) for g in visual}
    for g in robot:  # as retlens.app.mjcf_draw.MjcfDrawing picks them
        if g not in visual and int(model.geom_bodyid[g]) in with_visual:
            model.geom_group[g] = 5
        elif model.geom_group[g] == 5:
            model.geom_group[g] = 4
    return model


def _font(size: int):
    from PIL import ImageFont

    for f in (r"C:\Windows\Fonts\malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        if os.path.isfile(f):
            return ImageFont.truetype(f, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _caption_lines(spec: VideoSpec, t: float, dur: float) -> list[tuple[str, tuple]]:
    dark, red = (20, 20, 20), (205, 30, 20)
    lines = [(f"{spec.title}    {t:6.2f} / {dur:.2f} s", dark),
             ("로봇: " + spec.what + ("    |    파란 뼈대: 사람 모션 (로봇 크기)" if spec.human is not None else ""), dark)]
    if spec.labels is not None:
        now = [s for s in spec.labels.at(t) if s.label]
        if now:
            lines.append(("라벨: " + "  ·  ".join(f"{s.track}: {s.label}" if s.track else s.label for s in now), dark))
    bad = [spec.problem_names.get(k, k) for k, spans in spec.problems.items()
           if any(a <= t < b or (a == b and a <= t < a + FALL_SHOWN_S) for a, b in spans)]
    if bad:
        lines.append(("문제: " + ", ".join(bad), red))
    return lines


def render(spec: VideoSpec, out: str, progress: Callable[[str, float], None] | None = None,
           cancelled: Callable[[], bool] | None = None, size=SIZE, fps: float = FPS) -> str:
    """Draw the video to out (.mp4; .gif beside it without ffmpeg). Returns the file written."""
    import mujoco as mj
    from PIL import Image, ImageDraw

    from . import analysis, objects
    from .rotations import quat_to_matrix

    progress = progress or (lambda *_: None)
    cancelled = cancelled or (lambda: False)
    progress("준비", 0.0)
    model = _scene_model(spec.model)
    data = mj.MjData(model)
    free = next((j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE), None)
    root_adr = None if free is None else int(model.jnt_qposadr[free])
    pairs = []  # (qpos address, motion column)
    for i, name in enumerate(spec.robot.joint_names):
        j = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        if j >= 0 and model.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
            pairs.append((int(model.jnt_qposadr[j]), i))
    adr = np.array([a for a, _ in pairs], dtype=int)
    col = np.array([c for _, c in pairs], dtype=int)

    robot, ref = spec.robot, spec.ref if spec.ref is not None else spec.robot
    dur = robot.duration
    n = max(1, int(np.floor(dur * fps + 1e-9)) + 1)
    t = np.arange(n) / fps
    pos, quat = analysis.sample_root(robot, t)
    dof = analysis.sample_dof(robot, t) if len(robot.joint_names) else np.zeros((n, 0))
    stand = float(np.nanmedian(ref.root_pos[:, 2])) if ref.num_frames else 0.8
    stature = max(1.7 * stand, 0.5)  # about the robot's height (a G1's pelvis stands at 0.79 m of its 1.32 m)
    x0 = quat_to_matrix(ref.root_quat[0])[:, 0]
    yaw0 = float(np.arctan2(x0[1], x0[0]))
    human = H = bones = None
    if spec.human is not None and spec.human.num_frames:
        human = spec.human
        left = np.array([-np.sin(yaw0), np.cos(yaw0), 0.0]) * 0.7 * stature  # the skeleton stands on the robot's left
        idx = np.clip(np.round(t * human.fps).astype(int), 0, human.num_frames - 1)
        H = objects.human_to_robot(human.positions[idx], objects.human_scale(human, ref), objects.anchor(human),
                                   ref.root_pos[0]) + left
        b = human.meta.get("bones", []) if human.kind == "markers" else human.bones()
        bones = np.array(b, dtype=int).reshape(-1, 2)

    renderer = mj.Renderer(model, size[0], size[1], max_geom=20000)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 1, 1, 0]
    opt.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = np.degrees(yaw0) + 165.0, -12.0, 2.1 * stature
    big, small = _font(max(14, size[0] // 30)), _font(max(12, size[0] // 38))
    gif = None
    ffmpeg = find_ffmpeg() if out.lower().endswith(".mp4") else None
    base = os.path.splitext(out)[0]
    target = out if ffmpeg else base + ".gif"
    tmp = f"{base}.{os.getpid()}.part{os.path.splitext(target)[1]}"
    os.makedirs(os.path.dirname(os.path.abspath(target)) or ".", exist_ok=True)
    proc = None
    if ffmpeg:
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{size[1]}x{size[0]}", "-r", f"{fps:g}", "-i", "-", *_encoder(ffmpeg),
                                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        gif, gif_step = [], max(1, int(round(fps / GIF_FPS)))
        n_gif = min(n, int(VIDEO_GIF_MAX_S * fps) + 1)
    look = None
    alpha = 1.0 - np.exp(-1.0 / (fps * 0.4))  # the camera follows with a 0.4 s lag (no shake)
    try:
        for k in range(n):
            if cancelled():
                raise Cancelled()
            if gif is not None and (k >= n_gif or k % gif_step):
                continue
            if root_adr is not None:
                data.qpos[root_adr:root_adr + 3] = pos[k]
                data.qpos[root_adr + 3:root_adr + 7] = quat[k]
            if len(adr):
                data.qpos[adr] = dof[k, col]
            mj.mj_kinematics(model, data)
            pts = [pos[k, :2]]
            if H is not None:
                ok = np.isfinite(H[k]).all(axis=1)
                if ok.any():
                    pts.append(np.nanmean(H[k][ok, :2], axis=0))
            c = np.mean(pts, axis=0)
            look = c if look is None else look + alpha * (c - look)
            cam.lookat[:] = (look[0], look[1], 0.5 * stature)
            renderer.update_scene(data, camera=cam, scene_option=opt)
            if H is not None:
                _add_skeleton(renderer.scene, H[k], bones, stature)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            y = 10
            for i, (text, color) in enumerate(_caption_lines(spec, float(t[k]), dur)):
                f = big if i == 0 else small
                draw.text((14, y), text, fill=color, font=f, stroke_width=2, stroke_fill=(255, 255, 255))
                y += int(f.size * 1.35) if hasattr(f, "size") else 26
            if proc is not None:
                proc.stdin.write(img.tobytes())
            else:
                gif.append(img.resize((GIF_SIZE[1], GIF_SIZE[0]), Image.BILINEAR).quantize(
                    colors=128, method=Image.Quantize.FASTOCTREE))
            if k % 10 == 0:
                progress("렌더링", 0.95 * (k + 1) / n)
        progress("영상 인코딩", 0.96)
        if proc is not None:
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", "replace")
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg 종료 코드 {proc.returncode}: {err.strip()[-300:]}")
        else:
            gif[0].save(tmp, save_all=True, append_images=gif[1:], duration=int(round(1000 * gif_step / fps)), loop=0)
        os.replace(tmp, target)
        return target
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    finally:
        renderer.close()


def _add_skeleton(scn, P: np.ndarray, bones: np.ndarray, stature: float) -> None:
    """The human's joints (spheres) and bones (capsules) into the frame's scene."""
    import mujoco as mj

    ok = np.isfinite(P).all(axis=1)
    r = 0.012 * stature
    eye = np.eye(3).ravel()
    for a, b in bones:
        if scn.ngeom >= scn.maxgeom:
            return
        if ok[a] and ok[b] and np.linalg.norm(P[b] - P[a]) > 1e-6:
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array(HUMAN_RGBA, np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, r, P[a], P[b])
            scn.ngeom += 1
    for p in P[ok]:
        if scn.ngeom >= scn.maxgeom:
            return
        mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([1.6 * r, 0, 0]), p, eye,
                        np.array(JOINT_RGBA, np.float32))
        scn.ngeom += 1


# ------------------------------------------------------------------------------------------------ runner
class VideoRunner:
    """One worker thread drawing one video at a time (jobs: physics_runner.PhysicsJob, kind "video")."""

    def __init__(self, log: Callable | None = None):
        self.log = log or (lambda *_: None)
        self.jobs: dict[str, PhysicsJob] = {}
        self._specs: dict[str, VideoSpec] = {}
        self._queue: collections.deque[PhysicsJob] = collections.deque()
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closed = False
        self._worker = threading.Thread(target=self._loop, name="video-runner", daemon=True)
        self._worker.start()

    def request(self, spec: VideoSpec, video: str, on_done: Callable[[PhysicsJob], None] | None = None) -> PhysicsJob:
        """The job drawing spec to video (.mp4; .gif without ffmpeg): done at once when that file exists (its name
        should hold video_key), else queued (or the one already queued / running). on_done(job) runs on the worker
        thread when it ends; at once when the file exists."""
        base = os.path.splitext(os.path.abspath(video))[0]
        key = base
        job = PhysicsJob(key=key, name=os.path.basename(base), assist=-1.0, out_dir=os.path.dirname(base),
                         kind="video", outputs=[base + ".mp4", base + ".gif"])
        with self._lock:
            old = self.jobs.get(key)
            if old is not None and old.active:
                if on_done:
                    old.callbacks.append(on_done)
                return old
            self.jobs[key] = job
            hit = job.found()
            if hit:
                job.state, job.stage, job.progress, job.result = "done", "완료 (이미 있음)", 1.0, hit
                if on_done:
                    on_done(job)
                return job
            self._specs[key] = spec
            if on_done:
                job.callbacks.append(on_done)
            self._queue.append(job)
            self._wake.set()
        self.log(f"video queued: {job.name}")
        return job

    def cancel(self, job: PhysicsJob) -> None:
        with self._lock:
            if job.state == "queued":
                if job in self._queue:
                    self._queue.remove(job)
                self._finish(job, "cancelled", "취소됨")
            elif job.state == "running":
                job.state = "cancelled"  # the worker stops at the next frame

    def owns(self, job) -> bool:
        return job is not None and self.jobs.get(job.key) is job

    def busy(self) -> bool:
        with self._lock:
            return any(j.active for j in self.jobs.values())

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            for job in list(self.jobs.values()):
                if job.active:
                    self.cancel(job)
        self._wake.set()

    def wait(self, job: PhysicsJob, timeout: float | None = None) -> bool:
        end = None if timeout is None else time.time() + timeout
        while job.active:
            if end is not None and time.time() > end:
                return False
            time.sleep(0.05)
        return True

    def _loop(self) -> None:
        while not self._closed:
            self._wake.wait(0.5)
            self._wake.clear()
            while not self._closed:
                with self._lock:
                    job = self._queue.popleft() if self._queue else None
                    if job is None:
                        break
                    if job.state != "queued":
                        continue
                    job.state, job.started, job.stage = "running", time.time(), "준비"
                    spec = self._specs.pop(job.key, None)
                self.log(f"video running: {job.name}")

                def progress(stage: str, p: float, job=job) -> None:
                    job.stage, job.progress = stage, p

                try:
                    job.result = render(spec, job.outputs[0], progress, lambda job=job: job.state == "cancelled")
                    self._finish(job, "done", "완료")
                except Cancelled:
                    self._finish(job, "cancelled", "취소됨")
                except Exception as e:  # never let one clip stop the worker
                    self._finish(job, "failed", f"{type(e).__name__}: {e}")

    def _finish(self, job: PhysicsJob, state: str, message: str) -> None:
        with self._lock:
            if job.finished:
                return
            job.state, job.message, job.finished = state, message, time.time()
            if state == "done":
                job.stage, job.progress = "완료", 1.0
            else:
                job.stage = {"failed": "실패", "cancelled": "취소됨"}[state]
            callbacks, job.callbacks = job.callbacks, []
        self.log(f"video {state}: {job.name} {message if state != 'done' else job.result}".rstrip())
        for cb in callbacks:
            try:
                cb(job)
            except Exception as e:  # noqa: BLE001
                self.log(f"video callback failed: {type(e).__name__}: {e}")
