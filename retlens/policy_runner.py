"""Background MuJoCo runs for 균형 제어 in RetLens's physics mode (retlens/app/scene.py): a robot
motion replayed with stiff PD and the pelvis harness ("harness", the default), with no controller
("pd": open-loop stiff PD) or followed by GMT's tracking policy ("gmt"), all retlens/policy_replay.py,
the same runs as tools/policy_replay.py.

    runner = PolicyRunner(cache_dir)
    job = runner.request(motion, "gmt", on_done=lambda job: ...)
    job.state, job.stage, job.progress   # "running", "시뮬레이션", 0.4
    job.result                           # the simulated npz (+ json), once done

MuJoCo at 1 kHz is quick (CMU 143_11, 10.9 s: about 2 s open loop, 4 s with the policy), so unlike
the Isaac runs nothing starts a process: one worker thread runs one clip at a time, and a cancel
stops it within 0.5 s of simulated time.

Another robot than the G1 (robot: a model path, retlens.robot_profile) runs "pd" and "harness" on its
own model (policy_replay.RobotSim: the G1's gains scaled by mass); GMT stays the G1's.

Results are keyed by the motion's arrays, the controller, configs/physics.yaml (PD gains, fall
rules, diagnosis thresholds), the GMT files (or the robot's model digest), the hold after the clip,
CACHE_VERSION and policy_replay.RESULT_VERSION, and saved as tools/policy_replay.py saves them, so compare.load_item
opens both (kind "MuJoCo 재생 · ...", info["policy_replay"], with each fall's first cause in
fall_diagnosis / first_fall_cause; a diagnosis that failed is logged and leaves fall_diagnosis_error).
The policy runs in numpy (retlens/gmt_policy.py), so the installed program runs it too once GMT's
files are there (설치 도우미, retlens/prereqs.py).
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import paths, settings
from . import policy_replay as pr
from .motion import RobotMotion
from .physics_runner import PHYSICS_CONFIG, _file_id, _safe

# bump when the saved results change meaning (2: the policy in numpy, not torch; 3: fall diagnosis); the key
# also holds policy_replay.RESULT_VERSION, which run()'s metrics bump
CACHE_VERSION = 3
HOLD_S = 1.0  # stand on the last pose this long after the clip, as tools/policy_replay.py does
MODEL_TEXT = "GMT G1 (23 DoF, wrists fixed), MuJoCo 1 kHz"


class Cancelled(Exception):
    pass


def _is_g1(robot: str | None) -> bool:
    from .robot_profile import is_builtin

    return is_builtin(robot)


def _complete(npz: str) -> bool:
    """A finished result: the json is written after the npz. One whose fall diagnosis failed is made again next time
    (it is shown meanwhile, with its fall rules and why)."""
    if not (os.path.isfile(npz) and os.path.isfile(npz[:-4] + ".json")):
        return False
    try:
        with open(npz[:-4] + ".json", encoding="utf-8") as f:
            return not json.load(f).get("policy_replay", {}).get("fall_diagnosis_error")
    except (OSError, ValueError, AttributeError):
        return False


def problem(controller: str, gmt_root: str | None = None, robot: str | None = None) -> str:
    """'' when this controller can run here, else why not (menus show it, request() raises it).
    robot: another robot's model path (None / unitree_g1: the G1 on GMT's model)."""
    if controller not in pr.CONTROLLERS:
        return f"알 수 없는 제어기: {controller}"
    if importlib.util.find_spec("mujoco") is None:
        return "MuJoCo(mujoco 패키지)가 없습니다"
    if not _is_g1(robot):  # the robot's own model: nothing to install
        return "추적 정책(GMT)은 G1용으로 학습되어 이 로봇에는 쓸 수 없습니다" if controller == "gmt" else ""
    root = gmt_root or settings.gmt_dir()
    files = pr.gmt_paths(root)
    get = ("'파일 > 설치 도우미'에서 GMT를 받으세요(연구용 라이선스 동의 필요)" if paths.INSTALLED else
           "설치 도우미나 scripts\\install_gmt.ps1로 받으세요")
    if not os.path.isfile(files["model"]):
        return f"GMT의 G1 MuJoCo 모델이 없습니다({root}). {get}"
    if controller == "gmt":
        if not os.path.isfile(files["policy"]):
            return f"GMT 추적 정책이 없습니다({files['policy']}). {get}"
        from .gmt_policy import problem as policy_problem

        bad = policy_problem(files["policy"])  # another network than the one the numpy port reproduces
        if bad:
            return f"{bad}. {get}"
    return ""


def result_key(motion: RobotMotion, controller: str, robot: str | None = None,
               physics_config: str = PHYSICS_CONFIG, hold_s: float = HOLD_S, gmt_root: str | None = None) -> str:
    """Content hash of what a run depends on: the motion's arrays, the controller, the physics config's text, the
    GMT files (the G1) or the robot model's content, the hold, CACHE_VERSION and policy_replay.RESULT_VERSION. The
    window's runs (PolicyRunner) and 데이터셋 일괄 처리's (retlens.batch) share them by it."""
    robot = None if _is_g1(robot) else robot
    files = pr.gmt_paths(gmt_root)
    try:
        with open(physics_config, encoding="utf-8") as f:
            config = f.read()
    except OSError:
        config = ""
    h = hashlib.sha1()
    if robot is not None:  # the robot's own model, by its content
        from .robot_profile import load

        ids = ["robot", load(robot).digest]
    else:
        ids = [_file_id(files["model"]) if os.path.isfile(files["model"]) else None,
               _file_id(files["policy"]) if controller == "gmt" and os.path.isfile(files["policy"]) else None]
    h.update(json.dumps([CACHE_VERSION, pr.RESULT_VERSION, controller, list(motion.joint_names), float(motion.fps),
                         float(hold_s), ids]).encode())
    for a in (motion.root_pos, motion.root_quat, motion.dof_pos):
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    h.update(config.encode())
    return h.hexdigest()[:12]


def result_path(cache_dir: str, motion: RobotMotion, controller: str, key: str) -> str:
    """Where the run of result_key key is kept (+ the .json beside it)."""
    return os.path.join(cache_dir, f"{_safe(motion.name)}_{key}_{controller}_sim.npz")


def complete(npz: str) -> bool:
    """A finished result there (its json written after the npz, its fall diagnosis not failed)."""
    return _complete(npz)


@dataclass
class PolicyJob:
    key: str
    name: str
    controller: str  # pd | gmt
    out_npz: str  # the result (+ .json next to it)
    kind: str = "policy"
    state: str = "queued"  # queued | running | done | failed | cancelled
    stage: str = "대기"
    progress: float = 0.0
    message: str = ""
    result: str | None = None
    started: float = 0.0
    finished: float = 0.0
    callbacks: list = field(default_factory=list)
    motion: RobotMotion | None = None  # the input, until the run starts
    info: dict = field(default_factory=dict)  # written into the result's json
    cancel_requested: bool = False

    @property
    def active(self) -> bool:
        return self.state in ("queued", "running")


class PolicyRunner:
    def __init__(self, cache_dir: str, physics_config: str = PHYSICS_CONFIG, hold_s: float = HOLD_S,
                 gmt_root: str | None = None, log: Callable | None = None,
                 simulate: Callable | None = None, robot: str | None = None):
        """gmt_root: the GMT folder (None: settings.gmt_dir() at each request). simulate(motion,
        controller, progress) -> policy_replay.Result runs one clip (tests pass a stand-in);
        progress(k, n) raises Cancelled once the job is cancelled. robot: another robot's model
        (retlens.robot_profile; None = the G1)."""
        self.cache_dir, self.physics_config, self.hold_s = cache_dir, physics_config, float(hold_s)
        self.gmt_root = gmt_root
        self.robot = None if _is_g1(robot) else robot
        self.log = log or (lambda *_: None)
        self._simulate = simulate or self._simulate_mujoco
        self.jobs: dict[str, PolicyJob] = {}
        self._queue: collections.deque[PolicyJob] = collections.deque()
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closed = False
        self._sims: dict[tuple, pr.G1Sim] = {}  # per controller and files: the policy loads once (worker only)
        self._worker = threading.Thread(target=self._loop, name="policy-runner", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------ public
    def problem(self, controller: str) -> str:
        return problem(controller, self.gmt_root, self.robot)

    def files(self) -> dict:
        return pr.gmt_paths(self.gmt_root)

    def key(self, motion: RobotMotion, controller: str) -> str:
        """Content hash of what a run depends on (result_key)."""
        return result_key(motion, controller, self.robot, self.physics_config, self.hold_s, self.gmt_root)

    def out_path(self, motion: RobotMotion, controller: str, key: str | None = None) -> str:
        return result_path(self.cache_dir, motion, controller, key or self.key(motion, controller))

    def result(self, motion: RobotMotion, controller: str, info: dict | None = None,
               timeout: float | None = None) -> str:
        """The simulated motion file of this run, waiting for it (any thread but the worker): at once when cached,
        else queued behind the others. Raises RuntimeError with why when it cannot run, fails, is cancelled or
        takes longer than timeout seconds."""
        done = threading.Event()
        job = self.request(motion, controller, info, on_done=lambda _j: done.set())
        if not done.wait(timeout):
            raise RuntimeError(f"MuJoCo 계산이 {timeout:g}초 안에 끝나지 않았습니다")
        if job.state != "done" or not job.result:
            raise RuntimeError(f"MuJoCo 계산 {job.stage}: {job.message}" if job.message else f"MuJoCo 계산 {job.stage}")
        return job.result

    def cached(self, motion: RobotMotion, controller: str) -> str | None:
        """Path of the simulated motion if this run was done before."""
        npz = self.out_path(motion, controller)
        return npz if _complete(npz) else None

    def request(self, motion: RobotMotion, controller: str, info: dict | None = None,
                on_done: Callable[[PolicyJob], None] | None = None) -> PolicyJob:
        """The run of this motion with this controller: finished at once when cached, else queued
        (or the one already queued / running). on_done(job) runs on the worker thread when the job
        ends (done, failed or cancelled); at once when cached. Raises when the controller cannot
        run here (problem())."""
        why = self.problem(controller)
        if why:
            raise RuntimeError(why)
        key = self.key(motion, controller)
        out = self.out_path(motion, controller, key)
        job = PolicyJob(key=key, name=_safe(motion.name), controller=controller, out_npz=out, info=dict(info or {}))
        with self._lock:
            old = self.jobs.get(key)
            if old is not None and old.active:
                if on_done:
                    old.callbacks.append(on_done)
                return old
            self.jobs[key] = job
            hit = _complete(out)
            if hit:
                job.state, job.stage, job.progress, job.result = "done", "완료 (이미 있음)", 1.0, out
            else:
                os.makedirs(self.cache_dir, exist_ok=True)
                job.motion = motion
                if on_done:
                    job.callbacks.append(on_done)
                self._queue.append(job)
                self._wake.set()
        if hit:
            if on_done:
                on_done(job)
        else:
            self.log(f"MuJoCo queued: {job.name} ({controller})")
        return job

    def cancel(self, job: PolicyJob) -> None:
        with self._lock:
            if not job.active:
                return
            job.cancel_requested = True  # a running job stops at its next progress call
            queued = job in self._queue
            if queued:
                self._queue.remove(job)
        if queued:
            self._finish(job, "cancelled", "취소됨")

    def busy(self) -> bool:
        with self._lock:
            return any(j.active for j in self.jobs.values())

    def shutdown(self) -> None:
        """Stop the worker (call on exit); a running clip stops at its next progress call."""
        with self._lock:
            self._closed = True
            queued = list(self._queue)
            self._queue.clear()
            for job in self.jobs.values():
                job.cancel_requested = True
        for job in queued:
            self._finish(job, "cancelled", "취소됨")
        self._wake.set()

    # ------------------------------------------------------------ worker
    def _loop(self) -> None:
        while not self._closed:
            self._wake.wait(0.5)
            self._wake.clear()
            while not self._closed:
                with self._lock:
                    job = self._queue.popleft() if self._queue else None
                if job is None:
                    break
                try:
                    self._run(job)
                except Cancelled:
                    self._finish(job, "cancelled", "취소됨")
                except Exception as e:  # never let one clip kill the worker
                    self._finish(job, "failed", f"{type(e).__name__}: {e}")

    def _run(self, job: PolicyJob) -> None:
        with self._lock:
            if job.state != "queued":
                return
            if job.cancel_requested:  # cancelled after the worker took it from the queue
                raise Cancelled()
            job.state, job.started = "running", time.time()
            loaded = any(k[0] == job.controller for k in self._sims)
            job.stage = "추적 정책 불러오기" if job.controller == "gmt" and not loaded else "준비"
        motion, job.motion = job.motion, None
        self.log(f"MuJoCo running: {job.name} ({job.controller})")

        def progress(k: int, n: int) -> None:
            if job.cancel_requested or self._closed:
                raise Cancelled()
            job.stage, job.progress = "시뮬레이션", 0.05 + 0.9 * k / max(n, 1)

        res = self._simulate(motion, job.controller, progress)
        if job.cancel_requested:
            raise Cancelled()
        why = res.metrics.get("fall_diagnosis_error")
        if why:  # the run itself is fine: its falls keep their rules
            self.log(f"MuJoCo fall diagnosis failed: {job.name} ({job.controller}): {why}")
        job.stage, job.progress = "결과 저장", 0.96
        files = self.files()
        sim = self._sims.get(self._sim_key(job.controller))
        model = sim.model_text() if isinstance(sim, pr.RobotSim) else MODEL_TEXT
        pr.save_result(res, job.out_npz, motion.joint_names, {
            **job.info, "controller_label": pr.LABELS[job.controller],
            "model": model + (", robot self-collision off" if job.controller == "harness" else ""),
            **({} if self.robot is not None else {"gmt_files": {"model": files["model"], **(
                {"policy": files["policy"]} if job.controller == "gmt" else {})}}),
            "physics_config": self.physics_config, "made_by": "RetLens 물리 모드 (retlens/policy_runner.py)"})
        job.result = job.out_npz
        self._finish(job, "done", "완료")

    def _config_id(self) -> tuple:
        """The physics config by its content: a sim reads gains, fall rules and diagnosis settings once, so an edited
        config makes a new one (as key() keys results by the config's text)."""
        try:
            with open(self.physics_config, "rb") as f:
                return self.physics_config, hashlib.sha1(f.read()).hexdigest()
        except OSError:
            return self.physics_config, None

    def _sim_key(self, controller: str) -> tuple:
        if self.robot is not None:
            from .robot_profile import load

            return (controller, "robot", self.robot, load(self.robot).digest, self._config_id())
        files = self.files()
        return (controller, files["model"], files["policy"] if controller == "gmt" else "", self._config_id())

    def _simulate_mujoco(self, motion: RobotMotion, controller: str, progress) -> pr.Result:
        k = self._sim_key(controller)
        sim = self._sims.get(k)
        if sim is None:
            if self.robot is not None:
                sim = pr.RobotSim(self.robot, controller, physics_config=self.physics_config)
            else:
                files = self.files()
                sim = pr.G1Sim(files["model"], controller, policy_path=files["policy"], physics_config=self.physics_config)
            self._sims[k] = sim
        ref = pr.Reference.from_motion(motion, joints=sim.joint_names if self.robot is not None else None)
        return pr.run(sim, ref, hold_s=self.hold_s, progress=progress)

    def _finish(self, job: PolicyJob, state: str, message: str) -> None:
        with self._lock:
            job.state, job.message, job.finished, job.motion = state, message, time.time(), None
            if state == "done":
                job.stage, job.progress = "완료", 1.0
            else:
                job.stage = {"failed": "실패", "cancelled": "취소됨"}[state]
            callbacks, job.callbacks = job.callbacks, []
        self.log(f"MuJoCo {state}: {job.name} ({job.controller}) {message if state != 'done' else job.result}".rstrip())
        for cb in callbacks:
            try:
                cb(job)
            except Exception as e:
                self.log(f"MuJoCo callback failed: {type(e).__name__}: {e}")
