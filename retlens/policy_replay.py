"""Balance on / off: replay a robot motion in MuJoCo with and without a closed-loop tracking policy.

Stiff joint PD that follows the clip has nothing that keeps the balance, so on its own it falls even
on clean data. The physics check puts a virtual harness on the pelvis that holds it up and measures
how hard it pulls (tools/isaac_replay.py --physics does the same in Isaac PhysX). A robot that
imitates mocap for real runs a tracking policy instead: it reads the reference and its own IMU /
joint state and bends the reference to stay up. This module runs all three on the same model:

    controller "pd"       open loop, like --assist 0: stiff PD on the reference angles and velocities
                          (configs/physics.yaml gains, position servos integrated implicitly), no balance
    controller "harness"  the same PD plus the pelvis harness of tools/isaac_replay.py --physics
                          (configs/physics.yaml "assist": springs toward the clip's horizontal root
                          position and its orientation, damped toward its velocities); its force per
                          body weight says how much balance help the clip needs beyond the feet
    controller "gmt"      GMT (General Motion Tracking, Chen et al. 2025; Apache-2.0, the authors provide
                          the model for research use only; scripts/install_gmt.ps1): a pretrained general
                          tracker for the G1 that sees 20 reference frames up to 1.9 s ahead, at 50 Hz,
                          with its own PD (kp 40-150) as on the robot

All use GMT's G1 model (the 29-DoF G1 with the wrists fixed: 23 DoF; 4 contact spheres per foot) at
1 kHz, start in the clip's first pose and count falls with configs/physics.yaml's rules (tilt, pelvis
height, drop below the clip; not the 0.5 m root distance, which a tracker drifting along its own path
would trip). After a fall the robot restarts in the clip's pose at that time.

Another robot (retlens.robot_profile: any MJCF / URDF) runs "pd" and "harness" on its own model
(RobotSim; GMT is trained for the G1): one position servo per hinge joint with the G1's gains of the
same role (hip / knee, ankle, waist, shoulder / elbow, wrist; configs/physics.yaml) times its mass over
the G1's, its own torque limits, the harness's rotation spring as stiff against its tipping (m g h) as
the G1's, and the fall heights scaled with its standing pelvis height. On a 2.2x heavier 30-DoF
humanoid this tracked CMU clips as closely as the G1 (key bodies 11 % of their reach vs 11.6 %); the
G1's gains as they were let its stance legs sag (18 %).

Each fall (in the clip and in the hold after it) also gets its first cause, with the conditions and
thresholds of the Isaac replay (retlens/diagnosis.py, configs/physics.yaml "diagnosis"). FallProbe
samples once per 50 Hz tick, before the fall check (so a fall's tick holds the fallen state, as the
Isaac replay's frame does): the sole points of the robot and of the clip's pose, the foot contact
forces, both CoMs, the left/right foot and knee distances, the torque demand of the last 1 ms step and
the harness force over the tick. Differences from Isaac: 4 contact spheres per foot (a narrower support
polygon than the Isaac feet's box corners), GMT's torque-limit table, the model's exact CoM and 50 Hz
ticks (min_frames counts 30 fps frames, so 2 becomes 3 ticks; 5 ticks settle after a restart);
self-collision is the same distance proxy. The metrics get first_fall_cause, fall_diagnosis (one per
fall_times_s, each with the fall rule as "rule"), hold_fall_diagnosis and hold_fall_causes (one per
hold_fall_times_s); fall_causes keeps the rules (tilt / low / drop). A diagnosis that fails leaves
fall_diagnosis_error instead, and the rules.

The simulated motion file (<clip>_sim.npz, save_result) also carries what the robot measured and did
per 50 Hz tick (SignalRecorder; the keys are in SIGNAL_KEYS): joint velocities and torques, the pelvis
velocities, an IMU (orientation, gyro, accelerometer) clean and with white Gaussian noise
(configs/physics.yaml "imu_noise"), each foot's floor contact force, the harness's force, and which
ticks restart after a fall or stand after the clip. The harness is no part of a real robot, so each tick also gets
its share of the body weight (and of the tipping torque) and whether a real robot could have measured it
("realistic": the harness within configs/physics.yaml report.assist_flag_ratio, no fall around it). Velocities and the orientation are the tick's start
(the pose's instant); torques, forces, gyro and accelerometer are means over the tick's 20 steps.

The GMT part is a numpy port of the authors' sim2sim.py / utils/motion_lib.py (commit 2a590de):
same observation layout and scales, same velocity estimate (finite difference + 19-frame box filter
with zero padding), same action scaling and torque PD. One deliberate difference: at the end of the
clip the reference holds the last frame instead of looping back to the start. The policy network
itself runs in numpy too (retlens/gmt_policy.py reads pretrained.pt without PyTorch), so the
installed program needs no PyTorch.
"""

from __future__ import annotations

import collections
import json
import os
import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from . import paths, settings
from .motion import RobotMotion
from .robot_profile import sole_world

# ---------------------------------------------------------------------------------- GMT constants
GMT_DOFS = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
            "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
            "right_ankle_pitch_joint", "right_ankle_roll_joint",
            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
GMT_KP = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40, 150, 150, 150,
                   40, 40, 40, 40, 40, 40, 40, 40], dtype=np.float64)
GMT_KD = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5], dtype=np.float64)
GMT_DEFAULT = np.array([-0.2, 0.0, 0.0, 0.4, -0.2, 0.0, -0.2, 0.0, 0.0, 0.4, -0.2, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.4, 0.0, 1.2, 0.0, -0.4, 0.0, 1.2])
TORQUE_LIMIT = np.array([88, 139, 88, 139, 50, 50, 88, 139, 88, 139, 50, 50, 88, 50, 50,
                         25, 25, 25, 25, 25, 25, 25, 25], dtype=np.float64)
TAR_STEPS = np.array([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95])
SIM_DT = 0.001
DECIMATION = 20  # policy at 50 Hz
CONTROL_DT = SIM_DT * DECIMATION
ACTION_SCALE = 0.5
HISTORY = 20
N_PROPRIO = 3 + 2 + 3 * len(GMT_DOFS)
ANG_VEL_SCALE, DOF_VEL_SCALE = 0.25, 0.05
ZERO_VEL_OBS = [4, 5, 10, 11]  # ankle velocities are hidden from the policy
SMOOTH_FRAMES = 19

# bodies whose pelvis-relative positions measure tracking (local key-body error)
KEY_BODIES = ["torso_link", "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link",
              "left_elbow_link", "right_elbow_link", "left_rubber_hand", "right_rubber_hand"]
CONTROLLERS = ("pd", "harness", "gmt")
LABELS = {"pd": "제어기 없음 (PD 재생)", "harness": "골반 보조 힘 (PD 재생 + 가상 하네스)", "gmt": "추적 정책 (GMT)"}
RESULT_VERSION = 6  # bump when run()'s metrics change meaning (cached results are made again; 1: fall diagnosis,
# 2: a condition counts as already on only when its run starts with the window; 3: another robot's torque limits
# also from its motors, mesh feet; 4: a joint's own torque limit wins over its motor's, a normalized motor command
# is no torque limit, torque_limits_missing; 5: the sim npz carries the signals, SIGNAL_KEYS; 6: the harness's share
# per tick and realistic)

# what a simulated motion file holds besides the pose (save_result), N ticks at 50 Hz, J = the file's joints
SIGNAL_KEYS = {
    "time_s": "(N,) s from the clip's start",
    "joint_vel": "(N, J) rad/s at the tick's start",
    "joint_torque": "(N, J) N m the drives applied, mean over the tick (after the torque limit)",
    "joint_torque_limit": "(J,) N m (1000 = the model gives none)",
    "joint_simulated": "(J,) the joints the simulation drives (the others stay 0: GMT's G1 has fixed wrists)",
    "root_lin_vel": "(N, 3) m/s, world frame, pelvis origin, at the tick's start",
    "root_ang_vel": "(N, 3) rad/s, pelvis frame, at the tick's start",
    "imu_site": "() where the IMU sits (a site named imu on the pelvis, else the pelvis origin)",
    "imu_quat_wxyz": "(N, 4) the IMU frame's orientation in the world at the tick's start",
    "imu_gyro": "(N, 3) rad/s, IMU frame, mean over the tick",
    "imu_acc": "(N, 3) m/s2, IMU frame, mean over the tick; specific force as an accelerometer reads it "
               "(standing still: +9.81 along the IMU's up)",
    "imu_quat_wxyz_noisy": "(N, 4) imu_quat_wxyz turned by a random rotation (imu_noise_std[0] rad per axis)",
    "imu_gyro_noisy": "(N, 3) imu_gyro + white Gaussian noise (imu_noise_std[1])",
    "imu_acc_noisy": "(N, 3) imu_acc + white Gaussian noise (imu_noise_std[2])",
    "imu_noise_std": "(3,) orientation rad, gyro rad/s, accelerometer m/s2 (configs/physics.yaml imu_noise)",
    "imu_noise_seed": "() the noise's random seed (the same file gets the same noise)",
    "foot_names": "(2,) left, right foot bodies",
    "foot_force": "(N, 2, 3) N, world frame: the floor's force on each foot (and the bodies under it), mean over the tick",
    "foot_contact": "(N, 2) the foot carries more than diagnosis.contact_force_bw of body weight",
    "assist_force": "(N, 3) N, world frame: the harness's force on the pelvis (not on a real robot; 0 without it)",
    "assist_torque": "(N, 3) N m, world frame: the harness's torque",
    "assist_bw": "(N,) the harness's force over the body weight, mean over the tick (0 without it; its clip mean is "
                 "물리: 보조 힘 (체중 %))",
    "assist_torque_bw": "(N,) the harness's torque over body weight x com_height_m (the torque that tips the standing "
                        "robot over), mean over the tick",
    "assist_limit": "() configs/physics.yaml report.assist_flag_ratio: more harness than this is not a real robot's",
    "realistic": "(N,) assist_bw and assist_torque_bw within assist_limit and no fall from 1 s before it to 0.25 s "
                 "after it (as 데이터셋 내보내기 cuts falls): ticks a real robot could have measured",
    "body_weight_n": "() N, the robot's weight",
    "com_height_m": "() m, the robot's centre of mass over its soles in the zero pose",
    "restart": "(N,) the robot was put back on the clip's pose at this tick after a fall (values jump)",
    "in_clip": "(N,) False while standing on the last pose after the clip",
}
SIGNALS_VERSION = 2  # 2: assist_bw, assist_torque_bw, assist_limit, realistic, body_weight_n, com_height_m
UNREAL_AROUND_FALL_S = (1.0, 0.25)  # not realistic from this long before a fall to this long after (dataset.CutOptions)
IMU_NOISE = {"orientation_rad": 0.001, "gyro_rad_s": 0.005, "acc_m_s2": 0.05, "seed": 0}  # configs/physics.yaml

# fall diagnosis (retlens/diagnosis.py) at the 50 Hz control rate
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
KNEES = ["left_knee_link", "right_knee_link"]
# another robot (RobotSim) borrows the G1's gains and sizes: GMT's G1 model's mass, its whole-body CoM
# and pelvis above the soles at the zero pose
G1_MASS = 33.34  # kg
G1_COM_HEIGHT = 0.703  # m
G1_PELVIS_HEIGHT = 0.792  # m
# a joint's role -> a G1 joint of that role, whose configs/physics.yaml gains it gets
ROLE_JOINT = {"hip": "left_hip_pitch_joint", "ankle": "left_ankle_pitch_joint", "waist": "waist_yaw_joint",
              "arm": "left_shoulder_pitch_joint", "wrist": "left_wrist_roll_joint", "other": "other"}
DIAG_SETTLE = 5  # ticks after a restart while the robot settles (0.1 s, as the Isaac replay's 3 frames at 30 fps)
DIAG_CONFIG_FPS = 30.0  # configs/physics.yaml "diagnosis" min_frames counts frames of a 30 fps retarget (Isaac)


def gmt_dir() -> str:
    return settings.gmt_dir()


def gmt_paths(root: str | None = None) -> dict:
    """{"policy", "model"}: where GMT's files are (whether or not they are there). The model falls back to
    the copy staged into the program's resources when the GMT folder has none (the installed program)."""
    root = root or gmt_dir()
    return {"policy": os.path.join(root, settings.GMT_POLICY), "model": settings.gmt_model(root)}


def gmt_files(root: str | None = None) -> dict:
    out = gmt_paths(root)
    missing = [p for p in out.values() if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"GMT not found ({', '.join(missing)}): get it with RetLens's 설치 도우미, "
                                "scripts\\install_gmt.ps1, or point RETLENS_GMT_DIR at a GMT folder")
    return out


# ---------------------------------------------------------------------------- quaternions (xyzw)
def quat_mul(a, b):
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                     w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], axis=-1)


def quat_conj(q):
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def quat_to_exp_map(q):
    """GMT's torch_utils.quat_to_exp_map: angle = wrap(2 acos w), axis = xyz / sin(theta/2)."""
    w = np.clip(q[..., 3], -1.0, 1.0)
    sin_t = np.sqrt(np.maximum(1.0 - w * w, 0.0))
    angle = 2.0 * np.arccos(w)
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    ok = np.abs(sin_t) > 1e-5
    axis = np.where(ok[..., None], q[..., :3] / np.where(ok, sin_t, 1.0)[..., None], [0.0, 0.0, 1.0])
    return np.where(ok, angle, 0.0)[..., None] * axis


def slerp(q0, q1, t):
    """GMT's torch_utils.slerp (t per row)."""
    cos_h = np.sum(q0 * q1, axis=-1)
    q1 = np.where((cos_h < 0)[..., None], -q1, q1)
    cos_h = np.abs(cos_h)[..., None]
    half = np.arccos(np.clip(cos_h, -1.0, 1.0))
    sin_h = np.sqrt(np.maximum(1.0 - cos_h * cos_h, 0.0))
    t = t[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (np.sin((1 - t) * half) * q0 + np.sin(t * half) * q1) / sin_h
    q = np.where(np.abs(sin_h) < 0.001, 0.5 * q0 + 0.5 * q1, q)
    return np.where(np.abs(cos_h) >= 1, q0, q)


def quat_rotate_inverse(q, v):
    """World vector -> the frame of q (xyzw), as GMT's sim2sim.quat_rotate_inverse."""
    qv, w = q[..., :3], q[..., 3:4]
    return v * (2.0 * w ** 2 - 1.0) - np.cross(qv, v) * w * 2.0 + qv * np.sum(qv * v, axis=-1, keepdims=True) * 2.0


def matrix_xyzw(q):
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def log_rot(D):
    """Rotation vectors (..., 3) of rotation matrices (..., 3, 3) (angles below pi), as tools/isaac_replay.py."""
    ang = np.arccos(np.clip((np.trace(D, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0))
    v = np.stack([D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]], -1)
    s = np.sin(ang)
    small = s < 1e-6
    return v * np.where(small, 0.5, ang / (2 * np.where(small, 1.0, s)))[..., None]


def roll_pitch_xyzw(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def rpy_wxyz(q):
    """GMT's sim2sim.quatToEuler (the IMU quaternion is wxyz)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = 2 * (w * y - z * x)
    pitch = np.copysign(np.pi / 2, sinp) if abs(sinp) >= 1 else np.arcsin(sinp)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


def _box_smooth(x: np.ndarray) -> np.ndarray:
    """torch conv1d with a 19-tap box and padding='same' (zeros past both ends)."""
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(x, size=SMOOTH_FRAMES, axis=0, mode="constant", cval=0.0)


# ------------------------------------------------------------------------------------ reference
class Reference:
    """One clip as GMT's MotionLib sees it (root xyzw, 23 DoF), sampled at any time."""

    def __init__(self, root_pos, root_rot_xyzw, dof_pos, fps: float, loop: bool = False):
        self.fps = float(fps)
        if not self.fps > 0 or len(root_pos) < 2:
            raise ValueError("물리 검사에는 2프레임 이상, fps가 0보다 큰 모션이 필요합니다")
        self.root_pos = np.asarray(root_pos, dtype=np.float64)
        self.root_rot = np.asarray(root_rot_xyzw, dtype=np.float64)
        self.dof_pos = np.asarray(dof_pos, dtype=np.float64)
        self.loop = loop
        n = len(self.root_pos)
        self.num_frames = n
        self.length = (n - 1) / self.fps
        vel = np.zeros_like(self.root_pos)
        vel[:-1] = self.fps * (self.root_pos[1:] - self.root_pos[:-1])
        vel[-1] = vel[-2]
        self.root_vel = _box_smooth(vel)
        ang = np.zeros_like(self.root_pos)
        ang[:-1] = self.fps * quat_to_exp_map(quat_mul(self.root_rot[1:], quat_conj(self.root_rot[:-1])))
        ang[-1] = ang[-2]
        self.root_ang_vel = _box_smooth(ang)
        dvel = np.zeros_like(self.dof_pos)
        dvel[:-1] = self.fps * (self.dof_pos[1:] - self.dof_pos[:-1])
        dvel[-1] = dvel[-2]
        self.dof_vel = _box_smooth(dvel)
        # the zero padding above fades GMT's velocity estimates near both ends (that is what the policy
        # was trained on); a restart's physical velocities use the mean of the taps inside the clip
        inside = _box_smooth(np.ones((n, 1)))
        self.start_vel = (self.root_vel / inside, self.root_ang_vel / inside, self.dof_vel / inside)
        # the PD replay's velocity target: the derivative of its own interpolated position target
        self.dof_vel_fd = np.zeros_like(self.dof_pos)
        self.dof_vel_fd[:-1] = dvel[:-1]
        # the harness's damping targets, unfiltered as tools/isaac_replay.py takes them: central-difference
        # root velocity, forward-difference angular velocity (world frame)
        self.root_vel_fd = np.gradient(self.root_pos, 1.0 / self.fps, axis=0)
        self.root_ang_vel_fd = ang

    @classmethod
    def from_motion(cls, m: RobotMotion, loop: bool = False, joints: list | None = None) -> "Reference":
        """The clip for a simulator whose joints are `joints` (default GMT's 23; RobotSim.joint_names)."""
        joints = list(joints) if joints is not None else GMT_DOFS
        col = {n: i for i, n in enumerate(m.joint_names)}
        missing = [n for n in joints if n not in col]
        if missing:
            raise ValueError(f"{m.name}: 모션에 {', '.join(missing[:5])} 관절이 없습니다"
                             + (" (MuJoCo의 G1 모델은 G1의 관절이 필요합니다. 다른 로봇의 모션인가요?)" if joints is GMT_DOFS
                                else " (다른 로봇의 모션인가요?)"))
        dof = m.dof_pos[:, [col[n] for n in joints]]
        xyzw = np.concatenate([m.root_quat[:, 1:4], m.root_quat[:, :1]], axis=1)
        return cls(m.root_pos, xyzw, dof, m.fps, loop=loop)

    def _index(self, times):
        """Frame index, blend and 'past the end' mask (GMT's _calc_frame_blend; looping as GMT, or holding)."""
        t = np.atleast_1d(np.asarray(times, dtype=np.float64))
        if self.loop and self.length > 0:
            t = t - np.floor(t / self.length) * self.length
        phase = np.clip(t / self.length, 0.0, 1.0) if self.length > 0 else np.zeros_like(t)
        f0 = (phase * (self.num_frames - 1)).astype(np.int64)
        b = phase * (self.num_frames - 1) - f0
        past = (t > self.length) if not self.loop else np.zeros(t.shape, dtype=bool)
        return f0, np.minimum(f0 + 1, self.num_frames - 1), b, past

    def frame(self, times):
        """root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel at the given times (s). Past the end
        of a non-looping clip: the last pose, standing still."""
        f0, f1, b, past = self._index(times)
        still = past[:, None]
        b = b[:, None]
        return ((1 - b) * self.root_pos[f0] + b * self.root_pos[f1],
                slerp(self.root_rot[f0], self.root_rot[f1], b[:, 0]),
                np.where(still, 0.0, self.root_vel[f0]), np.where(still, 0.0, self.root_ang_vel[f0]),
                (1 - b) * self.dof_pos[f0] + b * self.dof_pos[f1], np.where(still, 0.0, self.dof_vel[f0]))

    def start_velocities(self, t: float):
        """Root linear / angular and joint velocities to restart the robot with at time t."""
        f0, _, _, past = self._index([t])
        if past[0]:
            return np.zeros(3), np.zeros(3), np.zeros(self.dof_pos.shape[1])
        return tuple(v[f0[0]] for v in self.start_vel)

    def pd_velocity(self, times):
        """The PD replay's joint velocity targets: the slope of the interpolated joint targets (0 when held)."""
        f0, _, _, past = self._index(times)
        return np.where(past[:, None], 0.0, self.dof_vel_fd[f0])

    def harness_velocity(self, times):
        """The harness's root linear and angular velocity targets (0 when held)."""
        f0, _, _, past = self._index(times)
        still = past[:, None]
        return np.where(still, 0.0, self.root_vel_fd[f0]), np.where(still, 0.0, self.root_ang_vel_fd[f0])

    def mimic_obs(self, step: int) -> np.ndarray:
        """GMT's _get_mimic_obs: 20 future frames x (root z, roll, pitch, local lin vel, local yaw rate, 23 DoF)."""
        pos, rot, vel, ang, dof, _ = self.frame((step + TAR_STEPS) * CONTROL_DT)
        roll, pitch = roll_pitch_xyzw(rot)
        lin = quat_rotate_inverse(rot, vel)
        yaw_rate = quat_rotate_inverse(rot, ang)[:, 2:3]
        return np.concatenate([pos[:, 2:3], roll[:, None], pitch[:, None], lin, yaw_rate, dof], axis=1).reshape(-1)


# -------------------------------------------------------------------------------------- sim setup
def load_config(config_path: str | None = None) -> dict:
    import yaml

    with open(config_path or paths.resource("configs", "physics.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _gain(cfg: dict, name: str) -> tuple[float, float]:
    """(stiffness, damping) of the first configs/physics.yaml "pd" pattern matching a joint name."""
    for rule in cfg["pd"]:
        if re.fullmatch(rule["pattern"], name):
            return float(rule["stiffness"]), float(rule["damping"])
    return 0.0, 0.0


def pd_gains(config_path: str | None = None):
    """configs/physics.yaml's stiff drive gains (first matching pattern) for GMT's 23 joints."""
    cfg = load_config(config_path)
    kp, kd = np.zeros(len(GMT_DOFS)), np.zeros(len(GMT_DOFS))
    for i, n in enumerate(GMT_DOFS):
        kp[i], kd[i] = _gain(cfg, n)
    return kp, kd, cfg.get("fall", {})


@dataclass
class Result:
    controller: str
    times: np.ndarray  # (N,) s, 50 Hz
    root_pos: np.ndarray  # (N, 3)
    root_quat: np.ndarray  # (N, 4) wxyz
    dof_pos: np.ndarray  # (N, joints): GMT's 23 (G1Sim) or the robot's (RobotSim)
    metrics: dict = field(default_factory=dict)
    joint_names: list = field(default_factory=lambda: list(GMT_DOFS))  # dof_pos's columns
    signals: dict = field(default_factory=dict)  # SignalRecorder.signals(): joints in joint_names's order


class G1Sim:
    """GMT's G1 model in MuJoCo, driven either by GMT or by open-loop stiff PD (with or without the
    pelvis harness)."""

    # what run() and FallProbe read about the robot (RobotSim has its own)
    joint_names = GMT_DOFS
    leg_cols = list(range(12))  # GMT_DOFS: the legs first
    foot_names = FEET
    knee_names = KNEES
    tau_lim = TORQUE_LIMIT
    no_torque_limit = ()  # joints the model gives no torque limit (1000 N m assumed)

    def __init__(self, model_path: str, controller: str, policy_path: str | None = None,
                 physics_config: str | None = None):
        import mujoco

        self.mj = mujoco
        if controller not in CONTROLLERS:
            raise ValueError(f"controller must be one of {CONTROLLERS}")
        self.controller = controller
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.model.opt.timestep = SIM_DT
        if controller == "harness":  # as the Isaac replay: the robot's parts pass through each other, the floor holds
            self.self_collision_off()
        names = [self.model.joint(self.model.jnt_qposadr.size - len(GMT_DOFS) + i).name for i in range(len(GMT_DOFS))]
        if names != GMT_DOFS:
            raise ValueError(f"unexpected joint order in {model_path}: {names}")
        self.pd_kp, self.pd_kd, self.fall_cfg = pd_gains(physics_config)
        cfg = load_config(physics_config)
        self.diag_cfg = cfg.get("diagnosis") or {}  # without the block: diagnosis.py's defaults, as Isaac's
        self.imu_noise = {**IMU_NOISE, **(cfg.get("imu_noise") or {})}
        self.assist_limit = float((cfg.get("report") or {}).get("assist_flag_ratio", 0.2))
        self.com_height = G1_COM_HEIGHT
        if controller in ("pd", "harness"):
            # stiff servos as MuJoCo position actuators (kv integrated implicitly): explicit torque PD
            # with kd 20-40 on light links is unstable at 1 kHz
            m = self.model
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            for a in range(m.nu):
                m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
                m.actuator_gainprm[a, 0] = self.pd_kp[a]
                m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
                m.actuator_biasprm[a, :3] = [0.0, -self.pd_kp[a], -self.pd_kd[a]]
                m.actuator_forcelimited[a] = 1
                m.actuator_forcerange[a] = [-TORQUE_LIMIT[a], TORQUE_LIMIT[a]]
                m.actuator_ctrllimited[a] = 0
        self.data = mujoco.MjData(self.model)
        self.ref_data = mujoco.MjData(self.model)
        self.dof_q = self.model.jnt_qposadr[-len(GMT_DOFS):]
        self.dof_v = self.model.jnt_dofadr[-len(GMT_DOFS):]
        self.key_bodies = [self.model.body(n).id for n in KEY_BODIES]
        self.pelvis = self.model.body("pelvis").id
        self.feet = [g for g in range(self.model.ngeom)
                     if self.model.body(self.model.geom_bodyid[g]).name.endswith("ankle_roll_link")
                     and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        # per foot of foot_names: its sole points (geom, point in the geom, radius): the sphere centres
        self.sole_sets = [[(g, np.zeros(3), float(self.model.geom_size[g][0])) for g in self.feet
                           if self.model.geom_bodyid[g] == self.model.body(n).id] for n in FEET]
        self.mass = float(self.model.body_mass.sum())
        self.weight = self.mass * float(-self.model.opt.gravity[2])
        self.tau_ratio = np.zeros(len(GMT_DOFS))  # |torque demand| / limit of the last apply()
        self.report_cfg = {}
        if controller == "harness":  # tools/isaac_replay.py's gains: critically damped per kg of robot
            self.report_cfg = cfg.get("report", {})
            a = cfg.get("assist", {})
            wn = 2 * np.pi * float(a.get("pos_hz", 2.0))
            self.h_kp, self.h_kd = self.mass * wn ** 2, 2 * self.mass * wn
            self.h_kp_rot, self.h_kd_rot = float(a.get("rot_stiffness", 300.0)), float(a.get("rot_damping", 30.0))
            self.h_axes = np.array([1.0, 1.0, 1.0 if a.get("vertical", False) else 0.0])
        self.policy = None
        if controller == "gmt":  # the TorchScript file, evaluated in numpy (no PyTorch needed)
            from .gmt_policy import GMTPolicy

            self.policy = GMTPolicy(policy_path)

    def self_collision_off(self) -> None:
        """Robot geoms collide with the world body's (the floor) only: contype 2 / conaffinity 1 never
        matches another robot geom, and the floor's contype 1 still matches."""
        m = self.model
        robot = (m.geom_bodyid != 0) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        m.geom_contype[robot], m.geom_conaffinity[robot] = 2, 1

    # -- state
    def set_pose(self, data, pos, rot_xyzw, dof, vel=None, ang_vel=None, dof_vel=None, lift: bool = False):
        mj = self.mj
        data.qpos[:3] = pos
        data.qpos[3:7] = [rot_xyzw[3], rot_xyzw[0], rot_xyzw[1], rot_xyzw[2]]
        data.qpos[self.dof_q] = dof
        data.qvel[:] = 0.0
        if vel is not None:
            data.qvel[:3] = vel
            data.qvel[3:6] = quat_rotate_inverse(rot_xyzw[None], ang_vel[None])[0]  # free joint: local angular
            data.qvel[self.dof_v] = dof_vel
        mj.mj_forward(self.model, data)
        if lift:  # start with the soles on the floor, not in it (as the Isaac replay does)
            low = min(float(sole_world(data, pts)[:, 2].min()) for pts in self.sole_sets)
            if low < 0.0:
                data.qpos[2] -= low - 0.001
                mj.mj_forward(self.model, data)

    def reset_to(self, ref: Reference, t: float):
        pos, rot, _, _, dof, _ = (a[0] for a in ref.frame([t]))
        vel, ang, dvel = ref.start_velocities(t)
        self.mj.mj_resetData(self.model, self.data)
        self.set_pose(self.data, pos, rot, dof, vel, ang, dvel, lift=True)
        self.last_action = np.zeros(len(GMT_DOFS))
        self.history = collections.deque([np.zeros(N_PROPRIO) for _ in range(HISTORY)], maxlen=HISTORY)

    def reset_home(self):
        """GMT's own start: keyframe 'home' (standing, 1 m up) and one step."""
        self.mj.mj_resetDataKeyframe(self.model, self.data, 0)
        self.mj.mj_step(self.model, self.data)
        self.last_action = np.zeros(len(GMT_DOFS))
        self.history = collections.deque([np.zeros(N_PROPRIO) for _ in range(HISTORY)], maxlen=HISTORY)

    # -- control
    def policy_target(self, ref: Reference, step: int):
        d = self.data
        dof_pos = d.qpos.astype(np.float32)[-len(GMT_DOFS):]
        dof_vel = d.qvel.astype(np.float32)[-len(GMT_DOFS):]
        quat = d.sensor("orientation").data.astype(np.float32)
        ang_vel = d.sensor("angular-velocity").data.astype(np.float32)
        obs_vel = dof_vel.copy()
        obs_vel[ZERO_VEL_OBS] = 0.0
        prop = np.concatenate([ang_vel * ANG_VEL_SCALE, rpy_wxyz(quat)[:2], (dof_pos - GMT_DEFAULT),
                               obs_vel * DOF_VEL_SCALE, self.last_action])
        obs = np.concatenate([ref.mimic_obs(step), prop, np.array(self.history).reshape(-1)])
        raw = self.policy(obs)  # float32, as the TorchScript module computes
        self.last_action = raw.copy()
        self.history.append(prop)
        return np.clip(raw, -10.0, 10.0) * ACTION_SCALE + GMT_DEFAULT

    def apply(self, target, ref_dof_vel=None) -> bool:
        """Joint drives for one 1 ms step; True when a joint asks for more than its torque limit. The demand
        before clipping, per limit, stays in tau_ratio (the fall diagnosis samples the last step's)."""
        d = self.data
        q, qd = d.qpos[self.dof_q], d.qvel[self.dof_v]
        if self.controller == "gmt":
            tau = (target - q.astype(np.float32)) * GMT_KP - qd.astype(np.float32) * GMT_KD
            d.ctrl[:] = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        else:  # position servo: ctrl = q* + kd/kp qd*, force = kp (ctrl - q) - kd qd = kp (q* - q) + kd (qd* - qd)
            d.ctrl[:] = target + self.pd_kd / self.pd_kp * ref_dof_vel
            tau = self.pd_kp * (target - q) + self.pd_kd * (ref_dof_vel - qd)
        demand = np.abs(tau)
        self.tau_ratio = demand / self.tau_lim
        return bool(np.any(demand > self.tau_lim))

    def pull(self, pos, rot_xyzw, vel, ang_vel) -> tuple[float, float]:
        """The pelvis harness for one 1 ms step, toward the clip's root pose and velocities (world
        frame); returns the size of its force (N) and torque (N m)."""
        d = self.data
        rot = d.xmat[self.pelvis].reshape(3, 3)
        force = self.h_axes * (self.h_kp * (pos - d.qpos[:3]) + self.h_kd * (vel - d.qvel[:3]))
        torque = (self.h_kp_rot * log_rot(matrix_xyzw(rot_xyzw) @ rot.T)
                  + self.h_kd_rot * (ang_vel - rot @ d.qvel[3:6]))  # free joint: local angular velocity
        d.xfrc_applied[self.pelvis, :3] = force  # at the pelvis's centre of mass
        d.xfrc_applied[self.pelvis, 3:] = torque
        return float(np.linalg.norm(force)), float(np.linalg.norm(torque))

    # -- measures
    def _local_bodies(self, data):
        xpos = data.xpos[self.key_bodies] - data.xpos[self.pelvis]
        q = data.qpos[3:7]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        c, s = np.cos(-yaw), np.sin(-yaw)
        return xpos @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def fallen(self, ref_pos, ref_rot) -> str | None:
        cfg = self.fall_cfg
        d = self.data
        z = d.qpos[2]
        up = d.xmat[self.pelvis].reshape(3, 3)[:, 2]
        x, y, zq, w = ref_rot
        ref_up = np.array([2 * (x * zq + w * y), 2 * (y * zq - w * x), 1 - 2 * (x * x + y * y)])
        tilt = np.degrees(np.arccos(np.clip(up @ ref_up, -1.0, 1.0)))
        if tilt > cfg.get("tilt_error_deg", 60.0):
            return "tilt"
        low = cfg.get("min_pelvis_height_m", 0.3)
        if z < low <= ref_pos[2]:  # not while the clip itself lies or crawls that low
            return "low"
        if z < ref_pos[2] - cfg.get("drop_m", 0.25):
            return "drop"
        return None


class RobotSim(G1Sim):
    """Any robot (retlens.robot_profile) in MuJoCo with open-loop stiff PD ("pd") and the pelvis harness
    ("harness"); see the module docstring. Its own model (equality constraints off, a floor added when it
    has none), one position servo per hinge joint in qpos order."""

    def __init__(self, robot: str, controller: str, physics_config: str | None = None):
        import mujoco

        from .robot_profile import SIDES, _geom_low, _zero_data, load

        if controller not in ("pd", "harness"):
            raise ValueError("GMT's tracking policy is trained for the G1; another robot runs pd or harness")
        self.mj, self.controller = mujoco, controller
        prof = load(robot)
        parts = prof.parts  # refuses a robot whose feet have no sole points (robot_profile.derive)
        motor_lim = _motor_limits(prof.model())
        spec = prof.spec()
        if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])
        for a in list(spec.actuators):  # the model's own (motors, servos) give way to the PD servos
            spec.delete(a)
        names = prof.joint_names()
        for n in names:
            spec.add_actuator(name=f"retlens_pd_{n}", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        self.model = m = spec.compile()
        m.opt.timestep = SIM_DT
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        cfg = load_config(physics_config)
        self.mass = float(m.body_mass.sum())
        self.gain_scale = self.mass / G1_MASS
        role = {}
        for limbs, prox, dist in ((parts.legs, "hip", "ankle"), (parts.arms, "arm", "wrist")):
            for s in SIDES:
                limb = limbs[s]
                role.update({j: prox for j in [*limb.proximal, limb.bend]})
                role.update({j: dist for j in limb.distal})
        role.update({j: "waist" for j in parts.waist})
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
        kp, kd, lim = np.zeros(len(names)), np.zeros(len(names)), np.zeros(len(names))
        self.no_torque_limit = []
        for i, j in enumerate(jid):
            kp[i], kd[i] = _gain(cfg, ROLE_JOINT[role.get(j, "other")])
            # the joint's own limit (actuatorfrcrange, URDF effort), else its motor's; none: 1000 N m
            own = float(np.abs(m.jnt_actfrcrange[j]).max()) if m.jnt_actfrclimited[j] else 0.0
            lim[i] = own if own > 0 else motor_lim.get(names[i], 0.0)
            if not lim[i] > 0:
                lim[i] = 1000.0
                self.no_torque_limit.append(names[i])
        kp, kd = kp * self.gain_scale, kd * self.gain_scale
        for a in range(m.nu):  # position servos, as G1Sim's pd / harness
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_gainprm[a, 0] = kp[a]
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_biasprm[a, :3] = [0.0, -kp[a], -kd[a]]
            m.actuator_forcelimited[a] = 1
            m.actuator_forcerange[a] = [-lim[a], lim[a]]
            m.actuator_ctrllimited[a] = 0
        if controller == "harness":
            self.self_collision_off()
        self.pd_kp, self.pd_kd, self.tau_lim = kp, kd, lim
        self.joint_names = names
        self.leg_cols = [i for i, j in enumerate(jid) if j in {x for s in SIDES for x in parts.legs[s].joints}]
        self.foot_names = [prof.body(parts.legs[s].end_body) for s in SIDES]
        self.knee_names = [prof.body(parts.legs[s].lower_body) for s in SIDES]
        self.sole_sets = [list(parts.sole_points[s]) for s in SIDES]
        self.feet = [g for s in SIDES for g in parts.sole_geoms[s]]
        # fall heights in the G1's metres, scaled with this robot's standing pelvis height
        k_h = parts.standing_height / G1_PELVIS_HEIGHT
        fall = dict(cfg.get("fall", {}))
        for key, default in (("min_pelvis_height_m", 0.3), ("drop_m", 0.25)):
            fall[key] = float(fall.get(key, default)) * k_h
        self.fall_cfg = fall
        self.diag_cfg = cfg.get("diagnosis") or {}
        self.imu_noise = {**IMU_NOISE, **(cfg.get("imu_noise") or {})}
        self.assist_limit = float((cfg.get("report") or {}).get("assist_flag_ratio", 0.2))
        self.data = mujoco.MjData(m)
        self.ref_data = mujoco.MjData(m)
        self.dof_q, self.dof_v = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.key_bodies = [parts.chest] + [b for s in SIDES for b in (parts.legs[s].lower_body, parts.legs[s].end_body,
                                                                     parts.arms[s].lower_body, parts.arms[s].tip_body)]
        self.pelvis = parts.root
        self.weight = self.mass * float(-m.opt.gravity[2])
        d0 = _zero_data(m)
        mujoco.mj_comPos(m, d0)
        self.com_height = float(d0.subtree_com[0][2] - min(_geom_low(m, d0, g) for g in self.feet))
        self.tau_ratio = np.zeros(len(names))
        self.report_cfg = {}
        if controller == "harness":
            self.report_cfg = cfg.get("report", {})
            a = cfg.get("assist", {})
            wn = 2 * np.pi * float(a.get("pos_hz", 2.0))
            self.h_kp, self.h_kd = self.mass * wn ** 2, 2 * self.mass * wn
            h = self.com_height
            k_rot = (self.mass * h) / (G1_MASS * G1_COM_HEIGHT)  # as stiff against its tipping as the G1's
            self.h_kp_rot = float(a.get("rot_stiffness", 300.0)) * k_rot
            self.h_kd_rot = float(a.get("rot_damping", 30.0)) * k_rot
            self.h_axes = np.array([1.0, 1.0, 1.0 if a.get("vertical", False) else 0.0])
        self.policy = None
        self.robot_name = prof.name

    def model_text(self) -> str:
        """What a result's json says the model was."""
        n = len(self.no_torque_limit)
        return (f"{self.robot_name} ({len(self.joint_names)} DoF), MuJoCo 1 kHz, the G1's PD gains x {self.gain_scale:.2f} "
                f"(mass {self.mass:.1f} kg / {G1_MASS} kg)"
                + (f", torque limits missing on {n} joints (1000 N m assumed: torque saturation is not judged there)"
                   if n else ""))


def _motor_limits(m) -> dict:
    """{joint name: torque limit} from a model's own joint actuators (models that limit torque on the motor rather
    than on the joint; RobotSim uses it only for a joint without its own limit): the force range times the gear
    (MuJoCo applies gear x force to the joint), or a motor's (fixed gain, no bias) control range times its gain and
    gear; the smaller when both apply. A normalized command (control range within +-1 at gain x gear within 1, as
    the G1 mocap model's placeholder motors) is not a torque and gives none."""
    import mujoco

    out = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        j = int(m.actuator_trnid[a, 0])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        gear = abs(float(m.actuator_gear[a, 0]))
        found = []
        if m.actuator_forcelimited[a]:
            found.append(float(np.abs(m.actuator_forcerange[a]).max()) * gear)
        if (m.actuator_ctrllimited[a] and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
                and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE):
            ctrl = float(np.abs(m.actuator_ctrlrange[a]).max())
            k = abs(float(m.actuator_gainprm[a, 0])) * gear
            if ctrl > 1 or k > 1:
                found.append(ctrl * k)
        found = [x for x in found if x > 0]
        if name and found:
            out[name] = min(min(found), out.get(name, np.inf))
    return out


class SignalRecorder:
    """The signals a simulated motion file carries (SIGNAL_KEYS): begin() at a tick's start, step() after each
    of its 1 ms steps (mj_step leaves the derived quantities of the state it started from, so the first step's
    are the tick's start), end() after the last."""

    def __init__(self, sim: G1Sim):
        mj, m = sim.mj, sim.model
        self.sim, self.mj = sim, mj
        sites = [i for i in range(m.nsite) if "imu" in m.site(i).name.lower()]
        on_root = [i for i in sites if m.site_bodyid[i] == sim.pelvis]
        if sites:
            self.obj, self.obj_id = mj.mjtObj.mjOBJ_SITE, (on_root or sites)[0]
            self.imu = m.site(self.obj_id).name
            self.xmat = lambda d: d.site_xmat[self.obj_id]
        else:  # no IMU in the model: the pelvis's own frame
            self.obj, self.obj_id = mj.mjtObj.mjOBJ_XBODY, sim.pelvis
            self.imu = f"{m.body(sim.pelvis).name} (origin)"
            self.xmat = lambda d: d.xmat[self.obj_id]
        feet = [m.body(n).id for n in sim.foot_names]
        self.geom_foot = {}  # a geom on a foot or on a body under it (toes) -> the foot
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0:
                if b in feet:
                    self.geom_foot[g] = feet.index(b)
                    break
                b = int(m.body_parentid[b])
        self.rec = {k: [] for k in ("time_s", "joint_vel", "root_lin_vel", "root_ang_vel", "imu_quat_wxyz",
                                    "imu_gyro", "imu_acc", "joint_torque", "foot_force", "assist_force",
                                    "assist_torque", "assist_bw", "assist_torque_bw", "restart", "in_clip")}
        self._v6, self._a6, self._f6, self._q4 = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(4)

    def begin(self, t: float, restart: bool, in_clip: bool) -> None:
        d, sim, r = self.sim.data, self.sim, self.rec
        r["time_s"].append(t)
        r["joint_vel"].append(d.qvel[sim.dof_v].copy())
        r["root_lin_vel"].append(d.qvel[:3].copy())
        r["root_ang_vel"].append(d.qvel[3:6].copy())
        r["restart"].append(bool(restart))
        r["in_clip"].append(bool(in_clip))
        self.n, self.quat = 0, None
        self.gyro, self.acc, self.feet = np.zeros(3), np.zeros(3), np.zeros((2, 3))
        self.tau, self.f, self.tq = np.zeros(len(sim.dof_v)), np.zeros(3), np.zeros(3)
        self.fn = self.tn = 0.0  # sizes of the harness's force and torque (the mean of the vectors can cancel out)

    def step(self) -> None:
        mj, sim = self.mj, self.sim
        m, d = sim.model, sim.data
        if self.quat is None:
            mj.mju_mat2Quat(self._q4, self.xmat(d))
            self.quat = self._q4.copy()
        mj.mj_rnePostConstraint(m, d)  # cacc (no accelerometer sensor in the model asks for it)
        mj.mj_objectVelocity(m, d, self.obj, self.obj_id, self._v6, 1)
        mj.mj_objectAcceleration(m, d, self.obj, self.obj_id, self._a6, 1)
        self.gyro += self._v6[:3]
        self.acc += self._a6[3:]
        self.tau += d.qfrc_actuator[sim.dof_v]
        self.f += d.xfrc_applied[sim.pelvis, :3]
        self.tq += d.xfrc_applied[sim.pelvis, 3:]
        self.fn += float(np.linalg.norm(d.xfrc_applied[sim.pelvis, :3]))
        self.tn += float(np.linalg.norm(d.xfrc_applied[sim.pelvis, 3:]))
        if d.ncon:
            c = d.contact
            g1, g2 = c.geom1, c.geom2
            w1, w2 = m.geom_bodyid[g1] == 0, m.geom_bodyid[g2] == 0
            for i in np.flatnonzero(w1 != w2):  # a robot geom on the floor (the world body)
                k = self.geom_foot.get(int(g2[i] if w1[i] else g1[i]))
                if k is None:
                    continue
                mj.mj_contactForce(m, d, int(i), self._f6)  # contact frame, the force on geom2
                f = c.frame[i].reshape(3, 3).T @ self._f6[:3]
                self.feet[k] += f if w1[i] else -f
        self.n += 1

    def end(self) -> None:
        r, n = self.rec, max(self.n, 1)
        r["imu_quat_wxyz"].append(self.quat if self.quat is not None else np.array([1.0, 0, 0, 0]))
        r["imu_gyro"].append(self.gyro / n)
        r["imu_acc"].append(self.acc / n)
        r["joint_torque"].append(self.tau / n)
        r["foot_force"].append(self.feet / n)
        r["assist_force"].append(self.f / n)
        r["assist_torque"].append(self.tq / n)
        r["assist_bw"].append(self.fn / n / self.sim.weight)
        r["assist_torque_bw"].append(self.tn / n / (self.sim.weight * self.sim.com_height))

    def signals(self, falls=()) -> dict:
        """The recorded signals (SIGNAL_KEYS); falls: the times (s) the robot fell, in the clip and after it."""
        sim = self.sim
        out = {k: np.array(v) for k, v in self.rec.items()}
        share = float(sim.diag_cfg.get("contact_force_bw", 0.05))
        out["foot_contact"] = out["foot_force"][..., 2] > share * sim.weight
        out.update(realistic_ticks(out["time_s"], out["assist_bw"], out["assist_torque_bw"], sim.assist_limit, falls),
                   assist_limit=np.float64(sim.assist_limit), body_weight_n=np.float64(sim.weight),
                   com_height_m=np.float64(sim.com_height))
        out["foot_names"] = np.array(list(sim.foot_names))
        out["imu_site"] = np.array(self.imu)
        out["joint_torque_limit"] = np.asarray(sim.tau_lim, dtype=float)
        out["imu_noise"] = dict(sim.imu_noise)
        return out


def realistic_ticks(time_s, assist_bw, assist_torque_bw, limit: float, falls=()) -> dict:
    """{"realistic": (N,) bool} (SIGNAL_KEYS): the harness within limit (of body weight; its torque of the tipping
    torque) and no fall from UNREAL_AROUND_FALL_S[0] before it to [1] after it."""
    t = np.asarray(time_s, dtype=float)
    ok = (np.asarray(assist_bw) <= limit) & (np.asarray(assist_torque_bw) <= limit)
    before, after = UNREAL_AROUND_FALL_S
    for f in falls:
        ok &= ~((t >= f - before - 1e-9) & (t < f + after - 1e-9))
    return {"realistic": ok}


def _quat_wxyz_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def imu_with_noise(sig: dict, seed: int) -> dict:
    """The IMU's noisy copies (SIGNAL_KEYS): white Gaussian noise of configs/physics.yaml imu_noise, the
    orientation turned by a small random rotation in the IMU's frame."""
    cfg = sig["imu_noise"]
    std = np.array([cfg["orientation_rad"], cfg["gyro_rad_s"], cfg["acc_m_s2"]], dtype=float)
    rng = np.random.default_rng(seed)
    q, gyro, acc = sig["imu_quat_wxyz"], sig["imu_gyro"], sig["imu_acc"]
    rv = rng.normal(0.0, std[0], (len(q), 3))
    angle = np.linalg.norm(rv, axis=1, keepdims=True)
    axis = np.divide(rv, angle, out=np.zeros_like(rv), where=angle > 0)
    dq = np.concatenate([np.cos(angle / 2), axis * np.sin(angle / 2)], axis=1)
    return {"imu_quat_wxyz_noisy": _quat_wxyz_mul(q, dq) if len(q) else q.copy(),
            "imu_gyro_noisy": gyro + rng.normal(0.0, std[1], gyro.shape),
            "imu_acc_noisy": acc + rng.normal(0.0, std[2], acc.shape),
            "imu_noise_std": std, "imu_noise_seed": np.int64(seed)}


class FallProbe:
    """What the fall diagnosis (retlens/diagnosis.py) needs from a run, sampled once per control tick:
    sole points (contact sphere centre minus its radius) of the robot and of the clip's pose, the normal
    force of each foot's floor contacts, both CoMs, the left/right foot and knee distances, the torque
    demand per limit of the last 1 ms step and the harness force per body weight over the tick."""

    def __init__(self, sim: G1Sim):
        m = sim.model
        self.sim = sim
        self.foot_bodies = [m.body(n).id for n in sim.foot_names]
        self.knees = [m.body(n).id for n in sim.knee_names]
        # per foot its sole points, padded to one count by repeating the last (they only count by position)
        n = max(len(s) for s in sim.sole_sets)
        self.points = [list(s) + [s[-1]] * (n - len(s)) for s in sim.sole_sets]
        self.geom_foot = {int(g): k for k, s in enumerate(sim.sole_sets) for g, _, _ in s}
        self.rec = {k: [] for k in ("soles", "ref_soles", "com", "ref_com", "force", "feet_m", "knees_m", "tau",
                                    "harness")}
        self._f6 = np.zeros(6)

    def sample(self, ref_data, harness: float = 0.0) -> None:
        """Record this tick: the robot as the fall check sees it, the clip's pose in ref_data, and the
        harness force per body weight since the previous tick."""
        sim, d, m = self.sim, self.sim.data, self.sim.model
        r = self.rec
        r["soles"].append(np.stack([sole_world(d, p) for p in self.points]))
        r["ref_soles"].append(np.stack([sole_world(ref_data, p) for p in self.points]))
        r["com"].append(d.subtree_com[sim.pelvis].copy())
        r["ref_com"].append(ref_data.subtree_com[sim.pelvis].copy())
        force = np.zeros(len(self.foot_bodies))
        if d.ncon:
            g1, g2 = d.contact.geom1, d.contact.geom2
            w1, w2 = m.geom_bodyid[g1] == 0, m.geom_bodyid[g2] == 0
            for i in np.flatnonzero(w1 != w2):  # a robot geom on the floor (the world body)
                k = self.geom_foot.get(int(g2[i] if w1[i] else g1[i]))
                if k is not None:
                    sim.mj.mj_contactForce(m, d, int(i), self._f6)
                    force[k] += abs(self._f6[0])  # contact frame: normal first
        r["force"].append(force)
        x = d.xpos
        r["feet_m"].append(float(np.linalg.norm(x[self.foot_bodies[0]] - x[self.foot_bodies[1]])))
        r["knees_m"].append(float(np.linalg.norm(x[self.knees[0]] - x[self.knees[1]])))
        r["tau"].append(sim.tau_ratio.copy())
        r["harness"].append(float(harness))

    def signals(self, fall_ticks: list[int]):
        """diagnosis.FallSignals of the ticks sampled so far; fall_ticks: every tick a restart followed
        (in the clip and in the hold), where the simulation's ZMP is filtered apart."""
        from . import stability
        from .analysis import floor_track, slowest_sole_speed
        from .diagnosis import FallSignals
        from .qc import QCConfig

        r = {k: np.array(v, dtype=float) for k, v in self.rec.items()}
        fps = 1.0 / CONTROL_DT
        contact_h = QCConfig().support_contact_height
        sim_track = stability.balance_track(r["com"], r["soles"], fps, 0.0, contact_h,
                                            breaks=[k + 1 for k in fall_ticks])  # the floor is at z = 0
        ref_low = r["ref_soles"][..., 2].min(-1)
        ref_floor = floor_track(ref_low, slowest_sole_speed(r["ref_soles"], fps), fps)  # retargets drift
        ref_track = stability.balance_track(r["ref_com"], r["ref_soles"], fps, ref_floor, contact_h)
        harness = self.sim.controller == "harness"
        return FallSignals(fps=fps, feet=list(self.sim.foot_names), ref_soles=r["ref_soles"], soles=r["soles"],
                           foot_force=r["force"], weight=self.sim.weight, tau_ratio=r["tau"],
                           joint_names=list(self.sim.joint_names), sim_track=sim_track,
                           distances={"feet": r["feet_m"], "knees": r["knees_m"]},
                           harness=r["harness"] if harness else None, assist=1.0 if harness else 0.0,
                           ref_track=ref_track)


def run(sim: G1Sim, ref: Reference, hold_s: float = 1.0, grace_s: float = 0.5, home: bool = False,
        duration_s: float | None = None, progress=None) -> Result:
    """Simulate the clip, then hold_s on its last pose. A fall restarts from the clip at that time (and is
    not checked again for grace_s). Falls and torque limits in the hold are reported apart from the clip's.
    Falls get their first cause (fall_diagnosis; not from GMT's own start, home)."""
    mj = sim.mj
    total = duration_s if duration_s is not None else ref.length + hold_s
    n_ctrl = int(round(total / CONTROL_DT))
    if home:
        sim.reset_home()
    else:
        sim.reset_to(ref, 0.0)
    times, roots, quats, dofs = [], [], [], []
    joint_err, body_err, height_err, tilt_err, corr = [], [], [], [], []
    falls, causes, hold_falls, hold_causes, drift_at_fall = [], [], [], [], []
    fall_ticks, hold_ticks = [], []
    sat = {True: 0, False: 0}  # steps over a torque limit, in the clip / in the hold
    steps = {True: 0, False: 0}
    harness = sim.controller == "harness"
    pull_f, pull_f_max, pull_t = [], [], []  # per control tick in the clip: mean / max force, mean torque
    pull_last = 0.0  # mean harness force over the last tick's steps (N), in the clip or the hold
    probe, probe_error = None, None
    rec = SignalRecorder(sim)
    if not home:
        try:
            probe = FallProbe(sim)
        except Exception as e:  # never fail a run over its diagnosis: the fall rules still say what happened
            probe_error = f"{type(e).__name__}: {e}"
    last_reset = 0.0
    step_t = np.arange(DECIMATION) * SIM_DT
    for k in range(n_ctrl):
        t = k * CONTROL_DT
        in_clip = t <= ref.length
        restarted = False
        pos, rot, vel, ang, dof, dvel = ref.frame([t])
        pos, rot, dof = pos[0], rot[0], dof[0]
        sim.set_pose(sim.ref_data, pos, rot, dof)  # the clip's pose at this tick (its last pose in the hold)
        if probe is not None:  # before the fall check and its restart: a fall's tick holds the fallen state
            try:
                probe.sample(sim.ref_data, pull_last / sim.weight)
            except Exception as e:  # never fail a run over its diagnosis
                probe, probe_error = None, f"{type(e).__name__}: {e}"
        if not home and t - last_reset >= grace_s:
            cause = sim.fallen(pos, rot)
            if cause:
                if in_clip:
                    falls.append(round(t, 3))
                    causes.append(cause)
                    fall_ticks.append(k)
                else:
                    hold_falls.append(round(t, 3))
                    hold_causes.append(cause)
                    hold_ticks.append(k)
                drift_at_fall.append(float(np.linalg.norm(sim.data.qpos[:2] - pos[:2])))
                sim.reset_to(ref, t)
                last_reset = t
                restarted = True
        # the state the controller sees at this tick (50 Hz)
        d = sim.data
        times.append(t)
        roots.append(d.qpos[:3].copy())
        quats.append(d.qpos[3:7].copy())
        dofs.append(d.qpos[sim.dof_q].copy())
        rec.begin(t, restarted, in_clip)
        if in_clip:
            joint_err.append(d.qpos[sim.dof_q] - dof)
            body_err.append(np.linalg.norm(sim._local_bodies(d) - sim._local_bodies(sim.ref_data), axis=1).mean())
            height_err.append(d.qpos[2] - pos[2])
            up = d.xmat[sim.pelvis].reshape(3, 3)[:, 2]
            ref_up = sim.ref_data.xmat[sim.pelvis].reshape(3, 3)[:, 2]
            tilt_err.append(np.degrees(np.arccos(np.clip(up @ ref_up, -1.0, 1.0))))
        if sim.controller == "gmt":
            target = sim.policy_target(ref, k)
            if in_clip:
                corr.append(target - dof)
            for _ in range(DECIMATION):
                sat[in_clip] += sim.apply(target)
                steps[in_clip] += 1
                mj.mj_step(sim.model, sim.data)
                rec.step()
        else:
            pos_s, rot_s, _, _, dof_s, _ = ref.frame(t + step_t)
            dvel_s = ref.pd_velocity(t + step_t)
            if harness:
                vel_s, ang_s = ref.harness_velocity(t + step_t)
                forces, torques = np.zeros(DECIMATION), np.zeros(DECIMATION)
            for i in range(DECIMATION):
                sat[in_clip] += sim.apply(dof_s[i], dvel_s[i])
                steps[in_clip] += 1
                if harness:
                    forces[i], torques[i] = sim.pull(pos_s[i], rot_s[i], vel_s[i], ang_s[i])
                mj.mj_step(sim.model, sim.data)
                rec.step()
            if harness:
                pull_last = forces.mean()
            if harness and in_clip:
                pull_f.append(forces.mean())
                pull_f_max.append(forces.max())
                pull_t.append(torques.mean())
        rec.end()
        if progress and k % 25 == 0:  # every 0.5 s simulated (RetLens's runner cancels from here)
            progress(k, n_ctrl)
    je = np.degrees(np.array(joint_err)) if joint_err else np.zeros((0, len(sim.joint_names)))
    legs = list(sim.leg_cols)
    end_pos = ref.frame([min(total, ref.length)])[0][0]
    final_drift = float(np.linalg.norm(sim.data.qpos[:2] - end_pos[:2]))
    metrics = {
        "controller": sim.controller,
        "simulated_s": round(total, 3),
        "clip_s": round(ref.length, 3),
        "falls": len(falls),  # inside the clip
        "fall_times_s": falls,
        "fall_causes": causes,
        "first_fall_s": falls[0] if falls else None,
        "hold_falls": len(hold_falls),  # standing on the last pose after the clip
        "hold_fall_times_s": hold_falls,
        "hold_fall_causes": hold_causes,
        "joint_rmse_deg": round(float(np.sqrt(np.mean(je ** 2))), 2) if je.size else None,
        "leg_joint_rmse_deg": round(float(np.sqrt(np.mean(je[:, legs] ** 2))), 2) if je.size else None,
        "body_error_cm": round(100 * float(np.mean(body_err)), 2) if body_err else None,
        "pelvis_height_error_cm": round(100 * float(np.mean(np.abs(height_err))), 2) if height_err else None,
        "tilt_error_deg": round(float(np.mean(tilt_err)), 2) if tilt_err else None,
        # a restart puts the robot back on the clip's root, so the end drift only means something without falls
        "root_drift_m": round(final_drift, 3) if not falls and not hold_falls else None,
        "root_drift_max_m": round(max(drift_at_fall + [final_drift]), 3),
        "policy_correction_deg": round(float(np.degrees(np.mean(np.abs(corr)))), 2) if corr else None,
        "torque_saturated_ratio": round(sat[True] / max(steps[True], 1), 4),
        "hold_torque_saturated_ratio": round(sat[False] / steps[False], 4) if steps[False] else None,
        # joints without a torque limit (1000 N m assumed): saturation is not judged there
        "torque_limits_missing": len(sim.no_torque_limit),
    }
    if harness:
        metrics.update(harness_metrics(sim, np.array(pull_f), np.array(pull_f_max), np.array(pull_t),
                                       len(falls), metrics["torque_saturated_ratio"]))
    metrics.update(fall_diagnosis(sim, probe, fall_ticks, hold_ticks, causes, hold_causes, probe_error))
    return Result(sim.controller, np.array(times), np.array(roots), np.array(quats), np.array(dofs), metrics,
                  list(sim.joint_names), rec.signals(falls + hold_falls))


def _plain(x):
    """numpy scalars / arrays and tuples inside x as plain Python (json)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def fall_diagnosis(sim: G1Sim, probe: FallProbe | None, fall_ticks: list[int], hold_ticks: list[int],
                   causes: list[str], hold_causes: list[str], error: str | None = None) -> dict:
    """The first cause of every fall (retlens/diagnosis.py) from the probe's ticks: first_fall_cause,
    fall_diagnosis (in the clip) and hold_fall_diagnosis (in the hold), each diagnosis with the fall rule
    as "rule". All ticks are diagnosed in order (a window never reaches back past the previous restart)
    with DIAG_SETTLE ticks of settling and min_frames counted at 50 Hz: round(min_frames * 50 / 30), 3 for
    the configured 2. No falls: nothing to compute (no balance tracks). A failure gives
    fall_diagnosis_error instead (json-safe in any case)."""
    out = {"first_fall_cause": None, "fall_diagnosis": [], "hold_fall_diagnosis": []}
    ticks = sorted(fall_ticks + hold_ticks)
    if not ticks:
        return out
    if probe is None:  # recording failed: say why (as it was), the fall rules still tell what happened
        return {**out, "fall_diagnosis_error": error or "nothing was recorded"}
    try:
        from . import diagnosis

        cfg = sim.diag_cfg
        min_frames = max(1, int(round(int(cfg.get("min_frames", 2)) * (1.0 / CONTROL_DT) / DIAG_CONFIG_FPS)))
        diags = diagnosis.diagnose_falls(probe.signals(ticks), cfg, ticks, settle=DIAG_SETTLE, min_frames=min_frames,
                                         chronic_needs_run=True)
        rules = {**dict(zip(fall_ticks, causes)), **dict(zip(hold_ticks, hold_causes))}
        by_tick = {k: {**d, "rule": rules[k]} for k, d in zip(ticks, diags)}
        clip, hold = [by_tick[k] for k in fall_ticks], [by_tick[k] for k in hold_ticks]
        got = _plain({"first_fall_cause": clip[0]["primary_cause"] if clip else None, "fall_diagnosis": clip,
                      "hold_fall_diagnosis": hold})
        json.dumps(got)  # save_result writes it outside this try
        return got
    except Exception as e:  # never fail a run over its diagnosis: the fall rules still say what happened
        return {**out, "fall_diagnosis_error": f"{type(e).__name__}: {e}"}


def _stats(x: np.ndarray, digits: int = 3) -> dict:
    if not len(x):
        return {"mean": None, "p95": None, "max": None}
    return {"mean": round(float(x.mean()), digits), "p95": round(float(np.percentile(x, 95)), digits),
            "max": round(float(x.max()), digits)}


def harness_metrics(sim: G1Sim, force: np.ndarray, force_max: np.ndarray, torque: np.ndarray, falls: int,
                    saturated: float) -> dict:
    """The harness's numbers and the clip's verdict, named as tools/isaac_replay.py --physics names them
    (configs/physics.yaml "report"); here per 20 ms control tick, and torque saturation per 1 ms step."""
    rep = sim.report_cfg
    flag = float(rep.get("assist_flag_ratio", 0.2))
    bw = force / sim.weight
    flagged = float((bw > flag).mean()) if len(bw) else 0.0
    issues = []
    if falls:
        issues.append(f"{falls} fall(s)")
    if flagged > float(rep.get("max_flagged_ratio", 0.05)):
        issues.append(f"harness > {flag:.0%} body weight in {flagged:.1%} of frames")
    if saturated > float(rep.get("max_saturated_ratio", 0.05)):
        issues.append(f"torque limits exceeded in {saturated:.1%} of frames")
    return {"robot_mass_kg": round(sim.mass, 2),
            "harness_force_per_body_weight": _stats(bw),
            "harness_force_max_per_body_weight": _stats(force_max / sim.weight),
            "harness_torque_nm": _stats(torque, 1),
            "harness_flag_ratio": flag,
            "harness_flagged_ratio": round(flagged, 4),
            "consistent": not issues,
            "issues": issues}


def result_motion(res: Result, name: str, joint_names: list[str]) -> RobotMotion:
    """The simulated motion in the project's robot npz layout (joints the simulation does not drive stay 0)."""
    col = {n: i for i, n in enumerate(joint_names)}
    dof = np.zeros((len(res.times), len(joint_names)))
    for j, n in enumerate(res.joint_names):
        if n in col:
            dof[:, col[n]] = res.dof_pos[:, j]
    return RobotMotion(name=name, joint_names=list(joint_names), root_pos=res.root_pos, root_quat=res.root_quat,
                       dof_pos=dof, fps=1.0 / CONTROL_DT, source="policy_replay")


def signal_arrays(res: Result, joint_names: list[str], seed: int) -> dict:
    """res.signals as the file stores them (SIGNAL_KEYS): joint columns in joint_names's order (joints the
    simulation does not drive stay 0), plus the IMU's noisy copies."""
    sig = res.signals
    if not sig:
        return {}
    col = {n: i for i, n in enumerate(joint_names)}
    pairs = [(j, col[n]) for j, n in enumerate(res.joint_names) if n in col]
    src, dst = [p[0] for p in pairs], [p[1] for p in pairs]

    def joints(a, fill=0.0):
        out = np.full(a.shape[:-1] + (len(joint_names),), fill, dtype=float)
        out[..., dst] = a[..., src]
        return out

    simulated = np.zeros(len(joint_names), dtype=bool)
    simulated[dst] = True
    out = {k: v for k, v in sig.items() if k not in ("imu_noise", "joint_vel", "joint_torque", "joint_torque_limit")}
    out.update(joint_vel=joints(sig["joint_vel"]), joint_torque=joints(sig["joint_torque"]),
               joint_torque_limit=joints(sig["joint_torque_limit"], 1000.0), joint_simulated=simulated,
               signals_version=np.int64(SIGNALS_VERSION))
    out.update(imu_with_noise(sig, seed))
    return {k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64 else v)
            for k, v in out.items()}


def realistic_summary(arrays: dict) -> dict:
    """{"realistic_pct", "assist_limit"} of a simulated motion's signals inside the clip (in_clip), for its json."""
    if "realistic" not in arrays:
        return {}
    clip = np.asarray(arrays.get("in_clip", np.ones(len(arrays["realistic"]), bool)), dtype=bool)
    ok = np.asarray(arrays["realistic"], dtype=bool)[clip]
    return {"realistic_pct": round(100.0 * float(ok.mean()), 1) if ok.size else None,
            "assist_limit": float(arrays["assist_limit"])}


def save_result(res: Result, out_npz: str, joint_names: list[str], info: dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    name = os.path.splitext(os.path.basename(out_npz))[0]
    noise = res.signals.get("imu_noise") or IMU_NOISE
    seed = (int(noise.get("seed", 0)) * 1000003 + zlib.crc32(name.encode("utf-8"))) & 0x7FFFFFFF
    arrays = signal_arrays(res, joint_names, seed)
    result_motion(res, name, joint_names).save_npz(out_npz, arrays)
    extra = {"signals": {"keys": {k: SIGNAL_KEYS[k] for k in SIGNAL_KEYS if k in arrays},
                         "imu": str(arrays["imu_site"]), "fps": 1.0 / CONTROL_DT,
                         **realistic_summary(arrays)}} if arrays else {}
    with open(os.path.splitext(out_npz)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump({**info, "policy_replay": res.metrics, **extra}, f, ensure_ascii=False, indent=1)
    return out_npz
