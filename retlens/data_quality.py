"""데이터 품질: whether each frame of a retargeted robot motion is fit to learn from, by the criteria the
humanoid motion-data papers use, each as a share of frames, so a dataset (and a correction of it) reads as
one number, the same for any task (walking, dancing, carrying):

  key          Korean          a frame fails when                                          source
  pose         자세 어긋남     a limb or the trunk points more than 10 deg away from the     PHUMA Motion Fidelity (its
                               person's (thigh, shin, upper arm, forearm; trunk = pelvis to   per-link orientation part)
                               the middle of the shoulders)
  joint        관절 한계       a joint beyond 98 % of its range or of its speed limit         PHUMA Joint Feasibility
  floating     발 뜸           the person stands still on a foot (planted()) and the         PHUMA Non-Floating
                               robot's sole is more than 1 cm above the floor
  penetration  바닥 뚫림       a sole more than 1 cm below the floor                          PHUMA Non-Penetration,
                                                                                              PhysDiff, GMR
  skating      발 미끄러짐     the person stands still on a foot and the robot's slides      PHUMA Non-Skating, PhysDiff
                               faster than 10 cm/s (its slowest sole point: a foot rolling over
                               its heel or toe is not sliding)
  collision    몸 겹침         robot body parts more than 3 cm into each other (the hand's    GMR, NMR self-collision
                               own parts and fingers excepted)

무결함 프레임 (good) = a frame failing none. The floor is z = 0, where physics and a training run put it.
Whether the person stands on a foot comes from the person's ankle (retarget_quality.contacts), so it is the
capture's intent, not the robot's.

Papers: PHUMA (Lee et al. 2025, arXiv 2510.26236, sec. 3.2: "the percentage of frames satisfying a physical
criterion"), Retargeting Matters / GMR (Araujo et al. 2025, arXiv 2510.02252: ground penetration,
self-intersection and sudden joint jumps make tracking policies hard to learn), Make Tracking Easy / NMR
(arXiv 2603.22201, sec. IV-C), PhysDiff (Yuan et al., ICCV 2023).

    measure(m, sole, sole_speed, human_contact, human_foot_speed, pose_err, collision, limits, skip=())
        -> (metrics, frames)
"""

from __future__ import annotations

import numpy as np

POSE_DEG = 10.0  # a limb pointing further than this from the person's is not the person's motion
LIMIT_SHARE = 0.98  # of a joint's range limits and speed limit
FLOAT_M = 0.01  # a standing foot's sole this far above the floor floats
SINK_M = 0.01  # a sole this far below the floor goes through it
SKATE_MPS = 0.10  # a standing foot sliding faster than this skates
VERSION = 1  # bump when a criterion changes (cached batch rows are then measured again)

# (key, Korean name, what fails, paper); the order is the table's
CRITERIA = (
    ("pose", "자세 어긋남", "팔다리나 몸통이 사람과 10° 넘게 다른 쪽을 가리킴", "PHUMA"),
    ("joint", "관절 한계", "관절이 가동 범위나 속도 한계의 98 %를 넘음", "PHUMA"),
    ("floating", "발 뜸", "사람은 발을 딛고 멈춰 있는데 로봇 발바닥이 바닥에서 1 cm 넘게 뜸", "PHUMA"),
    ("penetration", "바닥 뚫림", "발바닥이 바닥 아래로 1 cm 넘게 들어감", "PHUMA, PhysDiff, GMR"),
    ("skating", "발 미끄러짐", "사람은 발을 딛고 멈춰 있는데 로봇 발이 10 cm/s 넘게 미끄러짐", "PHUMA, PhysDiff"),
    ("collision", "몸 겹침", "로봇 몸끼리 3 cm 넘게 파고듦", "GMR, NMR"),
)
KO = {k: ko for k, ko, _, _ in CRITERIA}
GOOD = "good_frames_pct"
KEYS = {k: f"bad_{k}_pct" for k, *_ in CRITERIA}  # metrics key of each criterion: % of frames failing it
GOOD_KO = "무결함 프레임"


def definition_ko() -> str:
    """무결함 프레임 in words with the six criteria and their thresholds (for the app's tooltips)."""
    return "무결함 프레임: 아래 여섯 결함이 하나도 없는 프레임의 비율\n" + "\n".join(
        f"- {ko}: {fails}" for _, ko, fails, _ in CRITERIA)


def joint_frames(m, limits: dict, skip=()) -> np.ndarray:
    """(T,) a joint beyond LIMIT_SHARE of its range limits (lower + 2 % of |lower|, upper - 2 % of |upper|, as
    PHUMA's 0.98 q_max / 0.98 q_min) or of its speed limit. limits: name -> (lower, upper, max velocity)."""
    q = m.dof_pos
    T = len(q)
    bad = np.zeros(T, dtype=bool)
    if T == 0 or not limits:
        return bad
    vel = np.abs(np.diff(q, axis=0)) * m.fps if T > 1 else np.zeros((0, q.shape[1]))
    vel = np.concatenate([vel[:1], vel]) if len(vel) else np.zeros_like(q)
    margin = 1.0 - LIMIT_SHARE
    for i, n in enumerate(m.joint_names):
        if n in skip or n not in limits:
            continue
        lo, hi, vmax = limits[n]
        col = q[:, i]
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            bad |= (col < lo + margin * abs(lo)) | (col > hi - margin * abs(hi))
        if vmax and np.isfinite(vmax) and vmax > 0:
            bad |= vel[:, i] > LIMIT_SHARE * vmax
    return bad


def planted(human_contact: np.ndarray, human_foot_speed: np.ndarray) -> np.ndarray:
    """(T, 2) the person stands still on that foot: on the floor (retarget_quality.contacts) and the ankle slower
    than SKATE_MPS at the robot's size. A foot rolling onto its heel or off its toe moves the ankle: not
    planted, so neither foot's float nor slide is judged in a step's first and last frames."""
    return np.asarray(human_contact, dtype=bool) & (np.asarray(human_foot_speed, dtype=float) < SKATE_MPS)


def measure(m, sole: np.ndarray, sole_speed: np.ndarray, human_contact: np.ndarray | None,
            human_foot_speed: np.ndarray | None, pose_err: np.ndarray | None, collision: np.ndarray | None,
            limits: dict, skip=()) -> tuple[dict, dict]:
    """({good_frames_pct, bad_<key>_pct...}, {key: (T,) bool failing frames}) of a robot motion m. sole (T, 2):
    each foot's lowest sole point height (m); sole_speed (T, 2): its slowest sole point's horizontal speed (m/s);
    human_contact (T, 2): the person's foot is on the floor, human_foot_speed (T, 2): their ankle's horizontal
    speed at the robot's size (m/s; together: planted); pose_err (T,): the largest limb angle to the person's
    (deg); collision (T,): body parts in each other. Without the person (a robot motion file) the criteria
    needing them are not measured and there is no 무결함 프레임: ({}, {})."""
    T = m.num_frames
    if T < 2 or human_contact is None or human_foot_speed is None or pose_err is None or collision is None:
        return {}, {}
    sole = np.asarray(sole, dtype=float)
    stand = planted(human_contact, human_foot_speed)
    frames = {
        "pose": np.nan_to_num(np.asarray(pose_err, dtype=float), nan=0.0) > POSE_DEG,
        "joint": joint_frames(m, limits, skip),
        "floating": (stand & (sole > FLOAT_M)).any(1),
        "penetration": (sole < -SINK_M).any(1),
        "skating": (stand & (np.asarray(sole_speed, dtype=float) > SKATE_MPS)).any(1),
        "collision": np.asarray(collision, dtype=bool),
    }
    bad = np.zeros(T, dtype=bool)
    for f in frames.values():
        bad |= f
    out = {GOOD: float(100 * (~bad).mean())}
    out.update({KEYS[k]: float(100 * f.mean()) for k, f in frames.items()})
    return out, frames


def fmt(v) -> str:
    """A share of frames as the tables show it: whole percent, one decimal below 10 (none: 0)."""
    if v is None or not np.isfinite(v):
        return "–"
    if v == 0:
        return "0"
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"
