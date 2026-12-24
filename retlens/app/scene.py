"""The motion scene shared by the viewers: loaded motions, playback, physics / video
jobs, analysis data and their 3D drawing in a viser scene. No widgets here; a front end
(tools/compare_viewer.py in the browser, retlens/app/editor.py on the desktop) binds
its controls to the attributes and methods below and listens for changes:

    scene = MotionScene(server, load_robot_urdf(urdf), SceneOptions(...))
    scene.listen(lambda event, payload: ...)   # "items", "item", "labels", "status", "time", "log"
    scene.add("data/raw/cmu_bvh/02_01.bvh")
    scene.tick(dt)                              # advance playback and pose everything

Listeners can be called from worker threads (physics / video jobs finishing); a GUI
toolkit that needs its own thread has to marshal them (the Qt editor uses a signal).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import warnings
from dataclasses import astuple, dataclass, replace
from typing import Callable

import numpy as np

from .. import analysis, motion_labels, objects, paths, policy_runner, problems, settings
from ..compare import Item, compute_metrics, file_warnings, load_item, load_skeleton, measured_human
from ..diagnosis import CAUSE_KO, cause_counts_text, evidence_text
from ..physics_runner import PHYSICS_CONFIG, PhysicsJob, PhysicsRunner
from ..rotations import matrix_to_quat, quat_mul, quat_to_matrix
from ..video import VideoRunner, VideoSpec, video_key
from .robots import REGIONS, OverlayBatch, RobotBatch, align_on_pelvis, set_props

ROOT = paths.REPO_ROOT
DEFAULT_URDF = paths.robot_urdf()  # dev: ..\GMR\assets\unitree_g1\...; installed: shipped with the program
PHYSICS_CACHE = paths.cache_dir("physics")
POLICY_CACHE = paths.cache_dir("policy")
VIDEO_DIR = paths.video_dir()
# 균형 제어 in physics mode: MuJoCo with the pelvis harness / with no controller / with GMT's tracking
# policy (retlens/policy_runner.py), or Isaac PhysX with the pelvis harness (its scale: MotionScene.assist)
BALANCE = {"harness": "보조 힘 (MuJoCo)", "pd": "없음 (MuJoCo)", "gmt": "추적 정책 (GMT)", "isaac": "보조 힘 (Isaac)"}
# Isaac Sim (its physics mode, its recordings) is a developer option: 환경 설정 > 개발용 (settings.dev_isaac)
DEV_ISAAC_OFF = "Isaac Sim은 개발용 기능입니다. 환경 설정 > 개발용에서 켜야 씁니다"
BALANCE_TAG = {"harness": "MuJoCo 보조 힘", "pd": "MuJoCo 제어 없음", "gmt": "GMT"}  # in the robots' labels
MODE_SHORT = {"harness": "보조 힘", "pd": "없음", "gmt": "GMT"}  # the metric table's 재생 방식 row
# 리타게팅 보정 (MotionScene.set_retarget) as the front ends offer it
SWING_CLEARANCE_CM = 2.0  # the recommended swing clearance
SWING_MAX_CM = 10.0  # the most it takes (0: off)
RETARGET_NOTE = "다음에 여는 사람 모션부터 적용됩니다. 이미 연 모션은 그대로라, 같은 파일을 다시 열면 보정 전후를 나란히 봅니다"
RETARGET_TIPS = {
    "foot_flat": "서 있는 발의 발바닥을 바닥에 평평하게 붙입니다. 두 다리와 골반 높이로 맞추고(골반이 1–3 cm 내려갈 수 있음), "
                 "움직이는 발과 팔·허리는 그대로입니다. CMU 143번처럼 발끝이 들린 채 뒤꿈치로만 서는 리타겟용입니다",
    "swing": f"바닥을 스치는 스윙 발을 바닥에서 {SWING_CLEARANCE_CM:g} cm 이상 띄웁니다(권장 설정). 물리에서 발끝이 걸려 "
             "넘어지는 것을 줄입니다",
    "self_collision": "서로 파고든 로봇 부위를 떼어 놓습니다. 손·팔이 엉덩이나 몸통에 들어가면 그 팔의 어깨·팔꿈치를, "
                      "다리끼리 닿으면 서 있지 않은 다리의 고관절을 조금 움직입니다(골반·허리·디딤 다리는 그대로)",
    "optimize": "모든 프레임의 관절 각도와 골반을 조금씩 움직여 고칩니다. 팔다리는 사람과 같은 쪽을 가리키게, 관절은 "
                "범위 안에, 사람이 딛고 선 발은 바닥에 붙어 미끄러지지 않게, 발은 바닥 위에 있게 합니다. 원래 "
                "리타게팅에서 많이 벗어나지 않고 떨리지 않게 하면서, 어긋난 정도의 점수 합이 가장 작아지도록 150번 "
                "고쳐 나갑니다(PHUMA 논문의 PhySINK 방식, 모션 하나에 몇 초). 몸 겹침은 고치지 않습니다",
}
FALL_RULE_KO = {"tilt": "기울어짐", "low": "골반 낮음", "drop": "원본보다 낮음"}  # policy_replay's fall rules
PALETTE = [(230, 90, 50), (50, 125, 215), (60, 165, 90), (150, 90, 190), (215, 165, 40), (110, 110, 110),
           (0, 160, 170), (200, 70, 140)]
GRAPH_FIXED = ("골반 높이 (m)", "골반 수평속도 (m/s)")
QUALITY_SECTION, EXTRA_SECTION = "데이터 품질 (논문 기준)", "부가 지표"
METRIC_ROWS = [  # (label, metrics key, format); key None: a section's title row
    ("길이 (s)", "duration", "{:.1f}"),
    (QUALITY_SECTION, None, ""),
    ("무결함 프레임 (%)", "good_frames_pct", "{:.1f}"), ("자세 어긋남 (%)", "bad_pose_pct", "{:.1f}"),
    ("관절 한계 (%)", "bad_joint_pct", "{:.1f}"), ("발 뜸 (%)", "bad_floating_pct", "{:.1f}"),
    ("바닥 뚫림 (%)", "bad_penetration_pct", "{:.1f}"), ("발 미끄러짐 (%)", "bad_skating_pct", "{:.1f}"),
    ("몸 겹침 (%)", "bad_collision_pct", "{:.1f}"),
    (EXTRA_SECTION, None, ""),
    ("리타게팅 점수", "retarget_grade", "{}"), ("자세 재현 오차 (°)", "pose_err_deg", "{:.1f}"),
    ("발 접촉 불일치 (%)", "contact_mismatch_pct", "{:.1f}"),
    ("물체 닿음 재현 (%)", "hand_obj_reach_pct", "{:.0f}"), ("손–물체 거리 (cm)", "hand_obj_err_cm", "{:.1f}"),
    ("관절 가속도 (rad/s²)", "acc_mean", "{:.1f}"),
    ("관절 저크 (rad/s³)", "jerk_mean", "{:.0f}"), ("최대 관절속도 (rad/s)", "vel_max", "{:.1f}"),
    ("발 최저점 (cm)", "sole_min_cm", "{:.1f}"), ("스윙 발 바닥 근접 (%)", "swing_low_pct", "{:.1f}"),
    ("CoM 지지 밖 (%)", "com_out_pct", "{:.1f}"), ("ZMP 지지 밖 (%)", "zmp_out_pct", "{:.1f}"),
    ("정적 불균형 (%)", "static_unbalanced_pct", "{:.1f}"), ("QC", "qc", "{}"),
    ("물리: 보조 힘 (체중 %)", "phys_harness_pct", "{:.1f}"), ("물리: 현실과 가까움 (%)", "phys_realistic_pct", "{:.0f}"),
    ("물리: 넘어짐", "phys_falls", "{}"),
    ("물리: 넘어짐 원인", "phys_fall_causes", "{}"), ("물리: 몸 위치 오차 (cm)", "phys_body_error_cm", "{:.1f}"),
    ("물리: 토크 한계 초과 (%)", "phys_saturated_pct", "{:.1f}"), ("물리 판정", "phys_ok", "{}"),
]
METRIC_SECTIONS = {label for label, key, _ in METRIC_ROWS if key is None}
# properties of the retarget itself: the table keeps them in physics mode (from the kinematic motion)
RETARGET_ROWS = {"retarget_grade", "pose_err_deg", "contact_mismatch_pct", "hand_obj_reach_pct", "hand_obj_err_cm",
                 "good_frames_pct", "bad_pose_pct", "bad_joint_pct", "bad_floating_pct", "bad_penetration_pct",
                 "bad_skating_pct", "bad_collision_pct"}
METRIC_NOTES = (
    "데이터 품질 (논문 기준): 프레임마다 자세 어긋남(팔다리·몸통이 사람과 10° 넘게 다름), 관절 한계(범위·속도 한계의 98 % "
    "넘음), 발 뜸(사람은 딛고 멈췄는데 로봇 발이 1 cm 넘게 뜸), 바닥 뚫림(1 cm 넘게 들어감), 발 미끄러짐(사람은 딛고 "
    "멈췄는데 10 cm/s 넘게 미끄러짐), 몸 겹침(3 cm 넘게 파고듦)을 보고, 하나도 없으면 무결함 프레임입니다. 부가 지표는 원인을 "
    "찾을 때 봅니다. RMSE: 기준과 겹치는 구간의 관절별 RMSE 중앙값(시간 오프셋 반영). 물리 행: 시뮬레이션 결과만. 물리 "
    "모드에서는 데이터 품질과 리타게팅 행 말고 다른 행도 시뮬레이션된 동작으로 잽니다.")
# Every row of metric_table, by topic, with what it measures (the editor shows these on hover).
METRIC_HELP = [
    ("기본", [
        ("재생 방식", "기구학 = 리타게팅 결과를 그대로 재생합니다. MuJoCo · 보조 힘 = MuJoCo에서 관절 PD와 골반 보조 힘으로 "
                   "시뮬레이션한 결과입니다. MuJoCo · 없음 / GMT = 같은 MuJoCo에서 제어기 없이(개루프 PD) 또는 GMT 추적 정책으로 "
                   "보조 힘 없이 시뮬레이션한 결과입니다. 물리 x1 = Isaac PhysX로 시뮬레이션한 결과이고, x 뒤 숫자는 골반 보조 힘 "
                   "배율입니다(x0 = 보조 없음)."),
        ("길이 (s)", "모션 길이."),
    ]),
    (QUALITY_SECTION + ": 학습 데이터로 쓸 수 있는 프레임 비율. 동작 종류와 상관없이 같은 기준", [
        (QUALITY_SECTION, "휴머노이드 모션 데이터 논문들이 쓰는 기준(PHUMA, GMR, PhysDiff 등)으로 프레임마다 문제를 봅니다. "
                          "사람 모션을 리타게팅한 것만 잽니다. 보정 효과의 추천 보정도 이 기준으로 고릅니다."),
        ("무결함 프레임 (%)", "아래 여섯 문제가 하나도 없는 프레임의 비율. 높을수록 좋은 데이터입니다. 데이터셋 전체는 모든 "
                         "모션의 프레임을 합쳐 셉니다."),
        ("자세 어긋남 (%)", "로봇의 허벅지·정강이·위팔·아래팔·몸통 중 하나라도 사람과 10° 넘게 다른 쪽을 가리키는 프레임 "
                         "비율(PHUMA의 Motion Fidelity). 보정이 동작을 너무 바꾸면 여기서 늘어납니다."),
        ("관절 한계 (%)", "어느 관절이든(손가락은 뺌) 가동 범위나 속도 한계의 98 %를 넘은 프레임 비율(PHUMA의 Joint "
                       "Feasibility). 로봇이 그 동작을 그대로 할 수 없는 곳입니다."),
        ("발 뜸 (%)", "사람은 발을 딛고 멈춰 있는데 로봇 발바닥이 바닥에서 1 cm 넘게 뜬 프레임 비율(PHUMA의 Non-Floating). "
                    "바닥은 물리와 같은 높이 0입니다."),
        ("바닥 뚫림 (%)", "발바닥이 바닥 아래로 1 cm 넘게 들어간 프레임 비율(PHUMA의 Non-Penetration, PhysDiff, GMR)."),
        ("발 미끄러짐 (%)", "사람은 발을 딛고 멈춰 있는데 로봇 발이 10 cm/s 넘게 미끄러지는 프레임 비율(PHUMA의 "
                         "Non-Skating, PhysDiff). 발뒤꿈치나 발끝으로 구르는 것은 미끄러짐이 아닙니다."),
        ("몸 겹침 (%)", "로봇 몸끼리 3 cm 넘게 파고든 프레임 비율(충돌 형상 기준, 같은 손 안끼리는 뺌; GMR, NMR의 "
                      "self-collision). 손이 엉덩이·몸통·다른 손을 뚫는 경우가 대부분입니다."),
    ]),
    (EXTRA_SECTION + ": 원인을 찾을 때 보는 값. 동작 종류에 따라 달라 데이터 품질에는 넣지 않음", [
        (EXTRA_SECTION, "원인을 찾을 때 보는 값입니다. 동작 종류(걷기, 점프, 물건 들기)에 따라 정상 값이 달라서 좋은 "
                        "데이터인지 판단하는 데는 쓰지 않습니다."),
        ("리타게팅 점수", "0–100 점과 등급(85 이상 좋음, 70 이상 보통, 그 밖은 나쁨). 자세 재현 오차, 발 접촉 불일치 등이 "
                     "기준을 넘은 만큼 깎는 RetLens 자체 점수입니다. 무엇이 깎였는지는 인스펙터에 나옵니다."),
        ("자세 재현 오차 (°)", "허벅지·정강이·위팔·아래팔(좌우)과 몸통(골반 → 양 어깨 가운데)이 사람과 다른 방향을 가리키는 "
                          "각도의 평균. 로봇의 크기·비율과 상관없이, 팔다리가 사람과 같은 쪽을 향하는지만 봅니다."),
        ("발 접촉 불일치 (%)", "사람과 로봇 중 한쪽 발만 바닥에 닿아 있는 프레임 비율(발마다). 닿음은 발목 높이·속도로 정하고, "
                           "기준은 각자의 다리 길이 단위입니다."),
        ("물체 닿음 재현 (%)", "물체가 있는 모션만. 사람 손(손바닥 가운데나 손가락 뿌리 중 하나)이 물체 표면 6 cm 안에 있는 "
                           "프레임에서, 로봇의 같은 손(손바닥 점)도 6 cm에 사람 손바닥의 여유를 더한 거리 안에 있는 비율. "
                           "손가락으로 쥔 공도 셉니다. 물체 위치는 사람 스켈레톤처럼 로봇 크기에 맞춰 옮기고, 물체 크기는 "
                           "실제 그대로입니다."),
        ("손–물체 거리 (cm)", "같은 프레임들에서 로봇 손바닥 점과 그 물체 표면 사이 거리의 평균(여유를 빼지 않은 값). 크면 "
                            "리타겟된 손이 물체를 잡지 못합니다(팔 길이·비율 차이)."),
        ("관절 가속도 (rad/s²)", "모든 관절 각가속도 크기의 평균. 클수록 떨림."),
        ("관절 저크 (rad/s³)", "각가속도 변화율 크기의 평균. 떨림에 가장 민감합니다."),
        ("최대 관절속도 (rad/s)", "가장 빨리 움직인 관절의 속도."),
        ("발 최저점 (cm)", "클립 전체에서 발이 가장 낮게 내려간 높이. 음수면 바닥 아래입니다."),
        ("스윙 발 바닥 근접 (%)", "0.5 m/s 넘게 움직이는 발이 바닥(디딤발 높이를 따라감) 1 cm 안을 지나는 비율. "
                             "높으면 물리에서 발끝이 걸려 비틀거립니다."),
    ]),
    ("부가: 균형 (발이 닿은 프레임 기준)", [
        ("CoM 지지 밖 (%)", "질량중심(CoM)의 바닥 투영이 지지다각형 밖인 비율. 걷는 중에는 정상 동작도 높게 나옵니다."),
        ("ZMP 지지 밖 (%)", "ZMP가 지지다각형 밖인 비율."),
        ("정적 불균형 (%)", "몸이 거의 멈춰 있는데(CoM < 0.1 m/s) CoM 투영이 지지다각형 밖 2 cm 넘게 0.2 s 이상 있는 "
                         "프레임 비율. 5%를 넘으면 QC가 WARN입니다."),
    ]),
    ("기준 모션과 비교", [
        ("기준 대비 다리 RMSE (°)", "기준과 겹치는 구간(시간 오프셋 반영)에서 다리 관절별 RMSE의 중앙값."),
        ("기준 대비 전체 RMSE (°)", "같은 방식으로 모든 관절의 RMSE 중앙값."),
        ("QC", "검증 결과: PASS / WARN / FAIL (사용 설명서의 \"검증(QC) 기준\")."),
    ]),
    ("부가: 물리 (시뮬레이션 결과에만, 동작 종류에 따라 다름)", [
        ("물리: 보조 힘 (체중 %)", "골반을 받쳐 준 보조 힘의 평균, 체중 대비(보조 힘 모드: MuJoCo, Isaac). MuJoCo 균형 제어 "
                                "없음·GMT는 보조 힘이 없어 0입니다."),
        ("물리: 현실과 가까움 (%)", "MuJoCo 결과만: 실제 로봇도 잴 수 있었던 순간의 비율(클립 안). 보조 힘이 체중의 20%를 넘거나(회전 "
                                 "힘은 로봇을 넘어뜨리는 힘의 20%), 넘어지기 1초 전부터 0.25초 뒤까지는 뺍니다. 빠진 곳은 타임라인에 "
                                 "'현실과 다름'으로 칠해집니다. 기준은 configs/physics.yaml의 report.assist_flag_ratio."),
        ("물리: 넘어짐", "시뮬레이션에서 넘어진 횟수(클립 안). 넘어지면 그 시각의 원본 자세로 다시 시작해 셉니다."),
        ("물리: 넘어짐 원인", "넘어짐(클립 안)마다 직전 0.75초에서 먼저 시작된 조건(1차 원인)의 횟수: 발끝 걸림, 발 "
                          "미끄러짐, 자기충돌 근접, 토크 포화, 지지면 이탈, 보조 힘 급증. 많은 순(Isaac은 앞 20회만)."),
        ("물리: 몸 위치 오차 (cm)", "MuJoCo 결과만: 골반 기준 몸통·무릎·발목·팔꿈치·손 위치가 원본과 다른 정도의 평균. "
                              "추적 정책은 관절을 바꿔서라도 몸을 원본 자리에 두려 하므로, 관절 RMSE보다 이 값이 따라간 정도를 잘 보여 줍니다."),
        ("물리: 토크 한계 초과 (%)", "관절 토크가 모터 한계를 넘은 비율(Isaac은 프레임, MuJoCo는 1 ms 스텝)."),
        ("물리 판정", "통과, 또는 걸린 기준들(넘어짐, 보조 힘 과다, 토크 한계 초과 등; MuJoCo 없음·GMT는 넘어짐만). 칸에는 "
                     "첫 항목만 나옵니다."),
    ]),
]
METRIC_HELP_FOOTER = "물리 모드에서는 물리 행 말고 다른 행도 시뮬레이션된 동작으로 잽니다."
METRIC_DESC = {name: desc for _, rows in METRIC_HELP for name, desc in rows}


def quality_text(m: dict, top: int = 3) -> str:
    """'61% · 문제: 발 미끄러짐 22%, 발 뜸 18%': a motion's 무결함 프레임 and its largest problems (retlens.data_quality)."""
    from ..data_quality import CRITERIA, KEYS, fmt

    good = m.get("good_frames_pct")
    if good is None:
        return "-"
    left = sorted(((m.get(KEYS[k]) or 0.0, ko) for k, ko, *_ in CRITERIA), reverse=True)
    left = [f"{ko} {fmt(v)}%" for v, ko in left[:top] if v >= 0.5]
    return f"{fmt(good)}%" + (f" · 문제: {', '.join(left)}" if left else " · 문제 없음")


def retarget_text(foot_flat: bool, swing_clearance_cm: float, self_collision: bool, optimize: bool = False) -> str:
    """'디딤발 평평 + 스윙 발 2 cm' / '보정 없음': the corrections a motion was retargeted with."""
    swing = float(swing_clearance_cm or 0.0)
    on = [name for name, yes in (("디딤발 평평", foot_flat), (f"스윙 발 {swing:g} cm", swing > 0),
                                 ("품질 최적화", optimize), ("자기 관통", self_collision)) if yes]
    return " + ".join(on) or "보정 없음"


def retarget_values(r: dict | None) -> tuple:
    """(foot_flat, swing_clearance_cm, self_collision, optimize) of a motion's Item.retarget (or a saved one)."""
    r = r or {}
    return (bool(r.get("foot_flat")), float(r.get("swing_clearance_cm") or 0.0), bool(r.get("self_collision")),
            bool(r.get("optimize")))


def rel(path: str) -> str:
    """For display: relative to the repository when inside it (dev layout), else absolute."""
    return paths.rel(path)


def _quiet_remove(handle) -> None:
    """remove() without viser's "already removed node" warnings: ViserUrdf.remove() removes
    each link frame before the link frames nested in it."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Attempted to remove already removed node")
        handle.remove()


def hexcolor(c) -> str:
    return "#%02x%02x%02x" % tuple(c)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def heading(q_wxyz: np.ndarray) -> float:
    x = quat_to_matrix(q_wxyz)[:, 0]  # body x axis in the world
    return float(np.arctan2(x[1], x[0]))


def human_scale(item: Item) -> float:
    """Uniform scale that puts the source skeleton on the robot (GMR scales positions)."""
    return objects.human_scale(item.human, item.robot)


def decimate(mesh, cell: float):
    """Vertex clustering on a cell-sized grid: enough detail for a viewer, far fewer
    bytes to send per robot (the G1 STLs are 18.5 MB). A Mesh (mjcf_draw), so drawing the robot needs no trimesh."""
    from .mjcf_draw import Mesh

    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    _, inv = np.unique(np.floor(v / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    counts = np.bincount(inv)
    nv = np.zeros((counts.size, 3))
    np.add.at(nv, inv, v)
    nv /= counts[:, None]
    nf = inv[f]
    nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
    _, first = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
    return Mesh(nv, nf[np.sort(first)])


G1_HEIGHT = 1.325  # m: the built-in G1's height, the size the view's distances were set for


DRAWING_CACHE = paths.cache_dir("drawing")


def drawing_cache_key(path: str, cell: float) -> str:
    """What a URDF's drawing depends on: the URDF's text, the size and time of each mesh file it names (found as
    yourdfpy finds them: beside the URDF, package:// paths from its folder up), the grid and the yourdfpy version."""
    import hashlib
    from importlib import metadata

    from .mjcf_draw import DRAWING_VERSION

    with open(path, "rb") as f:
        text = f.read()
    h = hashlib.sha1(text)
    h.update(f"|{DRAWING_VERSION}|{cell:.6g}|".encode())
    try:
        h.update(metadata.version("yourdfpy").encode())
    except Exception:  # noqa: BLE001 - no package metadata (frozen): the RetLens version stands for it
        from .. import __version__

        h.update(__version__.encode())
    here = os.path.dirname(os.path.abspath(path))
    for name in sorted(set(re.findall(rb'filename\s*=\s*"([^"]+)"', text))):
        rel = name.decode("utf-8", "replace")
        tries = [os.path.join(here, rel)]
        if rel.startswith("package://"):
            rest = rel[len("package://"):]
            tail = rest.split("/", 1)[1] if "/" in rest else rest
            up = here
            for _ in range(4):
                tries += [os.path.join(up, rest), os.path.join(up, tail)]
                up = os.path.dirname(up)
        found = next((p for p in tries if os.path.isfile(p)), None)
        st = os.stat(found) if found else None
        h.update(f"|{rel}|{found}|{st.st_size if st else -1}|{st.st_mtime_ns if st else -1}".encode())
    return h.hexdigest()[:20]


def load_robot_urdf(path: str, cell: float = 0.004, log: Callable = print):
    """The robot URDF with meshes simplified on a cell-sized grid (0 = full detail), as a Drawing (mjcf_draw).
    Kept in the drawing cache: the URDF and its meshes are read again (yourdfpy and trimesh, seconds) only when one
    of its files changes."""
    from . import mjcf_draw

    key = cache = None
    try:
        key = drawing_cache_key(path, cell)
        cache = os.path.join(DRAWING_CACHE, f"{os.path.splitext(os.path.basename(path))[0]}_{key}.npz")
        if os.path.isfile(cache):
            d = mjcf_draw.load_drawing(cache, key)
            if d is not None:
                n = sum(len(m.faces) for m in d.scene.geometry.values())
                log(f"robot meshes from the drawing cache: {n} triangles ({cell * 1000:g} mm grid)")
                return d
    except Exception as e:  # noqa: BLE001 - an unreadable cache: read the URDF as before
        log(f"robot drawing cache not used ({type(e).__name__}: {e})")
    import yourdfpy

    urdf = yourdfpy.URDF.load(path, build_scene_graph=True, load_meshes=True, build_collision_scene_graph=False,
                              load_collision_meshes=False)
    d = mjcf_draw.freeze(_simplified(urdf, cell, log))
    if cache:
        try:
            mjcf_draw.save_drawing(d, cache, key)
        except Exception as e:  # noqa: BLE001 - a folder that cannot be written: drawn the slow way next time too
            log(f"robot drawing cache not written ({type(e).__name__}: {e})")
    return d


def part_regions(robots: RobotBatch, prof) -> list[str]:
    """Body regions of the drawn parts (겹쳐 비교 per region) from the robot's limbs (robot_profile), so a robot
    whose link names say nothing of left / right still has them; names the model does not know keep the guess from
    the name (as do all of them when MuJoCo or the limbs are missing)."""
    try:
        region, model = prof.parts.region, prof.model()
    except Exception:
        return list(robots.part_regions)
    import mujoco as mj

    out = []
    for name, guess in zip(robots.part_names, robots.part_regions):
        b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        if b < 0 and "__" in name:  # a virtual link of the MJCF drawing: <body>__<joint>
            b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name.split("__")[0])
        if b < 0:
            out.append(guess)
        elif b in region:
            side, kind, _ = region[b]
            out.append(("왼" if side == "left" else "오른") + ("다리" if kind == "leg" else "팔"))
        else:
            out.append(REGIONS[0])
    return out


def load_robot_drawing(robot: str | None, urdf: str | None = None, cell: float = 0.004, log: Callable = print):
    """What the window draws the robot with: ``urdf`` when given, else the robot's own URDF
    (the G1's, or the user's model when it is one), else its MJCF (retlens.app.mjcf_draw), so
    any robot RetLens retargets to can be shown."""
    from ..robot_profile import load as load_robot

    if urdf:
        return load_robot_urdf(urdf, cell, log)
    prof = load_robot(robot)
    if prof.urdf:
        return load_robot_urdf(prof.urdf, cell, log)
    from .mjcf_draw import MjcfDrawing

    return _simplified(MjcfDrawing(prof.model()), cell, log)


def _simplified(urdf, cell: float, log: Callable):
    if cell > 0:
        geo = urdf.scene.geometry
        before = sum(len(g.faces) for g in geo.values())
        for k in list(geo):
            geo[k] = decimate(geo[k], cell)
        after = sum(len(g.faces) for g in geo.values())
        log(f"robot meshes simplified for display: {before} -> {after} triangles ({cell * 1000:g} mm grid)")
    return urdf


@dataclass
class SceneOptions:
    """How motions are loaded and where jobs write (the viewers' command-line options)."""
    robot: str = "unitree_g1"  # registry key or the robot's MJCF / URDF path (retlens.robot_profile)
    urdf: str | None = None  # a URDF to draw it with instead of its own model
    smooth: float = 6.0
    foot_flat: bool = False
    swing_clearance_cm: float = 0.0
    self_collision: bool = False
    optimize: bool = False  # 품질 최적화 (retlens.quality_opt)
    fps: float = 30.0
    csv_fps: float = 30.0
    smpl_model_dir: str | None = None
    max_shift: float = 3.0
    physics_config: str = PHYSICS_CONFIG
    isaac_accept_eula: bool = False
    video_dir: str = VIDEO_DIR
    library: list | None = None
    balance: str = "harness"  # 균형 제어 in physics mode (BALANCE)


def add_scene_arguments(ap) -> None:
    """Command-line options shared by the browser viewer and the desktop editor."""
    ap.add_argument("inputs", nargs="*", help="motion files (human ones are retargeted)")
    ap.add_argument("--robot", default=None,
                    help="the robot: unitree_g1 or the path of any humanoid's MJCF / URDF (default: 환경 설정, "
                         "else unitree_g1)")
    ap.add_argument("--urdf", default=None, help="draw the robot with this URDF instead of its own model")
    ap.add_argument("--smooth", type=float, default=6.0, help="smoothing for retargeted inputs (Hz, 0 = off)")
    ap.add_argument("--foot-flat", action="store_true",
                    help="retargeted inputs: stand feet that stand still flat on the floor with the legs and "
                         "pelvis height (for retargets that stand on their heels, CMU subject 143)")
    ap.add_argument("--swing-clearance", type=float, default=0.0, metavar="CM",
                    help="lift swing feet of retargeted inputs to at least CM off the floor (0 = off; 2 recommended)")
    ap.add_argument("--self-collision", action="store_true",
                    help="retargeted inputs: push apart robot parts that go through each other (hands into hips)")
    ap.add_argument("--optimize", action="store_true",
                    help="retargeted inputs: 품질 최적화, every frame moved a little towards the 데이터 품질 criteria")
    ap.add_argument("--fps", type=float, default=30.0, help="retarget output frame rate")
    ap.add_argument("--csv-fps", type=float, default=30.0, help="frame rate of Unitree csv files")
    ap.add_argument("--smpl-model-dir", default=None,
                    help="folder holding smplx/SMPLX_*.npz (default: 환경 설정, $SMPL_MODEL_DIR, models/ in the repository)")
    ap.add_argument("--max-shift", type=float, default=3.0, help="search range of the automatic time alignment (s)")
    ap.add_argument("--mesh-cell", type=float, default=0.004,
                    help="simplify robot meshes on this grid (m) before sending them to the browser; 0 = full detail")
    ap.add_argument("--body-mesh", action="store_true", help="draw SMPL-X inputs as body meshes from the start")
    ap.add_argument("--library", action="append", default=None, metavar="DIR",
                    help="folder to list in the motion picker (repeatable; default: data/raw, data/samples, "
                         "data/retargeted, data/uploads, reports and the 환경 설정 folders)")
    ap.add_argument("--physics", action="store_true", help="start in physics mode")
    ap.add_argument("--balance", choices=tuple(BALANCE), default="harness",
                    help="physics mode's balance control: harness = MuJoCo with the pelvis harness (default), "
                         "pd = MuJoCo with no controller, gmt = MuJoCo with GMT's tracking policy, "
                         "isaac = Isaac PhysX with the pelvis harness")
    ap.add_argument("--video-dir", default=None, help="where \"동영상 저장\" writes its MP4s (default: 환경 설정, "
                                                      "else reports/videos/viewer)")
    ap.add_argument("--physics-config", default=PHYSICS_CONFIG, help="PhysX settings for physics mode (yaml)")
    ap.add_argument("--isaac-accept-eula", action="store_true",
                    help="you accept the NVIDIA Omniverse EULA; physics mode runs Isaac Sim with OMNI_KIT_ACCEPT_EULA=YES")


def scene_options(args) -> SceneOptions:
    """Options from the command line; what it leaves out comes from 환경 설정 (retlens.settings)."""
    s = settings.load()
    smpl = args.smpl_model_dir or settings.find_smpl(s).path or paths.smpl_model_dir()
    return SceneOptions(robot=args.robot or settings.robot_spec(s), urdf=args.urdf, smooth=args.smooth,
                        foot_flat=getattr(args, "foot_flat", False),
                        swing_clearance_cm=args.swing_clearance, self_collision=getattr(args, "self_collision", False),
                        optimize=getattr(args, "optimize", False), fps=args.fps, csv_fps=args.csv_fps, smpl_model_dir=smpl, max_shift=args.max_shift,
                        physics_config=args.physics_config, isaac_accept_eula=args.isaac_accept_eula,
                        video_dir=args.video_dir or settings.video_dir(s), library=args.library,
                        balance=getattr(args, "balance", "harness"))


@dataclass
class ViewSettings:
    """What the 3D view shows; front ends edit these and call MotionScene.view_changed()."""
    side_by_side: bool = True
    spacing: float = 1.8
    align: bool = True
    show_humans: bool = True
    human_beside: bool = True  # skeleton next to the robot, not inside it
    body_mesh: bool = False  # SMPL-X inputs as a body surface instead of sticks
    robot_translucent: bool = False
    show_labels: bool = True
    show_label_now: bool = True  # the labelled segment being played, under each robot's name tag (motion_labels)
    # which tracks' segments the name tag shows (tag_tracks): comma separated names, "" = the labels' first track
    # only (a labeler's main lane, e.g. 단계), "*" = every track
    label_tracks: str = ""
    show_balance: bool = True
    show_objects: bool = True  # props and furniture of the capture (FBX), with the robot
    show_object_paths: bool = True  # where the moving ones go over the clip
    show_problems: bool = True  # problem spans on the timeline's motion bars (retlens.problems)
    speed: float = 1.0
    loop: bool = True


GHOST_COLOR = (200, 206, 218)  # the reference motion in an overlay comparison
PROBLEM_NAMES = {**{k: name for k, (name, _c) in problems.KINDS.items()}, "fall": "넘어짐"}
OBJECT_COLORS = [(214, 170, 92), (120, 170, 200), (160, 196, 120), (200, 140, 170), (170, 150, 210), (190, 190, 190)]
OBJECT_MAX_FACES = 6000  # object meshes above this are simplified for the view (on a 5 mm grid)
OBJECT_PATH_STEP_S = 0.1  # spacing of the path points
OBJECT_DOT_M = 0.02  # radius of the dot on an object node without a shape (retlens.props)
TAG_GAP_M = 0.25  # name tags start this far over the robot's highest point this frame (MotionScene._lift_tags)
TAG_COMPARE_UP_M = 0.3  # overlay comparison: B's tag over A's
# Name tags: fixed size on screen, drawn by the view page itself (TAG_JS) as HTML boxes over the 3D view. Their
# backgrounds are see-through (TAG_BG_ALPHA: the motions matter more than the tags), and where two meet the one
# behind is cut away under the one in front, so the motions show through every tag but a tag never shows through
# another (viser's own labels draw every label's text over every label's background). Each motion's viser label
# nodes ("label", "now") stay hidden and only carry the tag's place (their pose) and text; TAG_NODE carries, as
# JSON, which tags show, their text and the selected motion's.
TAG_BG_ALPHA = 0.35  # opacity of a tag's white background (its text has a white halo to stay readable)
TAG_NODE = "/retlens_tags"
TAG_WRAP_EM = 16.0  # a tag line wider than this (in letter heights, _text_width) wraps (tag_lines)
TAG_CHAR_EM = 0.62  # an upper bound of a narrow (Latin) letter's width, in letter heights; a wide one (Hangul) 1.0
TAG_BREAKS = (" · ", " + ", "/", "_", " ")  # where a long tag line may wrap, tried in this order
TAG_TIE_M = 0.3  # two tags whose depths differ less than this: the one further right on screen is in front
# Wheel zoom (also in TAG_JS): viser dollies by a fixed ratio per wheel step, so far out each step shrinks an
# already small picture by few pixels and zooming out feels slower and slower. Beyond DOLLY_NEAR_M the step grows
# with the square root of the distance, up to DOLLY_MAX_X times the base speed.
DOLLY_SPEED = 0.3  # viser's own speed: the step near the robots
DOLLY_NEAR_M = 8.0
DOLLY_MAX_X = 4.0
# The view page's tag layer: reads TAG_NODE and the hidden label nodes from viser's client state (window.
# __viserSceneTree, window.__viserMutable: camera, nodes), and every frame places one box per shown tag at its
# node's screen point (bottom-centre), in front-to-back order: the selected motion's tag first, then the nearer
# (camera depth), then, within TAG_TIE_M, the one further right. A tag is clipped (clip-path, even-odd) to its box
# minus the boxes of the tags in front of it.
TAG_JS = r"""
(() => {
  if (window.__retlensTags) return;
  window.__retlensTags = true;
  const NODE = "%NODE%", TIE = %TIE%;
  let layer = null, last = "", state = {sel: "", tags: []};
  const boxes = new Map();
  const style = document.createElement("style");
  style.textContent = ".rl-tag{position:absolute;left:0;top:0;transform:translate(-50%,-100%);" +
    "background:rgba(255,255,255,%BGALPHA%);color:#111;font:11px/1.3 'Malgun Gothic',sans-serif;padding:2px 6px;" +
    "border-radius:3px;white-space:pre;border:1px solid rgba(0,0,0,.22);pointer-events:none;user-select:none;" +
    "text-shadow:0 0 2px #fff,0 0 2px #fff,0 0 3px #fff}" +
    ".rl-tag.rl-sel{border-color:#2a78d6;box-shadow:0 0 0 1px #2a78d6}";
  document.head.appendChild(style);
  function cutaway(w, h, holes) {
    // clip-path keeping the box (w x h) minus the union of holes ([x0, y0, x1, y1] in the box): the union as
    // disjoint cells on the holes' edges, so even-odd cuts each covered spot once
    const xs = [...new Set(holes.flatMap(q => [q[0], q[2]]))].sort((a, b) => a - b);
    const ys = [...new Set(holes.flatMap(q => [q[1], q[3]]))].sort((a, b) => a - b);
    const f = v => v.toFixed(1);
    let d = `M0 0H${f(w)}V${f(h)}H0Z`;
    for (let j = 0; j + 1 < ys.length; j++) {
      const y0 = ys[j], y1 = ys[j + 1], ym = (y0 + y1) / 2;
      let run = null;
      for (let i = 0; i + 1 < xs.length; i++) {
        const xm = (xs[i] + xs[i + 1]) / 2;
        const covered = holes.some(q => xm > q[0] && xm < q[2] && ym > q[1] && ym < q[3]);
        if (covered && run === null) run = xs[i];
        if (!covered && run !== null) { d += `M${f(run)} ${f(y0)}H${f(xs[i])}V${f(y1)}H${f(run)}Z`; run = null; }
      }
      if (run !== null) d += `M${f(run)} ${f(y0)}H${f(xs[xs.length - 1])}V${f(y1)}H${f(run)}Z`;
    }
    return `path(evenodd, "${d}")`;
  }
  function rotate(q, v) {  // quaternion (w, x, y, z) applied to v
    const [w, x, y, z] = q, [a, b, c] = v;
    const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
    return [a + w * tx + y * tz - z * ty, b + w * ty + z * tx - x * tz, c + w * tz + x * ty - y * tx];
  }
  function world(M, name) {
    // the node's position in three.js's world: its own and its ancestors' poses (none: identity), up to the root
    // node "" (viser's turn of its Z-up scene into three.js's Y-up)
    if (!M.nodePoseData[name]) return null;
    let p = [0, 0, 0];
    for (let n = name; ; n = n.slice(0, n.lastIndexOf("/"))) {
      const pose = M.nodePoseData[n];
      if (pose) {
        const r = rotate(pose.wxyz, p);
        p = [r[0] + pose.position[0], r[1] + pose.position[1], r[2] + pose.position[2]];
      }
      if (!n) break;
    }
    return p;
  }
  function frame() {
    requestAnimationFrame(frame);
    const M = window.__viserMutable, T = window.__viserSceneTree;
    if (!M || !T || !M.camera || !M.canvas) return;
    const cc = M.cameraControl;  // wheel zoom: a bigger step the further out (DOLLY_* in scene.py)
    if (cc) cc.dollySpeed = %DOLLY% * Math.min(%DOLLYMAX%, Math.max(1, Math.sqrt(cc.distance / %DOLLYNEAR%)));
    if (!layer || !layer.isConnected) {
      const host = M.canvas.parentElement;
      if (!host) return;
      layer = document.createElement("div");
      layer.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;overflow:hidden;" +
        "pointer-events:none;z-index:1";
      host.appendChild(layer);
      boxes.clear();
    }
    const st = T.getState();
    const node = st[NODE];
    const text = node && node.message && node.message.props ? node.message.props.text : "";
    if (text !== last) {
      last = text;
      try { state = JSON.parse(text || "{}"); } catch (e) { state = {sel: "", tags: []}; }
    }
    const cam = M.camera;
    cam.updateMatrixWorld();
    const V = cam.matrixWorldInverse.elements, P = cam.projectionMatrix.elements;
    const W = layer.clientWidth, H = layer.clientHeight;
    const shown = [];
    for (const t of state.tags || []) {
      const p = world(M, t.n);
      if (!p) continue;
      const x = V[0] * p[0] + V[4] * p[1] + V[8] * p[2] + V[12], y = V[1] * p[0] + V[5] * p[1] + V[9] * p[2] + V[13],
            z = V[2] * p[0] + V[6] * p[1] + V[10] * p[2] + V[14];
      const cx = P[0] * x + P[4] * y + P[8] * z + P[12], cy = P[1] * x + P[5] * y + P[9] * z + P[13],
            cw = P[3] * x + P[7] * y + P[11] * z + P[15];
      if (cw <= 1e-6) continue;  // behind the camera
      shown.push({t, sx: (cx / cw + 1) / 2 * W, sy: (1 - cy / cw) / 2 * H, depth: -z, sel: t.m === state.sel});
    }
    shown.sort((a, b) => (b.sel - a.sel) || (Math.abs(a.depth - b.depth) >= TIE ? a.depth - b.depth : b.sx - a.sx));
    const keep = new Set(), front = [];  // front: the screen boxes of the tags placed so far (all in front)
    shown.forEach((s, i) => {
      keep.add(s.t.n);
      let el = boxes.get(s.t.n);
      if (!el) { el = document.createElement("div"); el.className = "rl-tag"; layer.appendChild(el); boxes.set(s.t.n, el); }
      el.style.display = "";
      if (el.textContent !== s.t.x || !el.__w) {  // its size, measured when its text changes
        el.textContent = s.t.x;
        el.__w = el.offsetWidth;
        el.__h = el.offsetHeight;
      }
      el.classList.toggle("rl-sel", s.sel);
      el.style.zIndex = String(10000 - i);
      el.style.transform = `translate(${s.sx.toFixed(1)}px,${s.sy.toFixed(1)}px) translate(-50%,-100%)`;
      const w = el.__w, h = el.__h, x0 = s.sx - w / 2, y0 = s.sy - h;
      const holes = [];
      for (const b of front) {
        const l = Math.max(x0, b[0]), t = Math.max(y0, b[1]), r = Math.min(x0 + w, b[2]), u = Math.min(y0 + h, b[3]);
        if (r > l && u > t) holes.push([l - x0, t - y0, r - x0, u - y0]);
      }
      const clip = holes.length ? cutaway(w, h, holes) : "";
      if (el.__clip !== clip) { el.style.clipPath = clip; el.__clip = clip; }
      front.push([x0, y0, x0 + w, y0 + h]);
    });
    for (const [n, el] of boxes) if (!keep.has(n)) el.style.display = "none";
  }
  requestAnimationFrame(frame);
})();
"""


def tag_tracks(setting: str, tracks: list[str]) -> list[str] | None:
    """The tracks a name tag shows (ViewSettings.label_tracks): the names listed (comma separated) that the labels
    have, in the labels' track order; "" = the first track only; "*" = all (None)."""
    want = [x.strip() for x in (setting or "").split(",") if x.strip()]
    if "*" in want:
        return None
    if not want:
        return tracks[:1]
    return [t for t in tracks if t in want]


def _text_width(s: str) -> float:
    """Upper bound of a line's width in letter heights: wide (East Asian) letters 1, the rest TAG_CHAR_EM."""
    return sum(1.0 if ord(ch) >= 0x1100 else TAG_CHAR_EM for ch in s)


def tag_lines(text: str, width: float = TAG_WRAP_EM) -> str:
    """The tag text with every line wider than width (letter heights, _text_width) wrapped at the last break
    (TAG_BREAKS: ' · ', ' + ', '/', '_', ' ') that fits, the break kept at the end of the line
    ('a_long_motion_' / 'name_01'); a run with no break that fits is cut where it reaches the width."""
    out = []
    for line in text.split("\n"):
        while _text_width(line) > width:
            fit = 1  # the longest start of the line that fits (at least one letter)
            while fit < len(line) and _text_width(line[:fit + 1]) <= width:
                fit += 1
            cut = 0
            for b in TAG_BREAKS:
                k = line.rfind(b, 1, fit - len(b) + 1)
                if k > 0:
                    cut = k + len(b)
                    break
            cut = cut or fit
            out.append(line[:cut].rstrip())
            line = line[cut:].lstrip()
        out.append(line)
    return "\n".join(out)


FLOOR_MIN_M = 40.0  # the floor is at least this square, centred on what is open (MotionScene._update_floor)
FLOOR_MARGIN_M = 4.0  # floor beyond the farthest robot path (skeleton beside it, props, name tags)
DIFF_COLORS = ((245, 205, 40), (240, 130, 30), (220, 40, 35))  # at 1x, 2x, 3x the tolerance


@dataclass
class CompareSettings:
    """겹쳐 비교: motion B is drawn on motion A's pelvis (moved there, and turned to A's pelvis
    heading when `heading`). A is a translucent ghost; of B only the parts more than tol_cm
    away from A's are drawn, coloured yellow (tol) -> orange (2 tol) -> red (3 tol and more).
    The pair's skeletons and balance marks are hidden meanwhile."""
    on: bool = False
    ref: Item | None = None  # A
    item: Item | None = None  # B
    heading: bool = True
    tol_cm: float = 3.0
    ghost_opacity: float = 0.3

    def key(self) -> tuple:
        return self.on, id(self.ref), id(self.item), self.heading, self.tol_cm, self.ghost_opacity


def diff_colors(d_cm: np.ndarray, tol_cm: float) -> np.ndarray:
    """(n,) deviations (cm) -> (n, 3) uint8: yellow at the tolerance, orange at 2x, red from 3x."""
    x = np.clip((np.asarray(d_cm, dtype=np.float64) - tol_cm) / max(2.0 * tol_cm, 1e-6), 0.0, 1.0)[:, None]
    lo, mid, hi = (np.array(c, dtype=np.float64) for c in DIFF_COLORS)
    c = np.where(x < 0.5, lo + (mid - lo) * (x / 0.5), mid + (hi - mid) * ((x - 0.5) / 0.5))
    return np.round(c).astype(np.uint8)


@dataclass
class StatusLine:
    item: Item | None
    text: str


class MotionScene:
    def __init__(self, server, urdf, opts: SceneOptions | None = None, log: Callable | None = None):
        self.server, self.urdf = server, urdf
        self.opts = opts or SceneOptions()
        self.log = log or (lambda msg: print(f"[scene] {msg}", flush=True))
        self.view = ViewSettings()
        self.items: list[Item] = []
        self.lock = threading.RLock()
        self.t = 0.0
        self.playing = False
        self.physics_on = False
        self.assist = 1.0
        self.balance = self.opts.balance if self.opts.balance in BALANCE else "harness"
        self._phys_errors: dict = {}  # per phys_key: why its runs cannot start
        self._solved_skeletons: dict = {}  # C3D solved takes' skeletons for 자동 라벨 (_skeleton), the last few
        self.playlist: dict | None = None  # 라벨 구간 이어 재생 (play_segments)
        # label edits per motion: {"undo": [(labels, segment before, segment after, what)], "redo": [...]}
        self.label_history: dict[Item, dict] = {}
        # 되돌리기 / 다시 실행 (Ctrl+Z / Ctrl+Y): every undoable action of the work in the order done, the label
        # edits among them ({"kind": "labels"}: the step itself is the motion's label_history); see undo()
        self.history: dict[str, list[dict]] = {"undo": [], "redo": []}
        self._replaying = False  # undo / redo applying a step: what it does is not a new step
        self._group: list | None = None  # history_group(): the steps made one
        # 시간 잘라내기 per motion: ((start_s, end_s), ...) sorted, apart, in the motion's time; left out by 다른 이름으로
        # 저장 (the motion itself plays as it is). A change is a step of the label undo history (cut_time)
        self.cuts: dict[Item, tuple] = {}
        # 파일 나누기 per motion: (time_s, ...) sorted, inside the motion: 다른 이름으로 저장 writes one file per part
        # between them (a round trip into its legs). A step of the label undo history too (split_file)
        self.splits: dict[Item, tuple] = {}
        # (cuts, splits) each motion had when 다른 이름으로 저장 wrote it: a trim not written yet is trim_unsaved
        self.trim_saved: dict[Item, tuple] = {}
        # label definition (자동 라벨 rule) files read for the label pick lists: {path: ((mtime, size), labels)}; one
        # entry per file, replaced whole (the window and the API threads read it: no step iterates or deletes)
        self._rule_label_cache: dict[str, tuple] = {}
        self._version = 0  # bumped by every event; with the time and settings it decides redraws
        self._drawn_key, self._drawn_at = None, 0.0
        self._listeners: list[Callable[[str, object], None]] = []
        from ..robot_profile import load as load_robot

        self.robot_profile = load_robot(self.opts.robot)  # registry key or model path; parts on first use
        self.fk = None
        try:
            self.fk = analysis.FootKinematics(self.opts.robot)
        except Exception as e:  # GMR missing: foot metrics off, everything else works
            self.log(f"foot metrics disabled ({type(e).__name__}: {e})")
        try:
            self.limits = self.robot_profile.limits(self.opts.urdf)
        except Exception as e:  # MuJoCo missing: the URDF's limits alone
            from ..io import urdf_joint_limits

            urdf = self.opts.urdf or self.robot_profile.urdf
            self.limits = urdf_joint_limits(urdf) if urdf else {}
            self.log(f"joint limits from the URDF only ({type(e).__name__}: {e})")
        self.runner = PhysicsRunner(PHYSICS_CACHE, physics_config=self.opts.physics_config,
                                    accept_eula=self.opts.isaac_accept_eula, log=self.log)
        self.policy = policy_runner.PolicyRunner(POLICY_CACHE, physics_config=self.opts.physics_config, log=self.log,
                                                 robot=self.opts.robot)
        self.videos = VideoRunner(log=self.log)  # 동영상 저장: MuJoCo draws them (Isaac's: self.runner, 개발용)
        self.robots = RobotBatch(server, urdf)  # every robot's meshes, posed together each tick
        self._robot_regions()
        # name tags: drawn by the view page (TAG_JS) from TAG_NODE's text (_send_tags); tag_selected: the motion the
        # window has selected (timeline / 계층), whose tag stays in front
        self.tag_selected: Item | None = None
        self._tags_sent = ""
        self._tag_state = server.scene.add_label(TAG_NODE, "", visible=False)
        ws = getattr(server, "_websock_server", None)
        if ws is not None:  # kept with the scene: a page that connects later gets it too
            from viser import _messages

            js = TAG_JS
            for k, v in {"%NODE%": TAG_NODE, "%TIE%": repr(TAG_TIE_M), "%BGALPHA%": repr(TAG_BG_ALPHA),
                         "%DOLLY%": repr(DOLLY_SPEED),
                         "%DOLLYMAX%": repr(DOLLY_MAX_X), "%DOLLYNEAR%": repr(DOLLY_NEAR_M)}.items():
                js = js.replace(k, v)
            ws.queue_message(_messages.RunJavascriptMessage(source=js))
        self.overlays = OverlayBatch(server)  # skeletons, support polygons, CoM / ZMP of all motions
        self.compare = CompareSettings()
        self.compare_now: dict | None = None  # the drawn frame's difference (set by tick)
        self._compare_cache: tuple = (None, None)
        server.scene.set_up_direction("+z")
        self._floor_key, self._floor_box = None, None
        self._set_floor((-FLOOR_MIN_M / 2, -FLOOR_MIN_M / 2, FLOOR_MIN_M / 2, FLOOR_MIN_M / 2))

    # ---------------------------------------------------------------- events
    def listen(self, fn: Callable[[str, object], None]) -> None:
        """fn(event, payload): "items" (added / removed / reordered; payload the motion add() just
        opened, else None), "item" (one item's state, payload the item), "status" (physics / video
        jobs), "log" (payload text)."""
        self._listeners.append(fn)

    def select_tag(self, item: Item | None) -> None:
        """The motion the window has selected: its name tag is drawn in front of the others (TAG_JS)."""
        if item is not self.tag_selected:
            self.tag_selected = item
            self._version += 1  # the next tick sends it (_send_tags), playing or not

    def emit(self, event: str, payload=None) -> None:
        self._version += 1  # something may look different: the next tick redraws
        if event == "log":
            self.log(payload)
        for fn in list(self._listeners):
            try:
                fn(event, payload)
            except Exception as e:  # a broken listener must not stop the scene
                print(f"[scene] listener failed on {event}: {type(e).__name__}: {e}", flush=True)

    # ---------------------------------------------------------------- items
    def add(self, path: str, retarget: dict | None = None, color: tuple | None = None,
            prepare: Callable[[Item], None] | None = None, record: bool = True) -> Item:
        """Load (retarget when needed) and show a motion file; raises on failure.
        retarget: this motion's corrections instead of the 리타게팅 menu's ({smooth_hz, foot_flat,
        swing_clearance_cm, self_collision, optimize}, any of them; a saved work session). color: its colour when no other
        open motion has it. prepare(item): runs before the motion is shown (offset, visibility, labels, which it then
        sets itself: _find_labels looks next to the motion), so the first frame and the one "items" event already
        have them; an exception from it is raised and the motion is not shown."""
        o, r = self.opts, retarget or {}
        swing = float(r.get("swing_clearance_cm", o.swing_clearance_cm) or 0.0)
        if not 0.0 <= swing <= SWING_MAX_CM:
            raise ValueError(f"swing_clearance_cm must be 0-10, not {swing}")
        item = load_item(path, robot=o.robot, smooth=float(r.get("smooth_hz", o.smooth)), fps=o.fps, csv_fps=o.csv_fps,
                         smpl_model_dir=o.smpl_model_dir, swing_clearance=swing / 100.0,
                         foot_flat=bool(r.get("foot_flat", o.foot_flat)),
                         self_collision=bool(r.get("self_collision", o.self_collision)), log=self.log,
                         optimize=bool(r.get("optimize", o.optimize)))
        self._check_robot(item)
        compute_metrics(item, self.fk, self.limits)
        if prepare is None:
            self._find_labels(item)
        else:  # its labels too (a work session: the ones it had, or looked for again)
            prepare(item)
        with self.lock:
            used = {it.color for it in self.items}
            color = tuple(int(c) for c in color) if color is not None else None
            item.color = (color if color in PALETTE and color not in used
                          else next((c for c in PALETTE if c not in used), PALETTE[len(self.items) % len(PALETTE)]))
            base, n = item.label, 2
            while any(it.label == item.label for it in self.items):
                item.label = f"{base} ({n})"
                n += 1
            self.items.append(item)
            self._build_item(item, len(self.items) - 1)
            if self.view.body_mesh and item.kind.startswith("SMPL-X"):
                self._add_body_mesh(item)
            self._sync_robots()
        self.log(f"added {item.label}: {item.kind}, {item.robot.num_frames} frames @ {item.robot.fps:g} fps")
        self.emit("items", item)  # payload: the motion just opened (the window drops its unresolved session entry)
        self._request_physics(item)
        if record:  # (a work session opened in place of the work: its motions are where its history starts)
            self._record({"kind": "add", "item": item, "what": f"모션 열기 ({item.label})"})
        return item

    def _robot_regions(self) -> None:
        self.robots.part_regions = part_regions(self.robots, self.robot_profile)

    def _check_robot(self, item: Item) -> None:
        """A robot motion made for another robot (its file says so, or few of its joints are this
        robot's): item.info["robot_mismatch"] says what is wrong and the log warns. It is still
        shown, its joints matched by name (the rest held at 0). Unnamed csv / pkl columns take
        this robot's joint names when the count matches."""
        from ..robot_profile import same_robot

        prof, m = self.robot_profile, item.robot
        try:
            names = prof.joint_names()
        except Exception:  # MuJoCo missing: nothing to check against
            return
        try:
            fingers = prof.finger_joints()
        except Exception:  # hands not found in the model: every joint counts, as before
            fingers = set()
        from ..io.robot import _DEFAULT_NAMES_BY_DOF

        guessed = all(n.startswith("dof_") for n in m.joint_names) or (
            m.meta.get("format") in ("unitree_csv", "gmr_pkl")  # names the reader guessed from the column count
            and m.joint_names == _DEFAULT_NAMES_BY_DOF.get(len(m.joint_names)) and m.joint_names != names)
        if guessed and len(m.joint_names) == len(names):
            m.joint_names = list(names)  # a csv / pkl without names, as many columns as this robot has joints
        why = []
        ident = m.meta.get("robot_ident")
        if not same_robot(ident, prof.ident):
            if ident.get("name") == prof.name:  # same robot name, other model digest
                why.append(f"{prof.name}의 모델 파일이 바뀐 뒤(또는 이전 버전 RetLens에서) 만든 모션일 수 있음")
            else:
                why.append(f"{ident.get('name', '?')}의 모션 (지금 로봇: {prof.name})")
        body = [n for n in names if n not in fingers]  # a body-only motion on a robot with hands: fingers stay open
        shared = len(set(m.joint_names) & set(body))
        if shared < 0.8 * len(body):
            why.append(f"관절 {len(body)}개 중 {shared}개만 이름이 맞음")
        if why:
            item.info["robot_mismatch"] = "; ".join(why)
            self.log(f"{item.label}: 다른 로봇의 모션일 수 있습니다 - {item.info['robot_mismatch']}")

    def remove(self, item: Item, record: bool = True) -> dict | None:
        """Take the motion out of the scene (its jobs cancelled); a step of 되돌리기 that puts it back as it was
        (record=False: not one). Returns what putting it back needs (_reinsert), None when it was not open."""
        with self.lock:
            if item not in self.items:
                return None
            c = self.compare
            keep = {"index": self.items.index(item), "history": self.label_history.get(item),
                    "cuts": self.cuts.get(item), "splits": self.splits.get(item),
                    "compare": (c.on, c.ref is item, c.item is item)}
            jobs =[*item.handles.get("phys_jobs", {}).values(), item.handles.get("video_job")]
            for job in jobs:
                if job is not None and job.active and not any(
                        job in [*it.handles.get("phys_jobs", {}).values(), it.handles.get("video_job")]
                        for it in self.items if it is not item):
                    self._cancel(job)
            for k, h in reversed(list(item.handles.items())):  # children (robot meshes) before their parent frame
                if k.startswith("ui_"):  # front-end widgets: the front end removes them
                    continue
                try:
                    _quiet_remove(h)
                except Exception:
                    pass
            self.items.remove(item)
            self.label_history.pop(item, None)
            self.cuts.pop(item, None)
            self.splits.pop(item, None)
            for i, it in enumerate(self.items):
                it.handles["index"] = i
            if item in (self.compare.ref, self.compare.item):
                self.compare.on = False
            self._sync_robots()
        self.emit("items")
        if record:
            self._record({"kind": "remove", "item": item, "keep": keep, "what": f"모션 닫기 ({item.label})"})
        return keep

    def _reinsert(self, item: Item, keep: dict) -> None:
        """Put a removed motion back where it was, with its labels and their history, its 시간 잘라내기 and 나누기
        and its place in the overlay comparison (되돌리기 of 닫기, 다시 실행 of 열기)."""
        with self.lock:
            if item in self.items:
                return
            # what was drawn went with it; a finished physics result stays (shown again at once), a cancelled run
            # starts again
            item.handles = {k: v for k, v in item.handles.items() if k == "phys"}
            base, n = re.sub(r" \(\d+\)$", "", item.label), 2
            while any(it.label == item.label for it in self.items):  # another one opened meanwhile has its name
                item.label = f"{base} ({n})"
                n += 1
            i = min(int(keep.get("index", len(self.items))), len(self.items))
            self.items.insert(i, item)
            for d, k in ((self.label_history, "history"), (self.cuts, "cuts"), (self.splits, "splits")):
                if keep.get(k):
                    d[item] = keep[k]
            for k, it in enumerate(self.items):
                it.handles["index"] = k
            c = self.compare
            was_on, was_ref, was_item = keep.get("compare", (False, False, False))
            if was_ref:
                c.ref = item
            if was_item:
                c.item = item
            if (was_ref or was_item) and was_on and c.ref in self.items and c.item in self.items:
                c.on = True
            self._build_item(item, i)
            if self.view.body_mesh and item.kind.startswith("SMPL-X"):
                self._add_body_mesh(item)
            self._sync_robots()
        self.emit("items")
        if was_ref or was_item:
            self.emit("compare")
        self._request_physics(item)

    def set_offset(self, item: Item, value: float) -> None:
        self._set_attr(item, "offset", float(value), "시간 오프셋", merge=True)

    def move_item(self, item: Item, index: int, record: bool = True) -> bool:
        """Put the motion at this place in the list (the timeline's rows, the 3D view's lanes side by side, the
        work session's order); one 되돌리기 step. False when it is not open or already there."""
        with self.lock:
            if item not in self.items:
                return False
            old = self.items.index(item)
            new = max(0, min(int(index), len(self.items) - 1))
            if new == old:
                return False
            self.items.remove(item)
            self.items.insert(new, item)
            for k, it in enumerate(self.items):
                it.handles["index"] = k
            self._sync_robots()
        self.emit("items")
        if record:
            self._record({"kind": "move", "item": item, "old": old, "new": new, "what": f"순서 바꾸기 ({item.label})"})
        return True

    def _set_attr(self, item: Item, attr: str, value, what: str, merge: bool = False) -> None:
        """A motion's own setting, one 되돌리기 step; merge: changes of the same setting of the same motion
        close together (a number box's arrows held, a value being typed) are one step."""
        old = getattr(item, attr)
        setattr(item, attr, value)
        self.emit("item", item)
        if old == value:
            return
        with self.lock:
            top = self.history["undo"][-1] if self.history["undo"] and self._group is None else None
            if merge and not self._replaying and top is not None and top["kind"] == "set" and top["item"] is item \
                    and top["attr"] == attr and time.monotonic() - top["at"] < self.MERGE_S and not self.history["redo"]:
                top["new"], top["at"] = value, time.monotonic()
                if top["new"] == top["old"]:  # back where it started: no step
                    self.history["undo"].pop()
                    self.emit("history")
                return
        self._record({"kind": "set", "item": item, "attr": attr, "old": old, "new": value, "at": time.monotonic(),
                      "what": f"{what} ({item.label})"})

    # ---------------------------------------------------------------- 되돌리기 / 다시 실행
    # One history of the work (self.history), last done first: label edits, 시간 잘라내기 and 나누기 (each motion keeps
    # its own step in label_history; the history says which motion's comes next), a motion's 시간 오프셋, 보이기, 사람
    # 스켈레톤 and 다시 리타게팅, and opening and closing motions (a closed motion is kept, labels and all, while
    # its step can still be redone or undone). Opening a work session in place of the work starts a new history.
    HISTORY_LIMIT = 200
    MERGE_S = 1.5

    def _record(self, step: dict) -> None:
        if self._replaying:
            return
        with self.lock:
            if self._group is not None:
                self._group.append(step)
                return
            self.history["undo"].append(step)
            del self.history["undo"][:-self.HISTORY_LIMIT]
            self.history["redo"].clear()
            for h in self.label_history.values():  # one line of history: what was undone before is gone
                h["redo"].clear()
        self.emit("history")

    class _Group:
        def __init__(self, scene, what):
            self.scene, self.what = scene, what

        def __enter__(self):
            sc = self.scene
            with sc.lock:
                self.outer = sc._group
                sc._group = [] if self.outer is None else self.outer
            return self

        def __exit__(self, *exc):
            sc = self.scene
            with sc.lock:
                steps, sc._group = sc._group, self.outer
            if self.outer is None and steps:
                sc._record({"kind": "group", "steps": steps, "what": self.what})
            return False

    def history_group(self, what: str):
        """with scene.history_group("모두 제거"): the steps made inside are one step of 되돌리기."""
        return self._Group(self, what)

    def clear_history(self) -> None:
        with self.lock:
            self.history = {"undo": [], "redo": []}
            for h in self.label_history.values():
                h["undo"].clear()
                h["redo"].clear()
        self.emit("history")

    def undo_text(self) -> tuple[str | None, str | None]:
        """What 되돌리기 and 다시 실행 would do (None: nothing)."""
        with self.lock:
            return tuple(self._step_text(self.history[k]) for k in ("undo", "redo"))

    def _step_text(self, steps: list) -> str | None:
        for step in reversed(steps):  # a step left behind (its motion's label history undone through the API) is skipped
            if self._doable(step, steps is self.history["redo"]):
                if step["kind"] == "labels":
                    h = self.label_history[step["item"]]["redo" if steps is self.history["redo"] else "undo"]
                    return f"{h[-1][3]} ({step['item'].label})"
                return step["what"]
        return None

    def _doable(self, step: dict, redo: bool) -> bool:
        k, items = step["kind"], self.items
        if k == "labels":
            h = self.label_history.get(step["item"])
            return step["item"] in items and bool(h and h["redo" if redo else "undo"])
        if k in ("set", "move"):
            return step["item"] in items
        if k in ("add", "remove"):
            return (step["item"] in items) == ((k == "add") != redo)
        if k == "swap":
            return step["old" if redo else "new"] in items
        return any(self._doable(s, redo) for s in step["steps"])

    def undo(self, redo: bool = False) -> dict | None:
        """되돌리기 (or 다시 실행) of the work's last step: {"what", "item" (the motion to show, or None), "segment"
        (a label step: the one to pick)}; None when there is nothing to undo."""
        src, dst = ("redo", "undo") if redo else ("undo", "redo")
        while True:
            with self.lock:
                if not self.history[src]:
                    return None
                step = self.history[src].pop()
            if not self._doable(step, redo):  # left behind: dropped
                continue
            self._replaying = True
            try:
                done = self._apply(step, redo)
            finally:
                self._replaying = False
            with self.lock:
                self.history[dst].append(step)
            self.emit("history")
            return done

    def _apply(self, step: dict, redo: bool) -> dict:
        k = step["kind"]
        out = {"what": step.get("what"), "item": step.get("item"), "segment": None, "kind": k}
        if k == "labels":
            what, seg = self.undo_labels(step["item"], redo=redo)
            out.update(what=f"{what} ({step['item'].label})", segment=seg)
        elif k == "set":
            value = step["new" if redo else "old"]
            setattr(step["item"], step["attr"], value)
            self.emit("item", step["item"])
        elif k == "move":
            self.move_item(step["item"], step["new" if redo else "old"], record=False)
        elif k in ("add", "remove") and (k == "add") == redo:  # 다시 실행 of 열기, 되돌리기 of 닫기
            self._reinsert(step["item"], step.get("keep") or {})
        elif k in ("add", "remove"):
            step["keep"] = self.remove(step["item"], record=False)
            out["item"] = None
        elif k == "swap":
            a, b = (step["old"], step["new"]) if redo else (step["new"], step["old"])
            self._put_in_place(a, b)
            out["item"], out["replaced"] = b, a
        else:  # a group: its steps in turn, the last first when undone
            last = None
            for s in (step["steps"] if redo else reversed(step["steps"])):
                if self._doable(s, redo):
                    last = self._apply(s, redo)
            out["item"] = last["item"] if last and len(step["steps"]) == 1 else None
        return out

    # ---------------------------------------------------------------- labels (retlens.motion_labels)
    def _find_labels(self, item: Item) -> None:
        """The label file next to the motion, if there is one. A broken one is kept with its error
        (shown in the inspector); it never stops the motion from opening."""
        item.labels = self._found_labels(item)
        self._log_labels(item)

    @staticmethod
    def _found_labels(item: Item):
        try:
            return motion_labels.load_for(item.source, item.robot.fps, item.robot.duration,
                                          also=[item.info.get("solved_motion")])
        except Exception as e:
            return motion_labels.MotionLabels(path="", error=f"{type(e).__name__}: {e}")

    def _log_labels(self, item: Item) -> None:
        lab = item.labels
        if lab is not None:
            self.log(f"  {item.label}: {'auto labels by' if lab.auto else 'labels'} {rel(lab.path) if lab.path else '-'}: "
                     + (lab.error or f"{len(lab.segments)} segments in {len(lab.tracks)} track(s)")
                     + "".join(f"; {n}" for n in lab.notes))

    def set_labels(self, item: Item, path: str | None):
        """Show this label file's segments on the motion (None: no labels; files are never changed)."""
        solved = item.info.get("solved_motion")  # a C3D goes by its solved motion's name in seq too
        lab = None if not path else motion_labels.load(path, item.source, item.robot.fps, item.robot.duration,
                                                       also=[solved] if solved else ())
        self._replace_labels(item, lab, "라벨 불러오기" if path else "라벨 빼기")
        return lab

    def reload_labels(self, item: Item):
        """Read the motion's label file again (after editing it), or look for one next to it;
        automatic labels are made again with their rule file (kept as they were if that fails: the
        labels returned then carry the error). A file picked by hand is read again as it is; labels
        found next to the motion are looked for again the way opening does (the file may have been
        renamed, or a folder table given its seq column)."""
        lab = item.labels
        if lab is not None and lab.auto:
            return self.auto_label(item, lab.path or None)
        if lab is not None and lab.path and not lab.found:
            return self.set_labels(item, lab.path)
        found = self._found_labels(item)
        self._replace_labels(item, found, "라벨 다시 읽기")
        return found

    def auto_label(self, item: Item, rules: str | None = None):
        """Label the motion by a rule file (retlens.autolabel): rules, else the 자동 라벨 규칙 setting.
        When that cannot be done (no human skeleton, no rule file or a broken one, too short) the
        motion keeps the labels it had: the labels returned carry the error and are not put on it."""
        return self.put_auto_labels(item, self.make_auto_labels(item, rules))

    def make_auto_labels(self, item: Item, rules: str | None = None):
        """The motion's automatic labels, not yet put on it (any thread: the window computes them
        off its own); a failure is the labels' error, never an exception."""
        from .. import autolabel

        rules = rules or autolabel.rules_file()
        try:
            if not rules:
                raise ValueError("자동 라벨 규칙 파일이 정해지지 않았습니다 (환경 설정이나 인스펙터 > 라벨 > 규칙 파일...)")
            return autolabel.label_motion(self._skeleton(item), rules, duration=item.robot.duration)
        except Exception as e:
            return motion_labels.MotionLabels(path=rules or "", error=str(e) or type(e).__name__,
                                              auto=os.path.splitext(os.path.basename(rules or ""))[0] or "규칙")

    def put_auto_labels(self, item: Item, lab):
        """Put labels from make_auto_labels on the motion; with an error it keeps the ones it had."""
        if lab.error:
            self.log(f"  {item.label}: no auto labels ({lab.error}); its labels stay as they were")
            return lab
        self._replace_labels(item, lab, "자동 라벨")
        return lab

    # ---------------------------------------------------------------- label editing (retlens.motion_labels)
    # Every change puts new labels on the motion (motion_labels' edits never change labels in place) and is one
    # step of the motion's undo history; labels from a file or the rules replacing them are a step too, so a
    # mistaken 다시 읽기 or 빼기 is undone like an edit. Unsaved edits: the labels' edited flag.
    UNDO_LIMIT = 200

    def _push_undo(self, item: Item, old, before, after, what: str) -> None:
        h = self.label_history.setdefault(item, {"undo": [], "redo": []})
        if old is not None:  # a snapshot keeps only its segments: the index is made again when it comes back
            old.__dict__.pop("_idx_cache", None)
        h["undo"].append((old, before, after, what, self._trim(item)))  # its 시간 잘라내기 and 나누기 then too
        del h["undo"][:-self.UNDO_LIMIT]
        h["redo"].clear()
        self._record({"kind": "labels", "item": item, "what": what})

    def _replace_labels(self, item: Item, lab, what: str) -> None:
        with self.lock:
            old = item.labels
            if item in self.items and old is not lab and (old is not None or lab is not None):
                self._push_undo(item, old, None, None, what)
            item.labels = lab
        self._log_labels(item)
        self._labels_changed(item)

    def edit_labels(self, item: Item, base, new, what: str, before=None, after=None) -> bool:
        """Put edited labels (made from `base`) on the motion as one undo step; False (nothing done) when its
        labels are no longer `base` (changed meanwhile: the API, 자동 라벨, another edit) or it was removed.
        before / after: the segment selected before and after, given back by undo / redo."""
        with self.lock:
            if item not in self.items or item.labels is not base:
                return False
            if new is base:  # nothing changed: no step, not unsaved
                return True
            self._push_undo(item, base, before, after, what)
            item.labels = new
        self._labels_changed(item)
        return True

    def undo_labels(self, item: Item, redo: bool = False):
        """Undo (or redo) the motion's last label change; (what, segment to select) or None when there is none."""
        with self.lock:
            h = self.label_history.get(item)
            if not h or not h["redo" if redo else "undo"]:
                return None
            labels, before, after, what, trim = h["redo" if redo else "undo"].pop()
            h["undo" if redo else "redo"].append((item.labels, before, after, what, self._trim(item)))
            item.labels = labels
            self._set_trim(item, trim)
        self._labels_changed(item)
        return what, (after if redo else before)

    def label_undo_text(self, item: Item | None) -> tuple[str | None, str | None]:
        """What undo and redo would do for the motion (None: nothing)."""
        h = self.label_history.get(item) if item is not None else None
        return (h["undo"][-1][3] if h and h["undo"] else None), (h["redo"][-1][3] if h and h["redo"] else None)

    # ---------------------------------------------------------------- 시간 잘라내기 (다른 이름으로 저장)
    def cut_spans(self, item: Item | None) -> tuple:
        """The motion's cut spans ((start_s, end_s), ...), in its own time (not the timeline's)."""
        return self.cuts.get(item, ()) if item is not None else ()

    def kept_spans(self, item: Item) -> list[tuple[float, float]]:
        """What 다른 이름으로 저장 writes: the motion's time without its cut spans, (start_s, end_s) each."""
        out, t, dur = [], 0.0, item.robot.duration
        for a, b in self.cut_spans(item):
            if a > t + 1e-6:
                out.append((t, a))
            t = max(t, b)
        if dur > t + 1e-6:
            out.append((t, dur))
        return out

    def _set_cuts(self, item: Item, cuts) -> None:
        if cuts:
            self.cuts[item] = tuple(cuts)
        else:
            self.cuts.pop(item, None)

    def _trim(self, item: Item) -> tuple:
        """(cuts, splits) of the motion, as the undo history keeps them."""
        return self.cuts.get(item, ()), self.splits.get(item, ())

    def _set_trim(self, item: Item, trim) -> None:
        cuts, splits = trim
        self._set_cuts(item, cuts)
        if splits:
            self.splits[item] = tuple(splits)
        else:
            self.splits.pop(item, None)

    def trim_unsaved(self, item: Item) -> bool:
        """The motion has cut time or split points that 다른 이름으로 저장 has not written as they are now."""
        trim = self._trim(item)
        return bool(trim[0] or trim[1]) and self.trim_saved.get(item) != trim

    def split_points(self, item: Item | None) -> tuple:
        """The motion's 파일 나누기 times (its own time), sorted."""
        return self.splits.get(item, ()) if item is not None else ()

    def parts(self, item: Item) -> list[tuple[float, float]]:
        """The files 다른 이름으로 저장 writes, (start_s, end_s) each: the kept time (kept_spans) cut again at the split
        points; a split inside cut time changes nothing."""
        out = []
        for a, b in self.kept_spans(item):
            t = a
            for s in self.split_points(item):
                if t + 1e-6 < s < b - 1e-6:
                    out.append((t, s))
                    t = s
            out.append((t, b))
        return out

    def split_file(self, item: Item, t: float, what: str = "파일 나누기") -> bool:
        """Add a split point at t (on a frame), one undo step; False when nothing changed (at the motion's ends, or
        there already) or the motion is gone."""
        fps, dur = item.robot.fps, item.robot.duration
        t = round(round(float(t) * fps) / fps, 6)
        if not 0.5 / fps < t < dur - 0.5 / fps:
            return False
        with self.lock:
            if item not in self.items:
                return False
            old = self.split_points(item)
            if any(abs(t - s) < 0.5 / fps for s in old):
                return False
            self._push_undo(item, item.labels, None, None, what)
            self.splits[item] = tuple(sorted([*old, t]))
        self._labels_changed(item)
        return True

    def split_by_track(self, item: Item, track: str, what: str | None = None) -> bool:
        """라벨 구간마다 나누기: cut and split the motion so that 다른 이름으로 저장 writes one file per segment of the label
        track: the time outside its segments cut (joined with the cuts already there, which stay), a split point where
        one segment meets the next (the split points there before are replaced). One undo step; False when the track
        has no segment, nothing changed or the motion is gone."""
        from ..human_export import track_parts

        fps, dur = item.robot.fps, item.robot.duration
        segs = track_parts(item.labels, track, fps, dur)
        if not segs:
            return False
        gaps, splits, end = [], [], None
        for a, b, _label in segs:
            if end is None:
                if a > 0.5 / fps:
                    gaps.append((0.0, a))
            elif a > end + 0.5 / fps:
                gaps.append((end, a))
            else:  # this segment starts where the last ended
                splits.append(a)
            end = b if end is None else max(end, b)
        if dur - end > 0.5 / fps:
            gaps.append((end, round(dur, 6)))
        with self.lock:
            if item not in self.items:
                return False
            merged: list[list[float]] = []
            for s, e in sorted([*self.cut_spans(item), *gaps]):
                if merged and s <= merged[-1][1] + 1e-6:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            new = (tuple((round(s, 6), round(e, 6)) for s, e in merged), tuple(sorted({round(t, 6) for t in splits})))
            if new == self._trim(item):
                return False
            self._push_undo(item, item.labels, None, None, what or f"라벨 구간마다 나누기: {track or '(트랙 없음)'}")
            self._set_trim(item, new)
        self._labels_changed(item)
        return True

    def apply_units(self, item: Item, segs, track: str, what: str = "최소 단위로 나누기") -> bool:
        """최소 단위로 나누기 (retlens.units): the units as the segments of their label track (its old segments
        replaced, the other tracks kept) and the motion split at their edges (split_by_track), one undo step; False
        when there is no unit, nothing changed or the motion is gone."""
        from .. import motion_labels

        segs = list(segs)
        if not segs:
            return False
        with self.lock:
            if item not in self.items:
                return False
            old_labels, old_trim = item.labels, self._trim(item)
            keep = [s for s in (old_labels.segments if old_labels is not None else []) if s.track != track]
            item.labels = motion_labels._edited(old_labels, keep + segs)
            undo = self.label_history.setdefault(item, {"undo": [], "redo": []})
            last = undo["undo"][-1] if undo["undo"] else None  # (the count stays at UNDO_LIMIT once it is full)
        if not self.split_by_track(item, track, what):  # the same edges as before: the labels alone are one step
            with self.lock:
                self._set_trim(item, old_trim)
                if [(s.label, s.start, s.end, s.note) for s in segs] == [
                        (s.label, s.start, s.end, s.note) for s in motion_labels.lane(old_labels, track)]:
                    item.labels = old_labels
                    return False
                self._push_undo(item, old_labels, None, None, what)
            self._labels_changed(item)
            return True
        with self.lock:  # the undo step split_by_track pushed brings back the labels from before too
            if undo["undo"] and undo["undo"][-1] is not last:
                old, before, after, w, _trim = undo["undo"][-1]
                undo["undo"][-1] = (old_labels, before, after, w, old_trim)
        return True

    def unsplit(self, item: Item, t: float | None = None, what: str = "파일 나누기 빼기") -> bool:
        """Take out the split point nearest t (None: all of them), one undo step; False when there is none."""
        with self.lock:
            old = self.split_points(item)
            if item not in self.items or not old:
                return False
            new = () if t is None else tuple(s for s in old if s != min(old, key=lambda s: abs(s - t)))
            self._push_undo(item, item.labels, None, None, what)
            self._set_trim(item, (self.cut_spans(item), new))
        self._labels_changed(item)
        return True

    def cut_time(self, item: Item, start: float, end: float, what: str = "시간 잘라내기") -> bool:
        """Take [start, end) of the motion's time out of what 다른 이름으로 저장 writes (on frames; joined with the
        cuts it touches), one step of its undo history; False when nothing changed (less than a frame, already
        cut) or the motion is gone."""
        fps, dur = item.robot.fps, item.robot.duration
        a = min(max(0.0, round(float(start) * fps) / fps), dur)
        b = min(max(0.0, round(float(end) * fps) / fps), dur)
        if b - a < 0.5 / fps:
            return False
        with self.lock:
            if item not in self.items:
                return False
            old = self.cut_spans(item)
            merged: list[list[float]] = []
            for s, e in sorted([*old, (a, b)]):
                if merged and s <= merged[-1][1] + 1e-6:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            new = tuple((round(s, 6), round(e, 6)) for s, e in merged)
            if new == old:
                return False
            self._push_undo(item, item.labels, None, None, what)
            self._set_cuts(item, new)
        self._labels_changed(item)
        return True

    def cut_times(self, item: Item, spans, what: str) -> bool:
        """Take several spans [(start_s, end_s)] of the motion's time out at once (one undo step), each widened to the
        frames it touches (a span of 50 Hz physics ticks covers the robot frames under it); False when nothing
        changed or the motion is gone."""
        fps, dur = item.robot.fps, item.robot.duration
        add = []
        for s, e in spans:
            a = min(max(0.0, np.floor(float(s) * fps + 1e-6) / fps), dur)
            b = min(max(0.0, np.ceil(float(e) * fps - 1e-6) / fps), dur)
            if b - a >= 0.5 / fps:
                add.append((float(a), float(b)))
        with self.lock:
            if item not in self.items or not add:
                return False
            old = self.cut_spans(item)
            merged: list[list[float]] = []
            for s, e in sorted([*old, *add]):
                if merged and s <= merged[-1][1] + 1e-6:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            new = tuple((round(s, 6), round(e, 6)) for s, e in merged)
            if new == old:
                return False
            self._push_undo(item, item.labels, None, None, what)
            self._set_cuts(item, new)
        self._labels_changed(item)
        return True

    def clear_cuts(self, item: Item) -> bool:
        """All of the motion's cuts back (one undo step); False when it had none."""
        with self.lock:
            if item not in self.items or not self.cut_spans(item):
                return False
            self._push_undo(item, item.labels, None, None, "시간 잘라내기 모두 취소")
            self._set_cuts(item, ())
        self._labels_changed(item)
        return True

    def kept_bounds(self, item: Item, cuts=None) -> tuple[float, float]:
        """Where the motion's kept time starts and ends: after a cut from its start, before a cut to its end (the
        edges 트리밍 drags)."""
        cuts, dur = self.cut_spans(item) if cuts is None else cuts, item.robot.duration
        lo = next((b for a, b in cuts if a <= 1e-6), 0.0)
        hi = next((a for a, b in cuts if b >= dur - 1e-6), dur)
        return lo, hi

    def trimmed(self, item: Item, side: str, t: float, cuts=None) -> tuple:
        """The cuts with the motion's start (side "start") or end ("end") trimmed at t, its own time: the cut from
        that end replaced by one to t (none when t is the end itself), joined with the cuts it reaches; t is put on
        a frame and kept a frame inside the other kept edge."""
        fps, dur = item.robot.fps, item.robot.duration
        cuts = self.cut_spans(item) if cuts is None else cuts
        lo, hi = self.kept_bounds(item, cuts)
        t = round(float(t) * fps) / fps
        if side == "end":
            t = min(max(t, lo + 1.0 / fps), dur)
            rest, new = [c for c in cuts if c[1] < dur - 1e-6], (t, dur)
        else:
            t = max(min(t, hi - 1.0 / fps), 0.0)
            rest, new = [c for c in cuts if c[0] > 1e-6], (0.0, t)
        merged: list[list[float]] = []
        for s, e in sorted([*rest, *([new] if new[1] - new[0] > 0.5 / fps else [])]):
            if merged and s <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return tuple((round(s, 6), round(e, 6)) for s, e in merged)

    def trim(self, item: Item, side: str, t: float, cuts=None) -> bool:
        """트리밍: the motion's start or end edge dragged to t (trimmed()), one undo step; cuts: the ones the drag
        began from. False when nothing changed or the motion is gone."""
        new = self.trimmed(item, side, t, cuts)
        with self.lock:
            if item not in self.items or new == self.cut_spans(item):
                return False
            self._push_undo(item, item.labels, None, None, "시작 트리밍" if side == "start" else "끝 트리밍")
            self._set_cuts(item, new)
        self._labels_changed(item)
        return True

    @staticmethod
    def labels_dirty(item: Item) -> bool:
        """The motion's labels have edits that are not in a file yet."""
        lab = item.labels
        return lab is not None and lab.edited

    def labels_saved(self, item: Item, base, path: str):
        """`base` was written to path (motion_labels.save_csv): edited labels become that file's labels (not
        unsaved; 다시 읽기 reads that file). Labels saved as they were stay as they are. None when the motion's
        labels are no longer `base`."""
        with self.lock:
            if item.labels is not base:
                return None
            if base.edited:
                item.labels = motion_labels.MotionLabels(path=os.path.abspath(path), segments=base.segments)
            # labels in the undo history read from that file are not what it holds now: unsaved if they come back
            key = os.path.normcase(os.path.abspath(path))
            h = self.label_history.get(item, {})
            for stack in (h.get("undo", []), h.get("redo", [])):
                for k, (lab, *rest) in enumerate(stack):
                    if lab is not None and not lab.edited and lab.path and lab.segments is not base.segments \
                            and os.path.normcase(os.path.abspath(lab.path)) == key:
                        stack[k] = (replace(lab, edited=True), *rest)
        self._log_labels(item)
        self._labels_changed(item)
        return item.labels

    def label_names(self, track: str | None = None, item: Item | None = None) -> list[str]:
        """Labels to pick from: the label definition files' labels of this track (label_definitions, the file's
        order), the open motions' labels on this track (the most used first), the definitions' other tracks, then
        the open motions' other labels. track None: all tracks alike."""
        from collections import Counter

        on_track, others = Counter(), Counter()
        for it in list(self.items):
            lab = it.labels
            for s in (lab.segments if lab is not None else []):
                (on_track if track is not None and s.track == track else others)[s.label] += 1
        defined = self.label_definitions(item)[0]
        own = [d["label"] for d in defined.get(track, [])] if track is not None else []
        rest = [d["label"] for lane, ds in defined.items() if track is None or lane != track for d in ds]
        return list(dict.fromkeys(own + [n for n, _ in on_track.most_common()] + rest
                                  + [n for n, _ in others.most_common()]))

    def label_definitions(self, item: Item | None = None) -> tuple[dict[str, list[dict]], list[str]]:
        """The labels the label definition files give, per track in the files' order ({track: [{label, name,
        color}]}, retlens.autolabel.rules.defined_labels), and those files. The files are the rule file this
        motion's automatic labels came from, then the 자동 라벨 규칙 setting (or $RETLENS_LABEL_RULES); one that is
        missing or cannot be read is left out (자동 라벨 says why). Read again only when a file changes."""
        from .. import autolabel

        lab = item.labels if item is not None else None
        files = [lab.path] if lab is not None and lab.auto and lab.path else []
        try:
            files.append(autolabel.rules_file())
        except Exception:  # noqa: BLE001 - a settings file that cannot be read: no setting
            pass
        out, used, seen = {}, [], set()
        for f in files:
            key = os.path.normcase(os.path.abspath(f)) if f else ""
            if not key or key in seen:
                continue
            seen.add(key)
            got = self._rule_labels(f)
            if got is None:
                continue
            used.append(f)
            for lane, ds in got.items():
                have = out.setdefault(lane, [])
                known = {d["label"] for d in have}
                have += [d for d in ds if d["label"] not in known]
        return out, used

    def _rule_labels(self, path: str) -> dict | None:
        """retlens.autolabel.rules.defined_labels of a rule file, kept until the file changes; None: no such file or
        it cannot be read."""
        from ..autolabel import rules

        try:
            st = os.stat(path)
        except OSError:
            return None
        p, stamp = os.path.normcase(os.path.abspath(path)), (st.st_mtime_ns, st.st_size)
        cache = self.__dict__.setdefault("_rule_label_cache", {})  # (a scene made without __init__ in tests)
        hit = cache.get(p)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        try:
            got = rules.defined_labels(rules.load(path))
        except (OSError, ValueError):  # rules.RuleError is a ValueError
            got = None
        cache[p] = (stamp, got)  # one step: this file's last version
        return got

    def label_definition(self, label: str, track: str | None = None, item: Item | None = None):
        """(name, color) the label definition files give this label (its track's definition first), None when they
        do not define it: what a segment newly given this label looks like (motion_labels.relabeled / added)."""
        defined = self.label_definitions(item)[0]
        lanes = ([defined[track]] if track in defined else []) + [ds for lane, ds in defined.items() if lane != track]
        for ds in lanes:
            for d in ds:
                if d["label"] == label:
                    return d.get("name") or "", motion_labels._color(str(d.get("color") or ""))
        return None

    def _labels_changed(self, item: Item) -> None:
        self._refresh_playlist(item)
        self.emit("labels", item)

    def _refresh_playlist(self, item: Item) -> None:
        """Segments being played (유형별 재생) after this motion's labels changed: the list again, at the segment
        under the playhead (one new dict: the tick thread reads it)."""
        pl = self.playlist
        if pl is None or not any(it is item for it, _s in pl["segments"]):
            return
        segs = self.segment_list(pl["key"])
        if not segs:
            self.stop_segments()
            return
        index = next((k for k, (it, s) in enumerate(segs) if it.offset + s.start <= self.t < it.offset + s.end),
                     min(pl["index"], len(segs) - 1))
        self.playlist = {**pl, "segments": segs, "index": index}

    def has_skeleton(self, item: Item) -> bool:
        """A human skeleton to label: its own, or for C3D markers the solved take's (not a robot motion)."""
        h = item.human
        return (h is not None and h.kind == "skeleton") or bool(item.info.get("solved_motion"))

    def _skeleton(self, item: Item):
        """The motion's human skeleton: its own, or for C3D markers the solved take's (loaded once:
        the last few are kept, so labelling a C3D again does not read its take again)."""
        h = item.human
        if h is not None and h.kind == "skeleton":
            return h
        solved = item.info.get("solved_motion")
        if solved:
            key = os.path.normcase(os.path.abspath(solved))
            sk = self._solved_skeletons.pop(key, None)  # popped and put back: the newest stays last
            if sk is None:
                sk = load_skeleton(solved, smpl_model_dir=self.opts.smpl_model_dir)  # with its props: labelers use them
            self._solved_skeletons[key] = sk
            while len(self._solved_skeletons) > 4:
                self._solved_skeletons.pop(next(iter(self._solved_skeletons)))
            return sk
        raise ValueError("사람 골격이 없는 로봇 모션입니다. 자동 라벨은 BVH·FBX·AMASS 모션에 붙습니다")

    def set_visible(self, item: Item, value: bool) -> None:
        self._set_attr(item, "visible", bool(value), "보이기" if value else "숨기기")

    def set_show_human(self, item: Item, value: bool) -> None:
        self._set_attr(item, "show_human", bool(value), "사람 스켈레톤 " + ("켜기" if value else "끄기"))

    def _sync_robots(self) -> None:
        """Robot meshes and overlays: one instance per motion, in list order, in its colour
        (the reference of an overlay comparison as a translucent ghost)."""
        colors = [it.color for it in self.items]
        base = 0.45 if self.view.robot_translucent else 1.0
        opacities = None
        pair = self.compare_pair()
        if pair is not None:
            colors[pair[0]] = GHOST_COLOR
            opacities = [base] * len(colors)
            opacities[pair[0]] = min(base, self.compare.ghost_opacity)
        self.robots.set_instances(colors, base, opacities)
        self.overlays.sync([len(it.handles.get("bones", ())) for it in self.items], [it.color for it in self.items])

    # ---------------------------------------------------------------- overlay comparison
    def compare_pair(self) -> tuple[int, int] | None:
        """(index of A, index of B) while an overlay comparison is on."""
        c = self.compare
        if not c.on or c.ref is None or c.item is None or c.ref is c.item:
            return None
        try:
            return self.items.index(c.ref), self.items.index(c.item)
        except ValueError:
            return None

    def compare_role(self, item: Item) -> str | None:
        pair = self.compare_pair()
        if pair is None:
            return None
        return "A" if item is self.items[pair[0]] else "B" if item is self.items[pair[1]] else None

    def set_compare(self, on: bool | None = None, ref: Item | None = None, item: Item | None = None,
                    heading: bool | None = None, tol_cm: float | None = None) -> None:
        """Change the overlay comparison; arguments left None stay as they are. Turning it on
        without a valid pair picks one (A: the first motion, B: the first other one)."""
        with self.lock:
            c = self.compare
            if ref is not None:
                c.ref = ref
            if item is not None:
                c.item = item
            if heading is not None:
                c.heading = bool(heading)
            if tol_cm is not None:
                c.tol_cm = max(0.1, float(tol_cm))
            if on is not None:
                c.on = bool(on)
            if c.on:
                if c.ref not in self.items:
                    c.ref = self.items[0] if self.items else None
                if c.item not in self.items or c.item is c.ref:
                    c.item = next((it for it in self.items if it is not c.ref), None)
                if c.ref is None or c.item is None:
                    c.on = False
                    self.log("겹쳐 비교: 모션이 두 개 이상 있어야 합니다")
            self._sync_robots()
        self.emit("compare")

    def _compare_frame(self, T_base: np.ndarray, cfg: np.ndarray, visible: np.ndarray, pair) -> None:
        """Draw the frame with B on A's pelvis and B's parts that differ coloured."""
        a, b = pair
        c = self.compare
        T_base = T_base.copy()
        T_base[b] = align_on_pelvis(T_base[a], T_base[b], c.heading)
        T = self.robots.forward(T_base, cfg)
        dev = self.robots.part_deviation(T[:, [a]], T[:, [b]])[0] * 100.0  # cm per part
        n, K = len(T_base), len(dev)
        part_visible = np.ones((K, n), bool)
        part_visible[:, b] = dev > c.tol_cm
        colors = np.broadcast_to(np.array(self.robots.colors, np.uint8)[None], (K, n, 3)).copy()
        colors[:, b] = diff_colors(dev, c.tol_cm)
        self.robots.send(T, visible, part_visible, colors)
        regions = {r: float(max(d for d, g in zip(dev, self.robots.part_regions) if g == r))
                   for r in REGIONS if r in self.robots.part_regions}
        worst = max(regions, key=regions.get) if regions else None
        self.compare_now = {"mean": float(dev.mean()), "regions": regions, "worst": worst,
                            "over": int((dev > c.tol_cm).sum()), "parts": K}
        return T

    def _lift_tags(self, T: np.ndarray, visible: np.ndarray, pair) -> None:
        """Put each robot's name tag (and segment tag) TAG_GAP_M over its highest point this frame, above its
        pelvis: the tags grow upwards from there, so they never cover the robot whatever it does (arms raised,
        a jump). In an overlay comparison B's tag goes above A's, where B is drawn."""
        top = self.robots.top_z(T) if T.ndim == 4 and T.shape[1] == len(self.items) else None
        pos = {}
        for i, it in enumerate(self.items):
            tag = it.handles.get("tag")
            if not visible[i] or tag is None:
                continue
            z = tag[2] if top is None else max(float(top[i]) + TAG_GAP_M, float(it.handles["pos"][2]) + 0.3)
            pos[i] = np.array([tag[0], tag[1], z])
        if pair is not None and pair[0] in pos and pair[1] in pos:
            pos[pair[1]] = pos[pair[0]] + np.array([0.0, 0.0, TAG_COMPARE_UP_M])
        for i, p in pos.items():
            h = self.items[i].handles
            if h.get("tag_sent") is None or not np.allclose(h["tag_sent"], p, atol=1e-4):
                h["tag_sent"] = p
                h["label"].position = p
                h["now"].position = p

    def _poses_at(self, item: Item, src: Item, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Base transforms (F, 4, 4) in display space and robot-model joint values (F, joints)
        of a motion at local times, as _pose draws them."""
        pos, quat = analysis.sample_root(src.robot, local)
        dof = analysis.sample_dof(src.robot, local)
        qd, shift = self._display_transform(item)
        R = quat_to_matrix(qd)
        T = np.tile(np.eye(4), (len(local), 1, 1))
        T[:, :3, :3] = R @ quat_to_matrix(quat)
        T[:, :3, 3] = pos @ R.T + shift
        jmap = src.handles.get("map", item.handles["map"])
        cfg = np.stack([dof[:, i] if i is not None else np.zeros(len(local)) for i in jmap], axis=1)
        return T, cfg

    def compare_series(self, fps: float = 30.0) -> dict | None:
        """The comparison over the whole stretch where both motions play (B on A's pelvis as
        drawn): {"t": (F,) timeline s, "parts": (F, parts) cm, "mean": (F,) cm, "regions":
        {region: (F,) cm, the region's largest part}}; None without a comparison. Cached."""
        pair = self.compare_pair()
        if pair is None:
            return None
        A, B = self.items[pair[0]], self.items[pair[1]]
        sa, sb = self.shown(A), self.shown(B)
        key = (id(A), id(B), A.offset, B.offset, self.compare.heading, id(sa), id(sb), self.view.align, fps)
        if self._compare_cache[0] == key:
            return self._compare_cache[1]
        lo = max(A.offset, B.offset)
        hi = min(A.offset + sa.robot.duration, B.offset + sb.robot.duration)
        t = np.arange(lo, hi, 1.0 / fps) if hi > lo else np.zeros(0)
        out = {"t": t, "parts": np.zeros((len(t), len(self.robots.meshes))), "mean": np.zeros(len(t)),
               "regions": {}}
        if len(t):
            TA, ca = self._poses_at(A, sa, t - A.offset)
            TB, cb = self._poses_at(B, sb, t - B.offset)
            TB = align_on_pelvis(TA, TB, self.compare.heading)
            dev = self.robots.part_deviation(self.robots.forward(TA, ca), self.robots.forward(TB, cb)) * 100.0
            out["parts"], out["mean"] = dev, dev.mean(1)
            for r in REGIONS:
                idx = [k for k, g in enumerate(self.robots.part_regions) if g == r]
                if idx:
                    out["regions"][r] = dev[:, idx].max(1)
        self._compare_cache = (key, out)
        return out

    def compare_table(self) -> list[tuple[str, str, str, str, str]]:
        """Per region over the shared stretch: (region, mean cm, max cm, time of the max, % of
        frames beyond the tolerance)."""
        s = self.compare_series()
        if s is None or not len(s["t"]):
            return []
        tol = self.compare.tol_cm
        rows = [("전체 (부위 평균)", s["mean"])] + list(s["regions"].items())
        return [(name, f"{v.mean():.1f}", f"{v.max():.1f}", f"{s['t'][int(np.argmax(v))]:.2f}",
                 f"{100 * float((v > tol).mean()):.0f}") for name, v in rows]

    def _joint_map(self, motion) -> list:
        """Column of each robot-model joint in a motion's dof_pos (None = held at 0)."""
        col = {n: i for i, n in enumerate(motion.joint_names)}
        return [col.get(n) for n in self.robots.joint_names]

    def _build_item(self, item: Item, index: int) -> None:
        s = self.server
        node = f"/m{id(item)}"
        names = self.robots.joint_names
        item.handles["map"] = self._joint_map(item.robot)
        item.handles["pos"] = np.zeros(3)  # where its pelvis is drawn (camera fitting)
        missing = [n for n, i in zip(names, item.handles["map"]) if i is None]
        if missing:
            self.log(f"  {item.label}: {len(missing)} robot joints not in the motion, held at 0")
        # hidden: they carry the name tag's place and text; the view page draws the tag (TAG_JS, _send_tags)
        item.handles["label"] = s.scene.add_label(f"{node}/label", item.label, visible=False, anchor="bottom-center")
        # the segment labels being played, when names are hidden (shown, they are in the name tag): upwards too
        item.handles["now"] = s.scene.add_label(f"{node}/now", "", visible=False, anchor="bottom-center")
        item.handles["tag_node"] = node
        self._set_visible(item, "now", False)
        if item.human is not None:  # drawn by the shared skeleton node (OverlayBatch)
            hm = item.human
            item.handles["scale"] = human_scale(item)
            bones = hm.meta.get("bones", []) if hm.kind == "markers" else hm.bones()
            item.handles["bones"] = np.array(bones, dtype=int).reshape(-1, 2)
            item.handles["anchor"] = objects.anchor(hm)  # first seen pelvis
            if hm.kind == "markers":  # C3D: every placed marker as a dot, besides the marker-set sticks
                item.handles["dots"] = np.array(hm.meta.get("dots") or range(1, len(hm.joint_names)), dtype=int)
                item.handles["markers"] = s.scene.add_point_cloud(
                    f"{node}/markers", np.zeros((1, 3), np.float32), np.array(item.color, np.uint8), point_size=0.022,
                    point_shape="circle", precision="float32", point_shading="flat")
            if hm.objects:
                self._build_objects(item, node)
        # transform that starts the robot at the origin facing +x (applied when "align" is on)
        item.handles["yaw0"] = heading(item.robot.root_quat[0])
        item.handles["p0"] = item.robot.root_pos[0].copy()
        item.handles["index"] = index

    def _build_objects(self, item: Item, node: str) -> None:
        """The capture's objects: a mesh each (a bare node as axes, with a dot when it moves or is a prop's),
        lines between a prop's segments, and one set of path lines for the moving ones. Placed every frame by
        _pose_objects."""
        import trimesh

        s, hm = self.server, item.human
        for i, o in enumerate(hm.objects):
            color = OBJECT_COLORS[i % len(OBJECT_COLORS)]
            if len(o.faces):
                mesh = trimesh.Trimesh(o.vertices, o.faces, process=False)
                if len(o.faces) > OBJECT_MAX_FACES:
                    mesh = decimate(mesh, 0.005)
                item.handles[f"obj{i}"] = s.scene.add_mesh_simple(
                    f"{node}/obj{i}", np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32),
                    color=color, opacity=0.95)
            else:
                item.handles[f"obj{i}"] = s.scene.add_frame(f"{node}/obj{i}", axes_length=0.12, axes_radius=0.006)
                if o.source or o.moves:  # a node with no shape: a dot, so it shows from afar too (moves with the axes)
                    dot = trimesh.creation.icosphere(subdivisions=1, radius=OBJECT_DOT_M)
                    item.handles[f"obj{i}_dot"] = s.scene.add_mesh_simple(
                        f"{node}/obj{i}/dot", np.asarray(dot.vertices, np.float32), np.asarray(dot.faces, np.uint32),
                        color=color)
        links = [(i, o.parent) for i, o in enumerate(hm.objects) if 0 <= o.parent < len(hm.objects)]
        if links:  # a prop of several segments: each to the segment it hangs from
            item.handles["obj_link_pairs"] = np.array(links, dtype=int)
            item.handles["obj_links"] = s.scene.add_line_segments(
                f"{node}/obj_links", np.zeros((len(links), 2, 3), np.float32), np.array(item.color, np.uint8),
                line_width=3.0)
        moving = [o for o in hm.objects if o.moves]
        if moving:
            step = max(1, int(round(OBJECT_PATH_STEP_S * hm.fps)))
            segs = [np.stack([o.positions[:-step:step], o.positions[step::step]], axis=1) for o in moving
                    if len(o.positions) > step]
            segs = np.concatenate(segs) if segs else np.zeros((0, 2, 3))
            segs = segs[np.isfinite(segs).all(axis=(1, 2))]
            if len(segs):
                item.handles["obj_path_src"] = segs
                item.handles["obj_path"] = s.scene.add_line_segments(
                    f"{node}/obj_path", segs.astype(np.float32), np.array(item.color, np.uint8), line_width=2.0)

    def human_world_to_display(self, item: Item, P: np.ndarray, R: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Points of the human motion's world (skeleton, objects) where the view draws them with the robot:
        scaled about the skeleton's start (floor level) as GMR scales positions, put on the robot's start,
        then the display transform. The skeleton itself may also be set beside the robot (_pose)."""
        h = item.handles
        return objects.human_to_robot(P, h["scale"], h["anchor"], item.robot.root_pos[0]) @ R.T + shift

    def _pose_objects(self, item: Item, local: float, R: np.ndarray, shift: np.ndarray, show: bool) -> None:
        """Place the capture's objects at this time with the robot: their origins moved like the skeleton's
        points (human_world_to_display), their shapes at real size."""
        hm, h, v = item.human, item.handles, self.view
        on = show and bool(v.show_objects)
        for i in range(len(hm.objects)):
            self._set_visible(item, f"obj{i}", on)
        self._set_visible(item, "obj_links", on)
        self._set_visible(item, "obj_path", on and bool(v.show_object_paths))
        if not on:
            return
        f = int(np.clip(round(local * hm.fps), 0, hm.num_frames - 1))
        key = (f, *np.round(R, 6).ravel(), *np.round(shift, 6))
        if h.get("obj_key") == key:
            return
        h["obj_key"] = key
        for i, o in enumerate(hm.objects):
            p = o.positions[min(f, len(o.positions) - 1)]
            if not np.isfinite(p).all():
                continue
            node = h[f"obj{i}"]
            node.position = self.human_world_to_display(item, p[None], R, shift)[0].astype(np.float32)
            node.wxyz = matrix_to_quat(R @ o.rotations[min(f, len(o.rotations) - 1)]).astype(np.float32)
        if "obj_links" in h:
            pairs = h["obj_link_pairs"]
            P = np.array([o.positions[min(f, len(o.positions) - 1)] for o in hm.objects])
            ends = self.human_world_to_display(item, P[pairs.ravel()], R, shift).reshape(-1, 2, 3)
            h["obj_links"].points = np.nan_to_num(ends).astype(np.float32)
        if "obj_path" in h and h.get("obj_path_key") != key[1:]:  # the path moves only with the display transform
            h["obj_path_key"] = key[1:]
            src = h["obj_path_src"]
            h["obj_path"].points = self.human_world_to_display(item, src.reshape(-1, 3), R, shift).reshape(
                src.shape).astype(np.float32)

    def _add_body_mesh(self, item: Item) -> None:
        from ..io.smpl import BodyMeshRig

        try:
            rig = BodyMeshRig(item.source, model_dir=self.opts.smpl_model_dir)
        except Exception as e:
            self.log(f"{item.label}: no body mesh ({type(e).__name__}: {e})")
            item.handles["mesh"] = None
            return
        light = tuple(int(200 + 0.2 * c) for c in item.color)
        item.handles["rig"] = rig
        item.handles["mesh"] = self.server.scene.add_mesh_simple(
            f"/m{id(item)}/body", rig.vertices(0).astype(np.float32), rig.faces, color=light, opacity=0.9)

    def view_changed(self, *names: str) -> None:
        """Apply ViewSettings fields that need scene work (meshes); the rest act on the next tick."""
        with self.lock:
            if "robot_translucent" in names:
                self._sync_robots()
            if "body_mesh" in names and self.view.body_mesh:  # loads the body model on first use
                for it in self.items:
                    if it.kind.startswith("SMPL-X") and "mesh" not in it.handles:
                        self._add_body_mesh(it)

    def apply_settings(self, s: settings.Settings) -> None:
        """Saved 환경 설정 take effect at once: the SMPL-X model folder and the video folder.
        Isaac Sim and Blender are looked up when a job / an FBX needs them."""
        self.opts.smpl_model_dir = settings.find_smpl(s).path or self.opts.smpl_model_dir
        self.opts.video_dir = settings.video_dir(s)
        self.emit("status")

    def retarget_settings(self) -> dict:
        """How human motions opened from now on are retargeted (each motion keeps its own, Item.retarget)."""
        o = self.opts
        return {"smooth_hz": o.smooth, "foot_flat": o.foot_flat, "swing_clearance_cm": o.swing_clearance_cm,
                "self_collision": o.self_collision, "optimize": o.optimize}

    # ---------------------------------------------------------------- 이 모션의 보정 (B1)
    def _load_with(self, item: Item, foot_flat: bool, swing_clearance_cm: float, self_collision: bool,
                   optimize: bool = False) -> Item:
        """This human motion's file retargeted with these corrections (cached like any retarget), measured."""
        o, r = self.opts, item.retarget
        new = load_item(item.source, robot=o.robot, smooth=r.get("smooth_hz", o.smooth), fps=o.fps, csv_fps=o.csv_fps,
                        smpl_model_dir=o.smpl_model_dir, swing_clearance=float(swing_clearance_cm) / 100.0,
                        foot_flat=bool(foot_flat), self_collision=bool(self_collision), log=self.log,
                        optimize=bool(optimize))
        compute_metrics(new, self.fk, self.limits)
        return new

    def retarget_again(self, item: Item, foot_flat: bool | None = None, swing_clearance_cm: float | None = None,
                       self_collision: bool | None = None, optimize: bool | None = None) -> Item:
        """Retarget this human motion again with other corrections (each left out: its own) and put the new
        one in its place: same name, colour, time offset, visibility and labels. The new one remembers the
        corrections and score it replaced (info["previous_retarget"]). Takes as long as a retarget (cached
        afterwards); raises for a motion that was not retargeted here."""
        r = item.retarget
        if not r:
            raise ValueError(f"{item.label}: 리타게팅한 사람 모션이 아닙니다")
        ff = r.get("foot_flat", False) if foot_flat is None else foot_flat
        sw = r.get("swing_clearance_cm", 0.0) if swing_clearance_cm is None else swing_clearance_cm
        if not 0.0 <= float(sw) <= SWING_MAX_CM:  # as add / set_retarget (a session reads it back clamped)
            raise ValueError(f"swing_clearance_cm must be 0 (off) to {SWING_MAX_CM:g}")
        scol = r.get("self_collision", False) if self_collision is None else self_collision
        opt = r.get("optimize", False) if optimize is None else optimize
        new = self._load_with(item, ff, sw, scol, opt)
        new.info["previous_retarget"] = {**{k: r.get(k) for k in ("foot_flat", "swing_clearance_cm", "self_collision")},
                                         "optimize": bool(r.get("optimize", False)),
                                         "score": item.metrics.get("retarget_score"),
                                         "good": item.metrics.get("good_frames_pct")}
        if not self._put_in_place(item, new):
            raise ValueError(f"{item.label}: 이미 제거된 모션입니다")
        self.log(f"retargeted again {new.label}: {new.kind} (score {item.metrics.get('retarget_score')} -> "
                 f"{new.metrics.get('retarget_score')})")
        self._record({"kind": "swap", "old": item, "new": new, "what": f"다시 리타게팅 ({new.label})"})
        return new

    def _put_in_place(self, item: Item, new: Item) -> bool:
        """Show `new` in the open motion `item`'s place: its name, colour, time offset, visibility, labels (and
        their history), 시간 잘라내기 and 나누기 and its place in the overlay comparison (다시 리타게팅, and its
        되돌리기 back to the one it replaced). False when `item` is no longer open."""
        new.label, new.color, new.offset = item.label, item.color, item.offset
        new.visible, new.show_human = item.visible, item.show_human
        new.handles = {k: v for k, v in new.handles.items() if k == "phys"}  # a motion put back: drawn anew
        with self.lock:
            if item not in self.items:
                return False
            new.labels = item.labels  # under the lock: an edit made while it retargeted stays
            history = self.label_history.pop(item, None)
            cuts = self.cuts.pop(item, None)  # the same file and times: its 시간 잘라내기 stays
            splits = self.splits.pop(item, None)
            i = self.items.index(item)
            c = self.compare  # its place in the overlay comparison too (remove() would turn it off)
            was_on, was_ref, was_item = c.on, c.ref is item, c.item is item
            self.remove(item, record=False)
            self.items.insert(i, new)
            for steps in self.history.values():  # the steps of the motion are the new one's now
                self._repoint(steps, item, new)
            if was_ref:
                c.ref = new
            if was_item:
                c.item = new
            if was_ref or was_item:
                c.on = was_on
            if history is not None:
                self.label_history[new] = history
            if cuts:
                self.cuts[new] = cuts
            if splits:
                self.splits[new] = splits
            if item in self.trim_saved:
                self.trim_saved[new] = self.trim_saved[item]
            for k, it in enumerate(self.items):
                it.handles["index"] = k
            self._build_item(new, i)
            if self.view.body_mesh and new.kind.startswith("SMPL-X"):
                self._add_body_mesh(new)
            self._sync_robots()
        self.emit("items")
        if was_ref or was_item:
            self.emit("compare")
        self._request_physics(new)
        return True

    def _repoint(self, steps: list, old: Item, new: Item) -> None:
        for s in steps:
            if s["kind"] == "group":
                self._repoint(s["steps"], old, new)
            elif s.get("item") is old:
                s["item"] = new

    def correction_effect(self, items: list[Item], setting_names: list[str] | None = None,
                          controllers: list[str] | None = None,
                          progress: Callable[[int, int, str], None] | None = None,
                          cancel: Callable[[], bool] | None = None) -> dict:
        """보정 효과 and 추천 보정 (retlens.correction_effect) of these human motions: each retargeted in each setting
        (보정 없음 always, first; the corrections put on its cached retarget) and its 데이터 품질 (무결함 프레임 and the
        problems, retlens.data_quality); each motion's 추천 보정 (the most 무결함 프레임); and, 부가, 보정 없음 and 추천
        played by each controller asked for (default: 보조 힘 where it can run; [] = no physics) on the physics
        mode's runner (cached). progress(done, total, text) before each step; cancel() -> True stops after the step
        under way (the motions done before are kept). Returns {"rows", "summary", "sentences", "picks", "keys",
        "controllers", "settings", "unavailable", "skipped", "cancelled"}; rows hold each motion's 추천 again as
        setting "pick"."""
        from .. import correction_effect as ce

        humans = [it for it in items if it.retarget]
        if not humans:
            raise ValueError("보정 효과는 리타게팅한 사람 모션에서만 잴 수 있습니다")
        names = ["none", *dict.fromkeys(s for s in (setting_names or ce.DEFAULT) if s != "none")]
        bad = [s for s in names if s not in ce.CORRECTIONS]
        if bad:
            raise ValueError(f"알 수 없는 설정: {', '.join(bad)} (가능: {', '.join(ce.CORRECTIONS)})")
        asked = ["harness"] if controllers is None else list(dict.fromkeys(controllers))
        unavailable = {c: ("알 수 없는 물리" if c not in ce.CONTROLLERS else self.balance_problem(c)) for c in asked}
        unavailable = {c: why for c, why in unavailable.items() if why}
        checks = [c for c in ce.CONTROLLERS if c in asked and c not in unavailable]
        per_motion = ce.steps(names, checks)
        total = len(humans) * per_motion
        rows, picks, cancelled = [], {}, False
        step = 0

        def say(text: str) -> None:
            if progress:
                progress(step, total, text)

        for n_done, it in enumerate(humans):
            def say_(text, k, base=n_done * per_motion):
                nonlocal step
                step = base + k
                say(text)

            try:
                mine, p = ce.measure_motion(
                    it.label, names, lambda ff, sw, sc, opt, it=it: self._load_with(it, ff, sw, sc, opt),
                    lambda item, c: self._physics_metrics(item, c, cancel), checks, cancel, say_)
            except policy_runner.Cancelled:
                cancelled = True
                break
            for r in mine:
                r["source"] = it.source
            if p["setting"] is not None:
                picks[it.label] = p
            rows.extend(mine)
        step = total if not cancelled else step
        say("")
        summary = ce.summarize(rows)
        keys = ce.physics_keys(checks)
        return {"rows": rows, "summary": summary, "sentences": ce.explain(rows, picks, summary, keys),
                "picks": picks, "keys": keys, "controllers": checks, "settings": names, "unavailable": unavailable,
                "skipped": [it.label for it in items if not it.retarget], "cancelled": cancelled}

    def _physics_metrics(self, item: Item, controller: str, cancel: Callable[[], bool] | None = None) -> dict:
        """One MuJoCo run of this motion on the physics mode's runner (cached; queued behind its runs) and its
        metrics. Raises policy_runner.Cancelled once cancel() is True (the run goes on, and is cached), RuntimeError
        when it failed."""
        ended = threading.Event()
        job = self.policy.request(item.robot, controller, on_done=lambda _job: ended.set(), info={
            "label": item.label, "kind": item.kind, "source": item.source, **item.retarget})
        while not ended.wait(0.2):
            if cancel and cancel():
                raise policy_runner.Cancelled()
        if job.state != "done" or not job.result:
            raise RuntimeError(job.message or f"MuJoCo {job.state}")
        with open(job.result[:-4] + ".json", encoding="utf-8") as f:
            return json.load(f)["policy_replay"]

    def set_retarget(self, foot_flat: bool | None = None, swing_clearance_cm: float | None = None,
                     self_collision: bool | None = None, optimize: bool | None = None) -> dict:
        """리타게팅 보정 for the human motions opened from now on: 디딤발 평평 (foot_flat),
        스윙 발 보정 (swing_clearance_cm, 0 = off), 품질 최적화 (optimize) and 자기 관통 보정 (self_collision). Open motions
        keep how they were made, so opening the same file again shows the two side by side. A swing outside
        0..SWING_MAX_CM (or NaN) raises ValueError before anything is changed."""
        if swing_clearance_cm is not None:
            swing = float(swing_clearance_cm)
            if not 0.0 <= swing <= SWING_MAX_CM:
                raise ValueError(f"swing_clearance_cm must be 0 (off) to {SWING_MAX_CM:g}")
        if foot_flat is not None:
            self.opts.foot_flat = bool(foot_flat)
        if swing_clearance_cm is not None:
            self.opts.swing_clearance_cm = swing
        if self_collision is not None:
            self.opts.self_collision = bool(self_collision)
        if optimize is not None:
            self.opts.optimize = bool(optimize)
        r = self.retarget_settings()
        self.log(f"retarget settings for motions opened next: foot-flat {'on' if r['foot_flat'] else 'off'}, "
                 f"swing clearance {r['swing_clearance_cm']:g} cm, "
                 f"optimize {'on' if r['optimize'] else 'off'}, "
                 f"self-collision {'on' if r['self_collision'] else 'off'}")
        self.emit("status")
        return r

    # ---------------------------------------------------------------- playback
    def time_range(self) -> tuple[float, float]:
        end = max([it.offset + self.shown(it).robot.duration for it in self.items] or [1.0])  # MuJoCo: + the hold
        start = min([it.offset for it in self.items] or [0.0])
        return min(0.0, start), max(end, 0.1)

    def set_playing(self, on: bool) -> None:
        self.playing = bool(on)
        self.emit("time")

    def toggle_play(self) -> None:
        self.set_playing(not self.playing)

    def seek(self, t: float) -> None:
        """Go to time t (clipped to the timeline); a NaN or infinite t is ignored."""
        t = float(t)
        if not np.isfinite(t):
            return
        lo, hi = self.time_range()
        self.t = float(np.clip(t, lo, hi))
        self.emit("time")

    def step(self, n: int) -> None:
        self.playing = False
        self.seek(self.t + n / 30.0)

    def tick(self, dt: float) -> None:
        """Advance playback by dt seconds (wall time) and pose every motion. Nothing is sent
        when nothing changed (paused and untouched), so an idle scene costs nothing."""
        if self.playing:
            lo, hi = self.time_range()
            step = dt * float(self.view.speed)
            if np.isfinite(step):  # a NaN / infinite speed (the API) leaves the playhead where it is
                self.t += step
            # backwards (a negative speed) past the start: round to the end, or stop there. Played forwards, a
            # start that moved later (an offset set back to 0, a motion removed) is simply played into
            if step < 0 and self.t < lo:
                if self.view.loop and self.playlist is None:
                    self.t = hi
                else:
                    self.t, self.playing = lo, False
                    self.emit("time")
            elif self.playlist is not None:  # 라벨 구간 이어 재생: past this segment's end, on to the next one
                self._advance_playlist()
            elif self.t > hi:
                if self.view.loop:
                    self.t = lo
                else:
                    self.t, self.playing = hi, False
                    self.emit("time")
        key = (self.t, self.physics_on, self.phys_key, self._version, astuple(self.view), self.compare.key(),
               tuple((id(it), it.visible, it.show_human, it.offset) for it in self.items))
        now = time.perf_counter()
        if key == self._drawn_key and not (self.jobs_busy() and now - self._drawn_at > 0.5):
            return  # labels still show job progress twice a second
        self._drawn_key, self._drawn_at = key, now
        # one atomic group per frame: the client applies the frame at once, and viser wakes its
        # network thread once instead of once per message
        with self.lock, self.server.atomic():
            self._update_floor()
            n = len(self.items)
            T_base = np.tile(np.eye(4), (n, 1, 1))
            cfg = np.zeros((n, len(self.robots.joint_names)))
            visible = np.zeros(n, bool)
            humans, balance = [None] * n, [None] * n
            for i, item in enumerate(self.items):
                pose = self._pose(item)
                if pose is not None:
                    T_base[i], cfg[i], humans[i], balance[i] = pose
                    visible[i] = True
            pair = self.compare_pair()
            if pair is not None and visible[pair[0]] and visible[pair[1]]:
                T = self._compare_frame(T_base, cfg, visible, pair)
            else:
                T = self.robots.update(T_base, cfg, visible)
                self.compare_now, pair = None, None
            self._lift_tags(T, visible, pair)
            self._send_tags()
            self.overlays.update(humans, balance)

    def _set_floor(self, box: tuple) -> None:
        """The floor grid over box (x0, y0, x1, y1 in m, on whole metres so the lines stay on the same spots)."""
        x0, y0, x1, y1 = box
        self.server.scene.add_grid("/floor", width=x1 - x0, height=y1 - y0, cell_size=0.5, section_size=1.0,
                                   position=((x0 + x1) / 2, (y0 + y1) / 2, 0.0),
                                   fade_distance=max(100.0, 1.5 * max(x1 - x0, y1 - y0)),
                                   plane_color=(235, 235, 238), plane_opacity=1.0, shadow_opacity=0.25)
        self._floor_box = box

    def floor_box(self) -> tuple:
        """The floor's (x0, y0, x1, y1) in m."""
        return self._floor_box

    def _path_box(self, item: Item) -> np.ndarray | None:
        """(x0, y0, x1, y1) of the robot's root path over the whole clip in display space."""
        qd, shift = self._display_transform(item)
        h = item.handles
        key = (id(item.robot), *np.round(qd, 6), *np.round(shift, 6))
        if h.get("path_box_key") != key:
            pos = np.asarray(item.robot.root_pos, dtype=float)
            pos = pos[np.isfinite(pos).all(axis=1)]
            if not len(pos):
                return None
            pos = pos[:: max(1, len(pos) // 400)]
            p = pos @ quat_to_matrix(qd).T + shift
            h["path_box_key"], h["path_box"] = key, np.r_[p[:, :2].min(0), p[:, :2].max(0)]
        return h["path_box"]

    def _update_floor(self) -> None:
        """Grow / move the floor to cover every open motion's path with a margin (at least FLOOR_MIN_M square,
        centred on them); the default floor when nothing is open. Sent only when it changes."""
        v = self.view
        key = (v.side_by_side, v.spacing, v.align, tuple((id(it), id(it.robot), it.handles.get("index"))
                                                          for it in self.items))
        if key == self._floor_key:
            return
        self._floor_key = key
        boxes = [b for b in (self._path_box(it) for it in self.items) if b is not None]
        if boxes:
            b = np.array(boxes)
            lo, hi = b[:, :2].min(0) - FLOOR_MARGIN_M, b[:, 2:].max(0) + FLOOR_MARGIN_M
            mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, FLOOR_MIN_M / 2)
            lo, hi = np.floor(mid - half), np.ceil(mid + half)
            hi += (hi - lo) % 2  # an even width keeps the centre on a whole metre: the 1 m lines stay on whole metres
            box = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        else:
            box = (-FLOOR_MIN_M / 2, -FLOOR_MIN_M / 2, FLOOR_MIN_M / 2, FLOOR_MIN_M / 2)
        if box != self._floor_box:
            self._set_floor(box)

    def robot_size(self) -> float:
        """Height of the robot (m; its model at the zero pose), G1_HEIGHT when unknown."""
        if getattr(self, "_robot_height", None) is None:
            try:
                p = self.robot_profile.parts
                self._robot_height, self._tag_offset = p.top_height, p.top_height - p.standing_height + 0.32
            except Exception:  # MuJoCo missing or a model whose parts cannot be found
                self._robot_height, self._tag_offset = G1_HEIGHT, 0.85
        return self._robot_height

    def _tag_up(self) -> float:
        """Name tag height above the root: ~0.3 m above the head."""
        self.robot_size()
        return self._tag_offset

    def fit_camera(self) -> None:
        """Look at all visible robots from the front-left, far enough for the whole row."""
        with self.lock:
            pts = np.array([it.handles["pos"] for it in self.items if it.visible])
        if not len(pts):
            return
        cx, cy = pts[:, :2].mean(0)
        extent = float(np.ptp(pts[:, :2], axis=0).max()) if len(pts) > 1 else 0.0
        k = self.robot_size() / G1_HEIGHT  # the view was set for the G1; a taller robot is seen from further
        d = (2.8 + 0.6 * extent) * max(k, 0.6)
        position = np.array([cx + 0.8 * d, cy - 0.8 * d, (1.2 + 0.2 * d) * max(k, 0.6)])
        look_at = np.array([cx, cy, 0.75 * k])
        self.server.initial_camera.position = tuple(position)
        self.server.initial_camera.look_at = tuple(look_at)
        for client in self.server.get_clients().values():
            client.camera.position = tuple(position)
            client.camera.look_at = tuple(look_at)

    # ---------------------------------------------------------------- drawing
    def _display_transform(self, item: Item) -> tuple[np.ndarray, np.ndarray]:
        """(yaw quaternion, translation) from motion world to display."""
        lane = -item.handles["index"] * float(self.view.spacing) if self.view.side_by_side else 0.0
        if self.view.align:
            q = yaw_quat(-item.handles["yaw0"])
            p0 = item.handles["p0"]
            shift = -quat_to_matrix(q) @ np.array([p0[0], p0[1], 0.0])
        else:
            q, shift = np.array([1.0, 0, 0, 0]), np.zeros(3)
        return q, shift + np.array([0.0, lane, 0.0])

    @staticmethod
    def _set_visible(item: Item, key: str, on: bool) -> None:
        """Visibility of a per-motion node, sent only when it changes. The name tags ("label", "now") stay hidden
        nodes: whether their tag shows goes to the view page with their text (_send_tags)."""
        h = item.handles
        if h.get(key) is not None and h.get(f"{key}_visible") != on:
            h[f"{key}_visible"] = on
            if key not in ("label", "now"):
                h[key].visible = on

    def _send_tags(self) -> None:
        """The name tags the view page draws (TAG_JS): per shown tag its hidden node, text and motion, and the
        selected motion's node; sent (as TAG_NODE's text) only when it changes."""
        tags = []
        for it in self.items:
            h = it.handles
            node = h.get("tag_node")
            if node is None:
                continue
            for key in ("label", "now"):
                text = h.get(f"{key}_shown_text")
                if h.get(f"{key}_visible") and text:
                    tags.append({"n": f"{node}/{key}", "x": text, "m": node})
        sel = self.tag_selected.handles.get("tag_node", "") if self.tag_selected in self.items else ""
        blob = json.dumps({"sel": sel, "tags": tags}, ensure_ascii=False)
        if blob != self._tags_sent:
            self._tags_sent = blob
            self._tag_state.text = blob

    def _pose(self, item: Item):
        """Move this motion's label (and body mesh); returns (robot base transform, joint
        values, skeleton sticks or None, (support edges, CoM, ZMP) or None) for the shared
        nodes, or None when the motion is hidden."""
        h, v = item.handles, self.view
        visible = item.visible
        role = self.compare_role(item)
        self._set_visible(item, "label", visible and bool(v.show_labels))
        # in an overlay comparison the two robots are the picture: their skeletons, bodies and balance stay hidden
        show_h = visible and item.show_human and bool(v.show_humans) and role is None
        mesh = h.get("mesh") if v.body_mesh else None
        self._set_visible(item, "mesh", show_h and mesh is not None)
        self._set_visible(item, "markers", show_h)
        has_objects = item.human is not None and bool(item.human.objects)
        if not visible:
            self._set_visible(item, "now", False)
            h["now_text"] = ""
            if has_objects:
                self._pose_objects(item, 0.0, np.eye(3), np.zeros(3), False)
            return None
        src = self.shown(item)  # the physics result in physics mode
        robot = src.robot
        local = self.t - item.offset
        inside = 0.0 <= local <= robot.duration
        t = np.array([np.clip(local, 0.0, robot.duration)])
        pos, quat = analysis.sample_root(robot, t)
        dof = analysis.sample_dof(robot, t)[0]
        qd, shift = self._display_transform(item)  # the original's start, so both views line up
        R = quat_to_matrix(qd)
        p = R @ pos[0] + shift
        h["pos"] = p
        T_base = np.eye(4)
        T_base[:3, :3] = quat_to_matrix(quat_mul(qd, quat[0]))
        T_base[:3, 3] = p
        jmap = src.handles.get("map", h["map"])
        cfg = np.array([dof[i] if i is not None else 0.0 for i in jmap])
        tag = p + np.array([0.0, 0.0, self._tag_up()])  # raised over the posed robot's top in tick (_lift_tags)
        h["tag"] = tag
        text = item.label if inside else f"{item.label} (범위 밖)"
        if self.is_physics_result(item):
            note = self.fall_note(item, local)
            text += " · 물리 결과 파일" + (f" · {note}" if note else "")
        elif self.is_policy_result(item):
            note = self.fall_note(item, local)
            text += " · MuJoCo 재생 결과" + (f" · {note}" if note else "")
        elif self.physics_on:
            if src is item:  # not computed yet: still the joint angles
                job = h.get("phys_jobs", {}).get(self.phys_key)
                text += (" · 물리 대기" if job is not None and job.state == "queued" else
                         f" · 물리 계산 {100 * job.progress:.0f}%" if job is not None and job.state == "running" else
                         " · 물리 실패 (기구학 표시)")
            else:
                note = self.fall_note(src, local)
                text += self._result_tag(src) + (f" · {note}" if note else "")
        if role is not None:
            text += " · 비교 기준 (반투명)" if role == "A" else " · 비교 대상 (벗어난 부위만 색칠)"
        # one track per line: tags of robots side by side stay narrow
        labels = item.labels  # read once: opening and the API replace it from other threads
        now = ""
        if labels is not None and inside and v.show_label_now:
            shown = tag_tracks(v.label_tracks, labels.tracks)  # by default the first track only (e.g. 단계)
            stem = os.path.basename(item.label)  # a track whose label is the motion's own name says nothing new
            now = "\n".join(f"{s.track}: {s.label}" if s.track else s.label for s in labels.at(local)
                            if (shown is None or s.track in shown) and s.label != stem)
        # the segment labels go in the name tag: one tag that grows upwards from above the robot's head, so no
        # number of tracks reaches down over the robot; with names hidden they are a tag of their own, also upwards
        h["now_text"] = now  # the segment text shown over this robot, in whichever tag
        if now and v.show_labels:
            text, now = f"{text}\n{now}", ""
        if h.get("label_text") != text:
            h["label_text"] = text
            h["label_shown_text"] = tag_lines(text)
        self._set_visible(item, "now", bool(now))  # its own tag only with names hidden
        if now and h.get("now_sent") != now:
            h["now_sent"] = now
            h["now_shown_text"] = tag_lines(now)
        balance = self._pose_balance(item, src.balance, local, R, shift) if role is None else None
        if has_objects:  # with the robot (not beside it with the skeleton): the robot's hands are what is checked
            self._pose_objects(item, local, R, shift, role is None)
        sticks = None
        if "bones" in h and show_h:
            hm = item.human

            def to_display(P: np.ndarray) -> np.ndarray:
                Pd = self.human_world_to_display(item, P, R, shift)
                if v.human_beside:  # inside the robot the lines are hidden by its meshes
                    Pd = Pd + np.array([0.0, 0.8, 0.0])
                return Pd

            if mesh is not None:
                rig = h["rig"]
                f = int(np.clip(round(local * rig.fps), 0, rig.num_frames - 1))
                key = (f, v.human_beside, *np.round(R, 6).ravel(), *np.round(shift, 6))
                if h.get("mesh_key") != key:  # ~130 KB per update: only when the pose or placement changes
                    h["mesh_key"] = key
                    mesh.vertices = to_display(rig.vertices(f)).astype(np.float32)
            else:
                f = int(np.clip(round(local * hm.fps), 0, hm.num_frames - 1))
                Pd = to_display(hm.positions[f])
                b = h["bones"]
                sticks = np.stack([Pd[b[:, 0]], Pd[b[:, 1]]], axis=1)
                seen = Pd[np.isfinite(Pd).all(axis=1)]
                bad = ~np.isfinite(sticks).all(axis=(1, 2))
                if bad.any():  # a missing marker / joint: no stick (one to the origin would cross the scene)
                    sticks[bad] = seen[0] if len(seen) else 0.0
                if "markers" in h:  # placed markers only (not the virtual pelvis); occluded ones are left out
                    dots = Pd[h["dots"]]
                    dots = dots[np.isfinite(dots).all(axis=1)]
                    set_props(h["markers"], points=(dots if len(dots) else seen[:1] if len(seen) else
                                                    np.zeros((1, 3))).astype(np.float32))
        return T_base, cfg, sticks, balance

    def _pose_balance(self, item: Item, b, local: float, R: np.ndarray, shift: np.ndarray):
        """Support polygon (8 edges), CoM projection and ZMP of the frame (BalanceTrack b), on
        the floor, in display space; None when not shown."""
        if not (self.view.show_balance and item.visible and b is not None):
            return None
        f = int(np.clip(round(local * b.fps), 0, len(b.com) - 1))
        hull = b.hulls[f]
        if not len(hull):
            return None
        z = float(b.floor[f]) + 0.004

        def disp(xy: np.ndarray) -> np.ndarray:
            p = np.column_stack([xy, np.full(len(xy), z)])
            return p @ R.T + shift

        ring = disp(np.asarray(hull))
        edges = np.stack([ring, np.roll(ring, -1, axis=0)], 1)[:8] if len(ring) > 2 else np.stack([ring[:1], ring[-1:]], 1)
        pts = np.zeros((8, 2, 3))
        pts[:len(edges)] = edges
        pts[len(edges):] = edges[-1]  # unused segments collapse onto the last edge
        return pts, disp(b.com[f:f + 1, :2])[0], disp(b.zmp[f:f + 1])[0]

    # ---------------------------------------------------------------- physics mode
    @staticmethod
    def is_physics_result(item: Item) -> bool:
        """An Isaac PhysX result file (tools/isaac_replay.py --physics)."""
        return item.kind.startswith("Isaac PhysX")

    @staticmethod
    def is_policy_result(item: Item) -> bool:
        """A MuJoCo balance on / off result (tools/policy_replay.py): already simulated too."""
        return "policy_replay" in item.info

    def is_sim_result(self, item: Item) -> bool:
        return self.is_physics_result(item) or self.is_policy_result(item)

    def set_physics(self, on: bool, why: str = "button") -> None:
        self.log(f"physics mode {'on' if on else 'off'} ({why})")
        self.physics_on = bool(on)
        self._physics_changed()

    def set_assist(self, assist: float) -> None:
        self.assist = float(assist)
        self._physics_changed()

    def set_balance(self, mode: str) -> None:
        """균형 제어 (BALANCE): MuJoCo with the harness / no controller / GMT, or Isaac with the harness. Each
        motion keeps the results of every mode, so switching back is instant."""
        if mode not in BALANCE:
            raise ValueError(f"balance must be one of {tuple(BALANCE)}")
        self.log(f"balance control: {BALANCE[mode]}")
        self.balance = mode
        self._physics_changed()

    @property
    def phys_key(self):
        """Which result physics mode shows: the harness scale (Isaac) or the MuJoCo controller."""
        return self.assist if self.balance == "isaac" else self.balance

    @staticmethod
    def key_label(key) -> str:
        return f"보조 힘 x{key:g} (Isaac)" if not isinstance(key, str) else BALANCE[key]

    def mode_label(self) -> str:
        """'보조 힘 (MuJoCo)', '없음 (MuJoCo)', '추적 정책 (GMT)', '보조 힘 x1 (Isaac)'."""
        return self.key_label(self.phys_key)

    @property
    def phys_error(self) -> str:
        """Why the current mode's runs cannot start ('' when they can)."""
        return self._phys_errors.get(self.phys_key, "")

    def balance_problem(self, mode: str) -> str:
        """'' when this 균형 제어 can run here, else why not (Isaac: checked when a run starts; a developer option,
        환경 설정 > 개발용)."""
        if mode == "isaac" and not settings.load().dev_isaac:
            return DEV_ISAAC_OFF
        return self.robot_physics_problem(mode) or ("" if mode == "isaac" else self.policy.problem(mode))

    def robot_physics_problem(self, mode: str) -> str:
        """'' when physics in this mode can simulate the robot in use, else why not: another robot
        runs the MuJoCo harness / no-controller modes on its own model (policy_replay.RobotSim), GMT's
        policy is trained for the G1, Isaac loads the robot USD of 환경 설정 (empty = NVIDIA's G1)."""
        prof = self.robot_profile
        if prof.builtin or mode in ("harness", "pd"):
            return ""
        if mode == "isaac":  # the robot of this scene (a --robot start too), not the saved setting's
            usd = settings.load().robot_usd.strip().strip('"')
            if not usd:
                return (f"Isaac은 로봇 USD가 비어 있으면 NVIDIA의 G1을 씁니다. {prof.name}의 USD를 "
                        "환경 설정 > 로봇 USD에 지정하세요")
            found = settings.find_robot_usd()
            return "" if found.path else found.problem
        return f"추적 정책(GMT)은 G1용으로 학습되어 {prof.name}에는 쓸 수 없습니다. 보조 힘 (MuJoCo)나 없음 (MuJoCo)를 쓰세요"

    def _physics_changed(self) -> None:
        for it in list(self.items):
            self._request_physics(it)
        self.emit("status")

    def _request_physics(self, item: Item) -> None:
        """Start (or find) the physics run of this motion for the current mode (harness setting or
        MuJoCo controller)."""
        if not self.physics_on or self.is_sim_result(item):
            return
        key = self.phys_key
        jobs = item.handles.setdefault("phys_jobs", {})
        if key in item.handles.setdefault("phys", {}) or (key in jobs and jobs[key].state not in
                                                            ("failed", "cancelled")):
            return
        done = lambda j, it=item, k=key: self._physics_done(it, j, k)  # noqa: E731
        why = self.robot_physics_problem(self.balance)
        if why:  # never another robot's model in place of this one
            self._phys_errors[key] = why
            self.log(f"physics unavailable ({self.key_label(key)}): {why}")
            self.emit("status")
            return
        try:
            if self.balance == "isaac":
                jobs[key] = self.runner.request(item.robot, key, on_done=done)
            else:
                jobs[key] = self.policy.request(item.robot, key, on_done=done, info={
                    "label": item.label, "kind": item.kind, "source": item.source, **item.retarget})
            self._phys_errors.pop(key, None)
        except Exception as e:  # Isaac Sim / GMT not found
            self._phys_errors[key] = f"{type(e).__name__}: {e}" if self.balance == "isaac" else str(e)
            self.log(f"physics unavailable ({self.key_label(key)}): {self._phys_errors[key]}")
        self.emit("status")

    def _physics_done(self, item: Item, job, key) -> None:
        """Worker thread: load the simulated motion as the item's physics view for this mode."""
        if job.state == "done":
            try:
                phys = load_item(job.result, log=None)
                compute_metrics(phys, self.fk, self.limits)
            except Exception as e:
                job.state, job.stage, job.message = "failed", "실패", f"결과를 읽지 못함: {type(e).__name__}: {e}"
            else:
                with self.lock:
                    if item not in self.items:
                        return
                    phys.handles["map"] = self._joint_map(phys.robot)
                    item.handles.setdefault("phys", {})[key] = phys
                self.emit("item", item)
        self.emit("status")

    def _cancel(self, job) -> None:
        (self.policy if job.kind == "policy" else self.videos if self.videos.owns(job) else self.runner).cancel(job)

    def cancel_jobs(self) -> None:
        """Stop every queued or running job (MuJoCo runs and videos, Isaac runs and recordings)."""
        for it in list(self.items):
            for job in [*it.handles.get("phys_jobs", {}).values(), it.handles.get("video_job")]:
                if job is not None and job.active:
                    self._cancel(job)
        self.emit("status")

    def jobs_busy(self) -> bool:
        return self.runner.busy() or self.policy.busy() or self.videos.busy()

    def shutdown(self) -> None:
        """Stop the job workers and any running Isaac process (call on exit)."""
        self.policy.shutdown()
        self.videos.shutdown()
        self.runner.shutdown()

    def shown(self, item: Item) -> Item:
        """What is drawn and measured for this motion: its physics result in physics mode
        (once computed), else the motion itself."""
        if self.physics_on:
            phys = item.handles.get("phys", {}).get(self.phys_key)
            if phys is not None:
                return phys
        return item

    def result_text(self, phys: Item) -> str:
        """'넘어짐 2 (발끝 걸림 1 · 지지면 이탈 1) · 몸 위치 오차 4.5 cm · ...' of a simulated motion (the first causes
        when the result has them)."""
        m = phys.metrics
        pol = phys.info.get("policy_replay")
        diags = (pol or phys.info.get("physics", {})).get("fall_diagnosis") or []
        causes = cause_counts_text(diags, top=2)
        falls = m.get("phys_falls") or 0
        if causes and not pol and isinstance(falls, int) and falls > len(diags):  # Isaac diagnoses its first 20
            causes += f", 앞 {len(diags)}회"
        causes = f" ({causes})" if causes else ""
        nolimit = m.get("phys_torque_limits_missing")  # joints the robot gives no torque limit (1000 N m assumed)
        nolimit = f" · 토크 한계 없는 관절 {nolimit}개(토크 포화 판정 안 함)" if nolimit else ""
        if pol:
            hold = f" (+{pol['hold_falls']} 끝난 뒤)" if pol.get("hold_falls") else ""
            err = f"{m['phys_body_error_cm']:.1f}" if m.get("phys_body_error_cm") is not None else "-"
            pull = f" · 보조 힘 {m.get('phys_harness_pct', 0):.0f}% 체중" if pol.get("controller") == "harness" else ""
            return (f"넘어짐 {m.get('phys_falls', '-')}{causes}{hold}{pull} · 몸 위치 오차 {err} cm · "
                    f"토크 한계 초과 {m.get('phys_saturated_pct', 0):.1f}%{nolimit}")
        return (f"넘어짐 {m.get('phys_falls', '-')}{causes} · 보조 힘 {m.get('phys_harness_pct', 0):.0f}% 체중 · "
                f"토크 한계 초과 {m.get('phys_saturated_pct', 0):.1f}%{nolimit}")

    def _result_tag(self, phys: Item) -> str:
        """The label's part for a computed physics result."""
        pol = phys.info.get("policy_replay")
        if not pol:
            return " · 물리"
        err = phys.metrics.get("phys_body_error_cm")
        return (f" · {BALANCE_TAG.get(pol.get('controller'), 'MuJoCo')} · 넘어짐 {pol.get('falls', '-')}회"
                + (f" · 몸 오차 {err:.1f} cm" if err is not None else ""))

    def results_overview(self, item: Item) -> list[tuple[str, str]]:
        """(mode, result) for every physics mode computed for this motion so far, in the menu's order
        (Isaac last)."""
        phys = item.handles.get("phys", {})
        keys = sorted(phys, key=lambda k: (not isinstance(k, str), list(BALANCE).index(k) if isinstance(k, str) else -k))
        return [(self.key_label(k), self.result_text(phys[k])) for k in keys]

    def physics_status(self) -> str:
        """Physics mode at a glance (status bars): the mode, and the falls / body error of the
        motions computed in it."""
        if not self.physics_on:
            return "물리 모드: 꺼짐"
        text = f"물리 모드: {self.mode_label()}"
        done = [p for it in list(self.items) if not self.is_sim_result(it)
                and (p := it.handles.get("phys", {}).get(self.phys_key)) is not None]
        if done:
            falls = sum(p.metrics.get("phys_falls") or 0 for p in done)
            text += f" · 넘어짐 {falls}회"
            errs = [p.metrics["phys_body_error_cm"] for p in done if p.metrics.get("phys_body_error_cm") is not None]
            if errs:
                text += f" · 몸 위치 오차 {np.mean(errs):.1f} cm"
            if len(done) > 1:
                text += f" (모션 {len(done)}개 합·평균)"
        return text

    def job_text(self, item: Item) -> str:
        """One-line physics state of a motion."""
        if self.is_physics_result(item):
            return "이미 물리 결과입니다"
        if self.is_policy_result(item):
            m = item.info["policy_replay"]
            return (f"MuJoCo 재생 결과 ({item.info.get('controller_label') or m.get('controller')}) · 넘어짐 "
                    f"{m.get('falls', '-')} · 몸 위치 오차 {m.get('body_error_cm', '-')} cm")
        phys = item.handles.get("phys", {}).get(self.phys_key)
        if phys is not None:
            return f"완료 · {self.result_text(phys)}"
        job = item.handles.get("phys_jobs", {}).get(self.phys_key)
        if job is None:
            return f"실행할 수 없음: {self.phys_error}" if self.phys_error else "아직 계산 안 함"
        if job.state == "running":
            el = time.time() - job.started
            eta = f", 약 {el / job.progress * (1 - job.progress):.0f}초 남음" if job.progress > 0.4 else ""
            return f"{job.stage} {100 * job.progress:.0f}% ({el:.0f}초{eta})"
        if job.state == "queued":
            return "대기 중"
        return f"{job.stage}: {job.message}" if job.message and job.message != job.stage else job.stage

    def jobs_summary(self) -> str:
        """'물리 계산 1개 · MuJoCo 계산 1개 · 동영상 2개' for the jobs queued or running, '' when idle."""
        jobs = [j for it in list(self.items) for j in it.handles.get("phys_jobs", {}).values() if j.active]
        phys = sum(1 for j in jobs if j.kind != "policy")
        mujoco = len(jobs) - phys
        vids = sum(1 for it in list(self.items) if (j := it.handles.get("video_job")) is not None and j.active)
        parts = ([f"물리 계산 {phys}개"] if phys else []) + ([f"MuJoCo 계산 {mujoco}개"] if mujoco else []) \
            + ([f"동영상 {vids}개"] if vids else [])
        return " · ".join(parts)

    FALL_NOTE_LEAD_S = 0.75  # the name tag shows a fall at most this long before it (a cause may start long before)

    def fall_note(self, phys: Item, local: float) -> str:
        """'넘어짐 2.07s · 발끝 걸림 1.47s부터' from the first cause's onset (at most FALL_NOTE_LEAD_S before) until
        shortly after the fall; a result without causes (MuJoCo before them): '넘어짐 2.07s · 기울어짐', the rule."""
        for d in self.fall_details(phys):
            t, onset = d["time_s"], d["onset_s"]
            start = max(onset, t - self.FALL_NOTE_LEAD_S) if onset is not None else t
            if start <= local <= t + 0.5:
                after = " (클립이 끝난 뒤)" if d["after_clip"] else ""
                why = (f" · {d['cause_ko']} {onset:.2f}s부터" if d["cause"] and onset is not None else
                       f" · {d['cause_ko']}" if d["cause"] else f" · {d['rule_ko']}" if d["rule_ko"] else "")
                return f"넘어짐 {t:.2f}s{after}{why}"
        return ""

    @staticmethod
    def fall_details(src: Item) -> list[dict]:
        """Every fall of a simulated motion, in time order: {"time_s", "cause" (retlens.diagnosis id, or None when
        the result has no diagnosis), "cause_ko", "onset_s", "rule" (MuJoCo's fall rule) and "rule_ko",
        "after_clip" (MuJoCo: while holding the last pose), "evidence" (the cause's numbers), "others" (the
        other conditions found: [(cause, onset_s, already on when the window opened, on since)]), "why_none" (no
        cause: the diagnosis failed, or Isaac diagnosed only its first 20)}."""
        def one(t, d, rule, after, why_none=""):
            d = d or {}
            cause = d.get("primary_cause")
            return {"time_s": float(t), "cause": cause, "cause_ko": CAUSE_KO.get(cause, cause or ""),
                    "onset_s": d.get("primary_onset_s"), "rule": rule, "rule_ko": FALL_RULE_KO.get(rule, rule or ""),
                    "after_clip": after, "evidence": d.get("primary_evidence") or {},
                    "others": [(c["cause"], c.get("onset_s"), c.get("active_at_window_start", False),
                                c.get("active_since_s"))
                               for c in d.get("candidates") or [] if c.get("cause") != cause],
                    "why_none": "" if cause else why_none}

        pol = src.info.get("policy_replay")
        if pol:  # MuJoCo: in the clip, then while holding its last pose (older results: the rules only)
            failed = f"원인 분석 실패: {pol['fall_diagnosis_error']}" if pol.get("fall_diagnosis_error") else ""
            diag = {round(d.get("fall_time_s", 0.0), 3): d for d in pol.get("fall_diagnosis") or []}
            hold = {round(d.get("fall_time_s", 0.0), 3): d for d in pol.get("hold_fall_diagnosis") or []}
            rules, hold_rules = pol.get("fall_causes") or [], pol.get("hold_fall_causes") or []
            out = [one(t, diag.get(round(t, 3)), rules[k] if k < len(rules) else None, False, failed)
                   for k, t in enumerate(pol.get("fall_times_s") or [])]
            return out + [one(t, hold.get(round(t, 3)), hold_rules[k] if k < len(hold_rules) else None, True, failed)
                          for k, t in enumerate(pol.get("hold_fall_times_s") or [])]
        p = src.info.get("physics", {})
        diag = {round(d.get("fall_time_s", 0.0), 3): d for d in p.get("fall_diagnosis") or []}
        later = f"원인 분석은 앞 {len(diag)}회만" if diag else ""
        return [one(t, diag.get(round(t, 3)), None, False, later) for t in p.get("fall_times_s") or []]

    def fall_tip(self, src: Item, d: dict) -> str:
        """A fall explained in a few lines (the timeline's hover, the inspector): its first cause with the numbers,
        the other conditions, the rule that called it a fall."""
        t = d["time_s"]
        head = f"넘어짐 {t:.2f}s" + (" (클립이 끝난 뒤)" if d["after_clip"] else "")
        lines = []
        if d["cause"]:
            onset = d["onset_s"]
            head += f" · 1차 원인 {d['cause_ko']}" + (f" ({onset:.2f}s부터, {t - onset:.2f}초 전)" if onset is not None else "")
            pol = src.info.get("policy_replay")
            assist = (1.0 if pol.get("controller") == "harness" else 0.0) if pol else \
                src.info.get("physics", {}).get("harness_scale", 1.0)
            ev = evidence_text(d["cause"], d["evidence"], assist)
            if ev:
                lines.append(f"근거: {ev}")
            others = [f"{CAUSE_KO.get(c, c)} ({(since if before and since is not None else o):.2f}s부터"
                      f"{' 계속' if before else ''})" for c, o, before, since in d["others"] if o is not None][:3]
            if others:
                lines.append("함께: " + ", ".join(others))
            if d["rule_ko"]:
                lines.append(f"넘어짐 판정: {d['rule_ko']}")
        elif d["why_none"]:
            head += f" · {d['why_none']}" + (f" · 판정 {d['rule_ko']}" if d["rule_ko"] else "")
        elif d["rule_ko"]:
            head += f" · 판정 {d['rule_ko']} (원인 분석이 없는 이전 결과)"
        return "\n".join([head, *lines])

    def fall_tip_at(self, item: Item, t: float) -> str:
        """fall_tip of the shown result's fall at motion time t."""
        src = self.shown(item)
        d = next((d for d in self.fall_details(src) if abs(d["time_s"] - t) < 1e-6), None)
        return self.fall_tip(src, d) if d is not None else f"넘어짐 {t:.2f}s"

    @staticmethod
    def finger_rows(fg: dict | None) -> list[tuple[str, str]]:
        """Inspector rows of a retarget's fingers (retlens.fingers): which robot fingers follow which human ones and
        how far they bend; nothing for a robot without jointed fingers."""
        if not fg:
            return []
        side = {"left": "왼손", "right": "오른손"}
        ko = {"thumb": "엄지", "index": "검지", "middle": "중지", "ring": "약지", "pinky": "새끼", "finger": "손가락"}
        rows = []
        if fg.get("error"):
            rows.append(("손가락", f"따르지 못함: {fg['error']}"))
        elif fg.get("fingers"):
            parts = []
            for s, fs in fg["fingers"].items():
                parts.append(f"{side.get(s, s)} " + ", ".join(
                    ko.get(k, k) + (f"(사람 {ko.get(v['from'], v['from'])})" if v["from"] != k else "")
                    + f" 최대 {max(v['max_deg'] or [0]):g}°" for k, v in fs.items()))
            # where each joint's straight comes from (retlens.fingers): the rest pose, the clip's most open frame, or
            # some joints each (a 3ds Max Biped's curled rest); infos cached before rest_joints say only the first two
            n = fg.get("rest_joints") or {}
            rest = ("기본 자세" if fg.get("rest") == "rest pose" else
                    "클립에서 가장 편 자세" if fg.get("rest") == "clip" else
                    f"기본 자세 {n.get('rest', 0)} · 클립 {n.get('clip', 0)} 마디" if n else "기본 자세와 클립 섞임")
            rows.append(("손가락", " · ".join(parts) + f" (굽힘 기준: {rest})"))
        if fg.get("notes"):
            rows.append(("손가락 참고", "; ".join(fg["notes"])))
        return rows

    @staticmethod
    def object_rows(item: Item) -> list[tuple[str, str]]:
        """Inspector rows of the objects captured with the motion (retlens.objects): what they are, and
        whether the robot's hands meet them where the person's do. A C3D's objects are its solve's, as its
        hand–object numbers are (compare.measured_human)."""
        h = measured_human(item)
        objs = h.objects if h is not None else []
        props = (h.meta.get("props") or []) if h is not None else []
        if not objs and not props:
            return []
        rows = [("물체", ", ".join(o.name + (" (움직임)" if o.moves else "") for o in objs))] if objs else []
        for entry in props:  # props from a file of their own (retlens.props)
            name = os.path.join(os.path.basename(os.path.dirname(entry["file"])), os.path.basename(entry["file"]))
            if entry.get("skipped"):
                rows.append(("물체 파일", f"{name}: 쓰지 않음 ({entry['skipped']})"))
                continue
            if entry.get("error"):
                rows.append(("물체 파일", f"{name}: 읽지 못함 ({entry['error']})"))
            if entry.get("shapes_error"):
                rows.append(("물체 모양 파일", f"{os.path.basename(entry['shapes'])}: 읽지 못함 ({entry['shapes_error']})"))
            if entry.get("error"):
                continue
            shapes = [f"{o.name} {o.shape}" if o.shape else f"{o.name} 모양 없음 (축과 점)" for o in objs
                      if os.path.normcase(o.source) == os.path.normcase(entry["file"])]
            text = name + (f" · {', '.join(shapes)}" if shapes else "")
            if entry.get("takes"):
                text += f" · take {entry.get('take')} (파일에 {len(entry['takes'])}개)"
            rows.append(("물체 파일", text))
            if entry.get("overlap_pct") is not None and entry["overlap_pct"] < 50:
                rows.append(("물체 시간", f"{name}의 시간이 모션과 {entry['overlap_pct']:g}%만 겹침: 겹치지 않는 동안 물체가 "
                                      "처음·마지막 자리에 멈춰 보입니다"))
            if entry.get("shapes") and not entry.get("shapes_error"):
                rows.append(("물체 모양 파일", rel(entry["shapes"])))
        m = item.metrics
        per = m.get("_objects")
        if isinstance(per, dict) and per.get("error"):
            rows.append(("손–물체", f"재지 못함: {per['error']}"))
        elif m.get("hand_obj_contact_s"):
            rows.append(("손–물체", f"사람 손이 물체에 닿은 {m['hand_obj_contact_s']:g}초 중 로봇 손도 닿음 "
                                  f"{m.get('hand_obj_reach_pct', 0):g}% · 로봇 손–물체 평균 {m.get('hand_obj_err_cm', 0):g} cm"))
            far = [p for p in per or [] if p.get("robot_distance_cm") is not None]
            if far:
                rows.append(("물체별 로봇 손 거리", ", ".join(f"{p['name']} {p['robot_distance_cm']:g} cm ({p['contact_s']:g}초)"
                                                      for p in sorted(far, key=lambda p: -p["contact_s"]))))
        elif "hand_obj_contact_s" in m:
            rows.append(("손–물체", "사람 손이 물체에 닿는 순간이 없음"))
        return rows

    # ---------------------------------------------------------------- label segments (유형별 재생)
    @staticmethod
    def segment_key(s) -> str:
        """'track: label' (or the label alone in a file without tracks): how segments are grouped."""
        return f"{s.track}: {s.label}" if s.track else s.label

    def label_catalog(self) -> list[dict]:
        """Every label of the open motions' labels (files and 자동 라벨): its key ('track: label'), segment
        count, seconds and motions; the most seconds first."""
        cat: dict[str, dict] = {}
        for it in list(self.items):
            labels = it.labels
            if labels is None:
                continue
            dur = self.shown(it).robot.duration
            for s in labels.segments:
                if s.start >= dur:
                    continue
                c = cat.setdefault(self.segment_key(s), {"key": self.segment_key(s), "segments": 0, "seconds": 0.0,
                                                          "motions": []})
                c["segments"] += 1
                c["seconds"] += min(s.end, dur) - s.start
                if it.label not in c["motions"]:
                    c["motions"].append(it.label)
        return sorted(cat.values(), key=lambda c: -c["seconds"])

    def segment_list(self, key: str) -> list[tuple[Item, object]]:
        """(motion, segment) of every segment with this key in the open motions, in timeline order."""
        out = []
        for it in list(self.items):
            labels = it.labels
            dur = self.shown(it).robot.duration
            out += [(it, s) for s in (labels.segments if labels is not None else [])
                    if self.segment_key(s) == key and s.start < dur]
        return sorted(out, key=lambda p: p[0].offset + p[1].start)

    def play_segments(self, key: str, solo: bool = False, play: bool = True) -> int:
        """유형별 재생: play the segments with this key one after another (each from its start to its end, then
        the next; at the last one's end back to the first when the view loops). solo: only the motion being
        played is shown meanwhile. Returns how many segments there are (0: nothing to play)."""
        self.stop_segments()
        segs = self.segment_list(key)
        if not segs:
            return 0
        self.playlist = {"key": key, "segments": segs, "index": 0, "solo": bool(solo),
                         "visible": {id(it): it.visible for it in self.items}}
        self._goto_segment(0)
        self.set_playing(play)
        return len(segs)

    def step_segment(self, direction: int) -> tuple[Item, object] | None:
        """The previous / next segment of the playlist (wrapping round); None when nothing is being played."""
        pl = self.playlist
        if pl is None:
            return None
        self._goto_segment((pl["index"] + direction) % len(pl["segments"]), pl)
        return pl["segments"][pl["index"]]

    def stop_segments(self) -> None:
        """End 유형별 재생: the motions hidden for solo are shown again as they were."""
        pl, self.playlist = self.playlist, None
        if pl is not None and pl["solo"]:
            for it in list(self.items):
                if id(it) in pl["visible"]:
                    it.visible = pl["visible"][id(it)]
            self.emit("items")
        if pl is not None:
            self.emit("time")

    def _goto_segment(self, i: int, pl: dict | None = None) -> None:
        """To segment i of this playlist (the one read by the caller: a label edit may have replaced it since)."""
        pl = pl if pl is not None else self.playlist
        if pl is None or pl is not self.playlist or not 0 <= i < len(pl["segments"]):
            return
        pl["index"] = i
        it, s = pl["segments"][i]
        if it not in self.items:  # removed meanwhile
            self.stop_segments()
            return
        if pl["solo"]:
            for other in self.items:
                other.visible = other is it
            self.emit("items")
        lo, hi = self.time_range()
        self.t = float(np.clip(it.offset + s.start, lo, hi))
        self.emit("time")

    def _advance_playlist(self) -> None:
        pl = self.playlist
        it, s = pl["segments"][pl["index"]]
        if it not in self.items:
            self.stop_segments()
            return
        if self.t < it.offset + min(s.end, self.shown(it).robot.duration):
            return
        nxt = pl["index"] + 1
        if nxt >= len(pl["segments"]):
            if not self.view.loop:
                self.t, self.playing = it.offset + min(s.end, self.shown(it).robot.duration), False
                self.emit("time")
                return
            nxt = 0
        self._goto_segment(nxt, pl)

    def playlist_state(self) -> dict | None:
        """What 유형별 재생 is doing (front ends show it): key, position, the segment and its motion."""
        pl = self.playlist
        if pl is None or not 0 <= pl["index"] < len(pl["segments"]):
            return None
        it, s = pl["segments"][pl["index"]]
        return {"key": pl["key"], "index": pl["index"], "count": len(pl["segments"]), "solo": pl["solo"],
                "id": it.label, "start_s": s.start, "end_s": s.end}

    def problems(self, item: Item) -> dict[str, list[tuple[float, float]]]:
        """{kind: [(start_s, end_s)]} where what is shown for this motion has problems (retlens.problems:
        foot slip, penetration, ...), in motion time; its falls as the kind "fall" (start = end)."""
        out = dict(self.shown(item).metrics.get("_problems") or {})
        falls = self.falls(item)
        if falls:
            out["fall"] = [(t, t) for t, _ in falls]
        return out

    def problem_stops(self, items: list[Item] | None = None) -> list[tuple[float, str, Item]]:
        """(timeline time, kind, motion) of the start of every problem of these motions (default: the
        visible ones), in time order."""
        out = []
        for it in [it for it in (items if items is not None else list(self.items)) if it.visible]:
            out += [(it.offset + a, kind, it) for kind, sp in self.problems(it).items() for a, _ in sp]
        return sorted(out, key=lambda s: s[0])

    def next_problem(self, direction: int = 1, item: Item | None = None):
        """Pause and go to the next (direction > 0) or previous problem start of this motion (default: every
        visible one); returns (time, kind, motion), or None when there is none that way."""
        stops = self.problem_stops([item] if item is not None else None)
        ahead = [s for s in stops if (s[0] > self.t + 1e-3 if direction > 0 else s[0] < self.t - 1e-3)]
        if not ahead:
            return None
        stop = ahead[0] if direction > 0 else ahead[-1]
        self.set_playing(False)
        self.seek(stop[0])
        return stop

    def falls(self, item: Item) -> list[tuple[float, str]]:
        """(time, first cause) of each fall in what is shown for this motion."""
        return self.falls_of(self.shown(item))

    @staticmethod
    def falls_of(src: Item) -> list[tuple[float, str]]:
        """(time, first cause) of each fall; a MuJoCo result without causes: the fall rule; after the clip (MuJoCo
        holds its last pose): '클립이 끝난 뒤'. Light: the timeline asks on every paint."""
        pol = src.info.get("policy_replay")
        if pol:
            diag = {round(d.get("fall_time_s", 0.0), 3): d.get("primary_cause") for d in pol.get("fall_diagnosis") or []}
            hold = {round(d.get("fall_time_s", 0.0), 3): d.get("primary_cause")
                    for d in pol.get("hold_fall_diagnosis") or []}
            rules = pol.get("fall_causes") or []
            clip = [(t, CAUSE_KO.get(diag.get(round(t, 3)), "") or FALL_RULE_KO.get(r, r))
                    for t, r in zip(pol.get("fall_times_s") or [], rules)]
            return clip + [(t, "클립이 끝난 뒤" + (f" · {CAUSE_KO.get(hold[round(t, 3)], '')}" if hold.get(round(t, 3)) else ""))
                           for t in pol.get("hold_fall_times_s") or []]
        p = src.info.get("physics", {})
        diag = {round(d.get("fall_time_s", 0.0), 3): d.get("primary_cause") for d in p.get("fall_diagnosis") or []}
        return [(t, CAUSE_KO.get(diag.get(round(t, 3)), "")) for t in p.get("fall_times_s") or []]

    # ---------------------------------------------------------------- video
    def _video_source(self, item: Item, isaac: bool) -> tuple:
        """(robot motion to record, file-name mode, caption text, Isaac --physics) for a video of this motion: the
        motion itself, or in physics mode its result (MuJoCo or Isaac); raises when the result is not there yet."""
        physics = self.physics_on and not self.is_sim_result(item)
        if not physics:
            return item.robot, "kinematic", "기구학 재생", False
        if isaac and self.balance == "isaac":  # Isaac records its own simulation
            return item.robot, f"physics_x{self.assist:g}", f"물리: {self.mode_label()}", True
        shown = self.shown(item)
        if shown is item:  # no result: still to come, or never (failed, cancelled, cannot run here)
            job = item.handles.get("phys_jobs", {}).get(self.phys_key)
            name = self.mode_label()
            if job is not None and job.state == "failed":
                raise RuntimeError(f"{name} 계산이 실패해 녹화할 수 없습니다: {job.message or job.stage}")
            if job is not None and job.state == "cancelled":
                raise RuntimeError(f"{name} 계산을 취소해 결과가 없습니다. 물리 모드를 다시 켜면 다시 계산합니다")
            if job is None and self.phys_error:
                raise RuntimeError(f"{name}을(를) 실행할 수 없어 녹화할 수 없습니다: {self.phys_error}")
            raise RuntimeError(f"{name} 결과가 아직 없습니다. 계산이 끝나면 다시 저장하세요")
        mode = f"mujoco_{self.balance}" if self.balance != "isaac" else f"physics_x{self.assist:g}"
        return shown.robot, mode, f"물리: {self.mode_label()}", False

    def save_video(self, item: Item, engine: str = "mujoco") -> PhysicsJob:
        """Queue a video of this motion (its physics result in physics mode) in the video folder. engine "mujoco"
        (동영상 저장): drawn with MuJoCo on this robot's own model, the human skeleton beside it, a caption with the
        time, the labels and the problems. "isaac": recorded in Isaac Sim (a developer option, 환경 설정 > 개발용;
        raises when it is off or Isaac Sim is not found). Raises when the physics result is not there yet."""
        if engine not in ("mujoco", "isaac"):
            raise ValueError("engine must be 'mujoco' or 'isaac'")
        if engine == "isaac":
            return self._save_video_isaac(item)
        robot, mode, what, _ = self._video_source(item, False)
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", item.label).strip("_") or "motion"
        prof = self.robot_profile
        spec = VideoSpec(title=item.label, robot=robot, model=prof.mjcf, model_digest=prof.digest, what=what,
                         human=measured_human(item), ref=item.robot, labels=item.labels, problems=self.problems(item),
                         problem_names=PROBLEM_NAMES)
        path = os.path.join(self.opts.video_dir, f"{stem}_{mode}_{video_key(spec)[:6]}.mp4")
        job = self.videos.request(spec, path, on_done=lambda j, it=item: self._video_done(it, j))
        item.handles["video_job"] = job
        self.log(f"video {'queued' if job.active else 'exists'}: {item.label} ({what})")
        self.emit("item", item)
        self.emit("status")
        return job

    def _save_video_isaac(self, item: Item) -> PhysicsJob:
        """An Isaac recording (개발용): its physics result in physics mode; with a MuJoCo 균형 제어, Isaac replays
        the MuJoCo result as it is."""
        if not settings.load().dev_isaac:
            raise RuntimeError(DEV_ISAAC_OFF)
        why = self.robot_physics_problem("isaac")
        if why:  # Isaac would record NVIDIA's G1 in this robot's place
            raise RuntimeError(why)
        robot, mode, what, physics = self._video_source(item, True)
        mode = "isaac_" + mode
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", item.label).strip("_") or "motion"
        human = item.source if item.human is not None else None
        if item.info.get("solved_motion"):  # C3D: Isaac draws a human in its file's own frame, so use the solved skeleton
            human = item.info["solved_motion"]
        motion = replace(robot, name=stem)  # the video caption shows this name, not the cache file's
        # the name carries what the recording holds: the same clip retargeted with other settings
        # (or after a pipeline change) is another file, not the old one handed back as done
        key = self.runner.video_key(motion, human, physics, self.assist)[:6]
        path = os.path.join(self.opts.video_dir, f"{stem}_{mode}_{key}.mp4")
        job = self.runner.request_video(motion, path, human=human, physics=physics, assist=self.assist,
                                        smpl_model_dir=self.opts.smpl_model_dir,
                                        on_done=lambda j, it=item: self._video_done(it, j))
        item.handles["video_job"] = job
        self.log(f"Isaac video {'queued' if job.active else 'exists'}: {item.label} ({what})")
        self.emit("item", item)
        self.emit("status")
        return job

    def _video_done(self, item: Item, job: PhysicsJob) -> None:
        self.emit("item", item)
        self.emit("status")

    def video_text(self, item: Item) -> str:
        job = item.handles.get("video_job")
        if job is None:
            return ""
        if job.state == "done":
            return f"동영상 저장됨: {rel(job.result)}"
        if job.state == "running":
            return f"동영상: {job.stage} {100 * job.progress:.0f}% ({time.time() - job.started:.0f}초)"
        if job.state == "queued":
            return "동영상: 대기 중 (한 번에 하나씩 만듭니다)"
        return f"동영상: {job.stage}" + (f": {job.message}" if job.message and job.message != job.stage else "")

    def video_file(self, item: Item) -> str | None:
        job = item.handles.get("video_job")
        return job.result if job is not None and job.state == "done" and job.result else None

    # ---------------------------------------------------------------- describing items
    def item_facts(self, item: Item) -> list[tuple[str, str]]:
        """(label, value) rows about a motion, for inspectors."""
        m, r = item.metrics, item.robot
        rows = [("종류", item.kind), ("파일", rel(item.source)),
                ("길이", f"{r.num_frames} frames @ {r.fps:g} fps, {r.duration:.1f} s"), ("QC", str(m.get("qc", "?")))]
        res = item.info.get("ik_position_residual")
        if res:
            rows.append(("IK 잔차(평균)", ", ".join(f"{k} {v['mean_cm']} cm" for k, v in res.items())))
        if m.get("good_frames_pct") is not None:  # 데이터 품질 (retlens.data_quality)
            rows.append(("무결함 프레임", quality_text(m)))
        if m.get("retarget_grade"):  # retlens.retarget_quality
            from ..retarget_quality import SCORE_LABELS

            q = m.get("_quality") or {}
            lost = ", ".join(f"{SCORE_LABELS.get(k, k)} -{v:g}" for k, v in q.get("score_lost", {}).items())
            rows.append(("리타게팅 점수", m["retarget_grade"] + (f" · 감점: {lost}" if lost else " · 감점 없음")))
            prev = item.info.get("previous_retarget")
            if prev:  # retargeted again here (retarget_again): what it replaced
                before, good = prev.get("good"), m.get("good_frames_pct")
                rows.append(("다시 리타게팅", f"{retarget_text(*retarget_values(prev))} → "
                             f"{retarget_text(*retarget_values(item.retarget))}"
                             + (f" · 무결함 프레임 {before:.0f}% → {good:.0f}%" if before is not None and good is not None
                                else "")))
            worst = sorted(q.get("segments_deg", {}).items(), key=lambda kv: -kv[1])[:3]
            rows.append(("많이 어긋난 부위", ", ".join(f"{n} {v:g}°" for n, v in worst)))
            if q.get("pinned_joints_pct"):
                rows.append(("한계에 붙은 관절", ", ".join(f"{n.removesuffix('_joint')} {v:g}%"
                                                     for n, v in q["pinned_joints_pct"].items())))
            if q.get("collision_pairs_pct"):
                rows.append(("자기 충돌 부위", ", ".join(f"{n.replace('_link', '')} {v:g}%"
                                                   for n, v in q["collision_pairs_pct"].items())))
        rows += self.object_rows(item)
        ff = item.info.get("foot_flat")
        if ff:  # retargeted with 디딤발 평평 보정 (retlens.retarget.flatten_stance_feet)
            side = {"left": "왼", "right": "오"}
            pitch = ", ".join(f"{side.get(s, s)} {p['before']:g}° → {p['after']:g}°"
                              for s, p in ff.get("stance_pitch_deg", {}).items() if p.get("before") is not None)
            n = ff.get("frames_changed", 0)
            drop = ff.get("root_drop_cm")  # results made before the leg + pelvis version have none
            rows.append(("디딤발 평평", "켬 · 바뀐 프레임 없음" if not n else
                         f"{n}프레임 고침" + (f" · 디딤 중 발 pitch {pitch}" if pitch else "")
                         + (f" · 골반 낮춤 평균 {drop['mean']:g} / 최대 {drop['max']:g} cm" if drop else
                            f" · 뒤꿈치 뜸 평균 {ff['sole_lift_cm']['mean']:g} / 최대 {ff['sole_lift_cm']['max']:g} cm")))
        opt = item.info.get("optimize")
        if opt:  # retargeted with 품질 최적화 (retlens.quality_opt)
            rows.append(("품질 최적화", f"하지 않음 ({opt['skipped']})" if opt.get("skipped") else
                         f"켬 · 관절 최대 {opt.get('max_joint_change_deg', 0):g}° · 골반 최대 {opt.get('max_root_move_cm', 0):g} cm "
                         f"움직임 · {opt.get('seconds', 0):g}초"))
        sc = item.info.get("self_collision")
        if sc:  # retargeted with 자기 관통 보정 (retlens.retarget.separate_self_collisions)
            deep, worst = sc["frames_deeper_than_3cm"], sc["deepest_cm"]
            rows.append(("자기 관통 보정", "켬 · 바뀐 프레임 없음" if not sc["frames_changed"] else
                         f"{sc['frames_changed']}프레임 고침 · 3 cm 넘게 파고든 프레임 {deep['before']} → {deep['after']}"
                         f" · 가장 깊은 곳 {worst['before']:g} → {worst['after']:g} cm (손 포함)"))
        rows += self.finger_rows(item.info.get("fingers"))
        warn = file_warnings(item)
        if warn:  # e.g. another person's skeleton in the FBX that was not read (retlens.io.fbx)
            rows.append(("파일 주의", " · ".join(warn)))
        c3d = item.info.get("c3d")
        if c3d:  # raw markers drawn on the robot of the same take's solved skeleton
            extra = (f" (파일에는 Vicon 모델 계산값까지 점 {c3d['points']}개)" if c3d["points"] != c3d["markers"] else "")
            rows.append(("C3D 마커", f"{c3d['markers']}개{extra}, {c3d['fps']:g} Hz, {c3d['frames']} frames"))
            worst = ", ".join(f"{n} {p}%" for n, p in c3d.get("most_missing", []))
            text = f"빠짐 {c3d['missing_pct']:.1f}%" + (f" ({worst})" if worst else "")
            if c3d.get("longest_gap_marker"):
                text += f" · 가장 긴 공백 {c3d['longest_gap_s']:.2f} s ({c3d['longest_gap_marker']})"
            text += (f" · 튐 {c3d['spike_frames']}프레임 ({', '.join(c3d['spike_markers'])})" if c3d.get("spike_frames")
                     else " · 튐 없음")
            rows.append(("마커 QC", text))
            solved = rel(item.info.get("solved_motion", "?")).replace(os.sep, "/")
            rows.append(("로봇 동작", f"{solved} 리타겟 · 마커를 그 좌표로 {c3d['yaw_deg']:.0f}° 돌려 "
                                    f"맞춤 (골반 잔차 {c3d['residual_cm']:.1f} cm)"
                                    + (" · C3D 옆이 아니라 모션 폴더에서 찾은 파일" if c3d.get("solved_elsewhere") else "")))
            if c3d.get("take_warning"):
                rows.append(("주의", c3d["take_warning"]))
        if m.get("phys_ok"):
            rows.append(("물리 결과", f"{m['phys_ok']} · {self.result_text(item)}"))
        if self.is_physics_result(item):
            ref = item.info.get("reference_motion")
            rows.append(("참고", "이미 Isaac 물리 결과인 파일이라 물리 모드를 켜고 꺼도 그대로이고, 로봇 관절각만 있어 사람 "
                                 "스켈레톤이 없습니다. 사람과 나란히 보려면 원본 사람 모션을 추가하고 물리 모드를 켜세요."
                                 + (f" 원래 로봇 동작: {rel(ref)}" if ref else "")))
        if self.is_policy_result(item):
            p = item.info["policy_replay"]
            pull = "골반 보조 힘" if p.get("controller") == "harness" else "보조 힘 없음"
            rows.append(("참고", f"MuJoCo에서 시뮬레이션한 동작입니다"
                                 f"({item.info.get('controller_label') or p.get('controller')}, {pull}, 넘어짐 "
                                 f"{p.get('falls', '-')}). 물리 모드를 켜도 다시 계산하지 않습니다. 원본: "
                                 f"{rel(item.info['source']) if item.info.get('source') else '-'}"))
        return rows

    # ---------------------------------------------------------------- analysis
    def graph_keys(self) -> list[str]:
        joints = analysis.common_joints(*[it.robot for it in self.items]) if self.items else []
        return list(GRAPH_FIXED) + list(joints)

    def series(self, key: str, window: float = 0.0) -> list[tuple[Item, np.ndarray, np.ndarray]]:
        """(item, time, value) per motion for a graph key, around the current time when window > 0."""
        lo, hi = (self.t - window / 2, self.t + window / 2) if window > 0 else (-np.inf, np.inf)
        out = []
        for it in list(self.items):
            r = self.shown(it).robot
            tt = it.offset + np.arange(r.num_frames) / r.fps
            if key == GRAPH_FIXED[0]:
                y = r.root_pos[:, 2]
            elif key == GRAPH_FIXED[1]:
                v = np.linalg.norm(np.diff(r.root_pos[:, :2], axis=0), axis=1) * r.fps
                y = np.concatenate([v[:1], v])
            elif key in r.joint_names:
                y = np.degrees(r.dof_pos[:, r.joint_names.index(key)])
            else:
                continue
            sel = (tt >= lo) & (tt <= hi)
            out.append((it, tt[sel], y[sel]))
        return out

    def metric_table(self, ref: Item | None, only: Item | None = None) -> tuple[list[str], list[tuple[Item, list[str]]]]:
        """Row labels and, per motion (only: that one), its formatted values (physics results in physics mode)."""

        def f(v, fmt):
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                return "-"
            return fmt.format(v)

        qc = next(i for i, r in enumerate(METRIC_ROWS) if r[1] == "qc")  # the RMSE rows go before QC
        names = ["재생 방식"] + [r[0] for r in METRIC_ROWS[:qc]] + ["기준 대비 다리 RMSE (°)", "기준 대비 전체 RMSE (°)"] \
            + [r[0] for r in METRIC_ROWS[qc:]]
        cols = []
        for it in list(self.items) if only is None else [only]:
            shown = self.shown(it)
            m = shown.metrics
            legs = whole = "기준" if it is ref else "-"
            if ref is not None and it is not ref:
                legs, whole = self._rmse_cells(self.shown(ref).robot, shown.robot, ref.offset, it.offset, f)
            mode = (f"물리 x{shown.info['physics'].get('harness_scale', 1):g}" if self.is_physics_result(shown)
                    else f"MuJoCo · {MODE_SHORT.get(shown.info['policy_replay'].get('controller'), '없음')}"
                    if self.is_policy_result(shown)
                    else "기구학")
            vals = ["" if k is None else f((it.metrics if k in RETARGET_ROWS else m).get(k), fmt)
                    for _, k, fmt in METRIC_ROWS]
            vals = [mode] + vals[:qc] + [legs, whole] + vals[qc:]
            cols.append((it, vals))
        return names, cols

    def _rmse_cells(self, a, b, off_a: float, off_b: float, f) -> tuple[str, str]:
        """(legs, whole) RMSE cells of robot motion b against a at these offsets, remembered: the table is made
        again on every change of any motion, and each RMSE samples both clips in full."""
        cache = self.__dict__.setdefault("_rmse_memo", {})
        key = (id(a), id(b), float(off_a), float(off_b))
        hit = cache.get(key)
        if hit is not None and hit[0] is a and hit[1] is b:  # the same objects (an id can be reused)
            return hit[2]
        legs = whole = "-"
        joints, rmse, ov = analysis.joint_rmse(a, b, off_a, off_b)
        if ov > 0:
            li = [i for i, n in enumerate(joints) if any(k in n for k in analysis.LEG_KEYS)]
            legs, whole = f(float(np.median(rmse[li])), "{:.1f}"), f(float(np.median(rmse)), "{:.1f}")
        if len(cache) > 4096:
            cache.clear()
        cache[key] = (a, b, (legs, whole))
        return legs, whole

    def joint_rmse(self, ref: Item) -> list[tuple[Item, list[str], np.ndarray]]:
        out = []
        for it in list(self.items):
            if it is ref:
                continue
            joints, rmse, ov = analysis.joint_rmse(self.shown(ref).robot, self.shown(it).robot, ref.offset, it.offset)
            if ov > 0:
                out.append((it, list(joints), rmse))
        return out

    def auto_align(self, ref: Item) -> list[str]:
        """Time offsets that best match every motion's legs to the reference's."""
        notes = []
        with self.history_group(f"시간 자동 정렬 (기준 {ref.label})"):  # one step of 되돌리기
            for it in list(self.items):
                if it is ref:
                    continue
                off, rms = analysis.estimate_offset(ref.robot, it.robot, max_shift=float(self.opts.max_shift))
                self._set_attr(it, "offset", ref.offset + off, "시간 오프셋")
                notes.append(f"{it.label}: {it.offset:+.3f} s (다리 RMS {rms:.1f}°)")
        return notes
