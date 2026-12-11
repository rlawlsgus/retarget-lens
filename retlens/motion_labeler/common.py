r"""공통 관절 형식: RetLens 골격 → 17관절(retlens.autolabel.signals.JOINTS), 30 fps, z 위, m, 바닥 z = 0."""

from __future__ import annotations

import numpy as np

from ..autolabel.body import prepare
from ..autolabel.signals import JOINTS
from ..motion import SkeletonMotion


def add_head_from_neck_end(human: SkeletonMotion) -> list[str]:
    """머리 관절이 없고 목 끝점(Neck의 End Site)만 있는 골격(Rokoko BVH 등): 목 끝점을 Head로 쓴다."""
    names = list(human.joint_names)
    if any(n.split(":")[-1].split("_")[-1] in ("Head", "head", "HEAD") for n in names):
        return []
    ends = [i for i, n in enumerate(names) if n.lower().endswith("neck_end")]
    if not ends:
        return []
    i = ends[0]
    prefix = names[i][: -len("Neck_end")]
    names[i] = prefix + "Head"
    human.joint_names = names
    return ["머리 관절이 없어 목 끝점(Neck End Site)을 머리로 씀"]
_MVN_BVH = {"Hip": "UpLeg", "Knee": "Leg", "Ankle": "Foot", "Shoulder": "Arm", "Elbow": "ForeArm", "Wrist": "Hand",
            "Collar": "Shoulder"}


def rename_mvn_bvh(human: SkeletonMotion) -> list[str]:
    """Xsens MVN BVH 이름(LeftHip·LeftKnee·LeftAnkle, LeftCollar·LeftShoulder·LeftElbow·LeftWrist)을
    RetLens가 찾는 이름(LeftUpLeg·LeftLeg·LeftFoot, LeftShoulder·LeftArm·LeftForeArm·LeftHand)으로 바꾼다.
    MVN에서는 Shoulder가 위팔 관절이고 Collar가 빗장뼈라 이름 그대로 두면 팔이 한 칸 어긋난다."""
    names = list(human.joint_names)
    if not {"LeftCollar", "LeftElbow", "LeftHip", "RightCollar"} <= set(names):
        return []
    out = []
    for n in names:
        side = "Left" if n.startswith("Left") else "Right" if n.startswith("Right") else ""
        part = n[len(side):]
        out.append(side + _MVN_BVH[part] if side and part in _MVN_BVH else n)
    human.joint_names = out
    return ["Xsens MVN BVH 관절 이름을 바꿔 읽음 (Hip→UpLeg, Collar→Shoulder, Shoulder→Arm 등)"]


def common_format(human: SkeletonMotion, extra_notes=()):
    """RetLens prepare로 17관절·30 fps로 맞추고 바닥을 z = 0에 둔다 → (위치 (T, 17, 3) float32, dims, notes, 바닥 이동 m,
    바닥 맞춘 관절 dict(float64, 검사용)). 저장본(save_clip)과 같은 값 (위치는 float32로 저장·사용)."""
    P, dims, notes = prepare(human)
    notes = list(extra_notes) + list(notes)
    pos = np.stack([P[k] for k in JOINTS], axis=1)
    # 바닥을 z = 0에: 발끝 관절의 낮은 쪽 5백분위가 발끝 관절 높이(dims h_toe, RetLens가 디딘 발에서 잰 값)가 되게.
    # 원본의 높이 기준이 바닥이 아닌 데이터(MVN 엑셀 내보내기 등)를 맞추려는 것. 2 cm 안이면 그대로 둔다.
    feet = np.minimum(pos[:, JOINTS.index("l_foot"), 2], pos[:, JOINTS.index("r_foot"), 2])
    floor = float(np.percentile(feet, 5) - dims["h_toe"])
    if abs(floor) > 0.02:
        pos[..., 2] -= floor
        for k in P:
            P[k] = P[k] - np.array([0.0, 0.0, floor])
        notes.append(f"바닥 높이를 {floor * 100:+.1f} cm 옮겨 z = 0에 맞춤")
    return pos.astype(np.float32), dims, notes, floor, P
