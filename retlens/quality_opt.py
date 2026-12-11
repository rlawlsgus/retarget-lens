"""품질 최적화: a retarget correction that moves every frame's joint angles and the pelvis a little so the motion
passes the 데이터 품질 criteria (retlens.data_quality), the way PHUMA's PhySINK does it (Lee et al. 2025, arXiv
2510.26236, sec. 3.2 and appendix B): one optimisation over the whole clip of

  term       pulls towards                                                          PhySINK
  pose       each limb and the trunk pointing where the person's do (1 - cos)       fidelity
  stay       the joints and the pelvis near the retarget (it already follows the    (its smoothness and
             person's hands and head)                                               fidelity terms)
  joint      joint angles inside 97 % of their range, speeds inside 97 % of the     joint feasibility
             speed limit (a little inside data_quality's 98 %)
  ground     while the person stands still on a foot, the robot's lowest sole      grounding
             point on the floor
  sink       no sole point below the floor                                          grounding
  skate      while the person stands still on a foot, its slowest sole point still   skating
  smooth     the changes smooth in time (their second differences)                 smoothness

The criteria judge at thresholds (10 deg, 1 cm, 10 cm/s); the losses pull towards zero, as PhySINK's do, so the
result does not sit on a threshold. 몸 겹침 is not a term: 자기 관통 보정 runs after this one
(retlens.retarget.apply_corrections). Whether the person stands on a foot comes from their ankle, as
data_quality.planted judges it.

FK is MuJoCo's body tree written in torch (TorchFK), so the gradients come from autograd; the optimiser is L-BFGS.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from .motion import RobotMotion, SkeletonMotion

VERSION = 1  # bump when the optimisation changes (cached corrections are then made again)
LIMIT_SHARE = 0.97  # of a joint's range and speed limit the optimisation keeps inside (data_quality: 0.98)
# term weights and the size of a unit violation of each (m, rad, m/s): a term is ~ (violation / size)^2
WEIGHTS = {"pose": 1.0, "stay": 0.05, "joint": 10.0, "ground": 1.0, "sink": 2.0, "skate": 1.0, "smooth": 1.0}
SIZES = {"pose_deg": 5.0, "stay_rad": 0.2, "stay_m": 0.05, "stay_root_rad": 0.1, "joint_rad": 0.01,
         "joint_vel": 0.5, "ground_m": 0.005, "sink_m": 0.005, "skate_mps": 0.03, "smooth_rad": 0.004,
         "smooth_m": 0.002}
ITERATIONS = 150  # L-BFGS iterations (each with its line search)


def _torch():
    import torch

    return torch


def _quat_mat(q) -> np.ndarray:
    """3x3 rotation of a wxyz quaternion."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _skew(a) -> np.ndarray:
    x, y, z = a
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class TorchFK:
    """MuJoCo's forward kinematics of a robot model (one free joint first, hinges after; retlens.robot_profile
    checks that) in torch, over all frames at once: body frames from the root pose and the hinge angles in qpos
    order (retlens.retarget.robot_joint_names)."""

    def __init__(self, model, dtype=None):
        import mujoco as mj

        torch = _torch()
        self.dtype = dtype or torch.float64
        self.nbody = model.nbody
        self.parent = [int(p) for p in model.body_parentid]
        self.pos0 = [torch.tensor(model.body_pos[b], dtype=self.dtype) for b in range(model.nbody)]
        self.R0 = [torch.tensor(_quat_mat(model.body_quat[b]), dtype=self.dtype) for b in range(model.nbody)]
        self.free_body = None
        self.hinges = []  # per body: (column in q, K, K @ K, anchor) of each of its hinges, in order
        for b in range(model.nbody):
            hs = []
            for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
                if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
                    self.free_body = b
                    continue
                a = np.asarray(model.jnt_axis[j], dtype=float)
                K = _skew(a / np.linalg.norm(a))
                hs.append((int(model.jnt_qposadr[j]) - 7, torch.tensor(K, dtype=self.dtype),
                           torch.tensor(K @ K, dtype=self.dtype), torch.tensor(model.jnt_pos[j], dtype=self.dtype)))
            self.hinges.append(hs)
        if self.free_body is None:
            raise ValueError("the robot model has no free joint")

    def run(self, root_pos, root_R, q):
        """(R, p): lists over bodies of (T, 3, 3) rotations and (T, 3) positions (world frame) for root_pos (T, 3),
        root_R (T, 3, 3) and q (T, nq) hinge angles in qpos order."""
        torch = _torch()
        T = q.shape[0]
        eye = torch.eye(3, dtype=self.dtype)
        R = [eye.expand(T, 3, 3)] + [None] * (self.nbody - 1)
        p = [torch.zeros(T, 3, dtype=self.dtype)] + [None] * (self.nbody - 1)
        for b in range(1, self.nbody):
            if b == self.free_body:
                Rb, pb = root_R, root_pos
            else:
                Rp, pp = R[self.parent[b]], p[self.parent[b]]
                Rb = Rp @ self.R0[b]
                pb = pp + Rp @ self.pos0[b]
            for col, K, K2, anchor in self.hinges[b]:  # rotate about the joint's anchor, as mj_kinematics does
                th = q[:, col][:, None, None]
                world_anchor = pb + Rb @ anchor
                Rb = Rb @ (eye + torch.sin(th) * K + (1 - torch.cos(th)) * K2)
                pb = world_anchor - Rb @ anchor
            R[b], p[b] = Rb, pb
        return R, p


def _rotvec_mat(v):
    """(T, 3, 3) rotations of rotation vectors (T, 3), smooth through zero."""
    torch = _torch()
    th2 = (v * v).sum(-1, keepdim=True)[..., None]  # (T, 1, 1)
    th = torch.sqrt(th2 + 1e-24)
    small = th2 < 1e-8
    A = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / torch.where(small, torch.ones_like(th2), th2))
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    zero = torch.zeros_like(x)
    K = torch.stack([torch.stack([zero, -z, y], -1), torch.stack([z, zero, -x], -1), torch.stack([-y, x, zero], -1)], -2)
    return torch.eye(3, dtype=v.dtype) + A * K + B * (K @ K)


class RobotParts:
    """What the optimisation needs of a robot, made once per robot model (robot_parts): its FK, joint names,
    finger joints, limits, sole points and limb segments."""

    def __init__(self, robot: str):
        from .analysis import FootKinematics
        from .retarget import profile, robot_joint_names
        from .retarget_quality import segments

        prof = profile(robot)
        model = prof.model()
        self.digest = prof.digest
        self.fk = TorchFK(model)
        self.names = robot_joint_names(model)
        self.fingers = set(prof.finger_joints())
        limits = prof.limits()
        self.lo, self.hi, self.vmax = (np.array([limits.get(n, (-np.inf, np.inf, np.inf))[i] for n in self.names])
                                       for i in range(3))
        # sole points (body, local point, radius) of each foot, as analysis.FootKinematics finds them
        self.soles = []
        for geoms in FootKinematics(robot).soles:
            pts = []
            for g, p, r in geoms:
                local = model.geom_pos[g] + _quat_mat(model.geom_quat[g]) @ np.asarray(p, dtype=float)
                pts.append((int(model.geom_bodyid[g]), local, float(r)))
            self.soles.append(pts)
        self.segs = segments(robot)  # limb segments: robot points and the person's bodies (retarget_quality)
        self.root = prof.parts.root


_PARTS: dict = {}
_PARTS_LOCK = threading.Lock()


def robot_parts(robot: str) -> RobotParts:
    """RobotParts of this robot, kept while its model file is the same."""
    from .retarget import profile

    digest = profile(robot).digest
    with _PARTS_LOCK:
        p = _PARTS.get(robot)
        if p is None or p.digest != digest:
            p = _PARTS[robot] = RobotParts(robot)
        return p


class Problem:
    """The pieces of one clip's optimisation: the robot's parts (robot_parts), which joints move, the person's limb
    directions and standing feet."""

    def __init__(self, m: RobotMotion, human: SkeletonMotion, robot: str):
        from .data_quality import planted
        from .retarget import _resolve_bvh_bodies, profile
        from .retarget_quality import _human_at, measure

        R = robot_parts(robot)
        self.fk, self.names, self.soles = R.fk, R.names, R.soles
        self.lo, self.hi, self.vmax = R.lo, R.hi, R.vmax
        col = {n: i for i, n in enumerate(m.joint_names)}
        self.cols = [col.get(n) for n in self.names]  # model joint -> column of m.dof_pos (None: held at 0)
        self.moving = [k for k, c in enumerate(self.cols) if c is not None and self.names[k] not in R.fingers]

        # limb segments: robot points (body, local) and the person's directions (T, S, 3), as retarget_quality
        segs = R.segs
        if not segs or human.kind != "skeleton":
            raise ValueError("품질 최적화에는 사람 스켈레톤과 로봇의 팔다리가 필요합니다")
        roles = _resolve_bvh_bodies(human.joint_names, human.parents)
        role_names = sorted({r for _, _, hseg in segs for r in hseg} | {"Hips"})
        H = _human_at(human, [roles[r] for r in role_names], m.num_frames, m.fps)
        hcol = {r: i for i, r in enumerate(role_names)}
        self.seg_points = []  # per segment: ((body, local), ...) averaged at the start, the same at the end
        dirs = []
        for _, (ra, rb), (ha, hb) in segs:
            self.seg_points.append((((ra.body, ra.local),), ((rb.body, rb.local),)))
            dirs.append(H[:, hcol[hb]] - H[:, hcol[ha]])
        shoulders = [(ra, ha) for _, (ra, _rb), (ha, _hb) in segs if ha in ("LeftArm", "RightArm")]
        if len(shoulders) == 2:
            self.seg_points.append((((R.root, np.zeros(3)),), tuple((r.body, r.local) for r, _ in shoulders)))
            dirs.append(H[:, [hcol[h] for _, h in shoulders]].mean(1) - H[:, hcol["Hips"]])
        d = np.stack(dirs, 1)
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        self.human_ok = np.isfinite(d).all(-1) & (n[..., 0] > 1e-4)
        self.human_dir = np.where(self.human_ok[..., None], d / np.where(n > 1e-4, n, 1.0), 0.0)

        # the person's standing feet (data_quality.planted), from retarget_quality on this retarget
        per = measure(human, m, robot, profile(robot).model()).get("_per_frame") or {}
        if "human_contact" not in per:
            raise ValueError("사람 발 접촉을 잴 수 없습니다")
        self.planted = planted(per["human_contact"], per["human_foot_speed"])


def optimize(m: RobotMotion, human: SkeletonMotion, robot: str = "unitree_g1", iterations: int = ITERATIONS,
             problem: Problem | None = None) -> tuple[RobotMotion, dict]:
    """품질 최적화 of a robot motion retargeted from this person's skeleton: (the motion, a summary {"frames",
    "iterations", "seconds", "loss_before", "loss_after" (per term), "max_joint_change_deg", "max_root_move_cm"}).
    A motion of under 4 frames comes back as it is. Runs on one CPU thread (small tensors: more threads are slower,
    and the window stays responsive)."""
    torch = _torch()
    t0 = time.time()
    T = m.num_frames
    if T < 4:
        return m, {"frames": T, "iterations": 0, "seconds": 0.0, "max_joint_change_deg": 0.0, "max_root_move_cm": 0.0}
    P = problem or Problem(m, human, robot)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _optimize(m, P, iterations, t0)
    finally:
        torch.set_num_threads(threads)


def _optimize(m: RobotMotion, P: Problem, iterations: int, t0: float) -> tuple[RobotMotion, dict]:
    torch = _torch()
    T = m.num_frames
    dt = P.fk.dtype
    tt = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=dt)  # noqa: E731
    nq = len(P.names)
    q0 = np.zeros((T, nq))
    for k, c in enumerate(P.cols):
        if c is not None:
            q0[:, k] = m.dof_pos[:, c]
    q0_t, root_p0 = tt(q0), tt(m.root_pos)
    root_R0 = tt(np.array([_quat_mat(q) for q in m.root_quat]))
    moving = torch.tensor(P.moving, dtype=torch.long)
    mask_move = torch.zeros(nq, dtype=dt)
    mask_move[moving] = 1.0
    human_dir, human_ok = tt(P.human_dir), torch.as_tensor(P.human_ok)
    stand = torch.as_tensor(P.planted)
    lim = LIMIT_SHARE
    margin = 1.0 - lim
    lo = np.where(np.isfinite(P.lo), P.lo + margin * np.abs(P.lo), -1e9)
    hi = np.where(np.isfinite(P.hi), P.hi - margin * np.abs(P.hi), 1e9)
    lo_t, hi_t = tt(lo), tt(hi)
    has_v = np.isfinite(P.vmax) & (P.vmax > 0)
    vmax_t = tt(np.where(has_v, lim * P.vmax, 1e9))
    fps = float(m.fps)
    S = SIZES
    cos_size = 1.0 - np.cos(np.radians(S["pose_deg"]))
    soles = [[(b, tt(local), torch.tensor([0.0, 0.0, r], dtype=dt)) for b, local, r in foot] for foot in P.soles]
    G = max(len(f) for f in soles)
    segs = [(tuple((b, tt(local)) for b, local in a), tuple((b, tt(local)) for b, local in c)) for a, c in P.seg_points]

    dq = torch.zeros(T, nq, dtype=dt, requires_grad=True)
    dp = torch.zeros(T, 3, dtype=dt, requires_grad=True)
    dr = torch.zeros(T, 3, dtype=dt, requires_grad=True)

    def point(Rs, ps, refs):
        return sum(ps[b] + Rs[b] @ local for b, local in refs) / len(refs)

    def terms():
        q = q0_t + dq * mask_move
        Rroot = _rotvec_mat(dr) @ root_R0
        Rs, ps = P.fk.run(root_p0 + dp, Rroot, q)
        out = {}
        # pose: 1 - cos between the robot's segment and the person's
        v = torch.stack([point(Rs, ps, b) - point(Rs, ps, a) for a, b in segs], 1)  # (T, S, 3)
        cos = (v * human_dir).sum(-1) / torch.sqrt((v * v).sum(-1) + 1e-12)
        out["pose"] = (torch.where(human_ok, 1 - cos, torch.zeros_like(cos)) / cos_size).pow(2).mean()
        # stay near the retarget
        out["stay"] = ((dq * mask_move / S["stay_rad"]).pow(2).sum(-1).mean() / max(1, len(P.moving))
                       + (dp / S["stay_m"]).pow(2).sum(-1).mean() + (dr / S["stay_root_rad"]).pow(2).sum(-1).mean())
        # joint range and speed (moving joints)
        over = torch.relu(lo_t - q) + torch.relu(q - hi_t)
        vel = (q[1:] - q[:-1]).abs() * fps
        vover = torch.relu(vel - vmax_t)
        out["joint"] = ((over * mask_move / S["joint_rad"]).pow(2).sum(-1).mean()
                        + (vover * mask_move / S["joint_vel"]).pow(2).sum(-1).mean())
        # soles: bottoms of each foot's points (T, 2, G, 3)
        feet = []
        for foot in soles:
            pts = [ps[b] + Rs[b] @ local - r for b, local, r in foot]
            pts += [pts[-1]] * (G - len(pts))
            feet.append(torch.stack(pts, 1))
        pts = torch.stack(feet, 1)
        low = pts[..., 2].min(-1).values  # (T, 2) lowest point of each foot
        st = stand.to(dt)
        n_st = max(1.0, float(st.sum()))
        out["ground"] = ((low / S["ground_m"]).pow(2) * st).sum() / n_st
        out["sink"] = (torch.relu(-pts[..., 2]) / S["sink_m"]).pow(2).sum((1, 2)).mean()
        sp = torch.sqrt(((pts[1:, ..., :2] - pts[:-1, ..., :2]) ** 2).sum(-1) + 1e-12).min(-1).values * fps  # (T-1, 2)
        sp = torch.cat([sp[:1], sp])
        out["skate"] = ((sp / S["skate_mps"]).pow(2) * st).sum() / n_st
        # smooth changes
        d2q = dq[2:] - 2 * dq[1:-1] + dq[:-2]
        d2p = dp[2:] - 2 * dp[1:-1] + dp[:-2]
        d2r = dr[2:] - 2 * dr[1:-1] + dr[:-2]
        out["smooth"] = ((d2q * mask_move / S["smooth_rad"]).pow(2).sum(-1).mean() / max(1, len(P.moving))
                         + (d2p / S["smooth_m"]).pow(2).sum(-1).mean() + (d2r / S["smooth_rad"]).pow(2).sum(-1).mean())
        return out

    def total(parts):
        return sum(WEIGHTS[k] * v for k, v in parts.items())

    with torch.no_grad():
        before = {k: float(v) for k, v in terms().items()}
    opt = torch.optim.LBFGS([dq, dp, dr], lr=1.0, max_iter=iterations, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = total(terms())
        loss.backward()
        return loss

    opt.step(closure)
    n_iter = int(opt.state[opt._params[0]].get("n_iter", 0))
    with torch.no_grad():
        after = {k: float(v) for k, v in terms().items()}
        dq_n = (dq * mask_move).numpy()
        dp_n, dr_n = dp.numpy().copy(), dr.numpy().copy()

    from scipy.spatial.transform import Rotation

    dof = m.dof_pos.copy()
    for k in P.moving:
        dof[:, P.cols[k]] = q0[:, k] + dq_n[:, k]
    r0 = Rotation.from_quat(np.asarray(m.root_quat)[:, [1, 2, 3, 0]])
    quat = (Rotation.from_rotvec(dr_n) * r0).as_quat()[:, [3, 0, 1, 2]]
    quat *= np.where((quat * m.root_quat).sum(-1, keepdims=True) < 0, -1.0, 1.0)  # the input's hemisphere
    out = RobotMotion(m.name, list(m.joint_names), m.root_pos + dp_n, quat, dof, m.fps, m.source, dict(m.meta))
    info = {"frames": T, "iterations": n_iter, "seconds": round(time.time() - t0, 2),
            "loss_before": {k: round(v, 4) for k, v in before.items()},
            "loss_after": {k: round(v, 4) for k, v in after.items()},
            "max_joint_change_deg": round(float(np.degrees(np.abs(dq_n).max())) if dq_n.size else 0.0, 2),
            "max_root_move_cm": round(float(100 * np.linalg.norm(dp_n, axis=-1).max()), 2)}
    return out, info
