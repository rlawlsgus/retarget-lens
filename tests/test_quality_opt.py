"""품질 최적화 (retlens/quality_opt.py): the torch forward kinematics is MuJoCo's on the G1, the optimisation makes a
made-up walk's retarget better by 데이터 품질 while moving it little, a motion without a person is left as it is, and
the retarget cache tells an optimised retarget apart."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

torch = pytest.importorskip("torch")

from retlens import quality_opt as qo  # noqa: E402


def test_torch_fk_is_mujocos():
    import mujoco as mj

    from retlens.retarget import profile

    model = profile("unitree_g1").model()
    data = mj.MjData(model)
    rng = np.random.default_rng(0)
    T, nq = 5, model.nq - 7
    q = rng.uniform(-0.6, 0.6, (T, nq))
    root = rng.normal(size=(T, 3)) * 0.2 + [0.0, 0.0, 0.8]
    quat = rng.normal(size=(T, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    fk = qo.TorchFK(model)
    R, p = fk.run(torch.tensor(root), torch.tensor(np.array([qo._quat_mat(x) for x in quat])), torch.tensor(q))
    for t in range(T):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = root[t], quat[t], q[t]
        mj.mj_kinematics(model, data)
        for b in range(1, model.nbody):
            assert np.allclose(p[b][t].numpy(), data.xpos[b], atol=1e-9), b
            assert np.allclose(R[b][t].numpy(), data.xmat[b].reshape(3, 3), atol=1e-9), b


def test_optimize_a_walk(tmp_path, monkeypatch):
    from retlens import compare
    from retlens import data_quality as dq
    from retlens.analysis import FootKinematics
    from retlens.robot_profile import load as load_robot
    from retlens.synthetic import walking_bvh_text

    monkeypatch.setattr(compare, "CACHE", str(tmp_path / "cache"))
    bvh = tmp_path / "walk.bvh"
    bvh.write_text(walking_bvh_text(seconds=2.0))
    fk, limits = FootKinematics("unitree_g1"), load_robot("unitree_g1").limits()
    plain = compare.load_item(str(bvh), log=None)
    compare.compute_metrics(plain, fk, limits)
    m, info = qo.optimize(plain.robot, plain.human, iterations=60)
    assert m.num_frames == plain.robot.num_frames and m.joint_names == plain.robot.joint_names
    assert info["frames"] == m.num_frames and 0 < info["iterations"] <= 60
    assert sum(info["loss_after"].values()) < sum(info["loss_before"].values())
    assert info["max_joint_change_deg"] < 45 and info["max_root_move_cm"] < 20  # a nudge, not another motion

    opt = compare.load_item(str(bvh), log=None, optimize=True)  # the same through the retarget's corrections
    compute = compare.compute_metrics
    compute(opt, fk, limits)
    assert opt.retarget["optimize"] and opt.info["optimize"]["frames"] == m.num_frames
    assert opt.metrics[dq.GOOD] >= plain.metrics[dq.GOOD] - 1.0
    assert opt.metrics[dq.KEYS["penetration"]] <= plain.metrics[dq.KEYS["penetration"]]
    args = (str(bvh), "unitree_g1", 6.0, 30.0)
    assert compare.cache_path(*args) != compare.cache_path(*args, optimize=True)

    short = plain.robot.__class__(plain.robot.name, plain.robot.joint_names, plain.robot.root_pos[:3],
                                  plain.robot.root_quat[:3], plain.robot.dof_pos[:3], plain.robot.fps)
    same, small = qo.optimize(short, plain.human)  # too short to have a speed: as it is
    assert same is short and small["iterations"] == 0


def test_no_person_no_optimisation():
    from retlens.retarget import apply_corrections
    from retlens.synthetic import g1_motion

    m = g1_motion(seconds=1.0)
    out, info, _ = apply_corrections(m, optimize=True)
    assert info["optimize"] == {"skipped": "사람 스켈레톤이 없어 하지 않음"}
    assert np.array_equal(out.dof_pos, m.dof_pos)
