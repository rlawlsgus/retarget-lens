"""물리 값 저장 (retlens.sim_export): a MuJoCo result's 50 Hz signals cut to a motion's parts, where it is not realistic
(policy_replay.realistic_ticks: too much harness, a fall around), and the window, batch and CLI paths that share
the results (policy_runner.result_key)."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retlens import policy_replay as pr  # noqa: E402
from retlens import policy_runner as prn  # noqa: E402
from retlens import sim_export  # noqa: E402
from retlens.motion import RobotMotion  # noqa: E402
from retlens.motion_labels import MotionLabels, Segment, load_for  # noqa: E402

JOINTS = ["joint_a", "joint_b", "joint_c"]


def _result(path, seconds=4.0, hold_s=1.0, bad=(), falls=()):
    """A physics result file as policy_replay.save_result writes it (no MuJoCo): a clip of seconds plus the hold,
    50 Hz, the harness above the limit in the bad spans."""
    fps = 1.0 / pr.CONTROL_DT
    n = int(round((seconds + hold_s) * fps))
    t = np.arange(n) / fps
    assist = np.full(n, 0.05)
    for a, b in bad:
        assist[(t >= a) & (t < b)] = 0.5
    arrays = {"time_s": t.astype(np.float32), "in_clip": t < seconds, "assist_bw": assist,
              "assist_torque_bw": np.zeros(n), "assist_limit": np.float64(0.2),
              "joint_vel": np.tile(np.arange(3.0), (n, 1)) + t[:, None], "joint_torque": np.ones((n, 3)),
              "joint_torque_limit": np.full(3, 50.0), "foot_force": np.zeros((n, 2, 3)), "imu_site": np.array("imu"),
              **pr.realistic_ticks(t, assist, np.zeros(n), 0.2, falls)}
    m = RobotMotion(name="clip_sim", joint_names=JOINTS, root_pos=np.tile([0.0, 0.0, 0.8], (n, 1)),
                    root_quat=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), dof_pos=np.zeros((n, 3)) + t[:, None], fps=fps)
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    m.save_npz(str(path), arrays)
    with open(str(path)[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump({"label": "synthetic/clip", "source": "C:/synthetic/clip.npz", "controller_label": "보조 힘",
                   "policy_replay": {"controller": "harness", "falls": len(falls), "fall_times_s": list(falls)},
                   "signals": {"keys": {}, **pr.realistic_summary(arrays)}}, f)
    return str(path)


def test_realistic_ticks_leave_out_the_harness_and_the_time_around_falls():
    t = np.arange(0, 5, 0.02)
    ok = pr.realistic_ticks(t, np.where((t >= 1) & (t < 1.5), 0.3, 0.1), np.where(t >= 4.5, 0.25, 0.0), 0.2,
                            falls=[3.0])["realistic"]
    assert not ok[(t >= 1) & (t < 1.5)].any() and ok[(t >= 0.5) & (t < 1.0)].all()  # force above 20% of the weight
    assert not ok[t >= 4.5].any()  # the harness's torque above 20% of the tipping torque
    assert not ok[(t >= 2.0) & (t < 3.25)].any() and ok[(t >= 3.25) & (t < 4.5)].all()  # 1 s before, 0.25 s after
    s = pr.realistic_summary({"realistic": ok, "in_clip": t < 4.0, "assist_limit": 0.2})
    assert s["assist_limit"] == 0.2 and s["realistic_pct"] == pytest.approx(100 * ok[t < 4.0].mean(), abs=0.1)


def test_unreal_spans_are_in_motion_time_and_inside_the_clip(tmp_path):
    npz = _result(tmp_path / "r_sim.npz", bad=[(1.0, 1.5), (1.56, 2.0), (3.8, 4.6)])
    spans = sim_export.unreal_spans(npz)
    assert spans == [(1.0, 2.0), (3.8, 4.0)]  # a 60 ms gap bridged; the hold after the clip left out
    assert all(type(x) is float for s in spans for x in s)  # plain numbers (json, the timeline)
    old = tmp_path / "old_sim.npz"
    RobotMotion(name="old", joint_names=JOINTS, root_pos=np.zeros((5, 3)), root_quat=np.tile([1.0, 0, 0, 0], (5, 1)),
                dof_pos=np.zeros((5, 3)), fps=50.0).save_npz(str(old))
    with pytest.raises(ValueError, match="센서 값이 없습니다"):
        sim_export.load(str(old))


def test_parts_carry_their_ticks_signals_and_spans(tmp_path):
    npz = _result(tmp_path / "cache" / "r_sim.npz", bad=[(1.0, 1.5)], falls=[3.5])
    out = tmp_path / "out"
    lab = MotionLabels(path="", segments=[Segment("걷기", 0.5, 2.5, "이동")])
    parts = sim_export.save_parts(npz, str(out), ["clip_01", "clip_02"], [(0.0, 2.0), (2.0, 4.0)],
                                  info={"motion_source": "C:/synthetic/clip.bvh", "extra": 1}, labels=lab)
    a, b = parts
    assert [p["ticks"] for p in parts] == [100, 100] and a["files"] == [str(out / "clip_01_sim.npz")]
    assert a["unreal_s"] == pytest.approx(0.5) and a["falls"] == 0 and b["falls"] == 1
    with np.load(str(out / "clip_02_sim.npz")) as d:
        assert d["time_s"][0] == 0.0 and d["source_time_s"][0] == pytest.approx(2.0)
        assert d["joint_vel"].shape == (100, 3) and d["joint_vel"][0, 0] == pytest.approx(2.0)
        assert d["joint_torque_limit"].shape == (3,)  # per joint, not per tick: as it was
        assert d["dof_pos"][0, 0] == pytest.approx(2.0, abs=1e-6)
    with open(out / "clip_02_sim.json", encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["motion_source"] == "C:/synthetic/clip.bvh" and doc["motion_start_s"] == 2.0 and doc["extra"] == 1
    assert doc["physics_result"] == os.path.abspath(npz) and doc["controller"] == "harness"
    assert doc["falls_s"] == [1.5] and doc["unrealistic_spans_s"] == [[0.5, 1.76]]  # fall 3.5: ticks 2.5-3.74 s
    assert doc["realistic_pct"] == pytest.approx(37.0) and doc["assist_limit"] == 0.2 and "source" not in doc
    found = load_for(str(out / "clip_01_sim.npz"), 50.0, 2.0)  # RetLens finds the part's labels beside it
    assert [(s.label, s.start, s.end) for s in found.segments] == [("걷기", 0.5, 2.0)]
    with pytest.raises(ValueError, match="덮어쓰게"):  # never over the result, nor the files saved with it
        sim_export.save_parts(npz, str(tmp_path / "cache"), ["r"], [(0.0, 1.0)])
    with pytest.raises(ValueError, match="덮어쓰게"):
        sim_export.save_parts(npz, str(out), ["clip_01"], [(0.0, 1.0)], avoid=[str(out / "clip_01_sim.json")])
    with pytest.raises(ValueError, match="다른 모션의 결과"):
        sim_export.save_parts(npz, str(tmp_path / "x"), ["long"], [(0.0, 6.0)])


def test_an_opened_result_and_its_parts_mark_the_unreal_time(tmp_path):
    from retlens.compare import compute_metrics, load_item

    npz = _result(tmp_path / "r_sim.npz", bad=[(1.0, 1.5)])
    sim_export.save_parts(npz, str(tmp_path / "out"), ["p"], [(0.5, 3.0)])
    for path, spans, pct in [(npz, [(1.0, 1.5)], 87.5), (str(tmp_path / "out" / "p_sim.npz"), [(0.5, 1.0)], 80.0)]:
        item = load_item(path)  # the result itself, and a part saved from it (물리 값)
        compute_metrics(item, None, {})
        assert item.metrics["phys_realistic_pct"] == pytest.approx(pct)
        assert item.metrics["_problems"]["unreal"] == spans


def test_window_and_batch_share_their_mujoco_results(tmp_path):
    """데이터셋 일괄 처리 keeps its harness runs where the physics mode looks (and the other way round)."""
    from retlens import batch

    m = RobotMotion(name="walk", joint_names=JOINTS, root_pos=np.zeros((10, 3)),
                    root_quat=np.tile([1.0, 0, 0, 0], (10, 1)), dof_pos=np.zeros((10, 3)), fps=30.0)
    b = batch.Batch(batch.BatchOptions(), cache_dir=str(tmp_path / "cache" / "batch"))
    runner = prn.PolicyRunner(str(tmp_path / "cache" / "policy"), simulate=lambda *a: None)
    try:
        assert b.policy_cache() == runner.cache_dir
        assert prn.result_path(b.policy_cache(), m, "harness", prn.result_key(m, "harness", None)) == \
            runner.out_path(m, "harness")
    finally:
        runner.shutdown()


def test_a_real_run_records_realistic_ticks(tmp_path):
    pytest.importorskip("mujoco")
    files = pr.gmt_paths()
    if not os.path.isfile(files["model"]):
        pytest.skip("no G1 MuJoCo model (GMT)")
    n, fps = 60, 30.0  # standing still: the harness barely pulls
    still = pr.Reference(np.tile([0.0, 0.0, 0.793], (n, 1)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)),
                         np.tile(pr.GMT_DEFAULT, (n, 1)), fps)
    res = pr.run(pr.G1Sim(files["model"], "harness"), still, hold_s=0.4)
    s = res.signals
    assert s["realistic"].dtype == bool and s["assist_bw"].max() < 0.2 and s["realistic"][s["in_clip"]].mean() > 0.9
    assert float(s["body_weight_n"]) > 300 and 0.5 < float(s["com_height_m"]) < 0.9
    out = pr.save_result(res, str(tmp_path / "still_sim.npz"), list(pr.GMT_DOFS), {})
    with open(out[:-4] + ".json", encoding="utf-8") as f:
        assert json.load(f)["signals"]["realistic_pct"] > 90
    (part,) = sim_export.save_parts(out, str(tmp_path / "out"), ["still"], [(0.0, n / fps)])  # to the last frame's end
    assert part["ticks"] == int(np.ceil((n - 1) / fps / pr.CONTROL_DT)) and part["realistic_pct"] > 90  # not the hold
