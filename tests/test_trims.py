"""트리밍 기록 (retlens.trims): where a take's long still ends are cut (a second of stance kept), the table of kept
ranges, and retlens-cli cut --trims cutting the files by it."""

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from retlens import batch, dataset, trims  # noqa: E402
from retlens.io.bvh import load_bvh  # noqa: E402
from retlens.io.robot import load_robot_npz  # noqa: E402
from retlens.motion import SkeletonMotion  # noqa: E402
from retlens.synthetic import walking_bvh_text  # noqa: E402


def _bvh(path, stand=(3.0, 2.0), walk=4.0, fps=30.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(walking_bvh_text(seconds=walk, fps=fps, stand_s=stand))
    return str(path)


def _still(seconds=5.0, fps=30.0, moving=None):
    n = int(seconds * fps)
    pos = np.zeros((n, 3, 3))
    pos[:, 1, 2], pos[:, 2, 2] = 1.0, 1.5
    if moving is not None:
        a, b = (int(round(t * fps)) for t in moving)
        pos[a:b, :, 0] += np.arange(b - a)[:, None] / fps  # 1 m/s forward
        pos[b:, :, 0] += (b - a) / fps
    return SkeletonMotion("still", ["a", "b", "c"], np.array([-1, 0, 1]), pos, fps)


def test_suggest_keeps_a_second_of_stance(tmp_path):
    h = load_bvh(_bvh(tmp_path / "walk.bvh"))
    s = trims.suggest(h)
    assert abs(s["still_start_s"] - 3.0) < 0.25 and abs(s["still_end_s"] - 2.0) < 0.25, s
    assert abs(s["start_s"] - 2.0) < 0.25 and abs(s["end_s"] - 8.0) < 0.25, s  # 3 + 4 + 1
    s = trims.suggest(h, pad_s=0.5)
    assert abs(s["start_s"] - 2.5) < 0.25 and abs(s["end_s"] - 7.5) < 0.25, s


def test_suggest_keeps_ends_that_move_or_a_motion_that_never_does():
    s = trims.suggest(_still())
    assert (s["start_s"], s["end_s"]) == (0.0, 5.0)
    s = trims.suggest(_still(moving=(0.0, 3.0)))  # moves from its first frame: nothing cut there
    assert s["start_s"] == 0.0 and s["still_start_s"] < 0.1 and abs(s["end_s"] - 4.0) < 0.3, s
    s = trims.suggest(_still(moving=(1.5, 5.0)))  # to its last frame
    assert abs(s["start_s"] - 0.5) < 0.3 and s["end_s"] == 5.0, s


def test_table_round_trip(tmp_path):
    shoot = tmp_path / "shoot"
    a, b = str(shoot / "actor_a" / "t_01.fbx"), str(shoot / "actor_b" / "t_01.fbx")
    table = trims.table_for(a, [str(tmp_path), str(shoot)])
    assert table == os.path.join(str(shoot), trims.TABLE)  # the deepest folder holding it
    assert trims.table_for(a, []) == os.path.join(str(shoot / "actor_a"), trims.TABLE)
    trims.record(table, a, 1.2, 9.5, 12.0, {"start_s": 1.2, "end_s": 9.5})
    trims.record(table, b, 0.5, 7.0, 8.0, {"start_s": 1.0, "end_s": 7.0})
    trims.record(table, a, 1.5, 9.5, 12.0, {"start_s": 1.2, "end_s": 9.5})  # its row replaced
    rows = trims.read(table)
    assert [(r["file"], r["start_s"], r["end_s"], r["edited"]) for r in rows.values()] == \
        [("actor_a/t_01.fbx", 1.5, 9.5, "1"), ("actor_b/t_01.fbx", 0.5, 7.0, "1")]
    assert rows[trims.key(a)]["path"] == os.path.normpath(a) and rows[trims.key(a)]["duration_s"] == 12.0
    assert trims.text(rows[trims.key(b)]) == "0.50–7.00" and trims.text(None) == ""
    raw = open(table, "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf") and b"\r\n" in raw  # Excel reads it
    with open(table, "a", encoding="utf-8", newline="") as f:  # rows that do not read are left out
        f.write(",1,2\r\nactor_c/x.fbx,5,1\r\nactor_d/y.fbx,a,b\r\n")
    assert len(trims.read(table)) == 2
    trims.record(table, b, 0.6, 7.0, 8.0)  # recording another file keeps the rows that do not read, as written
    raw = open(table, encoding="utf-8-sig").read()
    assert "actor_c/x.fbx,5,1" in raw and "actor_d/y.fbx,a,b" in raw and not os.path.exists(table + ".tmp")
    trims.record(table, str(shoot / "actor_c" / "x.fbx"), 1.0, 5.0)  # its own good row replaces the bad one
    assert "actor_c/x.fbx,5,1" not in open(table, encoding="utf-8-sig").read() and len(trims.read(table)) == 3
    trims.record(table, a, 1.123456789, 9.5)  # kept to a microsecond (a frame at 120 fps is 8 ms)
    assert trims.read(table)[trims.key(a)]["start_s"] == 1.123457
    with pytest.raises(ValueError):
        trims.record(table, a, 3.0, 2.0)
    assert trims.read(str(tmp_path / "none.csv")) == {}


def _cli(*args, tmp_path):
    env = dict(os.environ, RETLENS_USER_DIR=str(tmp_path / "user"))
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "retlens_cli.py"), *args], env=env,
                         capture_output=True, timeout=300, cwd=ROOT)
    text = out.stdout.decode("utf-8").strip().splitlines()
    return out.returncode, json.loads(text[-1]) if text else None


def test_cli_cut_by_the_table(tmp_path):
    """cut --trims: each file of the table cut to its range, in its folder below the table's under --out; files given
    choose among them (one without a row is an error); no other way of cutting with it."""
    shoot = tmp_path / "shoot"
    a = _bvh(shoot / "actor_a" / "walk_a.bvh")
    b = _bvh(shoot / "actor_b" / "walk_b.bvh", stand=(1.0, 1.0))
    c = _bvh(shoot / "actor_b" / "walk_c.bvh")
    table = os.path.join(str(shoot), trims.TABLE)
    trims.record(table, a, 2.0, 8.0)
    trims.record(table, b, 0.5, 5.5)
    code, out = _cli("cut", "--trims", str(shoot), "--out", str(tmp_path / "out"), tmp_path=tmp_path)
    assert code == 0, out
    got = {os.path.relpath(p["files"][0], str(tmp_path / "out")).replace(os.sep, "/"): (p["start_s"], p["end_s"])
           for m in out["motions"] for p in m["pieces"]}
    assert got == {"actor_a/walk_a.bvh": (2.0, 8.0), "actor_b/walk_b.bvh": (0.5, 5.5)}, got
    assert abs(load_bvh(str(tmp_path / "out" / "actor_a" / "walk_a.bvh")).duration - 6.0) < 0.05
    assert [m["trim"] for m in out["motions"]] == [[2.0, 8.0], [0.5, 5.5]]
    code, out = _cli("cut", b, c, "--trims", table, "--out", str(tmp_path / "two"), tmp_path=tmp_path)
    assert code == 2 and [os.path.basename(m["file"]) for m in out["motions"]] == ["walk_c.bvh", "walk_b.bvh"]
    assert "기록이 없습니다" in out["motions"][0]["error"] and out["pieces"] == 1
    code, out = _cli("cut", "--trims", table, "--range", "0", "1", "--out", str(tmp_path / "x"), tmp_path=tmp_path)
    assert code == 1 and "--trims" in out["error"]
    code, out = _cli("cut", "--out", str(tmp_path / "x"), tmp_path=tmp_path)
    assert code == 1 and "--trims" in out["error"]


def test_tables_below_a_folder(tmp_path):
    """read_below: a folder's own table and those of the folders below it, a deeper one winning for a file."""
    shoot = tmp_path / "shoot"
    a, b = str(shoot / "day_1" / "a.bvh"), str(shoot / "day_2" / "b.bvh")
    with pytest.raises(FileNotFoundError):
        trims.read_below(str(tmp_path))
    trims.record(str(shoot / trims.TABLE), a, 1.0, 5.0)
    trims.record(str(shoot / "day_1" / trims.TABLE), a, 2.0, 4.0)
    trims.record(str(shoot / "day_2" / trims.TABLE), b, 0.5, 3.0)
    base, rows = trims.read_below(str(shoot))
    assert base == str(shoot) and trims.ranges(rows) == {trims.key(a): (2.0, 4.0), trims.key(b): (0.5, 3.0)}
    base, rows = trims.read_below(str(shoot / "day_1" / trims.TABLE))
    assert base == str(shoot / "day_1") and trims.ranges(rows) == {trims.key(a): (2.0, 4.0)}
    trims.write(str(shoot / "day_2" / trims.TABLE), [])
    with pytest.raises(ValueError):
        trims.read_below(str(shoot / "day_2"))


@pytest.fixture
def shoot(tmp_path, monkeypatch):
    """Three walks (one without a record) and a robot motion file, the first walk with labels."""
    from retlens import compare
    from retlens.synthetic import g1_motion

    monkeypatch.setattr(compare, "CACHE", str(tmp_path / "retarget"))  # not the user's retarget cache
    top = tmp_path / "shoot"
    files = {n: _bvh(top / d / f"{n}.bvh", stand=(1.0, 1.0), walk=2.0)
             for d, n in (("actor_a", "walk_a"), ("actor_b", "walk_b"), ("actor_b", "walk_c"))}
    (top / "actor_a" / "walk_a.labels.csv").write_text(
        "track,label,start_s,end_s\n이동,서기,0,1\n이동,걷기,1,3\n이동,서기,3,4\n", encoding="utf-8")
    robot = str(top / "actor_b" / "robot.npz")
    g1_motion(4.0).save_npz(robot)
    files["robot"] = robot
    return str(top), files


def _bytes(files):
    return {p: open(p, "rb").read() for p in files.values()}


def _run(top, out, opts, tmp_path, bopts=None, runner=None):
    bopts = bopts or batch.BatchOptions()
    runner = runner or batch.Batch(bopts, cache_dir=str(tmp_path / "batch"))
    return dataset.Exporter(bopts, opts, str(out), runner=runner).run([top])


def test_export_the_trimmed_files_without_retargeting(shoot, tmp_path, monkeypatch):
    """트리밍한 파일 저장: the recorded motions' own files cut to their records under their own names, the labels moved with
    them; the rest left out and named; nothing retargeted, the sources untouched."""
    top, files = shoot
    before = _bytes(files)
    monkeypatch.setattr(batch.Batch, "process", lambda self, f: pytest.fail("retargeted"))
    recs = {trims.key(files["walk_a"]): (0.5, 3.5), trims.key(files["walk_b"]): (1.0, 99.0),
            trims.key(files["robot"]): (1.0, 2.0)}
    opts = dataset.ExportOptions(qc="FAIL", allow_falls=True, formats=("human",), trims=recs, only_trimmed=True)
    out = tmp_path / "out"
    m = _run(top, out, opts, tmp_path)
    got = {c["files"][0]: (c["start_s"], c["end_s"], c["trim_s"]) for c in m["clips"]}
    assert got == {"shoot/actor_a/walk_a.bvh": (0.5, 3.5, [0.5, 3.5]),
                   "shoot/actor_b/walk_b.bvh": (1.0, 4.0, [1.0, 99.0])}
    a = out / "shoot" / "actor_a"
    full, cut = load_bvh(files["walk_a"]), load_bvh(str(a / "walk_a.bvh"))
    assert cut.num_frames == 90 and np.allclose(cut.positions, full.positions[15:105], atol=1e-4)
    with open(a / "walk_a.labels.csv", encoding="utf-8-sig", newline="") as f:
        lab = [(r["label"], round(float(r["start_s"]), 4), round(float(r["end_s"]), 4)) for r in csv.DictReader(f)]
    assert lab == [("서기", 0.0, 0.5), ("걷기", 0.5, 2.5), ("서기", 2.5, 3.0)]
    why = {os.path.basename(e["source"]): e["reason"] for e in m["excluded"]}
    assert why["walk_c.bvh"] == "트리밍 기록 없음" and why["robot.npz"].startswith("사람 모션이 없는"), why
    t = m["totals"]
    assert m["robot"] is None and m["retarget"] is None and m["trims"] == {"only_trimmed": True}
    assert (t["exported_motions"], t["trimmed_motions"], t["trimmed_seconds"]) == (2, 2, 2.0), t
    assert _bytes(files) == before
    # again into the same folder: the earlier files are replaced
    m = _run(top, out, dataset.ExportOptions(qc="FAIL", allow_falls=True, formats=("human",), only_trimmed=True,
                                             trims={trims.key(files["walk_c"]): (0.0, 2.0)}), tmp_path)
    assert [c["files"] for c in m["clips"]] == [["shoot/actor_b/walk_c.bvh"]] and not (a / "walk_a.bvh").exists()
    with pytest.raises(ValueError, match="트리밍을 기록한"):  # and nothing is removed by an export that cannot run
        _run(top, out, dataset.ExportOptions(formats=("human",), qc="FAIL", trims={}, only_trimmed=True), tmp_path)
    assert (out / "shoot" / "actor_b" / "walk_c.bvh").exists()


def test_files_cut_side_by_side(tmp_path, monkeypatch):
    """Several files are cut at once (a Blender run each) and listed in their order; one that cannot be read is said;
    stopped, the ones under way are waited for and listed, so that no file is left that the manifest does not know."""
    import threading

    from retlens import human_export

    top, n = tmp_path / "shoot", 6
    files = [_bvh(top / f"w{i}.bvh", stand=(0.5, 0.5), walk=1.0) for i in range(n)]
    recs = {trims.key(f): (0.5, 1.5) for f in files}
    (top / "w2.bvh").write_text("HIERARCHY\nnot a bvh\n", encoding="utf-8")
    monkeypatch.setattr(dataset, "HUMAN_WORKERS", 3)
    real, gate, lock, now, most = human_export.save_human, threading.Barrier(2), threading.Lock(), [0], [0]

    def slow(human, *a, **k):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        try:
            gate.wait(5)  # two at a time, or this fails
        except threading.BrokenBarrierError:
            pass
        try:
            return real(human, *a, **k)
        finally:
            with lock:
                now[0] -= 1

    monkeypatch.setattr(human_export, "save_human", slow)
    opts = dataset.ExportOptions(qc="FAIL", formats=("human",), trims=recs, only_trimmed=True)
    m = _run(str(top), tmp_path / "all", opts, tmp_path)
    assert [c["name"] for c in m["clips"]] == ["w0", "w1", "w3", "w4", "w5"] and most[0] >= 2
    assert [os.path.basename(e["source"]) for e in m["excluded"]] == ["w2.bvh"]
    monkeypatch.setattr(human_export, "save_human", real)
    seen, out = [], tmp_path / "stopped"
    bopts = batch.BatchOptions()
    m = dataset.Exporter(bopts, opts, str(out), runner=batch.Batch(bopts, cache_dir=str(tmp_path / "batch"))).run(
        [str(top)], progress=lambda k, total, name: seen.append(name), cancel=lambda: bool(seen))
    there = {f for _d, _s, fs in os.walk(out) for f in fs if f.endswith(".bvh")}
    assert m["stopped"] and seen == ["w0"] and there == {os.path.basename(c["files"][0]) for c in m["clips"]}


def test_export_trimmed_robot_and_human_together(shoot, tmp_path):
    """데이터셋 내보내기 with the records: robot and person cut on the same frames under one name, a motion without a
    record whole, a robot motion file cut too."""
    top, files = shoot
    recs = {trims.key(files["walk_a"]): (0.5, 3.5), trims.key(files["robot"]): (1.0, 2.0)}
    out = tmp_path / "out"
    m = _run(top, out, dataset.ExportOptions(qc="FAIL", formats=("npz", "human"), trims=recs), tmp_path)
    by = {os.path.basename(c["source"]): c for c in m["clips"]}
    assert set(by) == {"walk_a.bvh", "walk_b.bvh", "walk_c.bvh", "robot.npz"}, m["excluded"]
    a = by["walk_a.bvh"]
    assert a["files"] == ["shoot/actor_a/walk_a.npz", "shoot/actor_a/walk_a.bvh"] and a["trim_s"] == [0.5, 3.5]
    robot, human = load_robot_npz(str(out / a["files"][0])), load_bvh(str(out / a["files"][1]))
    assert robot.num_frames == human.num_frames == 90 and a["qc"] in ("PASS", "WARN", "FAIL")
    with open(out / a["info"], encoding="utf-8") as f:
        assert json.load(f)["trim_s"] == [0.5, 3.5]
    assert "trim_s" not in by["walk_b.bvh"] and by["walk_b.bvh"]["duration_s"] == 4.0
    assert abs(by["robot.npz"]["duration_s"] - 1.0) < 1e-6 and by["robot.npz"]["human_note"]  # no person to write
    assert m["totals"]["human_missing"] == 1 and m["totals"]["trimmed_motions"] == 2
    with pytest.raises(ValueError):  # one way of cutting to a stretch
        dataset.Exporter(batch.BatchOptions(), dataset.ExportOptions(trims=recs, range_s=(0.0, 1.0)), str(out))


def test_only_falls_inside_the_record_count(tmp_path):
    ex = dataset.Exporter(batch.BatchOptions(physics=True), dataset.ExportOptions(), str(tmp_path))
    row = {"qc": "PASS", "phys_falls": 1, "phys_fall_times_s": [8.0]}
    assert ex._reject(row) == "물리 넘어짐 1회" and ex._reject(row, (1.0, 5.0)) is None
    assert ex._reject(row, (1.0, 9.0)) == "물리 넘어짐 1회"
    assert ex._reject({"qc": "PASS", "phys_falls": 1}, (1.0, 5.0)) == "물리 넘어짐 1회"  # when is not known: it counts


def test_cli_export_by_the_table(shoot, tmp_path):
    top, files = shoot
    trims.record(os.path.join(top, trims.TABLE), files["walk_a"], 0.5, 3.5)
    out = tmp_path / "out"
    code, res = _cli("export", top, "--out", str(out), "--trims", top, "--only-trimmed", "--formats", "human", "--qc",
                     "FAIL", tmp_path=tmp_path)
    assert code == 0, res
    assert [(c["files"], c["trim_s"]) for c in res["clips"]] == [(["shoot/actor_a/walk_a.bvh"], [0.5, 3.5])]
    assert res["totals"]["excluded_by_reason"] == {"트리밍 기록 없음": 3}
    code, res = _cli("export", top, "--out", str(out), "--only-trimmed", tmp_path=tmp_path)
    assert code == 1 and "--trims" in res["error"] and (out / "shoot" / "actor_a" / "walk_a.bvh").is_file()


def test_trim_dialogs(tmp_path):
    QtCore = pytest.importorskip("PySide6.QtCore")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    from retlens.app import export_dialogs as ed

    store = QtCore.QSettings(str(tmp_path / "retlens.ini"), QtCore.QSettings.IniFormat)  # never the user's registry
    recs = {"a": (1.0, 2.0), "b": (0.0, 3.0)}
    dlg = ed.TrimExportDialog(None, store, 5, recs, str(tmp_path / "trimmed_export"))
    out, o = dlg.values()
    assert out == str(tmp_path / "trimmed_export") and o.formats == ("human",) and o.trims == recs and o.only_trimmed
    assert o.qc == "FAIL" and o.allow_falls and o.cut is None and o.min_score is None  # nothing judged
    dlg.formats.boxes["npz"].setChecked(True)
    dlg.accept()
    assert ed.TrimExportDialog(None, store, 5, recs, "x").values()[1].formats == ("npz", "human")  # remembered
    full = ed.DatasetExportDialog(None, store, 5, False, "x", recs)
    assert full.trimmed.isChecked() and full.values()[1].trims == recs and not full.values()[1].only_trimmed
    assert full.values()[1].formats == ("npz",)  # its own choice
    full.trimmed.setChecked(False)
    full.accept()
    assert ed.DatasetExportDialog(None, store, 5, False, "x", recs).values()[1].trims is None
    none = ed.DatasetExportDialog(None, store, 5, False, "x")
    assert not none.trimmed.isEnabled() and none.values()[1].trims is None
