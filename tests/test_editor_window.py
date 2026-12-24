"""The editor window as a whole (retlens/app/editor.py), offscreen: no widget opens as a window of its own.

A widget made visible before it has a parent opens as a small top-level window for a moment; that window takes the
focus, and the right-click menu of 계층 / 타임라인 that selected the motion closed at once (0.11.0: the inspector's
자동 라벨 button and its 편집됨 line)."""

import json
import os
import socket
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWebEngineWidgets")

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QMenu, QWidget  # noqa: E402

from retlens import motion_labels  # noqa: E402
from retlens.app.scene import DEFAULT_URDF  # noqa: E402

APP = QApplication.instance() or QApplication([])
SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "samples", "synthetic_g1_walk.npz")
pytestmark = pytest.mark.skipif(not (os.path.isfile(DEFAULT_URDF) and os.path.isfile(SAMPLE)),
                                reason="needs the GMR G1 assets and data/samples (tools/make_samples.py)")


class _Stray(QObject):
    """Widgets shown as windows that are not the main window, a menu, a dialog or a tooltip."""

    def __init__(self):
        super().__init__()
        self.found = []

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Show and isinstance(obj, QWidget) and obj.isWindow() \
                and not isinstance(obj, (QMainWindow, QMenu, QDialog)) and type(obj).__name__ != "QTipLabel":
            self.found.append((type(obj).__name__, str(getattr(obj, "text", lambda: "")())[:40]))
        return False


def test_selecting_motions_opens_no_stray_window(tmp_path, monkeypatch):
    import viser

    from retlens.app import editor
    from retlens.app import scene as scmod
    from retlens.synthetic import walking_bvh_text

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")  # no local API here
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    watch = _Stray()
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        APP.processEvents()
        APP.installEventFilter(watch)
        bvh = tmp_path / "walk.bvh"
        bvh.write_text(walking_bvh_text(seconds=3.0))
        rules = tmp_path / "r.yaml"
        rules.write_text("name: t\ntracks:\n  - track: 동작\n    rules:\n      - {label: 서기}\n", encoding="utf-8")
        human, robot = sc.add(str(bvh)), sc.add(SAMPLE)
        assert not sc.auto_label(human, str(rules)).error
        for it in (human, robot, human):  # a human motion shows 자동 라벨, a robot one does not
            win.select(it)
            APP.processEvents()
        lab = human.labels
        new, seg = motion_labels.relabeled(lab, lab.segments[0], "걷기")
        win.edit_labels(human, lab, (new, seg), "라벨 바꾸기", before=lab.segments[0])  # 편집됨 shows
        for it in (robot, human):
            win.select(it)
            APP.processEvents()
        assert watch.found == []
    finally:
        APP.removeEventFilter(watch)
        if win is not None:  # gone before the interpreter ends (not close(): it asks about the unsaved label edit)
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_a_session_keeps_the_dataset_tab(tmp_path, monkeypatch):
    """The 데이터셋 tab's folders, options, filter and sort go into the work session; opening it fills the rows from
    the batch cache (nothing is computed), and a folder that is gone is kept and said."""
    import shutil
    import time

    import viser

    from retlens import batch
    from retlens.app import editor
    from retlens.app import scene as scmod

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    data_dir, gone = tmp_path / "shoot", tmp_path / "gone"
    data_dir.mkdir()
    gone.mkdir()
    for name in ("a_walk.npz", "b_walk.npz", "c_walk.npz"):
        shutil.copy(SAMPLE, data_dir / name)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None

    def wait(cond, what):
        end = time.time() + 60
        while not cond():
            APP.processEvents()
            assert time.time() < end, what
            time.sleep(0.02)

    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup, win.confirm_unsaved = False, False
        ds = win.dataset
        ds.add_folders([str(data_dir), str(gone)])
        files = batch.motion_files([str(data_dir)])
        batch.Batch(ds.options()).run(files[:2])  # two of the three computed: in the cache
        ds.find.setText("walk")
        ds.qc.setCurrentIndex(ds.qc.findData("PASS"))
        keys = [k for k, _t, _f in batch.COLUMNS]
        ds.table.sortByColumn(keys.index("duration_s"), Qt.DescendingOrder)
        path = str(tmp_path / "work.retlens")
        assert win.save_session(path, interactive=False)
        saved = json.loads(open(path, encoding="utf-8").read())["dataset"]
        assert [f["rel"] for f in saved["folders"]] == ["shoot", "gone"] and saved["sort"] == "duration_s"
        assert saved["descending"] and saved["find"] == "walk" and saved["qc"] == "PASS" and saved["physics"] is False
        assert not win._session_dirty()
        ds.physics.setChecked(True)  # an option of the tab is a change of the session
        assert win._session_dirty()
        ds.physics.setChecked(False)

        ds._clear()
        ds.find.setText("")
        assert win._session_dirty()  # 비우기 changed the session
        shutil.rmtree(gone)
        assert win.open_session(path, mode="replace", interactive=False)[0] == 409  # asks first
        assert win.open_session(path, mode="replace", interactive=False, discard=True) == (0, "")
        wait(lambda: win._restore is None and ds.model.rows, "the session opened and the rows came from the cache")
        assert ds.folders == [str(data_dir), str(gone)]  # the missing one kept: a save does not lose it
        assert any("데이터셋 폴더를 찾지 못했습니다" in n for n in win._last_restore["notes"])
        assert len(ds.model.rows) == 2 and ds._total == 3 and "계산해 둔 결과 2 / 3" in ds.summary.text()
        assert ds.find.text() == "walk" and ds.qc.currentData() == "PASS"
        head = ds.table.horizontalHeader()
        assert head.sortIndicatorSection() == keys.index("duration_s") and head.sortIndicatorOrder() == Qt.DescendingOrder
        assert not win._session_dirty()
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_cut_the_idle_end_and_save_as(tmp_path, monkeypatch):
    """Timeline 시간 잘라내기 then 다른 이름으로 저장: the cut drawn and in the menus, the file of the new name without it."""
    import viser

    from retlens.app import editor
    from retlens.app import scene as scmod
    from retlens.io.robot import load_robot_npz

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    out = tmp_path / "out"

    class Dlg:  # 다른 이름으로 저장 answered: this folder, this name, npz with labels
        seen = {}

        def __init__(self, parent, store, label, duration, kept, cuts, start, name, splits=(), hints=None):
            Dlg.seen.update(kept=kept, cuts=cuts, name=name, splits=splits)
            self.folder = type("F", (), {"path": lambda _s: str(out)})()
            self.formats = type("F", (), {"value": lambda _s: ("npz",)})()
            self.labels = type("L", (), {"isChecked": lambda _s: True})()

        def exec(self):
            return QDialog.Accepted

        def names(self):
            return ["walk_idle_cut"] if len(Dlg.seen["kept"]) == 1 else [f"leg{k}" for k in range(len(Dlg.seen["kept"]))]

    monkeypatch.setattr(editor.export_dialogs, "SaveMotionAsDialog", Dlg)
    monkeypatch.setattr(editor.export_dialogs, "report", lambda *a: pytest.fail("no folder window after 다른 이름으로 저장"))
    shown = []
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        monkeypatch.setattr(win, "show_in_folder", shown.append)
        win.show()
        APP.processEvents()
        assert win.a_save_as.shortcut().toString() == "Ctrl+Alt+S"
        it = sc.add(SAMPLE)
        win.select(it)
        APP.processEvents()
        dur = it.robot.duration
        sc.seek(it.offset + dur - 0.5)
        win.cut_playhead(it, to_end=True)
        APP.processEvents()
        assert sc.cut_spans(it) and abs(sum(b - a for a, b in sc.kept_spans(it)) - (dur - 0.5)) < 1.5 / it.robot.fps
        win.timeline.tracks.grab()  # drawn with the cut
        m = QMenu()
        win.motion_menu(m, it)
        sub = next(a.menu() for a in m.actions() if a.menu() is not None and a.text().startswith("시간 잘라내기"))
        assert "(1곳)" in next(a.text() for a in m.actions() if a.menu() is sub)
        assert any(a.text() == "잘라낸 시간 모두 취소" and a.isEnabled() for a in sub.actions())
        win.save_motion_as(it)
        assert Dlg.seen["cuts"] == sc.cut_spans(it) and Dlg.seen["name"].endswith("_trim")
        back = load_robot_npz(str(out / "walk_idle_cut.npz"))
        assert back.num_frames == len(range(*[round(x * it.robot.fps) for x in sc.kept_spans(it)[0]]))
        assert it.info["saved_as"] == os.path.abspath(str(out / "walk_idle_cut.npz"))
        m = QMenu()
        win.motion_menu(m, it)  # 파일 위치 열기: where it was saved, the original next to it
        acts = {a.text(): a for a in m.actions()}
        acts["파일 위치 열기 (다른 이름으로 저장한 곳)"].trigger()
        acts["원본 파일 위치 열기"].trigger()
        assert shown == [it.info["saved_as"], it.source]
        assert win.a_undo.text() == f"되돌리기: 재생 위치부터 끝까지 잘라내기 ({it.label})"
        win.label_undo()
        assert sc.cut_spans(it) == ()
        # Shift+drag a range in the middle (no labels needed), cut it; split at the playhead (K): three files
        tr, fps = win.timeline.tracks, it.robot.fps
        row = next(r for r in tr._rows() if r[0] is it)
        y = row[1] + tr.ROW_H // 2
        x = lambda t: int(round(tr._x(it.offset + t)))  # noqa: E731
        QTest.mousePress(tr, Qt.LeftButton, Qt.ShiftModifier, QPoint(x(0.6), y))
        QTest.mouseMove(tr, QPoint(x(0.9), y))
        QTest.mouseRelease(tr, Qt.LeftButton, Qt.ShiftModifier, QPoint(x(0.9), y))
        rng = win.time_range
        assert rng is not None and rng[0] is it and 0.5 < rng[1] < rng[2] < 1.0 and win.a_cut_seg.isEnabled()
        tr.grab()  # drawn with the range
        win.a_cut_seg.trigger()
        assert win.time_range is None and len(sc.cut_spans(it)) == 1 and sc.cut_spans(it)[0][0] == rng[1]
        sc.seek(it.offset + round(1.5 * fps) / fps)
        win.a_split_file.trigger()
        assert sc.split_points(it) == (round(round(1.5 * fps) / fps, 6),) and len(sc.parts(it)) == 3
        tr.grab()  # drawn with the split
        assert "파일 나누기" in tr._cut_tip(QPointF(tr._x(it.offset + 1.5), y))
        m = QMenu()
        win.motion_menu(m, it)
        sub = next(a.menu() for a in m.actions() if a.menu() is not None and a.text().startswith("시간 잘라내기"))
        assert any(a.text().startswith("나누기 모두 빼기") for a in sub.actions())
        out2 = tmp_path / "legs"
        out = out2
        win.save_motion_as(it)
        assert Dlg.seen["splits"] == sc.split_points(it) and len(Dlg.seen["kept"]) == 3
        assert sorted(p.name for p in out2.glob("*.npz")) == ["leg0.npz", "leg1.npz", "leg2.npz"]
        assert load_robot_npz(str(out2 / "leg1.npz")).num_frames == round(1.5 * fps) - round(rng[2] * fps)
        win.label_undo()
        assert sc.split_points(it) == () and sc.cut_spans(it)
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_ctrl_z_undoes_closing_a_motion(tmp_path, monkeypatch):
    """되돌리기 in the window: a closed motion comes back selected; Ctrl+Shift+Z is 다시 실행 too; the menu says what
    each would do."""
    import viser

    from retlens.app import editor
    from retlens.app import scene as scmod

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        APP.processEvents()
        a, b = sc.add(SAMPLE), sc.add(SAMPLE)
        APP.processEvents()
        win.select(b)
        win.inspector.offset.setValue(0.4)  # the inspector's box
        asked = []
        monkeypatch.setattr(editor.QMessageBox, "question", lambda *a: asked.append(a[2]) or editor.QMessageBox.Yes)
        win.remove(b)
        assert asked and "제거할까요" in asked[0]
        APP.processEvents()
        assert win.selected is None and win.a_undo.text() == f"되돌리기: 모션 닫기 ({b.label})" and win.a_undo.isEnabled()
        win.a_undo.trigger()
        APP.processEvents()
        assert sc.items == [a, b] and win.selected is b and b.offset == 0.4
        assert win.a_redo.text() == f"다시 실행: 모션 닫기 ({b.label})"
        assert "Ctrl+Shift+Z" in [k.toString() for k in win.a_redo.shortcuts()]
        win.a_undo.trigger()  # the offset typed in the box
        APP.processEvents()
        assert b.offset == 0.0 and win.inspector.offset.value() == 0.0
        win.a_redo.trigger()
        win.a_redo.trigger()
        APP.processEvents()
        assert sc.items == [a] and win.a_redo.text() == "다시 실행" and not win.a_redo.isEnabled()
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_drag_a_bar_end_to_trim_and_save_all(tmp_path, monkeypatch):
    """트리밍: a motion bar's end dragged in on the timeline cuts that much (an undo step); 모두 다른 이름으로 저장
    writes every motion without its cut time into one folder, the same file opened twice under two names, and
    파일 위치 열기 then opens each one's file."""
    import viser

    from retlens.app import editor
    from retlens.app import scene as scmod
    from retlens.io.robot import load_robot_npz

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    out = tmp_path / "all"
    seen = {}

    class Dlg:  # 모두 다른 이름으로 저장 answered as it comes: this folder, npz with labels
        def __init__(self, parent, store, rows, start, title=""):
            seen["rows"] = rows
            self.folder = type("F", (), {"path": lambda _s: str(out)})()
            self.formats = type("F", (), {"value": lambda _s: ("npz",)})()
            self.labels = type("L", (), {"isChecked": lambda _s: True})()

        def exec(self):
            return QDialog.Accepted

        def files(self):
            return [editor.export_dialogs.part_names(r[1], r[2]) for r in seen["rows"]]

    monkeypatch.setattr(editor.export_dialogs, "SaveAllAsDialog", Dlg)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        APP.processEvents()
        a, b = sc.add(SAMPLE), sc.add(SAMPLE)
        APP.processEvents()
        tr, fps, dur = win.timeline.tracks, a.robot.fps, a.robot.duration
        row = next(r for r in tr._rows() if r[0] is a)
        y = row[1] + tr.ROW_H // 2
        x_end = int(round(tr._x(a.offset + dur)))
        assert tr.trim_edge_at(QPointF(x_end, y)) == (a, "end")
        assert tr.trim_edge_at(QPointF(int(round(tr._x(a.offset))) + 1, y)) == (a, "start")
        target = int(round(tr._x(a.offset + dur - 0.5)))
        QTest.mousePress(tr, Qt.LeftButton, Qt.NoModifier, QPoint(x_end, y))
        QTest.mouseMove(tr, QPoint(x_end - 20, y))
        QTest.mouseMove(tr, QPoint(target, y))
        assert tr._trim is not None and tr._trim["cuts"] and sc.cut_spans(a) == ()  # only shown while dragged
        tr.grab()  # drawn with the preview
        QTest.mouseRelease(tr, Qt.LeftButton, Qt.NoModifier, QPoint(target, y))
        (s0, e0), = sc.cut_spans(a)
        assert abs(s0 - (dur - 0.5)) < 2.0 / fps and e0 == round(dur, 6) and win.selected is a
        assert win.a_undo.text() == f"되돌리기: 끝 트리밍 ({a.label})"
        win.a_save_all_as.trigger()  # the menu (its checked=False is no list of motions)
        for _ in range(600):
            APP.processEvents()
            if not win._saving_all:
                break
            QTest.qWait(20)
        assert not win._saving_all
        (la, na, nfa, kept_a, _), (lb, nb, _, _, _) = seen["rows"]
        assert (la, lb) == (a.label, b.label) and na.endswith("_trim") and nb != na and nfa == 1
        assert sorted(p.name for p in out.glob("*.npz")) == sorted([na + ".npz", nb + ".npz"])
        assert load_robot_npz(str(out / f"{na}.npz")).num_frames == round(s0 * fps)
        assert load_robot_npz(str(out / f"{nb}.npz")).num_frames == b.robot.num_frames
        assert a.info["saved_as"] == os.path.abspath(str(out / f"{na}.npz"))
        assert b.info["saved_as"] == os.path.abspath(str(out / f"{nb}.npz"))
        m = QMenu()
        win.motion_menu(m, a)
        assert win.a_save_all_as in m.actions()
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_the_save_all_dialog_names(tmp_path, monkeypatch):
    """모두 다른 이름으로 저장's table: default names made apart, parts named <name>_01.., a motion with nothing kept
    left out; names that would make the same file are refused."""
    from retlens.app import export_dialogs as ed

    assert ed.unique_names(["walk", "Walk", "run", "walk"]) == ["walk", "Walk_2", "run", "walk_3"]
    warned = []
    monkeypatch.setattr(ed.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    rows = [("a", "walk_trim", 1, 2.0, 3.0), ("b", "walk", 2, 2.5, 3.0), ("c", "idle", 0, 0.0, 1.0)]
    dlg = ed.SaveAllAsDialog(None, store, rows, str(tmp_path / "out"))
    assert dlg.files() == [["walk_trim"], ["walk_01", "walk_02"], []]
    assert not dlg.table.item(2, 3).flags() & Qt.ItemIsEditable
    dlg.table.item(1, 3).setText("walk_trim")  # two parts: walk_trim_01, _02, apart from a's walk_trim
    dlg.accept()
    assert not warned and dlg.result() == QDialog.Accepted
    dlg2 = ed.SaveAllAsDialog(None, store, rows[:2], str(tmp_path / "out"))
    dlg2.table.item(0, 3).setText("x_01")
    dlg2.table.item(1, 3).setText("x")  # x_01, x_02: x_01 twice
    dlg2.accept()
    assert warned and "x_01" in warned[0] and dlg2.result() != QDialog.Accepted


def test_save_as_writes_the_human_motion_too(tmp_path, monkeypatch):
    """다른 이름으로 저장 with 사람 모션: a BVH split by its label track (라벨 구간마다 파일 나누기) gives one robot npz
    and one BVH per segment under the label names, the BVH frames those of the source, one json for both; the 형식
    box is there and remembered; a robot motion has no person to save."""
    import numpy as np
    import viser

    from retlens.app import editor, export_dialogs
    from retlens.app import scene as scmod
    from retlens.io.bvh import load_bvh
    from retlens.synthetic import walking_bvh_text

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    row = export_dialogs.FormatRow(store, human=True)
    assert export_dialogs.HUMAN_FORMAT not in row.value()  # off until asked for
    row.boxes[export_dialogs.HUMAN_FORMAT].setChecked(True)
    row.save(store)
    assert export_dialogs.HUMAN_FORMAT in export_dialogs.FormatRow(store, human=True).value()
    assert export_dialogs.HUMAN_FORMAT not in export_dialogs.FormatRow(store).value()  # not offered elsewhere
    src = tmp_path / "take" / "walk_demo.bvh"
    src.parent.mkdir()
    src.write_text(walking_bvh_text(seconds=3.0, fps=60.0), encoding="utf-8")
    (tmp_path / "take" / "walk_demo.labels.csv").write_text(
        "label,start_s,end_s,track\ngo,0.5,1.5,unit\ngo,1.5,2.5,unit\n", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        APP.processEvents()
        it = sc.add(str(src))
        robot_only = sc.add(SAMPLE)
        APP.processEvents()
        assert it.labels is not None and win._human_save_problem(robot_only, ("npz", "human"))
        assert win._human_save_problem(it, ("npz", "human")) is None and win._human_save_problem(robot_only, ("npz",)) is None
        m = QMenu()
        win.motion_menu(m, it)
        sub = next(a.menu() for a in m.actions() if a.menu() is not None and a.text().startswith("시간 잘라내기"))
        by_track = next(a.menu() for a in sub.actions() if a.menu() is not None and a.text() == "라벨 구간마다 파일 나누기")
        next(a for a in by_track.actions() if a.text().startswith("unit")).trigger()
        kept = sc.parts(it)
        assert kept == [(0.5, 1.5), (1.5, 2.5)] and win._part_label_names(it, kept) == ["go_01", "go_02"]
        out = str(tmp_path / "out")
        names = ["go_01", "go_02"]
        assert sorted(os.path.basename(p) for p in win._human_files(it, out, names, ("npz", "human"), True)) == \
            ["go_01.bvh", "go_01.json", "go_01.labels.csv", "go_02.bvh", "go_02.json", "go_02.labels.csv"]
        res = win._write_saved_as(it, out, names, ("npz", "human"), True)
        full = load_bvh(str(src))
        for p, t0 in zip(res["pieces"], (0.5, 1.5)):
            assert [os.path.basename(f) for f in p["files"]] == [p["name"] + ".npz", p["name"] + ".bvh"]
            assert os.path.isfile(p["info"]) and os.path.isfile(p["labels"])
            m = load_bvh(os.path.join(out, p["name"] + ".bvh"))
            i0 = round(t0 * full.fps)
            assert m.num_frames == 60 and np.allclose(m.positions, full.positions[i0:i0 + 60])
            j = json.load(open(os.path.join(out, p["name"] + ".json"), encoding="utf-8"))
            assert j["human"]["file"] == p["name"] + ".bvh" and j["human"]["source_frames"] == [i0, i0 + 60]
            assert j["source_start_s"] == t0  # the robot's own entries kept
        assert res["human"]["format"] == "bvh"
        win.label_undo()  # the split by track is one step
        assert sc.parts(it) == [(0.0, it.robot.duration)]
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_save_as_writes_the_physics_values(tmp_path, monkeypatch):
    """다른 이름으로 저장 with 물리 값: the window's MuJoCo result cut to the same parts as <name>_sim.npz + .json beside
    the robot files (alone: with their labels), the box off until asked for; a physics result has nothing to add."""
    import viser

    from retlens.app import editor, export_dialogs
    from retlens.app import scene as scmod

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_sim_export import _result

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    assert export_dialogs.PHYS_FORMAT not in export_dialogs.FormatRow(store, physics=True).value()
    assert export_dialogs.PHYS_FORMAT in export_dialogs.FormatRow(store, physics=True).boxes
    assert export_dialogs.save_as_files("o", ["a"], (export_dialogs.PHYS_FORMAT,), True) == []  # no robot file
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        it = sc.add(SAMPLE)
        APP.processEvents()
        dur = it.robot.duration
        asked = []
        sim = _result(tmp_path / "cache" / "walk_sim.npz", seconds=dur + 1.0 / it.robot.fps, bad=[(0.2, 0.4)])
        monkeypatch.setattr(sc.policy, "result", lambda m, c, info=None, timeout=None: asked.append((m, c)) or sim)
        monkeypatch.setattr(sc.policy, "problem", lambda c: "")
        monkeypatch.setattr(sc, "robot_physics_problem", lambda mode: "")
        assert win._phys_save_problem(it, ("npz", "physics")) is None and win._phys_save_problem(it, ("npz",)) is None
        sc.set_balance("isaac")
        assert "MuJoCo" in win._phys_save_problem(it, ("npz", "physics"))
        sc.set_balance("harness")
        it.labels = motion_labels.MotionLabels(path="", segments=[motion_labels.Segment("go", 0.0, 1.0, "unit")])
        assert sc.split_file(it, 1.0)
        out = str(tmp_path / "out")
        names = ["walk_01", "walk_02"]
        assert [os.path.basename(p) for p in win._phys_files(it, out, names, ("npz", "physics"), True)] == \
            ["walk_01_sim.npz", "walk_01_sim.json", "walk_02_sim.npz", "walk_02_sim.json"]
        res = win._write_saved_as(it, out, names, ("npz", "physics"), True)
        assert asked and asked[0][1] == "harness" and asked[0][0] is it.robot
        assert [[os.path.basename(f) for f in p["files"]] for p in res["pieces"]] == \
            [["walk_01.npz", "walk_01_sim.npz"], ["walk_02.npz", "walk_02_sim.npz"]]
        j = json.load(open(os.path.join(out, "walk_02_sim.json"), encoding="utf-8"))
        assert j["motion_start_s"] == 1.0 and j["motion_source"] == os.path.abspath(it.source)
        assert j["source_sha256"] and j["controller"] == "harness"
        assert res["physics"]["pieces"][0]["unreal_s"] == 0.2 and 0 < res["physics"]["realistic_pct"] < 100
        assert not os.path.exists(os.path.join(out, "walk_01_sim.labels.csv"))  # the robot file's labels serve
        alone = str(tmp_path / "alone")
        res = win._write_saved_as(it, alone, names, ("physics",), True)
        assert [os.path.basename(f) for p in res["pieces"] for f in p["files"]] == ["walk_01_sim.npz", "walk_02_sim.npz"]
        assert os.path.isfile(os.path.join(alone, "walk_01_sim.labels.csv"))
        assert it.info["saved_as"] == os.path.join(alone, "walk_01_sim.npz")
        opened = sc.add(os.path.join(out, "walk_01_sim.npz"))
        APP.processEvents()
        assert opened.metrics.get("phys_realistic_pct") is not None
        assert opened.metrics["_problems"].get("unreal") == [(0.2, 0.4)]
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_select_several_delete_and_reorder(tmp_path, monkeypatch):
    """Ctrl+click several motions (timeline names, the 계층 list follows); Delete asks first and closes them all as
    one 되돌리기 step; a name dragged down the timeline moves the motion there (the 3D view's lanes follow)."""
    import viser

    from retlens.app import editor
    from retlens.app import scene as scmod

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        APP.processEvents()
        a, b, c = sc.add(SAMPLE), sc.add(SAMPLE), sc.add(SAMPLE)
        APP.processEvents()
        tr = win.timeline.tracks
        name_y = lambda it: next(r[1] for r in tr._rows() if r[0] is it) + tr.ROW_H // 2  # noqa: E731
        QTest.mouseClick(tr, Qt.LeftButton, Qt.NoModifier, QPoint(20, name_y(a)))
        QTest.mouseClick(tr, Qt.LeftButton, Qt.ControlModifier, QPoint(20, name_y(c)))
        assert win.selected is c and win.selected_items() == [a, c]
        hier = {win.item_by_id(win.hierarchy.topLevelItem(i).data(0, Qt.UserRole))
                for i in range(win.hierarchy.topLevelItemCount()) if win.hierarchy.topLevelItem(i).isSelected()}
        assert hier == {a, c} and win.a_remove.text() == "선택한 모션 2개 제거"
        QTest.mouseClick(tr, Qt.LeftButton, Qt.ControlModifier, QPoint(20, name_y(c)))  # Ctrl+click again: out
        assert win.selected_items() == [a] and win.selected is a
        QTest.mouseClick(tr, Qt.LeftButton, Qt.ControlModifier, QPoint(20, name_y(b)))
        assert win.selected_items() == [a, b]
        m = QMenu()
        win.motion_menu(m, a)
        assert any(x.text() == "선택한 모션 2개 제거" for x in m.actions())
        asked = []
        answer = [editor.QMessageBox.No]
        monkeypatch.setattr(editor.QMessageBox, "question", lambda *x: asked.append(x[2]) or answer[0])
        win.a_remove.trigger()  # Delete: asked first; No keeps them
        assert asked and "모션 2개를 제거할까요" in asked[0] and sc.items == [a, b, c]
        answer[0] = editor.QMessageBox.Yes
        win.a_remove.trigger()
        APP.processEvents()
        assert sc.items == [c] and win.selected is None and win.selected_items() == []
        win.label_undo()  # both back, one step
        APP.processEvents()
        assert sc.items == [a, b, c]
        # drag a's name below c: a goes last; the 3D view's lanes follow the list
        QTest.mousePress(tr, Qt.LeftButton, Qt.NoModifier, QPoint(20, name_y(a)))
        QTest.mouseMove(tr, QPoint(20, name_y(a) + 10))
        last = next(r for r in tr._rows() if r[0] is c)
        QTest.mouseMove(tr, QPoint(20, last[1] + last[2] - 2))
        assert tr._move["to"] == 2
        tr.grab()  # drawn with the drop line
        QTest.mouseRelease(tr, Qt.LeftButton, Qt.NoModifier, QPoint(20, last[1] + last[2] - 2))
        APP.processEvents()
        assert sc.items == [b, c, a] and [it.handles["index"] for it in sc.items] == [0, 1, 2]
        assert [win.item_by_id(win.hierarchy.topLevelItem(i).data(0, Qt.UserRole))
                for i in range(win.hierarchy.topLevelItemCount())] == [b, c, a]
        assert win.a_undo.text() == f"되돌리기: 순서 바꾸기 ({a.label})"
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_ranges_selected_saves_dataset_rows_and_documents(tmp_path, monkeypatch):
    """Shift+click a range of names (Ctrl+Shift: added); Ctrl+Alt+S with several selected saves those; a save
    writes the cuts it was given, not ones made since, and never over another open motion's file; the 데이터셋
    table opens and copies the picked rows; a built RetLens opens its documents from a copy in the user folder."""
    import viser

    from retlens.app import editor
    from retlens.app import scene as scmod

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        APP.processEvents()
        items = [sc.add(SAMPLE) for _ in range(4)]
        APP.processEvents()
        tr = win.timeline.tracks
        name_y = lambda it: next(r[1] for r in tr._rows() if r[0] is it) + tr.ROW_H // 2  # noqa: E731
        QTest.mouseClick(tr, Qt.LeftButton, Qt.NoModifier, QPoint(20, name_y(items[1])))
        QTest.mouseClick(tr, Qt.LeftButton, Qt.ShiftModifier, QPoint(20, name_y(items[3])))
        assert win.selected is items[1] and win.selected_items() == items[1:]
        QTest.mouseClick(tr, Qt.LeftButton, Qt.NoModifier, QPoint(20, name_y(items[3])))
        QTest.mouseClick(tr, Qt.LeftButton, Qt.ShiftModifier, QPoint(20, name_y(items[2])))
        assert win.selected_items() == items[2:]
        QTest.mouseClick(tr, Qt.LeftButton, Qt.ControlModifier | Qt.ShiftModifier, QPoint(20, name_y(items[0])))
        assert win.selected_items() == items  # added: 0..3 (from the main one, 3)
        win.select(items[0], many=items[:2])
        asked = []
        monkeypatch.setattr(win, "save_all_as", lambda its=None: asked.append(its))
        win.a_save_as.trigger()  # Ctrl+Alt+S with two selected: those two
        assert asked == [items[:2]] and win.a_save_as.text() == "선택한 모션 2개 다른 이름으로 저장..."
        # what a save writes: the cuts it was given (the dialog's), not the ones made since
        a = items[0]
        trim = ((round(round((a.robot.duration - 0.5) * a.robot.fps) / a.robot.fps, 6), round(a.robot.duration, 6)),), ()
        sc.cut_time(a, 0.0, 0.4)
        res = win._write_saved_as(a, str(tmp_path / "out"), ["a_saved"], ("npz",), False, trim, None)
        (piece,) = res["pieces"]
        assert piece["start_s"] == 0.0 and piece["frames"] == round(trim[0][0][0] * a.robot.fps)
        assert sc.trim_saved[a] == trim and sc.trim_unsaved(a)  # the cut made since is not saved
        assert win._owner_of([items[1].source]) is items[0]  # every open motion's own file (the same file here)
        # the 데이터셋 table: Enter opens the picked rows, Ctrl+C copies them for Excel
        ds = win.dataset
        rows = [{"file": SAMPLE, "name": f"r{k}", "folder": "f", "qc": "PASS", "retarget_score": 90 - k} for k in range(3)]
        ds.model.set_rows(rows)
        APP.processEvents()
        from PySide6.QtCore import QItemSelectionModel
        for r in (0, 2):  # as Ctrl+click picks them
            ds.table.selectionModel().select(ds.proxy.index(r, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
        assert [r["name"] for r in ds.selected_rows()] == ["r0", "r2"]
        opened = []
        monkeypatch.setattr(win, "add_paths", lambda paths: opened.append(list(paths)))
        ds.open_selected()
        assert opened == [[SAMPLE, SAMPLE]]
        ds.copy_selected()
        lines = QApplication.clipboard().text().splitlines()
        assert lines[0].split("\t")[0] == "모션" and [ln.split("\t")[0] for ln in lines[1:]] == ["r0", "r2"]
        # documents: a built RetLens opens a copy in the user folder
        docs = tmp_path / "prog" / "docs"
        (docs / "images").mkdir(parents=True)
        (docs / "manual.md").write_text("# m", encoding="utf-8")
        (docs / "images" / "a.png").write_bytes(b"x")
        monkeypatch.setattr(editor.app_paths, "doc", lambda *p: str(tmp_path / "prog" / os.path.join(*p)))
        monkeypatch.setattr(editor.app_paths, "user_dir", lambda: str(user))
        monkeypatch.setattr(editor.sys, "frozen", True, raising=False)
        shown = []
        monkeypatch.setattr(win, "open_path", shown.append)
        win.open_doc("manual.md")
        from retlens import __version__
        assert shown == [str(user / "docs" / __version__ / "manual.md")] and (user / "docs" / __version__ / "images" / "a.png").is_file()
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_settings_dialog_picks_the_rule_file(tmp_path, monkeypatch):
    """환경 설정 has the 자동 라벨 rule file (the setting 인스펙터 > 라벨 > 규칙 파일... picks): checked as it is
    typed, saved with 저장, empty = none. Isaac Sim shows only with 개발용 on."""
    import viser

    from retlens import settings
    from retlens.app import editor
    from retlens.app import scene as scmod

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")  # no local API here
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.delenv("RETLENS_LABEL_RULES", raising=False)
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    settings.load(reload=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = dlg = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        APP.processEvents()  # the window's start-up check runs while it is there
        dlg = editor.SettingsDialog(win)
        field, status = dlg.edits["label_rules"], dlg.status["label_rules"]
        assert field.text() == "" and status.text() == "" and "모션 라벨러" in field.placeholderText()  # the default
        field.setText(str(tmp_path / "gone.yaml"))
        dlg.refresh()
        assert "파일이 없습니다" in status.text()
        rules = tmp_path / "mine.rules.yaml"
        rules.write_text("name: t\ntracks:\n  - track: 동작\n    rules:\n      - {label: 서기}\n", encoding="utf-8")
        field.setText(f'"{rules}"')  # pasted with quotes, as Explorer's 경로 복사 gives it
        dlg.refresh()
        assert "없습니다" not in status.text() and "쓸 수 없는" not in status.text()
        dlg.accept()
        assert settings.load(reload=True).label_rules == str(rules)
        dlg = editor.SettingsDialog(win)  # what was picked in the inspector shows here
        assert dlg.edits["label_rules"].text() == str(rules)
        dlg.edits["label_rules"].setText("")
        dlg.accept()
        assert settings.load(reload=True).label_rules == ""
        # Isaac Sim is a developer option: its rows, its 균형 제어 entry and its recording show only when it is on
        dlg = editor.SettingsDialog(win)
        assert dlg.row_widgets["isaac"][1].isHidden() and dlg.row_widgets["robot_usd"][1].isHidden()
        assert not win.a_balance["isaac"].isVisible() and not win.a_video_isaac.isVisible()
        dlg.dev_isaac.setChecked(True)
        assert not dlg.row_widgets["isaac"][1].isHidden()
        dlg.accept()
        assert settings.load(reload=True).dev_isaac
        assert win.a_balance["isaac"].isVisible() and win.a_video_isaac.isVisible()
        sc.balance = "isaac"
        dlg = editor.SettingsDialog(win)
        dlg.dev_isaac.setChecked(False)
        dlg.accept()  # turned off: no Isaac mode left on
        assert sc.balance == "harness" and not win.a_balance["isaac"].isVisible()
    finally:
        for w in (dlg, win):
            if w is not None:
                w.hide()
                w.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        APP.processEvents()
        sc.runner.shutdown()
        server.stop()
        settings.load(reload=True)


def test_compare_tab_correction_effect(tmp_path, monkeypatch):
    """비교 > 보정 효과: only human motions in its list; a run in the background fills the headline (무결함 프레임
    before → after), the table above (a motion a row: its 추천, before → after, what is left, 보조 힘) and below it
    the chosen motion's settings (★ 추천 first, then the most 무결함 프레임; (지금), (제외)); headers say which way is
    better; 이 보정으로 바꾸기 puts the chosen row's corrections (its swing height) on the motion, 모두 추천으로
    바꾸기 each motion's own; motions measured one by one add up, a closed one leaves."""
    import time

    import viser
    from PySide6.QtWidgets import QApplication as _App

    from retlens import correction_effect as ce
    from retlens.app import editor
    from retlens.app import scene as scmod
    from retlens.synthetic import walking_bvh_text

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None
    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup = False
        win.show()
        bvh = tmp_path / "walk.bvh"
        bvh.write_text(walking_bvh_text(seconds=2.0))
        human, _robot = sc.add(str(bvh)), sc.add(SAMPLE)
        p = win.correction_panel
        assert [win.compare_tabs.tabText(i) for i in range(win.compare_tabs.count())] == ["겹쳐 비교", "보정 효과"]
        p.refresh()
        assert [p.which.itemText(i) for i in range(p.which.count())] == [human.label]  # the robot motion is not
        asked = []

        def result(labels, controllers):
            from retlens import data_quality as dq

            def q(good, sink=0.0):
                return {dq.GOOD: good, **{k: 0.0 for k in dq.KEYS.values()}, dq.KEYS["penetration"]: sink}

            rows, picks = [], {}
            for label in labels:
                mine = [{"motion": label, "setting": "none", "frames": 60, **q(60.0, 12.0), "reach_pct": 80.0,
                         "corrections": [False, 0.0, False, False], "text": "보정 없음"},
                        {"motion": label, "setting": "swing", "frames": 60, **q(70.0),
                         "corrections": [False, 1.0, False, False], "text": "스윙 발 1 cm"},
                        {"motion": label, "setting": "optimize", "frames": 60, **q(75.0), "reach_pct": 60.0,
                         "corrections": [False, 0.0, False, True], "text": "품질 최적화"}]
                for r in mine[1:]:
                    r["excluded"] = ce.excluded_why(r, mine[0])
                picked = picks[label] = ce.pick(mine)
                for r in mine:
                    r["picked"] = r["setting"] == picked["setting"]
                if controllers:
                    mine[0].update(harness_pct=30.0, harness_falls=1, harness_fall_notes=["1.0초: 발끝 걸림"])
                    mine[1].update(harness_pct=10.0, harness_falls=0, harness_fall_notes=[])
                rows += mine + [dict(mine[1], setting=ce.PICK, picked_setting="swing")]
            summary, keys = ce.summarize(rows), ce.physics_keys(controllers)
            return {"rows": rows, "summary": summary, "keys": keys, "picks": picks,
                    "sentences": ce.explain(rows, picks, summary, keys), "controllers": controllers,
                    "settings": ["none", "swing", "optimize"], "unavailable": {}, "skipped": [], "cancelled": False}

        def run(items, controllers=None, progress=None, cancel=None):
            asked.append(([it.label for it in items], controllers))
            progress(0, 2, "walk")
            return result([it.label for it in items], controllers)

        def wait():
            end = time.time() + 20
            while p._running and time.time() < end:
                _App.processEvents()
                time.sleep(0.01)

        monkeypatch.setattr(sc, "correction_effect", run)
        p.physics.setChecked(True)
        phys = p.physics.isEnabled()  # 부가 physics: only where MuJoCo can run
        win.recommend_retarget(human)  # the motion panel's 추천 보정 찾기: this tab, this motion
        assert win.compare_tabs.currentWidget() is p
        wait()
        assert asked == [([human.label], ["harness"] if phys else [])] and not p._running
        # above: a motion a row, its 추천 with its swing height, 무결함 프레임 before → after, what is left
        heads = [p.motions.horizontalHeaderItem(c).text() for c in range(p.motions.columnCount())]
        assert heads == ["모션", "추천 보정", "무결함 프레임 ↑", "남은 문제 ↓"]  # 보조 힘 only on the right
        assert p.motions.rowCount() == 1 and p.motions.item(0, 0).text() == human.label
        assert p.motions.item(0, 1).text() == "스윙 발 1 cm" and p.motions.item(0, 2).text() == "60% → 70%"
        assert p.motions.item(0, 3).text() == "없음"
        assert p.headline.text() == "무결함 프레임 60% → 70%"
        # below: that motion's settings, ★ 추천 first, then the most 무결함 프레임
        assert p.title.text() == f"{human.label}의 보정별 결과"
        names = [p.table.item(r, 0).data(Qt.UserRole) for r in range(p.table.rowCount())]
        assert names == ["swing", "optimize", "none"]
        heads = [p.table.horizontalHeaderItem(c).text() for c in range(p.table.columnCount())]
        assert heads == ["보정", "무결함 프레임 ↑"] + (["보조 힘 ↓"] if phys else []) + ["고친 문제", "생긴 문제"]
        assert p.table.item(0, 0).text() == "★ 스윙 발 1 cm" and p.table.item(1, 0).text().endswith("품질 최적화  (제외)")
        assert p.table.item(2, 0).text().endswith("보정 없음  (지금)")
        assert p.split.orientation() == Qt.Horizontal  # side by side: the tab needs half the height
        win.resize(1600, 960)
        dock = win.docks["compare"]
        win.resizeDocks([dock], [700], Qt.Vertical)  # stretched over the 3D view, then 추천 보정 찾기 sizes it
        _App.processEvents()
        assert win.centralWidget().height() < 960 * p.FIT_KEEP
        p._fit()
        _App.processEvents()
        assert win.centralWidget().height() >= 960 * p.FIT_KEEP - 8 and dock.height() >= dock.minimumSizeHint().height()
        assert "물체 닿음 재현 80% → 60%" in p.table.item(1, 0).toolTip()
        cell = p.table.item(0, 1)
        assert cell.text() == "70% (+10)" and cell.foreground().color().green() > cell.foreground().color().red()
        assert p.table.item(0, 3 if phys else 2).text() == "바닥 뚫림 12% → 0%"
        if phys:  # 보조 힘 of 보정 없음 and 추천: fewer falls green, when and why in the tooltip; for reference only
            cell = p.table.item(0, 2)
            assert cell.text() == "체중 10%" and cell.foreground().color() == QColor(90, 190, 110)
            assert cell.toolTip() == "보정 없음: 1.0초: 발끝 걸림\n이 보정: 넘어지지 않음"
            assert p.table.item(2, 2).text() == "체중 30% · 넘어짐 1" and p.table.item(2, 2).toolTip() == "1.0초: 발끝 걸림"
            assert p.note.isVisibleTo(p) and p.note.text().endswith(p.PHYS_NOTE)
        assert names[p.table.selectionModel().selectedRows()[0].row()] == "swing"  # the pick, chosen
        assert p.apply.isEnabled() and p.apply.text() == "이 보정으로 바꾸기" and p.preview.isEnabled()
        assert p.apply_all.isEnabled() and p.apply_all.text() == "모두 추천으로 바꾸기 (1개)"
        p.table.selectRow(2)
        assert not p.apply.isEnabled() and not p.preview.isEnabled()  # the motion is 보정 없음 already
        p.table.selectRow(1)
        assert p.apply.isEnabled()
        opened, real_add = [], sc.add
        monkeypatch.setattr(sc, "add", lambda path, retarget=None: opened.append((path, retarget)) or human)
        monkeypatch.setattr(win, "start_compare", lambda **kw: opened.append(kw))
        p.preview.click()  # 겹쳐 보기: the setting opened next to the motion, overlay on
        end = time.time() + 20
        while len(opened) < 2 and time.time() < end:
            _App.processEvents()
            time.sleep(0.01)
        assert opened[0] == (human.source, {"smooth_hz": human.retarget["smooth_hz"], "foot_flat": False,
                                            "swing_clearance_cm": 0.0, "self_collision": False, "optimize": True})
        assert opened[1] == {"ref": human, "item": human}
        p.table.selectRow(0)
        got = []
        monkeypatch.setattr(win, "retarget_item", lambda item, *c: got.append((item, *c)))
        p.apply.click()
        assert got == [(human, False, 1.0, False, False)]

        monkeypatch.setattr(sc, "add", real_add)
        bvh2 = tmp_path / "run.bvh"
        bvh2.write_text(walking_bvh_text(seconds=1.5))
        other = sc.add(str(bvh2))
        p.refresh()
        p._show(result([other.label], []), [other])  # measured on its own: added to the first, not instead
        assert [p.motions.item(r, 0).text() for r in range(p.motions.rowCount())] == [human.label, other.label]
        assert p.motions.columnCount() == 4 and not p.note.text().endswith(p.PHYS_NOTE)  # no 보조 힘 measured
        assert p._motion() == other.label and p.title.text() == f"{other.label}의 보정별 결과"
        assert p.headline.text() == "무결함 프레임 60% → 70% (모션 2개)"
        assert p.apply_all.text() == "모두 추천으로 바꾸기 (2개)"
        got = []
        monkeypatch.setattr(win, "retarget_item", lambda item, *c: got.append((item, *c)))
        p.apply_all.click()
        assert got == [(human, False, 1.0, False, False), (other, False, 1.0, False, False)]
        sc.remove(other)
        p.refresh()  # a motion closed leaves the table
        assert p.motions.rowCount() == 1 and p.headline.text().startswith("무결함 프레임 60% → 70%")
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()


def test_trimming_the_dataset_one_motion_after_another(tmp_path, monkeypatch):
    """데이터셋 탭의 트리밍: the first motion without a record opens with its long still ends cut (a second kept), Q / W
    move an end to the playhead, PgDn records it in the folder's table and opens the next one (the first closed),
    the 트리밍 column shows the records, and turning it off records the one it is on and leaves it open."""
    import time

    import viser

    from retlens import batch, trims
    from retlens.app import editor, export_dialogs
    from retlens.app import scene as scmod
    from retlens.io.bvh import load_bvh
    from retlens.synthetic import walking_bvh_text

    user = tmp_path / "user"
    user.mkdir()
    (user / "settings.json").write_text(json.dumps({"api_enabled": False}), encoding="utf-8")
    monkeypatch.setenv("RETLENS_USER_DIR", str(user))
    monkeypatch.setattr(editor, "app_settings", lambda: QSettings(str(tmp_path / "layout.ini"), QSettings.IniFormat))
    shoot = tmp_path / "shoot"
    for name in ("a_walk", "b_walk"):
        (shoot / "actor_a").mkdir(parents=True, exist_ok=True)
        (shoot / "actor_a" / f"{name}.bvh").write_text(walking_bvh_text(seconds=3.0, fps=30.0, stand_s=(3.0, 2.0)))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    sc = scmod.MotionScene(server, scmod.load_robot_urdf(DEFAULT_URDF, 0.02, log=lambda *_: None),
                           scmod.SceneOptions(video_dir=str(tmp_path / "videos")), log=lambda *_: None)
    win = None

    def wait(cond, what):
        end = time.time() + 120
        while not cond():
            APP.processEvents()
            assert time.time() < end, what
            time.sleep(0.02)

    try:
        win = editor.EditorWindow(sc, f"http://127.0.0.1:{port}")
        win.auto_setup, win.confirm_unsaved = False, False
        ds = win.dataset
        ds.add_folders([str(shoot)])
        rows = batch.Batch(ds.options()).run(batch.motion_files([str(shoot)]))
        ds.model.set_rows(rows)
        assert not win.a_trim_next.isEnabled()
        ds.trim_btn.setChecked(True)
        assert win.a_trim_next.isEnabled() and ds.trim_bar.isVisibleTo(ds)
        wait(lambda: ds.trim_item() is not None, "the first motion opened for 트리밍")
        a = ds.trim_item()
        assert os.path.basename(a.source) == "a_walk.bvh"
        lo, hi = sc.kept_bounds(a)
        assert abs(lo - 2.0) < 0.3 and abs(hi - 7.0) < 0.3, (lo, hi)  # 3 s still, 3 s walk, 2 s still: 1 s kept
        assert abs(sc.t - (a.offset + lo)) < 0.05 and "남길 구간" in ds.trim_info.text()
        sc.seek(a.offset + 2.5)
        win.trim_here("start")
        assert abs(sc.kept_bounds(a)[0] - 2.5) < 1e-6
        win.a_trim_next.trigger()  # PgDn
        table = os.path.join(str(shoot), trims.TABLE)
        rec = trims.read(table)[trims.key(a.source)]
        assert rec["file"] == "actor_a/a_walk.bvh" and rec["start_s"] == 2.5 and abs(rec["end_s"] - hi) < 1e-3
        assert rec["edited"] == "1" and a not in sc.items  # recorded, closed
        keys = [k for k, _t, _f in batch.COLUMNS]
        row = next(r for r in ds.model.rows if r["name"] == "a_walk")
        assert row["trim"] == trims.text(rec) and not ds.table.isColumnHidden(keys.index("trim"))
        wait(lambda: ds.trim_item() is not None, "the next motion opened")
        b = ds.trim_item()
        assert os.path.basename(b.source) == "b_walk.bvh" and sc.cut_spans(b)
        ds.trim_step(1)  # the last: recorded, it stays
        assert b in sc.items and trims.key(b.source) in trims.read(table)
        ds.trim_btn.setChecked(False)
        assert b in sc.items and not win.a_trim_next.isEnabled() and ds.trim_item() is None
        ds.trim_btn.setChecked(True)  # everything recorded: nothing opens
        assert ds._trim_file is None and "기록 2/2" in ds.trim_info.text()

        # 트리밍한 파일 저장: both motions' own files cut to the records, beside the folder; the originals as they were
        before = {p: open(p, "rb").read() for p in (a.source, b.source)}
        made, said = [], []

        def save_it(dlg):
            made.append(dlg)
            return QDialog.Accepted

        monkeypatch.setattr(export_dialogs.TrimExportDialog, "exec", save_it)
        monkeypatch.setattr(export_dialogs, "report", lambda *args, **kw: said.append(args))
        assert ds.trim_save.isEnabled()
        ds.trim_save.click()
        assert ds._running and not ds.trim_save.isEnabled()
        wait(lambda: said and not ds._running, "the trimmed files saved")
        out = str(tmp_path / "trimmed_export")
        assert made[0].folder.path() == out and said[0][1] == "트리밍한 파일 저장" and ds.trim_save.isEnabled()
        for it, r in ((a, rec), (b, trims.read(table)[trims.key(b.source)])):
            cut = load_bvh(os.path.join(out, "shoot", "actor_a", os.path.basename(it.source)))
            assert abs(cut.duration - (r["end_s"] - r["start_s"])) < 0.05
        assert not [f for _d, _s, fs in os.walk(out) for f in fs if f.endswith(".npz")]  # the person's files only
        assert before == {p: open(p, "rb").read() for p in before}
        # 데이터셋 내보내기 knows the records too
        monkeypatch.setattr(export_dialogs.DatasetExportDialog, "exec",
                            lambda dlg: (made.append(dlg), QDialog.Rejected)[1])
        ds.export()
        assert made[1].values()[1].trims == trims.ranges(trims.read(table)) and not ds._running
        # nothing recorded: said, no dialog
        os.remove(table)
        ds.export_trimmed()
        assert len(made) == 2 and not ds._running and not ds.trim_save.isEnabled()
    finally:
        if win is not None:
            win.hide()
            win.deleteLater()
            QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            APP.processEvents()
        sc.runner.shutdown()
        server.stop()
