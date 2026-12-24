"""RetLens (Retarget Lens), the desktop editor (Qt): the motion scene with
editor-style dockable panels.

    python tools/editor.py [motion files ...] [--isaac-accept-eula]

Layout (like Blender / Unity; every panel can be moved, tabbed, floated or closed and
the layout is remembered; 보기 > 레이아웃 초기화 restores this one):

    +-- menu bar / toolbar (열기 · 물리 모드 ▾ · 겹쳐 비교 · 카메라) --+
    |                                     | 계층 (motions, score)|
    |         scene view (3D, viser)      +---------------------+
    |                                     | 인스펙터 | 씬 설정    |
    +-------------------------------------+                     |
    | 타임라인 (transport, problems, one track per motion, labels)|
    | 프로젝트 (data folders) | 분석 | 비교 | 데이터셋 (콘솔: 보기)   |
    +-- status bar: only what needs attention (jobs, physics, 환경 ⚠) +

The 3D view is the viser scene of retlens/app/scene.py served on 127.0.0.1 and shown in
a Qt WebEngine view with viser's own control panel hidden; every control lives in Qt.
"""

from __future__ import annotations

import math
import os
import socket
import subprocess
import sys
import threading
import time
from html import escape

import numpy as np
from PySide6.QtCore import (QAbstractTableModel, QEvent, QModelIndex, QObject, QPoint, QPointF, QRect, QRectF,
                            QSettings, QSortFilterProxyModel, Qt, QThread, QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QActionGroup, QBrush, QColor, QDesktopServices, QFont, QFontMetrics, QIcon,
                           QKeySequence, QPainter, QPalette, QPen, QPixmap)
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineScript
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox,
                               QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow,
                               QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
                               QSpinBox,
                               QSplitter,
                               QStyle, QStyledItemDelegate, QTableView, QTableWidget, QTableWidgetItem, QTabWidget, QToolBar,
                               QToolButton, QToolTip, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import autolabel, batch, cmu_labels, dataset, human_export, motion_labels, problems, sim_export, trims, units
from .. import data_quality as dq
from . import export_dialogs, update_ui
from . import session as work
from .. import paths as app_paths  # "paths" is a common local name here
from .. import settings
from ..compare import MOTION_EXT, Item, library_files, measured_human
from .scene import (BALANCE, GRAPH_FIXED, METRIC_DESC, METRIC_HELP, METRIC_HELP_FOOTER, METRIC_SECTIONS, PROBLEM_NAMES,
                    RETARGET_NOTE, RETARGET_TIPS, SWING_CLEARANCE_CM, MotionScene, rel, retarget_text,
                    retarget_values)

APP_NAME = "RetLens"  # Retarget Lens
APP_TAGLINE = "Retarget Lens · 모캡 리타게팅 검증 편집기"
EULA_URL = "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"
HIDE_VISER_PANEL_JS = """
(() => {
  const s = document.createElement('style');
  s.textContent = '[data-testid="floating-panel"]{display:none !important}';
  (document.head || document.documentElement).appendChild(s);
})();
"""
ASSIST_LABELS = {1.0: "켬 (기본)", 0.0: "끔 (보조 없음)"}
BALANCE_TIPS = {
    "harness": "MuJoCo에서 리타겟 관절각을 높은 게인의 PD로 따라가고, 골반 보조 힘(가상 하네스)이 균형을 대신 잡습니다"
               "(기본). 보조 힘이 체중의 몇 %인지가 그 동작이 발만으로 균형을 잡기 얼마나 어려운지 보여 줍니다. "
               "따로 설치할 것이 없고 클립 하나에 몇 초면 끝납니다",
    "pd": "MuJoCo에서 리타겟 관절각을 높은 게인의 PD로 그대로 따라갑니다. 균형 제어도 보조 힘도 없어 걷기도 대부분 "
          "1–2초 안에 넘어집니다(보조 힘 (MuJoCo)에서 보조 힘만 뺀 개루프 재생)",
    "gmt": "MuJoCo에서 공개된 G1 범용 추적 정책 GMT가 기준 동작과 로봇 자신의 상태를 보고 관절 목표를 냅니다"
           "(실제 로봇이 모캡을 따라 하는 방식). 보조 힘은 없습니다",
    "isaac": "Isaac Sim PhysX에서 골반 보조 힘(가상 하네스)이 균형을 대신 잡습니다(0.6.0까지의 기본 물리 모드). "
             "Isaac Sim 설치와 NVIDIA EULA 동의가 필요합니다. 배율은 '물리 > 골반 보조 힘 (Isaac)'에서 바꿉니다",
}


def webengine_sandbox_workaround() -> bool:
    """In a conda env Qt keeps QtWebEngineProcess.exe in Library/lib/qt6 and its DLLs in
    Library/bin; Chromium's sandboxed renderer cannot load them from there and crashes
    (0xC0000135). Turn the sandbox off in that layout only (a packaged build ships them side
    by side); the view shows nothing but the local scene server (ScenePage). Returns True
    when it was turned off.

    The packaged build (packaging/retlens.spec) puts a copy of QtWebEngineProcess.exe next to
    the Qt DLLs at the bundle's top and points Qt at it, so it runs sandboxed."""
    from PySide6.QtCore import QLibraryInfo

    if app_paths.FROZEN and not os.environ.get("QTWEBENGINE_DISABLE_SANDBOX"):
        top = getattr(__import__("sys"), "_MEIPASS", "")
        proc = os.path.join(top, "QtWebEngineProcess.exe")
        if os.path.isfile(proc) and os.path.isfile(os.path.join(top, "Qt6WebEngineCore.dll")):
            os.environ["QTWEBENGINEPROCESS_PATH"] = proc  # never an inherited one (another RetLens's bundle)
            return False
    if os.environ.get("QTWEBENGINE_DISABLE_SANDBOX"):
        return True
    exe_dir = QLibraryInfo.path(QLibraryInfo.LibraryExecutablesPath)
    if os.name != "nt" or os.path.isfile(os.path.join(exe_dir, "Qt6WebEngineCore.dll")):
        return False
    os.environ["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
    return True


def app_settings() -> QSettings:
    """Per-user settings (window layout, Isaac EULA consent)."""
    return QSettings(APP_NAME, APP_NAME)


# The repository's editor and the installed RetLens share one QSettings store. The Isaac EULA consent is
# the user's either way; the window layout, the file dialog's folder and the first-run check are per layout,
# so one program closing last no longer decides the other's layout.
LAYOUT_KEYS = ("window/geometry", "window/state", "layout/has_compare", "layout/has_dataset", "layout/tidy_v1",
               "dialog/dir", "setup/checked")


def layout_key(key: str) -> str:
    """The QSettings key for this layout: as is in the installed program, under dev/ from the repository."""
    return key if app_paths.INSTALLED else f"dev/{key}"


def split_layout_settings(s: QSettings) -> None:
    """Once, from the repository: start the dev/ keys from the values both programs shared until now."""
    if app_paths.INSTALLED or s.value("dev/split", False, type=bool):
        return
    for k in LAYOUT_KEYS:
        if s.contains(k) and not s.contains(layout_key(k)):
            s.setValue(layout_key(k), s.value(k))
    s.setValue("dev/split", True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def color_icon(rgb, size: int = 12) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(*rgb))
    return QIcon(pm)


def dark_palette() -> QPalette:
    p = QPalette()
    base, alt, text, mid = QColor(43, 43, 46), QColor(53, 53, 57), QColor(220, 220, 224), QColor(64, 64, 70)
    for role, c in ((QPalette.Window, alt), (QPalette.WindowText, text), (QPalette.Base, base),
                    (QPalette.AlternateBase, alt), (QPalette.ToolTipBase, mid), (QPalette.ToolTipText, text),
                    (QPalette.Text, text), (QPalette.Button, mid), (QPalette.ButtonText, text),
                    (QPalette.BrightText, QColor(255, 80, 80)), (QPalette.Highlight, QColor(52, 120, 200)),
                    (QPalette.HighlightedText, QColor(255, 255, 255)), (QPalette.PlaceholderText, QColor(140, 140, 150))):
        p.setColor(role, c)
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 120, 128))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 120, 128))
    return p


class _PassShortcuts(QObject):
    """Lets the window's one-key shortcuts (Space, N, P, O, F, S, ...) through a focused number box, which would
    otherwise take them; digits, arrows, Home / End and Ctrl+ keys (its own undo, copy) stay the box's."""

    def eventFilter(self, obj, e):
        if e.type() == QEvent.ShortcutOverride and (e.key() == Qt.Key_Space or Qt.Key_A <= e.key() <= Qt.Key_Z) \
                and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            e.ignore()
            return True
        return False


def _names(items, n: int = 5) -> str:
    """'a, b, c 외 2개' of motions."""
    return ", ".join(it.label for it in items[:n]) + (f" 외 {len(items) - n}개" if len(items) > n else "")


def _selection_of(win) -> list:
    """The window's selected motions (a test's stand-in window: only its selected one)."""
    fn = getattr(win, "selected_items", None)
    if fn is not None:
        return fn()
    sel = getattr(win, "selected", None)
    return [sel] if sel is not None else []


def _file_key(p: str) -> str:
    return os.path.normcase(os.path.realpath(p))


class _SceneUndoKeys(QObject):
    """The 3D view (Chromium) takes Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z as its own editing keys; it has no text to edit,
    so they go to the window's 되돌리기 / 다시 실행 instead."""

    def __init__(self, view: QWidget):
        super().__init__(view)
        self.view = view

    def eventFilter(self, obj, e):
        if e.type() == QEvent.ShortcutOverride and isinstance(obj, QWidget) and \
                (obj is self.view or self.view.isAncestorOf(obj)) and \
                (e.matches(QKeySequence.Undo) or e.matches(QKeySequence.Redo) or
                 (e.key() == Qt.Key_Z and e.modifiers() & Qt.KeyboardModifierMask == Qt.ControlModifier | Qt.ShiftModifier)):
            e.ignore()
            return True
        return False


class _ListDeleteKey(QObject):
    """Delete is 선택한 모션 제거 (a window-wide shortcut). In the panels that list other things (데이터셋 table,
    프로젝트 files, 분석, 비교, 콘솔) it would close the motion picked elsewhere: there the key goes to the panel,
    which does nothing with it. The menu entry still works from anywhere."""

    def __init__(self, panels: list, parent: QObject | None = None):
        super().__init__(parent)
        self.panels = panels

    def eventFilter(self, obj, e):
        if e.type() == QEvent.ShortcutOverride and e.key() == Qt.Key_Delete and isinstance(obj, QWidget) and \
                not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.ShiftModifier) and \
                any(p is obj or p.isAncestorOf(obj) for p in self.panels):
            e.accept()
            return True
        return False


_pass_filter: _PassShortcuts | None = None


def pass_shortcuts(box: QWidget) -> QWidget:
    global _pass_filter
    if _pass_filter is None:
        _pass_filter = _PassShortcuts()
    box.installEventFilter(_pass_filter)
    return box


SECTION_CSS = "margin-top: 10px; border-bottom: 1px solid rgba(128,128,128,0.4)"


def section_label(text: str) -> QLabel:
    """A bold section heading with a line under it (인스펙터, 씬 설정)."""
    lab = QLabel(text)
    f = lab.font()
    f.setBold(True)
    lab.setFont(f)
    lab.setStyleSheet(SECTION_CSS)
    return lab


class Fold(QWidget):
    """A section that opens and closes from its heading (▸ / ▾); whether it is open is kept by key in `opened`
    (the caller saves it). `extra` sits on the heading's right, visible while closed too."""

    def __init__(self, title: str, key: str, opened: set, extra: QWidget | None = None, on_toggle=None, tip: str = ""):
        super().__init__()
        self.key, self.opened, self.on_toggle = key, opened, on_toggle
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(2)
        head = QWidget()
        head.setObjectName("fold_head")
        head.setStyleSheet("#fold_head { border-bottom: 1px solid rgba(128,128,128,0.4) }")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(0, 0, 0, 2)
        self.button = QToolButton()
        self.button.setText(title)
        self.button.setToolTip(tip)
        self.button.setCheckable(True)
        self.button.setAutoRaise(True)
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.button.setStyleSheet("QToolButton { text-align: left; font-weight: bold; border: none; padding: 1px }")
        hl.addWidget(self.button, 1)
        if extra is not None:
            hl.addWidget(extra)
        lay.addWidget(head)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 2, 0, 0)
        lay.addWidget(self.body)
        on = key in opened
        self.button.setChecked(on)
        self._show(on)
        self.button.toggled.connect(self._toggled)

    def is_open(self) -> bool:
        return self.button.isChecked()

    def set_title(self, title: str) -> None:
        if self.button.text() != title:
            self.button.setText(title)

    def _show(self, on: bool) -> None:
        self.button.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)

    def _toggled(self, on: bool) -> None:
        self._show(on)
        (self.opened.add if on else self.opened.discard)(self.key)
        if self.on_toggle is not None:
            self.on_toggle(on)


class _GuiInvoker(QObject):
    """Runs a callable on the GUI thread for another thread and waits for it (the AI API)."""
    call = Signal(object)

    def __init__(self):
        super().__init__()
        self.call.connect(self._run, Qt.BlockingQueuedConnection)

    @staticmethod
    def _run(box: dict) -> None:
        try:
            box["result"] = box["fn"]()
        except Exception as e:  # handed back to the caller
            box["error"] = e


class SceneBridge(QObject):
    """Scene events (any thread) -> the Qt main thread."""
    event = Signal(str, object)
    added = Signal(object)  # (file, Item or why it did not open) from add_paths; an Item from the API
    labelled = Signal(object)  # (job, item, automatic labels) made off the GUI thread
    log = Signal(str)
    gui = Signal(object)  # a callable a worker thread hands to the GUI thread (EditorWindow._run_on_gui)


# ------------------------------------------------------------------------------ scene view
class ScenePage(QWebEnginePage):
    """Shows only the local scene server: any other link opens in the system browser."""

    def __init__(self, base: str, parent=None):
        super().__init__(parent)
        self.base = base

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):
        if url.toString().startswith(self.base):
            return True
        if is_main_frame:
            QDesktopServices.openUrl(url)
        return False


class SceneView(QWebEngineView):
    """The viser scene; viser's own floating control panel is hidden (the editor has its own).

    The scene is drawn at the screen's full resolution (viser's `fixedDpr`). Left to itself,
    viser drops to 75 % whenever fewer than ~38 frames a second are drawn, and that is always
    the case here: during playback the scene changes 30 times a second. The view then turned
    blurry at random. The page is loaded when the view is first shown (on its screen) and
    again if the window moves to a screen with another scale."""

    def __init__(self, url: str, parent=None):
        super().__init__(parent)
        self.scene_url = url
        self._dpr = None  # the resolution the page was loaded for
        self._screen_hooked = False
        u = QUrl(url)
        self.setPage(ScenePage(f"{u.scheme()}://{u.host()}:{u.port()}/", self))
        script = QWebEngineScript()
        script.setName("hide-viser-panel")
        script.setSourceCode(HIDE_VISER_PANEL_JS)
        script.setInjectionPoint(QWebEngineScript.DocumentReady)
        script.setWorldId(QWebEngineScript.MainWorld)
        self.page().scripts().insert(script)
        self.setAcceptDrops(False)  # file drops go to the editor window (adds the motion)
        self.setMinimumSize(320, 240)

    def showEvent(self, e):
        super().showEvent(e)
        self.match_screen()
        handle = self.window().windowHandle()
        if handle is not None and not self._screen_hooked:
            handle.screenChanged.connect(lambda _screen: self.match_screen())
            self._screen_hooked = True

    def match_screen(self) -> None:
        dpr = round(self.devicePixelRatioF(), 3)
        if dpr != self._dpr:
            self._dpr = dpr
            u = self.scene_url
            self.load(QUrl(f"{u}{'&' if '?' in u else '?'}fixedDpr={dpr:g}"))


# ------------------------------------------------------------------------------ hierarchy
QC_COLORS = {"FAIL": QColor(230, 90, 80), "WARN": QColor(230, 160, 60)}
# the 데이터셋 table's QC column by rank: a header's first click sorts descending (FAIL, WARN, PASS), the next PASS first
QC_SORT = {"PASS": 0, "WARN": 1, "FAIL": 2}


def score_text(it: Item) -> str:
    """'61% WARN': a motion's 무결함 프레임 (retlens.data_quality) and QC (QC alone for a robot motion)."""
    m = it.metrics
    good = m.get("good_frames_pct")
    qc = str(m.get("qc") or "")
    return f"{good:.0f}% {qc}".strip() if isinstance(good, (int, float)) else qc


class HierarchyPanel(QTreeWidget):
    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        self.setHeaderLabels(["이름", "무결함 프레임", "물리"])
        self.headerItem().setToolTip(1, dq.definition_ko() + "\n\n옆은 QC. 모션에 마우스를 올리면 많은 결함이 나옵니다")
        self.setRootIsDecorated(False)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)  # Ctrl / Shift+click: several motions
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemSelectionChanged.connect(self._selected)
        self.itemChanged.connect(self._changed)
        self.header().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2):
            self.header().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.setColumnHidden(2, True)  # while no motion has physics
        self._filling = False

    def rebuild(self) -> None:
        self._filling = True
        sel = self.win.selected_items()
        self.clear()
        for it in self.win.scene.items:
            row = QTreeWidgetItem([it.label, "", ""])
            row.setIcon(0, color_icon(it.color))
            row.setFlags(row.flags() | Qt.ItemIsUserCheckable)
            row.setCheckState(0, Qt.Checked if it.visible else Qt.Unchecked)
            row.setData(0, Qt.UserRole, id(it))
            row.setToolTip(0, f"{rel(it.source)}\n{it.kind}")
            self.addTopLevelItem(row)
            if it in sel:
                row.setSelected(True)
        self._filling = False
        self.refresh()

    def refresh(self) -> None:
        sc = self.win.scene
        self._filling = True  # the visibility check follows the scene (e.g. the API)
        phys_any = False
        for i in range(self.topLevelItemCount()):
            row = self.topLevelItem(i)
            it = self.win.item_by_id(row.data(0, Qt.UserRole))
            if it is None:
                continue
            state = Qt.Checked if it.visible else Qt.Unchecked
            if row.checkState(0) != state:
                row.setCheckState(0, state)
            score = score_text(it)
            if row.text(1) != score:  # 다시 리타게팅 changes it
                row.setText(1, score)
                row.setForeground(1, QBrush(QC_COLORS.get(it.metrics.get("qc"), self.palette().color(QPalette.Text))))
                facts = dict(sc.item_facts(it))
                notes = it.metrics.get("qc_notes")
                row.setToolTip(1, "\n".join(x for x in (f"무결함 프레임 {facts['무결함 프레임']}" if "무결함 프레임" in facts
                                                         else None, f"QC: {notes}" if notes else "") if x))
            has_phys = sc.physics_on or bool(it.handles.get("phys")) or sc.is_sim_result(it)
            phys_any |= has_phys
            text = sc.job_text(it) if has_phys else ""
            row.setText(2, text.split(" · ")[0] if text else "")
            row.setToolTip(2, text)
        if self.isColumnHidden(2) == phys_any:
            self.setColumnHidden(2, not phys_any)
        self._filling = False

    def select(self, items) -> None:
        """Highlight these motions' rows (the window's selection)."""
        keys = {id(it) for it in items}
        self._filling = True
        for i in range(self.topLevelItemCount()):
            row = self.topLevelItem(i)
            row.setSelected(row.data(0, Qt.UserRole) in keys)
        self._filling = False

    def _selected(self) -> None:
        if self._filling:
            return
        items = [it for it in (self.win.item_by_id(r.data(0, Qt.UserRole)) for r in self.selectedItems()) if it]
        cur = self.currentItem()
        main = self.win.item_by_id(cur.data(0, Qt.UserRole)) if cur is not None and cur.isSelected() else None
        self.win.select(main if main in items else (items[-1] if items else None), many=items)

    def _changed(self, row: QTreeWidgetItem, col: int) -> None:
        if self._filling or col != 0:
            return
        it = self.win.item_by_id(row.data(0, Qt.UserRole))
        if it is not None:
            self.win.scene.set_visible(it, row.checkState(0) == Qt.Checked)

    def _menu(self, pos) -> None:
        row = self.itemAt(pos)
        it = self.win.item_by_id(row.data(0, Qt.UserRole)) if row else None
        if it is None:
            return
        if it not in self.win.selected_items():  # on one of several selected: they stay selected (제거 takes them all)
            self.win.select(it)
        m = QMenu(self)
        self.win.motion_menu(m, it)
        m.exec(self.viewport().mapToGlobal(pos))


# ------------------------------------------------------------------------------ inspector
class InspectorPanel(QScrollArea):
    """The selected motion: a summary (what it is, its score, QC and problems), then sections that fold (세부 정보,
    보정, 지표; open or closed as last left), 라벨, and 물리 / 동영상 only when there is something to say."""
    SUMMARY = ("종류", "파일", "길이", "무결함 프레임", "QC", "다시 리타게팅", "물체", "손–물체", "C3D 마커",
               "마커 QC", "파일 주의", "주의")  # item_facts rows
    WARN_ROWS = ("파일 주의", "주의")  # shown in the warning colour

    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        self.setWidgetResizable(True)
        self.item: Item | None = None
        self._labels_shown = None
        self._selecting = False
        self._open = set(win.settings.value("inspector/open", [], type=list) or [])  # the folds left open
        self._build_empty()

    def _clear(self) -> QVBoxLayout:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setAlignment(Qt.AlignTop)
        self.setWidget(w)  # the old widgets go: nothing may point at them
        self._seg_model = self._seg_table = self._save_labels = None
        return lay

    def _build_empty(self) -> None:
        lay = self._clear()
        hint = QLabel("선택한 모션이 없습니다.\n\n계층 패널이나 타임라인에서 모션을 고르면 여기에 점수와 문제가 나옵니다. "
                      "모션은 파일 > 열기 (Ctrl+O), 프로젝트 패널에서 두 번 클릭, 또는 탐색기에서 끌어다 놓아 추가합니다.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        lay.addWidget(hint)

    def _fold(self, title: str, key: str, extra: QWidget | None = None, tip: str = "", on_toggle=None) -> Fold:
        def toggled(on: bool) -> None:
            self.win.settings.setValue("inspector/open", sorted(self._open))
            if on_toggle is not None:
                on_toggle(on)

        return Fold(title, key, self._open, extra, toggled, tip)

    @staticmethod
    def _value(text: str, tip: str = "") -> QLabel:
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lab.setToolTip(tip)
        return lab

    def show_item(self, item: Item | None) -> None:
        scroll = self.verticalScrollBar().value() if item is not None and item is self.item else None
        self.item = item
        if item is None:
            self._build_empty()
            return
        sc = self.win.scene
        lay = self._clear()
        title = QLabel(f"<span style='color:rgb{tuple(item.color)}'>■</span> <b>{escape(item.label)}</b>")
        title.setTextFormat(Qt.RichText)
        f = title.font()
        f.setPointSize(f.pointSize() + 2)
        title.setFont(f)
        lay.addWidget(title)
        desc = cmu_labels.label_for(item.source)
        if desc:
            d = QLabel(f"CMU: {desc}")
            d.setStyleSheet("color: gray")
            lay.addWidget(d)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        details = []
        for k, v in sc.item_facts(item):
            if k not in self.SUMMARY:
                details.append((k, v))
                continue
            tip = ""
            if k == "파일":  # let long paths wrap at the separators
                v = v.replace("\\", "/").replace("/", "/​")
            elif k == "종류":  # 'FBX -> GMR, foot-flat': the corrections stay, the smoothing goes to the tip
                v, tip = ", ".join(x for x in (p.strip() for p in v.split(",")) if not x.startswith("smooth")), v
            lab = self._value(v, tip)
            notes = item.metrics.get("qc_notes")
            if k == "QC" and notes and v != "PASS":  # why it is not PASS
                lab.setTextFormat(Qt.RichText)
                lab.setText(f"{escape(v)}<br><span style='color:gray'>{escape(notes)}</span>")
            if k in self.WARN_ROWS:  # another take's solve, a person not read: seen without opening 세부 정보
                key = QLabel(k)
                key.setStyleSheet(f"color: {WARN_COLOR}")
                form.addRow(key, lab)
            else:
                form.addRow(k, lab)
        self.problem_lab = self._value("")
        form.addRow("문제 구간", self.problem_lab)
        lay.addLayout(form)

        row = QHBoxLayout()  # this motion's display: its skeleton, its start on the shared timeline
        self.hv = None
        if item.human is not None:
            self.hv = QCheckBox("사람 스켈레톤")
            self.hv.setToolTip("이 모션의 사람 스켈레톤 (모든 모션: 씬 설정)")
            self.hv.setChecked(item.show_human)
            self.hv.toggled.connect(lambda on: sc.set_show_human(item, on))
            row.addWidget(self.hv)
        row.addStretch(1)
        self.offset_label = QLabel("시간 오프셋 (s)")
        row.addWidget(self.offset_label)
        self.offset = pass_shortcuts(QDoubleSpinBox())
        self.offset.setRange(-600.0, 600.0)
        self.offset.setDecimals(3)
        self.offset.setSingleStep(1 / 30)
        self.offset.setValue(item.offset)
        self.offset.setToolTip("공통 시간축에서 이 모션이 시작하는 시각. 분석 탭의 '기준에 시간 자동 정렬'로도 맞춥니다")
        self.offset.valueChanged.connect(lambda v: sc.set_offset(item, v))
        row.addWidget(self.offset)
        lay.addLayout(row)

        if details:  # what the summary leaves out
            fold = self._fold(f"세부 정보 ({len(details)})", "details")
            dform = QFormLayout()
            dform.setLabelAlignment(Qt.AlignLeft)
            for k, v in details:
                dform.addRow(k, self._value(v))
            fold.body_layout.addLayout(dform)
            lay.addWidget(fold)

        if item.retarget:  # 이 모션의 보정: retarget this one again, or find the corrections that score best
            r = item.retarget
            swing_cm = r.get("swing_clearance_cm") or SWING_CLEARANCE_CM
            now = (bool(r.get("foot_flat")), r.get("swing_clearance_cm", 0) > 0, bool(r.get("optimize")),
                   bool(r.get("self_collision")))
            rec = QPushButton("추천 보정 찾기")
            rec.setToolTip("보정 조합 12가지로 이 모션을 리타게팅해, 무결함 프레임(논문 기준의 문제가 없는 프레임)이 가장 "
                           "많아지는 보정을 찾습니다. 스윙 발 높이도 이 모션에 맞게 고릅니다. 결과는 비교 탭의 '보정 효과'에 "
                           "나오고, 거기서 그 보정으로 바꿉니다. 십여 초 걸립니다")
            rec.clicked.connect(lambda: self.win.recommend_retarget(item))
            text = retarget_text(*retarget_values(r))
            fold = self._fold(f"보정: {'없음' if text == '보정 없음' else text}", "retarget", rec,
                              "이 모션만 다른 보정으로 다시 리타게팅합니다. 새로 여는 모션의 보정은 리타게팅 메뉴에서 정합니다")
            boxes = []
            for label, on, tip in (("디딤발 평평", now[0], RETARGET_TIPS["foot_flat"]),
                                   (f"스윙 발 보정 ({swing_cm:g} cm)", now[1], RETARGET_TIPS["swing"]),
                                   ("품질 최적화", now[2], RETARGET_TIPS["optimize"]),
                                   ("자기 관통 보정", now[3], RETARGET_TIPS["self_collision"])):
                b = QCheckBox(label)
                b.setToolTip(tip)
                b.setChecked(on)
                fold.body_layout.addWidget(b)
                boxes.append(b)
            again = QPushButton("다시 리타게팅")
            again.setToolTip("위 보정으로 이 모션만 다시 리타게팅해 같은 자리에 바꿔 넣습니다(이름·색·오프셋·라벨 유지). "
                             "전후 점수는 위 '다시 리타게팅' 줄에 나옵니다. 리타게팅 메뉴의 설정은 바뀌지 않습니다")
            again.setEnabled(False)  # until a box differs from how it was retargeted
            for b in boxes:
                b.toggled.connect(lambda _on: again.setEnabled(tuple(x.isChecked() for x in boxes) != now))
            again.clicked.connect(lambda: self.win.retarget_item(item, boxes[0].isChecked(),
                                                                 swing_cm if boxes[1].isChecked() else 0.0,
                                                                 boxes[3].isChecked(), boxes[2].isChecked()))
            fold.body_layout.addWidget(again)
            lay.addWidget(fold)

        lay.addWidget(section_label("라벨"))
        self._build_labels(lay, item)

        self.phys_box = QWidget()  # shown while physics mode is on, or results were computed
        pl = QVBoxLayout(self.phys_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(section_label("물리"))
        self.phys = self._value("")
        pl.addWidget(self.phys)
        self.falls = QTableWidget(0, 3)  # the shown result's falls: a click goes to where its first cause started
        self.falls.setHorizontalHeaderLabels(["넘어짐 (s)", "1차 원인", "시작 (s)"])
        self.falls.verticalHeader().setVisible(False)
        self.falls.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.falls.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.falls.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.falls.setToolTip("누르면 그 넘어짐의 1차 원인이 시작된 곳으로 갑니다 (행에 마우스를 올리면 근거)")
        self.falls.cellClicked.connect(self._fall_clicked)
        self._falls_key = None
        pl.addWidget(self.falls)
        lay.addWidget(self.phys_box)

        self.video_box = QWidget()  # shown once a video was asked for (파일 menu, Ctrl+E, right-click)
        vl = QVBoxLayout(self.video_box)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.addWidget(section_label("동영상"))
        self.video = QLabel()
        self.video.setWordWrap(True)
        self.video.setTextFormat(Qt.RichText)
        self.video.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.video.linkActivated.connect(lambda link: self.win.open_path(
            sc.video_file(item) if link == "file" else os.path.dirname(sc.video_file(item) or "")))
        vl.addWidget(self.video)
        lay.addWidget(self.video_box)

        self.metrics_fold = self._fold("지표", "metrics", help_button("지표 설명", metric_help_html(), icon_only=True),
                                       on_toggle=lambda on: on and self.refresh())
        self.metrics = QTableWidget(0, 2)
        self.metrics.setHorizontalHeaderLabels(["지표", "값"])
        self.metrics.verticalHeader().setVisible(False)
        self.metrics.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.metrics.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # as tall as its rows: the panel scrolls
        self.metrics_fold.body_layout.addWidget(self.metrics)
        lay.addWidget(self.metrics_fold)
        self.refresh()
        if scroll is not None:  # rebuilt for the same motion (labels changed): stay where the user was
            QTimer.singleShot(0, lambda: self.verticalScrollBar().setValue(scroll))

    def _build_labels(self, lay: QVBoxLayout, item: Item) -> None:
        """Where the motion's labels come from (or '라벨 없음', the how-to on hover), load / automatic labels /
        rule file, the rest under ⋯ (the right-click menu's 라벨 entries), and its segments (a click goes to the
        segment's start)."""
        # read once (other threads replace them); refresh() rebuilds when they change (menu, API, drop)
        self._labels_shown = lab = item.labels
        self._labels_info = info = self._value("")
        self._labels_edited = edited = self._value("편집됨 (저장 안 함) · 라벨 CSV로 저장...으로 남깁니다")
        edited.setStyleSheet("color: rgb(230,150,60)")
        lay.addWidget(info)
        lay.addWidget(edited)
        self._show_labels_info(item, lab)  # after both are in the panel: shown before, they open as windows of their own
        segs = lab.segments if lab is not None else []
        rules = autolabel.rules_file()
        row = QHBoxLayout()
        load = QPushButton("불러오기...")
        load.setToolTip("CSV·JSON 라벨 파일을 골라 이 모션에 붙입니다(파일은 바꾸지 않음)")
        load.clicked.connect(lambda: self.win.load_labels_dialog(item))
        row.addWidget(load)
        auto = QPushButton("자동 라벨")
        auto.setToolTip("규칙 파일대로 이 모션의 사람 동작을 보고 라벨을 붙입니다"
                        + (f"\n규칙: {rules}" if rules else "\n(규칙 파일을 먼저 고릅니다)"))
        auto.clicked.connect(lambda: self.win.auto_label(item))
        if not self.win.scene.has_skeleton(item):  # a robot motion has no person to label
            auto.hide()  # never setVisible(True) here: a widget with no parent yet would open as a window of its own
        row.addWidget(auto)
        pick = QPushButton("규칙 파일...")
        pick.setToolTip("자동 라벨에 쓸 규칙 파일(YAML·JSON)을 고릅니다" + (f"\n지금: {rules}" if rules else ""))
        pick.clicked.connect(lambda: self.win.pick_label_rules(item if self.win.scene.has_skeleton(item) else None))
        row.addWidget(pick)
        more = QToolButton()
        more.setText("⋯")
        more.setToolTip("다시 읽기, 빼기, CSV로 저장, 라벨 파일 열기, 열린 모션 모두 자동 라벨")
        more.setPopupMode(QToolButton.InstantPopup)
        more.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        menu = QMenu(more)
        menu.aboutToShow.connect(lambda: (menu.clear(), self.win.add_label_actions(menu, item)))
        more.setMenu(menu)
        row.addWidget(more)
        row.addStretch(1)
        lay.addLayout(row)
        edit = QHBoxLayout()  # editing: the picked segment (timeline or the list below)
        for text, tip, fn in (
                ("＋ 구간", "재생 위치의 빈칸에 구간을 더합니다 (고른 구간의 트랙, 트랙이 없으면 새 트랙)",
                 lambda: self.win.label_add_here(item)),
                ("나누기", "고른 구간을 재생 위치에서 둘로 나눕니다 (S)", self.win.label_split),
                ("삭제", "고른 구간을 지웁니다 (타임라인이나 이 표에서 Delete)", self.win.label_delete),
                ("↶", "되돌리기 (Ctrl+Z)", lambda: self.win.label_undo()),
                ("↷", "다시 실행 (Ctrl+Y)", lambda: self.win.label_undo(redo=True))):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            edit.addWidget(b)
        edit.addStretch(1)
        self._save_labels = save = QPushButton("라벨 CSV로 저장...")
        save.setToolTip("지금 라벨을 CSV로 저장합니다. 모션 옆에 <이름>.labels.csv로 두면 열 때 붙습니다")
        save.clicked.connect(lambda: self.win.save_labels_dialog(item))
        edit.addWidget(save)
        lay.addLayout(edit)
        self._show_labels_info(item, lab)
        self._seg_model = None
        if not segs:
            return
        multi = len(lab.tracks) > 1 or bool(lab.tracks[0])
        table = QTableView()
        # rows are made as they scroll into view: a long take has thousands
        model = SegmentModel(item, segs, multi, table,
                             on_edit=lambda seg, field, value: self.win.edit_segment(item, item.labels, seg, field, value))
        table.setModel(model)
        table.setItemDelegate(SegmentDelegate(model, self.win.scene.label_names, table))
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(22)
        table.horizontalHeader().setSectionResizeMode(len(model.heads) - 3, QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.DoubleClicked)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setMinimumHeight(min(220, 26 + 22 * len(segs)))
        table.setToolTip("누르면 그 구간을 고르고 처음으로 갑니다. 두 번 누르면 라벨·시간을 고칩니다. 우클릭: 편집")
        table.clicked.connect(lambda i: self._segment_clicked(model.segs[i.row()]))
        table.selectionModel().currentRowChanged.connect(  # Up / Down: the picked segment follows (no seek)
            lambda cur, _prev: cur.isValid() and not self._selecting and self.win.set_label_selection(
                self.item, model.segs[cur.row()]))
        table.setContextMenuPolicy(Qt.CustomContextMenu)
        table.customContextMenuRequested.connect(lambda pos: self._segment_menu(table, model, pos))
        self._seg_table, self._seg_model = table, model
        lay.addWidget(table)
        self.select_segment(self.win.label_selection()[2] if self.win.label_selection() is not None else None)

    def _show_labels_info(self, item: Item, lab) -> None:
        if lab is None:
            self._labels_info.setText("라벨 없음")
            self._labels_info.setToolTip(labels_text(item, None))
            self._labels_info.setStyleSheet("color: gray")
        else:
            self._labels_info.setText(labels_text(item, lab))
            self._labels_info.setToolTip("")
            self._labels_info.setStyleSheet("color: rgb(230,150,60)" if lab.error else "")
        dirty = lab is not None and lab.edited
        self._labels_edited.setVisible(dirty)
        save = getattr(self, "_save_labels", None)
        if save is not None:
            save.setEnabled(lab is not None and (bool(lab.segments) or dirty))
            f = save.font()
            f.setBold(dirty)
            save.setFont(f)

    def _segment_clicked(self, seg) -> None:
        it = self.item
        self.win.set_label_selection(it, seg)
        self.win.scene.set_playing(False)
        self.win.scene.seek(it.offset + seg.start)

    def _segment_menu(self, table, model, pos) -> None:
        index = table.indexAt(pos)
        if not index.isValid():
            return
        seg = model.segs[index.row()]
        self.win.set_label_selection(self.item, seg)
        m = QMenu(self)
        self.win.label_menu(m, self.item, seg)
        m.exec(table.viewport().mapToGlobal(pos))

    def select_segment(self, seg) -> None:
        """The picked segment selected (and scrolled to) in the list."""
        model = getattr(self, "_seg_model", None)
        if model is None:
            return
        row = next((k for k, s in enumerate(model.segs) if s is seg), None) if seg is not None else None
        sm = self._seg_table.selectionModel()
        if row is None:
            sm.clearSelection()
            return
        index = model.index(row, 0)
        if not sm.isRowSelected(row, QModelIndex()):
            self._selecting = True  # not a pick by the user (currentRowChanged)
            try:
                self._seg_table.selectRow(row)
            finally:
                self._selecting = False
        self._seg_table.scrollTo(index)

    def _labels_changed_in_place(self, it: Item) -> bool:
        """New labels on the shown motion (an edit, undo): the list and the lines updated where they are, so the
        list keeps its scroll; False when the panel has to be built again (labels came or went, tracks changed)."""
        lab, old, model = it.labels, self._labels_shown, getattr(self, "_seg_model", None)
        if model is None or lab is None or old is None or not lab.segments:
            return False
        if (len(lab.tracks) > 1 or bool(lab.tracks[0])) != model.multi:
            return False
        self._labels_shown = lab
        scroll = self._seg_table.verticalScrollBar().value()
        model.set_segments(lab.segments)
        self._seg_table.verticalScrollBar().setValue(scroll)
        self._show_labels_info(it, lab)
        sel = self.win.label_selection()
        self.select_segment(sel[2] if sel is not None else None)
        return True

    def _fill_falls(self, it: Item) -> None:
        """The falls of what is shown (physics mode, or a result file): time, first cause, where it started."""
        sc = self.win.scene
        shown = sc.shown(it)
        details = sc.fall_details(shown) if shown is not it or sc.is_sim_result(it) else []
        key = (id(shown), id(shown.info), len(details))
        if key == self._falls_key:
            return
        self._falls_key = key
        self.falls.setRowCount(len(details))
        for r, d in enumerate(details):
            cause = d["cause_ko"] or ("분석 실패" if d["why_none"].startswith("원인 분석 실패") else d["why_none"] or
                                      (f"판정: {d['rule_ko']}" if d["rule_ko"] else "-"))
            onset = d["onset_s"]
            for c, text in enumerate((f"{d['time_s']:.2f}" + (" (끝난 뒤)" if d["after_clip"] else ""), cause,
                                      f"{onset:.2f}" if onset is not None else "-")):
                cell = QTableWidgetItem(text)
                cell.setToolTip(sc.fall_tip(shown, d))
                cell.setData(Qt.UserRole, onset if onset is not None else d["time_s"])
                if c != 1:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.falls.setItem(r, c, cell)
        self.falls.setVisible(bool(details))
        self.falls.setFixedHeight(self.falls.horizontalHeader().height() + 2
                                  + sum(self.falls.rowHeight(r) for r in range(min(len(details), 8))))

    def _fall_clicked(self, row: int, _col: int) -> None:
        cell, it = self.falls.item(row, 0), self.item
        if cell is not None and it is not None:
            self.win.scene.set_playing(False)
            self.win.scene.seek(it.offset + float(cell.data(Qt.UserRole)))

    def refresh(self, metrics: bool = True) -> None:
        """metrics=False: only the status lines (job progress), not the problems and the metric table."""
        it, sc = self.item, self.win.scene
        if it is None or it not in sc.items:
            return
        if it.labels is not self._labels_shown:  # edited, loaded, reloaded or removed (menu, API, a dropped file)
            if not self._labels_changed_in_place(it):
                self.show_item(it)
                return
        overview = sc.results_overview(it)
        sim = sc.is_sim_result(it)
        self.phys_box.setVisible(sim or sc.physics_on or bool(overview))
        if sim:
            text = sc.job_text(it)
        else:  # this mode's state, then what the other modes gave (they are kept: switching back is instant)
            lines = [f"{sc.mode_label()}: {sc.job_text(it)}"] if sc.physics_on else []
            others = [(m, r) for m, r in overview if not (sc.physics_on and m == sc.mode_label())]
            if others:
                lines.append(("계산해 둔 다른 결과:" if sc.physics_on else "계산해 둔 결과 (물리 모드를 켜면 그립니다):")
                             + "".join(f"\n· {m}: {r}" for m, r in others))
            text = "\n".join(lines)
        if self.phys.text() != text:
            self.phys.setText(text)
        self._fill_falls(it)
        video, file = sc.video_text(it), sc.video_file(it)
        self.video_box.setVisible(bool(video))
        html = (f"동영상 저장됨: <a href='file'>{escape(os.path.basename(file))}</a> · <a href='folder'>폴더</a>"
                if file else escape(video))
        if self.video.text() != html:
            self.video.setText(html)
        show_offset = len(sc.items) > 1 or abs(it.offset) > 1e-9  # one motion at 0 s: nothing to move
        self.offset_label.setVisible(show_offset)
        self.offset.setVisible(show_offset)
        if abs(self.offset.value() - it.offset) > 1e-6:
            self.offset.blockSignals(True)
            self.offset.setValue(it.offset)
            self.offset.blockSignals(False)
        if self.hv is not None and self.hv.isChecked() != it.show_human:  # the API can change it
            self.hv.blockSignals(True)
            self.hv.setChecked(it.show_human)
            self.hv.blockSignals(False)
        if not metrics:
            return
        probs = sc.problems(it)  # of what is shown: physics mode has its own
        kinds = [k for k in PROBLEM_NAMES if probs.get(k)]
        self.problem_lab.setText(" · ".join(f"{PROBLEM_NAMES[k]} {len(probs[k])}" for k in kinds) or "없음")
        self.problem_lab.setToolTip("\n".join(
            [f"{PROBLEM_NAMES[k]}: {len(probs[k])}구간 · {sum(b - a for a, b in probs[k]):.1f}초" for k in kinds]
            + ["N / Shift+N 또는 타임라인의 '문제 ▶'로 다음 / 이전 문제로 갑니다"]))
        if not self.metrics_fold.is_open():  # nothing to fill while it is folded
            return
        names, cols = sc.metric_table(self.win.analysis.ref_item(), only=it)
        vals = next((v for c, v in cols if c is it), None)
        if vals is None:
            return
        rows = [(n, str(v)) for n, v in zip(names, vals) if str(v) not in ("-", "")]  # what this motion has
        self.metrics.setRowCount(len(rows))
        for r, (n, v) in enumerate(rows):
            label = QTableWidgetItem(n)
            label.setToolTip(metric_tip(n))
            self.metrics.setItem(r, 0, label)
            cell = QTableWidgetItem(short_text(v, 22))
            cell.setToolTip(v)  # full text, also when the column is too narrow and Qt elides it
            cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.metrics.setItem(r, 1, cell)
        self.metrics.setFixedHeight(self.metrics.horizontalHeader().height() + 2
                                    + sum(self.metrics.rowHeight(r) for r in range(len(rows))))


# ------------------------------------------------------------------------------ scene settings
class SceneSettingsPanel(QScrollArea):
    """How every motion is drawn, in groups: 배치, 사람, 표시, 물체. Rows that cannot apply are off or hidden:
    간격 only side by side, the skeleton's place only with skeletons, SMPL-X and 물체 only when such a motion is
    open (refresh)."""

    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        self.setWidgetResizable(True)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setAlignment(Qt.AlignTop)
        sc, v = win.scene, win.scene.view

        def combo(options, current, apply):
            c = QComboBox()
            c.addItems(options)
            c.setCurrentText(current)
            c.currentTextChanged.connect(apply)
            return c

        def check(text, value, apply, tip=""):
            c = QCheckBox(text)
            c.setChecked(value)
            c.setToolTip(tip)
            c.toggled.connect(apply)
            return c

        def group(title):
            lay.addWidget(section_label(title))
            form = QFormLayout()
            form.setLabelAlignment(Qt.AlignLeft)
            lay.addLayout(form)
            return form

        form = group("모션 배치")
        self.spacing = pass_shortcuts(QDoubleSpinBox())
        self.spacing.setRange(0.3, 5.0)
        self.spacing.setSingleStep(0.1)
        self.spacing.setValue(v.spacing)
        self.spacing.setSuffix(" m")
        self.spacing.valueChanged.connect(lambda x: setattr(v, "spacing", float(x)))
        self.spacing.setEnabled(v.side_by_side)

        def side(text):
            v.side_by_side = text == "나란히"
            self.spacing.setEnabled(v.side_by_side)

        form.addRow("배치", combo(["나란히", "겹쳐서"], "나란히" if v.side_by_side else "겹쳐서", side))
        form.addRow("간격", self.spacing)
        form.addRow(check("시작 위치·방향 맞춤", v.align, lambda on: setattr(v, "align", on),
                          "모션마다 시작 위치와 방향을 맞춰 나란히 놓습니다"))

        form = group("사람")
        self.beside = combo(["로봇 옆", "로봇과 겹쳐서"], "로봇 옆" if v.human_beside else "로봇과 겹쳐서",
                            lambda t: setattr(v, "human_beside", t == "로봇 옆"))
        self.beside.setEnabled(v.show_humans)

        def humans(on):
            v.show_humans = on
            self.beside.setEnabled(on)

        form.addRow(check("사람 스켈레톤 (모두)", v.show_humans, humans, "모션 하나만 끄려면 인스펙터에서"))
        form.addRow("스켈레톤 위치", self.beside)
        self.body_mesh = check("SMPL-X 몸 메시", v.body_mesh, lambda on: self._set(body_mesh=on),
                               "AMASS SMPL-X 모션의 사람을 막대 대신 몸 표면으로 그립니다(SMPL-X 모델 필요)")
        form.addRow(self.body_mesh)

        form = group("표시")
        form.addRow(check("로봇 반투명", v.robot_translucent, lambda on: self._set(robot_translucent=on)))
        form.addRow(check("이름표", v.show_labels, lambda on: setattr(v, "show_labels", on)))
        form.addRow(check("지금 구간 라벨", v.show_label_now, lambda on: setattr(v, "show_label_now", on),
                          "라벨 파일이 있는 모션은 재생 중인 구간의 라벨을 로봇 이름표 아래에 띄웁니다(라벨이 없는 시간에는 안 보임)"))
        self.tag_tracks = QLineEdit(v.label_tracks)
        self.tag_tracks.setPlaceholderText("첫 트랙만 (예: 단계)")
        self.tag_tracks.setToolTip("이름표에 띄울 라벨 트랙. 쉼표로 여러 개(예: 단계, 왼손, 오른손), *는 모든 트랙, "
                                   "비우면 라벨 파일의 첫 트랙만")
        self.tag_tracks.editingFinished.connect(lambda: setattr(v, "label_tracks", self.tag_tracks.text().strip()))
        form.addRow("이름표 라벨 트랙", self.tag_tracks)
        form.addRow(check("균형 표시", v.show_balance, lambda on: setattr(v, "show_balance", on),
                          "바닥에 지지다각형(초록), CoM 투영(파랑), ZMP(빨강)를 그립니다"))

        self.objects_box = QWidget()  # FBX props and furniture: only when an open motion has them
        ol = QVBoxLayout(self.objects_box)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.addWidget(section_label("물체"))
        self.paths = check("물체 궤적", v.show_object_paths, lambda on: setattr(v, "show_object_paths", on),
                           "움직이는 물체가 클립 동안 지나간 길")
        self.paths.setEnabled(v.show_objects)

        def objects(on):
            v.show_objects = on
            self.paths.setEnabled(on)

        ol.addWidget(check("물체", v.show_objects, objects,
                           "FBX에 사람과 함께 담긴 물체(소품·가구)를 로봇 쪽에 그립니다. 위치는 사람 스켈레톤처럼 로봇 크기에 "
                           "맞춰 옮기고, 물체 크기는 실제 그대로입니다"))
        ol.addWidget(self.paths)
        lay.addWidget(self.objects_box)
        self.setWidget(w)
        self.refresh()

    def refresh(self) -> None:
        """Show the rows that apply to the open motions."""
        items, v = list(self.win.scene.items), self.win.scene.view
        self.body_mesh.setVisible(v.body_mesh or any(it.kind.startswith("SMPL-X") for it in items))
        self.objects_box.setVisible(any(it.human is not None and it.human.objects for it in items))

    def _set(self, **kw) -> None:
        for k, val in kw.items():
            setattr(self.win.scene.view, k, val)
        self.win.scene.view_changed(*kw)


# ------------------------------------------------------------------------------ timeline
RULER_STEPS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600)
SPEEDS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0)  # the timeline's playback speeds (the API may set any other)


def ruler_step(span: float) -> float:
    """Seconds between the timeline's ticks: at most 14 of them, however long the motions are."""
    need = span / 14
    return next((s for s in RULER_STEPS if s >= need), 3600 * math.ceil(need / 3600))


class _Same:
    """Equal only to itself wrapping the same object, which it keeps alive (unlike id())."""
    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __eq__(self, other):
        return isinstance(other, _Same) and other.obj is self.obj

    def __hash__(self):
        return id(self.obj)


def _cuts(sc, it) -> tuple:
    """The motion's 시간 잘라내기 spans (MotionScene.cut_spans); none for a scene without them."""
    f = getattr(sc, "cut_spans", None)
    return f(it) if f is not None else ()


def _splits(sc, it) -> tuple:
    """The motion's 파일 나누기 points (MotionScene.split_points); none for a scene without them."""
    f = getattr(sc, "split_points", None)
    return f(it) if f is not None else ()


SPLIT_COLOR = (70, 200, 255)


class TimelineTracks(QWidget):
    """Ruler, one bar per motion (its offset and length, falls in red), its labelled segments in
    lanes under the bar (one lane per label track, retlens.motion_labels) and the playhead. A
    motion without labels is the plain bar. All but the playhead and the outline of the segments
    being played is drawn once into a picture (_layer) and redrawn only when it changes: long
    motions have thousands of segments, and the timeline is refreshed every frame."""
    NAME_W, RULER_H, ROW_H, LANE_H = 150, 22, 20, 18

    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        self.setMinimumHeight(self.RULER_H + self.ROW_H)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)  # Esc stops dragging a segment's edge; Delete deletes the picked segment
        self._drag = False
        self._edge: dict | None = None  # dragging the picked segment's start or end (label editing)
        self._range: dict | None = None  # Shift+dragging a time range on a motion (시간 잘라내기)
        self._trim: dict | None = None  # dragging a motion bar's start or end (트리밍: cut time from that end)
        self._move: dict | None = None  # dragging a motion's name up or down (its place in the list)
        self._no_menu = 0.0  # when a right press cancelled a drag: its menu (right after) does not open
        self._layer: tuple | None = None  # (_layer_key(), QPixmap)

    def sizeHint(self):
        from PySide6.QtCore import QSize

        rows = self._rows()
        return QSize(600, (rows[-1][1] + rows[-1][2] if rows else self.RULER_H + self.ROW_H) + 4)

    def _rows(self) -> list[tuple]:
        """(motion, top, height, label tracks, labels) per row: a motion with labels is taller by its
        lanes. The labels are the ones the row was laid out with: motions get new labels from other
        threads (opening, the API) while this draws, so everything after reads them from here."""
        out, y = [], self.RULER_H
        for it in list(self.win.scene.items):
            labels = it.labels
            tracks = labels.tracks if labels is not None else []
            h = self.ROW_H + self.LANE_H * len(tracks)
            out.append((it, y, h, tracks, labels))
            y += h
        return out

    def _row_at(self, y: float):
        if y < self._ruler_top() + self.RULER_H:  # the ruler stays over the rows scrolled under it
            return None
        return next((r for r in self._rows() if r[1] <= y < r[1] + r[2]), None)

    def _ruler_top(self) -> int:
        """Where the ruler is drawn: the top of the part in view (in TimelinePanel's scroll area the
        rows scroll and the ruler stays)."""
        return max(0, -self.y())

    def _seg_rect(self, it: Item, y: int, lane: dict, s, span, dur: float) -> QRectF | None:
        """Where a segment is drawn: clipped to what plays (a physics result may be shorter); None past
        its end or in no lane of the row."""
        k = lane.get(s.track)
        if s.start >= dur or k is None:
            return None
        x0, x1 = self._x(it.offset + s.start, span), self._x(it.offset + min(s.end, dur), span)
        return QRectF(x0, y + self.ROW_H - 1 + k * self.LANE_H, max(1.0, x1 - x0), self.LANE_H - 3)

    def _segments(self, it: Item, labels, y: int, tracks: list[str], span=None):
        """(segment, rect) of a motion's labels as drawn."""
        span = span or self._span()
        dur = self.win.scene.shown(it).robot.duration
        lane = {t: k for k, t in enumerate(tracks)}
        for s in labels.segments:
            r = self._seg_rect(it, y, lane, s, span, dur)
            if r is not None:
                yield s, r

    def segment_at(self, pos):
        """(motion, segment) under the mouse (within a pixel of a thin one), or None. Looked up by
        time, not by going through the segments: it runs on every mouse move."""
        hit = self.hit_at(pos)
        return (hit[0], hit[2]) if hit is not None else None

    def hit_at(self, pos):
        """(motion, its labels as drawn, segment) under the mouse, or None."""
        row = self._row_at(pos.y())
        if row is None or not row[3] or pos.x() < self.NAME_W:
            return None
        it, y, _h, tracks, labels = row
        k = int((pos.y() - (y + self.ROW_H - 1)) // self.LANE_H)
        if not 0 <= k < len(tracks):
            return None
        lo, hi = self._span()
        px = (hi - lo) / max(1, self.width() - self.NAME_W - 10)  # seconds per pixel
        dur = self.win.scene.shown(it).robot.duration  # drawn up to what plays
        t = self._t(pos.x()) - it.offset
        for local in (t, t - px, t + px):
            if 0.0 <= local < dur:
                hit = next((s for s in labels.at(local) if s.track == tracks[k]), None)
                if hit is not None:
                    return it, labels, hit
        return None

    def lane_at(self, pos):
        """(motion, track) of the label lane under the mouse, or None (the motion's bar, the ruler)."""
        row = self._row_at(pos.y())
        if row is None or not row[3]:
            return None
        k = int((pos.y() - (row[1] + self.ROW_H - 1)) // self.LANE_H)
        return (row[0], row[3][k]) if 0 <= k < len(row[3]) else None

    def _selection(self):
        """The window's picked segment (motion, labels, segment), or None (a test's stand-in window has none)."""
        fn = getattr(self.win, "label_selection", None)
        return fn() if fn is not None else None

    def _selected_rect(self, rows=None, seg=None) -> QRectF | None:
        sel = self._selection()
        if sel is None:
            return None
        it = sel[0]
        row = next((r for r in (rows if rows is not None else self._rows()) if r[0] is it), None)
        if row is None or not row[3]:
            return None
        return self._seg_rect(it, row[1], {t: k for k, t in enumerate(row[3])}, seg or sel[2], self._span(),
                              self.win.scene.shown(it).robot.duration)

    def edge_at(self, pos) -> str | None:
        """'start' / 'end' when the mouse is on an edge of the picked segment (4 px), else None."""
        r = self._selected_rect()
        if r is None or not r.top() - 2 <= pos.y() <= r.bottom() + 2:
            return None
        x = pos.x()
        if abs(x - r.left()) <= 4 and abs(x - r.left()) <= abs(x - r.right()):
            return "start"
        return "end" if abs(x - r.right()) <= 4 else None

    def trim_edge_at(self, pos):
        """(motion, "start" | "end") when the mouse is on the start or end of what a motion bar keeps (5 px; the
        nearer one of a short bar), else None: dragging it trims the motion like a video editor's clip."""
        row = self._row_at(pos.y())
        sc = self.win.scene
        if row is None or pos.x() < self.NAME_W - 4 or pos.y() > row[1] + self.ROW_H or \
                not hasattr(sc, "kept_bounds"):
            return None
        it = row[0]
        lo, hi = sc.kept_bounds(it)
        hi = min(hi, sc.shown(it).robot.duration)  # the bar ends where it is drawn
        d = {side: abs(pos.x() - self._x(it.offset + t)) for side, t in (("start", lo), ("end", hi))}
        side = min(d, key=d.get)
        return (it, side) if d[side] <= 5 else None

    def _drop_index(self, y: float) -> tuple[int, float]:
        """(place in the list, y of the line drawn there) for a motion's name dropped at y: before the first row
        whose middle is below y."""
        rows = self._rows()
        for k, r in enumerate(rows):
            if y < r[1] + r[2] / 2:
                return k, r[1]
        return len(rows), (rows[-1][1] + rows[-1][2]) if rows else self.RULER_H

    def _drag_move(self, e) -> None:
        mv, y = self._move, e.position().y()
        if not mv["moved"] and abs(y - mv["y"]) < 4:
            return
        mv["moved"] = True
        self.setCursor(Qt.ClosedHandCursor)
        k, line = self._drop_index(y)
        items = self.win.scene.items
        old = items.index(mv["item"]) if mv["item"] in items else k
        mv["to"], mv["line"] = (k - 1 if k > old else k), line  # its place once it is out of the list
        QToolTip.showText(e.globalPosition().toPoint(), f"{mv['item'].label}: {mv['to'] + 1}번째로 옮기기", self)
        self.update()

    def _paint_move(self, p: QPainter) -> None:
        mv = self._move
        if mv is None or not mv["moved"]:
            return
        p.setPen(QPen(self.palette().color(QPalette.Highlight).lighter(150), 3))
        p.drawLine(QPointF(0, mv["line"]), QPointF(self.width(), mv["line"]))

    def _drag_trim(self, e) -> None:
        """The trimmed edge follows the mouse on frames; the 3D view shows the frame at the edge."""
        tr, x = self._trim, e.position().x()
        if not tr["moved"] and abs(x - tr["x"]) < 3:
            return
        tr["moved"] = True
        it, sc = tr["item"], self.win.scene
        cuts = sc.trimmed(it, tr["side"], self._t(x) - it.offset, tr["base"])
        lo, hi = sc.kept_bounds(it, cuts)
        tr["cuts"], tr["t"] = cuts, lo if tr["side"] == "start" else hi
        sc.seek(it.offset + (lo if tr["side"] == "start" else max(lo, hi - 1.0 / it.robot.fps)))
        QToolTip.showText(e.globalPosition().toPoint(), f"{'시작' if tr['side'] == 'start' else '끝'} {tr['t']:.3f} s · "
                          f"프레임 {int(round(tr['t'] * it.robot.fps))} · 남는 길이 {hi - lo:.2f} s"
                          + (" (가운데 잘라낸 시간 포함)" if len(cuts) > (lo > 0) + (hi < it.robot.duration) else ""), self)
        self.update()

    def _paint_trim(self, p: QPainter, rows, span) -> None:
        """While a bar's end is dragged: the time it would cut in red, the time it would give back in green, the new
        edge as a bright line."""
        tr = self._trim
        if tr is None or tr.get("cuts") is None:
            return
        it, sc = tr["item"], self.win.scene
        row = next((r for r in rows if r[0] is it), None)
        if row is None:
            return
        old = sc.kept_bounds(it, tr["base"])
        k = 0 if tr["side"] == "start" else 1
        a, b = sorted((old[k], tr["t"]))
        cut = (tr["t"] > old[k]) == (k == 0)  # the edge moved inwards
        xa, xb = self._x(it.offset + a, span), self._x(it.offset + b, span)
        p.fillRect(QRectF(xa, row[1] + 1, max(1.0, xb - xa), row[2] - 2),
                   QColor(240, 90, 80, 110) if cut else QColor(110, 220, 120, 90))
        x = self._x(it.offset + tr["t"], span)
        p.setPen(QPen(QColor(255, 220, 90), 3))
        p.drawLine(QPointF(x, row[1] + 1), QPointF(x, row[1] + row[2] - 1))

    def _span(self) -> tuple[float, float]:
        lo, hi = self.win.scene.time_range()
        return lo, max(hi, lo + 0.1)

    def _x(self, t: float, span=None) -> float:
        lo, hi = span or self._span()
        w = max(1, self.width() - self.NAME_W - 10)
        return self.NAME_W + (t - lo) / (hi - lo) * w

    def _t(self, x: float) -> float:
        lo, hi = self._span()
        w = max(1, self.width() - self.NAME_W - 10)
        return lo + (x - self.NAME_W) / w * (hi - lo)

    def _layer_key(self, rows: list | None = None) -> tuple:
        """Everything the picture under the playhead depends on (rows: as _rows() laid them out).
        Motions and labels are compared as objects, not by id(): a freed label set's id can come
        back for the next one, which would look unchanged."""
        sc, sel, pal = self.win.scene, self.win.selected, self.palette()
        many = {id(x) for x in _selection_of(self.win)}  # once: this runs every frame, for every row
        rows = tuple((_Same(it), it.label, _Same(labels), it.offset, it.visible, it.color, shown.robot.duration,
                      it is sel, id(it) in many, tuple(sc.falls(it)), _Same(shown.metrics.get("_problems")),
                      _cuts(sc, it), _splits(sc, it)) for it, _y, _h, _tracks, labels in
                     (rows if rows is not None else self._rows()) for shown in (sc.shown(it),))
        return (self.width(), self.height(), self.devicePixelRatioF(), self._span(), rows, sc.view.show_problems,
                pal.color(QPalette.Base).rgba(), pal.color(QPalette.Text).rgba(), self.font().key())

    def view_key(self) -> tuple:
        """What is drawn: TimelinePanel.refresh repaints only when this changes."""
        sel, ed = self._selection(), self._edge
        rng, tr, mv = getattr(self.win, "time_range", None), self._trim, self._move
        return (self._layer_key(), self.win.scene.t, _Same(sel[2]) if sel is not None else None,
                tr.get("t") if tr is not None else None, mv.get("line") if mv is not None else None,
                (ed["preview"].start, ed["preview"].end) if ed is not None and ed.get("preview") is not None else None,
                (_Same(rng[0]), rng[1], rng[2]) if rng is not None else None)

    def paintEvent(self, _):
        rows = self._rows()
        key = self._layer_key(rows)
        if self._layer is None or self._layer[0] != key:
            dpr = self.devicePixelRatioF()
            pm = QPixmap(max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr)))
            pm.setDevicePixelRatio(dpr)
            lp = QPainter(pm)
            try:
                self._paint_layer(lp, key[3], rows)
            finally:  # a painter left open on the pixmap kills the process when the pixmap goes
                lp.end()
            self._layer = (key, pm)
        p = QPainter(self)
        p.drawPixmap(0, 0, self._layer[1])
        p.setRenderHint(QPainter.Antialiasing)
        sc, span = self.win.scene, key[3]
        p.setPen(QPen(self.palette().color(QPalette.Text), 1.5))
        p.setBrush(Qt.NoBrush)
        for it, y, _h, tracks, labels in rows:  # the segment being played in each lane: outlined
            if tracks:
                lane, dur = {t: k for k, t in enumerate(tracks)}, sc.shown(it).robot.duration
                for s in labels.at(sc.t - it.offset):
                    r = self._seg_rect(it, y, lane, s, span, dur)
                    if r is not None:
                        p.drawRect(r.adjusted(1, 1, -1, -1))
        self._paint_selection(p, rows)
        self._paint_range(p, rows, span)
        self._paint_trim(p, rows, span)
        self._paint_move(p)
        self._paint_ruler(p, span)
        x = self._x(sc.t, span)
        p.setPen(QPen(QColor(255, 150, 40), 2))
        p.drawLine(int(x), 0, int(x), self.height())

    def _paint_selection(self, p: QPainter, rows) -> None:
        """The picked segment outlined with handles on its edges; while an edge is dragged, where it would go."""
        ed = self._edge
        preview = ed.get("preview") if ed is not None else None
        r = self._selected_rect(rows, preview)
        if r is None:
            return
        hl = self.palette().color(QPalette.Highlight).lighter(140)
        if preview is not None:
            fill = QColor(hl)
            fill.setAlpha(70)
            p.fillRect(r, fill)
        p.setPen(QPen(hl, 2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        for x in (r.left(), r.right()):
            p.fillRect(QRectF(x - 2, r.top() - 1, 4, r.height() + 2), hl)

    def _paint_range(self, p: QPainter, rows, span) -> None:
        """The time range Shift+dragged on a motion (EditorWindow.time_range): filled over its row."""
        rng = getattr(self.win, "time_range", None)
        if rng is None:
            return
        it, a, b = rng
        row = next((r for r in rows if r[0] is it), None)
        if row is None:
            return
        xa, xb = self._x(it.offset + a, span), self._x(it.offset + b, span)
        r = QRectF(xa, row[1] + 1, max(2.0, xb - xa), row[2] - 2)
        c = QColor(255, 220, 90)
        fill = QColor(c)
        fill.setAlpha(70)
        p.fillRect(r, fill)
        p.setPen(QPen(c, 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)

    def _ruler_ticks(self, span):
        lo, hi = span
        step = ruler_step(hi - lo)
        t = np.ceil(lo / step) * step
        while t <= hi + 1e-9:
            yield t, self._x(t, span)
            t += step

    def _paint_ruler(self, p: QPainter, span) -> None:
        """The time ruler at the top of the part in view (the rows under it scroll, it does not)."""
        pal, top = self.palette(), self._ruler_top()
        p.fillRect(0, top, self.width(), self.RULER_H, pal.color(QPalette.Base))
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1))
        p.setFont(small)
        for t, x in self._ruler_ticks(span):
            p.setPen(pal.color(QPalette.Mid))
            p.drawLine(int(x), top + self.RULER_H - 6, int(x), top + self.RULER_H)
            p.setPen(pal.color(QPalette.Text))
            p.drawText(int(x) + 3, top + self.RULER_H - 8, f"{t:g}s")

    def _paint_layer(self, p: QPainter, span, rows: list | None = None) -> None:
        rows = rows if rows is not None else self._rows()
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.color(QPalette.Base))
        text, grid = pal.color(QPalette.Text), pal.color(QPalette.Mid)
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1))
        p.setFont(small)
        p.setPen(grid)
        for _t, x in self._ruler_ticks(span):  # the grid; the ruler's numbers are drawn over it in view
            p.drawLine(int(x), self.RULER_H - 6, int(x), self.height())
        sc, sel = self.win.scene, self.win.selected
        many = {id(x) for x in _selection_of(self.win)}
        for it, y, h, tracks, labels in rows:
            if it is sel or id(it) in many:
                p.fillRect(0, y, self.width(), h, pal.color(QPalette.Highlight).darker(250 if it is sel else 320))
            broken = labels is not None and bool(labels.error)  # its label file could not be used: say so
            p.setPen(QColor(230, 150, 60) if broken else text)
            p.drawText(QRectF(6, y, self.NAME_W - 10, self.ROW_H), Qt.AlignVCenter | Qt.AlignLeft,
                       f"⚠ {it.label}" if broken else f"{it.label} *" if getattr(labels, "edited", False) else it.label)
            dur = sc.shown(it).robot.duration
            c = QColor(*it.color)
            c.setAlpha(200 if it.visible else 70)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            x0, x1 = self._x(it.offset, span), self._x(it.offset + dur, span)
            p.drawRoundedRect(QRectF(x0, y + 4, max(2.0, x1 - x0), self.ROW_H - 8), 3, 3)
            if tracks:
                self._paint_labels(p, it, labels, y, tracks, small, span)
            if sc.view.show_problems:  # problem spans as thin strips along the bottom of the bar (retlens.problems)
                p.setPen(Qt.NoPen)
                for kind, sp in sc.problems(it).items():
                    if kind in problems.KINDS:
                        c = QColor(*problems.KINDS[kind][1])
                        c.setAlpha(235 if it.visible else 90)
                        p.setBrush(c)
                        for a, b in sp:
                            xa, xb = self._x(it.offset + a, span), self._x(it.offset + min(b, dur), span)
                            p.drawRect(QRectF(xa, y + self.ROW_H - 7, max(2.0, xb - xa), 3))
            for a, b in _cuts(sc, it):  # 시간 잘라내기: darkened and hatched over the bar and its lanes
                xa, xb = self._x(it.offset + a, span), self._x(it.offset + b, span)
                r = QRectF(xa, y + 1, max(2.0, xb - xa), h - 2)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 150))
                p.drawRect(r)
                p.setBrush(QBrush(QColor(220, 220, 220, 150), Qt.BDiagPattern))
                p.drawRect(r)
                p.setPen(QPen(QColor(240, 90, 80), 1.5))
                for x in (xa, xb):
                    p.drawLine(QPointF(x, y + 1), QPointF(x, y + h - 1))
            for t in _splits(sc, it):  # 파일 나누기: a blue dashed line over the row, a notch on the bar
                x = self._x(it.offset + t, span)
                p.setPen(QPen(QColor(*SPLIT_COLOR), 2, Qt.DashLine))
                p.drawLine(QPointF(x, y + 1), QPointF(x, y + h - 1))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(*SPLIT_COLOR))
                p.drawPolygon([QPointF(x - 5, y + 1), QPointF(x + 5, y + 1), QPointF(x, y + 7)])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(230, 40, 40))
            for ft, _cause in sc.falls(it):
                x = self._x(it.offset + ft, span)
                p.drawPolygon([QPointF(x - 4, y + 2), QPointF(x + 4, y + 2), QPointF(x, y + 9)])

    def _paint_labels(self, p: QPainter, it: Item, labels, y: int, tracks: list[str], font: QFont, span) -> None:
        """The motion's segments, one lane per track: label colors, the label written in when it fits
        (the segment being played is outlined over this by paintEvent)."""
        pal = self.palette()
        if len(tracks) > 1 or tracks[0]:  # track names under the motion's name
            p.setPen(pal.color(QPalette.PlaceholderText))
            for k, tr in enumerate(tracks):
                p.drawText(QRectF(16, y + self.ROW_H - 1 + k * self.LANE_H, self.NAME_W - 20, self.LANE_H - 3),
                           Qt.AlignVCenter | Qt.AlignLeft, tr or "-")
        fm = QFontMetrics(font)
        gap = QPen(pal.color(QPalette.Base), 1)  # a thin gap between neighbouring segments
        for s, r in self._segments(it, labels, y, tracks, span):
            c = QColor(*motion_labels.color_for(s))
            c.setAlpha(230 if it.visible else 80)
            p.setPen(gap)
            p.setBrush(c)
            p.drawRect(r)
            if r.width() > 18:
                light = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue() > 140
                p.setPen(QColor(25, 25, 25) if light else QColor(245, 245, 245))
                p.drawText(r.adjusted(4, 0, -2, 0), Qt.AlignVCenter | Qt.AlignLeft,
                           fm.elidedText(s.label, Qt.ElideRight, int(r.width()) - 6))

    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton and (self._edge is not None or self._trim is not None or
                                             (self._move is not None and self._move["moved"])):  # cancels a drag
            self._edge, self._trim, self._move, self._no_menu = None, None, None, time.monotonic()
            self.unsetCursor()
            self.update()
            return
        if e.button() != Qt.LeftButton:  # the right button opens the menu (contextMenuEvent)
            return
        if e.position().x() < self.NAME_W:  # click a name: select that motion (Ctrl: one more); drag it: move it
            row = self._row_at(e.position().y())
            if row is not None:
                if e.modifiers() & Qt.ShiftModifier and hasattr(self.win, "select_range"):
                    self.win.select_range(row[0], add=bool(e.modifiers() & Qt.ControlModifier))
                elif e.modifiers() & Qt.ControlModifier and hasattr(self.win, "toggle_select"):
                    self.win.toggle_select(row[0])
                else:
                    if row[0] not in _selection_of(self.win):
                        self.win.select(row[0])
                    else:  # one of several selected: the main one, the others stay (a drag moves this one)
                        self.win.select(row[0], many=_selection_of(self.win))
                    if hasattr(self.win, "move_motion"):
                        self._move = {"item": row[0], "y": e.position().y(), "moved": False, "to": None}
            return
        if e.modifiers() & Qt.ShiftModifier and hasattr(self.win, "set_time_range") and \
                e.position().x() >= self.NAME_W:  # Shift+drag on the bars: a time range
            row = self._row_at(e.position().y())
            if row is not None:
                t = self._motion_t(row[0], e.position().x())
                self._range = {"item": row[0], "t0": t}
                self.win.select(row[0])
                self.win.set_time_range(None)
                self.win.scene.set_playing(False)
                self.win.scene.seek(row[0].offset + t)
            return
        if getattr(self.win, "time_range", None) is not None:  # a plain click lets the range go
            self.win.set_time_range(None)
        which = self.edge_at(e.position())
        if which is not None:  # on the picked segment's edge: drag it (a click without moving still seeks)
            it, lab, seg = self._selection()
            self._edge = {"item": it, "labels": lab, "seg": seg, "which": which, "x": e.position().x(), "moved": False}
            self.win.scene.set_playing(False)
            return
        trim = self.trim_edge_at(e.position()) if hasattr(self.win, "trim_motion") else None
        if trim is not None:  # a bar's end: drag it to trim (a click without moving still seeks)
            self._trim = {"item": trim[0], "side": trim[1], "base": self.win.scene.cut_spans(trim[0]),
                          "x": e.position().x(), "moved": False}
            self.win.select(trim[0])
            self.win.scene.set_playing(False)
            return
        self._pick(e.position())
        self._drag = True
        self.win.scene.set_playing(False)
        self.win.scene.seek(self._t(e.position().x()))

    def _motion_t(self, it: Item, x: float) -> float:
        """The motion's own time under x, on its frames and inside it."""
        fps, dur = it.robot.fps, it.robot.duration
        return min(max(0.0, round((self._t(x) - it.offset) * fps) / fps), dur)

    def _pick(self, pos) -> None:
        pick = getattr(self.win, "set_label_selection", None)
        if pick is not None:
            hit = self.hit_at(pos)
            pick(hit[0] if hit is not None else None, hit[2] if hit is not None else None)

    def _drag_edge(self, e) -> None:
        """The edge follows the mouse on frames, stopping at the neighbours (a neighbour sharing the edge moves
        with it; Alt: not) and snapping to the playhead within 5 px."""
        ed, x = self._edge, e.position().x()
        if not ed["moved"] and abs(x - ed["x"]) < 3:
            return
        ed["moved"] = True
        it, seg, sc = ed["item"], ed["seg"], self.win.scene
        t = (sc.t if abs(self._x(sc.t) - x) <= 5 else self._t(x)) - it.offset
        start, end = (t, seg.end) if ed["which"] == "start" else (seg.start, t)
        new, s = motion_labels.with_bounds(ed["labels"], seg, start, end, it.robot.fps, it.robot.duration,
                                           together=not e.modifiers() & Qt.AltModifier)
        ed["new"], ed["preview"] = new, s
        v = s.start if ed["which"] == "start" else s.end
        QToolTip.showText(e.globalPosition().toPoint(), f"{'시작' if ed['which'] == 'start' else '끝'} {v:.3f} s · 프레임 "
                          f"{int(round(v * it.robot.fps))} · 길이 {s.duration:.2f} s", self)
        self.update()

    def mouseDoubleClickEvent(self, e):
        hit = self.segment_at(e.position())
        if hit is not None:  # to the segment's start
            self.win.scene.set_playing(False)
            self.win.scene.seek(hit[0].offset + hit[1].start)

    def mouseMoveEvent(self, e):
        if self._range is not None:
            it, t0 = self._range["item"], self._range["t0"]
            t = self._motion_t(it, e.position().x())
            self.win.set_time_range(it, t0, t)
            self.win.scene.seek(it.offset + t)
            a, b = min(t0, t), max(t0, t)
            QToolTip.showText(e.globalPosition().toPoint(), f"{a:.2f}–{b:.2f} s ({b - a:.2f}초) · Shift+Delete: 시간 "
                              "잘라내기", self)
        elif self._edge is not None:
            self._drag_edge(e)
        elif self._trim is not None:
            self._drag_trim(e)
        elif self._move is not None:
            self._drag_move(e)
        elif self._drag:
            self.win.scene.seek(self._t(e.position().x()))
        else:
            trim = self.trim_edge_at(e.position()) if hasattr(self.win, "trim_motion") else None
            edge = self.edge_at(e.position()) is not None or trim is not None
            if edge != (self.cursor().shape() == Qt.SizeHorCursor):
                self.setCursor(Qt.SizeHorCursor) if edge else self.unsetCursor()
            self.setToolTip((f"{trim[0].label}: 끌어서 {'시작' if trim[1] == 'start' else '끝'} 트리밍 (다른 이름으로 저장할 때 "
                             "빠짐, Ctrl+Z로 되돌림)" if trim is not None and self.edge_at(e.position()) is None else "")
                            or self._fall_at(e.position()) or self._cut_tip(e.position()) or self._label_tip(e.position()))

    def mouseReleaseEvent(self, e):
        self._drag = False
        mv, self._move = self._move, None
        if mv is not None:
            self.unsetCursor()
            if mv["moved"] and mv["to"] is not None:
                self.win.move_motion(mv["item"], mv["to"])
            elif not mv["moved"] and len(_selection_of(self.win)) > 1:  # a plain click on one of several: that one
                self.win.select(mv["item"])
            self.update()
            return
        if self._range is not None:
            self._range = None
            rng = getattr(self.win, "time_range", None)
            if rng is not None:
                self.win.status(f"{rng[0].label}: 범위 {rng[1]:.2f}–{rng[2]:.2f}s ({rng[2] - rng[1]:.2f}초) 고름 · "
                                "Shift+Delete: 시간 잘라내기, 우클릭 > 시간 잘라내기·나누기", 8000)
            return
        tr, self._trim = self._trim, None
        if tr is not None:
            if not tr["moved"]:  # a click on the end: seek there, like a click anywhere
                self.win.scene.seek(self._t(e.position().x()))
            elif tr.get("cuts") is not None:
                self.win.trim_motion(tr["item"], tr["side"], tr["t"], tr["base"])
            self.update()
            return
        ed, self._edge = self._edge, None
        if ed is None:
            return
        if not ed["moved"]:  # a click on the edge: seek there, like a click anywhere
            self.win.scene.seek(self._t(e.position().x()))
        elif ed.get("new") is not None and ed["new"] is not ed["labels"]:
            self.win.edit_labels(ed["item"], ed["labels"], (ed["new"], ed["preview"]),
                                 "구간 시작 옮기기" if ed["which"] == "start" else "구간 끝 옮기기", before=ed["seg"])
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and (self._edge is not None or self._trim is not None or self._move is not None):
            self._edge = self._trim = self._move = None
            self.unsetCursor()
            self.update()
            return
        if e.key() == Qt.Key_Escape and getattr(self.win, "time_range", None) is not None:
            self.win.set_time_range(None)
            return
        super().keyPressEvent(e)

    def contextMenuEvent(self, e):
        if time.monotonic() - self._no_menu < 1.0:
            self._no_menu = 0.0
            return
        row = self._row_at(e.pos().y())
        m = QMenu(self)
        if row is not None:
            it, win = row[0], self.win
            hit = self.hit_at(e.pos()) if e.pos().x() >= self.NAME_W else None
            lane = self.lane_at(e.pos())
            if hit is not None and hasattr(win, "label_menu"):  # a segment: its edits first
                win.set_label_selection(hit[0], hit[2])
                win.label_menu(m, hit[0], hit[2])
                m.addSeparator()
            else:
                win.select(it)
                if lane is not None and e.pos().x() >= self.NAME_W and hasattr(win, "label_add"):  # a gap in a lane
                    t = self._t(e.pos().x()) - it.offset
                    m.addAction(f"여기에 구간 추가... ({lane[1] or '라벨'} {t:.2f} s)", lambda: win.label_add(it, lane[1], t))
                    m.addSeparator()
            win.motion_menu(m, it)
        elif getattr(self.win, "a_show_problems", None) is not None:  # the ruler or below the rows
            m.addAction(self.win.a_show_problems)
        if not m.isEmpty():
            m.exec(e.globalPos())

    def _label_tip(self, pos) -> str:
        hit = self.segment_at(pos)
        if hit is not None:
            return segment_text(*hit)
        row = self._row_at(pos.y())
        labels = row[4] if row is not None else None
        if pos.x() < self.NAME_W and labels is not None and labels.error:
            return f"라벨 파일을 쓰지 못함: {labels.error}"
        if pos.x() < self.NAME_W and row is not None and hasattr(self.win, "move_motion"):
            return f"{row[0].label}\n위아래로 끌어 순서 바꾸기 (3D 뷰의 줄도 이 순서) · Ctrl+클릭: 여러 개 고르기"
        return ""

    def _cut_tip(self, pos) -> str:
        """Over a cut span: what it is and what takes it back."""
        row = self._row_at(pos.y())
        if row is None or pos.x() < self.NAME_W:
            return ""
        it = row[0]
        t = self._t(pos.x()) - it.offset
        for st in _splits(self.win.scene, it):
            if abs(self._x(it.offset + st) - pos.x()) < 5:
                return (f"{it.label}: 파일 나누기 {st:.2f}s. 다른 이름으로 저장할 때 여기서 파일이 나뉩니다 "
                        "(되돌리기: Ctrl+Z, 우클릭 > 시간 잘라내기·나누기)")
        for a, b in _cuts(self.win.scene, it):
            if a <= t < b:
                return (f"{it.label}: 잘라낸 시간 {a:.2f}–{b:.2f}s ({b - a:.2f}초). 다른 이름으로 저장할 때 빠집니다 "
                        "(되돌리기: Ctrl+Z, 우클릭 > 시간 잘라내기 > 모두 취소)")
        return ""

    def _fall_at(self, pos) -> str:
        row = self._row_at(pos.y())
        if row is None or pos.y() > row[1] + self.ROW_H:  # falls are marked on the motion's bar
            return ""
        it, sc = row[0], self.win.scene
        for ft, cause in sc.falls(it):
            if abs(self._x(it.offset + ft) - pos.x()) < 6:  # its first cause with the numbers (MuJoCo: and the rule)
                tip = getattr(sc, "fall_tip_at", None)
                return f"{it.label}: " + (tip(it, ft) if tip is not None else f"넘어짐 {ft:.2f}s · {cause}")
        if sc.view.show_problems:  # the problem strips under the mouse
            lo, hi = self._span()
            px = (hi - lo) / max(1, self.width() - self.NAME_W - 10)
            t = self._t(pos.x()) - it.offset
            here = [f"{PROBLEM_NAMES[k]} {a:.2f}–{b:.2f}s" for k, sp in sc.problems(it).items() if k in problems.KINDS
                    for a, b in sp if a - 2 * px <= t <= b + 2 * px]
            if here:
                return f"{it.label}: " + ", ".join(here) + "  (N / Shift+N: 다음 / 이전 문제)"
        return ""


class TimelinePanel(QWidget):
    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        sc = win.scene
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        bar = QHBoxLayout()
        st = self.style()

        def tool(tip, fn, icon=None, text=""):
            b = QToolButton()
            if icon is not None:
                b.setIcon(st.standardIcon(icon))
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(fn)
            bar.addWidget(b)
            return b

        tool("처음으로 (Home)", lambda: sc.seek(0.0), QStyle.SP_MediaSkipBackward)
        tool("이전 프레임 (←)", lambda: sc.step(-1), QStyle.SP_MediaSeekBackward)
        self.play = tool("재생 / 일시정지 (Space)", sc.toggle_play, QStyle.SP_MediaPlay)
        tool("다음 프레임 (→)", lambda: sc.step(1), QStyle.SP_MediaSeekForward)
        bar.addSpacing(6)
        # problem spans (retlens.problems): the window's goto_problem, looked up when clicked
        tool("이전 문제로 (Shift+N)", lambda: self.win.goto_problem(-1), text="◀ 문제")
        tool("다음 문제로 (N): 발 미끄러짐·바닥 관통·스윙 발 바닥 근접·자기 충돌·관절 한계·마커 공백·넘어짐",
             lambda: self.win.goto_problem(1), text="문제 ▶")
        bar.addSpacing(6)
        self.time = QLabel()
        self.time.setMinimumWidth(110)
        bar.addWidget(self.time)
        self.now = QLabel()  # the selected motion's label(s) at the playhead
        self.now.setToolTip("고른 모션의 지금 구간 라벨")
        self.now.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bar.addWidget(self.now, 1)
        self.speed = QComboBox()  # follows the scene (the API sets it too)
        self.speed.setToolTip("재생 속도")
        for v in SPEEDS:
            self.speed.addItem(f"{v:g}x", v)
        self.speed.activated.connect(lambda i: setattr(sc.view, "speed", float(self.speed.itemData(i))))
        bar.addWidget(self.speed)
        self.loop = QCheckBox("반복")
        self.loop.setChecked(sc.view.loop)
        self.loop.toggled.connect(lambda on: setattr(sc.view, "loop", on))
        bar.addWidget(self.loop)
        lay.addLayout(bar)
        # 유형별 재생: the segments of one label, one after another (MotionScene.play_segments); shown while
        # an open motion has labels
        self.seg_row = QWidget()
        seg = QHBoxLayout(self.seg_row)
        seg.setContentsMargins(0, 0, 0, 0)
        seg.addWidget(QLabel("라벨 구간"))
        self.seg_box = QComboBox()
        self.seg_box.setMinimumWidth(160)
        self.seg_box.setToolTip("열린 모션들의 라벨(라벨 파일·자동 라벨)을 '트랙: 라벨'별로 모은 목록. 고르면 그 구간들만 "
                                "차례로 봅니다")
        self.seg_box.activated.connect(lambda _i: self._seg_restart())
        seg.addWidget(self.seg_box, 1)
        self.seg_prev = QToolButton()
        self.seg_prev.setText("◀")
        self.seg_prev.setToolTip("이전 라벨 구간")
        self.seg_prev.clicked.connect(lambda: self._seg_step(-1))
        self.seg_next = QToolButton()
        self.seg_next.setText("▶")
        self.seg_next.setToolTip("다음 라벨 구간")
        self.seg_next.clicked.connect(lambda: self._seg_step(1))
        self.seg_play = QPushButton("이어 재생")
        self.seg_play.setCheckable(True)
        self.seg_play.setToolTip("고른 라벨의 구간을 처음부터 끝까지 차례로 재생합니다(반복이 켜져 있으면 다시 처음으로)")
        self.seg_play.toggled.connect(self._seg_toggle)
        self.seg_solo = QCheckBox("그 모션만")
        self.seg_solo.setToolTip("구간을 보는 동안 그 구간의 모션만 보이게 합니다(끝나면 원래대로)")
        self.seg_solo.toggled.connect(lambda _on: self._seg_restart(keep=True))
        self.seg_info = QLabel()
        self.seg_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for w in (self.seg_prev, self.seg_next, self.seg_play, self.seg_solo):
            seg.addWidget(w)
        seg.addWidget(self.seg_info, 1)
        self.seg_row.setVisible(False)
        lay.addWidget(self.seg_row)
        self._cat_key = None  # what the label list was built from
        self._speed = None  # the speed the box shows
        self.tracks = TimelineTracks(win)
        # label lanes make the rows taller: they scroll, instead of the timeline pushing the 3D view smaller
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.tracks)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(TimelineTracks.RULER_H + 2 * TimelineTracks.ROW_H + 4)
        self.scroll.verticalScrollBar().valueChanged.connect(lambda _: self.tracks.update())  # the ruler stays on top
        lay.addWidget(self.scroll, 1)
        self._view = None  # tracks.view_key() last drawn
        self._playing = None  # the play button's icon shows this

    def refresh(self) -> None:
        """Called every GUI tick (EditorWindow._tick): widgets are touched only when what they show changed."""
        sc = self.win.scene
        lo, hi = sc.time_range()
        text = f"{sc.t:6.2f} / {hi:.2f} s"
        it = self.win.selected
        if self.time.text() != text:
            self.time.setText(text)
        tip = (f"{it.label}: 프레임 {int(round((sc.t - it.offset) * it.robot.fps))}" if it is not None
               else "모션을 고르면 그 모션의 프레임이 나옵니다")
        if self.time.toolTip() != tip:  # the selected motion's own frame (its offset and fps)
            self.time.setToolTip(tip)
        if self._speed != sc.view.speed:  # the API may set a speed the list does not have
            self._speed = sc.view.speed
            i = self.speed.findData(sc.view.speed)
            if i < 0:
                self.speed.addItem(f"{sc.view.speed:g}x", sc.view.speed)
                i = self.speed.count() - 1
            self.speed.setCurrentIndex(i)
        if self.loop.isChecked() != sc.view.loop:
            self.loop.blockSignals(True)
            self.loop.setChecked(sc.view.loop)
            self.loop.blockSignals(False)
        now = ""
        labels = it.labels if it is not None else None  # read once: other threads replace it
        if labels is not None and labels.segments:
            local = sc.t - it.offset
            now = ("(범위 밖)" if not 0.0 <= local <= sc.shown(it).robot.duration else
                   labels.text_at(local) or "(라벨 없는 구간)")
        if self.now.text() != now:
            self.now.setText(now)
        if self._playing != sc.playing:  # setIcon repaints the button and lays out the bar again
            self._playing = sc.playing
            self.play.setIcon(self.style().standardIcon(QStyle.SP_MediaPause if sc.playing else QStyle.SP_MediaPlay))
        view = self.tracks.view_key()
        if view != self._view:  # refreshed every frame: repainted only when something moved or changed
            self._view = view
            self.tracks.update()
        self._seg_refresh()

    # ---------------------------------------------------------------- 유형별 재생
    def _seg_key(self) -> str | None:
        return self.seg_box.currentData()

    def _seg_refresh(self) -> None:
        sc = self.win.scene
        key = tuple((_Same(it), _Same(it.labels)) for it in list(sc.items))  # objects: labels are replaced, not changed
        if key != self._cat_key:  # the motions or their labels changed: the list again (not every frame)
            self._cat_key = key
            cur = self._seg_key()
            self.seg_box.blockSignals(True)
            self.seg_box.clear()
            for c in sc.label_catalog():
                self.seg_box.addItem(f"{c['key']} · {c['segments']}개", c["key"])
                self.seg_box.setItemData(self.seg_box.count() - 1, f"구간 {c['segments']}개 · {c['seconds']:.0f}초 · "
                                         f"모션 {len(c['motions'])}개", Qt.ToolTipRole)
            i = self.seg_box.findData(cur)
            self.seg_box.setCurrentIndex(max(i, 0))
            self.seg_box.blockSignals(False)
            self.seg_row.setVisible(self.seg_box.count() > 0)
        on = self._seg_key() is not None
        for w in (self.seg_prev, self.seg_next, self.seg_play, self.seg_solo):
            if w.isEnabled() != on:
                w.setEnabled(on)
        st = sc.playlist_state()
        if self.seg_play.isChecked() != (st is not None):
            self.seg_play.blockSignals(True)
            self.seg_play.setChecked(st is not None)
            self.seg_play.blockSignals(False)
        text = "" if st is None else f"{st['index'] + 1}/{st['count']} · {st['id']} {st['start_s']:.2f}–{st['end_s']:.2f}s"
        if self.seg_info.text() != text:
            self.seg_info.setText(text)

    def _seg_toggle(self, on: bool) -> None:
        sc = self.win.scene
        if not on:
            sc.stop_segments()
            sc.set_playing(False)
            return
        key = self._seg_key()
        if key is None or not sc.play_segments(key, solo=self.seg_solo.isChecked()):
            self.seg_play.setChecked(False)

    def _seg_step(self, direction: int) -> None:
        sc = self.win.scene
        if sc.playlist is None or sc.playlist["key"] != self._seg_key():
            key = self._seg_key()
            if key is None or not sc.play_segments(key, solo=self.seg_solo.isChecked(), play=False):
                return
            if direction < 0:
                sc.step_segment(-1)  # from the first one back round to the last
            return
        sc.step_segment(direction)

    def _seg_restart(self, keep: bool = False) -> None:
        """Another label (or solo turned on / off) while segments play: play that one from its first segment
        (keep: the same position)."""
        sc = self.win.scene
        st = sc.playlist_state()
        if st is None:
            return
        playing, index = sc.playing, st["index"]
        if sc.play_segments(self._seg_key(), solo=self.seg_solo.isChecked(), play=playing) and keep:
            sc.step_segment(index)

    def relayout(self) -> None:
        self.tracks.updateGeometry()
        self.tracks.setMinimumHeight(self.tracks.sizeHint().height())


# ------------------------------------------------------------------------------ project browser
class ProjectPanel(QWidget):
    """Data folders on the left, motion files (with CMU descriptions) on the right."""

    def __init__(self, win: "EditorWindow", roots):
        super().__init__()
        self.win = win
        self._fixed_roots = list(roots) if roots else None  # --library; else the 환경 설정 folders
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("이름·동작 검색 (예: 143_11, walk)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._fill_files)
        top.addWidget(self.search, 1)
        add = QPushButton("추가")
        add.setToolTip("선택한 파일을 씬에 추가 (두 번 클릭이나 끌어다 놓기도 됨). 다른 폴더의 파일은 파일 > 열기 (Ctrl+O)")
        add.clicked.connect(self._add_selected)
        top.addWidget(add)
        again = QToolButton()
        again.setIcon(self.style().standardIcon(QStyle.SP_BrowserReload))
        again.setToolTip("폴더 다시 읽기 (모션 폴더는 환경 설정에서 정합니다)")
        again.setAutoRaise(True)
        again.clicked.connect(self.reload)
        top.addWidget(again)
        lay.addLayout(top)
        split = QSplitter()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["폴더", "파일"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.itemSelectionChanged.connect(self._fill_files)
        self.tree.currentItemChanged.connect(lambda cur, _prev: cur is not None and self.win.settings.setValue(
            layout_key("project/folder"), cur.data(0, Qt.UserRole)))
        split.addWidget(self.tree)
        self.files = QTableWidget(0, 3)
        self.files.setHorizontalHeaderLabels(["이름", "설명", "폴더"])
        self.files.horizontalHeaderItem(1).setToolTip("CMU 동작 설명 (CMU 모션이 아니면 숨김)")
        self.files.verticalHeader().setVisible(False)
        self.files.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.files.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.files.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.files.cellDoubleClicked.connect(lambda r, c: self._add_row(r))
        self.files.setDragEnabled(True)
        split.addWidget(self.files)
        split.setSizes([260, 700])
        lay.addWidget(split, 1)
        self._library: dict[str, list[str]] = {}
        self.reload()

    @property
    def roots(self) -> list[str]:
        return self._fixed_roots or settings.library_dirs()

    def reload(self) -> None:
        self._library = library_files(self.roots)
        self.tree.clear()
        nodes: dict[str, QTreeWidgetItem] = {}
        for folder, paths in self._library.items():
            parts = folder.split("/")
            parent = None
            for k in range(1, len(parts) + 1):
                key = "/".join(parts[:k])
                if key not in nodes:
                    node = QTreeWidgetItem([parts[k - 1], ""])
                    node.setData(0, Qt.UserRole, key)
                    (parent.addChild(node) if parent else self.tree.addTopLevelItem(node))
                    nodes[key] = node
                parent = nodes[key]
            nodes[folder].setText(1, str(len(paths)))
        for key, node in nodes.items():
            if key.count("/") <= 1:
                node.setExpanded(True)
        last = self.win.settings.value(layout_key("project/folder"), "")  # where the user was last time
        start = nodes.get(last) or nodes.get("data/raw/cmu_bvh") or next(iter(nodes.values()), None)
        if start is not None:
            self.tree.blockSignals(True)  # keep the remembered folder: this is not the user's pick
            self.tree.setCurrentItem(start)
            self.tree.blockSignals(False)
        self._fill_files()

    def _paths_in(self, key: str) -> list[str]:
        return [p for folder, ps in self._library.items() if folder == key or folder.startswith(key + "/") for p in ps]

    def _fill_files(self) -> None:
        q = self.search.text().strip().lower()
        cap = 500 if q else 2000
        if q:
            all_paths = [p for ps in self._library.values() for p in ps]
            hits = [p for p in all_paths if q in os.path.basename(p).lower() or q in cmu_labels.label_for(p).lower()]
            hits.sort(key=lambda p: not os.path.basename(p).lower().startswith(q))
            found = hits
        else:
            cur = self.tree.currentItem()
            found = self._paths_in(cur.data(0, Qt.UserRole)) if cur else []
        paths = found[:cap]
        self.search.setToolTip(f"{len(found)}개 중 {cap}개만 보입니다. 더 좁혀 검색하세요" if len(found) > cap else "")
        self.files.setRowCount(len(paths))
        descs, folders = [], set()
        for r, p in enumerate(paths):
            name = QTableWidgetItem(os.path.basename(p))
            name.setData(Qt.UserRole, p)
            name.setToolTip(rel(p))
            self.files.setItem(r, 0, name)
            descs.append(cmu_labels.label_for(p))
            self.files.setItem(r, 1, QTableWidgetItem(descs[-1]))
            folder = rel(os.path.dirname(p)).replace(os.sep, "/")
            folders.add(folder)
            self.files.setItem(r, 2, QTableWidgetItem(folder))
        self.files.setColumnHidden(1, not any(descs))  # only CMU motions have descriptions
        head = self.files.horizontalHeader()  # the widest visible column takes the room
        head.setSectionResizeMode(0, QHeaderView.Interactive if any(descs) else QHeaderView.Stretch)
        self.files.setColumnHidden(2, len(folders) <= 1)  # all from the folder picked on the left
        self.files.resizeColumnToContents(0)

    def _add_row(self, r: int) -> None:
        it = self.files.item(r, 0)
        if it is not None:
            self.win.add_paths([it.data(Qt.UserRole)])

    def _add_selected(self) -> None:
        rows = sorted({i.row() for i in self.files.selectedIndexes()})
        self.win.add_paths([self.files.item(r, 0).data(Qt.UserRole) for r in rows])


# ------------------------------------------------------------------------------ analysis
FOLLOW_SPANS = (("따라가기 끔", 0.0), ("5초 따라가기", 5.0), ("10초 따라가기", 10.0), ("30초 따라가기", 30.0),
                ("전체 보기", -1.0))  # 분석 graph: seconds shown around the playhead


def nice_step(span: float, max_ticks: int = 8) -> float:
    raw = max(span, 1e-9) / max_ticks
    mag = 10 ** np.floor(np.log10(raw))
    return float(next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw))


class LinePlot(QWidget):
    """Light, fast curve plot (QPainter): drag to pan the time axis, wheel to zoom,
    double-click to ask for following the playhead again. matplotlib took ~100 ms a
    redraw on the GUI thread, which stalled the window (and the 3D view) while playing."""
    panned = Signal()  # the user moved / zoomed the view
    follow_requested = Signal()
    L, R, T, B = 52, 10, 22, 24  # margins

    def __init__(self):
        super().__init__()
        self.series: list[tuple[str, QColor, np.ndarray, np.ndarray]] = []
        self.title = ""
        self.x0, self.x1 = 0.0, 1.0
        self.head = 0.0
        self._ylim = (0.0, 1.0)
        self._drag = None
        self.setMinimumSize(240, 140)
        self.setToolTip("끌기: 시간축 이동 · 휠: 확대/축소 · 두 번 클릭: 타임라인 따라가기")

    def set_data(self, series, title: str) -> None:
        self.series, self.title = series, title
        ys = [y[np.isfinite(y)] for _, _, _, y in series if len(y)]
        ys = [y for y in ys if len(y)]
        lo, hi = (min(float(y.min()) for y in ys), max(float(y.max()) for y in ys)) if ys else (0.0, 1.0)
        pad = 0.06 * max(hi - lo, 1e-3)
        self._ylim = (lo - pad, hi + pad)
        self.update()

    def set_view(self, x0: float, x1: float, head: float) -> None:
        self.x0, self.x1, self.head = float(x0), float(max(x1, x0 + 1e-3)), float(head)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(self.L, self.T, max(1, self.width() - self.L - self.R), max(1, self.height() - self.T - self.B))

    def paintEvent(self, _):
        p = QPainter(self)
        pal = self.palette()
        text, grid = pal.color(QPalette.Text), pal.color(QPalette.Mid)
        p.fillRect(self.rect(), pal.color(QPalette.Window))
        r = self._plot_rect()
        p.fillRect(r, pal.color(QPalette.Base))
        y0, y1 = self._ylim
        sx = r.width() / (self.x1 - self.x0)
        sy = r.height() / (y1 - y0)

        def X(t):
            return r.left() + (t - self.x0) * sx

        def Y(v):
            return r.bottom() - (v - y0) * sy

        small = QFont(self.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1))
        p.setFont(small)
        for v in np.arange(np.ceil(self.x0 / (s := nice_step(self.x1 - self.x0))) * s, self.x1 + 1e-9, s):
            x = X(v)
            p.setPen(QPen(grid, 1, Qt.DotLine))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(text)
            p.drawText(QRectF(x - 30, r.bottom() + 2, 60, self.B - 4), Qt.AlignHCenter | Qt.AlignTop, f"{v:g}")
        for v in np.arange(np.ceil(y0 / (s := nice_step(y1 - y0, 5))) * s, y1 + 1e-9, s):
            y = Y(v)
            p.setPen(QPen(grid, 1, Qt.DotLine))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(text)
            p.drawText(QRectF(0, y - 8, self.L - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.3g}")
        p.drawText(QRectF(r.left(), 2, r.width(), self.T - 4), Qt.AlignHCenter | Qt.AlignVCenter, self.title)
        p.save()
        p.setClipRect(r)
        p.setRenderHint(QPainter.Antialiasing)
        for _, color, tt, y in self.series:
            if len(tt) < 2:
                continue
            i0, i1 = np.searchsorted(tt, [self.x0, self.x1])
            i0, i1 = max(0, i0 - 1), min(len(tt), i1 + 1)
            step = max(1, (i1 - i0) // max(1, int(r.width())))  # about one point per pixel
            xs, ys = X(tt[i0:i1:step]), Y(y[i0:i1:step])
            ok = np.isfinite(ys)
            p.setPen(QPen(color, 1.6))
            p.drawPolyline([QPointF(a, b) for a, b in zip(xs[ok], ys[ok])])
        p.setPen(QPen(QColor(255, 150, 40), 1.4, Qt.DashLine))
        hx = X(self.head)
        p.drawLine(QPointF(hx, r.top()), QPointF(hx, r.bottom()))
        p.restore()
        p.setPen(grid)
        p.drawRect(r)
        if self.series:  # legend, top right
            fm = p.fontMetrics()
            w = max(fm.horizontalAdvance(n) for n, *_ in self.series) + 26
            h = fm.height() * len(self.series) + 6
            box = QRectF(r.right() - w - 4, r.top() + 4, w, h)
            bg = pal.color(QPalette.Base)
            bg.setAlpha(200)
            p.fillRect(box, bg)
            for k, (name, color, *_rest) in enumerate(self.series):
                yy = box.top() + 3 + k * fm.height() + fm.height() / 2
                p.setPen(QPen(color, 2))
                p.drawLine(QPointF(box.left() + 4, yy), QPointF(box.left() + 18, yy))
                p.setPen(text)
                p.drawText(QPointF(box.left() + 22, yy + fm.ascent() / 2 - 1), name)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag = (e.position().x(), self.x0, self.x1)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        x, a, b = self._drag
        dx = (e.position().x() - x) / self._plot_rect().width() * (b - a)
        if abs(e.position().x() - x) > 2:
            self.panned.emit()
            self.set_view(a - dx, b - dx, self.head)

    def mouseReleaseEvent(self, _):
        self._drag = None

    def mouseDoubleClickEvent(self, _):
        self.follow_requested.emit()

    def wheelEvent(self, e):
        r = self._plot_rect()
        factor = 0.8 if e.angleDelta().y() > 0 else 1.25
        t = self.x0 + (e.position().x() - r.left()) / r.width() * (self.x1 - self.x0)
        self.panned.emit()
        self.set_view(t - (t - self.x0) * factor, t + (self.x1 - t) * factor, self.head)


class AnalysisPanel(QWidget):
    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("기준"))
        self.ref = QComboBox()
        self.ref.currentIndexChanged.connect(lambda _: self.win.refresh_analysis())
        bar.addWidget(self.ref, 1)
        self.align_btn = QPushButton("기준에 시간 자동 정렬")
        self.align_btn.setToolTip("다른 모션들의 시간 오프셋을 다리 관절각 차이가 가장 작아지게 맞춥니다")
        self.align_btn.clicked.connect(self._align)
        bar.addWidget(self.align_btn)
        bar.addWidget(QLabel("그래프"))
        self.key = QComboBox()
        self.key.currentIndexChanged.connect(lambda _: self.rebuild_chart())
        bar.addWidget(self.key, 1)
        self.follow = QComboBox()  # how much of the timeline the graph shows around the playhead (0: off)
        for text, span in FOLLOW_SPANS:
            self.follow.addItem(text, span)
        self.follow.setCurrentIndex(self.follow.findData(10.0))
        self.follow.setToolTip("그래프가 재생 위치를 가운데에 두고 따라가며 보일 길이. 그래프를 끌거나 휠로 확대·축소하면 "
                               "'따라가기 끔'이 되고, 두 번 클릭하면 다시 따라갑니다")
        self.follow.currentIndexChanged.connect(lambda _: self.update_view(force=True))
        self._follow_last = 10.0  # what double-clicking the graph goes back to
        bar.addWidget(self.follow)
        bar.addWidget(help_button("지표 설명", metric_help_html()))
        lay.addLayout(bar)
        split = QSplitter()
        self.plot = LinePlot()
        self.plot.panned.connect(self._stop_following)
        self.plot.follow_requested.connect(lambda: self.follow.setCurrentIndex(self.follow.findData(self._follow_last)))
        split.addWidget(self.plot)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setMaximumSectionSize(150)  # long verdicts are shortened, full text in tooltips
        rl.addWidget(self.table, 1)
        split.addWidget(right)
        split.setSizes([600, 500])
        lay.addWidget(split, 1)
        self._shown_t = None

    def showing(self) -> bool:
        """On screen (not behind another tab, not closed): only then is the chart redrawn."""
        return self.isVisible() and not self.visibleRegion().isEmpty()

    def _stop_following(self) -> None:
        span = self.follow.currentData()
        if span != 0.0:
            self._follow_last = span
            self.follow.setCurrentIndex(self.follow.findData(0.0))

    def ref_item(self) -> Item | None:
        key = self.ref.currentData()
        return self.win.item_by_id(key) if key is not None else None

    def refresh_lists(self) -> None:
        sc = self.win.scene
        cur_ref, cur_key = self.ref.currentData(), self.key.currentText()
        self.ref.blockSignals(True)
        self.ref.clear()
        for it in sc.items:
            self.ref.addItem(color_icon(it.color), it.label, id(it))
        i = self.ref.findData(cur_ref)
        self.ref.setCurrentIndex(i if i >= 0 else 0)
        self.ref.blockSignals(False)
        self.align_btn.setEnabled(len(sc.items) > 1)
        keys = sc.graph_keys()
        self.key.blockSignals(True)
        self.key.clear()
        self.key.addItems(keys)
        self.key.setCurrentText(cur_key if cur_key in keys else next((k for k in keys if "left_knee" in k), keys[0]))
        self.key.blockSignals(False)

    def _align(self) -> None:
        ref = self.ref_item()
        if ref is not None:
            notes = self.win.scene.auto_align(ref)
            self.win.status("시간 정렬: " + "; ".join(notes), 8000)

    def update_table(self) -> None:
        names, cols = self.win.scene.metric_table(self.ref_item())
        self.table.clear()
        self.table.setRowCount(len(names))
        self.table.setColumnCount(len(cols))
        self.table.setVerticalHeaderLabels(names)
        for r, n in enumerate(names):  # what each row measures, on hover
            self.table.verticalHeaderItem(r).setToolTip(metric_tip(n))
        stems = [it.label.split("/")[-1] for it, _v in cols]  # '02_01'; the folder too when two share a name
        for c, (it, vals) in enumerate(cols):
            head = QTableWidgetItem(f"■ {short_text(stems[c] if stems.count(stems[c]) == 1 else it.label, 16)}")
            head.setForeground(QBrush(QColor(*it.color)))
            head.setToolTip(f"{it.label} ({it.kind})")
            self.table.setHorizontalHeaderItem(c, head)
            for r, v in enumerate(vals):
                cell = QTableWidgetItem(short_text(str(v)))
                cell.setToolTip(str(v))  # full text, also when the column is too narrow and Qt elides it
                cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, cell)
        for r, n in enumerate(names):  # rows that say nothing here: no motion has the value, all kinematic, no reference
            vals = {str(v[r]) for _it, v in cols}
            self.table.setRowHidden(r, n not in METRIC_SECTIONS and (
                vals <= {"-", ""} or (n == "재생 방식" and vals == {"기구학"}) or ("RMSE" in n and len(cols) < 2)))
        style_metric_sections(self.table, names, len(cols))
        self.table.resizeColumnsToContents()

    # ---------------------------------------------------------------- chart
    def rebuild_chart(self) -> None:
        """New curves (each motion in full; following only moves the x range)."""
        key = self.key.currentText()
        if not key:
            return
        series = [(it.label, QColor(*it.color), tt, y) for it, tt, y in self.win.scene.series(key, 0.0) if len(tt)]
        self.plot.set_data(series, key if key in GRAPH_FIXED else f"{key} [°]")
        self.update_view(force=True)

    def refresh_content(self) -> None:
        """Table and chart made again (a motion changed); while the tab is off screen only marked, and made when it
        is on screen again (update_view, every tick): with many motions each table is many full-clip RMSEs."""
        if self.showing():
            self._stale = False
            self.update_table()
            self.rebuild_chart()
        else:
            self._stale = True

    def update_view(self, force: bool = False) -> None:
        """Move the playhead, and the time range too while following; skipped while off screen."""
        if not (force or self.showing()):
            return
        if getattr(self, "_stale", False):
            self.refresh_content()
            return
        sc = self.win.scene
        if not force and sc.t == self._shown_t:
            return
        self._shown_t = sc.t
        span = self.follow.currentData()
        if span:  # following: the span around the playhead (-1: the whole timeline)
            lo, hi = (sc.t - span / 2, sc.t + span / 2) if span > 0 else sc.time_range()
        else:  # where the user dragged / zoomed to
            lo, hi = self.plot.x0, self.plot.x1
        self.plot.set_view(lo, hi, sc.t)


# ------------------------------------------------------------------------------ overlay comparison
REGION_COLORS = {"전체 (부위 평균)": QColor(235, 235, 240), "몸통·머리": QColor(160, 160, 175), "왼팔": QColor(90, 170, 255),
                 "오른팔": QColor(255, 120, 90), "왼다리": QColor(80, 205, 140), "오른다리": QColor(235, 195, 60)}
COMPARE_HELP = [
    ("맞춤", "대상(B)의 골반을 기준(A)의 골반 위치로 옮깁니다. '방향도 맞춤'을 켜면 골반이 향한 방향(수직축 회전)도 "
           "A에 맞춥니다. 걸어간 경로·방향의 차이는 빠지고 자세의 차이만 남습니다."),
    ("색", "A는 회색 반투명으로 그립니다. B는 A와의 거리가 허용 오차를 넘는 부위만 그리고, 노랑(허용 오차) → 주황(2배) → "
          "빨강(3배 이상)으로 칠합니다. 회색만 보이는 곳은 두 모션이 겹치는 곳이고, 색이 칠해진 B 부위 옆의 회색이 A가 있던 자리입니다."),
    ("부위 차이", "로봇 부품(고정 관절로 붙은 링크 묶음, G1은 30개)마다 중심과 바깥쪽 점 12개를 두 자세에서 비교한 평균 거리(cm)."),
    ("그래프·표", "둘이 함께 재생되는 구간의 시간에 따른 차이입니다. '전체'는 부품 평균, 부위별 선은 그 부위에서 가장 많이 벗어난 "
               "부품입니다. 표는 부위별 평균·최대·최대 시각·허용 오차를 넘은 시간 비율이고, 행을 두 번 클릭하면 그 시각으로 갑니다."),
    ("시간·물리", "모션별 시간 오프셋과 물리 모드(시뮬레이션 결과)를 그대로 따릅니다. 분석 탭의 '기준에 시간 자동 정렬'로 "
               "시간을 먼저 맞추면 비교가 정확해집니다."),
]


def compare_help_html() -> str:
    rows = "".join(f"<tr><td style='padding-right:12px' nowrap><b>{escape(n)}</b></td><td>{escape(d)}</td></tr>"
                   for n, d in COMPARE_HELP)
    return f"<table width='560' cellspacing='0' cellpadding='3'>{rows}</table>"


class DiffLegend(QWidget):
    """Colour key of the overlay comparison: grey ghost = overlapping, yellow -> red = how far B is off."""

    def __init__(self):
        super().__init__()
        self.tol = 3.0
        self.setMinimumSize(420, 26)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_tol(self, tol: float) -> None:
        self.tol = tol
        self.update()

    def paintEvent(self, _):
        from PySide6.QtGui import QLinearGradient

        from .scene import DIFF_COLORS, GHOST_COLOR

        p = QPainter(self)
        p.setPen(self.palette().color(QPalette.Text))
        fm = p.fontMetrics()
        h = self.height()
        x = 0
        ghost = QColor(*GHOST_COLOR)
        ghost.setAlpha(120)
        p.fillRect(QRectF(x, 5, 16, h - 10), ghost)
        x += 20
        text = f"겹침 (A, {self.tol:g} cm 이내)"
        p.drawText(QPointF(x, h / 2 + fm.ascent() / 2 - 1), text)
        x += fm.horizontalAdvance(text) + 14
        w = 150
        g = QLinearGradient(x, 0, x + w, 0)
        for stop, c in zip((0.0, 0.5, 1.0), DIFF_COLORS):
            g.setColorAt(stop, QColor(*c))
        p.fillRect(QRectF(x, 5, w, h - 10), g)
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1))
        p.setFont(small)
        p.setPen(QColor(20, 20, 20))
        for frac, k in ((0.02, 1), (0.5, 2), (0.98, 3)):
            label = f"{k * self.tol:g}" + ("+" if k == 3 else "")
            tw = p.fontMetrics().horizontalAdvance(label)
            p.drawText(QPointF(x + frac * w - frac * tw, h / 2 + p.fontMetrics().ascent() / 2 - 1), label)
        p.setPen(self.palette().color(QPalette.Text))
        p.setFont(self.font())
        p.drawText(QPointF(x + w + 6, h / 2 + fm.ascent() / 2 - 1), "cm 벗어남 (B)")


class ComparePanel(QWidget):
    """겹쳐 비교 (overlay comparison): B on A's pelvis, A a translucent ghost, B's parts that are
    off by more than the tolerance coloured; the difference over time and per body region."""

    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.toggle = QPushButton("겹쳐 비교")
        self.toggle.setCheckable(True)
        self.toggle.setStyleSheet("QPushButton:checked { background: palette(highlight); color: palette(highlighted-text); }")
        self.toggle.setToolTip("켜면 대상(B)을 기준(A)의 골반 위치에 겹쳐 그립니다 (O). 모션이 둘 이상 있어야 합니다")
        self.toggle.toggled.connect(self._toggled)
        bar.addWidget(self.toggle)
        bar.addWidget(QLabel("기준 A"))
        self.ref = QComboBox()
        self.ref.setToolTip("회색 반투명으로 그릴 모션")
        bar.addWidget(self.ref, 1)
        self.swap = QToolButton()
        self.swap.setText("⇄")
        self.swap.setToolTip("A와 B 바꾸기")
        self.swap.clicked.connect(self._swap)
        bar.addWidget(self.swap)
        bar.addWidget(QLabel("대상 B"))
        self.item = QComboBox()
        self.item.setToolTip("A의 골반 위치로 옮겨, 벗어난 부위만 색칠해 그릴 모션")
        bar.addWidget(self.item, 1)
        for combo in (self.ref, self.item):
            combo.currentIndexChanged.connect(lambda _: self._pair_changed())
        self.heading = QCheckBox("방향도 맞춤")
        self.heading.setToolTip("B의 골반을 A의 골반 위치로 옮기면서, 골반이 향한 방향(수직축 회전)도 A에 맞춥니다. "
                                "끄면 위치만 맞춥니다")
        self.heading.toggled.connect(lambda on: self._filling or self.win.scene.set_compare(heading=on))
        bar.addWidget(self.heading)
        bar.addWidget(QLabel("허용 오차"))
        self.tol = pass_shortcuts(QDoubleSpinBox())
        self.tol.setRange(0.5, 50.0)
        self.tol.setSingleStep(0.5)
        self.tol.setValue(self.win.scene.compare.tol_cm)
        self.tol.setSuffix(" cm")
        self.tol.setToolTip("이보다 적게 벗어난 B 부위는 그리지 않습니다(A의 회색만 보임)")
        self.tol.valueChanged.connect(lambda v: self.win.scene.set_compare(tol_cm=v))
        bar.addWidget(self.tol)
        bar.addWidget(help_button("보는 법", compare_help_html()))
        lay.addLayout(bar)
        row = QHBoxLayout()
        self.legend = DiffLegend()
        row.addWidget(self.legend)
        self.now = QLabel()
        row.addWidget(self.now, 1)
        lay.addLayout(row)
        split = QSplitter()
        self.plot = LinePlot()
        self.plot.setToolTip("끌기: 시간축 이동 · 휠: 확대/축소 · 두 번 클릭: 전체 구간")
        self.plot.follow_requested.connect(self._full_view)
        split.addWidget(self.plot)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["부위", "평균 (cm)", "최대 (cm)", "최대 시각 (s)", "넘음 (%)"])
        self.table.horizontalHeaderItem(4).setToolTip("허용 오차를 넘은 시간 비율")
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setToolTip("행을 두 번 클릭하면 그 부위가 가장 많이 벗어난 시각으로 갑니다")
        self.table.cellDoubleClicked.connect(self._seek_row)
        split.addWidget(self.table)
        split.setSizes([620, 480])
        lay.addWidget(split, 1)
        self._filling = False
        self._now_text = None

    def showing(self) -> bool:
        return self.isVisible() and not self.visibleRegion().isEmpty()

    # ---------------------------------------------------------------- state
    def _combo_item(self, combo: QComboBox) -> Item | None:
        key = combo.currentData()
        return self.win.item_by_id(key) if key is not None else None

    def _toggled(self, on: bool) -> None:
        if not self._filling:
            self.win.start_compare(on=on)

    def _pair_changed(self) -> None:
        if self._filling:
            return
        a, b = self._combo_item(self.ref), self._combo_item(self.item)
        if a is not None and a is b:  # keep them different: move B to another motion
            b = next((it for it in self.win.scene.items if it is not a), None)
        self.win.scene.set_compare(ref=a, item=b)

    def _swap(self) -> None:
        c = self.win.scene.compare
        self.win.scene.set_compare(ref=c.item, item=c.ref)

    def refresh(self) -> None:
        """Controls follow the scene's comparison; the graph and table are rebuilt."""
        sc, c = self.win.scene, self.win.scene.compare
        self._filling = True
        for combo, cur in ((self.ref, c.ref), (self.item, c.item)):
            combo.clear()
            for it in sc.items:
                combo.addItem(color_icon(it.color), it.label, id(it))
            i = combo.findData(id(cur)) if cur is not None else -1
            combo.setCurrentIndex(i if i >= 0 else (1 if combo is self.item and combo.count() > 1 else 0))
        self.toggle.setChecked(sc.compare_pair() is not None)
        self.heading.setChecked(c.heading)
        if abs(self.tol.value() - c.tol_cm) > 1e-9:
            self.tol.setValue(c.tol_cm)
        self._filling = False
        two = len(sc.items) > 1  # a pair to compare
        for w in (self.toggle, self.ref, self.swap, self.item):
            w.setEnabled(two)
        self.legend.set_tol(c.tol_cm)
        self.legend.setVisible(sc.compare_pair() is not None)
        self.rebuild()

    def rebuild(self) -> None:
        sc = self.win.scene
        s = sc.compare_series() if sc.compare_pair() is not None else None
        self.table.setRowCount(0)
        if s is None or not len(s["t"]):
            self.plot.set_data([], "" if s is None else "두 모션이 함께 재생되는 구간이 없습니다 (시간 오프셋 확인)")
            self.plot.set_view(*sc.time_range(), sc.t)
            return
        t, tol = s["t"], sc.compare.tol_cm
        series = [("전체 (부위 평균)", REGION_COLORS["전체 (부위 평균)"], t, s["mean"])]
        series += [(r, REGION_COLORS.get(r, QColor(200, 200, 200)), t, v) for r, v in s["regions"].items()]
        series.append((f"허용 오차 {tol:g} cm", QColor(130, 130, 140), t, np.full(len(t), tol)))
        self.plot.set_data(series, "B − A 부위 차이 (cm)")
        self._full_view()
        rows = sc.compare_table()
        self.table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for col, v in enumerate(vals):
                cell = QTableWidgetItem(v)
                if col == 0:
                    cell.setIcon(color_icon(REGION_COLORS.get(v, QColor(200, 200, 200)).getRgb()[:3]))
                else:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, col, cell)
        self.table.resizeColumnsToContents()

    def _full_view(self) -> None:
        s = self.win.scene.compare_series()
        if s is not None and len(s["t"]) > 1:
            self.plot.set_view(float(s["t"][0]), float(s["t"][-1]), self.win.scene.t)

    def _seek_row(self, row: int, _col: int) -> None:
        cell = self.table.item(row, 3)
        if cell is not None:
            self.win.scene.set_playing(False)
            self.win.scene.seek(float(cell.text()))

    def update_live(self) -> None:
        """Playhead and the drawn frame's numbers (GUI timer); skipped while off screen."""
        if not self.showing():
            return
        sc = self.win.scene
        self.plot.set_view(self.plot.x0, self.plot.x1, sc.t)
        now = sc.compare_now
        if sc.compare_pair() is None:
            text = ("꺼짐: '겹쳐 비교'(O)로 켭니다. A·B는 위에서 고르거나 계층 패널 우클릭으로 정합니다."
                    if len(sc.items) > 1 else "겹쳐 비교에는 모션이 둘 이상 있어야 합니다.")
        elif now is None:
            text = "지금 시각에는 A나 B가 보이지 않습니다(숨김)."
        else:
            worst = now["worst"]
            text = (f"지금 평균 {now['mean']:.1f} cm · 허용 오차 넘은 부품 {now['over']}/{now['parts']}"
                    + (f" · 가장 큰 차이: {worst} {now['regions'][worst]:.1f} cm" if worst else ""))
        if text != self._now_text:
            self._now_text = text
            self.now.setText(text)


CORRECTION_HELP = [
    ("오른쪽 표", "★ 추천. (지금) 모션이 지금 쓰는 보정. (제외) 손이 물체에서 멀어져 추천하지 않는 보정."),
    ("무결함 프레임 ↑", "아래 여섯 결함이 하나도 없는 프레임의 비율. 논문(PHUMA, GMR 등)의 기준. 분석 탭의 '데이터 품질'과 "
                    "같은 값."),
    *[(f"　{ko}", f"{fails}.") for _, ko, fails, _ in dq.CRITERIA],
    ("보조 힘 ↓", "참고용. 물리 시뮬레이션에서 골반을 받쳐 준 힘(체중 대비)과 넘어진 횟수. 학습한 로봇이 해낼지는 알려 "
               "주지 않아 추천에는 안 씀. 보정 없음과 추천만 잼. 넘어짐이 늘면 빨강, 줄면 초록."),
    ("추천", "무결함 프레임이 가장 많은 보정. 1%p 안이면 보정 수가 적은 것."),
    ("스윙 발", "높이 0.5, 1, 2, 3, 4 cm를 다 재서 가장 좋은 높이를 씀. 보정 칸에 마우스를 올리면 높이별 값."),
    ("품질 최적화", "모션 전체를 한 번에 고치는 보정. 모든 프레임에서 로봇 관절 각도와 골반 위치, 방향을 조금씩 바꿈."),
    ("　맞추는 것", "팔다리와 몸통이 사람과 같은 쪽을 가리킴. 관절이 움직일 수 있는 범위 안에 있음. 사람이 딛고 선 발은 "
               "바닥에 붙고 미끄러지지 않음. 발이 바닥 아래로 들어가지 않음."),
    ("　지키는 것", "원래 리타게팅 결과에서 많이 벗어나지 않음. 프레임 사이가 떨리지 않음."),
    ("　방법", "위 항목마다 어긋난 만큼 점수를 매기고, 점수를 모두 더한 값이 가장 작아지도록 150번 고쳐 나감. 연구 논문 "
             "PHUMA의 PhySINK와 같은 방식. 모션 하나에 몇 초."),
    ("　안 하는 것", "몸 겹침은 고치지 않음(자기 관통 보정을 같이 켬). 로봇 관절이 사람만큼 돌지 않아 생긴 자세 어긋남은 "
                "남음."),
]


def correction_help_html() -> str:
    rows = "".join(f"<tr><td style='padding-right:12px' nowrap><b>{escape(n)}</b></td><td>{escape(d)}</td></tr>"
                   for n, d in CORRECTION_HELP)
    return f"<table width='560' cellspacing='0' cellpadding='3'>{rows}</table>"


GREEN, RED, GREY = QColor(90, 190, 110), QColor(230, 90, 80), QColor(140, 140, 140)


def _cell(text, right=False, color=None, tip=None, bold=False, icon=None) -> QTableWidgetItem:
    it = QTableWidgetItem(text) if icon is None else QTableWidgetItem(icon, text)
    if right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if color is not None:
        it.setForeground(QBrush(color))
    if tip:
        it.setToolTip(tip)
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    return it


def _restretch(t: QTableWidget) -> None:
    """After resizeColumnsToContents: the last column filled to the edge again (Qt only does it on the next resize)."""
    h = t.horizontalHeader()
    h.setStretchLastSection(False)
    h.setStretchLastSection(True)


def _table(heads: list[tuple[str, str]]) -> QTableWidget:
    t = QTableWidget(0, len(heads))
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.horizontalHeader().setStretchLastSection(True)
    t.setWordWrap(False)  # one line a row: the whole list is in the cell's tooltip
    t.verticalHeader().setDefaultSectionSize(t.fontMetrics().height() + 8)  # compact rows: the 3D view keeps its room
    t.verticalHeader().setMinimumSectionSize(t.fontMetrics().height() + 4)
    return t


class CorrectionPanel(QWidget):
    """보정 효과 and 추천 보정 (retlens.correction_effect), a motion a row: each measured motion's 추천 보정, its
    무결함 프레임 (retlens.data_quality) without → with it and what is left. The motion chosen there opens beside it,
    a setting a row (★ 추천, (지금): what the motion is made with now), with the 보조 힘 of 보정 없음 and 추천 (for
    reference only, the tab's bottom line says so). Headers say which way is better (↑ / ↓). Measuring runs in the
    background (MotionScene.correction_effect); the results add up per motion (measured again: replaced) while the
    motion is open. 겹쳐 보기 opens a setting next to its motion with the overlay comparison on; 이 보정으로 바꾸기 /
    모두 추천으로 바꾸기 retarget the motions again (EditorWindow.retarget_item)."""

    ALL = "__all__"
    PHYSICS_TIP = ("보정 없음과 추천 보정을 MuJoCo에서 보조 힘으로 재생해, 로봇이 바깥 도움(골반을 잡아 주는 힘)을 얼마나 "
                   "받아야 하는지 함께 봅니다. 동작 종류에 따라 값이 달라 추천에는 쓰지 않습니다(모션 하나에 몇 초 더)")
    MOTION_HEADS = [("모션", ""),
                    ("추천 보정", "무결함 프레임이 가장 많아지는 보정. ✓ 모션에 이미 적용됨"),
                    ("무결함 프레임 ↑", "보정 없음 → 추천 보정\n\n" + dq.definition_ko()),
                    ("남은 문제 ↓", "추천 보정 뒤에도 남은 문제와 그 프레임 비율")]
    SETTING_HEADS = [("보정", "★ 추천. (지금) 모션이 지금 쓰는 보정. (제외) 손이 물체에서 멀어져 추천하지 않음"),
                     ("무결함 프레임 ↑", "괄호는 보정 없음과의 차이(%p)\n\n" + dq.definition_ko()),
                     ("보조 힘 ↓", "참고용. 보정 없음과 추천만 잼"),
                     ("고친 문제", "보정 없음보다 줄어든 문제"),
                     ("생긴 문제", "보정 없음보다 늘어난 문제. 자세 어긋남이 늘면 동작을 바꾼 것")]
    PHYS_NOTE = ("보조 힘은 참고용입니다. 시뮬레이션에서 골반을 받쳐 준 힘일 뿐, 학습한 로봇이 이 동작을 해낼지를 보여 주지는 "
                 "않습니다.")

    def __init__(self, win: "EditorWindow"):
        super().__init__()
        from .. import correction_effect as ce

        self.ce = ce
        self.win = win
        self.results: dict[str, dict] = {}  # motion label -> {"rows", "pick", "keys"}
        self.notes: list[str] = []
        self._stop = False
        self._running = False
        self._listed: tuple = ()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        bar = QHBoxLayout()  # what to measure, then the result in a line (no row of its own: the 3D view keeps it)
        bar.addWidget(QLabel("모션"))
        self.which = QComboBox()
        self.which.setToolTip("잴 사람 모션")
        self.which.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.which.setMinimumContentsLength(16)
        self.which.currentIndexChanged.connect(lambda _i: self._follow_choice())
        bar.addWidget(self.which)
        self.physics = QCheckBox("보조 힘도 재기")
        self.physics.setChecked(app_settings().value("correction/physics", True, type=bool))
        self.physics.setToolTip(self.PHYSICS_TIP)
        self.physics.toggled.connect(lambda on: app_settings().setValue("correction/physics", bool(on)))
        bar.addWidget(self.physics)
        self.start = QPushButton("추천 보정 찾기")
        self.start.setToolTip("고른 모션을 보정 조합 12가지로 리타게팅해 무결함 프레임을 재고, 가장 많은 보정을 추천합니다")
        self.start.clicked.connect(self.run)
        bar.addWidget(self.start)
        self.stop = QPushButton("멈춤")
        self.stop.clicked.connect(self._request_stop)
        self.stop.setVisible(False)
        bar.addWidget(self.stop)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(220)
        bar.addWidget(self.progress)
        self.headline = QLabel("모션을 고르고 '추천 보정 찾기'를 누르세요.")
        f = self.headline.font()
        f.setPointSizeF(f.pointSizeF() * 1.1)
        f.setBold(True)
        self.headline.setFont(f)
        self.headline.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # never widens the dock
        self.headline.setContentsMargins(10, 0, 4, 0)
        bar.addWidget(self.headline, 1)
        self.apply_all = QPushButton("모두 추천으로 바꾸기")
        self.apply_all.setToolTip("왼쪽 표의 모션을 모두 자기 추천 보정으로 다시 리타게팅합니다(이미 그 보정이면 그대로)")
        self.apply_all.setEnabled(False)
        self.apply_all.clicked.connect(self._apply_all)
        bar.addWidget(self.apply_all)
        bar.addWidget(help_button("보는 법", correction_help_html()))
        lay.addLayout(bar)

        self.preview = QPushButton("겹쳐 보기")
        self.preview.setToolTip("고른 보정으로 만든 모션을 지금 모션 옆에 열고 겹쳐 비교를 켭니다. 달라진 부위가 색으로 "
                                "보입니다")
        self.preview.setEnabled(False)
        self.preview.clicked.connect(self._preview)
        self.apply = QPushButton("이 보정으로 바꾸기")
        self.apply.setToolTip("고른 보정으로 이 모션을 다시 리타게팅합니다. 이름, 색, 라벨은 그대로입니다")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(self._apply)
        row_h = self.apply.sizeHint().height()  # both titles as tall as the buttons beside the right one

        def titled(text, policy=QSizePolicy.Ignored):
            label = QLabel(text)
            f = label.font()
            f.setBold(True)
            label.setFont(f)
            label.setSizePolicy(policy, QSizePolicy.Fixed)
            label.setFixedHeight(row_h)
            return label

        self.motions = _table(self.MOTION_HEADS)
        self.motions.itemSelectionChanged.connect(self._fill_settings)
        left = QWidget()
        a = QVBoxLayout(left)
        a.setContentsMargins(0, 0, 4, 0)
        a.setSpacing(2)
        a.addWidget(titled("모션별 추천 보정"))
        a.addWidget(self.motions, 1)
        below = QWidget()
        b = QVBoxLayout(below)
        b.setContentsMargins(4, 0, 0, 0)
        b.setSpacing(2)
        head = QHBoxLayout()  # the chosen motion, the buttons for the chosen setting
        self.title = titled("", QSizePolicy.Ignored)
        head.addWidget(self.title, 1)
        head.addWidget(self.preview)
        head.addWidget(self.apply)
        b.addLayout(head)
        self.table = _table(self.SETTING_HEADS)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        b.addWidget(self.table, 1)
        self.split = QSplitter(Qt.Horizontal)  # the motions | the chosen one's settings, side by side: half the height
        self.split.addWidget(left)
        self.split.addWidget(below)
        self.split.setChildrenCollapsible(False)
        self.split.setSizes([600, 700])
        self._split_moved = False
        self.split.splitterMoved.connect(lambda *_: setattr(self, "_split_moved", True))
        lay.addWidget(self.split, 1)
        self.note = QLabel("")  # the tab's bottom line: what was left out, 보조 힘 being for reference
        self.note.setStyleSheet(f"color: {GREY.name()}")
        self.note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # one line; all of it in the tooltip
        self.note.setVisible(False)
        lay.addWidget(self.note)
        self._heads(self.motions, self.MOTION_HEADS)
        self._heads(self.table, self._without_phys(self.SETTING_HEADS, 2))

    # ---------------------------------------------------------------- choices
    def humans(self) -> list[Item]:
        return [it for it in self.win.scene.items if it.retarget]

    def chosen(self) -> list[Item]:
        key = self.which.currentData()
        humans = self.humans()
        if key == self.ALL:
            return humans
        return [it for it in humans if id(it) == key]

    def choose(self, item: Item) -> bool:
        """Pick this motion in the list (False when it is not a retargeted one)."""
        self.refresh()
        i = self.which.findData(id(item))
        if i >= 0:
            self.which.setCurrentIndex(i)
        return i >= 0

    def refresh(self) -> None:
        """The motion list and whether physics can run (cheap: rebuilt only when the motions changed); a motion
        closed leaves the tables, one retargeted again shows what it is made with now."""
        humans = self.humans()
        listed = tuple((id(it), it.label) for it in humans)
        if listed != self._listed:
            self._listed = listed
            keep = self.which.currentData()
            self.which.blockSignals(True)
            self.which.clear()
            for it in humans:
                self.which.addItem(color_icon(it.color), it.label, id(it))
            if len(humans) > 1:
                self.which.addItem(f"열린 사람 모션 모두 ({len(humans)}개)", self.ALL)
            sel = self.win.selected
            i = self.which.findData(keep) if keep is not None else -1
            if i < 0 and sel is not None:
                i = self.which.findData(id(sel))
            self.which.setCurrentIndex(max(i, 0))
            self.which.blockSignals(False)
            if self.results:
                self._fill(self._motion())
        why = self.win.scene.balance_problem("harness")
        self.physics.setEnabled(not why and not self._running)
        self.physics.setToolTip(self.PHYSICS_TIP + (f"\n\n지금은 쓸 수 없음: {why}" if why else ""))
        self.start.setEnabled(bool(humans) and not self._running)
        self._selection_changed()

    def _follow_choice(self) -> None:
        """The motion picked in the list: its row of the motions table, when it was measured."""
        key = self.which.currentData()
        it = next((x for x in self.humans() if id(x) == key), None)
        if it is not None and it.label in self.results:
            self._select_motion(it.label)

    # ---------------------------------------------------------------- run
    def run(self, items: list[Item] | None = None) -> None:
        if self._running:  # (추천 보정 찾기 on another motion meanwhile: said, not dropped without a word)
            self.win.status("보정 효과: 다른 모션을 재는 중입니다. 끝나거나 멈춘 뒤 다시 하세요", 6000)
            return
        items = list(items) if items else self.chosen()
        if not items:
            self.win.status("보정 효과: 리타게팅한 사람 모션을 먼저 여세요", 5000)
            return
        physics = self.physics.isChecked() and self.physics.isEnabled()
        self._stop, self._running = False, True
        self.start.setVisible(False)
        self.stop.setVisible(True)
        self.stop.setEnabled(True)
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self.refresh()
        self.headline.setText(f"재는 중입니다… (모션 {len(items)}개, 보정 조합 12가지)")
        self.headline.setStyleSheet("")

        def progress(done, total, text):
            self.win.bridge.gui.emit(lambda: self._progress(done, total, text))

        def work():
            try:
                res = self.win.scene.correction_effect(items, controllers=["harness"] if physics else [],
                                                       progress=progress, cancel=lambda: self._stop)
                done = lambda: self._show(res, items)  # noqa: E731
            except Exception as e:
                done = lambda e=e: self._failed(e)  # noqa: E731
            self.win.bridge.gui.emit(done)

        threading.Thread(target=work, daemon=True, name="correction-effect").start()
        QTimer.singleShot(0, self._fit)

    FIT_ROWS = 10  # rows the tables get when 추천 보정 찾기 sizes the tab (the 3D view keeps FIT_KEEP of the window)
    FIT_KEEP = 0.4

    def _fit(self) -> None:
        """추천 보정 찾기 sizes the 비교 tab: FIT_ROWS rows in each table, as far as the 3D view keeps FIT_KEEP of the
        window."""
        if not self.isVisible():
            return
        right = self.split.widget(1)
        fixed = self.height() - self.split.height() + right.height() - self.table.height()  # bar, headline, title, buttons
        want = fixed + self.table.horizontalHeader().height() + self.FIT_ROWS * \
            self.table.verticalHeader().defaultSectionSize() + 2 * self.table.frameWidth() + 4
        self.win.fit_bottom(self.win.docks["compare"], self, want, self.FIT_KEEP)

    def _progress(self, done: int, total: int, text: str) -> None:
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        self.progress.setFormat(f"%v / {total}")
        if text:
            self.win.status(f"보정 효과: {text}")

    def _request_stop(self) -> None:
        self._stop = True
        self.stop.setEnabled(False)
        self.win.status("보정 효과: 지금 단계가 끝나면 멈춥니다")

    def _end(self) -> None:
        self._running = False
        self.start.setVisible(True)
        self.stop.setVisible(False)
        self.progress.setVisible(False)
        self.refresh()

    def _failed(self, e: Exception) -> None:
        self._end()
        self.headline.setText("재지 못했습니다")
        self.headline.setStyleSheet(f"color: {RED.name()}")
        self._note([f"{type(e).__name__}: {e}"])

    # ---------------------------------------------------------------- results
    @staticmethod
    def _key(c) -> tuple:
        """Corrections (foot_flat, swing_clearance_cm, self_collision, optimize) as compared: the same motion."""
        c = list(c or ()) + [False] * (4 - len(c or ()))
        return bool(c[0]), round(float(c[1] or 0.0), 3), bool(c[2]), bool(c[3])

    def _now(self, item: Item) -> tuple:
        return self._key(retarget_values(item.retarget))

    def _open(self) -> dict[str, Item]:
        return {it.label: it for it in self.humans()}

    def _by(self, label: str) -> dict:
        """This motion's measured rows by setting."""
        return {r["setting"]: r for r in self.results[label]["rows"] if not r.get("error")}

    def _show(self, res: dict, items: list[Item]) -> None:
        """A run's result: its motions' rows replace what was measured of them before."""
        ce = self.ce
        self._end()
        labels = list(dict.fromkeys(r["motion"] for r in res["rows"]))
        for label in labels:
            self.results[label] = {"rows": [r for r in res["rows"] if r["motion"] == label and r["setting"] != ce.PICK],
                                   "pick": res["picks"].get(label) or {}, "keys": list(res["keys"])}
        self.notes = (["멈춰서 끝난 모션만 보입니다."] if res["cancelled"] else []) + \
            [f"{ce.CONTROLLER_KO.get(c, c)}: {why}." for c, why in res["unavailable"].items()] + \
            (["사람 모션이 아니라 뺌: " + ", ".join(res["skipped"]) + "."] if res["skipped"] else [])
        self._fill(labels[0] if labels else self._motion())

    def _phys(self, a: dict, b: dict | None = None) -> str:
        """보조 힘 (and falls) of one row, or of two as a → b."""
        def one(r, key, f):
            v = r.get(key)
            return None if v is None else f(v)

        h = [one(r, "harness_pct", lambda v: f"{v:.0f}%") for r in (a, b) if r is not None]
        n = [one(r, "harness_falls", lambda v: f"{int(round(v))}") for r in (a, b) if r is not None]
        if not any(h):  # the MuJoCo run failed: said, with why in the tooltip (_phys_cell)
            return "재지 못함" if any(r is not None and r.get("harness_error") for r in (a, b)) else ""
        text = "체중 " + " → ".join(x or "–" for x in h)
        if any(x not in (None, "0") for x in n):
            text += " · 넘어짐 " + " → ".join(x or "–" for x in n)
        return text

    def _phys_cell(self, a: dict, b: dict | None = None, base: dict | None = None, grey=None,
                   name: str = "이 보정") -> QTableWidgetItem:
        """보조 힘 (and falls) of a row against base, or of a → b (보정 없음 → 추천): red when the falls grow against
        보정 없음, green when they drop; when and why each fall happened in the tooltip (also those after the clip,
        which are not counted: a fall can move over the end)."""
        text = self._phys(a, b)
        ref, mine = (a, b) if b is not None else (base, a)
        color = grey
        if text and grey is None and ref is not None and mine is not None:
            f0, f1 = ref.get("harness_falls"), mine.get("harness_falls")
            if f0 is not None and f1 is not None and f0 != f1:
                color = RED if f1 > f0 else GREEN
        tips = []
        for label, r in ((("보정 없음", ref), (name, mine)) if ref is not None else (("", mine),)):
            if r is not None and r.get("harness_error") and r.get("harness_falls") is None:
                tips.append(f"{label}: 재지 못함 ({r['harness_error']})" if label else f"재지 못함 ({r['harness_error']})")
                continue
            if r is None or r.get("harness_falls") is None:
                continue
            notes, n = r.get("harness_fall_notes") or [], r.get("harness_falls") or 0
            said = ", ".join(notes) if notes else f"{n}번 넘어짐" if n else "넘어지지 않음"
            tips.append(f"{label}: {said}" if label else said)
        return _cell(text, True, color, "\n".join(tips) or None)

    def _fill(self, select: str | None = None) -> None:
        """The motions table (left): a measured motion a row (still open ones, in the scene's order)."""
        ce, good = self.ce, self.ce.dq.GOOD
        open_ = self._open()
        for label in [x for x in self.results if x not in open_]:
            del self.results[label]
        labels = [x for x in open_ if x in self.results]
        self.motions.blockSignals(True)
        self.motions.clearContents()
        self.motions.setRowCount(len(labels))
        weight = []  # (frames, before, after) for the headline
        for r, label in enumerate(labels):
            it, by, p = open_[label], self._by(label), self.results[label]["pick"]
            none, s = by.get("none") or {}, p.get("setting")
            mine = by.get(s) or none
            name = _cell(label, icon=color_icon(it.color))
            name.setData(Qt.UserRole, label)
            self.motions.setItem(r, 0, name)
            applied = bool(p.get("corrections")) and self._key(p["corrections"]) == self._now(it)
            excluded = p.get("excluded") or {}
            tip = "\n".join((["모션에 이미 적용됨"] if applied else [])
                            + [f"제외: {ce.SETTING_KO.get(k, k)} ({why})" for k, why in excluded.items()]) or None
            text = "재지 못함" if s is None else (p.get("text") or ce.SETTING_KO[s]) + ("  ✓" if applied else "")
            self.motions.setItem(r, 1, _cell(text, bold=True, tip=tip, color=GREY if s is None else None))
            b, a = none.get(good), mine.get(good)
            sign = ce.judge(a - b) if b is not None and a is not None else 0
            self.motions.setItem(r, 2, _cell(ce.pct(b) if s == "none" else ce.pct_pair(b, a),
                                             True, GREEN if sign > 0 else RED if sign < 0 else None, bold=True))
            left = ce.remaining(mine)
            self.motions.setItem(r, 3, _cell(", ".join(left) or "없음", color=None if left else GREEN))
            if b is not None and a is not None:
                weight.append((none.get("frames") or 0, b, a))
        self.motions.resizeColumnsToContents()
        _restretch(self.motions)
        self.motions.blockSignals(False)
        if not self._split_moved and labels:  # the motions table as wide as its columns, at most a little over half
            total = sum(self.split.sizes())
            head = self.motions.horizontalHeader()
            want = sum(max(self.motions.sizeHintForColumn(c), head.sectionSizeHint(c))
                       for c in range(self.motions.columnCount())) + 2 * self.motions.frameWidth() + 8 + \
                self.motions.verticalScrollBar().sizeHint().width() + 12  # its margin, a scroll bar, some air
            left = min(want, int(total * 0.55))
            self.split.setSizes([left, total - left])
        self._headline(labels, weight)
        n = sum(1 for _ in self._to_apply())
        self.apply_all.setText(f"모두 추천으로 바꾸기 ({n}개)" if n else "모두 추천으로 바꾸기")
        self.apply_all.setEnabled(bool(n) and not self._running)
        if labels:
            self._select_motion(select if select in labels else labels[0])
        else:
            self._fill_settings()

    def _headline(self, labels: list[str], weight: list[tuple]) -> None:
        ce = self.ce
        if not labels:
            self.headline.setText("모션을 고르고 '추천 보정 찾기'를 누르세요.")
            self.headline.setStyleSheet("")
            return
        total = sum(w for w, _, _ in weight)
        before = sum(w * b for w, b, _ in weight) / total if total else None
        after = sum(w * a for w, _, a in weight) / total if total else None
        sign = ce.judge(after - before) if before is not None and after is not None else 0
        if len(labels) == 1:
            p = self.results[labels[0]]["pick"]
            if p.get("setting") is None:
                text = "추천할 보정을 고르지 못했습니다"
            elif p["setting"] == "none":
                text = f"무결함 프레임 {ce.pct(before)}"
            else:
                text = f"무결함 프레임 {ce.pct_pair(before, after)}"
        else:
            text = f"무결함 프레임 {ce.pct_pair(before, after)} (모션 {len(labels)}개)"
        self.headline.setText(text)
        self.headline.setStyleSheet(f"color: {GREEN.name()}" if sign > 0 else "")

    def _select_motion(self, label: str) -> None:
        for r in range(self.motions.rowCount()):
            cell = self.motions.item(r, 0)
            if cell is not None and cell.data(Qt.UserRole) == label:
                if self.motions.currentRow() == r and self.motions.selectionModel().isRowSelected(r):
                    self._fill_settings()
                else:
                    self.motions.selectRow(r)
                return

    def _motion(self) -> str | None:
        """The label of the motion chosen in the motions table."""
        rows = self.motions.selectionModel().selectedRows() if self.motions.selectionModel() else []
        cell = self.motions.item(rows[0].row(), 0) if rows else None
        return cell.data(Qt.UserRole) if cell is not None else None

    def _fill_settings(self) -> None:
        """The settings table (right): the chosen motion's settings, ★ 추천 first, then the most 무결함 프레임 first."""
        ce, good = self.ce, self.ce.dq.GOOD
        label = self._motion()
        it = self._open().get(label) if label else None
        self.table.blockSignals(True)
        self.table.clearContents()
        if it is None or label not in self.results:
            self.table.setRowCount(0)
            self.title.setText("")
            self._note(self.notes)
            self.table.blockSignals(False)
            self._selection_changed()
            return
        res = self.results[label]
        rows = [x for x in res["rows"] if not x.get("same_as")]
        pick = res["pick"].get("setting")
        by = self._by(label)
        none = by.get("none") or {}
        ok = sorted((x for x in rows if not x.get("error")),
                    key=lambda x: (x["setting"] != pick, -(x.get(good) if x.get(good) is not None else -1.0)))
        failed = [x for x in rows if x.get("error")]
        phys = "harness_pct" in res["keys"]
        self._heads(self.table, self.SETTING_HEADS if phys else self._without_phys(self.SETTING_HEADS, 2))
        fix_col = 3 if phys else 2
        self.table.setRowCount(len(ok) + len(failed))
        now = self._now(it)
        pick_row = None
        for r, x in enumerate(ok + failed):
            s = x["setting"]
            text = x.get("text") or ce.SETTING_KO[s]
            is_now = bool(x.get("corrections")) and self._key(x["corrections"]) == now
            grey = GREY if x.get("excluded") or x.get("error") else None
            name = _cell(("★ " if s == pick else "   ") + text + ("  (지금)" if is_now else "")
                         + ("  (제외)" if x.get("excluded") else ""), bold=s == pick, color=grey)
            name.setData(Qt.UserRole, s)
            tips = []
            if x.get("swing_tried"):
                tips.append("스윙 발 높이별 무결함 프레임: " + ", ".join(f"{cm} cm {ce.pct(g)}"
                                                                for cm, g in x["swing_tried"].items()))
            if x.get("excluded"):
                tips.append(f"제외: 손이 물체에서 멀어짐 ({x['excluded']})")
            if x.get("error"):
                tips.append(x["error"])
            name.setToolTip("\n".join(tips) or None)
            self.table.setItem(r, 0, name)
            if s == pick:
                pick_row = r
            if x.get("error"):
                self.table.setItem(r, 1, _cell("재지 못함", True, GREY))
                continue
            q = x.get(good)
            change = None if s == "none" or q is None or none.get(good) is None else q - none[good]
            sign = ce.judge(change) if change is not None else 0
            self.table.setItem(r, 1, _cell(ce.pct(q) + (f" ({ce.fmt_points(change)})" if change is not None else ""),
                                           True, grey or (GREEN if sign > 0 else RED if sign < 0 else None),
                                           bold=s == pick))
            fewer, more = ce.problem_changes(none, x) if s != "none" else ([], [])
            self.table.setItem(r, fix_col, _cell(", ".join(fewer), color=grey or GREEN, tip="\n".join(fewer) or None))
            self.table.setItem(r, fix_col + 1, _cell(", ".join(more), color=grey or RED, tip="\n".join(more) or None))
            if phys:
                self.table.setItem(r, 2, self._phys_cell(x, base=None if s == "none" else none, grey=grey))
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(fix_col, min(self.table.columnWidth(fix_col), 300))
        _restretch(self.table)
        self.title.setText(f"{label}의 보정별 결과")
        same = [x for x in res["rows"] if x.get("same_as")]
        whys = ", ".join(dict.fromkeys(x["same_why"] for x in same))
        self._note(([f"같은 결과라 뺀 조합 {len(same)}개."] if same else []) + self.notes
                   + ([self.PHYS_NOTE] if phys else []), [f"뺀 까닭: {whys}"] if same else [])
        self.table.blockSignals(False)
        if pick_row is not None:
            self.table.selectRow(pick_row)
        self._selection_changed()

    def _note(self, lines: list[str], more: list[str] = ()) -> None:
        """The grey line at the tab's bottom (hidden when empty): one line, all of it and `more` in its tooltip."""
        self.note.setText("   ".join(lines))
        self.note.setToolTip("\n".join([*lines, *more]) or None)
        self.note.setVisible(bool(lines))

    @staticmethod
    def _without_phys(heads: list, col: int) -> list:
        return heads[:col] + heads[col + 1:]

    @staticmethod
    def _heads(table: QTableWidget, heads: list[tuple[str, str]]) -> None:
        table.setColumnCount(len(heads))
        table.setHorizontalHeaderLabels([h for h, _ in heads])
        for c, (_, tip) in enumerate(heads):
            if tip:
                table.horizontalHeaderItem(c).setToolTip(tip)

    # ---------------------------------------------------------------- apply
    def _to_apply(self):
        """(motion, its 추천's corrections) of the measured motions still open, made otherwise now and not busy."""
        open_ = self._open()
        for label, res in self.results.items():
            it, c = open_.get(label), res["pick"].get("corrections")
            if it is not None and c and self._key(c) != self._now(it) and not it.handles.get("ui_busy"):
                yield it, self._key(c)

    def _target(self) -> tuple[Item, tuple, str] | None:
        """(motion, corrections, them in words) of the setting chosen below."""
        label = self._motion()
        it = self._open().get(label) if label else None
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        cell = self.table.item(rows[0].row(), 0) if rows else None
        if it is None or cell is None or label not in self.results:
            return None
        row = self._by(label).get(cell.data(Qt.UserRole)) or {}
        if not row.get("corrections"):
            return None
        return it, self._key(row["corrections"]), row.get("text") or self.ce.SETTING_KO[row["setting"]]

    def _selection_changed(self) -> None:
        if not hasattr(self, "apply"):
            return
        target = None if self._running else self._target()
        ok = target is not None and target[1] != self._now(target[0]) and not target[0].handles.get("ui_busy")
        self.apply.setEnabled(ok)
        self.preview.setEnabled(ok)
        n = 0 if self._running else sum(1 for _ in self._to_apply())
        self.apply_all.setText(f"모두 추천으로 바꾸기 ({n}개)" if n else "모두 추천으로 바꾸기")
        self.apply_all.setEnabled(bool(n))

    def _apply(self) -> None:
        target = self._target()
        if target is None:
            return
        item, c, text = target
        self.apply.setEnabled(False)
        self.preview.setEnabled(False)
        self.win.retarget_item(item, *c)
        self.win.status(f"{item.label}: {text}(으)로 다시 리타게팅합니다", 6000)

    def _apply_all(self) -> None:
        todo = list(self._to_apply())
        self.apply_all.setEnabled(False)
        for it, c in todo:
            self.win.retarget_item(it, *c)
        self.win.status(f"모션 {len(todo)}개를 모션마다 추천 보정으로 다시 리타게팅합니다", 6000)

    def _preview(self) -> None:
        """겹쳐 보기: the chosen setting opened next to the motion (A: the motion as it is, B: the setting), overlay on."""
        target = self._target()
        if target is None:
            return
        item, (ff, sw, scol, opt), text = target
        r = {"smooth_hz": (item.retarget or {}).get("smooth_hz", self.win.scene.opts.smooth), "foot_flat": ff,
             "swing_clearance_cm": sw, "self_collision": scol, "optimize": opt}
        self.preview.setEnabled(False)
        self.win.status(f"{item.label}: {text}(으)로 만든 모션을 옆에 엽니다")

        def work():
            try:
                new = self.win.scene.add(item.source, retarget=r)
                done = lambda: (self.win.start_compare(ref=item, item=new) if item in self.win.scene.items else None,  # noqa: E731
                                self.win.status(f"겹쳐 비교: A {item.label} (지금) · B {new.label} ({text})", 10000),
                                self._selection_changed())
            except Exception as e:
                done = lambda e=e: (self.win.status(f"겹쳐 보기를 열지 못함 ({type(e).__name__}: {e})", 10000),  # noqa: E731
                                    self._selection_changed())
            self.win.bridge.gui.emit(done)

        threading.Thread(target=work, daemon=True, name="correction-preview").start()


# ------------------------------------------------------------------------------ 작업 흐름 (도움말)
# the way from a capture to a dataset, a step each: (title, what to do and look at, button, what the button opens)
WORKFLOW = [
    ("모션 열기", "촬영한 모션 파일(FBX, BVH 등)을 엽니다. 사람 모션은 이때 로봇 모션으로 옮겨집니다(리타게팅). "
              "처음에는 수십 초 걸리고, 다음부터는 바로 열립니다.", "열기...", "open"),
    ("품질 확인", "인스펙터의 '무결함 프레임'을 봅니다. 논문에서 쓰는 여섯 가지 문제(자세 어긋남, 관절 한계, 발 뜸, "
              "바닥 뚫림, 발 미끄러짐, 몸 겹침)가 없는 프레임의 비율입니다. 타임라인의 색 띠가 그 문제 구간이고, 분석 "
              "탭의 '데이터 품질'에 문제별 비율이 나옵니다.", "분석 탭", "analysis"),
    ("보정 고르기", "비교 탭의 '보정 효과'에서 '추천 보정 찾기'를 누릅니다. 보정 12가지를 재서 무결함 프레임이 가장 "
                "많아지는 보정을 추천합니다(예: 무결함 프레임 61% → 100%). '겹쳐 보기'로 달라진 곳을 보고, "
                "'이 보정으로 바꾸기'나 '모두 추천으로 바꾸기'를 누르면 바뀝니다.", "보정 효과", "correction"),
    ("물리로 확인", "물리 모드(P)를 켜면 로봇이 그 동작을 실제로 따라 해 봅니다. 넘어지는지, 버티는 데 보조 힘이 얼마나 "
                "드는지 봅니다. 균형 제어를 GMT로 고르면 실제 로봇의 제어기에 가장 가깝습니다(G1).", "물리 모드 켜기",
     "physics"),
    ("라벨 붙이기", "동작 구간에 이름(걷기, 앉기 등)을 붙입니다. 모션 옆에 라벨 파일이 있으면 그대로 읽고, 없으면 규칙 "
                "파일로 자동 라벨을 붙입니다. 타임라인에서 고칠 수 있습니다.", "규칙 파일...", "rules"),
    ("일괄 처리", "데이터셋 탭에 촬영 폴더를 넣고 '시작'을 누르면 모든 모션을 같은 방법으로 처리해 한 표로 보여 줍니다. "
              "맨 위에 데이터셋 전체의 무결함 프레임이 나옵니다. '모션마다 추천 보정'을 켜면 3단계를 모션마다 알아서 하고, "
              "보정 전과 후의 무결함 프레임을 함께 보여 줍니다. '물리'를 켜면 넘어지는 모션을 찾습니다.",
     "데이터셋 탭", "dataset"),
    ("내보내기", "기준(QC, 점수, 넘어짐)을 넘는 모션을 한 폴더에 모읍니다. 로봇 모션, 라벨, 목록 파일(manifest)이 "
             "함께 나옵니다. 문제 구간은 잘라 낼 수 있습니다.", "내보내기...", "export"),
]


class WorkflowDialog(QDialog):
    """도움말 > 작업 흐름: the steps from a capture to a dataset, each with a button to where it is done."""

    def __init__(self, win: "EditorWindow"):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("작업 흐름: 모션캡처에서 데이터셋까지")
        lay = QVBoxLayout(self)
        intro = QLabel("모션 하나를 볼 때는 1–5단계, 촬영 전체를 데이터셋으로 만들 때는 6–7단계를 씁니다. 버튼을 누르면 "
                       "그 일을 하는 곳이 열립니다.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        for r, (title, text, button, key) in enumerate(WORKFLOW):
            head = QLabel(f"<b>{r + 1}. {escape(title)}</b>")
            head.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            grid.addWidget(head, r, 0)
            body = QLabel(text)
            body.setWordWrap(True)
            body.setMinimumWidth(460)
            grid.addWidget(body, r, 1)
            b = QPushButton(button)
            b.clicked.connect(lambda _=False, k=key: self.go(k))
            grid.addWidget(b, r, 2, Qt.AlignTop)
        lay.addLayout(grid)
        foot = QHBoxLayout()
        manual = QPushButton("사용 설명서")
        manual.clicked.connect(lambda: win.open_doc("manual.md"))
        foot.addWidget(manual)
        foot.addStretch(1)
        close = QPushButton("닫기")
        close.clicked.connect(self.close)
        foot.addWidget(close)
        lay.addLayout(foot)

    def go(self, key: str) -> None:
        w = self.win

        def dock(name, page=None):
            d = w.docks[name]
            d.show()
            d.raise_()
            if page is not None:
                w.compare_tabs.setCurrentWidget(page)

        if key == "open":
            w.a_open.trigger()
        elif key == "analysis":
            dock("analysis")
        elif key == "correction":
            dock("compare", w.correction_panel)
            w.correction_panel.refresh()
        elif key == "physics":
            if not w.a_physics.isChecked():
                w.a_physics.trigger()
        elif key == "rules":
            w.pick_label_rules()
        elif key == "dataset":
            dock("dataset")
        elif key == "export":
            dock("dataset")
            w.dataset.export()


def style_metric_sections(table: QTableWidget, names: list[str], ncols: int) -> None:
    """The section title rows of the metric table (METRIC_SECTIONS): bold on a darker band; hidden when every row
    below them (up to the next title) is."""
    band = QColor(60, 66, 80)
    for r, n in enumerate(names):
        if n not in METRIC_SECTIONS:
            continue
        nxt = next((k for k in range(r + 1, len(names)) if names[k] in METRIC_SECTIONS), len(names))
        table.setRowHidden(r, all(table.isRowHidden(k) for k in range(r + 1, nxt)))
        head = table.verticalHeaderItem(r)
        if head is not None:
            f = head.font()
            f.setBold(True)
            head.setFont(f)
        for c in range(ncols):
            cell = table.item(r, c) or QTableWidgetItem("")
            cell.setBackground(QBrush(band))
            cell.setFlags(Qt.ItemIsEnabled)
            table.setItem(r, c, cell)


def metric_tip(name: str) -> str:
    """Hover text of one metric row: its name and what it measures."""
    desc = METRIC_DESC.get(name)
    if not desc:
        return ""
    width = " width='360'" if len(desc) > 30 else ""  # long ones wrap at a readable width
    return f"<table{width}><tr><td><b>{escape(name)}</b><br>{escape(desc)}</td></tr></table>"


def metric_help_html() -> str:
    """Every metric by topic, as a two-column table (the analysis panel's help button)."""
    rows = []
    for section, items in METRIC_HELP:
        rows.append(f"<tr><td colspan='2' style='padding-top:8px; color:#7fb2ff'><b>{escape(section)}</b></td></tr>")
        rows += [f"<tr><td style='padding-right:12px' nowrap><b>{escape(n)}</b></td><td>{escape(d)}</td></tr>"
                 for n, d in items]
    return (f"<table width='620' cellspacing='0' cellpadding='2'>{''.join(rows)}</table>"
            f"<p style='color:#a0a0a8'>{escape(METRIC_HELP_FOOTER)} 표의 행 이름에 마우스를 올려도 설명이 나옵니다.</p>")


def help_button(text: str, html: str, icon_only: bool = False) -> QToolButton:
    """A '?' button that shows `html` on hover, and on click (no hover delay, stays longer); icon_only: just the
    '?', its text as the tip's heading."""
    b = QToolButton()
    b.setText(text)
    b.setIcon(b.style().standardIcon(QStyle.SP_MessageBoxQuestion))
    b.setToolButtonStyle(Qt.ToolButtonIconOnly if icon_only else Qt.ToolButtonTextBesideIcon)
    b.setAutoRaise(True)
    if icon_only:
        html = f"<b>{escape(text)}</b><br>{html}"
    b.setToolTip(html)
    b.clicked.connect(lambda: QToolTip.showText(b.mapToGlobal(QPoint(0, b.height())), html, b, QRect(), 60000))
    return b


# ------------------------------------------------------------------------------ dataset (일괄 처리)
LABEL_SOURCES = {"file": "파일", "auto": "자동"}  # where a row's labels came from (retlens.batch)
# the 데이터셋 table's columns (retlens.batch.COLUMNS): shown at first, shown once a row has a value, the rest from
# the header's right-click menu (the user's picks are kept)
BATCH_SHOWN = ("name", "folder", "duration_s", "good_frames_pct", "worst_problem", "qc")
BATCH_WHEN_FILLED = ("trim", "correction", "good_frames_before_pct", "objects", "hand_obj_reach_pct", "labels", "label_segments",
                     "phys_falls", "phys_first_cause", "phys_harness_pct", "phys_realistic_pct",
                     "phys_ok", "phys_error", "error", "props_error", "take_warning", "file_warnings")


class BatchModel(QAbstractTableModel):
    """The rows of a 일괄 처리 run (retlens.batch), one per motion file; sorted by value (Qt.UserRole)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[dict] = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(batch.COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return batch.COLUMNS[section][1]
        if orientation == Qt.Horizontal and role == Qt.InitialSortOrderRole and batch.COLUMNS[section][0] == "qc":
            return Qt.DescendingOrder  # its first click: FAIL, WARN, PASS (QC_SORT), whichever column was sorted before
        return None

    def data(self, index, role=Qt.DisplayRole):
        r = self.rows[index.row()]
        key, _title, fmt = batch.COLUMNS[index.column()]
        if role == Qt.DisplayRole:
            return LABEL_SOURCES.get(r.get(key), r.get(key)) if key == "labels" else batch.cell(r, key, fmt)
        if role == Qt.UserRole:  # sorting: numbers as numbers, blanks last; QC by rank (QC_SORT), not alphabetically
            v = r.get(key)
            if key == "qc" and v in QC_SORT:
                return (0, float(QC_SORT[v]), "")
            return (1, 0.0, "") if v is None or v == "" else (0, float(v), "") if isinstance(v, (int, float)) else (0, 0.0, str(v))
        if role == Qt.ToolTipRole:
            return "\n".join(x for x in (r.get("file"), r.get("error"), r.get("qc_notes"),
                                         f"자동 보정: {r['correction']} ({r['correction_why']})" if r.get("correction_why")
                                         else "", r.get("phys_ok"),
                                         r.get("phys_error"), r.get("props_error"),
                                         f"넘어짐 원인: {r['phys_fall_causes']}" if r.get("phys_fall_causes") else "") if x)
        if role == Qt.ForegroundRole:
            if r.get("error"):
                return QBrush(QC_COLORS["FAIL"])
            if key == "qc" and r.get("qc") in QC_COLORS:
                return QBrush(QC_COLORS[r["qc"]])
        if role == Qt.TextAlignmentRole and fmt != "{}":
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def add(self, row: dict) -> None:
        self.beginInsertRows(QModelIndex(), len(self.rows), len(self.rows))
        self.rows.append(row)
        self.endInsertRows()

    def set_rows(self, rows: list[dict]) -> None:
        """All rows at once (the cache's): one reset, not a sort and a filter per row."""
        self.beginResetModel()
        self.rows = list(rows)
        self.endResetModel()

    def clear(self) -> None:
        self.beginResetModel()
        self.rows = []
        self.endResetModel()


class BatchFilter(QSortFilterProxyModel):
    """The table's filter: words to find in the motion's name, folder, QC, worst problem, cost or error, and a
    QC / error choice."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text, self.qc = "", ""
        self.setSortRole(Qt.UserRole)

    def set(self, text: str | None = None, qc: str | None = None) -> None:
        self.text = self.text if text is None else text.strip().lower()
        self.qc = self.qc if qc is None else qc
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent):
        r = self.sourceModel().rows[source_row]
        if self.qc == "error" and not r.get("error") or self.qc in ("FAIL", "WARN", "PASS") and r.get("qc") != self.qc:
            return False
        if self.qc == "falls" and not r.get("phys_falls"):
            return False
        if self.text:
            cache = self.__dict__.setdefault("_hay", {})
            hit = cache.get(id(r))
            if hit is None or hit[0] is not r:  # (an id can be reused by a later row)
                hay = " ".join(str(r.get(k) or "") for k in ("name", "folder", "qc", "worst_problem", "main_loss",
                                                             "error", "labels", "kind", "phys_first_cause")).lower() \
                    + " " + LABEL_SOURCES.get(r.get("labels"), "")
                if len(cache) > 100000:
                    cache.clear()
                hit = cache[id(r)] = (r, hay)
            return all(w in hit[1] for w in self.text.split())
        return True

    def lessThan(self, a, b):
        return self.sourceModel().data(a, Qt.UserRole) < self.sourceModel().data(b, Qt.UserRole)


def _duration(s: float) -> str:
    """'45초', '12.5분', '3.2시간': a length of time as the dataset tab says it."""
    s = float(s or 0.0)
    return f"{s:.0f}초" if s < 120 else f"{s / 60:.1f}분" if s < 7200 else f"{s / 3600:.1f}시간"


class DatasetPanel(QWidget):
    """데이터셋 일괄 처리: folders of motions retargeted (with the 리타게팅 menu's corrections) and measured in the
    background, a row each in a table to sort and filter, the worst first if wanted; a double click opens a
    motion. Rows are cached (retlens.batch): a stopped run, or the same folders again, pick up where they were.
    The filter row and the progress show once there is something to filter or to wait for."""

    def __init__(self, win: "EditorWindow"):
        super().__init__()
        self.win = win
        self.folders: list[str] = []
        self._stop = False
        self._running = False
        self._filled: set[str] = set()  # columns some row has a value in
        self._trims: dict[str, dict] = {}  # 트리밍 records of the folders' tables (retlens.trims), by file key
        self._trim_item: Item | None = None  # the motion 트리밍 opened (closed when it moves on)
        self._trim_file: str | None = None  # ... the file it is on (opening, or open)
        self._trim_suggest: dict | None = None  # retlens.trims.suggest of that motion
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        add = QPushButton("폴더 추가...")
        add.setToolTip("촬영 세션 폴더를 고릅니다. 그 아래의 모션 파일을 모두 처리합니다(여러 폴더를 더할 수 있음)")
        add.clicked.connect(self._add_folder)
        top.addWidget(add)
        self.where = QLabel()
        self.where.setStyleSheet("color: gray")
        self.where.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        top.addWidget(self.where, 1)
        self.physics = QCheckBox("물리 (MuJoCo 보조 힘)")
        self.physics.setToolTip("모션마다 MuJoCo 골반 보조 힘 검사도 돌립니다(클립당 1–3초 더)")
        top.addWidget(self.physics)
        self.auto = QCheckBox("자동 라벨")
        self.auto.setToolTip("라벨 파일이 없는 모션은 규칙 파일대로 자동 라벨을 붙여 셉니다(규칙 파일: ⋯ 메뉴나 인스펙터)")
        top.addWidget(self.auto)
        self.correct = QCheckBox("모션마다 추천 보정")
        self.correct.setToolTip("리타게팅 메뉴의 보정 대신, 모션마다 비교 탭 '보정 효과'와 같은 방법으로 무결함 프레임이 "
                                "가장 많아지는 보정을 찾아 씁니다. 표의 '자동 보정' 열에 어떤 보정인지, '보정 전 무결함 프레임' "
                                "열에 보정 없이 몇 %였는지 나옵니다. 모션 하나에 몇 초 더 걸리고, 내보내기도 그 보정으로 씁니다")
        top.addWidget(self.correct)
        for box in (self.physics, self.auto, self.correct):  # the table made with other options says so
            box.toggled.connect(lambda _on: self._show_totals())
        self.start = QPushButton("시작")
        self.start.setToolTip("폴더의 모션을 리타게팅 메뉴의 보정(또는 모션마다 추천 보정)으로 리타게팅하고 잽니다. 처음 "
                              "리타게팅하는 모션은 하나에 수십 초, 계산해 둔 것은 바로 나옵니다")
        self.start.clicked.connect(self.run)
        top.addWidget(self.start)
        self.export_btn = QPushButton("내보내기...")
        self.export_btn.setToolTip("기준을 넘는 모션을 한 폴더에 로봇 모션·사람 모션·라벨·manifest로 모읍니다(트리밍 기록대로 자르고, 문제 구간을 잘라 낼 수 "
                                   "있음)")
        self.export_btn.clicked.connect(self.export)
        top.addWidget(self.export_btn)
        self.trim_btn = QPushButton("트리밍")
        self.trim_btn.setCheckable(True)
        self.trim_btn.setToolTip(
            "표의 모션을 하나씩 열어 앞뒤의 너무 긴 서 있기를 잘라 낼 곳을 정합니다. 열면 자를 곳이 미리 놓여 있습니다"
            f"(움직이기 {trims.PAD_S:g}초 전부터 멈추고 {trims.PAD_S:g}초 뒤까지). Q·W: 재생 위치에서 시작·끝 자르기(막대 끝을 "
            "끌어도 됨), PgDn: 기록하고 다음 모션, PgUp: 기록하고 이전 모션. 다른 줄을 두 번 눌러도 기록하고 넘어갑니다. "
            f"구간은 폴더의 {trims.TABLE}에 쌓이고 원본 파일은 그대로입니다. 그 구간대로 자른 파일은 '트리밍한 파일 저장'으로 만듭니다")
        self.trim_btn.toggled.connect(self._trim_toggled)
        top.addWidget(self.trim_btn)
        self.stop = QPushButton("멈춤")  # in 시작's place while it runs
        self.stop.setToolTip("지금 모션이 끝나면 멈춥니다. 다시 시작하면 남은 것부터 합니다")
        self.stop.setVisible(False)
        self.stop.clicked.connect(self._request_stop)
        top.addWidget(self.stop)
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setMaximumWidth(200)
        self.progress.setVisible(False)
        top.addWidget(self.progress)
        more = QToolButton()
        more.setText("⋯")
        more.setToolTip("자동 라벨 규칙 파일, CSV로 저장, 비우기")
        more.setPopupMode(QToolButton.InstantPopup)
        more.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        menu = QMenu(more)
        menu.addAction("자동 라벨 규칙 파일...", lambda: self.win.pick_label_rules())
        menu.addSeparator()
        self.a_trim_save = menu.addAction("트리밍한 파일 저장...", self.export_trimmed)
        self.a_trim_save.setToolTip("트리밍을 기록한 모션을 남길 구간만 잘라 새 파일로 저장합니다")
        self.a_csv = menu.addAction("CSV로 저장...", self._save_csv)
        self.a_clear = menu.addAction("비우기", self._clear)
        self.a_clear.setToolTip("폴더 목록과 표를 비웁니다(계산해 둔 결과는 남아, 다시 돌리면 바로 나옵니다)")
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(lambda: (self.a_csv.setEnabled(bool(self.model.rows)),
                                          self.a_trim_save.setEnabled(not self._running and bool(self.folders)),
                                          self.a_clear.setEnabled(not self._running and bool(self.folders or self.model.rows))))
        more.setMenu(menu)
        top.addWidget(more)
        lay.addLayout(top)
        self.trim_bar = QWidget()  # while 트리밍 is on
        tb = QHBoxLayout(self.trim_bar)
        tb.setContentsMargins(0, 0, 0, 0)
        self.trim_prev = QPushButton("◀ 기록하고 이전 (PgUp)")
        self.trim_prev.clicked.connect(lambda: self.trim_step(-1))
        tb.addWidget(self.trim_prev)
        self.trim_next = QPushButton("기록하고 다음 ▶ (PgDn)")
        self.trim_next.clicked.connect(lambda: self.trim_step(1))
        tb.addWidget(self.trim_next)
        self.trim_info = QLabel()
        self.trim_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.trim_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tb.addWidget(self.trim_info, 1)
        self.trim_save = QPushButton("트리밍한 파일 저장...")
        self.trim_save.setToolTip("트리밍을 기록한 모션을 모두 남길 구간만 잘라 새 파일로 저장합니다(FBX는 소품 파일도 함께, 로봇 모션도 "
                                  "고를 수 있음). 원본 파일은 그대로입니다")
        self.trim_save.clicked.connect(self.export_trimmed)
        tb.addWidget(self.trim_save)
        self.trim_bar.setVisible(False)
        lay.addWidget(self.trim_bar)
        self.headline = QLabel()  # the dataset's 무결함 프레임 (and before -> after with 자동 보정), once rows have it
        f = self.headline.font()
        f.setPointSizeF(f.pointSizeF() * 1.2)
        f.setBold(True)
        self.headline.setFont(f)
        self.headline.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.headline.setToolTip(dq.definition_ko() + "\n\n데이터셋 전체는 모든 모션의 시간을 합쳐 셉니다(긴 모션이 더 크게 "
                                 "셈)")
        self.headline.setVisible(False)
        lay.addWidget(self.headline)
        self.filter_row = QWidget()  # once there are rows
        mid = QHBoxLayout(self.filter_row)
        mid.setContentsMargins(0, 0, 0, 0)
        self.find = QLineEdit()
        self.find.setPlaceholderText("거르기: 이름·폴더·QC·문제·감점·오류 (띄어 쓰면 모두)")
        self.find.setClearButtonEnabled(True)
        self.find.textChanged.connect(lambda t: self.proxy.set(text=t))
        mid.addWidget(self.find, 1)
        self.qc = QComboBox()
        for text, key in (("전체", ""), ("QC FAIL", "FAIL"), ("QC WARN", "WARN"), ("QC PASS", "PASS"),
                          ("물리 넘어짐", "falls"), ("오류", "error")):
            self.qc.addItem(text, key)
        self.qc.currentIndexChanged.connect(lambda _i: self.proxy.set(qc=self.qc.currentData()))
        mid.addWidget(self.qc)
        self.filter_row.setVisible(False)
        lay.addWidget(self.filter_row)
        self.model = BatchModel(self)
        self.proxy = BatchFilter(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(-1, Qt.AscendingOrder)  # the files' order until a header is clicked (Qt starts descending)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.Interactive)
        head.setContextMenuPolicy(Qt.CustomContextMenu)
        head.customContextMenuRequested.connect(self._columns_menu)
        self.table.setToolTip("머리글을 눌러 정렬합니다(점수 낮은 순, 문제 긴 순 등). 두 번 누르거나 Enter: 그 모션을 엽니다. "
                              "Ctrl·Shift+클릭으로 여러 줄을 골라 한 번에 열고(Enter), Ctrl+C로 엑셀에 붙일 수 있게 "
                              "복사합니다. 머리글 우클릭: 보일 열")
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.doubleClicked.connect(self._open)
        for keys, fn in ((("Return", "Enter"), self.open_selected), (("Ctrl+C",), self.copy_selected)):
            a = QAction(self.table)  # on the table only: Enter and Ctrl+C mean other things elsewhere
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.setShortcutContext(Qt.WidgetShortcut)
            a.triggered.connect(fn)
            self.table.addAction(a)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._row_menu)
        lay.addWidget(self.table, 1)
        self.summary = QLabel()
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.summary)
        self._picked = self._saved_columns()
        self._apply_columns()
        self.add_folders([])
        self._show_totals()

    # ------------------------------------------------------------ columns
    def _saved_columns(self) -> dict[str, bool]:
        """The columns the user turned on or off (the header's menu), by key."""
        raw = self.win.settings.value("dataset/columns", "") if hasattr(self.win, "settings") else ""
        out = {}
        for part in str(raw or "").split(","):
            key, _, on = part.partition("=")
            if key:
                out[key] = on == "1"
        return out

    def _apply_columns(self) -> None:
        for c, (key, _t, _f) in enumerate(batch.COLUMNS):
            shown = self._picked.get(key, key in BATCH_SHOWN or (key in BATCH_WHEN_FILLED and key in self._filled))
            if self.table.isColumnHidden(c) == shown:
                self.table.setColumnHidden(c, not shown)

    def _columns_menu(self, pos) -> None:
        m = QMenu(self)
        for c, (key, title, _f) in enumerate(batch.COLUMNS):
            a = m.addAction(title)
            a.setCheckable(True)
            a.setChecked(not self.table.isColumnHidden(c))
            a.toggled.connect(lambda on, k=key: self._pick_column(k, on))
        m.addSeparator()
        m.addAction("처음 열로", lambda: self._pick_column(None, False))
        m.exec(self.table.horizontalHeader().mapToGlobal(pos))

    def _pick_column(self, key: str | None, on: bool) -> None:
        if key is None:  # back to the defaults
            self._picked = {}
        else:
            self._picked[key] = on
        if hasattr(self.win, "settings"):
            self.win.settings.setValue("dataset/columns", ",".join(f"{k}={int(v)}" for k, v in self._picked.items()))
        self._apply_columns()

    # ------------------------------------------------------------ actions
    def _add_folder(self) -> None:
        start = self.folders[-1] if self.folders else os.path.expanduser("~")
        path = QFileDialog.getExistingDirectory(self, "모션 폴더 고르기", start)
        if path:
            self.add_folders([path])

    def add_folders(self, folders: list[str]) -> None:
        for f in folders:
            f = os.path.abspath(f)
            if f not in self.folders:
                self.folders.append(f)
        self.where.setText(" · ".join(os.path.basename(f) or f for f in self.folders) or "폴더를 더하세요")
        self.where.setToolTip("\n".join(self.folders))
        self._load_trims()
        if not self.model.rows and not self._running:
            self._show_totals()

    def _clear(self) -> None:
        if self._running:
            return
        if self.trim_btn.isChecked():
            self.trim_btn.setChecked(False)  # records the motion it is on
        self._cache_fill += 1
        self._from_cache = False
        self._rows_opts = None
        self.folders = []
        self.model.clear()
        self._filled = set()
        self.add_folders([])
        self.progress.reset()
        self.filter_row.setVisible(False)
        self._apply_columns()
        self._show_totals()

    # ------------------------------------------------------------ 작업 세션
    def state(self, base_dir: str | None) -> dict:
        """This tab for a work session (session.dataset_state): folders, options, filter and sort."""
        col = self.table.horizontalHeader().sortIndicatorSection()
        key = batch.COLUMNS[col][0] if 0 <= col < len(batch.COLUMNS) else None
        desc = self.table.horizontalHeader().sortIndicatorOrder() == Qt.DescendingOrder
        return work.dataset_state(self.folders, self.physics.isChecked(), self.auto.isChecked(), self.find.text(),
                                  self.qc.currentData() or "", key, desc, base_dir, auto_correct=self.correct.isChecked())

    def fingerprint(self) -> tuple:
        """What of this tab a save would change, for the title's unsaved mark: folders and options (not the
        filter or sort, as the view's speed is not)."""
        return tuple(self.folders), self.physics.isChecked(), self.auto.isChecked(), self.correct.isChecked()

    _cache_fill = 0  # which fill from the cache is current (a newer one, a run or 비우기 drops the older)

    def restore(self, d: dict | None, base_dir: str | None) -> list[str]:
        """This tab as a work session saved it: folders, options, filter, sort, and the rows the batch cache has
        for those folders with these options (filled in the background; nothing is computed: 시작 does the rest).
        Notes for the user: folders not found (kept, so a save does not lose them), a run going on (left alone)."""
        if d is None:
            return []
        if self._running:
            return ["데이터셋 탭은 일괄 처리 중이라 세션의 데이터셋 탭을 열지 않았습니다"]
        notes, folders = [], []
        for ref in d.get("folders") or []:
            path = work.resolve(ref, base_dir, folder=True)
            if path is None:
                path = os.path.abspath(next(iter(work._candidates(ref, base_dir)), work.ref_text(ref)))
                notes.append(f"데이터셋 폴더를 찾지 못했습니다: {path}")
            folders.append(path)
        self._clear()
        self.physics.setChecked(bool(d.get("physics")))
        self.correct.setChecked(bool(d.get("auto_correct")))
        self.auto.setChecked(bool(d.get("auto_labels")))
        self.add_folders(folders)
        self.find.setText(d.get("find") or "")
        i = self.qc.findData(d.get("qc") or "")
        self.qc.setCurrentIndex(max(i, 0))
        keys = [k for k, _t, _f in batch.COLUMNS]
        if d.get("sort") in keys:
            self.table.sortByColumn(keys.index(d["sort"]), Qt.DescendingOrder if d.get("descending") else Qt.AscendingOrder)
        else:
            self.table.sortByColumn(-1, Qt.AscendingOrder)
        self.fill_from_cache()
        return notes

    def fill_from_cache(self) -> None:
        """The rows the batch cache already has for the folders with this tab's options, in the background."""
        self._cache_fill += 1
        token, folders = self._cache_fill, list(self.folders)
        if not folders:
            return
        opts = self._rows_opts = self.options()

        def work_():
            files = batch.motion_files([f for f in folders if os.path.isdir(f)])
            runner = self.runner(opts)
            rows = []
            for f in files:
                if token != self._cache_fill:
                    return
                row = runner.cached(f)
                if row is not None:
                    rows.append(row)
            self.win.bridge.gui.emit(lambda: self._cache_filled(token, len(files), rows))

        threading.Thread(target=work_, daemon=True, name="batch-cache").start()

    def _cache_filled(self, token: int, total: int, rows: list[dict]) -> None:
        if token != self._cache_fill or self._running:
            return
        self._filled = set()
        self._total, self._from_cache = total, True
        for r in rows:
            self._trim_cell(r)
            self._filled |= {k for k in BATCH_WHEN_FILLED
                             if r.get(k) not in (None, "") and (r.get(k) != 0 or k == "phys_falls")}
        self.model.set_rows(rows)
        self._apply_columns()
        self.filter_row.setVisible(bool(rows))
        self.proxy.invalidate()
        if rows:
            self.table.resizeColumnsToContents()
        self._show_totals()

    def _request_stop(self) -> None:
        self._stop = True
        self.stop.setEnabled(False)
        self.win.status("일괄 처리: 지금 모션이 끝나면 멈춥니다")

    def options(self) -> batch.BatchOptions:
        o = self.win.scene.opts
        rules = autolabel.rules_file() if self.auto.isChecked() else None
        return batch.BatchOptions(robot=o.robot, smooth=o.smooth, fps=o.fps, csv_fps=o.csv_fps,
                                  smpl_model_dir=o.smpl_model_dir, foot_flat=o.foot_flat,
                                  swing_clearance_cm=o.swing_clearance_cm, self_collision=o.self_collision,
                                  optimize=o.optimize, physics=self.physics.isChecked(), rules=rules or None,
                                  auto_correct=self.correct.isChecked())

    def runner(self, opts: batch.BatchOptions, log=None) -> batch.Batch:
        """A batch with these options."""
        return batch.Batch(opts, log=log or (lambda *_: None))

    def run(self) -> None:
        """Process the folders in the background; rows come in as they are done."""
        if self._running:
            return
        files = batch.motion_files(self.folders)
        if not files:
            self.win.status("일괄 처리: 모션 파일이 없습니다(폴더를 더하세요)", 5000)
            return
        opts = self._rows_opts = self.options()
        if self.auto.isChecked() and not opts.rules:
            self.win.status("일괄 처리: 자동 라벨 규칙 파일이 없습니다(⋯ > 자동 라벨 규칙 파일...). 라벨 파일만 셉니다", 8000)
        self._cache_fill += 1  # a fill from the cache still going is dropped: this run gives the rows
        self._from_cache = False
        self.model.clear()
        self._filled = set()
        self._begin(len(files))
        self._apply_columns()
        self._show_totals()
        runner = self.runner(opts, self.win.scene.log)

        def progress(done, total, row):
            self.win.bridge.gui.emit(lambda: self._row_done(done, total, row))

        def work():
            try:
                runner.run(files, progress=progress, cancel=lambda: self._stop)
            finally:
                self.win.bridge.gui.emit(self._finished)

        threading.Thread(target=work, daemon=True, name="batch").start()

    def _begin(self, total: int, what: str = "") -> None:
        """시작 / 내보내기 make way for 멈춤 and the progress."""
        self._stop, self._running, self._total = False, True, total
        self.start.setVisible(False)
        self.export_btn.setEnabled(False)
        self.trim_save.setEnabled(False)
        self.stop.setEnabled(True)
        self.stop.setVisible(True)
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.progress.setFormat(f"{what}%v / {total}")
        self.progress.setVisible(True)

    def _end(self) -> None:
        self._running = False
        self.start.setVisible(True)
        self.export_btn.setEnabled(True)
        self.stop.setVisible(False)
        self.progress.setVisible(False)
        self.trim_show()

    def _trims_of(self, files) -> dict[str, tuple[float, float]]:
        """The 트리밍 records of these files ({file key: (start_s, end_s)}), read again from the folders' tables."""
        self._load_trims()
        self.trim_show()
        keys = [trims.key(f) for f in files]
        return trims.ranges({k: self._trims[k] for k in keys if k in self._trims})

    def export(self) -> None:
        """데이터셋 내보내기 (retlens.dataset) of the folders with this tab's options, in the background."""
        title = "데이터셋 내보내기"
        if self._running:
            return
        files = batch.motion_files(self.folders)
        if not files:
            self.win.status(f"{title}: 모션 파일이 없습니다(폴더를 더하세요)", 5000)
            return
        if not self.trim_record_now():
            return
        start = os.path.join(os.path.dirname(self.folders[0]), "dataset_export")
        dlg = export_dialogs.DatasetExportDialog(self, getattr(self.win, "settings", None), len(files),
                                                 self.physics.isChecked(), start, self._trims_of(files))
        if dlg.exec() == QDialog.Accepted:
            self._export(title, "내보내기 ", len(files), *dlg.values())

    def export_trimmed(self) -> None:
        """트리밍한 파일 저장: the motions with a 트리밍 record cut to it, as new files (the person's own file, robot
        motions, or both), in the background."""
        title = "트리밍한 파일 저장"
        if self._running:
            return
        files = batch.motion_files(self.folders)
        if not self.trim_record_now():
            return
        recorded = self._trims_of(files)
        if not recorded:
            self.win.status(f"{title}: 트리밍을 기록한 모션이 없습니다(트리밍을 켜고 PgDn으로 기록하세요)", 6000)
            return
        start = os.path.join(os.path.dirname(self.folders[0]), "trimmed_export")
        dlg = export_dialogs.TrimExportDialog(self, getattr(self.win, "settings", None), len(files), recorded, start)
        if dlg.exec() == QDialog.Accepted:
            self._export(title, "저장 ", len(recorded), *dlg.values())

    def _export(self, title: str, what: str, count: int, out: str, eopts: dataset.ExportOptions) -> None:
        """Run the export the dialog gave in the background, its count in the progress bar."""
        if not export_dialogs.confirm_folder(self, out, title):
            return
        try:
            opts = self.options()
            exporter = dataset.Exporter(opts, eopts, out, runner=self.runner(opts, self.win.scene.log),
                                        log=self.win.scene.log)
        except Exception as e:
            QMessageBox.warning(self, title, f"{type(e).__name__}: {e}")
            return
        self._begin(count, what)
        folders = list(self.folders)

        def progress(done, total, name):
            self.win.bridge.gui.emit(lambda: (self.progress.setMaximum(total), self.progress.setValue(done)))

        def work():
            result = None
            try:
                result = exporter.run(folders, progress=progress, cancel=lambda: self._stop)
            except Exception as e:  # shown, never lost in the thread
                result = {"error": f"{type(e).__name__}: {e}"}
            finally:
                self.win.bridge.gui.emit(lambda: self._export_done(result, out, title))

        threading.Thread(target=work, daemon=True, name="export").start()

    def _export_done(self, m: dict | None, out: str, title: str = "데이터셋 내보내기") -> None:
        self._end()
        err = (m or {}).get("error", "?") if not m or m.get("error") else ""
        if self._close_after(f"{title} {f'못함 ({err})' if err else '멈춤' if m.get('stopped') else '끝'}: {out}"):
            return
        if not m or m.get("error"):
            QMessageBox.warning(self, title, f"내보내지 못했습니다: {(m or {}).get('error', '?')}")
            return
        text = export_dialogs.manifest_text(m)
        self.win.status(f"{title} {'멈춤' if m.get('stopped') else '끝'}: {text.splitlines()[0]}", 10000)
        export_dialogs.report(self, title,
                              f"{out}\n\n{text}\n\n뺀 것과 이유는 manifest.json의 excluded에 있습니다.",
                              out, self.win.open_path)

    def _row_done(self, done: int, total: int, row: dict) -> None:
        self._trim_cell(row)
        self.model.add(row)
        self.progress.setValue(done)
        filled = {k for k in BATCH_WHEN_FILLED  # a count of 0 says nothing, except 0 falls
                  if row.get(k) not in (None, "") and (row.get(k) != 0 or k == "phys_falls")}
        new = filled - self._filled
        if new:
            self._filled |= filled
            self._apply_columns()
        if done > 1:  # a column shown later, or a longer 자동 보정 name, fits its text (the first row sizes them all)
            cols = [k for k in new]
            text = row.get("correction") or ""
            if len(text) > getattr(self, "_correction_len", 0):
                self._correction_len = len(text)
                cols.append("correction")
            for k in dict.fromkeys(cols):
                self.table.resizeColumnToContents(next(c for c, (key, *_r) in enumerate(batch.COLUMNS) if key == k))
        self.filter_row.setVisible(True)
        now = time.monotonic()  # the totals go over every row: twice a second is enough while rows pour in
        if done >= total or now - getattr(self, "_totals_at", 0.0) > 0.5:
            self._totals_at = now
            self._show_totals()
        if done == 1:
            self.table.resizeColumnsToContents()

    def _finished(self) -> None:
        self._end()
        self._show_totals()
        for k in ("correction", "worst_problem"):  # the longest text is known now
            self.table.resizeColumnToContents(next(c for c, (key, *_r) in enumerate(batch.COLUMNS) if key == k))
        t = batch.totals(self.model.rows)
        self.win.status(f"일괄 처리 {'멈춤' if self._stop else '끝'}: 모션 {t['read']}개 · 오류 {t['errors']}개", 8000)
        self._close_after("일괄 처리 멈춤")

    def _close_after(self, what: str) -> bool:
        """종료 was asked while this ran (EditorWindow.closeEvent): close the window now that it has stopped (the
        result goes to the log, not a box). True when closing."""
        if not getattr(self.win, "_close_pending", False):
            return False
        self.win.scene.log(f"{what} - 창을 닫습니다")
        QTimer.singleShot(0, self.win.close)
        return True

    _total = 0  # files of the last run (or of the last fill from the cache)
    _rows_opts = None  # the options the rows were made with (another 리타게팅 menu correction since: said)
    _from_cache = False  # the rows came from the cache (a work session opened), not from a run

    def _show_totals(self) -> None:
        self.trim_show()  # its count of rows too
        if not self.model.rows:
            self.headline.setVisible(False)
            self.summary.setText("" if self._running else
                                 "폴더 추가...로 촬영 폴더를 고르고 시작을 누릅니다." if not self.folders else
                                 "시작을 누르면 폴더의 모션을 리타게팅하고 재서 한 줄씩 모읍니다.")
            return
        t = batch.totals(self.model.rows)
        parts = [f"모션 {t['read']}개", f"{t['total_s'] / 60:.1f}분", f"QC FAIL {t['qc_fail']}", f"WARN {t['qc_warn']}"]
        head = ""
        if t.get("good_frames_pct") is not None:  # the dataset's own number, above the table (retlens.data_quality)
            head = (f"데이터셋 무결함 프레임 {t['good_frames_pct']:.0f}% "
                    f"(잰 {_duration(t['quality_s'])} 중 {_duration(t['good_s'])})")
            if t.get("corrected") and t.get("good_frames_before_pct") is not None:
                head += (f" · 추천 보정으로 {t['good_frames_before_pct']:.0f}% → {t['good_frames_after_pct']:.0f}% "
                         f"(보정한 모션 {t['corrected']}개)")
        self.headline.setText(head)
        self.headline.setVisible(bool(head))
        n = len(self.model.rows)
        if not self._running and self._rows_opts is not None and self._rows_opts != self.options():
            parts.insert(0, "설정이 바뀌어 표는 이전 설정의 결과입니다(시작을 누르면 지금 설정으로 다시 계산)")
        if n < self._total and self._from_cache and not self._running:  # what the cache had for these options
            parts.insert(0, f"계산해 둔 결과 {n} / {self._total} (시작을 누르면 나머지를 계산)")
        elif n < self._total:  # still running, or stopped: how far it got
            parts.insert(0, f"{n} / {self._total} 처리" + ("" if self._running else " (멈춤, 다시 시작하면 남은 것부터)"))
        if self.physics.isChecked():
            parts.append(f"물리 넘어짐 있는 모션 {t['with_falls']}")
        parts += [f"{name} {t[k]}" for k, name in (("labelled", "라벨 있음"), ("with_objects", "물체 있음"),
                                                   ("phys_errors", "물리 오류"), ("errors", "오류")) if t.get(k)]
        self.summary.setText(" · ".join(parts))

    def _row(self, index) -> dict:
        return self.model.rows[self.proxy.mapToSource(index).row()]

    def _open(self, index) -> None:
        row = self._row(index)
        if row.get("file"):
            if self.trim_btn.isChecked():
                self.trim_open(row)
            else:
                self.win.add_paths([row["file"]])

    def selected_rows(self) -> list[dict]:
        """The rows picked in the table, in the order shown."""
        idx = sorted(self.table.selectionModel().selectedRows(), key=lambda i: i.row())
        return [self._row(i) for i in idx]

    def open_selected(self) -> None:
        """Enter / 선택한 N개 열기: the picked rows' motions (those that read), in the order shown."""
        rows = [r for r in self.selected_rows() if r.get("file") and not r.get("error")]
        if rows and self.trim_btn.isChecked():  # 트리밍 has one motion open at a time: the first picked
            self.trim_open(rows[0])
        elif rows:
            self.win.add_paths([r["file"] for r in rows])

    def copy_selected(self) -> None:
        """Ctrl+C: the picked rows (all when none is), the columns shown, as tab-separated text with the column names
        first: pastes into Excel as cells."""
        rows = self.selected_rows() or [self.model.rows[self.proxy.mapToSource(self.proxy.index(r, 0)).row()]
                                        for r in range(self.proxy.rowCount())]
        cols = [c for c in range(len(batch.COLUMNS)) if not self.table.isColumnHidden(c)]
        cols.sort(key=lambda c: self.table.horizontalHeader().visualIndex(c))

        def text(r, c):
            key, _t, fmt = batch.COLUMNS[c]
            v = LABEL_SOURCES.get(r.get(key), r.get(key)) if key == "labels" else batch.cell(r, key, fmt)
            return str(v if v is not None else "").replace("\t", " ").replace("\n", " ")

        lines = ["\t".join(batch.COLUMNS[c][1] for c in cols)] + ["\t".join(text(r, c) for c in cols) for r in rows]
        QApplication.clipboard().setText("\r\n".join(lines) + "\r\n")
        self.win.status(f"데이터셋 표 {len(rows)}줄을 복사했습니다 (엑셀에 붙여 넣기)", 5000)

    def _row_menu(self, pos) -> None:
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        row = self._row(index)
        if not row.get("file"):
            return
        picked = self.selected_rows()
        m = QMenu(self)
        if row in picked and len(picked) > 1:
            m.addAction(f"선택한 {len(picked)}개 열기", self.open_selected)
            m.addAction(f"선택한 {len(picked)}줄 복사 (엑셀용)", self.copy_selected)
        else:
            if self.trim_btn.isChecked():
                m.addAction("트리밍으로 열기", lambda: self.trim_open(row))
            m.addAction("열기", lambda: self.win.add_paths([row["file"]]))
            m.addAction("파일 위치 열기", lambda: self.win.show_in_folder(row["file"]))
            m.addAction("이 줄 복사 (엑셀용)", lambda: (self.table.selectRow(index.row()), self.copy_selected()))
        m.exec(self.table.viewport().mapToGlobal(pos))

    def _save_csv(self) -> None:
        if not self.model.rows:
            self.win.status("저장할 표가 없습니다", 4000)
            return
        start = os.path.join(self.folders[0] if self.folders else os.path.expanduser("~"), "retlens_batch.csv")
        path, _ = QFileDialog.getSaveFileName(self, "일괄 처리 표 저장", start, "CSV (*.csv)")
        if path:
            self.win.status(f"저장함: {batch.write_csv(self.model.rows, path)}", 6000)

    # ------------------------------------------------------------ 트리밍 (retlens.trims)
    # One motion of the table open at a time with its cut ends placed (its record, else trims.suggest); Q / W move them
    # to the playhead, PgDn / PgUp (or another row) record its kept time in the folder's table and go on.
    _trim_owned = False  # 트리밍 opened the motion it is on (closed when it moves on), not the user
    _trim_failed = False  # the file it is on did not open

    def trim_item(self) -> Item | None:
        """The motion 트리밍 is on (None: off, still opening, or closed by the user). 다시 리타게팅 (or 추천 보정
        적용) puts a new motion in its place, with its name and file: that one is it from then on."""
        it = self._trim_item
        if it is None:
            return None
        items = self.win.scene.items
        if it not in items:
            k = trims.key(self._trim_file) if self._trim_file else None
            it = next((x for x in items if x.label == it.label and k and trims.key(x.source) == k), None)
            if it is None:
                return None
            self._trim_item = it
        return it

    def trim_record_now(self) -> bool:
        """Closing the window, 새 작업 세션 or opening another session while 트리밍 is on: the motion it is on recorded,
        as turning 트리밍 off does (it stays open). False when it could not be written (a box said why)."""
        it = self.trim_item() if self.trim_btn.isChecked() else None
        return it is None or self._trim_record(it)

    def trim_opening(self) -> bool:
        """트리밍 moved to a motion that is still opening (Q / W wait for it)."""
        return bool(self.trim_btn.isChecked() and self._trim_file and self._trim_item is None and
                    not self._trim_failed)

    def _load_trims(self) -> None:
        """The 트리밍 records of the folders' tables (a deeper folder's table wins, as trims.table_for writes there)."""
        out = {}
        for d in sorted(self.folders, key=len):
            try:
                out.update(trims.read(os.path.join(d, trims.TABLE)))
            except (OSError, ValueError) as e:
                self.win.scene.log(f"트리밍 표를 읽지 못함: {d}: {e}")
        self._trims = out
        for r in self.model.rows:
            self._trim_cell(r)
        self._trim_column_changed()

    def _trim_cell(self, row: dict) -> None:
        """The row's 트리밍 column from the records."""
        rec = self._trims.get(trims.key(row["file"])) if self._trims and row.get("file") else None
        row["trim"] = trims.text(rec)

    def _trim_column_changed(self, rows: range | None = None) -> None:
        c = next(c for c, (k, *_r) in enumerate(batch.COLUMNS) if k == "trim")
        rows = range(len(self.model.rows)) if rows is None else rows
        if len(rows):
            self.model.dataChanged.emit(self.model.index(rows[0], c), self.model.index(rows[-1], c))
        if any(r.get("trim") for r in self.model.rows) != ("trim" in self._filled):
            self._filled ^= {"trim"}
            self._apply_columns()

    def _trim_toggled(self, on: bool) -> None:
        self.trim_bar.setVisible(on)
        for a in (self.win.a_trim_next, self.win.a_trim_prev):
            a.setEnabled(on)
        if on:
            self._load_trims()
            row = self._trim_neighbour(None, 1, unrecorded=True)  # where the work stopped
            if row is not None:
                self.trim_open(row)
        else:
            it = self.trim_item()
            if it is not None:
                self._trim_record(it)  # it stays open
            self._trim_item = self._trim_file = self._trim_suggest = None
        self.trim_show()

    def _shown_rows(self) -> list[dict]:
        """The table's rows as shown (sorted and filtered) that can be opened."""
        rows = (self._row(self.proxy.index(r, 0)) for r in range(self.proxy.rowCount()))
        return [r for r in rows if r.get("file") and not r.get("error")]

    def _trim_neighbour(self, path: str | None, d: int, unrecorded: bool = False) -> dict | None:
        """The row after (d = 1) or before (-1) path's in the order shown (from the top or the bottom without path);
        unrecorded: the first such without a record. None at the end."""
        rows = self._shown_rows()
        keys = [trims.key(r["file"]) for r in rows]
        k = trims.key(path) if path else None
        i = keys.index(k) if k in keys else (-1 if d > 0 else len(rows))
        j = i + d
        while 0 <= j < len(rows):
            if not unrecorded or keys[j] not in self._trims:
                return rows[j]
            j += d
        return None

    def trim_step(self, d: int) -> None:
        """PgDn / PgUp: record the motion it is on and open the next / previous row of the table."""
        if not self.trim_btn.isChecked():
            return
        row = self._trim_neighbour(self._trim_file, d)
        if row is None:
            it = self.trim_item()
            ok = it is not None and self._trim_record(it)
            self.win.status(f"트리밍: 표의 {'마지막' if d > 0 else '첫'} 모션입니다" + (" (기록함)" if ok else ""), 6000)
            self.trim_show()
            return
        self.trim_open(row)

    def trim_open(self, row: dict) -> None:
        """트리밍 on this row's motion: the one it is on recorded and closed first (it stays when that fails), this
        one opened (or its open copy used) with its cut ends from its record, else from trims.suggest."""
        path = row.get("file")
        if not path or row.get("error"):
            return
        same = self._trim_file is not None and trims.key(self._trim_file) == trims.key(path)
        if same and (self.trim_item() is not None or _path_key(path) in self.win._open_hooks):
            self._trim_select(path)  # on it already (or opening it)
            return
        if not self._trim_leave():
            return
        self._trim_file, self._trim_item, self._trim_suggest, self._trim_failed = path, None, None, False
        self._trim_select(path)
        it = next((x for x in self.win.scene.items if trims.key(x.source) == trims.key(path)), None)
        if it is not None:  # the user has it open: used as it is, and left open
            self._trim_ready(it, own=False)
        else:
            self.win._open_hooks[_path_key(path)] = self._trim_ready
            self.win.add_paths([path])
        self.trim_show()

    def _trim_ready(self, item: Item | None, own: bool = True) -> None:
        """The motion opened for 트리밍 (None: it did not): its cut ends placed (two undo steps), the playhead at
        its kept start."""
        if item is None:
            self._trim_failed = True
            self.trim_show()
            return
        if self._trim_file is None or trims.key(item.source) != trims.key(self._trim_file):
            if own and self.trim_btn.isChecked() and not self.win.scene.cut_spans(item):  # it moved on while this
                # opened: not looked at, closed (turned off: left open)
                self.win.scene.remove(item, record=False)
            return
        sc = self.win.scene
        self._trim_item, self._trim_owned = item, own
        h = measured_human(item)
        self._trim_suggest = trims.suggest(h) if h is not None and h.kind != "markers" else None
        rec = self._trims.get(trims.key(item.source))
        dur, frame = item.robot.duration, 1.0 / max(item.robot.fps, 1e-6)
        if not sc.cut_spans(item):
            a, b = ((rec["start_s"], rec["end_s"]) if rec else
                    (self._trim_suggest["start_s"], self._trim_suggest["end_s"]) if self._trim_suggest else (0.0, dur))
            if a > 0.5 * frame:
                sc.trim(item, "start", a, ())
            if b < dur - 0.5 * frame:
                sc.trim(item, "end", b)
        lo, _hi = sc.kept_bounds(item)
        self.win.select(item)
        sc.seek(item.offset + lo)
        self.win._refresh_label_actions()
        self.trim_show()

    def _trim_leave(self) -> bool:
        """Record the motion it is on and close it when 트리밍 opened it; False when it has to stay (not recorded,
        or unsaved label edits kept)."""
        it = self.trim_item()
        if it is None:
            if self._trim_item is not None and self._trim_file:  # opened, then closed by the user (Delete)
                name, rec = os.path.basename(self._trim_file), self._trims.get(trims.key(self._trim_file))
                self.win.status(f"트리밍: {name}은(는) 닫혀 있어 다시 기록하지 않았습니다. 표에는 전에 기록한 "
                                f"{trims.text(rec)}s가 남아 있습니다" if rec else
                                f"트리밍: {name}은(는) 닫혀 있어 기록하지 않았습니다", 8000)
            self._trim_item = None
            return True
        if not self._trim_record(it):
            return False
        if self._trim_owned:
            sc = self.win.scene
            if sc.labels_dirty(it) and not self.win._confirm_discard_labels([it], "다음 모션으로 넘어가면", trims=False):
                return False
            sc.remove(it, record=False)
        self._trim_item = None
        return True

    def _trim_record(self, item: Item) -> bool:
        """The motion's kept time (from the end of a cut at its start to the start of a cut at its end) into its
        folder's table; False (and a box saying why) when the table could not be written."""
        sc = self.win.scene
        lo, hi = sc.kept_bounds(item)
        table = trims.table_for(item.source, self.folders)
        try:
            row = trims.record(table, item.source, lo, hi, item.robot.duration, self._trim_suggest)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "트리밍 기록", f"기록하지 못했습니다: {e}\n\n{table}\n\n표 파일이 엑셀 같은 다른 "
                                               "프로그램에 열려 있으면 닫고 다시 하세요.")
            return False
        k = trims.key(item.source)
        self._trims[k] = row
        sc.trim_saved[item] = sc._trim(item)  # recorded: closing it does not ask about unsaved cut time
        hit = [i for i, r in enumerate(self.model.rows) if r.get("file") and trims.key(r["file"]) == k]
        for i in hit:
            self._trim_cell(self.model.rows[i])
            self._trim_column_changed(range(i, i + 1))
        self.win.status(f"트리밍 기록: {item.label} {lo:.2f}–{hi:.2f}s ({table})", 6000)
        return True

    def _trim_select(self, path: str) -> None:
        """The row of path picked and scrolled to."""
        k = trims.key(path)
        for r in range(self.proxy.rowCount()):
            row = self._row(self.proxy.index(r, 0))
            if row.get("file") and trims.key(row["file"]) == k:
                self.table.selectRow(r)
                self.table.scrollTo(self.proxy.index(r, 0))
                return

    def trim_show(self) -> None:
        """The 트리밍 line: how many motions are recorded and what the one it is on keeps."""
        if not self.trim_btn.isChecked():
            return
        files = [r["file"] for r in self.model.rows if r.get("file") and not r.get("error")]
        done = sum(trims.key(f) in self._trims for f in files)
        it = self.trim_item()
        if not files:
            text = "표에 모션이 없습니다. 폴더를 더하고 시작을 누르세요"
        elif it is not None:
            lo, hi = self.win.scene.kept_bounds(it)
            dur, s = it.robot.duration, self._trim_suggest
            rec = self._trims.get(trims.key(it.source))
            text = f"{it.label}: 남길 구간 {lo:.2f}–{hi:.2f}s (앞 {lo:.1f}초, 뒤 {max(dur - hi, 0.0):.1f}초 자름)"
            if s:
                text += f" · 서 있기 처음 {s['still_start_s']:.1f}초, 끝 {s['still_end_s']:.1f}초"
            if rec and abs(rec["start_s"] - lo) < 1e-3 and abs(rec["end_s"] - hi) < 1e-3:
                text += " · 기록됨"
        elif self._trim_file and self._trim_failed:
            text = f"{os.path.basename(self._trim_file)}을(를) 열지 못했습니다 (PgDn: 다음)"
        elif self._trim_file:
            text = f"{os.path.basename(self._trim_file)} 여는 중…"
        else:
            text = "줄을 두 번 누르거나 PgDn으로 시작합니다"
        self.trim_save.setEnabled(not self._running and bool(self._trims or it is not None))
        self.trim_info.setText(f"기록 {done}/{len(files)} · {text} · Q·W: 재생 위치에서 시작·끝 자르기")
        self.trim_info.setToolTip(self.trim_info.text())


class SegmentModel(QAbstractTableModel):
    """The inspector's list of a motion's segments: track (with several), label, start, end. With on_edit, the
    label, start and end can be edited: on_edit(segment, field, value) is called once the editor has closed
    (the edit replaces the labels, which resets this list)."""

    def __init__(self, it: Item, segs: list, multi: bool, parent=None, on_edit=None):
        super().__init__(parent)
        self.it, self.segs, self.multi, self.on_edit = it, segs, multi, on_edit
        self.heads = (["트랙"] if multi else []) + ["라벨", "시작 (s)", "끝 (s)"]
        self._icons: dict[tuple, QIcon] = {}

    def set_segments(self, segs: list) -> None:
        self.beginResetModel()
        self.segs = segs
        self.endResetModel()

    def flags(self, index):
        f = super().flags(index)
        return f | Qt.ItemIsEditable if self.on_edit is not None and index.column() >= self.multi else f

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or self.on_edit is None:
            return False
        seg, field = self.segs[index.row()], ("label", "start", "end")[index.column() - self.multi]
        QTimer.singleShot(0, lambda: self.on_edit(seg, field, value))  # not inside the editor's commit
        return True

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.segs)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.heads)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        return self.heads[section] if role == Qt.DisplayRole and orientation == Qt.Horizontal else None

    def data(self, index, role=Qt.DisplayRole):
        s = self.segs[index.row()]
        c = index.column() - self.multi  # -1 track, 0 label, 1 start, 2 end
        if role == Qt.DisplayRole:
            return (s.track, s.label, f"{s.start:.3f}", f"{s.end:.3f}")[c + 1]
        if role == Qt.EditRole:
            return (s.track, s.label, s.start, s.end)[c + 1]
        if role == Qt.ToolTipRole:
            return segment_text(self.it, s)
        if role == Qt.DecorationRole and c == 0:
            rgb = motion_labels.color_for(s)
            if rgb not in self._icons:
                self._icons[rgb] = color_icon(rgb)
            return self._icons[rgb]
        if role == Qt.TextAlignmentRole and c >= 1:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None


class SegmentDelegate(QStyledItemDelegate):
    """Editors of the segment list: a label from the label definition files and the ones in use (or a new one), a
    time on the motion's frames."""

    def __init__(self, model: SegmentModel, names, parent=None):
        """names(track, motion): the labels to offer (MotionScene.label_names)."""
        super().__init__(parent)
        self.model, self.names = model, names

    def createEditor(self, parent, option, index):
        if index.column() - self.model.multi == 0:
            box = QComboBox(parent)
            box.setEditable(True)
            box.setInsertPolicy(QComboBox.NoInsert)
            box.setMaxVisibleItems(25)
            box.addItems(self.names(self.model.segs[index.row()].track, self.model.it))
            return box
        spin = QDoubleSpinBox(parent)
        spin.setDecimals(3)
        spin.setRange(0.0, 1e6)
        spin.setSingleStep(1.0 / max(self.model.it.robot.fps, 1.0))
        return spin

    def setEditorData(self, editor, index):
        value = index.data(Qt.EditRole)
        if isinstance(editor, QComboBox):
            editor.setEditText(str(value))
        else:
            editor.setValue(float(value))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText() if isinstance(editor, QComboBox) else editor.value(), Qt.EditRole)


class _PickEnter(QObject):
    """Enter in LabelPickDialog's filtered list with no row picked: a label typed in full (any case) is taken at once;
    the one label holding the text goes into the box; else the list only closes (Enter again takes the text as
    typed). A child of the list, so it goes with it."""

    def __init__(self, box: QComboBox, names: list[str], accept, parent: QObject):
        super().__init__(parent)
        self.box, self.names, self.take = box, names, accept

    def eventFilter(self, obj, e):
        if e.type() != QEvent.KeyPress or e.key() not in (Qt.Key_Return, Qt.Key_Enter) \
                or not isinstance(obj, QAbstractItemView) or obj.currentIndex().isValid():
            return False
        t = self.box.lineEdit().text().strip()
        same = next((n for n in self.names if n.lower() == t.lower()), None)
        model = obj.model()
        only = model.index(0, 0).data() if model is not None and model.rowCount() == 1 else None
        obj.hide()
        if same is not None:
            self.box.setEditText(same)
            self.take()
        elif only:
            self.box.setEditText(only)
        return True


class LabelPickDialog(QDialog):
    """A label for a segment (라벨 바꾸기, 구간 추가): every label the label definition files give (the 자동 라벨 rule
    file of the motion's labels and the 자동 라벨 규칙 setting; the segment's track first), then the ones in use. A
    new label may be typed; typing filters the list. The line under it says what the definition gives the label
    shown, or that it is not defined."""

    def __init__(self, parent, title: str, text: str, scene, track: str, current: str = "", item=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(380)
        names = scene.label_names(track, item)
        defined, files = scene.label_definitions(item)
        self.defined = {}  # label -> (track, long name): the first definition, the segment's track before others
        for lane in sorted(defined, key=lambda lane: lane != track):
            for d in defined[lane]:
                self.defined.setdefault(d["label"], (lane, d.get("name") or ""))
        self.files = files
        lab = item.labels if item is not None else None
        try:
            self.rules_set = bool(autolabel.rules_file()) or bool(lab is not None and lab.auto and lab.path)
        except Exception:  # noqa: BLE001 - a settings file that cannot be read: no setting
            self.rules_set = False
        if current and current not in names:
            names.insert(0, current)
        names = names or [motion_labels.NEW_LABEL]
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(text))
        self.box = QComboBox()
        self.box.setEditable(True)
        self.box.setInsertPolicy(QComboBox.NoInsert)
        self.box.setMaxVisibleItems(25)
        for i, n in enumerate(names):
            self.box.addItem(n)
            if n in self.defined:
                lane, long = self.defined[n]
                self.box.setItemData(i, f"{lane or '이름 없는'} 트랙" + (f" · {long}" if long else ""), Qt.ToolTipRole)
        done = QCompleter(names, self.box)  # typing shows the labels holding the text, wherever it is in them
        done.setFilterMode(Qt.MatchContains)
        done.setCaseSensitivity(Qt.CaseInsensitive)
        done.setCompletionMode(QCompleter.PopupCompletion)
        self.box.setCompleter(done)
        self.names = names
        pop = done.popup()
        pop.installEventFilter(_PickEnter(self.box, names, self.accept, pop))  # Enter in the filtered list
        self.box.setCurrentIndex(names.index(current) if current in names else 0)
        lay.addWidget(self.box)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: gray")
        lay.addWidget(self.hint)
        if files:
            n_def = len(self.defined)
            src = QLabel(f"라벨 정의 {n_def}개: " + ", ".join(os.path.basename(f) for f in files))
            src.setToolTip("\n".join(files) + "\n(자동 라벨 규칙 파일: 환경 설정이나 인스펙터 > 라벨 > 규칙 파일...)")
            src.setStyleSheet("color: gray")
            lay.addWidget(src)
        self.box.currentTextChanged.connect(self._show)
        self._show(self.box.currentText())
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _show(self, text: str) -> None:
        t = text.strip()
        if t in self.defined:
            lane, long = self.defined[t]
            self.hint.setText(f"라벨 정의: {lane or '이름 없는'} 트랙" + (f" · {long}" if long else ""))
        elif not t:
            self.hint.setText("라벨 이름이 비었습니다")
        elif self.files:
            self.hint.setText("라벨 정의 파일에 없는 라벨입니다 (이 이름으로 새로 붙임)")
        elif self.rules_set:
            self.hint.setText("라벨 정의 파일(자동 라벨 규칙)을 찾거나 읽지 못해 열린 모션의 라벨만 보입니다. "
                              "자동 라벨을 눌러 보면 이유가 나옵니다")
        else:
            self.hint.setText("라벨 정의 파일(자동 라벨 규칙)이 정해지지 않아 열린 모션의 라벨만 보입니다. "
                              "환경 설정이나 인스펙터 > 라벨 > 규칙 파일...에서 고릅니다")

    def label(self) -> str | None:
        t = self.box.currentText().strip()
        return t or None


def segment_text(it: Item, s: motion_labels.Segment) -> str:
    """Hover text of a labelled segment: its label, time and frames (at the motion's fps), track and note."""
    f0, f1 = int(round(s.start * it.robot.fps)), int(round(s.end * it.robot.fps)) - 1
    lines = [s.label + (f" · {s.name}" if s.name else ""),
             f"{s.start:.2f} – {s.end:.2f} s ({s.duration:.2f} s) · 프레임 {f0} – {max(f0, f1)}"]
    extra = " · ".join(x for x in (f"트랙 {s.track}" if s.track else "", s.note) if x)
    return "\n".join(lines + ([extra] if extra else []))


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _score(item: Item) -> str:
    """A motion's 리타게팅 점수 for messages; '-' when it has none (a robot motion, a C3D, a robot without limbs)."""
    s = item.metrics.get("retarget_score")
    return f"{s:.0f}" if isinstance(s, (int, float)) else "-"


def _open_error(path: str, e: BaseException) -> str:
    """'<file>: why' of a motion file that did not open (모션을 열지 못했습니다): a missing file said so; RetLens's own
    (Korean) messages as they are, without the exception's name or the file name twice; Python's own (English) ones
    with the exception's name, which tells what failed."""
    name = os.path.basename(path)
    if isinstance(e, FileNotFoundError) and e.filename and _path_key(str(e.filename)) == _path_key(path):
        return f"{name}: 파일이 없습니다"
    msg = str(e).strip()
    if not any("가" <= ch <= "힣" for ch in msg):
        msg = f"{type(e).__name__}: {msg}" if msg else type(e).__name__
    return msg if msg.startswith(name) else f"{name}: {msg}"


def _pick_label_file(files: list[str], source: str) -> str:
    """Of the label files dropped with one motion, the one opening it would pick (its own names
    first, in motion_labels' order), else the first dropped."""
    order = {_path_key(p): i for i, p in enumerate(motion_labels.candidates(source))}
    return min(files, key=lambda f: order.get(_path_key(f), len(order)))


def _motion_for_label(label: str, motions: list[str], prefer: str | None = None) -> str | None:
    """The motion file a label file is named after (02_01.labels.csv -> 02_01.bvh, else the same take
    02_01_stageii.npz); of several, the one in the label file's folder, else `prefer`, else the first."""
    stem = motion_labels.stem_of(label).lower()
    name = lambda m: os.path.splitext(os.path.basename(m))[0].lower()
    named = [m for m in motions if name(m) == stem] or \
        [m for m in motions if motion_labels.same_take(name(m)) == motion_labels.same_take(stem)]
    here = [m for m in named if _path_key(os.path.dirname(m)) == _path_key(os.path.dirname(label))]
    chosen = [m for m in named if prefer is not None and _path_key(m) == _path_key(prefer)]
    pick = here or chosen or named
    return pick[0] if pick else None


def labels_text(it: Item, lab=None) -> str:
    """The inspector's line about a motion's labels (lab: as read once by the caller; None: none)."""
    if lab is None:
        stem = os.path.splitext(os.path.basename(it.source))[0]
        return (f"라벨 파일이 없습니다. 모션 옆에 {stem}.labels.csv 같은 파일을 두면 열 때 붙고, 아래 '불러오기'나 "
                "타임라인 우클릭으로 아무 라벨 파일이나 붙일 수 있습니다. '자동 라벨'은 규칙 파일대로 사람 동작을 보고 붙이고, "
                "'＋ 구간'으로 직접 만들 수도 있습니다.")
    head = rel(lab.path).replace("\\", "/") if lab.path else ("새로 만든 라벨" if lab.edited else "라벨")
    if lab.auto:
        head = f"자동 라벨 · {lab.auto}" + (" · 편집함" if lab.edited else "") + (f"\n규칙 파일 {head}" if lab.path else "")
        if lab.error:
            return f"{head}\n자동 라벨을 붙이지 못함: {lab.error}"
    if lab.error:
        return f"{head}\n라벨 파일을 쓰지 못함: {lab.error}"
    tracks = [t for t in lab.tracks if t]
    text = f"{head}\n구간 {len(lab.segments)}개" + (f" · 트랙 {len(tracks)}개 ({', '.join(tracks)})" if tracks else "")
    return text + "".join(f"\n· {'불러올 때: ' if lab.edited else ''}{n}" for n in lab.notes)


def short_text(v: str, limit: int = 18) -> str:
    """'넘어짐 1회; 보조 힘 > 체중 20%: 프레임 62.8%; ...' -> '넘어짐 1회 외 2' for narrow table cells."""
    parts = [p.strip() for p in v.split(";") if p.strip()]
    s = parts[0] + (f" 외 {len(parts) - 1}" if len(parts) > 1 else "") if parts else v
    return s if len(s) <= limit else s[:limit - 1] + "…"


# ------------------------------------------------------------------------------ settings
OK_COLOR, WARN_COLOR, BAD_COLOR = "#5cb85c", "#e0a030", "#e05050"


def same_robot_spec(a: str, b: str) -> bool:
    """Do two robot specs (registry key or model path) name the same model file? A path to a shipped G1 file is
    that built-in model's key, and '' the built-in G1 (robot_profile.canonical), as loading them treats them."""
    from ..robot_profile import BUILTIN_FILES, canonical

    def norm(s):
        s = canonical(s)
        return s if s in BUILTIN_FILES else os.path.normcase(os.path.abspath(s))

    return norm(a) == norm(b)


def check_html(c: settings.Check) -> str:
    """One line of a check: ✓ what was found, or ⚠/✗ what is missing, what it is for and how to fix it."""
    if c.ok:
        what = c.detail or c.path
        return f"<span style='color:{OK_COLOR}'>✓</span> {escape(what)}" + (
            f" <span style='color:gray'>({escape(c.path)})</span>" if c.path and c.detail and c.key != "library" else "")
    color, mark = (BAD_COLOR, "✗") if c.required else (WARN_COLOR, "⚠")
    text = f"<span style='color:{color}'>{mark} {escape(c.detail or '없음')}</span>"
    if c.needed_for:
        text += f"<br><span style='color:gray'>쓸 수 없는 기능: {escape(c.needed_for)}</span>"
    if c.hint:
        text += f"<br><span style='color:gray'>{escape(c.hint)}</span>"
    return text


class SettingsDialog(QDialog):
    """환경 설정: where the external programs and the folders are, each checked as it is typed.
    Empty fields mean "find it" (environment variables, the usual install places)."""
    ROWS = [  # key, label, picks a file (filter) or a folder (None), settings field
        ("robot", "로봇 모델", "로봇 모델 MJCF / URDF (*.xml *.urdf);;모든 파일 (*)", "robot_model"),
        ("isaac", "Isaac Sim", "Isaac Sim python.bat (python.bat);;모든 파일 (*)", "isaac_python"),
        ("blender", "Blender 4.5", "blender.exe (blender.exe);;모든 파일 (*)", "blender"),
        ("smpl", "SMPL-X 모델 폴더", None, "smpl_model_dir"),
        ("gmt", "GMT 폴더", None, "gmt_dir"),
        ("robot_usd", "로봇 USD (선택)", "USD (*.usd *.usda *.usdc *.usdz);;모든 파일 (*)", "robot_usd"),
        ("video", "동영상 저장 폴더", None, "video_dir"),
        ("label_rules", "자동 라벨 규칙 파일", "규칙 파일 (*.yaml *.yml *.json);;모든 파일 (*)", "label_rules"),
    ]
    TIPS = {"robot": "리타게팅하고 보여 주는 로봇입니다. 아무 휴머노이드의 MJCF(.xml)나 URDF(.urdf)를 고르면 다리·팔·발과 "
                     "관절 역할을 모델에서 찾습니다(떠 있는 몸통, 다리 둘, 팔 둘이 있어야 함). 내장 로봇은 이름으로 적습니다: "
                     "unitree_g1 (내장 Unitree G1, 비우면 이것), unitree_g1_with_hands (G1 + Dex3 손). "
                     "바꾸면 다시 시작할 때 적용됩니다.",
            "isaac": "개발용: Isaac 녹화와 물리 모드의 '보조 힘 (Isaac)'에 씁니다. 설치 폴더(python.bat이 있는 곳)나 "
                     "python.bat을 고르세요.",
            "robot_usd": "Isaac이 시뮬레이션·녹화에 쓰는 로봇 USD입니다. 비우면 NVIDIA 에셋 서버의 Unitree G1을 받아 씁니다"
                         "(인터넷 필요). 오프라인이면 로컬에 둔 G1 USD(참조 파일 포함)나 사내 Nucleus 주소를 지정하세요. "
                         "바꾸면 물리 결과를 따로 계산합니다.",
            "blender": "FBX 파일을 읽을 때 씁니다. blender.exe를 고르세요.",
            "smpl": "AMASS SMPL-X 파일을 열 때 씁니다. smplx\\SMPLX_NEUTRAL.npz가 들어 있는 폴더를 고르세요.",
            "gmt": "물리 모드의 균형 제어 '추적 정책 (GMT)'에 씁니다. assets\\pretrained_checkpoints\\pretrained.pt가 있는 "
                   "GMT 폴더를 고르세요(설치 도우미가 받으면 자동으로 채워짐).",
            "video": "'동영상 저장'이 MP4를 쓰는 폴더입니다. MP4는 ffmpeg로 만듭니다(PATH나 C:\\ffmpeg\\bin. 없으면 GIF).",
            "label_rules": "자동 라벨에 쓰는 규칙 파일(YAML·JSON)입니다. 라벨러를 부르는 파일도 됩니다. 인스펙터 > 라벨 > "
                     "규칙 파일...에서 고르는 것과 같은 설정입니다. 비우면 RetLens에 들어 있는 모션 라벨러를 씁니다."}

    DEV_ROWS = ("isaac", "robot_usd")  # shown only with 개발용: Isaac Sim on

    def __init__(self, win: "EditorWindow"):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(f"{APP_NAME} 환경 설정")
        self.resize(900, 700)
        s = settings.load(reload=True)
        self._loaded = settings.load(reload=True)  # what the fields started from (_merge_saved)
        lay = QVBoxLayout(self)
        intro = QLabel("비워 두면 자동으로 찾습니다(환경변수, 기본 설치 위치). 찾지 못한 항목은 그 기능만 쓸 수 없고, "
                       "나머지는 그대로 동작합니다.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        box = QGroupBox("외부 프로그램, 폴더, 파일")
        grid = QGridLayout(box)
        grid.setColumnStretch(1, 1)
        self.edits: dict[str, QLineEdit] = {}
        self.status: dict[str, QLabel] = {}
        self.fetch: dict[str, QPushButton] = {}  # 받는 곳: shown while that one is missing
        self.row_widgets: dict[str, list] = {}
        for r, (key, label, filt, field_name) in enumerate(self.ROWS):
            name = QLabel(f"<b>{label}</b>")
            name.setToolTip(self.TIPS[key])
            edit = QLineEdit(getattr(s, field_name))
            edit.setClearButtonEnabled(True)
            edit.setToolTip(self.TIPS[key])
            edit.textChanged.connect(lambda _=None: self._schedule())
            browse = QPushButton("찾아보기...")
            browse.clicked.connect(lambda _=False, k=key, f=filt: self._browse(k, f))
            grid.addWidget(name, 2 * r, 0)
            grid.addWidget(edit, 2 * r, 1)
            grid.addWidget(browse, 2 * r, 2)
            url = settings.URLS.get(key)
            if url:
                get = QPushButton("받는 곳")
                get.setToolTip(url)
                get.clicked.connect(lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u)))
                grid.addWidget(get, 2 * r, 3)
                self.fetch[key] = get
            st = QLabel()
            st.setWordWrap(True)
            st.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(st, 2 * r + 1, 1, 1, 3)
            self.edits[key], self.status[key] = edit, st
            self.row_widgets[key] = [name, edit, browse, st] + ([self.fetch[key]] if key in self.fetch else [])
        lay.addWidget(box)

        libbox = QGroupBox("모션 폴더 (프로젝트 패널에 나오는 폴더)")
        lv = QHBoxLayout(libbox)
        self.libs = QListWidget()
        self.libs.setToolTip("회색은 기본 폴더(항상 나옴), 흰색은 추가한 폴더")
        lv.addWidget(self.libs, 1)
        col = QVBoxLayout()
        for text, fn in (("추가...", self._add_lib), ("제거", self._remove_lib)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            col.addWidget(b)
        col.addStretch(1)
        lv.addLayout(col)
        self.lib_status = QLabel()
        self._extra_libs = list(s.library_dirs)
        lay.addWidget(libbox, 1)
        lay.addWidget(self.lib_status)

        ai = QGroupBox("AI 연동")
        ag = QGridLayout(ai)
        ag.setColumnStretch(2, 1)
        self.api_on = QCheckBox("AI용 로컬 API 켜기")
        self.api_on.setChecked(s.api_enabled)
        self.api_on.setToolTip("Claude 같은 AI나 스크립트가 이 창을 조작합니다(모션 열기, 재생, 겹쳐 비교, 물리, 지표, 스크린샷). "
                               "127.0.0.1에서만, 실행할 때마다 바뀌는 토큰이 있어야 받습니다")
        ag.addWidget(self.api_on, 0, 0)
        ag.addWidget(QLabel("포트"), 0, 1, Qt.AlignRight)
        self.api_port = QSpinBox()
        self.api_port.setRange(1024, 65535)
        self.api_port.setValue(int(s.api_port))
        self.api_port.setToolTip("쓰고 있으면 빈 포트를 고릅니다. 실제 주소와 토큰은 api.json에 있습니다")
        ag.addWidget(self.api_port, 0, 2, Qt.AlignLeft)
        api = getattr(win, "api", None)
        from .api_server import discovery_path

        info = QLabel(f"{'실행 중: ' + api.url if api else '꺼짐'} · 주소·토큰 파일: {escape(discovery_path())}<br>"
                      "<span style='color:gray'>명령줄: retlens-cli (창 없이 리타게팅·QC·지표·비교·물리). "
                      "AI 사용 안내는 스킬(SKILL.md)에 있습니다.</span>")
        info.setWordWrap(True)
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ag.addWidget(info, 1, 0, 1, 3)
        guide = QPushButton("AI 가이드 열기")
        guide.clicked.connect(lambda: self.win.open_path(self.win.skill_path()))
        skill = QPushButton("Claude Code에 스킬 설치")
        skill.setToolTip("SKILL.md를 사용자 폴더의 .claude\\skills\\retlens에 복사합니다. 그러면 Claude Code가 RetLens를 다룰 때 이 안내를 씁니다")
        skill.clicked.connect(self.win.install_skill)
        ag.addWidget(guide, 0, 3)
        ag.addWidget(skill, 1, 3)
        lay.addWidget(ai)

        prog = QGroupBox("프로그램")
        pf = QGridLayout(prog)
        pf.setColumnStretch(1, 1)
        self.prog_status: dict[str, QLabel] = {}
        rows = [("gmr", "리타게팅 (GMR)")]
        for r, (key, label) in enumerate(rows):
            pf.addWidget(QLabel(f"<b>{label}</b>"), r, 0)
            st = QLabel()
            st.setWordWrap(True)
            pf.addWidget(st, r, 1, 1, 2)
            self.prog_status[key] = st
        pf.addWidget(QLabel("<b>사용자 데이터</b>"), len(rows), 0)
        data = QLabel(f"{escape(app_paths.user_dir())} <span style='color:gray'>(캐시·업로드·로그, 설정 파일)</span>")
        data.setTextInteractionFlags(Qt.TextSelectableByMouse)
        pf.addWidget(data, len(rows), 1)
        open_data = QPushButton("열기")
        open_data.clicked.connect(lambda: self.win.open_path(app_paths.user_dir()))
        pf.addWidget(open_data, len(rows), 2)
        # settings.json that could not be read as it is (settings.check_all adds the check only then)
        self.settings_file_head = QLabel("<b>설정 파일</b>")
        self.settings_file_status = QLabel()
        self.settings_file_status.setWordWrap(True)
        pf.addWidget(self.settings_file_head, len(rows) + 1, 0)
        pf.addWidget(self.settings_file_status, len(rows) + 1, 1, 1, 2)
        from .. import __version__, install

        r = len(rows) + 2
        pf.addWidget(QLabel("<b>버전</b>"), r, 0)
        where = ("설치됨: " + install.install_dir() if install.is_installed() else
                 "설치하지 않고 실행 중: " + (install.program_dir() or "") if app_paths.FROZEN else "저장소에서 실행 중")
        ver = QLabel(f"RetLens {escape(__version__)} <span style='color:gray'>({escape(where)})</span>")
        ver.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ver.setWordWrap(True)
        pf.addWidget(ver, r, 1)
        upd = QPushButton("업데이트 확인...")
        upd.clicked.connect(lambda: self.win.updates.open_dialog(force=True))
        pf.addWidget(upd, r, 2)
        self.check_updates = QCheckBox("시작할 때 업데이트 확인 (하루 한 번, GitHub 릴리즈)")
        self.check_updates.setChecked(s.check_updates)
        self.check_updates.setToolTip("새 버전이 있으면 상태바에 '업데이트' 단추가 나옵니다. 아무것도 내려받지 않고, 버전만 봅니다")
        pf.addWidget(self.check_updates, r + 1, 1, 1, 2)
        self.dev_isaac = QCheckBox("개발용: Isaac Sim 쓰기 (물리 모드 '보조 힘 (Isaac)', Isaac 녹화)")
        self.dev_isaac.setChecked(s.dev_isaac)
        self.dev_isaac.setToolTip("평소에는 끄세요. 동영상 저장과 물리 모드는 Isaac Sim 없이 MuJoCo로 돌아갑니다. 켜면 "
                                  "Isaac Sim 설치 폴더·로봇 USD 칸, 균형 제어 '보조 힘 (Isaac)', 파일 메뉴의 'Isaac으로 "
                                  "동영상 저장', 설치 도우미의 Isaac Sim이 나옵니다")
        self.dev_isaac.toggled.connect(lambda _=False: self.refresh())
        pf.addWidget(self.dev_isaac, r + 2, 1, 1, 2)
        lay.addWidget(prog)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("저장")
        buttons.button(QDialogButtonBox.Cancel).setText("취소")
        again = buttons.addButton("다시 점검", QDialogButtonBox.ResetRole)
        again.clicked.connect(self.refresh)
        setup = buttons.addButton("설치 도우미...", QDialogButtonBox.ResetRole)
        setup.setToolTip("빠진 프로그램이 이 PC에 설치될 수 있는지 보고, 필요할 때만 설치합니다")
        setup.clicked.connect(self._open_setup)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh)
        self.refresh()

    def current(self) -> settings.Settings:
        """The settings as filled in (not saved yet)."""
        vals = {f: self.edits[k].text().strip().strip('"') for k, _, _, f in self.ROWS}
        return settings.Settings(**vals, library_dirs=list(self._extra_libs), api_enabled=self.api_on.isChecked(),
                                 api_port=int(self.api_port.value()), check_updates=self.check_updates.isChecked(),
                                 dev_isaac=self.dev_isaac.isChecked())

    def _schedule(self) -> None:
        self._timer.start(250)  # check once typing pauses

    def refresh(self) -> None:
        s = self.current()
        checks = {c.key: c for c in settings.check_all(s)}
        auto = settings.Settings(library_dirs=s.library_dirs)  # what is found with the field left empty
        found_auto = {"isaac": settings.find_isaac(auto).path, "blender": settings.find_blender(auto).path,
                      "smpl": settings.find_smpl(auto).path, "gmt": settings.find_gmt(auto).path,
                      "video": settings.video_dir(auto)}
        for key in self.DEV_ROWS:
            for w in self.row_widgets[key]:
                w.setVisible(s.dev_isaac)
        for key, _, _, _ in self.ROWS:
            if key == "robot":
                self.edits[key].setPlaceholderText("비우면 내장 Unitree G1 · 손 달린 G1: unitree_g1_with_hands")
            elif key == "robot_usd":
                self.edits[key].setPlaceholderText("비우면 NVIDIA 에셋 서버의 Unitree G1 (인터넷 필요)")
            elif key == "label_rules":
                env = os.environ.get("RETLENS_LABEL_RULES", "")  # = retlens.autolabel.ENV
                self.edits[key].setPlaceholderText(f"자동: {env} (환경변수 RETLENS_LABEL_RULES)" if env else
                                                   "비우면 기본: 모션 라벨러")
            else:
                self.edits[key].setPlaceholderText(f"자동: {found_auto[key]}" if found_auto[key] else "자동: 찾지 못함")
            chk = checks.get(key)  # the rule file is checked only once one is set
            self.status[key].setText(check_html(chk) if chk is not None else "")
            if key in self.fetch:
                self.fetch[key].setVisible(chk is not None and not chk.ok)
        for key, st in self.prog_status.items():
            st.setText(check_html(checks[key]))
        bad = checks.get("settings")
        self.settings_file_head.setVisible(bad is not None)
        self.settings_file_status.setVisible(bad is not None)
        if bad is not None:
            self.settings_file_status.setText(check_html(bad))
        self.libs.clear()
        defaults = app_paths.library_roots()
        for d in settings.library_dirs(s):
            is_default = any(os.path.normcase(d) == os.path.normcase(os.path.abspath(x)) for x in defaults)
            row = QListWidgetItem(d + ("  (기본)" if is_default else "") + ("" if os.path.isdir(d) else "  - 없음"))
            row.setData(Qt.UserRole, d)
            if is_default:
                row.setForeground(QBrush(QColor(140, 140, 150)))
                row.setFlags(row.flags() & ~Qt.ItemIsSelectable)
            self.libs.addItem(row)
        self.lib_status.setText(check_html(checks["library"]))

    def _browse(self, key: str, filt: str | None) -> None:
        hint = self.edits[key].placeholderText()
        cur = self.edits[key].text().strip() or (hint[len("자동: "):] if hint.startswith("자동: ") else "")
        start = cur if os.path.isdir(cur) else os.path.dirname(cur) if cur else app_paths.documents_dir()
        if filt is None:
            path = QFileDialog.getExistingDirectory(self, "폴더 고르기", start)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "파일 고르기", start, filt)
        if path:
            self.edits[key].setText(os.path.normpath(path))

    def _add_lib(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "모션 폴더 추가", app_paths.documents_dir())
        if path and os.path.normcase(os.path.normpath(path)) not in {os.path.normcase(d) for d in self._extra_libs}:
            self._extra_libs.append(os.path.normpath(path))
            self.refresh()

    def _remove_lib(self) -> None:
        for row in self.libs.selectedItems():
            d = row.data(Qt.UserRole)
            self._extra_libs = [x for x in self._extra_libs if os.path.normcase(x) != os.path.normcase(d)]
        self.refresh()

    def accept(self) -> None:
        self._merge_saved(typed_wins=True)  # an install that finished in the background keeps the path it saved
        rules_before = settings.load(reload=True).label_rules
        settings.save(self.current())
        self.win.apply_settings()
        super().accept()
        rules = settings.load().label_rules
        if os.path.normcase(rules) != os.path.normcase(rules_before) and rules and self.win.scene.items:
            self.win.status("자동 라벨 규칙 파일을 바꿨습니다. 다음에 여는 모션부터 씁니다. 이미 연 모션은 "
                            "타임라인 우클릭 > 라벨 > 열린 모션 모두 자동 라벨로 다시 붙입니다", 12000)
        if not same_robot_spec(settings.robot_spec(), self.win.scene.opts.robot):
            robot = settings.find_robot()
            QMessageBox.information(self.win, APP_NAME, "로봇 모델은 RetLens를 다시 시작하면 바뀝니다." + (
                "" if robot.path else f"\n\n지금 이 모델은 쓸 수 없습니다: {robot.problem}\n"
                                      "그대로 두면 다음 시작 때 내장 G1로 시작합니다."))

    def _merge_saved(self, typed_wins: bool) -> None:
        """The paths the setup assistant saves (prereqs.SETTING) that changed on disk since this window
        read them replace what the fields show - except, with typed_wins, a field the user has typed in."""
        from ..prereqs import SETTING

        disk = settings.load(reload=True)
        for key, _, _, f in self.ROWS:
            if f in SETTING.values() and getattr(disk, f) != getattr(self._loaded, f):
                if not typed_wins or self.edits[key].text().strip().strip('"') == getattr(self._loaded, f):
                    self.edits[key].setText(getattr(disk, f))
                setattr(self._loaded, f, getattr(disk, f))

    def _open_setup(self) -> None:
        """The assistant works on the saved settings and saves what it installs. Nothing typed here is
        saved by opening it; afterwards the paths it set show here (the other fields stay as typed)."""
        self.win.open_setup()
        self._merge_saved(typed_wins=False)
        self.refresh()


class _SetupSignals(QObject):
    probed = Signal(object)  # list[prereqs.Status]
    progress = Signal(str, str, float, float)  # key, stage, done, total
    finished = Signal(str, object)  # key, Status or the exception


class SetupAssistant(QDialog):
    """설치 도우미 (retlens/prereqs.py): per optional component, what this PC has, whether it is
    needed and whether this PC can take it; the install button is on only when an install is needed
    and possible. Checks and installs run in the background; one install at a time."""
    STATE = {"ready": ("✓", OK_COLOR, "있음"), "incompatible": ("⚠", WARN_COLOR, "맞지 않는 버전"),
             "missing": ("✗", WARN_COLOR, "없음")}
    BUTTON = {"install": "설치", "configure": "이것으로 설정", "manual": "zip 가져오기..."}

    def __init__(self, win: "EditorWindow"):
        super().__init__(win)
        from .. import prereqs

        self.win, self.prereqs = win, prereqs
        self.setWindowTitle(f"{APP_NAME} 설치 도우미")
        self.resize(900, 720)
        self.sig = _SetupSignals()
        self.sig.probed.connect(self._show)
        self.sig.progress.connect(self._progress)
        self.sig.finished.connect(self._finished)
        self.status: dict = {}
        self.running: str | None = None
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        lay = QVBoxLayout(self)
        intro = QLabel("RetLens가 쓸 수 있는 외부 프로그램과 파일입니다. 먼저 이 PC에 호환되는 것이 있는지 찾고, 없을 때만 "
                       "이 PC에 설치할 수 있는지(GPU·드라이버·디스크·인터넷·쓰기 권한) 확인합니다. 설치는 필요하고 가능할 때만 "
                       "켜지며, 파일은 각 배포처에서 직접 받고 체크섬을 확인합니다. 동의가 필요한 라이선스는 설치 전에 묻습니다.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        body = QWidget()
        rows = QVBoxLayout(body)
        self.ui: dict[str, dict] = {}
        for key in prereqs.KEYS:  # per component: the whole report, then a line of progress and buttons
            box = QGroupBox(f"{prereqs.NAMES[key]} · {prereqs.NEEDED_FOR[key]}")
            v = QVBoxLayout(box)
            text = QLabel("점검 중...")
            text.setWordWrap(True)
            text.setTextFormat(Qt.RichText)
            text.setOpenExternalLinks(True)
            text.setTextInteractionFlags(Qt.TextBrowserInteraction)
            text.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
            v.addWidget(text)
            line = QHBoxLayout()
            bar = QProgressBar()
            bar.setVisible(False)
            stop = QPushButton("취소")
            stop.setVisible(False)
            stop.clicked.connect(self.cancel.set)
            site = QPushButton("배포처 열기")
            site.setToolTip(prereqs.LICENSES[key].url)
            site.clicked.connect(lambda _=False, k=key: QDesktopServices.openUrl(QUrl(self.prereqs.LICENSES[k].url)))
            act = QPushButton("설치")
            act.setEnabled(False)
            act.clicked.connect(lambda _=False, k=key: self._act(k))
            line.addWidget(bar, 1)
            line.addWidget(stop)
            line.addStretch(0)
            line.addWidget(site)
            line.addWidget(act)
            v.addLayout(line)
            rows.addWidget(box)
            self.ui[key] = {"text": text, "act": act, "bar": bar, "stop": stop, "box": box}
        rows.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        lay.addWidget(scroll, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText("닫기")
        self.again = buttons.addButton("다시 점검", QDialogButtonBox.ResetRole)
        self.again.clicked.connect(self.refresh)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.refresh()

    # -- checks
    def refresh(self) -> None:
        if self.running:
            return
        shown = self.prereqs.keys()  # Isaac Sim with 개발용 on only
        for key, u in self.ui.items():
            u["box"].setVisible(key in shown)
            u["act"].setEnabled(False)
        self.again.setEnabled(False)

        def work():
            try:
                self.sig.probed.emit(self.prereqs.probe_all(online=True))
            except Exception as e:  # never leave the dialog at "점검 중"
                self.sig.probed.emit(e)

        threading.Thread(target=work, name="setup-probe", daemon=True).start()

    def _html(self, st) -> str:
        mark, color, word = self.STATE[st.state]
        out = f"<span style='color:{color}'><b>{mark} {word}</b></span>"
        if st.found:
            out += f" {escape(st.found)}"
        if st.detail:
            out += f"<br><span style='color:gray'>{escape(st.detail)}</span>"
        if st.action != "none":
            out += f"<br><b>{escape(st.note)}</b>"
            if st.download:
                out += f"<br><span style='color:gray'>받는 곳: {escape(st.download)}</span>"
            if st.requirements:
                marks = []
                for r in st.requirements:
                    c, m = (OK_COLOR, "✓") if r.ok else ((BAD_COLOR, "✗") if r.blocking else (WARN_COLOR, "⚠"))
                    marks.append(f"<span style='color:{c}'>{m}</span> {escape(r.name)}: {escape(r.detail)}")
                out += "<br>" + "<br>".join(marks)
            lic = st.license
            if lic is not None:
                out += (f"<br><span style='color:gray'>라이선스: <a href='{escape(lic.url)}'>{escape(lic.name)}</a>"
                        + (" (설치 전에 동의를 묻습니다)" if lic.consent and st.action == "install" else "") + "</span>")
        else:
            out += f"<br><span style='color:gray'>{escape(st.note)}</span>"
        return out

    def _show(self, result) -> None:
        self.again.setEnabled(True)
        if isinstance(result, Exception):
            for u in self.ui.values():
                u["text"].setText(f"<span style='color:{BAD_COLOR}'>점검 실패: {escape(str(result))}</span>")
            return
        for st in result:
            self._show_one(st)

    def _show_one(self, st) -> None:
        self.status[st.key] = st
        u = self.ui[st.key]
        u["text"].setText(self._html(st))
        label = self.BUTTON.get(st.action)
        u["act"].setText(label or ("설치 필요 없음" if st.action == "none" else "설치할 수 없음"))
        u["act"].setEnabled(bool(label) and not self.running)
        u["act"].setToolTip(st.note)

    # -- installs
    def _consent(self, st) -> bool:
        lic = st.license
        box = QMessageBox(self)
        box.setWindowTitle(f"{st.name} 설치")
        box.setIcon(QMessageBox.Question)
        box.setTextFormat(Qt.RichText)
        text = (f"<b>{escape(st.name)}</b>을(를) 설치합니다.<br>{escape(st.download)}<br><br>"
                f"라이선스: <a href='{escape(lic.url)}'>{escape(lic.name)}</a><br>{escape(lic.summary)}")
        if st.key == "isaac":
            text += (f"<br><br><a href='{escape(self.prereqs.ISAAC_EULA_URL)}'>NVIDIA Omniverse License Agreement</a> 전문을 "
                     "읽고 동의하는 경우에만 진행하세요.")
        box.setText(text + "<br><br>" + ("동의하고 설치하시겠습니까?" if lic.consent else "설치하시겠습니까?"))
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.button(QMessageBox.Yes).setText("동의하고 설치" if lic.consent else "설치")
        box.button(QMessageBox.No).setText("취소")
        return box.exec() == QMessageBox.Yes

    def _act(self, key: str) -> None:
        st = self.status.get(key)
        if st is None or self.running:
            return
        source = None
        if st.action == "manual":  # SMPL-X: the zip the user downloaded from the site
            path, _ = QFileDialog.getOpenFileName(self, "SMPL-X zip 고르기 (smpl-x.is.tue.mpg.de에서 받은 파일)",
                                                  os.path.join(os.path.expanduser("~"), "Downloads"), "zip (*.zip)")
            if not path:
                return
            source = path
        elif st.action == "install" and not self._consent(st):
            return
        if key == "isaac" and st.action == "install":  # the same consent the physics mode asks for
            self.win.accept_isaac_eula()
        self.running = key
        self.cancel.clear()
        for k, u in self.ui.items():
            u["act"].setEnabled(False)
        u = self.ui[key]
        u["bar"].setVisible(True)
        u["bar"].setRange(0, 0)
        u["stop"].setVisible(st.action == "install")
        self.again.setEnabled(False)

        def work():
            try:  # accept only after the consent box above; expect: refuse if the PC changed since the check
                out = self.prereqs.install(key, accept=st.action == "install", expect=st.action, source=source,
                                           cancel=self.cancel,
                                           progress=lambda stage, d, t: self.sig.progress.emit(key, stage, d, t))
            except Exception as e:  # SetupError, Cancelled, network: shown, never fatal
                out = e
            self.sig.finished.emit(key, out)

        self.worker = threading.Thread(target=work, name=f"setup-{key}", daemon=True)
        self.worker.start()

    def _progress(self, key: str, stage: str, done: float, total: float) -> None:
        bar = self.ui[key]["bar"]
        if total > 0:
            bar.setRange(0, 1000)
            bar.setValue(int(1000 * min(done / total, 1.0)))
            unit = 1e9 if total > 2e9 else 1e6
            bar.setFormat(f"{stage} {done / unit:.1f} / {total / unit:.1f} {'GB' if unit == 1e9 else 'MB'}")
        else:
            bar.setRange(0, 0)
            bar.setFormat(stage)

    def _finished(self, key: str, result) -> None:
        self.running = None
        u = self.ui[key]
        u["bar"].setVisible(False)
        u["stop"].setVisible(False)
        if isinstance(result, self.prereqs.Cancelled):
            self.win.status(f"{self.prereqs.NAMES[key]} 설치를 취소했습니다(받던 파일은 다음에 이어 받습니다)", 8000)
        elif isinstance(result, Exception):
            QMessageBox.warning(self, "설치하지 못했습니다", f"{self.prereqs.NAMES[key]}: {type(result).__name__}: {result}")
        else:
            self.win.apply_settings(quiet=True)  # the new paths take effect at once (menus, checks)
            self.win.status(f"{self.prereqs.NAMES[key]}: {result.note}", 10000)
        self.refresh()

    def reject(self) -> None:
        """Closing hides the window; a running install goes on (or stops, if the user says so) and the
        same window, reopened from the menu, still shows it - so it can never be started twice."""
        if self.running and not self.cancel.is_set():
            box = QMessageBox(self)
            box.setWindowTitle("설치 중")
            box.setText(f"{self.prereqs.NAMES[self.running]}을(를) 설치하고 있습니다.")
            keep = box.addButton("계속 설치 (창만 닫기)", QMessageBox.AcceptRole)
            stop = box.addButton("설치 멈추기", QMessageBox.DestructiveRole)
            box.addButton("취소", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is stop:
                self.cancel.set()
            elif box.clickedButton() is not keep:
                return
        super().reject()


# ------------------------------------------------------------------------------ main window
class EditorWindow(QMainWindow):
    def __init__(self, scene: MotionScene, url: str, library=None, accept_eula: bool = False):
        super().__init__()
        self.scene, self.url = scene, url
        self.selected: Item | None = None
        self.selection: list[Item] = []  # the selected motions (Ctrl+click: several); selected is the main one
        self.time_range: tuple | None = None  # (motion, start_s, end_s) Shift+dragged on the timeline (its own time)
        self.settings = app_settings()
        self.bridge = SceneBridge()
        self.bridge.event.connect(self._on_scene)
        self.bridge.added.connect(self._on_added)
        self.bridge.labelled.connect(self._on_labelled)
        self.bridge.gui.connect(self._run_on_gui)
        self._label_jobs: dict[Item, dict] = {}  # 자동 라벨 being made off the GUI thread: each motion's latest request
        self.bridge.log.connect(self._append_log)
        scene.listen(lambda e, p: self.bridge.event.emit(e, p))
        base_log = scene.log
        scene.log = lambda msg: (base_log(msg), self.bridge.log.emit(str(msg)))  # also to the console panel
        scene.runner.log = scene.log  # Isaac job messages too
        self._eula = accept_eula or self.settings.value("isaac/eula_accepted", False, type=bool)
        scene.runner.accept_eula = self._eula
        self._loading = 0
        self._load_done = self._load_total = self._load_cancelled = 0  # 열기 n/m in the status bar while files load
        self._load_cancel = threading.Event()  # 작업 취소: the files not started yet are left (a new Event after)
        self._pending_labels: dict[str, list[str]] = {}  # label files dropped with their motion, by that file (_path_key)
        self._open_hooks: dict = {}  # called with the Item once add_paths has opened that file (_path_key): 트리밍
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.setDockOptions(QMainWindow.AnimatedDocks | QMainWindow.AllowTabbedDocks | QMainWindow.AllowNestedDocks)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)

        self.view = SceneView(url)
        self.setCentralWidget(self.view)
        QApplication.instance().installEventFilter(_SceneUndoKeys(self.view))
        self.hierarchy = HierarchyPanel(self)
        self.inspector = InspectorPanel(self)
        self.scene_settings = SceneSettingsPanel(self)
        self.timeline = TimelinePanel(self)
        self.project = ProjectPanel(self, library)
        self.analysis = AnalysisPanel(self)
        self.compare_panel = ComparePanel(self)
        self.correction_panel = CorrectionPanel(self)
        self.compare_tabs = QTabWidget()  # 비교: 겹쳐 비교 and 보정 효과
        self.compare_tabs.setDocumentMode(True)
        self.compare_tabs.addTab(self.compare_panel, "겹쳐 비교")
        self.compare_tabs.addTab(self.correction_panel, "보정 효과")
        self.dataset = DatasetPanel(self)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(5000)
        self.console.setFont(QFont("Consolas", 9))
        QApplication.instance().installEventFilter(_ListDeleteKey(
            [self.project, self.analysis, self.compare_panel, self.dataset, self.console], self))
        self.docks: dict[str, QDockWidget] = {}
        self._build_docks()
        self._build_actions()
        self._build_status()
        self._default_state = self.saveState()
        split_layout_settings(self.settings)
        geo, state = self.settings.value(layout_key("window/geometry")), self.settings.value(layout_key("window/state"))
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1600, 960)
        if state is not None:
            self.restoreState(state)
            if not self.settings.value(layout_key("layout/has_compare"), False, type=bool):  # saved before the 비교 tab
                self.tabifyDockWidget(self.docks["analysis"], self.docks["compare"])
            if not self.settings.value(layout_key("layout/has_dataset"), False, type=bool):  # saved before 데이터셋
                self.tabifyDockWidget(self.docks["compare"], self.docks["dataset"])
            if not self.settings.value(layout_key("layout/tidy_v1"), False, type=bool):  # saved before 콘솔 was hidden
                for key in self.DEFAULT_HIDDEN:
                    self.docks[key].hide()
        self.settings.setValue(layout_key("layout/has_compare"), True)
        self.settings.setValue(layout_key("layout/has_dataset"), True)
        self.settings.setValue(layout_key("layout/tidy_v1"), True)

        # The scene is posed on its own thread at 30 Hz, so the window (and the embedded 3D view,
        # which Qt composites on this thread) never waits for it; the timer below only refreshes
        # the panels.
        self._ticking = True
        self._ticker = threading.Thread(target=self._tick_loop, name="scene-tick", daemon=True)
        self._ticker.start()
        self._last_ui = time.perf_counter()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self._refresh_all()
        QTimer.singleShot(0, self._startup_check)  # once the window is up (환경 점검)
        self._invoker = _GuiInvoker()  # API request threads -> this thread
        self._start_api()

    def _tick_loop(self, hz: float = 30.0) -> None:
        last = time.perf_counter()
        while self._ticking:
            now = time.perf_counter()
            try:
                self.scene.tick(now - last)
            except Exception as e:  # keep playing; report once per kind
                self.bridge.log.emit(f"scene tick failed: {type(e).__name__}: {e}")
            last = now
            time.sleep(max(0.002, 1.0 / hz - (time.perf_counter() - now)))

    # ---------------------------------------------------------------- layout
    def _dock(self, key: str, title: str, widget: QWidget, area) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(f"dock_{key}")  # saveState / restoreState need stable names
        d.setWidget(widget)
        self.addDockWidget(area, d)
        self.docks[key] = d
        return d

    def _build_docks(self) -> None:
        R, B = Qt.RightDockWidgetArea, Qt.BottomDockWidgetArea
        hier = self._dock("hierarchy", "계층", self.hierarchy, R)
        insp = self._dock("inspector", "인스펙터", self.inspector, R)
        sset = self._dock("scene", "씬 설정", self.scene_settings, R)
        self.splitDockWidget(hier, insp, Qt.Vertical)
        self.tabifyDockWidget(insp, sset)
        insp.raise_()
        tl = self._dock("timeline", "타임라인", self.timeline, B)
        proj = self._dock("project", "프로젝트", self.project, B)
        ana = self._dock("analysis", "분석", self.analysis, B)
        cmp = self._dock("compare", "비교", self.compare_tabs, B)
        data = self._dock("dataset", "데이터셋", self.dataset, B)
        con = self._dock("console", "콘솔", self.console, B)
        self.splitDockWidget(tl, proj, Qt.Vertical)
        self.tabifyDockWidget(proj, ana)
        self.tabifyDockWidget(ana, cmp)
        self.tabifyDockWidget(cmp, data)
        self.tabifyDockWidget(data, con)
        proj.raise_()
        for key in self.DEFAULT_HIDDEN:  # 보기 menu shows them
            self.docks[key].hide()
        self.resizeDocks([hier, insp], [160, 580], Qt.Vertical)
        self.resizeDocks([hier], [420], Qt.Horizontal)
        self.resizeDocks([tl, proj], [110, 260], Qt.Vertical)

    DEFAULT_HIDDEN = ("console",)  # docks the default layout keeps closed (보기 opens them)

    def _build_actions(self) -> None:
        st, sc = self.style(), self.scene

        def act(text, fn, shortcut=None, icon=None, checkable=False, tip=None):
            a = QAction(text, self)
            if icon is not None:
                a.setIcon(st.standardIcon(icon))
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
                a.setShortcutContext(Qt.ApplicationShortcut)
            a.setCheckable(checkable)
            if tip:
                a.setToolTip(tip)
                a.setStatusTip(tip)
            (a.toggled if checkable else a.triggered).connect(fn)
            return a

        self.a_open = act("열기...", self.open_dialog, "Ctrl+O", QStyle.SP_DialogOpenButton,
                          tip="모션 파일 열기 (BVH / FBX / AMASS SMPL-X npz / 로봇 npz·csv·pkl)")
        self.a_video = act("선택한 모션 동영상 저장", lambda: self.save_video(self.selected), "Ctrl+E",
                           QStyle.SP_DialogSaveButton, tip="선택한 모션을 MuJoCo로 그려 MP4로 저장합니다(사람 뼈대, 시간, "
                                                           "라벨, 문제 구간 자막). 물리 모드면 그 결과를 그립니다")
        self.a_video_isaac = act("Isaac으로 동영상 저장 (개발용)", lambda: self.save_video(self.selected, "isaac"),
                                 tip="선택한 모션을 Isaac Sim으로 녹화합니다(환경 설정 > 개발용)")
        self.a_video_dir = act("동영상 폴더 열기", lambda: self.open_path(sc.opts.video_dir))
        self.a_batch = act("폴더 일괄 처리...", lambda: (self.docks["dataset"].show(), self.docks["dataset"].raise_(),
                                                    self.dataset._add_folder()),
                           tip="촬영 세션 폴더의 모션을 모두 리타게팅·측정해 데이터셋 탭의 표에 모읍니다")
        self.a_export = act("데이터셋 내보내기...", lambda: (self.docks["dataset"].show(), self.docks["dataset"].raise_(),
                                                       self.dataset.export() if self.dataset.folders else
                                                       self.dataset._add_folder()),
                            tip="데이터셋 탭의 폴더에서 기준을 넘는 모션을 한 폴더에 로봇 모션·라벨·manifest로 모읍니다")
        self.a_quit = act("종료", self.close, "Ctrl+Q")
        self.a_remove = act("선택한 모션 제거", self.delete_selected, "Delete",
                            tip="고른 모션을 닫습니다 (타임라인이나 구간 표에서 라벨 구간을 골랐으면 그 구간을 지움)")
        # label editing: the picked segment of the selected motion (MotionScene.edit_labels)
        self.a_undo = act("되돌리기", lambda: self.label_undo(), "Ctrl+Z",
                          tip="마지막 작업을 되돌립니다: 라벨 편집, 시간 잘라내기, 모션의 시간 오프셋·보이기·사람 스켈레톤·"
                              "다시 리타게팅, 모션 열기·닫기")
        self.a_redo = act("다시 실행", lambda: self.label_undo(redo=True), "Ctrl+Y")
        self.a_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.a_rename = act("라벨 바꾸기...", self.label_rename, "F2")
        self.a_split = act("재생 위치에서 나누기", self.label_split, "S")
        self.a_add_seg = act("재생 위치에 구간 추가...", lambda: self.label_add_here(self.selected),
                             tip="재생 위치의 라벨 없는 빈칸을 채우는 구간을 더합니다")
        self.a_merge_prev = act("이전 구간과 합치기", lambda: self.label_merge(-1))
        self.a_merge_next = act("다음 구간과 합치기", lambda: self.label_merge(1))
        self.a_start_here = act("구간 시작을 재생 위치로", lambda: self.label_edge_here("start"), "[",
                                tip="←/→(1/30초씩)로 재생 위치를 옮긴 뒤 누릅니다. 더 세밀하게는 구간 표에서 숫자로 고칩니다")
        self.a_end_here = act("구간 끝을 재생 위치로", lambda: self.label_edge_here("end"), "]")
        self.a_delete_seg = act("라벨 구간 삭제", self.label_delete, tip="Delete (타임라인이나 구간 표에서)")
        self.a_cut_seg = act("고른 범위·구간 시간 잘라내기", self.cut_picked, "Shift+Delete",
                             tip="타임라인에서 Shift+드래그로 고른 범위, 없으면 고른 라벨 구간의 시간을 모션에서 뺍니다"
                                 "(다른 이름으로 저장할 때 빠짐, 원본 파일은 그대로). 라벨만 지우는 것은 '라벨 구간 삭제'(Delete)")
        self.a_split_file = act("재생 위치에서 파일 나누기", lambda: self.split_file_here(self.selected), "K",
                                tip="다른 이름으로 저장할 때 고른 모션을 재생 위치에서 두 파일로 나눕니다(예: 왕복을 가기·오기로). "
                                    "라벨 구간 나누기(S)와 다릅니다")
        self.a_trim_start = act("재생 위치에서 시작 트리밍", lambda: self.trim_here("start"), "Q",
                                tip="고른 모션의 시작을 재생 위치로 자릅니다: 그 앞 시간이 빠집니다(다른 이름으로 저장할 때, "
                                    "Ctrl+Z로 되돌림). 데이터셋 탭의 트리밍 중이면 그 모션을 자릅니다")
        self.a_trim_end = act("재생 위치에서 끝 트리밍", lambda: self.trim_here("end"), "W",
                              tip="고른 모션의 끝을 재생 위치로 자릅니다: 그 뒤 시간이 빠집니다(Ctrl+Z로 되돌림)")
        self.a_trim_next = act("트리밍 기록하고 다음 모션", lambda: self.dataset.trim_step(1), "PgDown",
                               tip="데이터셋 탭의 트리밍: 지금 모션의 남길 구간을 기록하고 표의 다음 모션을 엽니다")
        self.a_trim_prev = act("트리밍 기록하고 이전 모션", lambda: self.dataset.trim_step(-1), "PgUp",
                               tip="데이터셋 탭의 트리밍: 지금 모션의 남길 구간을 기록하고 표의 이전 모션을 엽니다")
        for a in (self.a_trim_next, self.a_trim_prev):  # while 트리밍 is on (DatasetPanel._trim_toggled)
            a.setEnabled(False)
        self.a_save_as = act("모션 다른 이름으로 저장...", self.save_as_selected, "Ctrl+Alt+S",
                             tip="고른 모션의 로봇 모션을 잘라낸 시간을 빼고 새 이름으로 저장합니다(라벨 함께)")
        self.a_save_all_as = act("모든 모션 다른 이름으로 저장...", lambda: self.save_all_as(), "Ctrl+Alt+Shift+S",
                                 tip="타임라인의 모든 모션을 잘라낸 시간을 빼고 한 폴더에 새 이름으로 저장합니다(라벨 함께)")
        self.a_save_labels = act("라벨 CSV로 저장...", lambda: self.selected is not None and
                                 self.save_labels_dialog(self.selected))
        self.a_remove_all = act("모두 제거...", self.remove_all)
        for a in (self.a_video, self.a_video_isaac, self.a_remove, self.a_remove_all, self.a_save_as):  # select(): on
            a.setEnabled(False)
        self.a_play = act("재생 / 일시정지", sc.toggle_play, "Space", QStyle.SP_MediaPlay)
        self.a_home = act("처음으로", lambda: sc.seek(0.0), "Home", QStyle.SP_MediaSkipBackward)
        self.a_prev = act("이전 프레임", lambda: sc.step(-1), "Left", QStyle.SP_MediaSeekBackward)
        self.a_next = act("다음 프레임", lambda: sc.step(1), "Right", QStyle.SP_MediaSeekForward)
        self.a_next_problem = act("다음 문제로", lambda: self.goto_problem(1), "N",
                                  tip="고른 모션(없으면 보이는 모든 모션)의 다음 문제 시작으로 (N)")
        self.a_prev_problem = act("이전 문제로", lambda: self.goto_problem(-1), "Shift+N",
                                  tip="고른 모션(없으면 보이는 모든 모션)의 이전 문제 시작으로 (Shift+N)")
        self.a_show_problems = act("타임라인에 문제 구간 표시", lambda on: setattr(sc.view, "show_problems", on), checkable=True,
                                   tip="모션 막대 아래쪽에 문제 구간을 색 띠로 그립니다(마우스를 올리면 종류와 시각)")
        self.a_show_problems.setChecked(sc.view.show_problems)
        self.a_physics = act("물리 모드", self.set_physics, "P", checkable=True,
                             tip="로봇을 물리 시뮬레이션 결과로 그립니다 (P). ▾에서 균형 제어를 고릅니다")
        self.a_cancel = act("작업 취소", lambda: self.cancel_all(), icon=QStyle.SP_BrowserStop,
                            tip="대기 중이거나 돌고 있는 물리 계산과 동영상 만들기, 여는 중인 작업 세션과 "
                                "모션 파일(지금 여는 파일 다음부터)을 멈춥니다")
        self.a_session_open = act("작업 세션 열기...", self.open_session_dialog, "Ctrl+Shift+O")
        self.a_session_save = act("작업 세션 저장", lambda: self.save_session(), "Ctrl+S",
                                  tip="열린 모션(보정·시간 오프셋·보이기·라벨과 고친 라벨), 겹쳐 비교, 씬 설정, 물리 모드, "
                                      "재생 위치를 파일 하나(.retlens)에 저장합니다. 모션 파일은 복사하지 않고 위치만 적습니다")
        self.a_session_save_as = act("작업 세션 다른 이름으로 저장...", lambda: self.save_session_as(), "Ctrl+Shift+S")
        self.a_session_new = act("새 작업 세션", self.new_session, "Ctrl+N", tip="열린 모션을 모두 닫고 새로 시작합니다")
        self.a_cancel.setEnabled(False)  # while jobs run (_refresh_status)
        self.a_compare = act("겹쳐 비교", lambda on: self.start_compare(on=on), "O", checkable=True,
                             tip="대상(B)을 기준(A)의 골반에 겹쳐, 벗어난 부위만 색칠합니다 (O). A·B는 비교 탭이나 "
                                 "계층 우클릭에서 고릅니다")
        self.a_fit = act("카메라 맞추기", sc.fit_camera, "F", tip="보이는 모션이 모두 들어오게 카메라를 옮깁니다 (F)")
        self.a_reset = act("레이아웃 초기화", self.reset_layout)
        self.a_browser = act("브라우저에서 씬 열기", lambda: QDesktopServices.openUrl(QUrl(self.url)))
        self.a_readme = act("사용 설명서", lambda: self.open_doc("manual.md"))
        self.a_workflow = act("작업 흐름 (모션캡처 → 데이터셋)", self.show_workflow,
                              tip="모션을 열어 확인하고, 보정을 고르고, 물리로 보고, 라벨을 붙여 데이터셋으로 내보내는 "
                                  "순서와 각 단계를 하는 곳")
        self.a_labels = act("CMU 동작 목록", lambda: self.open_doc("cmu_motion_labels.md"))
        self.a_folders = act("데이터 폴더 열기", lambda: self.open_path(app_paths.user_dir()),
                             tip="캐시·업로드·로그가 있는 폴더 (설치판: %LOCALAPPDATA%\\RetLens)")
        self.a_setup = act("설치 도우미...", lambda: self.open_setup(), icon=QStyle.SP_DriveNetIcon,
                           tip="Blender·GMT·SMPL-X가 이 PC에 있는지 보고, 없고 설치할 수 있을 때만 설치합니다")
        self.a_settings = act("환경 설정...", lambda: self.open_settings(), "Ctrl+,", QStyle.SP_FileDialogDetailedView,
                              tip="로봇 모델·Blender·SMPL-X 모델·모션 폴더·동영상 폴더 위치와 점검")
        self.a_about = act("정보", self._about)
        self.updates = update_ui.UpdateController(self)
        self.a_update = act("업데이트 확인...", lambda: self.updates.open_dialog(),
                            tip="GitHub 릴리즈에 새 버전이 있는지 보고, 있으면 받아서 바꿉니다")
        self.a_install = act("RetLens 설치...", lambda: self.updates.install_portable(),
                             tip="이 RetLens를 이 PC에 설치합니다(시작 메뉴, 관리자 권한 필요 없음)")
        self.a_uninstall = act("RetLens 제거...", lambda: self.updates.uninstall(),
                               tip="설치한 RetLens를 이 PC에서 지웁니다")
        self.a_foot_flat = act("디딤발 평평 보정", lambda on: self.set_retarget(foot_flat=on), checkable=True,
                               tip=f"{RETARGET_TIPS['foot_flat']}. {RETARGET_NOTE}")
        self._swing_cm = sc.opts.swing_clearance_cm or SWING_CLEARANCE_CM  # the command line's height, if given
        self.a_swing = act(f"스윙 발 보정 ({self._swing_cm:g} cm)",
                           lambda on: self.set_retarget(swing_clearance_cm=self._swing_cm if on else 0.0),
                           checkable=True, tip=f"{RETARGET_TIPS['swing']}. {RETARGET_NOTE}")
        self.a_self_collision = act("자기 관통 보정", lambda on: self.set_retarget(self_collision=on), checkable=True,
                                    tip=f"{RETARGET_TIPS['self_collision']}. {RETARGET_NOTE}")
        self.a_optimize = act("품질 최적화", lambda on: self.set_retarget(optimize=on), checkable=True,
                              tip=f"{RETARGET_TIPS['optimize']}. {RETARGET_NOTE}")
        self._sync_retarget()

        tb = QToolBar("도구 모음", self)
        tb.setObjectName("toolbar_main")
        tb.setMovable(True)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        mb = self.menuBar()
        m = mb.addMenu("파일(&F)")
        m.setToolTipsVisible(True)
        self.m_recent = QMenu("최근 작업 세션", self)
        self.m_recent.aboutToShow.connect(lambda: self._fill_recent_menu(self.m_recent))
        for a in (self.a_open, self.a_batch, self.a_export, None, self.a_session_new, self.a_session_open, self.m_recent,
                  self.a_session_save, self.a_session_save_as, None, self.a_save_as, self.a_save_all_as, self.a_video,
                  self.a_video_isaac, self.a_video_dir,
                  self.a_folders, None,
                  self.a_settings, self.a_setup, None, self.a_quit):
            m.addSeparator() if a is None else m.addMenu(a) if isinstance(a, QMenu) else m.addAction(a)
        m = mb.addMenu("편집(&E)")
        m.setToolTipsVisible(True)
        for a in (self.a_undo, self.a_redo, None, self.a_rename, self.a_split, self.a_add_seg, self.a_merge_prev,
                  self.a_merge_next, self.a_start_here, self.a_end_here, self.a_delete_seg, self.a_cut_seg,
                  self.a_split_file, self.a_trim_start, self.a_trim_end, self.a_trim_next, self.a_trim_prev,
                  self.a_save_labels, None, self.a_remove, self.a_remove_all):
            m.addSeparator() if a is None else m.addAction(a)
        self._refresh_label_actions()
        m = mb.addMenu("보기(&V)")
        for d in self.docks.values():
            m.addAction(d.toggleViewAction())
        m.addAction(tb.toggleViewAction())
        m.addSeparator()
        for a in (self.a_compare, self.a_fit, self.a_reset, self.a_browser):
            m.addAction(a)
        m = mb.addMenu("재생(&P)")
        m.setToolTipsVisible(True)
        for a in (self.a_play, self.a_home, self.a_prev, self.a_next, None, self.a_next_problem, self.a_prev_problem,
                  self.a_show_problems):
            m.addAction(a) if a is not None else m.addSeparator()
        # 리타게팅 보정 of the human motions opened next (open ones keep theirs: reopen to compare)
        m = mb.addMenu("리타게팅(&R)")
        m.setToolTipsVisible(True)
        m.addSection("새로 여는 모션에 적용")  # an open motion: 인스펙터 > 보정
        m.addAction(self.a_foot_flat)
        m.addAction(self.a_swing)
        m.addAction(self.a_optimize)
        m.addAction(self.a_self_collision)
        m = mb.addMenu("물리(&S)")
        m.setToolTipsVisible(True)
        m.addAction(self.a_physics)
        # 균형 제어: what keeps the simulated robot up. A mode whose files are not here yet (GMT before the
        # setup assistant fetched it) says so in its label and tip; picking it explains and offers the assistant.
        # The same menu drops down from the toolbar's 물리 모드 button
        sub = self.m_balance = m.addMenu("균형 제어")
        sub.setToolTipsVisible(True)
        grp = QActionGroup(self)
        self.a_balance = {}
        for key, label in BALANCE.items():
            a = QAction(label, self, checkable=True)
            a.setChecked(key == sc.balance)
            a.triggered.connect(lambda _=False, k=key: self.set_balance(k))
            grp.addAction(a)
            sub.addAction(a)
            self.a_balance[key] = a
        self._refresh_balance_entries()
        self.m_assist = m.addMenu("골반 보조 힘 (Isaac)")
        grp = QActionGroup(self)
        self.a_assist = {}
        for val, label in ASSIST_LABELS.items():
            a = QAction(label, self, checkable=True)
            a.setChecked(val == sc.assist)
            a.triggered.connect(lambda _=False, v=val: sc.set_assist(v))
            grp.addAction(a)
            self.m_assist.addAction(a)
            self.a_assist[val] = a
        m.addAction(self.a_cancel)
        m = mb.addMenu("도움말(&H)")
        m.setToolTipsVisible(True)
        from .. import install

        for a in (self.a_workflow, self.a_readme, self.a_labels, None, self.a_update, self.a_install, self.a_uninstall, None,
                  self.a_about):
            m.addSeparator() if a is None else m.addAction(a)
        self.a_install.setVisible(install.is_portable())
        self.a_uninstall.setVisible(install.is_installed())

        # the toolbar: what is used all the time; playback is the timeline's, the rest is in the menus
        self.physics_btn = QToolButton()  # 물리 모드, and its 균형 제어 from the ▾
        self.physics_btn.setDefaultAction(self.a_physics)
        self.physics_btn.setMenu(self.m_balance)
        self.physics_btn.setPopupMode(QToolButton.MenuButtonPopup)
        self.physics_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        for a in (self.a_open, None, self.physics_btn, self.a_compare, self.a_fit):
            tb.addSeparator() if a is None else tb.addWidget(a) if isinstance(a, QWidget) else tb.addAction(a)
        self.addToolBar(Qt.TopToolBarArea, tb)

    def _build_status(self) -> None:
        """Permanent items show only when they matter: running jobs (with ✕ to cancel), physics mode while it is
        on, 환경 ⚠ when something is missing, the AI API when it failed to start."""
        sb = self.statusBar()
        self.st_jobs = QLabel()
        self.st_cancel = QToolButton()
        self.st_cancel.setDefaultAction(self.a_cancel)
        self.st_cancel.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.st_cancel.setAutoRaise(True)
        self.st_physics = QLabel()
        self.st_env = QToolButton()  # what is missing; opens 환경 설정
        self.st_env.setAutoRaise(True)
        self.st_env.clicked.connect(lambda: self.open_settings())
        self.st_api = QLabel()  # the AI API (retlens/app/api_server.py), when it could not start
        for w in (self.st_jobs, self.st_cancel, self.st_physics, self.st_env, self.st_api):
            if isinstance(w, QLabel):
                w.setContentsMargins(8, 0, 8, 0)
            w.hide()
            sb.addPermanentWidget(w)
        sb.addPermanentWidget(self.updates.button)  # "업데이트 0.9.1" (retlens/app/update_ui.py)

    # ---------------------------------------------------------------- 환경 설정
    auto_setup = True  # open 환경 설정 on the first start when something is missing (off for smoke tests)

    def _refresh_env(self, checks: list | None = None) -> list:
        checks = checks if checks is not None else settings.check_all()
        missing = [c for c in checks if not c.ok]
        self.st_env.setVisible(bool(missing))
        if missing:
            self.st_env.setText(f"환경 ⚠ {len(missing)}")
            self.st_env.setToolTip("쓸 수 없는 기능이 있습니다 (눌러서 환경 설정):\n" + "\n".join(
                f"- {c.name}: {c.needed_for}" for c in missing))
        return checks

    def _startup_check(self) -> None:
        if self.updates.startup(offer=self.auto_setup and self._restore is None, check=self.auto_setup):
            return  # going on to install / opening the installed copy: that one does its own first start
        checks = self._refresh_env()
        for c in checks:
            if not c.ok:
                self.scene.log(f"환경 점검: {c.name} 없음 - {c.detail} ({c.needed_for} 사용 불가)")
        first = not self.settings.value(layout_key("setup/checked"), False, type=bool)
        self.settings.setValue(layout_key("setup/checked"), True)
        if first and self.auto_setup and any(not c.ok for c in checks):
            self.open_settings()

    def open_settings(self) -> None:
        SettingsDialog(self).exec()

    _setup: "SetupAssistant | None" = None

    def open_setup(self) -> None:
        """One 설치 도우미 per window, reused: an install keeps running while it is closed and shows
        again when it is reopened."""
        if self._setup is None:
            self._setup = SetupAssistant(self)
        else:
            self._setup.refresh()
        self._setup.exec()

    def apply_settings(self, quiet: bool = False) -> None:
        """Saved 환경 설정 take effect now (scene folders, project panel, the status bar, 균형 제어)."""
        s = settings.load(reload=True)
        self.scene.apply_settings(s)
        if not s.dev_isaac and self.scene.balance == "isaac":  # 개발용 turned off: back to the default
            self.scene.set_balance("harness")
        self.project.reload()
        self._refresh_env()
        self._refresh_balance_entries()
        if bool(self.api) != s.api_enabled or (self.api is not None and self.api.port != s.api_port
                                               and self._api_port_asked != s.api_port):
            self._stop_api()
            self._start_api()
        self._refresh_api_status()  # turned off: a failure from before no longer matters
        if not quiet:
            self.status("환경 설정을 저장했습니다", 4000)

    # ---------------------------------------------------------------- AI API
    api = None
    _api_port_asked = None
    _api_error = ""  # why the API did not start (the status bar says so)

    def _start_api(self) -> None:
        """The local HTTP API for AI agents (retlens/app/api_server.py), when 환경 설정 has it on."""
        from .api_server import ApiBackend, ApiServer, discovery_path

        s = settings.load()
        self._api_port_asked, self._api_error = s.api_port, ""
        if not s.api_enabled:
            self._refresh_api_status()
            return
        try:
            self.api = ApiServer(ApiBackend(self.scene, self, on_gui=self._gui_call), s.api_port).start()
            self.scene.log(f"AI용 로컬 API: {self.api.url} (토큰: {discovery_path()})")
        except Exception as e:
            self.api = None
            self._api_error = f"{type(e).__name__}: {e}"
            self.scene.log(f"AI용 로컬 API를 열지 못함: {self._api_error}")
        self._refresh_api_status()

    def _stop_api(self) -> None:
        if self.api is not None:
            self.api.stop()
            self.api = None

    def _refresh_api_status(self) -> None:
        """Only a failure shows: the running API's address is in 환경 설정 > AI 연동."""
        self.st_api.setVisible(bool(self._api_error) and self.api is None and settings.load().api_enabled)
        self.st_api.setText("API 시작 실패")
        self.st_api.setToolTip(f"AI용 로컬 API를 열지 못했습니다: {self._api_error}\n(환경 설정 > AI 연동에서 포트를 바꿉니다)")

    def _gui_call(self, fn):
        """Run fn on the GUI thread and return its result (from the API's request threads)."""
        if QThread.currentThread() is self.thread():
            return fn()
        box = {"fn": fn}
        self._invoker.call.emit(box)  # blocking queued: returns once the GUI thread ran it
        if "error" in box:
            raise box["error"]
        return box.get("result")

    @staticmethod
    def skill_path() -> str:
        """The AI guide: the installed program's ai\\retlens\\SKILL.md, or the repository's
        .claude\\skills\\retlens\\SKILL.md ("" when neither is there)."""
        for p in (app_paths.resource("ai", "retlens", "SKILL.md"),
                  os.path.join(app_paths.REPO_ROOT, ".claude", "skills", "retlens", "SKILL.md")):
            if os.path.isfile(p):
                return p
        return ""

    def install_skill(self) -> None:
        """Copy SKILL.md into the user's Claude Code skills folder (~/.claude/skills/retlens)."""
        import shutil

        src = self.skill_path()
        if not src:
            QMessageBox.warning(self, "AI 가이드", "SKILL.md를 찾지 못했습니다.")
            return
        dst = os.path.join(os.path.expanduser("~"), ".claude", "skills", "retlens", "SKILL.md")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        QMessageBox.information(self, "AI 가이드", f"스킬을 설치했습니다:\n{dst}\n\nClaude Code에서 RetLens 작업을 하면 이 안내를 씁니다.")

    def need(self, key: str, what: str) -> bool:
        """True when what `key` stands for is there; otherwise say what is missing and offer 환경 설정."""
        c = next((c for c in settings.check_all() if c.key == key), None)
        if c is None or c.ok:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(f"{c.name} 필요")
        box.setTextFormat(Qt.RichText)
        box.setText(f"{escape(what)}에는 <b>{escape(c.name)}</b>이(가) 필요합니다.<br><br>{escape(c.detail)}<br>"
                    f"{escape(c.hint)}")
        from ..prereqs import KEYS

        setup = box.addButton("설치 도우미 열기", QMessageBox.AcceptRole) if key in KEYS else None
        go = box.addButton("환경 설정 열기", QMessageBox.AcceptRole)
        box.addButton("닫기", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is go:
            self.open_settings()
        elif setup is not None and box.clickedButton() is setup:
            self.open_setup()
        return False

    def reset_layout(self) -> None:
        self.restoreState(self._default_state)
        for key, d in self.docks.items():
            d.setVisible(key not in self.DEFAULT_HIDDEN)

    # ---------------------------------------------------------------- selection / items
    def item_by_id(self, key) -> Item | None:
        return next((it for it in self.scene.items if id(it) == key), None)

    def selected_items(self) -> list[Item]:
        """The selected motions still open, in list order (the main one among them)."""
        keep = set(map(id, self.selection))
        if self.selected is not None:
            keep.add(id(self.selected))
        return [it for it in self.scene.items if id(it) in keep]

    def select_range(self, item: Item, add: bool = False) -> None:
        """Shift+click: the motions from the main selected one to this one (in list order) selected; Ctrl+Shift+click
        adds them to the selection. The main one stays where the range started (the next Shift+click goes from it)."""
        items = self.scene.items
        anchor = self.selected if self.selected in items else None
        if anchor is None or item not in items:
            self.select(item)
            return
        i, j = sorted((items.index(anchor), items.index(item)))
        span = items[i:j + 1]
        many = [*[it for it in self.selected_items() if it not in span], *span] if add else span
        self.select(anchor, many=many)

    def toggle_select(self, item: Item) -> None:
        """Ctrl+click: the motion added to the selection (the main one now), or taken out of it."""
        cur = self.selected_items()
        if item in cur and len(cur) > 1:
            rest = [it for it in cur if it is not item]
            self.select(self.selected if self.selected in rest else rest[-1], many=rest)
        elif item not in cur:
            self.select(item, many=[*cur, item])

    def select(self, item: Item | None, many=None) -> None:
        """Select the motion (the inspector shows it); many: the motions selected with it (Ctrl+click)."""
        if self.label_sel is not None and self.label_sel[0] is not item:
            self.label_sel = None
        self.selected = item
        self.scene.select_tag(item)  # its name tag in front of the others
        self.selection = [it for it in (many or []) if it is not None] or ([item] if item is not None else [])
        if item is not None and item not in self.selection:
            self.selection.append(item)
        self.hierarchy.select(self.selection)
        self.inspector.show_item(item)
        self.docks["inspector"].raise_()
        self.timeline.tracks.update()
        self.a_video.setEnabled(item is not None)
        self.a_video_isaac.setEnabled(item is not None)
        self.a_remove.setEnabled(item is not None)
        self.a_remove.setText(f"선택한 모션 {len(self.selection)}개 제거" if len(self.selection) > 1 else "선택한 모션 제거")
        self.a_save_as.setText(f"선택한 모션 {len(self.selection)}개 다른 이름으로 저장..." if len(self.selection) > 1
                               else "모션 다른 이름으로 저장...")
        self.a_save_as.setEnabled(item is not None)
        self._refresh_label_actions()

    def remove(self, item: Item | None) -> None:
        if item is not None:
            self.remove_items([item])

    def remove_items(self, items: list[Item]) -> None:
        """Close these motions after asking (unsaved label edits: whether to save them; else whether to close);
        several at once are one step of 되돌리기."""
        items = [it for it in items if it in self.scene.items]
        if not items:
            return
        if any(self.scene.labels_dirty(it) for it in items):  # its question says it all
            if not self._confirm_discard_labels(items, "제거하면", trims=False):
                return
        elif self.confirm_unsaved:
            cut = [it for it in items if self.scene.trim_unsaved(it)]
            if QMessageBox.question(self, "모션 제거", (f"모션 {len(items)}개를 제거할까요?\n\n" if len(items) > 1 else
                                                     "이 모션을 제거할까요?\n\n") + _names(items)
                                    + (f"\n\n{_names(cut)}에는 아직 다른 이름으로 저장하지 않은 잘라낸 시간이 있습니다."
                                       if cut else "")
                                    + "\n\n(파일은 그대로입니다. Ctrl+Z로 되돌릴 수 있습니다)") != QMessageBox.Yes:
                return
        if len(items) == 1:
            self.scene.remove(items[0])
            return
        with self.scene.history_group(f"모션 {len(items)}개 제거"):
            for it in items:
                self.scene.remove(it)

    def move_motion(self, item: Item, index: int) -> None:
        """A motion's name dragged to another place in the timeline: the list, the 3D view's lanes and the work
        session follow (MotionScene.move_item)."""
        if self.scene.move_item(item, index):
            self.status(f"{item.label}: {self.scene.items.index(item) + 1}번째로 옮김 (Ctrl+Z로 되돌림)", 5000)

    def start_compare(self, on: bool = True, ref: Item | None = None, item: Item | None = None) -> None:
        """Turn the overlay comparison on (A and B from the 비교 tab unless given; B defaults to
        the selected motion) or off."""
        sc = self.scene
        if on:
            items = sc.items
            p = self.compare_panel
            a = ref or (sc.compare.ref if sc.compare.ref in items else p._combo_item(p.ref))
            b = item or (self.selected if self.selected in items and self.selected is not a and ref is None
                         else sc.compare.item if sc.compare.item in items else p._combo_item(p.item))
            if a is None or a is b:
                a = next((it for it in items if it is not b), None)
            if b is None or b is a:
                b = next((it for it in items if it is not a), None)
            sc.set_compare(on=True, ref=a, item=b)
            self.compare_tabs.setCurrentWidget(self.compare_panel)
            self.docks["compare"].raise_()
        else:
            sc.set_compare(on=False)

    def remove_all(self) -> None:
        items = list(self.scene.items)
        if not items:
            return
        if any(self.scene.labels_dirty(it) for it in items):  # its question says it all
            if not self._confirm_discard_labels(items, "모두 제거하면", trims=False):
                return
        elif QMessageBox.question(self, "모두 제거", f"열린 모션 {len(items)}개를 모두 제거할까요?\n"
                                                    "(파일은 그대로입니다)") != QMessageBox.Yes:
            return
        with self.scene.history_group(f"모션 {len(items)}개 모두 제거"):  # one step of 되돌리기
            for it in items:
                self.scene.remove(it)

    # ---------------------------------------------------------------- label editing (retlens.motion_labels)
    # A segment is picked in the timeline or the inspector's list; the edits act on it, each one undo step of its
    # motion (MotionScene.edit_labels). Edited labels stay in the window until 라벨 CSV로 저장.
    label_sel = None  # (motion, segment) picked
    _sel_cache = None  # (labels, segment, segment is in them): label_selection runs on every paint
    confirm_unsaved = True  # ask before unsaved label edits go (off for smoke tests)

    def label_selection(self):
        """(motion, its labels, segment) picked, while that segment is still one of the selected motion's."""
        sel = self.label_sel
        if sel is None or sel[0] is not self.selected or sel[0] not in self.scene.items:
            return None
        it, seg = sel
        lab = it.labels
        if lab is None:
            return None
        cache = self._sel_cache
        if cache is None or cache[0] is not lab or cache[1] is not seg:
            self._sel_cache = cache = (lab, seg, any(s is seg for s in lab.segments))
        return (it, lab, seg) if cache[2] else None

    def set_label_selection(self, item: Item | None, seg) -> None:
        if item is not None and item is not self.selected:
            self.select(item)
        self.label_sel = (item, seg) if item is not None and seg is not None else None
        self.timeline.tracks.update()
        self.inspector.select_segment(seg if self.label_sel is not None else None)
        self._refresh_label_actions()

    def edit_labels(self, item: Item, base, result, what: str, before=None) -> bool:
        """Put an edit's result (new labels, segment to pick) on the motion as one undo step."""
        new, seg = result
        if not self.scene.edit_labels(item, base, new, what, before=before, after=seg):
            self.status("라벨이 그사이 다른 곳(API·자동 라벨·다시 리타게팅)에서 바뀌어 이 편집은 하지 않았습니다", 8000)
            return False
        if new is not base:
            self._pick_after_edit(item, seg)
            self.status(f"{item.label}: {what} (Ctrl+Z 되돌리기)", 5000)
        return True

    def _pick_after_edit(self, item: Item, seg) -> None:
        """The segment an edit (or undo) leaves picked; the labels event that came first saw the old one."""
        self.label_sel = (item, seg) if seg is not None else None
        self.timeline.tracks.update()
        self.inspector.select_segment(seg)
        self._refresh_label_actions()

    def _edit_picked(self, what: str, make) -> None:
        """make(motion, labels, segment) -> (new labels, segment) on the picked segment; what is wrong goes to the
        status bar."""
        sel = self.label_selection()
        if sel is None:
            self.status("고른 라벨 구간이 없습니다 (타임라인이나 인스펙터의 구간 표에서 구간을 누릅니다)", 6000)
            return
        it, lab, seg = sel
        try:
            result = make(it, lab, seg)
        except ValueError as e:
            self.status(str(e), 6000)
            return
        if result is not None:
            self.edit_labels(it, lab, result, what, before=seg)

    def _ask_label(self, title: str, text: str, track: str, current: str = "", item: Item | None = None) -> str | None:
        """A label to give: the label definition files' labels (자동 라벨 규칙 파일, the track's first) and the ones
        in use, or a new one typed. Under the list: what the definition says of the label shown."""
        d = LabelPickDialog(self, title, text, self.scene, track, current, item)
        return d.label() if d.exec() == QDialog.Accepted else None

    def label_rename(self) -> None:
        sel = self.label_selection()
        if sel is None:
            self._edit_picked("라벨 바꾸기", None)
            return
        label = self._ask_label("라벨 바꾸기", f"{sel[2].label} ({sel[2].start:.2f}–{sel[2].end:.2f} s)의 새 라벨:",
                                sel[2].track, sel[2].label, sel[0])
        if label is not None:
            self._edit_picked("라벨 바꾸기", lambda it, lab, seg: motion_labels.relabeled(
                lab, seg, label, self.scene.label_definition(label, seg.track, it)))

    def label_split(self) -> None:
        self._edit_picked("구간 나누기", lambda it, lab, seg: motion_labels.split(lab, seg, self.scene.t - it.offset,
                                                                             it.robot.fps))

    def label_merge(self, direction: int) -> None:
        self._edit_picked("구간 합치기", lambda it, lab, seg: motion_labels.merged(lab, seg, direction))

    def label_delete(self) -> None:
        self._edit_picked("구간 삭제", lambda it, lab, seg: motion_labels.removed(lab, seg))

    def label_edge_here(self, which: str) -> None:
        """The picked segment's start or end to the playhead (with Left / Right: frame by frame)."""
        def make(it, lab, seg):
            t = self.scene.t - it.offset
            if (which == "start" and t >= seg.end) or (which == "end" and t <= seg.start):
                raise ValueError(f"재생 위치가 구간의 {'끝' if which == 'start' else '시작'}보다 "
                                 f"{'뒤' if which == 'start' else '앞'}에 있습니다")
            return motion_labels.with_bounds(lab, seg, t if which == "start" else seg.start,
                                             t if which == "end" else seg.end, it.robot.fps, it.robot.duration)
        self._edit_picked("구간 시작을 재생 위치로" if which == "start" else "구간 끝을 재생 위치로", make)

    def edit_segment(self, item: Item, base, seg, field: str, value) -> None:
        """An edit typed in the inspector's segment list (a cell left as it was: nothing)."""
        if field != "label" and abs(float(value) - (seg.start if field == "start" else seg.end)) < 1e-3:
            return
        try:
            if field == "label":
                result = motion_labels.relabeled(base, seg, str(value),
                                                 self.scene.label_definition(str(value).strip(), seg.track, item))
            else:
                start, end = (float(value), seg.end) if field == "start" else (seg.start, float(value))
                result = motion_labels.with_bounds(base, seg, start, end, item.robot.fps, item.robot.duration)
        except ValueError as e:
            self.status(str(e), 6000)
            return
        self.edit_labels(item, base, result, "라벨 바꾸기" if field == "label" else "구간 시간 고치기", before=seg)

    def label_add(self, item: Item, track: str, t: float) -> None:
        """A segment in the unlabelled gap under motion time t on a track; its label is asked first."""
        base = item.labels
        label = self._ask_label("구간 추가", f"{track or '라벨'} 트랙, {t:.2f} s의 빈칸에 붙일 라벨:", track, item=item)
        if label is None:
            return
        try:
            result = motion_labels.added(base, track, t, item.robot.fps, item.robot.duration, label,
                                         self.scene.label_definition(label, track, item))
        except ValueError as e:
            self.status(str(e), 6000)
            return
        self.edit_labels(item, base, result, "구간 추가")

    def label_add_here(self, item: Item | None) -> None:
        """구간 추가 at the playhead: on the picked segment's track, the only track, else a track to name."""
        if item is None:
            return
        sel, lab = self.label_selection(), item.labels
        tracks = lab.tracks if lab is not None and not lab.error else []
        if sel is not None and sel[0] is item:
            self.label_add(item, sel[2].track, self.scene.t - item.offset)
        elif len(tracks) == 1:
            self.label_add(item, tracks[0], self.scene.t - item.offset)
        else:
            self.label_new_track(item)

    def label_new_track(self, item: Item) -> None:
        """A label track (or the motion's first labels): its name and the first segment's label, filling the gap
        under the playhead."""
        lab = item.labels
        d = QDialog(self)
        d.setWindowTitle(f"새 라벨 트랙 - {item.label}")
        form = QFormLayout(d)
        defined = self.scene.label_definitions(item)[0]
        track = QComboBox()
        track.setEditable(True)
        track.addItems(dict.fromkeys(["", *defined,  # the label definition files' tracks, then the ones in use
                                      *[t for it in self.scene.items if it.labels is not None for t in it.labels.tracks]]))
        track.setToolTip("비워 두면 이름 없는 트랙 (트랙이 하나일 때 흔함). 라벨 정의 파일(자동 라벨 규칙)의 트랙이 먼저 나옵니다")
        form.addRow("트랙", track)
        label = QComboBox()
        label.setEditable(True)
        label.setInsertPolicy(QComboBox.NoInsert)
        label.setMaxVisibleItems(25)

        touched = [False]  # the label typed or picked by the user: kept when the track changes (else the track's first)
        label.lineEdit().textEdited.connect(lambda _t: touched.__setitem__(0, True))
        label.activated.connect(lambda _i: touched.__setitem__(0, True))

        def fill(name: str) -> None:  # the track's defined labels first, as it is typed or picked
            kept = label.currentText() if touched[0] else ""
            label.blockSignals(True)
            label.clear()
            label.addItems(self.scene.label_names(name.strip(), item) or [motion_labels.NEW_LABEL])
            if kept:
                label.setEditText(kept)
            else:
                label.setCurrentIndex(0)
            label.blockSignals(False)

        fill(track.currentText())
        track.currentTextChanged.connect(fill)
        form.addRow("첫 구간 라벨", label)
        t = self.scene.t - item.offset
        form.addRow(QLabel(f"재생 위치({t:.2f} s)의 빈칸을 채웁니다. 그 뒤 끝을 끌거나 나눠서 다듬습니다."))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(d.accept)
        buttons.rejected.connect(d.reject)
        form.addRow(buttons)
        if d.exec() != QDialog.Accepted:
            return
        name = track.currentText().strip()
        try:
            result = motion_labels.added(lab, name, t, item.robot.fps, item.robot.duration, label.currentText(),
                                         self.scene.label_definition(label.currentText().strip(), name, item))
        except ValueError as e:
            self.status(str(e), 6000)
            return
        self.edit_labels(item, lab, result, "라벨 트랙 추가")

    def label_undo(self, redo: bool = False) -> dict | None:
        """되돌리기 / 다시 실행 (Ctrl+Z / Ctrl+Y, Ctrl+Shift+Z): the work's last step, whichever motion it was on
        (MotionScene.undo); that motion is selected, a label step's segment picked."""
        done = self.scene.undo(redo=redo)
        if done is None:
            self.status(f"{'다시 실행할' if redo else '되돌릴'} 작업이 없습니다", 4000)
            return None
        item = done["item"]
        if item is not None and item in self.scene.items:
            if item is not self.selected:
                self.select(item)
            if done.get("replaced") is not None:  # 다시 리타게팅 undone: the 분석 tab's 기준 follows
                self._analysis_ref_follows(item, self.analysis.ref_item() is done["replaced"])
            if done["kind"] == "labels":
                self._pick_after_edit(item, done["segment"])
        self._refresh_label_actions()
        self.dataset.trim_show()  # a cut undone: the 트리밍 line's kept time follows
        self.status(f"{'다시 실행' if redo else '되돌림'} · {done['what']}", 5000)
        return done

    def delete_selected(self) -> None:
        """Delete: the picked label segment while the timeline or the segment list has the focus, else the
        selected motion."""
        fw = QApplication.focusWidget()
        here = fw is not None and (fw is self.timeline.tracks or self.inspector.isAncestorOf(fw))
        if here and self.label_selection() is not None:
            self.label_delete()
        else:
            self.remove_items(self.selected_items())

    def label_menu(self, m: QMenu, it: Item, seg) -> None:
        """A picked segment's entries (timeline and segment list right-click)."""
        for a in (self.a_rename, self.a_split, self.a_merge_prev, self.a_merge_next, self.a_start_here, self.a_end_here,
                  self.a_delete_seg, self.a_cut_seg):
            m.addAction(a)

    # ---------------------------------------------------------------- 시간 잘라내기, 다른 이름으로 저장
    # The cuts mark time to leave out (MotionScene.cut_time, an undo step like a label edit); the motion and its
    # file stay as they are, and 다른 이름으로 저장 writes the rest (retlens.dataset.export_motion, removed=...).
    def _range(self):
        """The Shift+dragged time range (motion, start_s, end_s) while that motion is still open."""
        r = self.time_range
        return r if r is not None and r[0] in self.scene.items else None

    def set_time_range(self, it: Item | None, a: float = 0.0, b: float = 0.0) -> None:
        """Pick a time range of a motion (its own time; None or empty: none)."""
        self.time_range = None if it is None or abs(b - a) < 1e-6 else (it, min(a, b), max(a, b))
        self.timeline.tracks.update()
        self._refresh_label_actions()

    def cut_picked(self) -> None:
        rng = self._range()
        if rng is not None:  # the Shift+dragged range first
            it, a, b = rng
            self.set_time_range(None)
            self._cut(it, a, b, f"시간 잘라내기: {a:.2f}–{b:.2f}s")
            return
        sel = self.label_selection()
        if sel is None:
            self.status("타임라인에서 Shift+드래그로 범위를 고르거나, 잘라낼 라벨 구간을 고르세요", 5000)
            return
        it, _lab, seg = sel
        self._cut(it, seg.start, seg.end, f"시간 잘라내기: {seg.label}")

    def cut_playhead(self, it: Item, to_end: bool) -> None:
        """Cut from the playhead to the motion's end (to_end), or from its start to the playhead."""
        t = self.scene.t - it.offset
        self._cut(it, t, it.robot.duration, "재생 위치부터 끝까지 잘라내기") if to_end else \
            self._cut(it, 0.0, t, "처음부터 재생 위치까지 잘라내기")

    def _cut(self, it: Item, a: float, b: float, what: str) -> None:
        if not self.scene.cut_time(it, a, b, what):
            self.status(f"{it.label}: 잘라낼 시간이 없습니다 (재생 위치가 모션 밖이거나 이미 잘라낸 시간)", 5000)
            return
        kept = sum(e - s for s, e in self.scene.kept_spans(it))
        self.status(f"{it.label}: {what} · 남은 {kept:.2f}초 / {it.robot.duration:.2f}초 (다른 이름으로 저장할 때 빠짐, "
                    "Ctrl+Z로 되돌림)", 8000)
        self._refresh_label_actions()

    def split_file_here(self, it: Item | None) -> None:
        """파일 나누기 at the playhead: 다른 이름으로 저장 writes the motion as one file per part."""
        if it is None:
            self.status("나눌 모션을 고르세요", 4000)
            return
        t = self.scene.t - it.offset
        if not self.scene.split_file(it, t, f"파일 나누기: {t:.2f}s"):
            self.status(f"{it.label}: 여기서는 나눌 수 없습니다 (재생 위치가 모션 처음·끝이거나 밖, 또는 이미 나눈 곳)", 5000)
            return
        n = len(self.scene.parts(it))
        self.status(f"{it.label}: {t:.2f}s에서 파일 나누기 · 다른 이름으로 저장하면 파일 {n}개 (Ctrl+Z로 되돌림)", 8000)
        self._refresh_label_actions()

    def split_by_track(self, it: Item, track: str) -> None:
        """라벨 구간마다 파일 나누기 (MotionScene.split_by_track): one file per segment of the track when saved."""
        if not self.scene.split_by_track(it, track):
            self.status(f"{it.label}: 라벨 트랙 '{track}'로 바뀌는 것이 없습니다 (구간이 없거나 이미 그렇게 나눔)", 5000)
            return
        n = len(self.scene.parts(it))
        self.status(f"{it.label}: 라벨 트랙 '{track}'의 구간마다 나눔 · 다른 이름으로 저장하면 파일 {n}개, 이름은 라벨 "
                    "(구간 밖 시간은 빠짐, Ctrl+Z로 되돌림)", 8000)
        self._refresh_label_actions()

    def split_units(self, it: Item) -> None:
        """최소 단위로 나누기 (retlens.units): the units of the kept time found in the background, then put on the
        motion's 최소단위 label track and split by it (one undo step)."""
        human = measured_human(it)
        if human is None or getattr(self, "_finding_units", False):
            return
        self._finding_units = True
        span, dur = self.scene.kept_bounds(it), it.robot.duration
        labels_then = it.labels

        def work():
            try:
                res = units.find_units(human, dur, span)
                err = None
            except Exception as e:
                res, err = None, f"{type(e).__name__}: {e}"

            def finish():
                self._finding_units = False
                if err is not None:
                    QMessageBox.warning(self, "최소 단위로 나누기", f"{it.label}: {err}")
                    return
                if it not in self.scene.items:
                    return
                if it.labels is not labels_then:  # the labels changed meanwhile: put the units on what is there now
                    self.status(f"{it.label}: 찾는 동안 라벨이 바뀌어 지금 라벨에 최소단위 트랙을 넣습니다", 5000)
                found = res["units"]
                changed = self.scene.apply_units(it, units.segments(found), units.TRACK)
                text = "\n".join(res["notes"])
                if not changed:
                    self.status(f"{it.label}: 최소 단위 {len(found)}개, 이미 그렇게 나뉘어 있습니다", 6000)
                else:
                    self.status(f"{it.label}: 최소 단위 {len(found)}개로 나눔 · 다른 이름으로 저장하면 파일 {len(found)}개 "
                                "(Ctrl+Z로 되돌림)", 10000)
                    self._refresh_label_actions()
                if res["kind"] != "carry" and text:
                    QMessageBox.information(self, "최소 단위로 나누기", f"{it.label}\n\n{text}")
            self.bridge.gui.emit(finish)

        self.status(f"{it.label}: 최소 단위를 찾는 중 (물체와 손을 재는 데 몇 초)")
        threading.Thread(target=work, daemon=True, name="units").start()

    def cut_unreal(self, it: Item) -> None:
        """현실과 다른 구간 잘라내기: the time where the physics result shown is not what a real robot could do
        (retlens.sim_export.unreal_spans), cut out in one undo step."""
        unreal = self.scene.problems(it).get("unreal") or []
        if not self.scene.cut_times(it, unreal, f"현실과 다른 구간 잘라내기 ({self.scene.mode_label()})"):
            self.status(f"{it.label}: 잘라낼 것이 없습니다 (이미 잘라냄)", 5000)
            return
        self.status(f"{it.label}: 현실과 다른 구간 {len(unreal)}곳을 잘라냄 ({self.scene.mode_label()}, Ctrl+Z로 되돌림)", 8000)
        self._refresh_label_actions()

    def cut_menu(self, m: QMenu, it: Item) -> None:
        """The motion's right-click 시간 잘라내기·나누기 entries."""
        rng = self._range()
        if rng is not None and rng[0] is it:
            m.addAction(f"고른 범위 잘라내기 ({rng[1]:.2f}–{rng[2]:.2f}s)", self.cut_picked)
        sel = self.label_selection()
        if sel is not None and sel[0] is it and (rng is None or rng[0] is not it):
            m.addAction(self.a_cut_seg)
        t = self.scene.t - it.offset
        inside = 0.0 < t < it.robot.duration
        a = m.addAction(f"재생 위치({t:.2f}s)부터 끝까지 잘라내기", lambda: self.cut_playhead(it, True))
        a.setEnabled(inside)
        a = m.addAction(f"처음부터 재생 위치({t:.2f}s)까지 잘라내기", lambda: self.cut_playhead(it, False))
        a.setEnabled(inside)
        unreal = self.scene.problems(it).get("unreal") if self.scene.physics_on else None
        if unreal:
            secs = sum(b - a for a, b in unreal)
            a = m.addAction(f"현실과 다른 구간 잘라내기 ({len(unreal)}곳, {secs:.1f}초)", lambda: self.cut_unreal(it))
            a.setToolTip("물리 결과에서 보조 힘이 체중의 20%를 넘거나 넘어진 앞뒤라, 실제 로봇은 이렇게 움직이지 못하는 시간")
        m.addSeparator()
        a = m.addAction(f"재생 위치({t:.2f}s)에서 파일 나누기", lambda: self.split_file_here(it))
        a.setEnabled(inside)
        splits = self.scene.split_points(it)
        if splits:
            near = min(splits, key=lambda s: abs(s - t))
            m.addAction(f"가장 가까운 나누기({near:.2f}s) 빼기",
                        lambda: self.scene.unsplit(it, near) and self._refresh_label_actions())
            m.addAction(f"나누기 모두 빼기 ({len(splits)}곳)",
                        lambda: self.scene.unsplit(it) and self._refresh_label_actions())
        a = m.addAction("최소 단위로 나누기 (운반 하나씩)", lambda: self.split_units(it))
        a.setToolTip("물체를 집어 옮겨 놓는 일 하나마다 파일 하나로 나눕니다. 나누는 곳은 두 운반 사이에서 몸이 가장 "
                     f"멈춘 순간입니다. 단위는 '{units.TRACK}' 라벨 트랙에 들어가고(물체와 손은 메모 칸), 잘라낸 시간 안쪽만 봅니다")
        a.setEnabled(measured_human(it) is not None and not getattr(self, "_finding_units", False))
        tracks = list(dict.fromkeys(s.track for s in it.labels.segments)) if it.labels is not None else []
        if tracks:
            sub = m.addMenu("라벨 구간마다 파일 나누기")
            sub.setToolTip("고른 라벨 트랙의 구간마다 파일 하나로 나눕니다. 구간 밖 시간은 잘라내고, 파일 이름은 라벨로 채웁니다")
            for tr in tracks:
                n = len(human_export.track_parts(it.labels, tr, it.robot.fps, it.robot.duration))
                a = sub.addAction(f"{tr or '(트랙 없음)'} ({n}구간)", lambda tr=tr: self.split_by_track(it, tr))
                a.setEnabled(n > 0)
        m.addSeparator()
        a = m.addAction("잘라낸 시간 모두 취소", lambda: self.scene.clear_cuts(it) and self._refresh_label_actions())
        a.setEnabled(bool(self.scene.cut_spans(it)))

    def save_motion_as(self, it: Item) -> None:
        """다른 이름으로 저장: the motion's robot motion without its cut spans, under a new name (one file per format, or
        <name>_<start>-<end>s pieces when a cut in the middle leaves two parts), its labels as in the window and
        a .json each."""
        sc = self.scene
        kept = sc.parts(it)
        if not kept:
            QMessageBox.warning(self, "다른 이름으로 저장", f"{it.label}: 모든 시간을 잘라내 저장할 것이 없습니다.")
            return
        trim, lab = sc._trim(it), it.labels  # as the dialog shows them (the timeline can change meanwhile)
        while True:
            dlg = export_dialogs.SaveMotionAsDialog(
                self, self.settings, it.label, it.robot.duration, kept, sc.cut_spans(it),
                os.path.join(os.path.dirname(it.source), "retlens_export"), self._save_as_name(it),
                splits=sc.split_points(it), hints=self._part_label_names(it, kept))
            if dlg.exec() != QDialog.Accepted:
                return
            out, names, formats = dlg.folder.path(), dlg.names(), dlg.formats.value()
            why = self._human_save_problem(it, formats) or self._phys_save_problem(it, formats)
            if why:
                QMessageBox.warning(self, "다른 이름으로 저장", why)
                continue
            files = export_dialogs.save_as_files(out, names, formats, dlg.labels.isChecked() and lab is not None)
            files += self._human_files(it, out, names, formats, dlg.labels.isChecked() and lab is not None)
            files += self._phys_files(it, out, names, formats, dlg.labels.isChecked() and lab is not None)
            owner = self._owner_of(files)
            if owner is not None:
                QMessageBox.warning(self, "다른 이름으로 저장", f"{owner.label}의 원본 파일이나 라벨 파일을 덮어쓰게 됩니다."
                                    f"\n\n{out}\n\n다른 이름이나 폴더를 고르세요.")
                continue
            there = [p for p in files if os.path.exists(p)]
            if there and QMessageBox.question(
                    self, "다른 이름으로 저장", "이미 있는 파일을 덮어쓸까요?\n\n" + "\n".join(os.path.basename(p) for p in there[:8])
                    + (f"\n외 {len(there) - 8}개" if len(there) > 8 else "")) != QMessageBox.Yes:
                continue
            break
        with_labels = dlg.labels.isChecked()

        def done(res):
            n, secs = len(res["pieces"]), sum(p["duration_s"] for p in res["pieces"])
            first = it.info["saved_as"]
            notes = (res.get("human") or {}).get("notes") or []
            self.status(f"다른 이름으로 저장: {it.label} → {os.path.basename(first)}"
                        + (f" 외 {n - 1}개" if n > 1 else "") + f" ({secs:.1f}초)"
                        + (" · 사람 모션 함께" if res.get("human") else "")
                        + (f" · 물리 값 함께 (현실과 가까움 {res['physics']['realistic_pct']:.0f}%)" if res.get("physics") else "")
                        + " · 우클릭 > 파일 위치 열기", 10000)
            if notes:
                QMessageBox.information(self, "다른 이름으로 저장", "\n".join(notes))

        if not {export_dialogs.HUMAN_FORMAT, export_dialogs.PHYS_FORMAT} & set(formats):  # robot files only: here
            try:
                res = self._write_saved_as(it, out, names, formats, with_labels, trim, lab)
            except Exception as e:
                QMessageBox.warning(self, "다른 이름으로 저장", f"{type(e).__name__}: {e}")
                return
            done(res)
            return
        if getattr(self, "_saving_all", False):
            self.status("다른 이름으로 저장하는 중입니다", 4000)
            return
        self._saving_all = True  # the person's file (an FBX through Blender) can take a while: in the background

        def work():
            try:
                res = self._write_saved_as(it, out, names, formats, with_labels, trim, lab,
                                           progress=lambda t: self.bridge.gui.emit(lambda t=t: self.status(t)))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"

                def failed():
                    self._saving_all = False
                    QMessageBox.warning(self, "다른 이름으로 저장", err)
                self.bridge.gui.emit(failed)
                return

            def finish():
                self._saving_all = False
                done(res)
            self.bridge.gui.emit(finish)

        self.status(f"다른 이름으로 저장 중: {it.label} (사람 모션 함께)")
        threading.Thread(target=work, daemon=True, name="save-as").start()

    def _save_as_name(self, it: Item) -> str:
        """다른 이름으로 저장's default name: the file's, _trim when cut time leaves one file."""
        stem = os.path.splitext(os.path.basename(it.source))[0]
        return stem + ("_trim" if self.scene.cut_spans(it) and len(self.scene.parts(it)) == 1 else "")

    @staticmethod
    def _own_files(it: Item) -> set[str]:
        """The motion's own files (its file, a C3D's solve, its label file): never written over."""
        return {_file_key(p) for p in (it.source, it.info.get("solved_motion"), it.labels.path if it.labels else None) if p}

    def _owner_of(self, files) -> Item | None:
        """The open motion one of these files would write over (its file, a C3D's solve, its label file), if any."""
        keys = {_file_key(p) for p in files}
        return next((it for it in list(self.scene.items) if self._own_files(it) & keys), None)

    @staticmethod
    def _human_save_problem(it: Item, formats) -> str | None:
        """Why 사람 모션 cannot be saved with these formats for this motion (None: it can, or it was not asked)."""
        if export_dialogs.HUMAN_FORMAT not in formats:
            return None
        human = measured_human(it)
        why = human_export.why_not(human)
        if why:
            return f"{it.label}: 사람 모션을 저장할 수 없습니다. {why}"
        if human_export.kind_of(human) == "amass" and "npz" in formats:
            return (f"{it.label}: AMASS 사람 모션(npz)과 로봇 npz는 이름이 같아 한 폴더에 함께 저장할 수 없습니다. 형식을 "
                    "하나만 고르거나 따로 저장하세요")
        return None

    @staticmethod
    def _human_files(it: Item, out: str, names, formats, labels: bool) -> list[str]:
        """The files 사람 모션 adds to 다른 이름으로 저장 (none when not asked)."""
        if export_dialogs.HUMAN_FORMAT not in formats:
            return []
        return human_export.planned_files(measured_human(it), out, names, labels)

    def _phys_save_problem(self, it: Item, formats) -> str | None:
        """Why 물리 값 cannot be saved for this motion with the window's 균형 제어 (None: it can, or it was not asked)."""
        if export_dialogs.PHYS_FORMAT not in formats:
            return None
        sc = self.scene
        if sc.is_sim_result(it):
            return f"{it.label}: 이미 물리 결과입니다. 물리 값은 원래 모션을 열어 저장하세요"
        if sc.balance == "isaac":
            return "물리 값은 MuJoCo 결과로 씁니다. 물리 > 균형 제어를 MuJoCo 쪽(보조 힘, 없음, GMT)으로 바꾸세요"
        why = sc.robot_physics_problem(sc.balance) or sc.policy.problem(sc.balance)
        return f"{it.label}: 물리 값을 저장할 수 없습니다. {why}" if why else None

    @staticmethod
    def _phys_files(it: Item, out: str, names, formats, labels: bool) -> list[str]:
        """The files 물리 값 adds to 다른 이름으로 저장 (none when not asked; the labels beside them when nothing else
        is written)."""
        if export_dialogs.PHYS_FORMAT not in formats:
            return []
        alone = not [f for f in formats if f != export_dialogs.PHYS_FORMAT]
        return sim_export.planned_files(out, names) + (
            [os.path.join(out, n + sim_export.SUFFIX + ".labels.csv") for n in names] if alone and labels else [])

    def _part_label_names(self, it: Item, parts) -> list[str] | None:
        """File names for 다른 이름으로 저장's parts when they are exactly the segments of one label track (라벨 구간마다
        나누기): their labels (human_export.label_names); None otherwise."""
        lab = it.labels
        if lab is None or len(parts) < 2:
            return None
        tol = 0.5 / it.robot.fps
        for track in dict.fromkeys(s.track for s in lab.segments if s.track != units.TRACK):  # units: <name>_01...
            segs = human_export.track_parts(lab, track, it.robot.fps, it.robot.duration)
            if len(segs) == len(parts) and all(abs(a - s[0]) < tol and abs(b - s[1]) < tol
                                               for (a, b), s in zip(parts, segs)):
                return human_export.label_names([s[2] for s in segs])
        return None

    def _write_saved_as(self, it: Item, out: str, names, formats, labels: bool, trim=None, lab=None,
                        progress=None) -> dict:
        """Write the motion as 다른 이름으로 저장 does (any thread): trim / lab are its (cuts, splits) and labels as the
        dialog showed them (now when not given). formats: robot formats (dataset.FORMATS) and/or 사람 모션
        (export_dialogs.HUMAN_FORMAT: the person's own file cut the same way, retlens.human_export, beside the robot
        files under the same names, one <name>.json for both; progress(text) hears how it goes). 파일 위치 열기 opens the
        first file from now on, and that trim counts as saved (MotionScene.trim_unsaved)."""
        sc = self.scene
        cuts, splits = trim if trim is not None else sc._trim(it)
        lab = lab if trim is not None else it.labels
        os.makedirs(out, exist_ok=True)
        robot_formats = tuple(f for f in formats if f not in (export_dialogs.HUMAN_FORMAT, export_dialogs.PHYS_FORMAT))
        info = {"retarget": it.retarget or None, "kind": it.kind, "source_sha256": dataset.sha256(it.source),
                "saved_as": True}
        res = None
        if robot_formats:
            res = dataset.export_motion(
                it.robot, out, names[0], labels=lab if labels else None, removed=cuts,
                splits=splits, names=names, exact_name=True, formats=robot_formats, limits=sc.limits,
                source=it.source, fk=sc.fk, info=info)
        if export_dialogs.HUMAN_FORMAT in formats:
            fps = it.robot.fps  # the parts on the robot's frames, as the robot files have them (never rounded times)
            plan = dataset.pieces(it.robot.num_frames, fps, None, [], None, cuts, splits)
            parts = [(i0 / fps, i1 / fps) for i0, i1 in plan["ranges"]]
            hres = human_export.save_human(
                measured_human(it), out, names, parts, labels=lab if labels and not robot_formats else None,
                merge_json=bool(robot_formats), removed=cuts, splits=splits,
                avoid=[f for p in (res or {}).get("pieces", ()) for f in p["files"]],
                info={**info, **({"motion_file": os.path.abspath(it.source)} if it.info.get("solved_motion") else {})},
                progress=progress)
            if res is None:
                res = {"pieces": hres["pieces"], "dropped": [], "cut_s": 0.0, "short_s": 0.0, "by_kind": {}}
            else:
                by_name = {p["name"]: p for p in hres["pieces"]}
                for p in res["pieces"]:
                    p["files"] = p["files"] + by_name.get(p["name"], {}).get("files", [])
            res["human"] = hres
        if export_dialogs.PHYS_FORMAT in formats:
            if progress is not None:
                progress(f"물리 값: {it.label} MuJoCo 계산 ({sc.key_label(sc.balance)})")
            sim = sc.policy.result(it.robot, sc.balance, info={
                "label": it.label, "kind": it.kind, "source": it.source, **(it.retarget or {})})
            fps = it.robot.fps
            plan = dataset.pieces(it.robot.num_frames, fps, None, [], None, cuts, splits)
            parts = [(i0 / fps, i1 / fps) for i0, i1 in plan["ranges"]]
            alone = res is None
            pres = sim_export.save_parts(
                sim, out, names, parts, info={**info, "motion_source": os.path.abspath(it.source)},
                avoid=[f for p in (res or {}).get("pieces", ()) for f in p["files"]],
                labels=lab if labels and alone else None)
            if res is None:
                res = {"pieces": [{**p, "duration_s": round(p["end_s"] - p["start_s"], 4)} for p in pres],
                       "dropped": [], "cut_s": 0.0, "short_s": 0.0, "by_kind": {}}
            else:
                by_name = {p["name"]: p for p in pres}
                for p in res["pieces"]:
                    p["files"] = p["files"] + by_name.get(p["name"], {}).get("files", [])
            ticks = sum(p["ticks"] for p in pres)
            res["physics"] = {"pieces": pres, "result": sim, "controller": sc.balance,
                              "realistic_pct": round(sum(p["realistic_pct"] * p["ticks"] for p in pres) / max(ticks, 1), 1)}
        first = next((f for p in res["pieces"] for f in p["files"][:1]), None)
        it.info["saved_as"] = os.path.abspath(first or out)
        sc.trim_saved[it] = (tuple(cuts), tuple(splits))
        return res

    def trim_motion(self, it: Item, side: str, t: float, base=None) -> None:
        """A bar's start or end dragged on the timeline: that much time cut from that end (MotionScene.trim)."""
        if self.scene.trim(it, side, t, base):
            lo, hi = self.scene.kept_bounds(it)
            self.status(f"{it.label}: {'시작' if side == 'start' else '끝'} 트리밍 · 남는 {lo:.2f}–{hi:.2f}s "
                        + ("(PgDn: 기록하고 다음, Ctrl+Z로 되돌림)" if it is self.dataset.trim_item() else
                           "(다른 이름으로 저장할 때 빠짐, Ctrl+Z로 되돌림)"), 8000)
        self._refresh_label_actions()
        self.dataset.trim_show()

    def trim_here(self, side: str) -> None:
        """Q / W: the motion's start or end trimmed at the playhead (the 데이터셋 tab's 트리밍 motion while it is open,
        else the selected one)."""
        if self.dataset.trim_opening():
            self.status("트리밍: 다음 모션을 여는 중입니다. 열린 뒤에 다시 누르세요", 4000)
            return
        it = self.dataset.trim_item() or self.selected
        if it is None or it not in self.scene.items:
            self.status("트리밍: 모션을 먼저 고르세요", 4000)
            return
        self.trim_motion(it, side, self.scene.t - it.offset)

    def save_as_selected(self) -> None:
        """Ctrl+Alt+S: the selected motion, or the selected ones together (save_all_as) when several are."""
        many = self.selected_items()
        if len(many) > 1:
            self.save_all_as(many)
        elif self.selected is not None:
            self.save_motion_as(self.selected)

    def save_all_as(self, items=None) -> None:
        """모두 다른 이름으로 저장: every motion on the timeline (or these) as 다른 이름으로 저장 would (its cut time left
        out, one file per part), into one folder, in the background, each with its cuts, splits and labels as the
        dialog showed them; the status bar says how it went (no window), a window lists the ones that failed."""
        sc = self.scene
        chosen = items is not None
        items = [it for it in (items if chosen else sc.items) if it in sc.items and not sc.is_sim_result(it)]
        if not items:
            self.status("저장할 모션이 없습니다", 4000)
            return
        if getattr(self, "_saving_all", False):
            self.status("모두 다른 이름으로 저장하는 중입니다", 4000)
            return
        snap = {id(it): (sc._trim(it), it.labels) for it in items}  # what is written, as listed now
        names = export_dialogs.unique_names([self._save_as_name(it) for it in items])
        rows = [(it.label, n, len(sc.parts(it)), sum(b - a for a, b in sc.kept_spans(it)), it.robot.duration)
                for it, n in zip(items, names)]
        start = os.path.join(os.path.dirname(items[0].source), "retlens_export")
        title = f"선택한 모션 {len(items)}개 다른 이름으로 저장" if chosen else "모두 다른 이름으로 저장"
        while True:
            dlg = export_dialogs.SaveAllAsDialog(self, self.settings, rows, start, title=title)
            if dlg.exec() != QDialog.Accepted:
                return
            out, formats, labels = dlg.folder.path(), dlg.formats.value(), dlg.labels.isChecked()
            jobs = [(it, fs) for it, fs in zip(items, dlg.files()) if fs]
            why = [w for it, _fs in jobs for w in [self._human_save_problem(it, formats) or
                                                   self._phys_save_problem(it, formats)] if w]
            if why:
                QMessageBox.warning(self, title, "\n".join(why[:10]) + (f"\n… 외 {len(why) - 10}개" if len(why) > 10 else ""))
                continue
            files = [(it, p) for it, fs in jobs
                     for p in export_dialogs.save_as_files(out, fs, formats, labels and snap[id(it)][1] is not None)
                     + self._human_files(it, out, fs, formats, labels and snap[id(it)][1] is not None)
                     + self._phys_files(it, out, fs, formats, labels and snap[id(it)][1] is not None)]
            own = self._owner_of([p for _it, p in files])  # any open motion's, not only the one written
            if own is not None:
                QMessageBox.warning(self, "모두 다른 이름으로 저장", f"{own.label}의 원본 파일이나 라벨 파일을 덮어쓰게 "
                                    f"됩니다.\n\n{out}\n\n다른 이름이나 폴더를 고르세요.")
                continue
            there = [p for _it, p in files if os.path.exists(p)]
            if there and QMessageBox.question(
                    self, "모두 다른 이름으로 저장", f"이미 있는 파일 {len(there)}개를 덮어쓸까요?\n\n"
                    + "\n".join(os.path.basename(p) for p in there[:8])
                    + (f"\n외 {len(there) - 8}개" if len(there) > 8 else "")) != QMessageBox.Yes:
                continue
            break
        self._saving_all = True

        def work():
            done, failed, secs = 0, [], 0.0
            for k, (it, fs) in enumerate(jobs):
                self.bridge.gui.emit(lambda k=k, it=it: self.status(f"모두 다른 이름으로 저장 {k + 1}/{len(jobs)}: {it.label}"))
                try:
                    res = self._write_saved_as(it, out, fs, formats, labels, *snap[id(it)])
                    done += len(res["pieces"])
                    secs += sum(p["duration_s"] for p in res["pieces"])
                except Exception as e:
                    failed.append(f"{it.label}: {type(e).__name__}: {e}")

            def finish():
                self._saving_all = False
                skipped = len(items) - len(jobs)
                self.status(f"모두 다른 이름으로 저장: 모션 {len(jobs) - len(failed)}개 → {out} (파일 {done}개, {secs:.1f}초)"
                            + (f", 모두 잘라내 뺀 모션 {skipped}개" if skipped else "")
                            + (f", 못 쓴 모션 {len(failed)}개" if failed else "") + " · 우클릭 > 파일 위치 열기", 15000)
                if failed:
                    QMessageBox.warning(self, "모두 다른 이름으로 저장", "저장하지 못한 모션:\n\n" + "\n".join(failed[:10])
                                        + (f"\n… 외 {len(failed) - 10}개" if len(failed) > 10 else ""))
            self.bridge.gui.emit(finish)

        threading.Thread(target=work, daemon=True, name="save-all-as").start()

    def _refresh_label_actions(self) -> None:
        undo, redo = self.scene.undo_text()
        self.a_undo.setText(f"되돌리기: {undo}" if undo else "되돌리기")
        self.a_redo.setText(f"다시 실행: {redo}" if redo else "다시 실행")
        self.a_undo.setEnabled(undo is not None)
        self.a_redo.setEnabled(redo is not None)
        picked = self.label_selection() is not None
        for a in (self.a_rename, self.a_split, self.a_merge_prev, self.a_merge_next, self.a_start_here, self.a_end_here,
                  self.a_delete_seg):
            a.setEnabled(picked)
        self.a_cut_seg.setEnabled(picked or self._range() is not None)
        self.a_split_file.setEnabled(self.selected is not None)
        self.a_add_seg.setEnabled(self.selected is not None)
        lab = self.selected.labels if self.selected is not None else None
        self.a_save_labels.setEnabled(lab is not None and (bool(lab.segments) or lab.edited))

    def _confirm_discard_labels(self, items: list[Item], action: str, trims: bool = True) -> bool:
        """Unsaved label edits on these motions: save them (each to a CSV), let them go, or not do it at all. trims:
        cut time and split points not written by 다른 이름으로 저장 yet are asked about too (not when they can come
        back: closing a motion is undone with them)."""
        dirty = [it for it in items if self.scene.labels_dirty(it)]
        cut = [it for it in items if self.scene.trim_unsaved(it)] if trims else []
        if (not dirty and not cut) or not self.confirm_unsaved:
            return True
        cut_text = (f"\n\n{_names(cut)}의 잘라낸 시간·파일 나누기도 아직 다른 이름으로 저장하지 않아 함께 사라집니다 "
                    "(작업 세션에 저장하면 남습니다)." if cut else "")
        if not dirty:
            return QMessageBox.question(
                self, "저장하지 않은 시간 잘라내기", f"{_names(cut)}의 잘라낸 시간·파일 나누기를 아직 다른 이름으로 저장하지 "
                f"않았습니다. {action} 사라집니다(작업 세션에 저장하면 남습니다).\n\n계속할까요?") == QMessageBox.Yes
        names = _names(dirty)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("저장하지 않은 라벨 편집")
        box.setText(f"{names}의 라벨을 고친 내용이 아직 저장되지 않았습니다. {action} 고친 내용이 사라집니다.{cut_text}")
        save = box.addButton("저장...", QMessageBox.AcceptRole)
        drop = box.addButton("저장하지 않음", QMessageBox.DestructiveRole)
        box.addButton("취소", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return all(self.save_labels_dialog(it) for it in dirty)
        return box.clickedButton() is drop

    def motion_menu(self, m: QMenu, it: Item) -> None:
        """A motion's right-click menu (계층, 타임라인)."""
        m.addAction("동영상 저장", lambda: self.save_video(it))
        if self.scene.video_file(it):
            m.addAction("저장된 동영상 열기", lambda: self.open_path(self.scene.video_file(it)))
        saved = it.info.get("saved_as")
        if saved and os.path.exists(saved):  # 다른 이름으로 저장한 곳 first, then the original
            m.addAction("파일 위치 열기 (다른 이름으로 저장한 곳)", lambda: self.show_in_folder(saved))
            m.addAction("원본 파일 위치 열기", lambda: self.show_in_folder(it.source))
        else:
            m.addAction("파일 위치 열기", lambda: self.show_in_folder(it.source))
        m.addAction("로봇 모션 내보내기...", lambda: self.export_motion(it))
        sel = self.selected_items()
        if it in sel and len(sel) > 1:
            m.addAction(f"선택한 모션 {len(sel)}개 다른 이름으로 저장...", lambda: self.save_all_as(sel))
        else:
            m.addAction("다른 이름으로 저장...", lambda: self.save_motion_as(it))
        if len(self.scene.items) > 1:
            m.addAction(self.a_save_all_as)
        n = len(self.scene.cut_spans(it)) + len(self.scene.split_points(it))
        self.cut_menu(m.addMenu(f"시간 잘라내기·나누기 ({n}곳)" if n else "시간 잘라내기·나누기"), it)
        m.addSeparator()
        self.add_label_actions(m.addMenu("라벨"), it)
        m.addSeparator()
        m.addAction("겹쳐 비교: 기준(A)으로", lambda: self.start_compare(ref=it))
        m.addAction("겹쳐 비교: 대상(B)으로", lambda: self.start_compare(item=it))
        m.addSeparator()
        many = self.selected_items()
        if it in many and len(many) > 1:
            m.addAction(f"선택한 모션 {len(many)}개 제거", lambda: self.remove_items(many))
        else:
            m.addAction("제거", lambda: self.remove(it))

    def export_motion(self, it: Item) -> None:
        """로봇 모션 내보내기 (retlens.dataset.export_motion): this motion's robot motion, or a range of it, with problems
        cut out, its labels (as in the window) and a .json each."""
        sc = self.scene
        sel = self.label_selection()
        seg = sel[2] if sel is not None and sel[0] is it else None
        shown = sc.shown(it)
        falls = [t for t, _c in sc.falls(it) if t <= it.robot.duration] if shown is not it else None
        stem = os.path.splitext(os.path.basename(it.source))[0]
        picked = None if seg is None else (f"{seg.track}: {seg.label}" if seg.track else seg.label, seg.start, seg.end)
        while True:  # a folder where it would write over the motion's own files: said, and the dialog again
            dlg = export_dialogs.MotionExportDialog(
                self, self.settings, it.label, it.robot.duration, picked, None if falls is None else len(falls),
                os.path.join(os.path.dirname(it.source), "retlens_export"))  # not beside the source: never over it
            if dlg.exec() != QDialog.Accepted:
                return
            out = dlg.folder.path()
            why = self._export_overwrites(it, out, stem, dlg)
            if why is None:
                return
            if why:
                QMessageBox.warning(self, "로봇 모션 내보내기", why)
                continue
            break
        if not export_dialogs.confirm_folder(self, out, "로봇 모션 내보내기"):
            return
        try:
            res = dataset.export_motion(
                it.robot, out, stem, labels=it.labels if dlg.labels.isChecked() else None, cut=dlg.cut.value(),
                qc_bad=dataset.qc_bad_spans(it.robot, sc.limits), problems=it.metrics.get("_problems") or {},
                falls=falls or [], range_s=dlg.range_s(), formats=dlg.formats.value(), limits=sc.limits,
                info={"retarget": it.retarget or None, "kind": it.kind, "source_sha256": dataset.sha256(it.source)},
                source=it.source, fk=sc.fk)  # fk: each piece's QC with the balance check, as the window shows
        except Exception as e:
            QMessageBox.warning(self, "로봇 모션 내보내기", f"{type(e).__name__}: {e}")
            return
        n = len(res["pieces"])
        secs = sum(p["duration_s"] for p in res["pieces"])
        text = f"파일 {n}개 · {secs:.1f}초"
        if res["cut_s"] or res["short_s"]:
            text += f"\n잘라 낸 {res['cut_s']:.1f}초, 짧아서 버린 {res['short_s']:.1f}초"
        if res["pieces"]:
            text += "\n\n" + "\n".join(os.path.basename(p["files"][0]) for p in res["pieces"][:12])
            text += f"\n외 {n - 12}개" if n > 12 else ""
        self.status(f"로봇 모션 내보내기: {it.label} → {out} ({n}개)", 8000)
        export_dialogs.report(self, "로봇 모션 내보내기", f"{out}\n\n{text}", out, self.open_path)

    def _export_overwrites(self, it: Item, out: str, stem: str, dlg) -> str | None:
        """Before 로봇 모션 내보내기 writes the whole motion into out as <stem>.<format>, <stem>.json and
        <stem>.labels.csv: '' when it may; why not when one of them is the motion's own file (the source, a C3D's
        solved motion) or a label file its labels must not go over; None when the user would not overwrite a label
        file that would lose something (asked as 라벨 CSV로 저장 asks). A part of the motion has a name of its own."""
        r, fps = dlg.range_s(), it.robot.fps
        if r is not None and (r[0] > 1.0 / fps or r[1] < it.robot.duration - 1.0 / fps):
            return ""  # <stem>_<start>-<end>s
        solved = it.info.get("solved_motion")
        # one file however spelled (8.3 short names too)
        key = lambda p: os.path.normcase(os.path.realpath(p))  # noqa: E731
        own = {key(p) for p in (it.source, solved) if p}
        base = os.path.join(out, stem)
        if any(key(p) in own for p in [f"{base}.{f}" for f in dlg.formats.value()] + [base + ".json"]):
            return f"원본 파일을 덮어쓰게 됩니다:\n{it.source}\n\n다른 폴더를 고르세요."
        lab, path = it.labels, base + ".labels.csv"
        if not dlg.labels.isChecked() or lab is None or not lab.segments or not os.path.exists(path):
            return ""
        why = motion_labels.overwrite_problem(path, it.source, [solved] if solved else ())
        if why:
            return f"라벨을 이 파일에 쓰지 않습니다:\n{path}\n\n{why}\n\n다른 폴더를 고르거나 '라벨 함께'를 끄세요."
        losses = motion_labels.overwrite_losses(path, lab)
        loaded = bool(lab.path) and not lab.auto and key(path) == key(lab.path)
        if not losses and not loaded:  # an earlier export's labels: replaced like its other files
            return ""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("라벨 덮어쓰기")
        box.setText(("이 모션이 불러온 라벨 파일입니다" if loaded else "이미 있는 라벨 파일입니다") + f":\n{path}\n\n"
                    "내보내는 라벨로 덮어쓸까요? 원래 내용은 되돌릴 수 없습니다."
                    + ("\n\n덮어쓰면 잃는 것:\n" + "\n".join(f"· {x}" for x in losses) if losses else ""))
        yes = box.addButton("덮어쓰기", QMessageBox.AcceptRole)
        box.addButton("취소", QMessageBox.RejectRole)
        box.exec()
        return "" if box.clickedButton() is yes else None

    # ---------------------------------------------------------------- labels (retlens.motion_labels)
    def add_label_actions(self, m: QMenu, it: Item) -> None:
        """라벨 entries of a motion (the right-click menu's 라벨, the inspector's ⋯)."""
        sc, lab = self.scene, it.labels
        m.addAction("라벨 불러오기...", lambda: self.load_labels_dialog(it))
        if lab is not None and lab.path:
            m.addAction("라벨 다시 읽기", lambda: self.reload_labels(it))
            m.addAction("규칙 파일 열기" if lab.auto else "라벨 파일 열기", lambda: self.open_path(lab.path))
        else:  # its own label file may have been put next to it since
            m.addAction("라벨 파일 다시 찾기", lambda: self.reload_labels(it))
        if lab is not None:
            m.addAction("라벨 빼기", lambda: sc.set_labels(it, None))
        if sc.has_skeleton(it):
            m.addAction("자동 라벨 붙이기", lambda: self.auto_label(it))
        if len(sc.items) > 1:
            m.addAction("열린 모션 모두 자동 라벨", self.auto_label_all)
        m.addAction("자동 라벨 규칙 파일 고르기...", lambda: self.pick_label_rules(it if sc.has_skeleton(it) else None))
        m.addSeparator()
        m.addAction("새 라벨 트랙...", lambda: self.label_new_track(it))
        if lab is not None and (lab.segments or lab.edited):
            m.addAction("라벨 CSV로 저장...", lambda: self.save_labels_dialog(it))

    def reload_labels(self, it: Item) -> None:
        """다시 읽기: the label file, or the automatic labels made again (a failure is said, labels kept)."""
        lab = it.labels
        if lab is not None and lab.auto:  # made again off the GUI thread
            self.auto_label(it, lab.path or None)
            return
        self._show_labels_result(it, self.scene.reload_labels(it))

    def pick_label_rules(self, it: Item | None = None) -> str:
        """Pick the 자동 라벨 rule file (kept in the settings); labels `it` with it when given. The
        dialog starts at the current file, else the user's documents: a project's rules belong
        outside this repository (configs/ holds only the example)."""
        cur = autolabel.rules_file()
        start = cur if cur and not autolabel.is_default(cur) else app_paths.documents_dir()
        path, _ = QFileDialog.getOpenFileName(self, f"자동 라벨 규칙 파일 (예시: {os.path.normpath(autolabel.EXAMPLE)})",
                                              start, "규칙 파일 (*.yaml *.yml *.json);;모든 파일 (*)")
        if not path:
            return ""
        s = settings.load(reload=True)
        s.label_rules = os.path.normpath(path)
        settings.save(s)
        self.status(f"자동 라벨 규칙: {s.label_rules}", 8000)
        if it is not None:
            self.auto_label(it, s.label_rules)
        return s.label_rules

    def auto_label(self, it: Item, rules: str | None = None) -> None:
        """Label the motion by the rule file (picked first when none is set or it is gone)."""
        rules = rules or autolabel.rules_file()
        if not rules or not os.path.isfile(rules):
            if rules:
                QMessageBox.warning(self, "자동 라벨", f"규칙 파일이 없습니다:\n{rules}\n\n다른 파일을 고르세요.")
            self.pick_label_rules(it)  # labels it once a file is picked
            return
        self._label_off_gui([it], rules)

    def auto_label_all(self) -> None:
        rules = autolabel.rules_file()
        if not rules or not os.path.isfile(rules):
            rules = self.pick_label_rules()
            if not rules:
                return
        try:  # a broken rule file: said once, and no motion's labels change
            autolabel.check_rules(rules)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "자동 라벨", f"규칙 파일을 쓸 수 없습니다. 라벨은 그대로입니다.\n\n{rules}\n{e}")
            return
        human = [it for it in self.scene.items if self.scene.has_skeleton(it)]  # robot motions keep their labels
        if human:
            self._label_off_gui(human, rules, skipped=len(self.scene.items) - len(human))

    def _label_off_gui(self, items: list[Item], rules: str, skipped: int | None = None) -> None:
        """Make the motions' automatic labels in a worker (an AMASS take or a C3D's solved take takes a
        second or more to load) and put each on its motion on the GUI thread (_on_labelled), unless it
        was removed or labelled again meanwhile. skipped: 모두 자동 라벨, said at the end with the
        robot motions it left as they were; None: one motion, said as any labels are."""
        job = {"items": items, "done": [], "skipped": skipped, "base": {it: it.labels for it in items}}
        for it in items:
            self._label_jobs[it] = job  # a later request for the motion wins over this one
        self.status(f"자동 라벨 계산 중: {items[0].label}" + (f" 외 {len(items) - 1}개" if len(items) > 1 else ""))

        def work():
            for it in items:
                self.bridge.labelled.emit((job, it, self.scene.make_auto_labels(it, rules)))

        threading.Thread(target=work, daemon=True, name="auto-label").start()

    def _on_labelled(self, payload) -> None:
        job, it, lab = payload
        job["done"].append((it, lab))
        if self._label_jobs.get(it) is job:
            del self._label_jobs[it]
            if self.scene.labels_dirty(it) and it.labels is not job["base"].get(it):  # edited meanwhile: kept
                self.status(f"{it.label}: 자동 라벨을 계산하는 동안 라벨을 고쳐, 계산 결과는 붙이지 않았습니다", 8000)
            elif any(x is it for x in self.scene.items):
                self.scene.put_auto_labels(it, lab)
                if job["skipped"] is None:
                    self._show_labels_result(it, lab)
        if job["skipped"] is None or len(job["done"]) < len(job["items"]):
            return
        bad = [f"{x.label}: {lb.error}" for x, lb in job["done"] if lb.error]
        n, skipped = len(job["done"]) - len(bad), job["skipped"]
        self.status(f"자동 라벨: 모션 {n}개" + (f", 붙이지 못한 모션 {len(bad)}개" if bad else "")
                    + (f", 사람 골격이 없는 로봇 모션 {skipped}개는 그대로" if skipped else ""), 10000)
        if bad:
            QMessageBox.warning(self, "자동 라벨", "자동 라벨을 붙이지 못한 모션은 라벨이 그대로입니다.\n\n" + "\n".join(bad[:10])
                                + (f"\n… 외 {len(bad) - 10}개" if len(bad) > 10 else ""))

    def save_labels_dialog(self, it: Item) -> bool:
        """Save the motion's labels to a CSV (next to it as <name>.labels.csv: opened with it next time). Never
        over a table of several motions or another kind of file; over the file they came from only when the user
        says so. True when saved."""
        base = it.labels
        if base is None:
            self.status(f"{it.label}: 저장할 라벨이 없습니다", 4000)
            return False
        stem = os.path.splitext(os.path.basename(it.source))[0]
        start = os.path.join(os.path.dirname(it.source), f"{stem}.labels.csv")
        path, _ = QFileDialog.getSaveFileName(self, f"라벨 저장 - {it.label}", start, "라벨 CSV (*.csv)",
                                              options=QFileDialog.DontConfirmOverwrite)
        if not path:
            return False
        if not path.lower().endswith(".csv"):
            path += ".csv"
        solved = it.info.get("solved_motion")
        why = motion_labels.overwrite_problem(path, it.source, [solved] if solved else ())
        if why:
            QMessageBox.warning(self, "라벨 저장", f"이 파일에는 저장하지 않습니다:\n{path}\n\n{why}\n\n다른 이름을 고르세요.")
            return False
        if os.path.exists(path):
            loaded = bool(base.path) and not base.auto and not base.error and _path_key(path) == _path_key(base.path)
            losses = motion_labels.overwrite_losses(path, base)
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("라벨 덮어쓰기")
            box.setText(("이 모션이 불러온 라벨 파일입니다" if loaded else "이미 있는 파일입니다") + f":\n{path}\n\n"
                        "지금 라벨로 덮어쓸까요? 원래 내용은 되돌릴 수 없습니다 (Ctrl+Z는 창 안의 라벨만 되돌립니다)."
                        + ("\n\n덮어쓰면 잃는 것:\n" + "\n".join(f"· {x}" for x in losses) if losses else ""))
            yes = box.addButton("덮어쓰기", QMessageBox.AcceptRole)
            box.addButton("취소", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is not yes:
                return False
        try:
            motion_labels.save_csv(base, path)
        except OSError as e:
            QMessageBox.warning(self, "라벨 저장", f"저장하지 못했습니다 (엑셀 등에서 열려 있으면 닫고 다시 하세요):\n{e}")
            return False
        self.scene.labels_saved(it, base, path)
        first = next((p for p in motion_labels.candidates(it.source, [solved] if solved else ())
                      if os.path.isfile(p) and os.path.basename(p).lower() not in motion_labels.FOLDER_TABLES), None)
        note = (f" · 다음에 열 때는 {os.path.basename(first)}이(가) 먼저 붙습니다"
                if first is not None and _path_key(first) != _path_key(path) else "")
        self.status(f"라벨 저장: {path}{note}", 12000)
        return True

    def load_labels_dialog(self, it: Item) -> None:
        lab = it.labels
        start = os.path.dirname(lab.path if lab is not None and lab.path and not lab.auto else it.source)
        path, _ = QFileDialog.getOpenFileName(self, f"라벨 파일 - {it.label}", start,
                                              "라벨 파일 (*.csv *.json);;모든 파일 (*)")
        if path:
            self._show_labels_result(it, self.scene.set_labels(it, path))

    def attach_label_files(self, files: list[str]) -> None:
        """Dropped label files: each onto the open motion it is named after (02_01.labels.csv ->
        02_01; of several, the one in the label file's folder, else the selected one, else the
        first), else onto the selected motion."""
        for f in files:
            by_source = {_path_key(x.source): x for x in self.scene.items}
            motion = _motion_for_label(f, [x.source for x in self.scene.items],
                                       self.selected.source if self.selected is not None else None)
            it = by_source[_path_key(motion)] if motion is not None else self.selected
            if it is None:
                self.status(f"라벨을 붙일 모션이 없습니다: {os.path.basename(f)} (모션을 먼저 열거나 고르세요)", 10000)
                continue
            self._show_labels_result(it, self.scene.set_labels(it, f))

    def _show_labels_result(self, it: Item, lab) -> None:
        self.select(it)
        if lab is not None and lab.auto and lab.error:
            QMessageBox.warning(self, "자동 라벨", f"{it.label}에 자동 라벨을 붙이지 못했습니다. 라벨은 그대로입니다.\n\n"
                                                f"{lab.error}\n\n규칙 파일 형식은 사용 설명서의 '자동 라벨'에 있습니다.")
        elif lab is not None and lab.error:
            QMessageBox.warning(self, "라벨", f"{os.path.basename(lab.path)}을(를) {it.label}에 붙이지 못했습니다.\n\n"
                                            f"{lab.error}\n\n열 이름과 형식은 사용 설명서의 '구간 라벨'에 있습니다.")
        elif lab is not None and lab.auto:
            self.status(f"자동 라벨: {it.label}에 구간 {len(lab.segments)}개 ({lab.auto})", 8000)
        elif lab is not None:
            self.status(f"라벨: {it.label}에 구간 {len(lab.segments)}개 ({os.path.basename(lab.path)})", 8000)

    @staticmethod
    def _run_on_gui(fn) -> None:
        fn()

    # ---------------------------------------------------------------- 이 모션의 보정 (B1)
    def retarget_item(self, item: Item, foot_flat: bool, swing_clearance_cm: float, self_collision: bool,
                      optimize: bool = False) -> None:
        """다시 리타게팅 with these corrections in the background; the new motion takes the old one's place."""
        if item.handles.get("ui_busy"):
            return
        item.handles["ui_busy"] = True
        was_ref = self.analysis.ref_item() is item  # the 분석 tab's 기준 follows it to the new motion
        self.status(f"{item.label}: 다시 리타게팅 중 ({retarget_text(foot_flat, swing_clearance_cm, self_collision, optimize)}"
                    "; 처음 쓰는 보정이면 수십 초)")

        def work():
            try:
                new = self.scene.retarget_again(item, foot_flat, swing_clearance_cm, self_collision, optimize)
                done = lambda: (self.select(new), self._analysis_ref_follows(new, was_ref),  # noqa: E731
                                self.status(f"{new.label}: 다시 리타게팅함 · 점수 {_score(item)} → {_score(new)}", 10000))
            except Exception as e:
                item.handles.pop("ui_busy", None)
                done = lambda e=e: self.status(f"{item.label}: 다시 리타게팅하지 못함 ({type(e).__name__}: {e})", 10000)  # noqa: E731
            self.bridge.gui.emit(done)

        threading.Thread(target=work, daemon=True, name="retarget-again").start()

    def recommend_retarget(self, item: Item) -> None:
        """추천 보정 찾기: the 비교 tab's 보정 효과 page with this motion, measuring (every combination of corrections, the
        motion change, physics) and picking the one to use; its result and 다시 리타게팅 are there."""
        p = self.correction_panel
        if not p.choose(item):
            self.status(f"{item.label}: 리타게팅한 사람 모션이 아니라 추천 보정을 찾을 수 없습니다", 8000)
            return
        dock = self.docks["compare"]
        dock.show()
        dock.raise_()
        self.compare_tabs.setCurrentWidget(p)
        p.run([item])

    def fit_bottom(self, dock: QDockWidget, inner: QWidget, want: int, keep: float = 0.45) -> None:
        """A bottom tab made tall enough for `inner` to be `want` high, as far as the 3D view keeps `keep` of the
        window's height, and never below what the tab needs. A dock moved to another side or floating is left as it
        is."""
        if not dock.isVisible() or dock.isFloating() or self.dockWidgetArea(dock) != Qt.BottomDockWidgetArea:
            return
        room = self.centralWidget().height() - int(self.height() * keep)  # what the 3D view can give
        new = max(dock.minimumSizeHint().height(), min(want + dock.height() - inner.height(), dock.height() + room))
        if abs(new - dock.height()) < 4:
            return
        tl = self.docks["timeline"]
        if tl is not dock and tl.isVisible() and not tl.isFloating() and \
                self.dockWidgetArea(tl) == Qt.BottomDockWidgetArea:  # the timeline keeps its height
            self.resizeDocks([tl, dock], [tl.height(), new], Qt.Vertical)
        else:
            self.resizeDocks([dock], [new], Qt.Vertical)

    def _analysis_ref_follows(self, new: Item, was_ref: bool) -> None:
        """다시 리타게팅 put new in the old motion's place: the 분석 tab's 기준 too, when it was the old one."""
        i = self.analysis.ref.findData(id(new))
        if was_ref and i >= 0 and self.analysis.ref.currentIndex() != i:
            self.analysis.ref.setCurrentIndex(i)

    def goto_problem(self, direction: int) -> None:
        """다음 / 이전 문제로: the selected motion's problems, or every visible motion's when none is selected."""
        stop = self.scene.next_problem(direction, self.selected)
        if stop is None:
            self.status(f"{'다음' if direction > 0 else '이전'} 문제가 없습니다"
                        + (f" ({self.selected.label})" if self.selected is not None else ""), 4000)
        else:
            t, kind, it = stop
            self.status(f"{it.label}: {PROBLEM_NAMES.get(kind, kind)} {t - it.offset:.2f}s", 6000)

    def add_paths(self, paths: list[str]) -> None:
        """Load motion files in the background (retargeting can take tens of seconds), one after another (열기 n/m in
        the status bar; 작업 취소 leaves the ones not started). A take's prop FBX is drawn with its person's motion,
        not opened as one (_without_props)."""
        paths, notes = self._without_props([p for p in paths if p])
        if not paths:
            if notes:
                self.status(notes, 10000)
            return
        self._loading += len(paths)
        self._load_total += len(paths)
        cancel = self._load_cancel
        self.status(f"불러오는 중: {', '.join(os.path.basename(p) for p in paths)} (처음 리타게팅하는 사람 모션이면 수십 초)"
                    + (f" · {notes}" if notes else ""))
        self._refresh_status()

        def work():
            for p in paths:
                if cancel.is_set():  # 작업 취소: not opened, and nothing to say about it but the count
                    self.bridge.added.emit((p, None))
                    continue
                try:
                    if not os.path.exists(p):
                        raise FileNotFoundError(2, "No such file or directory", p)
                    self.bridge.added.emit((p, self.scene.add(p)))
                except Exception as e:
                    import traceback

                    traceback.print_exc()  # the whole story goes to the console / log file
                    self.bridge.added.emit((p, _open_error(p, e)))

        threading.Thread(target=work, daemon=True, name="add-motion").start()

    def _without_props(self, paths: list[str]) -> tuple[list[str], str]:
        """(the paths without a take's prop FBX files (retlens.props), what was left out and why): a prop file opened
        with its person's FBX is drawn with that motion; one opened alone has no person to retarget, which is said
        here instead of after a Blender run. A copy the person does not use (another file of the same name is drawn)
        is left out with that reason. A prop file not named as one is opened (and says so) as before."""
        from .. import props

        fbx = [p for p in paths if p.lower().endswith(".fbx")]
        if not fbx:
            return paths, ""
        try:
            is_prop = {p: props.is_prop_file(p) for p in fbx}
            used, copies = set(), {}  # drawn with a person; {not-used copy: why (같은 이름의 <folder> 파일을 씀)}
            for p in fbx:
                if not is_prop[p]:
                    files, skipped = props.find_props(p)
                    used |= {_path_key(f) for f in files}
                    for s in skipped:
                        copies.setdefault(_path_key(s["file"]), s["skipped"])
        except Exception as e:  # noqa: BLE001  a folder that cannot be read: opened as given
            self.scene.log(f"prop files not checked: {type(e).__name__}: {e}")
            return paths, ""
        with_person = [p for p in fbx if _path_key(p) in used]  # another person may use a copy one person skips
        unused = [p for p in fbx if _path_key(p) not in used and _path_key(p) in copies]
        alone = [p for p in fbx if is_prop[p] and _path_key(p) not in used and _path_key(p) not in copies]
        if not with_person and not unused and not alone:
            return paths, ""
        names = lambda ps: ", ".join(os.path.basename(p) for p in ps)  # noqa: E731
        where = ", ".join(os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p)) for p in unused)
        why = "; ".join(dict.fromkeys(copies[_path_key(p)] for p in unused))  # 같은 이름의 <folder> 파일을 씀
        notes = ([f"물체 파일 {names(with_person)}은(는) 같은 촬영의 사람 모션과 함께 그립니다"] if with_person else []) + \
                ([f"물체 파일 {where}은(는) 그리지 않습니다 (같은 촬영의 사람 모션은 {why})"] if unused else []) + \
                ([f"{names(alone)}은(는) 물체만 든 FBX라 따로 열지 않습니다. 같은 촬영의 사람 모션 FBX를 열면 함께 그립니다"]
                 if alone else [])
        left = {_path_key(p) for p in with_person + unused + alone}
        for k in left:
            self._pending_labels.pop(k, None)  # a label file dropped for it goes nowhere
        for n in notes:
            self.scene.log(n)
        return [p for p in paths if _path_key(p) not in left], " · ".join(notes)

    _drop_note = ""  # files dropped with motions that were not opened: said again once the motions have opened

    def _on_added(self, result) -> None:
        """add_paths' (file, its Item or why it did not open; None: 작업 취소 came first), or an Item the API opened
        (not one of the files counted in 열기 n/m)."""
        if isinstance(result, tuple):
            self._loading = max(0, self._loading - 1)
            self._load_done += 1
            path, result = result
        if isinstance(result, Item):
            note = getattr(self, "_drop_note", "")
            self.status(f"추가됨: {result.label}" + (f" · {note}" if note else ""), 10000 if note else 5000)
            self.select(result)
            pending = self._pending_labels.pop(_path_key(result.source), None)
            if pending:  # dropped together with this very file
                f = _pick_label_file(pending, result.source)
                self._show_labels_result(result, self.scene.set_labels(result, f))
                if len(pending) > 1:  # a motion shows one label file
                    self.status(f"라벨 파일 {len(pending)}개를 함께 놓아 {os.path.basename(f)}만 {result.label}에 붙였습니다", 10000)
            if len(self.scene.items) == 1 or self._loading == 0:
                self.scene.fit_camera()
            hook = self._open_hooks.pop(_path_key(result.source), None)
            if hook is not None:  # 트리밍 opened it
                hook(result)
            why = None
        else:
            why = result  # why the file did not open; None: 작업 취소 came first
            self._pending_labels.pop(_path_key(path), None)  # its label file goes nowhere else
            hook = self._open_hooks.pop(_path_key(path), None)
            if hook is not None:  # told it did not open
                hook(None)
            if why is None:
                self._load_cancelled += 1
        if self._loading == 0:  # the last file of what was opening
            self._drop_note = ""
            if self._load_cancelled:
                self.status(f"모션 열기를 멈췄습니다 (열지 않은 파일 {self._load_cancelled}개)", 8000)
            self._load_done = self._load_total = self._load_cancelled = 0
        self._refresh_status()
        if why is not None:
            self.status(f"열지 못함: {why}", 10000)
            self.scene.log(f"failed to open: {why}")  # into the console panel and the log file
            text = str(why)
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("모션을 열지 못했습니다")
            box.setText(text)
            go = None
            # a missing tool / model: say where to set it (a missing Blender says 환경 설정; a bad FBX says Blender).
            # Markers of a missing model only: a format message names 'AMASS SMPL-X npz' too. The text after
            # '<file>: ', so a file's own name (walk_smplx.npz) does not count
            why_text = text.split(": ", 1)[-1]
            if any(k in why_text for k in ("SMPL_MODEL_DIR", "SMPLX_", "SMPL-X 모델", "smplx", "GMR",
                                           "general_motion_retargeting", "환경 설정")):
                go = box.addButton("환경 설정 열기", QMessageBox.AcceptRole)
            box.addButton("닫기", QMessageBox.RejectRole)
            box.exec()
            if go is not None and box.clickedButton() is go:
                self.open_settings()

    def open_dialog(self) -> None:
        pats = " ".join(f"*{e}" for e in MOTION_EXT)
        start = self.settings.value(layout_key("dialog/dir"), "") or next(
            (d for d in app_paths.library_roots() if os.path.isdir(d)), app_paths.documents_dir())
        paths, _ = QFileDialog.getOpenFileNames(self, "모션 파일 열기", start,
                                                f"모션 파일 ({pats});;모든 파일 (*)")
        if paths:
            self.settings.setValue(layout_key("dialog/dir"), os.path.dirname(paths[0]))
            self.add_paths(paths)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasFormat("application/x-qabstractitemmodeldatalist"):
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            files = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile()]
            sessions = [f for f in files if work.is_session_file(f)]
            if sessions:  # a work session: that, alone; after the drop (its questions would hold up Explorer)
                if len(files) > 1:
                    self.status("작업 세션 파일과 함께 놓은 다른 파일은 열지 않았습니다", 8000)
                QTimer.singleShot(0, lambda p=sessions[0]: self.open_session(p))
                return
            folders = [f for f in files if os.path.isdir(f)]
            labels = [f for f in files if f not in folders and motion_labels.is_label_file(f)]  # before motions: a .csv
            paths = [f for f in files if f not in folders and f not in labels and f.lower().endswith(MOTION_EXT)]
            other = [f for f in files if f not in folders and f not in labels and f not in paths]
            notes = []
            if folders:  # a capture folder: to the 데이터셋 tab (opening every motion in it would take long)
                self.dataset.add_folders(folders)
                self.docks["dataset"].show()
                self.docks["dataset"].raise_()
                notes.append(f"폴더를 데이터셋 탭에 더했습니다: {', '.join(os.path.basename(f) or f for f in folders)} "
                             "(시작을 누르면 폴더의 모션을 처리)")
            if other:
                notes.append(f"열 수 없는 파일: {', '.join(os.path.basename(f) for f in other)} (모션·라벨 파일이 아님)")
            alone, opened = [], [x.source for x in self.scene.items]
            for f in labels:  # dropped with its motion: attached to that file once it has loaded (_on_added)
                motion = _motion_for_label(f, paths)
                if motion is None and len(paths) == 1 and _motion_for_label(f, opened) is None:
                    motion = paths[0]  # named after no motion, dropped with one: for that one
                if motion is not None:
                    self._pending_labels.setdefault(_path_key(motion), []).append(f)
                else:
                    alone.append(f)
            self.attach_label_files(alone)
        else:  # rows dragged from the project panel
            paths = [self.project.files.item(i.row(), 0).data(Qt.UserRole) for i in self.project.files.selectedIndexes()
                     if i.column() == 0]
            notes = []
        # what the drop left out stays said when the motions have opened (추가됨 replaced it a moment later)
        self._drop_note = " · ".join(notes) if notes and paths else ""
        self.add_paths(paths)
        if notes:  # after add_paths' 불러오는 중 (the status bar's 열기 n/m still shows the files opening)
            self.status(" · ".join(notes), 10000)

    # ---------------------------------------------------------------- physics / video
    def accept_isaac_eula(self) -> None:
        """The user accepted NVIDIA's license (here or in the setup assistant's Isaac install)."""
        self._eula = True
        self.settings.setValue("isaac/eula_accepted", True)
        self.scene.runner.accept_eula = True

    def _ensure_eula(self) -> bool:
        """Isaac Sim runs only after the user accepted NVIDIA's license (asked once)."""
        if self._eula:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Isaac Sim 라이선스 동의")
        box.setIcon(QMessageBox.Question)
        box.setTextFormat(Qt.RichText)
        box.setText("'보조 힘 (Isaac)' 물리 계산과 Isaac 녹화(개발용)는 PC에 설치된 NVIDIA Isaac Sim을 실행합니다.<br>"
                    f"계속하려면 <a href='{EULA_URL}'>NVIDIA Omniverse License Agreement</a>에 동의해야 합니다.<br><br>"
                    "동의하십니까? (한 번 동의하면 다시 묻지 않습니다)")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.button(QMessageBox.Yes).setText("동의")
        box.button(QMessageBox.No).setText("취소")
        if box.exec() != QMessageBox.Yes:
            return False
        self.accept_isaac_eula()
        return True

    def set_physics(self, on: bool) -> None:
        if on and not self._balance_ready(self.scene.balance):
            self.a_physics.blockSignals(True)
            self.a_physics.setChecked(False)
            self.a_physics.blockSignals(False)
            return
        self.scene.set_physics(on, "editor")

    def set_balance(self, mode: str) -> None:
        """균형 제어 from the menu or the toolbar; turns physics mode on when it is off."""
        sc = self.scene
        if (mode != sc.balance or not sc.physics_on) and self._balance_ready(mode):
            sc.set_balance(mode)
            if not sc.physics_on:
                sc.set_physics(True, "균형 제어")
        self._refresh_status()  # the menu and the box show the scene's mode (also when refused)

    def set_retarget(self, **kw) -> None:
        """리타게팅 menu: the scene's settings for the human motions opened next."""
        r = self.scene.set_retarget(**kw)
        self.dataset._show_totals()  # its table was made with the corrections before: said there
        text = retarget_text(*retarget_values(r))
        self.status(f"리타게팅 보정: {'끔' if text == '보정 없음' else text}. {RETARGET_NOTE}", 10000)

    def _sync_retarget(self) -> None:
        """The 리타게팅 menu shows the scene's settings (the API can change them too)."""
        o = self.scene.opts
        if o.swing_clearance_cm > 0 and o.swing_clearance_cm != self._swing_cm:
            self._swing_cm = o.swing_clearance_cm
            self.a_swing.setText(f"스윙 발 보정 ({self._swing_cm:g} cm)")
        for a, on in ((self.a_foot_flat, o.foot_flat), (self.a_swing, o.swing_clearance_cm > 0),
                      (self.a_self_collision, o.self_collision), (self.a_optimize, o.optimize)):
            if a.isChecked() != on:
                a.blockSignals(True)
                a.setChecked(on)
                a.blockSignals(False)

    def _refresh_balance_entries(self) -> None:
        """Labels and tips of the 균형 제어 menu: '(설치 필요)' on a mode that cannot run yet. Isaac (and the Isaac
        recording) only with 환경 설정 > 개발용 on."""
        dev = settings.load().dev_isaac
        self.a_balance["isaac"].setVisible(dev)
        self.a_video_isaac.setVisible(dev)
        for key, label in BALANCE.items():
            why = self.scene.balance_problem(key)
            tip = f"아직 쓸 수 없음: {why}" if why else BALANCE_TIPS[key]
            a = self.a_balance[key]
            a.setText(label + (" (설치 필요)" if why else ""))
            a.setToolTip(tip)
            a.setStatusTip(tip)

    def _balance_ready(self, mode: str) -> bool:
        """What the mode needs is there (Isaac: installed and its EULA accepted; MuJoCo: the G1 model, and
        GMT's policy for GMT);
        otherwise say what is missing and offer the setup assistant."""
        if mode == "isaac":
            return self.need("isaac", "물리 모드 (보조 힘, Isaac)") and self._ensure_eula()
        why = self.scene.balance_problem(mode)
        if not why:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("균형 제어")
        box.setText(f"'{BALANCE[mode]}'을(를) 아직 쓸 수 없습니다.\n\n{why}")
        go = box.addButton("설치 도우미 열기", QMessageBox.AcceptRole)
        box.addButton("닫기", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is go:
            self.open_setup()
        return False

    def save_video(self, item: Item | None, engine: str = "mujoco") -> None:
        """동영상 저장: drawn with MuJoCo; engine "isaac" records in Isaac Sim (개발용)."""
        if item is None:
            return
        if engine == "isaac" and (not self.need("isaac", "Isaac 녹화 (개발용)") or not self._ensure_eula()):
            return
        try:
            job = self.scene.save_video(item, engine)
        except Exception as e:  # the physics result not there yet; Isaac: off or not found
            QMessageBox.warning(self, "동영상을 저장할 수 없습니다", str(e) if isinstance(e, RuntimeError)
                                else f"{type(e).__name__}: {e}")
            return
        self.status(f"동영상 {'대기열에 추가' if job.active else '이미 있음'}: {item.label}", 6000)

    @staticmethod
    def open_path(path: str | None) -> None:
        if path and os.path.exists(path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path)))

    def show_workflow(self) -> None:
        """도움말 > 작업 흐름 (one window, brought up again when open)."""
        dlg = getattr(self, "_workflow", None)
        if dlg is None:
            dlg = self._workflow = WorkflowDialog(self)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def open_doc(self, name: str) -> None:
        """도움말's documents. A built RetLens opens a copy in the user folder (docs\\<version>), not the one in its
        program folder: an editor that keeps the file open (VS Code watches its folder) would block the program
        folder's swap when RetLens updates."""
        src = app_paths.doc("docs", name)
        if getattr(sys, "frozen", False) and os.path.isfile(src):
            import shutil

            from .. import __version__

            root = os.path.join(app_paths.user_dir(), "docs")
            dst = os.path.join(root, __version__)
            try:
                if not os.path.isfile(os.path.join(dst, name)):
                    shutil.copytree(os.path.dirname(src), dst, dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns("internal"))
                for old in os.listdir(root):  # other versions' copies (one still open in an editor stays)
                    if old != __version__:
                        shutil.rmtree(os.path.join(root, old), ignore_errors=True)
                src = os.path.join(dst, name)
            except OSError as e:  # the program folder's own then
                self.scene.log(f"could not copy the documents to {dst}: {e}")
        self.open_path(src)

    def show_in_folder(self, path: str | None) -> None:
        """파일 위치 열기: the file's folder with the file picked (Windows Explorer), else the folder."""
        if path and os.path.isfile(path) and sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif path:
            self.open_path(path if os.path.isdir(path) else os.path.dirname(path))

    # ---------------------------------------------------------------- refresh
    def status(self, text: str, ms: int = 0) -> None:
        self.statusBar().showMessage(text, ms)

    def _append_log(self, text: str) -> None:
        self.console.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def _on_scene(self, event: str, payload) -> None:
        if event == "items":
            if isinstance(payload, Item):  # just opened: no longer one of the session's motions that did not open
                self._drop_carried(payload)
            if self.selected is not None and self.selected not in self.scene.items:
                rest = self.selected_items()
                self.select(rest[-1] if rest else None, many=rest)
            elif len(self.selection) != len(self.selected_items()):
                self.select(self.selected, many=self.selected_items())
            self._later("items")
        elif event in ("item", "status"):
            self._later(event)
        elif event == "labels":  # edited, loaded or taken off: only what shows labels
            self.timeline.relayout()
            self.inspector.refresh(metrics=False)
            self._refresh_label_actions()
        elif event == "log":
            self._append_log(str(payload))
        elif event == "history":
            self._refresh_label_actions()
        if event == "compare":
            self._later("compare")
        self.timeline.refresh()

    def _later(self, what: str) -> None:
        """Panels to make again after scene events, once for all the events of a burst (opening 100 motions, 시간 자동
        정렬, a 되돌리기 of many steps, physics jobs finishing): made when the GUI gets to it (_flush_scene)."""
        pending = self.__dict__.setdefault("_pending", set())
        if not pending:
            QTimer.singleShot(0, self._flush_scene)
        pending.add(what)

    def _flush_scene(self) -> None:
        pending, self._pending = self.__dict__.get("_pending", set()), set()
        if not pending:
            return
        if "items" in pending:
            self.a_remove_all.setEnabled(bool(self.scene.items))
            self.a_save_all_as.setEnabled(bool(self.scene.items))
            self._refresh_label_actions()
            self.hierarchy.rebuild()
            self.analysis.refresh_lists()
            self.scene_settings.refresh()
        else:
            self.hierarchy.refresh()
        if pending & {"items", "item"}:
            self.timeline.relayout()  # labels may have added or removed lanes
        if "items" in pending:
            self.dataset.trim_show()  # the 트리밍 motion closed (or put back by Ctrl+Z): its line says so
        self.refresh_analysis()  # the inspector too
        self._refresh_status()
        self.compare_panel.refresh()
        self.correction_panel.refresh()
        on = self.scene.compare_pair() is not None
        if self.a_compare.isChecked() != on:
            self.a_compare.blockSignals(True)
            self.a_compare.setChecked(on)
            self.a_compare.blockSignals(False)
        self.timeline.refresh()

    def refresh_analysis(self) -> None:
        self.analysis.refresh_content()
        self.inspector.refresh()

    def _refresh_status(self) -> None:
        sc = self.scene
        self.st_physics.setVisible(sc.physics_on)
        self.st_physics.setText(sc.physics_status())
        self.st_physics.setToolTip("\n".join(f"{it.label}: {sc.job_text(it)}" for it in list(sc.items)
                                             if not sc.is_sim_result(it)) if sc.physics_on else "")
        jobs = sc.jobs_summary()
        if self._loading > 0:  # motion files opening (add_paths)
            jobs = " · ".join(x for x in (f"열기 {self._load_done}/{self._load_total}", jobs) if x)
        r = self._restore
        if r is not None:  # a work session opening
            jobs = " · ".join(x for x in (f"작업 세션 {r.done}/{r.total}", jobs) if x)
        self.st_jobs.setText(f"작업: {jobs}")
        for w in (self.st_jobs, self.st_cancel):
            w.setVisible(bool(jobs))
        self.a_cancel.setEnabled(bool(jobs))
        for a in (self.a_session_save, self.a_session_save_as):
            a.setEnabled(r is None)
        if self.a_physics.isChecked() != sc.physics_on:
            self.a_physics.blockSignals(True)
            self.a_physics.setChecked(sc.physics_on)
            self.a_physics.blockSignals(False)
        self.a_physics.setToolTip(f"물리 모드 (P) · 균형 제어: {BALANCE.get(sc.balance, sc.balance)}. ▾에서 바꿉니다")
        for val, a in self.a_assist.items():
            a.setChecked(val == sc.assist)
        self.m_assist.menuAction().setVisible(sc.balance == "isaac" and settings.load().dev_isaac)  # Isaac's own
        for key, a in self.a_balance.items():
            a.setChecked(key == sc.balance)
        self._sync_retarget()

    def _refresh_all(self) -> None:
        self.hierarchy.rebuild()
        self.analysis.refresh_lists()
        self.scene_settings.refresh()
        self.a_remove_all.setEnabled(bool(self.scene.items))
        self.refresh_analysis()
        self._refresh_status()
        self.compare_panel.refresh()
        self.correction_panel.refresh()
        self.timeline.refresh()

    def _tick(self) -> None:
        """Panel refresh (the scene itself is posed on the scene-tick thread)."""
        now = time.perf_counter()
        prev, self._last_ui = self._last_ui, now
        sc = self.scene
        self.timeline.refresh()
        if self._play_icon != sc.playing:
            self._play_icon = sc.playing
            self.a_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPause if sc.playing else QStyle.SP_MediaPlay))
        self.analysis.update_view()  # follows the playhead; skipped when the 분석 tab is not on screen
        self.compare_panel.update_live()
        if sc.jobs_busy() and int(now * 2) != int(prev * 2):  # job progress, twice a second
            self.hierarchy.refresh()
            self.inspector.refresh(metrics=False)
            self._refresh_status()
        if int(now) != int(prev):  # once a second: the title's *, 자동 저장 every AUTOSAVE_S
            self._update_title()
            if time.time() - self._autosave_at > self.AUTOSAVE_S:
                self._autosave_at = time.time()
                self.autosave()

    _play_icon = None

    # ---------------------------------------------------------------- 작업 세션 (retlens/app/session.py)
    # The window's work in one file: the open motions (corrections, time offset, visibility, labels with unsaved
    # edits), the comparison, scene settings, physics mode, the playhead. Opening one runs in a worker (motions
    # retarget); 자동 저장 keeps the last work (on close, and every 2 minutes) for 최근 작업 세션 > 마지막 작업.
    session_path: str | None = None  # the session file open (None: untitled)
    _session_clean = None  # session.fingerprint when it was last saved / opened (None: changed)
    _restore = None  # the session.Restore running
    _restore_last = None  # the last one started (its worker may still end a motion after 멈춤)
    _restore_cancel = False
    _autosave_fp = None
    _autosave_at = 0.0
    AUTOSAVE_S = 120.0
    RECENT_MAX = 8

    def _carry_list(self) -> list:
        return getattr(self, "_carry", [])

    def _drop_carried(self, item: Item) -> None:
        """A motion opened (by hand, the API or another session) whose file is one of the work's entries that did not
        open: that entry goes (one per motion: a session may hold a file twice), or the next save would write the
        file twice."""
        r = self._restore_last
        if (r is not None and not r.finished) or item not in self.scene.items:
            return  # a session opening (or stopped, ending the motion it was on, which it removes again): kept as is
        key = _path_key(item.source)
        carry = self._carry_list()
        i = next((k for k, e in enumerate(carry) if _path_key(work.ref_text(e.get("file"))) == key), None)
        if i is not None:
            self._carry = carry[:i] + carry[i + 1:]
            self._update_title()

    def _fp(self) -> tuple:
        """What a save would change (the unsaved mark, 자동 저장): the scene's (session.fingerprint) and the 데이터셋
        tab's folders and options."""
        ds = getattr(self, "dataset", None)  # (not built yet early in __init__)
        return work.fingerprint(self.scene, self._carry_list()), ds.fingerprint() if ds is not None else None

    def _session_dirty(self) -> bool:
        if self._restore is not None:
            return False
        return self._fp() != self._session_clean

    def _update_title(self) -> None:
        name = os.path.basename(self.session_path) if self.session_path else ""
        title = f"{name}[*] - {APP_NAME}" if name else APP_NAME
        if self.windowTitle() != title:
            self.setWindowTitle(title)
        self.setWindowModified(bool(name) and self._session_dirty())

    def _session_base(self, path: str | None) -> str | None:
        return os.path.dirname(os.path.abspath(path)) if path else None

    def capture_session(self, base_dir: str | None) -> dict:
        """The session to write: the scene's (session.capture) and the window's own fields."""
        data = work.capture(self.scene, base_dir, self._carry_list())
        items = list(self.scene.items)
        data["selected"] = items.index(self.selected) if self.selected in items else None
        ref = self.analysis.ref_item()
        data["analysis"] = {"ref": items.index(ref) if ref in items else None, "graph": self.analysis.key.currentText(),
                            "follow_s": self.analysis.follow.currentData()}
        data["dataset"] = self.dataset.state(base_dir)
        return data

    _last_save_error = ""  # why the last save_session did not save ('' when it did)

    def save_session(self, path: str | None = None, interactive: bool = True) -> bool:
        """작업 세션 저장 (untitled: 다른 이름으로). Unsaved label edits go into the session file (not to CSVs).
        interactive False (the API): no dialog; why it did not save is in _last_save_error."""
        self._last_save_error = ""
        if self._restore is not None:
            self._last_save_error = "작업 세션을 여는 중에는 저장할 수 없습니다"
            self.status(self._last_save_error, 5000)
            return False
        path = path or self.session_path
        if path is None:
            if not interactive:
                self._last_save_error = "저장할 파일 이름이 없습니다"
                return False
            return self.save_session_as()
        try:
            path = work.write(path, self.capture_session(self._session_base(path)))
        except OSError as e:
            self._last_save_error = f"{type(e).__name__}: {e}"
            if interactive:
                QMessageBox.warning(self, "작업 세션 저장", f"저장하지 못했습니다:\n{path}\n\n{e}")
            else:
                self.status(f"작업 세션을 저장하지 못했습니다: {path}", 8000)
            return False
        self.session_path = path
        self._session_clean = self._fp()
        self._recent_add(path)
        self._update_title()
        self.status(f"작업 세션 저장: {path}", 8000)
        return True

    def save_session_as(self) -> bool:
        start = self.session_path or os.path.join(
            self.settings.value(layout_key("session/dir"), "") or os.path.join(app_paths.documents_dir(), "sessions"),
            f"세션_{time.strftime('%Y%m%d_%H%M')}{work.EXT}")
        os.makedirs(os.path.dirname(start), exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "작업 세션 저장", start, f"RetLens 작업 세션 (*{work.EXT})")
        if not path:
            return False
        if not path.lower().endswith(work.EXTS):
            path += work.EXT
        self.settings.setValue(layout_key("session/dir"), os.path.dirname(path))
        return self.save_session(path)

    def _confirm_session(self, action: str) -> bool:
        """A session file open with changes: save them, let them go, or not do it."""
        if not self.session_path or not self._session_dirty() or not self.confirm_unsaved:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("작업 세션")
        box.setText(f"'{os.path.basename(self.session_path)}'에 저장하지 않은 변경이 있습니다. {action} 전에 저장할까요?")
        save = box.addButton("저장", QMessageBox.AcceptRole)
        drop = box.addButton("저장 안 함", QMessageBox.DestructiveRole)
        box.addButton("취소", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return self.save_session()
        return box.clickedButton() is drop

    def autosave(self, force: bool = False) -> None:
        """자동 저장 (user folder sessions\autosave.retlens): the work as it is, kept until other work replaces it
        (the one before stays as autosave.1). Skipped while a session opens, for an empty window, for smoke runs."""
        if self._restore is not None or not self.confirm_unsaved or not (self.scene.items or self._carry_list()):
            return
        fp = self._fp()
        if not force and fp == self._autosave_fp:
            return
        base = self._session_base(self.session_path)
        try:
            work.write_autosave(self.capture_session(base), self._session_dirty(), self.session_path, self._work)
            self._autosave_fp, self._autosave_at = fp, time.time()
        except OSError as e:  # never in the way of closing
            self.scene.log(f"자동 저장 못 함: {type(e).__name__}: {e}")

    _work = None  # this work's token (session.write_autosave keeps another work's autosave as autosave.1)

    def _new_work(self) -> None:
        self._work = os.urandom(6).hex()

    def open_session_dialog(self) -> None:
        start = self.settings.value(layout_key("session/dir"), "") or os.path.join(app_paths.documents_dir(), "sessions")
        path, _ = QFileDialog.getOpenFileName(self, "작업 세션 열기", start,
                                              f"RetLens 작업 세션 (*{work.EXT} *.retlens.json);;모든 파일 (*)")
        if path:
            self.settings.setValue(layout_key("session/dir"), os.path.dirname(path))
            self.open_session(path)

    def open_session(self, path: str, mode: str | None = None, interactive: bool = True, discard: bool = False,
                     autosave_of: dict | None = None) -> tuple[int, str]:
        """Open a session: (0, '') when it started, else (HTTP-like code, why). mode replace (닫고 열기) / add
        (함께 열기); asked when motions are open (interactive), else needed. autosave_of: reopening 자동 저장
        (its session file becomes the title, its unsaved state comes back)."""
        try:
            data = work.read(path)
        except work.SessionError as e:
            if interactive:
                QMessageBox.warning(self, "작업 세션 열기", str(e))
            return 400, str(e)
        if self._restore is not None:
            if interactive:
                self.status("작업 세션을 여는 중입니다. 끝나거나 취소한 뒤 다시 하세요", 6000)
            return 409, "a work session is being opened"
        if self.scene.items and mode is None:
            if not interactive:
                return 409, "motions are open: give mode replace or add"
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("작업 세션 열기")
            jobs = self.scene.jobs_summary()
            box.setText(f"열린 모션 {len(self.scene.items)}개를 어떻게 할까요?")
            box.setInformativeText("함께 열기는 세션의 모션만 더하고, 씬 설정·물리 모드·겹쳐 비교는 지금 것을 둡니다."
                                   + (f"\n닫고 열면 실행 중인 작업({jobs})은 취소됩니다." if jobs else ""))
            replace = box.addButton("닫고 열기", QMessageBox.AcceptRole)
            add = box.addButton("함께 열기", QMessageBox.AcceptRole)
            box.addButton("취소", QMessageBox.RejectRole)
            box.exec()
            mode = "replace" if box.clickedButton() is replace else "add" if box.clickedButton() is add else None
            if mode is None:
                return 499, "cancelled"
        mode = mode or "replace"
        if mode == "replace":
            if interactive and not self._trim_record_or_ask("다른 작업 세션을 열까요"):
                return 499, "cancelled"
            if not interactive and not self.dataset.trim_record_now():
                return 409, "the 트리밍 motion could not be recorded in its folder's table"
            if interactive and not self._confirm_session("다른 작업 세션을 열기"):
                return 499, "cancelled"
            if interactive and not self.session_path and \
                    not self._confirm_discard_labels(list(self.scene.items), "다른 작업 세션을 열면"):
                return 499, "cancelled"
            if not interactive and not discard and (self.session_path and self._session_dirty()):
                return 409, "the open work session has unsaved changes: save it first or give discard_changes"
            if not interactive and not discard and not self.session_path and \
                    any(self.scene.labels_dirty(it) for it in self.scene.items):
                return 409, "labels have unsaved edits: save them first or give discard_changes"
            self.autosave(force=True)  # the work it replaces stays as 마지막 작업
        # relative paths start at the session file's folder; an autosave's at the folder of the session it was of
        base = self._session_base(autosave_of.get("session_path")) if autosave_of is not None else self._session_base(path)
        r = work.Restore(data, base, mode)
        self._restore, self._restore_cancel, self._restore_last = r, False, r
        if mode == "replace":
            self.label_sel, self._carry = None, []
            self.session_path = (autosave_of or {}).get("session_path") if autosave_of is not None else path
            if self.session_path and not os.path.isfile(self.session_path):
                self.session_path = None
            self._new_work()
        self._restore_title = os.path.basename(path)
        self._restore_interactive = interactive
        self._restore_autosave = autosave_of
        ready = (self._physics_ready_gui if interactive else work.mujoco_ready(self.scene))

        def progress(done, total, label):
            self.bridge.gui.emit(lambda: self._restore_progress(r, done, total, label))

        def run():
            try:
                r.run(self.scene, cancelled=lambda: self._restore_cancel or r is not self._restore,
                      progress=progress, physics_ready=ready)
            except Exception as e:  # noqa: BLE001  said at the end; what opened stays
                r.notes.append(f"작업 세션을 다 열지 못했습니다: {type(e).__name__}: {e}")
            finally:
                self.bridge.gui.emit(lambda: self._finish_restore(r))

        threading.Thread(target=run, daemon=True, name="session-open").start()
        self.status(f"작업 세션 여는 중: {os.path.basename(path)}")
        self._refresh_status()
        return 0, ""

    def _physics_ready_gui(self, balance: str) -> str:
        """session.Restore's physics_ready for a session the user opens: what that 균형 제어 needs, asked on the
        GUI thread (the Isaac EULA, the setup assistant); '' when it may be turned on."""
        return "" if self._gui_call(lambda: self._balance_ready(balance)) else "필요한 것이 없거나 동의하지 않음"

    _restore_seen = None

    def _restore_progress(self, r, done: int, total: int, label: str) -> None:
        if r is not self._restore:
            return
        if self._restore_seen is not r:  # the first call: the session's scene settings are in the scene now
            self._restore_seen = r
            self._settings_from_scene()
        self.status(f"작업 세션 여는 중 {done}/{total}" + (f": {label} (처음 리타게팅하는 사람 모션이면 수십 초)" if label else ""))
        self._refresh_status()

    def _settings_from_scene(self) -> None:
        """The panels that keep their own copy of the scene's settings, from the scene again (a session put them)."""
        old = self.scene_settings
        self.scene_settings = SceneSettingsPanel(self)
        self.docks["scene"].setWidget(self.scene_settings)
        old.deleteLater()
        self.a_show_problems.setChecked(self.scene.view.show_problems)
        self._refresh_status()
        self.compare_panel.refresh()

    def _finish_restore(self, r) -> None:
        if r is not self._restore:
            return
        self._restore = None
        self._settings_from_scene()
        if r.mode == "replace":
            sel = r.item_at(r.selected) or (self.scene.items[-1] if self.scene.items else None)
            self.select(sel)
            a = r.analysis or {}
            ref = r.item_at(a.get("ref"))
            if ref is not None:
                self.analysis.ref.setCurrentIndex(self.analysis.ref.findData(id(ref)))
            if a.get("graph") and self.analysis.key.findText(a["graph"]) >= 0:
                self.analysis.key.setCurrentText(a["graph"])
            i = self.analysis.follow.findData(a.get("follow_s"))
            if i >= 0:
                self.analysis.follow.setCurrentIndex(i)
            if not r.data.get("camera"):
                self.scene.fit_camera()
            # the 데이터셋 tab (함께 열기 keeps this window's, as it keeps the scene settings); rows from the cache
            r.notes.extend(self.dataset.restore(r.data.get("dataset"), r.base_dir))
        self._carry = self._carry_list() + r.carry()
        auto = self._restore_autosave
        if r.mode == "replace":
            dirty = (bool(auto.get("dirty")) if auto is not None else False) or not self._restored_as_saved(r)
            self._session_clean = None if dirty else self._fp()
            self._autosave_fp = self._fp()
            if r.cancelled:  # part of it: saving must not write that part over the session file
                self.session_path, self._session_clean = None, None
        if auto is None and r.mode == "replace" and self.session_path:
            self._recent_add(self.session_path)
        self._remember_restore(r)
        self._update_title()
        self._refresh_status()
        n = len(r.items)
        more = len(r.failed) + (len(r.pending()) if r.cancelled else 0)
        self.status(f"작업 세션을 {'열었습니다' if not r.cancelled else '여는 중에 멈췄습니다'}: {self._restore_title} · "
                    f"모션 {n}개" + (f" · 열지 못함 {more}개" if more else "")
                    + (f" · 알림 {len(r.notes)}개 (콘솔)" if r.notes and not self._restore_interactive else ""), 15000)
        if self._restore_interactive and (r.failed or r.notes or (r.cancelled and r.pending())):
            self._restore_report(r)

    def _restored_as_saved(self, r) -> bool:
        """Nothing changed while the session opened (it takes minutes; the motions show as they load): the motions
        are the ones it opened, each as its entry says and not edited since, the scene settings as saved."""
        sc = self.scene
        if r.mode != "replace" or {id(it) for it in sc.items} != {id(it) for it in r.items.values()}:
            return False
        for i, it in r.items.items():
            e = r.entries[i]
            if it in sc.label_history or abs(it.offset - e.get("offset_s", 0.0)) > 1e-9 or \
                    it.visible != e.get("visible", True) or it.show_human != e.get("show_human", True):
                return False
        view = r.data.get("view") or {}
        return all(getattr(sc.view, k) == v for k, v in view.items() if k != "speed" and hasattr(sc.view, k))

    _last_restore: dict | None = None  # what the last opening said (GET /api/session)

    def _remember_restore(self, r) -> None:
        self._last_restore = {"file": self._restore_title, "mode": r.mode, "cancelled": r.cancelled,
                              "opened": [it.label for it in r.items.values()],
                              "failed": [{"label": work.entry_label(e), "error": why} for e, why in r.failed],
                              "not_opened": [work.entry_label(e) for e in r.pending()] if r.cancelled else [],
                              "notes": list(r.notes)}
        for n in r.notes:
            self.scene.log(f"작업 세션: {n}")
        for e, why in r.failed:
            self.scene.log(f"작업 세션: 열지 못함 {work.entry_label(e)}: {why}")

    def _abandon_restore(self) -> None:
        """Stop the session being opened and keep the motions it has not opened in the work (written back on save);
        a replace stopped half way is untitled (a save cannot write a part over its file)."""
        r = self._restore
        if r is None:
            return
        self._restore_cancel, self._restore = True, None  # the worker stops after the motion it is on
        self._carry = self._carry_list() + r.carry()
        if r.mode == "replace":
            self.session_path, self._session_clean = None, None
        self._update_title()
        self._refresh_status()

    def _restore_report(self, r) -> None:
        """What did not open (kept in the session file) and what to know."""
        lines = [f"· {work.entry_label(e)}: {why}" for e, why in r.failed[:15]]
        if len(r.failed) > 15:
            lines.append(f"… 외 {len(r.failed) - 15}개")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information if not r.failed else QMessageBox.Warning)
        box.setWindowTitle("작업 세션 열기")
        text = ""
        if r.failed:
            text += f"열지 못한 모션 {len(r.failed)}개 (세션 파일에는 그대로 남겨 둡니다):\n" + "\n".join(lines)
        if r.cancelled and r.pending():
            text += ("\n\n" if text else "") + (f"멈춰서 열지 않은 모션 {len(r.pending())}개는 작업에 남겨 두었습니다"
                                                "(저장하면 함께 저장됨). 세션 파일 자체는 그대로이니, 처음부터 다시 열 수도 "
                                                "있습니다.")
        if r.notes:
            text += ("\n\n" if text else "") + "\n".join(f"· {n}" for n in r.notes[:12])
        box.setText(text)
        drop = box.addButton("열지 못한 모션을 세션에서 빼기", QMessageBox.DestructiveRole) if r.failed else None
        box.addButton("닫기", QMessageBox.RejectRole)
        box.exec()
        if drop is not None and box.clickedButton() is drop:  # as r.carry() wrote them (absolute)
            gone = [work.rebase_entry(x, r.base_dir, None).get("file") for x, _ in r.failed]
            self._carry = [e for e in self._carry_list() if e.get("file") not in gone]
            self._update_title()

    def _trim_record_or_ask(self, go_on: str) -> bool:
        """The 데이터셋 tab's 트리밍 motion recorded before the motions close; when that fails: go on anyway?"""
        if self.dataset.trim_record_now():
            return True
        return QMessageBox.question(self, "트리밍 기록", f"지금 모션의 트리밍을 기록하지 못했습니다. 기록하지 않고 "
                                                    f"{go_on}?") == QMessageBox.Yes

    def new_session(self) -> None:
        """새 작업 세션: the open motions closed (asked when the session or labels have unsaved changes)."""
        if not self._trim_record_or_ask("새 작업 세션을 시작할까요"):
            return
        if self._restore is not None:
            if self.confirm_unsaved and QMessageBox.question(self, "새 작업 세션", "작업 세션을 여는 중입니다. 멈추고 새로 "
                                                             "시작할까요? (지금까지의 작업은 자동 저장에 남습니다)") != QMessageBox.Yes:
                return
            self._abandon_restore()
        if not self._confirm_session("새 작업 세션을 시작하기"):
            return
        if not self.session_path and not self._confirm_discard_labels(list(self.scene.items), "새 작업 세션을 시작하면"):
            return
        self.autosave(force=True)
        work.clear(self.scene)
        self.scene.clear_history()  # a new work: nothing of the last one to undo
        self.session_path, self._carry, self.label_sel = None, [], None
        self._session_clean = self._fp()
        self._new_work()
        self._update_title()

    def cancel_all(self) -> None:
        """작업 취소: physics and video jobs, a session being opened and motion files being opened (each after the
        motion it is on)."""
        self.scene.cancel_jobs()
        if self._loading > 0:
            self._load_cancel.set()
            self._load_cancel = threading.Event()  # files opened from now on are not cancelled
            self.status("모션 열기를 멈추는 중 (지금 파일이 끝나면)", 6000)
        if self._restore is not None:
            self._restore_cancel = True
            self.status("작업 세션 열기를 멈추는 중 (지금 모션이 끝나면)", 6000)

    def _recent(self) -> list[str]:
        v = self.settings.value(layout_key("session/recent"), [])
        return [p for p in ([v] if isinstance(v, str) else v or []) if isinstance(p, str) and p]

    def _recent_add(self, path: str) -> None:
        path = os.path.abspath(path)
        keep = [p for p in self._recent() if _path_key(p) != _path_key(path)]
        self.settings.setValue(layout_key("session/recent"), [path, *keep][:self.RECENT_MAX])

    def _fill_recent_menu(self, m: QMenu) -> None:
        m.clear()
        for p in self._recent():
            a = m.addAction(f"{os.path.basename(p)} — {os.path.dirname(p)}", lambda p=p: self.open_session(p))
            if not os.path.isfile(p):
                a.setEnabled(False)
                a.setText(a.text() + " (없음)")
        if self._recent():
            m.addSeparator()
        for n, what in ((0, "마지막 작업"), (1, "그 전 작업")):
            info = work.autosave_info(n)
            if info is not None:
                when = str(info["saved_at"]).replace("T", " ")[5:16]
                m.addAction(f"{what} (자동 저장 · {when} · 모션 {info['motions']}개)",
                            lambda info=info: self.open_session(info["path"], autosave_of=info))
        m.addSeparator()
        a = m.addAction("시작할 때 마지막 작업 열기")
        a.setCheckable(True)
        a.setChecked(self.settings.value(layout_key("session/restore_on_start"), False, type=bool))
        a.toggled.connect(lambda on: self.settings.setValue(layout_key("session/restore_on_start"), on))
        m.addAction("목록 지우기", lambda: self.settings.setValue(layout_key("session/recent"), []))

    def open_startup(self, inputs: list[str], options: bool = False, resume: bool = False) -> None:
        """The command line's files: a session among them opens as it was saved, without questions (only that: other
        files are left out); none and 시작할 때 마지막 작업 열기 on: the last work (자동 저장), unless options
        (--physics, the corrections) were given, which it would replace."""
        sessions = [p for p in inputs if work.is_session_file(p)]
        motions = [p for p in inputs if not work.is_session_file(p)]
        if sessions:
            self.open_session(sessions[0], mode="replace", interactive=False, discard=True)
            if len(inputs) > 1:
                self.scene.log(f"작업 세션 {os.path.basename(sessions[0])}만 엽니다 (함께 준 다른 파일은 열지 않음)")
            return
        if not motions and not options and (resume or self.confirm_unsaved and
                                            self.settings.value(layout_key("session/restore_on_start"), False, type=bool)):
            info = work.autosave_info(0)
            if info is not None:
                self.open_session(info["path"], mode="replace", interactive=False, autosave_of=info)
        elif not motions:
            if work.autosave_info(0) is not None:
                self.status("지난 작업은 파일 > 최근 작업 세션 > 마지막 작업으로 엽니다", 10000)
        if motions:
            self.add_paths(motions)

    def _about(self) -> None:
        from . import runtime

        from .. import install

        state = (f"설치됨 ({install.install_dir()})" if install.is_installed() else
                 f"설치하지 않고 실행 중 ({install.program_dir()})" if app_paths.FROZEN else "저장소에서 실행 중")
        rows = [("실행 위치", state), *app_paths.describe(), ("로그 파일", runtime.log_path() or "콘솔 (저장소에서 실행)")]
        where = "".join(f"<tr><td style='padding-right:10px'>{escape(k)}</td><td>{escape(v)}</td></tr>"
                        for k, v in rows)
        from .. import __version__

        QMessageBox.about(self, APP_NAME, f"<b>{APP_NAME} {__version__}</b><br>{APP_TAGLINE}<br><br>"
                                          f"씬: viser ({self.url})<br>물리: MuJoCo<br>동영상: MuJoCo<br>"
                                          + ("개발용: NVIDIA Isaac Sim (PhysX, 녹화)<br>" if settings.load().dev_isaac
                                             else "") +
                                          f"균형 제어 (MuJoCo): GMT 추적 정책 (Apache-2.0, 공개 모델은 연구용)<br><br>"
                                          f"<b>파일 위치</b><table>{where}</table>")

    _close_pending = False  # 종료 asked while the 데이터셋 tab was busy: the window closes once it has stopped
    _close_fp = None  # the work's fingerprint (session.fingerprint) when that 종료 was answered

    def closeEvent(self, e):
        # the questions below were answered then, unless the work changed while the window waited (asked again;
        # 취소 there takes the pending close back)
        pending = self._close_pending
        asked = pending and self._fp() == self._close_fp

        def cancel():
            self._close_pending = False
            e.ignore()
            if pending:  # what was armed to run after that close (an update's restart, an uninstall) is undone too
                self.updates.close_withdrawn()

        if not asked and not self._trim_record_or_ask("종료할까요"):
            cancel()
            return
        if not asked and getattr(self, "_saving_all", False) and self.confirm_unsaved and QMessageBox.question(
                self, "다른 이름으로 저장", "다른 이름으로 저장이 아직 진행 중입니다. 지금 종료하면 아직 쓰지 않은 파일"
                                    "(라벨, json, 사람 모션)은 저장되지 않습니다. 종료할까요?") != QMessageBox.Yes:
            cancel()
            return
        if not asked and self._restore is not None and self.confirm_unsaved and QMessageBox.question(
                self, "작업 세션", "작업 세션을 여는 중입니다. 지금 끄면 아직 열지 않은 모션은 열지 않고, 지금까지의 "
                                 "작업은 자동 저장에 남깁니다. 끌까요?") != QMessageBox.Yes:
            cancel()
            return
        if not asked and self._restore is None and not self._confirm_session("종료하기"):  # a session file with changes
            cancel()
            return
        # untitled work: unsaved label edits asked about (a session file holds its edits; 저장 안 함 let them go)
        if not asked and not self.session_path and self._restore is None and \
                not self._confirm_discard_labels(list(self.scene.items), "종료하면"):
            cancel()
            return
        if self.dataset._running:  # its worker would die with the window, halfway through an export's folder
            if not asked and self.confirm_unsaved and QMessageBox.question(
                    self, "데이터셋", "데이터셋 일괄 처리·내보내기가 진행 중입니다. 종료하면 지금 모션이 끝난 뒤 멈추고 "
                                   "창을 닫습니다. 종료할까요?") != QMessageBox.Yes:
                cancel()
                return
        if self.dataset._running:  # (it may have ended while the question was up: then it closes now)
            self._close_pending = True  # DatasetPanel._finished / _export_done close the window again
            self._close_fp = self._fp()
            if not self.dataset._stop:
                self.dataset._request_stop()
            self.status("데이터셋 작업이 지금 모션에서 멈추면 종료합니다")
            e.ignore()
            return
        self._close_pending = False
        if not self.updates.stop_for_close():  # an update downloading / installing (asked before anything stops)
            cancel()
            return
        setup = self._setup
        if setup is not None and setup.running:  # an install in the (maybe hidden) 설치 도우미
            name = setup.prereqs.NAMES[setup.running]
            if QMessageBox.question(self, "설치 중", f"{name}을(를) 설치하고 있습니다. 종료하면 설치가 멈춥니다"
                                    "(받던 파일은 다음에 이어 받습니다). 종료할까요?") != QMessageBox.Yes:
                cancel()
                return
            setup.cancel.set()
            setup.worker.join(timeout=15)  # downloads and unpacks stop at the next chunk / file and clean up
        self._abandon_restore()  # closing is certain now: what has not opened stays in the work, which is kept
        self.autosave(force=True)
        self.settings.setValue(layout_key("window/geometry"), self.saveGeometry())
        self.settings.setValue(layout_key("window/state"), self.saveState())
        self.timer.stop()
        self._stop_api()
        self._ticking = False
        self._ticker.join(timeout=1.0)
        self.scene.shutdown()
        super().closeEvent(e)


def _splash(icon: str, light: bool, version: str):
    """Shown while the window is made (the robot model loaded and its meshes built take seconds): the icon, the name
    and what it is doing (showMessage). Not on top of other windows: a question box before the window stays seen."""
    from PySide6.QtWidgets import QSplashScreen

    bg, fg = (QColor(245, 245, 247), QColor(40, 40, 44)) if light else (QColor(53, 53, 57), QColor(220, 220, 224))
    pix = QPixmap(440, 150)
    pix.fill(bg)
    p = QPainter(pix)
    if os.path.isfile(icon):
        p.drawPixmap(24, 27, QPixmap(icon).scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    p.setPen(fg)
    font = QFont()
    font.setPointSize(20)
    font.setBold(True)
    p.setFont(font)
    p.drawText(140, 66, f"{APP_NAME} {version}")
    font.setPointSize(10)
    font.setBold(False)
    p.setFont(font)
    p.drawText(140, 92, APP_TAGLINE)
    p.end()
    splash = QSplashScreen(pix)

    def say(text: str) -> None:
        splash.showMessage(text, Qt.AlignBottom | Qt.AlignRight, fg)
        QApplication.processEvents()

    splash.show()
    say("로봇 모델 불러오는 중...")
    return splash, say


def run(argv=None) -> int:
    import argparse
    import sys

    import viser

    from .scene import add_scene_arguments, load_robot_drawing, scene_options

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scene_arguments(ap)
    ap.add_argument("--port", type=int, default=0, help="port of the embedded scene server (0 = any free port)")
    ap.add_argument("--light", action="store_true", help="light theme (default: dark, like most editors)")
    ap.add_argument("--screenshot", default=None, help="save a window screenshot here after --quit-after seconds")
    ap.add_argument("--quit-after", type=float, default=0.0, help="close after N seconds (smoke tests)")
    ap.add_argument("--resume-autosave", action="store_true",
                    help="open the last work (자동 저장): RetLens restarting itself after an update or install")
    args = ap.parse_args(argv)

    from . import runtime

    no_sandbox = webengine_sandbox_workaround()  # before QApplication / the first web view
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    if os.name == "nt":  # its own taskbar entry and icon (not python.exe's) when run from the repository
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RetLens.Editor")
        except Exception:
            pass
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    from .. import __version__

    app.setApplicationVersion(__version__)
    icon =os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")  # tools/make_icon.py
    if os.path.isfile(icon):
        app.setWindowIcon(QIcon(icon))
    app.setStyle("Fusion")
    if not args.light:
        app.setPalette(dark_palette())
    runtime.install_error_hooks()  # uncaught errors: log + dialog
    splash, say = _splash(icon, args.light, __version__)  # the window comes seconds later

    def log(msg: str) -> None:
        print(f"[editor] {msg}", flush=True)

    if runtime.log_path():
        log(f"log file: {runtime.log_path()}")
    if no_sandbox:
        log("scene view: Chromium sandbox off (conda Qt layout); it only shows the local scene server")
    port = args.port or free_port()
    opts = scene_options(args)
    try:
        if not args.robot and opts.robot != "unitree_g1":  # 환경 설정's robot: one that no longer loads falls back to the G1
            from ..robot_profile import load as load_robot

            try:
                load_robot(opts.robot).parts
            except Exception as e:
                log(f"robot model {opts.robot} unusable ({type(e).__name__}: {e}); starting with the built-in G1")
                splash.hide()  # not over the question
                QMessageBox.warning(None, APP_NAME, "환경 설정의 로봇 모델을 쓸 수 없어 내장 Unitree G1로 시작합니다.\n\n"
                                    f"{opts.robot}\n{type(e).__name__}: {e}\n\n"
                                    "파일 > 환경 설정 > 로봇 모델에서 고치거나 비우세요.")
                splash.show()
                say("로봇 모델 불러오는 중...")
                opts.robot = "unitree_g1"
        urdf = load_robot_drawing(opts.robot, opts.urdf, args.mesh_cell, log=log)
    except Exception as e:  # without the robot model nothing can be shown: say why instead of vanishing
        splash.close()
        robot = next(c for c in settings.check_all() if c.key == "robot")
        QMessageBox.critical(None, APP_NAME, f"로봇 모델을 불러오지 못해 시작할 수 없습니다.\n\n{opts.urdf or opts.robot}\n"
                                             f"{type(e).__name__}: {e}\n\n{robot.hint}")
        return 1
    say("창을 여는 중...")
    server = viser.ViserServer(host="127.0.0.1", port=port, label=APP_NAME, verbose=False)
    scene = MotionScene(server, urdf, opts, log=log)
    if args.body_mesh:
        scene.view.body_mesh = True
    server.initial_camera.position = (3.0, -3.0, 1.8)
    server.initial_camera.look_at = (0.0, 0.0, 0.75)
    url = f"http://127.0.0.1:{port}/?hideViserLogo"
    win = EditorWindow(scene, url, args.library, accept_eula=args.isaac_accept_eula)
    win.auto_setup = args.quit_after <= 0  # smoke tests must not stop at the first-start 환경 설정
    win.confirm_unsaved = args.quit_after <= 0  # nor at a question about unsaved label edits
    win.show()
    splash.finish(win)
    if args.physics:
        win.a_physics.setChecked(True)
    win.startup_inputs = [os.path.abspath(p) for p in args.inputs]  # (an install hands them to the installed copy)
    win._session_clean = win._fp()  # an empty untitled window is not "changed"
    win._new_work()
    win.open_startup(args.inputs, options=bool(args.physics or args.foot_flat or args.swing_clearance
                                               or args.self_collision or getattr(args, "optimize", False)
                                               or args.body_mesh), resume=args.resume_autosave)
    win.view.loadFinished.connect(lambda ok: scene.log(
        f"scene view {'loaded' if ok else 'FAILED to load'}: {win.view.url().toString()}"))
    if args.quit_after > 0:
        if args.screenshot:  # keep the window on top so the screen capture shows it, 3D view included
            win.setWindowFlag(Qt.WindowStaysOnTopHint, True)
            win.show()

        def finish():
            if args.screenshot:
                win.raise_()
                win.activateWindow()
                g = win.frameGeometry()
                app.primaryScreen().grabWindow(0, g.x(), g.y(), g.width(), g.height()).save(args.screenshot)
            win.close()

        QTimer.singleShot(int(args.quit_after * 1000), finish)
    code = app.exec()
    scene.shutdown()
    server.stop()
    return code
