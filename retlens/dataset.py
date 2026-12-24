"""데이터셋 내보내기 (묶기) and 구간 잘라 내보내기: the robot motions of a capture's folders, the ones that
pass, written into one folder with their labels and a manifest, for training on them.

    ex = Exporter(batch.BatchOptions(robot="unitree_g1", physics=True), ExportOptions(cut=CutOptions()), "out")
    manifest = ex.run(["D:/mocap/s01", "D:/mocap/s02"], progress=lambda done, total, name: ..., cancel=lambda: False)

Per motion file (in the order of retlens.batch.motion_files):
  - its 일괄 처리 row (retlens.batch: cached, so a folder measured before is quick): QC, 리타게팅 점수,
    the problem spans, the QC frames that cannot be used and, with physics, the falls of the MuJoCo harness check
  - left out (with the reason, in the manifest) when it cannot be read, is for another robot, is a second file of
    the same take in the same folder (X.bvh and X.c3d: the first of TAKE_ORDER that can be read goes), or fails
    the criteria:
    QC worse than ExportOptions.qc, 리타게팅 점수 below min_score, falls (unless allow_falls, or cut out)
  - with cut (CutOptions): the spans to cut (QC frames that cannot be used, the chosen problem kinds, the time
    around each fall) come out and the motion falls into pieces; pieces shorter than min_piece_s are dropped,
    the rest checked by QC again, the balance check too (each must pass ExportOptions.qc)
  - with physics and allow_falls, a motion whose physics check failed is written with its phys_error (not checked)
  - each motion or piece written as <out>/<its folder below the inputs>/<name>.<format> (+ .labels.csv, + .json):
    the whole motion as <stem>, a piece as <stem>_<start>-<end>s (seconds of the source)

The manifest (manifest.json + manifest.csv, a line per written motion) says what went in and how: RetLens's
version, the robot (name, model digest, joint order), the retargeting settings, the criteria and cut options, every
written motion (source file and its sha256, range in the source, QC, score, labels) and every motion left out and
why. A folder exported before is cleaned of the files its manifest lists first (nothing else is removed).

Formats (FORMATS): npz (RetLens's robot motion, RobotMotion.save_npz), csv (x y z qx qy qz qw then the joints in
the robot's order, no header: the Unitree / LAFAN1 retarget layout, at 30 fps as such files are read) and pkl (GMR's,
root_rot xyzw). Beside one of them, physics (SIM_FORMAT) writes each clip's part of its MuJoCo harness run as
<name>_sim.npz + _sim.json (retlens.sim_export: the simulated pose, the 50 Hz signals, where it is not realistic);
the cut kind "unreal" (with physics on) takes out that not realistic time. human (HUMAN_FORMAT) writes the person's
own file of each clip too, in its own format (retlens.human_export: BVH, FBX with its take's prop files, AMASS npz),
cut on the same frames under the same name; alone and with nothing to judge the motions by, nothing is retargeted.

With ExportOptions.trims (the 트리밍 records, retlens.trims) a recorded motion is its recorded stretch only, judged by
that stretch, under its own name (트리밍한 파일 저장: only_trimmed, every QC let in).

An export never reads or writes over its sources: <out> may not be a motion's own folder, and the files an earlier
export into <out> wrote (or, with <out> below an input folder, anything in <out>) are not read as motions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from . import __version__

EXPORT_VERSION = 2  # the manifest's layout (any version's files are removed by the next export)
# 2: clips carry phys_error, file_warnings and, written as csv, csv_fps / csv_frames; totals phys_errors; csv_fps
MANIFEST, MANIFEST_CSV = "manifest.json", "manifest.csv"
CSV_FPS = 30.0  # robot csv files are read at 30 fps (the Unitree / LAFAN1 convention; the csv has no fps)
FORMATS = {"npz": "RetLens npz", "csv": "csv (x y z qx qy qz qw + 관절각, 머리글 없음, 30 fps)", "pkl": "GMR pkl"}
# 데이터셋 내보내기 only, beside a robot format: each clip's MuJoCo harness result cut the same way (retlens.sim_export)
SIM_FORMAT = {"physics": "물리 값 <이름>_sim.npz: MuJoCo 보조 힘 시뮬레이션의 자세와 50 Hz 관절 속도·토크, IMU, 발 반력, "
                         "보조 힘, realistic (+ _sim.json)"}
# the person's own motion cut the same way, beside the robot files or alone (retlens.human_export)
HUMAN_FORMAT = {"human": "사람 모션, 원본 형식 그대로: BVH, FBX(소품 FBX <이름>_Prop.fbx 함께), AMASS npz"}
# retlens.problems kinds cut by default: a foot under the floor and C3D marker gaps. Not self-collision: brief hand-
# to-hip touches would cut a walk into pieces too short to keep (자기 관통 보정 fixes those instead); not slip, swing
# foot or a joint resting at its limit, which a usable motion has here and there.
CUT_KINDS = ("penetration", "marker_gap")
QC_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}
TAKE_ORDER = (".bvh", ".fbx", ".npz", ".csv", ".pkl", ".c3d")  # one file per take and folder: the first of these
CUT_NAMES = {"qc": "QC 못 쓰는 프레임", "fall": "물리 넘어짐", "range": "범위 밖"}  # + retlens.problems.KINDS
HUMAN_WORKERS = max(1, min(4, (os.cpu_count() or 1) // 4))  # 사람 모션 only: files cut side by side (a Blender run each)


@dataclass
class CutOptions:
    """What 구간 잘라 내기 takes out of a motion. Spans are widened by pad_s on both sides; a fall takes
    fall_before_s before it to fall_after_s after it (the replay resets there); pieces shorter than min_piece_s
    (QC's shortest usable clip) are dropped."""
    qc: bool = True  # the frames QC cannot use (NaN, beyond a joint's limit or speed, fallen pose)
    kinds: tuple[str, ...] = CUT_KINDS  # retlens.problems kinds
    falls: bool = True  # the MuJoCo harness check's falls (with physics on)
    pad_s: float = 0.1
    min_piece_s: float = 1.0
    fall_before_s: float = 1.0
    fall_after_s: float = 0.25

    def describe(self) -> str:
        from .problems import KINDS

        what = (["QC 못 쓰는 프레임"] if self.qc else []) + [KINDS[k][0] for k in self.kinds if k in KINDS] + \
            ([f"넘어짐 {self.fall_before_s:g}초 전–{self.fall_after_s:g}초 뒤"] if self.falls else [])
        return f"{', '.join(what) or '없음'} (여유 {self.pad_s:g}초, {self.min_piece_s:g}초보다 짧은 조각은 뺌)"


@dataclass
class ExportOptions:
    qc: str = "WARN"  # the worst QC let in: PASS (PASS only), WARN (PASS and WARN) or FAIL (all)
    min_score: float | None = None  # 리타게팅 점수 at least this (None: any)
    allow_falls: bool = False  # keep motions that fell in the physics check (when falls are not cut out)
    cut: CutOptions | None = None  # 문제 구간 잘라 내기
    formats: tuple[str, ...] = ("npz",)
    labels: bool = True  # each motion's labels as <name>.labels.csv
    range_s: tuple[float, float] | None = None  # one motion: only this time range of it (seconds)
    trims: dict | None = None  # 트리밍 records {retlens.trims.key(file): (start_s, end_s)}: only that stretch of those
    only_trimmed: bool = False  # the motions without a record are left out


# ------------------------------------------------------------------ cutting
FRAME_EPS = 1e-2  # of a frame: a time this close to a frame is on it (cut_mask; 1e-3 was less than a 4-decimal time's error)


def cut_mask(frames: int, fps: float, spans: list[tuple[float, float, str]], pad_s: float = 0.0) -> np.ndarray:
    """(T,) bool: the frames inside any of the spans (start_s, end_s, kind), each widened by pad_s. A span
    holds the frames from start to before end (retlens.problems), so a frame is cut when start <= t < end."""
    m = np.zeros(frames, dtype=bool)
    for a, b, _k in spans:  # a time on a frame stays on it: times are kept rounded (to 6 decimals: 3e-5 of a frame
        # at 30 fps; a table written with 4: up to 6e-3 at 120 fps), so within FRAME_EPS of a frame is that frame (1e-6
        # lost a frame at about 2 edges in 3); a start between frames takes the frame after it (floor took the one before)
        i0 = max(0, int(np.ceil((a - pad_s) * fps - FRAME_EPS)))
        i1 = min(frames, int(np.ceil((b + pad_s) * fps - FRAME_EPS)))
        if i1 > i0:
            m[i0:i1] = True
    return m


def kept_ranges(mask: np.ndarray, fps: float, min_s: float) -> tuple[list[tuple[int, int]], int]:
    """([(first frame, frame after the last)] of the runs not cut that last min_s or longer, frames dropped as
    too short)."""
    keep = ~np.asarray(mask, dtype=bool)
    d = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
    runs = list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))
    need = int(np.ceil(min_s * fps - FRAME_EPS))
    out = [(a, b) for a, b in runs if b - a >= max(1, need)]
    return out, sum(b - a for a, b in runs) - sum(b - a for a, b in out)


def cut_spans(duration: float, cut: CutOptions, qc_bad=(), problems: dict | None = None, falls=()) -> list:
    """[(start_s, end_s, kind)] to take out of a motion by the cut options: QC frames that cannot be used ("qc"),
    the problem kinds asked for, and the time around each fall inside the motion ("fall")."""
    out = [(a, b, "qc") for a, b in qc_bad] if cut.qc else []
    for k in cut.kinds:
        out += [(a, b, k) for a, b in (problems or {}).get(k, ())]
    if cut.falls:
        out += [(t - cut.fall_before_s, t + cut.fall_after_s, "fall") for t in falls if 0.0 <= t <= duration]
    return sorted(out)


def qc_bad_spans(robot, limits) -> list[tuple[float, float]]:
    """Where QC's hard flags hold (frames it cannot use: NaN, a joint beyond its limit or speed, fallen pose),
    every frame counted (retlens.problems.spans without the shortest-run filter)."""
    from .problems import spans
    from .qc import QCConfig, check_robot

    return spans(check_robot(robot, QCConfig(), limits).hard_mask(), robot.fps, min_s=0.0)


def pieces(frames: int, fps: float, cut: CutOptions | None, spans: list, range_s=None, removed=(), splits=()) -> dict:
    """{"ranges": [(i0, i1)], "cut_s": seconds taken out by the spans (and range), "short_s": seconds dropped as
    pieces too short, "by_kind": {kind: seconds}} of a motion of `frames` frames. removed: (start_s, end_s) spans
    the user took out (타임라인 시간 잘라내기), exact like the range (no pad), not counted in cut_s. splits: times
    (s) where a piece is cut in two with nothing taken out (파일 나누기)."""
    spans = list(spans) if cut is not None else []
    cut_by = cut_mask(frames, fps, spans, cut.pad_s if cut is not None else 0.0)
    outside = cut_mask(frames, fps, [(float(a), float(b), "removed") for a, b in removed])
    lo, hi = 0.0, frames / fps
    if range_s is not None:  # the range itself is exact (no pad)
        lo, hi = max(0.0, float(range_s[0])), min(frames / fps, float(range_s[1]))
        if hi <= lo:
            raise ValueError(f"시간 범위가 비었습니다: {range_s[0]:g}–{range_s[1]:g}초 (모션 길이 {frames / fps:.2f}초)")
        outside |= cut_mask(frames, fps, [(-1.0, lo, "range"), (hi, frames / fps + 1.0, "range")])
    ranges, short = kept_ranges(cut_by | outside, fps, cut.min_piece_s if cut is not None else 0.0)
    if splits:
        at = sorted({int(round(float(t) * fps)) for t in splits})
        parts = []
        for i0, i1 in ranges:
            for f in at:
                if i0 < f < i1:
                    parts.append((i0, f))
                    i0 = f
            parts.append((i0, i1))
        ranges = parts
    by_kind: dict[str, float] = {}
    for a, b, k in spans:  # seconds per kind inside the range (before the pad; overlaps counted in each)
        by_kind[k] = round(by_kind.get(k, 0.0) + max(0.0, min(b, hi) - max(a, lo)), 3)
    return {"ranges": ranges, "cut_s": round(int((cut_by & ~outside).sum()) / fps, 3), "short_s": round(short / fps, 3),
            "by_kind": {k: v for k, v in by_kind.items() if v > 0}}


def slice_motion(m, i0: int, i1: int):
    """Frames i0 to before i1 of a robot motion, as a motion of its own (meta: where it was in the source)."""
    from .motion import RobotMotion

    meta = {**m.meta, "source_start_s": round(i0 / m.fps, 4), "source_end_s": round(i1 / m.fps, 4)}
    return RobotMotion(name=m.name, joint_names=list(m.joint_names), root_pos=m.root_pos[i0:i1].copy(),
                       root_quat=m.root_quat[i0:i1].copy(), dof_pos=m.dof_pos[i0:i1].copy(), fps=m.fps,
                       source=m.source, meta=meta)


def slice_labels(lab, start: float, end: float, path: str = "", fps: float = 0.0):
    """The segments of labels inside [start, end), cut at its ends and moved to start at 0. With the part's fps, a
    piece shorter than half a frame is left out: a neighbour's edge that only touches the part (the label's times and
    the file's frame times differ by about 1e-6 s, e.g. a BVH's Frame Time of 0.00833333 for 120 fps)."""
    from .motion_labels import MotionLabels, Segment

    least = 0.5 / fps if fps > 0 else 1e-6
    segs = []
    for s in lab.segments if lab is not None else []:
        a, b = max(s.start, start), min(s.end, end)
        if b - a > least:
            segs.append(Segment(s.label, a - start, b - start, s.track, s.name, s.note, s.color))
    return MotionLabels(path=path, segments=segs)


def label_seconds(lab) -> dict[str, float]:
    """{"track: label" (or the label): seconds} of labels."""
    out: dict[str, float] = {}
    for s in lab.segments if lab is not None else []:
        key = f"{s.track}: {s.label}" if s.track else s.label
        out[key] = round(out.get(key, 0.0) + max(0.0, s.end - s.start), 3)
    return out


def at_fps(m, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(root_pos, root_quat wxyz, dof_pos) of a robot motion at another frame rate: positions and joints linearly,
    the root's rotation by normalised lerp of neighbouring frames (close at these rates), over the same time span."""
    pos, quat, dof = np.asarray(m.root_pos, float), np.asarray(m.root_quat, float), np.asarray(m.dof_pos, float)
    T = len(pos)
    if T < 2 or abs(m.fps - fps) < 1e-3:
        return pos, quat, dof
    t = np.arange(0.0, (T - 1) / m.fps + 1e-9, 1.0 / fps)
    x = t * m.fps
    i0 = np.minimum(np.floor(x + 1e-9).astype(int), T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    b = np.clip(x - i0, 0.0, 1.0)[:, None]
    q0, q1 = quat[i0], quat[i1]
    q1 = np.where((np.sum(q0 * q1, axis=1) < 0)[:, None], -q1, q1)
    q = (1 - b) * q0 + b * q1
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return (1 - b) * pos[i0] + b * pos[i1], q, (1 - b) * dof[i0] + b * dof[i1]


def write_motion(m, base: str, formats=("npz",)) -> list[str]:
    """The motion as <base>.<format> for each format; the files written. The csv is at 30 fps (CSV_FPS: it has no
    fps of its own, and robot csv files are read at 30), resampled when the motion is at another rate."""
    os.makedirs(os.path.dirname(os.path.abspath(base)) or ".", exist_ok=True)
    out = []
    for fmt in formats:
        path = f"{base}.{fmt}"
        if fmt == "npz":
            m.save_npz(path)
        elif fmt == "csv":  # x y z qx qy qz qw, joints (the Unitree / LAFAN1 retarget csv)
            pos, quat, dof = at_fps(m, CSV_FPS)
            np.savetxt(path, np.hstack([pos, quat[:, [1, 2, 3, 0]], dof]), delimiter=",", fmt="%.6f")
        elif fmt == "pkl":
            from .retarget import save_gmr_pkl

            save_gmr_pkl(m, path)
        else:
            raise ValueError(f"모르는 형식: {fmt} (npz, csv, pkl)")
        out.append(os.path.abspath(path))
    return out


def piece_name(stem: str, i0: int, i1: int, frames: int, fps: float) -> str:
    """<stem> for the whole motion, <stem>_<start>-<end>s for a piece of it."""
    return stem if (i0, i1) == (0, frames) else f"{stem}_{i0 / fps:.2f}-{i1 / fps:.2f}s"


def sha256(path: str) -> str | None:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


# ------------------------------------------------------------------ file layout
def _folder_below(d: str) -> str:
    """A folder as a relative path, its drive or network share a folder of its own:
    C:\\mocap\\s01 -> C\\mocap\\s01, \\\\nas\\mocap\\s01 -> nas_mocap\\s01."""
    drive, rest = os.path.splitdrive(d)
    drive = drive.replace(":", "").strip("\\/").replace("\\", "_").replace("/", "_")
    return os.path.join(drive, rest.lstrip("\\/"))


def _real(folder: str, real: dict) -> str:
    """os.path.realpath of a folder, each folder resolved once (real: {folder: its real path})."""
    if folder not in real:
        real[folder] = os.path.realpath(folder)
    return real[folder]


def path_key(p: str, real: dict | None = None) -> str:
    """The key to compare paths by: the same for every spelling of one file or folder (case, a Windows 8.3 short
    name, a mapped or subst drive, a junction). real: {folder: its real path}, kept by a caller that keys many files
    of a few folders: a file is then resolved through its folder, its own name only when it may be a short name
    (X~1.BVH)."""
    p = os.path.abspath(p)
    d, name = os.path.split(p)
    if real is None or not name or "~" in name:
        return os.path.normcase(os.path.realpath(p))
    return os.path.normcase(os.path.join(_real(d, real), name))


def _inside(path: str, folder: str, real: dict | None = None) -> bool:
    """path is folder or below it, however either is spelled (path_key; False on other drives). With real (as
    path_key's), path is a file."""
    a = path_key(path, real)
    b = path_key(folder) if real is None else os.path.normcase(_real(os.path.abspath(folder), real))
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:
        return False


def relative_folders(files: list[str], inputs: list[str]) -> dict[str, str]:
    """{file: its folder below the inputs' common parent} ("." for that parent itself): a folder given keeps its own
    name (D:\\mocap\\s01 -> s01\\...), a file given is "."; from the drive on when the inputs are on different
    drives."""
    parents = [os.path.dirname(os.path.abspath(p)) for p in inputs] or [os.path.dirname(os.path.abspath(f)) for f in files]
    try:
        base = os.path.commonpath(parents)
    except ValueError:  # other drives or shares
        base = None
    out = {}
    for f in files:
        d = os.path.dirname(os.path.abspath(f))
        try:
            rel = os.path.relpath(d, base) if base is not None else _folder_below(d)
        except ValueError:
            rel = _folder_below(d)
        if rel.startswith(".."):  # a file outside every input given (it cannot be, but never write outside <out>)
            rel = _folder_below(d)
        out[f] = rel
    return out


def output_folders(files: list[str], inputs: list[str], out: str) -> dict[str, str]:
    """{file: the folder under <out> it goes to}: its folder below the inputs' common parent (relative_folders: a
    folder given keeps its own name: D:\\mocap\\s01 -> <out>\\s01\\...; a file given goes to <out>), from the drive on
    when the inputs are on different drives. Every folder is inside <out>."""
    root = os.path.abspath(out)
    folders = {}
    for f, rel in relative_folders(files, inputs).items():
        path = os.path.normpath(os.path.join(root, rel))
        if os.path.commonpath([os.path.normcase(path), os.path.normcase(root)]) != os.path.normcase(root):
            raise ValueError(f"내보낼 폴더 밖에 쓰게 됩니다: {path}")
        folders[f] = path
    return folders


def take_rank(path: str) -> int:
    """Where a file stands among the files of its take (TAKE_ORDER: the first one goes)."""
    ext = os.path.splitext(path)[1].lower()
    return TAKE_ORDER.index(ext) if ext in TAKE_ORDER else len(TAKE_ORDER)


def pick_takes(files: list[str]) -> tuple[list[str], dict[str, str]]:
    """(files to export, {file left out: the file of the same take exported}): of the files of one take in one
    folder (X.bvh, X.fbx, X_stageii.npz, X.c3d) the first of TAKE_ORDER goes (take_rank: the others in that order
    when it cannot be read)."""
    from .motion_labels import same_take

    groups: dict[tuple, list[str]] = {}
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        groups.setdefault((os.path.normcase(os.path.dirname(os.path.abspath(f))), same_take(stem).lower()), []).append(f)

    dropped = {}
    for group in groups.values():
        first = min(group, key=take_rank)
        for f in group:
            if f != first:
                dropped[f] = first
    keep = [f for f in files if f not in dropped]
    return keep, dropped


def previous_files(out: str) -> list[str]:
    """The files an earlier export into <out> wrote, as its manifest lists them (inside <out> only)."""
    root = os.path.abspath(out)
    try:
        with open(os.path.join(root, MANIFEST), encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(old, dict) or "retlens_export" not in old:
        return []
    listed = [os.path.join(root, MANIFEST), os.path.join(root, MANIFEST_CSV)]
    for c in old.get("clips") or []:
        listed += [os.path.join(root, p) for p in (c.get("files") or []) + [c.get("labels"), c.get("info")] if p]
        listed += [os.path.join(root, p) for p in [(c.get("physics") or {}).get("info")] if p]
    real: dict = {}
    return [p for p in map(os.path.normpath, listed) if _inside(p, root, real)]


def clean_previous(out: str, keep=()) -> list[str]:
    """Remove the files an earlier export into <out> wrote (as its manifest lists them, inside <out> only), so
    pieces of other settings do not stay; never one of `keep` (this export's source files and their label files,
    however their paths are spelled); the files removed."""
    real: dict = {}
    keep = {path_key(p, real) for p in keep}
    removed = []
    for p in previous_files(out):
        if path_key(p, real) in keep:
            continue
        if os.path.isfile(p):
            os.remove(p)
            removed.append(p)
    return removed


# ------------------------------------------------------------------ one motion
def export_motion(robot, out_dir: str, stem: str, *, labels=None, cut: CutOptions | None = None, qc_bad=(),
                  problems: dict | None = None, falls=(), range_s=None, formats=("npz",), info: dict | None = None,
                  limits=None, qc: str = "FAIL", source: str | None = None, fk=None, removed=(),
                  exact_name: bool = False, splits=(), names=None) -> dict:
    """구간 잘라 내보내기 of one robot motion into out_dir: the whole motion (or range_s of it), with cut the spans
    taken out and the rest in pieces; each piece kept when its QC is no worse than `qc` (with fk, an
    analysis.FootKinematics, QC as the window gives it: the balance check too). removed: (start_s, end_s) spans
    taken out as they are (the timeline's 시간 잘라내기). exact_name: a single piece is named `stem` itself (다른 이름으로
    저장), not <stem>_<start>-<end>s. splits: times where a piece is cut in two (파일 나누기). names: one file name per
    piece (in time order; raises when the count differs). info goes into each piece's <name>.json. Raises before writing anything when a
    file would replace the motion's source file (`source`, or robot.source, however the paths are spelled). Returns
    {"pieces": [...], "dropped": [...], "cut_s", "short_s", "by_kind"}; a piece written as csv also has "csv_fps"
    and "csv_frames" (the csv is at CSV_FPS)."""
    from .motion_labels import save_csv
    from .qc import QCConfig, add_balance_flags, check_robot

    T, fps = robot.num_frames, robot.fps
    spans = cut_spans(robot.duration, cut, qc_bad, problems, falls) if cut is not None else []
    plan = pieces(T, fps, cut, spans, range_s, removed, splits)
    given = list(names) if names is not None else None
    if given is not None and len(given) != len(plan["ranges"]):
        raise ValueError(f"파일 이름 {len(given)}개와 나눈 조각 {len(plan['ranges'])}개의 수가 다릅니다")
    order = {r: k for k, r in enumerate(plan["ranges"])}

    def piece(i0, i1):
        if given is not None:
            return given[order[(i0, i1)]]
        return stem if exact_name and len(plan["ranges"]) == 1 else piece_name(stem, i0, i1, T, fps)

    real: dict = {}  # the source by its real path and by its folder's (a file symlink: written through, or over)
    mine = {k for p in (source, robot.source) if p for k in (path_key(p), path_key(p, real))}
    for i0, i1 in plan["ranges"]:  # the whole motion keeps its name: never written over the file it came from
        base = os.path.join(out_dir, piece(i0, i1))
        names = [f"{base}.{fmt}" for fmt in formats] + [base + ".json"]
        for p in names + ([base + ".labels.csv"] if labels is not None else []):
            if path_key(p, real) in mine:
                raise ValueError(f"원본 파일을 덮어쓰게 됩니다: {os.path.abspath(p)} (원본 밖의 폴더를 고르세요)")
    written, dropped = [], []
    for i0, i1 in plan["ranges"]:
        part = slice_motion(robot, i0, i1)
        name = piece(i0, i1)
        part.name = name
        r = check_robot(part, QCConfig(), limits)
        if fk is not None and part.num_frames >= 2:  # standing with the CoM outside the feet (compare.compute_metrics)
            from .analysis import balance

            add_balance_flags(r, balance(part, fk)[2])
        entry = {"name": name, "start_s": round(i0 / fps, 4), "end_s": round(i1 / fps, 4),
                 "duration_s": round((i1 - i0) / fps, 4), "frames": i1 - i0, "fps": fps, "qc": r.status,
                 "qc_notes": "; ".join(r.notes)}
        if QC_RANK.get(r.status, 2) > QC_RANK.get(qc, 2):
            dropped.append({**entry, "reason": f"QC {r.status}" + (f" ({entry['qc_notes']})" if r.notes else "")})
            continue
        base = os.path.join(out_dir, name)
        entry["files"] = write_motion(part, base, formats)
        if "csv" in formats:  # its own rate and length (a 50 fps motion's csv is at 30)
            entry["csv_fps"], entry["csv_frames"] = CSV_FPS, len(at_fps(part, CSV_FPS)[0])
        if labels is not None:
            lab = slice_labels(labels, i0 / fps, i1 / fps, base + ".labels.csv", fps)
            if lab.segments:
                entry["labels"] = save_csv(lab, base + ".labels.csv")
                entry["label_seconds"] = label_seconds(lab)
        entry["info"] = base + ".json"
        with open(entry["info"], "w", encoding="utf-8") as f:
            # the file it came from (a human motion: the person's file, not its retarget cache), so a batch can measure
            # this piece as that part of it (retlens.batch.export_origin)
            json.dump({"retlens": __version__, "name": name, "source": os.path.abspath(source) if source else robot.source,
                       "source_start_s": entry["start_s"], "source_end_s": entry["end_s"], "fps": fps,
                       "frames": entry["frames"], "joint_names": list(robot.joint_names),
                       **({"csv_fps": entry["csv_fps"], "csv_frames": entry["csv_frames"]} if "csv_fps" in entry else {}),
                       "robot": robot.meta.get("robot_ident"), "qc": r.status,
                       "cut": asdict(cut) if cut is not None else None, "range_s": list(range_s) if range_s else None,
                       **({"removed_s": [[round(float(a), 4), round(float(b), 4)] for a, b in removed]} if removed else {}),
                       **({"splits_s": [round(float(t), 4) for t in splits]} if splits else {}),
                       **(info or {})}, f, ensure_ascii=False, indent=1, default=_json_default)
        written.append(entry)
    return {"pieces": written, "dropped": dropped, "cut_s": plan["cut_s"], "short_s": plan["short_s"],
            "by_kind": plan["by_kind"]}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ------------------------------------------------------------------ many motions
class _LeftOut(ValueError):
    """This motion is not one to write (its text is the manifest's reason), not an error."""


def _remove(paths) -> None:
    for p in paths:
        if p and os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass


class Exporter:
    """데이터셋 내보내기: the motions of folders through retlens.batch, the ones that pass written into <out>."""

    def __init__(self, batch_opts, opts: ExportOptions | None = None, out: str = ".", runner=None,
                 log: Callable | None = None):
        from .batch import Batch

        self.bopts = batch_opts
        self.opts = opts or ExportOptions()
        self.out = os.path.abspath(out)
        self.batch = runner or Batch(batch_opts, log=log)
        self.log = log or (lambda *_: None)
        o, known = self.opts, {**FORMATS, **SIM_FORMAT, **HUMAN_FORMAT}
        bad = [f for f in o.formats if f not in known]
        robot = [f for f in o.formats if f in FORMATS]
        if bad or not (robot or tuple(o.formats) == tuple(HUMAN_FORMAT)):
            raise ValueError(f"형식은 {', '.join((*FORMATS, *HUMAN_FORMAT))} 중에서 하나 이상 고릅니다(physics는 로봇 형식 옆에 "
                             f"더함): {', '.join(bad or o.formats) or '없음'}")
        if o.trims is not None and o.range_s is not None:
            raise ValueError("트리밍 기록과 시간 범위는 함께 쓰지 않습니다")
        # 사람 모션 alone with nothing to judge it by: the files are cut as they are, nothing retargeted
        self.human_only = (not robot and o.qc == "FAIL" and o.min_score is None and o.cut is None
                           and (o.allow_falls or not batch_opts.physics))
        if self.opts.qc not in QC_RANK:
            raise ValueError(f"QC 기준은 PASS, WARN, FAIL 중 하나입니다: {self.opts.qc}")

    def _range(self, path: str) -> tuple[float, float] | None:
        """The stretch of this file to write: its 트리밍 record, else ExportOptions.range_s (None: all of it)."""
        if self.opts.trims is None:
            return self.opts.range_s
        return self._trim(path)

    def _trim(self, path: str) -> tuple[float, float] | None:
        from .trims import key

        r = (self.opts.trims or {}).get(key(path))
        return (float(r[0]), float(r[1])) if r is not None else None

    def _reject(self, row: dict, rng=None) -> str | None:
        """Why a motion's row keeps it out (None: it goes on). rng: only this stretch of it is written."""
        o = self.opts
        if row.get("error"):
            return f"읽지 못함: {row['error']}"
        if o.min_score is not None and (row.get("retarget_score") is not None) and row["retarget_score"] < o.min_score:
            return f"리타게팅 점수 {row['retarget_score']:.0f} < {o.min_score:g}"
        if o.cut is None and rng is None and QC_RANK.get(row.get("qc"), 2) > QC_RANK[o.qc]:  # else: per piece
            return f"QC {row.get('qc')}" + (f" ({row['qc_notes']})" if row.get("qc_notes") else "")
        cut_falls = o.cut is not None and o.cut.falls
        falls, at = row.get("phys_falls"), row.get("phys_fall_times_s")
        if falls and rng is not None and isinstance(at, list) and len(at) >= falls:
            falls = sum(rng[0] <= t < rng[1] for t in at)  # those outside the stretch are not in it
        if falls and not o.allow_falls and not cut_falls:
            return f"물리 넘어짐 {falls}회"
        if row.get("phys_error") and not o.allow_falls:  # physics was asked for and could not say
            return f"물리 검사 실패: {row['phys_error']}"
        return None

    def run(self, inputs: list[str], progress: Callable[[int, int, str], None] | None = None,
            cancel: Callable[[], bool] | None = None) -> dict:
        """Export the motions under inputs (files or folders) into <out>; returns the manifest (also written as
        manifest.json and manifest.csv). progress(done, total, name) after each motion, cancel() before each (a
        stopped run writes the manifest of what it did, "stopped": true; so does a run interrupted by Ctrl+C,
        which then raises on). Raises before anything is removed or written when an input does not exist, there is
        no motion file, or a motion would be written into its own folder or another's it reads (over source and
        label files), however the paths are spelled (path_key: 8.3 short names, mapped drives, junctions). The
        files of <out> an earlier export wrote, and with <out> below an input folder everything in <out>, are not
        read as motions. A take is one motion: its first file of TAKE_ORDER, or when that cannot be read the next."""
        from .batch import motion_files
        from .motion_labels import candidates
        from .robot_profile import load as load_robot

        o = self.opts
        missing = [p for p in inputs if not os.path.exists(p)]
        if missing:
            raise ValueError(f"없는 파일·폴더: {', '.join(missing)}")
        real: dict = {}  # each folder resolved once (path_key)

        def folder_key(d):
            return os.path.normcase(_real(os.path.abspath(d), real))

        found, seen = [], set()
        for f in motion_files(inputs):  # each file once: a folder and one inside it, or a folder spelled two ways
            k = path_key(f, real)
            if k not in seen:
                seen.add(k)
                found.append(os.path.abspath(f))
        to = output_folders(found, inputs, self.out)
        old = {path_key(p, real) for p in previous_files(self.out)}
        given = [os.path.abspath(p) for p in inputs if _inside(p, self.out)]  # inputs in <out> (or it) are read
        files = [f for f in found if path_key(f, real) not in old  # an earlier export's own files
                 and (not _inside(f, self.out, real) or any(_inside(f, p, real) for p in given))]  # <out> below inputs
        src = {folder_key(os.path.dirname(f)) for f in files}
        mine = ([f for f in found if folder_key(to[f]) == folder_key(os.path.dirname(f))]
                or [f for f in files if folder_key(to[f]) in src])  # its own folder, or another source's
        if mine:
            raise ValueError(f"내보낼 폴더가 원본 폴더와 같습니다: {to[mine[0]]} (원본 모션과 라벨 파일을 덮어쓰게 "
                             "됩니다. 원본 밖의 폴더를 고르세요)")
        if not files:
            raise ValueError(f"모션 파일이 없습니다: {', '.join(inputs)}")
        if o.range_s is not None and len(files) != 1:
            raise ValueError("시간 범위는 모션 하나에만 씁니다")
        unrecorded = [f for f in files if self._trim(f) is None] if o.only_trimmed else []
        if o.only_trimmed:
            out_of = len(files)
            files = [f for f in files if self._trim(f) is not None]
            if not files:
                raise ValueError(f"트리밍을 기록한 모션이 없습니다 (모션 {out_of}개)")
        prof = None if self.human_only else load_robot(self.bopts.robot)
        joints = prof.joint_names() if prof is not None else []
        os.makedirs(self.out, exist_ok=True)
        removed = clean_previous(self.out, keep=files + [p for f in files for p in candidates(f)])
        keep, same = pick_takes(files)
        takes = {f: [f] for f in keep}  # {the take's first file: its files, the rest in TAKE_ORDER}
        for f in sorted(same, key=take_rank):
            takes[same[f]].append(f)
        if o.trims:  # the take's file with a record goes first (X.fbx recorded, X.bvh beside it not)
            takes = {t[0]: t for t in (sorted(t, key=lambda f: self._trim(f) is None) for t in takes.values())}
        clips, excluded, stopped, t0, k = [], [], False, time.time(), 0
        excluded += [{"source": os.path.abspath(f), "reason": "트리밍 기록 없음"} for f in unrecorded]
        ahead, pool = {}, None  # {a take's first file: its cutting, under way or waiting}
        if self.human_only and len(takes) > 1 and HUMAN_WORKERS > 1:
            pool = ThreadPoolExecutor(HUMAN_WORKERS, thread_name_prefix="cut")
        totals = {"source_s": 0.0, "cut_s": 0.0, "short_s": 0.0, "cut_by_kind": {}, "phys_errors": 0, "trimmed": 0,
                  "trimmed_s": 0.0}

        def human(f, result):
            clips.extend(result[0]["pieces"])
            totals["source_s"] += result[1]
            self._count_trim(totals, f, result[1])

        def finish_ahead():  # stopped: the ones not begun are dropped, those under way are waited for and listed
            late = [(f, job) for f, job in ahead.items() if not job.cancel()]
            ahead.clear()
            for f, job in late:
                try:
                    human(f, job.result())
                except Exception:  # its files are gone (_export_human)
                    pass

        try:
            if pool is not None and not (cancel is not None and cancel()):
                ahead.update((t[0], pool.submit(self._export_human, t[0], self._range(t[0]), to[t[0]]))
                             for t in takes.values())
            for take in takes.values():
                used = None  # (the take's file judged, whether it was written): the first that can be read
                for f in take:
                    if cancel is not None and cancel():
                        stopped = True
                        break
                    name = os.path.splitext(os.path.basename(f))[0]
                    try:
                        if used is not None:
                            excluded.append({"source": os.path.abspath(f), "reason": f"같은 촬영: "
                                             f"{os.path.basename(used[0])}" + ("로 내보냄" if used[1] else "을(를) 씀")})
                            continue
                        rng = self._range(f)
                        if self.human_only:
                            job = ahead.pop(f, None)
                            human(f, job.result() if job is not None else self._export_human(f, rng, to[f]))
                            used = (f, True)
                            continue
                        row = self.batch.process(f)
                        why = self._reject(row, rng)
                        if why:
                            excluded.append({"source": os.path.abspath(f), "reason": why})
                            if not row.get("error"):  # one that cannot be read: the take's next file is tried
                                used = (f, False)
                            continue
                        item, lab = self.batch.item_and_labels(f)
                        if list(item.robot.joint_names) != list(joints):
                            excluded.append({"source": os.path.abspath(f),
                                             "reason": f"다른 로봇의 모션 (관절 {len(item.robot.joint_names)}개, 이 로봇은 {len(joints)}개)"})
                            used = (f, False)
                            continue
                        totals["phys_errors"] += bool(row.get("phys_error"))  # let in by allow_falls, not checked
                        done = self._export_one(f, row, item, lab, to[f])
                        used = (f, bool(done["pieces"]))
                        for e in done["dropped"]:
                            excluded.append({"source": os.path.abspath(f), "piece": e["name"], "reason": e["reason"]})
                        if not done["pieces"]:
                            if not done["dropped"]:
                                excluded.append({"source": os.path.abspath(f),
                                                 "reason": f"남은 조각 없음 ({o.cut.min_piece_s:g}초보다 짧음)" if o.cut else "빈 모션"})
                            continue
                        clips += done["pieces"]
                        totals["source_s"] += item.robot.duration
                        self._count_trim(totals, f, item.robot.duration)
                        totals["cut_s"] += done["cut_s"]
                        totals["short_s"] += done["short_s"]
                        for kind, s in done["by_kind"].items():
                            totals["cut_by_kind"][kind] = round(totals["cut_by_kind"].get(kind, 0.0) + s, 3)
                    except _LeftOut as e:
                        excluded.append({"source": os.path.abspath(f), "reason": str(e)})
                    except Exception as e:  # one bad motion never stops the export (the take's next file is tried)
                        excluded.append({"source": os.path.abspath(f), "reason": f"내보내기 실패: {type(e).__name__}: {e}"})
                    finally:
                        k += 1
                        if progress is not None:
                            progress(k, len(files), name)
                if stopped:
                    finish_ahead()
                    break
        except BaseException:  # Ctrl+C: the manifest of what was written, so the next export removes it
            try:
                finish_ahead()
                self._write_manifest(self._manifest(inputs, prof, clips, excluded, totals, True, removed, len(files),
                                                    time.time() - t0))
            except Exception:
                pass
            raise
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
        manifest = self._manifest(inputs, prof, clips, excluded, totals, stopped, removed, len(files), time.time() - t0)
        self._write_manifest(manifest)
        return manifest

    def _count_trim(self, totals: dict, path: str, duration: float) -> None:
        r = self._trim(path)
        if r is not None:
            totals["trimmed"] += 1
            totals["trimmed_s"] += max(0.0, duration - (min(r[1], duration) - max(r[0], 0.0)))

    def _rel(self, p):
        return os.path.relpath(p, self.out).replace("\\", "/") if p else None

    def _session(self, folder: str) -> str:
        s = self._rel(folder)
        return "" if s == "." else s

    def _export_human(self, path: str, rng, folder: str) -> tuple[dict, float]:
        """사람 모션 only, nothing to judge it by: the person's own file (all of it, or rng of it) with its labels, no
        retargeting. ({"pieces": [clip]}, the motion's length in seconds)."""
        from . import human_export as hx
        from .compare import find_take, human_format, load_skeleton

        src = path
        if path.lower().endswith(".c3d"):  # only markers: the person is its take's solved motion
            src = find_take(path)
            if src is None:
                raise _LeftOut("C3D에는 마커만 있음 (같은 촬영의 BVH·FBX·AMASS가 없음)")
        elif human_format(path) is None:
            raise _LeftOut("사람 모션이 없는 로봇 모션 파일")
        human = load_skeleton(src, smpl_model_dir=self.bopts.smpl_model_dir)
        fps, n = human.fps, human.num_frames
        parts = hx.parts_from(n, fps, rng)
        if not parts:
            raise _LeftOut("남길 구간에 프레임이 없음")
        lab = self.batch.labels_for(path, human, fps, human.duration, src if src != path else None)[0] \
            if self.opts.labels else None
        sha, name = sha256(path), os.path.splitext(os.path.basename(path))[0]
        if self.opts.trims is None:  # a range of it: named as a robot clip of that range
            name = piece_name(name, round(parts[0][0] * fps), round(parts[0][1] * fps), n, fps)
        before = {p for p in hx.planned_files(human, folder, [name], lab is not None) if os.path.exists(p)}
        try:
            res = hx.save_human(human, folder, [name], parts, labels=lab, info={
                "source_sha256": sha, **({"trim_s": list(rng)} if self.opts.trims is not None and rng else {}),
                **({"motion_file": os.path.abspath(path)} if src != path else {})})
        except Exception:  # half of them written
            _remove(p for p in hx.planned_files(human, folder, [name], lab is not None) if p not in before)
            raise
        for e in res["pieces"]:
            e.update({"files": [self._rel(p) for p in e["files"]], "labels": self._rel(e.get("labels")),
                      "info": self._rel(e["info"]), "source": os.path.abspath(path), "source_sha256": sha,
                      "session": self._session(folder), "kind": "사람 모션",
                      "file_warnings": "; ".join(human.meta.get("warnings") or []) or None,
                      "objects": [ob.name for ob in human.objects or []]})
            if self.opts.trims is not None and rng:
                e["trim_s"] = list(rng)
        return res, float(human.duration)

    def _add_human(self, item, res: dict, folder: str, robot_formats) -> None:
        """사람 모션 beside the clips written: the person's own file cut on the same frames, under the same name (one
        json for both). A motion without a person it can write keeps its robot files, with human_note saying why; with
        no robot file asked for, it is left out."""
        from . import human_export as hx
        from .compare import measured_human

        human = measured_human(item)
        why = hx.why_not(human)
        if not why and hx.kind_of(human) == "amass" and "npz" in robot_formats:
            why = "AMASS 사람 모션(npz)은 로봇 npz와 이름이 같아 함께 쓸 수 없음 (형식을 하나만 고르세요)"
        if why:
            if not robot_formats:
                raise _LeftOut(why)
            for e in res["pieces"]:
                e["human_note"] = why
            return
        fps, names = item.robot.fps, [e["name"] for e in res["pieces"]]
        parts = [(round(e["start_s"] * fps) / fps, round(e["end_s"] * fps) / fps) for e in res["pieces"]]
        before = {p for p in hx.planned_files(human, folder, names) if os.path.exists(p)}
        try:
            done = hx.save_human(human, folder, names, parts, merge_json=True,
                                 avoid=[f for e in res["pieces"] for f in e["files"]])
        except Exception:
            _remove(p for p in hx.planned_files(human, folder, names) if p not in before)  # half of them written
            raise
        for e, h in zip(res["pieces"], done["pieces"]):
            e["files"] = e["files"] + h["files"]

    def _export_one(self, path: str, row: dict, item, lab, folder: str) -> dict:
        o, rng = self.opts, self._range(path)
        trimmed = o.trims is not None and rng is not None
        stem = os.path.splitext(os.path.basename(path))[0]
        sha = sha256(path)
        # phys_error: the physics check failed (kept with allow_falls: not checked); file_warnings: what the file's
        # reader left out (a second person's skeleton in an FBX)
        said = {"phys_falls": row.get("phys_falls"), "phys_error": row.get("phys_error"),
                "file_warnings": row.get("file_warnings")}
        per_piece = o.cut is not None or rng is not None  # the whole motion was judged by its row
        # the whole motion: its row's QC, the balance check too (measured on this robot motion: not again, seconds)
        whole = {} if per_piece or not row.get("qc") else {"qc": row["qc"], "qc_notes": row.get("qc_notes") or ""}
        info = {"retarget": item.retarget or None, "kind": item.kind, "source_sha256": sha,
                "source_qc": row.get("qc"), "retarget_score": row.get("retarget_score"), **said,
                **({"qc": whole["qc"]} if whole else {}), **({"trim_s": list(rng)} if trimmed else {})}
        fk, limits = self.batch._tools()
        problems = dict(row.get("problem_spans") or {})
        if row.get("phys_unreal_spans"):  # the MuJoCo harness check's: where a real robot could not do it
            problems["unreal"] = [tuple(s) for s in row["phys_unreal_spans"]]
        robot_formats = tuple(f for f in o.formats if f in FORMATS)
        res = export_motion(item.robot, folder, stem, labels=lab if o.labels else None, cut=o.cut,
                            qc_bad=row.get("qc_bad_spans") or [], problems=problems,
                            falls=row.get("phys_fall_times_s") or [], range_s=rng, formats=robot_formats,
                            info=info, limits=limits, qc=o.qc if per_piece else "FAIL", source=path,
                            fk=fk if per_piece else None, exact_name=trimmed)
        try:
            if "physics" in o.formats and res["pieces"]:  # 물리 값: each piece's part of the harness run
                from . import sim_export

                sim = self.batch.sim_file(item.robot)
                done = sim_export.save_parts(sim, folder, [e["name"] for e in res["pieces"]],
                                             [(e["start_s"], e["end_s"]) for e in res["pieces"]],
                                             info={"motion_source": os.path.abspath(path), "source_sha256": sha},
                                             avoid=[f for e in res["pieces"] for f in e["files"]])
                for e, d in zip(res["pieces"], done):
                    e["files"] = e["files"] + d["files"]
                    e["physics"] = {"info": d["info"], "ticks": d["ticks"], "realistic_pct": d["realistic_pct"],
                                    "unreal_s": d["unreal_s"], "falls": d["falls"]}
            if "human" in o.formats and res["pieces"]:
                self._add_human(item, res, folder, robot_formats)
        except Exception:  # the motion is left out: the files written for it above go too (no manifest lists them, so
            # a later export into this folder would never remove them)
            _remove(p for e in res["pieces"]
                    for p in {*e["files"], e.get("labels"), e.get("info"), (e.get("physics") or {}).get("info")})
            raise
        rel, session = self._rel, self._session(folder)
        for e in res["pieces"]:
            if trimmed:
                e["trim_s"] = list(rng)
            if e.get("physics"):
                e["physics"] = {**e["physics"], "info": rel(e["physics"]["info"])}
            e.update({"files": [rel(p) for p in e["files"]], "labels": rel(e.get("labels")), "info": rel(e.get("info")),
                      "source": os.path.abspath(path), "source_sha256": sha, "session": session,
                      "source_qc": row.get("qc"), "retarget_score": row.get("retarget_score"), **said, **whole,
                      "objects": row.get("object_names") or [], "kind": row.get("kind")})
        return res

    def _manifest(self, inputs, prof, clips, excluded, totals, stopped, removed, n_files, seconds) -> dict:
        o, b = self.opts, self.bopts
        reasons: dict[str, int] = {}
        for e in excluded:
            key = e["reason"].split(" (")[0].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
        out_s = sum(c["duration_s"] for c in clips)
        rates = sorted({c["fps"] for c in clips})
        return {
            "retlens_export": EXPORT_VERSION, "retlens": __version__,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stopped": stopped,
            "inputs": [os.path.abspath(p) for p in inputs],
            "robot": prof.ident if prof is not None else None,  # None: 사람 모션 only, nothing retargeted
            "joint_names": prof.joint_names() if prof is not None else [],
            "fps": rates[0] if len(rates) == 1 else rates or None,  # a list when the motions differ
            "csv_fps": CSV_FPS if "csv" in o.formats else None,  # the csv files' own rate, whatever the motions'
            "retarget": {"smooth_hz": b.smooth, "fps": b.fps, "foot_flat": b.foot_flat,
                         "swing_clearance_cm": b.swing_clearance_cm, "self_collision": b.self_collision,
                         "optimize": b.optimize} if prof is not None else None,
            "physics": b.physics, "label_rules": b.rules,
            "criteria": {"qc": o.qc, "min_score": o.min_score, "allow_falls": o.allow_falls},
            "cut": asdict(o.cut) if o.cut is not None else None,
            "cut_text": o.cut.describe() if o.cut is not None else None,
            "range_s": list(o.range_s) if o.range_s else None,
            "trims": {"only_trimmed": o.only_trimmed} if o.trims is not None else None,  # each clip's: trim_s
            "formats": list(o.formats), "format_notes": {f: {**FORMATS, **SIM_FORMAT, **HUMAN_FORMAT}.get(f)
                                                         for f in o.formats},
            "totals": {"motions": n_files, "exported_motions": len({c["source"] for c in clips}), "clips": len(clips),
                       "seconds": round(out_s, 3), "source_seconds": round(totals["source_s"], 3),
                       "cut_seconds": round(totals["cut_s"], 3), "short_seconds": round(totals["short_s"], 3),
                       "trimmed_motions": totals["trimmed"], "trimmed_seconds": round(totals["trimmed_s"], 3),
                       "human_missing": sum(bool(c.get("human_note")) for c in clips),
                       "cut_by_kind": totals["cut_by_kind"], "excluded": len(excluded), "excluded_by_reason": reasons,
                       # motions let in although their physics check failed (allow_falls): their falls not checked
                       # (nor cut out); the clips written of them carry phys_error
                       "phys_errors": totals.get("phys_errors", 0),
                       "seconds_taken": round(seconds, 1)},
            "previous_files_removed": len(removed),
            "clips": clips, "excluded": excluded,
        }

    def _write_manifest(self, manifest: dict) -> None:
        with open(os.path.join(self.out, MANIFEST), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=1, default=_json_default)
        write_manifest_csv(manifest, os.path.join(self.out, MANIFEST_CSV))


MANIFEST_COLUMNS = [("file", "파일"), ("session", "폴더"), ("duration_s", "길이 (s)"), ("frames", "프레임"),
                    ("fps", "fps"), ("start_s", "원본 시작 (s)"), ("end_s", "원본 끝 (s)"), ("qc", "QC"),
                    ("source_qc", "원본 QC"), ("retarget_score", "리타게팅 점수"), ("phys_falls", "원본 물리 넘어짐"),
                    ("phys_error", "물리 오류"), ("file_warnings", "파일 주의"),
                    ("labels", "라벨 파일"), ("label_names", "라벨"),
                    ("objects", "물체"), ("source", "원본 파일"), ("source_sha256", "원본 sha256")]


def write_manifest_csv(manifest: dict, path: str) -> str:
    """A line per written motion (UTF-8 with BOM: Excel reads the Korean): its first file, with that file's fps and
    frames (a csv's own: CSV_FPS)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([k for k, _t in MANIFEST_COLUMNS])
        for c in manifest["clips"]:
            row = {**c, "file": (c.get("files") or [""])[0], "label_names": "; ".join(c.get("label_seconds") or {}),
                   "objects": "; ".join(c.get("objects") or [])}
            if row["file"].lower().endswith(".csv") and c.get("csv_fps"):
                row.update(fps=c["csv_fps"], frames=c.get("csv_frames"))
            w.writerow(["" if row.get(k) is None else row.get(k) for k, _t in MANIFEST_COLUMNS])
    return path
