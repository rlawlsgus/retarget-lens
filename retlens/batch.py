"""데이터셋 일괄 처리: every motion file of a capture session (or several) retargeted, measured and summed up
in one row each, for a table to sort and filter (RetLens's 데이터셋 tab, retlens-cli batch).

    b = Batch(BatchOptions(physics=True, rules="my.rules.yaml"))
    rows = b.run(files, progress=lambda done, total, row: ..., cancel=lambda: False)

Per file: the retarget (cached like any retarget) with the corrections of the options, QC, 리타게팅 점수 and
what cost it the most, the foot / balance / quality metrics, the problem spans (retlens.problems: seconds per
kind), the objects captured with it (FBX; a C3D: its solved motion's) and how well the robot's hands meet them,
what the file's reader left out (file_warnings), a C3D's solved motion and its take warning, its labels (the label
file next to it, else 자동 라벨 by the options' rule file) and, with physics on, the MuJoCo harness check
(falls, the first fall's cause and the falls per cause (retlens/diagnosis.py), harness force, verdict). A file
that cannot be read gives a row with "error".

Rows are cached per file (path, size, modification time), a C3D's solved motion (compare.find_take: which file,
its size and modification time, its props), its label files (size, modification time) and options (retarget
corrections, physics with policy_replay.RESULT_VERSION, configs/physics.yaml's content and the G1 MuJoCo model file,
the rule file and its modification time), so a run that was stopped or a folder run again skips what is done. A
folder's label table (labels.csv / labels.json) is not in the key: a cached row's labels are read again from the
label files, so editing one row of the table does not make every row of the folder again. A row whose physics
check failed (phys_error) is not cached: it is tried again next time.

A robot motion RetLens saved (다른 이름으로 저장, 데이터셋 내보내기: <name>.npz with its <name>.json) whose JSON names the
human motion it came from (source, and where in it: source_start_s / source_end_s) is measured as that part of its
source: the source retargeted as the JSON says (cached), cut to those times and shown as the saved robot motion, so
its row has the 리타게팅 점수, 주된 감점, 자동 라벨 and props of what it holds (export_origin).

데이터 품질 (retlens.data_quality): every row of a retargeted human motion has 무결함 프레임 (good_frames_pct, the share of
frames passing the humanoid motion-data papers' criteria) and the share failing each criterion (bad_*_pct); totals()
sums them over all the rows' frames, the dataset's own number.

자동 보정 (auto_correct): instead of the options' corrections, each human motion gets its own 추천 보정
(retlens.correction_effect.measure_motion, as the 비교 tab's 보정 효과 picks it: the combinations of the corrections
on the cached retarget, 스윙 발 at the height that suits the motion, the one with the most 무결함 프레임, the simplest
within the noise). The row says which (correction, correction_why; correction_values: foot_flat,
swing_clearance_cm, self_collision, optimize), its 무결함 프레임 without corrections (good_frames_before_pct) and is
measured with it; an export writes the motion with it. Off, the key is as before it existed (rows made without it
stay).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable

from . import paths
from .data_quality import GOOD, KEYS as QUALITY

BATCH_VERSION = 6  # bump when a row's meaning changes (old cached rows are then computed again)
# 2: rows keep where the problems are (problem_spans, qc_bad_spans, phys_fall_times_s) for retlens.dataset
# 3: a C3D's solved motion is the one next to it (compare.find_take); label files and physics config in the key
# 4: a C3D's solved motion in the key and its objects in the row; take_warning, solved_motion, solved_elsewhere,
#    file_warnings, phys_torque_limits_missing; folder label tables read again for a cached row (not in the key)
# 5: a saved robot motion with its source named in its JSON is measured as that part of its source (export_origin)
# 6: 데이터 품질 (good_frames_pct, bad_*_pct; retlens.data_quality) and problem spans by its criteria

EXPORT_FOLDER = "retlens_export"  # the window's default folder for 로봇 모션 내보내기, below the motion's own folder

# (key, column title, format) of the table and the CSV, in order
COLUMNS = [
    ("name", "모션", "{}"), ("folder", "폴더", "{}"), ("duration_s", "길이 (s)", "{:.1f}"),
    ("trim", "트리밍 (s)", "{}"),  # the window's 트리밍 record (retlens.trims): the kept time, not measured here
    ("good_frames_pct", "무결함 프레임 (%)", "{:.0f}"), ("correction", "자동 보정", "{}"),
    ("good_frames_before_pct", "보정 전 무결함 프레임 (%)", "{:.0f}"), ("worst_problem", "가장 큰 문제", "{}"),
    ("bad_pose_pct", "자세 어긋남 (%)", "{:.1f}"), ("bad_joint_pct", "관절 한계 (%)", "{:.1f}"),
    ("bad_floating_pct", "발 뜸 (%)", "{:.1f}"), ("bad_penetration_pct", "바닥 뚫림 (%)", "{:.1f}"),
    ("bad_skating_pct", "발 미끄러짐 (%)", "{:.1f}"), ("bad_collision_pct", "몸 겹침 (%)", "{:.1f}"),
    ("qc", "QC", "{}"), ("problems_s", "문제 구간 (s)", "{:.1f}"),
    ("retarget_score", "리타게팅 점수", "{:.0f}"), ("main_loss", "주된 감점", "{}"),
    ("pose_err_deg", "자세 오차 (°)", "{:.1f}"), ("contact_mismatch_pct", "발 접촉 불일치 (%)", "{:.1f}"),
    ("swing_low_pct", "스윙 발 근접 (%)", "{:.1f}"),
    ("objects", "물체", "{}"), ("hand_obj_reach_pct", "물체 닿음 (%)", "{:.0f}"),
    ("labels", "라벨", "{}"), ("label_segments", "라벨 구간", "{}"),
    ("phys_falls", "물리 넘어짐", "{}"), ("phys_first_cause", "첫 넘어짐 원인", "{}"),
    ("phys_harness_pct", "보조 힘 (%)", "{:.0f}"), ("phys_realistic_pct", "현실과 가까움 (%)", "{:.0f}"), ("phys_ok", "물리 판정", "{}"), ("phys_error", "물리 오류", "{}"),
    ("kind", "종류", "{}"), ("error", "오류", "{}"), ("take_warning", "촬영 주의", "{}"), ("file_warnings", "파일 주의", "{}"),
    ("props_error", "물체 파일 오류", "{}"), ("file", "파일", "{}"),
]


@dataclass
class BatchOptions:
    robot: str = "unitree_g1"
    smooth: float = 6.0
    fps: float = 30.0
    csv_fps: float = 30.0
    smpl_model_dir: str | None = None
    foot_flat: bool = False
    swing_clearance_cm: float = 0.0
    self_collision: bool = False
    optimize: bool = False  # 품질 최적화 (retlens.quality_opt)
    physics: bool = False  # the MuJoCo harness check of every retarget (1-3 s per clip)
    rules: str | None = None  # 자동 라벨 rule file for motions without a label file next to them
    auto_correct: bool = False  # each human motion with its own 추천 보정, not the corrections above (~2 s a clip)


def motion_files(inputs: list[str]) -> list[str]:
    """Files as given; folders give the motion files under them (label files and SMPL-X shape files left out, and
    prop files a person FBX of the inputs draws with it: retlens.props.find_props). retlens_export folders below a
    folder are left out (robot copies of its motions: each take would count twice); one given is read."""
    from .compare import _walk, is_motion_file

    out, found = [], set()
    for p in inputs:
        if os.path.isdir(p):
            for root, entries in _walk(p):  # the listing's own file times: no stat call per csv
                below = os.path.relpath(root, p).split(os.sep)
                if any(part.lower() == EXPORT_FOLDER for part in below):
                    continue
                new = [e.path for e in entries if is_motion_file(e.path, e)]
                out += new
                found |= set(new)
        else:
            out.append(p)
    return _without_props(out, found)


def _without_props(files: list[str], found: set) -> list[str]:
    """files without those of `found` (found in folders, not given) that a person FBX of files uses as its props: a
    prop file one folder above its people, or next to a take variant (pick_001_slow.fbx + pick_001_Prop.fbx), which
    retlens.props.is_prop_file leaves in folder listings."""
    from .props import find_props, prop_head, take_names

    def key(f):
        return os.path.normcase(os.path.abspath(f))

    def head(f):
        return prop_head(os.path.splitext(os.path.basename(f))[0])

    fbx = [f for f in files if f.lower().endswith(".fbx")]
    named = {key(f) for f in fbx if f in found and head(f) is not None}
    if not named:
        return files
    heads = {head(f) for f in fbx if key(f) in named}
    # find_props only for people of those takes (it gives prop files named after one of the person's take_names):
    # each call lists the folders again, so asking every person of a large folder took minutes
    used = {key(p) for f in fbx if key(f) not in named and heads.intersection(take_names(f))
            for p in find_props(f)[0]}  # a prop file has no props
    return [f for f in files if key(f) not in (named & used)]


class Batch:
    def __init__(self, opts: BatchOptions | None = None, cache_dir: str | None = None, fk=None, limits=None,
                 log: Callable | None = None):
        """fk / limits: an analysis.FootKinematics and the robot's joint limits to reuse (made on first use)."""
        self.opts = opts or BatchOptions()
        self._picks: dict[str, dict] = {}  # 자동 보정: the pick of each file measured (path -> {"setting", ...})
        self.cache_dir = cache_dir or paths.cache_dir("batch")
        self._fk, self._limits = fk, limits
        self.log = log or (lambda *_: None)
        self._sim = None  # the MuJoCo harness sim, made once
        self._last = None  # (path, item, labels) of the motion measured last (retlens.dataset writes it next)
        self._library = None  # the motion folders' files by name (compare.library_files), listed once: C3D solves

    # ------------------------------------------------------------ cache
    def key(self, path: str) -> str:
        st = os.stat(path)
        o = asdict(self.opts)
        rules = o.pop("rules")
        o.pop("smpl_model_dir")
        auto = o.pop("auto_correct")  # off: the key as before 자동 보정 was there
        if not o["optimize"]:  # off: the key as before 품질 최적화 was there
            o.pop("optimize")
        # the rule file, and for a labeler its code and data files: editing them labels again
        if rules and os.path.isfile(rules):
            from . import autolabel

            rule_id = autolabel.rules_stamp(rules)
        else:
            rule_id = rules
        # the retargeting pipeline and the robot model's content: a row made by another pipeline or an
        # edited model is made again (as the retarget cache would retarget)
        from .compare import PIPELINE_VERSION
        from .robot_profile import load as load_robot

        prof = load_robot(self.opts.robot)
        o["robot"] = prof.digest
        def physics_ids():  # MuJoCo results that change meaning, an edited physics config (gains, fall rules) or
            # another G1 model make the physics rows again (only those)
            from . import policy_replay as pr

            ids = [pr.RESULT_VERSION, _content_id(paths.resource("configs", "physics.yaml"))]
            if prof.builtin:  # the G1 runs on GMT's model (another robot: its digest above)
                from .physics_runner import _file_id

                model = pr.gmt_paths()["model"]
                ids.append(_file_id(model) if os.path.isfile(model) else None)
            return ids

        if o["physics"]:
            o["physics"] = physics_ids()
        from .data_quality import VERSION as QUALITY
        from .quality_opt import VERSION as OPT
        from .retarget import CORRECTIONS_VERSION

        # the measure and the corrections a row was made with: put in the key only after they change from the
        # versions rows were first cached with (QUALITY 1, CORRECTIONS 2, OPT 1), so the rows made so far stay valid
        if QUALITY != 1:
            o["quality"] = QUALITY
        if not auto and CORRECTIONS_VERSION != 2 and (o.get("foot_flat") or o.get("swing_clearance_cm")
                                                       or o.get("self_collision")):
            o["corrections"] = CORRECTIONS_VERSION
        if not auto and OPT != 1 and o.get("optimize"):
            o["optimize_version"] = OPT
        if auto:  # the pick, not the corrections, makes the motion: the pick's rules and measure in the key
            from .correction_effect import PICK_VERSION

            for k in ("foot_flat", "swing_clearance_cm", "self_collision", "optimize"):
                o.pop(k, None)
            o["auto_correct"] = [PICK_VERSION, QUALITY, CORRECTIONS_VERSION, OPT]
        if prof.has_fingers():  # rows of robots whose fingers follow the person's (retlens.fingers)
            from .fingers import VERSION as FINGERS

            o["fingers"] = FINGERS
        parts = [BATCH_VERSION, PIPELINE_VERSION, os.path.abspath(path), st.st_size, st.st_mtime_ns, o, rule_id]
        from .compare import MARKER_EXT
        from .motion_labels import FOLDER_TABLES, candidates
        from .props import signature

        solve = None
        if path.lower().endswith(MARKER_EXT):  # a C3D's row is made from its solved motion: another solve (one put
            # beside it), or the same one exported again, makes it again
            solve = self.solved_motion(path)
            parts.append([solve, *_stat(solve)] if solve else None)
        # the label files next to it (and to a C3D's solve) (labels()): adding or editing one makes the row again. A
        # folder table is left out: a cached row reads its labels again (_labels_now), and one edited row of the table
        # would make every row of the folder again (the physics check too)
        labels = [[p, *_stat(p)] for p in candidates(path, also=[solve] if solve else ())
                  if os.path.basename(p).lower() not in FOLDER_TABLES and os.path.isfile(p)]
        if labels:
            parts.append(labels)
        origin = export_origin(path)
        if origin is not None:  # a saved robot motion measured as part of its source: its JSON and the source too
            parts.append([_stat(origin["json"]), origin["source"], *_stat(origin["source"])])
        for f in (path, solve, origin["source"] if origin else None):  # props of the take in a file of their own
            if f and f.lower().endswith(".fbx"):  # (retlens.props): only when there are some, so other files keep rows
                props = signature(f)
                if props:
                    parts.append(props)
        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()[:16]

    def solved_motion(self, path: str) -> str | None:
        """The solved motion a C3D's row is made from (compare.find_take, as compare.load_item picks it): the one
        beside it, else from the motion folders (listed once by this Batch). Beside it only the names find_take takes
        are looked for (case does not matter in Windows file names): a folder of many takes is not listed per C3D."""
        from .compare import find_take, library_files

        base = os.path.splitext(os.path.abspath(path))[0]
        # in a folder listing's order (two AMASS fits: _poses first, as find_take finds them in a listing)
        beside = [f for f in (base + e for e in (".bvh", ".fbx", "_poses.npz", "_stageii.npz")) if os.path.isfile(f)]
        solve = find_take(path, beside)
        if solve is None:  # find_take prefers the C3D's own folder: only when nothing is there, the library
            if self._library is None:
                self._library = _by_name(f for fs in library_files().values() for f in fs)
            stem = os.path.basename(base).lower()
            solve = find_take(path, [f for _i, f in sorted(x for n in (stem, f"{stem}_stageii", f"{stem}_poses")
                                                            for x in self._library.get(n, ()))])
        return solve

    def _cache_file(self, path: str) -> str:
        stem = os.path.splitext(os.path.basename(path))[0][:48]
        return os.path.join(self.cache_dir, f"{stem}-{self.key(path)}.json")

    def cached(self, path: str) -> dict | None:
        """The row of this file and these options from the cache (labels read again: _labels_now); None if none."""
        try:
            cache = self._cache_file(path)
        except (OSError, ValueError):
            return None
        return self._from_cache(path, cache)

    def _from_cache(self, path: str, cache: str) -> dict | None:
        try:
            with open(cache, encoding="utf-8") as f:
                row = json.load(f)
        except (OSError, ValueError):
            return None
        return self._labels_now(path, row)

    def _labels_now(self, path: str, row: dict) -> dict | None:
        """A cached row with its labels read again from the label files (a folder table is not in the key); None when
        only the motion can give them (자동 라벨, now that the folder table has no rows for it)."""
        from . import motion_labels

        fps, dur = row.get("fps"), row.get("duration_s")
        if not fps or dur is None:
            return row
        dur = round(dur * fps) / fps  # frames / fps, as measured (duration_s is rounded)
        solved = row.get("solved_motion")
        lab = motion_labels.load_for(path, fps, dur, also=[solved] if solved else ())
        if lab is not None and not lab.error:
            source = "file"
        elif row.get("labels") == "auto":  # still no label file: its 자동 라벨 stand (the rule file is in the key)
            return row
        elif row.get("labels") == "file" and self.opts.rules:  # the table's rows for it went: 자동 라벨 now
            return None
        else:
            lab, source = None, None
        return {**{k: v for k, v in row.items() if k != "label_seconds"}, **_label_fields(lab, source, dur)}

    # ------------------------------------------------------------ one file
    def _tools(self):
        if self._fk is None:
            from .analysis import FootKinematics

            self._fk = FootKinematics(self.opts.robot)
        if self._limits is None:  # the robot's own limits (its URDF's where it has one, as the window's)
            from .robot_profile import load as load_robot

            self._limits = load_robot(self.opts.robot).limits()
        return self._fk, self._limits

    def process(self, path: str) -> dict:
        """The row of one file: from the cache when this file and these options were done before. The cache file is
        named before the file is measured: a label file saved meanwhile makes the row again next time."""
        try:
            cache = self._cache_file(path)
        except (OSError, ValueError):  # e.g. a file that is gone: its row is an error, not kept
            cache = None
        row = self._from_cache(path, cache) if cache else None
        if row is not None:
            return {**row, "cached": True}
        t0 = time.time()
        try:
            row = self._measure(path)
        except Exception as e:  # one bad file never stops the batch
            row = {"error": f"{type(e).__name__}: {e}"}
        row = {"file": os.path.abspath(path), "folder": os.path.basename(os.path.dirname(os.path.abspath(path))),
               "name": os.path.splitext(os.path.basename(path))[0], **row, "seconds_taken": round(time.time() - t0, 2)}
        failed = any(k in row for k in ("error", "phys_error", "phys_diagnosis_error", "props_error"))
        if cache and not failed:  # failures are tried again next time (a missing Blender, a file being written, a
            # physics check, a fall diagnosis or a prop file that failed)
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(row, f, ensure_ascii=False)
        return {**row, "cached": False}

    def load_item(self, path: str):
        """The motion as the options make it (a human one retargeted with their corrections, or with its own 추천 보정
        under 자동 보정; cached); a saved robot motion whose JSON names its source: that part of the source
        (load_export)."""
        origin = export_origin(path)
        if origin is not None:
            return self.load_export(path, origin)
        o = self.opts
        if not o.auto_correct:
            return self._load(path, o.foot_flat, o.swing_clearance_cm, o.self_collision, o.optimize)
        base = self._load(path, False, 0.0, False)
        if not base.retarget:  # a robot motion: nothing to correct
            return base
        key = os.path.normcase(os.path.abspath(path))
        if key not in self._picks:  # measured before (its cached row says which), else now
            row = self.cached(path) or {}
            values = row.get("correction_values")
            self._picks[key] = ({"setting": row.get("correction_setting"), "corrections": values}
                                if isinstance(values, list) and len(values) == 4 else self.recommend(path, base))
        corr = self._picks[key].get("corrections")
        if not corr or not any(corr):
            return base
        return self._load(path, bool(corr[0]), float(corr[1] or 0.0), bool(corr[2]), bool(corr[3]))

    def _load(self, path: str, foot_flat: bool, swing_clearance_cm: float, self_collision: bool,
              optimize: bool = False):
        from .compare import load_item

        o = self.opts
        return load_item(path, robot=o.robot, smooth=o.smooth, fps=o.fps, csv_fps=o.csv_fps, smpl_model_dir=o.smpl_model_dir,
                         swing_clearance=swing_clearance_cm / 100.0, foot_flat=foot_flat, self_collision=self_collision,
                         log=None, optimize=optimize)

    def recommend(self, path: str, base=None) -> dict:
        """자동 보정: this human motion's 추천 보정 (correction_effect.measure_motion: the default combinations, the
        most 무결함 프레임). {"setting", "corrections", "text", "excluded", "rows"}; setting None when no setting could be
        measured."""
        from . import correction_effect as ce
        from .compare import compute_metrics

        fk, limits = self._tools()

        def load(ff, sw, sc, opt):
            it = base if base is not None and not (ff or sw or sc or opt) else self._load(path, ff, sw, sc, opt)
            compute_metrics(it, fk, limits)
            return it

        rows, p = ce.measure_motion(os.path.basename(path), list(ce.DEFAULT), load)
        return {**p, "rows": [r for r in rows if r["setting"] != ce.PICK]}

    def load_export(self, path: str, origin: dict):
        """A saved robot motion as part of its source: the source retargeted as the JSON says (its corrections, the
        options' robot and rates), its human skeleton (and props) cut to source_start_s..source_end_s, and the saved
        robot motion itself as the robot (it has as many frames). Raises when the source no longer matches."""
        from .compare import Item, load_item
        from .io.robot import load_robot_npz

        o, r = self.opts, origin.get("retarget") or {}
        src = load_item(origin["source"], robot=o.robot, smooth=float(r.get("smooth_hz", o.smooth)), fps=o.fps,
                        csv_fps=o.csv_fps, smpl_model_dir=o.smpl_model_dir,
                        swing_clearance=float(r.get("swing_clearance_cm", 0.0) or 0.0) / 100.0,
                        foot_flat=bool(r.get("foot_flat", False)), self_collision=bool(r.get("self_collision", False)),
                        log=None, optimize=bool(r.get("optimize", False)))
        from .dataset import slice_motion
        from .robot_profile import load as load_robot, same_robot

        saved = load_robot_npz(path)
        t0, t1 = float(origin["start_s"]), float(origin["end_s"])
        if src.human is None or t1 > src.robot.duration + 1.0 / src.robot.fps:
            raise ValueError(f"원본이 저장할 때와 다릅니다({os.path.basename(origin['source'])}: "
                             f"{src.robot.duration:.2f}초, 저장한 구간 {t0:.2f}–{t1:.2f}초)")
        # the saved robot motion when it is of this robot (another robot's: that part retargeted for this one)
        i0 = int(round(t0 * src.robot.fps))
        if same_robot(saved.meta.get("robot_ident"), load_robot(o.robot).ident) and saved.fps == src.robot.fps:
            robot = saved
        else:
            robot = slice_motion(src.robot, i0, min(src.robot.num_frames, i0 + int(round((t1 - t0) * src.robot.fps))))
            robot.name, robot.source = saved.name, os.path.abspath(path)
        item = Item(label=os.path.splitext(os.path.basename(path))[0], source=os.path.abspath(path),
                    kind=f"{src.kind} · 원본 {t0:.2f}–{t1:.2f}s를 저장한 것", robot=robot,
                    human=cut_skeleton(src.human, t0, t0 + robot.duration),
                    # not the source's solved motion (a C3D's): its label files are on the whole take's times
                    info={**{k: v for k, v in src.info.items() if k != "solved_motion"},
                          "saved_from": origin["source"], "saved_range_s": [t0, t1]},
                    retarget=src.retarget)
        if src.solved_human is not None:
            item.solved_human = cut_skeleton(src.solved_human, t0, t0 + robot.duration)
        return item

    def labels(self, path: str, item):
        """(labels, "file" | "auto" | None): the label file next to the motion, else 자동 라벨 by the options'
        rule file (a human skeleton only)."""
        return self.labels_for(path, item.human, item.robot.fps, item.robot.duration, item.info.get("solved_motion"))

    def labels_for(self, path: str, human, fps: float, duration: float, solved: str | None = None):
        """labels() of a file by its human motion (None: a robot's), without a robot."""
        from . import motion_labels

        lab = motion_labels.load_for(path, fps, duration, also=[solved] if solved else ())
        if lab is not None and not lab.error:
            return lab, "file"
        if self.opts.rules and human is not None and human.kind == "skeleton":
            from . import autolabel

            lab = autolabel.label_motion(human, self.opts.rules, duration)
            if not lab.error:
                return lab, "auto"
        return None, None

    def item_and_labels(self, path: str):
        """(motion, labels) of a file: the ones just measured when it was the last, else loaded (cached)."""
        last = self._last
        if last is not None and os.path.normcase(last[0]) == os.path.normcase(os.path.abspath(path)):
            return last[1], last[2]
        item = self.load_item(path)
        return item, self.labels(path, item)[0]

    def _measure(self, path: str) -> dict:
        from .compare import compute_metrics, file_warnings, measured_human
        from .dataset import qc_bad_spans
        from .problems import KINDS
        from .retarget_quality import SCORE_LABELS

        if not os.path.exists(path):
            raise FileNotFoundError("없는 파일·폴더입니다")
        fk, limits = self._tools()
        item = self.load_item(path)
        compute_metrics(item, fk, limits)
        m = item.metrics
        lost = (m.get("_quality") or {}).get("score_lost") or {}
        worst = max(lost.items(), key=lambda kv: kv[1])[0] if lost else None
        probs = {k: round(sum(b - a for a, b in sp), 2) for k, sp in (m.get("_problems") or {}).items()}
        longest = max(probs.items(), key=lambda kv: kv[1])[0] if probs else None
        h = measured_human(item)  # a C3D: its solved skeleton's objects, which its hand-object numbers measure
        objs = h.objects if h is not None else []
        prop_errors = [f"{os.path.basename(e['file'])}: {e['error']}"  # (a broken shape file is in the cache key)
                       for e in (h.meta.get("props") or [] if h is not None else []) if e.get("error")]
        c3d = item.info.get("c3d") or {}
        tlm = m.get("phys_torque_limits_missing")  # a MuJoCo result's joints without a torque limit (not judged)
        row = {"kind": item.kind, "duration_s": round(item.robot.duration, 3), "fps": item.robot.fps,
               # where (retlens.dataset cuts these out): problem spans by kind, QC frames it cannot use
               "problem_spans": {k: [list(s) for s in sp] for k, sp in (m.get("_problems") or {}).items()},
               "qc_bad_spans": [list(s) for s in qc_bad_spans(item.robot, limits)],
               "retarget_score": m.get("retarget_score"), "grade": m.get("retarget_grade"),
               "qc": m.get("qc"), "qc_notes": m.get("qc_notes") or "",
               "main_loss": SCORE_LABELS.get(worst, worst) if worst else None, "score_lost": lost,
               "problems_s": round(sum(probs.values()), 2), "problem_seconds": probs,
               "worst_problem": _worst_problem(m) or (KINDS[longest][0] if longest in KINDS else None),
               "objects": len(objs), "object_names": [ob.name for ob in objs], "retarget": item.retarget or None,
               # a C3D: the solve its robot is retargeted from, not beside it (found in a motion folder), likely
               # another take (its markers far from the solve's pelvis)
               "solved_motion": item.info.get("solved_motion"), "solved_elsewhere": c3d.get("solved_elsewhere") or None,
               "take_warning": c3d.get("take_warning") or None,
               # what the file's reader left out (e.g. a second person's skeleton in an FBX: compare.file_warnings)
               "file_warnings": "; ".join(file_warnings(item)) or None,
               "phys_torque_limits_missing": int(tlm) if tlm else None}
        if prop_errors:  # a prop file that could not be read: the row is made again next time (process)
            row["props_error"] = "; ".join(prop_errors)
        for k in (GOOD, *QUALITY.values(), "pose_err_deg", "contact_mismatch_pct", "joint_limit_pct",
                  "self_collision_pct", "planted_slip_pct", "penetration_pct", "swing_low_pct", "static_unbalanced_pct",
                  "hand_obj_reach_pct", "hand_obj_err_cm", "hand_obj_contact_s"):
            v = m.get(k)
            row[k] = None if v is None or v != v else round(float(v), 3)  # NaN -> None (JSON)
        lab, source = self.labels(path, item)
        row.update(_label_fields(lab, source, item.robot.duration))
        pick = self._picks.get(os.path.normcase(os.path.abspath(path))) if self.opts.auto_correct else None
        if pick is not None:
            row.update(_correction_fields(pick))
        if self.opts.physics:
            row.update(self._physics(item.robot))
        self._last = (os.path.abspath(path), item, lab)
        return row

    def _physics_problem(self) -> str | None:
        """Why the MuJoCo harness check cannot run here, as the window says it (the G1's model: install GMT)."""
        if self._sim is not None:
            return None
        from .policy_runner import problem

        return problem("harness", robot=self.opts.robot) or None

    def policy_cache(self) -> str:
        """Where MuJoCo results are kept: beside this cache ("policy"), so the default is the window's (physics mode
        and 일괄 처리 share their runs, retlens.policy_runner.result_key)."""
        return os.path.join(os.path.dirname(os.path.abspath(self.cache_dir)), "policy")

    def sim_file(self, robot) -> str:
        """The MuJoCo harness result file of a robot motion (retlens.policy_replay.save_result: the simulated pose and
        its 50 Hz signals), from the shared cache or run now."""
        from . import policy_runner as prn

        path = prn.result_path(self.policy_cache(), robot, "harness", prn.result_key(robot, "harness", self.opts.robot))
        if not prn.complete(path):
            self._run_harness(robot, path)
        return path

    def _run_harness(self, robot, path: str | None = None):
        """One MuJoCo harness run (retlens.policy_replay "harness") of a robot motion, saved to path when given (and
        the run recorded its signals)."""
        from . import policy_replay as pr
        from .robot_profile import load as load_robot

        prof = load_robot(self.opts.robot)
        if self._sim is None:  # the G1 on GMT's model; another robot on its own (policy_replay.RobotSim)
            self._sim = pr.G1Sim(pr.gmt_paths()["model"], "harness") if prof.builtin else pr.RobotSim(self.opts.robot, "harness")
        ref = pr.Reference.from_motion(robot, joints=None if prof.builtin else self._sim.joint_names)
        res = pr.run(self._sim, ref, hold_s=1.0)
        if path and getattr(res, "signals", None):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            from .policy_runner import MODEL_TEXT

            model = self._sim.model_text() if isinstance(self._sim, pr.RobotSim) else MODEL_TEXT
            pr.save_result(res, path, list(robot.joint_names), {
                "controller_label": pr.LABELS["harness"], "model": model + ", robot self-collision off",
                "made_by": "RetLens 데이터셋 일괄 처리 (retlens/batch.py)"})
        return res

    def _physics_raw(self, robot) -> dict:
        """One MuJoCo harness run (retlens.policy_replay "harness") of a robot motion: its metrics, with "_unreal" (the
        spans a real robot could not do, retlens.sim_export.unreal_spans) and "_realistic_pct" when it recorded its
        signals. From the shared cache when the window or an earlier batch ran it."""
        from . import policy_replay as pr
        from . import policy_runner as prn
        from . import sim_export

        path = prn.result_path(self.policy_cache(), robot, "harness", prn.result_key(robot, "harness", self.opts.robot))
        if prn.complete(path):
            try:
                arrays, meta = sim_export.load(path)
                return {**meta["policy_replay"], "_unreal": sim_export.unreal_spans(arrays),
                        "_realistic_pct": (meta.get("signals") or {}).get("realistic_pct")}
            except Exception:  # an older result: run again
                pass
        res = self._run_harness(robot, path)
        m = dict(res.metrics)
        sig = getattr(res, "signals", None)
        if sig and "realistic" in sig:
            arrays = {**sig, "fps": 1.0 / pr.CONTROL_DT}
            m["_unreal"] = sim_export.unreal_spans(arrays)
            m["_realistic_pct"] = pr.realistic_summary(sig).get("realistic_pct")
        return m

    def _physics(self, robot) -> dict:
        """The MuJoCo harness check (retlens.policy_replay "harness") of the retarget."""
        why = self._physics_problem()
        if why:
            return {"phys_error": why}
        try:
            m = self._physics_raw(robot)
        except Exception as e:
            return {"phys_error": f"{type(e).__name__}: {e}"}
        from .compare import _issue_ko
        from .diagnosis import CAUSE_KO, cause_counts_text

        if m.get("fall_diagnosis_error"):
            self.log(f"MuJoCo fall diagnosis failed: {m['fall_diagnosis_error']}")
        pull = (m.get("harness_force_per_body_weight") or {}).get("mean")
        first = m.get("first_fall_cause")
        missing = m.get("torque_limits_missing")  # joints given 1000 N m: their torque saturation is not judged
        return {"phys_falls": m["falls"], "phys_fall_times_s": list(m.get("fall_times_s") or []),
                "phys_harness_pct": None if pull is None else round(100 * pull, 1),
                # where a real robot could not do it (too much harness, a fall around): 데이터셋 내보내기 cuts "unreal"
                "phys_realistic_pct": m.get("_realistic_pct"),
                "phys_unreal_spans": [list(s) for s in m.get("_unreal") or []],
                "phys_saturated_pct": round(100 * m["torque_saturated_ratio"], 1),
                "phys_torque_limits_missing": int(missing) if missing else None,
                "phys_ok": "통과" if m.get("consistent") else "; ".join(map(_issue_ko, m.get("issues", []))),
                # the falls inside the clip: the first one's cause, and how many per cause
                "phys_first_cause": CAUSE_KO.get(first, first) if first else None,
                "phys_fall_causes": cause_counts_text(m.get("fall_diagnosis") or []) or None,
                **({"phys_diagnosis_error": m["fall_diagnosis_error"]} if m.get("fall_diagnosis_error") else {})}

    # ------------------------------------------------------------ many files
    def run(self, files: list[str], progress: Callable[[int, int, dict], None] | None = None,
            cancel: Callable[[], bool] | None = None) -> list[dict]:
        """Rows of these files in order; progress(done, total, row) after each, cancel() checked before each
        (a stopped run returns the rows done so far; running it again picks up from the cache)."""
        rows = []
        for k, f in enumerate(files):
            if cancel is not None and cancel():
                break
            row = self.process(f)
            rows.append(row)
            if progress is not None:
                progress(k + 1, len(files), row)
        return rows


def good_share(rows: list[dict], key: str = "good_frames_pct") -> tuple[float | None, float, float]:
    """(무결함 프레임 % over all the rows' seconds together, good seconds, seconds measured) of the rows that have it
    (key good_frames_before_pct: without their 자동 보정)."""
    have = [r for r in rows if not r.get("error") and r.get(key) is not None and r.get("duration_s")]
    total = sum(r["duration_s"] for r in have)
    good = sum(r["duration_s"] * r[key] / 100.0 for r in have)
    return (100.0 * good / total if total else None), round(good, 2), round(total, 2)


def totals(rows: list[dict]) -> dict:
    """Counts and seconds of the rows: all, readable, with errors, 무결함 프레임 over all their seconds (and without
    자동 보정 where they have it), QC FAIL / WARN, physics falls (and the rows per first fall cause, {Korean cause:
    rows}, the most common first), physics checks that failed, labelled."""
    ok = [r for r in rows if not r.get("error")]
    first = Counter(r["phys_first_cause"] for r in ok if r.get("phys_first_cause"))
    good, good_s, measured_s = good_share(ok)
    corrected = [r for r in ok if r.get("good_frames_before_pct") is not None]
    before = good_share(corrected, "good_frames_before_pct")[0]
    after = good_share(corrected)[0]
    return {"motions": len(rows), "read": len(ok), "errors": len(rows) - len(ok),
            "total_s": round(sum(r.get("duration_s") or 0.0 for r in ok), 2),
            "good_frames_pct": None if good is None else round(good, 1), "good_s": good_s, "quality_s": measured_s,
            "corrected": len(corrected),
            "good_frames_before_pct": None if before is None else round(before, 1),
            "good_frames_after_pct": None if after is None else round(after, 1),
            "qc_fail": sum(r.get("qc") == "FAIL" for r in ok), "qc_warn": sum(r.get("qc") == "WARN" for r in ok),
            "with_falls": sum(bool(r.get("phys_falls")) for r in ok), "first_fall_causes": dict(first.most_common()),
            "phys_errors": sum(bool(r.get("phys_error")) for r in ok),
            "labelled": sum(bool(r.get("labels")) for r in ok), "with_objects": sum(bool(r.get("objects")) for r in ok)}


def _correction_fields(pick: dict) -> dict:
    """A row's 자동 보정 columns: which correction its motion has, its 무결함 프레임 without corrections, why."""
    from . import correction_effect as ce
    from .data_quality import GOOD

    s = pick.get("setting")
    if s is None:
        return {"correction": "재지 못함", "correction_setting": None, "correction_values": None}
    by = {r["setting"]: r for r in pick.get("rows") or () if not r.get("error")}
    none, mine = by.get("none") or {}, by.get(s) or {}
    if s == "none":
        why = f"무결함 프레임을 {ce.PICK_NOISE:g}%p 넘게 늘리는 보정이 없음"
    else:
        why = f"무결함 프레임 {ce.pct(none.get(GOOD))} → {ce.pct(mine.get(GOOD))}"
        fewer, more = ce.problem_changes(none, mine)
        if fewer:
            why += "; 줄어든 문제: " + ", ".join(fewer)
        if more:
            why += "; 늘어난 문제: " + ", ".join(more)
    excluded = pick.get("excluded") or {}
    if excluded:
        why += "; 손이 물체에서 멀어져 뺌: " + ", ".join(f"{(by.get(k) or {}).get('text') or ce.SETTING_KO[k]}({v})"
                                                 for k, v in excluded.items())
    before = none.get(GOOD)
    values = pick.get("corrections") or mine.get("corrections") or list(ce.CORRECTIONS[s])
    return {"correction": pick.get("text") or mine.get("text") or ce.SETTING_KO[s], "correction_setting": s,
            "correction_values": [bool(values[0]), float(values[1] or 0.0), bool(values[2]), bool(values[3])],
            "good_frames_before_pct": None if before is None else round(float(before), 2), "correction_why": why}


def _worst_problem(m: dict) -> str | None:
    """The 데이터 품질 problem in the most frames ("바닥 뚫림 16%"), None without them or when none is above 0."""
    from .data_quality import CRITERIA, KEYS, fmt

    worst = max(((m.get(KEYS[k]) or 0.0, ko) for k, ko, *_ in CRITERIA), default=(0.0, None))
    return f"{worst[1]} {fmt(worst[0])}%" if worst[0] > 0 else None


def _label_fields(lab, source: str | None, duration: float) -> dict:
    """A row's labels: where they came from ("file" / "auto" / None), how many segments and, with labels, the seconds
    per label ("track: label" on a track; segments cut at the motion's end)."""
    out = {"labels": source, "label_segments": len(lab.segments) if source else None}
    if source:
        secs: dict[str, float] = {}
        for s in lab.segments:
            key = f"{s.track}: {s.label}" if s.track else s.label
            secs[key] = round(secs.get(key, 0.0) + max(0.0, min(s.end, duration) - s.start), 3)
        out["label_seconds"] = secs
    return out


def _by_name(files) -> dict:
    """{lower-case file name without its extension: [(place in the listing, path)]} of files."""
    out: dict = {}
    for i, f in enumerate(files):
        out.setdefault(os.path.splitext(os.path.basename(f).lower())[0], []).append((i, f))
    return out


def export_origin(path: str) -> dict | None:
    """What a robot motion RetLens saved came from, read from the <name>.json next to its <name>.npz: {"json",
    "source" (the human motion file, which is there), "start_s", "end_s", "retarget"}; None for any other file, or
    when the JSON names no human motion file that is there (an older save named the retarget cache). A relative
    "source" is from the json's folder (a folder shared without the saving PC's paths)."""
    if not path.lower().endswith(".npz"):
        return None
    js = os.path.splitext(path)[0] + ".json"
    try:
        with open(js, encoding="utf-8") as f:
            j = json.load(f)
    except (OSError, ValueError):
        return None
    from .compare import human_format, npz_keys

    src = j.get("source") if isinstance(j, dict) and j.get("retlens") else None
    if isinstance(src, str) and src and not os.path.isabs(src):
        src = os.path.join(os.path.dirname(os.path.abspath(js)), src)
    if not isinstance(src, str) or not src or not os.path.isfile(src):
        return None
    try:  # a person part RetLens cut (AMASS npz, its JSON names its source too) is a human motion of its own; a
        # robot saved from a C3D (source: the .c3d, its robot came from the solve) is measured as it was saved
        if "dof_pos" not in npz_keys(path) or human_format(src) is None:
            return None
    except (OSError, ValueError):
        return None
    try:
        t0, t1 = float(j["source_start_s"]), float(j["source_end_s"])
    except (KeyError, TypeError, ValueError):
        return None
    return {"json": js, "source": os.path.abspath(src), "start_s": t0, "end_s": t1,
            "retarget": j.get("retarget") if isinstance(j.get("retarget"), dict) else {}}


def cut_skeleton(h, t0: float, t1: float):
    """Frames of a human skeleton (and its objects) from t0 to before t1 seconds, as a skeleton of its own."""
    import dataclasses

    k0 = max(0, int(round(t0 * h.fps)))
    k1 = min(h.num_frames, max(k0 + 1, int(round(t1 * h.fps))))
    objs = [dataclasses.replace(ob, positions=ob.positions[k0:k1], rotations=ob.rotations[k0:k1]) for ob in h.objects]
    return dataclasses.replace(h, positions=h.positions[k0:k1],
                               rotations=h.rotations[k0:k1] if h.rotations is not None else None, objects=objs,
                               meta={**h.meta, "cut_s": [round(k0 / h.fps, 4), round(k1 / h.fps, 4)]})


def _stat(path: str) -> list:
    """[size, modification time (ns)] of a file, [None, None] when it is gone."""
    try:
        st = os.stat(path)
    except OSError:
        return [None, None]
    return [st.st_size, st.st_mtime_ns]


def _content_id(path: str) -> str | None:
    """sha1 of a file's bytes (None when it cannot be read)."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return None


def cell(row: dict, key: str, fmt: str) -> str:
    v = row.get(key)
    if v is None or v == "":
        return ""
    try:
        return fmt.format(v)
    except (ValueError, TypeError):
        return str(v)


def write_csv(rows: list[dict], path: str) -> str:
    """One line per row with the table's columns (UTF-8 with BOM: Excel reads the Korean). The 트리밍 column is
    the window's record, so it is left out when no row has one (a command-line batch)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    cols = [c for c in COLUMNS if c[0] != "trim" or any(r.get("trim") for r in rows)]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([title for _k, title, _f in cols])
        for r in rows:
            w.writerow([cell(r, k, fmt) for k, _t, fmt in cols])
    return os.path.abspath(path)
