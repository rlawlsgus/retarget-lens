"""What RetLens tells an AI (or any script): the motion scene as plain JSON-ready dicts.

Shared by the command line (tools/retlens_cli.py, retlens-cli.exe) and the local HTTP API of
a running RetLens (retlens/app/api_server.py). Both work on a MotionScene, the same object
the window draws, so every number matches what the window shows. The guide for AI agents is
.claude/skills/retlens/SKILL.md.

Motions are named by their label ("cmu_bvh/02_01": folder/file name, unique in a scene); an
index (0, 1, ...), a file name or its absolute path also works (find_item).
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from .. import cmu_labels, objects, paths, settings
from ..compare import Item, file_warnings, library_files, measured_human
from .scene import BALANCE, METRIC_DESC, METRIC_ROWS, MotionScene, SceneOptions, load_robot_drawing

API_VERSION = 1
APP = "RetLens"  # QSettings organisation / application (the editor's settings, Isaac EULA consent)
# metric keys (Item.metrics) -> the table label (METRIC_ROWS) and what it measures (METRIC_HELP)
METRIC_INFO = {key: {"label": label, "description": METRIC_DESC.get(label, "")} for label, key, _ in METRIC_ROWS
               if key is not None}


def jsonable(v):
    """numpy / nan / tuples -> JSON values (nan and inf -> None)."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def headless_scene(log=None, mesh_cell: float = 0.004, **opts) -> MotionScene:
    """A MotionScene without a window (the command line): its viser server only listens on
    127.0.0.1 and nothing connects; motions, metrics, comparisons and Isaac jobs work as in
    the window. Paths and tools come from 환경 설정; opts are more SceneOptions (smooth,
    foot_flat, swing_clearance_cm, self_collision, optimize)."""
    import socket

    import viser

    log = log or (lambda *_: None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    try:
        s = settings.load()
        opts = {"robot": settings.robot_spec(s), **opts}
        opts = SceneOptions(smpl_model_dir=settings.find_smpl(s).path or paths.smpl_model_dir(),
                            video_dir=settings.video_dir(s), **opts)
        return MotionScene(server, load_robot_drawing(opts.robot, opts.urdf, mesh_cell, log=log), opts, log=log)
    except BaseException:  # stopped now: left running, viser's exit message lands on stdout after the JSON
        server.stop()
        raise


class AmbiguousItem(KeyError):
    """A file name or path that several open motions share (the same file opened twice)."""


def path_key(path: str) -> str:
    """A path as the file it names, for comparing two: any slashes and case, 8.3 short names (C:\\Users\\ABCDEF~1)
    and links resolved (os.path.realpath; a part that does not exist stays as written)."""
    try:
        return os.path.normcase(os.path.realpath(path))
    except (OSError, ValueError):  # not a path a file can have (a NUL in it)
        return os.path.normcase(path)


def find_item(scene: MotionScene, key) -> Item:
    """A motion by label ("cmu_bvh/02_01"), index (0 / "0"), file name ("02_01.bvh") or absolute path (any
    slashes and case, long or 8.3 short names: path_key); AmbiguousItem when a file name or path fits several
    open motions."""
    items = list(scene.items)
    if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
        i = int(key)
        if 0 <= i < len(items):
            return items[i]
    hits = [it for it in items if key == it.label]  # labels are unique
    if not hits and isinstance(key, str):
        kp = path_key(key) if os.path.isabs(key) else None
        hits = [it for it in items if key == os.path.basename(it.source) or
                (kp is not None and kp == path_key(it.source))]
    if len(hits) > 1:  # the key as sent, in quotes (its repr doubles a path's backslashes)
        raise AmbiguousItem(f"'{key}' is several open motions: {[it.label for it in hits]}; give the label or index")
    if hits:
        return hits[0]
    raise KeyError(f"no motion '{key}'; open ones: {[it.label for it in items]}")


def falls_info(scene, shown, details: bool = True) -> list[dict]:
    """The falls of what is shown: time, first cause (Korean, the timeline's text; cause_id: retlens.diagnosis's id,
    None without a diagnosis), its onset, MuJoCo's fall rule, after the clip; details: the cause's numbers and the
    other conditions too."""
    out = []
    for (t, text), d in zip(scene.falls_of(shown), scene.fall_details(shown)):
        f = {"time_s": t, "cause": text, "cause_id": d["cause"], "onset_s": d["onset_s"], "rule": d["rule"],
             "after_clip": d["after_clip"]}
        if details:
            f.update(evidence=d["evidence"], others=[{"cause": c, "onset_s": o, "already_on": a, "since_s": s}
                                                     for c, o, a, s in d["others"]])
        if d["why_none"]:
            f["why_no_cause"] = d["why_none"]
        out.append(f)
    return out


def item_info(scene: MotionScene, item: Item, metrics: bool = True) -> dict:
    """One motion: what it is, its timing, QC, and (metrics=True) every measured value."""
    r, m = item.robot, item.metrics
    out = {
        "id": item.label, "index": scene.items.index(item) if item in scene.items else None, "kind": item.kind,
        "source": item.source, "cmu_description": cmu_labels.label_for(item.source) or None,
        "frames": r.num_frames, "fps": r.fps, "duration_s": r.duration, "offset_s": item.offset,
        "visible": item.visible, "color": list(item.color), "qc": m.get("qc"), "qc_notes": m.get("qc_notes") or "",
        "ik_position_residual": item.info.get("ik_position_residual"),
        "retarget": item.retarget or None,  # human inputs: smooth_hz, foot_flat, swing_clearance_cm, self_collision
    }
    if item.info.get("robot_mismatch"):  # a robot motion made for another robot (scene._check_robot)
        out["robot_mismatch"] = item.info["robot_mismatch"]
    if m.get("_quality"):  # retlens.retarget_quality: worst limbs, pinned joints, colliding parts, what cost points
        out["retarget_quality"] = m["_quality"]
    if item.info.get("foot_flat"):
        ff = item.info["foot_flat"]
        out["foot_flat"] = {k: ff.get(k) for k in ("frames_changed", "stance_pitch_deg", "stance_tilt_deg", "sole_lift_cm",
                                                   "leg_change_deg", "root_drop_cm", "two_feet_height_diff_cm")}
    if item.info.get("foot_reference"):  # T-pose formats: the feet levelled as the clip stands (retarget._canonical_feet)
        out["foot_reference"] = item.info["foot_reference"]
    if item.info.get("fingers"):  # a robot hand with jointed fingers following the person's (retlens.fingers)
        out["fingers"] = item.info["fingers"]
    if item.info.get("optimize"):  # 품질 최적화 (retlens.quality_opt)
        out["optimize"] = {k: v for k, v in item.info["optimize"].items()
                           if k in ("skipped", "frames", "iterations", "seconds", "max_joint_change_deg",
                                    "max_root_move_cm", "loss_before", "loss_after")}
    if item.info.get("self_collision"):  # 자기 관통 보정 (retarget.separate_self_collisions)
        sc = item.info["self_collision"]
        out["self_collision"] = {k: sc.get(k) for k in ("frames_changed", "frames_deeper_than_target",
                                                        "frames_deeper_than_3cm", "deepest_cm", "joint_change_deg",
                                                        "unresolved_pairs")}
    if item.info.get("c3d"):
        out["c3d"] = item.info["c3d"]
        out["solved_motion"] = item.info.get("solved_motion")
    warn = file_warnings(item)
    if warn:  # what the file reader left out, e.g. another person's skeleton in an FBX (retlens.io.fbx)
        out["warnings"] = warn
    # objects captured with the person (FBX props, retlens.objects): None = none; per object its kind, whether it
    # moves, the seconds a human hand touches it and the robot hand's mean distance meanwhile. A C3D's come from its
    # solved skeleton (its human part is the markers), as its metrics do
    human = measured_human(item)
    objs = human.objects if human is not None else []
    per = m.get("_objects")
    out["objects"] = (per if isinstance(per, list) else [objects.describe(o) for o in objs]) if objs else None
    if human is not None and human.meta.get("props"):  # the take's prop files (retlens.props)
        out["prop_files"] = human.meta["props"]
    # labelled time segments (retlens.motion_labels): None = no label file; "now" at the scene's time
    labels = item.labels  # read once: the window's threads may replace it meanwhile
    out["labels"] = labels.summary(scene.t - item.offset, segments=metrics) if labels is not None else None
    if out["labels"] is not None and hasattr(scene, "label_undo_text"):  # label editing (the window's undo history)
        undo, redo = scene.label_undo_text(item)
        out["labels"].update(unsaved_edits=labels.edited, undo=undo, redo=redo)
    if metrics and hasattr(scene, "label_definitions"):  # labels to pick from when editing: the 자동 라벨 rule files'
        defined, files = scene.label_definitions(item)
        if defined:
            out["label_definitions"] = {"files": files, "tracks": {lane: [d["label"] for d in ds]
                                                                    for lane, ds in defined.items()}}
    # where the problems are (retlens.problems; falls under "fall"), in motion time: {kind: [[start_s, end_s], ...]}
    out["problems"] = {k: [list(s) for s in sp] for k, sp in scene.problems(item).items()}
    if metrics:
        out["metrics"] = {k: v for k, v in m.items() if not k.startswith("_") and k not in ("qc", "qc_notes")}
    sim = scene.is_sim_result(item)  # a physics result file opened as it is: its own falls, made its own way
    if scene.physics_on or item.handles.get("phys") or sim:
        shown = scene.shown(item)
        balance, mode, assist = scene.balance, scene.mode_label(), scene.assist
        if sim:
            pol, iso = shown.info.get("policy_replay"), shown.info.get("physics", {})
            if pol:
                balance = pol.get("controller") or "pd"
                mode, assist = BALANCE.get(balance, balance), 1.0 if balance == "harness" else 0.0
            else:
                balance, assist = "isaac", float(iso.get("harness_scale", 1.0))
                mode = f"{BALANCE['isaac']} x{assist:g}"
        out["physics"] = {"state": scene.job_text(item), "balance": balance, "mode": mode, "assist": assist,
                          "source": "result_file" if sim else "physics_mode",
                          "result_ready": shown is not item or sim,
                          "falls": falls_info(scene, shown, metrics)}
        diags = (shown.info.get("policy_replay") or shown.info.get("physics") or {})
        out["physics"]["first_fall_cause"] = diags.get("first_fall_cause")
        if diags.get("fall_diagnosis_error"):
            out["physics"]["fall_diagnosis_error"] = diags["fall_diagnosis_error"]
        if shown is not item or sim:
            out["physics"]["metrics"] = {k: v for k, v in shown.metrics.items() if k.startswith("phys_")}
            if shown.info.get("policy_replay"):  # the MuJoCo result: pose + 50 Hz signals (retlens.sim_export)
                out["physics"]["result_file"] = os.path.abspath(shown.source)
    return jsonable(out)


def robot_info(scene: MotionScene) -> dict:
    """The robot the window retargets to and shows (환경 설정 > 로봇 모델; retlens.robot_profile)."""
    prof = scene.robot_profile
    out = {"name": prof.name, "builtin": prof.builtin, "model": prof.mjcf, "digest": prof.digest}
    try:
        p = prof.parts
        out.update({"dof": prof.model().nq - 7, "height_m": round(p.top_height, 3),
                    "standing_pelvis_m": round(p.standing_height, 3), "notes": list(p.notes)})
    except Exception as e:  # MuJoCo missing, or a model whose parts cannot be found
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def status(scene: MotionScene) -> dict:
    """The scene at a glance."""
    lo, hi = scene.time_range()
    c = scene.compare
    pair = scene.compare_pair()
    return jsonable({
        "app": "RetLens", "api_version": API_VERSION, "layout": paths.LAYOUT,
        "time_s": scene.t, "playing": scene.playing, "speed": scene.view.speed, "time_range_s": [lo, hi],
        "physics": {"on": scene.physics_on, "balance": scene.balance, "mode": scene.mode_label(),
                    "assist": scene.assist, "jobs": scene.jobs_summary() or None, "error": scene.phys_error or None},
        "compare": {"on": pair is not None, "a": c.ref.label if pair else None, "b": c.item.label if pair else None,
                    "heading": c.heading, "tol_cm": c.tol_cm},
        "retarget": scene.retarget_settings(),  # for the human motions opened next
        "robot": robot_info(scene),
        "motions": [item_info(scene, it, metrics=False) for it in list(scene.items)],
    })


def metrics_table(scene: MotionScene, ref: Item | None = None) -> dict:
    """The analysis table: per motion, every row of the window's 분석 table (RMSE against
    `ref`), plus what each row measures."""
    names, cols = scene.metric_table(ref)
    return jsonable({
        "reference": ref.label if ref else None, "rows": names,
        "motions": [{"id": it.label, "values": dict(zip(names, vals))} for it, vals in cols],
        "row_help": {n: METRIC_DESC.get(n, "") for n in names},
    })


def compare(scene: MotionScene, a: Item, b: Item, heading: bool = True, tol_cm: float = 3.0, worst: int = 5) -> dict:
    """겹쳐 비교 of B on A's pelvis (turns it on in the scene): per body region the mean / max
    deviation (cm), when the max happens and how much of the time it is beyond tol_cm, plus
    the moments where the whole body differs most."""
    scene.set_compare(on=True, ref=a, item=b, heading=heading, tol_cm=tol_cm)
    s = scene.compare_series()
    # tol_cm: the one used (set_compare keeps it at least 0.1); offsets_s: the two motions' time offsets (an
    # alignment's result): worst_moments are in timeline time, B's own time is time_s - offsets_s["b"]
    out = {"a": a.label, "b": b.label, "heading": heading, "tol_cm": scene.compare.tol_cm,
           "offsets_s": {"a": a.offset, "b": b.offset}, "frames": 0, "regions": [], "worst_moments": []}
    if s is None or not len(s["t"]):
        out["note"] = "the two motions never play at the same time (check their time offsets)"
        return jsonable(out)
    out["frames"] = len(s["t"])
    out["shared_time_s"] = [float(s["t"][0]), float(s["t"][-1])]
    out["regions"] = [{"region": r, "mean_cm": float(mean), "max_cm": float(mx), "max_at_s": float(at),
                       "beyond_tol_pct": float(pct)}
                      for r, mean, mx, at, pct in scene.compare_table()]
    order = np.argsort(-s["mean"])
    picked = []
    for k in order:  # the largest, at least 0.5 s apart
        if all(abs(s["t"][k] - s["t"][j]) >= 0.5 for j in picked):
            picked.append(int(k))
        if len(picked) >= worst:
            break
    out["worst_moments"] = [{"time_s": float(s["t"][k]), "mean_cm": float(s["mean"][k]),
                             "by_region_cm": {r: float(v[k]) for r, v in s["regions"].items()}} for k in picked]
    return jsonable(out)


def align(scene: MotionScene, ref: Item) -> dict:
    """기준에 시간 자동 정렬: every other motion's offset that best matches its legs to ref's."""
    notes = scene.auto_align(ref)
    return jsonable({"reference": ref.label, "notes": notes,
                     "offsets_s": {it.label: it.offset for it in list(scene.items)}})


def library(query: str | None = None, limit: int = 200) -> dict:
    """Motion files in the motion folders (환경 설정), with CMU descriptions; `query` matches
    file names and descriptions (e.g. "143_11", "walk")."""
    q = (query or "").strip().lower()
    files = []
    for folder, ps in library_files(settings.library_dirs()).items():
        for p in ps:
            label = cmu_labels.label_for(p)
            if q and q not in os.path.basename(p).lower() and q not in label.lower():
                continue
            files.append({"path": p, "folder": folder, "name": os.path.basename(p), "cmu_description": label or None})
    return {"query": query, "count": len(files), "files": files[:limit], "truncated": len(files) > limit}


def checks() -> dict:
    """환경 점검: what each feature needs and whether it is there."""
    from dataclasses import asdict

    return {"checks": [asdict(c) for c in settings.check_all()]}


def eula_accepted() -> bool:
    """Whether the user accepted NVIDIA's Isaac Sim licence in RetLens (needed for physics and
    videos). Only the user can accept it; tools never do it for them."""
    try:
        from PySide6.QtCore import QSettings

        return QSettings(APP, APP).value("isaac/eula_accepted", False, type=bool)
    except Exception:
        return False


def wait_jobs(scene: MotionScene, timeout_s: float = 900.0, poll_s: float = 1.0) -> bool:
    """Block until the Isaac and MuJoCo jobs are done (True) or the timeout passes (False)."""
    end = time.time() + timeout_s
    time.sleep(0.2)
    while time.time() < end:
        if not scene.jobs_busy():
            return True
        time.sleep(poll_s)
    return False
