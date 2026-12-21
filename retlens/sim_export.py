"""물리 값 저장: a MuJoCo physics result cut to the parts of a motion (다른 이름으로 저장, 데이터셋 내보내기,
retlens-cli physics --out), and where the simulation is not what a real robot would do.

A physics result (retlens.policy_replay.save_result, kept in the cache by retlens.policy_runner) holds the simulated
pose and, per 50 Hz tick, what the robot measured and did (policy_replay.SIGNAL_KEYS): joint velocities and torques,
the pelvis IMU, each foot's floor force, the harness's force and its share of the body weight, and "realistic" (the
harness within configs/physics.yaml report.assist_flag_ratio and no fall around: ticks a real robot could have
measured). The result starts at the motion's first frame (its t = 0) and runs on 1 s after its end.

Each part (start_s, end_s in motion time, as the robot and human files of the part have them) becomes
<name>_sim.npz with the result's ticks from start_s to before end_s, unchanged (a project robot npz at 50 fps plus the
signals; time_s from the part's start, source_time_s the result's), and <name>_sim.json: where it came from
("physics_result", "motion_source", "motion_start_s" / "motion_end_s"; not "source", so RetLens opens the file as the
simulated robot motion it is), the controller, the falls and the not realistic spans inside the part, and what each
array is. A tick lands in a part when its time is in [start_s, end_s) and in the clip (not the hold after it), so the
first one may come up to 20 ms after start_s (first_tick_s).

    SUFFIX                                    "_sim": <name>_sim.npz beside <name>.npz
    load(npz)                                 (arrays, json) of a physics result; raises without the signals
    unreal_spans(npz | arrays)                [(start_s, end_s)] inside the clip where "realistic" is False
    planned_files(out_dir, names)             what save_parts writes
    save_parts(npz, out_dir, names, parts, info=None, avoid=())
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import __version__, dataset
from . import policy_replay as pr
from .motion import RobotMotion

SUFFIX = "_sim"
POSE = ("root_pos", "root_quat_wxyz", "dof_pos")
PER_TICK = set(POSE) | {k for k, v in pr.SIGNAL_KEYS.items() if v.startswith("(N")}
TIME_EPS = 1e-6  # s: a part's bounds are frame times (1/30 s); ticks are 1/50 s
END_SLACK_S = 0.1  # a part may end this far after the clip's last tick (its last frame lasts a frame: n / fps)


def load(npz: str) -> tuple[dict, dict]:
    """(arrays, json) of a physics result file. Raises ValueError when it has no signals (made before RetLens
    0.16.0, or by Isaac): the physics mode computes it again."""
    with np.load(npz, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    try:
        with open(os.path.splitext(npz)[0] + ".json", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        meta = {}
    if "time_s" not in arrays or "realistic" not in arrays:
        raise ValueError(f"{os.path.basename(npz)}: 이 물리 결과에는 센서 값이 없습니다(예전 결과 또는 Isaac). MuJoCo 물리 "
                         "모드로 다시 계산하세요")
    return arrays, meta


def _fps(arrays: dict) -> float:
    return float(arrays["fps"]) if "fps" in arrays else 1.0 / pr.CONTROL_DT


def tick_times(arrays: dict) -> np.ndarray:
    """(N,) s of the ticks, exact (time_s is float32: off by 1e-4 s after ten minutes)."""
    fps = _fps(arrays)
    return np.round(np.asarray(arrays["time_s"], dtype=float) * fps) / fps


def unreal_spans(src, bridge_s: float = 0.1, min_s: float = 0.0) -> list[tuple[float, float]]:
    """[(start_s, end_s)] in motion time where a physics result is not realistic (the harness above its limit, a fall
    around), inside the clip only (not the hold after it). src: the result file or its arrays. Gaps up to bridge_s
    are bridged (retlens.problems.spans)."""
    from .problems import spans

    arrays = load(src)[0] if isinstance(src, str) else src
    if "realistic" not in arrays:
        return []
    bad = ~np.asarray(arrays["realistic"], dtype=bool)
    if "in_clip" in arrays:
        bad &= np.asarray(arrays["in_clip"], dtype=bool)
    return [(float(a), float(b)) for a, b in spans(bad, _fps(arrays), bridge_s=bridge_s, min_s=min_s)]


def planned_files(out_dir: str, names, labels: bool = False) -> list[str]:
    exts = (".npz", ".json") + ((".labels.csv",) if labels else ())
    return [os.path.join(out_dir, n + SUFFIX + ext) for n in names for ext in exts]


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_parts(npz: str, out_dir: str, names, parts, info: dict | None = None, avoid=(), labels=None) -> list[dict]:
    """Write <name>_sim.npz and <name>_sim.json of each part [(start_s, end_s)] of the physics result npz (see the
    module's docstring), and with labels (retlens.motion_labels.MotionLabels in motion time) the part's labels as
    <name>_sim.labels.csv (from the part's start, as RetLens finds them for the file). Never over the result itself
    or a file in avoid. Returns per part {name, start_s, end_s, ticks, files, info, labels?, realistic_pct, unreal_s,
    falls}. Raises ValueError (nothing written) when the result has no signals, a part reaches past it or gets no
    tick."""
    arrays, meta = load(npz)
    names, parts = list(names), [(float(a), float(b)) for a, b in parts]
    if len(names) != len(parts):
        raise ValueError(f"이름 수가 다릅니다({len(names)}개, 조각 {len(parts)}개)")
    t = tick_times(arrays)
    fps = _fps(arrays)
    n = len(t)
    clip = np.asarray(arrays.get("in_clip", np.ones(n, bool)), dtype=bool)
    end = float(t[clip][-1]) + 1.0 / fps if clip.any() else 0.0
    keep = [dataset.path_key(p) for p in (npz, os.path.splitext(npz)[0] + ".json", *avoid)]
    for f in planned_files(out_dir, names, labels is not None):
        if dataset.path_key(f) in keep:
            raise ValueError(f"{os.path.basename(f)}: 물리 결과나 같이 저장하는 파일을 덮어쓰게 됩니다. 다른 이름을 고르세요")
    picks = []
    for name, (a, b) in zip(names, parts):
        if b > end + END_SLACK_S:
            raise ValueError(f"{name}: 조각 끝 {b:.3f}초가 물리 결과({end:.3f}초)보다 깁니다. 다른 모션의 결과입니다")
        idx = np.flatnonzero((t >= a - TIME_EPS) & (t < b - TIME_EPS) & clip)  # not the hold after the clip
        if not len(idx):
            raise ValueError(f"{name}: {a:.3f}–{b:.3f}초에 물리 결과의 순간(1초 50번)이 없습니다. 더 긴 조각이 필요합니다")
        picks.append(idx)
    pol = meta.get("policy_replay") or {}
    falls = [float(x) for x in (pol.get("fall_times_s") or [])]
    joint_names = [str(x) for x in arrays["joint_names"]]
    unreal = unreal_spans(arrays)
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for name, (a, b), idx in zip(names, parts, picks):
        part = {k: (v[idx] if k in PER_TICK and getattr(v, "ndim", 0) >= 1 and len(v) == n else v)
                for k, v in arrays.items() if k not in ("fps", "joint_names", *POSE)}
        part["source_time_s"] = t[idx].astype(np.float64)
        part["time_s"] = np.round(t[idx] - a, 6).astype(np.float64)
        motion = RobotMotion(name=name + SUFFIX, joint_names=joint_names, root_pos=arrays["root_pos"][idx],
                             root_quat=arrays["root_quat_wxyz"][idx], dof_pos=arrays["dof_pos"][idx], fps=fps,
                             source=os.path.abspath(npz))
        path = os.path.join(out_dir, name + SUFFIX + ".npz")
        motion.save_npz(path, part)
        ok = np.asarray(part["realistic"], dtype=bool)
        spans = [(round(max(x, a) - a, 4), round(min(y, b) - a, 4)) for x, y in unreal if y > a and x < b]
        inside = [round(f - a, 3) for f in falls if a <= f < b]
        keys = {k: pr.SIGNAL_KEYS[k] for k in pr.SIGNAL_KEYS if k in part}
        keys["time_s"] = "(N,) s from the part's start (the motion's start_s here)"
        keys["source_time_s"] = "(N,) s in the physics result (from the motion's first frame)"
        doc = {
            "retlens": __version__, "name": name + SUFFIX, "kind": "물리 값 (MuJoCo)",
            "motion_source": (info or {}).get("motion_source") or meta.get("source") or meta.get("label"),
            "motion_start_s": round(a, 6), "motion_end_s": round(b, 6),
            "physics_result": os.path.abspath(npz),
            "controller": pol.get("controller"), "controller_label": meta.get("controller_label"),
            "model": meta.get("model"), "robot": meta.get("robot") or None,
            "fps": fps, "ticks": int(len(idx)), "first_tick_s": round(float(t[idx][0] - a), 6),
            "realistic_pct": round(100.0 * float(ok.mean()), 1),
            "assist_limit": _plain(arrays.get("assist_limit")),
            "unrealistic_spans_s": [list(s) for s in spans],
            "falls_s": inside,
            "signals": {"keys": keys, "imu": str(arrays.get("imu_site", ""))},
            **{k: v for k, v in (info or {}).items() if k != "motion_source"},
        }
        js = os.path.join(out_dir, name + SUFFIX + ".json")
        with open(js, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1, default=dataset._json_default)
        entry = {"name": name, "start_s": round(a, 4), "end_s": round(b, 4), "ticks": int(len(idx)),
                 "files": [path], "info": js, "realistic_pct": doc["realistic_pct"],
                 "unreal_s": round(sum(y - x for x, y in spans), 3), "falls": len(inside)}
        if labels is not None:
            from .motion_labels import save_csv

            base = os.path.join(out_dir, name + SUFFIX)
            lab = dataset.slice_labels(labels, a, b, base + ".labels.csv")
            if lab.segments:
                entry["labels"] = save_csv(lab, base + ".labels.csv")
        out.append(entry)
    return out
