"""사람 모션 저장: a person's motion file cut to time ranges and written in its own format, so the captured motion
itself (not only its robot) can be trimmed, split into units and handed on with its labels.

    res = save_human(human, "D:/out", ["walk_01", "walk_02"], [(0.0, 4.2), (4.2, 9.0)], labels=lab)

human is the skeleton RetLens drew for the motion (retlens.compare.load_skeleton; an item's measured_human: for a C3D
its solved skeleton): its file (human.source), format, frame rate, the frames its reader dropped and, for an FBX, the
prop files of its take (meta["props"]). parts are (start_s, end_s) on the motion's clock (end excluded), the times
the window's timeline shows; names one file name per part (no extension). Per part, into out_dir:

  BVH    <name>.bvh: the file's header as it is and the frame lines of the part. A first T-pose frame the reader
         dropped (cgspeed CMU files) stays out; a file whose true rate differs from its frame time (cgspeed CMU
         60 Hz trials) gets the true frame time, so the piece lasts as long as it did in RetLens.
  FBX    <name>.fbx through Blender (retlens.io.fbx.cut_fbx): the file imported as RetLens reads it, its keys moved
         so the part starts at frame 0, every frame baked, everything in the file written (armatures, meshes,
         empties). The take's prop files (a mocap system's props written apart, retlens.props) are cut over the same
         stretch of the capture's time as <name>_Prop.fbx (<name>_Prop2.fbx, ... for more), so RetLens finds them
         with the piece; the shape file (props.yaml) the props were drawn with, and the meshes it names, are copied
         next to them when out_dir sees no shape file of its own (one already there is never replaced).
  AMASS  <name>.npz (SMPL-X): every array with a row per frame cut to the part, the rest (betas, gender, rate) as
         it is.
  labels <name>.labels.csv: the labels inside the part, moved to start at 0 (retlens.dataset.slice_labels), when
         labels are given and the part has any.
  json   <name>.json: where the piece came from (source file, start and end in seconds and in the motion's frames,
         for an FBX the file's frames) and what was written. With merge_json a <name>.json written just before (the
         robot motion of the same part, retlens.dataset.export_motion) gets this under "human" instead.

Nothing is written over the motion's own file, its prop files, its label file or its shape file: save_human raises
before writing anything when a name would.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading

import numpy as np

from . import __version__

_SHAPES = threading.Lock()  # several motions saved side by side into one folder: one copies its shape file at a time

EXT = {"bvh": ".bvh", "fbx": ".fbx", "amass": ".npz"}
FORMAT_NAMES = {"bvh": "BVH", "fbx": "FBX", "amass": "AMASS SMPL-X npz"}
FRAME_EPS = 1e-2  # of a frame (retlens.dataset.FRAME_EPS): a time this close to a frame is on it
# AMASS npz arrays that are not one row per frame even when their length happens to be the frame count
AMASS_FIXED = frozenset({"betas", "gender", "num_betas", "surface_model_type", "mocap_framerate", "mocap_frame_rate",
                         "mocap_time_length", "markers_latent", "latent_labels", "labels", "v_template",
                         "markers_latent_vids", "subject_gender"})


def kind_of(human) -> str | None:
    """'bvh', 'fbx' or 'amass' for a skeleton read from such a file; None for one that cannot be written back (a C3D's
    markers, a robot)."""
    if human is None or not getattr(human, "source", None):
        return None
    fmt = str((human.meta or {}).get("format") or "").lower()
    ext = os.path.splitext(human.source)[1].lower()
    if fmt == "bvh" or (not fmt and ext == ".bvh"):
        return "bvh"
    if fmt == "fbx" or (not fmt and ext == ".fbx"):
        return "fbx"
    if fmt.startswith("amass") or (ext == ".npz" and "smpl" in fmt):
        return "amass"
    return None


def why_not(human) -> str | None:
    """Why this motion's person cannot be saved (None: it can)."""
    if human is None:
        return "사람 모션이 없는 로봇 모션 파일입니다"
    if kind_of(human) is None:
        return f"{os.path.basename(human.source or '?')}: 사람 모션으로 다시 쓸 수 없는 형식입니다 (BVH·FBX·AMASS npz만)"
    if not os.path.isfile(human.source):
        return f"원본 파일이 없습니다: {human.source}"
    return None


def prop_sources(human) -> list[dict]:
    """The prop files RetLens drew with an FBX motion ({"file", "take"}): those of meta["props"] it could read. The
    take is given only for a file of several takes (the one RetLens read)."""
    out = []
    for e in (human.meta or {}).get("props") or []:
        if "objects" in e and e.get("file"):
            many = len(e.get("takes") or []) > 1
            out.append({"file": e["file"], "take": e.get("take") if many else ""})
    return out


def prop_names(name: str, n: int) -> list[str]:
    """<name>_Prop.fbx, <name>_Prop2.fbx, ...: names retlens.props finds as the piece's prop files."""
    return [f"{name}_Prop{'' if k == 0 else k + 1}.fbx" for k in range(n)]


def planned_files(human, out_dir: str, names, labels: bool = False, props: bool = True) -> list[str]:
    """The files save_human would write for these names (labels: if the parts have labels)."""
    kind = kind_of(human)
    if kind is None:
        return []
    n_props = len(prop_sources(human)) if props and kind == "fbx" else 0
    out = []
    for name in names:
        base = os.path.join(out_dir, name)
        out += [base + EXT[kind], base + ".json"] + ([base + ".labels.csv"] if labels else [])
        out += [os.path.join(out_dir, p) for p in prop_names(name, n_props)]
    return out


def frame_span(start_s: float, end_s: float, fps: float, frames: int) -> tuple[int, int]:
    """(first frame, frame after the last) of [start_s, end_s) in a motion of `frames` frames at fps: a frame on the
    edge is in when it is at or after the start and before the end (as retlens.dataset.cut_mask)."""
    i0 = max(0, int(np.ceil(float(start_s) * fps - FRAME_EPS)))
    i1 = min(int(frames), int(np.ceil(float(end_s) * fps - FRAME_EPS)))
    return i0, max(i0, i1)


# ------------------------------------------------------------------ the formats
def _bvh_cut(src: str, out: str, parts: list[tuple[int, int]], skip: int, fps: float) -> None:
    """Write the BVH's frames [skip + i0, skip + i1) as one file per part (out: a path per part)."""
    with open(src, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    m = re.search(r"^[ \t]*MOTION[ \t]*\r?$", text, re.M)
    if m is None:
        raise ValueError(f"{os.path.basename(src)}: BVH에 MOTION 부분이 없습니다")
    head = text[:m.start()]
    lines = [ln for ln in text[m.end():].splitlines() if ln.strip()]
    if len(lines) < 2 or not lines[0].strip().lower().startswith("frames") \
            or not lines[1].strip().lower().startswith("frame time"):
        raise ValueError(f"{os.path.basename(src)}: BVH의 Frames / Frame Time 줄을 읽지 못했습니다")
    time_line, data = lines[1].strip(), lines[2:]
    try:
        file_fps = 1.0 / float(time_line.split(":", 1)[1])
    except (ValueError, ZeroDivisionError):
        file_fps = 0.0
    if fps > 0 and abs(file_fps - fps) > 1e-3 * fps:  # the reader's true rate (a cgspeed CMU trial)
        time_line = f"Frame Time: {1.0 / fps:.7f}"
    for path, (i0, i1) in zip(out, parts):
        rows = data[skip + i0: skip + i1]
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(head + "MOTION" + nl + f"Frames: {len(rows)}" + nl + time_line + nl + nl.join(rows) + nl)


def _amass_cut(src: str, out: str, i0: int, i1: int, fps: float) -> None:
    with np.load(src, allow_pickle=True) as d:
        arrays = {k: d[k] for k in d.files}
    T = len(arrays["poses"])
    for k, v in list(arrays.items()):
        if k not in AMASS_FIXED and getattr(v, "ndim", 0) >= 1 and v.shape[0] == T:
            arrays[k] = v[i0:i1]
    if "mocap_time_length" in arrays and fps > 0:
        arrays["mocap_time_length"] = np.asarray((i1 - i0) / fps)
    with open(out, "wb") as f:
        np.savez(f, **arrays)


def _shape_files(human, sources: list[dict]) -> list[str]:
    """The shape file the props were drawn with and the meshes it names (retlens.props): [] when none."""
    from . import props

    sf = props.shape_file(*[s["file"] for s in sources], human.source) if sources else props.shape_file(human.source)
    return [sf, *props.shape_mesh_files(sf)] if sf else []


def _copy_shapes(files: list[str], out_dir: str) -> tuple[str | None, str]:
    """Copy a shape file and its meshes into out_dir (meshes at the same relative paths) when out_dir sees no shape
    file of its own; (the shape file it will use, a note)."""
    from . import dataset, props

    if not files:
        return None, ""
    there = props.shape_file(os.path.join(out_dir, "_.fbx"))
    if there is not None:
        if dataset.path_key(there) == dataset.path_key(files[0]):
            return there, ""
        return there, f"모양 파일은 이미 있는 {there}를 씀 (원본의 {files[0]}는 복사하지 않음)"
    sf, base = files[0], os.path.dirname(os.path.abspath(files[0]))
    kept = []
    for f in files:
        rel = os.path.relpath(os.path.abspath(f), base)
        if rel.startswith(".."):
            kept.append(f"{os.path.basename(f)}: 모양 파일 폴더 밖이라 복사하지 않음")
            continue
        dst = os.path.join(out_dir, rel)
        if os.path.exists(dst):
            kept.append(f"{rel}: 이미 있어 그대로 둠")
            continue
        if os.path.isfile(f):
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            shutil.copy2(f, dst)
    return os.path.join(out_dir, os.path.basename(sf)), "; ".join(kept)


# ------------------------------------------------------------------ saving
def save_human(human, out_dir: str, names, parts, *, labels=None, props: bool = True, info: dict | None = None,
               merge_json: bool = False, removed=(), splits=(), avoid=(), progress=None) -> dict:
    """Write the person's motion of each part in its own format (module notes); returns {"pieces": [{"name",
    "start_s", "end_s", "duration_s", "frames", "fps", "files", "labels"?, "info"}], "format", "source", "notes"}.
    removed / splits: the timeline's cut time and split points, recorded in each json. avoid: files that must not be
    written over (another writer's of this save). progress(text) is told what is being done. Raises before writing
    anything when the motion cannot be saved, the counts differ, a part is empty or a file would replace the motion's
    own file, prop file, label file or shape file (or one of avoid)."""
    from . import dataset
    from .motion_labels import save_csv

    why = why_not(human)
    if why:
        raise ValueError(why)
    names, parts = list(names), [(float(a), float(b)) for a, b in parts]
    if len(names) != len(parts):
        raise ValueError(f"파일 이름 {len(names)}개와 나눈 조각 {len(parts)}개의 수가 다릅니다")
    if not parts:
        raise ValueError("저장할 구간이 없습니다")
    kind, fps, T = kind_of(human), float(human.fps), int(human.num_frames)
    skip = int((human.meta or {}).get("dropped_frames") or 0)
    spans = [frame_span(a, b, fps, T) for a, b in parts]
    empty = [n for n, (i0, i1) in zip(names, spans) if i1 <= i0]
    if empty:
        raise ValueError(f"프레임이 없는 조각입니다: {', '.join(empty)}")
    sources = prop_sources(human) if props and kind == "fbx" else []
    shapes = _shape_files(human, sources) if sources else []
    lab_path = getattr(labels, "path", None) if labels is not None else None
    real: dict = {}
    mine = {dataset.path_key(p, real) for p in [human.source, *(s["file"] for s in sources), lab_path, *shapes[:1],
                                                *avoid] if p}
    planned = planned_files(human, out_dir, names, labels is not None, props)
    for p in planned:
        if dataset.path_key(p, real) in mine:
            raise ValueError(f"원본 파일을 덮어쓰게 됩니다: {os.path.abspath(p)} (원본 밖의 폴더나 다른 이름을 고르세요)")
    os.makedirs(out_dir, exist_ok=True)
    say = progress or (lambda _t: None)
    bases = [os.path.join(out_dir, n) for n in names]
    files = [b + EXT[kind] for b in bases]
    notes: list[str] = []
    file_frames: list = [None] * len(parts)
    prop_out: list[list[str]] = [[] for _ in parts]
    if kind == "bvh":
        say(f"BVH 자르는 중: {os.path.basename(human.source)}")
        _bvh_cut(human.source, files, spans, skip, fps)
        file_frames = [[skip + i0, skip + i1 - 1] for i0, i1 in spans]
    elif kind == "amass":
        say(f"AMASS npz 자르는 중: {os.path.basename(human.source)}")
        for path, (i0, i1) in zip(files, spans):
            _amass_cut(human.source, path, i0, i1, fps)
        file_frames = [[i0, i1 - 1] for i0, i1 in spans]
    else:
        from .io.fbx import cut_fbx

        say(f"Blender로 FBX 자르는 중 ({len(parts)}개{', 소품 파일 함께' if sources else ''}): "
            f"{os.path.basename(human.source)}")
        prop_out = [[os.path.join(out_dir, p) for p in prop_names(n, len(sources))] for n in names]
        done = cut_fbx(human.source, [{"i0": i0, "i1": i1, "out": f, "props_out": po}
                                      for (i0, i1), f, po in zip(spans, files, prop_out)],
                       props=sources, skip=skip, take=(human.meta or {}).get("take"))
        file_frames = [d["file_frames"] for d in done["person"]]
    with _SHAPES:
        shape_used, note = _copy_shapes(shapes, out_dir) if sources else (None, "")
    if note:
        notes.append(note)
    written = []
    for name, base, path, (a, b), (i0, i1), ff, po in zip(names, bases, files, parts, spans, file_frames, prop_out):
        entry = {"name": name, "start_s": round(i0 / fps, 4), "end_s": round(i1 / fps, 4),
                 "duration_s": round((i1 - i0) / fps, 4), "frames": i1 - i0, "fps": fps,
                 "files": [os.path.abspath(path), *(os.path.abspath(p) for p in po)]}
        lab_file = None
        if labels is not None:
            lab = dataset.slice_labels(labels, i0 / fps, i1 / fps, base + ".labels.csv", fps)
            if lab.segments:
                lab_file = entry["labels"] = save_csv(lab, base + ".labels.csv")
                entry["label_seconds"] = dataset.label_seconds(lab)
        part = {"file": os.path.basename(path), "format": kind, "fps": fps, "frames": i1 - i0,
                "source": os.path.abspath(human.source), "source_start_s": entry["start_s"],
                "source_end_s": entry["end_s"], "source_frames": [i0, i1], "file_frames": ff,
                "props_files": [os.path.basename(p) for p in po],
                **({"props_sources": [s["file"] for s in sources]} if po else {}),
                **({"shapes": shape_used} if po and shape_used else {}),
                **({"labels": os.path.basename(lab_file)} if lab_file else {})}
        js = base + ".json"
        doc = None
        if merge_json and os.path.isfile(js):
            with open(js, encoding="utf-8") as f:
                doc = json.load(f)
            doc["human"] = part
        if doc is None:
            doc = {"retlens": __version__, "name": name, "kind": "사람 모션", "source": os.path.abspath(human.source),
                   "source_start_s": entry["start_s"], "source_end_s": entry["end_s"], "fps": fps,
                   "frames": i1 - i0,
                   **({"removed_s": [[round(float(x), 4), round(float(y), 4)] for x, y in removed]} if removed else {}),
                   **({"splits_s": [round(float(t), 4) for t in splits]} if splits else {}),
                   "human": part, **(info or {})}
        with open(js, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1, default=dataset._json_default)
        entry["info"] = os.path.abspath(js)
        written.append(entry)
    return {"pieces": written, "format": kind, "source": os.path.abspath(human.source), "notes": notes}


def parts_from(frames: int, fps: float, range_s=None, removed=(), splits=()) -> list[tuple[float, float]]:
    """(start_s, end_s) of the pieces a motion of `frames` frames falls into: the range (or all of it) without the
    removed spans, cut again at the split points (retlens.dataset.pieces)."""
    from . import dataset

    plan = dataset.pieces(int(frames), float(fps), None, [], range_s, removed, splits)
    return [(round(i0 / fps, 6), round(i1 / fps, 6)) for i0, i1 in plan["ranges"]]


def track_parts(labels, track: str, fps: float, duration: float) -> list[tuple[float, float, str]]:
    """(start_s, end_s, label) of each segment of one label track, in time order, on frames and inside the motion:
    the parts 라벨 구간마다 나누기 makes (the time outside the segments is left out)."""
    from .motion_labels import lane

    out = []
    for s in sorted(lane(labels, track), key=lambda s: s.start):
        a = min(max(0.0, round(s.start * fps) / fps), duration)
        b = min(max(0.0, round(s.end * fps) / fps), duration)
        if b - a > 0.5 / fps:
            out.append((round(a, 6), round(b, 6), s.label))
    return out


def numbered(name: str, n: int) -> list[str]:
    """The name itself for one part, <name>_01, <name>_02, ... for more (as 다른 이름으로 저장 names them)."""
    return [name] if n == 1 else [f"{name}_{k + 1:0{max(2, len(str(n)))}d}" for k in range(n)]


def safe_name(text: str) -> str:
    """A label as a file name: characters Windows does not allow and spaces become _."""
    n = re.sub(r'[<>:"/\\|?*\s]+', "_", str(text)).strip("._ ")
    return n or "part"


def label_names(labels, unique=True) -> list[str]:
    """File names from labels (safe_name), made apart with _01, _02, ... where one repeats."""
    base = [safe_name(t) for t in labels]
    if not unique:
        return base
    count: dict[str, int] = {}
    for n in base:
        count[n.lower()] = count.get(n.lower(), 0) + 1
    seen: dict[str, int] = {}
    out, taken = [], set()
    for n in base:
        if count[n.lower()] > 1:
            seen[n.lower()] = seen.get(n.lower(), 0) + 1
            n = f"{n}_{seen[n.lower()]:02d}"
        m, k = n, 2
        while m.lower() in taken:  # "a", "a", "a_01": the third would meet the first
            m, k = f"{n}_{k}", k + 1
        taken.add(m.lower())
        out.append(m)
    return out
