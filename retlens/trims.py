"""트리밍 기록: how much of each take's start and end to cut off (too long a stand before the action starts, or after it
ends), one row per motion file in a table next to the takes.

- suggest() finds where the body starts and stops moving (mean joint speed over MOVING_MS for at least SUSTAIN_S,
  smoothed as retlens.units does) and keeps PAD_S of the still stance before and after: the take still starts and
  ends in its idle pose, only not for long. A take that moves from its first or to its last frame keeps that end.
- The table (TABLE, in a dataset folder: one row per motion file below it, the file's path relative to the folder)
  is what the 데이터셋 tab's 트리밍 records as each motion is checked, and what `retlens-cli cut --trims` cuts the files
  by (retlens.human_export: an FBX with its take's prop files, the same stretch of time).
"""

from __future__ import annotations

import csv
import io
import os
import time

import numpy as np
from scipy.ndimage import uniform_filter1d

TABLE = "retlens_trims.csv"
PAD_S = 1.0  # still stance kept before the first movement and after the last
MOVING_MS = 0.15  # mean joint speed (m/s) above which the body moves
SUSTAIN_S = 0.3  # ... for at least this long (a sway or a hand twitch is not the action starting)
FIELDS = ("file", "start_s", "end_s", "duration_s", "suggested_start_s", "suggested_end_s", "edited", "checked_at")


def suggest(human, pad_s: float = PAD_S) -> dict:
    """Where to cut a take's long still ends: {"start_s", "end_s" (kept time, the motion's own clock), "still_start_s",
    "still_end_s" (how long it stands still before the first / after the last movement)}. A motion that never moves
    keeps all of it."""
    from .units import _stillness

    fps, n = float(human.fps), int(human.num_frames)
    dur = n / fps if fps > 0 else 0.0
    if n < 2:
        return {"start_s": 0.0, "end_s": round(dur, 6), "still_start_s": 0.0, "still_end_s": 0.0}
    sp = _stillness(human.positions, fps)
    k = max(1, int(round(SUSTAIN_S * fps)))
    moving = uniform_filter1d((sp > MOVING_MS).astype(float), k, mode="nearest") > 1.0 - 1e-6
    idx = np.flatnonzero(moving)
    if not len(idx):
        return {"start_s": 0.0, "end_s": round(dur, 6), "still_start_s": round(dur, 3), "still_end_s": round(dur, 3)}
    first, last = (idx[0] - k // 2) / fps, (idx[-1] + 1 + k // 2) / fps  # the run's own ends, not the filter's
    first, last = max(0.0, float(first)), min(dur, float(last))  # (the speed's smoothing widens them ~0.2 s)
    start = max(0.0, first - pad_s)
    end = min(dur, last + pad_s)
    return {"start_s": round(start, 6), "end_s": round(end, 6), "still_start_s": round(first, 3),
            "still_end_s": round(dur - last, 3)}


_REAL: dict = {}  # {folder: its real path} for key(): many files of a few folders


def key(path: str) -> str:
    """The key a motion file's row goes by: the same for every spelling of the file (retlens.dataset.path_key)."""
    from .dataset import path_key

    return path_key(path, _REAL)


def table_for(path: str, folders=()) -> str:
    """The table a motion file's trim goes in: in the deepest of `folders` (the 데이터셋 tab's) that holds it, else in
    its own folder."""
    f = key(path)
    best = None
    for d in folders:
        k = key(d)
        if f.startswith(k.rstrip("\\/") + os.sep) and (best is None or len(k) > len(key(best))):
            best = d
    return os.path.join(os.path.abspath(best) if best else os.path.dirname(os.path.abspath(path)), TABLE)


def read(table: str) -> dict[str, dict]:
    """{file key: its row} of a table ({} when there is none); "path" is the file's full path, the times are floats.
    Rows without a file or with times that do not read are left out."""
    if not os.path.isfile(table):
        return {}
    base = os.path.dirname(os.path.abspath(table))
    with open(table, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        rel = (r.get("file") or "").strip()
        if not rel:
            continue
        try:
            a, b = float(r["start_s"]), float(r["end_s"])
        except (KeyError, TypeError, ValueError):
            continue
        if not b > a >= 0:
            continue
        path = os.path.normpath(os.path.join(base, rel))
        row = {k: r.get(k, "") for k in FIELDS}
        row.update({"path": path, "start_s": a, "end_s": b})
        for k in ("duration_s", "suggested_start_s", "suggested_end_s"):
            try:
                row[k] = float(row[k])
            except (TypeError, ValueError):
                row[k] = None
        out[key(path)] = row
    return out


def record(table: str, path: str, start_s: float, end_s: float, duration_s: float | None = None,
           suggested: dict | None = None) -> dict:
    """Put a motion's kept time (start_s, end_s) in the table (its row replaced, the others kept as they are), written
    whole through a temporary file; the row written. Raises OSError when the table cannot be written (open in Excel)."""
    if not end_s > start_s >= 0:
        raise ValueError(f"트리밍 구간이 맞지 않습니다: {start_s}–{end_s}")
    rows = read(table)
    base = os.path.dirname(os.path.abspath(table))
    sug = suggested or {}
    edited = ""
    if sug.get("start_s") is not None and sug.get("end_s") is not None:
        edited = int(abs(sug["start_s"] - start_s) > 0.02 or abs(sug["end_s"] - end_s) > 0.02)
    row = {"file": os.path.relpath(os.path.abspath(path), base).replace(os.sep, "/"), "path": os.path.abspath(path),
           "start_s": round(float(start_s), 4), "end_s": round(float(end_s), 4),
           "duration_s": None if duration_s is None else round(float(duration_s), 4),
           "suggested_start_s": sug.get("start_s"), "suggested_end_s": sug.get("end_s"), "edited": edited,
           "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    rows[key(path)] = row
    write(table, rows.values())
    return row


def write(table: str, rows) -> None:
    """The rows (sorted by file) as the table, in UTF-8 with a BOM (Excel reads it)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\r\n")
    w.writeheader()
    for r in sorted(rows, key=lambda r: str(r.get("file", "")).lower()):
        w.writerow({k: ("" if r.get(k) is None else _num(r.get(k))) for k in FIELDS})
    os.makedirs(os.path.dirname(os.path.abspath(table)), exist_ok=True)
    tmp = table + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        f.write(buf.getvalue())
    os.replace(tmp, table)


def _num(v):
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if v == v else ""
    return v


def text(row: dict | None) -> str:
    """'1.20–45.10' of a row (its kept time), '' without one."""
    if not row:
        return ""
    return f"{row['start_s']:.2f}–{row['end_s']:.2f}"
