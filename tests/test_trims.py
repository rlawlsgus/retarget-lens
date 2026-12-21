"""트리밍 기록 (retlens.trims): where a take's long still ends are cut (a second of stance kept), the table of kept
ranges, and retlens-cli cut --trims cutting the files by it."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from retlens import trims  # noqa: E402
from retlens.io.bvh import load_bvh  # noqa: E402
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
