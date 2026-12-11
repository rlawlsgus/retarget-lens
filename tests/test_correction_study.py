"""보정 효과 실험 (tools/correction_study.py): the summary's tables from rows made up here (no retargeting or physics):
setting means, the pairing against no correction, the score's rank correlation with physics and the within-clip
agreement; runs are named per clip, setting and robot."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import correction_study as cs  # noqa: E402


def _rows():
    rows = []
    for i in range(8):  # clip i: a worse clip has a lower score and a larger GMT error; the swing correction helps
        for s, gain in (("none", 0.0), ("swing", 3.0), ("all", 4.0)):
            score = 60.0 + 4 * i + gain
            rows.append({"group": "a" if i < 4 else "b", "clip": f"clip{i}", "path": f"/x/clip{i}.bvh", "setting": s,
                         "retarget_score": score, "grade": f"{score:.0f} ({'좋음' if score >= 85 else '보통' if score >= 70 else '나쁨'})",
                         "gmt_falls": 1 if score < 70 else 0, "gmt_falls_per_min": 6.0 if score < 70 else 0.0,
                         "gmt_fell": 100.0 if score < 70 else 0.0, "gmt_body_err_cm": 12.0 - 0.1 * score,
                         "harness_pct": 40.0 - 0.3 * score, **{p: 1.0 for p in cs.PARTS}})
    rows.append({"group": "a", "clip": "broken", "path": "/x/broken.bvh", "setting": "none", "error": "ValueError: x"})
    return rows


def test_summary_tables(tmp_path):
    rows = _rows()
    path = cs.summarize(rows, str(tmp_path), ["none", "swing", "all"], ["gmt", "harness"])
    text = open(path, encoding="utf-8").read()
    assert "클립 8개 (a 4, b 4)" in text and "실패한 실행: 1개" in text and "broken none" in text
    assert "## 설정별 평균 (a)" in text and "## 설정별 평균 (b)" in text
    line = next(ln for ln in text.splitlines() if ln.startswith("| 스윙 발 2 cm | GMT 몸 위치 오차"))
    assert line.split("|")[3].strip() == "-0.30" and line.split("|")[4].strip() == "8"  # every clip better
    line = next(ln for ln in text.splitlines() if ln.startswith("| GMT 몸 위치 오차 (cm) |") and "ρ" not in ln)
    assert line.split("|")[2].strip() == "-1.00"  # a higher score, a smaller error: perfectly ranked
    line = next(ln for ln in text.splitlines() if ln.startswith("| 보조 힘 (체중 %) | 16 |"))
    assert line.split("|")[3].strip() == "16" and line.strip().endswith("100% |")  # within a clip: the same way
    assert "| 나쁨 |" in text and "| 좋음 |" in text
    made = cs.plots(rows, str(tmp_path), ["none", "swing", "all"])
    assert [os.path.basename(p) for p in made] == ["score_vs_physics.png", "setting_effect.png"]


def test_runs_are_named_per_clip_setting_and_robot(tmp_path):
    a = cs.run_name("/x/clip0.bvh", "none", "unitree_g1")
    assert a.startswith("clip0_none_") and a == cs.run_name("/X/clip0.bvh", "none", "unitree_g1")
    assert a != cs.run_name("/x/clip0.bvh", "all", "unitree_g1") != cs.run_name("/x/clip0.bvh", "none", "other.xml")
    lst = tmp_path / "list.csv"
    lst.write_text("# clips\ngroupA,/x/a.bvh\n/x/b.bvh\n", encoding="utf-8")
    assert cs.clip_list([f"@{lst}"]) == [("groupA", "/x/a.bvh"), ("clips", "/x/b.bvh")]
