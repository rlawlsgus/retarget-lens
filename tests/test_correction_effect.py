"""보정 효과 and 추천 보정 (retlens/correction_effect.py): the settings, one run's 부가 physics outcomes, the pick by
무결함 프레임 (the fewest corrections within the noise, the hands kept on the props), the swing height chosen per
motion, settings that cannot differ copied, the per-setting summary against 보정 없음 (frame-weighted shares,
better / worse beyond the noise, the sign test) and the plain words."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from retlens import correction_effect as ce  # noqa: E402
from retlens import data_quality as dq  # noqa: E402

G, POSE, SINK, SKATE = dq.GOOD, dq.KEYS["pose"], dq.KEYS["penetration"], dq.KEYS["skating"]


def _q(good, pose=0.0, sink=0.0, skate=0.0):
    out = {k: 0.0 for k in dq.KEYS.values()}
    out.update({G: good, POSE: pose, SINK: sink, SKATE: skate})
    return out


def test_settings_and_one_runs_outcomes():
    names = [s for s, *_ in ce.SETTINGS]
    assert names[:8] == ["none", "foot_flat", "swing", "self_collision", "foot_flat_swing", "foot_flat_self_collision",
                         "swing_self_collision", "foot_flat_swing_self_collision"]
    assert names[8:12] == ["optimize", "foot_flat_optimize", "optimize_self_collision",
                           "foot_flat_optimize_self_collision"]
    assert len(set(ce.CORRECTIONS.values())) == 16  # every combination of the four once
    assert list(ce.DEFAULT) == names[:12]  # not 스윙 발 with 품질 최적화
    assert ce.SETTING_KO["foot_flat_optimize_self_collision"] == "디딤발 평평 + 품질 최적화 + 자기 관통"
    assert ce.SETTING_KO[ce.PICK] == "추천 보정" and ce.n_corrections("foot_flat_swing_self_collision") == 3
    assert ce.n_corrections("none") == 0 and ce.CORRECTIONS["optimize"] == (False, 0.0, False, True)
    assert ce.setting_of(False, 0.0, False) == "none" and ce.setting_of(True, 2.0, True) == "foot_flat_swing_self_collision"
    assert ce.setting_of(True, 2.0, False) == "foot_flat_swing" and ce.setting_of(False, 0.0, True, True) == \
        "optimize_self_collision"
    assert ce.setting_of(False, 2, False) == "swing" and ce.setting_of(False, 3.0, False) == "swing"  # any height
    assert ce.text_of("foot_flat_swing", 0.5) == "디딤발 평평 + 스윙 발 0.5 cm" and ce.text_of("swing") == "스윙 발"
    assert ce.steps(["none", "swing", "foot_flat_swing"], ["harness"]) == 1 + 2 * 5 + 2  # two swing tunings
    assert ce.physics_keys(["gmt", "harness"]) == ["harness_pct", "harness_falls", "gmt_falls", "gmt_body_err_cm"]
    assert ce.outcomes_of({"falls": 2, "harness_force_per_body_weight": {"mean": 0.1234}}, "harness") == \
        {"harness_falls": 2, "harness_fall_notes": [], "harness_pct": 12.34}
    assert ce.outcomes_of({"falls": 0, "body_error_cm": 3.456}, "gmt") == \
        {"gmt_falls": 0, "gmt_fall_notes": [], "gmt_body_err_cm": 3.46}
    assert ce.outcomes_of({}, "harness") == {"harness_falls": 0, "harness_fall_notes": [], "harness_pct": None}
    # each fall in words: in the clip (near its end said so) and after it (not counted), with its first cause
    run = {"clip_s": 4.3, "falls": 2, "fall_times_s": [1.25, 4.1], "hold_fall_times_s": [4.3],
           "fall_diagnosis": [{"primary_cause": "support_exit"}, {"primary_cause": "foot_slip"}],
           "hold_fall_diagnosis": [{}]}
    assert ce.fall_notes(run) == ["1.2초: 지지면 이탈", "4.1초, 끝나기 0.2초 전: 발 미끄러짐",
                                  "4.3초, 모션이 끝난 뒤(세지 않음): 미상"]
    row = ce.row_of("m", "swing", {**_q(61.234, sink=3.0), "retarget_score": 80.0, "hand_obj_reach_pct": None}, 90,
                    (False, 1.0, False, False))
    assert row["frames"] == 90 and row[G] == 61.23 and row[SINK] == 3.0 and row["score"] == 80.0
    assert row["corrections"] == [False, 1.0, False, False] and row["text"] == "스윙 발 1 cm"
    assert ce.row_of("m", "swing", _q(50.0), 10)["corrections"] == [False, 2.0, False, False]  # the setting's


def test_judge_sign_test_and_words():
    assert ce.judge(1.5) == 1 and ce.judge(-0.4) == 0 and ce.judge(-2.0) == -1  # within 1 point: the same
    assert ce.judge(None) == 0 and ce.judge(float("nan")) == 0
    assert ce.sign_test(0, 0) is None
    assert ce.sign_test(8, 0) == pytest.approx(2 / 256)
    assert ce.sign_test(3, 3) == 1.0 and ce.sign_test(5, 1) == pytest.approx(2 * 7 / 64)
    assert [ce.fmt_points(x) for x in (16.4, -0.42, 0.04, None)] == ["+16", "-0.4", "0", "–"]
    assert ce.pct(61.2) == "61%" and ce.pct(7.34) == "7.3%" and ce.pct(None) == "–"
    fewer, more = ce.problem_changes(_q(60, sink=17.6), _q(65, pose=12.9))
    assert fewer == ["바닥 뚫림 18% → 0%"] and more == ["자세 어긋남 0% → 13%"]
    assert ce.problem_changes(_q(60, sink=1.0), _q(60, sink=1.3)) == ([], [])  # under half a point: unchanged
    assert ce.problem_changes(_q(60, sink=27.4), _q(60, sink=26.8))[0] == ["바닥 뚫림 27.4% → 26.8%"]
    assert ce.remaining(_q(40, pose=5.0, sink=20.0, skate=30.0), top=2) == ["발 미끄러짐 30%", "바닥 뚫림 20%"]


def test_pick_most_good_frames_fewest_corrections():
    rows = [{"setting": "none", **_q(60.0), "reach_pct": 80.0},
            {"setting": "foot_flat", **_q(70.0)},
            {"setting": "foot_flat_swing", **_q(70.8)},  # 0.8 more with one correction more: not worth it
            {"setting": "optimize", **_q(75.0), "reach_pct": 60.0},  # the most, but the hands leave the props
            {"setting": "foot_flat_optimize", **_q(75.0), "reach_pct": 60.0, "same_as": "optimize"},  # said once
            {"setting": "swing_self_collision", "error": "ValueError: x"}]
    p = ce.pick(rows)
    assert p == {"setting": "foot_flat", "corrections": [True, 0.0, False, False], "text": "디딤발 평평",
                 "excluded": {"optimize": "물체 닿음 재현 80% → 60%"}}
    rows[2].update({G: 71.5, "corrections": [True, 0.5, False, False], "text": "디딤발 평평 + 스윙 발 0.5 cm"})
    p = ce.pick(rows)  # now more than the noise: the row's own corrections, its swing height
    assert p["setting"] == "foot_flat_swing" and p["corrections"] == [True, 0.5, False, False]
    assert p["text"] == "디딤발 평평 + 스윙 발 0.5 cm"
    same = [dict(r, **{G: 60.5}) for r in rows if "error" not in r]
    assert ce.pick(same)["setting"] == "none"  # nothing adds a point: no correction
    assert ce.pick([{"setting": "none", "error": "x"}])["setting"] is None
    assert ce.excluded_why({"reach_pct": 75.0}, {"reach_pct": 80.0}) is None  # 5 points: kept
    assert ce.best_swing({0.5: 60.0, 1.0: 66.0, 2.0: 66.5, 3.0: None}) == 1.0  # the lowest within the noise
    assert ce.best_swing({0.5: None}) is None


class _Item:
    def __init__(self, metrics, frames=100, moved=0.0):
        self.metrics = metrics
        self.robot = SimpleNamespace(num_frames=frames, dof_pos=np.full((3, 2), moved), root_pos=np.zeros((3, 3)))


SWING_GOOD = {0.5: 60.0, 1.0: 66.0, 2.0: 66.5, 3.0: 64.0, 4.0: 60.0}


def _load(made):
    """A stand-in retarget: 디딤발 평평 changes nothing, the swing height matters, 품질 최적화 gives the most, no 몸 겹침."""
    def load(ff, sw, sc, opt):
        made.append((ff, sw, sc, opt))
        if opt:
            return _Item(_q(90.0), moved=10.0)
        if sw:
            return _Item(_q(SWING_GOOD[sw], pose=4.0), moved=sw)
        return _Item(_q(50.0, sink=20.0))
    return load


def test_measure_motion_swing_height_copies_and_physics():
    names = ["none", "foot_flat", "swing", "foot_flat_swing", "optimize", "optimize_self_collision"]
    made, ran, steps = [], [], []

    def physics(item, c):
        ran.append((item.metrics[G], c))
        return {"falls": 0, "harness_force_per_body_weight": {"mean": 0.2 if item.metrics[G] == 50.0 else 0.1}}

    rows, p = ce.measure_motion("clip", names, _load(made), physics, ["harness"], say=lambda text, k: steps.append(k))
    # each swing height once (without 디딤발 평평 only: it changes nothing here), nothing made twice
    assert made == [(False, 0.0, False, False), (True, 0.0, False, False),
                    *[(False, cm, False, False) for cm in ce.SWING_GRID_CM], (False, 0.0, False, True)]
    assert steps == list(range(len(made) + 2))  # and two physics runs
    by = {r["setting"]: r for r in rows}
    assert by["swing"]["corrections"] == [False, 1.0, False, False] and by["swing"]["text"] == "스윙 발 1 cm"
    assert by["swing"]["swing_tried"] == {"0.5": 60.0, "1": 66.0, "2": 66.5, "3": 64.0, "4": 60.0}
    assert by["foot_flat_swing"]["same_as"] == "swing" and by["foot_flat_swing"][G] == 66.0
    assert by["foot_flat_swing"]["same_why"] == ce.SAME_WHY["foot_flat"]
    assert by["optimize_self_collision"]["same_as"] == "optimize"  # no 몸 겹침: nothing to push apart
    assert by["optimize_self_collision"]["same_why"] == ce.SAME_WHY["self_collision"]
    assert p["setting"] == "optimize" and p["corrections"] == [False, 0.0, False, True] and p["text"] == "품질 최적화"
    assert ran == [(50.0, "harness"), (90.0, "harness")]  # 부가 physics: 보정 없음 and the pick only
    assert by["none"]["harness_pct"] == 20.0 and by["optimize"]["harness_pct"] == 10.0
    assert "harness_pct" not in by["swing"] and by[ce.PICK]["picked_setting"] == "optimize"
    assert by["optimize"]["picked"] and not by["optimize_self_collision"]["picked"]
    lines = ce.pick_sentences([r for r in rows if r["setting"] != ce.PICK], p, ["harness_pct"])
    assert lines[0] == "추천: 품질 최적화. 무결함 프레임 50% → 90%."
    assert "결과가 같아 표에서 뺀 조합 2개: 디딤발 평평이 이 모션을 바꾸지 않음; 몸 겹침이 없어 자기 관통이 할 일이 없음." in lines

    def broken(ff, sw, sc, opt):
        if opt:
            raise ValueError("no")
        return _load([])(ff, sw, sc, opt)

    rows, p = ce.measure_motion("clip", ["none", "swing", "optimize"], broken)
    assert p["setting"] == "swing" and p["corrections"] == [False, 1.0, False, False]
    assert next(r for r in rows if r["setting"] == "optimize")["error"] == "ValueError: no"
    lines = ce.pick_sentences([r for r in rows if r["setting"] != ce.PICK], p, [])
    assert lines[0] == "추천: 스윙 발 1 cm. 무결함 프레임 50% → 66%."
    assert "스윙 발 높이는 0.5, 1, 2, 3, 4 cm 중 무결함 프레임이 가장 많은 것 가운데 가장 낮은 1 cm로 골랐습니다." in lines


def _two_motions():
    rows = []
    for m, frames, none_q, swing_q in (("a", 100, _q(50.0, sink=20.0), _q(70.0, pose=5.0)),
                                       ("b", 300, _q(80.0), _q(80.2))):
        part = [{"motion": m, "setting": "none", "frames": frames, **none_q},
                {"motion": m, "setting": "swing", "frames": frames, **swing_q}]
        p = ce.pick(part)
        for r in part:
            r["picked"] = r["setting"] == p["setting"]
        rows += part + [dict(next(r for r in part if r["picked"]), setting=ce.PICK)]
    return rows


def test_summary_weighs_frames():
    s = {e["setting"]: e for e in ce.summarize(_two_motions())}
    assert list(s) == ["none", "swing", "pick"]
    assert s["none"]["quality"][G] == pytest.approx((50 * 100 + 80 * 300) / 400)  # the long motion counts more
    assert s["swing"]["change"][G] == pytest.approx((20 * 100 + 0.2 * 300) / 400)
    assert s["swing"]["better"] == 1 and s["swing"]["worse"] == 0 and s["swing"]["picked"] == 1
    assert s["pick"]["quality"][G] == pytest.approx((70 * 100 + 80 * 300) / 400)  # a: swing, b: none
    assert ce.verdict(s["swing"]) == 0  # one motion of two: not clear
    one = ce.summarize([r for r in _two_motions() if r["motion"] == "a"])
    assert ce.verdict(one[1]) == 1


def test_words_one_and_several_motions():
    rows = [r for r in _two_motions() if r["motion"] == "a"]
    picks = {"a": ce.pick([r for r in rows if r["setting"] != ce.PICK])}
    lines = ce.explain(rows, picks, ce.summarize(rows), [])
    assert lines[0] == "추천: 스윙 발 2 cm. 무결함 프레임 50% → 70%."
    assert lines[1] == "줄어든 문제: 바닥 뚫림 20% → 0%." and lines[2] == "늘어난 문제: 자세 어긋남 0% → 5.0%."
    assert lines[3].startswith("남은 문제: 자세 어긋남 5.0%")
    rows[1]["harness_pct"], rows[0]["harness_pct"] = 10.0, 20.0
    (phys,) = [x for x in ce.pick_sentences(rows[:2], picks["a"], ["harness_pct"]) if x.startswith("부가")]
    assert phys == "부가 (물리, 동작 종류에 따라 달라 추천에는 쓰지 않음): 보조 힘 체중의 20.0% → 10.0%."

    all_rows = _two_motions()
    picks = {m: ce.pick([r for r in all_rows if r["motion"] == m and r["setting"] != ce.PICK]) for m in "ab"}
    lines = ce.explain(all_rows, picks, ce.summarize(all_rows), [])
    assert lines[0] == "모션 2개의 모든 프레임 중 무결함 프레임: 보정 없음 72% → 추천 보정 78%. 2개 중 1개 좋아지고 0개 나빠짐."
    assert "모션마다 추천: 스윙 발 1개, 보정 없음 1개. 스윙 발 높이는 모션마다 고름." in lines
    assert lines[-1] == "스윙 발: 무결함 프레임 72% → 78%, 2개 중 1개 좋아지고 0개 나빠짐 (우연과 구별되지 않음)."
    assert ce.explain([], {}, [], []) == []


def test_batch_auto_correct(tmp_path, monkeypatch):
    """데이터셋 일괄 처리's 자동 보정: off, the cache key is as before it existed (rows made stay); on, the pick (not the
    options' corrections) makes the motion, is measured once and read back from the cached row."""
    from types import SimpleNamespace

    from retlens import batch as bt

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "samples", "synthetic_g1_walk.npz")
    key = lambda **o: bt.Batch(bt.BatchOptions(**o), cache_dir=str(tmp_path)).key(path)  # noqa: E731
    assert key() != key(auto_correct=True)
    assert key(auto_correct=True, foot_flat=True) == key(auto_correct=True)  # the pick decides

    b = bt.Batch(bt.BatchOptions(auto_correct=True), cache_dir=str(tmp_path))
    loads, asked = [], []
    monkeypatch.setattr(b, "_load", lambda p, ff, sw, scol, opt=False: loads.append((ff, sw, scol, opt)) or
                        SimpleNamespace(retarget={"foot_flat": ff}, corrections=(ff, sw, scol, opt)))
    monkeypatch.setattr(b, "recommend", lambda p, base: asked.append(p) or {
        "setting": "foot_flat_swing", "corrections": [True, 0.5, False, False]})
    assert b.load_item(path).corrections == (True, 0.5, False, False) and len(asked) == 1
    assert b.load_item(path).corrections == (True, 0.5, False, False) and len(asked) == 1  # measured once
    b2 = bt.Batch(bt.BatchOptions(auto_correct=True), cache_dir=str(tmp_path))
    monkeypatch.setattr(b2, "_load", lambda p, ff, sw, scol, opt=False: SimpleNamespace(
        retarget={"x": 1}, corrections=(ff, sw, scol, opt)))
    monkeypatch.setattr(b2, "cached", lambda p: {"correction_setting": "optimize",
                                                "correction_values": [False, 0.0, False, True]})
    monkeypatch.setattr(b2, "recommend", lambda p, base: pytest.fail("the cached row says which"))
    assert b2.load_item(path).corrections == (False, 0.0, False, True)

    rows = [{"setting": "none", **_q(50.0, sink=20.0)},
            {"setting": "swing", **_q(70.0), "corrections": [False, 1.0, False, False], "text": "스윙 발 1 cm"},
            {"setting": "optimize", **_q(75.0), "text": "품질 최적화"}]
    assert bt._correction_fields({"setting": "swing", "corrections": [False, 1.0, False, False], "text": "스윙 발 1 cm",
                                  "rows": rows, "excluded": {"optimize": "물체 닿음 재현 80% → 60%"}}) == {
        "correction": "스윙 발 1 cm", "correction_setting": "swing", "correction_values": [False, 1.0, False, False],
        "good_frames_before_pct": 50.0,
        "correction_why": "무결함 프레임 50% → 70%; 줄어든 문제: 바닥 뚫림 20% → 0%; 손이 물체에서 멀어져 뺌: "
                          "품질 최적화(물체 닿음 재현 80% → 60%)"}
    assert bt._correction_fields({"setting": "none", "rows": rows})["correction_why"] == \
        "무결함 프레임을 1%p 넘게 늘리는 보정이 없음"
    assert ("correction", "자동 보정", "{}") in bt.COLUMNS

    t = bt.totals([{"duration_s": 10.0, "good_frames_pct": 70.0, "good_frames_before_pct": 50.0},
                   {"duration_s": 30.0, "good_frames_pct": 80.0},
                   {"error": "x", "duration_s": 5.0, "good_frames_pct": 0.0}])
    assert t["good_frames_pct"] == 77.5 and t["good_s"] == 31.0 and t["quality_s"] == 40.0
    assert t["corrected"] == 1 and t["good_frames_before_pct"] == 50.0 and t["good_frames_after_pct"] == 70.0
    assert bt._worst_problem(_q(40.0, sink=3.0, skate=12.5)) == "발 미끄러짐 12%"
    assert bt._worst_problem(_q(100.0)) is None
