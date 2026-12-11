"""보정 효과 and 추천 보정: which retarget corrections make a better dataset, measured by 데이터 품질
(retlens.data_quality: the share of frames that pass the humanoid motion-data papers' criteria, 무결함 프레임).

The comparison (the 비교 tab's 보정 효과 page, retlens-cli correction-effect, 데이터셋 일괄 처리's 자동 보정):

  1. Each human motion is retargeted in each setting of DEFAULT (보정 없음, every combination of 디딤발 평평, 스윙 발
     and 자기 관통, and 품질 최적화 with and without 디딤발 평평 and 자기 관통; SETTINGS has every combination of the
     four). The robot and the smoothing stay as the motion was made; the corrections are put on the cached retarget
     without them (retlens.retarget.apply_corrections), so a setting takes a fraction of a second (품질 최적화, which
     moves every frame towards the criteria below, a few seconds), not a retarget.
     스윙 발's height is chosen per motion: each of SWING_GRID_CM is tried (with and without 디딤발 평평) and the most
     무결함 프레임 wins, the lowest height among those within PICK_NOISE of it (a lower foot changes the motion less);
     with 자기 관통 or 품질 최적화 the swing settings use the height found without them. A row's "corrections" are
     the values it was made with, "text" says them ("스윙 발 1 cm").
     Combinations that cannot differ are not made again: with 자기 관통 when the same setting without it has no 몸
     겹침 frame, with 디딤발 평평 when 디딤발 평평 alone left the motion as it was. Their row is that setting's
     numbers and corrections, with "same_as" (that setting) and "same_why" (SAME_WHY), so a summary over several
     motions still has every setting of every motion.
  2. Each setting's 무결함 프레임 (%) and its six problems (자세 어긋남, 관절 한계, 발 뜸, 바닥 뚫림, 발 미끄러짐, 몸 겹침),
     on the motion as it comes out. A correction that moves a limb away from the person's shows as 자세 어긋남: the
     frames it fixes and the ones it spoils both count, so over-correcting does not pay.
  3. 추천 보정 (pick): the most 무결함 프레임; of the settings within PICK_NOISE of the best, the one with the fewest
     corrections, so 보정 없음 unless a correction adds more than the noise; its "corrections" are what to retarget
     with. A setting that keeps the robot's hands
     further from the props the person touched (물체 닿음 재현 REACH_DROP_PCT points lower than 보정 없음) is left
     out (excluded).
  4. 부가 (supplementary, not used to pick): 보정 없음 and 추천 played in MuJoCo with 보조 힘 (the pelvis held up by a
     virtual harness) or another controller asked for: how much the robot leans on outside help. It depends on the
     task (a jump needs more than a walk), so it is shown, never judged across motions.
  5. Over several motions: per setting the 무결함 프레임 of all their frames together (a long motion counts more), how
     many motions got better / worse (a change within the noise is "same") and a sign test, how likely that split
     would be by chance (p). "추천 보정" (PICK) is a setting there too: each motion's own pick.

A measured setting is a plain dict ("row"): motion, setting, frames, the quality metrics (data_quality.GOOD and
data_quality.KEYS), score (리타게팅 점수, kept for the CLI), reach_pct and, for 보정 없음 / 추천, each controller's
outcomes (outcomes_of). summarize() makes the per-setting table, explain() says it in plain words.
"""

from __future__ import annotations

import math

from . import data_quality as dq

SWING_CM = 2.0  # the swing correction's clearance when a setting names none (retlens.app.scene.SWING_CLEARANCE_CM)
SWING_GRID_CM = (0.5, 1.0, 2.0, 3.0, 4.0)  # the swing heights tried on each motion
# the corrections in the order they are put on (retlens.retarget.apply_corrections) and their Korean names
PARTS = (("foot_flat", "디딤발 평평"), ("swing", "스윙 발"), ("optimize", "품질 최적화"), ("self_collision", "자기 관통"))
PART_KO = dict(PARTS)


def setting_of(foot_flat: bool, swing_clearance_cm: float, self_collision: bool, optimize: bool = False) -> str:
    """The SETTINGS name of these corrections ("none", "foot_flat_swing", ...; any swing height is "swing")."""
    on = dict(foot_flat=bool(foot_flat), swing=bool(swing_clearance_cm), optimize=bool(optimize),
              self_collision=bool(self_collision))
    return "_".join(k for k, _ in PARTS if on[k]) or "none"


def _ko(s: str) -> str:
    if s == "none":
        return "보정 없음"
    words, out = s.split("_"), []
    i = 0
    while i < len(words):  # names of two words: foot_flat, self_collision
        two = "_".join(words[i:i + 2])
        k = two if two in PART_KO else words[i]
        out.append(PART_KO[k])
        i += 2 if k == two else 1
    return " + ".join(out)


# every combination of the four, the ones DEFAULT measures first: name, Korean, (foot_flat, swing_clearance_cm,
# self_collision, optimize)
_ALL = [(ff, sw, sc, opt) for opt in (False, True) for sc in (False, True) for sw in (False, True) for ff in (False, True)]
_ALL.sort(key=lambda c: (c[3] and c[1], sum(map(bool, c)) if not c[3] else 4 + sum(map(bool, c))))
SETTINGS = tuple((setting_of(ff, SWING_CM if sw else 0.0, sc, opt), _ko(setting_of(ff, sw, sc, opt)),
                  (ff, SWING_CM if sw else 0.0, sc, opt)) for ff, sw, sc, opt in _ALL)
# measured unless asked otherwise: all but 스윙 발 with 품질 최적화 (the optimisation keeps the feet where the criteria
# want them; lifting the swing foot first adds nothing to 무결함 프레임)
DEFAULT = tuple(s for s, _, (ff, sw, sc, opt) in SETTINGS if not (sw and opt))
PICK_VERSION = 3  # bump when the pick rules change (데이터셋 일괄 처리's 자동 보정 rows are then made again)
# 2: the most 무결함 프레임 (retlens.data_quality), no physics, no motion-change limit; 3: 품질 최적화, swing height per motion
PICK = "pick"  # the 추천 보정 of each motion, as a setting of the summary over several motions
SETTING_KO = {**{s: ko for s, ko, _ in SETTINGS}, PICK: "추천 보정"}
CORRECTIONS = {s: c for s, _, c in SETTINGS}
PICK_NOISE = 1.0  # 무결함 프레임 points: closer than this to the best is as good (the simpler setting wins)
PROBLEM_NOISE = 0.5  # a problem's share changing less than this (points) did not change
REACH_DROP_PCT = 10.0  # 물체 닿음 재현 this many points lower than without corrections: the hands left the props
CONTROLLERS = ("harness", "gmt", "pd")
CONTROLLER_KO = {"harness": "보조 힘", "gmt": "GMT", "pd": "제어기 없음"}
# 부가 physics outcomes: key, table header, name in sentences, value as text ({} = the number), controller
PHYSICS = (
    ("harness_pct", "보조 힘 (체중 %)", "보조 힘", "체중의 {}%", "harness"),
    ("harness_falls", "보조 힘 넘어짐 (회)", "보조 힘 넘어짐", "{}회", "harness"),
    ("gmt_falls", "GMT 넘어짐 (회)", "GMT 넘어짐", "{}회", "gmt"),
    ("gmt_body_err_cm", "GMT 몸 위치 오차 (cm)", "GMT 몸 위치 오차", "{} cm", "gmt"),
    ("pd_falls", "제어기 없음 넘어짐 (회)", "제어기 없음 넘어짐", "{}회", "pd"),
    ("pd_body_err_cm", "제어기 없음 몸 위치 오차 (cm)", "제어기 없음 몸 위치 오차", "{} cm", "pd"),
)
PHYS = {p[0]: p for p in PHYSICS}
QUALITY_KEYS = [dq.GOOD, *dq.KEYS.values()]
PROBLEM_KO = {dq.KEYS[k]: ko for k, ko, *_ in dq.CRITERIA}
SAME_WHY = {"foot_flat": "디딤발 평평이 이 모션을 바꾸지 않음", "self_collision": "몸 겹침이 없어 자기 관통이 할 일이 없음"}


def physics_keys(controllers) -> list[str]:
    """The 부가 physics outcomes measured with these controllers, in PHYSICS order."""
    return [k for k, *_, c in PHYSICS if c in controllers]


END_S = 0.5  # a fall this close to the clip's end is said to be at the end (it may only have moved over the end)


def fall_notes(metrics: dict) -> list[str]:
    """Each fall of one MuJoCo run in words, in the clip and after it (not counted): when, against the clip's end,
    and its first cause (retlens.diagnosis), e.g. "4.1초, 끝나기 0.2초 전: 발 미끄러짐"."""
    from .diagnosis import CAUSE_KO

    clip = metrics.get("clip_s")
    out = []
    for times, diags, after in ((metrics.get("fall_times_s") or [], metrics.get("fall_diagnosis") or [], False),
                                (metrics.get("hold_fall_times_s") or [], metrics.get("hold_fall_diagnosis") or [], True)):
        for i, t in enumerate(times):
            c = (diags[i] if i < len(diags) else {}).get("primary_cause") or "undetermined"
            if after:
                when = f"{t:.1f}초, 모션이 끝난 뒤(세지 않음)"
            elif clip and clip - t <= END_S:
                when = f"{t:.1f}초, 끝나기 {max(clip - t, 0.0):.1f}초 전"
            else:
                when = f"{t:.1f}초"
            out.append(f"{when}: {CAUSE_KO.get(c, c)}")
    return out


def outcomes_of(metrics: dict, controller: str) -> dict:
    """One MuJoCo run's outcomes (retlens.policy_replay.run's metrics, or a saved result's "policy_replay"); its
    falls in words as {controller}_fall_notes."""
    out = {f"{controller}_falls": int(metrics.get("falls") or 0), f"{controller}_fall_notes": fall_notes(metrics)}
    if controller == "harness":
        pull = (metrics.get("harness_force_per_body_weight") or {}).get("mean")
        out["harness_pct"] = None if pull is None else round(100.0 * float(pull), 2)
    else:
        err = metrics.get("body_error_cm")
        out[f"{controller}_body_err_cm"] = None if err is None else round(float(err), 2)
    return out


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def judge(change: float, noise: float = PICK_NOISE) -> int:
    """+1 better, -1 worse, 0 the same: a change of 무결함 프레임 (points) beyond the noise."""
    if not _ok(change) or abs(change) < noise - 1e-9:
        return 0
    return 1 if change > 0 else -1


def sign_test(better: int, worse: int) -> float | None:
    """Two-sided sign test: how likely a split this uneven (or more) is by chance (None: no motion changed)."""
    n = better + worse
    if n == 0:
        return None
    k = min(better, worse)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def n_corrections(setting: str) -> int:
    return sum(bool(c) for c in CORRECTIONS[setting])


def text_of(setting: str, swing_cm: float | None = None) -> str:
    """A setting in words, with its swing height when given ("디딤발 평평 + 스윙 발 1 cm")."""
    ko = SETTING_KO[setting]
    return ko.replace("스윙 발", f"스윙 발 {swing_cm:g} cm") if swing_cm and "스윙 발" in ko else ko


def steps(names: list[str], checks=()) -> int:
    """How many steps measure_motion takes on one motion at most: a load per setting (a plain swing setting's is one
    of the heights tried), each swing height with and without 디딤발 평평 as asked, two runs per check controller.
    Settings found the same as another take none."""
    c = [CORRECTIONS[s] for s in names]
    tuned = {ff for ff, sw, _, _ in c if sw}
    plain = sum(1 for _, sw, sc, opt in c if sw and not sc and not opt)
    return len(names) - plain + len(SWING_GRID_CM) * len(tuned) + 2 * len(checks)


def row_of(label: str, setting: str, metrics: dict, frames: int, corrections: tuple | None = None) -> dict:
    """A setting's row from the motion's metrics (compute_metrics): 무결함 프레임, the problems, 리타게팅 점수 (CLI) and
    물체 닿음 재현, with the corrections it was made with (default: the setting's) and them in words."""
    c = tuple(CORRECTIONS[setting] if corrections is None else corrections)
    row = {"motion": label, "setting": setting, "frames": int(frames), "corrections": list(c),
           "text": text_of(setting, c[1] or None)}
    for k in QUALITY_KEYS:
        v = metrics.get(k)
        row[k] = round(float(v), 2) if _ok(v) else None
    row.update(score=metrics.get("retarget_score"), reach_pct=metrics.get("hand_obj_reach_pct"))
    return row


def excluded_why(row: dict, none: dict | None) -> str | None:
    """Why this setting is not 추천 whatever its 무결함 프레임: the robot's hands reach the props the person touches
    clearly less often than without corrections."""
    if none and _ok(row.get("reach_pct")) and _ok(none.get("reach_pct")) \
            and row["reach_pct"] < none["reach_pct"] - REACH_DROP_PCT:
        return f"물체 닿음 재현 {none['reach_pct']:.0f}% → {row['reach_pct']:.0f}%"
    return None


def pick(rows: list[dict]) -> dict:
    """추천 보정 of one motion from its rows (one per setting, 보정 없음 among them): {"setting", "corrections",
    "text", "excluded": {setting: why}}. The most 무결함 프레임; of the settings within PICK_NOISE of the best, the one
    with the fewest corrections (then the most 무결함 프레임). A motion with no measured row: setting None."""
    ok = [r for r in rows if not r.get("error") and r.get("setting") in CORRECTIONS and _ok(r.get(dq.GOOD))]
    none = next((r for r in ok if r["setting"] == "none"), None)
    excluded, out = {}, set()
    for r in ok:
        why = excluded_why(r, none) if r["setting"] != "none" else None
        if why:
            out.add(r["setting"])
            if not r.get("same_as"):  # said once, on the setting it is the same as
                excluded[r["setting"]] = why
    cand = [r for r in ok if r["setting"] not in out]
    if not cand:
        return {"setting": None, "corrections": None, "text": None, "excluded": excluded}
    best = max(r[dq.GOOD] for r in cand)
    near = [r for r in cand if r[dq.GOOD] > best - PICK_NOISE]
    chosen = min(near, key=lambda r: (n_corrections(r["setting"]), -r[dq.GOOD]))
    corr = chosen.get("corrections") or list(CORRECTIONS[chosen["setting"]])
    return {"setting": chosen["setting"], "corrections": list(corr),
            "text": chosen.get("text") or text_of(chosen["setting"], corr[1] or None), "excluded": excluded}


def best_swing(tried: dict) -> float | None:
    """The swing height to use from {cm: 무결함 프레임}: the lowest within PICK_NOISE of the most (None: none measured)."""
    ok = {cm: g for cm, g in tried.items() if _ok(g)}
    if not ok:
        return None
    top = max(ok.values())
    return min(cm for cm, g in ok.items() if g > top - PICK_NOISE)


def measure_motion(label: str, names: list[str], load, physics=None, checks=(), cancel=None,
                   say=None) -> tuple[list[dict], dict]:
    """One human motion in each setting of names ("none" first) and its 추천 보정: load(foot_flat,
    swing_clearance_cm, self_collision, optimize) -> the motion retargeted that way and measured (an Item with
    .robot and .metrics), the swing settings at the height that suits this motion (best_swing over SWING_GRID_CM,
    the rows' "swing_tried"); then, for 보정 없음 and the pick, a run of each check controller (부가):
    physics(item, controller) -> its metrics (raises policy_runner.Cancelled to stop). A setting that fails is a row
    with its error. say(text, k) before each step, k counting this motion's steps (steps()); cancel() -> True raises
    policy_runner.Cancelled. Returns (rows, pick); the rows end with the pick again as setting PICK when there is
    one."""
    from .policy_runner import Cancelled

    rows, loaded, got, swing = [], {}, {}, {}
    k = 0

    def step(text):
        nonlocal k
        if cancel is not None and cancel():
            raise Cancelled()
        if say is not None:
            say(f"{label}: {text}", k)
        k += 1

    def get(c: tuple, text: str):
        if c not in got:
            step(text)
            got[c] = load(*c)
        return got[c]

    def tune(ff: bool) -> tuple[float, dict]:
        """The swing height for this motion (with or without 디딤발 평평) and {cm: 무결함 프레임} of those tried."""
        if ff not in swing:
            tried = {}
            for cm in SWING_GRID_CM:
                try:
                    tried[cm] = get((ff, cm, False, False), text_of(setting_of(ff, cm, False), cm)).metrics.get(dq.GOOD)
                except Cancelled:
                    raise
                except Exception:
                    tried[cm] = None
            swing[ff] = (best_swing(tried), tried)
        return swing[ff]

    def same_motion(a, b) -> bool:
        ra, rb = getattr(a.robot, "dof_pos", None), getattr(b.robot, "dof_pos", None)
        if ra is None or rb is None or ra.shape != rb.shape:
            return False
        return bool(abs(ra - rb).max() < 1e-9 and abs(a.robot.root_pos - b.robot.root_pos).max() < 1e-9)

    def measured(s: str) -> dict | None:
        return next((r for r in rows if r["setting"] == s and not r.get("error")), None)

    def same_as(s: str) -> tuple[dict, str] | None:
        """(the measured row setting s cannot differ from, why) or None: measure it."""
        ff, sw, sc, opt = CORRECTIONS[s]
        if ff and s != "foot_flat" and "foot_flat" in loaded and "none" in loaded \
                and same_motion(loaded["foot_flat"], loaded["none"]):
            base = measured(setting_of(False, sw, sc, opt))
            if base is not None:
                return base, SAME_WHY["foot_flat"]
        if sc:
            base = measured(setting_of(ff, sw, False, opt))
            if base is not None and base.get(dq.KEYS["collision"]) == 0:
                return base, SAME_WHY["self_collision"]
        return None

    for s in names:
        same = same_as(s)
        if same is not None:
            base, why = same
            rows.append({**{k: v for k, v in base.items() if k not in ("same_as", "same_why")}, "setting": s,
                         "same_as": base.get("same_as") or base["setting"], "same_why": why})
            loaded[s] = loaded[rows[-1]["same_as"]]
            continue
        try:
            ff, sw, sc, opt = CORRECTIONS[s]
            tried = None
            if sw:
                sw, tried = tune(ff)
                if sw is None:
                    raise RuntimeError("스윙 발 높이를 하나도 재지 못했습니다")
            c = (ff, sw, sc, opt)
            new = loaded[s] = get(c, text_of(s, sw or None))
            rows.append(row_of(label, s, new.metrics, new.robot.num_frames, c))
            if tried is not None:
                rows[-1]["swing_tried"] = {f"{cm:g}": (None if g is None else round(float(g), 2))
                                           for cm, g in tried.items()}
        except Cancelled:
            raise
        except Exception as e:
            rows.append({"motion": label, "setting": s, "error": f"{type(e).__name__}: {e}"})
    none_row = next((r for r in rows if r["setting"] == "none" and not r.get("error")), None)
    for r in rows:
        r["excluded"] = excluded_why(r, none_row) if r["setting"] != "none" and not r.get("error") else None
    p = pick(rows)
    if p["setting"] is None:
        return rows, p
    for r in rows:
        r["picked"] = r["setting"] == p["setting"]
    by = {r["setting"]: r for r in rows}
    for c in checks:
        for s in dict.fromkeys(["none", p["setting"]]):
            if s not in loaded:
                continue
            step(f"{by[s].get('text') or SETTING_KO[s]} · {CONTROLLER_KO[c]}")
            try:
                by[s].update(outcomes_of(physics(loaded[s], c), c))
            except Cancelled:
                raise
            except Exception as e:
                by[s][f"{c}_error"] = f"{type(e).__name__}: {e}"
    rows.append({**by[p["setting"]], "setting": PICK, "picked_setting": p["setting"]})
    return rows, p


def _weighted(rows: list[dict], key: str) -> float | None:
    """The share over all the rows' frames together (a long motion counts more)."""
    pairs = [(r[key], r.get("frames") or 0) for r in rows if _ok(r.get(key))]
    total = sum(n for _, n in pairs)
    if not pairs:
        return None
    return sum(v * n for v, n in pairs) / total if total else sum(v for v, _ in pairs) / len(pairs)


def summarize(rows: list[dict]) -> list[dict]:
    """Per setting (SETTINGS order, then PICK; those measured): motions, frames, the quality metrics over all their
    frames ("quality"), its change against 보정 없음 of the same motions ("change": points), for 무결함 프레임 the motions
    better / worse and the sign test's p, the mean of each 부가 physics outcome ("physics"), how many motions have it
    as their 추천 ("picked") and how many left it out ("excluded")."""
    by = {(r["motion"], r["setting"]): r for r in rows if not r.get("error")}
    motions = list(dict.fromkeys(r["motion"] for r in rows))
    out = []
    for s in [s for s, _, _ in SETTINGS] + [PICK]:
        here = [by[(m, s)] for m in motions if (m, s) in by]
        if not here:
            continue
        e = {"setting": s, "text": SETTING_KO[s], "motions": len(here), "frames": sum(r.get("frames") or 0 for r in here),
             "quality": {}, "change": {}, "physics": {}, "better": 0, "worse": 0, "p": None,
             "picked": sum(bool(r.get("picked")) for r in here) if s != PICK else 0,
             "excluded": sum(bool(r.get("excluded")) for r in here)}
        pairs = [(by[(m, s)], by[(m, "none")]) for m in motions if (m, s) in by and (m, "none") in by]
        for key in QUALITY_KEYS:
            v = _weighted(here, key)
            if v is None:
                continue
            e["quality"][key] = v
            if s != "none":
                a = _weighted([r for r, _ in pairs], key)
                b = _weighted([n for _, n in pairs], key)
                if a is not None and b is not None:
                    e["change"][key] = a - b
        if s != "none":
            d = [r[dq.GOOD] - n[dq.GOOD] for r, n in pairs if _ok(r.get(dq.GOOD)) and _ok(n.get(dq.GOOD))]
            e["better"] = sum(judge(x) > 0 for x in d)
            e["worse"] = sum(judge(x) < 0 for x in d)
            e["p"] = sign_test(e["better"], e["worse"])
        for key, *_ in PHYSICS:
            vals = [r[key] for r in here if _ok(r.get(key))]
            if vals:
                e["physics"][key] = sum(vals) / len(vals)
        out.append(e)
    return out


def verdict(e: dict) -> int:
    """A setting's 무결함 프레임 against 보정 없음: +1 better, -1 worse, 0 the same; over several motions only when the
    better / worse split is unlikely by chance (sign test p < 0.05)."""
    change = e["change"].get(dq.GOOD)
    if change is None:
        return 0
    if e["motions"] == 1:
        return judge(change)
    b, w, p = e["better"], e["worse"], e["p"]
    return (1 if b > w else -1) if p is not None and p < 0.05 and b != w else 0


def pct(v) -> str:
    """A share of frames as the page says it."""
    return "–" if not _ok(v) else f"{dq.fmt(v)}%"


def fmt_points(change) -> str:
    """A change of a share in points, signed ("+16", "-0.4", "0")."""
    if not _ok(change):
        return "–"
    d = f"{change:+.0f}" if abs(change) >= 10 else f"{change:+.1f}"
    return "0" if d.lstrip("+-") in ("0", "0.0") else d


def pct_pair(a, b) -> str:
    """'16% → 0%': two shares, with a decimal when whole percents would read the same ('27.4% → 26.8%')."""
    if _ok(a) and _ok(b) and pct(a) == pct(b) and a != b:
        return f"{a:.1f}% → {b:.1f}%"
    return f"{pct(a)} → {pct(b)}"


def problem_changes(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """(fewer, more): the problems that went down / up by PROBLEM_NOISE or more between two rows (or summaries'
    quality dicts), as "바닥 뚫림 16% → 0%", the largest change first."""
    fewer, more = [], []
    for key, ko in PROBLEM_KO.items():
        a, b = before.get(key), after.get(key)
        if not (_ok(a) and _ok(b)) or abs(b - a) < PROBLEM_NOISE:
            continue
        (fewer if b < a else more).append((abs(b - a), f"{ko} {pct_pair(a, b)}"))
    return [t for _, t in sorted(fewer, reverse=True)], [t for _, t in sorted(more, reverse=True)]


def remaining(q: dict, top: int = 3) -> list[str]:
    """The problems still in the most frames ("발 미끄러짐 22%"), the most first."""
    left = sorted(((q[k], ko) for k, ko in PROBLEM_KO.items() if _ok(q.get(k)) and q[k] >= PROBLEM_NOISE), reverse=True)
    return [f"{ko} {pct(v)}" for v, ko in left[:top]]


def physics_line(before: dict, after: dict, keys: list[str], several: bool = False) -> str | None:
    """'부가 (물리 …): 보조 힘 체중의 31.5% → 11.2%, …' for the outcomes measured on both."""
    parts = []
    for k in keys:
        a, b = before.get(k), after.get(k)
        if not (_ok(a) and _ok(b)):
            continue
        head, _, tail = PHYS[k][3].partition("{}")

        def f(v, k=k):
            return f"{v:.1f}".rstrip("0").rstrip(".") if k.endswith("_falls") else f"{v:.1f}"

        parts.append(f"{PHYS[k][2]} {head}{f(a)}{tail} → {f(b)}{tail}")
    if not parts:
        return None
    return ("부가 (물리, 모션 평균" if several else "부가 (물리") + \
        ", 동작 종류에 따라 달라 추천에는 쓰지 않음): " + ", ".join(parts) + "."


def pick_sentences(rows: list[dict], picked: dict, keys: list[str]) -> list[str]:
    """One motion's 추천 보정 in plain words: what it is, 무결함 프레임 before → after, the problems it fixed and added,
    what is left (a correction cannot fix it), the settings left out and the 부가 physics."""
    by = {r["setting"]: r for r in rows if not r.get("error")}
    s, none = picked.get("setting"), by.get("none")
    if s is None or none is None:
        return ["추천할 수 없습니다: 보정 없음을 재지 못했습니다."]
    r = by[s]
    lines = []
    if s == "none":
        lines.append(f"추천: 보정 없음. 무결함 프레임을 {PICK_NOISE:g}%p 넘게 늘리는 보정이 없습니다(지금 {pct(none[dq.GOOD])}).")
    else:
        text = picked.get("text") or r.get("text") or SETTING_KO[s]
        lines.append(f"추천: {text}. 무결함 프레임 {pct(none[dq.GOOD])} → {pct(r[dq.GOOD])}.")
        fewer, more = problem_changes(none, r)
        if fewer:
            lines.append("줄어든 문제: " + ", ".join(fewer) + ".")
        if more:
            lines.append("늘어난 문제: " + ", ".join(more) + ".")
    left = remaining(r)
    if left:
        lines.append("남은 문제: " + ", ".join(left) + ".")
    if picked.get("excluded"):
        lines.append("손이 물체에서 멀어져 뺀 보정: " + ", ".join(f"{by[k].get('text') or SETTING_KO[k]}({why})"
                                                       if k in by else f"{SETTING_KO[k]}({why})"
                                                       for k, why in picked["excluded"].items()) + ".")
    sw = (r.get("corrections") or [0, 0])[1]
    if sw and r.get("swing_tried"):
        lines.append(f"스윙 발 높이는 {', '.join(r['swing_tried'])} cm 중 무결함 프레임이 가장 많은 것 가운데 가장 낮은 "
                     f"{sw:g} cm로 골랐습니다.")
    whys = list(dict.fromkeys(x["same_why"] for x in rows if x.get("same_why")))
    if whys:
        n = sum(bool(x.get("same_why")) for x in rows)
        lines.append(f"결과가 같아 표에서 뺀 조합 {n}개: " + "; ".join(whys) + ".")
    phys = physics_line(none, r, keys)
    if phys:
        lines.append(phys)
    return lines


def explain(rows: list[dict], picks: dict, summary: list[dict], keys: list[str]) -> list[str]:
    """The page's words. One motion: its 추천 (pick_sentences). Several: 무결함 프레임 of all their frames without
    corrections → with each one's 추천, how many motions got better, how the picks fall, what each setting does."""
    from collections import Counter

    motions = list(dict.fromkeys(r["motion"] for r in rows))
    if not motions:
        return []
    if len(motions) == 1:
        m = motions[0]
        return pick_sentences([r for r in rows if r["motion"] == m and r["setting"] != PICK], picks.get(m) or {}, keys)
    by = {e["setting"]: e for e in summary}
    none, mine = by.get("none"), by.get(PICK)
    lines = []
    if none and mine:
        lines.append(f"모션 {len(motions)}개의 모든 프레임 중 무결함 프레임: 보정 없음 {pct(none['quality'].get(dq.GOOD))} → "
                     f"추천 보정 {pct(mine['quality'].get(dq.GOOD))}. {mine['motions']}개 중 {mine['better']}개 좋아지고 "
                     f"{mine['worse']}개 나빠짐.")
        fewer, more = problem_changes(none["quality"], mine["quality"])
        if fewer:
            lines.append("줄어든 문제: " + ", ".join(fewer) + ".")
        if more:
            lines.append("늘어난 문제: " + ", ".join(more) + ".")
        left = remaining(mine["quality"])
        if left:
            lines.append("남은 문제: " + ", ".join(left) + ".")
    counts = Counter(p.get("setting") for p in picks.values() if p.get("setting"))
    if counts:
        lines.append("모션마다 추천: " + ", ".join(f"{SETTING_KO[s]} {n}개" for s, n in counts.most_common()) + "."
                     + (" 스윙 발 높이는 모션마다 고름." if any(CORRECTIONS[s][1] for s in counts) else ""))
    for e in summary:
        if e["setting"] in ("none", PICK) or none is None:
            continue
        lines.append(f"{e['text']}: 무결함 프레임 {pct(none['quality'].get(dq.GOOD))} → {pct(e['quality'].get(dq.GOOD))}, "
                     f"{e['motions']}개 중 {e['better']}개 좋아지고 {e['worse']}개 나빠짐"
                     + (" (우연과 구별되지 않음)" if (e["better"] or e["worse"]) and not verdict(e) else "") + ".")
    if none and mine:
        phys = physics_line(none["physics"], mine["physics"], keys, several=True)
        if phys:
            lines.append(phys)
    return lines
