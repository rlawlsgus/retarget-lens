"""보정 효과 실험: does 리타게팅 점수 say what physics does, and what do the retarget corrections buy?

The same clips are retargeted without corrections, with each correction alone and with all of them (retlens
retarget corrections: 디딤발 평평, 스윙 발 2 cm, 자기 관통), and every retarget is checked in MuJoCo by GMT's
tracking policy (a general tracker, closest to a real robot's controller) and by the pelvis harness (open-loop PD
held up at the pelvis). Then:

  - per setting: the score and the physics outcomes, on average and paired against "no correction" (how many
    clips got better / worse, Wilcoxon signed-rank p);
  - does the score predict physics: Spearman rank correlation of the score (and of each of its parts) with each
    outcome, the outcomes per score grade, and within a clip: when a correction moved the score, did physics move
    the same way.

    python tools/correction_study.py CLIP|DIR|@list.csv ... --out DIR [--jobs 6] [--videos 4]
        [--settings none,foot_flat,swing,self_collision,all] [--controllers gmt,harness] [--robot unitree_g1]

A list file has one clip per line, "group,path" (or a path alone; group = "clips"): the summary splits by group.
Writes <out>/rows.csv and rows.json (one row per clip and setting), summary.md, score_vs_physics.png,
setting_effect.png, and with --videos N side-by-side videos (no correction | all corrections, in --video-controller's
physics) of the N clips whose result changed most. <out>/runs/ keeps each clip and setting's result (and GMT's simulated motion with its
signals, *_sim.npz), so a stopped run resumes. GMT needs the G1; another robot runs the harness only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

SETTINGS = {  # name -> retlens.batch.BatchOptions fields
    "none": {},
    "foot_flat": {"foot_flat": True},
    "swing": {"swing_clearance_cm": 2.0},
    "self_collision": {"self_collision": True},
    "all": {"foot_flat": True, "swing_clearance_cm": 2.0, "self_collision": True},
}
SETTING_KO = {"none": "보정 없음", "foot_flat": "디딤발 평평", "swing": "스윙 발 2 cm", "self_collision": "자기 관통",
              "all": "모두 켬"}
PARTS = ["pose_err_deg", "contact_mismatch_pct", "joint_limit_pct", "self_collision_pct", "planted_slip_pct",
         "penetration_pct", "swing_low_pct", "static_unbalanced_pct"]
PART_KO = {"pose_err_deg": "자세 재현 오차", "contact_mismatch_pct": "발 접촉 불일치", "joint_limit_pct": "관절 한계 걸림",
           "self_collision_pct": "자기 충돌", "planted_slip_pct": "발 미끄러짐", "penetration_pct": "바닥 관통",
           "swing_low_pct": "스윙 발 바닥 근접", "static_unbalanced_pct": "정적 불균형"}
# physics outcomes: key, Korean, lower is better
OUTCOMES = [("gmt_falls_per_min", "GMT 넘어짐 (회/분)"), ("gmt_fell", "GMT 넘어진 클립 (%)"),
            ("gmt_body_err_cm", "GMT 몸 위치 오차 (cm)"), ("gmt_correction_deg", "GMT가 고친 정도 (°)"),
            ("gmt_sat_pct", "GMT 토크 한계 (%)"), ("harness_pct", "보조 힘 (체중 %)"),
            ("harness_falls_per_min", "보조 힘 넘어짐 (회/분)"), ("harness_sat_pct", "보조 힘 토크 한계 (%)"),
            ("pd_falls_per_min", "PD 넘어짐 (회/분)"), ("pd_body_err_cm", "PD 몸 위치 오차 (cm)")]
VERSION = 1  # bump when a run's fields change (runs/ are made again)

_SIMS: dict = {}


def smpl_dir() -> str:
    """The SMPL-X model folder as RetLens finds it (AMASS clips need it), as retlens-cli does."""
    from retlens import paths, settings

    return settings.find_smpl().path or paths.smpl_model_dir()


def clip_list(inputs: list[str]) -> list[tuple[str, str]]:
    from retlens.batch import motion_files

    out = []
    for x in inputs:
        if x.startswith("@"):
            with open(x[1:], encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    group, _, path = line.partition(",") if "," in line else ("clips", "", line)
                    out.append((group.strip(), path.strip()))
        else:
            out += [("clips", p) for p in motion_files([x])]
    return out


def run_name(path: str, setting: str, robot: str) -> str:
    h = hashlib.sha1(json.dumps([VERSION, os.path.abspath(path).lower(), setting, robot]).encode()).hexdigest()[:10]
    return f"{os.path.splitext(os.path.basename(path))[0]}_{setting}_{h}"


def _sim(controller: str, robot: str):
    from retlens import policy_replay as pr
    from retlens.robot_profile import load

    if controller not in _SIMS:
        if load(robot).builtin:
            files = pr.gmt_paths()
            _SIMS[controller] = pr.G1Sim(files["model"], controller, policy_path=files["policy"])
        else:
            _SIMS[controller] = pr.RobotSim(robot, controller)
    return _SIMS[controller]


def measure(task: tuple) -> dict:
    """One clip in one setting: its retarget's row (retlens.batch) and each controller's outcome."""
    group, path, setting, controllers, robot, runs = task
    name = run_name(path, setting, robot)
    out_json = os.path.join(runs, name + ".json")
    if os.path.isfile(out_json):
        with open(out_json, encoding="utf-8") as f:
            return json.load(f)
    from retlens import policy_replay as pr
    from retlens.batch import Batch, BatchOptions
    from retlens.robot_profile import load

    t0 = time.time()
    row = {"group": group, "clip": os.path.splitext(os.path.basename(path))[0], "path": path, "setting": setting}
    try:
        b = Batch(BatchOptions(robot=robot, smpl_model_dir=smpl_dir(), **SETTINGS[setting]))
        r = b.run([path])[0]
        if r.get("error"):
            raise RuntimeError(r["error"])
        row.update({k: r.get(k) for k in ["duration_s", "retarget_score", "grade", "qc", "main_loss", *PARTS]})
        item = b.item_and_labels(path)[0]
        g1 = load(robot).builtin
        for c in controllers:
            if c == "gmt" and not g1:
                continue
            sim = _sim(c, robot)
            ref = pr.Reference.from_motion(item.robot, joints=None if g1 else sim.joint_names)
            res = pr.run(sim, ref, hold_s=1.0)
            m = res.metrics
            minutes = max(m["clip_s"], 1e-6) / 60.0
            row[f"{c}_falls"] = m["falls"]
            row[f"{c}_falls_per_min"] = round(m["falls"] / minutes, 2)
            row[f"{c}_fell"] = 100.0 if m["falls"] else 0.0
            row[f"{c}_body_err_cm"] = m["body_error_cm"]
            row[f"{c}_joint_rmse_deg"] = m["joint_rmse_deg"]
            row[f"{c}_sat_pct"] = round(100 * m["torque_saturated_ratio"], 2)
            row[f"{c}_first_cause"] = m.get("first_fall_cause")
            if c == "gmt":
                row["gmt_correction_deg"] = m.get("policy_correction_deg")
            if c == "harness":
                pull = (m.get("harness_force_per_body_weight") or {}).get("mean")
                row["harness_pct"] = None if pull is None else round(100 * pull, 2)
            if c == "gmt" or setting in ("none", "all"):  # the motions the videos and later looks need
                pr.save_result(res, os.path.join(runs, f"{name}_{c}_sim.npz"), item.robot.joint_names,
                               {"label": row["clip"], "setting": setting, "controller_label": pr.LABELS[c]})
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    row["seconds"] = round(time.time() - t0, 1)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=1)
    return row


# ---------------------------------------------------------------- analysis
def _num(rows, key):
    return [r.get(key) for r in rows]


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _mean(xs):
    xs = [x for x in xs if _ok(x)]
    return sum(xs) / len(xs) if xs else None


def _fmt(v, digits=1) -> str:
    return "–" if not _ok(v) else f"{v:.{digits}f}"


def _spearman(xs, ys):
    from scipy.stats import spearmanr

    pairs = [(x, y) for x, y in zip(xs, ys) if _ok(x) and _ok(y)]
    if len(pairs) < 5 or len({p[0] for p in pairs}) < 2 or len({p[1] for p in pairs}) < 2:
        return None, None, len(pairs)
    rho, p = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
    return float(rho), float(p), len(pairs)


def _wilcoxon(diffs):
    from scipy.stats import wilcoxon

    d = [x for x in diffs if _ok(x) and x != 0]
    if len(d) < 5:
        return None
    return float(wilcoxon(d).pvalue)


def _p(p) -> str:
    if p is None:
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def summarize(rows: list[dict], out: str, settings: list[str], controllers: list[str]) -> str:
    ok = [r for r in rows if not r.get("error")]
    outcomes = [(k, ko) for k, ko in OUTCOMES if any(_ok(r.get(k)) for r in ok)]
    by = {(r["path"], r["setting"]): r for r in ok}
    clips = sorted({r["path"] for r in ok})
    groups = sorted({r["group"] for r in ok})
    L = ["# 보정 효과 실험", "",
         f"- 클립 {len(clips)}개 ({', '.join(f'{g} {len({r['path'] for r in ok if r['group'] == g})}' for g in groups)}), "
         f"설정 {len(settings)}가지 ({', '.join(SETTING_KO[s] for s in settings)}), 물리 {', '.join(controllers)}.",
         f"- 실패한 실행: {len(rows) - len(ok)}개" + (" (" + "; ".join(
             f"{r['clip']} {r['setting']}: {r['error'][:80]}" for r in rows if r.get("error")) + ")" if len(rows) > len(ok) else ""),
         "- 값이 작을수록 좋습니다(점수만 클수록 좋음). 넘어짐은 클립 안에서 센 것이고, 넘어지면 그 시각의 원본 자세에서 다시 시작합니다.", ""]

    def setting_table(subset, title):
        L.append(f"## {title}")
        L.append("")
        head = ["설정", "클립", "리타게팅 점수"] + [ko for _, ko in outcomes]
        L.append("| " + " | ".join(head) + " |")
        L.append("|" + "---|" * len(head))
        for s in settings:
            rs = [r for r in subset if r["setting"] == s]
            if not rs:
                continue
            cells = [SETTING_KO[s], str(len(rs)), _fmt(_mean(_num(rs, "retarget_score")))]
            cells += [_fmt(_mean(_num(rs, k)), 2 if "per_min" in k else 1) for k, _ in outcomes]
            L.append("| " + " | ".join(cells) + " |")
        L.append("")

    setting_table(ok, "설정별 평균 (모든 클립)")
    if len(groups) > 1:
        for g in groups:
            setting_table([r for r in ok if r["group"] == g], f"설정별 평균 ({g})")

    # paired against no correction
    L += ["## 보정 없음과 짝지어 비교", "",
          "같은 클립끼리 뺀 값의 평균입니다. '좋아짐 / 나빠짐'은 그 값이 좋아진·나빠진 클립 수, p는 Wilcoxon 부호 순위 검정입니다"
          "(0.05보다 작으면 우연으로 보기 어렵다는 뜻).", ""]
    head = ["설정", "값", "평균 변화", "좋아짐", "나빠짐", "p"]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for s in settings:
        if s == "none":
            continue
        for k, ko in [("retarget_score", "리타게팅 점수")] + outcomes:
            diffs = []
            for p in clips:
                a, b = by.get((p, "none")), by.get((p, s))
                if a and b and _ok(a.get(k)) and _ok(b.get(k)):
                    diffs.append(b[k] - a[k])
            if not diffs:
                continue
            higher_better = k == "retarget_score"
            better = sum(1 for d in diffs if (d > 0 if higher_better else d < 0))
            worse = sum(1 for d in diffs if (d < 0 if higher_better else d > 0))
            L.append(f"| {SETTING_KO[s]} | {ko} | {_fmt(_mean(diffs), 2)} | {better} | {worse} | {_p(_wilcoxon(diffs))} |")
    L.append("")

    # does the score predict physics
    L += ["## 점수가 물리 결과를 맞히는지", "",
          "Spearman 순위 상관입니다. 점수가 높을수록 물리 값이 작아지면(좋아지면) 음수입니다. -1에 가까울수록 잘 맞힙니다. "
          "'보정 없음만'은 클립마다 한 번씩만 센 것입니다.", ""]
    head = ["물리 값", "모든 실행 ρ", "p", "n", "보정 없음만 ρ", "p", "n"]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    base = [r for r in ok if r["setting"] == "none"]
    for k, ko in outcomes:
        rho, p, n = _spearman(_num(ok, "retarget_score"), _num(ok, k))
        rho0, p0, n0 = _spearman(_num(base, "retarget_score"), _num(base, k))
        L.append(f"| {ko} | {_fmt(rho, 2)} | {_p(p)} | {n} | {_fmt(rho0, 2)} | {_p(p0)} | {n0} |")
    L.append("")
    L += ["### 점수 등급별", ""]
    head = ["등급", "실행 수"] + [ko for k, ko in outcomes]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for grade in ("좋음", "보통", "나쁨"):
        rs = [r for r in ok if f"({grade})" in str(r.get("grade") or "")]  # "92 (좋음)"
        if rs:
            L.append("| " + " | ".join([grade, str(len(rs))] + [_fmt(_mean(_num(rs, k)), 2 if "per_min" in k else 1)
                                                               for k, _ in outcomes]) + " |")
    L.append("")
    L += ["### 클립 안에서: 보정이 점수를 바꿨을 때 물리도 같은 쪽으로 움직였나", "",
          "보정 없음 대비 점수가 2점 넘게 바뀐 (클립, 설정) 쌍만 봅니다. '같은 쪽'은 점수가 오르면 물리 값이 줄고(좋아지고), "
          "점수가 내리면 물리 값이 는 경우입니다. 물리 값이 그대로인 쌍은 뺐습니다.", ""]
    head = ["물리 값", "쌍", "같은 쪽", "반대쪽", "같은 쪽 비율"]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for k, ko in outcomes:
        same = opp = 0
        for p in clips:
            a = by.get((p, "none"))
            for s in settings:
                b = by.get((p, s))
                if s == "none" or not a or not b or not all(_ok(x) for x in (a.get("retarget_score"), b.get("retarget_score"),
                                                                             a.get(k), b.get(k))):
                    continue
                ds, dk = b["retarget_score"] - a["retarget_score"], b[k] - a[k]
                if abs(ds) <= 2 or dk == 0:
                    continue
                if (ds > 0) == (dk < 0):
                    same += 1
                else:
                    opp += 1
        if same + opp:
            L.append(f"| {ko} | {same + opp} | {same} | {opp} | {100 * same / (same + opp):.0f}% |")
    L.append("")
    L += ["### 점수의 부분별 (보정 없음만)", "",
          "점수를 이루는 지표 하나하나와 물리 값의 Spearman 순위 상관입니다. 양수면 그 지표가 클수록(나쁠수록) 물리도 나쁩니다.", ""]
    keys = [k for k, _ in outcomes if k in ("gmt_falls_per_min", "gmt_body_err_cm", "gmt_correction_deg", "harness_pct")]
    head = ["지표"] + [dict(OUTCOMES)[k] for k in keys]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for part in PARTS:
        cells = [PART_KO[part]]
        for k in keys:
            rho, p, n = _spearman(_num(base, part), _num(base, k))
            cells.append("–" if rho is None else f"{rho:+.2f}" + (" *" if p is not None and p < 0.05 else ""))
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "\\* p < 0.05", ""]
    path = os.path.join(out, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return path


def plots(rows: list[dict], out: str, settings: list[str]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ok = [r for r in rows if not r.get("error")]
    made = []
    keys = [k for k in ("gmt_body_err_cm", "gmt_falls_per_min", "harness_pct") if any(_ok(r.get(k)) for r in ok)]
    if keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.4))
        axes = [axes] if len(keys) == 1 else axes
        colors = {"none": "#c0392b", "foot_flat": "#2e86c1", "swing": "#28b463", "self_collision": "#8e44ad",
                  "all": "#212f3d"}
        for ax, k in zip(axes, keys):
            for s in settings:
                rs = [r for r in ok if r["setting"] == s and _ok(r.get(k)) and _ok(r.get("retarget_score"))]
                ax.scatter([r["retarget_score"] for r in rs], [r[k] for r in rs], s=18, alpha=0.75,
                           color=colors.get(s), label=SETTING_KO[s])
            rho, p, n = _spearman(_num(ok, "retarget_score"), _num(ok, k))
            ax.set_xlabel("리타게팅 점수")
            ax.set_ylabel(dict(OUTCOMES)[k])
            ax.set_title(f"ρ = {_fmt(rho, 2)} (n = {n})")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(out, "score_vs_physics.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    by = {(r["path"], r["setting"]): r for r in ok}
    clips = sorted({r["path"] for r in ok})
    keys = [k for k in ("retarget_score", "gmt_body_err_cm", "gmt_falls_per_min", "harness_pct")
            if any(_ok(r.get(k)) for r in ok)]
    others = [s for s in settings if s != "none"]
    if others and keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8))
        axes = [axes] if len(keys) == 1 else axes
        for ax, k in zip(axes, keys):
            means, colors = [], []
            for s in others:
                d = [by[(p, s)][k] - by[(p, "none")][k] for p in clips
                     if (p, s) in by and (p, "none") in by and _ok(by[(p, s)].get(k)) and _ok(by[(p, "none")].get(k))]
                m, pv = _mean(d) or 0.0, _wilcoxon(d)
                means.append(m)
                good = (m > 0) if k == "retarget_score" else (m < 0)
                colors.append("#b3b6b7" if pv is None or pv >= 0.05 else "#28b463" if good else "#c0392b")
            ax.bar([SETTING_KO[s] for s in others], means, color=colors)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title(("리타게팅 점수" if k == "retarget_score" else dict(OUTCOMES)[k]) + " 변화")
            ax.tick_params(axis="x", rotation=30)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("보정 없음 대비 평균 변화 (초록 = 좋아짐, 빨강 = 나빠짐, 회색 = 우연과 구별되지 않음: Wilcoxon p ≥ 0.05)")
        fig.tight_layout()
        p = os.path.join(out, "setting_effect.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


def videos(rows: list[dict], out: str, n: int, robot: str, controller: str = "gmt") -> list[str]:
    """Side by side (no correction | all corrections) in one controller's physics, of the n clips whose result
    changed most there (GMT: falls and body error; the harness: its force)."""
    from retlens import compare, robot_profile
    from retlens.io.robot import load_robot_npz
    from retlens.video import VideoSpec, find_ffmpeg, render

    ff = find_ffmpeg()
    if not ff or n <= 0:
        return []
    ok = {(r["path"], r["setting"]): r for r in rows if not r.get("error")}
    change = []
    key = "gmt_body_err_cm" if controller == "gmt" else "harness_pct"
    for (p, s), r in ok.items():
        a = ok.get((p, "none"))
        if s != "all" or not a or not _ok(a.get(key)) or not _ok(r.get(key)):
            continue
        falls = abs((a.get(f"{controller}_falls") or 0) - (r.get(f"{controller}_falls") or 0)) * 10
        change.append((falls + (abs(a[key] - r[key]) if controller == "gmt" else a[key] - r[key]), p))
    prof = robot_profile.load(robot)
    vdir = os.path.join(out, "videos")
    os.makedirs(vdir, exist_ok=True)
    made = []
    for _, p in sorted(change, reverse=True)[:n]:
        parts = []
        for s in ("none", "all"):
            r = ok[(p, s)]
            sim = os.path.join(out, "runs", f"{run_name(p, s, robot)}_{controller}_sim.npz")
            item = compare.load_item(p, robot=robot, log=None, smpl_model_dir=smpl_dir(), **{
                "foot_flat": SETTINGS[s].get("foot_flat", False), "self_collision": SETTINGS[s].get("self_collision", False),
                "swing_clearance": SETTINGS[s].get("swing_clearance_cm", 0.0) / 100.0})
            what = (f"물리: GMT, {SETTING_KO[s]} (점수 {_fmt(r.get('retarget_score'), 0)}, "
                    f"넘어짐 {r.get('gmt_falls')}, 몸 위치 오차 {_fmt(r.get('gmt_body_err_cm'))} cm)" if controller == "gmt" else
                    f"물리: 보조 힘, {SETTING_KO[s]} (점수 {_fmt(r.get('retarget_score'), 0)}, "
                    f"보조 힘 체중의 {_fmt(r.get('harness_pct'), 0)}%, 넘어짐 {r.get('harness_falls')})")
            spec = VideoSpec(title=r["clip"], robot=load_robot_npz(sim), model=prof.mjcf, model_digest=prof.digest,
                             what=what, human=item.human, ref=item.robot)
            v = os.path.join(vdir, f"{r['clip']}_{controller}_{s}.mp4")
            render(spec, v)
            parts.append(v)
        both = os.path.join(vdir, f"{ok[(p, 'none')]['clip']}_{controller}_비교.mp4")
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", parts[0], "-i", parts[1], "-filter_complex",
                        "[0:v][1:v]hstack=inputs=2,scale=1920:-2", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                        both], check=True)
        made.append(both)
    return made


def write_rows(rows: list[dict], out: str) -> None:
    with open(os.path.join(out, "rows.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, "rows.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", help="motion files, folders, or @list.csv (group,path per line)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--controllers", default="gmt,harness")
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 3)))
    ap.add_argument("--videos", type=int, default=0, help="side-by-side videos of the clips the corrections changed most")
    ap.add_argument("--video-controller", default="gmt", choices=("gmt", "harness"))
    args = ap.parse_args()
    settings = [s for s in args.settings.split(",") if s]
    controllers = [c for c in args.controllers.split(",") if c]
    if "none" not in settings or any(s not in SETTINGS for s in settings):
        ap.error(f"--settings: from {', '.join(SETTINGS)}, with none")
    clips = clip_list(args.inputs)
    runs = os.path.join(args.out, "runs")
    os.makedirs(runs, exist_ok=True)
    # no correction first for every clip: a file read once (an FBX through Blender) is cached before the others
    tasks = [(g, p, s, controllers, args.robot, runs) for s in settings for g, p in clips]
    rows, t0 = [], time.time()
    with Pool(args.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(measure, tasks), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
    order = {s: i for i, s in enumerate(settings)}
    rows.sort(key=lambda r: (r["group"], r["clip"], order[r["setting"]]))
    write_rows(rows, args.out)
    summary = summarize(rows, args.out, settings, controllers)
    made = plots(rows, args.out, settings) + videos(rows, args.out, args.videos, args.robot, args.video_controller)
    print(json.dumps({"summary": summary, "rows": len(rows), "errors": sum(bool(r.get("error")) for r in rows),
                      "files": made, "seconds": round(time.time() - t0)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
