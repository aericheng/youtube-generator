"""summary.md + judgement.json from the experiment CSV/JSON files, following SPEC.md section 8 (pre-registered, 2026-12-03).

    python summarize.py [--out .]

The judgement functions (judge_A, judge_B, judge_C, judge_D) are pure functions of rows read from the CSVs so that
test_ep03.py can drive every branch of the ordered rules.  Comparisons use the 1e-9 tolerance of SPEC section 8
("|x - threshold| <= 1e-9 counts as equal to the threshold").  Means are arithmetic means over seeds, +- is the sample
standard deviation (n-1).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-9
CODE_FILES = ("summarize.py", "experiments.py", "scene.py", "field.py", "render3.py")


# ----------------------------------------------------------------------------- helpers
def ge(x, thr):
    return x >= thr - TOL


def le(x, thr):
    return x <= thr + TOL


def lt(x, thr):
    return x < thr - TOL


def gt(x, thr):
    return x > thr + TOL


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    if x is None or x == "":
        return None
    return float(x)


def rjson(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def by(rows, **flt):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in flt.items())]


def seeds_of(rows):
    return sorted({int(r["seed"]) for r in rows})


def per_seed(rows, col, **flt):
    """{seed: float} for the rows matching flt."""
    return {int(r["seed"]): num(r[col]) for r in by(rows, **flt)}


# ----------------------------------------------------------------------------- A
def judge_A(final, cap, meta):
    seeds = seeds_of(final)
    P = lambda v, c: per_seed(final, c, variant=v)
    bg = {v: P(v, "psnr_bg") for v in "abc"}
    fg = {v: P(v, "psnr_fg") for v in "abc"}
    bg_gain = [bg["c"][s] - max(bg["a"][s], bg["b"][s]) for s in seeds]
    fg_delta = [fg["c"][s] - max(fg["a"][s], fg["b"][s]) for s in seeds]
    J = dict(bg_gain_db_per_seed=bg_gain, bg_gain_db_mean=mean(bg_gain), bg_gain_db_min=min(bg_gain),
             fg_delta_db_per_seed=fg_delta, fg_delta_db_mean=mean(fg_delta), fg_delta_db_min=min(fg_delta))
    m = {v: mean(list(P(v, "fg_depth_rel_med").values())) for v in "abc"}
    den = min(m["a"], m["b"])
    J["fg_depth_ratio"] = None if den == 0 else m["c"] / den
    J["fg_depth_ok"] = None if den == 0 else bool(le(m["c"], 1.25 * den))
    bm, bmin, fm, fmin = J["bg_gain_db_mean"], J["bg_gain_db_min"], J["fg_delta_db_mean"], J["fg_delta_db_min"]
    if ge(bm, 1.0) and ge(bmin, 1.0) and ge(fm, -0.3) and ge(fmin, -0.3):
        v = "helps"
    elif le(bm, -0.3):
        v = "worse"
    elif ge(bm, 0.3):
        v = "partly"
    else:
        v = "does_not_hold"
    J["verdict"] = v
    reasons = []
    if v == "partly":
        if lt(bm, 1.0):
            reasons.append("bg_gain_below_1.0")
        if ge(bm, 1.0) and lt(bmin, 1.0):
            reasons.append("bg_gain_not_every_seed")
        if lt(fm, -0.3):
            reasons.append("fg_loss_over_0.3")
        if ge(fm, -0.3) and lt(fmin, -0.3):
            reasons.append("fg_loss_not_every_seed")
    J["partly_reason"] = reasons if v == "partly" else None
    J["partly_reason_primary"] = reasons[0] if (v == "partly" and reasons) else None
    capnear = lambda var: {int(r["seed"]): num(r["cells_finest"]) for r in cap if r["variant"] == var and r["region"] == "near"}
    cc, cb = capnear("c"), capnear("b")
    mb = mean(list(cb.values()))
    J["cells_finest_near_ratio"] = None if (not mb) else mean(list(cc.values())) / mb
    note = None
    if v in ("worse", "does_not_hold"):
        reading = "n/a"
    elif any(x == 0 for x in cb.values()) or J["cells_finest_near_ratio"] is None:
        reading, note = "n/a", "cells_finest(b, near) = 0 for at least one seed (ratio undefined)"
    elif ge(J["cells_finest_near_ratio"], 2.0):
        reading = "doubled"
    else:
        reading = "not_doubled"
    J["capacity_reading"] = reading
    if note:
        J["capacity_reading_note"] = note
    J["steps"] = meta.get("steps") if meta else None
    J["batch_rays"] = meta.get("batch_rays") if meta else None
    J["n_samples"] = meta.get("n_samples") if meta else None
    return J


# ----------------------------------------------------------------------------- B
def _curve(curves, variant, seed):
    pts = sorted([(int(r["step"]), float(r["train_wall_s"]), float(r["psnr_all"])) for r in curves
                  if r["variant"] == variant and int(r["seed"]) == seed])
    return pts


def b_rule0(curves, seeds):
    """Returns (zero_a, {variant: zero_b}) for variants iii and iii_prime (rule 0 of SPEC 3)."""
    zero_a = False
    for s in seeds:
        c = _curve(curves, "ii", s)
        if c and lt(c[-1][2] - c[0][2], 1.0):
            zero_a = True
    zero_b = {}
    for v in ("iii", "iii_prime"):
        z = False
        for s in seeds:
            tgt = _curve(curves, "ii", s)[-1][2]
            cv = _curve(curves, v, s)
            first = next((i for i, p in enumerate(cv) if ge(p[2], tgt)), None)
            if first == 0:
                z = True
        zero_b[v] = z
    return zero_a, zero_b


def b_speed_rows(curves, seeds):
    """Per (variant, seed) speed rows for i, iii, iii_prime including the rule-0 nulling of SPEC 3."""
    zero_a, zero_b = b_rule0(curves, seeds)
    rows = []
    for v in ("iii", "iii_prime", "i"):
        for s in seeds:
            ii = _curve(curves, "ii", s)
            tgt, t_fin = ii[-1][2], ii[-1][1]
            cv = _curve(curves, v, s)
            first = next((p for p in cv if ge(p[2], tgt)), None)
            reached = first is not None
            t_reach = first[1] if reached else None
            sp = (t_fin / t_reach) if reached and t_reach > 0 else None
            if v != "i" and (zero_a or zero_b[v]):
                sp = None
            # (iii) curve at wall = t_fin: linear interpolation, nearest endpoint outside the range
            w = np.array([p[1] for p in cv])
            q = np.array([p[2] for p in cv])
            extrap = bool(t_fin > w[-1] or t_fin < w[0])
            at = float(np.interp(t_fin, w, q))
            rows.append(dict(variant=v, seed=s, target_psnr_db=tgt, t_final_ii_s=t_fin, t_reach_s=t_reach, speedup=sp,
                             reached=reached, psnr_at_equal_time_db=at, equal_time_diff_db=at - tgt,
                             extrapolated=extrap))
    return rows, zero_a, zero_b


def _speed_verdict(rows, zero_a, zero_b_v):
    if zero_a:
        return None, "baseline_not_trained"
    if zero_b_v:
        return None, "reached_at_first_eval"
    if any(not r["reached"] for r in rows):
        return "never_reaches", None
    sp = [r["speedup"] for r in rows]
    m, mn = mean(sp), min(sp)
    if ge(m, 1.5) and ge(mn, 1.2):
        return "faster", None
    if ge(m, 1.1):
        return "somewhat_faster", None
    return "no_gain", None


def judge_B(curves, final, viol, meta):
    seeds = seeds_of(curves)
    rows, zero_a, zero_b = b_speed_rows(curves, seeds)
    J = {}
    r3 = [r for r in rows if r["variant"] == "iii"]
    rp = [r for r in rows if r["variant"] == "iii_prime"]
    J["target_psnr_db"] = [r["target_psnr_db"] for r in r3]
    for tag, rr, key in (("", r3, "iii"), ("_prime", rp, "iii_prime")):
        sp = [r["speedup"] for r in rr]
        v, why = _speed_verdict(rr, zero_a, zero_b[key])
        J[f"speed_verdict{tag}"] = v
        J[f"speed_verdict{tag}_reason"] = why
        if tag == "":
            J["speedup_per_seed"] = sp
            J["speedup_mean"] = None if any(x is None for x in sp) else mean(sp)
            J["speedup_min"] = None if any(x is None for x in sp) else min(sp)
            J["n_seeds_never_reached"] = int(sum(not r["reached"] for r in rr))
        else:
            J["speedup_prime_per_seed"] = sp
            J["speedup_prime_mean"] = None if any(x is None for x in sp) else mean(sp)
            J["speedup_prime_min"] = None if any(x is None for x in sp) else min(sp)
    J["rule0"] = dict(a_baseline_not_trained=zero_a, b_reached_at_first_eval=zero_b)
    fin = lambda v: per_seed(final, "psnr_all", variant=v)
    gap = [fin("iii")[s] - fin("ii")[s] for s in seeds]
    J["final_gap_db"] = mean(gap)
    J["final_gap_db_per_seed"] = gap
    J["quality"] = "same" if le(abs(J["final_gap_db"]), 0.3) else ("iii_better" if gt(J["final_gap_db"], 0.3) else "iii_worse")
    J["equal_time_diff_db"] = mean([r["equal_time_diff_db"] for r in r3])
    J["equal_time_extrapolated_seeds"] = int(sum(r["extrapolated"] for r in r3))
    vv = lambda stepsel: [num(r["viol_mass"]) for r in viol if r["variant"] == "iii" and int(r["stage_k"]) == 1
                          and int(r["step"]) == stepsel]
    steps = sorted({int(r["step"]) for r in viol if r["variant"] == "iii"})
    if steps:
        J["viol_mass_1_final"] = mean(vv(steps[-1]))
        J["viol_mass_1_early"] = mean(vv(steps[0]))
        J["viol_mass_1_steps"] = dict(early=steps[0], final=steps[-1])
        J["bound_ok"] = None if J["viol_mass_1_final"] is None else bool(le(J["viol_mass_1_final"], 0.02))
        J["bound_ok_early"] = None if J["viol_mass_1_early"] is None else bool(le(J["viol_mass_1_early"], 0.02))
    J["vs_single_pass_db"] = mean([fin("iii")[s] - fin("i")[s] for s in seeds])
    J["ms_per_step"] = {v: mean(list(per_seed(final, "ms_per_step", variant=v).values())) for v in ("i", "ii", "iii", "iii_prime")}
    J["steps"] = meta.get("steps") if meta else None
    J["n_samples"] = meta.get("n_samples") if meta else None
    return J, rows


def write_speedup(out_dir):
    curves = rcsv(os.path.join(out_dir, "curves.csv"))
    rows, _, _ = b_speed_rows(curves, seeds_of(curves))
    cols = ["variant", "seed", "target_psnr_db", "t_final_ii_s", "t_reach_s", "speedup", "reached", "psnr_at_equal_time_db",
            "equal_time_diff_db"]
    with open(os.path.join(out_dir, "speedup.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r[c] is None else r[c] for c in cols])


def b_posthoc(curves):
    """SPEC 11.5 (post-hoc, descriptive; NO threshold, NO verdict).  Pure function of the B curves; not called by judge_B.

    vs_single: for v in (iii, iii'), seed s: target = (i)'s psnr_all at its final step on the 12 curve views; t_reach = train_wall_s of the
    first point of v's curve with psnr_all >= target (null if never); ratio = (i) final train_wall_s / t_reach.
    ii_gain_per_seed: (ii) final-step psnr_all minus first-evaluation psnr_all on the 12 curve views (the numbers behind rule 0a)."""
    seeds = seeds_of(curves)
    vs = {}
    for v in ("iii", "iii_prime"):
        tgt, t_reach, ratio, first_eval = [], [], [], []
        for s in seeds:
            ci, cv = _curve(curves, "i", s), _curve(curves, v, s)
            t_i, w_i = ci[-1][2], ci[-1][1]
            k = next((j for j, p in enumerate(cv) if ge(p[2], t_i)), None)
            tr = cv[k][1] if k is not None else None
            tgt.append(t_i)
            t_reach.append(tr)
            ratio.append(w_i / tr if tr is not None and tr > 0 else None)
            first_eval.append(k == 0)
        vs[v] = dict(target_psnr_db_per_seed=tgt, t_final_i_s_per_seed=[_curve(curves, "i", s)[-1][1] for s in seeds],
                     t_reach_s_per_seed=t_reach, ratio_per_seed=ratio,
                     ratio_mean=None if any(x is None for x in ratio) else mean(ratio),
                     n_seeds_not_reached=int(sum(x is None for x in t_reach)),
                     n_seeds_reached_at_first_eval=int(sum(first_eval)), reached_at_first_eval_per_seed=first_eval)
    gain = []
    for s in seeds:
        c = _curve(curves, "ii", s)
        gain.append(c[-1][2] - c[0][2])
    return dict(note="post-hoc (SPEC 11.5): descriptive only, not a judgement; a seed that reaches the target at the first evaluation "
                     "point gives only a lower bound on the ratio", vs_single=vs, ii_gain_per_seed=gain)


# ----------------------------------------------------------------------------- C
def c_verdict(F0_mean, rel_mean, n_le_m30, dpsnr_mean):
    if lt(F0_mean, 0.01):
        return "not_testable"
    big = le(rel_mean, -0.30) and n_le_m30 >= 2
    if big and gt(dpsnr_mean, 0.3):
        return "removes_and_improves"
    if big and lt(dpsnr_mean, -0.3):
        return "costs_quality"
    if big:
        return "removes"
    if le(rel_mean, -0.10):
        return "partly"
    return "no_effect"


def judge_C_one(final, n):
    seeds = seeds_of(final)
    P = lambda lam, c: per_seed(final, c, n_views=n, lam=lam)
    # lam values are written with repr; match numerically
    def sel(lam, c):
        return {int(r["seed"]): num(r[c]) for r in final if int(r["n_views"]) == n and abs(float(r["lam"]) - lam) < 1e-12}
    F = {lam: sel(lam, "floater_front_mean") for lam in (0.0, 0.01, 0.1)}
    ps = {lam: sel(lam, "psnr_all") for lam in (0.0, 0.01, 0.1)}
    J = dict(F0_mean=mean(list(F[0.0].values())), F1_mean=mean(list(F[0.01].values())), F2_mean=mean(list(F[0.1].values())))
    J["testable"] = bool(ge(J["F0_mean"], 0.01))

    def rel(lam):
        out = []
        for s in seeds:
            f0, f1 = F[0.0][s], F[lam][s]
            out.append((0.0 if f1 == 0 else 1.0) if f0 == 0 else (f1 - f0) / f0)
        return out
    for tag, lam in (("1", 0.01), ("2", 0.1)):
        r = rel(lam)
        J[f"rel{tag}_per_seed"] = r
        J[f"rel{tag}_mean"] = mean(r)
        # F0[s] = 0 with F1[s] > 0 is rel = +1.0 (never counts); F0[s] = 0 and F1[s] = 0 is rel = 0
        J[f"n_seeds_rel{tag}_le_m30"] = int(sum(le(x, -0.30) for x in r))
        J[f"dpsnr{tag}_mean"] = mean([ps[lam][s] - ps[0.0][s] for s in seeds])
    J["verdict"] = c_verdict(J["F0_mean"], J["rel1_mean"], J["n_seeds_rel1_le_m30"], J["dpsnr1_mean"])
    J["lam01_verdict"] = c_verdict(J["F0_mean"], J["rel2_mean"], J["n_seeds_rel2_le_m30"], J["dpsnr2_mean"])
    J["monotone"] = bool(J["F0_mean"] > J["F1_mean"] > J["F2_mean"])
    d15 = {lam: mean(list(sel(lam, "dist15_mean").values())) for lam in (0.0, 0.01)}
    J["dist15_ratio"] = None if not d15[0.0] else d15[0.01] / d15[0.0]
    J["compact"] = None if J["dist15_ratio"] is None else bool(le(J["dist15_ratio"], 0.8))
    fd = {lam: mean(list(sel(lam, "fg_depth_rel_med").values())) for lam in (0.0, 0.01)}
    J["fg_depth_ratio"] = None if not fd[0.0] else fd[0.01] / fd[0.0]
    J["fg_depth_worse"] = None if J["fg_depth_ratio"] is None else bool(gt(J["fg_depth_ratio"], 1.25))
    return J


def judge_C(final, curves, meta):
    J = {f"N{n}": judge_C_one(final, n) for n in (10, 120)}
    J["primary"], J["secondary"] = J["N10"]["verdict"], J["N120"]["verdict"]
    for n in (10, 120):
        J[f"N{n}"]["steps"] = meta.get("steps") if meta else None
    return J


# ----------------------------------------------------------------------------- D / E
def judge_D(d_dir):
    s = rjson(os.path.join(d_dir, "D_summary.json"))
    s2 = rjson(os.path.join(d_dir, "s_space_summary.json"))
    J = {k.split(".", 1)[1]: v for k, v in s.items()}
    J["s_space_uniformity"] = s2["s_space_uniformity"]
    for k in ("frac_t_le_1", "frac_t_le_10", "frac_t_le_100", "frac_t_le_1_tlinear", "frac_t_le_10_tlinear", "frac_t_le_100_tlinear"):
        J[k] = s2[k]
    return J


def judge_E(out):
    p = os.path.join(out, "E", "final.csv")
    if not os.path.exists(p):
        return None
    rows = rcsv(p)
    gain = {}
    for res in (256, 128, 64):
        a = [float(r["psnr_all"]) for r in rows if r["variant"] == "ipe" and int(r["res"]) == res]
        b = [float(r["psnr_all"]) for r in rows if r["variant"] == "point" and int(r["res"]) == res]
        gain[res] = float(np.mean(a) - np.mean(b))
    if any(le(g, -0.5) for g in gain.values()):
        v = "hurts"
    elif ge(gain[64], 0.5) and ge(gain[64] - gain[256], 0.3):
        v = "helps_at_low_res"
    elif all(ge(g, 0.5) for g in gain.values()):
        v = "helps_everywhere"
    elif all(abs(g) < 0.5 - TOL for g in gain.values()):
        v = "no_difference"
    else:
        v = "mixed"
    return dict(verdict=v, gain={str(k): g for k, g in gain.items()})


# ----------------------------------------------------------------------------- markdown
def pm(v, nd=2):
    m, s = mean(v), sd(v)
    return "n/a" if m is None else (f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}")


def md_B(a, B, fin, title, d="B"):
    a(f"## {title}\n")
    a("| 變體 | psnr_all（24 張） | ms/step | peak MiB | 每光線 (cheap, big) |\n|---|---|---|---|---|")
    for v, nm in (("i", "(i) 單階段"), ("ii", "(ii) coarse+fine"), ("iii", "(iii) proposal 16"), ("iii_prime", "(iii′) proposal 32")):
        g = lambda c: [num(r[c]) for r in by(fin, variant=v)]
        q = by(fin, variant=v)[0]
        a(f"| {nm} | {pm(g('psnr_all'))} 〔{d}/final.csv｜psnr_all｜variant={v}〕 | {pm(g('ms_per_step'), 1)} | {pm(g('peak_mem_mb'), 0)} | "
          f"({q['n_queries_cheap']}, {q['n_queries_big']}) |")
    a("")
    a(f"- 規則 0：{B['rule0']}")
    a(f"- `B.speed_verdict` = **{B['speed_verdict']}**（reason {B['speed_verdict_reason']}）；speedup per seed {B['speedup_per_seed']}；"
      f"mean {B['speedup_mean']}、min {B['speedup_min']}；未達標 seed 數 {B['n_seeds_never_reached']}〔{d}/speedup.csv｜speedup｜variant=iii〕")
    a(f"- `B.speed_verdict_prime` = **{B['speed_verdict_prime']}**（reason {B['speed_verdict_prime_reason']}）；mean {B['speedup_prime_mean']}")
    a(f"- `B.quality` = **{B['quality']}**（final_gap_db {B['final_gap_db']:.3f}；per seed {['%.3f' % x for x in B['final_gap_db_per_seed']]}）"
      f"〔{d}/final.csv｜psnr_all｜iii − ii〕")
    a(f"- `B.equal_time_diff_db` = {B['equal_time_diff_db']:.3f}（外插的 seed 數 {B['equal_time_extrapolated_seeds']}）〔{d}/speedup.csv｜equal_time_diff_db｜variant=iii〕")
    if "viol_mass_1_final" in B:
        a(f"- `B.viol_mass_1_final` = {B['viol_mass_1_final']}、`B.viol_mass_1_early` = {B['viol_mass_1_early']}；"
          f"`B.bound_ok` = {B['bound_ok']}、`B.bound_ok_early` = {B['bound_ok_early']}〔{d}/violation.csv｜viol_mass｜variant=iii, stage_k=1〕")
    a(f"- `B.vs_single_pass_db`（iii − i）= {B['vs_single_pass_db']:.3f}；ms/step = {B['ms_per_step']}\n")


def md_C(a, JC, fin, title, d="C"):
    a(f"## {title}\n")
    a("| N | λ | psnr_all | floater_front_mean | dist15_mean | s_std_mean | fg_depth_rel_med |\n|---|---|---|---|---|---|---|")
    for n in (10, 120):
        for lam in (0.0, 0.01, 0.1):
            rr = [r for r in fin if int(r["n_views"]) == n and abs(float(r["lam"]) - lam) < 1e-12]
            g = lambda c: [num(r[c]) for r in rr]
            a(f"| {n} | {lam:g} | {pm(g('psnr_all'))} | {pm(g('floater_front_mean'), 4)} 〔{d}/final.csv｜floater_front_mean｜n_views={n}, lam={lam:g}〕 | "
              f"{pm(g('dist15_mean'), 4)} | {pm(g('s_std_mean'), 4)} | {pm(g('fg_depth_rel_med'), 4)} |")
    a("")
    for n in (10, 120):
        c = JC[f"N{n}"]
        a(f"- N={n}：`verdict` = **{c['verdict']}**（F0 {c['F0_mean']:.4f}、F1 {c['F1_mean']:.4f}、F2 {c['F2_mean']:.4f}；rel1 平均 {c['rel1_mean']:.3f}，"
          f"≤−30% 的 seed {c['n_seeds_rel1_le_m30']}；dpsnr1 {c['dpsnr1_mean']:.3f} dB）；`lam01_verdict` = {c['lam01_verdict']}；"
          f"monotone = {c['monotone']}；compact = {c['compact']}（dist15_ratio {c['dist15_ratio']}）；fg_depth_worse = {c['fg_depth_worse']}")
    a(f"- `C.primary` = {JC['primary']}；`C.secondary` = {JC['secondary']}\n")


def md_posthoc(a, P):
    a("### 事後補加（不是判定；比較對象是單階段 (i)，不是 (ii)）"+chr(10))
    a("SPEC 11.5：沒有門檻、不產生 verdict；引用時必標「事後補加／post-hoc」，不得當作 `B.speed_verdict` 的替代。"+chr(10))
    a("`posthoc.B_vs_single`：目標 ＝ (i) 最終步在 12 張曲線視角的 psnr_all；t_reach ＝ 該變體曲線第一個 ≥ 目標的評估點的 train_wall_s；"
      "ratio ＝ (i) 最終步 train_wall_s ÷ t_reach。落在第一個評估點的 seed，ratio 只是下界（at least）。\n")
    for v, nm in (("iii", "(iii)"), ("iii_prime", "(iii′)")):
        x = P["B_vs_single"][v]
        a(f"- {nm}：ratio per seed {x['ratio_per_seed']}；mean {x['ratio_mean']}；未達到的 seed 數 {x['n_seeds_not_reached']}；"
          f"落在第一個評估點的 seed 數 {x['n_seeds_reached_at_first_eval']}（{x['reached_at_first_eval_per_seed']}）；"
          f"t_reach per seed {x['t_reach_s_per_seed']}〔B_amend/curves.csv〕")
    a(f"- `posthoc.B_ii_gain_per_seed`（(ii) 最終步 − 第一個評估點，12 張視角，dB；規則 0a 的依據）：{P['B_ii_gain_per_seed']}〔B_amend/curves.csv｜psnr_all｜variant=ii〕\n")


def build_summary(out, J, data):
    L = []
    a = L.append
    a("# s4/ep03 實驗摘要（summarize.py 自動產生）\n")
    a(f"產生時間：{J['generated']}；complete = {J['complete']}"
      + (f"（{J['incomplete_reason']}）" if J.get("incomplete_reason") else "") + "。判定規則見 SPEC.md 第 8 節（2026-12-03 事前登記）。")
    a("每個數字後的〔檔案｜欄位｜篩選〕是來源；平均 ± 樣本標準差（n−1）。\n")
    if J.get("amendment"):
        a(f"**本檔含 SPEC 第 11 節（{J['amendment']['date']}）修正：B(iii)(iii′) 與 C 以 annealing 前 {J['amendment']['anneal_steps']} 步走完的設定重跑，"
          "`judgement.json` 的 B、C 是修正後的值，原事前登記設定的結果在 `B_orig`、`C_orig`（兩組都列在下面）。**\n")
    if "A" in data:
        fin = data["A"]["final"]
        A = J["A"]
        a("## A 參數化（contraction vs 有界盒）\n")
        a("| 變體 | psnr_all | psnr_fg | psnr_bg | fg_depth_rel_med | floater_front_mean | ms/step |\n|---|---|---|---|---|---|---|")
        for v, nm in (("a", "(a) 小盒 ±1.5"), ("b", "(b) 大盒 ±64"), ("c", "(c) contraction + disparity")):
            g = lambda c: [num(r[c]) for r in by(fin, variant=v)]
            a(f"| {nm} | {pm(g('psnr_all'))} 〔A/final.csv｜psnr_all｜variant={v}〕 | {pm(g('psnr_fg'))} | {pm(g('psnr_bg'))} | "
              f"{pm(g('fg_depth_rel_med'), 4)} | {pm(g('floater_front_mean'), 4)} | {pm(g('ms_per_step'), 1)} |")
        a("")
        a(f"- `A.verdict` = **{A['verdict']}**（bg_gain 平均 {A['bg_gain_db_mean']:.3f} dB、最差 seed {A['bg_gain_db_min']:.3f} dB；"
          f"fg_delta 平均 {A['fg_delta_db_mean']:.3f}、最差 {A['fg_delta_db_min']:.3f}）〔A/final.csv｜psnr_bg, psnr_fg｜c 對 max(a,b)，逐 seed〕")
        if A["verdict"] == "partly":
            a(f"- `A.partly_reason` = {A['partly_reason']}；primary = {A['partly_reason_primary']}")
        if sd(A["bg_gain_db_per_seed"]) is not None and sd(A["bg_gain_db_per_seed"]) > abs(A["bg_gain_db_mean"]):
            a("- 註：bg_gain 的標準差大於平均差值（差值在雜訊內）。")
        a(f"- `A.fg_depth_ok` = {A['fg_depth_ok']}（比值 {A['fg_depth_ratio']}）；`A.capacity_reading` = {A['capacity_reading']}"
          f"（cells_finest_near_ratio = {A['cells_finest_near_ratio']}）〔A/capacity.csv｜cells_finest｜region=near〕\n")
        a("| 區域 | 變體 | weight_share | cells_finest | cells_per_unit_vol |\n|---|---|---|---|---|")
        for reg in ("near", "mid", "far"):
            for v in "abc":
                rr = [r for r in data["A"]["cap"] if r["variant"] == v and r["region"] == reg]
                a(f"| {reg} | {v} | {pm([num(r['weight_share']) for r in rr], 3)} | {pm([num(r['cells_finest']) for r in rr], 0)} | "
                  f"{pm([num(r['cells_per_unit_vol']) for r in rr], 0)} |")
        a("")
    if "B" in data:
        if J.get("amendment"):
            md_B(a, J["B"], data["B"]["final"], "B online distillation — 修正後（SPEC 第 11 節：annealing 前 2 500 步走完）", "B_amend")
            md_posthoc(a, J["posthoc"])
            md_B(a, J["B_orig"], data["B_orig"]["final"], "B online distillation — 修正前（原事前登記設定）", "B")
        else:
            md_B(a, J["B"], data["B"]["final"], "B online distillation")
    if "C" in data:
        if J.get("amendment"):
            md_C(a, J["C"], data["C"]["final"], "C distortion loss — 修正後（SPEC 第 11 節：annealing 前 2 500 步走完）", "C_amend")
            md_C(a, J["C_orig"], data["C_orig"]["final"], "C distortion loss — 修正前（原事前登記設定）", "C")
        else:
            md_C(a, J["C"], data["C"]["final"], "C distortion loss")
    if "D" in data:
        D = J["D"]
        a("## D 純計算（CPU）\n")
        for k, v in D.items():
            a(f"- `D.{k}` = {v}〔D/*.json〕")
        a("")
    if J.get("E"):
        a(f"## E\n- `E.verdict` = {J['E']['verdict']}（gain {J['E']['gain']}）〔E/final.csv〕\n")
    return "\n".join(L) + "\n"


AMEND_FILES = {"B_amend": ("final.csv", "curves.csv", "violation.csv", "speedup.csv", "meta.json"),
               "C_amend": ("final.csv", "curves.csv", "meta.json")}


def amend_inputs(out):
    """True-ish if B_amend/ and C_amend/ are complete AND judgement.orig.json exists (the originals' verdicts must not be lost)."""
    ok = all(os.path.exists(os.path.join(out, d, f)) for d, fs in AMEND_FILES.items() for f in fs)
    if ok and not os.path.exists(os.path.join(out, "judgement.orig.json")):
        raise RuntimeError("B_amend/ and C_amend/ are complete but judgement.orig.json is missing: copy judgement.json to "
                           "judgement.orig.json (and summary.md to summary.orig.md) BEFORE summarising (run_all.py --stage amend does it)")
    return True if ok else None


def run(out):
    out = os.path.abspath(out)
    data, J, missing = {}, {}, []
    J["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    J["code_sha256"] = {f: sha(os.path.join(HERE, f)) for f in CODE_FILES if os.path.exists(os.path.join(HERE, f))}
    J["thresholds_fixed_on"] = "2026-12-03"
    meta_of = lambda d: rjson(os.path.join(out, d, "meta.json")) if os.path.exists(os.path.join(out, d, "meta.json")) else {}
    resolution = None
    if os.path.exists(os.path.join(out, "A", "final.csv")):
        m = meta_of("A")
        fin, cap = rcsv(os.path.join(out, "A", "final.csv")), rcsv(os.path.join(out, "A", "capacity.csv"))
        data["A"] = dict(final=fin, cap=cap)
        J["A"] = judge_A(fin, cap, m)
        resolution = m.get("resolution")
    else:
        J["A"] = None; missing.append("A")
    if os.path.exists(os.path.join(out, "B", "final.csv")):
        m = meta_of("B")
        fin, cur, vio = (rcsv(os.path.join(out, "B", f)) for f in ("final.csv", "curves.csv", "violation.csv"))
        data["B"] = dict(final=fin)
        J["B"], _ = judge_B(cur, fin, vio, m)
    else:
        J["B"] = None; missing.append("B")
    if os.path.exists(os.path.join(out, "C", "final.csv")):
        fin = rcsv(os.path.join(out, "C", "final.csv"))
        data["C"] = dict(final=fin)
        J["C"] = judge_C(fin, None, meta_of("C"))
    else:
        J["C"] = None; missing.append("C")
    if os.path.exists(os.path.join(out, "D", "D_summary.json")):
        data["D"] = True
        J["D"] = judge_D(os.path.join(out, "D"))
    else:
        J["D"] = None; missing.append("D")
    J["E"] = judge_E(out)
    J["common"] = dict(resolution=resolution)
    amend = amend_inputs(out)
    if amend is not None:   # SPEC 11.4: B and C come from the amended runs, the originals move to B_orig / C_orig verbatim
        orig = rjson(os.path.join(out, "judgement.orig.json"))
        mb, mc = meta_of("B_amend"), meta_of("C_amend")
        bf, bc, bv = (rcsv(os.path.join(out, "B_amend", f)) for f in ("final.csv", "curves.csv", "violation.csv"))
        cf = rcsv(os.path.join(out, "C_amend", "final.csv"))
        data["B_orig"], data["C_orig"] = data["B"], data["C"]
        J["B_orig"], J["C_orig"] = orig["B"], orig["C"]
        J["B"], _ = judge_B(bc, bf, bv, mb)
        ph = b_posthoc(bc)   # descriptive only, computed after (and independent of) the verdicts; top-level key (SPEC 11.5)
        J["posthoc"] = dict(note=ph["note"], B_vs_single=ph["vs_single"], B_ii_gain_per_seed=ph["ii_gain_per_seed"])
        J["C"] = judge_C(cf, None, mc)
        data["B"], data["C"] = dict(final=bf), dict(final=cf)
        J["amendment"] = dict(date="2026-12-11", spec_section=11, anneal_steps=mb.get("anneal_steps"))
    elif any(os.path.exists(os.path.join(out, d)) for d in ("B_amend", "C_amend")):
        print("WARNING: B_amend/ or C_amend/ exists but is incomplete (or judgement.orig.json is missing); summary uses the ORIGINAL B/C only")
    J["complete"] = not missing
    J["incomplete_reason"] = ("missing: " + ",".join(missing)) if missing else None
    keys = ("generated", "code_sha256", "complete", "incomplete_reason", "thresholds_fixed_on") + (("amendment",) if "amendment" in J else ())         + ("common", "A", "B", "C") + (("B_orig", "C_orig", "posthoc") if "amendment" in J else ()) + ("D", "E")
    ordered = {k: J[k] for k in keys}
    with open(os.path.join(out, "judgement.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(ordered, f, indent=1, ensure_ascii=False)
    md = build_summary(out, ordered, data)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(md)
    return ordered


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    run(ap.parse_args().out)
