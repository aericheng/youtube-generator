"""Segment 7: our experiment B -- does a proposal network pay for itself?  (s07_01 .. s07_11)

s07_01 empty PSNR-vs-step axes + question                                  [Our experiment]
s07_02 four variant cards: cheap + big queries per ray (B/meta.json)       [Our experiment]
s07_03 "same field . same contraction", lambda = 0, steps/seeds            [Our experiment]
s07_04 ORIGINAL pre-registered run (B/): (iii) three seeds near-flat, 13.81 dB, 9.35 below (i)   [Our experiment . original]
s07_05 same chart, dots + numbers at step 500 and the last step (none ended higher)               [Our experiment . original]
s07_06 annealing schedules: original 10,000 steps vs our fix 2,500 steps   [Computed, after Eq. 18]
s07_07 three-line disclosure card (fix chosen post hoc, one fix, thresholds predate runs)          [Our experiment . protocol]
s07_08 FIXED runs (B_amend/): four curves (mean +- 1 sample SD), +3.94 dB, final-PSNR card (24 views)
s07_09 (ii) per seed (B_amend/curves.csv) + table of (ii) final PSNR and gap per seed + gap-range call-out
s07_10 speed-up not measurable; (ii) step 500 -> final change per seed (post hoc panel); ms per step
s07_11 post hoc, vs single pass only (after the fix, 12 views): step-500 PSNR of (iii)/(iii') vs (i) final per seed

Inputs (all read at render time from exp/; nothing is read at import time):
  B/curves.csv, B/final.csv, B/meta.json              original, pre-registered setup  (ORIGINAL)
  B_amend/curves.csv, B_amend/final.csv, B_amend/meta.json   after the one amendment (AMENDED; (i), (ii) rows are the original runs)
  judgement.json (B, B_orig, posthoc, amendment, thresholds_fixed_on) -- every number is recomputed from the CSVs and
  cross-checked against it (mismatch -> a line with MISMATCH), SPEC.md (rule 0a threshold).
Missing input -> ``need()`` prints MISSING-DATA and the sentence shows a ``pending_box``.
Every on-screen number is printed as ``[seg7] NUM <item> | <file:column> | <raw> | <shown> | <class>`` at the end of the render;
class = ORIGINAL (exp/B), AMENDED (exp/B_amend), POST-HOC (judgement posthoc, SPEC 11.5) or COMPUTED.

Colours (proposal, README "本集配色": B/C variants are proposed by this segment's author; semantic colours not reused):
  VAR_I grey, VAR_II periwinkle, VAR_III rose, VAR_IIIP peach (all defined below).  Never red / green / yellow / the tag colours.
"""
from __future__ import annotations

import csv
import json
import math
import re

from common import *  # noqa: F401,F403
from common import _dwell_list  # noqa: F401  (underscore names are not exported by import *)

# ====================================================================== constants
VAR_I = "#b0b0b0"        # (i)    one pass                      neutral grey
VAR_II = "#8fa0ff"       # (ii)   coarse + fine (baseline)      periwinkle
VAR_III = "#ff8fb0"      # (iii)  proposal, 16 big samples      rose
VAR_IIIP = "#ffc08a"     # (iii') proposal, 32 big samples      peach
VCOL = {"i": VAR_I, "ii": VAR_II, "iii": VAR_III, "iii_prime": VAR_IIIP}
VLAB = {"i": "(i)", "ii": "(ii)", "iii": "(iii)", "iii_prime": "(iii′)"}
ANNEAL_ORIG = GREY_B     # annealing schedule of the original run (neutral)
ANNEAL_FIX = VAR_III     # our fix (applies to (iii) and (iii'))
PAPER_SRC = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · "
SEEDS = ("0", "1", "2")  # replaced in load_data() by B_amend/meta.json "seeds" (MISSING-DATA if absent)
B_EXPONENT = 10          # facts.md 3.4 (Eq. 18): b = 10, the paper's value (shape of the illustration only)
RC0, RC1 = 2.0, SAFE_RIGHT   # right column x range
DASH = {"0": dict(num_dashes=1, ratio=1.0), "1": dict(num_dashes=34, ratio=0.55), "2": dict(num_dashes=70, ratio=0.28)}


# ====================================================================== small helpers
def _rows(rel):
    p = need(rel)
    if p is None:
        return None
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _json(rel):
    p = need(rel)
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"MISSING-DATA {rel} (unreadable: {e})")
        return None


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def std1(v):
    v = list(v)
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def xcheck(name, mine, ref, tol=1e-6):
    """Number recomputed from the CSVs against judgement.json / summary; MISMATCH line when they differ."""
    if ref is None or mine is None:
        print(f"[seg7] check {name}: no reference")
        return
    ok = abs(mine - ref) <= tol * max(1.0, abs(ref))
    print(f"[seg7] check {name}: {'ok' if ok else 'MISMATCH'} (csv {mine!r} vs judgement/summary {ref!r})")


def xeq(name, mine, ref):
    ok = mine == ref
    print(f"[seg7] check {name}: {'ok' if ok else 'MISMATCH'} (here {mine!r} vs judgement/meta {ref!r})")


def tx(s, size=FS_LABEL, color=TXT, **kw):
    """en() with one glyph per character (spaces included) so glyph index == character index."""
    t = en(s, size, color, disable_ligatures=True, **kw)
    assert len(t) == len(s), f"glyph count {len(t)} != {len(s)}: {s!r}"
    return t


def left_at(m, x, y):
    m.move_to([x + m.width / 2, y, 0])
    return m


def right_at(m, x, y):
    m.move_to([x - m.width / 2, y, 0])
    return m


def sg(x, nd=2):
    """Signed number with a real minus sign."""
    return ("+" if x >= 0 else "−") + f"{abs(x):.{nd}f}"


def chk2(where, anchor, others, **kw):
    """common.chk of one anchor against each of several others (common.chk compares every pair of a list)."""
    bad = []
    for o in others:
        bad += chk(where, [anchor, o], **kw)
    return bad


def inside(where, named, frame, m=MIN_GAP):
    """Margin of each item to the inner edge of ``frame`` (bounding boxes); OVERLAP gap: when below ``m``."""
    for n, mob in named:
        d = min(mob.get_left()[0] - frame.get_left()[0], frame.get_right()[0] - mob.get_right()[0],
                mob.get_bottom()[1] - frame.get_bottom()[1], frame.get_top()[1] - mob.get_top()[1])
        if d < m - 1e-6:
            print(f"OVERLAP gap: {where}: {n} within {d:.3f} of frame < {m:.2f}")
        else:
            print(f"[layout] margin ok {where}: {n} {d:.3f}")


def card_frame(x0, x1, y0, y1, color=DIM, sw=2):
    r = RoundedRectangle(corner_radius=0.12, width=x1 - x0, height=y1 - y0, stroke_color=color, stroke_width=sw)
    return r.move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])


def poly(pts, color, w=3.5, op=1.0):
    m = VMobject(stroke_color=color, stroke_width=w, stroke_opacity=op)
    m.set_points_as_corners(pts)
    return m


def dashed(pts, color, w, num, ratio):
    base = poly(pts, color, w)
    if num <= 1:
        return base
    return DashedVMobject(base, num_dashes=num, dashed_ratio=ratio)


def seed_swatch(ch, C, s, length=0.7):
    """Legend swatch of the (ii) seed ``s`` with the same dash period as its curve on the chart."""
    if DASH[s]["num_dashes"] <= 1:
        return poly([[0, 0, 0], [length, 0, 0]], VCOL["ii"], 3.5)
    pts = ch.pts(C[("ii", s)])
    full = sum(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:]))
    period = full / DASH[s]["num_dashes"]
    n = max(2, int(round(length / period)))
    return dashed([[0, 0, 0], [n * period, 0, 0]], VCOL["ii"], 3.5, n, DASH[s]["ratio"])


def band(up, lo, color, op=0.17):
    pts = list(up) + list(lo)[::-1]
    m = VMobject(stroke_width=0, fill_color=color, fill_opacity=op)
    m.set_points_as_corners(pts + [pts[0]])
    return m


CALLOUT_FS = 36


def callout(cap_lines, big_lines, bigsize=CALLOUT_FS):
    """Same style for every call-out in this segment (good or bad): caption, bold white number with a white underline (no frame)."""
    if isinstance(big_lines, str):
        big_lines = [big_lines]
    bigs = VGroup(*[en(b, bigsize, WHITE, weight=BOLD) for b in big_lines]).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
    parts, caps = [], None
    if cap_lines:
        caps = VGroup(*[en(c, FS_SMALL, TXT) for c in cap_lines]).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        parts.append(caps)
    parts.append(bigs)
    body = VGroup(*parts).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    ul = Underline(bigs, color=WHITE, buff=0.07, stroke_width=3)
    out = VGroup(body, ul)
    out.body, out.caps, out.big, out.ul = body, caps, bigs, ul
    return out


# ====================================================================== data
def curves(rel):
    rows = _rows(rel)
    if rows is None:
        return None
    out = {}
    for r in rows:
        out.setdefault((r["variant"], r["seed"]), []).append((int(r["step"]), float(r["psnr_all"])))
    for k in out:
        out[k].sort()
    return out


def finals(rel):
    rows = _rows(rel)
    if rows is None:
        return None
    return {(r["variant"], r["seed"]): {k: float(v) for k, v in r.items() if k not in ("variant", "seed") and v != ""}
            for r in rows}


def spec_rule_threshold():
    """SPEC.md section 3, rule 0a: the baseline must gain at least this many dB after its first evaluation."""
    p = need("SPEC.md")
    if p is None:
        return None
    m = re.search(r"第一個評估點 `psnr_all`」\s*<\s*([0-9.]+)\s*dB", p.read_text(encoding="utf-8"))
    if not m:
        print("MISSING-DATA SPEC.md (rule 0a threshold '< 1.0 dB')")
        return None
    return float(m.group(1))


def load_data():
    global SEEDS
    D = dict(ok=True)
    J = _json("judgement.json") or {}
    D["J"] = J
    D["meta0"] = _json("B/meta.json")
    D["meta1"] = _json("B_amend/meta.json")
    D["c0"], D["c1"] = curves("B/curves.csv"), curves("B_amend/curves.csv")
    D["f0"], D["f1"] = finals("B/final.csv"), finals("B_amend/final.csv")
    D["rule_thr"] = spec_rule_threshold()
    if None in (D["meta0"], D["meta1"], D["c0"], D["c1"], D["f0"], D["f1"]) or not J.get("B") or not J.get("B_orig"):
        D["ok"] = False
        print("MISSING-DATA experiment B inputs: segment 7 shows placeholders")
        return D
    if D["meta1"].get("seeds"):
        SEEDS = tuple(str(x) for x in D["meta1"]["seeds"])
        print(f"[seg7] seeds from B_amend/meta.json: {SEEDS}")
    else:
        print("MISSING-DATA B_amend/meta.json 'seeds' (key missing/empty): on-screen seed count would use the built-in default")
    Jb, Jo, Jp = J["B"], J["B_orig"], J.get("posthoc", {})
    D["steps"] = int(D["meta1"]["steps"])
    D["anneal"] = (J.get("amendment") or {}).get("anneal_steps")
    D["thr_date"] = J.get("thresholds_fixed_on")
    xeq("B/meta.json steps == B_amend/meta.json steps == judgement B.steps", (int(D["meta0"]["steps"]), D["steps"]), (D["steps"], Jb.get("steps")))
    xeq("n_samples B/meta == B_amend/meta == judgement B.n_samples", (D["meta0"]["n_samples"], D["meta1"]["n_samples"]),
        (D["meta1"]["n_samples"], Jb.get("n_samples")))
    xeq("B_orig n_samples == B n_samples", Jo.get("n_samples"), Jb.get("n_samples"))
    NS = D["NS"] = D["meta1"]["n_samples"]
    # lambda and the number of training photos are read from the run names (c_prop16_lam0_N120_s0_an2500)
    runs = D["meta1"]["runs"]["iii"] + D["meta1"]["runs"]["iii_prime"] + D["meta0"]["runs"]["iii"] + D["meta0"]["runs"]["iii_prime"]
    lams = {m.group(1) for r in runs for m in [re.search(r"lam([0-9.]+)", r)] if m}
    nviews = {m.group(1) for r in runs for m in [re.search(r"_N(\d+)_", r)] if m}
    D["lam"] = lams.pop() if len(lams) == 1 else None
    D["nviews"] = nviews.pop() if len(nviews) == 1 else None
    if D["lam"] is None:
        print(f"MISSING-DATA lambda from B/meta.json run names (found {lams})")
    if D["nviews"] is None:
        print(f"MISSING-DATA training views from B/meta.json run names (found {nviews})")
    print(f"[seg7] lambda = {D['lam']} and N = {D['nviews']} training views, read from the B run names; anneal_steps = {D['anneal']}; "
          f"thresholds fixed on {D['thr_date']}; rule 0a threshold {D['rule_thr']} dB (SPEC.md)")

    def fv(F, v, col="psnr_all"):
        return [F[(v, s)][col] for s in SEEDS]

    D["fv"] = fv
    # ---------------- ORIGINAL run (exp/B)
    m_iii0, m_i0 = mean(fv(D["f0"], "iii")), mean(fv(D["f0"], "i"))
    D["o_iii"], D["o_i"], D["o_gap"] = m_iii0, m_i0, m_iii0 - m_i0
    xcheck("B_orig.vs_single_pass_db (iii - i, 24 views, original)", D["o_gap"], Jo.get("vs_single_pass_db"))
    xcheck("B_orig quality iii_worse", 1.0 if (mean(fv(D["f0"], "iii")) - mean(fv(D["f0"], "ii"))) < -0.3 else 0.0,
           1.0 if Jo.get("quality") == "iii_worse" else 0.0)
    D["o500"] = [D["c0"][("iii", s)][0][1] for s in SEEDS]
    D["olast"] = [D["c0"][("iii", s)][-1][1] for s in SEEDS]
    D["o500_step"] = D["c0"][("iii", SEEDS[0])][0][0]
    D["olast_step"] = D["c0"][("iii", SEEDS[0])][-1][0]
    if not all(l <= f for l, f in zip(D["olast"], D["o500"])):
        print(f"MISMATCH s07_05 claim: some original (iii) seed ended higher than step {D['o500_step']}: {D['o500']} -> {D['olast']}")
    if D["olast_step"] != D["steps"]:
        print(f"MISMATCH last curve step {D['olast_step']} != steps {D['steps']}")
    # ---------------- AMENDED run (exp/B_amend)
    D["a_mean"] = {v: mean(fv(D["f1"], v)) for v in VCOL}
    D["a_sd"] = {v: std1(fv(D["f1"], v)) for v in VCOL}
    D["gaps"] = [D["f1"][("iii", s)]["psnr_all"] - D["f1"][("ii", s)]["psnr_all"] for s in SEEDS]
    D["gap"] = mean(D["gaps"])
    xcheck("B.final_gap_db (iii - ii, 24 views, amended)", D["gap"], Jb.get("final_gap_db"))
    for i, g in enumerate(D["gaps"]):
        xcheck(f"B.final_gap_db_per_seed[{i}]", g, (Jb.get("final_gap_db_per_seed") or [None] * 3)[i])
    xeq("B.quality == iii_better (the sentence says 'above')", Jb.get("quality"), "iii_better")
    D["ms"] = {v: mean(fv(D["f1"], v, "ms_per_step")) for v in VCOL}
    for v in VCOL:
        xcheck(f"B.ms_per_step.{v}", D["ms"][v], (Jb.get("ms_per_step") or {}).get(v))
    # speed verdict must be null (the screen says 'not measurable')
    xeq("B.speed_verdict is null", Jb.get("speed_verdict"), None)
    xeq("B.speed_verdict_prime is null", Jb.get("speed_verdict_prime"), None)
    xeq("B.speed_verdict_reason", Jb.get("speed_verdict_reason"), "baseline_not_trained")
    # (ii) step-500 -> final change per seed; rule 0a recomputed
    D["ii_gain"] = [D["c1"][("ii", s)][-1][1] - D["c1"][("ii", s)][0][1] for s in SEEDS]
    D["ii_first"] = [D["c1"][("ii", s)][0] for s in SEEDS]
    for i, g in enumerate(D["ii_gain"]):
        xcheck(f"posthoc.B_ii_gain_per_seed[{i}]", g, (Jp.get("B_ii_gain_per_seed") or [None] * 3)[i])
    thr = D["rule_thr"]
    n_below = sum(1 for g in D["ii_gain"] if thr is not None and g < thr)
    D["n_below"] = n_below
    xeq("rule 0a: some seed's (ii) gain < threshold == B.rule0.a_baseline_not_trained", n_below > 0, (Jb.get("rule0") or {}).get("a_baseline_not_trained"))
    xeq("seeds with (ii) gain < threshold (the sentence says 'two seeds')", n_below, 2)
    xeq("exactly one (ii) seed got worse ('one of them got worse')", sum(1 for g in D["ii_gain"] if g < 0), 1)
    # post hoc vs single pass: target = (i) last curve point per seed
    D["target"] = [D["c1"][("i", s)][-1][1] for s in SEEDS]
    PB = Jp.get("B_vs_single", {})
    for i, t in enumerate(D["target"]):
        xcheck(f"posthoc.B_vs_single.iii.target_psnr_db_per_seed[{i}]", t, ((PB.get("iii") or {}).get("target_psnr_db_per_seed") or [None] * 3)[i])
    D["ph500"] = {v: [D["c1"][(v, s)][0][1] for s in SEEDS] for v in ("iii", "iii_prime")}
    for v in ("iii", "iii_prime"):
        n_reach = sum(1 for p, t in zip(D["ph500"][v], D["target"]) if p >= t)
        xeq(f"posthoc.B_vs_single.{v}.n_seeds_reached_at_first_eval", n_reach, (PB.get(v) or {}).get("n_seeds_reached_at_first_eval"))
        xeq(f"posthoc.B_vs_single.{v}.n_seeds_not_reached", len(SEEDS) - n_reach, (PB.get(v) or {}).get("n_seeds_not_reached"))
    return D


# ====================================================================== the chart
class Chart:
    XA, XW = -5.3, 6.6
    Y0, YH = -1.9, 3.85
    VLO, VHI = 12.0, 32.0

    def __init__(self, steps):
        self.steps = steps

    def X(self, s):
        return self.XA + s / self.steps * self.XW

    def Y(self, v):
        return self.Y0 + (v - self.VLO) / (self.VHI - self.VLO) * self.YH

    def P(self, s, v):
        return np.array([self.X(s), self.Y(v), 0.0])

    def pts(self, series):
        return [self.P(s, v) for s, v in series]

    def build(self):
        XA, XW, Y0, YH = self.XA, self.XW, self.Y0, self.YH
        yline = Line([XA, Y0, 0], [XA, Y0 + YH + 0.05, 0], color=DIM, stroke_width=2)
        xline = Line([XA, Y0, 0], [XA + XW + 0.1, Y0, 0], color=DIM, stroke_width=2)
        ticks, ylabs, xlabs = VGroup(), VGroup(), VGroup()
        for v in (15, 20, 25, 30):
            ticks.add(Line([XA - 0.07, self.Y(v), 0], [XA, self.Y(v), 0], color=DIM, stroke_width=2))
            ylabs.add(en(str(v), FS_SMALL, DIM).move_to([XA - 0.36, self.Y(v), 0]))
        for s in (0, self.steps // 2, self.steps):
            ticks.add(Line([self.X(s), Y0 - 0.07, 0], [self.X(s), Y0, 0], color=DIM, stroke_width=2))
            xlabs.add(en(f"{s:,}", FS_SMALL, DIM).move_to([self.X(s), Y0 - 0.34, 0]))
        ytitle = en("PSNR (dB) · curves: 12 test views", FS_SMALL, DIM).rotate(PI / 2).move_to([-6.17, Y0 + YH / 2, 0])
        xtitle = en("training step", FS_SMALL, DIM).move_to([XA + XW / 2, Y0 - 0.74, 0])
        labels = VGroup(ylabs, xlabs, ytitle, xtitle)
        return dict(axes=VGroup(yline, xline, ticks), yline=yline, xline=xline, ticks=ticks, ylabs=ylabs, xlabs=xlabs,
                    ytitle=ytitle, xtitle=xtitle, labels=labels)


def legend_row(NS, size=FS_SMALL):
    names = {"i": "(i) one pass", "ii": "(ii) coarse + fine",
             "iii": f"(iii) proposals, {NS['iii']['big']} big", "iii_prime": f"(iii′) proposals, {NS['iii_prime']['big']} big"}
    items = []
    for v in ("i", "ii", "iii", "iii_prime"):
        sw = Line([0, 0, 0], [0.38, 0, 0], color=VCOL[v], stroke_width=5)
        t = en(names[v], size, TXT).next_to(sw, RIGHT, buff=0.12)
        items.append(VGroup(sw, t))
    return VGroup(*items).arrange(RIGHT, buff=0.42)


# ====================================================================== the scene
class Seg7(SegScene):
    SEG = 7

    def construct(self):
        D = self.D = load_data()
        self.nums = []
        self.tag = None
        self.title = None
        self.ch = None
        self.parts = None
        if not D["ok"]:
            for sid in [f"s07_{i:02d}" for i in range(1, 12)]:
                self.cue(sid)
                self.play(FadeIn(pending_box(8, 2.4, f"DATA PENDING: exp/B ({sid})")), run_time=0.3)
                self.play(FadeOut(self.mobjects[-1]), run_time=0.3)
            self.finish()
            return
        self.s01(D)
        self.s02(D)
        self.s03(D)
        self.s04(D)
        self.s05(D)
        self.s06(D)
        self.s07(D)
        self.s08(D)
        self.s09(D)
        self.s10(D)
        self.s11(D)
        self.finish()
        dwell_report(self)                     # README: after finish(), one line per registered text
        for n in self.nums:
            print("[seg7] NUM " + " | ".join(str(x) for x in n))

    # -------------------------------------------------------------- utilities
    def num(self, item, src, raw, shown, cls):
        self.nums.append((item, src, raw, shown, cls))

    def tlog(self, what):
        print(f"[seg7] T {what}: segment time {self.now():.2f} s")

    def at(self, sid, off):
        """Wait until ``off`` seconds after sentence ``sid`` started (no wait when already past; says so in the log)."""
        n = int(round((self.rel(sid) + off) * self.fps)) - self.cur_frame()
        if n < -int(0.15 * self.fps):
            print(f"[seg7] behind schedule at {sid}+{off:.2f}: {-n / self.fps:.2f} s")
        self._wait_frames(n)

    def off_all(self, mobs):
        """dwell_off for every registered text that lives inside any of ``mobs`` (call right before they fade out)."""
        t = float(self.renderer.time)
        for e in _dwell_list(self):
            if e["off"] is None and any(x is e["mob"] for m in mobs for x in m.get_family()):
                e["off"] = t

    def clear(self, rt, keep=()):
        mobs = [m for m in self.mobjects if all(m is not k for k in keep)]
        if mobs:
            self.off_all(mobs)
            self.play(*[FadeOut(m) for m in mobs], run_time=rt)

    def out(self, mobs, rt=0.4):
        """Fade the given mobjects out (with dwell_off) in one play."""
        mobs = [m for m in mobs if m is not None]
        self.off_all(mobs)
        self.play(*[FadeOut(m) for m in mobs], run_time=rt)

    def chart(self, D):
        ch = self.ch = Chart(D["steps"])
        self.parts = ch.build()
        return self.parts

    def mean_series(self, C, v):
        out = []
        for i, (s, _) in enumerate(C[(v, SEEDS[0])]):
            vals = [C[(v, sd)][i][1] for sd in SEEDS]
            out.append((s, mean(vals), std1(vals)))
        return out

    # -------------------------------------------------------------- s07_01
    def s01(self, D):
        sid = "s07_01"
        P = self.chart(D)
        self.title = left_at(en("Experiment B: does a proposal network pay for itself?", FS_LABEL, TXT), SAFE_LEFT, 2.82)   # 2.82 not 2.85: kind_tag moved down 0.02 (stroke inside the safe area)
        self.tag = kind_tag("Our experiment", f"{len(SEEDS)} seeds · same field, same contraction")
        self.cue(sid)
        self.play(FadeIn(self.title), FadeIn(self.tag), run_time=0.5)
        dwell_on(self, self.title)
        self.play(FadeIn(P["axes"]), FadeIn(P["labels"]), run_time=0.6)
        dwell_on(self, P["labels"], "chart axis labels")
        self.num("seeds", "B_amend/meta.json: seeds", len(SEEDS), str(len(SEEDS)), "AMENDED")
        chk2("s07_01 title", ("title", self.title), [("kind tag", self.tag), ("y axis title", P["ytitle"]), ("y tick labels", P["ylabs"]),
                                                     ("axes", P["axes"])])
        chk2("s07_01 axis labels", ("x tick labels", P["xlabs"]), [("x axis title", P["xtitle"]), ("axes", P["axes"])])
        chk2("s07_01 y labels", ("y tick labels", P["ylabs"]), [("y axis title", P["ytitle"]), ("axes", P["axes"])])
        chk2("s07_01 y axis title", ("y axis title", P["ytitle"]), [("axes", P["axes"]), ("x tick labels", P["xlabs"])])
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_02
    def s02(self, D):
        sid = "s07_02"
        NS = D["NS"]
        for v in VCOL:
            for k in ("cheap", "big"):
                self.num(f"queries per ray {VLAB[v]} {k}", f"B/meta.json: n_samples.{v}.{k} (= judgement B.n_samples)", NS[v][k], str(NS[v][k]), "ORIGINAL=AMENDED (setting)")
        names = {"i": "one pass", "ii": "coarse + fine",
                 "iii": "proposals", "iii_prime": "proposals"}
        head = left_at(en("queries per ray: cheap + big", FS_SMALL, TXT), RC0, 2.4)
        cards, texts = [], []
        for k, (v, yc) in enumerate(zip(("i", "ii", "iii", "iii_prime"), (1.65, 0.9, 0.15, -0.6))):
            fr = card_frame(RC0, RC1, yc - 0.31, yc + 0.31)
            bar = Rectangle(width=0.12, height=0.36).set_fill(VCOL[v], 1).set_stroke(width=0).move_to([RC0 + 0.2, yc, 0])
            t1 = left_at(en(f"{VLAB[v]} {names[v]}", FS_LABEL, TXT), RC0 + 0.42, yc)
            t2 = right_at(en(f"{NS[v]['cheap']} + {NS[v]['big']}", FS_SMALL, TXT), RC1 - 0.125, yc)
            cards.append(VGroup(fr, bar, t1, t2))
            texts.append((t1, t2))
            inside(f"s07_02 card {VLAB[v]}", [("title", t1), ("queries", t2), ("bar", bar)], fr)
            chk2(f"s07_02 card {VLAB[v]}", ("title", t1), [("queries", t2), ("bar", bar)])
        chk("s07_02 cards", [(f"card {i}", c[0]) for i, c in enumerate(cards)])
        chk2("s07_02 header", ("header", head), [("card (i)", cards[0][0]), ("kind tag", self.tag), ("title", self.title)])
        self.cards, self.head2 = cards, head
        L0 = left_at(en("cheap = small proposal field", FS_SMALL, DIM), RC0, -1.3)
        L1 = left_at(en("same field · same contraction", FS_SMALL, TXT), RC0, -1.7)
        self.L0, self.L1 = L0, L1
        chk2("s07_02 gloss line", ("gloss line", L0), [("card (iii′)", cards[3][0]), ("same field line", L1)])
        self.cue(sid)
        self.play(FadeIn(head), run_time=0.4)
        dwell_on(self, head)
        self.at(sid, 1.2)
        self.play(FadeIn(cards[0]), run_time=0.4)
        dwell_on(self, texts[0][0]); dwell_on(self, texts[0][1])
        self.at(sid, 2.6)
        self.play(FadeIn(cards[1]), run_time=0.4)
        dwell_on(self, texts[1][0]); dwell_on(self, texts[1][1])
        self.at(sid, 4.2)
        self.play(FadeIn(cards[2]), run_time=0.4)
        dwell_on(self, texts[2][0]); dwell_on(self, texts[2][1])
        self.at(sid, 6.0)
        self.play(FadeIn(cards[3]), run_time=0.4)
        dwell_on(self, texts[3][0]); dwell_on(self, texts[3][1])
        self.at(sid, 6.9)
        self.play(FadeIn(L0), FadeIn(L1), run_time=0.4)
        dwell_on(self, L0); dwell_on(self, L1)
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_03
    def s03(self, D):
        sid = "s07_03"
        lam = D["lam"]
        L2 = left_at(en(f"λ = {lam} · distortion loss off" if lam is not None else "λ = ?", FS_SMALL, TXT), RC0, -2.45)
        L3 = left_at(en(f"{D['steps']:,} steps · {D['nviews']} training photos" if D["nviews"] else f"{D['steps']:,} steps",
                        FS_SMALL, TXT), RC0, -2.83)
        self.L2, self.L3 = L2, L3
        if lam is not None:
            self.num("lambda (B runs)", "B/meta.json: runs.iii / iii_prime run names ('lam0')", lam, f"λ = {lam}", "ORIGINAL=AMENDED (setting)")
        self.num("steps", "B/meta.json: steps (= judgement B.steps)", D["steps"], f"{D['steps']:,}", "ORIGINAL=AMENDED (setting)")
        if D["nviews"]:
            self.num("training photos", "B/meta.json: runs ... 'N120' in the run names", D["nviews"], D["nviews"], "ORIGINAL=AMENDED (setting)")
        print(f"[seg7] s07_03 L3 bottom y = {L3.get_bottom()[1]:.3f} (limit -3.04); L1-L2 gap = {gap(self.L1, L2):.3f}")
        chk2("s07_03 lines", ("L1", self.L1), [("L2 lambda", L2)])
        chk2("s07_03 lines", ("L2 lambda", L2), [("L3 steps", L3)])
        chk2("s07_03 lines vs x labels", ("L3 steps", L3), [("x tick labels", self.parts["xlabs"])])
        chk2("s07_03 lines vs x labels", ("L2 lambda", L2), [("x tick labels", self.parts["xlabs"])])
        self.cue(sid)
        self.at(sid, 0.5)
        self.play(FadeIn(L2), run_time=0.4)
        dwell_on(self, L2)
        self.at(sid, 2.5)
        self.play(FadeIn(L3), run_time=0.4)
        dwell_on(self, L3)
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_04
    def draw_curve_set(self, D, which):
        """Mean lines of (i), (ii), (iii') from the ORIGINAL curves (B/curves.csv)."""
        C = D["c0"]
        ch = self.ch
        out = {}
        for v in ("i", "ii", "iii_prime"):
            out[v] = poly(ch.pts([(s, m) for s, m, _ in self.mean_series(C, v)]), VCOL[v], 3.5)
        return out

    def s04(self, D):
        sid = "s07_04"
        ch, P = self.ch, self.parts
        C = D["c0"]
        # chart legend row + corner label of the original run
        leg = self.leg = left_at(legend_row(D["NS"]), SAFE_LEFT, 2.38)
        newtag = kind_tag("Our experiment", "original, pre-registered setup")
        orig = left_at(en("original run (before our fix)", FS_SMALL, WHITE, weight=BOLD), ch.X(0) + 0.3, -0.5)
        self.orig_lab = orig
        means = self.draw_curve_set(D, "orig")
        iii_lines = [poly(ch.pts(C[("iii", s)]), VCOL["iii"], 3.5) for s in SEEDS]
        self.iii_lines = iii_lines
        gcl = VGroup(means["i"], means["ii"], means["iii_prime"])
        self.cur_curves = VGroup(gcl, *iii_lines)
        # call-outs (right column): the bad numbers get exactly the style of the good number of s07_08
        o_iii, o_gap = D["o_iii"], D["o_gap"]
        cA = callout(["(iii) final PSNR, 24 views,", f"mean of {len(SEEDS)} seeds"], f"{o_iii:.2f} dB")
        cA.move_to([RC0 + cA.width / 2, 2.05 - cA.height / 2, 0])
        cB = callout(["(iii) minus (i), final, 24 views"], f"{sg(o_gap)} dB")
        cB.move_to([RC0 + cB.width / 2, cA.get_bottom()[1] - 0.25 - cB.height / 2, 0])
        self.cA, self.cB = cA, cB
        note4 = VGroup(en(f"(i) (ii) (iii′): mean of {len(SEEDS)} seeds", FS_SMALL, DIM), en("(iii): one line per seed", FS_SMALL, DIM)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        left_at(note4, RC0, cB.get_bottom()[1] - 0.35 - note4.height / 2)
        self.note4 = note4
        self.num("(iii) final PSNR, mean of seeds (24 views)", "B/final.csv: psnr_all (variant=iii, mean of seeds) = summary.orig 13.81", o_iii, f"{o_iii:.2f}", "ORIGINAL")
        self.num("(iii) minus (i), original", "B/final.csv: psnr_all (iii mean - i mean) = judgement B_orig.vs_single_pass_db", o_gap, sg(o_gap), "ORIGINAL")
        for i, s in enumerate(SEEDS):
            self.num(f"(iii) original final PSNR, seed {s} (24 views, not on screen)", "B/final.csv: psnr_all", D["f0"][("iii", s)]["psnr_all"], "-", "ORIGINAL")
        cur_out = [self.cards_group()]
        self.cue(sid)
        self.off_all(cur_out)
        self.play(*[FadeOut(m) for m in cur_out], FadeOut(self.tag), run_time=0.4)
        self.tag = newtag
        self.play(FadeIn(newtag), run_time=0.5)
        self.at(sid, 1.0)
        self.play(*[Create(m) for m in iii_lines], FadeIn(leg[2]), FadeIn(orig), run_time=1.0)     # each legend item arrives with its own curve
        dwell_on(self, leg[2], "chart legend item (iii)")
        dwell_on(self, orig)
        self.at(sid, 2.2)
        self.play(*[Create(m) for m in gcl], FadeIn(leg[0]), FadeIn(leg[1]), FadeIn(leg[3]), FadeIn(note4), run_time=0.9)
        dwell_on(self, leg[0], "chart legend item (i)"); dwell_on(self, leg[1], "chart legend item (ii)"); dwell_on(self, leg[3], "chart legend item (iii')")
        dwell_on(self, note4, "line-type note")      # S7 round 3: real word count (12), no override
        self.at(sid, 3.1)
        self.play(FadeIn(cA), FadeIn(cB), run_time=0.5)
        dwell_on(self, cA.caps, "13.81 caption")
        dwell_on(self, cA.big)
        self.tlog("s07_04 13.81 dB fully visible")
        dwell_on(self, cB.caps, "9.35 caption")
        dwell_on(self, cB.big)
        self.tlog("s07_04 -9.35 dB fully visible")
        # ---- layout checks
        chk("s07_04 call-outs", [("call-out 13.81", cA.body), ("call-out 9.35", cB.body)])
        chk2("s07_04 call-out vs chart", ("call-out 13.81", cA.body), [("legend row", leg), ("kind tag", newtag)])
        chk2("s07_04 call-out underline", ("underline 13.81", cA.ul), [("call-out 9.35", cB.body)])
        chk2("s07_04 call-out underline", ("underline 9.35", cB.ul), [("x tick labels", P["xlabs"])])
        chk2("s07_04 legend", ("legend row", leg), [("title", self.title), ("kind tag", newtag), ("y tick labels", P["ylabs"]),
                                                    ("axes", P["axes"]), ("original-run label", orig)])
        chk2("s07_04 original label", ("original-run label", orig), [("axes", P["axes"]), ("y tick labels", P["ylabs"]),
                                                                     ("(i)(ii)(iii') lines", gcl), ("(iii) lines", VGroup(*iii_lines))])
        chk2("s07_04 curves vs axes", ("(iii) lines", VGroup(*iii_lines)), [("x axis", P["xline"])])
        chk2("s07_04 kind tag", ("kind tag", newtag), [("title", self.title), ("call-out 13.81", cA.body)])
        chk2("s07_04 line-type note", ("note", note4), [("call-out 9.35", cB.body), ("call-out 9.35 underline", cB.ul), ("x tick labels", P["xlabs"])])
        self.check_safe(sid)

    def cards_group(self):
        return VGroup(self.head2, *self.cards, self.L0, self.L1, self.L2, self.L3)

    # -------------------------------------------------------------- s07_05
    def s05(self, D):
        sid = "s07_05"
        ch, P = self.ch, self.parts
        C = D["c0"]
        dots, rings = VGroup(), VGroup()
        for s in SEEDS:
            ser = C[("iii", s)]
            rings.add(Circle(radius=0.075, stroke_color=WHITE, stroke_width=2.5, fill_opacity=0).move_to(ch.P(*ser[0])))
            dots.add(Dot(ch.P(*ser[-1]), radius=0.06, color=WHITE))
        newtag = kind_tag("Our experiment", "original run")
        # table under the two call-outs
        x0 = RC0
        hdr = left_at(en(f"(iii), 12 views: step {D['o500_step']} → {D['olast_step']:,}", FS_SMALL, DIM), x0, self.cB.get_bottom()[1] - 0.35)
        rows = VGroup()
        for i, s in enumerate(SEEDS):
            t = left_at(en(f"seed {s}   {D['o500'][i]:.2f} → {D['olast'][i]:.2f}", FS_LABEL, TXT), x0 + 0.45, hdr.get_center()[1] - 0.42 - i * 0.44)
            rows.add(t)
            self.num(f"(iii) original, step {D['o500_step']}, seed {s}", "B/curves.csv: psnr_all (variant=iii, step=500; 12 test views)", D["o500"][i], f"{D['o500'][i]:.2f}", "ORIGINAL")
            self.num(f"(iii) original, step {D['olast_step']}, seed {s}", "B/curves.csv: psnr_all (variant=iii, last step; 12 test views)", D["olast"][i], f"{D['olast'][i]:.2f}", "ORIGINAL")
        self.tbl5 = VGroup(hdr, rows)
        self.dots5 = VGroup(rings, dots)
        # S7 round 3: the 12-word line-type note (full at s07_04 + 3.1 s = 22.08 s) must stay >= 4.0 s, so it leaves at
        # s07_04 + 7.15 s (= 26.13 s, still before the s07_05 sentence at 27.26 s) and the table + markers fade in right after
        # (full at ~26.5 s, i.e. ~1 s after "9.35" is spoken) and stay until s07_06 clears (~30.75 s) = ~4.2 s.  The kind tag
        # swaps at the s07_05 cue.  The note and the table share the same spot, so the note goes out first.
        self.at("s07_04", 7.15)
        self.off_all([self.note4])
        self.play(FadeOut(self.note4), run_time=0.1)
        self.play(FadeIn(rings), FadeIn(dots), FadeIn(hdr), FadeIn(rows), run_time=0.3)
        dwell_on(self, hdr)
        for i, r in enumerate(rows):
            dwell_on(self, r, f"table row seed {SEEDS[i]}", words=5)
        self.tlog("s07_05 table fully visible")
        self.cue(sid)
        self.play(FadeOut(self.tag), run_time=0.2)
        self.tag = newtag
        self.play(FadeIn(newtag), run_time=0.3)
        chk("s07_05 table", [("header", hdr), ("row 0", rows[0]), ("row 1", rows[1]), ("row 2", rows[2])])
        chk2("s07_05 table vs call-out", ("header", hdr), [("call-out 9.35 underline", self.cB.ul), ("call-out 9.35", self.cB.body)])
        chk2("s07_05 table vs axes", ("table", self.tbl5), [("x tick labels", P["xlabs"]), ("x axis title", P["xtitle"])])
        chk2("s07_05 kind tag", ("kind tag", newtag), [("title", self.title), ("call-out 13.81", self.cA.body)])
        chk("s07_05 markers", [("ring seed 2 (step 500)", rings[2]), ("dot seed 2 (last)", dots[2])])
        chk2("s07_05 markers vs original label", ("original-run label", self.orig_lab), [("rings", rings), ("dots", dots)])
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_06
    def s06(self, D):
        sid = "s07_06"
        N, A = D["steps"], D["anneal"]
        if A is None:
            print("MISSING-DATA judgement.json amendment.anneal_steps")
            A = 0
        self.cue(sid)
        self.clear(0.35)
        self.title = self.tag = self.leg = None
        newtag = kind_tag("Computed", "after Eq. 18, p.11")
        src = source_tag(PAPER_SRC + "Eq. 18, p.11")
        # card
        fr = card_frame(-6.3, 6.3, -2.6, 2.85)
        head = left_at(en("annealing exponent over training (Eq. 18, b = %d)" % B_EXPONENT, FS_LABEL, TXT), -6.0, 2.35)
        XA, XB, YA, YB = -5.2, 0.9, -1.55, 1.5
        gx = lambda n: XA + (XB - XA) * n / N                 # noqa: E731
        gy = lambda e: YA + (YB - YA) * e                     # noqa: E731
        ax = VGroup(Line([XA, YA, 0], [XB + 0.1, YA, 0], color=DIM, stroke_width=2), Line([XA, YA, 0], [XA, YB + 0.1, 0], color=DIM, stroke_width=2))
        for n in (0, A, N):
            ax.add(Line([gx(n), YA - 0.07, 0], [gx(n), YA, 0], color=DIM, stroke_width=2))
        xl = VGroup(*[en(f"{n:,}", FS_SMALL, DIM).move_to([gx(n), YA - 0.34, 0]) for n in (0, A, N)])
        yl = VGroup(en("0", FS_SMALL, DIM).move_to([XA - 0.3, gy(0), 0]), en("1", FS_SMALL, DIM).move_to([XA - 0.3, gy(1), 0]))
        xt = en("training step", FS_SMALL, DIM).move_to([(XA + XB) / 2, YA - 0.74, 0])
        bias = lambda x: B_EXPONENT * x / ((B_EXPONENT - 1.0) * x + 1.0)   # noqa: E731  (facts 3.4, Eq. 18)
        ns = np.linspace(0, N, 101)
        c_orig = poly([[gx(n), gy(bias(n / N)), 0] for n in ns], ANNEAL_ORIG, 4)
        c_fix = poly([[gx(n), gy(bias(min(n, A) / A)) if A else gy(1), 0] for n in ns], ANNEAL_FIX, 4)
        # legend / text block at the right of the plot
        RX = 2.2
        sw1 = Line([0, 0, 0], [0.4, 0, 0], color=ANNEAL_ORIG, stroke_width=5)
        t1a = en("original schedule", FS_LABEL, TXT)
        t1b = en(f"ends at step {N:,}", FS_SMALL, TXT)
        sw2 = Line([0, 0, 0], [0.4, 0, 0], color=ANNEAL_FIX, stroke_width=5)
        t2a = en("our fix", FS_LABEL, TXT)
        t2b = en(f"ends at step {A:,}", FS_SMALL, TXT)
        not_paper = en("our fix, not the paper's", FS_LABEL, WHITE, weight=BOLD)
        left_at(sw1, RX, 1.35); left_at(t1a, RX + 0.55, 1.35); left_at(t1b, RX + 0.55, 0.88)
        left_at(sw2, RX, 0.1); left_at(t2a, RX + 0.55, 0.1); left_at(t2b, RX + 0.55, -0.37)
        left_at(not_paper, RX, -1.15)
        nul = Underline(not_paper, color=WHITE, buff=0.06, stroke_width=3)
        grp_ax = VGroup(ax, xl, yl, xt)
        self.num("anneal steps, original schedule", "B/meta.json: steps = judgement B.steps", N, f"{N:,}", "ORIGINAL (setting)")
        self.num("anneal steps, our fix", "judgement.json: amendment.anneal_steps", A, f"{A:,}", "AMENDED (setting)")
        # ---- layout checks
        inside("s07_06 card", [("head", head), ("x labels", xl), ("x title", xt), ("not the paper's", not_paper), ("text 2b", t2b),
                               ("text 1a", t1a), ("y labels", yl)], fr)
        chk("s07_06 head", [("head", head), ("y labels", yl), ("x title", xt)])
        chk2("s07_06 head vs plot", ("head", head), [("axes", ax), ("curve fix", c_fix), ("curve orig", c_orig)])
        chk("s07_06 axis labels", [("x labels", xl), ("x title", xt), ("axes", ax)])
        chk2("s07_06 curves vs labels", ("curve orig", c_orig), [("y labels", yl), ("x labels", xl)])
        chk2("s07_06 curves vs labels", ("curve fix", c_fix), [("y labels", yl), ("x labels", xl), ("head", head)])
        chk("s07_06 text block", [("1a", t1a), ("1b", t1b), ("2a", t2a), ("2b", t2b), ("not the paper's", not_paper), ("sw1", sw1), ("sw2", sw2)])
        chk2("s07_06 underline", ("underline", nul), [("1a", t1a), ("1b", t1b), ("2a", t2a), ("2b", t2b), ("sw1", sw1), ("sw2", sw2)])
        chk2("s07_06 text block vs plot", ("text block", VGroup(t1a, t1b, t2a, t2b, not_paper)), [("axes", ax), ("curve orig", c_orig), ("x labels", xl)])
        chk2("s07_06 kind tag", ("kind tag", newtag), [("head", head), ("source tag", src)])
        self.play(FadeIn(fr), FadeIn(grp_ax), run_time=0.4)                 # frame + axes first; the annotations come 0.5 s later with the curve
        self.at(sid, 0.9)
        self.play(AnimationGroup(FadeIn(VGroup(newtag, src, head), run_time=0.5), Create(c_orig, run_time=1.0), FadeIn(VGroup(sw1, t1a), run_time=1.0)))
        dwell_on(self, head)
        dwell_on(self, grp_ax, "annealing axis labels", words=8)
        dwell_on(self, t1a)
        self.at(sid, 2.2)
        self.play(FadeIn(t1b), run_time=0.4)
        dwell_on(self, t1b)
        self.at(sid, 2.9)
        self.play(Create(c_fix), FadeIn(VGroup(sw2, t2a)), run_time=0.7)
        dwell_on(self, t2a)
        self.at(sid, 3.6)
        self.play(FadeIn(t2b), run_time=0.35)
        dwell_on(self, t2b)
        self.at(sid, 3.95)
        self.play(FadeIn(not_paper), FadeIn(nul), run_time=0.4)
        dwell_on(self, not_paper)
        self.tlog("s07_06 'our fix, not the paper's' fully visible")
        self.card6 = VGroup(newtag, src, fr, head, grp_ax, c_orig, c_fix, sw1, t1a, t1b, sw2, t2a, t2b, not_paper, nul)
        self.tag = newtag
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_07
    def s07(self, D):
        sid = "s07_07"
        thr_date = D["thr_date"] or "MISSING-DATA"
        if D["thr_date"] is None:
            print("MISSING-DATA judgement.json thresholds_fixed_on")
        lines = [("fix chosen after seeing the failure (post hoc)", "after seeing the failure (post hoc)"),
                 ("one fix only · results reported as they come", "one fix only"),
                 (f"thresholds fixed {thr_date}, before any run", "before any run")]
        ts, uls = [], []
        y = 1.2
        for s, key in lines:
            t = tx(s, FS_BODY, TXT)
            i = s.index(key)
            VGroup(*t[i:i + len(key)]).set_color(WHITE)
            left_at(t, -5.3, y)
            ts.append(t)
            uls.append(Underline(VGroup(*t[i:i + len(key)]), color=WHITE, buff=0.06, stroke_width=2.5))
            y -= 0.95
        fr = card_frame(-5.8, 5.8, ts[-1].get_center()[1] - 0.65, ts[0].get_center()[1] + 0.65)
        newtag = kind_tag("Our experiment", "protocol")
        self.num("thresholds fixed on", "judgement.json: thresholds_fixed_on", thr_date, thr_date, "ORIGINAL (rule date)")
        inside("s07_07 card", [(f"line {i}", t) for i, t in enumerate(ts)], fr)
        chk("s07_07 lines", [(f"line {i}", t) for i, t in enumerate(ts)])
        for i in range(3):
            chk2(f"s07_07 underline {i}", (f"underline {i}", uls[i]), [(f"line {j}", ts[j]) for j in range(3) if j != i])
        chk2("s07_07 frame vs tag", ("frame", fr), [("kind tag", newtag)])
        self.cue(sid)
        self.out([self.card6], 0.4)
        self.play(FadeIn(newtag), FadeIn(fr), run_time=0.4)
        self.tag = newtag
        self.at(sid, 0.8)
        self.play(FadeIn(ts[0]), run_time=0.4)
        dwell_on(self, ts[0], card=True)
        self.at(sid, 1.4)
        self.play(FadeIn(ts[1]), run_time=0.4)
        dwell_on(self, ts[1], card=True)
        self.at(sid, 1.9)
        self.play(Create(uls[0]), run_time=0.4)          # underlines follow the narration: failure / only one / every run
        self.at(sid, 2.5)
        self.play(FadeIn(ts[2]), run_time=0.4)
        dwell_on(self, ts[2], card=True)
        self.tlog("s07_07 all three lines fully visible")
        self.at(sid, 3.9)
        self.play(Create(uls[1]), run_time=0.4)
        self.at(sid, 5.5)
        self.play(Create(uls[2]), run_time=0.4)
        self.card7 = VGroup(newtag, fr, *ts, *uls)
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_08
    def bands_and_means(self, D, v, with_band=True):
        ch = self.ch
        ms = self.mean_series(D["c1"], v)
        line = poly(ch.pts([(s, m) for s, m, _ in ms]), VCOL[v], 3.5)
        bnd = band(ch.pts([(s, m + sd) for s, m, sd in ms]), ch.pts([(s, m - sd) for s, m, sd in ms]), VCOL[v]) if with_band else None
        return line, bnd

    def s08(self, D):
        sid = "s07_08"
        ch = self.ch = Chart(D["steps"])
        P = self.parts = ch.build()
        title = left_at(en("Experiment B · after the fix", FS_LABEL, TXT), SAFE_LEFT, 2.85)
        newtag = kind_tag("Our experiment", f"{len(SEEDS)} seeds")
        leg = self.leg = left_at(legend_row(D["NS"]), SAFE_LEFT, 2.38)
        lab = left_at(en("after our post hoc fix · (i), (ii) not re-run", FS_SMALL, WHITE, weight=BOLD), ch.X(0) + 0.3, -0.5)
        lines, bands = {}, {}
        for v in ("i", "ii", "iii", "iii_prime"):
            lines[v], bands[v] = self.bands_and_means(D, v)
        # right column: final-PSNR card (24 views), then the +3.94 call-out and the band note
        cap1 = left_at(en("final PSNR, 24 views", FS_SMALL, TXT), RC0, 1.95)
        cap2 = left_at(en(f"mean ± SD of {len(SEEDS)} seeds", FS_SMALL, DIM), RC0, 1.57)
        rows, vals = VGroup(), {}
        for k, v in enumerate(("iii", "iii_prime", "ii", "i")):
            y = 1.1 - k * 0.48
            sw = Line([0, 0, 0], [0.38, 0, 0], color=VCOL[v], stroke_width=5)
            left_at(sw, RC0, y)
            nm = left_at(en(VLAB[v], FS_LABEL, TXT), RC0 + 0.55, y)
            val = left_at(en(f"{D['a_mean'][v]:.2f} ± {D['a_sd'][v]:.2f}", FS_LABEL, TXT), RC0 + 1.55, y)
            rows.add(VGroup(sw, nm, val))
            vals[v] = val
            self.num(f"final PSNR {VLAB[v]} mean of seeds (24 views)", f"B_amend/final.csv: psnr_all (variant={v}, mean)", D["a_mean"][v], f"{D['a_mean'][v]:.2f}", "AMENDED")
            self.num(f"final PSNR {VLAB[v]} sample SD (24 views)", f"B_amend/final.csv: psnr_all (variant={v}, SD n-1)", D["a_sd"][v], f"{D['a_sd'][v]:.2f}", "AMENDED")
        cG = callout(["(iii) minus (ii), final PSNR,", f"mean of {len(SEEDS)} seeds"], f"{sg(D['gap'])} dB")
        cG.move_to([RC0 + cG.width / 2, -0.8 - cG.height / 2, 0])
        note = VGroup(en("shaded band: mean ± 1 SD", FS_SMALL, DIM))
        left_at(note, RC0, cG.get_bottom()[1] - 0.55)
        self.num("(iii) minus (ii), amended, mean of seeds", "B_amend/final.csv: psnr_all (iii - ii per seed, mean) = judgement B.final_gap_db", D["gap"], sg(D["gap"]), "AMENDED")
        self.cG, self.rows8 = cG, rows
        self.cue(sid)
        self.out([self.card7], 0.4)
        self.title = title
        self.tag = newtag
        self.play(FadeIn(P["axes"]), FadeIn(P["labels"]), run_time=0.4)     # axes first; title / tag / legend / label come 0.5 s later with the curves
        dwell_on(self, P["labels"], "chart axis labels")
        self.at(sid, 0.9)
        self.play(FadeIn(title), FadeIn(newtag), FadeIn(leg[0]), FadeIn(leg[1]), FadeIn(lab), FadeIn(bands["i"]), Create(lines["i"]), FadeIn(bands["ii"]), Create(lines["ii"]), run_time=0.7)
        dwell_on(self, title)
        dwell_on(self, leg[0], "chart legend item (i)"); dwell_on(self, leg[1], "chart legend item (ii)")
        dwell_on(self, lab)
        self.at(sid, 1.6)
        self.play(FadeIn(bands["iii"]), Create(lines["iii"]), FadeIn(bands["iii_prime"]), Create(lines["iii_prime"]), FadeIn(leg[2]), FadeIn(leg[3]), run_time=0.8)
        dwell_on(self, leg[2], "chart legend item (iii)"); dwell_on(self, leg[3], "chart legend item (iii')")
        self.at(sid, 2.4)
        self.play(FadeIn(cG), run_time=0.4)
        dwell_on(self, cG.caps, "3.94 caption")
        dwell_on(self, cG.big)
        self.tlog("s07_08 +3.94 dB fully visible")
        self.at(sid, 3.0)
        self.play(FadeIn(cap1), FadeIn(cap2), FadeIn(note), run_time=0.5)
        dwell_on(self, cap1); dwell_on(self, cap2); dwell_on(self, note, "chart notes", words=8)
        self.at(sid, 3.6)
        self.play(FadeIn(rows), run_time=0.5)
        for k, r in enumerate(rows):
            dwell_on(self, r[1], f"final-PSNR row name {k}")
            dwell_on(self, r[2], f"final-PSNR row value {k}")
        self.tlog("s07_08 final-PSNR card fully visible")
        # the two numbers the narration reads turn white as they are spoken (same treatment for the (ii) baseline and for (iii))
        self.at(sid, 7.3)
        ul_iii = Underline(vals["iii"], color=WHITE, buff=0.05, stroke_width=3)         # S7 round 3: a visible white emphasis, not only a colour change
        self.play(vals["iii"].animate.set_color(WHITE), Create(ul_iii), run_time=0.3)
        self.at(sid, 9.2)
        ul_ii = Underline(vals["ii"], color=WHITE, buff=0.05, stroke_width=3)
        self.play(vals["ii"].animate.set_color(WHITE), Create(ul_ii), run_time=0.3)
        # ---- layout checks
        chk2("s07_08 title", ("title", title), [("kind tag", newtag), ("legend row", leg), ("y axis title", P["ytitle"]), ("y tick labels", P["ylabs"])])
        chk2("s07_08 legend", ("legend row", leg), [("kind tag", newtag), ("y axis title", P["ytitle"]), ("y tick labels", P["ylabs"]), ("axes", P["axes"]),
                                                    ("after-fix label", lab)])
        chk2("s07_08 after-fix label", ("after-fix label", lab), [("axes", P["axes"]), ("y tick labels", P["ylabs"]),
                                                                 ("(iii') mean line", lines["iii_prime"]), ("(iii) mean line", lines["iii"])])
        chk("s07_08 card rows", [("caption 1", cap1), ("caption 2", cap2), ("row 0", rows[0]), ("row 1", rows[1]), ("row 2", rows[2]), ("row 3", rows[3])])
        chk2("s07_08 card vs kind tag", ("caption 1", cap1), [("kind tag", newtag), ("legend row", leg)])
        chk2("s07_08 call-out", ("call-out", cG.body), [("row 3", rows[3]), ("band note", note)])
        chk2("s07_08 call-out underline", ("call-out underline", cG.ul), [("band note", note)])
        chk2("s07_08 note", ("band note", note), [("x tick labels", P["xlabs"])])
        self.tbl8 = VGroup(cap1, cap2, rows, note, cG, lab, ul_iii, ul_ii)   # underlines leave with the card (S7 r3 verifier: they lingered to s07_11)
        self.curves8 = VGroup(*[bands[v] for v in bands], *[lines[v] for v in lines])
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_09
    def s09(self, D):
        sid = "s07_09"
        ch, P = self.ch, self.parts
        C = D["c1"]
        seed_lines = VGroup(*[dashed(ch.pts(C[("ii", s)]), VCOL["ii"], 3.5, DASH[s]["num_dashes"], DASH[s]["ratio"]) for s in SEEDS])
        x0 = RC0
        cap = left_at(en("(ii) per seed · not re-run", FS_SMALL, TXT), x0, 1.95)
        cols = [x0, x0 + 1.45, x0 + 3.0]

        def head2(a, b, x):
            return left_at(VGroup(en(a, FS_SMALL, DIM), en(b, FS_SMALL, DIM)).arrange(DOWN, buff=0.04, aligned_edge=LEFT), x, 1.3)

        heads = VGroup(left_at(en("seed", FS_SMALL, DIM), cols[0], 1.46), head2("(ii) final,", "24 views", cols[1]),
                       head2("(iii) − (ii),", "24 views", cols[2]))
        rows, gaps, fins = VGroup(), [], []
        for i, s in enumerate(SEEDS):
            y = 0.6 - i * 0.6
            sw = seed_swatch(ch, C, s)
            sw.move_to([cols[0] + sw.width / 2, y, 0])
            sn = left_at(en(f"{s}", FS_LABEL, TXT), cols[0] + 0.9, y)
            fin = left_at(en(f"{D['f1'][('ii', s)]['psnr_all']:.2f}", FS_LABEL, TXT), cols[1], y)
            gp = left_at(en(f"{sg(D['gaps'][i])} dB", FS_LABEL, TXT), cols[2], y)
            rows.add(VGroup(sw, sn, fin, gp))
            gaps.append(gp); fins.append(fin)
            self.num(f"(ii) final PSNR, seed {s} (24 views)", "B_amend/final.csv: psnr_all (variant=ii)", D["f1"][("ii", s)]["psnr_all"], f"{D['f1'][('ii', s)]['psnr_all']:.2f}", "AMENDED (= original run, SPEC 11.3)")
            self.num(f"(iii) minus (ii), seed {s}", "B_amend/final.csv: psnr_all (iii - ii) = judgement B.final_gap_db_per_seed", D["gaps"][i], sg(D["gaps"][i]), "AMENDED")
        # per-seed gap range: same call-out style as +3.94 (the table keeps the three exact rows)
        gmin, gmax = min(D["gaps"]), max(D["gaps"])
        cD = callout(["(iii) − (ii), per seed"], f"{sg(gmin)} to {sg(gmax)} dB")
        cD.move_to([RC0 + cD.width / 2, -1.05 - cD.height / 2, 0])
        self.cD = cD
        self.num("(iii) minus (ii), smallest per-seed gap", "B_amend/final.csv: psnr_all (iii - ii, min over seeds)", gmin, sg(gmin), "AMENDED")
        self.num("(iii) minus (ii), largest per-seed gap", "B_amend/final.csv: psnr_all (iii - ii, max over seeds)", gmax, sg(gmax), "AMENDED")
        # chart side: the (ii) seed lines only; seed lines are told apart by dash style (same style in the table)
        outs = [self.tbl8, self.curves8]
        self.cue(sid)
        self.out(outs, 0.4)
        leg = self.leg
        self.play(AnimationGroup(Create(seed_lines, run_time=1.0), FadeIn(cD, run_time=0.5),
                                 *[leg[k].animate(run_time=0.5).set_opacity(0.3) for k in (0, 2, 3)]))     # the three variants not drawn here dim
        dwell_on(self, cD.caps, "gap range caption")
        dwell_on(self, cD.big)
        self.tlog("s07_09 gap-range call-out fully visible")
        self.at(sid, 1.5)
        self.play(FadeIn(cap), FadeIn(heads), run_time=0.4)
        dwell_on(self, cap); dwell_on(self, heads, "table column heads", words=10)
        for i, r in enumerate(rows):
            self.at(sid, (2.1, 3.4, 4.7)[i])
            self.play(FadeIn(r), run_time=0.5)
            dwell_on(self, r[1], f"table row seed {SEEDS[i]} name", words=3)
            dwell_on(self, r[2], f"table row seed {SEEDS[i]} (ii) final", words=3)
            dwell_on(self, r[3], f"table row seed {SEEDS[i]} gap", words=3)
        self.tlog("s07_09 table fully visible")
        imax = max(range(len(gaps)), key=lambda k: D["gaps"][k])
        imin = min(range(len(gaps)), key=lambda k: D["gaps"][k])
        chk("s07_09 table", [("caption", cap), ("heads", heads), ("row 0", rows[0]), ("row 1", rows[1]), ("row 2", rows[2])])
        for i, r in enumerate(rows):
            chk(f"s07_09 row {i}", [("swatch", r[0]), ("seed", r[1]), ("final", r[2]), ("gap", r[3])])
        chk("s07_09 heads", [("seed head", heads[0]), ("final head", heads[1]), ("gap head", heads[2])])
        chk2("s07_09 gap-range call-out", ("call-out", cD.body), [("row 2", rows[2]), ("caption", cap), ("heads", heads)])
        chk2("s07_09 gap-range underline", ("call-out underline", cD.ul), [("x tick labels", P["xlabs"]), ("x axis title", P["xtitle"])])
        chk2("s07_09 caption vs kind tag", ("caption", cap), [("kind tag", self.tag), ("legend row", self.leg)])
        chk2("s07_09 table vs axes", ("table", VGroup(cap, heads, rows)), [("x tick labels", P["xlabs"]), ("x axis title", P["xtitle"])])
        chk2("s07_09 lines vs axes", ("seed lines", seed_lines), [("x axis", P["xline"]), ("legend row", self.leg)])
        self.seed_lines9 = seed_lines
        self.tbl9 = VGroup(cap, heads, rows)
        self.imax, self.imin = imax, imin
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_10
    def s10(self, D):
        sid = "s07_10"
        ch, P = self.ch, self.parts
        gain = D["ii_gain"]
        fr = card_frame(RC0, RC1, -0.45, 1.85)
        ptag = pill_on_frame(pill("Our experiment", "post hoc"), fr, UP, LEFT, inset=0.25)
        h1 = left_at(en(f"(ii), 12 views, step {D['c1'][('ii', SEEDS[0])][0][0]} → {D['steps']:,}", FS_SMALL, TXT), RC0 + 0.2, 1.25)
        prow = VGroup()
        for i, s in enumerate(SEEDS):
            y = 0.75 - i * 0.45
            sw = seed_swatch(ch, D["c1"], s)
            sw.move_to([RC0 + 0.2 + sw.width / 2, y, 0])
            sn = left_at(en(f"seed {s}", FS_LABEL, TXT), RC0 + 1.1, y)
            gv = left_at(en(f"{sg(gain[i])} dB", FS_LABEL, WHITE, weight=BOLD), RC0 + 2.55, y)
            prow.add(VGroup(sw, sn, gv))
            self.num(f"(ii) change, step 500 -> final, seed {s}", "B_amend/curves.csv: psnr_all (variant=ii, last - first; 12 views) = judgement posthoc.B_ii_gain_per_seed", gain[i], sg(gain[i]), "POST-HOC")
        thr = D["rule_thr"]
        rule = VGroup(left_at(en("pre-set rule: baseline must gain", FS_SMALL, TXT), RC0, -0.74),
                      left_at(en(f"≥ {thr:g} dB after first evaluation" if thr is not None else "≥ ? dB", FS_SMALL, TXT), RC0, -1.1))
        if thr is not None:
            self.num("rule threshold", "SPEC.md section 3 rule 0a ('< 1.0 dB')", thr, f"{thr:g} dB", "ORIGINAL (rule, fixed 2026-12-03)")
        ms = D["ms"]
        ms_t1 = en("ms per step", FS_SMALL, TXT)
        ms_keyg = en("step times, not a speed-up", FS_SMALL, DIM)       # lights up DIM -> WHITE at +8.0 s
        left_at(ms_keyg, RC0, -2.04)                                     # S7 round 3: comes in with the verdict (sentence + 6.7 s), not with the card
        mscard = VGroup(left_at(ms_t1, RC0, -1.64),
                        left_at(en(f"(i) {ms['i']:.2f} · (ii) {ms['ii']:.2f}", FS_SMALL, TXT), RC0, -2.44),
                        left_at(en(f"(iii) {ms['iii']:.2f} · (iii′) {ms['iii_prime']:.2f}", FS_SMALL, TXT), RC0, -2.84))
        ms_div = Line([RC0, -1.36, 0], [RC1, -1.36, 0], color=DIM, stroke_width=1.5)
        for v in VCOL:
            self.num(f"ms per step {VLAB[v]}", f"B_amend/final.csv: ms_per_step (variant={v}, mean) = judgement B.ms_per_step", ms[v], f"{ms[v]:.2f}", "AMENDED (measured step time)")
        sp = callout([], ["speed-up", "not measurable"])
        sp.move_to([ch.X(0) + 0.4 + sp.width / 2, -0.95, 0])
        self.num("speed-up verdict", "judgement.json: B.speed_verdict = null (reason baseline_not_trained)", None, "not measurable", "AMENDED (verdict)")
        self.cue(sid)
        self.out([self.tbl9], 0.4)
        self.sp10 = sp
        self.play(FadeIn(fr), run_time=0.4)     # panel frame only: the verdict comes in later, right before the narration says it (see below)
        self.at(sid, 1.0)
        self.play(FadeIn(ptag), FadeIn(h1), FadeIn(prow[0]), run_time=0.4)
        dwell_on(self, h1)
        dwell_on(self, prow[0][1], "post hoc row seed 0 name", words=3); dwell_on(self, prow[0][2], "post hoc row seed 0 value", words=3)
        self.at(sid, 1.5)
        self.play(FadeIn(prow[1]), run_time=0.4)
        dwell_on(self, prow[1][1], "post hoc row seed 1 name", words=3); dwell_on(self, prow[1][2], "post hoc row seed 1 value", words=3)
        self.at(sid, 2.0)
        self.play(FadeIn(prow[2]), run_time=0.4)
        dwell_on(self, prow[2][1], "post hoc row seed 2 name", words=3); dwell_on(self, prow[2][2], "post hoc row seed 2 value", words=3)
        self.at(sid, 2.4)
        self.off_all([self.cD])
        self.play(FadeOut(self.cD), run_time=0.4)                                   # the gap-range call-out stays through the start of s07_10
        self.at(sid, 2.9)
        self.play(FadeIn(rule), run_time=0.4)
        dwell_on(self, rule, "pre-set rule text")
        self.at(sid, 3.4)
        self.play(FadeIn(mscard), FadeIn(ms_div), run_time=0.5)
        dwell_on(self, mscard, "per-step time card")                    # real word count (13), no override
        # S7 round 2 (main-conversation ruling 2026-12-12: do not spoil the verdict): "speed-up not measurable" must not be on screen
        # earlier than ~2.5 s before the narration says it ("can't measure a speed-up", 72.86-73.66 s = sentence + 9.1 s).
        # It fades in at sentence + 6.7 s (70.48-70.88 s) and stays through s07_11 (moved to the top-left there): ~12.4 s.
        # Lesson 19 holds (>= the +3.94 dwell of 7.7 s).
        self.at(sid, 6.7)
        self.play(FadeIn(sp), FadeIn(ms_keyg), run_time=0.4)
        dwell_on(self, ms_keyg, "step times note")                       # 5 words
        dwell_on(self, sp.big, "speed verdict", words=3)
        self.tlog("s07_10 'not measurable' fully visible")
        self.at(sid, 8.0)
        self.play(ms_keyg.animate.set_color(WHITE), run_time=0.3)                # "not a speed-up" lights up as the sentence ends
        chk("s07_10 panel", [("header", h1), ("row 0", prow[0]), ("row 1", prow[1]), ("row 2", prow[2])])
        inside("s07_10 panel", [("header", h1), ("row 0", prow[0]), ("row 2", prow[2])], fr)
        chk2("s07_10 panel pill", ("header", h1), [("pill", ptag)])
        chk2("s07_10 rule", ("rule", rule), [("panel frame", fr), ("per-step card", mscard), ("divider", ms_div)])
        chk2("s07_10 divider", ("divider", ms_div), [("per-step card", mscard), ("rule", rule)])
        chk2("s07_10 per-step card", ("per-step card", VGroup(mscard, ms_keyg)), [("x tick labels", P["xlabs"]), ("x axis title", P["xtitle"])])
        chk("s07_10 rule lines", [("rule line 1", rule[0]), ("rule line 2", rule[1])])
        chk("s07_10 card lines", [(f"card line {i}", m) for i, m in enumerate([mscard[0], ms_keyg, mscard[1], mscard[2]])])
        chk2("s07_10 verdict", ("verdict call-out", sp.body), [("axes", P["axes"]), ("y tick labels", P["ylabs"]), ("(ii) lines", self.seed_lines9),
                                                           ("x axis title", P["xtitle"]), ("x tick labels", P["xlabs"])])
        chk2("s07_10 verdict underline", ("verdict underline", sp.ul), [("x axis", P["xline"]), ("(ii) lines", self.seed_lines9), ("x tick labels", P["xlabs"])])
        chk2("s07_10 panel vs tag", ("panel pill", ptag), [("kind tag", self.tag), ("legend row", self.leg)])
        self.s10_grp = VGroup(fr, ptag, h1, prow, rule, mscard, ms_keyg, ms_div, sp)
        self.check_safe(sid)

    # -------------------------------------------------------------- s07_11
    def s11(self, D):
        sid = "s07_11"
        tag = kind_tag("Our experiment", "post hoc · after the fix")
        badge = right_at(en("post hoc · vs single pass · not a speed-up", FS_LABEL, WHITE, weight=BOLD), SAFE_RIGHT, 2.80)
        # ---------------- the panel (ours only; the paper's Table 2 row is shown in segment 9)
        first = D["c1"][("i", SEEDS[0])][0][0]
        fr = card_frame(-5.6, 5.6, -2.6, 2.45)
        head = left_at(en(f"step {first} · 12 views", FS_SMALL, TXT), -5.35, 2.05)
        lg = VGroup()
        for lab, col, kind in (("(iii)", VAR_III, "dot"), ("(iii′)", VAR_IIIP, "dot"), ("(i) final", VAR_I, "dash")):
            if kind == "dot":
                sw = Dot(radius=0.08, color=col)
            else:
                sw = DashedLine([0, 0, 0], [0.64, 0, 0], color=col, stroke_width=3, dash_length=0.08)
            lg.add(VGroup(sw, en(lab, FS_SMALL, TXT)).arrange(RIGHT, buff=0.12))
        lg.arrange(RIGHT, buff=0.4)
        left_at(lg, -5.35, 1.62)
        ymap = lambda v: -1.95 + (v - 22.5) * 0.78               # noqa: E731
        xs = [-3.6, 0.0, 3.6]
        elems = []
        for i, s in enumerate(SEEDS):
            xc = xs[i]
            tgt = D["target"][i]
            ln = DashedLine([xc - 0.9, ymap(tgt), 0], [xc + 0.9, ymap(tgt), 0], color=VAR_I, stroke_width=3, dash_length=0.1)
            tl = en(f"{tgt:.2f}", FS_SMALL, TXT).move_to([xc, ymap(tgt) - 0.27, 0])
            d3 = Dot(radius=0.08, color=VAR_III).move_to([xc - 0.45, ymap(D["ph500"]["iii"][i]), 0])
            l3 = left_at(en(f"{D['ph500']['iii'][i]:.2f}", FS_SMALL, TXT), xc - 0.25, ymap(D["ph500"]["iii"][i]))
            d4 = Dot(radius=0.08, color=VAR_IIIP).move_to([xc - 0.45, ymap(D["ph500"]["iii_prime"][i]), 0])
            l4 = left_at(en(f"{D['ph500']['iii_prime'][i]:.2f}", FS_SMALL, TXT), xc - 0.25, ymap(D["ph500"]["iii_prime"][i]))
            sn = en(f"seed {s}", FS_SMALL, DIM).move_to([xc, -2.25, 0])
            elems.append(VGroup(ln, tl, d3, l3, d4, l4, sn))
            self.num(f"(i) final PSNR, seed {s} (12 views)", "B_amend/curves.csv: psnr_all (variant=i, last step) = judgement posthoc.B_vs_single.iii.target_psnr_db_per_seed", tgt, f"{tgt:.2f}", "POST-HOC")
            self.num(f"(iii) PSNR at step 500, seed {s}", "B_amend/curves.csv: psnr_all (variant=iii, step=500; 12 views)", D["ph500"]["iii"][i], f"{D['ph500']['iii'][i]:.2f}", "POST-HOC (amended run)")
            self.num(f"(iii') PSNR at step 500, seed {s}", "B_amend/curves.csv: psnr_all (variant=iii_prime, step=500; 12 views)", D["ph500"]["iii_prime"][i], f"{D['ph500']['iii_prime'][i]:.2f}", "POST-HOC (amended run)")
            chk(f"s07_11 seed {s} marks", [("(i) line", ln), ("(i) label", tl), ("(iii) dot", d3), ("(iii) label", l3), ("(iii') dot", d4), ("(iii') label", l4), ("seed name", sn)])
            inside(f"s07_11 seed {s}", [("(i) label", tl), ("(iii') label", l4), ("seed name", sn), ("(i) line", ln)], fr)
            chk2(f"s07_11 seed {s} vs legend", ("legend", lg), [("(iii') label", l4), ("(iii') dot", d4)])
        # "in every seed" (narration) is a data fact: checked here, not printed as a number because it is not on the screen
        print(f"[seg7] posthoc claim 'in every seed' (not shown as a number): (iii) {sum(1 for p, t in zip(D['ph500']['iii'], D['target']) if p >= t)} of {len(SEEDS)}, "
              f"(iii') {sum(1 for p, t in zip(D['ph500']['iii_prime'], D['target']) if p >= t)} of {len(SEEDS)} seeds at/above (i) final at step {first}")
        # ---------------- layout checks
        chk2("s07_11 head", ("head", head), [("legend", lg), ("kind tag", tag)])
        inside("s07_11 panel", [("head", head), ("legend", lg)], fr)
        print(f"[seg7] s07_11 badge-tag gap = {gap(badge, tag):.3f}")
        chk2("s07_11 badge", ("badge", badge), [("kind tag", tag), ("panel", fr)])
        chk2("s07_11 kind tag", ("kind tag", tag), [("badge", badge), ("panel", fr)])
        # the s07_10 verdict stays on screen: it shrinks into the free top-left strip above the panel (one line, FS 30)
        sp_new = callout([], ["speed-up: not measurable"], bigsize=30)
        left_at(sp_new, SAFE_LEFT, 2.93)
        chk2("s07_11 verdict", ("verdict call-out", sp_new), [("panel", fr), ("badge", badge), ("kind tag", tag), ("head", head)])
        chk2("s07_11 verdict underline", ("verdict underline", sp_new.ul), [("panel", fr)])
        sp_old = self.sp10
        outs = [m for m in self.mobjects if m is not sp_old]
        self.cue(sid)
        self.off_all(outs)
        self.play(*[FadeOut(m) for m in outs], FadeTransform(sp_old, sp_new), run_time=0.3)     # S7 round 3: Transform scrambled the glyphs
        self.tag = tag
        self.play(FadeIn(fr), run_time=0.4)                                     # the panel frame first; tag / badge / head / legend 0.4 s later
        self.play(FadeIn(tag), FadeIn(badge), FadeIn(head), FadeIn(lg), run_time=0.4)
        dwell_on(self, head); dwell_on(self, badge); dwell_on(self, lg, "left legend", words=7)
        for i, e in enumerate(elems):
            self.at(sid, 1.3 + 1.5 * i)
            self.play(FadeIn(e), run_time=0.5)
            dwell_on(self, VGroup(e[1], e[3], e[5], e[6]), f"seed {SEEDS[i]} labels", words=5)
        self.tlog("s07_11 panel fully visible")
        self.check_safe(sid)
