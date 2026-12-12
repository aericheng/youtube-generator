"""Segment 5: where the samples go (s-space) and our experiment A (s05_01 .. s05_08).

s05_01 64 samples even in t vs even in s (D/s_space.csv)   [Computed]
s05_02 Eq. 11 (Paper) + the g(x) = 1/x expansion           [Computed]
s05_03 same two rows, samples within distance 1 in white; "paper does not give t_n, t_f" card [Paper]
s05_04 set-up card: Experiment A, (a) small box, (b) huge box, (c) contraction + disparity spacing [Illustration]
s05_05 PSNR bars (fg, bg; error bar = sample std of 3 seeds) + our reconstructions (seed 0) [Our experiment]
s05_06 per-seed gains (table swaps in after the reconstructions leave), then finest-level cells per region + weight share [Our experiment]
s05_07 foreground depth error x ratio [Our experiment]
s05_08 "(c) changes the map and the spacing together" [Our reading] + the paper's own ablation [Redrawn from]

Inputs (all read at render time from exp/; nothing is read at import time):
  D/s_space.csv, D/s_space_summary.json, A/final.csv, A/capacity.csv, A/meta.json, A/recon/*.png,
  judgement.json (A, D; cross-checks only -- every number on screen is recomputed from the CSVs here),
  ../facts.md (Table 2 rows H and "Our Complete Model": the paper's own numbers for s05_08).
Missing input -> ``need()`` prints MISSING-DATA and that part of the frame shows a ``pending_box``.
Every on-screen number is printed as ``[seg5] NUM <item> | <file:column> | <raw> | <shown>`` at the end of the render.

Colours: variants (a)(b)(c) = VAR_COLORS, samples even in s = SAMPLE_C (all from common.py, README "本集配色");
only T_COL (samples even in t, the grey comparison row) is defined here.

Layout self-check (common.py helpers, README "版面自檢 helper"): every text is registered with dwell_on (and dwell_off /
off_all when it leaves), neighbours are measured with chk / chk2, nothing fades out and in inside one play next to each
other (the table swap and the s05_08 clear are separate plays), and dwell_report() runs after finish().  Pills are not
registered (README: pills are exempt) and a pill on a frame line (pill_on_frame) is not compared with its own frame.
"""
from __future__ import annotations

import csv
import json
import math
import re

from common import *  # noqa: F401,F403
from common import _dwell_list  # noqa: F401  (underscore names are not exported by import *)

# ====================================================================== constants
VAR = VAR_COLORS                       # from common.py (README "本集配色")
VAR_NAME = {"a": "(a) small box", "b": "(b) huge box", "c": "(c) contraction + disparity spacing"}
T_COL = GREY_B             # samples even in t (the comparison row; samples even in s use SAMPLE_C)
SEEDS = ("0", "1", "2")      # replaced in load_data() by A/meta.json "seeds" (MISSING-DATA is printed if that key is absent)
PAPER_SRC = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · "
# illustration geometry only (exp/SPEC.md 1.4: boxes [-1.5, 1.5]^3 and [-64, 64]^3); not an experimental number
BOX_A, BOX_B = 1.5, 64.0
NEAR_OBJS = [(0.45, 40), (0.8, 160), (0.95, 280)]      # (distance, angle deg): sketch of the near cluster
FAR_OBJS = [(12.0, 75), (35.0, 200), (35.0, 320)]      # sketch of far objects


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
    """Cross-check of a number recomputed from the CSVs against judgement.json / summary (was `chk` before common.chk existed)."""
    if ref is None or mine is None:
        print(f"[seg5] check {name}: no reference")
        return
    ok = abs(mine - ref) <= tol * max(1.0, abs(ref))
    print(f"[seg5] check {name}: {'ok' if ok else 'MISMATCH'} (csv {mine!r} vs judgement/summary {ref!r})")


def tx(s, size=FS_LABEL, color=TXT, **kw):
    """en() with one glyph per character (spaces included) so glyph index == character index."""
    t = en(s, size, color, disable_ligatures=True, **kw)
    assert len(t) == len(s), f"glyph count {len(t)} != {len(s)}: {s!r}"
    return t


def span_of(s, sub):
    i = s.index(sub)
    return i, i + len(sub)


def left_at(m, x, y):
    m.move_to([x + m.width / 2, y, 0])
    return m


def right_at(m, x, y):
    m.move_to([x - m.width / 2, y, 0])
    return m


def bar_rect(x, y0, w, h, col, op=0.85):
    h = max(h, 1e-3)
    r = Rectangle(width=w, height=h).set_stroke(col, 2).set_fill(col, op)
    r.move_to([x, y0 + h / 2, 0])
    return r


def err_bar(x, y_lo, y_hi, cap=0.08, color=WHITE):
    return VGroup(Line([x, y_lo, 0], [x, y_hi, 0], stroke_width=2.2, color=color),
                  Line([x - cap, y_lo, 0], [x + cap, y_lo, 0], stroke_width=2.2, color=color),
                  Line([x - cap, y_hi, 0], [x + cap, y_hi, 0], stroke_width=2.2, color=color))


def chk2(where, anchor, others):
    """common.chk of one anchor against each of several others: anchor = (name, mob), others = [(name, mob), ...].
    (common.chk compares every pair of a list, which would also compare things that are meant to touch.)"""
    bad = []
    for o in others:
        bad += chk(where, [anchor, o])
    return bad


def sg(x, nd=2):
    """Signed number with a real minus sign."""
    return ("+" if x >= 0 else "−") + f"{abs(x):.{nd}f}"


def line_text_hits(where, x, y0, y1, named):
    """A vertical line at x from y0 to y1 must not pass through any text box (bounding boxes of single labels)."""
    hits = []
    for nm, m in named:
        if m.get_left()[0] <= x <= m.get_right()[0] and m.get_bottom()[1] < y1 and m.get_top()[1] > y0:
            hits.append(nm)
            print(f"OVERLAP {where}: line x={x:.2f} crosses {nm}")
    return hits


def contract(t):
    """Mip-NeRF 360 Eq. 10 along a ray from the origin: radius r -> r (r <= 1), 2 - 1/r (r > 1)."""
    return t if t <= 1 else 2 - 1 / t


def legend_row(size=FS_SMALL):
    items = []
    for k in "abc":
        sq = Square(0.16).set_stroke(width=0).set_fill(VAR[k], 1)
        t = en(VAR_NAME[k], size, TXT).next_to(sq, RIGHT, buff=0.1)
        items.append(VGroup(sq, t))
    return VGroup(*items).arrange(RIGHT, buff=0.4)


# ====================================================================== data
def load_data():
    D = dict(J=_json("judgement.json") or {})
    D["sum"] = _json("D/s_space_summary.json")
    rows = _rows("D/s_space.csv")
    D["ss"] = None
    if rows is not None:
        D["ss"] = {m: sorted([(int(r["i"]), float(r["s"]), float(r["t"])) for r in rows if r["mode"] == m])
                   for m in ("s_linear_disparity", "t_linear")}
        for m, v in D["ss"].items():
            print(f"[seg5] D/s_space.csv {m}: {len(v)} rows, t {v[0][2]:.4f} .. {v[-1][2]:.4f}")
    fin = _rows("A/final.csv")
    D["final"] = None
    if fin is not None:
        D["final"] = {(r["variant"], r["seed"]): {k: float(v) for k, v in r.items() if k not in ("variant", "seed")}
                      for r in fin}
    cap = _rows("A/capacity.csv")
    D["cap"] = None
    if cap is not None:
        D["cap"] = {(r["variant"], r["seed"], r["region"]): (float(r["weight_share"]), float(r["cells_finest"] or "nan"))
                    for r in cap if r["region"] in ("near", "mid", "far")}
    D["meta"] = _json("A/meta.json")
    global SEEDS
    if D["meta"] and D["meta"].get("seeds"):
        SEEDS = tuple(str(x) for x in D["meta"]["seeds"])
        print(f"[seg5] seeds from A/meta.json: {SEEDS}")
    else:
        # never fall back silently: the seed list decides "3 seeds" and the per-seed table rows on screen
        print(f"MISSING-DATA A/meta.json 'seeds' (file or key missing/empty): on-screen seed count and table would use the "
              f"built-in default {SEEDS} -- not deliverable")
    D["paper"] = load_paper_ablation()
    cross_check(D)
    return D


def load_paper_ablation():
    """Table 2 rows H (No Contraction) and 'Our Complete Model' from facts.md: PSNR column found by its header name,
    page number from the '### 8.4 Table 2' heading, scene name from the 'on the ... scene' sentence under it."""
    p = EP_DIR / "facts.md"
    if not p.exists():
        print("MISSING-DATA facts.md")
        return None
    lines = p.read_text(encoding="utf-8").splitlines()
    try:
        h0 = next(i for i, ln in enumerate(lines) if re.match(r"###\s+8\.4\s+Table 2", ln))
    except StopIteration:
        print("MISSING-DATA facts.md (heading '8.4 Table 2')")
        return None
    mp = re.search(r"[（(]p\.(\d+)[）)]", lines[h0])
    ms = re.search(r"on the (\w+) scene", " ".join(lines[h0:h0 + 3]))
    hdr = next((ln for ln in lines[h0:h0 + 12] if ln.startswith("|") and "PSNR" in ln), None)
    if not (mp and ms and hdr):
        print("MISSING-DATA facts.md (Table 2 page / scene / header)")
        return None
    cells = [c.strip() for c in hdr.strip().strip("|").split("|")]
    ci = next(i for i, c in enumerate(cells) if "PSNR" in c)
    out = dict(page=mp.group(1), scene=ms.group(1), psnr_col=cells[ci])
    for key, head in (("noc", "| H | No Contraction |"), ("full", "| — | Our Complete Model |")):
        ln = next((x for x in lines[h0:h0 + 20] if x.startswith(head)), None)
        if ln is None:
            print(f"MISSING-DATA facts.md (Table 2 row {head})")
            return None
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        out[key] = c[ci]
        print(f"[seg5] facts.md Table 2 {key}: column {cells[ci]!r} = {c[ci]} (row {ln.strip()[:60]})")
    print(f"[seg5] facts.md Table 2: page {out['page']}, scene {out['scene']}")
    return out


def seed_vals(D, v, col):
    return [D["final"][(v, s)][col] for s in SEEDS]


def region_mean(D, v, region, what):
    i = 0 if what == "share" else 1
    return mean(D["cap"][(v, s, region)][i] for s in SEEDS)


def cross_check(D):
    J, jA, jD = D["J"], D["J"].get("A", {}), D["J"].get("D", {})
    if D["final"]:
        for key, col in (("bg", "psnr_bg"), ("fg", "psnr_fg")):
            gain = []
            for s in SEEDS:
                gain.append(D["final"][("c", s)][col] - max(D["final"][("a", s)][col], D["final"][("b", s)][col]))
            D[f"{key}_gain"] = gain
            jk = "bg_gain_db" if key == "bg" else "fg_delta_db"
            xcheck(f"A.{jk}_mean", mean(gain), jA.get(f"{jk}_mean"))
            xcheck(f"A.{jk}_min", min(gain), jA.get(f"{jk}_min"))
            for i, g in enumerate(gain):
                xcheck(f"A.{jk}_per_seed[{i}]", g, (jA.get(f"{jk}_per_seed") or [None] * 3)[i])
        dm = {v: mean(seed_vals(D, v, "fg_depth_rel_med")) for v in "abc"}
        D["depth_mean"] = dm
        best = min("ab", key=lambda v: dm[v])
        D["depth_best"] = best
        D["depth_ratio"] = dm["c"] / dm[best]
        xcheck("A.fg_depth_ratio", D["depth_ratio"], jA.get("fg_depth_ratio"))
        if jA.get("fg_depth_ok") is not None and jA["fg_depth_ok"] != (D["depth_ratio"] <= 1.25):
            print(f"MISMATCH A.fg_depth_ok judgement {jA['fg_depth_ok']} vs recomputed {D['depth_ratio'] <= 1.25}")
    if D["cap"]:
        D["cells_ratio"] = region_mean(D, "c", "near", "cells") / region_mean(D, "b", "near", "cells")
        xcheck("A.cells_finest_near_ratio", D["cells_ratio"], jA.get("cells_finest_near_ratio"))
    if D["meta"] and jA.get("n_samples") is not None and D["meta"].get("n_samples") != jA["n_samples"]:
        print(f"MISMATCH A.n_samples meta {D['meta'].get('n_samples')} vs judgement {jA['n_samples']}")
    if D["ss"] and D["sum"]:
        for m, k in (("s_linear_disparity", "frac_t_le_1"), ("t_linear", "frac_t_le_1_tlinear")):
            fr = sum(1 for _, _, t in D["ss"][m] if t <= 1.0) / len(D["ss"][m])
            D[k] = fr
            xcheck(f"D.{k}", fr, jD.get(k))
            xcheck(f"s_space_summary.{k}", fr, D["sum"].get(k))


# ====================================================================== the scene
class Seg5(SegScene):
    SEG = 5

    def construct(self):
        D = self.D = load_data()
        self.nums = []
        self.leg = None
        self.call = None
        self.s01(D)
        self.s02(D)
        self.s03(D)
        self.s04(D)
        self.s05(D)
        self.s06(D)
        self.s07(D)
        self.s08(D)
        self.finish()
        dwell_report(self)                     # README: after finish(), one line per registered text
        for n in self.nums:
            print("[seg5] NUM " + " | ".join(str(x) for x in n))

    # -------------------------------------------------------------- utilities
    def num(self, item, src, raw, shown):
        self.nums.append((item, src, raw, shown))

    def tlog(self, what):
        print(f"[seg5] T {what}: segment time {self.now():.2f} s")

    def keep_leg(self):
        return (self.leg,) if self.leg is not None else ()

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

    def pending(self, sid, what):
        """Draw a loud placeholder for a sentence whose data is missing (never invented numbers)."""
        self.cue(sid)
        a = self.fit(sid, 1)[0]
        self.clear(0.3)
        self.play(FadeIn(pending_box(8, 3.2, f"DATA PENDING: {what}")), run_time=a)

    # -------------------------------------------------------------- shared: the t / s plot
    def build_plot(self, D):
        S = D["sum"]
        tn, tf, n = S["t_n"], S["t_f"], int(S["n"])
        for m in ("s_linear_disparity", "t_linear"):
            if len(D["ss"][m]) != n:
                print(f"MISMATCH D/s_space.csv {m} has {len(D['ss'][m])} rows, summary n = {n}")
        lo, hi = math.log10(tn), math.log10(tf)
        XL, XR = -6.0, 6.0
        px = lambda t: XL + (math.log10(t) - lo) / (hi - lo) * (XR - XL)      # noqa: E731
        Y_T, Y_S, Y_AX = 0.9, -0.2, -0.8
        axis = Line([XL - 0.1, Y_AX, 0], [XR + 0.25, Y_AX, 0], color=DIM, stroke_width=2)
        ticks, tlabs = VGroup(), VGroup()
        tick_ts = [tn, 1.0, 10.0, 100.0, tf]
        names = [f"{tn:g}", "1", "10", "100", f"{tf:,.0f}"]
        for t, nm in zip(tick_ts, names):
            ticks.add(Line([px(t), Y_AX - 0.08, 0], [px(t), Y_AX + 0.08, 0], color=DIM, stroke_width=2))
            tlabs.add(en(nm, FS_SMALL, DIM).move_to([px(t), Y_AX - 0.33, 0]))
        ax_title = left_at(en("distance t from the camera (log scale)", FS_SMALL, DIM), XL - 0.1, Y_AX - 0.78)
        dots_t = VGroup(*[Dot([px(t), Y_T, 0], radius=0.05, color=T_COL) for _, _, t in D["ss"]["t_linear"]])
        dots_s = VGroup(*[Dot([px(t), Y_S, 0], radius=0.05, color=SAMPLE_C) for _, _, t in D["ss"]["s_linear_disparity"]])
        lab_t = left_at(en(f"{n} samples even in distance t", FS_LABEL, T_COL), XL - 0.1, Y_T + 0.52)
        lab_s = left_at(en(f"{n} samples even in s", FS_LABEL, SAMPLE_C), XL - 0.1, Y_S + 0.52)
        tag = inline_tag("Computed", f"our t_n = {tn:g}, t_f = {tf:,.0f}")
        right_at(tag, XR + 0.25, Y_AX - 0.78)
        near_s = [d for d, (_, _, t) in zip(dots_s, D["ss"]["s_linear_disparity"]) if t <= 1.0]
        near_t = [d for d, (_, _, t) in zip(dots_t, D["ss"]["t_linear"]) if t <= 1.0]
        # the t = 1 line is NOT part of the group: it only appears in s05_03.  It rises from the axis and stops 0.32 under the
        # s row (so it never touches a dot, the underline of the near dots, or the row label)
        line1 = DashedLine([px(1.0), Y_AX, 0], [px(1.0), Y_S - 0.32, 0], color=WHITE, stroke_width=2.5, dash_length=0.1)
        grp = VGroup(axis, ticks, tlabs, ax_title, dots_t, dots_s, lab_t, lab_s, tag)
        P = dict(axis=VGroup(axis, ticks, tlabs, ax_title), axis_line=axis, ticks=ticks, tlabs=tlabs, ax_title=ax_title,
                 dots_t=dots_t, dots_s=dots_s, lab_t=lab_t, lab_s=lab_s,
                 tag=tag, line1=line1, near_s=near_s, near_t=near_t, tlab_1=tlabs[1], px=px, grp=grp,
                 Y_T=Y_T, Y_S=Y_S, Y_AX=Y_AX, XL=XL, XR=XR, tn=tn, tf=tf, n=n)
        print(f"[seg5] plot: t_n={tn} t_f={tf} n={n}; samples with t<=1: s-row {len(near_s)}, t-row {len(near_t)}")
        return P

    # -------------------------------------------------------------- s05_01
    def s01(self, D):
        if D["ss"] is None or D["sum"] is None:
            self.pending("s05_01", "D/s_space.csv")
            self.plot = None
            return
        P = self.plot = self.build_plot(D)
        P["grp"].shift(UP * (-0.2 - P["grp"].get_center()[1]))             # s05_01: roughly centred
        self.src_eq = source_tag(PAPER_SRC + "Eq. 11, p.4")
        self.cue("s05_01")
        w = self.fit("s05_01", 1.0, 2.2, 2.2, 0.7)
        self.play(FadeIn(P["axis"]), FadeIn(P["tag"]), FadeIn(self.src_eq), run_time=w[0])
        dwell_on(self, P["tlabs"], "tick labels")
        dwell_on(self, P["ax_title"])
        dwell_on(self, self.src_eq)
        self.play(FadeIn(P["lab_t"]), LaggedStart(*[FadeIn(d) for d in P["dots_t"]], lag_ratio=0.04), run_time=w[1])
        dwell_on(self, P["lab_t"])
        self.play(FadeIn(P["lab_s"]), LaggedStart(*[FadeIn(d) for d in P["dots_s"]], lag_ratio=0.04), run_time=w[2])
        dwell_on(self, P["lab_s"])
        self.play(P["tlab_1"].animate.set_color(WHITE), run_time=w[3])     # reference tick for the next sentences
        chk2("s05_01 axis", ("tick labels", P["tlabs"]), [("axis line", P["axis_line"]), ("ticks", P["ticks"]),
                                                          ("axis title", P["ax_title"])])
        chk2("s05_01 axis title", ("axis title", P["ax_title"]), [("axis line", P["axis_line"]), ("computed pill", P["tag"]),
                                                                  ("source tag", self.src_eq)])
        chk2("s05_01 row label t", ("row label t", P["lab_t"]), [("t dots", P["dots_t"]), ("row label s", P["lab_s"])])
        chk2("s05_01 row label s", ("row label s", P["lab_s"]), [("t dots", P["dots_t"]), ("s dots", P["dots_s"])])
        self.check_safe("s05_01")

    # -------------------------------------------------------------- s05_02
    def s02(self, D):
        P = self.plot
        if P is None:
            self.pending("s05_02", "D/s_space.csv")
            return
        self.cue("s05_02")
        r1 = MathTex(r"s \triangleq \frac{g(t)-g(t_n)}{g(t_f)-g(t_n)}", font_size=44, color=TXT)
        r2 = MathTex(r"t \triangleq g^{-1}\!\left(s\,g(t_f)+(1-s)\,g(t_n)\right)", font_size=44, color=TXT)
        gdef = MathTex(r"g(x)=\frac{1}{x}", font_size=44, color=TXT)
        ex = MathTex(r"t=\frac{1}{\,s/t_f+(1-s)/t_n\,}", font_size=44, color=TXT)
        left_x = SAFE_LEFT + 0.1
        r1.move_to([left_x + r1.width / 2, 3.0, 0])
        r2.move_to([left_x + r2.width / 2, 1.95, 0])
        right_x = 0.6
        gdef.move_to([right_x + gdef.width / 2, 3.1, 0])
        ex.move_to([right_x + ex.width / 2, 2.05, 0])
        dy = -2.55 - P["grp"].get_bottom()[1]                              # the plot slides down, bottom to y = -2.55
        note_y = 1.25                                                      # notes sit 0.4+ under the equations
        paper_tag = inline_tag("Paper")
        left_at(paper_tag, r1.get_right()[0] + 0.35, 3.0)                  # beside Eq. 11 itself, not next to the DONeRF note
        donerf = left_at(en("g = log: DONeRF spacing", FS_SMALL, DIM), left_x, note_y)
        gloss = left_at(en("1/t (disparity) is linear in s", FS_SMALL, DIM), right_x, note_y)
        comp_tag = inline_tag("Computed", "expansion not in paper")
        left_at(comp_tag, right_x, note_y - 0.55)
        self.eq_all = VGroup(r1, r2, gdef, ex, paper_tag, donerf, gloss, comp_tag)
        # the expansion, its gloss and its Computed tag arrive together and stay fully visible > 3 s
        w = self.fit("s05_02", 0.35, 0.6, 0.6, 0.25, 0.4, 0.7, 1.2, 1.4)
        self.play(P["grp"].animate.shift(UP * dy), run_time=w[0])
        self.play(Write(r1), run_time=w[1])
        dwell_on(self, r1)
        self.play(Write(r2), run_time=w[2])
        dwell_on(self, r2)
        self.play(FadeIn(paper_tag), FadeIn(donerf), run_time=w[3])
        dwell_on(self, donerf)
        self.play(Write(gdef), run_time=w[4])
        dwell_on(self, gdef)
        self.play(Write(ex), FadeIn(gloss), FadeIn(comp_tag), run_time=w[5])
        dwell_on(self, ex)
        dwell_on(self, gloss)
        self.tlog("s05_02 expansion + gloss + Computed tag fully visible")
        chk2("s05_02 eq", ("r1", r1), [("r2", r2), ("g def", gdef), ("ex", ex)])
        chk2("s05_02 eq", ("r2", r2), [("g def", gdef), ("ex", ex), ("paper pill", paper_tag), ("DONeRF note", donerf),
                                       ("gloss", gloss)])
        chk2("s05_02 eq", ("g def", gdef), [("ex", ex)])
        chk2("s05_02 gloss", ("gloss", gloss), [("ex", ex), ("computed pill", comp_tag), ("DONeRF note", donerf),
                                                ("row label t", P["lab_t"]), ("t dots", P["dots_t"])])
        chk2("s05_02 computed pill", ("computed pill", comp_tag), [("ex", ex), ("t dots", P["dots_t"]),
                                                                   ("row label t", P["lab_t"])])
        chk2("s05_02 notes", ("paper pill", paper_tag), [("Eq. 11 row 1", r1), ("Eq. 11 row 2", r2), ("g def", gdef),
                                                          ("DONeRF note", donerf), ("row label t", P["lab_t"])])
        chk2("s05_02 notes", ("DONeRF note", donerf), [("row label t", P["lab_t"]), ("t dots", P["dots_t"])])
        chk2("s05_02 plot", ("source tag", self.src_eq), [("computed pill (plot)", P["tag"])])
        self.play(ex.animate.set_color(WHITE), run_time=w[6])
        self.play(gloss.animate.set_color(WHITE), run_time=w[7])
        self.check_safe("s05_02")

    # -------------------------------------------------------------- s05_03
    def s03(self, D):
        P = self.plot
        if P is None:
            self.pending("s05_03", "D/s_space.csv")
            return
        self.cue("s05_03")
        tn, tf, n = P["tn"], P["tf"], P["n"]
        card_txt = en_markup("paper does not give t<sub>n</sub>, t<sub>f</sub> (Eq. 11)", FS_BODY, TXT)
        card_fr = SurroundingRectangle(card_txt, buff=0.2, corner_radius=0.1).set_stroke(GREY_B, 2)
        ptag = inline_tag("Paper")
        card = VGroup(card_fr, card_txt)
        left_at(card, SAFE_LEFT + 0.05, 2.6)
        left_at(ptag, card.get_right()[0] + 0.3, 2.6)
        frac_s, frac_t = D["frac_t_le_1"], D["frac_t_le_1_tlinear"]
        n_s = len(P["near_s"])
        pct_s, pct_t = f"{frac_s * 100:.0f}%", f"{frac_t * 100:.0f}%"
        txt_s = left_at(tx(f"{pct_s} within t ≤ 1 · {n_s} of {n}", FS_LABEL, WHITE), P["px"](25.0) + 0.8, P["Y_S"])
        txt_t = left_at(tx(f"{pct_t} within t ≤ 1", FS_LABEL, WHITE), P["px"](1.0) + 0.25, P["Y_T"])
        shift_y = P["lab_t"].get_center()[1] - (P["Y_T"] + 0.52)           # where s02 left the plot
        for m in (txt_s, txt_t, P["line1"]):
            m.shift(UP * shift_y)
        lx = P["line1"].get_center()[0]
        ly0, ly1 = P["line1"].get_bottom()[1], P["line1"].get_top()[1]
        line_text_hits("s05_03", lx, ly0, ly1, [("lab_t", P["lab_t"]), ("lab_s", P["lab_s"]), ("txt_s", txt_s),
                                                  ("txt_t", txt_t), ("card", card), ("tlabs", P["tlabs"]),
                                                  ("ax_title", P["ax_title"])])
        ul = Underline(VGroup(*P["near_s"]), color=WHITE, buff=0.14, stroke_width=3)
        self.num("share of samples even in s with t <= 1", "D/s_space.csv: t (count t<=1 / n); = judgement D.frac_t_le_1",
                 frac_s, pct_s)
        self.num("share of samples even in t with t <= 1", "D/s_space.csv: t (mode t_linear); = judgement D.frac_t_le_1_tlinear",
                 frac_t, pct_t)
        self.num("count s-samples with t <= 1", "D/s_space.csv: t (s_linear_disparity)", n_s, f"{n_s} of {n}")
        self.num("samples per row", "D/s_space_summary.json: n", n, str(n))
        self.num("t_n, t_f", "D/s_space_summary.json: t_n, t_f", f"{tn!r}, {tf!r}", f"{tn:g}, {tf:,.0f}")
        # "0% within t <= 1" must stay >= 2.5 s: everything is in by ~5.4 s of an ~8.9 s sentence (fill 0.7)
        w = self.fit("s05_03", 0.4, 1.0, 0.8, 1.4, 0.8, 0.8, 0.8, fill=0.7)
        self.off_all([self.eq_all])
        self.play(FadeOut(self.eq_all), run_time=w[0])
        self.play(FadeIn(card), FadeIn(ptag), run_time=w[1])
        dwell_on(self, card_txt, "paper-does-not-give card", card=True)
        self.play(Create(P["line1"]), P["tlab_1"].animate.set_color(WHITE), run_time=w[2])
        self.play(LaggedStart(*[d.animate.set_color(WHITE) for d in P["near_s"]], lag_ratio=0.04), run_time=w[3])
        self.play(FadeIn(txt_s), run_time=w[4])
        dwell_on(self, txt_s)
        self.play(FadeIn(txt_t), run_time=w[5])
        dwell_on(self, txt_t)
        self.play(Create(ul), run_time=w[6])
        chk2("s05_03 card", ("card", card), [("paper pill", ptag), ("row label t", P["lab_t"])])
        chk2("s05_03 txt_s", ("txt_s (80%)", txt_s), [("s dots", P["dots_s"]), ("t dots", P["dots_t"]), ("line t=1", P["line1"]),
                                                      ("row label s", P["lab_s"]), ("tick labels", P["tlabs"])])
        chk2("s05_03 txt_t", ("txt_t (0%)", txt_t), [("t dots", P["dots_t"]), ("s dots", P["dots_s"]), ("line t=1", P["line1"]),
                                                     ("row label t", P["lab_t"]), ("txt_s (80%)", txt_s)])
        chk2("s05_03 underline", ("underline", ul), [("line t=1", P["line1"]), ("row label s", P["lab_s"]),
                                                     ("axis line", P["axis_line"]), ("tick labels", P["tlabs"])])
        chk2("s05_03 line t=1", ("line t=1", P["line1"]), [("txt_s (80%)", txt_s), ("txt_t (0%)", txt_t), ("tick labels", P["tlabs"]),
                                                          ("s dots", P["dots_s"])])
        self.check_safe("s05_03")

    # -------------------------------------------------------------- s05_04
    def panel(self, k, D):
        """One thumbnail: plan view (box / contracted ball) + the samples on one ray."""
        col = VAR[k]
        W, H = 3.7, 2.95
        frame = RoundedRectangle(width=W, height=H, corner_radius=0.12).set_stroke(col, 2.5)
        cy, R = 0.5, 0.8                                    # plan-view centre (local) and its half size
        c0 = np.array([0.0, cy, 0.0])
        items = VGroup()
        if k == "c":
            outer = Circle(radius=R).set_stroke(col, 2.5).move_to(c0)
            inner = DashedVMobject(Circle(radius=R / 2, color=DIM, stroke_width=2), num_dashes=24).move_to(c0)
            items.add(outer, inner)
            scale = lambda r: R * contract(r) / 2           # noqa: E731
        else:
            half = BOX_A if k == "a" else BOX_B
            items.add(Square(2 * R).set_stroke(col, 2.5).move_to(c0))
            scale = lambda r, half=half: R * r / half       # noqa: E731
        items.add(Dot(c0, radius=0.05, color=WHITE))
        for r, ang in NEAR_OBJS + FAR_OBJS:
            rr = scale(r)
            if rr > R * 0.999:                               # outside the box: not represented
                continue
            a = math.radians(ang)
            items.add(Dot(c0 + rr * np.array([math.cos(a), math.sin(a), 0]), radius=0.06,
                          color=TXT if r <= 1 else T_COL))
        n = int(D["meta"]["n_samples"])
        ticks = VGroup()
        sx0, sx1, sy = -W / 2 + 0.3, W / 2 - 0.3, -1.0
        t_exit = BOX_A if k == "a" else BOX_B
        tn = D["sum"]["t_n"]
        sl = D["ss"]["s_linear_disparity"]
        for i in range(n):
            s = (i + 0.5) / n
            if k == "c":
                t = sl[i][2]
                u = contract(t) / 2
            else:
                t = tn + s * (t_exit - tn)
                u = t / t_exit
            x = sx0 + u * (sx1 - sx0)
            ticks.add(Line([x, sy - 0.09, 0], [x, sy + 0.09, 0], stroke_width=2, color=WHITE if t <= 1.0 else SAMPLE_C))
        base = Line([sx0, sy, 0], [sx1, sy, 0], color=DIM, stroke_width=1.5)
        g = VGroup(frame, items, base, ticks)
        cap = {"a": ["(a) small box"], "b": ["(b) huge box"], "c": ["(c) contraction +", "disparity spacing"]}[k]
        caption = VGroup(*[en(s_, FS_LABEL, col) for s_ in cap]).arrange(DOWN, buff=0.05)
        caption.next_to(frame, DOWN, buff=0.16)
        return VGroup(g, caption)

    def s04(self, D):
        if D["meta"] is None or D["ss"] is None or D["sum"] is None:
            self.pending("s05_04", "A/meta.json")
            return
        self.cue("s05_04")
        n = int(D["meta"]["n_samples"])
        if int(D["sum"]["n"]) != n:
            print(f"MISMATCH n samples: A/meta.json {n} vs D/s_space_summary.json {D['sum']['n']}")
        self.num("samples per ray", "A/meta.json: n_samples (= judgement A.n_samples)", n, str(n))
        head = en(f"Experiment A · same field · same {n} samples per ray", FS_BODY, WHITE, weight=BOLD)
        head.move_to([0, 2.85, 0])
        legend = en("red ticks = the samples on one ray · white = within distance 1", FS_SMALL, DIM).move_to([0, 2.3, 0])
        panels = VGroup(*[self.panel(k, D) for k in "abc"]).arrange(RIGHT, buff=0.35, aligned_edge=UP)
        panels.move_to([0, 0.05, 0])
        note_t = en("ep01 hash grid — our choice, not the paper's", FS_LABEL, TXT)
        note = VGroup(SurroundingRectangle(note_t, buff=0.16, corner_radius=0.1).set_stroke(GREY_B, 2), note_t)
        note.move_to([0, -2.45, 0])
        tag = kind_tag("Illustration")
        self.leg = left_at(legend_row(), SAFE_LEFT, 3.35)
        # the 12-word legend sentence needs 4 s: everything is in by ~3.6 s of an ~8.5 s sentence (fill 0.5)
        w = self.fit("s05_04", 0.3, 0.6, 0.8, 0.8, 0.5, 0.5, fill=0.5)
        self.clear(w[0])
        self.play(FadeIn(head), FadeIn(tag), FadeIn(note), FadeIn(panels[0]), run_time=w[1])
        dwell_on(self, head)
        dwell_on(self, note_t, "hash-grid note")
        dwell_on(self, panels[0], "panel (a)")
        self.play(FadeIn(panels[1]), run_time=w[2])
        dwell_on(self, panels[1], "panel (b)")
        self.play(FadeIn(panels[2]), run_time=w[3])
        dwell_on(self, panels[2], "panel (c)")
        self.play(FadeIn(legend), run_time=w[4])
        dwell_on(self, legend)
        # the fixed (a)(b)(c) legend row appears now and stays until the end of the segment; the panels leave with
        # the next sentence's first play, so the frame is never empty
        self.play(FadeIn(self.leg), run_time=w[5])
        dwell_on(self, self.leg, "fixed (a)(b)(c) legend row")
        for k, pn in zip("abc", panels):
            chk2(f"s05_04 caption ({k})", ("caption", pn[1]), [("frame", pn[0][0])])
        chk2("s05_04 head", ("head", head), [("legend", legend), ("fixed legend row", self.leg), ("kind tag", tag)])
        chk2("s05_04 legend", ("legend", legend), [("panels", panels), ("fixed legend row", self.leg)])
        chk2("s05_04 note", ("hash-grid note", note), [("panels", panels)])
        chk2("s05_04 kind tag", ("kind tag", tag), [("fixed legend row", self.leg), ("panels", panels)])
        self.check_safe("s05_04")

    # -------------------------------------------------------------- s05_05
    def build_psnr_chart(self, D):
        y0, sc = -1.75, 0.115
        xa = -5.55
        axis = VGroup(Line([xa, y0, 0], [xa, y0 + 25 * sc, 0], color=DIM, stroke_width=2),
                      Line([xa, y0, 0], [0.1, y0, 0], color=DIM, stroke_width=2))
        for v in range(0, 26, 5):
            axis.add(Line([xa - 0.07, y0 + v * sc, 0], [xa, y0 + v * sc, 0], color=DIM, stroke_width=2))
            axis.add(en(str(v), FS_SMALL, DIM).move_to([xa - 0.33, y0 + v * sc, 0]))
        bars, errs, vals, lets, gnames = VGroup(), VGroup(), VGroup(), VGroup(), VGroup()
        pos = {}
        for col, gc, nm in (("psnr_fg", -4.2, "foreground"), ("psnr_bg", -1.1, "background")):
            for i, v in enumerate("abc"):
                x = gc + (i - 1) * 0.84
                xs = seed_vals(D, v, col)
                m, sd = mean(xs), std1(xs)
                if m + sd > 25:
                    print(f"MISMATCH PSNR axis: {col} ({v}) mean+SD {m + sd:.2f} exceeds the 25 dB axis")
                bars.add(bar_rect(x, y0, 0.56, m * sc, VAR[v]))
                errs.add(err_bar(x, y0 + (m - sd) * sc, y0 + (m + sd) * sc))
                vals.add(en(f"{m:.2f}", FS_SMALL, TXT).move_to([x, y0 + (m + sd) * sc + 0.27, 0]))
                lets.add(en(v, FS_SMALL, VAR[v]).move_to([x, y0 - 0.27, 0]))
                pos[(col, v)] = (x, m, sd)
                self.num(f"{nm} PSNR ({v}) mean of {len(SEEDS)} seeds", f"A/final.csv: {col} (variant={v}, mean of seeds)", m, f"{m:.2f}")
            gnames.add(en(nm, FS_LABEL, TXT).move_to([gc, y0 - 0.66, 0]))
        marks = VGroup()
        top = y0 + 25 * sc
        for col, key, shown_name in (("psnr_fg", "fg_gain", "fg"), ("psnr_bg", "bg_gain", "bg")):
            xa_, _, _ = pos[(col, "a")]
            xc, mc, sdc = pos[(col, "c")]
            best = mean(max(D["final"][("a", s)][col], D["final"][("b", s)][col]) for s in SEEDS)
            gain = mean(D[key])
            yb, yc = y0 + best * sc, y0 + mc * sc
            dl = DashedLine([xa_ - 0.28, yb, 0], [xc + 0.28 + 0.3, yb, 0], color=WHITE, stroke_width=2, dash_length=0.08)
            gcx = mean([pos[(col, v)][0] for v in "abc"])
            lab = en(f"{sg(gain)} dB", FS_SMALL, WHITE, weight=BOLD).move_to([gcx, top + 1.3, 0])
            lo, hi = min(D[key]), max(D[key])
            r1 = en(f"{sg(lo)} to {sg(hi)} dB", FS_SMALL, DIM).move_to([gcx, top + 0.93, 0])     # range over the seeds, from the data
            r2 = en("across seeds", FS_SMALL, DIM).move_to([gcx, top + 0.56, 0])
            parts = [dl]
            if yc - yb > 0.25:
                parts.append(Arrow([xc + 0.28 + 0.2, yb, 0], [xc + 0.28 + 0.2, yc, 0], buff=0, color=WHITE,
                                   stroke_width=3, max_tip_length_to_length_ratio=0.2, max_stroke_width_to_length_ratio=20))
            parts += [lab, r1, r2]
            marks.add(VGroup(*parts))
            self.num(f"{shown_name} gain of (c) over best box, mean of {len(SEEDS)} seeds",
                     f"A/final.csv: {col} (c minus max(a,b) per seed, mean) = judgement A.{'bg_gain_db_mean' if shown_name == 'bg' else 'fg_delta_db_mean'}",
                     gain, f"{sg(gain)}")
            self.num(f"{shown_name} per-seed gain range", f"A/final.csv: {col} (min / max over seeds of c minus max(a,b))",
                     f"{lo!r}, {hi!r}", f"{sg(lo)} to {sg(hi)}")
        # below the bar chart (one line, above the subtitle zone)
        note = left_at(en(f"dashed line: best box, per seed · error bars: sample SD over {len(SEEDS)} seeds", FS_SMALL, DIM),
                       SAFE_LEFT, y0 - 1.1)
        return dict(axis=axis, bars=bars, errs=errs, vals=vals, lets=lets, gnames=gnames, marks=marks, note=note)

    def s05(self, D):
        if D["final"] is None or D["meta"] is None:
            self.pending("s05_05", "A/final.csv")
            self.chart = None
            return
        self.cue("s05_05")
        C = self.chart = self.build_psnr_chart(D)
        title = left_at(en("Experiment A · PSNR (dB): a pixel-accuracy score, higher is better", FS_LABEL, TXT), SAFE_LEFT, 2.85)
        tag = kind_tag("Our experiment", f"{len(SEEDS)} seeds")
        views = D["meta"]["recon_views"]
        picks = [views[0], views[2]]
        print(f"[seg5] recon views: inward {picks[0]}, outward {picks[1]} (A/meta.json recon_views {views}; "
              f"exp/README: 2 inward then 2 outward)")
        cols = ["a", "b", "c", "gt"]
        IM, GAP = 1.26, 0.09
        x0 = 1.05
        imgs, heads, caps = Group(), VGroup(), VGroup()
        row_y = [1.4, -0.4]
        for ri, vid in enumerate(picks):
            for ci, nm in enumerate(cols):
                m = image_mob(f"A/recon/{nm}_view{vid}.png", height=IM)
                m.move_to([x0 + IM / 2 + ci * (IM + GAP), row_y[ri], 0])
                imgs.add(m)
                if ri == 0:
                    heads.add(en(nm.upper() if nm == "gt" else f"({nm})", FS_SMALL, WHITE if nm == "gt" else VAR[nm])
                              .move_to([x0 + IM / 2 + ci * (IM + GAP), row_y[0] + IM / 2 + 0.27, 0]))
            caps.add(left_at(en(("inward" if ri == 0 else "outward") + f" view {vid}", FS_SMALL, DIM), x0,
                             row_y[ri] - IM / 2 - 0.27))
        itag = inline_tag("Our experiment", "seed 0")
        left_at(itag, x0, row_y[1] - IM / 2 - 0.75)
        gt_note = en("GT = ground truth", FS_SMALL, DIM)
        left_at(gt_note, x0 + 4 * (IM + GAP) - gt_note.width - GAP, row_y[1] - IM / 2 - 0.27)
        self.recon_group = [imgs, heads, caps, itag, gt_note]               # leave at the start of s05_06
        # per-seed verdict: one short two-line card (the per-seed numbers are the ranges above the PSNR bars); it swaps in at
        # the START of s05_06 (after the reconstructions have faded out), not here.  S7 round 2: the 30-word table was readable
        # for only ~2.7 s, so it became a 7-word card.
        px0 = 1.25
        allpos = all(g > 0 for g in D["bg_gain"] + D["fg_gain"])
        if not allpos:
            print(f"MISMATCH per-seed gains are not all positive: bg {D['bg_gain']} fg {D['fg_gain']}")
        if allpos:
            vl1, vl2 = f"both gains positive", f"in all {len(SEEDS)} seeds"
        else:
            vl1, vl2 = "the sign of the gain", "differs between seeds"
        verdict = VGroup(en(vl1, FS_BODY, WHITE, weight=BOLD), en(vl2, FS_BODY, WHITE, weight=BOLD)).arrange(DOWN, buff=0.12,
                                                                                                         aligned_edge=LEFT)
        left_at(verdict, px0, 1.0)
        for i, s_ in enumerate(SEEDS):
            self.num(f"background gain, seed {s_} (not on screen)", "A/final.csv: psnr_bg (c minus max(a,b), this seed) = judgement A.bg_gain_db_per_seed",
                     D["bg_gain"][i], sg(D["bg_gain"][i]))
            self.num(f"foreground gain, seed {s_} (not on screen)", "A/final.csv: psnr_fg (c minus max(a,b), this seed) = judgement A.fg_delta_db_per_seed",
                     D["fg_gain"][i], sg(D["fg_gain"][i]))
        # S7 round 3: the card's own "Our experiment / per seed" pill is gone (4 words); the "Our experiment · 3 seeds" tag from
        # s05_05 is still top right while this card is on, so the source stays labelled
        self.tbl = VGroup(verdict)
        self.verdict = verdict
        # fill 0.9 of ~12.2 s: the marks (the last to arrive) are in by ~8 s and stay > 4 s
        # order: bars, value labels, then the gains (narration says "five point eight four" ~5 s in), then the reconstructions
        # S7 round 2: bars start 0.7 s earlier (main element in by ~1.4 s); the gain labels keep their old arrival (~5.8 s)
        d = [0.3, 0.4, 1.4, 0.6, 1.42, 1.69, 2.12]
        w = self.fit("s05_05", *d, self.span("s05_05") * 0.9 - sum(d), fill=0.9)      # weights sum to 0.9 x span: run times = seconds
        self.clear(w[0], keep=self.keep_leg())
        self.play(FadeIn(title), FadeIn(tag), FadeIn(C["axis"]), run_time=w[1])
        dwell_on(self, title)
        dwell_on(self, C["axis"], "PSNR axis labels")
        self.play(*[GrowFromEdge(b, DOWN) for b in C["bars"]], run_time=w[2])
        self.play(FadeIn(C["errs"]), FadeIn(C["vals"]), FadeIn(C["lets"]), FadeIn(C["gnames"]), run_time=w[3])
        dwell_on(self, C["vals"], "PSNR value labels")
        dwell_on(self, C["lets"], "variant letters")
        dwell_on(self, C["gnames"], "group names")
        self.wait(w[4])
        # both gains (and the note on the dashed line / error bars) arrive together, so +0.23 is shown exactly as long as +5.84
        self.play(FadeIn(C["marks"][1]), FadeIn(C["marks"][0]), FadeIn(C["note"]), run_time=w[5])
        dwell_on(self, C["marks"][1], "gain label (background)")
        dwell_on(self, C["marks"][0], "gain label (foreground)")
        dwell_on(self, C["note"], "dashed line / error bar note")
        self.tlog("s05_05 +5.84 and +0.23 gain labels fully visible")
        self.play(FadeIn(imgs), FadeIn(heads), FadeIn(caps), FadeIn(itag), FadeIn(gt_note), run_time=w[6])
        dwell_on(self, heads, "recon column heads")
        dwell_on(self, caps, "recon captions")
        dwell_on(self, gt_note)
        self.wait(w[7])
        # ---- layout checks (final positions)
        vals, bars, errs = C["vals"], C["bars"], C["errs"]
        for i in range(len(vals)):
            chk2(f"s05_05 value label {i}", (f"val{i}", vals[i]), [(f"bar{i}", bars[i]), (f"err bar{i}", errs[i])])
        chk("s05_05 value labels", [(f"val{i}", m) for i, m in enumerate(vals)])
        chk2("s05_05 axis", ("y axis + ticks", C["axis"]), [(f"val{i}", m) for i, m in enumerate(vals)] +
             [(f"let{i}", m) for i, m in enumerate(C["lets"])])
        for i in range(len(C["lets"])):
            chk2(f"s05_05 letter {i}", (f"let{i}", C["lets"][i]), [(f"bar{i}", bars[i])])
        for gi, gn in enumerate(C["gnames"]):
            chk2(f"s05_05 group name {gi}", (f"gname{gi}", gn), [(f"let{3 * gi + j}", C["lets"][3 * gi + j]) for j in range(3)])
        chk2("s05_05 note", ("dashed/error note", C["note"]), [("group names", C["gnames"]), ("letters", C["lets"]), ("axis", C["axis"])])
        for gi, mk in enumerate(C["marks"]):
            parts = list(mk)
            lab, r1, r2 = parts[-3:]
            nm = "fg" if gi == 0 else "bg"
            chk2(f"s05_05 gain labels {nm}", (f"gain {nm}", lab), [("range", r1), ("across seeds", r2), ("title", title)])
            chk2(f"s05_05 gain labels {nm}", (f"range {nm}", r1), [("across seeds", r2)])
            chk2(f"s05_05 dashed line {nm}", (f"dashed line {nm}", parts[0]), [(f"val{3 * gi + j}", vals[3 * gi + j]) for j in range(3)])
            if len(parts) == 5:
                chk2(f"s05_05 arrow {nm}", (f"arrow {nm}", parts[1]), [(f"val{3 * gi + j}", vals[3 * gi + j]) for j in range(3)] +
                     [("range", r1), ("across seeds", r2)])
            chk2(f"s05_05 gain vs value labels {nm}", (f"across seeds {nm}", r2), [(f"val{3 * gi + j}", vals[3 * gi + j]) for j in range(3)])
        chk2("s05_05 kind tag", ("kind tag", tag), [("title", title), ("recon heads", heads)])
        chk2("s05_05 recon heads", ("recon heads", heads), [("images", imgs), ("title", title)])
        chk2("s05_05 recon captions", ("recon captions", caps), [("images", imgs), ("recon heads", heads), ("GT note", gt_note),
                                                                ("seed-0 pill", itag)])
        chk2("s05_05 GT note", ("GT note", gt_note), [("images", imgs), ("seed-0 pill", itag)])
        self.check_safe("s05_05")

    # -------------------------------------------------------------- s05_06
    def build_cap_chart(self, D):
        y0 = -1.75
        dec = 0.72                                          # units per decade; axis from 10^2 to 10^7.5
        xa = -5.55
        axis = VGroup(Line([xa, y0, 0], [xa, y0 + 5.5 * dec, 0], color=DIM, stroke_width=2),
                      Line([xa, y0, 0], [6.3, y0, 0], color=DIM, stroke_width=2))
        for p, nm in zip(range(2, 8), ("100", "1K", "10K", "100K", "1M", "10M")):
            y = y0 + (p - 2) * dec
            axis.add(Line([xa - 0.07, y, 0], [xa, y, 0], color=DIM, stroke_width=2))
            axis.add(en(nm, FS_SMALL, DIM).move_to([xa - 0.45, y, 0]))
        bw, gp = 0.66, 0.2
        gcs = {"near": -4.0, "mid": 0.4, "far": 3.9}        # first group starts 0.4 right of the axis (value labels need room)
        bars, vals, lets, shares, gnames = VGroup(), VGroup(), VGroup(), VGroup(), VGroup()
        items = []                                          # (reg, variant, value label, bar or None) for the checks
        top, shown = {}, {}
        for reg, gc in gcs.items():
            for i, v in enumerate("abc"):
                x = gc + (i - 1) * (bw + gp)
                cells = region_mean(D, v, reg, "cells")
                share = region_mean(D, v, reg, "share")
                if cells > 10 ** 7.5:
                    print(f"MISMATCH cells axis: {reg} ({v}) {cells:.0f} exceeds 10^7.5")
                h = max(0.0, (math.log10(cells) - 2) * dec) if cells >= 100 else 0.0
                bar = None
                if h > 0:
                    bar = bar_rect(x, y0, bw, h, VAR[v])
                    bars.add(bar)
                if cells >= 1e6:
                    s_ = f"{cells / 1e6:.1f}M"
                elif cells >= 1e3:
                    s_ = f"{cells / 1e3:.1f}K"
                else:
                    s_ = f"{cells:.0f}"
                shown[(reg, v)] = (cells, s_)
                vl = en(s_, FS_SMALL, TXT).move_to([x, y0 + h + 0.25, 0])
                vals.add(vl)
                items.append((reg, v, vl, bar))
                lets.add(en(v, FS_SMALL, VAR[v]).move_to([x, y0 - 0.27, 0]))
                shares.add(en(f"{share * 100:.0f}%", FS_SMALL, TXT).move_to([x, y0 - 0.62, 0]))
                top[(reg, v)] = (x, h)
                self.num(f"cells_finest {reg} ({v}), mean of {len(SEEDS)} seeds", f"A/capacity.csv: cells_finest (region={reg}, variant={v})",
                         cells, s_)
                self.num(f"weight_share {reg} ({v}), mean of {len(SEEDS)} seeds", f"A/capacity.csv: weight_share (region={reg}, variant={v})",
                         share, f"{share * 100:.0f}%")
            gnames.add(en(reg, FS_LABEL, TXT).move_to([gc, y0 - 1.0, 0]))
        rowname = left_at(VGroup(en("weight", FS_SMALL, DIM), en("share", FS_SMALL, DIM)).arrange(DOWN, buff=0.04, aligned_edge=LEFT),
                          SAFE_LEFT, y0 - 0.62)         # row start, left of the y axis
        xb, hb = top[("near", "b")]
        xc, hc = top[("near", "c")]
        dl = DashedLine([xb - bw / 2, y0 + hb, 0], [xc + bw / 2 + 0.3, y0 + hb, 0], color=WHITE, stroke_width=2, dash_length=0.08)
        ax_ = xc + bw / 2 + 0.22
        ar = Arrow([ax_, y0 + hb, 0], [ax_, y0 + hc, 0], buff=0, color=WHITE, stroke_width=3,
                   max_tip_length_to_length_ratio=0.12, max_stroke_width_to_length_ratio=20)
        ratio = D["cells_ratio"]

        def callout(cap, big):
            """Same style for both near-region call-outs: small bold white caption, bold white number, white underline."""
            c1 = en(cap, FS_SMALL, WHITE, weight=BOLD)
            c2 = en(big, FS_LABEL, WHITE, weight=BOLD)
            g = VGroup(c1, c2).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
            ul = Underline(c2, color=WHITE, buff=0.05, stroke_width=2.5)
            return VGroup(g, ul)

        mk = callout("(c) vs (b)", f"×{ratio:.0f}")
        mk.move_to([ax_ + 0.14 + mk.width / 2, y0 + (hb + hc) / 2, 0])
        self.num("finest-level cells, (c) / (b), near region", "A/capacity.csv: cells_finest (region=near; mean over seeds c / mean over seeds b) = judgement A.cells_finest_near_ratio",
                 ratio, f"×{ratio:.0f}")
        most = max("abc", key=lambda v: shown[("near", v)][0])
        xm, hm = top[("near", most)]
        mark2 = VGroup()
        if most != "c":
            mark2 = callout(f"({most}) has the most", f"{shown[('near', most)][1]} cells")
            left_at(mark2, xm + bw / 2 + 0.55, y0 + hm + 0.4)
            self.num("variant with the most near-region cells", "A/capacity.csv: cells_finest (region=near, argmax of seed mean)",
                     most, f"({most}) {shown[('near', most)][1]}")
        return dict(axis=axis, bars=bars, vals=vals, lets=lets, shares=shares, gnames=gnames, rowname=rowname,
                    marker=VGroup(dl, ar, mk), mark2=mark2, items=items, dl=dl, ar=ar, mk=mk, y0=y0)

    def s06(self, D):
        if D["final"] is None or D["cap"] is None:
            self.pending("s05_06", "A/capacity.csv")
            return
        self.cue("s05_06")
        K = self.cap_chart = self.build_cap_chart(D)
        ctitle = left_at(en(f"Experiment A · finest-level cells used · mean of {len(SEEDS)} seeds · log scale", FS_LABEL, TXT),
                         SAFE_LEFT, 2.9)
        ctag = kind_tag("Our experiment")
        # timeline (seconds from the s05_06 cue; S7 round 2): reconstructions out 0.35, verdict card in 0.4 (full at
        # 0.75, "agreed" is spoken ~2.5 s in), card stays 2.85 s (7 words), then the cells chart; the (c) vs (b) call-out is
        # full at 5.9 s (the narration says "342" ~5.5 s in) and stays > 3.5 s
        d = [0.35, 0.4, 2.85, 0.3, 0.45, 0.6, 0.45, 0.5]
        assert self.span("s05_06") - 0.4 - sum(d) > 0, "s05_06 last weight must be positive"
        w = self.fit("s05_06", *d, self.span("s05_06") - 0.4 - sum(d), fill=1 - 0.4 / self.span("s05_06"))   # run times = seconds
        self.off_all(self.recon_group)
        self.play(*[FadeOut(m) for m in self.recon_group], run_time=w[0])
        self.play(FadeIn(self.tbl), run_time=w[1])
        verdict = self.verdict
        dwell_on(self, verdict, "per-seed verdict card", words=7)
        ch = getattr(self, "chart", None)
        if ch is not None:
            chk2("s05_06 verdict vs chart", ("table", self.tbl), [("PSNR axis", ch["axis"]), ("PSNR bars", ch["bars"]),
                                                                  ("PSNR note", ch["note"]), ("gain labels", ch["marks"])])
        self.wait(w[2])
        self.tlog("s05_06 per-seed verdict card leaves")
        self.clear(w[3], keep=self.keep_leg())
        self.play(FadeIn(ctitle), FadeIn(ctag), FadeIn(K["axis"]), run_time=w[4])
        dwell_on(self, ctitle)
        dwell_on(self, K["axis"], "cells axis labels")
        self.play(*[GrowFromEdge(b, DOWN) for b in K["bars"]], FadeIn(K["lets"]), run_time=w[5])
        dwell_on(self, K["lets"], "variant letters")
        self.play(FadeIn(K["vals"]), FadeIn(K["gnames"]), FadeIn(K["rowname"]), FadeIn(K["shares"]), run_time=w[6])
        dwell_on(self, K["vals"], "cell-count labels")
        dwell_on(self, K["gnames"], "region names")
        dwell_on(self, K["rowname"])
        dwell_on(self, K["shares"], "weight-share labels")
        self.play(FadeIn(K["marker"]), FadeIn(K["mark2"]), run_time=w[7])
        dwell_on(self, K["mk"], "(c) vs (b) call-out")
        if len(K["mark2"]):
            dwell_on(self, K["mark2"], "most-cells call-out")
        self.tlog("s05_06 (c) vs (b) x342 and (a) has the most call-outs fully visible")
        self.wait(w[8])
        # ---- layout checks (final positions)
        for reg, v, vl, bar in K["items"]:
            if bar is not None:
                chk2(f"s05_06 label {reg} ({v})", (f"label {reg}({v})", vl), [(f"bar {reg}({v})", bar)])
        chk("s05_06 cell labels", [(f"{reg}({v})", vl) for reg, v, vl, _ in K["items"]])
        chk2("s05_06 y axis", ("y axis + tick labels", K["axis"]), [(f"label {reg}({v})", vl) for reg, v, vl, _ in K["items"]] +
             [(f"letter {i}", m) for i, m in enumerate(K["lets"])])
        for i, (reg, v, vl, bar) in enumerate(K["items"]):
            if bar is not None:
                chk2(f"s05_06 letter {reg} ({v})", (f"letter {reg}({v})", K["lets"][i]), [(f"bar {reg}({v})", bar)])
            chk2(f"s05_06 share {reg} ({v})", (f"share {reg}({v})", K["shares"][i]), [(f"letter {reg}({v})", K["lets"][i])])
        for gi, gn in enumerate(K["gnames"]):
            chk2(f"s05_06 region name {gi}", (f"region {gi}", gn), [(f"share {3 * gi + j}", K["shares"][3 * gi + j]) for j in range(3)])
        chk2("s05_06 row name", ("'weight share'", K["rowname"]), [(f"share {i}", m) for i, m in enumerate(K["shares"])] +
             [(f"letter {i}", m) for i, m in enumerate(K["lets"])] + [("region names", K["gnames"])])
        chk2("s05_06 call-out (c) vs (b)", ("(c) vs (b) call-out", K["mk"]), [("arrow", K["ar"]), ("dashed line", K["dl"]),
                                                                              ("cell labels", K["vals"]), ("bars", K["bars"]),
                                                                              ("axis", K["axis"]), ("title", ctitle)])
        if len(K["mark2"]):
            chk2("s05_06 call-out most", ("most-cells call-out", K["mark2"]), [("(c) vs (b) call-out", K["mk"]),
                                                                               ("cell labels", K["vals"]), ("bars", K["bars"]),
                                                                               ("arrow", K["ar"]), ("dashed line", K["dl"]),
                                                                               ("title", ctitle), ("axis", K["axis"])])
        chk2("s05_06 title", ("title", ctitle), [("kind tag", ctag), ("fixed legend row", self.leg), ("axis", K["axis"]),
                                                 ("cell labels", K["vals"])])
        self.check_safe("s05_06")

    # -------------------------------------------------------------- s05_07
    def s07(self, D):
        if D["final"] is None:
            self.pending("s05_07", "A/final.csv")
            self.call = None
            return
        self.cue("s05_07", lead=0.3)                                        # the 0.35 s pause after s05_06 (its narration is over)
        dm, best = D["depth_mean"], D["depth_best"]
        y0, sc = -1.95, 190.0
        xa = -5.4
        axis = Line([xa, y0, 0], [-0.3, y0, 0], color=DIM, stroke_width=2)
        title0 = left_at(en("Experiment A · foreground depth error", FS_LABEL, TXT), SAFE_LEFT, 2.9)
        title1 = left_at(en(f"median relative error, lower is better, mean of {len(SEEDS)} seeds", FS_SMALL, DIM), SAFE_LEFT, 2.45)
        xs = {best: -4.0, "c": -1.6}
        bars, errs, vals, caps = VGroup(), VGroup(), VGroup(), VGroup()
        sds = {}
        for v, x in xs.items():
            h = dm[v] * sc
            sd = sds[v] = std1(seed_vals(D, v, "fg_depth_rel_med"))
            bars.add(bar_rect(x, y0, 1.3, h, VAR[v]))
            errs.add(err_bar(x, y0 + (dm[v] - sd) * sc, y0 + (dm[v] + sd) * sc, cap=0.12))
            vals.add(en(f"{dm[v]:.4f}", FS_LABEL, TXT).move_to([x, y0 + (dm[v] + sd) * sc + 0.3, 0]))
            caps.add(en(f"({v}) best box" if v == best else f"({v})", FS_LABEL, VAR[v]).move_to([x, y0 - 0.35, 0]))
            self.num(f"foreground depth error ({v}), mean of {len(SEEDS)} seeds", f"A/final.csv: fg_depth_rel_med (variant={v}, mean)", dm[v], f"{dm[v]:.4f}")
            self.num(f"foreground depth error SD ({v}), {len(SEEDS)} seeds", f"A/final.csv: fg_depth_rel_med (variant={v}, sample SD)", sd, f"{sd:.5f}")
        other = "b" if best == "a" else "a"
        vmax = (1.9 - y0) / sc                                              # largest value the bars area can show
        if dm[other] > vmax:
            otxt = f"({other}) {'huge' if other == 'b' else 'small'} box: {dm[other]:.4f} (off the scale)"
        else:
            print(f"MISMATCH ({other}) depth error {dm[other]:.4f} fits the axis (max {vmax:.4f}); not labelled off the scale")
            otxt = f"({other}) {'huge' if other == 'b' else 'small'} box: {dm[other]:.4f}"
        onote = left_at(en(otxt, FS_SMALL, DIM), -0.3, -1.05)
        tiny = max(sds.values()) * sc * 2 < 0.1                             # the longest error bar is shorter than 0.1 unit
        sd_txt = ", ".join(f"({v}) {sds[v]:.5f}" for v in xs)
        errnote = left_at(en(f"error bars: SD {sd_txt}" + ("; too small to see" if tiny else ""), FS_SMALL, DIM), SAFE_LEFT, y0 - 0.8)
        self.num(f"foreground depth error ({other}), mean of {len(SEEDS)} seeds", f"A/final.csv: fg_depth_rel_med (variant={other}, mean)",
                 dm[other], f"{dm[other]:.4f}")
        r = D["depth_ratio"]
        c1 = en("foreground depth error", FS_LABEL, TXT)
        c2 = en(f"×{r:.2f}", FS_TITLE, WHITE, weight=BOLD)
        c3 = en("the best box's", FS_LABEL, TXT)
        ctext = VGroup(c1, c2, c3).arrange(DOWN, buff=0.24)
        cul = Underline(c2, color=WHITE, buff=0.06, stroke_width=3)
        cul.set_stroke(opacity=0)                                           # drawn later; it travels with the card to s05_08
        cbox = SurroundingRectangle(ctext, buff=0.35, corner_radius=0.12).set_stroke(WHITE, 2.5)
        call = self.call = VGroup(cbox, ctext, cul)
        call.move_to([3.5, 0.5, 0])                                         # stays here in s05_08 (the other card goes to its left)
        self.call_ul = cul
        xr = xs["c"] + 0.65 + 0.2
        yb, yc = y0 + dm[best] * sc, y0 + dm["c"] * sc
        dl = DashedLine([xs[best] - 0.65, yb, 0], [xr + 0.2, yb, 0], color=WHITE, stroke_width=2, dash_length=0.08)
        ar = Arrow([xr, yb, 0], [xr, yc, 0], buff=0, color=WHITE, stroke_width=3, max_tip_length_to_length_ratio=0.3,
                   max_stroke_width_to_length_ratio=20)
        tag = kind_tag("Our experiment", f"{len(SEEDS)} seeds")
        self.num("foreground depth error ratio (c) / best box", "A/final.csv: fg_depth_rel_med (mean c / min(mean a, mean b)) = judgement A.fg_depth_ratio",
                 r, f"×{r:.2f}")
        # everything but the call-out arrives in ONE play that ends ~0.9 s in (the 11-word lines need 3.7 s of an ~5.0 s sentence)
        w = self.fit("s05_07", 0.15, 0.4, 0.3, 0.85, 0.6, 0.5, fill=0.6)
        self.clear(w[0], keep=self.keep_leg())
        # bars grow first; ~0.4 s later the value labels (on the bar tops), dashed line, arrow and the two note lines arrive
        # the plain text notes (subtitle, off-the-scale, SD) arrive with the bars so each stays >= its dwell before s05_08's early cue
        self.play(FadeIn(title0), FadeIn(title1), FadeIn(tag), FadeIn(axis), *[GrowFromEdge(b, DOWN) for b in bars], FadeIn(caps),
                  FadeIn(onote), FadeIn(errnote), run_time=w[1])
        dwell_on(self, title0)
        dwell_on(self, title1)
        dwell_on(self, caps, "bar captions")
        dwell_on(self, onote, "off-the-scale note")
        dwell_on(self, errnote, "error-bar SD note")
        self.play(FadeIn(errs), FadeIn(vals), Create(dl), GrowArrow(ar), run_time=w[2])
        dwell_on(self, vals, "depth-error value labels")
        self.tlog("s05_07 bars, (b) off the scale and error-bar notes fully visible")
        self.wait(w[3])
        self.play(FadeIn(call), run_time=w[4])
        dwell_on(self, ctext, "x1.26 call-out")
        self.play(cul.animate.set_stroke(opacity=1), run_time=w[5])
        self.tlog("s05_07 x1.26 card with underline fully visible")
        # ---- layout checks (final positions)
        for i in range(len(vals)):
            chk2(f"s05_07 value label {i}", (f"val{i}", vals[i]), [(f"bar{i}", bars[i]), (f"err bar{i}", errs[i])])
        chk("s05_07 value labels", [(f"val{i}", m) for i, m in enumerate(vals)])
        chk2("s05_07 captions", ("bar captions", caps), [("axis", axis), ("bars", bars), ("error-bar SD note", errnote)])
        chk2("s05_07 error-bar SD note", ("error-bar SD note", errnote), [("axis", axis), ("bar captions", caps)])
        chk2("s05_07 titles", ("title", title0), [("subtitle", title1), ("kind tag", tag), ("fixed legend row", self.leg)])
        chk2("s05_07 subtitle", ("subtitle", title1), [("value labels", vals), ("kind tag", tag), ("call-out", cbox)])
        chk2("s05_07 dashed line", ("dashed line", dl), [("value labels", vals), ("subtitle", title1)])
        chk2("s05_07 arrow", ("arrow", ar), [("value labels", vals), ("off-the-scale note", onote), ("call-out", cbox)])
        chk2("s05_07 off-the-scale note", ("off-the-scale note", onote), [("call-out", cbox), ("bars", bars), ("value labels", vals),
                                                                           ("dashed line", dl), ("axis", axis)])
        chk2("s05_07 call-out", ("call-out frame", cbox), [("kind tag", tag), ("subtitle", title1), ("value labels", vals)])
        chk2("s05_07 call-out text", ("underline", cul), [("'foreground depth error'", c1), ("'the best box's'", c3)])
        chk2("s05_07 call-out text", ("'foreground depth error'", c1), [("x1.26", c2)])
        chk2("s05_07 call-out text", ("'the best box's'", c3), [("x1.26", c2)])
        self.check_safe("s05_07")

    # -------------------------------------------------------------- s05_08
    def s08(self, D):
        self.cue("s05_08", lead=0.3)    # cards must stay >= 4 s to the segment end; the s05_07 narration (ends 0.35 s before) is done
        cs = "(c) changes the map and the spacing together"
        ct = tx(cs, FS_BODY, WHITE)
        ccard = VGroup(SurroundingRectangle(ct, buff=0.22, corner_radius=0.1).set_stroke(GREY_B, 2), ct)
        rtag = inline_tag("Our reading")
        # good and bad result as two cards of identical structure: label / number (white, underlined) / caption
        bgg, fgg = mean(D["bg_gain"]), mean(D["fg_gain"])
        cols_ = []
        for lab_, val_ in (("background PSNR", bgg), ("foreground PSNR", fgg)):
            cols_.append(VGroup(en(lab_, FS_LABEL, TXT), en(f"{sg(val_)} dB", FS_TITLE, WHITE, weight=BOLD)).arrange(DOWN, buff=0.24))
        row = VGroup(*cols_).arrange(RIGHT, buff=0.7)
        cap2 = en("Experiment A · vs best box, seed mean", FS_LABEL, TXT)
        dtext = VGroup(row, cap2).arrange(DOWN, buff=0.24)
        dul = VGroup(*[Underline(c[1], color=WHITE, buff=0.06, stroke_width=3) for c in cols_])
        dframe = SurroundingRectangle(dtext, buff=0.35, corner_radius=0.12).set_stroke(WHITE, 2.5)
        dcard = VGroup(dframe, dtext, dul)
        yc_ = 0.5
        if self.call is not None:
            # the x1.26 card stays where s05_07 put it; the +5.84 / +0.23 card goes to its left, the two form one centred row
            yc_ = float(self.call.get_center()[1])
            dcard.move_to([self.call.get_left()[0] - 0.5 - dcard.width / 2, yc_, 0])
            row_left, row_right = dcard.get_left()[0], self.call.get_right()[0]
        else:
            dcard.move_to([0, yc_, 0])
            row_left, row_right = dcard.get_left()[0], dcard.get_right()[0]
        ccard.move_to([(row_left + row_right) / 2, 2.5, 0])
        right_at(rtag, SAFE_RIGHT, 2.5)
        if rtag.get_left()[0] < ccard.get_right()[0] + 0.3:
            ccard.shift(LEFT * (ccard.get_right()[0] + 0.3 - rtag.get_left()[0]))
        uls = VGroup(*[Underline(VGroup(*ct[slice(*span_of(cs, p))]), color=WHITE, buff=0.05, stroke_width=2.5)
                       for p in ("map", "spacing")])                       # built AFTER the card is in its final place
        # one "Our experiment" pill on the top edge of EACH of the two cards (pill_on_frame: the frame line runs through it)
        pill_d = pill_on_frame(pill("Our experiment"), dframe, UP, LEFT, inset=0.3)
        pill_c = pill_on_frame(pill("Our experiment"), self.call[0], UP, LEFT, inset=0.3) if self.call is not None else None
        cards_bottom = yc_ - max(dcard.height, self.call.height if self.call is not None else 0) / 2
        self.num("background gain card", "A/final.csv: psnr_bg (c minus max(a,b), mean of seeds) = judgement A.bg_gain_db_mean", bgg, sg(bgg))
        self.num("foreground gain card", "A/final.csv: psnr_fg (c minus max(a,b), mean of seeds) = judgement A.fg_delta_db_mean", fgg, sg(fgg))
        P = D["paper"]
        pextra = VGroup()
        pcard = VGroup()
        ul2 = VGroup()
        pt = note = src = prow = None
        if P is None:
            pcard = pending_box(10, 0.8, "DATA PENDING: facts.md Table 2")
            pcard.move_to([0, -1.9, 0])
        else:
            line = (f"Paper's own ablation ({P['scene']} scene): without contraction {P['noc']} vs full model {P['full']} dB")
            pt = tx(line, FS_SMALL, TXT)
            for sub in (P['noc'], f"{P['full']} dB"):
                VGroup(*pt[slice(*span_of(line, sub))]).set_color(WHITE)
            pcard = VGroup(SurroundingRectangle(pt, buff=0.16, corner_radius=0.1).set_stroke(GREY_B, 2), pt)
            ptag = kind_tag("Redrawn from", f"Table 2, p.{P['page']}")
            note = en("not our setup — shown for context", FS_SMALL, DIM)
            prow = VGroup(ptag, note).arrange(RIGHT, buff=0.3)
            prow_y = cards_bottom - 0.3 - prow.height / 2
            pcard.move_to([0, prow_y - prow.height / 2 - 0.14 - pcard.height / 2, 0])
            left_at(prow, pcard.get_left()[0], prow_y)
            src = source_tag(PAPER_SRC + f"Table 2, p.{P['page']}")
            pextra = VGroup(prow, src)
            self.num("paper Table 2: no contraction PSNR", f"facts.md Table 2 row H, column '{P['psnr_col']}'", P["noc"], P["noc"])
            self.num("paper Table 2: complete model PSNR", f"facts.md Table 2 row 'Our Complete Model', column '{P['psnr_col']}'",
                     P["full"], P["full"])
            self.num("paper Table 2 page / scene", "facts.md heading '8.4 Table 2' / its 'on the ... scene' line",
                     f"p.{P['page']}, {P['scene']}", f"Table 2, p.{P['page']}; {P['scene']} scene")
            # the underlines of the paper card sit on the final position of the text
            ul2 = VGroup(*[Underline(VGroup(*pt[slice(*span_of(line, s_))]), color=WHITE, buff=0.05, stroke_width=2.5)
                           for s_ in (P['noc'], f"{P['full']} dB")])
        keep = self.keep_leg() + ((self.call,) if self.call is not None else ())
        old = [m for m in self.mobjects if all(m is not k for k in keep)]
        # ~5.3 s sentence: old content out (separate play), then ALL new cards in one play (in by ~1.0 s) so the 4 s cards
        # (+5.84 / +0.23, paper) are fully visible >= 4.2 s; underlines last
        w = self.fit("s05_08", 0.15, 0.25, 0.45, 3.45)
        self.off_all(old)
        self.play(*[FadeOut(m) for m in old], run_time=w[0])
        ins = [ccard, rtag, dcard, pill_d, pcard, pextra]                       # headline card, pill and the result cards in one play
        if pill_c is not None:
            ins.append(pill_c)
        self.play(*[FadeIn(m) for m in ins], run_time=w[1])
        dwell_on(self, ct, "(c) changes the map ... card")
        dwell_on(self, dtext, "+5.84 / +0.23 card", card=True)
        if P is not None:
            dwell_on(self, pt, "paper Table 2 card", card=True)
            dwell_on(self, note)
            dwell_on(self, src)
        self.tlog("s05_08 x1.26 / +5.84 / +0.23 cards and the paper card fully visible")
        self.play(*[Create(u) for u in uls], *[Create(u) for u in ul2], run_time=w[2])
        self.wait(w[3])
        # ---- layout checks (final positions)
        chk2("s05_08 top card", ("(c) changes... card", ccard), [("Our reading pill", rtag), ("fixed legend row", self.leg),
                                                                  ("+5.84/+0.23 card", dcard), ("Our experiment pill (left)", pill_d)])
        if pill_c is not None:
            chk2("s05_08 top card", ("(c) changes... card", ccard), [("Our experiment pill (x1.26)", pill_c), ("x1.26 card", self.call[0])])
            chk2("s05_08 pills", ("Our experiment pill (x1.26)", pill_c), [("x1.26 text", self.call[1]), ("+5.84/+0.23 card", dcard),
                                                                            ("Our experiment pill (left)", pill_d)])
            chk2("s05_08 cards", ("x1.26 card", self.call), [("+5.84/+0.23 card", dcard)])
        chk2("s05_08 pills", ("Our experiment pill (left)", pill_d), [("+5.84/+0.23 text", dtext)])
        if P is not None:
            chk2("s05_08 paper row", ("paper card", pcard), [("Redrawn-from row", prow), ("+5.84/+0.23 card", dcard), ("source tag", src)] +
                 ([("x1.26 card", self.call)] if self.call is not None else []))
            chk2("s05_08 paper row", ("Redrawn-from row", prow), [("+5.84/+0.23 card", dcard)] +
                 ([("x1.26 card", self.call), ("Our experiment pill (x1.26)", pill_c)] if self.call is not None else []))
        self.check_safe("s05_08")
