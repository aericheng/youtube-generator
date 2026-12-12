"""Segment 8: the distortion loss and our experiment C (s08_01 .. s08_13).

s08_01 weight bars on one ray, spread out vs compact [Illustration]; card "Floaters" [Paper, p.6]
s08_02 the card's second line "Background collapse" lights up; the rows become "far surface" vs "hazy weight near the camera"
s08_03 Eq. 14 (Paper, p.6) with the three pieces named: every pair of weights / distance apart / sum
s08_04 two rays side by side, one tight spot and all zero [Illustration]; Eq. 15 with "midpoint distances" / "interval widths" [Paper]
s08_05 the paper's own ablation (Table 2, B row vs Complete Model) [Redrawn from]; our reading w_s = w / width [Our reading];
       D4 numerical check of Eq. 15 against Eq. 14 (D/eq15_check.csv) with the grid disclosure [Computed]
s08_06 set-up grid: N in {10, 120} x lambda in {0, 0.01, 0.1} [Illustration; lambda = 0.01 also Paper, p.7]
s08_07 one ray's weight profile, floater mass shaded (C_amend/ray_profiles.csv) [Our experiment, seed 0]
s08_08..s08_10 N = 10: test PSNR row, RGB render thumbnails (no depth maps), floater-mass bars, lambda = 0.1 note, "saturated" reading card
s08_11 N = 120: floater-mass bars, 0.107 -> 0.097 (-9%) against the 10% bar set in advance, per-seed changes, Delta PSNR
s08_12 loss value per ray (dist15_mean = Eq. 15), lambda = 0.01 vs 0, 63% lower (N = 10), 36% lower (N = 120)
s08_13 N = 120, lambda = 0.1: floater mass per seed and PSNR per seed, mean PSNR change

Inputs (all read at render time from exp/; nothing is read at import time):
  C_amend/final.csv, C_amend/ray_profiles.csv, C_amend/rays.json, C_amend/meta.json, C_amend/recon/*.png,
  D/eq15_check.csv, D/eq15_summary.json, judgement.json (cross-checks only), summary.md (cross-check of the 2-decimal PSNR means),
  SPEC.md (the 10% bar and the floater-mass definition are checked against it), ../facts.md (Table 2 rows B and Complete Model).
Missing input -> ``need()`` prints MISSING-DATA and that part shows a ``pending_box``.
Every on-screen number is printed as ``[seg8] NUM <item> | <file:column> | <raw> | <shown>`` at the end of the render.

Colours (README "本集配色"): the experiment-C settings use neutral low-saturation colours defined here (LAM_COL): lambda = 0 grey,
lambda = 0.01 grey-teal, lambda = 0.1 lavender-grey.  Not used anywhere else, never red (sample points), yellow (weights; the profile and the
illustration bars are WEIGHT_C on purpose), green (space), nor a tag-pill colour.  "worse / collapsed" is never drawn red.
White is only for formula bodies and for callouts (white, bold, underlined: result numbers and verdicts, see callout()).
"""
from __future__ import annotations

import csv
import json
import math
import re

import numpy as np

from common import *  # noqa: F401,F403
from common import _dwell_list, _texts  # noqa: F401  (underscore names are not exported by import *)

PAPER_SRC = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · "
LAM_COL = {0.0: "#8f8f8f", 0.01: "#9fc5c0", 0.1: "#b1a7c9"}     # experiment C settings: neutral grey / grey-teal / lavender-grey, see module docstring
SEED_DOT = "#a6a6a6"                                             # seed dots: mid grey (not near-white), dark ring


# ====================================================================== small helpers
def lam_s(lam):
    return "0" if lam == 0 else f"{lam:g}"


def sg(x, nd=2):
    """Signed number with a real minus sign."""
    return ("+" if x >= 0 else "−") + f"{abs(x):.{nd}f}"


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def std1(v):
    v = list(v)
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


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


def _text(rel):
    p = need(rel)
    if p is None:
        return None
    return p.read_text(encoding="utf-8")


def xcheck(name, mine, ref, tol=1e-6):
    """Cross-check of a number recomputed from the CSVs against judgement.json / summary."""
    if ref is None or mine is None:
        print(f"MISSING-DATA reference for {name}")
        return
    ok = abs(mine - ref) <= tol * max(1.0, abs(ref))
    print(f"[seg8] check {name}: {'ok' if ok else 'MISMATCH'} (csv {mine!r} vs judgement/summary {ref!r})")


def xcheck_eq(name, mine, ref):
    ok = mine == ref
    print(f"[seg8] check {name}: {'ok' if ok else 'MISMATCH'} (mine {mine!r} vs reference {ref!r})")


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


def err_bar(x, y_lo, y_hi, cap=0.08, color=DIM):
    """Error bar in DIM with a BG-coloured halo underneath, so it reads both on the bar fill and on the background."""
    def parts(col, sw):
        return [Line([x, y_lo, 0], [x, y_hi, 0], stroke_width=sw, color=col),
                Line([x - cap, y_lo, 0], [x + cap, y_lo, 0], stroke_width=sw, color=col),
                Line([x - cap, y_hi, 0], [x + cap, y_hi, 0], stroke_width=sw, color=col)]
    return VGroup(*parts(BG, 5.5), *parts(color, 2.2))


def frame(w, h, cx, cy, color=DIM, sw=2.0):
    return RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=sw).move_to([cx, cy, 0])


def chk2(where, anchor, others, **kw):
    """common.chk of one anchor against each of several others (chk itself compares every pair of a list)."""
    bad = []
    for o in others:
        bad += chk(where, [anchor, o], **kw)
    return bad


def chk_all(where, items, skip=()):
    """Pairwise chk of every pair in items = [(name, mob), ...] except the pairs listed in skip (pairs of names that touch on purpose)."""
    skip = {frozenset(s) for s in skip}
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if frozenset((items[i][0], items[j][0])) in skip:
                continue
            bad += chk(where, [items[i], items[j]])
    return bad


def vtxt(v):
    """Verdict wording on screen, from a judgement.json verdict key ('no_effect' -> 'no effect')."""
    return str(v).replace("_", " ")


def callout(text, size=FS_BODY):
    """The one callout style for result numbers and verdicts: white, bold, underlined.  Returns VGroup(text, underline)."""
    t = en(text, size, WHITE, weight=BOLD)
    return VGroup(t, Underline(t, color=WHITE, buff=0.06, stroke_width=3))


def bars_at(xs, hs, base_y, color=WEIGHT_C, w=0.15):
    return VGroup(*[Rectangle(width=w, height=float(h), stroke_width=0, fill_color=color, fill_opacity=0.9)
                    .move_to([float(x), base_y + float(h) / 2, 0]) for x, h in zip(xs, hs) if h > 0.02])


def step_poly(x_edges, heights, y0, color, op=0.9):
    """Filled step outline: bin i spans x_edges[i]..x_edges[i+1] with height heights[i] (one VMobject)."""
    pts = [[x_edges[0], y0, 0]]
    for i, h in enumerate(heights):
        pts.append([x_edges[i], y0 + h, 0])
        pts.append([x_edges[i + 1], y0 + h, 0])
    pts.append([x_edges[-1], y0, 0])
    m = Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=op)
    return m


# ====================================================================== data
def load_data():
    D = {}
    D["J"] = _json("judgement.json") or {}
    D["meta"] = _json("C_amend/meta.json")
    meta = D["meta"] or {}
    D["seeds"] = [int(s) for s in meta.get("seeds", [])]
    D["lams"] = [float(x) for x in meta.get("lams", [])]
    D["ns"] = [int(x) for x in meta.get("n_views", [])]
    if not (D["seeds"] and D["lams"] and D["ns"]):
        print("MISSING-DATA C_amend/meta.json keys seeds / lams / n_views (nothing falls back to built-in values)")
    fin = _rows("C_amend/final.csv")
    D["fin"] = None
    if fin is not None:
        D["fin"] = {(int(r["n_views"]), float(r["lam"]), int(r["seed"])):
                    {k: float(v) for k, v in r.items() if k not in ("n_views", "lam", "seed")} for r in fin}
        print(f"[seg8] C_amend/final.csv: {len(fin)} rows; seeds {D['seeds']}, lams {D['lams']}, n_views {D['ns']}")
    prof = _rows("C_amend/ray_profiles.csv")
    D["prof"] = None
    if prof is not None:
        D["prof"] = {}
        for r in prof:
            D["prof"].setdefault((int(r["n_views"]), float(r["lam"]), r["ray"]), []).append(
                (float(r["s_lo"]), float(r["s_hi"]), float(r["w"]), float(r["t_mid"])))
        for v in D["prof"].values():
            v.sort()
    D["rays"] = _json("C_amend/rays.json")
    eq = _rows("D/eq15_check.csv")
    D["eq"] = None
    if eq is not None:
        D["eq"] = [(float(r["eq15"]), float(r["eq14_density"]), float(r["eq14_literal"])) for r in eq]
    D["eqs"] = _json("D/eq15_summary.json")
    D["spec"] = _text("SPEC.md")
    D["bar_pct"] = None
    D["summary"] = _text("summary.md")
    D["paper"] = load_paper_ablation()
    cross_check(D)
    return D


def load_paper_ablation():
    """Table 2 rows B (No L_dist) and 'Our Complete Model' from facts.md: PSNR column found by its header name,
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
    for key, head in (("noL", "| B | No ℒ_dist |"), ("full", "| — | Our Complete Model |")):
        ln = next((x for x in lines[h0:h0 + 20] if x.startswith(head)), None)
        if ln is None:
            print(f"MISSING-DATA facts.md (Table 2 row {head})")
            return None
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        out[key] = c[ci]
        print(f"[seg8] facts.md Table 2 {key}: column {cells[ci]!r} = {c[ci]} (row {ln.strip()[:60]})")
    print(f"[seg8] facts.md Table 2: page {out['page']}, scene {out['scene']}")
    return out


def seed_vals(D, n, lam, col):
    return [D["fin"][(n, lam, s)][col] for s in D["seeds"]]


def M(D, n, lam, col):
    return mean(seed_vals(D, n, lam, col))


def SD(D, n, lam, col):
    return std1(seed_vals(D, n, lam, col))


def floater_of_ray(rows, t_star):
    """SPEC 1.5: F = sum of w over probe intervals whose midpoint t < t* - X, X = max(0.03, 0.05 t*)."""
    X = max(0.03, 0.05 * t_star)
    return sum(w for (_, _, w, tm) in rows if tm < t_star - X), X


def s_of_t(t, tn=0.2, tf=1000.0):
    """Eq. 11 with g(x) = 1/x (disparity), our t_n = 0.2, t_f = 1000."""
    return (1 / t - 1 / tn) / (1 / tf - 1 / tn)


def cross_check(D):
    J = D["J"]
    jC = J.get("C", {})
    if D["fin"] is None or not D["seeds"]:
        return
    lams = D["lams"]
    for n in D["ns"]:
        j = jC.get(f"N{n}", {})
        F = [M(D, n, l, "floater_front_mean") for l in lams]
        for i, key in enumerate(("F0_mean", "F1_mean", "F2_mean")):
            xcheck(f"C.N{n}.{key}", F[i], j.get(key))
        for k, (a, b) in enumerate(((0, 1), (0, 2))):
            rel = [(D["fin"][(n, lams[b], s)]["floater_front_mean"] - D["fin"][(n, lams[a], s)]["floater_front_mean"])
                   / D["fin"][(n, lams[a], s)]["floater_front_mean"] for s in D["seeds"]]
            key = "rel1" if k == 0 else "rel2"
            for i, r_ in enumerate(rel):
                xcheck(f"C.N{n}.{key}_per_seed[{i}]", r_, (j.get(f"{key}_per_seed") or [None] * 3)[i])
            xcheck(f"C.N{n}.{key}_mean", mean(rel), j.get(f"{key}_mean"))
            dps = mean(D["fin"][(n, lams[b], s)]["psnr_all"] - D["fin"][(n, lams[a], s)]["psnr_all"] for s in D["seeds"])
            xcheck(f"C.N{n}.d{'psnr1' if k == 0 else 'psnr2'}_mean", dps, j.get("dpsnr1_mean" if k == 0 else "dpsnr2_mean"))
        ratio = M(D, n, lams[1], "dist15_mean") / M(D, n, lams[0], "dist15_mean")
        xcheck(f"C.N{n}.dist15_ratio", ratio, j.get("dist15_ratio"))
        if j.get("verdict") != "no_effect":
            print(f"MISMATCH C.N{n}.verdict is {j.get('verdict')!r}, the script wording assumes no_effect")
        if not j.get("compact"):
            print(f"MISMATCH C.N{n}.compact is {j.get('compact')!r}, the script says the weights did tighten")
    if jC.get("primary") != "no_effect" or jC.get("secondary") != "no_effect":
        print(f"MISMATCH C.primary/secondary {jC.get('primary')!r}/{jC.get('secondary')!r}, wording assumes no_effect")
    # the "saturated" card
    j10 = jC.get("N10", {})
    if not (j10.get("F0_mean", 0) > 0.999 and j10.get("F1_mean", 0) > 0.999):
        print(f"MISMATCH N=10 floater mass is not near 1.0 (F0 {j10.get('F0_mean')}, F1 {j10.get('F1_mean')}): 'saturated' card invalid")
    # PSNR means shown with 2 decimals vs summary.md
    if D["summary"]:
        sec = D["summary"].split("## C distortion loss — 修正後")[1].split("##")[0] if "## C distortion loss — 修正後" in D["summary"] else ""
        got = {}
        for m in re.finditer(r"\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+) ± ([\d.]+)", sec):
            got[(int(m.group(1)), float(m.group(2)))] = m.group(3)
        for n in D["ns"]:
            for l in lams:
                mine = f"{M(D, n, l, 'psnr_all'):.2f}"
                xcheck_eq(f"summary.md psnr_all N={n} lam={lam_s(l)} (2 decimals)", mine, got.get((n, l)))
    # SPEC: the 10% bar, the floater-mass definition
    sp = D["spec"] or ""
    mb = re.search(r"partly.{0,6}：`rel1_mean ≤ −([0-9.]+)`", sp)
    D["bar_pct"] = round(100 * float(mb.group(1))) if mb else None
    if not mb:
        print("MISMATCH SPEC.md no longer says 'partly: rel1_mean ≤ −0.10' (the bar on screen is parsed from it)")
    if "X(t*) = max(0.03, 0.05·t*)" not in sp:
        print("MISMATCH SPEC.md floater-mass tolerance X(t*) = max(0.03, 0.05*t*) not found (profile shading)")
    am = J.get("amendment", {})
    if am.get("anneal_steps") is None or not am.get("date"):
        print("MISSING-DATA judgement.json amendment.date / anneal_steps")
    # D4
    if D["eq"] is not None and D["eqs"] is not None:
        rd = [abs(d - e) / abs(e) for e, d, _ in D["eq"]]
        rl = [abs(l - e) / abs(e) for e, _, l in D["eq"]]
        D["d4"] = dict(max_d=max(rd), med_d=float(np.median(rd)), med_l=float(np.median(rl)), rd=rd, rl=rl)
        xcheck("D4 density max rel err", max(rd), D["eqs"].get("density_max_rel_err"), tol=1e-9)
        xcheck("D4 density median rel err", float(np.median(rd)), D["eqs"].get("density_median_rel_err"), tol=1e-9)
        xcheck("D4 flat reading median rel diff", float(np.median(rl)), D["eqs"].get("literal_median_rel_diff"), tol=1e-9)
        xcheck("D.eq15_max_rel_err", max(rd), J.get("D", {}).get("eq15_max_rel_err"), tol=1e-9)
        xcheck("D.eq15_literal_median_rel_diff", float(np.median(rl)), J.get("D", {}).get("eq15_literal_median_rel_diff"), tol=1e-9)
        if len(D["eq"]) != D["eqs"].get("n"):
            print(f"MISMATCH D/eq15_check.csv has {len(D['eq'])} rows, summary n = {D['eqs'].get('n')}")
        if not J.get("D", {}).get("eq15_ok"):
            print("MISMATCH D.eq15_ok is not true (the D4 panel is only valid when it is true)")
    else:
        D["d4"] = None


# ====================================================================== the scene
class Seg8(SegScene):
    SEG = 8

    # -------------------------------------------------------------- clock / registry helpers
    def go(self, sid, t):
        """Wait until t seconds after sentence sid starts (never moves the clock backwards)."""
        target = self.rel(sid) + t
        n = int(round(target * self.fps)) - self.cur_frame()
        late = self.now() - target
        if late > OVERRUN_TOL:
            self._log_overrun(f"{sid}+{t:.2f}", late)
            print(f"[seg8] LATE {sid}+{t:.2f}: {late:.2f} s")
        self._wait_frames(n)

    def reg(self, *mobs, words=None, card=False, label=None):
        for m in mobs:
            dwell_on(self, m, words=words, card=card, label=label)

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

    def num(self, item, src, raw, shown):
        self.nums.append((item, src, raw, shown))

    def tlog(self, what):
        print(f"[seg8] T {what}: segment time {self.now():.2f} s")

    def keep_foot(self):
        return (self.foot,) if self.foot is not None else ()

    def pending(self, sid, what):
        self.go(sid, 0.0)
        self.clear(0.3, keep=self.keep_foot())
        self.play(FadeIn(pending_box(8, 3.2, f"DATA PENDING: {what}")), run_time=0.5)

    # -------------------------------------------------------------- construct
    def construct(self):
        D = self.D = load_data()
        self.nums = []
        self.foot = None
        self.cue("s08_01")
        self.s01(D)
        self.s02(D)
        self.s03(D)
        self.s04(D)
        self.s05(D)
        self.s06(D)
        self.s07(D)
        self.s08_10(D)
        self.s11(D)
        self.s12(D)
        self.s13(D)
        self.finish()
        dwell_report(self)
        for e in _dwell_list(self):
            print(f"[seg8] WORDS t={e['on']:.2f} n={e['words']} | " + " ".join(x.strip() for x in _texts(e['mob']) if x.strip()))
        for n in self.nums:
            print("[seg8] NUM " + " | ".join(str(x) for x in n))

    # ================================================================ s08_01  floaters: spread out vs compact
    def s01(self, D):
        rng = np.random.RandomState(8)
        xs = -5.9 + 0.22 * np.arange(28)
        self.xs = xs

        def gauss(mu, sig):
            raw = np.exp(-0.5 * ((xs - mu) / sig) ** 2)
            raw[raw < 0.04] = 0.0
            return raw

        comp = gauss(-3.0, 0.32)                                   # peak 1.0
        spr = rng.uniform(0.6, 1.4, len(xs))
        spr *= comp.sum() / spr.sum()                              # same total weight in both rows
        S2 = gauss(-0.86, 0.30)
        far = S2.copy()
        broad = gauss(-4.8, 0.9) * rng.uniform(0.8, 1.2, len(xs))
        broad *= far.sum() / broad.sum()
        self.base1, self.base2 = 1.05, -1.05
        self.lab_x = -6.1
        P = self.P1 = frame(6.8, 5.0, -3.0, 0.55)
        pill_i = pill_on_frame(pill("Illustration"), P, UP, LEFT, inset=0.3)
        self.lab1 = put_left(en("spread out", FS_LABEL, TXT), self.lab_x, 2.5)
        self.lab2 = put_left(en("compact", FS_LABEL, TXT), self.lab_x, 0.35)
        self.line1 = Line([-6.1, self.base1, 0], [0.15, self.base1, 0], color=DIM, stroke_width=1.5)
        self.line2 = Line([-6.1, self.base2, 0], [0.15, self.base2, 0], color=DIM, stroke_width=1.5)
        self.note1 = put_left(en("same total weight · along the ray: camera → far", FS_SMALL, DIM), self.lab_x, -1.55)
        self.bars_spread, self.bars_comp = bars_at(xs, spr, self.base1), bars_at(xs, comp, self.base2)
        self.far_bars, self.broad_bars = bars_at(xs, far, self.base1), bars_at(xs, broad, self.base2)
        self.card = frame(5.4, 2.6, 3.7, 0.55)
        self.t_fl = put_left(en("Floaters", FS_BODY, DIM, weight=BOLD), 1.4, 1.05)
        self.t_bc = put_left(en("Background collapse", FS_BODY, DIM, weight=BOLD), 1.4, 0.1)
        self.pill_p = pill_on_frame(pill("Paper", "p.6"), self.card, UP, LEFT, inset=0.3)
        src = self.src6 = source_tag(PAPER_SRC + "p.6")
        self.go("s08_01", 0.15)
        # three waves, >= 0.5 s apart: frame + pill + source; baselines + bars; then the row labels and the note (labels arrive after what they label)
        self.play(FadeIn(P), FadeIn(pill_i), FadeIn(src), run_time=0.4)
        self.reg(src, label="s08_01 source tag")
        self.go("s08_01", 0.7)
        self.play(FadeIn(self.line1), FadeIn(self.line2),
                  LaggedStart(*[GrowFromEdge(b, DOWN) for b in self.bars_spread], lag_ratio=0.03),
                  LaggedStart(*[GrowFromEdge(b, DOWN) for b in self.bars_comp], lag_ratio=0.05), run_time=0.9)
        self.go("s08_01", 1.65)
        self.play(FadeIn(self.lab1), FadeIn(self.lab2), FadeIn(self.note1), run_time=0.4)
        self.reg(self.lab1, self.lab2, self.note1, label="s08_01 row labels")
        self.go("s08_01", 2.4)
        self.play(FadeIn(self.card), FadeIn(self.t_fl), FadeIn(self.t_bc), FadeIn(self.pill_p), run_time=0.5)
        self.reg(self.t_fl, self.t_bc, label="Floaters / Background collapse card", card=True)
        self.go("s08_01", 4.0)
        self.ul_fl = Underline(self.t_fl, color=WHITE, buff=0.06, stroke_width=3)       # the beat is a white underline too, so it cannot be missed
        self.play(self.t_fl.animate.set_color(WHITE), Create(self.ul_fl), run_time=0.4)
        chk_all("s08_01 panel", [("panel frame", P), ("spread label", self.lab1), ("compact label", self.lab2),
                                 ("note", self.note1), ("spread bars", self.bars_spread), ("compact bars", self.bars_comp),
                                 ("Illustration pill", pill_i)],
                skip=[("panel frame", "Illustration pill"), ("spread bars", "compact bars")])
        chk2("s08_01 baselines", ("baseline 1", self.line1), [("spread label", self.lab1), ("compact label", self.lab2)])
        chk2("s08_01 baseline 2", ("baseline 2", self.line2), [("note", self.note1), ("compact label", self.lab2)])
        chk2("s08_01 card", ("card frame", self.card), [("Floaters", self.t_fl), ("Background collapse", self.t_bc),
                                                        ("panel frame", P), ("source tag", src)])
        chk2("s08_01 card text", ("Floaters", self.t_fl), [("Background collapse", self.t_bc), ("Paper pill", self.pill_p)])
        chk2("s08_01 card underline", ("Floaters underline", self.ul_fl), [("Background collapse", self.t_bc), ("card frame", self.card), ("Paper pill", self.pill_p)])
        chk2("s08_01 source tag", ("source tag", src), [("panel frame", P), ("note", self.note1)])
        self.check_safe("s08_01")

    # ================================================================ s08_02  background collapse
    def s02(self, D):
        self.go("s08_02", 0.0)
        old = [self.lab1, self.lab2, self.bars_spread, self.bars_comp]
        self.off_all(old)
        self.play(*[FadeOut(m) for m in old], FadeOut(self.ul_fl), self.t_fl.animate.set_color(DIM), self.t_bc.animate.set_color(WHITE), run_time=0.4)
        lab1 = put_left(en("expected: weight at the far surface", FS_LABEL, TXT), self.lab_x, 2.5)
        lab2 = put_left(en("collapsed: hazy weight near the camera", FS_LABEL, TXT), self.lab_x, 0.35)
        self.go("s08_02", 0.5)
        self.play(FadeIn(lab1), FadeIn(lab2), LaggedStart(*[GrowFromEdge(b, DOWN) for b in self.far_bars], lag_ratio=0.05),
                  LaggedStart(*[GrowFromEdge(b, DOWN) for b in self.broad_bars], lag_ratio=0.03), run_time=0.9)
        self.reg(lab1, lab2, label="s08_02 row labels")
        self.lab1, self.lab2 = lab1, lab2
        chk_all("s08_02 panel", [("panel frame", self.P1), ("far label", lab1), ("collapsed label", lab2), ("note", self.note1),
                                 ("far bars", self.far_bars), ("hazy bars", self.broad_bars)],
                skip=[("far bars", "hazy bars")])
        chk2("s08_02 card", ("Background collapse", self.t_bc), [("card frame", self.card), ("Floaters", self.t_fl)])
        self.check_safe("s08_02")

    # ================================================================ s08_03  Eq. 14
    def s03(self, D):
        self.go("s08_03", 0.0)
        self.clear(0.35)
        e14 = MathTex(r"\mathcal{L}_{\mathrm{dist}}(\mathbf{s},\mathbf{w})=", r"\iint_{-\infty}^{\infty}",
                      r"\mathbf{w}_{\mathbf{s}}(u)\,\mathbf{w}_{\mathbf{s}}(v)", r"|u-v|", r"\,d_u\,d_v", font_size=52)
        e14.move_to([0, 0.9, 0])
        self.e14 = e14
        tag = kind_tag("Paper", "Eq. 14–15, p.6")
        src = source_tag(PAPER_SRC + "Eq. 14, p.6")
        b_ww = Brace(e14[2], DOWN, buff=0.12, color=WHITE)
        l_ww = en("every pair of weights", FS_LABEL, TXT).next_to(b_ww, DOWN, buff=0.15)
        b_d = Brace(e14[3], UP, buff=0.12, color=WHITE)
        l_d = en("distance apart", FS_LABEL, TXT).next_to(b_d, UP, buff=0.15)
        b_s = Brace(e14[1], UP, buff=0.12, color=WHITE)
        l_s = en("sum", FS_LABEL, TXT).next_to(b_s, UP, buff=0.15)
        self.s03_parts = dict(tag=tag, src=src, b_ww=b_ww, l_ww=l_ww, b_d=b_d, l_d=l_d, b_s=b_s, l_s=l_s)
        self.go("s08_03", 0.45)
        self.play(FadeIn(e14), FadeIn(tag), FadeIn(src), run_time=0.6)
        self.reg(e14, words=3, label="Eq. 14")
        self.reg(src)
        # the three piece labels come early enough that "sum" stays >= 2.8 s before s08_04 clears the screen (real timings)
        self.go("s08_03", 1.2)
        self.play(FadeIn(b_ww), FadeIn(l_ww), run_time=0.4)
        self.reg(l_ww)
        self.go("s08_03", 2.45)
        self.play(FadeIn(b_d), FadeIn(l_d), run_time=0.4)
        self.reg(l_d)
        self.go("s08_03", 3.7)
        self.play(FadeIn(b_s), FadeIn(l_s), run_time=0.4)
        self.reg(l_s)
        parts = [("Eq. 14", e14), ("pair brace", b_ww), ("pair label", l_ww), ("distance brace", b_d), ("distance label", l_d),
                 ("sum brace", b_s), ("sum label", l_s), ("Paper tag", tag), ("source tag", src)]
        chk_all("s08_03", parts, skip=[("Eq. 14", "pair brace"), ("Eq. 14", "distance brace"), ("Eq. 14", "sum brace")])
        chk2("s08_03 braces", ("Eq. 14", e14), [("pair label", l_ww), ("distance label", l_d), ("sum label", l_s)])
        self.check_safe("s08_03")

    # ================================================================ s08_04  tight spot / zero, and Eq. 15
    def s04(self, D):
        self.go("s08_04", 0.0)
        self.clear(0.3)
        fr = self.s04_frame = frame(12.6, 3.5, 0.0, -0.8)
        pill_i = pill_on_frame(pill("Illustration"), fr, UP, LEFT, inset=0.3)
        mid = Line([0, 0.95 - 0.15, 0], [0, -2.55 + 0.15, 0], color=DIM, stroke_width=1.5)
        lab_t = en("one tight spot", FS_LABEL, TXT).move_to([-3.2, 0.45, 0])
        lab_z = en("all weights zero", FS_LABEL, TXT).move_to([3.2, 0.45, 0])
        by = -1.7
        base_t = Line([-5.9, by, 0], [-0.4, by, 0], color=DIM, stroke_width=1.5)
        base_z = Line([0.4, by, 0], [5.9, by, 0], color=DIM, stroke_width=1.5)
        xs = -3.2 + 0.22 * np.arange(-8, 9)
        hs = 1.25 * np.exp(-0.5 * ((xs + 3.2) / 0.25) ** 2)
        bars_t = bars_at(xs, hs, by)
        self.go("s08_04", 0.3)
        self.play(FadeIn(fr), FadeIn(pill_i), FadeIn(mid), FadeIn(lab_t), FadeIn(lab_z), FadeIn(base_t), FadeIn(base_z), run_time=0.3)
        self.reg(lab_t, lab_z, label="s08_04 ray labels")
        self.go("s08_04", 0.6)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_t], lag_ratio=0.06), run_time=0.3)
        # Eq. 15 (paper form), two named pieces
        e15 = MathTex(r"\mathcal{L}_{\mathrm{dist}}(\mathbf{s},\mathbf{w})=", r"\sum_{i,j}w_iw_j",
                      r"\left|\frac{s_i+s_{i+1}}{2}-\frac{s_j+s_{j+1}}{2}\right|", r"+\frac{1}{3}", r"\sum_i w_i^2",
                      r"(s_{i+1}-s_i)", font_size=34)
        e15.move_to([0, 2.65, 0])
        tag = kind_tag("Paper", "Eq. 14–15, p.6")
        src = source_tag(PAPER_SRC + "Eq. 15, p.6")
        b_m = Brace(e15[2], DOWN, buff=0.1, color=WHITE)
        l_m = en("midpoint distances", FS_SMALL, TXT).next_to(b_m, DOWN, buff=0.12)
        b_w = Brace(e15[5], DOWN, buff=0.1, color=WHITE)
        l_w = en("interval widths", FS_SMALL, TXT).next_to(b_w, DOWN, buff=0.12)
        self.go("s08_04", 0.9)       # earlier: Eq. 15 and its source tag must stay >= 3.67 s (+0.3) before s08_05 clears (real timings)
        self.play(FadeIn(e15), FadeIn(tag), FadeIn(src), run_time=0.4)
        self.reg(e15, words=3, label="Eq. 15")
        self.reg(src)
        self.go("s08_04", 1.5)
        self.play(FadeIn(b_m), FadeIn(l_m), FadeIn(b_w), FadeIn(l_w), run_time=0.4)
        self.reg(l_m, l_w, label="Eq. 15 piece labels")
        items = [("Eq. 15", e15), ("midpoint brace", b_m), ("midpoint label", l_m), ("width brace", b_w), ("width label", l_w),
                 ("rays frame", fr), ("tight label", lab_t), ("zero label", lab_z), ("tight bars", bars_t),
                 ("baseline tight", base_t), ("baseline zero", base_z), ("Illustration pill", pill_i), ("divider", mid),
                 ("Paper tag", tag), ("source tag", src)]
        chk_all("s08_04", items, skip=[("Eq. 15", "midpoint brace"), ("Eq. 15", "width brace"), ("rays frame", "Illustration pill"),
                                      ("rays frame", "divider"), ("rays frame", "baseline tight"), ("rays frame", "baseline zero"),
                                      ("tight bars", "baseline tight"), ("divider", "baseline tight"), ("divider", "baseline zero"),
                                      ("midpoint brace", "width brace")])
        self.s04_items = [fr]
        self.check_safe("s08_04")

    # ================================================================ s08_05  paper ablation, our reading, D4
    def build_d4(self, D):
        """The D4 panel: does Eq. 15 equal Eq. 14?  Two readings of Eq. 14 against Eq. 15 over random histograms (numbers only)."""
        d4, eqs = D["d4"], D["eqs"]
        L, R, T = 0.1, SAFE_RIGHT, 2.9
        B = T - 2.55
        fr = frame(R - L, T - B, (L + R) / 2, (T + B) / 2)
        x0 = L + 0.25
        cap_a = put_left(en("divided-by-width reading: within " + f"{math.ceil(d4['max_d'] * 100 * 1000) / 1000:.3f}%", FS_SMALL, TXT),
                         x0, T - 0.8)
        cap_b = put_left(en("flat reading: ~" + f"{round(100 * d4['med_l'])}% off (median)", FS_SMALL, TXT), x0, T - 1.35)
        foot1 = put_left(en("post hoc grid", FS_SMALL, TXT), x0, T - 2.0)
        pil = pill_on_frame(pill("Computed"), fr, UP, LEFT, inset=0.3)
        self.num("D4 density reading: max relative difference from Eq. 15", "D/eq15_check.csv: max |eq14_density - eq15| / eq15 = D.eq15_max_rel_err",
                 d4["max_d"], f"within {math.ceil(d4['max_d'] * 100 * 1000) / 1000:.3f}% (rounded up)")
        self.num("D4 flat reading: median relative difference", "D/eq15_check.csv: median |eq14_literal - eq15| / eq15 = D.eq15_literal_median_rel_diff",
                 d4["med_l"], f"~{round(100 * d4['med_l'])}%")
        return dict(frame=fr, cap_a=cap_a, cap_b=cap_b, foot1=foot1, pill=pil)

    def s05(self, D):
        if D["paper"] is None or D["d4"] is None:
            self.pending("s08_05", "facts.md Table 2 / D/eq15_check.csv")
            return
        P = D["paper"]
        # ---- the paper's ablation card (left, top), narrated
        t_head = en(f"Paper's ablation ({P['scene']} scene)", FS_LABEL, TXT)
        lab_no = en_markup("without L<sub>dist</sub>", FS_LABEL, TXT)
        lab_with = en_markup("with L<sub>dist</sub>", FS_LABEL, TXT)
        num_no = en(f"{P['noL']} dB", FS_TITLE, WHITE, weight=BOLD)
        num_with = en(f"{P['full']} dB", FS_TITLE, WHITE, weight=BOLD)
        col1 = VGroup(lab_no, num_no).arrange(DOWN, buff=0.18)
        col2 = VGroup(lab_with, num_with).arrange(DOWN, buff=0.18)
        row = VGroup(col1, col2).arrange(RIGHT, buff=0.9)
        note1 = en("floaters show in the depth maps,", FS_SMALL, TXT)
        note2 = en("not in PSNR", FS_SMALL, TXT)
        notes = VGroup(note1, note2).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        body = VGroup(t_head, row, notes).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        card_f = SurroundingRectangle(body, buff=0.4, corner_radius=0.12).set_stroke(DIM, 2)
        card = VGroup(card_f, body)
        card.move_to([SAFE_LEFT + card.width / 2, 3.0 - card.height / 2, 0])
        uls = VGroup(Underline(num_no, color=WHITE, buff=0.06, stroke_width=3), Underline(num_with, color=WHITE, buff=0.06, stroke_width=3))
        pill_r = pill_on_frame(pill("Redrawn from", f"Table 2, p.{P['page']}"), card_f, UP, LEFT, inset=0.3)
        src = source_tag(PAPER_SRC + f"Table 2, p.{P['page']}")
        self.num("paper Table 2: No L_dist PSNR", f"facts.md Table 2 row B, column '{P['psnr_col']}'", P["noL"], P["noL"])
        self.num("paper Table 2: complete model PSNR", f"facts.md Table 2 row 'Our Complete Model', column '{P['psnr_col']}'", P["full"], P["full"])
        self.num("paper Table 2 page / scene", "facts.md heading '8.4 Table 2' / its 'on the ... scene' line",
                 f"p.{P['page']}, {P['scene']}", f"Table 2, p.{P['page']}; {P['scene']} scene")
        # ---- our reading card (left, bottom): one line
        rg = en_markup("w<sub>s</sub> = w / width", FS_SMALL, TXT)
        rf = SurroundingRectangle(rg, buff=0.4, corner_radius=0.12).set_stroke(DIM, 2)
        rcard = VGroup(rf, rg)
        rcard.move_to([SAFE_LEFT + rcard.width / 2, -2.55 + rcard.height / 2, 0])
        pill_o = pill_on_frame(pill("Our reading"), rf, UP, LEFT, inset=0.3)
        d4 = self.build_d4(D)
        # ---- timeline: the main card is complete within 1.5 s of the sentence start (the Eq. 15 labels of s08_04 keep >= 2.5 s)
        self.go("s08_05", 1.07)
        self.clear(0.15)
        self.go("s08_05", 1.22)
        self.play(FadeIn(card), FadeIn(uls), FadeIn(pill_r), FadeIn(src), run_time=0.25)
        self.reg(body, label="ablation card", card=True)
        self.reg(src)
        self.tlog("s08_05 ablation card fully visible")
        self.go("s08_05", 1.65)
        self.play(FadeIn(rcard), FadeIn(pill_o), run_time=0.4)
        self.reg(rg, label="our reading card", card=True)
        self.go("s08_05", 2.4)
        self.play(FadeIn(d4["frame"]), FadeIn(d4["pill"]), run_time=0.4)
        self.go("s08_05", 3.0)
        self.play(FadeIn(d4["cap_a"]), run_time=0.4)
        self.reg(d4["cap_a"], card=True, label="D4 result A")
        self.go("s08_05", 3.9)
        self.play(FadeIn(d4["cap_b"]), run_time=0.4)
        self.reg(d4["cap_b"], card=True, label="D4 result B")
        self.go("s08_05", 4.8)
        self.play(FadeIn(d4["foot1"]), run_time=0.45)
        self.reg(d4["foot1"], card=True, label="D4 grid disclosure")
        self.tlog("s08_05 D4 panel fully visible")
        # beat while the narration says "floaters show in the depth maps": a white underline is drawn under "depth maps" and the note turns white
        # (an unmistakable change; no still stretch in this sentence exceeds 5 s)
        w_dm = en("depth maps", FS_SMALL, TXT).width
        w_cm = en("depth maps,", FS_SMALL, TXT).width - w_dm
        xr = note1.get_right()[0] - w_cm
        ul_dm = Line([xr - w_dm, note1.get_bottom()[1] - 0.07, 0], [xr, note1.get_bottom()[1] - 0.07, 0], color=WHITE, stroke_width=3)
        self.go("s08_05", 9.4)
        self.play(note1.animate.set_color(WHITE), note2.animate.set_color(WHITE), Create(ul_dm), run_time=0.4)
        # ---- layout checks
        fr = d4["frame"]
        chk_all("s08_05 D4", [("D4 frame", fr), ("cap A", d4["cap_a"]),
                              ("cap B", d4["cap_b"]), ("foot 1", d4["foot1"]),
                              ("D4 pill", d4["pill"])],
                skip=[("D4 frame", "D4 pill")])
        chk_all("s08_05 left", [("ablation frame", card_f), ("headline", t_head), ("without label", lab_no), ("with label", lab_with),
                                ("number without", num_no), ("number with", num_with), ("underline without", uls[0]),
                                ("underline with", uls[1]), ("notes", notes), ("depth maps underline", ul_dm), ("Redrawn pill", pill_r), ("reading frame", rf),
                                ("reading text", rg), ("Our reading pill", pill_o)],
                skip=[("ablation frame", "Redrawn pill"), ("reading frame", "Our reading pill"),
                      ("number without", "underline without"), ("number with", "underline with"), ("notes", "depth maps underline")])
        chk2("s08_05 depth-maps underline vs line 2", ("depth maps underline", ul_dm), [("note line 2", note2)])
        chk2("s08_05 underlines", ("underline without", uls[0]), [("without label", lab_no)])
        chk2("s08_05 underlines", ("underline with", uls[1]), [("with label", lab_with)])
        chk_all("s08_05 columns", [("ablation card", card_f), ("reading card", rf), ("D4 frame", fr), ("source tag", src)])
        self.check_safe("s08_05")

    # ================================================================ s08_06  the 2 x 3 set-up grid
    def s06(self, D):
        if not (D["lams"] and D["ns"]):
            self.pending("s08_06", "C_amend/meta.json")
            return
        self.go("s08_06", 0.0)
        self.clear(0.35)
        ns, lams = D["ns"], D["lams"]
        fr = frame(12.7, 5.4, 0.0, 0.4)
        pill_i = pill_on_frame(pill("Illustration"), fr, UP, LEFT, inset=0.3)
        title = put_left(en("Experiment C · photos N × loss weight λ", FS_LABEL, TXT), -6.05, 2.5)
        colx = [-1.6, 1.5, 4.6]
        rowy = [0.35, -1.1]
        heads = [en(f"λ={lam_s(l)}", FS_BODY, LAM_COL[l]) for l in lams]
        for h, x in zip(heads, colx):
            h.move_to([x, 1.45, 0])
        rheads = [en(f"N = {n}", FS_BODY, TXT) for n in ns]
        for h, y in zip(rheads, rowy):
            put_left(h, -6.05, y)
        tiles = VGroup()
        for ri, n in enumerate(ns):
            for ci, l in enumerate(lams):
                t = RoundedRectangle(corner_radius=0.1, width=2.8, height=1.1).set_stroke(LAM_COL[l], 2).set_fill(LAM_COL[l], 0.18)
                t.move_to([colx[ci], rowy[ri], 0])
                tiles.add(t)
        seeds_t = put_right(en(f"{len(D['seeds'])} seeds each", FS_SMALL, DIM), 6.0, -2.0)
        note = put_left(en("our choice, not the paper's — except λ = 0.01", FS_LABEL, TXT), -6.05, -2.0)
        pill_p = pill("Paper", "p.7").move_to([colx[1], 2.0, 0])
        self.go("s08_06", 0.42)
        self.play(FadeIn(fr), FadeIn(pill_i), FadeIn(title), run_time=0.5)
        self.reg(title)
        self.go("s08_06", 1.0)
        self.play(FadeIn(rheads[0]), FadeIn(VGroup(*tiles[0:3])), FadeIn(seeds_t), run_time=0.5)
        self.reg(seeds_t, label="seeds each")
        self.go("s08_06", 2.1)
        self.play(FadeIn(rheads[1]), FadeIn(VGroup(*tiles[3:6])), run_time=0.5)
        self.reg(*rheads, label="row heads")
        self.go("s08_06", 3.0)
        self.play(FadeIn(heads[0]), FadeIn(note), run_time=0.4)
        self.reg(note, label="our-choice note")
        self.go("s08_06", 4.0)
        self.play(FadeIn(heads[1]), FadeIn(pill_p), run_time=0.45)
        self.go("s08_06", 5.0)
        self.play(FadeIn(heads[2]), run_time=0.4)
        self.reg(*heads, label="lambda heads")
        items = [("frame", fr), ("title", title), ("N = 10", rheads[0]), ("N = 120", rheads[1]), ("lambda 0", heads[0]),
                 ("lambda 0.01", heads[1]), ("lambda 0.1", heads[2]), ("note", note), ("seeds each", seeds_t),
                 ("Paper pill", pill_p), ("Illustration pill", pill_i)]
        items += [(f"tile {i}", t) for i, t in enumerate(tiles)]
        skip = [("frame", "Illustration pill")]
        chk_all("s08_06 grid", items, skip=skip)
        self.check_safe("s08_06")

    # ================================================================ s08_07  one ray's weights, floater mass shaded
    def s07(self, D):
        if D["prof"] is None or D["rays"] is None or D["J"].get("amendment") is None:
            self.pending("s08_07", "C_amend/ray_profiles.csv / rays.json")
            return
        n, lam, key = 120, 0.0, "fg"
        rows = D["prof"][(n, lam, key)]
        ray = D["rays"][key]
        ts = float(ray["t_star"])
        F_ray, X = floater_of_ray(rows, ts)
        s_star, s_front = s_of_t(ts), s_of_t(ts - X)
        print(f"[seg8] profile N={n} lam={lam_s(lam)} ray {key}: {len(rows)} probe intervals, t* = {ts:.4f}, X = {X:.4f}, "
              f"s(t*) = {s_star:.4f}, s(t*-X) = {s_front:.4f}, floater mass of this ray = {F_ray:.4f}, sum w = {sum(r[2] for r in rows):.6f}")
        self.go("s08_07", 0.0)
        self.clear(0.35)
        x0, x1, y0, sc = -5.7, 6.0, -1.45, 3.0
        px = lambda s_: x0 + (x1 - x0) * s_                                      # noqa: E731
        # the title IS the definition (the narration opens with it); the run details go in a small line
        title = put_left(en("floater mass = weight in front of the true surface", FS_LABEL, TXT), SAFE_LEFT, 3.0)
        small = put_left(en(f"one ray, N={n}, λ={lam_s(lam)}", FS_SMALL, DIM), SAFE_LEFT, 2.55)
        tag = kind_tag("Our experiment", f"seed {D['seeds'][0]}")
        xa = Line([x0, y0, 0], [x1, y0, 0], color=DIM, stroke_width=2)
        ya = Line([x0, y0, 0], [x0, y0 + 0.9 * sc + 0.15, 0], color=DIM, stroke_width=2)
        ticks, tlabs = VGroup(), VGroup()
        for t_ in (0.5, 1.0, 2.0):
            x = px(s_of_t(t_))
            ticks.add(Line([x, y0 - 0.08, 0], [x, y0 + 0.08, 0], color=DIM, stroke_width=2))
            tlabs.add(en(f"{t_:g}", FS_SMALL, DIM).move_to([x, y0 - 0.33, 0]))
        for v in (0.0, 0.5):
            ticks.add(Line([x0 - 0.08, y0 + v * sc, 0], [x0, y0 + v * sc, 0], color=DIM, stroke_width=2))
            tlabs.add(en(f"{v:g}", FS_SMALL, DIM).move_to([x0 - 0.32, y0 + v * sc, 0]))
        xt = put_left(en("t along the ray", FS_SMALL, DIM), x0, y0 - 0.75)
        edges = [px(r[0]) for r in rows] + [px(rows[-1][1])]
        prof = step_poly(edges, [r[2] * sc for r in rows], y0, WEIGHT_C, 0.9)
        top = y0 + 3.4
        shade = Rectangle(width=px(s_front) - x0, height=top - y0, stroke_width=0, fill_color=GREY_C, fill_opacity=0.2)
        shade.move_to([x0 + shade.width / 2, y0 + (top - y0) / 2, 0])
        sline = DashedLine([px(s_star), y0, 0], [px(s_star), top, 0], color=WHITE, stroke_width=2.5, dash_length=0.1).set_z_index(-1)
        slab = en(f"true surface t*={ts:.2f}", FS_LABEL, TXT).move_to([px(s_star), top + 0.35, 0])
        # the floater-mass cluster: probe intervals in front of the surface with visible weight
        cl = [r for r in rows if r[3] < ts - X and r[2] > 0.01]
        cx = px(mean([(r[0] + r[1]) / 2 for r in cl]))
        fm_lab = en(f"floater mass {F_ray:.2f}", FS_LABEL, TXT).move_to([cx, y0 + 1.1, 0])
        leader = Line([cx, fm_lab.get_bottom()[1] - 0.12, 0], [cx, y0 + max(r[2] for r in cl) * sc + 0.14, 0], color=DIM, stroke_width=1.5)
        self.num("ray profile: surface depth t*", "C_amend/rays.json: fg.t_star", ts, f"{ts:.2f}")
        self.num("ray profile: floater mass of this ray", "C_amend/ray_profiles.csv: sum of w with t_mid < t* - X (SPEC 1.5)", F_ray, f"{F_ray:.2f}")
        am = D["J"]["amendment"]
        foot = self.foot = put_left(en(f"C runs repeated after the {am['date']} amendment: corrected annealing ({int(am['anneal_steps']):,} steps)",
                                       FS_SMALL, DIM), SAFE_LEFT, -2.85)
        self.num("footnote: amendment date / annealing steps", "judgement.json: amendment.date, amendment.anneal_steps",
                 f"{am['date']}, {am['anneal_steps']}", f"{am['date']}, {int(am['anneal_steps']):,}")
        # title first (the definition is complete 0.9 s into the sentence), then axes, profile, surface, shading
        self.go("s08_07", 0.4)
        self.play(FadeIn(title), FadeIn(tag), run_time=0.5)
        self.reg(title, label="floater mass definition")
        self.go("s08_07", 1.3)
        self.play(FadeIn(small), FadeIn(xa), FadeIn(ya), FadeIn(ticks), FadeIn(tlabs), FadeIn(xt), run_time=0.45)
        self.reg(small, xt, label="profile small texts")
        self.reg(tlabs, label="profile tick labels")
        self.go("s08_07", 1.8)
        self.play(FadeIn(prof), run_time=0.6)
        self.go("s08_07", 2.6)
        self.play(Create(sline), FadeIn(slab), run_time=0.5)
        self.reg(slab)
        self.go("s08_07", 3.4)       # earlier: "floater mass 0.15" must stay >= 2.8 s before s08_08 clears (real timings)
        self.play(FadeIn(shade), FadeIn(fm_lab), FadeIn(leader), run_time=0.4)
        self.reg(fm_lab)
        self.go("s08_07", 5.0)
        self.play(FadeIn(foot), run_time=0.4)
        self.reg(foot, label="amendment footnote")
        items = [("title", title), ("small line", small), ("Our experiment tag", tag), ("x axis", xa), ("y axis", ya), ("ticks", ticks),
                 ("tick labels", tlabs), ("x title", xt), ("profile", prof), ("shade", shade), ("surface line", sline),
                 ("surface label", slab), ("floater label", fm_lab), ("leader", leader), ("footnote", foot)]
        skip = [("x axis", "ticks"), ("y axis", "ticks"), ("x axis", "y axis"), ("x axis", "profile"), ("x axis", "shade"), ("y axis", "profile"),
                ("ticks", "profile"), ("ticks", "shade"),
                ("y axis", "shade"), ("shade", "surface line"), ("x axis", "surface line"), ("shade", "profile"),
                ("shade", "floater label"), ("shade", "leader"), ("surface line", "profile"),
                ("floater label", "leader"), ("y axis", "tick labels"), ("x axis", "tick labels"), ("ticks", "tick labels"),
                ("shade", "x axis"), ("profile", "leader")]
        chk_all("s08_07", items, skip=skip)
        self.check_safe("s08_07")

    # ================================================================ shared: bar chart of floater mass
    def floater_chart(self, D, n, y0, scale, ymax, tick_vals, dec, dots=False):
        xs, x_ax, bw = [-4.9, -3.5, -2.1], -5.7, 1.2
        dot_dx, dot_r = (-0.52, -0.27, 0.30), 0.065            # beside the error bar, never on its cap (cap half-width 0.08)
        lams = D["lams"]
        axis = VGroup(Line([x_ax, y0, 0], [x_ax, y0 + (ymax + 0.04) * scale, 0], color=DIM, stroke_width=2),
                      Line([x_ax, y0, 0], [xs[-1] + 0.7, y0, 0], color=DIM, stroke_width=2))
        for v in tick_vals:
            axis.add(Line([x_ax - 0.07, y0 + v * scale, 0], [x_ax, y0 + v * scale, 0], color=DIM, stroke_width=2))
            axis.add(en(f"{v:g}", FS_SMALL, DIM).move_to([x_ax - 0.36, y0 + v * scale, 0]))
        bars, errs, vals, lamlab, dotg = VGroup(), VGroup(), VGroup(), VGroup(), VGroup()
        for l, x in zip(lams, xs):
            m, sd = M(D, n, l, "floater_front_mean"), SD(D, n, l, "floater_front_mean")
            bars.add(bar_rect(x, y0, bw, m * scale, LAM_COL[l]))
            errs.add(err_bar(x, y0 + max(m - sd, 0.0) * scale, y0 + (m + sd) * scale))
            top = y0 + (m + sd) * scale
            if dots:
                for k, s in enumerate(D["seeds"]):
                    v = D["fin"][(n, l, s)]["floater_front_mean"]
                    dotg.add(Dot([x + dot_dx[k], y0 + v * scale, 0], radius=dot_r, color=SEED_DOT).set_stroke(BG, 1.5))
                top = max(top, max(d.get_top()[1] for d in dotg[-len(D["seeds"]):]))
            vals.add(en(f"{m:.{dec}f}", FS_LABEL, TXT).move_to([x, top + 0.3, 0]))
            lamlab.add(en(f"λ={lam_s(l)}", FS_LABEL, LAM_COL[l]).move_to([x, y0 - 0.33, 0]))
            self.num(f"floater mass N={n} lam={lam_s(l)} (mean of {len(D['seeds'])} seeds)",
                     f"C_amend/final.csv: floater_front_mean (n_views={n}, lam={lam_s(l)}, mean)", m, f"{m:.{dec}f}")
            self.num(f"floater mass SD N={n} lam={lam_s(l)}", f"C_amend/final.csv: floater_front_mean (n_views={n}, lam={lam_s(l)}, sample SD)",
                     sd, "error bar")
        return dict(axis=axis, bars=bars, errs=errs, vals=vals, lams=lamlab, dots=dotg, xs=xs, y0=y0, scale=scale)

    def chart_checks(self, where, ch, extra=()):
        items = [("axis", ch["axis"]), ("bars", ch["bars"]), ("errors", ch["errs"]), ("values", ch["vals"]), ("lambda labels", ch["lams"])]
        items += list(extra)
        skip = [("axis", "bars"), ("axis", "lambda labels"), ("bars", "errors"), ("axis", "errors")]
        if len(ch["dots"]):
            skip += [("seed dots", "bars")]
            items.append(("seed dots", ch["dots"]))
        chk_all(where, items, skip=skip)
        for i in range(len(ch["vals"])):
            chk2(f"{where} value {i}", (f"value {i}", ch["vals"][i]), [(f"bar {i}", ch["bars"][i]), (f"error {i}", ch["errs"][i])])
            chk2(f"{where} lambda label {i}", (f"lambda label {i}", ch["lams"][i]), [(f"bar {i}", ch["bars"][i])], m=0.12)
        k = len(ch["dots"]) // max(len(ch["errs"]), 1)
        for i, d in enumerate(ch["dots"]):
            chk2(f"{where} seed dot {i}", (f"seed dot {i}", d), [(f"error {i // k}", ch["errs"][i // k])])
        for b in range(len(ch["dots"]) // k if len(ch["dots"]) else 0):
            chk(f"{where} seed dots of bar {b} (adjacent pairs)", [(f"dot {b}.{j}", ch["dots"][b * k + j]) for j in range(k)])

    # ================================================================ s08_08 .. s08_10  N = 10
    def s08_10(self, D):
        if D["fin"] is None or not D["lams"]:
            self.pending("s08_08", "C_amend/final.csv")
            return
        n, lams, seeds = 10, D["lams"], D["seeds"]
        J = D["J"].get("C", {})
        j10 = J.get("N10", {})
        # --- s08_08: only the tag, the title and the PSNR row (the narration is "test PSNR was near 13 dB")
        self.go("s08_08", 0.0)
        self.clear(0.35, keep=self.keep_foot())
        tag = kind_tag("Our experiment", f"{n} training photos")
        title = put_left(en(f"Experiment C · {n} photos", FS_LABEL, TXT), SAFE_LEFT, 3.0)
        ch = self.ch10 = self.floater_chart(D, n, -0.3, 2.0, 1.0, (0.0, 0.5, 1.0), 2)
        xs = ch["xs"]
        psnr_h = put_left(en("test PSNR (dB)", FS_SMALL, DIM), SAFE_LEFT, -1.08)
        psnr = VGroup(*[en(f"{M(D, n, l, 'psnr_all'):.2f}", FS_LABEL, TXT).move_to([x, -1.5, 0]) for l, x in zip(lams, xs)])
        for l in lams:
            self.num(f"test PSNR N={n} lam={lam_s(l)} (mean of {len(seeds)} seeds)", f"C_amend/final.csv: psnr_all (n_views={n}, lam={lam_s(l)}, mean) = summary.md",
                     M(D, n, l, "psnr_all"), f"{M(D, n, l, 'psnr_all'):.2f}")
        d1 = M(D, n, lams[1], "psnr_all") - M(D, n, lams[0], "psnr_all")
        xcheck("C.N10.dpsnr1_mean (shown)", d1, j10.get("dpsnr1_mean"))
        dps = put_left(en(f"ΔPSNR {sg(d1)} dB (λ={lam_s(lams[1])} vs {lam_s(lams[0])})", FS_SMALL, TXT), SAFE_LEFT, -1.95)
        self.num("N=10 ΔPSNR lam 0.01 vs 0", "C_amend/final.csv: psnr_all (mean over seeds, lam 0.01 minus lam 0) = judgement C.N10.dpsnr1_mean",
                 d1, f"{sg(d1)} dB")
        sub = put_left(en(f"floater mass · mean ± SD ({len(seeds)} seeds)", FS_SMALL, DIM), SAFE_LEFT, 2.52)
        view = D["meta"]["floater_view_n10"]
        icols = [3.25, 4.55, 5.85]
        IM = 1.1
        heads = VGroup(*[en(f"λ={lam_s(l)}", FS_SMALL, LAM_COL[l]).move_to([x, 2.65, 0]) for l, x in zip(lams, icols)])
        imgs = Group(*[image_mob(f"C_amend/recon/n{n}_lam{lam_s(l)}_view{view}.png", height=IM).move_to([x, 1.65, 0]) for l, x in zip(lams, icols)])
        cap1 = put_left(en(f"renders: view {view}, seed {seeds[0]}", FS_SMALL, DIM), 2.725, 0.75)
        self.go("s08_08", 0.4)
        self.play(FadeIn(tag), FadeIn(title), FadeIn(ch["lams"]), FadeIn(psnr_h), FadeIn(psnr), run_time=0.5)
        self.reg(title, label="N10 title")
        self.reg(ch["lams"], label="N10 lambda labels")
        self.reg(psnr_h, psnr, label="N10 PSNR row")
        # --- s08_09: the bars, the renders, the lambda = 0.1 note
        self.go("s08_09", 0.2)
        self.play(FadeIn(ch["axis"]), FadeIn(sub), run_time=0.4)
        self.reg(sub, label="N10 sub")
        self.reg(ch["axis"], label="N10 axis labels")
        self.go("s08_09", 0.7)
        self.play(*[GrowFromEdge(b, DOWN) for b in ch["bars"]], run_time=0.7)
        self.go("s08_09", 1.6)
        self.play(FadeIn(ch["errs"]), FadeIn(ch["vals"]), run_time=0.5)
        self.reg(ch["vals"], label="N10 value labels")
        self.go("s08_09", 2.4)
        self.play(FadeIn(imgs), FadeIn(heads), FadeIn(cap1), run_time=0.5)
        self.reg(heads, cap1, label="N10 image labels")
        # the lambda = 0.1 note, next to its bar (same size and colour as every other small label)
        F2 = M(D, n, lams[2], "floater_front_mean")
        mb = seed_vals(D, n, lams[2], "mass_behind")
        d0, d2 = M(D, n, lams[0], "fg_depth_rel_med"), M(D, n, lams[2], "fg_depth_rel_med")
        p2 = M(D, n, lams[2], "psnr_all")
        n0 = en(f"λ={lam_s(lams[2])}", FS_SMALL, LAM_COL[lams[2]], weight=BOLD)
        n3 = en("mass moved behind", FS_SMALL, TXT)
        n4 = en(f"the surface: {min(mb):.2f}–{max(mb):.2f}", FS_SMALL, TXT)
        n5 = en("foreground depth error", FS_SMALL, TXT)
        n6 = en(f"{d0:.2f} → {d2:.2f}", FS_SMALL, TXT)
        ng = VGroup(n0, n3, n4, n5, n6).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        nf = SurroundingRectangle(ng, buff=0.2, corner_radius=0.1).set_stroke(DIM, 1.5)
        note = VGroup(nf, ng)
        note.move_to([-1.2 + note.width / 2, 1.05, 0])
        self.num("N=10 lam 0.1: floater mass", "C_amend/final.csv: floater_front_mean (n_views=10, lam=0.1, mean) = judgement C.N10.F2_mean", F2, f"{F2:.2f}")
        self.num("N=10 lam 0.1: mass moved behind the surface", "C_amend/final.csv: mass_behind (n_views=10, lam=0.1, min / max over seeds)",
                 f"{min(mb)!r} .. {max(mb)!r}", f"{min(mb):.2f}–{max(mb):.2f}")
        self.num("N=10 foreground depth error lam 0 -> 0.1", "C_amend/final.csv: fg_depth_rel_med (n_views=10, mean over seeds)", f"{d0!r} -> {d2!r}",
                 f"{d0:.2f} → {d2:.2f}")
        self.go("s08_09", 3.2)
        self.play(FadeIn(note), run_time=0.5)
        self.reg(ng, label="N10 lambda 0.1 note", card=True)
        # --- s08_10: the pre-registered verdict (primary), our reading card, Delta PSNR
        prim = J.get("primary")
        if prim != j10.get("verdict"):
            print(f"MISMATCH C.primary {prim!r} is not C.N10.verdict {j10.get('verdict')!r}")
        vd = callout(f"floater verdict: {vtxt(prim)}")
        put_left(vd, 1.6, -0.8)
        self.num("N=10 verdict (primary)", "judgement.json: C.primary (= C.N10.verdict)", prim, f"floater verdict: {vtxt(prim)}")
        rt = en("10 photos: floater measure saturated (≈ 1.0)", FS_SMALL, TXT)
        rf = SurroundingRectangle(rt, buff=0.25, corner_radius=0.1).set_stroke(DIM, 2)
        rcard = VGroup(rf, rt)
        rcard.move_to([SAFE_RIGHT - rcard.width / 2, -2.15, 0])
        pill_o = pill_on_frame(pill("Our reading"), rf, UP, LEFT, inset=0.3)
        self.go("s08_09", 5.0)       # the verdict comes at the very end of s08_09 ("floater mass near 1.0 either way"): both cards then stay >= 4.3 s (real timings)
        self.play(FadeIn(vd), run_time=0.35)
        self.reg(vd[0], label="N10 verdict callout", card=True)
        self.go("s08_10", 0.0)
        self.play(FadeIn(rcard), FadeIn(pill_o), run_time=0.4)
        self.reg(rt, label="saturated reading card", card=True)
        self.tlog("s08_10 reading card fully visible")
        self.go("s08_10", 1.3)
        self.play(FadeIn(dps), run_time=0.4)
        self.reg(dps)
        # --- layout checks
        self.chart_checks("s08_09 chart", ch, extra=[("title", title), ("sub", sub), ("PSNR header", psnr_h), ("PSNR numbers", psnr),
                                                    ("delta line", dps), ("lambda 0.1 note", note), ("Our experiment tag", tag)])
        rc = [("image heads", heads), ("images", imgs), ("caption", cap1), ("verdict", vd),
              ("reading card", rf), ("Our reading pill", pill_o), ("Our experiment tag", tag), ("lambda 0.1 note", note)]
        if self.foot is not None:
            rc.append(("footnote", self.foot))
        chk_all("s08_10 right column", rc, skip=[("reading card", "Our reading pill")])
        chk_all("s08_10 note text", [("note frame", nf), ("lines", ng)], skip=[])
        chk2("s08_10 reading vs left", ("reading card", rf), [("delta line", dps), ("PSNR numbers", psnr), ("lambda labels", ch["lams"])])
        chk2("s08_10 verdict underline", ("verdict text", vd[0]), [("verdict underline", vd[1])], m=0.05, allow="underline sits under its own text")
        chk("s08_10 thumbnails (each adjacent pair)", [(f"render {i}", im) for i, im in enumerate(imgs)])
        chk("s08_10 thumbnail heads (each adjacent pair)", [(f"head {i}", h) for i, h in enumerate(heads)])
        print("[seg8] thumbnail extents x: " + ", ".join(f"{im.get_left()[0]:.3f}..{im.get_right()[0]:.3f}" for im in imgs) + f" (SAFE_RIGHT {SAFE_RIGHT:.2f})")
        chk2("s08_10 verdict vs left", ("verdict", vd), [("chart axis", ch["axis"]), ("bars", ch["bars"]), ("lambda labels", ch["lams"]),
                                                       ("PSNR numbers", psnr), ("delta line", dps), ("lambda 0.1 note", note)])
        self.check_safe("s08_10")

    # ================================================================ s08_11  N = 120
    def s11(self, D):
        if D["fin"] is None or not D["lams"] or D.get("bar_pct") is None:
            self.pending("s08_11", "C_amend/final.csv / SPEC.md bar")
            return
        n, lams, seeds = 120, D["lams"], D["seeds"]
        J = D["J"].get("C", {})
        j = J.get("N120", {})
        self.go("s08_11", 0.0)
        self.clear(0.35, keep=self.keep_foot())
        tag = kind_tag("Our experiment", f"{len(seeds)} seeds")
        title = put_left(en(f"Experiment C · {n} photos", FS_LABEL, TXT), SAFE_LEFT, 3.0)
        sub = put_left(en(f"floater mass · mean ± SD ({len(seeds)} seeds)", FS_SMALL, DIM), SAFE_LEFT, 2.52)
        ch = self.ch120 = self.floater_chart(D, n, -0.2, 2.4, 0.9, (0.0, 0.5), 3)
        F0, F1 = M(D, n, lams[0], "floater_front_mean"), M(D, n, lams[1], "floater_front_mean")
        rel = [(D["fin"][(n, lams[1], s)]["floater_front_mean"] - D["fin"][(n, lams[0], s)]["floater_front_mean"])
               / D["fin"][(n, lams[0], s)]["floater_front_mean"] for s in seeds]
        rel_mean = mean(rel)
        xcheck("C.N120.rel1_mean (shown)", rel_mean, j.get("rel1_mean"))
        bar_pct = D["bar_pct"]
        reached = rel_mean <= -bar_pct / 100.0
        sec = J.get("secondary")
        if sec != j.get("verdict"):
            print(f"MISMATCH C.secondary {sec!r} is not C.N120.verdict {j.get('verdict')!r}")
        if reached:
            print(f"MISMATCH N=120 mean change {100 * rel_mean:.2f}% reaches the {bar_pct}% bar: 'not reached' wording invalid")
        # the callout: result number and verdict in ONE style (white, bold, underlined), appearing in the same play
        c1 = en(f"λ: {lam_s(lams[0])} → {lam_s(lams[1])}", FS_LABEL, TXT)
        c2 = callout(f"{F0:.3f} → {F1:.3f} ({sg(100 * rel_mean, 0)}%)")
        c3 = callout(f"bar set in advance: −{bar_pct}%")
        c4 = callout(f"→ {'reached' if reached else 'not reached'}: {vtxt(sec)}")
        cg = VGroup(c1, c2, c3, c4).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        cg.move_to([0.5 + cg.width / 2, 1.2, 0])
        per = put_left(en("per seed: " + " ".join(f"{sg(100 * r_, 1)}%" for r_ in rel), FS_LABEL, TXT), 0.5, cg.get_bottom()[1] - 0.45)
        dps_seed = [D["fin"][(n, lams[1], s)]["psnr_all"] - D["fin"][(n, lams[0], s)]["psnr_all"] for s in seeds]
        dps_mean = mean(dps_seed)
        xcheck("C.N120.dpsnr1_mean (shown)", dps_mean, j.get("dpsnr1_mean"))
        dps = put_left(en(f"ΔPSNR {sg(dps_mean)} dB (seeds " + " / ".join(sg(x) for x in dps_seed) + ")",
                          FS_SMALL, TXT), SAFE_LEFT, -1.95)
        self.num("N=120 floater mass lam 0 -> 0.01", "C_amend/final.csv: floater_front_mean (n_views=120, mean over seeds) = judgement C.N120.F0_mean / F1_mean",
                 f"{F0!r} -> {F1!r}", f"{F0:.3f} → {F1:.3f}")
        self.num("N=120 relative change lam 0.01 vs 0", "C_amend/final.csv: mean over seeds of (F1-F0)/F0 = judgement C.N120.rel1_mean", rel_mean,
                 f"{sg(100 * rel_mean, 0)}%")
        self.num("N=120 per-seed relative change", "C_amend/final.csv: (F1-F0)/F0 per seed = judgement C.N120.rel1_per_seed", rel,
                 " / ".join(f"{sg(100 * r_, 1)}%" for r_ in rel))
        self.num("the pre-registered bar", "SPEC.md section 4: partly = rel1_mean <= -0.10 (parsed at load into bar_pct)", bar_pct, f"−{bar_pct}%")
        self.num("N=120 verdict (secondary)", "judgement.json: C.secondary (= C.N120.verdict); 'not reached' = rel1_mean > -bar", sec,
                 f"→ {'reached' if reached else 'not reached'}: {vtxt(sec)}")
        self.num("N=120 ΔPSNR lam 0.01 vs 0", "C_amend/final.csv: psnr_all (mean / per seed) = judgement C.N120.dpsnr1_mean",
                 f"{dps_mean!r}; {dps_seed!r}", f"{sg(dps_mean)} dB; " + " / ".join(sg(x) for x in dps_seed))
        self.go("s08_11", 0.45)
        self.play(FadeIn(tag), FadeIn(title), FadeIn(sub), FadeIn(ch["axis"]), run_time=0.5)
        self.reg(title, sub, label="N120 titles")
        self.reg(ch["axis"], label="N120 axis labels")
        self.go("s08_11", 1.1)
        self.play(*[GrowFromEdge(b, DOWN) for b in ch["bars"]], FadeIn(ch["lams"]), run_time=0.8)   # lambda labels arrive with the bars they name
        self.reg(ch["lams"], label="N120 lambda labels")
        self.go("s08_11", 2.2)
        self.play(FadeIn(ch["errs"]), FadeIn(ch["vals"]), run_time=0.5)
        self.reg(ch["vals"], label="N120 value labels")
        self.go("s08_11", 4.0)
        self.play(FadeIn(cg), run_time=0.5)
        self.reg(c1, c2[0], c3[0], c4[0], label="N120 callout (-9% and its verdict)", card=True)
        self.go("s08_11", 5.0)
        self.play(FadeIn(per), run_time=0.45)
        self.reg(per)
        self.go("s08_11", 5.9)
        self.play(FadeIn(dps), run_time=0.45)
        self.reg(dps)
        self.chart_checks("s08_11 chart", ch, extra=[("title", title), ("sub", sub), ("delta line", dps), ("Our experiment tag", tag),
                                                    ("callout", cg), ("per seed", per)])
        for nm, c in (("c2", c2), ("c3", c3), ("c4", c4)):
            chk2(f"s08_11 callout text {nm}", (f"{nm} text", c[0]), [(f"{nm} underline", c[1])], m=0.05, allow="underline sits under its own text")
        chk2("s08_11 callout lines", ("callout line 1", c1), [("c2", c2), ("c3", c3)])
        chk2("s08_11 callout lines", ("c2", c2), [("c3", c3), ("c4", c4)])
        chk2("s08_11 callout lines", ("c3", c3), [("c4", c4)])
        chk2("s08_11 callout", ("callout", cg), [("sub", sub), ("tag", tag), ("title", title)])
        self.check_safe("s08_11")

    # ================================================================ s08_12  loss value per ray
    def s12(self, D):
        if D["fin"] is None or not D["lams"]:
            self.pending("s08_12", "C_amend/final.csv")
            return
        lams, seeds = D["lams"], D["seeds"]
        J = D["J"].get("C", {})
        self.go("s08_12", 0.0)
        self.clear(0.35, keep=self.keep_foot())
        tag = kind_tag("Our experiment", f"mean of {len(seeds)} seeds")
        title = put_left(en("Experiment C · loss per ray (Eq. 15)", FS_LABEL, TXT), SAFE_LEFT, 3.0)
        leg = VGroup(*[VGroup(Square(0.18).set_stroke(width=0).set_fill(LAM_COL[l], 1), en(f"λ={lam_s(l)}", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12)
                       for l in lams[:2]]).arrange(RIGHT, buff=0.5)
        put_left(leg, SAFE_LEFT, 2.45)
        # what the 63% / 36% are NOT: the verdicts of the floater test (read from judgement.json)
        prim, sec = J.get("primary"), J.get("secondary")
        w2 = f"both floater verdicts: {vtxt(prim)}" if prim == sec else f"floater verdicts: {vtxt(prim)} / {vtxt(sec)}"
        wl1 = en("loss value, not the floater test —", FS_LABEL, WHITE, weight=BOLD)
        wl2 = en(w2, FS_LABEL, WHITE, weight=BOLD)
        wul = Underline(wl2, color=WHITE, buff=0.06, stroke_width=3)
        warn = VGroup(wl1, wl2).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        warn.move_to([-2.2 + warn.width / 2, 2.2, 0])
        wul.become(Underline(wl2, color=WHITE, buff=0.06, stroke_width=3))
        self.num("s08_12 warning line: floater verdicts", "judgement.json: C.primary, C.secondary", f"{prim!r}, {sec!r}", w2)
        BX0, BL = -4.4, 5.0
        rows_y = {10: (1.0, 0.45), 120: (-1.0, -1.55)}
        blocks, callouts = {}, {}
        for n in (10, 120):
            d0, d1 = M(D, n, lams[0], "dist15_mean"), M(D, n, lams[1], "dist15_mean")
            ratio = d1 / d0
            low = round(100 * (1 - ratio))
            j = J.get(f"N{n}", {})
            xcheck(f"C.N{n}.dist15_ratio (shown as {low}% lower)", ratio, j.get("dist15_ratio"))
            ya, yb = rows_y[n]
            lab = en(f"{n} photos", FS_LABEL, TXT)
            put_left(lab, SAFE_LEFT, (ya + yb) / 2)
            ba = Rectangle(width=BL, height=0.42).set_stroke(LAM_COL[lams[0]], 1.5).set_fill(LAM_COL[lams[0]], 0.85)
            bb = Rectangle(width=BL * ratio, height=0.42).set_stroke(LAM_COL[lams[1]], 1.5).set_fill(LAM_COL[lams[1]], 0.85)
            ba.move_to([BX0 + BL / 2, ya, 0])
            bb.move_to([BX0 + BL * ratio / 2, yb, 0])
            # one more significant digit than before: 0.00341 -> 0.00220 (N = 120), 0.0826 -> 0.0301 (N = 10)
            dec = 2 - math.floor(math.log10(d0))
            va = put_left(en(f"{d0:.{dec}f}", FS_SMALL, TXT), BX0 + BL + 0.15, ya)
            vb = put_left(en(f"{d1:.{dec}f}", FS_SMALL, TXT), BX0 + BL * ratio + 0.15, yb)
            c = en(f"{low}% lower", FS_LABEL, TXT)
            put_left(c, 2.3, (ya + yb) / 2)
            blocks[n] = dict(lab=lab, ba=ba, bb=bb, va=va, vb=vb)
            callouts[n] = c
            self.num(f"loss value per ray N={n} lam {lam_s(lams[0])} -> {lam_s(lams[1])}", f"C_amend/final.csv: dist15_mean (n_views={n}, mean over seeds) = Eq. 15",
                     f"{d0!r} -> {d1!r}", f"{d0:.{dec}f} → {d1:.{dec}f}")
            self.num(f"N={n} loss value lower by", f"C_amend/final.csv: 1 - dist15_mean(lam 0.01) / dist15_mean(lam 0) = judgement C.N{n}.dist15_ratio",
                     1 - ratio, f"{low}% (unrounded {100 * (1 - ratio):.2f}%)")
        note = put_left(en("row bars scaled to λ=0 · % from unrounded values", FS_SMALL, DIM), SAFE_LEFT, -2.25)
        self.go("s08_12", 0.45)
        self.play(FadeIn(tag), FadeIn(title), FadeIn(leg), run_time=0.5)
        self.reg(title, leg, label="s08_12 titles")
        self.go("s08_12", 1.1)
        self.play(FadeIn(warn), FadeIn(wul), run_time=0.45)
        self.reg(wl1, wl2, label="s08_12 warning (white bold)", card=True)
        for n, t_row, t_call in ((10, 2.3, 4.6), (120, 6.8, 8.1)):
            b = blocks[n]
            self.go("s08_12", t_row)
            self.play(FadeIn(b["lab"]), GrowFromEdge(b["ba"], LEFT), GrowFromEdge(b["bb"], LEFT), run_time=0.7)
            self.play(FadeIn(b["va"]), FadeIn(b["vb"]), run_time=0.3)
            self.reg(b["lab"], b["va"], b["vb"], label=f"s08_12 row N={n}")
            self.go("s08_12", t_call)
            self.play(FadeIn(callouts[n]), run_time=0.45)
            self.reg(callouts[n], label=f"{n} photos callout")
            if n == 10:
                self.go("s08_12", 6.3)
                self.play(FadeIn(note), run_time=0.4)
                self.reg(note)
        items = [("title", title), ("legend", leg), ("note", note), ("tag", tag), ("warning", warn)]
        for n, b in blocks.items():
            items += [(f"label {n}", b["lab"]), (f"bar a {n}", b["ba"]), (f"bar b {n}", b["bb"]), (f"value a {n}", b["va"]),
                      (f"value b {n}", b["vb"]), (f"callout {n}", callouts[n])]
        skip = [(f"label {n}", f"bar a {n}") for n in blocks]
        chk_all("s08_12", items, skip=skip)
        chk2("s08_12 warning underline", ("warning text", wl2), [("warning underline", wul)], m=0.05, allow="underline sits under its own text")
        chk2("s08_12 warning vs rows", ("warning underline", wul), [("bar a 10", blocks[10]["ba"]), ("value a 10", blocks[10]["va"]),
                                                                   ("callout 10", callouts[10])])
        self.check_safe("s08_12")

    # ================================================================ s08_13  lambda = 0.1 at N = 120
    def s13(self, D):
        if D["fin"] is None or not D["lams"]:
            self.pending("s08_13", "C_amend/final.csv")
            return
        n, lams, seeds = 120, D["lams"], D["seeds"]
        j = D["J"].get("C", {}).get("N120", {})
        self.go("s08_13", 0.0)
        self.clear(0.35, keep=self.keep_foot())
        tag = kind_tag("Our experiment", f"{len(seeds)} seeds")
        title = put_left(en(f"Experiment C · {n} photos · floater mass", FS_LABEL, TXT), SAFE_LEFT, 3.0)
        sub = put_left(en("dots: each seed", FS_SMALL, DIM), SAFE_LEFT, 2.52)
        ch = self.floater_chart(D, n, -0.2, 2.4, 0.9, (0.0, 0.5), 3, dots=True)
        l2, l0 = lams[2], lams[0]
        F = seed_vals(D, n, l2, "floater_front_mean")
        P2, P0 = seed_vals(D, n, l2, "psnr_all"), seed_vals(D, n, l0, "psnr_all")
        dP = [a - b for a, b in zip(P2, P0)]
        mean_d = mean(dP)
        xcheck("C.N120.dpsnr2_mean (shown)", mean_d, j.get("dpsnr2_mean"))
        # per-seed table (right)
        px0 = 0.35
        cx = [px0 + 0.7, px0 + 2.55, px0 + 4.1]
        heads = VGroup(*[en(t, FS_SMALL, DIM).move_to([x, 1.95, 0]) for x, t in zip(cx, (f"λ={lam_s(l2)}: seed", "floater", "ΔPSNR vs λ=0"))])
        trs = VGroup()
        for i, s in enumerate(seeds):
            y = 1.45 - 0.5 * i
            trs.add(VGroup(en(str(s), FS_LABEL, TXT).move_to([cx[0], y, 0]), en(f"{F[i]:.2f}", FS_LABEL, TXT).move_to([cx[1], y, 0]),
                           en(sg(dP[i]), FS_LABEL, TXT).move_to([cx[2], y, 0])))
            self.num(f"seed {s}: floater mass lam {lam_s(l2)}", f"C_amend/final.csv: floater_front_mean (n_views=120, lam=0.1, seed={s})", F[i], f"{F[i]:.2f}")
            self.num(f"seed {s}: PSNR change vs lam 0", f"C_amend/final.csv: psnr_all (lam 0.1 minus lam 0, seed={s})", dP[i], sg(dP[i]))
        # "much worse" = a PSNR change worse than -1 dB (the same 1 dB used elsewhere in the episode as the 'big' PSNR step)
        BAD_DB = -1.0
        bad = [s for s, d in zip(seeds, dP) if d < BAD_DB]
        ok = [(s, d) for s, d in zip(seeds, dP) if d >= BAD_DB]
        print(f"[seg8] s08_13 'much worse' = seeds whose PSNR change (lam 0.1 minus lam 0) is below {BAD_DB} dB: {bad} of {seeds}; others {ok}")
        if len(bad) != 2:
            print(f"MISMATCH s08_13: {len(bad)} seeds are much worse, the narration says two")
        c2 = callout(f"mean ΔPSNR {sg(mean_d)} dB")
        c3 = callout(f"{len(bad)} of {len(seeds)} seeds much worse")
        c4 = callout("; ".join(f"seed {s}: {sg(d)} dB" for s, d in ok) if ok else "no seed is close to λ = 0")
        cg = VGroup(c2, c3, c4).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        cg.move_to([px0 + cg.width / 2, -1.1, 0])
        m0, m2 = M(D, n, l0, "psnr_all"), M(D, n, l2, "psnr_all")
        self.num("N=120 PSNR change lam 0.1 vs 0, mean", "C_amend/final.csv: psnr_all (mean over seeds, lam 0.1 minus lam 0) = judgement C.N120.dpsnr2_mean",
                 mean_d, f"{sg(mean_d)} dB")
        self.num("N=120 seeds much worse (PSNR change < -1 dB)", "C_amend/final.csv: psnr_all (lam 0.1 minus lam 0), count per seed", f"{bad}",
                 f"{len(bad)} of {len(seeds)} seeds much worse")
        self.num("N=120 seed that held up: PSNR change", "C_amend/final.csv: psnr_all (lam 0.1 minus lam 0) of the seeds not below -1 dB", f"{ok}",
                 "; ".join(f"seed {s}: {sg(d)} dB" for s, d in ok))
        self.num("N=120 PSNR lam 0 -> 0.1, means (not on screen)", "C_amend/final.csv: psnr_all (n_views=120, mean over seeds) = summary.md", f"{m0!r} -> {m2!r}",
                 f"{m0:.2f} → {m2:.2f}")
        # the table and the callout come early: both stay >= 4.5 s before the segment ends
        self.go("s08_13", 0.4)
        self.play(FadeIn(tag), FadeIn(title), FadeIn(sub), FadeIn(ch["axis"]), FadeIn(ch["lams"]), *[GrowFromEdge(b, DOWN) for b in ch["bars"]], run_time=0.6)
        self.reg(title, sub, label="s08_13 titles")
        self.reg(ch["axis"], label="s08_13 axis labels")
        self.reg(ch["lams"], label="s08_13 lambda labels")
        self.go("s08_13", 1.1)
        self.play(FadeIn(ch["errs"]), FadeIn(ch["vals"]), FadeIn(ch["dots"]), run_time=0.4)
        self.reg(ch["vals"], label="s08_13 value labels")
        self.go("s08_13", 1.5)
        self.play(FadeIn(heads), FadeIn(trs), run_time=0.4)
        self.reg(heads, trs, label="per-seed table", card=True)
        self.go("s08_13", 2.0)
        self.play(FadeIn(cg), run_time=0.4)
        self.reg(c2[0], c3[0], c4[0], label="PSNR callout (mean and seeds)", card=True)
        self.tlog("s08_13 per-seed table and PSNR callout fully visible")
        # "two seeds much worse": those seeds' dPSNR cells turn white and get a white underline (breaks the 5 s segment-end stillness)
        bad_i = [i for i, d in enumerate(dP) if d < BAD_DB]
        uls13 = VGroup(*[Underline(trs[i][2], color=WHITE, buff=0.06, stroke_width=3) for i in bad_i])
        self.go("s08_13", 5.0)
        self.play(*[trs[i][2].animate.set_color(WHITE) for i in bad_i], *[Create(u) for u in uls13], run_time=0.4)
        for k, u in zip(bad_i, uls13):
            chk2(f"s08_13 uls13 seed {k}", (f"uls13 {k}", u), [(f"cell {k} text", trs[k][2])], m=0.05, allow="underline sits under its own text")
            chk2(f"s08_13 uls13 seed {k}", (f"uls13 {k}", u), [(f"row {j}", trs[j]) for j in range(len(trs)) if j != k])
            chk2(f"s08_13 uls13 seed {k}", (f"uls13 {k}", u), [("PSNR callout", cg), ("table heads", heads)])
        self.chart_checks("s08_13 chart", ch, extra=[("title", title), ("sub", sub), ("Our experiment tag", tag), ("table heads", heads), ("table rows", trs), ("PSNR callout", cg)])
        chk2("s08_13 table", ("table heads", heads), [("title", title), ("tag", tag)])
        chk2("s08_13 table", ("table heads", heads), [("table rows", trs)])
        chk("s08_13 rows", [(f"row {i}", r) for i, r in enumerate(trs)])
        chk2("s08_13 callout", ("PSNR callout", cg), [("table rows", trs), ("chart axis", ch["axis"]), ("lambda labels", ch["lams"])])
        if self.foot is not None:
            chk2("s08_13 callout vs footnote", ("PSNR callout", cg), [("footnote", self.foot)])
        for nm, c in (("c2", c2), ("c3", c3), ("c4", c4)):
            chk2(f"s08_13 callout text {nm}", (f"{nm} text", c[0]), [(f"{nm} underline", c[1])], m=0.05, allow="underline sits under its own text")
        chk2("s08_13 callout lines", ("c2", c2), [("c3", c3), ("c4", c4)])
        chk2("s08_13 callout lines", ("c3", c3), [("c4", c4)])
        self.check_safe("s08_13")
