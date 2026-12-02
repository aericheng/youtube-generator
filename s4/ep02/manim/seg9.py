"""Segment 9: limits (s9_01 .. s9_07).

    python render.py 9 [--draft]

Four limit cards (s9_01 .. s9_03), our experiment D on the segment-4 C3 ray (s9_04 .. s9_06) and
"What our code leaves out" (s9_07).

* Paper numbers are the named constants below, each with its facts.md line; 800 x 800 x 256 is multiplied
  here (Computed).  Card 2's bars are redrawn from NeRF Table 2 (p.14; text p.13).
* Card 2, lower row = our experiment B.  Wording from judgement.json "B_breaks" (SPEC threshold 5):
  True -> "ours, 3 photos: breaks"; False -> "ours: 3 photos X dB vs 100 photos Y dB" (X, Y = B/summary.csv
  final_psnr_mean, n_views 3 / 100, 1 decimal); missing / null -> the numbers layout with pending boxes.
  SPEC threshold 5 is recomputed from B/summary.csv and compared (MISMATCH on disagreement).
* Experiment D: the same box-face ray, files and zoom window as segment 4 (seg4.load_c3, C3_ZOOM_HALF):
  final w profile, true surface, "front mass" band (t < gt_depth - FRONT_MARGIN), markers from
  judgement.json C3_rays[name] (exp_depth = diamond, med_depth = triangle; SPEC threshold 12).
  The judged numbers (median over the fixed pixel subset) come from judgement.json "D" and are shown in
  their own box.  The title card follows judgement.json D_branch / D_sign (6 variants; undecided -> the
  neutral (c) title).  D/bias.csv is re-judged here (SPEC threshold 6 + 15(b)) and compared.
* s9_06 is optional: played only when the timeline has it.

Every missing input prints MISSING-DATA and is drawn as a pending_box; every failed cross-check prints
MISMATCH.  Layout tests: env EP02_EXP_DIR=<folder outside exp/> (common.py).
Importing this module has no side effects (no file access, no prints).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

from common import *  # noqa: F401,F403
from seg4 import (C3_ZOOM_HALF, C3_ZOOM_MIN_SAMPLES, COL_T, COL_W, _read_csv_cols, c3_gap_text,  # noqa: F401
                  clip_polyline, decimals_for, load_c3, nice_step)

# ====================================================================== paper numbers (facts.md)
# NeRF Table 2, p.14, rows 5 / 6 / 9: PSNR (dB), mean of the 8 realistic synthetic scenes
# (facts.md §8.4 lines 221, 222, 225; pdftotext -layout -f 14 -l 14 paper-nerf.pdf, rows 5), 6), 9))
NERF_FEW_IMAGES = ((25, "27.78"),      # row 5 "Far Fewer Images" (line 221)
                   (50, "29.79"),      # row 6 "Fewer Images" (line 222)
                   (100, "31.01"))     # row 9 "Complete Model" (line 225)
# NeRF p.13 §6.4: "...using only 25 input images still exceeds NV, SRN, and LLFF across all metrics when they
# are provided with 100 images" (facts.md line 228)
NERF_FEW_BEATS = ("NV", "SRN", "LLFF")
# NeRF App. A "Rendering Details", p.17-18 (facts.md §6.2 lines 152-153)
NERF_QUERIES_M = (150, 200)            # "between 150 and 200 million network queries per rendered image" (152)
NERF_SEC_PER_FRAME = 30                # "On an NVIDIA V100, this takes approximately 30 seconds per frame" (153)
NERF_GPU = "V100"                      # (line 153)
NERF_SYN_RES = (800, 800)              # realistic synthetic images, p.9 §6.1 (facts.md line 174)
NERF_QUERIES_PER_RAY = 256             # 64 coarse + 192 fine, p.17 (facts.md line 136)
# Instant-NGP Table 2, p.10, column "Materials" (PSNR, dB) (facts.md §9.5 lines 301-303)
NGP_MAT_HASH_5MIN = "29.78"            # "Ours: Hash (5 min)" (line 301)
NGP_MAT_MIPNERF = "30.71"              # "mip-NeRF (~hours)" (line 302)
NGP_MAT_NSVF = "32.68"                 # "NSVF (~hours)" (line 303)
# attribution to the small MLP: NGP p.10 §5.4 (facts.md line 311)

# ====================================================================== computed numbers
NERF_SYN_QUERIES = NERF_SYN_RES[0] * NERF_SYN_RES[1] * NERF_QUERIES_PER_RAY       # 163 840 000
assert NERF_SYN_QUERIES == 163_840_000
assert NERF_QUERIES_M[0] * 10 ** 6 <= NERF_SYN_QUERIES <= NERF_QUERIES_M[1] * 10 ** 6
COMPUTED_TXT = (f"{NERF_SYN_RES[0]} × {NERF_SYN_RES[1]} × {NERF_QUERIES_PER_RAY} = "
                f"{NERF_SYN_QUERIES / 1e6:.2f} M")

# ====================================================================== experiment settings (exp/SPEC.md)
B_SUMMARY = "B/summary.csv"
B_MARGIN_DB = 10.0          # SPEC threshold 5: n = 3 and n = 5 both more than 10 dB below n = 100
FRONT_MARGIN = 0.02         # SPEC experiment D: "front_mass" = weight more than 0.02 in front of the GT depth
D_SEL = dict(model="hash_T19", train_samples="128", eval_samples="2048")   # SPEC threshold 6 judging group
D_ACC_FULL = 0.99           # SPEC threshold 6: acc_med >= 0.99
D_BIAS_SD = 2.0             # "biased": |mean| > 2 x sample std ...
D_BIAS_DELTA = 0.1          # ... and > 0.1 x mean_delta
TREND_S = ("64", "128", "256")   # SPEC threshold 6: training samples per ray compared for the gap trend
SMALL_OFFSET = 0.0005       # |offset| below this would print as "+0.000": shown as "|offset| < 0.001"
TOL = 1e-6                  # cross-check tolerance (same numbers read twice)

D_TITLES = {   # (D_branch, D_sign) -> title card (outline §9 "畫面"; script s9_05 "visual")
    ("a", -1): "Expected depth is pulled toward the camera by a thin spread of weight in front of the surface",
    ("a", 1): "Expected depth is pulled away from the camera by a thin spread of weight behind the surface",
    ("a_prime", -1): "Expected depth comes up short because the ray is not fully blocked",
    ("b", -1): "Predicted surface sits in front of the true one",
    ("b", 1): "Predicted surface sits behind the true one",
    ("c", None): "Expected depth: the offsets we measured",
}
# which judged row the narration of each branch is about (emphasised with a white underline), and the
# offset that is also said as "about N sampling gaps" (script s9_05 placeholders)
D_FOCUS = {"a": ("expn", True), "a_prime": ("exp", False), "b": ("med", True), "c": (None, False)}
# rows of the judged box per branch: only what that branch's s9_05 sentence says
D_BOX_ROWS = {"a": ("expn", "med"), "a_prime": ("exp", "expn"), "b": ("med", "expn"), "c": ("exp", "expn", "med")}

# ====================================================================== layout
CARD_FILL = "#161616"
COL_EXP = PINK              # expected-depth diamond (not one of the episode's fixed quantity colours)
CARD_W = SAFE_RIGHT - SAFE_LEFT
ICON_CX = SAFE_LEFT + 0.62
TEXT_X0 = SAFE_LEFT + 1.3
CARD_PAD = 0.14
CARD_GAP = 0.15
BAR_AXIS = (25, 32)         # bar axis in dB (starts at 25: written on screen)
BAR_LEN = 3.0
# D plot (same zoom window as segment 4, smaller frame: the judged numbers need the right column and the
# whole-ray inset with its front-mass numbers needs the left column)
AX_X0, AX_Y0, AX_W, AX_H = -1.75, -1.35, 3.4, 2.85
INSET_R = -2.75             # whole-ray inset column: x from SAFE_LEFT to INSET_R
INSET_YMAX = 0.05           # inset y axis (cumulative weight from the camera) clipped here, so the front ~0.03 shows
INSET_H = 1.05             # tall enough for the two-line zoom label above the arrow
BOX_X0 = 2.0                # judged-numbers box: x from BOX_X0 to SAFE_RIGHT
TITLE_TOP = 3.1             # D title slot (under the top-right kind tag)


# ====================================================================== small helpers
def fmt_signed(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "−")


def fmt_offset(v):
    """Signed 3-decimal offset; a value that would round to ±0.000 is written as its size bound instead."""
    return "|offset| < 0.001" if abs(v) < SMALL_OFFSET else fmt_signed(v)


def inside(where, frame, named, pad=0.08):
    """Each named mobject must sit inside the card frame with ``pad`` to spare (text touching the border)."""
    fl, fr_, fb_, ft = frame.get_left()[0], frame.get_right()[0], frame.get_bottom()[1], frame.get_top()[1]
    for name, m in named:
        if (m.get_left()[0] < fl + pad or m.get_right()[0] > fr_ - pad or m.get_bottom()[1] < fb_ + pad
                or m.get_top()[1] > ft - pad):
            print(f"OVERLAP {where}: {name} [{m.get_left()[0]:.2f}, {m.get_right()[0]:.2f}] x "
                  f"[{m.get_bottom()[1]:.2f}, {m.get_top()[1]:.2f}] touches the card frame")


def wc(*texts):
    """Reading load: words and numbers (each counts as one) in the given on-screen strings."""
    return sum(len(re.findall(r"[A-Za-z]+|\d[\d.,]*[kM]?", t)) for t in texts)


def wrap(text, size, color, max_w, **kw):
    """Greedy word wrap into a left-aligned VGroup of Text lines no wider than max_w."""
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if cur and en(t, size, color, **kw).width > max_w:
            lines.append(cur)
            cur = w_
        else:
            cur = t
    if cur:
        lines.append(cur)
    return VGroup(*[en(s, size, color, **kw) for s in lines]).arrange(DOWN, buff=0.1, aligned_edge=LEFT)


def put_left(m, x, y_top):
    m.move_to([x + m.width / 2, y_top - m.height / 2, 0])
    return m


def card_frame(top, height):
    r = RoundedRectangle(corner_radius=0.12, width=CARD_W, height=height)
    r.set_stroke(GREY_B, 1.5, opacity=0.8).set_fill(CARD_FILL, 1)
    r.move_to([(SAFE_LEFT + SAFE_RIGHT) / 2, top - height / 2, 0])
    return r


def veil_over(frame, opacity=0.45):
    """Background-coloured sheet over a card: dims it without touching the icons' hidden fills."""
    r = Rectangle(width=frame.width, height=frame.height).set_stroke(width=0).set_fill(BG, opacity)
    return r.move_to(frame).set_z_index(10)


def read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"[seg9] unreadable {p}: {e}")
        return None


def read_rows(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ====================================================================== icons (Manim shapes only)
def icon_camera_net():
    body = RoundedRectangle(corner_radius=0.05, width=0.46, height=0.3).set_stroke(GREY_A, 2.5)
    lens = Circle(radius=0.085).set_stroke(GREY_A, 2.5).move_to(body)
    bump = Rectangle(width=0.14, height=0.06).set_stroke(GREY_A, 2.5)
    bump.next_to(body, UP, buff=0).shift(LEFT * 0.1)
    q = en("?", FS_LABEL, WHITE, weight=BOLD).next_to(body, RIGHT, buff=0.06).shift(UP * 0.1)
    cam = VGroup(body, lens, bump, q)
    box = RoundedRectangle(corner_radius=0.06, width=0.5, height=0.42).set_stroke(GREY_B, 2.5)
    cube = Square(0.15).set_stroke(GREY_A, 2).move_to(box).shift(LEFT * 0.09 + DOWN * 0.05)
    ball = Circle(radius=0.07).set_stroke(GREY_A, 2).move_to(box).shift(RIGHT * 0.11 + UP * 0.06)
    net = VGroup(box, cube, ball)
    return VGroup(cam, net).arrange(DOWN, buff=0.1)


def icon_photos():
    g = VGroup()
    for k in range(3):
        r = Rectangle(width=0.56, height=0.42).set_stroke(GREY_A, 2).set_fill(CARD_FILL, 1)
        r.shift((2 - k) * np.array([0.09, 0.09, 0]))
        g.add(r)
    front = g[-1]
    hill = Polygon(front.get_corner(DL) + RIGHT * 0.05 + UP * 0.04, front.get_center() + DOWN * 0.02,
                   front.get_corner(DR) + LEFT * 0.05 + UP * 0.04).set_stroke(GREY_B, 2)
    sun = Circle(radius=0.045).set_stroke(GREY_B, 2).move_to(front.get_corner(UR) + np.array([-0.13, -0.11, 0]))
    return VGroup(g, hill, sun)


def icon_clock():
    c = Circle(radius=0.36).set_stroke(GREY_A, 2.5)
    ticks = VGroup(*[Line(ORIGIN, UP * 0.07).set_stroke(GREY_B, 2).move_to(
        0.29 * np.array([math.sin(a), math.cos(a), 0])).rotate(-a) for a in np.arange(4) * PI / 2])
    h1 = Line(ORIGIN, UP * 0.2).set_stroke(GREY_A, 3)
    h2 = Line(ORIGIN, np.array([0.17, -0.1, 0])).set_stroke(GREY_A, 3)
    return VGroup(c, ticks, h1, h2, Dot(radius=0.03, color=GREY_A))


def icon_sphere():
    g = VGroup()
    n = 7
    for k in range(n):
        f = k / (n - 1)
        r = 0.36 * (1 - 0.8 * f)
        col = interpolate_color(ManimColor(GREY_E), ManimColor(GREY_A), f)
        g.add(Circle(radius=r).set_stroke(width=0).set_fill(col, 1).shift(np.array([-0.12, 0.12, 0]) * f))
    rim = Circle(radius=0.36).set_stroke(GREY_B, 1.5)
    spec = Ellipse(width=0.11, height=0.07).set_stroke(width=0).set_fill(WHITE, 1).move_to([-0.14, 0.17, 0])
    spec.rotate(PI / 5)
    refl = Arc(radius=0.26, start_angle=-PI * 0.85, angle=PI * 0.45).set_stroke(WHITE, 2, opacity=0.6)
    return VGroup(g, rim, refl, spec)


def fit_icon(icon, card_top, card_h, max_h=0.8):
    icon.scale_to_fit_height(min(max_h, card_h - 0.24))
    icon.move_to([ICON_CX, card_top - card_h / 2, 0])
    return icon


# ====================================================================== experiment inputs
def load_judgement():
    p = need("judgement.json")
    return read_json(p) if p is not None else None


def load_b(jd):
    """Card 2, lower row.  state = "breaks" | "numbers" | "undecided"."""
    out = dict(state="undecided", x=None, y=None, img=None, view=None)
    v = jd.get("B_breaks") if jd else None
    # own SPEC threshold-5 check from B/summary.csv
    own = nums = None
    sp = need(B_SUMMARY)
    if sp is not None:
        rows = {int(float(r["n_views"])): r for r in read_rows(sp)}
        if all(n in rows for n in (3, 5, 100)):
            f3, f5, f100 = (float(rows[n]["final_psnr_mean"]) for n in (3, 5, 100))
            own = f3 < f100 - B_MARGIN_DB and f5 < f100 - B_MARGIN_DB
            nums = (f3, f100)
            print(f"[seg9] B own check (SPEC threshold 5): final_psnr_mean n=3 {f3:.4f}, n=5 {f5:.4f}, "
                  f"n=100 {f100:.4f} -> breaks={own}")
        else:
            print(f"MISSING-DATA {B_SUMMARY} rows n_views 3/5/100 (have {sorted(rows)})")
    if v is True or v is False:
        print(f"[seg9] judgement.json B_breaks = {v}")
        if own is not None and own != v:
            print(f"MISMATCH B_breaks: judgement.json {v} vs own check from {B_SUMMARY} {own}")
        bn = (jd or {}).get("B_breaks_numbers") or {}
        if nums is not None and bn:
            for key, mine in (("final_psnr_n3", nums[0]), ("final_psnr_n100", nums[1])):
                if key in bn and abs(float(bn[key]) - mine) > TOL:
                    print(f"MISMATCH B {key}: judgement.json {bn[key]} vs {B_SUMMARY} {mine}")
        out["state"] = "breaks" if v else "numbers"
        if not v:
            if nums is None:
                print(f"MISSING-DATA {B_SUMMARY}:final_psnr_mean n_views=3/100 (numbers wording)")
            else:
                out["x"], out["y"] = f"{nums[0]:.1f}", f"{nums[1]:.1f}"
                print(f"[seg9] B numbers on screen: 3 photos {out['x']} dB, 100 photos {out['y']} dB")
        mp = need("B/meta.json")
        if mp is not None:
            meta = read_json(mp) or {}
            views = meta.get("recon_views") or []
            if views:
                out["view"] = int(views[0])
                out["img"] = need(f"B/recon/n3_view{out['view']}_rgb.png")
                print(f"[seg9] B thumbnail: recon_views {views} -> view {out['view']}")
            else:
                print("MISSING-DATA B/meta.json:recon_views")
    else:
        print(f"MISSING-DATA judgement.json:B_breaks (undecided; got {v!r})")
        if own is not None:
            print(f"[seg9] (own check says breaks={own}; not used until judgement.json decides)")
    return out


def own_d_branch(rows, group=None):
    """SPEC threshold 6 (+ 15(b), seed-sign rule, positive (a') -> (c)) re-judged from D/bias.csv."""
    group = group or D_SEL
    sel = [r for r in rows if all(r[k] == v for k, v in group.items())]
    if len(sel) < 2:
        return None
    md = float(sel[0]["mean_delta"])
    st = {}
    for k in ("exp_signed_med", "expn_signed_med", "med_signed_med"):
        v = np.array([float(r[k]) for r in sel])
        m, sd = float(v.mean()), float(v.std(ddof=1))
        st[k] = (m, sd, abs(m) > D_BIAS_SD * sd and abs(m) > D_BIAS_DELTA * md, bool(np.all(np.sign(v) == np.sign(m))))
    acc = float(np.mean([float(r["acc_med"]) for r in sel]))
    e, en_, mm = st["exp_signed_med"], st["expn_signed_med"], st["med_signed_med"]
    if en_[2] and not mm[2] and acc >= D_ACC_FULL:
        code, used, sgn = "a", [en_], np.sign(en_[0])
    elif e[2] and not en_[2]:
        code, used, sgn = "a_prime", [e], np.sign(e[0])
    elif mm[2] and en_[2] and np.sign(mm[0]) == np.sign(en_[0]):
        code, used, sgn = "b", [mm, en_], np.sign(mm[0])
    else:
        code, used, sgn = "c", [], None
    if used and not all(u[3] for u in used):
        code, sgn = "c", None
    if code == "a_prime" and e[0] > 0:
        code, sgn = "c", None
    return dict(branch=code, sign=int(sgn) if sgn else None, n=len(sel), mean_delta=md, acc_med=acc,
                exp_signed_mean=e[0], expn_signed_mean=en_[0], med_signed_mean=mm[0])


def load_d(jd):
    """Title key, judged numbers and pixel subset; None for whatever is not decided / produced."""
    out = dict(key=("c", None), decided=False, nums={}, n_seeds=None, pix=None, views=None, sel=dict(D_SEL))
    branch = jd.get("D_branch") if jd else None
    sign = jd.get("D_sign") if jd else None
    if branch is None:
        print(f"MISSING-DATA judgement.json:D_branch (undecided; got {branch!r}) -> neutral (c) title")
    elif branch == "c":
        out.update(key=("c", None), decided=True)
    elif (branch, sign) in D_TITLES:
        out.update(key=(branch, sign), decided=True)
    else:
        print(f"MISMATCH judgement.json D_branch {branch!r} with D_sign {sign!r} is not a valid pair -> neutral (c) title")
    print(f"[seg9] D title key {out['key']} (decided={out['decided']}): {D_TITLES[out['key']]!r}")
    jdd = (jd or {}).get("D") or {}
    for k in ("exp_signed_mean", "expn_signed_mean", "med_signed_mean", "acc_med", "mean_delta"):
        if jdd.get(k) is None:
            print(f"MISSING-DATA judgement.json:D.{k}")
        else:
            out["nums"][k] = float(jdd[k])
    out["n_seeds"] = jdd.get("n_seeds")
    # the judged group (model / training samples / evaluation samples) as summarize.py used it
    selection = jdd.get("selection")
    if selection:
        got = dict(re.findall(r"(\w+)=(\w+)", selection))
        if all(k in got for k in D_SEL):
            out["sel"] = {k: got[k] for k in D_SEL}
            if out["sel"] != D_SEL:
                print(f"[seg9] NOTE judged group {out['sel']} differs from SPEC threshold 6 {D_SEL}")
        else:
            print(f"MISSING-DATA judgement.json:D.selection fields (got {selection!r})")
    elif jdd:
        print("MISSING-DATA judgement.json:D.selection")
    print(f"[seg9] D judged group: {out['sel']}")
    print(f"[seg9] D judged numbers (judgement.json D): {out['nums']} n_seeds={out['n_seeds']}")
    mp = need("D/meta.json")
    if mp is not None:
        dmeta = read_json(mp) or {}
        ps = dmeta.get("pixel_subset") or {}
        ev = str(dmeta.get("eval_samples", ""))
        if not re.search(r"(?<!\d)" + re.escape(out["sel"]["eval_samples"]) + r"(?!\d)", ev):
            print(f"MISMATCH D/meta.json eval_samples does not list {out['sel']['eval_samples']}: {ev[:120]!r}")
        else:
            print(f"[seg9] D/meta.json eval_samples lists {out['sel']['eval_samples']}: {ev[:110]!r}")
        if "n_surface" in ps:
            out["pix"], out["views"] = int(ps["n_surface"]), ps.get("views")
            print(f"[seg9] D pixel subset: {out['pix']} surface pixels, {out['views']} test views")
        else:
            print("MISSING-DATA D/meta.json:pixel_subset.n_surface")
    bp = need("D/bias.csv")
    if bp is not None:
        drows = read_rows(bp)
        n_ev = sum(1 for r in drows if all(r[k] == v for k, v in out["sel"].items()))
        print(f"[seg9] D/bias.csv rows for the judged group {out['sel']}: {n_ev}")
        own = own_d_branch(drows, out["sel"])
        if own is None:
            print(f"MISSING-DATA D/bias.csv rows {out['sel']} (fewer than 2 seeds)")
        else:
            print(f"[seg9] D own check (SPEC threshold 6 + 15(b)) from D/bias.csv: {own}")
            if branch is not None and (own["branch"] != branch or (own["sign"] != sign and branch != "c")):
                print(f"MISMATCH D branch: judgement.json ({branch}, {sign}) vs own check "
                      f"({own['branch']}, {own['sign']})")
            for k in ("exp_signed_mean", "expn_signed_mean", "med_signed_mean", "acc_med", "mean_delta"):
                if k in out["nums"] and abs(out["nums"][k] - own[k]) > TOL:
                    print(f"MISMATCH D {k}: judgement.json {out['nums'][k]} vs D/bias.csv {own[k]}")
    # ---- trend over training samples per ray (s9_06; SPEC threshold 6 "related to the sampling gap")
    out["trend"] = None
    out["trend_signed"] = None     # mean over seeds of the signed per-seed medians (what the panel shows)
    rel = (jd or {}).get("D_related_to_gap") if jd else None
    if rel is None:
        print(f"MISSING-DATA judgement.json:D_related_to_gap (undecided; got {rel!r}) -> no trend panel")
    elif rel is not True:
        print(f"[seg9] judgement.json D_related_to_gap = {rel!r} -> no trend panel")
    else:
        by = jdd.get("abs_expn_by_S") or {}
        if not all(s in by for s in TREND_S):
            print(f"MISSING-DATA judgement.json:D.abs_expn_by_S {list(TREND_S)} (got {sorted(by)})")
        else:
            out["trend"] = {int(s): float(by[s]) for s in TREND_S}
            print(f"[seg9] D trend (judgement.json D.abs_expn_by_S): {out['trend']}")
            if bp is None:
                print("MISSING-DATA D/bias.csv (signed trend values for s9_06)")
            else:
                signed = {}
                for s in TREND_S:
                    v = [float(r["expn_signed_med"]) for r in drows if r["model"] == out["sel"]["model"]
                         and r["eval_samples"] == out["sel"]["eval_samples"] and r["train_samples"] == s]
                    mine = abs(float(np.mean(v))) if v else None
                    if v:
                        signed[int(s)] = float(np.mean(v))
                    print(f"[seg9] D trend own check S={s}: {len(v)} seeds, |mean expn_signed_med| = {mine}")
                    if mine is None:
                        print(f"MISSING-DATA D/bias.csv rows train_samples={s}")
                    elif abs(mine - out["trend"][int(s)]) > TOL:
                        print(f"MISMATCH D trend S={s}: judgement.json {out['trend'][int(s)]} vs D/bias.csv {mine}")
                vals = [out["trend"][int(s)] for s in TREND_S]
                if not all(a > b for a, b in zip(vals, vals[1:])):
                    print(f"MISMATCH D trend: D_related_to_gap is True but {vals} is not decreasing")
                if len(signed) == len(TREND_S):
                    out["trend_signed"] = signed
                    print(f"[seg9] D trend signed (mean of per-seed expn_signed_med, D/bias.csv): {signed}")
                    if len({np.sign(v) for v in signed.values()}) != 1:
                        print(f"MISMATCH D trend: signs differ across S {signed}")
    return out


def own_c3(path):
    """exp / med depth of the C3 ray from its csv, same formulas as summarize.py (cross-check only:
    the markers use judgement.json, SPEC threshold 12)."""
    c = _read_csv_cols(path, ["t", "w", "T", "sigma", "delta"])
    t, w, T, sig, de = c["t"], c["w"], c["T"], c["sigma"], c["delta"]
    Tn = T * np.exp(-sig * de)
    cross = np.nonzero((T > 0.5) & (Tn <= 0.5))[0]
    med = float(t[cross[0]] + math.log(2 * T[cross[0]]) / sig[cross[0]]) if len(cross) else float("nan")
    exp_ = float((w * (t + de / 2)).sum())
    return exp_, med, c


# ====================================================================== scene
class Seg9(SegScene):
    SEG = 9

    # ---------------------------------------------------------------- word-share split inside one sentence
    def split_at(self, sid, word):
        spoken = self.tl.by_id[sid].get("en", "")
        cut = spoken.find(word)
        frac = len(spoken[:cut].split()) / max(1, len(spoken.split())) if cut > 0 else 0.5
        print(f"[seg9] {sid}: second part starts at word share {frac:.2f} ({'found' if cut > 0 else 'no'} '{word}')")
        return frac * self.dur(sid)

    def fit_until(self, sid, t_in, *weights, fill=0.95):
        """Like fit(), but the plays must end ``t_in`` seconds after ``sid`` starts (first part of a sentence)."""
        avail = max(0.0, self.rel(sid) + t_in - self.now()) * fill
        s = float(sum(weights))
        return [max(1 / self.fps, avail * x / s) for x in weights]

    def wait_until(self, sid, t_in):
        pad = self.rel(sid) + t_in - self.now()
        if pad > 1 / self.fps:
            self.wait(pad)

    def construct(self):
        sys.stdout.reconfigure(encoding="utf-8")
        print(f"[seg9] NeRF Table 2 rows 5/6/9: {NERF_FEW_IMAGES}; App. A: {NERF_QUERIES_M} M queries, "
              f"{NERF_SEC_PER_FRAME} s/frame on {NERF_GPU}; Computed {COMPUTED_TXT} ({NERF_SYN_QUERIES})")
        print(f"[seg9] NGP Table 2 Materials: Hash (5 min) {NGP_MAT_HASH_5MIN}, mip-NeRF {NGP_MAT_MIPNERF}, "
              f"NSVF {NGP_MAT_NSVF}")
        has6 = "s9_06" in self.tl.by_id
        print(f"[seg9] s9_06 in timeline: {has6}")
        jd = load_judgement()
        bdat = load_b(jd)
        ddat = load_d(jd)

        # ============================================================ cards: shared header
        title = en("Limits", FS_TITLE, WHITE, weight=BOLD)
        put_left(title, SAFE_LEFT, SAFE_TOP)
        ptag = kind_tag("Paper", "NeRF · Instant-NGP")

        # ---------------- card 1
        c1_top = SAFE_TOP - 0.62
        c1_l1 = put_left(en("Known camera poses (COLMAP for real photos)", FS_LABEL, TXT), TEXT_X0, c1_top - CARD_PAD)
        c1_l2 = en("one network per static scene", FS_LABEL, TXT)
        c1_l2.next_to(c1_l1, DOWN, buff=0.1, aligned_edge=LEFT)
        c1_src = en("NeRF arXiv:2003.08934 · p.1, p.8–9", FS_SMALL, DIM)
        c1_src.move_to([SAFE_RIGHT - 0.18 - c1_src.width / 2, c1_l2.get_bottom()[1] + c1_src.height / 2, 0])
        c1_h = c1_top - c1_l2.get_bottom()[1] + CARD_PAD
        c1_fr = card_frame(c1_top, c1_h)
        c1_icon = fit_icon(icon_camera_net(), c1_top, c1_h)
        card1 = VGroup(c1_fr, c1_icon, c1_l1, c1_l2, c1_src)

        # ---------------- card 2 (full: header + bars + our B row; compact: header + source)
        c2_top = c1_top - c1_h - CARD_GAP
        c2_main = put_left(en("Fewer photos, lower scores · no minimum number stated", FS_LABEL, TXT),
                           TEXT_X0, c2_top - CARD_PAD)
        c2_src = en("NeRF arXiv:2003.08934 · Table 2, p.14 · text p.13", FS_SMALL, DIM)
        c2_src.next_to(c2_main, DOWN, buff=0.08)
        c2_src.set_x(SAFE_RIGHT - 0.18 - c2_src.width / 2)
        c2_hc = c2_top - c2_src.get_bottom()[1] + CARD_PAD - 0.02
        c2_full_bottom = SAFE_BOTTOM + 0.05
        c2_hf = c2_top - c2_full_bottom
        c2_fr = card_frame(c2_top, c2_hf)
        c2_fr_c = card_frame(c2_top, c2_hc)
        c2_icon = icon_photos()
        c2_icon.scale_to_fit_height(0.62).move_to([ICON_CX, c2_main.get_center()[1] - 0.12, 0])
        c2_icon_c = icon_photos().scale_to_fit_height(min(0.8, c2_hc - 0.24)).move_to([ICON_CX, c2_top - c2_hc / 2, 0])

        # bars (redrawn from NeRF Table 2)
        bar_top = c2_main.get_bottom()[1] - 0.3
        lab_r = TEXT_X0 + 1.45
        x_b0 = lab_r + 0.15

        def bx(v):
            return x_b0 + (v - BAR_AXIS[0]) / (BAR_AXIS[1] - BAR_AXIS[0]) * BAR_LEN

        bars = VGroup()
        for k, (n, val) in enumerate(NERF_FEW_IMAGES):
            y = bar_top - 0.15 - k * 0.38
            lab = en(f"{n} photos", FS_SMALL, TXT)
            lab.move_to([lab_r - lab.width / 2, y, 0])
            rect = Rectangle(width=bx(float(val)) - x_b0, height=0.26).set_stroke(width=0)
            rect.set_fill(GREY_B if n != 100 else GREY_A, 0.85).move_to([x_b0 + (bx(float(val)) - x_b0) / 2, y, 0])
            num = en(val, FS_SMALL, TXT).next_to(rect, RIGHT, buff=0.12)
            bars.add(VGroup(lab, rect, num))
        ax_y = bars[-1][1].get_bottom()[1] - 0.14
        axis = VGroup(Line([x_b0, ax_y, 0], [bx(BAR_AXIS[1]), ax_y, 0], color=GREY_B, stroke_width=2))
        for v in range(BAR_AXIS[0], BAR_AXIS[1] + 1, 2):
            axis.add(Line([bx(v), ax_y, 0], [bx(v), ax_y - 0.08, 0], color=GREY_B, stroke_width=2))
            axis.add(en(str(v), FS_SMALL, DIM).next_to([bx(v), ax_y - 0.08, 0], DOWN, buff=0.06))
        ax_cap = en(f"PSNR (dB) · axis starts at {BAR_AXIS[0]}", FS_SMALL, DIM)
        ax_cap.move_to([bx(BAR_AXIS[1]) + 0.35 + ax_cap.width / 2, axis[-1].get_center()[1], 0])
        q_x = max(b[2].get_right()[0] for b in bars) + 0.45    # just right of the bar values (fits on one line)
        q_txt = f"25 photos still beat {', '.join(NERF_FEW_BEATS)} given 100"
        q_max = SAFE_RIGHT - 0.2 - q_x          # inside card 2's frame (SAFE_LEFT..SAFE_RIGHT) with a margin
        quote = wrap(q_txt, FS_SMALL, TXT, q_max)
        put_left(quote, q_x, bar_top)
        print(f"[seg9] card 2 quote: {len(quote)} line(s), right edge {quote.get_right()[0]:.2f} (max {q_x + q_max:.2f})")
        rsrc = VGroup(en("Redrawn from arXiv:2003.08934", FS_SMALL, DIM),
                      en("Table 2, p.14 · text p.13", FS_SMALL, DIM)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        rsrc.next_to(quote, DOWN, buff=0.16, aligned_edge=LEFT)
        top_row = VGroup(bars, axis, ax_cap, quote, rsrc)
        sep_y = min(axis.get_bottom()[1], ax_cap.get_bottom()[1]) - 0.18
        sep = Line([TEXT_X0, sep_y, 0], [SAFE_RIGHT - 0.2, sep_y, 0], color=GREY_B, stroke_width=1.2).set_opacity(0.5)

        # our experiment B (lower row)
        th_top = sep_y - 0.16
        cap_h = en("Ag", FS_SMALL, DIM).height
        th_h = th_top - (c2_full_bottom + 0.14 + cap_h + 0.08)
        if bdat["state"] != "undecided" and bdat["img"] is not None:
            th = image_mob(str(bdat["img"]), height=th_h)
            th = Group(th, SurroundingRectangle(th, buff=0, color=GREY_B, stroke_width=1.5))
        else:
            th = pending_box(th_h, th_h, "PENDING")
        put_left(th, TEXT_X0, th_top)
        th_cap = en("a new view (seed 0)", FS_SMALL, DIM).next_to(th, DOWN, buff=0.08, aligned_edge=LEFT)
        bx0 = th.get_right()[0] + 0.35
        if bdat["state"] == "breaks":
            bline = en("ours, 3 photos: breaks", FS_LABEL, TXT)
        elif bdat["state"] == "numbers" and bdat["x"] is not None:
            bline = en(f"ours: 3 photos {bdat['x']} dB vs 100 photos {bdat['y']} dB", FS_LABEL, TXT)
        else:   # undecided, or the numbers are missing
            bline = VGroup(en("ours: 3 photos", FS_LABEL, TXT), pending_box(1.15, 0.36, "PENDING"),
                           en("dB vs 100 photos", FS_LABEL, TXT), pending_box(1.15, 0.36, "PENDING"),
                           en("dB", FS_LABEL, TXT)).arrange(RIGHT, buff=0.12)
        put_left(bline, bx0, th_top - 0.1)
        btag = inline_tag("Our experiment", "hash model · 3 seeds")
        put_left(btag, bx0, bline.get_bottom()[1] - 0.22)
        bot_row = Group(th, th_cap, bline, btag)

        # ---------------- card 3
        c3_top = c2_top - c2_hc - CARD_GAP
        c3_l1 = put_left(en(f"{NERF_QUERIES_M[0]}–{NERF_QUERIES_M[1]} M network queries · "
                            f"≈{NERF_SEC_PER_FRAME} s per frame on a {NERF_GPU}", FS_LABEL, TXT),
                         TEXT_X0, c3_top - CARD_PAD)
        c3_calc = en(COMPUTED_TXT, FS_LABEL, TXT)
        c3_calc.next_to(c3_l1, DOWN, buff=0.14, aligned_edge=LEFT)
        c3_ctag = inline_tag("Computed").next_to(c3_calc, RIGHT, buff=0.25)
        c3_note = en("pixels × queries per ray", FS_SMALL, DIM).next_to(c3_ctag, RIGHT, buff=0.2)
        c3_src = en("NeRF arXiv:2003.08934 · p.17–18", FS_SMALL, DIM)
        c3_src.move_to([SAFE_RIGHT - 0.18 - c3_src.width / 2, c3_calc.get_center()[1], 0])
        if c3_note.get_right()[0] + 0.3 > c3_src.get_left()[0]:
            c3_src.next_to(c3_calc, DOWN, buff=0.08).set_x(SAFE_RIGHT - 0.18 - c3_src.width / 2)
        c3_h = c3_top - min(c3_calc.get_bottom()[1], c3_ctag.get_bottom()[1], c3_src.get_bottom()[1]) + CARD_PAD
        c3_fr = card_frame(c3_top, c3_h)
        c3_icon = fit_icon(icon_clock(), c3_top, c3_h)
        card3 = VGroup(c3_fr, c3_icon, c3_l1, c3_calc, c3_ctag, c3_note, c3_src)

        # ---------------- card 4
        c4_top = c3_top - c3_h - CARD_GAP
        c4_l1 = put_left(en("Instant-NGP: small MLP struggles with complex reflections", FS_LABEL, TXT),
                         TEXT_X0, c4_top - CARD_PAD)
        c4_l2 = en(f"Materials, PSNR (dB): Instant-NGP (5 min) {NGP_MAT_HASH_5MIN} vs mip-NeRF {NGP_MAT_MIPNERF}, "
                   f"NSVF {NGP_MAT_NSVF}", FS_SMALL, TXT)
        c4_l2.next_to(c4_l1, DOWN, buff=0.12, aligned_edge=LEFT)
        c4_src = en("Instant-NGP arXiv:2201.05989 · Table 2, p.10", FS_SMALL, DIM)
        c4_src.next_to(c4_l2, DOWN, buff=0.08).set_x(SAFE_RIGHT - 0.18 - c4_src.width / 2)
        c4_h = c4_top - c4_src.get_bottom()[1] + CARD_PAD - 0.02
        c4_fr = card_frame(c4_top, c4_h)
        c4_icon = fit_icon(icon_sphere(), c4_top, c4_h)
        card4 = VGroup(c4_fr, c4_icon, c4_l1, c4_l2, c4_src)
        print(f"[seg9] cards: tops {c1_top:.2f} {c2_top:.2f} {c3_top:.2f} {c4_top:.2f}; heights {c1_h:.2f} "
              f"{c2_hf:.2f}/{c2_hc:.2f} {c3_h:.2f} {c4_h:.2f}; card 4 bottom {c4_top - c4_h:.2f}")

        # ============================================================ s9_01  cards 1 and 2 (upper row)
        self.cue("s9_01")
        t2 = self.split_at("s9_01", "Fewer")
        w = self.fit_until("s9_01", t2, 1.2, 0.6, 0.9)
        self.play(FadeIn(title), FadeIn(ptag), FadeIn(c1_fr), FadeIn(c1_icon), FadeIn(c1_l1), FadeIn(c1_l2),
                  run_time=w[0])
        self.play(FadeIn(c1_src), run_time=w[1])
        self.play(Indicate(c1_icon[0], color=WHITE, scale_factor=1.15), run_time=w[2])
        self.wait_until("s9_01", t2)
        w = self.fit("s9_01", 0.7, 1.3, 0.8)
        self.play(FadeIn(c2_fr), FadeIn(c2_icon), FadeIn(c2_main), run_time=w[0])
        self.play(*[FadeIn(b[0]) for b in bars], *[GrowFromEdge(b[1], LEFT) for b in bars], FadeIn(axis),
                  FadeIn(ax_cap), run_time=w[1])
        self.play(*[FadeIn(b[2]) for b in bars], FadeIn(quote), FadeIn(rsrc), run_time=w[2])
        overlaps("s9_01", [("title", title), ("ptag", ptag), ("c1_l1", c1_l1), ("c1_l2", c1_l2), ("c1_src", c1_src),
                           ("c2_main", c2_main), ("bars", bars), ("axis", axis), ("ax_cap", ax_cap),
                           ("quote", quote), ("rsrc", rsrc)])
        inside("s9_01 card 2", c2_fr, [("c2_main", c2_main), ("bars", bars), ("axis", axis), ("ax_cap", ax_cap),
                                       ("quote", quote), ("rsrc", rsrc)])
        inside("s9_01 card 1", c1_fr, [("c1_l1", c1_l1), ("c1_l2", c1_l2), ("c1_src", c1_src)])
        self.check_safe("s9_01")

        # ============================================================ s9_02  our B (card 2, lower row)
        self.cue("s9_02")
        w = self.fit("s9_02", 1.0, 0.6, 0.7)
        self.play(Create(sep), FadeIn(th), FadeIn(th_cap), FadeIn(bline), run_time=w[0])
        self.play(FadeIn(btag), run_time=w[1])
        self.play(Circumscribe(bline, color=WHITE, buff=0.06, stroke_width=2), run_time=w[2])
        overlaps("s9_02", [("th", th), ("th_cap", th_cap), ("bline", bline), ("btag", btag), ("sep", sep),
                           ("bars", bars), ("axis", axis), ("ax_cap", ax_cap), ("rsrc", rsrc)])
        self.check_safe("s9_02")

        # ============================================================ s9_03  card 2 compacts; cards 3 and 4
        self.cue("s9_03")
        t4 = self.split_at("s9_03", "Instant-NGP")
        # card 3 comes in whole and early (fully opaque well inside the first 1.5 s), then the two emphases
        w = self.fit_until("s9_03", t4, 0.25, 0.35, 1.2, 1.2)
        veil1, veil2 = veil_over(c1_fr), veil_over(c2_fr_c)
        self.play(FadeOut(top_row), FadeOut(sep), FadeOut(bot_row), Transform(c2_fr, c2_fr_c),
                  Transform(c2_icon, c2_icon_c), FadeIn(c2_src), FadeIn(veil1), run_time=w[0])
        self.play(FadeIn(c3_fr), FadeIn(c3_icon), FadeIn(c3_l1), FadeIn(c3_calc), FadeIn(c3_ctag), FadeIn(c3_note),
                  FadeIn(c3_src), run_time=w[1])
        print(f"[seg9] s9_03 card 3 fully opaque {self.now() - self.rel('s9_03'):.2f} s into the sentence")
        self.play(Indicate(c3_l1, color=WHITE, scale_factor=1.0), run_time=w[2])
        self.play(Circumscribe(VGroup(c3_calc, c3_ctag), color=WHITE, buff=0.06, stroke_width=2), run_time=w[3])
        self.wait_until("s9_03", t4)
        # card 4 comes in whole (its numbers line needs the reading time), then one underline
        w = self.fit("s9_03", 1.0, 1.0, 1.0)
        self.play(FadeIn(veil2), FadeIn(c4_fr), FadeIn(c4_icon), FadeIn(c4_l1), FadeIn(c4_l2), FadeIn(c4_src),
                  run_time=w[0])
        ul4 = Underline(c4_l1, color=WHITE, stroke_width=2.5, buff=0.05)
        self.play(Create(ul4), run_time=w[1])
        self.play(Indicate(c4_l2, color=WHITE, scale_factor=1.0), run_time=w[2])
        overlaps("s9_03", [("title", title), ("ptag", ptag), ("c1_l2", c1_l2), ("c1_src", c1_src),
                           ("c2_main", c2_main), ("c2_src", c2_src), ("c3_l1", c3_l1), ("c3_calc", c3_calc),
                           ("c3_ctag", c3_ctag), ("c3_note", c3_note), ("c3_src", c3_src), ("c4_l1", c4_l1),
                           ("c4_l2", c4_l2), ("c4_src", c4_src)])
        for a, b in ((c1_fr, c2_fr), (c2_fr, c3_fr), (c3_fr, c4_fr)):
            if a.get_bottom()[1] < b.get_top()[1] - 1e-3:
                print(f"OVERLAP s9_03: card frames y {a.get_bottom()[1]:.2f} < {b.get_top()[1]:.2f}")
        self.check_safe("s9_03")
        cards_all = Group(title, ptag, card1, c2_fr, c2_icon, c2_main, c2_src, card3, card4, ul4, veil1, veil2)

        # ============================================================ D figure (built before s9_04)
        c3 = load_c3()
        print(f"[seg9] C3 (via seg4.load_c3) missing inputs: {c3['missing'] or 'none'}")
        have_curve = c3["curve"] is not None
        etag = kind_tag("Our experiment", "one ray, final model")
        exp_t = med_t = None
        if c3["name"] is not None:
            jr = ((jd or {}).get("C3_rays") or {}).get(c3["name"])
            if jr is not None:
                for key in ("exp_depth", "med_depth", "gt_depth"):
                    if jr.get(key) is None:
                        print(f"MISSING-DATA judgement.json:C3_rays.{c3['name']}.{key}")
                exp_t = float(jr["exp_depth"]) if jr.get("exp_depth") is not None else None
                med_t = float(jr["med_depth"]) if jr.get("med_depth") is not None else None
                if jr.get("gt_depth") is not None and abs(float(jr["gt_depth"]) - c3["gt"]) > TOL:
                    print(f"MISMATCH C3 gt_depth: judgement.json {jr['gt_depth']} vs C/rays.json {c3['gt']}")
            elif jd is not None:
                print(f"MISSING-DATA judgement.json:C3_rays.{c3['name']}")
        print(f"[seg9] D markers from judgement.json C3_rays: exp_depth {exp_t}, med_depth {med_t}")
        cp = need(f"C/ray_{c3['name']}.csv") if c3["name"] is not None else None
        ray_cols = None
        if cp is not None:
            o_exp, o_med, ray_cols = own_c3(cp)
            print(f"[seg9] C3 own check from {Path(cp).name}: exp_depth {o_exp:.6f}, med_depth {o_med:.6f}, "
                  f"gt {c3['gt']:.6f}")
            if exp_t is not None and abs(exp_t - o_exp) > 1e-4:
                print(f"MISMATCH C3 exp_depth: judgement.json {exp_t} vs csv {o_exp}")
            if med_t is not None and abs(med_t - o_med) > 1e-4:
                print(f"MISMATCH C3 med_depth: judgement.json {med_t} vs csv {o_med}")

        AX_R = AX_X0 + AX_W
        ylab = en("weight w", FS_LABEL, COL_W)
        ylab.move_to([AX_X0 + ylab.width / 2 - 0.1, AX_Y0 + AX_H + 0.3, 0])
        xlab = en("distance along the ray t", FS_LABEL, DIM)
        xrow_y = AX_Y0 - 0.88
        xlab.move_to([AX_R - xlab.width / 2, xrow_y, 0])
        front_items = VGroup()
        markers = VGroup()
        marker_pending = None
        zoom_ok = False
        if have_curve:
            cv = c3["curve"]
            gt = c3["gt"]
            w_all = [cv["w"]] + [c["w"] for c in c3["step_curves"].values()]
            wmax = float(max(a.max() for a in w_all))      # same y range as segment 4 (all its curves)
            ys = nice_step(wmax * 1.05, 3, 6)
            y1 = math.ceil(wmax * 1.05 / ys) * ys
            za, zb = gt - C3_ZOOM_HALF, gt + C3_ZOOM_HALF
            in_z = (cv["t"] >= za) & (cv["t"] <= zb)
            n_in = int(in_z.sum())
            zoom_ok = n_in >= C3_ZOOM_MIN_SAMPLES and za >= cv["t"].min() and zb <= cv["t"].max()
            if not zoom_ok:
                print(f"MISMATCH D zoom window [{za:.4f}, {zb:.4f}]: {n_in} samples inside (need >= "
                      f"{C3_ZOOM_MIN_SAMPLES}) or outside the csv t range")
            print(f"[seg9] D zoom window t [{za:.4f}, {zb:.4f}] = gt_depth ± {C3_ZOOM_HALF}; {n_in} samples; "
                  f"y range 0..{y1} (step {ys}, same rule as segment 4)")
            axes = Axes(x_range=[za, zb, zb - za], y_range=[0, y1, ys], x_length=AX_W, y_length=AX_H, tips=False,
                        axis_config=dict(color=GREY_B, stroke_width=2, include_numbers=True, font_size=24),
                        x_axis_config=dict(include_numbers=False, include_ticks=False),
                        y_axis_config=dict(decimal_number_config=dict(num_decimal_places=decimals_for(ys), color=DIM)))
            axes.shift(np.array([AX_X0, AX_Y0, 0]) - axes.c2p(za, 0))

            def X(t):
                return AX_X0 + (t - za) / (zb - za) * AX_W

            def Y(v):
                return axes.c2p(za, v)[1]

            step = nice_step(zb - za)
            xt = VGroup()
            for k in range(math.ceil(za / step - 1e-9), math.floor(zb / step + 1e-9) + 1):
                x = X(k * step)
                tick = Line([x, AX_Y0 - 0.1, 0], [x, AX_Y0 + 0.1, 0], color=GREY_B, stroke_width=2)
                num = DecimalNumber(k * step, num_decimal_places=decimals_for(step), font_size=24, color=DIM)
                xt.add(VGroup(tick, num.next_to([x, AX_Y0, 0], DOWN, buff=0.32)))
            tt, vv = clip_polyline(cv["t"], cv["w"], za, zb)
            curve = VMobject().set_points_as_corners([[X(a), Y(b), 0] for a, b in zip(tt, vv)])
            curve.set_stroke(COL_W, 3).set_z_index(3)
            sdots = VGroup(*[Dot([X(a), Y(b), 0], radius=0.035, color=COL_W).set_z_index(3)
                             for a, b in zip(cv["t"][in_z], cv["w"][in_z])])
            gt_line = DashedLine([X(gt), Y(0), 0], [X(gt), Y(y1), 0], color=WHITE, stroke_width=2.5,
                                 dash_length=0.1).set_z_index(4)
            gt_lab = VGroup(en("true surface", FS_SMALL, TXT), en("(ground truth)", FS_SMALL, DIM)).arrange(
                DOWN, buff=0.06, aligned_edge=LEFT)
            put_left(gt_lab, X(gt) + 0.14, Y(y1) + 0.02)
            # s9_04 only (the inset's zoom box takes over in s9_05): same row as xlab, well apart from it
            zcap = en(f"zoom: t from {za:.2f} to {zb:.2f}", FS_SMALL, DIM)
            zcap.move_to([INSET_R + 0.15 - zcap.width / 2, xrow_y, 0])
            # front mass: t < gt - FRONT_MARGIN (computed boundary), clipped to the zoom window
            fb = gt - FRONT_MARGIN
            band = Rectangle(width=X(fb) - X(za), height=Y(y1) - Y(0)).set_stroke(width=0).set_fill(WHITE, 0.07)
            band.move_to([(X(za) + X(fb)) / 2, (Y(0) + Y(y1)) / 2, 0]).set_z_index(0)
            fb_line = Line([X(fb), Y(0), 0], [X(fb), Y(y1), 0], color=GREY_B, stroke_width=1.5).set_opacity(0.6)
            ft, fv = clip_polyline(cv["t"], cv["w"], za, fb)
            pts = [[X(ft[0]), Y(0), 0]] + [[X(a), Y(b), 0] for a, b in zip(ft, fv)] + [[X(ft[-1]), Y(0), 0]]
            farea = Polygon(*pts).set_stroke(width=0).set_fill(COL_W, 0.35).set_z_index(1)
            f_lab = VGroup(en("front", FS_SMALL, TXT), en("mass", FS_SMALL, TXT)).arrange(DOWN, buff=0.06,
                                                                                          aligned_edge=LEFT)
            put_left(f_lab, X(za) + 0.12, Y(y1) - 0.06)
            if f_lab.get_right()[0] > X(fb) - 0.05:
                print(f"OVERLAP D front label wider than the band ({f_lab.get_right()[0]:.2f} > {X(fb) - 0.05:.2f})")
            front_items = VGroup(band, fb_line, farea, f_lab)
            fm = float(cv["w"][(cv["t"] + (cv["t"][1] - cv["t"][0]) / 2) < fb].sum())
            print(f"[seg9] front-mass boundary t = {fb:.4f} (gt_depth {gt:.4f} − {FRONT_MARGIN}); "
                  f"this ray's weight in front (interval midpoints, not shown): {fm:.4f}")
            plot_frame = VGroup(axes, xt)
            # markers (positions from judgement.json C3_rays; never re-estimated, SPEC threshold 12)
            dia_g = Square(0.15).rotate(PI / 4).set_stroke(width=0).set_fill(COL_EXP, 1)
            tri_g = Triangle(fill_color=COL_T, fill_opacity=1, stroke_width=0).scale(0.11)
            mk_exp = mk_med = None
            for nm, tval, glyph in (("expected depth", exp_t, dia_g), ("T = 0.5", med_t, tri_g)):
                if tval is None:
                    continue
                if not za <= tval <= zb:
                    print(f"MISMATCH D marker outside zoom window: {nm} t = {tval:.4f} not in [{za:.4f}, {zb:.4f}]")
                    continue
                m = glyph.copy().move_to([X(tval), AX_Y0 - 0.16, 0]).set_z_index(5)
                if glyph is dia_g:
                    mk_exp = m
                else:
                    mk_med = m
            if exp_t is None or med_t is None:
                marker_pending = pending_box(2.2, 0.62, "markers:\nDATA PENDING")
                marker_pending.move_to([X(za) + 0.12 + 1.1, AX_Y0 + 1.15, 0]).set_z_index(6)
        else:
            axes = None
            plot_frame = VGroup(Line([AX_X0, AX_Y0, 0], [AX_R, AX_Y0, 0], color=GREY_B, stroke_width=2),
                                Line([AX_X0, AX_Y0, 0], [AX_X0, AX_Y0 + AX_H, 0], color=GREY_B, stroke_width=2))
            curve = pending_box(AX_W - 0.5, AX_H - 0.5).move_to([AX_X0 + AX_W / 2, AX_Y0 + AX_H / 2, 0])
            sdots = VGroup()
            gt_line = VGroup()
            gt_lab = VGroup()
            zcap = VGroup()
            mk_exp = mk_med = None
            dia_g = Square(0.15).rotate(PI / 4).set_stroke(width=0).set_fill(COL_EXP, 1)
            tri_g = Triangle(fill_color=COL_T, fill_opacity=1, stroke_width=0).scale(0.11)
        # legend for this ray (separate from the judged-pixel numbers)
        lg_this = en("this ray:", FS_SMALL, WHITE, weight=BOLD)
        lg_e = VGroup(dia_g.copy(), en("expected depth", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12)
        lg_dot = en("·", FS_SMALL, DIM)
        lg_m = VGroup(tri_g.copy(), en("half-blocked point (T = 0.5)", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12)
        legend = VGroup(lg_this, lg_e, lg_dot, lg_m).arrange(RIGHT, buff=0.18)
        legend.move_to([SAFE_LEFT + legend.width / 2, AX_Y0 - 1.36, 0])

        # formula header (s9_04) and branch title (s9_05) share the title slot
        f_eq = MathTex(r"\text{expected depth}", r"=", r"\sum_i", r"w_i", r"\,\bar{t}_i", font_size=36, color=TXT)
        f_eq[3].set_color(COL_W)
        f_note = VGroup(MathTex(r"\bar{t}_i", font_size=30, color=DIM),
                        en(": middle of sample i's interval", FS_SMALL, DIM)).arrange(RIGHT, buff=0.08)
        header = VGroup(f_eq, f_note).arrange(RIGHT, buff=0.5, aligned_edge=DOWN)
        put_left(header, SAFE_LEFT, TITLE_TOP)
        dtitle = wrap(D_TITLES[ddat["key"]], FS_BODY, WHITE, CARD_W)
        put_left(dtitle, SAFE_LEFT, TITLE_TOP)

        # judged numbers box (median over the fixed pixel subset; not this ray)
        bx_l, bx_r = BOX_X0 + 0.18, SAFE_RIGHT - 0.15
        nums = ddat["nums"]
        val_r = bx_r
        focus, say_gaps = D_FOCUS.get(ddat["key"][0], (None, False))
        # only the rows the s9_05 narration of this branch talks about
        row_lab = {"exp": ("expected depth", "exp_signed_mean"),
                   "expn": ("expected depth ÷ total weight", "expn_signed_mean"),
                   "med": ("half-blocked point", "med_signed_mean")}
        rows_def = tuple((k, *row_lab[k]) for k in D_BOX_ROWS.get(ddat["key"][0], ("exp", "expn", "med")))
        box_top = AX_Y0 + 3.1      # top of the judged-numbers box (fixed; the plot is a little lower)
        n_seeds = ddat["n_seeds"] or 3
        bh1 = en("offset from the true surface", FS_SMALL, WHITE, weight=BOLD)
        put_left(bh1, bx_l, box_top - 0.14)
        bh2_txt = f"median over judged pixels, mean of {n_seeds} seeds"
        bh2 = wrap(bh2_txt, FS_SMALL, DIM, bx_r - bx_l).arrange(DOWN, buff=0.03, aligned_edge=LEFT)
        bh2.next_to(bh1, DOWN, buff=0.08, aligned_edge=LEFT)
        box_words = ["offset from the true surface", bh2_txt]
        rows = {}
        y = bh2.get_bottom()[1] - 0.16
        gap_txt = None
        for key, label, jk in rows_def:
            lab = en(label, FS_SMALL, TXT)
            put_left(lab, bx_l, y)
            v_txt = fmt_offset(nums[jk]) if jk in nums else ""
            if jk in nums:
                val = en(v_txt, FS_SMALL, TXT)
                print(f"[seg9] D row {label}: {nums[jk]:+.6f} -> '{v_txt}'")
            else:
                val = pending_box(0.95, lab.height + 0.02, "PENDING")
            box_words.append(f"{label} {v_txt}")
            if lab.width + 0.2 + val.width > bx_r - bx_l:     # no room on the label's line: right-aligned below it
                val.move_to([val_r - val.width / 2, lab.get_bottom()[1] - 0.07 - val.height / 2, 0])
            else:
                val.move_to([val_r - val.width / 2, lab.get_center()[1], 0])
            row = VGroup(lab, val)
            low = val if val.get_bottom()[1] < lab.get_bottom()[1] else lab
            if key == focus and say_gaps and jk in nums and "mean_delta" in nums:
                _, g_txt = c3_gap_text(nums[jk], nums["mean_delta"])
                g1 = ("≈ " if not g_txt.startswith("<") else "") + f"{g_txt} sampling gaps"
                g2 = f"(training gap = {nums['mean_delta']:.4f})"   # the spacing it is counted in (mean_delta)
                gap_txt = VGroup(en(g1, FS_SMALL, DIM), en(g2, FS_SMALL, DIM)).arrange(DOWN, buff=0.04,
                                                                                     aligned_edge=RIGHT)
                gap_txt.move_to([val_r - gap_txt.width / 2, low.get_bottom()[1] - 0.07 - gap_txt.height / 2, 0])
                box_words += [g1, g2]
                print(f"[seg9] D {label}: {v_txt} ≈ {g_txt} sampling gaps "
                      f"(|{nums[jk]:.6f}| / mean gap {nums['mean_delta']:.6f}, Computed)")
                low = gap_txt
            rows[key] = row
            y = low.get_bottom()[1] - 0.12
        sep1 = Line([bx_l, y + 0.05, 0], [bx_r, y + 0.05, 0], color=GREY_B, stroke_width=1).set_opacity(0.5)
        y -= 0.06
        extra = VGroup()
        sep2 = VGroup()
        # footnote: the judged group (pixels; training / evaluation samples per ray, from judgement + D/meta.json)
        pix = ddat["pix"]
        pix_txt = (f"{pix // 1000}k" if pix % 1000 == 0 else f"{pix:,}") if pix is not None else None
        sel_s, sel_e = ddat["sel"]["train_samples"], ddat["sel"]["eval_samples"]
        f_txt = (f"{pix_txt} surface px · " if pix_txt else "") + f"{sel_s} training / {sel_e} eval samples per ray"
        foot = wrap(f_txt, FS_SMALL, DIM, bx_r - bx_l)
        print(f"[seg9] D box footnote: '{f_txt}' ({len(foot)} lines)")
        box_words.append(f_txt)
        put_left(foot, bx_l, y)
        box_bottom = foot.get_bottom()[1] - 0.12
        nbox = RoundedRectangle(corner_radius=0.12, width=SAFE_RIGHT - BOX_X0, height=box_top - box_bottom)
        nbox.set_stroke(GREY_B, 1.5, opacity=0.8).set_fill(CARD_FILL, 1)
        nbox.move_to([(BOX_X0 + SAFE_RIGHT) / 2, (box_top + box_bottom) / 2, 0]).set_z_index(-1)
        num_rows = VGroup(*rows.values())
        box_all = VGroup(nbox, bh1, bh2, num_rows, sep1, extra, sep2, foot)
        if gap_txt is not None:
            box_all.add(gap_txt)

        # ============================================================ whole-ray inset (s9_05): where the front mass is
        # The zoom shows almost no weight in front of the surface: most of it is spread thinly far to the left.
        # Inset = cumulative weight from the camera over the whole ray (y clipped at INSET_YMAX), same shading.
        inset = None
        if have_curve and ray_cols is not None and zoom_ok:
            rt, rw, rd = ray_cols["t"], ray_cols["w"], ray_cols["delta"]
            tm = rt + rd / 2                                   # interval midpoints: README rule for exp / front_mass
            t0, t1 = float(rt[0]), float(rt[-1] + rd[-1])       # first sample .. end of the last interval
            fmask, omask = tm < fb, tm < za
            fm_all = float(rw[fmask].sum())
            fm_off = float(rw[omask].sum())
            f_pull = float((rw[fmask] * (tm[fmask] - gt)).sum())
            rest = float((rw[~fmask] * (tm[~fmask] - gt)).sum())
            acc_term = -gt * (1 - float(rw.sum()))
            print(f"[seg9] D inset (Computed from {Path(cp).name}, {len(rt)} samples, midpoints t+δ/2): "
                  f"front mass (t̄ < {fb:.4f}) = {fm_all:.6f}; before zoom start t̄ < {za:.4f}: {fm_off:.6f}; "
                  f"front contribution Σw(t̄−gt) = {f_pull:+.6f}; rest {rest:+.6f}; (Σw−1)·gt {acc_term:+.6f}; "
                  f"sum {f_pull + rest + acc_term:+.6f} vs exp−gt {o_exp - gt:+.6f}")
            if abs(f_pull + rest + acc_term - (o_exp - gt)) > 1e-6:
                print(f"MISMATCH D inset: contributions {f_pull + rest + acc_term:+.6f} != exp−gt {o_exp - gt:+.6f}")
            if abs(fm_all - fm) > 1e-4:
                print(f"MISMATCH D front mass: midpoints {fm_all:.6f} vs uniform-spacing {fm:.6f}")
            if fm_all > INSET_YMAX:
                print(f"MISMATCH D inset: front mass {fm_all:.4f} above the clipped axis {INSET_YMAX}")
            cum = np.cumsum(rw)
            top = dtitle.get_bottom()[1] - 0.2
            i_tag = put_left(inline_tag("Our experiment", "this ray"), SAFE_LEFT, top)
            i_ylab = put_left(en("Σw from the camera, clipped", FS_SMALL, COL_W), SAFE_LEFT,
                              i_tag.get_bottom()[1] - 0.12)
            ytl = [en(f"{v:g}", FS_SMALL, DIM) for v in (0, INSET_YMAX)]
            ytl.append(en(f"{fm_all:.3f}", FS_SMALL, TXT))
            IX0 = SAFE_LEFT + max(m.width for m in ytl) + 0.18
            IX1 = INSET_R - 0.1
            IY1 = i_ylab.get_bottom()[1] - 0.16
            IY0 = IY1 - INSET_H

            def IX(t):
                return IX0 + (t - t0) / (t1 - t0) * (IX1 - IX0)

            def IY(v):
                return IY0 + min(v, INSET_YMAX) / INSET_YMAX * (IY1 - IY0)

            i_axes = VGroup(Line([IX0, IY0, 0], [IX1, IY0, 0]), Line([IX0, IY0, 0], [IX0, IY1, 0])).set_stroke(GREY_B, 2)
            i_yt = VGroup()
            for v, lab in zip((0, INSET_YMAX, fm_all), ytl):
                i_yt.add(VGroup(Line([IX0 - 0.07, IY(v), 0], [IX0, IY(v), 0]).set_stroke(GREY_B, 2),
                                lab.move_to([IX0 - 0.12 - lab.width / 2, IY(v), 0])))
            i_fm_tick = i_yt[2]          # the 0.030 tick belongs to the s9_06 reveal (with the curve and the dot)
            i_yt.remove(i_fm_tick)
            i_xt = VGroup()
            for k in range(math.ceil(t0), math.floor(t1) + 1):
                i_xt.add(VGroup(Line([IX(k), IY0 - 0.07, 0], [IX(k), IY0, 0]).set_stroke(GREY_B, 2),
                                en(str(k), FS_SMALL, DIM).move_to([IX(k), IY0 - 0.24, 0])))
            i_xt.add(en("t", FS_SMALL, DIM).move_to([IX1 - 0.05, IY0 - 0.24, 0]))
            i_band = Rectangle(width=IX(fb) - IX0, height=IY1 - IY0).set_stroke(width=0).set_fill(WHITE, 0.07)
            i_band.move_to([(IX0 + IX(fb)) / 2, (IY0 + IY1) / 2, 0]).set_z_index(0)
            i_fb = Line([IX(fb), IY0, 0], [IX(fb), IY1, 0], color=GREY_B, stroke_width=1.5).set_opacity(0.6)
            i_gt = DashedLine([IX(gt), IY0, 0], [IX(gt), IY1, 0], color=WHITE, stroke_width=2,
                              dash_length=0.06).set_z_index(4)
            # cumulative weight at each midpoint, cut where it leaves the clipped axis
            pts, k_exit = [[IX(t0), IY(0), 0]], None
            for i in range(len(tm)):
                if cum[i] > INSET_YMAX:
                    prev_t, prev_v = (float(tm[i - 1]), float(cum[i - 1])) if i else (t0, 0.0)
                    t_cross = prev_t + (INSET_YMAX - prev_v) / (float(cum[i]) - prev_v) * (float(tm[i]) - prev_t)
                    pts.append([IX(t_cross), IY(INSET_YMAX), 0])
                    k_exit = t_cross
                    break
                pts.append([IX(float(tm[i])), IY(float(cum[i])), 0])
            i_curve = VMobject().set_points_as_corners(pts).set_stroke(COL_W, 3).set_z_index(3)
            k_last = int(np.nonzero(fmask)[0][-1])
            i_dot = Dot([IX(float(tm[k_last])), IY(fm_all), 0], radius=0.05, color=WHITE).set_z_index(5)
            i_guide = DashedLine([IX0, IY(fm_all), 0], i_dot.get_center(), color=GREY_B, stroke_width=1.5,
                                 dash_length=0.05).set_z_index(2)
            i_box = Rectangle(width=max(0.04, IX(zb) - IX(za)), height=IY1 - IY0 + 0.1).set_stroke(WHITE, 2)
            i_box.set_fill(opacity=0).move_to([(IX(za) + IX(zb)) / 2, (IY0 + IY1) / 2, 0]).set_z_index(6)
            # arrow from the zoom box to the main plot's y axis, between two of its tick labels
            ymid = (IY0 + IY1) / 2
            cands = [Y((k + 0.5) * ys) for k in range(int(round(y1 / ys)))]
            below = [yy for yy in cands if yy < ymid]      # slope down: the zoom label sits above the arrow
            y_to = max(below) if below else min(cands, key=lambda yy: abs(yy - ymid))
            i_arrow = Arrow([i_box.get_right()[0], ymid, 0], [AX_X0 - 0.04, y_to, 0], buff=0.02, stroke_width=2.5,
                            max_tip_length_to_length_ratio=0.06, color=WHITE).set_opacity(0.8)
            # "t range": the zoom is along t only (the two plots have different y quantities)
            i_zoom = VGroup(en("zoom", FS_SMALL, TXT), en("(t range)", FS_SMALL, DIM)).arrange(DOWN, buff=0.02)
            zx = (i_box.get_right()[0] + IX1) / 2 + 0.05
            a_y = ymid + (zx - i_box.get_right()[0]) / (AX_X0 - 0.04 - i_box.get_right()[0]) * (y_to - ymid)
            i_zoom.move_to([zx, max(a_y, ymid) + 0.1 + i_zoom.height / 2, 0])
            if i_zoom.get_top()[1] > IY1 + 0.1:
                print(f"OVERLAP D inset zoom label top {i_zoom.get_top()[1]:.2f} above the inset ({IY1:.2f})")
            i_plot = VGroup(i_axes, i_yt, i_xt, i_band, i_fb, i_gt, i_box)
            # numbers beside it (Computed from the ray csv, 3 decimals like every other offset on screen)
            # only the text the three numbers need (s9_06's first half is short): 0.030, 0.025, −0.020
            i_strs = [f"front mass: {fm_all:.3f}", f"{fm_off:.3f} before t = {za:.2f}",
                      f"pulls exp. depth by {fmt_signed(f_pull)}", "Computed"]
            l1 = en(i_strs[0], FS_SMALL, WHITE)
            l2 = en(i_strs[1], FS_SMALL, TXT)
            l3 = en(i_strs[2], FS_SMALL, TXT)
            # all three numbers are computed from the ray csv: one tag heads the block
            i_text = VGroup(inline_tag("Computed"), l1, l2, l3).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            put_left(i_text, SAFE_LEFT, IY0 - 0.47)
            print(f"[seg9] D inset text: '{fm_all:.3f}' / '{fm_off:.3f} before t = {za:.2f}' / "
                  f"'by {fmt_signed(f_pull)}' (exp−gt {o_exp - gt:+.4f})")
            inset = dict(tag=i_tag, ylab=i_ylab, plot=i_plot, curve=i_curve, dot=i_dot, guide=i_guide,
                         arrow=i_arrow, zoom=i_zoom, text=i_text, band=i_band, fm_tick=i_fm_tick,
                         words_frame=wc("Our experiment this ray", "Σw from the camera, clipped", "zoom (t range)"),
                         words_text=wc(*i_strs))
            if i_text.get_bottom()[1] < legend.get_top()[1] + 0.08:
                print(f"OVERLAP D inset text bottom {i_text.get_bottom()[1]:.2f} vs legend top {legend.get_top()[1]:.2f}")
            if max(m.get_right()[0] for m in (i_tag, i_ylab, i_text)) > INSET_R + 0.05:
                print(f"SAFE-AREA D inset column wider than INSET_R {INSET_R}")
            overlaps("s9_05 inset", [("i_tag", i_tag), ("i_ylab", i_ylab), ("i_axes", VGroup(i_axes, i_yt, i_xt)),
                                     ("i_text", i_text), ("ylab", ylab), ("dtitle", dtitle)])
            overlaps("s9_05 zoom label", [("i_zoom", i_zoom), ("i_box", i_box)])   # the curve runs through the box by design
            overlaps("s9_05 zoom label/curve", [("i_zoom", i_zoom), ("i_curve", i_curve)])
            overlaps("s9_05 zoom label/arrow", [("i_zoom", i_zoom), ("i_arrow", i_arrow)])
            overlaps("s9_05 zoom label/ticks", [("i_zoom", i_zoom), ("i_xt", i_xt), ("i_ylab", i_ylab)])
        elif have_curve:
            print("MISSING-DATA C/ray csv columns for the whole-ray inset (t, w, delta)")

        # ============================================================ s9_04  the ray, expected depth
        self.cue("s9_04")
        w = self.fit("s9_04", 0.3, 0.9, 1.7, 0.6, 0.8)
        self.play(FadeOut(cards_all), run_time=w[0])
        self.play(*[FadeIn(m) for m in plot_frame], FadeIn(ylab), FadeIn(xlab), FadeIn(zcap), FadeIn(etag),
                  FadeIn(header), run_time=w[1])
        self.play(Create(curve), FadeIn(sdots), run_time=w[2])
        self.play(Create(gt_line), FadeIn(gt_lab), run_time=w[3])
        ins = [FadeIn(lg_this), FadeIn(lg_e)]
        if mk_exp is not None:
            ins.append(FadeIn(mk_exp, shift=UP * 0.1))
        if marker_pending is not None:
            ins.append(FadeIn(marker_pending))
        self.play(*ins, run_time=w[4])
        overlaps("s9_04", [("header", header), ("etag", etag), ("ylab", ylab), ("xlab", xlab), ("zcap", zcap),
                           ("gt_lab", gt_lab), ("legend", legend)])
        self.check_safe("s9_04")

        # ============================================================ s9_05  title by branch, judged numbers
        # Right column holds one block at a time, swapped in narration order: judged box (s9_05) -> inset numbers
        # on the left (s9_06 first half; the right column is empty) -> trend panel (s9_06 second half).
        self.cue("s9_05")
        # emphasis follows the words (word share of the sentence, as s4_09): "expected depth ... 0.014" -> underline,
        # "about 1.1 training sampling gaps" -> gap text, "the half-blocked point ..." -> legend, triangle, row
        t_ul = self.split_at("s9_05", "expected depth")
        t_gap = self.split_at("s9_05", "about 1.1")
        t_med = self.split_at("s9_05", "half-blocked point")
        D5 = self.dur("s9_05")     # every run time below is a fraction of the sentence (scales with the audio)
        self.play(FadeOut(header), run_time=0.016 * D5)
        # the narration opens with the judged numbers: title and the whole box at once (one read)
        self.play(FadeIn(dtitle), FadeIn(nbox), FadeIn(bh1), FadeIn(bh2), FadeIn(num_rows), FadeIn(sep1),
                  *([FadeIn(gap_txt)] if gap_txt is not None else []), FadeIn(foot), run_time=0.055 * D5)
        print(f"[seg9] s9_05 title and box fully opaque {self.now() - self.rel('s9_05'):.2f} s into the sentence")
        t_box_in = self.now()
        self.wait_until("s9_05", t_ul)
        if focus is not None and focus in rows:
            ul = Underline(rows[focus], color=WHITE, stroke_width=2.5, buff=0.04)
            self.play(Create(ul), run_time=0.063 * D5)
            box_all.add(ul)
            self.play(Indicate(rows[focus][1], color=WHITE, scale_factor=1.0), run_time=0.07 * D5)
            # gentle second emphasis of the offset in the middle of the long gap before "about 1.1"
            self.wait_until("s9_05", 0.5 * (self.now() - self.rel("s9_05") + t_gap))
            self.play(Indicate(rows[focus][1], color=WHITE, scale_factor=1.0), run_time=0.07 * D5)
        else:   # (c) or undecided: no row is singled out
            self.play(Circumscribe(num_rows, color=WHITE, buff=0.06, stroke_width=2), run_time=0.08 * D5)
        self.wait_until("s9_05", t_gap)
        r_gap = max(0.08 * D5, 0.9 * (t_med - t_gap))
        if gap_txt is not None:
            self.play(Indicate(gap_txt, color=WHITE, scale_factor=1.0), run_time=r_gap)
        else:
            self.wait(r_gap)
        self.wait_until("s9_05", t_med)
        r_rest = max(0.08 * D5, 0.95 * (self.dur("s9_05") - t_med))
        ins = [FadeIn(lg_dot), FadeIn(lg_m)]
        if mk_med is not None:
            ins.append(FadeIn(mk_med, shift=UP * 0.1))
        self.play(*ins, *([Indicate(rows["med"], color=WHITE, scale_factor=1.0)] if "med" in rows else []),
                  run_time=0.45 * r_rest)
        br5 = ddat["key"][0]
        tgt = mk_exp if br5 == "a_prime" else mk_med
        if br5 in ("a", "a_prime", "b") and tgt is not None:
            self.play(Indicate(tgt, color=WHITE, scale_factor=1.4), run_time=0.55 * r_rest)
        else:
            self.play(Indicate(legend, color=WHITE, scale_factor=1.0), run_time=0.55 * r_rest)
        overlaps("s9_05", [("dtitle", dtitle), ("etag", etag), ("ylab", ylab), ("xlab", xlab), ("zcap", zcap),
                           ("gt_lab", gt_lab), ("legend", legend), ("nbox", nbox)])
        overlaps("s9_05 box", [("bh1", bh1), ("bh2", bh2)] + [(k, r) for k, r in rows.items()] + [("foot", foot)]
                 + ([("gap", gap_txt)] if gap_txt is not None else []))
        inside("s9_05 box", nbox, [("bh1", bh1), ("bh2", bh2), ("foot", foot)] + [(k, r) for k, r in rows.items()]
               + ([("gap", gap_txt)] if gap_txt is not None else []))
        self.check_safe("s9_05")

        # ============================================================ trend panel (s9_06 second half)
        # The signed offset of expected ÷ total weight (same measure as the judged box: per-seed median over the
        # judged pixels, mean of the seeds) for 64 / 128 / 256 training samples per ray; S is defined here.
        tpanel = None
        trs = ddat["trend_signed"]
        if ddat["trend"] is not None and trs is None:
            print("MISSING-DATA D/bias.csv signed trend values -> no trend panel")
        if ddat["trend"] is not None and trs is not None and ddat["key"][0] in ("a", "b"):
            # second half of s9_06 is short: the narration says "the offset"; the panel only names S and shows
            # the three values (the S = 128 row repeats the judged box's −0.014, marked "judged")
            t_strs = ["offset vs training", "samples per ray"]
            t_h1 = VGroup()
            t_col = VGroup(*[en(s, FS_SMALL, WHITE, weight=BOLD) for s in t_strs]).arrange(DOWN, buff=0.06,
                                                                                         aligned_edge=LEFT)
            put_left(t_col, bx_l, box_top - 0.16)
            t_src_txt = f"judged-pixel median · {n_seeds} seeds"
            t_src = en(t_src_txt, FS_SMALL, DIM)
            t_src.next_to(t_col, DOWN, buff=0.08, aligned_edge=LEFT)
            t_col = VGroup(t_col, t_src)    # title + what the numbers are (source / quantity)
            t_strs.append(t_src_txt)
            for m in (t_col,):
                if m.width > bx_r - bx_l:
                    print(f"SAFE-AREA trend panel line {m.width:.2f} wider than the box ({bx_r - bx_l:.2f})")
            lab_w = max(en(str(s), FS_SMALL, TXT).width for s in trs)
            b0 = bx_l + lab_w + 0.2
            vmax = max(abs(v) for v in trs.values())
            # bar length: each row's value (and "judged" on the judged row) stays inside the panel
            jw = en("judged", FS_SMALL, DIM).width + 0.14
            blen = min((bx_r - 0.12 - en(fmt_offset(v), FS_SMALL, TXT, weight=BOLD).width
                        - (jw if str(k) == ddat["sel"]["train_samples"] else 0) - b0) * vmax / abs(v)
                       for k, v in trs.items())
            t_rows = VGroup()
            y = t_col.get_bottom()[1] - 0.22
            for s in sorted(trs):
                judged = str(s) == ddat["sel"]["train_samples"]
                lab = en(str(s), FS_SMALL, WHITE if judged else TXT, **({"weight": BOLD} if judged else {}))
                lab.move_to([b0 - 0.2 - lab.width / 2, y - 0.15, 0])
                L = abs(trs[s]) / vmax * blen
                bar = Rectangle(width=max(0.02, L), height=0.26).set_stroke(width=0)
                bar.set_fill(GREY_A if judged else GREY_B, 0.85).move_to([b0 + L / 2, y - 0.15, 0])
                v_txt = fmt_offset(trs[s])
                num = en(v_txt, FS_SMALL, WHITE if judged else TXT, **({"weight": BOLD} if judged else {}))
                num.next_to(bar, RIGHT, buff=0.12)
                row = VGroup(lab, bar, num)
                t_strs.append(f"{s} {v_txt}")
                if judged:
                    jt = en("judged", FS_SMALL, DIM).next_to(num, RIGHT, buff=0.14)
                    if jt.get_right()[0] > bx_r + 0.01:
                        print(f"SAFE-AREA trend panel: 'judged' right edge {jt.get_right()[0]:.2f} > {bx_r:.2f}")
                    row.add(jt)
                    t_strs.append("judged")
                t_rows.add(row)
                y -= 0.42
                print(f"[seg9] D trend row S={s}: signed {trs[s]:+.6f} -> '{v_txt}' (|.| {ddat['trend'][s]:.6f} "
                      f"judgement.json)")
            t_bottom = t_rows.get_bottom()[1] - 0.18
            t_fr = RoundedRectangle(corner_radius=0.12, width=SAFE_RIGHT - BOX_X0, height=box_top - t_bottom)
            t_fr.set_stroke(GREY_B, 1.5, opacity=0.8).set_fill(CARD_FILL, 1)
            t_fr.move_to([(BOX_X0 + SAFE_RIGHT) / 2, (box_top + t_bottom) / 2, 0]).set_z_index(-1)
            tpanel = VGroup(t_fr, t_h1, t_col, t_rows)
            t_words = wc(*t_strs)
            overlaps("s9_06 trend", [("t_col", t_col)] + [(f"row{i}", r) for i, r in enumerate(t_rows)])
            inside("s9_06 trend", t_fr, [("t_col", t_col)] + [(f"row{i}", r) for i, r in enumerate(t_rows)])
        elif ddat["trend"] is not None:
            print(f"[seg9] trend panel not used: branch {ddat['key'][0]} does not say 'it shrinks' in s9_06")

        def inset_in():
            """The whole inset as one group (frame, curve, 0.030, numbers) plus the zoom's front band."""
            if inset is None:
                return [FadeIn(front_items)] if len(front_items) else []
            return [FadeOut(zcap), FadeIn(front_items), FadeIn(inset["tag"]), FadeIn(inset["ylab"]),
                    FadeIn(inset["plot"]), GrowArrow(inset["arrow"]), FadeIn(inset["zoom"]), Create(inset["curve"]),
                    FadeIn(inset["fm_tick"]), FadeIn(inset["guide"]), FadeIn(inset["dot"]), FadeIn(inset["text"])]

        # ============================================================ s9_06  (optional) what the branch says
        t_box_out = t_inset_in = t_itext_out = t_panel_in = None
        if has6 and tpanel is not None:
            self.cue("s9_06")
            t2 = self.split_at("s9_06", "and the offset")
            # first half: judged box out (short), then the inset as one group, then its emphasis
            # the swap (inset numbers shrink, then the panel) is timed to finish at "and the offset"
            part2 = self.dur("s9_06") - t2
            w_sw = (0.05 * part2, 0.1 * part2)
            # the panel (18 words) must be up >= ~5 s before s9_07 (reading load); the inset numbers stay up as well
            t_sw = max(0.4 * t2, min(t2 - sum(w_sw), self.span("s9_06") - 5.6))
            w = self.fit_until("s9_06", t_sw, 0.2, 0.5, 1.3, 1.3)
            t_box_out = self.now()
            self.play(FadeOut(box_all), run_time=w[0])
            self.play(*inset_in(), run_time=w[1])
            zcap = None    # gone for good (s9_07's fade-out list must not bring it back)
            t_inset_in = self.now()
            if inset is not None:
                self.play(Circumscribe(VGroup(inset["band"], inset["dot"]), color=WHITE, buff=0.04, stroke_width=2.5),
                          run_time=w[2])
                self.play(Indicate(inset["text"][-1], color=WHITE, scale_factor=1.0),
                          front_items[2].animate.set_fill(opacity=0.7) if len(front_items) else Wait(), run_time=w[3])
            else:
                self.wait(w[2] + w[3])
            self.wait_until("s9_06", t_sw)
            # second half: the trend panel comes in on the right; the inset numbers on the left stay up
            self.play(*([front_items[2].animate.set_fill(opacity=0.35)] if len(front_items) else [Wait()]),
                      run_time=w_sw[0])
            self.play(FadeIn(t_fr), FadeIn(t_col), *[FadeIn(VGroup(r[0], *r[2:])) for r in t_rows],
                      *[GrowFromEdge(r[1], LEFT) for r in t_rows], run_time=w_sw[1])
            t_panel_in = self.now()
            print(f"[seg9] s9_06 swap: inset numbers stay, panel in at "
                  f"{t_panel_in - self.rel('s9_06'):.2f} s (split 'and the offset' at {t2:.2f} s)")
            w = self.fit("s9_06", 1.0, 1.0)
            self.play(Indicate(VGroup(*[r[1] for r in t_rows]), color=WHITE, scale_factor=1.0), run_time=w[0])
            self.play(Indicate(VGroup(*[r[2] for r in t_rows]), color=WHITE, scale_factor=1.0), run_time=w[1])
            box_all = tpanel
            self.check_safe("s9_06")
        elif has6:
            self.cue("s9_06")
            w = self.fit("s9_06", 1.4, 1.2, 1.2)
            self.play(*inset_in(), run_time=w[0])
            zcap = None
            t_inset_in = self.now()
            br = ddat["key"][0]
            if br == "a" and len(front_items):
                self.play(front_items[2].animate.set_fill(opacity=0.7), Indicate(front_items[-1][0], color=WHITE,
                                                                                scale_factor=1.0), run_time=w[1])
                self.play(front_items[2].animate.set_fill(opacity=0.35), Indicate(mk_exp if mk_exp is not None
                                                                                  else lg_e, color=WHITE,
                                                                                  scale_factor=1.3), run_time=w[2])
            elif br in ("a_prime", "b") and "expn" in rows:
                self.play(Indicate(rows["expn"][1], color=WHITE, scale_factor=1.0), run_time=w[1])
                self.play(Indicate(dtitle, color=WHITE, scale_factor=1.0), run_time=w[2])
            else:   # (c) / undecided: neutral emphasis only
                if not ddat["decided"]:
                    print("[seg9] s9_06 present while D is undecided: neutral emphasis")
                self.play(Circumscribe(num_rows, color=WHITE, buff=0.06, stroke_width=2), run_time=w[1])
                self.play(Indicate(legend, color=WHITE, scale_factor=1.0), run_time=w[2])
            self.check_safe("s9_06")
        else:     # no s9_06 sentence: the inset comes in at the end of s9_05
            self.play(*inset_in(), run_time=1 / self.fps)
            zcap = None
            print("[seg9] no s9_06 in the timeline: inset shown without its sentence")
        if inset is not None:
            overlaps("s9_06 inset", [("i_tag", inset["tag"]), ("i_ylab", inset["ylab"]), ("i_plot", inset["plot"]),
                                     ("i_text", inset["text"]), ("ylab", ylab), ("dtitle", dtitle),
                                     ("legend", legend)])

        # ============================================================ s9_07  what our code leaves out
        i_all = [] if inset is None else [inset[k] for k in ("tag", "ylab", "plot", "curve", "dot", "guide", "arrow",
                                                              "zoom", "text", "fm_tick")]
        d_all = Group(*[m for m in (plot_frame, ylab, xlab, zcap, etag, curve, sdots, gt_line, gt_lab, legend,
                                    dtitle, front_items, box_all, mk_exp, mk_med, marker_pending, *i_all)
                        if m is not None])
        k_title = en("What our code leaves out", FS_TITLE, WHITE, weight=BOLD)
        items = ("no coarse/fine sampling", "no occupancy grid", "no learning-rate decay", "pure PyTorch")
        k_rows = VGroup()
        for s in items:
            xm = VGroup(Line(UL * 0.1, DR * 0.1), Line(UR * 0.1, DL * 0.1)).set_stroke(GREY_A, 3)
            k_rows.add(VGroup(xm, en(s, FS_BODY, TXT)).arrange(RIGHT, buff=0.3))
        k_rows[-1][0].become(Dot(radius=0.07, color=GREY_A).move_to(k_rows[-1][0]))   # not "missing": a fact
        k_rows.arrange(DOWN, buff=0.32, aligned_edge=LEFT)
        k_note = en("so our timings are not comparable to the paper's", FS_LABEL, DIM)
        k_body = VGroup(k_title, k_rows, k_note).arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        k_rows.shift(RIGHT * 0.3)
        k_fr = RoundedRectangle(corner_radius=0.15, width=k_body.width + 1.0, height=k_body.height + 0.8)
        k_fr.set_stroke(GREY_B, 1.5, opacity=0.8).set_fill(CARD_FILL, 1)
        kcard = VGroup(k_fr, k_body)
        k_body.move_to(k_fr)
        kcard.move_to([0, (SAFE_TOP - 0.55 + SAFE_BOTTOM + 0.75) / 2, 0])
        ktag = kind_tag("Our experiment", "our code")
        ksrc2 = source_tag("occupancy grid: Instant-NGP arXiv:2201.05989 · App. E.2, p.15")
        ksrc1 = en("coarse/fine sampling: NeRF arXiv:2003.08934 · §5.2, p.8 · learning-rate decay: p.9", FS_TAG, DIM)
        ksrc1.move_to([SAFE_RIGHT - ksrc1.width / 2, ksrc2.get_top()[1] + 0.08 + ksrc1.height / 2, 0])

        self.cue("s9_07")
        t_out = self.now()
        # reading load of each text block in s9_05 / s9_06: words (numbers count) / seconds fully on screen
        loads = [("s9_05 judged box", wc(*box_words), t_box_in, t_box_out)]
        if inset is not None:
            loads += [("inset labels", inset["words_frame"], t_inset_in, t_out),
                      ("inset numbers", inset["words_text"], t_inset_in, t_itext_out or t_out)]
        if tpanel is not None:
            loads.append(("trend panel", t_words, t_panel_in, t_out))
        r0 = self.rel("s9_05")
        r6 = self.rel("s9_06") if has6 else r0
        for name, n_w, ta, tb in loads:
            if ta is None or tb is None:
                continue
            r = n_w / max(1e-6, tb - ta)
            print(f"[seg9] reading load {name}: on {ta - r0:.2f}-{tb - r0:.2f} s after s9_05 starts "
                  f"({ta - r6:+.2f}..{tb - r6:+.2f} s vs s9_06): {n_w} words / "
                  f"{tb - ta:.2f} s = {r:.2f} words/s" + ("  (above 3)" if r > 3 else ""))
        w = self.fit("s9_07", 0.4, 0.9, 0.8, 0.8, 0.8, 0.8, 0.9, 0.9)
        self.play(FadeOut(d_all), run_time=w[0])
        self.play(FadeIn(k_fr), FadeIn(k_title), FadeIn(ktag), run_time=w[1])
        for k in range(len(k_rows)):
            self.play(FadeIn(k_rows[k], shift=RIGHT * 0.15), run_time=w[2 + k])
        self.play(FadeIn(k_note), run_time=w[6])
        self.play(FadeIn(ksrc1), FadeIn(ksrc2), run_time=w[7])
        overlaps("s9_07", [("kcard", kcard), ("ktag", ktag), ("ksrc1", ksrc1), ("ksrc2", ksrc2)])
        self.check_safe("s9_07")

        self.finish()
