"""Segment 4: turning a string of samples into one colour (s4_01 .. s4_10).

s4_09 shows the peak-to-surface distance on the zoomed C3 plot (numbers from judgement.json,
re-checked against the CSV by ``c3_crosscheck``); s4_10 zooms out and morphs the same ray through the
training steps of C/meta.json ``ray_w_steps``.  Without s4_10 in the timeline the steps stay in the
second part of s4_09 (logged as a note).

    python render.py 4 [--draft]

Formulas follow NeRF arXiv:2003.08934 (Eq. 1, p.5; Eq. 2 and Eq. 3, p.6; Eq. 5, p.8) as quoted in
../facts.md section 2.  The alpha rewrites (T_i = prod(1 - alpha_j), w_i = T_i alpha_i) are ours and
carry a "Computed" tag.  Every number of the toy example comes from ``toy_example()``; the C3 ray
profile comes from our experiment files (exp/C/..., exp/judgement.json) and is drawn as a magenta
DATA PENDING box while those files do not exist.

Re-using the 4-sample toy ray (segment 5)
-----------------------------------------
Importing this module has no side effects (no rendering, no file access, no prints)::

    from seg4 import toy_example, ToyRay, fmt_num, rgb_hex

    toy = toy_example()                 # dict of numpy arrays, see its docstring
    ray = ToyRay(toy)                   # final state of segment 4 (T thickness, w bars, colour blocks,
                                        # alpha boxes, pixel = colour after the white background)
    self.add(ray)                       # or FadeIn(ray)

Named parts (all Mobjects, absolute frame coordinates; move the whole ToyRay if needed):

    ray.camera, ray.cam_line, ray.cam_label     camera dot, its line to the pixel, "camera"
    ray.image_plane, ray.pixel, ray.pix_label   short image-plane line, pixel square, "pixel"
    ray.segs[k]          k = 0..4: ray piece before sample k+1 (k = 4: after sample 4);
                         thickness = T_{k+1} * RAY_H (TEAL_C)
    ray.boxes[i]         i = 0..3: sample i+1, drawn as an "alpha box" on the ray: VGroup(back, fill, frame);
                         fill height = alpha_i * BOX_H (BLUE_C).  This is the density glyph
                         ("sigma bar"): up = more opaque.  ray.sigma_bars is the same VGroup.
    ray.w_bars[i]        yellow weight bar above sample i+1, height = w_i * BAR_SCALE (w_1 = 0: zero height)
    ray.blocks[i]        colour block c_i (exact RGB of the sample), above the w bar
    ray.wall             white background at the far end (only when ToyRay(..., wall=True))
    ray.sample_x         x of the 4 samples;  ray.ray_y  y of the ray;  ray.toy  the numbers

Builders for other states: ``ray.make_segs(T)`` (e.g. ``np.ones(5)`` for an un-attenuated ray),
``ray.make_fill(i, alpha)``, ``ray.make_w_bar(i, w)``; ``toy_table(toy)`` gives the number table
(rows sd / alpha / T / w / c above the samples).

Experiment data root: ``exp/`` (via common.need).  For a layout test with stand-in files set the
shared environment variable EP02_EXP_DIR (common.py) to a folder outside exp/ (C/..., judgement.json).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

from common import *  # noqa: F401,F403

# ================================================================== toy example (all numbers computed)
TOY_DELTA = 0.1
TOY_SIGMAS = (0.0, 10 * math.log(2), 10 * math.log(2), 10 * math.log(2))
TOY_COLORS = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))   # blue, red, red, green
TOY_BG = (1.0, 1.0, 1.0)                                                            # our setup: white background

# Values written in ../outline.md (segment 4, point 4).  Used ONLY to check the computation; never displayed.
_OUTLINE_CHECK = dict(alpha=(0, .5, .5, .5), T=(1, 1, .5, .25), w=(0, .5, .25, .125),
                      C=(0.75, 0.125, 0), T_left=0.125, C_bg=(0.875, 0.25, 0.125))


def toy_example(delta=TOY_DELTA, sigmas=TOY_SIGMAS, colors=TOY_COLORS, bg=TOY_BG):
    """NeRF Eq. 3 on a handful of samples (equal spacing ``delta``).

    Returns a dict:
      sd       sigma_i * delta_i                       (N,)
      alpha    1 - exp(-sigma_i delta_i)               (N,)
      T        T_1 .. T_{N+1}, T_i = exp(-sum_{j<i} sigma_j delta_j)   (N+1,)  (T[N] = light left)
      w        T_i * (1 - exp(-sigma_i delta_i))       (N,)
      colors   c_i                                     (N, 3)
      partial  colour after adding samples 1..k        (N, 3)
      C        C-hat = sum w_i c_i                     (3,)
      T_left   T_{N+1}
      C_bg     C + T_left * bg                         (3,)   (our renderer: leftover light -> white)
    T is also computed as prod_{j<i}(1 - alpha_j) and checked against the paper's form.
    """
    sig = np.asarray(sigmas, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64)
    n = len(sig)
    sd = sig * delta
    alpha = 1.0 - np.exp(-sd)
    T = np.exp(-np.concatenate([[0.0], np.cumsum(sd)]))              # paper: exp(-sum sigma_j delta_j)
    T_prod = np.concatenate([[1.0], np.cumprod(1.0 - alpha)])        # rewrite: prod (1 - alpha_j)
    assert np.allclose(T, T_prod, atol=1e-12), (T, T_prod)
    w = T[:n] * (1.0 - np.exp(-sd))                                   # Eq. 5 form
    assert np.allclose(w, T[:n] * alpha, atol=1e-12)
    contrib = w[:, None] * cols
    partial = np.cumsum(contrib, axis=0)
    C = partial[-1]
    T_left = float(T[n])
    C_bg = C + T_left * np.asarray(bg, dtype=np.float64)
    return dict(delta=delta, sigma=sig, sd=sd, alpha=alpha, T=T, w=w, colors=cols, partial=partial,
                C=C, T_left=T_left, C_bg=C_bg, bg=np.asarray(bg, dtype=np.float64), sum_w=float(w.sum()))


def check_toy(toy, tol=1e-9):
    """Compare with the outline's hand-worked values; raise (stop) on any difference."""
    bad = []
    for k, ref in _OUTLINE_CHECK.items():
        got = np.asarray(toy[k] if k != "T" else toy["T"][:4], dtype=np.float64)
        if not np.allclose(got, np.asarray(ref, dtype=np.float64), atol=tol):
            bad.append(f"{k}: computed {got.tolist()} vs outline {ref}")
    if bad:
        raise ValueError("toy example differs from outline: " + "; ".join(bad))


def fmt_num(x, nd=3):
    """0.5 -> '0.5', 0.6931 -> '0.693', 1.0 -> '1', -0.0 -> '0'."""
    v = round(float(x), nd)
    if abs(v) < 0.5 * 10 ** -nd:
        v = 0.0
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def fmt_rgb(c, nd=3):
    return "(" + ", ".join(fmt_num(x, nd) for x in c) + ")"


def tex_rgb(c, nd=3):
    return r"(" + r",\ ".join(fmt_num(x, nd) for x in c) + r")"


def rgb_hex(c):
    """Exact 8-bit colour of an RGB triple in [0, 1]."""
    v = [int(round(255 * min(max(float(x), 0.0), 1.0))) for x in c]
    return "#{:02X}{:02X}{:02X}".format(*v)


# ================================================================== reusable toy ray
RAY_Y = -0.25
CAM_X = -6.0
PIX_X = -5.4
PIX_S = 0.34
SAMPLE_X = (-4.2, -2.85, -1.5, -0.15)
GAP = SAMPLE_X[1] - SAMPLE_X[0]
NEAR_X = SAMPLE_X[0] - GAP / 2          # bin edges used by the stratified-sampling picture
FAR_X = SAMPLE_X[-1] + GAP / 2
RAY_H = 0.22                            # ray thickness at T = 1
BOX_W, BOX_H = 0.28, 0.46               # alpha box (density glyph) on the ray
BAR_W, BAR_SCALE = 0.22, 1.1            # w bar width, height per unit weight
BAR_BASE = RAY_Y + BOX_H / 2 + 0.04
BLOCK_S, BLOCK_Y = 0.32, 0.95
COL_SIGMA, COL_T, COL_W = BLUE_C, TEAL_C, YELLOW


class ToyRay(VGroup):
    """The 4-sample toy ray (see module docstring).  Building it does not touch the scene."""

    def __init__(self, toy=None, T_thickness=True, alpha_fill=True, w_bars=True, blocks=True,
                 wall=False, labels=True, pixel_rgb="C_bg", **kw):
        super().__init__(**kw)
        self.toy = toy if toy is not None else toy_example()
        self.sample_x = list(SAMPLE_X)
        self.ray_y = RAY_Y
        n = len(self.sample_x)
        assert len(self.toy["alpha"]) == n
        # camera, image plane, pixel
        self.camera = Dot([CAM_X, RAY_Y, 0], radius=0.09, color=WHITE)
        self.cam_line = Line([CAM_X, RAY_Y, 0], [PIX_X - PIX_S / 2, RAY_Y, 0], color=GREY_B, stroke_width=2)
        self.image_plane = Line([PIX_X, RAY_Y - 0.4, 0], [PIX_X, RAY_Y + 0.4, 0], color=GREY_B, stroke_width=2)
        if isinstance(pixel_rgb, str):
            pixel_rgb = self.toy[pixel_rgb]
        self.pixel = Square(PIX_S).move_to([PIX_X, RAY_Y, 0]).set_stroke(WHITE, 2)
        self.pixel.set_fill(rgb_hex(pixel_rgb) if pixel_rgb is not None else BG, 1)
        self.pixel.set_z_index(6)
        self.cam_label = en("camera", FS_SMALL, DIM).next_to(self.camera, UP, buff=0.5)
        if self.cam_label.get_left()[0] < SAFE_LEFT + 0.03:
            self.cam_label.shift((SAFE_LEFT + 0.03 - self.cam_label.get_left()[0]) * RIGHT)
        self.pix_label = en("pixel", FS_SMALL, DIM).move_to([PIX_X, RAY_Y - 0.62, 0])
        # ray pieces (thickness = T), alpha boxes, w bars, colour blocks
        self.segs = self.make_segs(self.toy["T"] if T_thickness else np.ones(n + 1))
        self.boxes = VGroup(*[self._box(i, self.toy["alpha"][i] if alpha_fill else 0.0) for i in range(n)])
        self.sigma_bars = self.boxes
        self.w_bars = VGroup(*[self.make_w_bar(i, self.toy["w"][i]) for i in range(n)])
        self.blocks = VGroup(*[self.make_block(i) for i in range(n)])
        self.wall = Rectangle(width=0.12, height=0.46).set_fill(WHITE, 1).set_stroke(GREY_B, 1)
        self.wall.move_to([FAR_X + 0.06, RAY_Y, 0])
        self.add(self.cam_line, self.camera, self.image_plane, self.segs, self.boxes, self.pixel)
        if labels:
            self.add(self.cam_label, self.pix_label)
        if w_bars:
            self.add(self.w_bars)
        if blocks:
            self.add(self.blocks)
        if wall:
            self.add(self.wall)

    # ---- builders
    def seg_span(self, k):
        xs = [PIX_X + PIX_S / 2] + self.sample_x + [FAR_X]
        return xs[k], xs[k + 1]

    def make_segs(self, T):
        g = VGroup()
        for k in range(len(self.sample_x) + 1):
            x0, x1 = self.seg_span(k)
            r = Rectangle(width=x1 - x0, height=max(float(T[k]) * RAY_H, 0.004))
            r.set_fill(COL_T, 0.9).set_stroke(width=0).move_to([(x0 + x1) / 2, RAY_Y, 0])
            g.add(r)
        g.set_z_index(1)
        return g

    def make_fill(self, i, a):
        h = max(float(a) * BOX_H, 0.001)
        r = Rectangle(width=BOX_W, height=h).set_fill(COL_SIGMA, 0.95 if a > 0 else 0).set_stroke(width=0)
        r.move_to([self.sample_x[i], RAY_Y - BOX_H / 2 + h / 2, 0])
        r.set_z_index(3)
        return r

    def _box(self, i, a):
        x = self.sample_x[i]
        back = Rectangle(width=BOX_W, height=BOX_H).set_fill(BG, 1).set_stroke(width=0).move_to([x, RAY_Y, 0])
        frame = Rectangle(width=BOX_W, height=BOX_H).set_stroke(GREY_A, 2).set_fill(opacity=0).move_to([x, RAY_Y, 0])
        back.set_z_index(2)
        frame.set_z_index(4)
        return VGroup(back, self.make_fill(i, a), frame)

    def make_w_bar(self, i, w):
        h = max(float(w) * BAR_SCALE, 0.001)
        r = Rectangle(width=BAR_W, height=h).set_fill(COL_W, 0.95 if w > 0 else 0).set_stroke(width=0)
        r.move_to([self.sample_x[i], BAR_BASE + h / 2, 0])
        return r

    def make_block(self, i):
        b = Square(BLOCK_S).set_fill(rgb_hex(self.toy["colors"][i]), 1).set_stroke(GREY_B, 1.5)
        return b.move_to([self.sample_x[i], BLOCK_Y, 0])


def toy_table(toy, x_cols=SAMPLE_X, head_x=-5.75, y0=3.0, dy=0.4):
    """Number table above the samples: rows sd, alpha, T, w, c (top to bottom).

    Returns VGroup(heads, *rows); ``tab.heads[name]`` and ``tab.cells[name]`` (VGroup, one per sample).
    """
    n = len(toy["alpha"])
    spec = [("sd", r"\sigma_i\delta_i", [fmt_num(v) for v in toy["sd"]], COL_SIGMA),
            ("alpha", r"\alpha_i", [fmt_num(v) for v in toy["alpha"]], COL_SIGMA),
            ("T", r"T_i", [fmt_num(v) for v in toy["T"][:n]], COL_T),
            ("w", r"w_i", [fmt_num(v) for v in toy["w"]], COL_W),
            ("c", r"\mathbf{c}_i", [tex_rgb(c) for c in toy["colors"]], TXT)]
    tab = VGroup()
    tab.heads, tab.cells = {}, {}
    for r, (name, head, vals, col) in enumerate(spec):
        y = y0 - r * dy
        h = MathTex(head, font_size=30, color=col).move_to([head_x, y, 0])
        cells = VGroup(*[MathTex(v, font_size=26 if name != "c" else 24, color=col if name != "c" else TXT)
                         .move_to([x, y, 0]) for v, x in zip(vals, x_cols)])
        tab.heads[name], tab.cells[name] = h, cells
        tab.add(h, cells)
    return tab


# ================================================================== packets of light (flow animation)
def _interp_keys(keys, a):
    """keys: [(x, y, w, h), ...]; position along the polyline proportional to travelled distance."""
    k = np.asarray(keys, dtype=np.float64)
    d = np.maximum(np.hypot(np.diff(k[:, 0]), np.diff(k[:, 1])), 0.04)
    cum = np.concatenate([[0.0], np.cumsum(d)]) / d.sum()
    j = int(np.clip(np.searchsorted(cum, a, side="right") - 1, 0, len(d) - 1))
    u = 0.0 if cum[j + 1] == cum[j] else (a - cum[j]) / (cum[j + 1] - cum[j])
    return k[j] + (k[j + 1] - k[j]) * float(np.clip(u, 0, 1))


def packet_keys(toy, start, passes, x_pix=PIX_X, pk_w=0.2):
    """Keyframes for light leaving ``start`` (x, y, w, h, amount) and travelling left along the ray,
    losing a factor (1 - alpha_j) inside every sample box j in ``passes`` (ordered right to left)."""
    x, y, w, h, amt = start
    keys = [(x, y, w, h)]
    if y != RAY_Y:
        keys.append((x, RAY_Y, pk_w, amt * RAY_H))
    cur = amt
    for j in passes:
        xj = SAMPLE_X[j]
        keys.append((xj + BOX_W / 2, RAY_Y, pk_w, cur * RAY_H))
        cur *= 1.0 - float(toy["alpha"][j])
        keys.append((xj - BOX_W / 2, RAY_Y, pk_w, cur * RAY_H))
    if keys[-1][3] > 1e-6:
        keys.append((x_pix, RAY_Y, pk_w, cur * RAY_H))
    return keys, cur


def packet(keys, color):
    x, y, w, h = keys[0]
    m = Rectangle(width=w, height=max(h, 1e-3)).set_fill(color, 1).set_stroke(width=0).move_to([x, y, 0])
    m.set_z_index(5)

    def upd(mob, a):
        px, py, pw, ph = _interp_keys(keys, a)
        mob.stretch_to_fit_width(max(pw, 1e-3))
        mob.stretch_to_fit_height(max(ph, 1e-3))
        mob.set_fill(opacity=1 if ph > 2e-3 else 0)
        mob.move_to([px, py, 0])

    return m, UpdateFromAlphaFunc(m, upd)


# ================================================================== formulas
FX0 = 1.5          # left edge of the formula column


def tag_text(s, color=DIM):
    return en(s, FS_SMALL, color)


def formula_row(tex_parts, tag, tag_color=DIM, lhs_color=None, align_eq_x=None, font_size=30):
    """MathTex row with a provenance tag on the right of the formula column.

    ``align_eq_x``: put the row's first '=' at this x (rewrite rows hang under the paper row)."""
    m = MathTex(*tex_parts, font_size=font_size, color=TXT)
    if lhs_color is not None:
        m[0].set_color(lhs_color)
    eq_idx = tex_parts.index("=")
    if align_eq_x is None:
        m.shift((FX0 - m.get_left()[0]) * RIGHT)
    else:
        m.shift((align_eq_x - m[eq_idx].get_center()[0]) * RIGHT)
    t = tag_text(tag, tag_color)
    left = m.get_left()[0]
    room = SAFE_RIGHT - 0.25 - t.width - left
    if m.width <= room:
        t.move_to([SAFE_RIGHT - t.width / 2, m.get_center()[1], 0])
    else:                                   # too wide for formula + tag: tag goes on its own line below
        if m.width > SAFE_RIGHT - left:
            m.scale((SAFE_RIGHT - left) / m.width, about_point=[left, m.get_center()[1], 0])
        t.move_to([SAFE_RIGHT - t.width / 2, m.get_bottom()[1] - 0.08 - t.height / 2, 0])
    g = VGroup(m, t)
    g.tex, g.tag, g.eq = m, t, m[eq_idx]
    return g


def stack_rows(rows, y_top, gaps):
    """Place rows top-down; gaps[k] = vertical gap above row k (k >= 1)."""
    y = y_top
    for k, r in enumerate(rows):
        if k:
            y -= gaps[k]
        r.shift((y - r.get_top()[1]) * UP)
        y = r.get_bottom()[1]
    return y


def row_in(row, dx=0.1):
    """Slide a formula row in from the right without pushing its right-flush provenance tag past the
    safe area: only the formula slides (by at most the room left to SAFE_RIGHT), the tag fades in place."""
    sh = min(dx, max(0.0, SAFE_RIGHT - row.tex.get_right()[0]))
    return [FadeIn(row.tex, shift=LEFT * sh), FadeIn(row.tag)]


def text_range(text_str, sub):
    """Glyph index range of substring ``sub`` inside Text(text_str) (Text drops whitespace glyphs)."""
    i = text_str.index(sub)
    a = len("".join(text_str[:i].split()))
    b = a + len("".join(sub.split()))
    return a, b


# ================================================================== C3 data (our experiment)
C3_ZOOM_HALF = 0.06         # zoom window = [gt_depth - half, gt_depth + half], scene units; fixed, not data-picked
C3_ZOOM_MIN_SAMPLES = 8     # fewer evaluated samples than this inside the window -> MISMATCH, no zoom
S4_10_MIN_HOLD = 0.5        # requirement floor (script.json s4_10 visual: each training step on screen >= 0.5 s);
                            # run times still come from fit(); this only re-balances them when a hold falls short


def clip_polyline(t, v, lo, hi):
    """Samples of (t, v) with lo <= t <= hi, plus linearly interpolated end points at lo / hi."""
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    idx = np.nonzero((t >= lo) & (t <= hi))[0]
    if len(idx) == 0:
        return np.array([]), np.array([])
    tt, vv = list(t[idx]), list(v[idx])
    i0, i1 = idx[0], idx[-1]
    if i0 > 0 and t[i0] > lo:
        f = (lo - t[i0 - 1]) / (t[i0] - t[i0 - 1])
        tt.insert(0, lo)
        vv.insert(0, v[i0 - 1] + f * (v[i0] - v[i0 - 1]))
    if i1 < len(t) - 1 and t[i1] < hi:
        f = (hi - t[i1]) / (t[i1 + 1] - t[i1])
        tt.append(hi)
        vv.append(v[i1] + f * (v[i1 + 1] - v[i1]))
    return np.array(tt), np.array(vv)


def _read_csv_cols(path, cols):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {c: np.array([float(r[c]) for r in rows], dtype=np.float64) for c in cols}


def c3_gap_text(wmax_minus_gt, mean_delta=None):
    """On-screen (and narration) wording of the peak-to-surface distance.

    distance = |wmax_minus_gt|, 3 decimals, '< 0.001' when it rounds to 0.000;
    gaps = distance / mean_delta, 1 decimal, '< 0.1' when it rounds to 0.0 (None without mean_delta).
    """
    dist = abs(float(wmax_minus_gt))
    d_txt = f"{dist:.3f}" if round(dist, 3) > 0 else "< 0.001"
    g_txt = None
    if mean_delta is not None:
        gaps = dist / float(mean_delta)
        g_txt = f"{gaps:.1f}" if round(gaps, 1) > 0 else "< 0.1"
    return d_txt, g_txt


def load_c3():
    """Everything C3 needs, or the list of missing inputs.  Never invents a value.

    Reads (via common.need, root exp/ or env EP02_EXP_DIR for layout tests):
      C/rays.json            rays{name: gt_depth, test_view, row, col, rule}, samples, final_step
      C/ray_<name>.csv       t, w (final model)
      C/meta.json            ray_w_steps, test_view_ids
      C/ray_<name>_step<s>.csv  t, w
      C/snap/view<v>_step<final>_rgb.png
      judgement.json         C3_rays[name]{gt_depth, med_depth, wmax_minus_gt, ...}; D.mean_delta
    """
    d = dict(missing=[], name=None, curve=None, steps=[], step_curves={}, med_t=None, image=None,
             wmax_minus_gt=None, mean_delta=None)
    rp = need("C/rays.json")
    mp = need("C/meta.json")
    jp = need("judgement.json")
    if rp is None:
        d["missing"].append("C/rays.json")
        return d
    rj = json.loads(Path(rp).read_text(encoding="utf-8"))
    rays = rj["rays"]
    names = list(rays)
    pick = [n for n in names if "box" in n.lower() or "box" in str(rays[n].get("rule", "")).lower()]
    print(f"[seg4] C/rays.json rays: {names}; box-face ray -> {pick[:1]}")
    if not pick:
        d["missing"].append("box-face ray in C/rays.json")
        return d
    name = pick[0]
    r = rays[name]
    d.update(name=name, ray=r, samples=rj.get("samples"), final_step=rj.get("final_step"), gt=float(r["gt_depth"]))
    cp = need(f"C/ray_{name}.csv")
    if cp is None:
        d["missing"].append(f"C/ray_{name}.csv")
    else:
        d["curve"] = _read_csv_cols(cp, ["t", "w"])
    if jp is not None:
        jd = json.loads(Path(jp).read_text(encoding="utf-8"))
        jr = jd.get("C3_rays", {}).get(name)
        if jr is None:
            print(f"MISSING-DATA judgement.json:C3_rays.{name}")
            d["missing"].append(f"judgement.json:C3_rays.{name}")
        else:
            if abs(float(jr["gt_depth"]) - d["gt"]) > 1e-6:
                print(f"MISMATCH gt_depth: judgement.json {jr['gt_depth']} vs C/rays.json {d['gt']}")
            d["med_t"] = float(jr["med_depth"])
            d["wmax_minus_gt"] = float(jr["wmax_minus_gt"])
        md = jd.get("D", {}).get("mean_delta")
        if md is None:
            print("MISSING-DATA judgement.json:D.mean_delta")
        else:
            d["mean_delta"] = float(md)
    else:
        d["missing"].append("judgement.json")
    if mp is not None:
        meta = json.loads(Path(mp).read_text(encoding="utf-8"))
        steps = [int(s) for s in meta.get("ray_w_steps", [])]
        d["steps"] = steps
        for s in steps:
            p = need(f"C/ray_{name}_step{s}.csv")
            if p is None:
                d["missing"].append(f"C/ray_{name}_step{s}.csv")
            else:
                d["step_curves"][s] = _read_csv_cols(p, ["t", "w"])
        v = r["test_view"]
        if v not in meta.get("test_view_ids", [v]):
            print(f"[seg4] WARNING ray test_view {v} not in C/meta.json test_view_ids {meta.get('test_view_ids')}")
        ip = need(f"C/snap/view{v}_step{d['final_step']}_rgb.png")
        if ip is None:
            d["missing"].append(f"C/snap/view{v}_step{d['final_step']}_rgb.png")
        d["image"] = ip
    else:
        d["missing"].append("C/meta.json")
    return d


def c3_crosscheck(c3, tol=1e-6):
    """Recompute the s4_09 numbers from the raw files and compare them with judgement.json.

    Displayed values always come from judgement.json (SPEC.md rule 12: the T = 0.5 marker uses the
    official med value); this only prints them next to our own recomputation and prints
    "MISMATCH ..." for every disagreement.  Returns dict(med_minus_gt=..., checked=[...]) (judgement
    values; None when missing).  New helper for segment 4 only; load_c3() is unchanged.
    """
    out = dict(med_minus_gt=None, checked=[])
    name = c3.get("name")
    cp = need(f"C/ray_{name}.csv") if name else None
    jp = need("judgement.json")
    if cp is None or jp is None:
        return out
    jd = json.loads(Path(jp).read_text(encoding="utf-8"))
    jr = jd.get("C3_rays", {}).get(name, {})
    col = _read_csv_cols(cp, ["t", "w", "sigma", "T", "gt_depth"])
    t, w, sig, T = col["t"], col["w"], col["sigma"], col["T"]
    gt_csv = float(col["gt_depth"][0])
    ipk = int(np.argmax(w))
    wmax_csv = float(t[ipk]) - gt_csv
    med_csv = None
    for i in range(len(T) - 1):        # exp/meta.json depth_definitions["med"]: first interval with T_i > 0.5 >= T_{i+1}
        if T[i] > 0.5 >= T[i + 1] and sig[i] > 0:
            med_csv = float(t[i] + math.log(2.0 * T[i]) / sig[i])
            break

    def cmp(label, ours, theirs, tl=tol):
        if ours is None or theirs is None:
            print(f"MISMATCH {label}: ours {ours} vs judgement {theirs} (one side missing)")
            return
        ok = abs(float(ours) - float(theirs)) <= tl
        out["checked"].append(label)
        print(f"[seg4] check {label}: csv {float(ours):.8f}  judgement {float(theirs):.8f}  {'ok' if ok else ''}")
        if not ok:
            print(f"MISMATCH {label}: csv {float(ours):.8f} vs judgement {float(theirs):.8f}")

    cmp("gt_depth (csv vs C/rays.json)", gt_csv, c3.get("gt"))
    cmp("wmax_minus_gt", wmax_csv, jr.get("wmax_minus_gt"))
    cmp("med_depth", med_csv, jr.get("med_depth"))
    if jr.get("med_depth") is not None and c3.get("ray", {}).get("med_depth_512") is not None:
        cmp("med_depth (C/rays.json med_depth_512)", c3["ray"]["med_depth_512"], jr["med_depth"], 1e-5)
    if jr.get("med_minus_gt") is not None and jr.get("med_depth") is not None:
        cmp("med_minus_gt (= med_depth - gt_depth)", float(jr["med_depth"]) - float(jr["gt_depth"]),
            jr["med_minus_gt"])
        out["med_minus_gt"] = float(jr["med_minus_gt"])
    # mean sampling gap: judgement D.mean_delta vs D/bias.csv rows of the same selection
    dj = jd.get("D", {})
    sel = dict(kv.strip().split("=", 1) for kv in str(dj.get("selection", "")).split(",") if "=" in kv)
    bp = need("D/bias.csv")
    if bp is not None and sel and dj.get("mean_delta") is not None:
        with open(bp, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if all(r.get(k) == v for k, v in sel.items())]
        if rows:
            cmp(f"mean_delta (D/bias.csv {sel}, {len(rows)} rows)",
                float(np.mean([float(r["mean_delta"]) for r in rows])), dj["mean_delta"], 1e-7)
        else:
            print(f"MISMATCH mean_delta: no D/bias.csv rows for selection {sel}")
    return out


def nice_step(span, lo=4, hi=8):
    for s in (0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10):
        if lo <= span / s <= hi:
            return s
    return span / 5


def decimals_for(step):
    for d in range(0, 4):
        if abs(round(step * 10 ** d) - step * 10 ** d) < 1e-9:
            return d
    return 3


# ================================================================== scene
class Seg4(SegScene):
    SEG = 4

    def construct(self):
        sys.stdout.reconfigure(encoding="utf-8")
        toy = toy_example()
        check_toy(toy)
        n = len(toy["alpha"])
        print(f"[seg4] toy delta={toy['delta']}  sigma={[round(float(s), 6) for s in toy['sigma']]}")
        print(f"[seg4] toy sigma*delta={toy['sd'].round(6).tolist()}")
        print(f"[seg4] toy alpha={toy['alpha'].round(6).tolist()}")
        print(f"[seg4] toy T_1..T_5={toy['T'].round(6).tolist()}")
        print(f"[seg4] toy w={toy['w'].round(6).tolist()}  sum w={toy['sum_w']:.6f}")
        print(f"[seg4] toy C-hat={toy['C'].round(6).tolist()}  T_left={toy['T_left']:.6f}  "
              f"C+T_left*white={toy['C_bg'].round(6).tolist()}")
        print(f"[seg4] toy partial colours={toy['partial'].round(6).tolist()}")
        print(f"[seg4] colours: blocks={[rgb_hex(c) for c in toy['colors']]}  C-hat={rgb_hex(toy['C'])}  "
              f"C_bg={rgb_hex(toy['C_bg'])}")

        ray = ToyRay(toy)          # final-state reference (targets)
        src_main = source_tag("NeRF arXiv:2003.08934")

        # ============================================================ s4_01  Eq. 1
        self.cue("s4_01")
        eq1a = MathTex(r"C(\mathbf{r})", r"=", r"\int_{t_n}^{t_f}", r"T(t)", r"\,\sigma(\mathbf{r}(t))",
                       r"\,\mathbf{c}(\mathbf{r}(t),\mathbf{d})", r"\,dt", r",", font_size=46, color=TXT)
        eq1b = MathTex(r"\text{where}\quad", r"T(t)", r"=",
                       r"\exp\!\Big(-\int_{t_n}^{t}\sigma(\mathbf{r}(s))\,ds\Big)", font_size=40, color=TXT)
        eq1a[3].set_color(COL_T)
        eq1a[4].set_color(COL_SIGMA)
        eq1b[1].set_color(COL_T)
        eq1a.move_to([0, 1.55, 0])
        eq1b.move_to([0, -0.35, 0])
        eq1 = VGroup(eq1a, eq1b)
        lab_sig = en("density", FS_LABEL, COL_SIGMA).next_to(eq1a[4], DOWN, buff=0.3)
        lab_col = en("color", FS_LABEL, TXT).next_to(eq1a[5], DOWN, buff=0.3)
        lab_sig.set_y(lab_col.get_y())
        ul_sig = Underline(eq1a[4], color=WHITE, buff=0.08)
        ul_col = Underline(eq1a[5], color=WHITE, buff=0.08)
        tbox = SurroundingRectangle(eq1a[3], color=COL_T, buff=0.08, stroke_width=3)
        tnote = en("T(t), transmittance: chance the light gets this far unblocked", FS_LABEL, COL_T)
        tnote.move_to([eq1a[3].get_x(), eq1a.get_top()[1] + 0.55, 0])
        if tnote.get_left()[0] < SAFE_LEFT:
            tnote.shift((SAFE_LEFT - tnote.get_left()[0]) * RIGHT)
        src1 = source_tag("NeRF arXiv:2003.08934 · Eq. 1, p.5")
        ptag = kind_tag("Paper")
        w = self.fit("s4_01", 2.2, 1.3, 1.1, 1.6, 1.1)
        self.play(Write(eq1a), FadeIn(src1), FadeIn(ptag), run_time=w[0])
        self.play(FadeIn(eq1b, shift=UP * 0.1), run_time=w[1])
        self.play(Create(ul_sig), FadeIn(lab_sig), run_time=w[2])
        self.play(Create(tbox), FadeIn(tnote, shift=DOWN * 0.1), run_time=w[3])
        self.play(Create(ul_col), FadeIn(lab_col), run_time=w[4])
        self.check_safe("s4_01")

        # ============================================================ s4_02  samples, delta, alpha
        self.cue("s4_02")
        mini_tag = tag_text("continuous form · NeRF Eq. 1, p.5")
        segs = ray.make_segs(np.ones(n + 1))            # un-attenuated ray until T is introduced
        boxes0 = VGroup(*[ray._box(i, 0.0) for i in range(n)])
        base = VGroup(ray.cam_line, ray.camera, ray.image_plane, segs, boxes0, ray.cam_label, ray.pix_label)
        pixel = ray.pixel.copy().set_fill(BG, 1)
        # delta dimension lines under the samples
        dims, dlabs = VGroup(), VGroup()
        for i in range(n - 1):
            xa, xb = SAMPLE_X[i], SAMPLE_X[i + 1]
            yl = RAY_Y - BOX_H / 2 - 0.14
            dims.add(VGroup(Line([xa, yl, 0], [xb, yl, 0], color=GREY_B, stroke_width=1.5),
                            Line([xa, yl - 0.07, 0], [xa, yl + 0.07, 0], color=GREY_B, stroke_width=1.5),
                            Line([xb, yl - 0.07, 0], [xb, yl + 0.07, 0], color=GREY_B, stroke_width=1.5)))
            dlabs.add(MathTex(r"\delta", font_size=28, color=TXT).move_to([(xa + xb) / 2, yl - 0.25, 0]))
        f_delta = formula_row([r"\delta_i", "=", r"t_{i+1}-t_i"], "Eq. 3, p.6")
        f_alpha = formula_row([r"\alpha_i", "=", r"1-\exp(-\sigma_i\delta_i)"], "p.6", lhs_color=COL_SIGMA)
        f_T = formula_row([r"T_i", "=", r"\exp\!\Big(-\sum\nolimits_{j=1}^{i-1}\sigma_j\delta_j\Big)"],
                          "Eq. 3, p.6", lhs_color=COL_T)
        f_Tr = formula_row(["=", r"\prod\nolimits_{j=1}^{i-1}(1-\alpha_j)"], "Computed", TEAL_B,
                           align_eq_x=f_T.eq.get_x())
        f_w = formula_row([r"w_i", "=", r"T_i\,\big(1-\exp(-\sigma_i\delta_i)\big)"], "Eq. 5, p.8",
                          lhs_color=COL_W)
        f_wr = formula_row(["=", r"T_i\,\alpha_i"], "Computed", TEAL_B, align_eq_x=f_w.eq.get_x())
        f_C = formula_row([r"\hat{C}(\mathbf{r})", "=",
                           r"\sum\nolimits_{i=1}^{N} T_i\,\big(1-\exp(-\sigma_i\delta_i)\big)\,\mathbf{c}_i"],
                          "Eq. 3, p.6")
        f_Cr = formula_row(["=", r"\sum\nolimits_{i=1}^{N} w_i\,\mathbf{c}_i"], "cf. Eq. 5, p.8",
                           align_eq_x=f_C.eq.get_x())
        frows = [f_delta, f_alpha, f_T, f_Tr, f_w, f_wr, f_C, f_Cr]
        fbottom = stack_rows(frows, 3.05, [0, 0.2, 0.28, 0.1, 0.28, 0.1, 0.28, 0.1])
        print(f"[seg4] formula column bottom y = {fbottom:.2f}; widths "
              f"{[round(float(r.tex.width), 2) for r in frows]}")
        ktag = kind_tag("Computed", "toy example")
        # Eq. 1 shrinks into the lower-left corner (top-right holds the provenance tag)
        eq1_target = eq1.copy().scale(0.5)
        eq1_target.move_to([SAFE_LEFT + eq1_target.width / 2, -1.85, 0])
        mini_tag.next_to(eq1_target, DOWN, buff=0.14, aligned_edge=LEFT).shift(UP * 0.05)   # descenders stay out of the bottom 12 %
        w = self.fit("s4_02", 1.2, 1.0, 1.9, 2.4)
        # one play, three stages: annotations leave, Eq. 1 shrinks into the corner, then the ray labels and tags
        # fade in (so nothing sits on the moving formula and the formula never slides over camera / pixel)
        st_out = lambda t: smooth(min(1.0, t / 0.3))
        st_move = lambda t: smooth(min(1.0, max(0.0, (t - 0.3) / 0.45)))
        st_in = lambda t: smooth(min(1.0, max(0.0, (t - 0.8) / 0.2)))
        self.play(FadeOut(VGroup(ul_sig, ul_col, tbox, tnote, lab_sig, lab_col), rate_func=st_out),
                  FadeOut(src1, rate_func=st_out), FadeOut(ptag, rate_func=st_out),
                  Transform(eq1, eq1_target, rate_func=st_move),
                  FadeIn(src_main, rate_func=st_in), FadeIn(mini_tag, rate_func=st_in),
                  FadeIn(VGroup(ray.cam_line, ray.camera, ray.image_plane, pixel, ray.cam_label, ray.pix_label),
                         rate_func=st_in),
                  run_time=w[0])
        self.play(GrowFromEdge(segs, LEFT), FadeIn(boxes0), run_time=w[1])
        self.play(FadeIn(dims), FadeIn(dlabs), *row_in(f_delta), run_time=w[2])
        fills = [ray.make_fill(i, toy["alpha"][i]) for i in range(n)]
        self.play(*row_in(f_alpha), FadeIn(ktag),
                  *[Transform(boxes0[i][1], fills[i]) for i in range(n)], run_time=w[3])
        self.check_safe("s4_02")

        # ============================================================ s4_03  T, w, C-hat
        self.cue("s4_03")
        segsT = ray.make_segs(toy["T"])
        tlabs = VGroup()
        for k in range(n + 1):
            x0, x1 = ray.seg_span(k)
            lab = MathTex(fmt_num(toy["T"][k]), font_size=26, color=COL_T)
            xl = (x0 + x1) / 2
            if k == n:          # last piece is short: keep its label clear of sample 4's box and w bar
                xl = max(xl, x0 + BOX_W / 2 + 0.06 + lab.width / 2)
            tlabs.add(lab.move_to([xl, RAY_Y + 0.4, 0]))
        bars = VGroup(*[ray.make_w_bar(i, toy["w"][i]) for i in range(n)])
        blocks = VGroup(*[ray.make_block(i) for i in range(n)])
        w = self.fit("s4_03", 2.6, 1.6, 2.1, 1.3, 1.6, 1.4)
        self.play(*row_in(f_T), Transform(segs, segsT), FadeIn(tlabs), run_time=w[0])
        self.play(*row_in(f_Tr), run_time=w[1])
        self.play(*row_in(f_w), *[GrowFromEdge(b, DOWN) for b in bars], run_time=w[2])
        self.play(*row_in(f_wr), run_time=w[3])
        self.play(*row_in(f_C), FadeIn(blocks, shift=DOWN * 0.1), run_time=w[4])
        self.play(*row_in(f_Cr), Circumscribe(pixel, color=WHITE, buff=0.06), run_time=w[5])
        self.check_safe("s4_03")

        # ============================================================ s4_04  alpha compositing quote
        self.cue("s4_04")
        qs1 = "“...is trivially differentiable and reduces to"
        qs2 = "traditional alpha compositing...”"
        q1 = en(qs1, FS_LABEL, TXT)
        q2 = en(qs2, FS_LABEL, TXT)
        qa = tag_text("NeRF p.6, §4")
        quote = VGroup(q1, q2, qa).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        quote.move_to([SAFE_LEFT + 0.25 + quote.width / 2, -2.05, 0])
        qbar = Line(quote.get_corner(UL) + LEFT * 0.18 + UP * 0.05, quote.get_corner(DL) + LEFT * 0.18 + DOWN * 0.05,
                    color=GREY_B, stroke_width=3)
        a, b = text_range(qs2, "alpha compositing")
        ul_ac = Underline(VGroup(*q2[a:b]), color=WHITE, buff=0.06)
        a, b = text_range(qs1, "differentiable")
        ul_df = Underline(VGroup(*q1[a:b]), color=WHITE, buff=0.06)
        pq = inline_tag("Paper")
        pq.next_to(qa, RIGHT, buff=0.25)
        w = self.fit("s4_04", 0.45, 1.6, 1.4, 1.6, 1.2)
        self.play(FadeOut(eq1), FadeOut(mini_tag), run_time=w[0])
        self.play(FadeIn(quote), Create(qbar), FadeIn(pq), run_time=w[1])
        self.play(Create(ul_ac), run_time=w[2])
        self.play(LaggedStart(*[boxes0[i][2].animate.set_stroke(WHITE, 4.5) for i in range(1, n)], lag_ratio=0.3),
                  run_time=w[3])
        self.play(Create(ul_df), *[boxes0[i][2].animate.set_stroke(GREY_A, 2) for i in range(1, n)],
                  run_time=w[4])
        self.check_safe("s4_04")

        # ============================================================ s4_05  toy example: sd, alpha
        self.cue("s4_05")
        tab = toy_table(toy)
        dlabs01 = VGroup(*[MathTex(r"\delta = " + fmt_num(toy["delta"]), font_size=26, color=TXT).move_to(d)
                           for d in dlabs])
        w = self.fit("s4_05", 0.45, 2.2, 1.9, 2.3)
        self.play(FadeOut(VGroup(quote, qbar, ul_ac, ul_df, pq)), run_time=w[0])
        self.play(FadeIn(tab.heads["sd"]), FadeIn(tab.heads["alpha"]),
                  LaggedStart(*[FadeIn(c) for c in tab.cells["sd"]], lag_ratio=0.2),
                  FadeOut(dlabs, rate_func=lambda t: smooth(min(1.0, 2 * t))),      # no Transform: it garbles the glyphs
                  FadeIn(dlabs01, rate_func=lambda t: smooth(max(0.0, 2 * t - 1))), run_time=w[1])
        ul_sd0 = Underline(tab.cells["sd"][0], color=WHITE, buff=0.05, stroke_width=3)
        self.play(Circumscribe(blocks[0], color=WHITE, buff=0.06), Circumscribe(boxes0[0], color=WHITE, buff=0.06),
                  Create(ul_sd0), run_time=w[2])
        self.play(LaggedStart(*[FadeIn(c) for c in tab.cells["alpha"]], lag_ratio=0.2),
                  *[Indicate(boxes0[i][1], color=WHITE, scale_factor=1.0) for i in range(1, n)],
                  FadeOut(ul_sd0), run_time=w[3])
        self.check_safe("s4_05")

        # ============================================================ s4_06  T, w, c; flows into the pixel
        self.cue("s4_06")
        R1, R2, R3, R4 = -1.38, -1.85, -2.3, -2.72
        empty_lab = en("empty space: its color doesn't reach the pixel", FS_SMALL, GREY_B)
        empty_lab.move_to([SAFE_LEFT + 0.1 + empty_lab.width / 2, R1, 0])
        empty_ptr = Arrow([SAMPLE_X[0], R1 + 0.17, 0], [SAMPLE_X[0], RAY_Y - BOX_H / 2 - 0.03, 0], buff=0.02,
                          color=GREY_B, stroke_width=2, tip_length=0.12, max_tip_length_to_length_ratio=0.25)
        readC = MathTex(r"\hat{C}", "=", tex_rgb(toy["C"]), font_size=30, color=TXT)
        readC.move_to([SAFE_LEFT + 0.1 + readC.width / 2, R2, 0])
        swC = Square(0.3).set_fill(rgb_hex(toy["C"]), 1).set_stroke(GREY_B, 1.5).next_to(readC, RIGHT, buff=0.2)
        left_lab = en("leftover → white background (our setup)", FS_SMALL, TXT)
        left_lab.move_to([SAFE_LEFT + 0.1 + left_lab.width / 2, R3, 0])
        readB = MathTex(r"\hat{C}", "+", fmt_num(toy["T_left"]), r"\times", tex_rgb(toy["bg"]), "=",
                        tex_rgb(toy["C_bg"]), font_size=30, color=TXT)
        readB.move_to([SAFE_LEFT + 0.1 + readB.width / 2, R4, 0])
        swB = Square(0.3).set_fill(rgb_hex(toy["C_bg"]), 1).set_stroke(GREY_B, 1.5).next_to(readB, RIGHT, buff=0.2)
        surf = en("surface", 22, ORANGE)
        surf.move_to([SAMPLE_X[1] - BAR_W / 2 - 0.12 - surf.width / 2, BAR_BASE + 0.46, 0])
        wall = ray.wall.copy()
        # packets: block i -> its box (emits alpha_i), then left through samples i-1..1, into the pixel
        pk_blue, an_blue = packet(packet_keys(toy, (SAMPLE_X[0], BLOCK_Y, BLOCK_S, BLOCK_S, toy["alpha"][0]), [])[0],
                                  rgb_hex(toy["colors"][0]))
        flows, arrive = [], []
        for i in range(1, n):
            keys, got = packet_keys(toy, (SAMPLE_X[i], BLOCK_Y, BLOCK_S, BLOCK_S, toy["alpha"][i]),
                                    list(range(i - 1, -1, -1)))
            assert abs(got - toy["w"][i]) < 1e-12, (i, got, toy["w"][i])
            flows.append(packet(keys, rgb_hex(toy["colors"][i])))
            arrive.append(got)
        keys_bg, got_bg = packet_keys(toy, (FAR_X, RAY_Y, 0.2, RAY_H, 1.0), list(range(n - 1, -1, -1)))
        assert abs(got_bg - toy["T_left"]) < 1e-12
        pk_bg, an_bg = packet(keys_bg, WHITE)
        print(f"[seg4] packet amounts at the pixel: samples 2-4 {[round(float(a), 6) for a in arrive]}, "
              f"background {got_bg:.6f}")
        w = self.fit("s4_06", 2.4, 2.1, 3.0, 0.8, 1.5, 1.5, 0.7)
        self.play(LaggedStart(*[FadeIn(c) for c in tab.cells["T"]], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(c) for c in tab.cells["w"]], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(c) for c in tab.cells["c"]], lag_ratio=0.15),
                  FadeIn(VGroup(tab.heads["T"], tab.heads["w"], tab.heads["c"])), run_time=w[0])
        self.add(pk_blue)
        self.play(an_blue, FadeIn(empty_lab), GrowArrow(empty_ptr), run_time=w[1])
        self.remove(pk_blue)
        for m, _ in flows:
            self.add(m)
        self.play(*[a for _, a in flows], run_time=w[2])
        self.play(*[FadeOut(m) for m, _ in flows], pixel.animate.set_fill(rgb_hex(toy["C"]), 1),
                  FadeIn(readC), FadeIn(swC), run_time=w[3])
        ul_w1 = Underline(tab.cells["w"][1], color=COL_W, buff=0.05, stroke_width=3)
        self.play(Indicate(bars[1], color=WHITE, scale_factor=1.0), FadeIn(surf),
                  boxes0[1][2].animate.set_stroke(ORANGE, 3), Create(ul_w1),
                  run_time=w[4])
        self.add(pk_bg)
        self.play(FadeIn(wall), FadeIn(left_lab), an_bg, run_time=w[5])
        self.play(FadeOut(pk_bg), pixel.animate.set_fill(rgb_hex(toy["C_bg"]), 1), FadeIn(readB), FadeIn(swB),
                  run_time=w[6])
        self.check_safe("s4_06")

        # ============================================================ s4_07  stratified sampling
        self.cue("s4_07")
        clear7 = VGroup(*frows, tab, tlabs, bars, blocks, dims, dlabs01, empty_lab, empty_ptr, readC, swC, left_lab,
                        readB, swB, surf, wall, boxes0, ktag, ul_w1)
        segs_u = ray.make_segs(np.ones(n + 1)).set_fill(opacity=0.45)
        rng = np.random.default_rng(7)
        dots = VGroup(*[Dot([x, RAY_Y, 0], radius=0.085, color=WHITE).set_z_index(7) for x in SAMPLE_X])
        edges = [NEAR_X + k * GAP for k in range(n + 1)]
        seps = VGroup(*[DashedLine([x, RAY_Y - 0.38, 0], [x, RAY_Y + 0.38, 0], color=GREY_B, stroke_width=2,
                                   dash_length=0.06) for x in edges])
        tn = MathTex(r"t_n", font_size=30, color=TXT).move_to([edges[0], RAY_Y + 0.62, 0])
        tf = MathTex(r"t_f", font_size=30, color=TXT).move_to([edges[-1], RAY_Y + 0.62, 0])
        title = VGroup(en("Stratified sampling", FS_BODY, TXT), tag_text("NeRF Eq. 2, p.6")).arrange(
            RIGHT, buff=0.3, aligned_edge=DOWN)
        title.move_to([SAFE_LEFT + title.width / 2, 1.35, 0])
        eq2 = MathTex(r"t_i \sim \mathcal{U}\Big[\,t_n+\frac{i-1}{N}(t_f-t_n),\ \ t_n+\frac{i}{N}(t_f-t_n)\Big]",
                      font_size=36, color=TXT)
        eq2.move_to([SAFE_LEFT + eq2.width / 2, -1.45, 0])
        foot = en("NeRF also resamples: coarse 64 + fine 128 points (NeRF p.8–9) · our experiment uses a single pass",
                  FS_SMALL, DIM)
        foot.move_to([SAFE_LEFT + foot.width / 2, -2.25, 0])
        itag = kind_tag("Illustration")
        src7 = source_tag("NeRF arXiv:2003.08934 · Eq. 2, p.6")
        w = self.fit("s4_07", 0.5, 1.5, 6.0)
        self.play(FadeOut(clear7), Transform(segs, segs_u), pixel.animate.set_fill(BG, 1), FadeOut(src_main),
                  run_time=w[0])
        self.play(FadeIn(seps), FadeIn(tn), FadeIn(tf), FadeIn(title), FadeIn(eq2), FadeIn(itag), FadeIn(src7),
                  FadeIn(dots), run_time=w[1])
        JUMP_EVERY_S = 0.3        # outline 3:46: a sample jumps about every 0.3 s; run_time below comes from fit()
        n_jumps = max(3, int(round(w[2] / JUMP_EVERY_S)))
        ticks = VGroup()
        margin = 0.09
        for k in range(n_jumps):
            new = [rng.uniform(edges[i] + margin, edges[i + 1] - margin) for i in range(n)]
            for d in dots:
                t = Line(d.get_center() + DOWN * 0.13, d.get_center() + UP * 0.13, color=GREY_B, stroke_width=2)
                t.set_z_index(6).set_opacity(0.55)
                ticks.add(t)
                self.add(t)
            anims = [d.animate.move_to([x, RAY_Y, 0]) for d, x in zip(dots, new)]
            if k == 0:
                anims.append(FadeIn(foot))
            self.play(*anims, run_time=w[2] / n_jumps)
        self.check_safe("s4_07")

        # ============================================================ s4_08  C3: a real ray (our experiment)
        self.cue("s4_08")
        c3 = load_c3()
        print(f"[seg4] C3 missing inputs: {c3['missing'] or 'none'}")
        have_curve = c3["curve"] is not None
        AX_X0, AX_Y0, AX_W, AX_H = -2.9, -1.95, 9.1, 4.75
        IMG_H = 2.3
        img_c = np.array([SAFE_LEFT + IMG_H / 2 + 0.05, SAFE_TOP - 0.3 - IMG_H / 2, 0])
        zoom_ok = False
        if have_curve:
            cv = c3["curve"]
            t_all = [cv["t"]] + [c["t"] for c in c3["step_curves"].values()]
            w_all = [cv["w"]] + [c["w"] for c in c3["step_curves"].values()]
            tmin, tmax = float(min(a.min() for a in t_all)), float(max(a.max() for a in t_all))
            wmax = float(max(a.max() for a in w_all))
            xs = nice_step(tmax - tmin)
            x0, x1 = math.floor(tmin / xs) * xs, math.ceil(tmax / xs) * xs
            ys = nice_step(wmax * 1.05, 3, 6)
            y1 = math.ceil(wmax * 1.05 / ys) * ys
            # Axes gives the w axis; the t axis ticks are drawn by hand so the zoom can swap them by fading
            # (an Axes-to-Axes Transform would morph the tick digits through garbage).
            axes = Axes(x_range=[x0, x1, xs], y_range=[0, y1, ys], x_length=AX_W, y_length=AX_H, tips=False,
                        axis_config=dict(color=GREY_B, stroke_width=2, include_numbers=True, font_size=24),
                        x_axis_config=dict(include_numbers=False, include_ticks=False),
                        y_axis_config=dict(decimal_number_config=dict(num_decimal_places=decimals_for(ys), color=DIM)))
            axes.shift(np.array([AX_X0, AX_Y0, 0]) - axes.c2p(x0, 0))
            ipk = int(np.argmax(cv["w"]))
            t_pk, w_pk = float(cv["t"][ipk]), float(cv["w"][ipk])
            gt = c3["gt"]
            print(f"[seg4] C3 ray '{c3['name']}': t [{cv['t'].min():.4f}, {cv['t'].max():.4f}], "
                  f"w max {w_pk:.4f} at t = {t_pk:.4f}, gt_depth {gt:.4f}, "
                  f"T=0.5 point (judgement med_depth) {c3['med_t']}, steps {c3['steps']}, final step {c3['final_step']}")

            def X(t, lo, hi):
                return AX_X0 + (t - lo) / (hi - lo) * AX_W

            def Y(v):
                return axes.c2p(x0, v)[1]

            def x_ticks(lo, hi, step):
                dec = decimals_for(step)
                g = VGroup()
                for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1):
                    x = X(k * step, lo, hi)
                    tick = Line([x, AX_Y0 - 0.1, 0], [x, AX_Y0 + 0.1, 0], color=GREY_B, stroke_width=2)
                    num = DecimalNumber(k * step, num_decimal_places=dec, font_size=24, color=DIM)
                    g.add(VGroup(tick, num.next_to([x, AX_Y0, 0], DOWN, buff=0.32)))
                return g

            def curve_of(c, lo=x0, hi=x1):
                tt, vv = clip_polyline(c["t"], c["w"], lo, hi)
                pts = [[X(t, lo, hi), Y(v), 0] for t, v in zip(tt, vv)]
                return VMobject().set_points_as_corners(pts).set_stroke(COL_W, 3).set_z_index(3)

            def gt_of(lo=x0, hi=x1):
                x = X(gt, lo, hi)
                return DashedLine([x, Y(0), 0], [x, Y(y1), 0], color=WHITE, stroke_width=2.5,
                                  dash_length=0.1).set_z_index(4)

            # zoom window: fixed half-width around the true surface (not chosen from the data)
            za, zb = gt - C3_ZOOM_HALF, gt + C3_ZOOM_HALF
            in_z = (cv["t"] >= za) & (cv["t"] <= zb)
            n_in = int(in_z.sum())
            print(f"[seg4] C3 zoom window t [{za:.4f}, {zb:.4f}] = gt_depth ± {C3_ZOOM_HALF}: "
                  f"{n_in} samples inside, weight peak t {t_pk:.4f}")
            if n_in < C3_ZOOM_MIN_SAMPLES or not za <= t_pk <= zb or za <= x0 or zb >= x1:
                print(f"MISMATCH C3 zoom window [{za:.4f}, {zb:.4f}]: {n_in} samples inside "
                      f"(need >= {C3_ZOOM_MIN_SAMPLES}), peak t {t_pk:.4f}, axis [{x0}, {x1}] -> no zoom")
            else:
                zoom_ok = True
            vlo, vhi = (za, zb) if zoom_ok else (x0, x1)    # view at the end of s4_08 / start of s4_09
            zr = ValueTracker(0.0)                          # 0 = full t range, 1 = zoom window
            L0, R0 = gt - x0, x1 - gt

            def window():
                z = zr.get_value()
                return gt - L0 * (C3_ZOOM_HALF / L0) ** z, gt + R0 * (C3_ZOOM_HALF / R0) ** z

            def follow_curve(m):
                m.become(curve_of(cv, *window())).set_z_index(3)

            def follow_gt(m):
                m.become(gt_of(*window())).set_z_index(4)

            curve = curve_of(cv)
            xt_full = x_ticks(x0, x1, xs)
            xt_view = x_ticks(za, zb, nice_step(zb - za)) if zoom_ok else xt_full
            sdots = VGroup(*[Dot([X(t, vlo, vhi), Y(v), 0], radius=0.035, color=COL_W).set_z_index(3)
                             for t, v in zip(cv["t"][in_z], cv["w"][in_z])]) if zoom_ok else VGroup()
            zcap = en(f"zoom: t from {za:.2f} to {zb:.2f}", FS_SMALL, DIM)   # axis-label row, left end
            zcap.move_to([AX_X0 + zcap.width / 2, -2.82, 0])
            gt_line = gt_of(vlo, vhi)
            plot_frame = VGroup(axes, xt_full)
        else:
            axes = None
            xa = Line([AX_X0, AX_Y0, 0], [AX_X0 + AX_W, AX_Y0, 0], color=GREY_B, stroke_width=2)
            ya = Line([AX_X0, AX_Y0, 0], [AX_X0, AX_Y0 + AX_H, 0], color=GREY_B, stroke_width=2)
            plot_frame = VGroup(xa, ya)
        xlab = en("distance along the ray t", FS_LABEL, DIM).move_to([AX_X0 + AX_W / 2, -2.82, 0])
        xlab_c = xlab.get_center()                                      # zoomed: slides right, zcap takes the left
        xlab_r = np.array([AX_X0 + AX_W - xlab.width / 2, -2.82, 0])
        ylab = en("weight w", FS_LABEL, COL_W)
        ylab.move_to([AX_X0 + ylab.width / 2 - 0.1, AX_Y0 + AX_H + 0.32, 0])
        # inset: final render of that test view with a cross at the pixel
        if c3["image"] is not None:
            inset = image_mob(str(c3["image"]), height=IMG_H).move_to(img_c)
            with PILImage.open(c3["image"]) as im:
                wpx, hpx = im.size
            rr, cc = c3["ray"]["row"], c3["ray"]["col"]
            pc = inset.get_corner(UL) + np.array([(cc + 0.5) / wpx * inset.width, -(rr + 0.5) / hpx * inset.height, 0])
            cross = VGroup(Line(pc + LEFT * 0.16, pc + RIGHT * 0.16), Line(pc + UP * 0.16, pc + DOWN * 0.16))
            cross.set_stroke(WHITE, 3).set_z_index(5)
            cross = VGroup(cross.copy().set_stroke(BLACK, 6).set_z_index(4), cross)
            frame_img = SurroundingRectangle(inset, buff=0, color=GREY_B, stroke_width=1.5)
            inset_g = Group(inset, frame_img, cross)
            print(f"[seg4] C3 inset {Path(c3['image']).name} {wpx}x{hpx}, pixel (row {rr}, col {cc})")
        else:
            inset_g = pending_box(IMG_H, IMG_H).move_to(img_c)
        if c3["name"] is not None:
            vtxt = VGroup(en(f"test view {c3['ray']['test_view']}", FS_SMALL, DIM),
                          en(f"pixel ({c3['ray']['row']}, {c3['ray']['col']})", FS_SMALL, DIM))
        else:
            vtxt = VGroup(en("test view: pending", FS_SMALL, DIM))
        vtxt.arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        vtxt.next_to(inset_g, DOWN, buff=0.12)
        vtxt.shift((SAFE_LEFT + 0.05 - vtxt.get_left()[0]) * RIGHT)
        # legend (left column, under the inset)
        lg_gt = VGroup(DashedLine(ORIGIN, RIGHT * 0.42, color=WHITE, stroke_width=2.5, dash_length=0.08),
                       VGroup(en("true surface", FS_SMALL, TXT), en("(ground truth)", FS_SMALL, DIM)).arrange(
                           DOWN, buff=0.06, aligned_edge=LEFT)).arrange(RIGHT, buff=0.15)
        tri_g = Triangle(fill_color=COL_T, fill_opacity=1, stroke_width=0).scale(0.11)
        lg_tri = VGroup(tri_g.copy(),
                        VGroup(en("half-blocked point", FS_SMALL, TXT), MathTex(r"T = 0.5", font_size=24, color=COL_T))
                        .arrange(DOWN, buff=0.06, aligned_edge=LEFT)).arrange(RIGHT, buff=0.24)
        lg_tri[0].shift(RIGHT * 0.1)
        legend = VGroup(lg_gt, lg_tri).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        legend.move_to([SAFE_LEFT + 0.1 + legend.width / 2, -1.4, 0])
        step_y = vtxt.get_bottom()[1] - 0.4       # left column slot for the training-step counter
        etag = kind_tag("Our experiment",
                        f"one test ray · {c3['samples']} samples" if c3.get("samples") else "")
        tri = None
        if have_curve and c3["med_t"] is not None:
            if vlo <= c3["med_t"] <= vhi:
                tri = tri_g.copy().move_to([X(c3["med_t"], vlo, vhi), AX_Y0 - 0.15, 0]).set_z_index(4)
            else:
                print(f"MISMATCH C3 zoom window: med_depth {c3['med_t']:.4f} outside [{vlo:.4f}, {vhi:.4f}]")
        elif have_curve:
            tri = pending_box(2.4, 0.75, "T = 0.5:\nDATA PENDING")    # narrow: stays clear of the curve's flank
            tri.move_to([AX_X0 + 0.25 + tri.width / 2, AX_Y0 + 0.6, 0]).set_z_index(4)
        if have_curve:
            plot_main = curve
        else:
            plot_main = pending_box(AX_W - 0.5, AX_H - 0.5).move_to([AX_X0 + AX_W / 2, AX_Y0 + AX_H / 2, 0])
        # word-share timing inside the spoken sentence (words evenly spread over its spoken length, as s4_09 does):
        # frame + curve while "Now a real ray ... Nobody told the network", zoom before "surface", the
        # true-surface line when "surface" is said, the triangle when "The triangle" is said
        words8 = self.tl.by_id["s4_08"]["en"].split()
        n8, D8 = max(1, len(words8)), self.dur("s4_08")

        def w8(key, default, after=0):
            for i, x in enumerate(words8):
                if i >= after and key in x.lower():
                    return i
            print(f"[seg4] note: word {key!r} not found in s4_08 text; using word {default}")
            return default

        i_gt = w8("surface", 14)
        i_tri = w8("triangle", i_gt + 3)
        i_hb = w8("half", i_tri + 3, i_tri + 4)          # "where half the light has been blocked"
        print(f"[seg4] s4_08 word anchors: surface #{i_gt} ({i_gt / n8 * D8:.2f} s), triangle #{i_tri} "
              f"({i_tri / n8 * D8:.2f} s), 'half the light' #{i_hb} ({i_hb / n8 * D8:.2f} s)")

        def t8(i):
            return i / n8 * D8

        def go8(i):                 # wait until word i of s4_08 is spoken
            self._wait_frames(int(round((self.rel("s4_08") + t8(i)) * self.fps)) - self.cur_frame())

        def rt8(i):                 # run time that ends when word i is spoken (>= 1 frame)
            return max(1 / self.fps, self.rel("s4_08") + t8(i) - self.now())

        self.play(FadeOut(VGroup(segs, dots, ticks, seps, tn, tf, title, eq2, foot, itag, src7, pixel,
                                 ray.cam_line, ray.camera, ray.image_plane, ray.cam_label, ray.pix_label)),
                  run_time=rt8(2))
        self.play(*[FadeIn(m) for m in plot_frame], FadeIn(xlab), FadeIn(ylab), FadeIn(etag), FadeIn(inset_g),
                  FadeIn(vtxt), run_time=rt8(5))
        if have_curve:
            self.play(Create(curve), run_time=rt8(8))     # full range first: nearly all weight in one narrow spot
        else:
            self.play(FadeIn(plot_main), run_time=rt8(8))
        if zoom_ok:     # ticks fade out, axis + curve zoom continuously, the new ticks and the samples fade in
            tz = 0.95 * (self.rel("s4_08") + t8(i_gt) - self.now())
            self.play(FadeOut(xt_full), run_time=max(1 / self.fps, tz * 0.2))
            curve.add_updater(follow_curve)
            self.play(zr.animate.set_value(1.0), run_time=max(1 / self.fps, tz * 0.6))
            curve.remove_updater(follow_curve)
            self.play(FadeIn(xt_view), FadeIn(sdots), FadeIn(zcap), xlab.animate.move_to(xlab_r),
                      run_time=max(1 / self.fps, tz * 0.2))
        go8(i_gt)
        if have_curve:
            self.play(Create(gt_line), FadeIn(lg_gt), run_time=max(1 / self.fps, min(0.6, rt8(i_tri))))
        else:
            self.play(FadeIn(lg_gt), run_time=max(1 / self.fps, min(0.6, rt8(i_tri))))
        self.play(Indicate(lg_gt[1][0], color=WHITE, scale_factor=1.0), run_time=rt8(i_tri))
        go8(i_tri)
        if tri is not None:
            self.play(FadeIn(tri, shift=UP * 0.1), FadeIn(lg_tri), run_time=0.7)
        else:
            self.play(FadeIn(lg_tri), run_time=0.7)
        go8(i_hb)
        self.play(Indicate(tri if tri is not None else lg_tri[0], color=WHITE, scale_factor=1.0), run_time=0.9)
        self.check_safe("s4_08")

        # ============================================================ s4_09  where the peak is (zoomed view)
        self.cue("s4_09")
        steps = [s for s in c3["steps"] if s in c3["step_curves"]]
        has_s410 = "s4_10" in self.tl.by_id
        spoken9 = self.tl.by_id["s4_09"].get("en", "")
        words9 = spoken9.split()
        D9 = self.dur("s4_09")
        if has_s410:
            # the whole of s4_09 is the distance; "Here's the same ray at steps ..." is its own sentence s4_10
            t_first = self.span("s4_09")
            print("[seg4] s4_10 in timeline: zoom-out and training steps play in s4_10")
        else:
            cut = spoken9.find("Here's")
            frac = len(spoken9[:cut].split()) / max(1, len(words9)) if cut > 0 else 0.5
            t_first = frac * D9
            print(f"[seg4] note: no s4_10 in the timeline -> zoom-out and training steps stay in the second part "
                  f"of s4_09 (first clause = {frac:.2f} of the sentence, {'found' if cut > 0 else 'no'} split)")

        def wait_until(sid, t_rel):
            pad = self.rel(sid) + t_rel - self.now()
            if pad > 1 / self.fps:
                self.wait(pad)

        if have_curve:
            chk = c3_crosscheck(c3)
            pk = Dot([X(t_pk, vlo, vhi), Y(w_pk), 0], radius=0.07, color=WHITE).set_z_index(5)
            pk_lab = en("weight peak", FS_SMALL, WHITE).next_to(pk, LEFT, buff=0.15)
            row_gap = row_med = None
            if c3["wmax_minus_gt"] is not None:
                d_txt, g_txt = c3_gap_text(c3["wmax_minus_gt"], c3["mean_delta"])
                print(f"[seg4] C3 peak-to-surface text: distance '{d_txt}', gaps '{g_txt}' "
                      f"(wmax_minus_gt {c3['wmax_minus_gt']}, mean_delta {c3['mean_delta']}, "
                      f"ratio {abs(c3['wmax_minus_gt']) / c3['mean_delta'] if c3['mean_delta'] else None})")
                for txt, what in ((d_txt, "distance"), (g_txt, "sampling gaps")):
                    if txt is not None and txt not in spoken9:
                        print(f"MISMATCH s4_09 {what} '{txt}' is not the value in the narration: {spoken9}")
                head = en("distance to true surface", FS_SMALL, DIM)
                row_pk = en(f"weight peak: {d_txt} scene units", FS_SMALL, WHITE)
                rows = [head, row_pk]
                if g_txt is not None:
                    row_gap = en(("≈ " if not g_txt.startswith("<") else "") + f"{g_txt} training sampling gaps",
                                 FS_SMALL, DIM)
                    rows.append(row_gap)
                if chk["med_minus_gt"] is not None and tri is not None and not isinstance(tri, VGroup):
                    m_txt, _ = c3_gap_text(chk["med_minus_gt"])
                    print(f"[seg4] C3 half-blocked-to-surface text: '{m_txt}' (med_minus_gt {chk['med_minus_gt']})")
                    row_med = VGroup(tri_g.copy(), VGroup(en("half-blocked point:", FS_SMALL, TXT),
                                                           en(f"{m_txt} scene units", FS_SMALL, TXT)).arrange(
                        DOWN, buff=0.04, aligned_edge=LEFT)).arrange(RIGHT, buff=0.15)   # two lines: one line was too wide
                    rows.append(row_med)
                gap_lab = VGroup(*rows).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
                if row_gap is not None:
                    row_gap.shift(RIGHT * 0.25)
                anchor = head            # the bracket's leader line points at the heading row
            else:
                gap_lab = pending_box(3.0, 0.4, "distance: DATA PENDING")
                anchor = gap_lab
            # bracket between the peak and the true-surface line, above the peak; the readout sits to its
            # right in the empty part of the zoomed plot (leader line), or to its left when that does not fit
            xa_, xb_ = sorted((pk.get_x(), X(gt, vlo, vhi)))
            y_b = pk.get_y() + 0.3
            brk = VGroup(Line([xa_, y_b, 0], [xb_ + 1e-4, y_b, 0]),
                         Line([xa_, y_b - 0.08, 0], [xa_, y_b + 0.08, 0]),
                         Line([xb_, y_b - 0.08, 0], [xb_, y_b + 0.08, 0])).set_stroke(WHITE, 2.5).set_z_index(5)
            right_room = SAFE_RIGHT - 0.05 - (xb_ + 0.35)
            if gap_lab.width <= right_room:
                lx = min(xb_ + 0.6, SAFE_RIGHT - 0.05 - gap_lab.width)
                gap_lab.shift([lx - gap_lab.get_left()[0], y_b - anchor.get_y(), 0])
                lead = Line([xb_ + 0.08, y_b, 0], [gap_lab.get_left()[0] - 0.1, y_b, 0], color=DIM, stroke_width=2)
            else:
                gap_lab.shift([xa_ - 0.9 - gap_lab.get_right()[0], y_b - anchor.get_y(), 0])
                lead = Line([xa_ - 0.08, y_b, 0], [gap_lab.get_right()[0] + 0.1, y_b, 0], color=DIM, stroke_width=2)
                pk_lab.next_to(pk, DOWN, buff=0.15).shift(LEFT * (pk_lab.width / 2 + 0.15))
            gap_g = VGroup(brk, lead, gap_lab)
            first_rows = [m for m in gap_lab if m is not row_gap and m is not row_med]
            if has_s410:
                # word-share timing inside the spoken sentence: the distance row is in place when the number
                # is said, the sampling-gap row when "about ..." is said, then the half-blocked row
                n9 = max(1, len(words9))
                i_num = next((i for i, x in enumerate(words9) if any(ch.isdigit() for ch in x)), n9 // 3)
                i_abt = next((i for i, x in enumerate(words9) if x.lower().strip(",.") == "about"), None)
                f_num = i_num / n9
                self.play(FadeIn(pk), FadeIn(pk_lab), Create(brk), run_time=0.4 * f_num * D9)
                self.play(*[FadeIn(m) for m in first_rows], Create(lead),
                          Indicate(lg_gt[1][0], color=WHITE, scale_factor=1.0), run_time=0.6 * f_num * D9)
                if row_gap is not None:
                    t_gap = (i_abt - 1) / n9 * D9 if i_abt else (f_num + 1.0) / 2 * D9
                    wait_until("s4_09", t_gap)
                    self.play(FadeIn(row_gap), run_time=2 * D9 / n9)
                if row_med is not None:
                    r_med = 0.5 * (self.rel("s4_09") + 0.9 * self.span("s4_09") - self.now())
                    self.play(FadeIn(row_med), Indicate(tri, color=WHITE, scale_factor=1.0),
                              run_time=max(1 / self.fps, r_med))
            else:
                wa = [0.9 * t_first * x / 3.0 for x in (1.2, 1.8)]
                self.play(FadeIn(pk), FadeIn(pk_lab), Create(brk), run_time=wa[0])
                self.play(FadeIn(gap_lab), Create(lead), Indicate(lg_gt[1][0], color=WHITE, scale_factor=1.0),
                          run_time=wa[1])
                wait_until("s4_09", t_first)
            self.check_safe("s4_09")

            def back_to_full(r_fade, r_zoom, r_ticks):
                outs = [pk, pk_lab, gap_g] + ([tri] if tri is not None else [])
                if zoom_ok:
                    outs += [sdots, zcap, xt_view]
                self.play(*[FadeOut(m) for m in outs], *([xlab.animate.move_to(xlab_c)] if zoom_ok else []),
                          run_time=r_fade)
                if zoom_ok:
                    curve.add_updater(follow_curve)
                    gt_line.add_updater(follow_gt)
                    self.play(zr.animate.set_value(0.0), run_time=r_zoom)
                    curve.remove_updater(follow_curve)
                    gt_line.remove_updater(follow_gt)
                    self.play(FadeIn(xt_full), run_time=r_ticks)
                else:
                    self.wait(r_zoom + r_ticks)

        # ============================================================ s4_10  same ray at training steps
        sid_steps = "s4_10" if has_s410 else "s4_09"
        if has_s410:
            self.cue("s4_10")
        if have_curve and steps:
            final = c3["final_step"] if c3["final_step"] in steps else steps[-1]
            seq = [s for s in steps if s != final] + [final]
            print(f"[seg4] C/meta.json ray_w_steps {c3['steps']} -> shown in order {seq}")
            if has_s410:
                said = re.findall(r"\d+(?:,\d{3})*", self.tl.by_id["s4_10"].get("en", ""))
                if said != [f"{s:,}" for s in seq]:
                    print(f"MISMATCH s4_10 steps: narration {said} vs C/meta.json {[f'{s:,}' for s in seq]}")
            # the triangle (official med of the final model) comes back only on the final curve
            fc = c3["step_curves"][final]
            same = (final == c3["final_step"] and len(fc["t"]) == len(cv["t"])
                    and float(np.max(np.abs(fc["t"] - cv["t"]))) <= 1e-9
                    and float(np.max(np.abs(fc["w"] - cv["w"]))) <= 1e-6)
            if not same:
                print(f"MISMATCH C3 step {final} curve differs from C/ray_{c3['name']}.csv: triangle not shown on it")
            tri_full = None
            if same and c3["med_t"] is not None and tri is not None and not isinstance(tri, VGroup):
                if x0 <= c3["med_t"] <= x1:
                    tri_full = tri_g.copy().move_to([X(c3["med_t"], x0, x1), AX_Y0 - 0.15, 0]).set_z_index(4)
                else:
                    print(f"MISMATCH C3 med_depth {c3['med_t']:.4f} outside axis [{x0}, {x1}]")
            # step counter in the lower-left of the plot (above the axis: every step curve is ~0 there in the
            # full view); the left column would collide with the w-axis numbers at "10,000"
            step_head = en("training step", FS_LABEL, TXT)
            step_head.move_to([AX_X0 + 0.35 + step_head.width / 2, AX_Y0 + 0.2 * AX_H, 0])
            step_txt = {s: en(f"{s:,}", FS_LABEL, WHITE).next_to(step_head, RIGHT, buff=0.18, aligned_edge=UP)
                        for s in steps}
            n_s = len(seq)
            if has_s410:
                # word-share timing on the SPOKEN text (script.json "say_en": "... at step zero, step one hundred,
                # step one thousand and step ten thousand"; the subtitle text keeps the digits): the first step
                # lands when its "step" is said, the last when its "step" is said, the ones in between evenly
                # spaced, so every step is up while its own number is being spoken
                srow = next((r for r in json.loads((EP_DIR / "script.json").read_text(encoding="utf-8"))
                             if r.get("id") == "s4_10"), {})
                say = srow.get("say_en") or self.tl.by_id["s4_10"].get("en", "")
                words10 = say.split()
                n10, D10 = max(1, len(words10)), self.dur("s4_10")
                i_step = [i for i, x in enumerate(words10) if x.lower().strip(",.") in ("step", "steps")]
                if len(i_step) != n_s:
                    print(f"[seg4] note: {len(i_step)} 'step' words in the spoken s4_10 text for {n_s} steps; "
                          f"spreading the steps over the second half")
                    i_step = [round(n10 * (0.3 + 0.55 * k / max(1, n_s - 1))) for k in range(n_s)]
                t_a, t_b = i_step[0] / n10 * D10, i_step[-1] / n10 * D10
                starts = [t_a + (t_b - t_a) * k / max(1, n_s - 1) for k in range(n_s)]
                print(f"[seg4] s4_10 spoken text {say!r}: 'step' words at {[round(i / n10 * D10, 2) for i in i_step]} s, "
                      f"curves morph at {[round(t, 2) for t in starts]} s (after the sentence start)")
                avail = 0.95 * (self.rel("s4_10") + starts[0] - self.now())
                back_to_full(max(1 / self.fps, 0.25 * avail), max(1 / self.fps, 0.6 * avail),
                             max(1 / self.fps, 0.15 * avail))
                holds = []
                for k, s in enumerate(seq):
                    self._wait_frames(int(round((self.rel("s4_10") + starts[k]) * self.fps)) - self.cur_frame())
                    anims = [Transform(curve, curve_of(c3["step_curves"][s]))]
                    if k:   # odometer-style number swap (a Text-to-Text Transform garbles the glyphs mid-way)
                        anims += [FadeOut(step_txt[seq[k - 1]], shift=UP * 0.15), FadeIn(step_txt[s], shift=UP * 0.15)]
                    else:
                        anims += [FadeIn(step_head), FadeIn(step_txt[s])]
                    gap = (starts[k + 1] - starts[k]) if k < n_s - 1 else 1.0
                    r_m = max(1 / self.fps, min(0.4, 0.45 * gap))
                    self.play(*anims, run_time=r_m)
                    t_on = self.now()
                    if k < n_s - 1:
                        self._wait_frames(int(round((self.rel("s4_10") + starts[k + 1]) * self.fps)) - self.cur_frame())
                        holds.append(self.now() - t_on)
                    else:
                        if tri_full is not None:
                            self.play(FadeIn(tri_full, shift=UP * 0.1), run_time=0.5)
                        holds.append(self.total_frames / self.fps - t_on)
            else:
                # weights: fade, zoom out, ticks, then (morph, hold) per step; the last hold also gets the tail
                wts = [0.25, 0.6, 0.15] + [0.2, 0.6] * (n_s - 1) + [0.2, 0.4]
                w = self.fit(sid_steps, *wts)
                back_to_full(w[0], w[1], w[2])
                holds = []
                for k, s in enumerate(seq):
                    anims = [Transform(curve, curve_of(c3["step_curves"][s]))]
                    if k:
                        anims += [FadeOut(step_txt[seq[k - 1]], shift=UP * 0.15), FadeIn(step_txt[s], shift=UP * 0.15)]
                    else:
                        anims += [FadeIn(step_head), FadeIn(step_txt[s])]
                    self.play(*anims, run_time=w[3 + 2 * k])
                    t_on = self.now()
                    if k < n_s - 1:
                        self._wait_frames(int(round(w[4 + 2 * k] * self.fps)))
                        holds.append(self.now() - t_on)
                    else:
                        if tri_full is not None:
                            self.play(FadeIn(tri_full, shift=UP * 0.1), run_time=max(1 / self.fps, w[4 + 2 * k]))
                        holds.append(self.total_frames / self.fps - t_on)
            print(f"[seg4] {sid_steps} steps {seq}: on screen after each morph "
                  f"{[round(h, 3) for h in holds]} s (last one runs to the segment end)")
            if has_s410 and min(holds) < S4_10_MIN_HOLD:
                print(f"[seg4] WARNING s4_10 a step is held < {S4_10_MIN_HOLD} s: {holds}")
        elif have_curve:
            stp = VGroup(en("training steps", FS_SMALL, DIM), pending_box(IMG_H, 0.42)).arrange(DOWN, buff=0.1)
            stp.move_to([img_c[0], step_y - 0.2, 0])
            w = self.fit(sid_steps, 0.4, 1.0, 0.3, 1.5, 1.5)
            back_to_full(w[0], w[1], w[2])
            self.play(FadeIn(stp), run_time=w[3])
            self.play(Circumscribe(stp[1], color=WHITE, buff=0.05), run_time=w[4])
        else:
            stp = VGroup(en("training steps", FS_SMALL, DIM), pending_box(IMG_H, 0.42)).arrange(DOWN, buff=0.1)
            stp.move_to([img_c[0], step_y - 0.2, 0])
            stp.set_z_index(3)
            w = self.fit(sid_steps, 2.0, 2.0, 2.0, 2.0)
            self.play(Circumscribe(plot_main, color=WHITE, buff=0.05), run_time=w[0])
            self.play(FadeIn(stp), run_time=w[1])
            self.play(Circumscribe(stp[1], color=WHITE, buff=0.05), run_time=w[2])
            self.play(Indicate(lg_tri[0], color=WHITE), run_time=w[3])
        self.check_safe(sid_steps)

        self.finish()
