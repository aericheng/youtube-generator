"""Segment 3: features on a grid -> bilinear interpolation -> tiny MLP -> multiresolution (s3_01 .. s3_09).

    python render.py 3 [--draft]

Every number on screen is computed below (weights, pixel colour, vertex counts, 2.57 %).
s3_09 reads ../exp/levels/k{kk}.png (+ k{kk}_crop.png) when they exist (see exp/levels/README.md);
otherwise it shows a down/up-sampled poster as a placeholder and labels it 示意, not 自製實驗.
"""
import math
import sys

from PIL import Image

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ Pillow 13 x Manim 0.22 ImageMobject fix
# manim/camera/camera.py display_image_mobject() calls Image.fromarray(np.zeros((h, w)), mode="RGBA")
# (float64, 2-D), which Pillow >= 11-ish rejects ("Invalid mode for data type").  Patch only the
# name `Image` inside manim.camera.camera so that call gets a uint8 (h, w, 4) array instead.
import manim.camera.camera as _mcam  # noqa: E402
from PIL import Image as _PILImage  # noqa: E402


class _PILImageProxy:
    def __getattr__(self, name):
        return getattr(_PILImage, name)

    @staticmethod
    def fromarray(arr, mode=None):
        if mode == "RGBA":
            a = np.asarray(arr)
            if a.ndim == 2:
                a = np.repeat(a[..., None], 4, axis=2)
            return _PILImage.fromarray(np.ascontiguousarray(a.astype(np.uint8)))
        return _PILImage.fromarray(arr) if mode is None else _PILImage.fromarray(arr, mode)


_mcam.Image = _PILImageProxy()

# ------------------------------------------------------------------ inputs
POSTER_PATH = EP_DIR / "exp" / "input" / "poster.png"
LEVELS_DIR = EP_DIR / "exp" / "levels"          # filled by exp/experiments.py stage_levels
CROP_JSON = EP_DIR / "exp" / "A" / "crop.json"   # small-text box shared with the experiments

POSTER = Image.open(POSTER_PATH).convert("RGB")
PW, PH = POSTER.size
POSTER_ARR = np.asarray(POSTER)
try:
    import json as _json
    _cb = _json.loads(CROP_JSON.read_text(encoding="utf-8"))["boxes"]["crop"]
    TEXT_BOX = (_cb["x0"], _cb["y0"], _cb["w"], _cb["h"])
except Exception:                                  # noqa: BLE001
    TEXT_BOX = (520, 296, 128, 128)

# ------------------------------------------------------------------ maths (all computed)
F = 2                                  # features per vertex
N1 = 8                                 # the first single grid: 8 x 8 cells
rng = np.random.default_rng(3)
FEAT = rng.uniform(-1, 1, (N1 + 1, N1 + 1, F))      # FEAT[i, j]: vertex (i right, j up)

Q = (5.3, 1.4)                          # query point in 8-grid coordinates (inside the red triangle)
CI, CJ = int(math.floor(Q[0])), int(math.floor(Q[1]))
FX, FY = Q[0] - CI, Q[1] - CJ
CORNERS = [(CI, CJ), (CI + 1, CJ), (CI, CJ + 1), (CI + 1, CJ + 1)]


def bilinear_weights(fx, fy):
    return [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]


WTS = bilinear_weights(FX, FY)
assert abs(sum(WTS) - 1) < 1e-12
BLEND = sum(w * FEAT[c] for w, c in zip(WTS, CORNERS))
# training step illustration: only the four corner vectors change
UPDATED = {c: np.clip(FEAT[c] + 0.6 * np.sign(-FEAT[c] + 1e-9) * w * 2, -1, 1) for c, w in zip(CORNERS, WTS)}

QU, QV = Q[0] / N1, Q[1] / N1           # normalised, v measured upwards
QPX = (min(PW - 1, int(QU * PW)), min(PH - 1, int((1 - QV) * PH)))
QRGB = POSTER.getpixel(QPX)

N_STEPS = [8, 16, 32, 64, 128, 256, 512]
VERTS2 = {n: (n + 1) ** 2 for n in N_STEPS}
VERTS3 = {n: (n + 1) ** 3 for n in N_STEPS}
PARAMS = {n: VERTS2[n] * F for n in N_STEPS}
N_OTHERS = (N1 + 1) ** 2 - len(CORNERS)

G3 = 128
CELLS3 = G3 ** 3
SURF = 53807                            # arXiv:2201.05989 §2, p.3
FRAC = SURF / CELLS3
PCT = f"{100 * FRAC:.2f}"

LEVEL_N = [3, 5, 8]                    # s3_08 illustrative coarse / mid / fine
LEVEL_NAME = ["Coarse", "Mid", "Fine"]
LV_FEAT = [np.random.default_rng(10 + k).uniform(-1, 1, (n + 1, n + 1, F)) for k, n in enumerate(LEVEL_N)]


def level_query(k):
    n = LEVEL_N[k]
    gx, gy = QU * n, QV * n
    i, j = int(math.floor(gx)), int(math.floor(gy))
    w = bilinear_weights(gx - i, gy - j)
    cs = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
    return cs, w, sum(wi * LV_FEAT[k][c] for wi, c in zip(w, cs))


LV_Q = [level_query(k) for k in range(3)]
CONCAT = np.concatenate([q[2] for q in LV_Q])

# Table 1 (p.4): L = 16, N_min = 16, N_max = 512 for the levels placeholder
L_TAB, N_MIN, N_MAX = 16, 16, 512
B_TAB = math.exp((math.log(N_MAX) - math.log(N_MIN)) / (L_TAB - 1))
N_TAB = [math.floor(N_MIN * B_TAB ** l + 1e-9) for l in range(L_TAB)]

print(f"[seg3] query grid ({Q[0]}, {Q[1]}) cell ({CI},{CJ}) fx={FX:.4f} fy={FY:.4f}")
print(f"[seg3] bilinear weights (00,10,01,11) = {[round(w, 6) for w in WTS]} sum = {sum(WTS):.12f}")
print(f"[seg3] blended feature = {np.round(BLEND, 4).tolist()}")
print(f"[seg3] poster pixel {QPX} RGB = {QRGB}")
print(f"[seg3] (N+1)^2 = {VERTS2}")
print(f"[seg3] params (x F={F}) = {PARAMS}")
print(f"[seg3] (N+1)^3 = {VERTS3}")
print(f"[seg3] 128^3 = {CELLS3}, {SURF}/{CELLS3} = {FRAC!r} -> {PCT} %")
print(f"[seg3] levels N = {LEVEL_N}, weights = {[[round(x, 4) for x in q[1]] for q in LV_Q]}")
print(f"[seg3] concat = {np.round(CONCAT, 4).tolist()}  (dim {CONCAT.size} = {len(LEVEL_N)} x {F})")


def tex_int(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


# ------------------------------------------------------------------ s3_09 image loader
def _crop(arr, box):
    h, w = arr.shape[:2]
    sx, sy = w / PW, h / PH                       # boxes are in poster pixels
    x0, y0, bw, bh = box
    return arr[int(y0 * sy):int((y0 + bh) * sy), int(x0 * sx):int((x0 + bw) * sx)]


def load_levels():
    """Images for "decode with the first k levels only".

    Real images: ``exp/levels/k{kk}.png`` (whole image) and ``k{kk}_crop.png`` (small-text box,
    same box as exp/A/crop.json) written by exp/experiments.py ``stage_levels`` -- see
    exp/levels/README.md.  Returns (ks, fulls, crops, is_real).  Without them, a placeholder:
    the poster box-downsampled to the finest N_l used by the first k levels and upsampled back.
    """
    files = sorted(LEVELS_DIR.glob("k[0-9][0-9].png")) if LEVELS_DIR.is_dir() else []
    if files:
        ks, fulls, crops = [], [], []
        for p in files:
            full = np.asarray(Image.open(p).convert("RGB"))
            cp = p.with_name(p.stem + "_crop.png")
            crop = np.asarray(Image.open(cp).convert("RGB")) if cp.exists() else _crop(full, TEXT_BOX)
            ks.append(int(p.stem[1:]))
            fulls.append(full)
            crops.append(crop)
        return ks, fulls, crops, True
    ks = [1, 2, 4, 8, 12, 16]
    fulls, crops = [], []
    for k in ks:
        n = N_TAB[k - 1]
        im = POSTER.resize((n, n), Image.BOX).resize((PW, PH), Image.BILINEAR)
        a = np.asarray(im)
        fulls.append(a)
        crops.append(_crop(a, TEXT_BOX))
    return ks, fulls, crops, False


LV_KS, LV_FULL, LV_CROP, LV_REAL = load_levels()
print(f"[seg3] s3_09 images: {'REAL exp/levels' if LV_REAL else 'PLACEHOLDER (exp/levels missing)'} ks={LV_KS}")

# ------------------------------------------------------------------ look
FEAT_NEG, FEAT_MID, FEAT_POS = ManimColor("#4a7fd6"), ManimColor("#ececec"), ManimColor("#e0703a")


def feat_color(v):
    v = float(np.clip(v, -1, 1))
    return interpolate_color(FEAT_MID, FEAT_POS, v) if v >= 0 else interpolate_color(FEAT_MID, FEAT_NEG, -v)


def feat_bar(vals, cell, stroke=GREY_A, sw=1.2):
    """F cells side by side, fill = value (blue -1 .. white 0 .. orange +1)."""
    g = VGroup(*[Square(cell).set_stroke(stroke, sw).set_fill(feat_color(v), 1) for v in vals])
    g.arrange(RIGHT, buff=0)
    return g


def recolor_bar(bar, vals):
    return [sq.animate.set_fill(feat_color(v), 1) for sq, v in zip(bar, vals)]


def image_mob(arr, height, nearest=False):
    m = ImageMobject(np.ascontiguousarray(arr))
    if nearest:
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.scale_to_fit_height(height)
    return m


# poster placement (s3_01 .. s3_05, s3_07, s3_08)
P_S = 5.6
P_C = np.array([SAFE_LEFT + 0.2 + P_S / 2, (SAFE_TOP + SAFE_BOTTOM) / 2, 0])
P_LEFT, P_BOTTOM = P_C[0] - P_S / 2, P_C[1] - P_S / 2
P_TOP = P_C[1] + P_S / 2


def px_pt(x, y):
    """Poster pixel (x right, y down) -> scene point."""
    return np.array([P_LEFT + x / PW * P_S, P_TOP - y / PH * P_S, 0])


def uv_pt(u, v):
    """Normalised poster coords (u right, v up) -> scene point."""
    return np.array([P_LEFT + u * P_S, P_BOTTOM + v * P_S, 0])


RX = 0.35                               # left edge of the right-hand panel


def pin_right(m, y):
    m.move_to([SAFE_RIGHT - m.width / 2, y, 0])
    return m


def pin_left(m, x, y):
    m.move_to([x + m.width / 2, y, 0])
    return m


def mlp_icon(sizes=(2, 5, 5, 3), w=2.1, h=1.45, color=GREY_A):
    cols = len(sizes)
    layers = []
    for c, n in enumerate(sizes):
        x = -w / 2 + c * w / (cols - 1)
        pitch = h / (max(sizes) - 1)               # same node spacing in every layer
        ys = (np.arange(n) - (n - 1) / 2) * -pitch
        layers.append(VGroup(*[Circle(0.085, color=color, stroke_width=2).set_fill(BG, 1).move_to([x, y, 0])
                               for y in ys]))
    edges = VGroup()
    for a, b in zip(layers[:-1], layers[1:]):
        for p in a:
            for q in b:
                edges.add(Line(p.get_center(), q.get_center(), stroke_width=0.8, color=GREY_B).set_opacity(0.5))
    nodes = VGroup(*layers)
    nodes.set_z_index(2)
    g = VGroup(edges, nodes)
    g.layers = layers
    return g


class Seg3(SegScene):
    SEG = 3

    def check_safe(self, where):
        """Print any top-level mobject that leaves the safe area (render-time layout check)."""
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg3] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def construct(self):
        # ============================================================ s3_01
        self.cue("s3_01")
        poster = image_mob((POSTER_ARR * 0.55).astype(np.uint8), P_S).move_to(P_C)
        grid = vertex_grid(N1, P_S, GREY_A, dot_r=0.05).move_to(P_C)
        bars = {}
        for (i, j) in grid.vertices:
            b = feat_bar(FEAT[i, j], 0.12, stroke=GREY_D, sw=0.8)
            b.next_to(grid.dot_at(i, j), UR, buff=0.03)
            bars[(i, j)] = b
        bar_grp = VGroup(*bars.values())
        tag_demo = kind_tag("Illustration", "feature values are random")

        EX_V = (6, 5)
        ring = Circle(0.13, color=HL, stroke_width=3).move_to(grid.vertex(*EX_V)).set_z_index(5)
        big = feat_bar(FEAT[EX_V], 1.0, stroke=WHITE, sw=2)
        big.move_to([RX + 2.4, 1.0, 0])
        nums = VGroup(*[DecimalNumber(v, num_decimal_places=2, font_size=28, color=BLACK)
                        .move_to(sq) for sq, v in zip(big, FEAT[EX_V])])
        big_t = zh("Feature vector", FS_TITLE, WHITE, weight=BOLD).next_to(big, UP, buff=0.35)
        big_f = MathTex("F = 2", font_size=40, color=TXT).next_to(big, RIGHT, buff=0.35)
        big_s = zh("learnable numbers", FS_LABEL, DIM).next_to(big, DOWN, buff=0.3)
        lead = Line(ring.get_right(), big.get_left(), color=HL, stroke_width=2)
        callout = VGroup(ring, lead, big, nums, big_t, big_f, big_s)

        r1, r2, r3 = self.fit("s3_01", 1.0, 1.0, 1.6)
        self.play(FadeIn(poster), Create(grid[0]), FadeIn(grid[1]), FadeIn(tag_demo),
                  LaggedStart(*[GrowFromEdge(b, LEFT) for b in bar_grp], lag_ratio=0.01), run_time=r1)
        self.play(Create(ring), Indicate(bars[EX_V], color=HL, scale_factor=1.6), run_time=r2)
        self.play(Create(lead), FadeIn(VGroup(big, nums), shift=LEFT * 0.2), FadeIn(big_t),
                  FadeIn(big_f), FadeIn(big_s), run_time=r3)
        self.check_safe("s3_01")

        # ============================================================ s3_02
        self.cue("s3_02")
        cell_pts = [grid.vertex(*c) for c in CORNERS]
        cell_hl = Polygon(cell_pts[0], cell_pts[1], cell_pts[3], cell_pts[2], color=HL, stroke_width=3)
        q_dot = Dot(uv_pt(QU, QV), radius=0.06, color=HL).set_z_index(6)

        ZS = 2.3
        Z0 = np.array([RX + 0.6, 0.35, 0])           # bottom-left of the zoomed cell
        zpt = lambda gx, gy: Z0 + np.array([(gx - CI) * ZS, (gy - CJ) * ZS, 0])
        x0, x1 = int(CI / N1 * PW), int((CI + 1) / N1 * PW)
        y0, y1 = int((1 - (CJ + 1) / N1) * PH), int((1 - CJ / N1) * PH)
        zimg = image_mob((POSTER_ARR[y0:y1, x0:x1] * 0.55).astype(np.uint8), ZS)
        zimg.move_to(Z0 + np.array([ZS / 2, ZS / 2, 0]))
        zbox = Square(ZS, color=HL, stroke_width=3).move_to(zimg)
        zlinks = VGroup(DashedLine(cell_pts[3], zbox.get_corner(UL), color=HL, stroke_width=1.5),
                        DashedLine(cell_pts[1], zbox.get_corner(DL), color=HL, stroke_width=1.5)).set_opacity(0.6)
        zc = [zpt(*c) for c in CORNERS]
        zdots = VGroup(*[Dot(p, radius=0.08, color=GREY_A).set_z_index(4) for p in zc])
        zq = Dot(zpt(*Q), radius=0.09, color=HL).set_z_index(6)
        zbars = []
        for c, p in zip(CORNERS, zc):
            sx = -1 if c[0] == CI else 1
            sy = -1 if c[1] == CJ else 1
            b = feat_bar(FEAT[c], 0.3, stroke=WHITE, sw=1.5)
            b.move_to(p + np.array([sx * 0.5, sy * 0.3, 0]))
            zbars.append(b)
        zbars_g = VGroup(*zbars)
        wlines, wlabels = VGroup(), VGroup()
        for p, w in zip(zc, WTS):
            ln = Line(zpt(*Q), p, color=HL, stroke_width=1.5 + 16 * w).set_z_index(3)
            wlines.add(ln)
            t = DecimalNumber(w, num_decimal_places=2, font_size=30, color=WHITE)
            t.move_to(ln.point_from_proportion(0.55))
            bgr = BackgroundRectangle(t, color=BG, fill_opacity=0.85, buff=0.05)
            wlabels.add(VGroup(bgr, t).set_z_index(7))
        fxy = MathTex(rf"f_x = {FX:.2f}", rf"f_y = {FY:.2f}", font_size=32, color=TXT)
        fxy.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        wsum = MathTex(r"\textstyle\sum w = " + f"{sum(WTS):.2f}", font_size=34, color=HL)
        wsum.next_to(fxy, DOWN, buff=0.3, aligned_edge=LEFT)
        pin_right(VGroup(fxy, wsum), 1.55)
        blend = feat_bar(BLEND, 0.36, stroke=WHITE, sw=2).move_to([RX + 0.4 + 0.36, -1.55, 0])
        bl_t = zh("Bilinear\ninterpolation", FS_LABEL, HL, weight=BOLD, line_spacing=0.6)
        pin_left(bl_t, RX - 0.05, -0.75)

        w = self.fit("s3_02", 0.25, 0.75, 1.6, 0.8, 1.8)
        self.play(FadeOut(callout), run_time=w[0])
        self.play(Create(cell_hl), FadeIn(q_dot, scale=2), Create(zlinks), FadeIn(zimg), Create(zbox),
                  FadeIn(zdots), FadeIn(zq, scale=2), FadeIn(zbars_g), run_time=w[1])
        self.play(LaggedStart(*[Create(l) for l in wlines], lag_ratio=0.2), FadeIn(wlabels), run_time=w[2])
        self.play(FadeIn(fxy), FadeIn(wsum), run_time=w[3])
        copies = [b.copy() for b in zbars]
        self.play(FadeIn(bl_t), *[Transform(cp, blend.copy()) for cp in copies], run_time=w[4])
        self.remove(*copies)
        self.add(blend)
        self.check_safe("s3_02")

        # ============================================================ s3_03
        self.cue("s3_03")
        mlp = mlp_icon().move_to([RX + 2.75, -1.55, 0])
        a1 = Arrow(blend.get_right(), mlp.get_left(), buff=0.12, stroke_width=3, color=GREY_A,
                   max_tip_length_to_length_ratio=0.3)
        mlp_t = Text("MLP", font=ZH, font_size=FS_BODY, color=WHITE, weight=BOLD).next_to(mlp, UP, buff=0.15)
        mlp_s = zh("2 layers × 64", FS_LABEL, DIM).next_to(mlp, DOWN, buff=0.18)
        sw_col = ManimColor(tuple(c / 255 for c in QRGB))
        swatch = Square(0.8).set_stroke(WHITE, 2).set_fill(sw_col, 1)
        swatch.move_to([SAFE_RIGHT - 1.0, -1.55, 0])
        a2 = Arrow(mlp.get_right(), swatch.get_left(), buff=0.12, stroke_width=3, color=GREY_A,
                   max_tip_length_to_length_ratio=0.3)
        sw_t = zh("Color", FS_LABEL, WHITE).next_to(swatch, UP, buff=0.15)
        sw_rgb = Text(f"RGB({QRGB[0]}, {QRGB[1]}, {QRGB[2]})", font=ZH, font_size=FS_SMALL, color=DIM)
        sw_rgb.next_to(swatch, DOWN, buff=0.15)
        if sw_rgb.get_right()[0] > SAFE_RIGHT:
            sw_rgb.shift((SAFE_RIGHT - sw_rgb.get_right()[0]) * RIGHT)
        r1, r2, r3 = self.fit("s3_03", 1.0, 1.2, 0.9)
        self.play(GrowArrow(a1), FadeIn(mlp), FadeIn(mlp_t), FadeIn(mlp_s), run_time=r1)
        self.play(LaggedStart(*[l.animate.set_fill(HL, 1) for l in mlp.layers], lag_ratio=0.4), run_time=r2)
        self.play(GrowArrow(a2), FadeIn(swatch, scale=0.6), FadeIn(sw_t), FadeIn(sw_rgb),
                  *[l.animate.set_fill(BG, 1) for l in mlp.layers], run_time=r3)
        pipeline = VGroup(a1, mlp, mlp_t, mlp_s, a2, swatch, sw_t, sw_rgb, blend, bl_t)
        self.check_safe("s3_03")

        # ============================================================ s3_04
        self.cue("s3_04")
        others = [v for v in grid.vertices if v not in CORNERS]
        dim_grp = VGroup(*[grid.dot_at(*v) for v in others], *[bars[v] for v in others])
        hot = VGroup(*[grid.dot_at(*c) for c in CORNERS])
        upd_t1 = zh("Each sample", FS_BODY, WHITE, weight=BOLD)
        upd_t1b = zh("updates only", FS_BODY, WHITE, weight=BOLD)
        upd_t2 = zh_markup(f"<span foreground='{HL.to_hex()}'>{len(CORNERS)}</span> vertices",
                           FS_BODY, WHITE, weight=BOLD)
        upd_t3 = zh(f"{N_OTHERS} others stay put", FS_LABEL, DIM)
        upd = VGroup(upd_t1, upd_t1b, upd_t2, upd_t3).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        pin_right(upd, 1.55)
        assert upd.get_left()[0] > Z0[0] + ZS + 0.1, "s3_04 label would overlap the zoomed cell"
        r1, r2, r3 = self.fit("s3_04", 1.0, 1.4, 1.0)
        # scale each dot about its own centre (scaling the VGroup would push the dots apart)
        self.play(AnimationGroup(FadeOut(VGroup(fxy, wsum), run_time=0.25),
                                 AnimationGroup(dim_grp.animate.set_opacity(0.12), grid[0].animate.set_opacity(0.3),
                                                *[d.animate.set_color(HL).scale(1.8) for d in hot],
                                                *[d.animate.set_color(HL).scale(1.4) for d in zdots],
                                                pipeline.animate.set_opacity(0.35), FadeIn(upd, shift=LEFT * 0.2),
                                                run_time=1.0)), run_time=r1)
        anims = []
        for c, zb in zip(CORNERS, zbars):
            anims += recolor_bar(zb, UPDATED[c]) + recolor_bar(bars[c], UPDATED[c])
        self.play(*anims, *[Flash(d, color=HL, flash_radius=0.22, line_length=0.12) for d in hot],
                  *[Indicate(zb, color=HL, scale_factor=1.15) for zb in zbars], run_time=r2)
        self.play(Wiggle(VGroup(*[bars[c] for c in CORNERS]), scale_value=1.3), run_time=r3)
        self.check_safe("s3_04")

        # ============================================================ s3_05
        self.cue("s3_05")
        BAR_X0, BAR_MAX = RX + 0.1, SAFE_RIGHT - RX - 0.3
        tag_calc = kind_tag("Computed")

        def panel(n):
            t_n = MathTex(f"N = {n}", font_size=54, color=WHITE)
            pin_left(t_n, RX + 0.1, 2.55)
            t_v = zh_markup(f"Vertices (N+1)² = <span foreground='{HL.to_hex()}'>{fmt_int(VERTS2[n])}</span>",
                            FS_BODY, TXT)
            pin_left(t_v, RX + 0.1, 1.6)
            t_3 = zh_markup(f"3D: (N+1)³ = {fmt_int(VERTS3[n])}", FS_LABEL, DIM)
            pin_left(t_3, RX + 0.1, 0.85)
            wbar = max(0.02, BAR_MAX * PARAMS[n] / PARAMS[N_STEPS[-1]])
            bar = Rectangle(width=wbar, height=0.42, stroke_width=0, fill_color=HL, fill_opacity=0.9)
            pin_left(bar, BAR_X0, -0.75)
            t_p = Text(fmt_int(PARAMS[n]), font=ZH, font_size=FS_BODY, color=WHITE)
            pin_left(t_p, BAR_X0, -1.4)
            return VGroup(t_n, t_v, t_3, bar, t_p)

        p_title = zh_markup(f"Parameters (N+1)² × F  (F = {F})", FS_LABEL, TXT)
        pin_left(p_title, RX + 0.1, -0.05)
        p_axis = Line([BAR_X0, -0.4, 0], [BAR_X0, -1.1, 0], color=DIM, stroke_width=2)

        def grid_for(n):
            if n <= 32:
                return vertex_grid(n, P_S, GREY_A, dot_r=min(0.05, 0.25 * P_S / n)).move_to(P_C)
            m = min(n, 128)
            g = vertex_grid(m, P_S, GREY_A, stroke=0.7 if m <= 64 else 0.4)[0].move_to(P_C)
            if n >= 128:
                fill = Square(P_S, stroke_width=0).set_fill(GREY_A, 0.12 * math.log2(n / 64)).move_to(P_C)
                g = VGroup(g, fill)
            return g

        dense_note = zh("(too fine to draw; illustration)", FS_SMALL, DIM)
        dense_note.next_to([P_C[0], P_BOTTOM, 0], DOWN, buff=0.12)
        cur = panel(N_STEPS[0])
        cur_grid = grid_for(N_STEPS[0])
        old_bits = VGroup(zbox, zlinks, zdots, zq, zbars_g, wlines, wlabels, pipeline, upd,
                          cell_hl, q_dot, grid, bar_grp)
        steps = len(N_STEPS) - 1
        w = self.fit("s3_05", 0.7, *([1.0] * steps))
        self.play(FadeOut(old_bits), FadeOut(zimg), FadeOut(tag_demo), FadeIn(cur_grid), FadeIn(cur),
                  FadeIn(p_title), FadeIn(p_axis), FadeIn(tag_calc), run_time=w[0])
        for s, n in enumerate(N_STEPS[1:], start=1):
            nxt, ng = panel(n), grid_for(n)
            extra = [FadeIn(dense_note)] if n == 128 else []
            self.play(FadeOut(cur_grid), FadeIn(ng), *[FadeTransform(a, b) for a, b in zip(cur[:3], nxt[:3])],
                      Transform(cur[3], nxt[3]), FadeTransform(cur[4], nxt[4]), *extra, run_time=0.45 * w[s])
            self.wait(0.55 * w[s])
            cur = VGroup(nxt[0], nxt[1], nxt[2], cur[3], nxt[4])
            cur_grid = ng
        self.check_safe("s3_05")

        # ============================================================ s3_06
        self.cue("s3_06", lead=0.2)
        title6 = zh("The paper's 3D example", FS_TITLE, HL, weight=BOLD)
        pin_left(title6, SAFE_LEFT, SAFE_TOP - title6.height / 2)
        tag6 = kind_tag("Illustration", "numbers from the paper")
        CS, CD = 3.5, np.array([1.1, 0.75, 0])
        cfront_c = np.array([SAFE_LEFT + 0.3 + CS / 2, -0.25, 0])
        fl, fr = cfront_c[0] - CS / 2, cfront_c[0] + CS / 2
        fb, ft = cfront_c[1] - CS / 2, cfront_c[1] + CS / 2
        top_face = Polygon([fl, ft, 0], [fr, ft, 0], [fr + CD[0], ft + CD[1], 0], [fl + CD[0], ft + CD[1], 0])
        side_face = Polygon([fr, ft, 0], [fr, fb, 0], [fr + CD[0], fb + CD[1], 0], [fr + CD[0], ft + CD[1], 0])
        for f_ in (top_face, side_face):
            f_.set_stroke(GREY_A, 2).set_fill(GREY_D, 0.35)
        face_lines = VGroup()
        for k in range(1, 16):
            t = k / 16
            face_lines.add(Line([fl + t * CS, ft, 0], [fl + t * CS + CD[0], ft + CD[1], 0]))
            face_lines.add(Line([fl + t * CD[0], ft + t * CD[1], 0], [fr + t * CD[0], ft + t * CD[1], 0]))
            face_lines.add(Line([fr + t * CD[0], fb + t * CD[1], 0], [fr + t * CD[0], ft + t * CD[1], 0]))
            face_lines.add(Line([fr, fb + t * CS, 0], [fr + CD[0], fb + t * CS + CD[1], 0]))
        face_lines.set_stroke(GREY_B, 0.6, opacity=0.5)
        # front face: one 128 x 128 slice; surface cells = the n nearest to a blob outline,
        # n chosen so the slice has the paper's fraction (illustration only)
        n_slice = round(FRAC * G3 * G3)
        yy, xx = np.mgrid[0:G3, 0:G3] + 0.5
        cx, cy = 0.5 * G3, 0.52 * G3
        rr = np.hypot(xx - cx, yy - cy)
        th = np.arctan2(yy - cy, xx - cx)
        r_c = 0.3 * G3 * (1 + 0.16 * np.sin(3 * th) + 0.08 * np.cos(5 * th + 0.7))
        dist = np.abs(rr - r_c).ravel()
        idx = np.argsort(dist, kind="stable")[:n_slice]
        sl_bg = np.zeros((G3, G3, 4), np.uint8)
        sl_bg[..., :3] = (24, 24, 24)
        sl_bg[..., 3] = 255
        sl_fg = np.zeros((G3, G3, 4), np.uint8)
        hl_rgb = [int(c * 255) for c in HL.to_rgb()]
        flat = sl_fg.reshape(-1, 4)
        flat[idx, :3] = hl_rgb
        flat[idx, 3] = 255
        front_bg = image_mob(sl_bg, CS, nearest=True).move_to(cfront_c)
        front_fg = image_mob(sl_fg, CS, nearest=True).move_to(cfront_c)
        front_grid = VGroup(*[Line([fl + k * CS / 16, fb, 0], [fl + k * CS / 16, ft, 0]) for k in range(1, 16)],
                            *[Line([fl, fb + k * CS / 16, 0], [fr, fb + k * CS / 16, 0]) for k in range(1, 16)])
        front_grid.set_stroke(GREY_B, 0.6, opacity=0.35).set_z_index(2)
        front_box = Square(CS, color=GREY_A, stroke_width=2).move_to(cfront_c).set_z_index(3)
        cube_lab = MathTex(r"128 \times 128 \times 128", font_size=32, color=TXT)
        cube_lab.next_to(front_box, DOWN, buff=0.18)
        slice_lab = zh("Front face = one slice (illustrative); yellow = surface cells", FS_SMALL, DIM)
        pin_left(slice_lab, fl, cube_lab.get_bottom()[1] - 0.25)

        TX = fr + CD[0] + 0.55
        l1 = VGroup(MathTex(r"128^3 = " + tex_int(CELLS3), font_size=46, color=WHITE),
                    zh("cells", FS_BODY, TXT)).arrange(RIGHT, buff=0.15, aligned_edge=DOWN)
        pin_left(l1, TX, 2.0)
        l2a = zh("touch the visible surface:", FS_LABEL, DIM)
        pin_left(l2a, TX, 1.05)
        l2 = VGroup(MathTex(tex_int(SURF), font_size=46, color=HL), zh("cells", FS_BODY, TXT)).arrange(
            RIGHT, buff=0.15, aligned_edge=DOWN)
        pin_left(l2, TX, 0.45)
        PB_W = SAFE_RIGHT - TX - 0.1
        pbar = Rectangle(width=PB_W, height=0.4, stroke_color=GREY_A, stroke_width=2, fill_color=GREY_E,
                         fill_opacity=0.6)
        pin_left(pbar, TX, -0.55)
        pfill = Rectangle(width=PB_W * FRAC, height=0.4, stroke_width=0, fill_color=HL, fill_opacity=1)
        pin_left(pfill, TX, -0.55)
        p100 = zh("all cells", FS_SMALL, DIM).next_to(pbar, DOWN, buff=0.1).align_to(pbar, RIGHT)
        l3 = MathTex(tex_int(SURF) + r"\,/\,128^3", "=", PCT + r"\%", font_size=44, color=WHITE)
        l3[2].set_color(HL)
        pin_left(l3, TX, -1.6)
        src6 = source_tag("arXiv:2201.05989 §2, p.3")

        old6 = Group(*self.mobjects)
        w = self.fit("s3_06", 0.35, 1.3, 1.8, 1.6, 1.6, 1.6, 1.4)
        self.play(FadeOut(old6), run_time=w[0])
        self.play(FadeIn(title6), FadeIn(tag6), FadeIn(front_bg), Create(front_box), FadeIn(front_grid),
                  FadeIn(top_face), FadeIn(side_face), FadeIn(face_lines), FadeIn(cube_lab), FadeIn(src6),
                  run_time=w[1])
        self.play(FadeIn(front_fg), FadeIn(slice_lab), run_time=w[2])
        self.play(Write(l1), run_time=w[3])
        self.play(FadeIn(l2a), FadeIn(l2, shift=UP * 0.1), run_time=w[4])
        self.play(FadeIn(pbar), FadeIn(p100), GrowFromEdge(pfill, LEFT), run_time=w[5])
        self.play(Write(l3), Indicate(pfill, color=WHITE, scale_factor=1.6), run_time=w[6])
        self.check_safe("s3_06")

        # ============================================================ s3_07
        self.cue("s3_07", lead=0.2)
        poster7 = image_mob(POSTER_ARR, P_S).move_to(P_C)
        boxes = [(540, 530, 440, 440), (95, 150, 210, 210), TEXT_BOX]
        names = ["Large regions", "Medium shapes", "Fine texture"]
        PZ, PGAP = 1.9, 0.32
        ys = [SAFE_TOP - 0.05 - PZ / 2 - k * (PZ + PGAP) for k in range(3)]
        frames, panels, plabels = [], [], []
        for k, (box, name, col) in enumerate(zip(boxes, names, LEVEL_COLORS)):
            x0b, y0b, bw, bh = box
            fr7 = Rectangle(width=bw / PW * P_S, height=bh / PH * P_S, color=col, stroke_width=4)
            fr7.move_to((px_pt(x0b, y0b) + px_pt(x0b + bw, y0b + bh)) / 2).set_z_index(5)
            crop = POSTER_ARR[y0b:y0b + bh, x0b:x0b + bw]
            pm = image_mob(crop, PZ, nearest=bw < 200)
            pm.move_to([RX + 0.25 + PZ / 2, ys[k], 0])
            pb = SurroundingRectangle(pm, buff=0, color=col, stroke_width=4)
            lab = zh(name, FS_BODY, col, weight=BOLD)
            scale_t = zh(f"{bw} × {bh} pixels", FS_SMALL, DIM)
            lab_g = VGroup(lab, scale_t).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            pin_left(lab_g, pb.get_right()[0] + 0.35, ys[k])
            frames.append(fr7)
            panels.append(Group(pm, pb))
            plabels.append(lab_g)
        old7 = Group(*self.mobjects)
        w = self.fit("s3_07", 0.25, 0.5, 1.0, 1.0)
        self.play(FadeOut(old7), FadeIn(poster7), run_time=w[0])
        for k in range(3):
            self.play(Create(frames[k]), FadeIn(panels[k], shift=RIGHT * 0.2), FadeIn(plabels[k]), run_time=w[k + 1])
        self.check_safe("s3_07")

        # ============================================================ s3_08
        self.cue("s3_08")
        shade = Square(P_S, stroke_width=0).set_fill(BLACK, 0.5).move_to(P_C).set_z_index(1)
        lgrids = []
        for k, (n, col) in enumerate(zip(LEVEL_N, LEVEL_COLORS)):
            g = vertex_grid(n, P_S, col, dot_r=0.06, stroke=3 - 0.6 * k).move_to(P_C).set_z_index(2 + k)
            lgrids.append(g)
        q8 = Dot(uv_pt(QU, QV), radius=0.08, color=HL).set_z_index(10)
        ROW_Y = [2.45, 1.35, 0.25]
        rows, lv_lines, lv_bars = [], [], []
        for k, (n, name, col) in enumerate(zip(LEVEL_N, LEVEL_NAME, LEVEL_COLORS)):
            lab = VGroup(zh(name, FS_BODY, col, weight=BOLD), MathTex(f"N = {n}", font_size=34, color=col))
            lab.arrange(RIGHT, buff=0.25)
            pin_left(lab, RX + 0.1, ROW_Y[k])
            rows.append(lab)
            cs, ws, vec = LV_Q[k]
            lines = VGroup(*[Line(q8.get_center(), lgrids[k].vertex(*c), color=col, stroke_width=1.5 + 9 * wi)
                             for c, wi in zip(cs, ws)]).set_z_index(8)
            lv_lines.append(lines)
            b = feat_bar(vec, 0.42, stroke=col, sw=3)
            pin_left(b, RX + 3.3, ROW_Y[k])
            lv_bars.append(b)
        CY = -1.3
        cat_cells = 2 * len(LEVEL_N)
        cat_x0 = RX + 0.1
        targets = []
        for k in range(3):
            t = lv_bars[k].copy()
            pin_left(t, cat_x0 + k * F * 0.42, CY)
            targets.append(t)
        cat_all = VGroup(*targets)
        brace = Brace(cat_all, DOWN, buff=0.12, color=DIM)
        cat_t = zh_markup(f"{len(LEVEL_N)} levels × {F} = {CONCAT.size} numbers", FS_BODY, WHITE)
        cat_t.next_to(brace, DOWN, buff=0.12)
        if cat_t.get_left()[0] < RX:
            cat_t.shift((RX - cat_t.get_left()[0]) * RIGHT)
        cat_head = zh("Concatenate", FS_BODY + 4, HL, weight=BOLD)
        cat_head.next_to(cat_all, RIGHT, buff=0.4)
        assert cat_cells == CONCAT.size
        tag8 = kind_tag("Illustration", "three levels; the paper uses 16")

        old8 = Group(*[m for m in self.mobjects if m is not poster7])
        w = self.fit("s3_08", 0.25, 0.75, 1.9, 1.9)
        self.play(FadeOut(old8), FadeIn(shade), FadeIn(tag8), run_time=w[0])
        self.play(LaggedStart(*[AnimationGroup(Create(g[0]), FadeIn(g[1]), FadeIn(r))
                                for g, r in zip(lgrids, rows)], lag_ratio=0.35),
                  FadeIn(q8, scale=2), run_time=w[1])
        self.play(LaggedStart(*[AnimationGroup(LaggedStart(*[Create(l) for l in ls], lag_ratio=0.1),
                                               FadeIn(b, shift=RIGHT * 0.2))
                                for ls, b in zip(lv_lines, lv_bars)], lag_ratio=0.35), run_time=w[2])
        self.play(*[ReplacementTransform(b.copy(), t) for b, t in zip(lv_bars, targets)],
                  GrowFromCenter(brace), FadeIn(cat_t), FadeIn(cat_head), run_time=w[3])
        self.check_safe("s3_08")

        # ============================================================ s3_09
        self.cue("s3_09", lead=0.25)
        n_img = len(LV_KS)
        GAP = 0.17
        TS = min(1.95, (SAFE_RIGHT - SAFE_LEFT - (n_img - 1) * GAP) / n_img)
        xs = [SAFE_LEFT + TS / 2 + i * (TS + GAP) for i in range(n_img)]
        title9 = zh("Only the first k levels", FS_TITLE, WHITE, weight=BOLD)
        pin_left(title9, SAFE_LEFT, SAFE_TOP - title9.height / 2)
        tag9 = kind_tag("Our experiment", "our own trained model") if LV_REAL else kind_tag("Illustration", "placeholder: real images not generated yet")
        Y_K, Y_FULL = 2.45, 1.2
        Y_CROP = Y_FULL - TS - 0.2
        cols9 = []
        for x, k, full, crop in zip(xs, LV_KS, LV_FULL, LV_CROP):
            kl = MathTex(f"k = {k}", font_size=32, color=WHITE).move_to([x, Y_K, 0])
            fm = image_mob(full, TS).move_to([x, Y_FULL, 0])
            fb_ = SurroundingRectangle(fm, buff=0, color=GREY_B, stroke_width=1.5)
            cm = image_mob(crop, TS, nearest=True).move_to([x, Y_CROP, 0])
            cb_ = SurroundingRectangle(cm, buff=0, color=GREY_B, stroke_width=1.5)
            cols9.append(Group(kl, fm, fb_, cm, cb_))
        arr_y = Y_CROP - TS / 2 - 0.4
        arrow9 = Arrow([xs[0], arr_y, 0], [xs[-1], arr_y, 0], buff=0, stroke_width=4, color=GREY_A,
                       max_tip_length_to_length_ratio=0.04)
        t_coarse = zh("Coarse levels: outline", FS_LABEL, LEVEL_COLORS[0])
        pin_left(t_coarse, SAFE_LEFT, arr_y - 0.35)
        t_fine = zh("Add fine levels: detail", FS_LABEL, LEVEL_COLORS[2])
        pin_right(t_fine, arr_y - 0.35)
        crop_note = zh("Bottom row: small text, zoomed", FS_SMALL, DIM)
        crop_note.move_to([(t_coarse.get_right()[0] + t_fine.get_left()[0]) / 2, t_coarse.get_center()[1], 0])

        old9 = Group(*self.mobjects)
        w = self.fit("s3_09", 0.3, 0.6, 2.0)
        self.play(FadeOut(old9), run_time=w[0])
        # labels first (short sentence): they must stay readable while the columns arrive
        self.play(FadeIn(title9), FadeIn(tag9), FadeIn(crop_note), FadeIn(t_coarse), FadeIn(t_fine), run_time=w[1])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cols9], lag_ratio=0.3),
                  GrowArrow(arrow9), run_time=w[2])
        self.check_safe("s3_09")

        self.finish()
