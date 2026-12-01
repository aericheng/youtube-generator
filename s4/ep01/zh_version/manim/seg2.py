"""Segment 2: an MLP memorising an image; no encoding vs frequency encoding (s2_01 .. s2_09).

    python render.py 2 [--draft]

Every experiment number on screen is read from ../exp/A (summary.csv, meta.json, crop.json) and the
reconstructions in ../exp/A/recon; pixel values in s2_01 are read from exp/input/poster.png.
"""
import csv
import json
import math
import sys

from PIL import Image

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ inputs (all from exp/)
EXP = EP_DIR / "exp"
A_DIR = EXP / "A"
REC = A_DIR / "recon"
POSTER_ARR = np.asarray(Image.open(EXP / "input" / "poster.png").convert("RGB"))
PH, PW = POSTER_ARR.shape[:2]


def _rgb(name):
    return np.ascontiguousarray(np.asarray(Image.open(REC / name).convert("RGB")))


IMG = {
    "gt": _rgb("gt.png"), "gt_crop": _rgb("gt_crop.png"),
    "none": _rgb("none_8x256_stepfinal.png"), "none_crop": _rgb("none_8x256_stepfinal_crop.png"),
    "freq": _rgb("freq_8x256_stepfinal.png"), "freq_crop": _rgb("freq_8x256_stepfinal_crop.png"),
}
with open(A_DIR / "summary.csv", encoding="utf-8", newline="") as _f:
    SUM = {r["method"]: r for r in csv.DictReader(_f)}
META = json.loads((A_DIR / "meta.json").read_text(encoding="utf-8"))
_cb = json.loads((A_DIR / "crop.json").read_text(encoding="utf-8"))["boxes"]["crop"]
BOX = (_cb["x0"], _cb["y0"], _cb["w"], _cb["h"])

STEPS = int(META["training"]["steps"])
DEPTH = int(META["methods"]["none_8x256"]["depth"])
WIDTH = int(META["methods"]["none_8x256"]["width"])
NFREQ = int(META["methods"]["freq_8x256"]["n_freq"])
PSNR_NONE = float(SUM["none_8x256"]["final_psnr_mean"])
PSNR_FREQ = float(SUM["freq_8x256"]["final_psnr_mean"])
PSNR_FREQ_STD = float(SUM["freq_8x256"]["final_psnr_std"])
MLP_PARAMS_FREQ = int(SUM["freq_8x256"]["mlp_params"])
TXT_PSNR_NONE = f"{PSNR_NONE:.1f}"
TXT_PSNR_FREQ = f"{PSNR_FREQ:.0f}"
TXT_FREQ_MEAN_STD = f"{PSNR_FREQ:.2f} ± {PSNR_FREQ_STD:.2f}"
TXT_STEPS = fmt_int(STEPS)

print(f"[seg2] steps={STEPS} depth={DEPTH} width={WIDTH} n_freq={NFREQ}")
print(f"[seg2] none_8x256 final_psnr_mean={PSNR_NONE} -> '{TXT_PSNR_NONE}'")
print(f"[seg2] freq_8x256 final_psnr_mean={PSNR_FREQ} std={PSNR_FREQ_STD} -> '{TXT_PSNR_FREQ}', '{TXT_FREQ_MEAN_STD}'")
print(f"[seg2] freq_8x256 mlp_params={MLP_PARAMS_FREQ} (none_8x256 {SUM['none_8x256']['mlp_params']})")
print(f"[seg2] crop box (x0,y0,w,h) = {BOX}")

# ------------------------------------------------------------------ helpers
RES_NEAREST = RESAMPLING_ALGORITHMS["nearest"]


def image_mob(arr, height, nearest=False):
    m = ImageMobject(np.ascontiguousarray(arr))
    if nearest:
        m.set_resampling_algorithm(RES_NEAREST)
    m.scale_to_fit_height(height)
    return m


# ---- s2_01 layout
P_S = 4.9
P_C = np.array([-3.7, 0.25, 0.0])
BAR_L = 3.4          # bar length for value 255
RGB_COL = [RED_C, GREEN_C, BLUE_C]
RGB_NAME = ["R", "G", "B"]
BAR_X = 2.1         # left end of the bars
BAR_Y = [0.35, -0.5, -1.35]

# ---- comparison layout (s2_03, s2_04, s2_07)
FULL_H, CROP_H = 2.5, 3.5
CMP_Y = 0.45
PAIR_W = FULL_H + 0.15 + CROP_H
PAIR_GAP = 0.5
X_LEFT = -(2 * PAIR_W + PAIR_GAP) / 2
PAIR_X = [X_LEFT, X_LEFT + PAIR_W + PAIR_GAP]       # left edges of the two pairs
PSNR_X = PAIR_X[1] + PAIR_W / 2


def pair_build(full_arr, crop_arr, left):
    """Full image + yellow crop box on the left, enlarged crop (nearest) on the right."""
    full = image_mob(full_arr, FULL_H).move_to([left + FULL_H / 2, CMP_Y, 0])
    s = FULL_H / PH
    x0, y0, w, h = BOX
    box = Rectangle(width=w * s, height=h * s).set_stroke(HL, 3).set_fill(opacity=0)
    box.move_to(full.get_center() + np.array([(x0 + w / 2 - PW / 2) * s, -(y0 + h / 2 - PH / 2) * s, 0]))
    crop = image_mob(crop_arr, CROP_H, nearest=True).move_to([left + FULL_H + 0.15 + CROP_H / 2, CMP_Y, 0])
    frame = SurroundingRectangle(crop, buff=0).set_stroke(HL, 3).set_fill(opacity=0)
    return full, box, crop, frame


def pair_label(text, left, color):
    t = zh(text, FS_LABEL, color, weight=BOLD)
    t.move_to([left + PAIR_W / 2, CMP_Y + CROP_H / 2 + 0.38, 0])
    return t


# ---- 1-D toy for s2_05
F_BASE = 4                                   # square wave: 4 periods on [0, 1]
RIPPLE_F, RIPPLE_A = 24, 0.15                # extra fast detail
XS = np.linspace(0, 1, 700)
HARM = list(range(1, 42, 2))


def toy_target(xs):
    y = np.zeros_like(xs)
    for m in HARM:
        y += 4 / (np.pi * m) * np.sin(2 * np.pi * F_BASE * m * xs)
    return y * 0.9 + RIPPLE_A * np.sin(2 * np.pi * RIPPLE_F * xs)


def toy_fit(xs, a):
    """Low-pass version of the target; the cut-off rises with training progress a but stays low."""
    fc = 4.0 + 11.0 * a
    y = np.zeros_like(xs)
    for m in HARM:
        f = F_BASE * m
        y += 0.9 * 4 / (np.pi * m) * np.sin(2 * np.pi * f * xs) * math.exp(-(f / fc) ** 2)
    y += RIPPLE_A * math.exp(-(RIPPLE_F / fc) ** 2) * np.sin(2 * np.pi * RIPPLE_F * xs)
    return y


def mlp_diagram(cx, cy, width, counts=(2, 5, 5, 5, 3), gap=0.5, r=0.14):
    """Schematic fully-connected network.  Returns (group, node_layers, edge_groups)."""
    xs = np.linspace(cx - width / 2, cx + width / 2, len(counts))
    cols = [TEAL_C] + [BLUE_C] * (len(counts) - 2) + [ORANGE]
    layers = []
    for x, n, col in zip(xs, counts, cols):
        ys = cy + (np.arange(n) - (n - 1) / 2) * -gap
        layers.append(VGroup(*[Circle(radius=r).set_stroke(col, 3).set_fill(col, 0.25).move_to([x, y, 0])
                               for y in ys]))
    egs = []
    for a, b in zip(layers[:-1], layers[1:]):
        eg = VGroup(*[Line(p.get_right(), q.get_left()) for p in a for q in b])
        eg.set_stroke(GREY_B, 1.1, opacity=0.5)
        egs.append(eg)
    g = VGroup(*egs, *layers)
    return g, layers, egs


class Seg2(SegScene):
    SEG = 2

    # ---------------------------------------------------------------- utilities
    def check_safe(self, where):
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg2] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def clear_all(self, rt):
        mobs = list(self.mobjects)
        for m in mobs:
            m.clear_updaters()
        if mobs:
            self.play(FadeOut(Group(*mobs)), run_time=rt)

    def compare_panel(self, key, label, color):
        gf, gb, gc, gfr = pair_build(IMG["gt"], IMG["gt_crop"], PAIR_X[0])
        rf, rb, rc, rfr = pair_build(IMG[key], IMG[key + "_crop"], PAIR_X[1])
        l1 = pair_label("原圖", PAIR_X[0], TXT)
        l2 = pair_label(label, PAIR_X[1], color)
        return gf, gb, gc, gfr, rf, rb, rc, rfr, l1, l2

    def construct(self):
        # ============================================================ s2_01
        self.cue("s2_01")
        poster = image_mob(POSTER_ARR, P_S).move_to(P_C)
        pframe = SurroundingRectangle(poster, buff=0).set_stroke(GREY_B, 2)
        tr = ValueTracker(0.0)

        def uv(t):
            return (0.5 + 0.38 * math.sin(2 * math.pi * 1.3 * t + 0.4),
                    0.5 + 0.38 * math.sin(2 * math.pi * 2.1 * t))

        def px(t):
            u, v = uv(t)
            return POSTER_ARR[min(PH - 1, int(v * PH)), min(PW - 1, int(u * PW))]

        def dot_pos(t):
            u, v = uv(t)
            return P_C + np.array([(u - 0.5) * P_S, (0.5 - v) * P_S, 0])

        dot = Dot(radius=0.11, color=WHITE).set_stroke(BLACK, 3).set_z_index(5)
        dot.move_to(dot_pos(0))
        dot.add_updater(lambda m: m.move_to(dot_pos(tr.get_value())))
        ring = Circle(radius=0.2).set_stroke(HL, 3).set_z_index(5)
        ring.add_updater(lambda m: m.move_to(dot_pos(tr.get_value())))

        eq = MathTex(r"(x,\,y)\ \longrightarrow\ (R,\,G,\,B)", font_size=58)
        eq.move_to([3.4, 2.35, 0])
        coord = always_redraw(lambda: zh(f"x = {uv(tr.get_value())[0]:.2f}    y = {uv(tr.get_value())[1]:.2f}",
                                         FS_BODY, TXT).move_to([BAR_X, 1.25, 0], aligned_edge=LEFT))
        bars, nums, names = [], [], []
        for c in range(3):
            names.append(zh(RGB_NAME[c], FS_BODY, RGB_COL[c], weight=BOLD).move_to([BAR_X - 0.4, BAR_Y[c], 0]))
            bars.append(always_redraw(
                lambda c=c: Rectangle(width=max(0.02, float(px(tr.get_value())[c]) / 255 * BAR_L), height=0.34)
                .set_fill(RGB_COL[c], 1).set_stroke(width=0)
                .move_to([BAR_X, BAR_Y[c], 0], aligned_edge=LEFT)))
            nums.append(always_redraw(
                lambda c=c: zh(str(int(px(tr.get_value())[c])), FS_BODY, WHITE)
                .move_to([BAR_X + BAR_L + 0.25, BAR_Y[c], 0], aligned_edge=LEFT)))
        swatch = always_redraw(lambda: Square(0.55).set_fill(rgb_to_color(px(tr.get_value()) / 255.0), 1)
                               .set_stroke(WHITE, 2).move_to([BAR_X + 0.275, -2.25, 0]))
        sw_lab = zh("該點的顏色", FS_LABEL, DIM).move_to([BAR_X + 0.55 + 0.2, -2.25, 0], aligned_edge=LEFT)
        a = 0.7
        b = self.left("s2_01") * 0.95 - a
        self.play(FadeIn(poster), FadeIn(pframe), FadeIn(dot), FadeIn(ring), FadeIn(eq), FadeIn(coord),
                  *[FadeIn(x) for x in names + bars + nums], FadeIn(swatch), FadeIn(sw_lab), run_time=a)
        self.check_safe("s2_01")
        self.play(tr.animate.set_value(1.0), run_time=b, rate_func=linear)

        # ============================================================ s2_02
        self.cue("s2_02")
        self.clear_all(0.3)
        mg, layers, egs = mlp_diagram(0, 0.0, 6.6)
        title = zh("MLP：全連接網路", FS_TITLE, TXT, weight=BOLD).move_to([0, 2.6, 0])
        in_lab = VGroup(zh("輸入", FS_LABEL, TEAL_C), MathTex(r"(x,\,y)", font_size=40, color=TEAL_C)
                        ).arrange(DOWN, buff=0.12).next_to(layers[0], LEFT, buff=0.5)
        out_lab = VGroup(zh("輸出", FS_LABEL, ORANGE), MathTex(r"(R,\,G,\,B)", font_size=40, color=ORANGE)
                         ).arrange(DOWN, buff=0.12).next_to(layers[-1], RIGHT, buff=0.5)
        tag2 = kind_tag("示意", f"實際是 {DEPTH} 層 × {WIDTH}")
        self.play(FadeIn(title), FadeIn(tag2), *[FadeIn(g) for g in egs], *[FadeIn(L) for L in layers], run_time=0.7)
        self.play(FadeIn(in_lab, shift=RIGHT * 0.2), FadeIn(out_lab, shift=LEFT * 0.2), run_time=0.5)
        self.check_safe("s2_02")

        # ============================================================ s2_03
        self.cue("s2_03")
        self.clear_all(0.25)
        gf, gb, gc, gfr, rf, rb, rc, rfr, l1, l2 = self.compare_panel("none", "不編碼（座標直接輸入）", RED_C)
        tag3 = kind_tag("自製實驗", f"MLP {DEPTH} 層 × {WIDTH}｜訓練 {TXT_STEPS} 步")
        note_gt = zh("小字清楚", FS_LABEL, TEAL_C).move_to([PAIR_X[0] + PAIR_W / 2, -1.7, 0])
        note_no = zh("小字整片消失", FS_LABEL, RED_C).move_to([PAIR_X[1] + PAIR_W / 2, -1.7, 0])
        self.play(FadeIn(gf), FadeIn(rf), FadeIn(gb), FadeIn(rb), FadeIn(l1), FadeIn(l2), FadeIn(tag3), run_time=0.5)
        self.play(FadeIn(gc), FadeIn(rc), FadeIn(gfr), FadeIn(rfr), run_time=0.6)
        r = self.fit("s2_03", 1.0, 1.5)
        self.play(FadeIn(note_gt), FadeIn(note_no), run_time=r[0])
        self.play(Indicate(rfr, color=HL, scale_factor=1.04), run_time=r[1])
        self.check_safe("s2_03")

        # ============================================================ s2_04
        self.cue("s2_04")
        psnr = zh(f"PSNR = {TXT_PSNR_NONE} dB", 48, WHITE, weight=BOLD).move_to([PSNR_X, -2.25, 0])
        psnr_note = zh("PSNR：越高越接近原圖", FS_SMALL + 2, DIM).move_to([PSNR_X, -2.8, 0])
        self.play(FadeIn(psnr, scale=1.1), run_time=0.6)
        self.play(FadeIn(psnr_note), run_time=0.5)
        self.check_safe("s2_04")

        # ============================================================ s2_05
        self.cue("s2_05")
        self.clear_all(0.3)
        PCX, PCY, PW_, PH_ = 0.0, 0.55, 10.4, 3.4
        yscale = (PH_ / 2) / 1.35

        def P(x, y):
            return np.array([PCX - PW_ / 2 + x * PW_, PCY + y * yscale, 0.0])

        axis_x = Line(P(0, 0), P(1.0, 0)).set_stroke(DIM, 2)
        axis_y = Line(P(0, -1.35), P(0, 1.35)).set_stroke(DIM, 2)
        target = VMobject().set_stroke(GREY_A, 4)
        target.set_points_as_corners([P(x, y) for x, y in zip(XS, toy_target(XS))])
        a_tr = ValueTracker(0.0)
        fitc = VMobject().set_stroke(HL, 5)

        def upd_fit(m):
            m.set_points_as_corners([P(x, y) for x, y in zip(XS, toy_fit(XS, a_tr.get_value()))])

        fitc.add_updater(upd_fit)
        upd_fit(fitc)
        t5 = zh("MLP 偏好平滑的函數", FS_TITLE, TXT, weight=BOLD).move_to([SAFE_LEFT, 3.1, 0], aligned_edge=LEFT)
        tag5 = kind_tag("示意", "一維玩具例子")
        lg1 = VGroup(Line(ORIGIN, RIGHT * 0.6).set_stroke(GREY_A, 4), zh("目標：變化很快的細節", FS_LABEL, GREY_A)
                     ).arrange(RIGHT, buff=0.2)
        lg2 = VGroup(Line(ORIGIN, RIGHT * 0.6).set_stroke(HL, 5), zh("MLP 的擬合：平滑", FS_LABEL, HL)
                     ).arrange(RIGHT, buff=0.2)
        lg = VGroup(lg1, lg2).arrange(RIGHT, buff=0.9).move_to([0, -1.55, 0])
        cap = zh("細節學得非常慢，追不上", FS_BODY + 2, WHITE).move_to([0, -2.4, 0])
        self.play(FadeIn(t5), Create(axis_x), Create(axis_y), FadeIn(tag5), run_time=0.5)
        self.add(fitc)
        self.play(Create(target), FadeIn(lg), run_time=0.8)
        r = self.fit("s2_05", 3.2, 0.8)
        self.play(a_tr.animate.set_value(1.0), run_time=r[0], rate_func=smooth)
        self.play(FadeIn(cap), run_time=r[1])
        self.check_safe("s2_05")

        # ============================================================ s2_06
        self.cue("s2_06")
        self.clear_all(0.25)
        t6 = zh("frequency encoding", FS_TITLE, TXT, weight=BOLD).move_to([SAFE_LEFT, 3.1, 0], aligned_edge=LEFT)
        AX_C, AX_W, AX_H = np.array([-1.9, 1.2, 0]), 8.4, 3.0

        def Q(x, y):
            return AX_C + np.array([(x - 0.5) * AX_W, y * AX_H / 2.4, 0])

        ax6x = Line(Q(0, 0), Q(1, 0)).set_stroke(DIM, 2)
        ax6y = Line(Q(0, -1.15), Q(0, 1.15)).set_stroke(DIM, 2)
        xlab = MathTex("x", font_size=34, color=DIM).next_to(ax6x, RIGHT, buff=0.15)
        k_cols = [BLUE_C, TEAL_C, ORANGE, RED_C]
        xs6 = np.linspace(0, 1, 800)
        curves, legends = [], []
        for k in range(4):
            c = VMobject().set_stroke(k_cols[k], 4)
            c.set_points_as_corners([Q(x, math.sin(2 ** k * math.pi * x)) for x in xs6])
            curves.append(c)
            lab = MathTex(rf"\sin(2^{{{k}}}\pi x)", font_size=36, color=k_cols[k])
            legends.append(lab)
        lgd = VGroup(*legends).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([5.0, 1.15, 0])
        note6 = zh("自製實驗把 x 縮放到 [−1, 1]，並乘上 π", FS_SMALL, DIM).move_to([-1.9, -0.5, 0])
        f1 = MathTex(r"\mathrm{enc}(x)=\big(\sin(2^{0}x),\,\sin(2^{1}x),\,\ldots,\,\sin(2^{L-1}x),",
                     font_size=34)
        f2 = MathTex(r"\cos(2^{0}x),\,\ldots,\,\cos(2^{L-1}x)\big)", font_size=34)
        form = VGroup(f1, f2).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        f2.shift(RIGHT * 1.3)
        form.move_to([0, -1.75, 0])
        src6 = source_tag("arXiv:2201.05989 Eq. 1, p.2")
        self.play(FadeIn(t6), Create(ax6x), Create(ax6y), FadeIn(xlab),
                  AnimationGroup(Create(curves[0]), FadeIn(legends[0]), lag_ratio=0.0), run_time=0.9)
        for k in range(1, 4):
            self.play(Create(curves[k]), FadeIn(legends[k]), run_time=0.8)
        self.play(FadeIn(note6), run_time=0.3)
        self.play(Write(form), FadeIn(src6), run_time=1.6)
        self.check_safe("s2_06")

        # ============================================================ s2_07
        self.cue("s2_07")
        self.clear_all(0.2)
        gf, gb, gc, gfr, rf, rb, rc, rfr, l1, l2 = self.compare_panel("freq", "frequency encoding", TEAL_C)
        tag7 = kind_tag("自製實驗", f"MLP {DEPTH} 層 × {WIDTH}｜訓練 {TXT_STEPS} 步｜{NFREQ} 個頻率")
        note_gt = zh("小字清楚", FS_LABEL, TEAL_C).move_to([PAIR_X[0] + PAIR_W / 2, -1.7, 0])
        note_fq = zh("小字回來了，但有雜紋", FS_LABEL, HL).move_to([PAIR_X[1] + PAIR_W / 2, -1.7, 0])
        psnr7 = zh(f"PSNR ≈ {TXT_PSNR_FREQ} dB", 48, WHITE, weight=BOLD).move_to([PSNR_X, -2.25, 0])
        std7 = zh(f"三次實驗：平均 ± 標準差 = {TXT_FREQ_MEAN_STD} dB", FS_SMALL + 2, DIM).move_to([PSNR_X, -2.8, 0])
        self.play(FadeIn(gf), FadeIn(rf), FadeIn(gb), FadeIn(rb), FadeIn(l1), FadeIn(l2), FadeIn(tag7), run_time=0.45)
        self.play(FadeIn(gc), FadeIn(rc), FadeIn(gfr), FadeIn(rfr), FadeIn(note_gt), FadeIn(note_fq), run_time=0.5)
        self.play(FadeIn(psnr7, scale=1.1), run_time=0.4)
        self.play(FadeIn(std7), run_time=0.4)
        self.check_safe("s2_07")

        # ============================================================ s2_08
        self.cue("s2_08")
        self.clear_all(0.25)
        mg, layers, egs = mlp_diagram(0, 0.0, 6.6)
        all_edges = VGroup(*egs)
        t8 = zh("每一步都要更新整個網路", FS_TITLE + 4, HL, weight=BOLD).move_to([0, 2.55, 0])
        pcount = zh(f"MLP 參數量：{fmt_int(MLP_PARAMS_FREQ)}", FS_BODY + 4, WHITE).move_to([0, -1.95, 0])
        pnote = zh(f"{DEPTH} 層 × {WIDTH}（含 frequency encoding 的輸入）", FS_SMALL + 2, DIM).move_to([0, -2.6, 0])
        tag8 = kind_tag("示意", f"實際是 {DEPTH} 層 × {WIDTH}")
        self.play(*[FadeIn(g) for g in egs], *[FadeIn(L) for L in layers], FadeIn(tag8), FadeIn(t8), run_time=0.6)
        for n in range(2):
            self.play(all_edges.animate.set_stroke(HL, 2.6, opacity=1.0),
                      *[L.animate.set_fill(HL, 0.7) for L in layers], run_time=0.35)
            self.play(all_edges.animate.set_stroke(GREY_B, 1.1, opacity=0.5),
                      *[L.animate.set_fill(BLUE_C, 0.25) for L in layers], run_time=0.3)
        self.play(all_edges.animate.set_stroke(HL, 2.6, opacity=1.0), FadeIn(pcount), FadeIn(pnote), run_time=0.7)
        self.check_safe("s2_08")

        # ============================================================ s2_09
        self.cue("s2_09")
        self.clear_all(0.4)
        q1 = Text("能不能讓「記住細節」", font=ZH, font_size=52, color=WHITE, t2c={"記住細節": HL})
        q2 = Text("不要全壓在網路身上？", font=ZH, font_size=52, color=WHITE)
        q = VGroup(q1, q2).arrange(DOWN, buff=0.4).move_to(ORIGIN)
        self.play(FadeIn(q1, shift=UP * 0.2), run_time=0.7)
        self.play(FadeIn(q2, shift=UP * 0.2), run_time=0.7)
        self.check_safe("s2_09")

        self.finish()
