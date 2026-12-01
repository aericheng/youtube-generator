"""Segment 8: limitations -- collisions cost, small MLP, speed tied to hardware, and one number that does not add up
(s8_01 .. s8_08).

    python render.py 8 [--draft]

Provenance on screen is always one of:
  Paper   -> words / numbers read off the PDF (page tagged)
  Our experiment -> exp/B (T sweep); PSNR = mean of the 3 seeds in exp/B/sweep.csv, crops = seed 0
  Computed -> computed below (12:45 / 1:48)
  Illustration -> schematic only, no data
"""
import csv
import sys
from collections import defaultdict

from PIL import Image

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ data (all computed / read)
SWEEP_CSV = EP_DIR / "exp" / "B" / "sweep.csv"
RECON_DIR = EP_DIR / "exp" / "B" / "recon"
GT_CROP = EP_DIR / "exp" / "A" / "recon" / "gt_crop.png"

T_SHOW = [8, 10, 12, 14]


def load_psnr():
    acc = defaultdict(list)
    with open(SWEEP_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            acc[int(row["log2T"])].append(float(row["final_psnr_db"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


PSNR, N_SEEDS = load_psnr()
for _t in T_SHOW:
    assert N_SEEDS[_t] == 3
print("[seg8] mean final PSNR over seeds: " + ", ".join(f"T=2^{t}: {PSNR[t]:.2f} dB" for t in T_SHOW))

# Fig. 2 (arXiv:2201.05989 p.3): training times printed under (b) Frequency and (e) Hash table T = 2^14
TIME_B = (12, 45)
TIME_E = (1, 48)
SEC_B = TIME_B[0] * 60 + TIME_B[1]
SEC_E = TIME_E[0] * 60 + TIME_E[1]
RATIO = SEC_B / SEC_E
RATIO_S = f"{RATIO:.1f}"
assert RATIO_S == "7.1"
print(f"[seg8] {TIME_B[0]}:{TIME_B[1]:02d} = {SEC_B} s, {TIME_E[0]}:{TIME_E[1]:02d} = {SEC_E} s, "
      f"{SEC_B} / {SEC_E} = {RATIO!r} -> shown as {RATIO_S}")


def mmss(t):
    return f"{t[0]}:{t[1]:02d}"


# ------------------------------------------------------------------ helpers
def image_mob(path_or_arr, size, nearest=True):
    arr = np.asarray(Image.open(path_or_arr).convert("RGB")) if not isinstance(path_or_arr, np.ndarray) else path_or_arr
    m = ImageMobject(np.ascontiguousarray(arr))
    if nearest:
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.scale_to_fit_height(size)
    return m


def fit_width(m, max_w):
    if m.width > max_w:
        m.scale(max_w / m.width)
    return m


def paper_tag(text="Paper"):
    """Blue pill: the content next to it is quoted / read from the paper."""
    col = BLUE_B
    word = Text(text, font=ZH, font_size=FS_TAG, color=col, weight=BOLD)
    box = SurroundingRectangle(word, buff=0.08, corner_radius=0.08, color=col, stroke_width=1.5)
    return VGroup(box, word)


def mlp_icon(sizes=(2, 5, 5, 3), w=2.4, h=1.7, color=GREY_A):
    cols = len(sizes)
    layers = []
    for c, n in enumerate(sizes):
        x = -w / 2 + c * w / (cols - 1)
        pitch = h / (max(sizes) - 1)
        ys = (np.arange(n) - (n - 1) / 2) * -pitch
        layers.append(VGroup(*[Circle(0.1, color=color, stroke_width=2).set_fill(BG, 1).move_to([x, y, 0])
                               for y in ys]))
    edges = VGroup()
    for a, b in zip(layers[:-1], layers[1:]):
        for p in a:
            for q in b:
                edges.add(Line(p.get_center(), q.get_center(), stroke_width=0.8, color=GREY_B).set_opacity(0.5))
    nodes = VGroup(*layers)
    nodes.set_z_index(2)
    return VGroup(edges, nodes)


def shiny_sphere(radius=1.0):
    """Schematic glossy sphere: concentric discs drifting to the upper left + a specular spot (Illustration)."""
    g = VGroup()
    base = Circle(radius, stroke_width=2, stroke_color=GREY_B).set_fill("#27364d", 1)
    g.add(base)
    shades = ["#33496b", "#42628c", "#5b82b0", "#86a9d1", "#bcd2ea"]
    for k, col in enumerate(shades):
        r = radius * (0.88 - 0.17 * k)
        c = Circle(r, stroke_width=0).set_fill(col, 1)
        c.move_to(base.get_center() + np.array([-0.07, 0.09, 0]) * radius * (k + 1) * 0.9)
        g.add(c)
    spec = Ellipse(width=0.34 * radius, height=0.2 * radius, stroke_width=0).set_fill(WHITE, 1)
    spec.rotate(PI / 5).move_to(base.get_center() + np.array([-0.42, 0.48, 0]) * radius)
    g.add(spec)
    return g


# ------------------------------------------------------------------ header (title + three numbered slots)
HEAD_Y = SAFE_TOP - 0.95   # lowered so the top-right kind_tag (English words are wider) clears the pills
PILL_W, PILL_H = 3.15, 0.55
PILL_X = [-1.725, 1.545, 4.815]
PILL_LABELS = ["Collisions cost", "Small MLP", "Hardware-bound"]


def make_pills():
    pills, labels = [], []
    for i in range(3):
        c = np.array([PILL_X[i], HEAD_Y, 0])
        box = RoundedRectangle(width=PILL_W, height=PILL_H, corner_radius=0.16, stroke_color=GREY_C,
                               stroke_width=2).set_fill(BG, 0)
        box.move_to(c)
        ring = Circle(0.19, stroke_color=GREY_B, stroke_width=2).move_to(c + LEFT * (PILL_W / 2 - 0.36))
        num = Text(str(i + 1), font=ZH, font_size=22, color=GREY_A, weight=BOLD).move_to(ring)
        lab = fit_width(zh(PILL_LABELS[i], FS_LABEL, WHITE), 2.25)
        lab.move_to([ring.get_right()[0] + 0.2 + lab.width / 2, HEAD_Y, 0])
        pills.append(VGroup(box, ring, num))
        labels.append(lab)
    return pills, labels


class Seg8(SegScene):
    SEG = 8

    def check_safe(self, where):
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg8] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def construct(self):
        pills, labels = make_pills()

        def pill_on(i):
            box, ring, num = pills[i]
            return [box.animate.set_stroke(HL, 3), ring.animate.set_stroke(HL, 2.5), num.animate.set_color(HL)]

        def pill_off(i):
            box, ring, num = pills[i]
            return [box.animate.set_stroke(GREY_C, 2), ring.animate.set_stroke(GREY_B, 2),
                    num.animate.set_color(GREY_A), labels[i].animate.set_color(DIM)]

        # ============================================================ s8_01
        self.cue("s8_01")
        title = zh("Limitations", FS_TITLE, HL, weight=BOLD)
        title.move_to([SAFE_LEFT + title.width / 2, HEAD_Y, 0])
        r1, r2 = self.fit("s8_01", 1.0, 1.0)
        self.play(FadeIn(title), run_time=r1)
        self.play(LaggedStart(*[FadeIn(p) for p in pills], lag_ratio=0.3), run_time=r2)
        self.check_safe("s8_01")

        # ============================================================ s8_02  (自製實驗 B)
        self.cue("s8_02")
        IMG, GAP = 2.2, 0.3
        left0 = -(5 * IMG + 4 * GAP) / 2
        cx = [left0 + IMG / 2 + k * (IMG + GAP) for k in range(5)]
        IMG_Y = 0.95
        LAB_Y, PS_Y, NOTE_Y = IMG_Y - IMG / 2 - 0.4, IMG_Y - IMG / 2 - 0.95, IMG_Y - IMG / 2 - 1.55

        def col_of(k, path, top, bottom):
            im = image_mob(path, IMG).move_to([cx[k], IMG_Y, 0])
            bd = SurroundingRectangle(im, buff=0, color=GREY_B, stroke_width=1.5)
            top.move_to([cx[k], LAB_Y, 0])
            bottom.move_to([cx[k], PS_Y, 0])
            return Group(im, bd, top, bottom)

        cols2 = []
        for k, t in enumerate(T_SHOW):
            top = MathTex(rf"T = 2^{{{t}}}", font_size=36, color=WHITE)
            bot = Text(f"PSNR {PSNR[t]:.2f} dB", font=ZH, font_size=FS_SMALL, color=TXT)
            cols2.append(col_of(k, RECON_DIR / f"T{t}_crop.png", top, bot))
        gt_top = zh("Original", 30, WHITE)
        gt_bot = zh("Target (lossless)", FS_SMALL, DIM)
        cols2.append(col_of(4, GT_CROP, gt_top, gt_bot))
        note_a = zh("Small text\nsmeared", FS_LABEL, HL).move_to([cx[0], NOTE_Y, 0])
        note_d = zh("Readable, but\ngrainy speckles", FS_LABEL, HL).move_to([cx[3], NOTE_Y, 0])
        fit_width(note_d, IMG + GAP - 0.1)
        foot2 = zh("Crops = 128x128 px small-text region (seed 0), nearest-neighbor zoom; PSNR = mean of 3 seeds", FS_SMALL, DIM)
        foot2.move_to([0, SAFE_BOTTOM + 0.35, 0])
        tag2 = kind_tag("Our experiment")

        w = self.fit("s8_02", 0.5, 0.8, 1.3, 1.3, 0.8)
        self.play(FadeIn(labels[0]), *pill_on(0), FadeIn(tag2), FadeIn(cols2[4]), FadeIn(cols2[0]),
                  FadeIn(foot2), run_time=w[0])
        self.play(FadeIn(note_a), FadeIn(cols2[1]), run_time=w[1])
        self.play(FadeIn(cols2[2]), run_time=w[2])
        self.play(FadeIn(cols2[3]), FadeIn(note_d), run_time=w[3])
        self.play(Indicate(cols2[3][0], color=HL, scale_factor=1.04), run_time=w[4])
        self.check_safe("s8_02")
        sec2 = Group(*cols2, note_a, note_d, foot2, tag2)

        # ============================================================ s8_03  (論文: grainy)
        self.cue("s8_03")
        CARD_W, CARD_H = 11.6, 4.35
        card = RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.2, stroke_color=BLUE_C,
                                stroke_width=2.5).set_fill("#141a24", 1)
        card.move_to([0, -0.2, 0])
        ptag = paper_tag("Paper").move_to(card.get_corner(UL) + np.array([0.3 + 0.3, -0.35, 0]))
        q1 = Text("\"grainy\" microstructure, most visible", font=ZH, font_size=32, color=WHITE)
        q2 = Text("on the learned signed distance functions", font=ZH, font_size=32, color=WHITE)
        q_en = VGroup(q1, q2).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        q_en.move_to([card.get_left()[0] + 0.5 + q_en.width / 2, card.get_top()[1] - 1.35, 0])
        zh1 = zh_markup("From hash collisions; most visible on SDFs (3D shapes)", 28, HL)
        zh1.move_to([q_en.get_left()[0] + zh1.width / 2, q_en.get_bottom()[1] - 0.45, 0])
        rule_y = zh1.get_bottom()[1] - 0.3
        rule3 = Line([card.get_left()[0] + 0.5, rule_y, 0], [card.get_right()[0] - 0.5, rule_y, 0],
                     color=GREY_C, stroke_width=1.5)
        q3 = Text("“does not disappear with longer training times”", font=ZH, font_size=26, color=TXT)
        zh3 = zh("Does not disappear with longer training", 30, HL)
        row3 = VGroup(zh3, q3).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        row3.move_to([card.get_left()[0] + 0.5 + row3.width / 2, rule_y - 0.25 - row3.height / 2, 0])
        src3_a = Text("§6, p.11", font=ZH, font_size=FS_TAG, color=DIM)
        src3_a.move_to([card.get_right()[0] - 0.4 - src3_a.width / 2, q_en.get_center()[1], 0])
        src3_b = Text("§5.2, p.9", font=ZH, font_size=FS_TAG, color=DIM)
        src3_b.move_to([card.get_right()[0] - 0.4 - src3_b.width / 2, row3.get_center()[1], 0])
        assert q_en.get_right()[0] < src3_a.get_left()[0] - 0.3, "s8_03 quote would overlap its page tag"
        assert zh1.get_right()[0] < card.get_right()[0] - 0.3
        assert row3.get_bottom()[1] > card.get_bottom()[1] + 0.25, "s8_03 card too short"
        src8_3 = source_tag("arXiv:2201.05989 §6, p.11; §5.2, p.9")

        w = self.fit("s8_03", 0.3, 0.9, 1.1, 1.3)
        self.play(FadeOut(sec2), run_time=w[0])
        self.play(FadeIn(card), FadeIn(ptag), FadeIn(q_en), FadeIn(src3_a), FadeIn(src8_3), run_time=w[1])
        self.play(FadeIn(zh1, shift=UP * 0.1), run_time=w[2])
        self.play(FadeIn(rule3), FadeIn(row3), FadeIn(src3_b), run_time=w[3])
        self.check_safe("s8_03")
        sec3 = Group(card, ptag, q_en, zh1, rule3, row3, src3_a, src3_b, src8_3)

        # ============================================================ s8_04  (② MLP 很小)
        self.cue("s8_04")
        mlp = mlp_icon().move_to([-4.6, 0.55, 0])
        mlp_t = Text("MLP", font=ZH, font_size=FS_BODY, color=WHITE, weight=BOLD).next_to(mlp, UP, buff=0.2)
        mlp_s = zh("Small: 2 layers x 64", FS_LABEL, DIM).next_to(mlp, DOWN, buff=0.22)
        sphere = shiny_sphere(1.0).move_to([-0.6, 0.55, 0])
        sph_lab = zh("Complex reflections", FS_LABEL, DIM).next_to(sphere, DOWN, buff=0.22)
        arr4 = Arrow(mlp.get_right() + RIGHT * 0.2, sphere.get_left() + LEFT * 0.2, buff=0, stroke_width=3,
                     color=GREY_A, max_tip_length_to_length_ratio=0.25)
        cross = VGroup(Line([-0.28, 0.28, 0], [0.28, -0.28, 0]), Line([-0.28, -0.28, 0], [0.28, 0.28, 0]))
        cross.set_stroke(RED_C, 8).move_to([1.15, 0.55, 0])
        res4 = VGroup(zh("Loses to two other methods", 30, WHITE, weight=BOLD),
                      zh("The authors attribute this", 28, TXT),
                      zh("to the much smaller MLP", 28, TXT))
        res4.arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        fit_width(res4, SAFE_RIGHT - 1.8 - 0.05)
        res4.move_to([1.8 + res4.width / 2, 1.0, 0])
        det4 = VGroup(zh("One scene only: Materials", FS_SMALL, DIM), zh("Behind mip-NeRF and NSVF", FS_SMALL, DIM))
        det4.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        det4.move_to([1.8 + det4.width / 2, -0.4, 0])
        ptag4 = paper_tag("Paper")
        ptag4.move_to([1.8 + ptag4.width / 2, 1.95, 0])
        tag4 = kind_tag("Illustration")
        src4 = source_tag("arXiv:2201.05989 §5.4, p.10")

        w = self.fit("s8_04", 0.12, 0.2, 0.25, 2.0, 1.6)
        self.play(FadeOut(sec3), *pill_off(0), run_time=w[0])
        self.play(FadeIn(labels[1]), *pill_on(1), FadeIn(mlp), FadeIn(mlp_t), FadeIn(mlp_s), FadeIn(tag4),
                  run_time=w[1])
        self.play(FadeIn(sphere, scale=0.85), FadeIn(sph_lab), GrowArrow(arr4), run_time=w[2])
        self.play(Create(cross), FadeIn(res4, shift=LEFT * 0.15), run_time=w[3])
        self.play(FadeIn(det4), FadeIn(ptag4), FadeIn(src4), run_time=w[4])
        self.check_safe("s8_04")
        sec4 = Group(mlp, mlp_t, mlp_s, sphere, sph_lab, arr4, cross, res4, det4, ptag4, tag4, src4)

        # ============================================================ s8_05  (③ 速度綁硬體)
        self.cue("s8_05")
        AX0 = np.array([-6.0, -2.2, 0])
        AXW, AXH = 6.4, 3.6
        x_axis = Arrow(AX0, AX0 + RIGHT * AXW, buff=0, stroke_width=3, color=DIM, max_tip_length_to_length_ratio=0.04)
        y_axis = Arrow(AX0, AX0 + UP * AXH, buff=0, stroke_width=3, color=DIM, max_tip_length_to_length_ratio=0.05)
        x_lab = zh("Table size T", FS_LABEL, DIM)
        x_lab.move_to([AX0[0] + AXW - x_lab.width / 2, AX0[1] - 0.38, 0])
        y_lab = zh("Training speed", FS_LABEL, DIM)
        y_lab.move_to([SAFE_LEFT + y_lab.width / 2, AX0[1] + AXH + 0.35, 0])
        U_K = 0.52

        def smooth(t):
            t = min(1.0, max(0.0, t))
            return t * t * (3 - 2 * t)

        def curve_pt(u):
            speed = 1 - 0.85 * smooth((u - U_K) / 0.3)
            return AX0 + np.array([u * AXW, 0.6 + 2.0 * speed, 0])

        curve = VMobject(stroke_color=HL, stroke_width=5)
        curve.set_points_smoothly([curve_pt(u) for u in np.linspace(0.03, 0.97, 40)])
        x_k = AX0[0] + U_K * AXW
        knee_line = DashedLine([x_k, AX0[1], 0], [x_k, 0.95, 0], color=WHITE, stroke_width=2.5, dash_length=0.12)
        knee_lab = VGroup(zh_markup("T &gt; 2<sup>19</sup>: clearly slower", FS_LABEL, WHITE),
                          zh("(observed in the paper)", FS_SMALL, DIM)).arrange(DOWN, buff=0.08)
        knee_lab.move_to([x_k + 1.3, 1.45, 0])
        # right panel: cache schematic
        PX = 1.7
        table = Rectangle(width=4.6, height=1.0, stroke_color=BLUE_C, stroke_width=3).set_fill(BLUE_E, 0.55)
        table.move_to([PX + 2.3, 0.95, 0])
        cache = Rectangle(width=2.2, height=1.5, stroke_color=ORANGE, stroke_width=3.5).set_fill(BG, 0)
        cache.move_to([PX + 1.1, 0.95, 0])
        cache_lab = zh("GPU cache", FS_LABEL, ORANGE).next_to(cache, UP, buff=0.12).align_to(cache, LEFT)
        table_lab = zh("Single-level table", FS_LABEL, BLUE_B).next_to(cache, DOWN, buff=0.12).align_to(table, RIGHT)
        over_lab = zh("Does not fit", FS_LABEL, RED_C, weight=BOLD)
        over_lab.next_to(table, UP, buff=0.12).align_to(table, RIGHT)
        why1 = zh("The authors attribute this to:", FS_LABEL, DIM)
        why2 = VGroup(zh("the table no longer fits", 30, WHITE, weight=BOLD),
                      zh("in the GPU cache", 30, WHITE, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        why3 = zh("(paper's GPU: RTX 3090 L2 cache)", FS_SMALL, DIM)
        why = VGroup(why1, why2, why3).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        fit_width(why, SAFE_RIGHT - PX)
        why.move_to([PX + why.width / 2, -1.3, 0])
        ptag5 = paper_tag("Paper").next_to(why, DOWN, buff=0.25).align_to(why, LEFT)
        tag5 = kind_tag("Illustration")
        src5 = source_tag("arXiv:2201.05989 §4, p.6")
        assert cache_lab.get_top()[1] < SAFE_TOP - 1.0

        w = self.fit("s8_05", 0.4, 2.0, 1.4, 1.7, 1.2)
        self.play(FadeOut(sec4), *pill_off(1), run_time=0.3 * w[0])
        self.play(FadeIn(labels[2]), *pill_on(2), Create(x_axis), Create(y_axis), FadeIn(x_lab), FadeIn(y_lab),
                  FadeIn(tag5), run_time=0.7 * w[0] + 0.2)
        self.play(Create(curve), run_time=w[1], rate_func=linear)
        self.play(Create(knee_line), FadeIn(knee_lab), FadeIn(src5), run_time=w[2])
        self.play(FadeIn(table), FadeIn(cache), FadeIn(cache_lab), FadeIn(table_lab), run_time=w[3] * 0.6)
        self.play(FadeIn(over_lab), FadeIn(why), FadeIn(ptag5), run_time=w[3] * 0.4)
        self.check_safe("s8_05")

        # ============================================================ s8_06  (Fig. 2: 8x vs 7.1x)
        self.cue("s8_06")
        quote = Text("“over 8× faster”", font=ZH, font_size=54, color=WHITE, weight=BOLD)
        quote.move_to([0, 3.0, 0])
        q_src = Text("Fig. 2 caption, p.3", font=ZH, font_size=FS_TAG, color=DIM)
        q_src.next_to(quote, RIGHT, buff=0.3).align_to(quote, DOWN)
        q_who = zh("(e) Hash vs. (b) Frequency; (e) is labelled 'ours' in the paper", FS_SMALL, DIM)
        q_who.next_to(quote, DOWN, buff=0.12)
        q_grp = VGroup(quote, q_src)
        q_grp.move_to([0, 3.15, 0])
        q_who.next_to(q_grp, DOWN, buff=0.2)
        ptag6 = paper_tag("Paper").next_to(q_grp, LEFT, buff=0.4)

        CARD6_W, CARD6_H = 5.5, 1.75
        CARD6_Y = 1.25

        def time_card(x, head, sub, tm, col):
            box = RoundedRectangle(width=CARD6_W, height=CARD6_H, corner_radius=0.15, stroke_color=col,
                                   stroke_width=2.5).set_fill("#141a24", 1).move_to([x, CARD6_Y, 0])
            h = head
            s = sub
            big = Text(tm, font=ZH, font_size=54, color=WHITE, weight=BOLD)
            body = VGroup(h, s, big).arrange(DOWN, buff=0.1)
            body.move_to(box)
            return VGroup(box, body)

        card_b = time_card(-3.4, Text("(b) Frequency", font=ZH, font_size=28, color=TXT),
                           zh("Training time (mm:ss)", FS_SMALL, DIM), mmss(TIME_B), BLUE_C)
        card_e = time_card(3.4, Text("(e) Hash table (Instant-NGP)", font=ZH, font_size=28, color=TXT),
                           zh_markup("T = 2<sup>14</sup>, training time (mm:ss)", FS_SMALL, DIM),
                           mmss(TIME_E), HL)
        assert card_b.get_right()[0] < card_e.get_left()[0] - 0.8
        tag6 = kind_tag("Computed")
        src6 = source_tag("arXiv:2201.05989 Fig. 2, p.3")

        def tex_line(m, s, sec):
            return MathTex(rf"{m}{{:}}{s:02d} = {m}\times 60 + {s} = {sec}\ \mathrm{{s}}", font_size=36)

        ln1 = tex_line(*TIME_B, SEC_B)
        ln2 = tex_line(*TIME_E, SEC_E)
        ln3 = MathTex(rf"{SEC_B} \div {SEC_E} \approx", RATIO_S, font_size=50)
        ln3[1].set_color(HL)
        eqs = VGroup(ln1, ln2, ln3).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        eqs.move_to([0, -0.75, 0])
        eqs.shift(UP * 0.0)

        everything5 = Group(*self.mobjects)
        w = self.fit("s8_06", 0.3, 0.7, 1.6, 1.5, 1.2, 1.4, 1.5)
        self.play(FadeOut(everything5), run_time=w[0])
        self.play(FadeIn(quote, shift=UP * 0.1), FadeIn(q_src), FadeIn(q_who), FadeIn(ptag6), run_time=w[1])
        self.play(FadeIn(card_b, shift=RIGHT * 0.2), FadeIn(card_e, shift=LEFT * 0.2), FadeIn(src6),
                  run_time=w[2])
        self.play(Write(ln1), FadeIn(tag6), run_time=w[3])
        self.play(Write(ln2), run_time=w[4])
        self.play(Write(ln3), run_time=w[5])
        self.check_safe("s8_06")

        # ============================================================ s8_07
        self.cue("s8_07")
        word7 = zh("Conclusion stands, but check the raw numbers", 36, WHITE, weight=BOLD)
        word7.move_to([0, -2.25, 0])
        w = self.fit("s8_07", 1.0, 1.0)
        self.play(FadeIn(word7, shift=UP * 0.1), run_time=w[0])
        self.play(Indicate(ln3[1], color=HL, scale_factor=1.3), run_time=w[1])
        self.check_safe("s8_07")

        # ============================================================ s8_08
        self.cue("s8_08")
        c1 = zh("The premise behind \"seconds\":", 38, TXT)
        c2 = zh("Highly optimized GPU code", 50, HL, weight=BOLD)
        head8 = VGroup(c1, c2).arrange(DOWN, buff=0.3)
        head8.move_to([0, 0.95, 0])
        f1 = zh("Paper footnote: about 10x speed-up over naive Python", 28, TXT)
        f2 = Text("“speed-ups on the order of 10× compared to a naive Python implementation”",
                  font=ZH, font_size=22, color=DIM)
        foot8 = VGroup(f1, f2).arrange(DOWN, buff=0.18)
        fit_width(foot8, SAFE_RIGHT - SAFE_LEFT)
        foot8.move_to([0, -1.1, 0])
        src8 = source_tag("arXiv:2201.05989 §4 footnote 1, p.6")
        old7 = Group(*self.mobjects)
        w = self.fit("s8_08", 0.4, 0.8, 1.2, 4.5)
        self.play(FadeOut(old7), run_time=w[0])
        self.play(FadeIn(head8, shift=UP * 0.1), run_time=w[1])
        self.play(FadeIn(foot8), FadeIn(src8), run_time=w[2])
        self.check_safe("s8_08")

        self.finish()
