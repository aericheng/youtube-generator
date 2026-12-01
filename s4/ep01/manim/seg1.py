"""Segment 1: hook -- 36.9 h vs 2.5 min, a tiny MLP, a table that collides on purpose (s1_01 .. s1_07).

    python render.py 1 [--draft]

Every number on screen is computed below (pixel colours, bar heights, speed-up ratio).
Paper numbers (arXiv:2201.05989 §5.1 p.7; §4 p.6; §2 p.3) are the constants in the block
"paper facts"; they match outline.md section 1 "論文依據".
"""
import sys

from PIL import Image

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ inputs
POSTER_PATH = EP_DIR / "exp" / "input" / "poster.png"
RECON_DIR = EP_DIR / "exp" / "A" / "recon"
TRAIN_STEPS = [0, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
TRAIN_FILES = [RECON_DIR / f"hash_T18_step{n}.png" for n in TRAIN_STEPS]
for _p in TRAIN_FILES:
    if not _p.is_file():
        raise FileNotFoundError(_p)

POSTER = Image.open(POSTER_PATH).convert("RGB")
PW, PH = POSTER.size
POSTER_ARR = np.asarray(POSTER)
TRAIN_ARRS = [np.asarray(Image.open(p).convert("RGB").resize((512, 512), Image.LANCZOS)) for p in TRAIN_FILES]

# ------------------------------------------------------------------ paper facts
ACORN_HOURS = 36.9            # arXiv:2201.05989 §5.1, p.7
NGP_MINUTES = 2.5             # arXiv:2201.05989 §5.1, p.7
PSNR_SAME = 38.59             # dB, both methods (§5.1, p.7)
MLP_LAYERS, MLP_WIDTH = 2, 64  # §4 "Architecture", p.6

# ------------------------------------------------------------------ maths (all computed)
ACORN_MIN = ACORN_HOURS * 60
RATIO = ACORN_MIN / NGP_MINUTES
RATIO_TXT = f"{round(RATIO):d}"
ACORN_MIN_TXT = f"{round(ACORN_MIN, 6):g}"

CURSOR_PX = [(100, 430), (630, 615), (900, 870)]      # poster pixels (x right, y down)
CURSOR_RGB = [POSTER.getpixel(p) for p in CURSOR_PX]

COLL_PX = [(200, 250), (880, 880)]                    # two far-apart pixels that collide (示意)
COLL_ROW = 2
T_ROWS, T_COLS = 8, 2

print(f"[seg1] ACORN {ACORN_HOURS} h = {ACORN_MIN:.1f} min ; NGP {NGP_MINUTES} min ; "
      f"ratio = {RATIO!r} -> '~{RATIO_TXT}x'")
for p, c in zip(CURSOR_PX, CURSOR_RGB):
    print(f"[seg1] poster pixel {p} RGB = {c}  hex = #{c[0]:02x}{c[1]:02x}{c[2]:02x}")
print(f"[seg1] training images: {[p.name for p in TRAIN_FILES]}")


def rgb_hex(c):
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def image_mob(arr, height):
    m = ImageMobject(np.ascontiguousarray(arr))
    m.scale_to_fit_height(height)
    return m


def mlp_icon(sizes=(2, 5, 5, 3), w=2.1, h=1.45, color=GREY_A):
    cols = len(sizes)
    layers = []
    pitch = h / (max(sizes) - 1)
    for c, n in enumerate(sizes):
        x = -w / 2 + c * w / (cols - 1)
        ys = (np.arange(n) - (n - 1) / 2) * -pitch
        r = min(0.085, 0.36 * pitch)
        layers.append(VGroup(*[Circle(r, color=color, stroke_width=2).set_fill(BG, 1).move_to([x, y, 0])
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


# ------------------------------------------------------------------ layout
P1_S = 5.0                                             # s1_01/02 poster size
P1_C = np.array([SAFE_LEFT + 0.1 + P1_S / 2, 0.15, 0])


def px_pt(x, y, center=P1_C, size=P1_S):
    left, top = center[0] - size / 2, center[1] + size / 2
    return np.array([left + x / PW * size, top - y / PH * size, 0])


class Seg1(SegScene):
    SEG = 1

    def check_safe(self, where):
        """Print any top-level mobject that leaves the safe area (render-time layout check)."""
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg1] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def construct(self):
        fps = self.fps
        # ============================================================ s1_01
        self.cue("s1_01")
        poster = image_mob(POSTER_ARR, P1_S).move_to(P1_C)
        poster_frame = SurroundingRectangle(poster, buff=0, color=GREY_B, stroke_width=1.5)
        mlp1 = mlp_icon((2, 5, 5, 3), w=2.2, h=1.7).move_to([2.55, P1_C[1], 0])
        mlp1_lab = zh("Neural network", FS_LABEL, DIM).next_to(mlp1, DOWN, buff=0.3)
        title1 = zh("Memorize the image", FS_TITLE, WHITE, weight=BOLD).move_to([3.3, 2.2, 0])
        tag1 = kind_tag("Illustration", "our own test image")
        feed = Arrow(poster.get_right() + RIGHT * 0.1, mlp1.get_left() + LEFT * 0.15, buff=0,
                     stroke_width=4, color=GREY_B, max_tip_length_to_length_ratio=0.08)
        scan = Line(px_pt(0, 0), px_pt(PW, 0), color=HL, stroke_width=4).set_z_index(5)

        r1, r2, r3 = self.fit("s1_01", 1.1, 0.6, 2.4)
        self.play(FadeIn(poster, scale=0.92), Create(poster_frame), FadeIn(tag1),
                  FadeIn(mlp1), FadeIn(mlp1_lab), FadeIn(title1, shift=DOWN * 0.15), run_time=r1)
        self.play(GrowArrow(feed), run_time=r2)
        # "memorise": a scan line sweeps the picture while signals flow through the network
        flash_edges = mlp1[0].copy().set_stroke(HL, 2, opacity=1)
        self.add(scan)
        self.play(scan.animate.move_to(px_pt(PW / 2, PH)),
                  ShowPassingFlash(flash_edges, time_width=0.5),
                  ShowPassingFlash(feed.copy().set_color(HL), time_width=0.6), run_time=r3)
        self.remove(scan)
        self.check_safe("s1_01")

        # ============================================================ s1_02
        self.cue("s1_02")
        pts = [px_pt(*p) for p in CURSOR_PX]
        cursor = VGroup(Circle(0.16, color=WHITE, stroke_width=3),
                        Dot(radius=0.045, color=WHITE)).move_to(pts[0]).set_z_index(6)
        cursor_bg = Circle(0.19, color=BLACK, stroke_width=6).move_to(pts[0]).set_z_index(5)
        cursor_g = VGroup(cursor_bg, cursor)

        CX = 0.3                                      # coordinate readout column
        SW_X = 5.1                                    # output swatch column
        coord_head = zh("Coordinate (x, y)", FS_SMALL, DIM).move_to([CX, 1.2, 0])

        def coord_txt(k):
            x, y = CURSOR_PX[k]
            return Text(f"({x}, {y})", font="Consolas", font_size=30, color=WHITE).move_to([CX, 0.75, 0])

        def rgb_txt(k):
            c = CURSOR_RGB[k]
            return Text(f"({c[0]}, {c[1]}, {c[2]})", font="Consolas", font_size=22,
                        color=TXT).move_to([SW_X, P1_C[1] - 0.95, 0])

        coord = coord_txt(0)
        swatch = Square(1.0, stroke_color=WHITE, stroke_width=2.5).set_fill(rgb_hex(CURSOR_RGB[0]), 1)
        swatch.move_to([SW_X, P1_C[1], 0])
        sw_head = zh("Output (R, G, B)", FS_SMALL, DIM).next_to(swatch, UP, buff=0.2)
        rgb = rgb_txt(0)
        lead = DashedLine(cursor.get_right(), coord.get_left() + LEFT * 0.1, color=HL, stroke_width=2,
                          dash_length=0.08)
        lead.add_updater(lambda m: m.put_start_and_end_on(cursor.get_right(), coord.get_left() + LEFT * 0.1))
        in_arrow = Arrow([CX, 0.45, 0], mlp1.get_left() + LEFT * 0.05, buff=0.05, stroke_width=3,
                         color=HL, max_tip_length_to_length_ratio=0.2)
        out_arrow = Arrow(mlp1.get_right(), swatch.get_left(), buff=0.12, stroke_width=3, color=HL,
                          max_tip_length_to_length_ratio=0.25)

        w = self.fit("s1_02", 0.35, 0.8, 0.6, 0.55, 0.6, 0.55)
        self.play(FadeOut(feed), FadeOut(mlp1_lab), run_time=w[0])
        self.play(FadeIn(cursor_g, scale=2), FadeIn(coord_head), FadeIn(coord), Create(lead),
                  GrowArrow(in_arrow), GrowArrow(out_arrow), FadeIn(swatch), FadeIn(sw_head), FadeIn(rgb),
                  run_time=w[1])
        for k in (1, 2):
            self.play(cursor_g.animate.move_to(pts[k]), run_time=w[2 * k])
            new_c, new_rgb = coord_txt(k), rgb_txt(k)
            self.play(Transform(coord, new_c), Transform(rgb, new_rgb),
                      swatch.animate.set_fill(rgb_hex(CURSOR_RGB[k]), 1),
                      ShowPassingFlash(mlp1[0].copy().set_stroke(HL, 2, opacity=1), time_width=0.6),
                      run_time=w[2 * k + 1])
        lead.clear_updaters()
        self.check_safe("s1_02")

        # ============================================================ s1_03
        self.cue("s1_03")
        intro = Group(poster, poster_frame, tag1, mlp1, title1, cursor_g, coord_head, coord, lead,
                      in_arrow, out_arrow, swatch, sw_head, rgb)
        BASE_Y, BAR_H, BAR_W = -1.1, 3.0, 1.1
        LX, RXc = -3.2, 2.3
        axis = Line([-4.6, BASE_Y, 0], [3.9, BASE_Y, 0], color=DIM, stroke_width=2)
        name_l = Text("ACORN", font=ZH, font_size=FS_TITLE, color=WHITE, weight=BOLD).move_to([LX, 2.85, 0])
        sub_l = zh("(earlier method the paper compares to)", FS_SMALL, DIM).move_to([LX, 2.3, 0])
        hrs = ValueTracker(0)
        bar_l = Rectangle(width=BAR_W, height=0.01, stroke_width=0, fill_color=GREY_C, fill_opacity=0.95)
        bar_l.move_to([LX, BASE_Y + 0.005, 0])

        def upd_bar_l(m):
            h = max(1e-3, BAR_H * hrs.get_value() / ACORN_HOURS)
            m.stretch_to_fit_height(h)
            m.move_to([LX, BASE_Y + h / 2, 0])

        VAL_Y = BASE_Y - 0.62

        def val_text(v, unit, col):
            return zh(f"{v:.1f} {unit}", 44, col, weight=BOLD)

        val_l = val_text(0, "hours", WHITE).move_to([LX, VAL_Y, 0])

        def upd_val_l(m):
            m.become(val_text(hrs.get_value(), "hours", WHITE).move_to([LX, VAL_Y, 0]))

        psnr_l = zh(f"PSNR {PSNR_SAME:.2f} dB", FS_LABEL, TXT).move_to([LX, BASE_Y - 1.22, 0])
        src3 = source_tag("arXiv:2201.05989 §5.1, p.7")

        w = self.fit("s1_03", 0.4, 0.5, 2.6, 0.5)
        self.play(FadeOut(intro), run_time=w[0])
        self.play(Create(axis), FadeIn(name_l), FadeIn(sub_l), FadeIn(val_l), FadeIn(src3), run_time=w[1])
        bar_l.add_updater(upd_bar_l)
        val_l.add_updater(upd_val_l)
        self.add(bar_l)
        self.play(hrs.animate.set_value(ACORN_HOURS), run_time=w[2], rate_func=linear)
        bar_l.clear_updaters()
        val_l.clear_updaters()
        self.play(FadeIn(psnr_l, shift=UP * 0.1), run_time=w[3])
        self.check_safe("s1_03")

        # ============================================================ s1_04
        self.cue("s1_04")
        name_r = Text("Instant-NGP", font=ZH, font_size=FS_TITLE, color=HL, weight=BOLD).move_to([RXc, 2.85, 0])
        mins = ValueTracker(0)
        h_r = BAR_H * NGP_MINUTES / ACORN_MIN                # true proportion (hours -> minutes)
        bar_r = Rectangle(width=BAR_W, height=h_r, stroke_width=0, fill_color=HL, fill_opacity=1)
        bar_r.move_to([RXc, BASE_Y + h_r / 2, 0])
        val_r = val_text(0, "minutes", HL).move_to([RXc, VAL_Y, 0])

        def upd_val_r(m):
            m.become(val_text(mins.get_value(), "minutes", HL).move_to([RXc, VAL_Y, 0]))
        psnr_r = zh(f"PSNR {PSNR_SAME:.2f} dB", FS_LABEL, TXT).move_to([RXc, BASE_Y - 1.22, 0])
        head4 = zh("Training time reported in the paper", FS_LABEL, DIM)
        head4.move_to([SAFE_LEFT + head4.width / 2, SAFE_TOP - head4.height / 2, 0])
        # magnifier on the (practically invisible) right bar + an x100 inset
        ring = Circle(0.25, color=WHITE, stroke_width=3).move_to([RXc, BASE_Y, 0])
        handle = Line(ring.point_at_angle(3 * PI / 4), ring.point_at_angle(3 * PI / 4) + np.array([-0.28, 0.28, 0]),
                      color=WHITE, stroke_width=6)
        ZOOM = 100
        inset_c = np.array([RXc + 2.15, BASE_Y + 1.25, 0])
        inset = Circle(0.85, color=WHITE, stroke_width=2.5).set_fill(BG, 1).move_to(inset_c)
        in_base = Line(inset_c + np.array([-0.6, -0.35, 0]), inset_c + np.array([0.6, -0.35, 0]),
                       color=DIM, stroke_width=2)
        in_bar = Rectangle(width=0.5, height=h_r * ZOOM, stroke_width=0, fill_color=HL, fill_opacity=1)
        in_bar.move_to(inset_c + np.array([0, -0.35 + h_r * ZOOM / 2, 0]))
        in_lab = zh(f"zoom x{ZOOM}", FS_SMALL, WHITE).next_to(inset, UP, buff=0.1)
        link = Line(ring.get_right(), inset.point_at_angle(PI + 0.6), color=WHITE, stroke_width=1.5)
        magnifier = Group(ring, handle, link, inset, in_base, in_bar, in_lab).set_z_index(8)
        ratio = VGroup(zh(f"~{RATIO_TXT}x faster", 56, HL, weight=BOLD),
                       zh(f"{ACORN_MIN_TXT} min ÷ {NGP_MINUTES} min", FS_SMALL, DIM)).arrange(DOWN, buff=0.18)
        ratio.move_to([0.1, 0.75, 0])
        eq = MathTex("=", font_size=48, color=TXT).move_to([(LX + RXc) / 2, BASE_Y - 1.22, 0])

        w = self.fit("s1_04", 0.5, 0.35, 0.5, 0.9, 0.9)
        self.play(FadeIn(name_r), FadeIn(val_r), FadeIn(head4), FadeIn(bar_r), run_time=w[0])
        val_r.add_updater(upd_val_r)
        self.play(mins.animate.set_value(NGP_MINUTES), run_time=w[1], rate_func=rush_into)
        val_r.clear_updaters()
        self.play(FadeIn(psnr_r, shift=UP * 0.1), FadeIn(eq), run_time=w[2])
        self.play(Create(ring), Create(handle), run_time=w[3] * 0.4)
        self.play(Create(link), FadeIn(inset), FadeIn(in_base), GrowFromEdge(in_bar, DOWN), FadeIn(in_lab),
                  run_time=w[3] * 0.6)
        self.play(FadeIn(ratio, scale=1.3), run_time=w[4])
        self.check_safe("s1_04")

        # ============================================================ s1_05
        self.cue("s1_05")
        timers = Group(axis, name_l, sub_l, bar_l, val_l, psnr_l, name_r, bar_r, val_r, psnr_r, eq,
                       head4, magnifier, ratio)
        mlp = mlp_icon((2, 8, 8, 3), w=3.0, h=2.0, color=WHITE).move_to([0, 0.75, 0])
        in_lab5 = VGroup(*[MathTex(s, font_size=30, color=TXT).next_to(n, LEFT, buff=0.15)
                           for s, n in zip(("x", "y"), mlp.layers[0])])
        out_lab5 = VGroup(*[MathTex(s, font_size=30, color=TXT).next_to(n, RIGHT, buff=0.15)
                            for s, n in zip(("R", "G", "B"), mlp.layers[-1])])
        hid_box = SurroundingRectangle(VGroup(mlp.layers[1], mlp.layers[2]), buff=0.15, color=HL,
                                       stroke_width=2, corner_radius=0.1)
        w64 = VGroup(*[zh(str(MLP_WIDTH), FS_LABEL, HL, weight=BOLD)
                       .move_to([mlp.layers[k].get_center()[0], hid_box.get_top()[1] + 0.25, 0])
                       for k in (1, 2)])
        lab5 = zh(f"{MLP_LAYERS} hidden layers × {MLP_WIDTH}", FS_TITLE, WHITE, weight=BOLD).move_to([0, -1.2, 0])
        sub5 = zh("A very small neural network", FS_LABEL, DIM).next_to(lab5, DOWN, buff=0.2)
        src5 = source_tag("arXiv:2201.05989 §4, p.6")

        w = self.fit("s1_05", 0.4, 1.1, 0.9, 0.9, 1.2)
        self.play(FadeOut(timers), FadeOut(src3), run_time=w[0])
        self.play(LaggedStart(*[FadeIn(layer, shift=RIGHT * 0.1) for layer in mlp.layers], lag_ratio=0.2),
                  Create(mlp[0]), FadeIn(src5), FadeIn(lab5), run_time=w[1])
        self.play(Create(hid_box), FadeIn(w64), FadeIn(sub5), run_time=w[2])
        self.play(FadeIn(in_lab5), FadeIn(out_lab5), run_time=w[3])
        self.play(ShowPassingFlash(mlp[0].copy().set_stroke(HL, 2.5, opacity=1), time_width=0.5),
                  run_time=w[4])
        self.check_safe("s1_05")

        # ============================================================ s1_06
        self.cue("s1_06")
        n_img = len(TRAIN_ARRS)
        slot_f = int(self.left("s1_06") * fps * 0.98) // n_img
        slot = slot_f / fps - 1e-4

        ROW_Y = 0.25
        PS6 = 3.4
        P6_C = np.array([SAFE_LEFT + PS6 / 2, ROW_Y, 0])
        poster6 = image_mob(POSTER_ARR, PS6).move_to(P6_C)
        poster6_frame = SurroundingRectangle(poster6, buff=0, color=GREY_B, stroke_width=1.5)
        poster6_note = zh("(table and links\nare illustrative)", FS_SMALL, DIM).next_to(poster6, DOWN, buff=0.15)
        table = hash_table(T_ROWS, T_COLS, cell_w=0.38, cell_h=0.34, color=GREY_B)
        table.move_to([-1.55, ROW_Y, 0])
        mlp_target = [0.3, ROW_Y, 0]
        MLP_SCALE = 0.42
        mlp_w_after = mlp.width * MLP_SCALE
        tab_arrow = Arrow(table.get_right() + RIGHT * 0.08,
                          np.array(mlp_target) + LEFT * (mlp_w_after / 2 + 0.05),
                          buff=0, stroke_width=3, color=GREY_B, max_tip_length_to_length_ratio=0.25)
        head6 = zh("A table before the network", FS_BODY, WHITE, weight=BOLD)
        head6.move_to([SAFE_LEFT + head6.width / 2, SAFE_TOP - head6.height / 2, 0])

        TS = 3.9
        T_C = np.array([SAFE_RIGHT - TS / 2, ROW_Y - 0.1, 0])
        train_imgs = [image_mob(a, TS).move_to(T_C) for a in TRAIN_ARRS]
        train_frame = SurroundingRectangle(train_imgs[0], buff=0, color=ORANGE, stroke_width=2)
        tag6 = kind_tag("Our experiment", "our code, our test image")
        train_head = zh("Network output", FS_SMALL, DIM).next_to(train_frame, UP, buff=0.12)

        def step_label(k):
            t = zh(f"Training step {fmt_int(TRAIN_STEPS[k])}", FS_LABEL, WHITE)
            return t.next_to(train_frame, DOWN, buff=0.18)

        out_arrow6 = Arrow(np.array(mlp_target) + RIGHT * (mlp_w_after / 2 + 0.05),
                           train_frame.get_left() + LEFT * 0.08, buff=0, stroke_width=3, color=GREY_B,
                           max_tip_length_to_length_ratio=0.15)

        # collision (示意): two far-apart pixels -> the same row
        cpts = [px_pt(*p, center=P6_C, size=PS6) for p in COLL_PX]
        ccols = [TEAL_C, ORANGE]
        cdots = [Dot(p, radius=0.07, color=c).set_z_index(7) for p, c in zip(cpts, ccols)]
        cdot_bg = [Dot(p, radius=0.1, color=BLACK).set_z_index(6) for p in cpts]
        clines = [Line(p, table.row_left(COLL_ROW), color=c, stroke_width=4).set_z_index(6)
                  for p, c in zip(cpts, ccols)]
        row_cells = table.row(COLL_ROW)
        qmark = Text("?", font=ZH, font_size=72, color=HL, weight=BOLD)
        qmark.next_to(row_cells, RIGHT, buff=0.2).shift(UP * 0.25)
        note6 = zh("Deliberately left\nunresolved (p.3)", FS_LABEL, HL).next_to(table, DOWN, buff=0.25)
        src6 = source_tag("arXiv:2201.05989 §2, p.3")

        # slot plan: one training image per slot, other animations scheduled on top
        plan = {
            0: [FadeOut(VGroup(in_lab5, out_lab5, w64, hid_box, lab5, sub5)), FadeOut(src5),
                mlp.animate.scale(MLP_SCALE).move_to(mlp_target),
                FadeIn(table, shift=RIGHT * 0.2), FadeIn(head6),
                FadeIn(train_imgs[0]), Create(train_frame), FadeIn(tag6), FadeIn(train_head)],
            1: [FadeIn(poster6), Create(poster6_frame), GrowArrow(tab_arrow), GrowArrow(out_arrow6)],
            2: [Indicate(table[0], color=WHITE, scale_factor=1.05)],
            3: [FadeIn(cdot_bg[0]), FadeIn(cdots[0], scale=2), Create(clines[0])],
            4: [FadeIn(cdot_bg[1]), FadeIn(cdots[1], scale=2), Create(clines[1])],
            5: [row_cells.animate.set_fill(HL, 0.95),
                Flash(row_cells.get_center(), color=HL, flash_radius=0.45, line_length=0.18),
                FadeIn(qmark, scale=2.0)],
            7: [FadeIn(note6, shift=UP * 0.1), FadeIn(poster6_note), FadeIn(src6),
                Indicate(qmark, color=HL, scale_factor=1.3)],
        }
        label = step_label(0)
        self.check_safe("s1_06 before")
        for k in range(n_img):
            anims = list(plan.get(k, []))
            if k == 0:
                anims.append(FadeIn(label))
            else:
                self.remove(train_imgs[k - 1])
                self.add(train_imgs[k])
                self.remove(label)
                label = step_label(k)
                self.add(label)
            if anims:
                self.play(*anims, run_time=slot)
            else:
                self.wait(slot)
            if k == 5:
                self.check_safe("s1_06 mid")
        self.check_safe("s1_06")
        print(f"[seg1] s1_06 slot = {slot_f} frames ({slot_f / fps:.3f} s) x {n_img} images")

        # ============================================================ s1_07
        self.cue("s1_07")
        keep = VGroup(table, qmark)
        rest = Group(*[m for m in self.mobjects if m is not table and m is not qmark])
        title7 = zh("Why does a table that collides still work?", 46, WHITE, weight=BOLD).move_to([0, 2.55, 0])
        w = self.fit("s1_07", 0.4, 0.85, 1.7)
        self.play(FadeOut(rest), run_time=w[0])
        self.play(keep.animate.scale(1.55).move_to([0, -0.4, 0]), FadeIn(title7, shift=DOWN * 0.15),
                  run_time=w[1])
        self.play(Indicate(qmark, color=HL, scale_factor=1.25), run_time=w[2])
        self.check_safe("s1_07")

        self.finish()
