"""Segment 6: the whole pipeline as formulas (s6_01 .. s6_07).

    python render.py 6 [--draft]

Every formula follows arXiv:2201.05989 (Eq. 2, 3, 4 and the definitions in Sec. 3, p.4;
Table 1, p.4; Sec. 4, p.6).  Chinese text is never put inside MathTex.
"""
import math
import sys

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ constants (paper)
PI1, PI2, PI3 = 1, 2654435761, 805459861          # Eq. 4 text, p.4
L_, F_ = 16, 2                                    # Table 1
assert L_ * F_ == 32
print(f"[seg6] L x F = {L_} x {F_} = {L_ * F_};  pi = {PI1}, {fmt_int(PI2)}, {fmt_int(PI3)}")


def tex_int(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


# ------------------------------------------------------------------ layout
PIPE_Y = -1.95
BOX_W, BOX_H, BOX_GAP = 2.25, 0.9, 0.3
LIT_STROKE, LIT_FILL = TEAL_C, TEAL_E
DARK_FILL, DARK_STROKE, DARK_TXT = "#1c1c1c", GREY_D, GREY_C
PIPE_NAMES = ["Resolution", "Find vertices", "Hash lookup", "Interpolate", "Concat → MLP"]


def lines_left(strs, size, color, x, y, dy=0.42):
    """Left-aligned stack of text lines starting at (x, y)."""
    out = VGroup()
    for i, s in enumerate(strs):
        t = zh_markup(s, size, color)
        t.move_to([x + t.width / 2, y - i * dy, 0])
        out.add(t)
    return out


def build_pipeline():
    boxes, labels, arrows = [], [], []
    total = 5 * BOX_W + 4 * BOX_GAP
    x0 = -total / 2 + BOX_W / 2
    for k, name in enumerate(PIPE_NAMES):
        b = RoundedRectangle(width=BOX_W, height=BOX_H, corner_radius=0.12,
                             stroke_color=DARK_STROKE, stroke_width=SW_MAIN - 1,
                             fill_color=DARK_FILL, fill_opacity=1)
        b.move_to([x0 + k * (BOX_W + BOX_GAP), PIPE_Y, 0])
        t = zh(name, 20, DARK_TXT, weight=BOLD)
        t.move_to(b)
        boxes.append(b)
        labels.append(t)
    for k in range(4):
        a = Arrow(boxes[k].get_right(), boxes[k + 1].get_left(), buff=0.03, color=GREY_B,
                  stroke_width=3, max_tip_length_to_length_ratio=0.9, tip_length=0.14)
        arrows.append(a)
    g = VGroup(*boxes, *labels, *arrows)
    return g, boxes, labels, arrows


def make_cell(cx, cy, size, frac=(0.36, 0.62)):
    """Unit cell with 4 corner dots and the query point.  corners: BL, BR, TL, TR."""
    sq = Square(side_length=size, stroke_color=LEVEL_COLORS[1], stroke_width=SW_GRID).move_to([cx, cy, 0])
    bl = sq.get_corner(DL)
    corners = [sq.get_corner(c) for c in (DL, DR, UL, UR)]
    dots = VGroup(*[Dot(p, radius=0.09, color=GREY_B) for p in corners])
    pt_pos = bl + np.array([frac[0] * size, frac[1] * size, 0])
    pt = Dot(pt_pos, radius=0.09, color=WHITE).set_z_index(5)
    return sq, dots, pt, corners, pt_pos


class Seg6(SegScene):
    SEG = 6

    # ---- pipeline helpers
    def lit(self, k):
        return AnimationGroup(
            self.boxes[k].animate.set_stroke(LIT_STROKE, SW_MAIN).set_fill(LIT_FILL, 1),
            self.labels[k].animate.set_color(WHITE))

    def construct(self):
        pipe, self.boxes, self.labels, arrows = build_pipeline()

        # ============================================================ s6_01
        self.cue("s6_01")
        r1, = self.fit("s6_01", 1.0)
        self.play(LaggedStart(*[FadeIn(VGroup(b, t), shift=UP * 0.12)
                                for b, t in zip(self.boxes, self.labels)], lag_ratio=0.25),
                  LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.25), run_time=r1)

        # ============================================================ s6_02  Eq. 2, 3
        self.cue("s6_02")
        eq2 = MathTex(r"N_l", r":=", r"\left\lfloor N_{\min}\cdot b^{\,l} \right\rfloor",
                      font_size=46)
        eq2_n = MathTex(r"(2)", font_size=30, color=DIM)
        eq3 = MathTex(r"b", r":=", r"\exp\!\left(\frac{\ln N_{\max}-\ln N_{\min}}{L-1}\right)",
                      font_size=46)
        eq3_n = MathTex(r"(3)", font_size=30, color=DIM)
        eq2.move_to([-0.3, 2.65, 0])
        eq3.move_to([-0.3, 1.2, 0])
        eq2_n.move_to([5.9, eq2.get_center()[1], 0])
        eq3_n.move_to([5.9, eq3.get_center()[1], 0])
        note2 = VGroup(
            zh_markup("N<sub>min</sub>: coarsest resolution     N<sub>max</sub>: finest resolution",
                      FS_LABEL, DIM),
            zh_markup("L: number of levels     b: fixed growth factor per level",
                      FS_LABEL, DIM)).arrange(DOWN, buff=0.2).move_to([0, -0.25, 0])
        src2 = source_tag("arXiv:2201.05989 Eq. 2–3, p.4")
        g2 = VGroup(eq2, eq2_n, eq3, eq3_n, note2, src2)
        w = self.fit("s6_02", 1.3, 2.0, 0.9)
        self.play(self.lit(0), Write(eq2), FadeIn(eq2_n), FadeIn(src2), run_time=w[0])
        self.play(Write(eq3), FadeIn(eq3_n), run_time=w[1])
        self.play(FadeIn(note2, shift=UP * 0.1), run_time=w[2])

        # ============================================================ s6_03  floor / ceil
        self.cue("s6_03")
        CELL_S, CX, CY = 2.5, 3.5, 1.3
        sq, dots, pt, corners, pt_pos = make_cell(CX, CY, CELL_S)
        pt_lab = MathTex(r"\mathbf{x}_l", font_size=34, color=WHITE).next_to(pt, UR, buff=0.08)
        f_floor = MathTex(r"\lfloor \mathbf{x}_l \rfloor", r":=", r"\lfloor \mathbf{x}\cdot N_l \rfloor",
                          font_size=46)
        f_ceil = MathTex(r"\lceil \mathbf{x}_l \rceil", r":=", r"\lceil \mathbf{x}\cdot N_l \rceil",
                         font_size=46)
        f_floor.move_to([-2.9, 2.5, 0])
        f_ceil.move_to([-2.9, 1.4, 0])
        f_ceil.shift((f_floor[1].get_center()[0] - f_ceil[1].get_center()[0]) * RIGHT)
        f_x = VGroup(MathTex(r"\mathbf{x}\in\mathbb{R}^d", font_size=36),
                     zh("input coordinate (d dims)", FS_LABEL, DIM)).arrange(RIGHT, buff=0.3)
        f_x.move_to([-2.9, 0.3, 0])
        lab_floor = MathTex(r"\lfloor \mathbf{x}_l \rfloor", font_size=32, color=HL).next_to(corners[0], DL, buff=0.1)
        lab_ceil = MathTex(r"\lceil \mathbf{x}_l \rceil", font_size=32, color=HL).next_to(corners[3], UR, buff=0.1)
        src3 = source_tag("arXiv:2201.05989 Sec. 3, p.4")
        g3 = VGroup(sq, dots, pt, pt_lab, f_floor, f_ceil, f_x, lab_floor, lab_ceil, src3)
        w = self.fit("s6_03", 0.4, 1.4, 1.3, 1.2, 0.8)
        self.play(FadeOut(g2), run_time=w[0])
        self.play(self.lit(1), Write(f_floor), Create(sq), FadeIn(dots), FadeIn(pt), FadeIn(pt_lab),
                  FadeIn(src3), run_time=w[1])
        self.play(Write(f_ceil), dots[0].animate.set_color(HL).scale(1.4),
                  FadeIn(lab_floor), run_time=w[2])
        self.play(dots[3].animate.set_color(HL).scale(1.4), FadeIn(lab_ceil),
                  FadeIn(f_x, shift=UP * 0.1), run_time=w[3])
        self.play(dots[1].animate.set_color(HL).scale(1.4), dots[2].animate.set_color(HL).scale(1.4),
                  run_time=w[4])

        # ============================================================ s6_04  Eq. 4
        self.cue("s6_04")
        eq4 = MathTex(r"h(\mathbf{x})", r"=", r"\Big(", r"\bigoplus_{i=1}^{d}", r"x_i\,\pi_i", r"\Big)",
                      r"\bmod T", font_size=46)
        eq4[3].set_color(HL)
        eq4_n = MathTex(r"(4)", font_size=30, color=DIM)
        eq4.move_to([-2.2, 2.65, 0])
        eq4_n.move_to([eq4.get_right()[0] + 0.5, eq4.get_center()[1], 0])
        pis = MathTex(r"\pi_1 = " + str(PI1), r",\quad", r"\pi_2 = " + tex_int(PI2), r",\quad",
                      r"\pi_3 = " + tex_int(PI3), font_size=38)
        pis.move_to([-2.2, 1.55, 0])
        xor_note = VGroup(MathTex(r"\oplus", font_size=38, color=HL), zh("= bitwise XOR", FS_LABEL, DIM),
                          MathTex(r"\bmod T", font_size=34), zh("= table slot index", FS_LABEL, DIM)
                          ).arrange(RIGHT, buff=0.3)
        xor_note.move_to([-2.2, 0.55, 0])
        tab = hash_table(8, F_, 0.46, 0.27, color=LEVEL_COLORS[2], label_size=14)
        tab.move_to([4.9, 0.8, 0])
        tab_T = MathTex("T", font_size=34, color=WHITE).next_to(tab, DOWN, buff=0.1)
        tab_lab = VGroup(zh("feature vector", FS_SMALL, DIM),
                         zh("(F = 2 numbers per slot)", FS_SMALL, DIM)
                         ).arrange(DOWN, buff=0.08).next_to(tab, UP, buff=0.12)
        hit_row = 3
        arr4 = Arrow([eq4_n.get_right()[0] + 0.15, eq4.get_center()[1] - 0.05, 0],
                     tab.row_left(hit_row) + LEFT * 0.05, color=HL, stroke_width=3, buff=0.05,
                     path_arc=-0.6, tip_length=0.18)
        src4 = source_tag("arXiv:2201.05989 Eq. 4, p.4")
        g4 = VGroup(eq4, eq4_n, pis, xor_note, tab, tab_T, tab_lab, arr4, src4)
        w = self.fit("s6_04", 0.4, 1.5, 1.2, 0.8, 1.1)
        self.play(FadeOut(g3), run_time=w[0])
        self.play(self.lit(2), Write(eq4), FadeIn(eq4_n), FadeIn(src4), run_time=w[1])
        self.play(FadeIn(pis, shift=UP * 0.12), run_time=w[2])
        self.play(FadeIn(xor_note), run_time=w[3])
        self.play(FadeIn(tab), FadeIn(tab_T), FadeIn(tab_lab), GrowArrow(arr4),
                  tab.row(hit_row).animate.set_fill(HL, 0.7), run_time=w[4])

        # ============================================================ s6_05  interpolation weight
        self.cue("s6_05")
        sq5, dots5, pt5, corners5, pt_pos5 = make_cell(CX, CY, CELL_S)
        bl5 = corners5[0]
        w_arrow = Arrow(bl5, pt_pos5, buff=0.06, color=HL, stroke_width=4, tip_length=0.2).set_z_index(4)
        w_lab = MathTex(r"\mathbf{w}_l", font_size=36, color=HL)
        w_lab.next_to(w_arrow.get_center(), LEFT, buff=0.12)
        pt_lab5 = MathTex(r"\mathbf{x}_l", font_size=34, color=WHITE).next_to(pt5, UR, buff=0.08)
        fl_lab5 = MathTex(r"\lfloor \mathbf{x}_l \rfloor", font_size=32, color=GREY_B).next_to(bl5, DL, buff=0.1)
        f_w = MathTex(r"\mathbf{w}_l", r":=", r"\mathbf{x}_l", r"-", r"\lfloor \mathbf{x}_l \rfloor",
                      font_size=50)
        f_w[0].set_color(HL)
        f_w.move_to([-6.0 + f_w.width / 2, 2.2, 0])
        f_w_note = lines_left(["fractional part = the point's", "relative position in the cell"],
                              FS_LABEL, DIM, -6.0, 1.3, dy=0.4)
        interp = lines_left(["Interpolate the corner features", "with weight w (d-linear; d = 2 here)"],
                            FS_LABEL, TXT, -6.0, 0.35, dy=0.4)
        src5 = source_tag("arXiv:2201.05989 Sec. 3, p.4")
        g5 = VGroup(sq5, dots5, pt5, w_arrow, w_lab, pt_lab5, fl_lab5, f_w, f_w_note, interp, src5)
        w = self.fit("s6_05", 0.4, 1.4, 1.0, 0.9)
        self.play(FadeOut(g4), run_time=w[0])
        self.play(self.lit(3), Write(f_w), Create(sq5), FadeIn(dots5), FadeIn(pt5), FadeIn(pt_lab5),
                  FadeIn(fl_lab5), FadeIn(src5), run_time=w[1])
        self.play(GrowArrow(w_arrow), FadeIn(w_lab), FadeIn(f_w_note, shift=UP * 0.1), run_time=w[2])
        self.play(FadeIn(interp, shift=UP * 0.1), run_time=w[3])

        # ============================================================ s6_06  concat -> MLP
        self.cue("s6_06")
        CW, CH, SGAP = 0.2, 0.4, 0.08
        BAR_CX = -2.5
        strips = []
        for l in range(L_):
            col = interpolate_color(ManimColor(LEVEL_COLORS[0]), ManimColor(LEVEL_COLORS[2]), l / (L_ - 1))
            cells = VGroup(*[Rectangle(width=CW, height=CH, stroke_color=BG, stroke_width=1.5,
                                       fill_color=col, fill_opacity=0.9) for _ in range(F_)]).arrange(RIGHT, buff=0)
            strips.append(cells)
        gap_total = L_ * F_ * CW + (L_ - 1) * SGAP
        gapped = VGroup(*strips).arrange(RIGHT, buff=SGAP).move_to([BAR_CX, 2.55, 0])
        assert gapped.width == gapped.width and abs(gapped.width - gap_total) < 1e-3
        contig_pos = [[BAR_CX - L_ * F_ * CW / 2 + (l + 0.5) * F_ * CW, 1.7, 0] for l in range(L_)]
        eq_sum = MathTex(r"L \times F", r"=", r"16 \times 2", r"=", r"32", font_size=44)
        eq_sum[4].set_color(HL)
        eq_sum.move_to([BAR_CX, 0.65, 0])
        cap = zh("16 strips of 2, joined into 1 strip of 32", FS_LABEL, DIM).move_to([BAR_CX, 0.0, 0])
        # MLP icon: 32 inputs -> 64 -> 64 -> out
        MX = [2.7, 3.7, 4.7, 5.7]
        counts = [6, 5, 5, 3]
        nodes = []
        for x, n in zip(MX, counts):
            col = VGroup(*[Circle(radius=0.12, stroke_color=GREY_B, stroke_width=2, fill_color=BG, fill_opacity=1)
                           .move_to([x, 2.0 + (k - (n - 1) / 2) * 0.36, 0]) for k in range(n)])
            nodes.append(col)
        mlp_lines = VGroup()
        for a, b in zip(nodes[:-1], nodes[1:]):
            for u in a:
                for v in b:
                    mlp_lines.add(Line(u.get_center(), v.get_center(), stroke_width=0.8, color=GREY_D)
                                  .set_opacity(0.8))
        mlp = VGroup(mlp_lines, *nodes)
        for n in nodes:
            n.set_z_index(2)
        d_in = MathTex("32", font_size=28, color=DIM).next_to(nodes[0], UP, buff=0.18)
        d_h1 = MathTex("64", font_size=28, color=DIM).next_to(nodes[1], UP, buff=0.18)
        d_h2 = MathTex("64", font_size=28, color=DIM).next_to(nodes[2], UP, buff=0.18)
        mlp_name = MathTex(r"m(\mathbf{y};\Phi)", font_size=34, color=WHITE).next_to(nodes[3], UP, buff=0.5)
        mlp_note = zh_markup("2 hidden layers × 64, ReLU (§4, p.6)", FS_LABEL, TXT).move_to([4.2, 0.4, 0])
        if mlp_note.get_right()[0] > SAFE_RIGHT:
            mlp_note.shift((SAFE_RIGHT - mlp_note.get_right()[0]) * RIGHT)
        arrow6 = Arrow([BAR_CX + L_ * F_ * CW / 2 + 0.15, 1.7, 0], [MX[0] - 0.4, 1.7, 0], buff=0.0,
                       color=GREY_B, stroke_width=3, tip_length=0.18)
        g6 = VGroup(gapped, eq_sum, cap, mlp, d_in, d_h1, d_h2, mlp_name, mlp_note, arrow6)
        w = self.fit("s6_06", 0.4, 1.3, 1.2, 1.2, 1.1, 1.0)
        self.play(FadeOut(g5), run_time=w[0])
        self.play(self.lit(4), LaggedStart(*[FadeIn(s, shift=DOWN * 0.15) for s in strips], lag_ratio=0.08),
                  run_time=w[1])
        self.play(*[strips[l].animate.move_to(contig_pos[l]) for l in range(L_)], run_time=w[2])
        self.play(Write(eq_sum), FadeIn(cap, shift=UP * 0.1), run_time=w[3])
        self.play(GrowArrow(arrow6), FadeIn(mlp), FadeIn(VGroup(d_in, d_h1, d_h2, mlp_name)), run_time=w[4])
        self.play(FadeIn(mlp_note, shift=UP * 0.1), run_time=w[5])

        # ============================================================ s6_07  Table 1
        self.cue("s6_07")
        rows = [
            ("Number of levels", r"L", r"16", False),
            ("Max. entries per level (hash table size)", r"T", r"2^{14}\text{ to }2^{24}", True),
            ("Number of feature dimensions per entry", r"F", r"2", False),
            ("Coarsest resolution", r"N_{\min}", r"16", False),
            ("Finest resolution", r"N_{\max}", r"512\text{ to }524288", True),
        ]
        header = [zh("Parameter (Table 1)", FS_SMALL, DIM),
                  zh("Symbol", FS_SMALL, DIM), zh("Value", FS_SMALL, DIM)]
        cols = [[zh(r[0], 22, TXT) for r in rows],
                [MathTex(r[1], font_size=34) for r in rows],
                [MathTex(r[2], font_size=34) for r in rows]]
        NC = 3
        widths = [max(m.width for m in [header[c]] + cols[c]) for c in range(NC)]
        GAP = 0.6
        total_w = sum(widths) + (NC - 1) * GAP
        assert total_w <= SAFE_RIGHT - SAFE_LEFT, total_w
        xs, x = [], -total_w / 2
        for c in range(NC):
            xs.append(x)
            x += widths[c] + GAP
        ROW_Y0, ROW_DY = 2.5, 0.58
        table = VGroup()
        for c in range(NC):
            header[c].move_to([xs[c] + header[c].width / 2, ROW_Y0, 0])
            table.add(header[c])
        row_groups = []
        for i in range(len(rows)):
            y = ROW_Y0 - (i + 1) * ROW_DY
            rg = VGroup()
            for c in range(NC):
                m = cols[c][i]
                m.move_to([xs[c] + m.width / 2, y, 0])
                rg.add(m)
            row_groups.append(rg)
            table.add(rg)
        rule_x0, rule_x1 = -total_w / 2 - 0.15, total_w / 2 + 0.15
        rules = VGroup(*[Line([rule_x0, ROW_Y0 - ROW_DY * (k + 0.5), 0], [rule_x1, ROW_Y0 - ROW_DY * (k + 0.5), 0],
                              color=GREY_D, stroke_width=1.2) for k in range(len(rows) + 1)])
        hl_bg = VGroup(*[Rectangle(width=rule_x1 - rule_x0, height=ROW_DY, stroke_width=0, fill_color=HL,
                                   fill_opacity=0.14).move_to([0, ROW_Y0 - (i + 1) * ROW_DY, 0])
                         for i, r in enumerate(rows) if r[3]])
        hl_rows = [row_groups[i] for i, r in enumerate(rows) if r[3]]
        foot1 = VGroup(zh("Adam: ", FS_LABEL, DIM),
                       MathTex(r"\beta_1 = 0.9,\ \beta_2 = 0.99,\ \epsilon = 10^{-15}", font_size=30, color=DIM),
                       zh("    hash table init: ", FS_LABEL, DIM),
                       MathTex(r"\mathcal{U}(-10^{-4},\,10^{-4})", font_size=30, color=DIM),
                       zh(" (§4, p.6)", FS_LABEL, DIM)).arrange(RIGHT, buff=0.16)
        foot1.move_to([0, -1.15, 0])
        assert foot1.width <= SAFE_RIGHT - SAFE_LEFT, foot1.width
        src7 = source_tag("Redrawn from arXiv:2201.05989 Table 1, p.4")
        print(f"[seg6] table width {total_w:.2f}, footnote width {foot1.width:.2f}, "
              f"mlp_note right {mlp_note.get_right()[0]:.2f}")
        # pipeline shrinks to the top, step 6 content leaves
        pipe_small = pipe.copy().scale(0.6).move_to([0, 3.35, 0])
        w = self.fit("s6_07", 0.3, 0.8, 2.4, 1.2, 0.5)
        self.play(FadeOut(g6), Transform(pipe, pipe_small), run_time=w[0])
        # whole table (header, rows, rules) fades in together: no element appears ahead of the rest
        self.play(FadeIn(VGroup(table, rules)), FadeIn(src7), run_time=w[1], rate_func=linear)
        self.play(FadeIn(hl_bg), *[rg.animate.set_color(HL) for rg in hl_rows], run_time=w[2])
        self.play(FadeIn(foot1, shift=UP * 0.1), run_time=w[3])

        self.finish()
