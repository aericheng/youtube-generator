"""Segment 4: too many vertices -> one fixed-size hash table per level (s4_01 .. s4_08).

    python render.py 4 [--draft]

Every number on screen is computed below (hash values, collision pair, N_l, b).
"""
import math
import sys

from common import *  # noqa: F401,F403

# ------------------------------------------------------------------ maths (all computed)
PI1, PI2 = 1, 2654435761          # arXiv:2201.05989 p.4, Sec. 3
MASK32 = (1 << 32) - 1            # 32-bit unsigned arithmetic, as in the CUDA code


def spatial_hash(x: int, y: int, T: int) -> int:
    """Eq. 4 (d = 2): h(x) = (x1*pi1 XOR x2*pi2) mod T, products taken mod 2^32."""
    return (((x * PI1) & MASK32) ^ ((y * PI2) & MASK32)) % T


# illustrative levels: T = 32 slots, F = 2 features per slot.
# T = 32 is the smallest power of two where the large prime matters: pi2 = 0x9E3779B1 has low
# 4 bits 0001, so for T = 8 or 16, y*pi2 mod T == y mod T and the hash degenerates to (x XOR y) mod T.
T_DEMO, F_DEMO = 32, 2
LOW_BITS = T_DEMO.bit_length() - 1   # mod T keeps only the lowest log2(T) bits
LEVEL_N = [1, 4, 8]               # cells per side: coarse, mid, fine
LEVEL_NAME = ["coarse", "mid", "fine"]
N_FINE = LEVEL_N[2]

EX_A = (3, 5)                      # worked example vertex on the fine grid
EX_PROD = EX_A[1] * PI2            # y * pi2 (full integer)
EX_YP = EX_PROD & MASK32           # ... mod 2^32
EX_X = (EX_A[0] * PI1) & MASK32
EX_XOR = EX_X ^ EX_YP
EX_ROW = EX_XOR % T_DEMO
assert EX_ROW == spatial_hash(*EX_A, T_DEMO)


def find_collision(a, n, T):
    """Fine-grid vertex != a with the same row; pick the one farthest from a (clear on screen)."""
    ra = spatial_hash(*a, T)
    cands = [(i, j) for j in range(n + 1) for i in range(n + 1)
             if (i, j) != a and spatial_hash(i, j, T) == ra]
    return max(cands, key=lambda v: ((v[0] - a[0]) ** 2 + (v[1] - a[1]) ** 2, -v[1], v[0]))


EX_B = find_collision(EX_A, N_FINE, T_DEMO)
assert spatial_hash(*EX_B, T_DEMO) == EX_ROW and EX_B != EX_A

# paper configuration (Table 1, p.4), d = 2
L, N_MIN, N_MAX, T_LOG2, D = 16, 16, 512, 14, 2
T_PAPER = 2 ** T_LOG2
B = math.exp((math.log(N_MAX) - math.log(N_MIN)) / (L - 1))          # Eq. 3
_RAW = [N_MIN * B ** l for l in range(L)]
# Eq. 2 is floor(N_min * b^l).  Levels 0, 3, 6, 9, 12, 15 are exact integers in
# real arithmetic (b^3 = 2); in float64 they land a hair above (512.0000000000001
# here) but another evaluation order can land a hair below and floor to 511, so
# nudge by 1e-9 before flooring.  The assert guards the last level.
N_L = [math.floor(v + 1e-9) for v in _RAW]
assert N_L[0] == N_MIN and N_L[-1] == N_MAX
VERTS = [(n + 1) ** D for n in N_L]
DENSE = [v <= T_PAPER for v in VERTS]                                  # 1:1 if (N_l+1)^d <= T
N_DENSE = sum(DENSE)
N_HASH = L - N_DENSE

sys.stdout.reconfigure(encoding="utf-8")
print(f"[seg4] hash example: (x, y) = {EX_A}, y*pi2 = {EX_PROD}, mod 2^32 = {EX_YP}, "
      f"x XOR = {EX_XOR}, mod {T_DEMO} = {EX_ROW}")
print(f"[seg4] without the prime (x XOR y) mod {T_DEMO} = {(EX_A[0] ^ EX_A[1]) % T_DEMO}")
print(f"[seg4] collision pair: {EX_A} and {EX_B} -> slot {EX_ROW}")
print(f"[seg4] fine-grid vertices = {(N_FINE + 1) ** 2} > T = {T_DEMO}; "
      f"slots hit by the 81 vertices = {len({spatial_hash(i, j, T_DEMO) for i in range(N_FINE + 1) for j in range(N_FINE + 1)})}")
print(f"[seg4] b = {B!r}  raw last = {_RAW[-1]!r}  bare floor last = {math.floor(_RAW[-1])}")
print(f"[seg4] N_l = {N_L}")
print(f"[seg4] (N_l+1)^2 = {VERTS}")
print(f"[seg4] T = 2^{T_LOG2} = {T_PAPER}: 1:1 levels = {N_DENSE}, hash levels = {N_HASH}")


def tex_int(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


# ------------------------------------------------------------------ layout constants
BAND_Y = [2.15, 0.2, -1.85]        # coarse / mid / fine band centres
GRID_X, GRID_SIZE = -4.1, 1.5
TABLE_X = 2.2
CELL_W, CELL_H = 0.4, 0.052       # overview tables: 32 thin slots, no index labels
BIG_CELL_W, BIG_CELL_H = 0.28, 0.16   # enlarged fine table (s4_05, s4_06) with slot numbers
BIG_X, BIG_Y = 5.95, 0.2


class Seg4(SegScene):
    SEG = 4

    def check_safe(self, where):
        """Print any top-level mobject that leaves the safe area (render-time layout check)."""
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg4] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def construct(self):
        # ============================================================ s4_01
        self.cue("s4_01")
        grids, glabels, bands = [], [], []
        for k, (n, name, col) in enumerate(zip(LEVEL_N, LEVEL_NAME, LEVEL_COLORS)):
            g = vertex_grid(n, GRID_SIZE, col).move_to([GRID_X, BAND_Y[k], 0])
            lab = VGroup(zh(name, FS_LABEL + 2, col, weight=BOLD),
                         MathTex(f"N={n}", font_size=30, color=col)).arrange(DOWN, buff=0.12)
            lab.next_to(g, LEFT, buff=0.3)
            grids.append(g)
            glabels.append(lab)
        tag = kind_tag("Illustration", f"T = {T_DEMO} slots, {F_DEMO} features each")

        # counter for the finest level: N doubles 8 -> 512, vertices = (N+1)^2
        exp_tr = ValueTracker(3)
        cnt_title = zh("Finest-level vertices", FS_LABEL, DIM)
        cnt_n = MathTex("N=8", font_size=34, color=LEVEL_COLORS[2])
        cnt_val = MathTex(tex_int(81), font_size=60, color=WHITE)
        cnt = VGroup(cnt_title, cnt_n, cnt_val)

        def place_counter():
            cnt_title.move_to([-0.6, BAND_Y[2] + 0.55, 0])
            cnt_n.next_to(cnt_title, DOWN, buff=0.18)
            cnt_val.next_to(cnt_n, DOWN, buff=0.15)

        def upd_counter(m):
            n = 2 ** int(math.floor(exp_tr.get_value() + 1e-9))
            new_n = MathTex(f"N={n}", font_size=34, color=LEVEL_COLORS[2])
            cnt_n.become(new_n)
            cnt_val.become(MathTex(tex_int((n + 1) ** 2), font_size=60, color=WHITE))
            place_counter()

        place_counter()
        r1, r2 = self.fit("s4_01", 1.2, 2.0)
        self.play(LaggedStart(*[AnimationGroup(Create(g[0]), FadeIn(g[1]), FadeIn(l))
                                for g, l in zip(grids, glabels)], lag_ratio=0.3),
                  FadeIn(tag), FadeIn(cnt), run_time=r1)
        cnt.add_updater(upd_counter)
        self.play(exp_tr.animate.set_value(9), run_time=r2, rate_func=linear)
        cnt.clear_updaters()
        self.check_safe("s4_01")

        # ============================================================ s4_02
        self.cue("s4_02")
        tables, braces = [], []
        for k in range(3):
            t = hash_table(T_DEMO, F_DEMO, CELL_W, CELL_H, color=LEVEL_COLORS[k], index_labels=False)
            t.move_to([TABLE_X, BAND_Y[k], 0])
            br = Brace(t[0], RIGHT, buff=0.08, color=DIM)
            br_t = MathTex("T", font_size=36, color=WHITE).next_to(br, RIGHT, buff=0.1)
            tables.append(t)
            braces.append(VGroup(br, br_t))
        r2, r3 = self.fit("s4_02", 1.6, 1.2)
        # AnimationGroup keeps the inner run_time ratios (play(run_time=...) alone would stretch both)
        self.play(AnimationGroup(FadeOut(cnt, run_time=0.3),
                                 LaggedStart(*[FadeIn(t, shift=LEFT * 0.3) for t in tables],
                                             lag_ratio=0.25, run_time=1.0)), run_time=r2)
        self.play(LaggedStart(*[GrowFromCenter(b[0]) for b in braces], lag_ratio=0.2),
                  LaggedStart(*[FadeIn(b[1]) for b in braces], lag_ratio=0.2), run_time=r3)

        # ============================================================ s4_03
        self.cue("s4_03")
        g0, t0 = grids[0], tables[0]
        n0 = LEVEL_N[0]
        dense_lines = VGroup()
        # 1:1 assignment ordered by elevation as seen from the table, so no two lines cross
        anchor = t0.row_left(0) * RIGHT + t0[0].get_center() * UP
        order = sorted(g0.vertices, key=lambda v: -(g0.vertex(*v)[1] - anchor[1])
                       / abs(g0.vertex(*v)[0] - anchor[0]))
        for row, (i, j) in enumerate(order):
            ln = Line(g0.vertex(i, j), t0.row_left(row), color=LEVEL_COLORS[0], stroke_width=2)
            ln.set_opacity(0.8)
            dense_lines.add(ln)
        one2one = MathTex(r"1:1", font_size=44, color=ONE2ONE)
        one2one.next_to(braces[0], RIGHT, buff=0.45)
        r1, r2 = self.fit("s4_03", 2.0, 0.8)
        self.play(LaggedStart(*[Create(l) for l in dense_lines], lag_ratio=0.25), run_time=r1)
        self.play(Write(one2one), run_time=r2)
        self.check_safe("s4_03")

        # ============================================================ s4_04
        self.cue("s4_04")
        g2, t2 = grids[2], tables[2]
        upper = VGroup(grids[0], grids[1], glabels[0], glabels[1], tables[0], tables[1],
                       braces[0], braces[1], dense_lines, one2one)
        machine_box = RoundedRectangle(width=2.4, height=0.95, corner_radius=0.12,
                                       stroke_color=WHITE, stroke_width=SW_MAIN - 1,
                                       fill_color="#1c1c1c", fill_opacity=1)
        machine_box.move_to([-1.0, BAND_Y[2], 0])
        m_title = Text("hash function", font=ZH, font_size=FS_LABEL + 2, color=WHITE)
        m_sub = VGroup(MathTex(r"(x,\,y)\ \to", font_size=26, color=DIM),
                       zh("slot", FS_SMALL, DIM)).arrange(RIGHT, buff=0.12)
        m_text = VGroup(m_title, m_sub).arrange(DOWN, buff=0.08).move_to(machine_box)
        machine = VGroup(machine_box, m_text).set_z_index(5)
        port_in, port_out = machine_box.get_left(), machine_box.get_right()

        bundle_in = VGroup(*[Line(g2.vertex(i, j), port_in, stroke_width=1, color=LEVEL_COLORS[2])
                             .set_opacity(0.45) for (i, j) in g2.vertices])
        bundle_out = VGroup(*[Line(port_out, t2.row_left(r), stroke_width=1.5, color=LEVEL_COLORS[2])
                              .set_opacity(0.7) for r in range(T_DEMO)])
        n_vert = (N_FINE + 1) ** 2
        more = zh_markup(f"{n_vert} vertices  &gt;  T = {T_DEMO} slots", FS_LABEL, WHITE)
        more.move_to([-1.0, BAND_Y[2] + 0.95, 0])
        r1, r2, r3, r4 = self.fit("s4_04", 0.8, 1.0, 1.8, 0.9)
        self.play(upper.animate.set_opacity(0.18), FadeIn(more), run_time=r1)
        self.play(FadeIn(machine, scale=0.9), run_time=r2)
        self.play(LaggedStart(*[Create(l) for l in bundle_in], lag_ratio=0.02), run_time=r3)
        self.play(LaggedStart(*[Create(l) for l in bundle_out], lag_ratio=0.08), run_time=r4)
        self.check_safe("s4_04")

        # ============================================================ s4_05
        self.cue("s4_05")
        LX = SAFE_LEFT
        f_main = MathTex(r"h(x,y)", "=", r"\big(x\,\pi_1", r"\;\oplus\;", r"y\,\pi_2\big)", r"\bmod T",
                         font_size=42)
        f_main.move_to([LX + f_main.width / 2, 2.95, 0])
        f_main[3].set_color(HL)
        f_const = MathTex(r"\pi_1 = 1,\qquad \pi_2 = " + tex_int(PI2), font_size=38)
        f_const.move_to([LX + f_const.width / 2, 2.25, 0])
        f_ex = MathTex(rf"(x,\,y) = ({EX_A[0]},\,{EX_A[1]}),\qquad T = {T_DEMO}", font_size=36, color=WHITE)
        f_ex.move_to([LX + f_ex.width / 2, 1.55, 0])
        f_prod = MathTex(rf"y\,\pi_2 = {EX_A[1]} \times {tex_int(PI2)}", "=", tex_int(EX_PROD), font_size=34)
        f_prod.move_to([LX + f_prod.width / 2, 0.9, 0])
        f_mod = MathTex(r"\equiv", tex_int(EX_YP), r"\pmod{2^{32}}", font_size=34)
        f_mod.next_to(f_prod[1], DOWN, buff=0.35, aligned_edge=LEFT)
        f_mod[1].set_color(HL)

        # binary block (low 8 bits), right column
        NB = 8
        BX0, BW = 2.3, 0.36                       # x of the leftmost bit column, column pitch
        rows_y = [2.4, 1.85, 1.3]
        vals = [EX_X, EX_YP, EX_XOR]

        def bits_row(v, y, col):
            s = format(v & ((1 << NB) - 1), f"0{NB}b")
            g = VGroup(*[Text(c, font="Consolas", font_size=30, color=col) for c in s])
            for k, b in enumerate(g):
                b.move_to([BX0 + k * BW, y, 0])
            dots = MathTex(r"\cdots", font_size=30, color=DIM).next_to(g, LEFT, buff=0.15)
            return g, dots

        bx, bx_d = bits_row(vals[0], rows_y[0], TXT)
        by, by_d = bits_row(vals[1], rows_y[1], HL)
        bz, bz_d = bits_row(vals[2], rows_y[2], WHITE)
        lab_x = MathTex(r"x", font_size=34).next_to(bx_d, LEFT, buff=0.3)
        lab_y = MathTex(r"y\,\pi_2", font_size=34, color=HL).next_to(by_d, LEFT, buff=0.3)
        lab_z = MathTex(r"\oplus", font_size=38, color=HL).next_to(bz_d, LEFT, buff=0.3)
        for lab in (lab_x, lab_z):
            lab.align_to(lab_y, RIGHT)
        rule = Line([BX0 - 0.75, 1.58, 0], [BX0 + (NB - 1) * BW + 0.2, 1.58, 0], color=DIM, stroke_width=2)
        low3 = SurroundingRectangle(VGroup(*bz[NB - LOW_BITS:]), color=HL, buff=0.06, stroke_width=3)
        low3_lab = zh_markup(f"mod {T_DEMO}: only the lowest {LOW_BITS} bits", FS_SMALL, HL).next_to(low3, DOWN, buff=0.1)
        low3_lab.align_to(low3, RIGHT)
        res = MathTex(tex_int(EX_XOR), r"\bmod " + str(T_DEMO), "=", str(EX_ROW), font_size=36)
        res[3].set_color(HL)
        res.move_to([BX0 + (NB - 1) * BW + 0.2 - res.width / 2, -0.2, 0])
        bin_block = VGroup(bx, bx_d, by, by_d, bz, bz_d, lab_x, lab_y, lab_z, rule)

        # vertex A on the fine grid + its path through the machine
        va = g2.vertex(*EX_A)
        ring_a = Circle(radius=0.1, color=WHITE, stroke_width=3).move_to(va).set_z_index(6)
        tag_a = MathTex(rf"({EX_A[0]},{EX_A[1]})", font_size=28, color=WHITE)
        tag_a.move_to([va[0], g2.get_top()[1] + 0.25, 0])
        lead_a = Line(tag_a.get_bottom(), ring_a.get_top(), color=WHITE, stroke_width=1.5)
        # enlarged fine table with slot numbers (the 32 thin slots of the overview, drawn bigger)
        big_t = hash_table(T_DEMO, F_DEMO, BIG_CELL_W, BIG_CELL_H, color=LEVEL_COLORS[2], label_size=11)
        big_t.move_to([BIG_X, BIG_Y, 0])
        bundle_out2 = VGroup(*[Line(port_out, big_t.row_left(r), stroke_width=1.5, color=LEVEL_COLORS[2])
                               .set_opacity(0.2) for r in range(T_DEMO)])
        path_a = VGroup(Line(va, port_in), Line(port_out, big_t.row_left(EX_ROW))).set_stroke(WHITE, 3.5)
        path_a.set_z_index(4)
        src = source_tag("arXiv:2201.05989 Eq. 4, p.4")

        w = self.fit("s4_05", 0.5, 0.9, 0.6, 0.5, 0.5, 0.8, 0.6, 0.7, 1.4, 0.6, 0.9)
        self.play(FadeOut(upper), FadeOut(more), FadeOut(t2), FadeOut(braces[2]), FadeOut(bundle_out),
                  FadeIn(big_t), FadeIn(bundle_out2), bundle_in.animate.set_opacity(0.12), run_time=w[0])
        self.play(Write(f_main), FadeIn(src), run_time=w[1])
        self.play(FadeIn(f_const, shift=UP * 0.15), run_time=w[2])
        self.play(Create(ring_a), FadeIn(tag_a), Create(lead_a), run_time=w[3])
        self.play(FadeIn(f_ex), run_time=w[4])
        self.play(Write(f_prod), run_time=w[5])
        self.play(FadeIn(f_mod, shift=DOWN * 0.1), run_time=w[6])
        self.play(FadeIn(VGroup(bx, bx_d, lab_x)), FadeIn(VGroup(by, by_d, lab_y)),
                  Create(rule), FadeIn(VGroup(lab_z, bz_d)), run_time=w[7])
        cols = []
        for k in range(NB - 1, -1, -1):                 # right to left, one bit at a time
            cols.append(AnimationGroup(Indicate(bx[k], color=HL, scale_factor=1.4),
                                       Indicate(by[k], color=WHITE, scale_factor=1.4),
                                       FadeIn(bz[k], scale=1.4)))
        self.play(LaggedStart(*cols, lag_ratio=0.35), run_time=w[8])
        self.play(Create(low3), FadeIn(low3_lab), run_time=w[9])
        self.play(Write(res), Create(path_a[0]), run_time=w[10] * 0.5)
        self.play(Create(path_a[1]), big_t.row(EX_ROW).animate.set_fill(WHITE, 0.5), run_time=w[10] * 0.5)
        self.check_safe("s4_05")

        # ============================================================ s4_06
        self.cue("s4_06")
        vb = g2.vertex(*EX_B)
        ring_b = Circle(radius=0.1, color=ORANGE, stroke_width=3).move_to(vb).set_z_index(6)
        tag_b = MathTex(rf"({EX_B[0]},{EX_B[1]})", font_size=28, color=ORANGE)
        tag_b.move_to([vb[0], g2.get_bottom()[1] - 0.25, 0])
        lead_b = Line(tag_b.get_top(), ring_b.get_bottom(), color=ORANGE, stroke_width=1.5)
        path_b = VGroup(Line(vb, port_in), Line(port_out, big_t.row_left(EX_ROW))).set_stroke(ORANGE, 3.5)
        path_b.set_z_index(4)
        h_a = MathTex(rf"h({EX_A[0]},\,{EX_A[1]})", "=", str(spatial_hash(*EX_A, T_DEMO)), font_size=40)
        h_b = MathTex(rf"h({EX_B[0]},\,{EX_B[1]})", "=", str(spatial_hash(*EX_B, T_DEMO)), font_size=40,
                      color=ORANGE)
        h_a.move_to([3.4, 2.4, 0])
        h_b.next_to(h_a, DOWN, buff=0.35)
        h_b.shift((h_a[1].get_center()[0] - h_b[1].get_center()[0]) * RIGHT)
        h_a[2].set_color(HL)
        h_b[2].set_color(HL)
        row_cells = big_t.row(EX_ROW)
        row_y = row_cells.get_center()[1]
        coll = VGroup(zh("hash collision", FS_LABEL + 2, HL, weight=BOLD),
                      zh("two vertices, one slot", FS_SMALL, DIM)).arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        coll.move_to([5.25 - coll.width / 2, row_y + 0.7, 0])
        coll_bg = BackgroundRectangle(coll, color=BG, fill_opacity=0.92, buff=0.12)
        coll = VGroup(coll_bg, coll).set_z_index(8)   # opaque backing so the fan lines do not cross the text
        r2, r3, r4 = self.fit("s4_06", 1.2, 1.2, 1.2)
        self.play(FadeOut(VGroup(bin_block, low3, low3_lab, res)), run_time=0.35 * r2)
        self.play(FadeIn(h_a), Create(ring_b), FadeIn(tag_b), Create(lead_b), run_time=0.65 * r2)
        self.play(FadeIn(h_b), Create(path_b[0]), run_time=r3 * 0.5)
        self.play(Create(path_b[1]), run_time=r3 * 0.5)
        self.play(row_cells.animate.set_fill(HL, 0.9),
                  Flash(row_cells.get_right() + RIGHT * 0.05, color=HL, flash_radius=0.3, line_length=0.15),
                  FadeIn(coll, shift=LEFT * 0.2), run_time=r4)
        self.check_safe("s4_06")

        # ============================================================ s4_07
        self.cue("s4_07")
        everything = Group(*self.mobjects)
        X0, PITCH, BARW = -4.75, 0.7, 0.44
        YB, KY = -2.2, 1.0                   # baseline (= 10^2) and units per decade
        ylog = lambda v: YB + (math.log10(v) - 2) * KY

        axis = Line([X0 - 0.55, YB, 0], [X0 - 0.55, ylog(10 ** 5.6), 0], color=DIM, stroke_width=2)
        base = Line([X0 - 0.55, YB, 0], [X0 + 15 * PITCH + 0.45, YB, 0], color=DIM, stroke_width=2)
        ticks = VGroup()
        for e in range(2, 6):
            y = ylog(10 ** e)
            ticks.add(Line([X0 - 0.65, y, 0], [X0 - 0.55, y, 0], color=DIM, stroke_width=2))
            ticks.add(MathTex(f"10^{e}", font_size=26, color=DIM).next_to([X0 - 0.65, y, 0], LEFT, buff=0.08))
        l_labels = VGroup(*[MathTex(str(l), font_size=22, color=DIM).move_to([X0 + l * PITCH, YB - 0.22, 0])
                            for l in range(L)])
        l_axis = MathTex("l", font_size=28, color=DIM).next_to(l_labels[-1], RIGHT, buff=0.25)
        y_title = zh_markup("Vertices per level (N<sub>l</sub> + 1)², log scale", FS_SMALL, DIM)
        y_title.move_to([SAFE_LEFT + y_title.width / 2, ylog(10 ** 5.6) + 0.22, 0])
        title = zh_markup(f"L = {L}, N<sub>min</sub> = {N_MIN}, N<sub>max</sub> = {N_MAX}, "
                          f"T = 2<sup>{T_LOG2}</sup>, d = {D} (Table 1, p.4)", FS_LABEL, TXT)
        tag7 = kind_tag("Computed")
        title.next_to(tag7, RIGHT, buff=0.2)
        head = VGroup(tag7, title)
        head.move_to([0, SAFE_TOP - head.height / 2, 0])
        if head.get_left()[0] < SAFE_LEFT:
            head.shift((SAFE_LEFT - head.get_left()[0]) * RIGHT)

        bars = VGroup()
        for l, v in enumerate(VERTS):
            h = ylog(v) - YB
            bar = Rectangle(width=BARW, height=h, stroke_width=0, fill_color=GREY_C, fill_opacity=0.9)
            bar.move_to([X0 + l * PITCH, YB + h / 2, 0])
            bars.add(bar)
        y_T = ylog(T_PAPER)
        t_line = DashedLine([X0 - 0.55, y_T, 0], [X0 + 15 * PITCH + 0.45, y_T, 0],
                            color=WHITE, stroke_width=2.5, dash_length=0.12)
        t_lab = MathTex(rf"T = 2^{{{T_LOG2}}} = {tex_int(T_PAPER)}", font_size=30, color=WHITE)
        t_lab.next_to([X0 - 0.3, y_T, 0], UR, buff=0.1)
        dense_ids = [l for l in range(L) if DENSE[l]]
        hash_ids = [l for l in range(L) if not DENSE[l]]
        lab_dense = VGroup(MathTex("1:1", font_size=44, color=ONE2ONE),
                           zh(f"{N_DENSE} levels", FS_LABEL, ONE2ONE)).arrange(DOWN, buff=0.12)
        lab_dense.move_to([X0 + (dense_ids[0] + dense_ids[-1]) / 2 * PITCH, 0.95, 0])
        lab_hash = VGroup(Text("hash", font=ZH, font_size=FS_BODY + 4, color=HASHED),
                          zh(f"{N_HASH} levels", FS_LABEL, HASHED)).arrange(RIGHT, buff=0.3)
        lab_hash.move_to([X0 + (hash_ids[0] + hash_ids[-1]) / 2 * PITCH, ylog(VERTS[-1]) + 0.62, 0])

        r = self.fit("s4_07", 0.0, 0.9, 2.6, 0.9, 1.0, 0.8)
        self.play(FadeOut(everything), run_time=0.35 * r[1])
        self.play(FadeIn(head), Create(axis), Create(base), FadeIn(ticks), FadeIn(l_labels),
                  FadeIn(l_axis), FadeIn(y_title), run_time=0.65 * r[1])
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.15), run_time=r[2])
        self.play(Create(t_line), FadeIn(t_lab), run_time=r[3])
        self.play(*[bars[l].animate.set_fill(ONE2ONE if DENSE[l] else HASHED, 0.95) for l in range(L)],
                  run_time=r[4])
        self.play(FadeIn(lab_dense, shift=UP * 0.15), FadeIn(lab_hash, shift=UP * 0.15), run_time=r[5])
        self.check_safe("s4_07")

        # ============================================================ s4_08
        self.cue("s4_08")
        nums = VGroup(*[MathTex(str(n), font_size=24, color=WHITE).next_to(bars[l], UP, buff=0.08)
                        for l, n in enumerate(N_L)])
        eq2 = MathTex(r"N_l := \left\lfloor N_{\min}\cdot b^{\,l} \right\rfloor", font_size=34)
        eq3 = MathTex(r"b := \exp\!\left(\frac{\ln N_{\max}-\ln N_{\min}}{L-1}\right)", r"\approx",
                      f"{B:.2f}", font_size=34)
        eq3[2].set_color(HL)
        eqs = VGroup(eq2, eq3).arrange(RIGHT, buff=0.9)
        eqs.move_to([0, 2.62, 0])
        if eqs.get_left()[0] < SAFE_LEFT:
            eqs.shift((SAFE_LEFT - eqs.get_left()[0]) * RIGHT)
        src8 = source_tag("arXiv:2201.05989 Eq. 2, Eq. 3, p.4")
        r = self.fit("s4_08", 0.6, 2.6, 1.3, 0.5)
        self.play(FadeOut(t_line), FadeOut(t_lab), FadeOut(y_title), run_time=r[0])
        self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.15) for n in nums], lag_ratio=0.3), run_time=r[1])
        self.play(Write(eqs), run_time=r[2])
        self.play(FadeIn(src8), Indicate(eq3[2], color=HL), run_time=r[3])
        self.check_safe("s4_08")

        self.finish()
