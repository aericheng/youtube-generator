"""Segment 3: recap of NeRF's two-pass sampling and mip-NeRF's cone + Gaussian, then "our field is a hash grid" (s03_01 .. s03_06).

    python render.py 3 [--draft]

No experiment data on screen.  Sources: facts.md section 2 (Eq. 1, 3-6; p.3), section 1.3 (the "wasteful" quote, p.2),
section 6.1 line 230 (NeRF MLP: 8 layers, 1024 hidden units, p.6), section 9.3 (the paper never mentions hash encoding),
section 13 item 1 (L is not given).

One ray carries the whole segment:
  s03_01  ray + 6 intervals with weights w_i (yellow) and the split w_i = T_i * alpha_i      [Illustration]
  s03_02  that row becomes "coarse"; a second row below is "fine" (samples resampled by w)   [Illustration, "after Eq. 5-6, p.3"]
  s03_03  coarse row greyed + crossed, paper quote                                            [Paper p.2 inline]
  s03_04  the fine row moves up, becomes a cone; one slice -> Gaussian blob (mu, Sigma)        [Illustration]
  s03_05  Eq. 1 (Paper) + decay curves from Eq. 1 (Computed); the blob stays at the left
  s03_06  two-column card: paper's field vs our field                                          [Illustration]

The weight-bar heights and the sample positions are illustrative values, not data and not redrawn from a paper figure.
The transmittance is written T_3 (as in episode 2; the paper's interval T_i never appears on screen in this episode).
No run time is a bare constant of this file: every run time comes from fit / left / span (shares of the time left in a
sentence); the few fixed-looking caps are min(cap, share of the sentence).  Layout checks (gap / dwell / xfade) come
from common.py; every on-screen text is registered with dwell_on / dwell_off and dwell_report runs at the very end.
"""
import sys

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ layout (units; frame 14.22 x 8, safe x +-6.4, y -3.04 .. 3.6)
CY = 0.3                          # y of the coarse ray (and of the cone ray from s03_04 on)
FY = -1.6                         # y of the fine ray
CAM_X = -5.55
RX0, RX1 = -4.6, 5.4              # the six intervals span RX0 .. RX1
N_INT = 6
XS = np.linspace(RX0, RX1, N_INT + 1)
WGT = [0.06, 0.12, 0.45, 0.25, 0.09, 0.03]      # illustrative weights of the six intervals (sum 1; not data)
BAR_SC = 2.6                                     # bar height per unit of weight
SEL = 2                                          # the interval that is split into Tr and alpha (w_3)
N_FINE = 12
SRC_A = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · p.1–3"
SRC_B = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · p.1–3, p.6"
SIGMAS = [0.001, 0.01, 0.1]       # facts: script.json s03_05 src / visual (the sigma values of the decay curves)
L_MAX = 10                        # x axis l = 0 .. 10 (script.json s03_05 visual)


# ------------------------------------------------------------------ small scene helpers (shape builders only)
def inside(where, named, frame, m=MIN_GAP):
    """Margin of each item to the inner edge of ``frame`` (bounding boxes)."""
    for n, mob in named:
        d = min(mob.get_left()[0] - frame.get_left()[0], frame.get_right()[0] - mob.get_right()[0],
                mob.get_bottom()[1] - frame.get_bottom()[1], frame.get_top()[1] - mob.get_top()[1])
        if d < m - 1e-6:
            print(f"OVERLAP gap: {where}: {n} within {d:.3f} of frame < {m:.2f}")
        else:
            print(f"[layout] margin ok {where}: {n} {d:.3f}")


def gaussian_blob(rx=1.0, ry=0.55, angle=0.35):
    outer = Ellipse(width=2 * rx, height=2 * ry, stroke_color=TXT, stroke_width=3, fill_color=TXT, fill_opacity=0.12)
    inner = Ellipse(width=rx, height=ry, stroke_color=TXT, stroke_width=2, fill_color=TXT, fill_opacity=0.18)
    c = Dot(radius=0.06, color=WHITE)
    g = VGroup(outer, inner, c)
    g.rotate(angle)
    return g


def fine_positions():
    """Inverse-CDF resampling of the coarse histogram (Eq. 6 idea): N_FINE evenly spaced quantiles of the weights."""
    cdf = np.concatenate([[0.0], np.cumsum(WGT)]) / sum(WGT)
    out = []
    for k in range(N_FINE):
        q = (k + 0.5) / N_FINE
        i = int(np.searchsorted(cdf, q, side="right") - 1)
        i = min(max(i, 0), N_INT - 1)
        f = (q - cdf[i]) / (cdf[i + 1] - cdf[i])
        out.append(float(XS[i] + f * (XS[i + 1] - XS[i])))
    return out


def decay(l, sigma):
    """Eq. 1 factor exp(-2^(2 l - 1) sigma^2) (1-D slice of exp(-2^(2l-1) diag(Sigma)), sigma^2 = variance; facts 2, line 79)."""
    return float(np.exp(-(2.0 ** (2 * l - 1)) * sigma ** 2))


# ------------------------------------------------------------------ the scene
def underline_of(mob, color=WHITE, sw=5, buff=0.06):
    """White emphasis line under ``mob`` (S7 r3: stroke 5 = about 3 px at 480p)."""
    return Line(mob.get_corner(DL) + DOWN * buff, mob.get_corner(DR) + DOWN * buff, color=color, stroke_width=sw)


def word_glyphs(line_mob, line_str, word):
    """Glyph sub-group of ``word`` inside a Text (one submobject per non-space character)."""
    k = line_str.index(word)
    a = len(line_str[:k].replace(" ", ""))
    return line_mob[a:a + len(word.replace(" ", ""))]


class Seg3(SegScene):
    SEG = 3

    # ---- dwell bookkeeping (thin wrappers over common.dwell_on / dwell_off)
    def reg(self, *mobs, card=False):
        for m in mobs:
            dwell_on(self, m, card=card)

    def unreg(self, *mobs):
        for m in mobs:
            dwell_off(self, m)

    def steps(self, sid, *items, fill=0.9):
        """Play items one after another, sharing ``fill`` x the time left in ``sid``.

        item = (weight, [animations], [texts to dwell_on after the play], [texts to dwell_off before the play]);
        the last two entries are optional.  ``card=True`` as a 5th entry marks the registered texts as cards."""
        ts = self.fit(sid, *[it[0] for it in items], fill=fill)
        for k, (it, t) in enumerate(zip(items, ts)):
            anims = it[1]
            regs = it[2] if len(it) > 2 else []
            offs = it[3] if len(it) > 3 else []
            card = it[4] if len(it) > 4 else False
            self.unreg(*offs)
            self.play(*anims, run_time=t)
            self.reg(*regs, card=card)
            print(f"[seg3] step {sid} #{k + 1} ends {self.now() - self.rel(sid):.2f} s after sentence start "
                  f"(sentence span {self.span(sid):.2f} s)")

    def construct(self):
        # ============================================================ mobjects that need no clock
        # ---------- coarse row (s03_01 on)
        cam = camera_icon(0.6).move_to([CAM_X, CY, 0])
        ray = Line([RX0 - 0.3, CY, 0], [RX1 + 0.25, CY, 0], color=TXT, stroke_width=3)
        dots = VGroup(*[Dot([x, CY, 0], radius=0.09, color=SAMPLE_C) for x in XS])
        bw = (RX1 - RX0) / N_INT - 0.18      # 0.18 gap between bars: leaves >= 0.12 of ink gap around the white-stroked w_3 bar
        bars = VGroup(*[
            Rectangle(width=bw, height=w * BAR_SC, stroke_color=WEIGHT_C, stroke_width=2,
                      fill_color=WEIGHT_C, fill_opacity=0.55).move_to([(XS[i] + XS[i + 1]) / 2, CY + 0.03 + w * BAR_SC / 2, 0])
            for i, w in enumerate(WGT)])
        wlabs = VGroup(*[MathTex(f"w_{i + 1}", color=WEIGHT_C, font_size=34).move_to(
            [(XS[i] + XS[i + 1]) / 2, CY + 0.03 + w * BAR_SC + 0.3, 0]) for i, w in enumerate(WGT)])
        see_ep2 = en("see episode 2", FS_SMALL, DIM)
        put_left(see_ep2, SAFE_LEFT, SAFE_TOP - 0.15)
        c_lab = en("pixel color =", FS_LABEL, TXT)
        c_eq = MathTex(r"\sum_i", r"w_i", r"\,c_i", font_size=40)
        c_eq[1].set_color(WEIGHT_C)
        c_grp = VGroup(c_lab, c_eq).arrange(RIGHT, buff=0.2)
        put_left(c_grp, SAFE_LEFT, 2.7)
        d_eq = VGroup(MathTex(r"w_3", font_size=40), MathTex("=", font_size=40), MathTex(r"T_3", font_size=40),
                      MathTex(r"\cdot", font_size=40), MathTex(r"\alpha_3", font_size=40)).arrange(RIGHT, buff=0.7)
        d_eq[0].set_color(WEIGHT_C)
        d_eq[2].set_color(TEAL_C)
        d_eq[4].set_color(BLUE_C)
        lab_T = en("transmittance", FS_SMALL, DIM).next_to(d_eq[2], DOWN, buff=0.18)
        lab_a = en("alpha", FS_SMALL, DIM).next_to(d_eq[4], DOWN, buff=0.18)
        d_grp = VGroup(d_eq, lab_T, lab_a)
        d_grp.move_to([2.5, 2.6, 0])

        tag1 = kind_tag("Illustration")
        tag2 = kind_tag("Illustration", "after Eq. 5–6, p.3")
        tag4 = kind_tag("Illustration")
        tag6 = kind_tag("Illustration")
        src_a = source_tag(SRC_A)
        src_b = source_tag(SRC_B)

        # ---------- s03_02: labels, arrow, fine row
        lab_coarse = en("coarse: evenly spaced", FS_LABEL, TXT)
        put_left(lab_coarse, RX0, CY - 0.48)
        peak_x = (XS[SEL] + XS[SEL + 1]) / 2
        resample = Arrow([peak_x, CY - 0.2, 0], [peak_x, FY + 0.3, 0], buff=0, color=DIM, stroke_width=4,
                         tip_length=0.2, max_tip_length_to_length_ratio=0.5)
        cam2 = camera_icon(0.6).move_to([CAM_X, FY, 0])
        ray2 = Line([RX0 - 0.3, FY, 0], [RX1 + 0.25, FY, 0], color=TXT, stroke_width=3)
        fx = fine_positions()
        fine_dots = VGroup(*[Dot([x, FY, 0], radius=0.09, color=SAMPLE_C) for x in fx])
        lab_fine = en("fine: resampled where the weights are", FS_LABEL, TXT)
        put_left(lab_fine, RX0, FY - 0.5)
        print("[seg3] fine sample x:", ", ".join(f"{x:.2f}" for x in fx))

        # ---------- s03_03: grey-out, cross, quote
        coarse_grp = VGroup(bars, dots, ray, cam, lab_coarse)
        cx0, cx1 = (RX0 + RX1) / 2 - 1.8, (RX0 + RX1) / 2 + 1.8
        cross = VGroup(Line([cx0, CY - 0.05, 0], [cx1, CY + 1.65, 0], color=WHITE, stroke_width=5),
                       Line([cx0, CY + 1.65, 0], [cx1, CY - 0.05, 0], color=WHITE, stroke_width=5))
        cross.set_z_index(8)
        # facts 1.3 (p.2): the "coarse" rendering of the scene does not contribute to the final image  (inner quotes -> single)
        q_lines = ['"the \'coarse\' rendering of the scene', 'does not contribute to the final image"']
        quote = VGroup(*[en(s, FS_LABEL, TXT) for s in q_lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        put_left(quote, SAFE_LEFT, 3.1)
        q_tag = pill("Paper", "p.2")
        put_left(q_tag, SAFE_LEFT, quote.get_bottom()[1] - 0.2 - q_tag.height / 2)
        q_ul = underline_of(quote[1], buff=0.05)       # S7 r3: the emphasis beat of s03_03 (second quote line: "does not contribute to the final image")

        # ---------- s03_04: cone
        k_cone = 0.108

        def hh(x):
            return k_cone * (x - apex_x)
        apex_x = float(cam2.get_right()[0]) + 0.05
        x_far = RX1 + 0.2
        cone_edges = VGroup(Line([apex_x, CY, 0], [x_far, CY + hh(x_far), 0], color=DIM, stroke_width=2.5),
                            Line([apex_x, CY, 0], [x_far, CY - hh(x_far), 0], color=DIM, stroke_width=2.5))
        slice_lines = VGroup(*[Line([x, CY - hh(x), 0], [x, CY + hh(x), 0], color=DIM, stroke_width=2, stroke_opacity=0.8)
                               for x in XS])
        xa, xb = float(XS[SEL]), float(XS[SEL + 1])
        hi = Polygon([xa, CY + hh(xa), 0], [xb, CY + hh(xb), 0], [xb, CY - hh(xb), 0], [xa, CY - hh(xa), 0],
                     stroke_color=WHITE, stroke_width=3, fill_color=WHITE, fill_opacity=0.15)
        slice_dots = VGroup(*[Dot([x, CY, 0], radius=0.09, color=SAMPLE_C) for x in XS])
        lab_cone = en("a pixel is a cone", FS_LABEL, TXT)
        put_left(lab_cone, SAFE_LEFT, 1.75)
        blob = gaussian_blob()
        blob_c = np.array([(xa + xb) / 2, -1.75, 0.0])
        blob.move_to(blob_c)
        mid_x = (xa + xb) / 2
        link = Arrow([mid_x, CY - (hh(xa) + hh(xb)) / 2 - 0.125, 0], [mid_x, blob_c[1] + 0.75, 0], buff=0, color=DIM,
                     stroke_width=3, tip_length=0.18, max_tip_length_to_length_ratio=0.5)
        lab_mu = en("μ = center", FS_SMALL, TXT)
        put_left(lab_mu, blob_c[0] + 1.45, blob_c[1] + 0.22)
        lab_sg = en("Σ = spread", FS_SMALL, TXT)
        put_left(lab_sg, blob_c[0] + 1.45, blob_c[1] - 0.28)
        lead_mu = Line(blob_c + np.array([0.08, 0.0, 0]), lab_mu.get_left() + LEFT * 0.1, color=DIM, stroke_width=1.5)
        ring_pt = blob[0].get_right()
        lead_sg = Line(ring_pt + RIGHT * 0.05, lab_sg.get_left() + LEFT * 0.1, color=DIM, stroke_width=1.5)
        lab_slice = en("each slice → a Gaussian", FS_LABEL, TXT)
        put_right(lab_slice, blob_c[0] - 1.25, blob_c[1])
        blob_all = VGroup(blob, lead_mu, lead_sg, lab_mu, lab_sg)
        mu_sg = VGroup(lab_mu, lab_sg)        # the two blob labels, registered / released as one text

        # ---------- s03_05: Eq. 1 + decay curves
        g_lab = MathTex(r"\gamma(\boldsymbol{\mu},\boldsymbol{\Sigma})=", font_size=40)
        sin_p = MathTex(r"\sin\!\left(2^{\ell}\boldsymbol{\mu}\right)", font_size=40)
        cos_p = MathTex(r"\cos\!\left(2^{\ell}\boldsymbol{\mu}\right)", font_size=40)
        exp1 = MathTex(r"\exp\!\left(-2^{2\ell-1}\,\mathrm{diag}(\boldsymbol{\Sigma})\right)", font_size=40)
        exp2 = MathTex(r"\exp\!\left(-2^{2\ell-1}\,\mathrm{diag}(\boldsymbol{\Sigma})\right)", font_size=40)
        trig = VGroup(sin_p, cos_p).arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        for t_, e_ in ((sin_p, exp1), (cos_p, exp2)):
            e_.next_to(t_, RIGHT, buff=0.3)
        # same x for both exp factors (column), vertically centred on their trig term
        col_x = max(sin_p.get_right()[0], cos_p.get_right()[0]) + 0.3
        for t_, e_ in ((sin_p, exp1), (cos_p, exp2)):
            e_.move_to([col_x + e_.width / 2, t_.get_center()[1], 0])
        stack = VGroup(sin_p, cos_p, exp1, exp2)
        # the paper's inner square brackets [ ... ] (sin over cos stacked) sit inside the curly braces
        def sq_bracket(side, buff):
            top, bot = stack.get_top()[1] + 0.08, stack.get_bottom()[1] - 0.08
            x = stack.get_left()[0] - buff if side is LEFT else stack.get_right()[0] + buff
            d = 0.14 if side is LEFT else -0.14
            return VMobject(stroke_color=WHITE, stroke_width=2.5).set_points_as_corners(
                [[x + d, top, 0], [x, top, 0], [x, bot, 0], [x + d, bot, 0]])
        sq_l = sq_bracket(LEFT, 0.18)
        sq_r = sq_bracket(RIGHT, 0.38)          # 0.38: clears the white boxes (buff 0.1) drawn around the two exp factors
        br_l = Brace(stack, LEFT, buff=0.45, color=WHITE)      # S7 r3: same white as the square brackets
        br_r = Brace(stack, RIGHT, buff=0.65, color=WHITE)
        sub = MathTex(r"{}_{\ell=0}^{L-1}", font_size=34).next_to(br_r, RIGHT, buff=0.14).align_to(br_r, DOWN)
        g_lab.next_to(br_l, LEFT, buff=0.15)
        eq = VGroup(g_lab, br_l, sq_l, stack, sq_r, br_r, sub)
        eq_a = VGroup(g_lab, sin_p, cos_p, sub)   # the parts of Eq. 1 that appear first
        eq_b = VGroup(exp1, exp2)                 # the two exp factors that appear second
        eq.move_to([0.0, 2.1, 0])
        eq_tag = pill("Paper", "Eq. 1, p.3")
        put_left(eq_tag, eq.get_left()[0], eq.get_top()[1] + 0.24 + eq_tag.height / 2)
        note_L = en("L is not given in the paper", FS_SMALL, DIM)
        ipe_note = en("IPE = integrated positional encoding", FS_SMALL, DIM)
        put_left(ipe_note, eq_tag.get_right()[0] + 0.4, eq_tag.get_center()[1])
        put_left(note_L, eq.get_left()[0] + 0.1, eq.get_bottom()[1] - 0.2 - note_L.height / 2)
        exp_ul = VGroup(*[SurroundingRectangle(e_, buff=0.1, corner_radius=0.06, color=WHITE, stroke_width=2.5) for e_ in (exp1, exp2)])
        print(f"[seg3] eq width {eq.width:.2f}  x[{eq.get_left()[0]:.2f},{eq.get_right()[0]:.2f}]  y[{eq.get_bottom()[1]:.2f},{eq.get_top()[1]:.2f}]"
              f"  eq_tag y[{eq_tag.get_bottom()[1]:.2f},{eq_tag.get_top()[1]:.2f}]  note_L y[{note_L.get_bottom()[1]:.2f},{note_L.get_top()[1]:.2f}]")

        # graph
        GX0, GX1, GY0, GY1 = -0.6, 3.9, -1.5, 0.15       # GY0 -1.65 -> -1.5: lifts the axis and the sigma note off the source tag
        gH = GY1 - GY0

        def gx(l):
            return GX0 + (GX1 - GX0) * l / L_MAX

        def gy(v):
            return GY0 + gH * v
        ax_x = Line([GX0, GY0, 0], [GX1 + 0.15, GY0, 0], color=DIM, stroke_width=2.5)
        ax_y = Line([GX0, GY0, 0], [GX0, GY1 + 0.1, 0], color=DIM, stroke_width=2.5)
        xticks = VGroup()
        for l in (0, 5, 10):
            tk = Line([gx(l), GY0 - 0.06, 0], [gx(l), GY0 + 0.06, 0], color=DIM, stroke_width=2.5)
            tx = en(str(l), FS_SMALL, DIM).next_to(tk, DOWN, buff=0.08)
            xticks.add(tk, tx)
        yt1 = en("1", FS_SMALL, DIM).move_to([GX0 - 0.25, gy(1.0), 0])
        yt0 = en("0", FS_SMALL, DIM).move_to([GX0 - 0.25, gy(0.0), 0])
        xl = MathTex(r"\ell", font_size=32, color=DIM).move_to([GX1 + 0.42, GY0, 0])
        g_title = MathTex(r"\exp\!\left(-2^{2\ell-1}\sigma^{2}\right)", font_size=34)
        put_left(g_title, GX0, 0.62)
        g_tag = pill("Computed", "from Eq. 1")
        put_left(g_tag, g_title.get_right()[0] + 0.45, 0.62)
        # sigma is NOT the density of episode 2 (the paper's density is tau): say what it is
        sig_note = en("σ² = one entry of diag(Σ) (spread, not density)", FS_SMALL, DIM)
        put_left(sig_note, GX0, GY0 - 0.78)
        cur_cols = [GREY_A, GREY_B, "#7a7a7a"]    # three greys (white is reserved for emphasis in this episode; darkest >= #6e6e6e, lesson 8)
        curve_lines, curve_marks = [], []
        for s, col in zip(SIGMAS, cur_cols):
            vals = [decay(l, s) for l in range(L_MAX + 1)]
            print(f"[seg3] decay sigma={s}: " + ", ".join(f"l={l}:{v:.4f}" for l, v in enumerate(vals)))
            pts = [[gx(l), gy(v), 0] for l, v in enumerate(vals)]
            curve_lines.append(VMobject(stroke_color=col, stroke_width=4).set_points_as_corners(pts))
            curve_marks.append(VGroup(*[Dot(p, radius=0.05, color=col) for p in pts]))
        curves = [VGroup(a, b) for a, b in zip(curve_lines, curve_marks)]
        lab_ss, sw_ss = [], []
        for k, (sg, col) in enumerate(zip(SIGMAS, cur_cols)):
            yk = GY1 - 0.2 - 0.45 * k
            sw_ss.append(Line([GX1 + 0.5, yk, 0], [GX1 + 0.85, yk, 0], color=col, stroke_width=4))
            lab_ss.append(put_left(en(f"σ = {sg}", FS_SMALL, col), GX1 + 0.97, yk))
        legend = VGroup(*sw_ss, *lab_ss)
        graph_fixed = VGroup(ax_x, ax_y, xticks, yt1, yt0, xl, g_title, legend)

        blob_dst = np.array([-4.3, -1.15, 0.0])
        blob_pill = pill("Illustration")
        blob_pill.move_to([blob_dst[0], blob_dst[1] - 0.55 - 0.3 - 0.12, 0])

        # ---------- s03_06: comparison card
        CL, CR, CT, CB = -6.3, 6.3, 2.85, -2.35
        card = RoundedRectangle(corner_radius=0.14, width=CR - CL, height=CT - CB, stroke_color=DIM, stroke_width=2)
        card.move_to([(CL + CR) / 2, (CT + CB) / 2, 0])
        divider = Line([0, CT - 0.25, 0], [0, -0.8, 0], color=DIM, stroke_width=2)
        head_l = en("Paper's field", FS_BODY, WHITE, weight=BOLD).move_to([-3.15, 2.2, 0])
        head_r = en("Our field", FS_BODY, WHITE, weight=BOLD).move_to([3.15, 2.2, 0])
        head_r.align_to(head_l, UP)
        ROW = 0.95
        blob_card = gaussian_blob().scale(0.65).move_to([-4.65, ROW, 0])
        arr_l = Arrow([-3.85, ROW, 0], [-2.75, ROW, 0], buff=0, color=DIM, stroke_width=3, tip_length=0.18,
                      max_tip_length_to_length_ratio=0.5)
        mlp = VGroup()
        cols = []
        for cx, n in ((-0.26, 3), (0.0, 4), (0.26, 3)):
            ys = np.linspace(-0.3, 0.3, n)
            cols.append([[cx, y, 0] for y in ys])
        for a, b in ((0, 1), (1, 2)):
            for pa in cols[a]:
                for pb in cols[b]:
                    mlp.add(Line(pa, pb, stroke_width=1, color=DIM, stroke_opacity=0.5))
        for c in cols:
            for p in c:
                mlp.add(Dot(p, radius=0.055, color=DIM))
        mlp.move_to([-1.7, ROW, 0])
        txt_l = en("8-layer, 1024-wide MLP, IPE", FS_LABEL, TXT).move_to([-3.15, -0.2, 0])
        dot_r = Dot([1.45, ROW, 0], radius=0.1, color=SAMPLE_C)
        arr_r = Arrow([2.25, ROW, 0], [3.35, ROW, 0], buff=0, color=DIM, stroke_width=3, tip_length=0.18,
                      max_tip_length_to_length_ratio=0.5)
        grid = VGroup(*[Line([i * 0.3, 0, 0], [i * 0.3, 0.9, 0], color=DIM, stroke_width=2) for i in range(4)],
                      *[Line([0, j * 0.3, 0], [0.9, j * 0.3, 0], color=DIM, stroke_width=2) for j in range(4)])
        grid.move_to([4.4, ROW, 0])
        txt_r = VGroup(en("ep01 hash grid,", FS_LABEL, TXT), en("point samples (no IPE)", FS_LABEL, TXT)).arrange(
            DOWN, buff=0.08)
        txt_r.move_to([3.15, -0.2, 0])
        r_ul = underline_of(word_glyphs(txt_r[1], "point samples (no IPE)", "point samples"))
        b_choice = en("our choice, not the paper's", FS_LABEL, WHITE, weight=BOLD)
        b_choice.move_to([3.15, -1.3, 0])
        b_never = en("the paper never mentions hash encoding", FS_SMALL, DIM)
        b_never.move_to([3.15, -1.85, 0])

        # ============================================================ s03_01
        self.cue("s03_01")
        self.steps("s03_01",
                   (0.9, [FadeIn(cam), Create(ray), LaggedStart(*[FadeIn(d, scale=0.4) for d in dots], lag_ratio=0.3),
                          FadeIn(tag1), FadeIn(src_a), FadeIn(see_ep2)], [tag1, src_a, see_ep2]),
                   (1.1, [LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.2),
                          LaggedStart(*[FadeIn(w, shift=UP * 0.1) for w in wlabs], lag_ratio=0.2)], [wlabs]),
                   (0.9, [FadeIn(c_grp, shift=RIGHT * 0.2)], [c_grp]),
                   (0.9, [FadeIn(d_grp, shift=DOWN * 0.1), bars[SEL].animate.set_stroke(WHITE, 4)], [d_grp]),
                   fill=0.5)
        self.check_safe("s03_01")
        chk("s03_01", [("see_ep2", see_ep2), ("c_grp", c_grp), ("wlabs", wlabs), ("d_grp", d_grp), ("tag1", tag1),
                       ("src", src_a), ("bars", bars)])
        chk("s03_01 d", [("d_eq", d_eq), ("lab_T", lab_T), ("lab_a", lab_a), ("wlabs", wlabs), ("tag1", tag1)])
        # the white-stroked w_3 bar (stroke 4 -> +0.02 outside; neighbours +0.01): threshold MIN_GAP + 0.03 counts the half line widths
        chk("s03_01 w3 bar", [("w3 bar", bars[SEL]), ("bar2", bars[SEL - 1]), ("bar4", bars[SEL + 1]), ("w3 label", wlabs[SEL]),
                              ("w2 label", wlabs[SEL - 1]), ("w4 label", wlabs[SEL + 1])], m=MIN_GAP + 0.03)

        # ============================================================ s03_02
        self.cue("s03_02")
        t_out = min(0.5, self.left("s03_02") * 0.08)
        self.unreg(c_grp, d_grp, see_ep2, wlabs, tag1)
        self.play(FadeOut(c_grp), FadeOut(d_grp), FadeOut(see_ep2), FadeOut(wlabs), bars[SEL].animate.set_stroke(WEIGHT_C, 2), FadeOut(tag1),
                  run_time=t_out)
        self.steps("s03_02",
                   (0.7, [FadeIn(lab_coarse, shift=RIGHT * 0.2), FadeIn(tag2)], [lab_coarse, tag2]),
                   (1.0, [GrowArrow(resample), FadeIn(cam2), Create(ray2), FadeIn(lab_fine, shift=RIGHT * 0.2)], [lab_fine]),
                   (1.6, [LaggedStart(*[FadeIn(d, scale=0.4) for d in fine_dots], lag_ratio=0.25)]),
                   fill=0.6)
        self.check_safe("s03_02")
        # beat while the narration says "resampled where the coarse weights were large": the tall coarse bar takes a white outline
        self.cue("s03_02", lead=-6.0)
        self.play(bars[SEL].animate.set_stroke(WHITE, 4), run_time=0.4)
        chk("s03_02 w3 bar", [("w3 bar", bars[SEL]), ("bar2", bars[SEL - 1]), ("bar4", bars[SEL + 1]), ("lab_coarse", lab_coarse),
                              ("arrow", resample)], m=MIN_GAP + 0.03)
        chk("s03_02", [("lab_coarse", lab_coarse), ("lab_fine", lab_fine), ("arrow", resample), ("tag2", tag2),
                       ("src", src_a), ("cam2", cam2), ("bars", bars)])

        # ============================================================ s03_03
        self.cue("s03_03")
        self.steps("s03_03",
                   (1.0, [coarse_grp.animate.set_color(GREY_C), Create(cross)]),
                   (1.0, [FadeIn(quote, shift=RIGHT * 0.2), FadeIn(q_tag)], [quote, q_tag]),
                   fill=0.25)
        self.check_safe("s03_03")
        # beat while the narration says "because the coarse picture never reaches the final image": a white underline is drawn under
        # "does not contribute to the final image" and that line turns white (S7 r3: the plain grey->white turn was invisible)
        self.cue("s03_03", lead=-3.0)
        self.play(Create(q_ul), quote[1].animate.set_color(WHITE), run_time=0.4)
        chk("s03_03 ul", [("ul", q_ul), ("q_tag", q_tag), ("line above", quote[0])])
        chk("s03_03 ul own", [("ul", q_ul), ("own line", quote[1])], m=0.04, allow="an underline sits 0.05 below its own line by design")
        chk("s03_03", [("quote", quote), ("q_tag", q_tag), ("tag2", tag2), ("cam", cam),
                       ("lab_coarse", lab_coarse)])
        chk("s03_03 cross", [("cross", cross), ("quote", quote), ("q_tag", q_tag), ("lab_coarse", lab_coarse), ("arrow", resample)])

        # ============================================================ s03_04
        self.cue("s03_04")
        # swap, not cross-fade: the old coarse row (ray, label, bars) leaves first, only then the fine row moves up into its place
        t_a = min(0.45, self.left("s03_04") * 0.06)
        t_b = min(0.5, self.left("s03_04") * 0.065)
        self.unreg(lab_coarse, quote, q_tag, lab_fine, tag2)
        self.play(FadeOut(coarse_grp), FadeOut(cross), FadeOut(quote), FadeOut(q_ul), FadeOut(q_tag), FadeOut(resample),
                  FadeOut(lab_fine), FadeOut(tag2), run_time=t_a)
        self.play(VGroup(cam2, ray2, fine_dots).animate.shift(UP * (CY - FY)), FadeIn(tag4), run_time=t_b)
        self.reg(tag4)
        self.steps("s03_04",
                   (0.9, [Create(cone_edges), FadeIn(lab_cone, shift=RIGHT * 0.2)], [lab_cone]),
                   (1.1, [ReplacementTransform(fine_dots, slice_dots), Create(slice_lines)]),
                   (0.8, [FadeIn(hi)]),
                   (1.4, [GrowArrow(link), FadeIn(blob, scale=0.6), FadeIn(lab_slice, shift=RIGHT * 0.2)], [lab_slice]),
                   (0.8, [Create(lead_mu), Create(lead_sg), FadeIn(lab_mu), FadeIn(lab_sg)], [mu_sg]),
                   fill=0.6)
        self.check_safe("s03_04")
        chk("s03_04", [("lab_cone", lab_cone), ("cone_edges", cone_edges), ("lab_slice", lab_slice), ("blob", blob),
                       ("lab_mu", lab_mu), ("lab_sg", lab_sg), ("tag4", tag4), ("src", src_a), ("link", link)])
        chk("s03_04 b", [("lab_cone", lab_cone), ("tag4", tag4), ("cam2", cam2)])

        # ============================================================ s03_05
        self.cue("s03_05")
        cone_stuff = VGroup(cam2, ray2, slice_dots, cone_edges, slice_lines, hi, link, lab_cone, lab_slice)
        # the blob would drag across "each slice -> a Gaussian" if it moved while that label fades: out first, then move
        self.steps("s03_05",
                   (0.4, [FadeOut(cone_stuff), FadeOut(tag4)], [], [lab_cone, lab_slice, tag4]),
                   (0.6, [blob_all.animate.shift(blob_dst - blob_c)]),
                   (0.9, [FadeIn(g_lab), FadeIn(br_l), FadeIn(br_r), FadeIn(sq_l), FadeIn(sq_r), FadeIn(sub), FadeIn(sin_p), FadeIn(cos_p),
                          FadeIn(eq_tag), FadeIn(ipe_note), FadeIn(blob_pill)], [eq_a, eq_tag, ipe_note, blob_pill]),
                   (0.7, [FadeIn(exp1, shift=LEFT * 0.2), FadeIn(exp2, shift=LEFT * 0.2)], [eq_b]),
                   (0.5, [Create(exp_ul), FadeIn(note_L)], [note_L]),
                   (0.7, [Create(ax_x), Create(ax_y), FadeIn(xticks), FadeIn(yt1), FadeIn(yt0), FadeIn(xl),
                          FadeIn(g_title), FadeIn(g_tag), FadeIn(legend), FadeIn(sig_note)],
                    [xticks, yt1, yt0, xl, g_title, g_tag, legend, sig_note]),
                   (1.2, [Create(l_) for l_ in curve_lines]),         # the lines first ...
                   (0.4, [FadeIn(m_) for m_ in curve_marks]),         # ... then the dots on them
                   fill=0.65)
        self.check_safe("s03_05")
        chk("s03_05 eq", [("eq", eq), ("eq_tag", eq_tag), ("note_L", note_L), ("ipe_note", ipe_note)])
        chk("s03_05 graph", [("g_title", g_title), ("g_tag", g_tag), ("legend", legend), ("xl", xl), ("xticks", xticks),
                             ("yt1", yt1), ("note_L", note_L), ("src", src_a), ("sig_note", sig_note)])
        chk("s03_05 blob", [("blob_all", blob_all), ("blob_pill", blob_pill), ("yt1", yt1), ("yt0", yt0),
                            ("note_L", note_L), ("src", src_a)])
        for i, c in enumerate(curves):            # curve values of 0 lie ON the x axis by definition: axis ticks excluded
            chk(f"s03_05 curve{i}", [("curve", c), ("legend", legend), ("g_title", g_title), ("g_tag", g_tag), ("sig_note", sig_note)])
        chk("s03_05 box1", [("box1", exp_ul[0]), ("exp2", exp2), ("cos_p", cos_p), ("sin_p", sin_p), ("br_r", br_r), ("sub", sub), ("sq_r", sq_r)])
        chk("s03_05 box2", [("box2", exp_ul[1]), ("exp1", exp1), ("note_L", note_L), ("cos_p", cos_p), ("br_r", br_r), ("sub", sub), ("sq_r", sq_r)])
        chk("s03_05 square brackets", [("sq_l", sq_l), ("sq_r", sq_r), ("sin_p", sin_p), ("cos_p", cos_p), ("exp1", exp1), ("exp2", exp2),
                                       ("br_l", br_l), ("br_r", br_r), ("g_lab", g_lab), ("sub", sub)])
        chk("s03_05 eqparts", [("g_lab", g_lab), ("br_l", br_l), ("sin_p", sin_p), ("cos_p", cos_p), ("br_r", br_r), ("sub", sub),
                               ("note_L", note_L), ("eq_tag", eq_tag)])

        # ============================================================ s03_06
        self.cue("s03_06")
        gone = VGroup(eq, eq_tag, ipe_note, note_L, exp_ul, graph_fixed, g_tag, sig_note, *curves, blob_pill, blob_all)
        # swap, not cross-fade: everything of s03_05 leaves first (card, divider, heads fade in afterwards)
        self.steps("s03_06",
                   (0.3, [FadeOut(gone), FadeOut(src_a)], [],
                    [eq_a, eq_b, eq_tag, ipe_note, note_L, xticks, yt1, yt0, xl, g_title,
                     g_tag, legend, sig_note, blob_pill, mu_sg, src_a]),
                   (0.4, [FadeIn(src_b), FadeIn(tag6), FadeIn(card), FadeIn(divider),
                          FadeIn(head_l, shift=RIGHT * 0.2), FadeIn(head_r, shift=RIGHT * 0.2)],
                    [src_b, tag6, head_l, head_r], [], True),
                   (0.6, [FadeIn(dot_r), GrowArrow(arr_r), FadeIn(grid), FadeIn(txt_r, shift=UP * 0.1)], [txt_r], [], True),
                   (0.6, [FadeIn(blob_card), GrowArrow(arr_l), FadeIn(mlp), FadeIn(txt_l, shift=UP * 0.1)], [txt_l], [], True),
                   (0.4, [FadeIn(b_choice, shift=UP * 0.1), FadeIn(b_never, shift=UP * 0.1)], [b_choice, b_never], [], True),
                   fill=0.3)
        self.check_safe("s03_06")
        # beat while the narration says "it takes points ... we skip the integrated encoding": a white underline under "point samples"
        # (S7 r3: the plain grey->white turn was invisible)
        self.cue("s03_06", lead=-4.6)
        self.play(Create(r_ul), txt_r[1].animate.set_color(WHITE), run_time=0.4)
        chk("s03_06 ul", [("ul", r_ul), ("b_choice", b_choice), ("divider", divider), ("line above", txt_r[0])])
        chk("s03_06 ul own", [("ul", r_ul), ("own line", txt_r[1])], m=0.04, allow="an underline sits 0.06 below its own word by design")
        inside("s03_06", [("head_l", head_l), ("head_r", head_r), ("blob", blob_card), ("mlp", mlp), ("txt_l", txt_l),
                          ("dot", dot_r), ("grid", grid), ("txt_r", txt_r), ("b_choice", b_choice),
                          ("b_never", b_never), ("arr_l", arr_l), ("arr_r", arr_r)], card)
        chk("s03_06", [("head_r", head_r), ("grid", grid), ("txt_r", txt_r), ("b_choice", b_choice),
                       ("b_never", b_never), ("tag6", tag6), ("src", src_b)])
        chk("s03_06 card", [("card", card), ("tag6", tag6), ("src", src_b), ("head_l", head_l), ("head_r", head_r),
                            ("b_never", b_never), ("txt_l", txt_l), ("blob", blob_card)])
        chk("s03_06 col", [("blob", blob_card), ("mlp", mlp), ("txt_l", txt_l), ("head_l", head_l), ("arr_l", arr_l),
                           ("dot", dot_r), ("arr_r", arr_r), ("divider", divider)])
        chk("s03_06 txt", [("grid", grid), ("txt_r", txt_r), ("b_choice", b_choice), ("b_never", b_never),
                           ("dot", dot_r), ("divider", divider)])

        self.finish()
        dwell_report(self)
