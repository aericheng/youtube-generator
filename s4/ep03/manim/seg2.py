"""Segment 2: the three problems of unbounded scenes, read as three budgets (s02_01 .. s02_08).

    python render.py 2 [--draft]

No experiment data on screen.  Everything is layout + the paper's own words (facts.md section 1.2 / 1.3 / 5 / 10):
  hero ray (Illustration) -> three paper cards (Paper, p.1 / p.1-2 / p.2-3) + section panel
  (s02_04: "addressed in §2, §3, §4", Paper p.3) -> three budget heads (Our reading) -> the same ray, parked at the bottom, becomes the shared canvas:
  space wedge (s02_06), sample dots (s02_07), weight bars (s02_08).

Round 4 (layout self-check): every text is dwell_on / dwell_off registered, adjacent things are measured with chk(),
tags sit ON their frame with pill_on_frame, label swaps use plays one after the other (no cross-fade), and
dwell_report() closes the scene.

Budget symbols (reuse in segments 4, 6, 8, 10): colours SPACE_C / SAMPLE_C / WEIGHT_C come from common.py;
glyph(kind, color, final) gives the neutral symbol (ruler / equal dots / flat bars) and the final one
(wedge / few big dots / tight bars).  Names on screen are always "space budget", "sample budget", "weight budget".
No run time is a bare constant of this file: every run time comes from fit / left / span (shares of the time left
in a sentence), and the few fixed-looking caps are min(cap, share of the sentence).
"""
import sys

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

BUDGETS = [("space", SPACE_C), ("sample", SAMPLE_C), ("weight", WEIGHT_C)]

# ------------------------------------------------------------------ layout (units; frame 14.22 x 8, safe x +-6.4, y -3.04 .. 3.6)
CARD_L, CARD_R = SAFE_LEFT, -0.5
ROW_HS = [1.62, 1.62, 1.30]             # card heights (3 / 3 / 2 body lines)
CARD_GAP = 0.36                         # room for the Paper pill that sits on each top line (+-0.23) and still clears the card above
ROW_TOP0 = 3.36                         # the Paper pill sits on the top line (+0.23), safe top is 3.6
HEAD_X0 = 0.05                          # left edge of the budget head (label, glyph)
CONT_L, CONT_R = 3.9, SAFE_RIGHT        # content column (quote)
Y0 = -2.28                             # y of the canvas ray at the bottom
SC_SMALL, CX_SMALL = 0.5, 3.3                      # hero, shrunk beside the cards (s02_02 - s02_04)
CY_MID, CY_SMALL = 1.3, 2.5                        # right-column centre in s02_02-03, then lifted to make room for the panels
SC_CANVAS, CX_CANVAS = 0.9, 0.0                    # hero as the bottom canvas (s02_05 on)
BAND_CX = -2.7                                     # the "content" band on the sample ray


def row_top(i):
    return ROW_TOP0 - sum(ROW_HS[:i]) - i * CARD_GAP


def row_c(i):
    return row_top(i) - ROW_HS[i] / 2


# ------------------------------------------------------------------ small helpers (pill / put_left / put_right / camera_icon: from common)
def underline_of(mob, color=WHITE, sw=2.5, buff=0.07):
    return Line(mob.get_corner(DL) + DOWN * buff, mob.get_corner(DR) + DOWN * buff, color=color, stroke_width=sw)


def word_glyphs(line_mob, line_str, word):
    """Glyph sub-group of ``word`` inside a Text (one submobject per non-space character)."""
    k = line_str.index(word)
    a = len(line_str[:k].replace(" ", ""))
    b = a + len(word.replace(" ", ""))
    return line_mob[a:b]


def move_like(m, target):
    """Animation: ``m`` (a text / MathTex that must keep its identity, so its dwell keeps running) goes to ``target``'s size and place."""
    return m.animate.scale(target.width / m.width).move_to(target.get_center())


def glyph(kind, color, final=False, w=0.9):
    """Reusable 0.9 x 0.5 symbol of one budget, centred on the origin.
    neutral (final=False, shown when the budget is first named; does not give the answer away):
        space  : a bare ruler (base line + ticks)      sample : equally spaced identical dots
        weight : flat bars of equal height
    final (final=True, shown on the sentence that explains it):
        space  : capacity wedge, tall near the camera, tapering to nothing far away
        sample : many small cheap dots + a few large costly ones      weight : bars gathered in one tight place"""
    base = Line([-w / 2, -0.25, 0], [w / 2, -0.25, 0], color=DIM, stroke_width=2)
    g = VGroup(base)
    if kind == "space":
        if final:
            g.add(Polygon([-w / 2, -0.25, 0], [-w / 2, 0.25, 0], [w / 2, -0.25, 0],
                          stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=0.55))
        else:
            for x in np.linspace(-w / 2, w / 2, 6):
                g.add(Line([x, -0.25, 0], [x, -0.12, 0], color=color, stroke_width=3))
    elif kind == "sample":
        xs = np.linspace(-w / 2 + 0.05, w / 2 - 0.05, 9)
        for k, x in enumerate(xs):
            big = final and k in (3, 6)
            g.add(Dot([x, -0.25, 0], radius=0.09 if big else 0.045, color=color).set_opacity(1.0 if big or not final else 0.6))
    elif kind == "weight":
        hs = [0.07, 0.2, 0.5, 0.27, 0.08] if final else [0.14] * 5
        for k, h in enumerate(hs):
            r = Rectangle(width=0.12, height=h, stroke_width=0, fill_color=color, fill_opacity=0.9)
            r.move_to([(k - 2) * 0.13, -0.25 + h / 2, 0])
            g.add(r)
    else:
        raise ValueError(kind)
    return g


# ------------------------------------------------------------------ the scene
class Seg2(SegScene):
    SEG = 2

    def steps(self, sid, *items, fill=0.9):
        """Play items one after another, sharing ``fill`` x the time left in ``sid``.
        item = (weight, [animations][, on[, off]]): ``off`` texts get dwell_off before the play, ``on`` texts dwell_on after it."""
        ts = self.fit(sid, *[it[0] for it in items], fill=fill)
        for it, t in zip(items, ts):
            on = it[2] if len(it) > 2 else []
            off = it[3] if len(it) > 3 else []
            for m in off:
                dwell_off(self, m)
            self.play(*it[1], run_time=t)
            for m in on:
                dwell_on(self, m)

    # ---------------------------------------------------------------- builders that need no clock
    def build_hero(self, sc=1.0, cx=0.15, cy=0.95, labels=True):
        """The ray of s02_01 at scale ``sc`` (affine about its own centre, then moved to (cx, cy)); text keeps its size."""
        def P(x, y=0.95):
            return [cx + (x - 0.15) * sc, cy + (y - 0.95) * sc, 0]
        big = sc > 0.8
        sw = 3 if big else 2
        cam = camera_icon(0.6 * sc).move_to(P(-5.7))
        ray = Line(P(-5.1), P(4.3), color=TXT, stroke_width=sw)
        dash = DashedLine(P(4.3), P(5.55), color=TXT, stroke_width=sw, dash_length=0.18 * sc)
        inf = MathTex(r"\infty", color=WHITE).scale(1.1 * sc).move_to(P(6.0))
        dots = VGroup(*[Dot(P(-4.4 + k * 1.0), radius=0.1 * sc, color=SAMPLE_C) for k in range(9)])
        H = dict(cam=cam, ray=ray, dash=dash, inf=inf, dots=dots)
        if labels:
            H["brace"] = Brace(dots, DOWN, buff=0.15 if big else 0.3, color=DIM)
            H["lab"] = en("a fixed number of samples", FS_LABEL, TXT).next_to(H["brace"], DOWN, buff=0.14)
            ay = -1.15 if big else -2.1
            tick = 0.1 if big else 0.07
            H["axis"] = Arrow(P(-5.1, ay), P(5.9, ay), buff=0, color=DIM, stroke_width=3 if big else 2,
                              tip_length=0.2 if big else 0.14)
            x_t0, y_t0 = P(-5.1, ay)[0], P(-5.1, ay)[1]
            H["t0"] = Line([x_t0, y_t0 - tick, 0], [x_t0, y_t0 + tick, 0], color=DIM, stroke_width=3 if big else 2)
            H["z"] = en("0", FS_SMALL, DIM).next_to(H["t0"], DOWN, buff=0.08)
            H["alab"] = en("distance: 0 → ∞", FS_LABEL, TXT).move_to(P(0.4, ay - 0.6) if big else P(0.4, ay - 0.53))   # 0.53 not 0.5: gap() now measures the Arrow shaft, 0.5 left 0.115 < MIN_GAP
        return H

    def make_card(self, i, name, lines, icon, extra):
        yc = row_c(i)
        frame = RoundedRectangle(corner_radius=0.12, width=CARD_R - CARD_L, height=ROW_HS[i],
                                 stroke_color=DIM, stroke_width=2).move_to([(CARD_L + CARD_R) / 2, yc, 0])
        frame.set_fill(BG, 1)
        title = en(name, FS_LABEL, WHITE, weight=BOLD)
        body = VGroup(*[en(s, FS_SMALL, c) for s, c in lines])
        body.arrange(DOWN, aligned_edge=LEFT, buff=0.03)
        text = VGroup(title, body).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        put_left(text, CARD_L + 0.95, yc)
        icon.move_to([CARD_L + 0.47, yc, 0])
        tag = pill_on_frame(pill("Paper", extra), frame, UP, RIGHT, inset=0.18)     # the card line passes THROUGH the pill
        return dict(frame=frame, title=title, body=body, text=text, icon=icon, tag=tag)

    def make_head(self, i, kind, color):
        yc = row_c(i)
        arrow = Arrow([CARD_R + 0.05, yc, 0], [HEAD_X0 - 0.1, yc, 0], buff=0, color=color, stroke_width=5,
                      tip_length=0.2, max_tip_length_to_length_ratio=0.6, max_stroke_width_to_length_ratio=12)
        label = en(f"{kind} budget", FS_LABEL, WHITE, weight=BOLD)
        put_left(label, HEAD_X0, yc + 0.42)
        gl = glyph(kind, color).move_to([HEAD_X0 + 0.5, yc - 0.2, 0])
        gl_final = glyph(kind, color, final=True).move_to(gl)
        tag = pill("Our reading")
        put_left(tag, HEAD_X0 + 1.2, yc - 0.2)                    # right beside its own glyph, far from the quote column
        return dict(arrow=arrow, label=label, glyph=gl, glyph_final=gl_final, tag=tag)

    # ---------------------------------------------------------------- construct
    def construct(self):
        # ---------- hero: full (s02_01), small + labels (s02_02-04), parked low (s02_05), canvas (s02_05 on)
        H = self.build_hero()
        S = self.build_hero(SC_SMALL, CX_SMALL, CY_MID)
        M = self.build_hero(SC_SMALL, CX_SMALL, Y0, labels=False)
        Cv = self.build_hero(SC_CANVAS, CX_CANVAS, Y0, labels=False)
        d3x = S["dots"][3].get_center()[0]
        b_l, b_r = S["cam"].get_left()[0] - 0.12, d3x + 0.2
        bound = Rectangle(width=b_r - b_l, height=0.36, stroke_color=WHITE, stroke_width=2, fill_color=WHITE, fill_opacity=0.08)
        bound.move_to([(b_l + b_r) / 2, S["ray"].get_center()[1], 0])
        hero_tag = pill("Illustration")
        put_right(hero_tag, SAFE_RIGHT, 1.75)                              # beside the big ray
        tag_small = (SAFE_RIGHT, CY_MID + 0.55)
        tag_canvas = (SAFE_RIGHT, Y0 + 0.62)
        our_canvas = pill("Our reading")
        put_right(our_canvas, *tag_canvas)

        # ---------- cards
        def icon_param():
            sq = Square(0.5, stroke_color=DIM, stroke_width=3, fill_color=DIM, fill_opacity=0.18)
            blob = Circle(radius=0.14, stroke_color=WHITE, stroke_width=3, fill_color=WHITE, fill_opacity=0.25)
            return VGroup(sq, blob)

        def icon_net():
            cols = VGroup()
            for cx, n in ((-0.26, 3), (0.0, 4), (0.26, 3)):
                ys = np.linspace(-0.3, 0.3, n)
                cols.add(VGroup(*[Dot([cx, y, 0], radius=0.055, color=DIM) for y in ys]))
            edges = VGroup()
            for a, b in ((0, 1), (1, 2)):
                for da in cols[a]:
                    for db in cols[b]:
                        edges.add(Line(da.get_center(), db.get_center(), stroke_width=1, color=DIM, stroke_opacity=0.5))
            return VGroup(edges, cols)

        def icon_q():
            c = Circle(radius=0.34, stroke_color=DIM, stroke_width=3)
            q = Text("?", font=ZH, font_size=40, color=WHITE, weight=BOLD).move_to(c)
            return VGroup(c, q)

        C = [
            self.make_card(0, "Parameterization —",
                           [("space can be arbitrarily large", TXT),
                            ("mip-NeRF needs bounded", DIM), ("coordinates", DIM)], icon_param(), "p.1"),
            self.make_card(1, "Efficiency —",
                           [("big scenes need big networks, but", TXT), ("densely querying one along every", TXT),
                            ("ray during training is expensive", TXT)], icon_net(), "p.1–2"),
            self.make_card(2, "Ambiguity —",
                           [("many different scenes explain", TXT), ("the same photos", TXT)], icon_q(), "p.2–3"),
        ]
        src = source_tag("Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · p.1–3")

        # S7 r4: section panel (Paper p.3), right column under the lifted ray, s02_04 (the flat-picture panel was cut instead: outline.md cut order)
        # Main-session ruling 2026-12-12: wording follows the paper ("addressed in Sections 2, 3, and 4 respectively", p.3);
        # the frame hugs the text and sits level with the middle card, so the right column has no large hole.
        sec_txt = en("addressed in §2, §3, §4", FS_SMALL, TXT)
        PX0, PY1, PY0 = 0.1, 1.08, 0.08
        PX1 = PX0 + sec_txt.width + 0.5
        sec_frame = RoundedRectangle(corner_radius=0.1, width=PX1 - PX0, height=PY1 - PY0, stroke_color=DIM, stroke_width=2)
        sec_frame.move_to([(PX0 + PX1) / 2, (PY0 + PY1) / 2, 0])
        put_left(sec_txt, PX0 + 0.25, PY1 - 0.38)
        sec_tag = pill_on_frame(pill("Paper", "p.3"), sec_frame, DOWN, LEFT, inset=0.2)
        sec = VGroup(sec_frame, sec_txt, sec_tag)

        # ---------- budget heads
        HD = [self.make_head(i, k, c) for i, (k, c) in enumerate(BUDGETS)]

        # ---------- row 0: quote (Paper p.1), verbatim from facts 1.3, 5 short lines so it stays well clear of the heads
        q_lines = ["“should allocate", "more capacity to", "nearby content and", "less capacity to", "distant content”"]
        q = VGroup(*[en(s, FS_SMALL, TXT) for s in q_lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        put_left(q, CONT_L, 0.0)
        q.shift(UP * (3.4 - q.get_top()[1]))
        q_u1 = underline_of(word_glyphs(q[2], q_lines[2], "nearby"))
        q_u2 = underline_of(word_glyphs(q[4], q_lines[4], "distant"))
        q_tag = pill("Paper", "p.1")
        put_right(q_tag, CONT_R, q.get_bottom()[1] - 0.45)

        # ---------- canvas marks (all on / next to the bottom ray)
        x0, x1 = Cv["ray"].get_left()[0], Cv["ray"].get_right()[0]
        wedge = Polygon([x0, Y0, 0], [x0, Y0 + 0.25, 0], [x1, Y0, 0],
                        stroke_color=SPACE_C, stroke_width=2, fill_color=SPACE_C, fill_opacity=0.5)
        band_w = 1.9
        band = Rectangle(width=band_w, height=0.5, stroke_width=0, fill_color=WHITE, fill_opacity=0.14).move_to([BAND_CX, Y0, 0])
        big_x = [BAND_CX - 0.5, BAND_CX, BAND_CX + 0.5]
        sx = [x for x in np.linspace(x0 + 0.15, x1 - 0.05, 19) if abs(x - BAND_CX) > band_w / 2 + 0.1]
        small_dots = VGroup(*[Dot([x, Y0, 0], radius=0.045, color=SAMPLE_C).set_opacity(0.7) for x in sx])
        big_dots = VGroup(*[Dot([x, Y0, 0], radius=0.08, color=SAMPLE_C) for x in big_x])
        lab_cheap = en("cheap", FS_SMALL, DIM).move_to([3.95, Y0 + 0.33, 0])
        lab_costly = en("costly", FS_SMALL, WHITE)   # ruling 2026-12-12: "where the content is" is spoken (s02_07); the short label cannot be read as one line with the source tag
        lab_costly.move_to([BAND_CX, Y0 - 0.54, 0])   # S7 r4: right under the band, centred on it (cheap sits above the ray, far right; the s02_08 "spread" label takes this spot after costly has left)
        # weight bars on the same ray: spread on the left, tight on the right, side by side
        sp_x = np.arange(x0 + 0.12, -0.85, 0.18)
        ti_x = np.arange(0.35, x1 - 0.1, 0.18)
        rng = np.random.RandomState(3)
        hs_spread = 0.04 + 0.07 * rng.rand(len(sp_x))
        hs_tight = 0.25 * np.exp(-0.5 * ((ti_x - 2.3) / 0.35) ** 2)
        hs_tight = np.where(hs_tight < 0.04, 0.001, hs_tight)       # below-threshold bars are not drawn (no yellow line)

        def bars(xs, hs):
            return VGroup(*[Rectangle(width=0.12, height=float(h), stroke_width=0, fill_color=WEIGHT_C, fill_opacity=0.9)
                            .move_to([x, Y0 + float(h) / 2, 0]) for x, h in zip(xs, hs)])
        bars_spread, bars_tight = bars(sp_x, hs_spread), bars(ti_x, hs_tight)
        lab_spread = en("spread", FS_SMALL, DIM).move_to([-2.7, Y0 - 0.42, 0])
        lab_tight = en("tight", FS_SMALL, WHITE).move_to([3.65, Y0 + 0.33, 0])

        # ================================================================ s02_01  hero ray
        self.cue("s02_01")
        h = H
        self.steps("s02_01",
                   (0.5, [FadeIn(h["cam"]), Create(h["ray"]), Create(h["dash"]), FadeIn(h["inf"]), FadeIn(hero_tag)],
                    [h["inf"], hero_tag]),
                   (0.6, [LaggedStart(*[FadeIn(d, scale=0.4) for d in h["dots"]], lag_ratio=0.35)]),
                   (0.3, [Create(h["brace"]), FadeIn(h["lab"])], [h["lab"]]),
                   (0.5, [GrowArrow(h["axis"]), Create(h["t0"]), FadeIn(h["z"]), FadeIn(h["alab"])], [h["z"], h["alab"]]),
                   fill=0.4)
        self.steps("s02_01", (1.0, [LaggedStart(*[Indicate(d, color=WHITE, scale_factor=1.6) for d in h["dots"]],
                                                lag_ratio=0.25)]), fill=0.5)
        self.check_safe("s02_01")
        chk("s02_01", [("lab", h["lab"]), ("dots", h["dots"]), ("alab", h["alab"]), ("axis", h["axis"]), ("z", h["z"]),
                       ("brace", h["brace"]), ("inf", h["inf"]), ("tag", hero_tag), ("cam", h["cam"]), ("dash", h["dash"])])

        # ================================================================ s02_02  card 1 (Parameterization)
        self.cue("s02_02")
        t_out = min(0.5, self.left("s02_02") * 0.08)
        geo = ("cam", "ray", "dash", "dots", "brace", "axis", "t0")
        self.play(*[ReplacementTransform(H[k], S[k]) for k in geo],
                  *[H[k].animate.move_to(S[k].get_center()) for k in ("lab", "z", "alab")],
                  move_like(H["inf"], S["inf"]),
                  hero_tag.animate.move_to([tag_small[0] - hero_tag.width / 2, tag_small[1], 0]), run_time=t_out)
        cur = {k: S[k] for k in geo}
        cur.update({k: H[k] for k in ("lab", "z", "alab", "inf")})
        c = C[0]
        self.steps("s02_02",
                   (0.3, [FadeIn(c["frame"]), FadeIn(c["icon"]), FadeIn(src)], [src]),
                   (0.3, [FadeIn(c["title"], shift=RIGHT * 0.2)], [c["title"]]),
                   (1.2, [LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in c["body"]], lag_ratio=0.6)], [c["body"]]),
                   (0.3, [FadeIn(c["tag"])], [c["tag"]]),
                   (1.4, [c["icon"][1].animate.scale(2.0).set_stroke(opacity=1), FadeIn(bound)]),
                   (1.4, [Indicate(cur["inf"], color=WHITE, scale_factor=1.5), Indicate(cur["dash"], color=WHITE)]))
        self.check_safe("s02_02")
        self.card_chk("s02_02", C, 0)
        chk("s02_02 hero", [("tag", hero_tag), ("inf", cur["inf"]), ("dots", cur["dots"]),
                            ("brace", cur["brace"]), ("lab", cur["lab"]), ("axis", cur["axis"]), ("z", cur["z"]),
                            ("alab", cur["alab"]), ("bound", bound)])

        # ================================================================ s02_03  card 2 (Efficiency)
        self.cue("s02_03")
        c = C[1]
        cols = c["icon"][1]
        self.steps("s02_03",
                   (0.3, [FadeIn(c["frame"]), FadeIn(c["icon"])]),
                   (0.3, [FadeIn(c["title"], shift=RIGHT * 0.2)], [c["title"]]),
                   (1.0, [LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in c["body"]], lag_ratio=0.6)], [c["body"]]),
                   (0.3, [FadeIn(c["tag"])], [c["tag"]]),
                   (1.2, [LaggedStart(*[Indicate(col, color=WHITE, scale_factor=1.4) for col in cols], lag_ratio=0.5),
                          FadeOut(bound)]),
                   (1.4, [LaggedStart(*[Indicate(d, color=WHITE, scale_factor=2.0) for d in cur["dots"]], lag_ratio=0.3)]))
        self.check_safe("s02_03")
        self.card_chk("s02_03", C, 1)
        chk("s02_03 cards", [("card0", C[0]["frame"]), ("card1", C[1]["frame"])])

        # ================================================================ s02_04  card 3 (Ambiguity) + panels
        self.cue("s02_04")
        c = C[2]
        qm = c["icon"][1]
        shift_up = UP * (CY_SMALL - CY_MID)
        hero_move = [cur[k] for k in ("cam", "ray", "dash", "dots", "inf")] + [hero_tag]
        gone = [cur[k] for k in ("brace", "axis", "t0", "lab", "z", "alab")]            # the s02_01 labels leave while the ray is lifted
        chk_xfade(gone, [c["frame"], c["icon"]] + [m.copy().shift(shift_up) for m in hero_move], "s02_04 lift")
        self.steps("s02_04",
                   (0.3, [FadeIn(c["frame"]), FadeIn(c["icon"]), *[m.animate.shift(shift_up) for m in hero_move],
                          *[FadeOut(m) for m in gone]], [c["icon"]], [cur["lab"], cur["z"], cur["alab"]]),
                   (0.3, [FadeIn(c["title"], shift=RIGHT * 0.2)], [c["title"]]),
                   (0.5, [FadeIn(sec)], [sec_txt, sec_tag]),            # the section panel: full for the rest of the sentence
                   (0.8, [LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in c["body"]], lag_ratio=0.6)], [c["body"]]),
                   (0.3, [FadeIn(c["tag"])], [c["tag"]]),
                   (0.9, [Wiggle(qm, scale_value=1.3, rotation_angle=0.08 * TAU)]),
                   fill=0.92)
        self.check_safe("s02_04")
        self.card_chk("s02_04", C, 2)
        chk("s02_04 cards", [("card1", C[1]["frame"]), ("card2", C[2]["frame"])])
        chk("s02_04 panels", [("hero_tag", hero_tag), ("hero_ray", cur["ray"]), ("hero_inf", cur["inf"]),
                              ("sec_frame", sec_frame), ("card2", C[2]["frame"])])
        chk("s02_04 sec in", [("txt", sec_txt), ("tag", sec_tag)])

        # ================================================================ s02_05  budget heads; the ray drops to the bottom canvas
        self.cue("s02_05")
        t0 = min(0.3, self.left("s02_05") * 0.12)
        for m in (sec_txt, sec_tag):
            dwell_off(self, m)
        self.play(FadeOut(sec), run_time=t0)               # panels leave first, then the ray drops (down the free right column)
        t1 = min(0.35, self.left("s02_05") * 0.14)
        self.play(*[ReplacementTransform(cur[k], M[k]) for k in ("cam", "ray", "dash", "dots")],
                  move_like(cur["inf"], M["inf"]),
                  hero_tag.animate.move_to([tag_canvas[0] - hero_tag.width / 2, tag_canvas[1], 0]), run_time=t1)
        t2 = min(0.35, self.left("s02_05") * 0.18)
        self.play(*[ReplacementTransform(M[k], Cv[k]) for k in ("cam", "ray", "dash", "dots")],       # then it widens along the free strip below the cards
                  move_like(cur["inf"], Cv["inf"]), run_time=t2)
        cur = {k: Cv[k] for k in ("cam", "ray", "dash", "dots")}
        cur["inf"] = H["inf"]
        parts = [AnimationGroup(GrowArrow(hd["arrow"]), FadeIn(hd["label"], shift=RIGHT * 0.2),
                                FadeIn(hd["glyph"]), FadeIn(hd["tag"]), lag_ratio=0.25) for hd in HD]
        self.steps("s02_05", (1.0, [LaggedStart(*parts, lag_ratio=0.4)], [m for hd in HD for m in (hd["label"], hd["tag"])]),
                   fill=0.9)
        self.check_safe("s02_05")
        for i, hd in enumerate(HD):
            chk(f"s02_05 head{i}", [("label", hd["label"]), ("glyph", hd["glyph"]), ("tag", hd["tag"]), ("arrow", hd["arrow"])])
        chk("s02_05 canvas", [("cam", cur["cam"]), ("inf", cur["inf"]), ("tag", hero_tag), ("dots", cur["dots"]),
                              ("src", src), ("card2", C[2]["frame"])])
        chk("s02_05 head-card", [("head2 label", HD[2]["label"]), ("head2 tag", HD[2]["tag"]), ("head2 glyph", HD[2]["glyph"]),
                                 ("card2", C[2]["frame"]), ("card1", C[1]["frame"])])
        ul = [underline_of(hd["label"]) for hd in HD]
        for i, hd in enumerate(HD):
            chk(f"s02_05 ul{i}", [("ul", ul[i]), ("glyph", hd["glyph"]), ("tag", hd["tag"])])

        # ================================================================ s02_06  space budget
        self.cue("s02_06")
        self.steps("s02_06",
                   (0.5, [Create(ul[0]), ReplacementTransform(HD[0]["glyph"], HD[0]["glyph_final"])]),
                   (1.6, [LaggedStart(*[FadeIn(l, shift=RIGHT * 0.2) for l in q], lag_ratio=0.7)], [q]),
                   (0.4, [FadeIn(q_tag)], [q_tag]),
                   (1.2, [FadeIn(wedge, shift=UP * 0.15)]),
                   (0.7, [Create(q_u1)]),
                   (0.7, [Create(q_u2)]))
        self.check_safe("s02_06")
        chk("s02_06 quote", [("quote", q), ("q_tag", q_tag), ("label", HD[0]["label"]),
                             ("head tag", HD[0]["tag"]), ("glyph", HD[0]["glyph_final"])])
        chk("s02_06 u1", [("u1", q_u1), ("line above", q[1]), ("line below", q[3])])
        chk("s02_06 u2", [("u2", q_u2), ("line above", q[3]), ("q_tag", q_tag)])
        chk("s02_06 u1 own", [("u1", q_u1), ("own line", q[2])], m=0.06, allow="an underline sits 0.07 below its own word by design")
        chk("s02_06 u2 own", [("u2", q_u2), ("own line", q[4])], m=0.06, allow="an underline sits 0.07 below its own word by design")
        chk("s02_06 wedge", [("wedge-top", Line([x0, Y0 + 0.25, 0], [x1, Y0, 0])), ("card2", C[2]["frame"]),
                             ("tag", hero_tag), ("src", src), ("head2 tag", HD[2]["tag"]), ("head2 glyph", HD[2]["glyph"])])

        # ================================================================ s02_07  sample budget
        self.cue("s02_07")
        chk_xfade([ul[0], wedge], [ul[1], HD[1]["glyph_final"]], "s02_07 first play")
        self.steps("s02_07",
                   (0.4, [FadeOut(ul[0]), Create(ul[1]), ReplacementTransform(HD[1]["glyph"], HD[1]["glyph_final"]),
                          FadeOut(wedge), FadeOut(hero_tag)], [], [hero_tag]),           # the Illustration pill leaves first ...
                   (0.8, [ReplacementTransform(cur["dots"], small_dots), FadeIn(our_canvas),   # ... then "Our reading" takes its place
                          FadeIn(lab_cheap)], [our_canvas, lab_cheap]),
                   (0.4, [FadeIn(band)]),
                   (0.8, [LaggedStart(*[FadeIn(d, scale=2.0) for d in big_dots], lag_ratio=0.4), FadeIn(lab_costly)], [lab_costly]),
                   fill=0.5)                                # "costly" stays >= 3 s before s02_08 starts
        self.check_safe("s02_07")
        chk("s02_07", [("cheap", lab_cheap), ("costly", lab_costly), ("band", band), ("big", big_dots), ("small", small_dots),
                       ("tag", our_canvas), ("src", src), ("cam", cur["cam"]), ("inf", cur["inf"]),
                       ("card2", C[2]["frame"]), ("head2 tag", HD[2]["tag"]), ("head2 glyph", HD[2]["glyph"]),
                       ("head2 label", HD[2]["label"])])
        chk("s02_07 head1", [("label", HD[1]["label"]), ("headtag", HD[1]["tag"]), ("glyph", HD[1]["glyph_final"])])

        # ================================================================ s02_08  weight budget (spread | tight side by side)
        self.cue("s02_08")
        src_p6 = source_tag("Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · p.1–3, p.6")
        chk_xfade([big_dots, band, lab_cheap, lab_costly, our_canvas, small_dots, src, ul[1]],
                  [ul[2], HD[2]["glyph_final"]], "s02_08 clear")
        self.steps("s02_08",
                   (0.25, [FadeOut(ul[1]), Create(ul[2]), ReplacementTransform(HD[2]["glyph"], HD[2]["glyph_final"]),
                           FadeOut(big_dots), FadeOut(band), FadeOut(lab_cheap), FadeOut(lab_costly),
                           FadeOut(our_canvas), FadeOut(small_dots), FadeOut(src)], [], [lab_cheap, lab_costly, our_canvas, src]),
                   (0.2, [FadeIn(src_p6)], [src_p6]),                                    # source line replaced one after the other: no overprint
                   (0.9, [LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_spread], lag_ratio=0.02),
                          LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_tight], lag_ratio=0.04),
                          FadeIn(lab_spread), FadeIn(lab_tight), FadeIn(hero_tag)], [lab_spread, lab_tight, hero_tag]),
                   fill=0.31)                               # spread and tight both stay visible for >= 2.5 s
        self.check_safe("s02_08")
        chk("s02_08", [("spread", lab_spread), ("tight", lab_tight), ("tag", hero_tag), ("src", src_p6), ("cam", cur["cam"]),
                       ("inf", cur["inf"]), ("bars_spread", bars_spread), ("bars_tight", bars_tight), ("card2", C[2]["frame"]),
                       ("head2 tag", HD[2]["tag"]), ("head2 glyph", HD[2]["glyph_final"])])
        chk("s02_08 head2", [("label", HD[2]["label"]), ("headtag", HD[2]["tag"]), ("glyph", HD[2]["glyph_final"])])

        self.finish()
        dwell_report(self)

    # ---------------------------------------------------------------- shared per-card measurements
    def card_chk(self, where, C, k):
        c = C[k]
        chk(f"{where} card{k} pill", [("title", c["title"]), ("pill", c["tag"])])
        chk(f"{where} card{k} pill b", [("body", c["body"]), ("pill", c["tag"])])
        chk(f"{where} card{k} inner", [("text", c["text"]), ("icon", c["icon"]), ("frame", c["frame"])])
