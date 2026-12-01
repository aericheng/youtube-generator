"""Segment 9: recap, next-episode teaser, source card (s9_01, s9_02 + tail).

    python render.py 9 [--draft]

English version.  The teaser cube is a pure-2D "rotating lattice" (yaw-rotated, depth-cued lines
and dots rebuilt every frame by an updater), so it keeps turning slowly through the whole tail.
"""
import math

from common import *  # noqa: F401,F403

# ------------------------------------------------------------------ small maths (same hash as seg4)
PI1, PI2 = 1, 2654435761
MASK32 = (1 << 32) - 1
T_DEMO = 8
N_FINE = 8


def spatial_hash(x, y, T):
    return (((x * PI1) & MASK32) ^ ((y * PI2) & MASK32)) % T


# a colliding pair on the fine grid (computed, not typed): first vertex pair sharing a row,
# picking the pair farthest apart so the two lines read clearly
_by_row = {}
for _j in range(N_FINE + 1):
    for _i in range(N_FINE + 1):
        _by_row.setdefault(spatial_hash(_i, _j, T_DEMO), []).append((_i, _j))
_best = None
for _row, _vs in _by_row.items():
    for _a in _vs:
        for _b in _vs:
            if _a < _b:
                _d = (_a[0] - _b[0]) ** 2 + (_a[1] - _b[1]) ** 2
                if _best is None or _d > _best[0]:
                    _best = (_d, _row, _a, _b)
_, COL_ROW, COL_A, COL_B = _best
assert spatial_hash(*COL_A, T_DEMO) == spatial_hash(*COL_B, T_DEMO) == COL_ROW
print(f"[seg9] collision on fine level: {COL_A} and {COL_B} -> row {COL_ROW}")

LEVEL_N = [1, 4, 8]
LEVEL_Y = [1.95, 0.75, -0.45]
GRID_X, GRID_SIZE = -3.7, 1.0
TABLE_X = -0.5
MLP_X, BLOCK_X = 2.8, 5.55
PT_X = -5.85
CELL_W, CELL_H = 0.34, 0.125
BLOCK_COL = ORANGE

# ------------------------------------------------------------------ rotating lattice cube (2D projection)
CUBE_N = 3            # 3 x 3 x 3 cells = 4 layers of 4 x 4 vertices
CUBE_U = 0.70         # lattice spacing (frame units)
CUBE_PITCH = math.radians(28)
CUBE_SPIN = math.radians(20)   # rad per second
CUBE_COL = LEVEL_COLORS[1]
CUBE_DOT = TEAL_B


def camera_icon(color):
    body = RoundedRectangle(width=0.55, height=0.36, corner_radius=0.05, color=color,
                            stroke_width=3, fill_color=color, fill_opacity=0.25)
    lens = Polygon([0.27, 0.1, 0], [0.5, 0.2, 0], [0.5, -0.2, 0], [0.27, -0.1, 0],
                   color=color, stroke_width=3, fill_color=color, fill_opacity=0.25)
    top = Rectangle(width=0.2, height=0.08, color=color, stroke_width=3).move_to([-0.1, 0.22, 0])
    return VGroup(body, lens, top)


SRC_SIZE = 21   # glyph em ~ 30 px at 1080p = 2.8 % of frame height (>= 2.6 %)
SOURCE_ENTRIES = [
    [("This episode's paper", 36, WHITE, BOLD)],
    [("Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller.", SRC_SIZE, TXT, NORMAL)],
    [("Instant Neural Graphics Primitives with a Multiresolution Hash Encoding.", SRC_SIZE, TXT, NORMAL)],
    [("ACM Transactions on Graphics 41(4), Article 102 (SIGGRAPH 2022)", SRC_SIZE, TXT, NORMAL),
     ("arXiv:2201.05989 v2", SRC_SIZE, TXT, NORMAL)],
    [("Official code: github.com/NVlabs/instant-ngp", SRC_SIZE, TXT, NORMAL),
     ("(NVIDIA Source Code License, non-commercial).", SRC_SIZE, TXT, NORMAL),
     ("This video uses none of its code or output.", SRC_SIZE, TXT, NORMAL)],
    [("Also mentioned: ACORN (Martel et al., 2021),", SRC_SIZE, TXT, NORMAL),
     ("NeRF (Mildenhall et al., 2020, arXiv:2003.08934)", SRC_SIZE, TXT, NORMAL)],
    [("All figures from the paper are redrawn. Visuals and numbers", SRC_SIZE, TXT, NORMAL),
     ("tagged \"Our experiment\" come from this channel's own code;", SRC_SIZE, TXT, NORMAL),
     ("numbers tagged \"Computed\" were calculated by this channel.", SRC_SIZE, TXT, NORMAL)],
]


class Seg9(SegScene):
    SEG = 9

    def until(self, t_rel):
        """Wait until segment-relative second t_rel."""
        self._wait_frames(int(round(t_rel * self.fps)) - self.cur_frame())

    def rt(self, t_rel):
        return max(1 / self.fps, t_rel - self.now())

    def build_cube(self):
        """Returns (group, trackers).  Geometry is rebuilt every frame from the trackers."""
        n = CUBE_N
        tr = dict(yaw=ValueTracker(math.radians(35)), cx=ValueTracker(0.0), cy=ValueTracker(-0.1),
                  sc=ValueTracker(1.0), a_flat=ValueTracker(0.0), a_rest=ValueTracker(0.0))
        segs = []      # (p0, p1, layer, colour_dim)
        for z in range(n + 1):
            layer = "flat" if z == 0 else "rest"
            for k in range(n + 1):
                segs.append(((0, k, z), (n, k, z), layer, 1.0))
                segs.append(((k, 0, z), (k, n, z), layer, 1.0))
        for i in range(n + 1):
            for j in range(n + 1):
                segs.append(((i, j, 0), (i, j, n), "rest", 0.8))
        lines = [Line(ORIGIN, RIGHT, stroke_width=3) for _ in segs]
        pts = [(i, j, z) for z in range(n + 1) for j in range(n + 1) for i in range(n + 1)]
        dots = [Dot(radius=0.05, color=CUBE_DOT) for _ in pts]
        for d in dots:
            d.set_stroke(width=0)
        group = VGroup(*lines, *dots)

        def proj(p):
            sc = tr["sc"].get_value() * CUBE_U
            x, y, z = [(c - n / 2) * sc for c in p]
            th = tr["yaw"].get_value()
            xr = x * math.cos(th) - y * math.sin(th)
            d = x * math.sin(th) + y * math.cos(th)
            sy = z * math.cos(CUBE_PITCH) + d * math.sin(CUBE_PITCH)
            half = n / 2 * math.sqrt(2) * sc
            depth_op = 0.95 - 0.55 * (d + half) / (2 * half)   # far = dimmer
            return np.array([tr["cx"].get_value() + xr, tr["cy"].get_value() + sy, 0.0]), depth_op

        def update(_m, dt):
            tr["yaw"].increment_value(dt * CUBE_SPIN)
            alpha = {"flat": tr["a_flat"].get_value(), "rest": tr["a_rest"].get_value()}
            for ln, (p0, p1, layer, dim) in zip(lines, segs):
                a, oa = proj(p0)
                b, ob = proj(p1)
                ln.put_start_and_end_on(a, b)
                ln.set_stroke(CUBE_COL, 3, opacity=max(0.0, (oa + ob) / 2 * dim * alpha[layer]))
            for d, p in zip(dots, pts):
                c, od = proj(p)
                d.move_to(c)
                d.set_fill(CUBE_DOT, opacity=max(0.0, od * alpha["flat" if p[2] == 0 else "rest"]))

        group.add_updater(update)
        return group, tr

    def construct(self):
        # ============================================================ s9_01 recap
        T0, D = self.rel("s9_01"), self.dur("s9_01")
        self.cue("s9_01")

        # --- the pieces
        pt_axes = VGroup(Line([-0.4, 0, 0], [0.4, 0, 0]), Line([0, -0.4, 0], [0, 0.4, 0]))
        pt_axes.set_stroke(DIM, 2)
        pt_dot = Dot([0.22, 0.17, 0], radius=0.07, color=HL)
        pt_lab = MathTex("(x,\\,y)", font_size=34, color=WHITE).next_to(pt_axes, DOWN, buff=0.15)
        pt = VGroup(pt_axes, pt_dot, pt_lab).move_to([PT_X, LEVEL_Y[1], 0])

        grids, tables = [], []
        for k, n in enumerate(LEVEL_N):
            g = vertex_grid(n, GRID_SIZE, LEVEL_COLORS[k], stroke=2).move_to([GRID_X, LEVEL_Y[k], 0])
            t = hash_table(T_DEMO, 2, CELL_W, CELL_H, color=LEVEL_COLORS[k], index_labels=False)
            t.move_to([TABLE_X, LEVEL_Y[k], 0])
            grids.append(g)
            tables.append(t)

        def row_pt(k, r, side=LEFT):
            row = tables[k].row(r)
            return row.get_left() if side is LEFT else row.get_right()

        # connectors: point -> each grid
        feed = VGroup(*[Line(pt_axes.get_right() + [0.05, 0, 0], g[0].get_left() + [-0.05, 0, 0],
                             stroke_width=2, color=DIM) for g in grids])
        # connectors grid vertex -> table row (coarse/mid: one vertex each; fine: the colliding pair)
        pairs = [[((0, 0), 1)], [((1, 3), 5)], [(COL_A, COL_ROW), (COL_B, COL_ROW)]]
        hits = []          # per level list of Lines
        for k, lst in enumerate(pairs):
            ls = VGroup()
            for (v, row) in lst:
                ls.add(Line(grids[k].vertex(*v), row_pt(k, row) + [-0.06, 0, 0],
                            stroke_width=2.2, color=LEVEL_COLORS[k]).set_opacity(0.85))
            hits.append(ls)
        # small MLP
        layers = [3, 4, 4, 3]
        lx = [MLP_X - 0.75 + 0.5 * i for i in range(4)]
        nodes = [[Dot([lx[i], LEVEL_Y[1] + (m - 1) * 0.36 - 0.18 * (c - 3), 0], radius=0.07, color=TXT)
                  for m in range(c)] for i, c in enumerate(layers)]
        # recentre vertically around LEVEL_Y[1]
        for col in nodes:
            ys = [d.get_center()[1] for d in col]
            shift = LEVEL_Y[1] - (max(ys) + min(ys)) / 2
            for d in col:
                d.shift([0, shift, 0])
        mlp_edges = VGroup(*[Line(a.get_center(), b.get_center(), stroke_width=1.2, color=DIM)
                             for i in range(3) for a in nodes[i] for b in nodes[i + 1]])
        mlp_dots = VGroup(*[d for col in nodes for d in col])
        mlp_box = SurroundingRectangle(VGroup(mlp_edges, mlp_dots), buff=0.2, corner_radius=0.08,
                                       color=GREY_B, stroke_width=2)
        mlp = VGroup(mlp_box, mlp_edges, mlp_dots)
        mlp_in = [mlp_box.get_left() + [-0.0, (1 - j) * 0.5, 0] for j in range(3)]
        to_mlp = VGroup(*[Line(tables[k][0].get_right() + [0.02, 0, 0], mlp_in[k],
                               stroke_width=2, color=LEVEL_COLORS[k]).set_opacity(0.8)
                          for k in range(3)])
        block = Square(0.9, color=BLOCK_COL, fill_color=BLOCK_COL, fill_opacity=0.9,
                       stroke_width=2).move_to([BLOCK_X, LEVEL_Y[1], 0])
        out_arrow = Arrow(mlp_box.get_right(), block.get_left(), buff=0.08, color=TXT, stroke_width=3,
                          max_tip_length_to_length_ratio=0.3)
        tag = kind_tag("Illustration")

        # --- word labels (highlight, one under each component)
        lab1 = zh("Fixed-size table remembers detail", 24, HL).move_to([TABLE_X - 0.7, -1.65, 0])
        lab2 = zh("Tiny MLP only interprets", 24, HL).move_to([MLP_X + 1.0, -1.65, 0])
        lab3 = zh("Multiple resolutions: collisions don't hit every level at once", 22, HL)
        lab3.move_to([SAFE_LEFT + lab3.width / 2 + 0.1, -2.4, 0])
        print(f"[seg9] labels x: lab1 {lab1.get_left()[0]:.2f}..{lab1.get_right()[0]:.2f}  "
              f"lab2 {lab2.get_left()[0]:.2f}..{lab2.get_right()[0]:.2f}  "
              f"lab3 {lab3.get_left()[0]:.2f}..{lab3.get_right()[0]:.2f}")
        assert lab1.get_right()[0] < lab2.get_left()[0] - 0.2, "lab1 / lab2 overlap"
        # keep labels inside the safe area
        for lab in (lab1, lab2, lab3):
            assert lab.get_left()[0] >= SAFE_LEFT - 1e-6 and lab.get_right()[0] <= SAFE_RIGHT + 1e-6, lab
            assert lab.get_bottom()[1] >= SAFE_BOTTOM - 1e-6, lab

        def at(frac):
            return T0 + frac * D

        # 0.00 - 0.14 : point + three grids
        self.play(FadeIn(pt), FadeIn(tag),
                  LaggedStart(*[AnimationGroup(Create(g[0]), FadeIn(g[1])) for g in grids], lag_ratio=0.25),
                  Create(feed), run_time=self.rt(at(0.14)))
        # 0.14 - 0.30 : tables (fixed size) + the lookups
        self.play(LaggedStart(*[FadeIn(t) for t in tables], lag_ratio=0.2),
                  run_time=self.rt(at(0.24)))
        self.play(*[Create(h) for h in hits], run_time=self.rt(at(0.32)))
        # 0.32 : label 1 ("fixed table remembers detail")
        self.play(FadeIn(lab1), run_time=self.rt(at(0.38)))
        self.until(at(0.44))
        # 0.44 : MLP + label 2
        self.play(Create(to_mlp), FadeIn(mlp), run_time=self.rt(at(0.52)))
        self.play(FadeIn(lab2), GrowArrow(out_arrow), FadeIn(block, scale=0.6),
                  run_time=self.rt(at(0.62)))
        self.until(at(0.66))
        # 0.66 : multi-resolution label + the fine-level collision flashes yellow
        fine_tab_row = tables[2].row(COL_ROW)
        self.play(FadeIn(lab3), run_time=self.rt(at(0.74)))
        for _ in range(2):
            self.play(fine_tab_row.animate.set_fill(HL, 0.9).set_stroke(HL, 3),
                      *[l.animate.set_color(HL).set_stroke(width=4).set_opacity(1) for l in hits[2]],
                      run_time=0.25)
            self.play(fine_tab_row.animate.set_fill(LEVEL_COLORS[2], 0.35).set_stroke(LEVEL_COLORS[2], 2),
                      *[l.animate.set_color(LEVEL_COLORS[2]).set_stroke(width=2.2).set_opacity(0.85)
                        for l in hits[2]],
                      run_time=0.25)
        self.play(fine_tab_row.animate.set_fill(HL, 0.9).set_stroke(HL, 3),
                  *[l.animate.set_color(HL).set_stroke(width=4).set_opacity(1) for l in hits[2]],
                  run_time=0.25)

        recap = VGroup(pt, grids[0], grids[1], grids[2], feed, *hits, *tables, mlp, to_mlp,
                       block, out_arrow, lab1, lab2, lab3)

        # ============================================================ s9_02 teaser
        self.cue("s9_02")
        self.play(FadeOut(recap), run_time=0.5)      # the "Illustration" tag stays for the teaser

        cube, tr = self.build_cube()
        self.add(cube)

        title = zh("Next episode: this table, in 3D", FS_TITLE, WHITE, weight=BOLD)
        title.move_to([0, SAFE_TOP - 0.55, 0])
        c_center = np.array([tr["cx"].get_value(), tr["cy"].get_value(), 0.0])
        cam_pos = [np.array([-4.9, 1.2, 0]), np.array([-4.6, -1.7, 0]), np.array([4.9, 0.4, 0])]
        cams, rays = [], []
        for p in cam_pos:
            ic = camera_icon(ORANGE).move_to(p)
            ang = math.atan2((c_center - p)[1], (c_center - p)[0])
            ic.rotate(ang)
            tgt = c_center + (p - c_center) / np.linalg.norm(p - c_center) * 1.95
            start = p + (c_center - p) / np.linalg.norm(c_center - p) * 0.5
            ray = DashedLine(start, tgt, color=ORANGE, stroke_width=2.5, dash_length=0.12)
            cams.append(ic)
            rays.append(ray)

        r1, r2, r3 = self.fit("s9_02", 1.0, 1.4, 1.6, fill=0.3)
        self.play(FadeIn(title), tr["a_flat"].animate.set_value(1.0), run_time=r1)
        self.play(tr["a_rest"].animate.set_value(1.0), run_time=r2)
        self.play(LaggedStart(*[FadeIn(c) for c in cams], lag_ratio=0.3),
                  LaggedStart(*[Create(r) for r in rays], lag_ratio=0.3), run_time=r3)
        # hold (the cube keeps turning) until the narration ends, then bring in the source card
        self.until(self.rel("s9_02") + self.dur("s9_02"))

        # ============================================================ source card (+ slowly turning cube)
        entries = []
        for ent in SOURCE_ENTRIES:
            g = VGroup(*[zh(t, sz, c, weight=w) for (t, sz, c, w) in ent])
            g.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            entries.append(g)
        rows = VGroup(*entries).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        rows[1:].shift(DOWN * 0.1)
        rows.move_to([0, 0, 0])
        rows.align_to([SAFE_LEFT + 0.2, 0, 0], LEFT)
        rows.set_y((SAFE_TOP + SAFE_BOTTOM) / 2)
        print(f"[seg9] card bbox x {rows.get_left()[0]:.2f}..{rows.get_right()[0]:.2f} "
              f"y {rows.get_bottom()[1]:.2f}..{rows.get_top()[1]:.2f}  safe x {SAFE_LEFT:.2f}..{SAFE_RIGHT:.2f} "
              f"safe y {SAFE_BOTTOM:.2f}..{SAFE_TOP:.2f}")
        assert rows.get_right()[0] <= 3.95, "source card runs into the cube"
        assert rows.get_left()[0] >= SAFE_LEFT and rows.get_top()[1] <= SAFE_TOP \
            and rows.get_bottom()[1] >= SAFE_BOTTOM

        self.play(FadeOut(VGroup(title, *cams, *rays, tag)),
                  FadeIn(rows, shift=UP * 0.15),
                  tr["cx"].animate.set_value(5.25), tr["cy"].animate.set_value(-0.1),
                  tr["sc"].animate.set_value(0.55),
                  run_time=0.8)
        # hold: the cube keeps turning; in the last second everything fades to the background colour
        t_end = self.total_frames / self.fps
        self.until(t_end - 1.0)
        self.play(FadeOut(rows),
                  tr["a_flat"].animate.set_value(0.0), tr["a_rest"].animate.set_value(0.0),
                  run_time=0.9)
        self.finish()
