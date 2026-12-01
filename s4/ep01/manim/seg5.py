"""Segment 5: collisions are left alone -- why does it still work? (s5_01 .. s5_10)

    python render.py 5 [--draft]

Provenance on screen:
  paper claims      -> source_tag("arXiv:2201.05989 ... p.N")
  our measurements  -> kind tag "Our experiment" (every number read from ../exp/C/*.csv below)
  illustrations     -> kind tag "Illustration"
"""
import csv
import json
import math
import re
import sys

from PIL import Image as PILImage

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")
C_DIR = EP_DIR / "exp" / "C"


def read_csv(name):
    with open(C_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ C1: collisions per level (T = 2^14)
C1_LOG2T = 14
C1 = sorted((r for r in read_csv("collision_by_level.csv")
             if r["hash_fn"] == "xor_prime" and int(r["log2T"]) == C1_LOG2T), key=lambda r: int(r["level"]))
L = len(C1)
assert L == 16 and [int(r["level"]) for r in C1] == list(range(L))
MEAN_PER_SLOT = [float(r["mean_per_slot"]) for r in C1]
COLL_RATE = [float(r["collision_rate"]) for r in C1]
IS_DENSE = [int(r["is_dense"]) == 1 for r in C1]
for r in C1:   # definition check (exp/experiments.py stage_C1): mean_per_slot = num_vertices / used_slots
    assert abs(int(r["num_vertices"]) / int(r["used_slots"]) - float(r["mean_per_slot"])) < 1e-5
FINE = L - 1
FINE_MEAN = MEAN_PER_SLOT[FINE]
FINE_USED = int(C1[FINE]["used_slots"])
assert FINE_USED == 2 ** C1_LOG2T            # every row is used on the finest level -> "per row" is exact

# ------------------------------------------------------------------ C2: pairs sharing all 4 slots (genuine, T = 2^14)
C2_META = json.loads((C_DIR / "C2_meta.json").read_text(encoding="utf-8"))
C2 = {int(r["num_shared_levels"]): int(r["count"])
      for r in read_csv("pair_shared_levels_xor_prime_genuine.csv") if int(r["log2T"]) == C1_LOG2T}
C2_PAIRS = sum(C2.values())
assert C2_PAIRS == C2_META["pairs"]
C2_ZERO = C2[0]
C2_ONE = C2.get(1, 0)
C2_TWO_PLUS = sum(v for k, v in C2.items() if k >= 2)
assert C2_META["stats"][f"xor_prime/genuine/T{C1_LOG2T}"]["pairs_zero_levels"] == C2_ZERO

# ------------------------------------------------------------------ C3: loss weighting, right-half PSNR
C3_META = json.loads((C_DIR / "meta.json").read_text(encoding="utf-8"))
C3_LOG2T = int(C3_META["log2T"])
V_UNI, V_W = "uniform", next(v for v in C3_META["variants"] if v != "uniform")
W_LEFT = float(re.search(r"_w([0-9.]+)$", V_W).group(1))            # 0.01
CTRL_FILE = "weighted_psnr_control_T20_dense.csv"
CTRL_LOG2T = int(re.search(r"_T(\d+)_", CTRL_FILE).group(1))          # 20
N_SEEDS = len(C3_META["seeds"])


def right_half_means(name):
    rows = read_csv(name)
    out = {}
    for v in (V_UNI, V_W):
        vals = [float(r["psnr_db"]) for r in rows if r["variant"] == v and r["region"] == "important_right_half"]
        assert len(vals) == N_SEEDS
        out[v] = sum(vals) / len(vals)
    return out


P_HASH = right_half_means("weighted_psnr.csv")
P_CTRL = right_half_means(CTRL_FILE)
GAIN_HASH = P_HASH[V_W] - P_HASH[V_UNI]
GAIN_CTRL = P_CTRL[V_W] - P_CTRL[V_UNI]


def right_half_seed_gains(name):
    """Per-seed gain (weighted - uniform) on the right half, in seed order."""
    rows = [r for r in read_csv(name) if r["region"] == "important_right_half"]
    by = {(r["variant"], int(r["seed"])): float(r["psnr_db"]) for r in rows}
    seeds = sorted({s for _, s in by})
    assert len(seeds) == N_SEEDS
    return [by[(V_W, s)] - by[(V_UNI, s)] for s in seeds]


SEED_GAINS_CTRL = right_half_seed_gains(CTRL_FILE)
assert abs(sum(SEED_GAINS_CTRL) / N_SEEDS - GAIN_CTRL) < 1e-9
print(f"[seg5] C3 control per-seed gains = {[round(g, 3) for g in SEED_GAINS_CTRL]}")

print(f"[seg5] C1 xor_prime T=2^{C1_LOG2T}: mean_per_slot = {[round(v, 3) for v in MEAN_PER_SLOT]}")
print(f"[seg5] C1 collision_rate = {[round(v, 3) for v in COLL_RATE]}")
print(f"[seg5] C1 finest level {FINE}: mean_per_slot = {FINE_MEAN:.4f} (used {FINE_USED} rows)")
print(f"[seg5] C2 genuine T=2^{C1_LOG2T}: pairs={C2_PAIRS} zero={C2_ZERO} exactly1={C2_ONE} >=2={C2_TWO_PLUS}")
print(f"[seg5] C3 T=2^{C3_LOG2T} right half: {V_UNI} {P_HASH[V_UNI]:.4f}  {V_W} {P_HASH[V_W]:.4f}  "
      f"gain {GAIN_HASH:+.4f} dB")
print(f"[seg5] C3 control T=2^{CTRL_LOG2T} right half: {V_UNI} {P_CTRL[V_UNI]:.4f}  {V_W} {P_CTRL[V_W]:.4f}  "
      f"gain {GAIN_CTRL:+.4f} dB")

# ------------------------------------------------------------------ images
_POSTER = PILImage.open(EP_DIR / "exp" / "input" / "poster.png").convert("RGB").resize((512, 512), PILImage.LANCZOS)
POSTER_ARR = np.asarray(_POSTER)


def image_mob(arr, height, nearest=False):
    m = ImageMobject(np.ascontiguousarray(arr))
    if nearest:
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.scale_to_fit_height(height)
    return m


def demo_patches(n=40, seed=3):
    """Illustration only: a smooth colour field and the same field with speckle noise."""
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1)
    r = 0.55 + 0.35 * np.sin(2.2 * xx + 0.8)
    g = 0.45 + 0.30 * np.cos(2.6 * yy - 0.4)
    b = 0.50 + 0.30 * np.sin(1.7 * (xx + yy))
    clean = np.clip(np.stack([r, g, b], -1), 0, 1)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.22, clean.shape) * (rng.random((n, n, 1)) < 0.35)
    noisy = np.clip(clean + noise, 0, 1)
    return (clean * 255).astype(np.uint8), (noisy * 255).astype(np.uint8)


# ------------------------------------------------------------------ small helpers
_KIND_COL = {"Computed": TEAL_B, "Our experiment": ORANGE, "Illustration": GREY_B}
A_COL, B_COL = BLUE_C, ORANGE
SRC_RED = RED_B


def ktag(kind, extra=""):
    """Like common.kind_tag, but ``extra`` is Pango markup (for 2<sup>14</sup>)."""
    col = _KIND_COL[kind]
    word = Text(kind, font=ZH, font_size=FS_TAG, color=col, weight=BOLD)
    box = SurroundingRectangle(word, buff=0.08, corner_radius=0.08, color=col, stroke_width=1.5)
    g = VGroup(box, word)
    if extra:
        g.add(zh_markup(extra, FS_TAG, DIM).next_to(box, DOWN, buff=0.1, aligned_edge=RIGHT))
    g.move_to([SAFE_RIGHT - g.width / 2, SAFE_TOP - g.height / 2, 0])
    g.set_z_index(20)
    return g


def title_left(text, size=FS_TITLE - 4, color=WHITE):
    t = zh(text, size, color, weight=BOLD)
    t.move_to([SAFE_LEFT + t.width / 2, SAFE_TOP - t.height / 2, 0])
    return t


def feat_col(v):
    return interpolate_color(ManimColor("#2a2a2a"), ManimColor("#e6e6e6"), (v + 1) / 2)


def mlp_icon(sizes=(3, 5, 5, 3), w=2.1, h=1.45, color=GREY_A):
    layers = []
    for c, n in enumerate(sizes):
        x = -w / 2 + c * w / (len(sizes) - 1)
        pitch = h / (max(sizes) - 1)
        ys = (np.arange(n) - (n - 1) / 2) * -pitch
        layers.append(VGroup(*[Circle(0.085, color=color, stroke_width=2).set_fill(BG, 1).move_to([x, y, 0])
                               for y in ys]))
    edges = VGroup()
    for a, b in zip(layers[:-1], layers[1:]):
        for p in a:
            for q in b:
                edges.add(Line(p.get_center(), q.get_center(), stroke_width=0.8, color=GREY_B).set_opacity(0.5))
    nodes = VGroup(*layers).set_z_index(2)
    return VGroup(edges, nodes)


def vec_arrow(o, v, color, sw, tip=0.25, z=0):
    a = Arrow(o, o + v, buff=0, color=color, stroke_width=sw, tip_length=tip,
              max_stroke_width_to_length_ratio=100, max_tip_length_to_length_ratio=0.5)
    a.set_z_index(z)
    return a


def dirv(deg, length):
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r), 0]) * length


class Seg5(SegScene):
    SEG = 5

    # -------- render-time layout checks (printed to stdout)
    def check_safe(self, where):
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg5] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def check_text_overlap(self, where):
        """Report pairs of visible text objects whose bounding boxes intersect."""
        texts = []
        for m in self.mobjects:
            for s in m.get_family():
                if isinstance(s, (Text, MarkupText, MathTex)) and s.get_fill_opacity() > 0.05:
                    texts.append(s)
        seen = set()
        for i, a in enumerate(texts):
            for b in texts[i + 1:]:
                if id(a) in seen and id(b) in seen:
                    pass
                ax0, ax1, ay0, ay1 = a.get_left()[0], a.get_right()[0], a.get_bottom()[1], a.get_top()[1]
                bx0, bx1, by0, by1 = b.get_left()[0], b.get_right()[0], b.get_bottom()[1], b.get_top()[1]
                if min(ax1, bx1) - max(ax0, bx0) > 0.02 and min(ay1, by1) - max(ay0, by0) > 0.02:
                    sa = getattr(a, "text", getattr(a, "tex_string", "?"))
                    sb = getattr(b, "text", getattr(b, "tex_string", "?"))
                    print(f"[seg5] OVERLAP {where}: {sa!r} x {sb!r}")

    def checks(self, where):
        self.check_safe(where)
        self.check_text_overlap(where)

    def clear(self, rt):
        if self.mobjects:
            self.play(FadeOut(Group(*self.mobjects)), run_time=rt)

    def head(self, sid, fo=0.35, main=0.9):
        """Short clear + main-element times, clamped to the time this sentence has."""
        avail = self.left(sid)
        k = min(1.0, avail * 0.25 / (fo + main))
        return fo * k, main * k

    def construct(self):
        # ============================================================ s5_01  ordinary table vs this paper
        self.cue("s5_01")
        tag = ktag("Illustration")
        lx, rx = -3.4, 3.4
        t_l = zh("Ordinary hash table", FS_LABEL + 4, WHITE, weight=BOLD).move_to([lx, 2.75, 0])
        t_r = zh("This paper", FS_LABEL + 4, WHITE, weight=BOLD).move_to([rx, 2.75, 0])
        tab_l = hash_table(6, 1, cell_w=1.0, cell_h=0.38, color=GREY_B, label_size=18).move_to([lx + 0.9, 0.45, 0])
        tab_r = hash_table(6, 1, cell_w=1.3, cell_h=0.38, color=GREY_B, label_size=18).move_to([rx + 1.0, 0.45, 0])
        divider = DashedLine([0, 2.4, 0], [0, -1.6, 0], color=GREY_D, stroke_width=2)

        def key_box(ch, col, pos):
            sq = RoundedRectangle(width=0.6, height=0.5, corner_radius=0.08, color=col, stroke_width=3)
            sq.set_fill(col, 0.15).move_to(pos)
            return VGroup(sq, Text(ch, font=ZH, font_size=FS_BODY, color=col, weight=BOLD).move_to(pos))

        ROW = 2
        ka_l, kb_l = key_box("A", A_COL, [lx - 2.4, 1.3, 0]), key_box("B", B_COL, [lx - 2.4, -0.4, 0])
        ka_r, kb_r = key_box("A", A_COL, [rx - 2.4, 1.3, 0]), key_box("B", B_COL, [rx - 2.4, -0.4, 0])

        def to_row(k, tab, r, col):
            return Arrow(k.get_right(), tab.row_left(r), buff=0.08, color=col, stroke_width=4,
                         max_tip_length_to_length_ratio=0.12)

        ar_al, ar_bl = to_row(ka_l, tab_l, ROW, A_COL), to_row(kb_l, tab_l, ROW, B_COL)
        ar_ar, ar_br = to_row(ka_r, tab_r, ROW, A_COL), to_row(kb_r, tab_r, ROW, B_COL)
        row_l2, row_l3, row_r2 = tab_l.row(ROW), tab_l.row(ROW + 1), tab_r.row(ROW)
        a_in = Text("A", font=ZH, font_size=FS_SMALL, color=WHITE).move_to(row_l2)
        b_in = Text("B", font=ZH, font_size=FS_SMALL, color=WHITE).move_to(row_l3)
        bump = CurvedArrow(row_l2.get_right() + RIGHT * 0.08, row_l3.get_right() + RIGHT * 0.08,
                           angle=-PI * 0.9, color=B_COL, stroke_width=3, tip_length=0.18)
        ab_in = Text("A, B share", font=ZH, font_size=FS_SMALL - 2, color=BG, weight=BOLD).move_to(row_r2)
        cap_l = zh("Collision: move to a free slot (probing)", FS_SMALL + 2, TXT).move_to([lx, -1.35, 0])
        cap_r = zh("Collision: share the slot, do nothing", FS_SMALL + 2, HL).move_to([rx, -1.35, 0])
        note = zh_markup("No probing, bucketing, or chaining (p.3)", FS_LABEL, WHITE).move_to([0, -2.2, 0])
        src = source_tag("arXiv:2201.05989 §2, p.3")

        fo, mn = self.head("s5_01", main=1.0)
        self.play(FadeIn(VGroup(t_l, t_r, tab_l, tab_r, divider, ka_l, kb_l, ka_r, kb_r)), FadeIn(tag),
                  run_time=mn)
        r = self.fit("s5_01", 1.2, 1.3, 1.0)
        self.play(GrowArrow(ar_al), GrowArrow(ar_bl), GrowArrow(ar_ar), GrowArrow(ar_br), run_time=r[0])
        self.play(row_l2.animate.set_fill(A_COL, 0.55), FadeIn(a_in), Create(bump),
                  row_l3.animate.set_fill(B_COL, 0.55), FadeIn(b_in),
                  row_r2.animate.set_fill(HL, 0.9), FadeIn(ab_in),
                  Flash(row_r2.get_right() + RIGHT * 0.1, color=HL, flash_radius=0.3, line_length=0.15),
                  run_time=r[1])
        self.play(FadeIn(cap_l), FadeIn(cap_r), FadeIn(note), FadeIn(src), run_time=r[2])
        self.checks("s5_01")

        # ============================================================ s5_02  measured: vertices per row
        self.cue("s5_02")
        fo, mn = self.head("s5_02")
        self.clear(fo)
        X0, PITCH, BARW = -4.9, 0.62, 0.42
        YB, H, YMAX = -2.3, 4.0, 18.0
        XR = X0 + (L - 1) * PITCH + 0.45
        XLft = X0 - 0.5
        yv = lambda v: YB + v / YMAX * H
        HR = 3.0                                   # right axis (collision rate) height
        yr = lambda p: YB + p * HR
        tag2 = ktag("Our experiment", f"T = 2<sup>{C1_LOG2T}</sup>")
        ttl2 = title_left("Collisions are far from rare: we counted")
        def1 = zh("Vertices per slot = vertices in the level / slots in use (mean over used slots)", FS_SMALL, TXT)
        def2 = zh("Collision rate = share of vertices sharing a slot with another vertex", FS_SMALL, TXT)
        def1.move_to([SAFE_LEFT + def1.width / 2, 2.82, 0])
        def2.move_to([SAFE_LEFT + def2.width / 2, 2.48, 0])
        ax_l = Line([XLft, YB, 0], [XLft, YB + H, 0], color=DIM, stroke_width=2)
        ax_r = Line([XR, YB, 0], [XR, YB + HR, 0], color=SRC_RED, stroke_width=2)
        base = Line([XLft, YB, 0], [XR, YB, 0], color=DIM, stroke_width=2)
        ticks = VGroup()
        for v in (0, 4, 8, 12, 16):
            ticks.add(Line([XLft - 0.1, yv(v), 0], [XLft, yv(v), 0], color=DIM, stroke_width=2))
            ticks.add(MathTex(str(v), font_size=24, color=DIM).next_to([XLft - 0.1, yv(v), 0], LEFT, buff=0.08))
        for p in (0, 0.5, 1.0):
            ticks.add(Line([XR, yr(p), 0], [XR + 0.1, yr(p), 0], color=SRC_RED, stroke_width=2))
            ticks.add(Text(f"{int(p * 100)}%", font=ZH, font_size=FS_SMALL, color=SRC_RED)
                      .next_to([XR + 0.1, yr(p), 0], RIGHT, buff=0.08))
        lv = VGroup(*[MathTex(str(l), font_size=22, color=DIM).move_to([X0 + l * PITCH, YB - 0.22, 0])
                      for l in range(L)])
        lv_t = zh("level l", FS_SMALL, DIM).next_to(lv, DOWN, buff=0.08)
        bars = VGroup()
        for l, v in enumerate(MEAN_PER_SLOT):
            h = max(0.02, yv(v) - YB)
            bars.add(Rectangle(width=BARW, height=h, stroke_width=0,
                               fill_color=ONE2ONE if IS_DENSE[l] else HASHED, fill_opacity=0.9)
                     .move_to([X0 + l * PITCH, YB + h / 2, 0]))
        pts = [np.array([X0 + l * PITCH, yr(p), 0]) for l, p in enumerate(COLL_RATE)]
        rate_line = VMobject(color=SRC_RED, stroke_width=3).set_points_as_corners(pts).set_z_index(3)
        rate_dots = VGroup(*[Dot(p, radius=0.05, color=SRC_RED) for p in pts]).set_z_index(3)
        sw_bar = VGroup(Square(0.2, stroke_width=0, fill_color=ONE2ONE, fill_opacity=0.9),
                        Square(0.2, stroke_width=0, fill_color=HASHED, fill_opacity=0.9)).arrange(RIGHT, buff=0.04)
        lg1 = VGroup(sw_bar, zh("Vertices per slot (left axis; blue = 1:1 level, yellow = hashed)", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12)
        lg2 = VGroup(VGroup(Line(LEFT * 0.22, RIGHT * 0.22, color=SRC_RED, stroke_width=3),
                            Dot(radius=0.05, color=SRC_RED)),
                     zh("Collision rate (right axis)", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12)
        legend = VGroup(lg1, lg2).arrange(RIGHT, buff=0.5)
        legend.move_to([SAFE_LEFT + legend.width / 2, 2.1, 0])
        fine_box = SurroundingRectangle(bars[FINE], color=WHITE, buff=0.05, stroke_width=2.5)
        fine_val = zh(f"{FINE_MEAN:.2f}", FS_LABEL, WHITE, weight=BOLD).next_to(fine_box, UP, buff=0.08)
        call = VGroup(zh_markup(f"Finest level (l = {FINE})", FS_LABEL + 2, HL),
                      zh_markup(f"<b>{FINE_MEAN:.2f}</b> vertices per slot", FS_BODY + 4, HL)
                      ).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        call.move_to([XLft + 0.45 + call.width / 2, 0.95, 0])
        call_ar = Arrow(call[1].get_right() + RIGHT * 0.05, fine_val.get_left() + LEFT * 0.05, buff=0.08,
                        color=HL, stroke_width=3, max_tip_length_to_length_ratio=0.06)

        self.play(FadeIn(VGroup(tag2, ttl2, ax_l, base, ticks[:10], lv, lv_t)),
                  LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.06), run_time=mn)
        r = self.fit("s5_02", 1.0, 1.4, 1.2, 1.0)
        self.play(FadeIn(def1), FadeIn(lg1), run_time=r[0])
        self.play(Create(fine_box), FadeIn(fine_val), FadeIn(call), GrowArrow(call_ar), run_time=r[1])
        self.play(Create(ax_r), FadeIn(ticks[10:]), Create(rate_line), FadeIn(rate_dots), FadeIn(lg2),
                  FadeIn(def2), run_time=r[2])
        self.play(Indicate(call, color=HL, scale_factor=1.06), run_time=r[3])
        self.checks("s5_02")

        # ============================================================ s5_03  benefits, then the question
        self.cue("s5_03")
        fo, mn = self.head("s5_03")
        self.clear(fo)
        IY = 1.25
        # icon 1: straight-line program, no branch
        steps = VGroup(*[RoundedRectangle(width=1.0, height=0.32, corner_radius=0.06, color=GREY_A,
                                          stroke_width=2).set_fill(GREY_E, 1) for _ in range(3)])
        steps.arrange(DOWN, buff=0.28)
        links = VGroup(*[Arrow(steps[i].get_bottom(), steps[i + 1].get_top(), buff=0.02, color=GREY_A,
                               stroke_width=3, max_tip_length_to_length_ratio=0.35) for i in range(2)])
        ic1 = VGroup(steps, links).move_to([-4.2, IY, 0])
        # icon 2: fixed block of memory
        cells = VGroup(*[Square(0.3, color=TEAL_C, stroke_width=2).set_fill(TEAL_E, 0.6) for _ in range(12)])
        cells.arrange_in_grid(3, 4, buff=0.04)
        mem_br = Brace(cells, DOWN, buff=0.08, color=DIM)
        ic2 = VGroup(cells, mem_br).move_to([0, IY, 0])
        # icon 3: GPU chip
        chip = Square(1.1, color=GREEN_C, stroke_width=3).set_fill(GREEN_E, 0.35)
        pins = VGroup()
        for k in range(4):
            off = (k - 1.5) * 0.24
            for side in (UP, DOWN, LEFT, RIGHT):
                c = chip.get_center() + side * 0.55 + (RIGHT if side[1] != 0 else UP) * off
                pins.add(Line(c, c + side * 0.16, color=GREEN_C, stroke_width=3))
        chip_t = Text("GPU", font=ZH, font_size=FS_BODY, color=WHITE, weight=BOLD).move_to(chip)
        ic3 = VGroup(chip, pins, chip_t).move_to([4.2, IY, 0])
        labs = VGroup(zh("No branching", FS_BODY, WHITE), zh("Fixed memory", FS_BODY, WHITE),
                      zh("Fast on a GPU", FS_BODY, WHITE))
        for lab, x in zip(labs, (-4.2, 0, 4.2)):
            lab.move_to([x, -0.05, 0])
        ttl3 = title_left("The benefit of not handling collisions")
        src3 = source_tag("arXiv:2201.05989 §2, p.3")
        q = zh("With this many collisions, why does it still work?", 36, HL, weight=BOLD).move_to([0, -1.75, 0])
        qmark = Text("?", font=ZH, font_size=120, color=HL, weight=BOLD).next_to(q, RIGHT, buff=0.3)
        qg = VGroup(q, qmark).move_to([0, -1.7, 0])

        self.play(FadeIn(ttl3), FadeIn(ic1, shift=UP * 0.15), FadeIn(labs[0]), FadeIn(src3), run_time=mn)
        r = self.fit("s5_03", 1.0, 1.0, 1.2, 0.8, fill=0.85)
        self.play(FadeIn(ic2, shift=UP * 0.15), FadeIn(labs[1]), run_time=r[0])
        self.play(FadeIn(ic3, shift=UP * 0.15), FadeIn(labs[2]), run_time=r[1])
        self.wait(r[2])
        self.play(FadeIn(qg, scale=1.1), run_time=r[3])
        self.checks("s5_03")

        # ============================================================ s5_04  reason 1: levels complement
        self.cue("s5_04")
        fo, mn = self.head("s5_04")
        self.clear(fo)
        K, R, F = 5, 6, 2
        A_ROWS = [1, 0, 4, 2, 5]
        B_ROWS = [4, 3, 1, 2, 0]
        COLL_K = 3
        assert [a == b for a, b in zip(A_ROWS, B_ROWS)] == [k == COLL_K for k in range(K)]
        feats = np.random.default_rng(5).uniform(-1, 1, (K, R, F))
        vec_a = np.concatenate([feats[k, A_ROWS[k]] for k in range(K)])
        vec_b = np.concatenate([feats[k, B_ROWS[k]] for k in range(K)])
        differ = np.abs(vec_a - vec_b) > 1e-12
        n_diff, n_all = int(differ.sum()), len(differ)
        print(f"[seg5] s5_04 demo: {n_diff}/{n_all} feature cells differ")

        tag4 = ktag("Illustration")
        ttl4 = title_left("Reason one: levels collide in different places")
        src4 = source_tag("arXiv:2201.05989 §3, p.5")
        img_sq = Square(1.7, color=GREY_B, stroke_width=2).set_fill(GREY_E, 0.6).move_to([-5.45, 0.85, 0])
        pa = img_sq.get_corner(UL) + np.array([0.4, -0.45, 0])
        pb = img_sq.get_corner(DR) + np.array([-0.4, 0.45, 0])
        dot_a, dot_b = Dot(pa, 0.09, color=A_COL).set_z_index(5), Dot(pb, 0.09, color=B_COL).set_z_index(5)
        lab_a = Text("A", font=ZH, font_size=FS_LABEL, color=A_COL, weight=BOLD).next_to(dot_a, RIGHT, buff=0.08)
        lab_b = Text("B", font=ZH, font_size=FS_LABEL, color=B_COL, weight=BOLD).next_to(dot_b, LEFT, buff=0.08)
        img_lab = zh("Two points\non the image", FS_SMALL, DIM, line_spacing=0.6).next_to(img_sq, DOWN, buff=0.12)
        TX = [-3.6 + k * 1.1 for k in range(K)]
        TY = 0.85
        CW, CH = 0.24, 0.2
        tabs = VGroup()
        for k in range(K):
            t = hash_table(R, F, CW, CH, color=LEVEL_COLORS[0] if k < 2 else LEVEL_COLORS[2], index_labels=False)
            for r_ in range(R):
                for c_ in range(F):
                    t[0][r_ * F + c_].set_fill(feat_col(feats[k, r_, c_]), 1)
            t.move_to([TX[k], TY, 0])
            tabs.add(t)
        lvl_labs = VGroup(*[zh(f"Level {k + 1}", FS_SMALL, DIM).next_to(tabs[k], UP, buff=0.12) for k in range(K)])
        c2f = Arrow([TX[0] - 0.3, 2.25, 0], [TX[-1] + 0.3, 2.25, 0], buff=0, color=DIM, stroke_width=2,
                    max_tip_length_to_length_ratio=0.03)
        c2f_l = zh("coarse", FS_SMALL, LEVEL_COLORS[0]).next_to(c2f, LEFT, buff=0.1)
        c2f_r = zh("fine", FS_SMALL, LEVEL_COLORS[2]).next_to(c2f, RIGHT, buff=0.1)
        mk_a, mk_b = VGroup(), VGroup()
        for k in range(K):
            ya = tabs[k].row(A_ROWS[k]).get_center()[1]
            yb = tabs[k].row(B_ROWS[k]).get_center()[1]
            mk_a.add(Triangle(color=A_COL, fill_opacity=1, stroke_width=0).scale(0.08).rotate(-PI / 2)
                     .move_to([tabs[k].get_left()[0] - 0.1, ya, 0]))
            mk_b.add(Triangle(color=B_COL, fill_opacity=1, stroke_width=0).scale(0.08).rotate(PI / 2)
                     .move_to([tabs[k].get_right()[0] + 0.1, yb, 0]))
        one = VGroup(*[MathTex("1:1", font_size=28, color=ONE2ONE).next_to(tabs[k], DOWN, buff=0.12)
                       for k in range(2)])
        coll_box = SurroundingRectangle(tabs[COLL_K].row(A_ROWS[COLL_K]), color=HL, buff=0.03, stroke_width=3)
        coll_lab = zh("same slot", FS_SMALL, HL, weight=BOLD).next_to(tabs[COLL_K], DOWN, buff=0.12)
        # concatenated vectors, segment k under table k
        VC = 0.3
        VY_A, VY_B = -1.2, -1.62

        def vec_row(vals, y):
            g = VGroup()
            for k in range(K):
                seg = VGroup(*[Square(VC, stroke_color=GREY_B, stroke_width=1.2).set_fill(feat_col(vals[k * F + c]), 1)
                               for c in range(F)]).arrange(RIGHT, buff=0)
                seg.move_to([TX[k], y, 0])
                g.add(*seg)
            return g

        va, vb = vec_row(vec_a, VY_A), vec_row(vec_b, VY_B)
        va_l = zh("A's features", FS_SMALL, A_COL).next_to(va, LEFT, buff=0.25)
        vb_l = zh("B's features", FS_SMALL, B_COL).next_to(vb, LEFT, buff=0.25)
        vb_l.align_to(va_l, RIGHT)
        cat_lab = zh("concatenate each level's numbers", FS_SMALL, DIM).move_to([TX[2], -0.45, 0])
        hl_cells = VGroup(*[SurroundingRectangle(VGroup(va[i], vb[i]), color=HL, buff=0.03, stroke_width=2.5)
                            for i in range(n_all) if differ[i]])
        eq_lab = zh("identical", FS_SMALL, DIM).next_to(VGroup(va[COLL_K * F], vb[COLL_K * F + 1]), DOWN, buff=0.1)
        res1 = zh_markup(f"<b>{n_diff}</b> of {n_all} entries differ", FS_BODY, HL)
        res2 = zh("→ still distinguishable", FS_BODY, WHITE)
        res3 = zh("Colliding on every level\nat once is very unlikely", FS_SMALL + 2, TXT, line_spacing=0.6)
        res = VGroup(res1, res2, res3).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        res.move_to([SAFE_RIGHT - res.width / 2, -1.4, 0])

        self.play(FadeIn(VGroup(tag4, ttl4, src4, img_sq, dot_a, dot_b, lab_a, lab_b, img_lab)),
                  LaggedStart(*[FadeIn(t) for t in tabs], lag_ratio=0.12), FadeIn(lvl_labs),
                  FadeIn(VGroup(c2f, c2f_l, c2f_r)), run_time=mn)
        r = self.fit("s5_04", 1.6, 0.9, 1.4, 1.3, 1.0, fill=0.92)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(mk_a[k], shift=RIGHT * 0.1), FadeIn(mk_b[k], shift=LEFT * 0.1))
                                for k in range(K)], lag_ratio=0.3), FadeIn(one), run_time=r[0])
        self.play(Create(coll_box), FadeIn(coll_lab),
                  Flash(coll_box.get_center(), color=HL, flash_radius=0.4, line_length=0.15), run_time=r[1])
        self.play(*[TransformFromCopy(tabs[k].row(A_ROWS[k]), VGroup(*va[k * F:(k + 1) * F])) for k in range(K)],
                  *[TransformFromCopy(tabs[k].row(B_ROWS[k]), VGroup(*vb[k * F:(k + 1) * F])) for k in range(K)],
                  FadeIn(va_l), FadeIn(vb_l), FadeIn(cat_lab), run_time=r[2])
        self.play(LaggedStart(*[Create(b) for b in hl_cells], lag_ratio=0.1), FadeIn(eq_lab), run_time=r[3])
        self.play(FadeIn(res, shift=LEFT * 0.2), run_time=r[4])
        self.checks("s5_04")

        # ============================================================ s5_05  our numbers (C2)
        self.cue("s5_05")
        fo, mn = self.head("s5_05")
        self.clear(fo)
        tag5 = ktag("Our experiment", f"T = 2<sup>{C1_LOG2T}</sup>")
        ttl5 = title_left("A million random pairs of points")
        big = zh(f"{fmt_int(C2_PAIRS)} pairs", 80, WHITE, weight=BOLD).move_to([0, 1.95, 0])
        big_sub = zh(f"random point pairs; checked on each of {L} levels", FS_LABEL, DIM).next_to(big, DOWN, buff=0.28)
        r1_l = zh("exactly the same 4 slots on some level", FS_BODY + 4, TXT)
        r1_n = zh(f"{fmt_int(C2_ONE)} pair" + ("" if C2_ONE == 1 else "s"), 64, HL, weight=BOLD)
        r2_l = zh("same 4 slots on two or more levels", FS_BODY + 4, TXT)
        r2_n = zh(f"{fmt_int(C2_TWO_PLUS)} pair" + ("" if C2_TWO_PLUS == 1 else "s"), 64, HL, weight=BOLD)
        row1 = VGroup(r1_l, r1_n).arrange(RIGHT, buff=0.6)
        row2 = VGroup(r2_l, r2_n).arrange(RIGHT, buff=0.6)
        rows = VGroup(row1, row2).arrange(DOWN, buff=0.45)
        r2_n.align_to(r1_n, LEFT)
        r2_l.align_to(r1_l, RIGHT)
        rows.move_to([0, -0.6, 0])
        defn = zh("\"Same 4 slots\" = the 4 corners of each point's cell hash to the same 4 slot indices; "
                  "levels where both points share a cell are not counted", FS_SMALL, DIM)
        defn.move_to([0, -2.45, 0])
        if defn.width > SAFE_RIGHT - SAFE_LEFT:
            defn.scale_to_fit_width(SAFE_RIGHT - SAFE_LEFT)

        self.play(FadeIn(VGroup(tag5, ttl5)), FadeIn(big, scale=1.15), FadeIn(big_sub), run_time=mn)
        r = self.fit("s5_05", 2.2, 1.2, 1.8, 1.2, 1.0)
        self.wait(r[0])
        self.play(FadeIn(r1_l, shift=RIGHT * 0.2), FadeIn(defn), run_time=r[1] * 0.6)
        self.play(FadeIn(r1_n, scale=1.3), run_time=r[1] * 0.4)
        self.wait(r[2])
        self.play(FadeIn(r2_l, shift=RIGHT * 0.2), run_time=r[3] * 0.6)
        self.play(FadeIn(r2_n, scale=1.3), run_time=r[3] * 0.4)
        self.play(Indicate(VGroup(r1_n, r2_n), color=HL, scale_factor=1.08), run_time=r[4])
        self.checks("s5_05")

        # ============================================================ s5_06  reason 2: gradient averaging
        self.cue("s5_06")
        fo, mn = self.head("s5_06")
        self.clear(fo)
        tag6 = ktag("Illustration", "paper's 3D example (§3, p.5)")
        ttl6 = title_left("Reason two: gradients get averaged")
        src6 = source_tag("arXiv:2201.05989 §3, p.5")
        obj = Ellipse(width=3.2, height=1.6, color=TEAL_C, stroke_width=4).set_fill(TEAL_E, 0.35)
        obj.move_to([-4.2, -1.35, 0])
        obj_l = zh("object", FS_LABEL, TEAL_A).move_to(obj.get_center() + DOWN * 0.15)
        p_s = obj.get_top()
        p_e = np.array([-3.7, 1.75, 0])
        d_s = Dot(p_s, 0.1, color=TEAL_A).set_z_index(5)
        d_e = Dot(p_e, 0.1, color=GREY_A).set_z_index(5)
        l_s = zh("surface vertex", FS_SMALL + 2, TEAL_A).next_to(d_s, LEFT, buff=0.15).shift(UP * 0.2)
        if l_s.get_left()[0] < SAFE_LEFT + 0.05:
            l_s.shift((SAFE_LEFT + 0.05 - l_s.get_left()[0]) * RIGHT + UP * 0.1)
        l_e = zh("empty-space vertex", FS_SMALL + 2, GREY_A).next_to(d_e, UP, buff=0.15)
        tab6 = hash_table(6, 2, cell_w=0.42, cell_h=0.34, color=GREY_B, label_size=16).move_to([-0.9, 0.3, 0])
        R6 = 3
        row6 = tab6.row(R6)
        ln_s = Line(p_s, tab6.row_left(R6), color=TEAL_C, stroke_width=3)
        ln_e = Line(p_e, tab6.row_left(R6), color=GREY_A, stroke_width=2)
        O = np.array([1.9, -1.0, 0])
        o_dot = Dot(O, 0.07, color=WHITE)
        conn = DashedLine(row6.get_right() + RIGHT * 0.05, O, color=GREY_B, stroke_width=2)
        g_s, g_e = dirv(0, 3.3), dirv(90, 1.0)
        g_avg = (g_s + g_e) / 2
        ang = math.degrees(math.atan2(g_avg[1], g_avg[0]))
        print(f"[seg5] s5_06 demo: average gradient at {ang:.1f} deg (surface 0 deg, empty 90 deg)")
        a_s = vec_arrow(O, g_s, TEAL_C, 14, tip=0.38, z=1)
        a_e = vec_arrow(O, g_e, GREY_A, 3, tip=0.18, z=2)
        a_avg = vec_arrow(O, g_avg, HL, 5, tip=0.25, z=3)
        la_s = zh("surface:\nlarge gradient", FS_LABEL, TEAL_A, line_spacing=0.6).next_to(a_s.get_end(), DOWN, buff=0.25).shift(LEFT * 0.3)
        la_e = zh("empty space:\nsmall gradient", FS_LABEL, GREY_A, line_spacing=0.6).next_to(a_e.get_end(), UP, buff=0.12)
        la_avg = zh("average", FS_LABEL, HL, weight=BOLD).next_to(a_avg.get_end(), UP, buff=0.2)
        grad_t = zh("gradients received by this slot", FS_SMALL, DIM).next_to(o_dot, DOWN, buff=0.15).shift(LEFT * 0.9)
        concl6 = zh("→ this slot ends up serving the surface", FS_BODY, HL, weight=BOLD)
        concl6.move_to([SAFE_RIGHT - concl6.width / 2, -2.45, 0])

        self.play(FadeIn(VGroup(tag6, ttl6, src6, obj, obj_l, d_s, d_e, l_s, l_e)), FadeIn(tab6), run_time=mn)
        r = self.fit("s5_06", 1.4, 1.0, 1.8, 1.6, 1.0, 1.2, fill=0.92)
        self.play(Create(ln_s), Create(ln_e), row6.animate.set_fill(HL, 0.6), run_time=r[0])
        self.play(Create(conn), FadeIn(o_dot), FadeIn(grad_t), run_time=r[1])
        self.play(GrowArrow(a_s), FadeIn(la_s), run_time=r[2] * 0.5)
        self.play(GrowArrow(a_e), FadeIn(la_e), run_time=r[2] * 0.5)
        self.wait(r[3])
        self.play(GrowArrow(a_avg), FadeIn(la_avg), run_time=r[4])
        self.play(FadeIn(concl6, shift=UP * 0.1), run_time=r[5])
        self.checks("s5_06")

        # ============================================================ s5_07  reason 3: the MLP untangles
        self.cue("s5_07")
        fo, mn = self.head("s5_07")
        self.clear(fo)
        tag7 = ktag("Illustration", "paper's ablation on NeRF")
        ttl7 = title_left("Reason three: the MLP untangles")
        src7 = source_tag("arXiv:2201.05989 Fig. 11, p.9; §5.4, p.10")
        clean, noisy = demo_patches()
        Y1, Y2 = 0.95, -1.55

        def tab_icon(y):
            return hash_table(5, 2, 0.26, 0.2, color=GREY_B, index_labels=False).move_to([-5.2, y, 0])

        ti1, ti2 = tab_icon(Y1), tab_icon(Y2)
        ti_l = zh("hash table", FS_SMALL, DIM).next_to(ti1, UP, buff=0.12)
        mlp = mlp_icon().move_to([-1.9, Y1, 0])
        mlp_l = Text("MLP", font=ZH, font_size=FS_LABEL, color=WHITE, weight=BOLD).next_to(mlp, UP, buff=0.12)
        lin = RoundedRectangle(width=2.1, height=0.8, corner_radius=0.1, color=GREY_A, stroke_width=3)
        lin.set_fill(GREY_E, 1).move_to([-1.9, Y2, 0])
        lin_t = zh("single linear\nlayer", FS_SMALL + 2, WHITE, line_spacing=0.6).move_to(lin)
        PS = 1.5
        pc = image_mob(clean, PS, nearest=False).move_to([1.9, Y1, 0])
        pn = image_mob(noisy, PS, nearest=True).move_to([1.9, Y2, 0])
        fr_c = SurroundingRectangle(pc, buff=0, color=GREY_B, stroke_width=1.5)
        fr_n = SurroundingRectangle(pn, buff=0, color=GREY_B, stroke_width=1.5)

        def arr(a, b, y):
            return Arrow([a, y, 0], [b, y, 0], buff=0, color=GREY_B, stroke_width=3,
                         max_tip_length_to_length_ratio=0.2)

        ar1a, ar1b = arr(ti1.get_right()[0] + 0.2, mlp.get_left()[0] - 0.2, Y1), arr(mlp.get_right()[0] + 0.2, pc.get_left()[0] - 0.2, Y1)
        ar2a, ar2b = arr(ti2.get_right()[0] + 0.2, lin.get_left()[0] - 0.2, Y2), arr(lin.get_right()[0] + 0.2, pn.get_left()[0] - 0.2, Y2)
        ok_l = zh("clean image", FS_BODY, WHITE).next_to(pc, RIGHT, buff=0.35)
        bad_l = VGroup(zh("grainy speckles", FS_LABEL + 2, HL, weight=BOLD),
                       zh("lower quality", FS_SMALL + 2, TXT)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        bad_l.next_to(pn, RIGHT, buff=0.35)
        swap = zh("replace the MLP", FS_SMALL, DIM).move_to([-1.9, (Y1 + Y2) / 2 - 0.05, 0])

        self.play(FadeIn(VGroup(tag7, ttl7, src7, ti1, ti_l, mlp, mlp_l, ar1a)), run_time=mn)
        r = self.fit("s5_07", 1.4, 1.0, 2.2, 1.6, 1.2, fill=0.92)
        self.play(GrowArrow(ar1b), FadeIn(pc), FadeIn(fr_c), FadeIn(ok_l), run_time=r[0])
        self.wait(r[1])
        self.play(FadeIn(ti2), TransformFromCopy(mlp, lin), FadeIn(swap), run_time=r[2] * 0.6)
        self.play(FadeIn(lin_t), GrowArrow(ar2a), run_time=r[2] * 0.4)
        self.play(GrowArrow(ar2b), FadeIn(pn), FadeIn(fr_n), run_time=r[3])
        self.play(FadeIn(bad_l, shift=LEFT * 0.15), run_time=r[4])
        self.checks("s5_07")

        # ============================================================ s5_08  images have no empty space
        self.cue("s5_08")
        fo, mn = self.head("s5_08")
        self.clear(fo)
        tag8 = ktag("Illustration", "our question")
        IMS = 4.4
        IMC = np.array([-3.95, 0.25, 0])
        img8 = image_mob(POSTER_ARR, IMS).move_to(IMC)
        img_fr = SurroundingRectangle(img8, buff=0.02, color=HL, stroke_width=3)
        img_t = zh("every pixel counts in the loss equally", FS_LABEL, HL).next_to(img8, UP, buff=0.18)
        img_t.align_to(img8, LEFT)
        q1 = img8.get_corner(UL) + np.array([IMS * 0.28, -IMS * 0.62, 0])
        q2 = img8.get_corner(UL) + np.array([IMS * 0.76, -IMS * 0.3, 0])
        dq1 = Dot(q1, 0.09, color=A_COL).set_z_index(5)
        dq2 = Dot(q2, 0.09, color=B_COL).set_z_index(5)
        rq1 = Circle(0.16, color=WHITE, stroke_width=2).move_to(q1).set_z_index(5)
        rq2 = Circle(0.16, color=WHITE, stroke_width=2).move_to(q2).set_z_index(5)
        tab8 = hash_table(6, 2, cell_w=0.42, cell_h=0.34, color=GREY_B, label_size=16).move_to([0.6, 0.6, 0])
        R8 = 2
        row8 = tab8.row(R8)
        ln1 = Line(q1, tab8.row_left(R8), color=A_COL, stroke_width=3)
        ln2 = Line(q2, tab8.row_left(R8), color=B_COL, stroke_width=3)
        O8 = np.array([row8.get_right()[0] + 0.5, row8.get_center()[1], 0])
        g1, g2 = dirv(38, 2.6), dirv(-38, 2.6)
        gav = (g1 + g2) / 2
        a1 = vec_arrow(O8, g1, A_COL, 9, tip=0.3, z=1)
        a2 = vec_arrow(O8, g2, B_COL, 9, tip=0.3, z=1)
        aav = vec_arrow(O8, gav, HL, 6, tip=0.26, z=2)
        l_a1 = zh("equal gradients", FS_LABEL, TXT).next_to(a1.get_end(), RIGHT, buff=0.12)
        l_av = zh("average", FS_LABEL, HL, weight=BOLD).next_to(aav.get_end(), RIGHT, buff=0.15)
        card = VGroup(zh("An image has no empty space", FS_BODY + 2, WHITE, weight=BOLD),
                      zh("→ does reason two still hold?", FS_BODY + 2, HL, weight=BOLD)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        card_bg = SurroundingRectangle(card, buff=0.25, corner_radius=0.12, color=HL, stroke_width=2)
        card_bg.set_fill(BG, 0.92)
        cardg = VGroup(card_bg, card)
        cardg.move_to([SAFE_RIGHT - cardg.width / 2, -1.9, 0])

        self.play(FadeIn(img8), FadeIn(tag8), run_time=mn)
        r = self.fit("s5_08", 1.4, 1.2, 1.6, 1.2, 1.2, fill=0.92)
        self.play(Create(img_fr), FadeIn(img_t), run_time=r[0])
        self.play(FadeIn(dq1), FadeIn(dq2), Create(rq1), Create(rq2), FadeIn(tab8),
                  Create(ln1), Create(ln2), row8.animate.set_fill(HL, 0.6), run_time=r[1])
        self.play(GrowArrow(a1), GrowArrow(a2), FadeIn(l_a1), run_time=r[2])
        self.play(GrowArrow(aav), FadeIn(l_av), run_time=r[3])
        self.play(FadeIn(cardg, shift=UP * 0.1), run_time=r[4])
        self.checks("s5_08")

        # ============================================================ s5_09  experiment C3 (T = 2^12)
        self.cue("s5_09")
        fo, mn = self.head("s5_09")
        self.clear(fo)
        tag9 = ktag("Our experiment", f"T = 2<sup>{C3_LOG2T}</sup> (many collisions)")
        ttl9 = title_left("Left-half loss weight set to 1%")
        dark = POSTER_ARR.astype(np.float32).copy()
        dark[:, : dark.shape[1] // 2] *= 0.18          # visual dimming only (the weight itself is W_LEFT)
        IMS9 = 3.8
        img9 = image_mob(dark.astype(np.uint8), IMS9).move_to([SAFE_LEFT + 0.1 + IMS9 / 2, 0.15, 0])
        img9_fr = SurroundingRectangle(img9, buff=0.02, color=GREY_B, stroke_width=2)
        mid = DashedLine(img9.get_top(), img9.get_bottom(), color=WHITE, stroke_width=2)
        w_l = zh(f"weight\n× {W_LEFT:g}", FS_LABEL - 2, WHITE, line_spacing=0.6).move_to(img9.get_center() + LEFT * IMS9 / 4)
        w_r_txt = zh("weight\n× 1", FS_LABEL - 2, WHITE, line_spacing=0.6)
        w_r_bg = BackgroundRectangle(w_r_txt, color=BG, fill_opacity=0.75, buff=0.08)
        w_r = VGroup(w_r_bg, w_r_txt).move_to(img9.get_center() + RIGHT * IMS9 / 4)
        img_cap = zh("compare right-half PSNR", FS_SMALL, DIM).next_to(img9, DOWN, buff=0.15)
        # bar chart (dB, from 0)
        CX0, CYB, CH9, DBMAX = -0.6, -1.85, 3.75, 50.0
        ydb = lambda v: CYB + v / DBMAX * CH9
        cax = Line([CX0, CYB, 0], [CX0, ydb(DBMAX), 0], color=DIM, stroke_width=2)
        cbase = Line([CX0, CYB, 0], [SAFE_RIGHT - 0.1, CYB, 0], color=DIM, stroke_width=2)
        cticks = VGroup()
        for v in range(0, 51, 10):
            cticks.add(Line([CX0 - 0.1, ydb(v), 0], [CX0, ydb(v), 0], color=DIM, stroke_width=2))
            cticks.add(MathTex(str(v), font_size=24, color=DIM).next_to([CX0 - 0.1, ydb(v), 0], LEFT, buff=0.08))
        cy_t = zh("right-half PSNR (dB)", FS_SMALL, DIM).move_to([CX0 + 0.75, ydb(DBMAX) + 0.28, 0])
        seeds_t = zh(f"mean of {N_SEEDS} seeds", FS_SMALL, DIM).next_to(cy_t, UP, buff=0.08, aligned_edge=LEFT)
        BW9 = 0.75
        BX = {"h_u": 0.3, "h_w": 1.4, "c_u": 4.15, "c_w": 5.25}
        BV = {"h_u": P_HASH[V_UNI], "h_w": P_HASH[V_W], "c_u": P_CTRL[V_UNI], "c_w": P_CTRL[V_W]}
        BC = {"h_u": GREY_B, "h_w": HL, "c_u": GREY_B, "c_w": HL}

        def make_bar(key):
            h = ydb(BV[key]) - CYB
            b = Rectangle(width=BW9, height=h, stroke_width=0, fill_color=BC[key], fill_opacity=0.9)
            b.move_to([BX[key], CYB + h / 2, 0])
            val = zh(f"{BV[key]:.2f}", FS_LABEL, WHITE).next_to(b, UP, buff=0.08)
            name = zh("equal" if key.endswith("u") else f"left × {W_LEFT:g}", FS_SMALL - 4, TXT)
            name.next_to(b, DOWN, buff=0.12)
            return b, val, name

        bars9 = {k: make_bar(k) for k in BX}

        def gain_mark(ku, kw, gain):
            bu, bw = bars9[ku][0], bars9[kw][0]
            yu, yw = bu.get_top()[1], bw.get_top()[1]
            ref = DashedLine([bu.get_left()[0], yu, 0], [bw.get_right()[0] + 0.25, yu, 0],
                             color=GREY_A, stroke_width=2, dash_length=0.08)
            x = bw.get_right()[0] + 0.25
            span = DoubleArrow([x, yu, 0], [x, yw, 0], buff=0, color=HL, stroke_width=3, tip_length=0.12,
                               max_tip_length_to_length_ratio=0.45) if abs(yw - yu) > 0.2 else \
                Line([x - 0.06, yw, 0], [x + 0.06, yw, 0], color=HL, stroke_width=3)
            lab = zh(f"{gain:+.2f} dB", FS_LABEL + 2, HL, weight=BOLD)
            lab.next_to([x, (yu + yw) / 2, 0], RIGHT, buff=0.12)
            if abs(yw - yu) <= 0.2:            # tiny gain: label above the pair, clear of the value labels
                top = max(bars9[ku][1].get_top()[1], bars9[kw][1].get_top()[1])
                lab.move_to([(bu.get_center()[0] + bw.get_center()[0]) / 2, top + 0.3, 0])
            return VGroup(ref, span, lab)

        gain_h = gain_mark("h_u", "h_w", GAIN_HASH)
        grp_h = zh_markup(f"T = 2<sup>{C3_LOG2T}</sup>: many collisions", FS_LABEL, WHITE)
        grp_h.move_to([(BX["h_u"] + BX["h_w"]) / 2, CYB - 0.57, 0])

        self.play(FadeIn(Group(tag9, ttl9, img9, img9_fr, mid)), run_time=mn)
        r = self.fit("s5_09", 1.0, 1.3, 1.3, 1.5, 1.2, fill=0.92)
        self.play(FadeIn(w_l), FadeIn(w_r), FadeIn(img_cap), run_time=r[0])
        self.play(Create(cax), Create(cbase), FadeIn(cticks), FadeIn(cy_t), FadeIn(seeds_t), FadeIn(grp_h),
                  run_time=r[1])
        b, v, n = bars9["h_u"]
        self.play(GrowFromEdge(b, DOWN), FadeIn(v), FadeIn(n), run_time=r[2])
        b, v, n = bars9["h_w"]
        self.play(GrowFromEdge(b, DOWN), FadeIn(v), FadeIn(n), run_time=r[3])
        self.play(Create(gain_h[0]), GrowFromCenter(gain_h[1]), FadeIn(gain_h[2]), run_time=r[4])
        self.checks("s5_09")

        # ============================================================ s5_10  control T = 2^20, conclusion
        self.cue("s5_10")
        tag10 = ktag("Our experiment", f"T = 2<sup>{C3_LOG2T}</sup> and 2<sup>{CTRL_LOG2T}</sup>")
        gain_c = gain_mark("c_u", "c_w", GAIN_CTRL)
        grp_c = zh_markup(f"T = 2<sup>{CTRL_LOG2T}</sup>: no collisions", FS_LABEL, WHITE)
        grp_c.move_to([(BX["c_u"] + BX["c_w"]) / 2, CYB - 0.57, 0])
        # narration: "1.6 dB on average, and it varies a lot from run to run" -> show the per-run gains
        runs_c = zh("per run: " + " / ".join(f"{g:+.1f}" for g in SEED_GAINS_CTRL) + " dB", FS_SMALL - 3, DIM)
        # align baselines with the left label: first glyph "T" bottom = baseline (bbox bottoms differ: descender "y")
        grp_c.shift(UP * (grp_h[0].get_bottom()[1] - grp_c[0].get_bottom()[1]))
        runs_c.next_to(grp_c, DOWN, buff=0.16)
        c1 = VGroup(zh("The mechanism is real,", FS_BODY - 4, WHITE, weight=BOLD),
                    zh("but only when samples", FS_BODY - 4, HL, weight=BOLD),
                    zh("differ in importance", FS_BODY - 4, HL, weight=BOLD)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        c2 = VGroup(zh("When every pixel matters", FS_BODY - 4, WHITE, weight=BOLD),
                    zh("equally, a collision", FS_BODY - 4, SRC_RED, weight=BOLD),
                    zh("is simply a loss", FS_BODY - 4, SRC_RED, weight=BOLD)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        cards = VGroup()
        for c, col in ((c1, HL), (c2, SRC_RED)):
            bg = SurroundingRectangle(c, buff=0.25, corner_radius=0.12, color=col, stroke_width=2)
            cards.add(VGroup(bg, c))
        cards.arrange(DOWN, buff=0.4, aligned_edge=LEFT)
        cards.move_to([SAFE_LEFT + cards.width / 2 + 0.05, 0.1, 0])
        img_grp = Group(img9, img9_fr, mid, w_l, w_r, img_cap)

        fo, mn = self.head("s5_10", main=1.0)
        b, v, n = bars9["c_u"]
        b2, v2, n2 = bars9["c_w"]
        self.play(FadeTransform(tag9, tag10), FadeIn(grp_c), GrowFromEdge(b, DOWN), FadeIn(v), FadeIn(n),
                  GrowFromEdge(b2, DOWN), FadeIn(v2), FadeIn(n2), run_time=mn)
        r = self.fit("s5_10", 1.2, 1.4, 1.6, 2.2, 1.6, fill=0.92)
        self.play(Create(gain_c[0]), FadeIn(gain_c[1]), FadeIn(gain_c[2]), FadeIn(runs_c), run_time=r[0])
        self.wait(r[1])
        self.play(FadeOut(img_grp), run_time=r[2] * 0.35)
        self.play(FadeIn(cards[0], shift=RIGHT * 0.15), run_time=r[2] * 0.65)
        self.wait(r[3])
        self.play(FadeIn(cards[1], shift=RIGHT * 0.15), run_time=r[4])
        self.checks("s5_10")

        self.finish()
