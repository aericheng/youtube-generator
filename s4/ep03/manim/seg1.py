"""Segment 1 (opening): Spin around once -> unbounded -> Mip-NeRF 360's three pieces -> budget questions -> our tiny version -> 57% claim
(s01_01 .. s01_07).

    python render.py 1 [--draft]

  s01_01  two turntables of our hero model, side by side: "Looking in" / "Looking out"            [Our experiment, our scene, our renderer]
  s01_02  top-down sketch: a fixed number of samples on one ray, rings at 10x / 100x the object radius, 8 far objects, sky   [Illustration]
  s01_03  card "Unbounded: any direction, any distance" (+ plain citation note)                       [Paper]
  s01_04  title "Mip-NeRF 360" + three cards popping in: contraction / proposal network / distortion loss   [Paper]
  s01_05  an arrow under each card to one budget question                                             [Paper cards; every question line Our reading]
  s01_06  small card "Our version" (tiny field, synthetic scene, our own code)                        [Illustration]
  s01_07  card "Paper's headline: 57% lower MSE vs mip-NeRF - where does it come from? (later)"       [Paper]

Data read at run time (nothing typed in by hand):
  exp/hero/turntable/rgb_*.png, exp/hero/turntable_out/rgb_*.png    (150 + 150 frames, our hero model's renders, ORIGINAL annealing schedule)
  exp/scene.py                                                       (R_OBJ and _far_objects(): the 8 far objects' distance and azimuth;
                                                                      read with ast because scene.py imports torch)
  facts.md section 1.1 / 8.3                                         (the Abstract's three pieces and the "57%" sentence; cross-checked at render time)
Run times come from cue / q / at_word (shares of the sentence); no bare seconds.  Layout checks (gap / dwell) come from common.py;
every on-screen text is dwell_on / dwell_off registered and dwell_report runs at the very end.
"""
import ast
import math
import sys

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ layout (units; frame 14.22 x 8, safe x +-6.4, y -3.04 .. 3.6)
PANEL_H = 4.2                         # each turntable panel (square)
PANEL_CX = (-2.5, 2.5)
PANEL_Y = 0.0
RING_K = 1.5                          # screen radius = RING_K * log10(distance / R_obj): 10x R -> 1.5, 100x R -> 3.0 (not to scale)
CEN = np.array([-3.3, 0.1, 0.0])      # centre of the top-down sketch
RCEN = 0.3                            # drawn radius of the central-objects circle (not to scale)
COL_X = 0.65                          # left edge of the text column right of the sketch
SAMPLE_R = [0.75 + 0.5 * i for i in range(6)]   # six equally spaced samples on the ray (radii chosen to clear both rings by >= 0.25)
CARD_X = (-4.4, 0.0, 4.4)
CARD_W, CARD_H, CARD_Y = 3.9, 0.9, 1.6
SRC_A = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · p.1, p.3–6"
SRC_B = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · p.1"
CARD_NAMES = ["contraction", "proposal network", "distortion loss"]
QUESTIONS = [("Where does space go?", SPACE_C), ("Where do samples go?", SAMPLE_C), ("How is weight spread?", WEIGHT_C)]
# facts.md section 1.1 (p.1, Abstract): the three pieces; section 8.3: the headline 57%
FACT_CHECKS = ["non-linear scene parameterization", "online distillation", "distortion-based regularizer",
               "reduces mean-squared error by 57%"]


# ------------------------------------------------------------------ data
def rel(p):
    return p.relative_to(EXP_DIR).as_posix() if p is not None else None


def load_rgba(path, px):
    im = PILImage.open(path).convert("RGBA")
    if px and im.size != (px, px):
        im = im.resize((px, px), PILImage.LANCZOS)
    return np.ascontiguousarray(np.asarray(im))


def load_hero():
    """File lists of the two turntables (looking in / looking out), through need()."""
    out = {}
    for kind, d in (("in", "hero/turntable"), ("out", "hero/turntable_out")):
        p0 = need(f"{d}/rgb_000.png")
        out[kind] = sorted(p0.parent.glob("rgb_*.png")) if p0 is not None else None
        if out[kind]:
            print(f"[seg1] {d}: {len(out[kind])} rgb frames ({rel(out[kind][0])} .. {rel(out[kind][-1])})")
    if out["in"] and out["out"] and len(out["in"]) != len(out["out"]):
        print(f"MISMATCH turntable frame counts: in {len(out['in'])} != out {len(out['out'])}")
    mp = need("hero/meta.json")
    if mp is not None:
        import json
        m = json.loads(mp.read_text(encoding="utf-8"))
        print(f"[seg1] hero/meta.json: steps={m.get('steps')} res={m.get('resolution')} (nothing from it is shown on screen)")
    return out


def load_far_objects():
    """R_OBJ and the 8 far objects (distance, azimuth) from exp/scene.py.  scene.py imports torch, which this python does not have,
    so only the two constants and _far_objects() are cut out with ast and executed."""
    p = need("scene.py")
    if p is None:
        return None
    tree = ast.parse(p.read_text(encoding="utf-8"))
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("R_OBJ", "GROUND_Z") for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "_far_objects")]
    ns = {"math": math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(p), "exec"), ns)
    r_obj = float(ns["R_OBJ"])
    far = []
    for o in ns["_far_objects"]():
        cx, cy = o["center"][0], o["center"][1]
        far.append(dict(name=o["name"], ratio=math.hypot(cx, cy) / r_obj, az=math.atan2(cy, cx), dist=o["dist"]))
    print(f"[seg1] scene.py: R_OBJ={r_obj}; far objects (distance / R_obj, azimuth deg): " +
          ", ".join(f"{f['name']}: {f['ratio']:.3f} / {math.degrees(f['az']):.1f}" for f in far))
    if abs(far[0]["ratio"] - 10.0) > 1e-6 or abs(far[-1]["ratio"] - 100.0) > 1e-6 or len(far) != 8:
        print(f"MISMATCH far objects do not span 10x..100x R_obj exactly: first {far[0]['ratio']:.4f}, last {far[-1]['ratio']:.4f}, n={len(far)}")
    return far


def check_facts():
    txt = (EP_DIR / "facts.md").read_text(encoding="utf-8")
    for s in FACT_CHECKS:
        if s not in txt:
            print(f"MISMATCH facts.md lacks {s!r}")
    print(f"[seg1] facts.md cross-check: {len(FACT_CHECKS)} strings looked up")


# ------------------------------------------------------------------ small shape helpers
def underline_of(mob, color=WHITE, sw=2.5, buff=0.07):
    return Line(mob.get_corner(DL) + DOWN * buff, mob.get_corner(DR) + DOWN * buff, color=color, stroke_width=sw)


def word_glyphs(line_mob, line_str, word):
    """Glyph sub-group of ``word`` inside a Text (one submobject per non-space character)."""
    k = line_str.index(word)
    a = len(line_str[:k].replace(" ", ""))
    b = a + len(word.replace(" ", ""))
    return line_mob[a:b]


def log_r(ratio):
    return RING_K * math.log10(ratio)


def at_polar(r, az):
    return CEN + r * np.array([math.cos(az), math.sin(az), 0.0])


# ------------------------------------------------------------------ the scene
class Seg1(SegScene):
    SEG = 1

    # ---- dwell bookkeeping
    def reg(self, *mobs, card=False):
        for m in mobs:
            dwell_on(self, m, card=card)

    def unreg(self, *mobs):
        for m in mobs:
            dwell_off(self, m)

    # ---- timing helpers (all derived from the timeline)
    def q(self, sid, frac):
        """A run time as a share of the sentence span (at least two frames)."""
        return max(2 / self.fps, self.span(sid) * frac)

    def word_t(self, sid, phrase):
        """Seconds after the start of ``sid`` where ``phrase`` begins, assuming words are evenly spread over the spoken duration."""
        punct = ".,;:!?“”\"'()"
        words = [w.strip(punct).lower() for w in self.tl.by_id[sid]["en"].split()]
        target = [w.strip(punct).lower() for w in phrase.split()]
        for i in range(len(words)):
            if words[i:i + len(target)] == target:
                return self.dur(sid) * i / len(words)
        print(f"[seg1] note: phrase {phrase!r} not in {sid} text; using the sentence start")
        return 0.0

    def at_word(self, sid, phrase, lead=0.0):
        t = self.rel(sid) + self.word_t(sid, phrase) - lead
        self._wait_frames(int(round(t * self.fps)) - self.cur_frame())

    def at_frac(self, sid, frac):
        t = self.rel(sid) + frac * self.span(sid)
        self._wait_frames(int(round(t * self.fps)) - self.cur_frame())

    # ---- construct
    def construct(self):
        hero = load_hero()
        far = load_far_objects()
        check_facts()
        state = dict(phase=0.0, rate=0.0)
        n_tt = len(hero["in"]) if hero["in"] else 0
        px = min(512, int(round(PANEL_H / config.frame_height * config.pixel_height)))
        cache = {}

        def frame_arr(kind, k):
            key = (kind, k)
            if key not in cache:
                cache[key] = load_rgba(hero[kind][k], px)
            return cache[key]

        def make_panel(kind, cx):
            if hero[kind]:
                img = ImageMobject(frame_arr(kind, 0)).scale_to_fit_height(PANEL_H)
                rim = Rectangle(width=PANEL_H, height=PANEL_H).set_stroke(DIM, 1.5)
                p = Group(img, rim.move_to(img))
                p.img = img
            else:
                p = pending_box(PANEL_H, PANEL_H, f"DATA PENDING hero/{'turntable' if kind == 'in' else 'turntable_out'}")
                p.img = None
            p.move_to([cx, PANEL_Y, 0])
            return p

        panel_in, panel_out = make_panel("in", PANEL_CX[0]), make_panel("out", PANEL_CX[1])
        driver = Mobject()

        def drive(m, dt):
            if state["rate"] <= 0 or not n_tt:
                return
            state["phase"] += state["rate"] * dt
            k = int(state["phase"]) % n_tt
            for kind, p in (("in", panel_in), ("out", panel_out)):
                if p.img is not None:
                    p.img.pixel_array = frame_arr(kind, k)

        driver.add_updater(drive)
        self.add(driver)

        # ============================================================ mobjects that need no clock
        # ---------- s01_01
        tag1 = kind_tag("Our experiment", "our scene, our renderer")
        lab_in = en("Looking in", FS_LABEL, WHITE, weight=BOLD).next_to(panel_in, UP, buff=0.18)
        lab_out = en("Looking out", FS_LABEL, WHITE, weight=BOLD).next_to(panel_out, UP, buff=0.18)
        note = en("original annealing schedule (before our fix)", FS_SMALL, DIM)
        note.move_to([0, PANEL_Y - PANEL_H / 2 - 0.2 - note.height / 2, 0])

        # ---------- s01_02: top-down sketch
        tag2 = kind_tag("Illustration")
        ring10 = DashedVMobject(Circle(radius=log_r(10.0)).move_to(CEN), num_dashes=60, dashed_ratio=0.55).set_stroke(DIM, 2)
        ring100 = DashedVMobject(Circle(radius=log_r(100.0)).move_to(CEN), num_dashes=120, dashed_ratio=0.55).set_stroke(DIM, 2)
        center = Circle(radius=RCEN, stroke_color=TXT, stroke_width=3, fill_color=TXT, fill_opacity=0.2).move_to(CEN)
        lab_center = en("central objects", FS_SMALL, DIM).move_to(CEN + DOWN * 0.62)
        ray_end = log_r(100.0) + 0.75
        ray = Arrow(CEN + RIGHT * RCEN, CEN + RIGHT * ray_end, buff=0, color=TXT, stroke_width=3, tip_length=0.2,
                    max_tip_length_to_length_ratio=0.5)
        samples = VGroup(*[Dot(at_polar(r, 0.0), radius=0.08, color=SAMPLE_C) for r in SAMPLE_R])
        lab_samples = en("a fixed number of samples", FS_LABEL, TXT)
        put_left(lab_samples, COL_X, CEN[1])

        def ring_label(text, r):
            t = en(text, FS_SMALL, WHITE)
            t.move_to(CEN + UP * r)
            bg = BackgroundRectangle(t, color=BG, fill_opacity=1, buff=0.06)
            g = VGroup(bg, t)
            g.set_z_index(6)
            g.txt = t
            return g
        lab10, lab100 = ring_label("10×", log_r(10.0)), ring_label("100×", log_r(100.0))
        dist_txt = en("distances 10–100× the object radius", FS_SMALL, TXT)
        put_left(dist_txt, COL_X, CEN[1] + 2.2)
        scale_txt = en("radius drawn on a log scale: not to scale", FS_SMALL, DIM)
        put_left(scale_txt, COL_X, CEN[1] + 1.72)
        ang_sky = -math.pi / 4
        ring_pt = at_polar(log_r(100.0), ang_sky)
        sky = en("sky: direction only", FS_LABEL, WHITE)
        put_left(sky, COL_X, ring_pt[1])
        leader = Line([ring_pt[0] + 0.22, ring_pt[1], 0], [COL_X - 0.15, ring_pt[1], 0], color=DIM, stroke_width=1.5)
        far_dots = VGroup()
        if far:
            for f in far:
                far_dots.add(Dot(at_polar(log_r(f["ratio"]), f["az"]), radius=0.07, color=TXT))
        sketch = VGroup(ring10, ring100, center, lab_center, ray, samples, lab_samples, lab10, lab100, dist_txt, scale_txt,
                        sky, leader, far_dots)

        # ---------- s01_03: unbounded card
        tag3 = kind_tag("Paper")
        card3 = RoundedRectangle(corner_radius=0.14, width=10.0, height=2.4, stroke_color=DIM, stroke_width=2).move_to([0, 0.55, 0])
        s_body = "any direction, any distance"
        head3 = en("Unbounded:", FS_TITLE, WHITE, weight=BOLD).move_to([0, 1.2, 0])
        body3 = en(s_body, FS_TITLE, TXT).move_to([0, 0.3, 0])
        if len(body3) != len(s_body.replace(" ", "")):
            print(f"MISMATCH body3 glyph count {len(body3)} != {len(s_body.replace(' ', ''))}")
        u_dir = underline_of(word_glyphs(body3, s_body, "any direction"))
        u_dist = underline_of(word_glyphs(body3, s_body, "any distance"))
        note3 = en("Barron et al., arXiv:2111.12077, p.1", FS_SMALL, DIM).move_to([0, -1.15, 0])

        # ---------- s01_04: title + three piece cards
        tag4 = kind_tag("Paper", "p.1, p.3–6")
        src_a = source_tag(SRC_A)
        heading = en("Mip-NeRF 360", FS_TITLE, WHITE, weight=BOLD)
        put_left(heading, SAFE_LEFT, 3.2)
        subtitle = en("Unbounded Anti-Aliased Neural Radiance Fields", FS_SMALL, DIM)
        put_left(subtitle, SAFE_LEFT, 2.62)
        card_frames, card_titles, card_groups = [], [], []
        for x, name in zip(CARD_X, CARD_NAMES):
            fr = RoundedRectangle(corner_radius=0.12, width=CARD_W, height=CARD_H, stroke_color=DIM, stroke_width=2).move_to([x, CARD_Y, 0])
            tt = en(name, FS_LABEL, WHITE, weight=BOLD).move_to([x, CARD_Y, 0])
            card_frames.append(fr)
            card_titles.append(tt)
            card_groups.append(VGroup(fr, tt))

        # ---------- s01_05: budget questions
        arrows, q_lines, q_pills = [], [], []
        card_bottom = CARD_Y - CARD_H / 2
        for x, (txt, col) in zip(CARD_X, QUESTIONS):
            arrows.append(Arrow([x, card_bottom - 0.18, 0], [x, card_bottom - 0.65, 0], buff=0, color=col, stroke_width=5,
                                tip_length=0.2, max_tip_length_to_length_ratio=0.6, max_stroke_width_to_length_ratio=20))
            q_lines.append(en(txt, FS_LABEL, WHITE).move_to([x, 0.2, 0]))
            q_pills.append(pill("Our reading").move_to([x, -0.35, 0]))

        # ---------- s01_06: our version card
        tag6 = pill("Illustration")
        card6 = RoundedRectangle(corner_radius=0.12, width=12.0, height=1.7, stroke_color=DIM, stroke_width=2).move_to([0, -1.6, 0])
        pill6 = pill_inside(tag6, card6, UP, RIGHT, inset=0.3)
        title6 = en("Our version", FS_BODY, WHITE, weight=BOLD)
        put_left(title6, -5.7, -1.14)
        line6a = en("tiny field (ep01 hash grid) · synthetic scene · our own code", FS_LABEL, TXT)
        put_left(line6a, -5.7, -1.69)
        line6b = en("our choice, not the paper's", FS_LABEL, WHITE, weight=BOLD)
        put_left(line6b, -5.7, -2.15)

        # ---------- s01_07: headline card
        tag7 = kind_tag("Paper", "p.1")
        src_b = source_tag(SRC_B)
        card7 = RoundedRectangle(corner_radius=0.14, width=11.0, height=3.0, stroke_color=DIM, stroke_width=2).move_to([0, 0.2, 0])
        l7a = en("Paper's headline:", FS_BODY, WHITE, weight=BOLD).move_to([0, 1.05, 0])
        s7b = "57% lower MSE vs mip-NeRF"
        l7b = en(s7b, FS_TITLE, WHITE, weight=BOLD).move_to([0, 0.2, 0])
        s7c = "— where does it come from? (later)"
        l7c = en(s7c, FS_LABEL, DIM).move_to([0, -0.7, 0])
        for nm, m, s in (("l7b", l7b, s7b), ("l7c", l7c, s7c)):
            if len(m) != len(s.replace(" ", "")):
                print(f"MISMATCH {nm} glyph count {len(m)} != {len(s.replace(' ', ''))}")
        u57 = underline_of(word_glyphs(l7b, s7b, "57%"))
        u_later = underline_of(word_glyphs(l7c, s7c, "(later)"))

        # ============================================================ s01_01  two turntables
        self.cue("s01_01")
        t_in = min(0.5, self.span("s01_01") * 0.1)
        self.play(FadeIn(panel_in), FadeIn(panel_out), FadeIn(lab_in), FadeIn(lab_out), FadeIn(tag1), run_time=t_in)
        self.reg(lab_in, lab_out)
        if n_tt:
            state["rate"] = n_tt / max(self.left("s01_01"), 1e-3)     # one full turn by the start of s01_02
        self.play(FadeIn(note), run_time=self.q("s01_01", 0.07))
        self.reg(note)
        self.check_safe("s01_01")
        chk("s01_01", [("panel in", panel_in), ("panel out", panel_out), ("lab in", lab_in), ("lab out", lab_out),
                       ("note", note), ("tag", tag1)])

        # ============================================================ s01_02  top-down sketch
        self.cue("s01_02")
        state["rate"] = 0.0
        self.unreg(lab_in, lab_out, note)
        self.play(FadeOut(Group(panel_in, panel_out)), FadeOut(lab_in), FadeOut(lab_out), FadeOut(note), FadeOut(tag1),
                  run_time=self.q("s01_02", 0.05))
        self.play(FadeIn(tag2), FadeIn(center), Create(ray), LaggedStart(*[FadeIn(d, scale=0.4) for d in samples], lag_ratio=0.3),
                  run_time=self.q("s01_02", 0.10))
        self.at_word("s01_02", "a fixed number", lead=0.4)
        self.play(FadeIn(lab_samples, shift=RIGHT * 0.2), FadeIn(lab_center), run_time=self.q("s01_02", 0.045))
        self.reg(lab_samples, lab_center)
        self.play(LaggedStart(*[Indicate(d, color=WHITE, scale_factor=1.6) for d in samples], lag_ratio=0.3),
                  run_time=self.q("s01_02", 0.17))
        self.at_word("s01_02", "yet must cover", lead=1.2)
        self.play(Create(ring10), Create(ring100), FadeIn(lab10), FadeIn(lab100), FadeIn(dist_txt), FadeIn(scale_txt),
                  FadeIn(sky), Create(leader), run_time=self.q("s01_02", 0.09))
        self.reg(lab10.txt, lab100.txt, dist_txt, scale_txt, sky)
        if far:
            self.play(LaggedStart(*[FadeIn(d, scale=0.4) for d in far_dots], lag_ratio=0.25), run_time=self.q("s01_02", 0.12))
            self.play(LaggedStart(*[Indicate(d, color=WHITE, scale_factor=1.8) for d in far_dots], lag_ratio=0.2),
                      run_time=self.q("s01_02", 0.18))
        self.check_safe("s01_02")
        chk("s01_02 rings", [("ring10", ring10), ("ring100", ring100), ("samples", samples), ("center", center),
                             ("lab center", lab_center)])
        chk("s01_02 ring labels", [("lab10", lab10), ("lab100", lab100), ("samples", samples), ("center", center),
                                   ("lab center", lab_center), ("dist txt", dist_txt)])
        chk("s01_02 label on ring", [("ring10", ring10), ("lab10", lab10)], m=0.06,
            allow="the label sits ON its ring by design (opaque back plate hides the dashes under it)")
        chk("s01_02 label on ring b", [("ring100", ring100), ("lab100", lab100)], m=0.06,
            allow="the label sits ON its ring by design (opaque back plate hides the dashes under it)")
        # gap() now measures the Arrow shaft: the ray starts on the central circle, crosses both rings and carries the red
        # samples by design (waived pair by pair); everything else is still checked against the ray without a waiver
        for nm_, m_ in (("center", center), ("ring10", ring10), ("ring100", ring100), ("samples", samples)):
            chk(f"s01_02 ray x {nm_}", [("ray", ray), (nm_, m_)],
                allow="the ray starts on the central circle, crosses both rings and carries the samples by design")
        chk("s01_02 ray vs text", [("ray", ray), ("lab10", lab10), ("lab100", lab100), ("lab center", lab_center), ("dist txt", dist_txt),
                                   ("scale txt", scale_txt), ("lab samples", lab_samples), ("sky", sky), ("leader", leader), ("tag", tag2)])
        chk("s01_02 text", [("lab samples", lab_samples), ("dist txt", dist_txt), ("scale txt", scale_txt), ("sky", sky),
                            ("leader", leader), ("ring100", ring100), ("tag", tag2)])
        if far:
            mid = VGroup(*far_dots[1:-1])        # k = 0 and 7 sit ON their ring on purpose (spec: first and last exactly on the rings)
            chk("s01_02 far 1-6", [("far 1-6", mid), ("ring10", ring10), ("ring100", ring100), ("samples", samples),
                                   ("center", center), ("lab center", lab_center), ("sky", sky), ("leader", leader),
                                   ("dist txt", dist_txt)])
            chk("s01_02 ray vs far dots", [("ray", ray), ("far 0", far_dots[0]), ("far 1-6", mid), ("far 7", far_dots[-1])])
            chk("s01_02 far 1-6 labels", [("far 1-6", mid), ("lab10", lab10), ("lab100", lab100)])
            chk("s01_02 far0", [("far 0", far_dots[0]), ("ring100", ring100), ("samples", samples), ("lab10", lab10),
                                ("far 1-6", mid)])
            chk("s01_02 far0 lab100", [("far 0", far_dots[0]), ("lab100", lab100)])
            chk("s01_02 far7", [("far 7", far_dots[-1]), ("ring10", ring10), ("samples", samples),
                                ("leader", leader), ("sky", sky), ("lab100", lab100), ("far 1-6", mid)])
            print("[layout] far object 0 sits on the 10x ring and far object 7 on the 100x ring on purpose (spec); their own ring is not measured")

        # ============================================================ s01_03  Unbounded card
        self.cue("s01_03")
        self.unreg(lab_samples, lab_center, lab10.txt, lab100.txt, dist_txt, scale_txt, sky)
        self.play(FadeOut(sketch), FadeOut(tag2), run_time=self.q("s01_03", 0.07))
        self.play(FadeIn(tag3), FadeIn(card3), FadeIn(head3), FadeIn(body3), FadeIn(note3), run_time=self.q("s01_03", 0.09))
        self.reg(head3, body3, card=True)
        self.reg(note3)
        self.at_word("s01_03", "direction", lead=0.2)
        self.play(Create(u_dir), run_time=self.q("s01_03", 0.06))
        self.at_word("s01_03", "at any distance", lead=0.2)
        self.play(Create(u_dist), run_time=self.q("s01_03", 0.06))
        self.check_safe("s01_03")
        chk("s01_03", [("card", card3), ("head", head3), ("body", body3), ("note", note3), ("tag", tag3)])
        chk("s01_03 underlines", [("u dir", u_dir), ("u dist", u_dist), ("head", head3), ("card", card3)])
        chk("s01_03 u own", [("u dir", u_dir), ("u dist", u_dist), ("body", body3)], m=0.06,
            allow="an underline sits 0.07 below its own words by design")

        # ============================================================ s01_04  Mip-NeRF 360 + three cards
        self.cue("s01_04")
        self.unreg(head3, body3, note3)
        self.play(FadeOut(VGroup(card3, head3, body3, note3, u_dir, u_dist)), FadeOut(tag3), run_time=self.q("s01_04", 0.06))
        self.play(FadeIn(heading, shift=RIGHT * 0.2), FadeIn(subtitle), FadeIn(tag4), FadeIn(src_a), run_time=self.q("s01_04", 0.08))
        self.reg(heading, subtitle)
        self.at_word("s01_04", "three pieces", lead=0.3)
        for g, tt in zip(card_groups, card_titles):
            self.play(FadeIn(g, scale=0.85), run_time=self.q("s01_04", 0.055))
            self.reg(tt)
        self.check_safe("s01_04")
        chk("s01_04 head", [("heading", heading), ("subtitle", subtitle), ("tag", tag4), ("card0", card_frames[0]),
                            ("card1", card_frames[1]), ("card2", card_frames[2]), ("src", src_a)])
        chk("s01_04 cards", [("card0", card_frames[0]), ("card1", card_frames[1]), ("card2", card_frames[2])])
        chk("s01_04 titles", [(f"title{i}", t) for i, t in enumerate(card_titles)] +
            [(f"card{i}", f) for i, f in enumerate(card_frames)], m=MIN_GAP)

        # ============================================================ s01_05  budget questions
        self.cue("s01_05")
        self.play(*[GrowArrow(a) for a in arrows], run_time=self.q("s01_05", 0.07))
        for i, (a_word, line, pl) in enumerate(zip(("where does space", "where do samples", "how is weight"), q_lines, q_pills)):
            self.at_word("s01_05", a_word, lead=0.3)
            self.play(FadeIn(line, shift=DOWN * 0.1), FadeIn(pl), run_time=self.q("s01_05", 0.06))
            self.reg(line, pl)
        self.check_safe("s01_05")
        for i in range(3):
            chk(f"s01_05 col{i}", [("card", card_frames[i]), ("arrow", arrows[i]), ("line", q_lines[i]), ("pill", q_pills[i])])
        chk("s01_05 lines", [(f"line{i}", q_lines[i]) for i in range(3)] + [(f"pill{i}", q_pills[i]) for i in range(3)])
        chk("s01_05 tag", [("tag", tag4), ("src", src_a), ("pill2", q_pills[2]), ("heading", heading)])

        # ============================================================ s01_06  our version
        self.cue("s01_06")
        self.play(FadeIn(card6), FadeIn(pill6), FadeIn(title6), FadeIn(line6a), FadeIn(line6b), run_time=self.q("s01_06", 0.1))
        self.reg(title6, line6a, line6b, pill6, card=True)
        self.at_word("s01_06", "tested each", lead=0.2)
        for fr in card_frames:
            self.play(fr.animate.set_stroke(WHITE, 4), run_time=self.q("s01_06", 0.03))
            self.play(fr.animate.set_stroke(DIM, 2), run_time=self.q("s01_06", 0.03))
        self.check_safe("s01_06")
        chk("s01_06 card", [("card", card6), ("pill", pill6), ("title", title6), ("line a", line6a), ("line b", line6b),
                            ("pill0", q_pills[0]), ("pill1", q_pills[1]), ("pill2", q_pills[2]), ("src", src_a)])
        chk("s01_06 inside frame", [("frame", card6), ("title", title6), ("line a", line6a), ("line b", line6b)])
        chk("s01_06 rows", [("pill pill", pill6), ("line a", line6a), ("title", title6), ("line b", line6b)])
        chk("s01_06 cards white", [("card0", card_frames[0]), ("arrow0", arrows[0]), ("card1", card_frames[1]), ("arrow1", arrows[1]),
                                   ("card2", card_frames[2]), ("arrow2", arrows[2])], m=MIN_GAP + 0.03)

        # ============================================================ s01_07  headline card
        self.cue("s01_07")
        self.unreg(heading, subtitle, *card_titles, *q_lines, *q_pills, title6, line6a, line6b, pill6)
        old = VGroup(heading, subtitle, *card_groups, *arrows, *q_lines, *q_pills, card6, pill6, title6, line6a, line6b)
        self.play(FadeOut(old), FadeOut(tag4), FadeOut(src_a), run_time=self.q("s01_07", 0.06))
        self.play(FadeIn(tag7), FadeIn(src_b), FadeIn(card7), FadeIn(l7a), FadeIn(l7b), FadeIn(l7c), run_time=self.q("s01_07", 0.08))
        self.reg(l7a, l7b, l7c, card=True)
        self.at_word("s01_07", "57%", lead=0.2)
        self.play(Create(u57), run_time=self.q("s01_07", 0.05))
        self.at_word("s01_07", "near the end", lead=0.3)
        self.play(Create(u_later), run_time=self.q("s01_07", 0.05))
        self.check_safe("s01_07")
        chk("s01_07", [("card", card7), ("l7a", l7a), ("l7b", l7b), ("l7c", l7c), ("tag", tag7), ("src", src_b)])
        chk("s01_07 underlines", [("u57", u57), ("u later", u_later), ("l7a", l7a), ("card", card7)])
        chk("s01_07 u57 / l7c", [("u57", u57), ("l7c", l7c)])
        chk("s01_07 u later / l7b", [("u later", u_later), ("l7b", l7b)])
        chk("s01_07 u own", [("u57", u57), ("l7b", l7b)], m=0.06, allow="an underline sits 0.07 below its own word by design")
        chk("s01_07 u own later", [("u later", u_later), ("l7c", l7c)], m=0.06, allow="an underline sits 0.07 below its own word by design")

        driver.clear_updaters()
        self.finish()
        dwell_report(self)
