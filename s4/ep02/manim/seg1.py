"""Segment 1 (hook): s1_01 .. s1_06.

    python render.py 1 [--draft]

s1_01  photo wall: 16 of our 100 training photos (hero/trainviews/, SPEC.md hero) pop in
s1_02  the photos fly to their real camera positions (oblique view of our dataset's camera dome);
       cards "Known: where each camera was" / "Not given: any 3D shape"
s1_03  correction card: episode 1's last sentence ("... from a handful of photos"), "a handful" -> "100"
s1_04  turntable of the hero model: new views (rgb_*.png) next to its med depth (depth_*.png)
s1_05  turntable shrinks; two equal timing cards, NeRF (p.9) and Instant-NGP (Table 2, p.10), as reported
s1_06  this episode's three topics + 8 training-progress frames (hero/progress/)

Every input goes through need(); nothing is read at import time.  Until the hero run exists the
photo wall uses the 800 x 800 training photos of the same 16 views (data800/, FALLBACK) and the
turntable / progress frames are DATA PENDING boxes.  Every run time comes from cue / fit / span /
left / dur or from word positions inside the timeline sentence text (no fixed seconds).
"""
import json
import sys

from common import *  # noqa: F401,F403

# ------------------------------------------------------------------ constants (no file access here)
N_THUMBS = 16                                   # SPEC.md hero: 16 training thumbnails
THUMB_PX = 200                                  # experiments.stage_hero thumbnail size (cameras.json thumbnail_px)
SPEC_PROGRESS = (0, 10, 30, 100, 300, 1000, 3000)   # SPEC.md hero progress steps (+ the final step)
EP1_QUOTE = "it rebuilds a scene from a handful of photos."   # tail of ep01 script.json s9_02 (checked at render)
STRUCK = "a handful"

# paper statements shown on the timing cards; cross-checked against facts.md at render time
NERF_TIME = "about 1–2 days · one V100"
NERF_ITERS = "100–300k iterations"
NGP_TIME = "seconds to minutes"
NGP_ROWS = "Table 2 lists 1 s, 5 s, 15 s, 1 min, 5 min"
NGP_GPU = ("GPU not stated in Table 2;", "elsewhere: our RTX 3090 (p.5)")   # NGP p.5 Fig. 4/5 ("our RTX 3090 GPU"), p.6, p.10 ("single" only on p.10)
SCENE_BOX = 1.0                                 # exp/nerf.py aabb_near_far: rays are cut to the box [-1, 1]^3
FACT_CHECKS = ["(about 1–2 days)", "100–300k iterations", "single NVIDIA V100",
               "| Ours: Hash (1 s) |", "| Ours: Hash (5 s) |", "| Ours: Hash (15 s) |",
               "| Ours: Hash (1 min) |", "| Ours: Hash (5 min) |", "Table 2 與 Fig. 2 的 caption 沒重寫 GPU 型號",
               "| 100 | 200 | 800 × 800 |", "Fig. 4、Fig. 5 caption (NGP p.5) 有寫"]

# turbo colour map, polynomial approximation (Mikhailov 2019); the depth PNGs use matplotlib's
# turbo (exp/README.md item 5), which this matches to within a few percent per channel
_TR4, _TR2 = (0.13572138, 4.61539260, -42.66032258, 132.13108234), (-152.94239396, 59.28637943)
_TG4, _TG2 = (0.09140261, 2.19418839, 4.84296658, -14.18503333), (4.27729857, 2.82956604)
_TB4, _TB2 = (0.10667330, 12.64194608, -60.58204836, 110.36276771), (-89.90310912, 27.34824973)

# layout (scene units; safe area x [-6.4, 6.4], y [-3.04, 3.6])
WALL_CELL, WALL_GAP, WALL_C = 1.1, 0.08, np.array([0.0, 0.2, 0.0])
DOME_C, DOME_R, DOME_EL = np.array([-3.85, -0.75, 0.0]), 2.3, 22.0
COL_X = -0.95                                   # left edge of the s1_02 text column
TT_H0, TT_C0 = 3.9, (np.array([-2.45, 0.05, 0.0]), np.array([2.45, 0.05, 0.0]))
BAR_Y = -2.1
TT_H1, TT_C1 = 2.1, (np.array([-0.3, 2.15, 0.0]), np.array([2.0, 2.15, 0.0]))
CARD_W, CARD_H, CARD_Y, CARD_DX = 5.9, 2.55, -0.74, 3.1
PROG_CELL, PROG_GAP, PROG_Y = 1.42, 0.14, -0.15

PUNCT = ".,;:!?“”\"'()"


def turbo(x):
    x = np.clip(np.asarray(x, dtype=float), 0, 1)
    v4 = np.stack([np.ones_like(x), x, x ** 2, x ** 3], -1)
    v2 = np.stack([x ** 4, x ** 5], -1)
    rgb = np.stack([v4 @ np.array(a) + v2 @ np.array(b) for a, b in ((_TR4, _TR2), (_TG4, _TG2), (_TB4, _TB2))], -1)
    return np.clip(rgb, 0, 1)


def fps_order(dirs, k, start=0):
    """Greedy farthest-point order on camera directions (same rule as exp/experiments.fps_order)."""
    chosen = [start]
    dmin = np.arccos(np.clip(dirs @ dirs[start], -1, 1))
    while len(chosen) < k:
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.arccos(np.clip(dirs @ dirs[j], -1, 1)))
    return chosen


def load_rgba(path, px):
    im = PILImage.open(path).convert("RGBA")
    if px and im.size != (px, px):
        im = im.resize((px, px), PILImage.LANCZOS)
    return np.ascontiguousarray(np.asarray(im))


def rel(p):
    return p.relative_to(EXP_DIR).as_posix() if p is not None else None


def load_inputs():
    """Everything the scene reads, through need().  Called from construct() only."""
    D = {}
    tf_path = need("data800/transforms.json")
    tf = json.loads(tf_path.read_text(encoding="utf-8"))
    frames = tf["frames"]["train"]
    D["all_pos"] = np.array([np.array(f["c2w"])[:3, 3] for f in frames])
    D["radius"] = float(tf["camera"]["radius"])
    print(f"[seg1] data800/transforms.json: {len(frames)} training cameras, radius {D['radius']}, "
          f"elevation band {tf['camera']['el_min_deg']}–{tf['camera']['el_max_deg']} deg")

    # the 16 photos: hero/trainviews (SPEC hero); selection rule = greedy farthest-point order from view 0
    dirs = D["all_pos"] / np.linalg.norm(D["all_pos"], axis=1, keepdims=True)
    sel = sorted(fps_order(dirs, N_THUMBS, 0))
    cam_path = need("hero/trainviews/cameras.json", fallback="data800/transforms.json")
    cams = []
    if cam_path is not None and cam_path.name == "cameras.json":
        cj = json.loads(cam_path.read_text(encoding="utf-8"))
        hero_sel = [int(c["train_view"]) for c in cj["cameras"]]
        if sorted(hero_sel) != sel:
            print(f"MISMATCH hero/trainviews/cameras.json views {hero_sel} != farthest-point selection {sel}")
        for c in cj["cameras"]:
            cams.append(dict(view=int(c["train_view"]), pos=np.array(c["position"], float),
                             fwd=np.array(c["forward"], float), img=need(f"hero/trainviews/{c['file']}")))
        D["focal_note"] = f"focal {cj['focal_px']:.0f} px"
    else:
        for k in sel:
            M = np.array(frames[k]["c2w"])
            img = need(f"hero/trainviews/train{k:03d}.png", fallback=f"data800/{frames[k]['rgb']}")
            cams.append(dict(view=k, pos=M[:3, 3], fwd=-M[:3, 2], img=img))
        D["focal_note"] = f"focal {tf['focal']:.0f} px"
    D["cams"] = cams
    print(f"[seg1] photo wall: training views {[c['view'] for c in cams]} "
          f"(files: {[rel(c['img']) for c in cams[:2]]} ...)")

    # hero meta (depth colour range, steps, turntable frame count)
    mp = need("hero/meta.json")
    D["meta"] = json.loads(mp.read_text(encoding="utf-8")) if mp is not None else None
    meta = D["meta"]
    if meta:
        print(f"[seg1] hero/meta.json: depth_vmin={meta['depth_vmin']} depth_vmax={meta['depth_vmax']} "
              f"steps={meta['steps']} progress_steps={meta.get('progress_steps')}")

    # turntable: rgb_###.png and depth_###.png, same frame count (150 in SPEC)
    D["tt"] = None
    r0, d0 = need("hero/turntable/rgb_000.png"), need("hero/turntable/depth_000.png")
    if r0 is not None and d0 is not None:
        n = int(meta["turntable"]["frames"]) if meta and "turntable" in meta else \
            len(list((EXP_DIR / "hero" / "turntable").glob("rgb_*.png")))
        rgb = [r0] + [need(f"hero/turntable/rgb_{k:03d}.png") for k in range(1, n)]
        dep = [d0] + [need(f"hero/turntable/depth_{k:03d}.png") for k in range(1, n)]
        if all(rgb) and all(dep):
            D["tt"] = (rgb, dep)
            print(f"[seg1] turntable: {n} rgb + {n} depth frames")
    # angle between each turntable camera and the nearest training camera (unit position vectors)
    D["tt_angle"] = None
    pp = need("hero/turntable/poses.json")
    if pp is not None:
        T = np.array([np.array(m)[:3, 3] for m in json.loads(pp.read_text(encoding="utf-8"))["c2w"]])
        T = T / np.linalg.norm(T, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip(T @ dirs.T, -1, 1))).min(axis=1)
        D["tt_angle"] = (float(np.median(ang)), float(ang.min()))
        print(f"[seg1] turntable vs nearest training camera: median {np.median(ang):.3f} deg, "
              f"min {ang.min():.3f} deg, frame 0 {ang[0]:.3f} deg ({len(ang)} frames)")

    # progress row: step{N}.png for the SPEC steps + final.png
    if meta and meta.get("progress_steps"):
        steps = [int(s) for s in meta["progress_steps"]]
        final = int(meta["steps"])
        D["prog"] = [(s, need("hero/progress/final.png" if s == final else f"hero/progress/step{s}.png"),
                      s == final) for s in steps]
    else:
        D["prog"] = [(s, need(f"hero/progress/step{s}.png"), False) for s in SPEC_PROGRESS]
        D["prog"].append((None, need("hero/progress/final.png"), True))
    print(f"[seg1] progress cells: {[(s, rel(p)) for s, p, _ in D['prog']]}")

    # episode-1 quote and paper numbers: cross-checks
    ep1 = json.loads((EP_DIR.parent / "ep01" / "script.json").read_text(encoding="utf-8"))
    ep1_rows = ep1 if isinstance(ep1, list) else ep1.get("sentences", [])
    s9 = next((r for r in ep1_rows if r.get("id") == "s9_02"), None)
    if s9 is None or EP1_QUOTE not in s9["en"]:
        print(f"MISMATCH episode-1 quote not found in ep01/script.json s9_02: {EP1_QUOTE!r}")
    else:
        print(f"[seg1] ep01 s9_02: {s9['en']!r}")
    facts = (EP_DIR / "facts.md").read_text(encoding="utf-8")
    for s in FACT_CHECKS:
        if s not in facts:
            print(f"MISMATCH facts.md lacks {s!r}")
    print(f"[seg1] facts.md cross-check: {len(FACT_CHECKS)} strings looked up")
    return D


# ------------------------------------------------------------------ mobjects
def camera_tri(length=0.26, width=0.17):
    t = Polygon(UP, DL, DR).set_stroke(WHITE, 1.5).set_fill(GREY_A, 1)
    t.tri_len, t.tri_w = length, width
    return t


def crossed_cube(s=0.6):
    off = np.array([0.22 * s, 0.22 * s, 0])
    front = Square(s)
    back = Square(s).shift(off)
    edges = VGroup(*[Line(front.get_vertices()[i], back.get_vertices()[i]) for i in range(4)])
    cube = VGroup(back, edges, front).set_stroke(DIM, 2)
    x = VGroup(Line(cube.get_corner(UL), cube.get_corner(DR)), Line(cube.get_corner(DL), cube.get_corner(UR)))
    x.set_stroke(WHITE, 4)
    return VGroup(cube, x)


def colorbar(width, height):
    xs = np.linspace(0, 1, 256)
    rgb = (turbo(xs) * 255 + 0.5).astype(np.uint8)
    arr = np.concatenate([np.repeat(rgb[None], 4, axis=0), np.full((4, 256, 1), 255, np.uint8)], axis=2)
    bar = ImageMobject(np.ascontiguousarray(arr))
    bar.stretch_to_fit_width(width).stretch_to_fit_height(height)
    return bar


class Dome:
    """Oblique view of the camera hemisphere: world z is up; the view is rotated by phi about z
    and tilted by DOME_EL degrees.  P(p) -> screen point, depth(p) in [-1, 1] (1 = far side)."""

    def __init__(self, radius):
        self.r = radius
        self.s = DOME_R / radius
        self.phi = 0.0
        self.e = np.radians(DOME_EL)

    def _rot(self, p):
        c, s = np.cos(np.radians(self.phi)), np.sin(np.radians(self.phi))
        return p[0] * c + p[1] * s, -p[0] * s + p[1] * c, p[2]

    def P(self, p):
        x, y, z = self._rot(p)
        return DOME_C + self.s * np.array([x, z * np.cos(self.e) + y * np.sin(self.e), 0.0])

    def depth(self, p):
        return self._rot(p)[1] / self.r

    def place_tri(self, tri, pos, fwd):
        a = self.P(pos)
        u = self.P(pos + 0.5 * fwd) - a
        u = u / max(np.linalg.norm(u), 1e-6)
        n = np.array([-u[1], u[0], 0.0])
        L, W = tri.tri_len, tri.tri_w
        tri.set_points_as_corners([a + 0.6 * L * u, a - 0.4 * L * u + W / 2 * n,
                                   a - 0.4 * L * u - W / 2 * n, a + 0.6 * L * u])
        op = 1.0 - 0.55 * (self.depth(pos) + 1) / 2
        tri.set_fill(GREY_A, op).set_stroke(WHITE, 1.5, opacity=op)


# ------------------------------------------------------------------ scene
class Seg1(SegScene):
    SEG = 1

    # -------- timing helpers (all derived from the timeline)
    def word_t(self, sid, phrase):
        """Seconds after the start of ``sid`` where ``phrase`` begins, assuming words are evenly spread
        over the spoken duration (``dur``).  Unknown phrase -> 0."""
        words = [w.strip(PUNCT).lower() for w in self.tl.by_id[sid]["en"].split()]
        target = [w.strip(PUNCT).lower() for w in phrase.split()]
        for i in range(len(words)):
            if words[i:i + len(target)] == target:
                return self.dur(sid) * i / len(words)
        print(f"[seg1] note: phrase {phrase!r} not in {sid} text; using the sentence start")
        return 0.0

    def at(self, sid, phrase):
        """Wait (if needed) until ``phrase`` of sentence ``sid`` is spoken."""
        t = self.rel(sid) + self.word_t(sid, phrase)
        self._wait_frames(int(round(t * self.fps)) - self.cur_frame())

    def q(self, sid, frac):
        """A short run time as a fraction of the sentence span."""
        return max(2 / self.fps, self.span(sid) * frac)

    def until(self, sid, phrase, fill=0.9):
        """Run time that ends ``fill`` of the way to ``phrase`` (at least two frames)."""
        t = self.rel(sid) + self.word_t(sid, phrase) - self.now()
        return max(2 / self.fps, t * fill)

    # -------- construct
    def construct(self):
        sys.stdout.reconfigure(encoding="utf-8")
        D = load_inputs()
        state = dict(phi=0.0, phi_rate=0.0, phase=0.0, rate=0.0)
        driver = Mobject()

        def drive(m, dt):
            state["phi"] += state["phi_rate"] * dt
            state["phase"] += state["rate"] * dt

        driver.add_updater(drive)
        self.add(driver)

        # ============================================================ s1_01  photo wall
        self.cue("s1_01")
        tag = kind_tag("Our experiment", "our scene")
        title = en("100 photos + camera poses", FS_TITLE, WHITE, weight=BOLD)
        title.move_to([SAFE_LEFT + title.width / 2, SAFE_TOP - title.height / 2, 0])
        thumbs = []
        for i, c in enumerate(D["cams"]):
            if c["img"] is not None:
                m = ImageMobject(load_rgba(c["img"], THUMB_PX)).scale_to_fit_height(WALL_CELL)
            else:
                m = pending_box(WALL_CELL, WALL_CELL, "PENDING")
            r_, c_ = divmod(i, 4)
            m.move_to(WALL_C + np.array([(c_ - 1.5) * (WALL_CELL + WALL_GAP), (1.5 - r_) * (WALL_CELL + WALL_GAP), 0]))
            thumbs.append(m)
        wall_box = VGroup(*[Rectangle(width=WALL_CELL, height=WALL_CELL).move_to(t) for t in thumbs])
        shown = en("16 of 100 shown", FS_SMALL, DIM)
        shown.next_to(wall_box, DOWN, buff=0.14).align_to(wall_box, RIGHT)
        showcase = en("showcase model: 800 × 800 photos", FS_SMALL, DIM)
        showcase.next_to(shown, DOWN, buff=0.14).set_x(0)
        a, b = self.fit("s1_01", 3.3, 0.5)
        pops = LaggedStart(*[FadeIn(t, scale=0.6) for t in thumbs], lag_ratio=0.25, run_time=3.3)
        self.play(AnimationGroup(FadeIn(title, run_time=0.5), FadeIn(tag, run_time=0.5),
                                 FadeIn(showcase, run_time=0.9), pops), run_time=a)
        self.play(FadeIn(shown), run_time=b)
        self.check_safe("s1_01")
        overlaps("s1_01", [("title", title), ("tag", tag), ("wall", wall_box), ("shown", shown),
                           ("showcase", showcase)])

        # ============================================================ s1_02  cameras fly to their positions
        self.cue("s1_02")
        dome = Dome(D["radius"])
        ground = DashedVMobject(Ellipse(width=2 * DOME_R, height=2 * DOME_R * np.sin(dome.e)),
                                num_dashes=60).set_stroke(DIM, SW_THIN).move_to(DOME_C)
        arc = DashedVMobject(Arc(radius=DOME_R, start_angle=0, angle=PI), num_dashes=40).set_stroke(DIM, SW_THIN)
        arc.move_to(DOME_C + np.array([0, DOME_R / 2, 0]))
        centre = Dot(DOME_C, radius=0.06, color=GREY_A)
        _lab = en("scene", FS_SMALL, DIM).next_to(centre, DOWN, buff=0.1)
        centre_lab = VGroup(BackgroundRectangle(_lab, color=BG, fill_opacity=1, buff=0.05), _lab)
        centre_lab.set_z_index(6)                       # camera triangles pass behind the label
        corners = [np.array([x, y, z]) * SCENE_BOX for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        edge_ix = [(i, j) for i in range(8) for j in range(i + 1, 8)
                   if np.sum(np.abs(corners[i] - corners[j]) > 1e-9) == 1]
        box3d = VGroup(*[Line(dome.P(corners[i]), dome.P(corners[j])) for i, j in edge_ix])
        box3d.set_stroke(GREY_B, 1.5, opacity=0.55).set_z_index(-1)
        tris = [camera_tri() for _ in D["cams"]]
        for t, c in zip(tris, D["cams"]):
            dome.place_tri(t, c["pos"], c["fwd"])
        sel_views = {c["view"] for c in D["cams"]}
        others = [p for k, p in enumerate(D["all_pos"]) if k not in sel_views]
        dots = VGroup(*[Dot(dome.P(p), radius=0.035, color=DIM) for p in others])
        caption = VGroup(en("camera positions from our dataset", FS_SMALL, DIM),
                         en("triangles = the 16 photos", FS_SMALL, DIM)).arrange(DOWN, buff=0.08)
        caption.move_to([DOME_C[0], DOME_C[1] - DOME_R * np.sin(dome.e) - 0.25 - caption.height / 2, 0])
        src2 = source_tag("NeRF arXiv:2003.08934 · Abstract, p.1; §5.3, p.9")

        t_fly, t_swap = self.q("s1_02", 0.24), self.q("s1_02", 0.08)
        flights = [t.animate.scale_to_fit_height(0.3).move_to(dome.P(c["pos"])) for t, c in zip(thumbs, D["cams"])]
        self.play(AnimationGroup(LaggedStart(*flights, lag_ratio=0.06, run_time=1.0),
                                 Create(ground, run_time=0.6), Create(arc, run_time=0.6),
                                 FadeIn(centre, run_time=0.4), FadeIn(centre_lab, run_time=0.4)), run_time=t_fly)
        self.play(*[FadeOut(t) for t in thumbs], *[FadeIn(t) for t in tris],
                  LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.02),
                  FadeOut(shown), FadeOut(showcase), FadeIn(caption), run_time=t_swap)

        def upd_tri(c):
            def f(m):
                dome.phi = state["phi"]
                dome.place_tri(m, c["pos"], c["fwd"])
            return f

        def upd_box(g):
            dome.phi = state["phi"]
            for ln, (i, j) in zip(g, edge_ix):
                ln.put_start_and_end_on(dome.P(corners[i]), dome.P(corners[j]))

        def upd_dots(g):
            dome.phi = state["phi"]
            for d, p in zip(g, others):
                d.move_to(dome.P(p))
                d.set_opacity(1.0 - 0.55 * (dome.depth(p) + 1) / 2)

        for t, c in zip(tris, D["cams"]):
            t.add_updater(upd_tri(c))
        dots.add_updater(upd_dots)
        box3d.add_updater(upd_box)
        state["phi_rate"] = 25.0 / max(self.left("s1_02"), 1e-3)    # 25 deg of turn over the rest of s1_02

        known = en("Known: where each camera was", FS_BODY, TXT, t2c={"Known:": WHITE}, t2w={"Known:": BOLD})
        known.move_to([COL_X + known.width / 2, 1.75, 0])
        items = en("position · direction · focal length", FS_LABEL, TXT)
        items.next_to(known, DOWN, buff=0.22).align_to(known, LEFT).shift(RIGHT * 0.3)
        bounds = en("Known: the scene bounds (a box)", FS_BODY, TXT, t2c={"Known:": WHITE}, t2w={"Known:": BOLD})
        bounds.move_to([COL_X + bounds.width / 2, 0.55, 0])        # its own entry at the header indent, not a sub-item of the camera
        notgiven = en("Not given: any 3D shape", FS_BODY, TXT, t2c={"Not given:": WHITE},
                      t2w={"Not given:": BOLD})
        notgiven.move_to([COL_X + notgiven.width / 2, -0.15, 0])
        cube = crossed_cube().next_to(notgiven, RIGHT, buff=0.35)
        self.at("s1_02", "each camera's")
        self.play(FadeIn(known, shift=0.15 * LEFT), FadeIn(src2), run_time=self.q("s1_02", 0.07))
        self.at("s1_02", "position")
        self.play(FadeIn(items, shift=0.15 * LEFT), run_time=self.q("s1_02", 0.07))
        self.at("s1_02", "a box around")
        self.play(FadeIn(bounds, shift=0.15 * LEFT), Create(box3d), run_time=self.q("s1_02", 0.07))
        self.at("s1_02", "No 3D model")
        self.play(FadeIn(notgiven, shift=0.15 * LEFT), FadeIn(cube[0]), run_time=self.q("s1_02", 0.07))
        self.play(Create(cube[1]), run_time=self.q("s1_02", 0.05))
        self.check_safe("s1_02")
        overlaps("s1_02", [("title", title), ("tag", tag), ("dome", VGroup(ground, arc, *tris, dots)), ("caption", caption),
                           ("known", known), ("items", items), ("bounds", bounds), ("notgiven", notgiven), ("cube", cube),
                           ("src", src2)])

        # ============================================================ s1_03  correction card
        self.cue("s1_03")
        for t in tris:
            t.clear_updaters()
        dots.clear_updaters()
        box3d.clear_updaters()
        state["phi_rate"] = 0.0
        dome_all = VGroup(ground, arc, centre, centre_lab, dots, box3d, *tris, caption)
        head = en("Episode 1, last sentence:", FS_LABEL, DIM)
        quote_s = f"“…{EP1_QUOTE}”"
        quote = en(quote_s, FS_TITLE, TXT)
        quote.move_to([0, 0.35, 0])
        head.next_to(quote, UP, buff=0.75).align_to(quote, LEFT)
        i0 = quote_s.replace(" ", "").index(STRUCK.replace(" ", ""))
        i1 = i0 + len(STRUCK.replace(" ", ""))
        if len(quote) != len(quote_s.replace(" ", "")):
            print(f"MISMATCH quote glyph count {len(quote)} != {len(quote_s.replace(' ', ''))}")
        struck = quote[i0:i1]
        strike = Line(struck.get_left() + LEFT * 0.06, struck.get_right() + RIGHT * 0.06).set_stroke(WHITE, 4)
        strike.set_y(struck.get_center()[1])
        hundred = en("100", FS_TITLE, WHITE, weight=BOLD).next_to(struck, UP, buff=0.18)
        fewer = en("Fewer photos: later in this episode", FS_BODY, TXT).move_to([0, -1.0, 0])
        corr = source_tag("Correction to episode 1")
        self.play(FadeOut(dome_all), FadeOut(VGroup(known, items, bounds, notgiven, cube)), FadeOut(title),
                  FadeOut(src2), FadeOut(tag), run_time=self.q("s1_03", 0.05))
        self.play(FadeIn(head), FadeIn(quote), FadeIn(corr), run_time=self.q("s1_03", 0.08))
        self.at("s1_03", "a handful")
        self.play(Create(strike), struck.animate.set_color(DIM), run_time=self.q("s1_03", 0.08))
        self.at("s1_03", "we actually")
        self.play(FadeIn(hundred, shift=0.15 * DOWN), run_time=self.q("s1_03", 0.07))
        self.at("s1_03", "100")
        self.play(FadeIn(fewer), run_time=self.q("s1_03", 0.07))
        self.check_safe("s1_03")
        overlaps("s1_03", [("head", head), ("quote", quote), ("100", hundred), ("fewer", fewer), ("corr", corr),
                           ("tag", tag)])

        # ============================================================ s1_04  turntable + depth
        self.cue("s1_04")
        px = int(round(TT_H0 / config.frame_height * config.pixel_height))
        tt = D["tt"]
        cache = {}

        def frame_arr(kind, k):
            key = (kind, k)
            if key not in cache:
                cache[key] = load_rgba(tt[kind][k], px)
            return cache[key]

        n_tt = len(tt[0]) if tt else 0
        panels = []
        for side in (0, 1):
            if tt:
                img = ImageMobject(frame_arr(side, 0)).scale_to_fit_height(TT_H0)
                rim = Rectangle(width=TT_H0, height=TT_H0).set_stroke(GREY_B, 1.2)
                p = Group(img, rim.move_to(img))
                p.img = img
            else:
                p = pending_box(TT_H0, TT_H0, f"DATA PENDING\nhero/turntable/{'rgb' if side == 0 else 'depth'}_*.png")
                p.img = None
            p.move_to(TT_C0[side])
            panels.append(p)
        geo = ValueTracker(0.0)

        def upd_panel(side):
            def f(m):
                g = geo.get_value()
                if m.img is not None:
                    m.img.pixel_array = frame_arr(side, int(state["phase"]) % n_tt)
                m.scale_to_fit_height((1 - g) * TT_H0 + g * TT_H1)
                m.move_to((1 - g) * TT_C0[side] + g * TT_C1[side])
            return f

        lab_l = VGroup(en("New views", FS_LABEL, TXT), en("(never photographed)", FS_LABEL, TXT)).arrange(DOWN, buff=0.08)
        lab_r = VGroup(en("Depth", FS_LABEL, TXT), en("(never given as input)", FS_LABEL, TXT)).arrange(DOWN, buff=0.08)
        lab_l.next_to(panels[0], UP, buff=0.18)
        lab_r.next_to(panels[1], UP, buff=0.18)
        u_never = Underline(lab_r[1][1:-1], color=WHITE, stroke_width=2.5, buff=0.05)
        meta = D["meta"]
        bar = colorbar(1.8, 0.16).move_to([TT_C0[1][0], BAR_Y, 0])
        lo_s, hi_s = (f" {meta['depth_vmin']:.2f}", f"{meta['depth_vmax']:.2f} ") if meta else ("", "")
        near = en("near" + lo_s, FS_SMALL, DIM).next_to(bar, LEFT, buff=0.15)
        far = en(hi_s + "far", FS_SMALL, DIM).next_to(bar, RIGHT, buff=0.15)
        if meta:
            rng = en("depth along the ray (scene units)", FS_SMALL, DIM)
        else:
            rng = pending_box(3.2, 0.32, "DATA PENDING hero/meta.json depth range")
        Group(near, bar, far).set_x(TT_C0[1][0])
        rng.next_to(bar, DOWN, buff=0.16).set_x(TT_C0[1][0])
        path_l = [en("Camera path not in the training set", FS_SMALL, DIM)]
        if D["tt_angle"] is not None:
            med, mn = D["tt_angle"]
            path_l += [en(f"median {med:.1f}° from the nearest", FS_SMALL, DIM),
                       en(f"training photo (closest {mn:.1f}°)", FS_SMALL, DIM)]
        path_txt = VGroup(*path_l).arrange(DOWN, buff=0.1)
        path_txt.move_to([TT_C0[0][0], BAR_Y - (path_txt.height - path_l[0].height) / 2, 0])
        tag4 = kind_tag("Our experiment", "our hash model")

        # crossfade: the correction card is mostly gone before the panels start to appear, but there is
        # never a frame with nothing on screen (the old fade-out, tag fade and panel fade ran one after another)
        late = lambda t: smooth(max(0.0, (t - 0.25) / 0.75))
        self.play(FadeOut(VGroup(head, quote, strike, hundred, fewer, corr), rate_func=lambda t: smooth(min(1.0, 1.6 * t))),
                  FadeIn(tag4),
                  *[FadeIn(p, scale=0.85, rate_func=late) for p in panels],
                  FadeIn(lab_l, rate_func=late), FadeIn(lab_r, rate_func=late),
                  run_time=self.q("s1_04", 0.1))
        for side, p in enumerate(panels):
            p.add_updater(upd_panel(side))
        if tt:
            state["rate"] = n_tt / max(self.left("s1_04"), 1e-3)     # one full turn by the start of s1_05
        self.play(FadeIn(bar), FadeIn(near), FadeIn(far), FadeIn(rng), FadeIn(path_txt),
                  run_time=self.q("s1_04", 0.08))
        self.at("s1_04", "without ever")
        self.play(Create(u_never), run_time=self.q("s1_04", 0.06))
        self.check_safe("s1_04")
        overlaps("s1_04", [("panelL", panels[0]), ("panelR", panels[1]), ("labL", lab_l), ("labR", lab_r),
                           ("bar", Group(bar, near, far)), ("range", rng), ("path", path_txt), ("tag", tag4)])

        # ============================================================ s1_05  timing cards
        self.cue("s1_05")
        if tt:
            state["rate"] = n_tt / max(self.left("s1_05"), 1e-3)     # one more (slower) turn over s1_05
        small_l = en("new view", FS_SMALL, DIM).move_to(TT_C1[0] + DOWN * (TT_H1 / 2 + 0.22))
        small_r = en("depth", FS_SMALL, DIM).move_to(TT_C1[1] + DOWN * (TT_H1 / 2 + 0.22))
        itag = inline_tag("Our experiment", "our hash model")
        itag.move_to([TT_C1[0][0] - TT_H1 / 2 - 0.3 - itag.width / 2, TT_C1[0][1], 0])
        tag5 = kind_tag("Paper")

        def card(head_s, main_s, small_s, cite_s, x):
            box = RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.12).set_stroke(GREY_B, 1.5)
            box.move_to([x, CARD_Y, 0])
            h = en(head_s, FS_TITLE, WHITE, weight=BOLD)
            h.move_to(box.get_corner(UL) + np.array([0.3 + h.width / 2, -0.25 - h.height / 2, 0]))
            cite = VGroup(*[en(s, FS_SMALL, DIM) for s in cite_s]).arrange(DOWN, buff=0.06, aligned_edge=RIGHT)
            cite.move_to(box.get_corner(UR) + np.array([-0.25 - cite.width / 2, -0.2 - cite.height / 2, 0]))
            mn = en(main_s, FS_BODY, TXT).next_to(h, DOWN, buff=0.22).align_to(h, LEFT)
            sm = VGroup(*[en(t, FS_SMALL, DIM) for t in small_s]).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
            sm.next_to(mn, DOWN, buff=0.18).align_to(h, LEFT)
            g = VGroup(box, h, cite, mn, sm)
            g.box, g.head, g.cite, g.main, g.small = box, h, cite, mn, sm
            return g

        c_nerf = card("NeRF:", NERF_TIME, (NERF_ITERS,), ("NeRF", "§5.3, p.9"), -CARD_DX)
        c_ngp = card("Instant-NGP:", NGP_TIME, (NGP_ROWS,) + NGP_GPU, ("Instant-NGP", "Table 2, p.10"), CARD_DX)
        note = en("Not the same setup — times as reported by each paper", FS_LABEL, TXT)
        note.move_to([0, CARD_Y - CARD_H / 2 - 0.33, 0])
        u_note = Underline(note[:len("Notthesamesetup")], color=WHITE, stroke_width=2.5, buff=0.05)
        src5 = source_tag("NeRF = arXiv:2003.08934 · Instant-NGP = arXiv:2201.05989")

        # the old tag is gone by mid-play, the new ones fade in with the shrink (no frame without a source tag)
        # the labels above the panels are gone in the first half; the panels only start to shrink (and move up
        # into the label row) in the second half
        self.play(FadeOut(VGroup(lab_l, lab_r, u_never), rate_func=lambda t: smooth(min(1.0, 2 * t))),
                  FadeOut(VGroup(near, far, path_txt)), FadeOut(bar), FadeOut(rng),
                  FadeOut(tag4, rate_func=lambda t: smooth(min(1.0, max(0.0, (t - 0.85) / 0.15)))),   # hands over to the itag
                  FadeIn(itag, rate_func=lambda t: smooth(min(1.0, max(0.0, (t - 0.85) / 0.15)))),
                  FadeIn(small_l, rate_func=lambda t: smooth(min(1.0, max(0.0, (t - 0.85) / 0.15)))),
                  FadeIn(small_r, rate_func=lambda t: smooth(min(1.0, max(0.0, (t - 0.85) / 0.15)))),
                  geo.animate(rate_func=lambda t: smooth(min(1.0, max(0.0, (t - 0.45) / 0.35)))).set_value(1.0),
                  run_time=self.q("s1_05", 0.07))
        self.at("s1_05", "NeRF")
        self.play(FadeIn(VGroup(c_nerf.box, c_nerf.head, c_nerf.cite)), FadeIn(src5), FadeIn(tag5), run_time=self.q("s1_05", 0.03))
        self.at("s1_05", "for about")
        self.play(FadeIn(c_nerf.main), FadeIn(c_nerf.small), run_time=self.q("s1_05", 0.03))
        self.at("s1_05", "Last episode's")
        self.play(FadeIn(VGroup(c_ngp.box, c_ngp.head, c_ngp.cite)), run_time=self.q("s1_05", 0.03))
        self.at("s1_05", "seconds to minutes")
        self.play(FadeIn(c_ngp.main), FadeIn(c_ngp.small), run_time=self.q("s1_05", 0.03))
        self.at("s1_05", "on its own setup")
        self.play(FadeIn(note), run_time=self.q("s1_05", 0.04))
        self.at("s1_05", "the times")
        self.play(Create(u_note), run_time=self.q("s1_05", 0.04))
        self.check_safe("s1_05")
        overlaps("s1_05", [("panelL", panels[0]), ("panelR", panels[1]), ("newview", small_l), ("depth", small_r),
                           ("itag", itag), ("tag", tag5), ("nerf.box", c_nerf.box), ("ngp.box", c_ngp.box),
                           ("note", note), ("src", src5)])
        for nm, c in (("nerf", c_nerf), ("ngp", c_ngp)):
            overlaps(f"s1_05 {nm} card", [(k, getattr(c, k)) for k in ("head", "cite", "main", "small")])
            inside = all(c.box.get_left()[0] < m.get_left()[0] and m.get_right()[0] < c.box.get_right()[0] and
                         c.box.get_bottom()[1] < m.get_bottom()[1] and m.get_top()[1] < c.box.get_top()[1]
                         for m in (c.head, c.cite, c.main, c.small))
            if not inside:
                print(f"OVERLAP s1_05 {nm} card: text leaves the card box")

        # ============================================================ s1_06  this episode + training progress
        self.cue("s1_06")
        state["rate"] = 0.0
        for p in panels:
            p.clear_updaters()
        tag6 = kind_tag("Our experiment", "our hash model while training")
        header = en("This episode", FS_LABEL, DIM)
        header.move_to([SAFE_LEFT + header.width / 2, SAFE_TOP - 0.05 - header.height / 2, 0])
        topics = ["1   how NeRF works", "2   the hash table in 3D", "3   last episode's open question"]
        tmobs = VGroup(*[en(s, FS_BODY, WHITE, weight=BOLD) for s in topics])
        for i, t in enumerate(tmobs):
            t.move_to([SAFE_LEFT + 0.3 + t.width / 2, header.get_bottom()[1] - 0.45 - i * 0.55, 0])
        cells, labs = [], []
        x0 = -(len(D["prog"]) - 1) / 2 * (PROG_CELL + PROG_GAP)
        for i, (step, path, is_final) in enumerate(D["prog"]):
            if path is not None:
                c = Group(ImageMobject(load_rgba(path, 256)).scale_to_fit_height(PROG_CELL),
                          Rectangle(width=PROG_CELL, height=PROG_CELL).set_stroke(GREY_B, 1.2))
            else:
                c = pending_box(PROG_CELL, PROG_CELL, "PENDING")
            c.move_to([x0 + i * (PROG_CELL + PROG_GAP), PROG_Y, 0])
            cells.append(c)
            if is_final:
                lines = [en("final", FS_SMALL, TXT)]
                if step is not None:
                    lines.append(en(f"step {fmt_int(step)}", FS_SMALL, TXT))
                lab = VGroup(*lines).arrange(DOWN, buff=0.08)
            else:
                lab = en(f"step {fmt_int(step)}", FS_SMALL, TXT)
            lab.next_to(c, DOWN, buff=0.16)
            if is_final:
                lab.align_to(labs[0] if labs else lab, UP)
            labs.append(lab)
        prog_cap = en("one turntable view, rendered while training", FS_SMALL, DIM)
        prog_cap.move_to([0, min(l.get_bottom()[1] for l in labs) - 0.4, 0])

        self.play(FadeOut(Group(*panels)), FadeOut(VGroup(small_l, small_r, itag, c_nerf, c_ngp, note, u_note, src5)),
                  run_time=self.q("s1_06", 0.05))
        self.swap_tag(tag5, tag6, self.q("s1_06", 0.03))
        self.at("s1_06", "how NeRF")
        reveal = LaggedStart(*[FadeIn(Group(c, l), shift=0.1 * UP) for c, l in zip(cells, labs)],
                             lag_ratio=0.25, run_time=3.0)
        uls = [Underline(t[1:], color=WHITE, stroke_width=3, buff=0.08) for t in tmobs]   # under the words
        ul = uls[0].copy()
        self.play(AnimationGroup(FadeIn(header, run_time=0.6), FadeIn(tmobs[0], shift=0.15 * RIGHT, run_time=0.6),
                                 Create(ul, run_time=0.6),
                                 reveal, FadeIn(prog_cap, run_time=3.0, rate_func=lambda t: smooth(max(0, 3 * t - 2)))),
                  run_time=self.until("s1_06", "what the"))
        self.at("s1_06", "what the")
        # topics are highlighted one at a time: the current one white with an underline, the earlier ones grey
        self.play(tmobs[0].animate.set_color(TXT), FadeIn(tmobs[1], shift=0.15 * RIGHT), Transform(ul, uls[1]),
                  run_time=self.q("s1_06", 0.06))
        self.at("s1_06", "and last")
        self.play(tmobs[1].animate.set_color(TXT), FadeIn(tmobs[2], shift=0.15 * RIGHT), Transform(ul, uls[2]),
                  run_time=self.q("s1_06", 0.06))
        self.check_safe("s1_06")
        overlaps("s1_06", [("header", header), ("tag", tag6), ("topics", tmobs), ("cap", prog_cap)] +
                 [(f"cell{i}", c) for i, c in enumerate(cells)] + [(f"lab{i}", l) for i, l in enumerate(labs)])
        driver.clear_updaters()
        self.finish()
