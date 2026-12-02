"""Segment 2: the scene is a function (s2_01 .. s2_05).

    python render.py 2 [--draft]

Recap of episode 1 (f(x, y) -> color, poster from ../../ep01/exp/input/poster.png), then
F_Theta: (position x, direction d) -> (density sigma, color c), what sigma means on a top-down
slice of our scene (experiment C2's GT occupancy slice ../exp/C/slice/gt.png), why color depends on
direction (Blinn-Phong colors computed here from the scene's own light / material values), and the
open question: nobody gives us sigma at a mid-air point, we only have photos.

Every probe position is computed from the scene geometry in ../exp/data/transforms.json ("scene")
with signed distance functions written here, and cross-checked against C/slice/gt.npy when it exists.
Missing experiment outputs are drawn as DATA PENDING boxes (render log: MISSING-DATA).
"""
import json
import sys

from PIL import Image

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ inputs
POSTER_PATH = EP_DIR.parent / "ep01" / "exp" / "input" / "poster.png"     # our own image from episode 1
POSTER_ARR = np.asarray(Image.open(POSTER_PATH).convert("RGB"))
PH, PW = POSTER_ARR.shape[:2]
TRANSFORMS = json.loads((EXP_DIR / "data" / "transforms.json").read_text(encoding="utf-8"))
SCENE = TRANSFORMS["scene"]
OBJS = {o["name"]: o for o in SCENE["objects"]}
CAM_RADIUS = float(TRANSFORMS["camera"]["radius"])
CAM_EL_BAND = (float(TRANSFORMS["camera"]["el_min_deg"]), float(TRANSFORMS["camera"]["el_max_deg"]))

# slice geometry: C/meta.json once experiment C has run; until then the value fixed in
# exp/experiments.py (SLICE_Z) and documented in exp/README.md ("與 SPEC 不同" item 4)
_cmeta = EXP_DIR / "C" / "meta.json"
if _cmeta.exists():
    _sl = json.loads(_cmeta.read_text(encoding="utf-8"))["slice"]
    SLICE_Z, SLICE_X, SLICE_Y = float(_sl["z"]), tuple(_sl["x_range"]), tuple(_sl["y_range"])
    _src = "C/meta.json"
else:
    SLICE_Z, SLICE_X, SLICE_Y = -0.10, (-1.0, 1.0), (-1.0, 1.0)
    _src = "exp/README.md item 4 / experiments.SLICE_Z (C/meta.json not yet written)"
print(f"[seg2] slice z={SLICE_Z} x={SLICE_X} y={SLICE_Y} (from {_src}); orientation row 0 = +y, col 0 = -x")

SLICE_PNG = need("C/slice/gt.png")
SLICE_NPY = EXP_DIR / "C" / "slice" / "gt.npy"

# training photo: hero thumbnail of training view 0 (always in the hero selection: farthest-point order
# starts at view 0); fallback = the 400x400 training image of the same view from data/ (same scene, our renderer)
PHOTO_VIEW = 0
PHOTO = need(f"hero/trainviews/train{PHOTO_VIEW:03d}.png",
             fallback="data/" + TRANSFORMS["frames"]["train"][PHOTO_VIEW]["rgb"])
print(f"[seg2] photo -> {PHOTO.relative_to(EXP_DIR).as_posix() if PHOTO else None} (training view {PHOTO_VIEW})")
if not SLICE_NPY.exists():
    print("MISSING-DATA C/slice/gt.npy (probe points not cross-checked)")


# ------------------------------------------------------------------ geometry (signed distances, scene units)
def _sdf_obj(o, p):
    c = np.asarray(o["center"], float)
    q = p - c
    if o["kind"] == "sphere":
        return np.linalg.norm(q, axis=-1) - o["radius"]
    if o["kind"] == "box":
        th = np.radians(o.get("rot_z_deg", 0.0))
        lx = q[..., 0] * np.cos(th) + q[..., 1] * np.sin(th)
        ly = -q[..., 0] * np.sin(th) + q[..., 1] * np.cos(th)
        d = np.abs(np.stack([lx, ly, q[..., 2]], -1)) - np.asarray(o["half"], float)
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
    if o["kind"] == "cylinder":
        a = np.asarray(o["axis"], float)
        a = a / np.linalg.norm(a)
        t = q @ a
        rad = np.linalg.norm(q - t[..., None] * a, axis=-1)
        d = np.stack([rad - o["radius"], np.abs(t) - o["half_len"]], -1)
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
    raise ValueError(o["kind"])


def sdf(p):
    """(signed distance to the nearest object, its name) at 3-D point p."""
    p = np.asarray(p, float)
    ds = {name: float(_sdf_obj(o, p)) for name, o in OBJS.items()}
    k = min(ds, key=ds.get)
    return ds[k], k


def visible(p, target, eps=1e-5):
    """Sphere-trace from p to target through the analytic scene; True if nothing blocks the segment."""
    d = np.asarray(target, float) - p
    L = float(np.linalg.norm(d))
    d /= L
    t = 0.0
    while t < L:
        s, _ = sdf(p + t * d)
        if s < eps:
            return False
        t += s
    return True


def gt_occ(x, y):
    """GT occupancy of the C2 slice at (x, y), or None until gt.npy exists."""
    if not SLICE_NPY.exists():
        return None
    occ = np.load(SLICE_NPY)
    n_r, n_c = occ.shape
    col = int((x - SLICE_X[0]) / (SLICE_X[1] - SLICE_X[0]) * n_c)
    row = int((SLICE_Y[1] - y) / (SLICE_Y[1] - SLICE_Y[0]) * n_r)
    return int(occ[row, col])


def report_point(name, x, y, z=SLICE_Z, want="empty", margin=0.1):
    s, k = sdf((x, y, z))
    occ = gt_occ(x, y) if abs(z - SLICE_Z) < 1e-9 else None
    ok = (s > margin) if want == "empty" else (s < -margin)
    if occ is not None:
        ok = ok and (occ == (0 if want == "empty" else 1))
    print(f"[seg2] point {name}: ({x:+.3f}, {y:+.3f}, z={z:+.3f}) sdf={s:+.3f} (nearest {k}) "
          f"gt.npy={'n/a' if occ is None else occ} want={want} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        raise ValueError(f"probe point {name} is not {want}")


# s2_03: one probe in empty air, one inside the box (the box centre lies in the slice: |z_c - z| < half_z)
BOX, SPH = OBJS["box"], OBJS["sphere"]
AIR_XY = (-0.60, -0.45)
SOLID_XY = (BOX["center"][0], BOX["center"][1])
report_point("AIR (s2_03)", *AIR_XY, want="empty", margin=0.15)
report_point("SOLID (s2_03, box centre)", *SOLID_XY, want="solid", margin=0.15)
# s2_05: a mid-air point near the middle of the slice (most open point on a 0.02 grid in |x|, |y| <= 0.3)
_g = np.arange(-0.30, 0.3001, 0.02)
_cands = [(sdf((x, y, SLICE_Z))[0], x, y) for x in _g for y in _g]
_best = max(_cands)
MID_XY = (round(_best[1], 2), round(_best[2], 2))
report_point("MID (s2_05)", *MID_XY, want="empty", margin=0.15)

# s2_04: Blinn-Phong with the scene's own values (exp/scene.py shade(): rgb = albedo*(ambient + diffuse*n.l)
# + ks*(n.h)^shininess, h = normalize(l + v)); the point is where eye A sees the mirror highlight.
LIGHT = np.asarray(SCENE["light"]["dir_to_light"], float)
AMB, DIF = float(SCENE["light"]["ambient"]), float(SCENE["light"]["diffuse"])
SPH_C, SPH_R = np.asarray(SPH["center"], float), float(SPH["radius"])
EYE_A = (-25.0, 35.0)       # (azimuth, elevation) deg of the two viewers; inside the camera band of our dataset
EYE_B = (50.0, 30.0)


def cam_pos(az, el):
    a, e = np.radians(az), np.radians(el)
    return CAM_RADIUS * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def shade(p, n, cam):
    v = cam - p
    v /= np.linalg.norm(v)
    h = LIGHT + v
    h /= np.linalg.norm(h)
    spec = SPH["specular"]["ks"] * max(0.0, float(n @ h)) ** SPH["specular"]["shininess"]
    rgb = np.clip(np.asarray(SPH["albedo"]) * (AMB + DIF * max(0.0, float(n @ LIGHT))) + spec, 0, 1)
    return rgb, spec, float(n @ v)


_n = np.array([0.0, 0.0, 1.0])
for _ in range(50):         # fixed point: n = normalize(l + v(P)), P = c + r n
    _p = SPH_C + SPH_R * _n
    _v = cam_pos(*EYE_A) - _p
    _n = LIGHT + _v / np.linalg.norm(_v)
    _n /= np.linalg.norm(_n)
Q_N = _n
Q_P = SPH_C + SPH_R * Q_N
Q_XY = (float(Q_P[0]), float(Q_P[1]))
COL_A, SPEC_A, NV_A = shade(Q_P, Q_N, cam_pos(*EYE_A))
COL_B, SPEC_B, NV_B = shade(Q_P, Q_N, cam_pos(*EYE_B))
_lit = visible(Q_P + 2e-3 * Q_N, Q_P + 4.0 * LIGHT)
_visA = visible(Q_P + 2e-3 * Q_N, cam_pos(*EYE_A))
_visB = visible(Q_P + 2e-3 * Q_N, cam_pos(*EYE_B))
print(f"[seg2] sphere point Q={np.round(Q_P, 3)} n={np.round(Q_N, 3)} lit={_lit} "
      f"eyeA{EYE_A} visible={_visA} n.v={NV_A:.2f} spec={SPEC_A:.3f} rgb={np.round(COL_A, 3)} | "
      f"eyeB{EYE_B} visible={_visB} n.v={NV_B:.2f} spec={SPEC_B:.2e} rgb={np.round(COL_B, 3)}")
for _e in (EYE_A, EYE_B):
    assert CAM_EL_BAND[0] <= _e[1] <= CAM_EL_BAND[1], _e
assert _lit and _visA and _visB and SPEC_A > 0.3 and SPEC_B < 1e-2

# ------------------------------------------------------------------ layout constants (units, not seconds)
THUMB_LEFT, THUMB_TOP = SAFE_LEFT + 0.12, SAFE_TOP - 0.12   # recap thumbnail pinned top-left (dimmer margin fits)
THUMB_BIG = 2.2                                       # its scale while it is the only thing on screen
PANEL_S = 4.2                                         # slice panel side
PANEL_C = np.array([-3.85, -0.45, 0.0])
RIGHT_X = -1.0                                        # left edge of the right-hand column
EYE_DIST = 2.7

# poster px (x, y): orange background, navy square, red triangle, star.  Every stop must sit in a flat-colour
# patch so the swatch matches what is visibly under the probe (checked below: 41x41 px neighbourhood).
STOPS = [(70, 420), (632, 617), (690, 900), (900, 860)]
STOP_UV = [((x + 0.5) / PW, (y + 0.5) / PH) for x, y in STOPS]
STOP_RGB = [POSTER_ARR[y, x].astype(float) / 255.0 for x, y in STOPS]
_STOP_K, _STOP_MAX_STD = 20, 8.0
for (_x, _y) in STOPS:
    _sd = POSTER_ARR[_y - _STOP_K:_y + _STOP_K + 1, _x - _STOP_K:_x + _STOP_K + 1].reshape(-1, 3).astype(float).std(0).max()
    print(f"[seg2] recap stop {(_x, _y)} rgb={tuple(int(c) for c in POSTER_ARR[_y, _x])} "
          f"neighbourhood std (41x41) = {_sd:.1f}")
    assert _sd < _STOP_MAX_STD, (_x, _y, _sd)


def P(x, y):
    """Scene (x, y) on the slice -> frame point on the panel."""
    u = (x - SLICE_X[0]) / (SLICE_X[1] - SLICE_X[0]) - 0.5
    v = (y - SLICE_Y[0]) / (SLICE_Y[1] - SLICE_Y[0]) - 0.5
    return PANEL_C + np.array([u * PANEL_S, v * PANEL_S, 0.0])


def covered_objects(m, n=81, pad=0.04):
    """Objects of the slice under mobject m's bounding box grown by ``pad`` (so labels never hide the data).
    n x n samples: with n = 81 the step is < 0.04 units for any label here, so corner tips are not missed."""
    l, r = m.get_left()[0] - pad, m.get_right()[0] + pad
    b, t = m.get_bottom()[1] - pad, m.get_top()[1] + pad
    X, Y = np.meshgrid(np.linspace(l, r, n), np.linspace(b, t, n))
    u = (X - PANEL_C[0]) / PANEL_S + 0.5
    v = (Y - PANEL_C[1]) / PANEL_S + 0.5
    pts = np.stack([SLICE_X[0] + u * (SLICE_X[1] - SLICE_X[0]), SLICE_Y[0] + v * (SLICE_Y[1] - SLICE_Y[0]),
                    np.full_like(X, SLICE_Z)], -1)
    return sorted(name for name, o in OBJS.items() if (_sdf_obj(o, pts) < 0).any())


def _boxes_meet(a, b, pad=0.05):
    return (a.get_left()[0] - pad < b.get_right()[0] and b.get_left()[0] - pad < a.get_right()[0]
            and a.get_bottom()[1] - pad < b.get_top()[1] and b.get_bottom()[1] - pad < a.get_top()[1])


def place_clear(m, prefer, frame, what, inset=0.12, step=0.05, avoid=()):
    """Move m to the grid position inside ``frame`` (inset) nearest to ``prefer`` where it covers no slice
    object and does not touch any mobject in ``avoid``."""
    hw, hh = m.width / 2, m.height / 2
    xs = np.arange(frame.get_left()[0] + inset + hw, frame.get_right()[0] - inset - hw + 1e-9, step)
    ys = np.arange(frame.get_bottom()[1] + inset + hh, frame.get_top()[1] - inset - hh + 1e-9, step)
    cands = sorted(((x - prefer[0]) ** 2 + (y - prefer[1]) ** 2, x, y) for x in xs for y in ys)
    for _, x, y in cands:
        m.move_to([x, y, 0])
        if not covered_objects(m) and not any(_boxes_meet(m, a) for a in avoid):
            print(f"[seg2] {what} placed at ({x:.2f}, {y:.2f}), {np.hypot(x - prefer[0], y - prefer[1]):.2f} "
                  f"from preferred; covers=[]")
            return m
    print(f"[seg2] OVERLAP {what}: no clear position inside the panel")
    return m


def mini_mlp(height, width, counts=(2, 3, 3), r=0.055):
    xs = np.linspace(-width / 2, width / 2, len(counts))
    cols = [TEAL_C, BLUE_C, ORANGE]
    layers = []
    for x, n, col in zip(xs, counts, cols):
        ys = (np.arange(n) - (n - 1) / 2) * -(height / max(counts))
        layers.append(VGroup(*[Circle(radius=r).set_stroke(col, 2).set_fill(col, 0.3).move_to([x, y, 0]) for y in ys]))
    edges = VGroup(*[Line(p.get_center(), q.get_center(), buff=r) for a, b in zip(layers[:-1], layers[1:])
                     for p in a for q in b]).set_stroke(GREY_B, 1, opacity=0.5)
    return VGroup(edges, *layers)


def eye_icon(w=0.62):
    l, r = np.array([-w / 2, 0, 0]), np.array([w / 2, 0, 0])
    top = ArcBetweenPoints(l, r, angle=-0.6 * PI)
    bot = ArcBetweenPoints(l, r, angle=0.6 * PI)
    shape = VGroup(top, bot).set_stroke(GREY_A, 3)
    iris = Circle(radius=0.13 * w / 0.62).set_stroke(GREY_A, 2.5).set_fill(BG, 1)
    pupil = Dot(radius=0.065 * w / 0.62, color=GREY_A)
    return VGroup(shape, iris, pupil)


def callout(text, color, size=FS_LABEL, buff=0.12):
    t = en(text, size, color)
    box = SurroundingRectangle(t, buff=buff, corner_radius=0.08).set_stroke(color, 2).set_fill(BG, 0.88)
    g = VGroup(box, t)
    g.set_z_index(8)
    return g


def probe(r=0.1):
    d = Dot(radius=r, color=WHITE).set_stroke(BLACK, 3)
    ring = Circle(radius=r * 1.9).set_stroke(HL, 3)
    g = VGroup(d, ring)
    g.set_z_index(7)
    return g


class Seg2(SegScene):
    SEG = 2

    def covers(self, where, named):
        for nm, m in named:
            hit = covered_objects(m)
            print(f"[seg2] {'OVERLAP' if hit else 'clear'} {where}: {nm} covers slice objects {hit}")

    def overlaps(self, where, named, margin=0.02):
        """Print every pair of the given (name, mobject) whose bounding boxes intersect."""
        bb = [(n, m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]) for n, m in named]
        for i in range(len(bb)):
            for j in range(i + 1, len(bb)):
                a, b = bb[i], bb[j]
                if a[1] < b[2] - margin and b[1] < a[2] - margin and a[3] < b[4] - margin and b[3] < a[4] - margin:
                    print(f"[seg2] OVERLAP {where}: {a[0]} x {b[0]}")

    # ---------------------------------------------------------------- recap thumbnail (episode 1)
    def build_thumb(self):
        poster = ImageMobject(np.ascontiguousarray(POSTER_ARR)).scale_to_fit_height(0.75)
        pframe = SurroundingRectangle(poster, buff=0).set_stroke(GREY_B, 1.5)
        a1 = Arrow(ORIGIN, RIGHT * 0.45, buff=0, stroke_width=2.5, max_tip_length_to_length_ratio=0.3,
                   color=GREY_A)
        mlp = mini_mlp(0.62, 0.72)
        a2 = a1.copy()
        sw = Square(0.4).set_stroke(WHITE, 1.5).set_fill(rgb_to_color(STOP_RGB[0]), 1)
        row = Group(Group(poster, pframe), a1, mlp, a2, sw).arrange(RIGHT, buff=0.12)
        lab = en("Last episode: f(x, y) → color", FS_SMALL, TXT)
        g = Group(row, lab).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        g.move_to([THUMB_LEFT + g.width / 2, THUMB_TOP - g.height / 2, 0])
        pr = probe(0.045)
        pr[0].set_stroke(BLACK, 1.5)
        pr[1].set_stroke(HL, 2)
        u0, v0 = STOP_UV[0]
        pr.move_to(poster.get_center() + np.array([(u0 - 0.5) * poster.width, (0.5 - v0) * poster.height, 0]))
        g.add(pr)
        g.poster, g.swatch, g.probe, g.label = poster, sw, pr, lab
        return g

    def construct(self):
        # ============================================================ s2_01  recap: f(x, y) -> color
        self.cue("s2_01")
        thumb = self.build_thumb()
        home_c, home_w = thumb.get_center(), thumb.width
        thumb.scale(THUMB_BIG).move_to(ORIGIN + UP * 0.3)
        tr = ValueTracker(0.0)
        n_stops = len(STOPS)

        def stop_state(t):
            """Dwell on each stop, glide (smoothstep) between them; t in [0, 1]."""
            x = t * (2 * n_stops - 1)
            k = int(min(2 * n_stops - 2, np.floor(x)))
            if k % 2 == 0:
                i = k // 2
                return STOP_UV[i], STOP_RGB[i]
            i, f = k // 2, x - k
            e = f * f * (3 - 2 * f)
            uv = (1 - e) * np.asarray(STOP_UV[i]) + e * np.asarray(STOP_UV[i + 1])
            rgb = (1 - e) * STOP_RGB[i] + e * STOP_RGB[i + 1]
            return uv, rgb

        def place_probe(m):
            (u, v), _ = stop_state(tr.get_value())
            po = thumb.poster
            m.move_to(po.get_center() + np.array([(u - 0.5) * po.width, (0.5 - v) * po.height, 0]))

        def tint(m):
            _, rgb = stop_state(tr.get_value())
            m.set_fill(rgb_to_color(np.clip(rgb, 0, 1)), 1)

        place_probe(thumb.probe)
        thumb.probe.add_updater(place_probe)
        thumb.swatch.add_updater(tint)
        tag1 = kind_tag("Illustration", "recap of episode 1")
        r = self.fit("s2_01", 0.8, 3.4)
        self.play(FadeIn(thumb), FadeIn(tag1), run_time=r[0])
        self.check_safe("s2_01")
        self.play(tr.animate.set_value(1.0), run_time=r[1], rate_func=linear)
        thumb.probe.clear_updaters()
        thumb.swatch.clear_updaters()
        self.check_safe("s2_01 end")

        # ============================================================ s2_02  F_Theta
        self.cue("s2_02")
        box = RoundedRectangle(width=2.4, height=1.7, corner_radius=0.25).set_stroke(WHITE, 4).set_fill(GREY_E, 0.5)
        box.move_to([0.4, 0.15, 0])
        ftheta = MathTex(r"F_\Theta", font_size=80).move_to(box)
        y_hi, y_lo = box.get_center()[1] + 0.42, box.get_center()[1] - 0.42
        arr_in = [Arrow([box.get_left()[0] - 1.35, y, 0], [box.get_left()[0], y, 0], buff=0.05, stroke_width=4,
                        color=TXT) for y in (y_hi, y_lo)]
        arr_out = [Arrow([box.get_right()[0], y, 0], [box.get_right()[0] + 1.35, y, 0], buff=0.05, stroke_width=4,
                         color=TXT) for y in (y_hi, y_lo)]
        lab_pos = VGroup(en("position", FS_LABEL, TXT), MathTex(r"\mathbf{x} = (x, y, z)", font_size=38)
                         ).arrange(RIGHT, buff=0.18)
        lab_dir = VGroup(en("direction", FS_LABEL, TXT), MathTex(r"\mathbf{d}", font_size=38)).arrange(RIGHT, buff=0.18)
        for lab, ar in ((lab_pos, arr_in[0]), (lab_dir, arr_in[1])):
            lab.move_to(ar.get_start() + LEFT * (lab.width / 2 + 0.15))
        lab_sig = VGroup(en("density", FS_LABEL, TXT), MathTex(r"\sigma", font_size=40, color=BLUE_C)
                         ).arrange(RIGHT, buff=0.15)
        lab_col = VGroup(en("color", FS_LABEL, TXT), MathTex(r"\mathbf{c} = (r, g, b)", font_size=38)
                         ).arrange(RIGHT, buff=0.18)
        for lab, ar in ((lab_sig, arr_out[0]), (lab_col, arr_out[1])):
            lab.move_to(ar.get_end() + RIGHT * (lab.width / 2 + 0.15))
        title = en("neural radiance field (NeRF)", FS_BODY, WHITE, weight=BOLD).next_to(box, UP, buff=0.35)
        note1 = en("Paper: 5D input (x, y, z, θ, φ)", FS_SMALL, DIM)
        note2 = en_markup("In practice <b>d</b> is a 3D unit vector, so the network takes 6 numbers", FS_SMALL, DIM)
        note = VGroup(note1, note2).arrange(DOWN, buff=0.12).next_to(box, DOWN, buff=0.45)
        tag2 = kind_tag("Paper")
        src2 = source_tag("NeRF arXiv:2003.08934 · §1 p.1, §3 p.4–5")
        dimmer = Rectangle(width=home_w + 0.16, height=thumb.height / THUMB_BIG + 0.16)
        dimmer.set_stroke(width=0).set_fill(BG, 0.7).move_to(home_c).set_z_index(10)

        w = self.fit("s2_02", 1.1, 1.8, 1.2, 1.2, 1.1, 1.1, 1.2, 1.6)
        # thumbnail goes to its corner while F_Theta is drawn, so the box is complete within ~1.2 s
        self.play(thumb.animate.scale(1 / THUMB_BIG).move_to(home_c), FadeOut(tag1),
                  AnimationGroup(FadeIn(dimmer), Create(box), Write(ftheta), FadeIn(tag2)), run_time=w[0])
        self.wait(w[1])
        self.play(GrowArrow(arr_in[0]), FadeIn(lab_pos, shift=RIGHT * 0.2), run_time=w[2])
        self.play(GrowArrow(arr_in[1]), FadeIn(lab_dir, shift=RIGHT * 0.2), run_time=w[3])
        self.play(GrowArrow(arr_out[0]), FadeIn(lab_sig, shift=RIGHT * 0.2), run_time=w[4])
        self.play(GrowArrow(arr_out[1]), FadeIn(lab_col, shift=RIGHT * 0.2), run_time=w[5])
        self.play(FadeIn(title, shift=DOWN * 0.15), FadeIn(src2), run_time=w[6])
        self.play(FadeIn(note), run_time=w[7])
        self.check_safe("s2_02")
        self.overlaps("s2_02", [("thumb", thumb), ("box", box), ("title", title), ("note", note), ("tag", tag2),
                                ("src", src2), ("lab_pos", lab_pos), ("lab_dir", lab_dir), ("lab_sig", lab_sig),
                                ("lab_col", lab_col)])

        # ============================================================ s2_03  what sigma means
        self.cue("s2_03")
        fx = MathTex(r"F_\Theta", r"(", r"\mathbf{x}", r",\,", r"\mathbf{d}", r")", r"\;\to\;", r"(",
                     r"\sigma", r",\,", r"\mathbf{c}", r")", font_size=48)
        fx[8].set_color(BLUE_C)
        fbox = SurroundingRectangle(fx, buff=0.22, corner_radius=0.2).set_stroke(WHITE, 3).set_fill(GREY_E, 0.5)
        fsmall = VGroup(fbox, fx)
        fsmall.move_to([RIGHT_X + fsmall.width / 2 + 0.3, 2.45, 0])

        if SLICE_PNG is not None:
            img = image_mob(SLICE_PNG, height=PANEL_S).move_to(PANEL_C)
            img.set_opacity(0.55)
            base = Group(img)
        else:
            base = Group(pending_box(PANEL_S, PANEL_S, "DATA PENDING\nC/slice/gt.png").move_to(PANEL_C))
        pframe = Square(PANEL_S).set_stroke(GREY_B, 2).move_to(PANEL_C)
        zt = f"{SLICE_Z:.2f}".replace("-", "−")
        cap_top = en(f"Top-down slice of our scene, z = {zt}", FS_SMALL, TXT)
        cap_top.next_to(pframe, UP, buff=0.12).align_to(pframe, LEFT)
        cap_bot = en("Our experiment · our scene · GT occupancy", FS_SMALL, DIM, t2c={"Our experiment": ORANGE})
        cap_bot.next_to(pframe, DOWN, buff=0.14).align_to(pframe, LEFT)
        panel = Group(base, pframe)

        q_lead = en("Density σ, in the paper's words:", FS_SMALL, DIM)
        q1 = en("“…the differential probability", FS_LABEL, TXT)
        q2 = en("of a ray terminating…”", FS_LABEL, TXT)
        quote = VGroup(q_lead, q1, q2).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        quote.move_to([RIGHT_X + quote.width / 2 + 0.3, 1.0, 0])
        gloss = en("= the chance, per unit distance, that a ray stops there", FS_SMALL, BLUE_C)
        gloss.next_to(quote, DOWN, buff=0.3).align_to(quote, LEFT)
        tag3 = kind_tag("Paper")
        src3 = source_tag("NeRF arXiv:2003.08934 · §4, p.5")

        pr = probe(0.1).move_to(P(*AIR_XY))
        c_air = callout("σ = 0 (empty)", GREY_B)
        c_air.next_to(pr, DOWN, buff=0.18)
        if c_air.get_left()[0] < pframe.get_left()[0] + 0.12:
            c_air.shift(RIGHT * (pframe.get_left()[0] + 0.12 - c_air.get_left()[0]))
        c_sol = callout("σ large (solid)", BLUE_D, buff=0.08)
        # nearest spot to "just above the box" (inside the panel) where the callout hides nothing of the slice
        place_clear(c_sol, P(*SOLID_XY) + UP * 1.0, pframe, "s2_03 'solid' callout", inset=0.06, avoid=(c_air,))
        lead_sol = Line(P(*SOLID_XY), c_sol.get_bottom(), buff=0.12).set_stroke(BLUE_D, 2).set_z_index(6)

        w = self.fit("s2_03", 0.4, 0.6, 1.5, 1.5, 1.0, 0.8, 0.8)
        self.play(FadeOut(VGroup(*arr_in, *arr_out, lab_pos, lab_dir, lab_sig, lab_col, title, note, tag2, src2)),
                  ReplacementTransform(VGroup(box, ftheta), fsmall), run_time=w[0])
        # the quote comes in together with the slice: the narration is on the paper's definition right away
        self.play(FadeIn(quote, shift=UP * 0.1), FadeIn(panel), FadeIn(cap_top), FadeIn(cap_bot), FadeIn(tag3),
                  FadeIn(src3), run_time=w[1])
        self.play(FadeIn(gloss), Indicate(fx[8], color=HL, scale_factor=1.0), run_time=w[2])
        self.wait(w[3])
        self.play(FadeIn(pr, scale=1.4), FadeIn(c_air, shift=DOWN * 0.1), run_time=w[4])
        self.play(pr.animate.move_to(P(*SOLID_XY)), run_time=w[5])
        self.play(Create(lead_sol), FadeIn(c_sol, shift=UP * 0.1), run_time=w[6])
        self.check_safe("s2_03")
        self.overlaps("s2_03", [("thumb", thumb), ("fsmall", fsmall), ("quote", quote), ("gloss", gloss),
                                ("tag", tag3), ("src", src3), ("cap_top", cap_top), ("cap_bot", cap_bot),
                                ("c_air", c_air), ("c_sol", c_sol)])   # callouts sit inside the panel on purpose
        self.covers("s2_03", [("c_air", c_air), ("c_sol", c_sol)])
        for nm, m in (("c_air", c_air), ("c_sol", c_sol)):
            if not (m.get_left()[0] > pframe.get_left()[0] and m.get_right()[0] < pframe.get_right()[0]
                    and m.get_bottom()[1] > pframe.get_bottom()[1] and m.get_top()[1] < pframe.get_top()[1]):
                print(f"[seg2] OVERLAP s2_03: {nm} leaves the panel")

        # ============================================================ s2_04  color depends on direction
        self.cue("s2_04")
        fx_dir = fx.copy()
        for k in (4, 10):
            fx_dir[k].set_color(HL)
        q_pt = P(*Q_XY)

        def hollow_mark(r=0.1):
            """Open ring = a point that is NOT on this slice (Q sits near the top of the sphere)."""
            return VGroup(Circle(radius=r).set_stroke(BLACK, 6), Circle(radius=r).set_stroke(WHITE, 3))

        qdot = hollow_mark().move_to(q_pt).set_z_index(7)
        sph_lab = en("red sphere", FS_SMALL, RED_B)
        sph_lab.move_to(P(SPH_C[0], SPH_C[1] - SPH_R) + DOWN * 0.28)
        sph_lab_bg = BackgroundRectangle(sph_lab, color=BG, fill_opacity=0.85, buff=0.06)
        sph_grp = VGroup(sph_lab_bg, sph_lab).set_z_index(6)

        def eye_group(eye, col, text):
            az = np.radians(eye[0])
            u = np.array([np.cos(az), np.sin(az), 0.0])
            e = eye_icon().move_to(q_pt + u * EYE_DIST)
            ln = DashedLine(e.get_center() - u * 0.38, q_pt + u * 0.12, dash_length=0.12).set_stroke(GREY_A, 2.5)
            sw = Square(0.62).set_fill(rgb_to_color(col), 1).set_stroke(WHITE, 2)
            sw.next_to(e, RIGHT, buff=0.35)
            lab = en(text, FS_SMALL, TXT).next_to(sw, RIGHT, buff=0.2)
            return e, ln, sw, lab

        eA, lnA, swA, labA = eye_group(EYE_A, COL_A, "sees a highlight")
        eB, lnB, swB, labB = eye_group(EYE_B, COL_B, "plain red")
        cap4a = en("Same point, different direction", FS_LABEL, WHITE, weight=BOLD)
        cap4b = en("→ different color", FS_LABEL, WHITE, weight=BOLD)
        cap4 = VGroup(cap4a, cap4b).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        leg_q = VGroup(hollow_mark(0.09), en("point near the top of the sphere, seen from above", FS_SMALL, TXT)
                       ).arrange(RIGHT, buff=0.15)
        leg_e = en("both eyes look down on it from above", FS_SMALL, TXT)
        legend = VGroup(leg_q, leg_e).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        leg_e.align_to(leg_q[1], LEFT)
        onlyg = en("Only our sphere is shiny; the rest is matte", FS_SMALL, DIM)
        mid4 = VGroup(cap4, legend.copy(), onlyg.copy()).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        y_mid = (swB.get_bottom()[1] + max(swA.get_top()[1], labA.get_top()[1])) / 2
        mid4.move_to([swB.get_left()[0] + mid4.width / 2, y_mid, 0])
        legend.move_to(mid4[1])
        onlyg.move_to(mid4[2])
        tag4 = kind_tag("Illustration", "colors: Blinn-Phong, our scene's values")
        src4 = source_tag("NeRF arXiv:2003.08934 · §3, p.5")

        w = self.fit("s2_04", 0.35, 0.7, 1.2, 1.2, 1.0, 1.1)
        self.play(FadeOut(VGroup(pr, c_air, c_sol, lead_sol, quote, gloss, tag3, src3)), run_time=w[0])
        self.play(FadeIn(qdot, scale=1.5), FadeIn(sph_grp), FadeIn(tag4), FadeIn(src4), FadeIn(cap4, shift=UP * 0.1),
                  FadeIn(leg_q), Transform(fx, fx_dir), run_time=w[1])
        self.play(FadeIn(eB), Create(lnB), FadeIn(swB), FadeIn(labB), FadeIn(leg_e), run_time=w[2])
        self.play(FadeIn(eA), Create(lnA), FadeIn(swA), FadeIn(labA), run_time=w[3])
        self.play(Circumscribe(swA, color=HL, buff=0.08), run_time=w[4])
        self.play(FadeIn(onlyg), Indicate(sph_lab, color=RED_A, scale_factor=1.0), run_time=w[5])
        self.check_safe("s2_04")
        self.overlaps("s2_04", [("thumb", thumb), ("fsmall", fsmall), ("tag", tag4), ("src", src4),
                                ("cap_top", cap_top), ("cap_bot", cap_bot), ("panel", pframe), ("eyeA", eA),
                                ("eyeB", eB), ("swA", swA), ("swB", swB), ("labA", labA), ("labB", labB),
                                ("cap4", cap4), ("legend", legend), ("only", onlyg)])
        self.overlaps("s2_04 panel", [("sph_lab", sph_lab), ("qdot", qdot)])
        self.covers("s2_04", [("sph_lab", sph_grp)])

        # ============================================================ s2_05  nobody tells us sigma mid-air
        self.cue("s2_05")
        known = en("every pixel had a known answer", FS_SMALL, WHITE)
        known.next_to(thumb.swatch, RIGHT, buff=0.3)
        known_box = SurroundingRectangle(thumb.swatch, buff=0.06).set_stroke(WHITE, 2.5)
        tag5 = kind_tag("Our experiment", "our scene")
        fx_q = fx.copy()
        for k in (4,):
            fx_q[k].set_color(WHITE)
        for k in (8, 10):
            fx_q[k].set_color(HL)
        m_pt = P(*MID_XY)
        mdot = Dot(m_pt, radius=0.08, color=HL).set_stroke(BLACK, 2).set_z_index(7)
        # one callout with a leader line: big "?" + "σ here = ? / color = ?", parked in empty air below the point
        qmark = Text("?", font=ZH, font_size=52, color=HL, weight=BOLD)
        ql = VGroup(en("σ here = ?", FS_LABEL, HL), en("color = ?", FS_LABEL, HL)).arrange(DOWN, buff=0.1,
                                                                                         aligned_edge=LEFT)
        qin = VGroup(qmark, ql).arrange(RIGHT, buff=0.15)
        qbox = SurroundingRectangle(qin, buff=0.12, corner_radius=0.08).set_stroke(HL, 2).set_fill(BG, 0.88)
        qlab = VGroup(qbox, qin).set_z_index(8)
        qlab.move_to([pframe.get_left()[0] + 0.1 + qlab.width / 2, mdot.get_bottom()[1] - 0.3 - qlab.height / 2, 0])
        while covered_objects(qlab) and qlab.get_bottom()[1] > pframe.get_bottom()[1] + 0.1:
            qlab.shift(DOWN * 0.02)     # keep it off the sphere / box in the slice
        q_lead = Line(mdot.get_center(), [mdot.get_center()[0], qbox.get_top()[1], 0], buff=0.1)
        q_lead.set_stroke(HL, 2).set_z_index(7)
        print(f"[seg2] s2_05 callout x[{qlab.get_left()[0]:.2f},{qlab.get_right()[0]:.2f}] "
              f"y[{qlab.get_bottom()[1]:.2f},{qlab.get_top()[1]:.2f}] covers={covered_objects(qlab)}")
        if PHOTO is not None:
            photo = image_mob(PHOTO, height=2.75)
        else:
            photo = pending_box(2.75, 2.75, "DATA PENDING\nhero/trainviews")
        photo.move_to([RIGHT_X + 0.3 + 2.75 / 2 + 1.2, -0.85, 0])
        phframe = SurroundingRectangle(photo, buff=0).set_stroke(GREY_B, 2)
        ph_title = en("All we have: photos", FS_LABEL, WHITE, weight=BOLD).next_to(phframe, UP, buff=0.2)
        ph_cap = en("Our experiment · our scene", FS_SMALL, DIM, t2c={"Our experiment": ORANGE})
        ph_cap.next_to(phframe, DOWN, buff=0.14)
        ph = Group(photo, phframe)

        w = self.fit("s2_05", 0.3, 0.7, 0.5, 1.0, 0.9, 1.0)
        self.play(FadeOut(VGroup(qdot, sph_grp, eA, eB, lnA, lnB, swA, swB, labA, labB, cap4, legend, onlyg,
                                 tag4, src4)), run_time=w[0])
        self.play(FadeOut(dimmer), Create(known_box), FadeIn(known, shift=RIGHT * 0.1), FadeIn(tag5),
                  run_time=w[1])
        self.wait(w[2])
        self.play(FadeIn(dimmer), FadeOut(known_box), FadeOut(known), FadeIn(mdot, scale=1.5),
                  Create(q_lead), FadeIn(qlab), Transform(fx, fx_q), run_time=w[3])
        self.play(Indicate(qmark, color=WHITE, scale_factor=1.0), run_time=w[4])
        self.play(FadeIn(ph, shift=LEFT * 0.2), FadeIn(ph_title), FadeIn(ph_cap), run_time=w[5])
        self.check_safe("s2_05")
        self.overlaps("s2_05", [("thumb", thumb), ("fsmall", fsmall), ("cap_top", cap_top), ("cap_bot", cap_bot),
                                ("panel", pframe), ("photo", ph), ("ph_title", ph_title), ("ph_cap", ph_cap),
                                ("tag", tag5)])
        self.overlaps("s2_05 known", [("known", known), ("fsmall", fsmall), ("tag", tag5)])
        self.overlaps("s2_05 panel", [("mdot", mdot), ("qlab", qlab)])
        self.covers("s2_05", [("qlab", qlab)])

        self.finish()
