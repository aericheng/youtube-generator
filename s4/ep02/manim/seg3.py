"""Segment 3: one pixel is one ray (s3_01 .. s3_06).

    python render.py 3 [--draft]

A 2D "flatland" top view of our scene: a pinhole camera with 8 pixels, the ray
r(t) = o + t d through one pixel, near/far where the ray enters/leaves the scene box
[-1, 1]^2, samples along it, each sample asking F_Theta for (sigma, c).

All geometry is computed here: object outlines come from the scene parameters that
exp/scene.py wrote into exp/data/transforms.json ("scene"), ray/object intersections,
near/far, sample positions and pixel directions are closed-form 2D maths below.
On-screen numbers (400 x 400 = 160,000, 4,096, 128) are read from exp/ and printed.

Reusing the flatland in other segments (segments 4 and 5)
---------------------------------------------------------
Importing this module has no side effects (no file reads, no prints, no rendering);
the scene parameters are read lazily on first use.

    from seg3 import (flatland, Flatland, cam_a, cam_mob, ray_line, ray_geometry, train_cams_2d,
                      first_hit, box_interval, Cam2D, HIT_PIX, RAY_COL, O_COL, D_COL)

    fl = flatland(objects=("box",))          # scene box + only the box + camera A (fl.cam, fl.cam_m)
    # or, step by step:
    fl = Flatland(objects=("box",))          # scene box + only the box (default: box, sphere, 3 pillars)
    cam = cam_a()                            # camera A on the left (8 pixels, FOV of our dataset)
    cm = fl.add_cam(cam, lit=(HIT_PIX,))     # VGroup with .pixels, .frustum, .o_dot; added to fl
    camB = Cam2D(o=(x, y), fwd_deg=a, focal=cam.focal)   # any other camera (scene units, degrees)
    g = ray_geometry(cam, HIT_PIX)           # dict: o, d, t_hit, hit (object name), t_n, t_f
    ray = ray_line(fl, cam, HIT_PIX, 0, g["t_f"])   # Line from r(0) to r(t_f) in screen space
    fl.P((x, y))                             # scene (x, y) -> screen point; follows fl moves/scales
    self.add(fl, ray)
    cams = train_cams_2d([0, 13, 59])        # 2D projections of our training cameras (Cam2D list)

``Flatland(center=..., scale=...)`` sets where the scene box [-1, 1]^2 sits on screen
(scale = screen units per scene unit).  Everything in ``fl`` can be moved/scaled as a
group; ``fl.P`` always uses the current position of the scene box.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, replace
from functools import lru_cache

from common import *  # noqa: F401,F403

# ------------------------------------------------------------------ colours (keep in segments 4, 5)
RAY_COL = WHITE          # the ray
O_COL = PINK             # camera centre o
D_COL = GREEN_C          # direction d
PIX_HL = HL              # the lit pixel
SIGMA_COL = BLUE_C       # density sigma (README palette)
SURF_COL = ORANGE        # surface (README palette)
INSIDE_COL = BLUE_D      # inside (README palette)
ERR_COL = RED_C          # photo error flowing back

# ------------------------------------------------------------------ flatland layout (screen units)
FL_SCALE = 1.8                            # screen units per scene unit
FL_CENTER = np.array([-1.37, -1.05, 0.0])  # screen position of the scene origin
OBJ_ALL = ("box", "sphere", "pillar_thick", "pillar_mid", "pillar_thin")

# camera A (scene units): on the -x side, looking +x, 8 pixels; pixel 5 (index 4, from the top) is the one we follow
N_PIX = 8
HIT_PIX = 4
CAM_A_X = -2.6
PIX_A = 0.12
PIX_TRAIN = 0.06                          # smaller camera icons for the training cameras
N_SHOW = 16                               # samples drawn along the ray
SIGMA_BAR_H = 0.7                         # illustrative bar height for "sigma large" (not data)


# ------------------------------------------------------------------ data (lazy: nothing runs at import)
@lru_cache(maxsize=None)
def scene_spec():
    """exp/data/transforms.json: dataset written by exp/scene.py (scene parameters, cameras, W, H, FOV)."""
    return json.loads((EXP_DIR / "data" / "transforms.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def train_config():
    """Training settings of our main run (rays per step, samples per ray, resolution)."""
    p = need("A/runs/hash_T19_s0/result.json")
    if p is None:
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    return dict(batch_rays=int(r["spec"]["train"]["batch_rays"]), n_samples=int(r["spec"]["train"]["n_samples"]),
                resolution=tuple(r["resolution"]))


# ------------------------------------------------------------------ 2D geometry (scene units)
def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


@dataclass(frozen=True)
class Box2D:
    c: tuple
    h: tuple
    ang: float           # radians

    def R(self):
        return _rot(self.ang)

    def corners(self):
        R, c = self.R(), np.array(self.c)
        return [c + R @ np.array(s) for s in ((self.h[0], self.h[1]), (-self.h[0], self.h[1]),
                                              (-self.h[0], -self.h[1]), (self.h[0], -self.h[1]))]

    def isect(self, o, d, eps=1e-9):
        R = self.R()
        lo, ld = R.T @ (np.asarray(o) - self.c), R.T @ np.asarray(d)
        t0, t1 = -np.inf, np.inf
        for a in range(2):
            if abs(ld[a]) < 1e-12:
                if abs(lo[a]) > self.h[a]:
                    return np.inf
                continue
            ta, tb = (-self.h[a] - lo[a]) / ld[a], (self.h[a] - lo[a]) / ld[a]
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1 or t1 < eps:
            return np.inf
        return t0 if t0 > eps else t1

    def contains(self, p):
        lp = self.R().T @ (np.asarray(p) - self.c)
        return bool(abs(lp[0]) <= self.h[0] and abs(lp[1]) <= self.h[1])

    def face_toward(self, direction):
        """Midpoint of the face whose outward normal points most along ``direction``."""
        R, c = self.R(), np.array(self.c)
        best = None
        for a in range(2):
            for s in (1, -1):
                n = s * R[:, a]
                score = float(n @ np.asarray(direction))
                if best is None or score > best[0]:
                    best = (score, c + n * self.h[a])
        return best[1]


@dataclass(frozen=True)
class Circle2D:
    c: tuple
    r: float

    def isect(self, o, d, eps=1e-9):
        oc = np.asarray(o) - self.c
        d = np.asarray(d)
        b = oc @ d
        cc = oc @ oc - self.r ** 2
        disc = b * b - cc
        if disc < 0:
            return np.inf
        s = math.sqrt(disc)
        for t in (-b - s, -b + s):
            if t > eps:
                return t
        return np.inf

    def contains(self, p):
        return bool(np.linalg.norm(np.asarray(p) - self.c) <= self.r)


@lru_cache(maxsize=None)
def objects_2d():
    """Top-view (xy) projection of the scene objects: rotated square, sphere's circle, pillar circles."""
    out = {}
    for ob in scene_spec()["scene"]["objects"]:
        name = ob["name"]
        if ob["kind"] == "box":
            out[name] = Box2D(tuple(ob["center"][:2]), tuple(ob["half"][:2]), math.radians(ob["rot_z_deg"]))
        elif ob["kind"] == "sphere":
            out[name] = Circle2D(tuple(ob["center"][:2]), float(ob["radius"]))
        elif ob["kind"] == "cylinder" and list(ob["axis"]) == [0, 0, 1] and name.startswith("pillar"):
            out[name] = Circle2D(tuple(ob["center"][:2]), float(ob["radius"]))
    return out


def first_hit(o, d, names=OBJ_ALL):
    """(t, name) of the first object hit by o + t d (t in scene units, d unit); (inf, None) if none."""
    best = (np.inf, None)
    objs = objects_2d()
    for n in names:
        t = objs[n].isect(o, d)
        if t < best[0]:
            best = (t, n)
    return best


def box_interval(o, d, lo=None, hi=None):
    """(t_n, t_f): where o + t d enters and leaves the scene box [lo, hi]^2 (slab method); None if it misses."""
    lo = scene_spec()["scene"]["bound"][0] if lo is None else lo
    hi = scene_spec()["scene"]["bound"][1] if hi is None else hi
    t0, t1 = -np.inf, np.inf
    for a in range(2):
        if abs(d[a]) < 1e-12:
            if not lo <= o[a] <= hi:
                return None
            continue
        ta, tb = (lo - o[a]) / d[a], (hi - o[a]) / d[a]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    if t0 > t1 or t1 <= 0:
        return None
    return max(t0, 0.0), t1


def inside_any(p, names=OBJ_ALL):
    objs = objects_2d()
    return next((n for n in names if objs[n].contains(p)), None)


@dataclass(frozen=True)
class Cam2D:
    """Pinhole camera in the plane.  Pixel k = 0 is on the camera's left (screen top for camera A)."""
    o: tuple
    fwd_deg: float
    focal: float          # distance o -> image plane (scene units)
    n_pix: int = N_PIX
    pix: float = PIX_A    # pixel size (scene units)

    @property
    def fwd(self):
        a = math.radians(self.fwd_deg)
        return np.array([math.cos(a), math.sin(a)])

    @property
    def perp(self):
        f = self.fwd
        return np.array([-f[1], f[0]])

    def pixel_center(self, k):
        return np.array(self.o) + self.focal * self.fwd + ((self.n_pix - 1) / 2 - k) * self.pix * self.perp

    def pixel_corners(self, k):
        c, h = self.pixel_center(k), self.pix / 2
        return [c + sf * h * self.fwd + sp * h * self.perp for sf, sp in ((-1, 1), (1, 1), (1, -1), (-1, -1))]

    def dir(self, k):
        v = self.pixel_center(k) - np.array(self.o)
        return v / np.linalg.norm(v)

    def plane_ends(self):
        c = np.array(self.o) + self.focal * self.fwd
        h = self.n_pix * self.pix / 2
        return c + h * self.perp, c - h * self.perp


def focal_for(n_pix, pix):
    """Focal length that gives our dataset's field of view (transforms.json fov_deg) to n_pix pixels."""
    return (n_pix * pix / 2) / math.tan(math.radians(scene_spec()["fov_deg"]) / 2)


@lru_cache(maxsize=None)
def cam_a():
    """Camera A: o at x = CAM_A_X, looking +x, height chosen so the ray of pixel HIT_PIX
    hits the middle of the box face that faces the camera."""
    f = focal_for(N_PIX, PIX_A)
    box = objects_2d()["box"]
    mid = box.face_toward((-1.0, 0.0))
    slope = ((N_PIX - 1) / 2 - HIT_PIX) * PIX_A / f
    oy = mid[1] - slope * (mid[0] - CAM_A_X)
    return Cam2D(o=(CAM_A_X, float(oy)), fwd_deg=0.0, focal=f)


def ray_geometry(cam, k, names=OBJ_ALL):
    o, d = np.array(cam.o), cam.dir(k)
    t_hit, hit = first_hit(o, d, names)
    iv = box_interval(o, d)
    t_n, t_f = iv if iv is not None else (None, None)
    return dict(o=o, d=d, t_hit=t_hit, hit=hit, t_n=t_n, t_f=t_f)


def train_cams_2d(views=None, pix=PIX_TRAIN, n_pix=N_PIX):
    """2D (xy) projections of our training cameras (train view ids; default: train_subsets['3'],
    the first 3 cameras of the farthest-point order, which hero/trainviews/cameras.json also contains).
    Position = camera centre's xy; direction = the camera's forward axis projected onto xy."""
    tf = scene_spec()
    views = list(tf["train_subsets"]["3"]) if views is None else list(views)
    f = focal_for(n_pix, pix)
    out = []
    for k in views:
        M = np.array(tf["frames"]["train"][k]["c2w"])
        fwd = -M[:2, 2]
        out.append(Cam2D(o=(float(M[0, 3]), float(M[1, 3])), fwd_deg=math.degrees(math.atan2(fwd[1], fwd[0])),
                         focal=f, n_pix=n_pix, pix=pix))
    return out


# ------------------------------------------------------------------ mobjects
class Flatland(VGroup):
    """Scene box [-1, 1]^2 (dashed) + object outlines.  ``fl.P(p)`` maps scene (x, y) to screen."""

    def __init__(self, center=FL_CENTER, scale=FL_SCALE, objects=OBJ_ALL, label=True):
        super().__init__()
        center = np.asarray(center, dtype=float)
        # two invisible anchors carry the mapping through any move/scale of the group
        self._a0 = VectorizedPoint(center)
        self._a1 = VectorizedPoint(center + np.array([scale, 0.0, 0.0]))
        self.add(self._a0, self._a1)
        sq = Square(side_length=2 * scale).move_to(center)
        self.scene_box = DashedVMobject(sq, num_dashes=64, dashed_ratio=0.55).set_stroke(DIM, SW_THIN + 0.5)
        self.add(self.scene_box)
        self.box_label = None
        if label:
            lo, hi = scene_spec()["scene"]["bound"]
            num = lambda v: f"{v:g}".replace("-", "−")
            self.box_label = en(f"scene box [{num(lo)}, {num(hi)}]²", FS_SMALL, DIM)
            corner = self.P((lo, lo))
            self.box_label.move_to(corner + np.array([0.12 + self.box_label.width / 2,
                                                      0.12 + self.box_label.height / 2, 0]))
            self.add(self.box_label)
        self.obj = {}
        self.objs = VGroup()
        for n in objects:
            g = objects_2d()[n]
            if isinstance(g, Box2D):
                m = Polygon(*[self.P(p) for p in g.corners()])
            else:
                m = Circle(radius=g.r * scale).move_to(self.P(g.c))
            m.set_stroke(SURF_COL, SW_MAIN - 1 if isinstance(g, Box2D) or g.r * scale > 0.2 else 2)
            m.set_fill(INSIDE_COL, 0.35)
            self.obj[n] = m
            self.objs.add(m)
        self.add(self.objs)

    @property
    def S(self):
        return float(self._a1.get_center()[0] - self._a0.get_center()[0])

    def P(self, p):
        c = self._a0.get_center()
        return c + self.S * np.array([p[0], p[1], 0.0])

    def add_cam(self, cam, **kw):
        m = cam_mob(self, cam, **kw)
        self.add(m)
        return m


def flatland(center=FL_CENTER, scale=FL_SCALE, objects=OBJ_ALL, label=True, cam=True):
    """Convenience builder: Flatland plus camera A (``fl.cam`` = Cam2D, ``fl.cam_m`` = its icon), no ray."""
    fl = Flatland(center=center, scale=scale, objects=objects, label=label)
    fl.cam = fl.cam_m = None
    if cam:
        fl.cam = cam_a()
        fl.cam_m = fl.add_cam(fl.cam)
    return fl


def cam_mob(fl, cam, lit=(), lit_color=PIX_HL, dot_r=0.07, pix_stroke=2.0):
    """Camera icon in screen space: frustum lines, pixel squares (``.pixels``), centre dot (``.o_dot``)."""
    o = fl.P(cam.o)
    e0, e1 = cam.plane_ends()
    fr = VGroup(Line(o, fl.P(e0)), Line(o, fl.P(e1))).set_stroke(DIM, SW_THIN)
    px = VGroup()
    for k in range(cam.n_pix):
        sq = Polygon(*[fl.P(p) for p in cam.pixel_corners(k)])
        sq.set_stroke(TXT, pix_stroke)
        sq.set_fill(lit_color if k in lit else "#202020", 0.95 if k in lit else 1.0)
        px.add(sq)
    px.set_z_index(3)
    dot = Dot(o, radius=dot_r, color=O_COL).set_z_index(4)
    g = VGroup(fr, px, dot)
    g.frustum, g.pixels, g.o_dot = fr, px, dot
    return g


def ray_line(fl, cam, k, t0, t1, color=RAY_COL, width=SW_MAIN - 1, opacity=1.0):
    o, d = np.array(cam.o), cam.dir(k)
    ln = Line(fl.P(o + t0 * d), fl.P(o + t1 * d)).set_stroke(color, width, opacity)
    ln.set_z_index(2)
    return ln


def _fmt(n: int) -> str:
    return f"{n:,}"


# ------------------------------------------------------------------ scene
class Seg3(SegScene):
    SEG = 3

    def construct(self):
        sys.stdout.reconfigure(encoding="utf-8")
        spec = scene_spec()
        W, H = int(spec["W"]), int(spec["H"])
        n_rays_img = W * H
        tc = train_config()
        batch = tc["batch_rays"] if tc else None
        n_samp = tc["n_samples"] if tc else None
        if tc and tuple(tc["resolution"]) != (H, W) and tuple(tc["resolution"]) != (W, H):
            print(f"[seg3] WARNING resolution mismatch: run {tc['resolution']} vs data {W}x{H}")

        fl = Flatland()
        cam = cam_a()
        cm = fl.add_cam(cam)
        g = ray_geometry(cam, HIT_PIX)
        assert g["hit"] == "box", g
        assert g["t_n"] is not None and g["t_n"] < g["t_hit"] < g["t_f"], g
        o, d = g["o"], g["d"]
        t_n, t_f, t_hit = g["t_n"], g["t_f"], g["t_hit"]
        face_mid = objects_2d()["box"].face_toward((-1.0, 0.0))
        hit_p = o + t_hit * d
        ts = [t_n + (t_f - t_n) * (i + 0.5) / N_SHOW for i in range(N_SHOW)]
        inside = [inside_any(o + t * d) for t in ts]
        # pixel check: the ray passes through the centre of pixel HIT_PIX
        pc = cam.pixel_center(HIT_PIX)
        t_pc = float((pc - o) @ d)
        pix_err = float(np.linalg.norm(o + t_pc * d - pc))
        assert pix_err < 1e-9
        print(f"[seg3] camera A: o = ({cam.o[0]:.4f}, {cam.o[1]:.4f}), focal = {cam.focal:.4f}, "
              f"FOV = {spec['fov_deg']} deg, {N_PIX} pixels of {PIX_A}")
        print(f"[seg3] pixel {HIT_PIX + 1} (from top): d = ({d[0]:.5f}, {d[1]:.5f}); passes pixel centre, err {pix_err:.1e}")
        print(f"[seg3] first hit: {g['hit']} at t = {t_hit:.4f}, point ({hit_p[0]:.4f}, {hit_p[1]:.4f}); "
              f"face midpoint ({face_mid[0]:.4f}, {face_mid[1]:.4f})")
        print(f"[seg3] near/far (scene box): t_n = {t_n:.4f}, t_f = {t_f:.4f}")
        print(f"[seg3] {N_SHOW} samples, inside an object: {sum(x is not None for x in inside)} "
              f"({[i for i, x in enumerate(inside) if x]})")
        print(f"[seg3] image {W} x {H} = {n_rays_img} rays; batch_rays = {batch}; n_samples = {n_samp} "
              f"(A/runs/hash_T19_s0/result.json)")

        tag = kind_tag("Illustration")
        o_s = fl.P(o)

        # ============================================================ s3_01
        self.cue("s3_01")
        card = en("one pixel = one ray", FS_BODY, WHITE)
        card.move_to([SAFE_LEFT + card.width / 2, SAFE_TOP - card.height / 2, 0])
        cam_lab = VGroup(en("camera", FS_SMALL, DIM), en("center", FS_SMALL, DIM)).arrange(DOWN, buff=0.06)
        cam_lab.move_to([SAFE_LEFT + cam_lab.width / 2, o_s[1] - 0.32 - cam_lab.height / 2, 0])
        pix_lab = en("pixels", FS_SMALL, DIM)

        def place_pix_lab(m, c):
            """Right-aligned to the image plane, just above its highest point (follows the camera)."""
            pts = np.array([fl.P(p) for k in range(c.n_pix) for p in c.pixel_corners(k)])
            m.move_to([pts[:, 0].max() - m.width / 2, pts[:, 1].max() + 0.12 + m.height / 2, 0])

        place_pix_lab(pix_lab, cam)
        ray = ray_line(fl, cam, HIT_PIX, 0, t_hit)
        hit_dot = Dot(fl.P(hit_p), radius=0.07, color=SURF_COL).set_z_index(5)

        items = VGroup(en("position", FS_LABEL, TXT), en("direction", FS_LABEL, TXT),
                       en("focal length", FS_LABEL, TXT)).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        items.move_to([SAFE_LEFT + items.width / 2, card.get_bottom()[1] - 0.35 - items.height / 2, 0])
        pose_br = Brace(VGroup(items[0], items[1]), RIGHT, buff=0.15, color=DIM)
        pose_lab = en("camera pose", FS_LABEL, WHITE).next_to(pose_br, RIGHT, buff=0.12)
        src_pose = source_tag("NeRF arXiv:2003.08934 · §5.3, p.8–9")

        w = self.fit("s3_01", 1.3, 0.8, 1.2, 0.5, 1.3, 1.3, 1.3, 1.1)
        self.play(FadeIn(fl), FadeIn(cam_lab), FadeIn(pix_lab), FadeIn(tag), run_time=w[0])
        self.play(cm.pixels[HIT_PIX].animate.set_fill(PIX_HL, 0.95), FadeIn(card), run_time=w[1])
        self.play(Create(ray), run_time=w[2])
        self.play(FadeIn(hit_dot, scale=0.4), Flash(hit_dot, color=SURF_COL, flash_radius=0.25, line_length=0.12),
                  run_time=w[3])

        # position / direction / focal length: the camera moves, the ray follows (trackers + rebuild)
        dy, yaw, fk = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(1.0)

        def cam_now():
            return replace(cam, o=(cam.o[0], cam.o[1] + dy.get_value()), fwd_deg=yaw.get_value(),
                           focal=cam.focal * fk.get_value())

        def hit_now(c):
            gg = ray_geometry(c, HIT_PIX)
            if np.isfinite(gg["t_hit"]):
                return gg["t_hit"], True
            return (gg["t_f"] if gg["t_f"] is not None else 3.0), False

        def upd_cam(m):
            m.become(cam_mob(fl, cam_now(), lit=(HIT_PIX,)))

        def upd_ray(m):
            c = cam_now()
            m.become(ray_line(fl, c, HIT_PIX, 0, hit_now(c)[0]))
            m.set_z_index(2)

        def upd_hit(m):
            c = cam_now()
            t, ok = hit_now(c)
            m.move_to(fl.P(np.array(c.o) + t * c.dir(HIT_PIX)))
            m.set_opacity(1 if ok else 0)

        y_br = fl.P(cam.plane_ends()[1])[1] - 0.12

        def make_fbr():
            c = cam_now()
            a = np.array([fl.P(c.o)[0], y_br, 0])
            b = np.array([fl.P(np.array(c.o) + c.focal * c.fwd)[0], y_br, 0])
            return BraceBetweenPoints(a, b, DOWN, buff=0.0, color=HL)

        fbr = make_fbr()

        def attach():
            cm.add_updater(upd_cam)
            ray.add_updater(upd_ray)
            hit_dot.add_updater(upd_hit)
            pix_lab.add_updater(lambda m: place_pix_lab(m, cam_now()))

        def detach():
            for m in (cm, ray, hit_dot, fbr, pix_lab):
                m.clear_updaters()

        attach()
        for it in items:
            it.set_color(HL)
        self.play(FadeIn(items[0]),
                  dy.animate(rate_func=there_and_back).set_value(0.12), run_time=w[4])
        self.play(items[0].animate.set_color(TXT), FadeIn(items[1]),
                  yaw.animate(rate_func=lambda t: math.sin(2 * math.pi * t)).set_value(6.0), run_time=w[5])
        self.play(items[1].animate.set_color(TXT), FadeIn(items[2]), FadeIn(fbr), run_time=0.3 * w[6])
        fbr.add_updater(lambda m: m.become(make_fbr()))
        self.play(fk.animate(rate_func=there_and_back).set_value(0.72), run_time=0.7 * w[6])
        detach()
        dy.set_value(0.0), yaw.set_value(0.0), fk.set_value(1.0)
        cm.become(cam_mob(fl, cam, lit=(HIT_PIX,)))
        ray.become(ray_line(fl, cam, HIT_PIX, 0, t_hit)).set_z_index(2)
        hit_dot.move_to(fl.P(hit_p)).set_opacity(1)
        place_pix_lab(pix_lab, cam)
        fbr.become(make_fbr())
        self.play(items[2].animate.set_color(TXT), FadeOut(fbr), GrowFromCenter(pose_br), FadeIn(pose_lab),
                  FadeIn(src_pose), run_time=w[7])
        self.check_safe("s3_01")

        # ============================================================ s3_02
        self.cue("s3_02")
        formula = MathTex(r"\mathbf{r}(t)", "=", r"\mathbf{o}", "+", "t", r"\mathbf{d}", font_size=50)
        formula[2].set_color(O_COL)
        formula[5].set_color(D_COL)
        formula.move_to([SAFE_LEFT + formula.width / 2, card.get_bottom()[1] - 0.45 - formula.height / 2, 0])
        o_lab = MathTex(r"\mathbf{o}", font_size=40, color=O_COL).move_to(o_s + np.array([0, 0.3, 0]))
        d_len = 1.15
        d_s = np.array([d[0], d[1], 0.0])
        d_arrow = Arrow(o_s, o_s + d_len * d_s, buff=0, color=D_COL, stroke_width=6,
                        max_tip_length_to_length_ratio=0.22).set_z_index(5)
        d_lab = MathTex(r"\mathbf{d}", font_size=40, color=D_COL)
        d_lab.move_to(o_s + 1.3 * d_s + np.array([0, 0.2, 0]))
        src_ray = source_tag("NeRF arXiv:2003.08934 · §4, p.5")

        tt = ValueTracker(0.0)
        t_seg = Line(o_s, o_s + 0.001 * d_s).set_stroke(HL, SW_MAIN + 2).set_z_index(3)
        t_dot = Dot(o_s, radius=0.07, color=HL).set_z_index(6)

        def upd_tseg(m):
            m.put_start_and_end_on(o_s, fl.P(o + max(tt.get_value(), 1e-3) * d))

        def upd_tdot(m):
            m.move_to(fl.P(o + tt.get_value() * d))

        t_mid = fl.P(o + 0.6 * t_n * d)
        t_lab = MathTex("t", font_size=40, color=HL).move_to(t_mid + np.array([0, -0.3, 0]))

        w = self.fit("s3_02", 0.9, 1.1, 1.1, 2.0)      # formula written ~1.2 s after the voice starts
        self.play(FadeOut(items), FadeOut(pose_br), FadeOut(pose_lab), FadeOut(pix_lab), FadeOut(src_pose),
                  run_time=0.2 * w[0])
        self.play(Write(formula), FadeIn(src_ray), run_time=0.8 * w[0])
        self.play(FadeIn(o_lab, scale=0.6), Indicate(formula[2], color=O_COL),
                  Flash(cm.o_dot, color=O_COL, flash_radius=0.22, line_length=0.1), run_time=w[1])
        self.play(GrowArrow(d_arrow), FadeIn(d_lab), Indicate(formula[5], color=D_COL), run_time=w[2])
        t_seg.add_updater(upd_tseg)
        t_dot.add_updater(upd_tdot)
        self.add(t_seg, t_dot)
        self.play(tt.animate.set_value(t_n), Indicate(formula[4], color=HL), run_time=0.7 * w[3])
        t_seg.clear_updaters()
        t_dot.clear_updaters()
        self.play(FadeIn(t_lab), run_time=0.3 * w[3])
        self.check_safe("s3_02")

        # ============================================================ s3_03
        self.cue("s3_03")
        ray_pre = ray_line(fl, cam, HIT_PIX, 0, t_n)
        ray_in = ray_line(fl, cam, HIT_PIX, t_n, t_hit)
        ray_ext = ray_line(fl, cam, HIT_PIX, t_hit, t_f)
        p_n, p_f = fl.P(o + t_n * d), fl.P(o + t_f * d)

        def flag(p, sym, word):
            tick = Line(p + 0.17 * UP, p + 0.17 * DOWN).set_stroke(HL, SW_MAIN)
            lab = VGroup(MathTex(sym, font_size=36, color=HL), en(word, FS_SMALL, HL)).arrange(DOWN, buff=0.06)
            lab.next_to(p, DOWN, buff=0.25)
            return VGroup(tick, lab).set_z_index(6)

        flag_n = flag(p_n, "t_n", "near")
        flag_f = flag(p_f, "t_f", "far")
        flag_n[1].shift((p_n[0] + 0.08 - flag_n[1].get_left()[0]) * RIGHT)   # label inside the box
        flag_f[1].shift((p_f[0] + 0.1 - flag_f[1].get_left()[0]) * RIGHT)    # label outside the box
        R1_Y = -1.75
        note_nf = VGroup(en("our setup:", FS_SMALL, DIM),
                         en("where the ray enters / leaves the box", FS_SMALL, DIM)).arrange(DOWN, buff=0.08,
                                                                                            aligned_edge=LEFT)
        note_nf.move_to([p_f[0] + 0.85 + note_nf.width / 2, R1_Y, 0])

        self.remove(ray)
        self.add(ray_pre, ray_in)
        # spoken text (script.json say_en) has a pause after "near and far."; the "our setup" note lands when
        # "In our setup" is said (word share), the flags and the dimming of the pre-box ray before that
        srow = next((r for r in json.loads((EP_DIR / "script.json").read_text(encoding="utf-8"))
                     if r.get("id") == "s3_03"), {})
        say_w = (srow.get("say_en") or self.tl.by_id["s3_03"].get("en", "")).split()
        i_in = next((i for i, x in enumerate(say_w) if x == "In"), len(say_w) // 2)
        t_in = i_in / max(1, len(say_w)) * self.dur("s3_03")
        print(f"[seg3] s3_03 'In our setup' at word share {i_in}/{len(say_w)} -> {t_in:.2f} s")
        self.play(FadeOut(t_seg), FadeOut(t_dot), FadeOut(t_lab), FadeOut(hit_dot), Create(ray_ext),
                  FadeIn(flag_n, shift=UP * 0.1), FadeIn(flag_f, shift=UP * 0.1), run_time=0.6 * t_in)
        self.play(ray_pre.animate.set_stroke(opacity=0.3), run_time=0.35 * t_in)
        pad = self.rel("s3_03") + t_in - self.now()
        if pad > 1 / self.fps:
            self.wait(pad)
        w = self.fit("s3_03", 1.0)
        self.play(FadeIn(note_nf), Indicate(VGroup(ray_in, ray_ext), color=HL, scale_factor=1.0), run_time=w[0])
        self.check_safe("s3_03")

        # ============================================================ s3_04
        self.cue("s3_04")
        smp = VGroup(*[Dot(fl.P(o + t * d), radius=0.05, color=WHITE).set_z_index(7) for t in ts])
        box_top = fl.P((0, 1))[1]
        chip_y = box_top + 0.25
        base_y = chip_y + 0.14
        xs = [s.get_center()[0] for s in smp]
        pitch = xs[1] - xs[0]
        chip_w = min(0.17, 0.7 * pitch)
        bar_w = min(0.12, 0.5 * pitch)
        bar_h = [SIGMA_BAR_H if x else 0.0 for x in inside]
        albedo = {ob["name"]: ob["albedo"] for ob in spec["scene"]["objects"]}
        chips = VGroup()
        for x, n in zip(xs, inside):
            ch = Square(side_length=chip_w).move_to([x, chip_y, 0])
            if n:
                ch.set_fill(rgb_to_color(albedo[n]), 1.0).set_stroke(WHITE, 1.0)
            else:
                ch.set_fill(GREY_B, 0.25).set_stroke(GREY_B, 1.0)
            chips.add(ch)

        def bar_at(i, frac):
            h = max(0.025, frac * bar_h[i])
            return Rectangle(width=bar_w, height=h).move_to([xs[i], base_y + h / 2, 0]) \
                .set_stroke(width=0).set_fill(SIGMA_COL, 1.0)

        bars = VGroup(*[bar_at(i, 0.0) for i in range(N_SHOW)])
        for b in bars:
            b.set_opacity(0)
        for c_ in chips:
            c_.save_state()
            c_.set_opacity(0)
        lab_sig = en("density σ", FS_SMALL, SIGMA_COL)
        lab_col = en_markup("color <b>c</b>", FS_SMALL, TXT)
        lab_x = max(xs[-1] + 0.35, p_f[0] + 0.3)
        lab_sig.move_to([lab_x + lab_sig.width / 2, base_y + 0.35, 0])
        lab_col.move_to([lab_x + lab_col.width / 2, chip_y, 0])

        f_t = MathTex(r"F_\Theta", font_size=48)
        f_s = MathTex(r"(\mathbf{x},\mathbf{d})\to(\sigma,\mathbf{c})", font_size=28, color=DIM)
        f_txt = VGroup(f_t, f_s).arrange(DOWN, buff=0.1)
        fbox = RoundedRectangle(width=f_txt.width + 0.4, height=f_txt.height + 0.35, corner_radius=0.15,
                                stroke_color=WHITE, stroke_width=SW_MAIN - 1, fill_color="#1c1c1c", fill_opacity=1)
        f_txt.move_to(fbox)
        fbox_g = VGroup(fbox, f_t, f_s).set_z_index(8)
        fbox_g.move_to([p_f[0] + 1.35 + fbox.width / 2, p_f[1] + 0.5, 0])   # right of the box, ray level
        port = fbox.get_left()

        R2_Y = -2.3
        note_n = en(f"{N_SHOW} samples shown · we use {n_samp} per ray" if n_samp else f"{N_SHOW} samples shown",
                    FS_SMALL, TXT)
        note_n.move_to([p_f[0] + 0.85 + note_n.width / 2, R2_Y, 0])
        src_q = source_tag("NeRF arXiv:2003.08934 · §1, p.2 · Fig. 2, p.5")

        GAP = 0.45                      # lag between queries, in units of one query's duration
        prog = ValueTracker(0.0)
        pulses = VGroup(*[Dot(smp[i].get_center(), radius=0.06, color=HL).set_z_index(9) for i in range(N_SHOW)])
        for p_ in pulses:
            p_.set_opacity(0)

        def local(i):
            return prog.get_value() - i * GAP

        def upd_pulse(m, i):
            u = local(i)
            if u <= 0 or u >= 0.85:
                m.set_opacity(0)
                return
            m.set_opacity(1)
            top = np.array([xs[i], base_y + 0.05, 0])
            if u < 0.45:
                m.move_to(interpolate(smp[i].get_center(), port, smooth(u / 0.45)))
            else:
                m.move_to(interpolate(port, top, smooth((u - 0.45) / 0.4)))

        def upd_bar(m, i):
            f = float(np.clip((local(i) - 0.8) / 0.2, 0, 1))
            m.become(bar_at(i, f))
            m.set_opacity(1 if f > 0 else 0)

        def upd_chip(m, i):
            f = float(np.clip((local(i) - 0.8) / 0.2, 0, 1))
            m.restore()
            m.save_state()
            m.set_opacity(m.get_fill_opacity() * f)
            m.set_stroke(opacity=f)

        prog_end = (N_SHOW - 1) * GAP + 1.0
        w = self.fit("s3_04", 1.4, 4.4)
        self.play(FadeOut(note_nf), FadeOut(src_ray), run_time=0.2 * w[0])
        self.play(FadeIn(src_q), LaggedStart(*[FadeIn(s, scale=0.3) for s in smp], lag_ratio=0.12),
                  FadeIn(note_n), FadeIn(fbox_g), FadeIn(lab_sig), FadeIn(lab_col), run_time=0.8 * w[0])
        self.add(pulses, bars, chips)
        for i in range(N_SHOW):
            pulses[i].add_updater(lambda m, i=i: upd_pulse(m, i))
            bars[i].add_updater(lambda m, i=i: upd_bar(m, i))
            chips[i].add_updater(lambda m, i=i: upd_chip(m, i))
        self.play(prog.animate.set_value(prog_end), rate_func=linear, run_time=w[1])
        for grp in (pulses, bars, chips):
            for m in grp:
                m.clear_updaters()
        self.remove(pulses)
        for i in range(N_SHOW):
            bars[i].become(bar_at(i, 1.0)).set_opacity(1)
            chips[i].restore()
        self.check_safe("s3_04")

        # ============================================================ s3_05
        self.cue("s3_05")
        px5 = cm.pixels[HIT_PIX]
        a_start = np.array([xs[0] - chip_w / 2 - 0.12, chip_y, 0])
        a_end = px5.get_right() + np.array([0.05, 0.0, 0])      # middle of the lit pixel's right edge
        q_arrow = CurvedArrow(a_start, a_end, angle=-0.5, color=HL, stroke_width=4, tip_length=0.2).set_z_index(6)
        q_mark = MathTex("?", font_size=56, color=HL)
        q_mark.next_to(a_start, LEFT, buff=0.12)
        comb = VGroup(en("combine →", FS_LABEL, TXT), en("pixel color (next)", FS_LABEL, TXT)) \
            .arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        comb.move_to([q_mark.get_left()[0] - 0.15 - comb.width / 2, q_mark.get_center()[1], 0])
        diff = VGroup(en("differentiable: the photo error", FS_SMALL, TXT),
                      en("flows back to every sample", FS_SMALL, TXT)) \
            .arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        diff[0][:15].set_color(ERR_COL)
        diff.move_to([p_f[0] + 0.85 + diff.width / 2, (R1_Y + R2_Y) / 2, 0])
        src_d = source_tag("NeRF arXiv:2003.08934 · §1, p.2 · §4, p.6")
        back = Line(fl.P(cam.pixel_center(HIT_PIX)), p_f).set_stroke(ERR_COL, SW_MAIN + 3).set_z_index(8)
        back_arrow = CurvedArrow(a_end, a_start, angle=0.5, color=ERR_COL, stroke_width=6).set_z_index(8)

        w = self.fit("s3_05", 0.5, 0.8, 1.4, 0.8, 1.6, 2.4, 1.0)
        self.swap_tag(src_q, src_d, w[0])
        self.play(FadeOut(note_n), Create(q_arrow), run_time=w[1])
        self.play(FadeIn(q_mark, scale=0.6), FadeIn(comb), run_time=w[2])
        self.play(Indicate(px5, color=HL, scale_factor=1.3), run_time=w[3])
        self.play(FadeIn(diff), run_time=w[4])
        self.play(ShowPassingFlash(back.copy(), time_width=0.35),
                  ShowPassingFlash(back_arrow.copy(), time_width=0.35),
                  LaggedStart(*[AnimationGroup(Indicate(smp[i], color=ERR_COL, scale_factor=1.8),
                                               Indicate(bars[i], color=ERR_COL, scale_factor=1.0),
                                               Indicate(chips[i], color=ERR_COL, scale_factor=1.15))
                                for i in range(N_SHOW)], lag_ratio=0.25), run_time=w[5])
        self.play(Indicate(diff[0][:15], color=ERR_COL, scale_factor=1.0), run_time=w[6])
        self.check_safe("s3_05")

        # ============================================================ s3_06
        self.cue("s3_06")
        fan = VGroup()
        for k in range(N_PIX):
            gk = ray_geometry(cam, k)
            t_end = gk["t_f"] if gk["t_f"] is not None else t_f
            fan.add(ray_line(fl, cam, k, 0, t_end, width=SW_GRID, opacity=0.9))
        card1 = VGroup(en(f"{W} × {H} photo", FS_BODY, WHITE),
                       en(f"= {_fmt(n_rays_img)} rays", FS_BODY, WHITE)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        RX = 2.2
        card1.move_to([RX + card1.width / 2, 1.75, 0])
        comp = inline_tag("Computed")
        comp.next_to(card1, DOWN, buff=0.18, aligned_edge=LEFT)
        lines2 = [en("each training step:", FS_BODY, WHITE),
                  en(f"{_fmt(batch)} random rays" if batch else "random rays", FS_BODY, HL),
                  en("from all photos", FS_BODY, WHITE)]
        card2 = VGroup(*lines2).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        card2.move_to([RX + card2.width / 2, -1.05, 0])
        src_b = source_tag("NeRF arXiv:2003.08934 · §5.3, p.9 · ours too")

        clear = [formula, o_lab, d_arrow, d_lab, flag_n, flag_f, smp, bars, chips, lab_sig, lab_col, fbox_g,
                 q_arrow, q_mark, comb, diff, src_d, card, cam_lab]
        w = self.fit("s3_06", 0.45, 1.8, 1.0, 1.2, 1.4, 0.9, 0.9)
        self.play(*[FadeOut(m) for m in clear], FadeOut(ray_pre), FadeOut(ray_in), FadeOut(ray_ext),
                  run_time=w[0])
        fl.add(fan)
        self.play(LaggedStart(*[Create(r) for r in fan], lag_ratio=0.12, run_time=w[1]),
                  *[px.animate(run_time=0.5 * w[1]).set_fill(PIX_HL, 0.95) for px in cm.pixels],
                  FadeIn(card1, run_time=0.4 * w[1]), FadeIn(comp, run_time=0.4 * w[1]))
        self.play(Indicate(card1[1], color=HL, scale_factor=1.0), run_time=w[2])

        # zoom out so our training cameras fit at their projected (x, y) positions
        tcams = train_cams_2d()
        pts = [np.array(p) for p in ((-1, -1), (1, 1), cam.o, *cam.plane_ends())]
        for c in tcams:
            pts += [np.array(c.o), *c.plane_ends()]
        pts = np.array(pts)
        lo, hi = pts.min(axis=0) - 0.12, pts.max(axis=0) + 0.12
        box_l, box_r, box_b, box_t = SAFE_LEFT + 0.1, RX - 0.35, SAFE_BOTTOM + 0.1, SAFE_TOP - 0.1
        S2 = min((box_r - box_l) / (hi[0] - lo[0]), (box_t - box_b) / (hi[1] - lo[1]))
        mid_scene = (lo + hi) / 2
        C2 = np.array([(box_l + box_r) / 2, (box_b + box_t) / 2, 0]) - S2 * np.array([*mid_scene, 0])
        C1 = fl.P((0, 0))
        k_zoom = S2 / fl.S
        box_lab = fl.box_label
        fl.remove(box_lab)
        self.add(box_lab)
        print(f"[seg3] zoom-out: scale {fl.S:.3f} -> {S2:.3f} screen units per scene unit; training cameras "
              f"{list(spec['train_subsets']['3'])} at xy " +
              ", ".join(f"({c.o[0]:.2f}, {c.o[1]:.2f})" for c in tcams))
        self.play(FadeOut(box_lab, run_time=0.4 * w[3]),
                  fl.animate(run_time=w[3]).scale(k_zoom, about_point=C1).shift(C2 - C1))

        tcm = VGroup(*[cam_mob(fl, c, dot_r=0.06, pix_stroke=1.5) for c in tcams])
        bundles = VGroup()
        all_rays = list(fan)
        for c in tcams:
            b = VGroup()
            for k in range(c.n_pix):
                gk = ray_geometry(c, k)
                if gk["t_f"] is None:
                    continue
                r = ray_line(fl, c, k, 0, gk["t_f"], width=SW_THIN + 0.5, opacity=0.9)
                b.add(r)
                all_rays.append(r)
            bundles.add(b)
        for r in fan:
            r.set_stroke(width=SW_THIN + 0.5)
        rng = np.random.default_rng(3)
        pick_a = set(rng.choice(len(all_rays), size=6, replace=False).tolist())
        pick_b = set(rng.choice(len(all_rays), size=6, replace=False).tolist())
        self.play(FadeIn(tcm), LaggedStart(*[Create(b) for b in bundles], lag_ratio=0.3),
                  *[px.animate.set_fill("#202020", 1.0) for px in cm.pixels],
                  FadeIn(card2), FadeIn(src_b), run_time=w[4])

        def batch_anims(pick):
            return [r.animate.set_stroke(HL if i in pick else GREY_B, SW_MAIN if i in pick else SW_THIN,
                                         1.0 if i in pick else 0.35) for i, r in enumerate(all_rays)]

        self.play(*batch_anims(pick_a), run_time=w[5])
        self.play(*batch_anims(pick_b), run_time=w[6])
        self.check_safe("s3_06")

        self.finish()
