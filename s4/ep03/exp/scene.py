"""Our own analytic UNBOUNDED ray-traced scene for s4/ep03 (SPEC.md 1.2).

Central group (box, sphere, three pillars; all inside |x| <= R_obj = 0.35) standing on an infinite ground plane z = -0.2
(double-scale checker, no fog), eight far objects (sphere / box alternating) at distances 3.5 -> 35 (geometric), and a sky that
depends only on the ray direction.  Closed-form ray / primitive intersections written for this project (ported from our own
s4/ep02/exp/scene.py).  Procedural textures only (no image files).  Hard shadows from one directional light.
The ground checker is analytically box-filtered over the pixel footprint (so the far ground converges to its mean colour
instead of aliasing); this is a GT-rendering choice recorded in README.md.

Camera convention = ep02: c2w columns = right, up, back; camera looks along -z; pixel (row i, col j) centre direction in camera
space ((j+.5-W/2)/f, -(i+.5-H/2)/f, -1), normalised; horizontal FOV 60 degrees.
GT per view: rgb (2x2 supersampled), id of the first object hit by the centre ray (0 = sky), depth = Euclidean distance t* along
the unit centre ray (NaN where there is no surface or t* > 1000).

    python scene.py --out data --res 256        # train.npz, test.npz, meta.json
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
INF = float("inf")

R_OBJ = 0.35
GROUND_Z = -0.2
SKY_T = 1000.0  # ground hits farther than this are sky
FOV_DEG = 60.0
CAM_RADIUS = 0.9


def _far_objects():
    pal = [(0.85, 0.25, 0.20), (0.20, 0.55, 0.85), (0.90, 0.75, 0.15), (0.30, 0.70, 0.35),
           (0.70, 0.30, 0.75), (0.95, 0.50, 0.15), (0.15, 0.65, 0.65), (0.80, 0.80, 0.85)]
    out = []
    for k in range(8):
        d = 3.5 * 10 ** (k / 7)
        az = math.radians(22.5 + 45.0 * k)
        size = 0.15 * d
        out.append(dict(name=f"far{k}", kind="sphere" if k % 2 == 0 else "box", id=11 + k,
                        center=[d * math.cos(az), d * math.sin(az), GROUND_Z + size],
                        radius=size, half=[size] * 3, rot_z_deg=20.0 + 37.0 * k,
                        albedo=list(pal[k]), stripe_period=0.5 * size, dist=d))
    return out


SCENE3 = dict(
    R_obj=R_OBJ, ground_z=GROUND_Z, sky_t=SKY_T,
    objects=[
        dict(name="block", kind="box", id=1, center=[-0.12, 0.08, -0.10], half=[0.10, 0.10, 0.10], rot_z_deg=30.0,
             albedo=[0.92, 0.62, 0.20], albedo2=[0.35, 0.22, 0.08], tex="checker3d", tex_size=0.05),
        dict(name="ball", kind="sphere", id=2, center=[0.12, -0.10, -0.08], radius=0.12,
             albedo=[0.80, 0.18, 0.12], albedo2=[0.95, 0.90, 0.85], tex="lat_stripes", tex_size=0.04,
             specular=dict(ks=0.6, shininess=60.0)),
        dict(name="pillar_thick", kind="cylinder", id=3, center=[0.05, 0.22, -0.025], axis=[0, 0, 1], radius=0.030,
             half_len=0.175, albedo=[0.15, 0.55, 0.25], albedo2=[0.85, 0.90, 0.80], tex="z_stripes", tex_size=0.05),
        dict(name="pillar_mid", kind="cylinder", id=4, center=[-0.18, -0.15, -0.04], axis=[0, 0, 1], radius=0.020,
             half_len=0.160, albedo=[0.20, 0.35, 0.80], albedo2=[0.90, 0.90, 0.30], tex="z_stripes", tex_size=0.04),
        dict(name="pillar_thin", kind="cylinder", id=5, center=[0.22, 0.12, -0.05], axis=[0, 0, 1], radius=0.012,
             half_len=0.150, albedo=[0.75, 0.25, 0.60], albedo2=[0.95, 0.95, 0.95], tex="z_stripes", tex_size=0.03),
    ],
    far_objects=_far_objects(),
    ground=dict(id=10, fine=0.2, coarse=6.0, color_a=[0.86, 0.86, 0.80], color_b=[0.22, 0.33, 0.55], coarse_dark=0.75),
    sky=dict(horizon=[0.80, 0.85, 0.92], zenith=[0.25, 0.45, 0.85], cloud_amp=0.1, cloud_freq=6.0),
    light=dict(dir_to_light=(np.array([-0.45, 0.55, 0.90]) / np.linalg.norm([-0.45, 0.55, 0.90])).tolist(),
               ambient=0.35, diffuse=0.65),
)
FG_IDS = (1, 2, 3, 4, 5)
ID_NAMES = {0: "sky", **{o["id"]: o["name"] for o in SCENE3["objects"]}, 10: "ground",
            **{o["id"]: o["name"] for o in SCENE3["far_objects"]}}


# ----------------------------------------------------------------------------- intersections
def _dot(a, b):
    return (a * b).sum(-1)


def isect_sphere(o, d, c, r, eps):
    oc = o - c
    b = _dot(oc, d)
    cc = _dot(oc, oc) - r * r
    disc = b * b - cc
    ok = disc >= 0
    s = torch.sqrt(torch.clamp(disc, min=0))
    t0, t1 = -b - s, -b + s
    t = torch.where(t0 > eps, t0, t1)
    hit = ok & (t > eps)
    t = torch.where(hit, t, torch.full_like(t, INF))
    n = Fn.normalize(o + t[:, None].clamp(max=1e6) * d - c, dim=-1)
    return t, n


def _rotz(deg, device):
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]],
                        dtype=torch.float32, device=device)


def isect_box(o, d, c, half, R, eps):
    ol = (o - c) @ R
    dl = d @ R
    dl = torch.where(dl.abs() < 1e-12, torch.full_like(dl, 1e-12), dl)
    t1 = (-half - ol) / dl
    t2 = (half - ol) / dl
    tn = torch.minimum(t1, t2)
    tf = torch.maximum(t1, t2)
    tmin, ax = tn.max(-1)
    tmax = tf.min(-1).values
    hit = (tmax >= tmin) & (tmax > eps)
    t = torch.where(tmin > eps, tmin, tmax)
    t = torch.where(hit, t, torch.full_like(t, INF))
    nl = torch.zeros_like(ol)
    sgn = -torch.sign(dl.gather(1, ax[:, None]))
    nl.scatter_(1, ax[:, None], sgn)
    return t, nl @ R.T


def isect_cylinder(o, d, c, a, r, hl, eps):
    oc = o - c
    da = _dot(d, a)
    oa = _dot(oc, a)
    dp = d - da[:, None] * a
    op = oc - oa[:, None] * a
    A = _dot(dp, dp)
    B = 2 * _dot(dp, op)
    C = _dot(op, op) - r * r
    disc = B * B - 4 * A * C
    Asafe = torch.where(A < 1e-12, torch.full_like(A, 1e-12), A)
    s = torch.sqrt(torch.clamp(disc, min=0))
    cand = []
    for root in ((-B - s) / (2 * Asafe), (-B + s) / (2 * Asafe)):
        ok = (disc >= 0) & (A >= 1e-12) & (root > eps) & ((oa + root * da).abs() <= hl)
        cand.append(torch.where(ok, root, torch.full_like(root, INF)))
    dasafe = torch.where(da.abs() < 1e-12, torch.full_like(da, 1e-12), da)
    for sgn in (1.0, -1.0):
        tc = (sgn * hl - oa) / dasafe
        q = op + tc[:, None] * dp
        ok = (da.abs() >= 1e-12) & (tc > eps) & (_dot(q, q) <= r * r)
        cand.append(torch.where(ok, tc, torch.full_like(tc, INF)))
    T = torch.stack(cand, -1)
    t, which = T.min(-1)
    p = oc + t[:, None].clamp(max=1e6) * d
    side_n = Fn.normalize(p - _dot(p, a)[:, None] * a, dim=-1)
    cap_n = torch.where(which[:, None] == 2, a.expand_as(p), -a.expand_as(p))
    return t, torch.where((which < 2)[:, None], side_n, cap_n)


def _tri(m):
    return torch.where(m < 1, m, 2 - m)


def checker_filtered(x, y, size, w):
    """Box-filtered +-1 checker (product of two filtered square waves of half period `size`); value in [-1,1].
    w = filter width (same units as x); w -> 0 gives the sharp checker."""
    def sq(u):
        w_ = w.clamp(min=1e-6)
        ip = size * _tri(((u + w_ / 2) / size) % 2.0)
        im = size * _tri(((u - w_ / 2) / size) % 2.0)
        return (ip - im) / w_
    return sq(x) * sq(y)


class Scene3:
    def __init__(self, spec=SCENE3, device="cuda"):
        self.spec, self.dev = spec, torch.device(device)
        self.objs = []
        for ob in spec["objects"] + spec["far_objects"]:
            o = dict(ob)
            o["c"] = torch.tensor(ob["center"], dtype=torch.float32, device=self.dev)
            o["alb"] = torch.tensor(ob["albedo"], dtype=torch.float32, device=self.dev)
            o["alb2"] = torch.tensor(ob.get("albedo2", ob["albedo"]), dtype=torch.float32, device=self.dev)
            if ob["kind"] == "cylinder":
                o["a"] = Fn.normalize(torch.tensor(ob["axis"], dtype=torch.float32, device=self.dev), dim=0)
            if ob["kind"] == "box":
                o["h"] = torch.tensor(ob["half"], dtype=torch.float32, device=self.dev)
                o["R"] = _rotz(ob["rot_z_deg"], self.dev)
            self.objs.append(o)
        g = spec["ground"]
        self.gz = spec["ground_z"]
        self.g = g
        self.ga = torch.tensor(g["color_a"], dtype=torch.float32, device=self.dev)
        self.gb = torch.tensor(g["color_b"], dtype=torch.float32, device=self.dev)
        self.Ldir = torch.tensor(spec["light"]["dir_to_light"], dtype=torch.float32, device=self.dev)
        sk = spec["sky"]
        self.sk_h = torch.tensor(sk["horizon"], dtype=torch.float32, device=self.dev)
        self.sk_z = torch.tensor(sk["zenith"], dtype=torch.float32, device=self.dev)

    # ---- geometry
    def trace(self, o, d, eps=1e-5):
        """First hit.  Returns t (inf = none; ground beyond SKY_T = none), normal, id (0 = sky)."""
        n_r = o.shape[0]
        best_t = torch.full((n_r,), INF, device=self.dev)
        best_n = torch.zeros_like(o)
        best_id = torch.zeros(n_r, dtype=torch.int64, device=self.dev)
        for ob in self.objs:
            if ob["kind"] == "sphere":
                t, n = isect_sphere(o, d, ob["c"], ob["radius"], eps)
            elif ob["kind"] == "box":
                t, n = isect_box(o, d, ob["c"], ob["h"], ob["R"], eps)
            else:
                t, n = isect_cylinder(o, d, ob["c"], ob["a"], ob["radius"], ob["half_len"], eps)
            closer = t < best_t
            best_t = torch.where(closer, t, best_t)
            best_n = torch.where(closer[:, None], n, best_n)
            best_id = torch.where(closer, torch.full_like(best_id, ob["id"]), best_id)
        dz = d[:, 2]
        tg = (self.gz - o[:, 2]) / torch.where(dz.abs() < 1e-12, torch.full_like(dz, -1e-12), dz)
        okg = (tg > eps) & (tg <= self.spec["sky_t"]) & (dz < 0) & (tg < best_t)
        best_t = torch.where(okg, tg, best_t)
        gn = torch.zeros_like(o)
        gn[:, 2] = 1.0
        best_n = torch.where(okg[:, None], gn, best_n)
        best_id = torch.where(okg, torch.full_like(best_id, self.g["id"]), best_id)
        return best_t, best_n, best_id

    def occluded(self, p, eps=1e-4):
        d = self.Ldir.expand_as(p)
        t, _, _ = self.trace(p, d, eps=eps)
        return torch.isfinite(t)

    def sky(self, d):
        e = d[:, 2].clamp(0, 1)
        col = self.sk_h * (1 - e[:, None]) + self.sk_z * e[:, None]
        az = torch.atan2(d[:, 1], d[:, 0])
        sk = self.spec["sky"]
        return col * ((1 - sk["cloud_amp"]) + sk["cloud_amp"] * torch.sin(sk["cloud_freq"] * az))[:, None]

    def _albedo(self, ob, p, m):
        """Albedo of object `ob` at world points p[m] (procedural texture)."""
        pm = p[m]
        tex = ob.get("tex", "far_stripes")
        a, b = ob["alb"], ob["alb2"]
        if ob["kind"] == "box":
            pl = (pm - ob["c"]) @ ob["R"]
        else:
            pl = pm - ob["c"]
        if tex == "checker3d":
            s = ob["tex_size"]
            k = (torch.floor(pl[:, 0] / s) + torch.floor(pl[:, 1] / s) + torch.floor(pl[:, 2] / s)).long() % 2
            col = torch.where((k == 0)[:, None], a, b)
        elif tex == "lat_stripes":
            k = torch.floor(pl[:, 2] / ob["tex_size"]).long() % 2
            col = torch.where((k == 0)[:, None], a, b)
        elif tex == "z_stripes":
            k = torch.floor(pm[:, 2] / ob["tex_size"]).long() % 2
            col = torch.where((k == 0)[:, None], a, b)
        else:  # far objects: stripes (period proportional to size) in world z
            k = torch.floor((pm[:, 2] - self.gz) / ob["stripe_period"]).long() % 2
            col = torch.where((k == 0)[:, None], a, a * 0.55 + 0.45)
        return col

    def shade(self, o, d, pix_angle):
        """rgb [R,3], t [R] (inf = none), id [R].  pix_angle = angular size of one pixel (rad) for ground filtering."""
        t, n, oid = self.trace(o, d)
        hit = torch.isfinite(t)
        p = o + torch.where(hit, t, torch.zeros_like(t))[:, None] * d
        n = torch.where((_dot(n, d) > 0)[:, None], -n, n)
        alb = torch.ones_like(o)
        ks = torch.zeros_like(t)
        sh = torch.ones_like(t)
        for ob in self.objs:
            m = oid == ob["id"]
            if not m.any():
                continue
            alb[m] = self._albedo(ob, p, m)
            if "specular" in ob:
                ks = torch.where(m, torch.full_like(ks, ob["specular"]["ks"]), ks)
                sh = torch.where(m, torch.full_like(sh, ob["specular"]["shininess"]), sh)
        mg = oid == self.g["id"]
        if mg.any():
            pg, dg, tg_ = p[mg], d[mg], t[mg]
            w = (tg_ * pix_angle / dg[:, 2].abs().clamp(min=0.02)).clamp(max=1e4)
            ck_f = checker_filtered(pg[:, 0], pg[:, 1], self.g["fine"], w)
            ck_c = checker_filtered(pg[:, 0], pg[:, 1], self.g["coarse"], w)
            cf = 0.5 + 0.5 * ck_f
            base = self.ga * (1 - cf[:, None]) + self.gb * cf[:, None]
            cc = 0.5 + 0.5 * ck_c
            mod = 1.0 - (1.0 - self.g["coarse_dark"]) * cc
            alb[mg] = base * mod[:, None]
        L = self.spec["light"]
        ndl = _dot(n, self.Ldir).clamp(min=0)
        lit = torch.ones_like(t)
        cand = hit & (ndl > 0)
        if cand.any():
            off = 2e-4 + 1e-5 * p[cand].norm(dim=-1, keepdim=True)
            occ = self.occluded(p[cand] + off * n[cand])
            lit[cand] = (~occ).float()
        lit = torch.where(ndl > 0, lit, torch.zeros_like(lit))
        hv = Fn.normalize(self.Ldir - d, dim=-1)
        spec = ks * _dot(n, hv).clamp(min=0) ** sh * lit
        rgb = (alb * (L["ambient"] + L["diffuse"] * ndl * lit)[:, None] + spec[:, None]).clamp(0, 1)
        rgb = torch.where(hit[:, None], rgb, self.sky(d))
        return rgb, t, oid


# ----------------------------------------------------------------------------- cameras
def look_at_c2w(pos, fwd, up=(0, 0, 1)):
    pos = np.asarray(pos, dtype=np.float64)
    fwd = np.asarray(fwd, dtype=np.float64)
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cup = np.cross(right, fwd)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, cup, -fwd, pos
    return M


def _rodrigues(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


def make_cameras(n, rng, frac_in=0.7, radius=CAM_RADIUS):
    """n cameras on the sphere of radius 0.9: azimuth stratified over [0,360) within each group, elevation U[5,40] deg.
    round(0.7 n) look inward (angle between view direction and the direction to the origin <= 15 deg), the rest look
    outward (angle in [90,150] deg).  Returns c2w [n,4,4], inward bool [n], angle_to_origin_deg [n]."""
    n_in = int(round(frac_in * n))
    groups = [(True, n_in), (False, n - n_in)]
    cams = []
    for inward, m in groups:
        az = (np.arange(m) + rng.uniform(0, 1, m)) * (2 * math.pi / m)
        rng.shuffle(az)
        for k in range(m):
            el = math.radians(rng.uniform(5.0, 40.0))
            pos = radius * np.array([math.cos(el) * math.cos(az[k]), math.cos(el) * math.sin(az[k]), math.sin(el)])
            to0 = -pos / np.linalg.norm(pos)
            while True:
                ang = math.radians(15.0 * math.sqrt(rng.uniform())) if inward else math.radians(rng.uniform(90.0, 150.0))
                phi = rng.uniform(0, 2 * math.pi)
                perp = np.cross(to0, [0, 0, 1.0])
                perp /= np.linalg.norm(perp)
                perp = _rodrigues(perp, to0, phi)
                fwd = _rodrigues(to0, perp, ang)
                if abs(fwd[2]) < 0.95:
                    break
            cams.append((look_at_c2w(pos, fwd), inward, math.degrees(math.acos(np.clip(np.dot(fwd, to0), -1, 1)))))
    return (np.stack([c[0] for c in cams]), np.array([c[1] for c in cams]), np.array([c[2] for c in cams]))


def turntable_poses(n=150, inward=True, el_deg=20.0, radius=CAM_RADIUS):
    out = []
    el = math.radians(el_deg)
    for k in range(n):
        az = 2 * math.pi * (k + 0.5) / n
        pos = radius * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        to0 = -pos / np.linalg.norm(pos)
        out.append(look_at_c2w(pos, to0 if inward else -to0))
    return np.stack(out)


def focal_of(W):
    return (W / 2) / math.tan(math.radians(FOV_DEG) / 2)


def pixel_dirs(c2w, H, W, focal, i, j):
    """i, j float pixel coordinates (row, col, may include sub-pixel offset) -> unit world directions [N,3] (torch)."""
    R = c2w[:3, :3]
    x = (j - W / 2) / focal
    y = -(i - H / 2) / focal
    dc = torch.stack([x, y, -torch.ones_like(x)], -1)
    return Fn.normalize(dc @ R.T, dim=-1)


@torch.no_grad()
def render_view(scene, c2w_np, H, W, ss=2, chunk=1 << 20, return_gt=True):
    """rgb [H,W,3] (ss x ss supersampled), t [H,W] (centre ray; NaN = no surface / > 1000), id [H,W] uint8."""
    dev = scene.dev
    focal = focal_of(W)
    M = torch.tensor(c2w_np, dtype=torch.float32, device=dev)
    o_w = M[:3, 3]
    sub = (torch.arange(ss, device=dev, dtype=torch.float32) + 0.5) / ss
    rgb = torch.zeros(H, W, 3, device=dev)
    rows_per = max(1, chunk // (W * ss * ss))
    pa = 1.0 / focal
    for r0 in range(0, H, rows_per):
        r1 = min(H, r0 + rows_per)
        py = (torch.arange(r0, r1, device=dev, dtype=torch.float32)[:, None] + sub[None, :]).reshape(-1)
        px = (torch.arange(W, device=dev, dtype=torch.float32)[:, None] + sub[None, :]).reshape(-1)
        gy, gx = torch.meshgrid(py, px, indexing="ij")
        d = pixel_dirs(M, H, W, focal, gy.reshape(-1), gx.reshape(-1))
        c, _, _ = scene.shade(o_w.expand_as(d), d, pa)
        rgb[r0:r1] = c.view(r1 - r0, ss, W, ss, 3).mean((1, 3))
    gy, gx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    d = pixel_dirs(M, H, W, focal, gy.reshape(-1), gx.reshape(-1))
    t, _, oid = scene.trace(o_w.expand_as(d), d)
    t = torch.where(torch.isfinite(t), t, torch.full_like(t, float("nan")))
    return rgb.cpu().numpy(), t.view(H, W).cpu().numpy(), oid.view(H, W).cpu().numpy().astype(np.uint8)


def to_u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_dataset(out, res, n_train=120, n_test=24, seed=0, ss=2, log=print):
    """Renders train/test GT.  Cameras do not depend on `res` (same seed -> same poses at 256 and 512)."""
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scene = Scene3(SCENE3, dev)
    rng = np.random.default_rng(seed)
    meta = dict(format="s4ep03-v1", res=res, focal=focal_of(res), fov_deg=FOV_DEG, supersample=ss, seed=seed,
                scene=SCENE3, cam_radius=CAM_RADIUS, id_names={str(k): v for k, v in ID_NAMES.items()}, fg_ids=list(FG_IDS),
                convention="c2w columns = right, up, back; camera looks along -z; pixel centre dir ((j+.5-W/2)/f,-(i+.5-H/2)/f,-1)",
                depth="Euclidean distance t* along the unit centre ray; NaN = no surface or t* > 1000 (sky)")
    t0 = time.perf_counter()
    for split, n in (("train", n_train), ("test", n_test)):
        c2w, inward, ang = make_cameras(n, rng)
        rgbs, ts, ids = [], [], []
        for k in range(n):
            r, t, i = render_view(scene, c2w[k], res, res, ss)
            rgbs.append(to_u8(r))
            ts.append(t.astype(np.float32))
            ids.append(i)
        np.savez_compressed(os.path.join(out, f"{split}.npz"), rgb=np.stack(rgbs), depth=np.stack(ts), ids=np.stack(ids),
                            c2w=c2w.astype(np.float32), inward=inward, angle_to_origin_deg=ang)
        meta[split] = dict(n=n, n_inward=int(inward.sum()), n_outward=int((~inward).sum()))
        log(f"[data] {split}: {n} views at {res}x{res}  ({time.perf_counter() - t0:.0f} s)")
    meta["render_s"] = time.perf_counter() - t0
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=24)
    a = ap.parse_args()
    make_dataset(os.path.abspath(a.out), a.res, a.n_train, a.n_test)


if __name__ == "__main__":
    main()
