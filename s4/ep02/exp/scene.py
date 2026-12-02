"""Our own analytic ray tracer for the s4/ep02 NeRF scene (ground-truth images, depth, alpha).

Everything is closed-form ray/primitive intersection written for this project: sphere,
oriented box (slab method) and capped cylinder.  Shading is Lambert + ambient, Blinn-Phong
specular on the sphere only, one directional light with hard shadows (shadow rays).  The box
sides carry ../../ep01/exp/input/poster.png (our own test image), sampled with a mip pyramid we
build here.  No third-party scene, mesh or renderer is used.

Camera convention (written to transforms.json too): camera-to-world 4x4, columns = camera
right (+x), camera up (+y), camera back (+z); the camera looks along -z (OpenGL / Blender
style).  Pixel (row i, col j) centre -> camera-space direction ((j+0.5-W/2)/f, -(i+0.5-H/2)/f, -1).

Usage:
    python scene.py --out proto/data --res 400
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
POSTER = os.path.normpath(os.path.join(HERE, "..", "..", "ep01", "exp", "input", "poster.png"))
INF = float("inf")

# ----------------------------------------------------------------------------- scene definition
# All objects lie inside [-1, 1]^3.  Units: "scene length" (the cube is 2 long).
P1, P2, P3 = (0.28, 0.62), (0.50, 0.42), (0.72, 0.22)


def _bar():
    a = np.array([P3[0] - P1[0], P3[1] - P1[1], 0.0])
    L = np.linalg.norm(a)
    return dict(name="bar", kind="cylinder", id=7, center=[(P1[0] + P3[0]) / 2, (P1[1] + P3[1]) / 2, 0.38],
                axis=(a / L).tolist(), radius=0.018, half_len=L / 2 + 0.03, albedo=[0.15, 0.55, 0.25])


SCENE = dict(
    objects=[
        dict(name="ground", kind="cylinder", id=1, center=[0.0, 0.0, -0.425], axis=[0, 0, 1], radius=0.95,
             half_len=0.025, albedo=[0.5, 0.5, 0.5],
             checker=dict(size=0.19, color_a=[0.86, 0.86, 0.80], color_b=[0.22, 0.33, 0.55])),
        dict(name="box", kind="box", id=2, center=[-0.33, 0.30, -0.12], half=[0.28, 0.28, 0.28], rot_z_deg=30.0,
             albedo=[0.92, 0.62, 0.20], side_texture="poster.png"),
        dict(name="sphere", kind="sphere", id=3, center=[0.40, -0.33, -0.08], radius=0.32,
             albedo=[0.80, 0.18, 0.12], specular=dict(ks=0.6, shininess=60.0)),
        dict(name="pillar_thick", kind="cylinder", id=4, center=[P1[0], P1[1], 0.0], axis=[0, 0, 1], radius=0.035,
             half_len=0.40, albedo=[0.15, 0.55, 0.25]),
        dict(name="pillar_mid", kind="cylinder", id=5, center=[P2[0], P2[1], 0.0], axis=[0, 0, 1], radius=0.022,
             half_len=0.40, albedo=[0.15, 0.55, 0.25]),
        dict(name="pillar_thin", kind="cylinder", id=6, center=[P3[0], P3[1], 0.0], axis=[0, 0, 1], radius=0.012,
             half_len=0.40, albedo=[0.15, 0.55, 0.25]),
        _bar(),
    ],
    light=dict(dir_to_light=(np.array([-0.45, 0.55, 0.90]) / np.linalg.norm([-0.45, 0.55, 0.90])).tolist(),
               ambient=0.35, diffuse=0.65),
    background=[1.0, 1.0, 1.0],
    bound=[-1.0, 1.0],
)
ID_NAMES = {0: "background", **{o["id"]: o["name"] for o in SCENE["objects"]}}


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
    """Oriented box = R * axis-aligned box + c.  Returns t, world normal, local hit point, local face axis."""
    ol = (o - c) @ R  # R^T (o - c)  (row vectors)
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
    n = nl @ R.T
    pl = ol + t[:, None].clamp(max=1e6) * dl
    return t, n, pl, nl


def isect_cylinder(o, d, c, a, r, hl, eps):
    """Capped cylinder: centre c, unit axis a, radius r, half length hl."""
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
    n = torch.where((which < 2)[:, None], side_n, cap_n)
    return t, n, which


class Scene:
    def __init__(self, spec, device, poster_path=POSTER):
        self.spec = spec
        self.dev = device
        self.objs = []
        for ob in spec["objects"]:
            o = dict(ob)
            o["c"] = torch.tensor(ob["center"], dtype=torch.float32, device=device)
            o["alb"] = torch.tensor(ob["albedo"], dtype=torch.float32, device=device)
            if ob["kind"] == "cylinder":
                o["a"] = Fn.normalize(torch.tensor(ob["axis"], dtype=torch.float32, device=device), dim=0)
            if ob["kind"] == "box":
                o["h"] = torch.tensor(ob["half"], dtype=torch.float32, device=device)
                o["R"] = _rotz(ob["rot_z_deg"], device)
            self.objs.append(o)
        L = spec["light"]
        self.Ldir = torch.tensor(L["dir_to_light"], dtype=torch.float32, device=device)
        # poster mip pyramid (box filter 2x2 per level), [1,3,H,W] each
        img = np.asarray(Image.open(poster_path).convert("RGB")).astype(np.float32) / 255.0
        t = torch.from_numpy(img).permute(2, 0, 1)[None].to(device)
        self.mips = [t]
        while self.mips[-1].shape[-1] > 8:
            self.mips.append(Fn.avg_pool2d(self.mips[-1], 2))
        self.tex_size = img.shape[1]

    # first hit over all objects
    def trace(self, o, d, eps=1e-5):
        n_r = o.shape[0]
        best_t = torch.full((n_r,), INF, device=self.dev)
        best_n = torch.zeros_like(o)
        best_id = torch.zeros(n_r, dtype=torch.int64, device=self.dev)
        box_pl = torch.zeros_like(o)
        box_nl = torch.zeros_like(o)
        for ob in self.objs:
            if ob["kind"] == "sphere":
                t, n = isect_sphere(o, d, ob["c"], ob["radius"], eps)
            elif ob["kind"] == "box":
                t, n, pl, nl = isect_box(o, d, ob["c"], ob["h"], ob["R"], eps)
            else:
                t, n, _ = isect_cylinder(o, d, ob["c"], ob["a"], ob["radius"], ob["half_len"], eps)
            closer = t < best_t
            best_t = torch.where(closer, t, best_t)
            best_n = torch.where(closer[:, None], n, best_n)
            best_id = torch.where(closer, torch.full_like(best_id, ob["id"]), best_id)
            if ob["kind"] == "box":
                box_pl = torch.where(closer[:, None], pl, box_pl)
                box_nl = torch.where(closer[:, None], nl, box_nl)
        return best_t, best_n, best_id, box_pl, box_nl

    def occluded(self, p, eps=1e-4):
        d = self.Ldir.expand_as(p)
        t, _, _, _, _ = self.trace(p, d, eps=eps)
        return torch.isfinite(t)

    def _poster(self, u, v, lod):
        """Trilinear (mip) lookup.  u, v in [0,1] (v = 0 at the top row), lod >= 0."""
        nlev = len(self.mips)
        lod = lod.clamp(0, nlev - 1)
        l0 = torch.floor(lod).long()
        fr = (lod - l0.float())[:, None]
        grid = torch.stack([u * 2 - 1, v * 2 - 1], -1)[None, None]  # [1,1,P,2]
        out = torch.zeros(u.shape[0], 3, device=self.dev)
        for lv in range(nlev):
            m0, m1 = l0 == lv, (l0 + 1) == lv
            if not (m0.any() or m1.any()):
                continue
            s = Fn.grid_sample(self.mips[lv], grid, mode="bilinear", padding_mode="border",
                               align_corners=False)[0, :, 0].T  # [P,3]
            out = out + torch.where(m0[:, None], (1 - fr) * s, 0) + torch.where(m1[:, None], fr * s, 0)
        return out

    def shade(self, o, d, foot):
        """Returns rgb [R,3] (white where nothing is hit), hit mask, t, id.

        foot: world-space footprint of one sample per unit distance (for texture LOD).
        """
        t, n, oid, pl, nl = self.trace(o, d)
        hit = torch.isfinite(t)
        p = o + torch.where(hit, t, torch.zeros_like(t))[:, None] * d
        n = torch.where((_dot(n, d) > 0)[:, None], -n, n)  # face the viewer
        alb = torch.ones_like(o)
        spec_ks = torch.zeros_like(t)
        spec_sh = torch.ones_like(t)
        for ob in self.objs:
            m = oid == ob["id"]
            if not m.any():
                continue
            if ob["name"] == "ground":
                ck = ob["checker"]
                top = n[:, 2] > 0.5
                cell = (torch.floor(p[:, 0] / ck["size"]) + torch.floor(p[:, 1] / ck["size"])).long() % 2
                ca = torch.tensor(ck["color_a"], device=self.dev)
                cb = torch.tensor(ck["color_b"], device=self.dev)
                col = torch.where((cell == 0)[:, None], ca, cb)
                col = torch.where(top[:, None], col, ob["alb"])
                alb = torch.where(m[:, None], col, alb)
            elif ob["kind"] == "box":
                side = m & (nl[:, 2].abs() < 0.5)
                col = ob["alb"].expand_as(alb).clone()
                if side.any():
                    h = ob["h"]
                    nls = nl[side]
                    pls = pl[side]
                    tang = torch.stack([-nls[:, 1], nls[:, 0], torch.zeros_like(nls[:, 0])], -1)  # z x n
                    u = (_dot(pls, tang) / h[0] + 1) / 2
                    v = (1 - pls[:, 2] / h[2]) / 2
                    cosang = _dot(d[side], n[side]).abs().clamp(min=0.05)
                    texels = foot * t[side] / cosang.sqrt() / (2 * h[0]) * self.tex_size
                    lod = torch.log2(texels.clamp(min=1.0))
                    col[side] = self._poster(u, v, lod)
                alb = torch.where(m[:, None], col, alb)
            else:
                alb = torch.where(m[:, None], ob["alb"], alb)
            if "specular" in ob:
                spec_ks = torch.where(m, torch.full_like(spec_ks, ob["specular"]["ks"]), spec_ks)
                spec_sh = torch.where(m, torch.full_like(spec_sh, ob["specular"]["shininess"]), spec_sh)
        L = self.spec["light"]
        ndl = _dot(n, self.Ldir).clamp(min=0)
        lit = torch.ones_like(t)
        cand = hit & (ndl > 0)
        if cand.any():
            occ = self.occluded(p[cand] + 2e-4 * n[cand])
            lit[cand] = (~occ).float()
        lit = torch.where(ndl > 0, lit, torch.zeros_like(lit))
        hv = Fn.normalize(self.Ldir - d, dim=-1)
        spec = spec_ks * _dot(n, hv).clamp(min=0) ** spec_sh * lit
        rgb = alb * (L["ambient"] + L["diffuse"] * ndl * lit)[:, None] + spec[:, None]
        rgb = rgb.clamp(0, 1)
        bg = torch.tensor(self.spec["background"], device=self.dev)
        rgb = torch.where(hit[:, None], rgb, bg)
        return rgb, hit, t, oid


# ----------------------------------------------------------------------------- cameras
def look_at_c2w(pos, target=(0, 0, 0), up=(0, 0, 1)):
    pos = np.asarray(pos, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cup = np.cross(right, fwd)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, cup, -fwd, pos
    return M


def sample_cameras(n, radius, el_min_deg, el_max_deg, rng):
    """Uniform by area on the band el_min..el_max of the upper hemisphere."""
    z0, z1 = math.sin(math.radians(el_min_deg)), math.sin(math.radians(el_max_deg))
    zs = rng.uniform(z0, z1, n)
    az = rng.uniform(0, 2 * math.pi, n)
    rxy = np.sqrt(1 - zs ** 2)
    dirs = np.stack([rxy * np.cos(az), rxy * np.sin(az), zs], -1)
    return dirs * radius, dirs


def farthest_point_subset(dirs, k, start=0):
    """Greedy farthest-point sampling on unit vectors (angular distance), deterministic."""
    chosen = [start]
    dmin = np.arccos(np.clip(dirs @ dirs[start], -1, 1))
    while len(chosen) < k:
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.arccos(np.clip(dirs @ dirs[j], -1, 1)))
    return sorted(chosen)


def render_view(scene, c2w, H, W, focal, ss, device, chunk=1 << 21):
    """Returns rgb [H,W,3] (white composite, ss x ss supersampled), alpha [H,W], depth [H,W]
    (centre ray, inf on background), ids [H,W] (centre ray)."""
    M = torch.tensor(c2w, dtype=torch.float32, device=device)
    R, o_w = M[:3, :3], M[:3, 3]
    sub = (torch.arange(ss, device=device, dtype=torch.float32) + 0.5) / ss

    def dirs_for(py, px):  # py, px: pixel-plane coordinates (row, col) incl. sub offset
        x = (px - W / 2) / focal
        y = -(py - H / 2) / focal
        dc = torch.stack([x, y, -torch.ones_like(x)], -1)
        return Fn.normalize(dc @ R.T, dim=-1)

    foot_ss = 1.0 / (focal * ss)
    rgb_acc = torch.zeros(H, W, 3, device=device)
    a_acc = torch.zeros(H, W, device=device)
    rows_per = max(1, chunk // (W * ss * ss))
    for r0 in range(0, H, rows_per):
        r1 = min(H, r0 + rows_per)
        py = (torch.arange(r0, r1, device=device, dtype=torch.float32)[:, None] + sub[None, :]).reshape(-1)
        px = (torch.arange(W, device=device, dtype=torch.float32)[:, None] + sub[None, :]).reshape(-1)
        gy, gx = torch.meshgrid(py, px, indexing="ij")
        d = dirs_for(gy.reshape(-1), gx.reshape(-1))
        o = o_w.expand_as(d)
        rgb, hit, _, _ = scene.shade(o, d, foot_ss)
        nr = r1 - r0
        rgb_acc[r0:r1] = rgb.view(nr, ss, W, ss, 3).mean((1, 3))
        a_acc[r0:r1] = hit.float().view(nr, ss, W, ss).mean((1, 3))
    # centre rays for depth / ids
    gy, gx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32) + 0.5,
                            torch.arange(W, device=device, dtype=torch.float32) + 0.5, indexing="ij")
    d = dirs_for(gy.reshape(-1), gx.reshape(-1))
    t, _, oid, _, _ = scene.trace(o_w.expand_as(d), d)
    return (rgb_acc.cpu().numpy(), a_acc.cpu().numpy(), t.view(H, W).cpu().numpy(),
            oid.view(H, W).cpu().numpy().astype(np.uint8))


def to_u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "proto", "data"))
    ap.add_argument("--res", type=int, default=400)
    ap.add_argument("--ss", type=int, default=4, help="supersampling per axis")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radius", type=float, default=3.2)
    ap.add_argument("--fov-deg", type=float, default=40.0)
    ap.add_argument("--el-min", type=float, default=15.0)
    ap.add_argument("--el-max", type=float, default=75.0)
    ap.add_argument("--subsets", default="25,8,3")
    ap.add_argument("--limit", type=int, default=0, help="render only the first N views of each split (smoke test)")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    out = os.path.abspath(args.out)
    H = W = args.res
    focal = (W / 2) / math.tan(math.radians(args.fov_deg) / 2)
    rng = np.random.default_rng(args.seed)
    pos, dirs = sample_cameras(args.n_train + args.n_test, args.radius, args.el_min, args.el_max, rng)
    tr_dirs, te_dirs = dirs[:args.n_train], dirs[args.n_train:]
    ang = np.degrees(np.arccos(np.clip(te_dirs @ tr_dirs.T, -1, 1)))
    assert ang.min() > 0, "a test camera coincides with a training camera"
    subsets = {}
    for k in [int(s) for s in args.subsets.split(",") if s]:
        subsets[str(k)] = farthest_point_subset(tr_dirs, k, 0)
    scene = Scene(SCENE, dev)
    frames = {"train": [], "test": []}
    t0 = time.perf_counter()
    for split, sl in (("train", range(0, args.n_train)), ("test", range(args.n_train, args.n_train + args.n_test))):
        for k, gi in enumerate(sl):
            if args.limit and k >= args.limit:
                break
            c2w = look_at_c2w(pos[gi])
            rgb, alpha, depth, ids = render_view(scene, c2w, H, W, focal, args.ss, dev)
            name = f"{k:03d}"
            for sub in ("rgb", "alpha", "depth", "ids"):
                os.makedirs(os.path.join(out, split, sub), exist_ok=True)
            Image.fromarray(to_u8(rgb)).save(os.path.join(out, split, "rgb", name + ".png"))
            Image.fromarray(to_u8(alpha)).save(os.path.join(out, split, "alpha", name + ".png"))
            np.save(os.path.join(out, split, "depth", name + ".npy"), depth.astype(np.float32))
            Image.fromarray(ids).save(os.path.join(out, split, "ids", name + ".png"))
            el = math.degrees(math.asin(dirs[gi, 2]))
            az = math.degrees(math.atan2(dirs[gi, 1], dirs[gi, 0])) % 360
            frames[split].append(dict(
                index=k, rgb=f"{split}/rgb/{name}.png", alpha=f"{split}/alpha/{name}.png",
                depth=f"{split}/depth/{name}.npy", ids=f"{split}/ids/{name}.png",
                c2w=c2w.tolist(), elevation_deg=el, azimuth_deg=az))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    meta = dict(
        format="s4ep02-v1",
        convention=("c2w is camera-to-world 4x4 (row-major list of rows); columns = camera right(+x), "
                    "up(+y), back(+z); camera looks along -z.  Pixel (row i, col j) centre direction in "
                    "camera space = ((j+0.5-W/2)/focal, -(i+0.5-H/2)/focal, -1), normalised.  World +z is up."),
        W=W, H=H, focal=focal, fov_deg=args.fov_deg, supersample=args.ss,
        camera=dict(radius=args.radius, el_min_deg=args.el_min, el_max_deg=args.el_max, look_at=[0, 0, 0],
                    sampling="uniform by area on the elevation band, numpy default_rng(seed); first n_train "
                             "draws = train, next n_test = test"),
        seed=args.seed, n_train=len(frames["train"]), n_test=len(frames["test"]),
        test_to_nearest_train_deg=dict(min=float(ang.min(1).min()), median=float(np.median(ang.min(1))),
                                       max=float(ang.min(1).max())),
        train_subsets=subsets,
        subset_rule="greedy farthest-point sampling on camera directions (angular), starting from train view 0",
        depth=("float32 .npy [H,W], distance along the unit-length centre ray of each pixel to the first "
               "surface (= t in o + t d); inf where the ray hits nothing; mask = isfinite(depth)"),
        alpha="8-bit PNG, fraction of the ss x ss sub-samples that hit an object",
        rgb="8-bit PNG, ss x ss box-filtered, composited on white (the NeRF training target)",
        ids="8-bit PNG, object id of the centre ray (0 = background); names in id_names",
        id_names=ID_NAMES,
        scene=SCENE,
        poster=os.path.relpath(POSTER, HERE).replace("\\", "/"),
        render_seconds=elapsed,
        device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        torch=torch.__version__,
        frames=frames,
    )
    with open(os.path.join(out, "transforms.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"rendered {len(frames['train'])}+{len(frames['test'])} views at {W}x{H} (ss {args.ss}) "
          f"in {elapsed:.1f} s -> {out}")


if __name__ == "__main__":
    main()
