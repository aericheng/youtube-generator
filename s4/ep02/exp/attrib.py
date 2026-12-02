"""Experiment E helpers: classify hash-grid vertices by their distance to the analytic scene surface,
count how the classes share hash-table rows, and attribute the per-sample gradient to vertex classes.

Vertex classes (per level, grid spacing h = 2 / N_l in scene units, since x01 = (x + 1) / 2):
    surface : |sdf(vertex)| <= h
    empty   : sdf(vertex) >  h          (outside every object, farther than one cell)
    inside  : sdf(vertex) < -h          (inside an object, farther than one cell)
sdf = min over the objects' exact signed distance functions (the same formulas as check_data.py).
Where two objects touch or overlap (box / sphere / pillars on the ground, bar through the pillar
tops) the min of the SDFs is only a bound on the inside distance; this matters only for vertices
deep inside two objects at once.

Gradient attribution (one hashed level l, one training batch): each sample point p looks up the 8
corners c of its cell with trilinear weights w_{p,c} (sum_c w = 1).  Its gradient contribution to
corner c's table row is w_{p,c} * dL/df_{p,l} (F-vector); its "gradient magnitude" towards c is
w_{p,c} * ||dL/df_{p,l}||_2.  Summing over corners and points by the class of c gives the class
share; summed over all classes it equals sum_p ||dL/df_{p,l}||_2 (because the weights sum to 1).
"""
import math

import numpy as np
import torch

import nerf

CLASSES = ("surface", "empty", "inside")
SURFACE, EMPTY, INSIDE = 0, 1, 2


# ----------------------------------------------------------------------------- SDF (torch, float32)
def _rotz(deg, dev):
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]],
                        dtype=torch.float32, device=dev)


def sdf_object(ob, p):
    """Exact SDF of one object (sphere / oriented box / capped cylinder) at points p [P,3]."""
    c = torch.tensor(ob["center"], dtype=torch.float32, device=p.device)
    q = p - c
    if ob["kind"] == "sphere":
        return q.norm(dim=-1) - ob["radius"]
    if ob["kind"] == "box":
        ql = (q @ _rotz(ob["rot_z_deg"], p.device)).abs() - torch.tensor(ob["half"], dtype=torch.float32,
                                                                           device=p.device)
        return ql.clamp(min=0).norm(dim=-1) + ql.max(-1).values.clamp(max=0)
    if ob["kind"] == "cylinder":
        ax = torch.tensor(ob["axis"], dtype=torch.float32, device=p.device)
        ax = ax / ax.norm()
        along = q @ ax
        radial = (q - along[:, None] * ax).norm(dim=-1)
        d = torch.stack([radial - ob["radius"], along.abs() - ob["half_len"]], -1)
        return d.max(-1).values.clamp(max=0) + d.clamp(min=0).norm(dim=-1)
    raise ValueError(ob["kind"])


def scene_sdf(objects, p):
    out = None
    for ob in objects:
        s = sdf_object(ob, p)
        out = s if out is None else torch.minimum(out, s)
    return out


def classify(sdf, h):
    cls = torch.full(sdf.shape, SURFACE, dtype=torch.uint8, device=sdf.device)
    cls[sdf > h] = EMPTY
    cls[sdf < -h] = INSIDE
    return cls


def level_class_volume(objects, N, dev):
    """uint8 [(N+1)^3] class of every vertex of a level with resolution N, indexed
    i + j (N+1) + k (N+1)^2 (i along x, j along y, k along z; vertex position 2 * (i,j,k) / N - 1)."""
    n1 = N + 1
    h = 2.0 / N
    g = torch.arange(n1, device=dev, dtype=torch.float32) * (2.0 / N) - 1.0
    gy, gx = torch.meshgrid(g, g, indexing="ij")  # [j, i]
    xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    out = torch.empty(n1 ** 3, dtype=torch.uint8, device=dev)
    for k in range(n1):
        p = torch.cat([xy, torch.full((xy.shape[0], 1), float(g[k]), device=dev)], -1)
        out[k * n1 * n1:(k + 1) * n1 * n1] = classify(scene_sdf(objects, p), h)
    return out


# ----------------------------------------------------------------------------- slot statistics (E1)
def hash_slots(ix, iy, iz, T):
    """Row inside a hashed level (Eq. 4); same arithmetic as HashGrid3D.corner_rows."""
    m = T - 1
    return ((ix * nerf.PI1) & m) ^ ((iy * nerf.PI2) & m) ^ ((iz * nerf.PI3) & m)


def level_slot_counts(cls_vol, N, T):
    """Per-row vertex counts of each class for a hashed level: int64 [3, T]."""
    dev = cls_vol.device
    n1 = N + 1
    g = torch.arange(n1, device=dev, dtype=torch.int64)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    ix, iy = gx.reshape(-1), gy.reshape(-1)
    cnt = torch.zeros(3, T, dtype=torch.int64, device=dev)
    for k in range(n1):
        slot = hash_slots(ix, iy, torch.full_like(ix, k), T)
        c = cls_vol[k * n1 * n1:(k + 1) * n1 * n1].long()
        cnt += torch.bincount(c * T + slot, minlength=3 * T).view(3, T)
    return cnt


def slot_stats(cnt):
    """From per-row class counts [3,T]: collision rate (share of vertices whose row holds > 1 vertex;
    same definition as s4/ep01 C1) and, for the surface vertices, what the other vertices in their row are."""
    cnt = cnt.double()
    tot = cnt.sum(0)
    nv = float(tot.sum())
    coll = float((tot * (tot > 1)).sum()) / nv
    s = cnt[SURFACE]
    others = float((s * (tot - 1)).sum())
    n_s = float(s.sum())
    res = dict(collision_rate=coll, mean_others_per_surface_slot=others / n_s if n_s else float("nan"))
    for name, ci in (("empty", EMPTY), ("inside", INSIDE)):
        res[f"frac_others_{name}"] = float((s * cnt[ci]).sum()) / others if others else float("nan")
    res["frac_others_surface"] = float((s * (s - 1)).sum()) / others if others else float("nan")
    return res


# ----------------------------------------------------------------------------- gradient attribution (E2, E3)
CORNERS = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]  # same order as corner_rows


def corner_data(enc, x01, l):
    """For level l: per point and corner (order dx*4+dy*2+dz) the integer vertex coordinates [P,8,3]
    and the trilinear weights [P,8], computed with the same float operations as HashGrid3D.corner_rows."""
    x01 = x01.clamp(0.0, 1.0 - 1e-6)  # same guard as corner_rows
    p = x01[:, None, :] * enc.N_t[None, :, None]  # [P,L,3] (identical arithmetic to corner_rows)
    p = p[:, l]
    p0 = torch.floor(p)
    w = p - p0
    c0 = p0.long()
    coords, wts = [], []
    for dx, dy, dz in CORNERS:
        coords.append(c0 + torch.tensor([dx, dy, dz], device=x01.device))
        wts.append((w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) *
                   (w[:, 2] if dz else 1 - w[:, 2]))
    return torch.stack(coords, 1), torch.stack(wts, 1)


class GradAttribution:
    """Accumulates, per hashed level, the gradient magnitude and the number of corner look-ups ("visits")
    by vertex class, and (optionally) per selected table row the gradient magnitude by class."""

    def __init__(self, enc, class_vols, levels, duel_slots=None):
        self.enc, self.cv, self.levels = enc, class_vols, list(levels)
        self.grad = {l: torch.zeros(3, dtype=torch.float64, device=enc.table.device) for l in self.levels}
        self.visits = {l: torch.zeros(3, dtype=torch.int64, device=enc.table.device) for l in self.levels}
        self.total_norm = {l: 0.0 for l in self.levels}  # sum_p ||dL/df_{p,l}|| (for the consistency check)
        self.duel = {}
        for l, slots in (duel_slots or {}).items():
            lut = torch.full((enc.T,), -1, dtype=torch.int64, device=enc.table.device)
            lut[slots] = torch.arange(len(slots), device=enc.table.device)
            self.duel[l] = dict(slots=slots, lut=lut,
                                acc=torch.zeros(len(slots), 3, dtype=torch.float64, device=enc.table.device))

    @torch.no_grad()
    def add(self, x01, feat_grad):
        F = self.enc.F
        for l in self.levels:
            N = self.enc.Ns[l]
            gn = feat_grad[:, l * F:(l + 1) * F].float().norm(dim=-1)  # [P]
            coords, wts = corner_data(self.enc, x01, l)
            lin = coords[..., 0] + coords[..., 1] * (N + 1) + coords[..., 2] * (N + 1) ** 2
            cls = self.cv[l][lin].long()  # [P,8]
            contrib = (wts * gn[:, None]).double()
            self.grad[l] += torch.bincount(cls.reshape(-1), weights=contrib.reshape(-1), minlength=3)
            self.visits[l] += torch.bincount(cls.reshape(-1), minlength=3)
            self.total_norm[l] += float(gn.double().sum())
            if l in self.duel:
                dd = self.duel[l]
                slot = hash_slots(coords[..., 0], coords[..., 1], coords[..., 2], self.enc.T)
                k = dd["lut"][slot]
                m = k >= 0
                dd["acc"].view(-1).index_add_(0, (k[m] * 3 + cls[m]), contrib[m])
