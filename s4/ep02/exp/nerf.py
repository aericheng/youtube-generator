"""Our own pure-PyTorch NeRF for s4/ep02, with two field models sharing one renderer / trainer:

  hash : 3-D multiresolution hash encoding (Instant-NGP, Mueller et al. 2022, Eq. 3/4,
         trilinear interpolation) + small density MLP + spherical-harmonics colour MLP
  freq : NeRF-style frequency (positional) encoding + 8 x 256 MLP with a skip (Mildenhall et al. 2020)

Volume rendering follows the NeRF quadrature: alpha_i = 1 - exp(-sigma_i delta_i),
T_i = prod_{j<i} (1 - alpha_j), C = sum T_i alpha_i c_i, composited on white.

Written from the papers' equations only.  No code from instant-ngp, tiny-cuda-nn, torch-ngp,
nerf-pytorch, nerfstudio or any other external project.

Stages (see README.md):
    python nerf.py proto          # everything for the prototype -> proto/bench.json, contact.jpg, ...
    python nerf.py proto --only hash_main,freq_main
    python nerf.py precision      # fp32 / tf32 / bf16 / fp16 step-time micro benchmark
    python nerf.py report         # rebuild bench.json, jpgs and proto/README.md from finished runs
"""
import argparse
import json
import math
import os
import platform
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "proto")

PI1 = 1
PI2 = 2654435761
PI3 = 805459861
MASK32 = 0xFFFFFFFF


# ----------------------------------------------------------------------------- resolutions (Eq. 3)
def level_resolutions(n_min, n_max, L):
    """N_l = floor(N_min * b^l), b = exp((ln N_max - ln N_min)/(L-1)).  A value within 1e-6 of an
    integer is snapped to it so the last level is exactly N_max (same rule as s4/ep01/exp/ngp.py)."""
    b = math.exp((math.log(n_max) - math.log(n_min)) / (L - 1))
    used = []
    for l in range(L):
        v = n_min * b ** l
        r = round(v)
        used.append(int(r) if abs(v - r) < 1e-6 else int(math.floor(v)))
    return b, used


# ----------------------------------------------------------------------------- hash (Eq. 4, d = 3)
def spatial_hash3(ix, iy, iz, T):
    """(x*1 XOR y*2654435761 XOR z*805459861) mod T with uint32 overflow semantics.

    int64 products are exact (coords < 2^11, primes < 2^32); XOR of the exact values, then the low
    32 bits (what a uint32 implementation keeps), then mod T.  For a power-of-two T <= 2^32 this is
    simply h & (T-1).
    """
    h = (ix * PI1) ^ (iy * PI2) ^ (iz * PI3)
    if T & (T - 1) == 0 and T <= 2 ** 32:
        return h & (T - 1)
    return torch.remainder(h & MASK32, T)


def spatial_hash3_py(x, y, z, T):
    """Reference with plain Python ints emulating uint32 arithmetic."""
    return ((((x * PI1) & MASK32) ^ ((y * PI2) & MASK32) ^ ((z * PI3) & MASK32)) & MASK32) % T


class HashGrid3D(nn.Module):
    """L levels, F features, table size T per level.  A level with (N_l+1)^3 <= T vertices uses a
    1:1 index x + y(N+1) + z(N+1)^2 (dense), otherwise Eq. 4.  Input x in [0,1]^3."""

    def __init__(self, Ns, F=2, log2T=19, init_scale=1e-4):
        super().__init__()
        self.Ns, self.L, self.F, self.log2T = list(Ns), len(Ns), F, log2T
        self.T = T = 2 ** log2T
        sizes, dense, offs, off = [], [], [], 0
        for N in Ns:
            nv = (N + 1) ** 3
            d = nv <= T
            sizes.append(nv if d else T)
            dense.append(d)
            offs.append(off)
            off += sizes[-1]
        self.n_dense = sum(dense)
        assert all(dense[:self.n_dense]) and not any(dense[self.n_dense:]), "dense levels must be the coarsest"
        self.sizes, self.dense, self.offsets = sizes, dense, offs
        self.table = nn.Parameter(torch.empty(off, F).uniform_(-init_scale, init_scale))
        self.register_buffer("N_t", torch.tensor(Ns, dtype=torch.float32), persistent=False)
        self.register_buffer("Ni_t", torch.tensor(Ns, dtype=torch.int64), persistent=False)
        self.register_buffer("off_t", torch.tensor(offs, dtype=torch.int64), persistent=False)
        self.register_buffer("d01", torch.tensor([0, 1], dtype=torch.int64), persistent=False)
        self.out_dim = self.L * F

    def corner_rows(self, x):
        """x [P,3] in [0,1] -> rows int32 [P,L,8] (corner order dx*4+dy*2+dz), weights [P,L,8].

        Per-axis terms are computed once ([P,L,2] each) and combined by broadcasting:
          dense: x + y(N+1) + z(N+1)^2          (each term < T <= 2^31, exact in int32)
          hash : (x*pi1 & m) ^ (y*pi2 & m) ^ (z*pi3 & m),  m = T-1
        The hash form equals Eq. 4 because for power-of-two T, (a^b^c) mod T = (a mod T)^(b mod T)^(c mod T)
        and mod 2^32 then mod T == mod T.  Checked against spatial_hash3_py in test_nerf.py.
        """
        assert self.T & (self.T - 1) == 0 and self.T <= 2 ** 31
        # guard: x = 1.0 would put the +1 corner of a dense level outside that level's block of rows
        # (into the next level).  HashField already clamps; this makes corner_rows safe on its own.
        x = x.clamp(0.0, 1.0 - 1e-6)
        p = x[:, None, :] * self.N_t[None, :, None]  # [P,L,3]
        p0 = torch.floor(p)
        w = p - p0
        c = p0.long()[..., None] + self.d01  # [P,L,3,2] int64: per-axis corner coordinate
        P = x.shape[0]
        parts = []
        nd = self.n_dense
        if nd:
            n1 = (self.Ni_t[:nd] + 1)[None, :, None]
            ax = c[:, :nd, 0].int()
            ay = (c[:, :nd, 1] * n1).int()
            az = (c[:, :nd, 2] * n1 * n1).int()
            parts.append((ax[:, :, :, None, None] + ay[:, :, None, :, None] + az[:, :, None, None, :]).reshape(P, nd, 8))
        if nd < self.L:
            m = self.T - 1
            hx = ((c[:, nd:, 0] * PI1) & m).int()
            hy = ((c[:, nd:, 1] * PI2) & m).int()
            hz = ((c[:, nd:, 2] * PI3) & m).int()
            parts.append((hx[:, :, :, None, None] ^ hy[:, :, None, :, None] ^ hz[:, :, None, None, :])
                         .reshape(P, self.L - nd, 8))
        rows = torch.cat(parts, 1) + self.off_t.int()[None, :, None]
        wl = torch.stack([1 - w, w], -1)  # [P,L,3,2]
        wts = (wl[:, :, 0, :, None, None] * wl[:, :, 1, None, :, None] * wl[:, :, 2, None, None, :]).reshape(P, self.L, 8)
        return rows, wts

    def forward(self, x):
        rows, wts = self.corner_rows(x)
        if self.grad_mode == "atomic":
            out = _GatherInterp.apply(self.table, rows, wts)
        else:  # "sort": autograd of Fn.embedding (deterministic sort-based backward, slower)
            f = Fn.embedding(rows.reshape(-1), self.table).view(*rows.shape, self.F)  # [P,L,8,F]
            out = (f * wts[..., None]).sum(2)
        return out.reshape(x.shape[0], -1)

    grad_mode = "atomic"


class _GatherInterp(torch.autograd.Function):
    """out[p,l,:] = sum_c wts[p,l,c] * table[rows[p,l,c], :]; backward scatters with index_add_ (atomic adds:
    much faster than the sort-based embedding backward, but the summation order is not fixed)."""

    @staticmethod
    def forward(ctx, table, rows, wts):
        f = Fn.embedding(rows.reshape(-1), table).view(*rows.shape, table.shape[1])
        ctx.save_for_backward(rows, wts)
        ctx.n_rows = table.shape[0]
        return (f * wts[..., None]).sum(2)

    @staticmethod
    def backward(ctx, g):
        rows, wts = ctx.saved_tensors
        gr = (g[:, :, None, :] * wts[..., None]).reshape(-1, g.shape[-1])
        gt = torch.zeros(ctx.n_rows, g.shape[-1], device=g.device, dtype=g.dtype)
        gt.index_add_(0, rows.reshape(-1), gr)
        return gt, None, None


# ----------------------------------------------------------------------------- other encodings
_S = math.sqrt
SH_C = [
    0.5 * _S(1 / math.pi),                     # l=0
    _S(3 / (4 * math.pi)),                     # l=1 (all m)
    0.5 * _S(15 / math.pi), 0.25 * _S(5 / math.pi), 0.25 * _S(15 / math.pi),            # l=2: |m|=2(xy,..),0,2(x2-y2)
    0.25 * _S(35 / (2 * math.pi)), 0.5 * _S(105 / math.pi), 0.25 * _S(21 / (2 * math.pi)),  # l=3: |m|=3,2,1
    0.25 * _S(7 / math.pi), 0.25 * _S(105 / math.pi),                                    # l=3: m=0, m=2 (x2-y2)
]


def sh_deg4(d):
    """Real spherical harmonics l = 0..3 (16 coefficients, Condon-Shortley phase) of unit vectors d [P,3]."""
    x, y, z = d.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    c = SH_C
    return torch.stack([
        torch.full_like(x, c[0]),
        -c[1] * y, c[1] * z, -c[1] * x,
        c[2] * x * y, -c[2] * y * z, c[3] * (3 * zz - 1), -c[2] * x * z, c[4] * (xx - yy),
        -c[5] * y * (3 * xx - yy), c[6] * x * y * z, -c[7] * y * (5 * zz - 1), c[8] * z * (5 * zz - 3),
        -c[7] * x * (5 * zz - 1), c[9] * z * (xx - yy), -c[5] * x * (xx - 3 * yy),
    ], -1)


class FreqEnc(nn.Module):
    """gamma(p) = (p, sin(2^k pi p), cos(2^k pi p)), k = 0..K-1, per coordinate (p in [-1,1])."""

    def __init__(self, K, d_in=3):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(K)) * math.pi, persistent=False)
        self.out_dim = d_in * (1 + 2 * K)

    def forward(self, p):
        a = (p[..., None] * self.freqs).flatten(-2)
        return torch.cat([p, torch.sin(a), torch.cos(a)], -1)


class TruncExp(torch.autograd.Function):
    """sigma = exp(x) with forward clamp x <= 15 and gradient exp(clamp(x, -15, 15))."""

    @staticmethod
    def forward(ctx, x):
        x = x.float()
        ctx.save_for_backward(x)
        return torch.exp(x.clamp(max=15))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.exp(x.clamp(-15, 15))


def density_act(x, kind):
    if kind == "trunc_exp":
        return TruncExp.apply(x)
    if kind == "softplus":
        return Fn.softplus(x.float() - 1.0)
    if kind == "relu":
        return Fn.relu(x.float())
    raise ValueError(kind)


def mlp(d_in, width, n_hidden, d_out):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, width), nn.ReLU(inplace=True)]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def glorot_(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------- field models
class HashField(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        _, Ns = level_resolutions(cfg["n_min"], cfg["n_max"], cfg["L"])
        self.Ns = Ns
        self.enc = HashGrid3D(Ns, cfg["F"], cfg["log2T"], cfg.get("init_scale", 1e-4))
        self.enc.grad_mode = cfg.get("grad_mode", "atomic")
        # color_dir="sh" (default): colour MLP sees the 16 features + 16 SH coefficients of the view direction.
        # color_dir="none" (experiment F): colour MLP sees only the 16 features (no view dependence possible).
        self.color_dir = cfg.get("color_dir", "sh")
        assert self.color_dir in ("sh", "none")
        self.density_net = mlp(self.enc.out_dim, 64, 1, 16)
        self.color_net = mlp(16 + (16 if self.color_dir == "sh" else 0), 64, 2, 3)
        self.act = cfg["density_act"]
        glorot_(self.density_net)
        glorot_(self.color_net)
        # capture=True (experiment E only): keep the encoder input and output (with .grad after backward)
        self.capture = False
        self.captured = None

    def mlp_parameters(self):
        return list(self.density_net.parameters()) + list(self.color_net.parameters())

    def forward(self, pts, dirs):
        """pts [R,S,3] in [-1,1]^3, dirs [R,3] unit -> sigma [R,S], rgb [R,S,3]."""
        R, S, _ = pts.shape
        x01 = ((pts.reshape(-1, 3) + 1) * 0.5).clamp(0.0, 1.0 - 1e-6)
        feat = self.enc(x01)
        if self.capture and feat.requires_grad:
            feat.retain_grad()
            self.captured = (x01.detach(), feat)
        h = self.density_net(feat)
        sigma = density_act(h[:, 0], self.act)
        if self.color_dir == "sh":
            sh = sh_deg4(dirs)[:, None, :].expand(R, S, 16).reshape(-1, 16)
            rgb = torch.sigmoid(self.color_net(torch.cat([h, sh.to(h.dtype)], -1)).float())
        else:
            rgb = torch.sigmoid(self.color_net(h).float())
        return sigma.view(R, S), rgb.view(R, S, 3)


class FreqField(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pe = FreqEnc(cfg["pos_freqs"])
        self.de = FreqEnc(cfg["dir_freqs"])
        W, D, skip = cfg.get("width", 256), cfg.get("depth", 8), cfg.get("skip", 5)
        self.skip = skip
        layers = []
        d = self.pe.out_dim
        for k in range(D):
            if k == skip:
                d += self.pe.out_dim
            layers.append(nn.Linear(d, W))
            d = W
        self.layers = nn.ModuleList(layers)
        self.sigma_out = nn.Linear(W, 1)
        self.feat_out = nn.Linear(W, W)
        self.color_net = nn.Sequential(nn.Linear(W + self.de.out_dim, W // 2), nn.ReLU(inplace=True),
                                       nn.Linear(W // 2, 3))
        self.act = cfg["density_act"]
        glorot_(self)

    def mlp_parameters(self):
        return list(self.parameters())

    def forward(self, pts, dirs):
        R, S, _ = pts.shape
        g = self.pe(pts.reshape(-1, 3))
        h = g
        for k, lin in enumerate(self.layers):
            if k == self.skip:
                h = torch.cat([h, g.to(h.dtype)], -1)
            h = Fn.relu(lin(h))
        sigma = density_act(self.sigma_out(h)[:, 0], self.act)
        de = self.de(dirs)[:, None, :].expand(R, S, -1).reshape(R * S, -1)
        rgb = torch.sigmoid(self.color_net(torch.cat([self.feat_out(h), de.to(h.dtype)], -1)).float())
        return sigma.view(R, S), rgb.view(R, S, 3)


def build_field(cfg):
    return HashField(cfg) if cfg["model"] == "hash" else FreqField(cfg)


# ----------------------------------------------------------------------------- rays + rendering
def aabb_near_far(o, d, lo=-1.0, hi=1.0):
    """Ray / axis-aligned box [lo,hi]^3 entry and exit distance (slab method); misses -> near=far=0."""
    dd = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t0 = (lo - o) / dd
    t1 = (hi - o) / dd
    tn = torch.minimum(t0, t1).max(-1).values.clamp(min=0)
    tf = torch.maximum(t0, t1).min(-1).values
    hit = tf > tn
    return torch.where(hit, tn, torch.zeros_like(tn)), torch.where(hit, tf, torch.zeros_like(tf)), hit


def render_rays(field, o, d, n_samples, perturb, gen=None, bg=1.0, quad="nerf", extras=False):
    """Stratified samples t_i = near + (far-near)(i + u_i)/S, u_i ~ U[0,1) (u_i = 0.5 if not perturb).
    quad="nerf": delta_i = t_{i+1} - t_i, delta_S = far - t_S (NeRF Eq. 3).  quad="bin": delta_i = (far-near)/S.  Returns rgb [R,3] (on white), depth [R], acc [R].
    extras=True additionally returns a dict with alternative depth definitions (they do not change the
    returned depth, which stays sum_i w_i t_i) and the per-sample arrays (t, delta, sigma, alpha, T, w, rgb)."""
    near, far, _ = aabb_near_far(o, d)
    R = o.shape[0]
    base = torch.arange(n_samples, device=o.device, dtype=torch.float32)
    if perturb:
        u = torch.rand(R, n_samples, device=o.device, generator=gen)
    else:
        u = torch.full((R, n_samples), 0.5, device=o.device)
    t = near[:, None] + (far - near)[:, None] * (base + u) / n_samples
    if quad == "nerf":
        delta = torch.cat([t[:, 1:], far[:, None]], -1) - t
    else:  # "bin": every sample stands for its whole stratum, delta_i = (far - near) / S  (not NeRF's rule)
        delta = ((far - near) / n_samples)[:, None].expand_as(t)
    pts = o[:, None, :] + t[..., None] * d[:, None, :]
    sigma, rgb = field(pts, d)
    tau = sigma * delta
    # T_i = prod_{j<i} (1 - alpha_j) = exp(-sum_{j<i} sigma_j delta_j)   (exclusive cumulative sum)
    trans = torch.exp(-(torch.cumsum(tau, -1) - tau))
    alpha = 1.0 - torch.exp(-tau)
    w = trans * alpha
    acc = w.sum(-1)
    color = (w[..., None] * rgb).sum(1) + (1.0 - acc)[:, None] * bg
    depth = (w * t).sum(-1)
    if not extras:
        return color, depth, acc
    # Depth definitions (the returned `depth` above is the prototype's sum_i w_i t_i = "exp_start"):
    #   exp       : sum_i w_i (t_i + delta_i / 2)  - expected depth with the centre of interval i
    #               ([t_i, t_i + delta_i] is the stretch whose opacity alpha_i the quadrature assigns to sample i)
    #   med       : where the transmittance T(t) falls to 0.5, with sigma piecewise constant (= sigma_i on
    #               [t_i, t_i + delta_i]):  T(t) = T_i exp(-sigma_i (t - t_i))  ->  t = t_i + ln(2 T_i) / sigma_i
    #               in the first interval with T_i > 0.5 >= T_{i+1}; nan if T never reaches 0.5 (acc < 0.5)
    #   norm      : sum_i w_i t_i / acc (prototype's normalised version)
    #   expn      : exp / acc  (removes the pull towards the camera by the white remainder (1 - acc) when acc < 1)
    trans_next = trans * torch.exp(-tau)
    cross = (trans > 0.5) & (trans_next <= 0.5)
    first = cross.float().argmax(-1, keepdim=True)
    Ti, si, ti = trans.gather(1, first)[:, 0], sigma.gather(1, first)[:, 0], t.gather(1, first)[:, 0]
    tmed = ti + torch.log((2 * Ti).clamp(min=1.0)) / si.clamp(min=1e-12)
    med = torch.where(cross.any(-1), tmed, torch.full_like(depth, float("nan")))
    dexp = (w * (t + 0.5 * delta)).sum(-1)
    ex = dict(depth_exp=dexp, depth_med=med, depth_norm=depth / acc.clamp(min=1e-6), depth_expn=dexp / acc.clamp(min=1e-6),
              t=t, delta=delta, sigma=sigma, alpha=alpha, trans=trans, w=w, rgb=rgb)
    return color, depth, acc, ex


class Data:
    def __init__(self, root, split, device, indices=None, load_depth=False, load_ids=False, load_alpha=False):
        with open(os.path.join(root, "transforms.json"), encoding="utf-8") as f:
            self.meta = meta = json.load(f)
        frames = meta["frames"][split]
        if indices is not None:
            frames = [frames[i] for i in indices]
        self.frames = frames
        self.H, self.W, self.focal = meta["H"], meta["W"], meta["focal"]
        imgs = [np.asarray(Image.open(os.path.join(root, fr["rgb"])).convert("RGB")) for fr in frames]
        self.imgs = torch.from_numpy(np.stack(imgs)).to(device).float() / 255.0  # [N,H,W,3]
        self.c2w = torch.tensor([fr["c2w"] for fr in frames], dtype=torch.float32, device=device)
        self.n = len(frames)
        self.depth = None
        if load_depth:
            self.depth = np.stack([np.load(os.path.join(root, fr["depth"])) for fr in frames])
        self.alpha = None
        if load_alpha:
            self.alpha = np.stack([np.asarray(Image.open(os.path.join(root, fr["alpha"]))) for fr in frames])
        self.ids = None
        if load_ids:
            self.ids = np.stack([np.asarray(Image.open(os.path.join(root, fr["ids"]))) for fr in frames])

    def rays(self, img, i, j):
        """img, i (row), j (col): int64 tensors of equal shape -> o, d [B,3] (d unit length)."""
        x = (j.float() + 0.5 - self.W / 2) / self.focal
        y = -(i.float() + 0.5 - self.H / 2) / self.focal
        dc = torch.stack([x, y, -torch.ones_like(x)], -1)
        M = self.c2w[img]
        d = Fn.normalize((M[:, :3, :3] @ dc[..., None])[..., 0], dim=-1)
        return M[:, :3, 3], d

    def sample(self, B, gen):
        flat = torch.randint(0, self.n * self.H * self.W, (B,), device=self.imgs.device, generator=gen)
        img = flat // (self.H * self.W)
        pix = flat % (self.H * self.W)
        i, j = pix // self.W, pix % self.W
        o, d = self.rays(img, i, j)
        return o, d, self.imgs[img, i, j]


# ----------------------------------------------------------------------------- precision
def precision_ctx(mode):
    if mode in ("bf16", "fp16"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if mode == "bf16" else torch.float16)
    return torch.autocast("cuda", enabled=False)


def set_matmul(mode):
    tf = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf
    torch.backends.cudnn.allow_tf32 = tf


def set_determinism(strict=False):
    """strict=True forces PyTorch's deterministic kernels.  It is OFF by default: in strict mode
    index_add_ (the hash-table gradient scatter) falls back to a sort-based kernel and a hash step
    takes ~71 ms instead of ~33 ms (4096 rays x 128 samples).  Without it the atomic adds make the
    float summation order vary, so two runs with the same seed can differ slightly (see repro run)."""
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(strict, warn_only=True)


EXTRA_DEPTHS = ("depth_exp", "depth_med", "depth_norm", "depth_expn")
FRONT_MARGINS = (0.02, 0.05)


@torch.no_grad()
def render_image(field, data, k, n_samples, prec, chunk_rays, quad="nerf", extras=False, gt_depth=None):
    """extras=True also returns {depth_exp, depth_med, depth_norm} images and, if gt_depth (tensor [H*W],
    inf on background) is given, front_mass_{002,005}: sum of the weights w_i whose interval centre
    t_i + delta_i/2 lies more than 0.02 / 0.05 in front of the GT depth."""
    H, W = data.H, data.W
    dev = data.imgs.device
    ii, jj = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    img = torch.full_like(ii, k)
    rgb = torch.empty(H * W, 3, device=dev)
    dep = torch.empty(H * W, device=dev)
    acc = torch.empty(H * W, device=dev)
    keys = list(EXTRA_DEPTHS) + ([f"front_mass_{round(m * 100):03d}" for m in FRONT_MARGINS]
                                 if gt_depth is not None else [])
    ext = {key: torch.empty(H * W, device=dev) for key in keys} if extras else None
    for s in range(0, H * W, chunk_rays):
        o, d = data.rays(img[s:s + chunk_rays], ii[s:s + chunk_rays], jj[s:s + chunk_rays])
        with precision_ctx(prec):
            out = render_rays(field, o, d, n_samples, perturb=False, quad=quad, extras=extras)
        c, z, a = out[:3]
        rgb[s:s + chunk_rays], dep[s:s + chunk_rays], acc[s:s + chunk_rays] = c.float(), z.float(), a.float()
        if extras:
            ex = out[3]
            for key in EXTRA_DEPTHS:
                ext[key][s:s + chunk_rays] = ex[key].float()
            if gt_depth is not None:
                tm = ex["t"] + 0.5 * ex["delta"]
                g = gt_depth[s:s + chunk_rays, None]
                for m in FRONT_MARGINS:
                    ext[f"front_mass_{round(m * 100):03d}"][s:s + chunk_rays] = (ex["w"] * (tm < g - m)).sum(-1).float()
    if extras:
        return rgb.view(H, W, 3), dep.view(H, W), acc.view(H, W), {key: v.view(H, W) for key, v in ext.items()}
    return rgb.view(H, W, 3), dep.view(H, W), acc.view(H, W)


def psnr_of(mse):
    return float(-10 * math.log10(max(mse, 1e-20)))


@torch.no_grad()
def evaluate(field, test, n_samples, prec, chunk_rays, save_dir=None, save_views=(), save_all_rgb=False, quad="nerf",
             extras=False):
    """Per-view PSNR (MAX=1, white composite, prediction clipped to [0,1]) and depth errors on GT-surface
    pixels: |sum_i w_i t_i - d_gt| (raw expected depth, as specified) and |depth/acc - d_gt| (extra).
    extras=True: also signed / absolute medians of the alternative depth definitions (render_rays extras).
    If test.ids is loaded: PSNR on sphere pixels (GT id 3) and on all other pixels."""
    field.eval()
    ps, errs, errs_n, signed = [], [], [], []
    ext_err = {key: [] for key in ("exp", "med", "norm", "expn")}
    acc_surf = []  # accumulated opacity on the GT-surface pixels  # signed errors on GT-surface pixels, per view
    cover = []  # GT alpha == 1 on the GT-surface pixels (full pixel coverage)
    front = {}
    region = {"sphere": [], "rest": []}  # per-view (mse, n_pixels) on GT id == 3 (sphere) / all other pixels
    for k in range(test.n):
        gtd = torch.from_numpy(test.depth[k].reshape(-1)).to(test.imgs.device) if extras else None
        out = render_image(field, test, k, n_samples, prec, chunk_rays, quad, extras=extras, gt_depth=gtd)
        rgb, dep, acc = out[:3]
        mse = torch.mean((rgb.clamp(0, 1) - test.imgs[k]) ** 2).item()
        ps.append(psnr_of(mse))
        gt = test.depth[k]
        m = np.isfinite(gt)
        dn = dep.cpu().numpy()
        an = acc.cpu().numpy()
        errs.append(np.abs(dn[m] - gt[m]))
        signed.append(dn[m] - gt[m])
        errs_n.append(np.abs(dn[m] / np.maximum(an[m], 1e-6) - gt[m]))
        if extras:
            for key in ext_err:
                ext_err[key].append(out[3]["depth_" + key].cpu().numpy()[m] - gt[m])
            acc_surf.append(an[m])
            for key, v in out[3].items():
                if key.startswith("front_mass_"):
                    front.setdefault(key, []).append(v.cpu().numpy()[m])
            if getattr(test, "alpha", None) is not None:
                cover.append(test.alpha[k][m] >= 255)
        if getattr(test, "ids", None) is not None:
            se = ((rgb.clamp(0, 1) - test.imgs[k]) ** 2).mean(-1).cpu().numpy()
            sph = test.ids[k] == 3
            for name, mk in (("sphere", sph), ("rest", ~sph)):
                region[name].append((float(se[mk].mean()) if mk.any() else float("nan"), int(mk.sum())))
        if save_dir is not None and (save_all_rgb or k in save_views):
            os.makedirs(save_dir, exist_ok=True)
            Image.fromarray((rgb.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(
                os.path.join(save_dir, f"test{k:03d}.png"))
        if save_dir is not None and k in save_views:
            np.save(os.path.join(save_dir, f"test{k:03d}_depth.npy"), dn.astype(np.float32))
            np.save(os.path.join(save_dir, f"test{k:03d}_acc.npy"), an.astype(np.float32))
            if extras:
                for key in ("exp", "med"):
                    np.save(os.path.join(save_dir, f"test{k:03d}_depth_{key}.npy"),
                            out[3]["depth_" + key].cpu().numpy().astype(np.float32))
    field.train()
    e = np.concatenate(errs)
    en = np.concatenate(errs_n)
    res = dict(psnr_mean=float(np.mean(ps)), psnr_per_view=[round(p, 4) for p in ps],
               psnr_min=float(np.min(ps)), psnr_max=float(np.max(ps)),
               depth_mae=float(e.mean()), depth_median=float(np.median(e)),
               depth_p90=float(np.quantile(e, 0.9)),
               depth_signed_median=float(np.median(np.concatenate(signed))),
               depth_norm_mae=float(en.mean()), depth_norm_median=float(np.median(en)),
               depth_pixels=int(e.size))
    if extras:
        # depth metrics per definition (GT-surface pixels of all views pooled); "_cov1" = only pixels whose
        # GT alpha is 1 (pixel fully covered by an object: excludes silhouette pixels, where the GT depth of
        # the centre ray and the 4x4-averaged GT colour disagree).  med is nan where T never reaches 0.5;
        # those pixels are left out of the med statistics and counted in med_valid_frac.
        cov = np.concatenate(cover) if cover else None
        defs = {k_: np.concatenate(v) for k_, v in ext_err.items()}
        defs["exp_start"] = np.concatenate(signed)
        for key, sg in defs.items():
            ok = np.isfinite(sg)
            a = np.abs(sg[ok])
            res[f"{key}_mae"] = float(a.mean()) if ok.any() else float("nan")
            res[f"{key}_abs_med"] = float(np.median(a)) if ok.any() else float("nan")
            res[f"{key}_signed_med"] = float(np.median(sg[ok])) if ok.any() else float("nan")
            res[f"{key}_valid_frac"] = float(ok.mean())
            if cov is not None:
                okc = ok & cov
                res[f"{key}_mae_cov1"] = float(np.abs(sg[okc]).mean()) if okc.any() else float("nan")
        if cov is not None:
            res["cov1_pixel_frac"] = float(cov.mean())
        res["acc_med"] = float(np.median(np.concatenate(acc_surf)))
        for key, v in front.items():
            res[key] = float(np.concatenate(v).mean())
    if region["sphere"]:
        # region PSNR: per view PSNR of the mean squared error over that region's pixels, then the mean over
        # the views where the region has at least one pixel (same averaging as psnr_mean)
        for name, lst in region.items():
            pv = [psnr_of(mse_) for mse_, n_ in lst if n_ > 0]
            res[f"psnr_{name}_mean"] = float(np.mean(pv))
            res[f"psnr_{name}_per_view"] = [round(psnr_of(mse_), 4) if n_ > 0 else None for mse_, n_ in lst]
            res[f"pixels_{name}_per_view"] = [n_ for _, n_ in lst]
    return res


# ----------------------------------------------------------------------------- training
HASH_DEFAULT = dict(model="hash", L=16, F=2, log2T=19, n_min=16, n_max=512, density_act="trunc_exp",
                    init_scale=1e-4, grad_mode="atomic")
FREQ_DEFAULT = dict(model="freq", pos_freqs=10, dir_freqs=4, width=256, depth=8, skip=5, density_act="trunc_exp")
TRAIN_DEFAULT = dict(seed=0, steps=5000, batch_rays=4096, n_samples=128, precision="fp32", lr=1e-2,
                     betas=(0.9, 0.99), eps=1e-15, mlp_weight_decay=1e-6, train_views="all",
                     eval_samples=None, eval_chunk_rays=8192, warmup_steps=50)


def make_optimizer(field, tr):
    if tr.get("optimizer", "adam_split") == "adam_split":  # hash: weight decay only on MLP weights
        dec, nodec = [], []
        for p in field.mlp_parameters():
            (dec if p.dim() == 2 else nodec).append(p)
        groups = [dict(params=dec, weight_decay=tr["mlp_weight_decay"]), dict(params=nodec, weight_decay=0.0)]
        if hasattr(field, "enc"):
            groups.append(dict(params=list(field.enc.parameters()), weight_decay=0.0))
        return torch.optim.Adam(groups, lr=tr["lr"], betas=tuple(tr["betas"]), eps=tr["eps"])
    return torch.optim.Adam(field.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]), eps=tr["eps"])


def env_info():
    return dict(
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), python=platform.python_version(), numpy=np.__version__,
        os=platform.platform(), torch_compile="not used: triton is not installed in this venv (Windows)",
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
    )


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def code_hashes():
    """sha256 of the code that determines a run's numbers (written into every result.json / meta.json)."""
    out = {}
    for fn in ("nerf.py", "scene.py", "attrib.py", "experiments.py"):
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            out[fn] = file_sha256(p)
    return out


def train_run(name, cfg, tr, data_root, out_root, eval_steps, contact_views, log, force=False,
              run_dir=None, ckpt_steps=(), hook=None):
    """ckpt_steps: save the model state at these steps (0 = initialisation) as ckpt_step{N}.pt.
    hook: object with .steps (set of steps) and .after_backward(step, field, loss); on those steps the
    field captures its encoder input/output (HashField.capture) and the hook is called after backward,
    before the optimiser step.  Checkpoint and hook time is excluded from the training wall-clock."""
    d = run_dir or os.path.join(out_root, "runs", name)
    res_path = os.path.join(d, "result.json")
    spec = dict(cfg=cfg, train=tr, eval_steps=sorted(eval_steps), data=os.path.abspath(data_root))
    if ckpt_steps:
        spec["ckpt_steps"] = sorted(ckpt_steps)
    if tr.get("cache_code_key", False):  # formal runs: a change to nerf.py or scene.py invalidates the cache
        ch = code_hashes()
        spec["code_key"] = {k_: ch[k_] for k_ in ("nerf.py", "scene.py")}
    if not force and os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("spec") == json.loads(json.dumps(spec)):
            log(f"[cache] {name}: {old['evals'][-1]['psnr_mean']:.3f} dB" if old["evals"] else f"[cache] {name}")
            return old
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    code = code_hashes()
    dev = torch.device("cuda")
    set_determinism()
    set_matmul(tr["precision"])
    torch.manual_seed(tr["seed"])
    np.random.seed(tr["seed"])
    with open(os.path.join(data_root, "transforms.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tv = tr["train_views"]
    if tv == "all":
        idx = None
    elif isinstance(tv, (list, tuple)):
        idx = [int(i) for i in tv]
    else:
        idx = meta["train_subsets"][str(tv)]
    train = Data(data_root, "train", dev, idx)
    test = Data(data_root, "test", dev, tr.get("test_views"), load_depth=True, load_ids=True, load_alpha=True)
    field = build_field(cfg).to(dev)
    opt = make_optimizer(field, tr)
    scaler = torch.amp.GradScaler("cuda", enabled=tr["precision"] == "fp16")
    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + tr["seed"])
    n_params = {"encoding": sum(p.numel() for p in field.enc.parameters()) if hasattr(field, "enc") else 0,
                "mlp": sum(p.numel() for p in field.mlp_parameters())}
    eval_samples = tr["eval_samples"] or tr["n_samples"]
    steps = tr["steps"]
    eval_steps = sorted(set(eval_steps) | ({steps} if tr.get("final_eval", True) else set()))
    ckpt_steps = set(ckpt_steps)
    hook_steps = set(hook.steps) if hook is not None else set()
    curve, evals = [], []
    if 0 in ckpt_steps:
        torch.save(field.state_dict(), os.path.join(d, "ckpt_step0.pt"))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    wall = 0.0
    wall_at_warm = None
    hook_s = 0.0
    t_last = time.perf_counter()
    log(f"[run] {name}: {cfg['model']} views={train.n} B={tr['batch_rays']} S={tr['n_samples']} "
        f"lr={tr['lr']} prec={tr['precision']} steps={steps}  nerf.py {code.get('nerf.py', '')[:12]}")
    peak_train = 0
    for step in range(1, steps + 1):
        hooked = step in hook_steps
        if hooked:
            field.capture = True
        o, dr, target = train.sample(tr["batch_rays"], gen)
        with precision_ctx(tr["precision"]):
            rgb, _, _ = render_rays(field, o, dr, tr["n_samples"], perturb=True, gen=gen,
                                    quad=tr.get("quadrature", "nerf"))
        loss = torch.mean((rgb.float() - target) ** 2)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if hooked:
            torch.cuda.synchronize()
            th = time.perf_counter()
            hook.after_backward(step, field, loss)
            field.capture = False
            field.captured = None
            torch.cuda.synchronize()
            hook_s += time.perf_counter() - th
        scaler.step(opt)
        scaler.update()
        boundary = step == tr["warmup_steps"] or step % 100 == 0 or step in eval_steps or step in ckpt_steps
        if boundary:
            torch.cuda.synchronize()
            now = time.perf_counter()
            wall += now - t_last - hook_s
            hook_s = 0.0
            if step == tr["warmup_steps"]:
                wall_at_warm = wall
            lv = loss.item()
            if not math.isfinite(lv):
                raise RuntimeError(f"{name}: non-finite loss at step {step}")
            if step % 100 == 0:
                curve.append((step, round(wall, 3), lv))
            if step in ckpt_steps:
                torch.save(field.state_dict(), os.path.join(d, f"ckpt_step{step}.pt"))
            if step in eval_steps:
                peak_train = max(peak_train, torch.cuda.max_memory_allocated())
                final = step == steps
                ev = evaluate(field, test, eval_samples, tr["precision"], tr["eval_chunk_rays"],
                              save_dir=os.path.join(d, f"step{step}"), save_views=contact_views,
                              save_all_rgb=final, quad=tr.get("quadrature", "nerf"),
                              extras=tr.get("eval_extras", False))
                ev.update(step=step, wall_s=wall, train_loss=lv)
                evals.append(ev)
                log(f"  step {step:5d}  wall {wall:7.1f}s  loss {lv:.5f}  test PSNR {ev['psnr_mean']:.3f} dB  "
                    f"depth MAE {ev['depth_mae']:.4f} med {ev['depth_median']:.4f}"
                    + (f"  exp/med signed {ev['exp_signed_med']:+.4f}/{ev['med_signed_med']:+.4f}" if "exp_signed_med" in ev else ""))
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t_last = time.perf_counter()
    peak_train = max(peak_train, torch.cuda.max_memory_allocated())
    ms = 1000.0 * (wall - wall_at_warm) / (steps - tr["warmup_steps"])
    final_s512 = None
    if tr.get("final_eval_s512", False):  # the final model once more with 512 samples per ray
        t0 = time.perf_counter()
        final_s512 = evaluate(field, test, 512, tr["precision"], max(512, tr["eval_chunk_rays"] * 128 // 512),
                              quad=tr.get("quadrature", "nerf"), extras=True)
        final_s512.update(step=steps, eval_samples=512, render_s=time.perf_counter() - t0)
        log(f"  final S=512: PSNR {final_s512['psnr_mean']:.3f} dB  exp signed med {final_s512['exp_signed_med']:+.4f}  "
            f"med signed med {final_s512['med_signed_med']:+.4f}")
    res = dict(name=name, spec=json.loads(json.dumps(spec)), env=env_info(), code_sha256=code,
               finished=time.strftime("%Y-%m-%d %H:%M:%S"), n_train_views=train.n,
               train_view_indices=idx, resolution=[train.H, train.W], params=n_params,
               ms_per_step=ms, ms_per_step_definition=f"mean over steps {tr['warmup_steps']+1}..{steps} "
               "(evaluation time excluded)", wall_s_total=wall, peak_mem_train_bytes=int(peak_train),
               peak_mem_train_gib=peak_train / 2 ** 30,
               levels=getattr(field, "Ns", None),
               dense_levels=getattr(getattr(field, "enc", None), "n_dense", None),
               evals=evals, final_s512=final_s512, loss_curve=curve)
    torch.save(field.state_dict(), os.path.join(d, "model.pt"))
    with open(os.path.join(d, "curve.csv"), "w", encoding="utf-8") as f:
        f.write("step,wall_s,train_loss\n")
        for s, w_, lv in curve:
            f.write(f"{s},{w_},{lv}\n")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log(f"[done] {name}: {ms:.2f} ms/step, peak {peak_train / 2**30:.2f} GiB")
    del field, opt, train, test
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- precision bench
def precision_bench(data_root, out_root, log, steps=300):
    """Step time and loss after `steps` steps for each precision mode (same seed / rays)."""
    dev = torch.device("cuda")
    set_determinism()
    train = Data(data_root, "train", dev)
    out = []
    for model in ("hash", "freq"):
        cfg = dict(HASH_DEFAULT if model == "hash" else FREQ_DEFAULT)
        for prec in ("fp32", "tf32", "bf16", "fp16"):
            set_matmul(prec)
            torch.manual_seed(0)
            field = build_field(cfg).to(dev)
            tr = dict(TRAIN_DEFAULT, lr=1e-2 if model == "hash" else 5e-4)
            if model == "freq":
                tr.update(optimizer="adam", betas=(0.9, 0.999), eps=1e-8)
            opt = make_optimizer(field, tr)
            scaler = torch.amp.GradScaler("cuda", enabled=prec == "fp16")
            gen = torch.Generator(device=dev)
            gen.manual_seed(10_000)
            losses = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = None
            for step in range(1, steps + 1):
                if step == 51:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                o, dr, target = train.sample(4096, gen)
                with precision_ctx(prec):
                    rgb, _, _ = render_rays(field, o, dr, 128, perturb=True, gen=gen)
                loss = torch.mean((rgb.float() - target) ** 2)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if step > steps - 20:
                    losses.append(loss.item())
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - t0) / (steps - 50)
            r = dict(model=model, precision=prec, batch_rays=4096, n_samples=128, steps=steps,
                     ms_per_step=ms, mean_loss_last20=float(np.mean(losses)),
                     finite=bool(np.all(np.isfinite(losses))),
                     peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            log(f"[precision] {model} {prec}: {ms:.2f} ms/step, loss(last20) {r['mean_loss_last20']:.5f}, "
                f"peak {r['peak_mem_gib']:.2f} GiB")
            out.append(r)
            del field, opt
            torch.cuda.empty_cache()
    set_matmul("fp32")
    with open(os.path.join(out_root, "precision_bench.json"), "w", encoding="utf-8") as f:
        json.dump(dict(env=env_info(), results=out), f, indent=1)
    return out


# ----------------------------------------------------------------------------- prototype plan
def proto_plan(prec_hash, prec_freq):
    H = dict(HASH_DEFAULT)
    Fq = dict(FREQ_DEFAULT)
    th = dict(TRAIN_DEFAULT, precision=prec_hash)
    tf = dict(TRAIN_DEFAULT, precision=prec_freq, lr=5e-4, optimizer="adam", betas=(0.9, 0.999), eps=1e-8)
    plan = [
        ("hash_main", H, dict(th, steps=10000), [500, 1000, 2000, 3000, 5000, 10000]),
        ("freq_main", Fq, dict(tf, steps=5000), [500, 1000, 2000, 3000, 5000]),
    ]
    for b, s in ((8192, 64), (2048, 256), (8192, 128), (4096, 64)):
        plan.append((f"hash_b{b}_s{s}", H, dict(th, steps=2000, batch_rays=b, n_samples=s), [1000, 2000]))
    for v in (25, 8, 3):
        plan.append((f"hash_views{v}", H, dict(th, steps=3000, train_views=v), [1000, 3000]))
    # same config and seed as hash_main, stopped at 2000: measures run-to-run spread of the atomic scatter
    plan.append(("hash_repro2000", H, dict(th, steps=2000), [500, 1000, 2000]))
    plan.append(("hash_T15", dict(H, log2T=15), dict(th, steps=5000), [500, 1000, 2000, 5000]))
    plan.append(("hash_Nmax1024", dict(H, n_max=1024), dict(th, steps=5000), [500, 1000, 2000, 5000]))
    # extra (not in the spec): constant-delta "bin" quadrature, to see whether the depth bias is NeRF's delta rule
    plan.append(("hash_binquad", H, dict(th, steps=5000, quadrature="bin"), [500, 1000, 2000, 5000]))
    return plan


def eval_sample_sweep(name, data_root, out_root, log, samples=(64, 128, 256, 512)):
    """Re-evaluate a finished run's final model with different samples per ray (no retraining).
    Separates the depth error caused by the sampling quadrature from the error of the learned field."""
    d = os.path.join(out_root, "runs", name)
    path = os.path.join(d, "eval_samples.json")
    if os.path.exists(path):
        return
    with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
        res = json.load(f)
    cfg, tr = res["spec"]["cfg"], res["spec"]["train"]
    dev = torch.device("cuda")
    set_matmul(tr["precision"])
    field = build_field(cfg).to(dev)
    field.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location=dev))
    test = Data(data_root, "test", dev, load_depth=True)
    out = []
    for s in samples:
        t0 = time.perf_counter()
        ev = evaluate(field, test, s, tr["precision"], max(1024, tr["eval_chunk_rays"] * 128 // s),
                      quad=tr.get("quadrature", "nerf"))
        torch.cuda.synchronize()
        ev.update(samples_per_ray=s, render_s_25_views=time.perf_counter() - t0)
        ev.pop("psnr_per_view")
        out.append(ev)
        log(f"[eval-sweep] {name} S={s}: PSNR {ev['psnr_mean']:.3f}  depth MAE {ev['depth_mae']:.4f} "
            f"med {ev['depth_median']:.4f}  ({ev['render_s_25_views']:.1f} s)")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(run=name, trained_steps=tr["steps"], trained_samples=tr["n_samples"], results=out), f, indent=1)
    del field, test
    torch.cuda.empty_cache()


def contact_views(data_root):
    """Test views with the lowest, median and highest camera elevation."""
    with open(os.path.join(data_root, "transforms.json"), encoding="utf-8") as f:
        fr = json.load(f)["frames"]["test"]
    order = sorted(range(len(fr)), key=lambda k: fr[k]["elevation_deg"])
    return [order[0], order[len(order) // 2], order[-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["proto", "precision", "report"])
    ap.add_argument("--data", default=os.path.join(PROTO, "data"))
    ap.add_argument("--out", default=PROTO)
    ap.add_argument("--only", default="", help="comma-separated run names from the proto plan")
    ap.add_argument("--fresh", action="store_true", help="ignore cached runs")
    ap.add_argument("--prec-hash", default="bf16")
    ap.add_argument("--prec-freq", default="bf16")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "run_log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} nerf.py {' '.join(sys.argv[1:])}")
    if args.stage == "precision":
        precision_bench(args.data, args.out, log)
        return
    if args.stage == "proto":
        if args.fresh and os.path.isdir(os.path.join(args.out, "runs")) and not args.only:
            shutil.rmtree(os.path.join(args.out, "runs"))
        only = [s for s in args.only.split(",") if s]
        cv = contact_views(args.data)
        if not only:
            import test_nerf
            test_nerf.main(os.path.join(args.out, "selftest.json"))
            if args.fresh or not os.path.exists(os.path.join(args.out, "precision_bench.json")):
                precision_bench(args.data, args.out, log)
        for name, cfg, tr, ev in proto_plan(args.prec_hash, args.prec_freq):
            if only and name not in only:
                continue
            train_run(name, cfg, tr, args.data, args.out, ev, cv, log, force=args.fresh)
            if name in ("hash_main", "freq_main", "hash_binquad"):
                eval_sample_sweep(name, args.data, args.out, log)
    if not args.no_report:
        import report
        report.build(args.data, args.out, log)


if __name__ == "__main__":
    main()
