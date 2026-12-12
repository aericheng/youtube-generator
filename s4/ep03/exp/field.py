"""Our own pure-PyTorch hash-grid fields for s4/ep03 (SPEC 1.3).  HashGrid3D / HashField / TruncExp / sh_deg4 are COPIED from
our own s4/ep02/exp/nerf.py (not imported, so later edits to ep02 cannot change ep03's code hashes) and then extended with the
density-only ProposalField (SPEC 3, variant iii).  Written from the Instant-NGP / mip-NeRF 360 papers' equations only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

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
    """Big field: 16-level hash grid (F=2) -> density MLP 1x64 -> 16 -> colour MLP 2x64 on (16 feats + 16 SH of the direction)."""

    def __init__(self, cfg):
        super().__init__()
        _, Ns = level_resolutions(cfg["n_min"], cfg["n_max"], cfg["L"])
        self.Ns = Ns
        self.enc = HashGrid3D(Ns, cfg["F"], cfg["log2T"], cfg.get("init_scale", 1e-4))
        self.density_net = mlp(self.enc.out_dim, 64, 1, 16)
        self.color_net = mlp(16 + 16, 64, 2, 3)
        self.act = cfg.get("density_act", "trunc_exp")
        glorot_(self.density_net)
        glorot_(self.color_net)

    def mlp_parameters(self):
        return list(self.density_net.parameters()) + list(self.color_net.parameters())

    def density(self, u):
        """sigma only (probes): u [R,S,3] -> [R,S]."""
        R, S, _ = u.shape
        x01 = ((u.reshape(-1, 3) + 1) * 0.5).clamp(0.0, 1.0 - 1e-6)
        return density_act(self.density_net(self.enc(x01))[:, 0], self.act).view(R, S)

    def forward(self, u, dirs):
        """u [R,S,3] in [-1,1]^3, dirs [R,3] unit -> sigma [R,S], rgb [R,S,3]."""
        R, S, _ = u.shape
        x01 = ((u.reshape(-1, 3) + 1) * 0.5).clamp(0.0, 1.0 - 1e-6)
        feat = self.enc(x01)
        h = self.density_net(feat)
        sigma = density_act(h[:, 0], self.act)
        sh = sh_deg4(dirs)[:, None, :].expand(R, S, 16).reshape(-1, 16)
        rgb = torch.sigmoid(self.color_net(torch.cat([h, sh.to(h.dtype)], -1)).float())
        return sigma.view(R, S), rgb.view(R, S, 3)


class ProposalField(nn.Module):
    """Small density-only field (SPEC 3 iii): hash grid L=8, F=2, T=2^17, N 16..256 + density MLP 1x32 -> 1.  No colour branch."""

    def __init__(self, cfg):
        super().__init__()
        _, Ns = level_resolutions(cfg["n_min"], cfg["n_max"], cfg["L"])
        self.Ns = Ns
        self.enc = HashGrid3D(Ns, cfg["F"], cfg["log2T"], cfg.get("init_scale", 1e-4))
        self.density_net = mlp(self.enc.out_dim, 32, 1, 1)
        self.act = cfg.get("density_act", "trunc_exp")
        glorot_(self.density_net)

    def mlp_parameters(self):
        return list(self.density_net.parameters())

    def forward(self, u, dirs=None):
        R, S, _ = u.shape
        x01 = ((u.reshape(-1, 3) + 1) * 0.5).clamp(0.0, 1.0 - 1e-6)
        h = self.density_net(self.enc(x01))
        return density_act(h[:, 0], self.act).view(R, S)

    density = forward


class FreqFieldE(nn.Module):
    """Experiment E field (SPEC 6): small frequency-encoding MLP (no hash grid): 8 position frequencies, 4 layers x 128 with the
    encoded position re-injected at layer index 2 (the 3rd layer), 4 direction frequencies.  Point PE when var is None;
    IPE otherwise: gamma(mu, diag Sigma) = [mu, sin(f mu) exp(-f^2 var/2), cos(f mu) exp(-f^2 var/2)], f = pi 2^l
    (the Gaussian expectation of the sin/cos features; facts Eq. 1 restricted to the diagonal)."""

    def __init__(self, cfg):
        super().__init__()
        self.K, self.Kd, W = cfg.get("pos_freqs", 8), cfg.get("dir_freqs", 4), cfg.get("width", 128)
        self.register_buffer("freqs", (2.0 ** torch.arange(self.K)) * math.pi, persistent=False)
        self.register_buffer("dfreqs", (2.0 ** torch.arange(self.Kd)) * math.pi, persistent=False)
        d_pe, d_de = 3 + 6 * self.K, 3 + 6 * self.Kd
        self.skip = 2
        dims = [d_pe, W, W, W + d_pe, W]
        self.layers = nn.ModuleList([nn.Linear(d_pe, W), nn.Linear(W, W), nn.Linear(W + d_pe, W), nn.Linear(W, W)])
        self.sigma_out = nn.Linear(W, 1)
        self.feat_out = nn.Linear(W, W)
        self.color_net = nn.Sequential(nn.Linear(W + d_de, W // 2), nn.ReLU(inplace=True), nn.Linear(W // 2, 3))
        self.act = cfg.get("density_act", "trunc_exp")
        glorot_(self)

    def mlp_parameters(self):
        return list(self.parameters())

    def enc_pos(self, u, var):
        a = (u[..., None] * self.freqs).flatten(-2)
        s, c = torch.sin(a), torch.cos(a)
        if var is not None:
            att = torch.exp(-0.5 * (self.freqs ** 2) * var[..., None]).flatten(-2)
            s, c = s * att, c * att
        return torch.cat([u, s, c], -1)

    def forward(self, u, dirs, var=None):
        R, S, _ = u.shape
        g = self.enc_pos(u.reshape(-1, 3), None if var is None else var.reshape(-1, 3))
        h = g
        for k, lin in enumerate(self.layers):
            if k == self.skip:
                h = torch.cat([h, g.to(h.dtype)], -1)
            h = Fn.relu(lin(h))
        sigma = density_act(self.sigma_out(h)[:, 0], self.act)
        a = (dirs[..., None] * self.dfreqs).flatten(-2)
        de = torch.cat([dirs, torch.sin(a), torch.cos(a)], -1)[:, None, :].expand(R, S, -1).reshape(R * S, -1)
        rgb = torch.sigmoid(self.color_net(torch.cat([self.feat_out(h), de.to(h.dtype)], -1)).float())
        return sigma.view(R, S), rgb.view(R, S, 3)

    def density(self, u, var=None):
        return self.forward(u, torch.zeros(u.shape[0], 3, device=u.device), var)[0]


BIG_CFG = dict(L=16, F=2, log2T=19, n_min=16, n_max=1024, density_act="trunc_exp")
PROP_CFG = dict(L=8, F=2, log2T=17, n_min=16, n_max=256, density_act="trunc_exp")


def corner_coords_finest(field, u):
    """Integer grid-corner coordinates of the finest level for u [P,3] in [-1,1]^3 -> (ix,iy,iz) base corner [P,3] int64."""
    x01 = ((u + 1) * 0.5).clamp(0.0, 1.0 - 1e-6)
    return torch.floor(x01 * field.enc.Ni_t[-1].float()).long()
