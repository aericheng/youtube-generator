"""Rendering, sampling, losses and probes for s4/ep03 (SPEC 1.4-1.6, 3, 4).  Our own pure-PyTorch code, written from the
mip-NeRF 360 equations in ../facts.md (contract Eq. 10, s-space Eq. 11, bound/L_prop Eq. 12-13, L_dist Eq. 14-15, annealing
Eq. 18) and the NeRF quadrature (NeRF Eq. 3-4).

Conventions
  * Every ray is parameterised by a *sampling coordinate* s in [0,1]:
      mapping "a"/"b" (bounded box, half-size 1.5 / 64): t = t_n + s (t_exit - t_n)          (equal spacing in t)
      mapping "c"    (contraction + disparity)         : t = 1 / (s/t_f + (1-s)/t_n)         (Eq. 11 with g(x) = 1/x)
    t_n = 0.2, t_f = 1000.
  * A histogram is a sorted edge vector e (K+1 values in s) and weights w (K).  The field is evaluated at the midpoint
    (in s) of every interval, alpha_i = 1 - exp(-sigma_i (t(e_{i+1}) - t(e_i))), w_i = T_i alpha_i (NeRF Eq. 3-4).
  * "normalised ray distance s" for L_dist / L_prop / compactness is always the disparity one, s_disp(t) (Eq. 11, g = 1/x),
    also for mappings a/b (so the numbers are comparable).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import field as F

T_N = 0.2
T_F = 1000.0
BOX_HALF = {"a": 1.5, "b": 64.0}
CHARB_EPS = 1e-3
W_EPS = 1e-7


# ----------------------------------------------------------------------------- coordinate maps
def contract(x):
    """Eq. 10 with the L2 norm: x if |x| <= 1 else (2 - 1/|x|) x/|x|."""
    r = x.norm(dim=-1, keepdim=True)
    rs = r.clamp(min=1e-12)
    return torch.where(r <= 1.0, x, (2.0 - 1.0 / rs) * x / rs)


def to_u(x, mapping):
    if mapping == "a":
        return x / BOX_HALF["a"]
    if mapping == "b":
        return x / BOX_HALF["b"]
    return contract(x) / 2.0


def s_to_t_disp(s, t_n=T_N, t_f=T_F):
    return 1.0 / (s / t_f + (1.0 - s) / t_n)


def t_to_s_disp(t, t_n=T_N, t_f=T_F):
    return (1.0 / t - 1.0 / t_n) / (1.0 / t_f - 1.0 / t_n)


def box_exit(o, d, half):
    dd = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t = torch.maximum((-half - o) / dd, (half - o) / dd)
    return t.min(-1).values


class RayParam:
    """s <-> t for a batch of rays."""

    def __init__(self, mapping, o, d):
        self.mapping = mapping
        if mapping == "c":
            self.far = torch.full((o.shape[0],), T_F, device=o.device)
        else:
            self.far = box_exit(o, d, BOX_HALF[mapping]).clamp(min=T_N + 1e-3)

    def to_t(self, s):
        if self.mapping == "c":
            return s_to_t_disp(s)
        return T_N + s * (self.far[:, None] - T_N)

    def to_s_disp(self, s):
        """sampling coordinate -> disparity-normalised s (identity for mapping c)."""
        return s if self.mapping == "c" else t_to_s_disp(self.to_t(s))


# ----------------------------------------------------------------------------- edges / resampling
def stratified_edges(R, S, device, gen=None, train=True):
    e = torch.arange(S + 1, device=device, dtype=torch.float32)[None].expand(R, S + 1) / S
    if train:
        j = (torch.rand(R, S + 1, device=device, generator=gen) - 0.5) / S
        j[:, 0] = 0
        j[:, -1] = 0
        e = e + j
    return e


def _cdf_invert(e, p, q):
    """piecewise-linear CDF of histogram (edges e [R,K+1], masses p [R,K] summing to 1) -> quantiles at levels q [R,Q]."""
    K = p.shape[1]
    c = torch.cat([torch.zeros_like(p[:, :1]), torch.cumsum(p, -1)], -1)
    c = c / c[:, -1:].clamp(min=1e-12)
    idx = (torch.searchsorted(c.contiguous(), q.contiguous(), right=True) - 1).clamp(0, K - 1)
    c0, c1 = c.gather(1, idx), c.gather(1, idx + 1)
    e0, e1 = e.gather(1, idx), e.gather(1, idx + 1)
    fr = ((q - c0) / (c1 - c0).clamp(min=1e-12)).clamp(0, 1)
    return e0 + fr * (e1 - e0)


def anneal_gamma(step, total, b=10.0):
    """Eq. 18 exponent: b r / ((b-1) r + 1), r = n / N."""
    r = step / total
    return b * r / ((b - 1.0) * r + 1.0)


PDF_FLOOR = 1e-2  # per-bin mass added to the normalised (annealed) weights before resampling (see README, deviation 2)


def pdf_from_weights(w, gamma, floor=None):
    floor = PDF_FLOOR if floor is None else floor
    w = w.detach().clamp(min=0)
    p = w.pow(gamma) if gamma != 1.0 else w
    p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
    return p + floor


def resample_edges(e, w, S, gen=None, train=True, gamma=1.0):
    """S new intervals (S+1 edges) whose boundaries are the quantiles j/S (jittered when train) of the (annealed) histogram."""
    R = e.shape[0]
    p = pdf_from_weights(w, gamma)
    p = p / p.sum(-1, keepdim=True)
    q = stratified_edges(R, S, e.device, gen, train)
    new = _cdf_invert(e.detach(), p, q)
    new[:, 0] = e[:, 0]
    new[:, -1] = e[:, -1]
    return new


def merge_samples(e, w, n_new, gen=None, train=True, gamma=1.0):
    """NeRF-style fine stage: draw n_new points from the coarse histogram, union with the coarse edges (sorted)."""
    R = e.shape[0]
    p = pdf_from_weights(w, gamma)
    p = p / p.sum(-1, keepdim=True)
    u = torch.rand(R, n_new, device=e.device, generator=gen) if train else torch.full((R, n_new), 0.5, device=e.device)
    q = (torch.arange(n_new, device=e.device, dtype=torch.float32)[None] + u) / n_new
    pts = _cdf_invert(e.detach(), p, q)
    return torch.sort(torch.cat([e.detach(), pts], -1), -1).values


# ----------------------------------------------------------------------------- histogram maths
def weights_from_sigma(sigma, delta):
    tau = sigma * delta
    # exclusive cumulative optical depth built by shifting (NOT cumsum - tau: with tau ~ 1e9 in the last interval the
    # subtraction loses all precision in float32 and T_i can exceed 1)
    cum = torch.cumsum(tau, -1)
    trans = torch.exp(-torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], -1))
    return trans * (1.0 - torch.exp(-tau)), trans, tau


def bound_fn(e_hat, w_hat, e):
    """Eq. 12 via a summed-area (cumulative-sum) table: bound[i] = sum of w_hat_j over proposal intervals j that overlap
    (open overlap) interval i = (e_i, e_{i+1}) of the other histogram.  e_hat [R,M+1], w_hat [R,M], e [R,K+1] -> [R,K]."""
    M = w_hat.shape[1]
    C = torch.cat([torch.zeros_like(w_hat[:, :1]), torch.cumsum(w_hat, -1)], -1)
    a, b = e[:, :-1].contiguous(), e[:, 1:].contiguous()
    eh = e_hat.contiguous()
    jmin = (torch.searchsorted(eh, a, right=True) - 1).clamp(0, M)
    m = torch.searchsorted(eh, b, right=False).clamp(0, M)
    return (C.gather(1, m) - C.gather(1, jmin)).clamp(min=0)


def bound_bruteforce(e_hat, w_hat, e):
    """O(K M) reference of Eq. 12 (numpy)."""
    e_hat, w_hat, e = (np.asarray(x, dtype=np.float64) for x in (e_hat, w_hat, e))
    out = np.zeros(len(e) - 1)
    for i in range(len(e) - 1):
        for j in range(len(w_hat)):
            if e_hat[j] < e[i + 1] and e_hat[j + 1] > e[i]:
                out[i] += w_hat[j]
    return out


def prop_loss(e, w, e_hat, w_hat):
    """Eq. 13 per ray (sum over the NeRF intervals); (e, w) are stop-gradient'ed here, gradients only reach w_hat."""
    e, w = e.detach(), w.detach()
    bd = bound_fn(e_hat.detach(), w_hat, e)
    return (((w - bd).clamp(min=0)) ** 2 / (w + W_EPS)).sum(-1)


def dist_loss(s_e, w):
    """Eq. 15 per ray (density reading of Eq. 14), s_e = disparity-normalised edges [R,K+1]."""
    m = 0.5 * (s_e[:, 1:] + s_e[:, :-1])
    ds = s_e[:, 1:] - s_e[:, :-1]
    # sum_ij w_i w_j |m_i - m_j| = 2 sum_i w_i (m_i * W_{<i} - (w m)_{<i})  (m sorted ascending; exclusive cumsums, O(K))
    cw = torch.cumsum(w, -1) - w
    cwm = torch.cumsum(w * m, -1) - w * m
    pair = 2.0 * (w * (m * cw - cwm)).sum(-1)
    return pair + (w * w * ds).sum(-1) / 3.0


def dist_loss_pairwise(s_e, w):
    """Reference O(K^2) form of Eq. 15 (used by the unit tests)."""
    m = 0.5 * (s_e[:, 1:] + s_e[:, :-1])
    ds = s_e[:, 1:] - s_e[:, :-1]
    pair = (w[:, :, None] * w[:, None, :] * (m[:, :, None] - m[:, None, :]).abs()).sum((-1, -2))
    return pair + (w * w * ds).sum(-1) / 3.0


def _alloc_cells(widths, n):
    raw = widths * n
    cnt = np.maximum(1, np.floor(raw).astype(int))
    while cnt.sum() > n:
        cnt[np.argmax(cnt)] -= 1
    rem = raw - cnt
    while cnt.sum() < n:
        j = int(np.argmax(rem))
        cnt[j] += 1
        rem[j] -= 1
    return cnt


def eq14_midpoint(edges, w, n=4096, density=True, aligned=True):
    """Midpoint-rule double integral of Eq. 14 over [0,1]^2 with n cells (numpy float64, one histogram).
    density=True: height w_i / (s_{i+1}-s_i) (the reading under which Eq. 15 is exact); False: literal height w_i.
    aligned=True: the n cells are distributed over the intervals in proportion to their width (every cell lies inside one
    interval, so no cell straddles a bin edge); aligned=False: n equal cells of width 1/n (a cell takes the height of the
    interval that contains its centre).  sum_ab f_a f_b h_a h_b |u_a - u_b| is evaluated in O(n) with exclusive cumulative sums."""
    edges, w = np.asarray(edges, dtype=np.float64), np.asarray(w, dtype=np.float64)
    widths = np.diff(edges)
    if aligned:
        cnt = _alloc_cells(widths, n)
        idx = np.repeat(np.arange(len(w)), cnt)
        h = np.repeat(widths / cnt, cnt)
        start = np.repeat(edges[:-1], cnt)
        k = np.concatenate([np.arange(c) for c in cnt])
        u = start + (k + 0.5) * h
    else:
        u = (np.arange(n) + 0.5) / n
        h = np.full(n, 1.0 / n)
        idx = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, len(w) - 1)
    f = w[idx] / widths[idx] if density else w[idx]
    m = f * h
    cw = np.cumsum(m) - m
    cwu = np.cumsum(m * u) - m * u
    return float(2.0 * (m * (u * cw - cwu)).sum())


def eq15_numpy(edges, w):
    edges, w = np.asarray(edges, dtype=np.float64), np.asarray(w, dtype=np.float64)
    m = 0.5 * (edges[1:] + edges[:-1])
    return float((w[:, None] * w[None, :] * np.abs(m[:, None] - m[None, :])).sum() + (w * w * np.diff(edges)).sum() / 3.0)


# ----------------------------------------------------------------------------- model
class Model(nn.Module):
    """kind: "single" (one big field, S samples), "cf" (NeRF coarse+fine, two big fields), "prop" (shared proposal field + NeRF).
    cfg keys: mapping, kind, S (single) | S_c, S_f_new (cf) | S_p0, S_p1, S_nerf (prop)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.mapping, self.kind = cfg["mapping"], cfg["kind"]
        self.field_kind = cfg.get("field", "hash")
        self.rdot = 0.0  # IPE: pixel radius / focal (set by the caller before rendering at a given resolution)
        self.big = F.HashField(F.BIG_CFG) if self.field_kind == "hash" else F.FreqFieldE({})
        if self.kind == "cf":
            self.coarse = F.HashField(F.BIG_CFG)
        if self.kind == "prop":
            self.prop = F.ProposalField(F.PROP_CFG)
        self.prec = cfg.get("precision", "bf16")

    def mlp_parameters(self):
        ps = list(self.big.mlp_parameters())
        if self.kind == "cf":
            ps += self.coarse.mlp_parameters()
        if self.kind == "prop":
            ps += self.prop.mlp_parameters()
        return ps

    def enc_parameters(self):
        ps = list(self.big.enc.parameters()) if hasattr(self.big, "enc") else []
        if self.kind == "cf":
            ps += list(self.coarse.enc.parameters())
        if self.kind == "prop":
            ps += list(self.prop.enc.parameters())
        return ps

    def n_params(self):
        enc = sum(p.numel() for p in self.enc_parameters())
        mlp = sum(p.numel() for p in self.mlp_parameters())
        big_enc = sum(p.numel() for p in self.big.enc.parameters()) if hasattr(self.big, "enc") else 0
        big_mlp = sum(p.numel() for p in self.big.mlp_parameters())
        return dict(encoding=enc, mlp=mlp, big=big_enc + big_mlp, cheap=enc + mlp - big_enc - big_mlp)

    def n_queries(self):
        c = self.cfg
        if self.kind == "single":
            return dict(cheap=0, big=c["S"])
        if self.kind == "cf":
            return dict(cheap=0, big=c["S_c"] + c["S_c"] + c["S_f_new"])
        return dict(cheap=c["S_p0"] + c["S_p1"], big=c["S_nerf"])

    # ---- one stage: histogram -> weights (and colours)
    def _stage(self, field, e, o, d, rp, want_rgb):
        t_e = rp.to_t(e)
        delta = t_e[:, 1:] - t_e[:, :-1]
        t_mid = rp.to_t(0.5 * (e[:, 1:] + e[:, :-1]))
        u = to_u(o[:, None, :] + t_mid[..., None] * d[:, None, :], self.mapping)
        kw = {}
        if self.field_kind == "freq_ipe":
            # our own Gaussian per interval (SPEC 6): along the ray variance delta^2/12, across it (rdot t)^2/4; diagonal in world axes
            vt = (delta ** 2 / 12.0)[..., None]
            vr = ((self.rdot * t_mid) ** 2 / 4.0)[..., None]
            d2 = (d ** 2)[:, None, :]
            kw["var"] = (vt * d2 + vr * (1.0 - d2)) / (BOX_HALF["a"] ** 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.prec == "bf16"):
            if want_rgb:
                sigma, rgb = field(u, d, **kw)
            else:
                sigma, rgb = field.density(u, **kw), None
        w, trans, tau = weights_from_sigma(sigma.float(), delta)
        return dict(e=e, w=w, sigma=sigma.float(), rgb=None if rgb is None else rgb.float(), t_e=t_e, t_mid=t_mid,
                    delta=delta, trans=trans)

    def forward(self, o, d, gen=None, train=True, gamma=1.0):
        """Returns dict: final stage (key "nerf": e, w, rgb, ...), and for training the auxiliary stages
        ("coarse" for cf, "props" = [stage0, stage1] for prop)."""
        R, dev, c = o.shape[0], o.device, self.cfg
        rp = RayParam(self.mapping, o, d)
        out = dict(rp=rp)
        if self.kind == "single":
            e = stratified_edges(R, c["S"], dev, gen, train)
            out["nerf"] = self._stage(self.big, e, o, d, rp, True)
        elif self.kind == "cf":
            e0 = stratified_edges(R, c["S_c"], dev, gen, train)
            st0 = self._stage(self.coarse, e0, o, d, rp, True)
            e1 = merge_samples(e0, st0["w"], c["S_f_new"], gen, train, 1.0)
            out["coarse"] = st0
            out["nerf"] = self._stage(self.big, e1, o, d, rp, True)
        else:
            e0 = stratified_edges(R, c["S_p0"], dev, gen, train)
            st0 = self._stage(self.prop, e0, o, d, rp, False)
            e1 = resample_edges(e0, st0["w"], c["S_p1"], gen, train, gamma)
            st1 = self._stage(self.prop, e1, o, d, rp, False)
            e2 = resample_edges(e1, st1["w"], c["S_nerf"], gen, train, gamma)
            out["props"] = [st0, st1]
            out["nerf"] = self._stage(self.big, e2, o, d, rp, True)
        return out


def composite(stage, bg):
    w = stage["w"]
    acc = w.sum(-1)
    rgb = (w[..., None] * stage["rgb"]).sum(1) + (1.0 - acc)[:, None] * bg
    return rgb, acc


def charbonnier(pred, tgt, eps=CHARB_EPS):
    return torch.sqrt((pred - tgt) ** 2 + eps * eps).mean()


def compute_loss(out, target, bg, lam):
    """L = Charbonnier(final) [+ Charbonnier(coarse) for cf] + lam * L_dist [+ sum_k L_prop]."""
    rp = out["rp"]
    st = out["nerf"]
    rgb, acc = composite(st, bg)
    parts = {"recon": charbonnier(rgb, target)}
    if "coarse" in out:
        rgb_c, _ = composite(out["coarse"], bg)
        parts["recon_coarse"] = charbonnier(rgb_c, target)
    if lam > 0:
        parts["dist"] = lam * dist_loss(rp.to_s_disp(st["e"]), st["w"]).mean()
    if "props" in out:
        lp = 0.0
        for k in out["props"]:
            lp = lp + prop_loss(rp.to_s_disp(st["e"]), st["w"], rp.to_s_disp(k["e"]), k["w"]).mean()
        parts["prop"] = lp
    return sum(parts.values()), parts, rgb, acc


# ----------------------------------------------------------------------------- depth
def depth_variants(st, acc):
    """med: where T falls to 0.5 (piecewise-constant sigma, solved analytically; NaN if it never does), exp, expn."""
    w, trans, sigma, t_e = st["w"], st["trans"], st["sigma"], st["t_e"]
    tau = sigma * st["delta"]
    trans_next = trans * torch.exp(-tau)
    cross = (trans > 0.5) & (trans_next <= 0.5)
    first = cross.float().argmax(-1, keepdim=True)
    Ti, si = trans.gather(1, first)[:, 0], sigma.gather(1, first)[:, 0]
    ti = t_e[:, :-1].gather(1, first)[:, 0]
    tmed = ti + torch.log((2 * Ti).clamp(min=1.0)) / si.clamp(min=1e-12)
    med = torch.where(cross.any(-1), tmed, torch.full_like(tmed, float("nan")))
    dexp = (w * st["t_mid"]).sum(-1)
    return dict(med=med, exp=dexp, expn=dexp / acc.clamp(min=1e-6))


# ----------------------------------------------------------------------------- data
class Data:
    def __init__(self, root, split, device, indices=None, res=None):
        z = np.load(f"{root}/{split}.npz")
        import json
        with open(f"{root}/meta.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        sel = np.arange(len(z["c2w"])) if indices is None else np.asarray(indices)
        self.idx = sel
        self.imgs = torch.from_numpy(z["rgb"][sel]).to(device).float() / 255.0
        self.ids = torch.from_numpy(z["ids"][sel].astype(np.int64)).to(device)
        self.depth = torch.from_numpy(z["depth"][sel]).to(device)
        self.c2w = torch.from_numpy(z["c2w"][sel]).to(device).float()
        self.inward = z["inward"][sel]
        self.n, self.H, self.W = self.imgs.shape[:3]
        self.focal = self.meta["focal"]
        self.dev = device

    def rays(self, img, i, j):
        x = (j.float() + 0.5 - self.W / 2) / self.focal
        y = -(i.float() + 0.5 - self.H / 2) / self.focal
        dc = torch.stack([x, y, -torch.ones_like(x)], -1)
        M = self.c2w[img]
        d = Fn.normalize((M[:, :3, :3] @ dc[..., None])[..., 0], dim=-1)
        return M[:, :3, 3], d

    def sample(self, B, gen):
        flat = torch.randint(0, self.n * self.H * self.W, (B,), device=self.dev, generator=gen)
        img, pix = flat // (self.H * self.W), flat % (self.H * self.W)
        i, j = pix // self.W, pix % self.W
        o, d = self.rays(img, i, j)
        return o, d, self.imgs[img, i, j]

    def view_rays(self, k):
        ii, jj = torch.meshgrid(torch.arange(self.H, device=self.dev), torch.arange(self.W, device=self.dev), indexing="ij")
        ii, jj = ii.reshape(-1), jj.reshape(-1)
        return self.rays(torch.full_like(ii, k), ii, jj)


# ----------------------------------------------------------------------------- evaluation
def psnr_of(mse):
    return float(-10 * math.log10(max(mse, 1e-20)))


@torch.no_grad()
def render_view(model, data, k, chunk=16384, bg=0.5):
    """Full image k with the eval path (no jitter, gamma = 1).  Returns rgb [HW,3], depth dict [HW], far [HW]."""
    o, d = data.view_rays(k)
    rgbs, deps, fars = [], {"med": [], "exp": [], "expn": []}, []
    for s in range(0, o.shape[0], chunk):
        out = model(o[s:s + chunk], d[s:s + chunk], train=False)
        rgb, acc = composite(out["nerf"], bg)
        dv = depth_variants(out["nerf"], acc)
        rgbs.append(rgb.clamp(0, 1))
        fars.append(out["rp"].far)
        for key in deps:
            deps[key].append(dv[key])
    return torch.cat(rgbs), {key: torch.cat(v) for key, v in deps.items()}, torch.cat(fars)


@torch.no_grad()
def evaluate(model, data, chunk=16384, keep_images=()):
    """SPEC 1.2/1.4 metrics over all views of `data`: per-image masked PSNR (fg = ids 1..5; images with < 50 pixels in a mask
    are skipped for that mask), relative depth error of the `med` depth (NaN -> far end of the ray) pooled over pixels."""
    model.eval()
    ps = {"all": [], "fg": [], "bg": []}
    rel_fg, rel_all, abs_fg, imgs = [], [], [], {}
    for k in range(data.n):
        rgb, dep, far = render_view(model, data, k, chunk)
        gt = data.imgs[k].reshape(-1, 3)
        fg = (data.ids[k].reshape(-1) >= 1) & (data.ids[k].reshape(-1) <= 5)
        se = ((rgb - gt) ** 2).mean(-1)
        ps["all"].append(psnr_of(se.mean().item()))
        if fg.sum() >= 50:
            ps["fg"].append(psnr_of(se[fg].mean().item()))
        if (~fg).sum() >= 50:
            ps["bg"].append(psnr_of(se[~fg].mean().item()))
        t_gt = data.depth[k].reshape(-1)
        valid = torch.isfinite(t_gt)
        pred = torch.where(torch.isnan(dep["med"]), far, dep["med"])
        rel = (pred - t_gt).abs() / t_gt
        rel_all.append(rel[valid].cpu())
        rel_fg.append(rel[valid & fg].cpu())
        abs_fg.append((pred - t_gt).abs()[valid & fg].cpu())
        if k in keep_images:
            imgs[k] = dict(rgb=rgb.view(data.H, data.W, 3).cpu().numpy(), med=pred.view(data.H, data.W).cpu().numpy())
    rel_fg, rel_all, abs_fg = torch.cat(rel_fg), torch.cat(rel_all), torch.cat(abs_fg)
    res = dict(psnr_all=float(np.mean(ps["all"])), psnr_fg=float(np.mean(ps["fg"])) if ps["fg"] else float("nan"),
               psnr_bg=float(np.mean(ps["bg"])), n_images_fg=len(ps["fg"]), n_images_bg=len(ps["bg"]),
               fg_depth_rel_med=float(rel_fg.median()) if len(rel_fg) else float("nan"),
               fg_depth_rel_mean=float(rel_fg.mean()) if len(rel_fg) else float("nan"),
               fg_depth_abs_med=float(abs_fg.median()) if len(abs_fg) else float("nan"),
               all_depth_rel_med=float(rel_all.median()) if len(rel_all) else float("nan"))
    model.train()
    return (res, imgs) if keep_images else res


# ----------------------------------------------------------------------------- probes (SPEC 1.5, A capacity)
@torch.no_grad()
def probe_weights(model, o, d, n=256):
    """NeRF field only, n equal samples in the sampling space (t for a/b, s for c).  Returns w, t_mid, t_e, s_disp_e."""
    rp = RayParam(model.mapping, o, d)
    e = stratified_edges(o.shape[0], n, o.device, None, False)
    st = model._stage(model.big, e, o, d, rp, False)
    return st["w"], st["t_mid"], st["t_e"], rp.to_s_disp(e)


def floater_X(t_star):
    return torch.clamp(0.05 * t_star, min=0.03)


def floater_stats(w, tm, t_star):
    """SPEC 1.5 per-ray masses.  w, tm [R,n] probe weights / interval midpoints, t_star [R] GT distance (NaN = no surface).
    front = sum w [tm < t* - X], behind = sum w [tm > t* + X], near = sum w [|tm - t*| <= X], X = max(0.03, 0.05 t*)."""
    ts = torch.where(torch.isfinite(t_star), t_star, torch.zeros_like(t_star))
    X = floater_X(ts)[:, None]
    front = (w * (tm < ts[:, None] - X)).sum(-1)
    behind = (w * (tm > ts[:, None] + X)).sum(-1)
    near = (w * ((tm - ts[:, None]).abs() <= X)).sum(-1)
    return front, behind, near


@torch.no_grad()
def floater_probe(model, data, stride=1, chunk=4096, n=256):
    """SPEC 1.5.  Rays = every `stride`-th pixel (rows and columns) of every image of `data`.  Per ray: F (front mass),
    mass_behind, mass_near, dist15, s_std; sky rays: mass at t_mid < 100."""
    model.eval()
    Fr, Mb, Mn, D15, SS, SKY = [], [], [], [], [], []
    ii, jj = torch.meshgrid(torch.arange(0, data.H, stride, device=data.dev), torch.arange(0, data.W, stride, device=data.dev),
                            indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    for k in range(data.n):
        o, d = data.rays(torch.full_like(ii, k), ii, jj)
        tg = data.depth[k][ii, jj]
        for s in range(0, o.shape[0], chunk):
            w, tm, te, se = probe_weights(model, o[s:s + chunk], d[s:s + chunk], n)
            t_star = tg[s:s + chunk]
            has = torch.isfinite(t_star)
            front, behind, near = floater_stats(w, tm, t_star)
            Fr.append(front[has]); Mb.append(behind[has]); Mn.append(near[has])
            sky = ~has
            SKY.append((w * (tm < 100.0)).sum(-1)[sky])
            if has.any():
                wh, seh = w[has], se[has]
                D15.append(dist_loss(seh, wh))
                sm = 0.5 * (seh[:, 1:] + seh[:, :-1])
                sw = wh.sum(-1, keepdim=True)
                ok = sw[:, 0] > 1e-6
                p = wh / sw.clamp(min=1e-12)
                mu = (p * sm).sum(-1, keepdim=True)
                SS.append(torch.sqrt((p * (sm - mu) ** 2).sum(-1))[ok])
    cat = lambda L: torch.cat(L) if L else torch.zeros(0, device=data.dev)
    Fr, Mb, Mn, D15, SS, SKY = (cat(x).float() for x in (Fr, Mb, Mn, D15, SS, SKY))
    model.train()
    return dict(floater_front_mean=float(Fr.mean()), floater_front_p90=float(torch.quantile(Fr[:16_000_000], 0.9)),
                mass_behind=float(Mb.mean()), mass_near=float(Mn.mean()),
                sky_mass_near=float(SKY.mean()) if len(SKY) else float("nan"),
                dist15_mean=float(D15.mean()), s_std_mean=float(SS.mean()), n_rays_surface=int(len(Fr)),
                n_rays_sky=int(len(SKY)), probe_stride=stride)


@torch.no_grad()
def capacity_probe(model, data, n_rays=1 << 16, n=256, seed=0, chunk=2048):
    """SPEC 2 'grid capacity use'.  2^16 random test rays x 256 probe samples; weight-bearing sample: w >= 1e-3; region by the
    sample's distance to the origin r_x (near <= 1 < mid <= 10 < far).  For each region: weight_share (sum of w in the region
    over the total), cells_finest (unique corner coordinates (ix,iy,iz) of the finest level touched by the 8 corners of the
    region's weight-bearing samples), cells_per_unit_vol (= cells_finest / volume_u, volume_u = number of 128^3 voxels of u-space
    containing any probe sample of the region (not only weight-bearing) x voxel volume (2/128)^3).  table_slots_touched_frac =
    unique table rows (all levels, weight-bearing samples) / (L*T)."""
    model.eval()
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    tot = data.n * data.H * data.W
    flat = torch.randperm(tot, generator=g)[:n_rays].to(data.dev)
    img, pix = flat // (data.H * data.W), flat % (data.H * data.W)
    I, J = pix // data.W, pix % data.W
    o_all, d_all = data.rays(img, I, J)
    enc = model.big.enc
    Nf = int(enc.Ni_t[-1])
    names = ["near", "mid", "far"]
    wsum = torch.zeros(3, device=data.dev, dtype=torch.float64)
    cells = [set() for _ in range(3)]
    cell_keys = [[] for _ in range(3)]
    vox = [torch.zeros(128 ** 3, dtype=torch.bool, device=data.dev) for _ in range(3)]
    touched = torch.zeros(enc.table.shape[0], dtype=torch.bool, device=data.dev)
    for s in range(0, n_rays, chunk):
        o, d = o_all[s:s + chunk], d_all[s:s + chunk]
        w, tm, _, _ = probe_weights(model, o, d, n)
        x = o[:, None, :] + tm[..., None] * d[:, None, :]
        r = x.norm(dim=-1)
        reg = torch.where(r <= 1, 0, torch.where(r <= 10, 1, 2))
        u = to_u(x, model.mapping).reshape(-1, 3)
        reg, wf = reg.reshape(-1), w.reshape(-1)
        bear = wf >= 1e-3
        for ri in range(3):
            m = reg == ri
            wsum[ri] += wf[m].sum().double()
            vi = torch.floor((u[m].clamp(-1, 1 - 1e-6) + 1) * 64).long()
            vox[ri][(vi[:, 0] * 128 + vi[:, 1]) * 128 + vi[:, 2]] = True
            mb = m & bear
            if mb.any():
                c0 = F.corner_coords_finest(model.big, u[mb])
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            cc = c0 + torch.tensor([dx, dy, dz], device=c0.device)
                            cell_keys[ri].append(torch.unique((cc[:, 0] * (Nf + 2) + cc[:, 1]) * (Nf + 2) + cc[:, 2]))
        bu = u[bear]
        if len(bu):
            rows, _ = enc.corner_rows(((bu + 1) * 0.5).clamp(0.0, 1.0 - 1e-6))
            touched[rows.reshape(-1).long()] = True
    out = []
    tot_w = float(wsum.sum())
    vol1 = (2.0 / 128) ** 3
    for ri, nm in enumerate(names):
        keys = torch.unique(torch.cat(cell_keys[ri])) if cell_keys[ri] else torch.zeros(0, dtype=torch.long)
        vol = int(vox[ri].sum()) * vol1
        out.append(dict(region=nm, weight_share=float(wsum[ri]) / max(tot_w, 1e-12), cells_finest=int(len(keys)),
                        cells_per_unit_vol=float(len(keys)) / vol if vol > 0 else float("nan"), table_slots_touched_frac=""))
    out.append(dict(region="all", weight_share=1.0, cells_finest="", cells_per_unit_vol="",
                    table_slots_touched_frac=float(touched.sum()) / (enc.L * enc.T)))
    model.train()
    return out


# ----------------------------------------------------------------------------- violation (B)
@torch.no_grad()
def violation_stats(model, o, d):
    """viol_mass_k and viol_frac_k of the proposal stages vs the NeRF histogram (eval path), on the given rays."""
    model.eval()
    out = model(o, d, train=False)
    rp, st = out["rp"], out["nerf"]
    e, w = rp.to_s_disp(st["e"]), st["w"]
    res = []
    for k, pk in enumerate(out["props"]):
        bd = bound_fn(rp.to_s_disp(pk["e"]), pk["w"], e)
        over = (w - bd).clamp(min=0).sum()
        tot = w.sum()
        m = w >= 1e-3
        res.append(dict(stage_k=k, viol_mass=float(over / tot) if float(tot) > 0 else None,
                        viol_frac=float(((w > bd + 1e-4) & m).sum() / m.sum().clamp(min=1))))
    model.train()
    return res


@torch.no_grad()
def histograms_for_ray(model, o, d):
    """Eval-path histograms of one ray: dict which -> (s_disp edges, w) for nerf, prop0, prop1."""
    model.eval()
    out = model(o[None], d[None], train=False)
    rp = out["rp"]
    res = {"nerf": (rp.to_s_disp(out["nerf"]["e"])[0].cpu().numpy(), out["nerf"]["w"][0].cpu().numpy())}
    for k, pk in enumerate(out.get("props", [])):
        res[f"prop{k}"] = (rp.to_s_disp(pk["e"])[0].cpu().numpy(), pk["w"][0].cpu().numpy())
    model.train()
    return res
