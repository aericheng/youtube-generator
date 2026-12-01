"""Our own pure-PyTorch re-implementation of the pieces of Instant-NGP (Mueller et al. 2022)
needed for the 2-D image experiments.  Written from the paper's equations only
(Eq. 1 frequency encoding, Eq. 3 growth factor, Eq. 4 spatial hash, Sec. 3 d-linear
interpolation, Sec. 4 training setup).  No code from instant-ngp / tiny-cuda-nn / torch-ngp.
"""
import hashlib
import json
import math
import os
import platform
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image

PI1 = 1
PI2 = 2654435761  # > 2^31, so it does not fit int32; we use int64 and mask to 32 bits
MASK32 = 0xFFFFFFFF

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- resolutions
def level_resolutions(n_min, n_max, L):
    """N_l = floor(N_min * b^l), b from Eq. 3.  Returns (b, raw floats, naive floors, used ints).

    The naive floor can lose 1 at l = L-1 (e.g. 16 * b^15 = 511.99999... -> 511).  We snap a
    value to the nearest integer when it is within 1e-6 of it, so the last level is exactly
    N_max.  Both the naive and the corrected values are reported in meta.json.
    """
    b = math.exp((math.log(n_max) - math.log(n_min)) / (L - 1))
    raw = [n_min * b ** l for l in range(L)]
    naive = [math.floor(v) for v in raw]
    used = []
    for v in raw:
        r = round(v)
        used.append(int(r) if abs(v - r) < 1e-6 else int(math.floor(v)))
    return b, raw, naive, used


# ----------------------------------------------------------------------------- hashing
def spatial_hash(ix, iy, T):
    """Eq. 4 for d = 2:  (x*pi1 XOR y*pi2) mod T  with uint32 overflow semantics.

    ix, iy: int64 tensors (non-negative).  The products are exact in int64 (y <= 2^20,
    pi2 < 2^32), the XOR is done on the exact values, then masked to the low 32 bits
    (= what a uint32 implementation keeps after overflow), then mod T.
    """
    h = (ix * PI1) ^ (iy * PI2)
    if T & (T - 1) == 0 and T <= 2 ** 32:
        # power of two: (h mod 2^32) mod T == h & (T-1); identical result, one kernel less
        return h & (T - 1)
    h = h & MASK32
    return torch.remainder(h, T)


def linear_hash(ix, iy, N, T):
    """Control hash without XOR / prime:  (x + y*(N+1)) mod T."""
    return torch.remainder(ix + iy * (N + 1), T)


def spatial_hash_py(x, y, T):
    """Reference: plain Python ints emulating uint32 arithmetic."""
    a = (x * PI1) & MASK32
    b = (y * PI2) & MASK32
    return ((a ^ b) & MASK32) % T


# ----------------------------------------------------------------------------- encodings
class GridEncoding(nn.Module):
    """Multiresolution (optionally hashed) grid encoding, 2-D, bilinear, levels concatenated.

    Ns:        list of per-level resolutions N_l (vertices 0..N_l per axis)
    F:         features per entry
    log2T:     hash table size per level (None => every level dense 1:1)
    A level is dense (1:1 index ix + iy*(N+1)) when (N+1)^2 <= T, otherwise hashed with Eq. 4.
    """

    def __init__(self, Ns, F, log2T=None, init_scale=1e-4, hash_fn="xor"):
        super().__init__()
        self.Ns = list(Ns)
        self.L = len(Ns)
        self.F = F
        self.log2T = log2T
        self.hash_fn = hash_fn
        T = None if log2T is None else 2 ** log2T
        self.T = T
        sizes, dense, offsets = [], [], []
        off = 0
        for N in Ns:
            nv = (N + 1) ** 2
            d = (T is None) or (nv <= T)
            s = nv if d else T
            sizes.append(s)
            dense.append(d)
            offsets.append(off)
            off += s
        self.sizes, self.dense, self.offsets = sizes, dense, offsets
        self.n_rows = off
        self.table = nn.Parameter(torch.empty(off, F).uniform_(-init_scale, init_scale))
        self.register_buffer("N_t", torch.tensor(Ns, dtype=torch.float32), persistent=False)
        self.register_buffer("Ni_t", torch.tensor(Ns, dtype=torch.int64), persistent=False)
        self.register_buffer("dense_t", torch.tensor(dense), persistent=False)
        self.register_buffer("off_t", torch.tensor(offsets, dtype=torch.int64), persistent=False)
        self.register_buffer("dx", torch.tensor([0, 1, 0, 1], dtype=torch.int64), persistent=False)
        self.register_buffer("dy", torch.tensor([0, 0, 1, 1], dtype=torch.int64), persistent=False)
        self.out_dim = self.L * F
        self.level_mask = None  # optional float tensor [L] used by the "first k levels" demo

    @property
    def num_dense_levels(self):
        return int(sum(self.dense))

    def corners(self, x):
        """x [B,2] in [0,1] -> (ix0, iy0 int64 [B,L], wx, wy float [B,L])."""
        p = x[:, None, :] * self.N_t[None, :, None]  # [B,L,2]
        p0 = torch.floor(p)
        w = p - p0
        i0 = p0.long()
        return i0[..., 0], i0[..., 1], w[..., 0], w[..., 1]

    def forward(self, x, return_aux=False):
        ix, iy, wx, wy = self.corners(x)
        # 4 corners in order (0,0) (1,0) (0,1) (1,1); built by broadcasting (no stack copies)
        dx, dy = self.dx, self.dy  # int64 [4]
        cx = ix[..., None] + dx  # [B,L,4]
        cy = iy[..., None] + dy
        slot = self._slot4(cx, cy)
        rows = (slot + self.off_t[None, :, None]).to(torch.int32)  # int32 -> cheaper sort in backward
        # bilinear weights: w for the "+1" corner, 1-w for the "+0" corner
        fx, fy = self.dx.to(wx.dtype), self.dy.to(wy.dtype)
        wts = ((1 - wx)[..., None] + (2 * wx - 1)[..., None] * fx) * \
              ((1 - wy)[..., None] + (2 * wy - 1)[..., None] * fy)  # [B,L,4]
        f = Fn.embedding(rows.reshape(-1), self.table).view(*rows.shape, self.F)  # [B,L,4,F]
        feat = (f * wts[..., None]).sum(2)  # [B,L,F]
        if self.level_mask is not None:
            feat = feat * self.level_mask[None, :, None]
        out = feat.reshape(x.shape[0], -1)
        if return_aux:
            return out, dict(feat=feat, cx=cx, cy=cy, slot=slot, wts=wts)
        return out

    def _slot4(self, cx, cy):
        Ni = self.Ni_t[None, :, None]
        dense_idx = cx + cy * (Ni + 1)
        if self.T is None:
            return dense_idx
        if self.hash_fn == "xor":
            h = spatial_hash(cx, cy, self.T)
        else:
            h = linear_hash(cx, cy, Ni, self.T)
        return torch.where(self.dense_t[None, :, None], dense_idx, h)


class FrequencyEncoding(nn.Module):
    """Eq. 1, applied per dimension, NeRF convention: x mapped to [-1,1], sin/cos(2^k * pi * x)."""

    def __init__(self, n_freq=10):
        super().__init__()
        self.n_freq = n_freq
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.out_dim = 2 * 2 * n_freq

    def forward(self, x):
        u = x * 2 - 1
        a = u[..., None] * self.freqs  # [B,2,K]
        return torch.cat([torch.sin(a), torch.cos(a)], -1).reshape(x.shape[0], -1)


class IdentityEncoding(nn.Module):
    """No encoding: the MLP sees (x, y), mapped to [-1, 1]."""

    out_dim = 2

    def forward(self, x):
        return x * 2 - 1


class MLP(nn.Module):
    def __init__(self, d_in, depth, width, d_out=3):
        super().__init__()
        layers = []
        d = d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(inplace=True)]
            d = width
        layers.append(nn.Linear(d, d_out))  # linear output layer
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):  # Glorot / Xavier init (paper Sec. 4)
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, y):
        return self.net(y)


class ImageModel(nn.Module):
    def __init__(self, enc, depth, width):
        super().__init__()
        self.enc = enc
        self.mlp = MLP(enc.out_dim, depth, width)

    def forward(self, x, return_aux=False):
        if return_aux:
            y, aux = self.enc(x, return_aux=True)
            aux["enc_out"] = y
            return torch.sigmoid(self.mlp(y)), aux
        return torch.sigmoid(self.mlp(self.enc(x)))  # output activation: sigmoid (our choice)


def count_params(model):
    mlp = sum(p.numel() for p in model.mlp.parameters())
    enc = sum(p.numel() for p in model.enc.parameters())
    return mlp, enc


# ----------------------------------------------------------------------------- configs
def build_model(cfg, Ns):
    kind = cfg["kind"]
    if kind == "none":
        enc = IdentityEncoding()
    elif kind == "freq":
        enc = FrequencyEncoding(cfg.get("n_freq", 10))
    elif kind == "dense_single":
        enc = GridEncoding([Ns[-1]], cfg["F"], log2T=None)
    elif kind == "dense_multi":
        enc = GridEncoding(Ns, cfg.get("F", 2), log2T=None)
    elif kind == "hash":
        enc = GridEncoding(Ns, cfg.get("F", 2), log2T=cfg["log2T"], hash_fn=cfg.get("hash_fn", "xor"))
    else:
        raise ValueError(kind)
    return ImageModel(enc, cfg["depth"], cfg["width"])


# ----------------------------------------------------------------------------- image utils
def load_image(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    return arr


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def pixel_coords(H, W, device):
    """Pixel centres in [0,1]^2, (x = column, y = row), flattened row-major."""
    ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)


def to_uint8(arr):
    return (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_png(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(to_uint8(arr)).save(path)


def psnr(mse):
    return float(-10.0 * math.log10(max(mse, 1e-20)))


@torch.no_grad()
def predict_full(model, coords, H, W, chunk=2 ** 18):
    out = torch.empty(coords.shape[0], 3, device=coords.device)
    for i in range(0, coords.shape[0], chunk):
        out[i:i + chunk] = model(coords[i:i + chunk])
    return out.view(H, W, 3)


def env_info():
    return dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        python=platform.python_version(),
        numpy=np.__version__,
        os=platform.platform(),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
    )


def set_determinism():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False  # full fp32 matmuls
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ----------------------------------------------------------------------------- training
TRAIN_DEFAULTS = dict(
    betas=(0.9, 0.99), eps=1e-15, mlp_weight_decay=1e-6, init_scale=1e-4,
)


def make_optimizer(model, lr):
    decay, no_decay = [], []
    for n, p in model.mlp.named_parameters():
        (decay if n.endswith("weight") else no_decay).append(p)
    groups = [
        dict(params=decay, weight_decay=TRAIN_DEFAULTS["mlp_weight_decay"]),
        dict(params=no_decay, weight_decay=0.0),
    ]
    enc_p = list(model.enc.parameters())
    if enc_p:
        groups.append(dict(params=enc_p, weight_decay=0.0))
    return torch.optim.Adam(groups, lr=lr, betas=TRAIN_DEFAULTS["betas"], eps=TRAIN_DEFAULTS["eps"])


def run_key(cfg, train):
    blob = json.dumps(dict(cfg=cfg, train=train), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def train_run(cfg, train, img_np, Ns, cache_dir, image_steps=(), eval_every=100,
              save_model=False, weight_fn=None, grad_probe=None, force=False, log=print):
    """Train one model.  Results cached in cache_dir/<key>/ (result.json, curve.csv,
    images step{N}.png, optional model.pt).  Returns the result dict.

    train: dict(seed, steps, batch_log2, lr, image_sha, tag)
    weight_fn(coords)->[B] per-sample loss weight (C3).
    grad_probe: object with .on_step(step, model, aux, loss) for C3 gradient bookkeeping.
    """
    key = run_key(cfg, train)
    d = os.path.join(cache_dir, key)
    res_path = os.path.join(d, "result.json")
    if (not force) and os.path.exists(res_path) and grad_probe is None:
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
        need_model = save_model and not os.path.exists(os.path.join(d, "model.pt"))
        need_imgs = any(not os.path.exists(os.path.join(d, f"step{s}.png")) for s in image_steps)
        if not need_model and not need_imgs:
            log(f"  [cache] {cfg['name']} seed={train['seed']} -> {res['final_psnr_db']:.3f} dB")
            return res
    os.makedirs(d, exist_ok=True)
    dev = torch.device("cuda")
    seed = train["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg, Ns).to(dev)
    opt = make_optimizer(model, train["lr"])
    H, W, _ = img_np.shape
    target = torch.from_numpy(img_np).to(dev).view(-1, 3)
    coords = pixel_coords(H, W, dev)
    B = 2 ** train["batch_log2"]
    steps = train["steps"]
    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + seed)
    image_steps = sorted(set(int(s) for s in image_steps))
    curve = []
    wall = 0.0

    def evaluate(step):
        model.eval()
        pred = predict_full(model, coords, H, W)
        mse = torch.mean((pred.view(-1, 3) - target) ** 2).item()
        model.train()
        return pred, mse

    def snapshot(step):
        pred, mse = evaluate(step)
        if step in image_steps:
            save_png(pred.cpu().numpy(), os.path.join(d, f"step{step}.png"))
        if step % eval_every == 0 or step == steps:
            p = psnr(mse)
            if not math.isfinite(p):
                raise RuntimeError("non-finite PSNR")
            curve.append((step, wall, p))
        return pred

    snapshot(0)
    torch.cuda.synchronize()
    t_last = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, H * W, (B,), device=dev, generator=gen)
        x = coords[idx]
        y = target[idx]
        if grad_probe is not None:
            pred, aux = model(x, return_aux=True)
        else:
            pred = model(x)
        se = ((pred - y) ** 2).mean(-1)
        if weight_fn is not None:
            loss = (se * weight_fn(x)).mean()
        else:
            loss = se.mean()
        opt.zero_grad(set_to_none=True)
        if grad_probe is not None and grad_probe.active(step):
            aux["feat"].retain_grad()
        loss.backward()
        if grad_probe is not None and grad_probe.active(step):
            grad_probe.on_step(step, aux)
        opt.step()
        if step % eval_every == 0 or step in image_steps or step == steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            wall += now - t_last
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            snapshot(step)
            torch.cuda.synchronize()
            t_last = time.perf_counter()
    final_pred = evaluate(steps)[0]
    mlp_p, enc_p = count_params(model)
    res = dict(
        key=key, name=cfg["name"], cfg=cfg, train=train,
        final_psnr_db=curve[-1][2], steps=steps, wall_s=wall,
        ms_per_step=1000.0 * wall / steps, mlp_params=mlp_p, enc_params=enc_p,
        num_dense_levels=getattr(model.enc, "num_dense_levels", None),
        curve=curve,
    )
    save_png(final_pred.cpu().numpy(), os.path.join(d, "final.png"))
    if save_model:
        torch.save(model.state_dict(), os.path.join(d, "model.pt"))
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log(f"  [run] {cfg['name']} seed={seed} lr={train['lr']} -> {res['final_psnr_db']:.3f} dB, "
        f"{res['ms_per_step']:.2f} ms/step")
    return res


def load_cached_model(cfg, train, Ns, cache_dir):
    key = run_key(cfg, train)
    model = build_model(cfg, Ns).cuda()
    model.load_state_dict(torch.load(os.path.join(cache_dir, key, "model.pt"), map_location="cuda"))
    return model, key
