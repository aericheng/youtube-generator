"""Formal experiments A-F and hero for s4/ep02 (see SPEC.md).  Called by run_all.py.

Every training run goes through nerf.train_run (cached by its full spec, which for these runs includes the
sha256 of nerf.py and scene.py).  Runs live in <out>/<exp>/runs/<name>/; the experiment folders hold the
CSV / JSON / PNG outputs listed in SPEC.md.  All numbers in the CSVs are written by this file.
"""
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attrib  # noqa: E402
import nerf  # noqa: E402
import scene  # noqa: E402

SEEDS = (0, 1, 2)
HASH = dict(nerf.HASH_DEFAULT)
FREQ = dict(nerf.FREQ_DEFAULT)
TR_HASH = dict(nerf.TRAIN_DEFAULT, precision="bf16", eval_extras=True, final_eval_s512=True, cache_code_key=True)
TR_FREQ = dict(TR_HASH, lr=5e-4, optimizer="adam", betas=(0.9, 0.999), eps=1e-8)
A_METHODS = {
    "hash_T19": (HASH, TR_HASH, 10000),
    "hash_T15": (dict(HASH, log2T=15), TR_HASH, 10000),
    "freq_8x256": (FREQ, TR_FREQ, 20000),
}
SNAP_STEPS = (0, 10, 30, 100, 300, 1000, 3000, 10000)
B_VIEWS = (3, 5, 8, 12, 16, 25, 50, 100)
SLICE_Z = -0.10  # between the sphere centre (z = -0.08) and the box centre (z = -0.12); cuts both
CLS = attrib.CLASSES


# ----------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, out, smoke=False, fresh=False, force_runs=(), log_path=None):
        self.out = os.path.abspath(out)
        self.smoke = smoke
        self.fresh = fresh
        self.force_runs = set(force_runs)
        self.data = os.path.join(self.out, "data")
        self.data800 = os.path.join(self.out, "data800")
        self.seeds = (0, 1) if smoke else SEEDS
        os.makedirs(self.out, exist_ok=True)
        self.logf = open(log_path or os.path.join(self.out, "run_log.txt"), "a", encoding="utf-8")
        self.dev = torch.device("cuda")

    def log(self, s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def S(self, n):
        """Step count / step number; divided by 100 in smoke mode."""
        return n if not self.smoke else max(1, n // 100) if n > 0 else 0

    def tr(self, base, **kw):
        t = dict(base, **kw)
        if self.smoke:
            t["test_views"] = self.test_views()
            if "steps" in t:
                t["warmup_steps"] = min(t["warmup_steps"], max(1, t["steps"] // 4))
        return t

    def test_views(self):
        """Test views evaluated (all 25; smoke mode: only the 2 fixed views)."""
        return self.fixed_views()[:2] if self.smoke else None

    def k(self, v):
        """Position of test view v inside the evaluated set (file names test{k:03d}.* of nerf.evaluate)."""
        tv = self.test_views()
        return v if tv is None else tv.index(v)

    def run(self, exp, name, cfg, tr, eval_steps, contact=(), ckpt_steps=(), hook=None, data=None, force=False):
        return nerf.train_run(name, cfg, tr, data or self.data, None, sorted(set(eval_steps)), list(contact), self.log,
                              force=force or self.fresh or name in self.force_runs,
                              run_dir=os.path.join(self.out, exp, "runs", name), ckpt_steps=ckpt_steps, hook=hook)

    def run_dir(self, exp, name):
        return os.path.join(self.out, exp, "runs", name)

    _fv = None

    def fixed_views(self):
        if self._fv is None:
            self._fv = fixed_views(self.data)
        return self._fv


def wcsv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])


def fmt(v):
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return "" if not math.isfinite(v) else repr(round(v, 8))
    if isinstance(v, np.integer):
        return int(v)
    return v


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def rjson(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_png(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(a).save(path)


def turbo():
    import matplotlib
    return matplotlib.colormaps["turbo"]


def depth_rgb(depth, acc, lo, hi):
    """Depth in [lo, hi] -> turbo colour, blended onto white with weight acc (GT: acc = coverage alpha).
    Same mapping as the prototype's report.depth_to_rgb.  Returns uint8 [H,W,3]."""
    v = np.clip((np.nan_to_num(depth, nan=hi, posinf=hi) - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = turbo()(v)[..., :3]
    a = np.clip(np.nan_to_num(acc), 0, 1)[..., None]
    return ((rgb * a + (1 - a)) * 255 + 0.5).astype(np.uint8)


def gray(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def run_meta(res):
    return dict(name=res["name"], cfg=res["spec"]["cfg"], train=res["spec"]["train"],
                eval_steps=res["spec"]["eval_steps"], data=res["spec"]["data"],
                ckpt_steps=res["spec"].get("ckpt_steps"), code_sha256=res.get("code_sha256"),
                finished=res.get("finished"), levels_N_l=res.get("levels"), dense_levels=res.get("dense_levels"),
                params=res["params"], ms_per_step=res["ms_per_step"], ms_per_step_definition=res["ms_per_step_definition"],
                wall_s_total=res["wall_s_total"], peak_mem_train_gib=res["peak_mem_train_gib"],
                n_train_views=res["n_train_views"], train_view_indices=res["train_view_indices"],
                env=res["env"])


def exp_meta(extra=None):
    env = nerf.env_info()
    m = dict(gpu=env["gpu"], torch=env["torch"], written=time.strftime("%Y-%m-%d %H:%M:%S"), env=env,
             code_sha256_now=nerf.code_hashes(),
             depth_definitions=DEPTH_DEFS, psnr_definition="per test view PSNR (MAX = 1, prediction clipped to [0,1], "
             "composited on white), then the mean over the views")
    m.update(extra or {})
    return m


DEPTH_DEFS = dict(
    exp="E[t] = sum_i w_i (t_i + delta_i/2): expected depth with the centre of each quadrature interval "
        "[t_i, t_i + delta_i]; columns depth_* / exp_*",
    med="t where the transmittance T(t) falls to 0.5, sigma piecewise constant on each interval: "
        "t_i + ln(2 T_i) / sigma_i in the first interval with T_i > 0.5 >= T_{i+1}; pixels where T never "
        "reaches 0.5 are left out (fraction in med_valid_frac); columns med_*",
    exp_start="prototype definition sum_i w_i t_i (interval start), kept for comparison; columns exp_start_*",
    expn="exp / acc (acc = sum_i w_i): removes the pull towards the camera by the white remainder when acc < 1 "
         "(experiment D: expn_signed_med; acc_med = median of acc over GT-surface pixels)",
    cov1="_cov1 = mean |error| only over GT-surface pixels with GT alpha = 1 (excludes partly covered "
         "silhouette pixels)",
    errors="prediction - GT on pixels where the GT depth is finite; signed median < 0 = prediction nearer")


# ----------------------------------------------------------------------------- data, views, cameras
def ensure_data(ctx):
    py = sys.executable
    for root, res in ((ctx.data, 400), (ctx.data800, 800)):
        if not os.path.exists(os.path.join(root, "transforms.json")):
            ctx.log(f"[data] rendering {root} at {res}x{res}")
            subprocess.run([py, os.path.join(HERE, "scene.py"), "--out", root, "--res", str(res)], check=True)
        if not os.path.exists(os.path.join(root, "check.json")):
            subprocess.run([py, os.path.join(HERE, "check_data.py"), "--data", root], check=True)
        ck = rjson(os.path.join(root, "check.json"))
        ctx.log(f"[data] {root}: check passed = {ck.get('passed')}")
        assert ck.get("passed"), f"data check failed for {root}"


def train_dirs(data_root):
    meta = rjson(os.path.join(data_root, "transforms.json"))
    pos = np.array([np.array(fr["c2w"])[:3, 3] for fr in meta["frames"]["train"]])
    return pos / np.linalg.norm(pos, axis=1, keepdims=True), meta


def fps_order(dirs, k, start=0):
    """Greedy farthest-point order on camera directions (same rule as scene.farthest_point_subset)."""
    chosen = [start]
    dmin = np.arccos(np.clip(dirs @ dirs[start], -1, 1))
    while len(chosen) < k:
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.arccos(np.clip(dirs @ dirs[j], -1, 1)))
    return chosen


def fixed_views(data_root):
    """The 2 fixed test views used for C1, A/B recon: the view where the box, the sphere and the thinnest
    pillar are all best visible (max of the min pixel count of the three), then the best view at least
    90 deg of azimuth away from it."""
    meta = rjson(os.path.join(data_root, "transforms.json"))
    fr = meta["frames"]["test"]
    score = []
    for f in fr:
        ids = np.asarray(Image.open(os.path.join(data_root, f["ids"])))
        score.append(min(int((ids == 2).sum()), int((ids == 3).sum()), 20 * int((ids == 6).sum())))
    order = sorted(range(len(fr)), key=lambda k: -score[k])
    v1 = order[0]
    for k in order[1:]:
        daz = abs((fr[k]["azimuth_deg"] - fr[v1]["azimuth_deg"] + 180) % 360 - 180)
        if daz >= 90:
            return [v1, k]
    return [v1, order[1]]


def mean_delta(ctx, S, data_root=None):
    """Mean of (far - near) / S over every pixel ray of the 100 training views that hits the [-1,1]^3 box."""
    tr = nerf.Data(data_root or ctx.data, "train", ctx.dev)
    vals = []
    ii, jj = torch.meshgrid(torch.arange(tr.H, device=ctx.dev), torch.arange(tr.W, device=ctx.dev), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    for k in range(tr.n):
        o, d = tr.rays(torch.full_like(ii, k), ii, jj)
        near, far, hit = nerf.aabb_near_far(o, d)
        vals.append(((far - near) / S)[hit].double().cpu())
    v = torch.cat(vals)
    return float(v.mean()), int(v.numel())


class Cams:
    """Minimal stand-in for nerf.Data to render arbitrary camera poses."""

    def __init__(self, c2ws, H, W, focal, dev):
        self.H, self.W, self.focal = H, W, focal
        self.c2w = torch.tensor(np.asarray(c2ws), dtype=torch.float32, device=dev)
        self.imgs = torch.zeros(1, device=dev)
        self.n = len(c2ws)

    rays = nerf.Data.rays


def load_field(cfg, path, dev):
    f = nerf.build_field(cfg).to(dev)
    f.load_state_dict(torch.load(path, map_location=dev))
    f.eval()
    return f


def render_view(field, data, k, S=128, extras=True):
    """-> rgb [H,W,3], depth exp, depth med, acc (numpy)."""
    with torch.no_grad():
        out = nerf.render_image(field, data, k, S, "bf16", max(256, 8192 * 128 // S), extras=extras)
    rgb, dep, acc = (x.cpu().numpy() for x in out[:3])
    if not extras:
        return rgb.clip(0, 1), None, None, acc
    return rgb.clip(0, 1), out[3]["depth_exp"].cpu().numpy(), out[3]["depth_med"].cpu().numpy(), acc


def gt_depth_range(data_root, k):
    meta = rjson(os.path.join(data_root, "transforms.json"))
    d = np.load(os.path.join(data_root, meta["frames"]["test"][k]["depth"]))
    f = d[np.isfinite(d)]
    return float(f.min()), float(f.max())


CURVE_VIEWS_N = 8
PIX_SEED, PIX_N_SURF = 12345, 200000


def curve_views(ctx):
    """Fixed subset of 8 test views for the step-wise curves of B (2026-12-02 time budget change): the 2 fixed
    C1 views, then greedy farthest-point sampling on the test camera directions (angular) from those two."""
    if ctx.smoke:
        return sorted(ctx.fixed_views()[:2])
    meta = rjson(os.path.join(ctx.data, "transforms.json"))
    pos = np.array([np.array(fr["c2w"])[:3, 3] for fr in meta["frames"]["test"]])
    dirs = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    chosen = list(ctx.fixed_views())
    dmin = np.min([np.arccos(np.clip(dirs @ dirs[c], -1, 1)) for c in chosen], 0)
    while len(chosen) < CURVE_VIEWS_N:
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.arccos(np.clip(dirs @ dirs[j], -1, 1)))
    return sorted(chosen)


def pixel_subset(ctx, data_root):
    """Fixed random pixel subset over all 25 test views for the 512 / 2048-sample evaluations: PIX_N_SURF pixels
    drawn without replacement among all GT-surface pixels, plus background pixels in the same proportion as in
    the full test set (numpy default_rng(PIX_SEED)).  Returns dict of int arrays view, row, col, surface."""
    meta = rjson(os.path.join(data_root, "transforms.json"))
    H, W = meta["H"], meta["W"]
    surf, bg = [], []
    for k, fr in enumerate(meta["frames"]["test"]):
        d = np.load(os.path.join(data_root, fr["depth"])).reshape(-1)
        idx = np.arange(H * W, dtype=np.int64) + k * H * W
        m = np.isfinite(d)
        surf.append(idx[m])
        bg.append(idx[~m])
    surf, bg = np.concatenate(surf), np.concatenate(bg)
    n_s = min(PIX_N_SURF if not ctx.smoke else 20000, len(surf))
    n_b = int(round(n_s * len(bg) / len(surf)))
    rng = np.random.default_rng(PIX_SEED)
    sel_s = rng.choice(surf, n_s, replace=False)
    sel_b = rng.choice(bg, n_b, replace=False)
    flat = np.concatenate([sel_s, sel_b])
    is_s = np.concatenate([np.ones(n_s, bool), np.zeros(n_b, bool)])
    o = np.argsort(flat)
    flat, is_s = flat[o], is_s[o]
    view, pix = flat // (H * W), flat % (H * W)
    return dict(view=view, row=pix // W, col=pix % W, surface=is_s,
                info=dict(seed=PIX_SEED, n_surface=int(n_s), n_background=int(n_b), surface_total=int(len(surf)),
                          background_total=int(len(bg)), views=len(meta["frames"]["test"]),
                          rule="numpy default_rng(seed): choice without replacement of n_surface GT-surface pixels "
                               "among all test views, then background pixels in the full-set proportion"))


@torch.no_grad()
def eval_pixels(field, data_root, sel, S, dev):
    """Depth metrics (same definitions as nerf.evaluate with extras) on the pixel subset, S samples per ray.
    PSNR is not reported for subsets (the video PSNR is the whole-image one); psnr_pixsubset_db is the PSNR of
    the mean squared error over all selected pixels and is only a diagnostic."""
    test = nerf.Data(data_root, "test", dev, load_depth=True, load_alpha=True)
    v = torch.tensor(sel["view"], device=dev)
    i = torch.tensor(sel["row"], device=dev)
    j = torch.tensor(sel["col"], device=dev)
    gt = torch.tensor(test.depth[sel["view"], sel["row"], sel["col"]], dtype=torch.float32, device=dev)
    alpha = test.alpha[sel["view"], sel["row"], sel["col"]]
    chunk = max(256, 8192 * 128 // S)
    keys = ("exp", "med", "expn", "norm")
    out = {k: [] for k in keys + ("exp_start", "acc", "f002", "f005", "se")}
    field.eval()
    for s in range(0, len(v), chunk):
        o, d = test.rays(v[s:s + chunk], i[s:s + chunk], j[s:s + chunk])
        with nerf.precision_ctx("bf16"):
            c, z, a, ex = nerf.render_rays(field, o, d, S, perturb=False, extras=True)
        g = gt[s:s + chunk, None]
        tm = ex["t"] + 0.5 * ex["delta"]
        for k in keys:
            out[k].append(ex["depth_" + k].float())
        out["exp_start"].append(z.float())
        out["acc"].append(a.float())
        out["f002"].append((ex["w"] * (tm < g - 0.02)).sum(-1).float())
        out["f005"].append((ex["w"] * (tm < g - 0.05)).sum(-1).float())
        tgt = test.imgs[v[s:s + chunk], i[s:s + chunk], j[s:s + chunk]]
        out["se"].append(((c.float().clamp(0, 1) - tgt) ** 2).mean(-1))
    o_ = {k: torch.cat(x).cpu().numpy() for k, x in out.items()}
    m = sel["surface"]
    g = test.depth[sel["view"], sel["row"], sel["col"]][m]
    cov = alpha[m] >= 255
    res = dict(eval_samples=S, eval_set="pixel_subset", n_surface_pixels=int(m.sum()), n_pixels=int(len(m)))
    for k in keys + ("exp_start",):
        e = o_[k][m] - g
        ok = np.isfinite(e)
        res[f"{k}_mae"] = float(np.abs(e[ok]).mean())
        res[f"{k}_abs_med"] = float(np.median(np.abs(e[ok])))
        res[f"{k}_signed_med"] = float(np.median(e[ok]))
        res[f"{k}_valid_frac"] = float(ok.mean())
        res[f"{k}_mae_cov1"] = float(np.abs(e[ok & cov]).mean())
    res["acc_med"] = float(np.median(o_["acc"][m]))
    res["front_mass_002"] = float(o_["f002"][m].mean())
    res["front_mass_005"] = float(o_["f005"][m].mean())
    res["psnr_pixsubset_db"] = nerf.psnr_of(float(o_["se"].mean()))
    field.train()
    return res


def post_eval(ctx, field_cfg, ckpt, data_root, key, path, full_S=None, pix_S=(512,), log_name=""):
    """Cached evaluations of a finished model: whole 25 test views at full_S (if given; PSNR + depth, extras) and
    the pixel subset at each of pix_S.  key: anything identifying the model (e.g. the run's finish time)."""
    key = dict(key, nerf=nerf.code_hashes().get("nerf.py"), pix=[PIX_SEED, PIX_N_SURF, ctx.smoke], full_S=full_S,
               pix_S=list(pix_S))
    if os.path.exists(path) and not ctx.fresh:
        old = rjson(path)
        if old.get("key") == key:
            return old
    field = load_field(field_cfg, ckpt, ctx.dev)
    res = dict(key=key)
    if full_S:
        test = nerf.Data(data_root, "test", ctx.dev, load_depth=True, load_ids=True, load_alpha=True)
        t0 = time.perf_counter()
        ev = nerf.evaluate(field, test, full_S, "bf16", max(256, 8192 * 128 // full_S), extras=True)
        ev.update(eval_samples=full_S, eval_set="all25", render_s=time.perf_counter() - t0)
        res["full"] = ev
        ctx.log(f"[post] {log_name} full25 S={full_S}: PSNR {ev['psnr_mean']:.3f}  exp {ev['exp_signed_med']:+.4f} "
                f"med {ev['med_signed_med']:+.4f}")
        del test
    sel = pixel_subset(ctx, data_root)
    res["pixel_subset"] = sel["info"]
    for S in pix_S:
        t0 = time.perf_counter()
        ev = eval_pixels(field, data_root, sel, S, ctx.dev)
        ev["render_s"] = time.perf_counter() - t0
        res[f"pix{S}"] = ev
        ctx.log(f"[post] {log_name} pixel subset S={S}: exp {ev['exp_signed_med']:+.4f} expn {ev['expn_signed_med']:+.4f} "
                f"med {ev['med_signed_med']:+.4f} acc {ev['acc_med']:.4f} ({ev['render_s']:.0f} s)")
    del field
    torch.cuda.empty_cache()
    wjson(path, res)
    return res


EV_KEYS = ("exp_mae", "exp_abs_med", "exp_signed_med", "med_mae", "med_abs_med", "med_signed_med", "exp_mae_cov1",
           "med_mae_cov1", "med_valid_frac", "exp_start_signed_med", "expn_signed_med", "acc_med", "front_mass_002",
           "front_mass_005")


def eval_row(ev):
    """Selected metrics of one evaluate() result, named as in SPEC (exp_* / med_*)."""
    r = {"psnr_db": ev["psnr_mean"]}
    r.update({k: ev[k] for k in EV_KEYS})
    return r


def mean_std(v):
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


# ----------------------------------------------------------------------------- A
def a_runs(ctx):
    out = {}
    fv = ctx.fixed_views()
    for m, (cfg, base, steps) in A_METHODS.items():
        for seed in ctx.seeds:
            st = ctx.S(steps)
            tr = ctx.tr(base, seed=seed, steps=st)
            ev = range(ctx.S(500), st + 1, ctx.S(500))
            ck = set()
            if seed == 0 and m == "hash_T19":
                ck = {ctx.S(s) for s in SNAP_STEPS} | {ctx.S(5000)}
            elif m in ("hash_T19", "freq_8x256"):
                ck = {ctx.S(5000)}  # reused by D (S = 128 rows)
            name = f"{m}_s{seed}"
            out[(m, seed)] = ctx.run("A", name, cfg, tr, ev, contact=[ctx.k(v) for v in fv] if seed == 0 else (),
                                    ckpt_steps=ck)
    return out


def stage_A(ctx):
    runs = a_runs(ctx)
    hdr = ["method", "seed", "step", "train_wall_s", "psnr_db", "exp_mae", "exp_abs_med", "exp_signed_med",
           "med_mae", "med_abs_med", "med_signed_med", "exp_mae_cov1", "med_mae_cov1", "med_valid_frac",
           "front_mass_002", "front_mass_005", "eval_samples"]
    rows = []
    for (m, seed), res in runs.items():
        for ev in res["evals"]:
            r = eval_row(ev)
            rows.append([m, seed, ev["step"], ev["wall_s"]] + [r[h] for h in hdr[4:-1]] + [128])
    wcsv(os.path.join(ctx.out, "A", "curves.csv"), hdr, rows)
    shdr = ["method", "enc_params", "mlp_params", "steps", "ms_per_step_mean", "final_psnr_mean", "final_psnr_std",
            "final_depth_mae_mean", "final_depth_med_signed_mean", "final_med_mae_mean", "final_med_abs_med_mean",
            "final_med_signed_mean", "final_exp_abs_med_mean", "final_exp_mae_cov1_mean", "final_med_mae_cov1_mean",
            "final_front_mass_002_mean", "final_psnr_s512_mean", "final_psnr_s512_std", "final_exp_signed_med_s512_mean",
            "final_med_signed_med_s512_mean", "final_med_abs_med_s512_mean", "train_wall_s_mean", "n_seeds"]
    srows = []
    for m in A_METHODS:
        rs = [runs[(m, s)] for s in ctx.seeds]
        fin = [r["evals"][-1] for r in rs]
        f512 = [r["final_s512"] for r in rs]
        p, ps = mean_std([e["psnr_mean"] for e in fin])
        p5, p5s = mean_std([e["psnr_mean"] for e in f512])
        srows.append([m, rs[0]["params"]["encoding"], rs[0]["params"]["mlp"], rs[0]["spec"]["train"]["steps"],
                      float(np.mean([r["ms_per_step"] for r in rs])), p, ps,
                      *[float(np.mean([e[k] for e in fin])) for k in
                        ("exp_mae", "exp_signed_med", "med_mae", "med_abs_med", "med_signed_med", "exp_abs_med",
                         "exp_mae_cov1", "med_mae_cov1", "front_mass_002")], p5, p5s,
                      *[float(np.mean([e[k] for e in f512])) for k in ("exp_signed_med", "med_signed_med", "med_abs_med")],
                      float(np.mean([e["wall_s"] for e in fin])), len(rs)])
    wcsv(os.path.join(ctx.out, "A", "summary.csv"), shdr, srows)
    # recon (seed 0) and the equal-time pair
    fv = ctx.fixed_views()
    hw = [e for e in runs[("hash_T19", 0)]["evals"] if e["step"] == ctx.S(10000)][0]["wall_s"]
    fe = runs[("freq_8x256", 0)]["evals"]
    eq = min(fe, key=lambda e: abs(e["wall_s"] - hw))
    rec = os.path.join(ctx.out, "A", "recon")
    os.makedirs(rec, exist_ok=True)
    for m, steps in (("hash_T19", (1000, 2000, 5000, 10000)), ("freq_8x256", (1000, 2000, 5000, 10000, 20000))):
        rd = ctx.run_dir("A", f"{m}_s0")
        for s in steps:
            for v in fv:
                shutil.copyfile(os.path.join(rd, f"step{ctx.S(s)}", f"test{ctx.k(v):03d}.png"),
                                os.path.join(rec, f"{m}_view{v}_step{s}.png"))
    for v in fv:
        shutil.copyfile(os.path.join(ctx.run_dir("A", "hash_T19_s0"), f"step{ctx.S(10000)}", f"test{ctx.k(v):03d}.png"),
                        os.path.join(rec, f"equaltime_hash_T19_view{v}_step{10000}.png"))
        shutil.copyfile(os.path.join(ctx.run_dir("A", "freq_8x256_s0"), f"step{eq['step']}", f"test{ctx.k(v):03d}.png"),
                        os.path.join(rec, f"equaltime_freq_8x256_view{v}_step{eq['step']}.png"))
    meta = exp_meta(dict(
        seeds=list(ctx.seeds), fixed_test_views=fv,
        equal_time=dict(rule="seed 0: freq_8x256 evaluation step whose train_wall_s is closest to hash_T19's "
                             "train_wall_s at step 10000", hash_T19_step=ctx.S(10000), hash_T19_train_wall_s=hw,
                        freq_8x256_step=eq["step"], freq_8x256_train_wall_s=eq["wall_s"],
                        freq_8x256_psnr_db=eq["psnr_mean"], hash_T19_psnr_db=runs[("hash_T19", 0)]["evals"][-1]["psnr_mean"]),
        recon="A/recon/{method}_view{id}_step{N}.png: seed 0 test renders (128 samples) at the evaluation step; "
              "equaltime_*: the equal-training-time pair",
        lr={m: A_METHODS[m][1]["lr"] for m in A_METHODS},
        runs={f"{m}_s{s}": run_meta(r) for (m, s), r in runs.items()}))
    wjson(os.path.join(ctx.out, "A", "meta.json"), meta)
    t19 = [r for r in srows if r[0] == "hash_T19"][0]
    fq = [r for r in srows if r[0] == "freq_8x256"][0]
    return (f"hash_T19 {t19[5]:.2f}±{t19[6]:.2f} dB ({t19[4]:.1f} ms/step); freq {fq[5]:.2f}±{fq[6]:.2f} dB; "
            f"exp/med signed {t19[8]:+.4f}/{t19[11]:+.4f} -> A/curves.csv, A/summary.csv")


# ----------------------------------------------------------------------------- B
def b_views(ctx):
    dirs, meta = train_dirs(ctx.data)
    order = fps_order(dirs, 100, 0)
    for k, ref in meta["train_subsets"].items():  # consistency with scene.py's subsets
        assert sorted(order[:int(k)]) == sorted(ref), f"FPS subset {k} differs from transforms.json"
    return order


def stage_B(ctx):
    order = b_views(ctx)
    fv = ctx.fixed_views()
    cv = curve_views(ctx)
    train3 = order[:3]
    recon = os.path.join(ctx.out, "B", "recon")
    os.makedirs(recon, exist_ok=True)
    runs, post = {}, {}
    test_meta = rjson(os.path.join(ctx.data, "transforms.json"))
    every = max(1, ctx.S(500))
    for N in B_VIEWS:
        views = sorted(order[:N])
        wjson(os.path.join(ctx.out, "B", f"views_{N}.json"),
              dict(n_views=N, train_view_ids=views, fps_order=order[:N],
                   rule="greedy farthest-point sampling on the training camera directions (angular distance), "
                        "starting from train view 0; ids index frames.train of data/transforms.json"))
        for seed in ctx.seeds:
            name = f"n{N}_s{seed}"
            tr = dict(ctx.tr(TR_HASH, seed=seed, steps=ctx.S(5000), train_views=views, final_eval_s512=False),
                      test_views=cv)
            st = tr["steps"]
            res = ctx.run("B", name, HASH, tr, range(every, st + 1, every),
                          contact=[cv.index(v) for v in fv] if seed == 0 else ())
            runs[(N, seed)] = res
            rd = ctx.run_dir("B", name)
            pe = post_eval(ctx, HASH, os.path.join(rd, "model.pt"), ctx.data, dict(finished=res.get("finished")),
                           os.path.join(rd, "post_eval.json"), full_S=128, pix_S=(512,), log_name=name)
            pp = os.path.join(rd, "post.json")
            if not os.path.exists(pp) or rjson(pp).get("finished") != res.get("finished"):
                field = load_field(HASH, os.path.join(rd, "model.pt"), ctx.dev)
                trd = nerf.Data(ctx.data, "train", ctx.dev, train3, load_depth=True)
                ev = nerf.evaluate(field, trd, 128, "bf16", 8192, extras=False)
                p = dict(finished=res.get("finished"), train_views_scored=train3, train_psnr=ev["psnr_mean"],
                         train_psnr_per_view=ev["psnr_per_view"])
                if seed == 0:
                    trv = nerf.Data(ctx.data, "train", ctx.dev, [order[0]])
                    rgb, _, _, _ = render_view(field, trv, 0, extras=False)
                    save_png(os.path.join(recon, f"n{N}_train{order[0]}_rgb.png"), rgb)
                wjson(pp, p)
                del field
                torch.cuda.empty_cache()
            post[(N, seed)] = dict(rjson(pp), full=pe["full"], pix512=pe["pix512"])
            if seed == 0:
                sd = os.path.join(rd, f"step{st}")
                for v in fv:
                    k = cv.index(v)
                    shutil.copyfile(os.path.join(sd, f"test{k:03d}.png"), os.path.join(recon, f"n{N}_view{v}_rgb.png"))
                    lo, hi = gt_depth_range(ctx.data, v)
                    dm = np.load(os.path.join(sd, f"test{k:03d}_depth_med.npy"))
                    acc = np.load(os.path.join(sd, f"test{k:03d}_acc.npy"))
                    save_png(os.path.join(recon, f"n{N}_view{v}_depth.png"), depth_rgb(dm, acc, lo, hi))
    for v in fv:  # GT for reference
        f = test_meta["frames"]["test"][v]
        lo, hi = gt_depth_range(ctx.data, v)
        shutil.copyfile(os.path.join(ctx.data, f["rgb"]), os.path.join(recon, f"gt_view{v}_rgb.png"))
        d = np.load(os.path.join(ctx.data, f["depth"]))
        a = np.asarray(Image.open(os.path.join(ctx.data, f["alpha"]))) / 255.0
        save_png(os.path.join(recon, f"gt_view{v}_depth.png"), depth_rgb(d, a, lo, hi))
    trm = test_meta["frames"]["train"][order[0]]
    shutil.copyfile(os.path.join(ctx.data, trm["rgb"]), os.path.join(recon, f"gt_train{order[0]}_rgb.png"))
    hdr = ["n_views", "seed", "step", "psnr_db", "med_mae", "med_abs_med", "med_signed_med", "exp_mae", "exp_abs_med",
           "exp_signed_med", "med_mae_cov1", "med_valid_frac", "train_wall_s", "eval_set"]
    rows = []
    for (N, seed), res in runs.items():
        for ev in res["evals"]:
            r = eval_row(ev)
            rows.append([N, seed, ev["step"]] + [r[h] for h in hdr[3:-2]] + [ev["wall_s"], f"sub{len(cv)}"])
        ev = post[(N, seed)]["full"]
        r = eval_row(ev)
        rows.append([N, seed, res["spec"]["train"]["steps"]] + [r[h] for h in hdr[3:-2]] + [res["wall_s_total"], "all25"])
    wcsv(os.path.join(ctx.out, "B", "curves.csv"), hdr, rows)
    shdr = ["n_views", "final_psnr_mean", "final_psnr_std", "best_psnr_mean", "best_step_mean", "final_med_abs_med_mean",
            "final_med_mae_mean", "train_psnr_mean", "best_psnr_std", "train_psnr_std", "final_psnr_sub_mean",
            "final_med_signed_med_mean", "final_exp_mae_mean", "final_exp_signed_med_mean",
            "final_med_abs_med_s512_mean", "final_med_signed_med_s512_mean", "n_seeds"]
    srows = []
    for N in B_VIEWS:
        rs = [runs[(N, s)] for s in ctx.seeds]
        fin = [post[(N, s)]["full"] for s in ctx.seeds]  # final values: all 25 test views
        sub_fin = [r["evals"][-1] for r in rs]            # final step on the curve subset
        best = [max(r["evals"], key=lambda e: e["psnr_mean"]) for r in rs]
        fp, fs = mean_std([e["psnr_mean"] for e in fin])
        bp, bs = mean_std([e["psnr_mean"] for e in best])
        tp, ts = mean_std([post[(N, s)]["train_psnr"] for s in ctx.seeds])
        srows.append([N, fp, fs, bp, float(np.mean([e["step"] for e in best])),
                      float(np.mean([e["med_abs_med"] for e in fin])), float(np.mean([e["med_mae"] for e in fin])), tp,
                      bs, ts, float(np.mean([e["psnr_mean"] for e in sub_fin])),
                      float(np.mean([e["med_signed_med"] for e in fin])),
                      float(np.mean([e["exp_mae"] for e in fin])), float(np.mean([e["exp_signed_med"] for e in fin])),
                      float(np.mean([post[(N, s)]["pix512"]["med_abs_med"] for s in ctx.seeds])),
                      float(np.mean([post[(N, s)]["pix512"]["med_signed_med"] for s in ctx.seeds])), len(rs)])
    wcsv(os.path.join(ctx.out, "B", "summary.csv"), shdr, srows)
    wjson(os.path.join(ctx.out, "B", "meta.json"), exp_meta(dict(
        seeds=list(ctx.seeds), subset_rule="greedy farthest-point sampling on training camera directions, from view 0; "
        "the subset for N is the first N of the order (subsets are nested); seed changes only initialisation and ray sampling",
        fps_order=order, train_psnr_views=train3, train_psnr_definition="final model, 3 training views (the first 3 of "
        "the FPS order, contained in every subset) rendered whole, mean of per-view PSNR, 128 samples",
        curve_test_views=cv, curve_eval_every=every,
        curve_rule=f"step-wise curve (eval_set = sub{len(cv)}) on a fixed subset of {len(cv)} test views (the 2 fixed C1 "
                   "views + greedy farthest-point on the test camera directions), every 500 steps; the final model is "
                   "also evaluated on all 25 test views (eval_set = all25)",
        final_definition="final_* = all 25 test views at step 5000, 128 samples; final_psnr_sub_mean = the last curve "
                         "point (curve subset), to compare with best_psnr_mean (same subset)",
        best_definition="best = max over the curve (curve subset, every 500 steps, incl. the last step) of the test "
                        "PSNR, per seed; best_step_mean = mean over seeds of its step",
        s512="final_*_s512_*: final model, 512 samples per ray, on the fixed pixel subset (see post_eval.json "
             "pixel_subset); depth metrics only", recon_views=fv, recon_train_view=order[0],
        recon="seed 0, final step: n{N}_view{id}_rgb.png, n{N}_view{id}_depth.png (med depth, GT colour range of that "
              "view, blended onto white by the accumulated opacity), n{N}_train{id}_rgb.png; gt_* for reference",
        runs={f"n{N}_s{s}": run_meta(r) for (N, s), r in runs.items()})))
    return "; ".join(f"N={r[0]} {r[1]:.2f} dB (best {r[3]:.2f}@{r[4]:.0f})" for r in srows) + " -> B/summary.csv"


# ----------------------------------------------------------------------------- C
def pick_rays(ctx, v):
    meta = rjson(os.path.join(ctx.data, "transforms.json"))
    f = meta["frames"]["test"][v]
    ids = np.asarray(Image.open(os.path.join(ctx.data, f["ids"])))
    al = np.asarray(Image.open(os.path.join(ctx.data, f["alpha"])))
    dep = np.load(os.path.join(ctx.data, f["depth"]))
    rgb = np.asarray(Image.open(os.path.join(ctx.data, f["rgb"])).convert("RGB")) / 255.0
    H, W = ids.shape
    out = {}
    # box: fully covered box pixel whose 5x5 neighbourhood is all box, nearest the centroid of those pixels
    m = ids == 2
    er = m.copy()
    for di in range(-2, 3):
        for dj in range(-2, 3):
            er &= np.roll(np.roll(m, di, 0), dj, 1)
    er &= al == 255
    ii, jj = np.nonzero(er)
    k = int(np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2))
    out["box"] = (int(ii[k]), int(jj[k]), "box face pixel nearest the centroid of the eroded box region")
    # sphere edge: fully covered sphere pixel with a non-sphere 4-neighbour, on the left silhouette at the
    # row of the sphere centroid
    s = ids == 3
    nb = np.zeros_like(s)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb |= ~np.roll(np.roll(s, di, 0), dj, 1)
    edge = s & nb & (al == 255)
    ii, jj = np.nonzero(edge)
    rc = np.nonzero(s)[0].mean()
    cand = np.argsort(np.abs(ii - rc) * 1000 + jj)
    k = int(cand[0])
    out["sphere_edge"] = (int(ii[k]), int(jj[k]), "sphere silhouette pixel (fully covered) on the left side at the "
                                                  "centroid row")
    # thinnest pillar: highest GT coverage, then nearest the centroid of its pixels
    p = ids == 6
    ii, jj = np.nonzero(p)
    a = al[ii, jj].astype(np.float64)
    best = a == a.max()
    ci, cj = ii.mean(), jj.mean()
    k = int(np.argmin(np.where(best, (ii - ci) ** 2 + (jj - cj) ** 2, np.inf)))
    out["pillar_thin"] = (int(ii[k]), int(jj[k]), "thinnest pillar pixel with the highest GT coverage, nearest the "
                                                  "centroid of the pillar's pixels")
    rays = {}
    for name, (i, j, why) in out.items():
        rays[name] = dict(test_view=v, row=i, col=j, rule=why, gt_id=int(ids[i, j]), gt_alpha=float(al[i, j] / 255),
                          gt_depth=float(dep[i, j]), gt_rgb=[float(x) for x in rgb[i, j]])
    return rays


def ray_profile(field, data, k, i, j, S, dev):
    o, d = data.rays(torch.tensor([k], device=dev), torch.tensor([i], device=dev), torch.tensor([j], device=dev))
    with torch.no_grad(), nerf.precision_ctx("bf16"):
        c, z, a, ex = nerf.render_rays(field, o, d, S, perturb=False, extras=True)
    g = {key: ex[key][0].float().cpu().numpy() for key in ("t", "delta", "sigma", "alpha", "trans", "w")}
    g["rgb"] = ex["rgb"][0].float().cpu().numpy()
    g["color"] = c[0].float().cpu().numpy()
    g["exp"], g["med"], g["acc"] = float(ex["depth_exp"][0]), float(ex["depth_med"][0]), float(a[0])
    return g


def slice_points(n=512):
    g = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(g, g[::-1])  # row 0 = +y (top of the image), col 0 = -x
    return np.stack([X, Y, np.full_like(X, SLICE_Z)], -1)


def slice_sigma(field, pts, dev):
    p = torch.tensor(pts, dtype=torch.float32, device=dev)
    n = p.shape[0]
    out = []
    with torch.no_grad(), nerf.precision_ctx("bf16"):
        for r in range(n):
            s, _ = field(p[r:r + 1], torch.tensor([[0.0, 0.0, -1.0]], device=dev))
            out.append(s[0].float())
    return torch.stack(out).cpu().numpy()


def stage_C(ctx):
    rd = ctx.run_dir("A", "hash_T19_s0")
    res = rjson(os.path.join(rd, "result.json"))
    fv = ctx.fixed_views()
    test = nerf.Data(ctx.data, "test", ctx.dev, load_depth=True)
    meta_t = rjson(os.path.join(ctx.data, "transforms.json"))
    outC = os.path.join(ctx.out, "C")
    steps = [ctx.S(s) for s in SNAP_STEPS]
    steps = sorted(set(steps))
    d0, nrays = mean_delta(ctx, 128)
    ranges = {v: gt_depth_range(ctx.data, v) for v in fv}
    # GT
    for v in fv:
        f = meta_t["frames"]["test"][v]
        shutil.copyfile(os.path.join(ctx.data, f["rgb"]), os.path.join(_mk(outC, "snap"), f"view{v}_gt_rgb.png"))
        d = np.load(os.path.join(ctx.data, f["depth"]))
        a = np.asarray(Image.open(os.path.join(ctx.data, f["alpha"]))) / 255.0
        save_png(os.path.join(outC, "snap", f"view{v}_gt_depth.png"), depth_rgb(d, a, *ranges[v]))
    pts = slice_points()
    sdf = attrib.scene_sdf(scene.SCENE["objects"], torch.tensor(pts.reshape(-1, 3), dtype=torch.float32,
                                                                 device=ctx.dev)).cpu().numpy().reshape(512, 512)
    occ = sdf < 0
    save_png(os.path.join(_mk(outC, "slice"), "gt.png"), gray(occ.astype(np.float64)))
    np.save(os.path.join(outC, "slice", "gt.npy"), occ.astype(np.uint8))
    mrows = []
    for s in steps:
        field = load_field(HASH, os.path.join(rd, f"ckpt_step{s}.pt"), ctx.dev)
        for v in fv:
            rgb, de, dm, acc = render_view(field, test, v)
            save_png(os.path.join(outC, "snap", f"view{v}_step{s}_rgb.png"), rgb)
            save_png(os.path.join(outC, "snap", f"view{v}_step{s}_depth.png"), depth_rgb(dm, acc, *ranges[v]))
            save_png(os.path.join(outC, "snap", f"view{v}_step{s}_acc.png"), gray(acc))
        sig = slice_sigma(field, pts, ctx.dev)
        np.save(os.path.join(outC, "slice", f"step{s}.npy"), sig.astype(np.float32))
        alpha0 = 1 - np.exp(-sig * d0)
        import matplotlib
        save_png(os.path.join(outC, "slice", f"step{s}.png"), matplotlib.colormaps["magma"](alpha0)[..., :3])
        occ_p = alpha0 > 0.5
        inter, uni = (occ_p & occ).sum(), (occ_p | occ).sum()
        flo = (occ_p & (sdf > 0.05)).sum() / max(occ_p.sum(), 1)
        mrows.append([s, float(inter / max(uni, 1)), float(flo), int(occ_p.sum()), int(occ.sum())])
        del field
        torch.cuda.empty_cache()
    wcsv(os.path.join(outC, "slice_metrics.csv"), ["step", "iou", "floater_frac", "n_pred_occupied", "n_gt_occupied"],
         mrows)
    # C3 rays
    rays = pick_rays(ctx, fv[0])
    final = ctx.S(10000)
    fields = {}
    for s in sorted({ctx.S(x) for x in (0, 100, 1000, 10000)}):
        fields[s] = load_field(HASH, os.path.join(rd, f"ckpt_step{s}.pt"), ctx.dev)
    for name, r in rays.items():
        g = ray_profile(fields[final], test, r["test_view"], r["row"], r["col"], 512, ctx.dev)
        rows = [[g["t"][i], g["sigma"][i], g["alpha"][i], g["trans"][i], g["w"][i], *g["rgb"][i], g["delta"][i],
                 r["gt_depth"], *r["gt_rgb"], *g["color"]] for i in range(512)]
        wcsv(os.path.join(outC, f"ray_{name}.csv"), ["t", "sigma", "alpha", "T", "w", "r", "g", "b", "delta", "gt_depth",
                                                     "gt_r", "gt_g", "gt_b", "render_r", "render_g", "render_b"], rows)
        r.update(render_rgb_512=[float(x) for x in g["color"]], exp_depth_512=g["exp"], med_depth_512=g["med"],
                 acc_512=g["acc"])
        for s, f in fields.items():
            g2 = ray_profile(f, test, r["test_view"], r["row"], r["col"], 512, ctx.dev)
            wcsv(os.path.join(outC, f"ray_{name}_step{s}.csv"), ["t", "w", "sigma", "T"],
                 [[g2["t"][i], g2["w"][i], g2["sigma"][i], g2["trans"][i]] for i in range(512)])
    wjson(os.path.join(outC, "rays.json"), dict(samples=512, source_run="A/runs/hash_T19_s0", final_step=final,
                                                rays=rays))
    wjson(os.path.join(outC, "meta.json"), exp_meta(dict(
        source_run="A/runs/hash_T19_s0 (checkpoints ckpt_step{N}.pt saved during that run)",
        source_run_code_sha256=res.get("code_sha256"), snapshot_steps=steps, test_view_ids=fv,
        snapshot_render="128 samples per ray; depth png = med depth, turbo colour map clipped to the GT depth "
                        "range of that view, blended onto white with the accumulated opacity; acc png = grey",
        depth_colour_range={str(v): dict(lo=ranges[v][0], hi=ranges[v][1]) for v in fv},
        slice=dict(z=SLICE_Z, why="between the sphere centre (z = -0.08) and the box centre (z = -0.12)",
                   x_range=[-1, 1], y_range=[-1, 1], resolution=[512, 512], sample="pixel centres",
                   orientation="row 0 = +y, column 0 = -x", png="magma colour map of alpha0 = 1 - exp(-sigma delta0)"),
        delta0=d0, delta0_definition=f"mean (far - near)/128 over all {nrays} training rays",
        iou_definition="IoU of {alpha0 > 0.5} and GT occupancy (sdf < 0) on the 512x512 slice",
        floater_definition="fraction of the {alpha0 > 0.5} cells with sdf > 0.05 (outside every object, farther "
                           "than 0.05 from the surface)",
        rays_file="C/rays.json", ray_w_steps=sorted(fields))))
    del fields
    torch.cuda.empty_cache()
    return "slice IoU " + ", ".join(f"{r[0]}:{r[1]:.3f}" for r in mrows) + " -> C/slice_metrics.csv"


def _mk(*p):
    d = os.path.join(*p)
    os.makedirs(d, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- D
def stage_D(ctx):
    groups = [("hash_T19", 64), ("hash_T19", 128), ("hash_T19", 256), ("freq_8x256", 128)]
    fv = ctx.fixed_views()
    deltas = {S: mean_delta(ctx, S) for S in (64, 128, 256)}
    rays = pick_rays(ctx, fv[0])
    rows, xrows = [], []
    for model, S in groups:
        for seed in ctx.seeds:
            if S == 128:  # reuse experiment A's checkpoint at step 5000 (same config, lr constant)
                aname = f"{model}_s{seed}"
                src_dir = ctx.run_dir("A", aname)
                ck = os.path.join(src_dir, f"ckpt_step{ctx.S(5000)}.pt")
                src = f"A/runs/{aname}/ckpt_step{ctx.S(5000)}.pt"
                if not os.path.exists(ck):
                    raise RuntimeError(f"D needs {src}: run experiment A first")
            else:
                name = f"hash_T19_S{S}_s{seed}"
                tr = ctx.tr(TR_HASH, seed=seed, steps=ctx.S(5000), n_samples=S, final_eval=False, final_eval_s512=False)
                ctx.run("D", name, HASH, tr, [])
                src_dir = ctx.run_dir("D", name)
                ck = os.path.join(src_dir, "model.pt")
                src = f"D/runs/{name}/model.pt"
            res = rjson(os.path.join(src_dir, "result.json"))
            cfg = HASH if model == "hash_T19" else FREQ
            ep = os.path.join(ctx.out, "D", "evals", f"{model}_S{S}_s{seed}.json")
            pe = post_eval(ctx, cfg, ck, ctx.data, dict(source=src, source_finished=res.get("finished")), ep,
                           full_S=S, pix_S=(512, 2048), log_name=f"D {model} S={S} seed {seed}")
            if seed == 0:
                field = None
                for name_r, r in rays.items():
                    rp = os.path.join(ctx.out, "D", f"ray_{name_r}_{model}_S{S}.csv")
                    if os.path.exists(rp) and os.path.getmtime(rp) >= os.path.getmtime(ep):
                        continue
                    if field is None:
                        field = load_field(cfg, ck, ctx.dev)
                    one = nerf.Data(ctx.data, "test", ctx.dev, [r["test_view"]])
                    g = ray_profile(field, one, 0, r["row"], r["col"], 2048, ctx.dev)
                    wcsv(rp, ["t", "sigma", "alpha", "T", "w", "gt_depth"],
                         [[g["t"][i], g["sigma"][i], g["alpha"][i], g["trans"][i], g["w"][i], r["gt_depth"]]
                          for i in range(2048)])
                del field
                torch.cuda.empty_cache()
            cached = dict(evals={str(S): pe["full"], "512": pe["pix512"], "2048": pe["pix2048"]})
            md, nr = deltas[S]
            for es, ev in sorted(cached["evals"].items(), key=lambda kv: int(kv[0])):
                es_set = ev.get("eval_set", "all25")
                rows.append([model, S, seed, int(es), ev.get("psnr_mean", float("nan")), ev["exp_signed_med"],
                             ev["exp_abs_med"], ev["expn_signed_med"], ev["acc_med"], ev["med_signed_med"],
                             ev["med_abs_med"], ev["front_mass_002"], ev["front_mass_005"], md,
                             ev["exp_signed_med"] / md, es_set])
                xrows.append([model, S, seed, int(es), ev["exp_start_signed_med"], ev["norm_signed_med"],
                              ev["med_valid_frac"], ev["exp_mae"], ev["exp_mae_cov1"], ev["med_mae"], ev["med_mae_cov1"],
                              ev["med_signed_med"] / md, ev.get("psnr_pixsubset_db", float("nan")), es_set, src])
    wcsv(os.path.join(ctx.out, "D", "bias.csv"),
         ["model", "train_samples", "seed", "eval_samples", "psnr_db", "exp_signed_med", "exp_abs_med", "expn_signed_med",
          "acc_med", "med_signed_med", "med_abs_med", "front_mass_002", "front_mass_005", "mean_delta", "ratio_exp",
          "eval_set"], rows)
    wcsv(os.path.join(ctx.out, "D", "bias_extra.csv"),
         ["model", "train_samples", "seed", "eval_samples", "exp_start_signed_med", "norm_signed_med", "med_valid_frac",
          "exp_mae", "exp_mae_cov1", "med_mae", "med_mae_cov1", "ratio_med", "psnr_pixsubset_db", "eval_set",
          "source_checkpoint"], xrows)
    runs = {}
    for S in (64, 256):
        for seed in ctx.seeds:
            runs[f"hash_T19_S{S}_s{seed}"] = run_meta(rjson(os.path.join(ctx.run_dir("D", f"hash_T19_S{S}_s{seed}"),
                                                                    "result.json")))
    wjson(os.path.join(ctx.out, "D", "meta.json"), exp_meta(dict(
        seeds=list(ctx.seeds), groups=[f"{m} S={s}" for m, s in groups], steps=ctx.S(5000),
        mean_delta={str(S): dict(value=v, n_rays=n, definition="mean (far - near)/S over every training pixel ray "
                                 "that hits [-1,1]^3") for S, (v, n) in deltas.items()},
        eval_samples="each model is evaluated with its training S on all 25 test views (eval_set = all25: PSNR and "
                     "depth) and with 512 and 2048 samples per ray on the fixed pixel subset (eval_set = pixel_subset: "
                     "depth metrics only, psnr_db left blank; 2026-12-02 time budget change)",
        pixel_subset=pixel_subset(ctx, ctx.data)["info"],
        expn="expn_signed_med: signed median error of exp / acc; acc_med: median acc over GT-surface pixels",
        s128_source="the S = 128 rows use experiment A's checkpoints at step 5000 (A/runs/{hash_T19,freq_8x256}_s{seed}/"
                    "ckpt_step5000.pt; same configuration, constant learning rate, so the state at step 5000 is that "
                    "of a 5000-step run)",
        front_mass="mean over GT-surface pixels of the sum of the weights w_i whose interval centre t_i + delta_i/2 "
                   "lies more than 0.02 (front_mass_002) / 0.05 (front_mass_005) in front of the GT depth",
        ratio_exp="exp_signed_med / mean_delta(train S)", ray_profiles="seed 0, 2048 samples, rays of C/rays.json: "
        "D/ray_{name}_{model}_S{S}.csv", rays=rays, runs=runs)))
    by = {}
    for r in rows:
        if r[3] == 512:
            by.setdefault((r[0], r[1]), []).append(r)
    return "; ".join(f"{m} S={s}: exp {np.mean([x[5] for x in v]):+.4f} expn {np.mean([x[7] for x in v]):+.4f} "
                     f"med {np.mean([x[9] for x in v]):+.4f} ratio {np.mean([x[14] for x in v]):+.2f}"
                     for (m, s), v in by.items()) + " (eval 512) -> D/bias.csv"


# ----------------------------------------------------------------------------- E
class EHook:
    def __init__(self, ctx, enc_cfg, vols, levels, duel, windows):
        self.windows = windows  # {label_step: [steps]}
        self.steps = sorted(s for v in windows.values() for s in v)
        self.vols, self.levels, self.duel = vols, levels, duel
        self.acc = {}

    def after_backward(self, step, field, loss):
        label = next(k for k, v in self.windows.items() if step in v)
        if label not in self.acc:
            self.acc[label] = attrib.GradAttribution(field.enc, self.vols, self.levels, self.duel)
        x01, feat = field.captured
        self.acc[label].add(x01, feat.grad)


def e_static(ctx):
    _, Ns = nerf.level_resolutions(16, 512, 16)
    vols = {l: attrib.level_class_volume(scene.SCENE["objects"], N, ctx.dev) for l, N in enumerate(Ns)}
    rows, stat = [], {}
    duel = {}
    for lt in (19, 15):
        T = 2 ** lt
        for l, N in enumerate(Ns):
            nv = (N + 1) ** 3
            cnt_cls = [int((vols[l] == c).sum()) for c in range(3)]
            dense = nv <= T
            if dense:
                st = dict(collision_rate=0.0, mean_others_per_surface_slot=0.0, frac_others_empty=float("nan"),
                          frac_others_inside=float("nan"), frac_others_surface=float("nan"))
            else:
                cnt = attrib.level_slot_counts(vols[l], N, T)
                st = attrib.slot_stats(cnt)
                if lt == 15 and l >= len(Ns) - 3:
                    ok = torch.nonzero((cnt[attrib.SURFACE] > 0) & (cnt[attrib.EMPTY] > 0))[:, 0].cpu().numpy()
                    rng = np.random.default_rng(1000 + l)
                    sel = np.sort(rng.choice(ok, size=min(2000, len(ok)), replace=False))
                    duel[l] = dict(slots=sel.tolist(), n_surface=cnt[attrib.SURFACE][sel].cpu().tolist(),
                                   n_empty=cnt[attrib.EMPTY][sel].cpu().tolist(), n_candidates=int(len(ok)))
            stat[(lt, l)] = dict(nv=nv, cnt=cnt_cls, dense=dense)
            rows.append([lt, l, N, int(dense), *cnt_cls, st["collision_rate"], st["mean_others_per_surface_slot"],
                         st["frac_others_empty"], st["frac_others_inside"], st["frac_others_surface"]])
    return Ns, vols, rows, stat, duel


def e_init_stats(ctx):
    """The hash_T19 seed 0 model at initialisation (A/runs/hash_T19_s0/ckpt_step0.pt): sigma at 10^5 points drawn
    uniformly in [-1,1]^3 (numpy default_rng(0)), and the median accumulated opacity on GT-surface test pixels."""
    rd = ctx.run_dir("A", "hash_T19_s0")
    field = load_field(HASH, os.path.join(rd, "ckpt_step0.pt"), ctx.dev)
    pts = np.random.default_rng(0).uniform(-1, 1, (100000, 3))
    p = torch.tensor(pts, dtype=torch.float32, device=ctx.dev).view(1000, 100, 3)
    with torch.no_grad(), nerf.precision_ctx("bf16"):
        sig, _ = field(p, torch.tensor([[0.0, 0.0, -1.0]], device=ctx.dev).expand(1000, 3))
    sig = sig.float().cpu().numpy().reshape(-1)
    test = nerf.Data(ctx.data, "test", ctx.dev, ctx.test_views(), load_depth=True, load_alpha=True)
    ev = nerf.evaluate(field, test, 128, "bf16", 8192, extras=True)
    del field
    torch.cuda.empty_cache()
    return dict(sigma_init_min=float(sig.min()), sigma_init_max=float(sig.max()), sigma_init_mean=float(sig.mean()),
                acc_init_med=ev["acc_med"], init_source="A/runs/hash_T19_s0/ckpt_step0.pt (seed 0, before training)",
                init_definition="sigma at 10^5 points uniform in [-1,1]^3 (numpy default_rng(0)); acc_init_med = median "
                                "of sum_i w_i over GT-surface pixels of the test views, 128 samples per ray")


def stage_E(ctx):
    outE = os.path.join(ctx.out, "E")
    init = e_init_stats(ctx)
    ctx.log(f"[E] init: sigma {init['sigma_init_min']:.4g}..{init['sigma_init_max']:.4g} mean {init['sigma_init_mean']:.4g}, "
            f"acc_init_med {init['acc_init_med']:.4f}")
    Ns, vols, rows, stat, duel = e_static(ctx)
    wcsv(os.path.join(outE, "vertex_classes.csv"),
         ["log2T", "level", "N_l", "is_dense", "n_surface", "n_empty", "n_inside", "collision_rate",
          "mean_others_per_surface_slot", "frac_others_empty", "frac_others_inside", "frac_others_surface"], rows)
    wjson(os.path.join(outE, "duel_slots.json"), {str(k): v for k, v in duel.items()})
    win_len = 20 if not ctx.smoke else 3
    labels = (100, 1000, 5000)
    windows = {lab: list(range(ctx.S(lab), ctx.S(lab) + win_len)) for lab in labels}
    if ctx.smoke:  # keep windows disjoint
        windows = {lab: list(range(1 + 4 * i, 4 + 4 * i)) for i, lab in enumerate(labels)}
    steps_total = max(max(v) for v in windows.values())
    gs_rows, duel_rows = [], []
    ehash = attrib.__file__ and nerf.file_sha256(os.path.join(HERE, "attrib.py"))
    runs = {}
    for lt in (15, 19):
        cfg = dict(HASH, log2T=lt)
        levels = [l for l, N in enumerate(Ns) if (N + 1) ** 3 > 2 ** lt]
        dsl = {l: torch.tensor(duel[l]["slots"], device=ctx.dev) for l in duel} if lt == 15 else {}
        for seed in ctx.seeds:
            name = f"T{lt}_s{seed}"
            gp = os.path.join(ctx.run_dir("E", name), "grad_attr.json")
            force = not os.path.exists(gp) or rjson(gp).get("attrib_sha256") != ehash
            hook = EHook(ctx, cfg, vols, levels, dsl, windows)
            tr = ctx.tr(TR_HASH, seed=seed, steps=steps_total, final_eval=False, final_eval_s512=False)
            res = ctx.run("E", name, cfg, tr, [], hook=hook, force=force)
            runs[name] = run_meta(res)
            if hook.acc:
                out = dict(attrib_sha256=ehash, finished=res.get("finished"), windows={str(k): v for k, v in windows.items()},
                           levels=levels, blocks={})
                for lab, ga in hook.acc.items():
                    blk = {}
                    for l in levels:
                        blk[str(l)] = dict(grad=ga.grad[l].cpu().tolist(), visits=ga.visits[l].cpu().tolist(),
                                           total_norm=ga.total_norm[l])
                    du = {str(l): d["acc"].cpu().tolist() for l, d in ga.duel.items()}
                    out["blocks"][str(lab)] = dict(levels=blk, duel=du)
                wjson(gp, out)
            g = rjson(gp)
            for lab in labels:
                blk = g["blocks"][str(lab)]
                pool_n, pool_v, pool_g = np.zeros(3), np.zeros(3), np.zeros(3)
                for l in g["levels"]:
                    b = blk["levels"][str(l)]
                    st = stat[(lt, l)]
                    gsum, vsum = sum(b["grad"]), sum(b["visits"])
                    pool_n += st["cnt"]
                    pool_v += b["visits"]
                    pool_g += b["grad"]
                    for c, cname in enumerate(CLS):
                        gs_rows.append([lt, seed, lab, l, cname, st["cnt"][c] / st["nv"], b["visits"][c] / vsum,
                                        b["grad"][c] / gsum if gsum > 0 else float("nan")])
                # level = all: raw counts / visits / gradient magnitudes of all hashed levels summed, then shares
                for c, cname in enumerate(CLS):
                    gs_rows.append([lt, seed, lab, "all", cname, pool_n[c] / pool_n.sum(), pool_v[c] / pool_v.sum(),
                                    pool_g[c] / pool_g.sum() if pool_g.sum() > 0 else float("nan")])
                for l, accl in blk["duel"].items():
                    d = duel[int(l)]
                    for k, slot in enumerate(d["slots"]):
                        a = accl[k]
                        tot = sum(a)
                        duel_rows.append([seed, lab, int(l), slot, d["n_surface"][k], d["n_empty"][k],
                                          a[attrib.SURFACE] / tot if tot > 0 else float("nan")])
    wcsv(os.path.join(outE, "grad_share.csv"), ["log2T", "seed", "step", "level", "class", "vertex_frac", "visit_frac",
                                                "grad_frac"], gs_rows)
    wcsv(os.path.join(outE, "slot_duel.csv"), ["seed", "step", "level", "slot", "n_surface", "n_empty",
                                               "surface_grad_frac"], duel_rows)
    wjson(os.path.join(outE, "meta.json"), exp_meta(dict(
        seeds=list(ctx.seeds), levels_N_l=Ns, classes=attrib.__doc__, **init,
        density_activation=dict(name="trunc_exp", definition="the density MLP outputs x = log sigma; sigma = exp(min(x, 15)), "
                                "backward d sigma / dx = exp(clamp(x, -15, 15)) (nerf.TruncExp)"),
        windows={str(k): v for k, v in windows.items()},
        window_rule="step label s = the 20 consecutive training batches s .. s+19 (gradient of the batch before the "
                    "optimiser step); runs train for max(window) steps with the default hash settings",
        vertex_frac="share of the level's (N_l+1)^3 vertices in the class", visit_frac="share of the corner look-ups "
        "(8 per sample point, all samples of the 20 batches) that hit a vertex of the class",
        grad_frac="share of sum over samples and corners of w_corner * ||dL/df_level|| (see attrib.py)",
        level_all="rows with level = all: vertex counts, visits and gradient magnitudes of all hashed levels are "
                  "summed first, then the class shares are taken",
        collision_rate="share of the level's vertices whose table row holds more than one vertex (s4/ep01 C1)",
        others="for every surface vertex, the other vertices in its row; frac_others_* = class shares of those "
               "(pooled over all surface vertices); dense levels have none (blank)",
        duel="T = 2^15, finest 3 levels, 2000 rows drawn (numpy default_rng(1000 + level)) among the rows holding at "
             "least one surface and one empty vertex; surface_grad_frac = surface share of that row's gradient "
             "magnitude (all classes in the denominator) over the 20 batches; blank if the row got no gradient",
        attrib_sha256=ehash, runs=runs)))
    import collections
    agg = collections.defaultdict(list)
    for r in gs_rows:
        if r[0] == 19 and r[3] == "all":
            agg[(r[2], r[4])].append(r[7])
    return "T19 level=all grad_frac(empty) " + ", ".join(f"step {s}: {np.nanmean(agg[(s, 'empty')]):.3f}" for s in labels) + \
        " -> E/grad_share.csv"


# ----------------------------------------------------------------------------- F
def stage_F(ctx):
    cfg = dict(HASH, color_dir="none")
    res_f, res_a = {}, {}
    for seed in ctx.seeds:
        tr = ctx.tr(TR_HASH, seed=seed, steps=ctx.S(10000), final_eval_s512=False)
        res_f[seed] = ctx.run("F", f"nodir_s{seed}", cfg, tr, [])
        rd = ctx.run_dir("F", f"nodir_s{seed}")
        post_eval(ctx, cfg, os.path.join(rd, "model.pt"), ctx.data, dict(finished=res_f[seed].get("finished")),
                  os.path.join(rd, "post_eval.json"), full_S=None, pix_S=(512,), log_name=f"F nodir_s{seed}")
        res_a[seed] = rjson(os.path.join(ctx.run_dir("A", f"hash_T19_s{seed}"), "result.json"))
    rows = []
    for variant, rr in (("with_dir", res_a), ("no_dir", res_f)):
        for seed in ctx.seeds:
            ev = rr[seed]["evals"][-1]
            for region, key in (("all", "psnr_mean"), ("sphere", "psnr_sphere_mean"), ("rest", "psnr_rest_mean")):
                rows.append([variant, seed, region, ev[key]])
    wcsv(os.path.join(ctx.out, "F", "viewdep.csv"), ["variant", "seed", "region", "psnr_db"], rows)
    # recon views: the 2 fixed (C1) views + the test view with the most visible sphere highlight
    # (GT sphere pixels with min(R,G,B) > 0.6) among the others
    meta = rjson(os.path.join(ctx.data, "transforms.json"))
    fv = ctx.fixed_views()
    score = []
    for k in range(len(meta["frames"]["test"])):
        f = meta["frames"]["test"][k]
        ids = np.asarray(Image.open(os.path.join(ctx.data, f["ids"])))
        rgb = np.asarray(Image.open(os.path.join(ctx.data, f["rgb"])).convert("RGB")) / 255.0
        score.append((int(((ids == 3) & (rgb.min(-1) > 0.6)).sum()), k))
    hl = next(k for _, k in sorted(score, reverse=True) if k not in fv)
    views = list(fv) + [hl]
    rec = _mk(ctx.out, "F", "recon")
    test = nerf.Data(ctx.data, "test", ctx.dev)
    for variant, d, c in (("with_dir", ctx.run_dir("A", "hash_T19_s0"), HASH), ("no_dir", ctx.run_dir("F", "nodir_s0"), cfg)):
        field = load_field(c, os.path.join(d, "model.pt"), ctx.dev)
        for k in views:
            rgb, _, _, _ = render_view(field, test, k, extras=False)
            save_png(os.path.join(rec, f"{variant}_view{k}.png"), rgb)
        del field
    torch.cuda.empty_cache()
    for k in views:
        shutil.copyfile(os.path.join(ctx.data, meta["frames"]["test"][k]["rgb"]), os.path.join(rec, f"gt_view{k}.png"))
    wjson(os.path.join(ctx.out, "F", "meta.json"), exp_meta(dict(
        seeds=list(ctx.seeds), variants=dict(with_dir="experiment A hash_T19 (same seeds, final evaluation at step 10000)",
                                             no_dir="F/runs/nodir_s{seed}: colour MLP sees only the 16 features"),
        highlight_rule="GT sphere pixels with min(R,G,B) > 0.6", highlight_scores={str(k): n for n, k in score},
        variant_cfg=cfg, region_definition="sphere = test pixels whose GT id (centre ray) is 3; rest = all other "
        "pixels incl. background; per view PSNR of the region's mean squared error, then the mean over views",
        recon_views=views, recon_rule="the 2 fixed C1 test views + the other test view with the most GT sphere "
        "pixels whose min(R,G,B) > 0.6 (specular highlight); seed 0 final models rendered with 128 samples",
        runs={f"nodir_s{s}": run_meta(r) for s, r in res_f.items()})))
    d = {}
    for r in rows:
        if r[2] == "sphere":
            d.setdefault(r[0], []).append(r[3])
    return "sphere PSNR " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in d.items()) + " -> F/viewdep.csv"


# ----------------------------------------------------------------------------- hero
HERO_CFG = dict(HASH, n_max=1024)
HERO_TR = dict(TR_HASH, batch_rays=8192, n_samples=128, steps=20000)
HERO_PROGRESS = (0, 10, 30, 100, 300, 1000, 3000)


def turntable_poses(meta, n=150, el=25.0, radius=3.2):
    cams = []
    for split in ("train", "test"):
        for fr in meta["frames"][split]:
            p = np.array(fr["c2w"])[:3, 3]
            cams.append(p / np.linalg.norm(p))
    cams = np.array(cams)
    best = None
    for ph in np.arange(0, 360 / n, 0.1):  # azimuth phase that keeps the frames farthest from every camera
        az = ph + 360.0 * np.arange(n) / n
        dirs = np.stack([np.cos(np.radians(el)) * np.cos(np.radians(az)), np.cos(np.radians(el)) * np.sin(np.radians(az)),
                         np.full(n, np.sin(np.radians(el)))], -1)
        mind = float(np.degrees(np.arccos(np.clip(dirs @ cams.T, -1, 1))).min())
        if best is None or mind > best[0]:
            best = (mind, ph, az, dirs)
    mind, ph, az, dirs = best
    c2w = [scene.look_at_c2w(d * radius) for d in dirs]
    return dict(n=n, elevation_deg=el, radius=radius, azimuth_phase_deg=float(ph), azimuth_deg=az.tolist(),
                min_angle_to_train_or_test_camera_deg=mind, c2w=[m.tolist() for m in c2w])


def stage_hero(ctx):
    outH = os.path.join(ctx.out, "hero")
    meta = rjson(os.path.join(ctx.data800, "transforms.json"))
    H, W, focal = meta["H"], meta["W"], meta["focal"]
    steps = ctx.S(HERO_TR["steps"])
    prog = sorted({ctx.S(s) for s in HERO_PROGRESS} | {steps})
    tr = ctx.tr(HERO_TR, seed=0, steps=steps, final_eval_s512=False)
    res = ctx.run("hero", "hero", HERO_CFG, tr, [], ckpt_steps=prog, data=ctx.data800)
    rd = ctx.run_dir("hero", "hero")
    pe = post_eval(ctx, HERO_CFG, os.path.join(rd, "model.pt"), ctx.data800, dict(finished=res.get("finished")),
                   os.path.join(rd, "post_eval.json"), full_S=None, pix_S=(512,), log_name="hero")
    n = 150 if not ctx.smoke else 4
    poses = turntable_poses(meta, n=n)
    wjson(os.path.join(outH, "turntable", "poses.json"), dict(poses, H=H, W=W, focal=focal, fov_deg=meta["fov_deg"],
                                                              convention=meta["convention"]))
    cams = Cams(poses["c2w"], H, W, focal, ctx.dev)
    sc = scene.Scene(scene.SCENE, ctx.dev)
    gts = []
    for k in range(n):
        rgb, alpha, depth, _ = scene.render_view(sc, np.array(poses["c2w"][k]), H, W, focal, 4, ctx.dev)
        save_png(os.path.join(outH, "turntable", f"gt_{k:03d}.png"), rgb)
        gts.append((np.asarray(Image.open(os.path.join(outH, "turntable", f"gt_{k:03d}.png"))) / 255.0, depth, alpha))
    fin = [np.isfinite(g[1]) for g in gts]
    lo = float(min(g[1][f].min() for g, f in zip(gts, fin)))
    hi = float(max(g[1][f].max() for g, f in zip(gts, fin)))
    for k, (_, depth, alpha) in enumerate(gts):
        save_png(os.path.join(outH, "turntable", f"gtdepth_{k:03d}.png"), depth_rgb(depth, alpha, lo, hi))
    field = load_field(HERO_CFG, os.path.join(rd, "model.pt"), ctx.dev)
    ps, prow = [], []
    for k in range(n):
        rgb, de, dm, acc = render_view(field, cams, k)
        save_png(os.path.join(outH, "turntable", f"rgb_{k:03d}.png"), rgb)
        save_png(os.path.join(outH, "turntable", f"depth_{k:03d}.png"), depth_rgb(dm, acc, lo, hi))
        pred8 = np.asarray(Image.open(os.path.join(outH, "turntable", f"rgb_{k:03d}.png"))) / 255.0
        mse = float(np.mean((pred8 - gts[k][0]) ** 2))
        ps.append(nerf.psnr_of(mse))
        prow.append([k, poses["azimuth_deg"][k], ps[-1]])
    wcsv(os.path.join(outH, "turntable", "psnr.csv"), ["frame", "azimuth_deg", "psnr_db"], prow)
    del field
    for s in prog:
        f = load_field(HERO_CFG, os.path.join(rd, f"ckpt_step{s}.pt"), ctx.dev)
        rgb, _, _, _ = render_view(f, cams, 0, extras=False)
        save_png(os.path.join(outH, "progress", "final.png" if s == steps else f"step{s}.png"), rgb)
        del f
    torch.cuda.empty_cache()
    # training views: 16 by farthest-point order, thumbnails + cameras
    dirs = np.array([np.array(fr["c2w"])[:3, 3] for fr in meta["frames"]["train"]])
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    sel = sorted(fps_order(dirs, 16, 0))
    tv = _mk(outH, "trainviews")
    cams_out = []
    for k in sel:
        fr = meta["frames"]["train"][k]
        im = Image.open(os.path.join(ctx.data800, fr["rgb"])).convert("RGB").resize((200, 200), Image.LANCZOS)
        im.save(os.path.join(tv, f"train{k:03d}.png"))
        M = np.array(fr["c2w"])
        cams_out.append(dict(train_view=k, file=f"train{k:03d}.png", position=M[:3, 3].tolist(),
                             forward=(-M[:3, 2]).tolist(), up=M[:3, 1].tolist(), right=M[:3, 0].tolist(), c2w=fr["c2w"],
                             elevation_deg=fr["elevation_deg"], azimuth_deg=fr["azimuth_deg"]))
    wjson(os.path.join(tv, "cameras.json"), dict(focal_px=focal, W=W, H=H, fov_deg=meta["fov_deg"], thumbnail_px=200,
                                                 selection="16 training views, greedy farthest-point order from view 0",
                                                 convention=meta["convention"], cameras=cams_out))
    fe = res["evals"][-1]
    f5 = pe["pix512"]
    wjson(os.path.join(outH, "meta.json"), exp_meta(dict(
        test_psnr_db=fe["psnr_mean"], turntable_psnr_db=float(np.mean(ps)), med_abs_med=fe["med_abs_med"],
        exp_signed_med=fe["exp_signed_med"], train_wall_s=res["wall_s_total"], ms_per_step=res["ms_per_step"],
        steps=steps, depth_vmin=lo, depth_vmax=hi, hyperparameters=dict(model=HERO_CFG, train=res["spec"]["train"]),
        settings=dict(cfg=HERO_CFG, train=res["spec"]["train"], data="data800 (800x800, 100 train / 25 test)",
                      why="8192 rays x 128 samples (about 52 ms/step in the prototype), 20 000 steps, constant lr, "
                          "inside the 45 min budget incl. 150-frame turntable"),
        final_test=dict(eval_samples=128, psnr_db=fe["psnr_mean"], **{k: fe[k] for k in EV_KEYS}),
        final_test_s512=dict(eval_samples=512, eval_set="pixel_subset (depth only)", pixel_subset=pe["pixel_subset"],
                             **{k: f5[k] for k in EV_KEYS}),
        peak_mem_train_gib=res["peak_mem_train_gib"],
        turntable=dict(frames=n, psnr_mean=float(np.mean(ps)), psnr_min=float(np.min(ps)), psnr_max=float(np.max(ps)),
                       psnr_definition="each 8-bit rendered frame vs the 8-bit GT frame (scene.py, 4x4 supersampled), "
                       "MAX = 1, mean over frames", depth_png="depth_*.png: med depth, turbo over the GT depth range of "
                       "all 150 frames, blended onto white by the accumulated opacity; gtdepth_*.png: GT depth, same "
                       "colour range, blended by the GT coverage alpha", depth_range=dict(lo=lo, hi=hi),
                       min_angle_to_train_or_test_camera_deg=poses["min_angle_to_train_or_test_camera_deg"]),
        progress_steps=prog, progress="turntable frame 0 rendered from the checkpoint at each step; the final "
                                        "step is saved as progress/final.png",
        run=run_meta(res))))
    return f"hero test {fe['psnr_mean']:.2f} dB, turntable mean {np.mean(ps):.2f} dB -> hero/"


STAGES = dict(A=stage_A, B=stage_B, C=stage_C, D=stage_D, E=stage_E, F=stage_F, hero=stage_hero)
