"""Experiments A, B, C, D, hero (and E, see README: not implemented) of s4/ep03 (SPEC.md).  Run through run_all.py.

A run = one trained model.  Its cache key is the full run spec (JSON) plus the sha256 of scene.py, field.py and render3.py, so
runs shared between experiments (A(c) = B(i); B(iii) = C(N=120, lam=0)) are trained once.  Training-loop wall clock
(`train_wall_s`) counts only the step itself (torch.cuda.synchronize() before and after every step); evaluation and saving are
excluded.
"""
import csv
import hashlib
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
from PIL import Image

import field as F
import render3 as R
import scene as SC

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2)
CODE_FILES = ("scene.py", "field.py", "render3.py")
TRAIN = dict(lr=1e-2, betas=(0.9, 0.99), eps=1e-15, mlp_weight_decay=1e-6, batch_rays=4096, precision="bf16")
DEPTH_VMIN, DEPTH_VMAX = 0.5, 100.0  # log colour scale of every depth png


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hashes():
    return {fn: sha256_file(os.path.join(HERE, fn)) for fn in CODE_FILES}


def rjson(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def wcsv(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] if isinstance(r, dict) else r[i] for i, c in enumerate(cols)])


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(v):
    return "" if v is None else (repr(float(v)) if isinstance(v, (float, np.floating)) else v)


# ----------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, out, smoke=False, fresh=False, force_runs=(), steps=10000, proto=False, data_dir=None):
        self.out = os.path.abspath(out)
        self.smoke, self.fresh, self.force_runs = smoke, fresh, set(force_runs)
        self.steps = steps
        self.proto = proto
        self.data = os.path.abspath(data_dir or os.path.join(HERE, "data"))
        self.data512 = os.path.join(HERE, "data512_smoke" if smoke else "data512")
        os.makedirs(self.out, exist_ok=True)
        self.logf = os.path.join(self.out, "run_log.txt")
        self.n_seeds = 2 if smoke else 3
        self.seeds = SEEDS[:self.n_seeds]
        self.probe_stride = 4 if smoke else 1
        self._tests = {}

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    @property
    def eval_every(self):
        return max(1, self.steps // 20)


def ensure_data(ctx):
    for root, res in ((ctx.data, 256),):
        if not os.path.exists(os.path.join(root, "test.npz")):
            ctx.log(f"rendering GT data {res} -> {root}")
            SC.make_dataset(root, res, log=ctx.log)
    return "data/ ok"


# ----------------------------------------------------------------------------- run specs
def make_spec(ctx, mapping, kind, seed, lam=0.0, n_views=120, res=256, anneal_steps=None, **kw):
    cfg = dict(mapping=mapping, kind=kind, precision=TRAIN["precision"])
    if kind == "single":
        cfg["S"] = kw.get("S", 64)
        name = f"{mapping}_single_S{cfg['S']}_s{seed}"
    elif kind == "cf":
        cfg.update(S_c=32, S_f_new=64)
        name = f"{mapping}_cf_s{seed}"
    else:
        cfg.update(S_p0=32, S_p1=32, S_nerf=kw.get("S_nerf", 16))
        name = f"{mapping}_prop{cfg['S_nerf']}_lam{lam:g}_N{n_views}_s{seed}"
    if res != 256:
        name += f"_r{res}"
    spec = dict(name=name, cfg=cfg, lam=lam, n_views=n_views, seed=seed, steps=ctx.steps, res=res,
                eval_every=ctx.eval_every, **{k: v for k, v in TRAIN.items()},
                probe_stride=ctx.probe_stride, capacity=kind == "single", save_model=seed == 0)
    if anneal_steps is not None:
        # SPEC 11 (2026-12-11 amendment): gamma schedule finishes after `anneal_steps` steps.  The field exists ONLY in amended specs
        # (original specs must stay byte-identical so their cache keys do not change); the name suffix keeps run directories apart.
        assert kind == "prop", "anneal_steps only makes sense for the proposal variants"
        spec["name"] += f"_an{int(anneal_steps)}"
        spec["anneal_steps"] = int(anneal_steps)
    return spec


def step_gamma(spec, step):
    """Annealing exponent used at training step `step` (1-based).  Original: Eq. 18 with r = (step-1)/total_steps.
    Amended (spec has `anneal_steps`, SPEC 11): r = min(step-1, anneal_steps)/anneal_steps."""
    if spec["cfg"]["kind"] != "prop":
        return 1.0
    an = spec.get("anneal_steps")
    if an:
        return R.anneal_gamma(min(step - 1, an), an)
    return R.anneal_gamma(step - 1, spec["steps"])


def run_key(spec):
    return json.loads(json.dumps(dict(spec=spec, code=code_hashes())))


def cache_status(ctx, spec):
    """'cached' if train_run would re-use the finished run, else 'train' (same test as train_run; reads result.json only)."""
    res_path = os.path.join(run_dir(ctx, spec), "result.json")
    if not ctx.fresh and spec["name"] not in ctx.force_runs and os.path.exists(res_path) and rjson(res_path).get("key") == run_key(spec):
        return "cached"
    return "train"


def fps_subset(train_np, n, start=0):
    """Farthest-point sampling on the 6-D vector (camera position, 0.9 x unit view direction); returns (chosen, rule note)."""
    c2w = train_np["c2w"]
    pos = c2w[:, :3, 3]
    fwd = -c2w[:, :3, 2]
    X = np.concatenate([pos, 0.9 * fwd], 1)
    inward = train_np["inward"]
    order = [start]
    dmin = np.linalg.norm(X - X[start], axis=1)
    while len(order) < len(X):
        j = int(np.argmax(dmin))
        order.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[j], axis=1))
    chosen = order[:n]
    note = "FPS order from view 0; first n taken"
    extra = [j for j in order[n:] if not inward[j]]
    while sum(not inward[j] for j in chosen) < 2:
        drop = [j for j in reversed(chosen) if inward[j] and j != start][0]
        add = extra.pop(0)
        chosen[chosen.index(drop)] = add
        note += f"; replaced inward view {drop} by outward view {add} from later in the FPS sequence"
    return sorted(chosen), note, order


def train_indices(ctx, n_views):
    if n_views >= 120:
        return None
    z = np.load(os.path.join(ctx.data, "train.npz"))
    return fps_subset(z, n_views)[0]


def curve_view_ids(inward):
    """12 fixed curve views: first 8 inward and first 4 outward test views."""
    ins = [i for i in range(len(inward)) if inward[i]][:8]
    outs = [i for i in range(len(inward)) if not inward[i]][:4]
    return ins + outs


def recon_view_ids(inward):
    ins = [i for i in range(len(inward)) if inward[i]]
    outs = [i for i in range(len(inward)) if not inward[i]]
    return [ins[1], ins[len(ins) // 2], outs[0], outs[len(outs) // 2]]


def make_optimizer(model, tr):
    dec, nodec = [], []
    for p in model.mlp_parameters():
        (dec if p.dim() == 2 else nodec).append(p)
    groups = [dict(params=dec, weight_decay=tr["mlp_weight_decay"]), dict(params=nodec, weight_decay=0.0),
              dict(params=model.enc_parameters(), weight_decay=0.0)]
    groups = [g for g in groups if len(g["params"])]
    return torch.optim.Adam(groups, lr=tr["lr"], betas=tuple(tr["betas"]), eps=tr["eps"])


def env_info():
    return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
                numpy=np.__version__, os=platform.platform(), precision="bf16 autocast for the MLPs; hash table and trilinear "
                "interpolation in fp32; torch.compile not used (no triton on Windows)")


def get_test(ctx, res=256):
    key = ("test", res)
    if key not in ctx._tests:
        root = ctx.data if res == 256 else ctx.data512
        ctx._tests[key] = R.Data(root, "test", torch.device("cuda"))
    return ctx._tests[key]


def run_dir(ctx, spec):
    return os.path.join(ctx.out, "runs", spec["name"])


def train_run(ctx, spec):
    d = run_dir(ctx, spec)
    res_path = os.path.join(d, "result.json")
    key = run_key(spec)
    if not ctx.fresh and spec["name"] not in ctx.force_runs and os.path.exists(res_path):
        old = rjson(res_path)
        if old.get("key") == key:
            ctx.log(f"[cache] {spec['name']}: final PSNR {old['final']['psnr_all']:.3f} dB")
            return old
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    root = ctx.data if spec["res"] == 256 else ctx.data512
    idx = train_indices(ctx, spec["n_views"])
    train = R.Data(root, "train", dev, idx)
    test_full = get_test(ctx, spec["res"])
    cids = curve_view_ids(test_full.inward)
    test_curve = R.Data(root, "test", dev, cids)
    model = R.Model(spec["cfg"]).to(dev)
    model.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(spec["res"]))
    opt = make_optimizer(model, spec)
    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + spec["seed"])
    steps, B, lam = spec["steps"], spec["batch_rays"], spec["lam"]
    is_prop = spec["cfg"]["kind"] == "prop"
    eval_steps = sorted(set(range(spec["eval_every"], steps + 1, spec["eval_every"])) | {steps})
    viol_steps = sorted({max(1, round(steps * f)) for f in (0.04, 0.2, 1.0)})
    hist_steps = sorted({0, max(1, round(steps * 0.04)), steps})
    vgen = torch.Generator(device=dev)
    vgen.manual_seed(12345)
    vo, vd, _ = train.sample(2048, vgen)
    hray = None
    if is_prop:
        pix = torch.tensor([train.H // 2], device=dev), torch.tensor([train.W // 2], device=dev)
        ho, hd = train.rays(torch.zeros(1, dtype=torch.long, device=dev), pix[0], pix[1])
        hray = (ho[0], hd[0])
    viol, hist, evals, step_ms = [], [], [], []
    wall = 0.0
    peak = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ctx.log(f"[run] {spec['name']}: views={train.n} B={B} steps={steps} lam={lam} {spec['cfg']}  params={model.n_params()}")

    def record_hist(step):
        h = R.histograms_for_ray(model, *hray)
        for which, (e, w) in h.items():
            hist.append(dict(step=step, which=which, e=e.tolist(), w=w.tolist()))

    if is_prop and 0 in hist_steps:
        record_hist(0)
    loss_v = float("nan")
    for step in range(1, steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o, dr, tgt = train.sample(B, gen)
        bg = torch.rand(B, 3, device=dev, generator=gen)
        gamma = step_gamma(spec, step) if is_prop else 1.0
        out = model(o, dr, gen, True, gamma)
        loss, parts, _, _ = R.compute_loss(out, tgt, bg, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        wall += dt
        step_ms.append(dt * 1000)
        if step in eval_steps or step in viol_steps or step in hist_steps:
            peak = max(peak, torch.cuda.max_memory_allocated())
            loss_v = loss.item()
            if not math.isfinite(loss_v):
                raise RuntimeError(f"{spec['name']}: non-finite loss at step {step}")
            if is_prop and step in viol_steps:
                for r_ in R.violation_stats(model, vo, vd):
                    viol.append(dict(step=step, **r_))
            if is_prop and step in hist_steps and step != 0:
                record_hist(step)
            if step in eval_steps and step != steps:
                te = time.perf_counter()
                ev = R.evaluate(model, test_curve)
                ev.update(step=step, train_wall_s=wall, train_loss=loss_v, eval_s=time.perf_counter() - te)
                evals.append(ev)
                ctx.log(f"  {spec['name']} step {step:5d} wall {wall:7.1f}s loss {loss_v:.4f} PSNR {ev['psnr_all']:.2f} "
                        f"fg {ev['psnr_fg']:.2f} bg {ev['psnr_bg']:.2f}")
            torch.cuda.reset_peak_memory_stats()
    peak = max(peak, torch.cuda.max_memory_allocated())
    lo, hi = (500, 1500) if steps >= 1500 else (steps // 3, steps)
    ms = float(np.median(step_ms[lo:hi]))
    te = time.perf_counter()
    ev = R.evaluate(model, test_curve)
    ev.update(step=steps, train_wall_s=wall, train_loss=loss_v, eval_s=time.perf_counter() - te)
    evals.append(ev)
    t1 = time.perf_counter()
    final = R.evaluate(model, test_full)
    probe = None if spec.get("no_probe") else R.floater_probe(model, test_full, stride=spec["probe_stride"])
    cap = R.capacity_probe(model, test_full) if spec["capacity"] else None
    multires = None
    if spec.get("multires"):  # experiment E: the same test poses rendered at lower resolutions (focal scaled, rdot enlarged)
        multires = {}
        for r_ in spec["multires"]:
            model.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(r_))
            multires[str(r_)] = R.evaluate(model, R.Data(os.path.join(HERE, "data_E", f"res{r_}"), "test", dev))
        model.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(spec["res"]))
    post_s = time.perf_counter() - t1
    ctx.log(f"[done] {spec['name']}: final PSNR {final['psnr_all']:.3f} (fg {final['psnr_fg']:.2f} bg {final['psnr_bg']:.2f}) "
            f"F={(probe or {}).get('floater_front_mean', float('nan')):.4f}  {ms:.2f} ms/step  peak {peak / 2**20:.0f} MiB  wall {wall:.0f}s  eval+probe "
            f"{post_s:.0f}s")
    res = dict(key=key, name=spec["name"], spec=spec, env=env_info(), code_sha256=code_hashes(),
               finished=time.strftime("%Y-%m-%d %H:%M:%S"), n_train_views=train.n, train_view_indices=idx,
               params=model.n_params(), n_queries=model.n_queries(), ms_per_step=ms, peak_mem_mb=peak / 2 ** 20,
               train_wall_s=wall, post_s=post_s, multires=multires, curve_view_ids=cids, curve=evals, final=final, probe=probe, capacity=cap,
               violation=viol, hist=hist, hist_ray=dict(view=0, row=train.H // 2, col=train.W // 2) if is_prop else None,
               step_ms_median_window=[lo, hi])
    if spec["save_model"]:
        torch.save(model.state_dict(), os.path.join(d, "model.pt"))
    wjson(res_path, res)
    del model, opt, train
    torch.cuda.empty_cache()
    return res


def load_model(ctx, name):
    d = os.path.join(ctx.out, "runs", name)
    res = rjson(os.path.join(d, "result.json"))
    m = R.Model(res["spec"]["cfg"]).cuda()
    m.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cuda"))
    m.eval()
    return m, res


# ----------------------------------------------------------------------------- images
def depth_color(t, vmin=DEPTH_VMIN, vmax=DEPTH_VMAX):
    """log-scaled depth -> RGB (turbo-like 6-stop palette); NaN -> black (sky / no GT)."""
    t = np.asarray(t, dtype=np.float64)
    v = (np.log10(np.clip(t, vmin, vmax)) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
    stops = np.array([[48, 18, 59], [70, 107, 227], [27, 207, 212], [164, 252, 60], [251, 185, 56], [122, 4, 3]], dtype=np.float64) / 255
    x = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    img = stops[i] * (1 - f) + stops[i + 1] * f
    img[~np.isfinite(t)] = 0
    return SC.to_u8(img)


def save_recon(ctx, model, data, views, out_dir, prefix, gt_too=True):
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        for k in views:
            rgb, dep, far = R.render_view(model, data, k)
            Image.fromarray(SC.to_u8(rgb.view(data.H, data.W, 3).cpu().numpy())).save(os.path.join(out_dir, f"{prefix}_view{k}.png"))
            pred = torch.where(torch.isnan(dep["med"]), far, dep["med"]).view(data.H, data.W).cpu().numpy()
            gt = data.depth[k].cpu().numpy()
            pred = np.where(np.isfinite(gt), pred, np.nan)
            Image.fromarray(depth_color(pred)).save(os.path.join(out_dir, f"{prefix}_view{k}_depth.png"))
            if gt_too and not os.path.exists(os.path.join(out_dir, f"gt_view{k}.png")):
                Image.fromarray(SC.to_u8(data.imgs[k].cpu().numpy())).save(os.path.join(out_dir, f"gt_view{k}.png"))
                Image.fromarray(depth_color(gt)).save(os.path.join(out_dir, f"gt_view{k}_depth.png"))


# ----------------------------------------------------------------------------- A
FINAL_COLS_A = ["variant", "seed", "steps", "ms_per_step", "psnr_all", "psnr_fg", "psnr_bg", "fg_depth_rel_med",
                "fg_depth_rel_mean", "all_depth_rel_med", "floater_front_mean", "mass_behind", "sky_mass_near",
                "n_images_fg", "n_images_bg"]


def specs_A(ctx):
    return {v: [make_spec(ctx, v, "single", s) for s in ctx.seeds] for v in ("a", "b", "c")}


def run_variants(ctx, specs):
    return {v: [train_run(ctx, sp) for sp in lst] for v, lst in specs.items()}


def stage_A(ctx):
    specs = specs_A(ctx)
    res = run_variants(ctx, specs)
    out = os.path.join(ctx.out, "A")
    curves, finals, caps = [], [], []
    for v, lst in res.items():
        for r in lst:
            sd = r["spec"]["seed"]
            for e in r["curve"]:
                curves.append(dict(variant=v, seed=sd, step=e["step"], train_wall_s=e["train_wall_s"], psnr_all=e["psnr_all"],
                                   psnr_fg=e["psnr_fg"], psnr_bg=e["psnr_bg"], fg_depth_rel_med=e["fg_depth_rel_med"],
                                   n_images_fg=e["n_images_fg"]))
            f, p = r["final"], r["probe"]
            finals.append(dict(variant=v, seed=sd, steps=r["spec"]["steps"], ms_per_step=r["ms_per_step"], **{k: f[k] for k in (
                "psnr_all", "psnr_fg", "psnr_bg", "fg_depth_rel_med", "fg_depth_rel_mean", "all_depth_rel_med")},
                floater_front_mean=p["floater_front_mean"], mass_behind=p["mass_behind"], sky_mass_near=p["sky_mass_near"],
                n_images_fg=f["n_images_fg"], n_images_bg=f["n_images_bg"]))
            for c in r["capacity"]:
                caps.append(dict(variant=v, seed=sd, **c))
    wcsv(os.path.join(out, "curves.csv"), ["variant", "seed", "step", "train_wall_s", "psnr_all", "psnr_fg", "psnr_bg",
                                            "fg_depth_rel_med", "n_images_fg"], curves)
    wcsv(os.path.join(out, "final.csv"), FINAL_COLS_A, finals)
    wcsv(os.path.join(out, "capacity.csv"), ["variant", "seed", "region", "weight_share", "cells_finest", "cells_per_unit_vol",
                                              "table_slots_touched_frac"], caps)
    test = get_test(ctx)
    rv = recon_view_ids(test.inward)
    for v in res:
        m, _ = load_model(ctx, res[v][0]["name"])
        save_recon(ctx, m, test, rv, os.path.join(out, "recon"), v)
        del m
    r0 = res["c"][0]
    wjson(os.path.join(out, "meta.json"), dict(
        gpu=r0["env"]["gpu"], torch=r0["env"]["torch"], n_samples=64, steps=r0["spec"]["steps"], batch_rays=r0["spec"]["batch_rays"],
        resolution=256, seeds=list(ctx.seeds), recon_views=rv, curve_views=r0["curve_view_ids"], depth_vmin=DEPTH_VMIN,
        depth_vmax=DEPTH_VMAX, depth_scale="log10, palette in experiments.depth_color; NaN (no GT surface) = black",
        params={v: res[v][0]["params"] for v in res}, runs={v: [r["name"] for r in res[v]] for v in res},
        capacity_volume="volume_u = #(128^3 voxels of u-space with any probe sample of the region) x (2/128)^3"))
    return "; ".join(f"{v} {np.mean([r['final']['psnr_all'] for r in res[v]]):.2f} dB ({np.mean([r['ms_per_step'] for r in res[v]]):.1f} ms/step)"
                     for v in res)


# ----------------------------------------------------------------------------- B
def specs_B(ctx):
    return {"i": [make_spec(ctx, "c", "single", s) for s in ctx.seeds],
            "ii": [make_spec(ctx, "c", "cf", s) for s in ctx.seeds],
            "iii": [make_spec(ctx, "c", "prop", s, S_nerf=16) for s in ctx.seeds],
            "iii_prime": [make_spec(ctx, "c", "prop", s, S_nerf=32) for s in ctx.seeds]}


AMEND_STEPS = 2500  # SPEC 11: gamma finishes after 2 500 steps (fixed, not scaled with the total step count)


def specs_B_amend(ctx):
    """SPEC 11.2: (i), (ii) are the ORIGINAL runs (cache); (iii), (iii') are retrained with anneal_steps = 2500."""
    sp = specs_B(ctx)
    return {"i": sp["i"], "ii": sp["ii"],
            "iii": [make_spec(ctx, "c", "prop", s, S_nerf=16, anneal_steps=AMEND_STEPS) for s in ctx.seeds],
            "iii_prime": [make_spec(ctx, "c", "prop", s, S_nerf=32, anneal_steps=AMEND_STEPS) for s in ctx.seeds]}


def assert_orig_cached(ctx, specs):
    """Amendment safety: runs without anneal_steps must come from the cache; train_run would rmtree and retrain them otherwise."""
    bad = [sp["name"] for lst in specs.values() for sp in lst if "anneal_steps" not in sp and cache_status(ctx, sp) != "cached"]
    if bad:
        raise RuntimeError(f"original runs not found in cache (refusing to retrain / overwrite them): {bad}")


def stage_B(ctx, specs=None, out_name="B"):
    import summarize
    amend = specs is not None
    specs = specs if amend else specs_B(ctx)
    if amend:
        assert_orig_cached(ctx, specs)
    res = run_variants(ctx, specs)
    out = os.path.join(ctx.out, out_name)
    curves, finals, viol, hist = [], [], [], []
    for v, lst in res.items():
        for r in lst:
            sd = r["spec"]["seed"]
            for e in r["curve"]:
                curves.append(dict(variant=v, seed=sd, step=e["step"], train_wall_s=e["train_wall_s"], psnr_all=e["psnr_all"],
                                   psnr_fg=e["psnr_fg"], psnr_bg=e["psnr_bg"]))
            f = r["final"]
            finals.append(dict(variant=v, seed=sd, steps=r["spec"]["steps"], ms_per_step=r["ms_per_step"], peak_mem_mb=r["peak_mem_mb"],
                               params_big=r["params"]["big"] * (2 if v == "ii" else 1), params_cheap=r["params"]["cheap"],
                               psnr_all=f["psnr_all"], psnr_fg=f["psnr_fg"], psnr_bg=f["psnr_bg"],
                               n_queries_cheap=r["n_queries"]["cheap"], n_queries_big=r["n_queries"]["big"]))
            for x in r["violation"]:
                viol.append(dict(variant=v, seed=sd, step=x["step"], stage_k=x["stage_k"], viol_mass=fmt(x["viol_mass"]),
                                 viol_frac=x["viol_frac"]))
            if v == "iii" and sd == 0:
                for h in r["hist"]:
                    e = np.array(h["e"])
                    w = np.array(h["w"])
                    for i in range(len(w)):
                        hist.append(dict(step=h["step"], which=h["which"], s_lo=e[i], s_hi=e[i + 1], w=w[i],
                                         w_density=w[i] / max(e[i + 1] - e[i], 1e-30)))
    wcsv(os.path.join(out, "curves.csv"), ["variant", "seed", "step", "train_wall_s", "psnr_all", "psnr_fg", "psnr_bg"], curves)
    wcsv(os.path.join(out, "final.csv"), ["variant", "seed", "steps", "ms_per_step", "peak_mem_mb", "params_big", "params_cheap",
                                           "psnr_all", "psnr_fg", "psnr_bg", "n_queries_cheap", "n_queries_big"], finals)
    wcsv(os.path.join(out, "violation.csv"), ["variant", "seed", "step", "stage_k", "viol_mass", "viol_frac"], viol)
    wcsv(os.path.join(out, "hist_ray.csv"), ["step", "which", "s_lo", "s_hi", "w", "w_density"], hist)
    summarize.write_speedup(out)
    test = get_test(ctx)
    rv = recon_view_ids(test.inward)
    for v in res:
        m, _ = load_model(ctx, res[v][0]["name"])
        save_recon(ctx, m, test, rv, os.path.join(out, "recon"), v)
        del m
    r3 = res["iii"][0]
    wjson(os.path.join(out, "meta.json"), dict(
        gpu=r3["env"]["gpu"], torch=r3["env"]["torch"], steps=r3["spec"]["steps"], batch_rays=r3["spec"]["batch_rays"], resolution=256,
        n_samples={"i": dict(cheap=0, big=64), "ii": dict(cheap=0, big=128), "iii": dict(cheap=64, big=16),
                   "iii_prime": dict(cheap=64, big=32), "prop": 32, "nerf": 16},
        viol_steps=sorted({x["step"] for x in r3["violation"]}), viol_rays="2048 training rays (generator seed 12345)",
        hist_ray=r3["hist_ray"], recon_views=rv, curve_views=r3["curve_view_ids"], seeds=list(ctx.seeds),
        runs={v: [r["name"] for r in res[v]] for v in res},
        **({"anneal_steps": r3["spec"]["anneal_steps"], "amendment": "SPEC 11 (2026-12-11); (i), (ii) rows are the original runs"}
           if amend else {})))
    return "; ".join(f"{v} {np.mean([r['final']['psnr_all'] for r in res[v]]):.2f} dB ({np.mean([r['ms_per_step'] for r in res[v]]):.1f} ms)"
                     for v in res)


# ----------------------------------------------------------------------------- C
C_LAMS = (0.0, 0.01, 0.1)
C_NS = (10, 120)


def specs_C(ctx):
    return {(n, lam): [make_spec(ctx, "c", "prop", s, lam=lam, n_views=n, S_nerf=16) for s in ctx.seeds]
            for n in C_NS for lam in C_LAMS}


@torch.no_grad()
def floater_map(model, data, k, stride=4):
    """front mass F per pixel (stride grid) of test view k; NaN where there is no GT surface."""
    ii, jj = torch.meshgrid(torch.arange(0, data.H, stride, device=data.dev), torch.arange(0, data.W, stride, device=data.dev),
                            indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    o, d = data.rays(torch.full_like(ii, k), ii, jj)
    tg = data.depth[k][ii, jj]
    Fm = torch.full_like(tg, float("nan"))
    for s in range(0, o.shape[0], 4096):
        w, tm, _, _ = R.probe_weights(model, o[s:s + 4096], d[s:s + 4096])
        t = tg[s:s + 4096]
        ts = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
        f = (w * (tm < ts[:, None] - R.floater_X(ts)[:, None])).sum(-1)
        Fm[s:s + 4096] = torch.where(torch.isfinite(t), f, torch.full_like(f, float("nan")))
    return Fm, ii, jj


def specs_C_amend(ctx):
    """SPEC 11.2: all six settings with anneal_steps = 2 500; (N=120, lam=0) is the same run as B_amend's (iii)."""
    return {(n, lam): [make_spec(ctx, "c", "prop", s, lam=lam, n_views=n, S_nerf=16, anneal_steps=AMEND_STEPS) for s in ctx.seeds]
            for n in C_NS for lam in C_LAMS}


def stage_C(ctx, specs=None, out_name="C"):
    amend = specs is not None
    specs = specs if amend else specs_C(ctx)
    res = run_variants(ctx, {f"N{n}_lam{lam:g}": lst for (n, lam), lst in specs.items()})
    out = os.path.join(ctx.out, out_name)
    cols = ["n_views", "lam", "seed", "psnr_all", "psnr_fg", "psnr_bg", "fg_depth_rel_med", "floater_front_mean", "floater_front_p90",
            "mass_behind", "sky_mass_near", "dist15_mean", "s_std_mean"]
    finals, curves = [], []
    for key, lst in res.items():
        for r in lst:
            sp = r["spec"]
            f, p = r["final"], r["probe"]
            finals.append(dict(n_views=sp["n_views"], lam=sp["lam"], seed=sp["seed"], psnr_all=f["psnr_all"], psnr_fg=f["psnr_fg"],
                               psnr_bg=f["psnr_bg"], fg_depth_rel_med=f["fg_depth_rel_med"], **{k: p[k] for k in cols[7:]}))
            for e in r["curve"]:
                curves.append(dict(n_views=sp["n_views"], lam=sp["lam"], seed=sp["seed"], step=e["step"], train_wall_s=e["train_wall_s"],
                                   psnr_all=e["psnr_all"], psnr_fg=e["psnr_fg"], psnr_bg=e["psnr_bg"]))
    wcsv(os.path.join(out, "final.csv"), cols, finals)
    wcsv(os.path.join(out, "curves.csv"), ["n_views", "lam", "seed", "step", "train_wall_s", "psnr_all", "psnr_fg", "psnr_bg"], curves)
    # views_10, rays, ray profiles, recon (post-hoc, seed 0 models)
    z = np.load(os.path.join(ctx.data, "train.npz"))
    sub, note, _ = fps_subset(z, 10)
    if amend:  # SPEC 11.4: the N = 10 subset is carried over from the original C, not re-selected
        old_v10 = os.path.join(ctx.out, "C", "views_10.json")
        if os.path.exists(old_v10):
            assert rjson(old_v10)["train_view_ids"] == sub, "N=10 subset differs from C/views_10.json"
    wjson(os.path.join(out, "views_10.json"), dict(train_view_ids=sub, n_outward=int((~z["inward"][sub]).sum()), rule=note,
                                                  vector="6-D: camera position and 0.9 x unit view direction, Euclidean FPS from view 0"))
    test = get_test(ctx)
    m10, _ = load_model(ctx, res["N10_lam0"][0]["name"])
    fmaps = {k: floater_map(m10, test, k) for k in range(test.n)}
    best = max(((float(torch.nan_to_num(fm, nan=-1).max()), k) for k, (fm, _, _) in fmaps.items()))
    kbest = best[1]
    fm, ii, jj = fmaps[kbest]
    a = int(torch.nan_to_num(fm, nan=-1).argmax())
    ray3 = dict(view=kbest, row=int(ii[a]), col=int(jj[a]), F=best[0])
    k0 = 0
    ids0 = test.ids[k0]
    fgm = (ids0 >= 1) & (ids0 <= 5)
    yy, xx = torch.meshgrid(torch.arange(test.H, device=test.dev), torch.arange(test.W, device=test.dev), indexing="ij")
    dist_c = ((yy - test.H / 2) ** 2 + (xx - test.W / 2) ** 2).float()
    a1 = int(torch.where(fgm & torch.isfinite(test.depth[k0]), dist_c, torch.full_like(dist_c, 1e9)).argmin())
    gm = (ids0 == 10) & torch.isfinite(test.depth[k0])
    a2 = int(torch.where(gm, (test.depth[k0] - 30.0).abs(), torch.full_like(dist_c, 1e9)).argmin())
    rays = dict(fg=dict(view=k0, row=a1 // test.W, col=a1 % test.W, t_star=float(test.depth[k0].reshape(-1)[a1])),
                ground_far=dict(view=k0, row=a2 // test.W, col=a2 % test.W, t_star=float(test.depth[k0].reshape(-1)[a2])),
                floater=ray3,
                rule=dict(fg="foreground pixel of test view 0 closest to the image centre",
                          ground_far="ground pixel of test view 0 whose GT distance is closest to 30",
                          floater="the surface pixel with the largest floater_front F (stride-4 grid, all 24 test views) of the "
                                  "N=10 lam=0 seed-0 model"))
    wjson(os.path.join(out, "rays.json"), rays)
    prof = []
    rv = recon_view_ids(test.inward)
    for (n, lam), lst in specs.items():
        m, r = load_model(ctx, lst[0]["name"]) if os.path.exists(os.path.join(ctx.out, "runs", lst[0]["name"], "model.pt")) else (None, None)
        if m is None:
            continue
        for nm, rr in (("fg", rays["fg"]), ("ground_far", rays["ground_far"]), ("floater", rays["floater"])):
            o, d = test.rays(torch.tensor([rr["view"]], device=test.dev), torch.tensor([rr["row"]], device=test.dev),
                             torch.tensor([rr["col"]], device=test.dev))
            w, tm, te, se = R.probe_weights(m, o, d)
            for i in range(w.shape[1]):
                prof.append(dict(n_views=n, lam=lam, ray=nm, s_lo=float(se[0, i]), s_hi=float(se[0, i + 1]), w=float(w[0, i]),
                                 t_mid=float(tm[0, i])))
        views = rv + ([kbest] if n == 10 else [])
        save_recon(ctx, m, test, views, os.path.join(out, "recon"), f"n{n}_lam{lam:g}")
        del m
    wcsv(os.path.join(out, "ray_profiles.csv"), ["n_views", "lam", "ray", "s_lo", "s_hi", "w", "t_mid"], prof)
    r0 = res["N120_lam0"][0]
    wjson(os.path.join(out, "meta.json"), dict(gpu=r0["env"]["gpu"], torch=r0["env"]["torch"], steps=r0["spec"]["steps"],
                                               batch_rays=r0["spec"]["batch_rays"], resolution=256, lams=list(C_LAMS), n_views=list(C_NS),
                                               seeds=list(ctx.seeds), recon_views=rv, floater_view_n10=kbest, probe_stride=ctx.probe_stride,
                                               runs={k: [r["name"] for r in lst] for k, lst in res.items()},
                                               **({"anneal_steps": r0["spec"]["anneal_steps"],
                                                   "amendment": "SPEC 11 (2026-12-11); floater ray re-selected on the amended N=10 lam=0 seed-0 model; "
                                                                "views_10 carried over from C/views_10.json"} if amend else {})))
    m = {k: np.mean([x["probe"]["floater_front_mean"] for x in lst]) for k, lst in res.items()}
    return "F mean: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items())


# ----------------------------------------------------------------------------- D (CPU)
def stage_D(ctx):
    out = os.path.join(ctx.out, "D")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    f64 = torch.float64
    sumdict = {}

    # ---- D1 contract
    xs = np.linspace(-6, 6, 29)
    rows = []
    for ix, x in enumerate(xs):
        for iy, y in enumerate(xs):
            c = R.contract(torch.tensor([x, y, 0.0], dtype=f64))
            rows.append(dict(ix=ix, iy=iy, x=x, y=y, cx=float(c[0]), cy=float(c[1])))
    wcsv(os.path.join(out, "contract_grid.csv"), ["ix", "iy", "x", "y", "cx", "cy"], rows)
    rs = sorted(set([0.25, 0.5, 1, 1.5, 2, 4, 10, 100, 1000] + list(np.logspace(-1, 3, 200))))
    prof = []
    dirs = torch.tensor(rng.normal(size=(len(rs), 3)), dtype=f64)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    for r, dv in zip(rs, dirs):
        cr = float(R.contract(r * dv).norm())
        prof.append(dict(r=r, contract_r=cr, disparity_check_abs_err=abs(2 - cr - 1 / r) if r > 1 else "",
                         identity_check_abs_err=abs(cr - r) if r <= 1 else ""))
    wcsv(os.path.join(out, "contract_profile.csv"), ["r", "contract_r", "disparity_check_abs_err", "identity_check_abs_err"], prof)
    err1 = max(p["identity_check_abs_err"] for p in prof if p["identity_check_abs_err"] != "")
    err2 = max(p["disparity_check_abs_err"] for p in prof if p["disparity_check_abs_err"] != "")
    jac = {}
    for side, r in (("inside", 1 - 1e-6), ("outside", 1 + 1e-6)):
        x0 = torch.tensor([r * 0.6, r * 0.0, r * 0.8], dtype=f64)
        J = torch.autograd.functional.jacobian(R.contract, x0)
        jac[side] = float((J - torch.eye(3, dtype=f64)).norm())
    xr = torch.tensor([1.7, 0.0, 0.0], dtype=f64)
    radial_num = float(torch.autograd.functional.jacobian(R.contract, xr)[0, 0])
    checks = dict(max_identity_err_r_le_1=err1, max_disparity_err_r_gt_1=err2, jacobian_frobenius_diff_from_identity=jac,
                  radial_derivative_at_r1p7_autodiff=radial_num, radial_derivative_at_r1p7_analytic=1 / 1.7 ** 2,
                  radial_derivative_abs_diff=abs(radial_num - 1 / 1.7 ** 2))
    contract_ok = bool(err1 <= 1e-9 and err2 <= 1e-9 and max(jac.values()) <= 1e-5)
    checks["D.contract_ok"] = contract_ok
    wjson(os.path.join(out, "contract_checks.json"), checks)
    sumdict["D.contract_ok"] = contract_ok

    # ---- D2 s-space
    n = 64
    s = (np.arange(n) + 0.5) / n
    t_s = R.s_to_t_disp(torch.tensor(s, dtype=f64)).numpy()
    t_lin = R.T_N + s * (R.T_F - R.T_N)
    rows = [dict(mode="s_linear_disparity", i=i, s=s[i], t=t_s[i], inv_t=1 / t_s[i]) for i in range(n)]
    rows += [dict(mode="t_linear", i=i, s=s[i], t=t_lin[i], inv_t=1 / t_lin[i]) for i in range(n)]
    wcsv(os.path.join(out, "s_space.csv"), ["mode", "i", "s", "t", "inv_t"], rows)
    gaps = 1 / t_s[:-1] - 1 / t_s[1:]
    unif = float(gaps.max() / gaps.min())
    fr = lambda t, c: float((t <= c).mean())
    s2 = dict(t_n=R.T_N, t_f=R.T_F, n=n, s_space_uniformity=unif,
              frac_t_le_1=fr(t_s, 1), frac_t_le_10=fr(t_s, 10), frac_t_le_100=fr(t_s, 100), max_t=float(t_s.max()),
              frac_t_le_1_tlinear=fr(t_lin, 1), frac_t_le_10_tlinear=fr(t_lin, 10), frac_t_le_100_tlinear=fr(t_lin, 100),
              max_t_tlinear=float(t_lin.max()),
              n_in_central_group_range_0p55_1p25=int(((t_s >= 0.55) & (t_s <= 1.25)).sum()),
              n_in_central_group_range_tlinear=int(((t_lin >= 0.55) & (t_lin <= 1.25)).sum()),
              n_t_gt_3p5=int((t_s > 3.5).sum()), n_t_gt_3p5_tlinear=int((t_lin > 3.5).sum()))
    s2["D.s_space"] = "disparity_uniform" if 0.999 <= unif <= 1.001 else "not_uniform"
    wjson(os.path.join(out, "s_space_summary.json"), s2)
    sumdict["D.s_space"] = s2["D.s_space"]

    # ---- D3 Kalman-like linearisation vs Monte-Carlo
    def make_cov(mu_dir, sig_r, sig_ax):
        a = mu_dir / np.linalg.norm(mu_dir)
        h = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        b = np.cross(a, h); b /= np.linalg.norm(b)
        c = np.cross(a, b)
        Q = np.stack([a, b, c], 1)
        return Q @ np.diag([sig_ax ** 2, sig_r ** 2, sig_r ** 2]) @ Q.T

    g = torch.Generator()
    g.manual_seed(0)
    k_rows = []
    for dname, dvec in (("x", np.array([1.0, 0, 0])), ("diag", np.ones(3) / math.sqrt(3))):
        for r_mu in (0.5, 1.0, 2.0, 10.0, 100.0):
            for eps in (0.01, 0.1, 0.3, 1.0):
                mu = torch.tensor(r_mu * dvec, dtype=f64)
                sr = eps * r_mu
                Sig = torch.tensor(make_cov(dvec, sr, 2 * sr), dtype=f64)
                J = torch.autograd.functional.jacobian(R.contract, mu)
                m_lin = R.contract(mu)
                C_lin = J @ Sig @ J.T
                L = torch.linalg.cholesky(Sig)
                z = torch.randn(1_000_000, 3, dtype=f64, generator=g)
                y = R.contract(mu + z @ L.T)
                m_mc = y.mean(0)
                C_mc = torch.cov(y.T)
                grp = y.view(10, 100_000, 3).mean(1)
                noise = float(torch.sqrt(grp.var(0, unbiased=True).sum() / 10))
                k_rows.append(dict(r_mu=r_mu, eps=eps, dir=dname, mean_err=float((m_lin - m_mc).norm()),
                                   cov_rel_err=float((C_lin - C_mc).norm() / C_mc.norm()), mean_err_noise_floor=noise,
                                   mc_mean_x=float(m_mc[0]), mc_mean_y=float(m_mc[1]), mc_mean_z=float(m_mc[2]),
                                   lin_mean_x=float(m_lin[0]), lin_mean_y=float(m_lin[1]), lin_mean_z=float(m_lin[2])))
    wcsv(os.path.join(out, "kalman.csv"), ["r_mu", "eps", "dir", "mean_err", "cov_rel_err", "mean_err_noise_floor", "mc_mean_x", "mc_mean_y",
                                           "mc_mean_z", "lin_mean_x", "lin_mean_y", "lin_mean_z"], k_rows)
    small = [r["cov_rel_err"] for r in k_rows if r["eps"] <= 0.1]
    large = [r["cov_rel_err"] for r in k_rows if r["eps"] == 1.0]
    worst = max(k_rows, key=lambda r: r["cov_rel_err"])
    ks = {"D.kalman_accurate_small": bool(max(small) <= 0.05), "D.kalman_visible_error_large": bool(max(large) > 0.25),
          "D.kalman_worst": dict(r_mu=worst["r_mu"], eps=worst["eps"], dir=worst["dir"], cov_rel_err=worst["cov_rel_err"]),
          "D.kalman_cov_err_small_max": max(small), "D.kalman_cov_err_large_max": max(large),
          "n_cases_mean_err_below_3x_noise": int(sum(r["mean_err"] < 3 * r["mean_err_noise_floor"] for r in k_rows)), "n_cases": len(k_rows)}
    wjson(os.path.join(out, "kalman_summary.json"), ks)
    sumdict.update({k: v for k, v in ks.items() if k.startswith("D.")})

    # ---- D4 Eq. 14 vs Eq. 15
    N = 4096
    eq_rows, dens, lit, dens_u, lit_u, e15s = [], [], [], [], [], []
    for k in range(1000):
        K = int(rng.integers(3, 17))
        e = np.concatenate([[0.0], np.sort(rng.uniform(size=K - 1)), [1.0]])
        w = rng.dirichlet(np.ones(K)) * rng.uniform(0.2, 1.0)
        e15s.append(R.eq15_numpy(e, w))
        dens.append(R.eq14_midpoint(e, w, N, True, True))
        lit.append(R.eq14_midpoint(e, w, N, False, True))
        dens_u.append(R.eq14_midpoint(e, w, N, True, False))
        lit_u.append(R.eq14_midpoint(e, w, N, False, False))
        eq_rows.append((k, K))
    dens, lit, dens_u, lit_u, e15s = (np.array(x) for x in (dens, lit, dens_u, lit_u, e15s))
    rel_d, rel_l = np.abs(dens - e15s) / e15s, np.abs(lit - e15s) / e15s
    rel_du, rel_lu = np.abs(dens_u - e15s) / e15s, np.abs(lit_u - e15s) / e15s
    wcsv(os.path.join(out, "eq15_check.csv"), ["k", "K", "eq15", "eq14_density", "eq14_literal", "eq14_density_uniformgrid",
                                                "eq14_literal_uniformgrid"],
         [dict(k=k, K=K, eq15=e15s[k], eq14_density=dens[k], eq14_literal=lit[k], eq14_density_uniformgrid=dens_u[k],
               eq14_literal_uniformgrid=lit_u[k]) for k, K in eq_rows])
    toy_e, toy_w = [0, 0.25, 0.5, 1.0], [0.2, 0.5, 0.3]
    toy = dict(eq15=R.eq15_numpy(toy_e, toy_w), eq14_density=R.eq14_midpoint(toy_e, toy_w, N, True),
               eq14_literal=R.eq14_midpoint(toy_e, toy_w, N, False))
    s4 = dict(n=1000, cells=N, grid_used_for_judgement="aligned: the 4096 midpoint cells are distributed over the intervals in "
              "proportion to their width, so no cell straddles a bin edge (see README deviations)",
              density_max_rel_err=float(rel_d.max()), density_median_rel_err=float(np.median(rel_d)),
              literal_median_rel_diff=float(np.median(rel_l)), toy=toy,
              uniform_grid_not_used_for_judgement=dict(density_max_rel_err=float(rel_du.max()),
                                                       density_median_rel_err=float(np.median(rel_du)),
                                                       literal_median_rel_diff=float(np.median(rel_lu)),
                                                       n_cases_density_rel_err_gt_1e3=int((rel_du > 1e-3).sum())))
    s4["D.eq15_ok"] = bool(s4["density_max_rel_err"] <= 1e-3 and s4["literal_median_rel_diff"] > 0.1)
    s4["D.eq15_toy_matches_facts"] = bool(abs(toy["eq15"] - 0.2766667) <= 1e-4 and abs(toy["eq14_density"] - 0.2767) <= 1e-4
                                          and abs(toy["eq14_literal"] - 0.0318) <= 1e-4)
    s4["D.eq15_max_rel_err"] = s4["density_max_rel_err"]
    s4["D.eq15_literal_median_rel_diff"] = s4["literal_median_rel_diff"]
    wjson(os.path.join(out, "eq15_summary.json"), s4)
    sumdict.update({k: s4[k] for k in s4 if k.startswith("D.")})

    # ---- D5 Eq. 12-13 toy
    def hist_from(points, edges):
        c = np.histogram(points, bins=edges)[0].astype(np.float64)
        return c / len(points)

    def trial(shared, nb=8):
        x = rng.uniform(size=20)
        xh = x.copy()
        if shared < 20:
            xh[rng.permutation(20)[:20 - shared]] = rng.uniform(size=20 - shared)
        e = np.concatenate([[0.0], np.sort(rng.uniform(size=nb - 1)), [1.0]])
        eh = np.concatenate([[0.0], np.sort(rng.uniform(size=nb - 1)), [1.0]])
        w, wh = hist_from(x, e), hist_from(xh, eh)
        bd = R.bound_bruteforce(eh, wh, e)
        return float((np.maximum(0, w - bd) ** 2 / (w + R.W_EPS)).sum())
    same = [trial(20) for _ in range(200)]
    part = [trial(16) for _ in range(200)]
    sens = {nb: float(np.mean([trial(16, nb) > 0 for _ in range(200)])) for nb in (4, 8, 16, 32)}
    s5 = dict(loss_same_points=same, loss_16_of_20=part, n_trials=200,
              not_judged_frac_positive_16of20_by_bins_per_histogram=sens,
              design="20 random points; NeRF and proposal histograms have 8 bins each (random edges); masses = point counts/20; "
                     "proposal built from the same 20 points or from 16 shared + 4 fresh points")
    s5["D.prop_toy_same_max_loss"] = float(max(same))
    s5["D.prop_toy_frac_positive_16of20"] = float(np.mean(np.array(part) > 0))
    s5["D.prop_toy_ok"] = bool(max(same) <= 1e-9 and np.mean(np.array(part) > 0) > 0.5)
    wjson(os.path.join(out, "prop_toy.json"), s5)
    sumdict.update({k: s5[k] for k in s5 if k.startswith("D.")})
    wjson(os.path.join(out, "D_summary.json"), sumdict)
    return (f"contract_ok={sumdict['D.contract_ok']} s_space={sumdict['D.s_space']} eq15_ok={sumdict['D.eq15_ok']} "
            f"(max rel err {sumdict['D.eq15_max_rel_err']:.2e}) kalman small={sumdict['D.kalman_accurate_small']} "
            f"large={sumdict['D.kalman_visible_error_large']} prop_toy_ok={sumdict['D.prop_toy_ok']}")


# ----------------------------------------------------------------------------- hero
@torch.no_grad()
def render_pose(model, c2w, H, W, focal, chunk=16384, bg=0.5):
    dev = torch.device("cuda")
    ii, jj = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    ii, jj = ii.reshape(-1).float(), jj.reshape(-1).float()
    M = torch.tensor(c2w, dtype=torch.float32, device=dev)
    d_all = SC.pixel_dirs(M, H, W, focal, ii + 0.5, jj + 0.5)
    o_all = M[:3, 3].expand_as(d_all)
    rgbs, deps = [], []
    for s in range(0, d_all.shape[0], chunk):
        out = model(o_all[s:s + chunk], d_all[s:s + chunk], train=False)
        rgb, acc = R.composite(out["nerf"], bg)
        dv = R.depth_variants(out["nerf"], acc)
        rgbs.append(rgb.clamp(0, 1))
        deps.append(torch.where(torch.isnan(dv["med"]), out["rp"].far, dv["med"]))
    return torch.cat(rgbs).view(H, W, 3).cpu().numpy(), torch.cat(deps).view(H, W).cpu().numpy()


def stage_hero(ctx):
    res_px = 128 if ctx.smoke else 512
    if not os.path.exists(os.path.join(ctx.data512, "test.npz")):
        ctx.log(f"rendering GT data {res_px} -> {ctx.data512}")
        SC.make_dataset(ctx.data512, res_px, log=ctx.log)
    steps = ctx.steps if ctx.smoke or ctx.proto else 20000
    sub = Ctx(ctx.out, ctx.smoke, ctx.fresh, ctx.force_runs, steps=steps, proto=ctx.proto)
    sub.n_seeds = 1
    sub.probe_stride = 8
    sp = make_spec(sub, "c", "prop", 0, lam=0.01, n_views=120, res=res_px, S_nerf=16)
    sp["capacity"] = False
    sp["eval_every"] = max(1, steps // 5)  # 512x512 evaluations are slow: 5 curve points only (not used by any judgement)
    r = train_run(sub, sp)
    model, _ = load_model(sub, sp["name"])
    out = os.path.join(ctx.out, "hero")
    n_frames = 6 if ctx.smoke else 150
    meta = dict(gpu=r["env"]["gpu"], torch=r["env"]["torch"], steps=steps, ms_per_step=r["ms_per_step"], train_wall_s=r["train_wall_s"],
                test_psnr_db=r["final"]["psnr_all"], resolution=res_px, depth_vmin=DEPTH_VMIN, depth_vmax=DEPTH_VMAX, spec=sp)
    scene = SC.Scene3(SC.SCENE3, torch.device("cuda"))
    focal = SC.focal_of(res_px)
    for tag, inward in (("turntable", True), ("turntable_out", False)):
        poses = SC.turntable_poses(n_frames, inward)
        d = os.path.join(out, tag)
        os.makedirs(d, exist_ok=True)
        ps = []
        for k, c2w in enumerate(poses):
            rgb, dep = render_pose(model, c2w, res_px, res_px, focal)
            g_rgb, g_t, _ = SC.render_view(scene, c2w, res_px, res_px, 2)
            ps.append(R.psnr_of(float(((rgb - g_rgb) ** 2).mean())))
            Image.fromarray(SC.to_u8(rgb)).save(os.path.join(d, f"rgb_{k:03d}.png"))
            Image.fromarray(SC.to_u8(g_rgb)).save(os.path.join(d, f"gt_{k:03d}.png"))
            Image.fromarray(depth_color(np.where(np.isfinite(g_t), dep, np.nan))).save(os.path.join(d, f"depth_{k:03d}.png"))
            Image.fromarray(depth_color(g_t)).save(os.path.join(d, f"gtdepth_{k:03d}.png"))
        meta[f"{tag}_psnr_db"] = float(np.mean(ps))
        wjson(os.path.join(d, "poses.json"), dict(c2w=poses.tolist(), inward=inward, elevation_deg=20.0, radius=SC.CAM_RADIUS,
                                                 psnr_per_frame=ps))
    wjson(os.path.join(out, "meta.json"), meta)
    return (f"test {meta['test_psnr_db']:.2f} dB, turntable {meta['turntable_psnr_db']:.2f}, out {meta['turntable_out_psnr_db']:.2f}; "
            f"{r['ms_per_step']:.1f} ms/step, wall {r['train_wall_s']:.0f}s")


def make_test_sets(ctx, res_list=(256, 128, 64), ss=4):
    """Test poses of the main data rendered at other resolutions with ss x ss supersampling (experiment E)."""
    z = np.load(os.path.join(ctx.data, "test.npz"))
    scene = SC.Scene3(SC.SCENE3, torch.device("cuda"))
    for r in res_list:
        d = os.path.join(HERE, "data_E", f"res{r}")
        if os.path.exists(os.path.join(d, "test.npz")):
            continue
        os.makedirs(d, exist_ok=True)
        rgbs, ts, ids = [], [], []
        for k in range(len(z["c2w"])):
            rgb, t, i = SC.render_view(scene, z["c2w"][k].astype(np.float64), r, r, ss)
            rgbs.append(SC.to_u8(rgb)); ts.append(t.astype(np.float32)); ids.append(i)
        np.savez_compressed(os.path.join(d, "test.npz"), rgb=np.stack(rgbs), depth=np.stack(ts), ids=np.stack(ids), c2w=z["c2w"],
                            inward=z["inward"], angle_to_origin_deg=z["angle_to_origin_deg"])
        wjson(os.path.join(d, "meta.json"), dict(res=r, focal=SC.focal_of(r), supersample=ss, scene=SC.SCENE3))
        ctx.log(f"[E] rendered test GT {r}x{r} ss={ss}")


def specs_E(ctx):
    out = {}
    for v in ("point", "ipe"):
        lst = []
        for s_ in ctx.seeds:
            sp = make_spec(ctx, "a", "single", s_)
            sp["cfg"]["field"] = f"freq_{v}"
            sp["name"] = f"E_{v}_s{s_}"
            sp.update(lr=5e-4, steps=max(1, round(ctx.steps * 0.8)), capacity=False, no_probe=True, multires=[256, 128, 64])
            sp["eval_every"] = max(1, sp["steps"] // 8)
            lst.append(sp)
        out[v] = lst
    return out


def stage_E(ctx):
    """Optional experiment E (SPEC 6): point PE vs IPE (our diagonal-Gaussian approximation) on a small frequency-encoding MLP."""
    make_test_sets(ctx)
    res = run_variants(ctx, specs_E(ctx))
    out = os.path.join(ctx.out, "E")
    rows = [dict(variant=v, seed=r["spec"]["seed"], res=int(k), psnr_all=m["psnr_all"]) for v, lst in res.items() for r in lst
            for k, m in r["multires"].items()]
    wcsv(os.path.join(out, "final.csv"), ["variant", "seed", "res", "psnr_all"], rows)
    dev = torch.device("cuda")
    rv = recon_view_ids(get_test(ctx).inward)[:2] + recon_view_ids(get_test(ctx).inward)[2:3]
    for v in res:
        m, _ = load_model(ctx, res[v][0]["name"])
        for r_ in (256, 64):
            m.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(r_))
            save_recon(ctx, m, R.Data(os.path.join(HERE, "data_E", f"res{r_}"), "test", dev), rv, os.path.join(out, "recon", f"res{r_}"), v)
    r0 = res["ipe"][0]
    wjson(os.path.join(out, "meta.json"), dict(gpu=r0["env"]["gpu"], torch=r0["env"]["torch"], steps=r0["spec"]["steps"], lr=r0["spec"]["lr"],
                                               batch_rays=r0["spec"]["batch_rays"], resolutions=[256, 128, 64], gt_supersample=4,
                                               params={v: res[v][0]["params"] for v in res}, recon_views=rv,
                                               rdot="1 / (sqrt(pi) * focal(res))"))
    g = {k: np.mean([m["psnr_all"] for r in res["ipe"] for kk, m in r["multires"].items() if kk == k]) -
         np.mean([m["psnr_all"] for r in res["point"] for kk, m in r["multires"].items() if kk == k]) for k in ("256", "128", "64")}
    return "IPE - point gain (dB): " + ", ".join(f"{k}px {v:+.2f}" for k, v in g.items())


def stage_proto(ctx):
    """Short prototype runs (1 seed each, ctx.steps steps, 20 evaluations) to measure ms/step, memory and eval cost; the
    projection to the formal run assumes 10 000 steps and 20 curve evaluations (every 500 steps) + final eval and probes."""
    sp = [make_spec(ctx, "a", "single", 0), make_spec(ctx, "b", "single", 0), make_spec(ctx, "c", "single", 0),
          make_spec(ctx, "c", "cf", 0), make_spec(ctx, "c", "prop", 0, S_nerf=16), make_spec(ctx, "c", "prop", 0, S_nerf=32),
          make_spec(ctx, "c", "prop", 0, lam=0.01, n_views=10, S_nerf=16)]
    rows = []
    for s_ in sp:
        r = train_run(ctx, s_)
        ev_s = float(np.mean([e["eval_s"] for e in r["curve"]]))
        proj = 10000 * r["ms_per_step"] / 1000 + 20 * ev_s + r["post_s"]
        rows.append(dict(name=r["name"], steps=s_["steps"], ms_per_step=r["ms_per_step"], peak_mem_mb=r["peak_mem_mb"],
                         eval_s_mean=ev_s, post_s=r["post_s"], psnr_all=r["final"]["psnr_all"], psnr_fg=r["final"]["psnr_fg"],
                         psnr_bg=r["final"]["psnr_bg"], floater_front_mean=r["probe"]["floater_front_mean"],
                         params=r["params"], projected_formal_run_s=proj, projected_train_s=10000 * r["ms_per_step"] / 1000))
        ctx.log(f"[proto] {r['name']}: {r['ms_per_step']:.1f} ms/step, projected formal run {proj / 60:.1f} min")
    wjson(os.path.join(ctx.out, "proto_runs.json"), rows)
    return "; ".join(f"{r['name']} {r['ms_per_step']:.1f}ms {r['projected_formal_run_s'] / 60:.1f}min" for r in rows)


STAGES = {"proto": stage_proto, "E": stage_E, "A": stage_A, "B": stage_B, "C": stage_C, "D": stage_D, "hero": stage_hero,
          "B_amend": lambda ctx: stage_B(ctx, specs_B_amend(ctx), "B_amend"),
          "C_amend": lambda ctx: stage_C(ctx, specs_C_amend(ctx), "C_amend")}


def spec_groups(ctx):
    """stage -> {label: [specs]} for the stages whose runs can be listed without a GPU (run_all.py --list)."""
    return {"A": specs_A(ctx), "B": specs_B(ctx), "C": {f"N{n}_lam{lam:g}": v for (n, lam), v in specs_C(ctx).items()},
            "B_amend": specs_B_amend(ctx), "C_amend": {f"N{n}_lam{lam:g}": v for (n, lam), v in specs_C_amend(ctx).items()}}
