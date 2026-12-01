"""Experiments A (encoding comparison), B (T sweep), C1/C2 (collision statistics),
C3 (loss-weighting / gradient-dominance test) and the "first k levels" demo.

Normally driven by run_all.py; every stage can also be called on its own:
    python experiments.py <stage> [--image ...] [--out ...] [--steps ...] ...
stages: lrsearch A B C1 C2 C3 levels
"""
import argparse
import csv
import json
import math
import os
import shutil
import time

import numpy as np
import torch

import ngp

HERE = os.path.dirname(os.path.abspath(__file__))

# Spec: recon steps {0,100,300,1000,3000,final}; animation sequence (seed 0) on top of that.
SPEC_RECON_STEPS = [0, 100, 300, 1000, 3000]
SEQ_STEPS = [0, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
LR_GRID = [1e-2, 1e-3, 1e-4]
HASH_LR = 1e-2  # paper Sec. 4

# crop boxes as fractions of the image (x0, y0, w, h); chosen on the 1024^2 poster:
#   crop  = small-text area (12 px .. 8 px lines, English)
#   crop2 = Mandelbrot boundary (upper bulb + filaments)
DEFAULT_CROPS = {
    "crop": dict(x0=520 / 1024, y0=296 / 1024, w=128 / 1024, h=128 / 1024,
                 desc="small text: 12 px down to 8 px lines (English)"),
    "crop2": dict(x0=286 / 1024, y0=30 / 1024, w=128 / 1024, h=128 / 1024,
                  desc="fractal edge: Mandelbrot upper bulb and filaments"),
}


# ----------------------------------------------------------------------------- shared setup
class Ctx:
    def __init__(self, args):
        self.args = args
        self.out = os.path.abspath(args.out)
        self.image = os.path.abspath(args.image)
        self.img = ngp.load_image(self.image)
        self.H, self.W, _ = self.img.shape
        self.image_sha = ngp.file_sha256(self.image)
        self.n_max = self.W // 2
        self.b, self.N_raw, self.N_naive, self.Ns = ngp.level_resolutions(16, self.n_max, 16)
        self.cache = os.path.join(self.out, "_cache", "runs")
        os.makedirs(self.cache, exist_ok=True)
        self.log_path = os.path.join(self.out, "run_log.txt")
        self.steps = args.steps
        self.batch_log2 = args.batch_log2
        ngp.set_determinism()

    def log(self, msg):
        print(msg, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def train_spec(self, seed, lr, steps=None, tag=""):
        return dict(seed=seed, steps=steps or self.steps, batch_log2=self.batch_log2, lr=lr,
                    image_sha=self.image_sha, tag=tag)

    def crops(self):
        cj = {}
        for k, c in DEFAULT_CROPS.items():
            override = getattr(self.args, k, None)
            if override:
                x0, y0, w, h = [int(v) for v in override.split(",")]
                cj[k] = dict(x0=x0, y0=y0, w=w, h=h, desc="user override")
            else:
                cj[k] = dict(x0=int(round(c["x0"] * self.W)), y0=int(round(c["y0"] * self.H)),
                             w=int(round(c["w"] * self.W)), h=int(round(c["h"] * self.H)), desc=c["desc"])
        return cj

    def common_meta(self):
        return dict(
            env=ngp.env_info(),
            image=dict(path=self.image, sha256=self.image_sha, H=self.H, W=self.W),
            encoding=dict(L=16, F=2, N_min=16, N_max=self.n_max, b=self.b,
                          N_l_raw_float=self.N_raw, N_l_naive_floor=self.N_naive, N_l_used=self.Ns,
                          N_l_rule="floor(N_min*b^l), snapped to the nearest integer when within 1e-6 "
                                   "(guards against 511.9999 -> 511)",
                          hash="h = ((x*1) XOR (y*2654435761)) mod 2^32 mod T  (Eq. 4, uint32 semantics; "
                               "int64 in PyTorch, verified by test_hash.py)",
                          dense_rule="level is 1:1 (index x + y*(N_l+1)) when (N_l+1)^2 <= T",
                          interpolation="bilinear, our own (4 corners, weights w and 1-w); no grid_sample",
                          coords="pixel centres ((i+0.5)/W, (j+0.5)/H) in [0,1]^2; x = column, y = row"),
            mlp=dict(hidden_layers_default=2, width_default=64, activation="ReLU",
                     output_layer="linear followed by sigmoid (our choice; paper does not state it "
                                  "for images)", init="Glorot/Xavier uniform weights, zero biases"),
            training=dict(optimizer="Adam", betas=[0.9, 0.99], eps=1e-15,
                          mlp_weight_l2=1e-6, l2_impl="Adam weight_decay=1e-6 on MLP weight matrices "
                          "only (coupled L2); no decay on biases or encoding tables",
                          table_init="U(-1e-4, 1e-4)", loss="L2 (mean squared error over RGB)",
                          steps=self.steps, batch=2 ** self.batch_log2, batch_log2=self.batch_log2,
                          batch_note="2^16 instead of the paper's 2^18 to fit the ~90 min GPU budget "
                                     "(2^18: 8x256 MLPs 45 ms/step, hash 15 ms/step on this GPU)"
                          if self.batch_log2 == 16 else "",
                          sampling="uniform random pixel indices (with replacement) each step, "
                                   "torch.Generator seeded with 10000+seed",
                          zero_grad_skip="not implemented: plain dense Adam updates every table row "
                                         "(the paper skips rows whose gradient is exactly 0, Sec. 4)",
                          lr_schedule="constant",
                          determinism="torch.use_deterministic_algorithms(True, warn_only=True), "
                                      "TF32 disabled, cudnn.benchmark off"),
            psnr=dict(definition="-10 log10(MSE) over the full-resolution image, all 3 channels, "
                                 "MAX = 1, float prediction vs float target (uint8/255)",
                      eval_every=100),
            wall_clock="wall_s = cumulative training time (CUDA-synchronised), excluding the full-image "
                       "evaluations and PNG writing",
        )


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_with_crops(src_png, dst_base, crops):
    """Copy a full PNG to dst_base.png and write dst_base_crop.png / _crop2.png."""
    from PIL import Image
    im = Image.open(src_png)
    os.makedirs(os.path.dirname(dst_base), exist_ok=True)
    im.save(dst_base + ".png")
    for k, c in crops.items():
        im.crop((c["x0"], c["y0"], c["x0"] + c["w"], c["y0"] + c["h"])).save(f"{dst_base}_{k}.png")


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


# ----------------------------------------------------------------------------- method table
def a_methods(ctx):
    """The experiment-A configurations (lr filled in later)."""
    # single dense grid: N = N_max, F chosen so its parameter count is closest to the hash T=2^18
    # model (the T=2^14 budget would force F=1, i.e. a scalar feature -> a 1-D colour curve).
    hash18 = ngp.GridEncoding(ctx.Ns, 2, log2T=18)
    target = hash18.n_rows * 2
    F_single = max(1, int(round(target / (ctx.Ns[-1] + 1) ** 2)))
    ms = [
        dict(name="none_2x64", kind="none", depth=2, width=64),
        dict(name="none_8x256", kind="none", depth=8, width=256),
        dict(name="freq_8x256", kind="freq", n_freq=10, depth=8, width=256),
        dict(name="dense_single", kind="dense_single", F=F_single, N=ctx.Ns[-1], depth=2, width=64),
        dict(name="dense_multi", kind="dense_multi", F=2, depth=2, width=64),
        dict(name="hash_T14", kind="hash", log2T=14, F=2, depth=2, width=64),
        dict(name="hash_T18", kind="hash", log2T=18, F=2, depth=2, width=64),
    ]
    for m in ms:
        m["Ns"] = ctx.Ns  # part of the cache key
    return ms, dict(F_single=F_single, matched_to="hash_T18 enc params", hash18_enc_params=target)


def baseline_names():
    return ["none_2x64", "none_8x256", "freq_8x256", "dense_single", "dense_multi"]


# ----------------------------------------------------------------------------- lr search
def stage_lrsearch(ctx):
    ms, _ = a_methods(ctx)
    steps = ctx.args.lr_search_steps
    rows, chosen = [], {}
    for m in ms:
        if m["name"] not in baseline_names():
            continue
        best = None
        for lr in LR_GRID:
            r = ngp.train_run(m, ctx.train_spec(0, lr, steps=steps, tag="lrsearch"), ctx.img, ctx.Ns,
                              ctx.cache, log=ctx.log)
            rows.append([m["name"], lr, steps, fmt(r["final_psnr_db"], 4)])
            if best is None or r["final_psnr_db"] > best[1]:
                best = (lr, r["final_psnr_db"])
        chosen[m["name"]] = best[0]
    write_csv(os.path.join(ctx.out, "A", "lr_search.csv"), ["method", "lr", "steps", "psnr_db"], rows)
    write_json(os.path.join(ctx.out, "A", "lr_chosen.json"),
               dict(chosen=chosen, grid=LR_GRID, seed=0, steps=steps,
                    rule="highest full-image PSNR after `steps` steps, seed 0"))
    ctx.log(f"lr search chosen: {chosen}")
    return chosen


def get_lrs(ctx):
    p = os.path.join(ctx.out, "A", "lr_chosen.json")
    chosen = read_json(p)["chosen"] if os.path.exists(p) else stage_lrsearch(ctx)
    lrs = dict(chosen)
    lrs["hash_T14"] = HASH_LR
    lrs["hash_T18"] = HASH_LR
    return lrs


def recon_steps(steps):
    s = set(x for x in SPEC_RECON_STEPS + SEQ_STEPS if x <= steps)
    s.add(steps)
    return sorted(s)


# ----------------------------------------------------------------------------- experiment A
def stage_A(ctx):
    ms, single_info = a_methods(ctx)
    lrs = get_lrs(ctx)
    seeds = ctx.args.seeds
    outA = os.path.join(ctx.out, "A")
    crops = ctx.crops()
    write_json(os.path.join(outA, "crop.json"),
               dict(boxes=crops, units="pixels, origin top-left, x = column, y = row",
                    files="{method}_step{N}_crop.png uses box 'crop'; {method}_step{N}_crop2.png uses "
                          "box 'crop2'"))
    gt_tmp = os.path.join(ctx.out, "_cache", "gt.png")
    ngp.save_png(ctx.img, gt_tmp)
    save_with_crops(gt_tmp, os.path.join(outA, "recon", "gt"), crops)
    curves, results = [], {}
    img_steps = recon_steps(ctx.steps)
    for m in ms:
        for seed in seeds:
            r = ngp.train_run(m, ctx.train_spec(seed, lrs[m["name"]]), ctx.img, ctx.Ns, ctx.cache,
                              image_steps=img_steps if seed == 0 else (),
                              save_model=(seed == 0 and m["kind"] == "hash"), log=ctx.log)
            results[(m["name"], seed)] = r
            for step, wall, p in r["curve"]:
                curves.append([m["name"], seed, step, fmt(wall, 4), fmt(p, 4)])
            if seed == 0:
                d = os.path.join(ctx.cache, r["key"])
                for s in img_steps:
                    save_with_crops(os.path.join(d, f"step{s}.png"),
                                    os.path.join(outA, "recon", f"{m['name']}_step{s}"), crops)
                save_with_crops(os.path.join(d, f"step{ctx.steps}.png"),
                                os.path.join(outA, "recon", f"{m['name']}_stepfinal"), crops)
    write_csv(os.path.join(outA, "curves.csv"), ["method", "seed", "step", "wall_s", "psnr_db"], curves)
    summ = []
    for m in ms:
        rs = [results[(m["name"], s)] for s in seeds]
        finals = np.array([r["final_psnr_db"] for r in rs])
        std = float(finals.std(ddof=1)) if len(finals) > 1 else 0.0
        summ.append([m["name"], rs[0]["mlp_params"], rs[0]["enc_params"], ctx.steps,
                     fmt(np.mean([r["ms_per_step"] for r in rs]), 4), fmt(finals.mean(), 4), fmt(std, 4)])
    write_csv(os.path.join(outA, "summary.csv"),
              ["method", "mlp_params", "enc_params", "steps", "ms_per_step_mean", "final_psnr_mean",
               "final_psnr_std"], summ)
    meta = ctx.common_meta()
    lr_search = read_json(os.path.join(outA, "lr_chosen.json"))
    meta.update(dict(
        experiment="A: encoding comparison",
        methods={m["name"]: {k: v for k, v in m.items() if k != "Ns"} for m in ms},
        dense_single=single_info,
        lr=lrs, lr_search=dict(lr_search, csv="A/lr_search.csv"),
        lr_note="hash methods use the paper's 1e-2 without search; baselines use the lr-search winner",
        seeds=seeds, std="sample standard deviation (ddof=1) over seeds",
        frequency_encoding="Eq. 1 per dimension, 10 frequencies, x mapped to [-1,1], sin/cos(2^k*pi*x), "
                           "k=0..9, no raw xy passthrough -> 40 inputs",
        no_encoding="MLP input (2x-1, 2y-1)",
        recon_steps=img_steps, recon_seed=0,
        run_keys={f"{n}_s{s}": r["key"] for (n, s), r in results.items()},
        hash_T14_seed0_model=os.path.join("_cache", "runs", results[("hash_T14", 0)]["key"], "model.pt"),
        per_run=[dict(method=n, seed=s, final_psnr_db=r["final_psnr_db"], ms_per_step=r["ms_per_step"],
                      wall_s=r["wall_s"]) for (n, s), r in results.items()],
    ))
    write_json(os.path.join(outA, "meta.json"), meta)
    ctx.log("A done")


# ----------------------------------------------------------------------------- experiment B
def stage_B(ctx):
    seeds = ctx.args.seeds_bc
    outB = os.path.join(ctx.out, "B")
    crops = ctx.crops()
    rows, curves, keys = [], [], {}
    for lt in [8, 10, 12, 14, 16, 18, 20]:
        cfg = dict(name=f"hash_T{lt}", kind="hash", log2T=lt, F=2, depth=2, width=64, Ns=ctx.Ns)
        for seed in seeds:
            r = ngp.train_run(cfg, ctx.train_spec(seed, HASH_LR), ctx.img, ctx.Ns, ctx.cache, log=ctx.log)
            keys[f"T{lt}_s{seed}"] = r["key"]
            rows.append([lt, seed, fmt(r["final_psnr_db"], 4), r["enc_params"], fmt(r["ms_per_step"], 4),
                         r["num_dense_levels"]])
            for step, wall, p in r["curve"]:
                curves.append([lt, seed, step, fmt(wall, 4), fmt(p, 4)])
            if seed == 0:
                save_with_crops(os.path.join(ctx.cache, r["key"], "final.png"),
                                os.path.join(outB, "recon", f"T{lt}"), crops)
    # spec file name is recon/T{log2T}_crop.png -> produced by save_with_crops (plus _crop2 and full)
    write_csv(os.path.join(outB, "sweep.csv"),
              ["log2T", "seed", "final_psnr_db", "enc_params", "ms_per_step", "num_dense_levels"], rows)
    write_csv(os.path.join(outB, "curves.csv"), ["log2T", "seed", "step", "wall_s", "psnr_db"], curves)
    meta = ctx.common_meta()
    meta.update(dict(experiment="B: hash table size sweep", log2T=[8, 10, 12, 14, 16, 18, 20],
                     seeds=seeds, lr=HASH_LR, run_keys=keys,
                     enc_params_rule="sum_l min((N_l+1)^2, T) * F",
                     reuse_note="runs whose full config equals an experiment-A run (hash_T14, hash_T18) are "
                                "the same cached run (identical config + seed => identical key)",
                     t20_note="with N_max=512 every level has (N_l+1)^2 <= 263169 < 2^20, so T=2^20 is fully "
                              "dense (same structure as A/dense_multi)",
                     crop_files="recon/T{log2T}.png (full, seed 0, final), _crop.png and _crop2.png "
                                "use A/crop.json boxes"))
    write_json(os.path.join(outB, "meta.json"), meta)
    ctx.log("B done")


# ----------------------------------------------------------------------------- experiment C1
def stage_C1(ctx):
    outC = os.path.join(ctx.out, "C")
    os.makedirs(outC, exist_ok=True)
    rows = []
    for hf in ["xor_prime", "linear"]:
        for lt in [10, 14, 18]:
            T = 2 ** lt
            for l, N in enumerate(ctx.Ns):
                g = torch.arange(N + 1, dtype=torch.int64)
                iy, ix = torch.meshgrid(g, g, indexing="ij")  # [row=y, col=x]
                nv = (N + 1) ** 2
                dense = nv <= T
                if dense:
                    slot = ix + iy * (N + 1)
                elif hf == "xor_prime":
                    slot = ngp.spatial_hash(ix, iy, T)
                else:
                    slot = ngp.linear_hash(ix, iy, N, T)
                flat = slot.reshape(-1)
                counts = torch.bincount(flat, minlength=T if not dense else nv)
                used = int((counts > 0).sum())
                per_vertex = counts[flat]
                coll = float((per_vertex > 1).float().mean())
                rows.append([hf, lt, l, N, nv, int(dense), used, f"{coll:.6f}", int(counts.max()),
                             f"{nv / used:.6f}"])
                np.save(os.path.join(outC, f"slot_map_level{l}_T{lt}_{hf}.npy"),
                        slot.numpy().astype(np.int32))
    write_csv(os.path.join(outC, "collision_by_level.csv"),
              ["hash_fn", "log2T", "level", "N_l", "num_vertices", "is_dense", "used_slots", "collision_rate",
               "max_per_slot", "mean_per_slot"], rows)
    ctx.log("C1 done")


# ----------------------------------------------------------------------------- experiment C2
def cell_slots(Ns, lt, hf, px, py):
    """px, py float [P] in [0,1] -> sorted 4-corner slots [P,L,4] and cell ids [P,L,2]."""
    T = 2 ** lt
    N_t = torch.tensor(Ns, dtype=torch.float32, device=px.device)
    Ni = torch.tensor(Ns, dtype=torch.int64, device=px.device)
    ix = torch.floor(px[:, None] * N_t).long()
    iy = torch.floor(py[:, None] * N_t).long()
    dxs = torch.tensor([0, 1, 0, 1], device=px.device)
    dys = torch.tensor([0, 0, 1, 1], device=px.device)
    cx = ix[..., None] + dxs
    cy = iy[..., None] + dys
    dense = ((Ni + 1) ** 2 <= T)[None, :, None]
    dense_idx = cx + cy * (Ni[None, :, None] + 1)
    if hf == "xor_prime":
        h = ngp.spatial_hash(cx, cy, T)
    else:
        h = ngp.linear_hash(cx, cy, Ni[None, :, None], T)
    slot = torch.where(dense, dense_idx, h)
    return torch.sort(slot, -1).values, torch.stack([ix, iy], -1)


def stage_C2(ctx):
    outC = os.path.join(ctx.out, "C")
    P = ctx.args.c2_pairs
    g = torch.Generator(device="cuda")
    g.manual_seed(0)
    HW = ctx.H * ctx.W
    a = torch.randint(0, HW, (P,), device="cuda", generator=g)
    b = torch.randint(0, HW, (P,), device="cuda", generator=g)
    # resample the (rare) identical pairs
    while True:
        same = a == b
        if not bool(same.any()):
            break
        b[same] = torch.randint(0, HW, (int(same.sum()),), device="cuda", generator=g)

    def to_xy(i):
        return ((i % ctx.W).float() + 0.5) / ctx.W, ((i // ctx.W).float() + 0.5) / ctx.H

    ax, ay = to_xy(a)
    bx, by = to_xy(b)
    out = {}
    stats = {}
    chunk = 2 ** 17
    for hf in ["xor_prime", "linear"]:
        for lt in [10, 14, 18]:
            ks = {"literal": [], "genuine": []}
            for i in range(0, P, chunk):
                sl = slice(i, i + chunk)
                sa, ca = cell_slots(ctx.Ns, lt, hf, ax[sl], ay[sl])
                sb, cb = cell_slots(ctx.Ns, lt, hf, bx[sl], by[sl])
                same_slots = (sa == sb).all(-1)  # [P,L]
                same_cell = (ca == cb).all(-1)
                ks["literal"].append(same_slots.sum(-1))
                ks["genuine"].append((same_slots & ~same_cell).sum(-1))
            for defn in ["literal", "genuine"]:
                k = torch.cat(ks[defn])
                hist = torch.bincount(k, minlength=17)[:17].cpu().tolist()
                out[(hf, defn, lt)] = hist
                stats[f"{hf}/{defn}/T{lt}"] = dict(
                    pairs_all_16_levels=hist[16],
                    pairs_zero_levels=hist[0],
                    mean_shared_levels=float(k.float().mean()),
                    max_shared_levels=int(k.max()))
    for hf in ["xor_prime", "linear"]:
        for defn in ["literal", "genuine"]:
            rows = []
            for lt in [10, 14, 18]:
                for n, c in enumerate(out[(hf, defn, lt)]):
                    rows.append([lt, n, c])
            name = "pair_shared_levels" if (hf, defn) == ("xor_prime", "literal") else \
                f"pair_shared_levels_{hf}_{defn}"
            write_csv(os.path.join(outC, name + ".csv"), ["log2T", "num_shared_levels", "count"], rows)
    write_json(os.path.join(outC, "C2_meta.json"), dict(
        pairs=P, sampling="two independent uniform random pixel indices per pair (torch.Generator seed 0), "
                          "identical pairs resampled; positions are pixel centres",
        definition_literal="a level counts as 'shared' when the sorted 4 corner slot ids of point A equal "
                           "those of point B (spec definition; includes the trivial case of both points "
                           "lying in the same grid cell, which is not a hash collision)",
        definition_genuine="same as literal, but levels where both points lie in the same cell are "
                           "excluded (= a real collision of different integer vertices)",
        main_file="pair_shared_levels.csv = xor_prime hash, literal definition",
        other_files=["pair_shared_levels_xor_prime_genuine.csv", "pair_shared_levels_linear_literal.csv",
                     "pair_shared_levels_linear_genuine.csv"],
        stats=stats))
    ctx.log("C2 done")


# ----------------------------------------------------------------------------- experiment C3
class GradProbe:
    """Per-vertex gradient bookkeeping for a few hashed slots (experiment C3).

    For a chosen (level l, slot s), the gradient that slot's table row receives in one step is
    sum over batch samples b and corners c that map to s of  w[b,l,c] * dLoss/dfeat[b,l,:].
    We group those terms by the integer vertex (cx, cy) they come from ("contributor") and record
        top_share = max_v ||g_v|| / sum_v ||g_v||      (L2 norm over the F=2 feature dims)
    plus the share coming from vertices in the important (right) half.
    """

    def __init__(self, enc, targets, every, Ns, half_x=0.5):
        self.enc, self.targets, self.every, self.Ns = enc, targets, every, Ns
        self.half_x = half_x
        self.records = []

    def active(self, step):
        return step % self.every == 0

    @torch.no_grad()
    def on_step(self, step, aux):
        g = aux["feat"].grad  # [B,L,F]
        for l, slots in self.targets.items():
            N = self.Ns[l]
            sl = aux["slot"][:, l, :]  # [B,4]
            for s in slots:
                b_idx, c_idx = torch.nonzero(sl == s, as_tuple=True)
                if b_idx.numel() == 0:
                    self.records.append((l, s, step, float("nan"), float("nan"), 0, -1))
                    continue
                vx = aux["cx"][b_idx, l, c_idx]
                vy = aux["cy"][b_idx, l, c_idx]
                vid = vx + vy * (N + 1)
                contrib = aux["wts"][b_idx, l, c_idx, None] * g[b_idx, l, :]
                uniq, inv = torch.unique(vid, return_inverse=True)
                acc = torch.zeros(uniq.numel(), g.shape[-1], device=g.device).index_add_(0, inv, contrib)
                norms = acc.norm(dim=-1)
                tot = norms.sum()
                ux = (uniq % (N + 1)).float() / N
                imp = ux >= self.half_x
                top = int(torch.argmax(norms))
                self.records.append((l, s, step, float(norms.max() / tot) if tot > 0 else float("nan"),
                                     float(norms[imp].sum() / tot) if tot > 0 else float("nan"),
                                     int(uniq.numel()), int(imp[top])))


def pick_probe_slots(ctx, lt, levels, per_level=4):
    """Deterministically pick hashed slots that hold vertices from both halves."""
    rng = np.random.default_rng(0)
    T = 2 ** lt
    out, info = {}, {}
    for l in levels:
        N = ctx.Ns[l]
        assert (N + 1) ** 2 > T, "probe level must be hashed"
        g = torch.arange(N + 1, dtype=torch.int64)
        iy, ix = torch.meshgrid(g, g, indexing="ij")
        slot = ngp.spatial_hash(ix, iy, T).reshape(-1).numpy()
        left = (ix.reshape(-1).numpy() / N) < 0.5
        n_left = np.bincount(slot[left], minlength=T)
        n_right = np.bincount(slot[~left], minlength=T)
        cand = np.nonzero((n_left > 0) & (n_right > 0))[0]
        pick = sorted(int(s) for s in rng.choice(cand, size=min(per_level, len(cand)), replace=False))
        out[l] = pick
        info[l] = dict(N_l=N, candidates=int(len(cand)),
                       slots={s: dict(left_vertices=int(n_left[s]), right_vertices=int(n_right[s])) for s in pick})
    return out, info


def stage_C3(ctx):
    outC = os.path.join(ctx.out, "C")
    lt = 12
    seeds = ctx.args.seeds_bc
    probe_levels = [8, 12, 15]
    targets, slot_info = pick_probe_slots(ctx, lt, probe_levels)
    W = ctx.W
    H = ctx.H
    right = torch.zeros(H, W, dtype=torch.bool)
    right[:, W // 2:] = True
    right_flat = right.reshape(-1).cuda()
    target = torch.from_numpy(ctx.img).cuda().view(-1, 3)
    coords = ngp.pixel_coords(H, W, "cuda")
    psnr_rows, share_rows, detail_rows = [], [], []
    keys = {}
    variants = {"uniform": None, "left_half_w0.01": lambda x: torch.where(x[:, 0] < 0.5, 0.01, 1.0)}
    for vname, wfn in variants.items():
        cfg = dict(name=f"C3_hash_T{lt}_{vname}", kind="hash", log2T=lt, F=2, depth=2, width=64,
                   Ns=ctx.Ns, weighting=vname, probe=dict(levels=probe_levels, every=ctx.args.probe_every))
        for seed in seeds:
            tr = ctx.train_spec(seed, HASH_LR, tag="C3")
            key = ngp.run_key(cfg, tr)
            d = os.path.join(ctx.cache, key)
            probe_path = os.path.join(d, "probe.json")
            if os.path.exists(probe_path) and os.path.exists(os.path.join(d, "model.pt")) \
                    and os.path.exists(os.path.join(d, "result.json")):
                recs = read_json(probe_path)
                ctx.log(f"  [cache] {cfg['name']} seed={seed}")
            else:
                torch.manual_seed(seed)
                probe = GradProbe(None, targets, ctx.args.probe_every, ctx.Ns)
                ngp.train_run(cfg, tr, ctx.img, ctx.Ns, ctx.cache, weight_fn=wfn, grad_probe=probe,
                              save_model=True, force=True, log=ctx.log)
                recs = probe.records
                write_json(probe_path, recs)
            keys[f"{vname}_s{seed}"] = key
            model = ngp.build_model(cfg, ctx.Ns).cuda()
            model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cuda"))
            pred = ngp.predict_full(model, coords, H, W).view(-1, 3)
            se = ((pred - target) ** 2).mean(-1)
            for region, m in [("important_right_half", right_flat), ("unimportant_left_half", ~right_flat),
                              ("full", torch.ones_like(right_flat))]:
                psnr_rows.append([vname, seed, region, fmt(ngp.psnr(float(se[m].mean())), 4)])
            for (l, s, step, top, imp_share, nv, top_imp) in recs:
                if seed == seeds[0]:
                    share_rows.append([vname, l, s, step, f"{top:.6f}"])
                detail_rows.append([vname, seed, l, s, step, f"{top:.6f}", f"{imp_share:.6f}", nv, top_imp])
            if seed == seeds[0]:
                ngp.save_png(pred.view(H, W, 3).cpu().numpy(), os.path.join(outC, "recon", f"C3_{vname}_s{seed}.png"))
    write_csv(os.path.join(outC, "weighted_psnr.csv"), ["variant", "seed", "region", "psnr_db"], psnr_rows)
    # control (not in the spec): same two weightings on a collision-free model (T=2^20 -> every level 1:1).
    # Any gain seen here comes from the shared MLP / optimiser, not from hash collisions.
    ctrl_rows = []
    for vname, wfn in variants.items():
        cfg = dict(name=f"C3ctrl_dense_T20_{vname}", kind="hash", log2T=20, F=2, depth=2, width=64,
                   Ns=ctx.Ns, weighting=vname)
        for seed in seeds:
            r = ngp.train_run(cfg, ctx.train_spec(seed, HASH_LR, tag="C3ctrl"), ctx.img, ctx.Ns, ctx.cache,
                              weight_fn=wfn, save_model=True, log=ctx.log)
            keys[f"ctrl_{vname}_s{seed}"] = r["key"]
            model = ngp.build_model(cfg, ctx.Ns).cuda()
            model.load_state_dict(torch.load(os.path.join(ctx.cache, r["key"], "model.pt"), map_location="cuda"))
            pred = ngp.predict_full(model, coords, H, W).view(-1, 3)
            se = ((pred - target) ** 2).mean(-1)
            for region, m in [("important_right_half", right_flat), ("unimportant_left_half", ~right_flat),
                              ("full", torch.ones_like(right_flat))]:
                ctrl_rows.append([vname, seed, region, fmt(ngp.psnr(float(se[m].mean())), 4)])
    write_csv(os.path.join(outC, "weighted_psnr_control_T20_dense.csv"), ["variant", "seed", "region", "psnr_db"],
              ctrl_rows)
    write_csv(os.path.join(outC, "slot_grad_share.csv"), ["variant", "level", "slot", "step", "top_share"],
              share_rows)
    write_csv(os.path.join(outC, "slot_grad_detail.csv"),
              ["variant", "seed", "level", "slot", "step", "top_share", "important_share", "num_contributors",
               "top_is_important"], detail_rows)
    meta = ctx.common_meta()
    meta.update(dict(
        experiment="C3: loss-weighting / gradient dominance", log2T=lt, seeds=seeds, lr=HASH_LR,
        variants=dict(uniform="all pixels weight 1",
                      **{"left_half_w0.01": "pixels with x < 0.5 (left half) have loss weight 0.01; right "
                                            "half weight 1 = 'important' region"}),
        loss="mean over batch of weight * mean-over-RGB squared error",
        control="weighted_psnr_control_T20_dense.csv (extra, not in spec): identical two variants on T=2^20 "
                "where all 16 levels are 1:1 (no collisions). Gain there = effect of loss weighting through "
                "the shared MLP alone; (gain at T=2^12) - (gain at T=2^20) is the part attributable to "
                "hash collisions being resolved in favour of the heavily weighted samples.",
        regions="important_right_half = columns >= W/2; unimportant_left_half = columns < W/2; PSNR per region "
                "over all its pixels (MAX=1)",
        probe=dict(levels=probe_levels, slots=targets, slot_info=slot_info, every_n_steps=ctx.args.probe_every,
                   slot_choice="hashed slots that receive vertices from both halves; 4 per level drawn with "
                               "numpy default_rng(0)",
                   definition=GradProbe.__doc__.strip(),
                   vertex_half="a vertex (ix, iy) at level l is 'important' when ix / N_l >= 0.5",
                   main_csv="slot_grad_share.csv = seed %d only (spec columns have no seed); "
                            "slot_grad_detail.csv has all seeds plus important_share, num_contributors, "
                            "top_is_important" % seeds[0]),
        run_keys=keys))
    write_json(os.path.join(outC, "meta.json"), meta)
    ctx.log("C3 done")


# ----------------------------------------------------------------------------- levels demo
def stage_levels(ctx):
    outL = os.path.join(ctx.out, "levels")
    os.makedirs(outL, exist_ok=True)
    crops = ctx.crops()
    cfg = dict(name="hash_T14", kind="hash", log2T=14, F=2, depth=2, width=64, Ns=ctx.Ns)
    tr = ctx.train_spec(0, HASH_LR)
    model, key = ngp.load_cached_model(cfg, tr, ctx.Ns, ctx.cache)
    coords = ngp.pixel_coords(ctx.H, ctx.W, "cuda")
    target = torch.from_numpy(ctx.img).cuda()
    rows = []
    for k in [1, 2, 4, 8, 12, 16]:
        mask = torch.zeros(16, device="cuda")
        mask[:k] = 1
        model.enc.level_mask = mask
        pred = ngp.predict_full(model, coords, ctx.H, ctx.W)
        p = ngp.psnr(float(((pred - target) ** 2).mean()))
        tmp = os.path.join(ctx.out, "_cache", f"levels_k{k}.png")
        ngp.save_png(pred.cpu().numpy(), tmp)
        save_with_crops(tmp, os.path.join(outL, f"k{k:02d}"), crops)
        rows.append([k, ctx.Ns[k - 1], fmt(p, 4)])
    model.enc.level_mask = None
    write_csv(os.path.join(outL, "levels_psnr.csv"), ["k", "finest_N_l_used", "psnr_db"], rows)
    write_json(os.path.join(outL, "meta.json"), dict(
        model=f"A/hash_T14 seed 0 after {ctx.steps} steps (cache key {key})", ks=[1, 2, 4, 8, 12, 16],
        method="trained model unchanged; at inference the interpolated features of levels k+1..16 are "
               "multiplied by 0 before the MLP. The MLP never saw such inputs during training.",
        env=ngp.env_info()))
    with open(os.path.join(outL, "README.md"), "w", encoding="utf-8") as f:
        f.write(
            "# levels/：只用前 k 層的示意圖\n\n"
            f"- 模型：實驗 A 的 `hash_T14`（T = 2^14、seed 0、訓練 {ctx.steps} steps），**沒有重新訓練**。\n"
            "- 做法：推論時把第 k+1 到第 16 層內插出來的 feature 乘以 0（歸零），前 k 層照常，"
            "再送進同一個 MLP。k ∈ {1, 2, 4, 8, 12, 16}；k = 16 就是完整模型。\n"
            "- 注意：MLP 訓練時從來沒看過「後面幾層全是 0」的輸入，所以 k < 16 的圖只是"
            "「粗層大概記了什麼」的示意，不等於「只用 k 層訓練出來的模型」；顏色偏移或怪色塊是"
            "這個歸零操作造成的，不是 hash encoding 本身的品質。\n"
            "- 檔案：`k{kk}.png` 整張、`k{kk}_crop.png`（小字框）、`k{kk}_crop2.png`（碎形框），"
            "框座標同 `A/crop.json`；`levels_psnr.csv` 是各 k 的整張 PSNR（欄位 k, finest_N_l_used, psnr_db）。\n")
    ctx.log("levels done")


# ----------------------------------------------------------------------------- CLI
def add_common_args(ap):
    ap.add_argument("--image", default=os.path.join(HERE, "input", "poster.png"))
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-log2", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seeds-bc", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lr-search-steps", type=int, default=2000)
    ap.add_argument("--c2-pairs", type=int, default=1_000_000)
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--crop", default=None, help="override text crop box: x0,y0,w,h in pixels")
    ap.add_argument("--crop2", default=None, help="override second crop box: x0,y0,w,h in pixels")


STAGES = dict(lrsearch=stage_lrsearch, A=stage_A, B=stage_B, C1=stage_C1, C2=stage_C2, C3=stage_C3,
              levels=stage_levels)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    add_common_args(ap)
    a = ap.parse_args()
    c = Ctx(a)
    t0 = time.time()
    STAGES[a.stage](c)
    c.log(f"stage {a.stage} took {time.time() - t0:.1f} s")
