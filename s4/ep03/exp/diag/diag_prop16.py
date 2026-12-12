"""Diagnostic H2 for B(iii) collapse (s4/ep03).  Read-only w.r.t. the project; writes only diag/prop16.json.

    PY diag/diag_prop16.py
ONE process, runs serially: B(iii) config (S_nerf=16) for 1500 steps under gamma-schedule totals 10000 / 2500 / gamma=1,
seeds 0-2, plus control P32 (iii' config, S_nerf=32, total 10000, seed 0).  Loop mirrors experiments.train_run.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.55, 0)

import experiments as E  # noqa: E402
import render3 as R  # noqa: E402
import scene as SC  # noqa: E402

CAP = 1500
CKPTS = (100, 250, 500, 1000, 1500)
STRIDE = 2


@torch.no_grad()
def test_stats(model, data, stride=STRIDE, chunk=16384):
    model.eval()
    ii, jj = torch.meshgrid(torch.arange(0, data.H, stride, device=data.dev),
                            torch.arange(0, data.W, stride, device=data.dev), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    m05 = acc = n = 0.0
    wmax = 0.0
    nonfin = 0
    for k in range(data.n):
        o, d = data.rays(torch.full_like(ii, k), ii, jj)
        for s in range(0, o.shape[0], chunk):
            st = model(o[s:s + chunk], d[s:s + chunk], train=False)["nerf"]
            w, tm = st["w"], st["t_mid"]
            m05 += float((w * (tm < 0.5)).sum())
            a = w.sum(-1)
            acc += float(a.sum())
            wmax = max(wmax, float(a.max()))
            nonfin += int((~torch.isfinite(w)).sum())
            n += w.shape[0]
    return m05 / n, acc / n, wmax, nonfin


@torch.no_grad()
def train_batch_stats(model, o, d, gen):
    model.eval()
    st = model(o, d, gen, True, 1.0)["nerf"]
    w, tm = st["w"], st["t_mid"]
    return float((w * (tm < 0.5)).sum() / o.shape[0]), float((tm < 0.5).float().mean()), float(w.sum(-1).max())


def run(ctx, spec, cond, total, g1):
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    train = R.Data(ctx.data, "train", dev, E.train_indices(ctx, spec["n_views"]))
    test_full = E.get_test(ctx, spec["res"])
    cids = E.curve_view_ids(test_full.inward)
    test_curve = R.Data(ctx.data, "test", dev, cids)
    model = R.Model(spec["cfg"]).to(dev)
    model.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(spec["res"]))
    opt = E.make_optimizer(model, spec)
    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + spec["seed"])
    vgen = torch.Generator(device=dev)
    vgen.manual_seed(777)
    fo, fd, _ = train.sample(4096, vgen)          # fixed training-ray batch
    B, lam = spec["batch_rays"], spec["lam"]
    rec, pts = [], []
    for step in range(1, CAP + 1):
        o, dr, tgt = train.sample(B, gen)
        bg = torch.rand(B, 3, device=dev, generator=gen)
        gamma = 1.0 if g1 else R.anneal_gamma(step - 1, total)
        out = model(o, dr, gen, True, gamma)
        loss, parts, _, _ = R.compute_loss(out, tgt, bg, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        rec.append(parts["recon"].detach())
        if step in CKPTS:
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss {cond} s{spec['seed']} step {step}")
            ev = R.evaluate(model, test_curve)
            tm05, tacc, twmax, tnonfin = test_stats(model, test_curve)
            gb = torch.Generator(device=dev)
            gb.manual_seed(4242)
            trm05, tr_frac, trwmax = train_batch_stats(model, fo, fd, gb)
            p = dict(step=step, gamma=float(gamma), psnr_all=float(ev["psnr_all"]), test_near_mass=tm05, test_acc=tacc,
                     test_acc_max=twmax, test_nonfinite_w=tnonfin, train_near_mass=trm05, train_acc_max=trwmax,
                     train_recon_last50=float(torch.stack(rec[-50:]).mean()), train_frac_samples_t_lt_0p5=tr_frac)
            pts.append(p)
            print(f"{cond} s{spec['seed']} step {step:4d} g {gamma:.3f} psnr {p['psnr_all']:.2f} testNear {tm05:.3f} "
                  f"acc {tacc:.3f}/{twmax:.4f} trNear {trm05:.3f} recon {p['train_recon_last50']:.4f} "
                  f"frac<0.5 {tr_frac:.3f}", flush=True)
    del model, opt, train, test_curve
    torch.cuda.empty_cache()
    return pts


def main():
    ctx = E.Ctx(EXP, steps=10000)
    sB = E.specs_B(ctx)
    runs = {}
    t0 = time.time()
    conds = [("G10k", "iii", 10000, False), ("G2500", "iii", 2500, False), ("G1", "iii", 10000, True)]
    for cond, key, total, g1 in conds:
        for s in (0, 1, 2):
            spec = sB[key][s]
            assert spec["seed"] == s and spec["cfg"]["S_nerf"] == 16
            runs[f"{cond}_s{s}"] = run(ctx, spec, cond, total, g1)
    spec = sB["iii_prime"][0]
    assert spec["seed"] == 0 and spec["cfg"]["S_nerf"] == 32
    runs["P32_s0"] = run(ctx, spec, "P32", 10000, False)
    with open(os.path.join(HERE, "prop16.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(cap_steps=CAP, checkpoints=list(CKPTS), wall_s=time.time() - t0, runs=runs), f, indent=1)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
