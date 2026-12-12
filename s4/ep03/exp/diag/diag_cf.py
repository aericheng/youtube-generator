"""Diagnostic for the cf (coarse+fine) decline, s4/ep03.  Read-only w.r.t. the project; outputs go to exp/diag/*.json.

    PY diag/diag_cf.py saved
    PY diag/diag_cf.py traj --floor default      # -> diag/traj_default.json
    PY diag/diag_cf.py traj --floor 100          # -> diag/traj_floor100.json   (render3.PDF_FLOOR = 100)
Each call is ONE process; run them serially (one GPU process at a time).  The training loop mirrors experiments.train_run.
"""
import argparse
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

import experiments as E  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG)
import render3 as R  # noqa: E402
import scene as SC  # noqa: E402

STEPS = 2500
MEAS_STEPS = (125, 250, 500, 1000, 1500, 2000, 2500)
TRAIN_VIEW_IDS = list(range(0, 120, 10))
BG = 0.5


def stages_of(out):
    st = {}
    if "coarse" in out:
        st["coarse"] = out["coarse"]
    if "props" in out:
        for i, p in enumerate(out["props"]):
            st[f"props{i}"] = p
    st["nerf"] = out["nerf"]
    return st


@torch.no_grad()
def stage_stats(model, data, view_ids, stride=2, chunk=16384):
    """Per stage: means over rays of acc, mass_t_lt_0p5 (all rays), front/near/behind (rays with finite GT depth), psnr (mean over
    views of the stage's own composite vs GT, on the strided pixels, bg 0.5).  Plus t_star_min / p5 of the finite GT depths."""
    was_training = model.training
    model.eval()
    ii, jj = torch.meshgrid(torch.arange(0, data.H, stride, device=data.dev), torch.arange(0, data.W, stride, device=data.dev),
                            indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    acc_s, m05_s, n_all = {}, {}, 0
    fr_s, nr_s, bh_s, n_fin = {}, {}, {}, 0
    mse_views = {}
    tstars = []
    for k in view_ids:
        o, d = data.rays(torch.full_like(ii, k), ii, jj)
        tg_all = data.depth[k][ii, jj]
        gt = data.imgs[k][ii, jj]
        se_sum = {}
        for s in range(0, o.shape[0], chunk):
            out = model(o[s:s + chunk], d[s:s + chunk], train=False)
            ts = tg_all[s:s + chunk]
            fin = torch.isfinite(ts)
            tsf = ts[fin]
            tstars.append(tsf.cpu())
            n_all += ts.shape[0]
            n_fin += int(fin.sum())
            X = R.floater_X(tsf)[:, None]
            for name, st in stages_of(out).items():
                w, tm = st["w"], st["t_mid"]
                acc_s[name] = acc_s.get(name, 0.0) + float(w.sum(-1).sum())
                m05_s[name] = m05_s.get(name, 0.0) + float((w * (tm < 0.5)).sum())
                wf, tmf, t_ = w[fin], tm[fin], tsf[:, None]
                fr_s[name] = fr_s.get(name, 0.0) + float((wf * (tmf < t_ - X)).sum())
                nr_s[name] = nr_s.get(name, 0.0) + float((wf * ((tmf - t_).abs() <= X)).sum())
                bh_s[name] = bh_s.get(name, 0.0) + float((wf * (tmf > t_ + X)).sum())
                if st["rgb"] is not None:
                    rgb, _ = R.composite(st, BG)
                    se_sum[name] = se_sum.get(name, 0.0) + float(((rgb.clamp(0, 1) - gt[s:s + chunk]) ** 2).mean(-1).sum())
        for name, v in se_sum.items():
            mse_views.setdefault(name, []).append(R.psnr_of(v / o.shape[0]))
    ts_all = torch.cat(tstars)
    res = {}
    for name in acc_s:
        res[name] = dict(psnr=float(np.mean(mse_views[name])) if name in mse_views else None,
                         acc=acc_s[name] / n_all, mass_t_lt_0p5=m05_s[name] / n_all,
                         front=fr_s[name] / n_fin, near=nr_s[name] / n_fin, behind=bh_s[name] / n_fin)
    res["_meta"] = dict(n_rays=n_all, n_rays_finite_depth=n_fin, stride=stride, view_ids=list(map(int, view_ids)),
                        t_star_min=float(ts_all.min()), t_star_p5=float(torch.quantile(ts_all[:2_000_000], 0.05)),
                        t_star_median=float(ts_all.median()),
                        psnr_note="stage composite vs GT on strided pixels, mean over views")
    if was_training:
        model.train()
    return res


def make_ctx(steps):
    return E.Ctx(HERE, steps=steps, proto=True)


def test_ids(ctx):
    z = np.load(os.path.join(ctx.data, "test.npz"))
    return E.curve_view_ids(z["inward"])


def load_sets(ctx, dev):
    cids = test_ids(ctx)
    test = R.Data(ctx.data, "test", dev, cids)
    train = R.Data(ctx.data, "train", dev, TRAIN_VIEW_IDS)
    return cids, test, train


def cmd_saved(a):
    ctx = make_ctx(STEPS)
    dev = torch.device("cuda")
    cids, test, train = load_sets(ctx, dev)
    res = {}
    for name in ("c_single_S64_s0", "c_cf_s0", "c_prop16_lam0_N120_s0"):
        m, r = E.load_model(ctx.__class__(os.path.join(EXP, "proto"), steps=STEPS, proto=True), name)
        assert r["curve_view_ids"] == cids, (r["curve_view_ids"], cids)
        m.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(256))
        t0 = time.time()
        res[name] = dict(test=stage_stats(m, test, range(test.n), a.stride), train=stage_stats(m, train, range(train.n), a.stride),
                         proto_final_psnr_all=r["final"]["psnr_all"], proto_curve_last=r["curve"][-1]["psnr_all"])
        print(f"[saved] {name} {time.time() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        for sp in ("test", "train"):
            for st, v in res[name][sp].items():
                if st != "_meta":
                    print(f"   {sp:5s} {st:7s} psnr {v['psnr']} acc {v['acc']:.3f} m<0.5 {v['mass_t_lt_0p5']:.3f} "
                          f"front {v['front']:.3f} near {v['near']:.3f} behind {v['behind']:.3f}", flush=True)
        del m
        torch.cuda.empty_cache()
    E.wjson(os.path.join(HERE, "saved.json"), res)


def cmd_traj(a):
    if a.floor != "default":
        R.PDF_FLOOR = float(a.floor)
    ctx = make_ctx(STEPS)
    spec = E.make_spec(ctx, "c", "cf", 0)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    train = R.Data(ctx.data, "train", dev, E.train_indices(ctx, spec["n_views"]))
    cids, test_v, train_v = load_sets(ctx, dev)
    model = R.Model(spec["cfg"]).to(dev)
    model.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(spec["res"]))
    opt = E.make_optimizer(model, spec)
    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + spec["seed"])
    B, lam = spec["batch_rays"], spec["lam"]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"[traj] floor={R.PDF_FLOOR} steps={STEPS} B={B} cfg={spec['cfg']} train_views={train.n}", flush=True)
    rec, recc = [], []
    points = []
    peak = 0
    t_start = time.time()
    for step in range(1, STEPS + 1):
        o, dr, tgt = train.sample(B, gen)
        bg = torch.rand(B, 3, device=dev, generator=gen)
        out = model(o, dr, gen, True, 1.0)
        loss, parts, _, _ = R.compute_loss(out, tgt, bg, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        rec.append(parts["recon"].detach())
        recc.append(parts["recon_coarse"].detach())
        if step in MEAS_STEPS:
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at step {step}")
            peak = max(peak, torch.cuda.max_memory_allocated())
            t0 = time.time()
            pt = dict(step=step, recon=float(torch.stack(rec[-50:]).mean()), recon_coarse=float(torch.stack(recc[-50:]).mean()),
                      test=stage_stats(model, test_v, range(test_v.n), a.stride),
                      train=stage_stats(model, train_v, range(train_v.n), a.stride))
            points.append(pt)
            f, c = pt["test"]["nerf"], pt["test"]["coarse"]
            ft, ct = pt["train"]["nerf"], pt["train"]["coarse"]
            print(f"step {step:4d} t={time.time() - t_start:5.0f}s ev={time.time() - t0:4.1f}s recon {pt['recon']:.4f} rc {pt['recon_coarse']:.4f} | "
                  f"TEST fine {f['psnr']:.2f} m05 {f['mass_t_lt_0p5']:.3f} fr {f['front']:.3f} nr {f['near']:.3f} | "
                  f"coarse {c['psnr']:.2f} m05 {c['mass_t_lt_0p5']:.3f} fr {c['front']:.3f} nr {c['near']:.3f} | "
                  f"TRAIN fine {ft['psnr']:.2f} m05 {ft['mass_t_lt_0p5']:.3f} coarse {ct['psnr']:.2f} m05 {ct['mass_t_lt_0p5']:.3f}",
                  flush=True)
            torch.cuda.reset_peak_memory_stats()
    peak = max(peak, torch.cuda.max_memory_allocated())
    print(f"[traj] done {time.time() - t_start:.0f}s peak {peak / 2**20:.0f} MiB", flush=True)
    name = "traj_default.json" if a.floor == "default" else f"traj_floor{a.floor.rstrip('0').rstrip('.') if '.' in a.floor else a.floor}.json"
    E.wjson(os.path.join(HERE, name), dict(pdf_floor=R.PDF_FLOOR, steps=STEPS, spec=spec, curve_view_ids=cids,
                                           train_view_ids=TRAIN_VIEW_IDS, peak_mem_mib=peak / 2**20,
                                           wall_s=time.time() - t_start, points=points))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["saved", "traj"])
    ap.add_argument("--floor", default="default")
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    {"saved": cmd_saved, "traj": cmd_traj}[a.cmd](a)


if __name__ == "__main__":
    main()
