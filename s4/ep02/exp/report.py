"""Collects finished runs into proto/bench.json, draws proto/contact.jpg and proto/trainviews.jpg and
writes proto/README.md (tables generated from bench.json + the hand-written proto_notes.md).

    python report.py            (also called at the end of `python nerf.py proto`)
"""
import glob
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "proto")


def _load(p):
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _label(draw, xy, text, font, pad=3):
    x, y = xy
    l, t, r, b = draw.textbbox((x + pad, y + pad), text, font=font)
    draw.rectangle([l - pad, t - pad, r + pad, b + pad], fill=(255, 255, 255))
    draw.text((x + pad, y + pad), text, fill=(0, 0, 0), font=font)


def _turbo():
    import matplotlib
    return matplotlib.colormaps["turbo"]


def depth_to_rgb(depth, acc, lo, hi):
    """Colour-map depth in [lo, hi] (turbo), blended onto white with weight acc (GT: acc = mask)."""
    cm = _turbo()
    v = np.clip((np.nan_to_num(depth, posinf=hi) - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = cm(v)[..., :3]
    a = np.clip(acc, 0, 1)[..., None]
    return (rgb * a + (1 - a)) * 255


def white_baseline(data_root):
    meta = _load(os.path.join(data_root, "transforms.json"))
    ps = []
    for fr in meta["frames"]["test"]:
        im = np.asarray(Image.open(os.path.join(data_root, fr["rgb"])).convert("RGB")).astype(np.float64) / 255
        mse = np.mean((1.0 - im) ** 2)
        ps.append(-10 * math.log10(mse))
    return dict(what="all-white prediction vs test GT, mean of per-view PSNR", psnr_mean=float(np.mean(ps)),
                psnr_min=float(np.min(ps)), psnr_max=float(np.max(ps)))


def _final_dir(out_root, name, runs):
    r = runs.get(name)
    if r is None:
        return None, None
    st = r["evals"][-1]["step"]
    return os.path.join(out_root, "runs", name, f"step{st}"), r["evals"][-1]


def contact_sheet(data_root, out_root, runs, views, path, cell=400):
    meta = _load(os.path.join(data_root, "transforms.json"))
    fh, fs = _font(20), _font(15)
    hdir, hev = _final_dir(out_root, "hash_main", runs)
    fdir, fev = _final_dir(out_root, "freq_main", runs)
    cols = ["ground truth",
            f"hash NeRF, {hev['step']} steps" if hev else "hash (not run)",
            f"freq NeRF, {fev['step']} steps" if fev else "freq (not run)",
            "hash expected depth", "ground-truth depth"]
    top, foot = 34, 26
    W = 5 * cell
    sheet = Image.new("RGB", (W, top + len(views) * cell + foot), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for c, name in enumerate(cols):
        dr.text((c * cell + 8, 7), name, fill=(0, 0, 0), font=fh)
    for r, k in enumerate(views):
        fr = meta["frames"]["test"][k]
        gt = Image.open(os.path.join(data_root, fr["rgb"])).convert("RGB")
        gtd = np.load(os.path.join(data_root, fr["depth"]))
        m = np.isfinite(gtd)
        lo, hi = float(gtd[m].min()), float(gtd[m].max())
        tiles = [gt]
        labels = [f"test view {k}, elevation {fr['elevation_deg']:.0f} deg"]
        for dd, ev in ((hdir, hev), (fdir, fev)):
            p = os.path.join(dd, f"test{k:03d}.png") if dd else None
            if p and os.path.exists(p):
                tiles.append(Image.open(p).convert("RGB"))
                labels.append(f"PSNR {ev['psnr_per_view'][k]:.2f} dB")
            else:
                tiles.append(Image.new("RGB", (meta["W"], meta["H"]), (200, 200, 200)))
                labels.append("missing")
        if hdir and os.path.exists(os.path.join(hdir, f"test{k:03d}_depth.npy")):
            dep = np.load(os.path.join(hdir, f"test{k:03d}_depth.npy"))
            acc = np.load(os.path.join(hdir, f"test{k:03d}_acc.npy"))
            dn = dep / np.maximum(acc, 1e-6)
            tiles.append(Image.fromarray(depth_to_rgb(dn, acc, lo, hi).astype(np.uint8)))
            e = np.abs(dep[m] - gtd[m])
            labels.append(f"|err| mean {e.mean():.3f}, median {np.median(e):.4f}")
        else:
            tiles.append(Image.new("RGB", (meta["W"], meta["H"]), (200, 200, 200)))
            labels.append("missing")
        tiles.append(Image.fromarray(depth_to_rgb(gtd, m.astype(np.float32), lo, hi).astype(np.uint8)))
        labels.append(f"range {lo:.2f}-{hi:.2f} (blue near, red far)")
        for c, (im, lab) in enumerate(zip(tiles, labels)):
            sheet.paste(im.resize((cell, cell), Image.LANCZOS), (c * cell, top + r * cell))
            _label(dr, (c * cell + 2, top + r * cell + 2), lab, fs)
    dr.text((8, top + len(views) * cell + 5),
            "Our own analytic ray-traced scene and our own PyTorch NeRF.  Depth: distance along the ray, "
            "same colour range per row; NeRF depth shown as E[t]/opacity, faded to white by opacity.",
            fill=(60, 60, 60), font=fs)
    sheet.save(path, quality=92)


def trainviews_sheet(data_root, path, cell=400):
    meta = _load(os.path.join(data_root, "transforms.json"))
    idx = meta["train_subsets"].get("8") or list(range(8))
    fs = _font(15)
    sheet = Image.new("RGB", (4 * cell, 2 * cell), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for n, k in enumerate(idx[:8]):
        fr = meta["frames"]["train"][k]
        im = Image.open(os.path.join(data_root, fr["rgb"])).convert("RGB").resize((cell, cell), Image.LANCZOS)
        x, y = (n % 4) * cell, (n // 4) * cell
        sheet.paste(im, (x, y))
        _label(dr, (x + 2, y + 2), f"train view {k}, el {fr['elevation_deg']:.0f} az {fr['azimuth_deg']:.0f}", fs)
    sheet.save(path, quality=92)


def _fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def write_readme(bench, out_root):
    L = []
    a = L.append
    a("# s4/ep02 NeRF 原型量測（自動產生，勿手改；手寫說明在本檔最後一節，來源 `../proto_notes.md`）\n")
    a(f"產生時間 {bench['generated_at']}。所有數字取自 `bench.json`（由 `report.py` 從 `runs/*/result.json` 彙整）。\n")
    e = bench["env"]
    a(f"- GPU：{e.get('gpu')}；torch {e.get('torch')}（CUDA {e.get('cuda')}）；Python {e.get('python')}")
    d = bench["data"]
    a(f"- 資料：{d['W']}×{d['H']}，訓練 {d['n_train']} 張、測試 {d['n_test']} 張，焦距 {d['focal']:.2f} px"
      f"（FOV {d['fov_deg']}°），超取樣 {d['supersample']}×{d['supersample']}，GT 渲染 {d['render_seconds']:.1f} s")
    if bench.get("data800"):
        d8 = bench["data800"]
        a(f"- 800×800 版：{d8['n_train']}+{d8['n_test']} 張，渲染 {d8['render_seconds']:.1f} s，深度檢查 passed={d8.get('check_passed')}")
    wb = bench["white_baseline"]
    a(f"- 全白影像基準：測試 PSNR 平均 {wb['psnr_mean']:.3f} dB（{wb['psnr_min']:.2f}–{wb['psnr_max']:.2f}）")
    st = bench.get("selftest") or {}
    a(f"- 自我測試 `selftest.json`：all_passed = {st.get('all_passed')}")
    ck = bench.get("depth_check") or {}
    if ck:
        o = ck["own_object_abs_sdf"]
        a(f"- GT 深度／相機自洽檢查 `data/check.json`：{ck['points']} 個隨機表面像素反投影，"
          f"到該物體表面的 |SDF| 平均 {o['mean']:.2e}、中位數 {o['median']:.2e}、最大 {o['max']:.2e}（場景單位）；"
          f"mask／id 不一致像素 {ck['mask_id_mismatch_pixels']}；passed = {ck['passed']}")
    a("")
    runs = bench["runs"]

    def table(names, title):
        rows = []
        for n in names:
            r = runs.get(n)
            if not r:
                continue
            for ev in r["evals"]:
                rows.append(f"| {n} | {ev['step']} | {ev['psnr_mean']:.3f} | {ev['depth_mae']:.4f} | "
                            f"{ev['depth_median']:.4f} | {_fmt(ev.get('depth_signed_median'), 4)} | {r['ms_per_step']:.2f} | {ev['wall_s']:.1f} |")
        if rows:
            a(f"## {title}\n")
            a("| run | 步數 | 測試 PSNR (dB) | 深度 MAE | 深度中位數 | 帶號深度誤差中位數 | 每步 ms | 累計訓練時間 (s) |")
            a("|---|---|---|---|---|---|---|---|")
            L.extend(rows)
            a("")

    table(["hash_main", "freq_main"], "主表：模型 × 步數")
    a("## 設定與資源\n")
    a("| run | model | 解析度 | 光線/步 | 取樣/光線 | 步數 | 精度 | lr | T | N_max | 訓練張數 | 每步 ms | 訓練記憶體峰值 GiB | 參數量 (encoding / MLP) |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in runs.items():
        c, t = r["spec"]["cfg"], r["spec"]["train"]
        a(f"| {n} | {c['model']} | {r['resolution'][1]}×{r['resolution'][0]} | {t['batch_rays']} | {t['n_samples']} | "
          f"{t['steps']} | {t['precision']} | {t['lr']} | {('2^' + str(c['log2T'])) if 'log2T' in c else '-'} | "
          f"{c.get('n_max', '-')} | {r['n_train_views']} | {r['ms_per_step']:.2f} | {r['peak_mem_train_gib']:.2f} | "
          f"{r['params']['encoding']:,} / {r['params']['mlp']:,} |")
    a("")
    table(["hash_main"] + [n for n in runs if n.startswith("hash_b") and "_s" in n], "光線批量 × 取樣數（hash）")
    vrows = []
    for n, v in [("hash_main", 100), ("hash_views25", 25), ("hash_views8", 8), ("hash_views3", 3)]:
        r = runs.get(n)
        if not r:
            continue
        ev = next((e for e in r["evals"] if e["step"] == 3000), None)
        if ev:
            vrows.append(f"| {v} | {n} | {ev['psnr_mean']:.3f} | {ev['psnr_min']:.2f}–{ev['psnr_max']:.2f} | "
                         f"{ev['depth_mae']:.4f} | {ev['depth_median']:.4f} |")
    if vrows:
        a("## 訓練張數試驗（hash，3000 步）\n")
        a("| 訓練張數 | run | 測試 PSNR (dB) | 各視角範圍 | 深度 MAE | 深度中位數 |")
        a("|---|---|---|---|---|---|")
        L.extend(vrows)
        a("")
    table(["hash_T15", "hash_Nmax1024"], "T 與 N_max 變化（hash）")
    table(["hash_binquad"], "額外：固定 δ 的 bin quadrature（hash，規格外）")
    sw = [(n, r["eval_samples_sweep"]) for n, r in runs.items() if r.get("eval_samples_sweep")]
    if sw:
        a("## 評估時每條光線取樣數（同一個訓練好的模型，只改評估取樣數）\n")
        a("| run | 訓練步數 | 評估取樣數 | 測試 PSNR (dB) | 深度 MAE | 深度中位數 | 帶號深度誤差中位數 | 正規化深度 MAE | 25 張渲染秒數 |")
        a("|---|---|---|---|---|---|---|---|---|")
        for n, s in sw:
            for e in s["results"]:
                a(f"| {n} | {s['trained_steps']} | {e['samples_per_ray']} | {e['psnr_mean']:.3f} | {e['depth_mae']:.4f} | "
                  f"{e['depth_median']:.4f} | {_fmt(e.get('depth_signed_median'), 4)} | {e['depth_norm_mae']:.4f} | {e['render_s_25_views']:.1f} |")
        a("")
    if "hash_main" in runs and "hash_repro2000" in runs:
        a("## 重現性（hash_main 與 hash_repro2000：同設定同 seed，各自從頭訓練）\n")
        a("| 步數 | hash_main PSNR | repro PSNR | 差 (dB) | hash_main 深度 MAE | repro 深度 MAE |")
        a("|---|---|---|---|---|---|")
        m = {e["step"]: e for e in runs["hash_main"]["evals"]}
        for e in runs["hash_repro2000"]["evals"]:
            if e["step"] in m:
                a(f"| {e['step']} | {m[e['step']]['psnr_mean']:.4f} | {e['psnr_mean']:.4f} | "
                  f"{e['psnr_mean'] - m[e['step']]['psnr_mean']:+.4f} | {m[e['step']]['depth_mae']:.5f} | {e['depth_mae']:.5f} |")
        a("")
    pb = bench.get("precision_bench")
    if pb:
        a("## 精度微基準（4096 光線 × 128 取樣，300 步，暖機 50 步後計時）\n")
        a("| model | 精度 | 每步 ms | 最後 20 步平均 loss | 記憶體峰值 GiB |")
        a("|---|---|---|---|---|")
        for r in pb["results"]:
            a(f"| {r['model']} | {r['precision']} | {r['ms_per_step']:.2f} | {r['mean_loss_last20']:.5f} | {r['peak_mem_gib']:.2f} |")
        a("")
    notes = os.path.join(HERE, "proto_notes.md")
    if os.path.exists(notes):
        a("---\n")
        with open(notes, encoding="utf-8") as f:
            a(f.read())
    with open(os.path.join(out_root, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def build(data_root=os.path.join(PROTO, "data"), out_root=PROTO, log=print):
    meta = _load(os.path.join(data_root, "transforms.json"))
    runs = {}
    for p in sorted(glob.glob(os.path.join(out_root, "runs", "*", "result.json"))):
        r = _load(p)
        runs[r["name"]] = r
    order = ["hash_main", "freq_main", "hash_b8192_s64", "hash_b2048_s256", "hash_b8192_s128", "hash_b4096_s64",
             "hash_views25", "hash_views8", "hash_views3", "hash_repro2000", "hash_T15", "hash_Nmax1024", "hash_binquad"]
    runs = {k: runs[k] for k in order if k in runs} | {k: v for k, v in runs.items() if k not in order}
    env = next(iter(runs.values()))["env"] if runs else {}
    d800 = _load(os.path.join(out_root, "data800", "transforms.json"))
    c800 = _load(os.path.join(out_root, "data800", "check.json"))
    import nerf
    bench = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        generated_by="report.py (numbers copied programmatically from runs/*/result.json and data/*.json)",
        env=env,
        data=dict(W=meta["W"], H=meta["H"], focal=meta["focal"], fov_deg=meta["fov_deg"],
                  supersample=meta["supersample"], n_train=meta["n_train"], n_test=meta["n_test"],
                  render_seconds=meta["render_seconds"], camera=meta["camera"],
                  test_to_nearest_train_deg=meta["test_to_nearest_train_deg"], train_subsets=meta["train_subsets"],
                  contact_views=nerf.contact_views(data_root)),
        data800=(dict(W=d800["W"], H=d800["H"], n_train=d800["n_train"], n_test=d800["n_test"],
                      render_seconds=d800["render_seconds"], check_passed=(c800 or {}).get("passed"))
                 if d800 else None),
        depth_check=_load(os.path.join(data_root, "check.json")),
        white_baseline=white_baseline(data_root),
        selftest=_load(os.path.join(out_root, "selftest.json")),
        precision_bench=_load(os.path.join(out_root, "precision_bench.json")),
        runs={n: dict(model=r["spec"]["cfg"]["model"], cfg=r["spec"]["cfg"], train=r["spec"]["train"],
                      resolution=r["resolution"], batch_rays=r["spec"]["train"]["batch_rays"],
                      n_samples=r["spec"]["train"]["n_samples"], steps=r["spec"]["train"]["steps"],
                      n_train_views=r["n_train_views"], ms_per_step=r["ms_per_step"],
                      ms_per_step_definition=r["ms_per_step_definition"], wall_s_total=r["wall_s_total"],
                      peak_mem_train_bytes=r["peak_mem_train_bytes"], peak_mem_train_gib=r["peak_mem_train_gib"],
                      params=r["params"], levels=r["levels"], dense_levels=r["dense_levels"],
                      evals=r["evals"],
                      eval_samples_sweep=_load(os.path.join(out_root, "runs", n, "eval_samples.json")),
                      spec=r["spec"])
              for n, r in runs.items()},
    )
    with open(os.path.join(out_root, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=1)
    views = nerf.contact_views(data_root)
    contact_sheet(data_root, out_root, runs, views, os.path.join(out_root, "contact.jpg"))
    trainviews_sheet(data_root, os.path.join(out_root, "trainviews.jpg"))
    write_readme(bench, out_root)
    log(f"[report] bench.json ({len(runs)} runs), contact.jpg, trainviews.jpg, README.md -> {out_root}")
    return bench


if __name__ == "__main__":
    build()
