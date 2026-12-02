"""Build exp/summary.md from the experiment CSV / JSON files.  Every number printed here is read or computed
from those files at run time and tagged with its source 〔file｜column｜filter〕.  Do not edit summary.md
by hand; re-run:  python summarize.py
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# machine-readable mirror of the 判定 section (written to judgement.json); every value is computed from the CSV /
# JSON files in the same code path that prints it to summary.md
J = {}


def jclean(v):
    """numpy / nan -> plain JSON values (nan and inf -> null)."""
    if isinstance(v, dict):
        return {str(k): jclean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jclean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return v if math.isfinite(v) else None
    return v


def rd(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rj(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def src(file, col, filt=""):
    return f"〔{file}｜{col}{'｜' + filt if filt else ''}〕"


def f_(x, d=2):
    x = float(x)
    return "n/a" if not math.isfinite(x) else f"{x:.{d}f}"


def sg(x, d=4):
    x = float(x)
    return "n/a" if not math.isfinite(x) else f"{x:+.{d}f}"


def ms(vals, d=2):
    v = np.asarray([float(x) for x in vals if x != ""], dtype=np.float64)
    if len(v) == 0:
        return "—", float("nan"), float("nan")
    sd = v.std(ddof=1) if len(v) > 1 else float("nan")
    return f"{v.mean():.{d}f} ± {sd:.{d}f}", float(v.mean()), float(sd)


def ms_sg(vals, d=4):
    v = np.asarray([float(x) for x in vals if x != ""], dtype=np.float64)
    if len(v) == 0:
        return "—"
    sd = v.std(ddof=1) if len(v) > 1 else float("nan")
    return f"{v.mean():+.{d}f} ± {sd:.{d}f}"


def exists(out, *p):
    return os.path.exists(os.path.join(out, *p))


# ----------------------------------------------------------------------------- sections
def sec_A(out, w):
    A = "A/curves.csv"
    S = "A/summary.csv"
    meta = rj(os.path.join(out, "A", "meta.json"))
    w(f"## 實驗 A：encoding 對照（seeds {', '.join(map(str, meta['seeds']))}；平均 ± 樣本標準差）\n")
    w("| method | 步數 | 最終 PSNR (dB) | 最終 PSNR，512 樣本評估 | encoding 參數 | MLP 參數 | 每步 ms | 訓練時間 (s) |")
    w("|---|---|---|---|---|---|---|---|")
    summ = {r["method"]: r for r in rd(os.path.join(out, S))}
    for m, r in summ.items():
        f = f"method={m}"
        w(f"| {m} | {r['steps']} {src(S, 'steps', f)} "
          f"| {f_(r['final_psnr_mean'])} ± {f_(r['final_psnr_std'])} {src(S, 'final_psnr_mean, final_psnr_std', f)} "
          f"| {f_(r['final_psnr_s512_mean'])} ± {f_(r['final_psnr_s512_std'])} {src(S, 'final_psnr_s512_mean, final_psnr_s512_std', f)} "
          f"| {int(r['enc_params']):,} {src(S, 'enc_params', f)} | {int(r['mlp_params']):,} {src(S, 'mlp_params', f)} "
          f"| {f_(r['ms_per_step_mean'])} {src(S, 'ms_per_step_mean', f)} "
          f"| {f_(r['train_wall_s_mean'], 1)} {src(S, 'train_wall_s_mean', f)} |")
    w("")
    w("最終深度誤差（128 樣本；場景單位，方塊邊長 2；帶號＝預測 − GT，負＝預測比較近；三 seed 平均）：\n")
    w("| method | exp |誤差| 平均 | exp 帶號中位數 | med |誤差| 平均 | med |誤差| 中位數 | med 帶號中位數 | 512 樣本：exp 帶號／med 帶號 |")
    w("|---|---|---|---|---|---|---|")
    for m, r in summ.items():
        f = f"method={m}"
        w(f"| {m} | {f_(r['final_depth_mae_mean'], 4)} {src(S, 'final_depth_mae_mean (exp)', f)} "
          f"| {sg(r['final_depth_med_signed_mean'])} {src(S, 'final_depth_med_signed_mean (exp)', f)} "
          f"| {f_(r['final_med_mae_mean'], 4)} {src(S, 'final_med_mae_mean', f)} "
          f"| {f_(r['final_med_abs_med_mean'], 4)} {src(S, 'final_med_abs_med_mean', f)} "
          f"| {sg(r['final_med_signed_mean'])} {src(S, 'final_med_signed_mean', f)} "
          f"| {sg(r['final_exp_signed_med_s512_mean'])}／{sg(r['final_med_signed_med_s512_mean'])} "
          f"{src(S, 'final_exp_signed_med_s512_mean, final_med_signed_med_s512_mean', f)} |")
    w("")
    curves = defaultdict(lambda: defaultdict(list))
    walls = defaultdict(lambda: defaultdict(list))
    for r in rd(os.path.join(out, A)):
        curves[r["method"]][int(r["step"])].append(float(r["psnr_db"]))
        walls[r["method"]][int(r["step"])].append(float(r["train_wall_s"]))
    h = curves["hash_T19"]
    fq = curves["freq_8x256"]
    fsteps = sorted(fq)
    for ref in (1000, 2000):
        if ref not in h:
            continue
        t = float(np.mean(h[ref]))
        hit = next((s for s in fsteps if np.mean(fq[s]) >= t), None)
        hw = float(np.mean(walls["hash_T19"][ref]))
        if hit is None:
            txt = "未達到（freq 跑完全部步數仍低於此值）"
        else:
            txt = f"第 {hit} 步、訓練 {np.mean(walls['freq_8x256'][hit]):.1f} s"
        J.setdefault("A_freq_reaches_hash", {})[str(ref)] = dict(
            hash_T19_psnr_db=t, hash_T19_wall_s=hw, freq_first_step=hit,
            freq_wall_s=float(np.mean(walls["freq_8x256"][hit])) if hit is not None else None)
        w(f"- hash_T19 第 {ref} 步 PSNR {t:.2f} dB（訓練 {hw:.1f} s）{src(A, 'psnr_db, train_wall_s', f'method=hash_T19, step={ref}, mean over seeds')}；"
          f"freq_8x256 第一次達到它：{txt} {src(A, 'psnr_db, train_wall_s', 'method=freq_8x256, mean over seeds; first eval step with mean psnr >= target')}")
    last = max(h)
    hw = float(np.mean(walls["hash_T19"][last]))
    fw = np.array([np.mean(walls["freq_8x256"][s]) for s in fsteps])
    fp = np.array([np.mean(fq[s]) for s in fsteps])
    k = int(np.argmin(np.abs(fw - hw)))
    interp = float(np.interp(hw, fw, fp))
    interp_step = float(np.interp(hw, fw, np.array(fsteps, dtype=float)))
    w(f"- 相同訓練時間：hash_T19 跑完 {last} 步花 {hw:.1f} s、PSNR {np.mean(h[last]):.2f} dB "
      f"{src(A, 'train_wall_s, psnr_db', f'method=hash_T19, step={last}, mean over seeds')}；freq_8x256 在同樣時間的 PSNR "
      f"約 {interp:.2f} dB、約第 {interp_step:.0f} 步（旁白取百位：約 {int(round(interp_step, -2)):,} 步）（seed 平均曲線依 train_wall_s 線性內插，PSNR 與步數同一內插），最接近的評估點是第 {fsteps[k]} 步（{fw[k]:.1f} s，{fp[k]:.2f} dB）"
      f"{src(A, 'train_wall_s, psnr_db', 'method=freq_8x256, mean over seeds')}")
    eq = meta["equal_time"]
    J["A"] = dict(
        methods={m: dict(final_psnr_mean=float(r["final_psnr_mean"]), final_psnr_std=float(r["final_psnr_std"]),
                         ms_per_step=float(r["ms_per_step_mean"]), steps=int(r["steps"]),
                         train_wall_s_mean=float(r["train_wall_s_mean"]),
                         final_exp_signed_med_mean=float(r["final_depth_med_signed_mean"]),
                         final_med_signed_med_mean=float(r["final_med_signed_mean"]))
                 for m, r in summ.items()},
        equal_time=dict(hash_T19_last_step=last, hash_T19_wall_s=hw, hash_T19_psnr_db=float(np.mean(h[last])),
                        freq_8x256_psnr_at_same_wall_db=interp, freq_8x256_step_at_same_wall=interp_step,
                        freq_8x256_nearest_step=fsteps[k],
                        freq_8x256_nearest_wall_s=float(fw[k]), freq_8x256_nearest_psnr_db=float(fp[k]),
                        video_pair_seed0=eq),
        source="A/summary.csv (seed mean ± sample std), A/curves.csv (seed-mean curves), A/meta.json equal_time")
    w(f"- 影片並排用的「相同訓練時間」一對（seed 0；PSNR 是該步 25 張測試視角的平均，不是單張）：hash_T19 第 {eq['hash_T19_step']} 步（{eq['hash_T19_train_wall_s']:.1f} s，"
      f"{eq['hash_T19_psnr_db']:.2f} dB）對 freq_8x256 第 {eq['freq_8x256_step']} 步（{eq['freq_8x256_train_wall_s']:.1f} s，"
      f"{eq['freq_8x256_psnr_db']:.2f} dB）{src('A/meta.json', 'equal_time')}")
    w("- 各 method 在第 1000／2000／5000／10000 步的 PSNR（seed 平均）"
      + src(A, "psnr_db", "step=N, mean over seeds") + "："
      + "；".join(f"{m} " + "／".join(f"{np.mean(curves[m][s]):.2f}" if s in curves[m] else "-" for s in (1000, 2000, 5000, 10000))
                  for m in curves))
    w("- C4（深度誤差隨訓練，hash_T19，med |誤差| 中位數，seed 平均）" + src(A, "med_abs_med", "method=hash_T19, mean over seeds") + "："
      + "、".join(f"{s} 步 {np.mean([float(r['med_abs_med']) for r in rd(os.path.join(out, A)) if r['method'] == 'hash_T19' and int(r['step']) == s]):.4f}"
                  for s in (500, 1000, 2000, 5000, 10000) if s in h))
    w("")


def sec_B(out, w):
    S = "B/summary.csv"
    meta = rj(os.path.join(out, "B", "meta.json"))
    w(f"## 實驗 B：訓練影像張數（hash_T19，5000 步，seeds {', '.join(map(str, meta['seeds']))}）\n")
    w(f"最終測試 PSNR、深度＝全部 25 張測試視角；曲線最佳值與「最佳 − 最終」在固定的 {len(meta['curve_test_views'])} 張子集 "
      f"{meta['curve_test_views']} 上比（每 {meta['curve_eval_every']} 步）{src('B/meta.json', 'curve_test_views, curve_eval_every')}。\n")
    w("| 張數 | 最終測試 PSNR (dB) | 曲線最佳 PSNR | 最佳步數（seed 平均） | 最佳 − 最終 | 訓練影像 PSNR | med |誤差| 中位數 | med |誤差| 平均 |")
    w("|---|---|---|---|---|---|---|---|")
    for r in rd(os.path.join(out, S)):
        f = f"n_views={r['n_views']}"
        drop = float(r["best_psnr_mean"]) - float(r["final_psnr_sub_mean"])
        w(f"| {r['n_views']} | {f_(r['final_psnr_mean'])} ± {f_(r['final_psnr_std'])} {src(S, 'final_psnr_mean, final_psnr_std', f)} "
          f"| {f_(r['best_psnr_mean'])} ± {f_(r['best_psnr_std'])} {src(S, 'best_psnr_mean, best_psnr_std', f)} "
          f"| {f_(r['best_step_mean'], 0)} {src(S, 'best_step_mean', f)} "
          f"| {drop:.2f} {src(S, 'best_psnr_mean − final_psnr_sub_mean', f)} "
          f"| {f_(r['train_psnr_mean'])} ± {f_(r['train_psnr_std'])} {src(S, 'train_psnr_mean, train_psnr_std', f)} "
          f"| {f_(r['final_med_abs_med_mean'], 4)} {src(S, 'final_med_abs_med_mean', f)} "
          f"| {f_(r['final_med_mae_mean'], 4)} {src(S, 'final_med_mae_mean', f)} |")
    w(f"\n- 子集規則：{meta['subset_rule']} {src('B/meta.json', 'subset_rule')}；訓練影像 PSNR 用的 3 張：{meta['train_psnr_views']} "
      f"{src('B/meta.json', 'train_psnr_views')}\n")


def ray_numbers(path):
    rows = rd(path)
    t = np.array([float(r["t"]) for r in rows])
    w = np.array([float(r["w"]) for r in rows])
    T = np.array([float(r["T"]) for r in rows])
    sig = np.array([float(r["sigma"]) for r in rows])
    de = np.array([float(r["delta"]) for r in rows])
    gt = float(rows[0]["gt_depth"])
    wmax = float(t[int(np.argmax(w))])
    Tn = T * np.exp(-sig * de)
    cross = np.nonzero((T > 0.5) & (Tn <= 0.5))[0]
    tmed = float(t[cross[0]] + math.log(2 * T[cross[0]]) / sig[cross[0]]) if len(cross) else float("nan")
    texp = float((w * (t + de / 2)).sum())
    return wmax - gt, tmed - gt, texp - gt, gt, float(w.sum())


def c3_rays(out):
    """The C3 single-ray numbers (final model, seed 0, the samples of C/ray_{name}.csv): one source for both the
    summary.md table and judgement.json.  Positions are distances t along the ray (scene units)."""
    res = {}
    for name, r in rj(os.path.join(out, "C", "rays.json"))["rays"].items():
        p = os.path.join(out, "C", f"ray_{name}.csv")
        if not os.path.exists(p):
            continue
        a, b, c, gt, sw = ray_numbers(p)
        res[name] = dict(gt_depth=gt, med_depth=b + gt, wmax_depth=a + gt, exp_depth=c + gt, med_minus_gt=b,
                         wmax_minus_gt=a, exp_minus_gt=c, sum_w=sw, test_view=r["test_view"], row=r["row"], col=r["col"])
    return res


def sec_C(out, w):
    meta = rj(os.path.join(out, "C", "meta.json"))
    M = "C/slice_metrics.csv"
    w("## 實驗 C：幾何怎麼長出來（hash_T19 seed 0）\n")
    w(f"- 切面高度 z = {meta['slice']['z']}、δ₀ = {meta['delta0']:.5f} {src('C/meta.json', 'slice.z, delta0')}；"
      f"快照測試視角 {meta['test_view_ids']} {src('C/meta.json', 'test_view_ids')}\n")
    w("| 步數 | IoU（α > 0.5 對 GT 佔據） | 漂浮雜點比例 |")
    w("|---|---|---|")
    for r in rd(os.path.join(out, M)):
        f = f"step={r['step']}"
        w(f"| {r['step']} | {f_(r['iou'], 3)} {src(M, 'iou', f)} | {f_(r['floater_frac'], 3)} {src(M, 'floater_frac', f)} |")
    J["C_slice_z"] = float(meta["slice"]["z"])
    J["C3_rays"] = cr = c3_rays(out)
    w("\n單條光線（最終模型，512 個等距樣本；位置 − GT 深度，場景單位）：\n")
    w("| 光線 | 像素（視角, 列, 行） | w 最大的位置 − GT | T = 0.5 的位置 − GT | exp − GT | Σw |")
    w("|---|---|---|---|---|---|")
    for name, r in cr.items():
        p = f"C/ray_{name}.csv"
        a, b, c, sw = r["wmax_minus_gt"], r["med_minus_gt"], r["exp_minus_gt"], r["sum_w"]
        w(f"| {name} | ({r['test_view']}, {r['row']}, {r['col']}) {src('C/rays.json', 'test_view, row, col', name)} "
          f"| {sg(a)} {src(p, 'argmax w of t − gt_depth')} | {sg(b)} {src(p, 'T, sigma, delta → T=0.5 crossing − gt_depth')} "
          f"| {sg(c)} {src(p, 'sum w (t + delta/2) − gt_depth')} | {f_(sw, 3)} {src(p, 'sum w')} |")
    w("")
    SH, SHM = "C/slice_shell_metrics.csv", "C/slice_shell_meta.json"
    if exists(out, SH) and exists(out, SHM):
        sm_ = rj(os.path.join(out, SHM))
        pdf = sm_["predicted_occupied"]
        w("**事後補加（SPEC 判定門檻第 16 條：看過正式 run 的切面之後才加，只做描述，不是事前登記的判定）**："
          f"GT 佔據像素分 shell（−{sm_['shell_width']} ≤ SDF < 0）與 interior（SDF < −{sm_['shell_width']}）；"
          f"「預測佔據」＝ α₀ = 1 − exp(−σ δ₀) > 0.5，也就是 σ > ln 2 / δ₀ = {pdf['sigma_threshold']:.2f}"
          f"（δ₀ = {pdf['delta0']:.5f}，與 IoU、`n_pred_occupied` 同一定義）{src(SHM, 'predicted_occupied, shell_width')}\n")
        w("| 步數 | shell 召回率 | interior 召回率 | 精確率 | shell 像素數 | interior 像素數 |")
        w("|---|---|---|---|---|---|")
        shr = rd(os.path.join(out, SH))
        for r in shr:
            f = f"step={r['step']}"
            w(f"| {r['step']} | {f_(r['shell_recall'] or 'nan', 3)} {src(SH, 'shell_recall', f)} "
              f"| {f_(r['interior_recall'] or 'nan', 3)} {src(SH, 'interior_recall', f)} "
              f"| {f_(r['precision'] or 'nan', 3)} {src(SH, 'precision', f)} | {r['n_shell']} | {r['n_interior']} |")
        fin = shr[-1]
        th = sm_["thresholds"]
        ok = bool(sm_["hollow_wording_ok"])
        J["C_shell"] = dict(shell_recall_final=float(fin["shell_recall"]), interior_recall_final=float(fin["interior_recall"]),
                            precision_final=float(fin["precision"]), hollow_wording_ok=ok, final_step=int(fin["step"]),
                            thresholds=th, post_hoc=True, sigma_threshold=pdf["sigma_threshold"], delta0=pdf["delta0"])
        w(f"\n- 第 {fin['step']} 步：shell 召回率 {float(fin['shell_recall']):.3f}（門檻 ≥ {th['shell_recall_min']}）、interior 召回率 "
          f"{float(fin['interior_recall']):.3f}（≤ {th['interior_recall_max']}）、精確率 {float(fin['precision']):.3f}"
          f"（≥ {th['precision_min']}）{src(SH, 'shell_recall, interior_recall, precision', 'step=' + fin['step'])} → "
          + ("**三者都成立：可以說「輪廓對上了、內部大多是空的」**" if ok else
             "**未三者都成立：只報 IoU 與這三個數字，不加「內部是空的」這類描述**") + "\n")


def sec_D(out, w):
    B = "D/bias.csv"
    meta = rj(os.path.join(out, "D", "meta.json"))
    rows = rd(os.path.join(out, B))
    g = defaultdict(list)
    for r in rows:
        g[(r["model"], int(r["train_samples"]), int(r["eval_samples"]))].append(r)
    w(f"## 實驗 D：期望深度偏近與取樣間距（5000 步，seeds {', '.join(map(str, meta['seeds']))}；平均 ± 樣本標準差）\n")
    w("| 模型 | 訓練 S | 評估 S | PSNR | exp 帶號中位數 | expn（exp/Σw）帶號中位數 | Σw 中位數 | med 帶號中位數 | exp |誤差| 中位數 | med |誤差| 中位數 | 前方 > 0.02 的權重 | 前方 > 0.05 的權重 | δ̄ | exp 帶號 / δ̄ |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (m, s, e), rs in sorted(g.items(), key=lambda kv: (kv[0][0] != "hash_T19", kv[0][1], kv[0][2])):
        f = f"model={m}, train_samples={s}, eval_samples={e}, {len(rs)} seeds"
        w(f"| {m} | {s} | {e} | {ms([r['psnr_db'] for r in rs])[0]} {src(B, 'psnr_db', f)} "
          f"| {ms_sg([r['exp_signed_med'] for r in rs])} {src(B, 'exp_signed_med', f)} "
          f"| {ms_sg([r['expn_signed_med'] for r in rs])} {src(B, 'expn_signed_med', f)} "
          f"| {ms([r['acc_med'] for r in rs], 4)[0]} {src(B, 'acc_med', f)} "
          f"| {ms_sg([r['med_signed_med'] for r in rs])} {src(B, 'med_signed_med', f)} "
          f"| {ms([r['exp_abs_med'] for r in rs], 4)[0]} {src(B, 'exp_abs_med', f)} "
          f"| {ms([r['med_abs_med'] for r in rs], 4)[0]} {src(B, 'med_abs_med', f)} "
          f"| {ms([r['front_mass_002'] for r in rs], 3)[0]} {src(B, 'front_mass_002', f)} "
          f"| {ms([r['front_mass_005'] for r in rs], 3)[0]} {src(B, 'front_mass_005', f)} "
          f"| {float(rs[0]['mean_delta']):.5f} {src(B, 'mean_delta', f)} "
          f"| {ms_sg([r['ratio_exp'] for r in rs], 2)} {src(B, 'ratio_exp', f)} |")
    w("")


def sec_E(out, w):
    V = "E/vertex_classes.csv"
    G = "E/grad_share.csv"
    D = "E/slot_duel.csv"
    w("## 實驗 E：3D 的碰撞與梯度歸屬\n")
    if exists(out, "E", "meta.json"):
        em = rj(os.path.join(out, "E", "meta.json"))
        if "sigma_init_mean" in em:
            w(f"- 訓練前（hash_T19 seed 0 初始化）：[-1,1]³ 均勻 10⁵ 點的 σ 最小 {em['sigma_init_min']:.4f}、最大 {em['sigma_init_max']:.4f}、"
              f"平均 {em['sigma_init_mean']:.4f} {src('E/meta.json', 'sigma_init_min, sigma_init_max, sigma_init_mean')}；"
              f"測試視角有表面像素上 Σw 的中位數 {em['acc_init_med']:.4f} {src('E/meta.json', 'acc_init_med')}；"
              f"density activation：{em['density_activation']['name']} {src('E/meta.json', 'density_activation')}\n")
    vrows = rd(os.path.join(out, V))
    for lt in ("19", "15"):
        rs = [r for r in vrows if r["log2T"] == lt]
        nd = sum(int(r["is_dense"]) for r in rs)
        w(f"**E1，T = 2^{lt}**（前 {nd} 層 1:1 索引）{src(V, 'is_dense', 'log2T=' + lt)}\n")
        w("| 層 | N_l | surface | empty | inside | surface 占比 | 碰撞率 | surface 列的其他格點數 | 其中 empty | 其中 inside | 其中 surface |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            if r["is_dense"] == "1":
                continue
            f = f"log2T={lt}, level={r['level']}"
            tot = int(r["n_surface"]) + int(r["n_empty"]) + int(r["n_inside"])
            w(f"| {r['level']} | {r['N_l']} | {int(r['n_surface']):,} | {int(r['n_empty']):,} | {int(r['n_inside']):,} "
              f"| {int(r['n_surface']) / tot * 100:.2f}% | {float(r['collision_rate']) * 100:.1f}% "
              f"| {f_(r['mean_others_per_surface_slot'])} | {float(r['frac_others_empty']) * 100:.1f}% "
              f"| {float(r['frac_others_inside']) * 100:.1f}% | {float(r['frac_others_surface']) * 100:.1f}% |")
        w(f"\n來源：{src(V, 'n_surface, n_empty, n_inside, collision_rate, mean_others_per_surface_slot, frac_others_*', 'log2T=' + lt)}\n")
    grows = rd(os.path.join(out, G))
    agg = defaultdict(list)
    levels = defaultdict(set)
    for r in grows:
        key = (r["log2T"], int(r["step"]), r["level"], r["class"])
        agg[key].append(r)
        if r["level"] != "all":
            levels[r["log2T"]].add(int(r["level"]))
    for lt in ("19", "15"):
        if not levels[lt]:
            continue
        fin = str(max(levels[lt]))
        w(f"**E2，T = 2^{lt}**：個數占比／取樣次數占比／梯度量級占比（三 seed 平均）\n")
        w("| step | 層 | surface | empty | inside | empty 的 grad_frac / vertex_frac |")
        w("|---|---|---|---|---|---|")
        for st in sorted({k[1] for k in agg if k[0] == lt}):
            for lv_name, lv in (("all（所有 hash 層合併）", "all"), (f"{fin}（最細）", fin)):
                cells = []
                vals = {}
                for c in ("surface", "empty", "inside"):
                    vals[c] = {col: np.mean([float(r[col]) for r in agg[(lt, st, lv, c)]])
                               for col in ("vertex_frac", "visit_frac", "grad_frac")}
                    cells.append(f"{vals[c]['vertex_frac'] * 100:.2f}%／{vals[c]['visit_frac'] * 100:.1f}%／"
                                 f"{vals[c]['grad_frac'] * 100:.1f}%")
                ratio = vals["empty"]["grad_frac"] / vals["empty"]["vertex_frac"]
                w(f"| {st} | {lv_name} | " + " | ".join(cells) + f" | {ratio:.3f} |")
        w(f"\n來源：{src(G, 'vertex_frac, visit_frac, grad_frac', 'log2T=' + lt + ', level=all or finest, mean over seeds')}"
          "（level=all：各層原始量先加總再算占比）\n")
    drows = rd(os.path.join(out, D))
    w("**E3，T = 2^15 同列對決**：surface 格點的梯度占比（每列一個值，三 seed 合併）\n")
    w("| step | 層 | 列數 | Q1 | 中位數 | Q3 |")
    w("|---|---|---|---|---|---|")
    dd = defaultdict(list)
    for r in drows:
        if r["surface_grad_frac"] != "":
            dd[(int(r["step"]), int(r["level"]))].append(float(r["surface_grad_frac"]))
    for (st, lv), v in sorted(dd.items()):
        q1, q2, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        w(f"| {st} | {lv} | {len(v)} | {q1:.3f} | {q2:.3f} | {q3:.3f} |")
    w(f"\n來源：{src(D, 'surface_grad_frac', 'per step and level, 3 seeds pooled, empty values (no gradient) left out')}")
    if dd:
        finest = max(lv for _, lv in dd)
        v = dd.get((5000, finest), [])
        if v:
            q1, q2, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            side = (q1 > 0.5) or (q3 < 0.5)
            w(f"- **門檻判定（SPEC E3）**：最細層 {finest}、step 5000、三 seed 合併 Q1 = {q1:.3f}、中位數 = {q2:.3f}、Q3 = {q3:.3f} "
              f"{src(D, 'surface_grad_frac', f'step=5000, level={finest}, 3 seeds pooled')} → Q1–Q3 "
              f"{'整段在 0.5 的同一側（' + ('高於' if q1 > 0.5 else '低於') + ' 0.5）：可以用 E3 的畫面' if side else '跨過 0.5：不用 E3 的畫面，只報 E1、E2'}")
    w("")


def sec_F(out, w):
    V = "F/viewdep.csv"
    rows = rd(os.path.join(out, V))
    g = defaultdict(list)
    for r in rows:
        g[(r["variant"], r["region"])].append(float(r["psnr_db"]))
    w("## 實驗 F：拿掉方向輸入（10 000 步；平均 ± 樣本標準差）\n")
    w("| variant | 整張 | 球 | 其餘 |")
    w("|---|---|---|---|")
    for v in sorted({k[0] for k in g}):
        w(f"| {v} | " + " | ".join(f"{ms(g[(v, reg)])[0]} {src(V, 'psnr_db', f'variant={v}, region={reg}')}"
                                     for reg in ("all", "sphere", "rest")) + " |")
    a = np.array(g[("with_dir", "sphere")])
    b = np.array(g[("no_dir", "sphere")])
    diff = a.mean() - b.mean()
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    thr = 2 * max(sa, sb)
    w(f"\n- **門檻判定（SPEC F）**：球區域 PSNR 差（有方向 − 無方向）= {diff:.2f} dB；兩組樣本標準差 {sa:.2f}／{sb:.2f} dB，"
      f"較大者的 2 倍 = {thr:.2f} dB {src(V, 'psnr_db', 'region=sphere, variant=with_dir vs no_dir, 3 seeds')} → "
      f"{'差值大於門檻：放對照畫面' if diff > thr else '差值未超過門檻：不放畫面，旁白只照實報差值'}\n")


def sec_hero(out, w):
    m = rj(os.path.join(out, "hero", "meta.json"))
    H = "hero/meta.json"
    ft, tt = m["final_test"], m["turntable"]
    w("## hero（800×800，seed 0）\n")
    tr = m["settings"]["train"]
    w(f"- 設定：{tr['batch_rays']} 光線 × {tr['n_samples']} 樣本、{tr['steps']} 步、N_max {m['settings']['cfg']['n_max']} "
      f"{src(H, 'settings')}；訓練 {m['train_wall_s']:.0f} s、每步 {m['ms_per_step']:.1f} ms {src(H, 'train_wall_s, ms_per_step')}")
    w(f"- 測試 PSNR {ft['psnr_db']:.2f} dB（25 張、128 樣本）{src(H, 'final_test.psnr_db')}；512 樣本（像素子集）med 帶號中位數 "
      f"{m['final_test_s512']['med_signed_med']:+.4f}、exp 帶號中位數 {m['final_test_s512']['exp_signed_med']:+.4f} "
      f"{src(H, 'final_test_s512.med_signed_med, exp_signed_med')}；med |誤差| 中位數 {ft['med_abs_med']:.4f}、exp 帶號中位數 "
      f"{ft['exp_signed_med']:+.4f}、med 帶號中位數 {ft['med_signed_med']:+.4f} {src(H, 'final_test.med_abs_med, exp_signed_med, med_signed_med')}")
    w(f"- turntable {tt['frames']} 格平均 PSNR {tt['psnr_mean']:.2f} dB（{tt['psnr_min']:.2f}–{tt['psnr_max']:.2f}）"
      f"{src(H, 'turntable.psnr_mean, psnr_min, psnr_max')}；相機離最近的訓練／測試相機 {tt['min_angle_to_train_or_test_camera_deg']:.2f}° "
      f"{src(H, 'turntable.min_angle_to_train_or_test_camera_deg')}\n")


def sec_judge(out, w):
    """SPEC「事前定下的判定門檻」: mechanical decisions with the numbers they use."""
    w("## 判定（SPEC「事前定下的判定門檻」，機械判定）\n")
    # 1. E3
    D = "E/slot_duel.csv"
    if exists(out, D):
        rows = rd(os.path.join(out, D))
        lv = max(int(r["level"]) for r in rows)
        v = [float(r["surface_grad_frac"]) for r in rows if int(r["step"]) == 5000 and int(r["level"]) == lv
             and r["surface_grad_frac"] != ""]
        if v:
            q1, q2, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            ok = q1 > 0.5 or q3 < 0.5
            J.update(E3_show=ok, E3_q1=q1, E3_median=q2, E3_q3=q3, E3_level=lv, E3_n_rows=len(v), E3_step=5000)
            w(f"1. **E3 上不上畫面**：層 {lv}、step 5000、{len(v)} 列（三 seed 合併）Q1 = {q1:.3f}、中位數 = {q2:.3f}、Q3 = {q3:.3f} "
              f"{src(D, 'surface_grad_frac', f'step=5000, level={lv}')} → "
              + ("**用 E3 畫面**（Q1–Q3 整段在 0.5 同一側）" if ok else "**不用 E3 畫面**（Q1–Q3 跨過 0.5），只報 E1、E2"))
        else:
            J.update(E3_show=None, E3_reason="no rows at step 5000 on the finest level")
            w("1. **E3**：無法判定（step 5000 最細層沒有資料）")
    else:
        J.update(E3_show=None, E3_reason="E/slot_duel.csv missing")
        w("1. **E3**：無法判定（缺 E/slot_duel.csv）")
    # 2. F
    V = "F/viewdep.csv"
    if exists(out, V):
        g = defaultdict(list)
        for r in rd(os.path.join(out, V)):
            g[(r["variant"], r["region"])].append(float(r["psnr_db"]))
        a, b = np.array(g[("with_dir", "sphere")]), np.array(g[("no_dir", "sphere")])
        if len(a) > 1 and len(b) > 1:
            diff, sa, sb = a.mean() - b.mean(), a.std(ddof=1), b.std(ddof=1)
            thr = 2 * max(sa, sb)
            J.update(F_show=bool(diff > thr), F_sphere_diff_db=diff, F_std_with_dir=sa, F_std_no_dir=sb, F_threshold_db=thr,
                     F_region_means={reg: {var: float(np.mean(g[(var, reg)])) if g[(var, reg)] else None
                                           for var in ("with_dir", "no_dir")} for reg in ("all", "sphere", "rest")},
                     F_n_seeds=[len(a), len(b)])
            w(f"2. **F 上不上畫面**：球區域 PSNR 差 {diff:.3f} dB（with_dir {a.mean():.3f} − no_dir {b.mean():.3f}），樣本標準差 "
              f"{sa:.3f}／{sb:.3f}，門檻 2 × {max(sa, sb):.3f} = {thr:.3f} dB {src(V, 'psnr_db', 'region=sphere')} → "
              + ("**放對照畫面**" if diff > thr else "**不放畫面**，旁白只照實報差值"))
        else:
            J.update(F_show=None, F_reason="fewer than 2 seeds")
            w("2. **F**：無法判定（seed 數不足）")
    else:
        J.update(F_show=None, F_reason="F/viewdep.csv missing")
        w("2. **F**：無法判定（缺 F/viewdep.csv）")
    # 3-4. E2
    G = "E/grad_share.csv"
    if exists(out, G):
        rows = [r for r in rd(os.path.join(out, G)) if r["level"] == "all"]
        m = defaultdict(list)
        for r in rows:
            m[(r["log2T"], int(r["step"]), r["class"])].append(r)

        def val(lt, st, c, col):
            return float(np.mean([float(r[col]) for r in m[(lt, st, c)]]))
        if m.get(("19", 5000, "empty")):
            J["E2_merged_step5000_T19"] = {c: dict(vertex_frac=val("19", 5000, c, "vertex_frac"),
                                                   visit_frac=val("19", 5000, c, "visit_frac"),
                                                   grad_frac=val("19", 5000, c, "grad_frac"))
                                           for c in ("surface", "empty", "inside")}
            w(f"3. **E2 合併算法**：`level=all` 列＝各 hash 層的格點數／取樣次數／梯度量級先加總再算占比。主圖（T = 2^19、step 5000，三 seed 平均）"
              f"{src(G, 'vertex_frac, visit_frac, grad_frac', 'log2T=19, step=5000, level=all')}："
              + "；".join(f"{c} 個數 {val('19', 5000, c, 'vertex_frac') * 100:.2f}%、取樣 {val('19', 5000, c, 'visit_frac') * 100:.1f}%、"
                          f"梯度 {val('19', 5000, c, 'grad_frac') * 100:.1f}%" for c in ("surface", "empty", "inside")))
            for lt in ("19", "15"):
                if not m.get((lt, 100, "empty")) or not m.get((lt, 5000, "empty")):
                    continue
                r1 = val(lt, 100, "empty", "grad_frac") / val(lt, 100, "empty", "vertex_frac")
                r2 = val(lt, 5000, "empty", "grad_frac") / val(lt, 5000, "empty", "vertex_frac")
                cross = (r1 - 0.5) * (r2 - 0.5) < 0
                key = "E2_promote_step_contrast" + ("" if lt == "19" else "_T15")
                J[key] = bool(cross)
                J[key + "_numbers"] = dict(empty_rv_step100=r1, empty_rv_step5000=r2, threshold=0.5, log2T=int(lt))
                w(f"4. **E2 步數對比（T = 2^{lt}{'，主' if lt == '19' else '，補充'}）**：empty 的 grad_frac / vertex_frac 在 step 100 = {r1:.3f}、"
                  f"step 5000 = {r2:.3f} {src(G, 'grad_frac / vertex_frac', f'log2T={lt}, level=all, class=empty, mean over seeds')} → "
                  + ("**分落 0.5 兩側：「早期 vs 後期」畫成主圖**" if cross else "**沒有分落 0.5 兩側：只用一句旁白帶過**"))
        else:
            J.update(E2_promote_step_contrast=None, E2_reason="no level=all rows at step 5000")
            w("3–4. **E2**：無法判定（缺 level=all 的 step 5000 資料）")
    else:
        J.update(E2_promote_step_contrast=None, E2_reason="E/grad_share.csv missing")
        w("3–4. **E2**：無法判定（缺 E/grad_share.csv）")
    # 5. B
    S = "B/summary.csv"
    if exists(out, S):
        b = {int(r["n_views"]): r for r in rd(os.path.join(out, S))}
        if all(n in b for n in (3, 5, 12, 100)):
            t100 = float(b[100]["train_psnr_mean"])
            t3 = float(b[3]["train_psnr_mean"])
            if t3 >= t100 - 3:
                pick, why = 3, f"n = 3 的訓練影像 PSNR {t3:.2f} 不低於 n = 100 的 {t100:.2f} − 3"
            else:
                cand = [n for n in sorted(b) if float(b[n]["train_psnr_mean"]) >= t100 - 3]
                pick = cand[0] if cand else None
                why = f"n = 3 的訓練影像 PSNR {t3:.2f} 比 n = 100 的 {t100:.2f} 低超過 3 dB，改用最小的合格 n"
            J.update(B_compare_n=pick, B_compare_n_numbers=dict(train_psnr_n3=t3, train_psnr_n100=t100, margin_db=3.0))
            J["B_per_n"] = {n: dict(train_psnr_mean=float(r["train_psnr_mean"]), final_psnr_mean=float(r["final_psnr_mean"]),
                                    final_psnr_std=float(r["final_psnr_std"]), best_psnr_mean=float(r["best_psnr_mean"]),
                                    best_step_mean=float(r["best_step_mean"]),
                                    final_psnr_sub_mean=float(r["final_psnr_sub_mean"]),
                                    final_med_abs_med_mean=float(r["final_med_abs_med_mean"]))
                            for n, r in sorted(b.items())}
            w(f"5a. **B 第 5 段對照的 n**：{why} {src(S, 'train_psnr_mean', 'n_views=3, 100')} → **n = {pick}**")
            f100, f3, f5 = (float(b[n]["final_psnr_mean"]) for n in (100, 3, 5))
            ok = f3 < f100 - 10 and f5 < f100 - 10
            J.update(B_breaks=bool(ok), B_breaks_numbers=dict(final_psnr_n3=f3, final_psnr_n5=f5, final_psnr_n100=f100,
                                                               margin_db=10.0),
                     B_mid_n=12)
            w(f"5b. **B 能不能用「breaks」**：最終測試 PSNR n = 3 {f3:.2f}、n = 5 {f5:.2f}、n = 100 {f100:.2f} dB "
              f"{src(S, 'final_psnr_mean', 'n_views=3, 5, 100')}；差 {f100 - f3:.2f}／{f100 - f5:.2f} dB → "
              + ("**兩者都低 10 dB 以上：可以用**" if ok else "**未兩者都低 10 dB 以上：不用，照數字講**"))
            w(f"5c. **B 中間張數固定 n = 12**：最終測試 PSNR {float(b[12]['final_psnr_mean']):.2f} ± {float(b[12]['final_psnr_std']):.2f} dB、"
              f"訓練影像 PSNR {float(b[12]['train_psnr_mean']):.2f} dB {src(S, 'final_psnr_mean, final_psnr_std, train_psnr_mean', 'n_views=12')}")
        else:
            J.update(B_compare_n=None, B_breaks=None, B_reason="rows for n = 3/5/12/100 missing")
            w("5. **B**：無法判定（缺 n = 3／5／12／100 的列）")
    else:
        J.update(B_compare_n=None, B_breaks=None, B_reason="B/summary.csv missing")
        w("5. **B**：無法判定（缺 B/summary.csv）")
    # 6. D
    Bc = "D/bias.csv"
    if exists(out, Bc):
        rows = rd(os.path.join(out, Bc))
        sel = [r for r in rows if r["model"] == "hash_T19" and r["train_samples"] == "128" and r["eval_samples"] == "2048"]
        if len(sel) >= 2:
            md = float(sel[0]["mean_delta"])
            stat = {}
            for k in ("exp_signed_med", "expn_signed_med", "med_signed_med"):
                v = np.array([float(r[k]) for r in sel])
                mean, sd = v.mean(), v.std(ddof=1)
                biased = abs(mean) > 2 * sd and abs(mean) > 0.1 * md
                consistent = bool(np.all(np.sign(v) == np.sign(mean)))
                stat[k] = (mean, sd, biased, consistent)
            acc = np.array([float(r["acc_med"]) for r in sel])
            full = acc.mean() >= 0.99
            f = "model=hash_T19, train_samples=128, eval_samples=2048"
            w(f"6. **D（hash_T19、訓練 S = 128、評估 2048 樣本，{len(sel)} seeds）**：δ̄ = {md:.5f}，「偏」＝|平均| > 2×標準差 且 > 0.1 δ̄ = {0.1 * md:.5f} "
              f"{src(Bc, 'exp_signed_med, expn_signed_med, med_signed_med, acc_med, mean_delta', f)}")
            for k, (mean, sd, bi, co) in stat.items():
                w(f"   - {k}：平均 {mean:+.5f}、樣本標準差 {sd:.5f} → {'偏' if bi else '不偏'}；三 seed 方向{'一致' if co else '不一致'}")
            w(f"   - acc_med：三 seed 平均 {acc.mean():.4f}（最小 {acc.min():.4f}）→ {'≥ 0.99（Σw 接近 1）' if full else '< 0.99'}")
            e, en, mm = stat["exp_signed_med"], stat["expn_signed_med"], stat["med_signed_med"]
            note = None
            if en[2] and not mm[2] and full:
                br, code, used, sgn = "(a) 表面前方的權重尾巴", "a", [en], np.sign(en[0])
            elif e[2] and not en[2]:
                br, code, used, sgn = "(a′) 沒積滿", "a_prime", [e], np.sign(e[0])
            elif mm[2] and en[2] and np.sign(mm[0]) == np.sign(en[0]):
                br, code, used, sgn = "(b) 表面偏近", "b", [mm, en], np.sign(mm[0])
            elif mm[2] and en[2]:  # SPEC item 15(b): med and expn biased in opposite directions -> (c)
                br, code, used, sgn = (f"(c) med 與 expn 都偏但方向相反（med {mm[0]:+.5f}、expn {en[0]:+.5f}；第 15(b) 條：(b) 需同號）",
                                       "c", [], None)
                note = "med and expn both biased but with opposite signs (SPEC item 15(b)) -> c"
            else:
                br, code, used, sgn = "(c) 其他", "c", [], None
            raw = code
            if used and not all(u[3] for u in used):
                br = f"(c) 三 seed 方向不一致（原本符合 {br}）"
                note = f"seeds disagree in sign (would be {raw}) -> c"
                code, sgn = "c", None
            if code == "a_prime" and e[0] > 0:  # the script treats (a′) with a positive exp bias as (c)
                br = f"(c)（原始標籤 (a′)：exp 平均 {e[0]:+.5f} 為正，Σw 沒積滿只會讓 exp 偏近，講稿把這種情況當 (c)）"
                note = "raw branch a_prime but the exp bias is positive (far); handled as c in the script"
                code, sgn = "c", None
            J.update(D_branch=code, D_branch_raw=raw, D_note=note, D_sign=int(sgn) if sgn is not None and sgn != 0 else None,
                     D_numbers=dict(n_seeds=len(sel), mean_delta=md, threshold_abs=0.1 * md,
                                    acc_med_mean=float(acc.mean()), acc_med_min=float(acc.min()), acc_full=bool(full),
                                    **{f"{k}_{q}": v for k, (mean, sd, bi, co) in stat.items()
                                       for q, v in (("mean", mean), ("std", sd), ("biased", bi), ("seeds_consistent", co))}))
            J["D"] = dict(mean_delta=md, exp_signed_mean=e[0], exp_signed_std=e[1], expn_signed_mean=en[0],
                          expn_signed_std=en[1], med_signed_mean=mm[0], med_signed_std=mm[1], acc_med=float(acc.mean()),
                          abs_expn_by_S={}, n_seeds=len(sel),
                          selection="model=hash_T19, train_samples=128, eval_samples=2048")
            w(f"   - **分支判定 → {br}**" + ("：只報數字、不講原因" if br.startswith("(c)") else ""))
            grp = {}
            for S_ in ("64", "128", "256"):
                rs = [float(r["expn_signed_med"]) for r in rows if r["model"] == "hash_T19" and r["train_samples"] == S_
                      and r["eval_samples"] == "2048"]
                if rs:
                    grp[int(S_)] = abs(float(np.mean(rs)))
            J["D"]["abs_expn_by_S"] = {str(k): v for k, v in grp.items()}
            if len(grp) == 3:
                mono = grp[64] > grp[128] > grp[256]
                J.update(D_related_to_gap=bool(mono))
                w(f"   - **和取樣間距有關？** |expn_signed_med|（三 seed 平均，評估 2048）S = 64：{grp[64]:.5f}、128：{grp[128]:.5f}、"
                  f"256：{grp[256]:.5f} {src(Bc, 'expn_signed_med', 'model=hash_T19, eval_samples=2048, train_samples=64/128/256')} → "
                  + ("**隨 S 增加單調變小：可以說和取樣間距有關**" if mono else "**不是單調變小：不說和取樣間距有關**"))
            else:
                J.update(D_related_to_gap=None)
                w("   - 和取樣間距有關：無法判定（缺 S = 64／128／256 其中一組）")
        else:
            J.update(D_branch=None, D_sign=None, D_related_to_gap=None, D_reason="fewer than 2 seeds of hash_T19 S=128 eval 2048")
            w("6. **D**：無法判定（hash_T19、S = 128、評估 2048 的列不足 2 個 seed）")
    else:
        J.update(D_branch=None, D_sign=None, D_related_to_gap=None, D_reason="D/bias.csv missing")
        w("6. **D**：無法判定（缺 D/bias.csv）")
    # 7. E2 wording thresholds
    def word(r):
        return "遠低於" if r < 0.5 else ("遠高於" if r > 2 else "差不多")

    def letter(r):
        return "L" if r < 0.5 else ("H" if r > 2 else "M")
    if exists(out, G):
        rows = [r for r in rd(os.path.join(out, G)) if r["level"] == "all" and r["log2T"] == "19" and r["step"] == "5000"]
        if rows:
            w(f"7. **E2 措辭**（T = 2^19、step 5000、level=all、三 seed 平均；r < 0.5「遠低於」、0.5–2「差不多」、> 2「遠高於」）"
              f"{src(G, 'grad_frac, vertex_frac, visit_frac', 'log2T=19, step=5000, level=all, mean over seeds')}：")
            for c in ("surface", "empty", "inside"):
                rs = [r for r in rows if r["class"] == c]
                gf = np.mean([float(r["grad_frac"]) for r in rs])
                vf = np.mean([float(r["vertex_frac"]) for r in rs])
                sf = np.mean([float(r["visit_frac"]) for r in rs])
                r1, r2 = gf / vf, gf / sf
                both = "" if word(r1) == word(r2) else "（兩個比值的結論不同：兩個都講）"
                w(f"   - {c}：grad_frac / vertex_frac = {r1:.3f} → 梯度占比**{word(r1)}**個數占比；grad_frac / visit_frac = {r2:.3f} → "
                  f"**{word(r2)}**取樣次數占比{both}")
                if c == "empty":
                    holds = r1 < 0.5 and r2 < 0.5
                    concl = ("**論文的說法在這個場景、step 5000 成立**（empty 的兩個比值都 < 0.5；早期是否成立看下一行的 step 100 類別代碼，SPEC 要求分階段講）" if holds else
                             "**不判「論文的說法在這個場景、step 5000 成立」**（empty 的兩個比值沒有都 < 0.5）")
            w(f"   - 實驗 E 結論（SPEC：empty 的 grad_frac/vertex_frac 與 grad_frac/visit_frac 都 < 0.5 才成立）→ {concl}")
            J.update(E_paper_holds=bool(holds))
            # class letters (L: r < 0.5, M: 0.5-2, H: > 2) of (r_v, r_s), T = 2^19, level=all, seed mean
            allr = [r for r in rd(os.path.join(out, G)) if r["level"] == "all" and r["log2T"] == "19"]
            for st in (100, 1000, 5000):
                byc = {}
                for c in ("surface", "empty", "inside"):
                    rs = [r for r in allr if int(r["step"]) == st and r["class"] == c]
                    if not rs:
                        continue
                    gf = np.mean([float(r["grad_frac"]) for r in rs])
                    rv = gf / np.mean([float(r["vertex_frac"]) for r in rs])
                    rs_ = gf / np.mean([float(r["visit_frac"]) for r in rs])
                    byc[c] = letter(rv) + letter(rs_)
                if byc:
                    if st in (100, 5000):
                        J[f"E2_class_{st}"] = byc.get("empty")
                    J[f"E2_class_{st}_by_class"] = byc
            w(f"   - 類別代碼（r_v、r_s 各一個字母：L < 0.5、M 0.5–2、H > 2；T = 2^19、level=all、三 seed 平均）：empty 在 step 100 = "
              f"**{J.get('E2_class_100')}**、step 5000 = **{J.get('E2_class_5000')}**；全部類別："
              + "；".join(f"step {st} " + "、".join(f"{c} {v}" for c, v in J.get(f'E2_class_{st}_by_class', {}).items())
                         for st in (100, 1000, 5000)) + f" {src(G, 'grad_frac, vertex_frac, visit_frac', 'log2T=19, level=all, mean over seeds')}")
            c100 = J.get("E2_class_100")
            if holds and c100 and c100 != "LL":
                w(f"   - **分階段**：step 100 的 empty 是 {c100}（兩個比值沒有都 < 0.5）→ 論文的說法**早期不成立、後期（step 5000）成立**，旁白與畫面要照實分階段講（SPEC 實驗 E）")
        else:
            J.update(E_paper_holds=None, E2_class_reason="no T = 2^19 step 5000 level=all rows")
            w("7. **E2 措辭**：無法判定（缺 T = 2^19、step 5000 的 level=all 列）")
    else:
        J.update(E_paper_holds=None, E2_class_reason="E/grad_share.csv missing")
        w("7. **E2 措辭**：無法判定（缺 E/grad_share.csv）")
    # 8. E1 level=all (n_surface weighted)
    V1 = "E/vertex_classes.csv"
    if exists(out, V1):
        vr = rd(os.path.join(out, V1))
        for lt in ("19", "15"):
            rs = [r for r in vr if r["log2T"] == lt and r["is_dense"] == "0"]
            if not rs:
                continue
            ns = np.array([float(r["n_surface"]) for r in rs])
            vals = {k: float((ns * np.array([float(r[k]) for r in rs])).sum() / ns.sum())
                    for k in ("frac_others_empty", "frac_others_inside", "frac_others_surface")}
            J.setdefault("E1_level_all_n_surface_weighted", {})[f"T2^{lt}"] = dict(vals, n_hash_levels=len(rs))
            w(f"8. **E1 跨層合計（T = 2^{lt}，level=all＝{len(rs)} 個 hash 層以 n_surface 加權）**：surface 格點同列的其他格點中 empty "
              f"{vals['frac_others_empty'] * 100:.1f}%、inside {vals['frac_others_inside'] * 100:.1f}%、surface "
              f"{vals['frac_others_surface'] * 100:.1f}% {src(V1, 'frac_others_*, n_surface', f'log2T={lt}, is_dense=0, n_surface-weighted mean')}")
    else:
        w("8. **E1 跨層合計**：無法判定（缺 E/vertex_classes.csv）")
    # 9. B overfitting / comparison wording
    if exists(out, S):
        b = {int(r["n_views"]): r for r in rd(os.path.join(out, S))}
        if 100 in b:
            f100 = float(b[100]["final_psnr_mean"])
            w(f"9. **B 措辭**（先升後降：best_step_mean ≤ 2500 且 best − final > 3 dB，兩者都在曲線子集上；與 n = 100 差 > 10 dB「大幅低於」、3–10「明顯低於」、< 3「接近」）"
              f"{src(S, 'best_step_mean, best_psnr_mean, final_psnr_sub_mean, final_psnr_mean', 'per n_views')}：")
            for n in sorted(b):
                r = b[n]
                bs, drop = float(r["best_step_mean"]), float(r["best_psnr_mean"]) - float(r["final_psnr_sub_mean"])
                over = bs <= 2500 and drop > 3
                if over:
                    J.setdefault("_b_over", []).append(n)
                gap = f100 - float(r["final_psnr_mean"])
                cmp_ = "（基準）" if n == 100 else ("大幅低於" if gap > 10 else ("明顯低於" if gap >= 3 else "接近"))
                J.setdefault("B_overfit_wording", {})[n] = dict(
                    rises_then_falls=bool(over), vs_n100=("reference" if n == 100 else
                                                         ("far_below" if gap > 10 else ("clearly_below" if gap >= 3 else "close"))),
                    vs_n100_zh=cmp_, best_step_mean=bs, best_minus_final_sub_db=drop, gap_to_n100_db=gap)
                w(f"   - n = {n}：best_step_mean {bs:.0f}、best − final {drop:.2f} dB → {'**測試分數先升後降**' if over else '不說先升後降'}；"
                  f"與 n = 100 差 {gap:.2f} dB → **{cmp_}**")
        else:
            w("9. **B 措辭**：無法判定（缺 n = 100）")
        ov = sorted(J.pop("_b_over", []))
        J["B_second_sentence_n"] = ov[0] if ov else None
        J["B_note"] = (None if len(ov) <= 1 else f"several n satisfy best_step_mean <= 2500 and best - final > 3 dB: {ov}; "
                       "the smallest is used") if ov else "no n satisfies best_step_mean <= 2500 and best - final > 3 dB"
        w(f"   - 第二句用的 n（符合「先升後降」的最小 n）：**{J['B_second_sentence_n'] if ov else '無'}**" + (f"（符合的 n：{ov}）" if ov else "（沒有 n 符合）"))
    # 10. C: values at the given steps and first step within ±10 % of the final value
    def first_within(steps_vals):
        steps_vals = sorted(steps_vals)
        fin = steps_vals[-1][1]
        for st, v in steps_vals:
            if abs(v - fin) <= 0.1 * abs(fin):
                return st, fin
        return None, fin
    parts = []
    M = "C/slice_metrics.csv"
    if exists(out, M):
        sm = rd(os.path.join(out, M))
        for col in ("iou", "floater_frac"):
            sv = [(int(r["step"]), float(r[col])) for r in sm]
            st, fin = first_within(sv)
            J.setdefault("C_first_within_10pct_steps_all", {})[f"slice_{col}"] = st
            J.setdefault("C_values", {})[f"slice_{col}"] = dict(sorted(sv), final=fin)
            parts.append(f"切面 {col}：" + "、".join(f"{s} 步 {v:.3f}" for s, v in sorted(sv)) + f"；最終 {fin:.3f}，第一次進入 ±10%：第 {st} 步 "
                         + src(M, col))
    if exists(out, "A", "curves.csv"):
        ac = [r for r in rd(os.path.join(out, "A", "curves.csv")) if r["method"] == "hash_T19"]
        for col in ("psnr_db", "med_abs_med", "exp_abs_med"):
            by = defaultdict(list)
            for r in ac:
                by[int(r["step"])].append(float(r[col]))
            sv = [(s, float(np.mean(v))) for s, v in by.items()]
            st, fin = first_within(sv)
            J.setdefault("C_first_within_10pct_steps_all", {})[f"A_hash_T19_{col}"] = st
            if col == "med_abs_med":
                J["C_first_within_10pct_step"] = st
            J.setdefault("C_values", {})[f"A_hash_T19_{col}_final"] = fin
            parts.append(f"hash_T19 {col}（seed 平均）：最終 {fin:.4f}，第一次進入 ±10%：第 {st} 步 "
                         + src("A/curves.csv", col, "method=hash_T19, mean over seeds"))
    if "C3_rays" not in J and exists(out, "C", "rays.json"):
        J["C3_rays"] = c3_rays(out)
    for name, r in J.get("C3_rays", {}).items():
        parts.append(f"C3 光線 {name}：GT 深度 {r['gt_depth']:.4f}、T = 0.5 位置 {r['med_depth']:.4f}、w 最大位置 "
                     f"{r['wmax_depth']:.4f}、exp {r['exp_depth']:.4f} "
                     + src(f"C/ray_{name}.csv", "gt_depth; T=0.5 crossing; argmax w of t; sum w (t + delta/2)"))
    if parts:
        w("10. **C 措辭**（只報數值與「第一次進入最終值 ±10% 以內的評估步數」）：")
        for p in parts:
            w(f"   - {p}")
    else:
        w("10. **C 措辭**：無法判定（缺 C/slice_metrics.csv 與 A/curves.csv）")
    # 15. (a) uniform fog, (b) is applied in item 6, (c) r_v / r_s at steps 100 / 1000 / 5000
    w("15. **講稿階段補定（第 15 條）**")
    EM = "E/meta.json"
    em = rj(os.path.join(out, EM)) if exists(out, EM) else {}
    if "sigma_init_min" in em and "sigma_init_max" in em:
        lo, hi = float(em["sigma_init_min"]), float(em["sigma_init_max"])
        ratio = hi / lo if lo > 0 else float("inf")
        J.update(uniform_fog=bool(ratio <= 1.1), uniform_fog_numbers=dict(
            sigma_init_min=lo, sigma_init_max=hi, sigma_init_mean=em.get("sigma_init_mean"), ratio_max_over_min=ratio,
            threshold=1.1, acc_init_med=em.get("acc_init_med")))
        w(f"   - (a) **uniform fog**（sigma_init_max / sigma_init_min ≤ 1.1）：{hi:.5f} / {lo:.5f} = {ratio:.4f} "
          f"{src(EM, 'sigma_init_max / sigma_init_min')} → "
          + ("**成立：可以說訓練前是均勻的霧**" if ratio <= 1.1 else "**不成立：不說「均勻的霧」**"))
    else:
        J.update(uniform_fog=None, uniform_fog_reason="E/meta.json lacks sigma_init_min / sigma_init_max")
        w("   - (a) uniform fog：無法判定（E/meta.json 缺 sigma_init_min／sigma_init_max）")
    w("   - (b) D 的 (b) 分支另要求 med 與 expn 的帶號平均同號，方向相反歸 (c)：已套用在第 6 條的分支判定")
    if exists(out, G):
        rows = [r for r in rd(os.path.join(out, G)) if r["level"] == "all" and r["log2T"] == "19"]
        mm_ = defaultdict(list)
        for r in rows:
            mm_[(int(r["step"]), r["class"])].append(r)
        steps_ = [s for s in (100, 1000, 5000) if mm_.get((s, "empty"))]
        if steps_:
            w(f"   - (c) **r_v = grad_frac / vertex_frac、r_s = grad_frac / visit_frac**（T = 2^19、level=all、三 seed 平均 "
              f"{src(G, 'grad_frac, vertex_frac, visit_frac', 'log2T=19, level=all, step=100/1000/5000, mean over seeds')}；"
              "empty 為判定用，surface、inside 備查）：\n")
            w("| step | empty r_v | empty r_s | surface r_v | surface r_s | inside r_v | inside r_s | seeds |")
            w("|---|---|---|---|---|---|---|---|")
            for s in steps_:
                cells = []
                for c in ("empty", "surface", "inside"):
                    rs = mm_.get((s, c), [])
                    gf = np.mean([float(r["grad_frac"]) for r in rs]) if rs else float("nan")
                    vf = np.mean([float(r["vertex_frac"]) for r in rs]) if rs else float("nan")
                    sf = np.mean([float(r["visit_frac"]) for r in rs]) if rs else float("nan")
                    cells += [f"{gf / vf:.3f}" if vf > 0 else "—", f"{gf / sf:.3f}" if sf > 0 else "—"]
                    J.setdefault("E2_rv", {}).setdefault(s, {})[c] = gf / vf if vf > 0 else None
                    J.setdefault("E2_rs", {}).setdefault(s, {})[c] = gf / sf if sf > 0 else None
                w(f"| {s} | " + " | ".join(cells) + f" | {len(mm_[(s, 'empty')])} |")
            missing = [s for s in (100, 1000, 5000) if s not in steps_]
            if missing:
                w(f"\n   缺 step {missing} 的 level=all 列：無法列出")
        else:
            w("   - (c) r_v／r_s：無法列出（缺 T = 2^19 的 level=all 列）")
    else:
        w("   - (c) r_v／r_s：無法列出（缺 E/grad_share.csv）")
    w("")


def sec_repro(out, w):
    r = rj(os.path.join(out, "repro_check.json"))
    w("## 重現性（repro_check.py）\n")
    w(f"- {r['config']}：與 A 的原紀錄逐評估點比較，PSNR 最大差 {r['max_abs_psnr_diff_db']:.3f} dB、平均差 "
      f"{r['mean_abs_psnr_diff_db']:.3f} dB {src('repro_check.json', 'max_abs_psnr_diff_db, mean_abs_psnr_diff_db')}；"
      f"med 帶號中位數最大差 {r['max_abs_med_signed_diff']:.4f} {src('repro_check.json', 'max_abs_med_signed_diff')}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    out = os.path.abspath(ap.parse_args().out)
    if exists(out, "C", "slice", "gt.npy") and exists(out, "C", "slice_metrics.csv"):
        import cshell  # SPEC item 16 post-processing (CPU only, reads the saved slice arrays)
        cshell.run(out)
    L = []
    w = L.append
    w("# 自製實驗（s4/ep02 NeRF）：旁白用關鍵數字（自動產生）\n")
    w("> 由 `summarize.py` 從 CSV／JSON 產生，請勿手改。每個數字後的〔檔案｜欄位｜篩選〕是它的來源。")
    if exists(out, "A", "meta.json"):
        mA = rj(os.path.join(out, "A", "meta.json"))
        w(f"> GPU {mA['env']['gpu']}、PyTorch {mA['env']['torch']}〔A/meta.json｜env〕。400×400、訓練 100 張、測試 25 張；"
          "影片上請標「自製實驗」。")
        w("> 深度兩種定義：`exp`＝Σ w_i (t_i + δ_i/2)（期望深度，區間中點）；`med`＝透射率 T 降到 0.5 的位置。"
          "影片上的深度圖一律用 `med`。誤差＝預測 − GT，只算 GT 有表面的像素。\n")
    for name, fn, need in (("A", sec_A, ("A", "summary.csv")), ("B", sec_B, ("B", "summary.csv")),
                           ("C", sec_C, ("C", "meta.json")), ("D", sec_D, ("D", "bias.csv")),
                           ("E", sec_E, ("E", "slot_duel.csv")), ("F", sec_F, ("F", "viewdep.csv")),
                           ("hero", sec_hero, ("hero", "meta.json")), ("repro", sec_repro, ("repro_check.json",))):
        if exists(out, *need):
            fn(out, w)
        else:
            w(f"## {name}\n\n（尚未產生：缺 {'/'.join(need)}）\n")
    sec_judge(out, w)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {os.path.join(out, 'summary.md')} ({len(L)} lines)")
    import datetime
    import hashlib
    need = ("E3_show", "F_show", "E2_promote_step_contrast", "E_paper_holds", "B_compare_n", "B_breaks", "D_branch",
            "D_related_to_gap", "uniform_fog", "C_first_within_10pct_step", "C3_rays", "C_slice_z", "A", "C_shell")
    stages_ok = all(exists(out, *p) for p in (("A", "summary.csv"), ("B", "summary.csv"), ("C", "meta.json"),
                                              ("D", "bias.csv"), ("E", "meta.json"), ("F", "viewdep.csv"),
                                              ("hero", "meta.json"), ("repro_check.json",)))
    missing = [k for k in need if J.get(k) is None or J.get(k) == {}]
    code = {}
    for fn in ("summarize.py", "experiments.py"):
        with open(os.path.join(HERE, fn), "rb") as f:
            code[fn] = hashlib.sha256(f.read()).hexdigest()
    jo = dict(generated=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), code_sha256=code,
              complete=bool(stages_ok and not missing), incomplete_reason=None if stages_ok and not missing else
              dict(all_stage_outputs_present=stages_ok, judgements_without_value=missing),
              _about="Machine-readable mirror of the 判定 section of summary.md (same code path, values computed from "
                     "the CSV / JSON files at run time; null = not determinable / missing data, see *_reason). "
                     "Re-run: python summarize.py", **J)
    with open(os.path.join(out, "judgement.json"), "w", encoding="utf-8") as f:
        json.dump(jclean(jo), f, ensure_ascii=False, indent=1)
    print(f"wrote {os.path.join(out, 'judgement.json')} ({len(J)} keys)")


if __name__ == "__main__":
    main()
