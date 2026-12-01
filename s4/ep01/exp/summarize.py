"""Build exp/summary.md from the experiment CSVs.  Every number printed here is computed from a
CSV at run time and tagged with its source file / column / row filter.  Do not edit summary.md
by hand; re-run:  python summarize.py
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rd(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def src(file, col, filt=""):
    return f"〔{file}｜{col}{'｜' + filt if filt else ''}〕"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    out = os.path.abspath(ap.parse_args().out)
    L = []
    w = L.append
    metaA = json.load(open(os.path.join(out, "A", "meta.json"), encoding="utf-8"))
    tr = metaA["training"]
    w("# 自製實驗：旁白用關鍵數字（自動產生）\n")
    w(f"> 由 `summarize.py` 從 CSV 產生，請勿手改。每個數字後的〔檔案｜欄位｜篩選〕是它的來源。")
    w(f"> 設定：{metaA['image']['W']}×{metaA['image']['H']} 影像、{tr['steps']} steps、batch 2^{tr['batch_log2']}、"
      f"GPU {metaA['env']['gpu']}、PyTorch {metaA['env']['torch']}〔A/meta.json〕。"
      f"影片上請標「自製實驗」。\n")

    # ---------------- A
    w("## 實驗 A：encoding 對照（最終 PSNR = 平均 ± 標準差，seeds " + ", ".join(map(str, metaA["seeds"])) + "）\n")
    w("| method | 最終 PSNR (dB) | MLP 參數 | encoding 參數 | 每步 ms | lr |")
    w("|---|---|---|---|---|---|")
    for r in rd(os.path.join(out, "A", "summary.csv")):
        m = r["method"]
        f = f"method={m}"
        w(f"| {m} | {float(r['final_psnr_mean']):.2f} ± {float(r['final_psnr_std']):.2f} "
          f"{src('A/summary.csv', 'final_psnr_mean, final_psnr_std', f)} "
          f"| {int(r['mlp_params']):,} {src('A/summary.csv', 'mlp_params', f)} "
          f"| {int(r['enc_params']):,} {src('A/summary.csv', 'enc_params', f)} "
          f"| {float(r['ms_per_step_mean']):.2f} {src('A/summary.csv', 'ms_per_step_mean', f)} "
          f"| {metaA['lr'][m]:g} {src('A/meta.json', 'lr', m)} |")
    w("")
    # time to reach the hash_T14 final PSNR (first eval step where seed-mean curve >= target)
    curves = defaultdict(lambda: defaultdict(list))
    for r in rd(os.path.join(out, "A", "curves.csv")):
        curves[r["method"]][int(r["step"])].append(float(r["psnr_db"]))
    for target_m in ["hash_T14"]:
        summ = {r["method"]: r for r in rd(os.path.join(out, "A", "summary.csv"))}
        w(f"- 各方法在第 1000 步的 PSNR（seed 平均）{src('A/curves.csv', 'psnr_db', 'step=1000, mean over seeds')}："
          + "、".join(f"{m} {np.mean(curves[m][1000]):.2f} dB" for m in curves if 1000 in curves[m]))
        t = float(summ[target_m]["final_psnr_mean"])
        reach = []
        for m in curves:
            steps = sorted(curves[m])
            hit = next((s for s in steps if np.mean(curves[m][s]) >= t), None)
            reach.append(f"{m} {'第 ' + str(hit) + ' 步' if hit is not None else '未達到'}")
        w(f"- 第一次達到 {target_m} 最終 PSNR（{t:.2f} dB）的步數（seed 平均曲線）"
          f"{src('A/curves.csv', 'step, psnr_db', 'mean over seeds; target = A/summary.csv final_psnr_mean of ' + target_m)}："
          + "、".join(reach))
    # supplementary: best evaluation along each seed's curve (shows instability of the final snapshot)
    per_seed = defaultdict(lambda: defaultdict(list))
    for r in rd(os.path.join(out, "A", "curves.csv")):
        per_seed[r["method"]][r["seed"]].append(float(r["psnr_db"]))
    w(f"- 補充：每個 seed 曲線上的最高 PSNR（不是規格的「最終 PSNR」，只用來看最後一步是否剛好掉下去）"
      f"{src('A/curves.csv', 'psnr_db', 'max over steps per seed')}：" + "；".join(
          f"{m} " + "/".join(f"{max(v):.2f}" for _, v in sorted(per_seed[m].items())) for m in per_seed))
    lrs = rd(os.path.join(out, "A", "lr_search.csv"))
    w("- lr 搜尋（seed 0，" + lrs[0]["steps"] + " 步）" + src("A/lr_search.csv", "psnr_db") + "：" +
      "；".join(f"{r['method']} lr={float(r['lr']):g} → {float(r['psnr_db']):.2f}" for r in lrs))
    w(f"- 單一解析度 dense grid 的 F = {metaA['dense_single']['F_single']}（對齊 hash_T18 參數量）"
      f"{src('A/meta.json', 'dense_single.F_single')}\n")

    # ---------------- B
    w("## 實驗 B：hash 表大小 T 掃描\n")
    w("| log2 T | 最終 PSNR (dB) | encoding 參數 | 1:1 層數 | 每步 ms |")
    w("|---|---|---|---|---|")
    byT = defaultdict(list)
    for r in rd(os.path.join(out, "B", "sweep.csv")):
        byT[int(r["log2T"])].append(r)
    for lt in sorted(byT):
        rs = byT[lt]
        p = np.array([float(r["final_psnr_db"]) for r in rs])
        sd = p.std(ddof=1) if len(p) > 1 else 0.0
        f = f"log2T={lt}, {len(rs)} seeds"
        w(f"| {lt} | {p.mean():.2f} ± {sd:.2f} {src('B/sweep.csv', 'final_psnr_db', f + ', mean ± sample std')} "
          f"| {int(rs[0]['enc_params']):,} {src('B/sweep.csv', 'enc_params', 'log2T=' + str(lt))} "
          f"| {rs[0]['num_dense_levels']} {src('B/sweep.csv', 'num_dense_levels', 'log2T=' + str(lt))} "
          f"| {np.mean([float(r['ms_per_step']) for r in rs]):.2f} {src('B/sweep.csv', 'ms_per_step', f + ', mean')} |")
    w("")

    # ---------------- C1
    w("## 實驗 C1：碰撞率（T = 2^14）\n")
    rows = [r for r in rd(os.path.join(out, "C", "collision_by_level.csv")) if r["log2T"] == "14"]
    xr = [r for r in rows if r["hash_fn"] == "xor_prime"]
    lr_ = {r["level"]: r for r in rows if r["hash_fn"] == "linear"}
    n_dense = sum(int(r["is_dense"]) for r in xr)
    w(f"- 前 {n_dense} 層 (N_l+1)² ≤ 2^14，用 1:1 索引、碰撞率 0 "
      f"{src('C/collision_by_level.csv', 'is_dense, collision_rate', 'hash_fn=xor_prime, log2T=14')}")
    w("")
    w("| level | N_l | 格點數 | 1:1 | 用到的列 | 空列 | 碰撞率 (xor) | 每列最多 (xor) | 每列平均 (xor) | 碰撞率 (linear) | 每列最多 (linear) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in xr:
        T = 2 ** 14
        size = int(r["num_vertices"]) if r["is_dense"] == "1" else T
        lr = lr_[r["level"]]
        w(f"| {r['level']} | {r['N_l']} | {int(r['num_vertices']):,} | {'是' if r['is_dense'] == '1' else '否'} "
          f"| {int(r['used_slots']):,} | {size - int(r['used_slots']):,} | {float(r['collision_rate']) * 100:.1f}% "
          f"| {r['max_per_slot']} | {float(r['mean_per_slot']):.2f} | {float(lr['collision_rate']) * 100:.1f}% "
          f"| {lr['max_per_slot']} |")
    w(f"\n來源：{src('C/collision_by_level.csv', 'N_l, num_vertices, is_dense, used_slots, collision_rate, max_per_slot, mean_per_slot', 'log2T=14; hash_fn=xor_prime 與 linear')}；"
      f"「空列」= 該層表格大小（1:1 層為格點數，hash 層為 T）− used_slots。\n")

    # ---------------- C2
    w("## 實驗 C2：隨機兩點在幾層同時共用同一組 4 個列號\n")
    c2meta = json.load(open(os.path.join(out, "C", "C2_meta.json"), encoding="utf-8"))
    for fname, label in [("pair_shared_levels.csv", "xor 質數 hash，字面定義（含同一格）"),
                         ("pair_shared_levels_xor_prime_genuine.csv", "xor 質數 hash，排除同一格（真碰撞）"),
                         ("pair_shared_levels_linear_literal.csv", "對照：線性 hash（無 XOR），字面定義"),
                         ("pair_shared_levels_linear_genuine.csv", "對照：線性 hash，排除同一格")]:
        hist = defaultdict(dict)
        for r in rd(os.path.join(out, "C", fname)):
            hist[int(r["log2T"])][int(r["num_shared_levels"])] = int(r["count"])
        parts = []
        for lt in sorted(hist):
            h = hist[lt]
            tot = sum(h.values())
            ge1 = tot - h.get(0, 0)
            mx = max(k for k, v in h.items() if v > 0)
            parts.append(f"T=2^{lt}：{tot:,} 對中 16 層全共用 {h.get(16, 0):,} 對、至少 1 層 {ge1:,} 對、最多 {mx} 層")
        w(f"- {label}：" + "；".join(parts) + f" {src('C/' + fname, 'count', 'num_shared_levels=16 / >=1 / max with count>0')}")
    w(f"- 定義：{c2meta['definition_literal']}〔C/C2_meta.json〕\n")

    # ---------------- C3
    w("## 實驗 C3：一半區域 loss 權重 0.01（T = 2^12）\n")
    ps = defaultdict(list)
    for r in rd(os.path.join(out, "C", "weighted_psnr.csv")):
        ps[(r["variant"], r["region"])].append(float(r["psnr_db"]))
    variants = sorted(set(k[0] for k in ps), key=lambda v: v != "uniform")
    regions = ["important_right_half", "unimportant_left_half", "full"]
    w("| variant | " + " | ".join(regions) + " |")
    w("|---|---|---|---|")
    for v in variants:
        cells = []
        for rg in regions:
            a = np.array(ps[(v, rg)])
            cells.append(f"{a.mean():.2f} ± {(a.std(ddof=1) if len(a) > 1 else 0):.2f}")
        w(f"| {v} | " + " | ".join(cells) + " |")
    w(f"\n來源：{src('C/weighted_psnr.csv', 'psnr_db', 'variant × region, mean ± sample std over seeds')}")
    if len(variants) == 2:
        d_imp = np.mean(ps[(variants[1], regions[0])]) - np.mean(ps[(variants[0], regions[0])])
        d_un = np.mean(ps[(variants[1], regions[1])]) - np.mean(ps[(variants[0], regions[1])])
        # paired per-seed differences
        seeds_imp = np.array(ps[(variants[1], regions[0])]) - np.array(ps[(variants[0], regions[0])])
        w(f"- 重要區域（右半）PSNR：{variants[1]} − uniform = {d_imp:+.2f} dB"
          f"（逐 seed 差：{', '.join(f'{x:+.2f}' for x in seeds_imp)}）"
          f"{src('C/weighted_psnr.csv', 'psnr_db', 'region=important_right_half, 兩 variant 相減')}")
        w(f"- 不重要區域（左半）PSNR：{variants[1]} − uniform = {d_un:+.2f} dB"
          f"{src('C/weighted_psnr.csv', 'psnr_db', 'region=unimportant_left_half, 兩 variant 相減')}")
    cpath = os.path.join(out, "C", "weighted_psnr_control_T20_dense.csv")
    if os.path.exists(cpath) and len(variants) == 2:
        cps = defaultdict(list)
        for r in rd(cpath):
            cps[(r["variant"], r["region"])].append(float(r["psnr_db"]))
        c_imp = np.mean(cps[(variants[1], regions[0])]) - np.mean(cps[(variants[0], regions[0])])
        c_un = np.mean(cps[(variants[1], regions[1])]) - np.mean(cps[(variants[0], regions[1])])
        w(f"- 對照（額外，無碰撞：T = 2^20 每層 1:1，同樣兩種權重）：右半 {np.mean(cps[(variants[0], regions[0])]):.2f} → "
          f"{np.mean(cps[(variants[1], regions[0])]):.2f} dB（{c_imp:+.2f}），左半 {c_un:+.2f} dB"
          f"{src('C/weighted_psnr_control_T20_dense.csv', 'psnr_db', 'region 平均 over seeds, 兩 variant 相減')}")
        w(f"- 重要區域增益中可歸因於「碰撞時重要樣本主導」的部分 ≈ T=2^12 增益 − 無碰撞增益 = "
          f"{d_imp:+.2f} − ({c_imp:+.2f}) = {d_imp - c_imp:+.2f} dB"
          f"{src('C/weighted_psnr.csv 與 C/weighted_psnr_control_T20_dense.csv', 'psnr_db', 'important_right_half')}")
    det = rd(os.path.join(out, "C", "slot_grad_detail.csv"))
    agg = defaultdict(list)
    agg_imp = defaultdict(list)
    for r in det:
        if r["top_share"] != "nan":
            agg[(r["variant"], r["level"])].append(float(r["top_share"]))
            agg_imp[(r["variant"], r["level"])].append(float(r["important_share"]))
    w("- 選定碰撞列上「最大貢獻格點占梯度量級比例」top_share 的平均（所有 seed、所有記錄 step）／右半格點占比 important_share 的平均：")
    for lv in sorted(set(k[1] for k in agg), key=int):
        w("  - level " + lv + "：" + "；".join(
            f"{v} top_share {np.mean(agg[(v, lv)]):.3f}、important_share {np.mean(agg_imp[(v, lv)]):.3f}"
            for v in variants if (v, lv) in agg)
          + f" {src('C/slot_grad_detail.csv', 'top_share, important_share', 'level=' + lv + ', mean over seeds/slots/steps')}")
    w("")

    # ---------------- levels
    w("## levels/：只用前 k 層（其餘歸零）的整張 PSNR\n")
    lv = rd(os.path.join(out, "levels", "levels_psnr.csv"))
    w("、".join(f"k={r['k']}（最細 N={r['finest_N_l_used']}）{float(r['psnr_db']):.2f} dB" for r in lv)
      + " " + src("levels/levels_psnr.csv", "psnr_db") + "；做法見 levels/README.md（只是示意，MLP 沒看過歸零輸入）。")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(out, "summary.md"))


if __name__ == "__main__":
    main()
