"""Compare narration numbers between the old (Chinese + English poster) results archived in
../zh_version/exp and the current (English-only poster) results in this folder.

Every value is read from CSV / JSON here; nothing is typed by hand except the visual notes
(VISUAL_NOTES below), which come from looking at the recon crops.

    python number_diff.py [--old ../zh_version/exp] [--new .] [--md number-diff.md]
"""
import argparse
import csv
import hashlib
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(base, rel):
    with open(os.path.join(base, rel), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha(base, rel):
    with open(os.path.join(base, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def collect(base):
    v = {}
    A = {r["method"]: r for r in rows(base, "A/summary.csv")}
    v["A"] = A
    cur = rows(base, "A/curves.csv")
    last = max(int(r["step"]) for r in cur)
    v["A_final_by_seed"] = {}
    v["A_max_by_seed"] = {}
    for r in cur:
        m, s, p = r["method"], int(r["seed"]), float(r["psnr_db"])
        if int(r["step"]) == last:
            v["A_final_by_seed"].setdefault(m, {})[s] = p
        v["A_max_by_seed"].setdefault(m, {})
        v["A_max_by_seed"][m][s] = max(v["A_max_by_seed"][m].get(s, -1e9), p)
    v["A_last_step"] = last
    B = {}
    for r in rows(base, "B/sweep.csv"):
        B.setdefault(int(r["log2T"]), []).append(r)
    v["B"] = {
        t: dict(mean=st.mean(float(r["final_psnr_db"]) for r in rs),
                std=st.stdev(float(r["final_psnr_db"]) for r in rs),
                seeds={int(r["seed"]): float(r["final_psnr_db"]) for r in rs},
                enc_params=int(rs[0]["enc_params"]),
                ms=st.mean(float(r["ms_per_step"]) for r in rs),
                dense=int(rs[0]["num_dense_levels"]))
        for t, rs in sorted(B.items())}
    C1 = rows(base, "C/collision_by_level.csv")
    v["C1_T14_xor"] = [r for r in C1 if r["hash_fn"] == "xor_prime" and r["log2T"] == "14"]
    gen = rows(base, "C/pair_shared_levels_xor_prime_genuine.csv")
    v["C2_gen"] = {}
    for r in gen:
        v["C2_gen"].setdefault(int(r["log2T"]), {})[int(r["num_shared_levels"])] = int(r["count"])

    def wtab(rel):
        out = {}
        for r in rows(base, rel):
            out.setdefault((r["variant"], r["region"]), {})[int(r["seed"])] = float(r["psnr_db"])
        return out
    v["C3"] = wtab("C/weighted_psnr.csv")
    v["C3ctl"] = wtab("C/weighted_psnr_control_T20_dense.csv")
    v["levels"] = {int(r["k"]): float(r["psnr_db"]) for r in rows(base, "levels/levels_psnr.csv")}
    with open(os.path.join(base, "A/meta.json"), encoding="utf-8") as f:
        v["metaA"] = json.load(f)
    return v


def f2(x):
    return f"{x:.2f}"


def gain(t, region="important_right_half"):
    u = t[("uniform", region)]
    w = t[("left_half_w0.01", region)]
    per = {s: w[s] - u[s] for s in sorted(u)}
    return st.mean(w.values()) - st.mean(u.values()), per, st.mean(u.values()), st.mean(w.values())


VISUAL_NOTES = None  # filled in from a text file if present (see --visual)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=os.path.join(HERE, "..", "zh_version", "exp"))
    ap.add_argument("--new", default=HERE)
    ap.add_argument("--md", default=os.path.join(HERE, "number-diff.md"))
    ap.add_argument("--visual", default=os.path.join(HERE, "number-diff-visual.md"),
                    help="hand-written notes from looking at the recon crops (appended verbatim)")
    a = ap.parse_args()
    O, N = collect(a.old), collect(a.new)
    L = []
    w = L.append
    w("# 測試圖改全英文後：講稿數字新舊對照（自動產生）\n")
    w("> 由 `number_diff.py` 從 CSV／JSON 程式化讀出，勿手改（最後的「目視」段落來自 `number-diff-visual.md`）。")
    w(f"> 舊 = `zh_version/exp/`（中英混排測試圖，sha256 `{O['metaA']['image']['sha256'][:16]}…`）；"
      f"新 = `exp/`（全英文測試圖，sha256 `{N['metaA']['image']['sha256'][:16]}…`）。")
    w("> 欄位寫法：〔檔案｜欄位｜篩選〕，新舊兩邊都是同一個檔案的同一欄。\n")

    # ---------------------------------------------------------------- per-sentence table
    w("## 一、講稿逐句\n")
    w("| 句 id | `en` 片段 | 舊值 | 新值 | 來源〔檔案｜欄位｜篩選〕 |")
    w("|---|---|---|---|---|")

    def A(v, m, k):
        return float(v["A"][m][k])
    for sid in ("s2_04", "s7_02a"):
        frag = "Here it is only 17.6." if sid == "s2_04" else "No encoding: 17.6 dB."
        w(f"| {sid[:5]} | {frag} | {A(O,'none_8x256','final_psnr_mean'):.2f} | "
          f"{A(N,'none_8x256','final_psnr_mean'):.2f} | A/summary.csv｜final_psnr_mean｜method=none_8x256 |")
    for sid, frag in (("s2_07", "PSNR rises to about 31."), ("s7_02", "Frequency encoding: about 31")):
        w(f"| {sid} | {frag} | {A(O,'freq_8x256','final_psnr_mean'):.2f} ± {A(O,'freq_8x256','final_psnr_std'):.2f} | "
          f"{A(N,'freq_8x256','final_psnr_mean'):.2f} ± {A(N,'freq_8x256','final_psnr_std'):.2f} | "
          f"A/summary.csv｜final_psnr_mean, final_psnr_std｜method=freq_8x256 |")

    def seeds(v, m, key="A_final_by_seed"):
        return " / ".join(f2(v[key][m][s]) for s in sorted(v[key][m]))
    w(f"| s7_02 | the three runs differ a lot（各 seed 最終） | {seeds(O,'freq_8x256')} | {seeds(N,'freq_8x256')} | "
      f"A/curves.csv｜psnr_db｜method=freq_8x256, step={N['A_last_step']}, seed 0/1/2 |")
    w(f"| s7_02 | （參考：各 seed 曲線最高值） | {seeds(O,'freq_8x256','A_max_by_seed')} | "
      f"{seeds(N,'freq_8x256','A_max_by_seed')} | A/curves.csv｜psnr_db｜method=freq_8x256, max over steps |")
    for h in ("hash_T14", "hash_T18"):
        ro = A(O, "freq_8x256", "ms_per_step_mean") / A(O, h, "ms_per_step_mean")
        rn = A(N, "freq_8x256", "ms_per_step_mean") / A(N, h, "ms_per_step_mean")
        w(f"| s7_02 | roughly three times as long（freq ÷ {h}） | "
          f"{A(O,'freq_8x256','ms_per_step_mean'):.2f} / {A(O,h,'ms_per_step_mean'):.2f} = {ro:.2f}× | "
          f"{A(N,'freq_8x256','ms_per_step_mean'):.2f} / {A(N,h,'ms_per_step_mean'):.2f} = {rn:.2f}× | "
          f"A/summary.csv｜ms_per_step_mean｜method=freq_8x256 ÷ method={h} |")
    w(f"| s7_03 | 2 to the 18th slots: 39.2 dB | {A(O,'hash_T18','final_psnr_mean'):.2f} ± {A(O,'hash_T18','final_psnr_std'):.2f} | "
      f"{A(N,'hash_T18','final_psnr_mean'):.2f} ± {A(N,'hash_T18','final_psnr_std'):.2f} | A/summary.csv｜final_psnr_mean, final_psnr_std｜method=hash_T18 |")
    w(f"| s7_04 | no hashing at all … 40.5 dB | {A(O,'dense_multi','final_psnr_mean'):.2f} ± {A(O,'dense_multi','final_psnr_std'):.2f} | "
      f"{A(N,'dense_multi','final_psnr_mean'):.2f} ± {A(N,'dense_multi','final_psnr_std'):.2f} | A/summary.csv｜final_psnr_mean, final_psnr_std｜method=dense_multi |")
    w(f"| s7_06 | PSNR is still 32.8 | {A(O,'hash_T14','final_psnr_mean'):.2f} | {A(N,'hash_T14','final_psnr_mean'):.2f} | "
      f"A/summary.csv｜final_psnr_mean｜method=hash_T14 |")
    po = A(O, "hash_T14", "enc_params") / A(O, "dense_multi", "enc_params")
    pn = A(N, "hash_T14", "enc_params") / A(N, "dense_multi", "enc_params")
    w(f"| s7_06 | only a fifth of the parameters | {po*100:.1f}% | {pn*100:.1f}% | "
      f"A/summary.csv｜enc_params｜hash_T14 ÷ dense_multi |")
    bo, bn = O["B"], N["B"]
    w(f"| s7_06 | Shrink it further and quality falls quickly（T=2^12 / 2^10 / 2^8） | "
      f"{f2(bo[12]['mean'])} / {f2(bo[10]['mean'])} / {f2(bo[8]['mean'])} | "
      f"{f2(bn[12]['mean'])} / {f2(bn[10]['mean'])} / {f2(bn[8]['mean'])} | "
      f"B/sweep.csv｜final_psnr_db｜log2T=12/10/8, mean over 3 seeds |")
    go, gpo, uo, wo = gain(O["C3"])
    gn, gpn, un, wn = gain(N["C3"])
    w(f"| s5_09 | right half rose by almost 8 dB | {uo:.2f} → {wo:.2f}（+{go:.2f}；逐 seed "
      f"{', '.join('%+.2f' % x for x in gpo.values())}） | {un:.2f} → {wn:.2f}（+{gn:.2f}；逐 seed "
      f"{', '.join('%+.2f' % x for x in gpn.values())}） | C/weighted_psnr.csv｜psnr_db｜region=important_right_half, "
      f"left_half_w0.01 − uniform |")
    co, cpo, cuo, cwo = gain(O["C3ctl"])
    cn, cpn, cun, cwn = gain(N["C3ctl"])
    w(f"| s5_10 | adds only 0.3 | {cuo:.2f} → {cwo:.2f}（{co:+.2f}） | {cun:.2f} → {cwn:.2f}（{cn:+.2f}；逐 seed "
      f"{', '.join('%+.2f' % x for x in cpn.values())}） | C/weighted_psnr_control_T20_dense.csv｜psnr_db｜"
      f"region=important_right_half, left_half_w0.01 − uniform |")
    lo = [r for r in O["C1_T14_xor"] if r["level"] == "15"][0]
    ln = [r for r in N["C1_T14_xor"] if r["level"] == "15"][0]
    w(f"| s5_02 | 16 vertices on average | {float(lo['mean_per_slot']):.2f} | {float(ln['mean_per_slot']):.2f} | "
      f"C/collision_by_level.csv｜mean_per_slot｜hash_fn=xor_prime, log2T=14, level=15 |")
    do = sum(int(r["is_dense"]) for r in O["C1_T14_xor"])
    dn = sum(int(r["is_dense"]) for r in N["C1_T14_xor"])
    w(f"| s4_07 | first 9 levels are one-to-one and the last 7 collide | {do} / {len(O['C1_T14_xor'])-do} | "
      f"{dn} / {len(N['C1_T14_xor'])-dn} | C/collision_by_level.csv｜is_dense｜hash_fn=xor_prime, log2T=14（1:1 層數 / 其餘） |")

    def c2(v):
        d = v["C2_gen"][14]
        tot = sum(d.values())
        ge1 = sum(c for k, c in d.items() if k >= 1)
        ge2 = sum(c for k, c in d.items() if k >= 2)
        return tot, ge1, ge2
    to, g1o, g2o = c2(O)
    tn, g1n, g2n = c2(N)
    w(f"| s5_05 | a million random pairs … Only 1 pair … no pair on two or more levels | {to:,} 對；≥1 層 {g1o}；≥2 層 {g2o} | "
      f"{tn:,} 對；≥1 層 {g1n}；≥2 層 {g2n} | C/pair_shared_levels_xor_prime_genuine.csv｜count｜log2T=14, "
      f"num_shared_levels ≥1 / ≥2 |")
    w("")

    # ---------------------------------------------------------------- qualitative claims
    w("## 二、定性說法是否仍成立\n")
    rank_o = sorted(O["A"], key=lambda m: -float(O["A"][m]["final_psnr_mean"]))
    rank_n = sorted(N["A"], key=lambda m: -float(N["A"][m]["final_psnr_mean"]))
    top, second = rank_n[0], rank_n[1]
    margin = A(N, top, "final_psnr_mean") - A(N, second, "final_psnr_mean")
    w(f"1. **s7_04「分數最高的是不用 hash 的多層格子」**：新排名 "
      + " > ".join(f"{m} {A(N,m,'final_psnr_mean'):.2f}" for m in rank_n)
      + f"（舊：{' > '.join(rank_o[:3])}…）。最高者 = `{top}`，"
      + ("**仍成立**" if top == "dense_multi" else "**不成立**")
      + f"；與第二名 `{second}` 差 {margin:.2f} dB（兩者 std {A(N,top,'final_psnr_std'):.2f}、"
      f"{A(N,second,'final_psnr_std'):.2f}）。〔A/summary.csv｜final_psnr_mean, final_psnr_std〕")
    fs = N["A_final_by_seed"]["freq_8x256"]
    w(f"2. **s7_02「frequency 三次差很多」**：新 std {A(N,'freq_8x256','final_psnr_std'):.2f} dB，"
      f"各 seed 最終 {seeds(N,'freq_8x256')}（最大差 {max(fs.values())-min(fs.values()):.2f} dB）；"
      f"對照 hash_T18 std {A(N,'hash_T18','final_psnr_std'):.2f}、dense_multi std {A(N,'dense_multi','final_psnr_std'):.2f}。"
      f"舊 std {A(O,'freq_8x256','final_psnr_std'):.2f}（{seeds(O,'freq_8x256')}）。〔A/summary.csv、A/curves.csv〕")
    r14 = A(N, "freq_8x256", "ms_per_step_mean") / A(N, "hash_T14", "ms_per_step_mean")
    r18 = A(N, "freq_8x256", "ms_per_step_mean") / A(N, "hash_T18", "ms_per_step_mean")
    w(f"3. **s7_02「frequency 每步約為 hash 版的三倍」**：新 freq ÷ hash_T14 = {r14:.2f}×、freq ÷ hash_T18 = {r18:.2f}×"
      f"（舊 {A(O,'freq_8x256','ms_per_step_mean')/A(O,'hash_T14','ms_per_step_mean'):.2f}×、"
      f"{A(O,'freq_8x256','ms_per_step_mean')/A(O,'hash_T18','ms_per_step_mean'):.2f}×）。〔A/summary.csv｜ms_per_step_mean〕")
    drops = [(12, 14), (10, 12), (8, 10)]
    w(f"4. **s7_06「2^14 參數剩五分之一、PSNR 仍有 …；再往下降品質掉得很快」**：參數比 {pn*100:.1f}%；"
      f"PSNR 2^18 {f2(bn[18]['mean'])} → 2^16 {f2(bn[16]['mean'])} → 2^14 {f2(bn[14]['mean'])} → 2^12 {f2(bn[12]['mean'])} → "
      f"2^10 {f2(bn[10]['mean'])} → 2^8 {f2(bn[8]['mean'])}；每減 4 倍的降幅："
      + "、".join(f"2^{b}→2^{a} −{bn[b]['mean']-bn[a]['mean']:.2f}" for a, b in [(16, 18), (14, 16)] + drops)
      + " dB。〔B/sweep.csv｜final_psnr_db, enc_params〕")
    w(f"5. **s5_09／s5_10 加權實驗**：小表（T=2^12）右半 +{gn:.2f} dB（舊 +{go:.2f}）；無碰撞大表（T=2^20）{cn:+.2f} dB"
      f"（舊 {co:+.2f}）；差 = 可歸因於碰撞的部分 {gn-cn:+.2f} dB（舊 {go-co:+.2f}）。"
      f"左半（被降權）小表 {gain(N['C3'],'unimportant_left_half')[0]:+.2f} dB。〔C/weighted_psnr*.csv〕")
    w("6. **s8_02 目視**：見文末「目視」段落。\n")

    # ---------------------------------------------------------------- invariants
    w("## 三、應與測試圖無關、必須完全不變的統計\n")
    w("| 檔案 | 舊 sha256 | 新 sha256 | 相同？ |")
    w("|---|---|---|---|")
    inv = ["C/collision_by_level.csv", "C/pair_shared_levels.csv", "C/pair_shared_levels_xor_prime_genuine.csv",
           "C/pair_shared_levels_linear_literal.csv", "C/pair_shared_levels_linear_genuine.csv"]
    allsame = True
    for rel in inv:
        ho, hn = sha(a.old, rel), sha(a.new, rel)
        allsame &= ho == hn
        w(f"| {rel} | `{ho[:16]}…` | `{hn[:16]}…` | {'是' if ho == hn else '**否**'} |")
    w("")
    w("結論：" + ("全部逐位元組相同（碰撞統計只取決於格點座標與 hash 函數，與影像內容無關）。" if allsame
                else "**有檔案不同，需查原因**。"))
    w("")

    # ---------------------------------------------------------------- full A / B tables
    w("## 四、完整表（參考）\n")
    w("| method | 舊 PSNR | 新 PSNR | 新各 seed 最終 | 舊 ms/step | 新 ms/step |")
    w("|---|---|---|---|---|---|")
    for m in N["A"]:
        w(f"| {m} | {A(O,m,'final_psnr_mean'):.2f} ± {A(O,m,'final_psnr_std'):.2f} | "
          f"{A(N,m,'final_psnr_mean'):.2f} ± {A(N,m,'final_psnr_std'):.2f} | {seeds(N,m)} | "
          f"{A(O,m,'ms_per_step_mean'):.2f} | {A(N,m,'ms_per_step_mean'):.2f} |")
    w("\n〔A/summary.csv｜final_psnr_mean, final_psnr_std, ms_per_step_mean；A/curves.csv 最後一步〕\n")
    lo_, ln_ = O["metaA"]["lr"], N["metaA"]["lr"]
    diff = [m for m in ln_ if lo_.get(m) != ln_[m]]
    w("lr 搜尋結果（A/meta.json｜lr）：" + ("與舊版相同。" if not diff else "**有變動**：" + "；".join(
        f"`{m}` {lo_.get(m)} → {ln_[m]}" for m in diff) + "（lr 搜尋是 seed 0、2000 步、三個候選取最高，"
        "換圖後勝出者可能改變；最終 PSNR 用的是新 lr）。") + "\n")
    w("| log2 T | 舊 PSNR | 新 PSNR | enc 參數 | 1:1 層數 | 新 ms/step |")
    w("|---|---|---|---|---|---|")
    for t in bn:
        w(f"| {t} | {f2(bo[t]['mean'])} ± {f2(bo[t]['std'])} | {f2(bn[t]['mean'])} ± {f2(bn[t]['std'])} | "
          f"{bn[t]['enc_params']:,} | {bn[t]['dense']} | {bn[t]['ms']:.2f} |")
    w("\n〔B/sweep.csv｜final_psnr_db（3 seeds mean ± sample std）, enc_params, num_dense_levels, ms_per_step〕\n")
    w("| k（只用前 k 層） | 舊 PSNR | 新 PSNR |")
    w("|---|---|---|")
    for k in N["levels"]:
        w(f"| {k} | {O['levels'][k]:.2f} | {N['levels'][k]:.2f} |")
    w("\n〔levels/levels_psnr.csv｜psnr_db〕（講稿未直接引用）\n")

    if os.path.isfile(a.visual):
        with open(a.visual, encoding="utf-8") as f:
            w(f.read())
    with open(a.md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"wrote {a.md}")


if __name__ == "__main__":
    main()
