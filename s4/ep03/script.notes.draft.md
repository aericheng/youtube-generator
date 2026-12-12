# S4E03 講稿草稿 備註（script.draft.json）

**這是草稿，不能直接送 TTS。** 9 個項目帶 `"todo"`（值 `B`／`C`／`amend`）與 `words_est` 欄位，它們的 `en` 是「要講什麼、需要哪些 judgement 鍵」的說明，不是旁白。`tts_batch` 與 `make_srt.py` 只該讀 `id`、`seg`、`en`、`say_en`、`zh`；定稿時 TODO 項要換成真句子並刪掉 `todo`、`words_est` 兩個欄位。

2026-12-11 初稿。依據：`outline.md`、`facts.md`、`exp/SPEC.md`（含 §11 修正）、`exp/judgement.json` 與 `exp/summary.md` 的 A、D、hero；**B、C 的任何數字與判定一個都沒用**（它們會被 `B_amend/`、`C_amend/` 取代）。沒有動 `exp/` 底下任何檔案。

## 定稿檢查（修正版結果出來之後）

1. 先確認新的 `exp/judgement.json`（`B`、`C` 是修正版、`B_orig`／`C_orig` 是原結果、頂層有 `amendment`、`posthoc`）。
2. 依下面「TODO 清單」逐項把 `en` 換成真句子；措辭照 outline 各段「實驗分支」與 SPEC §8「顯示與比較」（旁白不講因果、捨入規則、fell／rose 等動詞依正負號）。`src` 的第一個出處改成 `judgement …` 與 `summary.md 〔…〕`。
3. 刪掉 `todo`、`words_est`；有數字的句子補 `say_en`（規則見下）。
4. 重算長度（見 (a)）。
5. 交 verifier 逐句對數值檢查（outline 要求）。

## (a) 字數與總長

**數法**：每項取 `say_en`（有的話）否則 `en`，用空白切字（數字拼成英文字會變多個字，這是實際唸出的字數）；速度 2.6 字／秒；TODO 項兩種算法：每項固定 5 秒（任務指定）、與 `words_est`÷2.6（定稿句預期長度）。沒另加句間停頓；ep02 實測比 2.5 字／秒快，所以這個估計偏保守。

| 段 | 項目數（TODO） | 字數（TODO 以 words_est 計入前） | 秒數（TODO 各 5 秒） | 秒數（TODO 用 words_est） | outline 目標 |
|---|---|---|---|---|---|
| 1 | 7 (0) | 114 | 43.8 | 43.8 | 45 |
| 2 | 9 (0) | 128 | 49.2 | 49.2 | 55 |
| 3 | 9 (0) | 144 | 55.4 | 55.4 | 65 |
| 4 | 11 (0) | 153 | 58.8 | 58.8 | 65 |
| 5 | 9 (0) | 173 | 66.5 | 66.5 | 65 |
| 6 | 10 (1) | 188 | 68.8 | 72.3 | 70 |
| 7 | 9 (3) | 184 | 54.2 | 70.8 | 55 |
| 8 | 11 (3) | 209 | 71.5 | 80.4 | 75 |
| 9 | 8 (0) | 167 | 64.2 | 64.2 | 60 |
| 10 | 9 (2) | 158 | 58.5 | 60.8 | 45 |
| **合計** | **92 (9)** | **1618** | **591.2** | **622.3** | 600 |

- 兩種算法都落在 570–630 s。TODO 的定稿句若比 `words_est` 長，上限只剩約 8 秒餘裕；要超過時依序刪：s03_04（coarse 很浪費）、s05_03（論文說兩個設計搭配）、s06_08（stop-gradient 句）、s02_07。
- 第 10 段超出 outline 的 45 秒（60.8 s），第 2、3 段比 outline 短；合計仍在範圍內。若主對話要照 outline 的各段秒數，可把第 10 段的 s10_01（限制）縮成只剩畫面。
- 每個非 TODO 句子 ≤ 25 個英文字（最長 s05_04 25 字，其餘 ≤ 24）；沒有低於 7 字的句子。

## (b) say_en 清單與理由（43 項）

規則與 ep02 相同：`say_en` 與 `en` 只差唸法，不差意思；由建構腳本機械產生後逐項讀過。

| 類型 | 唸法 | 出現在 |
|---|---|---|
| NeRF 系列名稱 | NeRF→nerf、mip-NeRF→mip nerf、Mip-NeRF 360→mip nerf three sixty（360 不能交給 normalizer，會變 three hundred sixty）、NeRF++→nerf plus plus、Instant-NGP→Instant Ngp | s01_04, s01_07, s02_02, s02_09, s03_02, s03_04, s04_05, s04_08, s05_03, s06_01, s06_03, s09_02, s09_04, s10_02 |
| 3D、2D | three D、two D | s02_04, s10_09 |
| 數字（小數、百分比、千分位、整數） | 全部拼成英文字，如 5.84 → five point eight four、26% → twenty-six percent、1,000 → one thousand、2,500 → two thousand five hundred | 36 項（含上面部分） |
| 單字母變數 | r、s、g、x 在 say_en 裡改大寫 R、S、G、X（ep02 同做法：單獨字母要唸字母名） | s04_02, s04_03, s05_02, s05_04 |

沒加 say_en、但試錄時要先聽的詞：**PSNR、LPIPS**（ep01、ep02 都沒有 LPIPS 先例，可能被唸成單字；若唸壞，say_en 寫 L P I P S）、dB、Gaussian、Monte-Carlo、"J sigma J transpose"（s04_06，J 大寫本來就是字母名）、s05_04 的 "even in S"（單字母 S 在句中）。

## (c) TODO 清單（9 項）

| id | 類型 | 要講什麼 | 需要的鍵 | 備註 |
|---|---|---|---|---|
| s06_10 | TODO[B] | proposal 權重有沒有一直蓋在大網路權重上面（上包絡）：早期與最後各有多少權重超出 | `B.bound_ok`、`B.bound_ok_early`、`B.viol_mass_1_early`、`B.viol_mass_1_final`、`B.viol_mass_1_steps` | 措辭見 outline 第 6 段末三分支；`B_amend/hist_ray.csv` 的 seed 0 同一條光線做畫面 |
| s07_04 | TODO[amend] | 原事前登記的主設定（16 個大取樣點、annealing 拉長到 10,000 步）第一次沒訓練起來；報原始最終 PSNR（三 seed）與「第一個評估點起沒進步」 | `B_orig`（取自 `judgement.orig.json`／`B/final.csv`，SPEC §11.1）、`amendment` | 講的是「原設定失敗」，不是 proposal 方法本身的品質（README 事後觀察 5）；前後句 s07_05–s07_06 已寫好修法與誠實揭露 |
| s07_07 | TODO[B] | 修正版 (iii) 對 (ii) 的最終 PSNR 關係，加 (iii′)（32 個樣本）的結果；選用：事後補加「追上單階段 (i) 所需時間」 | `B.quality`、`B.final_gap_db`、`B.equal_time_diff_db`、`B.speed_verdict_prime`（null）、`posthoc.B_vs_single` | 不得說「比 coarse+fine 快 X 倍」；引用 posthoc 每次標「post hoc」（SPEC §11.5） |
| s07_08 | TODO[B] | 速度無法量測：至少一個 seed 的 coarse+fine 基準在第一個評估點之後進步不到 1 dB，所以不報加速倍數；可列各 seed 進步量 | `B.speed_verdict`（null）、`B.speed_verdict_reason`（baseline_not_trained）、`posthoc.B_ii_gain_per_seed` | **結果已知是 null**（SPEC §11.3），只缺數字；畫面不畫雙箭頭、不顯示倍數 |
| s08_09 | TODO[C] | N = 10：加 distortion loss 之後 floater 質量與 PSNR 的變化 | `C.N10.verdict`、`C.N10.rel1_mean`、`C.N10.dpsnr1_mean`、`C.N10.n_seeds_rel1_le_m30`、`C.N10.F0_mean` | outline 第 8 段分支；X＝|rel1_mean|×100 |
| s08_10 | TODO[C] | N = 120：同樣句型 | `C.N120.verdict`、`C.N120.rel1_mean`、`C.N120.dpsnr1_mean`、`C.N120.n_seeds_rel1_le_m30`、`C.N120.F0_mean` | 句首「With all 120 photos」 |
| s08_11 | TODO[C] | 選用半句：每條光線 spread 是否下降（Eq. 15 的值）、前景深度、λ = 0.1 | `C.N10.compact`、`C.N10.dist15_ratio`、`C.N10.fg_depth_worse`、`C.N10.fg_depth_ratio`、`C.N10.F2_mean`、`C.N10.monotone` | `fg_depth_worse` 為 true 時不得說「更準」；沒餘裕就刪（已預留 14 字） |
| s10_05 | TODO[B] | 記分卡 proposal 那一列：固定措辭「speed-up not measurable」；有餘裕補修正版最終 PSNR 關係 | `B.speed_verdict`（null）、`B.quality`、`B.final_gap_db` | null 時不填倍數 |
| s10_06 | TODO[C] | 記分卡 distortion loss 那一列：依 `C.primary` 的固定短語＋floater 質量變化 | `C.primary`、`C.N10.rel1_mean` | 固定短語表見 outline 第 10 段 |

TODO 在 B 的上包絡（s06_10）、實驗 B（s07_04、s07_07、s07_08）、實驗 C（s08_09–s08_11）、記分卡（s10_05、s10_06）。

## (d) 對 outline 的偏離與疑問（需要主對話決定的標 ★）

1. **★ 設定值（不是結果）當作非 TODO 句子**：s06_09 與 s07_02 講取樣數（proposal 32／32、NeRF 16、(iii′) 32、單階段與 coarse+fine 只說「one pass」「coarse plus fine」，不講 64／128）；s07_05 講「annealing 改成前 2,500 步走完、原本是 10,000 步」；s10_07 講片頭影片用原 annealing 時程。這些來自 SPEC §1.3、§11.2 與 `judgement.B.n_samples`（設定欄位，修正版沒改），不是 B／C 的結果。若主對話認為 `judgement.B` 底下任何鍵都不能提前用，這三處要改成 TODO。
2. **★ 論文 D4 與「Eq. 14／15 的高度定義」整段只留畫面**：outline 第 8 段刪減順序第一步就是刪 D4 圖與「兩種讀法差很多」，我們為了長度先照做：旁白只剩 s08_05 一句 Eq. 15；獨立小卡（Our reading）與 D4 小圖（`D.eq15_ok` true、最大相對誤差 3.13e-5、字面讀法中位差 99%）全部放在 s08_05 的 visual。沒有「論文錯了」這種句子。若要把「equation 15 equals the integral only if height means weight divided by width」那一句放回旁白（約 15 字，8 秒），需從別處刪。
3. **其他被移到畫面、不在旁白的內容**（都照 outline 各段的刪減順序）：第 5 段論文消融（拿掉 contraction 23.77 對 24.37）→ s05_09 visual；第 9 段 Table 2 重畫（A、B、F、H 高亮）→ s09_07 visual；第 9 段參數量 9.9M 對 0.7M、逐場景 LPIPS（SVS 在 8／9 場景較低）；第 7 段 Table 3 速度比；第 6 段 proposal 4×256 與大網路 8×1024、兩網路隨機初始化一起訓練；Kalman 與 NDC 只留畫面小字（Kalman 一句仍在 s04_07）。
4. **第 1 段 hook** 與 outline 不同：開場是「原地轉一圈」的第二人稱情境，不是「三樣東西」；三個預算問題與 57% 預告保留在第 5–7 句。沒有沿用 ep01／ep02 任何句子（python 比對：en 欄完全相同 0 句、前 6 字相同 0 句）。
5. **第 10 段結尾**：outline 寫「沒有預告」，依主對話指示改成「Next episode: 3D Gaussian Splatting」，只講主題、不承諾日期；出處卡內容在 s10_09 的 visual。收尾句s10_08「nobody made infinity cheaper」標 Our reading，是這一集自己的結語。
6. **A 的句子**：`A.verdict` = helps，全部用「In this setup」「All three seeds agreed」；`A.capacity_reading` = doubled 所以加 342 倍那半句（`A.cells_finest_near_ratio` = 342.1，對象是巨大盒子 (b)）；`A.fg_depth_ok` = false 所以單獨一句「1.26 times the best box's」，且記分卡那列也帶上這個不漂亮的數字。沒有任何「因為 contraction」的因果句（s05_09 另有一句「changed together, so we can't credit either alone」）。
7. **D 的不漂亮結果都留在旁白**：`D.kalman_accurate_small` = false（s04_09：寬度為距離十分之一時 covariance 仍最多差 26%；s04_10：寬度等於距離時最多 244%；s04_11：不知道是我們的 Gaussian 還是方法）；`D.prop_toy_ok` = false（s06_07：同點 200 次 loss 為零、共用 16／20 時 26% 次數 > 0，沒有「as the bound predicts」；畫面註明每個 histogram 8 個 bin 是我們自選，README 事後觀察 3）。
8. **「ε」措辭**：outline 的 D3 句是「small next to its distance」，我們寫成「a tenth as wide as their distance」，對應 SPEC 的 ε ≤ 0.1（σ_r／r_μ）；「equal width」對應 ε = 1.0。
9. **s09 的 57%**：旁白只用 outline 待辦 3 允許的三種說法（論文宣稱 57%、可由平均 PSNR 差重現、逐場景約 32% 到 77%），沒有說論文是逐像素 MSE 平均；0.4315 在旁白取 0.43、56.85% 取 57%，精確值在畫面（Computed）。逐場景平均的 48.57% 只在畫面。
10. **s03 的句子**：「mip-NeRF finds good samples in two passes」（Eq. 5–6 是論文對 mip-NeRF 的描述）；沒有講 NeRF 的 coarse／fine 細節，也沒有講 Eq. 7 的 1/10。
11. **ep02 的 NeRF 256 次查詢**（s06_03）：`facts §9.1`（NeRF p.17）；ep02 劇本裡是否有同一句沒查，不影響這集。
12. **venue**：沒寫會議名；出處卡只寫 arXiv 編號與 v3 日期（outline 待辦 1）。
13. **hero**：s01_01 不評價畫面品質；s10_07 說明片頭影片用原 annealing 時程（SPEC §11.2 要求）。hero 的 PSNR 數字（26.45／27.80／33.46）沒有用在旁白。

## 驗收自查摘要

- JSON 合法；92 項；每項都有 `id, seg, en, zh, src, visual`；id 不重複（s01_01 … s10_09，每段從 01 連續）；10 段都有條目；沒有 `{{`。
- 自查數字抽驗（id → 來源 → 值）：
  - s05_06 5.84 → `A.bg_gain_db_mean` 5.835；0.23 → `A.fg_delta_db_mean` 0.2298
  - s05_07 342 → `A.cells_finest_near_ratio` 342.11
  - s05_08、s10_04 1.26 → `A.fg_depth_ratio` 1.2590
  - s05_04 80% → `D.frac_t_le_1` 0.796875；「none」→ `D.frac_t_le_1_tlinear` 0.0；64 → `A.n_samples`
  - s04_09 26% → `D.kalman_cov_err_small_max` 0.2571；s04_10 244% → `D.kalman_cov_err_large_max` 2.436
  - s06_07 200 次、26% → `D/prop_toy.json`（`loss_same_points` 長度 200、`D.prop_toy_frac_positive_16of20` 0.26）
  - s09_02 24.04、27.69 → facts §8.2 Table 1；s09_03 2.17 → 6.89／3.17 = 2.1735，6.89、3.17
  - s09_04 26.19、26.39 → Table 1；「about three times」→ 22.71／6.89 = 3.30、19.88／6.89 = 2.89
  - s09_06 3.65 → 27.69 − 24.04；0.43 → 10^(−0.365) = 0.4315；57% → 56.85%
  - s09_07 32%／77% → 逐場景 treehill 31.77%、bonsai 76.72%（以 Table 5 PSNR 重算，九個場景 46.05／42.72／58.50／53.23／31.77／48.71／59.82／73.45／76.72）
  - s09_08 0.211、0.237 → Table 1
  - s07_09 24.26、24.37、2.66 → Table 2 D 列與 Complete Model、18.89／7.09 = 2.664
  - s08_06 24.41、24.37 → Table 2 B 列
- 非 TODO 句子與 B、C 判定值的機械比對：只有巧合命中（1、0.2 的近平面、0.23 的前景增益、27.69、0.211 等），沒有任何 B、C 數字。
