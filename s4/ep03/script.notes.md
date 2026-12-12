# S4E03 講稿備註（script.json）

2026-12-11 定稿（第 2 輪：依 fresh verifier 第 1 輪意見修訂）。由 `script.draft.json`（92 句，9 句 TODO）依 `exp/judgement.json`（B、C 為修正版；`B_orig`、`posthoc`、`amendment`）與 `exp/summary.md` 產生；草稿檔保留。`script.json` 共 94 句，無 `todo`、`words_est`；`tts_batch` 讀 `id`、`seg`、`en`、`say_en`，`make_srt.py` 讀 `en`、`zh`。每段 id 從 01 連續編號。

## (a) 字數與總長

數法：每句取 `say_en`（有的話）否則 `en`，空白切字，2.6 字／秒，不另加停頓（ep02 實錄比估計快，偏保守）。

| 段 | 秒數 | outline 目標 |
|---|---|---|
| 1 | 43.8 | 45 |
| 2 | 44.6 | 55 |
| 3 | 52.7 | 65 |
| 4 | 57.3 | 65 |
| 5 | 60.4 | 65 |
| 6 | 69.2 | 70 |
| 7 | 79.6 | 55 |
| 8 | 98.5 | 75 |
| 9 | 61.2 | 60 |
| 10 | 62.7 | 45 |
| **合計** | **630.0**（1638 字、94 句） | 600 |

恰在上限，沒有餘裕；實錄若超過就依下方「候選再刪」處理。

## 為了長度刪／移到畫面的內容

照草稿順序刪（第 1 輪）：草稿 s03_04（改寫下一句補主詞）、s05_03 前半、s06_06（stop-gradient）、s02_07（舊 Samples，第 2 輪由新 Samples 句取代）；第 1 輪另把論文消融 2.66× 移到畫面。

第 2 輪為了加回 Samples 句與各項修正而新增的字數，另外刪／縮：
1. **s05_03 開頭「With our near and far planes at 0.2 and 1,000,」移到畫面**（改成「64 samples even in s put about 80% within distance 1; even in distance, none.」）；畫面小字加「our near and far planes: t_n = 0.2, t_f = 1,000」。
2. **舊 s02_09（Ambiguity bites because infinitely many NeRFs fit…）旁白刪，移到畫面**（visual 已有獨立小圖）。
3. **舊 s09_08（Per scene, the cut runs from about 32% to about 77%）旁白刪，移到畫面**（outline 第 9 段的第一個刪減項）。
4. **舊 s04_07（It notes this matches an extended Kalman filter）旁白刪，移到畫面**（公式旁小字原本就有）。
5. **s10_01 縮短**為「The paper admits it can miss thin structures, and gives no repeat runs.」；「Not in the paper」清單四行仍在畫面。
6. s08_14 拿掉「on average」（畫面標 mean over 3 seeds）；s08_08 縮短；s03_01「Quick recap」→「Recap」。

候選再刪（若實錄超過）：s09_04、s03_08；s06_07（annealing 句）不建議刪，因為 s07_06 要用到 annealing。

## (b) say_en（56 句）

規則同 ep02（只改唸法，不改意思）：NeRF 系列名、3D／2D、數字拼字（0.94→zero point nine four、7.09→seven point oh nine、1.0→one point oh）、單獨字母大寫、Eq.→Equation。第 2 輪：Instant-NGP→Instant N G P；LPIPS→L P I P S（s09_09 起兩句）；s07_11（post hoc 句）補 say_en（step five hundred）。dB 照 ep02 先例不改。試錄要先聽：PSNR、「post hoc」、「Eq.」、s10_02 的 N G P。

超過 26 字的句子：s06_06（30）、s08_06（27）、s07_10（26）；已拆的有 s05_05／06、s07_04／05、s08_09／10、s09_06／07、s09_09／10。s06_06 與 s08_06 沒拆（拆了不省字，且各只有一個意思）。

## (c) 本集照實報告的不漂亮結果（給完成通知用）

1. **原事前登記的主設定沒訓練起來**：(iii) 三 seed 平均 13.81 dB、比單階段低 9.35 dB，沒有任何 seed 的最終結果比第 500 步時更高（s07_04、s07_05）。
2. **修正是看過失敗之後才選的、只改一次**（s07_06、s07_07）；片頭影片（hero）用修正前的時程、20,000 步（s10_07 與 s01_01 畫面）。
3. **速度沒有值**：`B.speed_verdict` = null（baseline_not_trained）；(ii) coarse+fine 兩個 seed 在第一個評估點之後進步不到 1 dB、其中一個退步 0.94 dB，所以「量不出加速倍數」（s07_10）。沒有任何對 coarse+fine 的倍數；每步時間只放畫面。
4. **領先 3.94 dB 但基準三個 seed 差很多**（逐 seed +7.09／+3.29／+1.45；s07_08、s07_09、s10_05）。
5. **proposal 沒有完全包住 NeRF 權重**：`bound_ok`、`bound_ok_early` 都 false；平均 6%（第 400 步）、8%（第 10000 步）的權重在 proposal 之外，門檻 2%（s06_09）。
6. **distortion loss 沒有超過事前門檻的效果**：`C.primary` = `C.secondary` = no_effect。N = 10 floater 指標飽和（≈ 1.0、測試 PSNR 約 13 dB，旁白標「Our reading」）；N = 120 floater 質量約降 9%，未達 10%；λ = 0.1 在 N = 120 PSNR 平均降 7.05 dB、兩個 seed 明顯變差（s08_09–s08_14）。N = 10 λ = 0.1 的 floater 質量 0.28 但質量被推到表面後方（mass_behind 0.61–0.67、前景深度誤差 0.72 → 2.89），只放畫面。
7. 沿用草稿：Kalman covariance 最多差 26%／244%（s04_09、s04_10）、D5 toy 試驗 26% 未達事先定的一半（s06_06）、contraction 前景深度誤差 1.26 倍（s05_08、s10_04）、LPIPS 輸給 SVS（s09_09–s09_10）。

## (d) 全片 B、C、posthoc、B_orig 數字對照（逐個；未用 C_orig）

| id | 句中數字 | 來源鍵 | 未捨入值 |
|---|---|---|---|
| s06_08 | 32、32、16（設定） | B.n_samples.prop、B.n_samples.nerf | 32、16 |
| s06_09 | 6% | B.viol_mass_1_early | 0.06359948093692462 |
| s06_09 | 8% | B.viol_mass_1_final | 0.07505300641059875（7.505% → 8） |
| s07_02 | 16、32（設定） | B.n_samples.iii.big、iii_prime.big | 16、32 |
| s07_04 | 13.81 dB | summary.md〔B/final.csv｜iii〕B_orig 平均 | 13.236530925965099、13.09209743816273、15.090100949884247 → 13.8062 |
| s07_04 | 9.35 | B_orig.vs_single_pass_db（取絕對值） | -9.35301832657185 |
| s07_05 | step 500（比較，無新數字） | B/curves.csv｜iii；SPEC §11.1 | 14.2497／14.2386／15.8763 對 13.6377／13.5778／15.6206 |
| s07_06 | 2,500、10,000 | amendment.anneal_steps、B.steps | 2500、10000 |
| s07_08 | 3.94 | B.final_gap_db（B.quality = iii_better） | 3.9434342923804167 |
| s07_08 | 28.69 | summary.md〔B_amend/final.csv｜iii〕平均 | 28.796261196766284、28.672580812190418、28.597293633752617 → 28.6887 |
| s07_08 | 24.75 | summary.md〔B_amend/final.csv｜ii〕平均 | 21.704118937854545、25.379977847906115、27.15173597980741 → 24.7453 |
| s07_09 | 7.09 | B.final_gap_db_per_seed[0] | 7.092142258911739 |
| s07_09 | 1.45 | B.final_gap_db_per_seed[2] | 1.4455576539452082 |
| s07_10 | 1 dB | SPEC §3 規則 0a 門檻（規則值） | 1.0 |
| s07_10 | 0.94 | SPEC §11.3、B/curves.csv｜ii（最終步 − 第一個評估點；不再引 posthoc 鍵） | -0.9444726699970829（另 +0.4654564480732084、+1.6817471756043432） |
| s07_10 | 「can't measure a speed-up」 | B.speed_verdict | null（baseline_not_trained） |
| s07_11 | step 500、每個 seed、兩個版本（無倍數） | posthoc.B_vs_single.iii／iii_prime.n_seeds_reached_at_first_eval | 3、3（ratio 23.44／19.53 只是下界，不引用） |
| s08_09 | 13 dB | summary.md〔C_amend/final.csv｜psnr_all｜n_views=10〕 | 13.46、12.97、12.60 |
| s08_10 | 1.0 | C.N10.F0_mean、F1_mean | 0.9998476902643839、0.9999109109242758 |
| s08_12 | 9% | C.N120.rel1_mean（取絕對值，整數） | -0.09404280087948284 |
| s08_12 | 10% | SPEC §4 partly 門檻 | -0.10 |
| s08_13 | 63% | C.N10.dist15_ratio → 1 − ratio | 0.3650221375174983 → 63.4978% |
| s08_13 | 36% | C.N120.dist15_ratio → 1 − ratio | 0.6440708314723319 → 35.5929% |
| s08_14 | 7.05（0.1、120 是設定） | C.N120.dpsnr2_mean（取絕對值） | -7.048617713536296；rel2_per_seed [3.4168, 6.3824, -0.0951]；README 逐 seed PSNR 20.59／16.11／28.22 |
| s10_05 | 3.94、「speed-up not measurable」 | B.final_gap_db；B.speed_verdict | 3.9434342923804167；null |
| s10_06 | 「no effect past our bar」、9% | C.primary；C.N120.rel1_mean | "no_effect"；-0.09404280087948284 |

顯示規則：9.4% 距 10% 門檻未碰到，依 SPEC §8 顯示規則 2 取整數 9%（第 1 輪誤用 9.4，已改）；畫面小字仍寫 −9.4%。N = 120 的 ΔPSNR +0.34 dB（逐 seed +0.08／+0.67／+0.26），旁白不提，畫面標。沒有句子使用 `B.equal_time_diff_db`（三個 seed 都是外插）、`B.speedup_*`、posthoc ratio。

## (e) 第 2 輪修改對照（新舊 id）

新 id 為最終 id，舊 id 為第 1 輪 script.json 的 id。

| 新 id | 舊 id | 修改 |
|---|---|---|
| s01_01 | s01_01 | visual 加「original annealing schedule」小字 |
| s01_07、s09_05 | 同 | zh「標題宣稱／標題數字」→「主打宣稱／主打數字」 |
| s02_04 | s02_04 | visual：卡片下方小字做成獨立面板標 Paper |
| s02_07 | （新） | 加 Samples 句（facts §10 p.2 ＋ our reading） |
| s02_08 | s02_07 | Weight；zh「緊緻的位置」→「集中在一小段」 |
| （刪） | s02_08 | Ambiguity bites 旁白刪，移到畫面 |
| s03_01 | s03_01 | 「Quick recap」→「Recap」（為了字數） |
| s03_07、s03_08 | 同 | visual：「paper never mentions hash encoding」併入 Illustration 卡，不另標 Paper |
| s04_01 | s04_01 | 加「a step called contraction」 |
| （刪） | s04_07 | Kalman 句旁白刪，移到畫面 |
| s05_03 | s05_03 | 近遠平面移到畫面 |
| s05_05、s05_06 | s05_05 | 拆成兩句；第一次解釋 PSNR；用「the third setup」取代「contraction」（不講因果） |
| s05_07 | s05_06 | 「342 times as many」；seed 首次出現時解釋 |
| s05_08 | s05_07 | 已是「1.26 times the best box's」（不改） |
| s06_01 | s06_01 | visual：層數寬度小字做成獨立面板標 Paper |
| s06_06 | s06_06 | 「In 200 of our toy trials」、補「short of the half we required」 |
| s07_03 | s07_03 | distortion loss 一句說明 |
| s07_04、s07_05 | s07_04 | 拆成兩句；加 pre-registered |
| s07_10 | s07_09 | 結尾改「so we can't measure a speed-up」；src 改引 SPEC §11.3 與 B/curves.csv |
| s07_11 | s07_10 | 補 say_en |
| s08_06 | s08_06 | 「In the paper's one-scene ablation, PSNR barely moved」 |
| s08_09、s08_10 | s08_09 | 拆成兩句；visual 加 λ = 0.1 的 mass_behind 0.61–0.67、前景深度誤差 0.72 → 2.89 |
| s08_11 | s08_10 | 內容不變 |
| s08_12 | s08_11 | 9.4% → 9%；visual 補 dpsnr1 +0.34 dB |
| s08_13 | s08_12 | 補「Comparing 0.01 with 0」 |
| s08_14 | s08_13 | 「With 120 photos at 0.1, PSNR fell 7.05 dB, two seeds much worse」 |
| s08_02 | s08_02 | zh 改成「被錯誤地重建成靠近相機的一團半透明霧」 |
| s09_03 | s09_03 | visual：長條與參數量標 Redrawn from Table 1；「× 2.17」獨立面板標 Computed |
| s09_06、s09_07 | s09_06 | 拆成兩句 |
| s09_09、s09_10 | s09_08 | 拆成兩句；say_en 用 L P I P S |
| （刪） | s09_07（Per scene…） | 旁白刪，移到畫面 |
| s10_01 | s10_01 | 縮短 |
| s10_02 | s10_02 | say_en：Instant N G P |
| s10_04 | s10_04 | 「foreground depth error 1.26 times the best box's」 |
| s10_06 | s10_06 | 9.4% → 9%；「no visible effect」→「no effect past our bar」（避免與「fell about 9%」矛盾） |
| s10_07 | s10_07 | visual 補「20,000 steps」 |

## (f) 沒有照做的項目與待決

- s05_05 沒有講「option (c)」：旁白從來沒有稱呼 (a)(b)(c)，用「the third setup」；畫面有 (a)(b)(c) 標籤。
- s06_06（30 字）、s08_06（27 字）沒拆（拆了不省字）。
- 總長恰 630.0 s，無餘裕；建議派 verifier 複核，並在實錄後再量。

## 第 2 輪驗收後的修訂（2026-12-11 18:5x，主對話）

- 阻擋 3 項已改：s07_10（旁白不再唸 −0.94；畫面三個數字標 Our experiment · post hoc；src 改引 `posthoc.B_ii_gain_per_seed`）、s10_04（Contraction with disparity spacing；記分卡列名同步）、s05_03（加回 With our near and far planes）。
- 建議項已改：s08_12（講明是 λ = 0.01 對 0）、s09_08／s09_09（解釋 LPIPS；loss → metric／objective 避免歧義）、s07_03（a penalty we meet later）、s01_04（mip-NeRF, an anti-aliased NeRF）、s06_09（旁白加 our bar was 2%）、s01_02／s07_11／s10_09 的 visual、zh 三處（s04_02、s08_13、s09_09）。
- 本檔上面段落裡過期的 id：Kalman 兩句現在是 s04_08、s04_09；SVS／LPIPS 是 s09_08、s09_09；s07_10 是 26 字、不在「超過 26 字」之列。
- 估計總長變成 1676 字 ÷ 2.6 ＝ 644.6 s（各段 45.4／44.6／52.7／57.3／62.7／71.2／78.8／101.9／66.2／63.8）。ep02 實錄約為估計的 0.92 倍（→ 約 593 s）；S6 實錄後若超過 630 s，依序刪 s09_04、s03_08。
- 未採納：s05_07 的 342 倍不寫成 342.11（有 about；畫面寫 342.11）；片尾保留一句下一集預告（outline 寫不預告，這是 S4 的決定：只說主題、不承諾日期）。
- 未揭露於畫面、需在 S5 補的小字：s08_05 的 D4 卡加一行「aligned grid chosen after the equal-width grid failed (see repo README)」；s06_06 的卡加「8 bins: our choice」。

- 第 3 輪驗收後（19:0x）：s08_12／s10_06 畫面的 −9.4% 改 −9%（§8 顯示規則）；ΔPSNR +0.34 dB 不標 within noise（樣本標準差 0.30 < 0.34）；s10_03 記分卡第一列列名改「Contraction + disparity spacing」；s10_04、s07_10 旁白依建議微調。
- 第 4 輪驗收（19:0x）全部 PASS → 劇本定稿。本檔上方過期之處以此為準：畫面的 N=120 變化也寫 −9%（不是 −9.4%）；s07_10 旁白不唸 0.94，−0.94／+0.47／+1.68 只在畫面並標 post hoc（完成通知引用時也要標 post hoc）；s07_10 現為 31 字（長句）；全片 1687 字 ≈ 648.8 s 估計。S5 注意：s07_11 的「Redrawn from … Table 2」標籤屬於論文消融卡，「× 2.66」小面板標 Computed。S6 試錄時 s07_10 若停頓不自然，可在 say_en 的「In two seeds」後加逗號（不改意思）。

## 長度刪修（2026-12-11）

起因：用 `manim/est_timings_en.py`（15 字元／秒、句間隙 0.35 s、最少 1.2 s）估，原 94 句最後一句結束在 680.5 s。目標 ≤ 640 s。刪修後 86 句，最後一句結束在 **637.5 s**（實錄約 ×1.024 ≈ 652.8 s）。各段秒數（含句間隙）：1 段 46.8、2 段 46.7、3 段 45.6、4 段 55.7、5 段 63.9、6 段 69.9、7 段 85.9、8 段 100.3、9 段 57.7、10 段 65.3。本檔上方的字數／秒數表（2.6 字／秒法）已過期，以此為準。被刪句子的旁白與畫面都併到相鄰句的 `visual`（標「原旁白（id，已刪）」，保留原來源標籤與 `src`）。沒有改任何數字、沒有新增數字或宣稱。

### 舊 id → 處理（舊 id 指刪修前的 script.json）

| 舊 id | 處理 |
|---|---|
| s03_06 | 刪，併入 s03_05 的 visual：「The wider the blob, the more the high frequencies average away.」（衰減曲線圖照留） |
| s03_08 | 刪，併入 s03_07 的 visual：「That is our choice; the paper never mentions hash encodings.」（卡內文「our choice, not the paper's」與「the paper never mentions hash encoding」仍在畫面） |
| s04_04 | 刪，併入 s04_03 的 visual：「We checked it numerically: the largest error was rounding noise.」（max error 4.1e-16 小字仍在畫面） |
| s05_05＋s05_06 | 合併為一句：「Background PSNR, a pixel-accuracy score where higher is better, was 5.84 dB above the best box with the third setup, and the foreground 0.23 dB.」；舊 s05_06「The foreground was 0.23 dB above.」併入 |
| s06_03 | 刪，併入 s06_02 的 visual：「That is 128 small queries plus 32 big ones; NeRF used 256 big ones.」（兩張計數卡 160 對 256 仍在畫面） |
| s08_05 | 刪，併入 s08_04 的 visual：「Equation 15 computes it from midpoint distances plus a width term per interval.」（Eq. 14→15 轉換與兩張獨立卡仍在畫面） |
| s08_13 | 改寫（因 Eq. 15 不再於旁白出現）：「Comparing 0.01 with 0, the weights did tighten: Eq. 15 was 63% lower with 10 photos, 36% with 120.」→「At 0.01 versus 0, the weights did tighten: the loss itself, per ray, was 63% lower with 10 photos, 36% with 120.」；數字不變 |
| s09_04 | 刪，併入 s09_03 的 visual：「Bigger mip-NeRF and NeRF++ get close, 26.19 and 26.39 dB, but train about three times slower.」（Table 1 的兩個 bigger 列高亮改在 s09_03 畫面） |
| s10_01 | 刪，併入 s10_02（新 s10_01）的 visual：「The paper admits it can miss thin structures, and gives no repeat runs.」（三張限制卡與「Not in the paper」清單仍在畫面） |
| s10_02 | 開頭「Nor does it…」→「The paper never mentions Instant-NGP; …」（前一句已刪，「Nor」失去指涉）；zh 同步 |
| s08_07、s10_06 | say_en 只改「one hundred twenty」→「a hundred twenty」（兩處；s08_13 同改） |

### 新舊 id 對照（只列有變動；未列者不變）

s03_07→s03_06；s04_05→s04_04、s04_06→s04_05、s04_07→s04_06、s04_08→s04_07、s04_09→s04_08、s04_10→s04_09；s05_07→s05_06、s05_08→s05_07、s05_09→s05_08；s06_04→s06_03、s06_05→s06_04、s06_06→s06_05、s06_07→s06_06、s06_08→s06_07、s06_09→s06_08；s08_06→s08_05、s08_07→s08_06、s08_08→s08_07、s08_09→s08_08、s08_10→s08_09、s08_11→s08_10、s08_12→s08_11、s08_13→s08_12、s08_14→s08_13；s09_05→s09_04、s09_06→s09_05、s09_07→s09_06、s09_08→s09_07、s09_09→s09_08；s10_02→s10_01、s10_03→s10_02、s10_04→s10_03、s10_05→s10_04、s10_06→s10_05、s10_07→s10_06、s10_08→s10_07、s10_09→s10_08。

說明：上方各節與「第 2 輪驗收後的修訂」所寫的 id 依刪修前編號，讀時請用此對照轉換（例：修正揭露 s07_04–s07_07、s07_10 的 id 沒變；s10_07 「Our limits」現為 s10_06；s10_04 的「together」現為 s10_03）。

### 刪掉後觀眾最可能少知道的 3 件事

1. 「contract 的數值驗證」（最大誤差只是捨入雜訊）與「Gaussian 寬度為何要被平均掉」只剩畫面小字，不看畫面的人只會聽到結論。
2. 論文自己承認的限制（細結構可能漏掉）與「沒有重複實驗」旁白沒了，只剩畫面清單；放大版 mip-NeRF／NeRF++ 其實接近但慢三倍這個對照也只剩畫面。
3. 我們方法的第二層細節：每條光線 128 小查詢＋32 大查詢對 NeRF 256 大查詢的算式，以及 Eq. 15 的實際算法（中點距離＋寬度項）只剩畫面；旁白只講「loss 本身的值降了 63%／36%」。

### S5 期間的 visual 修訂（2026-12-11）

- s03_02 的 visual 標籤由「Redrawn from Barron et al., Mip-NeRF 360, Eq. 5–6, p.3（概念示意）」改為「Illustration（可附 after Eq. 5–6, p.3）」。理由：Eq. 5–6 沒有圖可重畫，權重長條的高度是示意值；Redrawn from 只給重畫論文圖表用，示意值不可看起來像論文數據（seg3 第 1 輪驗收提出，主對話裁定）。旁白未動。
- s05_08 的 visual：論文對照小卡拿掉訓練時間「8.79 vs 7.09 h (TPU v2, 32 cores)」，只留「Paper's own ablation (one scene, one run): without contraction 23.77 vs 24.37 dB」＋「not our setup — shown for context」。理由：這句旁白只有約 5 秒、畫面一次進 4 張卡（seg5 第 4 輪驗收量到約 44 個新字／4.3 s），訓練時間與本段「映射＋間距一起改」的畫質論點無關；拿掉不影響任何旁白宣稱，也不改數字。旁白未動。
- s05_08 的 visual：「one scene」改「bicycle scene」，與畫面一致（facts 的 Table 2 該列是 bicycle）。
- s04_02 的 visual 標籤由 Redrawn from Fig. 2, p.4 改為 Computed（附 after Fig. 2, p.4）：Fig. 2 沒有格線，格線圖是我們的資料，且與 s04_01 是同一張圖（seg4 第 1 輪驗收）。
- s04_05 的 visual：引文補回 classic（論文 p.3 原文「functionally equivalent to the classic Extended Kalman filter」；原規格漏字）；線性化橢圓改淺灰。
- s04_06 的 visual：Monte-Carlo 點用紅（SAMPLE_C）、線性化橢圓淺灰並畫在上層、圖例加色票（原規格「黃點＋紅橢圓」與全片「紅＝取樣、黃＝權重」衝突）。
- 顯示慣例補記：百分比四捨五入為 0 時顯示「<1%」（SPEC §8 只寫「百分比整數」，沒有這條；這是畫面顯示慣例，不是預先註冊的規則，SPEC 不動）。seg4 的 5×4 表每格取兩個方向中較大的 cov_rel_err，畫面要註明。
- s06_04 的 visual：toy 直方圖改標 Illustration（after Eq. 12–13, p.5；「picked toy example · 8 bins: our choice」）——它是場景內現算、挑過 seed 的例子，作法與 D5（exp/D/prop_toy.json）不同，不可標 Computed 也不可說是 D5 的情境；低估區用白框（紅色保留給取樣點）。
- s06_07 的 visual：標籤改 Our experiment；proposal field 一列的 Paper 欄改引論文 p.6 原話「the proposal MLP」（單數），不寫「sharing not stated」。理由：p.6 寫「two stages of evaluation and resampling of the proposal MLP」，可讀成共用一個；facts §6.1／SPEC §1.3 記的是「沒寫是否共用」，兩種讀法都說得通，所以畫面只引原話，「our choice, not the paper's」只掛在取樣數。旁白（只說我們共用）不受影響。SPEC 不動。
- s06_08：畫面要寫明 6%／8% 是質量（Eq. 12 bound；2,048 條光線、3 seeds 平均、對第 2 階段 proposal），圖的高度是密度且每格各自縮放；單條光線自己的違反量（非 judgement 鍵）不上畫面。
- s07_11 的 visual：論文消融小卡（Table 2 無 proposal 列）與 × 2.66 面板移除；該列（D：24.26 dB、18.89 h）改在 s09_06 的 Table 2 重畫中高亮，× 2.66 不上畫面。理由：s07_11 約 8 秒，原規格約 65 字（上限約 24 字），且 × 2.66（論文的訓練時間比）在畫面上比我們自己的 post hoc 結果更醒目（seg7 第 1 輪驗收）。另加：畫面註明第 500 步數值來自修正後的 run、12 views；(i) 水平線用變體色不用白。
- s07_06 標籤 Illustration → Computed（after Eq. 18, p.11）；s07_07 標籤 Our reading → Our experiment（protocol）。
- 12／24 張視角：曲線（curves.csv）是 12 張測試視角、最終數字卡（final.csv）是 24 張；同一畫面同時出現兩種時，表頭／軸標必須各自寫明（seg7 第 1 輪驗收：s07_05、s07_08、s07_09）。s07_08 src 的 31.1495 實為 31.1483（顯示 31.15 不變）。
- s09_06 的 visual：取消無對應旁白的 Table 2 整表重畫（該句只有約 2.2 秒，沒有時間）；9 點小圖提早到 s09_05 尾段進場。Table 2 各列分散呈現：H 列 s05_08、B 列 s08_05、D 列（無 proposal：18.89 h vs 7.09 h、24.26 vs 24.37 dB）改放 s10_04 記分卡的論文對照小字（先前一度寫成放 s09_06，以本條為準）。A（−3.88 dB）、F 列不再上畫面；description.md 的來源段可補一句。

### 2026-12-11 深夜補記（seg9／seg10 驗收後的 visual 修訂；narration 未動）
- s09_06：48.57% 的畫面用語定為「mean of the 9 MSEs: 48.57% lower」（先平均 9 個場景的 MSE 再算降幅；9 個降幅的平均是 54.55%，不上畫面）。Table 1 區不放「TPU v2 · 32 cores」（s09_03 已有）。
- s10_01：三張「論文自述限制」小卡取消；「p.1–15」改「full text」（論文 18 頁，搜尋範圍是全文）；「t_n, t_f, L」改「values of t_n, t_f, L」。
- s10_02：免責聲明用「hash grid」「3 seeds」（旁白有唸）。
- s10_04：論文對照行拿掉「one run」（論文沒有這樣寫），標 Paper · p.7–8；第 2 列加「after our post hoc fix · original run: 13.81 dB」。**待辦**：script.json s05_08／s10_04 的 visual 與 seg5.py 仍有「one run」，下次一併改。
- s10_05：第 3 列 −9% 用 callout 樣式；「saturated」指 N=10 的 floater 指標，不是 PSNR。
- s10_06：卡片標題「our limits」，四行對應旁白（contraction + spacing changed together／fix chosen after a failed run (post hoc)／opening clip／hash grid · 1 synthetic scene · 3 seeds）。

## 2026-12-12 S7：s08_05 刪字裁定
- 背景：S7 正式旁白後 s08_05 旁白沒唸出的字約 33 個、可讀 9.4 s（約 3.5 字／秒）；S5 已用「提早進場」修過兩輪，這次改刪字（主對話裁定）。
- 刪了什麼：(1) Our reading 卡「(paper: height = w)」整段刪，剩「w_s = w / width」；(2) D4 格子揭露「aligned grid, chosen after equal-width failed」縮成「post hoc grid」（3 字，仍明講格子是事後選的，沒有整行拿掉）；(3) D4 第二行「flat reading: off by ~99% (median)」改「flat reading: ~99% off (median)」（少 1 字，意思不變）。兩個數字（within 0.004%、~99% (median)）與各自指的對象（divided-by-width reading、flat reading）都保留；消融卡 24.41／24.37、(bicycle scene)、出處未動。
- 結果：沒唸出的字 33 → 25（消融卡 8、Our reading 5、D4 12）；可讀 26.2–35.6 s＝9.4 s，約 2.66 字／秒。
- 為什麼：同一個計法（render log 的 WORDS、不含右上 pill 與出處行）下超過 3 字／秒，且旁白變短後沒有更多提早進場的空間。
- 順帶：「depth maps」白底線與兩行小字轉白從段內 8.4 s 延後到 9.4 s（貼近旁白唸到 depth maps）；script.json s08_05、s08_13 的 visual 已同步（s08_13 原寫「強調 λ = 0.1 那根」，實際強調的是兩個變差 seed 的 ΔPSNR 格）。
