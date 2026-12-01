# 測試圖改全英文後：講稿數字新舊對照（自動產生）

> 由 `number_diff.py` 從 CSV／JSON 程式化讀出，勿手改（最後的「目視」段落來自 `number-diff-visual.md`）。
> 舊 = `zh_version/exp/`（中英混排測試圖，sha256 `4d65219295d9b4d7…`）；新 = `exp/`（全英文測試圖，sha256 `e452b99a22780a57…`）。
> 欄位寫法：〔檔案｜欄位｜篩選〕，新舊兩邊都是同一個檔案的同一欄。

## 一、講稿逐句

| 句 id | `en` 片段 | 舊值 | 新值 | 來源〔檔案｜欄位｜篩選〕 |
|---|---|---|---|---|
| s2_04 | Here it is only 17.6. | 17.56 | 17.41 | A/summary.csv｜final_psnr_mean｜method=none_8x256 |
| s7_02 | No encoding: 17.6 dB. | 17.56 | 17.41 | A/summary.csv｜final_psnr_mean｜method=none_8x256 |
| s2_07 | PSNR rises to about 31. | 31.47 ± 3.55 | 32.55 ± 0.63 | A/summary.csv｜final_psnr_mean, final_psnr_std｜method=freq_8x256 |
| s7_02 | Frequency encoding: about 31 | 31.47 ± 3.55 | 32.55 ± 0.63 | A/summary.csv｜final_psnr_mean, final_psnr_std｜method=freq_8x256 |
| s7_02 | the three runs differ a lot（各 seed 最終） | 27.37 / 33.43 / 33.60 | 32.68 / 31.87 / 33.11 | A/curves.csv｜psnr_db｜method=freq_8x256, step=10000, seed 0/1/2 |
| s7_02 | （參考：各 seed 曲線最高值） | 33.11 / 33.43 / 33.80 | 32.91 / 32.94 / 33.52 | A/curves.csv｜psnr_db｜method=freq_8x256, max over steps |
| s7_02 | roughly three times as long（freq ÷ hash_T14） | 11.96 / 3.44 = 3.48× | 11.85 / 3.44 = 3.45× | A/summary.csv｜ms_per_step_mean｜method=freq_8x256 ÷ method=hash_T14 |
| s7_02 | roughly three times as long（freq ÷ hash_T18） | 11.96 / 4.29 = 2.79× | 11.85 / 4.25 = 2.79× | A/summary.csv｜ms_per_step_mean｜method=freq_8x256 ÷ method=hash_T18 |
| s7_03 | 2 to the 18th slots: 39.2 dB | 39.23 ± 0.99 | 40.10 ± 0.25 | A/summary.csv｜final_psnr_mean, final_psnr_std｜method=hash_T18 |
| s7_04 | no hashing at all … 40.5 dB | 40.52 ± 0.48 | 40.74 ± 1.01 | A/summary.csv｜final_psnr_mean, final_psnr_std｜method=dense_multi |
| s7_06 | PSNR is still 32.8 | 32.76 | 32.73 | A/summary.csv｜final_psnr_mean｜method=hash_T14 |
| s7_06 | only a fifth of the parameters | 20.0% | 20.0% | A/summary.csv｜enc_params｜hash_T14 ÷ dense_multi |
| s7_06 | Shrink it further and quality falls quickly（T=2^12 / 2^10 / 2^8） | 25.67 / 21.01 / 19.25 | 25.48 / 21.15 / 19.13 | B/sweep.csv｜final_psnr_db｜log2T=12/10/8, mean over 3 seeds |
| s5_09 | right half rose by almost 8 dB | 30.16 → 38.13（+7.97；逐 seed +8.47, +8.15, +7.30） | 30.23 → 38.61（+8.39；逐 seed +8.43, +8.37, +8.37） | C/weighted_psnr.csv｜psnr_db｜region=important_right_half, left_half_w0.01 − uniform |
| s5_10 | adds only 0.3 | 44.92 → 45.18（+0.26） | 45.02 → 46.63（+1.61；逐 seed +3.96, +0.80, +0.08） | C/weighted_psnr_control_T20_dense.csv｜psnr_db｜region=important_right_half, left_half_w0.01 − uniform |
| s5_02 | 16 vertices on average | 16.06 | 16.06 | C/collision_by_level.csv｜mean_per_slot｜hash_fn=xor_prime, log2T=14, level=15 |
| s4_07 | first 9 levels are one-to-one and the last 7 collide | 9 / 7 | 9 / 7 | C/collision_by_level.csv｜is_dense｜hash_fn=xor_prime, log2T=14（1:1 層數 / 其餘） |
| s5_05 | a million random pairs … Only 1 pair … no pair on two or more levels | 1,000,000 對；≥1 層 1；≥2 層 0 | 1,000,000 對；≥1 層 1；≥2 層 0 | C/pair_shared_levels_xor_prime_genuine.csv｜count｜log2T=14, num_shared_levels ≥1 / ≥2 |

## 二、定性說法是否仍成立

1. **s7_04「分數最高的是不用 hash 的多層格子」**：新排名 dense_multi 40.74 > hash_T18 40.10 > dense_single 36.93 > hash_T14 32.73 > freq_8x256 32.55 > none_8x256 17.41 > none_2x64 15.62（舊：dense_multi > hash_T18 > dense_single…）。最高者 = `dense_multi`，**仍成立**；與第二名 `hash_T18` 差 0.65 dB（兩者 std 1.01、0.25）。〔A/summary.csv｜final_psnr_mean, final_psnr_std〕
2. **s7_02「frequency 三次差很多」**：新 std 0.63 dB，各 seed 最終 32.68 / 31.87 / 33.11（最大差 1.25 dB）；對照 hash_T18 std 0.25、dense_multi std 1.01。舊 std 3.55（27.37 / 33.43 / 33.60）。〔A/summary.csv、A/curves.csv〕
3. **s7_02「frequency 每步約為 hash 版的三倍」**：新 freq ÷ hash_T14 = 3.45×、freq ÷ hash_T18 = 2.79×（舊 3.48×、2.79×）。〔A/summary.csv｜ms_per_step_mean〕
4. **s7_06「2^14 參數剩五分之一、PSNR 仍有 …；再往下降品質掉得很快」**：參數比 20.0%；PSNR 2^18 40.10 → 2^16 38.16 → 2^14 32.73 → 2^12 25.48 → 2^10 21.15 → 2^8 19.13；每減 4 倍的降幅：2^18→2^16 −1.94、2^16→2^14 −5.42、2^14→2^12 −7.25、2^12→2^10 −4.33、2^10→2^8 −2.02 dB。〔B/sweep.csv｜final_psnr_db, enc_params〕
5. **s5_09／s5_10 加權實驗**：小表（T=2^12）右半 +8.39 dB（舊 +7.97）；無碰撞大表（T=2^20）+1.61 dB（舊 +0.26）；差 = 可歸因於碰撞的部分 +6.78 dB（舊 +7.72）。左半（被降權）小表 -5.44 dB。〔C/weighted_psnr*.csv〕
6. **s8_02 目視**：見文末「目視」段落。

## 三、應與測試圖無關、必須完全不變的統計

| 檔案 | 舊 sha256 | 新 sha256 | 相同？ |
|---|---|---|---|
| C/collision_by_level.csv | `3c0e3569eaca93f0…` | `3c0e3569eaca93f0…` | 是 |
| C/pair_shared_levels.csv | `16ed5b79122fc62a…` | `16ed5b79122fc62a…` | 是 |
| C/pair_shared_levels_xor_prime_genuine.csv | `e148f0f41fb82729…` | `e148f0f41fb82729…` | 是 |
| C/pair_shared_levels_linear_literal.csv | `fed898fb8ca6f1c7…` | `fed898fb8ca6f1c7…` | 是 |
| C/pair_shared_levels_linear_genuine.csv | `a6fc1ec2fbbc9b2d…` | `a6fc1ec2fbbc9b2d…` | 是 |

結論：全部逐位元組相同（碰撞統計只取決於格點座標與 hash 函數，與影像內容無關）。

## 四、完整表（參考）

| method | 舊 PSNR | 新 PSNR | 新各 seed 最終 | 舊 ms/step | 新 ms/step |
|---|---|---|---|---|---|
| none_2x64 | 15.89 ± 0.17 | 15.62 ± 0.07 | 15.68 / 15.64 / 15.55 | 1.02 | 1.60 |
| none_8x256 | 17.56 ± 0.04 | 17.41 ± 0.15 | 17.52 / 17.24 / 17.46 | 11.82 | 11.60 |
| freq_8x256 | 31.47 ± 3.55 | 32.55 ± 0.63 | 32.68 / 31.87 / 33.11 | 11.96 | 11.85 |
| dense_single | 36.68 ± 0.09 | 36.93 ± 1.29 | 35.54 / 38.10 / 37.14 | 1.75 | 3.04 |
| dense_multi | 40.52 ± 0.48 | 40.74 ± 1.01 | 39.59 / 41.42 / 41.23 | 3.78 | 3.80 |
| hash_T14 | 32.76 ± 0.27 | 32.73 ± 0.42 | 33.16 / 32.33 / 32.71 | 3.44 | 3.44 |
| hash_T18 | 39.23 ± 0.99 | 40.10 ± 0.25 | 40.26 / 40.22 / 39.81 | 4.29 | 4.25 |

〔A/summary.csv｜final_psnr_mean, final_psnr_std, ms_per_step_mean；A/curves.csv 最後一步〕

lr 搜尋結果（A/meta.json｜lr）：**有變動**：`none_8x256` 0.001 → 0.01（lr 搜尋是 seed 0、2000 步、三個候選取最高，換圖後勝出者可能改變；最終 PSNR 用的是新 lr）。

| log2 T | 舊 PSNR | 新 PSNR | enc 參數 | 1:1 層數 | 新 ms/step |
|---|---|---|---|---|---|
| 8 | 19.25 ± 0.01 | 19.13 ± 0.07 | 8,192 | 0 | 4.02 |
| 10 | 21.01 ± 0.10 | 21.15 ± 0.22 | 29,436 | 3 | 4.58 |
| 12 | 25.67 ± 0.23 | 25.48 ± 0.16 | 95,474 | 6 | 4.16 |
| 14 | 32.76 ± 0.27 | 32.73 ± 0.42 | 285,310 | 9 | 3.44 |
| 16 | 38.12 ± 0.61 | 38.16 ± 0.64 | 749,224 | 12 | 4.87 |
| 18 | 39.23 ± 0.99 | 40.10 ± 0.25 | 1,421,278 | 15 | 4.25 |
| 20 | 40.52 ± 0.48 | 40.74 ± 1.01 | 1,423,328 | 16 | 4.28 |

〔B/sweep.csv｜final_psnr_db（3 seeds mean ± sample std）, enc_params, num_dense_levels, ms_per_step〕

| k（只用前 k 層） | 舊 PSNR | 新 PSNR |
|---|---|---|
| 1 | 6.69 | 6.56 |
| 2 | 8.31 | 9.18 |
| 4 | 11.43 | 11.55 |
| 8 | 14.08 | 13.66 |
| 12 | 15.93 | 15.93 |
| 16 | 32.87 | 33.16 |

〔levels/levels_psnr.csv｜psnr_db〕（講稿未直接引用）

## 五、目視（2026-11-26，用 Read 實看新產生的重建圖）

放大框 `A/crop.json` 的 `crop`（x 520–648、y 296–424）在新圖上仍框住 12 px → 8 px 各行（12、11、10、9 px 各一行＋四行 8 px），沒有中文。

- **s8_02「表太小小字糊掉、稍大可讀但有顆粒」**（`B/recon/T{8,10,12,14,16}_crop.png`，seed 0）：**仍成立**。
  - T = 2^8：整框糊成帶紫粉色斑塊的灰白霧，一個字都讀不出來（＝「smears the small text」）。
  - T = 2^10：12 px 行勉強可讀（"Collisions are resolved"），11 px 以下字形破碎、到處是彩色雜點，8 px 行無法閱讀。
  - T = 2^12：12–9 px 行可讀，但字邊有明顯顆粒／彩色雜點；8 px 行部分可讀（abc… 那行最糟）。
  - T = 2^14：所有行可讀，只剩輕微雜點；T = 2^16：幾乎乾淨。
  - 「稍大」若要指「可讀但有顆粒」，畫面上最貼切的是 T = 2^12（T = 2^10 只有最上面一行可讀）。
- **s2_03「only raw coordinates：大色塊對、細節全糊、小字消失」**（`A/recon/none_8x256_stepfinal*.png`）：**仍成立**。整張只剩色塊與輪廓，文字區只剩 "Mu"／"H" 開頭和幾條色帶，放大框內是一片空白。
- **s7_03「2^18：小字清楚」**（`A/recon/hash_T18_stepfinal_crop.png`）：**仍成立**，8 px 各行清楚可讀。
- 補充：frequency（`freq_8x256_stepfinal_crop.png`）小字也大致可讀，但字形略歪（例如 "jumps" 的 j 變成 ı），比 hash_T18 稍軟。

