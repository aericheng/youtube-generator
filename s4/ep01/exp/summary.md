# 自製實驗：旁白用關鍵數字（自動產生）

> 由 `summarize.py` 從 CSV 產生，請勿手改。每個數字後的〔檔案｜欄位｜篩選〕是它的來源。
> 設定：1024×1024 影像、10000 steps、batch 2^16、GPU NVIDIA GeForce RTX 5070 Ti、PyTorch 2.8.0+cu128〔A/meta.json〕。影片上請標「自製實驗」。

## 實驗 A：encoding 對照（最終 PSNR = 平均 ± 標準差，seeds 0, 1, 2）

| method | 最終 PSNR (dB) | MLP 參數 | encoding 參數 | 每步 ms | lr |
|---|---|---|---|---|---|
| none_2x64 | 15.62 ± 0.07 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=none_2x64〕 | 4,547 〔A/summary.csv｜mlp_params｜method=none_2x64〕 | 0 〔A/summary.csv｜enc_params｜method=none_2x64〕 | 1.60 〔A/summary.csv｜ms_per_step_mean｜method=none_2x64〕 | 0.01 〔A/meta.json｜lr｜none_2x64〕 |
| none_8x256 | 17.41 ± 0.15 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=none_8x256〕 | 462,083 〔A/summary.csv｜mlp_params｜method=none_8x256〕 | 0 〔A/summary.csv｜enc_params｜method=none_8x256〕 | 11.60 〔A/summary.csv｜ms_per_step_mean｜method=none_8x256〕 | 0.01 〔A/meta.json｜lr｜none_8x256〕 |
| freq_8x256 | 32.55 ± 0.63 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=freq_8x256〕 | 471,811 〔A/summary.csv｜mlp_params｜method=freq_8x256〕 | 0 〔A/summary.csv｜enc_params｜method=freq_8x256〕 | 11.85 〔A/summary.csv｜ms_per_step_mean｜method=freq_8x256〕 | 0.001 〔A/meta.json｜lr｜freq_8x256〕 |
| dense_single | 36.93 ± 1.29 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=dense_single〕 | 4,739 〔A/summary.csv｜mlp_params｜method=dense_single〕 | 1,315,845 〔A/summary.csv｜enc_params｜method=dense_single〕 | 3.04 〔A/summary.csv｜ms_per_step_mean｜method=dense_single〕 | 0.01 〔A/meta.json｜lr｜dense_single〕 |
| dense_multi | 40.74 ± 1.01 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=dense_multi〕 | 6,467 〔A/summary.csv｜mlp_params｜method=dense_multi〕 | 1,423,328 〔A/summary.csv｜enc_params｜method=dense_multi〕 | 3.80 〔A/summary.csv｜ms_per_step_mean｜method=dense_multi〕 | 0.01 〔A/meta.json｜lr｜dense_multi〕 |
| hash_T14 | 32.73 ± 0.42 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=hash_T14〕 | 6,467 〔A/summary.csv｜mlp_params｜method=hash_T14〕 | 285,310 〔A/summary.csv｜enc_params｜method=hash_T14〕 | 3.44 〔A/summary.csv｜ms_per_step_mean｜method=hash_T14〕 | 0.01 〔A/meta.json｜lr｜hash_T14〕 |
| hash_T18 | 40.10 ± 0.25 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=hash_T18〕 | 6,467 〔A/summary.csv｜mlp_params｜method=hash_T18〕 | 1,421,278 〔A/summary.csv｜enc_params｜method=hash_T18〕 | 4.25 〔A/summary.csv｜ms_per_step_mean｜method=hash_T18〕 | 0.01 〔A/meta.json｜lr｜hash_T18〕 |

- 各方法在第 1000 步的 PSNR（seed 平均）〔A/curves.csv｜psnr_db｜step=1000, mean over seeds〕：none_2x64 15.08 dB、none_8x256 16.17 dB、freq_8x256 21.56 dB、dense_single 29.54 dB、dense_multi 32.65 dB、hash_T14 26.64 dB、hash_T18 31.25 dB
- 第一次達到 hash_T14 最終 PSNR（32.73 dB）的步數（seed 平均曲線）〔A/curves.csv｜step, psnr_db｜mean over seeds; target = A/summary.csv final_psnr_mean of hash_T14〕：none_2x64 未達到、none_8x256 未達到、freq_8x256 第 9500 步、dense_single 第 2100 步、dense_multi 第 1100 步、hash_T14 第 9400 步、hash_T18 第 1300 步
- 補充：每個 seed 曲線上的最高 PSNR（不是規格的「最終 PSNR」，只用來看最後一步是否剛好掉下去）〔A/curves.csv｜psnr_db｜max over steps per seed〕：none_2x64 15.70/15.66/15.75；none_8x256 17.52/17.36/17.46；freq_8x256 32.91/32.94/33.52；dense_single 36.91/38.19/37.54；dense_multi 41.16/41.42/41.23；hash_T14 33.16/32.44/33.44；hash_T18 40.50/40.48/40.20
- lr 搜尋（seed 0，2000 步）〔A/lr_search.csv｜psnr_db〕：none_2x64 lr=0.01 → 15.34；none_2x64 lr=0.001 → 14.80；none_2x64 lr=0.0001 → 12.86；none_8x256 lr=0.01 → 16.67；none_8x256 lr=0.001 → 16.56；none_8x256 lr=0.0001 → 15.91；freq_8x256 lr=0.01 → 20.22；freq_8x256 lr=0.001 → 23.28；freq_8x256 lr=0.0001 → 20.13；dense_single lr=0.01 → 32.20；dense_single lr=0.001 → 22.07；dense_single lr=0.0001 → 20.47；dense_multi lr=0.01 → 35.38；dense_multi lr=0.001 → 28.21；dense_multi lr=0.0001 → 21.45
- 單一解析度 dense grid 的 F = 5（對齊 hash_T18 參數量）〔A/meta.json｜dense_single.F_single〕

## 實驗 B：hash 表大小 T 掃描

| log2 T | 最終 PSNR (dB) | encoding 參數 | 1:1 層數 | 每步 ms |
|---|---|---|---|---|
| 8 | 19.13 ± 0.07 〔B/sweep.csv｜final_psnr_db｜log2T=8, 3 seeds, mean ± sample std〕 | 8,192 〔B/sweep.csv｜enc_params｜log2T=8〕 | 0 〔B/sweep.csv｜num_dense_levels｜log2T=8〕 | 4.02 〔B/sweep.csv｜ms_per_step｜log2T=8, 3 seeds, mean〕 |
| 10 | 21.15 ± 0.22 〔B/sweep.csv｜final_psnr_db｜log2T=10, 3 seeds, mean ± sample std〕 | 29,436 〔B/sweep.csv｜enc_params｜log2T=10〕 | 3 〔B/sweep.csv｜num_dense_levels｜log2T=10〕 | 4.58 〔B/sweep.csv｜ms_per_step｜log2T=10, 3 seeds, mean〕 |
| 12 | 25.48 ± 0.16 〔B/sweep.csv｜final_psnr_db｜log2T=12, 3 seeds, mean ± sample std〕 | 95,474 〔B/sweep.csv｜enc_params｜log2T=12〕 | 6 〔B/sweep.csv｜num_dense_levels｜log2T=12〕 | 4.16 〔B/sweep.csv｜ms_per_step｜log2T=12, 3 seeds, mean〕 |
| 14 | 32.73 ± 0.42 〔B/sweep.csv｜final_psnr_db｜log2T=14, 3 seeds, mean ± sample std〕 | 285,310 〔B/sweep.csv｜enc_params｜log2T=14〕 | 9 〔B/sweep.csv｜num_dense_levels｜log2T=14〕 | 3.44 〔B/sweep.csv｜ms_per_step｜log2T=14, 3 seeds, mean〕 |
| 16 | 38.16 ± 0.64 〔B/sweep.csv｜final_psnr_db｜log2T=16, 3 seeds, mean ± sample std〕 | 749,224 〔B/sweep.csv｜enc_params｜log2T=16〕 | 12 〔B/sweep.csv｜num_dense_levels｜log2T=16〕 | 4.87 〔B/sweep.csv｜ms_per_step｜log2T=16, 3 seeds, mean〕 |
| 18 | 40.10 ± 0.25 〔B/sweep.csv｜final_psnr_db｜log2T=18, 3 seeds, mean ± sample std〕 | 1,421,278 〔B/sweep.csv｜enc_params｜log2T=18〕 | 15 〔B/sweep.csv｜num_dense_levels｜log2T=18〕 | 4.25 〔B/sweep.csv｜ms_per_step｜log2T=18, 3 seeds, mean〕 |
| 20 | 40.74 ± 1.01 〔B/sweep.csv｜final_psnr_db｜log2T=20, 3 seeds, mean ± sample std〕 | 1,423,328 〔B/sweep.csv｜enc_params｜log2T=20〕 | 16 〔B/sweep.csv｜num_dense_levels｜log2T=20〕 | 4.28 〔B/sweep.csv｜ms_per_step｜log2T=20, 3 seeds, mean〕 |

## 實驗 C1：碰撞率（T = 2^14）

- 前 9 層 (N_l+1)² ≤ 2^14，用 1:1 索引、碰撞率 0 〔C/collision_by_level.csv｜is_dense, collision_rate｜hash_fn=xor_prime, log2T=14〕

| level | N_l | 格點數 | 1:1 | 用到的列 | 空列 | 碰撞率 (xor) | 每列最多 (xor) | 每列平均 (xor) | 碰撞率 (linear) | 每列最多 (linear) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 289 | 是 | 289 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 1 | 20 | 441 | 是 | 441 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 2 | 25 | 676 | 是 | 676 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 3 | 32 | 1,089 | 是 | 1,089 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 4 | 40 | 1,681 | 是 | 1,681 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 5 | 50 | 2,601 | 是 | 2,601 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 6 | 64 | 4,225 | 是 | 4,225 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 7 | 80 | 6,561 | 是 | 6,561 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 8 | 101 | 10,404 | 是 | 10,404 | 0 | 0.0% | 1 | 1.00 | 0.0% | 1 |
| 9 | 128 | 16,641 | 否 | 10,578 | 5,806 | 72.8% | 3 | 1.57 | 3.1% | 2 |
| 10 | 161 | 26,244 | 否 | 13,608 | 2,776 | 85.3% | 4 | 1.93 | 75.1% | 2 |
| 11 | 203 | 41,616 | 否 | 15,988 | 396 | 95.0% | 4 | 2.60 | 100.0% | 3 |
| 12 | 256 | 66,049 | 否 | 16,384 | 0 | 100.0% | 6 | 4.03 | 100.0% | 5 |
| 13 | 322 | 104,329 | 否 | 16,384 | 0 | 100.0% | 10 | 6.37 | 100.0% | 7 |
| 14 | 406 | 165,649 | 否 | 16,384 | 0 | 100.0% | 14 | 10.11 | 100.0% | 11 |
| 15 | 512 | 263,169 | 否 | 16,384 | 0 | 100.0% | 19 | 16.06 | 100.0% | 17 |

來源：〔C/collision_by_level.csv｜N_l, num_vertices, is_dense, used_slots, collision_rate, max_per_slot, mean_per_slot｜log2T=14; hash_fn=xor_prime 與 linear〕；「空列」= 該層表格大小（1:1 層為格點數，hash 層為 T）− used_slots。

## 實驗 C2：隨機兩點在幾層同時共用同一組 4 個列號

- xor 質數 hash，字面定義（含同一格）：T=2^10：1,000,000 對中 16 層全共用 0 對、至少 1 層 5,926 對、最多 15 層；T=2^14：1,000,000 對中 16 層全共用 0 對、至少 1 層 5,332 對、最多 15 層；T=2^18：1,000,000 對中 16 層全共用 0 對、至少 1 層 5,331 對、最多 15 層 〔C/pair_shared_levels.csv｜count｜num_shared_levels=16 / >=1 / max with count>0〕
- xor 質數 hash，排除同一格（真碰撞）：T=2^10：1,000,000 對中 16 層全共用 0 對、至少 1 層 596 對、最多 2 層；T=2^14：1,000,000 對中 16 層全共用 0 對、至少 1 層 1 對、最多 1 層；T=2^18：1,000,000 對中 16 層全共用 0 對、至少 1 層 0 對、最多 0 層 〔C/pair_shared_levels_xor_prime_genuine.csv｜count｜num_shared_levels=16 / >=1 / max with count>0〕
- 對照：線性 hash（無 XOR），字面定義：T=2^10：1,000,000 對中 16 層全共用 0 對、至少 1 層 14,874 對、最多 15 層；T=2^14：1,000,000 對中 16 層全共用 0 對、至少 1 層 5,616 對、最多 15 層；T=2^18：1,000,000 對中 16 層全共用 0 對、至少 1 層 5,331 對、最多 15 層 〔C/pair_shared_levels_linear_literal.csv｜count｜num_shared_levels=16 / >=1 / max with count>0〕
- 對照：線性 hash，排除同一格：T=2^10：1,000,000 對中 16 層全共用 0 對、至少 1 層 9,667 對、最多 4 層；T=2^14：1,000,000 對中 16 層全共用 0 對、至少 1 層 285 對、最多 2 層；T=2^18：1,000,000 對中 16 層全共用 0 對、至少 1 層 0 對、最多 0 層 〔C/pair_shared_levels_linear_genuine.csv｜count｜num_shared_levels=16 / >=1 / max with count>0〕
- 定義：a level counts as 'shared' when the sorted 4 corner slot ids of point A equal those of point B (spec definition; includes the trivial case of both points lying in the same grid cell, which is not a hash collision)〔C/C2_meta.json〕

## 實驗 C3：一半區域 loss 權重 0.01（T = 2^12）

| variant | important_right_half | unimportant_left_half | full |
|---|---|---|---|
| uniform | 30.23 ± 0.16 | 23.27 ± 0.22 | 25.48 ± 0.16 |
| left_half_w0.01 | 38.61 ± 0.12 | 17.83 ± 0.09 | 20.80 ± 0.08 |

來源：〔C/weighted_psnr.csv｜psnr_db｜variant × region, mean ± sample std over seeds〕
- 重要區域（右半）PSNR：left_half_w0.01 − uniform = +8.39 dB（逐 seed 差：+8.43, +8.37, +8.37）〔C/weighted_psnr.csv｜psnr_db｜region=important_right_half, 兩 variant 相減〕
- 不重要區域（左半）PSNR：left_half_w0.01 − uniform = -5.44 dB〔C/weighted_psnr.csv｜psnr_db｜region=unimportant_left_half, 兩 variant 相減〕
- 對照（額外，無碰撞：T = 2^20 每層 1:1，同樣兩種權重）：右半 45.02 → 46.63 dB（+1.61），左半 -5.41 dB〔C/weighted_psnr_control_T20_dense.csv｜psnr_db｜region 平均 over seeds, 兩 variant 相減〕
- 重要區域增益中可歸因於「碰撞時重要樣本主導」的部分 ≈ T=2^12 增益 − 無碰撞增益 = +8.39 − (+1.61) = +6.78 dB〔C/weighted_psnr.csv 與 C/weighted_psnr_control_T20_dense.csv｜psnr_db｜important_right_half〕
- 選定碰撞列上「最大貢獻格點占梯度量級比例」top_share 的平均（所有 seed、所有記錄 step）／右半格點占比 important_share 的平均：
  - level 8：uniform top_share 0.826、important_share 0.132；left_half_w0.01 top_share 0.808、important_share 0.471 〔C/slot_grad_detail.csv｜top_share, important_share｜level=8, mean over seeds/slots/steps〕
  - level 12：uniform top_share 0.677、important_share 0.316；left_half_w0.01 top_share 0.750、important_share 0.788 〔C/slot_grad_detail.csv｜top_share, important_share｜level=12, mean over seeds/slots/steps〕
  - level 15：uniform top_share 0.472、important_share 0.244；left_half_w0.01 top_share 0.709、important_share 0.922 〔C/slot_grad_detail.csv｜top_share, important_share｜level=15, mean over seeds/slots/steps〕

## levels/：只用前 k 層（其餘歸零）的整張 PSNR

k=1（最細 N=16）6.56 dB、k=2（最細 N=20）9.18 dB、k=4（最細 N=32）11.55 dB、k=8（最細 N=80）13.66 dB、k=12（最細 N=203）15.93 dB、k=16（最細 N=512）33.16 dB 〔levels/levels_psnr.csv｜psnr_db〕；做法見 levels/README.md（只是示意，MLP 沒看過歸零輸入）。
