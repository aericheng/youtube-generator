# 自製實驗（s4/ep02 NeRF）：旁白用關鍵數字（自動產生）

> 由 `summarize.py` 從 CSV／JSON 產生，請勿手改。每個數字後的〔檔案｜欄位｜篩選〕是它的來源。
> GPU NVIDIA GeForce RTX 5070 Ti、PyTorch 2.8.0+cu128〔A/meta.json｜env〕。400×400、訓練 100 張、測試 25 張；影片上請標「自製實驗」。
> 深度兩種定義：`exp`＝Σ w_i (t_i + δ_i/2)（期望深度，區間中點）；`med`＝透射率 T 降到 0.5 的位置。影片上的深度圖一律用 `med`。誤差＝預測 − GT，只算 GT 有表面的像素。

## 實驗 A：encoding 對照（seeds 0, 1, 2；平均 ± 樣本標準差）

| method | 步數 | 最終 PSNR (dB) | 最終 PSNR，512 樣本評估 | encoding 參數 | MLP 參數 | 每步 ms | 訓練時間 (s) |
|---|---|---|---|---|---|---|---|
| hash_T19 | 10000 〔A/summary.csv｜steps｜method=hash_T19〕 | 35.05 ± 0.10 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=hash_T19〕 | 35.58 ± 0.10 〔A/summary.csv｜final_psnr_s512_mean, final_psnr_s512_std｜method=hash_T19〕 | 10,524,952 〔A/summary.csv｜enc_params｜method=hash_T19〕 | 9,619 〔A/summary.csv｜mlp_params｜method=hash_T19〕 | 26.48 〔A/summary.csv｜ms_per_step_mean｜method=hash_T19〕 | 264.9 〔A/summary.csv｜train_wall_s_mean｜method=hash_T19〕 |
| hash_T15 | 10000 〔A/summary.csv｜steps｜method=hash_T15〕 | 34.68 ± 0.03 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=hash_T15〕 | 35.14 ± 0.05 〔A/summary.csv｜final_psnr_s512_mean, final_psnr_s512_std｜method=hash_T15〕 | 915,468 〔A/summary.csv｜enc_params｜method=hash_T15〕 | 9,619 〔A/summary.csv｜mlp_params｜method=hash_T15〕 | 22.68 〔A/summary.csv｜ms_per_step_mean｜method=hash_T15〕 | 226.9 〔A/summary.csv｜train_wall_s_mean｜method=hash_T15〕 |
| freq_8x256 | 20000 〔A/summary.csv｜steps｜method=freq_8x256〕 | 34.57 ± 0.09 〔A/summary.csv｜final_psnr_mean, final_psnr_std｜method=freq_8x256〕 | 34.98 ± 0.28 〔A/summary.csv｜final_psnr_s512_mean, final_psnr_s512_std｜method=freq_8x256〕 | 0 〔A/summary.csv｜enc_params｜method=freq_8x256〕 | 595,844 〔A/summary.csv｜mlp_params｜method=freq_8x256〕 | 57.17 〔A/summary.csv｜ms_per_step_mean｜method=freq_8x256〕 | 1143.5 〔A/summary.csv｜train_wall_s_mean｜method=freq_8x256〕 |

最終深度誤差（128 樣本；場景單位，方塊邊長 2；帶號＝預測 − GT，負＝預測比較近；三 seed 平均）：

| method | exp |誤差| 平均 | exp 帶號中位數 | med |誤差| 平均 | med |誤差| 中位數 | med 帶號中位數 | 512 樣本：exp 帶號／med 帶號 |
|---|---|---|---|---|---|---|
| hash_T19 | 0.0287 〔A/summary.csv｜final_depth_mae_mean (exp)｜method=hash_T19〕 | -0.0084 〔A/summary.csv｜final_depth_med_signed_mean (exp)｜method=hash_T19〕 | 0.0157 〔A/summary.csv｜final_med_mae_mean｜method=hash_T19〕 | 0.0080 〔A/summary.csv｜final_med_abs_med_mean｜method=hash_T19〕 | +0.0055 〔A/summary.csv｜final_med_signed_mean｜method=hash_T19〕 | -0.0153／+0.0015 〔A/summary.csv｜final_exp_signed_med_s512_mean, final_med_signed_med_s512_mean｜method=hash_T19〕 |
| hash_T15 | 0.0248 〔A/summary.csv｜final_depth_mae_mean (exp)｜method=hash_T15〕 | +0.0008 〔A/summary.csv｜final_depth_med_signed_mean (exp)｜method=hash_T15〕 | 0.0158 〔A/summary.csv｜final_med_mae_mean｜method=hash_T15〕 | 0.0080 〔A/summary.csv｜final_med_abs_med_mean｜method=hash_T15〕 | +0.0059 〔A/summary.csv｜final_med_signed_mean｜method=hash_T15〕 | -0.0063／+0.0019 〔A/summary.csv｜final_exp_signed_med_s512_mean, final_med_signed_med_s512_mean｜method=hash_T15〕 |
| freq_8x256 | 0.0240 〔A/summary.csv｜final_depth_mae_mean (exp)｜method=freq_8x256〕 | +0.0072 〔A/summary.csv｜final_depth_med_signed_mean (exp)｜method=freq_8x256〕 | 0.0138 〔A/summary.csv｜final_med_mae_mean｜method=freq_8x256〕 | 0.0052 〔A/summary.csv｜final_med_abs_med_mean｜method=freq_8x256〕 | +0.0041 〔A/summary.csv｜final_med_signed_mean｜method=freq_8x256〕 | -0.0006／+0.0006 〔A/summary.csv｜final_exp_signed_med_s512_mean, final_med_signed_med_s512_mean｜method=freq_8x256〕 |

- hash_T19 第 1000 步 PSNR 31.84 dB（訓練 26.5 s）〔A/curves.csv｜psnr_db, train_wall_s｜method=hash_T19, step=1000, mean over seeds〕；freq_8x256 第一次達到它：第 7500 步、訓練 429.3 s 〔A/curves.csv｜psnr_db, train_wall_s｜method=freq_8x256, mean over seeds; first eval step with mean psnr >= target〕
- hash_T19 第 2000 步 PSNR 33.31 dB（訓練 53.0 s）〔A/curves.csv｜psnr_db, train_wall_s｜method=hash_T19, step=2000, mean over seeds〕；freq_8x256 第一次達到它：第 12000 步、訓練 686.8 s 〔A/curves.csv｜psnr_db, train_wall_s｜method=freq_8x256, mean over seeds; first eval step with mean psnr >= target〕
- 相同訓練時間：hash_T19 跑完 10000 步花 264.9 s、PSNR 35.05 dB 〔A/curves.csv｜train_wall_s, psnr_db｜method=hash_T19, step=10000, mean over seeds〕；freq_8x256 在同樣時間的 PSNR 約 30.67 dB、約第 4627 步（旁白取百位：約 4,600 步）（seed 平均曲線依 train_wall_s 線性內插，PSNR 與步數同一內插），最接近的評估點是第 4500 步（257.6 s，30.53 dB）〔A/curves.csv｜train_wall_s, psnr_db｜method=freq_8x256, mean over seeds〕
- 影片並排用的「相同訓練時間」一對（seed 0；PSNR 是該步 25 張測試視角的平均，不是單張）：hash_T19 第 10000 步（264.9 s，35.00 dB）對 freq_8x256 第 4500 步（259.8 s，30.60 dB）〔A/meta.json｜equal_time〕
- 各 method 在第 1000／2000／5000／10000 步的 PSNR（seed 平均）〔A/curves.csv｜psnr_db｜step=N, mean over seeds〕：hash_T19 31.84／33.31／34.62／35.05；hash_T15 30.82／32.38／33.86／34.68；freq_8x256 23.98／28.28／31.09／32.83
- C4（深度誤差隨訓練，hash_T19，med |誤差| 中位數，seed 平均）〔A/curves.csv｜med_abs_med｜method=hash_T19, mean over seeds〕：500 步 0.0148、1000 步 0.0111、2000 步 0.0094、5000 步 0.0083、10000 步 0.0080

## 實驗 B：訓練影像張數（hash_T19，5000 步，seeds 0, 1, 2）

最終測試 PSNR、深度＝全部 25 張測試視角；曲線最佳值與「最佳 − 最終」在固定的 8 張子集 [3, 4, 8, 11, 13, 16, 20, 23] 上比（每 500 步）〔B/meta.json｜curve_test_views, curve_eval_every〕。

| 張數 | 最終測試 PSNR (dB) | 曲線最佳 PSNR | 最佳步數（seed 平均） | 最佳 − 最終 | 訓練影像 PSNR | med |誤差| 中位數 | med |誤差| 平均 |
|---|---|---|---|---|---|---|---|
| 3 | 10.39 ± 0.22 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=3〕 | 14.15 ± 0.28 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=3〕 | 500 〔B/summary.csv｜best_step_mean｜n_views=3〕 | 3.59 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=3〕 | 44.67 ± 0.06 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=3〕 | 0.2632 〔B/summary.csv｜final_med_abs_med_mean｜n_views=3〕 | 0.4384 〔B/summary.csv｜final_med_mae_mean｜n_views=3〕 |
| 5 | 10.93 ± 0.14 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=5〕 | 18.30 ± 0.26 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=5〕 | 500 〔B/summary.csv｜best_step_mean｜n_views=5〕 | 6.04 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=5〕 | 41.61 ± 0.36 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=5〕 | 0.3518 〔B/summary.csv｜final_med_abs_med_mean｜n_views=5〕 | 0.5634 〔B/summary.csv｜final_med_mae_mean｜n_views=5〕 |
| 8 | 14.25 ± 0.16 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=8〕 | 22.67 ± 0.43 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=8〕 | 667 〔B/summary.csv｜best_step_mean｜n_views=8〕 | 6.73 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=8〕 | 38.84 ± 0.44 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=8〕 | 0.0279 〔B/summary.csv｜final_med_abs_med_mean｜n_views=8〕 | 0.4201 〔B/summary.csv｜final_med_mae_mean｜n_views=8〕 |
| 12 | 19.49 ± 0.37 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=12〕 | 27.08 ± 0.67 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=12〕 | 1333 〔B/summary.csv｜best_step_mean｜n_views=12〕 | 5.69 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=12〕 | 37.41 ± 0.35 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=12〕 | 0.0110 〔B/summary.csv｜final_med_abs_med_mean｜n_views=12〕 | 0.1759 〔B/summary.csv｜final_med_mae_mean｜n_views=12〕 |
| 16 | 24.71 ± 0.24 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=16〕 | 29.88 ± 0.21 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=16〕 | 1500 〔B/summary.csv｜best_step_mean｜n_views=16〕 | 3.94 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=16〕 | 36.74 ± 0.20 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=16〕 | 0.0088 〔B/summary.csv｜final_med_abs_med_mean｜n_views=16〕 | 0.0799 〔B/summary.csv｜final_med_mae_mean｜n_views=16〕 |
| 25 | 30.96 ± 0.04 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=25〕 | 32.22 ± 0.07 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=25〕 | 3167 〔B/summary.csv｜best_step_mean｜n_views=25〕 | 0.21 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=25〕 | 35.72 ± 0.08 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=25〕 | 0.0089 〔B/summary.csv｜final_med_abs_med_mean｜n_views=25〕 | 0.0230 〔B/summary.csv｜final_med_mae_mean｜n_views=25〕 |
| 50 | 34.03 ± 0.08 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=50〕 | 33.56 ± 0.16 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=50〕 | 4500 〔B/summary.csv｜best_step_mean｜n_views=50〕 | 0.10 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=50〕 | 34.41 ± 0.09 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=50〕 | 0.0083 〔B/summary.csv｜final_med_abs_med_mean｜n_views=50〕 | 0.0165 〔B/summary.csv｜final_med_mae_mean｜n_views=50〕 |
| 100 | 34.58 ± 0.21 〔B/summary.csv｜final_psnr_mean, final_psnr_std｜n_views=100〕 | 33.69 ± 0.14 〔B/summary.csv｜best_psnr_mean, best_psnr_std｜n_views=100〕 | 4667 〔B/summary.csv｜best_step_mean｜n_views=100〕 | 0.04 〔B/summary.csv｜best_psnr_mean − final_psnr_sub_mean｜n_views=100〕 | 33.96 ± 0.17 〔B/summary.csv｜train_psnr_mean, train_psnr_std｜n_views=100〕 | 0.0078 〔B/summary.csv｜final_med_abs_med_mean｜n_views=100〕 | 0.0157 〔B/summary.csv｜final_med_mae_mean｜n_views=100〕 |

- 子集規則：greedy farthest-point sampling on training camera directions, from view 0; the subset for N is the first N of the order (subsets are nested); seed changes only initialisation and ray sampling 〔B/meta.json｜subset_rule〕；訓練影像 PSNR 用的 3 張：[0, 59, 13] 〔B/meta.json｜train_psnr_views〕

## 實驗 C：幾何怎麼長出來（hash_T19 seed 0）

- 切面高度 z = -0.1、δ₀ = 0.01257 〔C/meta.json｜slice.z, delta0〕；快照測試視角 [23, 8] 〔C/meta.json｜test_view_ids〕

| 步數 | IoU（α > 0.5 對 GT 佔據） | 漂浮雜點比例 |
|---|---|---|
| 0 | 0.000 〔C/slice_metrics.csv｜iou｜step=0〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=0〕 |
| 10 | 0.000 〔C/slice_metrics.csv｜iou｜step=10〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=10〕 |
| 30 | 0.000 〔C/slice_metrics.csv｜iou｜step=30〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=30〕 |
| 100 | 0.031 〔C/slice_metrics.csv｜iou｜step=100〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=100〕 |
| 300 | 0.251 〔C/slice_metrics.csv｜iou｜step=300〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=300〕 |
| 1000 | 0.289 〔C/slice_metrics.csv｜iou｜step=1000〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=1000〕 |
| 3000 | 0.388 〔C/slice_metrics.csv｜iou｜step=3000〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=3000〕 |
| 10000 | 0.459 〔C/slice_metrics.csv｜iou｜step=10000〕 | 0.000 〔C/slice_metrics.csv｜floater_frac｜step=10000〕 |

單條光線（最終模型，512 個等距樣本；位置 − GT 深度，場景單位）：

| 光線 | 像素（視角, 列, 行） | w 最大的位置 − GT | T = 0.5 的位置 − GT | exp − GT | Σw |
|---|---|---|---|---|---|
| box | (23, 187, 267) 〔C/rays.json｜test_view, row, col｜box〕 | -0.0030 〔C/ray_box.csv｜argmax w of t − gt_depth〕 | -0.0026 〔C/ray_box.csv｜T, sigma, delta → T=0.5 crossing − gt_depth〕 | -0.0222 〔C/ray_box.csv｜sum w (t + delta/2) − gt_depth〕 | 1.000 〔C/ray_box.csv｜sum w〕 |
| sphere_edge | (23, 238, 58) 〔C/rays.json｜test_view, row, col｜sphere_edge〕 | +0.0156 〔C/ray_sphere_edge.csv｜argmax w of t − gt_depth〕 | +0.0186 〔C/ray_sphere_edge.csv｜T, sigma, delta → T=0.5 crossing − gt_depth〕 | +0.1296 〔C/ray_sphere_edge.csv｜sum w (t + delta/2) − gt_depth〕 | 1.000 〔C/ray_sphere_edge.csv｜sum w〕 |
| pillar_thin | (23, 297, 182) 〔C/rays.json｜test_view, row, col｜pillar_thin〕 | +0.0047 〔C/ray_pillar_thin.csv｜argmax w of t − gt_depth〕 | +0.0049 〔C/ray_pillar_thin.csv｜T, sigma, delta → T=0.5 crossing − gt_depth〕 | -0.0002 〔C/ray_pillar_thin.csv｜sum w (t + delta/2) − gt_depth〕 | 1.000 〔C/ray_pillar_thin.csv｜sum w〕 |

**事後補加（SPEC 判定門檻第 16 條：看過正式 run 的切面之後才加，只做描述，不是事前登記的判定）**：GT 佔據像素分 shell（−0.05 ≤ SDF < 0）與 interior（SDF < −0.05）；「預測佔據」＝ α₀ = 1 − exp(−σ δ₀) > 0.5，也就是 σ > ln 2 / δ₀ = 55.12（δ₀ = 0.01257，與 IoU、`n_pred_occupied` 同一定義）〔C/slice_shell_meta.json｜predicted_occupied, shell_width〕

| 步數 | shell 召回率 | interior 召回率 | 精確率 | shell 像素數 | interior 像素數 |
|---|---|---|---|---|---|
| 0 | 0.000 〔C/slice_shell_metrics.csv｜shell_recall｜step=0〕 | 0.000 〔C/slice_shell_metrics.csv｜interior_recall｜step=0〕 | n/a 〔C/slice_shell_metrics.csv｜precision｜step=0〕 | 13147 | 28783 |
| 10 | 0.000 〔C/slice_shell_metrics.csv｜shell_recall｜step=10〕 | 0.000 〔C/slice_shell_metrics.csv｜interior_recall｜step=10〕 | n/a 〔C/slice_shell_metrics.csv｜precision｜step=10〕 | 13147 | 28783 |
| 30 | 0.000 〔C/slice_shell_metrics.csv｜shell_recall｜step=30〕 | 0.000 〔C/slice_shell_metrics.csv｜interior_recall｜step=30〕 | n/a 〔C/slice_shell_metrics.csv｜precision｜step=30〕 | 13147 | 28783 |
| 100 | 0.068 〔C/slice_shell_metrics.csv｜shell_recall｜step=100〕 | 0.014 〔C/slice_shell_metrics.csv｜interior_recall｜step=100〕 | 0.981 〔C/slice_shell_metrics.csv｜precision｜step=100〕 | 13147 | 28783 |
| 300 | 0.471 〔C/slice_shell_metrics.csv｜shell_recall｜step=300〕 | 0.153 〔C/slice_shell_metrics.csv｜interior_recall｜step=300〕 | 0.974 〔C/slice_shell_metrics.csv｜precision｜step=300〕 | 13147 | 28783 |
| 1000 | 0.579 〔C/slice_shell_metrics.csv｜shell_recall｜step=1000〕 | 0.158 〔C/slice_shell_metrics.csv｜interior_recall｜step=1000〕 | 0.994 〔C/slice_shell_metrics.csv｜precision｜step=1000〕 | 13147 | 28783 |
| 3000 | 0.639 〔C/slice_shell_metrics.csv｜shell_recall｜step=3000〕 | 0.274 〔C/slice_shell_metrics.csv｜interior_recall｜step=3000〕 | 0.996 〔C/slice_shell_metrics.csv｜precision｜step=3000〕 | 13147 | 28783 |
| 10000 | 0.739 〔C/slice_shell_metrics.csv｜shell_recall｜step=10000〕 | 0.332 〔C/slice_shell_metrics.csv｜interior_recall｜step=10000〕 | 0.997 〔C/slice_shell_metrics.csv｜precision｜step=10000〕 | 13147 | 28783 |

- 第 10000 步：shell 召回率 0.739（門檻 ≥ 0.8）、interior 召回率 0.332（≤ 0.5）、精確率 0.997（≥ 0.9）〔C/slice_shell_metrics.csv｜shell_recall, interior_recall, precision｜step=10000〕 → **未三者都成立：只報 IoU 與這三個數字，不加「內部是空的」這類描述**

## 實驗 D：期望深度偏近與取樣間距（5000 步，seeds 0, 1, 2；平均 ± 樣本標準差）

| 模型 | 訓練 S | 評估 S | PSNR | exp 帶號中位數 | expn（exp/Σw）帶號中位數 | Σw 中位數 | med 帶號中位數 | exp |誤差| 中位數 | med |誤差| 中位數 | 前方 > 0.02 的權重 | 前方 > 0.05 的權重 | δ̄ | exp 帶號 / δ̄ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hash_T19 | 64 | 64 | 30.27 ± 0.07 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | -0.0065 ± 0.0009 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | -0.0059 ± 0.0009 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | +0.0087 ± 0.0011 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | 0.0187 ± 0.0003 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | 0.0120 ± 0.0004 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | 0.097 ± 0.002 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | 0.054 ± 0.002 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | 0.02515 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 | -0.26 ± 0.03 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=64, eval_samples=64, 3 seeds〕 |
| hash_T19 | 64 | 512 | — 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | -0.0231 ± 0.0010 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | -0.0226 ± 0.0010 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | -0.0014 ± 0.0006 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | 0.0266 ± 0.0009 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | 0.0093 ± 0.0005 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | 0.176 ± 0.010 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | 0.065 ± 0.001 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | 0.02515 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 | -0.92 ± 0.04 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=64, eval_samples=512, 3 seeds〕 |
| hash_T19 | 64 | 2048 | — 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | -0.0246 ± 0.0010 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | -0.0241 ± 0.0010 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | -0.0027 ± 0.0006 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | 0.0280 ± 0.0009 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | 0.0096 ± 0.0005 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | 0.191 ± 0.011 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | 0.067 ± 0.001 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | 0.02515 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 | -0.98 ± 0.04 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=64, eval_samples=2048, 3 seeds〕 |
| hash_T19 | 128 | 128 | 34.62 ± 0.20 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | -0.0057 ± 0.0017 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | -0.0053 ± 0.0017 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | +0.0058 ± 0.0003 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | 0.0136 ± 0.0014 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | 0.0083 ± 0.0004 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | 0.064 ± 0.005 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | 0.036 ± 0.004 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | 0.01257 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 | -0.46 ± 0.13 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=128, eval_samples=128, 3 seeds〕 |
| hash_T19 | 128 | 512 | — 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | -0.0126 ± 0.0017 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | -0.0122 ± 0.0017 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | +0.0017 ± 0.0002 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | 0.0166 ± 0.0017 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | 0.0068 ± 0.0002 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | 0.085 ± 0.005 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | 0.038 ± 0.004 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | 0.01257 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 | -1.00 ± 0.13 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=128, eval_samples=512, 3 seeds〕 |
| hash_T19 | 128 | 2048 | — 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | -0.0141 ± 0.0017 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | -0.0136 ± 0.0017 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | +0.0003 ± 0.0003 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.0176 ± 0.0018 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.0068 ± 0.0002 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.093 ± 0.005 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.039 ± 0.004 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.01257 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 | -1.12 ± 0.13 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=128, eval_samples=2048, 3 seeds〕 |
| hash_T19 | 256 | 256 | 36.70 ± 0.18 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | -0.0024 ± 0.0006 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | -0.0020 ± 0.0006 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | +0.0054 ± 0.0005 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | 0.0104 ± 0.0001 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | 0.0072 ± 0.0003 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | 0.051 ± 0.003 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | 0.025 ± 0.001 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | 0.00629 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 | -0.38 ± 0.09 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=256, eval_samples=256, 3 seeds〕 |
| hash_T19 | 256 | 512 | — 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | -0.0046 ± 0.0006 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | -0.0042 ± 0.0006 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | +0.0038 ± 0.0005 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | 0.0114 ± 0.0001 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | 0.0063 ± 0.0002 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | 0.056 ± 0.003 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | 0.025 ± 0.001 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | 0.00629 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 | -0.73 ± 0.10 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=256, eval_samples=512, 3 seeds〕 |
| hash_T19 | 256 | 2048 | — 〔D/bias.csv｜psnr_db｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | -0.0061 ± 0.0006 〔D/bias.csv｜exp_signed_med｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | -0.0057 ± 0.0006 〔D/bias.csv｜expn_signed_med｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | +0.0024 ± 0.0005 〔D/bias.csv｜med_signed_med｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | 0.0122 ± 0.0002 〔D/bias.csv｜exp_abs_med｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | 0.0057 ± 0.0002 〔D/bias.csv｜med_abs_med｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | 0.061 ± 0.003 〔D/bias.csv｜front_mass_002｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | 0.026 ± 0.001 〔D/bias.csv｜front_mass_005｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | 0.00629 〔D/bias.csv｜mean_delta｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 | -0.97 ± 0.10 〔D/bias.csv｜ratio_exp｜model=hash_T19, train_samples=256, eval_samples=2048, 3 seeds〕 |
| freq_8x256 | 128 | 128 | 31.09 ± 0.12 〔D/bias.csv｜psnr_db｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | +0.0073 ± 0.0005 〔D/bias.csv｜exp_signed_med｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | +0.0076 ± 0.0006 〔D/bias.csv｜expn_signed_med｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | +0.0045 ± 0.0006 〔D/bias.csv｜med_signed_med｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | 0.0083 ± 0.0005 〔D/bias.csv｜exp_abs_med｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | 0.0054 ± 0.0004 〔D/bias.csv｜med_abs_med｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | 0.020 ± 0.003 〔D/bias.csv｜front_mass_002｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | 0.008 ± 0.002 〔D/bias.csv｜front_mass_005｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | 0.01257 〔D/bias.csv｜mean_delta｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 | +0.58 ± 0.04 〔D/bias.csv｜ratio_exp｜model=freq_8x256, train_samples=128, eval_samples=128, 3 seeds〕 |
| freq_8x256 | 128 | 512 | — 〔D/bias.csv｜psnr_db｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | -0.0003 ± 0.0004 〔D/bias.csv｜exp_signed_med｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | -0.0000 ± 0.0005 〔D/bias.csv｜expn_signed_med｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | +0.0010 ± 0.0003 〔D/bias.csv｜med_signed_med｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | 0.0054 ± 0.0003 〔D/bias.csv｜exp_abs_med｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | 0.0041 ± 0.0002 〔D/bias.csv｜med_abs_med｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | 0.032 ± 0.005 〔D/bias.csv｜front_mass_002｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | 0.009 ± 0.002 〔D/bias.csv｜front_mass_005｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | 0.01257 〔D/bias.csv｜mean_delta｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 | -0.02 ± 0.03 〔D/bias.csv｜ratio_exp｜model=freq_8x256, train_samples=128, eval_samples=512, 3 seeds〕 |
| freq_8x256 | 128 | 2048 | — 〔D/bias.csv｜psnr_db｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | -0.0019 ± 0.0004 〔D/bias.csv｜exp_signed_med｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | -0.0016 ± 0.0004 〔D/bias.csv｜expn_signed_med｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | 1.0000 ± 0.0000 〔D/bias.csv｜acc_med｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | -0.0003 ± 0.0003 〔D/bias.csv｜med_signed_med｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.0060 ± 0.0003 〔D/bias.csv｜exp_abs_med｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.0046 ± 0.0004 〔D/bias.csv｜med_abs_med｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.037 ± 0.005 〔D/bias.csv｜front_mass_002｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.009 ± 0.002 〔D/bias.csv｜front_mass_005｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | 0.01257 〔D/bias.csv｜mean_delta｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 | -0.15 ± 0.03 〔D/bias.csv｜ratio_exp｜model=freq_8x256, train_samples=128, eval_samples=2048, 3 seeds〕 |

## 實驗 E：3D 的碰撞與梯度歸屬

- 訓練前（hash_T19 seed 0 初始化）：[-1,1]³ 均勻 10⁵ 點的 σ 最小 0.9999、最大 1.0001、平均 1.0000 〔E/meta.json｜sigma_init_min, sigma_init_max, sigma_init_mean〕；測試視角有表面像素上 Σw 的中位數 0.8805 〔E/meta.json｜acc_init_med〕；density activation：trunc_exp 〔E/meta.json｜density_activation〕

**E1，T = 2^19**（前 7 層 1:1 索引）〔E/vertex_classes.csv｜is_dense｜log2T=19〕

| 層 | N_l | surface | empty | inside | surface 占比 | 碰撞率 | surface 列的其他格點數 | 其中 empty | 其中 inside | 其中 surface |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 80 | 29,132 | 486,648 | 15,661 | 5.48% | 62.4% | 1.03 | 91.5% | 3.0% | 5.5% |
| 8 | 101 | 46,582 | 975,047 | 39,579 | 4.39% | 87.1% | 1.91 | 91.1% | 4.5% | 4.4% |
| 9 | 128 | 74,848 | 1,990,422 | 81,419 | 3.49% | 98.9% | 3.95 | 93.3% | 3.9% | 2.8% |
| 10 | 161 | 118,442 | 3,953,158 | 179,928 | 2.79% | 100.0% | 7.79 | 92.8% | 4.2% | 2.9% |
| 11 | 203 | 189,006 | 7,916,818 | 383,840 | 2.23% | 100.0% | 15.86 | 93.2% | 4.3% | 2.5% |
| 12 | 256 | 301,175 | 15,878,074 | 795,344 | 1.77% | 100.0% | 31.70 | 93.3% | 4.6% | 2.0% |
| 13 | 322 | 476,948 | 31,549,907 | 1,671,412 | 1.42% | 100.0% | 63.69 | 93.6% | 4.7% | 1.7% |
| 14 | 406 | 758,672 | 63,214,886 | 3,445,585 | 1.13% | 100.0% | 127.93 | 93.7% | 5.0% | 1.3% |
| 15 | 512 | 1,207,456 | 126,670,577 | 7,127,664 | 0.89% | 100.0% | 256.91 | 93.7% | 5.2% | 1.1% |

來源：〔E/vertex_classes.csv｜n_surface, n_empty, n_inside, collision_rate, mean_others_per_surface_slot, frac_others_*｜log2T=19〕

**E1，T = 2^15**（前 3 層 1:1 索引）〔E/vertex_classes.csv｜is_dense｜log2T=15〕

| 層 | N_l | surface | empty | inside | surface 占比 | 碰撞率 | surface 列的其他格點數 | 其中 empty | 其中 inside | 其中 surface |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 32 | 4,009 | 31,296 | 632 | 11.16% | 75.0% | 1.35 | 90.3% | 1.9% | 7.7% |
| 4 | 40 | 6,186 | 61,223 | 1,512 | 8.98% | 90.4% | 2.83 | 91.4% | 1.7% | 6.9% |
| 5 | 50 | 11,386 | 118,270 | 2,995 | 8.58% | 97.6% | 5.11 | 90.4% | 2.0% | 7.6% |
| 6 | 64 | 18,565 | 248,708 | 7,352 | 6.76% | 99.6% | 10.27 | 91.7% | 2.7% | 5.6% |
| 7 | 80 | 29,132 | 486,648 | 15,661 | 5.48% | 100.0% | 18.53 | 91.5% | 3.1% | 5.5% |
| 8 | 101 | 46,582 | 975,047 | 39,579 | 4.39% | 100.0% | 34.77 | 92.0% | 4.0% | 4.0% |
| 9 | 128 | 74,848 | 1,990,422 | 81,419 | 3.49% | 100.0% | 68.41 | 93.0% | 3.9% | 3.1% |
| 10 | 161 | 118,442 | 3,953,158 | 179,928 | 2.79% | 100.0% | 132.27 | 93.1% | 4.3% | 2.6% |
| 11 | 203 | 189,006 | 7,916,818 | 383,840 | 2.23% | 100.0% | 260.53 | 93.3% | 4.6% | 2.1% |
| 12 | 256 | 301,175 | 15,878,074 | 795,344 | 1.77% | 100.0% | 517.42 | 93.6% | 4.7% | 1.7% |
| 13 | 322 | 476,948 | 31,549,907 | 1,671,412 | 1.42% | 100.0% | 1027.68 | 93.7% | 5.0% | 1.4% |
| 14 | 406 | 758,672 | 63,214,886 | 3,445,585 | 1.13% | 100.0% | 2056.69 | 93.8% | 5.1% | 1.1% |
| 15 | 512 | 1,207,456 | 126,670,577 | 7,127,664 | 0.89% | 100.0% | 4119.29 | 93.8% | 5.3% | 0.9% |

來源：〔E/vertex_classes.csv｜n_surface, n_empty, n_inside, collision_rate, mean_others_per_surface_slot, frac_others_*｜log2T=15〕

**E2，T = 2^19**：個數占比／取樣次數占比／梯度量級占比（三 seed 平均）

| step | 層 | surface | empty | inside | empty 的 grad_frac / vertex_frac |
|---|---|---|---|---|---|
| 100 | all（所有 hash 層合併） | 1.19%／1.8%／33.5% | 93.72%／95.3%／52.6% | 5.10%／2.9%／13.9% | 0.561 |
| 100 | 15（最細） | 0.89%／0.6%／9.2% | 93.83%／95.9%／69.9% | 5.28%／3.5%／20.9% | 0.745 |
| 1000 | all（所有 hash 層合併） | 1.19%／1.8%／70.5% | 93.72%／95.3%／20.6% | 5.10%／2.9%／8.9% | 0.220 |
| 1000 | 15（最細） | 0.89%／0.6%／33.3% | 93.83%／95.9%／46.8% | 5.28%／3.5%／19.9% | 0.499 |
| 5000 | all（所有 hash 層合併） | 1.19%／1.8%／70.3% | 93.72%／95.3%／22.4% | 5.10%／2.9%／7.3% | 0.239 |
| 5000 | 15（最細） | 0.89%／0.6%／35.3% | 93.83%／95.9%／48.7% | 5.28%／3.5%／16.1% | 0.519 |

來源：〔E/grad_share.csv｜vertex_frac, visit_frac, grad_frac｜log2T=19, level=all or finest, mean over seeds〕（level=all：各層原始量先加總再算占比）

**E2，T = 2^15**：個數占比／取樣次數占比／梯度量級占比（三 seed 平均）

| step | 層 | surface | empty | inside | empty 的 grad_frac / vertex_frac |
|---|---|---|---|---|---|
| 100 | all（所有 hash 層合併） | 1.20%／3.3%／47.7% | 93.71%／94.2%／38.2% | 5.09%／2.5%／14.1% | 0.407 |
| 100 | 15（最細） | 0.89%／0.6%／10.5% | 93.83%／95.9%／58.5% | 5.28%／3.5%／31.0% | 0.623 |
| 1000 | all（所有 hash 層合併） | 1.20%／3.3%／81.2% | 93.71%／94.2%／13.1% | 5.09%／2.5%／5.6% | 0.140 |
| 1000 | 15（最細） | 0.89%／0.6%／35.3% | 93.83%／95.9%／42.1% | 5.28%／3.5%／22.6% | 0.449 |
| 5000 | all（所有 hash 層合併） | 1.20%／3.3%／83.9% | 93.71%／94.2%／11.2% | 5.09%／2.5%／4.8% | 0.120 |
| 5000 | 15（最細） | 0.89%／0.6%／47.7% | 93.83%／95.9%／36.4% | 5.28%／3.5%／15.9% | 0.388 |

來源：〔E/grad_share.csv｜vertex_frac, visit_frac, grad_frac｜log2T=15, level=all or finest, mean over seeds〕（level=all：各層原始量先加總再算占比）

**E3，T = 2^15 同列對決**：surface 格點的梯度占比（每列一個值，三 seed 合併）

| step | 層 | 列數 | Q1 | 中位數 | Q3 |
|---|---|---|---|---|---|
| 100 | 13 | 6000 | 0.063 | 0.121 | 0.208 |
| 100 | 14 | 6000 | 0.052 | 0.100 | 0.175 |
| 100 | 15 | 6000 | 0.034 | 0.071 | 0.132 |
| 1000 | 13 | 6000 | 0.128 | 0.323 | 0.598 |
| 1000 | 14 | 6000 | 0.082 | 0.239 | 0.504 |
| 1000 | 15 | 6000 | 0.064 | 0.182 | 0.400 |
| 5000 | 13 | 6000 | 0.138 | 0.384 | 0.707 |
| 5000 | 14 | 6000 | 0.081 | 0.274 | 0.601 |
| 5000 | 15 | 6000 | 0.054 | 0.194 | 0.535 |

來源：〔E/slot_duel.csv｜surface_grad_frac｜per step and level, 3 seeds pooled, empty values (no gradient) left out〕
- **門檻判定（SPEC E3）**：最細層 15、step 5000、三 seed 合併 Q1 = 0.054、中位數 = 0.194、Q3 = 0.535 〔E/slot_duel.csv｜surface_grad_frac｜step=5000, level=15, 3 seeds pooled〕 → Q1–Q3 跨過 0.5：不用 E3 的畫面，只報 E1、E2

## 實驗 F：拿掉方向輸入（10 000 步；平均 ± 樣本標準差）

| variant | 整張 | 球 | 其餘 |
|---|---|---|---|
| no_dir | 34.45 ± 0.13 〔F/viewdep.csv｜psnr_db｜variant=no_dir, region=all〕 | 32.49 ± 1.08 〔F/viewdep.csv｜psnr_db｜variant=no_dir, region=sphere〕 | 34.66 ± 0.06 〔F/viewdep.csv｜psnr_db｜variant=no_dir, region=rest〕 |
| with_dir | 35.05 ± 0.10 〔F/viewdep.csv｜psnr_db｜variant=with_dir, region=all〕 | 33.05 ± 0.51 〔F/viewdep.csv｜psnr_db｜variant=with_dir, region=sphere〕 | 35.25 ± 0.12 〔F/viewdep.csv｜psnr_db｜variant=with_dir, region=rest〕 |

- **門檻判定（SPEC F）**：球區域 PSNR 差（有方向 − 無方向）= 0.57 dB；兩組樣本標準差 0.51／1.08 dB，較大者的 2 倍 = 2.15 dB 〔F/viewdep.csv｜psnr_db｜region=sphere, variant=with_dir vs no_dir, 3 seeds〕 → 差值未超過門檻：不放畫面，旁白只照實報差值

## hero（800×800，seed 0）

- 設定：8192 光線 × 128 樣本、20000 步、N_max 1024 〔hero/meta.json｜settings〕；訓練 1071 s、每步 53.6 ms 〔hero/meta.json｜train_wall_s, ms_per_step〕
- 測試 PSNR 34.70 dB（25 張、128 樣本）〔hero/meta.json｜final_test.psnr_db〕；512 樣本（像素子集）med 帶號中位數 +0.0021、exp 帶號中位數 -0.0126 〔hero/meta.json｜final_test_s512.med_signed_med, exp_signed_med〕；med |誤差| 中位數 0.0077、exp 帶號中位數 -0.0053、med 帶號中位數 +0.0063 〔hero/meta.json｜final_test.med_abs_med, exp_signed_med, med_signed_med〕
- turntable 150 格平均 PSNR 33.91 dB（31.41–36.29）〔hero/meta.json｜turntable.psnr_mean, psnr_min, psnr_max〕；相機離最近的訓練／測試相機 0.75° 〔hero/meta.json｜turntable.min_angle_to_train_or_test_camera_deg〕

## 重現性（repro_check.py）

- hash_T19, seed 0, first 2000 steps, 4096 rays x 128 samples, bf16, evaluation every 500 steps：與 A 的原紀錄逐評估點比較，PSNR 最大差 0.081 dB、平均差 0.050 dB 〔repro_check.json｜max_abs_psnr_diff_db, mean_abs_psnr_diff_db〕；med 帶號中位數最大差 0.0003 〔repro_check.json｜max_abs_med_signed_diff〕

## 判定（SPEC「事前定下的判定門檻」，機械判定）

1. **E3 上不上畫面**：層 15、step 5000、6000 列（三 seed 合併）Q1 = 0.054、中位數 = 0.194、Q3 = 0.535 〔E/slot_duel.csv｜surface_grad_frac｜step=5000, level=15〕 → **不用 E3 畫面**（Q1–Q3 跨過 0.5），只報 E1、E2
2. **F 上不上畫面**：球區域 PSNR 差 0.566 dB（with_dir 33.053 − no_dir 32.487），樣本標準差 0.507／1.077，門檻 2 × 1.077 = 2.154 dB 〔F/viewdep.csv｜psnr_db｜region=sphere〕 → **不放畫面**，旁白只照實報差值
3. **E2 合併算法**：`level=all` 列＝各 hash 層的格點數／取樣次數／梯度量級先加總再算占比。主圖（T = 2^19、step 5000，三 seed 平均）〔E/grad_share.csv｜vertex_frac, visit_frac, grad_frac｜log2T=19, step=5000, level=all〕：surface 個數 1.19%、取樣 1.8%、梯度 70.3%；empty 個數 93.72%、取樣 95.3%、梯度 22.4%；inside 個數 5.10%、取樣 2.9%、梯度 7.3%
4. **E2 步數對比（T = 2^19，主）**：empty 的 grad_frac / vertex_frac 在 step 100 = 0.561、step 5000 = 0.239 〔E/grad_share.csv｜grad_frac / vertex_frac｜log2T=19, level=all, class=empty, mean over seeds〕 → **分落 0.5 兩側：「早期 vs 後期」畫成主圖**
4. **E2 步數對比（T = 2^15，補充）**：empty 的 grad_frac / vertex_frac 在 step 100 = 0.407、step 5000 = 0.120 〔E/grad_share.csv｜grad_frac / vertex_frac｜log2T=15, level=all, class=empty, mean over seeds〕 → **沒有分落 0.5 兩側：只用一句旁白帶過**
5a. **B 第 5 段對照的 n**：n = 3 的訓練影像 PSNR 44.67 不低於 n = 100 的 33.96 − 3 〔B/summary.csv｜train_psnr_mean｜n_views=3, 100〕 → **n = 3**
5b. **B 能不能用「breaks」**：最終測試 PSNR n = 3 10.39、n = 5 10.93、n = 100 34.58 dB 〔B/summary.csv｜final_psnr_mean｜n_views=3, 5, 100〕；差 24.19／23.65 dB → **兩者都低 10 dB 以上：可以用**
5c. **B 中間張數固定 n = 12**：最終測試 PSNR 19.49 ± 0.37 dB、訓練影像 PSNR 37.41 dB 〔B/summary.csv｜final_psnr_mean, final_psnr_std, train_psnr_mean｜n_views=12〕
6. **D（hash_T19、訓練 S = 128、評估 2048 樣本，3 seeds）**：δ̄ = 0.01257，「偏」＝|平均| > 2×標準差 且 > 0.1 δ̄ = 0.00126 〔D/bias.csv｜exp_signed_med, expn_signed_med, med_signed_med, acc_med, mean_delta｜model=hash_T19, train_samples=128, eval_samples=2048〕
   - exp_signed_med：平均 -0.01408、樣本標準差 0.00169 → 偏；三 seed 方向一致
   - expn_signed_med：平均 -0.01364、樣本標準差 0.00165 → 偏；三 seed 方向一致
   - med_signed_med：平均 +0.00034、樣本標準差 0.00025 → 不偏；三 seed 方向一致
   - acc_med：三 seed 平均 1.0000（最小 1.0000）→ ≥ 0.99（Σw 接近 1）
   - **分支判定 → (a) 表面前方的權重尾巴**
   - **和取樣間距有關？** |expn_signed_med|（三 seed 平均，評估 2048）S = 64：0.02408、128：0.01364、256：0.00572 〔D/bias.csv｜expn_signed_med｜model=hash_T19, eval_samples=2048, train_samples=64/128/256〕 → **隨 S 增加單調變小：可以說和取樣間距有關**
7. **E2 措辭**（T = 2^19、step 5000、level=all、三 seed 平均；r < 0.5「遠低於」、0.5–2「差不多」、> 2「遠高於」）〔E/grad_share.csv｜grad_frac, vertex_frac, visit_frac｜log2T=19, step=5000, level=all, mean over seeds〕：
   - surface：grad_frac / vertex_frac = 59.156 → 梯度占比**遠高於**個數占比；grad_frac / visit_frac = 38.139 → **遠高於**取樣次數占比
   - empty：grad_frac / vertex_frac = 0.239 → 梯度占比**遠低於**個數占比；grad_frac / visit_frac = 0.235 → **遠低於**取樣次數占比
   - inside：grad_frac / vertex_frac = 1.438 → 梯度占比**差不多**個數占比；grad_frac / visit_frac = 2.552 → **遠高於**取樣次數占比（兩個比值的結論不同：兩個都講）
   - 實驗 E 結論（SPEC：empty 的 grad_frac/vertex_frac 與 grad_frac/visit_frac 都 < 0.5 才成立）→ **論文的說法在這個場景、step 5000 成立**（empty 的兩個比值都 < 0.5；早期是否成立看下一行的 step 100 類別代碼，SPEC 要求分階段講）
   - 類別代碼（r_v、r_s 各一個字母：L < 0.5、M 0.5–2、H > 2；T = 2^19、level=all、三 seed 平均）：empty 在 step 100 = **MM**、step 5000 = **LL**；全部類別：step 100 surface HH、empty MM、inside HH；step 1000 surface HH、empty LL、inside MH；step 5000 surface HH、empty LL、inside MH 〔E/grad_share.csv｜grad_frac, vertex_frac, visit_frac｜log2T=19, level=all, mean over seeds〕
   - **分階段**：step 100 的 empty 是 MM（兩個比值沒有都 < 0.5）→ 論文的說法**早期不成立、後期（step 5000）成立**，旁白與畫面要照實分階段講（SPEC 實驗 E）
8. **E1 跨層合計（T = 2^19，level=all＝9 個 hash 層以 n_surface 加權）**：surface 格點同列的其他格點中 empty 93.5%、inside 4.9%、surface 1.6% 〔E/vertex_classes.csv｜frac_others_*, n_surface｜log2T=19, is_dense=0, n_surface-weighted mean〕
8. **E1 跨層合計（T = 2^15，level=all＝13 個 hash 層以 n_surface 加權）**：surface 格點同列的其他格點中 empty 93.6%、inside 5.0%、surface 1.4% 〔E/vertex_classes.csv｜frac_others_*, n_surface｜log2T=15, is_dense=0, n_surface-weighted mean〕
9. **B 措辭**（先升後降：best_step_mean ≤ 2500 且 best − final > 3 dB，兩者都在曲線子集上；與 n = 100 差 > 10 dB「大幅低於」、3–10「明顯低於」、< 3「接近」）〔B/summary.csv｜best_step_mean, best_psnr_mean, final_psnr_sub_mean, final_psnr_mean｜per n_views〕：
   - n = 3：best_step_mean 500、best − final 3.59 dB → **測試分數先升後降**；與 n = 100 差 24.19 dB → **大幅低於**
   - n = 5：best_step_mean 500、best − final 6.04 dB → **測試分數先升後降**；與 n = 100 差 23.65 dB → **大幅低於**
   - n = 8：best_step_mean 667、best − final 6.73 dB → **測試分數先升後降**；與 n = 100 差 20.33 dB → **大幅低於**
   - n = 12：best_step_mean 1333、best − final 5.69 dB → **測試分數先升後降**；與 n = 100 差 15.09 dB → **大幅低於**
   - n = 16：best_step_mean 1500、best − final 3.94 dB → **測試分數先升後降**；與 n = 100 差 9.87 dB → **明顯低於**
   - n = 25：best_step_mean 3167、best − final 0.21 dB → 不說先升後降；與 n = 100 差 3.62 dB → **明顯低於**
   - n = 50：best_step_mean 4500、best − final 0.10 dB → 不說先升後降；與 n = 100 差 0.55 dB → **接近**
   - n = 100：best_step_mean 4667、best − final 0.04 dB → 不說先升後降；與 n = 100 差 0.00 dB → **（基準）**
   - 第二句用的 n（符合「先升後降」的最小 n）：**3**（符合的 n：[3, 5, 8, 12, 16]）
10. **C 措辭**（只報數值與「第一次進入最終值 ±10% 以內的評估步數」）：
   - 切面 iou：0 步 0.000、10 步 0.000、30 步 0.000、100 步 0.031、300 步 0.251、1000 步 0.289、3000 步 0.388、10000 步 0.459；最終 0.459，第一次進入 ±10%：第 10000 步 〔C/slice_metrics.csv｜iou〕
   - 切面 floater_frac：0 步 0.000、10 步 0.000、30 步 0.000、100 步 0.000、300 步 0.000、1000 步 0.000、3000 步 0.000、10000 步 0.000；最終 0.000，第一次進入 ±10%：第 0 步 〔C/slice_metrics.csv｜floater_frac〕
   - hash_T19 psnr_db（seed 平均）：最終 35.0495，第一次進入 ±10%：第 1000 步 〔A/curves.csv｜psnr_db｜method=hash_T19, mean over seeds〕
   - hash_T19 med_abs_med（seed 平均）：最終 0.0080，第一次進入 ±10%：第 2500 步 〔A/curves.csv｜med_abs_med｜method=hash_T19, mean over seeds〕
   - hash_T19 exp_abs_med（seed 平均）：最終 0.0152，第一次進入 ±10%：第 1000 步 〔A/curves.csv｜exp_abs_med｜method=hash_T19, mean over seeds〕
   - C3 光線 box：GT 深度 3.0592、T = 0.5 位置 3.0566、w 最大位置 3.0562、exp 3.0370 〔C/ray_box.csv｜gt_depth; T=0.5 crossing; argmax w of t; sum w (t + delta/2)〕
   - C3 光線 sphere_edge：GT 深度 3.0801、T = 0.5 位置 3.0987、w 最大位置 3.0957、exp 3.2098 〔C/ray_sphere_edge.csv｜gt_depth; T=0.5 crossing; argmax w of t; sum w (t + delta/2)〕
   - C3 光線 pillar_thin：GT 深度 2.6352、T = 0.5 位置 2.6400、w 最大位置 2.6399、exp 2.6350 〔C/ray_pillar_thin.csv｜gt_depth; T=0.5 crossing; argmax w of t; sum w (t + delta/2)〕
15. **講稿階段補定（第 15 條）**
   - (a) **uniform fog**（sigma_init_max / sigma_init_min ≤ 1.1）：1.00006 / 0.99989 = 1.0002 〔E/meta.json｜sigma_init_max / sigma_init_min〕 → **成立：可以說訓練前是均勻的霧**
   - (b) D 的 (b) 分支另要求 med 與 expn 的帶號平均同號，方向相反歸 (c)：已套用在第 6 條的分支判定
   - (c) **r_v = grad_frac / vertex_frac、r_s = grad_frac / visit_frac**（T = 2^19、level=all、三 seed 平均 〔E/grad_share.csv｜grad_frac, vertex_frac, visit_frac｜log2T=19, level=all, step=100/1000/5000, mean over seeds〕；empty 為判定用，surface、inside 備查）：

| step | empty r_v | empty r_s | surface r_v | surface r_s | inside r_v | inside r_s | seeds |
|---|---|---|---|---|---|---|---|
| 100 | 0.561 | 0.552 | 28.227 | 18.167 | 2.727 | 4.817 | 3 |
| 1000 | 0.220 | 0.216 | 59.335 | 38.233 | 1.753 | 3.115 | 3 |
| 5000 | 0.239 | 0.235 | 59.156 | 38.139 | 1.438 | 2.552 | 3 |

