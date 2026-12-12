# s4/ep03 實驗摘要（summarize.py 自動產生）

產生時間：2026-12-11 18:16:17；complete = True。判定規則見 SPEC.md 第 8 節（2026-12-03 事前登記）。
每個數字後的〔檔案｜欄位｜篩選〕是來源；平均 ± 樣本標準差（n−1）。

**本檔含 SPEC 第 11 節（2026-12-11）修正：B(iii)(iii′) 與 C 以 annealing 前 2500 步走完的設定重跑，`judgement.json` 的 B、C 是修正後的值，原事前登記設定的結果在 `B_orig`、`C_orig`（兩組都列在下面）。**

## A 參數化（contraction vs 有界盒）

| 變體 | psnr_all | psnr_fg | psnr_bg | fg_depth_rel_med | floater_front_mean | ms/step |
|---|---|---|---|---|---|---|
| (a) 小盒 ±1.5 | 18.10 ± 0.21 〔A/final.csv｜psnr_all｜variant=a〕 | 19.21 ± 0.24 | 18.12 ± 0.20 | 0.0132 ± 0.0000 | 0.5283 ± 0.0083 | 14.8 ± 0.2 |
| (b) 大盒 ±64 | 17.57 ± 0.11 〔A/final.csv｜psnr_all｜variant=b〕 | 14.76 ± 0.01 | 17.93 ± 0.14 | 0.6454 ± 0.0475 | 0.3637 ± 0.0353 | 14.6 ± 0.1 |
| (c) contraction + disparity | 23.16 ± 0.14 〔A/final.csv｜psnr_all｜variant=c〕 | 19.44 ± 0.15 | 23.97 ± 0.19 | 0.0166 ± 0.0001 | 0.3244 ± 0.0063 | 13.7 ± 0.0 |

- `A.verdict` = **helps**（bg_gain 平均 5.835 dB、最差 seed 5.487 dB；fg_delta 平均 0.230、最差 0.097）〔A/final.csv｜psnr_bg, psnr_fg｜c 對 max(a,b)，逐 seed〕
- `A.fg_depth_ok` = False（比值 1.2590116469581767）；`A.capacity_reading` = doubled（cells_finest_near_ratio = 342.1102206736353）〔A/capacity.csv｜cells_finest｜region=near〕

| 區域 | 變體 | weight_share | cells_finest | cells_per_unit_vol |
|---|---|---|---|---|
| near | a | 0.701 ± 0.014 | 10009627 ± 1724405 | 8513448 ± 1466651 |
| near | b | 0.372 ± 0.029 | 2870 ± 78 | 94044160 ± 2539679 |
| near | c | 0.420 ± 0.002 | 981856 ± 74293 | 2026308 ± 153322 |
| mid | a | 0.299 ± 0.014 | 5559713 ± 477367 | 1262069 ± 108364 |
| mid | b | 0.312 ± 0.009 | 871403 ± 28353 | 57237072 ± 1862325 |
| mid | c | 0.466 ± 0.026 | 4187436 ± 125294 | 1954287 ± 58475 |
| far | a | 0.000 ± 0.000 | 0 ± 0 | nan ± nan |
| far | b | 0.316 ± 0.021 | 13696629 ± 827843 | 2828571 ± 170963 |
| far | c | 0.114 ± 0.028 | 438109 ± 106656 | 1048740 ± 255312 |

## B online distillation — 修正後（SPEC 第 11 節：annealing 前 2 500 步走完）

| 變體 | psnr_all（24 張） | ms/step | peak MiB | 每光線 (cheap, big) |
|---|---|---|---|---|
| (i) 單階段 | 23.16 ± 0.14 〔B_amend/final.csv｜psnr_all｜variant=i〕 | 13.7 ± 0.0 | 1489 ± 26 | (0, 64) |
| (ii) coarse+fine | 24.75 ± 2.78 〔B_amend/final.csv｜psnr_all｜variant=ii〕 | 27.4 ± 0.2 | 2360 ± 2 | (0, 128) |
| (iii) proposal 16 | 28.69 ± 0.10 〔B_amend/final.csv｜psnr_all｜variant=iii〕 | 11.1 ± 0.1 | 918 ± 1 | (64, 16) |
| (iii′) proposal 32 | 31.15 ± 0.19 〔B_amend/final.csv｜psnr_all｜variant=iii_prime〕 | 13.4 ± 0.0 | 1167 ± 0 | (64, 32) |

- 規則 0：{'a_baseline_not_trained': True, 'b_reached_at_first_eval': {'iii': True, 'iii_prime': True}}
- `B.speed_verdict` = **None**（reason baseline_not_trained）；speedup per seed [None, None, None]；mean None、min None；未達標 seed 數 0〔B_amend/speedup.csv｜speedup｜variant=iii〕
- `B.speed_verdict_prime` = **None**（reason baseline_not_trained）；mean None
- `B.quality` = **iii_better**（final_gap_db 3.943；per seed ['7.092', '3.293', '1.446']）〔B_amend/final.csv｜psnr_all｜iii − ii〕
- `B.equal_time_diff_db` = 3.847（外插的 seed 數 3）〔B_amend/speedup.csv｜equal_time_diff_db｜variant=iii〕
- `B.viol_mass_1_final` = 0.07505300641059875、`B.viol_mass_1_early` = 0.06359948093692462；`B.bound_ok` = False、`B.bound_ok_early` = False〔B_amend/violation.csv｜viol_mass｜variant=iii, stage_k=1〕
- `B.vs_single_pass_db`（iii − i）= 5.529；ms/step = {'i': 13.681083257930974, 'ii': 27.397300000302494, 'iii': 11.066149997835359, 'iii_prime': 13.413199999680122}

### 事後補加（不是判定；比較對象是單階段 (i)，不是 (ii)）

SPEC 11.5：沒有門檻、不產生 verdict；引用時必標「事後補加／post-hoc」，不得當作 `B.speed_verdict` 的替代。

`posthoc.B_vs_single`：目標 ＝ (i) 最終步在 12 張曲線視角的 psnr_all；t_reach ＝ 該變體曲線第一個 ≥ 目標的評估點的 train_wall_s；ratio ＝ (i) 最終步 train_wall_s ÷ t_reach。落在第一個評估點的 seed，ratio 只是下界（at least）。

- (iii)：ratio per seed [22.680524169559973, 24.02861201628324, 23.604438103855564]；mean 23.43785809656626；未達到的 seed 數 0；落在第一個評估點的 seed 數 3（[True, True, True]）；t_reach per seed [6.123163802316412, 5.77986730216071, 5.890388400759548]〔B_amend/curves.csv〕
- (iii′)：ratio per seed [19.51820308132674, 19.59200088360909, 19.46776189602872]；mean 19.525988620321517；未達到的 seed 數 0；落在第一個評估點的 seed 數 3（[True, True, True]）；t_reach per seed [7.115233099786565, 7.088718999875709, 7.14202840346843]〔B_amend/curves.csv〕
- `posthoc.B_ii_gain_per_seed`（(ii) 最終步 − 第一個評估點，12 張視角，dB；規則 0a 的依據）：[-0.9444726699970829, 0.4654564480732084, 1.6817471756043432]〔B_amend/curves.csv｜psnr_all｜variant=ii〕

## B online distillation — 修正前（原事前登記設定）

| 變體 | psnr_all（24 張） | ms/step | peak MiB | 每光線 (cheap, big) |
|---|---|---|---|---|
| (i) 單階段 | 23.16 ± 0.14 〔B/final.csv｜psnr_all｜variant=i〕 | 13.7 ± 0.0 | 1489 ± 26 | (0, 64) |
| (ii) coarse+fine | 24.75 ± 2.78 〔B/final.csv｜psnr_all｜variant=ii〕 | 27.4 ± 0.2 | 2360 ± 2 | (0, 128) |
| (iii) proposal 16 | 13.81 ± 1.11 〔B/final.csv｜psnr_all｜variant=iii〕 | 10.9 ± 0.2 | 917 ± 1 | (64, 16) |
| (iii′) proposal 32 | 31.08 ± 0.05 〔B/final.csv｜psnr_all｜variant=iii_prime〕 | 13.4 ± 0.0 | 1168 ± 0 | (64, 32) |

- 規則 0：{'a_baseline_not_trained': True, 'b_reached_at_first_eval': {'iii': False, 'iii_prime': True}}
- `B.speed_verdict` = **None**（reason baseline_not_trained）；speedup per seed [None, None, None]；mean None、min None；未達標 seed 數 3〔B/speedup.csv｜speedup｜variant=iii〕
- `B.speed_verdict_prime` = **None**（reason baseline_not_trained）；mean None
- `B.quality` = **iii_worse**（final_gap_db -10.939；per seed ['-8.468', '-12.288', '-12.062']）〔B/final.csv｜psnr_all｜iii − ii〕
- `B.equal_time_diff_db` = -10.672（外插的 seed 數 3）〔B/speedup.csv｜equal_time_diff_db｜variant=iii〕
- `B.viol_mass_1_final` = 0.19866555432478586、`B.viol_mass_1_early` = 0.20963173111279806；`B.bound_ok` = False、`B.bound_ok_early` = False〔B/violation.csv｜viol_mass｜variant=iii, stage_k=1〕
- `B.vs_single_pass_db`（iii − i）= -9.353；ms/step = {'i': 13.681083257930974, 'ii': 27.397300000302494, 'iii': 10.938883293420076, 'iii_prime': 13.388183278342089}

## C distortion loss — 修正後（SPEC 第 11 節：annealing 前 2 500 步走完）

| N | λ | psnr_all | floater_front_mean | dist15_mean | s_std_mean | fg_depth_rel_med |
|---|---|---|---|---|---|---|
| 10 | 0 | 13.46 ± 0.08 | 0.9998 ± 0.0001 〔C_amend/final.csv｜floater_front_mean｜n_views=10, lam=0〕 | 0.0826 ± 0.0210 | 0.0769 ± 0.0185 | 0.7248 ± 0.0046 |
| 10 | 0.01 | 12.97 ± 0.30 | 0.9999 ± 0.0002 〔C_amend/final.csv｜floater_front_mean｜n_views=10, lam=0.01〕 | 0.0301 ± 0.0110 | 0.0303 ± 0.0113 | 0.7411 ± 0.0072 |
| 10 | 0.1 | 12.60 ± 0.07 | 0.2761 ± 0.0461 〔C_amend/final.csv｜floater_front_mean｜n_views=10, lam=0.1〕 | 0.0027 ± 0.0002 | 0.0024 ± 0.0004 | 2.8868 ± 0.5694 |
| 120 | 0 | 28.69 ± 0.10 | 0.1073 ± 0.0037 〔C_amend/final.csv｜floater_front_mean｜n_views=120, lam=0〕 | 0.0034 ± 0.0002 | 0.0080 ± 0.0012 | 0.0026 ± 0.0003 |
| 120 | 0.01 | 29.03 ± 0.27 | 0.0973 ± 0.0059 〔C_amend/final.csv｜floater_front_mean｜n_views=120, lam=0.01〕 | 0.0022 ± 0.0001 | 0.0027 ± 0.0005 | 0.0026 ± 0.0002 |
| 120 | 0.1 | 21.64 ± 6.13 | 0.4489 ± 0.3333 〔C_amend/final.csv｜floater_front_mean｜n_views=120, lam=0.1〕 | 0.0107 ± 0.0098 | 0.0139 ± 0.0132 | 0.2493 ± 0.4239 |

- N=10：`verdict` = **no_effect**（F0 0.9998、F1 0.9999、F2 0.2761；rel1 平均 0.000，≤−30% 的 seed 0；dpsnr1 -0.495 dB）；`lam01_verdict` = costs_quality；monotone = False；compact = True（dist15_ratio 0.3650221375174983）；fg_depth_worse = False
- N=120：`verdict` = **no_effect**（F0 0.1073、F1 0.0973、F2 0.4489；rel1 平均 -0.094，≤−30% 的 seed 0；dpsnr1 0.338 dB）；`lam01_verdict` = no_effect；monotone = False；compact = True（dist15_ratio 0.6440708314723319）；fg_depth_worse = False
- `C.primary` = no_effect；`C.secondary` = no_effect

## C distortion loss — 修正前（原事前登記設定）

| N | λ | psnr_all | floater_front_mean | dist15_mean | s_std_mean | fg_depth_rel_med |
|---|---|---|---|---|---|---|
| 10 | 0 | 13.40 ± 0.10 | 0.9999 ± 0.0001 〔C/final.csv｜floater_front_mean｜n_views=10, lam=0〕 | 0.0801 ± 0.0065 | 0.0745 ± 0.0051 | 0.7300 ± 0.0017 |
| 10 | 0.01 | 13.18 ± 0.26 | 0.9998 ± 0.0003 〔C/final.csv｜floater_front_mean｜n_views=10, lam=0.01〕 | 0.0310 ± 0.0087 | 0.0307 ± 0.0084 | 0.7405 ± 0.0051 |
| 10 | 0.1 | 12.73 ± 0.07 | 0.2768 ± 0.0503 〔C/final.csv｜floater_front_mean｜n_views=10, lam=0.1〕 | 0.0028 ± 0.0003 | 0.0027 ± 0.0004 | 2.1682 ± 0.5775 |
| 120 | 0 | 13.81 ± 1.11 | 0.8993 ± 0.1739 〔C/final.csv｜floater_front_mean｜n_views=120, lam=0〕 | 0.0238 ± 0.0135 | 0.0284 ± 0.0220 | 0.5039 ± 0.4264 |
| 120 | 0.01 | 23.82 ± 9.15 | 0.4013 ± 0.5183 〔C/final.csv｜floater_front_mean｜n_views=120, lam=0.01〕 | 0.0049 ± 0.0049 | 0.0048 ± 0.0050 | 0.2515 ± 0.4315 |
| 120 | 0.1 | 27.49 ± 1.20 | 0.1162 ± 0.0433 〔C/final.csv｜floater_front_mean｜n_views=120, lam=0.1〕 | 0.0023 ± 0.0011 | 0.0019 ± 0.0021 | 0.0022 ± 0.0001 |

- N=10：`verdict` = **no_effect**（F0 0.9999、F1 0.9998、F2 0.2768；rel1 平均 -0.000，≤−30% 的 seed 0；dpsnr1 -0.228 dB）；`lam01_verdict` = costs_quality；monotone = True；compact = True（dist15_ratio 0.3865820001964667）；fg_depth_worse = False
- N=120：`verdict` = **removes_and_improves**（F0 0.8993、F1 0.4013、F2 0.1162；rel1 平均 -0.584，≤−30% 的 seed 2；dpsnr1 10.017 dB）；`lam01_verdict` = removes_and_improves；monotone = True；compact = True（dist15_ratio 0.20490181690013196）；fg_depth_worse = False
- `C.primary` = no_effect；`C.secondary` = removes_and_improves

## D 純計算（CPU）

- `D.contract_ok` = True〔D/*.json〕
- `D.s_space` = disparity_uniform〔D/*.json〕
- `D.kalman_accurate_small` = False〔D/*.json〕
- `D.kalman_visible_error_large` = True〔D/*.json〕
- `D.kalman_worst` = {'r_mu': 1.0, 'eps': 1.0, 'dir': 'diag', 'cov_rel_err': 2.435995537942531}〔D/*.json〕
- `D.kalman_cov_err_small_max` = 0.2571481052271026〔D/*.json〕
- `D.kalman_cov_err_large_max` = 2.435995537942531〔D/*.json〕
- `D.eq15_ok` = True〔D/*.json〕
- `D.eq15_toy_matches_facts` = True〔D/*.json〕
- `D.eq15_max_rel_err` = 3.1342493301647495e-05〔D/*.json〕
- `D.eq15_literal_median_rel_diff` = 0.9903750002733904〔D/*.json〕
- `D.prop_toy_same_max_loss` = 7.70371785161948e-33〔D/*.json〕
- `D.prop_toy_frac_positive_16of20` = 0.26〔D/*.json〕
- `D.prop_toy_ok` = False〔D/*.json〕
- `D.s_space_uniformity` = 1.000000000000017〔D/*.json〕
- `D.frac_t_le_1` = 0.796875〔D/*.json〕
- `D.frac_t_le_10` = 0.984375〔D/*.json〕
- `D.frac_t_le_100` = 1.0〔D/*.json〕
- `D.frac_t_le_1_tlinear` = 0.0〔D/*.json〕
- `D.frac_t_le_10_tlinear` = 0.015625〔D/*.json〕
- `D.frac_t_le_100_tlinear` = 0.09375〔D/*.json〕

