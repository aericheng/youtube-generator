# s4/ep03 正式實驗進度（run_all.py 自動追加；每行一個完成的 stage）

| stage | 完成時間 | 耗時 (s) | 關鍵數字 | 輸出 |
|---|---|---|---|---|
| D | 2026-12-07 21:46:02 | 4 | contract_ok=True s_space=disparity_uniform eq15_ok=True (max rel err 3.13e-05) kalman small=False large=True prop_toy_ok=False | D/ |
| data | 2026-12-07 22:39:09 | 0 | data/ ok | data/ |
| test | 2026-12-07 22:39:11 | 1 | 22/22 checks passed | selftest.json |
| D | 2026-12-07 22:39:23 | 3 | contract_ok=True s_space=disparity_uniform eq15_ok=True (max rel err 3.13e-05) kalman small=False large=True prop_toy_ok=False | D/ |
| D | 2026-12-11 13:14:06 | 3 | contract_ok=True s_space=disparity_uniform eq15_ok=True (max rel err 3.13e-05) kalman small=False large=True prop_toy_ok=False | D/ |
| D | 2026-12-11 13:14:18 | 3 | contract_ok=True s_space=disparity_uniform eq15_ok=True (max rel err 3.13e-05) kalman small=False large=True prop_toy_ok=False | D/ |
| test | 2026-12-11 13:15:05 | 1 | 22/22 checks passed | selftest.json |
| A | 2026-12-11 13:44:29 | 1763 | a 18.10 dB (14.8 ms/step); b 17.57 dB (14.6 ms/step); c 23.16 dB (13.7 ms/step) | A/ |
| B | 2026-12-11 14:20:49 | 2102 | i 23.16 dB (13.7 ms); ii 24.75 dB (27.4 ms); iii 13.81 dB (10.9 ms); iii_prime 31.08 dB (13.4 ms) | B/ |
| C | 2026-12-11 14:59:15 | 2306 | F mean: N10_lam0 0.9999, N10_lam0.01 0.9998, N10_lam0.1 0.2768, N120_lam0 0.8993, N120_lam0.01 0.4013, N120_lam0.1 0.1162 | C/ |
| hero | 2026-12-11 15:06:17 | 422 | test 26.45 dB, turntable 27.80, out 33.46; 11.1 ms/step, wall 231s | hero/ |
| summary | 2026-12-11 15:06:17 | 0 | complete=True | summary.md, judgement.json |
| B_amend | 2026-12-11 17:36:39 | 1040 | i 23.16 dB (13.7 ms); ii 24.75 dB (27.4 ms); iii 28.69 dB (11.1 ms); iii_prime 31.15 dB (13.4 ms) | B_amend/ |
| C_amend | 2026-12-11 18:16:17 | 2378 | F mean: N10_lam0 0.9998, N10_lam0.01 0.9999, N10_lam0.1 0.2761, N120_lam0 0.1073, N120_lam0.01 0.0973, N120_lam0.1 0.4489 | C_amend/ |
| summary | 2026-12-11 18:16:17 | 0 | complete=True | summary.md, judgement.json |
