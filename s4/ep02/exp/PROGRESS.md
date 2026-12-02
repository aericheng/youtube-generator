# s4/ep02 正式實驗進度（run_all.py 自動追加；每行一個完成的 stage）

| stage | 完成時間 | 耗時 (s) | 關鍵數字 | 輸出 |
|---|---|---|---|---|
| data | 2026-12-02 07:16:29 | 35 | data/ + data800/ check passed | data/, data800/ |
| test | 2026-12-02 07:47:59 | 1 | 20/20 checks passed | selftest.json |
| A | 2026-12-02 10:38:56 | 10257 | hash_T19 35.05±0.10 dB (26.5 ms/step); freq 34.57±0.09 dB; exp/med signed -0.0084/+0.0055 -> A/curves.csv, A/summary.csv | A/ |
| repro | 2026-12-02 10:41:01 | 125 | max /PSNR diff/ 0.081 dB | repro_check.json |
| repro | 2026-12-02 10:55:59 | 2 | max /PSNR diff/ 0.081 dB | repro_check.json |
| C | 2026-12-02 10:56:17 | 18 | slice IoU 0:0.000, 10:0.000, 30:0.000, 100:0.031, 300:0.251, 1000:0.289, 3000:0.388, 10000:0.459 -> C/slice_metrics.csv | C/ |
| B | 2026-12-02 12:21:15 | 5098 | N=3 10.39 dB (best 14.15@500); N=5 10.93 dB (best 18.30@500); N=8 14.25 dB (best 22.67@667); N=12 19.49 dB (best 27.08@1333); N=16 24.71 dB (best 29.88@1500); N=25 30.96 dB (best 32.22@3167); N=50 34.03 dB (best 33.56@4500); N=100 34.58 dB (best 33.69@4667) -> B/summary.csv | B/ |
| D | 2026-12-02 12:50:15 | 1740 | hash_T19 S=64: exp -0.0231 expn -0.0226 med -0.0014 ratio -0.92; hash_T19 S=128: exp -0.0126 expn -0.0122 med +0.0017 ratio -1.00; hash_T19 S=256: exp -0.0046 expn -0.0042 med +0.0038 ratio -0.73; freq_8x256 S=128: exp -0.0003 expn -0.0000 med +0.0010 ratio -0.02 (eval 512) -> D/bias.csv | D/ |
| hero | 2026-12-02 13:16:56 | 1601 | hero test 34.70 dB, turntable mean 33.91 dB -> hero/ | hero/ |
| E | 2026-12-02 13:29:58 | 783 | T19 level=all grad_frac(empty) step 100: 0.526, step 1000: 0.206, step 5000: 0.224 -> E/grad_share.csv | E/ |
| F | 2026-12-02 13:44:06 | 848 | sphere PSNR with_dir 33.05, no_dir 32.49 -> F/viewdep.csv | F/ |
| contact | 2026-12-02 13:44:07 | 1 | contact sheets | C/contact.jpg, B/contact.jpg, hero/contact.jpg |
| summary | 2026-12-02 13:44:09 | 2 | summary.md rebuilt | summary.md |
