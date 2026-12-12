# s4/ep03 原型筆記（proto/；正式實驗不沿用這些 run）

`python run_all.py --proto --steps 2500 --fresh`：每個變體 1 個 seed（seed 0）、2 500 步（SPEC 的 25%）、20 次曲線評估（每 125 步，與正式的「10 000 步、每 500 步」同樣 20 點）、最終 24 張評估與探針（含 A 的 capacity）。每個 run ≤ 5 分鐘（實測見下）。GPU：RTX 5070 Ti（開跑前 nvidia-smi 只有約 1.5 GB 被其他程序占用，< 4 GB 門檻）。

| run | ms/step（第 833–2500 步中位數） | 訓練峰值記憶體 (MiB) | 每次曲線評估 (s) | 最終評估＋探針 (s) | 推算正式 run (min) | 原型 24 張 psnr_all（只當預期值） |
|---|---|---|---|---|---|---|
| a_single_S64_s0 | 15.8 | 1477 | 1.9 | 17 | 3.6 | 18.04 |
| b_single_S64_s0 | 15.8 | 1520 | 1.7 | 21 | 3.6 | 17.09 |
| c_single_S64_s0 | 14.9 | 1518 | 1.8 | 18 | 3.4 | 21.85 |
| c_cf_s0 | 29.4 | 2359 | 3.8 | 24 | 6.6 | 21.91 |
| c_prop16_lam0_N120_s0 | 12.3 | 918 | 1.3 | 18 | 2.8 | 28.33 |
| c_prop32_lam0_N120_s0 | 17.2 | 1168 | 1.9 | 20 | 3.8 | 29.94 |
| c_prop16_lam0.01_N10_s0 | 14.5 | 753 | 1.4 | 16 | 3.1 | 12.94 |

推算公式：正式 run = 10 000 步 × ms/step + 20 × 每次曲線評估 + 最終評估與探針（不含載入與快取檢查，每個 run 約再加 5 s）。ms/step 的窗口：步數 < 1 500 時取後 2/3（SPEC 規定第 500–1500 步，正式 run 才套用）。

## 與 SPEC §9 預算比較（核心 GPU 時間）

| 項目 | 推算 (min) | SPEC §9 小計 (min) |
|---|---|---|
| A (a) x3 | 10.7 | 10.5 |
| A (b) x3 | 10.7 | 10.5 |
| A(c)=B(i) x3 | 10.2 | 10 |
| B (ii) x3 | 19.7 | 21 |
| B (iii') x3 | 11.5 | 17 |
| C N=120 lam=0 (= B(iii)) x3 | 8.4 | 0 |
| C other 5 settings x3 (lam>0 -> N=10 lam=0.01 proto as proxy) | 47.1 | 90 |
| hero（512²，20 000 步）| 見下 | 12 |
| **合計（不含 hero）** | **118** | 159（SPEC 核心 171 含 hero 12） |

結論：每個單一 run 的推算都 < 10 分鐘（最長是 B (ii) coarse+fine，約 6.6 分鐘），核心 A/B/C 合計約 118 分鐘（2.0 小時），低於 SPEC §9 的約 159 分鐘（不含 hero）。**沒有任何算力設定需要調小；步數、batch、解析度、樣本數都照 SPEC。**

## 其他原型量測

- **hero（512²）**：用原型的 `c_prop16_lam0_N120_s0` 模型量渲染速度：每格 512² 模型渲染約 0.43–0.65 s、GT ray tracer 約 0.12 s，所以 2 × 150 格 turntable（模型＋GT＋存 PNG）約 4–5 分鐘；訓練 20 000 步 × 約 14 ms ≈ 4.7 分鐘；曲線評估在 hero 只做 5 次（`stage_hero` 的 `eval_every = steps // 5`，每次 12 張 512² 約 5 s）。推算 hero 總時間約 11–13 分鐘，在 §1.1 的 15 分鐘例外上限內。**hero 本身沒有跑正式 run**，只在 `--smoke`（128²、200 步、6 格）跑通。
- **E（選做）**：`--smoke`（200 步、2 seeds）跑通：8 000 步版本的每 run 時間未量；FreqFieldE 用 lr 5e-4（MLP；SPEC 的 1e-2 是給 hash grid 的），這是我們的選擇。**沒有正式 run。**
- **記憶體**：所有 run 的訓練峰值 < 2.4 GiB（最大是 B (ii) 的 2 359 MiB），遠低於 16 GB。
- **探針**：最終評估＋探針（含 A 的 capacity）每 run 16–24 s，`probe_stride = 1`（全部 24 × 65 536 條光線）不需要降。

## 原型發現的問題與處置（都發生在正式 run 之前）

1. **T_i 的精度 bug（已修）**：第一版用 `exp(−(cumsum(τ) − τ))`。contraction 下最後一個區間的 Δt 可達 ~1 000，density 長大後 τ ~ 10⁹，float32 的減法失去全部精度、T_i > 1、Σw > 1，proposal run 在約 250 步崩潰（loss 跳到 1.27、PSNR 5.6 dB 且再也救不回來）。改成位移後的累加和（`render3.weights_from_sigma`）。
2. **重採樣的 pdf 下限（我們的選擇，不是算力設定）**：下限 1e-4 時 S_nerf = 16 的 proposal run 隨訓練退化（1 500 步：22.5 → 19.9 dB，viol_mass_1 0.17）；下限 0.001／0.003／0.01／0.03 的 1 500 步 PSNR＝21.4／23.7／27.5／27.8。取 0.01（`render3.PDF_FLOOR`），(ii) 的抽樣共用同一個下限。依據：已刪除的 `proto_dbg_*` 單 seed 1 500 步 run（結果記在此處，沒有保留檔案）。
3. 兩個問題都不涉及門檻；`SPEC.md` 沒有改。

## 原型只當預期值的觀察（不是判定、不上畫面）

- 2 500 步、seed 0：psnr_all (a) 18.0／(b) 17.1／(c) 21.9 dB；B：(i) 21.9、(ii) 21.9、(iii) 28.3、(iii′) 29.9 dB；C 的 N=10：全部約 13 dB（10 張訓練影像、測試視角完全外插，訓練 loss 正常下降；floater 質量很高，λ = 0.1 時明顯變小）。
- **B 規則 0a 的風險**：原型的 (ii) coarse+fine 在第 625 步左右達到約 23.0 dB 後**逐漸下降**（2 500 步時 21.9；用 `render3` 另外量到 fine 的訓練 loss 在 250 步後就停在 0.029–0.030，coarse 的 test PSNR 只有約 15–16 dB），（最終 − 第一個評估點）可能 < 1.0 dB。若正式 run 也如此，SPEC §3 規則 0a 會把 `B.speed_verdict` 與 `B.speed_verdict_prime` 都記為 null（reason `baseline_not_trained`）。程式照規格實作、不調整；這是 SPEC 事前登記的行為，請主對話知悉。
- 速度：單階段 (a)(b)(c) 每步約 15–16 ms，coarse+fine 29 ms，proposal 12–17 ms（NeRF 階段只 16 或 32 個大 field 查詢）。
