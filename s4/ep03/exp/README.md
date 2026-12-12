# s4/ep03 自製實驗（Mip-NeRF 360：把「無限遠」塞進有限的預算；純 PyTorch）

規格與判定門檻：`SPEC.md`（2026-12-03 事前登記，本檔不改）。論文公式與頁碼：`../facts.md`。
範本：`../../ep02/exp/`（hash grid field 從那裡**複製**進 `field.py`，沒有 import）。
**沒有使用任何作者資源**（程式、權重、資料集、圖片）、沒有 nerfstudio／torch-ngp／instant-ngp／tiny-cuda-nn／nerf-pytorch；本輪沒有下載任何東西。

## 正式實驗：重跑指令

```bash
cd s4/ep03/exp                                   # 從 repo 根目錄
PY=../../../voice/.venv-voxcpm/Scripts/python.exe   # 與 ep02 同一個環境（torch 2.8.0+cu128、RTX 5070 Ti）
$PY run_all.py --stage A                 # 一條指令啟動正式的 A（9 runs）；可寫 --stage A,B,C,hero
$PY run_all.py                           # 全部正式 stage：data → test → D → A → B → C → hero → summary
$PY run_all.py --background --stage A,B,C,hero   # 脫離終端機的背景長跑（stdout → run_stdout.txt，進度 → PROGRESS.md）
$PY run_all.py --stage B --fresh         # 忽略快取、整個 B 重訓
$PY run_all.py --stage A --runs a_single_S64_s0   # 只重訓指定 run，再重寫 A 的 CSV
$PY run_all.py --stage E                 # 選做的 E（SPEC 第 6 節；預設不在 run_all 的全部清單裡，A–D 與 hero 做完才決定）
$PY run_all.py --stage summary           # 只重寫 summary.md 與 judgement.json（summarize.py）
$PY test_ep03.py                         # 單元測試 → selftest.json（run_all 的 test stage 也會跑）
$PY run_all.py --proto --steps 2500      # 原型（每變體 1 seed）→ proto/
$PY run_all.py --smoke --out smoke       # 程式碼冒煙測試（200 步、2 seeds、probe 取樣 stride 4）
```

- 一次只跑一個 GPU job（計時才可比）。run 的快取鍵＝完整 run 設定 JSON ＋ `scene.py`、`field.py`、`render3.py` 的 sha256；A(c)＝B(i)、B(iii)＝C(N=120, λ=0) 只訓練一次。中斷後同一條指令可接續（已完成的 run 直接讀快取）。
- 每個 stage 完成時 `run_all.py` 在 `PROGRESS.md` 追加一行；每個 run 的逐次評估在 `run_log.txt`。
- 資料：`data/`（256²，`train.npz` 120 張、`test.npz` 24 張＋`meta.json`；`run_all.py --stage data` 或第一次 run 時自動渲）；`data512/`（hero）、`data_E/`（E）也是自動渲。

## 正式實驗：檔案

| 檔案 | 內容 |
|---|---|
| `scene.py` | 解析式無界場景（SCENE3 常數＝§1.2 的數值）、ray tracer（球／旋轉方塊／有蓋圓柱／地面／天空）、相機與資料集渲染（RGB 2×2 超取樣、id 圖、GT 深度 t*） |
| `field.py` | `HashGrid3D`／`HashField`／`TruncExp`／`sh_deg4`（複製自 ep02 `nerf.py`）；`ProposalField`（density-only，L=8、T=2¹⁷、N 16–256、MLP 1×32）；`FreqFieldE`（E 用） |
| `render3.py` | 三種座標映射（a/b 有界盒、c contraction + disparity）、區間／重採樣／annealing（Eq. 18）、`bound`（Eq. 12）與 `L_prop`（Eq. 13）、`L_dist`（Eq. 15）、`Model`（single／coarse+fine／proposal+NeRF）、深度、評估、floater／capacity／violation 探針 |
| `experiments.py` | `train_run`（共用訓練迴圈與快取）與各 stage：`stage_A/B/C/D/hero/E`、`stage_proto` |
| `summarize.py` | 依 §8 產生 `summary.md` 與 `judgement.json`（每個判定函式是純函式，`test_ep03.py` 逐條測）；也寫 `B/speedup.csv` |
| `run_all.py` | stage 入口（見上）；`test_ep03.py`：22 項自測 → `selftest.json` |
| `A/ B/ C/ D/ E/ hero/` | 各實驗輸出（CSV／JSON／recon png）；`runs/<run 名>/result.json` 是每個 run 的完整紀錄（曲線、最終評估、探針、violation、histogram），seed 0 另有 `model.pt` |
| `proto/`、`proto_notes.md` | 原型 run 與量測（**正式實驗不沿用**） |

輸出格式依 SPEC §2–§7；`B/hist_ray.csv` 多存一欄 `w_density`（w／區間寬）；`B/final.csv` 的 `params_big` 對 (ii) 是 coarse＋fine 兩個 big field 的合計。

## 與 SPEC 不同、或規格沒定而自行決定的地方

### 算力設定（§0 第 2 條允許調的）

格式：項目｜SPEC 值｜實際值｜原因｜在哪個原型 run 看到。

**目前沒有任何算力設定偏離 SPEC。** 原型（`proto/`，每個變體 1 seed、2 500 步、20 次評估；細節與表格在 `proto_notes.md`）推算的正式 run 時間：單階段 (a)(b)(c) 約 3.4–3.6 分鐘、(ii) coarse+fine 約 6.6 分鐘、(iii) 約 2.8 分鐘、(iii′) 約 3.8 分鐘、C 的 λ > 0 約 3.1 分鐘，每個 run 都 < 10 分鐘；A、B、C 合計約 118 分鐘（SPEC §9 估計 159 分鐘，不含 hero）；訓練峰值記憶體 < 2.4 GiB。所以 10 000 步、batch 4 096 條光線、256²、S = 64／32+32+16(32)／32+96 都照 SPEC，不需要調小。hero 的 512² 渲染與 20 000 步推算約 11–13 分鐘（≤ 15 分鐘例外上限）。

| 項目 | SPEC 值 | 實際值 | 原因 | 在哪個原型 run 看到 |
|---|---|---|---|---|
| hero 的曲線評估頻率 | 每 500 步（§1.6 共用規則） | hero 只做 5 次（`steps // 5`） | 512² 評估慢；hero 的曲線不進任何判定 | `proto_notes.md` 的 hero 量測（每次 12 張 512² 約 5 s，20 次會多出約 2 分鐘） |
| 其餘（步數、batch、解析度、樣本數、評估頻率） | — | 同 SPEC | — | — |

### 規格沒定／有歧義，我們選最貼近原文的讀法（逐條）

1. **區間表示與取樣**：每條光線用「取樣座標 s ∈ [0,1]」（a/b：t 線性；c：Eq. 11 的 disparity）；一個 histogram＝排序的邊界 e（K+1 個）與權重 w（K 個）；field 在**區間的中點（取樣座標上的中點）**評估；α_i = 1 − exp(−σ_i·Δt_i)，Δt_i = t(e_{i+1}) − t(e_i)（NeRF Eq. 3 風格，最後一個區間到 t_exit 或 t_f）。訓練時的分層抽樣＝內部邊界各自抖動 e_i = (i + u_i − ½)/S（頭尾固定為 0、1）；評估關閉抖動＝S 個等寬區間的中點（SPEC 的「u = 0.5 的中點樣本」）。SPEC 對「取樣點」與「區間」兩種寫法並存，我們統一成後者。
2. **重採樣**：新邊界＝（annealed）histogram 的分段線性 CDF 在分位點 j/S（訓練時按 1. 抖動）的反函數，所以 S 個新區間期望質量相同；先把（annealed）權重正規化，再替**每個 bin 加 0.01 的 pdf 下限**（`render3.PDF_FLOOR`；**沒有** dilation）。這個下限是我們的選擇（SPEC 沒寫）：用 1e-4 時 S_nerf = 16 的 proposal run 隨訓練退化（原型 1 500 步 PSNR 22.5 → 19.9，viol_mass_1 升到 0.17），0.001／0.003／0.01／0.03 的 1 500 步 PSNR 依序為 21.4／23.7／27.5／27.8，取 0.01（(ii) 的 fine 抽樣用同一個函式、同一個下限）。這是在原型上（單 seed、12 張測試視角）選的，不是算力設定；正式 run 不再調。(ii) 的 fine 階段：從 coarse 權重抽 64 個點，與 coarse 的 33 個邊界合併排序，得 97 個邊界、**96 個區間**（＝「coarse＋fine 共 96 個樣本」）；annealing 只用在 (iii)(iii′)，γ = Eq. 18（b = 10），第 n 步用 n−1。
3. **ℒ_prop**：Eq. 13，ε = 1e-7 加在分母（w_i + ε）；對每條光線把區間項加總、再對光線取平均；(s, w) 全部 detach，只有 proposal 權重有梯度；兩階段（k = 0, 1）相加，係數 1。**ℒ_dist**：Eq. 15 的 O(K) 等價寫法（排序後的指數累加和；`test_ep03.py` 驗證與 O(K²) 原式逐值相等），套在 NeRF 階段的 (s_disp, w)，對光線平均。
4. **Charbonnier**：ε = 0.001，對 RGB 三通道與光線一起取平均（(ii) 的 coarse 與 fine 兩項係數相同）。
5. **數值**：`T_i = exp(−Σ_{j<i} τ_j)` 用「位移後的累加和」計算，**不用 `cumsum − τ`**：最後一個區間在 contraction 下 Δt 可達 ~1000，τ ~ 10⁹ 時後者在 float32 會讓 T > 1（原型第一版因此崩潰，已修；見 `proto_notes.md`）。
6. **深度**：`med` 的 NaN（T 從未降到 0.5）以該光線的遠端（t_exit 或 t_f）代入再算相對誤差；`fg_depth_rel_med` 是所有 24 張測試影像 fg 且有 GT 表面的像素**合併**的中位數（不是逐張中位數再平均）。
7. **評估視角**：曲線用的 12 張＝測試集中前 8 張朝內＋前 4 張朝外（id 寫在各 `meta.json` 的 `curve_views`）；recon 的 4 張＝朝內 2、朝外 2（`recon_views`）。測試集朝內／朝外 = 17／7，訓練 84／36（70/30 四捨五入）。
8. **相機**：朝內＝視線偏離「指向原點」的方向 ≤ 15°（偏離角在圓盤上均勻取）；朝外＝偏離角 U[90°,150°]；方位角在各組內分層（每組各一個 stratum）；視線太接近鉛直（|z| ≥ 0.95）時重抽。
9. **GT 渲染**：2×2 超取樣；地面的雙尺度棋盤對「像素腳印」做解析式 box 濾波（遠處收斂到平均色而不是混疊雜訊；細格 0.2、粗格 6 的明暗調變 0.75/1.0）——這是渲染 GT 的設計選擇，SPEC 沒寫；地面命中 t > 1000 當作天空（id 0、深度 NaN）；單一方向光＋硬陰影（沿用 ep02）。資料存成 `npz`（rgb uint8、id、depth float32、c2w），不是 PNG。
10. **Floater 探針**：測試影像全部像素（`probe_stride = 1`）、256 個等距探針樣本（a/b 在 t、c 在 s）、只用 NeRF field；`s_std_mean` 只對 Σw > 1e-6 的光線平均；`sky_mass_near` 用天空像素（id 0）。
11. **Capacity（A）**：2¹⁶ 條隨機測試光線（固定 seed）× 256 探針樣本；區域按樣本到原點的距離 r_x；`cells_finest` 數的是最細層「整數格點座標 (ix,iy,iz)」的不重複數（hash 碰撞不合併）；`cells_per_unit_vol` 的分母＝u 空間 128³ 體素中「區域內有任何探針樣本落入」的體素數 × (2/128)³；`table_slots_touched_frac`＝全部 16 層被權重承載樣本碰到的表列數／(L·T)（密集層列數少於 T，分母仍照 SPEC 用 L·T）。
12. **Violation（B）**：2 048 條訓練光線（generator seed 12345，各 run 相同）、eval 路徑（無抖動、γ = 1）；步數＝總步數的 4%／20%／100%（`B/meta.json` 的 `viol_steps`）。`viol_mass` 的 bound 用 open overlap（兩區間只共端點不算重疊）；`B/hist_ray.csv` 的 s 是 disparity 版（Eq. 11）。
13. **ms_per_step**：每步前後 `torch.cuda.synchronize()`；第 500–1500 步（含）的中位數（原型步數 < 1500 時用後 2/3）。`train_wall_s` 只累計步內時間（評估、存檔、violation／histogram 紀錄不計）。
14. **精度與優化器**：與 ep02 相同——MLP 用 bf16 autocast、hash 表與三線性內插 fp32；Adam(lr 1e-2, β = (0.9, 0.99), ε = 1e-15)，MLP 權重 weight decay 1e-6（偏置、hash 表不衰減）；seed 只影響初始化與光線／背景色抽樣（generator seed = 10000 + seed）。proposal field 與 big field 同一個 optimizer、同學習率。沒有 `torch.compile`（Windows 沒有 triton）。
15. **N = 10 的子集**：6 維向量（相機位置、0.9×視線）的 FPS，從訓練視角 0 開始；若前 10 個含的朝外視角 < 2，用 FPS 序列後面的朝外視角取代最後選到的朝內視角（規則與結果寫在 `C/views_10.json`）。C 的第三條 ray profile 光線與 `C/rays.json` 的選擇規則（前景＝測試視角 0 中最靠近影像中心的 fg 像素；地面遠處＝測試視角 0 中 GT 距離最接近 30 的地面像素；floater＝N=10、λ=0、seed 0 模型上、stride-4 網格、全部 24 個測試視角中 `floater_front` 最大的像素）。
16. **D（純計算）**：
    - **D4 的 4096 格中點法採「對齊」版**：4096 個中點格依各 bin 寬度比例分配到各 bin 內（每格不跨 bin 邊界）。SPEC 的字面讀法（4096 個等寬格、每格取中心所在 bin 的高度）在 bin 寬 < 1/4096 或邊界落在格內時有 O(h) 的邊界誤差，我們實測 1000 組裡有 579 組密度解讀的相對誤差 > 1e-3（最大 1.93），因此 `D.eq15_ok` 若用字面格會是 false，但那是離散化假象；兩種結果都寫在 `D/eq15_summary.json`（判定用對齊版，字面格的數字在 `uniform_grid_not_used_for_judgement`）。**這是 SPEC 讀法的疑義，請主對話確認**。
    - D5 的 histogram 設計（SPEC 只說「點與 bin 邊界由我們隨機產生」）：20 個隨機點；NeRF 與 proposal 各 8 個 bin（隨機邊界）；質量＝bin 內點數／20；proposal 由同一組 20 點或「16 個共用＋4 個新點」建立。實測 16/20 時 ℒ_prop > 0 的比例只有 26%（`D.prop_toy_ok = false`；非判定的敏感度：每個 histogram 的 bin 數 4／8／16／32 時比例 13%／22%／47%／79%，存在 `D/prop_toy.json`）。門檻照實判，不因結果改設計。
    - D1 的格網取 x, y ∈ linspace(−6, 6, 29) 共 29×29 個點（SPEC 寫「29 × 29 條線」）；D2 的 64 個 s 取 (i + ½)/64（中點）；「地面 10×R_obj 以外」＝ t > 3.5。D3 的 Gaussian 軸向＝μ 方向，其餘兩軸取與 μ 垂直的任意正交基（對稱，不影響結果）；`mean_err` 的雜訊底線＝10 組各 10⁵ 個樣本的組平均標準差 / √10。
17. **模型存檔**：只存 seed 0 的 `model.pt`（recon 圖與 C 的 ray profile 是事後用它渲染／探針）；其他 seed 只有 `result.json`。
18. **執行方式與未做的項目（2026-12-11 更新）**：正式 run 分兩個程序跑完——A 在第一個程序（`run_all.py`，13:15–13:44）；該程序進到 B 時 PyTorch 的顯存快取累積到 13.6 GB（只有我們這一個程序），被自己的監看腳本停掉（`c_cf_s0` 跑到第 1000 步的部分作廢、重跑），B／C／hero／summary 改在第二個程序跑，啟動時加 `torch.cuda.set_per_process_memory_fraction(0.55)`（約 9 GB 上限；只限制配置器，不改任何實驗設定，run 的快取鍵不變）。`repro_check.py`（SPEC §10）已做：B(iii) seed 0 前 1 000 步重跑，第 500／1000 步的 psnr_all 與正式 run 差 0.025／0.030 dB（`repro_check.json`；沒有開 deterministic algorithms，所以不是逐位相同）。hero 已跑正式 run（512²、20 000 步，test 26.45 dB）。**E 沒有跑正式 run**，只用 `--smoke`（200 步、2 seeds）跑通；hero 的 turntable 位姿＝半徑 0.9、仰角 20°、方位角 2π(k+½)/150（朝內與朝外各 150 格）。E 的 FreqFieldE 用 lr 5e-4（MLP；SPEC 的 1e-2 是給 hash grid 的）、步數＝正式步數的 80%（8 000）、IPE 的 ṙ = 1/(√π·focal)（像素等面積圓半徑除以焦距，隨評估解析度放大）、GT 用 4×4 超取樣重渲同一批測試位姿。
19. **E 預設不在 `run_all.py` 的全部清單裡**（SPEC §6：核心 A–D 與 hero 做完才決定要不要做，用 `--stage E` 手動跑）。

### 2026-12-11 修正（SPEC §11）與事後補加指標

- 2026-12-11 17:08 在 `SPEC.md` 加了第 11 節（17:15 修訂文字；兩個時間點修正版都還沒有任何 run）：原主設定 B(iii) 沒訓練起來（見「事後觀察」5），依使用者決定做**唯一一次**修正——annealing 改成前 2 500 步走完（`anneal_steps = 2500`，r = min(n − 1, 2500)/2500），重跑 B 的 (iii)(iii′) 與 C 的六個設定。門檻與判定規則不變；(i)、(ii)、A、D、hero 不重跑（hero 仍是原時程）。
- 修正版 run 名稱加後綴 `_an2500`，輸出在 `B_amend/`、`C_amend/`；原結果留在 `B/`、`C/`、`summary.orig.md`、`judgement.orig.json`。新的 `judgement.json`：`B`、`C` 是修正版、`B_orig`、`C_orig` 是原結果、另有頂層 `amendment`。
- 重跑指令（一個程序、約 9 GB 顯存上限）：`$PY capped_run.py --stage amend`；之後 `$PY repro_check.py --amend`。`$PY run_all.py --stage amend --list` 只列出哪些 run 會訓練（不用 GPU）。
- **事後補加的描述性指標（2026-12-11 17:08 寫入 SPEC §11.5，計算在修正版 run 之後；不是判定、沒有門檻）**：`posthoc.B_vs_single`（修正版 (iii)(iii′) 追上單階段 (i) 最終 PSNR 所需的訓練時間與比值；比較對象是 (i) 不是 (ii)，不能代替 `B.speed_verdict`）、`posthoc.B_ii_gain_per_seed`（(ii) 各 seed 最終步 − 第一個評估點）。影片與 summary 引用時標「事後補加」。
- 已知在重跑前就確定的事：(ii) 沿用原 run，規則 0a 仍成立，所以修正版的 `B.speed_verdict`、`B.speed_verdict_prime` 仍是 null。
- 事後補加指標的引用限制詳見 SPEC §11.5：每次引用標「事後補加」；`t_reach` 落在第一個評估點時 ratio 只是下界（說「at least」或不報倍數）；不得說「proposal 比 coarse+fine 快 X 倍」。
- **修正版重跑結果（2026-12-11 17:19–18:16，一個程序、21 個 run、exit 0；SPEC 驗收兩輪後才啟動；`run_stdout_amend.txt`、`run_watch_amend.txt`）**，照登、不再更動：
  - B：(iii) 28.69 ± 0.10 dB（28.80／28.67／28.60），三個 seed 都訓練起來；(iii′) 31.15 ± 0.19 dB。`B.quality = iii_better`（對 (ii) +3.94 dB，但 (ii) 自己三個 seed 是 21.70／25.38／27.15，逐 seed 差 +7.09／+3.29／+1.45）；`B.bound_ok = false`（`viol_mass_1` 最終 0.075、4% 進度 0.064，門檻 0.02）；速度判定 null（規則 0a，如事前所知）。
  - C：N = 120 `no_effect`（F0 0.107 → F1 0.097，rel1 −9.4%，未達 −10%；dpsnr1 +0.34 dB）；λ = 0.1 在 N = 120 有兩個 seed 大幅變差、第三個 −0.37 dB（20.59／16.11／28.22 dB，對 λ = 0 的 28.80／28.67／28.60；F 0.49／0.76／0.10）。N = 10 `no_effect`：三個 λ 的 PSNR 都約 13 dB、λ = 0 與 0.01 的 `floater_front_mean` 都約 1.00。〔解讀〕10 張照片下，λ = 0 的模型在測試視角上探針權重幾乎全落在表面前方（F0 ≈ 1.00），所以 λ = 0.01 在 floater 指標上看不出差別（指標已飽和）；ℒ_dist 仍讓權重變集中（dist15 比值 0.37），λ = 0.1 把 F 降到 0.28，但質量移到表面後方（`mass_behind` 0.61–0.67）、前景深度誤差變大（0.72 → 2.89）。沒有訓練視角的 PSNR 紀錄，無法判斷模型是否擬合了訓練視角。兩個 N 的 `compact` 都是 true（dist15 比值 0.37／0.64）。
  - 事後補加：(iii)、(iii′) 在第一個評估點（第 500 步，約 6–7 s）就已超過 (i) 的最終 PSNR，所以 ratio（約 23、約 20）只是下界。
  - `repro_check_amend.json`：修正版 B(iii) seed 0 前 1 000 步重跑，第 500／1000 步差 −0.158／+0.003 dB（未開 deterministic）。
  - 牆鐘時間的註記：(ii) 與 (i) 的 `train_wall_s` 來自 13:15–14:20 的程序，修正版 (iii)(iii′) 來自 17:19 的程序；`equal_time_diff_db` 與事後補加的 ratio 是跨程序比較（同一台機器、同樣一次只跑一個 run）。

### 事後觀察
（SPEC §0 第 3 條：任何「門檻看起來不合理」的觀察只記在這裡、不改 `judgement.json` 的判定邏輯。）

1. **D4 的格子選擇會決定 `D.eq15_ok`（2026-12-11 由獨立 verifier 複核）**：4096 個**等寬**格的中點法會判 false（1000 組中 579 組密度解讀的相對誤差 > 1e-3，中位數 1.39e-3、最大 1.93）；判定用的**對齊**格（每格不跨 bin 邊界，總數仍是 4096）中位數 2.84e-7、最大 3.13e-5，判 true。這個選擇是在看到等寬格的失敗之後才定的，所以在此明寫。依據：verifier 另寫的 float64 腳本在 300 組 histogram 上把等寬格加密到 n = 4096／16384／65536／262144／1048576，誤差中位數為 1.28e-3／3.28e-4／8.25e-5／2.23e-5／5.16e-6（中位數 × n ≈ 5.3–5.8，即 O(1/n)，最大值會振盪但有 O(1/(n·最小 bin 寬)) 的上界），所以等寬格的失敗是積分解析度不足，不是 Eq. 15 或密度解讀有誤。**影片引用 `D.eq15_ok` 時不可說「4096 個等寬格」。**
2. `D.eq15_toy_matches_facts` 的容差原本誤寫成 `1e-4 + 5e-5`，2026-12-11 改回 SPEC 的 `1e-4`（實際差 2.3e-5，判定不變）並重跑 stage D。
4. **B (ii) coarse+fine 在原型上先升後降的原因（2026-12-11 診斷；`diag/diag_cf.py` → `diag/saved.json`、`diag/traj_default.json`、`diag/traj_floor100.json`；seed 0、2 500 步、12 張曲線測試視角與 12 張訓練視角、每隔一個像素）**：重訓重現原型曲線（fine 的 test PSNR 第 500 步 23.06、第 2 500 步 22.19）。coarse field 把權重堆在相機正前方：t < 0.5 的權重質量（GT 表面 t* < 0.5 的光線只占測試 0.75%、訓練 1.8%，t* 最小值測試 0.43、訓練 0.41；比例的分母含天空光線，由 `data/*.npz` 算出、不在 diag JSON 裡，所以這些質量幾乎全在表面之前）在測試光線上從第 125 步的 0.32 升到第 2 500 步的 0.62（訓練光線 0.36 → 0.73）；同時 coarse 自己的影像在訓練視角 19.5 → 25.7 dB、在測試視角 16.5 → 14.9 dB。對照 run 把 `PDF_FLOOR` 設成 100（fine 的取樣幾乎不看 coarse 權重，僅診斷用）：coarse 一樣惡化（0.63），但 fine 的 test PSNR 不再下降（第 500 步 22.11 → 第 2 500 步 23.23）。所以在這個 seed 上，下降和「fine 的樣本跟著 coarse 權重走」有關（單一 seed、單一介入；floor = 100 同時把 fine 的取樣改成接近 s 均勻，不只是不看 coarse）；fine 自己在 t < 0.5 的質量只有 2–5%（不是 fine 也堆在相機前）。機制沒有完全釐清：測試光線上 fine 命中表面的質量變少（`near` 0.656 → 0.569），但訓練光線上 `near` 同樣下降（0.651 → 0.560）而 fine 的訓練視角 PSNR 持平（23.90 → 23.91），所以單看 `near` 解釋不了；數據無法排除的另一種讀法是「透過取樣器過擬合」——coarse 權重在訓練視角與測試視角品質不一（25.7 對 14.9 dB），fine 學到依賴訓練視角取樣位置的解（fine 的訓練／測試差距從 0.83 擴大到 1.72 dB；對照 run 從第 500 步起就是 1.47–1.68 dB，所以差距這個證據的區辨力弱）。`front`／`near`／`behind` 用各 stage 自己的區間算，不是 §1.5 的 256 點探針，不能與 `floater_front_mean` 直接比。讀碼（實作者、主對話、獨立 verifier 各一次）沒有找到 (ii) 路徑的程式錯誤。**我們的判讀**：這是事前登記的 (ii) 設計（coarse 有自己的顏色損失、32 個 s 等距樣本中有 16 個落在 t ∈ [0.2, 0.4]）在本設定下的行為，不是實作錯誤；(ii) 與規則 0 都不改（SPEC §11 的修正也沒有動 (ii)），正式 run 若觸發規則 0a 就照實記 null。限制：診斷與對照 run 都是單一 seed、2 500 步、12 張視角每隔一個像素；沒有另做「只移除近處樣本」或「拿掉 coarse 顏色損失」的介入實驗（所以判讀括號裡的兩個成因沒有對照支持）；正式 run 的 (ii) 只有 seed 0 從第 500 步起下降（12 張曲線視角 23.04 → 22.10 dB），seed 1、2 沒有（25.24 → 25.71、25.37 → 27.05 dB；24 張最終 21.70／25.38／27.15 dB）。`PDF_FLOOR = 0.01` 是在 (iii) 的原型上選的，(ii) 沒有另外調。
3. D5 每個 histogram 8 個 bin 是我們自選的，沒有「在看到結果前就定下」的紀錄；照實判 `D.prop_toy_ok = false`（32 個 bin 時比例 0.79 會過關，我們沒有改）。

5. **B(iii)（S_nerf = 16、λ = 0）在正式 run 一開始就塌（2026-12-11 診斷，`diag/diag_prop16.py` → `diag/prop16.json`；單一程序、GPU 約 4 分鐘）**：正式的三個 seed 從第 500 步起就停在 13.5–16.2 dB（12 張曲線視角；24 張最終 13.81 ± 1.11 dB、`floater_front_mean` 0.90），而 2 500 步的原型同一設定 seed 0 是 28.3 dB。差別在 annealing：`anneal_gamma(step, total)` 的 total 是總步數，10 000 步排程在第 100 步 γ 只有 0.09（原型的 2 500 步排程 r 前進快 4 倍，第 100 步 γ 是 0.29）。診斷各跑 1 500 步：γ 用 10 000 步排程（G10k）三個 seed 第 500 步 14.3／14.3／16.0 dB，測試視角 t < 0.5 的權重質量 0.73／0.80／0.42（12 張曲線測試視角、每隔一個像素、eval 路徑）；γ 用 2 500 步排程（G2500）同樣的 seed 是 25.4／25.4／26.0 dB、質量約 0.01；完全不做 annealing（γ = 1）是 25.9／26.2／25.6 dB。G10k seed 0 重現正式 run（第 500／1000 步差 +0.07／−0.08 dB）。S_nerf = 32（(iii′)）在同一個 10 000 步排程下不塌（seed 0 第 1500 步 28.8 dB）。沒有程式錯誤的跡象（5 個檢查點的 loss 有限、Σw 最大 1.0000006（float32 誤差內）、γ 在 [0,1]）。解讀：γ 很小時 16 個 NeRF 樣本在 s-space 接近均勻（s 均勻時 16 個區間中點有 10 個落在 t < 0.5；γ ≈ 0.09 時的實際分布沒有量），模型在前 250 步落入近相機 floater 的盆地後出不來。有對照支持的是 γ 綁總步數（G2500、G1 各 3 seeds）與 16 個樣本（P32 僅 seed 0）；不做 dilation、`PDF_FLOOR` 0.01（在 2 500 步排程的原型上選的）、場景大小都沒有對照。原正式結果保留不改；SPEC 已在 §11 另加修正（2026-12-11，annealing 在前 2 500 步走完），修正版結果另見 `B_amend/`、`C_amend/`。**後果（影片不可越過；以下是修正前、原事前登記設定的判定）**：`B.quality = iii_worse` 與 `bound_ok = false` 反映的是主設定沒訓練起來，不是 proposal 方法的品質；C 的 N = 120 `removes_and_improves`（dpsnr1 +10.0 dB）是相對於塌掉的 λ = 0 基線，而且 λ = 0.01 的 seed 1 也塌（13.3 dB，`C/final.csv`）；C 的 N = 10 三個 λ 全部約 13 dB。限制：診斷只跑 1 500 步（2 500 步排程後來在修正版正式 run 跑滿 10 000 步，見 `B_amend/`、`C_amend/`）；P32 只有 seed 0。
