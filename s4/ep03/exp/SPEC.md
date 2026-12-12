# s4/ep03 正式實驗規格（Mip-NeRF 360：把「無限遠」塞進有限的預算）

> 本檔是 S2 階段的事前登記（pre-registration）。**判定門檻與判定規則在 2026-12-03 寫下，當時 `s4/ep03/exp/` 底下還沒有任何程式、run 或數字**；之後任何一次 run 之後都不可改門檻。
> 段號以 `../outline.md`（10 段版）為準。影片上所有【自製實驗】的數字與畫面都必須來自本檔定義的輸出；旁白用的數字只從 `summary.md` 取，分支只由 `judgement.json` 的鍵決定。
> 論文數字、公式只能引 `../facts.md`（以〔facts §N〕標出）；本檔的實驗數字不得出現在論文名下。

## 0. 規則（先讀）

1. **固定的東西**：第 8 節的所有門檻、判定規則、judgement 鍵的定義，以及第 1 節的場景幾何範圍、field 設定、損失與評估定義。
2. **S3（實作與試跑）可以調的東西**：只有「算力設定」——訓練步數、batch 光線數、影像解析度、每條光線取樣數的絕對值（但各實驗內比較用的相對關係不可變，例如 (i)(ii)(iii) 的取樣數比例）、評估頻率。調的方式：只在原型（`exp/proto/`）上試；每一項更動都寫進 `exp/README.md` 的「與 SPEC 不同之處」，格式「項目｜SPEC 值｜實際值｜原因｜在哪個原型 run 看到」。
3. **門檻不得在任何 run 之後更改**；若原型顯示某個門檻「看起來不合理」，照實跑、照實報，並在 `README.md` 另記「事後觀察」，不改 `judgement.json` 的判定邏輯。事後補加的描述性指標要像 ep02 SPEC 第 16 條那樣標明「事後補加」、寫入時間、且不是判定。
4. **照實報告論文的宣稱在我們的設定裡不成立**：每個實驗都有「不成立」分支，旁白對應的句子在 `../outline.md` 各段列出；不會因為結果不漂亮而省略。
5. **不用任何作者資源**：只用我們自己的純 PyTorch 程式（`scene.py`、`field.py`、`render3.py`、`experiments.py`、`summarize.py`）。**不使用也不參考**：論文作者的程式碼（mipnerf、multinerf、jaxnerf 等）、權重、資料集、論文圖片；nerfstudio、torch-ngp、instant-ngp、tiny-cuda-nn、nerf-pytorch。允許重用的是**我們自己寫的 ep02 程式**（`s4/ep02/exp/nerf.py` 的 `HashGrid3D`／`HashField`／`TruncExp`／`sh_deg4`，`s4/ep02/exp/scene.py` 的交點與渲染骨架）：複製進 `ep03/exp/` 再改，不從 ep02 目錄 import（避免 ep02 日後改動讓 ep03 的 sha256 失效）。
6. 本次不下載任何東西；所有輸入只有 `facts.md` 與我們自己的程式。

## 1. 共同設定

### 1.1 硬體與時程

- GPU：RTX 5070 Ti 16 GB（`meta.json` 的 `gpu` 欄記實際型號）。一次只跑一個 run（計時才可比）；每個單一 run 預期 ≤ 約 10 分鐘（見 §9 的步數與估計）；**例外：hero（§7）上限 ≤ 15 分鐘**（512 × 512、20 000 步加 300 格渲染，明定為例外，不適用 10 分鐘規則）。
- 一個 run 的牆鐘時間（`train_wall_s`）**只算訓練迴圈**，不含評估、不含存檔；每步計時前後用 `torch.cuda.synchronize()`。`ms_per_step`＝第 500–1500 步每步時間的中位數。

### 1.2 解析式無界場景（`scene.py`，我們自己寫）

單位：scene unit。**R_obj ＝ 0.35**（中央物件群的外接球半徑）。座標原點在中央物件群中心。

| 成分 | 規定（範圍；實際數值在 `scene.py` 的 `SCENE3` 常數，S3 在第一次正式 run 前定死、記進 README） |
|---|---|
| 中央物件群（`fg`，id 1–5） | 一個方塊、一個球、三根不同粗細的細柱，全部在 ‖x‖ ≤ R_obj 內、立在地面上；表面用程式內建的程序化紋理（棋盤／條紋，**不用任何圖檔**）；只有球帶 Blinn–Phong 高光（沿用 ep02 設計） |
| 地面（id 10） | 無限大的水平面 z = −0.2；雙尺度棋盤（細格邊長 0.2 乘上粗格邊長 6 的明暗調變），**沒有霧**；GT 命中距離 > 1000 的像素視為天空（見下） |
| 遠方物件（id 11–18，8 個） | 球與方塊交替，方位角 = 22.5° + 45°·k（k = 0…7），**到原點的距離 d_k 為等比數列 3.5 → 35**（公比 10^(1/7)，即 10 倍到 100 倍 R_obj），尺寸（球半徑／方塊半邊長）= 0.15·d_k，立在地面上；每個物件有自己的顏色與條紋（條紋週期 ∝ 尺寸） |
| 天空（id 0，「無限遠」） | 不是幾何：顏色只由方向決定，`sky(d)` = 地平線色 (0.80, 0.85, 0.92) 與天頂色 (0.25, 0.45, 0.85) 依仰角內插，再乘 0.9 + 0.1·sin(6·方位角)（雲帶）。**天空像素沒有 GT 表面、沒有 GT 深度** |

- 相機：影像 **256 × 256**、水平視角 60°。**360° 軌道**：相機位置在半徑 0.9 的球面上，方位角在 [0°, 360°) 均勻（分層抽樣）、仰角 ∈ [5°, 40°]；**70% 的相機朝內**（視線與「指向原點」的夾角 ≤ 15°），**30% 朝外**（夾角 ∈ [90°, 150°]，這類視角看不到或只看到部分中央物件群，背景佔滿畫面）。
- 張數：**訓練 120、測試 24**（兩者都固定 seed 0 產生，訓練／測試各自保持 70/30 的朝內／朝外比例；seed 1、2 只影響模型初始化與每步的光線抽樣，**不改資料與子集**）。
- 渲染 GT：自己的 ray tracer，每像素 2 × 2 超取樣；同一個 tracer 輸出 RGB、第一個命中物件的 id、GT 深度（沿光線的歐氏距離 t*；無表面＝NaN）。
- **遮罩**（由 id 圖決定，不是人工畫）：`fg`＝第一個命中的物件 id ∈ {1,…,5}；`bg`＝其他所有像素（地面、遠方物件、天空）。報告時 PSNR 一律先**逐張**在遮罩內算 MSE → PSNR（MAX = 1），再對影像平均；遮罩內像素 < 50 的影像不納入該遮罩的平均（朝外視角幾乎沒有 `fg`），納入張數寫進 CSV 的 `n_images` 欄。
- 合成背景色：沿用論文做法〔facts §3.4「Background colors」〕：訓練時，每條光線沒擋住的剩餘透射率 (1 − Σw) 乘上從 [0,1]³ 隨機抽的 RGB；評估時用 (0.5, 0.5, 0.5)。對所有變體相同。

### 1.3 Field（所有實驗共用；刻意偏離論文）

- **`HashField`**（ep02 `nerf.py` 的 hash grid field，我們自己寫的版本）：L = 16、F = 2、**T = 2¹⁹**、N_min = 16、**N_max = 1024**、trilinear、density MLP 1×64 → 16 維、color MLP 2×64 吃 16 維加方向的 16 個球諧係數；density activation `trunc_exp`（網路輸出 log σ）；Adam lr 1e-2、betas (0.9, 0.99)、eps 1e-15、**學習率不衰減**。
- **輸入座標**：field 看到的是 [−1, 1]³ 內的座標 u；各實驗的座標映射不同，是實驗自變數（見 A）：(a) u = x / 1.5、(b) u = x / 64、(c) u = contract(x) / 2。
- **刻意偏離論文，上影片時要明講（每個實驗段落都掛一張內文寫「our choice, not the paper's」的小卡，來源標籤用 `Illustration`；只允許六種標籤）**：

| 項目 | 論文 | 本集 | 原因 |
|---|---|---|---|
| field 模型 | NeRF MLP 8 層 × 1024 hidden units；proposal MLP 4 層 × 256；IPE 輸入〔facts §6.1、§2〕 | 我們自己的 hash grid field（沿用 ep01 的概念）；**論文從未提到 hash encoding**〔facts §9.3〕，所以這是我們的選擇，不是論文的設定 | 論文規模（8×1024、250k iterations）遠超我們的預算 |
| proposal 網路 | 兩階段是否共用同一個 proposal MLP 沒寫〔facts §6.1〕 | **兩階段共用同一個 proposal field**（已定案的模型選擇，S3 不可改） | 求簡單、省參數 |
| 輸入 | 對 **Gaussian**（conical frustum）做 contraction 與 IPE〔facts Eq. 1、Eq. 8–9〕 | 只對**取樣點**（區間中點）做 contract；沒有 Gaussian、沒有 IPE、沒有 off-axis PE | hash grid 吃點；Eq. 9 只在實驗 D3 單獨驗證 |
| 訓練規模 | 250k iterations、batch 2¹⁴ = 16 384（【推定】單位是光線）、學習率 2e-3 → 2e-5 log-linear〔facts §6.1〕 | 見 §9：每個 run 8 000–10 000 步（hero 例外 20 000 步，見 §7）、**batch 4 096 條光線**、學習率不衰減（Adam 1e-2） | 單 run ≤ 約 10 分鐘 |
| 取樣數 | proposal 兩階段各 64、NeRF 32〔facts §6.1〕 | proposal 兩階段各 32、NeRF 16（×0.5，主設定）；另做 NeRF 32 的敏感度版本，見 B | 與 ep02 的 NeRF 64＋192 ×0.5 的比例一致 |
| 損失 | Charbonnier（ε = 0.001）〔facts §6.1〕 | **沿用論文**：Charbonnier、ε = 0.001（ep02 用 MSE，本集改了） | — |
| 資料 | 9 個真實場景（100–330 張，1.0–1.6 megapixels）〔facts §7.1〕 | 1 個合成場景（120 訓練 + 24 測試，256 × 256） | 我們有 GT 幾何與遮罩，能量 floater 與前景／背景 |
| 重採樣細節 | annealing（Eq. 18）、dilation（Eq. 19–20）、midpoint endpoints〔facts §3.4〕 | **只用 annealing（b = 10，B 的 (iii)(iii′)）**；不做 dilation、不做 midpoint endpoints 的邊界反射 | 求簡單；列為偏離 |
| 評測 | 三個指標 PSNR／SSIM／LPIPS | 只用 PSNR（含遮罩版）＋ 深度誤差 ＋ floater 指標 | 我們的主張只需要這些；不裝 LPIPS 網路 |
| 場景座標前處理 | COLMAP 位姿用 PCA 重新置中、縮到 [−1, 1]³〔facts §3.3〕 | 場景本來就置中、相機在半徑 0.9 球面上（落在半徑 1 的球內，與論文的目的一致） | 合成場景不需要 |
| 訓練隨機背景色 | 360 與 LLFF 資料集用〔facts §3.4〕 | 全部變體都用 | 見 §1.2 |
| t_n、t_f | 論文沒寫〔facts §13.2〕 | **t_n = 0.2、t_f = 1000**（我們的選擇，只用在 s-space 與有界變體） | 論文沒給，我們自訂 |

### 1.4 取樣、座標與渲染（三種座標映射）

- **(a) 小有界盒**：u = x/1.5；沿光線在 t 上等距（分層抽樣）取樣，範圍 [t_n, t_exit]，t_exit＝光線離開盒 [−1.5, 1.5]³ 的距離；盒外的內容完全不被表示（透射率剩下的部分用合成背景色補）。
- **(b) 巨大有界盒**：u = x/64；同上，盒 [−64, 64]³（涵蓋全部遠方物件：最遠物件到原點 35、半徑 5.25，合計 < 64）。天空與地面 64 以外的部分不被表示。
- **(c) contraction + disparity 間距**：u = contract(x)/2，contract 用 facts Eq. 10（**L2 範數**，【推定】，論文只寫 ‖x‖〔facts §3.2〕）；沿光線在 **s-space** 等距（分層抽樣），s ↔ t 用 facts Eq. 11 的 g(x) = 1/x：t = 1 / (s/t_f + (1 − s)/t_n)。
- 每種映射下，每個樣本的區間寬度用相鄰樣本的 t 差（NeRF Eq. 3 風格，最後一個區間到 t_exit 或 t_f）；權重 w_i = T_i·α_i〔facts Eq. 4〕；顏色 = Σ w_i c_i + (1 − Σ w_i)·背景色。
- 深度：沿用 ep02 的 `med` 定義（T 降到 0.5 的位置，區間內分段常數 σ 解析求解）為主、`exp`（區間中點的期望深度，另報除以 Σw 的 `expn`）為輔；深度誤差只算有 GT 表面且 `fg` 的像素（`fg_depth_*`），以及有 GT 表面的全部像素（`all_depth_*`，GT 距離 ≤ 1000）；誤差用**相對誤差** |t̂ − t*| / t*（因為遠處距離差好幾個數量級），另存絕對誤差。

### 1.5 Floater 指標（精確定義）

- **範圍**：測試影像中 GT 有表面（t* ≤ 1000）的所有像素的光線。
- **探針（probe）**：對每條這樣的光線，用**該 run 的最終模型**，只用 NeRF field（proposal 不參與），在該 run 的座標映射下取 **256 個等距樣本**（(a)(b) 在 t 上；(c) 在 s 上），算權重 w_i 與區間中點 t̄_i。
- **floater 質量**（`floater_front`）：F_r = Σ_i w_i · 𝟙[ t̄_i < t*_r − X(t*_r) ]，**X(t*) = max(0.03, 0.05·t*)**（scene unit；0.03 約為 R_obj 的 9%；距離大時改用 5% 的相對寬度）。也就是「落在 GT 表面前方、超過容許寬度的權重質量」；F_r ∈ [0, 1]，一條光線 F_r = 0.1 表示 10% 的光被表面前面的雲吸走。
- 指標 = 所有此類光線的 F_r 平均（`floater_front_mean`）；另存 90 百分位。
- **同時另報**（不用於判定）：`mass_behind`＝Σ w_i·𝟙[t̄_i > t* + X]（表面後方的洩漏）；`mass_near`＝|t̄_i − t*| ≤ X 的質量（命中表面本身的質量）。
- **天空光線**不納入 floater（沒有 GT 表面）；另報 `sky_mass_near`＝天空像素上落在 t̄ < 100 的權重總和平均（背景崩塌〔facts §5〕在我們場景的對應量，只報不判）。
- **每條光線的緊緻度（compactness）**：`dist15_mean`＝facts Eq. 15 在**該光線的探針權重**與 s-space 區間上的值的平均（s 依 g(x) = 1/x 正規化；(a)(b) 也在同一個 s-space 上算，才可互比）；`s_std_mean`＝權重 w_i 當機率（對 Σw 正規化）時，s̄_i 的加權標準差的平均。

### 1.6 損失與訓練（各實驗共用部分）

- 損失 ℒ = ℒ_recon（Charbonnier，ε = 0.001，只套在最終渲染）+ λ·ℒ_dist（Eq. 15，density 解讀，s-space）〔facts Eq. 16、§14.2〕+（有 proposal 時）Σ_k ℒ_prop（Eq. 12–13，**對 NeRF 的 (s, w) 做 stop-gradient**）。λ 見各實驗；沒特別說 λ = 0。
- ℒ_dist 與 ℒ_prop 用的 s 是 normalized ray distance；(a)(b) 沒有 proposal，所以只有 ℒ_dist 可用，且 A、B 的比較一律 λ = 0。
- **隨機種子**：seeds 0、1、2（報平均 ± 樣本標準差，n−1）；資料與子集固定，seed 只影響初始化與光線抽樣。
- **快取**：run 的快取鍵必須包含 `scene.py`、`field.py`、`render3.py` 與該 run 完整設定 JSON 的 sha256；設定相同的 run 只跑一次、各實驗共用（見 §9 的 run 清單：A(c)＝B(i)、B(iii)＝C(N=120, λ=0)）。
- **紀錄**：每個 run 的 `meta.json`：GPU、torch 版本、全部超參數、實際樣本數、參數量（encoding／MLP 分開）、`ms_per_step`、GPU 記憶體峰值、`train_wall_s`、各評估點的牆鐘。所有 CSV 由程式寫出；`summary.md` 由 `summarize.py` 從 CSV 與 JSON 產生，每個數字後附〔檔案｜欄位｜篩選〕（格式照 `s4/ep02/exp/summary.md`）。
- **輸出根目錄**：`s4/ep03/exp/`，各實驗一個子資料夾（A、B、C、D、E、hero）；原型放 `proto/`，只當預期值、不上畫面。
- **評估**：曲線上的逐步評估用 12 張固定測試視角（朝內 8、朝外 4；id 寫進 meta）；每個 run 的**最終評估**用全部 24 張。所有評估都用 stratified 關閉（u = 0.5 的中點樣本）。

## 2. 實驗 A：參數化（第 4、5 段）

**問題**：同一個 field、同樣的每光線取樣數，座標怎麼映射，決定背景和前景各拿到多少容量。

- **設定**（B(i) 與 (c) 是同一個 run）：三個變體，單階段、每光線 **S = 64** 個樣本、λ = 0、全部 120 張訓練影像、**10 000 步**、3 seeds。
  - (a) 小有界盒（§1.4）、(b) 巨大有界盒、(c) contraction + disparity 間距。
- **量**：
  - 逐 500 步（12 張測試視角）：`psnr_all`、`psnr_fg`、`psnr_bg`、`fg_depth_rel_med`（中位數相對誤差，`med` 定義）、`train_wall_s`。
  - 最終（24 張）：上述全部加 `fg_depth_rel_mean`、`all_depth_rel_med`、`floater_front_mean`（§1.5，順便報）、`ms_per_step`。
  - **每區域的 grid 容量使用**：訓練結束後取 2¹⁶ 條測試光線 × 256 個探針樣本；樣本依到原點的歐氏距離 r_x 分三區：`near`（r_x ≤ 1，即 contraction 不動的球內）、`mid`（1 < r_x ≤ 10）、`far`（r_x > 10）。權重承載樣本＝w_i ≥ 1e-3。每區報：`weight_share`（該區樣本的 Σw 占全部 Σw 的比例）、`cells_finest`（最細層 N_max = 1024 的格點 corner 中，被該區權重承載樣本的 trilinear 8 個 corner 碰到的**不重複格點數**）、`cells_per_unit_vol`（`cells_finest` / 該區在 u 空間中被光線穿過的體積的估計；程式算法寫進 README）。再報 `table_slots_touched_frac`＝全部 16 層中被任何權重承載樣本碰到的 hash 表列數占 L·T 的比例。
- **輸出**：
  - `A/curves.csv`：`variant,seed,step,train_wall_s,psnr_all,psnr_fg,psnr_bg,fg_depth_rel_med,n_images_fg`
  - `A/final.csv`：`variant,seed,steps,ms_per_step,psnr_all,psnr_fg,psnr_bg,fg_depth_rel_med,fg_depth_rel_mean,all_depth_rel_med,floater_front_mean,mass_behind,sky_mass_near,n_images_fg,n_images_bg`
  - `A/capacity.csv`：`variant,seed,region,weight_share,cells_finest,cells_per_unit_vol,table_slots_touched_frac`（`table_slots_touched_frac` 在 `region=all` 那列）
  - `A/recon/{variant}_view{id}.png`（seed 0；4 個固定測試視角：朝內 2、朝外 2，id 寫進 `A/meta.json`；同視角存 `gt_view{id}.png`）、`A/recon/{variant}_view{id}_depth.png`（`med`，與 GT 同色階）
  - `A/meta.json`
- **判定規則（在看到任何數字之前固定）**：令 per-seed 差
  - `bg_gain[s]` = psnr_bg(c, s) − max( psnr_bg(a, s), psnr_bg(b, s) )
  - `fg_delta[s]` = psnr_fg(c, s) − max( psnr_fg(a, s), psnr_fg(b, s) )

  （都用最終 24 張的值；fg 與 bg 各自對「該指標最好的有界變體」比。）
  - **寫進 `judgement.json` 的數值欄位**（`summarize.py` 由 `A/final.csv` 算出，未捨入）：`A.bg_gain_db_mean`＝mean_s `bg_gain[s]`；`A.bg_gain_db_per_seed`（三個值）；`A.bg_gain_db_min`＝三個 seed 的最小值；`A.fg_delta_db_mean`＝mean_s `fg_delta[s]`；`A.fg_delta_db_per_seed`；`A.fg_delta_db_min`；`A.fg_depth_ratio`＝mean_s fg_depth_rel_med(c) / min(a, b 各自的 mean_s)（分母為 0 → `A.fg_depth_ratio` = null、`A.fg_depth_ok` = null，旁白不提前景深度）。
  - **`A.verdict`（有序規則，由上而下第一個成立者即為值；最後一條是 fallback，所以每種情況恰好對應一個值）**：
    1. `"helps"`：`A.bg_gain_db_mean ≥ 1.0` 且 `A.bg_gain_db_min ≥ 1.0` 且 `A.fg_delta_db_mean ≥ −0.3` 且 `A.fg_delta_db_min ≥ −0.3`。
    2. `"worse"`：`A.bg_gain_db_mean ≤ −0.3`。
    3. `"partly"`：`A.bg_gain_db_mean ≥ 0.3`（且 1. 不成立）。
    4. `"does_not_hold"`：其餘（−0.3 < `A.bg_gain_db_mean` < 0.3）。
  - **`A.partly_reason`**（只在 verdict = `partly` 時填；**verdict ≠ `partly` 時 `A.partly_reason` 與 `A.partly_reason_primary` 一律為 `null`**；列出所有成立的條件，並依下列**優先順序**排序，`A.partly_reason_primary`＝排序後第一個，旁白只講 primary）：
    1. `bg_gain_below_1.0`：`A.bg_gain_db_mean < 1.0`；
    2. `bg_gain_not_every_seed`：`A.bg_gain_db_mean ≥ 1.0` 但 `A.bg_gain_db_min < 1.0`；
    3. `fg_loss_over_0.3`：`A.fg_delta_db_mean < −0.3`；
    4. `fg_loss_not_every_seed`：`A.fg_delta_db_mean ≥ −0.3` 但 `A.fg_delta_db_min < −0.3`。
    
    （1、2 互斥，3、4 互斥；`partly` 成立時 1–4 至少一個成立，因為否則會落在 `helps`。）
  - **`A.fg_depth_ok`**：`mean_s fg_depth_rel_med(c)` ≤ 1.25 × `min( mean_s fg_depth_rel_med(a), mean_s fg_depth_rel_med(b) )`（獨立於 `A.verdict`）。
  - **`A.cells_finest_near_ratio`（唯一定義）**＝**mean over seeds 的 `cells_finest(c, near)` ÷ mean over seeds 的 `cells_finest(b, near)`**（用平均的比值，不用比值的平均）；分母為 0 → null（`A.capacity_reading` 依其有序規則為 n/a）。
  - **`A.capacity_reading`（有序規則，由上而下第一個成立者）**：(1) `A.verdict ∈ {"worse", "does_not_hold"}` → `"n/a"`；(2) 任何一個 seed 的 `cells_finest(b, near)` = 0（分母為零，比值無意義）→ `"n/a"`（並在 `A.capacity_reading_note` 寫明原因）；(3) `A.cells_finest_near_ratio ≥ 2` → `"doubled"`（才可說「contraction 讓前景拿到的格點多出一倍以上」）；(4) 其餘 → `"not_doubled"`（只報數字、不說「多出」）。
  - `A.n_samples`＝每條光線的樣本數 S（單階段，取自 `A/meta.json`）；`A.steps`＝訓練步數、`A.batch_rays`＝每步光線數（皆取自 `A/meta.json`）。另有 `common.resolution`（影像邊長，像素，取自各 `meta.json`）。
  - 另報（不判定）：三個變體各自的 `psnr_all`、`ms_per_step`；(c) 相對 (a)(b) 的 `floater_front_mean`。
- **旁白如何分支**：第 4、5 段；`A.verdict` 四個值各一句、`A.partly_reason` 與 `A.fg_depth_ok` 調整措辭（見大綱第 5 段）。

## 3. 實驗 B：online distillation（第 6、7 段）

**問題**：用一個只預測 density、被 NeRF 權重監督的小 field（proposal）決定「樣本往哪裡放」，跟 NeRF 式 coarse+fine 比，是不是更快到同樣的品質。

- **座標與取樣**：全部用 (c)（contract + s-space）；λ = 0（隔離 proposal 的效果）；全部 120 張訓練影像；3 seeds；**10 000 步**；每 500 步在 12 張測試視角上評估。
- **四個變體**（「big field」＝完整的 `HashField`；每光線查詢數＝(cheap, big)）：
  - **(i) 單階段**：S = 64 個等距（s）分層樣本，一個 big field。(0, 64)。**與 A(c) 是同一個 run。**
  - **(ii) NeRF 式 coarse+fine**（照 ep02／NeRF，coarse 與 fine 是**兩個獨立的 big field**，損失兩項權重相同＝NeRF Eq. 6〔facts §9.1〕）：coarse 32 個等距（s）樣本；由 coarse 權重做 inverse-transform 抽 64 個 fine 樣本（s-space），fine field 在**排序後的 coarse+fine 共 96 個樣本**上評估。(0, 32 + 96 = 128)。對應 NeRF 的 64 + 192 = 256 的 ×0.5〔facts §6.1、§9.1〕。最終影像取 fine 的輸出。
  - **(iii) proposal + NeRF（主設定）**：論文 64／64／32〔facts §6.1〕×0.5：proposal 第 1 階段 32 個 s 等距樣本 → 第 2 階段 32 個由 ŵ⁰ 重採樣 → NeRF 階段 **16** 個由 ŵ¹ 重採樣。(64, 16)。proposal field＝**小的 density-only field**：hash grid（L = 8、F = 2、T = 2¹⁷、N_min = 16、N_max = 256）＋ density MLP 1×32 → 1，**沒有 color 分支**；兩個階段**共用同一個 proposal field**（論文兩階段是否共用沒寫；**這是已定案的模型選擇，不是算力設定，S3 不可改成兩個獨立的 proposal field**；列入 README 偏離與畫面的「our choice, not the paper's」卡）。損失加 Σ_{k=0,1} ℒ_prop（Eq. 12–13，對 NeRF 的 s, w 與 t 做 stop-gradient）；重採樣前套 annealing（Eq. 18，b = 10）〔facts §3.4〕；**不做 dilation**。
  - **(iii′) 敏感度**：同 (iii)，但 NeRF 階段 **32** 個樣本（proposal 仍 32／32）。(64, 32)。
- **量**：
  - 曲線：每 500 步的 `psnr_all`、`psnr_fg`、`psnr_bg`、`train_wall_s`。
  - `ms_per_step`（第 500–1500 步中位數）、參數量、GPU 記憶體峰值。
  - **Proposal 是否上包絡 NeRF 權重**（(iii)(iii′) 才有）：在 2 048 條訓練光線上，對 NeRF 階段的區間 (T_i, w_i) 與 proposal 第 k 階段（k = 0, 1）的 histogram 算 `bound`（facts Eq. 12），並算
    - `viol_mass_k` = Σ_i max(0, w_i − bound_k(T_i)) / Σ_i w_i（被低估的 NeRF 質量占比；分子分母都對同一批 2 048 條光線的全部區間合併加總，是「合併比例」不是逐光線平均；Σ_i w_i = 0 → 該 seed 記 null 並在 meta 註記）；
    - `viol_frac_k` = 在 w_i ≥ 1e-3 的區間裡，w_i > bound_k(T_i) + 1e-4 的區間比例。
    
    量測時點：訓練步數的 {4%, 20%, 100%}（預設 10 000 步時＝400、2 000、10 000 步；S3 若調步數一律按比例取，實際步數記在 `B/meta.json`）。
  - **等 PSNR 的加速倍數**、**等時間的 PSNR**：見判定規則。
  - 對照用（只當脈絡，不判定）：論文 Table 2 D 列（拿掉 proposal MLP）的時間倍率 18.89 / 7.09 = 2.664【自算】〔facts §8.4〕；Table 3（Blender）的 1.554／2.056【自算】〔facts §8.5〕。
- **輸出**：
  - `B/curves.csv`：`variant,seed,step,train_wall_s,psnr_all,psnr_fg,psnr_bg`
  - `B/final.csv`：`variant,seed,steps,ms_per_step,peak_mem_mb,params_big,params_cheap,psnr_all,psnr_fg,psnr_bg,n_queries_cheap,n_queries_big`
  - `B/speedup.csv`：`variant,seed,target_psnr_db,t_final_ii_s,t_reach_s,speedup,reached,psnr_at_equal_time_db,equal_time_diff_db`（`variant` ∈ {iii, iii_prime, i}；`i` 的 `reached` 只為完整，不進判定）
  - `B/violation.csv`：`variant,seed,step,stage_k,viol_mass,viol_frac`
  - `B/hist_ray.csv`：seed 0 的 (iii)，固定一條訓練光線（光線選擇規則：第 0 號訓練視角正中央像素；座標寫進 `B/meta.json`），步數為 `B.steps` 的 0%、4%、100%（預設 0、400、10 000）：`step,which,s_lo,s_hi,w`（`which` ∈ {nerf, prop0, prop1}；NeRF 與 proposal 的權重都存「機率密度」w / (s_hi − s_lo) 與原值兩欄）；供第 6 段畫我們自己的 Fig.-4 風格圖。
  - `B/recon/{variant}_view{id}.png`（seed 0，與 A 同 4 個視角）、`B/meta.json`
- **判定規則（固定）**：
  - 目標 PSNR：**速度判定全部只用 12 張固定曲線視角**：每個 seed 取 **(ii) 在最終步、在這 12 張曲線視角上的 `psnr_all`**＝`target_psnr_db[s]`（即 `B/curves.csv` 中 (ii) 最後一個評估點）；`t_final_ii_s[s]`＝(ii) 該 seed 的 `train_wall_s`（最終步）。（24 張的最終值只用於 `B.quality`，與速度判定不混用。）
  - `t_reach_s[s]`：(iii)（或 (iii′)）曲線（同樣是 12 張視角）上**第一個** `psnr_all` ≥ `target_psnr_db[s]` 的評估點的 `train_wall_s`；整條曲線都沒達到＝`reached = false`。
  - `speedup[s]` = `t_final_ii_s[s]` / `t_reach_s[s]`。曲線評估點不含第 0 步。**基線無效檢查（規則 0）**：分兩個子條件，**先判 0a；0a 成立時不再看 0b**。**子條件 0a（基線進步不足）**：若任一 seed 的 (ii) 在 12 張曲線視角上「最終步 `psnr_all` − 第一個評估點 `psnr_all`」< 1.0 dB，則 (iii) 與 (iii′) 所有 seed 的 `speedup` 都記 null，`B.speed_verdict` 與 `B.speed_verdict_prime` 都 = null，`B.speed_verdict_reason` 與 `B.speed_verdict_prime_reason` 都寫 `"baseline_not_trained"`。**子條件 0b（目標一開始就達到；僅在 0a 不成立時判）**：對某個變體 v ∈ {(iii), (iii′)}，若任一 seed 的 `t_reach_s[s]`（用 v 自己的曲線）等於 **v 自己**第一個評估點的 `train_wall_s`，則只有 v 的 `speedup` 記 null、只有 v 的判定（(iii)→`B.speed_verdict`，(iii′)→`B.speed_verdict_prime`）= null，對應的 reason 欄位寫 `"reached_at_first_eval"`；另一個變體不受影響。reason 逐判定決定：某判定若沒有被 0a 或其變體自己的 0b 設為 null，它的 reason 欄位為 null（包括 never_reaches 等非 null 判定）。未達到目標的 seed（`reached = false`）其 `speedup` 也記 null（由規則 1 處理）。（2026-12-03 S2 驗收後、任何 run 之前補完；原有門檻數值不變，新增的 1.0 dB 只用於判定基線是否有效。）
  - **寫進 `judgement.json` 的數值欄位**：`B.target_psnr_db`（三 seed）、`B.speedup_per_seed`、`B.speedup_mean`、`B.speedup_min`（`never_reaches` 時為 `null`；任一 seed 的 `speedup` 為 null 時 `B.speedup_mean`、`B.speedup_min` 也為 null）、`B.final_gap_db`、`B.equal_time_diff_db`、`B.viol_mass_1_final`、`B.viol_mass_1_early`（三 seed 平均；一律是 (iii) 主設定、第 2 階段）、`B.n_seeds_never_reached`（未追上目標 PSNR 的 seed 數）、`B.ms_per_step.{i,ii,iii,iii_prime}`（三 seed 的 `ms_per_step` 平均）、`B.steps`、`B.n_samples`（各變體的 cheap／big 樣本數，取自 `B/meta.json`）。
  - **`B.speed_verdict`（主設定 (iii)；有序規則，由上而下第一個成立者；最後一條是 fallback）**：
    0. `null`：規則 0 對 (iii) 成立（0a，或 0a 不成立時 (iii) 自己的 0b，見上）。
    1. `"never_reaches"`：任何一個 seed `reached = false`（旁白只報等時間的 PSNR 差，不報倍數）。
    2. `"faster"`：`B.speedup_mean ≥ 1.5` 且 `B.speedup_min ≥ 1.2`。
    3. `"somewhat_faster"`：`B.speedup_mean ≥ 1.1`。
    4. `"no_gain"`：其餘。
  - `B.speed_verdict_prime`（＋`B.speed_verdict_prime_reason`）：對 (iii′) 套同一有序規則 0–4（規則 0 依上面子條件 0a／0b 的寫法；`speedup_mean`／`speedup_min` 改用 (iii′) 的 per-seed speedup；敏感度，與主設定並列報告，不改變主判定）。
  - **`B.quality`**：`final_gap_db` = mean_s[ psnr_all(iii, 最終步) − psnr_all(ii, 最終步)（最終步＝`B.steps`；(iii) 指主設定，不含 (iii′)） ]；`"same"` 若 |final_gap_db| ≤ 0.3；`"iii_better"` 若 > 0.3；`"iii_worse"` 若 < −0.3。
  - `B.equal_time_diff_db` = mean_s[ psnr_all(iii, wall = t_final_ii_s[s]) − target_psnr_db[s] ]（(iii) 曲線在該牆鐘時間的線性內插；超出曲線範圍就取最後一點並標 `extrapolated`）。
  - **`B.bound_ok`**：(iii) 主設定的 `mean_s viol_mass_1`（第 2 階段、最終步）≤ 0.02。`B.bound_ok_early`：同一條件在 4% 進度步。兩者都報；旁白依此分支（見大綱第 6、7 段）。
  - `B.vs_single_pass`：(i) 與 (iii) 的最終 `psnr_all` 差（只報數字）。
  - **不判**：與論文的 2.664× 比大小；只在旁白說「論文自己的消融是另一組設定（論文九個場景中的單一 bicycle 場景、MLP）」。
- **旁白如何分支**：第 7 段；`B.speed_verdict`×`B.quality` 的組合各有一句（見大綱），`B.bound_ok` 決定第 6 段那句「the proposal does / does not stay above the NeRF weights」。

## 4. 實驗 C：distortion loss（第 8 段）

**問題**：ℒ_dist 是不是讓每條光線把權重壓進一個小地方，並因此減少 floater；在照片很少時更需要它嗎。

- **設定**：用 B 的 (iii) 主設定（contract + proposal + annealing），**λ ∈ {0, 0.01（論文）, 0.1}**；訓練影像張數 **N ∈ {10, 120}**；3 seeds；10 000 步；每 500 步在 12 張測試視角上評估。**N = 120, λ = 0 與 B(iii) 是同一個 run。** 共 6 個設定 × 3 seeds = 18 runs。
  - N = 10 的子集：對訓練相機的 6 維向量（位置，與單位視線方向乘 0.9 後串接）做 farthest-point sampling，從訓練視角 0 開始（規則寫進 meta，id 存 `C/views_10.json`）；至少含 2 個朝外視角，不足則由 FPS 序列後面補（規則寫進 meta）。
- **量**（最終 24 張）：`psnr_all`、`psnr_fg`、`psnr_bg`、`fg_depth_rel_med`、`floater_front_mean`、`floater_front_p90`、`mass_behind`、`sky_mass_near`、`dist15_mean`、`s_std_mean`（§1.5）。
- **輸出**：
  - `C/final.csv`：`n_views,lam,seed,psnr_all,psnr_fg,psnr_bg,fg_depth_rel_med,floater_front_mean,floater_front_p90,mass_behind,sky_mass_near,dist15_mean,s_std_mean`
  - `C/curves.csv`：`n_views,lam,seed,step,train_wall_s,psnr_all,psnr_fg,psnr_bg`
  - `C/ray_profiles.csv`：seed 0，每個 (N, λ) 在固定 3 條測試光線（`fg` 前景像素 1 條、地面遠處像素 1 條、有 GT 表面且前方出現過 floater 的像素 1 條——**第三條的選擇規則**：在 (N = 10, λ = 0) seed 0 的最終模型上，`floater_front` 最大的 `fg` 或 `bg` 像素；選定後座標存 `C/rays.json`）上的探針權重：`n_views,lam,ray,s_lo,s_hi,w,t_mid`
  - `C/recon/n{N}_lam{λ}_view{id}.png` 與 `_depth.png`（seed 0；4 個固定視角同 A；N = 10 另加 1 個 floater 最明顯的視角，選擇規則同上）、`C/views_10.json`、`C/rays.json`、`C/meta.json`
- **判定規則（固定；對每個 N ∈ {10, 120} 各算一次，鍵名 `C.N10.*`、`C.N120.*`）**：令 `F0[s]`、`F1[s]`、`F2[s]` 為 λ = 0、0.01、0.1 時 seed s 的 `floater_front_mean`；`rel1[s] = (F1[s] − F0[s]) / F0[s]`（**F0[s] = 0 時**：F1[s] = 0 則 `rel1[s] = 0`，F1[s] > 0 則 `rel1[s] = +1.0`；這樣的 seed 不計入「下降 ≥ 30% 的 seed」。若三個 seed 的平均 `F0_mean` < 0.01，下面第 1 條的 `not_testable` 先成立，不再看個別 seed）；`dpsnr1[s] = psnr_all(λ=0.01, s) − psnr_all(λ=0, s)`；`rel2`、`dpsnr2` 同理（λ = 0.1）。
  - **`C.Nxx.testable`**：`mean_s F0 ≥ 0.01`（平均每條光線有 1% 以上的質量在表面前方）；否則 `verdict = "not_testable"`（沒有 floater 可以被移除，旁白只報 F0 的數字）。
  - **寫進 `judgement.json` 的數值欄位**（每個 N 一組，鍵名 `C.N10.*`／`C.N120.*`）：`F0_mean`、`F1_mean`、`F2_mean`（三 seed 平均的 `floater_front_mean`）；`rel1_mean`、`rel1_per_seed`、`n_seeds_rel1_le_m30`（`rel1[s] ≤ −0.30` 的 seed 數）；`dpsnr1_mean`；`rel2_mean`、`rel2_per_seed`、`n_seeds_rel2_le_m30`（`rel2[s] ≤ −0.30` 的 seed 數，與 `n_seeds_rel1_le_m30` 同定義，F0[s] = 0 的處理同 `rel1`）、`dpsnr2_mean`；`dist15_ratio`＝mean_s dist15_mean(λ=0.01) ÷ mean_s dist15_mean(λ=0)（分母為 0 → null，`compact` = null）；`fg_depth_ratio`＝mean_s fg_depth_rel_med(λ=0.01) ÷ mean_s fg_depth_rel_med(λ=0)（分母為 0 → null，`fg_depth_worse` = null）；`steps`。
  - **`C.Nxx.verdict`（有序規則，由上而下第一個成立者；最後一條是 fallback；「大幅下降」對全部分支用同一個 seed 條件）**。令 `big_drop`＝`rel1_mean ≤ −0.30` 且 `n_seeds_rel1_le_m30 ≥ 2`：
    1. `"not_testable"`：`F0_mean < 0.01`（即 `testable = false`）。
    2. `"removes_and_improves"`：`big_drop` 且 `dpsnr1_mean > +0.3`。
    3. `"costs_quality"`：`big_drop` 且 `dpsnr1_mean < −0.3`。
    4. `"removes"`：`big_drop`（此時 |`dpsnr1_mean`| ≤ 0.3）。
    5. `"partly"`：`rel1_mean ≤ −0.10`（含「平均 ≤ −30% 但不足 2 個 seed」的情況）。
    6. `"no_effect"`：其餘（`rel1_mean > −0.10`，含 floater 變多）。
  - **`C.Nxx.lam01_verdict`**：同一組有序規則，改用 `rel2`、`dpsnr2`（λ = 0.1 對 0；`n_seeds_rel2_le_m30` 同定義）。
  - **`C.Nxx.monotone`**：`mean F0 > mean F1 > mean F2`。
  - **`C.Nxx.compact`**：`mean_s dist15_mean(λ=0.01) ≤ 0.8 × mean_s dist15_mean(λ=0)`（每條光線的緊緻度指標至少降 20%）。
  - **`C.Nxx.fg_depth_ratio`**：定義見上（只報；> 1.25 時 `fg_depth_worse = true`，旁白不得說 ℒ_dist 讓幾何「更好」）。
  - **主判定**：`C.primary = C.N10.verdict`（照片少是我們刻意挑起 floater 的設定）；`C.secondary = C.N120.verdict`。旁白兩者都報。
  - 論文脈絡（不判定）：Table 2 B 列拿掉 ℒ_dist，PSNR 24.41 對 24.37（+0.04 dB），論文說 floater 在 Fig. 5〔facts §8.4〕——所以「PSNR 幾乎不動、floater 變少」在論文裡就是預期的樣子；我們用 `dpsnr1` 與 `floater` 兩個指標分開判。
- **旁白如何分支**：第 8 段；`C.primary`×`C.secondary` 各一句（見大綱）。

## 5. 實驗 D：純計算（CPU，不訓練；第 4、5、6、8 段的畫面與數字）

全部固定 seed 0、numpy／PyTorch CPU、輸出在 `D/`；標「Computed」。

- **D1 contract 的映射**（第 4 段）：
  - 網格：x ∈ [−6, 6]²（z = 0 平面，29 × 29 條線）經 contract 後的座標；另一張半徑剖面表 `r → ‖contract‖`，r ∈ {0.25, 0.5, 1, 1.5, 2, 4, 10, 100, 1000}（再加 200 個對數間隔的點給畫曲線）。
  - 檢查三件事（【自算】，不是論文的數字）：(1) r ≤ 1 時 ‖contract(x)‖ = r（最大誤差）；(2) r > 1 時 2 − ‖contract(x)‖ = 1/r（最大絕對誤差）；(3) r = 1 處的 Jacobian：用 autodiff 在 r = 1 的內外各 1e-6 處算，與單位矩陣的差（Frobenius）；以及徑向導數 = 1/r²（解析式）的數值核對。（論文沒提到這點；我們導出：contract 在 r = 1 處一階連續。）
  - 輸出：`D/contract_grid.csv`（`ix,iy,x,y,cx,cy`）、`D/contract_profile.csv`（`r,contract_r,disparity_check_abs_err,identity_check_abs_err`）、`D/contract_checks.json`。
  - **判定** `D.contract_ok`：(1)(2) 的最大誤差 ≤ 1e-9（float64）**且** (3) 的差 ≤ 1e-5。
- **D2 s-space 與 t 的關係**（第 5 段）：
  - 用 t_n = 0.2、t_f = 1000（我們的值；論文沒給〔facts §13.2〕）。64 個等距 s（中點）→ t；並與「t 上等距 64 個點」比。報：`frac_t_le_1`、`frac_t_le_10`、`frac_t_le_100`（各自落在該距離內的樣本比例）、最大的 t、**視差間距的均勻度**＝max／min of (1/t_i − 1/t_{i+1})（應 = 1，核對 Eq. 11 的 g = 1/x）。D 的這些參數（64、t_n、t_f 等）是固定的計算設定，不屬於 §0 允許 S3 調整的算力設定。
  - 再報 s 等距 64 個點在「中央物件群區（t ∈ [0.55, 1.25]，軌道上相機到物件群的距離範圍）」落了幾個樣本、地面 10×R_obj 以外落幾個。
  - 輸出：`D/s_space.csv`（`mode,i,s,t,inv_t`；`mode` ∈ {s_linear_disparity, t_linear}）、`D/s_space_summary.json`。
  - **判定** `D.s_space`：`"disparity_uniform"` 若視差間距均勻度在 [0.999, 1.001]；否則 `"not_uniform"`（二選一，無其他值）。數值欄位 `D.s_space_uniformity`（均勻度）、`D.frac_t_le_1`、`D.frac_t_le_10`、`D.frac_t_le_100`（s 等距 64 點）與 `D.frac_t_le_1_tlinear`、`D.frac_t_le_10_tlinear`、`D.frac_t_le_100_tlinear`（t 等距對照）一併寫入 `judgement.json`。
- **D3 Kalman 式線性化 vs Monte-Carlo**（第 4 段）：
  - 對 Gaussian **x ~ N(μ, Σ)**（**我們自己的 Gaussian**：μ = r_μ · 單位向量（方向 (1,0,0) 與 (1,1,1)/√3 各一），Σ = diag(σ_ax², σ_r², σ_r²) 旋轉到以 μ 方向為軸；**不是 mip-NeRF 的 conical frustum 公式**——facts 沒收那條式子），相對大小 ε = σ_r / r_μ ∈ {0.01, 0.1, 0.3, 1.0}，σ_ax = 2σ_r，r_μ ∈ {0.5, 1.0, 2.0, 10.0, 100.0}。
  - 線性化：facts Eq. 8–9（Jacobian 用 autodiff）；Monte-Carlo：抽 10⁶ 個樣本過 contract，算經驗平均與共變異數（float64）。
  - 報每個 (r_μ, ε, 方向)：`mean_err = ‖m_lin − m_mc‖₂`、`cov_rel_err = ‖C_lin − C_mc‖_F / ‖C_mc‖_F`。
  - 輸出：`D/kalman.csv`（`r_mu,eps,dir,mean_err,cov_rel_err,mc_mean_x,mc_mean_y,mc_mean_z,lin_mean_x,lin_mean_y,lin_mean_z`）、`D/kalman_summary.json`。
  - **判定**：
    - `D.kalman_accurate_small`：所有 ε ≤ 0.1 的 case 的 `cov_rel_err` ≤ 0.05。
    - `D.kalman_visible_error_large`：ε = 1.0 的 case 裡，`cov_rel_err` 最大值 > 0.25。
    - `D.kalman_worst`：`cov_rel_err` 最大的 (r_μ, ε, dir)（旁白引用）。
  - 蒙特卡洛的標準誤差也報（`mean_err` 的雜訊底線，以 10 組各 10⁵ 的分組估計）；若 `mean_err` < 3 × 雜訊底線，旁白不可說「線性化有偏」。
- **D4 Eq. 15 與 Eq. 14 的數值核對**（第 8 段）：
  - 隨機 1 000 組 histogram：區間數 K 從 {3,…,16} 隨機、s 邊界＝排序的 U[0,1] 加端點 0 與 1、w = Dirichlet(1,…,1) 乘上總量 U(0.2, 1)（Σw ≤ 1）。
  - Eq. 15 直接算；Eq. 14 用兩種解讀、各以 4096 格中點法數值二重積分：**(密度解讀)** 區間內高度 = w_i / (s_{i+1} − s_i)；**(字面解讀)** 區間內高度 = w_i〔facts §14.2〕。
  - 報：密度解讀的 `max_rel_err`、`median_rel_err`（相對 Eq. 15）；字面解讀的 `median_rel_diff`；以及 facts §5 的 toy（s = [0, 1/4, 1/2, 1]、w = [0.2, 0.5, 0.3]）的三個值（應重現 0.2766667、約 0.2767、約 0.0318）。
  - 輸出：`D/eq15_check.csv`（`k,K,eq15,eq14_density,eq14_literal`）、`D/eq15_summary.json`。
  - **判定** `D.eq15_ok`：密度解讀的 `max_rel_err` ≤ 1e-3 **且** 字面解讀的 `median_rel_diff` > 0.1（兩種解讀確實不同）。toy 重現與 facts 是否一致另記 `D.eq15_toy_matches_facts`（|差| ≤ 1e-4）。
- **D5 Eq. 12–13 的玩具核對**（第 6 段）：
  - 用兩個 histogram 由「同一組點」與「只共用 16/20 點」生成（對應 facts §4.3 的 Fig. 10 設定；點與 bin 邊界由我們隨機產生），算 ℒ_prop（Eq. 13，bound 用 Eq. 12）。
  - 輸出：`D/prop_toy.json`（`loss_same_points`、`loss_16_of_20`、`n_trials`、重複 200 次的分布）。
  - **判定** `D.prop_toy_ok`：同一組點時 ℒ_prop 在 200 次中**全部** ≤ 1e-9；只共用 16/20 點時有 > 50% 的次數 ℒ_prop > 0。

## 6. 選做實驗 E：抗鋸齒（IPE vs 點 PE）（若預算允許才做；影片預設不放）

> 標「optional」。**若 §9 的核心時數用完前沒有跑完，影片不放，也不在旁白提起。** 決定做不做的時點：核心 A–D 與 hero 都完成後（寫在 README）。

- 設定：場景與 (a) 小有界盒座標；**field＝我們 ep02 的 `FreqField` 的縮小版**（位置 8 個頻率、4 層 × 128、第 3 層 skip、沒有 hash grid；因為 IPE 作用在 MLP 的位置編碼上）；兩個變體：**point PE**（NeRF 式）與 **IPE**（facts Eq. 1，Gaussian 取**我們自己的**近似：均值＝樣本區間中點，沿光線方差 = (Δt)²/12，垂直光線方差 = (ṙ·t̄)²/4，ṙ＝像素半徑 / focal；**不是 mip-NeRF 的 frustum 公式**）。8 000 步、λ = 0、單階段 S = 64、3 seeds。
- 評估：在 256、128、64 像素邊長（視角與相機位置相同，焦距等比縮小，ṙ 相應放大）渲染測試視角；GT 用同一個 ray tracer 以 4 × 4 超取樣渲染該解析度。量 `psnr_all`。
- 輸出：`E/final.csv`（`variant,seed,res,psnr_all`）、`E/recon/*.png`（seed 0，64 與 256）、`E/meta.json`。
- **判定** `E.verdict`（`gain[res]` = mean_s(psnr_all(IPE) − psnr_all(point))）：**有序規則，由上而下第一個成立者即為值**：(1) `"hurts"`：任何 `gain[res] ≤ −0.5`；(2) `"helps_at_low_res"`：`gain[64] ≥ 0.5` 且 `gain[64] − gain[256] ≥ 0.3`；(3) `"helps_everywhere"`：三個解析度的 `gain` 都 ≥ 0.5（且 (2) 不成立）；(4) `"no_difference"`：三個 |gain| < 0.5；(5) `"mixed"`（fallback）：其餘所有情況。每種情況恰好對應一個值。

## 7. hero：影片展示用（第 1 段；run 時間上限 ≤ 15 分鐘，為 §1.1 的明定例外）

- **設定**：同場景，但影像 **512 × 512**、訓練 120 張（同樣的相機，重新渲染 GT 成 512 解析度）；模型＝(c) + (iii) 主設定 + λ = 0.01（論文的完整設定縮小版）+ 其餘同 §1；**20 000 步**（算力內可調，記入 README）；seed 0。
- **輸出**：
  - `hero/turntable/rgb_{000..149}.png`、`depth_{000..149}.png`（`med`，色階記 `hero/meta.json`；GT 深度同色階 `gtdepth_*.png`）、`gt_{000..149}.png`：相機在半徑 0.9、仰角 20° 繞一圈 150 格、每格**朝內**；另一組 `hero/turntable_out/…`：相機在同位置但**朝外**繞一圈 150 格（看背景）。位姿存 `poses.json`，不在訓練或測試視角上；報兩組各 150 格的平均 PSNR。
  - （本集影片只有第 1 段用 hero；不另輸出訓練過程縮圖 `progress/` 與照片牆 `trainviews/`——大綱沒有用到。）
  - `hero/meta.json`：`test_psnr_db`、`turntable_psnr_db`、`turntable_out_psnr_db`、`train_wall_s`、`ms_per_step`、`steps`、`gpu`、`depth_vmin`、`depth_vmax` 與全部超參數。
- 所有 `meta.json` 的 GPU 欄一律是 `gpu`、torch 版本欄是 `torch`。

## 8. 事前定下的判定門檻彙整（2026-12-03，在任何 run 之前寫下；`summarize.py` 要印出每一項判定與所用數字，並寫入 `judgement.json`）

> `judgement.json` 的結構：頂層欄位 `generated`、`code_sha256`（`summarize.py`、`experiments.py`、`scene.py`、`field.py`、`render3.py`）、`complete`、`incomplete_reason`、`thresholds_fixed_on: "2026-12-03"`，其下 `A`、`B`、`C`、`D`、`E`（選做，未做則 `null`）。`null`＝無法判定（附 `*_reason`）。

| 鍵 | 值域 | 規則出處 |
|---|---|---|
| `A.verdict` | `helps`／`worse`／`partly`／`does_not_hold` | §2 有序規則（1 helps：bg 增益平均與最差 seed 都 ≥ 1.0 dB 且 fg 差平均與最差 seed 都 ≥ −0.3 dB；2 worse：bg 平均 ≤ −0.3；3 partly：bg 平均 ≥ 0.3；4 does_not_hold：fallback） |
| `A.bg_gain_db_mean`、`A.bg_gain_db_per_seed`、`A.bg_gain_db_min`、`A.fg_delta_db_mean`、`A.fg_delta_db_per_seed`、`A.fg_delta_db_min`、`A.fg_depth_ratio`、`A.steps`、`A.n_samples`、`A.batch_rays`、`A.cells_finest_near_ratio`（定義見 §2，唯一定義；`A.capacity_reading` 的規則見下一列） | 數值 | §2 的定義 |
| `A.partly_reason`、`A.partly_reason_primary` | 子集合與其優先順序第一項 | §2：優先序 bg_gain_below_1.0 > bg_gain_not_every_seed > fg_loss_over_0.3 > fg_loss_not_every_seed |
| `A.fg_depth_ok` | bool | §2：(c) 的 fg 相對深度誤差 ≤ 1.25 × 最佳有界變體 |
| `A.capacity_reading` | `n/a`／`doubled`／`not_doubled` | §2 有序規則：(1) verdict 為 worse／does_not_hold → n/a；(2) 任一 seed `cells_finest(b, near)` = 0 → n/a；(3) `A.cells_finest_near_ratio` ≥ 2 → doubled；(4) not_doubled。`A.cells_finest_near_ratio` 的唯一定義在 §2（平均的比值） |
| `B.speed_verdict`（＋`B.speed_verdict_reason`） | `never_reaches`／`faster`／`somewhat_faster`／`no_gain`；規則 0（先判 0a：任一 seed 的 (ii) 進步 < 1.0 dB → reason `baseline_not_trained`；0a 不成立時判 0b：任一 seed 的 (iii) t_reach_s 等於 (iii) 自己的第一個評估點 → reason `reached_at_first_eval`）成立時為 null，先於其他；未被規則 0 設為 null 時 reason 為 null | §3 有序規則（1 never_reaches：任一 seed 未達；2 faster：`B.speedup_mean` ≥ 1.5 且 `B.speedup_min` ≥ 1.2；3 somewhat_faster：mean ≥ 1.1；4 no_gain：fallback）；全部用 12 張曲線視角 |
| `B.speed_verdict_prime`（＋`B.speed_verdict_prime_reason`） | 同上（0a 成立時與主判定同為 null、reason `baseline_not_trained`；0a 不成立時 0b 看任一 seed 的 (iii′) t_reach_s 是否等於 (iii′) 自己的第一個評估點） | (iii′) 敏感度；§3 `B.speed_verdict_prime` 條 |
| `B.quality` | `same`／`iii_better`／`iii_worse` | §3：`B.final_gap_db`（24 張最終值）在 ±0.3 內／> 0.3／< −0.3（三者窮盡） |
| `B.n_seeds_never_reached`、`B.ms_per_step.{i,ii,iii,iii_prime}`（三 seed 的 `ms_per_step` 平均，取自 `B/final.csv`）、`B.target_psnr_db`、`B.speedup_per_seed`、`B.speedup_mean`、`B.speedup_min`、`B.final_gap_db`、`B.equal_time_diff_db`、`B.viol_mass_1_final`、`B.viol_mass_1_early`、`B.steps`、`B.n_samples.{i,ii,iii,iii_prime}.{cheap,big}`（各變體每光線的 cheap／big 查詢數；(ii) 的 `big` 是 coarse 與 fine 兩個網路的合計）、`B.n_samples.prop`、`B.n_samples.nerf`（(iii) 的 proposal 每階段與 NeRF 階段樣本數；皆取自 `B/meta.json`） | 數值 | §3 的定義 |
| `B.bound_ok`、`B.bound_ok_early` | bool | §3：`viol_mass_1` ≤ 0.02（最終步／4% 進度步） |
| `C.N10.testable`、`C.N120.testable` | bool | §4：`F0` 平均 ≥ 0.01 |
| `C.N10.verdict`、`C.N120.verdict` | `not_testable`／`removes_and_improves`／`costs_quality`／`removes`／`partly`／`no_effect` | §4 有序規則（big_drop＝平均相對變化 ≤ −30% 且至少 2/3 seeds ≤ −30%；1 not_testable；2 big_drop 且 ΔPSNR > +0.3；3 big_drop 且 ΔPSNR < −0.3；4 big_drop；5 partly：平均 ≤ −10%；6 no_effect：fallback） |
| `C.Nxx.F0_mean`、`F1_mean`、`F2_mean`、`rel1_mean`、`rel1_per_seed`、`n_seeds_rel1_le_m30`、`dpsnr1_mean`、`rel2_mean`、`rel2_per_seed`、`n_seeds_rel2_le_m30`、`dpsnr2_mean`、`dist15_ratio`、`fg_depth_ratio`、`steps` | 數值 | §4 的定義（F0[s] = 0 的 seed 處理見 §4 判定規則首段） |
| `common.resolution` | 數值（影像邊長，像素） | §2 的 A 欄位說明；取自 `meta.json` |
| `C.Nxx.lam01_verdict`（λ = 0.1） | 同上 | §4 |
| `C.Nxx.monotone` | bool | §4：F(0) > F(0.01) > F(0.1) |
| `C.Nxx.compact` | bool | §4：`dist15_mean` 降 ≥ 20% |
| `C.Nxx.fg_depth_worse` | bool | §4：比值 > 1.25 |
| `C.primary`／`C.secondary` | 同 verdict | §4 |
| `D.contract_ok`、`D.kalman_accurate_small`、`D.kalman_visible_error_large`、`D.eq15_ok`、`D.eq15_toy_matches_facts`、`D.prop_toy_ok` | bool（各自是單一條件，無第三值） | §5 |
| `D.s_space` | `disparity_uniform`／`not_uniform` | §5 D2 |
| `D.kalman_worst`、`D.kalman_cov_err_small_max`（ε ≤ 0.1 各 case `cov_rel_err` 最大值）、`D.kalman_cov_err_large_max`（ε = 1.0 的最大值）、`D.eq15_max_rel_err`、`D.eq15_literal_median_rel_diff`、`D.prop_toy_same_max_loss`（同一組點 200 次的最大 ℒ_prop）、`D.prop_toy_frac_positive_16of20`（共用 16/20 點時 ℒ_prop > 0 的比例）、`D.s_space_uniformity`、`D.frac_t_le_1`、`D.frac_t_le_10`、`D.frac_t_le_100`、`D.frac_t_le_1_tlinear`、`D.frac_t_le_10_tlinear`、`D.frac_t_le_100_tlinear` | 數值／描述 | §5 |
| `E.verdict`（選做） | `hurts`／`helps_at_low_res`／`helps_everywhere`／`no_difference`／`mixed` | §6 有序規則，`mixed` 是 fallback |

**顯示與比較（2026-12-03 增訂，判定門檻數值不變）**：(1) 判定一律用未捨入值，比較時容差 1e-9（|x − 門檻| ≤ 1e-9 視為等於門檻）；(2) 旁白與畫面顯示：dB 與倍率 2 位小數、百分比整數；若捨入後的顯示值碰到或越過該分支的門檻（如 partly 顯示成「1.00 dB」對 1 dB 門檻、「30%」對 30% 門檻），改顯示 3 位小數（百分比改 1 位小數）；(3) 句子裡的量一律以絕對值配合依正負號選的動詞（fell／rose、lower／higher、faster／slower）；捨入後為 0 時改說「about the same」；(4) 大綱的分支句是草稿，S4 依實際值定稿並交 verifier 逐句檢查。

**判定順序的通則**：凡標「有序規則」的鍵，一律由上而下、第一個成立者即為值，最後一條是 fallback，因此每種輸入恰好對應一個值（不重疊、不留空）；「平均」與「最差 seed」都用未捨入的值。`judgement.json` 中旁白要引用的每一個數值，都必須是上表列出的鍵（旁白不得引用表外的數字；表外的只在 `summary.md`，並附〔檔案｜欄位｜篩選〕）。

**補充固定規則**

1. **「在每個 seed 都成立」只比同 seed 的配對**（seed 影響初始化與光線抽樣，資料固定，所以同 seed 的 (a)(b)(c) 可配對）。
2. **「平均」＝三個 seed 的算術平均；± 是樣本標準差（n−1）**；標準差 > 差值的絕對值時，`summary.md` 在該列加註「差值在雜訊內」，旁白不得用「clearly」之類的字（只在 `verdict` 的判定條件成立時才用該分支的句子，不另加強度詞）。
3. **PSNR 的小數位**：判定用未捨入的值；旁白與畫面一律取 `summary.md` 的小數 2 位（dB）。
4. **旁白不講因果**：實驗只量到「A 變了 B 跟著變」；因為我們沒有做消去某一因素的對照（例如 contraction 與 disparity 間距同時改變），結論只說「這組設定一起」，不寫成「是 contraction 造成」。要分開講只能用論文自己的 Table 2 H、I 列（那是論文的設定，不是我們的）。
5. **事後補加的描述性指標**：格式同 ep02 SPEC 第 16 條；寫入時間、門檻與計算前後順序都要寫在這裡與 `README.md`，影片與 summary 標「事後補加」。

## 9. Run 清單與預期 GPU 時間（估計；實際以各 run 的 `meta.json` 取代）

估計基準：ep02 的 hash 模型在 4 096 光線／步、128 樣本時 26.5 ms／步〔`s4/ep02/exp/judgement.json`〕；每光線 big-field 查詢數減半時約 14 ms。評估（每 500 步、12 張 256 × 256）每次約 3 s，最終 24 張約 15 s。

| 實驗 | 設定數 × seeds | 每 run 步數 | 每步 ms（估） | 每 run 估計（含評估） | 小計 |
|---|---|---|---|---|---|
| A (a)(b) | 2 × 3 = 6 | 10 000 | 14 | 約 3.5 min | 約 21 min |
| A(c)＝B(i) | 1 × 3 = 3 | 10 000 | 14 | 約 3.5 min | 約 10 min |
| B (ii) | 1 × 3 = 3 | 10 000 | 30 | 約 7 min | 約 21 min |
| B (iii′) | 1 × 3 = 3 | 10 000 | 22 | 約 5.5 min | 約 17 min |
| C（含 B(iii)＝C(N=120, λ=0)） | 6 × 3 = 18 | 10 000 | 18 | 約 5 min（訓練約 4.5 min＋floater／capacity 探針約 0.5 min） | 約 90 min |
| hero（512²、20k 步＋300 格渲染） | 1 | 20 000 | 20 | 約 12 min | 約 12 min |
| D（CPU） | — | — | — | 約 10 min（不占 GPU） | — |
| **核心合計（GPU）** | 33 + 1 runs | | | | **約 171 min（約 2.9 小時）** |
| E（選做）| 2 × 3 = 6 | 8 000 | 12 | 約 3 min ＋ 多解析度評估 | 約 25 min |
| 原型與調參額度（S3） | — | — | — | — | ≤ 90 min |

- **含 E 約 3.3 小時；加原型額度上限約 4.8 小時**。單一 run 預期最長是 B (ii)（約 7 min），均 ≤ 10 min；**hero 為明定例外，上限 ≤ 15 min**（估計約 12 min）。若某個 run 的實測超過上限（一般 10 min、hero 15 min），依 §0 第 2 條調算力設定並記錄，不調門檻。
- **執行順序建議**：D（CPU）→ 原型（`proto/`，每個實驗各 1 seed 短跑，驗證程式與時間）→ A → B → C → hero → E（選做）。

## 10. 交付

- `scene.py`、`field.py`、`render3.py`、`experiments.py`（`--only A,B,C,D,E,hero`、`--fresh`、可續跑）、`summarize.py` → `summary.md` 與 `judgement.json`、`README.md`（重跑指令、各檔說明、與本規格不同或規格沒定而自行決定的地方逐條列出）、`test_ep03.py`（單元測試：contract 的值與 Jacobian、s ↔ t 互逆、Eq. 12–15 的小例子與 `facts §5` 的 toy 數字、floater 指標在人造權重上的值、`bound` 與 summed-area table 版本互相一致、遮罩與 id 圖一致）。
- `repro_check.py`：重跑 B(iii) seed 0 的前 1 000 步，與原紀錄比較 PSNR，容許差異量出來寫進 `repro_check.json`。
- 影片用的所有數字都必須能在 `summary.md` 找到並附〔檔案｜欄位｜篩選〕。

> 2026-12-03 S2 初稿。S3 實作時的更動只能列在 `README.md`「與 SPEC 不同之處」；本檔的門檻在任何 run 之後不改。

## 11. 2026-12-11 修正（amendment；唯一一次）

> **這一節是在看過正式結果之後才寫的，不是事前登記。** 寫入時間 2026-12-11 17:08；17:15 依獨立 verifier 第 1 輪意見修訂本節文字（防覆蓋機制的寫法、(ii) 診斷的措辭、2 500 與原型的關係、事後補加指標的鍵名與引用規則；改法本身沒有變）。兩個時間點修正版的 run 都一個還沒跑（`B_amend/`、`C_amend/` 不存在）。第 0–10 節的文字一個字都沒有改（修正前本檔 sha256 `48f4221c…ac33e`）；第 8 節的門檻、判定規則、judgement 鍵的定義全部照舊。依使用者 2026-12-11 的決定：只做這一次修正；修正版重跑出來的結果不論好壞都照登，不再做第二次更動。

### 11.1 為什麼修正：原主設定沒有訓練起來（實測）

- 原主設定 B(iii)（proposal 32／32、NeRF 階段 16 個樣本、λ = 0、annealing 的 γ 依總步數 10 000）三個 seed 的最終 `psnr_all`（24 張）＝13.24／13.09／15.09 dB（13.81 ± 1.11）〔`B/final.csv`〕；在 12 張曲線視角上第 500 步就是 14.25／14.24／15.88 dB、第 10 000 步 13.64／13.58／15.62 dB〔`B/curves.csv`〕，也就是從第一個評估點起就沒有進步。同一批 run 的 (iii′)（NeRF 階段 32 個樣本）是 31.08 ± 0.05 dB、(i) 單階段 23.16 ± 0.14 dB。
- 診斷（`diag/diag_prop16.py` → `diag/prop16.json`；每個設定只跑 1 500 步、seeds 0–2；README「事後觀察」5）：γ 依 10 000 步排程時第 100 步 γ ＝ 0.091，三個 seed 第 500 步 14.32／14.33／16.01 dB，測試光線上 t < 0.5 的權重質量 0.73／0.80／0.42；γ 改依 **2 500 步**排程（第 100 步 γ ＝ 0.292）時同樣的 seed 第 500 步 25.44／25.40／25.99 dB、第 1 500 步 27.75／28.08／27.73 dB，該質量約 0.01；完全不做 annealing（γ ≡ 1）第 500 步 25.85／26.19／25.57 dB。讀碼與數值檢查沒有找到程式錯誤。
- 連帶影響（原結果，全部保留）：`B.quality = iii_worse`、`B.bound_ok = false` 反映的是主設定沒訓練起來；C 的六個設定都建立在同一個主設定上（N = 120、λ = 0 就是 B(iii)；N = 10 三個 λ 全部約 13 dB；N = 120、λ = 0.01 的 seed 1 最終 24 張也只有 13.26 dB〔`C/final.csv`〕）。

### 11.2 改了什麼（只有一項）

- **annealing 的時程**：原本第 n 步用 γ = Eq. 18(r = (n − 1)/N_total)，N_total ＝ 該 run 的總步數。修正版改成 **r = min(n − 1, 2 500) / 2 500**（b = 10 不變），也就是 γ 在前 2 500 步走完、之後 γ ≡ 1。2 500 是固定步數（＝10 000 步的 25%），不隨總步數縮放。
- **適用範圍**：B 的 (iii) 與 (iii′)、C 的全部六個設定（C 用的是 (iii) 主設定）。這些 run 以修正版重新訓練，3 seeds；B(iii) 修正版＝C(N = 120, λ = 0) 修正版，只訓練一次。
- **沒有改的**：NeRF 階段樣本數（主設定仍是 16、(iii′) 仍是 32）、proposal 32／32、`PDF_FLOOR` 0.01、不做 dilation、λ 的三個值、N 的兩個值、10 000 步、batch、seeds、評估方式、所有量與輸出欄位；(i)、(ii)、A、D、E、hero 都不重跑、不更動（hero 仍是原時程、20 000 步的結果，影片與 description 要寫明 hero 用的是修正前的時程）。
- **為什麼選這個改法**（事後選擇，照實寫）：(1) 保留 16 個樣本，「更少的 big-field 查詢」這個比較才有意義；(2) 保留 annealing 這個論文元件，只改它的時程長度；(3) 2 500 步是診斷裡除了「不做 annealing」之外唯一量過的替代時程，而且它正是原型的訓練長度：原型（總步數 2 500，γ 依總步數）同一設定 seed 0 是 28.3 dB，正式 run 把總步數拉到 10 000 時連帶把 γ 的時程拉長了 4 倍。限制：這個選擇是看過診斷（只有 1 500 步）之後才定的，修正版沒有任何一個 run 跑到 10 000 步過；(iii′) 在原時程下本來就正常，重跑只是為了讓它和主設定仍然「只差 NeRF 階段樣本數」。

### 11.3 基準 (ii) 不動；速度判定事先就知道是 null

- (ii) coarse+fine 不修改、不重跑。它在 12 張曲線視角上「最終步 − 第一個評估點」的 `psnr_all` 是 seed 0：22.10 − 23.04 ＝ −0.94 dB；seed 1：25.71 − 25.24 ＝ +0.47 dB；seed 2：27.05 − 25.37 ＝ +1.68 dB〔`B/curves.csv`〕。seed 0、1 都 < 1.0 dB，所以規則 0a 成立。
- 因為 (ii) 的 run 直接沿用，**修正版的 `B.speed_verdict` 與 `B.speed_verdict_prime` 在重跑之前就確定仍是 null（reason `baseline_not_trained`）**；規則 0 不改。不修 (ii) 的理由：診斷（README「事後觀察」4；單一 seed、2 500 步）量到的是 coarse field 把權重堆在相機近處、fine 的樣本跟著 coarse 權重走時 test PSNR 下降，機制沒有完全釐清；我們沒有一個量過、又仍然算是「NeRF 式 coarse+fine」的改法；為了讓速度判定有值而去改基準，等於看著結果挑基準。
- `B.quality`（(iii) 對 (ii) 的最終 PSNR 差）、`B.equal_time_diff_db`、`B.bound_ok`、`B.vs_single_pass_db`（§3 的 `B.vs_single_pass`，程式裡的鍵名）與 C 的全部判定，用修正版的 run 依第 3、4 節原規則重算。

### 11.4 輸出與保留

- 原結果原封不動：`B/`、`C/`、`runs/` 既有的 run、`diag/`。修正版開跑前把 `summary.md`、`judgement.json` 逐位元組複製成 `summary.orig.md`、`judgement.orig.json`。
- 修正版輸出寫到 **`B_amend/`、`C_amend/`**，CSV 欄位與檔名同第 3、4 節；`B_amend/` 裡 (i)、(ii) 的列取自原 run（快取），(iii)、(iii′) 是修正版。run 的設定 JSON 多一個欄位 `anneal_steps: 2500`，原 run 的設定不得帶這個欄位（原快取鍵不變）。**防覆蓋**：run 的資料夾只由 run 名稱決定、快取鍵不符時程式會刪掉資料夾重訓，所以修正版 run 的名稱一律加後綴 `_an2500`（與原 run 不同資料夾）；開跑前先確認全部原 run 都命中快取（不會被重訓或刪除），確認不過就不跑。`scene.py`、`field.py`、`render3.py` 不得更動（否則原 run 的快取鍵失效）。
- 新的 `judgement.json`：`B`、`C` ＝ 用修正版資料依原規則算出的區塊；另加 `B_orig`、`C_orig` ＝ `judgement.orig.json` 的 `B`、`C` 原樣搬入；頂層加 `amendment: {"date": "2026-12-11", "spec_section": 11, "anneal_steps": 2500}` 與 `posthoc`（11.5）；`thresholds_fixed_on` 仍是 `"2026-12-03"`。`summary.md` 兩組都列，原結果那組標「修正前（原事前登記設定）」。
- `C_amend/rays.json` 的第三條光線依第 4 節原規則在修正版的 (N = 10, λ = 0) seed 0 模型上重選，N = 10 另加的那個「floater 最明顯的視角」同樣在修正版模型上重選；`C/views_10.json` 的子集沿用不重選。
- `repro_check.py` 對修正版 B(iii) seed 0 的前 1 000 步再做一次 → `repro_check_amend.json`。

### 11.5 事後補加的描述性指標（不是判定；依第 8 節補充固定規則 5）

寫入時間 2026-12-11 17:08（17:15 修訂鍵名），計算在修正版 run 之後；沒有門檻、不產生任何 verdict。放在 `judgement.json` 的**頂層鍵 `posthoc`**（不放進 `B` 區塊，與判定鍵分開）；同樣的紀錄在開始計算之前寫進 `README.md`。**引用規則（§8 通則的明定例外）**：旁白與畫面可以引用這兩個量，但每次都要標「事後補加／post-hoc」；`vs_single` 的比較對象是單階段 (i)、不是 (ii)，不得當作 `B.speed_verdict` 的替代，也不得用「proposal 比 coarse+fine 快 X 倍」這類句子。

- `posthoc.B_vs_single`：對 v ∈ {(iii), (iii′)}（修正版）與每個 seed s：目標＝(i) 在該 seed 最終步、12 張曲線視角上的 `psnr_all`；`t_reach`＝v 的曲線上第一個 ≥ 目標的評估點的 `train_wall_s`（沒達到＝null）；`ratio` ＝ (i) 該 seed 最終步的 `train_wall_s` ÷ `t_reach`。報逐 seed 的值、三個 seed 都有值時的平均（否則 null）、未達到的 seed 數、以及 `t_reach` 落在第一個評估點的 seed 數（此時 ratio 只是下界，旁白要說「at least」或不報倍數）。
- `posthoc.B_ii_gain_per_seed`：(ii) 每個 seed「最終步 − 第一個評估點」的 `psnr_all`（12 張），即 11.3 的三個數字，讓讀者看到規則 0a 是哪些 seed 觸發的。

### 11.6 執行與之後

- GPU：整個重跑是**一個程序**、run 依序執行（沿用 `torch.cuda.set_per_process_memory_fraction(0.55)` 的包裝），估計約 75 分鐘。
- 修正版若仍有 seed 沒訓練起來（或出現別的問題），照實寫進 `summary.md` 與影片，判定照規則走，不再改設定。
- 劇本（S4）與 description 必須交代：原事前登記的主設定失敗、失敗的數字、這次修正改了什麼、以及速度判定為什麼沒有值。
