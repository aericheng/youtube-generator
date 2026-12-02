# s4/ep02 正式實驗規格（NeRF：把 hash 表搬進 3D）

> 這份規格由主對話依原型結果（`proto/README.md`、`proto/bench.json`）訂定，是正式實驗與大綱「自製實驗規格」節的共同依據。
> 段號以 `../outline.md`（10 段版）為準。
> 影片上所有【自製實驗】的數字與畫面都必須來自這裡定義的輸出；旁白用的數字只從 `summary.md` 取。

## 共同設定

- **程式**：`scene.py`（自製解析式場景）、`nerf.py`（純 PyTorch；不使用也不參考 instant-ngp、tiny-cuda-nn、torch-ngp、nerf-pytorch、nerfstudio 的程式碼）。
- **資料**：400×400、訓練 100 張、測試 25 張（`scene.py` 固定 seed）；展示用另有 800×800。白背景。
- **render**：單階段 stratified sampling，預設每條光線 128 個樣本；NeRF Eq. 3 的離散 volume rendering；沒有 hierarchical sampling、沒有 occupancy grid（這兩點影片上要講明）。
- **hash 模型（預設）**：L = 16、F = 2、T = 2^19、N_min = 16、N_max = 512、8 個角點 trilinear、三個質數 1／2 654 435 761／805 459 861；density MLP 1×64 → 16 維；color MLP 2×64，吃 16 維＋方向的球諧 16 個係數；Adam lr 1e-2、betas (0.9, 0.99)、eps 1e-15。
- **freq 模型**：位置 10 個頻率、方向 4 個頻率；8×256、第 5 層後接回輸入；Adam lr 5e-4。
- **批量**：4096 條光線／步。**seeds**：0、1、2（報平均 ± 樣本標準差）；標明只跑 seed 0 的項目例外。
- **評估**：25 張測試視角整張渲染；PSNR（MAX = 1，白背景合成後；先算每張再平均）；深度誤差只算 GT 有表面的像素：|誤差| 平均、|誤差| 中位數、**帶號誤差中位數**（預測 − GT；負＝預測比較近）。
- **深度的兩種定義（2026-12-02 依獨立程式審查增訂；兩種都要報，欄位分開）**：
  - `exp`＝期望深度 E[t] = Σ w_i · t̄_i，t̄_i 取**區間中點**（原型用區間起點 t_i，在 128 樣本時有約 0.008 的定義誤差；起點版另存為 `exp_start` 供對照）。
  - `med`＝沿光線累積透射率 T 降到 0.5 的位置（區間內用分段常數 σ 解析求出，或線性內插；作法寫進 README）。審查員的診斷：hash 模型的 `med` 幾乎沒有偏移，`exp` 偏近是因為表面前方有一段權重尾巴。
  - 曲線上的逐步評估用訓練時的取樣數；每個 run 的**最終評估**另外用 512 個樣本再算一次（欄位加 `_s512`）。
  - |誤差| 平均另報一個**排除部分覆蓋像素**（GT alpha < 1）的版本（這些邊緣像素約占 1%，卻占 MAE 約 15%）。
- **快取**：run 的快取鍵必須包含 `nerf.py` 與 `scene.py` 的 sha256；正式實驗全部用新程式重跑，不沿用 `proto/` 的 run。
- **紀錄**：每個 run 的 `meta.json`（GPU、torch 版本、全部超參數、實際 N_l、參數量、每步 ms、GPU 記憶體峰值）。所有 CSV 由程式寫出；`summary.md` 由 `summarize.py` 從 CSV 產生，每個數字後附〔檔案｜欄位｜篩選〕（格式照 `s4/ep01/exp/summary.md`）。
- **輸出根目錄**：`s4/ep02/exp/`，各實驗一個子資料夾（A、B、C、D、E、F、hero）。原型的 `proto/` 保留不動。

## 實驗 A：encoding 對照（3D 版；第 5、8 段）

- **設定**：`hash_T19`（10 000 步）、`hash_T15`（10 000 步）、`freq_8x256`（20 000 步）。3 seeds。
- **量**：每 500 步的測試 PSNR、深度誤差三項、累計訓練 wall-clock（不含評估時間）；每步 ms；參數量（encoding／MLP 分開）。
- **輸出**：`A/curves.csv`（`method,seed,step,train_wall_s,psnr_db,exp_mae,exp_abs_med,exp_signed_med,med_mae,med_abs_med,med_signed_med`；`exp_*`／`med_*` 即共同設定的兩種深度定義，`mae`＝|誤差| 平均、`abs_med`＝|誤差| 中位數、`signed_med`＝帶號誤差中位數；B、F、hero 的深度欄位一律用同一套命名）、`A/summary.csv`（`method,enc_params,mlp_params,steps,ms_per_step_mean,final_psnr_mean,final_psnr_std,final_depth_mae_mean,final_depth_med_signed_mean`）、`A/meta.json`。
- **渲染圖**（seed 0；第 8 段並排用）：2 個固定測試視角（與 C1 相同），`hash_T19` 與 `freq_8x256` 在步數 {1000, 2000, 5000, 10000}（freq 另加 20000）的 RGB：`A/recon/{method}_view{id}_step{N}.png`；另存「相同訓練時間」的一對：freq 在最接近 hash_T19 跑完 10 000 步所花時間的那個評估點（步數寫進 `A/meta.json` 的 `equal_time`）。
- **衍生數字**（summarize.py 算）：freq 第一次達到 hash_T19 在第 1000／2000 步 PSNR 的步數與 wall-clock（seed 平均曲線；未達到就寫未達到）；相同 wall-clock（取 hash_T19 跑完 10 000 步的時間）下 freq 的 PSNR。

## 實驗 B：訓練影像張數（第 5、9 段）

- **設定**：hash_T19，訓練張數 N ∈ {3, 5, 8, 12, 16, 25, 50, 100}，子集用固定規則（對訓練相機做 farthest-point sampling，從 view 0 開始；規則寫進 meta，子集的 view id 存檔）。每組 5000 步，每 250 步評估。3 seeds（seed 只影響模型初始化與取樣，子集固定）。
- **量**：測試 PSNR 與深度誤差的**最終值**與**曲線上的最佳值及其步數**（看過擬合）；訓練影像本身的 PSNR（最終值，抽 3 張訓練視角整張渲染）。
- **輸出**：`B/curves.csv`（`n_views,seed,step,psnr_db,med_mae,med_abs_med,med_signed_med,exp_mae`）、`B/summary.csv`（`n_views,final_psnr_mean,final_psnr_std,best_psnr_mean,best_step_mean,final_med_abs_med_mean,final_med_mae_mean,train_psnr_mean`）、`B/views_{N}.json`、`B/recon/n{N}_view{id}_rgb.png` 與 `B/recon/n{N}_view{id}_depth.png`（seed 0、與 C1 相同的 2 個測試視角；深度用 `med` 定義、與 GT 同一色階）、`B/recon/n{N}_train{id}_rgb.png`（該子集裡的一張訓練視角，用來對照訓練視角與新視角的差別（結果未知，不預設））、`B/meta.json`。

## 實驗 C：沒有 3D 監督，幾何是怎麼長出來的（第 1、4、5 段）

對 `hash_T19` seed 0 的訓練過程（可與實驗 A 的 seed 0 共用同一個 run）：

- **C1 逐步快照**：步數 {0, 10, 30, 100, 300, 1000, 3000, 10000}，對 2 個固定測試視角存 RGB、深度圖（**`med` 定義**，與 GT 同一色階；影片上所有深度圖一律用 `med`）、累積不透明度；另存 GT 的 RGB 與深度。`C/snap/view{id}_step{N}_{rgb,depth,acc}.png`。
- **C2 密度切面**：同樣步數，在水平面（高度取穿過球心與方塊的那一層，寫進 meta）上 512×512 取樣 σ，存原始 `.npy` 與上色後的 PNG；另存 GT 佔據切面（由 `scene.py` 的解析幾何算，物體內＝1）。量化：把 σ 換成一個取樣間距的不透明度 α = 1 − exp(−σ·δ₀)（δ₀ = 預設取樣間距的平均值，寫進 meta）後，算 α > 0.5 與 GT 佔據的 IoU，以及「α > 0.5 的格子裡有多少比例在 GT 物體外且離表面超過 0.05」（漂浮雜點比例）。`C/slice/step{N}.npy`、`C/slice/step{N}.png`、`C/slice/gt.png`、`C/slice_metrics.csv`（`step,iou,floater_frac`）。
- **C3 單條光線的剖面**：選 3 個測試像素（方塊正面、球的輪廓邊緣附近、最細的柱子；像素座標寫進 `C/rays.json`），在最終模型上沿光線取 512 個等距樣本，存 `t, sigma, alpha, T, w, r, g, b` 與該像素的 GT 深度、GT 顏色、渲染顏色。`C/ray_{name}.csv`。另存同一像素在步數 {0, 100, 1000, 10000} 的 w 剖面（`C/ray_{name}_step{N}.csv`）。
  - `summarize.py` 另從 `C/ray_{name}.csv` 算出並寫進 summary.md：w 最大值的位置 − GT 深度、T = 0.5 的位置 − GT 深度、期望深度（`exp`）− GT 深度（每條光線各三個數）。
- **C4 深度誤差隨訓練**：直接取 `A/curves.csv` 的 hash_T19 三個 seed（影片用 `med_abs_med`）。
- `C/meta.json`：切面高度與範圍、δ₀、2 個測試視角的 id、快照步數、深度色階的上下限。

## 實驗 D：期望深度偏近——和取樣間距的關係（第 9 段）

原型觀察到帶號深度誤差中位數約 −0.016（128 樣本），且隨訓練時的取樣數改變。正式量一次：

- **設定**：hash_T19，訓練時每條光線取樣數 S ∈ {64, 128, 256}（4096 條光線不變），各 5000 步，3 seeds。評估一律用 512 個樣本（另存用訓練同樣取樣數評估的結果）。再加 `freq_8x256` S = 128、5000 步、3 seeds 當對照。
- **量**（評估取樣數 512 與 2048 各一次）：兩種深度定義（`exp`、`med`）各自的帶號誤差中位數與 |誤差| 中位數、測試 PSNR；每組的平均取樣間距 δ̄（所有訓練光線 (far − near)/S 的平均，程式算）；比值 `exp` 帶號誤差中位數 / δ̄；**表面前方的權重比例**＝有表面的像素上，落在 GT 深度前方超過 0.02 的權重總和 Σw 的平均（`front_mass`），另報前方超過 0.05 的版本。
- **排除「沒積滿」這個來源（2026-12-02 依大綱驗收增訂）**：`exp` 沒有除以累積不透明度 Σw；若 Σw < 1，白背景的剩餘透射率會讓 `exp` 偏近 (1 − Σw)·t。所以另報 `acc_med`（有表面像素上 Σw 的中位數）與 `expn_signed_med`（E[t] / Σw 的帶號誤差中位數）。只有 `expn` 也偏近時，才能把偏移歸給表面前方的權重尾巴。
- **輸出**：`D/bias.csv`（`model,train_samples,seed,eval_samples,psnr_db,exp_signed_med,exp_abs_med,expn_signed_med,acc_med,med_signed_med,med_abs_med,front_mass_002,front_mass_005,mean_delta,ratio_exp`；`model` 取值 `hash_T19`、`freq_8x256`）、`D/meta.json`。另存 seed 0 各組在 `C/rays.json` 那 3 條光線上的 w 剖面（2048 樣本，`D/ray_{name}_{model}_S{train_samples}.csv`），給動畫畫「表面前的尾巴」。
- **結論怎麼寫**：只報量到的關係（例如「期望深度偏近約 X，T = 0.5 的位置幾乎不偏；表面前方的權重占 Y%」），原因若沒有另外的證據就標【推定】。影片上說「期望深度偏近」，不說「表面偏近」。

## 實驗 E：3D 裡的碰撞——表面附近的格點真的主導梯度嗎（第 7 段）

Instant-NGP 對「不處理碰撞」的解釋是：碰撞的點裡，靠近表面的那個梯度大、會主導（p.5）。第一集在 2D 影像上看不太出來；這裡在 3D 場景量。

- **格點分類**（用 `scene.py` 的解析距離函數，對每個有 hash 的層）：`surface`＝格點到最近表面的距離 ≤ 該層一個格距；`empty`＝在所有物體外且距離 > 一個格距；`inside`＝在物體內且距離 > 一個格距。
- **E1 靜態統計**（T = 2^19 與 2^15）：每層三類格點的個數與比例、碰撞率（照第一集 C1 的定義）、以及「一個 surface 格點所在的列，同列其他格點中 empty／inside／surface 各占多少」。`E/vertex_classes.csv`（`log2T,level,N_l,is_dense,n_surface,n_empty,n_inside,collision_rate,mean_others_per_surface_slot,frac_others_empty,frac_others_inside,frac_others_surface`）。
- **E2 梯度歸屬**（T = 2^15 與 2^19，seed 0、1、2）：在訓練步數 {100, 1000, 5000} 附近各取 20 個連續的訓練 batch，對每個有 hash 的層，把每個樣本點對表格列的梯度貢獻（trilinear 權重 × 該點的 dL/d特徵 的 L2 範數）依「來自哪一類格點」累加。報：三類格點各自的梯度量級占比，對照它們的個數占比與「被取樣到的次數」占比（次數占比用來分辨「梯度大」是因為每次都大、還是只因為被取樣得多）。`E/grad_share.csv`（`log2T,seed,step,level,class,vertex_frac,visit_frac,grad_frac`）。
- **E3 同列對決**（T = 2^15）：在最細的三層，各隨機抽 2000 個同時含 surface 與 empty 格點的列，量同樣 20 個 batch 內來自 surface 格點的梯度占比（每列一個值）。`E/slot_duel.csv`（`seed,step,level,slot,n_surface,n_empty,surface_grad_frac`）；summary 報中位數與四分位。
- **結論怎麼寫**：量到什麼講什麼。論文的說法是關於「每個樣本的梯度量級」，所以 empty 格點要同時滿足 `grad_frac / vertex_frac` < 0.5 與 `grad_frac / visit_frac` < 0.5（判定門檻第 7 條的兩個比值），才說論文的說法在這個場景成立；只有前者成立時，照實說「梯度少是因為被取樣得少」。若早期（step 100）不成立、後期成立，就照實分階段講。（2026-12-02 釐清：原句只寫個數占比，與第 7 條「兩個比值結論不同時兩個都講」不一致，在看到數字前改成這樣。）
- **E3 上不上影片的門檻（看到數字前先定，2026-12-02）**：最細一層、step 5000、三個 seed 合併後，`surface_grad_frac` 的四分位範圍（Q1–Q3）整段在 0.5 的同一側才用 E3 的畫面；否則只報 E1、E2。summary.md 要印出 Q1、中位數、Q3。

## 實驗 F：拿掉方向輸入（第 6 段）

- **設定**：hash_T19，color MLP 不吃方向（只吃 16 維特徵），10 000 步，3 seeds；對照組用實驗 A 的 hash_T19。
- **量**：整張測試 PSNR；只算「球」所在像素（GT 物體 id）的 PSNR；只算其餘像素的 PSNR。
- **F 上不上影片的門檻（看到數字前先定）**：「球」區域的 PSNR 差（有方向 − 無方向，三個 seed 的平均）大於兩組樣本標準差中較大者的 2 倍，才放對照畫面；否則旁白只用一句話照實報差值，不放畫面。
- **輸出**：`F/viewdep.csv`（`variant,seed,region,psnr_db`；`variant` 取值 `with_dir`（＝實驗 A 的 hash_T19）、`no_dir`；`region` 取值 `all`、`sphere`、`rest`）、`F/recon/{variant}_view{id}.png`（seed 0；3 個測試視角＝C1 的 2 個視角＋1 個看得到球高光的視角，id 寫進 `F/meta.json`；**兩個 variant 都要在這 3 個視角渲染**，另存同視角的 GT `F/recon/gt_view{id}.png`）、`F/meta.json`。

## hero：影片展示用（第 1、5、8、10 段）

- **設定**：800×800 資料（100 張訓練），hash，T = 2^19、N_max 1024，其餘由實驗者在約 45 分鐘 GPU 預算內選（步數、光線數、取樣數），寫進 meta。seed 0。
- **輸出**：
  - `hero/turntable/rgb_{000..149}.png`、`depth_{000..149}.png`（深度用 `med` 定義，色階上下限寫進 `hero/meta.json`；GT 深度同色階另存 `gtdepth_{000..149}.png`）：仰角 25°、繞一圈 150 格、800×800（相機不在訓練或測試視角上；位姿存 `hero/turntable/poses.json`）。同樣 150 格的 **GT** 也用 `scene.py` 渲染一份（`gt_{000..149}.png`），並報 150 格的平均 PSNR。
  - `hero/progress/step{N}.png`：turntable 第 0 格在步數 {0, 10, 30, 100, 300, 1000, 3000, 最終} 的 RGB；最終那張檔名固定為 `final.png`（實際步數在 `hero/meta.json` 的 `steps`）。
  - `hero/trainviews/`：16 張訓練影像的縮圖（影片上的「輸入照片牆」）與它們的相機位置（`cameras.json`：位置、朝向、焦距，給 Manim 畫相機示意）。
  - `hero/meta.json`：欄位 `test_psnr_db`、`turntable_psnr_db`、`med_abs_med`、`exp_signed_med`、`train_wall_s`、`ms_per_step`、`steps`、`gpu`、`depth_vmin`、`depth_vmax`，加上全部超參數。
- 所有 `meta.json` 的 GPU 型號欄位名一律是 `gpu`，torch 版本是 `torch`。C3 的 GT 深度在 `C/rays.json` 的 `gt_depth` 欄；影片旁白用的 C3 數字取自 summary.md。

## 交付

- `run_all.py`（`--only A,B,…`、`--fresh`、可續跑：已完成的 run 跳過）、`summarize.py` → `summary.md`、`README.md` 更新（重跑指令、各檔說明、與本規格不同或規格沒定而自行決定的地方逐條列出）。
- `repro_check.py`：重跑 hash_T19 seed 0 的前 2000 步，與原紀錄比較 PSNR（因為關了決定性模式，容許差異要量出來並寫進 `repro_check.json`）。
- 單元測試（`test_nerf.py`）全過；新增功能（格點分類、梯度歸屬）要有測試：用一個人造的小例子驗證歸屬加總等於整體梯度量級。

## 事前定下的判定門檻（2026-12-02，在看到正式數字之前寫下；summarize.py 要印出每一項的判定與所用數字）

1. **E3 上不上畫面**：見實驗 E（最細一層、step 5000、三 seed 合併的 Q1–Q3 整段在 0.5 同一側）。
2. **F 上不上畫面**：見實驗 F（球區域 PSNR 差 > 兩組樣本標準差較大者的 2 倍）。
3. **E2 的「合併」算法**：先把所有有 hash 的層的原始量（格點個數、被取樣次數、梯度量級）各自加總，再算三類的占比；`E/grad_share.csv` 另加 `level=all` 的列。主圖用 T = 2^19（影片的預設模型）、step 5000；T = 2^15 當補充。
4. **E2 的步數對比何時升為主圖**：empty 類的 `grad_frac / vertex_frac`（`level=all`、三 seed 平均）在 step 100 與 step 5000 分別落在 0.5 的兩側時，才把「早期 vs 後期」畫成主圖；否則只用一句旁白帶過。
5. **實驗 B**：
   - 第 5 段「訓練照片擬合得好、新視角不好」的對照用哪個 n：預設 n = 3；若 n = 3 的訓練影像 PSNR（`train_psnr_mean`）比 n = 100 低超過 3 dB，改用滿足「不低於 3 dB」的最小 n。
   - 第 9 段能不能用「breaks」這類字眼：n = 3 與 n = 5 的最終測試 PSNR（三 seed 平均）都比 n = 100 低 10 dB 以上才用；否則照數字講。
   - 中間張數固定用 n = 12，不依結果挑。
6. **實驗 D**（都用評估 2048 樣本、hash_T19、訓練 S = 128 的那一組判定；其他組當趨勢）：
   - 「Σw 接近 1」：`acc_med` ≥ 0.99。
   - 「偏」：帶號偏移的三 seed 平均，其絕對值同時大於三 seed 樣本標準差的 2 倍、且大於 0.1 × `mean_delta`。
   - (a) 表面前方的權重尾巴：`expn` 偏、`med` 不偏、`acc_med` ≥ 0.99。(a′) 沒積滿：`exp` 偏但 `expn` 不偏。(b) 表面偏移（方向依帶號平均的正負號）：`med` 與 `expn` 都偏。(c) 其他或三 seed 方向不一致：只報數字、不講原因。
   - 「和取樣間距有關」：S = 64、128、256 三組的 `expn_signed_med` 絕對值隨 S 增加而單調變小（三 seed 平均）才這樣說。
7. **E2 的措辭門檻**（`level=all`、T = 2^19、step 5000、三 seed 平均；r = 某類的 `grad_frac / vertex_frac`）：r < 0.5 才說「遠低於它的個數占比」；0.5 ≤ r ≤ 2 說「和個數占比差不多」；r > 2 說「遠高於」。另外印出 `grad_frac / visit_frac`（每次被取樣到時的平均梯度量級之比），用同一組門檻描述，兩個比值的結論不同時兩個都講。
8. **E1 的跨層合計**：`frac_others_empty` 等三個比例的 `level=all` 值＝各有 hash 的層以 `n_surface` 加權的平均；summarize.py 印出。
9. **實驗 B 的過擬合措辭**：某個 n 的 `best_step_mean` ≤ 2500 且 `best_psnr_mean − final_psnr_mean` > 3 dB，才說「測試分數先升後降」；n 與 n = 100 的最終測試 PSNR 差 > 10 dB 說「大幅低於」，3–10 dB 說「明顯低於」，< 3 dB 說「接近」。
10. **實驗 C 的措辭**：不用「停滯」之類的字眼；只報 `C/slice_metrics.csv` 與 `A/curves.csv` 在指定步數的數值，以及「第一次進入最終值 ±10% 以內的評估步數」（summarize.py 算）。
11. **F 不過門檻時**：旁白只報差值與兩組標準差，不加「only」之類的評價字。
12. **畫面上的 T = 0.5 標記**一律用正式的 `med` 值（`summary.md` 的 C3 數字、`C/rays.json`、`D/bias.csv`），不從 csv 的 T 欄重新估。
13. **第 5、7 段的梯度說法（2026-12-02，大綱第二輪驗收後定案）**：我們的模型和 NGP 一樣，density MLP 輸出的是 log σ（`trunc_exp`）。對網路輸出 x_k = log σ_k 求導：∂Ĉ/∂x_k = σ_k δ_k [T_{k+1} c_k − Σ_{i>k} w_i c_i]，每個顏色通道的絕對值 ≤ σ_k δ_k T_{k+1} ≤ w_k【自算】。所以在這種參數化下，顏色與密度兩條路傳回每個樣本的梯度都被它的權重 w_k 壓住；這只是上界，實際占比仍以實驗 E2 的量測為準。實驗 E 的 `meta.json` 要記錄 density activation 的名稱與定義。
14. **初始密度的紀錄（供第 7 段的但書引用；不是判定）**：`E/meta.json` 另記 `sigma_init_min`、`sigma_init_max`、`sigma_init_mean`（seed 0 的 hash_T19 模型在初始化後、訓練前，於 [-1, 1]³ 內均勻取 10⁵ 個點的 σ）與 `acc_init_med`（訓練前，測試視角有表面像素上 Σw 的中位數）。
15. **講稿階段補定的三件事（2026-12-02，正式數字出來前）**：(a)「uniform fog」的說法只在 `sigma_init_max / sigma_init_min ≤ 1.1` 時使用（註：大綱驗收員已在 CPU 上自行量過一次初始 σ，約在 0.9999–1.0001，所以這條不是盲定的）；(b) 實驗 D 的 (b) 分支另要求 `med` 與 `expn` 的帶號平均同號，方向相反時歸到 (c)；(c) summary.md 的「判定」節要印出 step 100、1000、5000 三個步數各自的 r_v 與 r_s（empty 類，`level=all`、T = 2^19、三 seed 平均），供升級分支的旁白選詞。
16. **事後補加的描述性指標（2026-12-02 11:01 寫入——原稿誤記為 11:05，依本檔修改時間 11:01:25 更正；`C/slice_shell_metrics.csv` 是 11:02:32 才第一次算出，門檻確實寫在計算之前，主對話看過正式 run 的 `C/slice/step{100,1000,10000}.png` 與 `C/slice_metrics.csv` 之後才加；不是事前登記的判定，影片與 summary 都要標明是事後補加）**。看到的現象：最終切面只有物體輪廓附近有密度、內部大多是空的，所以對「實心 GT 佔據」算的 IoU 在 step 10000 只有 0.459。為了照實描述這件事，補一個只做描述的指標，寬度與門檻在計算前定下：
    - 用 `C/slice/gt.npy`（512×512，[-1, 1]²）把 GT 佔據像素分兩類：**shell**＝到 GT 邊界的距離 ≤ 0.05 場景單位（由 `scene.py` 的 SDF 判定：−0.05 ≤ SDF < 0）；**interior**＝SDF < −0.05。
    - 對 `C/slice_metrics.csv` 的每個步數，用與 `n_pred_occupied` 完全相同的「預測佔據」定義，算 `shell_recall`（shell 像素中被預測為佔據的比例）、`interior_recall`、`precision`（預測為佔據的像素中屬於 GT 佔據的比例）、`n_shell`、`n_interior`。輸出 `C/slice_shell_metrics.csv`（欄位 `step,shell_recall,interior_recall,precision,n_shell,n_interior`），summary.md 實驗 C 另列一張表並註明「事後補加」；`judgement.json` 加 `C_shell`：`{"shell_recall_final", "interior_recall_final", "precision_final", "hollow_wording_ok"}`。
    - **措辭門檻（算之前定）**：step 10000 的 `shell_recall` ≥ 0.8 且 `interior_recall` ≤ 0.5 且 `precision` ≥ 0.9 時（`hollow_wording_ok` = true），旁白才可以說「輪廓對上了、內部大多是空的」這類描述；否則只報 IoU 與這三個數字，不加描述。原因的說法（內部的權重接近 0 → 修正量受 w 限制）只能引用第 13 條的上界與實驗 E 的 inside 類實測占比，不可寫成已證明的因果。
