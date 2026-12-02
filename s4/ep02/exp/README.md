# s4/ep02 自製實驗（NeRF ＋ 3D 多解析度 hash encoding，純 PyTorch）

全部程式依論文公式自己寫：場景與 ground truth 是我們自己的解析式 ray tracer（`scene.py`），
NeRF 的光線取樣、volume rendering、3D hash encoding、球諧、frequency encoding、MLP 與訓練迴圈都在
`nerf.py`。沒有使用、下載或參考 instant-ngp、tiny-cuda-nn、torch-ngp、nerf-pytorch、nerfstudio
的程式碼；NeRF 的 Blender 資料集也沒有用。唯一的外部輸入是第一集我們自己畫的
`../../ep01/exp/input/poster.png`（貼在方塊側面）。

本檔前半是**正式實驗**（`SPEC.md` 的實驗 A–F 與 hero），後半保留**原型**（`proto/`）的說明與設計選擇。
旁白用的數字只從 `summary.md`（`summarize.py` 自動產生）取。

## 正式實驗：重跑指令

```bash
cd s4/ep02/exp                                   # 從 repo 根目錄
PY=../../../voice/.venv-voxcpm/Scripts/python.exe
$PY run_all.py                 # 全部：data → test → A → repro → C → B → D → hero → E → F → contact → summary
$PY run_all.py --only A        # 只跑某幾個實驗（逗號分隔：data,test,A,repro,C,B,D,hero,E,F,contact,summary）
$PY run_all.py --only B --fresh                         # B 的每個 run 都從頭重跑
$PY run_all.py --only A --runs hash_T19_s0,freq_8x256_s2  # 只重跑指定的 run，再重寫 A 的 CSV
$PY repro_check.py             # 重現性檢查（run_all 的 repro stage 也會跑）
$PY summarize.py               # 只重寫 summary.md 與 judgement.json（會先跑 cshell.py）
$PY cshell.py                  # SPEC 第 16 條：C2 切面的 shell／interior 召回率（純後處理，CPU）
$PY test_nerf.py               # 單元測試 → selftest.json
$PY run_all.py --smoke --out <暫存資料夾> --data-from .   # 程式煙霧測試：步數 ÷100、2 seeds、2 張測試圖
```

- **續跑**：每個 run 的快取鍵是它的完整設定（模型、訓練超參數、評估步數、checkpoint 步數、資料路徑）
  **加上 `nerf.py` 與 `scene.py` 的 sha256**。設定與程式都沒變的 run 直接沿用（log 印 `[cache]`），
  任一個檔案改了，下次跑到的 run 會自動重跑。每個 run 的 `result.json` 與各實驗的 `meta.json` 都記了
  跑的當下 `nerf.py`／`scene.py`／`attrib.py`／`experiments.py` 的 sha256（`code_sha256`），
  另外 `meta.json` 的 `code_sha256_now` 是寫 meta 當下的版本，兩者不同就表示該 run 是舊程式跑的。
- 實驗 E 的梯度歸屬另外以 `attrib.py` 的 sha256 判斷要不要重跑；實驗 D 的評估以來源 checkpoint 的完成時間與
  `nerf.py` 的 sha256 判斷要不要重算。
- 相依：C（快照、切面、光線剖面）讀 A 的 `hash_T19_s0` 在各步數存的 checkpoint；D 的 S = 128 那兩組讀
  A 在第 5000 步存的 checkpoint；F 的對照組是 A 的 `hash_T19`。所以 A 要先跑。
- 每完成一個 stage，`PROGRESS.md` 追加一行；log 在 `run_log.txt`。正式 run 都在背景執行、同時只有一個訓練程序。

## 正式實驗：檔案

| 路徑 | 內容 |
|---|---|
| `run_all.py` | 入口（見上）；各 stage 依序執行、失敗的 stage 記進 log 後繼續下一個 |
| `experiments.py` | 實驗 A–F、hero 的設定、run 清單、CSV／JSON／PNG 輸出 |
| `attrib.py` | 實驗 E：解析 SDF、格點分類、hash 列的類別計數、梯度歸屬累加器 |
| `nerf.py` | 模型、render、訓練、評估（原型的程式加上：兩種深度定義、512 樣本最終評估、checkpoint、梯度擷取、不吃方向的 color MLP） |
| `summarize.py` → `summary.md` | 旁白用數字，每個數字附〔檔案｜欄位｜篩選〕 |
| `cshell.py` → `C/slice_shell_metrics.csv`、`C/slice_shell_meta.json` | SPEC 第 16 條（事後補加的描述性指標） |
| `summarize.py` → `judgement.json` | 「判定」節的機器可讀版（動畫／講稿切分支用，不解析 markdown） |
| `repro_check.py` → `repro_check.json` | hash_T19 seed 0 前 2000 步重跑，與 A 的紀錄比較 |
| `contact.py` → `C/contact.jpg`、`B/contact.jpg`、`hero/contact.jpg` | 肉眼檢查用的拼貼（不產生任何數字） |
| `test_nerf.py` → `selftest.json` | 單元測試（原型 12 項＋正式實驗新增 9 項） |
| `data/`、`data800/` | `scene.py` 產生的 400×400 與 800×800 資料（與 `proto/data` 逐位元組相同，已用 sha256 抽查） |
| `A/curves.csv`、`A/summary.csv`、`A/meta.json`、`A/recon/` | 實驗 A |
| `B/curves.csv`、`B/summary.csv`、`B/views_{N}.json`、`B/recon/`、`B/meta.json` | 實驗 B |
| `C/snap/`、`C/slice/`、`C/slice_metrics.csv`、`C/rays.json`、`C/ray_*.csv`、`C/meta.json` | 實驗 C |
| `D/bias.csv`、`D/bias_extra.csv`、`D/ray_*.csv`、`D/evals/`、`D/meta.json` | 實驗 D（`bias_extra.csv`、`evals/` 是規格外的補充欄位與原始評估） |
| `E/vertex_classes.csv`、`E/grad_share.csv`、`E/slot_duel.csv`、`E/duel_slots.json`、`E/meta.json` | 實驗 E |
| `F/viewdep.csv`、`F/recon/`、`F/meta.json` | 實驗 F |
| `hero/turntable/`、`hero/progress/`、`hero/trainviews/`、`hero/meta.json` | hero |
| `<exp>/runs/<name>/` | 每個 run：`result.json`（設定、環境、程式雜湊、每個評估點的全部指標、`final_s512`）、`curve.csv`（訓練 loss）、`model.pt`、`ckpt_step{N}.pt`、`step{N}/`（固定視角的渲染與深度 `.npy`；最後一步另存 25 張測試 RGB） |
| `repro/runs/` | repro_check 的 run |
| `PROGRESS.md`、`run_log.txt` | 進度與 log |

PNG、`.npy`、`.pt` 依 repo 的 `.gitignore`（`*.npy`、`*.pt`）只有 `.npy`／`.pt` 不進版控；重跑即可產生。

## 深度的定義（2026-12-02 依獨立程式審查增訂）

每個評估都同時算下面幾種（`nerf.render_rays(..., extras=True)`、`nerf.evaluate(..., extras=True)`）。
誤差＝預測 − GT，只算 GT 深度有限（有表面）的像素；單位是場景長度（方塊邊長 2）。

| 名稱 | 定義 | 用在哪 |
|---|---|---|
| `exp` | Σ w_i (t_i + δ_i/2)：期望深度，每個樣本取它在 quadrature 裡代表的區間 [t_i, t_i + δ_i] 的中點 | A／B／D／F／hero 的 `exp_*` 欄位 |
| `med` | 透射率 T(t) 降到 0.5 的位置。σ 在每個區間 [t_i, t_i + δ_i] 視為常數（= σ_i，正是離散 volume rendering 的假設），所以 T(t) = T_i·exp(−σ_i (t − t_i))；在第一個 T_i > 0.5 ≥ T_{i+1} 的區間解出 t = t_i + ln(2 T_i)/σ_i（解析解，不內插）。T 一直沒降到 0.5（不透明度 < 0.5）的像素沒有 `med`，不列入 `med_*` 統計，比例記在 `med_valid_frac` | `med_*` 欄位；**所有影片用的深度圖**（C1、B/recon、hero turntable） |
| `exp_start` | Σ w_i t_i（原型的定義，區間起點） | 只在 D（`bias_extra.csv`）與 run 的 `result.json` 當對照 |
| `expn` | `exp` / Σ w_i：去掉「Σw < 1 時白背景的剩餘透射率把 `exp` 往相機拉 (1 − Σw)·t」這個來源 | D 的 `expn_signed_med`；同時報 `acc_med`（表面像素上 Σw 的中位數） |
| `norm` | Σ w_i t_i / Σ w_i（原型的版本，區間起點） | 只在 D 的 `bias_extra.csv` |
| `*_mae_cov1` | |誤差| 平均，只算 GT alpha = 1（像素被物體完全覆蓋）的表面像素：排除輪廓上部分覆蓋的像素（GT 深度只取像素中心光線、GT 顏色是 4×4 平均，兩者在這些像素不一致） | A／B／D |
| `front_mass_002`／`_005` | 有表面的像素上，區間中點 t_i + δ_i/2 落在 GT 深度前方超過 0.02／0.05 的權重總和 Σw，再對像素平均 | A（逐步）、D |

單元測試：已知答案的人造光線上三種定義與 float64 手算一致（誤差 < 2e-7）；分段常數 σ 的光線上，
顏色、不透明度與 `med` 和 Eq. 1 的解析積分一致（誤差 < 1e-7），`exp` 與精確的 ∫ t σ T dt 相差 5e-4（< δ/2）。

逐步曲線用訓練時的取樣數（128，D 的 64／256 例外）評估；每個 run 的最終模型另外用 512 個樣本再評估一次
（A：25 張整張，`result.json` 的 `final_s512`；B／D／F／hero：固定像素子集，`post_eval.json`，見下面 T3；
CSV 欄位 `*_s512*`）。D 另外用 2048 個樣本評估（像素子集）。

## 與 SPEC 不同、或規格沒定而自行決定的地方

（逐條；正式實驗跑完後若有增減，以本節為準）

**為了時間預算（2026-12-02 主對話指示；量測定義與判定門檻不變）**

T1. **實驗 A 照原規格**：每 500 步在全部 25 張測試視角評估；最終模型的 512 樣本評估也是 25 張整張（`final_s512`）。
T2. **實驗 B 的逐步曲線**改在固定的 8 張測試視角子集上、每 500 步評估一次（`eval_set = sub8`；子集＝C1 的 2 張固定視角
    ＋從它們出發、對測試相機方向做 farthest-point 取到 8 張，id 在 `B/meta.json` 的 `curve_test_views`）。
    每個 run 的**最終評估仍用全部 25 張**（`B/curves.csv` 在最後一步另有一列 `eval_set = all25`）。
    `B/summary.csv` 的 `final_*` 都是 25 張的值；`best_psnr_mean`、`best_step_mean` 來自子集曲線，
    `final_psnr_sub_mean` 是同一子集上的最終值——判定門檻第 9 條的「best − final」用這兩個（同一子集）比。
T3. **512／2048 樣本的評估**（B、D、F、hero 的 `_s512`，D 的 2048）改在固定的像素子集上算：跨 25 張測試視角，
    在所有 GT 有表面的像素中不重複抽 200 000 個，再依全體比例抽背景像素（`numpy.random.default_rng(12345)`；
    抽樣規則與張數記在各 run 的 `post_eval.json` 與 `D/meta.json` 的 `pixel_subset`）。像素子集只報深度指標，
    `D/bias.csv` 這些列的 `psnr_db` 留白、`eval_set = pixel_subset`；PSNR 一律用整張圖、訓練取樣數的評估。
    D 的「訓練 S」那一列仍是 25 張整張（`eval_set = all25`）。
T4. D、F、hero 本來就只有最終評估（沒有逐步曲線），所以 T2 不影響它們。
T5. 執行順序：A → repro → C → B → D → hero → E → F → contact → summary（E、F 排在最後）。

1. **欄位**：SPEC 列的欄位都在，而且順序在前；後面另加了補充欄位（例如 `exp_mae_cov1`、`med_valid_frac`、
   `front_mass_*`、`*_s512_*`、`n_seeds`）。`A/summary.csv` 的 `final_depth_mae_mean`、`final_depth_med_signed_mean`
   沿用 SPEC 的舊名，內容是 `exp` 定義；`med` 的對應值在 `final_med_*` 欄位。
2. **固定測試視角**（C1、A/B recon 共用 2 張）：box、球、最細柱子三者像素數（柱子 ×20 加權）取最小值最大的那張，
   再取方位角相差 ≥ 90° 的次佳一張（`experiments.fixed_views`，id 寫在 `A/meta.json`、`C/meta.json`）。
3. **C3 的 3 個像素**（`experiments.pick_rays`，規則寫在 `C/rays.json`）：都在第一張固定視角上；方塊＝5×5 鄰域都是方塊且
   完全覆蓋的像素中最靠近形心者；球的輪廓＝完全覆蓋、上下左右有非球像素、在球形心那一列的左側邊緣；
   最細柱子＝GT 覆蓋率最高的柱子像素中最靠近形心者。`C/ray_{name}.csv` 多了一欄 `delta`（δ_i），summary 用它算 `exp`。
4. **C2 切面高度** z = −0.10（球心 −0.08 與方塊中心 −0.12 之間，兩者都切到）；範圍 [−1, 1]²、512×512 取像素中心；
   PNG 是 α₀ = 1 − exp(−σ δ₀) 的 magma 色圖（列 0 = +y）。δ₀ 是所有訓練光線 (far − near)/128 的平均。
5. **深度圖的上色**：turbo 色圖，範圍＝該視角 GT 深度的最小～最大值（hero：150 格 GT 深度的總範圍），
   再依累積不透明度（GT 用覆蓋率 alpha）和白色混合——與原型 `report.depth_to_rgb` 同一個做法。
6. **實驗 B** 的 3 張「訓練影像 PSNR」視角＝farthest-point 順序的前 3 張（每個子集都包含）；
   `n{N}_train{id}_rgb.png` 用 view 0（每個子集都包含）。B 另存 `gt_view*_rgb/depth.png` 與 `gt_train*_rgb.png` 當參考。
7. **實驗 D 的 S = 128 兩組**（`hash_T19`、`freq_8x256`）不另外訓練，直接用實驗 A 同 seed 在第 5000 步存的 checkpoint
   （設定相同、學習率固定，所以第 5000 步的狀態就是一個 5000 步 run 的結果；差別只有 atomic 加總順序造成的
   run-to-run 誤差，大小見 `repro_check.json`）。S = 64／256 是 D 自己的 run（`D/runs/`）。
   每組都用訓練 S、512、2048 三種評估樣本數各評一次（`bias.csv` 一組三列）。
8. **實驗 E**：視窗是第 s ～ s+19 步的 20 個 batch（s = 100、1000、5000），E 的 run 因此訓練到第 5019 步、
   中途不做測試評估（它只量梯度）。`surface_grad_frac` 的分母是該列三類格點的梯度量級總和（含 inside）；
   20 個 batch 都沒有梯度的列留白。格點分類的 SDF 是各物體精確 SDF 的最小值，兩個物體相接或重疊處（方塊／球／柱子
   踩在地面上、橫桿穿過柱頂）的「inside 距離」只是近似。E 的 run 不做 512 樣本的最終評估（沒有測試評估）。
9. **實驗 F** 的區域 PSNR：每張測試圖對該區域像素的 MSE 算 PSNR，再對「該區域至少有一個像素」的視角平均；
   「球」＝GT id（像素中心光線）= 3，「其餘」含背景。`variant`＝`with_dir`（實驗 A 的 hash_T19）／`no_dir`。
   recon 的 3 個視角＝C1 的 2 個固定視角＋其餘測試視角中「GT 球像素 min(R,G,B) > 0.6（高光）」最多的一張；
   兩個 variant 都用 seed 0 的最終模型在這 3 個視角重新渲染（128 樣本），另存 GT。
10. **hero**：8192 光線 × 128 樣本、20 000 步、學習率固定、bf16（其餘同 hash 預設，N_max 1024）。
    turntable 的方位角起點在 0～2.4°之間以 0.1° 搜尋，取讓 150 格離所有訓練／測試相機最遠的那個（最小角距寫進 meta）。
    turntable 的 PSNR 用 8-bit PNG 對 8-bit GT（`scene.py`，4×4 超取樣）。
11. **所有 run 都開 `eval_extras`**（多算兩種深度與前方權重）：每次評估多約 5% 的時間，不影響 PSNR。
12. 煙霧測試模式（`--smoke`）只檢查程式能跑完，不產生任何影片用數字。
13. `E/grad_share.csv` 的 `level=all` 列：各 hash 層的格點數、取樣次數、梯度量級先加總再算三類占比（SPEC 判定門檻第 3 項）。
14. `hero/progress/` 最終那張存成 `final.png`（其餘 `step{N}.png`）。
15. `summary.md` 最後一節「判定」照 SPEC「事前定下的判定門檻」機械判定並印出所用數字；資料不足時印「無法判定」與原因。
    D 的「Σw 接近 1」用三 seed 的 `acc_med` 平均 ≥ 0.99；「三 seed 方向不一致」指判定所用的偏移欄位裡有 seed 的正負號和平均相反。
16. `E/meta.json` 的 `sigma_init_*`、`acc_init_med`（SPEC 判定門檻第 14 條）用實驗 A `hash_T19_s0` 存的 `ckpt_step0.pt`（初始化、訓練前）算：
    σ 取 [−1,1]³ 均勻 10⁵ 點（`numpy.random.default_rng(0)`），Σw 用 25 張測試視角、128 樣本、只算 GT 有表面的像素。
17. 判定門檻第 15 條（講稿階段補定）：(a) uniform fog＝`sigma_init_max / sigma_init_min ≤ 1.1`；(b) D 的 (b) 分支另要求
    `med` 與 `expn` 帶號平均同號，相反歸 (c)；(c)「判定」節印 step 100／1000／5000 的 r_v、r_s（T = 2^19、level=all、seed 平均）。
    D 的 (a′) 若 `exp` 平均為正（偏遠），summary 印成 (c) 並註明原始標籤；`judgement.json` 的 `D_branch` 存 `"c"`、
    `D_branch_raw` 存 `"a_prime"`、`D_note` 說明。
18. `summarize.py` 同時寫 `judgement.json`（機器可讀，和 summary.md「判定」節同一段程式算出；值為 null 表示無法判定，
    原因在對應的 `*_reason`）。`E2_class_100`／`E2_class_5000` 是 empty 類的兩個字母（r_v、r_s 各一：L < 0.5、M 0.5–2、
    H > 2），其他類別在 `E2_class_{step}_by_class`；`D_sign` 是判定所用偏移的正負號（−1＝預測偏近），(c) 為 null。
19. `repro_check.json` 由 07:47 啟動的那個 `run_all.py` 行程跑完（10:38–10:41，`nerf.py` sha256 與之後相同）；
    C 之後的 stage 是改完時間預算後重新啟動的行程跑的。
20. **事後補加**（SPEC 判定門檻第 16 條，主對話看過正式 run 的 C2 切面之後才加，不是事前登記）：`cshell.py` 讀 stage C 存的
    `C/slice/step*.npy`（σ）與 `gt.npy`，GT 佔據像素分 shell（−0.05 ≤ SDF < 0）與 interior（SDF < −0.05），
    SDF 用 `scene.py` 的物體參數（`attrib.scene_sdf`，與 stage C 產生 `gt.npy` 同一個函式，程式內檢查兩者一致）。
    「預測佔據」＝ α₀ = 1 − exp(−σ δ₀) > 0.5，即 σ > ln 2 / δ₀（δ₀ 見 `C/meta.json`），和 `slice_metrics.csv` 的
    `n_pred_occupied` 完全同一定義（程式逐步核對像素數相同）；定義與 σ 門檻寫進 `C/meta.json` 的
    `pred_occupied_definition` 與 `C/slice_shell_meta.json`。summarize 會先跑它；`run_all.py --only cshell` 也可單獨跑。

---

# 原型（`proto/`，2026-12-02；正式實驗不沿用它的 run）

## 一條指令重跑原型

```bash
cd s4/ep02/exp                                   # 從 repo 根目錄
PY=../../../voice/.venv-voxcpm/Scripts/python.exe
$PY scene.py --out proto/data --res 400 && $PY check_data.py --data proto/data      # 約 10 s
$PY nerf.py proto --fresh       # 約 50 分鐘（RTX 5070 Ti，2026-12-02 分段實跑合計）：自我測試 → 精度微基準 → 全部 run → 報表
```

`nerf.py proto` 依序做：`test_nerf.py`（→ `proto/selftest.json`）→ 精度微基準（→ `proto/precision_bench.json`）
→ 下表的所有 run（→ `proto/runs/<name>/`）→ `report.py`（→ `proto/bench.json`、`proto/contact.jpg`、
`proto/trainviews.jpg`、`proto/README.md`）。不加 `--fresh` 時，設定完全相同且已完成的 run 會直接重用；
只跑某幾個：`$PY nerf.py proto --only hash_main,freq_main`；只重做報表：`$PY report.py`。

800×800 版資料（只確認能產生，原型沒有拿來訓練）：
`$PY scene.py --out proto/data800 --res 800 && $PY check_data.py --data proto/data800`（渲染 22 s，320 MB）。

### 原型的 run（`nerf.py` 的 `proto_plan`）

| run | 內容 |
|---|---|
| `hash_main` | hash，T = 2^19，N_max = 512，4096 光線 × 128 取樣，10 000 步，在 500/1000/2000/3000/5000/10000 步評估 |
| `freq_main` | frequency encoding ＋ 8×256 MLP，同樣批量，5000 步 |
| `hash_b{B}_s{S}` | 光線批量 × 每光線取樣數：8192×64、2048×256、8192×128、4096×64，各 2000 步 |
| `hash_views{25,8,3}` | 只用 25／8／3 張訓練影像，3000 步（100 張的數字取 `hash_main` 第 3000 步） |
| `hash_repro2000` | 與 `hash_main` 完全相同（同 seed），只跑到 2000 步，用來量 run-to-run 差異 |
| `hash_T15` | T = 2^15，5000 步 |
| `hash_Nmax1024` | N_max = 1024，5000 步 |
| `hash_binquad` | 規格外：δ 改成固定 (far−near)/S，其餘同 `hash_main`，5000 步 |

`hash_main`、`freq_main`、`hash_binquad` 訓練完會再用每光線 64/128/256/512 個樣本重新評估最後的模型（不重訓），
寫到 `runs/<name>/eval_samples.json`。

## 檔案

| 路徑 | 內容 |
|---|---|
| `scene.py` | 場景定義（`SCENE`）、光線與球／旋轉方塊／有蓋圓柱的解析交點、Lambert＋環境光＋Blinn-Phong（只有球）、硬陰影、poster 的 mip 貼圖、相機取樣、輸出 |
| `check_data.py` | 深度與相機矩陣自洽檢查（見下）→ `proto/data/check.json` |
| `nerf.py` | 3D hash encoding、SH、frequency encoding、兩種 field、光線／AABB／volume rendering、訓練、評估、精度微基準、原型計畫 |
| `test_nerf.py` | 單元測試 → `proto/selftest.json` |
| `report.py` | 彙整 → `bench.json`、`contact.jpg`、`trainviews.jpg`、`proto/README.md` |
| `proto_notes.md` | 原型結果的手寫說明（`report.py` 會附在 `proto/README.md` 最後） |
| `proto/data/` | `train/` 與 `test/` 底下各有 `rgb/NNN.png`（白底合成）、`alpha/NNN.png`、`depth/NNN.npy`、`ids/NNN.png`，以及 `transforms.json`、`check.json` |
| `proto/runs/<name>/` | `result.json`（設定、每步 ms、記憶體、每個評估點的 PSNR／深度誤差）、`curve.csv`（每 100 步的訓練 loss）、`model.pt`、`step{N}/`（對照圖用的 3 個測試視角的渲染、`_depth.npy`、`_acc.npy`；最後一步另存 25 張測試渲染） |
| `proto/bench.json` | 全部量測（程式寫入） |
| `proto/contact.jpg`、`proto/trainviews.jpg` | 對照圖、訓練影像拼貼 |
| `proto/run_log.txt` | 每次執行的 log |

PNG、`.npy`、`.pt` 依 repo 的 `.gitignore` 不進版控；重跑即可產生。

## `transforms.json` 格式（`format: "s4ep02-v1"`）

```
W, H, focal (px), fov_deg, supersample
convention          文字說明（下面這段）
frames.train[k] / frames.test[k]:
    rgb, alpha, depth, ids   相對於 data 資料夾的路徑
    c2w                      4×4 camera-to-world，list of rows
    elevation_deg, azimuth_deg
train_subsets       {"25": [...], "8": [...], "3": [...]}  訓練子集的 train 索引
scene               場景所有物體的參數（check_data.py 直接用它算 SDF）
camera, seed, test_to_nearest_train_deg, render_seconds, ...
```

- 相機：c2w 的欄 = 相機的 right(+x)、up(+y)、back(+z)，相機朝 −z 看（OpenGL／Blender 慣例），世界 +z 朝上。
  像素（第 i 列、第 j 行）中心的相機座標方向 = ((j+0.5−W/2)/focal, −(i+0.5−H/2)/focal, −1)，再正規化。
- 深度：float32 [H,W]，像素中心光線（單位長方向）到第一個表面的距離 t；背景是 `inf`，mask = `isfinite(depth)`。
- alpha：4×4 子樣本中打到物體的比例；rgb：4×4 box filter，合成在白底上（就是 NeRF 的訓練目標）。
- ids：像素中心光線打到的物體 id（0 背景、1 地面、2 方塊、3 球、4–6 三根柱子由粗到細、7 橫桿）。

## 場景

- 場景在 [−1,1]³ 內。地面是半徑 0.95、厚 0.05 的圓盤，頂面在 z = −0.4，棋盤格邊長 0.19。
- 方塊：邊長 0.56，繞 z 轉 30°，四個側面貼 poster.png（mip pyramid＋三線性取樣，LOD 由光線足跡估計），頂面純橘色。
- 球：半徑 0.32、紅色、Blinn-Phong 高光（ks 0.6、shininess 60），唯一隨視角變色的物體。
- 細結構：三根直立細柱（半徑 0.035／0.022／0.012，高 0.8）加一根半徑 0.018 的橫桿。
- 一個方向光（指向光源 ∝ (−0.45, 0.55, 0.90)）＋環境光 0.35、漫射 0.65，硬陰影用 shadow ray。
- 相機：半徑 3.2 的球面上、仰角 15°–75° 的帶狀區域內按面積均勻取樣（`numpy.random.default_rng(0)`），
  前 100 個是訓練、後 25 個是測試；FOV 40°，看向原點。
- 訓練子集（25／8／3 張）：在 100 個訓練相機方向上做貪婪最遠點取樣（從第 0 張開始），寫進 `train_subsets`。

## 深度／相機自洽檢查（驗收條件 2）

`check_data.py` 不呼叫 ray tracer，只讀磁碟上的 `transforms.json`、`depth/*.npy`、`ids/*.png`：
每張圖隨機抽 200 個有表面的像素，用存下的 c2w 與焦距重建像素中心光線，反投影 p = o + depth·d，
再算「該像素 id 對應物體」的解析 SDF（球、旋轉方塊、有蓋圓柱的距離函數，和交點程式是不同的式子）。
深度正確時 |SDF| ≈ 0。另外檢查背景（depth = inf）與 id = 0 一致、所有點都在 [−1,1]³ 內。
400×400 資料的結果（`proto/data/check.json`，125 張 × 200 點 = 25 000 點）：

| 量 | 值 |
|---|---|
| 對自己物體的 \|SDF\| 平均／中位數 | 9.1e-7 ／ 1.5e-7 |
| 99 百分位／最大 | 1.8e-5 ／ 1.05e-4（最大值在最細的柱子，半徑 0.012） |
| 各物體最大 \|SDF\| | 地面 1.0e-6、方塊 5.9e-7、球 6.7e-6、柱子 3.8e-5／6.7e-5／1.05e-4、橫桿 7.1e-5 |
| 背景與 id 不一致的像素 | 0 |
| 反投影點落在 [−1,1]³ 外 | 0 |
| passed（門檻 \|SDF\| < 1e-3） | true |

800×800 版（`proto/data800/check.json`）同樣 passed，最大 1.1e-4。
細圓柱的誤差較大是 float32 解二次方程式的相消誤差（相對半徑約 1%，遠小於一個像素在場景中的寬度 ≈ 0.0058）。
（上表數字抄自 2026-12-02 產生的 `check.json`；重跑後以 json 為準。）

## 設計選擇（論文沒規定、或我們偏離規格的地方）

**場景與資料**

1. 光照是固定的（烘進影像）；只有球有 Blinn-Phong 高光，其他表面純 Lambert，所以「顏色隨視角變」只發生在球上。
2. GT 影像是 4×4 子像素平均（抗鋸齒），但深度與 id 只取像素中心那條光線；NeRF 訓練與評估也只用像素中心光線
   （沒有在像素內抖動）。邊緣像素因此天生有一點 GT／預測不一致，兩個模型同樣吃這個虧。
3. poster 用 mip pyramid（2×2 box 縮小）＋層間線性內插取樣，LOD 用「光線足跡 / √|cos θ|」估計；這是為了避免縮小時的
   摩爾紋，不是物理正確的濾波。
4. 測試相機與訓練相機來自同一個隨機分布（不同的抽樣），所以測試視角是「內插」而不是外插；
   最近訓練相機的角距離寫在 `transforms.json` 的 `test_to_nearest_train_deg`。
5. 8-bit PNG 是訓練目標，也是 PSNR 的 GT（量化誤差約 −59 dB，不影響結果）。

**NeRF 共用部分（`render_rays`、`train_run`）**

6. near／far = 光線與 [−1,1]³ 的交點（slab 法）；沒打到方塊的光線直接回傳白色。
7. 取樣：每條光線 S 個 stratified 樣本 t_i = near + (far−near)(i+u_i)/S，u_i ~ U[0,1)；評估時 u_i = 0.5（固定，不隨機）。
8. δ_i = t_{i+1} − t_i（NeRF Eq. 3 的定義）；最後一個樣本我們自己取 δ_S = far − t_S：場景有界、背景是白色，
   所以在方塊出口截斷，剩下的透射率合成白色。（2026-12-02 更正：舊版這裡寫「NeRF 原文最後一段是 1e10」，
   論文 PDF 沒有這個數字，已刪除。）
9. T_i 用 exp(−Σ_{j<i} σ_j δ_j) 計算，和 Π_{j<i}(1−α_j) 數學上相同（1−α_j = exp(−σ_j δ_j)），只是數值較穩。
10. 原型的期望深度 = Σ w_i t_i（區間**起點**，沒除以不透明度）；`bench.json` 另外記了除以不透明度的版本
    （`depth_norm_*`）與帶號誤差的中位數（`depth_signed_median`，負值 = 預測比較近）。正式實驗改用
    區間中點的 `exp` 與 T = 0.5 的 `med`，起點版改名 `exp_start` 只當對照（見前面「深度的定義」）。
11. 每步從「所有訓練影像的所有像素」均勻抽光線（可重複）。模型初始化用 `torch.manual_seed(seed)`，
    光線抽樣用另一個 generator（seed 10000+seed），評估不消耗任何亂數，所以多評估幾次不會改變訓練軌跡。
12. PSNR：每張測試圖各算 PSNR（MAX = 1，預測裁到 [0,1]，合成在白底），再取 25 張的平均。
    深度誤差：25 張圖所有 GT 有表面的像素合在一起算平均絕對誤差與中位數，單位是場景長度（方塊邊長 2）。
13. 學習率固定，沒有衰減（論文的衰減發生在 2 萬步之後，原型跑不到）。
14. 精度：兩個模型都用 `torch.autocast(bfloat16)`。hash 表與三線性內插是 fp32；MLP 的矩陣乘與輸出是 bf16——
    包括 density MLP 輸出的 σ pre-activation（2026-12-02 更正：舊版寫「σ 用 fp32」不精確）；trunc-exp 先把
    pre-activation 轉成 fp32 再取 exp，之後的 σ、volume rendering 與 loss 是 fp32。
    依據是 `proto/precision_bench.json`：hash 從 32.5 ms 降到 26.5 ms、freq 從 120 ms 降到 58 ms，300 步後的 loss 與 fp32 相近。
    `torch.compile` 沒用：這個 venv 沒有 triton（Windows），沒有為此裝套件。
15. 決定性：**沒有**開 `torch.use_deterministic_algorithms`。開了之後 hash 表梯度的 `index_add_` 會改走排序版，
    一步從約 33 ms 變成約 71 ms（4096×128，fp32）。代價是 atomic add 的加總順序不固定，同 seed 兩次訓練會有小差異；
    差異大小用 `hash_repro2000` 實測，寫在 `proto/README.md`。

**hash 模型（`HashGrid3D`、`HashField`）**

16. 座標正規化：x01 = (x+1)/2，再夾到 [0, 1−1e-6]（避免 x = 1 時 floor 落在最後一個格點之外）。
17. 每層 N_l = floor(N_min·b^l)，b = exp((ln N_max − ln N_min)/(L−1))；離整數 1e-6 以內就取整數（同第一集，
    讓最後一層剛好是 N_max）。L = 16、N_min = 16、N_max = 512 時 N_l = 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203,
    256, 322, 406, 512；T = 2^19 時前 7 層（(N+1)³ ≤ T）用 1:1 索引 x + y(N+1) + z(N+1)²，其餘用 Eq. 4 hash。
18. hash 的實作是「每軸先乘質數再 & (T−1)，轉 int32，再三軸 XOR」（2026-12-02 起 `corner_rows` 自己先把輸入夾到
    [0, 1−1e-6]，x = 1.0 不會再讓 1:1 層的列號跑進下一層；`test_nerf.py` 有測試），因為 T 是 2 的冪時這和
    (x·1 ⊕ y·2654435761 ⊕ z·805459861) mod 2^32 mod T 完全相等；`test_nerf.py` 對每個角點和純 Python 的 uint32 參考值逐一比對。
19. hash 表初始化 U(−1e-4, 1e-4)；MLP 用 Glorot uniform、bias 0（tiny-cuda-nn 的 MLP 沒有 bias，我們有）。
20. 密度 activation：trunc-exp，是我們自己的寫法：σ = exp(min(x, 15))，反傳的梯度 = exp(clamp(x, −15, 15))。
    用 exp 是因為不透明的表面在一個很短的取樣間距內就要讓 α 接近 1，σ 需要很大的動態範圍且必須為正；
    前向在 15 截斷（e^15 ≈ 3.3×10^6）避免 bf16／fp32 溢位；梯度也截斷，避免大 x 時梯度爆炸，
    同時 x > 15 時梯度仍是 e^15 而不是 0，參數不會卡死。兩個模型都用它（NeRF 原文用 ReLU；
    為了只比較 encoding，兩邊用同一個）。原型第一次就訓練成功，沒有需要換 activation。
21. density MLP 的 16 維輸出（含 σ 那一維的 pre-activation）全部接到 color MLP，另加 16 個 SH 係數（l = 0..3，
    實數 SH，含 Condon-Shortley 相位，常數由閉式公式算出；`test_nerf.py` 用精確求積驗證正交歸一）。方向用世界座標的單位向量。
22. Adam β = (0.9, 0.99)、ε = 1e-15、lr 1e-2 固定；weight decay 1e-6 只加在 density／color MLP 的權重矩陣（2 維參數；bias 與 hash 表都是 0）（同第一集）。
    實作是**一個** `torch.optim.Adam`、三個 param group（MLP 權重 wd = 1e-6／MLP bias wd = 0／hash 表 wd = 0），PyTorch Adam 的
    `weight_decay` 是把 wd·θ 加進梯度（L2，不是 AdamW 的解耦式）（`nerf.py` `make_optimizer`，`optimizer` 預設 `adam_split`）。
    沒做論文 §4「梯度為 0 的 hash 列跳過 Adam 更新」，也沒有 occupancy grid（空白區跳過取樣）——
    後者是 Instant-NGP 速度的主要來源之一，原型刻意不做，讓兩個模型用完全相同的取樣。

**freq 模型（`FreqField`）**

23. γ(p) = (p, sin(2^k π p), cos(2^k π p))，k = 0..9（位置，p ∈ [−1,1]³，63 維）與 k = 0..3（方向，27 維）。
    頻率的 π 與 [−1, 1] 的座標範圍都和 NeRF Eq. 4（p.7）一樣（見 `../facts.md` 第 4 節）。**偏離論文的地方**：
    論文的 γ 不含原始座標（位置 60 維、方向 24 維），我們把原始座標也接上去（63／27 維）；sin／cos 的排列順序
    也不同（論文交錯，我們先全部 sin 再全部 cos），這只是輸入的排列，對 MLP 等價。最高頻 2^9 π 的週期 = 2/512，
    剛好等於 N_max = 512 的格距。（2026-12-02 更正：舊版寫「NeRF 原文沒有 π、座標範圍不同」，兩點都錯。）
24. 8 層 × 256、ReLU；第 5 層的輸出接回 γ(x) 再進第 6 層（NeRF 論文圖 7 的 skip）；σ 只由位置決定；
    之後一層 256 維特徵（無 activation）接 γ(d) → 128 → RGB（sigmoid）。Glorot 初始化。
25. Adam 用 PyTorch 預設 β = (0.9, 0.999)、ε = 1e-8，lr 5e-4 固定，**沒有 weight decay**（全部參數一個 group，`optimizer = "adam"`）；
    單階段取樣（沒有 coarse／fine）。注意：freq run 的 `meta.json`／`result.json` 裡 `train.mlp_weight_decay = 1e-06`
    是從共用的 `TRAIN_DEFAULT` 繼承來、**沒有被使用**的欄位——`make_optimizer` 只有 `adam_split`（hash）分支讀它，
    `adam` 分支直接 `Adam(field.parameters(), lr, betas, eps)`，不設 weight decay（`nerf.py` `make_optimizer`）。
    兩個模型各自建一個 Adam（每個 run 一個 optimizer），差別只在 lr／β／ε 與 hash 那邊的 MLP 權重 weight decay。

**額外加的（規格外）**

26. `hash_binquad`：把 δ 改成固定的 (far−near)/S（每個樣本代表整個 stratum），其餘與 `hash_main` 相同、跑 5000 步，
    用來判斷深度誤差的系統性偏移是不是 NeRF δ 規則造成的。
27. `eval_samples.json`：同一個訓練好的模型，只改「評估時」每條光線的取樣數（64/128/256/512），
    用來分開「取樣求積誤差」與「學到的場本身的誤差」。


## 驗收後補記（2026-12-02 15:40，主對話）

- **A 的程式版本紀錄**：07:47 啟動的 run 一路跑完整個 A（到 10:38）。experiments.py 在 08:13 被改過，而 `code_hashes` 是在每個 run 開始時讀磁碟上的檔案算的。所以 `A/meta.json` 裡 hash_T19 s0／s1 記 84ab8e69…、s2 記 5dd950f6…，hash_T15 與 freq 記 1bd52000…（＝目前的檔案）；但後兩者實際執行的應該仍是 07:47 載入記憶體的那一版。nerf.py、scene.py 的雜湊各 run 都相同。舊版 experiments.py 已無法取得，兩版的差異無法查驗；影響範圍是來源紀錄，數字由獨立驗收從 CSV 重算過、全部一致。
- **summarize.py 15:40 改兩處措辭後重跑**：(1) 實驗 E 結論改成「step 5000 成立」並加一行「分階段」：step 100 的 empty 是 MM，論文說法早期不成立、後期成立（SPEC 實驗 E 要求分階段講）；(2) 相同訓練時間的 freq 步數由同一條內插算出寫進 summary（約第 4627 步→旁白「約 4,600 步」），judgement.json 多一欄 `A.equal_time.freq_8x256_step_at_same_wall`。其他所有判定與數值與 13:44 版完全相同（逐鍵比對）。
- **SPEC 第 16 條「先寫門檻、再計算」的時序**：summarize 會重跑 cshell，`C/slice_shell_metrics.csv` 的修改時間已被覆寫，SPEC.md 之後也被改過，現有檔案無法證明或否定先後。旁證只有 `cshell.py` 修改時間 11:02:23。判定結果是 `hollow_wording_ok` = false（較保守的一邊），影片畫面也寫明「band / inside split added after seeing this result」。
