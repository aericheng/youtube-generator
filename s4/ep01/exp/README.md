# s4/ep01 自製實驗（Instant-NGP 多解析度 hash encoding，純 PyTorch）

全部程式依論文公式自己寫（Eq. 1、3、4，§3 bilinear 內插，§4 訓練設定），沒有使用或參考
instant-ngp、tiny-cuda-nn、torch-ngp 的程式碼。規格見 `../outline.md` 的「自製實驗規格」。

## 一條指令重跑全部

```bash
cd s4/ep01/exp                                   # 從 repo 根目錄
PY=../../../voice/.venv-voxcpm/Scripts/python.exe
$PY run_all.py --fresh        # 約 40–45 分鐘（RTX 5070 Ti；2026-11-24 實測 run_all 2297 s，未含後加的 C3 對照約 2.5 分鐘），會先跑 test_hash.py
$PY repro_check.py            # 同 seed 重跑兩次的一致性檢查 -> repro_check.json
```

`run_all.py` 依序執行：產生測試圖（用預設圖時）→ `test_hash.py` → lr 搜尋 → 實驗 A → B → C1 → C2 → C3
→ levels → 寫 `image_source.md` → `summarize.py` 產生 `summary.md`。
訓練結果快取在 `_cache/runs/<設定雜湊>/`；不加 `--fresh` 時，設定完全相同的 run 直接重用
（例如 B 的 T = 2^14、2^18 就是 A 的 hash_T14、hash_T18 同一批 run）。

常用參數：`--steps 10000`、`--batch-log2 16`、`--seeds 0 1 2`（實驗 A）、`--seeds-bc 0 1 2`（B 與 C3）、
`--lr-search-steps 2000`、`--c2-pairs 1000000`、`--out <輸出資料夾>`。
單獨跑一段：`$PY experiments.py A`（stage 可為 `lrsearch A B C1 C2 C3 levels`），之後 `$PY summarize.py`。

## 換成使用者的照片

```bash
$PY run_all.py --image D:/photos/my_photo.png --out D:/somewhere/exp_photo --crop 400,300,128,128 --crop2 700,520,128,128
```

- 任何 RGB 影像都可以；N_max 自動取「影像寬度的一半」，N_l、各層 1:1／hash 分界都會重新算並寫進 meta。
  建議正方形（座標各自正規化到 [0,1]，非正方形也能跑，但格子會是長方形）。
- 放大框預設是依測試圖選的（小字區、碎形邊緣），換圖時請用 `--crop`、`--crop2`（像素 x0,y0,w,h）指定。
- `image_source.md` 會自動記錄檔案路徑與 sha256，來源／授權欄位請手動填。
- 影像的 sha256 是快取鍵的一部分，換圖不會誤用舊結果。

## 檔案

| 路徑 | 內容 |
|---|---|
| `make_poster.py` → `input/poster.png` | 程式畫的 1024² 測試圖（碎形、英文 64→8 px、zone plate 與條紋、漸層與幾何色塊；2026-11-26 起全英文，舊的中英混排版與其全部結果在 `../zh_version/exp/`，新舊數字對照見 `number-diff.md`） |
| `ngp.py` | encoding（hash／dense／frequency／none）、MLP、訓練迴圈、PSNR |
| `test_hash.py` | Eq. 4 的 uint32 語意單元測試（1000 個隨機格點 × 7 個 T × CPU/GPU，對純 Python 整數與 numpy uint32） |
| `experiments.py` | 各實驗 stage |
| `run_all.py`、`summarize.py`、`repro_check.py` | 總控、旁白數字摘要、重現性檢查 |
| `A/` | `curves.csv`、`summary.csv`、`lr_search.csv`、`lr_chosen.json`、`crop.json`、`meta.json`、`recon/` |
| `B/` | `sweep.csv`、`curves.csv`（額外）、`meta.json`、`recon/T{log2T}.png` 與 `_crop.png`、`_crop2.png` |
| `C/` | `collision_by_level.csv`、`slot_map_level{l}_T{log2T}_{hash_fn}.npy`、`pair_shared_levels*.csv`、`C2_meta.json`、`weighted_psnr.csv`、`slot_grad_share.csv`、`slot_grad_detail.csv`（額外）、`meta.json`、`recon/` |
| `levels/` | 只用前 k 層的示意圖，做法見 `levels/README.md` |
| `summary.md` | 旁白會唸的數字，每個數字標了來源檔與欄位（自動產生，勿手改） |
| `run_log.txt` | 每個 run 的 PSNR 與每步時間 |

### recon 檔名

- `A/recon/{method}_step{N}.png`（整張）、`_crop.png`（小字框）、`_crop2.png`（碎形框）；框座標在 `A/crop.json`。
  N ∈ {0, 10, 20, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000}（seed 0），
  另有 `{method}_stepfinal*.png`（= 最後一步）與 `gt*.png`（原圖）。
- method：`none_2x64`、`none_8x256`（不編碼）、`freq_8x256`（frequency）、`dense_single`（單一解析度 dense grid）、
  `dense_multi`（多解析度 dense、不 hash）、`hash_T14`、`hash_T18`。

### `slot_map_level{l}_T{log2T}_{hash_fn}.npy`

int32 陣列，形狀 (N_l+1, N_l+1)，`[y, x]` = 格點 (x, y) 在該層表格中的列號。
`hash_fn` = `xor_prime`（論文 Eq. 4）或 `linear`（對照組 `(x + y·(N_l+1)) mod T`）。1:1 層兩者相同。

## 和規格不同、或規格沒定而我們自己決定的地方

詳見各 `meta.json`；摘要：

- batch 2^16（規格 2^18）：2^18 時 8×256 MLP 每步 45 ms、hash 每步 15 ms，3 seeds 全部跑完超過 90 分鐘預算。
- 步數 10 000（論文 31 000），所有方法相同。
- 輸出層 sigmoid；MLP 權重 Glorot 初始化、bias 0；L2 正則以 Adam weight_decay = 1e-6 只加在 MLP 權重。
- Adam 沒有實作「梯度為 0 的 hash 列跳過 update」（論文 §4 的加速技巧）。
- 座標取像素中心 ((i+0.5)/W, (j+0.5)/H)，每步從全部像素均勻抽樣（可重複）。
- frequency encoding：每維 10 個頻率，x 先映到 [−1, 1]，sin/cos(2^k·π·x)，不含原始 xy。
- 單一解析度 dense grid：N = N_max，F = 5，使參數量接近 hash T = 2^18（若對齊 T = 2^14，F 只能是 1，
  等於每個位置只有 1 個數字，MLP 只能畫出一條顏色曲線，不公平）。
- lr：hash 用論文的 1e-2；其餘 5 種 baseline 各做一次 {1e-2, 1e-3, 1e-4} 搜尋（seed 0、2000 步），取最好的。
- 1024² 影像、N_max = 512 時，(N_l+1)² 最大 263 169 < 2^20，所以 T = 2^20 每層都是 1:1，結構等同 `dense_multi`。
- C2 的「同時撞號」有兩種定義：字面定義（規格；包含兩點落在同一格的情況）與排除同一格的「真碰撞」，兩者都輸出。
- C3 梯度紀錄每 10 步一次，定義見 `C/meta.json` 的 `probe.definition`。
- C3 額外對照（規格外）：同樣兩種權重套在 T = 2^20（每層 1:1、沒有碰撞）上，結果在
  `C/weighted_psnr_control_T20_dense.csv`，用來區分「碰撞時重要樣本主導」與「共用 MLP 被權重拉走」兩種效果。
- frequency encoding（lr 1e-3）訓練過程 PSNR 會上下跳（seed 0 在第 9000 步 31.7 dB、最後一步掉到 27.4 dB），
  `summary.md` 另列每個 seed 曲線上的最高值供參考；規格的「最終 PSNR」仍取最後一步。
