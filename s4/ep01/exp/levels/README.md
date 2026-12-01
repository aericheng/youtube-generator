# levels/：只用前 k 層的示意圖

- 模型：實驗 A 的 `hash_T14`（T = 2^14、seed 0、訓練 10000 steps），**沒有重新訓練**。
- 做法：推論時把第 k+1 到第 16 層內插出來的 feature 乘以 0（歸零），前 k 層照常，再送進同一個 MLP。k ∈ {1, 2, 4, 8, 12, 16}；k = 16 就是完整模型。
- 注意：MLP 訓練時從來沒看過「後面幾層全是 0」的輸入，所以 k < 16 的圖只是「粗層大概記了什麼」的示意，不等於「只用 k 層訓練出來的模型」；顏色偏移或怪色塊是這個歸零操作造成的，不是 hash encoding 本身的品質。
- 檔案：`k{kk}.png` 整張、`k{kk}_crop.png`（小字框）、`k{kk}_crop2.png`（碎形框），框座標同 `A/crop.json`；`levels_psnr.csv` 是各 k 的整張 PSNR（欄位 k, finest_N_l_used, psnr_db）。
