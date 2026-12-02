# ep01 YouTube description (final draft)

> Source of each item: facts.md / outline.md / script.json / exp/README.md / exp/summary.md / exp/A/meta.json. Chapter times = first narration line of each segment in audio_voxD/timings.json (identical to audio/timings.json; checked against the first cue of each segment in out/ep01.en.srt), floored to the second; re-check against the assembled video before upload.

---

## English

How can a tiny neural network (two hidden layers of 64 neurons) memorize an enormous panoramic photo in minutes? The trick is a table placed in front of the network, with a design that looks like a bug: different positions collide in the same slot, and the Instant-NGP authors deliberately leave it that way. We build the multiresolution hash encoding step by step, then test on our own image why collisions do not ruin it.

Chapters
0:00 36.9 hours vs 2.5 minutes
0:39 Why an MLP cannot memorize an image
1:45 A grid of features, stacked in scales
3:01 Too many vertices: a fixed-size hash table
4:06 Collisions: why leaving them works
6:03 The whole pipeline as formulas
6:50 Results: our experiment and the paper's tasks
8:36 Limits
9:54 Wrap-up and next episode

Papers
- T. Müller, A. Evans, C. Schied, A. Keller. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. ACM Trans. Graph. 41(4), Article 102 (SIGGRAPH 2022). arXiv:2201.05989 (v2)
- ACORN (the earlier gigapixel method the paper compares against, 36.9 h): J. N. P. Martel, D. B. Lindell, C. Z. Lin, E. R. Chan, M. Monteiro, G. Wetzstein. ACORN: Adaptive Coordinate Networks for Neural Representation. ACM Trans. Graph. (SIGGRAPH) 2021 (as listed in the Instant-NGP references).
- NeRF, mip-NeRF and NSVF (Instant-NGP Table 2, p.10; values taken from the respective papers): B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, R. Ng. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. ECCV 2020. arXiv:2003.08934
- Next episode: the same NeRF paper (arXiv:2003.08934).

What is ours, what is the paper's
- Every paper figure and table in this video is redrawn; nothing is a screenshot. The photos and artworks in the paper carry their own third-party licenses, so we do not use them, not even redrawn.
- No official code was used (NVlabs/instant-ngp, NVIDIA Source Code License, non-commercial). All experiments run on our own pure-PyTorch code, written from the paper's equations, on a test image our own program draws.
- On-screen tags: "Paper" / "Redrawn from" = the paper's own text or numbers; "Our experiment" = our code and image; "Computed" = we computed it from the paper's or our numbers; "Illustration" = a diagram that explains an idea, not an experiment result.

Our experiment setup
- Image: our own test image, drawn by a script (fractal, English text, concentric circles and stripes, gradients, color blocks), 1024 × 1024.
- Hash encoding: L = 16 levels, F = 2, N_min = 16, N_max = 512, bilinear interpolation, table sizes T = 2^14 and 2^18 (also swept from 2^8 to 2^20); MLP with 2 hidden layers of 64 neurons.
- Optimizer for the hash encoding: Adam, lr 1e-2 (constant), betas (0.9, 0.99), eps 1e-15, L2 weight decay 1e-6 only on the MLP weight matrices. The other encodings use the best learning rate from a short search over {1e-2, 1e-3, 1e-4} (frequency encoding: 1e-3).
- 10,000 training steps for every method (the paper uses 31,000), batch of 2^16 random pixels (the paper uses 2^18), to fit our GPU time budget; NVIDIA GeForce RTX 5070 Ti, PyTorch 2.8.0.
- No skipping of table rows with zero gradient in Adam (a speed-up the paper describes), so our per-step times are not comparable with the paper's.
- 3 seeds per method; we report the mean (± sample standard deviation).
- The test plans were written down before running. Deviations and additions: the image is drawn by our own program rather than being a photo; the baselines' learning rates come from a short search; the batch size and step count above are the fallback the plan allowed to fit the GPU budget; the sigmoid on the network output is our own choice, as the paper does not state it for images; for the "two points colliding on several levels" count we report two definitions (including or excluding points in the same grid cell); we added a control run with no collisions (T = 2^20) for the loss-weighting experiment.

Correction
- This episode's ending says the next video rebuilds a scene from "a handful of photos"; NeRF uses 100 photos per synthetic scene (corrected at the start of the next episode).

Subtitles: English and Traditional Chinese.

---

## 繁體中文

一個只有兩層、每層 64 個神經元的小網路，怎麼能在幾分鐘內背下一張超大的全景照片？秘密是放在網路前面的一張表，它的設計看起來像 bug：不同位置的資料會撞進同一格，而 Instant-NGP 的作者刻意不處理。這集一步步搭出多解析度 hash encoding，再用我們自己的影像檢驗，為什麼碰撞沒有毀掉它。

章節
0:00 36.9 小時 vs 2.5 分鐘
0:39 為什麼 MLP 背不住一張圖
1:45 格子裡的特徵，再疊成多個尺度
3:01 格點太多：改用固定大小的 hash 表
4:06 碰撞：為什麼不處理也行
6:03 把整條管線寫成公式
6:50 結果：我們的實驗與論文的任務
8:36 限制
9:54 收尾與下集預告

論文與參考文獻：見上方英文段（書目照原文，不翻譯）。

哪些是我們的、哪些是論文的
- 片中所有論文圖表都是重畫的，沒有截圖。論文裡的照片與名畫各有第三方授權，我們連重畫都不用。
- 沒有使用任何官方程式碼（NVlabs/instant-ngp：NVIDIA Source Code License，限非商用）。所有實驗都用我們依論文公式自己寫的純 PyTorch 程式，影像也是我們的程式自己畫的。
- 畫面標籤：「Paper」「Redrawn from」＝論文原文或原數字；「Our experiment」＝我們的程式和影像跑出來的結果；「Computed」＝我們依論文或實驗數字算出來的；「Illustration」＝解說用的示意圖，不是實驗結果。

我們的實驗設定
- 影像：自製測試圖，由程式畫出（碎形、英文字、同心圓與條紋、漸層、色塊），1024 × 1024。
- Hash encoding：L = 16 層、F = 2、N_min = 16、N_max = 512，bilinear 內插，表大小 T = 2^14 與 2^18（另掃 2^8 到 2^20）；MLP 為 2 個隱藏層、每層 64 個神經元。
- Hash encoding 的 optimizer：Adam，lr 1e-2 固定，betas (0.9, 0.99)，eps 1e-15，L2 weight decay 1e-6 只加在 MLP 權重矩陣。其他 encoding 用 {1e-2, 1e-3, 1e-4} 短搜尋選出的最佳 lr（frequency encoding 是 1e-3）。
- 每個方法都訓練 10,000 步（論文 31,000 步），batch 為 2^16 個隨機像素（論文 2^18），以符合我們的 GPU 時間預算；GPU 為 NVIDIA GeForce RTX 5070 Ti，PyTorch 2.8.0。
- 沒有實作論文提到的「梯度為 0 的表格列跳過 Adam 更新」加速，所以我們的每步時間不能和論文比。
- 每個方法跑 3 個 seed，報平均（± 樣本標準差）。
- 測試方式在跑之前寫好。與規格不同或新增之處：影像是我們的程式畫的、不是照片；baseline 的 lr 由短搜尋決定；上述 batch 與步數是規格允許的備案（配合 GPU 預算）；網路輸出層的 sigmoid 是我們自己的選擇（論文沒寫影像的輸出層）；「兩點在多層同時碰撞」同時報兩種定義（含／不含落在同一格的點）；loss 加權實驗另外加了一組無碰撞（T = 2^20）的對照。

更正
- 本集結尾說下集要看它如何用「a handful of photos」（幾張照片）重建場景；NeRF 每個合成場景用的是 100 張照片（下一集開頭已更正）。

字幕：英文、繁體中文。
