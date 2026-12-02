# ep02 YouTube description (final draft)

> Source of each item: description.draft.md (checked against facts.md / exp/README.md / nerf.py). Chapter times = first narration line of each segment in audio/timings.json; re-check against the assembled video before upload.

---

## English

How does NeRF turn 100 photos into a 3D scene, when nothing in its loss ever mentions 3D? We build volume rendering from one ray, move last episode's hash table into 3D, and test the Instant-NGP paper's claim that surfaces dominate the hash collisions' gradients — with our own code and our own scene.

Chapters
0:00 100 photos, no 3D model
0:47 A scene as a function
1:33 One pixel, one ray
2:31 Turning samples into a color
4:04 Where does the geometry come from?
5:29 The hash table in 3D
6:43 Do surfaces really dominate the gradients?
7:40 Results: our comparison and the paper's table
8:59 Limits
9:59 Wrap-up and next episode

Papers
- B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, R. Ng. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. ECCV 2020. arXiv:2003.08934 (v2)
- T. Müller, A. Evans, C. Schied, A. Keller. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. ACM Trans. Graph. 41(4), Article 102 (SIGGRAPH 2022). arXiv:2201.05989 (v2)
- mip-NeRF (Barron et al. 2021) and NSVF (Liu et al. 2020): values as listed in Instant-NGP Table 2 (p.10), which takes them from the respective papers.
- NV, SRN, LLFF (mentioned in the limits section; NeRF p.13 §6.4 and Table 2):
  - S. Lombardi, T. Simon, J. Saragih, G. Schwartz, A. Lehrmann, Y. Sheikh. Neural Volumes: Learning Dynamic Renderable Volumes from Images. ACM Trans. Graph. (SIGGRAPH) 2019
  - V. Sitzmann, M. Zollhöfer, G. Wetzstein. Scene Representation Networks: Continuous 3D-Structure-Aware Neural Scene Representations. NeurIPS 2019
  - B. Mildenhall, P. P. Srinivasan, R. Ortiz-Cayon, N. K. Kalantari, R. Ramamoorthi, R. Ng, A. Kar. Local Light Field Fusion: Practical View Synthesis with Prescriptive Sampling Guidelines. ACM Trans. Graph. (SIGGRAPH) 2019
- COLMAP (J. L. Schönberger, J.-M. Frahm. Structure-from-Motion Revisited. CVPR 2016): how NeRF gets camera poses for its real scenes.
- Next episode: J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, P. Hedman. Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. arXiv:2111.12077

What is ours, what is the paper's
- Every paper figure and table in this video is redrawn; nothing is a screenshot.
- No official code was used (bmild/nerf, MIT; NVlabs/instant-ngp, NVIDIA Source Code License). All experiments run on our own pure-PyTorch code and our own analytically defined scene.
- On-screen tags: "Paper" / "Redrawn from" = the paper's own text or numbers; "Our experiment" = our code and scene; "Computed" = we computed it from the paper's or our numbers; "Our reading" = our interpretation of the paper; "Illustration" = a diagram that explains an idea, not an experiment result.

Our experiment setup
- Scene: our own synthetic scene (Blinn-Phong shading), inside the box [-1, 1]³; 100 training views, 25 test views; measurements at 400 × 400, demo renders at 800 × 800.
- Hash encoding (table sizes 2^19 and 2^15): one Adam, 3 parameter groups, lr 1e-2 (constant), betas (0.9, 0.99), eps 1e-15, L2 weight decay 1e-6 only on the two MLPs' weight matrices.
- Frequency encoding (8 × 256 MLP): Adam, lr 5e-4 (constant), betas (0.9, 0.999), eps 1e-8, no weight decay.
- Neither has learning-rate decay, coarse/fine sampling or an occupancy grid, so our training times are not comparable with the papers'.
- 3 seeds per method; we report the mean (± sample standard deviation).
- Thresholds and test plans were written down before running. Deviations, to save time: depth evaluations with 512 or 2,048 samples per ray (experiments B, D, F and the demo model) use a fixed subset of 200,000 surface pixels plus background pixels in proportion; the training-curve experiment on photo count (B) is checked every 500 steps on a fixed set of 8 test views, with its final scores still on all 25; the two S = 128 depth runs reuse the step-5,000 checkpoints of the main comparison. The main comparison (A) follows the plan: every 500 steps on all 25 test views. The edge-band / interior split of the IoU result is a descriptive measure added after seeing the results.

Correction
- Last episode ended with "a handful of photos"; NeRF uses 100 photos per synthetic scene (corrected at the start of this episode).

Subtitles: English and Traditional Chinese.

---

## 繁體中文

NeRF 的 loss 從頭到尾沒提到 3D，為什麼 100 張照片就能學出一個場景？這集從一條光線推導 volume rendering（體積渲染），把上一集的 hash 表搬進 3D，再用我們自己的程式和場景，檢驗 Instant-NGP 論文「hash 碰撞的梯度由表面主導」這個說法。

章節
0:00 100 張照片，沒有 3D 模型
0:47 場景是一個函數
1:33 一個像素就是一條光線
2:31 把一串樣本變成一個顏色
4:04 幾何從哪裡來？
5:29 把 hash 表搬進 3D
6:43 表面真的主導梯度嗎？
7:40 結果：我們的對照與論文的表
8:59 限制
9:59 收尾與下集預告

論文與參考文獻：見上方英文段（書目照原文，不翻譯）。

哪些是我們的、哪些是論文的
- 片中所有論文圖表都是重畫的，沒有截圖。
- 沒有使用任何官方程式碼（bmild/nerf：MIT；NVlabs/instant-ngp：NVIDIA Source Code License）。所有實驗都用我們自己寫的純 PyTorch 程式，場景也是我們自己用解析幾何定義的。
- 畫面標籤：「Paper」「Redrawn from」＝論文原文或原數字；「Our experiment」＝我們的程式和場景跑出來的結果；「Computed」＝我們依論文或實驗數字算出來的；「Our reading」＝我們對論文說法的解讀；「Illustration」＝解說用的示意圖，不是實驗結果。

我們的實驗設定
- 場景：自建合成場景（Blinn-Phong 著色），範圍框 [-1, 1]³；訓練 100 張、測試 25 張；量測用 400 × 400，展示用 800 × 800。
- Hash encoding（表大小 2^19 與 2^15）：一個 Adam、3 個 parameter group，lr 1e-2 固定，betas (0.9, 0.99)，eps 1e-15，L2 weight decay 1e-6 只加在兩個 MLP 的權重矩陣。
- Frequency encoding（8 × 256 MLP）：Adam，lr 5e-4 固定，betas (0.9, 0.999)，eps 1e-8，無 weight decay。
- 兩者都沒有學習率衰減、沒有 coarse/fine 取樣、沒有 occupancy grid，所以我們的訓練時間不能和論文比。
- 每個方法跑 3 個 seed，報平均（± 樣本標準差）。
- 門檻與測試方式都在跑之前寫好。為了節省時間、與事前規格不同之處：每條光線 512 或 2,048 個樣本的深度評估（實驗 B、D、F 與展示模型）改在固定的 200,000 個表面像素子集上算，另依比例加抽背景像素；照片張數那組訓練曲線（實驗 B）每 500 步只在固定的 8 張測試視角上評估，最終分數仍用全部 25 張；S = 128 的兩組深度實驗沿用主對照第 5,000 步的 checkpoint。主對照（實驗 A）照原規格：每 500 步在全部 25 張測試視角上評估。IoU 的「輪廓帶／內部」切分是看過結果後才加的描述性指標。

更正
- 上一集結尾說「a handful of photos」（幾張照片）；NeRF 每個合成場景用的是 100 張照片（本集開頭已更正）。

字幕：英文、繁體中文。
