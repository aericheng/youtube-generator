# ep03 YouTube description (final draft)

> Source of each item: facts.md, exp/README.md, exp/summary.md, exp/judgement.json, exp/SPEC.md (section 11), script.json. Chapter times = first narration line of each segment in audio/timings.json (seconds truncated); re-check against the assembled video before upload.

---

## English

Spin around once: a fence, a distant barn, a sky that never ends. A model that redraws it gets a fixed number of samples and parameters, yet must cover everything from your feet to infinity. We read Mip-NeRF 360 as three budget questions (where does space go, where do samples go, how is weight spread?) and test each piece with our own tiny version, including where it fails.

Chapters
0:00 Spin around: near, far and a sky that never ends
0:44 Three problems, three budgets
1:28 Recap: weights, coarse-to-fine and cones
2:11 Where does infinite space go? Contraction
3:06 Spacing samples in disparity (Experiment A)
4:08 Proposal networks and online distillation
5:14 Experiment B: does a proposal network pay for itself?
6:37 Floaters and the distortion loss (Experiment C)
8:13 The paper's own results and the "57%"
9:11 Our scoreboard, limits and next episode

Papers
- J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, P. Hedman. Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. arXiv:2111.12077 (v3, 25 Mar 2022)
- Earlier episodes of this series:
  - B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, R. Ng. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. ECCV 2020. arXiv:2003.08934 (v2)
  - T. Müller, A. Evans, C. Schied, A. Keller. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. ACM Trans. Graph. 41(4), Article 102 (SIGGRAPH 2022). arXiv:2201.05989 (v2)
- Also mentioned (as cited in the Mip-NeRF 360 paper's reference list):
  - J. T. Barron, B. Mildenhall, M. Tancik, P. Hedman, R. Martin-Brualla, P. P. Srinivasan. Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields. ICCV 2021
  - G. Riegler, V. Koltun. Stable View Synthesis. CVPR 2021
- Next episode: 3D Gaussian Splatting for Real-Time Radiance Field Rendering (arXiv:2308.04079)

Series
- Episode 3 of the series. Earlier: Instant-NGP (episode 1) and NeRF (episode 2).

What is ours, what is the paper's
- Every paper figure and table in this video is redrawn; nothing is a screenshot. Animated in Manim; the rendered images come from our own model.
- No code, weights, datasets or images from the paper's authors were used. All experiments run on our own pure-PyTorch code and our own analytically defined scene.
- On-screen tags: "Paper" / "Redrawn from" = the paper's own text or numbers; "Our experiment" = our code and scene; "Computed" = we computed it from the paper's or our numbers; "Our reading" = our interpretation of the paper; "Illustration" = a diagram that explains an idea, not an experiment result.
- Paper numbers shown: Table 1 (p.7) PSNR 24.04 → 27.69 dB against mip-NeRF, training time 3.17 h → 6.89 h (2.17×, on a 32-core TPU); the paper's 57% mean-squared-error reduction is not derived in the paper; we recompute it from the PSNR means (a 3.65 dB gap = 0.43× the squared error).

Our experiment: a tiny version, not a reproduction
- Setup: one synthetic unbounded scene we defined ourselves (central objects, ground, 8 distant objects, sky); 120 training and 24 test views at 256 × 256; a hash-grid field from episodes 1 and 2 instead of the paper's MLP; no integrated positional encoding, no Gaussians in the network; 10,000 steps, 4,096 rays per batch; 3 seeds, mean ± sample standard deviation. Thresholds were written down before any run.
- Proposal network, first run: our pre-registered main setting (16 big-network samples per ray) did not train in any of the 3 seeds: 13.81 dB, 9.35 dB below a one-pass baseline. We then made one dated amendment (2026-12-11): annealing now ends within the first 2,500 steps instead of across all 10,000. We chose that fix after seeing the failure and allowed only one; the original results are kept.
- Proposal network, with the fix: 28.69 dB against 24.75 dB for our coarse-plus-fine baseline (+3.94 dB), but that baseline varied by seed (the gap was 7.09 dB in one seed and 1.45 dB in another). By our pre-set rule a speed-up cannot be measured (null). Post hoc, against one pass only: by step 500 both proposal versions had passed its final PSNR in every seed. Our check that the proposal bounds the big network's weights failed: about 6% of the weight stuck out early, 8% at the end, against a 2% bar.
- Distortion loss: no effect in either pre-registered test (bars not met). With 10 photos PSNR was about 13 dB and our floater measure was saturated (about 1.0). With 120 photos, floater mass at loss weight 0.01 was about 9% below that at 0, short of the 10% bar; the loss value itself per ray was 63% lower with 10 photos and 36% with 120. At weight 0.1 with 120 photos PSNR fell 7.05 dB, two seeds much worse.
- Contraction plus disparity spacing (changed together, so neither can be credited alone): background PSNR +5.84 dB over the best box, foreground depth error 1.26 times the best box's.
- Our test of the paper's Gaussian linearization (Gaussians of our own, not mip-NeRF's cones): covariance error up to 26% for Gaussians a tenth as wide as their distance, up to 244% at equal width. We do not know whether that is our Gaussians or the method.
- The opening clip (our model) used the original annealing schedule, not the amended one.

Subtitles: English and Traditional Chinese.

---

## 繁體中文

原地轉一圈：圍籬、遠處的穀倉、沒有盡頭的天空。模型重畫它，取樣數和參數都固定，卻要涵蓋從腳邊到無限遠的一切。這集把 Mip-NeRF 360 讀成三個預算問題（空間往哪去、樣本往哪去、權重怎麼攤開），並用我們自己的小型版本逐一檢驗，包括它失敗的地方。

章節
0:00 原地轉一圈：近處、遠方和沒有盡頭的天空
0:44 三個問題，三種預算
1:28 複習：權重、coarse-to-fine 與錐形光線
2:11 無限遠的空間去哪了？contraction
3:06 讓樣本在 disparity 上等距（實驗 A）
4:08 proposal 網路與 online distillation
5:14 實驗 B：proposal 網路划得來嗎？
6:37 floater 與 distortion loss（實驗 C）
8:13 論文自己的結果與「57%」
9:11 我們的記分卡、限制與下集預告

論文與參考文獻：見上方英文段（書目照原文，不翻譯）。

系列：本系列第 3 集；前兩集是 Instant-NGP（第 1 集）與 NeRF（第 2 集）；下一集是 3D Gaussian Splatting。

哪些是我們的、哪些是論文的
- 片中所有論文圖表都是重畫的，沒有截圖；動畫用 Manim 製作，渲染畫面來自我們自己的模型。
- 沒有使用論文作者的程式碼、權重、資料集或圖片。所有實驗都用我們自己寫的純 PyTorch 程式，場景也是我們自己用解析幾何定義的。
- 畫面標籤：「Paper」「Redrawn from」＝論文原文或原數字；「Our experiment」＝我們的程式和場景跑出來的結果；「Computed」＝我們依論文或實驗數字算出來的；「Our reading」＝我們對論文說法的解讀；「Illustration」＝解說用的示意圖，不是實驗結果。
- 片中的論文數字：Table 1（p.7）PSNR 24.04 → 27.69 dB（對 mip-NeRF），訓練時間 3.17 小時 → 6.89 小時（2.17 倍，32 核心 TPU）；論文說均方誤差減少 57%，但沒有寫算法，我們用 PSNR 平均值反推（差 3.65 dB ＝ 平方誤差 0.43 倍）。

我們的實驗：小型版本，不是重現論文
- 設定：一個我們自己定義的合成無界場景（中央物件、地面、8 個遠方物件、天空）；訓練 120 張、測試 24 張，256 × 256；用第 1、2 集的 hash grid field 取代論文的 MLP；沒有 integrated positional encoding、網路裡沒有 Gaussian；10,000 步、每批 4,096 條光線；3 個 seed，報平均 ± 樣本標準差。門檻都在跑任何實驗之前寫好。
- proposal 網路第一次跑：事前登記的主設定（每條光線 16 個大網路樣本）3 個 seed 全部沒有訓練起來：13.81 dB，比單階段基準低 9.35 dB。之後我們做了一次有日期的修正（2026-12-11）：annealing 改成在前 2,500 步內結束，而不是跨完整 10,000 步。這個修法是看到失敗之後才選的，而且只允許一次；原始結果都保留。
- proposal 網路修正後：28.69 dB，對照我們的 coarse+fine 基準 24.75 dB（+3.94 dB），但這個基準隨 seed 變動很大（某個 seed 差 7.09 dB、另一個只差 1.45 dB）。依我們事先訂的規則，無法量測加速（null）。事後補加、只對單階段基準：第 500 步時兩個 proposal 版本在每個 seed 都已超過它的最終 PSNR。我們檢查「proposal 是否框住大網路權重」沒有通過：早期約 6%、最後約 8% 的權重超出，門檻是 2%。
- Distortion loss：兩項事前登記的判定都是 no effect（沒過門檻）。10 張照片時 PSNR 約 13 dB，我們的 floater 指標已飽和（約 1.0）。120 張照片時，loss 權重 0.01 的 floater mass 比權重 0 低約 9%，沒到 10% 的門檻；每條光線的 loss 值本身在 10 張時低 63%、120 張時低 36%。120 張、權重 0.1 時 PSNR 掉 7.05 dB，兩個 seed 差很多。
- Contraction 加 disparity 取樣（兩者一起改，無法單獨歸功）：背景 PSNR 比最好的盒子高 5.84 dB，前景深度誤差是最好的盒子的 1.26 倍。
- 我們對論文 Gaussian 線性化的測試（用我們自己的 Gaussian，不是 mip-NeRF 的錐形）：Gaussian 寬度是距離的十分之一時共變異數誤差最高 26%，寬度等於距離時最高 244%。不知道這是我們的 Gaussian 造成的，還是方法本身的問題。
- 片頭那段（我們的模型）用的是原始的 annealing 時程，不是修正後的。

字幕：英文、繁體中文。
