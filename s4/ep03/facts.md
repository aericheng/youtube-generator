# 事實表：Mip-NeRF 360（系列 4 第三集）

> 用途：寫大綱、逐字稿與做動畫時，每個數字、公式都從這裡取，並沿用這裡的出處標法。
> 整理日期：2026-12-03。整理方式：公式與表格所在頁（p.3–8、p.11–12）轉成頁面影像逐頁讀過；全文另用 `pdftotext -raw` 與 `-layout` 各抽一次，兩份抽出文字裡的所有小數數字逐一比對（多重集合比對，兩邊完全相同）；表格平均值與各項比值用腳本重算（Python `decimal.Decimal`，不經浮點）。

## 0. 版本與出處標法

- **論文**：Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, Peter Hedman. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. arXiv:2111.12077 **v3**。
  - 作者順序以 PDF p.1 為準；arXiv abs 頁的 citation meta 順序相同（Barron, Mildenhall, Verbin, Srinivasan, Hedman）。
  - 單位 (p.1)：¹Google Research、²Harvard University。Barron、Mildenhall、Srinivasan、Hedman 只有 ¹；Verbin 是 ¹,²。PDF **沒有**「equal contribution」之類的註腳。
- **版本史**（來源：https://arxiv.org/abs/2111.12077 的 Submission history，2026-12-03 用 `curl` 取回 HTML 後讀取；投稿人 Jonathan Barron）：
  - v1：Tue, 23 Nov 2021 18:51:18 UTC（44,702 KB）
  - v2：Wed, 24 Nov 2021 18:51:06 UTC（44,702 KB）
  - v3：Fri, 25 Mar 2022 23:05:20 UTC（10,187 KB）← 最新版，也是我們讀的版本
  - 同頁的 citation meta：`citation_date` = 2021/11/23、`citation_online_date` = 2022/03/25。
  - 我們只讀了 v3；**v1、v2 沒讀**，v1→v3 之間改了什麼不知道。v1、v2 檔案大小相同（44,702 KB）、v3 小很多（10,187 KB），【推定】只是圖片壓縮不同，但未驗證。
- **會議／期刊**：arXiv 頁的 Comments 欄只有一個連結「this https URL」，指向專案頁 https://jonbarron.info/mipnerf360/ （我們沒有開這個頁面）；arXiv 頁**沒有** Journal reference 欄；Subjects：Computer Vision and Pattern Recognition (cs.CV)；Graphics (cs.GR)。**PDF 本身與 arXiv 頁都沒有寫會議名稱**（全文搜尋沒有 CVPR／ECCV／ICCV 等字樣作為本篇的發表處；ICCV 只出現在參考文獻 [3]、[18]、[35]、[37]、[40]、[50] 這些他人論文的出處，不是本篇的發表處）。
  - 【推定】這篇實際在 CVPR 2022 發表，但這是外部常識，**不在我們讀的兩個來源裡**；上畫面、寫引用前要另查。
- **引用寫法**（依 PDF 作者順序）：Barron, J.T., Mildenhall, B., Verbin, D., Srinivasan, P.P., Hedman, P.: Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. arXiv:2111.12077 (2021)，並註明「v3, 2022-03-25」。會議版資訊見上。
- **本表依據的 PDF**：`s4/ep03/paper.pdf`，從 https://arxiv.org/pdf/2111.12077（不帶版本號）下載（2026-12-03），PDF 左側浮水印 `arXiv:2111.12077v3 [cs.CV] 25 Mar 2022`，共 **18 頁**（`pdfinfo`），10,711,495 bytes，pdfTeX-1.40.21（LaTeX with hyperref）。`pdftoppm` 開檔時回報「xref num 1629 not found but needed, try to reconstruct」，屬 PDF 交叉參照表小瑕疵，頁面都能正常轉成影像。
- **頁碼**：「p.N」＝PDF 第 N 頁＝頁尾印的頁碼（p.1 印 1、p.8 印 8、p.11 印 11、p.18 印 18，兩者一致）。正文 p.1–8（含 Conclusion 與 Acknowledgements 在 p.8），參考文獻 p.9–10，附錄 A–E 在 p.11–16（A：p.11–12，B：p.12，C：p.12–13，D：p.13–15，E：p.15，Fig. 13 在 p.16），附錄逐場景表 Table 5 在 p.17，Table 6、7 在 p.18。
- **編號特別注意**：正文只有 Table 1（p.7）、Table 2（p.8）；Table 3–7 全在附錄。圖表編號 Fig. 1–7 在正文，Fig. 8–13 在附錄。公式 Eq. 1–16 在正文（Eq. 1–10 在 p.3、Eq. 11 在 p.4、Eq. 12–13 在 p.5、Eq. 14–16 在 p.6），Eq. 17–20 在附錄（Eq. 17、18 在 p.11，Eq. 19、20 在 p.12）。
- **標記**：
  - `(p.X, §Y / Table Z / Fig. N / Eq. n)`＝本論文原文。與 NeRF（ep02）對照時寫「NeRF p.N」，來源是 `s4/ep02/facts.md`（那份已回 PDF 核對）。
  - 【自算】＝論文沒寫，是我們依論文公式或數字計算的（附算式）。
  - 【推定】＝論文沒明說，我們依上下文推斷的。
  - 【不一致】＝論文內前後對不上，或與 NeRF 論文對不上，見第 14 節。
- 本論文各節的編號：§1 Preliminaries: mip-NeRF（p.3）、§2 Scene and Ray Parameterization（p.3–4）、§3 Coarse-to-Fine Online Distillation（p.4–5）、§4 Regularization for Interval-Based Models（p.6）、§5 Optimization（p.6–7）、§6 Results（p.7–8）、§7 Conclusion（p.8）。**Introduction 沒有編號**（p.1–3 在 §1 之前）。

---

## 1. 問題設定

### 1.1 一句話
- 在「unbounded」場景（camera 可以朝任何方向、內容可以在任何距離）上，現有 NeRF 類模型：blurry／low-resolution 渲染（近處與遠處物體的細節與尺度不平衡）、訓練慢、因為「從少量影像重建大場景」本身的模糊性而產生 artifact (p.1, Abstract)。
- 做法：mip-NeRF 的延伸，加上三樣東西：**non-linear scene parameterization、online distillation、a novel distortion-based regularizer** (p.1, Abstract)。
- 命名：「mip-NeRF 360」，因為目標是 camera 繞著一個點旋轉 360 度的場景 (p.1, Abstract)。
- 成果宣稱：相對 mip-NeRF「reduces mean-squared error by 57%」(p.1, Abstract)；能產生真實的合成視角與詳細的深度圖 (p.1, Abstract)。

### 1.2 三個問題（p.1，Introduction）
- 原文：「Applying NeRF-like models to large unbounded scenes raises three critical issues」(p.1)。
  1. **Parameterization**：「Unbounded 360 degree scenes can occupy an arbitrarily large region of Euclidean space, but mip-NeRF requires that 3D scene coordinates lie in a bounded domain.」(p.1)
  2. **Efficiency**：「Large and detailed scenes require more network capacity, but densely querying a large MLP along each ray during training is expensive.」(p.1)
  3. **Ambiguity**：「The content of unbounded scenes may lie at any distance and will be observed by only a small number of rays, exacerbating the inherent ambiguity of reconstructing 3D content from 2D images.」(p.1)
- 對應章節：「These three issues will be addressed in Sections 2, 3, and 4 respectively, after a review of mip-NeRF.」(p.3)。→ §2 參數化、§3 蒸餾（效率）、§4 正則化（模糊性）。
- 這個條列在 p.1（與 Abstract、Fig. 1 同頁）；三個問題各自的展開段落在 p.1–3。

### 1.3 動機論述（原文重點，p.1–3）
- **Parameterization**（p.1–2）：
  - 透視投影下遠處物體只占影像一小塊、近處占較多；所以「an ideal parameterization of a 3D scene should allocate more capacity to nearby content and less capacity to distant content」(p.1)。
  - 傳統 view synthesis 的做法：用 projective panoramic space 參數化，或把內容嵌進 multi-view stereo 恢復的 proxy geometry (p.1–2)。
  - NeRF 原論文：對「360 degree captures of objects with masked backgrounds」直接用 3D Euclidean 空間；對 front-facing 場景用 NDC (p.2)。NDC「warping an infinitely deep camera frustum into a bounded cube where distance along the z-axis corresponds to disparity (inverse distance)」(p.2)。
  - 在所有方向都 unbounded 的場景需要不同參數化：NeRF++ [51] 用額外網路建模遠處；DONeRF [34] 用 space-warping 把遠處點縮向原點 (p.2)。本文把這個想法延伸到 mip-NeRF：「a method for applying any smooth parameterization to volumes (rather than points)」(p.2)。
- **Efficiency**（p.2）：
  - 容量飽和：NeRF 能用少量權重表示物體，但「the capacity of the NeRF MLP saturates when faced with increasingly intricate scene content」；大場景需要更多 samples 才能定位表面 (p.2)。
  - 先例：Martin-Brualla et al. [30] 從物體放大到建築物時「doubled the number of MLP hidden units and increased the number of MLP evaluations by 8×」；「a NeRF already takes multiple hours to train, and multiplying this time by an additional ∼40× is prohibitively slow for most uses」(p.2)。原文是約數「∼40×」；【自算】2×8 = 16、4×8 = 32，與 ∼40 只是量級相近，論文沒給算式，見第 14 節第 9 條。
  - NeRF／mip-NeRF 的 coarse-to-fine 重採樣太浪費：「the "coarse" rendering of the scene does not contribute to the final image」(p.2)。
- **Ambiguity**（p.2–3）：
  - 「an infinite family of NeRFs can explain away the input images, but only a small subset produces acceptable results for novel views」(p.2)。例子：每張輸入影像可以被重建成相機前面的一塊貼圖平面 (p.2–3)。
  - NeRF 原論文的正則化：在 density head 的 rectifier 之前注入 Gaussian noise，「which encourages densities to gravitate towards either zero or infinity」(p.3)；本文說這對更難的任務「insufficient」(p.3)。
  - 其他正則化（robust loss on density [18]、smoothness penalties [35, 53]）解決的是別的問題，且是為 point samples 設計，本文的是為 mip-NeRF 沿光線的連續 weights 設計 (p.3)。

### 1.4 整體流程（p.4，Fig. 3）
- 兩個 MLP：「proposal MLP」Θ_prop（只預測 density，不預測顏色）與「NeRF MLP」Θ_NeRF（預測 weights 與顏色，用來渲染影像）(p.4, §3)。
- Fig. 3（p.4）：上半 mip-NeRF——一個 multi-scale MLP 反覆查詢，weights 重採樣成下一階段的 intervals，所有尺度的渲染都被監督（圖中 t^c → w^c, c^c → C^c；t^f → w^f, c^f → C^f；兩個 L_recon 對 C*）；下半 Our Model——Prop. 1 的 t̂ 經 Θ_p 得到 ŵ，重採樣後給 NeRF 的 t，經 Θ_n 得 w, c → 合成 C → L_recon 對 C*；L_prop 以 stop-grad 連接 NeRF 的 (t, w) 與 ŵ。Caption：「By using a small proposal MLP and a large NeRF MLP we obtain a combined model with a high capacity that is still tractable to train.」(p.4, Fig. 3)。

---

## 2. mip-NeRF 回顧（§1，p.3；Eq. 1–7）

> 這一節是本論文自己的寫法；符號與 NeRF（ep02）不同：density 用 **τ**（不是 σ）、權重用 **w**、積分區間用 T_i。

- 場景：光線 **r**(t) = **o** + t**d**，**o**、**d** 是起點與方向，t 是沿光線的距離 (p.3, §1)。
- mip-NeRF 先定義一個排序好的距離向量 **t**，把光線切成區間 T_i = [t_i, t_{i+1})；對每個區間 i 計算對應 conical frustum 的平均與共變異數 (μ, Σ) = **r**(T_i)（「the radii of which are determined by the ray's focal length and pixel size on the image plane」），再用 integrated positional encoding 特徵化 (p.3, §1)。
- **Eq. 1**（integrated positional encoding，圖像讀自 p.3）：
  γ(μ, Σ) = { [ sin(2^ℓ μ) exp(−2^{2ℓ−1} diag(Σ)) ; cos(2^ℓ μ) exp(−2^{2ℓ−1} diag(Σ)) ] }_{ℓ=0}^{L−1}. (p.3, Eq. 1)
  - 上下兩列是堆疊（sin 在上、cos 在下），不是乘積。
  - 原文解釋：「This is the expectation of the encodings used by NeRF with respect to a Gaussian approximating the conical frustum.」(p.3)
  - 【自算】一維高斯 x ~ N(μ, σ²) 時 E[sin(2^ℓ x)] = sin(2^ℓ μ)·exp(−2^{2ℓ}σ²/2) = sin(2^ℓ μ)·exp(−2^{2ℓ−1}σ²)，與 Eq. 1 一致（這是標準恆等式，論文沒推導）。
  - **L 的值本篇沒寫**（見第 13 節）。
  - 與 NeRF Eq. 4（NeRF p.7）不同：NeRF 的是 sin(2^ℓ π p)、cos(2^ℓ π p)，**有 π**、且是點的編碼；這裡 Eq. 1 沒有 π、輸入是 Gaussian (μ, Σ)。對照見 §9.1。
- **Eq. 2**：∀T_i ∈ **t**, (τ_i, **c**_i) = MLP(γ(**r**(T_i)); Θ_NeRF). (p.3, Eq. 2)
  - 「The view direction **d** is also provided as input to the MLP, but we omit this for simplicity.」(p.3)
- **Eq. 3**：**C**(**r**, **t**) = Σ_i w_i **c**_i, (p.3, Eq. 3)
- **Eq. 4**：w_i = (1 − e^{−τ_i (t_{i+1} − t_i)}) · e^{−Σ_{i'<i} τ_{i'} (t_{i'+1} − t_{i'})}. (p.3, Eq. 4)
  - 原文：用 numerical quadrature [31] 逼近 volume rendering integral；**C**(**r**, **t**) 是最終的像素顏色；「By construction, the alpha compositing weights **w** are guaranteed to sum to less than or equal to 1.」(p.3)
  - [31] = Max, Optical models for direct volume rendering, IEEE TVCG 1995 (p.9, ref. 31)——與 NeRF Eq. 3 引用的是同一篇 (NeRF p.6, ref. 26)。
  - 【自算】Eq. 4 與 NeRF Eq. 3 同構：w_i = T_i·α_i，α_i = 1 − exp(−τ_i δ_i)，T_i = exp(−Σ_{j<i} τ_j δ_j)；只是符號 σ → τ、δ_i → (t_{i+1} − t_i)。
- **Eq. 5**（coarse 距離）：t^c ∼ 𝒰[t_n, t_f], **t**^c = sort({t^c}). (p.3, Eq. 5)
  - 「The ray is first rendered using evenly-spaced "coarse" distances **t**^c, which are sorted samples from a uniform distribution spanning [t_n, t_f], the camera's near and far planes」；「During training this sampling is stochastic, but during evaluation samples are evenly spaced from t_n to t_f.」(p.3)
- **Eq. 6**（fine 距離）：t^f ∼ hist(**t**^c, **w**^c), **t**^f = sort({t^f}). (p.3, Eq. 6)
  - 用 inverse transform sampling 從 coarse 距離與 coarse weights 定義的 histogram 取樣 (p.3)。「Because the coarse weights **w**^c tend to concentrate around scene content, this strategy improves sampling efficiency.」(p.3)
- **Eq. 7**（mip-NeRF 的 loss）：
  Σ_{**r**∈ℛ} (1/10) ℒ_recon(**C**(**r**, **t**^c), **C**\*(**r**)) + ℒ_recon(**C**(**r**, **t**^f), **C**\*(**r**)) (p.3, Eq. 7)
  - **只有 coarse 項乘 1/10**；ℛ 是訓練資料中所有光線的集合，**C**\*(**r**) 是取自輸入影像的 ground-truth 顏色，ℒ_recon 在 mip-NeRF 是 mean squared error (p.3)。
  - 與 NeRF Eq. 6（NeRF p.9）不同：NeRF 的 coarse 與 fine 兩項權重相同（都是 1）。見第 9、14 節。
- 重點對照：mip-NeRF 用 conical frustum 的 Gaussian 而不是點，所以能處理不同解析度下的 aliasing；原文：NeRF「models the input to the MLP using infinitesimally small 3D points along a ray, which causes aliasing when rendering views of varying resolutions. Mip-NeRF rectified this problem by extending NeRF to instead reason about volumetric frustums along a cone [3].」(p.1)。[3] = Barron, Mildenhall, Tancik, Hedman, Martin-Brualla, Srinivasan, Mip-NeRF, ICCV 2021 (p.9, ref. 3)。

---

## 3. 場景與光線參數化（§2，p.3–4；Eq. 8–11）

### 3.1 把高斯送過光滑座標變換（Eq. 8–9，p.3）
- 問題：既有的 unbounded 參數化是對「點」做的，在 mip-NeRF 的情境必須 re-parameterize **Gaussians** (p.3, §2)。
- 令 f(**x**) 為某個光滑座標變換，f: ℝⁿ → ℝⁿ（本文 n = 3）(p.3)。
- **Eq. 8**（線性近似）：f(**x**) ≈ f(**μ**) + **J**_f(**μ**)(**x** − **μ**). (p.3, Eq. 8)；**J**_f(**μ**) 是 f 在 **μ** 的 Jacobian。
- **Eq. 9**：f(**μ**, **Σ**) = ( f(**μ**), **J**_f(**μ**) **Σ** **J**_f(**μ**)^T ). (p.3, Eq. 9)
- 原文：「This is functionally equivalent to the classic Extended Kalman filter [21], where f is the state transition model.」(p.3)。[21] = Kalman, A new approach to linear filtering and prediction problems (p.9, ref. 21)。結論裡稱為「a novel Kalman-like scene parameterization」(p.8, §7)。
- 實作：Jacobian 用 autodiff 就能算；更省的做法是不建 Jacobian 矩陣，而是構造「corresponds to matrix multiplication with **J**_f(**μ**)」的函式；「In Jax [8], this can be accomplished using the `linearize` operator, and applying it twice in sequence to **Σ**, with the dimensions of the covariance matrix transposed after each application.」(p.12, App. B)。

### 3.2 contract(·)（Eq. 10，p.3）
- **Eq. 10**：
  contract(**x**) = **x**　　　　　　　　　　　　　　　若 ‖**x**‖ ≤ 1
  contract(**x**) = ( 2 − 1/‖**x**‖ ) ( **x** / ‖**x**‖ )　若 ‖**x**‖ > 1 (p.3, Eq. 10)
- 設計動機：「This design shares the same motivation as NDC: distant points should be distributed proportionally to disparity (inverse distance) rather than distance.」(p.3)
- 用法：不再用 Euclidean 空間的 IPE 特徵（Eq. 1），而是在 contracted 空間用「similar features (see appendix)」：γ(contract(**μ**, **Σ**))（p.4 起）——這裡的 contract(**μ**, **Σ**) 就是 Eq. 9 的記法套用 f = contract (p.4, §2)。
- Fig. 2（p.4）：2D 視覺化。Caption：contract(·)「maps coordinates onto a ball of radius 2 (orange), where points within a radius of 1 (blue) are unaffected」；把 contraction 套到 mip-NeRF 的 Gaussians（灰橢圓）得 contracted Gaussians（紅橢圓），「whose centers are guaranteed to lie within a ball of radius 2」；「The design of contract(·) combined with our choice to space ray intervals linearly according to disparity means that rays cast from a camera located at the origin of the scene will have equidistant intervals in the orange region」(p.4, Fig. 2 caption)。圖例：Camera、Euclidean Gaussians、Contracted Domain、Unaffected Domain、Contracted Gaussians。
- 【自算】‖contract(**x**)‖ 在 ‖**x**‖ ≤ 1 時等於 ‖**x**‖；在 ‖**x**‖ > 1 時等於 2 − 1/‖**x**‖：‖**x**‖ = 1 時為 1（與內側連續）、‖**x**‖ = 2 時為 1.5、‖**x**‖ → ∞ 時趨近 2（不會到達）。所以輸出落在 ‖·‖ < 2 的開球內；論文說「ball of radius 2」是閉球／上界的說法。
- **範數沒寫是哪一種**：公式與文字只寫 ‖**x**‖；【推定】是 L2 範數（Fig. 2 的「ball」與圓形邊界支持這個讀法），未證實。
- 【自算】在 ‖**x**‖ > 1 區域，到原點的收縮距離 r' = 2 − 1/r，所以 2 − r' = 1/r（= 該點原本 Euclidean 距離 r 的倒數，即 disparity）：距離 2 的邊界減掉輸出半徑就是 disparity，對應「distant points should be distributed proportionally to disparity」。

### 3.3 沿光線的取樣：s-space（Eq. 11，p.4）
- 動機：NeRF 通常在 near／far plane 之間均勻取 t（Eq. 5）。若用 NDC，這組均勻樣本在 inverse depth（disparity）上均勻，對「只朝一個方向 unbounded」的場景合適，但不適用於所有方向 unbounded 的場景；所以「We will therefore explicitly sample our distances **t** linearly in disparity (see [32] for a detailed motivation of this spacing).」(p.4)。[32] = Mildenhall et al., LLFF, TOG 2019 (p.9, ref. 32)。
- **Eq. 11**（Euclidean ray distance t 與「normalized」ray distance s 的可逆映射）：
  s ≜ ( g(t) − g(t_n) ) / ( g(t_f) − g(t_n) ),　t ≜ g⁻¹( s · g(t_f) + (1 − s) · g(t_n) ), (p.4, Eq. 11)
  其中 g(·) 是某個可逆的純量函數；給出的 s ∈ [0, 1] 對應 [t_n, t_f] (p.4)。
- **g(x) = 1/x**：s 上均勻的樣本，其 t-distance 在 disparity 上線性分佈；**g(x) = log(x)** 給出 DONeRF 的對數間距 (p.4)。
- 【自算】g(x) = 1/x 時：s = (1/t − 1/t_n) / (1/t_f − 1/t_n)，t = 1 / ( s/t_f + (1 − s)/t_n )；s = 0 對應 t = t_n，s = 1 對應 t = t_f。論文沒寫出這個展開，只寫了一般形式。
- 本文模型：Eq. 5、6 的取樣都改在 **s distances** 上做，所以不只初始樣本在 disparity 上線性，後續從 weights **w** 各區間重採樣的樣本也會類似分佈 (p.4)。
- 與 contract 的搭配：「this linear-in-disparity spacing of ray samples counter-balances contract(·). Effectively, we have co-designed our scene coordinate space with our inverse-depth spacing, which gives us a parameterization of unbounded scenes that closely resembles the highly-effective setting of the original NeRF paper: evenly-spaced ray intervals within a bounded space.」(p.4)。
- **t_n、t_f 的數值本篇沒寫**（見第 13 節）。
- 場景座標前處理（App. D，p.13）：對 COLMAP 重建的相機位姿做 rigid transform 與 rescale 以配合參數化；減去平均相機位置、對重新置中的相機位置做主成分分析，用三個正交向量形成新基底、最小主成分當作世界座標的「up」；重新置中後把相機位置 rescale 到 [−1, 1]³ 立方體內；「If the input poses lie approximately on a sphere, this usually causes them to lie within the uniformly parameterized region of space contained by the sphere of radius 1.」(p.13, App. D)。

### 3.4 附錄中與參數化配套的小零件（App. A，p.11–12）
> 這些在正文沒提，但附錄稱它們「improve performance slightly」(p.11, App. A)。

- **Off-axis positional encoding**（p.11）：
  - mip-NeRF 的 IPE 用單位矩陣當基底 **P**，所以只需要 **Σ** 的對角線；但本文的 Kalman-like warping 需要完整共變異數，否則在「highly anisotropic Gaussians (which are frequent in distant parts of the scene)」下會不準 (p.11)。
  - 既然已經建了完整 **Σ**，就改用「a large skinny matrix that contains the unit-norm vertices of a twice-tessellated icosahedron, where redundant negative copies of vertices are removed」當基底 (p.11)。
  - **Eq. 17**（基底矩陣，p.11；矩陣顯示為 21 列 × 3 行再取轉置，即 **P** 是 3 × 21）：
    **P** = [ 0.8506508 0 0.5257311；0.809017 0.5 0.309017；0.5257311 0.8506508 0；1 0 0；0.809017 0.5 −0.309017；0.8506508 0 −0.5257311；0.309017 0.809017 −0.5；0 0.5257311 −0.8506508；0.5 0.309017 −0.809017；0 1 0；−0.5257311 0.8506508 0；−0.309017 0.809017 −0.5；0 0.5257311 0.8506508；−0.309017 0.809017 0.5；0.309017 0.809017 0.5；0.5 0.309017 0.809017；0.5 −0.309017 0.809017；0 0 1；−0.5 0.309017 0.809017；−0.809017 0.5 0.309017；−0.809017 0.5 −0.309017 ]^T. (p.11, Eq. 17；每個分號隔開一列＝一個方向)
  - 【自算】共 **21** 個方向；每列都是單位向量（例：0.8506508² + 0.5257311² ≈ 1；0.809017² + 0.5² + 0.309017² ≈ 1）。正二十面體 12 個頂點 + 30 條邊的中點 = 42 個頂點，去掉反向重複剛好 21 個，與矩陣吻合。「twice-tessellated」是這個意思還是更細一層，論文沒說，【推定】是 42 頂點那一層。
  - 效果：能編碼各向異性 Gaussian 的形狀（類比 Tancik et al. [48] 的 random Fourier features）(p.11)；Fig. 8（p.11）示意：三個邊際分布相同的二維 Gaussians，軸對齊 IPE 給出相同特徵、off-axis IPE 能區分。「Ablating these off-axis features reduces performance slightly, with SSIM for the bicycle scene falling from 0.687 to 0.664.」(p.11)。
  - 計算技巧：用 P 很大時 diag(**P** **Σ** **P**^T) 太貴，改算「the equivalent expression sum(**P**^T ∘ (**Σ** **P**^T), 0)」，∘ 是 element-wise 乘積，sum(·, 0) 是對列加總 (p.11)。
- **Annealing**（p.11；Eq. 18）：重採樣前把 proposal weights 乘冪退火。N 為訓練總步數，第 n 步：
  **Eq. 18**：ŵ_n ∝ ŵ ^( b·n/N / ((b − 1)·n/N + 1) ). (p.11, Eq. 18)
  - 指數是 Schlick's bias function [44] 套在 n/N ∈ [0, 1]；「quickly rises from 0 and saturates towards 1」；**b = 10**（所有實驗）(p.11)。訓練開始指數為 0 → 平坦分佈（ŵ_0 ∝ 1）；結束時指數為 1 → ŵ_N = ŵ (p.11)。目的是鼓勵「exploration」(p.11)。
  - 效果：「ablating it causes SSIM on the bicycle scene to decrease from 0.687 to 0.679」(p.11)。
  - 【自算】b = 10 時指數 e(x) = 10x/(9x + 1)（x = n/N）：x = 0.01 → 0.091743；x = 0.1 → 0.526316；x = 0.5 → 0.909091；x = 1 → 1。（Decimal 算出，四捨五入到小數 6 位。）
- **Dilation**（p.11–12；Eq. 19、20）：重採樣前把每個 proposal histogram 稍微「dilate」，以減少 aliasing artifact；原因（【原文推測語氣】）「likely because the proposal MLP is supervised using only rays that correspond to input pixels, so its predictions may only hold for certain angles — in a sense, the proposal network is rotationally aliased」(p.11–12)。
  - 先算機率密度 p̂_i = ŵ_i / (ŝ_{i+1} − ŝ_i)，再做
  **Eq. 19**：max_{ s−ε ≤ s' < s+ε } p̂_ŝ(s'). (p.12, Eq. 19)；p̂_ŝ(s) 是 step function (ŝ, p̂) 在 s 的內插。
  - 實作：建一組新區間，端點是 sort(ŝ ∪ {ŝ − ε ∪ ŝ + ε})，取每個區間的 max；之後再乘區間大小、normalize 到總和 1 (p.12)。
  - 膨脹量 ε 隨層級 k 而定：
  **Eq. 20**：ε_k = a / ∏_{k'=1}^{k−1} n_{k'} + b. (p.12, Eq. 20)
  - **a = 0.5、b = 0.0025**（超參數；a 控制相對於「預期 bin 大小」的膨脹、b 是絕對量）(p.12)。n_k 是第 k 個 coarse-to-fine 重採樣層級要重採樣出的 fine intervals 數。
  - 【自算】依本文採樣數（proposal 兩階段各 64，見 §6.2）：第 1 層 ε_1 = 0.5/1 + 0.0025 = 0.5025（空乘積取 1，【推定】論文未寫這個慣例）；第 2 層 ε_2 = 0.5/64 + 0.0025 = 0.0103125。
- **Sampling**（p.12；Fig. 9）：mip-NeRF 從 coarse histogram 取 n + 1 個排序的距離當 n 個區間的端點，會「erode」coarse histogram。本文改成：取 n 個排序的值，用相鄰樣本對的中點當新 fine intervals 的端點（第一個與最後一個樣本對第一與最後一個端點做反射處理邊界）；「This change has little quantitative effect on rendering quality, but we found that it qualitatively reduced aliasing.」(p.12)。Fig. 9 caption 寫的是「n + 1 sorted random values … and use the midpoints of those samples」——與正文的「n sorted values」不同，見第 14 節第 8 條。
- **Background colors**（p.12）：NeRF 與 mip-NeRF 假設已知背景色（黑或白），會讓背景被錯誤地表示成半透明；所以訓練時合成像素顏色用從 [0, 1]³ 隨機抽的 RGB 背景色，鼓勵重建完全不透明的背景；test time 背景色設為 (0.5, 0.5, 0.5)。360 dataset 與 LLFF dataset 用隨機背景；Blender dataset 用與先前相同的固定白色背景 (p.12)。

---

## 4. 粗到細的 online distillation（§3，p.4–5；Eq. 12–13）

### 4.1 架構（p.2、p.4–5）
- 兩個 MLP：**NeRF MLP**（Θ_NeRF，「behaves similarly to the MLPs used by NeRF and mip-NeRF」）與 **proposal MLP**（Θ_prop）(p.4, §3)。
- proposal MLP 預測 volumetric density，用 Eq. 4 轉成 proposal weight vector **ŵ**，**不預測顏色**；這些 proposal weights 用來取樣 s-intervals，再交給 NeRF MLP，後者預測自己的 weight vector **w** 與顏色（用於渲染影像）(p.4)。
- 關鍵：「Critically, the proposal MLP is not trained to reproduce the input image, but is instead trained to bound the weights **w** produced by the NeRF MLP.」(p.4–5)；p.2 的版本：「Crucially, the weights produced by the proposal MLP are not supervised using the input image, but are instead supervised with the histogram weights generated by the NeRF MLP.」(p.2)。
- 「Both MLPs are initialized randomly and trained jointly, so this supervision can be thought of as a kind of "online distillation" of the NeRF MLP's knowledge into the proposal MLP.」(p.5)
- 「distillation」常指「training a small network to match the output of an already-trained large network [19]」；這裡是同時訓練兩個網路，所以是「online」(p.2)。[19] = Hinton, Vinyals, Dean, Distilling the knowledge in a neural network (p.9, ref. 19)。
- 用法：「We use a large NeRF MLP and a small proposal MLP, and repeatedly evaluate and resample from the proposal MLP with many samples … but evaluate the NeRF MLP only once with a smaller set of samples.」(p.5)。
- 總容量與時間：「our whole model's total capacity is significantly larger than mip-NeRF's (∼15×), resulting in greatly improved rendering quality, but our training time only increases modestly (∼2×)」(p.2)。原文是約數「∼15×」；【自算】Table 1 參數量比 9.9M / 0.7M = 14.14，與 ∼15 略有出入，見第 14 節第 1 條。
- 原文推論：「using a small MLP to model the proposal distribution does not reduce accuracy, which suggests that distilling the NeRF MLP is an easier task than view synthesis」(p.5)。
- **不同於 mip-NeRF**：proposal 的 weights 不被影像監督（沒有 ℒ_recon 套在 proposal 輸出）；mip-NeRF 則「supervises the renderings produced at all scales」(p.4, Fig. 3 caption)。

### 4.2 Histogram 距離 loss（Eq. 12–13，p.5）
- 難點：兩個 histogram (t̂, ŵ)（proposal）與 (t, w)（NeRF）的 bins 不需要相同——「if the proposal MLP successfully culls the set of distances where scene content exists, t̂ and t will be highly dissimilar」(p.5)；「our case is relatively underexplored」(p.5)。
- 設計假設（逐字）：「If it is in any way possible that both histograms can be explained using any single distribution of mass, then the loss must be zero. A non-zero loss can only be incurred if it is impossible that both histograms are reflections of the same "true" continuous underlying distribution of mass.」(p.5)。附錄 C 與 Fig. 10（p.12–13）有圖解。
- **Eq. 12**（與區間 T 重疊的 proposal weights 總和）：
  bound(t̂, ŵ, T) = Σ_{j : T ∩ T̂_j ≠ ∅} ŵ_j. (p.5, Eq. 12)
- 若兩個 histogram 一致，則對 (t, w) 的所有區間 (T_i, w_i) 必有 w_i ≤ bound(t̂, ŵ, T_i)；「This property is similar to the additivity property of an outer measure in measure theory [14].」(p.5)。
- **Eq. 13**（proposal loss）：
  ℒ_prop(t, w, t̂, ŵ) = Σ_i (1 / w_i) · max( 0, w_i − bound(t̂, ŵ, T_i) )². (p.5, Eq. 13)
  - 性質（原文，p.5）：像 chi-squared histogram distance [38] 的 half-quadratic 版本；**不對稱**——只懲罰 proposal weights「underestimating the distribution implied by the NeRF MLP」，高估是預期的（proposal 較粗、形成上包絡）；除以 w_i「guarantees that the gradient of this loss with respect to the bound is a constant value when the bound is zero, which leads to well-behaved optimization」。
  - 因為 t 與 t̂ 都已排序，Eq. 13 可用 summed-area tables [11]（Crow 1984）有效率計算；且這個 loss 對 t 的單調變換不變（假設 w, ŵ 已在 t-space 算好），所以套在 Euclidean t 或 normalized s 上行為相同 (p.5)。
- **stop-gradient**：對 NeRF MLP 的輸出 t 與 w 計算 ℒ_prop 時加 stop-gradient，「so that the NeRF MLP "leads" and the proposal MLP "follows" — otherwise the NeRF may be encouraged to produce a worse reconstruction of the scene so as to make the proposal MLP's job less difficult」(p.5)。結果：「The stop-gradient used in ℒ_prop makes the optimization of Θ_prop independent from the optimization of Θ_NeRF, and as such there is no need for a hyperparameter to scale the effect of ℒ_prop.」(p.7)。
- 套用範圍：ℒ_prop 施加在 NeRF histogram (t, w) 與**所有** proposal histograms (t̂^k, ŵ^k) 之間 (p.5)；本文 k = 0, 1（Eq. 16）。
- Fig. 4（p.5）：bicycle 場景某一條光線，訓練 0%、4%、100% 時 NeRF 的 (t, w)（黑）與兩組 proposal histograms（黃、橘）；縱軸 w_i/(t_{i+1} − t_i)，橫軸 s；上排兩軸裁切到場景內容附近，下排是整條光線、固定軸；weights 畫成積分為 1 的分佈。(a) 訓練開始時 weights 在 t 上均勻分佈；(b, c) NeRF weights 逐漸集中在表面、proposal weights 形成「a kind of envelope」(p.5, Fig. 4 caption)。
- 與 NeRF 的 hierarchical sampling 對照（NeRF p.8，ep02）：NeRF 的 coarse 網路是另一個被影像監督的網路（Eq. 6 的第一項），其 weights 經 normalization 後當 PDF 抽 fine samples，fine 網路在 N_c + N_f 個樣本上評估；本文改成 proposal 只預測 density、不被影像監督。

### 4.3 App. C 與 Fig. 10（p.12–13）
- 「The loss used to supervise our proposal MLP is motivated by bounds that can be established between histograms of 1D data. The bound used by our loss is guaranteed to hold if two histograms are constructed from the same underlying "true" distribution of data.」(p.12–13)。
- Fig. 10（p.13）：兩個 histograms (t, w)（橘）與 (t̂, ŵ)（藍）分別由點集 {x} 與 {x̂} 生成。(a) {x} = {x̂} 時，bound 保證是上界、loss 必為 0（圖標 ℒ_prop = 0）；(b) 20 個點中只有 16 個共用時，(t, w) 可能超過 (t̂, ŵ) 隱含的上界、產生 loss（圖標 ℒ_prop = 0.75，紅色部分）(p.13, Fig. 10 caption)。
- 注意：PDF 文字層（`pdftotext`）把 Fig. 10 caption 的「(b) If {x} ≠ {x̂}」抽成「=」；p.13 頁面圖像上是 **≠**，以圖像為準。

---

## 5. Distortion regularizer ℒ_dist（§4，p.6；Eq. 14–15）

- 動機：因為 ill-posedness，訓練出的 NeRF 常有兩種 artifact：**floaters** 與 **background collapse**，都顯示於 Fig. 5(a) (p.6)。
  - Floaters：「small disconnected regions of volumetrically dense space which serve to explain away some aspect of a subset of the input views, but when viewed from another angle look like blurry clouds」(p.6)。
  - Background collapse：「a phenomenon in which distant surfaces are incorrectly modeled as semi-transparent clouds of dense content close to the camera」(p.6)。
  - 本正則化比 NeRF 的「injecting noise into volumetric density [33]」更有效地防止兩者 (p.6, Fig. 5)。
- **Eq. 14**（定義）：
  ℒ_dist(s, w) = ∬_{−∞}^{∞} w_s(u) w_s(v) |u − v| du dv, (p.6, Eq. 14)
  其中 w_s(u) = Σ_i w_i · 𝟙_{[s_i, s_{i+1})}(u) 是由 (s, w) 定義的 step function 在 u 的內插值 (p.6)。
  - **用 normalized ray distances s，不用 t**：「because using **t** significantly upweights distant intervals and causes nearby intervals to be effectively ignored」(p.6)。
  - 原文解讀：「This loss is the integral of the distances between all pairs of points along this 1D step function, scaled by the weight w assigned to each point by the NeRF MLP.」(p.6)；稱為 "distortion"，「it resembles a continuous version of the distortion minimized by k-means (though it could also be thought of as maximizing a kind of autocorrelation)」(p.6)。
  - 最小化的行為：「This loss is minimized by setting **w** = **0** (recall that **w** sums to no more than 1, not exactly 1). If that is not possible (i.e., if the ray is non-empty), it is minimized by consolidating weights into as small a region as possible.」(p.6)。
- Fig. 6（p.6）：toy step function 上 ∇ℒ_dist 的視覺化（橫軸 s、縱軸 w，圖例 w_s(·)、∇_s ℒ_dist、∇_w ℒ_dist）；caption：這個 loss 鼓勵每條光線盡可能 compact：「1) minimizing the width of each interval, 2) pulling distant intervals towards each other, 3) consolidating weight into a single interval or a small number of nearby intervals, and 4) driving all weights towards zero when possible (such as when the entire ray is unoccupied)」(p.6, Fig. 6 caption)。
- Fig. 5（p.6）：(a) no ℒ_dist、(b) no ℒ_dist w/ noise [33]、(c) with ℒ_dist；caption：正則化抑制 floaters（在 depth map 容易辨識）並防止背景「collapse」朝相機（(a) 左下）；NeRF 的 noise-injection「only partially eliminates these artifacts, and reduces reconstruction quality (note the lack of detail in the depths of the distant trees)」(p.6, Fig. 5)。
- **Eq. 15**（有效率的形式；因為 w_s(·) 在每個區間內是常數）：
  ℒ_dist(s, w) = Σ_{i,j} w_i w_j | (s_i + s_{i+1})/2 − (s_j + s_{j+1})/2 | + (1/3) Σ_i w_i² (s_{i+1} − s_i). (p.6, Eq. 15)
  - 原文解讀：第一項最小化所有「區間中點」兩兩之間的加權距離；第二項最小化「每個區間自身大小」的加權 (p.6)。
  - 【自算】我們用 Decimal 在 3 個區間 s = [0, 1/4, 1/2, 1]、w = [0.2, 0.5, 0.3] 上以 400 格中點法做數值二重積分，比較 Eq. 14 與 Eq. 15：
    - Eq. 15 = 0.2766667（精確：0.27666…）。
    - 若 w_s(u) 在區間內取 **w_i（不除區間寬）**，Eq. 14 的數值 = 0.031823——**與 Eq. 15 不等**。
    - 若 w_s(u) 取 **w_i / (s_{i+1} − s_i)**（密度），Eq. 14 的數值 = 0.276664——與 Eq. 15 吻合（差異來自 400 格離散誤差）。
    - 所以 Eq. 15 對應的是「w_s 為密度（區間內高度 = w_i/區間寬，使區間質量 = w_i）」的 Eq. 14；而 p.6 把 w_s(u) 寫成 Σ w_i 𝟙(u)（高度 = w_i）。見第 14 節第 2 條。畫 Eq. 14 的動畫時，高度要用 w_i/(s_{i+1} − s_i)。
  - 【自算】同一個 toy 例子的分解：中點項 = Σ_{i,j} w_i w_j |m_i − m_j|，m = (0.125, 0.375, 0.75)；區間項 = (1/3) Σ w_i² Δ_i。可由腳本 `scratchpad/ep03/eq15.py` 重現（不在 repo）。
- 超參數：λ = 0.01（Eq. 16 與 p.7）。

---

## 6. 訓練與實作細節

### 6.1 模型與損失（§5，p.6–7；Eq. 16）
- 網路（「the specific model used in all experiments」，p.6）：
  - **proposal MLP：4 層、256 hidden units**；
  - **NeRF MLP：8 層、1024 hidden units**；
  - 兩者「both of which use ReLU internal activations and a softplus activation for density τ」(p.6)。
  - 取樣：proposal MLP 做「**two stages** of evaluation and resampling」，每階段 **64 samples**，產生 (ŝ^0, ŵ^0) 與 (ŝ^1, ŵ^1)；之後 NeRF MLP 做**一個階段**、**32 samples**，產生 (s, w) (p.6)。
  - 【自算】每條光線的 MLP 查詢數：proposal 2 × 64 = 128 次（小 MLP）、NeRF 32 次（大 MLP），共 160 次。對比 NeRF（ep02）每條光線 64 + 192 = 256 次（NeRF p.17）。
- **Eq. 16**（總 loss）：
  ℒ_recon(**C**(**t**), **C**\*) + λ ℒ_dist(s, w) + Σ_{k=0}^{1} ℒ_prop(s, w, ŝ^k, ŵ^k), (p.6, Eq. 16)
  「averaged over all rays in each batch (rays are not included in our notation)」(p.6)。
  - **λ = 0.01**（所有實驗）：「The λ hyperparameter balances our data term ℒ_recon and our regularizer ℒ_dist; we set λ = 0.01 in all experiments.」(p.6–7)。
  - 注意：Eq. 16 的 ℒ_recon 只有一項（NeRF MLP 的最終渲染）——沒有 Eq. 7 的 coarse／fine 兩項。
  - ℒ_prop 的 stop-gradient 使 Θ_prop 與 Θ_NeRF 的最佳化互相獨立 (p.7)。
- **ℒ_recon 用 Charbonnier loss [10]**：√( (x − x\*)² + ε² )，**ε = 0.001**；「achieves slightly more stable optimization than the mean squared error used in mip-NeRF」(p.7)。[10] = Charbonnier et al., ICIP 1994 (p.9, ref. 10)。
- **最佳化設定**（「We train our model (and all reported NeRF-like baselines) using a slightly modified version of mip-NeRF's learning schedule」，p.7）：
  - **250k iterations**；
  - **batch size 2¹⁴**；【自算】2¹⁴ = 16,384。單位沒寫；p.6 說 loss 是「averaged over all rays in each batch」，【推定】是 16,384 條光線／batch。
  - **Adam [24]**：β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁶；
  - **學習率** log-linearly 從 **2 × 10⁻³** annealed 到 **2 × 10⁻⁵**，含 **512 iterations 的 warm-up phase**；
  - **gradient clipping 到 norm 10⁻³** (p.7)。
  - 【自算】每個 iteration 的 MLP 查詢數（若 batch = 光線）：16,384 × 160 = 2,621,440。NeRF（ep02）是 4096 × 256 = 1,048,576，兩者不要混用單位。
  - 【自算】log-linear 的學習率比 = (2 × 10⁻³)/(2 × 10⁻⁵) = 100。
- **GLO 變體**：「a variant of our own model in which we use the latent appearance embedding (4 dimensions) presented in NeRF-W [6, 30] which ameliorates artifacts caused by inconsistent lighting conditions during scene capture (because our scenes do not contain transient objects, we do not benefit from NeRF-W's other components)」(p.7)。test time 把 embedding 設為 0 (p.14, App. D)。
- **對照組的訓練**：NeRF、mip-NeRF 等 NeRF-like baselines 都用上述同一套排程訓練 (p.7)。mip-NeRF 與 NeRF 用「additional positional encoding frequencies so as to bound the entire scene inside the coordinate space used by both models」(p.7)——**增加了幾個頻率沒寫**。

### 6.2 硬體與時間（p.7）
- 「For all NeRF-like models, we report train times from a TPU v2 with 32 cores [20], as well as model size」(p.7)。[20] = Jouppi et al., In-datacenter performance analysis of a tensor processing unit, ISCA 2017 (p.9, ref. 20)。
- Table 1 的 Time (hrs)：Our Model 6.89（w/GLO 6.90）；mip-NeRF 3.17；NeRF 4.16；NeRF++ 9.45；larger-MLP 版 mip-NeRF 22.71、NeRF++ 19.88 (p.7, Table 1)。完整表見 §8.2。
- Limitations 段的說法：「recovering a scene requires several hours of training on an accelerator, precluding on-device training」(p.8, §6 Limitations)。
- **推論（rendering）時間、fps、記憶體：本文完全沒寫**（見第 13 節）。
- 框架：正文沒說自己的實作框架；App. B 說「In Jax [8]」可用 `linearize` 算 Jacobian 乘法 (p.12)；baseline 之一用 JaxNeRF [13]（Deng, Barron, Srinivasan, JAX 實作的 NeRF）(p.7, Table 1 列名)。【推定】本文模型也是 JAX，但**沒有明說**。

### 6.3 簡化版模型（Blender 與 LLFF，App. D，p.13–14）
- 因為這些資料集「easier」，為了速度用簡化版：「only one round of sampling, 128 samples for the proposal MLP, 32 samples for the NeRF MLP, a proposal MLP with 4 layers and 256 hidden units, a NeRF MLP with 8 layers and 256 (or 512) hidden units, axis-aligned IPE, MSE loss, and no distortion regularizer」(p.13–14, App. D「NeRF's Blender Dataset」)。
- LLFF 用同一模型，但**不關掉**distortion regularizer，且用 Charbonnier 而非 MSE (p.14)。
- 數字見 §8.5。

---

## 7. 資料集（§6 與 App. D）

### 7.1 本文新資料集（p.7，§6 Results；p.13，App. D「Our Dataset」）
- 「We evaluate our model on a novel dataset: 9 scenes (5 outdoors and 4 indoors) each containing a complex central object or area and a detailed background.」(p.7)
- 場景名稱（只在 Table 5，p.17）：Outdoor：bicycle、flowers、garden、stump、treehill；Indoor：room、counter、kitchen、bonsai。
- 拍攝（p.7）：「During capture we attempted to prevent photometric variation by fixing camera exposure settings, minimizing lighting variation, and avoiding moving objects — we do not intend to probe all challenges presented by "in the wild" photo collections [30], only scale.」
- 相機（App. D，p.13）：兩台 mirrorless 數位相機——**outdoor** 用 **Sony NEX C-3** 配 **18–55mm** 鏡頭、用最廣的 zoom 位置；**indoor** 用 **Fujifilm X100V**、固定 **22mm** 鏡頭。每個場景以第一個相機位置為參考視角設定 ISO、white balance、快門速度、光圈、對焦，並在拍攝中鎖定。
- 光照（p.13）：outdoor 在陰天（overcast）拍，拍攝者讓影子對場景光照影響最小；indoor 靠大面積漫射光源（如日光經白牆反射），避免在場景上投影。
- 數量（p.13）：「We captured between 100 and 330 images in each scene.」；拍攝耗時「between 1 and 20 minutes, depending on whether we used burst mode or not」。**每個場景的確切張數、各場景的解析度、test 張數都沒寫**。
- 位姿（p.7、p.13）：COLMAP [45]（「as in NeRF」）；同一場景所有影像共用 intrinsics，用 OpenCV radial distortion model 標定；訓練 NeRF 前先用 COLMAP 去畸變，再用 ImageMagick 降採樣到「1.0 – 1.6 megapixels」(p.13)（頁面圖像上是範圍寫法；文字層抽成「×」）。每個場景落在哪個值沒寫。
- 測試集（p.13）：「We use 1 in 8 of the input images as our test set, regularly subsampled to cover as many viewpoints as possible.」
- 資料集的名字：論文稱「a new dataset」(p.2)、「our dataset」、「our 360 dataset」(p.8, Acknowledgements)；**沒有給正式名稱**。
- 為什麼不用 Tanks and Temples 當主要評測（App. D，p.14）：該資料集的相機 photometric properties 在同一個場景內不固定（autoexposure／auto white balance 可能變動、許多影像過曝出現 clipped RGB），使「measuring the accuracy of a view synthesis algorithm becomes an ill-posed task」(p.14)。Fig. 11（p.14）示意。

### 7.2 其他用到的資料集
- **Blender（NeRF 的合成資料集）**：「consists entirely of small synthetic objects in front of a white background」，結果在 Table 3（p.14）。
- **LLFF front-facing 場景**：Table 4（p.14）。
- **Tanks and Temples [25]**：Table 6、7（p.18）。測試場景：M60、Playground、Train、Truck (p.18, Table 7)。Playground 是「the only test-set scene that mostly consists of natural content」(p.15)。

---

## 8. 實驗數字

> 所有表格一律照 PDF 表上數字抄；【自算】的列另標。「PSNR↑ SSIM↑ LPIPS↓」＝PSNR、SSIM 越高越好，LPIPS 越低越好（表頭的箭頭，p.7）。PSNR／SSIM／LPIPS 是「mean … across the test images in our dataset」(p.7)；SSIM [49]、LPIPS [52]。

### 8.1 比較的方法（p.7）
- NeRF [33] 與 mip-NeRF [3]：都用額外的 positional encoding 頻率，使整個場景落在座標空間內 (p.7)。表中 NeRF 標 [13, 33]（JaxNeRF 實作 + 原論文）。
- NeRF++ [51]：「uses two MLPs to separately encode the "inside" and "outside" of each scene」(p.7)。
- NeRF w/ DONeRF [34] param.：用 DONeRF 的 scene parameterization（對數間距取樣、不同的 contraction）的 NeRF (p.7)。
- 放大版：mip-NeRF 與 NeRF++ 的 MLP 放大到參數量與本模型大致相符（mip-NeRF 1024 hidden units；NeRF++ 兩個 MLP 各 512 hidden units）(p.7)。
- Stable View Synthesis（SVS）[41]：非 NeRF，是「neural networks are trained on external scenes and combined with a proxy geometry produced by structure-from-motion」的 view synthesis 範式 (p.7)。
- Deep Blending [17]、Point-Based Neural Rendering [26]：用公開的 SIBR 實作 [7]，「two real-time IBR-based view synthesis approaches that also depend on an external proxy geometry」(p.7)。

### 8.2 Table 1（p.7）全部數字

| Method | PSNR↑ | SSIM↑ | LPIPS↓ | Time (hrs) | # Params |
|---|---|---|---|---|---|
| NeRF [13,33] | 23.85 | 0.605 | 0.451 | 4.16 | 1.5M |
| NeRF w/ DONeRF [34] param. | 24.03 | 0.607 | 0.455 | 4.59 | 1.4M |
| mip-NeRF [3] | 24.04 | 0.616 | 0.441 | 3.17 | 0.7M |
| NeRF++ [51] | 25.11 | 0.676 | 0.375 | 9.45 | 2.4M |
| Deep Blending [17] | 23.70 | 0.666 | 0.318 | - | - |
| Point-Based Neural Rendering [26] | 23.71 | 0.735 | 0.252 | - | - |
| Stable View Synthesis [41] | 25.33 | 0.771 | 0.211 | - | - |
| mip-NeRF [3] w/bigger MLP | 26.19 | 0.748 | 0.285 | 22.71 | 9.0M |
| NeRF++ [51] w/bigger MLPs | 26.39 | 0.750 | 0.293 | 19.88 | 9.0M |
| Our Model | 27.69 | 0.792 | 0.237 | 6.89 | 9.9M |
| Our Model w/GLO | 26.26 | 0.786 | 0.237 | 6.90 | 9.9M |

- Caption：「A quantitative comparison of our model with several prior works using the dataset presented in this paper.」(p.7, Table 1)。表的 PSNR／SSIM／LPIPS 欄用顏色標出名次（紅／橘／黃）；**caption 沒說明顏色意義**（見第 13 節）。
- 「- 」＝沒有數字：Deep Blending、PBNR、SVS 的 train time 與 model size 不列，原因：「this comparison would not be particularly meaningful」(p.7)。
- 文字結論（p.7）：
  - 「Our model outperforms all prior NeRF-like models by a significant margin, and we see a 57% reduction in mean squared error relative to mip-NeRF with a 2.17× increase in train time.」
  - 「The mip-NeRF and NeRF++ baselines that use larger MLPs are more competitive, but are ∼3× slower to train than our model and still achieve significantly lower accuracies.」
  - 「Our model outperforms Deep Blending and Point-Based Neural Rendering across all error metrics. It also outperforms SVS for PSNR and SSIM, but not LPIPS.」——歸因：「This may be due to SVS being supervised to directly minimize an LPIPS-like perceptual loss, while we minimize a per-pixel reconstruction loss.」
  - 相對 SVS／Deep Blending 的其他優點（p.7）：那些模型需要外部訓練資料、需要 MVS 套件產生的 proxy geometry（geometry 錯就可能失敗）、且不會產生「extremely detailed depth maps」；圖中「SVS depths」是 COLMAP 產生、用作模型輸入 (p.7)。
- 【自算】逐項核對（Decimal）：
  - 速度比：Our Model / mip-NeRF = 6.89 / 3.17 = **2.1735** → 與文字「2.17×」一致。
  - 放大版 mip-NeRF = 22.71 / 6.89 = **3.296**；放大版 NeRF++ = 19.88 / 6.89 = **2.885** → 與「∼3×」一致。
  - Our Model / NeRF++（原版）= 9.45 / 6.89 = 1.372（Our Model 比原版 NeRF++ **快**約 1.37 倍）。
  - 參數量比：9.9M / 0.7M = **14.14**（9.0M / 0.7M = 12.86）→ 與 p.2 的約數「∼15×」略有出入，見第 14 節第 1 條。
- **Table 1 與 Table 5 逐場景平均的核對**【自算】：把 Table 5（p.17）九個場景的數字（兩位／三位小數）用 Decimal 平均後四捨五入（half-up）到 Table 1 的位數，**11 列 × 3 指標 = 33 格中 31 格一致、2 格不一致**：
  - Point-Based Neural Rendering SSIM：九場景平均 0.734444 → 0.734；Table 1 寫 **0.735**。
  - Point-Based Neural Rendering LPIPS：九場景平均 0.252556 → 0.253；Table 1 寫 **0.252**。
  - 其餘 31 格一致（含 Our Model：PSNR 27.691111 → 27.69、SSIM 0.791667 → 0.792、LPIPS 0.237000 → 0.237；Our Model w/GLO：26.258889 → 26.26、0.786444 → 0.786、0.237000 → 0.237）。
  - 【推定】兩格差在最後一位，Table 5 本身是已四捨五入到三位的逐場景值，平均已含捨入誤差；論文沒說 Table 1 是用未捨入的逐場景值平均還是別的方式。見第 14 節第 3 條。

### 8.3 「57% mean squared error reduction」怎麼算（p.1、p.7、p.8）
- 出現三處：Abstract「reduces mean-squared error by 57% compared to mip-NeRF」(p.1)；§6「a 57% reduction in mean squared error relative to mip-NeRF with a 2.17× increase in train time」(p.7)；Conclusion「with a 57% reduction in mean-squared error compared to mip-NeRF」(p.8)。
- **論文沒有寫計算方式**。我們能重現的唯一做法【自算／推定】：用 Table 1 的平均 PSNR 差換算：MSE ∝ 10^(−PSNR/10)（PSNR 定義，峰值 = 1），所以 MSE 比 = 10^(−(PSNR_ours − PSNR_mip-NeRF)/10)。
  - Our Model 27.69 對 mip-NeRF 24.04：差 3.65 dB → MSE 比 = 10^(−0.365) = **0.4315**（Decimal 算得 0.4315…）→ 減少 **56.85%**，四捨五入 = **57%**。**與論文宣稱吻合**。
  - 對照：對 NeRF（23.85）= 58.70%；對 NeRF w/ DONeRF param.（24.03）= 56.95%。只有對 mip-NeRF 這一個是 57%（論文也只說對 mip-NeRF）。
  - 警告：Table 1 的 PSNR 是「across the test images」的平均 PSNR，不是平均 MSE 再換算。平均 PSNR 差換算出來的比值只是近似；如果改用逐場景平均 MSE（【自算】用 Table 5 九個場景的 PSNR 逐一換成 MSE，再比總和）得到的比 = 0.5143 → 減少 **48.57%**，與 57% **不同**。【推定】論文用的是平均 PSNR 差換算（或逐影像 MSE 平均），原文未說明，我們無法判定。**畫面若寫「57%」，只能註明「論文宣稱，由平均 PSNR 差 3.65 dB 換算可重現」，不可自行宣稱是逐像素 MSE 平均的結果**。
  - 逐場景（【自算】由 Table 5 的 PSNR 換算，Our Model 對 mip-NeRF）MSE 減少：bicycle 46.05%、flowers 42.72%、garden 58.50%、stump 53.23%、treehill 31.77%、room 48.71%、counter 59.82%、kitchen 73.45%、bonsai 76.72%。→ 「57%」是整體宣稱，**並非每個場景都是 57%**；treehill 只有約 32%、bonsai 約 77%。

### 8.4 Table 2：消融（p.8）每一列
消融在 **bicycle 場景**上做（「an ablation study of our model on the bicycle scene in our dataset」，p.7）。

| 列 | 設定 | PSNR↑ | SSIM↑ | LPIPS↓ | Time (hrs) | # Params |
|---|---|---|---|---|---|---|
| A | No ℒ_prop | 20.49 | 0.406 | 0.573 | 6.21 | 9.0M |
| B | No ℒ_dist | 24.41 | 0.687 | 0.300 | 7.08 | 9.0M |
| C | No ℒ_dist, w/Noise Injection | 24.00 | 0.655 | 0.328 | 7.08 | 9.0M |
| D | No Proposal MLP | 24.26 | 0.682 | 0.307 | 18.89 | 8.7M |
| E | No Prop. MLP w/[3]'s Training | 23.45 | 0.659 | 0.328 | 18.89 | 8.7M |
| F | Small NeRF MLP | 22.80 | 0.515 | 0.480 | 4.31 | 1.1M |
| G | No IPE | 23.87 | 0.664 | 0.322 | 7.08 | 9.0M |
| H | No Contraction | 23.77 | 0.642 | 0.347 | 8.79 | 10.9M |
| I | w/DONeRFs Contraction [34] | 23.99 | 0.654 | 0.334 | 7.20 | 9.0M |
| — | Our Complete Model | 24.37 | 0.687 | 0.300 | 7.09 | 9.0M |

- Caption：「An ablation study in which we remove or replace model components to measure their effect. See the text for details.」(p.8, Table 2)。
- 文字說明（p.7–8，列號對應 A–I）：
  - A) 拿掉 ℒ_prop：「significantly reduces performance, as the proposal MLP is not supervised during training」。
  - B) 拿掉 ℒ_dist：「does not substantially affect our metrics but results in "floater" artifacts in scene geometry, as shown in Figure 5」。
  - C) 用 NeRF 的 Gaussian noise 正則（**σ = 1** 注入 density）：「degrades performance (and as shown in Figure 5 is less effective at eliminating floaters)」。
  - D) 拿掉 proposal MLP、用單一 MLP 同時當場景與 proposal weights：「does not degrade performance but increases training time by ∼3×, hence our small proposal MLP」。
  - E) 拿掉 proposal MLP 並用 mip-NeRF 的訓練法（ℒ_recon 套在所有 coarse 尺度、不用 ℒ_prop）：「worsens both speed and accuracy, justifying our supervision strategy」。
  - F) 小 NeRF MLP（256 而非 1024 hidden units）：「accelerates training but reduces quality, demonstrating the value of a high-capacity model when dealing with detailed scenes」。
  - G) 拿掉 IPE、改用 NeRF 的 positional encoding：「reduces performance, showing the value in building upon mip-NeRF instead of NeRF」。
  - H) 拿掉 contraction、改增加 positional encoding 頻率來框住場景：「decreases accuracy and speed」。
  - I) 用 DONeRF 的參數化與對數間距：「reduces accuracy」。
- 【自算】相對 Complete Model（24.37／0.687／0.300／7.09 h）的差：
  | 列 | ΔPSNR | ΔSSIM | ΔLPIPS | 時間倍率 (Time / 7.09) |
  |---|---|---|---|---|
  | A | −3.88 | −0.281 | +0.273 | 0.876 |
  | B | +0.04 | 0.000 | 0.000 | 0.999 |
  | C | −0.37 | −0.032 | +0.028 | 0.999 |
  | D | −0.11 | −0.005 | +0.007 | 2.664 |
  | E | −0.92 | −0.028 | +0.028 | 2.664 |
  | F | −1.57 | −0.172 | +0.180 | 0.608 |
  | G | −0.50 | −0.023 | +0.022 | 0.999 |
  | H | −0.60 | −0.045 | +0.047 | 1.240 |
  | I | −0.38 | −0.033 | +0.034 | 1.016 |
  - D 的時間倍率 18.89 / 7.09 = **2.664**，文字寫「∼3×」（四捨五入的口語說法）；【推定】p.2 的「accelerates training by 300%」可能指的就是這組消融，論文沒說，見第 14 節第 4 條。
  - B 的 PSNR（24.41）反而比 Complete Model（24.37）高 0.04 dB（SSIM、LPIPS 相同）——與文字「does not substantially affect our metrics」一致；ℒ_dist 的價值主要在視覺上（Fig. 5）。
  - D 的 SSIM 0.682、LPIPS 0.307 比 Complete 差一點；文字說「does not degrade performance」是粗略說法（差 0.11 dB／0.005／0.007）。
- 其他消融（App. A，bicycle 場景 SSIM）：off-axis IPE 拿掉 0.687 → 0.664 (p.11)；annealing 拿掉 0.687 → 0.679 (p.11)。

### 8.5 附錄 Table 3、4（p.14）：Blender 與 LLFF

**Table 3**（p.14）：Blender dataset（NeRF 的合成物體），隨 NeRF MLP 的 hidden units 變動。

| # hidden | 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | Time (hrs) | # Params |
|---|---|---|---|---|---|---|
| 256 | mip-NeRF [3] | 33.09 | 0.961 | 0.043 | 2.89 | 0.61M |
| 256 | Our Model | 32.96 | 0.960 | 0.043 | 1.86 | 0.84M |
| 512 | mip-NeRF [3] | 33.03 | 0.964 | 0.037 | 7.03 | 2.27M |
| 512 | Our Model | 33.25 | 0.962 | 0.039 | 3.42 | 3.23M |

- Caption：「Performance on the Blender dataset used in NeRF [33] as we vary the number of hidden units in the NeRF MLP.」(p.14, Table 3)。
- 文字（p.14）：「Our model is not designed to improve accuracy on these scenes, and as such our model's accuracy is comparable to mip-NeRF across all error metrics. However, we see that (due to our use of proposal networks) our model is significantly faster to train than mip-NeRF, and that this relative speedup increases as model capacity rises.」
- 【自算】速度比（mip-NeRF / Our Model）：256：2.89 / 1.86 = **1.554**；512：7.03 / 3.42 = **2.056**。→ 「speedup increases as capacity rises」成立。

**Table 4**（p.14）：LLFF front-facing。

| # hidden | 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | Time (hrs) | # Params |
|---|---|---|---|---|---|---|
| 256 | mip-NeRF [3] | 26.93 | 0.830 | 0.177 | 2.48 | 0.61M |
| 256 | Our Model | 26.68 | 0.847 | 0.150 | 2.39 | 0.84M |
| 512 | mip-NeRF [3] | 27.01 | 0.845 | 0.148 | 6.15 | 2.27M |
| 512 | Our Model | 26.86 | 0.858 | 0.128 | 3.84 | 3.23M |

- Caption：「Performance on the dataset presented with LLFF [32] as we vary the number of hidden units in the NeRF MLP.」(p.14, Table 4)。
- 文字（p.14）：「Our model does not outperform mip-NeRF in terms of PSNR, but yields improved SSIM and LPIPs metrics and a significant speedup when the NeRF MLP is large.」
- 【自算】速度比：256：2.48 / 2.39 = **1.038**；512：6.15 / 3.84 = **1.602**。

### 8.6 附錄 Table 5（p.17）：本文資料集逐場景（11 方法 × 9 場景）

**PSNR**（欄：Outdoor＝bicycle, flowers, garden, stump, treehill；Indoor＝room, counter, kitchen, bonsai）

| 方法 | bicycle | flowers | garden | stump | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| NeRF [13,33] | 21.76 | 19.40 | 23.11 | 21.73 | 21.28 | 28.56 | 25.67 | 26.31 | 26.81 |
| NeRF w/ DONeRF [34] param. | 21.67 | 19.48 | 23.29 | 23.38 | 21.70 | 28.28 | 25.74 | 25.42 | 27.32 |
| mip-NeRF [3] | 21.69 | 19.31 | 23.16 | 23.10 | 21.21 | 28.73 | 25.59 | 26.47 | 27.13 |
| NeRF++ [51] | 22.64 | 20.31 | 24.32 | 24.34 | 22.20 | 28.87 | 26.38 | 27.80 | 29.15 |
| Deep Blending [17] | 21.09 | 18.13 | 23.61 | 24.08 | 20.80 | 27.20 | 26.28 | 25.02 | 27.08 |
| Point-Based Neural Rendering [26] | 21.64 | 19.28 | 22.50 | 23.90 | 20.98 | 26.99 | 25.23 | 24.47 | 28.42 |
| Stable View Synthesis [41] | 22.79 | 20.15 | 25.99 | 24.39 | 21.72 | 28.93 | 26.40 | 28.49 | 29.07 |
| mip-NeRF [3] w/bigger MLP | 22.90 | 20.79 | 25.85 | 23.64 | 21.71 | 30.67 | 28.61 | 29.95 | 31.59 |
| NeRF++ [51] w/bigger MLPs | 23.75 | 21.11 | 25.91 | 25.48 | 22.77 | 30.13 | 27.79 | 29.85 | 30.68 |
| Our Model | 24.37 | 21.73 | 26.98 | 26.40 | 22.87 | 31.63 | 29.55 | 32.23 | 33.46 |
| Our Model w/GLO | 23.95 | 21.60 | 25.09 | 25.98 | 21.99 | 28.24 | 28.40 | 30.81 | 30.27 |

**SSIM**

| 方法 | bicycle | flowers | garden | stump | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| NeRF [13,33] | 0.455 | 0.376 | 0.546 | 0.453 | 0.459 | 0.843 | 0.775 | 0.749 | 0.792 |
| NeRF w/ DONeRF [34] param. | 0.454 | 0.379 | 0.542 | 0.522 | 0.461 | 0.841 | 0.776 | 0.678 | 0.813 |
| mip-NeRF [3] | 0.454 | 0.373 | 0.543 | 0.517 | 0.466 | 0.851 | 0.779 | 0.745 | 0.818 |
| NeRF++ [51] | 0.526 | 0.453 | 0.635 | 0.594 | 0.530 | 0.852 | 0.802 | 0.816 | 0.876 |
| Deep Blending [17] | 0.466 | 0.320 | 0.675 | 0.634 | 0.523 | 0.868 | 0.856 | 0.768 | 0.883 |
| Point-Based Neural Rendering [26] | 0.608 | 0.487 | 0.735 | 0.651 | 0.579 | 0.887 | 0.868 | 0.876 | 0.919 |
| Stable View Synthesis [41] | 0.663 | 0.541 | 0.818 | 0.683 | 0.606 | 0.905 | 0.886 | 0.910 | 0.925 |
| mip-NeRF [3] w/bigger MLP | 0.612 | 0.514 | 0.777 | 0.643 | 0.577 | 0.903 | 0.877 | 0.902 | 0.928 |
| NeRF++ [51] w/bigger MLPs | 0.630 | 0.533 | 0.761 | 0.687 | 0.597 | 0.883 | 0.857 | 0.888 | 0.913 |
| Our Model | 0.685 | 0.583 | 0.813 | 0.744 | 0.632 | 0.913 | 0.894 | 0.920 | 0.941 |
| Our Model w/GLO | 0.687 | 0.582 | 0.800 | 0.745 | 0.619 | 0.907 | 0.890 | 0.916 | 0.932 |

**LPIPS**

| 方法 | bicycle | flowers | garden | stump | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| NeRF [13,33] | 0.536 | 0.529 | 0.415 | 0.551 | 0.546 | 0.353 | 0.394 | 0.335 | 0.398 |
| NeRF w/ DONeRF [34] param. | 0.542 | 0.539 | 0.436 | 0.492 | 0.545 | 0.368 | 0.394 | 0.410 | 0.368 |
| mip-NeRF [3] | 0.541 | 0.535 | 0.422 | 0.490 | 0.538 | 0.346 | 0.390 | 0.336 | 0.370 |
| NeRF++ [51] | 0.455 | 0.466 | 0.331 | 0.416 | 0.466 | 0.335 | 0.351 | 0.260 | 0.291 |
| Deep Blending [17] | 0.377 | 0.476 | 0.231 | 0.351 | 0.383 | 0.266 | 0.258 | 0.246 | 0.275 |
| Point-Based Neural Rendering [26] | 0.313 | 0.372 | 0.197 | 0.303 | 0.325 | 0.216 | 0.209 | 0.160 | 0.178 |
| Stable View Synthesis [41] | 0.243 | 0.317 | 0.137 | 0.281 | 0.286 | 0.182 | 0.168 | 0.125 | 0.164 |
| mip-NeRF [3] w/bigger MLP | 0.372 | 0.407 | 0.205 | 0.357 | 0.401 | 0.229 | 0.239 | 0.152 | 0.204 |
| NeRF++ [51] w/bigger MLPs | 0.356 | 0.395 | 0.223 | 0.328 | 0.386 | 0.270 | 0.270 | 0.177 | 0.230 |
| Our Model | 0.301 | 0.344 | 0.170 | 0.261 | 0.339 | 0.211 | 0.204 | 0.127 | 0.176 |
| Our Model w/GLO | 0.296 | 0.343 | 0.173 | 0.258 | 0.338 | 0.208 | 0.206 | 0.129 | 0.182 |

- Caption（p.17, Table 5）：「Here we present an expanded version of Table 1 from the main paper, where we evaluate our model and multiple NeRF and non-NeRF baselines on our new dataset, but where we report metrics for each scene separately. Though some scenes are more challenging than others, the overall ranking of all techniques on each scene is generally consistent with the ranking suggested by the average metrics.」
- 文字（p.13）：「Each technique's per-scene performance is roughly consistent with its average performance as reported in the main paper.」
- 【自算】Table 5 九場景平均對 Table 1：見 §8.2，33 格中 2 格差一位（PBNR SSIM、PBNR LPIPS）。
- 【自算】bicycle 場景的 Our Model 在 Table 5 是 24.37／0.685／0.301；Table 2「Our Complete Model」是 24.37／0.687／0.300。PSNR 相同，SSIM、LPIPS 差 0.002／0.001（Table 5 的 w/GLO 列 bicycle SSIM 才是 0.687）。見第 14 節第 5 條。
- 【自算】Our Model 對 SVS 的逐場景比較（逐格取自上方表）：
  - LPIPS（越低越好）：Our Model 只在 **stump** 較低（0.261 vs SVS 0.281）；其餘 8 個場景 SVS 較低（bicycle 0.243 vs 0.301；flowers 0.317 vs 0.344；garden 0.137 vs 0.170；treehill 0.286 vs 0.339；room 0.182 vs 0.211；counter 0.168 vs 0.204；kitchen 0.125 vs 0.127；bonsai 0.164 vs 0.176）。
  - PSNR：Our Model 在 9 個場景全部較高。
  - SSIM：Our Model 在 8 個場景較高，只有 **garden** 較低（0.813 vs 0.818）。

### 8.7 附錄 Table 6、7（p.18）：Tanks and Temples

**Table 6**（p.18）：平均。「Color Corrected」是欄群標題（右半三欄）。

| 方法 | PSNR | SSIM | LPIPS | CC PSNR | CC SSIM | CC LPIPS | Time (hrs) | # Params |
|---|---|---|---|---|---|---|---|---|
| NeRF [13,33] | 18.72 | 0.609 | 0.473 | 19.67 | 0.616 | 0.473 | 4.15 | 1.5M |
| NeRF w/ DONeRF [34] param. | 18.85 | 0.618 | 0.477 | 20.00 | 0.624 | 0.477 | 4.70 | 1.4M |
| mip-NeRF [3] | 18.86 | 0.620 | 0.463 | 19.93 | 0.625 | 0.464 | 3.23 | 0.7M |
| NeRF++ [51] | 19.32 | 0.647 | 0.425 | 20.52 | 0.652 | 0.427 | 9.71 | 2.4M |
| mip-NeRF [3] w/bigger MLP | 19.85 | 0.697 | 0.340 | 21.09 | 0.702 | 0.343 | 22.75 | 9.0M |
| NeRF++ [51] w/bigger MLPs | 19.83 | 0.693 | 0.358 | 21.15 | 0.697 | 0.362 | 19.94 | 9.0M |
| Stable View Synthesis [41] | 21.13 | 0.777 | 0.209 | 22.76 | 0.778 | 0.216 | - | - |
| Our Model | 20.52 | 0.734 | 0.301 | 21.98 | 0.737 | 0.304 | 6.61 | 9.0M |
| Our Model w/GLO | 19.65 | 0.731 | 0.280 | 22.78 | 0.761 | 0.272 | 7.09 | 9.0M |

- 「CC」＝Color Corrected（PDF 欄標題「Color Corrected」跨右側三欄；欄標題第二行只有 PSNR SSIM LPIPS 重複兩次，沒有 CC 字樣，是我們依版面加的縮寫）。
- Caption 重點（p.18）：這個資料集「exhibits significant photometric variation across images (see Figure 11), making it ill-suited to our goals」；為此另給「color corrected」指標；「Our model outperforms all NeRF baselines, but is slightly outperformed by SVS」。
- Color-corrected 指標的做法（p.15）：「before evaluating each metric we solve a per-image least squares problem that fits a quadratic polynomial expansion of the rendering's RGB values to the true image, while ignoring saturated pixels」。
- 文字（p.15）：用 color-corrected 指標時「our model slightly outperforms SVS in terms of PSNR, but underperforms SVS on SSIM and LPIPS」。【自算】對 Table 6：Our Model w/GLO 的 CC PSNR 22.78 > SVS 22.76（差 0.02 dB）；Our Model（不含 GLO）CC PSNR 21.98 < SVS。所以「our model slightly outperforms SVS in PSNR」只在 **w/GLO 變體**上成立（見第 14 節第 6 條）。

**Table 7**（p.18）：逐場景（color corrected）。

*Color Corrected PSNR*

| 方法 | M60 | Playground | Train | Truck |
|---|---|---|---|---|
| NeRF [13,33] | 17.59 | 21.72 | 19.17 | 20.21 |
| NeRF w/ DONeRF [34] param. | 17.31 | 23.13 | 18.76 | 20.81 |
| mip-NeRF [3] | 17.58 | 22.21 | 19.42 | 20.50 |
| NeRF++ [51] | 18.09 | 23.05 | 19.50 | 21.44 |
| mip-NeRF [3] w/bigger MLP | 19.14 | 23.65 | 19.82 | 21.74 |
| NeRF++ [51] w/bigger MLPs | 18.81 | 24.01 | 19.84 | 21.94 |
| Stable View Synthesis [41] | 19.94 | 25.50 | 21.76 | 23.85 |
| Our Model | 19.28 | 26.41 | 18.23 | 24.01 |
| Our Model w/GLO | 19.50 | 27.00 | 22.15 | 22.48 |

*Color Corrected SSIM*

| 方法 | M60 | Playground | Train | Truck |
|---|---|---|---|---|
| NeRF [13,33] | 0.619 | 0.624 | 0.575 | 0.646 |
| NeRF w/ DONeRF [34] param. | 0.622 | 0.659 | 0.559 | 0.657 |
| mip-NeRF [3] | 0.629 | 0.638 | 0.582 | 0.650 |
| NeRF++ [51] | 0.644 | 0.676 | 0.586 | 0.704 |
| mip-NeRF [3] w/bigger MLP | 0.694 | 0.726 | 0.642 | 0.747 |
| NeRF++ [51] w/bigger MLPs | 0.682 | 0.724 | 0.630 | 0.751 |
| Stable View Synthesis [41] | 0.756 | 0.788 | 0.731 | 0.836 |
| Our Model | 0.714 | 0.781 | 0.635 | 0.818 |
| Our Model w/GLO | 0.720 | 0.798 | 0.723 | 0.804 |

*Color Corrected LPIPS*

| 方法 | M60 | Playground | Train | Truck |
|---|---|---|---|---|
| NeRF [13,33] | 0.466 | 0.473 | 0.493 | 0.458 |
| NeRF w/ DONeRF [34] param. | 0.466 | 0.458 | 0.514 | 0.468 |
| mip-NeRF [3] | 0.462 | 0.461 | 0.483 | 0.449 |
| NeRF++ [51] | 0.432 | 0.418 | 0.473 | 0.387 |
| mip-NeRF [3] w/bigger MLP | 0.367 | 0.330 | 0.379 | 0.296 |
| NeRF++ [51] w/bigger MLPs | 0.383 | 0.348 | 0.409 | 0.308 |
| Stable View Synthesis [41] | 0.251 | 0.212 | 0.247 | 0.152 |
| Our Model | 0.341 | 0.264 | 0.389 | 0.223 |
| Our Model w/GLO | 0.330 | 0.246 | 0.284 | 0.228 |

- Caption（p.18, Table 7）：「Performance on each individual test-set scene from the "Tanks and Temples" dataset, using our color corrected metrics.」
- 文字（p.15）：「our model's improvement over SVS is most significant on the playground scene. Notably, this is the only test-set scene that mostly consists of natural content, while the other three scenes predominately feature large vehicles.」推測（原文語氣為 speculate）：SVS 可能更適合大型分段平面物體（其 proxy geometry 是分段平面的 mesh），本文模型可能更適合自然內容（樹、草、花）(p.15)。
- 【自算】Table 7 四場景平均對 Table 6 的 CC 欄：**27 格中 25 格一致、2 格不一致**：NeRF++ CC SSIM 平均 0.6525 → Table 6 寫 0.652；NeRF++ CC LPIPS 平均 0.4275 → Table 6 寫 0.427。兩格都剛好落在「第 4 位 = 5」的平手，我們的 half-up 進位得 0.653／0.428，論文寫的是 0.652／0.427。【推定】論文對平均值採截斷（round-half-even 會把 0.4275 捨成 0.428，解釋不了 0.427；只有截斷能同時解釋兩格），或用未捨入的原始值平均；不是實質差異。
- 論文自己列的 SVS 相對本文模型的優勢／劣勢（p.15）：1) SVS 在這個資料集的訓練集上訓練過、本文模型不用外部訓練資料；2) SVS 依賴外部系統的 proxy geometry、本文不需要且自己產生高品質深度圖；3) SVS 用 perceptual loss 訓練、本文只用 per-pixel RGB loss；4) 本文模型「extremely compact, and requires only 10 million parameters」，SVS 需要多個大 CNN 並存取所有訓練影像。

### 8.8 其他附錄數字
- **Fig. 1**（p.1）：同一場景（場景名未寫）(a) mip-NeRF SSIM = 0.526、(b) Our Model SSIM = 0.804；caption：mip-NeRF 在 unbounded 場景「often generates blurry backgrounds and low-detail foregrounds」。
- **Fig. 7**（p.8）：stump 場景測試影像（median ray termination distance [37] 當深度）：(b) Our Model SSIM = 0.738、(c) SVS [41, 45] 0.680、(d) NeRF++ [51] 0.622、(e) mip-NeRF [3] 0.522；(a) Ground-Truth Test-Set Image。Caption：「Compared to prior work (c-e) our renderings more closely resemble the ground-truth and our depths look more plausible (though no ground-truth depth is available).」
- **Fig. 13**（p.16）：一個 SVS 的 LPIPS 比本文低的場景（場景名未寫）：(a) Our Model PSNR = 16.67、SSIM = 0.493、LPIPS = 0.422；(b) SVS PSNR = 16.11、SSIM = 0.488、LPIPS = 0.396。Caption：「Despite SVS producing a blurry background, it achieves a lower LPIPS score, suggesting that this metric may be an unreliable signal in this setting.」；COLMAP 在遠處樹木上的重建品質差，「may explain why SVS struggles with this scene」。
  - 注意：圖中 16.67 dB 看起來遠低於 Table 5 任何場景的平均，【推定】這是單張測試影像的數字，不是場景平均。論文沒說是哪個場景、哪一張。
- LPIPS 的批評（p.13）：「LPIPS is often dramatically inconsistent with our own visual perception」；「We believe this is due to SVS having been trained to minimize a perceptual loss that resembles LPIPS」；「This is consistent with recent work that has demonstrated vulnerabilities in LPIPS [22]」。

---

## 9. 與前面各集的連結

### 9.1 NeRF（ep02）——本論文怎麼講、哪裡不同
- **原文怎麼描述 NeRF**：
  - 「Neural Radiance Fields (NeRF) synthesize highly realistic renderings of scenes by encoding the volumetric density and color of a scene within the weights of a coordinate-based multi-layer perceptron (MLP).」(p.1)
  - NeRF 的問題：「NeRF models the input to the MLP using infinitesimally small 3D points along a ray, which causes aliasing when rendering views of varying resolutions.」(p.1)
  - NeRF 原論文的場景類型：「360 degree captures of objects with masked backgrounds and on front-facing scenes where all images face roughly the same direction」；前者用 Euclidean 3D 空間，後者用 NDC (p.2)。（對照 NeRF p.17 App. A：合成場景縮放到邊長 2 的立方體、真實 forward-facing 用 NDC；兩邊說法一致。）
  - NeRF 的正則：「injecting Gaussian noise into the density head of the NeRF MLP before the rectifier [33], which encourages densities to gravitate towards either zero or infinity」(p.3)；對照 NeRF p.17（ep02 §3.2）：真實場景訓練時在 σ 輸出（ReLU 前）加 zero mean、unit variance 的 Gaussian noise。本文消融 C 寫 σ = 1 (p.8)。
  - NeRF 的 coarse-to-fine：本文批評為「wasteful, as the "coarse" rendering of the scene does not contribute to the final image」(p.2)。NeRF 的 loss 是 coarse 與 fine 兩項都用 squared error、權重相同（NeRF Eq. 6, NeRF p.9）；本文 Eq. 7 描述的 mip-NeRF 則是 coarse 項 ×1/10。
  - NeRF 的 loss：NeRF 用 total squared error（NeRF p.9）；本文用 Charbonnier（ε = 0.001），並說比 mip-NeRF 的 MSE「slightly more stable」(p.7)。
- **符號對照**：NeRF 的 density σ、transmittance T_i、weights w_i = T_i(1 − exp(−σ_i δ_i))（NeRF Eq. 5）；本文的 density τ、weights w_i = (1 − e^{−τ_i(t_{i+1}−t_i)}) e^{−Σ…}（Eq. 4）。兩者就是同一個式子（見 §2）。
- **positional encoding**：NeRF Eq. 4 的 γ(p) 有 π、sin／cos 交錯、輸入是點；本文 Eq. 1 的 IPE 輸入是 (μ, Σ)、無 π。
- **取樣數**：NeRF 的 N_c = 64、N_f = 128（NeRF p.9）、每條光線 256 次查詢（NeRF p.17）；本文 proposal 2×64 + NeRF 32 = 160 次，但其中 128 次是 4 層 256 寬的小 MLP。
- **網路大小**：NeRF 原網路 8 層 × 256 channels（+ skip 與 128 channels 的方向層），ep02【自算】單一網路約 594k 參數、coarse + fine 約 1.19M；本文 Table 1 的 NeRF 一列寫 1.5M（JaxNeRF 實作，且用了額外 positional encoding 頻率，頻率數沒寫），本文 NeRF MLP 8 層 × 1024 hidden units、Our Model 總計 9.9M（Table 1）。
- **訓練時間**：NeRF 原文：單張 V100 約 1–2 天（NeRF p.9）；本文 Table 1 的 NeRF 是 4.16 小時，但硬體是 TPU v2 32 cores、250k iterations、batch 2¹⁴，與 NeRF 原論文的 100–300k iterations、4096 rays／batch、單張 V100 **不是同一個設定**，不可直接比較。

### 9.2 mip-NeRF
- 本文是 mip-NeRF [3] 的延伸，自述：「We present an extension of mip-NeRF (a NeRF variant that addresses sampling and aliasing)」(p.1, Abstract)。
- 本文保留的：conical frustum 與 Gaussian 近似、IPE 的想法（Eq. 1）、coarse-to-fine 的 histogram 重採樣概念（Eq. 5、6）。
- 本文改的：座標空間（contraction）、取樣空間（s-space）、監督（proposal vs coarse／fine 都被影像監督）、loss（Charbonnier、加 ℒ_dist、ℒ_prop）、IPE 基底（off-axis）、重採樣細節（midpoint endpoints、annealing、dilation）。
- 數字上：mip-NeRF 在本資料集 24.04／0.616／0.441、3.17 h、0.7M (p.7, Table 1)；Our Model 27.69／0.792／0.237、6.89 h、9.9M；Blender 上持平（Table 3）、LLFF 上 PSNR 略低但 SSIM、LPIPS 較好（Table 4）。

### 9.3 Instant-NGP（ep01）
- **本論文完全沒有提到 Instant-NGP、hash encoding、occupancy grid 或任何 grid 類加速方法**：對 `pdftotext -raw` 全文不分大小寫搜尋 `instant`、`hash`、`grid`、`plenoxel`、`M.ller`（涵蓋 Müller 的各種抽出寫法）皆無結果；參考文獻 [1]–[54]（p.9–10）中因此沒有 Instant-NGP 或 Plenoxels 的條目。
- 本論文提到的加速／烘焙類工作有：PlenOctrees [50]、KiloNeRF [40]、Baking Neural Radiance Fields [18]（Hedman et al.）、DONeRF [34]、TermiNeRF [39]、NeRF in Detail [1]、NSVF [28]（p.2；此為我們對 p.2 引用的整理，不保證窮盡）。評語：「Several works have attempted to distill or "bake" a trained NeRF into a format that can be rendered quickly [18,40,50], but these techniques do not accelerate training.」(p.2)；NSVF「does not significantly reduce training time [28]」(p.2)。
- 【推定】時間順序：本論文 v1 在 2021-11-23，Instant-NGP 的 arXiv 在 2022-01（ep01 事實表：arXiv:2201.05989），本文 v3（2022-03-25）仍沒有引用它。這是「參考文獻裡沒有」的事實；至於作者是否知道，無從判斷。
- 所以：**不要在畫面或旁白寫「這篇論文比較了 Instant-NGP」或「作者回應 Instant-NGP」**。兩者的關聯只能由我們自己說明：NGP 加速的是 encoding 與 ray marching（hash grid + occupancy grid），本文加速的是 sampling 的結構（proposal MLP 蒸餾）並處理 unbounded 場景——這是我們的比較，要標【推定】。
- 速度對照【自算】（只作為提醒，不要直接比）：NGP Table 2 的 mip-NeRF 列標「∼hours」（NGP p.10），本文 Table 1 的 mip-NeRF 是 3.17 小時、Our Model 6.89 小時（TPU v2 32 cores，本資料集）；兩篇的資料集、硬體、場景範圍都不同。

---

## 10. 效能宣稱與其硬體條件

- 訓練時間：只在 Table 1（p.7）與 Table 6（p.18）以「Time (hrs)」給出，硬體為「a TPU v2 with 32 cores [20]」(p.7)；Table 3、4（p.14）也有 Time (hrs)，硬體沒另寫，【推定】同上。
- 本模型相對 mip-NeRF 的訓練時間：2.17×（Table 1, p.7）；p.2 說「∼2×」；相對「放大 MLP 的 mip-NeRF」約 3.3×、相對「放大 MLP 的 NeRF++」約 2.9× 更快（Table 1：22.71／19.88 對 6.89 小時）。
- 對 NeRF in Detail [1]：「only achieves a speedup of 25%, while our approach accelerates training by 300%」(p.2)。（比較對象是他們各自的 baseline，原文沒說「300%」從哪個表算出，見第 14 節第 4 條。）
- 「Efficiency」的關鍵設計：「a large NeRF MLP that is evaluated relatively few times, alongside a small proposal MLP that is evaluated many more times」(p.2)。【自算】NeRF MLP 每光線 32 次、proposal MLP 每光線 128 次（見 §6.1）。
- **渲染（推論）速度、每張圖渲染時間、fps、記憶體使用：本文沒有任何數字**；只在 Limitations 說訓練需要數小時的 accelerator、無法 on-device 訓練 (p.8)，並在 App. E 說「test-time rendering can be accelerated significantly [18]」(p.15)。
- 訓練能耗：App. E 提到 NeRF 訓練「requires multiple hours of optimization on an accelerator」、「requires energy, and this may be of concern if that energy was produced in a way that damages the climate」(p.15)；沒有給出能耗數字。

---

## 11. 論文自己承認的限制與 future work

論文沒有獨立的 Limitations 章節；有一段在 §6 末（p.8，標題「Limitations.」）：
1. **細節遺失**：「Some thin structures and fine details may be missed, such as the tire spokes in the bicycle scene (Figure 5), or the veins on the leaves in the stump scene (Figure 7).」(p.8)
2. **相機離中心太遠**：「View synthesis quality will likely degrade if the camera is moved far from the center of the scene.」(p.8)
3. **訓練成本**：「like most NeRF-like models, recovering a scene requires several hours of training on an accelerator, precluding on-device training」(p.8)。
4. 其他（來自正文與附錄，非「Limitations」標題）：
   - 不是為生成式模型設計，但「our contributions may be useful for generative approaches that build on NeRF」(p.15, App. E)。
   - Tanks and Temples 上被 SVS 小幅超越（color-corrected 指標，p.15, p.18）；本模型的 w/GLO 變體在原始指標上表現差，因為它學的是 photometric average (p.14)。
   - 在 LPIPS 上輸給 SVS（Table 1），作者歸因於 SVS 直接最小化類似 LPIPS 的 perceptual loss (p.7)，並主張 LPIPS 在此不可靠 (p.13, p.16, Fig. 13)。
5. **潛在負面影響**（App. E，p.15）：與生成式模型結合可能製造 deep fakes；可能被用來建構監控系統；可能影響視覺特效藝術家的就業；訓練耗能。
- Future work：論文**沒有**獨立的 future work 段落；Conclusion（p.8）只是總結：「We have presented mip-NeRF 360, a mip-NeRF extension designed for real-world scenes with unconstrained camera orientations. Using a novel Kalman-like scene parameterization, an efficient proposal-based coarse-to-fine distillation framework, and a regularizer designed for mip-NeRF ray intervals, we are able to synthesize realistic novel views and complex depth maps for challenging unbounded real-world scenes, with a 57% reduction in mean-squared error compared to mip-NeRF.」

---

## 12. 授權

### 12.1 論文本身
- arXiv 頁授權連結：http://arxiv.org/licenses/nonexclusive-distrib/1.0/ （arXiv 的 non-exclusive license to distribute 1.0，不是 Creative Commons；來源：https://arxiv.org/abs/2111.12077 的 HTML，2026-12-03 讀取，頁面含「view license」連結，連結目標網址為上列）。
- PDF 本身：對 `pdftotext -raw` 全文搜尋 `licen`、`copyright`、`redistribut`、`permission` 皆無結果（p.1 頁面影像上也沒有任何版權聲明或「Not for redistribution」字樣）。
- 結論：非 CC，arXiv 只取得散布權；本頻道規則：論文圖表**一律重畫**並標出處（「Redrawn from Barron et al., Mip-NeRF 360, Fig. N」），不截圖、不轉載 PDF 頁面、不轉載其渲染影像。

### 12.2 論文對 code／資料／權重的說法
- **論文正文與附錄沒有任何關於 code、資料集或模型權重釋出的說法**：搜尋 `code`、`release`、`github`、`available`、`license` 只命中 (1) 引用 JAX 與 JaxNeRF 的 GitHub 網址（參考文獻 [8] http://github.com/google/jax、[13] JaxNeRF http://github.com/google-research/google-research/tree/master/jaxnerf，p.9）；(2) 「publicly available SIBR implementations [7]」（p.7）；(3) 「publicly available COLMAP software」（p.13）。**沒有**「我們將釋出 code／data」的承諾。
- arXiv 頁 Comments 欄只有指向專案頁 https://jonbarron.info/mipnerf360/ 的連結；**我們沒有打開該專案頁**，所以專案頁有沒有放 code、資料或授權：未查。
- 依本頻道規則（不抓任何其他資源），本集**不查、不下載**官方 code、資料集、權重與影像。
- 補充（避免誤用）：
  - 論文的所有圖（Fig. 1–13）都是作者的渲染、拍攝照片或第三方方法（SVS、NeRF++ 等）的結果，授權不明 → 一律不使用其影像；
  - Tanks and Temples 資料集的影像（Fig. 11、12）是第三方資料，其授權本篇不涉及；
  - 本資料集的拍攝照片版權／授權：**沒寫**。

### 12.3 本集的使用規則（沿用系列慣例）
- 可用：論文的數字、公式、文字敘述（改寫成我們的話；必要時短引用並標頁碼）、我們自己依論文公式與數字算出的結果（標【自算】）。
- 不可用：作者的官方程式碼、權重、資料集、論文的圖片與渲染結果；所有畫面與實驗結果只來自我們自己的 pure-PyTorch 程式碼。
- 公式／表格的呈現：重新排版或重畫並標出處，不裁切 PDF。

---

## 13. 沒找到（論文沒寫，不可猜）

1. **L（positional encoding 頻率數）**：Eq. 1 寫 ℓ = 0 … L−1，但本篇沒有給 L 的值；也沒說 NeRF／mip-NeRF baseline「additional positional encoding frequencies」多了幾個 (p.7)。IPE 輸出維度因此未知。
2. **t_n、t_f（near／far）的數值**：Eq. 5、11 只用符號。
3. **視角方向的處理**：Eq. 2 後面只說「The view direction d is also provided as input to the MLP, but we omit this for simplicity」(p.3)；方向怎麼編碼、NeRF MLP 的輸出頭結構（color head 幾層、寬度）都沒寫。
4. **「8 layers」到底怎麼數**：NeRF MLP「8 layers and 1024 hidden units」(p.6)，是否含輸出層、是否有 skip connection、density／color 頭怎麼接：沒寫。
5. **9.9M 與 9.0M 參數量的差**：Table 1 寫 9.9M，Table 2、Table 6 的 Our Complete Model／Our Model 寫 9.0M，文字寫「10 million parameters」(p.15)；為什麼不同沒說明。
6. **batch size 2¹⁴ 的單位**（rays 或 samples）：沒寫；Eq. 16 後的「averaged over all rays in each batch」(p.6) 支持是 rays，但未明說。
7. **57% 的計算方式**：見 §8.3。
8. **Table 1 紅／橘／黃顏色的意義**：caption 沒說；【推定】是各指標前三名（Table 2 同）。
9. **資料集的名字、釋出與授權**；每個場景的確切影像張數、test 張數、各場景實際解析度、各場景的 near／far 或場景尺度。
10. **推論（rendering）時間／fps／記憶體**。
11. **Fig. 1、Fig. 5、Fig. 13 的場景名稱與影像編號**：這三張圖的 caption 都沒寫場景名。Fig. 4 caption 寫 bicycle、Fig. 7 caption 寫 stump。Fig. 5 只能由 p.8 的「the tire spokes in the bicycle scene (Figure 5)」推出是 bicycle【推定】。
12. **訓練的實際牆鐘時間分布**：只有 Table 1 的平均小時；單場景的時間未列。
13. **隨機種子、重複實驗、變異數、信賴區間**：全文沒有；所有表都是單次數字。
14. **不同 camera 在 indoor／outdoor 之間的解析度差異**對評測的影響：未討論。
15. **為什麼選 λ = 0.01、b = 10、a = 0.5、b = 0.0025**：沒有敏感度分析（只有 off-axis 與 annealing 各自的單一消融數字，且僅 SSIM，bicycle 場景）。
16. **ℒ_dist 與 ℒ_prop 各自在各層（k = 0, 1）的 weight**：Eq. 16 中 ℒ_prop 兩層係數都是 1（無係數），ℒ_dist 只套在最終 (s, w)；其他組合沒做消融。
17. **會議名稱／發表處**：見 §0。

---

## 14. 論文內前後不一致或需要小心的地方

1. **「total capacity ∼15×」vs Table 1 的參數量**【約數，與參數量比對略有出入／自算】：p.2 寫「our whole model's total capacity is significantly larger than mip-NeRF's (∼15×)」，原文本身就是約數。Table 1（p.7）：Our Model 9.9M／mip-NeRF 0.7M = **14.14**；Table 2／6 的 9.0M／0.7M = **12.86**。「15×」可能是粗估、或另有算法（例如以不同的參數計數、或含 proposal MLP 的什麼組合），論文沒說明。→ 影片若用，寫「約 14 倍（9.9M 對 0.7M，Table 1）」或直接寫參數量，不寫「15×」。
2. **Eq. 14 與 Eq. 15 對 w_s 的定義不同**【自算】（§5）：Eq. 14 說 w_s(u) = Σ w_i 𝟙[s_i, s_{i+1})(u)（區間內高度 = w_i），但 Eq. 15（含 (1/3) Σ w_i²(s_{i+1} − s_i) 這項）在「w_s 為密度、區間內高度 = w_i/(s_{i+1} − s_i)」時才等於 Eq. 14：同一個 toy 例子 Eq. 15 = 0.2766667、Eq. 14（密度解讀）= 0.276664、Eq. 14（原文字面，高度 = w_i）= 0.031823。→ 動畫要畫「ℒ_dist 是區間質量（w_i）兩兩乘上中點距離」時用 Eq. 15 的形式；要畫 Eq. 14 的積分時，step function 的高度要用 w_i/(區間寬)。論文沒說明這個差異。
3. **Table 1 與 Table 5 的平均**【自算】：33 格中 2 格差一位（Point-Based Neural Rendering SSIM：Table 1 寫 0.735、九場景平均 0.734444；LPIPS：Table 1 寫 0.252、平均 0.252556 → 0.253）。Table 6 與 Table 7 的 CC 欄：27 格中 2 格差一位（NeRF++ CC SSIM 0.6525 vs 表 0.652；CC LPIPS 0.4275 vs 表 0.427，皆為四捨五入的平手）。差距 ≤ 0.001，不影響任何結論；畫面一律照 Table 1／Table 6 原表。
4. **「accelerates training by 300%」**(p.2)：p.2 寫 NeRF in Detail「only achieves a speedup of 25%, while our approach accelerates training by 300%」。論文沒說 300% 的算式或對應哪個表。Table 2 的 D 列（拿掉 proposal MLP）時間倍率 2.664×、E 列同為 18.89 小時（【自算】18.89 / 7.09 = 2.664）：「speedup of 300%」若指 3× 是 +200%、若指快 4×（+300%）則大於任何表上的倍率。【推定】指的是 D／E 消融的「∼3×」，但嚴格說「300% 加速」與 2.664× 不吻合。→ 影片不引用「300%」；要說就說「約 2.7 倍（Table 2 D 列 18.89 小時對 7.09 小時）」。
5. **Table 2 的 Complete Model 與 Table 5 的 bicycle**【不一致／自算】：PSNR 24.37 兩邊相同；SSIM：Table 2 = 0.687，Table 5 Our Model = 0.685（w/GLO = 0.687）；LPIPS：Table 2 = 0.300，Table 5 Our Model = 0.301（w/GLO = 0.296）。App. A 引用「SSIM for the bicycle scene falling from 0.687 to 0.664/0.679」(p.11)，基準 0.687 與 Table 2 一致。【推定】Table 2 與 Table 5 可能是不同次訓練的結果；論文沒說。時間也不同：Table 2 的 Complete Model 7.09 小時（bicycle）對 Table 1 的 Our Model 6.89 小時（九場景平均）。
6. **「our model slightly outperforms SVS in terms of PSNR」**(p.15)：只在 Table 6 的 **Our Model w/GLO** CC PSNR（22.78 vs SVS 22.76）成立；不含 GLO 的 Our Model 是 21.98，低於 SVS 的 22.76。逐場景（Table 7 CC PSNR）：Our Model 只贏 Playground（26.41 vs 25.50）與 Truck（24.01 vs 23.85）；w/GLO 贏 Playground（27.00 vs 25.50）與 Train（22.15 vs 21.76）。→ 不要把這句寫成「全面勝過 SVS」。
7. **Table 1 的 SVS 比較**：「It also outperforms SVS for PSNR and SSIM, but not LPIPS」(p.7)——對 Table 1 平均成立（27.69 > 25.33、0.792 > 0.771、LPIPS 0.237 > 0.211）。逐場景（Table 5，§8.6 的【自算】）：PSNR 9 個場景全贏；SSIM 在 garden 輸（0.813 vs 0.818）；LPIPS 只在 stump 贏。→ 說「平均」時用 Table 1；說「每個場景」要照 §8.6 的逐場景比較，不可概括成全面勝出。
8. **重採樣步驟的敘述**：正文 App. A「Sampling」說「We sample n sorted values from the coarse histogram, and then use the midpoints of each adjacent sample pair as the endpoints」，而 Fig. 9 caption 寫「draw n + 1 sorted random values (red ticks) and use the midpoints of those samples as the endpoints of intervals (red boxes)」(p.12)。n 與 n + 1 差一個；mip-NeRF 取 n + 1 個值當端點（藍），本文取 n 個值（正文）或 n + 1 個（Fig. 9 caption）。且正文還說要把第一個與最後一個樣本對端點「reflect」處理邊界。→ 動畫若要畫這個步驟，註明「論文兩處寫法差一個樣本」。
9. **「multiplying this time by an additional ∼40×」**(p.2)【約數，與算式略有出入】：原文是約數「∼40×」。前一句說 Martin-Brualla et al. 把 MLP hidden units 加倍、MLP 評估次數 ×8。【自算】hidden units ×2 → 單次評估的 MLP 乘加量約 ×4（隱藏層權重數 ∝ 寬度²），4 × 8 = 32；若只算寬度 ×2、評估 ×8 = 16。兩種算法都只和「∼40×」量級相近；論文沒給 40 的算式，屬於約數而非矛盾。→ 不引用「40×」。
10. **PDF 文字層與圖像不同的符號**：Fig. 10 caption 的「≠」被抽成「=」（見 §4.3，已用 p.13 圖像確認是 ≠）；p.13 的「1.0 – 1.6 megapixels」被抽成「×」（見 §7.1）。引用文字層的片段前先看圖像。
11. **ℒ_recon 在 Eq. 16 與 Eq. 7 的差異**：Eq. 7（mip-NeRF）有 coarse 與 fine 兩項（coarse × 1/10）；Eq. 16（本文）只有一項，沒有 coarse 項。上畫面比較兩者時不要把 1/10 當成本文模型的一部分。
12. **符號撞名**：本文的 τ 是 density（NeRF 是 σ）；ŵ、ŝ 是 proposal 的 weights 與 normalized 距離，w、s 是 NeRF MLP 的；t^c／t^f 是 coarse／fine 距離（Eq. 5、6），與 Eq. 16 的 **t**（NeRF 的 t）不同；ε 同時用於 Charbonnier（0.001）、Adam（10⁻⁶）、dilation（ε_k，Eq. 20）三處；b 同時是 Schlick bias（b = 10）與 dilation 的絕對量（b = 0.0025）。畫面上若同時出現要分開標註。
13. **Table 1 的 NeRF 列 ≠ NeRF 原網路**：Table 1 的「NeRF [13, 33]」是 JaxNeRF 實作並加了額外 positional encoding 頻率（p.7），1.5M 參數；與 NeRF 原論文的網路（ep02 【自算】coarse + fine 約 1.19M）不是同一個東西。畫面標「NeRF（本論文的重現設定）」。
14. **train time 的 Time (hrs)**：Table 1 的 Time 來自「TPU v2 with 32 cores」(p.7)；不同方法是否在同一硬體上都跑過，論文說「For all NeRF-like models, we report train times from a TPU v2 with 32 cores」，即 NeRF-like 都在 TPU 上；SVS、Deep Blending、PBNR 不列。跨論文（NeRF 的 V100 單卡 1–2 天；NGP 的 RTX 3090 數秒到數分鐘）一律不要直接比。
15. **Table 3 與 Table 4 的 # hidden 欄**：p.14 頁面圖像上「256」「512」是跨兩列（mip-NeRF 與 Our Model）的合併儲存格，上面兩列 = 256、下面兩列 = 512；文字層把它們放在兩列之間，容易讀錯。上表已依圖像歸類。
16. **PDF 文字層的亂碼**：raw 文字中希臘字母與「×」等會變成亂碼字元（例如「8�」「(�, )」）；本表的公式都已用頁面圖像核對符號（p.3–6、p.11–12），數字則用兩種抽取方式的多重集合比對確認一致。公式中的符號（τ、μ、Σ、Θ、ℓ、λ、ε、σ）以頁面圖像為準。
