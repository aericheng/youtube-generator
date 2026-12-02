# 事實表：NeRF（系列 4 第二集）

> 用途：寫大綱、逐字稿與做動畫時，每個數字、公式都從這裡取，並沿用這裡的出處標法。
> 整理日期：2026-12-02。整理方式：逐頁讀兩份 PDF 的頁面影像，數字再用 `pdftotext -raw` 抽出的文字逐一比對；表格平均值用腳本重算（Decimal，不經浮點）。

## 0. 版本與出處標法

- **論文**：Ben Mildenhall\*, Pratul P. Srinivasan\*, Matthew Tancik\*, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. arXiv:2003.08934 **v2**（2020-08-03 送出，Mon, 3 Aug 2020 22:17:31 UTC；v1 是 2020-03-19）。https://arxiv.org/abs/2003.08934 （2026-12-02 讀 arXiv abs 頁的 Submission history，最新版就是 v2）。
  - \* 前三位作者同等貢獻：「Authors contributed equally to this work.」(p.1, footnote)。
  - 單位：¹UC Berkeley、²Google Research、³UC San Diego (p.1)。Mildenhall、Srinivasan、Tancik、Ng 是 1；Barron 是 2；Ramamoorthi 是 3 (p.1)。
- **會議**：arXiv Comments 寫「ECCV 2020 (oral). Project page with videos and code: http://tancik.com/nerf」。arXiv 頁**沒有** Journal reference 欄；arXiv DOI 10.48550/arXiv.2003.08934。PDF 本身**沒有**寫會議名稱（全文搜尋 ECCV 只出現在參考文獻）。
- **引用寫法**（依 PDF 的作者順序＋arXiv Comments 的會議）：Mildenhall, B., Srinivasan, P.P., Tancik, M., Barron, J.T., Ramamoorthi, R., Ng, R.: NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. In: ECCV (2020). arXiv:2003.08934。【推定】會議版頁碼與 DOI 不在我們讀的兩個來源裡，要用就另查。
- **本表依據的 PDF**：`s4/ep02/paper-nerf.pdf`，從 https://arxiv.org/pdf/2003.08934v2 下載（2026-12-02），PDF 左側浮水印 `arXiv:2003.08934v2 [cs.CV] 3 Aug 2020`，共 **25 頁**（pdfinfo），8,274,228 bytes，pdfTeX 產生。
- **頁碼**：「p.N」＝PDF 第 N 頁＝頁首印的頁碼（p.2 頁首印 2，p.25 印 25，兩者一致）。正文 p.1–14，參考文獻 p.15–17，附錄 A–D 在 p.17–25。
- **Instant-NGP**：沿用第一集的 `s4/ep01/paper.pdf`（arXiv:2201.05989 v2，15 頁）。本表寫成「NGP p.N」，N＝PDF 頁＝期刊頁碼 102:N。本表所有 NGP 數字都在 2026-12-02 回 PDF 頁面影像重新核對過，不是抄第一集事實表。
- **標記**：
  - `(p.X, §Y / Table Z / Fig. N / Eq. n)`＝NeRF 論文原文；`(NGP p.X, …)`＝Instant-NGP 原文。
  - 【自算】＝論文沒寫，是我們依論文公式或數字計算的（附算式）。
  - 【推定】＝論文沒明說，我們依上下文推斷的。
  - 【不一致】＝論文內或兩篇之間對不上，見第 14 節。

---

## 1. 問題設定

### 1.1 一句話
- 用一個稀疏的輸入視角集合，最佳化一個連續的 volumetric scene function，合成複雜場景的新視角 (p.1, Abstract)。
- 場景用全連接（non-convolutional）深度網路表示；輸入是一個連續 5D 座標（空間位置 (x, y, z) 與視角方向 (θ, φ)），輸出是該位置的 volume density 與 view-dependent emitted radiance (p.1, Abstract)。
- 「Because volume rendering is naturally differentiable, the only input required to optimize our representation is a set of images with known camera poses.」(p.1, Abstract)

### 1.2 輸入、輸出的確切定義（§3，p.4–5）
- 「We represent a continuous scene as a 5D vector-valued function whose input is a 3D location **x** = (x, y, z) and 2D viewing direction (θ, φ), and whose output is an emitted color **c** = (r, g, b) and volume density σ.」(p.4, §3)
- 「In practice, we express direction as a 3D Cartesian unit vector **d**.」(p.4–5, §3；句子從 p.4 最後一行跨到 p.5) → 網路實際吃的是 x（3 個數）＋ d（3 個數），不是 (θ, φ) 兩個角度。【不一致】的說法差異見第 14 節第 6 條。
- 網路寫成 F_Θ : (**x**, **d**) → (**c**, σ)，最佳化權重 Θ (p.5, §3)。
- Introduction 的說法：density「acts like a differential opacity controlling how much radiance is accumulated by a ray passing through (x, y, z)」(p.1, §1)；把這個表示稱為 *neural radiance field* (NeRF) (p.1, §1)。

### 1.3 需要哪些已知資訊（相機位姿從哪來）
- 每個場景各自最佳化一個網路；只需要「a dataset of captured RGB images of the scene, the corresponding camera poses and intrinsic parameters, and scene bounds」(p.8–9, §5.3)。
- 原文：「(we use ground truth camera poses, intrinsics, and bounds for synthetic data, and use the COLMAP structure-from-motion package [39] to estimate these parameters for real data)」(p.9, §5.3)。[39] = Schönberger & Frahm, Structure-from-motion revisited, CVPR 2016 (p.16, ref. 39)。
- 場景範圍（App. A「Volume Bounds」，p.17）：
  - 合成場景：把場景縮放到以原點為中心、邊長 2 的立方體內，只在這個 bounding volume 內查詢。
  - 真實場景：內容可能從最近點延伸到無限遠，所以用 normalized device coordinates (NDC) 把這些點的深度範圍映到 [−1, 1]；這會把光線起點移到場景的 near plane、把透視光線變平行光線、改用 disparity（inverse depth），所有座標都有界 (p.17, App. A)。NDC 推導在 App. C（p.19–21, Eq. 7–26）。
  - App. C 末段的細節 (p.21)：真實 forward-facing 場景假設 far bound 為無限遠（「this costs us very little since NDC uses the z dimension to represent *inverse* depth, i.e., disparity」），此時 a_z = 1、b_z = 2n (Eq. 23–24)；實作上先把光線原點移到 near plane z = −n：o_n = o + t_n d，t_n = −(n + o_z)/d_z，轉成 NDC 光線後 t′ 在 0 到 1 線性取樣，等於在原空間的 disparity 上從 n 到 ∞ 線性取樣 (p.21)。

### 1.4 整體流程（p.2, §1；p.5, Fig. 2）
1. march camera rays，產生一組取樣的 3D 點；
2. 把點與對應的 2D 視角方向送進網路，輸出顏色與密度；
3. 用 classical volume rendering 把顏色與密度累積成 2D 影像 (p.2, §1)。
- 因為可微，用 gradient descent 最小化每張觀測影像與對應渲染視角的誤差 (p.2, §1)。
- Fig. 2 (p.5) 四格：(a) 沿 camera ray 取樣 5D 座標（Input: Position + Direction）、(b) MLP F_Θ 輸出 color + density (RGBσ)、(c) volume rendering 合成影像、(d) Rendering Loss：與 ground truth 的殘差 ‖·−g.t.‖²₂ (p.5, Fig. 2 與 caption)。
- 論文自稱的三項技術貢獻：5D neural radiance field 表示（basic MLP）、基於 classical volume rendering 的可微渲染程序（含 hierarchical sampling）、positional encoding (p.2–3, §1)。

---

## 2. Volume rendering（§4，p.5–6；Eq. 1–3）

### 2.1 光線與連續積分（Eq. 1，p.5）
- 光線：camera ray **r**(t) = **o** + t**d**，near／far bound 為 t_n、t_f (p.5, §4)。
- 「The volume density σ(**x**) can be interpreted as the differential probability of a ray terminating at an infinitesimal particle at location **x**.」(p.5, §4)
- **Eq. 1**（逐字）：
  C(**r**) = ∫_{t_n}^{t_f} T(t) σ(**r**(t)) **c**(**r**(t), **d**) dt, where T(t) = exp( − ∫_{t_n}^{t} σ(**r**(s)) ds ). (p.5, Eq. 1)
- T(t) 的定義原文：「The function T(t) denotes the accumulated transmittance along the ray from t_n to t, *i.e.*, the probability that the ray travels from t_n to t without hitting any other particle.」(p.6, §4)
- 渲染一個視角＝對虛擬相機每個像素的 camera ray 估計 C(**r**) (p.6, §4)。
- 出處：「classical volume rendering [16]」(p.5, §4)；[16] = Kajiya & Von Herzen, Ray tracing volume densities, SIGGRAPH 1984 (p.15, ref. 16)。

### 2.2 Stratified sampling（Eq. 2，p.6）
- 為什麼不用 deterministic quadrature：通常用於離散 voxel grid，會把表示的解析度限制住，因為 MLP 只會在固定的離散位置被查詢 (p.6, §4)。
- 做法：把 [t_n, t_f] 切成 N 個等距 bin，每個 bin 內均勻隨機抽一個樣本 (p.6, §4)：
  **Eq. 2**：t_i ∼ 𝒰[ t_n + ((i−1)/N)(t_f − t_n), t_n + (i/N)(t_f − t_n) ]. (p.6, Eq. 2)
- 理由原文：stratified sampling「enables us to represent a continuous scene representation because it results in the MLP being evaluated at continuous positions over the course of optimization」(p.6, §4)。

### 2.3 離散求和（Eq. 3，p.6）與 alpha compositing
- 用 Max [26] 的 volume rendering review 裡的 quadrature rule 估計 C(**r**) (p.6, §4)；[26] = Max, Optical models for direct volume rendering, IEEE TVCG 1995 (p.16, ref. 26)。
- **Eq. 3**（逐字）：
  Ĉ(**r**) = Σ_{i=1}^{N} T_i (1 − exp(−σ_i δ_i)) **c**_i, where T_i = exp( − Σ_{j=1}^{i−1} σ_j δ_j ), (p.6, Eq. 3)
- 「where δ_i = t_{i+1} − t_i is the distance between adjacent samples.」(p.6)
- **alpha compositing 的說法**（逐字）：「This function for calculating Ĉ(**r**) from the set of (**c**_i, σ_i) values is trivially differentiable and reduces to traditional alpha compositing with alpha values α_i = 1 − exp(−σ_i δ_i).」(p.6)
- 注意：論文**沒有**把 Eq. 3 改寫成含 α_i 的式子；α_i 只出現在這句話裡。【自算】代入後 T_i = Π_{j<i}(1 − α_j)，Ĉ = Σ T_i α_i c_i——這是我們的改寫，上畫面要標【自算】。

---

## 3. 網路架構

### 3.1 正文版本（p.5, §3）
- 「We encourage the representation to be multiview consistent by restricting the network to predict the volume density σ as a function of only the location **x**, while allowing the RGB color **c** to be predicted as a function of both location and viewing direction.」(p.5, §3)
- 「the MLP F_Θ first processes the input 3D coordinate **x** with 8 fully-connected layers (using ReLU activations and 256 channels per layer), and outputs σ and a 256-dimensional feature vector. This feature vector is then concatenated with the camera ray's viewing direction and passed to one additional fully-connected layer (using a ReLU activation and 128 channels) that output the view-dependent RGB color.」(p.5, §3)
- 正文**沒有**提 skip connection 與輸出 activation；這兩個只在附錄 Fig. 7（下一小節）。
- 方向的作用：Fig. 3（Ship 場景，p.6）視覺化 view-dependent emitted radiance；Fig. 4（p.7）顯示「a model trained without view dependence (only **x** as input) has difficulty representing specularities」(p.5, §3)。

### 3.2 完整版本：附錄 Fig. 7（p.18，App. A 指向它）
- App. A：「Fig. 7 details our simple fully-connected architecture.」(p.17)
- Fig. 7 圖與 caption（p.18）：
  - 輸入 γ(**x**)，圖上標 **60** 維；經過 **8 個** fully-connected ReLU 層，每層 **256** channels。
  - **Skip connection**：「We follow the DeepSDF [32] architecture and include a skip connection that concatenates this input to the fifth layer's activation.」——圖上 γ(**x**) 60 以「+」接在第 5 個 256 方塊上方。
  - 「An additional layer outputs the volume density σ (which is rectified using a ReLU to ensure that the output volume density is nonnegative) and a 256-dimensional feature vector.」——圖上這一層是橘色箭頭（no activation）進入的 256 方塊，上方輸出 σ。
  - 這個 feature vector 與 γ(**d**)（圖上 **24** 維）串接，經過一層 **128** channels 的 ReLU 層。
  - 「A final layer (with a sigmoid activation) outputs the emitted RGB radiance at position **x**, as viewed by a ray with direction **d**.」
  - 圖例：綠＝輸入向量、藍＝中間 hidden layer、紅＝輸出向量；黑箭頭＝ReLU、橘箭頭＝無 activation、黑虛線箭頭＝sigmoid；「+」＝向量串接 (p.18, Fig. 7 caption)。
- 【自算】60 = 3 座標 × 2（sin, cos）× L = 10；24 = 3 分量 × 2 × L = 4。與 Eq. 4（不含原始輸入本身）一致。
- 【自算】參數量（依 Fig. 7，含 bias；skip 讓第 6 層輸入為 256 + 60 = 316）：一個網路（依 caption「concatenates this input to the fifth layer's activation」的層序：第 1 層吃 60 維、第 2–5 層各 256→256、第 6 層吃 316 維、第 7–8 層各 256→256）= 60·256+256 + 4·(256·256+256) + (316·256+256) + 2·(256·256+256) + (256+1) + (256·256+256) + (280·128+128) + (128·3+3) = **593,924**。coarse + fine 兩個網路 = **1,187,848**；以 float32 計 = 4,751,392 bytes ≈ **4.75 MB**，與論文「5 MB for the network weights」(p.13) 相符。論文本身**沒有**寫參數個數，也沒寫用 float32。
- 其他實作細節（App. A「Training Details」，p.17）：真實場景訓練時在 σ 輸出（進 ReLU 之前）加 zero mean、unit variance 的 Gaussian noise 做 regularization，能稍微改善新視角渲染；用 TensorFlow [1] 實作。

---

## 4. Positional encoding（§5.1，p.7–8；Eq. 4）

- 動機原文：「Despite the fact that neural networks are universal function approximators [14], we found that having the network F_Θ directly operate on xyzθφ input coordinates results in renderings that perform poorly at representing high-frequency variation in color and geometry.」(p.7, §5.1)
- 引用的理由：與 Rahaman et al. [35] 一致——深度網路偏向學低頻函數（spectral bias）；且把輸入先用高頻函數映到高維空間，能更好擬合含高頻變化的資料 (p.7, §5.1)。[35] = On the spectral bias of neural networks, ICML 2018 (p.16)。
- 做法：F_Θ = F′_Θ ∘ γ，一個學習、一個不學習；γ 是 ℝ → ℝ^{2L} 的映射，F′_Θ 仍是一般 MLP (p.7, §5.1)。
- **Eq. 4**（逐字）：
  γ(p) = ( sin(2⁰πp), cos(2⁰πp), ⋯ , sin(2^{L−1}πp), cos(2^{L−1}πp) ). (p.7, Eq. 4)
  - 注意：有 π，且 sin／cos **交錯**排列。Instant-NGP 的寫法不同，見第 14 節第 7 條。
- 對 **x** 的三個座標值（已正規化到 [−1, 1]）與 Cartesian 視角單位向量 **d** 的三個分量（本來就在 [−1, 1]）**分別**套用 (p.7–8, §5.1)。
- **L 值**：γ(**x**) 用 L = 10，γ(**d**) 用 L = 4 (p.8, §5.1)。
- 與 Transformer 的關係：Transformer [47] 也用類似映射、也叫 positional encoding，但目的是給無順序概念的架構提供 token 的離散位置；NeRF 用它把連續座標映到高維、讓 MLP 更容易近似高頻函數 (p.8, §5.1)。同時期的 cryo-EM 蛋白質結構工作 [51] 也用類似映射 (p.8)。
- 為什麼 L = 10 就夠（ablation 解讀）：「We believe the benefit of increasing L is limited once 2^L exceeds the maximum frequency present in the sampled input images (roughly 1024 in our data).」(p.14, §6.4)。【自算】2¹⁰ = 1024。
- 沒有 PE 的視覺效果：Fig. 4（Lego 推土機）「Removing the positional encoding drastically decreases the model's ability to represent high frequency geometry and texture, resulting in an oversmoothed appearance.」(p.7, Fig. 4 caption)

---

## 5. Hierarchical volume sampling 與 loss（§5.2–5.3，p.8–9；Eq. 5–6）

- 動機：在每條光線上密集地評估 N 個查詢點很沒效率，空的空間與被遮擋區域對渲染影像沒貢獻卻還是被重複取樣 (p.8, §5.2)。靈感來自早期 volume rendering [20]（Levoy 1990, Efficient ray tracing of volume data）(p.8；p.16, ref. 20)。
- **兩個網路**同時最佳化：「coarse」與「fine」(p.8, §5.2)。
- 先用 stratified sampling 取 N_c 個位置評估 coarse 網路（Eq. 2、3）(p.8)。
- **Eq. 5**（逐字）：Ĉ_c(**r**) = Σ_{i=1}^{N_c} w_i c_i,  w_i = T_i (1 − exp(−σ_i δ_i)). (p.8, Eq. 5)
- 正規化：ŵ_i = w_i / Σ_{j=1}^{N_c} w_j，得到沿光線的 piecewise-constant PDF (p.8)。
- 用 inverse transform sampling 從這個分布再抽 N_f 個位置；fine 網路在**兩組樣本的聯集**上評估，用 Eq. 3 以全部 N_c + N_f 個樣本算 Ĉ_f(**r**) (p.8)。
- 與 importance sampling 的關係：目標類似，但「we use the sampled values as a nonuniform discretization of the whole integration domain rather than treating each sample as an independent probabilistic estimate of the entire integral」(p.8)。
- **Eq. 6**（逐字）：
  ℒ = Σ_{**r**∈ℛ} [ ‖Ĉ_c(**r**) − C(**r**)‖²₂ + ‖Ĉ_f(**r**) − C(**r**)‖²₂ ] (p.9, Eq. 6)
  - ℛ 是每個 batch 的光線集合；C(**r**)、Ĉ_c(**r**)、Ĉ_f(**r**) 分別是 ground truth、coarse 預測、fine 預測的 RGB (p.9)。
  - 「Our loss is simply the total squared error between the rendered and true pixel colors for both the coarse and fine renderings」(p.9)。
  - 也最小化 coarse 的 loss，原因：「so that the weight distribution from the coarse network can be used to allocate samples in the fine network」(p.9)。
- **取樣數**：N_c = 64，N_f = 128 (p.9, §5.3)。
- 測試時（App. A「Rendering Details」）：coarse 每條光線 64 點，fine 64 + 128 = 192 點，共 **256** 次網路查詢／光線 (p.17)。

---

## 6. 訓練與渲染設定

### 6.1 訓練（§5.3，p.9）
- 每次迭代從資料集所有像素中隨機抽一個 batch 的 camera rays (p.9)。
- **Batch：4096 rays** (p.9)。
- **Optimizer**：Adam [18]，learning rate 從 **5 × 10⁻⁴** 開始，在最佳化過程中**指數衰減**到 **5 × 10⁻⁵**；其他 Adam 超參數用預設值 β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁷ (p.9)。
- **迭代數與時間**：「The optimization for a single scene typically take around 100–300k iterations to converge on a single NVIDIA V100 GPU (about 1–2 days).」(p.9)
- 對照：「All compared single scene methods take at least 12 hours to train per scene. In contrast, LLFF can process a small input dataset in under 10 minutes.」(p.13, §6.3)
- 【自算】每次迭代的網路查詢樣本數：4096 × (64 + 192) = 1,048,576 = 1 Mi（與 NGP Table 3 的 mip-NeRF batch 1 Mi 同量級，見 §9.6）。
- 論文**沒有**寫 lr 衰減的確切函數形式（只說 exponentially）或衰減步數；見第 13 節。

### 6.2 渲染一張圖要多久（App. A「Rendering Details」，p.17–18）
- realistic synthetic 資料集每張圖 **640k rays**，真實場景每張圖 **762k rays**，每張渲染影像需要 **150 到 200 million** 次網路查詢 (p.17–18)。
- 「On an NVIDIA V100, this takes approximately **30 seconds per frame**.」(p.18)
- 【自算】800 × 800 = 640,000；1008 × 756 = 762,048；640,000 × 256 = 163.84 M；762,048 × 256 ≈ 195.1 M，都落在 150–200 M。

---

## 7. 「為什麼沒有 3D 監督也學得出幾何」——論文有明講

- 原文（p.2, §1）：「Minimizing this error across multiple views encourages the network to predict a coherent model of the scene by assigning high volume densities and accurate colors to the locations that contain the true underlying scene content.」
- 架構上的配合（p.5, §3）：把 σ 限制成只依賴 **x**，「to be multiview consistent」（原文見 §3.1）。
- 對照先前方法：occupancy／SDF 類方法「are limited by their requirement of access to ground truth 3D geometry, typically obtained from synthetic 3D shape datasets such as ShapeNet」(p.3, §2)；後續工作用可微渲染放寬這個需求，但只限於低幾何複雜度的簡單形狀 (p.3, §2)。
- 論文**沒有**給出形式化的證明或條件（例如需要多少視角才能唯一決定幾何）；見第 13 節。

---

## 8. 實驗數字

### 8.1 資料集（§6.1，p.9–10）

| 資料集（Table 1 的欄名） | 場景數 | 訓練影像 | 測試影像 | 解析度 | 出處 |
|---|---|---|---|---|---|
| DeepVoxels [41]（Diffuse Synthetic 360°） | 4 個 Lambertian 物體，簡單幾何 | 479 | 1000 | 512 × 512 | p.9, §6.1；p.10, Table 1 caption |
| 自製 realistic synthetic（Realistic Synthetic 360°） | 8 個物體，複雜幾何與 non-Lambertian 材質，pathtraced | 100 | 200 | 800 × 800 | p.9, §6.1 |
| Real Forward-Facing（LLFF [28]） | 8 個（5 個取自 LLFF 論文、3 個自己拍） | 每場景 20 到 62 張，其中 1/8 留作測試 | ↖ | 1008 × 756 | p.10, §6.1 |

- DeepVoxels：視角從上半球取樣 (p.9)。Fig. 8 caption：「Because of the large number of input images (479 views)」(p.22)。場景名：Chair、Pedestal、Cube、Vase (p.23, Table 3)。
- Realistic synthetic：6 個從上半球取樣視角，2 個從完整球面取樣 (p.9)。用 Blender 的 Cycles pathtracer 渲染 (p.23, Table 4 caption)。場景：Chair、Drums、Ficus、Hotdog、Lego、Materials、Mic、Ship (p.23, Table 4)。模型來自 Blend Swap 使用者：gregzaal (ship)、1DInc (chair)、bryanajones (drums)、Herberhold (ficus)、erickfree (hotdog)、Heinzelnisse (lego)、elbrujodelatribu (materials)、up3d.de (mic) (p.14–15, Acknowledgements)。
- Fig. 1：「the set of 100 input views of the synthetic *Drums* scene randomly captured on a surrounding hemisphere」(p.2, Fig. 1 caption)。
- Real：「captured with a handheld cellphone」(p.10)；場景：Room、Fern、Leaves、Fortress、Orchids、Flower、T-Rex、Horns (p.24, Table 5)。【不一致】解析度另一處寫 1008 × 752，見第 14 節第 1 條。
- 【自算】real 場景測試張數：20 × 1/8 = 2.5、62 × 1/8 = 7.75；論文沒寫取整方式，所以**不要**在畫面上寫「每場景 N 張測試圖」。

### 8.2 Table 1（p.10）全部數字

| Method | Diffuse Synthetic 360° PSNR↑ | SSIM↑ | LPIPS↓ | Realistic Synthetic 360° PSNR↑ | SSIM↑ | LPIPS↓ | Real Forward-Facing PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---|---|---|---|---|---|---|---|
| SRN [42] | 33.20 | 0.963 | 0.073 | 22.26 | 0.846 | 0.170 | 22.84 | 0.668 | 0.378 |
| NV [24] | 29.62 | 0.929 | 0.099 | 26.05 | 0.893 | 0.160 | - | - | - |
| LLFF [28] | 34.38 | 0.985 | 0.048 | 24.88 | 0.911 | 0.114 | 24.13 | 0.798 | **0.212** |
| Ours | **40.15** | **0.991** | **0.023** | **31.01** | **0.947** | **0.081** | **26.50** | **0.811** | 0.250 |

- NV 無法在真實資料上評估，因為它只重建有界體積內的物體 (p.10, Table 1 caption)。
- 「Though LLFF achieves slightly better LPIPS, we urge readers to view our supplementary video …」(p.10, Table 1 caption)；p.13 的說法是「across all except one metric」(p.13, §6.3)。
- 指標：PSNR／SSIM 越高越好，LPIPS [50] 越低越好 (p.10)。
- SRN 的評估解析度不同：SRN 程式需要大量 GPU 記憶體，即使在 4 張 NVIDIA V100 上平行也只能跑 512 × 512；所以 SRN 的數字在合成資料是 512 × 512、真實資料是 504 × 376，其他方法是 800 × 800 與 1008 × 752 (p.19, App. B「Quantitative Comparisons」)。→ Table 1 裡 SRN 與其他方法**不是同解析度比較**。
- 【自算】Table 1 與附錄逐場景表（Table 3、4、5）的平均值逐格核對：除 Diffuse Synthetic 的 Ours LPIPS（4 場景平均 0.0235，表上 0.023）在四捨五入下應為 0.024 而表上寫 0.023 之外，其餘 32 格（三個資料集共 33 格）四捨五入後全部一致。

### 8.3 逐場景表（App. D，p.22–25）
- Table 3（p.23，DeepVoxels）Ours：PSNR Chair 42.65、Pedestal 41.44、Cube 39.19、Vase 37.32；SSIM 0.991、0.986、0.996、0.992；LPIPS 0.047、0.024、0.006、0.017。DeepVoxels 方法的數字取自其論文，沒有 LPIPS、SSIM 只有兩位有效數字 (p.23, Table 3 caption)。
- Table 4（p.23，realistic synthetic）PSNR：

| | Chair | Drums | Ficus | Hotdog | Lego | Materials | Mic | Ship |
|---|---|---|---|---|---|---|---|---|
| SRN | 26.96 | 17.18 | 20.73 | 26.81 | 20.85 | 18.09 | 26.85 | 20.60 |
| NV | 28.33 | 22.58 | 24.79 | 30.71 | 26.08 | 24.22 | 27.78 | 23.93 |
| LLFF | 28.72 | 21.13 | 21.79 | 31.41 | 24.54 | 20.72 | 27.48 | 23.22 |
| Ours | 33.00 | 25.01 | 30.13 | 36.18 | 32.54 | 29.62 | 32.91 | 28.65 |

  - Ours SSIM：0.967、0.925、0.964、0.974、0.961、0.949、0.980、0.856；Ours LPIPS：0.046、0.091、0.044、0.121、0.050、0.063、0.028、0.206（順序同上）(p.23, Table 4)。
- Table 5（p.24，real）Ours PSNR：Room 32.70、Fern 25.17、Leaves 20.92、Fortress 31.16、Orchids 20.36、Flower 27.40、T-Rex 26.80、Horns 27.45。LLFF PSNR：28.42、22.85、19.52、29.40、18.52、25.46、24.15、24.70 (p.24, Table 5)。

### 8.4 消融：Table 2（p.14）每一列
Metrics 是 realistic synthetic 8 個場景的平均 (p.14, Table 2 caption)。

| 列 | 設定 | Input | #Im. | L | (N_c, N_f) | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---|---|---|---|---|---|---|
| 1 | No PE, VD, H | xyz | 100 | - | (256, - ) | 26.67 | 0.906 | 0.136 |
| 2 | No Pos. Encoding | xyzθφ | 100 | - | (64, 128) | 28.77 | 0.924 | 0.108 |
| 3 | No View Dependence | xyz | 100 | 10 | (64, 128) | 27.66 | 0.925 | 0.117 |
| 4 | No Hierarchical | xyzθφ | 100 | 10 | (256, - ) | 30.06 | 0.938 | 0.109 |
| 5 | Far Fewer Images | xyzθφ | 25 | 10 | (64, 128) | 27.78 | 0.925 | 0.107 |
| 6 | Fewer Images | xyzθφ | 50 | 10 | (64, 128) | 29.79 | 0.940 | 0.096 |
| 7 | Fewer Frequencies | xyzθφ | 100 | 5 | (64, 128) | 30.59 | 0.944 | 0.088 |
| 8 | More Frequencies | xyzθφ | 100 | 15 | (64, 128) | 30.81 | 0.946 | 0.096 |
| 9 | Complete Model | xyzθφ | 100 | 10 | (64, 128) | **31.01** | **0.947** | **0.081** |

- 論文解讀（p.13, §6.4）：row 1 是沒有 PE、VD、H 的最簡版本；rows 2–4 一次拿掉一個元件，positional encoding（row 2）與 view-dependence（row 3）帶來最大的量化好處，其次是 hierarchical sampling（row 4）；rows 5–6 顯示輸入影像減少時表現下降；rows 7–8 驗證 L 的選擇（d 的最大頻率按比例縮放）——5 個頻率會降低表現，10 → 15 沒有改善 (p.13–14)。
- **較少輸入影像**：「Note that our method's performance using only 25 input images still exceeds NV, SRN, and LLFF across all metrics when they are provided with 100 images (see supplementary material).」(p.13, §6.4)
  - 【自算】核對：row 5（25 張）27.78／0.925／0.107 對 Table 1 Realistic Synthetic 的 NV 26.05／0.893／0.160、LLFF 24.88／0.911／0.114、SRN 22.26／0.846／0.170，三個指標都較好，與原文相符。
- 【自算】PSNR 差距（相對 row 9 的 31.01）：拿掉 PE −2.24 dB；拿掉 VD −3.35 dB；拿掉 H −0.95 dB；全拿掉 −4.34 dB；25 張 −3.23 dB；50 張 −1.22 dB；L = 5 −0.42 dB；L = 15 −0.20 dB。注意 PSNR 上「拿掉 VD」掉得比「拿掉 PE」多；論文把兩者並列為最大好處。
- 【推定】row 4 的 (256, −) 與完整模型每條光線的網路查詢數相同（完整模型 64 + 192 = 256，見 §5），即消融是在相同查詢預算下比較；論文沒明說這個用意。
- 逐場景消融：Table 6（p.25）。例如 row 2（No Pos. Encoding）Lego 27.75、Ship 26.55；row 9 Lego 32.54、Ship 28.65 (p.25)。row 7（Fewer Frequencies）在 Drums 25.29、Ficus 30.73、Materials 29.77 上反而比 row 9 高 (p.25)。
- 【自算】Table 2 與 Table 6 的平均值逐格核對，27 格中 4 格差在最後一位（見第 14 節第 4 條）。

### 8.5 模型大小與比較（§6.3，p.13）
- LLFF 對每張輸入影像產生一個大型 3D voxel grid，儲存需求極大：「over 15GB for one "Realistic Synthetic" scene」(p.13)。
- 「Our method requires only 5 MB for the network weights (a relative compression of 3000× compared to LLFF), which is even less memory than the *input images alone* for a single scene from any of our datasets.」(p.13)
- 【自算】15 GB ÷ 5 MB = 3000（十進位單位）。
- 其他比較說法（p.13, §6.3）：SRN 只選一個深度與顏色，結果過度平滑；NV 用顯式 128³ voxel grid，無法擴展到高解析度細節；LLFF 的「sampling guideline」是輸入視角間不超過 64 pixels 的 disparity，但合成資料「contain up to 400-500 pixels of disparity」（最多 400–500 pixels）。NV 的 voxel grid 是 128³ 個樣本＋32³ 的 warp grid (p.10, §6.2)。

---

## 9. Instant-NGP 論文中與 3D／NeRF 有關的部分（全部回 NGP PDF 核對）

### 9.1 3D hash 的確切式子（NGP §3，p.4）
- 第 l 層解析度：N_l := ⌊N_min · b^l⌋ (NGP p.4, Eq. 2)；b := exp( (ln N_max − ln N_min) / (L − 1) ) (NGP p.4, Eq. 3)；論文的使用案例 b ∈ [1.26, 2] (NGP p.4)。
- 輸入 **x** ∈ ℝ^d 乘以該層解析度後取上下整：⌊**x**_l⌋ := ⌊**x** · N_l⌋、⌈**x**_l⌉ := ⌈**x** · N_l⌉，張成一個有 **2^d** 個整數頂點的 voxel (NGP p.4)。→ d = 3 時**每層 8 個角點**。
- 粗層 1:1：dense grid 需要的參數少於 T，即 (N_l + 1)^d ≤ T 時直接對應；細層用 hash h: ℤ^d → ℤ_T，「although there is no explicit collision handling」(NGP p.4)。
- **Hash（Eq. 4）**：h(**x**) = ( ⊕_{i=1}^{d} x_i π_i ) mod T (NGP p.4, Eq. 4)；⊕ 是 bit-wise XOR，π_i 是互不相同的大質數；「this formula XORs the results of a per-dimension linear congruential (pseudo-random) permutation [Lehmer 1951], decorrelating the effect of the dimensions on the hashed value」(NGP p.4)。出處：spatial hash function [Teschner et al. 2003] (NGP p.4)。
- **三個質數**：只需 d − 1 維做排列，所以 **π₁ := 1**（for better cache coherence）、**π₂ = 2 654 435 761**、**π₃ = 805 459 861** (NGP p.4)。
- **d-linear 內插**：權重 **w**_l := **x**_l − ⌊**x**_l⌋ (NGP p.4)；d = 3 即 trilinear。NGP p.2 也明寫「with a trilinearly interpolated 3D grid of feature vectors, only 8 such grid points need to be updated for each sample back-propagated to the encoding」(NGP p.2, §2)。
- 【自算】每個樣本點：L = 16 層 × 8 角點 = 128 次 feature 查詢，輸出 L · F = 32 維。
- encoding 參數量上界 T · L · F，論文一律是 T · 16 · 2 (NGP p.4)。

### 9.2 NeRF 任務的 T、L、F、N_min、N_max
- Table 1（NGP p.4）：L = 16、T = 2¹⁴ to 2²⁴、F = 2、N_min = 16、N_max = 512 to 524288；「Only the hash table size T and max. resolution N_max need to be tuned to the task」。
- (F = 2, L = 16) 用於所有結果 (NGP p.5, §3「Performance vs. quality」)。
- **N_max**：「The maximum resolution N_max is set to 2048 × scene size for NeRF and signed distance functions」(NGP p.6, §4「Architecture」)。
- **T**：Fig. 5 的 NeRF 實驗依 F · T · L = 2²⁴ 設定 T (NGP p.5, Fig. 5 caption)；【自算】F = 2、L = 16 → T = 2²⁴ / 32 = 2¹⁹。Fig. 4 的 NeRF 曲線（Lego、Ship）T 從 2¹⁴ 掃到 2²¹（圖上標籤 T = 2¹⁴、2¹⁹、2²¹）(NGP p.5, Fig. 4)。**Table 2 用的 T 沒寫**（見第 13 節「沒找到」）。
- 合成 NeRF 場景被框在 unit cube [0, 1]³ (NGP p.14, App. E.1)；輸入座標線性映到 unit cube 再進 hash encoding (NGP p.15)。
- 【推定】合成場景 scene size = 1（unit cube），所以 N_max = 2048。【自算】此時 b = 128^{1/15} ≈ 1.3819；各層 N_l = 16, 22, 30, 42, 58, 80, 111, 153, 212, 294, 406, 561, 776, 1072, 1482, 2048；T = 2¹⁹ 時前 5 層（N_l ≤ 79 才滿足 (N_l+1)³ ≤ 2¹⁹）是 1:1，其餘 11 層走 hash。這些是我們的推算，論文沒列。

### 9.3 NeRF 任務的網路（NGP §5.4「Model Architecture」，p.9）
- 「our NeRF model consists of two concatenated MLPs: a density MLP followed by a color MLP [Mildenhall et al. 2020]」(NGP p.9)。
- density MLP：把 hash encoded 位置 y = enc(x; θ) 映成 **16 個輸出**，「the first of which we treat as log-space density」(NGP p.9)。
- color MLP 的輸入＝density MLP 的 16 個輸出＋視角方向投影到「the first 16 coefficients of the spherical harmonics basis (i.e. up to degree 4)」，論文稱之為「a natural frequency encoding over unit vectors」(NGP p.9)。【不一致】「16 個係數」與「degree 4」的說法見第 14 節第 9 條。
- 輸出 RGB：訓練資料是低動態範圍（sRGB）時用 **sigmoid**；高動態範圍（linear HDR）時用 **exponential** (NGP p.9)。
- 層數與寬度：「Informed by the analysis in Figure 10, our results were generated with a 1-hidden-layer density MLP and a 2-hidden-layer color MLP, both 64 neurons wide.」(NGP p.9)
- density 的 activation：論文只寫「log-space density」；【推定】即輸出取 exp 得 σ。hidden layer activation：§4 寫 ReLU 的那句明說「except for NeRF」(NGP p.6)，NeRF 段落沒寫 hidden activation →【推定】ReLU，未證實。
- 非空間輔助輸入：NeRF 用 spherical harmonics basis（NGP p.6, §4「Non-spatial input dimensions」）。
- 訓練方式：「We train the model in the same ways as Mildenhall et al.: by backpropagating through a differentiable ray marcher driven by 2D RGB images from known camera poses.」(NGP p.9, §5.4)
- 訓練設定：NeRF 用 ℒ² loss、learning rate 10⁻²、batch size 2¹⁸ (NGP p.6, §4)；Adam β₁ = 0.9、β₂ = 0.99、ε = 10⁻¹⁵ (NGP p.6)；20 k steps 後 lr 乘 0.33，之後每 10 k steps 再乘一次 (NGP p.10, §5.4)。
- Fig. 10（NGP p.9）：Lego，31 000 training steps；每條曲線是一種 MLP 深度，N_layers 指 color MLP 的 hidden layers，density MLP 固定 1 層；「we do not observe an improvement with deeper density MLPs」；neurons 從 16 掃到 256；依此選 N_layers = 2、N_neurons = 64。
- Fig. 11（NGP p.9）：把 MLP 換成單一線性層（no neural network）比較，兩者都訓練 1 min；MLP 能解出 specular 細節並減少 hash collision 造成的背景雜訊；「it is only 15% more expensive」。

### 9.4 Fig. 2（NGP p.3）——各 encoding 在 NeRF 上的比較
每個設定訓練 **11 000 steps**，用 NGP 的 fast NeRF 實作（§5.4），只改 input encoding 與 MLP 大小 (NGP p.3, Fig. 2 caption)。圖下數字（參數＝MLP 權重 + encoding 參數）：

| 設定 | 參數 | 時間 (mm:ss) | PSNR (dB) |
|---|---|---|---|
| (a) No encoding | 411 k + 0 | 11:28 | 18.56 |
| (b) Frequency [Mildenhall et al. 2020] | 438 k + 0 | 12:45 | 22.90 |
| (c) Dense grid, Single resolution | 10 k + 33.6 M | 1:09 | 22.35 |
| (d) Dense grid, Multi resolution | 10 k + 16.3 M | 1:26 | 23.62 |
| (e) Hash table (ours) T = 2¹⁴ | 10 k + 494 k | 1:48 | 22.61 |
| (f) Hash table (ours) T = 2¹⁹ | 10 k + 12.6 M | 1:47 | 24.58 |

- caption：(e) 與 (b) 參數量相近，「trains over 8× faster」；(f) 增加參數再提高準確度而不明顯增加訓練時間 (NGP p.3)。【不一致】8× 見第 14 節第 10 條。
- 正文：(a) 不編碼只能學到「a fairly smooth function of position」；(b) 讓同一個中等大小網路（8 hidden layers、每層 256 寬）準確得多；(c) 是 128³ trilinear、16 維 feature、共 33.6 M 參數；(d) 是 8 個共位 grid、16³ 到 173³、每個 2 維 feature (NGP p.3, §2)。
- 圖中場景是一座石雕（gargoyle 狀），**caption 沒寫場景名稱**，也沒寫是哪個資料集——無法從 PDF 判讀。
- 128³ grid 中只有 53 807 個（2.57%）cell 碰到可見表面 (NGP p.3, §2)。

### 9.5 Table 2（NGP p.10）全表——合成場景 PSNR (dB)

| 方法 | Mic | Ficus | Chair | Hotdog | Materials | Drums | Ship | Lego | avg. |
|---|---|---|---|---|---|---|---|---|---|
| Ours: Hash (1 s) | 26.09 | 21.30 | 21.55 | 21.63 | 22.07 | 17.76 | 20.38 | 18.83 | 21.202 |
| Ours: Hash (5 s) | 32.60 | 30.35 | 30.77 | 33.42 | 26.60 | 23.84 | 26.38 | 30.13 | 29.261 |
| Ours: Hash (15 s) | 34.76 | 32.26 | 32.95 | 35.56 | 28.25 | 25.23 | 28.56 | 33.68 | 31.407 |
| Ours: Hash (1 min) | 35.92 | 33.05 | 34.34 | 36.78 | 29.33 | 25.82 | 30.20 | 35.63 | 32.635 |
| Ours: Hash (5 min) | 36.22 | 33.51 | 35.00 | 37.40 | 29.78 | 26.02 | 31.10 | 36.39 | 33.176 |
| mip-NeRF (∼hours) | 36.51 | 33.29 | 35.14 | 37.48 | 30.71 | 25.48 | 30.41 | 35.70 | 33.090 |
| NSVF (∼hours) | 34.27 | 31.23 | 33.19 | 37.14 | 32.68 | 25.18 | 27.93 | 32.29 | 31.739 |
| NeRF (∼hours) | 32.91 | 30.13 | 33.00 | 36.18 | 29.62 | 25.01 | 28.65 | 32.54 | 31.005 |
| Ours: Frequency (5 min) | 31.89 | 28.74 | 31.02 | 34.86 | 28.93 | 24.18 | 28.06 | 32.77 | 30.056 |
| Ours: Frequency (1 min) | 26.62 | 24.72 | 28.51 | 32.61 | 26.36 | 21.33 | 24.32 | 28.88 | 26.669 |

- mip-NeRF、NSVF、NeRF 的數字「values taken from the respective papers」，它們「require ∼hours to train」(NGP p.10, Table 2 caption)。
- **「20–60×」原文**：caption：「It approaches NeRF's quality after training for just ∼5 min, yet is outperformed by our full method after training for 5 s–15 s, amounting to a 20–60× improvement that can be attributed to the hash encoding.」(NGP p.10, Table 2 caption)；正文：「…amounting to a 20–60× improvement caused by the hash encoding and smaller MLP.」(NGP p.10, §5.4)。兩處歸因不同，見第 14 節第 11 條。
- **每 step 毫秒數**：Ours: Hash「roughly constant at ∼6 ms per step」，5 min 約 50 k steps，此時已收斂良好；Ours: Frequency「∼30 ms per training step」，5 min 約 10 k steps，延長訓練可能還會進步，「as in the offline NeRF variants that are often trained for several 100 k steps」(NGP p.10, §5.4)。【自算】6 ms × 50 k = 300 s；30 ms × 10 k = 300 s，都等於 5 min。
- 論文解讀：PSNR 在 15 s 後與 NeRF、NSVF 相當，1 min 到 5 min 與 mip-NeRF 相當 (NGP p.10)；幾何細節多的 Ficus、Drums、Ship、Lego 最佳；mip-NeRF 與 NSVF 在 Materials 這類複雜 view-dependent 反射的場景勝出，歸因於為了速度而必須用的小 MLP (NGP p.10)。
- **論文自承需要另外研究**（逐字）：「While we isolated the performance and convergence impact of our hash encoding and its small MLP, we believe an additional study is required to quantify the impact of advanced ray marching schemes (such as ours, coarse-fine [Mildenhall et al. 2020], or DONeRF [Neff et al. 2021]) independently from the encoding and network architecture.」(NGP p.10, §5.4)
- 其他速度說法：「At HD resolutions, synthetic and even real-world scenes can be trained in seconds and rendered at 60 FPS, without the need of caching of the MLP outputs」(NGP p.9, §5.4)。Fig. 12：modular synthesizer 在單張 RTX 3090 上 1080p 累積 128 samples 花 5 秒；右圖是同一張 GPU 上 10 FPS 的互動 session (NGP p.10, Fig. 12)。結論：「speeding up NeRF by several orders of magnitude」(NGP p.12, §7)。

### 9.6 App. D 與 App. E（NGP p.14–15）
- **App. D frequency baseline（NeRF 列）**：Hidden layers 7 / 1、Neurons 256 / 256、Frequencies 16 / 4、Learning rate 10⁻³；第一個數字是 density MLP、第二個是 color MLP (NGP p.14, App. D 表)。frequency cascade 每級乘 2「as per Vaswani et al. [2017]」(NGP p.14)。
- **E 開頭**：NeRF 類演算法的效能強烈依賴 marching scheme；三項技術：(1) 大場景用 exponential stepping、(2) 跳過空的與被遮擋的區域、(3) 把樣本壓緊成 dense buffer (NGP p.14, App. E)。
- **E.1 步長與停止**（NGP p.14）：
  - 合成場景（unit cube [0, 1]³）：固定步長 Δt := √3/1024，√3 是 unit cube 的對角線。
  - 其他場景：Δt := t/256，夾在 [√3/1024, s · √3/1024]，s 是場景 bounding box 最大軸的大小；步長隨 t 指數成長，計算量只隨場景直徑對數成長。
  - transmittance 低於門檻 ε = 10⁻⁴ 就停止並把剩餘貢獻設為 0。
  - 【自算】√3/1024 ≈ 0.001691；合成場景沿對角線最多 1024 步。
- **E.2 Occupancy grid**（NGP p.15）：
  - K 個多尺度 occupancy grid 的 cascade：合成 NeRF 場景 K = 1（單一 grid），較大的真實場景 K ∈ [1, 5]（最多 5 個）。
  - 每個 grid 解析度 **128³**，涵蓋 [−2^{k−1} + 0.5, 2^{k−1} + 0.5]³，以 (0.5, 0.5, 0.5) 為中心。
  - 每格存 1 bit；Morton (z-curve) 排列；用 DDA 走訪。
  - 每 **16** 個 training iterations 更新一次：(1) 每格密度乘 **0.95** 衰減；(2) 隨機抽 M 個候選格，設成「目前值」與「格內隨機位置的 NeRF 密度」兩者的最大值；(3) 以 t = 0.01 · 1024/√3 為門檻更新 occupancy bit，相當於把最小 ray marching step 的 opacity 1 − exp(−0.01) ≈ 0.01 當門檻。
  - M 的取法：前 256 個 training steps 取 M = K · 128³，均勻不重複；之後 M = K · 128³/2，一半均勻抽、一半用 rejection sampling 只抽目前 occupied 的格。
  - 【自算】0.01 · 1024/√3 ≈ 5.912；1 − exp(−0.01) ≈ 0.00995。
- **E.3 / Table 3**（NGP p.15）：

| Method | Batch size | Samples per ray | Rays per batch |
|---|---|---|---|
| Ours: Hash | 256 Ki | 3.1 to 25.7 | 10 Ki to 85 Ki |
| Ours: Freq. | 256 Ki | 2.5 to 9 | 29 Ki to 105 Ki |
| mip-NeRF | 1 Mi | 128 coarse + 128 fine | 4 Ki |

  - caption：值隨場景變，列的是 Table 2 合成場景的最小與最大值 (NGP p.15)。
  - 256 Ki 是 wall-clock 收斂最快的 batch，「This is 4× smaller than the batch size chosen in mip-NeRF」；但因實作差異眾多，「a more detailed study must be carried out to draw a definitive conclusion」(NGP p.15, §E.3)。
  - frequency baseline 的 occupancy grid 產生的樣本**更少**，解釋：hash encoding 重建出更細的細節，細於 occupancy grid 解析度時周圍空的空間剔除不掉 (NGP p.15)。
  - 【自算】256 Ki = 2¹⁸ = 262,144，與 §4 的 batch size 2¹⁸ 一致（單位是 samples，不是 rays）。NeRF 原論文是 4096 rays／batch (p.9)，換算 1 Mi samples（見 §6.1）。

---

## 10. 效能宣稱與其硬體條件

- NeRF：訓練「a single NVIDIA V100 GPU (about 1–2 days)」(p.9)；渲染「On an NVIDIA V100 … approximately 30 seconds per frame」(p.18)；SRN 基準在 4 張 V100 上 (p.19)。
- NGP：GPU 型號在 Fig. 12（RTX 3090）(NGP p.10)、§4 效能考量（RTX 3090 的 6 MB L2）(NGP p.6)、Fig. 4、Fig. 5 caption (NGP p.5) 有寫；**Table 2 與 Fig. 2 的 caption 沒重寫 GPU 型號**。【推定】是同一張 RTX 3090。
- 【自算】NeRF 1–2 天 ≈ 86 400–172 800 s；NGP Hash 15 s 已與 NeRF PSNR 相當 → 約 5 760–11 520 倍的牆鐘時間差，但**不同 GPU（V100 vs RTX 3090）**、不同實作，影片若比就必須註明。論文自己對 encoding 本身的歸因只有 20–60×。

---

## 11. 論文自己承認的限制與 future work

NeRF 沒有名為 Limitations 的章節；相關內容：
1. **效率**：「Although we have proposed a hierarchical sampling strategy to make rendering more sample-efficient (for both training and testing), there is still much more progress to be made in investigating techniques to efficiently optimize and render neural radiance fields.」(p.14, §7)
2. **可解釋性**：voxel grid 與 mesh 這類 sampled representation 可以推論渲染品質與失敗模式，「but it is unclear how to analyze these issues when we encode scenes in the weights of a deep neural network」(p.14, §7)。
3. **時間 vs 空間的取捨**：所有 per-scene 方法每場景至少 12 小時；LLFF 10 分鐘內（但要 15 GB 以上）(p.13, §6.3)。
4. **只用 5 個頻率會降品質、15 個也沒更好**——頻率上限受資料中最高頻率限制 (p.14, §6.4)。
5. 真實場景只處理 forward-facing（NDC 假設 far bound 為無限遠）(p.21, App. C；p.17, App. A)。【推定】論文沒有 360° 真實場景的實驗。
- Future work 願景：「a graphics pipeline based on real world imagery, where complex scenes could be composed of neural radiance fields optimized from images of actual objects and scenes」(p.14, §7)。

---

## 12. 授權

### 12.1 NeRF 論文本身
- arXiv 頁授權連結：http://arxiv.org/licenses/nonexclusive-distrib/1.0/（arXiv non-exclusive license to distribute 1.0，不是 CC）（https://arxiv.org/abs/2003.08934 ，2026-12-02 讀取）。
- PDF 上**沒有**版權聲明或「Not for redistribution」字樣（全 25 頁 pdftotext 搜尋 copyright／redistribut／licen／personal use 皆無結果；p.1 頁面影像也沒有）。這點與 Instant-NGP 不同（NGP p.1 有「Not for redistribution」）。
- 結論：非 CC，arXiv 只取得散布權；論文圖表**一律重畫**並標出處，不截圖、不轉載 PDF。
- 論文圖中物體：realistic synthetic 的 8 個模型來自 Blend Swap 使用者 (p.14–15, Acknowledgements)；各模型授權論文沒寫 → 不使用其影像。

### 12.2 官方程式碼 bmild/nerf
- `LICENSE`：**MIT License**，Copyright (c) 2020 bmild。https://github.com/bmild/nerf/blob/master/LICENSE （2026-12-02 經 GitHub API `repos/bmild/nerf/license` 取回全文並讀過；SPDX = MIT）。
- MIT 允許商用，條件是保留版權與授權聲明。→ 程式碼本身**不是**不能用的理由；我們不用它的原因是本頻道一律自製實驗與畫面、避免引入其資料與預訓練權重（下一小節）。【推定】若日後真的要參考其程式碼，須附 MIT 聲明；請主對話再確認。

### 12.3 NeRF 資料集（Blender 合成場景等）
- README 指出資料放在 Google Drive：「Our synthetic Blender data and LLFF scenes are hosted here」https://drive.google.com/drive/folders/1cK3UDIJqKAAm7zyrxRYVFJ0BRMgrwhh4 ；DeepVoxels 資料由 Vincent Sitzmann 另外放置 (https://github.com/bmild/nerf README)。README 與專案頁 https://www.matthewtancik.com/nerf 都**沒有**寫資料授權。
- 該 Drive 資料夾的檔案清單（只讀資料夾頁面文字，未下載任何檔案）有 `license_CC_BY.txt`（Text，19 KB，修改日 2020-11-14）、`nerf_synthetic.zip`、`nerf_llff_data.zip`、`nerf_real_360.zip`、`nerf_example_data.zip`。
- **授權文字內容與 CC BY 版本號：未查到**（Drive 預覽頁的內文由 JS 載入，未下載該 txt）。【推定】依檔名是 Creative Commons Attribution 系列，但版本、適用範圍（是否涵蓋 Blend Swap 原始模型）未確認。
- 不用的理由：(1) 授權文字未讀到，不能確定條件；(2) LLFF 真實場景有 5 個取自 LLFF 論文 (p.10)，來源授權另計；(3) 本頻道規則是不用第三方影像，所有畫面自製。

---

## 13. 沒找到（論文沒寫，不可猜）

1. **最少需要幾張照片**：論文只有 25、50、100 張的消融（p.14, Table 2）與真實場景 20–62 張 (p.10)；沒有給下限或理論條件。
2. **渲染 fps**：NeRF 只寫「approximately 30 seconds per frame」(p.18)，沒寫 fps；也沒寫訓練中途的渲染速度。
3. 「為什麼不用 3D 監督也能學出幾何」的**形式化**說明或收斂保證（只有 p.2 那句直覺說法）。
4. learning rate 指數衰減的確切公式與衰減步數 (p.9 只寫起訖值)。
5. 每個場景實際訓練了多少 iterations、多少小時（只有「100–300k」「1–2 days」的範圍）。
6. 網路參數個數（只寫 5 MB），與存檔精度（float32 是我們的推算）。
7. NeRF 的 synthetic 資料有沒有 validation split（論文只寫 100 train／200 test）。
8. real 場景每個場景的確切張數與測試張數（只有 20–62 張範圍與 1/8）。
9. real 場景以外的 360° 真實場景實驗（論文沒有；README 的 `nerf_real_360` 不在論文中）。
10. 資料集授權文字（見 §12.3）。
11. NGP Table 2 用的 hash table size T（Fig. 5 的 NeRF 實驗是 2¹⁹，Table 2 沒寫）；NGP NeRF 的 hidden activation（只對非 NeRF 任務寫了 ReLU）。
12. NGP Fig. 2 的場景名稱與資料集。
13. NGP Table 2、Fig. 2 的 GPU 型號（只在其他圖寫 RTX 3090）。
14. NeRF 的會議版頁碼／DOI（PDF 與 arXiv 頁都沒有）。
15. 合成場景 near／far（t_n、t_f）的具體數值：論文只說把場景縮放到邊長 2 的立方體內、只在 bounding volume 內查詢 (p.17)，沒有給數字。

---

## 14. 論文內前後不一致或需要小心的地方

1. **real 場景解析度 756 vs 752**【不一致】：§6.1 寫「All images are 1008×756 pixels」(p.10)；App. B 寫其他方法以「800 × 800 and 1008 × 752 respectively」評估 (p.19)，SRN 用 504 × 376（= 1008 × 752 的一半）(p.19)。App. A 的「762k rays per image」(p.18) 對應【自算】1008 × 756 = 762,048（1008 × 752 = 758,016 會寫成 758k）。→ 影片用 1008 × 756，且不要提 752。
2. **NeRF Table 1 與 NGP Table 2 的 NeRF 列是否同一來源**：是。NGP Table 2 的 NeRF 列（NGP p.10）逐場景 Mic 32.91、Ficus 30.13、Chair 33.00、Hotdog 36.18、Materials 29.62、Drums 25.01、Ship 28.65、Lego 32.54，與 NeRF Table 4 的 Ours 列 (p.23) 八格完全相同（欄位順序不同）。平均：NGP 寫 31.005，NeRF Table 1 寫 31.01 (p.10)、Table 2 row 9 寫 31.01 (p.14)；【自算】八格平均 = 31.005，NeRF 是四捨五入到兩位。數字一致，只差小數位數。→ 影片用 31.01 或 31.0，不要兩種混用。
3. **訓練時間描述在兩篇之間不同**：NeRF 自己寫 100–300k iterations、單張 V100 約 1–2 天 (p.9)，並說所有 per-scene 方法「at least 12 hours」(p.13)；NGP Table 2 把 NeRF 標成「∼hours」、正文說「on the order of hours」(NGP p.10)。NGP 說 offline NeRF 變體「often trained for several 100 k steps」(NGP p.10) 與 NeRF 的 100–300k 一致。NeRF 文內各處（p.9 的 1–2 天、p.13 的 ≥ 12 小時）彼此不矛盾，但都沒有逐場景的實際數字。→ 影片講「一到兩天（V100）」並標出處，不要用 NGP 的「幾小時」。
4. **NeRF Table 2 與 Table 6 的平均值**【自算】（27 格中 4 格最後一位對不上）：row 1 PSNR 表 26.67、逐場景平均 26.66375；row 2 PSNR 表 28.77、平均 28.775；row 3 LPIPS 表 0.117、平均 0.116375；row 5 LPIPS 表 0.107、平均 0.1075 (p.14 vs p.25)。差距 ≤ 0.01 dB／0.001，【推定】是用未捨入的逐場景值平均。Table 1 Diffuse Synthetic 的 Ours LPIPS 0.023 對逐場景平均 0.0235 (p.10 vs p.23) 同理。不影響任何結論，但影片上畫面的數字一律照 Table 1／Table 2 原表。
5. **NGP Table 2 的 avg 欄**【自算】：Hash (1 s) 21.202 vs 八格平均 21.20125；Hash (15 s) 31.407 vs 31.40625；Hash (1 min) 32.635 vs 32.63375；Hash (5 min) 33.176 vs 33.1775 (NGP p.10)。其他六列一致。【推定】同樣是未捨入值的平均。影片照原表 avg 欄。
6. **「5D」與實際輸入**：Abstract 與 §3 說輸入是 5D (x, y, z, θ, φ) (p.1, p.4)，消融表 Input 欄也寫 xyzθφ (p.14)；但實作上方向是 3D Cartesian 單位向量 **d** (p.5)，positional encoding 套在 **d** 的三個分量上 (p.8)，Fig. 7 的 γ(**d**) 是 24 維 = 3 × 2 × 4 (p.18)。→ 概念上 5D、網路實際吃 6 個數。旁白講「5D」時畫面要能自圓其說。
7. **Positional encoding 公式在兩篇不同**：NeRF Eq. 4 是 γ(p) = (sin(2⁰πp), cos(2⁰πp), ⋯, sin(2^{L−1}πp), cos(2^{L−1}πp))——**有 π、sin／cos 交錯** (p.7)。NGP Eq. 1 寫 enc(x) = (sin(2⁰x), sin(2¹x), …, sin(2^{L−1}x), cos(2⁰x), cos(2¹x), …, cos(2^{L−1}x))——**沒有 π、先全部 sin 再全部 cos**，並說這被 NeRF 採用 (NGP p.2, Eq. 1)。另外 NGP 說 NeRF「The five dimensions of this light field are independently encoded」(NGP p.2)，但 NeRF 實際是對 x 的 3 個座標與 d 的 3 個分量編碼（見第 6 條）。→ 本集畫面一律用 NeRF Eq. 4。
8. **網路架構正文與附錄詳略不同**：正文 (p.5) 沒提 skip connection（第 5 層）、σ 的 ReLU、RGB 的 sigmoid、以及第 9 層 256 是無 activation；這些只在 Fig. 7 (p.18)。不矛盾，但「8 層」容易被誤講成「全部 8 層」：完整是 8 個 ReLU 層＋1 個輸出 σ 與 feature 的層＋1 個 128 ReLU 層＋1 個 sigmoid 輸出層。
9. **NGP 的 spherical harmonics「16 coefficients (i.e. up to degree 4)」**(NGP p.9)：【自算】球諧 degree 0–3 共 1 + 3 + 5 + 7 = 16 個係數；若含 degree 4 會是 25 個。【推定】「up to degree 4」是指 4 個 band（degree 0–3）。影片講「16 個球諧係數」即可，不要說「到第 4 階」。
10. **NGP Fig. 2「over 8× faster」**(NGP p.3)：(b) 12:45 = 765 s、(e) 1:48 = 108 s，【自算】765 / 108 ≈ 7.1×，不到 8×（與第一集事實表第 10 節第 1 條相同結論，這次重新核對過圖下數字）。影片不引用「8×」，要比就用圖下時間自己算並標【自算】。
11. **NGP「20–60×」對不對得上 Table 2**：
    - 字面來源：Frequency 約 5 min 接近 NeRF 品質，被完整方法 5 s–15 s 超越 (NGP p.10)；【自算】300 s / 15 s = 20、300 s / 5 s = 60。
    - 對照 Table 2：Hash (15 s) avg 31.407 > Frequency (5 min) 30.056，且八場景中 7 個較高（只輸 Materials 28.25 < 28.93）→ **20× 這端成立**。Hash (5 s) avg 29.261 < 30.056，八場景中只有 Mic（32.60 > 31.89）與 Ficus（30.35 > 28.74）較高 → **60× 那端以平均 PSNR 來看不成立**。
    - 歸因措辭不一：caption 說「can be attributed to the hash encoding」，正文說「caused by the hash encoding and smaller MLP」(NGP p.10)。
    - 「approaches NeRF's quality」：Frequency (5 min) 30.056 vs NeRF 31.005，差 0.949 dB【自算】，八場景只有 Lego 一個超過 NeRF。
    - → 影片若用，建議說「約 20 倍」並附這張比較；或說「論文寫 20–60 倍，但 60 倍那端用平均 PSNR 對不上」。
12. **NGP 的 frequency baseline 不等於 NeRF 原架構**：App. D NeRF 列是 density 7 層 × 256、color 1 層 × 256、frequencies 16 / 4 (NGP p.14)；NeRF 原架構是 8 層 × 256（＋skip）＋ 1 層 × 128、L = 10 / 4 (p.5, p.8, p.18)。NGP 自己說是「approximately match」(NGP p.10)。且 Ours: Frequency 用 NGP 的 ray marcher 與 occupancy grid（不是 NeRF 的 coarse/fine），所以 Frequency vs Hash 的差距**不是** NeRF vs NGP 的差距。
13. **NGP Fig. 2 (b)「Frequency [Mildenhall et al. 2020]」也不是 NeRF 原網路**：438 k 參數 (NGP p.3)；【自算】NeRF 原網路單一個就約 594 k 參數（見 §3.2）。Fig. 2 的 22.90 dB 是 11 000 steps、未具名場景的結果，與 Table 2 的 Frequency 數字（Lego 等八場景、1 min／5 min）**不能混用**。
14. **訓練步數在 NGP 各圖不同**：Fig. 2 是 11 000 steps (NGP p.3)；Fig. 4、Fig. 5、Fig. 10 的 NeRF 是 31 000 steps (NGP p.5, p.9)；Table 2 的 5 min ≈ 50 k steps (NGP p.10)。引用時要寫清楚是哪一個設定。
15. **Batch 單位不同**：NeRF 的 batch 是 4096 **rays** (p.9)；NGP 的 batch 2¹⁸ = 256 Ki 是 **samples**，光線數隨場景 10 Ki–85 Ki (NGP p.6, p.15)。直接比「batch size」會差兩個單位。
16. **場景座標正規化不同**：NeRF 合成場景是以原點為中心、邊長 2 的立方體 (p.17)，x 正規化到 [−1, 1] (p.7)；NGP 合成場景是 unit cube [0, 1]³ (NGP p.14)。畫面上若同時畫兩者的座標，要分開標。
17. **「sparse set of input views」**(p.1, Abstract) 對照實際：合成場景 100 張、DeepVoxels 479 張 (p.9)。旁白不要把「sparse」翻成「幾張照片就夠」；論文最少的設定是 25 張 (p.14)。
18. **【自算】NGP Fig. 2 encoding 參數量的重算**：以 d = 3、L = 16、F = 2、N_min = 16、N_max = 2048 推算，T = 2¹⁴ 得 492,912（圖上 494 k）、T = 2¹⁹ 得 12,197,850（圖上 12.6 M）。Fig. 2 的 N_max 論文沒寫，所以對不上的原因無法判定；**不要**把我們的重算值上畫面。

---

## 15. 大綱階段補充（2026-12-02 回 PDF 查證後追加）

1. **NGP 對「不處理碰撞」的解釋**（NGP p.5, §3「Implicit hash collision resolution」）。原文：
   - 「When training samples collide in this way, their gradients average. Consider that the importance to the final reconstruction of such samples is rarely equal.」
   - 「For example, a point on a visible surface of a radiance field will contribute strongly to the reconstructed image (having high visibility and high density, both multiplicatively affecting the magnitude of gradients) causing large changes to its table entries, while a point in empty space that happens to refer to the same entry will have a much smaller weight.」
   - 「As a result, the gradients of the more important samples dominate the collision average and the aliased table entry will naturally be optimized in such a way that it reflects the needs of the higher-weighted point.」
   - 同段另說：碰撞「pseudo-randomly scattered across space, and statistically unlikely to occur simultaneously at every level for a given pair of points」；粗的層是 injective、沒有碰撞。
   - 論文沒有把「visibility」「density」對應到 volume rendering 的哪個量。我們的讀法【推定】（2026-12-02 定案，取代先前「T_i 與 α_i」的讀法）：NGP 的 density MLP 輸出 log 密度 (NGP p.9)，對網路輸出 x_k = log σ_k 求導得 ∂Ĉ/∂x_k = σ_k δ_k · T_{k+1} · [c_k − Σ_{i>k} (w_i / T_{k+1}) c_i]【自算，由 NeRF Eq. 3】，每個顏色通道的絕對值 ≤ σ_k δ_k T_{k+1} ≤ w_k（顏色與背景色在 [0, 1] 時）；合成到背景色 c_bg 時，括號內多一項 −(T_{N+1}/T_{k+1}) c_bg（N＝樣本數），上界不變；顏色那條路是 ∂Ĉ/∂c_k = w_k。所以把論文的「visibility」「density」讀成權重 w_k = T_k α_k 的兩個因子（T_k＝還沒被前面擋掉的比例、α_k＝這個樣本自己的不透明度）：空氣樣本 α ≈ 0、被擋住的樣本 T ≈ 0，兩條路收到的修正都不超過 w_k。這是我們的推導，不是論文寫的式子；它只給上界，不等於實際的梯度占比。注意不可說「越密梯度越大」：σ_k δ_k T_{k+1} = T_k · τ e^{−τ}（τ = σ_k δ_k）在 τ = 1 最大、之後下降，很不透明的樣本收到的 log 密度梯度反而小（第三輪大綱驗收指出，2026-12-02 更正）。
2. **NeRF 的場景是靜態的**：「We represent a static scene as a continuous 5D function that outputs the radiance emitted in each direction (θ, φ) at each point (x, y, z) in space, and a density at each point which acts like a differential opacity …」(NeRF p.1, §1)。
3. **NeRF Fig. 4 caption**（NeRF p.7）：「Removing view dependence prevents the model from recreating the specular reflection on the bulldozer tread. Removing the positional encoding drastically decreases the model's ability to represent high frequency geometry and texture, resulting in an oversmoothed appearance.」
4. **下一集的論文（只供預告用，內容尚未讀）**：Barron, Mildenhall, Verbin, Srinivasan, Hedman. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. arXiv:2111.12077，v1 日期 2021-11-23（來源：https://arxiv.org/abs/2111.12077 頁面的 citation meta，2026-12-02 查）。除了篇名、作者、編號之外，本集不可對它的內容做任何斷言。
5. **NGP Table 2 的「Ours: Frequency」是什麼**（NGP p.10, §5.4；2026-12-02 用 pdftotext 對過原文）：「we also report PSNR for a nearly identical version of our implementation, in which the hash encoding has been replaced by the frequency encoding and the MLP correspondingly enlarged to match Mildenhall et al. [2020] ("Ours: Frequency"; details in Appendix D).」
