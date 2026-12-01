# 事實表：Instant-NGP（系列 4 第一集）

> 用途：寫逐字稿與做動畫時，每個數字、公式都從這裡取，並沿用這裡的出處標法。
> 整理日期：2026-11-24。整理方式：逐頁讀 PDF 頁面影像，數字再用 `pdftotext -raw` 抽出的文字逐一比對。

## 0. 版本與出處標法

- **論文**：Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. arXiv:2201.05989 **v2**（2022-05-04 送出；v1 是 2022-01-16）。https://arxiv.org/abs/2201.05989
- **本表依據的 PDF**：`s4/ep01/paper.pdf`，從 https://arxiv.org/pdf/2201.05989 下載（2026-11-24），PDF 左側浮水印是 `arXiv:2201.05989v2 [cs.CV] 4 May 2022`，共 **15 頁**（pdfinfo），檔案 17,821,526 bytes。
- **期刊**：ACM Trans. Graph. 41, 4, Article 102 (July 2022), 15 pages。DOI 10.1145/3528223.3530127（p.1 ACM Reference Format；arXiv 頁的 Journal reference）。arXiv Comments 寫「To appear in ACM Transactions on Graphics (SIGGRAPH 2022). 15 pages, 13 figures, 3 tables」。
- **頁碼**：「p.N」＝PDF 第 N 頁＝期刊頁碼 102:N（兩者剛好一致）。
- **標記**：
  - `(p.X, §Y / Table Z / Fig. N / Eq. n)`＝論文原文，可回 PDF 核對。
  - 【自算】＝論文沒寫，是我們依論文公式或數字計算的。
  - 【推定】＝論文沒明說，我們依上下文推斷的。
  - 【不一致】＝論文內兩處對不上，見第 10 節。

---

## 1. 問題設定：為什麼需要 input encoding

- 神經網路的輸入先經過 encoding 映射到高維空間，是從小模型取得高近似品質的關鍵；最成功的 encoding 多半是可訓練、針對任務設計的資料結構，它們承擔大部分學習工作，讓 MLP 可以變小 (p.2, §1)。
- 這些資料結構的缺點：依賴 heuristics 與結構修改（pruning、splitting、merging），讓訓練變複雜、方法綁定特定任務，或在 GPU 上因 control flow 與 pointer chasing 而變慢 (p.2, §1)。
- 本方法只用兩個值設定：參數量 T 與想要的最細解析度 N_max (p.2, §1)。

### 1.1 Frequency encoding（頻率編碼）
- Vaswani et al. 把純量位置 x 編碼成 L 組 sin／cos：enc(x) = (sin(2⁰x), sin(2¹x), …, sin(2^{L−1}x), cos(2⁰x), …, cos(2^{L−1}x)) (p.2, §2, Eq. 1)。
- NeRF 用同一公式對 5 維光場的每一維**各自獨立**編碼；論文把這一族稱為 frequency encodings (p.2, §2)。
- 論文對它的實際評估是透過實驗：同一個中等大小網路（8 hidden layers、每層 256 寬）加上 frequency encoding，比完全不編碼準很多 (p.3, §2「Sparse parametric encodings」, Fig. 2(a)(b))；但要用大 MLP，所以慢（見 §1.4 Fig. 2 數字、§7 Table 2「Ours: Frequency」）。
- 不編碼：網路「只能學到位置的相當平滑的函數」，光場近似很差 (p.3, §2, Fig. 2(a))。
- One-blob encoding（Müller 2019/2020）：one-hot 的連續版，在有界區域比 frequency encoding 準，但只有單一尺度 (p.2, §2)。

### 1.2 Parametric encoding（參數化編碼）的共同想法
- 把額外的可訓練參數（feature vectors）放在輔助資料結構（grid 或 tree）裡，依輸入 x 查表並（可選）內插 (p.2, §2「Parametric encodings」)。
- 好處：每次反向傳播只更新很少的參數。例：3D trilinear 內插的 feature grid，每個樣本只需更新 **8 個**格點 (p.2, §2)。所以參數總數雖多，訓練時的 FLOPs 與記憶體存取並沒有顯著增加；MLP 變小後能更快收斂且不犧牲品質 (p.2, §2)。
- 代價：記憶體用量較大 (p.2, §2)；「dense grids of trainable features consume much more memory than the neural network weights」(p.3, §2)。

### 1.3 Dense grid（稠密格子）的問題
- 浪費一：把和表面附近一樣多的 feature 分配給空的空間；參數量隨 O(N³) 成長，但可見表面只隨 O(N²) 成長 (p.3, §2)。
- 實例：128³ 的 grid 只有 **53 807 個（2.57%）** cell 碰到可見表面 (p.3, §2)。
- 浪費二：自然場景是平滑的，所以用多解析度分解比較合理 (p.3, §2)。Fig. 2(d) 用 8 個共位的 grid，解析度從 16³ 到 173³，每個存 2 維 feature，串接成 16 維；參數不到 (c) 的一半，品質相近 (p.3, §2)。

### 1.4 Sparse／tree-based encoding 的問題
- 若事先知道表面在哪，可用 octree 或 sparse grid 剔除沒用到的 feature；但在 NeRF 中表面要訓練中才浮現 (p.3, §2)。
- NSVF 等採多階段 coarse-to-fine，逐步細分並剔除 grid；有效但訓練流程更複雜，稀疏資料結構必須週期性更新 (p.3, §2)。
- ACORN：用大型輔助 coordinate encoder 網路輸出葉節點的 dense feature grid（約 10 000 個 entry），適應性較高但計算成本更高，只有每個葉節點有足夠多輸入時才攤得掉 (p.3, §2)。

### 1.5 動機實驗（Fig. 2，p.3）——**注意這是 NeRF 任務，不是影像**
每個設定訓練 **11 000 steps**，用論文的 fast NeRF 實作（§5.4），只改 input encoding 與 MLP 大小；數字為「MLP 參數＋encoding 參數」、訓練時間 mm:ss、PSNR (p.3, Fig. 2 caption)：

| 設定 | 參數 | 時間 | PSNR (dB) |
|---|---|---|---|
| (a) No encoding | 411 k + 0 | 11:28 | 18.56 |
| (b) Frequency [Mildenhall 2020] | 438 k + 0 | 12:45 | 22.90 |
| (c) Dense grid, single resolution | 10 k + 33.6 M | 1:09 | 22.35 |
| (d) Dense grid, multi resolution | 10 k + 16.3 M | 1:26 | 23.62 |
| (e) Hash table (ours) T = 2¹⁴ | 10 k + 494 k | 1:48 | 22.61 |
| (f) Hash table (ours) T = 2¹⁹ | 10 k + 12.6 M | 1:47 | 24.58 |

- caption：(e) 與 (b) 參數量相近，訓練「over 8× faster」，原因是參數更新稀疏與 MLP 較小；(f) 增加參數可再提高準確度而不明顯增加訓練時間 (p.3, Fig. 2)。【不一致】見第 10 節第 1 條。
- (c) 是 128³ trilinear 內插、16 維 feature，共 33.6 M 可訓練參數 (p.3, §2)。
- 正文：hash 版「reconstruction quality is comparable to the dense grid encoding, despite having 20× fewer parameters」(p.3, §2)。【不一致】見第 10 節第 2 條。

---

## 2. 方法的零件（§3，p.4–6）

### 2.1 整體流程（Fig. 3，p.4）
1. 對輸入座標 x，在 L 個解析度層各找出包住它的 voxel，對 voxel 角點的整數座標做 hash 得到索引。
2. 用索引到該層的 hash table θ_l 查出 F 維 feature vector。
3. 依 x 在該層 voxel 內的相對位置做線性內插。
4. 把各層結果與輔助輸入 ξ ∈ ℝ^E 串接，得到 MLP 輸入 y ∈ ℝ^{LF+E}。
5. 送進 MLP m(y; Φ)。訓練時 loss 梯度經 MLP、串接、線性內插，最後累加到被查到的 feature vectors。
(p.4, Fig. 3 caption)
- Fig. 3 的 2D 示意參數：L = 2、b = 1.5，hash table 畫成 T = 8 列（索引 0–7）、每列 F 格 (p.4, Fig. 3)。

### 2.2 每層解析度（幾何級數）
- 每層解析度是最粗 N_min 到最細 N_max 之間的幾何級數 (p.4, §3)：
  - N_l := ⌊N_min · b^l⌋ (p.4, Eq. 2)
  - b := exp( (ln N_max − ln N_min) / (L − 1) ) (p.4, Eq. 3)
- b 是 growth factor；因為層數 L 多，b 通常很小；論文的使用案例 b ∈ [1.26, 2] (p.4, §3)。
- l 從 0 開始：Fig. 3 標 l = 0、l = 1，邊長 1/N₀、1/N₁ (p.4, Fig. 3)。【推定】所以 l = 0…L−1，N_{L−1} = N_max。
- 【自算】N_min = 16、L = 16 時：N_max = 512 → b = 32^{1/15} ≈ 1.2599；N_max = 524 288 = 2¹⁹ → b = 2。剛好是論文說的 [1.26, 2] 兩端，與 Table 1 的 N_max 範圍一致。
- 【自算】N_min = 16、N_max = 512、L = 16 的各層 N_l：16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256, 322, 406, 512。
- 層數只需 O(log(N_max/N_min))，所以 N_max 可以保守地取大 (p.5, §3「Implicit hash collision resolution」)。
- N_max 取法：配合訓練資料中最細的細節 (p.4, §3)。各任務：NeRF 與 SDF 是 2048 × 場景大小；**gigapixel image 是影像寬度的一半**；radiance caching 是 2¹⁹ (p.6, §4「Architecture」)。

### 2.3 每層的格點、hash table 與 T、F
- 對第 l 層，輸入 x ∈ ℝ^d 先乘以該層解析度，再取下整與上整：⌊x_l⌋ := ⌊x · N_l⌋、⌈x_l⌉ := ⌈x · N_l⌉，兩者張成一個有 2^d 個整數頂點的 voxel (p.4, §3)。
- 每層有固定大小、最多 T 筆的 feature vector 陣列 (p.4, §3)。
- **粗層 1:1**：若該層 dense grid 需要的參數不超過 T，即 (N_l + 1)^d ≤ T，就直接 1:1 對應，不會碰撞 (p.4, §3)。
- **細層 hash**：否則用 hash function h: ℤ^d → ℤ_T 索引，實際上把陣列當 hash table 用，「although there is no explicit collision handling」(p.4, §3)。
- encoding 參數量 θ 是 O(T)，上界 T · L · F，論文中一律是 T · 16 · 2 (p.4, §3)。
- 【自算】d = 2、N_min = 16、N_max = 512、L = 16、F = 2 時，1:1（不碰撞）的層數：T = 2¹⁰ 有 3 層、2¹² 有 6 層、2¹⁴ 有 9 層、2¹⁶ 有 12 層、2¹⁸ 有 15 層。實際 encoding 參數量（每層取 min((N_l+1)², T) × F 再加總）：T = 2¹⁴ 時 285 310（上界 524 288）。

### 2.4 Hash function（確切公式）
- h(x) = ( ⊕_{i=1}^{d} x_i π_i ) mod T (p.4, Eq. 4)，⊕ 是 bit-wise XOR，π_i 是互不相同的大質數 (p.4, §3)。出處標為 spatial hash function [Teschner et al. 2003] (p.4, §3)。
- 效果：把每一維的線性同餘（pseudo-random）排列結果 XOR 起來，消除各維對 hash 值的相關性 (p.4, §3)。
- 只需 d − 1 個維度做排列：π₁ := 1（為了更好的 cache coherence），**π₂ = 2 654 435 761**，**π₃ = 805 459 861** (p.4, §3)。
- 論文試過另外三種 hash：PCG32 RNG（統計性質更好，但品質沒提升、成本較高）；用 space-filling curve 排序 ℤ^d 的低位元、只 hash 高位元（look-up coherence 較好但品質變差，加速只比 π₁ = 1 好一點點）；把 hash 當成空間上 dense grid 的 tiling（加速小、品質損失大）(p.11, §6「Choice of hash function」)。

### 2.5 d 維線性內插
- 每個角點的 feature 依 x 在 hypercube 內的相對位置做 d-linear 內插，內插權重 w_l := x_l − ⌊x_l⌋ (p.4, §3)。2D 就是 bilinear（4 個角），3D 是 trilinear（8 個角）。
- 內插讓 enc(x; θ) 以及經過 chain rule 的 m(enc(x; θ); Φ) 連續；不內插會出現沿格線的不連續，輸出呈 blocky (p.6, §3「d-linear interpolation」)。
- 但導數仍不連續（例如 SDF 的法向量）。附錄 A 提出 smoothstep S₁(x) = x²(3 − 2x)（Eq. 5），導數 S₁′(x) = 6x(1 − x)（Eq. 6），可讓 encoding 成為 C¹；並把每層偏移半個 voxel 1/(2N_l) 避免零導數點對齊 (p.13, App. A)。**論文所有結果都沒用它**，因為重建品質會小幅下降 (p.6, §3；p.13, App. A)。

### 2.6 串接與 MLP
- 各層內插後的 feature 加上輔助輸入 ξ ∈ ℝ^E（例如編碼後的視角方向、radiance caching 的材質參數）串接成 y ∈ ℝ^{LF+E} (p.4, §3)。
- 選串接而不是相加（reduction）：可平行處理各層；相加後維度從 LF 降到 F 可能太小。但承認若網路遠比 encoding 貴，相加可能比較好；所以串接是預設、不是硬性規則 (p.11, §6「Concatenation vs. reduction」)。
- **MLP（NeRF 以外的所有任務）**：2 個 hidden layers、寬 64、ReLU、線性輸出層 (p.6, §4「Architecture」)。
- **MLP（NeRF）**：density MLP 接 color MLP 兩段串接 (p.9, §5.4)。
  - density MLP 把 hash encoded 位置映成 16 個輸出，第一個當 log-space density (p.9, §5.4)。
  - color MLP 輸入＝density MLP 的 16 個輸出＋視角方向投影到球諧函數前 16 個係數（到 degree 4）(p.9, §5.4)。
  - 輸出 RGB：低動態範圍（sRGB）用 sigmoid；高動態範圍用 exponential (p.9, §5.4)。
  - 依 Fig. 10：density MLP 1 個 hidden layer、color MLP 2 個 hidden layers，都 64 寬 (p.9, §5.4；Fig. 10 選 N_layers = 2、N_neurons = 64)。
- 非空間的輔助維度 ξ：NRC 用 one-blob encoding，NeRF 用 spherical harmonics (p.6, §4「Non-spatial input dimensions」)。

---

## 3. 超參數（Table 1，p.4；§4，p.6）

### 3.1 Table 1（p.4）「Only the hash table size T and max. resolution N_max need to be tuned to the task」

| 參數 | 符號 | 值 |
|---|---|---|
| Number of levels | L | 16 |
| Max. entries per level (hash table size) | T | 2¹⁴ to 2²⁴ |
| Number of feature dimensions per entry | F | 2 |
| Coarse resolution | N_min | 16 |
| Finest resolution | N_max | 512 to 524288 |

- (F = 2, L = 16) 在所有應用中接近 Pareto 最佳，所以所有結果都用這組並推薦為預設 (p.5, §3「Performance vs. quality」；Fig. 5)。
- F 的選擇也與 GPU 有關：F 小有利 cache locality，F 大有利 memory coherence（F 寬的向量載入）；F = 2 是最佳 cost-quality 折衷 (p.6, §4)。F = 1 在 RTX 3090 上慢，因為 atomic half-precision 累加只對 2D 向量有效率 (p.5, Fig. 5 caption)。

### 3.2 訓練設定（§4，p.6）
- 初始化：MLP 權重用 Glorot & Bengio [2010]；hash table entry 用均勻分布 𝒰(−10⁻⁴, 10⁻⁴)；也試過 zero-init 等，初期收斂都略慢；hash table 對初始化不敏感 (p.6, §4「Initialization」)。
- Optimizer：Adam，β₁ = 0.9、β₂ = 0.99、ε = 10⁻¹⁵；小 ε 在 hash table 梯度稀疏且弱時能明顯加速收斂 (p.6, §4「Training」)。
- L2 regularization 10⁻⁶，只加在 MLP 權重，不加在 hash table (p.6, §4)。
- Loss：gigapixel image 與 NeRF 用 L² loss；SDF 用 MAPE = |prediction − target| / (|target| + 0.01)；NRC 用 luminance-relative L² (p.6, §4)。
- Learning rate：SDF 10⁻⁴，其他 10⁻² (p.6, §4)。
- Batch size：NRC 2¹⁴，其他 2¹⁸ (p.6, §4)。
- hash table entry 梯度恰為 0 時跳過其 Adam step，約快 10%（T ≫ BatchSize 時常見）；違反 Adam 的部分假設，但沒觀察到收斂變差 (p.6, §4)。
- 訓練步數：gigapixel image 與 NeRF 31 000 steps；SDF 11 000 steps (p.5, Fig. 4 與 Fig. 5 caption)。
- NeRF 的 learning rate 排程：20 k steps 後乘 0.33，之後每 10 k steps 再乘一次 (p.10, §5.4)。

### 3.3 實作與效能（§4，p.6）
- 用 CUDA 實作，整合進 tiny-cuda-nn 的 fully-fused MLP (p.6, §4)。
- footnote 1：相對於 naive Python 實作約快 10 倍；也釋出 PyTorch bindings (p.6, footnote 1)。
- hash table entry 用 half precision（每筆 2 bytes）存，另存一份 full precision master copy 做 mixed-precision 更新 (p.6, §4「Performance considerations」)。
- 逐層計算：先替所有輸入查第 1 層，再第 2 層……讓同時只需少數幾層 hash table 留在 cache (p.6, §4)。
- **效能斷崖**：T ≤ 2¹⁹ 時效能大致固定，超過就明顯下降；原因是 RTX 3090 的 6 MB L2 cache 在 2 · T · F > 6 · 2²⁰ 時裝不下單層（2 是半精度的 bytes）(p.6, §4；p.5, Fig. 4 caption「A performance cliff is visible at T > 2¹⁹」)。
- 記憶體與 T 成線性；品質與效能隨 T 次線性變化 (p.5, §3「Performance vs. quality」)。

---

## 4. Hash collision（碰撞）怎麼處理

- **沒有顯式處理**：「we do not explicitly handle collisions of the hash functions by typical means like probing, bucketing, or chaining. Instead, we rely on the neural network to learn to disambiguate hash collisions itself」(p.3, §2)；好處是避免 control flow divergence、降低實作複雜度、提高效能，且記憶體配置可預測、與資料無關 (p.3, §2)。
- 「there is no explicit collision handling. We rely instead on the gradient-based optimization to store appropriate sparse detail in the array, and the subsequent neural network m(y; Φ) for collision resolution」(p.4, §3)。
- **多解析度互補**（p.5, §3「Implicit hash collision resolution」）：
  - 粗層（以及 encoding 整體）是 injective，沒有碰撞，但只能表示低解析度版本。
  - 細層能抓小特徵，但碰撞多。
  - 同一層中 ⌊x_l⌋ 相同的相鄰輸入不算碰撞；碰撞是指**不同**整數座標 hash 到同一索引。
  - 這種碰撞在空間中 pseudo-random 散布，統計上不太可能在某一對點的**每一層**同時發生。
- **梯度平均、重要的樣本主導**（p.5, §3）：碰撞的訓練樣本梯度會平均；樣本對最終重建的重要性很少相等。例：radiance field 可見表面上的點（高可見度、高密度，兩者都乘到梯度大小上）會讓 table entry 大幅改變，碰巧共用同一 entry 的空白空間的點梯度小得多。結果是重要樣本的梯度主導平均，該 entry 會依權重較高的需求被最佳化。
- 粗到細的範圍保證「所有可能發生有意義學習的尺度都被包含，不論稀疏程度」(p.5, §3)。
- **Online adaptivity**：若輸入分布集中到小區域，細層碰撞變少，能學到更準的函數；即 encoding 自動適應訓練資料分布 (p.6, §3「Online adaptivity」)。
- **MLP 有助於解碰撞**：把 MLP 換成單一線性層（類似 direct voxel 方法），品質明顯下降；MLP 較能抓 specular 並解決跨層的 hash 碰撞（表現為高頻 artifact）；MLP 只比 linear 貴 15% (p.10, §5.4「Comparison with direct voxel lookups」；p.9, Fig. 11，兩個模型都訓練 1 min)。
- **碰撞的殘留副作用**：SDF 上可見的「grainy」microstructure，論文歸因於 MLP 無法完全補償的 hash collision (p.11, §6「Microstructure due to hash collisions」；p.8, Fig. 7 caption；p.9, §5.2)。
- 論文**沒有**報告任何碰撞率的實測數字（見第 9 節「沒找到」）。

---

## 5. 四個任務的實驗數字

### 5.1 Gigapixel image（§5.1，p.7；Fig. 1、4、5、6）
- 任務：學 2D 影像座標 → RGB (p.2, §1；p.7, §5.1)。
- **Tokyo 全景（Fig. 1）**：ACORN 訓練 **36.9 h** 達 PSNR **38.59 dB**；本方法參數量相近（T = 2²⁴）時，**2.5 minutes** 達到同樣 PSNR，**4 min** 達到最高 **41.9 dB** (p.7, §5.1)。
- 加速來源（論文自己的拆解）：約 10× 來自 tiny-cuda-nn 的 fully fused CUDA kernels；encoding 讓 MLP 小很多，貢獻其餘大部分的 10×–100× 加速；作者認為最大價值是簡單（ACORN 需要自適應細分與 learning curriculum）(p.7, §5.1)。
- **Fig. 6（Girl With a Pearl Earring）**：20 000 × 23 466 解析度（469 M RGB pixels）；T = 2¹²、2¹⁷、2²² 時模型分別有 117 k、2.7 M、47.5 M 可訓練參數；只用輸入自由度的 3.4%，最後一個模型 PSNR **29.8 dB** (p.7, Fig. 6 caption)。
  - 【自算】47.5 M ÷ (469 M × 3) ≈ 3.38%，與 3.4% 相符。
- Fig. 1：gigapixel 欄位標「Trained for 1 second / 15 seconds / 60 seconds / reference」，未附數字 (p.1, Fig. 1)。
- Fig. 4：Pluto、Mars、Tokyo 三張影像，PSNR 對訓練時間，T 從 2¹⁴ 到 2²⁴；只有曲線，沒有表格數字 (p.5, Fig. 4)。
- Fig. 5：Tokyo，F ∈ {1, 2, 4, 8}、L 變動；gigapixel 固定 F · T · L = 2²⁸ (p.5, Fig. 5 caption)。
- gigapixel 用 N_max = 影像寬度的一半 (p.6, §4)、L² loss、lr 10⁻²、batch 2¹⁸ (p.6, §4)、31 000 steps (p.5, Fig. 4/5 caption)。

### 5.2 Neural SDF（§5.2，p.7–9；Fig. 7）
- 對照：NGLOD [Takikawa 2021]（在 octree 葉節點查 feature，等於無碰撞的類比，固定 growth factor b = 2）；論文在同框架重新實作 NGLOD（App. B：F = 8、L = 10、從 l = 4 開始查）(p.7, §5.2；p.13, App. B)；另加 frequency encoding baseline (p.7, §5.2)。
- Fig. 7（11 000 steps；數字為 params／mm:ss／IoU）(p.8, Fig. 7)：

| 模型位置（論文圖上未標名稱） | NGLOD | Hash (ours) | Frequency |
|---|---|---|---|
| 上排左 | 22.3 M／1:56／0.9777 | 12.2 M／1:14／0.9812 | 124.9 k／1:32／0.8432 |
| 上排右（caption 標 Bearded Man） | 16.0 M／1:49／0.9998 | 12.2 M／1:54／0.9997 | 124.9 k／2:10／0.9898 |
| 下排左 | 11.1 M／1:37／0.9911 | 12.2 M／1:19／0.9872 | 124.9 k／1:35／0.8470 |
| 下排右 | 24.2 M／1:50／0.9749 | 12.2 M／1:04／0.9691 | 124.9 k／1:21／0.7575 |

  - 【推定】上排左是 Fig. 1／Fig. 5 的 Cow，下排左是 Fig. 4 的 Lizard，下排右是 Fig. 4 的 Clockwork；論文 Fig. 7 本身沒標。
- IoU 定義：交集體積／聯集體積，≤ 1；在 bounding box 內均勻分布的 1.28 億個點比較 SDF 正負號 (p.7, footnote 2)。
- 結論：NGLOD 視覺品質最高，但只在貼合 octree 的 cell 內訓練 SDF；hash 的 IoU 相近，且整個空間都有定義（可做 soft shadow 等）；但有表面粗糙的 microstructure (p.7–8, §5.2；Fig. 7 caption)。

### 5.3 Neural radiance caching, NRC（§5.3，p.9；Fig. 8、9）
- MLP 從 feature buffer 逐像素預測顏色，**在即時渲染中線上訓練**，每 frame 的訓練預算 1 ms (p.8, Fig. 8 caption)。
- 與 Müller 2021 的 triangle wave encoding 比：畫質更銳利，frame rate 從 **147 降到 133 FPS**（1920 × 1080），額外 **0.7 ms**，且這 0.7 ms 同時包含訓練與推論 (p.9, §5.3；p.8, Fig. 9)。
- Fig. 9 標題寫「T = 15」(p.8, Fig. 9)。【不一致】見第 10 節第 3 條。

### 5.4 NeRF（§5.4，p.9–10；Table 2；App. E）
- **Table 2**（p.10）合成場景 PSNR (dB)：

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

- mip-NeRF、NSVF、NeRF 的數字取自各自的論文，它們需要「∼hours」訓練 (p.10, Table 2 caption)。
- 論文的解讀：PSNR 在 15 s 訓練後與 NeRF、NSVF 相當，1 min 到 5 min 與 mip-NeRF 相當 (p.10, §5.4)。
- 「Ours: Frequency」把 hash encoding 換成 frequency encoding 並放大 MLP 以近似 Mildenhall 2020；約 5 min 接近 NeRF 品質，但被完整方法 5 s–15 s 的結果超越，「amounting to a 20–60× improvement that can be attributed to the hash encoding」(p.10, Table 2 caption 與 §5.4)。
- 強項：Ficus、Drums、Ship、Lego 等幾何細節多的場景 PSNR 最佳；弱項：mip-NeRF 與 NSVF 在複雜 view-dependent 反射的場景（如 Materials）勝出，論文歸因於為了速度而必須用小 MLP (p.10, §5.4)。
- 每 step 成本：Ours: Hash 約 6 ms，5 min 約 50 k steps；Ours: Frequency 約 30 ms／step，5 min 約 10 k steps，延長訓練可能還會再進步 (p.10, §5.4)。
- 論文自承：需要另外研究才能把 ray marching 策略的影響與 encoding／網路架構分開量化 (p.10, §5.4)。
- MLP 大小 ablation（Fig. 10，Lego，31 000 steps）：density MLP 加深沒有改善；依此選 N_layers = 2、N_neurons = 64 (p.9, Fig. 10)。
- 「At HD resolutions, synthetic and even real-world scenes can be trained in seconds and rendered at 60 FPS」(p.9, §5.4)。
- Fig. 12：modular synthesizer 在單張 RTX 3090 上 1080p 累積 128 samples 花 5 秒；右圖是 10 FPS 的互動 session，同一張 GPU (p.10, Fig. 12)。
- Ray marching 加速（App. E，p.14–15）：合成場景固定步長 Δt = √3/1024；其他場景 Δt = t/256，夾在 [√3/1024, s · √3/1024]；transmittance 低於 ε = 10⁻⁴ 就停 (p.14, §E.1)。Occupancy grid 解析度 128³，合成場景 K = 1、大型真實場景 K ∈ [1, 5]；每 16 iterations 更新，密度衰減 0.95，門檻 0.01 · 1024/√3 (p.15, §E.2)。
- Table 3（p.15）：Ours: Hash batch 256 Ki samples、每條 ray 3.1 到 25.7 samples、每 batch 10 Ki 到 85 Ki rays；Ours: Freq. 256 Ki、2.5 到 9、29 Ki 到 105 Ki；mip-NeRF 1 Mi、128 coarse + 128 fine、4 Ki。256 Ki 比 mip-NeRF 的 batch 小 4 倍 (p.15, §E.3)。

### 5.5 Frequency baseline 的網路設定（App. D，p.14 的表）

| Primitive | Hidden layers | Neurons | Frequencies | Learning rate |
|---|---|---|---|---|
| SDF | 8 | 128 | 10 | 3 · 10⁻⁴ |
| NRC | 3 | 64 | 10 | 10⁻² |
| NeRF | 7 / 1 | 256 / 256 | 16 / 4 | 10⁻³ |

- NeRF 欄的第一個數字是 density MLP、第二個是 color MLP；NRC 用 triangle waves 而非 sin/cos (p.14, App. D)。

---

## 6. 效能宣稱與其硬體條件

- 摘要：「training of high-quality neural graphics primitives in a matter of seconds, and rendering in tens of milliseconds at a resolution of 1920×1080」；「combined speedup of several orders of magnitude」(p.1, Abstract)。
- Fig. 1 caption：「instant training ... on a single GPU」，**沒寫 GPU 型號** (p.1, Fig. 1)。
- 明確寫出 RTX 3090 的地方：Fig. 4 caption（cache 斷崖）(p.5)、§4 效能考量（6 MB L2）(p.6)、Fig. 5 caption（F = 1 慢）(p.5)、Fig. 12 caption (p.10)、App. C.2 OptiX 加速 (p.14)。
- 【推定】Table 2、Fig. 2、Fig. 7 的訓練時間是在同一張 RTX 3090 上量的；論文在這些表／圖的 caption 沒有重寫 GPU 型號（第 9 節）。
- 解析度條件：NRC 的 133／147 FPS 是 1920 × 1080 (p.8–9)；Fig. 12 是 1080p (p.10)；「60 FPS」是 HD 解析度 (p.9)。

---

## 7. 論文自己承認的限制與 failure cases

論文**沒有**名為 Limitations 的章節；相關內容在 §6 Discussion and Future Work (p.11) 與實驗節中：
1. **Hash collision 造成的 microstructure**：最明顯在 SDF 上，是 MLP 無法完全補償的碰撞；未來可能用過濾 hash table 查詢或加平滑先驗解決 (p.11, §6；p.8, Fig. 7；p.9, §5.2「does not disappear with longer training times」)。
2. **Generative setting**：feature 不是排成規則格子，與輸入域沒有 bijective 對應，難以像 StyleGAN 那樣用 CNN 生成 (p.11, §6)。
3. **Hash function 是手工設計的**：未來可把它最佳化，例如可微的連續索引或演化式搜尋 (p.11, §6)。
4. **串接 vs 相加**：串接是預設而非硬性規則；網路遠比 encoding 貴時，相加可能較好 (p.11, §6)。
5. **NeRF 上複雜 view-dependent 反射較弱**（Materials 場景），歸因於小 MLP (p.10, §5.4)。
6. **效能斷崖**：T > 2¹⁹ 時超出 RTX 3090 L2 cache (p.5, Fig. 4；p.6, §4)。
7. **導數不連續**：d-linear 內插的導數不連續；smoothstep 可補救但會降品質，論文結果都沒用 (p.6, §3；p.13, App. A)。
8. **Ray marching 的貢獻未獨立量化** (p.10, §5.4)。
9. **F = 1 在 RTX 3090 上慢**（硬體相關）(p.5, Fig. 5 caption)。

---

## 8. 授權

### 8.1 官方程式碼 NVlabs/instant-ngp
- 檔案：`LICENSE.txt`，https://github.com/NVlabs/instant-ngp/blob/master/LICENSE.txt （2026-11-24 經 GitHub API `repos/NVlabs/instant-ngp/license` 取回全文並讀過；GitHub 判定為 `other`／`NOASSERTION`）。
- 名稱：**NVIDIA Source Code License for instant neural graphics primitives**，Copyright (c) 2022-2025, NVIDIA Corporation & affiliates。
- 關鍵條款 3.3 Use Limitation：Work 與其衍生作品「only may be used or intended for use non-commercially」，「"non-commercially" means for research or evaluation purposes only」；NVIDIA 自己可以商用。
- 結論：**非商用（僅研究或評估用途）**。營利頻道的影片畫面不能用它跑出的結果或其衍生程式的輸出；只能拿來對照理解。

### 8.2 相關：tiny-cuda-nn（論文的 fully-fused MLP 框架）
- https://github.com/NVlabs/tiny-cuda-nn/blob/master/LICENSE.txt （同日經 GitHub API 讀過；GitHub 判定 `NOASSERTION`）：Copyright (c) 2020-2025 NVIDIA CORPORATION；內文是三條款的 BSD 式授權（保留版權聲明、二進位散布附聲明、不得用 NVIDIA 名義背書），**沒有**非商用條款。
- 【推定】它的 PyTorch bindings 理論上可用於營利影片的自製實驗；但為了保守與畫面一致，本集仍建議自製實驗用我們自己寫的純 PyTorch（見大綱）。要用 tiny-cuda-nn 前請主對話再確認一次。

### 8.3 論文本身
- arXiv 頁面授權連結：http://arxiv.org/licenses/nonexclusive-distrib/1.0/（arXiv non-exclusive license to distribute 1.0，不是 CC）。
- PDF p.1 版權聲明：「© 2022 Copyright held by the owner/author(s). Publication rights licensed to ACM. This is the author's version of the work. It is posted here for your personal use. Not for redistribution.」(p.1)。
- 結論：論文圖表**一律重畫**並標出處，不截圖。
- 論文內圖片素材另有第三方授權，**連重畫都不要用這些具體影像**：Fig. 1 照片 © Trevor Dobson（CC BY-NC-ND 2.0）(p.1)；Fig. 6 Girl With a Pearl Earring renovation © Koorosh Orooj（CC BY-SA 4.0）(p.7)；Fig. 7 Bearded Man © Oliver Laric（CC BY-NC-SA 2.0）(p.8)；Fig. 13 雲資料 © Walt Disney Animation Studios（CC BY-SA 3.0）(p.11)。

---

## 9. 沒找到（論文沒寫，不可猜）

1. Tokyo 全景（Fig. 1、§5.1）的實際像素解析度。
2. Fig. 1、Table 2、Fig. 2、Fig. 7 的訓練時間用的 GPU 型號沒在這些 caption 重寫（只在其他圖與 §4 寫 RTX 3090）。
3. 任何 hash collision 率的實測數字（各層有幾 % 的格點撞號）。
4. Fig. 4／Fig. 5 曲線的確切數值（只有圖，沒有表）。要引用只能說趨勢。
5. Fig. 6 用的 N_max 與訓練時間。
6. gigapixel 任務在不同 encoding（frequency、dense grid）下的對照數字——論文的 encoding 對照（Fig. 2）是 NeRF，不是影像。
7. 各 T 值的實際記憶體用量（只說與 T 線性）。
8. 獨立的 Limitations 章節（不存在，只有 §6 Discussion）。
9. ACORN 對照是否在同一張 GPU 上量（§5.1 只寫 36.9 h，沒寫硬體）。

---

## 10. 論文內前後不一致或需要小心的地方

1. **「over 8× faster」**（p.3, Fig. 2 caption）對照圖下數字：(b) 12:45 = 765 s、(e) 1:48 = 108 s。【自算】765 / 108 ≈ **7.1×**，不到 8×。影片若引用要用圖下的時間數字自己算，不要照抄「8×」。
2. **「20× fewer parameters」**（p.3, §2）：【自算】(d) 16.3 M ÷ (e) 494 k ≈ 33×；(c) 33.6 M ÷ (e) 494 k ≈ 68×；(c) 33.6 M ÷ (f) 12.6 M ≈ 2.7×。沒有任何一對剛好是 20×。影片不引用「20×」。
3. **Fig. 9 的「T = 15」**（p.8）：依 Table 1 的範圍 2¹⁴–2²⁴，【推定】應是 log₂ T = 15，即 T = 2¹⁵。影片若提到要標【推定】，或乾脆不提 T。
4. **NeRF 的 MLP 規格**：§4 說「all tasks, except for NeRF」用 2 hidden layers × 64 (p.6)；§5.4 說 density MLP 1 層、color MLP 2 層、都 64 寬 (p.9)。兩處不矛盾，但 Fig. 10 的 N_layers 指的是 color MLP 的層數 (p.9, Fig. 10 caption)，引用時要講清楚。
5. **系列企劃裡的描述**「梯度大的那個（靠近物體表面）會贏」：論文原意是「碰撞樣本的梯度被平均，較重要（梯度較大）的樣本主導平均」(p.5)，不是二選一的「贏」。旁白要用「主導平均」的說法。
6. **2D 影像沒有「空白空間」**：論文的「重要樣本主導」例子是 radiance field 中可見表面 vs 空白空間 (p.5)。2D 影像每個像素都有 loss，【推定】這個機制在影像任務上的作用比較弱，主要靠多解析度。這是我們的推論，要用自製實驗驗證（大綱實驗 C）。
