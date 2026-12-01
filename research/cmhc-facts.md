# cmHC 事實表（arXiv 2611.27193v1）

> 用途：寫 8–10 分鐘解說影片腳本大綱用。每一條都能回 PDF 核對。
> 產出日期：2026-11-24。PDF：`research/cmhc-2611.27193.pdf`（2,992,919 bytes，32 頁，A4；arXiv 下載時 Content-Length 相同、檔尾有 `%%EOF`）。
>
> **來源標記**
> - 【論文】＝PDF 原文寫的（頁碼＝PDF 實體頁碼，跟頁尾印的頁碼一致）
> - 【源碼】＝arXiv LaTeX 原始碼 `main.tex`（`https://arxiv.org/e-print/2611.27193`，用來確認符號巨集；內容跟 PDF 一致）
> - 【code】＝GitHub `Newiz430/cmHC` 實查，commit `44bf0ce1589334fb9d04c0bb26759a66cb6c8b62`（master，pushed 2026-11-23T06:38:48Z）
> - 【推論】＝我（subagent）自己算的或自己判斷的，論文沒寫
> - 「待人工核對」＝我拿不準，需要人看 PDF 確認
>
> 公式的符號都是從 PDF 頁面影像讀的，再拿 LaTeX 原始碼比對過。收縮映射的符號在 PDF 裡是手寫體小寫 c，原始碼是 `\mathscr{c}`（`main.tex:45` 的巨集 `\model` = `$\mathscr{c}$\texttt{mHC}`，字型套件 `\usepackage[scr=boondoxo]{mathalpha}` 在 `main.tex:43`）。方法名稱裡的「c」也是同一個符號。

---

## A. 書目

| 項目 | 內容 | 定位 |
|---|---|---|
| 標題 | cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction（c 是手寫體 𝒸，`\mathscr{c}`） | p.1；abs 頁 `<title>` |
| 作者（依序） | Haowei He¹\*, Ziwen Zhao²\*†, Chenshuo Pan¹\*, Gang Lin³†, Zhihao Yang¹, Chao Wang¹, Xinzhang Liu¹, Kaidong Yu¹, Han Gao⁴, Dongfang Li³, Menglin Yang², Shuangyong Song¹✉, Yongxiang Li¹✉ | p.1；abs 頁 `citation_author` 順序相同 |
| 單位 | ¹Xingchen AGI Lab, China Telecom；²The Hong Kong University of Science and Technology (Guangzhou)；³Harbin Institute of Technology (Shenzhen)；⁴Huawei Technologies Co., Ltd. | p.1 |
| 註記 | \* Equal contribution（He、Zhao、Pan）；† 在 Xingchen AGI Lab 實習期間完成（Zhao、Lin）；✉ 通訊作者 Shuangyong Song、Yongxiang Li | p.1 頁尾註 |
| arXiv 版本 | **v1**，Fri, 20 Nov 2026 06:26:11 UTC（3,022 KB）；目前只有 v1 | abs 頁 Submission history（2026-11-24 實查） |
| PDF 上的日期 | 右上角印 2026-11-23；左側浮水印 `arXiv:2611.27193v1 [cs.LG] 20 Nov 2026` | p.1 |
| 分類 | Machine Learning (cs.LG) | abs 頁 |
| 論文授權 | arXiv non-exclusive distribution license 1.0（`arxiv.org/licenses/nonexclusive-distrib/1.0/`），**不是 CC 授權** | abs 頁 |
| 關鍵字 | Hyper-Connections, Birkhoff Polytope, large language model, geometry, pretraining | p.1 |
| Code | https://github.com/Newiz430/cmHC ，**Apache-2.0**（GitHub API `license.spdx_id`），repo 建立於 2026-09-18 | p.1；【code】 |

【推論】論文授權是 arXiv 預設授權，不是 CC：圖表照頻道規則「重畫並標出處」可以，但不要直接截圖貼進影片。

---

## B. 問題設定

### B.1 Hyper-connections（HC）是什麼
- 【論文】HC（Zhu et al., 2025）把一般的 residual connection 擴成**多條 feature stream**，stream 之間用可學的方式混合（p.1 §1；Figure 1(a) p.2）。
- 【論文】式 (1)（p.3 §2 Preliminary）：HC 維持 $n$ 條 feature stream $\mathbf{x}_l \in \mathbb{R}^{n\times d}$，更新方式是
  $$\mathbf{x}_{l+1} = \mathbf{H}^{\mathrm{res}}_l \mathbf{x}_l + \mathbf{H}^{\mathrm{post}\top}_l f(\mathbf{H}^{\mathrm{pre}}_l \mathbf{x}_l; \boldsymbol{\Theta}_l) \tag{1}$$
  - $\mathbf{H}^{\mathrm{res}}_l \in \mathbb{R}^{n\times n}$：**混合 residual stream** 的矩陣（論文焦點）
  - $\mathbf{H}^{\mathrm{pre}}_l, \mathbf{H}^{\mathrm{post}}_l \in \mathbb{R}^{1\times n}$：把 n 條 stream **聚合**成 layer 的輸入（pre），以及把 layer 輸出**重新分配**回 n 條 stream（post）
  - $f(\cdot;\boldsymbol{\Theta}_l)$：Transformer 子層（attention 或 MLP）
- 【論文】footnote 3（p.9）：每個 Transformer block 有兩個 hyper-connection layer，分別包住 attention 和 MLP。
- 【論文】Figure 1(a)（p.2）畫出 layer $l$ 的架構：$\mathbf{x}_l$ → $\mathbf{H}^{\mathrm{pre}}_l$ → layer $f$ → $\mathbf{H}^{\mathrm{post}}_l$，旁邊是 $\mathbf{H}^{\mathrm{res}}_l$（"Hyper-connection" 方塊）。
- 【論文】mHC 一個 block 的完整寫法是式 (17)（p.16 §A.1）：
  $$\begin{cases}\mathbf{x}'_l = \mathrm{RMSNorm}(\mathrm{flatten}(\mathbf{x}_l)),\\ \mathbf{H}^{\mathrm{pre}}_l = \sigma\left(a^{\mathrm{pre}}_l \mathbf{x}'_l \mathbf{W}^{\mathrm{pre}}_l + \mathbf{b}^{\mathrm{pre}}_l\right),\\ \mathbf{H}^{\mathrm{post}}_l = 2\sigma\left(a^{\mathrm{post}}_l \mathbf{x}'_l \mathbf{W}^{\mathrm{post}}_l + \mathbf{b}^{\mathrm{post}}_l\right),\\ \mathbf{H}^{\mathrm{res}}_l = \text{Sinkhorn-Knopp}\left(a^{\mathrm{res}}_l \mathrm{mat}(\mathbf{x}'_l\mathbf{W}^{\mathrm{res}}_l) + \mathbf{b}^{\mathrm{res}}_l\right),\end{cases} \tag{17}$$
  其中 $\mathbf{W}^{\mathrm{pre}}_l, \mathbf{W}^{\mathrm{post}}_l \in \mathbb{R}^{nd\times n}$、$\mathbf{W}^{\mathrm{res}}_l \in \mathbb{R}^{nd\times n^2}$、$\mathbf{b}^{\mathrm{pre}}_l, \mathbf{b}^{\mathrm{post}}_l \in \mathbb{R}^{1\times n}$、$\mathbf{b}^{\mathrm{res}}_l \in \mathbb{R}^{1\times n^2}$；$a^{\mathrm{pre}}_l, a^{\mathrm{post}}_l, a^{\mathrm{res}}_l$ 是可學的純量；$\mathrm{mat}:\mathbb{R}^{1\times n^2}\to\mathbb{R}^{n\times n}$ 是 reshape；$\sigma$ 是 Sigmoid（p.16）。

### B.2 前作怎麼限制 mixing matrix
- 【論文】原始 HC 的 $\mathbf{H}^{\mathrm{res}}$ 沒有任何限制，會讓深層網路的訊號傳遞不穩（p.1 §1；p.16 §A.1）。
- 【論文】**mHC**（Xie et al., 2026，DeepSeek）把 $\mathbf{H}^{\mathrm{res}}$ 限制在 **Birkhoff polytope** $\mathscr{B}_n$，也就是所有 doubly stochastic matrix 的集合（p.1；p.16 §A.1）。doubly stochastic 的定義是式 (15)（p.16）：
  $$u_{ij}\ge 0\ \forall i,j\in\{1,\dots,n\},\quad \sum_{i=1}^n u_{ij}=1\ \forall i,\quad \sum_{j=1}^n u_{ij}=1\ \forall j. \tag{15}$$
  - 【論文】為什麼要這樣限制：doubly stochastic matrix 的 spectral norm ≤ 1，可以防止訊號被放大，也保留 identity mapping（p.16 §A.1）。
  - 【論文】mHC 用迭代的 Sinkhorn-Knopp 演算法投影到 $\mathscr{B}_n$，式 (16)（p.16）：
    $$\mathbf{H}^{\mathrm{res}}_{(0)}=\exp(\mathbf{S}),\quad \mathbf{H}^{\mathrm{res}}_{(t+1)}=\mathrm{Diag}\left(\mathbf{H}^{\mathrm{res}}_{(t)}\mathbf{1}_n\right)^{-1}\mathbf{H}^{\mathrm{res}}_{(t)}\mathrm{Diag}\left(\mathbf{1}_n^\top\mathbf{H}^{\mathrm{res}}_{(t)}\right)^{-1} \tag{16}$$
    $\mathbf{S}\in\mathbb{R}^{n\times n}$ 是學出來的 logit 矩陣。
  - 【論文】Sinkhorn-Knopp 的問題：它不保證「完全」doubly stochastic，通常要 $t\ge 10$ 或 20 次迭代才會收斂；迭代不夠時 column sum 會偏離 1（p.16 §A.2）。
- 【論文】**mHC-lite**（Yang and Gao, 2026）改成直接學 $n!$ 個 permutation matrix 的 convex combination，式 (2)（p.3）＝式 (18)（p.16）：
  $$\mathbf{H}^{\mathrm{res}}_l=\sum_{m=1}^{n!}\alpha_{l,m}\mathbf{P}_m,\qquad \boldsymbol{\alpha}_l=\mathrm{softmax}\left(a^{\mathrm{res}}_l\mathbf{x}'_l\mathbf{W}^{\mathrm{res}}_l+\mathbf{b}^{\mathrm{res}}_l\right), \tag{2}$$
  $\mathbf{x}'_l$ 是 normalize 過、攤平的 feature stream；$a^{\mathrm{res}}_l, \mathbf{W}^{\mathrm{res}}_l, \mathbf{b}^{\mathrm{res}}_l$ 可學（p.3）。根據 Birkhoff–von Neumann 定理，這樣做**完全**落在 $\mathscr{B}_n=\mathrm{conv}\{\mathbf{P}_m\}_{m=1}^{n!}$ 裡（p.3）。
  - 【論文】Theorem A.1（Birkhoff–von Neumann，p.16）：任何 doubly stochastic matrix $\mathbf{U}\in\mathscr{B}_n$ 都能寫成 permutation matrix 的 convex combination：$\mathbf{U}=\sum_{m=1}^{n!}\alpha_m\mathbf{P}_m$（式 (19)），其中 $\boldsymbol{\alpha}\in[0,1]^{n!}$ 是機率 simplex 向量。
- 【論文】Figure 1(b)（p.2）的標籤寫「Under-mixing (mHC-lite, no contraction)」。

### B.3 這篇說前作的毛病
**論文的核心主張：混合有一個 trade-off，混太少不行，混太多也不行**（Abstract p.1；§1 p.2–3）。

**Under-mixing（混合不足）**
- 【論文】定義（Abstract p.1）：residual matrix 停在 Birkhoff polytope 的**頂點**附近時，hyper-connection 會退化成一組幾乎各自獨立的 stream。
- 【論文】前人已經觀察到 mHC-lite 大部分 layer 的 $\mathbf{H}^{\mathrm{res}}_l$ 停在 identity 附近，off-diagonal 的質量很小（§2.1 p.3，引用 Alimaskina et al., 2026；Liu et al., 2026）。其他文獻也叫它 "stream collapse" 或 "identity degradation"（§B p.18）。
- 【論文】**這篇的新觀察**：under-mixing 不只發生在 identity 附近，初始化時偏好哪個 permutation matrix，就會卡在那個頂點附近（§2.1 p.4；Figure 2 p.4）。
  - 【論文】mHC-lite 的初始化：輸入 $\mathbf{x}_0$ 先複製成 n 條 stream；residual bias $\mathbf{b}^{\mathrm{res}}_l$ 的「diagonal entries」設 0，其餘設 −8，透過式 (2) 的 softmax 讓 $\mathbf{H}^{\mathrm{res}}_l$ 接近 identity（p.4）。
  - 【code】實際上 bias 是「每個 permutation 一個值」：`init_alpha1 = torch.ones(len(perms) * num_fracs) * -8`，指定的初始 permutation 設 0（`hyper_conn/cmhc_lite.py:398-399`）。論文寫的「diagonal entries」是比較寬鬆的說法。
  - 【推論】n=4 時，初始 α 對 identity 的權重 ≈ 1/(1+23e⁻⁸) ≈ 0.992。
  - 【論文】訓練動態的解釋：初始化偏好的那條 $\mathbf{x}_{l,m}$ 拿到比較大的係數更新，$\alpha_{l,m}$ 被推向 1、其他係數被壓下去，最後一個 $\mathbf{P}_m$ 主導 $\mathbf{H}^{\mathrm{res}}_l$；$\mathbf{P}_m$ 只會調換 stream 的位置，所以 stream 之間不交換資訊（p.4）。
- **論文用來量 under-mixing 的指標**
  - 【論文】α 的分布（Figure 2 右 p.4；Figure 5 p.7）：初始 permutation 的係數一直接近 1，其他接近 0（"near-Dirac"）。
  - 【論文】α 的 normalized entropy，式 (56)（p.26 §E.4），值越大分布越平滑：
    $$H(\boldsymbol{\alpha}_l)=\frac{-\sum_{m=1}^{n!}\alpha_{l,m}\log\alpha_{l,m}}{\log n!} \in [0,1] \tag{56}$$
  - 【論文】層平均 $\frac{1}{L}\sum_{l=0}^{L-1}\mathbf{H}^{\mathrm{res}}_l$ 的熱圖（Figure 2 左 p.4；Figure 1(c) p.2）。

**Over-mixing（混合過度）**
- 【論文】定義（Abstract p.1）：residual matrix 集中在 polytope 的**均勻重心**（uniform barycenter）附近時，stream 之間會變得難以分辨。
- 【論文】論文自稱這個問題「to our knowledge, remains largely unexplored」（p.2 §1）。
- 【論文】在收斂到重心的狀態下，**所有輸出 stream 對每條輸入 stream 給一樣的權重，而不是學到動態的 stream 互動**（§3.1 p.5）。
- **論文用來量 over-mixing 的指標**
  - 【論文】**Dobrushin's ergodicity coefficient**，式 (8)（p.5 §3.1），值域 $[0,1]$：
    $$\tau(\mathbf{H}^{\mathrm{res}'}_l):=1-\min_{i<j}\sum_{k=1}^{n}\min(h^{\mathrm{res}'}_{l,ik},h^{\mathrm{res}'}_{l,jk}). \tag{8}$$
    τ 越小，不同 row 共享的質量越多；τ → 0 表示各 row 幾乎一樣，也就是 over-mixing 更強（p.5）。
  - 【論文】**Stream difference** $\|\tilde{\mathbf{x}}\|_F$，用式 (10) 的「平均＋差異」分解（p.6 §3.2）：
    $$\mathbf{x}=\underbrace{\frac{1}{n}\mathbf{1}_n\mathbf{1}_n^\top\mathbf{x}}_{\text{stream mean}}+\underbrace{(\mathbf{I}_n-\frac{1}{n}\mathbf{1}_n\mathbf{1}_n^\top)\mathbf{x}}_{\text{stream difference }\tilde{\mathbf{x}}}=\mathbf{J}_n\mathbf{x}+\mathbf{\Pi}_n\mathbf{x}, \tag{10}$$
    其中 $\mathbf{\Pi}_n=\mathbf{I}_n-\mathbf{J}_n$；$\tilde{\mathbf{x}}$ 每個 column 的和都是 0（p.6）。實測結果在 Figure 4（p.7）。
  - 【論文】stream 之間的 cosine similarity 分布（Figure 1(c) p.2；Figure 9 p.25）：收縮越強，平均相似度越接近 1（p.3）。

---

## C. 方法

### C.1 核心公式

**收縮映射（式 (3)，p.4 §2.2）**——把每個 permutation matrix 換成平滑過的版本：
$$\mathbf{P}'_m=\mathscr{c}(\mathbf{P}_m;\lambda)=\lambda\mathbf{P}_m+\frac{1-\lambda}{n-1}(\mathbf{1}_n\mathbf{1}_n^\top-\mathbf{P}_m). \tag{3}$$
- $\mathscr{c}(\cdot;\lambda):\mathbb{R}^{n\times n}\to\mathbb{R}^{n\times n}$：幾何收縮（p.4）
- $\lambda\in(1/n,1)$：控制收縮強度。$\lambda\to1$ 退回 mHC-lite；$\lambda\to1/n$ 變成完全均勻混合（p.4）
- $\mathbf{1}_n\mathbf{1}_n^\top$：全部是 1 的 n×n 矩陣；$\mathbf{1}_n\mathbf{1}_n^\top-\mathbf{P}_m$ 就是 $\mathbf{P}_m$ 的「0 的位置」
- 白話：原本是 1 的格子變成 λ，原本是 0 的格子變成 $(1-\lambda)/(n-1)$
- 平滑後的 permutation matrix **可以事先算好**，直接取代原本的基底，**不加可學參數，也不改變大小**（p.4）

**收縮後的 residual matrix（式 (4)，p.4）**：令 $\mathbf{J}_n=\mathbf{1}_n\mathbf{1}_n^\top/n$，$\lambda'=(n\lambda-1)/(n-1)$，用式 (2) 的係數：
$$\mathbf{H}^{\mathrm{res}'}_l=\sum_{m=1}^{n!}\alpha_{l,m}\mathbf{P}'_m=\mathscr{c}(\mathbf{H}^{\mathrm{res}}_l;\lambda)=\lambda'\mathbf{H}^{\mathrm{res}}_l+(1-\lambda')\mathbf{J}_n. \tag{4}$$
- $\mathbf{J}_n$：uniform barycenter，每格都是 1/n
- $\lambda'$：normalized contraction coefficient（p.7 Theorem 3.2 的用語）；$1/n<\lambda<1$ 時 $0<\lambda'<1$（p.5；式 (21) p.17）
- 收縮後的 polytope：$\mathscr{B}_n(\lambda)=\mathrm{conv}\{\mathbf{P}'_m\}_{m=1}^{n!}$（p.4）

**收縮映射的性質（式 (6)，p.5）**：對任何 $\mathbf{H},\mathbf{G}\in\mathscr{B}_n$，
$$\|\mathscr{c}(\mathbf{H};\lambda)-\mathscr{c}(\mathbf{G};\lambda)\|_F=\lambda'\|\mathbf{H}-\mathbf{G}\|_F. \tag{6}$$
在 Frobenius norm 下是 contraction mapping，contraction factor 是 $\lambda'$；因為 $\mathscr{c}(\mathbf{J}_n;\lambda)=\mathbf{J}_n$，它把每個矩陣到重心的距離乘上 $\lambda'$，把原本的 polytope 映到它 relative interior 裡比較小的區域（p.5）。

**只收縮淺層（式 (13)，p.8 §3.3）**——實際採用的策略：
$$\mathbf{P}'_{l,m}=\begin{cases}\lambda\mathbf{P}_m+\frac{1-\lambda}{n-1}(\mathbf{1}_n\mathbf{1}_n^\top-\mathbf{P}_m), & l\le K-1,\\ \mathbf{P}_m, & l>K-1.\end{cases} \tag{13}$$
前 K 層共用同一個 λ（p.8）。

**Fused kernel 裡的等價寫法（式 (58)，p.28 §F.2）**：$\mathbf{P}'_{l,m}=\lambda'_l\mathbf{P}_m+(1-\lambda'_l)\mathbf{J}_n,\ m=1,\dots,R$，論文說這跟式 (3)「algebraically identical」；depth-aware 策略下，前 K 層以外 $\lambda_l=1$（所以 $\lambda'_l=1$）（p.28）。
- 【推論】驗算：$\lambda'\mathbf{P}+\frac{1-\lambda'}{n}\mathbf{1}\mathbf{1}^\top$ 中，P 的係數是 $\lambda-\frac{1-\lambda}{n-1}=\frac{n\lambda-1}{n-1}=\lambda'$ ✓；$\mathbf{1}\mathbf{1}^\top$ 的係數是 $\frac{1-\lambda}{n-1}=\frac{1-\lambda'}{n}$ ✓。

**符號總表**
| 符號 | 意義 | 定位 |
|---|---|---|
| $n$ | residual stream 數（實驗主設定是 4） | p.3；p.9 |
| $d$ | 每條 stream 的 hidden 維度（附錄 F 用 $D$） | p.3；p.27 |
| $L$ | hyper-connection layer 數 | p.6 |
| $\mathbf{P}_m$ | 第 m 個 permutation matrix，$m=1..n!$ | p.3 |
| $\alpha_{l,m}$ | 第 l 層對 $\mathbf{P}_m$ 的 mixing coefficient（softmax 輸出） | 式 (2) p.3 |
| $\mathscr{B}_n$ | Birkhoff polytope | p.3 |
| $\mathscr{B}_n(\lambda)$ | 收縮後的 polytope | p.4 |
| $\lambda,\ \lambda'$ | contraction coefficient、normalized contraction coefficient | 式 (3)(4) p.4 |
| $K$ | 收縮前 K 層；$K=-m$ 表示收縮最後 m 層 | 式 (13) p.8；§4.2 p.11 |
| $\mathbf{J}_n$ | $\mathbf{1}_n\mathbf{1}_n^\top/n$，uniform barycenter | p.4 |
| $\mathbf{\Pi}_n$ | $\mathbf{I}_n-\mathbf{J}_n$ | p.6 |
| $\tilde{\mathbf{x}}$ | stream difference | 式 (10) p.6 |
| $\mathbf{A}_l$ | Transformer 分支的局部線性近似 | 式 (7) p.5 |
| $\tilde{\mathbf{A}}_l$ | $\mathbf{\Pi}_n\mathbf{A}_l$ | p.7 |
| $\ell_l$ | $\tilde{\mathbf{A}}_l$ 的 Lipschitz constant，$\sup_{\mathbf{Z}\ne\mathbf{0}}\|\tilde{\mathbf{A}}_l\mathbf{Z}\|_F/\|\mathbf{Z}\|_F$ | p.7 |
| $\tau(\cdot)$ | Dobrushin's ergodicity coefficient | 式 (8) p.5 |

**局部線性近似（式 (7)，p.5 §3）**：$\mathbf{H}^{\mathrm{post}\top}f(\mathbf{H}^{\mathrm{pre}}\mathbf{x};\boldsymbol{\Theta})\to\mathbf{H}^{\mathrm{post}\top}\boldsymbol{\Theta}\mathbf{H}^{\mathrm{pre}}\mathbf{x}=\mathbf{A}\mathbf{x}$，所以
$$\mathbf{x}_{l+1}\approx(\mathbf{H}^{\mathrm{res}'}_l+\mathbf{A}_l)\mathbf{x}_l. \tag{7}$$
另外假設 $\mathbf{\Pi}_n\mathbf{A}_l\mathbf{J}_n\approx\mathbf{0}$（$l\ge1$），也就是不考慮非線性 Transformer 分支帶來的差異（p.6）。footnote 1（p.6）：這個近似**只影響 Theorem 3.2、3.3**，Theorem 3.1 不依賴它。

### C.2 λ 怎麼參數化、固定還是可學、初始值
- 【論文】λ 是**固定的超參數，不是學出來的**：平滑後的基底事先算好，「without adding learnable parameters」（p.4）；Ascend kernel 收到的是收縮好的基底，「neither $\mathbf{P}'_l$ nor $\lambda_l$ receives a gradient」（p.30 §F.3）。
- 【論文】實驗用的值：
  - nanoGPT 主設定 λ=0.97、K=2（Table 1 p.9）；消融做了 λ∈{0.70, 0.85, 0.97}、K∈{2, 5, 10, all}（Table 1 p.9）、K∈{−1, −2, −10}（Table 2 p.10）
  - 6B-MoE：λ=0.97、K=4；300B-MoE：λ=0.96、K=6（§4.3 p.11；§D.1 p.23）
  - n=6 時用 λ=0.95，讓 $\mathbf{P}'_m$ 的非對角元素維持 0.01，跟 n=4、λ=0.97 一樣（§E.5 p.26）
- 【推論】n=4、λ=0.97 → λ'=0.96，非對角（P 為 0 的格子）= 0.03/3 = **0.01**；n=6、λ=0.95 → (0.05)/5 = 0.01，跟 §E.5 的說法一致。
- 【論文】α 的初始化沿用 mHC-lite（p.4；§D p.22：「parameter initializations and nanoGPT-related hyperparameters of cmHC strictly follow the configurations in mHC-lite」）。
- 【code】`dynamic_alpha_fn`（對應 $\mathbf{W}^{\mathrm{res}}$）初始化為 0（`cmhc_lite.py:407-412`）；`residual_scale`（對應 $a^{\mathrm{res}}$）初始化 1e-2（`:416`）；α = softmax(`residual_scale * dynamic_residual + static_residual`)（`:650-651`），再跟（收縮過的）permutation 基底做 einsum 得到 $\mathbf{H}^{\mathrm{res}'}$（`:652`）。

### C.3 多幾個參數、多多少計算
- 【論文】**不加新參數**（貢獻第二點 p.3：「without introducing additional parameters」；Abstract p.1：「no new parameterization」；§B p.18：「introduces NO additional parameters」）。
- 【論文】「the geometric contraction introduces no additional asymptotic computation」（§4.4 p.11）。
- 【論文】Ascend 實作中，n=4 時投影輸出維度 $Q=R+2n=32$，$R=n!=24$，$D_{\mathrm{flat}}=nD$（§F.2 p.28）；投影權重 $\Phi$ 的形狀是 $[Q, nD]$（Table 8 p.29）；residual 投影是 FP32 $[T,24]\times[24,16]$（p.30）。
- 【推論】cmHC 跟 mHC-lite 的參數量與計算量相同，差別只在那 n! 個基底矩陣的數值（事先算好、快取）。代價是 mHC-lite 本來就有的：基底數 n! 隨 n 呈階乘成長（n=6 就是 720）。

### C.4 定理（陳述＋一句話證明直覺）

| 定理 | 陳述（照論文） | 證明直覺 | 定位 |
|---|---|---|---|
| **Theorem 2.1**（Preservation of double stochasticity） | 對 $\lambda\in(1/n,1)$，$\mathscr{B}_n(\lambda)\subseteq\mathscr{B}_n$。每個收縮後的 residual matrix 都是 doubly stochastic，spectral norm 最多是 1 | 式 (3) 對 α 是線性的，可以整理成 $\lambda\mathbf{H}+\frac{1-\lambda}{n-1}(\mathbf{1}\mathbf{1}^\top-\mathbf{H})$；row sum、column sum 代進去都等於 1；再用 $\|\mathbf{H}\|_2\le\sqrt{\|\mathbf{H}\|_1\|\mathbf{H}\|_\infty}=1$ | p.4；證明 §C.1 p.19 式 (26)–(30) |
| **Theorem 2.2**（Lower bound of stream mixing） | 對 $\lambda\in(1/n,1)$，收縮後 residual matrix 的每個元素滿足 $h^{\mathrm{res}'}_{l,ij}\ge\min\left(\lambda,\frac{1-\lambda}{n-1}\right)>0$（式 (5)） | 每個元素都是「λ」和「$\frac{1-\lambda}{n-1}$」的 convex combination（權重是 α），所以不會小於兩者中比較小的那個 | p.4；證明 §C.2 p.19–20 式 (31)–(34) |
| **Theorem 3.1**（Convergence of cumulative stream mixing） | 設 $\lambda_l\in(1/n,1]$（$\lambda_l=1$ 表示該層不收縮），$\lambda'_l=(n\lambda_l-1)/(n-1)$，則 $\tau\left(\prod_{l=0}^{L-1}\mathbf{H}^{\mathrm{res}'}_{L-1-l}\right)\le\prod_{l=0}^{L-1}\lambda'_l$（式 (9)） | 每層的元素下界 $(1-\lambda_l)/(n-1)$ 讓單層 $\tau\le\lambda'_l$（式 (37)）；Dobrushin 係數有 sub-multiplicative 性質 $\tau(\mathbf{AB})\le\tau(\mathbf{A})\tau(\mathbf{B})$，連乘就得到結果（式 (38)） | p.6；證明 §C.3 p.20 式 (35)–(38) |
| **Corollary 3.1**（Cumulative mixing at intermediate layers） | 對任何 $k\in\{1,\dots,L\}$，$\tau\left(\prod_{l=0}^{k-1}\mathbf{H}^{\mathrm{res}'}_{k-1-l}\right)\le\prod_{l=0}^{k-1}\lambda'_l$（式 (14)） | Theorem 3.1 套用到前 k 層。第 k 層的上界只跟前 k 層的 $\lambda'_l$ 有關，所以淺層收縮的效果會傳到後面所有層 | p.8 |
| **Theorem 3.2**（Norm upper bound of stream difference） | 對 $L\ge2$ 層、$2\le k\le L$：$\|\tilde{\mathbf{x}}_k\|_F\le\left(\prod_{l=1}^{k-1}(\lambda'_l+\ell_l)\right)\|\tilde{\mathbf{x}}_1\|_F$（式 (11)） | doubly stochastic 矩陣跟 $\mathbf{\Pi}_n$ 可交換，且 $\mathbf{\Pi}_n\mathbf{J}_n=0$，所以 stream difference 每一層只會被 $\lambda'_l\mathbf{H}^{\mathrm{res}}_l+\tilde{\mathbf{A}}_l$ 作用；用三角不等式和 $\|\mathbf{H}^{\mathrm{res}}\|_2\le1$，每層最多放大 $\lambda'_l+\ell_l$ 倍（依賴線性近似） | p.7；證明 §C.4 p.20–21 式 (39)–(45) |
| **Theorem 3.3**（Gradient difference of different permutations） | 對兩個不同的 permutation $\mathbf{P}_i,\mathbf{P}_j$：$\lvert(\nabla_{\alpha_{l,i}}-\nabla_{\alpha_{l,j}})\mathcal{L}\rvert\le2\lambda'_l\|\nabla_{\tilde{\mathbf{x}}_{l+1}}\mathcal{L}\|_F\|\tilde{\mathbf{x}}_l\|_F$（式 (12)） | $\nabla_{\alpha_{l,m}}\mathcal{L}=\lambda'_l\langle\nabla_{\tilde{\mathbf{x}}_{l+1}}\mathcal{L},\mathbf{P}_m\tilde{\mathbf{x}}_l\rangle_F$（式 (50)）；兩者相減後用 Cauchy–Schwarz，加上 $\|\mathbf{P}_i-\mathbf{P}_j\|_2\le2$。收縮讓不同 permutation 拿到差不多的梯度，所以 α 分布變平滑 | p.7；證明 §C.5 p.21–22 式 (46)–(55) |
| Theorem A.2（Banach fixed-point） | 非空完備度量空間上的 contraction 有唯一不動點，反覆套用會收斂到它 | 用在 $(\mathscr{B}_n(\lambda),\|\cdot\|_F)$ 上，不動點是 $\mathbf{J}_n$ | p.17 §A.3；p.5 §3.1 |

**附錄 A.3 的收斂式（p.17）**
- 不動點：$\mathbf{H}_*=\lambda'\mathbf{H}_*+(1-\lambda')\mathbf{J}_n\Rightarrow\mathbf{H}_*=\mathbf{J}_n$（式 (23)）
- 反覆收縮：$\mathbf{H}^{(t)}=\mathbf{J}_n+(\lambda')^t(\mathbf{H}^{(0)}-\mathbf{J}_n)$，$\|\mathbf{H}^{(t)}-\mathbf{J}_n\|_F=(\lambda')^t\|\mathbf{H}^{(0)}-\mathbf{J}_n\|_F$（式 (25)）：以幾何速度收斂到 $\mathbf{J}_n$，λ 越小收斂越快（p.17）

**論文自己的命名**
- 【論文】"butterfly effect"：數值上很小的收縮，不只會加速累積 residual matrix 的收斂，也會影響 α 的推論與梯度傳遞，因此提高 over-mixing 的風險（§3.2 p.6）。
- 【論文】式 (51)（p.21）把 α 的梯度拆成「$\lambda'_{>l}$ part: backward constraint」和「$\lambda'_{<l}$ part: forward constraint」：α 的更新受三個因素影響：當前層的收縮、反向傳播帶來的深層收縮、前向傳遞帶來的淺層收縮（p.22）。

### C.5 為什麼收縮淺層（論文的論證）
- 【論文】淺層的收縮效果會累積並影響後面所有層（p.8 §3.3，引用 Corollary 3.1）。
- 【論文】淺層傾向編碼一般性特徵、深層比較專門化（引用 Yosinski et al., 2014），所以深層的混合要比較謹慎；這也跟近期「early mixers 比較重要」的研究一致（引用 Zhao et al., 2026）（p.8）。
- 【論文】footnote 2（p.8）：這種比較持久的效果也可能增加 over-mixing 風險，所以 λ 和 K 要仔細選。

### C.6 Code 對照【code】
- `hyper_conn/cmhc_lite.py:91-109` `get_all_permutations(n, gamma=...)`：用 `itertools.permutations` 產生 n! 個 permutation matrix（`:100-104`）；`gamma < 1` 時執行
  ```python
  perm_mats = gamma * perm_mats + (1. - gamma) / n      # :107
  ```
  也就是 $\mathbf{P}'=\gamma\mathbf{P}+(1-\gamma)\mathbf{J}_n$。這是式 (4)/(58) 的 **λ′ 形式**，不是式 (3) 的 λ 形式。
- `:123-140` `get_cached_permutations`：用 `(n, device, dtype, gamma)` 當 key 快取，對應論文「precomputed」。
- `:321` `assert 0. <= cmhc_gamma <= 1.`；`config/with_cmhc_lite.py:4-6` 的註解：「Use `0.0 <= cmhc_gamma < 1.0` to enable the shrinkage. `cmhc_gamma = 1.0` keeps the original mHC-lite permutation basis.」
- `:500-529` `get_effective_gamma`：預設 scope `"all"` 時，K>0 就對**前 K 個** H_res module 用 gamma、其他用 1（`:526-527`）；K<0 就用在最後 |K| 個（`:529`）。跟式 (13) 和 §4.2 的 K=−m 一致。H_res module 的計數方式是 attention 和 MLP 各算一個（`config/with_cmhc_lite.py:8-11`），跟論文「每個 block 兩個 hyper-connection layer」一致。
- 注意：`:531-546` 的舊版 `"layer"` scope 在 K>0 時是收縮**最後** K 個 transformer block（`active_start = num_model_layers - K`，`:541`），config 註解稱為「legacy last-`k` transformer-block semantics」（`config/with_cmhc_lite.py:17`）。預設不是這個模式。
- README 的執行指令：`--cmhc_gamma=0.97 --cmhc_gamma_num_layers=2`，並寫明「`cmhc_gamma` is $\lambda$」（`README.md:18, 25`）。
- **⚠ 不一致（待人工核對）**：README 說 `cmhc_gamma` 就是論文的 λ，但程式碼把 `cmhc_gamma` 當 λ′ 用（`cmhc_lite.py:107`），train/model 腳本裡也沒找到 λ→λ′ 的換算（`model_cmhc.py:170`、`train_cmhc.py:60,151,288` 都是直接傳遞）。
  - 【推論】如果實驗是用這版 code、`cmhc_gamma=0.97` 跑的，實際上 λ′=0.97，換回式 (3) 是 λ=0.9775，非對角元素是 0.0075，不是論文 §E.5 說的 0.01。這不一定影響結論（收縮一樣溫和），但影片如果要說「非對角 = 0.01」，要標明這是式 (3) 的定義值。
  - 論文內部（式 (3) ↔ 式 (4)/(58)）是自洽的。
- Ascend 運算子在 `ascend-cmhc-core/`（README `:60-67`）：forward `MhcPreCmhc`、backward `MhcPreCmhcBackward`。kernel 原始碼沒有逐行讀（論文說 kernel 收到的是框架算好的收縮基底，p.28）。

---

## D. 幾何直覺素材

### D.1 論文自己的描述
- 【論文】Birkhoff polytope $\mathscr{B}_n$ = doubly stochastic matrix 的集合 = $\mathrm{conv}\{\mathbf{P}_m\}_{m=1}^{n!}$（p.1、p.3）。
- 【論文】**頂點** = permutation matrix。under-mixing 時 residual matrix 停在頂點附近（Abstract p.1；Figure 1(b) 標註「close to vertex」p.2）。
- 【論文】**中心** = uniform barycenter $\mathbf{J}_n$（每格 1/n）。over-mixing 時 residual matrix 集中在這裡（Abstract p.1；p.4；Figure 1(b) 右圖畫出 n=3 的 $\mathbf{J}_3$，每格 1/3，標註「uniform mixing」p.2）。
- 【論文】**收縮後的集合** $\mathscr{B}_n(\lambda)=\mathrm{conv}\{\mathbf{P}'_m\}$：是 $\mathscr{B}_n$ 的子集（Theorem 2.1 p.4）；位於原 polytope relative interior 裡比較小的區域；每個點到重心的距離乘上 λ′（p.5）；原本的 permutation 頂點**到不了了**，就算 α 全部集中在一個分量，$\mathbf{H}^{\mathrm{res}'}_l$ 也只會變成平滑過的 $\mathbf{P}'_m$，不會是頂點 $\mathbf{P}_m$（p.5）。
- 【論文】Figure 1(b)（p.2）：**n=3 Birkhoff polytope 的二維投影**，畫成六邊形，六個角是 6 個 3×3 permutation matrix；同時畫出訓練中層平均 residual matrix 的取樣軌跡（終點是星號）。三個面板依序是：
  1. Under-mixing（mHC-lite，不收縮）：軌跡停在頂點附近
  2. Mixing trade-off（cmHC）：內縮的六邊形，標註「interior exploration」
  3. Over-mixing（強收縮）：縮到中心的小六邊形，標註「uniform mixing」
  - 中間面板的頂點標籤是 $\begin{bmatrix}\lambda&1-\lambda&1-\lambda\\1-\lambda&\lambda&1-\lambda\\1-\lambda&1-\lambda&\lambda\end{bmatrix}$，箭頭標「1−λ」。**待人工核對**：照式 (3)，n=3 的非對角應該是 $(1-\lambda)/2$；圖上寫 1−λ 的話 row sum 是 2−λ≠1。看起來是示意標籤，重畫時建議改成式 (3) 的正確值並註明。
- 【論文】Figure 1(c)（p.2）：n=4，層平均 residual matrix 與 stream 間 cosine similarity 分布。λ=1、0.97、0.7 時，cosine similarity 分布上標的值分別是 0.5451、0.6401、0.8305（圖中紅字，待人工核對是中位數還是平均）；論文說收縮越強，平均相似度越接近 1（p.3）。caption 沒寫是哪個模型。
- 【論文】Figure 3（p.6）：累積 residual matrix 與 τ（n=4）

  | | λ=1 | λ=0.97 | λ=0.7 |
  |---|---|---|---|
  | L=24 | τ=0.6539 | τ=0.1656 | τ=0.0231 |
  | L=48 | τ=0.6372 | τ=0.1173 | τ=0.0462 |

  論文文字：λ 從 1 降到 0.97，τ 大約降 0.5；λ=0.7 時 τ 接近 0，累積矩陣幾乎就是均勻重心；L 越大 τ 越小（p.6）。caption 說矩陣因為推論時的低精度轉換，稍微偏離完全 doubly stochastic（p.6）。

### D.2 論文未述、需自行推導（全部是【推論】，影片使用前要自己驗）
- $\mathscr{B}_n$ 的維度是 $(n-1)^2$（標準結果，論文沒寫）。
  - n=2：$\mathscr{B}_2=\left\{\begin{bmatrix}t&1-t\\1-t&t\end{bmatrix}:t\in[0,1]\right\}$，是一條**線段**，兩端是 I 和 swap，中點是 $\mathbf{J}_2$。收縮後（式 (3)，n=2 時 λ′=2λ−1）變成 $t\in[1-\lambda,\lambda]$ 的較短線段，中點不變。這是影片最容易畫的版本。
  - n=3：$\mathscr{B}_3$ 是 **4 維** polytope，有 6 個頂點；Figure 1(b) 的六邊形是二維投影，不是真實形狀。
  - n=4：9 維，24 個頂點。
- 由式 (4)：$\mathscr{B}_n(\lambda)=\mathbf{J}_n+\lambda'(\mathscr{B}_n-\mathbf{J}_n)$，是以 $\mathbf{J}_n$ 為中心、縮放比例 λ′ 的**相似縮小版**（homothety）。形狀跟原 polytope 一樣，只是變小。論文說「scales each matrix's distance to the barycenter by λ′」（p.5），沒有明說「同形狀」。
- 數字感（n=4）：λ=0.97 → λ′=0.96；λ=0.85 → 0.80；λ=0.70 → 0.60；λ=0.96 → 0.9467。
- Theorem 3.1 上界的數字：λ=0.97 全部 24 層收縮 → 0.96²⁴≈0.375；48 層 → 0.96⁴⁸≈0.141。Figure 3 的 λ=0.97 實測（0.1656、0.1173）都在上界以下 ✓。只收縮 K=2 層 → 上界 0.96²≈0.922。
- Figure 3 λ=0.7 的 τ 值（0.0231、0.0462）**高於**理論上界（0.6²⁴≈4.7×10⁻⁶）。原因：圖中矩陣各列幾乎相同，但 row sum 不是 1（L=24：0.2443+3×0.2442=0.9769；L=48：≈0.954），用式 (8) 算出來 τ ≈ 1 − row sum。所以這兩個 τ 主要反映低精度誤差，不是真實的混合程度。這也解釋了為什麼 L=48（0.0462）反而比 L=24（0.0231）大，跟「L 越大 τ 越小」相反。

---

## E. 實驗結果

### E.1 共同設定（nanoGPT / GPT-2）
- 【論文】資料：OpenWebText（GPT-2 BPE，約 9.04B 訓練 token、約 4.43M 驗證 token）；FineWeb-Edu「sample-10BT」（約 9.90B 訓練 token、約 49.10M 驗證 token）（§D p.22）。
- 【論文】模型：nanoGPT-S/M/L，分別有 12/24/48 個 hyper-connection layer，約 45M、0.12B、0.36B 參數；從頭訓練 10k iterations；除非另外說明，所有方法都用 n=4；結果是 3 次的平均（§4.1 p.9）。
- 【論文】硬體：8× 80GB NVIDIA H100（§D p.22）。
- 【論文】超參數與初始化完全照 mHC-lite 的設定（§D p.22）。
- 【論文】Table 1 用預設 seed 1337；Appendix E.1 另外用 seed 1338 重跑 S/M（§E.1 p.24）。
- 【code】`config/small_model.py`：n_layer=6、n_head=8、n_embd=512、lr 1e-3；medium：12/12/768、lr 6e-4；large：24/16/1024、lr 3e-4；三者都是 max_iters=10000、warmup 200、weight_decay 0.1、β=(0.9, 0.95)、grad_clip 1.0。`config/train_owt.py`：batch_size 16、gradient_accumulation_steps 8、block_size 1024、bfloat16。`train_cmhc.py:73` seed=1337。
- 【推論】依 `train_cmhc.py:195-196,218`，每 iteration 的 token 數 = 8×16×1024 = 131,072，10k iterations ≈ **1.31B token**。論文沒寫這個數字。
- 【論文】Baselines（p.9）：(1) Residual：n=1 單 stream，以及 n=4 多條獨立 stream、不混合；(2) HC（Zhu et al., 2025），沒有 Birkhoff 限制；(3) mHC（Xie et al., 2026），Sinkhorn-Knopp；(4) mHC-lite（Yang and Gao, 2026）；(5) KromHC（Zhou et al., 2026），把 doubly stochastic matrix 拆成小矩陣的 Kronecker product。
- **Baseline 是自己跑的**：Table 1 所有 baseline 都有 3 次的 mean ± std，表示是作者自己在同一套設定下重跑的（p.9）。【code】README 給的 baseline 實作來源：HC → `lucidrains/hyper-connections`、mHC → `tokenbender/mHC-manifold-constrained-hyper-connections`、mHC-lite → `FFTYYY/mhc-lite`、KromHC → `wz1119/KromHC`（`README.md:36-54`）。
  - 【推論】mHC 用的是 tokenbender 的實作，看起來是社群版，不是 DeepSeek 官方實作（待人工核對）。
  - 【code】README 的 KromHC 指令引用 `config/with_kromhc.py`（`README.md:57`），但 repo 樹裡**沒有這個檔**（只有 `with_cmhc_lite.py`、`with_hc.py`、`with_mhc.py`、`with_mhc_lite.py`）。
- **誤差條／多 seed**：Table 1、2、6 都有 3 次的 mean ± std；Figure 11 有誤差條（p.27）；Figure 6/7/8 的訓練曲線沒有誤差帶。

### E.2 Table 1（p.9）：nanoGPT 主要結果（mean ± std，3 次）
**OpenWebText，驗證 loss（Val. Loss）**
| Method | S（12 層） | M（24 層） | L（48 層） | Avg. Loss Rank |
|---|---|---|---|---|
| Residual, n=1 | 3.5636±0.0007 | 3.3363±0.0007 | 3.2442±0.0001 | 11.8 |
| Residual, n=4 | 3.4742±0.0036 | 3.2587±0.0028 | 3.1909±0.0011 | 6.0 |
| HC | 3.4796±0.0072 | 3.2681±0.0006 | 3.2356±0.0011 | 9.7 |
| mHC | 3.4775±0.0064 | 3.2558±0.0013 | 3.1920±0.0020 | 6.0 |
| mHC-lite | 3.4759±0.0021 | 3.2564±0.0034 | 3.1949±0.0033 | 6.7 |
| KromHC | 3.4766±0.0029 | 3.2602±0.0041 | 3.1934±0.0024 | 8.0 |
| cmHC λ=0.70 all | 3.4756±0.0046 | 3.2618±0.0023 | 3.2169±0.0013 | 9.0 |
| cmHC λ=0.85 all | 3.4732±0.0026 | 3.2575±0.0029 | 3.2119±0.0014 | 6.7 |
| cmHC λ=0.97 all | 3.4713±0.0014 | 3.2542±0.0020 | 3.2026±0.0013 | 4.2 |
| cmHC λ=0.97 K=10 | 3.4718±0.0037 | 3.2584±0.0029 | **3.1893**±0.0011 | 4.2 |
| cmHC λ=0.97 K=5 | 3.4693±0.0035 | 3.2549±0.0017 | 3.1913±0.0005 | 3.2 |
| **cmHC λ=0.97 K=2** | **3.4686**±0.0027 | **3.2540**±0.0007 | 3.1904±0.0032 | **1.3** |

**FineWeb-Edu，驗證 loss**
| Method | S | M | L | Avg. Loss Rank |
|---|---|---|---|---|
| Residual, n=1 | 3.5319±0.0021 | 3.3206±0.0042 | 3.2270±0.0002 | 11.2 |
| Residual, n=4 | 3.4684±0.0017 | 3.2474±0.0008 | 3.1819±0.0023 | 5.3 |
| HC | 3.4724±0.0003 | 3.2898±0.0056 | 3.2363±0.0179 | 10.8 |
| mHC | 3.4667±0.0010 | 3.2471±0.0005 | 3.1838±0.0008 | 4.0 |
| mHC-lite | **3.4660**±0.0013 | 3.2477±0.0023 | 3.1846±0.0021 | 4.3 |
| KromHC | 3.4673±0.0016 | 3.2480±0.0018 | **3.1802**±0.0004 | 4.3 |
| cmHC λ=0.70 all | 3.4718±0.0020 | 3.2503±0.0021 | 3.2049±0.0011 | 9.3 |
| cmHC λ=0.85 all | 3.4691±0.0019 | 3.2454±0.0019 | 3.2043±0.0019 | 6.0 |
| cmHC λ=0.97 all | 3.4713±0.0024 | 3.2463±0.0009 | 3.1924±0.0013 | 6.3 |
| cmHC λ=0.97 K=10 | 3.4718±0.0004 | **3.2453**±0.0018 | 3.1864±0.0021 | 5.7 |
| cmHC λ=0.97 K=5 | 3.4677±0.0009 | 3.2474±0.0024 | 3.1832±0.0026 | 5.0 |
| **cmHC λ=0.97 K=2** | 3.4672±0.0006 | 3.2464±0.0020 | 3.1817±0.0014 | **2.8** |

- Table 1 也有 Train Loss 和 Grad. Norm 欄（p.9），上面只抄了驗證 loss；完整數字請回 p.9 看。
- 數字是從 p.9 頁面影像讀的，並和 `pdftotext -layout` 交叉比對。pdftotext 的 Avg. Loss Rank 欄位錯位，rank 以頁面影像為準。
- HC 在 FineWeb-Edu M 的 Grad. Norm 是 2.7226±2.2325（p.9），顯示不穩定。
- 【論文】文字重點（p.9–10）：
  - λ=0.97、K=2 在兩個資料集的 average loss rank 都最好（1.3、2.8）
  - OpenWebText 上，三個規模的 train/val loss 都贏過 mHC 和 mHC-lite；驗證 loss 比 mHC-lite 低 **0.0073、0.0024、0.0045**（S、M、L）（p.9）
  - FineWeb-Edu 上，nanoGPT-M 的 train/val loss 最低（K=10），nanoGPT-L 的 train loss 最低（K=2），nanoGPT-S 只是「remaining competitive」（p.9）
  - λ 消融（全部層收縮）：λ=0.97 一致勝過 λ=0.70；驗證 loss 的優勢隨深度從 12 層到 48 層增加，OpenWebText 從 0.0043 到 0.0143，FineWeb-Edu 從 0.0005 到 0.0125（p.10）
  - K 消融：只收縮少數層比全部收縮好，在深網路特別明顯；K 從 10 → 5 → 2，average loss rank 也跟著變好（p.10）
- 【推論】驗算 0.0073 = 3.4759 − 3.4686 ✓、0.0024 = 3.2564 − 3.2540 ✓、0.0045 = 3.1949 − 3.1904 ✓；0.0043 = 3.4756 − 3.4713 ✓、0.0143 = 3.2169 − 3.2026 ✓。

### E.3 Table 2（p.10）：淺層 vs 深層收縮（λ=0.97，OpenWebText，3 次）
| Method | S Val | M Val | L Val | Avg. Loss Rank |
|---|---|---|---|---|
| cmHC K=2（前 2 層） | **3.4686**±0.0027 | 3.2540±0.0007 | **3.1904**±0.0032 | 1.3 |
| cmHC K=−1（最後 1 層） | 3.4743±0.0027 | 3.2549±0.0020 | 3.1918±0.0026 | 3.0 |
| cmHC K=−2 | 3.4802±0.0022 | 3.2569±0.0046 | 3.1908±0.0018 | 3.2 |
| cmHC K=−10 | 3.5184±0.0492 | **3.2518**±0.0017 | 3.1906±0.0021 | 2.5 |
- 【論文】淺層收縮在 nanoGPT-S 和 nanoGPT-L 的 train/val loss 都比深層收縮低；唯一例外是 nanoGPT-M 的 K=−10，但同一設定讓 nanoGPT-S 的驗證 loss 大幅升到 3.5184；深層收縮在 **8/9** 個 case 的 gradient norm 比較高（§4.2 p.11）。

### E.4 Table 6（p.24）：seed 1338 重跑（S/M，3 次）
- 【論文】seed 1338 下，cmHC 在 nanoGPT-S/M + OpenWebText 和 nanoGPT-M + FineWeb-Edu 的平均 train/val loss 最低；跟最強 baseline 的差距分別是 0.0017/0.0013、0.0048/0.0046、0.0014/0.0014；其中 5/6 個差距超過 cmHC 自己的標準差（§E.1 p.24–25）。
- 【論文】在 nanoGPT-S + FineWeb-Edu（Table 1 裡 mHC-lite 贏 cmHC 0.0013/0.0012 的那個設定），四個方法「perform on par」：平均 train/val loss 的範圍只有 0.0006 和 0.0005（p.25）。
- 關鍵數字：OpenWebText S：cmHC 3.4651/3.4795，mHC-lite 3.4668/3.4808；M：cmHC 3.2626/3.2653，mHC 3.2674/3.2699（Table 6 p.24）。

### E.5 訓練曲線（Figure 6 p.10、Figure 8 p.24）
- 【論文】nanoGPT-S/OpenWebText：cmHC 收斂時 training loss 最低；HC 前 4k 步收斂比較快，但 residual matrix 沒有限制，訓練波動最大；後期 HC 的 gradient norm 還會波動約 0.05；所有既有 baseline 的 training loss 都比「4 條獨立 stream 的 residual」高，只有 cmHC 比它低（p.10）。
- 【論文】nanoGPT-M、L 上，cmHC 的 training loss 都低於所有比較的 baseline（§E.2 p.25）。

### E.6 大模型 MoE（§4.3 p.11；§D.1 p.22–23；Figure 7 p.11；Table 4/5 p.23）
- 【論文】架構：DeepSeek-style，multi-latent attention＋sparse MoE，n=4 條 residual stream，資料 FineWeb-Edu（p.11）。

| | 6B-MoE | 300B-MoE | 定位 |
|---|---|---|---|
| Transformer blocks | 28 | 48 | Table 4 p.23 |
| Hidden size | 2,048 | 7,168 | Table 4 |
| Num of experts / selected | 64 / 4 | 256 / 6 | Table 4 |
| Context length | 4,096 | 4,096 | Table 4 |
| λ, K | 0.97, 4 | 0.96, 6 | p.23 |
| mHC baseline | 20 Sinkhorn iterations | 20 Sinkhorn iterations | p.23 |
| Optimizer | AdamW | Muon | Table 5 p.23 |
| LR after warmup | 10⁻⁵ | 2×10⁻⁴ | Table 5 |
| Configured training steps | 71,500 | 2,000 | Table 5 |
| Global batch size | 512 | 4,096 | Table 5 |
| Processed tokens | 149.95B | 33.55B | Table 5 |
| 精度 | BF16 | BF16 | Table 5 |
| 比較對象 | mHC、mHC-lite | **只有 mHC** | Figure 7 p.11 |

- 【論文】6B：經過初期的暫態後，cmHC 在 step 71.5k 結束時，loss 比 mHC 低 **0.002**、比 mHC-lite 低 **0.005**；gradient norm 也保持優勢（p.11；Figure 7(a) 圖上標「Gap at step 71.5k: +0.005 / +0.002」）。
- 【論文】300B：在 step 2k 時，loss 比 mHC 低 **0.0157**；cmHC 的 gradient norm 比較小、比較平滑，mHC 波動比較大（p.11；Figure 7(b) 標「Gap at step 2k: +0.0157」）。
- 【論文】6B 額外開了一層 MTP（multi-token prediction）layer，MTP auxiliary loss 權重 0.1，「and hyper-connections disabled」（p.22）。待人工核對：是 MTP layer 不用 HC，還是別的意思。
- 【推論】MoE 實驗只有單次 run（沒有 std、沒有誤差帶）；300B 只訓練 2,000 步、33.55B token；沒有下游任務評測；6B 的 gradient norm 面板 x 軸只到約 30k 步，loss 面板到 71.5k（Figure 7(a)，待人工核對）。

### E.7 Figure 11（p.27）：n=6 條 stream（nanoGPT-S，λ=0.95、K=2）
| | OpenWebText Train / Val | FineWeb-Edu Train / Val |
|---|---|---|
| Residual n=6 | 3.4729 / 3.4695 | 3.4743 / 3.4771 |
| HC | 3.4958 / 3.4918 | 3.4727 / 3.4754 |
| mHC | 3.4849 / 3.4806 | 3.4699 / 3.4741 |
| mHC-lite | 3.4851 / 3.4806 | 3.4988 / 3.5014 |
| cmHC | **3.4726 / 3.4692** | **3.4684 / 3.4716** |
- 【論文】cmHC 擴到 6 條 stream 時，兩個資料集都維持優勢（§E.5 p.26）。
- 【推論】OpenWebText 上，cmHC 只比 Residual n=6 低 0.0003（train 和 val 都是）；誤差條大小要回圖上看。

### E.8 機制面的佐證圖
- Figure 4（p.7）：Layer 1、6、12 的 $\|\tilde{\mathbf{x}}\|_F$ 隨訓練步數變化。λ=0.97 和 0.7 明顯比 λ=1 低（p.7）；深層不保證 norm 比較小，因為上界也受 $\ell_l$ 影響（p.7）。caption 沒寫是哪個模型。
- Figure 5（p.7）／Figure 10（p.26）：nanoGPT-L 各層 α 依大小排序（24 個頂點），cmHC（λ=0.97）把更多質量分給非主導的頂點（p.8）。Figure 10 用 normalized entropy 上色：紫色＝cmHC 的熵比 mHC-lite 大、藍色＝比較小。大多數層 cmHC 的熵比較高，雖然只收縮了前 2 層（p.26）。例子：h.0.hc_attn 兩者都是 H=0.022；h.0.hc_mlp cmHC 0.655 vs mHC-lite 0.587（Figure 10 p.26 圖中標示）。
- Figure 9（p.25）：cmHC（λ=0.97、K=2；nanoGPT-L）每一層的 residual matrix 熱圖。雖然只收縮前兩層，第 3、5 層等後面的層也有動態混合；大部分深層接近 identity；平均 residual matrix 接近 identity，但連乘的 residual matrix 已經接近 $\mathbf{J}_n$、但仍可分辨（§E.3 p.25–26）。
- **⚠ 待人工核對**：Figure 9、10 標註是 nanoGPT-L（48 個 HC layer＝24 個 block），但面板只畫了 `transformer.h.0`～`h.5`（6 個 block＝12 個 HC layer），比較像 nanoGPT-S 的層數；caption 又說「for every l」。

### E.9 Ascend NPU fused operator（§4.4 p.11–12；§F p.27–32）
- 【論文】測試環境：Ascend 910C server、CANN 9.1.0；B=1、S=4096、n=4；**不含 Transformer sublayer**，只比 hyper-connection 運算子（p.12）。
- Table 3（p.12）：完整 fused pipeline（forward＋backward，Pre＋Post）的總延遲

| Input [B,S,n,D] | cmHC (μs) | mHC (μs) | Speedup | Reduction |
|---|---|---|---|---|
| [1, 4096, 4, 2048] | **1,474.59** | 2,670.02 | 1.81× | **44.8%** |
| [1, 4096, 4, 3584] | **2,706.02** | 3,923.59 | 1.45× | 31.0% |
| [1, 4096, 4, 7168] | **6,472.56** | 8,523.01 | 1.32× | 24.1% |

- 【論文】D 越小好處越大，因為 launch 和中間記憶體的 overhead 佔的比例比較高（p.12）。
- Table 10（p.32）：只看 Pre 運算子，forward 加速 3.82×／2.51×／1.93×，backward 加速 2.00×／1.55×／1.46×。
- Table 11（p.32）：Post 運算子兩邊相同，佔 cmHC forward+backward 成本的 51.8%、49.5%、49.8%（p.32）。
- Table 12（p.32）：跟沒有 fuse 的 MindSpore 組合比，Pre forward 快 4.25×–4.85×、backward 快 3.16×–4.90×（p.32）。
- 【論文】兩組比較是分開的 benchmark series，「absolute latencies for our operator are comparable only within each table」（p.32）。
- 【推論】驗算 Table 3：cmHC = Pre fwd 266.70 + Pre bwd 444.40 + Post 763.49 = 1,474.59 ✓；mHC = 1,017.50 + 889.03 + 763.49 = 2,670.02 ✓（Table 10、11）。
- 【推論】**44.8% 是跟 mHC（20 次 Sinkhorn）的 fused 運算子比**，加速主要來自 mHC-lite 式的「permutation 線性組合」不用 Sinkhorn 迭代，不是收縮本身。論文自己也說收縮不增加計算量（p.11）。論文沒有提供 fused mHC-lite 運算子的對照。

---

## F. 限制

### F.1 論文自己承認的（論文沒有獨立的 Limitations 章節；我 grep LaTeX 原始碼確認沒有 limitation/future work 段落）
1. Theorem 3.2、3.3 依賴局部線性近似和 $\mathbf{\Pi}_n\mathbf{A}_l\mathbf{J}_n\approx\mathbf{0}$；只有 Theorem 3.1 不依賴（footnote 1 p.6）。
2. Stream difference 的上界也受 Transformer layer 的訓練穩定度（$\ell_l$）影響，所以深層不保證 norm 比較小（p.7）。
3. 淺層收縮比較持久的效果也可能增加 over-mixing 風險，λ 和 K 要仔細選（footnote 2 p.8）。
4. Figure 3 的矩陣因為推論時的低精度轉換，稍微偏離完全 doubly stochastic（Figure 3 caption p.6）。
5. HC 前 4k 步收斂比 cmHC 快（p.10）。
6. FineWeb-Edu nanoGPT-S 上，mHC-lite 贏 cmHC 0.0013/0.0012；換 seed 後四個方法差不多（p.25；Table 1 p.9）。
7. K=−10 在 nanoGPT-M 上是深層收縮贏淺層收縮的例外（p.11）。
8. Fused 實作只針對 n=4（p.27 §F.1）；Post 運算子要求 D 能被 128 整除（p.31）；不同表格的絕對延遲不能互相比較（p.32）。

### F.2 我建議影片提醒觀眾的保留事項（【推論】，是我的判斷，不是論文說的）
1. **效果量很小**：nanoGPT 上 cmHC 跟最強 baseline 的驗證 loss 差距大約 0.001–0.007 nats，常常只有 1–2 個標準差；OpenWebText nanoGPT-L 跟「4 條獨立 stream、完全不混合」的 Residual n=4 只差 0.0005（3.1904 vs 3.1909，std 0.0032/0.0011）；FineWeb-Edu nanoGPT-L 的驗證 loss 最好的是 KromHC（3.1802），不是 cmHC（3.1817）（Table 1 p.9）。
2. **訓練很短**：nanoGPT 只訓練 10k iterations（依 code 推算約 1.31B token）；300B MoE 只有 2,000 步、33.55B token，而且只跟 mHC 比、單次 run、沒有下游評測（Table 5 p.23；Figure 7 p.11）。
3. **「3 replicate experiments」怎麼來的不清楚**：預設 seed 固定 1337（p.24；`train_cmhc.py:73`），3 次之間的差異來源沒有說明。
4. **44.8% 加速的歸因**：比較對象是 mHC 的 Sinkhorn 版本，加速主要來自不用 Sinkhorn，不是來自「收縮」；benchmark 排除了 Transformer sublayer，也沒有端到端訓練吞吐量數字（Table 3 p.12）。
5. **定理都是上界**：Theorem 3.1–3.3 只說「最多」多少，不代表實際值；Theorem 2.2 在 n=4、λ=0.97 時保證的最小混合量只有 0.01。
6. **λ=0.7 的 τ 被數值誤差主導**（見 D.2），不能拿 Figure 3 右欄當「over-mixing 程度」的精確證據。
7. **code 與 README 的 λ/λ′ 慣例不一致**（見 C.6）。
8. **n! 的擴展性**：沿用 mHC-lite 的 permutation 基底，n 變大時基底數階乘成長（n=6 已經是 720）；論文只測到 n=6。
9. Figure 1(b) 的 n=3 示意圖是 4 維物體的 2D 投影，頂點標籤的數值跟式 (3) 不一致（見 D.1），重畫時要修正並註明。
10. "butterfly effect" 是論文的比喻，不是動力系統裡混沌的意思。

---

## G. Figure 清單（之後要重畫並標出處）

| 圖 | 頁 | 內容 |
|---|---|---|
| Figure 1 | p.2 | (a) layer l 的 hyper-connection 架構（$\mathbf{x}_l$、$\mathbf{H}^{\mathrm{pre}}_l$、layer f、$\mathbf{H}^{\mathrm{post}}_l$、$\mathbf{H}^{\mathrm{res}}_l$）；(b) n=3 Birkhoff polytope 的 2D 投影（六邊形）＋訓練軌跡，三個面板：under-mixing / mixing trade-off / over-mixing；(c) n=4、λ=1／0.97／0.7 的層平均 $\mathbf{H}^{\mathrm{res}}$ 熱圖＋stream 間 cosine similarity 分布 |
| Figure 2 | p.4 | 不同初始化下的 under-mixing：左＝層平均 $\mathbf{H}^{\mathrm{res}}$ 在 step 0、5k、10k 的熱圖（三種初始 permutation）；右＝α 的分布（Init perm 接近 1、All perms 接近 0） |
| Figure 3 | p.6 | 累積 residual matrix $\prod\mathbf{H}^{\mathrm{res}'}_l$ 與 τ：L=24/48 × λ=1/0.97/0.7 的 4×4 熱圖（圖內標籤寫 $\prod_{l=0}^{L}$，caption 寫 $\prod_{l=0}^{L-1}$） |
| Figure 4 | p.7 | Layer 1、6、12 的 $\|\tilde{\mathbf{x}}\|_F$ vs 訓練步數，λ=1.0/0.97/0.7 三條線 |
| Figure 5 | p.7 | $\mathscr{B}_4$ 的 24 個頂點上 α 的排序分布（nanoGPT-L 所有層），cmHC（λ=0.97）vs mHC-lite，對數 y 軸，曲線是中位數 |
| Figure 6 | p.10 | nanoGPT-S/OpenWebText：相對 cmHC 的 train loss gap、gradient norm（含局部放大） |
| Figure 7 | p.11 | (a) 6B-MoE、(b) 300B-MoE：相對 cmHC 的 train loss gap 和 gradient norm |
| Figure 8 | p.24 | nanoGPT-M（24 層）、nanoGPT-L（48 層）/OpenWebText 的 loss gap 和 gradient norm |
| Figure 9 | p.25 | cmHC（λ=0.97、K=2；標註 nanoGPT-L）每層 $\mathbf{H}^{\mathrm{res}}_l$ 熱圖＋平均、連乘、cosine similarity 分布 |
| Figure 10 | p.26 | 每層 α 分布（cmHC vs mHC-lite）＋normalized entropy H，背景紫/藍表示熵比較大/小 |
| Figure 11 | p.27 | n=6、nanoGPT-S 的 train/val loss 長條圖（OpenWebText、FineWeb-Edu），含誤差條 |
| Figure 12 | p.28 | Fused operator pipeline：(a) forward（cmHC Pre → Layer $\mathcal{F}_l$ → cmHC Post）、(b) backward |
| Figure 13 | p.30 | Fused cmHC Pre forward 的三階段資料路徑（Stage 1 Cast & RMS projection → Stage 2 gating & softmax → Stage 3 residual projection GEMM，加上 λ → 快取的收縮 permutation matrix） |

表格頁碼：Table 1 p.9、Table 2 p.10、Table 3 p.12、Table 4 p.23、Table 5 p.23、Table 6 p.24、Table 7 p.29、Table 8 p.29、Table 9 p.31、Table 10–12 p.32。

式號頁碼：(1)(2) p.3；(3)–(5) p.4；(6)–(8) p.5；(9)(10) p.6；(11)(12) p.7；(13)(14) p.8；(15)–(19) p.16；(20)–(25) p.17；(26)–(34) p.19；(35)–(42) p.20；(43)–(51) p.21；(52)–(55) p.22；(56) p.26；(57) p.27；(58)–(60) p.28；(61) p.29；(62)–(64) p.30；(65)–(67) p.31。

### 附錄目錄（p.15）
- A Preliminary（p.16）：A.1 mHC（p.16）、A.2 mHC-lite: Birkhoff-von Neumann Parameterization（p.16）、A.3 Contraction Mapping and the Uniform Fixed Point（p.17）
- B Related Work（p.17）
- C Proofs（p.19）：C.1 Thm 2.1（p.19）、C.2 Thm 2.2（p.19）、C.3 Thm 3.1（p.20）、C.4 Thm 3.2（p.20）、C.5 Thm 3.3（p.21）
- D Experiment Setup（p.22）：D.1 Large-Scale MoEs（p.22）
- E Full Results（p.24）：E.1 Seed 1338（p.24）、E.2 Training Loss and Gradient Norm on GPT-2（p.25）、E.3 Visualization of Residual Matrices（p.25）、E.4 Smoothness of the Mixing Coefficient（p.26）、E.5 Scaling to More Streams（p.26）
- F Implementation Details of the Fused Operator（p.27）：F.1 Architecture-Aware Fusion Principles（p.27）、F.2 Fused Pre Forward Kernel（p.28）、F.3 Fused Pre Backward Kernel and State Reuse（p.30）、F.4 Fused Post Forward and Backward Kernels（p.31）、F.5 Operator-Level Performance（p.31）

全部附錄都讀過（p.15–32）。

---

## 前作清單（arXiv 編號已實查 abs 頁，2026-11-24）

| 角色 | 標題 | 作者（前幾位） | arXiv | abs 頁 citation_date | 論文引用的發表處 |
|---|---|---|---|---|---|
| 原始 HC | Hyper-Connections | Defa Zhu, Hongzhi Huang, Zihao Huang, … | **2409.19606** ✓ | 2024/09/29 | ICLR 2025（p.14） |
| doubly stochastic 限制（Sinkhorn） | mHC: Manifold-Constrained Hyper-Connections | Zhenda Xie, Yixuan Wei, Huanqi Cao, … | **2512.24880** ✓ | 2025/12/31 | ICML 2026（p.14） |
| 直接 baseline（permutation 組合，cmHC 建在它上面） | mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations | Yongyi Yang, Jianyang Gao | **2601.05732** ✓ | 2026/01/09 | ICLR 2026 Workshop on Geometry-grounded Representation Learning and Generative Modeling（p.14） |
| baseline | KromHC: Manifold-Constrained Hyper-Connections with Kronecker-Product Residual Matrices | Wuyang Zhou, Yuxuan Gu, Giorgos Iacovides, Danilo Mandic | **2601.21579** ✓ | 2026/01/29 | ICML 2026（p.14） |
| under-mixing 證據 | Analyzing Stream Collapse in Hyper-Connections: From Diagnosis to Mitigation | Ekaterina Alimaskina, Gleb Molodtsov, Aleksandr Beznosikov | **2606.03483** ✓ | 2026/06/02 | ICML 2026 Workshop on Weight-Space Symmetries（p.12） |
| under-mixing 證據／擴張 polytope | Spectral-Sphere-Constrained Hyper-Connections | Zhaoyi Liu, Haichuan Zhang, Ang Li | **2603.20896** ✓ | 2026/03/21 | NeurIPS 2026（p.13） |
| 內部探索的另一路線 | go-mHC: Direct Parameterization of Manifold-Constrained Hyper-Connections via Generalized Orthostochastic Matrices | Torque Dandachi, Sophia Diggs-Galligan | **2604.02309** ✓ | 2026/04/02 | arXiv（p.12） |
| 「early mixers」佐證 | How Does mHC Use Its Residual Streams? Selective Routing and Near-Identity Mixing | Pengxiang Zhao et al. | **2609.05309** ✓ | 2026/09/04 | arXiv（p.14） |

- 查證方式：HC、mHC、mHC-lite、KromHC、Stream Collapse、sHC 論文參考文獻裡沒給 arXiv 編號，是我用 arXiv API 標題搜尋找到後，再 `curl https://arxiv.org/abs/<id>` 確認 `<title>` 相符。go-mHC 和 Zhao et al. 的編號是論文參考文獻自己給的，也用 abs 頁確認過。
- 論文有列 arXiv 編號、但我**沒有實查**的相關前作：TEMPER 2608.07851、oHC 2609.02672、TBP-mHC 2605.21724、JPmHC 2602.18308、Ablate and rescue 2603.14833（p.13–14）。xHC（Zhang et al., NeurIPS 2026，論文提到的最大規模 28B）沒給編號，也沒查。
- 【論文】Related Work 的分類（§B p.18）：(1) 擴張 Birkhoff polytope 的路線：Liu et al.（spectral sphere，延伸到負值）、Guo et al.（SO(n)／SO(4) quaternion）；(2) 在 polytope 內部擴大可行區域的路線：Alimaskina et al.（非對稱初始化）、Lyubinin（transport 遞迴構造）、Dandachi & Diggs-Galligan、Sengupta et al.（orthogonal constraint）。論文說前者「cannot strictly guarantee a positive mixing effect」，後者需要比較複雜的構造（Cayley transform、per-stream scaling vector）；而且多數方法沒有在超大規模預訓練驗證過，目前已知最大的是 Zhang et al. 的 28B（p.18）。

---

## H. 無法確認／待人工核對

1. **code 的 `cmhc_gamma` 到底是 λ 還是 λ′**：README 寫 λ，程式碼行為是 λ′（`cmhc_lite.py:107`）。論文的實驗是用哪個慣例跑的無法確認。
2. Figure 9、10 標註 nanoGPT-L，但只畫了 h.0–h.5（12 個 HC layer）。
3. Figure 1(b) 中間面板頂點矩陣的「1−λ」標籤，跟式 (3) 的 $(1-\lambda)/(n-1)$ 不一致。
4. Figure 1(c)、Figure 2、Figure 4 用的是哪個模型／資料集，caption 沒寫。Figure 1(c) 的紅字（0.5451／0.6401／0.8305）是平均還是中位數也沒寫。
5. 「3 replicate experiments」在 seed 固定時怎麼產生差異。
6. 6B 設定裡「MTP layer … and hyper-connections disabled」的確切意思（p.22）。
7. mHC baseline 用的 tokenbender 實作是否為非官方實作；README 引用的 `config/with_kromhc.py` 在 repo 裡不存在。
8. nanoGPT 每次訓練的總 token 數（1.31B 是我從 code 推算的，論文沒寫）。
9. Figure 7(a) gradient norm 面板的 x 軸範圍（看起來只到約 30k 步）。
10. 前作 abs 頁的最新版本號沒有逐一記錄（只確認標題和首次提交日期）；表中列出的 5 篇未實查 arXiv 編號。
11. README 徽章寫「Hugging Face Papers #1 Paper of the day」，沒有實查。
12. Ascend kernel 原始碼（`ascend-cmhc-core/`）沒有逐行讀。論文說 kernel 收到的是框架事先算好的收縮基底（p.28），所以 kernel 裡應該不會有 λ 的公式，但沒有實際驗證。
