# 系列企劃：近五年代表性論文，依主題分成 7 個影集

> 查證日期：2026-11-24。本檔取代 [topics.md](topics.md) 的「追近三個月新論文」方向。
> 定案的風格：純 Manim、3Blue1Brown 式（深色底、公式與幾何變換、先講直覺再講公式），中文旁白，本人聲音。
> 觀眾：和使用者同程度的資工系學生（學過 ML，對 RL、機器人、3D Gaussian Splatting 有基礎）。

## 0. 怎麼讀這份檔

### 名詞速查（第一次出現的術語）

- **arXiv**：論文預印本網站，作者把論文 PDF 免費公開在這裡，編號格式是「年月.流水號」，例如 2308.04079。
- **v1 日期**：論文第一次上傳 arXiv 的日期（arXiv API 的 `published` 欄位），之後改版不會改這個日期。本檔用它判斷「近五年」。
- **Semantic Scholar（S2）**：AI2 做的論文搜尋引擎，API 會回傳被引用次數（citationCount）。本檔的引用數都是 2026-11-24 的快照，之後會變。
- **授權（license）**：arXiv 的 abs 頁會標出作者選的授權。
  - `arXiv non-exclusive 1.0`（[連結](http://arxiv.org/licenses/nonexclusive-distrib/1.0/)）：只授權 arXiv 散布，**我們不能重用論文的圖**。
  - `CC BY 4.0`（[連結](http://creativecommons.org/licenses/by/4.0/)）：標出處就能重用與改作。
  - `CC BY-NC-ND 4.0`（[連結](http://creativecommons.org/licenses/by-nc-nd/4.0/)）：標出處、不可商用、不可改作。
  - 本頻道規則本來就是「圖表全部用 Manim 重畫並標出處」，所以授權不影響能不能做，只影響能不能直接截圖。**目前只有 CC BY 的論文可以考慮直接放原圖。**
- **Manim**：3Blue1Brown 自己寫的 Python 動畫函式庫，用程式碼產生數學動畫。
- **前傳**：2021-11 之前的經典論文，當系列的先備知識集，不算正集。
- **略早於五年**：arXiv v1 在 2021-01 到 2021-10 之間，可以當正集，但標出來。
- **製作難度**：
  - 低：全部畫面都能用 Manim 從公式或 numpy 玩具例子算出來，有公開程式碼可以核對。
  - 中：需要自己跑一個小型實驗（CPU 或單張 GPU、幾分鐘到一小時）才能產生曲線或結果畫面，或是論文的機制有好幾個部分要講。
  - 高：需要跑大模型或真實機器人才有結果素材，或沒有公開程式碼、機制本身很難講。

### 查證方式

- 標題、第一作者、v1 日期、arXiv comment：arXiv API（`export.arxiv.org/api/query?id_list=...`，回 200），一次查全部編號。
- 第一作者單位：下載 arXiv PDF，用 `pdftotext` 抽第一頁的作者區塊（arXiv API 的 affiliation 欄位全部是空的）。
- 授權：逐篇請求 `arxiv.org/abs/<id>`，取 `abs-license` 區塊的連結。Nature 論文取文章頁的授權聲明。
- 引用數：Semantic Scholar batch API（`/graph/v1/paper/batch`，回 200）。
- 獎項：arXiv comment 或會議官網／官方部落格，每一項都在該篇列出來源。
- 3Blue1Brown 撞題：`yt-dlp "ytsearch5:3Blue1Brown <關鍵字>"`，只算頻道名是 3Blue1Brown 的結果。**注意**：3B1B 頻道的客座影片頻道名會顯示成「3Blue1Brown and Welch Labs」，第一輪精確比對漏掉了，第二輪改成「頻道名以 3Blue1Brown 開頭、排除翻譯頻道」才抓到。命中的影片另外用 yt-dlp 抓章節（chapters）確認內容。
- 所有網址都用 `curl -sL` 實際請求過，結果在檔尾附錄，109 個全部 200。

### 你給的編號查核結果

- **所有 arXiv 編號都正確**，沒有要更正的編號。
- 下列是「通稱」和論文正式標題不同，本檔一律用正式標題，括號附通稱：
  - RoPE → *RoFormer: Enhanced Transformer with Rotary Position Embedding*
  - Rectified Flow → *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*
  - DiT → *Scalable Diffusion Models with Transformers*
  - DreamerV3 → arXiv 標題 *Mastering Diverse Domains through World Models*；Nature 2025 正式版改名 *Mastering diverse control tasks through world models*（[DOI](https://doi.org/10.1038/s41586-025-08744-2)）
  - ACT／ALOHA → *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*
  - π0 → *π0: A Vision-Language-Action Flow Model for General Robot Control*
  - CLIP → *Learning Transferable Visual Models From Natural Language Supervision*
  - MAE → *Masked Autoencoders Are Scalable Vision Learners*
  - ConvNeXt → *A ConvNet for the 2020s*
  - AlphaTensor → *Discovering faster matrix multiplication algorithms with reinforcement learning*
  - AlphaDev → *Faster sorting algorithms discovered using deep reinforcement learning*

### 和起始清單相比的增刪

- **新增 2 篇正集**（2025-07 到 2026-11 期間得獎、有官方頁面為證）：
  - *Efficiently Reconstructing Dynamic Scenes One D4RT at a Time*（2512.08924）：CVPR 2026 Best Paper（[CVPR 官網](https://cvpr.thecvf.com/Conferences/2026/News/Best_Papers)）。放進「3D 重建」當完結篇，接在 VGGT 之後剛好是「靜態 → 動態」。
  - *Superposition Yields Robust Neural Scaling*（2505.10465）：NeurIPS 2025 Best Paper Runner-up（[NeurIPS 官方部落格](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)；arXiv comment 也寫了）。v1 是 2025-05，但得獎在 2025-11。放進「神經網路裡面發生什麼事」，接在 Toy Models of Superposition 之後。
- **新增為備選（不列正集）**，理由是所屬系列已經 6 集，或引用數還少、我沒把握說它「已經是公認里程碑」：
  - *Why Diffusion Models Don't Memorize*（2505.17638，NeurIPS 2025 Best Paper）→ 生成模型系列的番外。
  - *Gated Attention for Large Language Models*（2505.06708，NeurIPS 2025 Best Paper）→ LLM 系列備選。
  - *1000 Layer Networks for Self-Supervised RL*（2503.14858，NeurIPS 2025 Best Paper）→ 機器人系列備選。
- **從正集拿掉**（降為備選）：
  - Chain-of-Thought（2201.11903）：重要，但它是提示方法，機制幾乎沒有幾何可畫，不適合純 Manim。
  - GPTQ（2210.17323）：和 QLoRA 二選一，選 QLoRA。QLoRA 的 NF4 量化可以直接畫在常態分佈上，而且接得上前一集 LoRA；GPTQ 的「逐欄補償誤差」比較抽象。
- **加了前傳**：ViT（2010.11929）當「視覺基礎模型」的前傳。
- **看過但沒加**：
  - ICLR 2026 Outstanding Papers（[官方部落格](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/)）：*Transformers are Inherently Succinct*（理論計算）、*LLMs Get Lost In Multi-Turn Conversation*（評測）。得獎是事實，但不是「被大量後續工作當基礎」的那種里程碑，也難用幾何畫。
  - ICML 2026 Outstanding Papers（兩篇 diffusion 取樣／diffusion 語言模型）：只看到 WebSearch 摘要，沒打開官方頁核對，依「沒把握就不加」的規則不加。
  - STOC 2026 Best Papers（monotonicity testing 下界、QMA vs QCMA）：太專門，不適合這個觀眾群。
  - CVPR 2026 Best Student Paper（*Native and Compact Structured Latents for 3D Generation*，2512.14692）：3D 生成而不是重建，和系列主線不合。

---

## 系列 1：生成模型：從雜訊到圖像

- **這條脈絡在回答**：一張圖是怎麼從一團隨機雜訊「流」出來的？以及怎麼讓這個過程更便宜、更聽話、步數更少？
- **建議集數**：前傳 1 集＋正集 6 集。
- **順序與敘事鉤子**：
  - 前傳 DDPM：把圖慢慢加雜訊再學倒帶。鉤子：「可是在 512×512 的像素上倒帶 1000 步，太貴了。」
  - E1 LDM：搬到壓縮過的 latent 空間做。鉤子：「空間變小了，那中間那顆網路要用什麼架構？」
  - E2 DiT：U-Net 換成 transformer，而且越大越好。鉤子：「會畫了，但怎麼讓它畫『我要的』？」
  - E3 CFG：一個網路兼兩用，用兩個預測的差把樣本推向條件。鉤子：「我們一直在學雜訊，能不能直接學『往哪裡走』？」
  - E4 Flow Matching：直接回歸速度向量場。鉤子：「路徑還是彎的，步數降不下來。」
  - E5 Rectified Flow：把交叉的路徑一輪輪拉直。鉤子：「拉直之後還要走幾步？能不能一步？」
  - E6 Consistency Models：學一個「從軌跡任何一點直接跳到終點」的函數。
- **純 Manim 適合度：高**。整個系列都是 2D 機率分佈、點雲、向量場與 ODE 軌跡，用玩具 2D 分佈（例如兩個月亮形、笑臉形）就能把每一集的機制算出來畫。
- **和使用者背景的關聯**：ML 本行；E4 Flow Matching 直接是系列 5 π0 的動作生成方法，系列 5 的 Diffusion Policy 也是建立在擴散上，兩個系列可以互相導流。
- **和 3Blue1Brown 的重疊（重要）**：3B1B 頻道 2025-07-25 上架的客座影片 *But how do AI images and videos actually work? | Guest video by Welch Labs*（[連結](https://www.youtube.com/watch?v=iv-5mZ_9CPY)，37 分鐘）章節包含 CLIP、Diffusion Models & DDPM、Learning Vector Fields、DDIM、Conditioning、Guidance、Negative Prompts。前傳 DDPM 與 E3 CFG 和它直接撞題，E4 部分重疊。差異化方向：那支影片偏「整體怎麼運作」，我們要逐篇講論文的關鍵公式（例如 CFG 的 `ε̃ = (1+w)ε(x,c) − wε(x)` 推導、Flow Matching 的條件路徑為什麼讓目標變得可算）。

### 前傳｜Denoising Diffusion Probabilistic Models（DDPM）
- 第一作者：Jonathan Ho（UC Berkeley）
- arXiv：[2006.11239](https://arxiv.org/abs/2006.11239)｜v1：2020-06-19｜**前傳（早於五年）**
- 發表：NeurIPS 2020（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：38,196
- 核心直覺（畫面）：2D 平面上一群排成笑臉的點，每一步加一點高斯雜訊，散成一顆圓形高斯雲；然後倒帶，網路在每一步預測「剛剛加進去的雜訊向量」，箭頭把點一步步拉回笑臉。
- 片長／先備／難度：8 分鐘；先備：高斯分佈、梯度下降；難度：低。
- 3B1B：撞題，見上方 Welch Labs 客座影片的 DDPM 章節。前傳可以做短一點，或直接請觀眾看那支。

### E1｜High-Resolution Image Synthesis with Latent Diffusion Models（Latent Diffusion，LDM）
- 第一作者：Robin Rombach（LMU Munich & IWR, Heidelberg University）
- arXiv：[2112.10752](https://arxiv.org/abs/2112.10752)｜v1：2021-12-20
- 發表：CVPR 2022（arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：29,344
- 核心直覺（畫面）：左邊一張 512×512 的像素格子，經過 autoencoder（把圖壓成小張特徵圖再還原的網路）縮成 64×64 的 latent 格子，面積少 64 倍；擴散的來回只在小格子上跑，最後 decoder 放大回去。再畫一條 cross-attention（讓圖的每個位置去「查」文字 token）的線，把文字接進 U-Net。
- 片長／先備／難度：9 分鐘；先備：DDPM、autoencoder；難度：低（概念圖純 Manim；程式碼 [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion)）。
- 3B1B：部分重疊（Welch Labs 客座影片的 Conditioning 章節談到文字條件）。latent 空間的壓縮比與計算量對比沒查到有人用動畫講過。

### E2｜Scalable Diffusion Models with Transformers（DiT）
- 第一作者：William Peebles（UC Berkeley）
- arXiv：[2212.09748](https://arxiv.org/abs/2212.09748)｜v1：2022-12-19
- 發表：ICCV 2023（S2 venue）
- 授權：CC BY 4.0
- S2 引用數：8,328
- 核心直覺（畫面）：latent 格子被切成一塊塊 patch，排成一列 token 進 transformer；時間步 t 和類別 c 變成每一層 LayerNorm 的 scale／shift 旋鈕（adaLN-Zero：初始化成 0，讓每個 block 一開始等於恆等映射）。最後畫論文的核心圖：Gflops（每次前向的計算量）對 FID（越低越好）的散點，越往右越低，幾乎是一條線。
- 片長／先備／難度：8 分鐘；先備：E1、transformer 的 attention；難度：低（程式碼 [facebookresearch/DiT](https://github.com/facebookresearch/DiT)）。
- 3B1B：沒查到 DiT 專題；transformer 本身可以請觀眾先看 3B1B Deep Learning Chapter 5／6。

### E3｜Classifier-Free Diffusion Guidance（CFG）
- 第一作者：Jonathan Ho（Google Research, Brain team）
- arXiv：[2207.12598](https://arxiv.org/abs/2207.12598)｜v1：2022-07-26
- 發表：短版在 NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications（arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：7,888
- 核心直覺（畫面）：2D 平面上同時畫兩個向量場：無條件的（指向整體資料分佈）與有條件的（指向「貓」那一團）。guidance 就是沿著「有條件 − 無條件」的差再多走 w 倍；拖動 w 的滑桿，箭頭被放大，樣本往貓那團的核心擠、多樣性變小。訓練時隨機把條件丟掉，所以同一個網路兩種都會。
- 片長／先備／難度：7 分鐘；先備：E1、score（對數機率密度的梯度）的概念；難度：低（沒有官方程式碼，但機制可以用 2D 高斯混合完整算出來）。
- 3B1B：**撞題**，Welch Labs 客座影片的 Guidance 與 Negative Prompts 章節。差異化：我們從「classifier guidance 為什麼要另外訓練分類器」講起，推到 Bayes 公式為什麼讓分類器可以拿掉。

### E4｜Flow Matching for Generative Modeling
- 第一作者：Yaron Lipman（Meta AI (FAIR) & Weizmann Institute of Science）
- arXiv：[2210.02747](https://arxiv.org/abs/2210.02747)｜v1：2022-10-06
- 發表：ICLR 2023（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：7,948
- 核心直覺（畫面）：每個資料點各自配一條「條件機率路徑」：一顆大高斯慢慢縮小、中心移到那個資料點。網路只要回歸「每個時間、每個位置的速度向量」，不用模擬 ODE。畫面並排兩種路徑：diffusion 路徑彎來彎去，optimal transport 路徑是直線，點雲沿著學到的向量場從高斯流成資料形狀。
- 片長／先備／難度：10 分鐘；先備：E3、ODE（常微分方程）與向量場；難度：低（玩具 2D 例子幾十行 PyTorch 就能訓練；官方函式庫 [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)）。
- 3B1B：部分重疊（Welch Labs 客座影片的 Learning Vector Fields 章節）。差異化：我們講「為什麼條件化之後 loss 的梯度和原本不可算的 loss 一樣」這個關鍵定理。

### E5｜Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow（Rectified Flow）
- 第一作者：Xingchao Liu（University of Texas at Austin）
- arXiv：[2209.03003](https://arxiv.org/abs/2209.03003)｜v1：2022-09-07
- 發表：ICLR 2023（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：4,860
- 核心直覺（畫面）：左邊一團雜訊點、右邊一團資料點，隨機配對連直線，很多直線互相交叉；學到的 ODE 在交叉處只能取平均，於是變成不交叉的彎曲路徑。用模型自己產生的配對再訓練一次（reflow），路徑一輪比一輪直，最後走一步 Euler 就到。畫面就是「交叉的線條逐輪解開、拉直」。
- 片長／先備／難度：8 分鐘；先備：E4；難度：低（程式碼 [gnobitab/RectifiedFlow](https://github.com/gnobitab/RectifiedFlow)，2D 例子可以自己跑）。
- 3B1B：沒查到專題（搜尋「flow matching」只命中 Welch Labs 客座影片）。

### E6｜Consistency Models
- 第一作者：Yang Song（OpenAI）
- arXiv：[2303.01469](https://arxiv.org/abs/2303.01469)｜v1：2023-03-02
- 發表：ICML 2023（arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：2,524
- 核心直覺（畫面）：畫好幾條從雜訊到資料的 ODE 軌跡；網路學一個函數 f(x_t, t)，讓同一條軌跡上的**每一個點**都直接映射到同一個終點。訓練的約束是「軌跡上相鄰兩點的輸出要一致」。畫面：軌跡上的點同時射出箭頭，全部打在終點，一步生成；想要更好的品質就「跳回去加一點雜訊再跳一次」。
- 片長／先備／難度：9 分鐘；先備：E4、E5；難度：低（程式碼 [openai/consistency_models](https://github.com/openai/consistency_models)）。
- 3B1B：沒查到。

### 備選番外｜Why Diffusion Models Don't Memorize: The Role of Implicit Dynamical Regularization in Training
- 第一作者：Tony Bonnaire（LPENS, Université PSL, Paris）
- arXiv：[2505.17638](https://arxiv.org/abs/2505.17638)｜v1：2025-05-23
- 發表／獎項：NeurIPS 2025 Best Paper（[NeurIPS 官方部落格](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)）；arXiv comment 寫 NeurIPS 2025 oral
- 授權：CC BY 4.0
- S2 引用數：113
- 核心直覺（畫面）：一條訓練時間軸上兩個時間點：τ_gen（開始畫出好圖）固定不動，τ_mem（開始背訓練集）隨訓練集大小 n 線性往右推；中間的「安全窗口」隨 n 變寬。拖動 n 的滑桿，窗口變大。
- 片長／先備／難度：8 分鐘；先備：E1 到 E4；難度：中（要自己跑小實驗才有曲線；PDF 首頁沒看到程式碼連結）。
- 3B1B：沒查到。

---

## 系列 2：LLM 的零件

- **這條脈絡在回答**：一個大型語言模型（LLM）從「位置怎麼編碼」到「怎麼在一張 GPU 上微調、怎麼推論得更快」，每個零件是哪篇論文發明的、背後的數學是什麼？
- **建議集數**：正集 6 集（其中 2 集略早於五年）。
- **順序與敘事鉤子**：
  - E1 RoPE：位置是一個旋轉角度。鉤子：「attention 會用，但序列一長，N×N 的表格塞不進 GPU。」
  - E2 FlashAttention：不改數學，只改搬資料的方式。鉤子：「推得動了，但 175B 參數要微調？」
  - E3 LoRA：只訓練一個低秩的修正量。鉤子：「可是凍結的底座本身就佔滿記憶體。」
  - E4 QLoRA：底座壓成 4-bit，LoRA 疊在上面。鉤子：「訓練搞定，推論還是一個字一個字吐，好慢。」
  - E5 Speculative Decoding：小模型先猜、大模型一次驗證。鉤子：「根本問題是 attention 的成本隨長度平方成長，有沒有別的架構？」
  - E6 Mamba：用會選擇性遺忘的狀態空間模型取代 attention。
- **純 Manim 適合度：中偏高**。E1（旋轉）、E3（低秩矩陣變換）、E4（常態分佈分位數）、E5（兩個機率分佈的重疊）幾何感很強；E2（記憶體階層）和 E6（狀態更新）偏系統圖，要靠方塊動畫，比較難做出 3B1B 味道。
- **和使用者背景的關聯**：使用者做過 ML，E3／E4 是他自己微調模型會用到的工具；E6 的狀態空間模型（SSM）和控制理論、RL 的狀態轉移是同一套數學，可以從機器人背景切入。
- **和 3Blue1Brown 的重疊**：3B1B Deep Learning 系列已經講過 transformer 與 attention（Chapter 5 [連結](https://www.youtube.com/watch?v=wjZofJX0v4M)、Chapter 6 [連結](https://www.youtube.com/watch?v=eMlx5fFNoYc)），也有 *Large Language Models explained briefly*（[連結](https://www.youtube.com/watch?v=LPZh9BOjkQs)）。這是先備而不是撞題：本系列每一集都是 3B1B 沒講到的「下一步」，片頭可以直接說「attention 是什麼請看 3B1B 第 6 章」。

### E1｜RoFormer: Enhanced Transformer with Rotary Position Embedding（RoPE）
- 第一作者：Jianlin Su（Zhuiyi Technology Co., Ltd., Shenzhen）
- arXiv：[2104.09864](https://arxiv.org/abs/2104.09864)｜v1：2021-04-20｜**略早於五年**
- 發表：Neurocomputing（S2 venue）
- 授權：CC BY-NC-ND 4.0（不可改作，所以圖一定要重畫）
- S2 引用數：7,370
- 核心直覺（畫面）：把 query 和 key 向量每兩維一組，看成平面上的箭頭；位置 m 的 token 就把箭頭旋轉 mθ。兩支箭頭的內積只和角度差 (m−n)θ 有關，所以 attention 分數自然只看「相對距離」。多組不同頻率的 θ 就像時鐘的秒針、分針、時針。畫面：兩支箭頭一起轉，內積數值只隨它們的距離變。
- 片長／先備／難度：7 分鐘；先備：attention 的 Q·K 內積、複數或 2D 旋轉矩陣；難度：低（程式碼 [ZhuiyiTechnology/roformer](https://github.com/ZhuiyiTechnology/roformer)）。
- 3B1B：沒查到 RoPE 專題。Chapter 6 講 attention 時沒有談位置編碼的旋轉做法（依章節標題判斷）。

### E2｜FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
- 第一作者：Tri Dao（Stanford University）
- arXiv：[2205.14135](https://arxiv.org/abs/2205.14135)｜v1：2022-05-27
- 發表：NeurIPS 2022（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：5,981
- 核心直覺（畫面）：GPU 有兩層記憶體：大而慢的 HBM、小而快的 SRAM。標準 attention 要把整張 N×N 分數表寫回 HBM 再讀出來；FlashAttention 把 Q、K、V 切成小塊搬進 SRAM，用 online softmax（邊讀邊更新目前的最大值與分母）一次算完，N×N 表從頭到尾不落地。畫面：兩層記憶體之間方塊搬來搬去，旁邊一個 HBM 讀寫次數的計數器，兩種做法對比。
- 片長／先備／難度：10 分鐘；先備：softmax、GPU 記憶體階層概念；難度：中（機制要拆成 tiling 和 online softmax 兩部分；程式碼 [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)）。
- 3B1B：只命中 Chapter 6（attention 本身），沒有 IO／記憶體的內容。

### E3｜LoRA: Low-Rank Adaptation of Large Language Models
- 第一作者：Edward J. Hu（Microsoft Corporation）
- arXiv：[2106.09685](https://arxiv.org/abs/2106.09685)｜v1：2021-06-17｜**略早於五年**
- 發表：ICLR 2022（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：26,274
- 核心直覺（畫面）：一個 d×d 的大權重矩陣凍結不動，旁邊加兩條細長矩陣 B（d×r）和 A（r×d），r 很小。用線性變換動畫顯示 ΔW = BA 只在 r 維的子空間裡伸縮，其他方向完全不動；再把可訓練參數量 2dr 和 d² 畫成兩個面積對比。
- 片長／先備／難度：7 分鐘；先備：矩陣乘法、秩（rank）；難度：低（程式碼 [microsoft/LoRA](https://github.com/microsoft/LoRA)）。
- 3B1B：沒查到 LoRA 專題；可以接 3B1B *Essence of linear algebra* 的「矩陣乘法是變換的合成」（[連結](https://www.youtube.com/watch?v=XkY2DOUCWMU)）當先備。

### E4｜QLoRA: Efficient Finetuning of Quantized LLMs
- 第一作者：Tim Dettmers（University of Washington）
- arXiv：[2305.14314](https://arxiv.org/abs/2305.14314)｜v1：2023-05-23
- 發表：NeurIPS 2023（S2 venue）
- 授權：CC BY 4.0
- S2 引用數：6,516
- 核心直覺（畫面）：模型權重大致呈常態分佈。一般量化是在數線上等距切 16 格；NF4（4-bit NormalFloat）改成依常態分佈的分位數切，讓每一格裡的機率一樣多。畫面：一條鐘形曲線，上面同時畫兩組刻度，等距刻度在尾巴浪費、分位數刻度在中間比較密。再畫梯度穿過凍結的 4-bit 底座、流進 E3 的 LoRA 小矩陣。
- 片長／先備／難度：8 分鐘；先備：E3、浮點數表示法；難度：低（程式碼 [artidoro/qlora](https://github.com/artidoro/qlora)）。
- 3B1B：沒查到量化專題（搜尋「quantization neural network」只命中不相關的影片）。

### E5｜Fast Inference from Transformers via Speculative Decoding
- 第一作者：Yaniv Leviathan（Google Research）
- arXiv：[2211.17192](https://arxiv.org/abs/2211.17192)｜v1：2022-11-30
- 發表：ICML 2023 Oral（arXiv comment）
- 授權：CC BY 4.0
- S2 引用數：2,455
- 核心直覺（畫面）：小模型先猜 γ 個 token，大模型一次平行驗證。每個猜測以 min(1, p/q) 的機率接受，被拒絕時從 max(0, p−q) 正規化後的分佈重抽。畫面：大模型的機率長條圖 p 和小模型的 q 疊在一起，重疊部分直接接受，p 多出來的部分拿去重抽，加起來剛好等於 p，所以**輸出分佈和只用大模型完全一樣**。
- 片長／先備／難度：8 分鐘；先備：自迴歸生成、機率分佈；難度：低（沒有官方程式碼，但驗證演算法可以用兩個小分佈完整模擬）。
- 3B1B：沒查到（搜尋命中的是資訊理論系列，不同主題）。

### E6｜Mamba: Linear-Time Sequence Modeling with Selective State Spaces
- 第一作者：Albert Gu（Machine Learning Department, Carnegie Mellon University）
- arXiv：[2312.00752](https://arxiv.org/abs/2312.00752)｜v1：2023-12-01
- 發表：S2 venue 只列 arXiv.org，正式會議版本本次沒查證
- 授權：CC BY 4.0
- S2 引用數：10,439
- 核心直覺（畫面）：SSM（狀態空間模型，用一個固定大小的狀態向量 h 一路累積序列資訊）像一個會衰減的記憶容器；Mamba 讓更新參數 Δ、B、C 隨輸入改變（selective），於是模型可以決定這個 token 要「記住」還是「忘掉」。畫面：一排 token 流過，狀態向量的箭頭依門控大小被拉向新輸入或保持不動；旁邊對比 attention 的 N×N 表格隨長度平方長大、SSM 狀態大小不變。
- 片長／先備／難度：11 分鐘；先備：RNN、線性遞迴；難度：中（機制有離散化、選擇性、硬體掃描三層；程式碼 [state-spaces/mamba](https://github.com/state-spaces/mamba)）。
- 3B1B：沒查到。

### 備選
- *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*｜[2210.17323](https://arxiv.org/abs/2210.17323)｜v1 2022-10-31｜Elias Frantar（IST Austria；PDF 首頁版面抽字順序混雜，單位對應待開 PDF 確認）｜ICLR 2023（PDF 首頁）｜CC BY 4.0｜S2 3,020｜直覺：逐欄量化權重，每量化一欄就用 Hessian 逆矩陣把誤差分攤到右邊還沒量化的欄，畫成誤差像水往右流。
- *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*｜[2201.11903](https://arxiv.org/abs/2201.11903)｜v1 2022-01-28｜Jason Wei（Google Research, Brain Team）｜NeurIPS 2022（S2 venue）｜CC BY 4.0｜S2 24,220｜不列正集的理由見上方。
- *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*｜[2505.06708](https://arxiv.org/abs/2505.06708)｜v1 2025-05-10｜Zihan Qiu（Qwen Team, Alibaba Group）｜NeurIPS 2025 Best Paper（NeurIPS 官方部落格）｜arXiv non-exclusive 1.0｜S2 409｜直覺：在 attention 輸出後加一個 sigmoid 門，讓每個 head 可以輸出接近 0，不必把注意力「倒」在第一個 token 上（attention sink）。
- *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*（DPO）｜[2305.18290](https://arxiv.org/abs/2305.18290)｜v1 2023-05-29｜Rafael Rafailov（Stanford University）｜NeurIPS 2023（S2 venue；獎項本次沒查證）｜CC BY 4.0｜S2 11,784｜若之後要做「對齊」系列可以當起點。3B1B 搜尋「preference optimization RLHF」沒查到。

---

## 系列 3：神經網路裡面發生什麼事

- **這條脈絡在回答**：訓練好的網路內部到底存了什麼？為什麼會突然「懂了」？一個神經元為什麼同時代表好幾個概念？不同模型最後會不會學到同一個世界？
- **建議集數**：正集 6 集（含新增 1 集）。
- **順序與敘事鉤子**：
  - E1 Grokking：現象。訓練準確率早就 100%，驗證準確率卻在很久之後才突然跳上去。鉤子：「它到底在那段時間裡學了什麼？」
  - E2 Progress measures：解剖。網路其實在用三角函數做時鐘加法。鉤子：「這個網路很乾淨，一個方向一個意思；真實的大模型不是這樣。」
  - E3 Toy Models of Superposition：特徵比維度多時，網路把它們排成正多邊形。鉤子：「這種擠在一起的幾何，會不會就是 scaling law 的來源？」
  - E4 Superposition Yields Robust Neural Scaling：loss 和模型寬度成反比，原因是向量之間的重疊。鉤子：「既然 MLP 這麼難讀，能不能換一個天生可讀的架構？」
  - E5 KAN：把邊換成可學的曲線。鉤子：「拉遠來看：不同架構、不同資料的模型，學到的表示是不是在收斂？」
  - E6 Platonic Representation Hypothesis：越大的視覺模型和語言模型，量距離的方式越像。
- **純 Manim 適合度：高**。E2 是圓上的角度相加，E3 是 2D 平面的正五邊形，E4 是高維近正交向量的重疊，E5 是 1D 曲線，都是 3B1B 最拿手的畫面。
- **和使用者背景的關聯**：ML 本行。E1／E2 的模數加法玩具模型很小，使用者可以自己訓練出曲線（RL 背景的人對「訓練動態」不陌生）。
- **和 3Blue1Brown 的重疊**：Deep Learning Chapter 7 *How might LLMs store facts*（[連結](https://www.youtube.com/watch?v=9-Jl0dxWQs8)）最後一章（約 17–21 分）就是 Superposition，講高維空間可以塞進大量近正交向量。E3、E4 要差異化：3B1B 講的是「可以塞得下」，我們講 E3 的「隨稀疏度出現相變、排成正多邊形」，以及 E4 的「重疊程度怎麼直接變成 scaling law」。

### E1｜Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets
- 第一作者：Alethea Power（OpenAI）
- arXiv：[2201.02177](https://arxiv.org/abs/2201.02177)｜v1：2022-01-06
- 發表：S2 venue 只列 arXiv.org
- 授權：arXiv non-exclusive 1.0
- S2 引用數：841
- 核心直覺（畫面）：一張 p×p 的模數加法表（a+b mod p），只給其中一部分格子訓練。log 刻度的訓練步數軸上兩條曲線：訓練準確率很快到 100%，驗證準確率長期停在亂猜，過了很久才突然跳到 100%。表格裡沒給過的格子在那一刻一起被填對。
- 片長／先備／難度：7 分鐘；先備：過擬合（overfitting）、weight decay；難度：中（要自己訓練一個小 transformer 產生曲線，CPU 可跑；程式碼 [openai/grok](https://github.com/openai/grok)）。
- 3B1B：沒查到。

### E2｜Progress measures for grokking via mechanistic interpretability
- 第一作者：Neel Nanda（PDF 註記為 Independent researcher）
- arXiv：[2301.05217](https://arxiv.org/abs/2301.05217)｜v1：2023-01-12
- 發表：ICLR 2023（PDF 首頁）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：1,091
- 核心直覺（畫面）：網路把數字 a、b 嵌成圓上的角度（幾個關鍵頻率 k 的 cos、sin），用三角恆等式把兩個角度相加，最後讀出讓 cos(w(a+b−c)) 最大的 c。畫面就是時鐘：兩支指針的角度相加，指到答案。再用論文的 progress measure 把訓練切成三段：背答案 → 電路成形 → 清掉背的部分，解釋 E1 的「突然」其實是連續的。
- 片長／先備／難度：11 分鐘；先備：E1、傅立葉轉換的直覺；難度：中（要訓練小模型並做傅立葉分析；程式碼 [progress-measures-paper](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper)）。
- 3B1B：沒查到這篇的專題；3B1B 的傅立葉轉換影片可以當先備。

### E3｜Toy Models of Superposition
- 第一作者：Nelson Elhage（Anthropic）
- arXiv：[2209.10652](https://arxiv.org/abs/2209.10652)｜v1：2022-09-21
- 發表：Transformer Circuits Thread（[文章頁](https://transformer-circuits.pub/2022/toy_model/index.html)，arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：1,188
- 核心直覺（畫面）：把 5 個特徵塞進 2 維空間。特徵很常出現時，網路只存 2 個、彼此正交；特徵越稀疏，網路越願意讓它們重疊，箭頭突然重新排成正五邊形（相變）。畫面：2D 平面上 5 支箭頭，拖動「稀疏度」滑桿，看它們跳成多邊形；再延伸到 3D 的正多面體。
- 片長／先備／難度：10 分鐘；先備：內積、ReLU；難度：低（玩具模型幾十行就能訓練）。
- 3B1B：**部分撞題**，Deep Learning Chapter 7 的 Superposition 章節。差異化見系列說明。

### E4｜Superposition Yields Robust Neural Scaling（**新增**）
- 第一作者：Yizhou Liu（Massachusetts Institute of Technology）
- arXiv：[2505.10465](https://arxiv.org/abs/2505.10465)｜v1：2025-05-15
- 發表／獎項：NeurIPS 2025 Best Paper Runner-up（arXiv comment；[NeurIPS 官方部落格](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)）
- 授權：CC BY 4.0
- S2 引用數：37（得獎才一年，引用數還少）
- 核心直覺（畫面）：沿用 E3 的玩具模型，用 weight decay 控制重疊的強弱。強重疊時，n 個特徵向量擠在 m 維裡，任兩支的內積平方平均大約是 1/m，所以 loss 跟著 1/m 下降。畫面：維度 m 一路變大，箭頭越來越接近正交，旁邊一張 log-log 圖畫出斜率 −1 的直線，再疊上論文說的開源 LLM 與 Chinchilla 數據。
- 片長／先備／難度：9 分鐘；先備：E3、scaling law（模型越大 loss 越低，呈冪次關係）；難度：中（要重跑玩具實驗；程式碼 [liuyz0/SuperpositionScaling](https://github.com/liuyz0/SuperpositionScaling)）。
- 3B1B：同 E3，Chapter 7 談過 superposition，但沒談 scaling law。

### E5｜KAN: Kolmogorov-Arnold Networks
- 第一作者：Ziming Liu（Massachusetts Institute of Technology；NSF Institute for AI and Fundamental Interactions）
- arXiv：[2404.19756](https://arxiv.org/abs/2404.19756)｜v1：2024-04-30
- 發表：ICLR 2025（arXiv comment）
- 授權：CC BY 4.0
- S2 引用數：2,418
- 核心直覺（畫面）：MLP 是「節點上固定的激活函數、邊上是一個數字」；KAN 反過來，每條邊換成一條可學的 1D spline 曲線，節點只做加總。畫面：網路圖的每條邊上長出一條小曲線，訓練時曲線變形；剪枝之後，剩下的曲線長得像 sin、exp、x²，可以直接讀出公式。
- 片長／先備／難度：9 分鐘；先備：MLP、spline（分段多項式曲線）；難度：低（程式碼 [KindXiaoming/pykan](https://github.com/KindXiaoming/pykan)，小例子 CPU 可跑）。
- 3B1B：沒查到。

### E6｜The Platonic Representation Hypothesis
- 第一作者：Minyoung Huh（MIT）
- arXiv：[2405.07987](https://arxiv.org/abs/2405.07987)｜v1：2024-05-13
- 發表：ICML 2024（S2 venue）
- 授權：CC BY 4.0
- S2 引用數：487
- 核心直覺（畫面）：同一批資料分別丟給一個視覺模型和一個語言模型，各自得到一團嵌入點雲。對每個點找 k 個最近鄰居，比較兩邊鄰居重疊多少（mutual nearest neighbors）。畫面：左右兩團點雲，同一筆資料用細線相連；模型越大，兩邊的鄰居圈越一致，細線越不交叉。
- 片長／先備／難度：8 分鐘；先備：embedding（把資料變成向量）、kNN；難度：中（要用公開模型抽特徵才有真實數據；程式碼 [minyoungg/platonic-rep](https://github.com/minyoungg/platonic-rep)）。
- 3B1B：沒查到專題；Chapter 5 講過 embedding 的方向有意義，可當先備。

---

## 系列 4：3D 重建：從光線到點雲

- **這條脈絡在回答**：給一堆照片，怎麼還原出能任意轉視角看的 3D 場景？這五年的答案怎麼從「神經網路慢慢擬合」一路走到「一個網路一次輸出」，最後連會動的場景也能重建？
- **建議集數**：前傳 1 集＋正集 6 集（含新增 1 集）。
- **順序與敘事鉤子**（為了敘事，把 Instant-NGP 排在 Mip-NeRF 360 前面，和發表時間順序相反）：
  - 前傳 NeRF：從相機射一條光線，沿線取樣，MLP 回傳密度和顏色，積分成一個像素。鉤子：「一個場景要訓練一天以上。」
  - E1 Instant-NGP：記憶交給多解析度 hash 表，小 MLP 只負責解碼，訓練變成秒級。鉤子：「快了，但戶外無限遠的場景還是糊的。」
  - E2 Mip-NeRF 360：把無限大的空間壓進一顆球、光線改成錐台。鉤子：「品質最好，但渲染一張要十幾秒（3DGS 論文圖 1 標它 0.071 fps）。能不能不要神經網路？」
  - E3 3D Gaussian Splatting：場景直接是一堆 3D 高斯橢球，即時渲染。鉤子：「但前提是先用 COLMAP（從多張照片反推相機位置與稀疏 3D 點的開源工具）算好相機位姿；沒有相機參數怎麼辦？」
  - E4 DUSt3R：直接回歸每個像素的 3D 點，相機參數反推出來。鉤子：「一次只吃兩張，多張要另外做全域對齊；能不能一次吃幾百張？」
  - E5 VGGT：一個 feed-forward transformer 一次輸出全部。鉤子：「世界不是靜止的。」
  - E6 D4RT：動態場景的 4D 重建。
- **純 Manim 適合度：中偏高**。機制本身很幾何（光線、格子、hash、橢圓投影、座標系對齊），2D 簡化版完全可以純 Manim 畫；但「重建結果長怎樣」需要真實渲染畫面，純 Manim 做不出來，要用公開程式碼跑出結果再當素材，或只用 2D 玩具版示意。
- **和使用者背景的關聯**：**最強**。使用者做過 3D Gaussian Splatting，E3 是他的本行，E1／E2 是 3DGS 論文直接比較的對象，講起來最有說服力，也最容易拿自己的實驗當素材。
- **和 3Blue1Brown 的重疊**：搜尋「neural radiance fields NeRF」「gaussian splatting」「3D reconstruction camera」都沒有同主題影片。只命中 *A pretty reason why Gaussian + Gaussian = Gaussian*（[連結](https://www.youtube.com/watch?v=d_qvLDhkg00)）與 *Quaternions and 3d rotation*（[連結](https://www.youtube.com/watch?v=zjMuIxRvygQ)），這兩支是 E3 的好先備（3DGS 用四元數表示橢球旋轉），不是撞題。**這是 7 個系列裡和 3B1B 重疊最少的。**

### 前傳｜NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis
- 第一作者：Ben Mildenhall（UC Berkeley）
- arXiv：[2003.08934](https://arxiv.org/abs/2003.08934)｜v1：2020-03-19｜**前傳（早於五年）**
- 發表：ECCV 2020 oral（arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：1,641（**這個數字明顯偏低**，NeRF 是這領域被引用最多的論文之一，推測 S2 把 arXiv 版和期刊版拆成不同紀錄；只供參考）
- 核心直覺（畫面）：相機射出一條光線，沿線取樣幾十個點，每個點問 MLP「這裡多不透明、什麼顏色」，再沿著光線把顏色依透明度加權累加成一個像素。
- 片長／先備／難度：8 分鐘；先備：MLP、相機模型；難度：低。
- 3B1B：沒查到。

### E1｜Instant Neural Graphics Primitives with a Multiresolution Hash Encoding（Instant-NGP）
- 第一作者：Thomas Müller（NVIDIA, Switzerland）
- arXiv：[2201.05989](https://arxiv.org/abs/2201.05989)｜v1：2022-01-16
- 發表／獎項：ACM Transactions on Graphics 41(4)（SIGGRAPH 2022，arXiv journal_ref）；SIGGRAPH 2022 Technical Paper Best in Show Award（[ACM SIGGRAPH History Archives](https://history.siggraph.org/award-type/technical-paper-and-communication-awards/technical-paper-best-in-show-award)）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：6,683
- 核心直覺（畫面）：2D 簡化版：同一張圖上疊 L 層格子，從粗到細。每個格點的特徵向量不直接存在格點上，而是用一個空間 hash 函數對應到固定大小 T 的表格；細的層格點比表格多，一定會撞號。查詢一個點時，在每一層找它周圍 4 個格點、雙線性內插特徵，各層串起來餵給很小的 MLP。撞號的兩個格點，梯度大的那個（靠近物體表面）會贏，網路自己學會處理衝突。畫面：格點用彩色線連到右邊的表格，撞號時兩條線打到同一格、用線的粗細表示梯度大小。
- 片長／先備／難度：8 分鐘；先備：前傳 NeRF（可在片頭 1 分鐘帶過）、hash table、雙線性內插；難度：低（機制全部能用 2D 格子畫；論文 gigapixel 影像擬合那個任務可以用 PyTorch 小程式重現；官方程式碼 [NVlabs/instant-ngp](https://github.com/NVlabs/instant-ngp)，授權是 NVIDIA Source Code License，僅限非商用，素材要自己寫程式產生）。
- 3B1B：沒查到（搜尋「hash table」「neural radiance fields NeRF」都沒有同主題）。

### E2｜Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields
- 第一作者：Jonathan T. Barron（Google Research）
- arXiv：[2111.12077](https://arxiv.org/abs/2111.12077)｜v1：2021-11-23
- 發表：CVPR 2022（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：3,116
- 核心直覺（畫面）：無界場景的 contraction：半徑 1 以內的點不動，外面的點映射到 2 − 1/‖x‖ 的殼裡，整個無限大的空間被收進半徑 2 的球。畫面：一張無限延伸的格線被壓進球裡，越遠的格線擠得越密。第二個畫面：光線不再是一條線，而是一個越來越寬的錐台（conical frustum），一個像素看到的是一個區域而不是一個點，所以遠處不會鋸齒。
- 片長／先備／難度：10 分鐘；先備：前傳 NeRF；難度：中（論文有三個貢獻：contraction、proposal 網路蒸餾、distortion 正則，要挑重點講；程式碼 [google-research/multinerf](https://github.com/google-research/multinerf)）。
- 3B1B：沒查到。

### E3｜3D Gaussian Splatting for Real-Time Radiance Field Rendering
- 第一作者：Bernhard Kerbl（Inria, Université Côte d'Azur）
- arXiv：[2308.04079](https://arxiv.org/abs/2308.04079)｜v1：2023-08-08
- 發表／獎項：ACM Transactions on Graphics 42(4)（SIGGRAPH 2023，arXiv journal_ref）；SIGGRAPH 2023 Technical Paper Best in Show Award（ACM SIGGRAPH History Archives，同上連結）
- 授權：CC BY 4.0（可以直接用論文原圖，標出處）
- S2 引用數：11,740
- 核心直覺（畫面）：場景就是幾百萬顆 3D 高斯橢球，每顆有位置、協方差（＝旋轉 × 縮放）、不透明度、球諧函數顏色。投影到螢幕上變成 2D 橢圓，依深度排序後一層層 α-blending。訓練時，太大的橢圓分裂成兩個、覆蓋不足的地方複製一個（adaptive density control）。2D 簡化版畫面：一堆半透明橢圓疊出一張圖，梯度下降一邊調形狀一邊分裂複製，最後拼出目標圖。
- 片長／先備／難度：10 分鐘；先備：E1、E2 的痛點、高斯分佈的協方差；難度：低到中（2D 版純 Manim；3D 結果畫面用官方程式碼 [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) 跑，使用者本來就熟）。
- 3B1B：沒有同主題；高斯相加、四元數兩支是先備。

### E4｜DUSt3R: Geometric 3D Vision Made Easy
- 第一作者：Shuzhe Wang（Aalto University；共同作者來自 Naver Labs Europe）
- arXiv：[2312.14132](https://arxiv.org/abs/2312.14132)｜v1：2023-12-21
- 發表：CVPR 2024（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：2,232
- 核心直覺（畫面）：傳統做法要先求相機內外參數，才能三角化對應點。DUSt3R 反過來，網路直接輸出兩張 pointmap（每個像素對應的 3D 座標，兩張都表示在第一台相機的座標系裡），相機焦距、相對位姿、對應點都從 pointmap 反推出來。畫面：兩張照片的像素格子各自「升起」成點雲，第二團點雲被放進第一台相機的座標系後疊合。
- 片長／先備／難度：9 分鐘；先備：針孔相機模型、三角化；難度：中（真實點雲素材要跑模型；程式碼 [naver/dust3r](https://github.com/naver/dust3r)）。
- 3B1B：沒查到。

### E5｜VGGT: Visual Geometry Grounded Transformer
- 第一作者：Jianyuan Wang（Visual Geometry Group, University of Oxford；Meta AI）
- arXiv：[2503.11651](https://arxiv.org/abs/2503.11651)｜v1：2025-03-14
- 發表／獎項：CVPR 2025 Best Paper（[CVPR 2025 官網](https://cvpr.thecvf.com/Conferences/2025/BestPapersDemos)；arXiv comment 寫 CVPR 2025）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：2,272
- 核心直覺（畫面）：一個 feed-forward transformer 吃 1 張到幾百張圖，一次輸出相機參數、深度圖、pointmap、3D 追蹤點，不到一秒。架構上，attention 交替在「每張圖自己內部」和「所有圖之間」切換。畫面：一排影像的 token，注意力的連線一下只在同一張圖裡、一下跨所有圖；旁邊對比傳統 SfM 加 bundle adjustment 的迭代迴圈。
- 片長／先備／難度：9 分鐘；先備：E4、transformer；難度：中（結果素材要跑模型；程式碼 [facebookresearch/vggt](https://github.com/facebookresearch/vggt)）。
- 3B1B：沒查到。

### E6｜Efficiently Reconstructing Dynamic Scenes One D4RT at a Time（**新增**）
- 第一作者：Chuhan Zhang（Google DeepMind；共同作者另有 University College London、University of Oxford）
- arXiv：[2512.08924](https://arxiv.org/abs/2512.08924)｜v1：2025-12-09
- 發表／獎項：CVPR 2026 Best Paper（[CVPR 2026 官網](https://cvpr.thecvf.com/Conferences/2026/News/Best_Papers)）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：85
- 核心直覺（畫面）：一個 transformer 從一段影片同時推出深度、時空對應與相機參數。關鍵是解碼介面：不幫每一幀都解出整張稠密輸出，而是讓模型回答「某個點在某個時間的 3D 位置在哪」這種單點查詢，所以又輕又能擴展。畫面：一疊影片幀排在時間軸上，任選一個像素拋出一條查詢線，答案是一條在 3D 空間裡移動的軌跡。**查詢的確切參數格式只讀了摘要，錄製前要精讀方法章節。**
- 片長／先備／難度：9 分鐘；先備：E5；難度：高（[專案頁](https://d4rt-paper.github.io/)沒看到官方程式碼連結，結果素材只能引用專案頁影片或自己畫示意）。
- 3B1B：沒查到。

---

## 系列 5：機器人與決策

- **這條脈絡在回答**：機器人怎麼從「強化學習自己試錯」走到「看人示範學」，再走到「吃下網路常識的通用機器人模型」？
- **建議集數**：正集 6 集（其中 1 集略早於五年）。
- **順序與敘事鉤子**：
  - E1 Decision Transformer：RL 變成序列預測，告訴模型「我要拿幾分」它就照做。鉤子：「這是背資料；能不能讓 agent 在腦中想像未來？」
  - E2 DreamerV3：學一個世界模型，在想像中練習，一組超參數打 150 多種任務。鉤子：「模擬器裡很好用，但真實手臂的資料又少又貴，怎麼辦？」
  - E3 ACT／ALOHA：低成本雙臂硬體＋一次預測一整段動作。鉤子：「同一件事人有好幾種做法，回歸會把它們平均成一個錯誤的動作。」
  - E4 Diffusion Policy：用擴散模型產生動作，能保留多種做法。鉤子：「都是從零學；能不能把網路上的語言與影像常識接進來？」
  - E5 RT-2：把動作變成文字 token，讓視覺語言模型直接輸出。鉤子：「離散 token 對精細動作太粗了。」
  - E6 π0：視覺語言模型＋flow matching 產生連續動作。
- **純 Manim 適合度：中**。E1（token 序列）、E3（重疊的動作片段平均）、E4（2D 多模態軌跡）、E5（動作離散化）能畫成幾何；但機器人的成果需要真實影片，純 Manim 做不出來，只能引用論文專案頁影片（要注意授權）或用 2D 示意。
- **和使用者背景的關聯**：使用者做過 RL 與機器人，E1／E2 是 RL 的延伸，E3／E4／E6 是他可能實際動手用的模仿學習工具。E4 接系列 1 的擴散、E6 接系列 1 的 Flow Matching，可以跨系列導流。
- **和 3Blue1Brown 的重疊**：搜尋「reinforcement learning」「world models」「robot learning」都沒有同主題影片（只命中通用的 LLM、神經網路入門影片）。

### E1｜Decision Transformer: Reinforcement Learning via Sequence Modeling
- 第一作者：Lili Chen（UC Berkeley）
- arXiv：[2106.01345](https://arxiv.org/abs/2106.01345)｜v1：2021-06-02｜**略早於五年**
- 發表：NeurIPS 2021（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：2,677
- 核心直覺（畫面）：把一條軌跡寫成 token 序列（剩餘回報 return-to-go、狀態、動作）交錯排列，用 GPT 那種因果 transformer 預測下一個動作。推論時把「我想拿到的總分」放在第一格當提示。畫面：token 排成一列，第一格寫 90 分，模型往後吐出動作；改成 30 分，行為跟著變差。
- 片長／先備／難度：7 分鐘；先備：MDP（狀態、動作、回報）、GPT 的自迴歸；難度：低（程式碼 [kzl/decision-transformer](https://github.com/kzl/decision-transformer)）。
- 3B1B：沒查到。

### E2｜Mastering Diverse Domains through World Models（DreamerV3）
- 第一作者：Danijar Hafner（Google DeepMind；University of Toronto）
- arXiv：[2301.04104](https://arxiv.org/abs/2301.04104)｜v1：2023-01-10
- 發表：Nature 640, 2025，正式版標題 *Mastering diverse control tasks through world models*（[DOI](https://doi.org/10.1038/s41586-025-08744-2)）
- 授權：CC BY 4.0（arXiv 版）
- S2 引用數：1,637
- 核心直覺（畫面）：世界模型把觀測壓成 latent，actor 和 critic 完全在想像出來的 latent 軌跡裡練習。讓一組超參數適用所有任務的關鍵之一是 symlog 轉換：把 1 到 10⁴ 不同尺度的回報壓到同一個範圍。畫面：symlog 曲線把散得很開的數值壓攏；一棵從目前 latent 往外分岔的想像軌跡樹。
- 片長／先備／難度：11 分鐘；先備：E1、actor-critic；難度：中（技巧很多，要挑 2–3 個講；程式碼 [danijar/dreamerv3](https://github.com/danijar/dreamerv3)）。
- 3B1B：沒查到。

### E3｜Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware（ACT／ALOHA）
- 第一作者：Tony Z. Zhao（Stanford University）
- arXiv：[2304.13705](https://arxiv.org/abs/2304.13705)｜v1：2023-04-23
- 發表：RSS 2023（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：3,059
- 核心直覺（畫面）：ACT（Action Chunking with Transformers）一次預測未來 k 步動作，決策次數從 T 變 T/k，誤差累積少很多；每一步都會有好幾個重疊的 chunk 對同一時刻給出預測，用指數加權平均（temporal ensembling）融合成平滑動作。畫面：時間軸上好幾條互相重疊的動作片段，加權平均後變成一條平滑曲線。
- 片長／先備／難度：8 分鐘；先備：模仿學習、CVAE（條件變分自編碼器）概念；難度：低（核心是時間軸動畫；程式碼 [tonyzhaozh/act](https://github.com/tonyzhaozh/act)）。
- 3B1B：沒查到。

### E4｜Diffusion Policy: Visuomotor Policy Learning via Action Diffusion
- 第一作者：Cheng Chi（Columbia University，依 PDF 摘要中的論文網址 diffusion-policy.cs.columbia.edu 判斷；PDF 抽字沒抽到單位標號）
- arXiv：[2303.04137](https://arxiv.org/abs/2303.04137)｜v1：2023-03-07
- 發表：RSS 2023，arXiv 現行版是期刊延伸版（arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：5,321
- 核心直覺（畫面）：2D 地圖上一個障礙物，示範資料裡有人從左邊繞、有人從右邊繞。MSE 回歸會把兩種平均成「直直撞上去」；Diffusion Policy 從雜訊出發沿著學到的梯度場去噪，每次會收斂到其中一條路線。畫面：雜訊點群分成兩股，各自流向左右兩條示範路線。
- 片長／先備／難度：9 分鐘；先備：系列 1 前傳 DDPM、E3；難度：低（多模態示意可以用 2D 玩具資料完整算出來；程式碼 [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy)）。
- 3B1B：沒查到專題（擴散部分見系列 1 的 Welch Labs 客座影片）。

### E5｜RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control
- 第一作者：Anthony Brohan（Google DeepMind；作者依字母排序）
- arXiv：[2307.15818](https://arxiv.org/abs/2307.15818)｜v1：2023-07-28
- 發表：CoRL 2023（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：5,294
- 核心直覺（畫面）：把機器人的每一維動作（位移、旋轉、夾爪）各切成 256 格，動作就變成一串數字 token，和文字一起讓視覺語言模型輸出（和網路資料一起 co-fine-tune）。畫面：一條連續的手臂軌跡被切成格子、變成數字串，接在一句文字回答後面。
- 片長／先備／難度：7 分鐘；先備：E3、VLM（看圖說話的語言模型）；難度：中（沒有公開程式碼與權重，只有[專案頁](https://robotics-transformer2.github.io/)，結果只能引用）。
- 3B1B：沒查到。

### E6｜π0: A Vision-Language-Action Flow Model for General Robot Control
- 第一作者：Kevin Black（Physical Intelligence）
- arXiv：[2410.24164](https://arxiv.org/abs/2410.24164)｜v1：2024-10-31
- 發表：RSS 2025（arXiv comment）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：3,753
- 核心直覺（畫面）：視覺語言模型旁邊接一個 action expert，用系列 1 E4 的 flow matching 產生一整段連續動作（action chunk，接 E3）。畫面：VLM 的 token 旁邊一個小 transformer，一段雜訊動作沿著向量場走幾步，流成一條平滑的手臂軌跡；對比 E5 離散格子的鋸齒狀軌跡。
- 片長／先備／難度：9 分鐘；先備：系列 1 E4、E3、E5；難度：中（程式碼與權重 [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)，但實跑需要 GPU）。
- 3B1B：沒查到。

### 備選
- *1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities*｜[2503.14858](https://arxiv.org/abs/2503.14858)｜v1 2025-03-19｜Kevin Wang（Princeton University）｜NeurIPS 2025 Best Paper（arXiv comment 與 NeurIPS 官方部落格）｜CC BY 4.0｜S2 52｜直覺：RL 網路一般只有 2–5 層，這篇用自監督的 contrastive RL 把深度推到 1024 層，到某個深度後 agent 突然學會新的抵達目標行為。系列做完後可以當「RL 的 scaling」番外。

---

## 系列 6：視覺基礎模型

- **這條脈絡在回答**：一個「什麼圖都看得懂」的視覺模型要怎麼訓練？用文字配對、遮住重建、還是自己教自己？
- **建議集數**：前傳 1 集＋正集 5 集（其中 1 集略早於五年）。
- **順序與敘事鉤子**：
  - 前傳 ViT：圖切成 16×16 的 patch 當 token。鉤子：「架構有了，要用什麼當監督訊號？」
  - E1 CLIP：用網路上的圖文配對，在同一個空間裡讓配對的圖和字靠近。鉤子：「不要文字也行嗎？」
  - E2 MAE：遮掉 75% 的 patch 叫它補回來。鉤子：「大家都在換 transformer，CNN 真的輸了嗎？」
  - E3 ConvNeXt：把 ResNet 一步步改成 transformer 的樣子，CNN 一樣強。鉤子：「回到訓練方法：自監督能不能產生一套『什麼任務都能直接用』的特徵？」
  - E4 DINOv2：自蒸餾＋大規模策展資料。鉤子：「特徵有了，能不能直接回答『這個物體的邊界在哪』？」
  - E5 Segment Anything：點一下就切出物體。
- **純 Manim 適合度：中**。E1（N×N 相似度矩陣、球面上的點配對）、E2（格子遮罩）、E3（卷積核大小）可以畫；但「特徵好不好」最終要看真實影像結果，純 Manim 只能示意。
- **和使用者背景的關聯**：DINOv2／SAM 是機器人感知與 3D 重建的常用前端（例如 DUSt3R、VGGT 一類模型都建立在 ViT 骨幹上），可以接系列 4、系列 5。
- **和 3Blue1Brown 的重疊**：CLIP 撞題，Welch Labs 客座影片有 CLIP 與 Shared Embedding Space 兩章。卷積有 3B1B 的 *But what is a convolution?*（[連結](https://www.youtube.com/watch?v=KuXjwB4LzSA)），是 E3 的先備。其他沒查到。

### 前傳｜An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale（ViT，**新增前傳**）
- 第一作者：Alexey Dosovitskiy（Google Research, Brain Team）
- arXiv：[2010.11929](https://arxiv.org/abs/2010.11929)｜v1：2020-10-22｜**前傳（早於五年）**
- 發表：ICLR 2021（PDF 首頁）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：75,288
- 核心直覺（畫面）：一張圖切成 16×16 的方塊，每塊攤平成一個向量，排成一列 token，加上位置編碼進 transformer。
- 片長／先備／難度：6 分鐘；先備：transformer；難度：低。
- 3B1B：沒查到 ViT 專題。

### E1｜Learning Transferable Visual Models From Natural Language Supervision（CLIP）
- 第一作者：Alec Radford（OpenAI）
- arXiv：[2103.00020](https://arxiv.org/abs/2103.00020)｜v1：2021-02-26｜**略早於五年**
- 發表：ICML 2021（S2 venue）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：60,845
- 核心直覺（畫面）：一個 batch 有 N 張圖和 N 句描述，兩個編碼器各自把它們變成單位向量，算出 N×N 的相似度矩陣；訓練讓對角線變亮、其他格子變暗（contrastive，對比式學習）。zero-shot 分類：把每個類別寫成「a photo of a {狗}」當分類器。畫面：熱圖的對角線慢慢亮起；單位球面上圖點和字點兩兩靠攏。
- 片長／先備／難度：8 分鐘；先備：ViT、內積與 softmax；難度：低（程式碼 [openai/CLIP](https://github.com/openai/CLIP)）。
- 3B1B：**撞題**，Welch Labs 客座影片的 CLIP 與 Shared Embedding Space 章節。差異化：我們把重點放在對比式 loss 的對稱 cross-entropy 推導，以及為什麼 batch 越大越好。

### E2｜Masked Autoencoders Are Scalable Vision Learners（MAE）
- 第一作者：Kaiming He（Facebook AI Research (FAIR)）
- arXiv：[2111.06377](https://arxiv.org/abs/2111.06377)｜v1：2021-11-11
- 發表：CVPR 2022（S2 venue）
- 授權：CC BY 4.0
- S2 引用數：13,805
- 核心直覺（畫面）：遮掉 75% 的 patch；encoder 只看剩下 25% 的可見 patch（不放遮罩 token，所以計算量大減），再由一個輕量 decoder 補回被遮的像素。畫面：格子四分之三變黑，encoder 方塊只吞下彩色的那四分之一，decoder 把整張圖補回來。
- 片長／先備／難度：7 分鐘；先備：ViT、autoencoder；難度：低（程式碼 [facebookresearch/mae](https://github.com/facebookresearch/mae)）。
- 3B1B：沒查到專題。

### E3｜A ConvNet for the 2020s（ConvNeXt）
- 第一作者：Zhuang Liu（Facebook AI Research (FAIR)；UC Berkeley）
- arXiv：[2201.03545](https://arxiv.org/abs/2201.03545)｜v1：2022-01-10
- 發表：CVPR 2022（arXiv comment）
- 授權：CC BY 4.0
- S2 引用數：10,323
- 核心直覺（畫面）：從 ResNet-50 出發，一步步套用 Swin Transformer 的設計（stage 比例、patchify stem、depthwise 卷積、inverted bottleneck、7×7 大卷積核、GELU、LayerNorm 等），每一步都標出 ImageNet 準確率的變化。畫面：一道往上爬的階梯，每一階是一個改動；中間插一段卷積核從 3×3 放大到 7×7 時感受野擴大的動畫。
- 片長／先備／難度：8 分鐘；先備：卷積、ResNet；難度：低（數字都在論文裡，不用實跑；程式碼 [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)）。
- 3B1B：沒有 ConvNeXt 專題；*But what is a convolution?* 是先備。

### E4｜DINOv2: Learning Robust Visual Features without Supervision
- 第一作者：Maxime Oquab（Meta AI Research）
- arXiv：[2304.07193](https://arxiv.org/abs/2304.07193)｜v1：2023-04-14
- 發表：Transactions on Machine Learning Research（TMLR）01/2024（PDF 首頁）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：12,470
- 核心直覺（畫面）：同一張圖切出大小不同的幾個 crop，student 網路和 teacher 網路（teacher 是 student 權重的移動平均）要對所有 crop 輸出一致的機率分佈；再配上自動策展的大規模資料。畫面：兩個 crop 的輸出長條圖慢慢對齊。結果畫面：把 patch 特徵做 PCA 上色，同一類物體的同一部位自動變成同一個顏色（這個要實跑模型才有）。
- 片長／先備／難度：9 分鐘；先備：E1、E2、知識蒸餾；難度：中（結果素材要跑模型；程式碼 [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)）。
- 3B1B：沒查到（搜尋「self-supervised learning masked」只命中 Chapter 5）。

### E5｜Segment Anything（SAM）
- 第一作者：Alexander Kirillov（Meta AI Research, FAIR）
- arXiv：[2304.02643](https://arxiv.org/abs/2304.02643)｜v1：2023-04-05
- 發表／獎項：ICCV 2023（S2 venue）；ICCV 2023 Best Paper Honorable Mention（[IEEE TCPAMI ICCV Paper Awards](https://tc.computer.org/tcpami/awards/iccv-paper-awards/)）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：17,137
- 核心直覺（畫面）：image encoder 只對整張圖跑一次；使用者給的提示（一個點、一個框）編碼後，交給很輕的 mask decoder 即時輸出 3 個候選遮罩，處理「點在襯衫上，你要的是襯衫、人、還是整群人」的歧義。畫面：點一下，三層由小到大的巢狀遮罩依序亮起。再用一段帶過 data engine：人工標 → 半自動 → 全自動，最後 11 億個遮罩。
- 片長／先備／難度：8 分鐘；先備：ViT、E2；難度：中（遮罩結果要跑模型；程式碼 [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything)）。
- 3B1B：沒查到。

---

## 系列 7：演算法與系統（非 ML）

- **這條脈絡在回答**：教科書裡那些「大一就學過、早就被證明最好」的演算法（Dijkstra、最大流、hash table、矩陣乘法、排序），這五年是怎麼被打破的？
- **建議集數**：正集 6 集。
- **順序與敘事鉤子**（從排序開始、以排序結束）：
  - E1 Breaking the Sorting Barrier：Dijkstra 不是最優的，因為它等於在排序。鉤子：「那邊的權重可以是負的時候呢？」
  - E2 Negative-Weight SSSP：用「高度」重新加權，把負邊變成非負。鉤子：「最短路是最大流的特例；最大流能不能也做到近線性？」
  - E3 Max Flow in Almost-Linear Time：沿著一個個環推流。鉤子：「圖論之外，最基本的資料結構 hash table 也有 40 年的猜想被推翻。」
  - E4 Open Addressing Without Reordering：不搬動元素，也能讓搜尋變快。鉤子：「這些都是人想出來的；如果讓 AI 自己找演算法呢？」
  - E5 AlphaTensor：把矩陣乘法變成一個拆張量的遊戲。鉤子：「它還能找到更快的……排序。」
  - E6 AlphaDev：在組合語言層級找到更短的小排序程式，已經併進 LLVM。
- **純 Manim 適合度：高（畫面）／但講解難度高**。圖、邊、權重、流量、陣列、探測序列都是 Manim 的原生素材；難的是 E1–E3 的演算法本身很深，一集只能講核心想法，證明細節要大量省略。
- **和使用者背景的關聯**：資工系必修的演算法與資料結構直接延伸，觀眾範圍最廣；和 ML 背景關聯較弱，只有 E5／E6 用到 RL（AlphaZero 式的搜尋），可以接使用者的 RL 經驗。
- **和 3Blue1Brown 的重疊**：搜尋「shortest path Dijkstra」「maximum flow」「hash table」「sorting algorithm」都沒有同主題影片。命中的 *Matrix multiplication as composition*（[連結](https://www.youtube.com/watch?v=XkY2DOUCWMU)）是 E5 的先備；*How secure is 256 bit security?*（[連結](https://www.youtube.com/watch?v=S9JGmA5_unY)）和 *But what is quantum computing? (Grover's Algorithm)*（[連結](https://www.youtube.com/watch?v=RQWpF2Gb-gU)）是搜尋時命中的不同主題，列出來表示查過。

### E1｜Breaking the Sorting Barrier for Directed Single-Source Shortest Paths
- 第一作者：Ran Duan（Tsinghua University）
- arXiv：[2504.17033](https://arxiv.org/abs/2504.17033)｜v1：2025-04-23
- 發表／獎項：STOC 2025 Best Paper（[清華 IIIS 新聞](https://iiis.tsinghua.edu.cn/en/info/1018/2438.htm)；[STOC 2025 議程](https://acm-stoc.org/stoc2025/toc.html)列在 Best Papers 場次）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：52
- 核心直覺（畫面）：Dijkstra 每次從優先佇列拿出最近的點，等於把所有點依距離排好序，所以卡在 n log n（排序屏障）。新方法的想法是縮小 frontier（待處理的邊界點集合）：先從 frontier 跑 k 步 Bellman-Ford 式的鬆弛，大部分點就完成了；只有「底下掛著很大最短路徑樹」的少數點（pivots）需要繼續處理，再用分治遞迴，不必做完整排序，得到 O(m log^{2/3} n)。畫面：Dijkstra 的波前一個一個點往外擴；新方法一次推進一整段距離區間，只有少數亮起的 pivot 被排序。
- 片長／先備／難度：12 分鐘；先備：Dijkstra、Bellman-Ford、比較排序下界；難度：高（演算法本身難，要大幅簡化；沒有官方程式碼）。
- 3B1B：沒查到。

### E2｜Negative-Weight Single-Source Shortest Paths in Near-linear Time
- 第一作者：Aaron Bernstein（Rutgers University）
- arXiv：[2203.03456](https://arxiv.org/abs/2203.03456)｜v1：2022-03-07
- 發表／獎項：FOCS 2022 Best Paper（與 E3 並列，[FOCS 2022 官網](https://focs2022.eecs.berkeley.edu/awards.html)）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：81
- 核心直覺（畫面）：負權重讓 Dijkstra 失效。解法是給每個頂點一個「高度」φ（price function），把邊權重改成 w(u,v) + φ(u) − φ(v)；任何路徑的總長只差頭尾高度差，所以最短路徑不變，但可以讓所有邊都變成非負。畫面：頂點像山坡上的點升高降低，原本往下的負邊變成平的或往上的。摘要強調這個演算法只用簡單的圖分解和基本組合工具；遞迴消除負邊的細節（low-diameter decomposition）錄製前要精讀方法章節。
- 片長／先備／難度：11 分鐘；先備：E1、Bellman-Ford；難度：高（沒有官方程式碼）。
- 3B1B：沒查到。

### E3｜Maximum Flow and Minimum-Cost Flow in Almost-Linear Time
- 第一作者：Li Chen（Georgia Tech）
- arXiv：[2203.00671](https://arxiv.org/abs/2203.00671)｜v1：2022-03-01
- 發表／獎項：FOCS 2022 Best Paper（與 E2 並列，同上連結）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：413
- 核心直覺（畫面）：用 interior point method（內點法，在可行區域內部一步步逼近最佳解）解最大流；每一步要做的事是找一個近似的「最小比例環」（min-ratio cycle），沿著這個環推一點流；新的動態圖資料結構讓每一步只要攤銷 m^{o(1)} 的時間。畫面：網路圖上一個環亮起，流量沿環推動，每條邊的容量條跟著變；barrier（勢能障壁）讓流量不會貼到容量上限。
- 片長／先備／難度：12 分鐘；先備：最大流、線性規劃的直覺；難度：高（動態資料結構幾乎只能帶過；沒有官方程式碼）。
- 3B1B：沒查到（搜尋「maximum flow」命中的是散度與旋度、黎曼猜想，不同主題）。

### E4｜Optimal Bounds for Open Addressing Without Reordering
- 第一作者：Martín Farach-Colton（NYU）
- arXiv：[2501.02305](https://arxiv.org/abs/2501.02305)｜v1：2025-01-04
- 發表：FOCS 2024（S2 venue 與年份）
- 授權：arXiv non-exclusive 1.0
- S2 引用數：13
- 核心直覺（畫面）：open addressing（開放定址，碰撞時沿著探測序列找下一個空格的 hash table）在不搬動已插入元素的前提下，傳統的均勻探測平均要 Θ(log δ⁻¹) 次（δ 是剩餘空格比例）。論文的 elastic hashing 刻意先往探測序列後面看很多格，再「彈回」前面放，達到平均 O(1)、最壞期望 O(log δ⁻¹)；另一個 greedy 方法 funnel hashing 達到最壞期望 O(log² δ⁻¹)，推翻 Yao 1985 年的猜想，所有界都有相配的下界。畫面：陣列被切成幾段越來越小的子陣列，一個 key 的探測序列像箭頭在各段之間跳，表格越滿越能看出差異。
- 片長／先備／難度：10 分鐘；先備：hash table、期望值；難度：中（機制可以用陣列動畫畫清楚，但證明要省略；沒有官方程式碼，可以自己寫模擬驗證探測次數）。
- 3B1B：沒查到（搜尋「hash table」命中的是 Hamming code，不同主題）。

### E5｜Discovering faster matrix multiplication algorithms with reinforcement learning（AlphaTensor）
- 第一作者：Alhussein Fawzi（DeepMind, London）
- DOI：[10.1038/s41586-022-05172-4](https://doi.org/10.1038/s41586-022-05172-4)｜線上發表：2022-10-05（Nature 文章頁 `citation_online_date`）｜不在 arXiv
- 發表：Nature 2022
- 授權：CC BY 4.0（Nature 文章頁：This article is licensed under a Creative Commons Attribution 4.0 International License）
- S2 引用數：794
- 核心直覺（畫面）：n×n 矩陣乘法可以寫成一個 3 維張量；找一個用 R 次乘法的演算法，等於把這個張量拆成 R 個秩 1 張量 u⊗v⊗w 的和。AlphaTensor 把它變成單人遊戲：每一步從剩下的張量減掉一個秩 1 張量，越少步歸零越好。畫面：先用 2×2 的 Strassen（7 次乘法）示範一個立方體張量被一塊塊減到全零；再講 Nature 摘要寫的重點：在有限體上的 4×4，第一次改進了 Strassen 兩層演算法。（確切乘法次數錄製前對照論文正文確認。）
- 片長／先備／難度：10 分鐘；先備：矩陣乘法、Strassen、AlphaZero 的直覺；難度：中（張量拆解的動畫可以純 Manim；程式碼 [google-deepmind/alphatensor](https://github.com/google-deepmind/alphatensor) 收錄找到的演算法）。
- 3B1B：沒查到專題；*Matrix multiplication as composition* 是先備。

### E6｜Faster sorting algorithms discovered using deep reinforcement learning（AlphaDev）
- 第一作者：Daniel J. Mankowitz（DeepMind, London）
- DOI：[10.1038/s41586-023-06004-9](https://doi.org/10.1038/s41586-023-06004-9)｜線上發表：2023-06-07（Nature 文章頁 `citation_online_date`）｜不在 arXiv
- 發表：Nature 2023
- 授權：CC BY 4.0（Nature 文章頁聲明同上）
- S2 引用數：292
- 核心直覺（畫面）：把「寫一段組合語言排序程式」變成單人遊戲：每一步加一條指令，正確且越短越好。AlphaDev 找到的小排序程式（例如 3 個、5 個元素的排序）比人寫的更短，並且已經併進 LLVM 的 C++ 標準排序函式庫。畫面：3 個暫存器裡的數字，一條條 mov／cmp／cmov 指令執行時數字跟著交換，人寫版和 AlphaDev 版並排，比較指令數。
- 片長／先備／難度：8 分鐘；先備：E5、基本組合語言；難度：低（指令級動畫純 Manim；程式碼 [google-deepmind/alphadev](https://github.com/google-deepmind/alphadev) 收錄找到的程式）。
- 3B1B：沒查到（搜尋「sorting algorithm」只命中 Grover 演算法，不同主題）。

---

## 建議

### 先做哪個系列

**第一順位：系列 4「3D 重建：從光線到點雲」**
- 和 3B1B 重疊最少：所有關鍵字都沒有同主題影片，連前傳 NeRF 也沒有。
- 使用者背景最強：做過 3DGS，E3 是本行，可以拿自己的實驗當素材，講出別人講不出的細節，也最快建立頻道的專業形象。
- 幾何感強：光線、格子、hash、橢圓投影、座標系對齊，全部是 2D／3D 幾何。
- 時效好：E5 VGGT（CVPR 2025 Best Paper）、E6 D4RT（CVPR 2026 Best Paper）是這兩年的頂會首獎，系列有一個很強的結尾。
- 風險：後半（E4–E6）的結果畫面要實跑模型，純 Manim 只能示意；E6 沒有公開程式碼。建議前 3 集先做，同時觀察觀眾反應。

**第二順位：系列 2「LLM 的零件」**
- 觀眾需求最大：資工系學生幾乎都碰過 LLM、微調和推論。
- 有 4 集（RoPE、LoRA、QLoRA、Speculative Decoding）幾何感強、製作難度低，適合第一個系列做完後快速量產。
- 和 3B1B 是「接續」而不是「撞題」：3B1B 講到 attention 就停了，本系列每一集都是下一步，片頭可以直接導流到 3B1B 第 5、6 章。
- 缺點：E1、E3 略早於五年（2021-04、2021-06）。

系列 1「生成模型」的幾何適合度其實最高，但 3B1B 頻道上 Welch Labs 的客座影片已經講了 DDPM、向量場、CLIP、guidance，前段撞題嚴重，建議放第三，從 E4 Flow Matching 之後的部分最有差異化空間。

### 第一集講哪篇

**第一順位：系列 4 E1｜Instant Neural Graphics Primitives with a Multiresolution Hash Encoding（2201.05989）**

| 考量 | 評估 |
|------|------|
| 機制單一 | 是。整篇只有一個核心：多解析度 hash encoding。 |
| 6–10 分鐘講得完 | 預估 8 分鐘：1 分鐘帶 NeRF 為什麼慢、5 分鐘講多層格子＋hash＋內插、2 分鐘講衝突怎麼被梯度解決與結果。 |
| 幾何感 | 強。2D 格子疊層、格點連到 hash 表、雙線性內插，全部是幾何畫面。 |
| 製作難度 | 低。機制畫面全部用 Manim 畫得出來；論文裡的 gigapixel 影像擬合任務可以寫一個小 PyTorch 程式重現，產生「幾秒鐘就學會一張圖」的真實素材。 |
| PDF 與程式碼 | arXiv PDF 公開；官方程式碼 [NVlabs/instant-ngp](https://github.com/NVlabs/instant-ngp)。**注意授權**：該 repo 是 NVIDIA Source Code License，只允許研究與評估用途（非商用）。頻道若要營利，影片素材要用自己寫的 PyTorch 小程式產生，官方程式碼只拿來對照理解，不直接拿它的輸出當畫面。 |
| 和 3B1B 撞題 | 沒有。 |
| 代表性 | SIGGRAPH 2022 Technical Paper Best in Show；S2 引用 6,683。 |
| 授權 | arXiv non-exclusive 1.0，圖要全部重畫（本來就是頻道規則）。 |

**備選：系列 2 E1｜RoFormer: Enhanced Transformer with Rotary Position Embedding（RoPE，2104.09864）**
- 機制最單一：「位置＝旋轉角度，內積只看角度差」，7 分鐘講得完，畫面就是旋轉的箭頭，非常 3B1B。
- 製作難度最低：完全不用實跑模型；程式碼公開。
- 不和 3B1B 撞題，而且可以直接接 3B1B Chapter 6 的觀眾。
- 要注意：v1 是 2021-04-20，屬於「略早於五年」；授權是 CC BY-NC-ND 4.0，不可改作，圖必須自己重畫。
- 如果使用者想先做觸及面最大的 LLM 主題，就改用這篇當第一集，系列順序也跟著換成系列 2 先做。

---

## 總表（正集）

授權縮寫：NE＝arXiv non-exclusive 1.0；BY＝CC BY 4.0；BY-NC-ND＝CC BY-NC-ND 4.0。「略早」＝略早於五年。前傳不列入。

| 系列 | 集次 | 論文 | v1 日期 | 授權 | 難度 |
|------|------|------|---------|------|------|
| 1 生成模型 | E1 | High-Resolution Image Synthesis with Latent Diffusion Models（2112.10752） | 2021-12-20 | NE | 低 |
| 1 生成模型 | E2 | Scalable Diffusion Models with Transformers（2212.09748） | 2022-12-19 | BY | 低 |
| 1 生成模型 | E3 | Classifier-Free Diffusion Guidance（2207.12598） | 2022-07-26 | NE | 低 |
| 1 生成模型 | E4 | Flow Matching for Generative Modeling（2210.02747） | 2022-10-06 | NE | 低 |
| 1 生成模型 | E5 | Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow（2209.03003） | 2022-09-07 | NE | 低 |
| 1 生成模型 | E6 | Consistency Models（2303.01469） | 2023-03-02 | NE | 低 |
| 2 LLM 的零件 | E1 | RoFormer: Enhanced Transformer with Rotary Position Embedding（2104.09864） | 2021-04-20（略早） | BY-NC-ND | 低 |
| 2 LLM 的零件 | E2 | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（2205.14135） | 2022-05-27 | NE | 中 |
| 2 LLM 的零件 | E3 | LoRA: Low-Rank Adaptation of Large Language Models（2106.09685） | 2021-06-17（略早） | NE | 低 |
| 2 LLM 的零件 | E4 | QLoRA: Efficient Finetuning of Quantized LLMs（2305.14314） | 2023-05-23 | BY | 低 |
| 2 LLM 的零件 | E5 | Fast Inference from Transformers via Speculative Decoding（2211.17192） | 2022-11-30 | BY | 低 |
| 2 LLM 的零件 | E6 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces（2312.00752） | 2023-12-01 | BY | 中 |
| 3 網路裡面 | E1 | Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets（2201.02177） | 2022-01-06 | NE | 中 |
| 3 網路裡面 | E2 | Progress measures for grokking via mechanistic interpretability（2301.05217） | 2023-01-12 | NE | 中 |
| 3 網路裡面 | E3 | Toy Models of Superposition（2209.10652） | 2022-09-21 | NE | 低 |
| 3 網路裡面 | E4 | Superposition Yields Robust Neural Scaling（2505.10465，新增） | 2025-05-15 | BY | 中 |
| 3 網路裡面 | E5 | KAN: Kolmogorov-Arnold Networks（2404.19756） | 2024-04-30 | BY | 低 |
| 3 網路裡面 | E6 | The Platonic Representation Hypothesis（2405.07987） | 2024-05-13 | BY | 中 |
| 4 3D 重建 | E1 | Instant Neural Graphics Primitives with a Multiresolution Hash Encoding（2201.05989） | 2022-01-16 | NE | 低 |
| 4 3D 重建 | E2 | Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields（2111.12077） | 2021-11-23 | NE | 中 |
| 4 3D 重建 | E3 | 3D Gaussian Splatting for Real-Time Radiance Field Rendering（2308.04079） | 2023-08-08 | BY | 低到中 |
| 4 3D 重建 | E4 | DUSt3R: Geometric 3D Vision Made Easy（2312.14132） | 2023-12-21 | NE | 中 |
| 4 3D 重建 | E5 | VGGT: Visual Geometry Grounded Transformer（2503.11651） | 2025-03-14 | NE | 中 |
| 4 3D 重建 | E6 | Efficiently Reconstructing Dynamic Scenes One D4RT at a Time（2512.08924，新增） | 2025-12-09 | NE | 高 |
| 5 機器人 | E1 | Decision Transformer: Reinforcement Learning via Sequence Modeling（2106.01345） | 2021-06-02（略早） | NE | 低 |
| 5 機器人 | E2 | Mastering Diverse Domains through World Models（2301.04104） | 2023-01-10 | BY | 中 |
| 5 機器人 | E3 | Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware（2304.13705） | 2023-04-23 | NE | 低 |
| 5 機器人 | E4 | Diffusion Policy: Visuomotor Policy Learning via Action Diffusion（2303.04137） | 2023-03-07 | NE | 低 |
| 5 機器人 | E5 | RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control（2307.15818） | 2023-07-28 | NE | 中 |
| 5 機器人 | E6 | π0: A Vision-Language-Action Flow Model for General Robot Control（2410.24164） | 2024-10-31 | NE | 中 |
| 6 視覺基礎模型 | E1 | Learning Transferable Visual Models From Natural Language Supervision（2103.00020） | 2021-02-26（略早） | NE | 低 |
| 6 視覺基礎模型 | E2 | Masked Autoencoders Are Scalable Vision Learners（2111.06377） | 2021-11-11 | BY | 低 |
| 6 視覺基礎模型 | E3 | A ConvNet for the 2020s（2201.03545） | 2022-01-10 | BY | 低 |
| 6 視覺基礎模型 | E4 | DINOv2: Learning Robust Visual Features without Supervision（2304.07193） | 2023-04-14 | NE | 中 |
| 6 視覺基礎模型 | E5 | Segment Anything（2304.02643） | 2023-04-05 | NE | 中 |
| 7 演算法 | E1 | Breaking the Sorting Barrier for Directed Single-Source Shortest Paths（2504.17033） | 2025-04-23 | NE | 高 |
| 7 演算法 | E2 | Negative-Weight Single-Source Shortest Paths in Near-linear Time（2203.03456） | 2022-03-07 | NE | 高 |
| 7 演算法 | E3 | Maximum Flow and Minimum-Cost Flow in Almost-Linear Time（2203.00671） | 2022-03-01 | NE | 高 |
| 7 演算法 | E4 | Optimal Bounds for Open Addressing Without Reordering（2501.02305） | 2025-01-04 | NE | 中 |
| 7 演算法 | E5 | Discovering faster matrix multiplication algorithms with reinforcement learning（DOI 10.1038/s41586-022-05172-4） | 2022-10-05（Nature 線上） | BY | 中 |
| 7 演算法 | E6 | Faster sorting algorithms discovered using deep reinforcement learning（DOI 10.1038/s41586-023-06004-9） | 2023-06-07（Nature 線上） | BY | 低 |

合計 7 個系列、41 集正集；另有前傳 3 集（DDPM、NeRF、ViT）與備選 6 篇（Why Diffusion Models Don't Memorize、GPTQ、Chain-of-Thought、Gated Attention、DPO、1000 Layer Networks）。

前傳（早於五年，不算正集）：DDPM 2006.11239（2020-06-19）、NeRF 2003.08934（2020-03-19）、ViT 2010.11929（2020-10-22）。
略早於五年（2021-01 到 2021-10，算正集）：RoPE 2104.09864、LoRA 2106.09685、Decision Transformer 2106.01345、CLIP 2103.00020。

---

## 查不到、沒把握的項目

- **NeRF 的 S2 引用數 1,641 明顯偏低**，推測是 S2 紀錄拆分，只供參考。其他引用數是 2026-11-24 的快照。
- **Mamba 的正式發表處**：S2 只列 arXiv.org，本次沒查。
- **GPTQ（備選）第一作者單位**：PDF 首頁抽字版面混雜，寫 IST Austria 但待開 PDF 確認。
- **Diffusion Policy 第一作者單位**：PDF 抽字沒抽到單位標號，依論文網址（columbia.edu）判斷是 Columbia University。
- **D4RT**：只讀了摘要，查詢機制的確切格式要精讀方法章節；專案頁沒看到官方程式碼。
- **AlphaTensor 的確切乘法次數**：只讀了 Nature 摘要（「第一次改進 Strassen 兩層演算法」），數字錄製前對照正文。
- **Negative-Weight SSSP 的方法細節**：摘要只說「簡單的圖分解和基本組合工具」，price function 與 low-diameter decomposition 的細節錄製前要精讀。
- **獎項沒查證的**：DPO、Mamba、MAE、FlashAttention 等可能有其他獎項，本次沒查，所以沒寫。
- **ICML 2026 Outstanding Papers**：只看到搜尋摘要，沒有開官方頁核對，所以沒有考慮加入。

---

## 附錄：URL → 狀態碼

全部用 `curl -sL`（跟隨轉址，瀏覽器 User-Agent）在 2026-11-24 請求；arXiv 請求之間間隔 1.5 秒；非 200 時間隔 10 秒以上重試，最多 4 次。下表是最終結果：共 109 個，全部 200。

| URL | 狀態碼 |
|-----|--------|
| https://arxiv.org/abs/2006.11239 | 200 |
| https://arxiv.org/abs/2112.10752 | 200 |
| https://arxiv.org/abs/2212.09748 | 200 |
| https://arxiv.org/abs/2207.12598 | 200 |
| https://arxiv.org/abs/2210.02747 | 200 |
| https://arxiv.org/abs/2209.03003 | 200 |
| https://arxiv.org/abs/2303.01469 | 200 |
| https://arxiv.org/abs/2505.17638 | 200 |
| https://arxiv.org/abs/2104.09864 | 200 |
| https://arxiv.org/abs/2205.14135 | 200 |
| https://arxiv.org/abs/2106.09685 | 200 |
| https://arxiv.org/abs/2305.14314 | 200 |
| https://arxiv.org/abs/2211.17192 | 200 |
| https://arxiv.org/abs/2312.00752 | 200 |
| https://arxiv.org/abs/2210.17323 | 200 |
| https://arxiv.org/abs/2201.11903 | 200 |
| https://arxiv.org/abs/2505.06708 | 200 |
| https://arxiv.org/abs/2305.18290 | 200 |
| https://arxiv.org/abs/2201.02177 | 200 |
| https://arxiv.org/abs/2301.05217 | 200 |
| https://arxiv.org/abs/2209.10652 | 200 |
| https://arxiv.org/abs/2505.10465 | 200 |
| https://arxiv.org/abs/2404.19756 | 200 |
| https://arxiv.org/abs/2405.07987 | 200 |
| https://arxiv.org/abs/2003.08934 | 200 |
| https://arxiv.org/abs/2201.05989 | 200 |
| https://arxiv.org/abs/2111.12077 | 200 |
| https://arxiv.org/abs/2308.04079 | 200 |
| https://arxiv.org/abs/2312.14132 | 200 |
| https://arxiv.org/abs/2503.11651 | 200 |
| https://arxiv.org/abs/2512.08924 | 200 |
| https://arxiv.org/abs/2106.01345 | 200 |
| https://arxiv.org/abs/2301.04104 | 200 |
| https://arxiv.org/abs/2304.13705 | 200 |
| https://arxiv.org/abs/2303.04137 | 200 |
| https://arxiv.org/abs/2307.15818 | 200 |
| https://arxiv.org/abs/2410.24164 | 200 |
| https://arxiv.org/abs/2503.14858 | 200 |
| https://arxiv.org/abs/2010.11929 | 200 |
| https://arxiv.org/abs/2103.00020 | 200 |
| https://arxiv.org/abs/2111.06377 | 200 |
| https://arxiv.org/abs/2201.03545 | 200 |
| https://arxiv.org/abs/2304.07193 | 200 |
| https://arxiv.org/abs/2304.02643 | 200 |
| https://arxiv.org/abs/2504.17033 | 200 |
| https://arxiv.org/abs/2203.03456 | 200 |
| https://arxiv.org/abs/2203.00671 | 200 |
| https://arxiv.org/abs/2501.02305 | 200 |
| https://doi.org/10.1038/s41586-022-05172-4 | 200 |
| https://doi.org/10.1038/s41586-023-06004-9 | 200 |
| https://doi.org/10.1038/s41586-025-08744-2 | 200 |
| https://github.com/CompVis/latent-diffusion | 200 |
| https://github.com/facebookresearch/DiT | 200 |
| https://github.com/facebookresearch/flow_matching | 200 |
| https://github.com/gnobitab/RectifiedFlow | 200 |
| https://github.com/openai/consistency_models | 200 |
| https://github.com/ZhuiyiTechnology/roformer | 200 |
| https://github.com/Dao-AILab/flash-attention | 200 |
| https://github.com/microsoft/LoRA | 200 |
| https://github.com/artidoro/qlora | 200 |
| https://github.com/state-spaces/mamba | 200 |
| https://github.com/openai/grok | 200 |
| https://github.com/mechanistic-interpretability-grokking/progress-measures-paper | 200 |
| https://transformer-circuits.pub/2022/toy_model/index.html | 200 |
| https://github.com/liuyz0/SuperpositionScaling | 200 |
| https://github.com/KindXiaoming/pykan | 200 |
| https://github.com/minyoungg/platonic-rep | 200 |
| https://github.com/NVlabs/instant-ngp | 200 |
| https://github.com/google-research/multinerf | 200 |
| https://github.com/graphdeco-inria/gaussian-splatting | 200 |
| https://github.com/naver/dust3r | 200 |
| https://github.com/facebookresearch/vggt | 200 |
| https://d4rt-paper.github.io/ | 200 |
| https://github.com/kzl/decision-transformer | 200 |
| https://github.com/danijar/dreamerv3 | 200 |
| https://github.com/tonyzhaozh/act | 200 |
| https://github.com/real-stanford/diffusion_policy | 200 |
| https://robotics-transformer2.github.io/ | 200 |
| https://github.com/Physical-Intelligence/openpi | 200 |
| https://github.com/openai/CLIP | 200 |
| https://github.com/facebookresearch/mae | 200 |
| https://github.com/facebookresearch/ConvNeXt | 200 |
| https://github.com/facebookresearch/dinov2 | 200 |
| https://github.com/facebookresearch/segment-anything | 200 |
| https://github.com/google-deepmind/alphatensor | 200 |
| https://github.com/google-deepmind/alphadev | 200 |
| https://cvpr.thecvf.com/Conferences/2026/News/Best_Papers | 200 |
| https://cvpr.thecvf.com/Conferences/2025/BestPapersDemos | 200 |
| https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/ | 200 |
| https://focs2022.eecs.berkeley.edu/awards.html | 200 |
| https://acm-stoc.org/stoc2025/toc.html | 200 |
| https://history.siggraph.org/award-type/technical-paper-and-communication-awards/technical-paper-best-in-show-award | 200 |
| https://tc.computer.org/tcpami/awards/iccv-paper-awards/ | 200 |
| https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/ | 200 |
| https://www.youtube.com/watch?v=iv-5mZ_9CPY | 200 |
| https://www.youtube.com/watch?v=eMlx5fFNoYc | 200 |
| https://www.youtube.com/watch?v=wjZofJX0v4M | 200 |
| https://www.youtube.com/watch?v=9-Jl0dxWQs8 | 200 |
| https://www.youtube.com/watch?v=LPZh9BOjkQs | 200 |
| https://www.youtube.com/watch?v=d_qvLDhkg00 | 200 |
| https://www.youtube.com/watch?v=XkY2DOUCWMU | 200 |
| https://www.youtube.com/watch?v=KuXjwB4LzSA | 200 |
| https://www.youtube.com/watch?v=zjMuIxRvygQ | 200 |
| https://www.youtube.com/watch?v=S9JGmA5_unY | 200 |
| https://www.youtube.com/watch?v=RQWpF2Gb-gU | 200 |
| http://arxiv.org/licenses/nonexclusive-distrib/1.0/ | 200 |
| http://creativecommons.org/licenses/by/4.0/ | 200 |
| http://creativecommons.org/licenses/by-nc-nd/4.0/ | 200 |
| https://iiis.tsinghua.edu.cn/en/info/1018/2438.htm | 200 |
