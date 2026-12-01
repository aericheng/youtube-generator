# 3B1B 式資工解說頻道：候選題目（查證版）

- 查證日期：2026-11-24
- 入選門檻：論文 arXiv v1 ≥ 2026-08-24；GitHub repo `created_at` ≥ 2026-08-24
- 查證方式（全部實際執行過）：
  - arXiv 日期與作者：`rtk proxy curl -sL "https://export.arxiv.org/api/query?id_list=..."` 取 `<published>`，再拿 abs 頁的 "Submission history [v1]" 交叉比對
  - 授權：`rtk proxy curl -sL https://arxiv.org/abs/<id>`，取 `<div class="abs-license"><a href=...>` 的實際連結
  - 單位：下載 PDF（`https://arxiv.org/pdf/<id>`）跑 `pdftotext -enc UTF-8 -layout`，讀第一頁的作者欄或註腳
  - 專案：`rtk proxy gh api repos/<owner>/<repo> --jq '{license: .license.spdx_id, created_at, pushed_at, stars: .stargazers_count, description}'`，再加 `gh api repos/<r>/contents/` 列出根目錄的 LICENSE 檔
  - 討論度：Hugging Face Daily Papers API 的 `upvotes`（`https://huggingface.co/api/daily_papers?date=...`），以及 HN Algolia API（`hn.algolia.com/api/v1/search`）
- 星數、upvote 都是 2026-11-24 查到的快照數字，之後會變動

---

## A. 論文（9 篇，橫跨 7 個子領域）

| # | 子領域 | 題目 | v1 日期 | 推薦度 |
|---|--------|------|---------|--------|
| P1 | 演算法／資料結構 | Optimal Worst-Case Open Addressing: Braided Cuckoo Hashing | 2026-10-23 | 高 |
| P2 | ML 架構 | cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction | 2026-11-20 | 高 |
| P3 | 3D 視覺（3DGS） | The Mask Is Not the Object: Volumetric Supervision for 3D Gaussian Segmentation | 2026-11-16 | 高 |
| P4 | 生成模型 | Posterior Matching Distillation | 2026-11-19 | 中 |
| P5 | 電腦圖學 | Tabula Rasa: Monte Carlo estimation of unit-variance noise with controlled spatio-temporal correlation | 2026-10-08 | 中 |
| P6 | LLM 系統 | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression | 2026-09-17 | 中 |
| P7 | 密碼學／安全 | Can Verifiable PIR Match the Online Efficiency of SimplePIR? | 2026-11-17 | 中 |
| P8 | 3D 視覺（3DGS） | SwitchSplat: Learning Discrete Object States from Casually Captured Scenes | 2026-10-17 | 中 |
| P9 | 可解釋性（Interpretability） | Your Transformer Can Hold Two Thoughts at Once: Evidence of Linear Superposition in LLMs | 2026-09-24 | 中 |

### P1. Optimal Worst-Case Open Addressing: Braided Cuckoo Hashing

1. **白話說明**：新的 cuckoo hash table。表格塞到 1−ε 那麼滿時，查詢、插入、刪除在最壞情況下仍然只要 O(log ε⁻¹) 時間。
2. **來源**：https://arxiv.org/abs/2610.33229（cs.DS）。沒有官方 code，是純理論論文。
3. **日期與份量**：v1 為 Fri, 23 Oct 2026 19:33:56 UTC（abs 頁 submission history；API `published` 2026-10-23T19:33:56Z）。arXiv comment 寫 "60 pages, 1 figure, to appear in SODA 2027"。作者 Andrew Krapivin、William Kuszmaul，兩人都是 Carnegie Mellon University（PDF 第 1 頁註腳）。摘要說結果推翻了 Bender、Kuszmaul、Zhou 的一個猜想（worst-case 查詢時間 × 期望插入時間 = Ω(ε⁻¹)）。
4. **授權**：http://arxiv.org/licenses/nonexclusive-distrib/1.0/（arXiv.org perpetual non-exclusive license）
5. **動畫核心直覺**：
   - 先演經典 cuckoo hashing：元素有 h1、h2 兩個候選格，插入時沿 kickout chain 一路把別人踢走，畫成一串箭頭。
   - 再換成論文 Figure 2 的「辮子」：四層 bin（64→32→16→8）用交錯的邊連起來，每個 bin 只連到 O(1) 個鄰居。
   - 最後倒著放：刪除時跑 pullback chain，從下一層把元素「拉回來」補洞，讓空格都沉到最底層。這樣插入只要往底層走就找得到空格。
6. **片長與風險**：約 10–12 分鐘。風險有三個：
   - 正文 60 頁，大多是證明（balls-and-bins、sub-Gaussian）。影片只能講直覺，不能講證明。
   - 沒有程式碼、沒有實驗數字，能核對的只有定理陳述與 Figure 2。
   - 「braid」的邊怎麼接要讀 §4 才畫得準，目前只讀過 §1 和 Figure 2 的說明文字。
7. **推薦度：高**。這是資料結構課的延伸，機制單一，動畫張力也夠（踢人 vs 拉回）。

### P2. cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction

1. **白話說明**：Hyper-connections 把 residual 從 1 條擴成 n 條 stream。這篇把 stream 之間的 mixing matrix 限制在 Birkhoff polytope（doubly stochastic 矩陣集合），再把這個 polytope 往中心「縮一圈」，讓 stream 之間混得剛剛好。
2. **來源**：https://arxiv.org/abs/2611.27193（cs.LG）。官方 code 是 https://github.com/Newiz430/cmHC（PDF 內附連結；Apache-2.0；repo created 2026-09-18；stars 1）。
3. **日期與份量**：v1 為 Fri, 20 Nov 2026 06:26:11 UTC。
   - 單位：Xingchen AGI Lab, China Telecom；HKUST (Guangzhou)；HIT (Shenzhen)；Huawei（PDF 第 1 頁）。
   - Hugging Face Daily Papers 有 86 upvotes（API 實查）。
   - 論文說實驗做到 GPT-2 以及 6B、300B MoE。
4. **授權**：http://arxiv.org/licenses/nonexclusive-distrib/1.0/
5. **動畫核心直覺**：
   - 用 n=3 畫出 Birkhoff polytope：6 個 permutation matrix 是頂點，uniform J/n 是中心。
   - 讓 mixing matrix 的點在頂點附近打轉（under-mixing：各 stream 只是互換、不混）。
   - 套上式 (4) H′ = α′H + (1−α′)J（收縮係數符號以 PDF 為準）：整個 polytope 往中心等比例縮小，點被推進內部。
   - 再示範縮太多時所有 stream 的 cosine similarity 逼近 1（over-mixing）。
6. **片長與風險**：約 8–10 分鐘。風險：
   - 要先花 2 分鐘講 residual 與 hyper-connections 的先備知識。
   - 實驗數字（例如 Ascend NPU 延遲降 44.8%）都是自家設定，Ascend 也不是學生熟悉的硬體。
7. **推薦度：高**。線性代數加凸幾何，是最「3B1B」的一篇，公式也只有一行。

### P3. The Mask Is Not the Object: Volumetric Supervision for 3D Gaussian Segmentation（VODA）

1. **白話說明**：3DGS 的物件分割通常只在 2D render 出來的 mask 上算 loss。結果被遮住、貢獻小的 Gaussian 收不到梯度，刪掉物件後會留下殘影。VODA 改成依深度把 Gaussian 分群，整群一起直接監督。
2. **來源**：https://arxiv.org/abs/2611.21383（cs.CV）。專案頁 https://jhxcho.github.io/voda/。官方 repo 是 https://github.com/jhxcho/voda，但目前根目錄只有 README.md 和 assets，還沒有程式碼；GitHub license 欄為 null，也沒有 LICENSE 檔。
3. **日期與份量**：v1 為 Mon, 16 Nov 2026 16:44:07 UTC。arXiv comment："Accepted at NeurIPS 2026"。單位是 Yonsei University。Hugging Face 有 35 upvotes。
4. **授權**：http://arxiv.org/licenses/nonexclusive-distrib/1.0/
5. **動畫核心直覺**：
   - 一條像素光線穿過一串 Gaussian，alpha-blending 權重畫成長條：前面的長條很高，後面被遮住的幾乎是 0。
   - 梯度粒子只流進前面幾顆，所以 render 出來的 mask 看起來正確，但移除物件時背後的 Gaussian 還留著。
   - 接著沿深度把貢獻者切成幾個 cluster，整個 cluster 一起亮起來，每顆都收到監督。
6. **片長與風險**：約 7–9 分鐘。風險：
   - code 尚未釋出，無法自己重跑。
   - Removal-3D benchmark 是作者自己做的。
   - 觀眾要先懂 3DGS 的 alpha compositing。使用者做過 3DGS，所以腳本負擔低。
7. **推薦度：高**。有頂會背書，跟使用者的研究背景相符，「2D 對、3D 錯」的反差很適合當開場。

### P4. Posterior Matching Distillation（PMD）

1. **白話說明**：把擴散模型蒸餾成 4 步生成時，常用的 reverse-KL 會「只抓最大的那座山」（mode-seeking），讓樣本多樣性下降。PMD 改成對齊 teacher 在每個噪聲層級的整個 posterior。
2. **來源**：https://arxiv.org/abs/2611.26629（cs.CV）。專案頁 https://pmd-distillation.github.io/（頁面上沒有 GitHub 連結，code 查不到）。
3. **日期與份量**：v1 為 Thu, 19 Nov 2026 18:59:57 UTC。單位是 Virginia Tech 與 NVIDIA（Arash Vahdat、Julius Berner）。Hugging Face 有 42 upvotes。實驗模型是 SDXL 與 FLUX.2 [klein] 4B。
4. **授權**：http://creativecommons.org/licenses/by/4.0/（CC BY 4.0）
5. **動畫核心直覺**：
   - 1D 雙峰分佈：reverse-KL 的學生高斯「縮進」其中一座山，posterior matching 則把兩座山都蓋住。
   - 第二段畫 Figure 2 的 "Tilt = Shift"：對 posterior 做指數加權（tilt）等於把 teacher 的輸入平移一下，一次 forward 就拿到。
6. **片長與風險**：約 10–12 分鐘。風險：
   - 要先懂 diffusion posterior、KL 的方向，先備知識偏重。
   - 主要結果是 FID，沒有公開 code 可驗證。
7. **推薦度：中**。mode-seeking 與 mode-covering 的對比畫面很好看，但對大學生偏難。

### P5. Tabula Rasa: Monte Carlo estimation of unit-variance noise with controlled spatio-temporal correlation

1. **白話說明**：做影片風格化或 video diffusion 時，需要「隨時間平滑變化、但每格變異數仍然剛好是 1」的高斯噪聲。這篇把問題寫成 Monte Carlo 估計，並借資料庫領域的 sketching（兩層 hashing 加 histogram）來估變異數。
2. **來源**：https://arxiv.org/abs/2610.11653（cs.GR）。官方 code 是 https://github.com/facebookresearch/Tabula-Rasa（created 2026-09-10；GitHub spdx 為 NOASSERTION；根目錄 LICENSE 檔的第一行是 "Attribution-NonCommercial 4.0 International"，也就是 CC BY-NC 4.0）。
3. **日期與份量**：v1 為 Thu, 8 Oct 2026 10:30:02 UTC。arXiv comment："SIGGRAPH Asia 2026 Conference Papers"。單位是 Meta Reality Labs、University College London、Karlsruhe Institute of Technology。
4. **授權**：http://arxiv.org/licenses/nonexclusive-distrib/1.0/
5. **動畫核心直覺**：
   - 把幾張白噪聲平均起來，畫面會變灰、變平（變異數下降），這就是 "non unit-variance" 的失敗。
   - 再示範用估出來的變異數把每個像素重新放大，回到 unit variance，同時保留時間上的連續性（對照 Fig. 1 的 frame 1→24→48）。
6. **片長與風險**：約 8–10 分鐘。風險：
   - sketch 細節（兩層 hash）目前只讀到 §3 開頭，需要再細讀。
   - 應用面（NPR、video diffusion）對觀眾比較抽象。
   - code 授權是 NC，不能拿來改作商業用途。
7. **推薦度：中**。統計直覺很漂亮，但一般觀眾不容易感受到「這為什麼重要」。

### P6. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression

1. **白話說明**：DeepSeek 的 552B MoE 模型（decode 時 active 16B、prefill 時 8B），技術報告重點是把 KV cache 壓到每個 token 890 bytes。手法有 CSA2 跨層 KV 共用、FP4 KV，以及 SWA Bounded Replay。
2. **來源**：https://arxiv.org/abs/2609.19969（cs.CL）。權重在 https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash。推論框架見專案 G5（DeepInfer）。
3. **日期與份量**：v1 為 Thu, 17 Sep 2026 09:43:10 UTC。作者是 DeepSeek-AI。Hugging Face 有 208 upvotes，是 9–11 月抽查的日期中最高的。
4. **授權**：http://arxiv.org/licenses/nonexclusive-distrib/1.0/
5. **動畫核心直覺**：
   - 每個 token 背後疊著「每層一份 K/V」的方塊塔。
   - 先演跨層共用（相鄰層指向同一塊），再演 FP4 把每塊壓扁。
   - 最後用「HBM／SSD 兩個倉庫」顯示總量縮成約 1/4 和 1/8（數字照摘要）。
6. **片長與風險**：約 10–12 分鐘。風險：
   - 這是大型技術報告，CSA2 依賴 V4 前作的脈絡，需要先講背景。
   - 摘要的數字都是跟自家前代比較。
   - 機制不只一個，容易講成拼盤。
7. **推薦度：中**。話題性最高，但不符合「機制單一」，比較適合當第二季的系統篇。

### P7. Can Verifiable PIR Match the Online Efficiency of SimplePIR?

1. **白話說明**：Private Information Retrieval 讓你向伺服器查第 i 筆資料，伺服器卻不知道 i 是多少。這篇要再防伺服器回傳假資料：用新的 error-correcting code 承諾（commitment）當資料庫摘要，讓 online 成本跟沒有驗證的 SimplePIR 一模一樣。
2. **來源**：https://arxiv.org/abs/2611.22911（cs.CR）。PDF 內沒有附官方 code，查不到。
3. **日期與份量**：v1 為 Tue, 17 Nov 2026 15:13:30 UTC。arXiv comment："Accepted for publication at the 2027 IEEE Symposium on Security and Privacy (IEEE S&P 2027)"。單位是中國科學院信息工程研究所、中國科學院大學網絡空間安全學院、西安電子科技大學。
4. **授權**：http://arxiv.org/licenses/nonexclusive-distrib/1.0/
5. **動畫核心直覺**：
   - 資料庫畫成矩陣 D，查詢畫成一個「被 LWE 噪聲蓋住的 one-hot 向量」。
   - 伺服器做矩陣乘向量，客戶端剝掉噪聲，只留下第 i 欄。
   - 再加一層：D 先逐列做 ECC 編碼再 hash 成摘要，竄改的答案就對不上。
6. **片長與風險**：約 12 分鐘以上。風險：
   - LWE、commitment、range proof 的先備知識很重。
   - 「省 20%／35%」是跟 VeriSimplePIR 比，需要對照前作。
7. **推薦度：中**。SimplePIR 的「矩陣乘噪聲向量」畫面很漂亮，可以拆成「PIR 入門」與「可驗證」兩集；單集會太滿。

### P8. SwitchSplat: Learning Discrete Object States from Casually Captured Scenes

1. **白話說明**：拍影片時隨手開門、開車蓋，SwitchSplat 把場景拆成一個靜態 base 加上幾個 slot。每個 slot 有 on/off 兩種狀態，之後可以自由組合出拍攝時沒出現過的狀態（例如 2³ = 8 種）。
2. **來源**：https://arxiv.org/abs/2610.24812（cs.CV）。專案頁 https://switchsplat.github.io。abs 頁和 PDF 內都找不到 GitHub 連結，code 查不到。
3. **日期與份量**：v1 為 Sat, 17 Oct 2026 18:35:44 UTC（v2 為 20 Oct）。arXiv comment："SIGGRAPH Asia 2026"。單位是 Simon Fraser University、University of British Columbia、Wayve Labs、University of Toronto（Andrea Tagliasacchi 團隊）。
4. **授權**：http://creativecommons.org/licenses/by/4.0/（CC BY 4.0）
5. **動畫核心直覺**：
   - 一台車的 Gaussian 雲被染成兩種顏色：灰色是 base，彩色是車門、引擎蓋、後車廂各一個 slot。
   - 畫面上方一排 3-bit 開關，撥動一個 bit，對應的 slot 就在兩組 Gaussian 之間切換。
   - 最後一段：Gaussian「分到哪個 slot」是可微分的軟指派，用顏色漸變表現。
6. **片長與風險**：約 7–9 分鐘。風險：code 未公開；dataset 是作者自建。
7. **推薦度：中**。視覺效果強，跟 P3 同屬 3DGS，兩篇挑一篇即可。

### P9. Your Transformer Can Hold Two Thoughts at Once: Evidence of Linear Superposition in LLMs

1. **白話說明**：把兩段不同文字的輸入線性相加後餵進 LLM，輸出的 next-token 分佈約等於兩段各自分佈的平均。作者還能用 guided decoding 一次 forward 生成兩段續寫。
2. **來源**：https://arxiv.org/abs/2609.29845（cs.CL）。PDF 內沒有附 code，查不到。
3. **日期與份量**：v1 為 Thu, 24 Sep 2026 14:12:08 UTC。作者包含 Ivan Oseledets、Elena Tutubalina 等；PDF 第一頁沒有列單位，查不到。Hugging Face 有 89 upvotes。
4. **授權**：http://creativecommons.org/licenses/by-nc-nd/4.0/（CC BY-NC-ND 4.0）
5. **動畫核心直覺**：
   - 兩條 embedding 序列（紅、藍）逐位置相加成紫色，丟進 Transformer。
   - 輸出端的機率長條圖剛好是紅、藍兩組長條的平均。
   - 再演「訓練越久，線性越弱」的曲線。
6. **片長與風險**：約 6–8 分鐘。風險：
   - 沒有頂會背書，結果屬於現象觀察。
   - CC BY-NC-ND 不允許改作，影片引用圖表時要自己重畫，不能直接截圖改。
7. **推薦度：中**。很短、很反直覺，適合當短片或 Shorts。

---

## B. GitHub 專案（6 個）

| # | repo | created_at | 授權（GitHub spdx） | stars（11/24） | 推薦度 |
|---|------|-----------|--------------------|----------------|--------|
| G1 | chenglou/handwired | 2026-10-15 | MIT | 2,166 | 高 |
| G2 | Edge0-AI/Edge0 | 2026-09-08 | Apache-2.0 | 12,253 | 高 |
| G3 | FeSens/openTPU | 2026-09-24 | Apache-2.0 | 1,011 | 高 |
| G4 | pithings/unkernel | 2026-11-12 | GPL-2.0 | 1,332 | 中 |
| G5 | deepseek-ai/DeepInfer | 2026-10-16 | Apache-2.0 | 26,342 | 中 |
| G6 | tangency-labs/solidcraft | 2026-10-07 | Apache-2.0 | 17,902 | 中 |

### G1. chenglou/handwired

1. **白話說明**：把一般的 JavaScript 程式（if-else、迴圈、狀態）編譯成「矩陣乘法 + ReLU」的神經網路。權重不用訓練，結果完全精確，而且整個程式可微分。
2. **來源**：https://github.com/chenglou/handwired。線上 demo 在 https://chenglou.me/handwired/。
3. **日期與份量**：created_at 2026-10-15T02:15:09Z；pushed_at 2026-11-17T12:48:47Z；stars 2,166。作者 chenglou 的 HN 貼文（id 50105849）只有 5 points，主要討論度在 X/Twitter。
4. **授權**：GitHub spdx 為 MIT；根目錄有 LICENSE。
5. **動畫核心直覺**：
   - 照 README 的例子：`(a > 4) ? 10 : 12` 變成 `above4 = relu(a−4) − relu(a−5)`。
   - 先畫出兩條 ReLU 相減成一個「階梯」，再演兩個分支都算、由 above4 這個 0/1 開關選一個。
   - 最後把所有 +、×、relu 收成一個大矩陣，丟進 GPU。
6. **片長與風險**：約 6–8 分鐘。風險：
   - 迴圈與狀態怎麼展開，要讀 `docs/` 才講得準（目前只讀了 README）。
   - 星數不算爆紅。
7. **推薦度：高**。是最純的「先直覺、再動畫、再公式」題材，可以和論文 2611.26450（A CPU Inside an LLM）互相呼應。

### G2. Edge0-AI/Edge0

1. **白話說明**：在消費級硬體上跑大型 MoE 的串流推論框架。專家權重放在 SSD，靠 prerouter 提前一層預測下一層會選哪些 expert，先把它們讀進記憶體。
2. **來源**：https://github.com/Edge0-AI/Edge0。對應技術報告是 https://arxiv.org/abs/2609.18063（The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction）：v1 為 Wed, 16 Sep 2026 03:09:04 UTC，授權 http://creativecommons.org/licenses/by/4.0/。
3. **日期與份量**：
   - created_at 2026-09-08T13:41:47Z；pushed_at 2026-11-23；stars 12,253。
   - HN 上 "Edge0-145B: Frontier AI Capabilities on Your Own Computer" 有 358 points、106 則留言（id 50475713）。
   - README 宣稱 145B Q3_K 在 RTX 5090 D 24 GB 上 decode 121.2 tok/s。
4. **授權**：GitHub spdx 為 Apache-2.0；根目錄有 LICENSE 和 licenses/ 資料夾。
5. **動畫核心直覺**：
   - 每一層是一排 512 個 expert 方塊，SSD 是遠方的倉庫。
   - 沒有預測時，第 N+1 層要等第 N 層算完才知道要哪些 expert，讀取來不及，時間軸上出現空白。
   - 有了 prerouter，第 N 層的小頭先「點名」下一層的 10 個 expert，搬運和計算重疊，空白消失。
6. **片長與風險**：約 8–10 分鐘。風險：
   - 品質和速度數字都是自家 README 與自家 benchmark。
   - 「prediction 直接當 routing 用」的品質影響要讀技術報告才講得清楚。
7. **推薦度：高**。機制單一（pipeline 和 prefetch），學生可以在自己的電腦上實際跑。

### G3. FeSens/openTPU

1. **白話說明**：由 AI agent 開發的開源 AI 加速器，把 SystemVerilog RTL、ISA、bit-exact 模擬器、kernel 語言與 compiler、PCIe host 軟體放在同一個 repo。目標板是 Kintex-7 FPGA 卡，能跑 Qwen3 等模型。
2. **來源**：https://github.com/FeSens/openTPU
3. **日期與份量**：
   - created_at 2026-09-24T12:26:10Z；stars 1,011。
   - HN "OpenTPU – An open-source AI accelerator, developed by AI" 有 348 points、408 則留言（id 49980715）。
   - README 表格：Qwen3-0.6B int8 decode 21.6 tok/s，DRAM 使用率約峰值的 84%。
4. **授權**：GitHub spdx 為 Apache-2.0；根目錄有 LICENSE。
5. **動畫核心直覺**：
   - 「four-column systolic matrix unit」：矩陣的列從左邊、欄從上方像波浪一樣流進 PE 格子，每格乘加後往右下傳。
   - 再拉遠鏡頭：decode 時算力閒置、DRAM 頻寬滿載（85–94%），說明為什麼 decode 是 memory-bound。
6. **片長與風險**：約 9–11 分鐘。風險：
   - 「AI 寫的硬體」容易讓討論偏到話題本身。
   - 細節要讀 `docs/isa.md` 和 `docs/stream.md`（目前只讀了 README）。
7. **推薦度：高**。systolic array 本身就是經典動畫題材，又有真實硬體數字可對照。

### G4. pithings/unkernel

1. **白話說明**：把真正的 Linux 7.x kernel 編譯成單一 WebAssembly 模組，在瀏覽器裡帶著真的 MMU（Sv39 page table）開機，不到一秒進到 shell。user program 是未修改的 aarch64 binary，由 Zig 寫的 kwemu 模擬執行，熱點程式再 JIT 成 wasm。
2. **來源**：https://github.com/pithings/unkernel
3. **日期與份量**：created_at 2026-11-12T22:06:00Z；stars 1,332。HN "A real Linux kernel, compiled to WebAssembly" 有 217 points、81 則留言（id 50533945）。
4. **授權**：GitHub spdx 為 GPL-2.0；根目錄有 LICENSE 和 LICENSE-MIT（可能是分元件授權，細節查不到）。
5. **動畫核心直覺**：
   - 照 README 的對照表，畫四種「瀏覽器裡跑 Linux」的路線：整機模擬、syscall 模擬、POSIX runtime、NOMMU Linux。
   - 每條路線標出 kernel、user space、MMU 三格是「模擬」還是「原生」。
   - 再演一次 syscall：kwemu 跳回 kernel 用原生 wasm 處理，中間沒有模擬的 trap。
6. **片長與風險**：約 10 分鐘。風險：
   - 要先懂 MMU、page table、syscall（OS 課的內容）。
   - 專案才 12 天大，變動可能很快。
7. **推薦度：中**。很適合 OS 課的學生，但機制有好幾層。

### G5. deepseek-ai/DeepInfer

1. **白話說明**：DeepSeek 正式服務用的推論框架，開源出 offline inference 的部分。功能包含 DSpark 加 confidence-scheduled verification（一種 speculative decoding）、SWA bounded replay、batch-invariant inference、deterministic sampling。
2. **來源**：https://github.com/deepseek-ai/DeepInfer。對應論文是 P6（2609.19969）。
3. **日期與份量**：created_at 2026-10-16T07:47:23Z；stars 26,342。
4. **授權**：GitHub spdx 為 Apache-2.0；根目錄有 LICENSE。
5. **動畫核心直覺**：從「batch-invariant inference」切入。
   - 同一句話放在不同 batch 裡，浮點加法的 reduction 順序不同，答案的最後幾位就不一樣（畫成加法樹重新排列）。
   - 固定 reduction 順序後，答案在 bit 層級完全相同。
6. **片長與風險**：約 8 分鐘。風險：
   - 只支援 SM100 與 Ascend 950，學生無法實跑。
   - README 只列功能，演算法細節要讀原始碼。
7. **推薦度：中**。品牌吸引力強，但能講的機制要自己挖。

### G6. tangency-labs/solidcraft

1. **白話說明**：用純 Rust 寫的參數化 3D CAD，有自製的 sketch constraint solver 和參數化 feature timeline，也提供 MCP server 讓 AI agent 操作。
2. **來源**：https://github.com/tangency-labs/solidcraft
3. **日期與份量**：created_at 2026-10-07T18:57:48Z；stars 17,902。README 寫 76 個參考零件中有 75 個的體積、面積、質心與 FreeCAD 結果相符。
4. **授權**：GitHub spdx 為 Apache-2.0；根目錄有 LICENSE-APACHE、LICENSE-MIT、LICENSE-BRAND 三個檔（brand 條款內容未讀）。
5. **動畫核心直覺**：
   - 先畫一個沒有約束的草圖，再一條條加上「平行、等長、距離 = 58 mm」等約束，solver 迭代把點拉到定位。
   - 接著改一個尺寸，feature timeline（extrude → fillet → shell）依序重建。
6. **片長與風險**：約 8–10 分鐘。風險：
   - README 沒有寫 solver 用什麼演算法，要讀 `docs/architecture.md` 或原始碼。
   - 偏應用，演算法深度未確認。
7. **推薦度：中**。

**沒有收錄的專案**：
- Zagitta/gpu-unlock（created 2026-10-18；20,872 stars）：GitHub license 為 null，根目錄沒有 LICENSE，只有 licenses/ 資料夾，README 徽章寫 GPL-2.0。它是解除 GeForce tensor core 限速的 kernel module，牽涉修改硬體行為與 EULA 風險，機制也不容易畫成動畫，所以不收。
- 星數最高的幾個新 repo（例如 dsh-our-free-model、HowToLiveBetter、各種 "Craft" 編輯器）不是 awesome-list 類，就是幾乎沒有可講的演算法，略過。

---

## C. 第一集推薦

**第一順位：P2 cmHC（Birkhoff polytope 收縮）**
- **機制單一**：整篇的方法就是一個公式 H′ = α′H + (1−α′)J，也就是「把 polytope 往中心縮」。under-mixing 和 over-mixing 剛好是這個旋鈕的兩端，故事線完整。
- **很適合 3B1B 畫法**：n=3 的 doubly stochastic 矩陣、permutation 頂點、凸組合都畫得出來，可以從線性代數直覺一路推到公式。
- **長度**：預估 8–10 分鐘，其中背景（residual 與 hyper-connections）約 2 分鐘。
- **可以核對**：PDF 公開；公式 (3)(4) 和 Figure 1 能逐頁對照；官方 code（Newiz430/cmHC，Apache-2.0）可以用 GPT-2 規模的設定實跑驗證。
- **吸引力**：ML 學生每天都在用 residual connection，「residual 也能變成多條、還要控制混合程度」新鮮又不太難。
- **注意**：pdftotext 抽不出收縮係數的希臘字母，寫腳本時要對照 PDF 原文。

**第二順位：P1 Braided Cuckoo Hashing**
- 資料結構課的延伸，對所有資工學生都有吸引力。kickout chain 和 pullback chain 的「踢出」與「拉回」很有戲劇效果。
- 扣分原因：主體是 60 頁證明，沒有數字和程式可核對；Figure 2 的 braid 接法要先讀懂 §4 才畫得準，前期研讀成本比 cmHC 高。

（如果第一集想跟使用者的 3DGS 背景連結，P3 VODA 是第三順位：有 NeurIPS 背書，「2D mask 對、3D 物件錯」的反差很適合當開場，但 code 還沒釋出。）

---

## D. URL → HTTP 狀態碼（2026-11-24，`rtk proxy curl -sL -o /dev/null -w '%{http_code}'`）

| URL | 狀態 |
|-----|------|
| https://arxiv.org/abs/2610.33229 | 200 |
| https://arxiv.org/abs/2611.27193 | 200 |
| https://arxiv.org/abs/2611.21383 | 200 |
| https://arxiv.org/abs/2611.26629 | 200 |
| https://arxiv.org/abs/2610.11653 | 200 |
| https://arxiv.org/abs/2609.19969 | 200 |
| https://arxiv.org/abs/2611.22911 | 200 |
| https://arxiv.org/abs/2610.24812 | 200 |
| https://arxiv.org/abs/2609.29845 | 200 |
| https://arxiv.org/abs/2609.18063 | 200 |
| https://github.com/Newiz430/cmHC | 200 |
| https://github.com/facebookresearch/Tabula-Rasa | 200 |
| https://github.com/jhxcho/voda | 200 |
| https://jhxcho.github.io/voda/ | 200 |
| https://pmd-distillation.github.io/ | 200 |
| https://switchsplat.github.io | 200 |
| https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash | 200 |
| https://github.com/chenglou/handwired | 200 |
| https://chenglou.me/handwired/ | 200 |
| https://github.com/Edge0-AI/Edge0 | 200 |
| https://github.com/FeSens/openTPU | 200 |
| https://github.com/pithings/unkernel | 200 |
| https://github.com/deepseek-ai/DeepInfer | 200 |
| https://github.com/tangency-labs/solidcraft | 200 |
| https://news.ycombinator.com/item?id=50533945 | 200 |
| https://news.ycombinator.com/item?id=49980715 | 200 |
| https://news.ycombinator.com/item?id=50475713 | 200 |
| https://news.ycombinator.com/item?id=50105849 | 200 |
| https://huggingface.co/papers/2611.27193 | 200 |
| https://huggingface.co/papers/2609.19969 | 200 |
| https://huggingface.co/papers/2611.26629 | 200 |
