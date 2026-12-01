# 選題清單（5 個候選）

> **2026-11-24 更新：選題方向已改。** 使用者決定頻道主軸是「近五年最具代表性的論文，依主題分系列」，不是追近三個月的新論文。新的企劃在 [series-plan.md](series-plan.md)。這份清單留作「新論文／新專案」類單集的備用題庫。

- 查證日期：2026-11-24。入選門檻：論文 arXiv v1 在 2026-08-24 之後；GitHub repo `created_at` 在 2026-08-24 之後。
- 日期、授權、單位都是當天實查的結果（arXiv abs 頁的 license 連結、arXiv API、`gh api repos/<owner>/<repo>`）。星數與討論數是當天的快照，之後會變。
- 完整的 15 個候選（9 篇論文、6 個專案）與逐項查證方式在 [research/candidates.md](research/candidates.md)。這裡是從中挑出的 5 個。
- 授權提醒：arXiv 的 non-exclusive license 只授權 arXiv 散布，**不允許我們重用論文的圖**。本頻道的規則本來就是圖表全部重畫並標出處，所以不影響製作，但不能截圖。

| # | 類型 | 題目 | 日期 | 授權 | 預估片長 |
|---|------|------|------|------|----------|
| 1 | 論文 | cmHC: Balancing Stream Mixing in Hyper-Connections via Geometric Contraction | 2026-11-20 | arXiv non-exclusive 1.0 | 8–10 分鐘 |
| 2 | 論文 | Optimal Worst-Case Open Addressing: Braided Cuckoo Hashing | 2026-10-23 | arXiv non-exclusive 1.0 | 10–12 分鐘 |
| 3 | 論文 | The Mask Is Not the Object: Volumetric Supervision for 3D Gaussian Segmentation（VODA） | 2026-11-16 | arXiv non-exclusive 1.0 | 7–9 分鐘 |
| 4 | 專案 | chenglou/handwired | 2026-10-15 | MIT | 6–8 分鐘 |
| 5 | 專案 | FeSens/openTPU | 2026-09-24 | Apache-2.0 | 9–11 分鐘 |

第一集推薦第 1 題（cmHC），大綱在 [ep01-outline.md](ep01-outline.md)。

---

## 1. cmHC（ML 架構）★ 第一集推薦

- **在做什麼**：Hyper-connections 把 Transformer 的 residual 從 1 條擴成 n 條 stream（平行的資料通道）。這篇把 stream 之間的混合矩陣限制在 Birkhoff polytope（所有「每列每行加起來都是 1」的非負矩陣組成的凸多面體），再把這個多面體往中心縮一圈，讓 stream 混得不多也不少。
- **來源**：https://arxiv.org/abs/2611.27193
- **官方程式碼**：https://github.com/Newiz430/cmHC（Apache-2.0）
- **日期與份量**：v1 為 2026-11-20。作者單位是 Xingchen AGI Lab（China Telecom）、HKUST (Guangzhou)、HIT (Shenzhen)、Huawei（PDF 第 1 頁）。Hugging Face Daily Papers 86 upvotes。尚未看到會議接受的標示。
- **論文授權**：arXiv.org perpetual non-exclusive license 1.0（http://arxiv.org/licenses/nonexclusive-distrib/1.0/）
- **可以用動畫講清楚的核心直覺**：n=3 時畫出 Birkhoff polytope，6 個 permutation matrix 是頂點、均勻矩陣是中心；一條公式「新矩陣 = 係數 × 原矩陣 +（1 − 係數）× 均勻矩陣」讓整個多面體朝中心等比例縮小，停在頂點附近（幾乎不混）的點就被推進內部。
- **預估片長**：8–10 分鐘（其中 residual 與 hyper-connections 的背景約 2 分鐘）。
- **風險**：上線才 4 天，未經同儕審查；實驗是作者自家設定。

## 2. Braided Cuckoo Hashing（演算法／資料結構）

- **在做什麼**：新的 cuckoo hash table。表格裝到 1−ε 那麼滿時，查詢、插入、刪除在最壞情況下都只要 O(log ε⁻¹) 時間。摘要說這推翻了前人的一個猜想。
- **來源**：https://arxiv.org/abs/2610.33229
- **官方程式碼**：無（純理論論文）。
- **日期與份量**：v1 為 2026-10-23。作者 Andrew Krapivin、William Kuszmaul（Carnegie Mellon University）。arXiv comment 寫 "to appear in SODA 2027"。
- **論文授權**：arXiv.org perpetual non-exclusive license 1.0（http://arxiv.org/licenses/nonexclusive-distrib/1.0/）
- **可以用動畫講清楚的核心直覺**：經典 cuckoo hashing 插入時沿一串箭頭把別人踢走；新結構把幾層桶子像辮子一樣交錯連起來，刪除時反過來從下一層把元素「拉回來」補洞，空格因此都沉到最底層，插入只要往底層走就找得到位置。
- **預估片長**：10–12 分鐘。
- **風險**：正文 60 頁幾乎都是證明，影片只能講直覺；沒有程式碼與實驗數字可核對；辮子的接法要先讀懂 §4 才畫得準。

## 3. VODA（3D 視覺，3D Gaussian Splatting）

- **在做什麼**：3DGS（用一堆 3D 高斯橢球表示場景的方法）做物件分割時，通常只在渲染出來的 2D 遮罩上算誤差。被擋住的高斯收不到梯度，刪掉物件後會留下殘影。VODA 改成沿深度把高斯分群，整群直接監督。
- **來源**：https://arxiv.org/abs/2611.21383
- **專案頁**：https://jhxcho.github.io/voda/
- **官方程式碼**：https://github.com/jhxcho/voda 目前只有 README 與素材，還沒有程式碼；repo 沒有 LICENSE 檔，GitHub 的 license 欄是空的（授權查不到）。
- **日期與份量**：v1 為 2026-11-16。單位 Yonsei University。arXiv comment 寫 "Accepted at NeurIPS 2026"。
- **論文授權**：arXiv.org perpetual non-exclusive license 1.0（http://arxiv.org/licenses/nonexclusive-distrib/1.0/）
- **可以用動畫講清楚的核心直覺**：一條像素光線穿過一串高斯，每顆的混合權重畫成長條，前面的很高、後面被擋住的幾乎是 0；梯度只流進前面幾顆，所以 2D 遮罩看起來對、3D 物件其實沒切乾淨。
- **預估片長**：7–9 分鐘。
- **風險**：程式碼未釋出，無法自己重跑；評測用的 benchmark 是作者自建。

## 4. chenglou/handwired（把程式編譯成神經網路）

- **在做什麼**：把一般的 JavaScript 程式（if-else、迴圈、狀態）編譯成只有「矩陣乘法 + ReLU」的神經網路。權重不用訓練，計算結果完全精確。
- **來源**：https://github.com/chenglou/handwired
- **線上 demo**：https://chenglou.me/handwired/
- **日期與份量**：repo 建立於 2026-10-15；2,166 stars（2026-11-24）。
- **授權**：MIT（GitHub license 欄；根目錄有 LICENSE）。
- **可以用動畫講清楚的核心直覺**：README 的例子把「a 大於 4 嗎」寫成 `relu(a−4) − relu(a−5)`。兩條 ReLU 折線相減，畫出來就是一個 0→1 的階梯；有了這個開關，if-else 就變成「兩個分支都算，再用開關選一個」。
- **預估片長**：6–8 分鐘。
- **風險**：迴圈與狀態怎麼展開要再讀 `docs/` 才講得準（查證時只讀了 README）。

## 5. FeSens/openTPU（開源 AI 加速器）

- **在做什麼**：一個把硬體描述（SystemVerilog RTL）、指令集、模擬器、compiler、主機端軟體放在同一個 repo 的開源 AI 加速器，目標是 Kintex-7 FPGA 卡，README 說能跑 Qwen3 等模型。
- **來源**：https://github.com/FeSens/openTPU
- **日期與份量**：repo 建立於 2026-09-24；1,011 stars；Hacker News 討論串 348 points、408 則留言（https://news.ycombinator.com/item?id=49980715）。
- **授權**：Apache-2.0（GitHub license 欄；根目錄有 LICENSE）。
- **可以用動畫講清楚的核心直覺**：systolic array（脈動陣列）做矩陣乘法：一個矩陣的列從左邊、另一個的欄從上方，像波浪一樣一拍一拍流進一格格的乘加單元，每格算完往右和往下傳。
- **預估片長**：9–11 分鐘。
- **風險**：「AI 寫的硬體」這個話題容易蓋過技術內容；細節要再讀 `docs/isa.md` 與 `docs/stream.md`（查證時只讀了 README）。

---

## 沒選進前 5 但值得留著的

- Edge0-AI/Edge0（Apache-2.0，12,253 stars）：MoE 專家權重放 SSD、提前一層預測要讀哪些專家。機制單一，可當專案類的第三順位。
- SwitchSplat（arXiv 2610.24812，CC BY 4.0，SIGGRAPH Asia 2026）：與第 3 題同屬 3DGS，兩者挑一個即可。
- 其餘見 [research/candidates.md](research/candidates.md)。
