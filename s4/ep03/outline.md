# 系列 4 第三集大綱：無限遠的預算——Mip-NeRF 360 怎麼把 360° 場景塞進有限的樣本與參數

> 這是分段大綱，不是逐字稿。格式沿用 [../ep02/outline.md](../ep02/outline.md)。已定案：純 Manim 深色風格、3Blue1Brown 式解說結構、**英文旁白＋英文畫面文字＋中文 CC**。本大綱用中文描述畫面；會上畫面的標籤一律附英文寫法（「」內的英文）。
> 本集的所有論文數字、公式只取自 [facts.md](facts.md)，出處寫成〔facts §N〕；facts.md 內的頁碼寫成 (p.N, …)，p.N＝PDF 第 N 頁。

## 來源與使用規則

- **本集主角**：Barron, Mildenhall, Verbin, Srinivasan, Hedman. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. arXiv:2111.12077 **v3**（2022-03-25）。我們只讀了 v3；v1、v2 沒讀〔facts §0〕。
- **前兩集**：ep01 Müller et al., Instant-NGP（arXiv:2201.05989）；ep02 Mildenhall et al., NeRF（arXiv:2003.08934）。本集「與前面各集的連結」依 facts §9：本論文**完全沒有提到 Instant-NGP、hash encoding、occupancy grid**〔facts §9.3〕，所以**不寫、不說**「這篇比較了 Instant-NGP」或「作者回應 Instant-NGP」；我們用 ep01 的 hash grid 當實驗的 field 是**我們的選擇**，畫面上的小卡標「Illustration」，卡片內文寫「our choice, not the paper's」（只用六種標籤，不另設第七種）。
- **實驗設定數字的來源**：本大綱凡出現我們實驗的步數、取樣數等算力設定（SPEC 允許 S3 調整的那些），旁白與畫面一律寫成佔位符（例如 `{A.steps}`、`{B.n_samples}`），講稿階段從各實驗的 `meta.json`／`judgement.json` 的對應欄位取值；大綱本身不鎖定這些數字。
- **venue**：PDF 與 arXiv 頁都沒有寫會議名稱〔facts §0〕；「CVPR 2022」是外部常識【推定】、**不在我們讀的來源裡**，畫面與旁白**不寫**，出處卡只寫 arXiv 編號與版本日期（待辦第 1 條）。
- **授權**〔facts §12〕：論文是 arXiv non-exclusive license 1.0（非 CC）；PDF 沒有版權聲明但 arXiv 只取得散布權。**論文的圖、表、渲染影像一律不截圖、不轉載**；表格與公式重新排版重畫，圖用我們自己的資料與繪圖重畫概念，畫面角落標「Redrawn from Barron et al., Mip-NeRF 360, Table 1, p.7」這類出處。論文的所有影像（Fig. 1–13）、拍攝照片、第三方（SVS、NeRF++、Tanks and Temples）的結果授權不明→**不使用**。
- **我們不用的資源**：作者官方程式碼（mipnerf、multinerf、jaxnerf）、權重、資料集、專案頁的任何東西（我們也沒打開專案頁〔facts §12.2〕）；nerfstudio、torch-ngp、instant-ngp、tiny-cuda-nn。實驗程式與場景全部自製（見 [exp/SPEC.md](exp/SPEC.md) §0 第 5 條）。不使用 3Blue1Brown 的任何素材。
- **本大綱的標記**（沿用前兩集）：
  - 「(p.N, §／Table／Fig.／Eq.)」＝論文原文，來自 facts.md，可回 PDF 核對；畫面標「Paper」或「Redrawn from …」。
  - 【自製實驗】＝我們自己跑的數字或畫面；規格以 [exp/SPEC.md](exp/SPEC.md) 為準。數字還沒出來的寫成【自製實驗，待填：<檔名｜欄位｜篩選>】；旁白最後用的數字只從 `exp/summary.md` 取、分支只由 `exp/judgement.json` 的鍵決定。畫面標「Our experiment」。
  - 【自算】＝論文沒寫、我們依論文公式或數字計算的；畫面標「Computed」。
  - 【推定】＝論文沒明說、我們依上下文推斷的；旁白用「we read this as…」「our guess is…」的語氣，畫面標「Our reading」。
  - 示意圖（不是任何資料畫出來的）畫面標「Illustration」。
- **畫面標籤種類**：`Paper`／`Redrawn from`／`Our experiment`／`Computed`／`Our reading`／`Illustration`（共六種）。**標籤規則**：每個獨立的畫面元素（卡片、面板、插圖、疊加層）恰好帶六種標籤中的一種；一張卡裡的子元素只有在「視覺上是分開的面板」時才可以有自己的標籤；結尾的出處卡是唯一不帶標籤的元素。出處文字（例如 Barron et al., p.3）若只是小字註記而不是標籤，要寫明是純文字。Manim 版面規則（字級不小於 20、安全區、固定配色）沿用 `../ep02/manim/README.md`，本集另寫 `manim/README.md` 時以它為準。
- **不引用的論文數字**（facts §14 的警告）：不引「15×」（參數量，〔facts §14.1〕）、不引「40×」（〔facts §14.9〕）、不引「300%」（〔facts §14.4〕）；要講速度就說「約 2.7 倍（Table 2 D 列 18.89 小時對 7.09 小時）」【自算】；要講容量就說「9.9M 對 0.7M 參數（Table 1）」。「57%」的說法見第 9 段與 §8.3。
- **論文的 `Time (hrs)`** 是 TPU v2 32 cores、250k iterations、batch 2¹⁴ 的數字〔facts §6.2、§14.14〕；畫面上任何論文時間旁都標這個條件，**不與我們的 GPU 秒數、NeRF 的 V100 或 NGP 的數字並列相除**。
- **分支句是草稿措辭（2026-12-03 主對話定）**：本大綱各段「`judgement` 鍵 → 句子」只示範每個分支要講什麼；最終英文句在 S4 依實際 `judgement.json` 的數值定稿，必須照 SPEC §8「顯示與比較」規則處理正負號（fell／rose、lower／higher、faster／slower）、捨入與「at most／only／never」等量詞，並由 S4 verifier 逐句對數值檢查。S2 只保證分支涵蓋所有判定值、且不預寫結果。

## 這一集自己的觀點

**無界的 360° 場景是一個「預算問題」**：每條光線能用的樣本數、每個模型能用的參數量都是固定的，卻要涵蓋從相機腳邊一路到無限遠的空間。論文提出的三個修補，每一個對應一個預算問題：

1. **Contraction ＝ 空間往哪裡分配（where space goes）**。把無限遠的空間壓進半徑 2 的球，球內 r ≤ 1 不動，球外照視差（disparity，距離的倒數）排列〔facts §3.2〕；再配上 s-space 在視差上等距的取樣〔facts §3.3〕；論文說相機在原點時，這讓 contracted 空間的橘色殼層（1 < r < 2）裡的區間等距〔facts §3.2，Fig. 2 caption〕；r ≤ 1 內則依視差分布、靠近相機較密（【自算】實驗 D2 會畫出實際分布）。論文自己的動機是「理想的參數化應該把較多容量給近處、較少給遠處」〔facts §1.3〕。這就是「容量預算怎麼切」。我們用實驗 A 量：同一個 field、同樣取樣數，背景與前景各拿到多少。
2. **Proposal MLP／online distillation ＝ 樣本往哪裡放（where samples go）**。便宜的 density-only 網路負責找「該看哪裡」，貴的 NeRF MLP 只在那裡評估；proposal 不被影像監督，只被 NeRF 的權重透過 histogram 上包絡 loss 監督〔facts §4.1–4.2〕。這是「樣本預算怎麼放」。我們用實驗 B 量：到同樣的品質要多久。
3. **Distortion loss ＝ 權重沿光線怎麼攤開（how weight is spread）**。ℒ_dist 逼每條光線把權重集中在一個緊緻的地方〔facts §5〕；這是「每條光線的承諾預算」——一條光線只該「承認」一個位置。它**拿掉 floater**，但論文的消融顯示 PSNR 幾乎沒變（+0.04 dB）〔facts §8.4 B 列〕：所以這一項的價值**不在 PSNR 上**，要另外量。我們用實驗 C 量（floater 質量、緊緻度、前景深度）。

**本集誠實的邊界**（同樣取自 facts，第 10 段會講）：論文沒給重複實驗或變異數（所有表是單次數字）、沒給渲染速度、沒給 L／t_n／t_f 與超參數敏感度〔facts §13〕；「57%」的算法論文沒寫，我們只能由平均 PSNR 差重現，換成逐場景平均 MSE 就變 48.57%〔facts §8.3〕；論文從頭到尾沒提 Instant-NGP〔facts §9.3〕；我們的實驗是**縮小版、不同 field（hash grid）、合成場景**，只能說「在我們的設定裡，這個修補有沒有用」，不能代替論文的結論。每個實驗都預先登記了「不成立」的分支。

## 先備知識（觀眾需要知道的）

- **ep02（NeRF）**：volume rendering 的 w_i = T_i·α_i、hierarchical coarse／fine 取樣。本集第 3 段用幾秒回顧，標「see episode 2」。
- **mip-NeRF 的 cone、conical frustum、integrated positional encoding（IPE）**：沒有前面哪一集講過，**第 3 段依 facts §2 從頭講**。
- **ep01 的 hash grid**：只因為**我們的實驗用它當 field**才出現（一句話＋小卡，標「Illustration」、內文寫「our choice, not the paper's」）；論文的 field 是大 MLP。
- MLP、loss、梯度下降、PSNR 是什麼。

## 總長與分段

總長約 10 分鐘（600 秒；容許 ±60 秒）。英文旁白速度以每秒 2.5 字估算容量（沿用 ep02）。

| 段 | 時間 | 秒數 | 容量（字） | 內容 |
|----|------|------|------|------|
| 1 | 0:00–0:45 | 45 | 112 | hook：近處物件＋遠方＋天空——無限遠是預算問題；三個問題；57% 預告 |
| 2 | 0:45–1:40 | 55 | 137 | 三個問題 ＝ 三個預算問題；論文怎麼分章 |
| 3 | 1:40–2:45 | 65 | 162 | 先備：權重與 coarse/fine（回顧）、cone 與 IPE；我們的 field 不是論文的 |
| 4 | 2:45–3:50 | 65 | 162 | 空間往哪裡去（一）：contract() 與高斯的線性化 |
| 5 | 3:50–4:55 | 65 | 162 | 空間往哪裡去（二）：視差間距＋實驗 A |
| 6 | 4:55–6:05 | 70 | 175 | 樣本往哪裡去（一）：proposal 與 online distillation（Eq. 12–13、stop-gradient） |
| 7 | 6:05–7:00 | 55 | 137 | 樣本往哪裡去（二）：實驗 B |
| 8 | 7:00–8:15 | 75 | 187 | 權重怎麼攤開：distortion loss ＋實驗 C |
| 9 | 8:15–9:15 | 60 | 150 | 論文自己的結果：Table 1、「57%」怎麼來、Table 2 |
| 10 | 9:15–10:00 | 45 | 112 | 論文沒說的與我們的限制、記分卡、出處 |

【自算】45＋55＋65＋65＋65＋70＋55＋75＋60＋45＝600 秒＝10 分 0 秒（目標 600 ±60）。各段秒數不隨實驗結果改變：每個實驗的各個分支都設計成**同樣長度的一到兩句**（最長分支就是容量上限）；分支只改措辭，不改段落長度。

【自算】旁白字數：寫逐字稿時以**實際字數**為準（每段 ≤ 秒數 × 2.5、總長 ≤ 660 秒）；超過就照各段末的「刪減順序」刪。段內各畫面的起訖時間是估計，動畫以旁白實錄的時間軸為準。

---

## 第 1 段　hook：近處、遠方、天空（0:00–0:45，45 秒）

**要講的事**
1. 一台相機繞著一個物件拍一圈 360°：腳邊有東西，遠處有東西，天空一路到無限遠——模型要在**同一個預算**裡把這些都畫出來。這就是 unbounded 場景（相機能朝任何方向、內容可以在任何距離）〔facts §1.1〕。
2. 這一集的論文給 NeRF 加了三樣東西：non-linear scene parameterization、online distillation、distortion-based regularizer〔facts §1.1〕。
3. 我們的讀法【推定】：三樣各自回答一個預算問題——**空間往哪裡去、樣本往哪裡放、權重怎麼攤開**。
4. 我們自己做了一個縮小版（自製的解析式無界場景＋自己寫的 PyTorch），逐項檢查「這個修補在我們的設定裡有沒有用」，沒有用就照實說。
5. 論文的標題數字是「相對 mip-NeRF 的均方誤差降低 57%」〔facts §8.3〕；第 9 段會講這個數字是怎麼來的、哪裡論文沒說。

**論文依據**
- 問題與三個修補：Abstract (p.1)〔facts §1.1〕；「unbounded」的定義、三個關鍵問題〔facts §1.2〕。
- 57%：Abstract (p.1)、§6 (p.7)、Conclusion (p.8)〔facts §8.3〕——**只在這裡預告**，不在 hook 解釋算法。
- Fig. 1 的數字（mip-NeRF SSIM 0.526 對 Our Model 0.804；caption 沒寫場景名）〔facts §8.8、§13.11〕。

**畫面**
- 0:00 turntable 並排：左半播朝內一圈 `hero/turntable/rgb_000..149.png`，右半播朝外一圈 `hero/turntable_out/rgb_*.png`（我們場景：中央物件群＋地面＋遠方物件＋天空）。左標「Looking in」、右標「Looking out」。角標「Our experiment · our scene, our renderer」。（hero 若品質不佳，這一格照放、旁白不說「looks good」之類評價——待辦第 9 條。）
- 0:10 場景俯視示意：中心小圓＝中央物件群（半徑 R）；向外 10 倍、30 倍、100 倍 R 的同心虛圈各有遠方物件的小點（位置由 `scene.py` 的 `SCENE3` 讀，不手抄）；外面一圈標「sky: direction only」。標「Illustration」；一行小字「distances 10–100× the object radius」（我們場景的設定，SPEC §1.2）。
- 0:18 字卡「Unbounded: any direction, any distance」，角標「Paper」；出處小字「Barron et al., arXiv:2111.12077, Abstract, p.1」（純文字，不是標籤）。
- 0:24 兩根長條（只有數字，**不放論文的影像**）：「mip-NeRF  SSIM 0.526」「Mip-NeRF 360  SSIM 0.804」，標註「one scene, scene not named」（純文字），標「Redrawn from Barron et al., Mip-NeRF 360, Fig. 1, p.1 (numbers only)」。
- 0:30 三張卡從左到右彈出：「Where does space go?」「Where do samples go?」「How is weight spread?」，卡下各一行小字：「contraction」「proposal network」「distortion loss」。每張卡各標「Our reading」。
- 0:38 兩張小字卡：左「Paper's headline: 57% lower MSE vs mip-NeRF — where does it come from? (later)」角標「Paper」；右「Our version: tiny field (ep01 hash grid), synthetic scene, our own code」角標「Illustration」，卡片內文加「our choice, not the paper's」。

---

## 第 2 段　三個問題＝三個預算問題（0:45–1:40，55 秒）

**要講的事**
1. 論文在 Introduction 列出三個關鍵問題：**parameterization**（內容可以占據任意大的空間，但 mip-NeRF 要求座標落在有界區域）、**efficiency**（大又細緻的場景要更大的網路，但沿每條光線密集查詢大 MLP 太貴）、**ambiguity**（遠處內容只被少數光線看到，從 2D 影像重建 3D 本來就有歧義）〔facts §1.2〕。
2. 論文自己的分章：§2 回答 parameterization、§3 回答 efficiency、§4 回答 ambiguity〔facts §1.2〕。
3. 我們把它們讀成預算：容量要分給近處多一點、遠處少一點（論文的理想參數化原則）〔facts §1.3〕；貴的網路只該被呼叫少數幾次；每條光線的權重應該集中在一個緊緻的地方〔facts §5：ℒ_dist 把權重壓進盡可能小的區域〕。【推定】把這三件事讀成「預算」是我們的整理，不是論文的框架（畫面標「Our reading」）。
4. 為什麼歧義重要：同一組影像可以被無限多個 NeRF 解釋，只有一小部分在新視角上好看；例如每張輸入照片都可以被重建成相機前面的一塊貼圖平面〔facts §1.3〕。NeRF 原本的對策——在 density 輸出前加雜訊——論文說對這個更難的任務不夠〔facts §1.3〕。

**論文依據**
- 三個問題原文與章節對應：(p.1)、(p.3)〔facts §1.2〕。
- 容量原則、NDC 的視差、容量飽和、coarse 渲染不貢獻最終影像、歧義與貼圖平面、雜訊正則不足：〔facts §1.3〕。
- 整體流程（兩個 MLP）：Fig. 3 (p.4)〔facts §1.4〕。

**畫面**
- 0:45 畫面上方一條光線：左端相機、右端「∞」；光線上畫一排等距小點（示意用的固定個數，標「a fixed number of samples」），下方一條橫軸標「distance: 0 → ∞」。標「Illustration」。
- 0:52 三張卡，每張左邊圖示、右邊一句話，與旁白同步淡入：
  1. 「Parameterization — space can be arbitrarily large」＋小字「mip-NeRF needs bounded coordinates」，角標「Paper · p.1」。
  2. 「Efficiency — big scenes need big networks, queried along every ray」，角標「Paper · p.1–2」。
  3. 「Ambiguity — many different scenes explain the same photos」＋角標「Paper · p.2–3」；卡片右側另有一張獨立小圖（視覺上分開的面板）：相機前一塊貼圖平面，角標「Illustration」。
- 1:10 三張卡右側各長出一個「budget」箭頭：「space budget」「sample budget」「weight budget」，每個箭頭各標「Our reading」。
- 1:25 下方一條章節對照小字：「§2 · §3 · §4」連到三張卡，角標「Paper · p.3」。

**刪減順序**：先刪第 4 點的貼圖平面例子，再刪第 2 點。

2026-12-12 S7：依本節刪減順序，flat-picture 例子已自 s02_04 刪除（字量預算；s02_08 也放不下，整個不出現），§2–§3–§4 面板精簡保留（「addressed in §2, §3, §4」＋Paper p.3）。

---

## 第 3 段　先備：權重、coarse/fine、cone 與 IPE（1:40–2:45，65 秒）

**要講的事**
1. **回顧（ep02）**：像素顏色是沿光線 Σ w_i c_i；w_i 是這個區間的 alpha 乘上「前面還沒被擋掉的比例」。論文的 Eq. 4 就是 NeRF 的同一個式子，只是 density 的符號從 σ 改成 τ〔facts §2〕。標「see episode 2」。
2. **coarse／fine**：先在 [t_n, t_f] 等距（訓練時是隨機取樣後排序）取 coarse 距離，算出 coarse 權重，再用這些權重當 histogram、用 inverse transform sampling 取 fine 距離〔facts Eq. 5–6〕。論文嫌它浪費：coarse 的渲染對最終影像沒有貢獻〔facts §1.3〕。
3. **mip-NeRF 的 cone**：mip-NeRF 不是丟「點」進網路，而是把每個像素當一個圓錐，每個區間 T_i 是一段 conical frustum，用一個 Gaussian (μ, Σ) 近似〔facts §2〕。
4. **IPE**（Eq. 1）：不是對點編碼，而是對 Gaussian 取 NeRF 編碼的期望：sin 與 cos 乘上 exp(−2^{2ℓ−1}·diag Σ)；Gaussian 越寬，高頻項衰減得越多〔facts Eq. 1、§2〕。【自算】一維恆等式 E[sin(2^ℓ x)] = sin(2^ℓ μ)·exp(−2^{2ℓ−1}σ²) 與 Eq. 1 一致。
5. **我們的實驗不是論文的 field**：論文用 8 層×1024 的 MLP；我們用 ep01 的 hash grid 當 field，只對取樣點（不是 Gaussian）做 contract，所以**沒有 IPE**。這是我們的選擇，論文從未提 hash encoding〔facts §9.3〕。

**論文依據**
- Eq. 1–4、Eq. 5–6、Eq. 7（coarse 項乘 1/10，不上旁白；只作畫面小字）〔facts §2〕；「論文沒給 L」〔facts §13.1〕。
- 與 NeRF 的 Eq. 4 差別：NeRF 的 sin(2^ℓ π p) 有 π、輸入是點；本文 Eq. 1 沒有 π、輸入是 Gaussian〔facts §2、§9.1〕。
- 論文的 field 規模（NeRF MLP 8×1024、proposal 4×256）〔facts §6.1〕；我們的偏離清單：SPEC §1.3。
- 計算：IPE 衰減曲線＝直接畫 Eq. 1 的衰減因子 exp(−2^{2ℓ−1}σ²)，用 σ ∈ {0.001, 0.01, 0.1}，標「Computed」。

**畫面**
- 1:40 一排區間（長條）疊在一條光線上，每個長條上方標 w_i = T_i·α_i；左上小字「see episode 2」（純文字）。角標「Illustration」。
- 1:50 同一條光線，上排「coarse: evenly spaced」→ 權重長條 → 下排「fine: resampled where the weights are」（由 coarse histogram 抽樣）。標「Redrawn from Barron et al., Mip-NeRF 360, Eq. 5–6, p.3」（概念示意，不是論文的圖）。
- 2:00 像素→圓錐→一段 conical frustum，旁邊一個橢圓代表 Gaussian (μ, Σ)。標「Illustration」（只有這一個標籤）；右下小字出處為純文字「Barron et al., p.3, §1」。
- 2:10 Eq. 1 以 MathTex 分解逐項出現：sin／cos 上下堆疊、乘上 exp(−2^{2ℓ−1} diag Σ)，下方一行「L is not given in the paper」。角標「Paper · Eq. 1, p.3」。
- 2:20 一張小圖：x 軸 ℓ = 0…10，y 軸衰減因子 exp(−2^{2ℓ−1}σ²)；三條曲線（σ = 0.001、0.01、0.1）。標「Computed · from Eq. 1」，標題「The wider the region, the more high frequencies are averaged away」。
- 2:32 兩欄比較卡：左「Paper's field: 8×1024 MLP, IPE」右「Our field: ep01 hash grid, point samples (no IPE)」，下方小字「our choice, not the paper's — the paper never mentions hash encoding」。角標「Illustration」。

**刪減順序**：先刪第 2 點的 coarse/fine 圖，再縮第 1 點成一句。

---

## 第 4 段　空間往哪裡去（一）：contract() 與高斯的線性化（2:45–3:50，65 秒）

**要講的事**
1. 問題：360° 場景的內容可以在任何距離；mip-NeRF 要求有界座標。傳統做法對「點」做 warp（NDC 把無限深的 frustum 壓進有界立方體，z 方向對應視差；DONeRF 把遠處點縮向原點）；mip-NeRF 要處理的是 Gaussian〔facts §1.3〕。
2. **contract(x)**（Eq. 10）：‖x‖ ≤ 1 時不動；‖x‖ > 1 時映到 (2 − 1/‖x‖)·x/‖x‖；落進半徑 2 的球〔facts §3.2〕。【自算】‖contract(x)‖：r = 1 時為 1（與內側連續）、r = 2 時為 1.5、r → ∞ 時趨近 2 但不到；更重要的是 2 − ‖contract(x)‖ = 1/r——**離邊界的距離就是視差**，這就是論文說的「遠處點按視差、而不是距離分佈」〔facts §3.2〕。範數論文沒寫是哪一種，【推定】是 L2〔facts §3.2〕。
3. **怎麼對 Gaussian 做 contract**：用線性近似 f(x) ≈ f(μ) + J(μ)(x − μ)，得到 (f(μ), J Σ Jᵀ)（Eq. 8–9）；論文說這與 Extended Kalman filter 等價〔facts §3.1〕。
4. 【自算，實驗 D3】這個線性近似有多準：我們用自己的 Gaussian，對照 10⁶ 個 Monte-Carlo 樣本；分支見下。

**論文依據**
- 動機與先例：〔facts §1.3〕；Eq. 8–9、Kalman 說法、autodiff／`linearize`：〔facts §3.1〕（p.3, p.12）；Eq. 10 與 NDC 的動機、Fig. 2 caption（半徑 2 的球）：〔facts §3.2〕（p.3–4）。
- 場景前處理：COLMAP 相機位姿重新置中後，相機位置被 rescale 到 [−1, 1]³ 立方體內；若位姿大致落在一個球面上，通常會落在半徑 1 的球內（也就是 contract 不動的區域）〔facts §3.3 末〕(p.13, App. D)。
- 【自製實驗】D1、D3：`exp/D/contract_grid.csv`、`D/contract_profile.csv`、`D/contract_checks.json`、`D/kalman.csv`、`D/kalman_summary.json`。我們場景的相機半徑 0.9，落在 contract 不動的球內（SPEC §1.2）。

**畫面**
- 2:45 一個 2D 平面的方格（x ∈ [−6, 6]²，`D/contract_grid.csv` 的原座標），中心有一個單位圓（「unchanged: ‖x‖ ≤ 1」）。角標「Computed」。
- 2:52 方格被 contract 動畫壓成圓盤：圓內不動、圓外線條向半徑 2 的邊界擠；邊界圓標「radius 2」。角標「Redrawn from Barron et al., Mip-NeRF 360, Fig. 2, p.4 (concept; our own data)」。
- 3:02 Eq. 10 以分段式顯示；下方一條 x 軸 r（對數刻度）y 軸 ‖contract‖ 的曲線（`D/contract_profile.csv`），標出 r = 1、2、100 的點；一行「2 − ‖contract(x)‖ = 1/r」並顯示最大核對誤差（`D/contract_checks.json`）。角標「Computed」。旁邊另有一張獨立小卡（分開的面板）「norm not stated in paper: we read it as L2」，角標「Our reading」。
- 3:17 兩個橢圓（我們自己的 Gaussian，r_μ = 2、ε = 0.3 那組）：灰＝原 Gaussian，紅＝線性化後的 contracted Gaussian（Eq. 9），黃色小點＝10⁶ 個 Monte-Carlo 樣本過 contract 後的雲；標「Linearised (Eq. 8–9) vs Monte-Carlo」。角標「Computed」。
- 3:30 一張表（取自 `D/kalman.csv`）：r_μ ＝ 0.5、1、2、10、100 對 ε ＝ 0.01、0.1、0.3、1 的 `cov_rel_err`；最大者圈起來（`D.kalman_worst`）。卡內小字「our own Gaussians, not mip-NeRF's frustum formula」；角標「Computed」。
- 3:42 結論字卡依分支（下）；角標「Our reading」。

**實驗分支（D3，旁白一到兩句，擇一；不預寫結果）**
- 若 `D.kalman_accurate_small` = true 且 `D.kalman_visible_error_large` = true：「When the Gaussian is small next to its distance, the linearised version matches Monte-Carlo to within X; when it is as wide as its distance, the covariance is off by up to Y.」（X＝`D.kalman_cov_err_small_max`、Y＝`D.kalman_cov_err_large_max`）。
- 若 `D.kalman_accurate_small` = true 且 `D.kalman_visible_error_large` = false：「For the widest Gaussians we tested, the linearised version stays within Y of Monte-Carlo.」
- 若 `D.kalman_accurate_small` = false：「Even for small Gaussians the linearisation was off by X in our test」＋ 一句「we do not know whether this is our Gaussian or the method」（不下原因）。
- 雜訊底線規則見 SPEC §5 D3：`mean_err` < 3 × 雜訊底線時不說「有偏」。

**刪減順序**：先刪第 1 點的先例，再刪 D3 的整張表（只留一句結論）。

---

## 第 5 段　空間往哪裡去（二）：視差間距、實驗 A（3:50–4:55，65 秒）

**要講的事**
1. 取樣也要配合：不是在 t 上等距，而是在 **s-space** 等距，s 與 t 由一個可逆函數 g 連起來（Eq. 11）；g(x) = 1/x 時 s 上等距的樣本在視差上線性；g = log 則是 DONeRF 的對數間距〔facts §3.3〕。
2. 兩個設計互相抵銷：contract 把遠處壓縮，視差間距讓取樣在 contracted 空間的橘色殼層（1 < r < 2）裡等距（相機在原點時；r ≤ 1 內靠近相機較密）——論文說這使參數化「很像原始 NeRF 的好設定：有界空間裡等距的區間」〔facts §3.3〕（Fig. 2 caption：相機在原點時橘色區域內的區間等距）〔facts §3.2〕。
3. 【自算，實驗 D2】用我們的 t_n = 0.2、t_f = 1000（**論文沒給 t_n、t_f**〔facts §13.2〕）：64 個 s 等距樣本，落在 t ≤ 1、≤ 10、≤ 100 的比例各是多少，對照 t 上等距。
4. **實驗 A**（同一個 field、同樣每光線 {A.n_samples} 個樣本）：(a) 只框住一部分場景的小有界盒、t 上等距；(b) 框住全部場景的巨大有界盒、t 上等距；(c) contract ＋ 視差間距。量前景 PSNR、背景 PSNR、前景深度誤差、各區域用掉的格點。
5. 論文自己的消融（單一 bicycle 場景、單次數字）：拿掉 contraction 後 PSNR 23.77 對完整模型 24.37、時間 8.79 對 7.09 小時；改用 DONeRF 的 contraction 是 23.99〔facts §8.4 H、I 列〕。只放畫面當對照，不判定。

**論文依據**
- Eq. 11、g 的兩種選法、「co-designed」那句：〔facts §3.3〕(p.4)；Fig. 2 caption：〔facts §3.2〕。
- Table 2 H、I 列與文字：〔facts §8.4〕(p.8, Table 2；單一場景、單次數字：〔facts §13.13〕)。
- 我們的偏離：場景、field、取樣數、t_n／t_f：SPEC §1.3。
- 【自製實驗】D2：`D/s_space.csv`、`D/s_space_summary.json`；實驗 A：`A/curves.csv`、`A/final.csv`、`A/capacity.csv`、`A/recon/*`、`A/meta.json`；判定：`judgement.json` 的 `A.*`。

**畫面**
- 3:50 一條橫軸 t（0 → ∞，對數壓縮）：上排 64 個 t 等距點、下排 64 個 s 等距點（`D/s_space.csv`），兩排都照實際資料畫，不預寫哪邊擠；旁白只引用 `D.frac_t_le_*` 與 `D.frac_t_le_*_tlinear`。標「Computed · our t_n = 0.2, t_f = 1000」；另有一張獨立小卡（分開的面板）「paper does not give t_n, t_f (Eq. 11)」，角標「Paper」。（D2 的 64 個樣本是 SPEC §5 固定的計算設定，不是 S3 可調的算力設定。）
- 4:00 Eq. 11 兩行（s 與 t 的式子）加 g(x) = 1/x 的展開【自算】：t = 1 / (s/t_f + (1 − s)/t_n)，標「Computed · expansion not in paper」；一行小字「g = log: DONeRF spacing」。
- 4:08 兩個小圖並排（回到第 4 段的 contracted 圓盤）：沿一條光線的 s 等距點投到 contracted 球內：在 1 < r < 2 的殼層內等距（論文 Fig. 2 的 orange region），r ≤ 1 內依視差分布、靠近相機較密；照 `D/s_space.csv` 實際資料畫。標「Computed」。
- 4:15 實驗 A 設定卡：三個縮圖示意圖 — (a) 小盒、(b) 巨盒（場景縮成中央一小塊）、(c) contracted 球；上方「same field · same {A.n_samples} samples per ray」。標「Illustration」，卡內文「ep01 hash grid — our choice, not the paper's」。
- 4:25 實驗 A 結果：左 3 組長條（psnr_fg、psnr_bg，每組 3 變體，誤差線＝3 seeds 樣本標準差，`A/final.csv`）；右 `A/recon/*_view{id}.png` 的固定視角並排（朝內 1 張、朝外 1 張，三個變體＋GT）；標「Our experiment · 3 seeds」。
- 4:38 容量長條：三區（near／mid／far）各變體的 `cells_finest` 與 `weight_share`（`A/capacity.csv`），標「Our experiment · finest-level cells used」。
- 4:48 對照小卡：「Paper's own ablation (one scene, one run): without contraction 23.77 vs 24.37 dB, 8.79 vs 7.09 h (TPU v2, 32 cores)」標「Redrawn from Barron et al., Mip-NeRF 360, Table 2, p.8」；下面小字「not our setup — shown for context」。

**實驗分支（A，擇一；每句最多 2 句，不寫因果）**
- `A.verdict = "helps"`：「In our setup, contraction raised background PSNR by X dB over the best bounded box, and the foreground (<on average / in the worst seed>) changed by Y dB. Both bars held in every seed.」（X＝`A.bg_gain_db_mean`；Y＝`A.fg_delta_db_mean`，**用「on average」**，因為 helps 的條件已保證最差 seed 也 ≥ −0.3 dB；Y ≥ 0 時動詞改「was not hurt (+Y dB)」，Y < 0 時用「cost the foreground |Y| dB」）。若 `A.capacity_reading = "doubled"`，再加半句「and gave the foreground about N times more finest-level cells than the huge box」（N＝`A.cells_finest_near_ratio`）；`not_doubled` 與 `n/a` 不加。
- `A.verdict = "partly"`：**只講 `A.partly_reason_primary` 那一句**（優先序 `bg_gain_below_1.0` > `bg_gain_not_every_seed` > `fg_loss_over_0.3` > `fg_loss_not_every_seed`，SPEC §2）：
  - `bg_gain_below_1.0` →「Background PSNR rose by X dB on average, short of our pre-set 1 dB bar」；
  - `bg_gain_not_every_seed` →M ≥ 0：「Background PSNR rose by X dB on average, but in the weakest seed only by M dB」；M < 0：「Background PSNR rose by X dB on average, but in the weakest seed it fell by |M| dB」（M＝`A.bg_gain_db_min`）；
  - `fg_loss_over_0.3` →「Background rose by X dB, but the foreground paid |Y| dB on average」（Y＝`A.fg_delta_db_mean`）；
  - `fg_loss_not_every_seed` →「Background rose by X dB, but in the worst seed the foreground paid |M2| dB」（M2＝`A.fg_delta_db_min`）。
- `A.verdict = "does_not_hold"`：「In our setup, contraction did not change background PSNR by more than 0.3 dB — we measured X dB.」＋「The paper's ablation is a different setup.」
- `A.verdict = "worse"`：「Here contraction made the background |X| dB worse than the best bounded box.」（|X|＝|`A.bg_gain_db_mean`|）
- `A.fg_depth_ok = false` 時另加一句：「Foreground depth error was Z times the best bounded box.」（Z＝`A.fg_depth_ratio`）。
- 不講「是 contraction 造成」：A 同時改了座標映射與取樣間距，旁白用「this setup」（SPEC §8 補充 4）。

**刪減順序**：先刪第 5 點與對照小卡，再刪 D2 的 Eq. 11 展開。

---

## 第 6 段　樣本往哪裡去（一）：proposal 與 online distillation（4:55–6:05，70 秒）

**要講的事**
1. 兩個網路：**proposal MLP**（4 層、256 hidden units，只預測 density、不預測顏色）與 **NeRF MLP**（8 層、1024 hidden units，預測權重與顏色、用來渲染影像）〔facts §4.1、§6.1〕。
2. 流程：proposal 評估兩個階段，每階段 64 個樣本（一次比一次集中）；最後 NeRF MLP 只評估一次、32 個樣本〔facts §6.1〕。【自算】每條光線 proposal 查詢 2 × 64 = 128 次（小網路）、NeRF 32 次（大網路），共 160 次；對比 ep02 的 NeRF 每條光線 64 + 192 = 256 次〔facts §6.1、§9.1〕。
3. 關鍵：proposal **不被影像監督**，只被 NeRF 的權重監督——「online distillation」：兩個網路同時隨機初始化、一起訓練〔facts §4.1〕。論文的推論：用小 MLP 當 proposal 沒有降低精度，暗示蒸餾比 view synthesis 容易〔facts §4.1〕。
4. 怎麼比兩個 histogram：proposal 的區間 (t̂, ŵ) 與 NeRF 的 (t, w) 不需要相同；Eq. 12 把與 NeRF 某個區間重疊的 proposal 權重加起來當上界 bound；Eq. 13 只懲罰「proposal 低估 NeRF」的部分（不對稱），超出是預期的（proposal 較粗、形成上包絡）〔facts §4.2〕。
5. **stop-gradient**：對 NeRF 的輸出加 stop-gradient，讓 NeRF「帶頭」、proposal「跟著」；否則 NeRF 可能為了讓 proposal 好做事而把重建變差〔facts §4.2〕。
6. **我們的縮小版**：proposal 兩階段各 {B.n_samples.prop}、NeRF 階段 {B.n_samples.nerf}（取自 `B/meta.json`；SPEC 設定是論文的 ×0.5），proposal 是 density-only 的小 hash grid、**兩階段共用同一個 proposal field（已定案的選擇，不是論文寫的）**；NeRF 階段另做樣本數加倍的敏感度版本；另外有 annealing（Eq. 18，b = 10）〔facts §3.4〕，沒有 dilation。（SPEC §3）

**論文依據**
- 架構、Fig. 3、「online distillation」、Eq. 12–13、stop-gradient、Fig. 4：〔facts §1.4、§4.1–4.2〕(p.2, p.4–5, p.7)；查詢次數：〔facts §6.1、§9.1〕；annealing Eq. 18：〔facts §3.4〕(p.11)；Fig. 10 的玩具圖解：〔facts §4.3〕(p.13)。
- 【自製實驗】D5：`D/prop_toy.json`；實驗 B：`B/hist_ray.csv`（seed 0 的 (iii)，同一條光線，訓練進度 0%／4%／100%，實際步數取 `B/meta.json`）、`B/violation.csv`、判定 `B.bound_ok`、`B.bound_ok_early`。
- 論文把圖 4 的場景寫成 bicycle〔facts §1.4、§4.2〕——**我們不畫它的圖**，畫我們自己的場景在同一種橫軸、縱軸的版本。

**畫面**
- 4:55 兩個方塊的流程圖：左小「Proposal MLP (density only)」→ 「ŵ」→ 重採樣 → 右大「NeRF MLP (colour + density)」→「w, c」→ 像素顏色；從 NeRF 的 (t, w) 畫一條虛線到 ŵ，標「L_prop · stop-gradient」。角標「Redrawn from Barron et al., Mip-NeRF 360, Fig. 3, p.4 (concept; our own data)」。
- 5:05 並排計數卡：「Mip-NeRF 360: 128 small + 32 big = 160 queries / ray」角標「Computed」（卡內小字純文字「(p.6)」）；「NeRF (ep02): 64 + 192 = 256 queries / ray」角標「Computed」（卡內小字純文字「NeRF p.9, p.17; ep02」）。
- 5:15 Eq. 12–13：一組示意的兩個 histogram（我們自己的玩具資料，標 `D/prop_toy.json` 的情境）；紅色標出 proposal 低估的部分；Eq. 13 逐項標「only penalises under-estimates」。標「Computed」（卡內小字純文字「our toy histograms」）。
- 5:28 D5 結果卡：「same points → max loss A over 200 trials」「16 of 20 shared → loss > 0 in B% of trials」（A＝`D.prop_toy_same_max_loss`、B＝`D.prop_toy_frac_positive_16of20`×100；`D.prop_toy_ok` = true 時卡片加一句「as the bound predicts」，false 時只顯示 A、B，不放判斷詞）。角標「Computed」。
- 5:38 我們自己的 Fig.-4 風格圖：同一條光線，三個時刻（0%／4%／100%）各一格；橫軸 s、縱軸 w/區間寬；黑＝NeRF、黃／橘＝proposal 兩階段（`B/hist_ray.csv`）。標「Our experiment · seed 0, one ray」。
- 5:52 一張小卡：「Our scaled-down version: proposal {B.n_samples.prop} + {B.n_samples.prop}, NeRF {B.n_samples.nerf} (paper: 64 + 64, 32); one shared proposal field」標「Illustration」，卡內文含「our choice, not the paper's」；annealing 一行改放在另一張獨立小卡（分開的面板）：「ŵ^(exponent): 0 → 1 over training (Eq. 18, b = 10)」，角標「Paper · p.11」。

**實驗分支（B 的上包絡量測；旁白一句）**
- `B.bound_ok` = true 且 `B.bound_ok_early` = true：「In our runs the proposal stayed above the NeRF's weights from early on — on average X early on and Y at the end of the NeRF's weight stuck out.」
- `B.bound_ok` = true 且 `B.bound_ok_early` = false：「Early in training the proposal missed X of the NeRF's weight; by the end, only Y.」
- `B.bound_ok` = false：「At the end of training, Y of the NeRF's weight stuck out above the proposal in our runs on average.」（`B.bound_ok_early` 也為 false 時可改說「still」）
- X＝`B.viol_mass_1_early`（4% 進度；實際步數取 `B/meta.json`），Y＝`B.viol_mass_1_final`；皆為三 seed 平均、第 2 階段。旁白不講「為什麼」。

**刪減順序**：先刪第 6 點的 annealing，再把第 4 點縮成一句（Eq. 13 只上畫面）。

---

## 第 7 段　樣本往哪裡去（二）：實驗 B（6:05–7:00，55 秒）

**要講的事**
1. **比較**：(i) 單階段 {B.n_samples.i.big} 個樣本（big 查詢）；(ii) NeRF 式 coarse＋fine（兩個完整網路，合計 {B.n_samples.ii.big} 個 big 查詢，ep02 的做法）；(iii) proposal ＋ NeRF（{B.n_samples.iii.cheap} 個便宜查詢＋{B.n_samples.iii.big} 個 big 查詢）；(iii′) 同 (iii) 但 NeRF 階段樣本數加倍。（各樣本數取自 `B/meta.json`。）全部同一個 field 設定、同樣的座標映射（contraction）、λ = 0。（SPEC §3）
2. **問**：畫 PSNR 對牆鐘時間，(iii) 要多久才追上 (ii) 的最終品質？以及每步的毫秒數。
3. 脈絡（論文，不同設定、不判定）：論文自己的消融把 proposal MLP 拿掉，PSNR 只差 0.11 dB，時間多出約 2.7 倍（18.89 小時對 7.09 小時【自算】）；Blender 資料集上，mip-NeRF 對 Our Model 的訓練時間比 256 hidden units 為 1.55、512 為 2.06，容量越大差距越大【自算】〔facts §8.4、§8.5〕。

**論文依據**
- 取樣數、ℒ_recon 單項、Charbonnier：〔facts §6.1〕；NeRF 的 coarse／fine 兩項等權：〔facts §9.1〕。
- Table 2 D 列（拿掉 proposal MLP；18.89 h、PSNR 24.26）、E 列：〔facts §8.4〕；Table 3 速度比：〔facts §8.5〕（p.14）；論文自己說的「較大容量時速度差距更大」：〔facts §8.5〕。
- 【自製實驗】B：`B/curves.csv`、`B/final.csv`、`B/speedup.csv`、`B/recon/*`、`B/meta.json`；判定：`judgement.json` 的 `B.speed_verdict`、`B.speed_verdict_prime`、`B.quality`、`B.equal_time_diff_db`。

**畫面**
- 6:05 四條曲線（`B/curves.csv`，三 seed 平均加陰影＝±1 樣本標準差）：x 軸 wall-clock（秒，只算訓練迴圈）、y 軸測試 PSNR；顏色固定：(i) 灰、(ii) 藍、(iii) 黃、(iii′) 橘。標「Our experiment · 3 seeds · same field, same contraction」。
- 6:20 在 (ii) 的最終 PSNR 畫一條水平虛線；(iii) 曲線第一次碰到虛線的時間用一個點標出，與 (ii) 最後一個點之間畫一條雙箭頭，旁邊顯示 `speedup`（若 `never_reaches` 就不畫雙箭頭，改畫兩條曲線在 (ii) 的最終牆鐘時間處的垂直差距；若 `B.speed_verdict` = null 就不畫雙箭頭、不顯示倍數，只畫曲線與 (ii) 的最終 PSNR 虛線）。疊加層角標「Our experiment」。
- 6:35 一排小卡：ms／step 四個變體（`B/final.csv`）、每光線查詢數（cheap／big，`B/final.csv`）。標「Our experiment」。
- 6:45 對照小卡：「Paper's own ablation (one scene, MLPs): no proposal MLP, 18.89 h vs 7.09 h (TPU v2, 32 cores) = 2.66×」角標只標「Redrawn from Barron et al., Mip-NeRF 360, Table 2, p.8」；「= 2.66×」是純文字註記「(18.89 / 7.09)」，不另加標籤；下方小字「Different setup — context only」。
- 6:52 seed 0 的固定視角並排渲染（`B/recon/*`：(i)(ii)(iii)＋GT）；標「Our experiment」。

**實驗分支（旁白最多兩句，擇一＋敏感度半句）**
- `B.speed_verdict = "faster"` 且 `B.quality = "same"`：「The proposal version reached the coarse-fine model's final quality in 1/X of the time — X times faster — and ended within 0.3 dB of it.」
- `"faster"` 且 `"iii_worse"`：「…X times faster to get there, but its final PSNR is |Y| dB lower.」（|Y|＝|`B.final_gap_db`|）
- `"faster"` 且 `"iii_better"`：「…X times faster, and it ended Y dB higher.」
- `"somewhat_faster"`：若 `B.speedup_mean` < 1.5：「It was only X times faster — under the 1.5 we set in advance.」；否則（平均 ≥ 1.5 但最慢 seed < 1.2）：M ≥ 1：「It was X times faster on average, but only M times in the slowest seed — our bar for every seed was 1.2.」；M < 1：「It was X times faster on average, but in the slowest seed it was slower (M×) — our bar for every seed was 1.2.」（M＝`B.speedup_min`）
- `"no_gain"`：「It was not meaningfully faster to the same quality: X times, under our 1.1 bar.」
- `B.speed_verdict` = null（SPEC §3 規則 0，依 `B.speed_verdict_reason` 分兩句）：不講倍數。`baseline_not_trained`：「In at least one seed our coarse-fine baseline gained less than 1 dB after our first checkpoint, so we do not report a speed-up.」；`reached_at_first_eval`：「In at least one seed the proposal model had already reached the baseline's final quality at our first checkpoint, so we could not measure the speed-up.」。兩者都列入已知缺點。
- `"never_reaches"`：「In N of 3 seeds it never reached the coarse-fine model's final PSNR within {B.steps} steps; at the same wall-clock it was, on average, |Y| dB below／above it.」（N＝未追上的 seed 數，新增鍵 `B.n_seeds_never_reached`；依 `B.equal_time_diff_db` 正負號選 below／above，|Y| 捨入後為 0 時改說「about the same」）
- 敏感度半句：「With {B.n_samples.iii_prime.big} samples in the last stage: <`B.speed_verdict_prime` 對應的短語：faster／somewhat faster／no faster／never reached；null 時整個半句省略>.」
- X＝`B.speedup_mean`（倍數；`never_reaches` 時不用）、Y＝`B.final_gap_db`（`faster` 分支）或 |`B.equal_time_diff_db`|（`never_reaches` 分支）；皆為三 seed 平均；不與論文的 2.66× 比大小，不寫成「重現了論文」。

**刪減順序**：先刪第 3 點的 Table 3 句，再刪畫面 6:35 的小卡。

---

## 第 8 段　權重怎麼攤開：distortion loss 與實驗 C（7:00–8:15，75 秒）

**要講的事**
1. 病徵：ill-posed 使 NeRF 常出現兩種 artifact——**floaters**（半空中小塊密度高的雲，只為解釋某幾張視角，換個角度看就是模糊的雲）與 **background collapse**（遠處表面被錯誤地表示成靠近相機的半透明雲）〔facts §5〕。
2. **ℒ_dist**（Eq. 14）：沿光線把權重 w_s(u) 在所有點對 (u, v) 上乘起來、再乘距離 |u − v|，然後積分——每條光線「權重彼此隔得多遠」的加權總和；論文說它像 k-means 的 distortion 的連續版〔facts §5〕。最小化它：要嘛全部權重降到 0（光線上沒東西），要嘛把權重集中到盡可能小的區間〔facts §5〕。用的是 **normalized 距離 s**，不是 t（用 t 會把遠處區間的權重放太大、近處幾乎被忽略）〔facts §5〕。
3. **有效率的形式**（Eq. 15）：區間質量兩兩乘上**區間中點**的距離，加上每個區間自身寬度的項：Σ w_i w_j |m_i − m_j| + (1/3) Σ w_i²(s_{i+1} − s_i)〔facts §5〕。【自算】注意：論文把 w_s 寫成「高度 = w_i」，但 Eq. 15 對應的是「高度 = w_i／區間寬」的版本；兩種讀法的數值差很多（toy：0.2767 對 0.0318）〔facts §5、§14.2〕。我們在實驗 D4 驗證這一點。
4. 論文的證據：拿掉 ℒ_dist，PSNR 24.41 對 24.37（+0.04 dB），但視覺上多出 floater；NeRF 原本的「density 加雜訊」比較差（24.00，而且 floater 沒除乾淨）〔facts §8.4 B、C 列〕。
5. **實驗 C**：我們把 λ 設成 0、0.01（論文值）、0.1；訓練影像用 10 張（容易長 floater）與 120 張。量**floater 質量**（落在 GT 表面前方超過 X 的權重）、緊緻度、前景深度、PSNR。（SPEC §1.5、§4）

**論文依據**
- Eq. 14–15、Fig. 5、Fig. 6、floaters／background collapse：〔facts §5〕(p.6)；λ = 0.01：〔facts §5、§6.1〕；Table 2 B、C 列與文字：〔facts §8.4〕(p.7–8)；Eq. 14 與 15 的差異：〔facts §14.2〕。
- 【自製實驗】D4：`D/eq15_check.csv`、`D/eq15_summary.json`（判定 `D.eq15_ok`、`D.eq15_toy_matches_facts`）；實驗 C：`C/final.csv`、`C/curves.csv`、`C/ray_profiles.csv`、`C/recon/*`、`C/rays.json`、`C/views_10.json`、`judgement.json` 的 `C.*`。

**畫面**
- 7:00 一條光線上的權重長條，兩種版本並排：「spread out」與「compact」；上方各顯示 Eq. 15 的值（由 Manim 以 Eq. 15 直接算，示意權重取 facts §5 的玩具 w = [0.2, 0.5, 0.3]、s = [0, 1/4, 1/2, 1]，其值須等於 0.2766667；程式內核對，不一致印 `MISMATCH`）。標「Computed · Eq. 15」。
- 7:12 Eq. 14（積分形式）→ Eq. 15（兩項）以 MathTex 轉換；兩項分別高亮「midpoints」與「interval widths」；公式面板角標「Paper · Eq. 14–15, p.6」。另有一張獨立小卡（分開的面板）「w_s = w / width in Eq. 14's integral (paper's text: height = w) — see episode notes」，角標「Our reading」。
- 7:22 D4 小圖：1 000 組隨機 histogram，Eq. 15 對 Eq. 14（密度解讀）的相對誤差分布，與字面解讀的差異分布（`D/eq15_check.csv`）。標「Computed」。（依 `D.eq15_ok` 顯示或只顯示數字。）
- 7:30 我們場景的 floater 示意：一條光線的權重剖面（`C/ray_profiles.csv`，N = 10、λ = 0 對 0.01），GT 表面一條垂直虛線，表面前方超過 X 的區域塗淡色並標「floater mass」；標「Our experiment · seed 0」。
- 7:42 結果並排：N = 10 與 N = 120 各一組長條（λ = 0、0.01、0.1 的 `floater_front_mean`，誤差線 3 seeds 樣本標準差），下方一排小字：`psnr_all`、`dist15_mean`（`C/final.csv`）。標「Our experiment · 3 seeds」。
- 7:55 渲染／深度並排（`C/recon/n10_lam0_view{id}.png`、`n10_lam0.01_view{id}.png` 與 `_depth.png`）；標「Our experiment · 10 training photos」。
- 8:05 對照小卡：「Paper's ablation (one scene): without L_dist 24.41 vs 24.37 dB — floaters show in the depth maps, not in PSNR」標「Redrawn from Barron et al., Mip-NeRF 360, Table 2, p.8」。

**實驗分支（旁白擇一，主設定 N = 10；再加 N = 120 一句；每句不寫因果）**
- `C.N10.verdict = "removes"`：「With 10 photos, adding the distortion loss cut the floater mass by X% while PSNR moved by only Y dB.」
- `"removes_and_improves"`：「…cut the floater mass by X%, and PSNR rose by Y dB.」
- `"costs_quality"`：「…cut the floater mass by X%, but PSNR fell by |Y| dB.」（|Y|＝|`C.Nxx.dpsnr1_mean`|）
- `"partly"`（兩種句型，依 `C.Nxx.rel1_mean` 選）：若 `rel1_mean` ≤ −0.30（平均達標但 seed 不夠）：「…cut the floater mass by X% on average, but by 30% or more in only N of 3 seeds.」（N＝`C.Nxx.n_seeds_rel1_le_m30`）；否則：「…cut the floater mass by X% — short of the 30% we set in advance.」
- `"no_effect"`：`C.Nxx.rel1_mean` > 0：「…did not reduce the floater mass: it rose by X%.」；≤ 0：「…did not reduce the floater mass: it fell by only X%.」（X＝|`C.Nxx.rel1_mean`|×100）
- `"not_testable"`：「Without the loss, our floater mass was only F — too small to judge.」
- N = 120 一句（`C.N120.verdict`，同樣六種措辭，句首「With all 120 photos,」）。
- 條件式半句：`C.N10.compact` = true →「The per-ray spread (Eq. 15) fell by W%.」；false →「The per-ray spread (Eq. 15) did not fall by 20%.」；`C.N10.fg_depth_worse` = true →「Foreground depth got Z times worse.」（此時**不得**說「更準」）；`C.N10.monotone` 與 λ = 0.1 只在有餘裕時用一句報數字：「At 0.1 the floater mass was F2.」
- X＝|`C.Nxx.rel1_mean`|×100、Y＝`C.Nxx.dpsnr1_mean`、W＝(1 − `C.Nxx.dist15_ratio`)×100、Z＝`C.Nxx.fg_depth_ratio`、F＝`C.Nxx.F0_mean`、F2＝`C.Nxx.F2_mean`（Nxx 依句首的 N）；論文的「PSNR 幾乎不動」是論文自己的消融，旁白只放對照、不說「我們重現了它」。

**刪減順序**：先刪 7:22 的 D4 圖與第 3 點的「兩種讀法差很多」（改只在畫面註明），再刪第 1 點的 background collapse。

---

## 第 9 段　論文自己的結果：Table 1、「57%」、Table 2（8:15–9:15，60 秒）

**要講的事**
1. 資料：作者自己拍的 9 個場景（5 個戶外、4 個室內），每個有複雜的中央物件加細節豐富的背景；每場景 100–330 張，1/8 當測試〔facts §7.1〕。
2. **Table 1**：Our Model PSNR 27.69／SSIM 0.792／LPIPS 0.237，訓練 6.89 小時、9.9M 參數；mip-NeRF 24.04／0.616／0.441，3.17 小時、0.7M；兩者時間比 2.17；放大 MLP 的 mip-NeRF 26.19（22.71 小時）、NeRF++ 26.39（19.88 小時），約慢 3 倍卻仍較低〔facts §8.2〕。時間是 TPU v2 32 cores〔facts §6.2〕。
3. **「57%」怎麼來**：論文只說均方誤差降低 57%，沒寫算法。我們唯一重現的做法：用平均 PSNR 差 27.69 − 24.04 = 3.65 dB，換成 MSE 比 10^(−0.365) = 0.4315 → 減少 56.85%【自算】；若改成「九個場景的 MSE 平均後再比」，是 48.57%；逐場景從 31.77%（treehill）到 76.72%（bonsai）〔facts §8.3〕。所以 57% 是個整體宣稱，不是每個場景都是。
4. **Table 2**（只有 bicycle 一個場景、每項單次）：拿掉 ℒ_prop 掉 3.88 dB；沒有 contraction 掉 0.60 dB（時間 1.24 倍）；拿掉 ℒ_dist 反而 +0.04 dB；小 NeRF MLP 掉 1.57 dB（時間 0.61 倍）〔facts §8.4〕。
5. **LPIPS 沒贏**：Stable View Synthesis 的 LPIPS 是 0.211，比 Our Model 的 0.237 好；論文歸因於 SVS 直接最小化類似 LPIPS 的 perceptual loss，並主張 LPIPS 在此不可靠〔facts §8.2、§8.8〕。逐場景，SVS 在九個場景的 LPIPS 有八個較低【自算】〔facts §8.6〕。

**論文依據**
- Table 1、文字、換算：〔facts §8.2〕(p.7)；57%：〔facts §8.3〕(p.1, p.7, p.8)；逐場景：〔facts §8.3、§8.6〕(p.17, Table 5)；Table 2：〔facts §8.4〕(p.8)；資料集：〔facts §7.1〕；LPIPS 論述與 SVS：〔facts §8.2、§8.8、§14.7〕。
- 注意：Table 2 的 Complete Model 與 Table 5 的 bicycle 數字有小差距（SSIM 0.687 對 0.685）〔facts §14.5〕——畫面一律照 Table 1／Table 2 原表，不混用。
- 不引：15×、40×、300%（〔facts §14.1、§14.9、§14.4〕）；Table 1 的「NeRF」列是論文的重現設定，不是 NeRF 原論文的網路〔facts §14.13〕，畫面標「NeRF (this paper's setup)」。

**畫面**
- 8:15 Table 1 重畫（重新排版，**不是截圖**）：七列（NeRF、mip-NeRF、NeRF++、SVS、mip-NeRF bigger、NeRF++ bigger、Our Model）三欄 PSNR／LPIPS／Time，其他列淡化；Our Model 列高亮；欄頭下標「TPU v2 · 32 cores」。出處「Redrawn from Barron et al., Mip-NeRF 360, Table 1, p.7」，標「Redrawn from」。
- 8:28 兩條長條：「mip-NeRF 3.17 h」「Our Model 6.89 h」，中間「× 2.17」，下方小字「TPU v2, 32 cores (paper's setup)」（純文字）；右邊「9.9M vs 0.7M parameters」。標「Computed」（倍數）。
- 8:35 57% 解剖：三行算式——「27.69 − 24.04 = 3.65 dB」→「MSE ratio 10^(−0.365) = 0.4315」→「56.85% ≈ 57%」；下方一條 9 個點的小圖（逐場景 MSE 降幅，bicycle 46.05% … bonsai 76.72%），treehill 31.77% 與 bonsai 76.72% 標出；旁邊「per-scene MSE, then average: 48.57%」；底部「The paper does not say how 57% is computed」。只標「Computed」；出處「numbers from pp.1, 7, 17 (Tables 1, 5)」是純文字小字，不是標籤。
- 8:45 Table 2 重畫：九列＋ Complete Model，欄為 PSNR、ΔPSNR（對 24.37）、Time；A、B、F、H 高亮；欄頭「one scene (bicycle) · single runs · Time: TPU v2, 32 cores」。標「Redrawn from Barron et al., Mip-NeRF 360, Table 2, p.8」，ΔPSNR 欄做成獨立的側欄面板（視覺上分開），角標「Computed」。
- 8:55 LPIPS 一行：「Stable View Synthesis 0.211 · Our Model 0.237」＋小字「SVS was trained with an LPIPS-like loss」標「Paper」。

**刪減順序**：先刪第 5 點的逐場景句，再刪畫面 8:28 的參數量。

---

## 第 10 段　論文沒說的、我們的限制、記分卡、出處（9:15–10:00，45 秒）

**要講的事**
1. **論文自己承認**：細輪輻之類的細結構可能漏掉；相機離場景中心太遠時品質可能下降；和多數 NeRF 一樣要在加速器上訓練數小時〔facts §11〕。
2. **論文沒給**：渲染速度、重複實驗與變異數（表都是單次數字）、λ 與 annealing 參數的敏感度、L／t_n／t_f〔facts §13〕。也沒提過 Instant-NGP——兩者怎麼比，是我們的事，不是作者的〔facts §9.3〕。
3. **我們量到的**（記分卡，每列一句，由 `judgement.json` 的鍵填；措辭固定，見下）：contraction、proposal、distortion loss 各在我們的縮小版裡有沒有用。
4. **我們的限制**：縮小版（hash grid field、合成場景、每個 run {A.steps} 步）；三個 seed；contraction 與視差間距一起動；結果不能代替論文的結論。
5. 出處卡（停 5 秒）。

**論文依據**
- Limitations 與其他限制：〔facts §11〕(p.8、p.14–15)；沒給的東西：〔facts §13.1、§13.2、§13.10、§13.13、§13.15〕；Instant-NGP：〔facts §9.3〕；授權：〔facts §12〕。
- 記分卡：`judgement.json` 的 `A.verdict`、`B.speed_verdict`、`C.primary`（其餘鍵只在 `summary.md`）。

**記分卡的固定措辭**（畫面短語與旁白一致；英文）
| 鍵與值 | 短語 |
|---|---|
| `A.verdict`＝helps／partly／does_not_hold／worse | held up in our setup／partly held up／did not show up／went the other way |
| `B.speed_verdict`＝faster／somewhat_faster／no_gain／never_reaches | faster to the same quality／a little faster／no faster／did not reach the same quality；null → 「speed-up not measurable」 |
| `C.primary`＝removes／removes_and_improves／partly／costs_quality／no_effect／not_testable | cut floaters／cut floaters, PSNR up／partly cut floaters／cut floaters, cost PSNR／no visible effect／nothing to remove |

**畫面**
- 9:15 三張「論文自述的限制」小卡（細結構、離中心太遠、訓練數小時），每張一句；每張卡各標「Paper · p.8」。
- 9:23 「Not in the paper」清單四行：「rendering speed」「variance across runs」「sensitivity of λ, a, b」「t_n, t_f, L」；一行小字「and no mention of Instant-NGP」。標「Paper」。出處小字「p.1–15, see notes」（純文字，不是標籤）。
- 9:31 **記分卡**：三列「Contraction ／ Proposal network ／ Distortion loss」，各填入上表短語與關鍵數字（`A.bg_gain_db_mean`、`B.speedup_mean` 或 `B.equal_time_diff_db`（`B.speed_verdict` = null 時不填數字）、`C.N10.rel1_mean`）；右下小字「ours: a scaled-down version, tiny field, synthetic scene — not a replacement for the paper's results」。標「Our experiment」。
- 9:40 偏離清單三行：「Field: ep01 hash grid, not the paper's 8×1024 MLP」「Data: one synthetic scene, {common.resolution}² pixels, {A.steps} steps per run」「Samples: fewer than the paper's 64/64/32 (actual values from meta.json)」。標「Illustration」，卡內文「our choices, not the paper's」。
- 9:50 出處卡（停到 10:00；**這是規則中唯一不帶標籤的元素**，即結尾的出處卡）：
  - Barron, Mildenhall, Verbin, Srinivasan, Hedman, *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*, arXiv:2111.12077 v3 (2022-03-25)
  - 前兩集：NeRF arXiv:2003.08934；Instant-NGP arXiv:2201.05989
  - 論文圖表皆為重畫；標「Our experiment」的畫面與數字由本頻道程式與自製場景產生；標「Computed」的數字為本頻道計算
  - 本片未使用作者的程式碼、權重、資料或圖片。

**預告**：沒有（系列下一集尚未定案，待辦第 4 條）；旁白最後一句收在記分卡，不寫預告。

**刪減順序**：先刪 9:23 的「Not in the paper」第 4 行，再縮第 1 點成兩張卡。

---

## 自製實驗規格

以 [exp/SPEC.md](exp/SPEC.md) 為準（本節只整理「哪一段用哪個輸出」，規格有衝突時以 SPEC 為準）。

**共同設定（摘要）**：自己寫的純 PyTorch（`scene.py`、`field.py`、`render3.py`；**不使用也不參考**作者的 mipnerf／multinerf、nerfstudio、torch-ngp、instant-ngp、tiny-cuda-nn）；自製解析式**無界**場景（中央物件群 R_obj = 0.35、無限地面、8 個遠方物件在 10–100 倍 R_obj、天空只由方向決定）；{common.resolution} × {common.resolution}、訓練 120／測試 24、70% 朝內 30% 朝外的 360° 軌道；field＝ep01／ep02 的 hash grid（L = 16、T = 2¹⁹、N_max = 1024）；Charbonnier；batch {A.batch_rays} 條光線；{A.steps} 步（以上為 SPEC 的設定攝要；算力設定以各 `meta.json` 為準，S3 可調）；3 seeds（0、1、2）；遮罩 `fg`／`bg` 由 id 圖決定；floater 指標＝GT 表面前方超過 max(0.03, 5%·t*) 的權重質量。

**與論文的偏離**（兩個檔案都要列、影片也要說）：field（hash grid ≠ 8×1024 MLP）、輸入（點 ≠ Gaussian，沒有 IPE）、規模（{A.steps} 步、batch {A.batch_rays} 條光線、學習率不衰減 ≠ 25 萬步、batch 2¹⁴、log-linear 衰減；步數與 batch 為 SPEC 設定、S3 可調，以 `meta.json` 為準）、取樣數（SPEC 設定為論文的 ×0.5：{B.n_samples.prop}／{B.n_samples.prop}／{B.n_samples.nerf} 與 NeRF 式 {B.n_samples.ii.big}，取自 `B/meta.json`）、proposal 兩階段共用同一個 proposal field（我們的已定案選擇，論文沒寫）、資料（1 個合成場景 ≠ 9 個真實場景）、重採樣細節（只有 annealing，沒有 dilation）、評測（PSNR＋遮罩＋深度＋floater，沒有 SSIM／LPIPS）、t_n／t_f（我們自訂 0.2／1000，論文沒給）。

| 實驗 | 用在 | 輸出檔 | 本大綱的用途 |
|---|---|---|---|
| hero | 1 | `hero/turntable/`、`hero/turntable_out/`（RGB、`med` 深度、GT）、`hero/meta.json`（SPEC §7 已刪除 `progress/`、`trainviews/`，本集不用） | 第 1 段 hook 的朝內／朝外轉圈 |
| A | 5、10 | `A/curves.csv`、`A/final.csv`、`A/capacity.csv`、`A/recon/*`、`A/meta.json`；判定 `A.verdict`、`A.partly_reason_primary`、`A.fg_depth_ok`、`A.capacity_reading`，數值 `A.bg_gain_db_*`、`A.fg_delta_db_*`、`A.cells_finest_near_ratio`、`A.fg_depth_ratio` | 參數化對照；記分卡 |
| B | 6、7、10 | `B/curves.csv`、`B/final.csv`、`B/speedup.csv`、`B/violation.csv`、`B/hist_ray.csv`、`B/recon/*`；判定 `B.speed_verdict`、`B.speed_verdict_prime`、`B.quality`、`B.equal_time_diff_db`、`B.bound_ok`、`B.bound_ok_early` | proposal 的上包絡、速度對品質；記分卡 |
| C | 8、10 | `C/final.csv`、`C/curves.csv`、`C/ray_profiles.csv`、`C/recon/*`、`C/rays.json`、`C/views_10.json`；判定 `C.N10.*`、`C.N120.*`、`C.primary`、`C.secondary` | floater 與緊緻度；記分卡 |
| D | 4（D1、D3）、5（D2）、6（D5）、8（D4） | `D/contract_grid.csv`、`D/contract_profile.csv`、`D/contract_checks.json`、`D/s_space.csv`、`D/kalman.csv`、`D/eq15_check.csv`、`D/prop_toy.json`；判定 `D.*` | 各段的 Computed 畫面與數字 |
| E（選做） | 預設不放 | `E/final.csv`、`E/recon/*`；判定 `E.verdict` | 預算夠才做；沒做就不提 |

---

## 寫逐字稿前的待辦／疑點

1. **venue**：「CVPR 2022」是外部常識【推定】，facts 兩個來源都沒有〔facts §0〕。要在畫面或旁白寫會議名之前，要另查官方（例如 CVPR 的開放論文頁），並把查到的來源寫進 facts.md；在那之前出處卡只寫 arXiv 編號與日期。
2. **Eq. 14 與 Eq. 15 的 w_s 定義不一致**〔facts §14.2〕：第 8 段的畫面依 Eq. 15 的形式與密度解讀畫，並在畫面註明；實驗 D4 的判定（`D.eq15_ok`）出來之前，旁白不寫「論文錯了」，只說「兩種讀法的數值不同」。
3. **「57%」措辭**：旁白只說「the paper reports 57%」「we can reproduce it from the mean PSNR gap」「per-scene it ranges from 32% to 77%」，**不說**論文是逐像素 MSE 平均的結果〔facts §8.3〕。講稿階段逐字核對。
4. **下一集預告**：本系列第四集（以及這一集收尾要預告什麼）尚未定案；facts 沒有可引的下一篇。先不放預告；使用者定案後再補一句（只用篇名、作者、編號）。
5. **t_n、t_f、L、g 的選擇**：論文沒給 t_n、t_f、L〔facts §13〕；SPEC 用 t_n = 0.2、t_f = 1000、g = 1/x（論文本文的選擇）。這些都是我們的設定，畫面要標。
6. **Gaussian 的公式**：facts 沒有收 mip-NeRF 的 conical-frustum 高斯公式（只收 Eq. 1 與 Eq. 8–9）。D3 與選做 E 用我們**自己的** Gaussian，畫面標「our own Gaussians, not mip-NeRF's frustum formula」；若要展示 mip-NeRF 本身的公式，得另讀 mip-NeRF 並更新 facts（目前不做）。
7. **proposal 兩階段是否共用同一個網路**：論文沒寫〔facts §6.1〕；SPEC §3 的 (iii) 用同一個 proposal field 兩階段共用——**已定案**（2026-12-03，是模型選擇、不是算力設定，S3 不可改），列入 README 偏離與第 6 段畫面卡（「our choice, not the paper's」）。
8. **主設定 NeRF 階段只有 {B.n_samples.iii.big} 個樣本**可能太少：SPEC 已另設 (iii′)＝{B.n_samples.iii_prime.big} 作敏感度；講稿要同時報兩者（第 7 段分支的「敏感度半句」）。
9. **hero 的品質未知**：第 1 段的 turntable 在實驗前不知道好不好看；第 1 段旁白不評價品質，只說「this is our scaled-down reconstruction」。若 hero 失敗到不能放，第 1 段改放 GT 轉圈（`hero/turntable/gt_*.png`），旁白相應改成「this is our test scene」。
10. **旁白字數**：每段的字數容量是估計；講稿階段用實際字數重算，分支取最長的一支；超過就照各段末的刪減順序刪。
11. **畫面的「Redrawn from … Fig. N」**：我們重畫的 Fig. 2、3 概念圖是用自己的資料與配色畫的，不複製論文版面；標籤寫成「Redrawn from Barron et al., Mip-NeRF 360, Fig. N, p.X (concept; our own data)」，以誠實標明概念來自哪裡（Fig. 4 風格圖是我們自己場景的實驗輸出，標「Our experiment」，不標 Redrawn）。
12. **訓練時間不可並列**：論文的小時數（TPU v2 32 cores）與我們的秒數、NeRF 的 V100、NGP 的數字不在同一個畫面上相除〔facts §14.14〕。
13. **重查版本**：開拍前重查 arXiv:2111.12077 是否有 v4 以上；若有，逐項比對本大綱與 facts.md。
14. **NeRF 列的標法**：Table 1 的「NeRF」是論文的重現設定（JaxNeRF＋額外 PE 頻率），畫面標「NeRF (this paper's setup)」〔facts §14.13〕。
15. **參數量**：Table 1 寫 9.9M，Table 2 與 Table 6 寫 9.0M、文字寫「10 million」〔facts §13.5〕；第 9 段只用 Table 1 的 9.9M 對 0.7M，並在畫面註明來源表。
16. **選做 E**：預算若不足不做；影片預設不放、也不在旁白提起（SPEC §6）。

> 2026-12-03 S2 初稿（本檔與 `exp/SPEC.md` 同日；SPEC 的門檻在任何 run 之前寫下）。自製實驗數字全部待填；寫逐字稿時旁白數字一律從 `exp/summary.md` 取、分支一律由 `exp/judgement.json` 決定。
