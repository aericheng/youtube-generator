# 系列 4 第二集大綱：把 hash 表搬進 3D——NeRF 怎麼從照片重建一個場景

> 這是分段大綱，不是逐字稿。格式沿用 [../ep01/outline.md](../ep01/outline.md)。已定案：純 Manim 深色風格、3Blue1Brown 式解說結構、英文旁白＋英文畫面文字＋中文 CC。本大綱用中文描述畫面；會上畫面的標籤一律附英文寫法（「」內的英文）。

## 來源與使用規則

- **論文一（本集主角）**：Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. arXiv 2003.08934 **v2**（2020-08-03），https://arxiv.org/abs/2003.08934 ；arXiv Comments 寫 ECCV 2020 (oral)。PDF `s4/ep02/paper-nerf.pdf`，25 頁，p.N＝PDF 第 N 頁＝頁首印的頁碼。出處寫成 **(NeRF p.N, …)**。
- **論文二（上一集）**：Müller et al. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. arXiv 2201.05989 v2，PDF `s4/ep01/paper.pdf`，15 頁，p.N＝期刊頁 102:N。出處寫成 **(NGP p.N, …)**。
- **下一集的論文（只用於預告）**：Barron et al. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. arXiv:2111.12077（facts.md 第 15 節第 4 條）。本集只引用篇名、作者、編號，不對內容做任何斷言。
- **事實表**：[facts.md](facts.md)（本集）。大綱裡的論文數字、公式、引句全部取自那裡（含第 15 節「大綱階段補充」）。
- **授權**（facts.md 第 12 節）：
  - NeRF 論文：arXiv non-exclusive license 1.0（非 CC）；PDF 上沒有「Not for redistribution」字樣，但 arXiv 只取得散布權。Instant-NGP PDF p.1 有「Not for redistribution」。兩篇的圖表**一律重畫**，畫面角落標「Redrawn from arXiv:XXXX.XXXXX Fig./Table N, p.N」，不截圖、不轉載 PDF。
  - NeRF 論文裡的照片與 Blender 合成場景（Lego、Ship、Drums 等 8 個模型來自 Blend Swap 使用者，各模型授權論文沒寫，NeRF p.14–15）、LLFF 真實場景：**連重畫都不用**。NeRF 資料集（Google Drive 的 `nerf_synthetic.zip` 等）的授權文字未讀到，不使用。
  - NeRF 官方程式碼 bmild/nerf 是 MIT License；本頻道仍一律自製程式與畫面，不使用其程式、資料或預訓練權重。
  - Instant-NGP 官方程式碼 NVlabs/instant-ngp（NVIDIA Source Code License，非商用）**不使用**；我們的實驗程式也不參考 tiny-cuda-nn、torch-ngp、nerf-pytorch、nerfstudio（SPEC.md 共同設定）。
  - 不使用 3Blue1Brown 的任何素材（程式碼、配色檔、音樂、片段）。
  - 結果畫面只用我們自己程式的輸出：場景由 `s4/ep02/exp/scene.py` 用解析幾何定義並自己 ray trace（方塊、球、三根細柱、橫桿、地面；方塊側面貼第一集我們自己畫的 poster）。
- **本大綱的標記**（沿用第一集）：
  - 「(NeRF p.N, §／Table／Fig.／Eq.)」「(NGP p.N, …)」＝論文原文，可回 PDF 核對。
  - 【自製實驗】＝我們自己跑的數字或畫面；規格以 [exp/SPEC.md](exp/SPEC.md) 為準。數字還沒出來的寫成【自製實驗，待填：<檔名｜欄位｜篩選>】；旁白最後用的數字只從 `exp/summary.md`（由 `summarize.py` 從 CSV 產生）取。畫面標「Our experiment」。
  - 【自算】＝論文沒寫、我們依論文公式或數字計算的；畫面標「Computed」。
  - 【推定】＝論文沒明說、我們依上下文推斷的；旁白用「we read this as…」「our guess is…」的語氣，畫面標「Our reading」。
  - 示意圖（不是任何資料畫出來的）畫面標「Illustration」。
  - 「原型，僅供參考」＝`exp/proto/README.md` 的 seed 0 原型數字，只當預期值，**不可**上畫面、進旁白或當判斷門檻。
- **深度的兩種定義**（SPEC.md 共同設定）：`exp`＝期望深度 Σ w_i · t̄_i（t̄_i 取區間中點，**沒有**除以 Σw）；`med`＝沿光線累積透射率 T 降到 0.5 的位置。實驗 D 另報 `expn`＝E[t] / Σw 與 `acc_med`（Σw 的中位數）。本大綱每個用到深度的地方都註明用哪一種：**深度圖一律用 `med`**；旁白提到 `exp` 時一律說「expected depth」。各 CSV 的深度欄位命名照 SPEC 實驗 A（`exp_*`／`med_*`，`mae`、`abs_med`、`signed_med`）。
- **NeRF 平均 PSNR**：NeRF 自己的表寫 31.01 (NeRF p.10, Table 1；p.14, Table 2)，NGP Table 2 寫 31.005 (NGP p.10)，數字同源（facts.md 第 14 節第 2 條）。畫面上各表照原值並各自標出處；旁白一律說「about 31」。

## 這一集自己的觀點

1. **幾何是多視角一致性的副產品，沒有任何 3D 監督**。NeRF 的 loss 只比像素顏色 (NeRF p.9, Eq. 6)；論文對「為什麼還學得出幾何」只有一句直覺說法 (NeRF p.2, §1)，沒有形式化條件（facts.md 第 13 節第 3 條）。我們的場景是自己用解析幾何造的，所以手上有網路**從沒看過**的 GT 幾何，可以直接量它長出來的密度切面與深度（實驗 C），並看照片變少時結果怎麼變（實驗 B，結果是什麼講什麼）。
2. **回答第一集留下的問題**：Instant-NGP 說碰撞時「可見表面上的點」梯度大、會主導平均，理由是可見度與密度都乘到梯度上 (NGP p.5, §3；facts.md 第 15 節第 1 條)。第一集在 2D 影像上——2D 圖片沒有空白空間，要人工把一半像素的權重調低才看得到這個效果。在 3D 裡，NGP 的 density MLP 輸出的是 log 密度 (NGP p.9, §5.4)，我們的程式也是（`trunc_exp`）。在這種參數化下，每個樣本收到的修正，顏色那條路正比於權重 w_k = T_k α_k，密度那條路（對 log σ_k 求導）每個顏色通道最多也是 w_k【自算】（SPEC.md 判定門檻第 13 條；第 5 段用心算例子算給觀眾看）。我們的讀法【推定】：論文說的「可見度」與「密度」對到權重 w_k = T_k α_k 的兩個因子（T_k＝還沒被前面擋掉的比例，α_k＝這個樣本自己的不透明度）；空氣樣本 α ≈ 0、被擋住的樣本 T ≈ 0，兩種情況 w 都接近 0，修正量也就接近 0——這是我們的推導，論文沒寫這條式子。（備查，不上畫面：密度那條路的實際值是 T_k · τ e^{−τ} · […]，τ = σ_k δ_k；它在 τ = 1 最大，樣本很不透明時反而變小，所以不能說「越密梯度越大」，只能說「不超過 w」。）但上界不等於實際占比，而且 hash 表的每一列由很多格點共用；再加上我們的模型在初始化時密度到處一樣（均勻的一層霧，見第 7 段第 5 點的依據），空的地方一開始也有權重，所以仍要直接量總梯度：表面附近的格點 vs 空白空間的格點，個數、被取樣次數與梯度各占多少（實驗 E）。量到什麼講什麼。
3. **回頭看原始數字**：Instant-NGP 說 hash encoding 帶來「20–60×」(NGP p.10)，但用同一張 Table 2 的平均 PSNR 檢查，只有 20× 那端對得上（facts.md 第 14 節第 11 條）；NeRF 自己寫單張 V100 約 1–2 天 (NeRF p.9)，Instant-NGP 的表把它標成「∼hours」(NGP p.10, Table 2)。
4. **NeRF 自己的消融**：在 PSNR 上，拿掉 view dependence 掉 3.35 dB，比拿掉 positional encoding 的 2.24 dB 還多【自算】(NeRF p.14, Table 2)；論文把兩者並列為最大的好處 (NeRF p.13, §6.4)。我們用實驗 F 在自己的場景上重做「拿掉方向」，依 SPEC.md 判定門檻第 2、11 條決定上不上畫面與措辭。
5. **深度要看你怎麼定義**：原型裡，hash 模型的期望深度系統性地比真實表面近，且隨訓練取樣數改變（原型，僅供參考；原型的期望深度用區間起點、未除以 Σw）。SPEC 記錄的獨立程式審查診斷是：hash 模型 T = 0.5 的位置幾乎沒有偏移，期望深度偏近來自表面前方的一段權重尾巴；這個診斷還沒經過正式實驗。另一個可能的來源是期望深度沒有除以 Σw（光線沒被完全擋住時，剩下的部分會把期望深度往相機拉）。實驗 D 正式量 `exp`、`expn`、`med`、`acc_med` 與表面前方的權重比例，結論依 SPEC.md 判定門檻第 6 條分支（第 9 段），原因沒有另外證據前一律標【推定】。

## 先備知識（觀眾需要知道的）

- 第一集的內容：多解析度格子、hash 表與碰撞、雙線性內插、小 MLP 解碼、PSNR（峰值訊噪比，單位 dB，越高越像）。第 6 段會用幾秒重播第一集的核心畫面。
- MLP、loss、梯度下降是什麼。
- **不需要**懂相機模型或電腦圖學：針孔相機、光線、volume rendering 都在第 3、4 段從頭教。

## 總長與分段

總長約 10 分 40 秒（640 秒；上限 10 分 45 秒）。第一集成品是 10 分 18 秒。

| 段 | 時間 | 秒數 | 預估旁白字數／容量 | 內容 |
|----|------|------|------|------|
| 1 | 0:00–0:50 | 50 | 120／125 | hook：100 張照片 → 沒拍過的角度＋一張深度圖；更正上一集的「a handful」 |
| 2 | 0:50–1:45 | 55 | 117／137.5 | 直覺一：場景是一個函數（位置, 方向）→（密度, 顏色） |
| 3 | 1:45–2:50 | 65 | 143／162.5 | 直覺二：一個像素是一條光線 |
| 4 | 2:50–4:20 | 90 | 205／225 | 動畫推導：把一串樣本變成一個顏色（含心算例子、C3） |
| 5 | 4:20–5:45 | 85 | 207／212.5 | 動畫推導：沒有人教它 3D，幾何從哪來（修正量受 w 限制、多視角、實驗 C、B） |
| 6 | 5:45–6:55 | 70 | 150／175 | 把表搬進 3D：8 個角、兩個小 MLP、方向重不重要 |
| 7 | 6:55–8:00 | 65 | 157／162.5 | 回答上一集的問題：表面真的主導碰撞的梯度嗎 |
| 8 | 8:00–9:15 | 75 | 168／187.5 | 實際結果：我們的對照＋論文的表＋回頭看原始數字 |
| 9 | 9:15–10:15 | 60 | 139／150 | 限制（含實驗 D：期望深度） |
| 10 | 10:15–10:40 | 25 | 54／62.5 | 收尾、預告與出處 |

【自算】50＋55＋65＋90＋85＋70＋65＋75＋60＋25＝640 秒＝10 分 40 秒 ≤ 645 秒。各段秒數不隨實驗結果改變：實驗 F 過不過門檻都是一句旁白（只差有沒有對照畫面），E3 預設不佔旁白。

【自算】旁白字數估算法：英文旁白每分鐘約 150 字＝每秒 2.5 字，容量＝秒數 × 2.5。每段依「要講的事」寫一份英文旁白草稿（分支取最長的一支；待填的數字每個算 3 字），用程式數字數；各段「要講的事」後面的【自算】行列出逐點字數。草稿不放進大綱，寫逐字稿時以實際字數重算（最後一節第 6 條）。

---

## 第 1 段　hook：100 張照片 → 沒拍過的角度＋一張深度圖（0:00–0:50，50 秒）

**要講的事**
1. 給你 100 張照片，以及每張照片拍攝時相機在哪裡、朝哪裡、焦距多少（相機位姿與內參）。除此之外什麼都沒有：沒有 3D 模型、沒有深度、沒有量測。
2. **更正上一集**（一句、誠實的語氣）：上一集結尾說「a handful of photos」；實際上我們用的是 100 張。照片變少會怎樣，第 5 段會看到。
3. 訓練完之後，網路能畫出一個**從沒拍過**的角度，還順便給出一張深度圖——它從頭到尾沒看過任何深度資料。
4. 這個方法叫 NeRF。原論文在單張 V100 上，一個場景大約要訓練 1–2 天；上一集的 Instant-NGP，表上的訓練時間是幾秒到幾分鐘（兩篇各自報告的時間；實作不同，Instant-NGP 的表也沒寫用哪張顯卡，所以不能直接相除）。
5. 本集三件事：NeRF 怎麼把照片變成場景；上一集那張 hash 表搬進 3D 之後做了什麼；以及上一集沒答完的問題。

【自算】預估英文旁白：點 1 約 30＋點 2 約 22＋點 3 約 20＋點 4 約 28＋點 5 約 20＝120 字 ≤ 容量 50 × 2.5＝125 字。

**論文依據**
- 「the only input required to optimize our representation is a set of images with known camera poses」(NeRF p.1, Abstract)。合成資料用 ground truth 的 camera poses、intrinsics 與 bounds (NeRF p.9, §5.3)——所以第 1 點把焦距（內參）也講進去；我們的 `hero/trainviews/cameras.json` 也存了焦距（SPEC.md hero）。
- 合成資料集每場景 100 張訓練影像 (NeRF p.9, §6.1)；我們的 hero 場景也用 100 張訓練影像（SPEC.md hero）。
- 「100–300k iterations … on a single NVIDIA V100 GPU (about 1–2 days)」(NeRF p.9, §5.3)。
- Instant-NGP：Hash 1 s／5 s／15 s／1 min／5 min 五列 (NGP p.10, Table 2)。Table 2 的 caption 沒寫 GPU 型號（facts.md 第 10 節、第 13 節第 13 條）→ 旁白不說「在 RTX 3090 上幾秒」，也**不算**兩者的倍數（不同實作；GPU【推定】不同，facts.md 第 10 節）。
- 更正的依據：論文的「sparse set of input views」(NeRF p.1) 不可講成「幾張照片就夠」，論文最少的設定是 25 張 (NeRF p.14, Table 2)（facts.md 第 14 節第 17 條）；第一集原句見 `s4/ep01/script.json` s9_02。

**畫面**
- 0:00「100 photos + camera poses」：畫面中央 4 × 4 照片牆，放 `hero/trainviews/` 的 16 張縮圖，逐張彈入；右下小字「16 of 100 shown」。左下角固定標「Our experiment · our scene, our renderer」。
- 0:07 每張縮圖縮成一個相機小三角形，飛到它的位置：依 `hero/trainviews/cameras.json` 的位置與朝向，投影到一個傾斜的 2D 圓頂示意（中心一個小點代表場景），三角形尖端朝中心。上方字卡兩行：「Known: where each camera was」、「Not given: any 3D shape」（後者旁邊一個打叉的立方體線框）。
- 0:13 更正字卡（約 8 秒，與第 2 點同步）：上一集結尾字幕「…from a handful of photos」淡入，「a handful」劃線，旁邊改寫「100」，右下小字「Correction to episode 1」。
- 0:21 中心點展開成 turntable：左半播 `hero/turntable/rgb_000..149.png`，右半同步播 `depth_000..149.png`（`med` 定義；色階上下限取自 `hero/meta.json` 的 `depth_vmin`、`depth_vmax`，附色條標「near / far」）。左標「Novel views (never photographed)」，右標「Depth (never given as input)」。底部小字「Camera path not in the training set」（位姿 `hero/turntable/poses.json`，SPEC 規定不在訓練或測試視角上）。角標「Our experiment」。
- 0:33 turntable 縮到上方，下方兩個計時卡：左「NeRF: about 1–2 days · one V100」角標「NeRF p.9」；右「Instant-NGP: seconds to minutes」角標「NGP p.10, Table 2」。兩卡之間小字「Not the same setup — times as reported by each paper」。**不放**任何倍數。
- 0:43 一排 8 格的訓練過程：`hero/progress/step{0,10,30,100,300,1000,3000}.png` 加上最終那張 `hero/progress/final.png`（SPEC.md hero），每格下標步數（`final.png` 的步數取 `hero/meta.json` 的 `steps`）；最後一格下標我們的訓練時間【自製實驗，待填：hero/meta.json｜train_wall_s】＋「pure PyTorch, one GPU」（GPU 型號取 `hero/meta.json` 的 `gpu`）。角標「Our experiment」。

---

## 第 2 段　直覺一：場景是一個函數（0:50–1:45，55 秒）

**要講的事**
1. 回顧上一集：一張圖是一個函數，(x, y) → 顏色；網路去擬合它，每個像素都有標準答案。
2. 這一集，一個 3D 場景也是一個函數：輸入「空間中的位置」和「從哪個方向看」，輸出「密度 σ」和「顏色 c」。論文把這個函數叫 neural radiance field，簡稱 NeRF。
3. σ 的白話（依論文說法）：光線走到這一點、在這裡**被擋下來**的機率密度；論文也說它像一種「微分不透明度」，決定穿過這一點的光線累積多少顏色。白話：σ = 0 是空氣，σ 很大是實心物體。
4. 顏色為什麼要看方向：同一個點從不同方向看，顏色可以不同（例如反光）。我們的場景裡只有紅球有高光。
5. 論文說輸入是 5D：(x, y, z) 加兩個角度 (θ, φ)；實作上方向寫成一個 3D 單位向量 **d**，所以網路實際吃 6 個數。畫面兩者都標，旁白只說「位置和方向」。
6. 收在問題上：上一集每個像素都有答案；這一集，**半空中某一點**的 σ 和顏色，沒有人能告訴我們。我們手上只有照片。

【自算】預估英文旁白：點 1 約 19＋點 2 約 32＋點 3 約 17＋點 4 約 25＋點 5 0（只上畫面）＋點 6 約 24＝117 字 ≤ 容量 55 × 2.5＝137.5 字。

**論文依據**
- 「a 5D vector-valued function whose input is a 3D location **x** = (x, y, z) and 2D viewing direction (θ, φ), and whose output is an emitted color **c** = (r, g, b) and volume density σ」(NeRF p.4, §3)。
- 「In practice, we express direction as a 3D Cartesian unit vector **d**」(NeRF p.4–5, §3)；F_Θ : (**x**, **d**) → (**c**, σ) (NeRF p.5, §3)。「5D」vs 6 個數的差異見 facts.md 第 14 節第 6 條。
- σ 的定義：「the differential probability of a ray terminating at an infinitesimal particle at location **x**」(NeRF p.5, §4)；Introduction：「acts like a differential opacity controlling how much radiance is accumulated by a ray passing through (x, y, z)」(NeRF p.1, §1)。
- 名稱 neural radiance field (NeRF) (NeRF p.1, §1)。
- 我們場景只有球有 Blinn-Phong 高光，其他表面純 Lambert（`exp/README.md` 設計選擇第 1 條）。

**畫面**
- 左上角縮圖（重用第一集 Manim 元件）：(x, y) 平面上一個點 → 小 MLP → 色塊，標「Last episode: f(x, y) → color」。說到第 1 點時亮起，之後淡到 30%。
- 畫面中央一個圓角方塊「F_Θ」。左邊兩支輸入箭頭，依序出現：「position **x** = (x, y, z)」、「direction **d**」；右邊兩支輸出箭頭：「density σ」、「color **c** = (r, g, b)」。方塊下方小字：「Paper: 5D input (x, y, z, θ, φ); in practice **d** is a 3D unit vector (NeRF p.4–5)」。
- 說到第 3 點：方塊移到右側，左側出現我們場景的俯視剖面（底圖用實驗 C2 的 GT 佔據切面 `C/slice/gt.png`，淡顯；角標「Our experiment · our scene」）。游標點在空氣處，彈出「σ = 0 (empty)」；點在方塊內部，彈出「σ large (solid)」。上方一行論文定義的縮寫引文「probability of a ray terminating」＋角標「NeRF p.5」。
- 說到第 4 點：剖面上球的一個點，兩隻眼睛圖示從不同方向看它；一隻看到純紅色塊，一隻看到帶白色高光的色塊。標「Same point, different direction → different color」＋「Illustration」。
- 說到第 6 點：剖面中央空白處一個點，打一個大問號，標「σ here = ?」；旁邊放一張 `hero/trainviews/` 的照片，標「All we have: photos」＋角標「Our experiment · our scene」。

---

## 第 3 段　直覺二：一個像素是一條光線（1:45–2:50，65 秒）

**要講的事**
1. 針孔相機：每個像素對應一條從相機中心出發、穿過那個像素的光線。相機的位置、朝向、焦距決定這些光線（這就是為什麼要先知道相機位姿）。
2. 光線寫成 **r**(t) = **o** + t**d**：**o** 是相機中心，**d** 是方向，t 是走了多遠；只看 t 從 near 到 far 這一段。
3. 沿著光線取一串樣本點，每一個點都去問第 2 段的函數：「你這裡的 σ 和顏色是多少？」
4. 這個像素最後的顏色，就是這一串答案用某種規則合起來的結果（下一段）。這個規則可微，所以照片上的誤差可以一路傳回每個樣本點。
5. 一張 400 × 400 的照片就是 160 000 條光線；訓練時每一步從所有照片中隨機抽一批光線。

【自算】預估英文旁白：點 1 約 36＋點 2 約 30＋點 3 約 22＋點 4 約 27＋點 5 約 28＝143 字 ≤ 容量 65 × 2.5＝162.5 字。

**論文依據**
- camera ray **r**(t) = **o** + t**d**，near／far bound t_n、t_f (NeRF p.5, §4)。
- 流程：march camera rays 產生取樣點 → 點與方向送進網路 → classical volume rendering 累積成 2D 影像 (NeRF p.2, §1；p.5, Fig. 2)。
- 每次迭代從所有像素隨機抽一個 batch 的 rays，batch 為 4096 rays (NeRF p.9, §5.3)；我們也是 4096 條光線／步（SPEC.md 共同設定）。
- 我們的 near／far＝光線與場景邊界立方體 [−1, 1]³ 的交點（`exp/README.md` 設計選擇第 6 條）。論文沒給合成場景 near／far 的具體數字（facts.md 第 13 節第 15 條）→ 畫面不寫論文的 near／far 數值。
- 【自算】400 × 400 = 160 000。
- 針孔相機的白話說明是本頻道的教學內容，不引論文。

**畫面**（2D「平面國」示意，整段標「Illustration」）
- 畫面中央一個 2D 俯視場景：用 `exp/scene.py` 的 `SCENE` 參數投影到 xy 平面（方塊轉 30° 的正方形、球的圓、三根細柱的小圓點；位置與大小從程式讀，不手抄），外框是虛線正方形「scene box [−1, 1]²」。
- 左側一台相機：一個點（相機中心 **o**）＋一條垂直短線段（影像平面），影像平面切成 8 格「pixels」。
- 第 1 點：第 5 格像素亮起，從 **o** 穿過它畫出一條射線，射線打到方塊。上方字卡「one pixel = one ray」。
- 第 2 點：射線上方浮出 **r**(t) = **o** + t**d**，**o**、**d** 用與圖中相同的顏色；射線與虛線外框的兩個交點各插一面小旗「t_n (near)」「t_f (far)」，標「our setup: where the ray enters / leaves the box」。
- 第 3 點：t_n 到 t_f 之間依序點亮 16 個樣本點（標「we use 128 per ray」）；每個點彈出一個小氣泡連到右上角的 F_Θ 方塊，氣泡回傳一根灰色小長條（σ_i）和一個色塊（**c**_i）。空氣中的點長條為 0，方塊內的點長條很高（示意值，不是資料）。
- 第 4 點：16 組長條與色塊沿射線排好，一個「?」箭頭指回像素：「combine → pixel color (next)」。
- 第 5 點：8 格像素同時射出 8 條射線成扇形，字卡「400 × 400 photo = 160,000 rays」角標「Computed」；再淡入另外 3 台相機（取 `hero/trainviews/cameras.json` 中 3 台的 2D 投影）各射出一束光線，字卡「each training step: 4,096 random rays from all photos」角標「NeRF p.9 · ours too」。

---

## 第 4 段　動畫推導：把一串樣本變成一個顏色（2:50–4:20，90 秒）

**要講的事**
1. 連續的版本（只上畫面、不逐項唸）：像素顏色＝沿光線把「這裡有多少東西 × 光還剩多少 × 這裡的顏色」積分。T(t) 是光從 t_n 走到 t 一路都沒被擋下的機率。
2. 離散的版本，四個量依序出現：
   - δ_i：相鄰兩個樣本的距離。
   - α_i = 1 − exp(−σ_i δ_i)：這一小段把光擋下多少（0 到 1）。
   - T_i：光走到第 i 個樣本時還剩多少。論文寫成 exp(−Σ_{j<i} σ_j δ_j)；代進 α 就是「前面每一段剩下的比例連乘」Π_{j<i}(1 − α_j)【自算】。
   - w_i：第 i 個樣本對這個像素的貢獻（權重）。論文寫成 T_i (1 − exp(−σ_i δ_i))，也就是 T_i α_i【自算】。像素顏色 Ĉ = Σ w_i **c**_i。
3. 論文說：這就是傳統的 alpha compositing（一層一層半透明疊圖），而且整條式子可微。
4. **心算例子**【自算】：一條光線上 4 個樣本，間距 δ = 0.1。

   | 樣本 i | 1 | 2 | 3 | 4 |
   |---|---|---|---|---|
   | σ_i | 0 | 10 ln 2 ≈ 6.93 | 10 ln 2 ≈ 6.93 | 10 ln 2 ≈ 6.93 |
   | σ_i δ_i | 0 | ln 2 ≈ 0.693 | ln 2 ≈ 0.693 | ln 2 ≈ 0.693 |
   | α_i = 1 − e^{−σ_i δ_i} | 0 | 0.5 | 0.5 | 0.5 |
   | T_i = Π_{j<i}(1 − α_j) | 1 | 1 | 0.5 | 0.25 |
   | w_i = T_i α_i | 0 | 0.5 | 0.25 | 0.125 |
   | **c**_i (RGB) | (0, 0, 1) 藍 | (1, 0, 0) 紅 | (1, 0, 0) 紅 | (0, 1, 0) 綠 |

   - Σ w_i = 0.5 + 0.25 + 0.125 = 0.875。
   - Ĉ = 0.5·(1, 0, 0) + 0.25·(1, 0, 0) + 0.125·(0, 1, 0) = **(0.75, 0.125, 0)**。
   - 穿過 4 個樣本後剩下的光 T_5 = 0.25 × 0.5 = 0.125 = 1 − 0.875。NeRF 的 Eq. 3 到此為止；我們的實驗把剩下的光合成到白色背景上：(0.75, 0.125, 0) + 0.125·(1, 1, 1) = **(0.875, 0.25, 0.125)**。
   - 例子要講出的三件事：(a) 樣本 1 是藍色，但 σ = 0、權重 0，**空氣的顏色不影響這個像素**；(b) 樣本 2、3、4 的 σ 一樣，權重卻每次減半——**後面的被前面擋住**；(c) 最前面那個實心樣本拿到最大的權重，所以 w 的尖峰標出「表面在哪」。
   - 第 5 段會沿用這個例子算梯度。
5. Stratified sampling 一句話：每條光線切成 N 段，每段內隨機取一點，所以訓練過程中網路被問到的是連續的位置，而不是固定格點。
6. NeRF 的 coarse／fine 兩階段取樣：**不進旁白**，只在畫面放一行小字註記（見畫面 3:46）。
7. 【自製實驗】C3：真實光線上的 w 剖面。訓練好的模型在一條打到方塊正面的測試光線上，沿線取 512 個等距樣本，畫出 w，並標出 T 降到 0.5 的位置（`med`）。
   - 這裡沒有 SPEC 判定門檻，所以**不分支、不下評語**：旁白只說「網路從沒被告知表面在哪」，然後照實報 w 最大值的位置離 GT 深度多遠、約幾個訓練取樣間距（【自算】差值 ÷ `mean_delta`），以及「here's how this profile changed during training」。不說「落到了表面上」或「偏離了」（要加這類評語，需主對話在看到數字前定門檻，見最後一節第 5 條）。
   - 三角形出現時用半句旁白定義它（第 9 段會沿用這個詞）：「the triangle marks the half-blocked point: where half the light has been blocked」（約 12 字，已含在本點的 45 字內；講稿階段以實際字數核對）。
   - 剖面在尖峰前方若有一段小尾巴，這一段**不講**，只在畫面上照實呈現，第 9 段再回來指它。
   - 差距數字：【自製實驗，待填：summary.md 的 C3 三個差值（w 最大值的位置 − GT 深度、T = 0.5 的位置 − GT 深度、`exp` − GT 深度）｜方塊正面那條光線】；一個訓練取樣間距：【自製實驗，待填：D/bias.csv｜mean_delta｜model=hash_T19, train_samples=128, eval_samples=2048】（原型的取樣間距約 0.02 場景單位，原型，僅供參考）。
   - 再用同一個像素在步數 {0, 100, 1000, 10000} 的 w 剖面，讓觀眾看到剖面在訓練中怎麼變化（照實呈現，不預設形狀）。

【自算】預估英文旁白：點 1 約 24＋點 2 約 51＋點 3 約 9＋點 4 約 55＋點 5 約 21＋點 6 0＋點 7 約 45＝205 字 ≤ 容量 90 × 2.5＝225 字。

**論文依據**
- Eq. 1：C(**r**) = ∫_{t_n}^{t_f} T(t) σ(**r**(t)) **c**(**r**(t), **d**) dt，T(t) = exp(−∫_{t_n}^{t} σ(**r**(s)) ds) (NeRF p.5, Eq. 1)；T(t)「the probability that the ray travels from t_n to t without hitting any other particle」(NeRF p.6, §4)。
- Eq. 3：Ĉ(**r**) = Σ_{i=1}^{N} T_i (1 − exp(−σ_i δ_i)) **c**_i，T_i = exp(−Σ_{j=1}^{i−1} σ_j δ_j)；δ_i = t_{i+1} − t_i (NeRF p.6, Eq. 3)。
- alpha compositing：「trivially differentiable and reduces to traditional alpha compositing with alpha values α_i = 1 − exp(−σ_i δ_i)」(NeRF p.6)。論文**沒有**把 Eq. 3、Eq. 5 改寫成含 α 的式子；T_i = Π(1 − α_j)、w_i = T_i α_i、Ĉ = Σ T_i α_i **c**_i 是我們的改寫，畫面標「Computed」（facts.md 第 2.3 節）。
- Eq. 5：Ĉ_c(**r**) = Σ_{i=1}^{N_c} w_i **c**_i，w_i = T_i (1 − exp(−σ_i δ_i)) (NeRF p.8, Eq. 5)。
- Stratified sampling (NeRF p.6, Eq. 2)；理由「results in the MLP being evaluated at continuous positions over the course of optimization」(NeRF p.6, §4)。
- coarse／fine：兩個網路，先 N_c 個 stratified 樣本，依正規化的 w 做 inverse transform sampling 再抽 N_f 個 (NeRF p.8, §5.2)；N_c = 64、N_f = 128 (NeRF p.9, §5.3)。
- 我們：單階段 stratified、預設 128 樣本／光線、無 hierarchical sampling（SPEC.md 共同設定）；剩餘透射率合成白色背景、最後一個 δ_S = far − t_S（`exp/README.md` 設計選擇第 8 條）。
- C3 的 GT 深度在 `C/rays.json` 的 `gt_depth`；旁白數字取自 summary.md（SPEC.md 實驗 C3）。
- 心算例子的所有數字都是【自算】；動畫用程式依 Eq. 3 重算後再上畫面，不手抄。

**畫面**
- 2:50 Eq. 1 在畫面上方完整出現約 10 秒，T(t) 那一項用黃色框起，旁邊一行「T(t): chance the light gets this far unblocked」，角標「NeRF Eq. 1, p.5」；然後整條式子縮到右上角。
- 3:00 主畫面：一條水平射線，左端一個相機點，右端一個像素方塊。射線上 4 個樣本點等距排列，相鄰兩點之間標「δ = 0.1」。
- 每個樣本點上方一欄數字，依第 2 點的順序逐列填入：「σδ」→「α」→「T」→「w」→「c」。這組數字欄右上角固定標「Computed · toy example」（到 3:46 為止）。
  - α 用一個小方塊的填滿高度表示（0、半滿、半滿、半滿）。
  - T 用射線本身的粗細表示：射線在樣本 1、2 前是全粗，經過樣本 2 後變一半，樣本 3 後變四分之一，樣本 4 後變八分之一；每一段旁邊標 1、1、0.5、0.25、0.125。
  - w 用一根長條表示（0、0.5、0.25、0.125）。
  - 下方公式條依序亮起，每條先出現論文原式、再在下方出現我們的改寫：
    - 「α_i = 1 − exp(−σ_i δ_i)」角標「NeRF p.6」。
    - 「T_i = exp(−Σ_{j<i} σ_j δ_j)」角標「NeRF Eq. 3, p.6」；其下「= Π_{j<i}(1 − α_j)」角標「Computed」。
    - 「w_i = T_i (1 − exp(−σ_i δ_i))」角標「NeRF Eq. 5, p.8」；其下「= T_i α_i」角標「Computed」。
    - 「Ĉ = Σ w_i **c**_i」角標「NeRF Eq. 5, p.8」。
- 3:20 引文小卡：「reduces to traditional alpha compositing」角標「NeRF p.6」。
- 3:30 三個色塊沿著各自的長條流進右端像素：紅 0.5、紅 0.25、綠 0.125，樣本 1 的藍色塊碰到 w = 0 就消失（標「empty space: its color doesn't reach the pixel」）。像素變成 (0.75, 0.125, 0)。接著一條寬度 0.125 的白色細流從射線末端流入，標「leftover → white background (our setup)」，像素變成 (0.875, 0.25, 0.125)。角標「Computed · toy example」。
- 3:46 stratified：射線切成 4 個 bin（淡色分隔線），每個 bin 內的樣本點每 0.3 秒跳到 bin 內另一個隨機位置，標「Stratified sampling (NeRF Eq. 2, p.6)」，跳動的動畫本身另標「Illustration」。下方一行小字註記（不唸）：「NeRF also resamples: coarse 64 + fine 128 points (NeRF p.8–9) · our experiment uses a single pass」。
- 3:54【自製實驗】C3：畫面換成一張座標圖，x 軸「distance along the ray t」、y 軸「weight w」；曲線取自 `C/ray_{name}.csv` 的 `t`、`w` 欄（name＝`C/rays.json` 中方塊正面那條）；一條垂直虛線「true surface (ground truth)」取自 `C/rays.json` 的 `gt_depth`；一個小三角形標「T = 0.5」，位置＝`gt_depth`＋summary.md 的 C3「T = 0.5 的位置 − GT 深度」（正式的 `med` 值，SPEC.md 判定門檻第 12 條；不從 csv 的 T 欄重估）。左上角小圖：該測試視角的最終渲染 `C/snap/view{id}_step10000_rgb.png`，以 `C/rays.json` 的像素座標畫一個小十字（視角 id 取自 `C/meta.json`）。接著曲線依 `C/ray_{name}_step{0,100,1000,10000}.csv` 依序變形，左下標目前步數；變形時三角形隱藏，只在最終曲線上顯示。角標「Our experiment」。

---

## 第 5 段　動畫推導：沒有人教它 3D，幾何從哪來（4:20–5:45，85 秒）

**要講的事**
1. loss 只有一件事：渲染出來的像素顏色和照片上的顏色差多少（平方誤差加總）。沒有任何一項提到深度或形狀。
2. 誤差沿著第 4 段那條式子流回這條光線上的**每一個**樣本；**每個樣本被修正多少，受它的權重 w 限制**（兩句話、兩種箭頭）：
   - **顏色的修正正比於 w**：∂Ĉ/∂**c**_k = w_k【自算】。
   - **密度的修正，在我們（和 NGP）這種輸出 log 密度的模型裡，最多也是 w**（Computed）：網路調的是 x_k = log σ_k（NGP p.9；我們的 `trunc_exp`），∂Ĉ/∂x_k = σ_k δ_k [ T_{k+1} **c**_k − Σ_{i>k} w_i **c**_i ]，每個顏色通道的絕對值 ≤ σ_k δ_k T_{k+1} ≤ w_k【自算】（SPEC.md 判定門檻第 13 條）。推導一行：顏色在 [0, 1]、Σ_{i>k} w_i ≤ T_{k+1}，所以括號內每個通道的絕對值 ≤ T_{k+1}；令 τ = σ_k δ_k，σ_k δ_k T_{k+1} = T_k · τ e^{−τ} ≤ T_k (1 − e^{−τ}) = T_k α_k = w_k（因為 τ e^{−τ} ≤ 1 − e^{−τ}）。
   - 所以表面前方的空氣樣本（w ≈ 0、σ ≈ 0），兩條路都幾乎收不到修正。這是**上界**，不是實際占比；而且我們的模型在**初始化**時密度到處一樣（hash 表初值 𝒰(−10⁻⁴, 10⁻⁴)、MLP bias 為 0，所以 log σ ≈ 0、σ ≈ 1，是均勻的一層霧；依據：`exp/nerf.py` 的初始化與 `E/meta.json` 的 `sigma_init_min`／`sigma_init_max`），那時空的地方也有權重——第 7 段的實驗 E2 就是為此分步數量（這句但書的旁白放在第 7 段第 5 點，這裡不唸，也不預告結果）。
   - 心算例子【自算】（沿用第 4 段的 4 個樣本；只算 Eq. 3 本身，不含我們的白背景項；數值用程式算過，並用 log σ 的有限差分核對一致）：
     - 樣本 1（空氣，σ_1 = 0、w_1 = 0）：σ_1 δ = 0 → ∂Ĉ/∂x_1 = 0 × [ … ] = **(0, 0, 0)**；≤ w_1 = 0 成立（等號）。
     - 樣本 2（w_2 = 0.5）：σ_2 δ = ln 2 ≈ 0.693，T_3 = 0.5，Σ_{i>2} w_i **c**_i = 0.25·(1, 0, 0) + 0.125·(0, 1, 0) = (0.25, 0.125, 0) → 括號 = (0.5, 0, 0) − (0.25, 0.125, 0) = (0.25, −0.125, 0) → ∂Ĉ/∂x_2 = ln 2 × (0.25, −0.125, 0) ≈ **(0.173, −0.087, 0)**；最大通道 0.173 ≤ σ_2 δ T_3 = ln 2 × 0.5 ≈ 0.347 ≤ w_2 = 0.5。
     - 樣本 3（w_3 = 0.25）：T_4 = 0.25，Σ_{i>3} w_i **c**_i = 0.125·(0, 1, 0) → 括號 = (0.25, 0, 0) − (0, 0.125, 0) = (0.25, −0.125, 0) → ∂Ĉ/∂x_3 ≈ **(0.173, −0.087, 0)**；0.173 ≤ ln 2 × 0.25 ≈ 0.173 ≤ w_3 = 0.25。
     - 樣本 4（w_4 = 0.125）：T_5 = 0.125，後面沒有樣本 → 括號 = (0, 0.125, 0) → ∂Ĉ/∂x_4 = ln 2 × (0, 0.125, 0) ≈ **(0, 0.087, 0)**；0.087 ≤ ln 2 × 0.125 ≈ 0.087 ≤ w_4 = 0.125。
     - 對照顏色那條路：∂Ĉ/∂**c**_k = w_k = 0、0.5、0.25、0.125。
   - 備註（**不上畫面、不進旁白**）：若改對 σ 本身求導（∂Ĉ/∂σ_k = δ_k [ … ]，少乘一個 σ_k），空氣樣本的值不為 0、也不受 w 壓住；我們與 NGP 的網路調的是 log σ，所以影片只用上面那組。白背景版在括號內多一項 −T_{N+1}·**c**_bg（本例 N = 4、背景為白，即 −T_5·(1, 1, 1)）；只要背景色每個通道在 [0, 1]，上界仍成立（括號每個通道仍在 [−T_{k+1}, T_{k+1}] 內）。
3. 只有一張照片時，深度是不確定的：在這個玩具設定裡，一個橘色像素可以用「光線上任何一個位置有一塊橘色的東西」來解釋。（本頻道的示意說明。）
4. 第二台相機從另一個角度看同一個地方：它的光線和第一條交會。**In this toy setup**，只有把那塊橘色放在交會點，兩張照片才同時說得通。100 張照片就是 100 組這樣的約束；論文讓 σ 只依賴位置、不依賴方向，就是為了鼓勵同一個點在所有照片裡一致。
5. 論文自己的說法：在多個視角上最小化誤差，會鼓勵網路把高密度和正確的顏色放在真正有東西的位置。論文沒有給更形式化的條件（例如需要幾個視角）。
6. 【自製實驗】C1／C2／C4 合成一組畫面、一句旁白：網路從沒看過 GT 幾何，但我們有——因為場景是我們自己用解析幾何造的。
   - 措辭照 SPEC.md 判定門檻第 10 條：不用「停滯」之類的字眼，也不說「一路下降」「長出來了」這類評語；旁白只報 `C/slice_metrics.csv` 的 IoU（和 GT 佔據的重疊率）在指定步數的數值，以及 `A/curves.csv` 的 `med_abs_med`（`med` 定義的 |誤差| 中位數；SPEC.md 實驗 C4）「第一次進入最終值 ±10% 以內的評估步數」（summarize.py 算）。
   - 旁白句型：「Here, the true shape is known: the slice's IoU is X at step 0 and Y at step 10,000; the depth error first gets within 10% of its final value at step Z.」
   - 數字：【自製實驗，待填：C/slice_metrics.csv｜iou（floater_frac 只放 summary 備查）｜step ∈ {0, 100, 1000, 10000}】；【自製實驗，待填：A/curves.csv｜med_abs_med｜method=hash_T19，3 seeds 平均，step=500 與 10000】；【自製實驗，待填：summary.md 的 C4「第一次進入最終值 ±10% 以內的評估步數」】（原型只有舊的期望深度定義：500 步 0.0182、10 000 步 0.0195 場景單位，**沒有**單調下降，原型，僅供參考）。
7. 【自製實驗】B（兩句）：訓練張數從 3 到 100。
   - 對照用哪個 n（SPEC.md 判定門檻第 5 條，照抄）：預設 n = 3；若 n = 3 的訓練影像 PSNR（`train_psnr_mean`）比 n = 100 低超過 3 dB，改用滿足「不低於 3 dB」的最小 n。中間張數固定用 n = 12，不依結果挑。
   - 第一句：報這個 n 的訓練照片 PSNR 與新視角 PSNR，並和 n = 100 的最終測試 PSNR 比；比較用語照 SPEC.md 判定門檻第 9 條，套在**最終測試 PSNR（`final_psnr_mean`）**的差上：差 > 10 dB 說「far below」（大幅低於）、3–10 dB 說「clearly below」（明顯低於）、< 3 dB 說「close to」（接近）。不加「它解釋了照片，卻沒找到場景」之類的評語。
   - 第二句（只在條件成立時）：某個 n 的 `best_step_mean` ≤ 2500 且 `best_psnr_mean − final_psnr_mean` > 3 dB（SPEC.md 判定門檻第 9 條）→「for N photos, the test score rises, then falls」；條件不成立就不講第二句。
   - 「breaks／collapses」這類字眼只在第 9 段依 SPEC.md 判定門檻第 5 條使用，這裡不用。
   - 數字：【自製實驗，待填：B/summary.csv｜train_psnr_mean、final_psnr_mean、best_psnr_mean、best_step_mean｜n_views ∈ {3, 12, 100} 與依 SPEC.md 判定門檻第 5 條選到的 n；曲線用全部 8 個 n_views】（原型 3000 步測試 PSNR：100 張 33.8、25 張 32.0、8 張 15.4、3 張 10.4 dB，原型，僅供參考）。

【自算】預估英文旁白：點 1 約 16＋點 2 約 53＋點 3 約 9＋點 4 約 30＋點 5 約 15＋點 6 約 44＋點 7 約 40（含第二句）＝207 字 ≤ 容量 85 × 2.5＝212.5 字。

**論文依據**
- Eq. 6：ℒ = Σ_{**r**∈ℛ} [‖Ĉ_c(**r**) − C(**r**)‖²₂ + ‖Ĉ_f(**r**) − C(**r**)‖²₂]；「Our loss is simply the total squared error between the rendered and true pixel colors for both the coarse and fine renderings」(NeRF p.9, Eq. 6)。我們只有單階段，所以只有一項（SPEC.md 共同設定）。
- 【自算】∂Ĉ/∂**c**_k = w_k 與 ∂Ĉ/∂x_k = σ_k δ_k [T_{k+1} **c**_k − Σ_{i>k} w_i **c**_i]（x_k = log σ_k；由 Eq. 3 (NeRF p.6) 直接微分再乘 ∂σ_k/∂x_k = σ_k；動畫用程式重算後再上畫面）。「density MLP 的第一個輸出是 log-space density」：NGP p.9, §5.4（facts.md 第 9.3 節；本大綱第 6 段論文依據）；我們的 density activation 是 `trunc_exp`（SPEC.md 判定門檻第 13 條）；`exp/nerf.py` 的 `TruncExp` 反傳用 exp(clamp(x, −15, 15))，所以 −15 ≤ x ≤ 15 時 ∂σ/∂x 正好是 σ、上界嚴格成立；x < −15 時多出的量 ≤ e^{−15} δ_k T_k（約 3 × 10⁻⁷ δ_k T_k），可忽略，只在大綱備查。
- 「Minimizing this error across multiple views encourages the network to predict a coherent model of the scene by assigning high volume densities and accurate colors to the locations that contain the true underlying scene content.」(NeRF p.2, §1)
- σ 只依賴 **x**：「to be multiview consistent」(NeRF p.5, §3)。
- 先前的 occupancy／SDF 方法需要 GT 3D 幾何（通常來自 ShapeNet 等合成資料集）(NeRF p.3, §2)——可以當「NeRF 不需要」的對照，一句帶過。
- 論文沒有形式化說明（facts.md 第 13 節第 3 條）；第 3、4 點的單相機／雙相機論證是本頻道在玩具設定下的說明，畫面標「Illustration」；一般情況（顏色依方向、可能有其他解）不保證唯一，旁白不說「幾何必然唯一」。

**畫面**
- 4:20 一行公式「loss = Σ ‖rendered pixel − photo pixel‖²」，角標「NeRF Eq. 6, p.9」；底下兩個詞「depth」「shape」被劃掉，標「not in the loss」。
- 4:26 回到第 4 段的 4 樣本射線，像素旁出現照片的目標色塊，兩者之間一支紅色誤差箭頭。誤差往回沿射線分給每個樣本，分兩層畫：
  - 上層（顏色）：**橘色**箭頭指向每個樣本的色塊，粗細＝w_k（0、0.5、0.25、0.125；樣本 1 沒有箭頭），標「color update ∝ w」。
  - 下層（密度）：**藍色**小箭頭指向每個樣本的 σ 長條，向上＝「more opaque」、向下＝「more transparent」，長度＝∂Ĉ/∂log σ_k 最大通道的絕對值（0、0.173、0.173、0.087；樣本 1 幾乎沒有箭頭，只畫一個小點）。每個樣本下方一行小數字「density update ≤ w」：「0 ≤ 0」「0.17 ≤ 0.5」「0.17 ≤ 0.25」「0.087 ≤ 0.125」。左下小字「density as log σ (like NGP and our code)」。方向（上或下）依一個示意的目標色決定，標「Illustration: direction depends on the photo」。
  - 整組（兩層與小數字）角標「Computed · toy example」。樣本 1 旁一個標籤「empty air: almost no update on either path」。
- 4:47 平面國（沿用第 3 段的 2D 場景，但只留方塊）：相機 A 射出一條光線，像素是橘色。一塊橘色短牆沿光線滑到三個不同位置，每次像素旁打勾 ✓✓✓。字卡「One photo: any depth explains this pixel」。全段標「Illustration · toy setup」。
- 4:51 相機 B 從約 60° 外出現，射出一條光線穿過同一區域：牆在錯的位置時，B 的像素顏色不對，打紅叉；牆滑到兩條光線交會處（方塊表面），兩邊都打勾。字卡「Two photos: in this toy setup, only the crossing point works」。
- 5:03 更多相機淡入（取 `hero/trainviews/cameras.json` 前 16 台的 2D 投影），光線束在方塊表面交會、發亮。上方小引文「the locations that contain the true underlying scene content」角標「NeRF p.2」。
- 5:09【自製實驗】C1／C2／C4 合成一組（約 18 秒，一句旁白）：左「Ground truth (never shown to the network)」放 `C/slice/gt.png`；右放 `C/slice/step{N}.png`，N 依 {0, 10, 30, 100, 300, 1000, 3000, 10000} 播放，右上角步數計數器。下方一張小圖、兩條線共用 x 軸（步數；10–10000 用對數刻度，step 0 單獨畫在軸左側、以斷軸記號隔開並標「step 0」）：IoU（`C/slice_metrics.csv`）與「median depth error」（`A/curves.csv` 的 `med_abs_med`，method=hash_T19，3 seeds 平均＋最小最大範圍帶，每 500 步一點；`med` 定義）；深度誤差曲線上標出「第一次進入最終值 ±10%」的那一步（summary.md，SPEC.md 判定門檻第 10 條）。不另放 C1 深度快照小窗。標「Horizontal slice at height z = 【待填：C/meta.json｜切面高度】 · Our experiment」。
- 5:27【自製實驗】B（約 18 秒，兩句旁白），兩個畫面依序出現、不同時擠在一起：
  - 5:27 曲線：x 軸「number of training photos」（對數刻度，8 個點），y 軸「PSNR on new views」（`B/summary.csv` 的 `final_psnr_mean`，±`final_psnr_std`）；n = 3、12、100 三個點上方各彈出一張小縮圖 `B/recon/n{3,12,100}_view{id}_rgb.png`（seed 0，同一個 C1 視角），標「3」「12」「100 photos」。
  - 5:35 曲線縮到左側，右側一組「訓練照片 vs 新視角」對照（只一組）：`B/recon/n{N}_train{id}_rgb.png`（標「a photo it trained on」）與 `B/recon/n{N}_view{id}_rgb.png`（標「a new view」），各附 PSNR（`train_psnr_mean`、`final_psnr_mean`）。N 依 SPEC.md 判定門檻第 5 條（見本段第 7 點）。若第 7 點的第二句成立，曲線旁加一行小字「N photos: best at step …, then lower」。
  - 整組角標「Our experiment」。論文的張數字卡不放這裡（移到第 9 段）。

---

## 第 6 段　把表搬進 3D：8 個角、兩個小 MLP、方向重不重要（5:45–6:55，70 秒）

**要講的事**
1. NeRF 原版的 F_Θ 是一個大 MLP：位置先做 positional encoding（就是第一集的 frequency encoding，只說一句），再過 8 層、每層 256 個神經元，才分出密度和顏色。每一條光線的每一個樣本都要過一次這個大網路，所以慢。
2. 把第一集的表搬進來（幾秒回顧第一集畫面）：
   - 2D 的正方形有 4 個角 → 3D 的立方體有 8 個角；雙線性內插 → 三線性內插（trilinear）。
   - hash 函數多一個維度，所以多一個質數：π₁ = 1、π₂ = 2 654 435 761、π₃ = 805 459 861。
   - 每個樣本點：16 層 × 8 個角＝128 次查表，串成 32 個數【自算】。
3. 兩個小 MLP，延續 NeRF 的分工：先由位置的特徵算出密度（density MLP，1 層 hidden、64 寬，輸出 16 個數，第一個當作 log 密度），再把這 16 個數加上方向，算出顏色（color MLP，2 層 hidden、64 寬；方向用 16 個球諧係數表示）。NeRF 讓密度只依賴位置，是為了多視角一致（第 5 段）。
4. 方向到底多重要？NeRF 自己的消融：完整模型 31.01 dB；拿掉 positional encoding 28.77；拿掉 view dependence 27.66。在 PSNR 上，拿掉方向掉得比拿掉 encoding 還多（−3.35 vs −2.24 dB【自算】）；論文把兩者並列為最大的好處。旁白說「about 31」、「down by about 2.2」、「down by about 3.4」。
5. 【自製實驗】F：我們的場景裡只有球會反光，所以看「球」區域的 PSNR。上不上畫面照 SPEC.md 判定門檻第 2 條（＝實驗 F 的門檻，看到數字前已定）：**「球」區域的 PSNR 差（有方向 − 無方向，三個 seed 的平均）大於兩組樣本標準差中較大者的 2 倍**，才放對照畫面。兩個分支都只有一句旁白，段長不變（70 秒）。
   - 過門檻 → 一句話＋一組對照畫面（6:40–6:55）：「Without direction, our sphere's PSNR drops by X dB — and only the sphere has a highlight.」
   - 不過門檻（SPEC.md 判定門檻第 11 條）→ 一句話只報差值與兩組標準差，**不加「only」之類的評價字**，**不放任何 F 的畫面或字卡**（畫面停在消融長條圖上）：「In our scene, dropping direction changed sphere PSNR by X dB, with standard deviations of Y and Z dB.」
   - 數字：【自製實驗，待填：F/viewdep.csv｜psnr_db｜variant ∈ {with_dir, no_dir} × region=sphere（另 all、rest 備查），3 seeds 平均與樣本標準差】。

【自算】預估英文旁白：點 1 約 29＋點 2 約 36＋點 3 約 29＋點 4 約 31＋點 5 約 25（取較長的不過門檻句）＝150 字 ≤ 容量 70 × 2.5＝175 字。

**論文依據**
- NeRF 架構：8 個 fully-connected 層（ReLU、256 channels），輸出 σ 與 256 維特徵，再與方向串接、過一層 128 channels 輸出 RGB (NeRF p.5, §3)；完整版：γ(**x**) 60 維、第 5 層 skip connection、σ 經 ReLU、γ(**d**) 24 維、sigmoid 輸出 (NeRF p.18, Fig. 7)。「8 層」不可講成「全部只有 8 層」（facts.md 第 14 節第 8 條）——旁白說「eight layers of 256, then a few more」或只說「a large MLP」。
- positional encoding (NeRF p.7, Eq. 4)；L = 10（位置）、4（方向）(NeRF p.8, §5.1)。畫面若出現公式，一律用 NeRF Eq. 4 的寫法（有 π、sin／cos 交錯），不用 NGP Eq. 1（facts.md 第 14 節第 7 條）。
- 3D：⌊**x**_l⌋、⌈**x**_l⌉ 張成有 2^d 個頂點的 voxel，d = 3 時 8 個角 (NGP p.4)；「only 8 such grid points need to be updated for each sample」(NGP p.2, §2)；d-linear 內插權重 **w**_l := **x**_l − ⌊**x**_l⌋ (NGP p.4)。
- hash：h(**x**) = (⊕_{i=1}^{d} x_i π_i) mod T (NGP p.4, Eq. 4)；π₁ := 1、π₂ = 2 654 435 761、π₃ = 805 459 861 (NGP p.4)。
- 【自算】16 層 × 8 角 = 128 次查表，輸出 L·F = 32 維（facts.md 第 9.1 節）。
- 兩個 MLP：「two concatenated MLPs: a density MLP followed by a color MLP」；density MLP 輸出 16 個值、第一個是 log-space density；color MLP 吃這 16 個值加方向投影到球諧基底的前 16 個係數；1-hidden-layer density MLP、2-hidden-layer color MLP、皆 64 寬 (NGP p.9, §5.4)。球諧只說「16 個係數」，不說「到第 4 階」（facts.md 第 14 節第 9 條）。
- 我們的 hash 模型照這個配置：L = 16、F = 2、T = 2¹⁹、N_min = 16、N_max = 512、density MLP 1×64 → 16、color MLP 2×64 吃 16 維＋16 個球諧係數（SPEC.md 共同設定）。論文 NeRF 任務 N_max = 2048 × scene size (NGP p.6, §4)，我們的 400×400 資料用 512（原型量過 1024 沒有幫助，原型，僅供參考）；T = 2¹⁹ 對應 NGP Fig. 5 的 NeRF 設定【自算】(NGP p.5, Fig. 5 caption)，Table 2 用的 T 論文沒寫（facts.md 第 13 節第 11 條）。
- σ 只依賴位置的理由 (NeRF p.5, §3)。
- 消融：row 9 Complete Model 31.01、row 2 No Pos. Encoding 28.77、row 3 No View Dependence 27.66 (NeRF p.14, Table 2)；【自算】差距 −2.24、−3.35 dB（facts.md 第 8.4 節）；論文解讀：PE 與 VD 帶來最大的量化好處 (NeRF p.13, §6.4)。
- F 的門檻、variant 與 region 取值：SPEC.md 實驗 F 與判定門檻第 2、11 條。（推土機履帶高光那句 caption（NeRF p.7, Fig. 4；facts.md 第 15 節第 3 條）本版不再使用。）

**畫面**
- 5:45 左側重畫 NeRF Fig. 7 的方塊圖（簡化版，約 12 秒，配第 1 點旁白）：綠色「γ(**x**) 60」→ 8 個藍色「256」方塊（第 5 個上方有「+」接回 γ(**x**)）→「σ」輸出＋「256」→「+ γ(**d**) 24」→「128」→ 紅色「RGB」。角標「Redrawn from arXiv:2003.08934 Fig. 7, p.18」。方塊依序閃一下，上方一個計數器「per sample, every ray」。
- 5:57 大網路往左縮小淡出。重播第一集的 2D 格子畫面（正方形格、查詢點、4 條連線到 4 個角、線粗＝權重）約 3 秒，標「Last episode」。
- 6:00 正方形「長出深度」變成一個等角投影的立方體線框（純 Manim 2D 投影，不用 3D 場景），4 個角 → 8 個角，8 條連線，標「bilinear → trilinear: 4 → 8 corners」角標「NGP p.4」。
- 6:04 第一集的 hash「機器」重新出現，多了第三個輸入槽：「x × 1」「y × 2 654 435 761」「z × 805 459 861」→ XOR → mod T；π₂ 沿用第一集的顏色，π₃ 用新顏色。角標「NGP Eq. 4, p.4」。
- 6:08 三個大小不同的立方體格（粗、中、細）疊在一起，查詢點在每層連 8 個角；右側計數「16 levels × 8 corners = 128 lookups → 32 numbers」角標「Computed」。整組標「Illustration」。
- 6:13 兩個小 MLP：「32」→ [64] →「16」，第一個輸出格塗色並標「log σ → σ」；「16」＋「SH(**d**): 16」→ [64] → [64] →「RGB」。整組標「Instant-NGP NeRF model (NGP p.9)」，下方小字「our implementation uses the same layout」。說「密度只看位置」時，方向箭頭只連到第二個 MLP，第一個 MLP 旁打一個「no **d**」標記。
- 6:25 消融長條圖（三根橫條）：「Complete model 31.01」「No positional encoding 28.77」「No view dependence 27.66」，後兩根旁標差值「−2.24」「−3.35」（角標 Computed）。橫軸不從 0 開始時畫斷軸記號。角標「Redrawn from arXiv:2003.08934 Table 2, p.14 · avg. of 8 synthetic scenes」。
- 6:40【自製實驗】F（**只在過 SPEC.md 判定門檻第 2 條時放**，約 15 秒）：同一測試視角三張並排的球部放大：`F/recon/gt_view{id}.png`（標「ground truth」）、`F/recon/with_dir_view{id}.png`（標「with direction」）、`F/recon/no_dir_view{id}.png`（標「without direction」）；id＝`F/meta.json` 中看得到球高光的那個視角。後兩張下方各一行小字：球區域 PSNR（`F/viewdep.csv`，region=sphere，3 seeds 平均）。角標「Our experiment」。不過門檻時：畫面停在消融長條圖上直到 6:55，**不加任何 F 的畫面或字卡**（SPEC.md 實驗 F：不過門檻不放畫面），只有一句旁白。

---

## 第 7 段　回答上一集的問題：表面真的主導碰撞的梯度嗎（6:55–8:00，65 秒）

**要講的事**
1. 一句回顧（短）：「Last time, a 2D image had no empty space; we had to fake unequal importance.」（上一集的情況：2D 圖片沒有空白空間，要人工把一半像素的權重調低才看得到效果。）
2. 論文原文一句（畫面顯示 NGP p.5 的完整句子，旁白只唸重點）：「Instant-NGP says a surface point has high visibility and high density, and both multiply its gradient.」
3. 我們的讀法一句（旁白「our reading」；界線要清楚）：權重 w_k = T_k α_k 正好是兩個因子相乘——T_k 是「還沒被前面擋掉的比例」（可見度），α_k 是這個樣本自己的不透明度（密度越高越接近 1）；第 5 段算過，在輸出 log 密度的模型裡，一個樣本不論走顏色還是密度那條路，收到的修正都不超過 w_k（Computed, for a log-density model like NGP's and ours；SPEC.md 判定門檻第 13 條）。空氣樣本 α ≈ 0、被擋住的樣本 T ≈ 0，w 都接近 0。——**這是我們的推導，不是論文寫的式子**；把論文的 visibility／density 對到 T_k／α_k 是【推定】。旁白不可說「越密梯度越大」：密度那條路的實際值是 T_k · τ e^{−τ} · […]（τ = σ_k δ_k），樣本很不透明時反而變小（備查，不上畫面）；我們只主張「不超過 w」。接著說：上界不等於實際占比，而且 hash 表的每一列是很多格點共用的，所以還是要量（實驗 E）。**旁白定稿範圍**（約 46 字，講稿不可超過）：「Our reading: a sample's weight is visibility times its own opacity. And in a model that outputs log-density, like theirs and ours, no sample gets a correction bigger than its weight. But a cap is not a share, and every slot is shared, so we measure.」
4. 【自製實驗】E1（畫面與數字照放，**旁白不唸**；第四輪驗收後為了容量改成不唸）：表面格點所在的那一列，同列的其他格點有多少是空白空間的（`frac_others_empty` 的 `level=all` 值＝各有 hash 的層以 `n_surface` 加權的平均，SPEC.md 判定門檻第 8 條；T = 2^19）。
5. 【自製實驗】E2 兩句（主圖：`level=all`、T = 2^19、step 5000，三類格點各兩根長條：「個數占比」vs「梯度占比」；`level=all` 的算法照 SPEC.md 判定門檻第 3 條：先把所有有 hash 的層的格點個數、被取樣次數、梯度量級各自加總，再算三類的占比；T = 2^15 只當補充，不上畫面）：
   - 第一句（但書；依據是**初始化**，不是量測結果）：「Our model starts as a uniform fog, so early on empty space carries weight too; we measure at steps 100, 1,000 and 5,000.」（約 22 字）依據：`exp/nerf.py` 的初始化（hash 表初值 𝒰(−10⁻⁴, 10⁻⁴)、MLP bias 0 → log σ ≈ 0、σ ≈ 1）與 `E/meta.json` 的 `sigma_init_min`／`sigma_init_max`／`acc_init_med`（SPEC.md 判定門檻第 14 條）【自製實驗，待填】；若 meta 的數字顯示初始密度不是到處接近同一個值，這句要改寫。旁白不可說成「我們量到早期空的地方被修正」——那要看 E2 step 100 的數字。
   - 第二句：報 step 5000 時 empty 的個數占比與梯度占比。
   - 步數對比何時升為主圖（SPEC.md 判定門檻第 4 條，照抄）：empty 類的 `grad_frac / vertex_frac`（`level=all`、三 seed 平均）在 step 100 與 step 5000 分別落在 0.5 的兩側時，才把「早期 vs 後期」畫成主圖（step 100 與 step 5000 兩組並排），第二句改成兩個步數各報一次；否則只用一句旁白帶過（只報數字、不下評語：「At steps 100 and 1,000, empty space's share of the gradient was X and Y.」，約 15 字，算進字數；若 r_s 或 r_v 在不同步數落在門檻的不同側，照 SPEC.md 實驗 E「結論怎麼寫」分階段講）。
   - **升級時怎麼改（維持容量）**：若升為步數對比，「否則一句旁白帶過」那句不用，第二句改成 step 100 與 step 5000 各報一次，結論依兩個步數各一個短句；全段仍須 ≤ 162 字，講稿階段以實際字數核對。（E1 在兩種情況下都不唸。）
6. 結論一句（分支，不預設答案；SPEC.md 判定門檻第 7 條，`level=all`、T = 2^19、step 5000、三 seed 平均）：令 r_v＝empty 的 `grad_frac / vertex_frac`、r_s＝empty 的 `grad_frac / visit_frac`。每個比值各自依第 7 條選詞：r < 0.5 說「遠低於」（far less than its share）、0.5 ≤ r ≤ 2 說「和個數占比差不多」（about its share）、r > 2 說「遠高於」（far more than its share）；兩個比值的結論不同時兩個都講。
   - r_v < 0.5 且 r_s < 0.5 →「Empty space gets far less than its share, even per visit: in our scene, the paper's explanation holds.」（SPEC.md 實驗 E「結論怎麼寫」：論文的說法是「每個樣本的梯度量級」，所以要 r_v 與 r_s 都 < 0.5 才說成立。）
   - r_v < 0.5、r_s 在 0.5–2 →「Empty space gets far less than its share of vertices, but about its share per visit: it's sampled less, not weaker each time.」
   - r_v < 0.5、r_s > 2 →「Empty space gets far less than its share of vertices, yet far more per visit: it's sampled far less」，照實報兩個數字，不說論文成立。
   - r_v 在 0.5–2 →「Empty space gets about its share of the gradient」，再依 r_s 的詞補半句；不說論文成立，也不替論文辯護。
   - r_v > 2 →「Empty space gets far more than its share」，照實報數字。
   - 若依 SPEC.md 判定門檻第 4 條升為步數對比，結論分 step 100 與 step 5000 各套一次上面的選詞，照實分階段講。
7. 【自製實驗】E3（SPEC.md 判定門檻第 1 條＝實驗 E 的門檻，照抄：**最細一層、step 5000、三個 seed 合併後，`surface_grad_frac` 的四分位範圍（Q1–Q3）整段在 0.5 的同一側**才用 E3 的畫面；否則只報 E1、E2）。**預設不佔旁白**：過門檻時只在結論那幾秒放一張盒鬚圖小窗；不過門檻就不放。段長不變。
8. 數字：【自製實驗，待填：summary.md／E/vertex_classes.csv｜frac_others_empty 的 level=all 值（SPEC.md 判定門檻第 8 條）｜log2T=19】；【自製實驗，待填：E/grad_share.csv｜vertex_frac、visit_frac、grad_frac｜log2T=19，level=all，class × step ∈ {100, 1000, 5000}，3 seeds 平均】；【自製實驗，待填：summary.md「判定」節的 E2 比值 r_v、r_s 與 SPEC.md 判定門檻第 4 條的判定】；【自製實驗，待填：summary.md 的 E3 Q1、中位數、Q3｜最細一層、step 5000、三 seed 合併】。

【自算】預估英文旁白（不升級的那一支）：點 1 約 15＋點 2 約 16＋點 3 約 46＋點 4 0（不唸）＋點 5 約 52（第一句 22＋第二句約 15＋帶過句約 15）＋點 6 約 24（取最長分支）＋點 7 0＝153 字 ≤ 容量 65 × 2.5＝162.5 字。升級的那一支：點 5 約 22＋兩個步數各約 15＝52、點 6 兩個短句約 30 → 約 159 字。

**論文依據**
- NGP p.5, §3「Implicit hash collision resolution」（facts.md 第 15 節第 1 條）：「When training samples collide in this way, their gradients average.」；「For example, a point on a visible surface of a radiance field will contribute strongly to the reconstructed image (having high visibility and high density, both multiplicatively affecting the magnitude of gradients) causing large changes to its table entries, while a point in empty space that happens to refer to the same entry will have a much smaller weight.」；「As a result, the gradients of the more important samples dominate the collision average and the aliased table entry will naturally be optimized in such a way that it reflects the needs of the higher-weighted point.」
- 論文沒有把 visibility、density 對應到 volume rendering 的哪個量（facts.md 第 15 節第 1 條）。本集把它們讀成權重 w_k = T_k α_k 的兩個因子 T_k 與 α_k 是我們的【推定】；所依據的式子 ∂Ĉ/∂**c**_k = w_k、∂Ĉ/∂log σ_k = σ_k δ_k [T_{k+1} **c**_k − Σ_{i>k} w_i **c**_i] 與上界 ≤ w_k 是我們依 NeRF Eq. 3 (p.6) 與 NGP p.9 的 log-space density 推導的【自算】（第 5 段；SPEC.md 判定門檻第 13 條），論文沒有寫這條式子。
- 顏色路徑 ∂Ĉ/∂**c**_k = w_k、密度路徑 ∂Ĉ/∂log σ_k 的式子與心算值：第 5 段【自算】。
- E2 量的是 dL/d特徵 的總量（同時含密度與顏色兩條路）（SPEC.md 實驗 E2）；E 的 `meta.json` 記錄 density activation 的名稱與定義（SPEC.md 判定門檻第 13 條）。
- 第一集實驗：`s4/ep01/exp/C/weighted_psnr.csv`（T = 2¹²，右半 PSNR 38.61 vs 30.23，+8.39 dB）與 `weighted_psnr_control_T20_dense.csv`（+1.61 dB），見第一集 `script.json` s5_08–s5_10。本段旁白只用一句短回顧，不唸數字；8.39 只在畫面小字。

**畫面**
- 6:55 第一集問題卡：上一集的「兩支梯度箭頭打到同一列」畫面縮圖，標「Last episode: does the surface really dominate?」；下面小字「2D image: no empty space — only after we faked unequal importance (+8.39 dB)」角標「Our experiment, episode 1」。
- 7:01 引文卡：NGP p.5 的「For example, a point on a visible surface …」完整一句（照上面論文依據的原文，不刪字），其中「high visibility and high density, both multiplicatively affecting the magnitude of gradients」用黃色標亮；下方一行較小的「… the gradients of the more important samples dominate the collision average …」。角標「NGP p.5」。
- 7:07 引文卡縮到上方。下方寫出「w_k = T_k · α_k」，T_k 下方標「visibility?」（小字「not yet blocked」）、α_k 下方標「density?」（小字「this sample's own opacity」），這兩個標籤另標「Our reading」。下一行「|update to sample k| ≤ w_k　(color path = w_k, log-density path ≤ w_k)」，角標「Computed · for a log-density model like NGP's and ours」。再下一行字卡「a cap is not a share · each slot is shared → we measure」。不寫 σ_k δ_k · T_{k+1} 那條分解式（會讓人以為越密梯度越大）。
- 7:23【自製實驗】E1：一個 hash 表的一列（一個長方格）被很多條線連進來，線依格點類別上色：橘「surface」、灰「empty」、深藍「inside」——這個連線圖是示意，標「Illustration」。旁邊一行數字「slots holding a surface vertex: X% of the others are empty」（`frac_others_empty`，`level=all`＝以 `n_surface` 加權的平均，SPEC.md 判定門檻第 8 條）。角標「Our experiment · T = 2^19 · all hashed levels」。
- 7:31【自製實驗】E2 主圖：三組（surface／empty／inside），每組兩根長條：「share of vertices」（vertex_frac）與「share of gradient」（grad_frac），`level=all`、T = 2^19、step 5000，取自 `E/grad_share.csv`，3 seeds 平均＋誤差棒。右下小字兩行：「share of visits: …」（visit_frac）、「step 100 / 1000: …」（照實際數字填）。若依 SPEC.md 判定門檻第 4 條升級為步數對比，主圖改成 step 100 與 step 5000 兩組並排。角標「Our experiment · T = 2^19 · all hashed levels」。
- 7:49 結論：依第 6 點選定的分支，用一個框圈出 empty 那組，框旁一行結論字。E3 過門檻時，右下角同時放一個盒鬚圖小窗（最細一層、step 5000、三 seed 合併），y 軸「surface share of gradient in a shared slot」，y = 0.5 畫一條虛線「equal split」（`E/slot_duel.csv`），角標「Our experiment · T = 2^15 · finest level」；不另配旁白。不過門檻就不放。

---

## 第 8 段　實際結果：我們的對照＋論文的表＋回頭看原始數字（8:00–9:15，75 秒）

**要講的事與數字**

1. **我們自己的對照**（約 30 秒）【自製實驗】A：同一套程式、同一個場景、同樣的取樣（每條光線 128 個樣本、沒有 occupancy grid）；換的是 encoding 與 MLP——hash＋兩個小 MLP（T = 2¹⁹）vs frequency encoding＋8 × 256 的大 MLP——以及各自的 optimizer 設定（hash：Adam lr 1e-2、betas (0.9, 0.99)、eps 1e-15；freq：Adam lr 5e-4；SPEC.md 共同設定）。旁白說「each with its own optimizer settings」。
   - 先講清楚（旁白一句「Our NeRF-style model is not the original NeRF」，細節放畫面小字）：我們的 frequency 模型是「NeRF 式」，**不是** NeRF 原版：單階段取樣（沒有 coarse／fine）、我們自己的訓練設定（學習率不衰減、密度 activation 與 hash 模型共用同一種、optimizer 設定與 hash 不同）。Instant-NGP 論文裡的 frequency baseline 也不是 NeRF 原架構。
   - 同樣時間（主畫面）：hash_T19 跑完 10 000 步所花的時間，freq 跑到第幾步、幾 dB；並排兩張同一測試視角的渲染圖。【自製實驗，待填：A/meta.json｜equal_time（freq 的步數）】、【自製實驗，待填：summary.md 的 A 衍生數字：相同 wall-clock 下 freq 的 PSNR；freq 追上 hash 第 1000／2000 步 PSNR 所需步數與秒數】。
   - 同樣步數（一句）：第 10 000 步時兩者的 PSNR。【自製實驗，待填：A/curves.csv｜psnr_db｜step=10000，method ∈ {hash_T19, freq_8x256}，3 seeds 平均】
   - 每步時間與參數量：【自製實驗，待填：A/summary.csv｜ms_per_step_mean、enc_params、mlp_params】（原型：hash 每步 27.8 ms、freq 57.7 ms；hash 10 000 步 278 s 達 35.1 dB，freq 5000 步 289 s 達 31.0 dB 且仍在上升，原型，僅供參考）。
   - hash_T15：**旁白不提、畫面不放**（避免多一條要解釋的線）；數字只留在 summary.md 與資訊欄。
   - 這裡沒有 SPEC 判定門檻，所以**不分支、不下評語**：旁白只報「同樣時間」與「同樣步數」兩組數字，不說「追上／沒追上」「差距就在這裡」（要加評語需主對話在看到數字前定門檻，見最後一節第 5 條）。
   - 一定要說：我們的數字不能和論文直接比——不同硬體、純 PyTorch、400 × 400 的自製場景。
2. **論文的表**（約 18 秒）：重畫 NGP Table 2 的平均欄。Hash 15 秒 31.407 已超過 NeRF 原版的 31.005；5 分鐘 33.176，與 mip-NeRF 的 33.090 相當。同一套實作換成 frequency encoding、MLP 相應放大，5 分鐘只有 30.056。NeRF、NSVF、mip-NeRF 的數字是從各自論文抄來的。旁白：NeRF「about 31」。
3. **回頭看原始數字**（約 25 秒）
   - 「20–60×」：論文說 frequency 版大約 5 分鐘接近 NeRF 的品質，被完整方法 5–15 秒超越，所以是 20–60 倍。【自算】300 / 15 = 20、300 / 5 = 60。用同一張表檢查：Hash 15 s 平均 31.407 > Frequency 5 min 30.056，8 個場景中 7 個較高（只輸 Materials）→ **20 倍成立**；Hash 5 s 平均 29.261 < 30.056，8 個場景只有 Mic、Ficus 較高 → **60 倍那端用平均 PSNR 對不上**。另外 caption 把它歸給 hash encoding，正文歸給「hash encoding 加上較小的 MLP」。
   - 「1–2 天」vs「∼hours」：**不進旁白**；在 8:30 的表格旁放一行小字腳註（NeRF 自己寫單張 V100 約 1–2 天；Instant-NGP 的 Table 2 把 NeRF 標成「∼hours」）。
   - 結論不變，但和上一集一樣：值得回頭看原始數字。

【自算】預估英文旁白：點 1 約 76＋點 2 約 34＋點 3 約 58＝168 字 ≤ 容量 75 × 2.5＝187.5 字。

**論文依據**
- Table 2 平均欄：Hash 1 s 21.202、5 s 29.261、15 s 31.407、1 min 32.635、5 min 33.176；mip-NeRF 33.090、NSVF 31.739、NeRF 31.005（皆 ∼hours）；Frequency 1 min 26.669、5 min 30.056 (NGP p.10, Table 2)。avg 欄有 4 格與逐場景平均差在最後一位（facts.md 第 14 節第 5 條），畫面照原表。
- 「values taken from the respective papers」(NGP p.10, Table 2 caption)。
- NGP 的 Frequency baseline 不等於 NeRF 原架構：density 7 層 × 256、color 1 層 × 256、frequencies 16／4、lr 10⁻³ (NGP p.14, App. D)；且用 NGP 自己的 ray marcher 與 occupancy grid（facts.md 第 14 節第 12 條）→ 旁白不可說「Hash vs Frequency 就是 Instant-NGP vs NeRF」。
- NeRF 原版的訓練設定（對照我們的 freq 模型）：lr 從 5 × 10⁻⁴ 指數衰減到 5 × 10⁻⁵ (NeRF p.9)；coarse／fine 兩個網路 (NeRF p.8)；σ 經 ReLU (NeRF p.18, Fig. 7)。我們的 freq：lr 5e-4 固定、單階段、密度 activation 與 hash 共用（SPEC.md 共同設定；`exp/README.md` 設計選擇第 20、24、25 條；hash 模型另有 MLP 權重的 weight decay，數值照 `exp/README.md` 與各 run 的 `meta.json`）。
- 「20–60×」原文：caption「amounting to a 20–60× improvement that can be attributed to the hash encoding」；正文「caused by the hash encoding and smaller MLP」(NGP p.10)。逐場景比較與結論：facts.md 第 14 節第 11 條（Materials 28.25 < 28.93；5 s 只有 Mic 32.60 > 31.89、Ficus 30.35 > 28.74）。
- 每步時間：Hash ∼6 ms／step、5 min 約 50 k steps；Frequency ∼30 ms／step、5 min 約 10 k steps，延長訓練可能還會進步 (NGP p.10, §5.4)——可放在畫面小字，說明 frequency 5 min 不是收斂值。
- 「100–300k iterations … about 1–2 days」(NeRF p.9)；「∼hours」(NGP p.10, Table 2)；「on the order of hours」(NGP p.10)（facts.md 第 14 節第 3 條）。

**畫面**
- 8:00【自製實驗】A 並排（主畫面，約 14 秒）：左「hash + small MLPs · 10,000 steps」放 `A/recon/hash_T19_view{id}_step10000.png`；右「NeRF-style encoding, our code · same training time」放 `A/recon/freq_8x256_view{id}_step{equal_time}.png`（步數取自 `A/meta.json` 的 `equal_time`；視角 id 同 C1，取自 `C/meta.json`）。兩張下方各一行：訓練時間與 PSNR。同一個放大框（poster 的字、細柱）在兩張上同步放大。角標「Our experiment · GPU【待填：A/meta.json｜gpu】 · pure PyTorch · 400×400 · our scene」。
- 8:14 曲線圖：PSNR 對「training time (s)」，兩條線（「hash, T = 2^19」、「NeRF-style encoding, our code」），每條是 3 seeds 平均＋範圍帶，資料取自 `A/curves.csv`（x＝train_wall_s，y＝psnr_db）。hash_T19 跑完 10 000 步的時間畫一條垂直虛線，與 freq 曲線的交點標值。右側小表（`A/summary.csv`）：每步 ms、encoding 參數、MLP 參數。不放 hash_T15。角標「Our experiment」。
- 8:24 一行字卡：「Our numbers are not comparable to the paper's (different hardware, code, scene)」；下方小字「Ours: single-stage sampling, our training and optimizer settings · NGP's frequency baseline isn't NeRF's original network either (NGP p.14)」。
- 8:30 重畫 NGP Table 2 平均欄成橫條圖，十根條：Hash 1 s／5 s／15 s／1 min／5 min、NeRF（31.005）、NSVF、mip-NeRF、Frequency 1 min／5 min。Hash 系列一色、三個外部方法灰色、Frequency 另一色。橫軸不從 0 開始時畫斷軸記號。角標「Redrawn from arXiv:2201.05989 Table 2, p.10 · NeRF, NSVF, mip-NeRF values from their papers」。表格下方一行小字腳註（不唸）：「NeRF's own paper: about 1–2 days on one V100 (NeRF p.9); this table lists NeRF as '∼hours' (NGP p.10)」。
- 8:44「20–60×」檢查：上方原文小引文「a 20–60× improvement」角標「NGP p.10」。下方一條時間軸：5 s、15 s、5 min 三個刻度；兩條弧線從 5 min 拉到 15 s（標「300 / 15 = 20」）與 5 s（標「300 / 5 = 60」），角標「Computed」。15 s 那條弧線旁放「31.407 > 30.056 ✓」與 8 個小方格（7 綠 1 紅，紅格標 Materials）；5 s 那條旁放「29.261 < 30.056 ✗」與 8 個小方格（2 綠 6 紅，綠格標 Mic、Ficus）。小方格角標「Redrawn from arXiv:2201.05989 Table 2, p.10」。
- 9:08 結論字卡：「The conclusion stands — but check the raw numbers」。

---

## 第 9 段　限制（9:15–10:15，60 秒）

**論文自己寫的、或論文設定裡的前提**（NeRF 沒有名為 Limitations 的章節；畫面最多 4 張卡，每張一句旁白）
1. **要先知道相機位姿；一個場景一個網路、場景是靜止的**（一張卡、一句）：合成資料用 ground truth，真實照片要先用 COLMAP（structure-from-motion 工具）估出相機位置、內參與場景範圍；每個場景各自最佳化一個網路；NeRF 表示的是 static scene（旁白說「fits one network per static scene」，不說「論文承認不能處理動態」）。
2. **照片數量**（一張卡、一句；兩個出處分開標）：
   - 論文的說法：輸入影像變少時表現下降（25 張 27.78、50 張 29.79、100 張 31.01 dB）；但只用 25 張時，仍在所有指標上勝過拿 100 張的 NV、SRN、LLFF（只放畫面小字，不唸）。論文沒有給最少要幾張。旁白不在論文名下用「breaks／collapses」。
   - 我們實驗 B 的結果（Our experiment）：照 SPEC.md 判定門檻第 5 條（照抄）：n = 3 與 n = 5 的最終測試 PSNR（三 seed 平均）都比 n = 100 低 10 dB 以上才用「breaks」這類字眼（「with very few photos, ours breaks」）；否則照數字講（「ours, 3 photos: X dB vs 100 photos: Y dB」）。
3. **渲染很貴**（一張卡、一句）：每張影像要 1.5 到 2 億次網路查詢，在 V100 上大約 30 秒一張。
4. **Instant-NGP 自承的弱項**（一張卡、一句）：為了速度用小 MLP，在反光複雜的 Materials 場景輸給 mip-NeRF 與 NSVF。

**我們量到的、和我們的實作少了什麼（本頻道的判斷，不是論文的說法）**
5. 【自製實驗】D：期望深度（expected depth），一張圖、一句結論。三種「深度」照 SPEC.md 的定義：`exp`＝Σ w_i t̄_i（t̄_i 取區間中點，**沒有**除以 Σw；只有 Σw = 1 時才等於權重的平均位置）、`expn`＝`exp` / Σw、`med`＝T 降到 0.5 的位置。判定照 SPEC.md 判定門檻第 6 條（照抄；**一律用評估 2048 樣本、hash_T19、訓練 S = 128 那一組判定，其他組當趨勢**）：
   - 「Σw 接近 1」：`acc_med` ≥ 0.99（三 seed 平均，`exp/README.md`「與 SPEC 不同之處」一節的第 15 條）。
   - 「偏」：帶號偏移的三 seed 平均，其絕對值同時大於三 seed 樣本標準差的 2 倍、且大於 0.1 × `mean_delta`。
   - **(a) 表面前方的權重尾巴**：`expn` 偏、`med` 不偏、`acc_med` ≥ 0.99 → 旁白（**方向依帶號平均的正負號選詞**：負＝「in front of」「toward the camera」，正＝「behind」「away from the camera」；下面以負號為例）：「our expected depth, even divided by the total weight, sits X in front of the true surface, about Y sampling gaps, while the half-blocked point barely misses the true surface: weight spread on the near side of the surface pulls the average toward the camera.」（X＝`expn_signed_med` 的絕對值；正號時把 in front／near side／toward 換成 behind／far side／away from。）
   - **(a′) 沒積滿**：`exp` 偏但 `expn` 不偏 → 旁白：「our expected depth is off by X only because the ray isn't fully blocked: the unblocked part adds nothing to the sum, so the total comes up short. Divide by the total weight and the offset goes away.」（只在 `exp` 的帶號平均為負時用這句；若為正，歸到 (c) 只報數字。）（沒被擋住的部分在加總裡貢獻 0，所以 `exp` 偏小＝偏向相機；不可說成「算到背景那邊」。）
   - **(b) 表面偏移**：`med` 與 `expn` 都偏 → 旁白才可以說「the predicted surface sits in front of (或 behind，依正負號) the true one, by X, about Y sampling gaps」（X＝`med_signed_med` 三 seed 平均的絕對值；不加「slightly」之類沒有門檻的幅度詞）。
   - 「half-blocked point」＝T = 0.5 的位置；第 4 段 C3 出現三角形時已用半句旁白定義（「the triangle marks the half-blocked point: where half the light has been blocked」），這裡沿用同一個詞。
   - **(c) 其他或三 seed 方向不一致**（「方向不一致」＝判定所用的偏移欄位裡有 seed 的正負號和平均相反，`exp/README.md`「與 SPEC 不同之處」一節的第 15 條）：只報數字、不講原因。
   - 「和取樣間距有關」（SPEC.md 判定門檻第 6 條）：只有 S = 64、128、256 三組的 `expn_signed_med` 絕對值隨 S 增加而單調變小（三 seed 平均）時，才可在 (a)／(b) 的句尾加「and it shrinks as sampling gets denser」；否則不提取樣間距的關係。
   - 除非結果是 (b)，影片一律說「expected depth」，不說「the surface is closer」。任何分支都不講尾巴「為什麼」出現（沒有另外證據；SPEC.md 實驗 D「結論怎麼寫」）。
   - 量級感：偏移同時說成「約幾個取樣間距」（【自算】偏移 ÷ `mean_delta`），避免觀眾以為幾何錯得很離譜。
   - frequency 模型（`model=freq_8x256`）的對照數字只留在 summary.md 與資訊欄，影片不放。
   - 數字：【自製實驗，待填：D/bias.csv｜exp_signed_med、expn_signed_med、med_signed_med、acc_med、mean_delta｜model=hash_T19、train_samples=128、eval_samples=2048，3 seeds 平均與樣本標準差（判定用）；train_samples ∈ {64, 256} 的 expn_signed_med（SPEC.md 判定門檻第 6 條的趨勢判定）】；【自製實驗，待填：summary.md「判定」節的 D 分支】（原型只量了舊的期望深度定義，區間起點、未除以 Σw：2000 步時 64 樣本約 −0.017～−0.021、128 樣本約 −0.010～−0.012、256 樣本約 −0.007；freq 約 −0.001；取樣間距約 0.02 場景單位，原型，僅供參考）。
6. **我們的實作少了什麼**（一句）：沒有 hierarchical（coarse／fine）取樣、沒有 occupancy grid（Instant-NGP 用它跳過空白區域）、學習率不衰減、純 PyTorch，所以我們的速度**不能**和論文比。（Instant-NGP 自己說 ray marching 策略本身的貢獻還沒有被獨立量化——只放資訊欄，不唸。）

【自算】預估英文旁白：卡 1 約 13＋卡 2 約 27＋卡 3 約 19＋卡 4 約 8＋點 5 約 51（取最長的 (a) 分支含句尾）＋點 6 約 21＝139 字 ≤ 容量 60 × 2.5＝150 字。

**論文依據**
- 「we use ground truth camera poses, intrinsics, and bounds for synthetic data, and use the COLMAP structure-from-motion package [39] to estimate these parameters for real data」(NeRF p.9, §5.3)。
- 每個場景各自最佳化一個網路，需要影像、位姿、內參、場景範圍 (NeRF p.8–9, §5.3)。
- 「We represent a static scene as a continuous 5D function」(NeRF p.1, §1；facts.md 第 15 節第 2 條)。
- 照片數量：rows 5、6 顯示輸入影像減少時表現下降 (NeRF p.13, §6.4)；「Note that our method's performance using only 25 input images still exceeds NV, SRN, and LLFF across all metrics when they are provided with 100 images」(NeRF p.13, §6.4；facts.md 第 8.4 節)；rows 5、6、9 的 PSNR 27.78、29.79、31.01 (NeRF p.14, Table 2)；最少張數論文沒寫（facts.md 第 13 節第 1 條）。
- 合成資料每張 640k rays、真實 762k rays，每張渲染影像 150–200 million 次網路查詢；「On an NVIDIA V100, this takes approximately 30 seconds per frame」(NeRF p.17–18, App. A)。【自算】800 × 800 × 256 = 163.84 M（facts.md 第 6.2 節）。
- Materials：Hash 5 min 29.78、mip-NeRF 30.71、NSVF 32.68 (NGP p.10, Table 2)；歸因於小 MLP (NGP p.10)。
- ray marching 貢獻未獨立量化 (NGP p.10, §5.4)；occupancy grid (NGP p.15, App. E.2)。
- 實驗 D 的定義、欄位、「沒積滿」的排除條件與判定門檻：SPEC.md 共同設定「深度的兩種定義」、實驗 D、判定門檻第 6 條；`expn` 的定義見 `exp/README.md`「深度的定義」。

**畫面**
- 9:15 四張小卡由上而下逐條出現（每張一句旁白），每張左邊一個圖示：
  1. 相機＋問號、一個網路框住一個場景：「Known camera poses (COLMAP for real photos) · one network per static scene」角標「NeRF p.1, p.8–9」。
  2. 照片數量卡，兩行：
     - 上行三根長條（25／50／100 張：27.78／29.79／31.01）＋一行小字「25 photos still beat NV, SRN, LLFF given 100」，角標「Redrawn from arXiv:2003.08934 Table 2, p.14 · text p.13」。
     - 下行：我們的 n = 3 新視角縮圖 `B/recon/n3_view{id}_rgb.png` 與一行字（依第 2 點、SPEC.md 判定門檻第 5 條：「ours, 3 photos: breaks」或「ours: 3 photos X dB vs 100 photos Y dB」），角標「Our experiment」。
  3. 時鐘：「150–200 M network queries · ≈30 s per frame on a V100」角標「NeRF p.17–18」；下一行「800 × 800 × 256 = 163.84 M」角標「Computed」。
  4. 反光球圖示：「Small MLP struggles with complex reflections (Materials: 29.78 vs mip-NeRF 30.71, NSVF 32.68)」角標「NGP p.10, Table 2」。
- 9:43【自製實驗】D（一張圖）：回到第 4 段 C3 那條光線的 w 剖面（`C/ray_{name}.csv`，name＝方塊正面那條；最終模型、seed 0），x 軸「distance along the ray t」、y 軸「weight w」；GT 深度一條垂直虛線（`C/rays.json` 的 `gt_depth`）；GT 前方超過 0.02 的區域塗淡色並標「front mass」。兩個標記，位置都用 summary.md 的 C3 正式數字（SPEC.md 判定門檻第 12 條；不從 csv 的 T 欄重估）：菱形＝`gt_depth`＋「`exp` − GT 深度」、三角形＝`gt_depth`＋「T = 0.5 的位置 − GT 深度」；圖例一行「◆ expected depth · ▲ T = 0.5」。下方一行小字：判定用的數字（`D/bias.csv`，hash_T19、S = 128、eval 2048、3 seeds：`exp`、`expn`、`med` 的帶號偏移與 `acc_med`），標「judged on all test pixels」。依分支選定的標題字卡：(a)「Expected depth is pulled toward the camera by weight on the near side of the surface」（正號時改 away from ／ far side）／(a′)「Expected depth comes up short because the ray is not fully blocked」／(b)「Predicted surface sits in front of the true one」（正號時改 behind）／(c)「Expected depth: the offsets we measured」（不帶原因）。角標「Our experiment · one ray, final model」。
- 10:05「What our code leaves out」小卡四行：「no coarse/fine sampling」「no occupancy grid」「no learning-rate decay」「pure PyTorch」；下方小字「so our timings are not comparable to the paper's」。

---

## 第 10 段　收尾、預告與出處（10:15–10:40，25 秒）

- 一句話總結：沒有人告訴網路 3D 長什麼樣子；我們只要求它在 100 張照片上都畫對，幾何就是多視角一致的副產品。Instant-NGP 把記憶交給 hash 表，並在它自己的設定上報告幾秒到幾分鐘的訓練時間（「1–2 天」第 1 段已講過，這裡不重複，也不暗示同條件的比較）。**旁白定稿範圍**（約 35 字）：「Nobody showed the network any 3D; getting 100 photos right was enough for the geometry to appear. Instant-NGP hands that memory to a hash table and reports seconds to minutes, on its own setup.」我們的實驗 A 只照數字報，不放進總結。
- 預告（鋪陳只用 NeRF 自己的設定）：NeRF 的合成場景都被縮放進一個邊長 2 的立方體；真實場景只做「往前看」的 forward-facing 拍法，用 NDC 把一直延伸到無限遠的深度壓進有界範圍。下一集：*Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*。旁白只說一句「NeRF's synthetic scenes sit in a small box, and its real ones all face forward」（NDC 只上畫面、不唸），再唸出篇名；**不加**任何暗示它內容的問句或敘述（不說它解決了什麼、不問「如果繞一圈呢」）。
- 出處卡（畫面停 5 秒，資訊欄也放一份）：
  - NeRF：Mildenhall et al., arXiv:2003.08934 v2；ECCV 2020 (oral)
  - Instant-NGP：Müller et al., arXiv:2201.05989 v2；ACM TOG 41(4) Article 102
  - 下一集：Barron et al., Mip-NeRF 360, arXiv:2111.12077
  - NeRF 官方程式碼 github.com/bmild/nerf（MIT；本片未使用）；Instant-NGP 官方程式碼 github.com/NVlabs/instant-ngp（NVIDIA Source Code License，非商用；本片未使用）
  - 標明「論文圖表皆為重畫」「標『Our experiment』的數字與畫面由本頻道程式與自製場景產生」「標『Computed』的數字為本頻道計算」。

【自算】預估英文旁白：總結約 35＋預告與篇名約 23＝58 字 ≤ 容量 25 × 2.5＝62.5 字（出處卡不唸）。

**論文依據**
- 合成場景縮放到以原點為中心、邊長 2 的立方體內 (NeRF p.17, App. A「Volume Bounds」)。
- 真實場景內容可能延伸到無限遠，用 NDC 把深度範圍映到 [−1, 1] (NeRF p.17, App. A)；forward-facing、far bound 假設為無限遠 (NeRF p.21, App. C)；真實資料集是 Real Forward-Facing (NeRF p.10, §6.1)。論文沒有 360° 真實場景的實驗（facts.md 第 11 節第 5 條、第 13 節第 9 條）——旁白只說「NeRF 的真實場景實驗都是往前看的」，不說「NeRF 做不到 360°」。
- 下一集篇名、作者、arXiv 號：facts.md 第 15 節第 4 條（「除了篇名、作者、編號之外，本集不可對它的內容做任何斷言」）。

**畫面**
- 10:15 hero turntable 的最後 30 格縮小在中央繼續轉，上方總結句的英文字卡。角標「Our experiment」。
- 10:27 兩張小示意（Illustration）：左「Synthetic scenes: inside a box of side 2」（一個方框裡的物體，四周相機）角標「NeRF p.17」；右「Real scenes: forward-facing only」（一排相機都朝同一方向，前方的格線往遠方延伸）角標「NeRF p.10, p.21」。兩張之間**不放**問號或問句。
- 10:31 字卡「Next: Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields」＋小字「Barron et al., arXiv:2111.12077」。
- 10:35 出處卡（停 5 秒到 10:40）。

---

## 自製實驗規格

以 [exp/SPEC.md](exp/SPEC.md) 為準（本節只整理「哪一段用哪個輸出」，規格有衝突時以 SPEC 為準）。原型結果在 `exp/proto/README.md`，只當預期值。

**共同設定（摘要）**：自己寫的純 PyTorch（`exp/scene.py`、`exp/nerf.py`）；自製解析式場景，400 × 400、訓練 100 張、測試 25 張，白背景；單階段 stratified、每光線 128 樣本、NeRF Eq. 3、無 hierarchical、無 occupancy grid；hash 預設 L = 16、F = 2、T = 2¹⁹、N_min = 16、N_max = 512、density MLP 1×64 → 16、color MLP 2×64＋16 個球諧係數、Adam lr 1e-2、betas (0.9, 0.99)、eps 1e-15；freq 模型 10／4 個頻率、8×256、第 5 層 skip、Adam lr 5e-4；density activation `trunc_exp`（網路輸出 log σ，SPEC.md 判定門檻第 13 條）；4096 光線／步；seeds 0、1、2；深度兩種定義 `exp`（區間中點的期望深度，未除以 Σw）與 `med`（T = 0.5 的位置），最終評估另用 512 樣本（欄位 `_s512`），D 另用 2048 樣本；深度誤差只算 GT 有表面的像素，含帶號中位數（負＝預測較近），|誤差| 平均另報排除部分覆蓋像素的版本。所有 `meta.json` 的 GPU 欄位是 `gpu`。正式實驗全部用新程式重跑，不沿用 `proto/` 的 run。

| 實驗 | 用在 | 輸出檔（欄位） | 本大綱的用途 |
|---|---|---|---|
| hero | 1、2、3、5、10 | `hero/trainviews/`（16 張縮圖＋`cameras.json`）、`hero/turntable/rgb_、depth_（med）、gtdepth_、gt_{000..149}.png`＋`poses.json`、`hero/progress/step{N}.png` 與最終那張 `hero/progress/final.png`、`hero/meta.json`（test_psnr_db、turntable_psnr_db、med_abs_med、exp_signed_med、train_wall_s、ms_per_step、steps、gpu、depth_vmin、depth_vmax） | 照片牆、相機位置、turntable、訓練過程、訓練時間 |
| A | 5、8 | `A/curves.csv`（method,seed,step,train_wall_s,psnr_db,exp_mae,exp_abs_med,exp_signed_med,med_mae,med_abs_med,med_signed_med）、`A/summary.csv`（method,enc_params,mlp_params,steps,ms_per_step_mean,final_psnr_mean,final_psnr_std,…）、`A/recon/{method}_view{id}_step{N}.png`、`A/meta.json`（含 `equal_time`、`gpu`）、summary.md 的衍生數字 | 相同時間的並排渲染與曲線；C4 深度誤差曲線（`med_abs_med`） |
| B | 5、9 | `B/summary.csv`（n_views,final_psnr_mean,final_psnr_std,best_psnr_mean,best_step_mean,final_med_abs_med_mean,final_med_mae_mean,train_psnr_mean）、`B/curves.csv`、`B/recon/n{N}_view{id}_{rgb,depth}.png`（深度 `med`）、`B/recon/n{N}_train{id}_rgb.png`、`B/views_{N}.json` | 張數 → 測試 PSNR；一組訓練照片 vs 新視角對照；第 9 段照片數量卡 |
| C1 | 4 | `C/snap/view{id}_step{N}_{rgb,depth,acc}.png`（深度 `med`）、`C/meta.json`（視角 id、色階上下限） | C3 小圖（最終渲染＋像素位置）；固定測試視角 id 也給 A、B、F 用 |
| C2 | 2、5 | `C/slice/step{N}.npy／.png`、`C/slice/gt.png`、`C/slice_metrics.csv`（step,iou,floater_frac）、`C/meta.json`（切面高度、δ₀） | 密度切面、IoU（floater_frac 只在 summary 備查）；措辭照 SPEC 判定門檻第 10 條 |
| C3 | 4、9 | `C/rays.json`（像素座標、`gt_depth`）、`C/ray_{name}.csv`（t,sigma,alpha,T,w,r,g,b,…）、`C/ray_{name}_step{N}.csv`、summary.md 的三個差值 | 第 4 段 w 剖面；第 4、9 段的 T = 0.5 與期望深度標記（用 summary.md 的正式值，SPEC 判定門檻第 12 條）；第 9 段實驗 D 的示意剖面 |
| D | 4、9 | `D/bias.csv`（model,train_samples,seed,eval_samples,psnr_db,exp_signed_med,exp_abs_med,expn_signed_med,acc_med,med_signed_med,med_abs_med,front_mass_002,front_mass_005,mean_delta,ratio_exp；model ∈ {hash_T19, freq_8x256}）、`D/ray_{name}_{model}_S{train_samples}.csv`（本版影片不用）、`D/meta.json` | 第 9 段分支判定（eval 2048、hash_T19、S = 128，SPEC 判定門檻第 6 條）；第 4、9 段引用平均取樣間距 `mean_delta` |
| E | 7 | `E/vertex_classes.csv`（含 `frac_others_empty`；`level=all` 依 SPEC 判定門檻第 8 條）、`E/grad_share.csv`（log2T,seed,step,level,class,vertex_frac,visit_frac,grad_frac；含 `level=all` 列，第 3 條）、`E/slot_duel.csv`（seed,step,level,slot,n_surface,n_empty,surface_grad_frac）、summary.md 的 E3 Q1／中位數／Q3 與「判定」節 | 表面是否主導碰撞的總梯度；主圖 T = 2^19（第 3 條），T = 2^15 只當補充；E3 依第 1 條；措辭依第 4、7 條 |
| F | 6 | `F/viewdep.csv`（variant ∈ {with_dir, no_dir}, seed, region ∈ {all, sphere, rest}, psnr_db）、`F/recon/{with_dir,no_dir,gt}_view{id}.png`（3 個視角）、`F/meta.json`（視角 id） | 拿掉方向的影響；依 SPEC 判定門檻第 2、11 條決定上不上畫面與措辭 |

---

## 寫逐字稿前的待辦／疑點

（第二輪驗收時列的 hero 最終檔名、E2 合併算法、實驗 B 兩個門檻、E2 步數對比條件、實驗 D 門檻、SPEC 實驗 A 的段號殘留，都已由 SPEC.md 判定門檻第 3–6、8 條與 `exp/README.md`「與 SPEC 不同之處」一節的第 13、14 條解決，已從本節刪除；第 5 段心算用哪一版也已定為 log σ、只算 Eq. 3。）

1. **NGP p.5 的「visibility／density」對到權重 w_k = T_k α_k 的兩個因子**：寫成【推定】、旁白「our reading」、畫面「Our reading」；「修正量不超過 w_k」是我們的推導，畫面標「Computed · for a log-density model like NGP's and ours」（第 7 段第 3 點；facts.md 第 15 節第 1 條記的是同一個讀法）。旁白與畫面都不說「越密梯度越大」。
2. **hero 與實驗設定不同**：hero 是 800 × 800、N_max = 1024，其他實驗是 400 × 400、N_max = 512；第 1 段旁白的訓練時間來自 hero，第 8 段的時間來自 A，不可混用。
3. **GPU 型號**：NGP Table 2、Fig. 2 的 caption 沒寫 GPU（facts.md 第 13 節第 13 條）；第 1、8 段只說「論文報告的時間」。NeRF 的 V100 有明寫 (NeRF p.9, p.18)。
4. **開拍前**：重查兩篇 arXiv 是否有新版本；若有，逐項比對本大綱與 facts.md 的頁碼與數字。
5. **已定案（主對話，2026-12-02）**：第 4 段 C3 與第 8 段 A 不另設門檻，只報數字、不下評語；SPEC 判定門檻第 4 條的 T 用 2^19（同第 3 條）；第 9 段實驗 D 的示意剖面用 C3 那條光線（最終模型），標記用正式 `med` 值（第 12 條）。
6. **旁白字數是大綱階段的估計**（每段「要講的事」後的【自算】行）：第三輪驗收員自己估的字數比這裡高（第 5 段約 225–235、第 8 段約 185–195）。講稿階段一律以**實際字數**為準：每段 ≤ 秒數 × 2.5、總長 ≤ 645 秒；超過就照各段寫明的刪減順序刪（第 5 段先刪第 5 點「論文自己的說法」的旁白改成畫面引文、再把第 6 點縮成只報 IoU；第 8 段第 1 點只報「相同訓練時間」的一對數字；第 7 段 E1 一律不唸，第 3 點不可超過定稿的 46 字，仍超過就把第 1 點的回顧併進第 2 點）。段內各畫面的起訖時間是估計，動畫以旁白實錄的時間軸為準。

> 2026-12-02 初稿；同日依主對話決定修訂三次（第一次：拆成 10 段、更正「a handful」、深度兩種定義、A 並排渲染、預告；第二次：依獨立驗收修 H1–H4、M1–M5、L1–L9，含密度梯度的心算、照片數量改寫、F／E3 改用 SPEC 門檻、D 加 `expn`／`acc_med` 分支；第三次：依第二輪驗收修新H1（梯度改成對 log σ、兩條路都受 w 限制）、新H2 與 M-a–M-d（分支條件改引 SPEC 判定門檻第 1–13 條、刪已解決的待辦、刪減到每段旁白塞得下、總長 640 秒）、L-a–L-j）。自製實驗數字全部待填；寫逐字稿時旁白數字一律從 `exp/summary.md` 取。
>
> 2026-12-02 第四次修訂（主對話依第三輪驗收 B1–B6、M1–M5、L1–L8 直接修改）：NGP 的 visibility／density 改讀成 w_k = T_k α_k 的兩個因子、不再顯示 σδ·T_{k+1} 分解式（它在 τ = 1 之後下降，會誤導成「越密梯度越大」）；實驗 D 各分支的方向用詞依正負號、(a′) 的說明改正；E2 的但書改以初始化（均勻的霧）為依據；SPEC 第 4 條「否則一句旁白」照辦並寫明升級時刪 E1 旁白；E2 結論補上 r_v < 0.5 且 r_s > 2 的分支，「成立」要 r_v 與 r_s 都 < 0.5（SPEC 實驗 E 同步）；第 4 段定義 half-blocked point。
>
> 2026-12-02 第五次修訂（主對話依第四輪驗收 R1、R2、M-a、M-c、L-a–L-e 修改）：第 7 段字數重估（E1 改成只上畫面不唸、第 3 點旁白定稿 46 字、但書句縮短）；「否則一句旁白」改成只報數字；(b) 分支刪掉沒有門檻的「slightly」並指明 X 的欄位；總結句不再暗示 hash 表與 1–2 天→幾秒之間的同條件因果。
