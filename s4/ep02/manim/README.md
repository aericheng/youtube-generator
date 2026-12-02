# S4 EP02 Manim 框架（NeRF：把 hash 表搬進 3D）

全片 10 段，每段一個 Manim scene：`segN.py` 裡的 `class SegN(SegScene)`。
畫面對齊旁白：每句的開始時間來自時間軸檔，場景碼只寫「等到哪一句」，不寫死秒數。
畫面上的文字一律英文（旁白英文、另附中文 CC 字幕檔；畫面不放字幕）。

內容依據（先讀）：`../outline.md`（每段的「畫面」節）、`../script.json`（定稿講稿；定稿前是 `../script.draft.json`）、
`../exp/SPEC.md` 與 `../exp/summary.md`（自製實驗的輸出檔與數字）、`../facts.md`（論文數字與頁碼）。

## 檔案

| 檔案 | 用途 |
|------|------|
| `common.py` | 配色／字型／字級／線寬常數、安全區、元件（`vertex_grid`、`hash_table`、`source_tag`、`kind_tag`、`image_mob`）、`SegScene`（`cue`／`fit`／`finish`／`check_safe`） |
| `timeline.py` | 讀時間軸、算每段起訖（不依賴 Manim，`render.py` 也用它） |
| `est_timings_en.py` | 由 `../script.json` 產生估計時間軸 `../audio/timings.est.json`（正式旁白出來前用） |
| `render.py` | 渲染單段並複製到 `../out/seg<N>.mp4`，印 ffprobe 結果與 overrun 狀態 |
| `qa_frames.py` | 抽格：`python qa_frames.py N [--video 檔] [--prefix p_] [--mid K] [--clean]` → `../qa/segN/<id>_a.png`（句子開始後 1.5 秒）、`_b.png`（下一句前 0.5 秒）。**各段都用這支，不要在共用 scratch 另寫同名腳本**（出過互相覆蓋、混格的事） |
| `segN.py` | 第 N 段 |

`common.py` 另有（2026-12-02 新增）：`need(rel, fallback=None)`（缺檔印 `MISSING-DATA`；有 fallback 時印 `FALLBACK` 並回傳替代檔，替代檔必須是我們自己實驗的另一個輸出）、`pending_box(w, h)`、`inline_tag(kind)`（可自由擺放的來源標籤）、`dim_veil(opacity)`（安全區大小的暗幕）、`self.swap_tag(old, new, run_time)`（先淡出再淡入）、`overlaps(where, [(name, mob), ...])`（文字框兩兩重疊檢查，印 `OVERLAP`）、`PILImage`、`KIND_COLORS`。
版面測試要用假資料時設環境變數 `EP02_EXP_DIR=<exp 以外的資料夾>`（log 會印 `TEST-OVERRIDE`；交付用的渲染不可設；假檔不可放進 `exp/`）。
已有的可重用場景元件：`seg3.py` 的 `flatland()`／`Flatland`／`ray_geometry()`／`train_cams_2d()`（2D 相機、光線、樣本；用法見該檔 docstring）。

`common.py`、`timeline.py`、`render.py` 是 10 段共用的：**不要各自修改**，需要新功能就回報主對話。
每段自己的輔助函式寫在自己的 `segN.py` 裡。

## 渲染

```bash
cd s4/ep02/manim               # 從 repo 根目錄
python render.py 4 --draft     # 854x480 @30fps -> ../out/seg4_draft.mp4
python render.py 4             # 1920x1080 @30fps -> ../out/seg4.mp4
python render.py 4 --draft --timings 某個.json   # 用別的時間軸試（設 SEG_TIMINGS，不動正式檔）
```

- `render.py` 實際執行 `manim render -r 1920,1080 --fps 30 --disable_caching --media_dir "C:/Users/user/Videos/manim/s4e02" segN.py SegN`。
  media_dir 用這個短路徑（Windows 長路徑限制；和第一集分開，因為兩集的 `seg*.py` 同名）。
- Manim 裝在 uv tool 環境裡：場景碼能 import 的套件以 `C:/Users/user/AppData/Roaming/uv/tools/manim/Scripts/python.exe` 為準
  （有 numpy、Pillow；**沒有 torch**）。要讀實驗結果就讀 CSV／JSON／PNG／npy，不要 import 實驗程式。
- 不要開 cache（`common.py` 已強制 `config.disable_caching = True`）：cache 命中時 Manim 的時鐘加的是原始 run_time 而不是實際格數，後面每個 `cue()` 都會偏。

## 時間軸

- 優先順序：`--timings`／環境變數 `SEG_TIMINGS` → `../audio/timings.json`（正式旁白）→ `../audio/timings.est.json`（估計）。
- 格式：`[{"id": "s4_03", "start": 178.2, "end": 181.95, "dur": 3.75, "en": "..."}]`，秒數是整軌絕對時間。
- 每段長度 = 下一段第一句 start − 本段第一句 start；第 1 段從 0 秒起；最後一段 = 最後一句 end + `SEG_TAIL`（`timeline.py`）。
  起訖都先在整軌上四捨五入到整格（30 fps），所以各段直接串接不會累積誤差。
- 正式旁白進來時只要放上 `../audio/timings.json` 重渲染，場景碼不用改——所以**場景碼裡不可以有任何寫死的秒數**。

## 寫一段

```python
from common import *          # manim 全部名稱 + 常數 + 元件 + SegScene

class Seg5(SegScene):
    SEG = 5
    def construct(self):
        self.cue("s5_01")                     # 等到 s5_01 開口
        a, b = self.fit("s5_01", 2, 1)        # 本句剩餘時間的 90% 依 2:1 分給兩個動畫
        self.play(Create(x), run_time=a)
        self.play(FadeIn(y), run_time=b)
        self.check_safe("s5_01")              # 版面檢查：有東西出安全區會印 SAFE-AREA
        self.cue("s5_02", lead=0.2)           # 提早 0.2 秒進下一句的畫面
        ...
        self.finish()                         # 補滿到本段精確長度（一定要呼叫）
```

規則：

1. 每一句都要先 `self.cue("<id>")`，再放該句的動畫；句子順序照時間軸。
2. `run_time` 一律由 `self.fit(id, *權重)`、`self.span(id)`、`self.left(id)`、`self.dur(id)` 推出來。
3. 最後一定 `self.finish()`。
4. 要動數字：動 `ValueTracker`，數字用 updater 讀它（直接對帶 updater 的物件做動畫，動畫期間 updater 會停）。
5. `GrowArrow` 不能套 VGroup，要逐支套；圖層用 `set_z_index`。
6. `self.play(A, B, run_time=x)` 會把 A、B 的 run_time 全改成 x。要「先淡出再淡入」就拆成兩個 play；
   要「同時開始、長度不同」就包成 `AnimationGroup(A(run_time=0.3), B(run_time=1.0))` 再給總 run_time。
   不要用 `Succession` 包 FadeIn（後段物件可能在開頭先以完整不透明度閃現）。
7. 每句開始後 1.5 秒，該句的主要元素應已出現。前一句的東西要清場時，淡出放在該句第一個 play、時間給短（約 0.3–0.5 秒）。
8. 一句旁白很長而畫面只有一個元素時，不要讓畫面靜止超過約 5 秒：加強調（變色、括線、游標移動），不要加沒有資訊的裝飾。
9. 強調數字時只變色或加底線，不要放大（第一集出過放大後壓到旁邊元素的問題）。

## 版面與標籤（`common.py` 有常數）

- 背景 `BG = #0d0d0d`；強調 `HL = YELLOW`；內文 `TXT = GREY_A`；次要 `DIM = GREY_B`。本集的固定配色：
  surface＝`ORANGE`、empty space＝`GREY_B`、inside＝`BLUE_D`；權重 w＝`YELLOW`；透射率 T＝`TEAL_C`；密度 σ／不透明度 α＝`BLUE_C`；
  hash 模型＝`YELLOW`、frequency 模型＝`BLUE_C`；ground truth＝`WHITE` 虛線；IoU＝`GREEN_B`；
  梯度示意：顏色路徑＝白色箭頭、密度路徑＝`BLUE_C` 箭頭。10 段要一致。
  固定配色管的是**圖上的量**；右上角／inline 的來源性質標籤（`kind_tag`、`inline_tag`，例如橘色的 Our experiment）與右下角出處不受這張表限制。
  「短暫強調」用白色加粗、底線或外框，不要借用表裡某個量的顏色（例如不要用黃色強調 T，黃色是 w）。
- 交付用的渲染，log 裡不可以有 `MISSING-DATA`、`FALLBACK`、`MISMATCH`、`TEST-OVERRIDE`、`SAFE-AREA`、`OVERLAP`（主對話最後會收每段的 render log 逐一 grep）；自己的交叉核對（CSV 對 judgement.json 等）不一致時印 `MISMATCH <說明>`。
- 文字：`en("text", size, color)`（＝`zh`，字型 Microsoft JhengHei，對拉丁字母沒問題）；要上下標用 `en_markup("N<sub>min</sub>")`；公式用 `MathTex`。
  字級：`FS_TITLE 40`／`FS_BODY 30`／`FS_LABEL 24`／`FS_SMALL 20`／`FS_TAG 20`；不要小於 20（手機上看不見）。
- 安全區：`SAFE_LEFT/RIGHT/TOP/BOTTOM`（四邊 5%，下方 12% 留給 YouTube 字幕）。每句排好後呼叫 `self.check_safe("<id>")`，有 `SAFE-AREA` 輸出就要修。
- 出處（固定右下角，安全區內）：`source_tag("NeRF arXiv:2003.08934 · Eq. 3, p.6")`；重畫論文圖表寫 `source_tag("Redrawn from arXiv:2201.05989 · Table 2, p.10")`。
  兩篇論文都會出現，出處一定要寫明是哪一篇（NeRF = arXiv:2003.08934，Instant-NGP = arXiv:2201.05989）。
- 來源性質（固定右上角）：`kind_tag("Our experiment" | "Computed" | "Illustration" | "Our reading" | "Paper", "optional detail")`。
  - 我們程式跑出來的圖與數字 → `Our experiment`（必要時加細節，例如 `"T = 2^19 · 3 seeds"`）。
  - 我們自己推導或換算的數字 → `Computed`；示意圖 → `Illustration`；我們對論文句子的解讀 → `Our reading`。
- 圖片：`image_mob("C/snap/view3_step1000_rgb.png", height=3.2)`（相對路徑從 `../exp/` 起算），只用我們自己實驗的輸出；
  不可放論文原圖、論文裡的照片或任何下載來的影像。圖片序列（turntable）用 `ImageMobject` 逐格替換或每幾格換一張，注意渲染時間。
- 數字一律由程式從 CSV／JSON 讀出再顯示，不手打；讀到的關鍵值在 render 時 `print` 到 stdout（驗收會對 `summary.md`）。
  顯示位數照 `../script.json` 該句的寫法，畫面和旁白的數字必須是同一個值。

## 用詞（畫面與旁白一致）

| 概念 | English（畫面） |
|------|----------------|
| 光線 | ray |
| 樣本點 | sample |
| 密度 | density σ |
| 這個樣本自己的不透明度 | opacity α |
| 還沒被擋掉的比例 | transmittance T（第一次出現附「chance the light gets this far unblocked」，與旁白 s4_01 同一說法；之後可簡寫 light not yet blocked） |
| 權重 | weight w |
| 期望深度 | expected depth |
| T = 0.5 的位置 | half-blocked point |
| 真實表面 | true surface (ground truth) |
| 訓練照片／新視角 | training photos / new view |
| 相機位姿 | camera pose |
| 格點／列 | vertex / slot（旁白自 s6_02 起稱 cube 的 8 個 corner，第 7 段畫面也用 corner：share of corners、corner look-ups） |
| 表面附近／空白空間／物體內 | surface / empty space / inside |
| 取樣間距 | sampling gap |
| 我們的 frequency 模型 | NeRF-style encoding, our code（不可寫成 NeRF） |

專有名詞照原文：NeRF、Instant-NGP、MLP、PSNR、dB、IoU、COLMAP、mip-NeRF、NSVF、V100、hash encoding、frequency encoding、PyTorch。

## overrun log（對時驗收）

`cue()` 被呼叫時若場景時間已比該句開始時間晚超過 0.15 秒，會把「段、句 id、晚了幾秒」附加到
`C:/Users/user/Videos/manim/s4e02/overrun_seg<N>.log`，渲染不中斷；`finish()` 若本段已超長會記一行 `END`。
每次渲染開始時會先刪掉舊 log——draft 與 1080p 共用同一個 log 檔，所以**先渲染 draft、最後才渲染 1080p**，留下來的 log 狀態才是 1080p 那一次的；交付前 mp4 的修改時間必須晚於 `segN.py` 的最後一次修改。檔案不存在＝沒有任何一句遲到。`render.py` 最後一行也會印出狀態。

## 每段的驗收（回報時要附）

- `python render.py N` 的輸出：frames、expected 差值（< 0.05 s）、overrun log absent、沒有 `SAFE-AREA`。
- 抽格：每句開始後約 1.5 秒與結束前約 0.5 秒各一格（從 `../out/segN.mp4` 用 ffmpeg 抽到 `../qa/segN/`，實際打開看）：
  無重疊、無出界、底部字幕區淨空、該句的主要元素已出現、標籤（出處／來源性質）齊全、數字與 `summary.md`／`facts.md` 一致。
