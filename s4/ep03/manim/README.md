# S4 EP03 Manim 框架（Mip-NeRF 360：無限遠的預算）

沿用自 ep02 的共用骨架（`common.py`／`timeline.py`／`render.py`／`qa_frames.py`／`est_timings_en.py` 由 ep02 複製後改寫，本目錄不 import ep02 的任何檔案）。
論文：Barron et al., "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields", arXiv:2111.12077（v3）。
全片 10 段，每段一個 Manim scene：`segN.py` 裡的 `class SegN(SegScene)`，`SEG = N`。畫面上的文字一律英文（旁白英文、另附中文 CC 字幕；畫面不放字幕）。
每段的開始時間來自時間軸檔，場景碼只寫「等到哪一句」，不寫死秒數。

內容依據（先讀）：`../outline.md`（每段的「畫面」節）、`../script.json`（定稿講稿；`visual` 欄是該句畫面指示、`src` 欄是數字來源；`say_en` 是 TTS 唸法）、
`../exp/SPEC.md`、`../exp/summary.md`、`../exp/judgement.json`（旁白分支由它的鍵決定）、`../facts.md`（論文數字與頁碼）。

## 與 ep02 的差異（寫 segN.py 前必讀）

- **句 id 是兩位數段號**：`s01_01`、`s08_13`（ep02 是 `s1_01`）。`timeline.py` 的 `int(id[1:].split("_")[0])` 對兩者都成立；`qa_frames.py --clean` 的 glob 已改成 `s{seg:02d}_*`。
- 環境變數 `EP03_EXP_DIR`（假資料版面測試，log 會印 `TEST-OVERRIDE`；交付用的渲染不可設）。
- media 目錄：`C:/Users/user/Videos/manim/s4e03`（含 overrun log），和 ep01／ep02 分開。
- `kind_tag` 另認 `"Redrawn from"`（淺藍，同 `Paper`）。六種標籤見下。
- ep02 專屬、本集大多用不到但仍留在 `common.py` 的 helper：`vertex_grid`、`hash_table`（hash 表示意）、`LEVEL_COLORS`／`ONE2ONE`／`HASHED` 常數。本集配色請依下節，不要沿用這些常數的語意。
- ep02 的 `seg3.py` 內有 `flatland()` 等可重用場景元件，**本目錄沒有**；需要就自己在 segN.py 寫，不從 ep02 import。

## 檔案

| 檔案 | 用途 |
|------|------|
| `common.py` | 配色／字型／字級／線寬常數、安全區、元件（`source_tag`、`kind_tag`、`inline_tag`、`image_mob`、`need`、`pending_box`、`dim_veil`、`overlaps`）、`SegScene`（`cue`／`fit`／`span`／`left`／`dur`／`finish`／`check_safe`／`swap_tag`） |
| `timeline.py` | 讀時間軸、算每段起訖（不依賴 Manim） |
| `est_timings_en.py` | 由 `../script.json` 產生估計時間軸 `../audio/timings.est.json` |
| `render.py` | 渲染單段並複製到 `../out/seg<N>.mp4`，印 ffprobe 結果與 overrun 狀態 |
| `qa_frames.py` | 抽格到 `../qa/segN/`（各段共用這支，不要另寫同名腳本） |
| `seg0_smoke.py` | 冒煙測試場景（不是正式段；借 SEG=1 載入時間軸），驗證骨架可渲染 |
| `seg0_selfcheck.py` | 版面自檢 helper 的自測場景（故意各犯一次 gap／dwell／xfade 違規，log 應恰好各出現一行禁字；見文末「版面自檢 helper」） |
| `segN.py` | 第 N 段（待寫） |

`common.py`、`timeline.py`、`render.py`、`qa_frames.py` 是 10 段共用的：**不要各自修改**，需要新功能回報主對話。每段自己的輔助函式寫在自己的 `segN.py`。

## 重跑指令（從 repo 根目錄 `cd s4/ep03/manim`；python 用 uv 的 manim 環境）

```bash
PY=C:/Users/user/AppData/Roaming/uv/tools/manim/Scripts/python.exe
$PY est_timings_en.py                       # 估時間軸 -> ../audio/timings.est.json
$PY render.py 4 --draft                     # 854x480 @30fps -> ../out/seg4_draft.mp4
$PY render.py 4 --draft --timings 某.json    # 用別的時間軸試（設 SEG_TIMINGS，不動正式檔）
$PY qa_frames.py 4 --clean                  # 抽格 -> ../qa/seg4/<id>_a.png（句開始後 1.5 s）、_b.png（下一句前 0.5 s）
$PY render.py 4                             # 最終 1920x1080 @30fps -> ../out/seg4.mp4（最後才跑，見 overrun log 節）
# 冒煙測試（最低畫質，輸出到 media/）：
$PY -m manim render -ql --fps 30 --disable_caching --media_dir media seg0_smoke.py Seg0
```

- `render.py` 實際用 PATH 上的 `manim`（uv tool 的 Scripts 要在 PATH，或把上面 `$PY -m manim` 的方式照用）；渲染一次只跑一個程序，且**不用 GPU**（Manim Cairo 為 CPU）。
- 場景碼能 import 的套件以上述 python 為準（有 numpy、Pillow；沒有 torch）。要讀實驗結果就讀 CSV／JSON／PNG，不要 import 實驗程式。
- 不開 cache（`common.py` 強制 `config.disable_caching = True`）。

## 時間軸

- 優先順序：`--timings`／環境變數 `SEG_TIMINGS` → `../audio/timings.json`（正式旁白）→ `../audio/timings.est.json`（估計）。
- 格式：`[{"id": "s04_03", "seg": 4, "start": 178.2, "end": 181.95, "dur": 3.75, "en": "..."}]`，秒數是整軌絕對時間。
- 每段長度 = 下一段第一句 start − 本段第一句 start；第 1 段從 0 起；最後一段 = 最後一句 end + `SEG_TAIL`（12 s，出處卡停留）。起訖先在整軌上四捨五入到整格（30 fps）。
- 正式旁白進來時放上 `../audio/timings.json` 重渲染，場景碼不用改，所以**場景碼裡不可有寫死的秒數**。
- **估計參數**（`est_timings_en.py`）：每句時長 = max(1.2 s, 字元數 / 15 cps)，句間隙 0.35 s；文字取 `say_en`，沒有就取 `en`。
  **ep02 實錄約為估計的 1.024 倍**（各句時長加總：估計 590.53 s、實錄 604.47 s，比值 1.0236；整軌結尾 612.23 → 626.17 s，比值 1.0228）。
  本集估計總長約 637.4 s（句 end），照 1.024 倍預期實錄約 653 s（1.024 偏保守：用 ep02 定稿文字同法重算的倍率是 1.014）；段內各句相對位置可能有 ±10% 以上的偏移，所以動畫要靠 `cue`／`fit`，不要假設秒數。

## 段落清單（估計時間軸，2026-12-11 產生；以 `timings.est.json` 為準）

「段長」＝依 `timeline.py` 規則的該段影片長度（最後一段含 12 s 尾巴）。

| 段 | 句數 | 句 id | 估計起–訖（s） | 段長（s） | 主要資料來源（`../exp/` 起算；其他見 script.json 的 `src`／`visual`） |
|----|------|-------|----------------|-----------|------|
| 1 | 7 | s01_01–s01_07 | 0.0–46.4 | 46.8 | `hero/turntable/rgb_*.png`、`hero/turntable_out/rgb_*.png`（hero 的 `depth_*.png` 也在同夾） |
| 2 | 8 | s02_01–s02_08 | 46.8–93.2 | 46.7 | 無實驗資料（論文結構、三個預算問題；數字取自 facts.md） |
| 3 | 6 | s03_01–s03_06 | 93.5–138.7 | 45.6 | 無實驗資料（cone／IPE 示意；facts §2） |
| 4 | 9 | s04_01–s04_09 | 139.1–194.5 | 55.8 | `D/contract_checks.json`、`D/contract_grid.csv`、`D/contract_profile.csv`、`D/kalman.csv`（+`kalman_summary.json`）、`summary.md` |
| 5 | 8 | s05_01–s05_08 | 194.8–258.6 | 64.1 | `A/capacity.csv`、`A/final.csv`、`A/recon/*_view{id}.png`、`D/s_space.csv`（+`s_space_summary.json`）、`summary.md`、`judgement.json` |
| 6 | 8 | s06_01–s06_08 | 258.9–328.5 | 69.9 | `B_amend/hist_ray.csv`、`D/prop_toy.json` |
| 7 | 11 | s07_01–s07_11 | 328.8–414.4 | 85.9 | `B_amend/curves.csv`、`B_amend/final.csv`、`B/curves.csv`、`B/final.csv`、`B/meta.json`、`summary.md`、`judgement.json` |
| 8 | 13 | s08_01–s08_13 | 414.8–514.4 | 100.0 | `C_amend/final.csv`、`C_amend/ray_profiles.csv`（+`rays.json`、`views_10.json`、`recon/`）、`D/eq15_check.csv`、`D/eq15_summary.json`、`summary.md`、`judgement.json` |
| 9 | 8 | s09_01–s09_08 | 514.8–572.1 | 57.7 | 論文數字（Table 1／Table 2，facts.md；重畫並標 Redrawn from）；無實驗資料 |
| 10 | 8 | s10_01–s10_08 | 572.5–637.4 | 76.9（含 12 s 尾巴） | `C_amend/final.csv`、`hero/meta.json`、`summary.md`、`judgement.json`；片尾出處卡 |

合計 86 句，估計整軌（含 12 s 尾巴）約 649.4 s。（2026-12-11 長度刪修後重產；刪修前是 94 句、680.5 s。）
注意：`B_amend`／`C_amend` 是補跑版，script.json 引用哪個以該句 `src` 為準；`*.orig.json`／`summary.orig.md` 是補跑前的版本，**不要引用**。

## 版面與標籤（`common.py` 有常數）

- 背景 `BG = #0d0d0d`；內文 `TXT = GREY_A`；次要 `DIM = GREY_B`；**強調只用白色**（加粗、底線、外框），不借用圖上量的顏色。`HL = YELLOW` 是 ep02 的 w 色，本集不拿來當一般強調。
- 本集每個量的固定配色在寫第一段時定，寫進 `common.py` 前先回報主對話（10 段要一致）；沿用 ep02 的既定色：權重 w＝`YELLOW`、透射率 T＝`TEAL_C`、密度 σ／不透明度 α＝`BLUE_C`、ground truth＝`WHITE` 虛線。
- 來源性質標籤（固定右上角 `kind_tag`；一個畫面混兩種來源時用 `inline_tag` 貼在被標的元素旁），六種：
  `Paper`（論文原文，只畫文字／數字／重排版）、`Redrawn from`（重畫論文的圖表，`kind_tag("Redrawn from", "Table 1, p.7")`）、`Our experiment`（我們程式跑出來的）、
  `Computed`（我們依論文公式／數字算的）、`Our reading`（我們對論文句子的推斷）、`Illustration`（示意）。
  **每個獨立畫面元素恰好一種標籤**；片尾出處卡是唯一不帶標籤的元素；純文字小註記要寫明不是標籤（見 outline 來源與使用規則）。
- 出處（固定右下角，安全區內）：`source_tag("Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · Table 1, p.7")`；ep02／ep01 的內容要引用時寫 NeRF（Mildenhall et al.）arXiv:2003.08934、Instant-NGP（Müller et al.）arXiv:2201.05989，並寫明是哪一篇。
- 文字：`en("text", size, color)`；上下標 `en_markup("N<sub>min</sub>")`；公式用 `MathTex`（可放 `\text{}` 英文）。字級 `FS_TITLE 40`／`FS_BODY 30`／`FS_LABEL 24`／`FS_SMALL 20`／`FS_TAG 20`，不小於 20。
- 圖片：`image_mob("A/recon/a_view1.png", height=3.2)`（相對路徑從 `../exp/` 起算），只用我們自己實驗的輸出；不放論文原圖或任何下載來的影像。
- 數字一律由程式從 CSV／JSON 讀出再顯示，不手打；關鍵值在 render 時 `print` 到 stdout；顯示位數與正負號措辭照 `../script.json` 該句與 SPEC §8。

## 可讀性規則（RUNBOOK 第 0 節）

- 畫面文字 ≤ 約 3 字／秒，或可見 ≥ 約 4 秒；英文通常比中文寬，必過 `self.check_safe(id)`。
- 底部 12% 為字幕區、四邊 5% 為安全區，皆淨空。
- 任何靜止畫面不超過 5 秒：長句只有一個元素時加強調（白色加粗、括線、游標移動），不加沒資訊的裝飾。
- 每句開始後 1.5 秒，該句的主要元素應已出現；清場的淡出放該句第一個 play（約 0.3–0.5 秒）。
- 強調數字只變色或加底線，不放大。

## 寫一段（API 同 ep02）

```python
from common import *

class Seg5(SegScene):
    SEG = 5
    def construct(self):
        self.cue("s05_01")                    # 等到 s05_01 開口
        a, b = self.fit("s05_01", 2, 1)       # 本句剩餘時間的 90% 依 2:1 分給兩個動畫
        self.play(Create(x), run_time=a)
        self.play(FadeIn(y), run_time=b)
        self.check_safe("s05_01")
        self.cue("s05_02", lead=0.2)
        ...
        self.finish()                         # 補滿到本段精確長度（一定要呼叫）
```

`run_time` 一律由 `fit`／`span`／`left`／`dur` 推出；`GrowArrow` 不能套 VGroup；`self.play(A, B, run_time=x)` 會把兩者 run_time 都改成 x（要不同長度用 `AnimationGroup`）；不要用 `Succession` 包 FadeIn；動數字用 `ValueTracker` + updater。

## 渲染 log 檢查（交付用）

每段交付用渲染的 log 不得出現 `MISSING-DATA`、`FALLBACK`、`MISMATCH`、`TEST-OVERRIDE`、`SAFE-AREA`、`OVERLAP`、`Traceback`（主對話最後逐段 grep）：

```bash
$PY render.py 4 > ../out/seg4.render.log 2>&1
grep -nE "MISSING-DATA|FALLBACK|MISMATCH|TEST-OVERRIDE|SAFE-AREA|OVERLAP|Traceback" ../out/seg4.render.log   # 必須無輸出
```

自己的交叉核對（CSV 對 judgement.json 等）不一致時印 `MISMATCH <說明>`。

## overrun log（對時驗收）

`cue()` 被呼叫時場景時間比該句開始晚超過 0.15 秒，會把「段、句 id、晚了幾秒」寫進 `C:/Users/user/Videos/manim/s4e03/overrun_seg<N>.log`（渲染不中斷）；`finish()` 若已超長記一行 `END`。
每次渲染開始先刪舊 log；draft 與 1080p 共用同一個 log，所以**先 draft、最後才 1080p**；交付前 mp4 的修改時間必須晚於 `segN.py` 最後修改。檔案不存在＝沒有任何一句遲到。

## 每段的驗收（回報時附）

- `render.py N` 輸出：frames、expected 差值（< 0.05 s）、overrun log absent、無 `SAFE-AREA`，以及上節 grep 無輸出。
- 抽格：每句約 1.5 秒與結束前約 0.5 秒各一格，實際打開看：無重疊、無出界、底部淨空、主要元素已出現、標籤齊全、數字與 `summary.md`／`facts.md` 一致。

## 本集配色（2026-12-11 定案；第 2、5 段範例驗收後）

- 語意色（整集不挪作他用）：Space 預算 = `SPACE_C`（GREEN_C）、Samples 預算 = `SAMPLE_C`（RED_C；**任何一段畫光線上的取樣點都用紅色系**，對照組用 GREY_B）、Weight 預算 = `WEIGHT_C`（YELLOW，與 w 同色是刻意的）；沿用 w = YELLOW、T = TEAL_C、σ／α = BLUE_C、ground truth = 白虛線；強調只用白。
- 實驗變體用非語意色並一律印字母：`VAR_A`（(a) small box，GREY_B）、`VAR_B`（(b) huge box，#959595）、`VAR_C`（(c) contraction + disparity spacing，#ff8fc7）。**(c) 不可用綠色**（會暗示結果單獨來自 contraction，違反 SPEC 補充固定規則 4）。B、C 實驗的變體（(i)(ii)(iii)(iii′)、λ）由第 7、8 段作者提案，同樣避開上面的語意色與標籤 pill 的顏色，回報主對話後再寫進 common.py。
- 來源標籤 pill 的顏色只用在外框字，不當資料填色。
- 「錯誤／低估」不要用紅色（紅色是取樣點）；用白色外框或斜線填充表示。
- 版面教訓：`overlaps()` 只比邊界框且只檢查你傳進去的物件——線條穿過文字、標籤貼著別人的 pill 要靠抽幀放大看；元素與卡框、pill 與相鄰文字至少留 0.12 單位；不好的結果的字級、白色強調與完整停留時間不得低於好結果；段尾新增的字卡要保證完整顯示 ≥ 4 s（或 ≤ 3 字/秒），放不下就縮字或提早進場。

## 版面自檢 helper（S5 第 2 輪起必用）

連三輪逐幀驗收都卡在同三類問題：元素間隙太小、文字完整顯示秒數不夠、同一個 play 裡一邊淡出一邊淡入造成疊圖。`inside()`／`overlaps()` 抓不到，所以都做成 `common.py` 的共用 helper，**渲染時自己把違規印進 log**。違規行一律以禁字開頭（`OVERLAP gap:`／`MISMATCH dwell:`／`OVERLAP xfade:`），所以上節的 grep 就會抓到；合格與豁免只印 `[layout] ...` 資訊行（不含禁字）。這些 helper 不屬於「各段不要自己改」的範圍，用法：`from common import *` 就有。

**規則與數值**

| 類 | 規則 | 數值 |
|----|------|------|
| 間隙 | 任兩個相鄰元素的「字形／線條輪廓」最短距離 ≥ `MIN_GAP`（量輪廓，不是邊界框：線貼文字量到字形，pill 貼框線量到線） | `MIN_GAP = 0.12`（manim 單位） |
| 停留 | 文字從淡入結束到開始淡出／被變形／場景結束，秒數 ≥ `min(4.0, max(2.5, 字數/3))`；段尾字卡、對照卡（`card=True`）一律 ≥ 4.0 s | 下限 2.5 s、上限 4.0 s、卡 4.0 s |
| 交叉淡化 | 同一個 play 裡「淡出的」與「淡入／移動到的」物件，邊界框彼此至少隔 `MIN_GAP`，否則改成先出後進（`swap`） | pad = `MIN_GAP` |

**每段的做法（必做）**

1. 每個新出現的文字都要 `dwell_on`（淡入的 play 結束後呼叫；用 `fade_in_text` 一行搞定）；它離場前 `dwell_off`（淡出的 play 開始前；`fade_out_text`／`swap` 會自動做）。
2. 相鄰元素（標籤與點、pill 與文字、文字與軸線）用 `chk` 量；pill 與框線的關係用 `pill_on_frame`（壓線）或 `pill_inside`（框內）。
3. 同一個 play 有進有出：先 `chk_xfade`；有 `OVERLAP xfade:` 就改用 `swap`。
4. **每段 construct 結尾（`self.finish()` 之後）必呼叫 `dwell_report(self)`**。

**簽名與最小用法**

| helper | 用途 |
|--------|------|
| `gap(a, b)` | 兩個 mobject 輪廓的最短距離（文字用字形框、其他用曲線取樣點，約每 0.04 單位一點）。原 seg3.py 的 `gap`，輪廓取樣改密：長框線不會再讓過近的 pill 漏網 |
| `chk(where, named, m=MIN_GAP, allow=False, scene=None)` | `named=[("名稱", mob), ...]` 兩兩量間隙，過近印 `OVERLAP gap: where: a x b = d < m @ t=秒s`（`scene=` 只用來取 `t=` 的時間，省略則用目前場景）。豁免：`allow="理由"`（或 `True`），印資訊行 `[layout] gap waived`；要用較小門檻就 `m=0.06, allow="理由"`。回傳過近的清單 |
| `dwell_on(scene, mob, label=None, words=None, card=False)` | 淡入後記下時間；字數預設由 Text／MarkupText（用 `original_text`）／MathTex 的字串以空白切詞，`words=` 可覆寫 |
| `dwell_off(scene, mob)` | 淡出／變形／移除前呼叫 |
| `dwell_report(scene, end=None)` | 結尾呼叫：每個項目一行，不足印 `MISMATCH dwell: 文字 shown X s, required Y s`；未 off 的算到 `end`（預設＝現在＝影片結束）。所以要放在 `finish()` 之後 |
| `fade_in_text(scene, mob, run_time=0.5, label=None, words=None, card=False)`／`fade_out_text(scene, mob, run_time=0.4)` | `FadeIn`＋`dwell_on`／`dwell_off`＋`FadeOut` 的包裝 |
| `chk_xfade(outs, ins, label="", pad=MIN_GAP, scene=None)` | （`pad=` 邊界框最小間隔、預設 MIN_GAP；`scene=` 只用來取時間）`outs`＝同一 play 淡出的、`ins`＝同一 play 淡入或移動到的（**要傳目標位置**，例如 `m.copy().move_to(p)`）；邊界框相距 < `MIN_GAP` 印 `OVERLAP xfade:` |
| `swap(scene, outs, ins, t_out=0.4, t_in=0.4, label="", card=False)` | 兩個連續的 play：先 `FadeOut(outs)` 再 `FadeIn(ins)`，自動接 dwell。何時用：新內容放在舊內容原位或附近。右上 `kind_tag`／右下 `source_tag` 單一標籤的替換用既有的 `self.swap_tag(old, new, run_time)` |
| `pill(kind, extra="")` | 有不透明底板的來源 pill（原 seg2／seg3 的 `pill`，兩邊行為相同，原樣搬入） |
| `pill_on_frame(pill, frame, side=UP, align=LEFT, inset=0.25)` | pill 中心壓在框線上（`side`＝哪一條邊；`align`＝靠哪一端，水平邊用 LEFT／RIGHT、垂直邊用 UP／DOWN、ORIGIN 置中；`inset`＝離角落的距離）；底板蓋住框線，看起來框線穿過 pill |
| `pill_inside(pill, frame, side=UP, align=LEFT, inset=0.25, margin=MIN_GAP+0.02)` | pill 放框內，貼著 `side` 那條邊，離框線 `margin`；`inset` 實際取 `max(inset, margin)`（下限 0.14，避免 pill 貼到框角） |
| `put_left(g, x_left, y)`／`put_right(g, x_right, y)`／`camera_icon(w, color)` | 從 seg3.py 搬入，行為不變（各段自己的同名副本仍會蓋過它，不衝突） |

```python
fr = Rectangle(width=9, height=4.4, stroke_color=GREY_B)
tag = pill_on_frame(pill("Our experiment"), fr, UP, LEFT, inset=0.4)   # 框線穿過 pill
self.play(FadeIn(fr), FadeIn(tag), run_time=0.5)
t = en("Six words that stay a while", FS_BODY, WHITE)
fade_in_text(self, t)                                  # FadeIn + dwell_on
chk("dot vs label", [("dot", dot), ("label", lab)])    # >= 0.12，否則 OVERLAP gap:
...
swap(self, [t], [t2])                                  # 先出後進，自動 dwell_off／dwell_on
...
self.finish()
dwell_report(self)                                     # 結尾必呼叫
```

場景時間用 `scene.renderer.time`（和 `SegScene.cue()` 同一個時鐘；`scene.time` 等值）。自測：`seg0_selfcheck.py`（≤ 14 s）。

```bash
$PY -m manim render -r 854,480 --fps 30 --disable_caching --media_dir C:/Users/user/Videos/manim/s4e03 seg0_selfcheck.py Seg0 > selfcheck.log 2>&1
grep -c "^OVERLAP gap:" selfcheck.log; grep -c "^MISMATCH dwell:" selfcheck.log; grep -c "^OVERLAP xfade:" selfcheck.log   # 各 1
```

## 逐幀驗收累積的教訓（2026-12-11，寫新段前必讀）

已通過逐幀驗收、可當範例的段：`seg3.py`（第 3 輪通過）。其他段是否通過看 `../TASK-STATE.md`。

1. gap／chk 量的是線條中心，不含線寬。粗描邊（強調用的白色 4 px 描邊等）要自己加半個線寬：給 chk 較大的門檻（例 m=MIN_GAP+0.03）。
2. 強調不要用 SurroundingRectangle 套在密排元素上（seg3 的長條外框離鄰條只剩 2 px）；直接把元素本身描白，結束時還原。
3. chk 清單要包含「強調框／描邊」對「相鄰同類元素」，以及文字對軸線、柱、點、半透明帶；只檢查文字對文字不夠。
4. 同一個 play 內不要一邊淡出一邊讓別的東西移入同一區：先淡出、再移動／淡入（swap，或先 chk_xfade）。換來源標籤也一樣。
5. 旁白唸到某個數字時，該數字必須已在畫面上（不落後 > 1 s）。先放旁白正在講的東西，再放補充圖（seg5 的 +5.84 曾被重建圖擠到晚 4 s）。
6. 多個元件不要在 0.5 s 內一次全進場：圖形先到、註記晚約 0.4 s；數值標籤不可比它標的柱／點先到位。
7. 一句約 5 秒的旁白，畫面新增文字以約 15 字為上限；規格若要求更多，回報主對話改規格，不要硬塞。
8. 資料曲線不用白色（白色只當強調）；灰階最暗不低於約 #6e6e6e（手機上 #5c5c5c 的小字對比只有 2.9:1）。
9. 示意圖（高度、位置是示意值）一律標 Illustration，可附「after Eq. N, p.X」；Redrawn from 只給重畫論文的圖表。
10. 中文字串的 dwell 字數要傳 words=（空白切詞只會算 1）；標在曲線上的點對曲線要 allow="理由"；文字完全落在實心色塊裡 gap 抓不到，要自己看幀。
11. 交付前用 `render.py N --draft` 重跑一次並把輸出導到 `../out/segN.render.log`，讓 out/ 的 mp4 與 log 都晚於 segN.py。
12. 餘裕小於 0.5 s 的 dwell（引文、曲線停留）在正式旁白 timings 進來後一定要重看 dwell_report。
13. （已於 S7 前置小修修好）common 的 gap() 原本會跳過「本身有 submobjects」的物件：對 Arrow 只量到箭頭尖、量不到箭身（seg1 驗收發現，log 會出現假的 gap ok）。現在有 points 的物件不論有無子物件都會量；箭身不必再另用 Line 去 chk。
14. 把門檻降到 m < MIN_GAP 等同豁免（log 不會印 waived）：只可用在「本來就相接」的組合（字與自己的底線等），並在回報的豁免清單裡一併列出。
15. 白色圈選框框住表格的一格同樣違反教訓 2（seg4：框離字 3 px）；表格強調用白字加粗或底線。
16. 論文引文要對論文頁面逐字核對（seg4 曾漏掉 classic 一字，規格本身就漏）；用省略號接兩段引文要確認不改變原意。
已通過逐幀驗收的段（2026-12-11 22:20）：seg1、seg2、seg3、seg5。
17. 白色的用法（2026-12-11 主對話裁定，沿用 ep01／ep02 慣例）：**公式本體（MathTex 的等式、Eq. N）維持預設白**；其餘非強調元素——圖的標題、軸標、刻度字、標記點、r=1 這類小標籤、表頭——一律用 TXT／DIM，包括用 MathTex 寫的小標籤（要明確給 color=TXT）。這樣白色的強調字（白粗體、白底線、白色線段）才有對比。
18. 引線（leader）不要穿過別的圓／框：很短的引線被圓切過會像刻度「+」。標籤到它所標物件的距離要小於到其他物件的距離；必要時把標籤移到空白處、引線圈外部分 ≥ 0.5 單位。
已通過逐幀驗收的段（2026-12-11 22:45 更新）：seg1、seg2、seg3、seg4、seg5。資料段範例看 seg5；公式＋數值檢查表看 seg4。
已通過逐幀驗收的段（2026-12-11 23:10 更新）：seg1–seg6。
19. 壞結果與好結果的「完整停留秒數」與字級要對等（seg7 第 1 輪：−9.35 停 7.0 s、not measurable 停 3.1 s，而 +3.94 停 8.6 s → 退件）。寫完從 dwell_report 把好壞數字的秒數並排比一次。
20. 同一個量若有兩種口徑（例：曲線用 12 張測試視角、最終數字用 24 張），同一畫面出現時表頭／軸標各自寫明口徑；不要把一種口徑的值畫在另一種口徑的座標上。
21. 沒有對應旁白的「掛卡」要先算時間：句長（timings.est）不夠就回報主對話改規格，不要硬塞（s07_11、s09_06 的教訓）。
22. 教訓 19 的「對等」適用範圍（主對話裁定 2026-12-11）：適用於**結果數字與判定**（好壞數字、verdict 用同一個 callout 樣式、壞的停留不短於好的）；說明性的揭露文字（not re-run、post hoc、our fix 等）不必放大到 callout 字級，但必須在它所限定的數字顯示期間都留在畫面上，且每個實驗畫面的來源標籤要帶對應字樣（post hoc／after the fix／original run）。
23. 預先註冊的判定要寫成字（seg8 第 1 輪：畫面只有「−9%」與「bar: −10%」，沒有 no effect，被判弱化）。判定行用與結果數字同一個 callout 樣式、緊接數字出現、停留不短於數字；判定用語由 judgement.json 判斷後才印。「loss 降了 N%」這類中間量不可比判定更醒目。
24. 字量用 dwell_report 的 words 加總自己數一次（不要目測）；一句超過「句長/5×15」就刪字或把無旁白的圖表拿掉。
25. 觀眾主要用手機看：畫面文字不可小於 FS_SMALL。放不下就換行或刪字，不要縮字級（seg7 曾把一張卡縮到 16）。SAFE_RIGHT 實際約 6.40，排版前先讀 common 的常數。
