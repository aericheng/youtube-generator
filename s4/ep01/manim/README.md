# S4 EP01 Manim 框架（Instant-NGP）

全片 9 段，每段一個 Manim scene：`segN.py` 裡的 `class SegN(SegScene)`。
畫面對齊旁白：每句的開始時間來自時間軸檔，場景碼只寫「等到哪一句」，不寫死秒數。

## 檔案

| 檔案 | 用途 |
|------|------|
| `common.py` | 配色／字型／字級／線寬常數（延續 `manim/samples.py` 的 StyleA）、安全區、元件（格子、hash 表、出處標籤、「自算／自製實驗／示意」標籤）、`SegScene` |
| `timeline.py` | 讀時間軸、算每段起訖（不依賴 Manim，`render.py` 也用它） |
| `est_timings.py` | 由 `../script.json` 產生估計時間軸 `../audio/timings.est.json` |
| `render.py` | 渲染單段並複製到 `../out/seg<N>.mp4`，順便印 ffprobe 結果與 overrun 狀態 |
| `seg4.py` | 第 4 段（樣板） |

## 渲染

```bash
cd s4/ep01/manim               # 從 repo 根目錄
python est_timings.py          # 只有在 script.json 改過、且還沒有正式 timings.json 時需要
python render.py 4 --draft     # 854x480 @30fps -> ../out/seg4_draft.mp4（幾十秒）
python render.py 4             # 1920x1080 @30fps -> ../out/seg4.mp4
python render.py 4 --draft --timings 某個.json   # 用別的時間軸試（設 SEG_TIMINGS，不動正式檔）
```

`render.py` 實際執行的是
`manim render -r 1920,1080 --fps 30 --disable_caching --media_dir "C:/Users/user/Videos/manim" segN.py SegN`。
media_dir 必須是這個短路徑（Windows 長路徑限制）。直接手打 manim 指令也可以，但**不要開 cache**
（`common.py` 已強制 `config.disable_caching = True`，原因見下）。

## 時間軸

- 優先順序：`--timings`／環境變數 `SEG_TIMINGS` → `../audio/timings.json`（正式旁白）→ `../audio/timings.est.json`（估計）。
- 格式：`[{"id": "s4_03", "start": 178.2, "end": 181.95, "dur": 3.75, "zh": "..."}]`，秒數是**整軌絕對時間**。缺 `seg` 時從 id 推。
- 每段長度 = 下一段第一句 start − 本段第一句 start；第 1 段從 0 秒起（含第一句前的空白）；最後一段 = 最後一句 end + 2 秒。
  起訖都先在整軌上四捨五入到整格（30 fps），所以 9 段直接串接不會累積誤差。
- 正式旁白進來時只要放上 `../audio/timings.json` 重渲染，場景碼不用改。

## 寫新的一段

```python
from common import *          # 帶進 manim 全部名稱 + 常數 + 元件 + SegScene

class Seg5(SegScene):
    SEG = 5
    def construct(self):
        self.cue("s5_01")                     # 等到 s5_01 開口（段首就是它，等待 0 秒）
        a, b = self.fit("s5_01", 2, 1)        # 本句剩餘時間的 90% 依 2:1 分給兩個動畫
        self.play(Create(x), run_time=a)
        self.play(FadeIn(y), run_time=b)
        self.cue("s5_02", lead=0.2)           # 提早 0.2 秒進下一句的畫面
        ...
        self.finish()                         # 補滿到本段精確長度（一定要呼叫）
```

規則：

1. 每一句都要先 `self.cue("<id>")`，再放該句的動畫；句子順序照時間軸。
2. `run_time` 一律由 `self.fit(id, *權重)` 或 `self.span(id)`／`self.left(id)` 推出來，不要寫死秒數。
   - `span(id)`：該句 start 到下一句 start 的秒數（含句間空白）。
   - `left(id)`：從「現在」到下一句 start 還剩幾秒。
   - `dur(id)`：該句實際念的長度。
   - `fit(id, *w, fill=0.9)`：把 `left(id) × fill` 依權重切成多個 run_time。
3. 最後一定 `self.finish()`。
4. 要動數字：動 `ValueTracker`，數字用 updater 讀它（直接動帶 updater 的物件，動畫期間 updater 會停）。
5. `GrowArrow` 不能套 VGroup，要逐支套；圖層用 `set_z_index`。
6. `self.play(A, B, run_time=x)` 會把 A、B 的 run_time 全改成 x。要「先淡出再淡入」就拆成兩個 play，
   要「同時開始、長度不同」就包成 `AnimationGroup(A(run_time=0.3), B(run_time=1.0))` 再給總 run_time（比例保留）。
   不要用 `Succession` 包 FadeIn（後段物件可能在開頭先以完整不透明度閃現）。
7. 驗收時抽「每句開始後 1.5 秒」的畫面：該句的主要元素那時應已出現。前一句的東西要清場時，
   淡出放在該句第一個 play、時間給短（約 0.3–0.5 秒）。

## 版面規範（`common.py` 有常數）

- 背景 `BG = #0d0d0d`；層級色 `LEVEL_COLORS = [BLUE_C, TEAL_C, RED_C]`（粗／中／細）；強調 `HL = YELLOW`；內文 `TXT = GREY_A`。
- 中文：`zh("文字", size, color)`（Microsoft JhengHei）；中文旁要上下標用 `zh_markup("N<sub>min</sub> = 2<sup>14</sup>")`。
  **MathTex 裡不可放中文**（MiKTeX 沒中文字型）。
- 安全區：`SAFE_LEFT/RIGHT/TOP/BOTTOM`（四邊 5%，下方 12% 留給 YouTube 字幕）。畫面不放字幕。
- 出處：`source_tag("arXiv:2201.05989 Eq. 4, p.4")` 固定右下角（安全區內）；
  來源性質：`kind_tag("示意"|"自算"|"自製實驗", "補充說明")` 固定右上角。
- 數字一律由程式算出再顯示，不手打；算出的關鍵值在 render 時 `print` 到 stdout。

## overrun log（對時驗收）

`cue()` 被呼叫時若場景時間已經比該句開始時間晚超過 0.15 秒，會把
「段、句 id、晚了幾秒、當下場景時間」附加到 `C:/Users/user/Videos/manim/overrun_seg<N>.log`，渲染不中斷；
`finish()` 若本段已超長會記一行 `END`。每次渲染開始時會先刪掉舊 log。

```bash
cat C:/Users/user/Videos/manim/overrun_seg4.log 2>/dev/null || echo "no overrun log"
```

檔案不存在＝沒有任何一句遲到。`render.py` 最後一行也會印出狀態。

## 為什麼要關 cache

Manim 遇到 cache 命中的動畫時，時鐘是加「原始 run_time」而不是「實際寫出的格數」，
後面每一個 `cue()` 的等待格數都會跟著偏；`SegScene` 的對時是以整格計算的，所以必須無 cache 渲染。
