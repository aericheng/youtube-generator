# 英文版轉換規範（2026-11-26）

使用者決定：整支片的**畫面文字與旁白都改成英文**，另附中文 CC 字幕檔。中文版完整備份在 `../zh_version/`（不要動）。

每個 `segN.py` 要做的事：把畫面上所有中文字改成英文，版面重新排好，其餘（動畫結構、`cue`／`fit` 的句 id、數字來源、出處標註、實驗圖）不變。

## 規則

1. **畫面上不可再出現任何中文字**（含標點「，。：；（）＝」等全形符號，改成半形）。程式註解裡的中文可留。
2. 翻譯以 `../script.json` 該句的 `en`（英文旁白）為準：畫面用詞要和旁白講的詞一致，對照下面的詞彙表。畫面文字是標籤，不是字幕——**短、名詞片語優先**，不要把整句旁白抄上去。
3. 數字、公式、出處（`source_tag("arXiv:2201.05989 …")`）、頁碼一律不改值。由程式算出來的數字維持由程式算。
4. 文字函式沿用 `zh(...)`／`zh_markup(...)`（名稱不改，字型常數 `ZH` 不改；它對拉丁字母沒問題）。MathTex 現在可以放英文（`\text{...}`），但既有用 `zh()` 的地方不必改成 MathTex。
5. 來源性質標籤改用英文鍵：`kind_tag("Illustration" | "Computed" | "Our experiment", "optional detail")`（`common.py` 已支援）。段內自訂的「論文」小標改 `"Paper"`。
6. 英文通常比中文寬：改完每句都要過 `self.check_safe(...)`（有 `SAFE-AREA` 警告就要修），並實際抽格看有沒有重疊、出界、擠在一起。寬度不夠時依序：縮短措辭 → 分兩行 → 縮字級（不低於原本同類文字的 80%）。不要靠把東西移出安全區解決。
7. 底部 12%（字幕區）與四邊 5% 安全區照舊淨空。
8. 檔案是 **CRLF** 行尾：用 Edit tool 改，不要用 Python 讀 bytes 做多行字串取代（會對不上）。只改自己那一個 `segN.py`；`common.py`／`timeline.py`／`render.py` 不要改，需要改就回報。
9. 時間軸已換成英文旁白的 `../audio/timings.json`（句 id 不變、長度不同）。若某句英文變短導致動畫擠、或變長導致畫面空等太久，調該句 `fit()` 的權重或把元素出現時機前後挪；不寫死秒數。
10. 渲染：`python render.py N --draft` 看草稿，定稿 `python render.py N`。最後 `overrun` log 必須不存在、長度與 expected 相差 < 0.05 s。

## 詞彙表（畫面與旁白一致）

| 中文 | English |
|------|---------|
| 格子／網格 | grid |
| 格點 | vertex（複數 vertices） |
| 格（表裡的一格） | slot |
| 表／hash 表 | table / hash table |
| 表的大小 T | table size T |
| 層／粗層／細層 | level / coarse level / fine level |
| 最細那一層 | finest level |
| 特徵向量 | feature vector |
| 雙線性內插 | bilinear interpolation |
| 碰撞 | collision（動詞 collide） |
| 一對一 | one-to-one（畫面可寫 1 : 1） |
| 質數 | prime |
| 取餘數 | mod T |
| 串接 | concatenate |
| 座標 | coordinate(s) |
| 顏色 | color |
| 測試圖 | test image |
| 小字 | small text |
| 重建結果 | reconstruction |
| 訓練／步 | training / steps |
| 每步耗時 | ms per step |
| 梯度 | gradient |
| 表面／空的地方 | surface / empty space |
| 損失權重 | loss weight |
| 左半／右半 | left half / right half |
| 參數量 | parameters |
| 超參數 | hyperparameters |
| 顆粒狀雜點 | grainy speckles |
| 快取 | cache |
| 限制 | limitations |
| 示意 | Illustration |
| 自算 | Computed |
| 自製實驗 | Our experiment |
| 論文 | Paper |
| 重畫自 … | Redrawn from … |
| 數字取自論文 | numbers from the paper |
| 我們的解讀 | Our reading |
| 作者歸因 | The authors attribute this to … |
| 下一集 | Next episode |

專有名詞照原文：Instant-NGP、NeRF、MLP、PSNR、dB、frequency encoding、hash encoding、XOR、ACORN、mip-NeRF、NSVF、GPU、RTX 3090、L2 cache。

## 驗收（每段回報）

- 抽格：每句開始後約 1.5 秒與結束前約 0.5 秒各一格（從 `../out/segN.mp4` 用 ffmpeg 抽，Read 實看），畫面無中文、無重疊、無出界、底部淨空；該句的主要元素已出現。
- `render.py N` 的輸出：frames、expected 差值、overrun log absent、無 `SAFE-AREA`。
- 回報格式：改了哪些字串的對照不用全貼，只列「有疑慮的翻譯」「為了排版而縮短的詞」「調過時機的句 id」與上述驗收結果。
