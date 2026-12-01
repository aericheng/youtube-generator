# 英文術語念法對照（VoxCPM2 預設聲音，Breeze-ASR-25 回查）

測法：載體句「接下來我們來看 X 這個東西，它很重要。」，每種寫法 seed 1000/1001/1002 各生一次（原始結果：`term_results.json`），ASR 轉出的字含該術語才算「聽對」。
ASR 自己也會聽錯，所以只有「同一寫法 3 次都錯」才判 TTS 問題；結論欄標「需人耳確認」的，最後要由人聽。

| 術語 | 結論 | 建議寫法（`say` 欄） | 證據（3 次中聽對幾次） |
|------|------|----------------------|------------------------|
| Instant-NGP | 念對 | 直接寫 `Instant-NGP` | `Instant-NGP` 3/3；`Instant N G P` 3/3 |
| NeRF | 需替代寫法＋需人耳確認 | `N e R F`（字母拆開） | `NeRF` 0/3（erf／nrf，整合測試中也念成 nirf／initial f）；`Nerf` 0/3（nerve）；`N e R F` 2/3（另一次 ASR 轉成 n, 1, 2, f）；`奈 R F` 念成 9RF／night rf，不能用 |
| MLP | 念對 | 直接寫 `MLP` | `MLP` 3/3；`M L P` 3/3 |
| hash | 念對 | 直接寫 `hash`／`hash function` | `hash` 3/3；`hash function` 3/3；`哈希` 被轉成 hashi（不要用） |
| SIGGRAPH | 不穩定，需人耳確認 | 暫用 `Sig graph` | `SIGGRAPH` 1/3（sigraph／seagraph／sig graph）；`Sig graph` 2/3；`SIG Graph` 1/3；`Sigh graph` 念成 side graph（不要用）。整合測試的 `SIGGRAPH` 被轉成 SciGraph |
| PSNR | 念對 | 直接寫 `PSNR` | `PSNR` 3/3；`P S N R` 3/3 |
| NVIDIA | 念對 | 直接寫 `NVIDIA` | `NVIDIA` 3/3；`Nvidia` 3/3 |

## 用法與注意
- 在逐句稿 json 的 `say` 欄放替代寫法，`zh` 欄保留原文（字幕與 ASR 回查都用 `zh`）。例：`{"id":"s01","zh":"原本的 NeRF 要訓練好幾個小時","say":"原本的 N e R F 要訓練好幾個小時"}`。
- `tts_batch.py` 的回查以 `zh` 為準，並把每個英文術語是否出現在 ASR 結果記在 `manifest.json` 的 `terms`；NeRF、SIGGRAPH 因 ASR 常聽不出來，`terms` 為 false 不代表念錯，請人耳確認。
- 「二零二二」「六十四」這類中文數字念得正確（ASR 轉成 2022／64，CER 計算已把阿拉伯數字還原）。
