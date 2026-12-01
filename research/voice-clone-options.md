# 用本人聲音做旁白：聲音複製（voice cloning）方案調查

> 調查日：2026-11-24。這次只查資料、寫文件。**沒有安裝套件、沒有下載模型權重、沒有建立帳號、沒有印出任何金鑰。**
> 名詞白話：**voice cloning（聲音複製）**＝給模型一段你的錄音，它就能用你的音色念新稿子；**zero-shot（零樣本）**＝不用訓練，直接拿參考音生成；**fine-tune／LoRA（微調）**＝拿你較長的錄音再訓練一下，讓音色和口音更穩。

---

## A. 結論

**第一順位：VoxCPM2（OpenBMB）**
- 程式碼和權重都是 Apache-2.0。官方明寫可以商用：「free for commercial use」。
- 安裝只要 `pip install voxcpm`（PyPI 上有 2.0.3 版），不必處理 Linux 專用套件。官方標示約需 8 GB VRAM。
- 有一位 5070 Ti 的使用者回報：單一請求的 RTF（real-time factor，生成時間除以音檔長度）約 0.16，所以 10 分鐘的旁白約 2 分鐘就能生完。
- 參考音建議 5–30 秒。「Ultimate cloning」模式會同時讀參考音和它的逐字稿，再接著那段錄音往下講，所以最能留住你的節奏和口音。
- 之後想讓聲音更穩，可以用 5–10 分鐘錄音做 LoRA 微調。

**第二順位：GPT-SoVITS v5（bilibili/GPT-SoVITS）**
- 程式碼和權重都是 MIT。官方有 Windows 一鍵整合包，而且有 RTX 50 系列專用版：`GPT-SoVITS-v5-20261005nvidia50x0.7z`，大小 10.64 GB。
- zero-shot 的參考音限制是 3–10 秒。用 1 分鐘以上的錄音微調後，最能留住台灣腔。
- 它適合當 VoxCPM2 的對照組，也適合在 VoxCPM2 口音漂移時當備案。

**你之前說的技術：找到了，是 MediaTek Research 的 BreezyVoice。**
- 出處：2026-11-12 的一段舊對話記錄。
  - 當時列的方案 3 是「本機 AI 語音模型（例如聯發科的 BreezyVoice）…可以模仿一段參考聲音」。
  - 你的回覆是「先選方案1 不過我對BreezyVoice可以模仿我的聲音蠻感興趣的」。
  - 那一輪的研究結論是：BreezyVoice 在 Windows 加 RTX 50 上很難裝，比較好裝的替代是 GPT-SoVITS。
  - 交接檔（同目錄 `9090e0b2-….jsonl`）記成待辦：「選做：用 GPT-SoVITS／BreezyVoice 模仿使用者自己的聲音，另開專案」。
- 之前用「聲音複製／克隆／音色」搜不到，是因為當時用的詞是「模仿」。
- 這次沒有把 BreezyVoice 放第一順位，原因如下：
  - 它的 requirements 寫死 `torch==2.3.1`，並使用 CUDA 11.8 的 index。這個版本不支援 RTX 50 的 sm_120（推論；GPT-SoVITS 表上能跑 RTX 50 的組合都是 CUDA 12.8）。
  - `deepspeed`、`onnxruntime-gpu` 和 ttsfrd 的 wheel 都只支援 Linux。
  - repo 最後一次 push 是 2025-06-21。
- 它仍是唯一專為台灣華語調整的開源模型（有注音標註和 g2pW 多音字消歧），所以列為第三順位。等 WSL2／Docker 實驗有空再做。

---

## B. 比較表

授權一律分成程式碼和權重兩欄，都是實際查過的結果。GitHub 欄是 `gh api repos/<repo>` 回傳的 `license.spdx_id` 和 `pushed_at`；權重欄是 Hugging Face API（`/api/models/<id>`）的 `cardData.license`，HTTP 都是 200。

| 方案 | 程式碼授權 | 權重授權（可否商用） | 參考音長度 | VRAM | 中英夾雜 | Windows ＋ RTX 50 | 最後更新 | 來源 |
|---|---|---|---|---|---|---|---|---|
| **VoxCPM2**（2B） | Apache-2.0 | Apache-2.0，**明確可商用**（README：“Weights and code released under the Apache-2.0 license, free for commercial use”） | 5–30 秒（Usage Guide） | 約 8 GB（README 表） | 中、英都在 30 種支援語言內；有拼音 `{ni3}` 和 CMUDict 音素標註 | 有 Windows 使用者回報（#315 是 5070 Ti ＋ torch 2.11 cu128，#258 是 5090）；有 torch.compile／FFmpeg 地雷（見 C、E 節） | repo 2026-11-09；權重 2026-11-09 | https://github.com/OpenBMB/VoxCPM 、https://huggingface.co/openbmb/VoxCPM2 |
| **GPT-SoVITS v5** | MIT | MIT（`lj1995/GPT-SoVITS`），**明確可商用**；整合包內的第三方子模型（UVR5、ASR 等）沒有逐一核對授權，標為模糊 | zero-shot 3–10 秒（程式硬限制）；微調建議 1 分鐘以上 | README 未記載 | 支援中、英、日、韓、粵；語言可混用 | **有官方 Windows 整合包，含 nvidia50 版**；README 表列 PyTorch 2.7＋CUDA 12.8 | repo 2026-11-11；整合包 2026-10-31 | https://github.com/bilibili/GPT-SoVITS 、https://huggingface.co/lj1995/GPT-SoVITS-windows-package |
| BreezyVoice（台灣華語專用） | Apache-2.0（LICENSE 版權人欄是空白模板） | Apache-2.0（HF 卡）；訓練資料授權官方未記載，標為模糊 | 官方未規定；論文評測用 5–15 秒；逐字稿「highly recommended」 | 官方未記載 | 論文主打 code-switching；用注音 `[:ㄏㄠ3]` 修多音字 | **官方只支援 Linux**：Python 3.10、torch 2.3.1＋cu118，ttsfrd 只有 linux wheel；issues 裡查不到 Windows 或 RTX 50 的回報 | repo 2025-06-21；權重 2025-02-18 | https://github.com/mtkresearch/BreezyVoice 、https://huggingface.co/MediaTek-Research/BreezyVoice |
| Qwen3-TTS-12Hz-1.7B-Base | Apache-2.0 | Apache-2.0，可商用 | README 說「3-second rapid voice clone」；需 `ref_text` | 未記載 | 支援 10 種語言（含中、英） | 建議裝 flash-attn，Windows 上難編譯；有 Windows＋5090「比即時慢 10 倍」的回報（issue #89，2026-01） | repo 2026-03-17；權重 2026-01-23 | https://github.com/QwenLM/Qwen3-TTS 、https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base |
| Fun-CosyVoice3-0.5B-2512 | Apache-2.0（repo 已轉到 QwenAudio/CosyVoice） | Apache-2.0；README 結尾聲明 demo 內容「for academic purposes only」，指的是示範素材 | 未記載 | 未記載 | 9 種語言＋18 種以上中文方言；可修拼音和 CMU 音素 | 安裝說明只寫 ubuntu／centos；ttsfrd 只有 linux wheel | repo 2026-05-25；權重 2026-02-03 | https://github.com/FunAudioLLM/CosyVoice 、https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512 |
| IndexTTS-2.5 | NOASSERTION（自訂授權） | bilibili Model License：免授權費。只有月活超過 1 億，或年營收超過人民幣 10 億，才要另外申請。**個人頻道可商用，但有條件** | 單一參考音 | 未記載（可用 BF16 省 VRAM） | 中、英、日、西、阿；可標拼音和 CMU 音素 | README 寫 Windows 上 DeepSpeed 難裝、要 CUDA Toolkit 12.8 以上；用 `uv sync` 安裝 | repo 2026-09-29；權重 2026-08-12 | https://github.com/index-tts/index-tts 、https://huggingface.co/IndexTeam/IndexTTS-2.5 |
| F5-TTS | MIT | **CC-BY-NC-4.0，不可商用** | — | — | — | — | 權重 2025-03-21 | https://huggingface.co/SWivid/F5-TTS |
| Fish Audio S2 Pro | NOASSERTION | Fish Audio Research License：「Any Commercial use … requires a separate license」，**商用要另外授權** | — | — | — | — | 權重 2026-03-11 | https://huggingface.co/fishaudio/s2-pro |

只查了授權、沒深入評估的：Chatterbox（MIT／MIT，有 zh）、VibeVoice-1.5B（MIT）。
- https://huggingface.co/ResembleAI/chatterbox
- https://huggingface.co/microsoft/VibeVoice-1.5B

**雲端備選**（只查了公開頁面，沒有註冊）：

| 服務 | 中文 | 複製要錄多久 | 價格與商用 | 來源 |
|---|---|---|---|---|
| ElevenLabs Instant Voice Cloning | Multilingual v2 支援 Chinese | 建議 1–2 分鐘乾淨錄音，不要超過 3 分鐘；每段至少 5 秒，總長至少 10 秒；音量 −23 到 −18 dB RMS，true peak −3 dB | Starter 每月 US$6，含 IVC 和「Commercial License」；Creator 每月 US$22，含 Professional Voice Cloning。官方 FAQ 說 IVC「may struggle with uncommon accents」 | https://elevenlabs.io/pricing 、https://elevenlabs.io/docs/product-guides/voices/voice-cloning/instant-voice-cloning 、https://elevenlabs.io/docs/overview/models |
| HeyGen（本機 media-use skill 已內建腳本） | `heygen-tts.mjs --lang` 可以送非英文；但複製出來的聲音支不支援中文，skill 沒寫 | skill 沒寫（`clone` 接受 mp3 或 wav） | 公開價格沒查到：`heygen.com/api-pricing` 會 301 轉到需要登入的 app 頁面 | `C:/Users/user/.claude/skills/media-use/audio/references/tts.md:89-103` |

### 本機線索盤點
- **media-use skill 的 HeyGen 路線**（`audio/scripts/heygen-voice.mjs:16-34`）
  - 做法是把 mp3 或 wav 用 base64 POST 到 HeyGen 的 `/voices/clone`，拿到 voice_id，再交給 `heygen-tts.mjs --voice`。
  - 憑證依序找 `$HEYGEN_ACCESS_TOKEN`、`$HEYGEN_API_KEY`、`$HYPERFRAMES_API_KEY`、專案 `.env`、`~/.hyperframes/credentials`（`tts.md:61-70`）。
  - 實查結果：這幾個環境變數**都沒設**，`~/.hyperframes/credentials` **不存在**。`ELEVENLABS_API_KEY` 也沒設。
  - 結論：要走這條路得先有 HeyGen 帳號和付費 API。
- **automation-overview 的 BUILD-NOTES.md**：Grep 了 clone、複製、cosyvoice、sovits、elevenlabs 等字，只有「從 s01 複製檔案」這類無關的命中。沒有聲音複製或其他 TTS 的紀錄。
- **已經裝好的工具**：`C:/Users/user/Desktop/NYCU/Image_Video_Generation/videos/.tts-venv` 裡有 `edge_tts 7.3.1` 和 `kokoro_onnx 0.6.1`，兩個都只有現成聲音，不能複製。
- **已下載的模型**：`~/.cache/huggingface/hub` 沒有任何 TTS 或聲音複製模型。只有 `Breeze-ASR-25`（語音辨識）和 `stable-audio-open-1.0`（音效）。
- **Desktop/dev、Desktop/NYCU**：找不到 sovits、f5、cosyvoice、indextts、xtts、chatterbox、vibevoice 等名稱的目錄或檔案。只有 Breeze-ASR 相關的檔案。
- **學習 bot 的 data/**：沒有 TTS 或聲音複製的技術報告。只有 Karpathy 筆記提到「可加 ElevenLabs 配音」，以及一份報告用 Windows SAPI 產測試語音。

---

## C. 第一順位 VoxCPM2：安裝與試跑步驟（未執行）

> 每個指令的出處都附在行尾。下載量是實查的：torch 用 HEAD 請求讀 Content-Length，權重用 HF API 加總檔案大小。安裝後的佔用量是估計。

**預計下載與磁碟需求**
- torch 2.8.0+cu128 的 win_amd64 wheel：**3.46 GB**。
- VoxCPM2 權重：**4.96 GB**（HF API 加總），預設存在 `~/.cache/huggingface/hub`。
- 其他套件：transformers、gradio、funasr、librosa 等，約 1–2 GB（估計）。
- 合計建議預留 **15 GB**。C 槽目前剩 165 GB。

**步驟**

1. 建立獨立 venv，Python 3.12。
   - VoxCPM 要求 Python ≥3.10 且 <3.13（README 第 97 行）。
   - 指令：
   ```bash
   cd "C:/Users/user/Desktop/dev/youtube generator/voice"
   uv venv .venv-voxcpm --python 3.12
   ```

2. 先裝 CUDA 版的 torch，一定要帶 `--index-url`（uv-python skill 地雷 4），並用 `--link-mode=copy` 避免 hardlink 污染其他 venv（地雷 1）。
   - 建議用 **2.8.0**，不用最新的 2.11。原因：TorchAudio 從 2.9 起，`torchaudio.load` 改由 TorchCodec 解碼（https://docs.pytorch.org/audio/main/generated/torchaudio.load.html ）。
   - TorchCodec 在 Windows 需要 FFmpeg 的「shared」版本（https://github.com/meta-pytorch/torchcodec README）。
   - 這台機器的 `ffmpeg` 是 `7.1-essentials_build`，而且是 `--enable-static`，不是 shared 版。
   - cu128 index 上確實有 `torch-2.8.0+cu128-cp312-cp312-win_amd64.whl` 和 `torchaudio-2.8.0+cu128-…win_amd64.whl`（實查過）。
   - 指令：
   ```bash
   uv pip install --python .venv-voxcpm torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --link-mode=copy
   ```

3. 再裝 voxcpm，用 constraints 檔把 torch 鎖住，避免 PyPI 把它換成 CPU 版。
   - `uv pip install -c` 是 uv 0.11.16 支援的參數（實查 `--help`）。
   - torchcodec 0.7 對應 torch 2.8，PyPI 上有 cp312 win_amd64 的 wheel（TorchCodec 相容表，加上實查 PyPI）。
   - `constraints.txt` 的內容（三行）：
   ```
   torch==2.8.0+cu128
   torchaudio==2.8.0+cu128
   torchcodec==0.7.0
   ```
   - 指令：
   ```bash
   uv pip install --python .venv-voxcpm voxcpm -c constraints.txt --link-mode=copy
   ```
   - 套件名 `voxcpm` 的出處：https://pypi.org/project/voxcpm/ （2.0.3，2026-05-11）。

4. 立刻驗 GPU 相容性（uv-python skill 地雷 4 的判別法）。
   - 指令：
   ```bash
   .venv-voxcpm/Scripts/python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
   ```
   - 版本號要帶 `+cu128`，`get_arch_list()` 要包含 `sm_120`。

5. 第一次試跑：先用 Ultimate cloning 模式，關掉 torch.compile。
   - Windows 上 torch.compile 需要 Triton 和 C compiler（issue #419、#258）。Quick Start 也說遇到 torch.compile 問題就用 `optimize=False`。
   - 程式：
   ```python
   from voxcpm import VoxCPM
   import soundfile as sf
   model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
   wav = model.generate(
       text="今天我們來看 attention 怎麼運作，它會先算分數，再丟進 softmax。",
       prompt_wav_path="ref/ref_main.wav",
       prompt_text="（ref_main.wav 的逐字稿，一字不差）",
       reference_wav_path="ref/ref_main.wav",
       normalize=True,
   )
   sf.write("test_ultimate.wav", wav, model.tts_model.sample_rate)
   ```
   - 參數出處：
     - `from_pretrained(load_denoiser, optimize)` 和 `generate(prompt_wav_path, prompt_text, reference_wav_path, normalize, retry_badcase=True)` 見 https://github.com/OpenBMB/VoxCPM/blob/main/src/voxcpm/core.py 第 137–219 行。
     - Ultimate cloning 的用法見 README 第 180–192 行。
   - 也可以用 CLI 跑同樣的事。出處是 README 第 231–237 行：
   ```bash
   voxcpm clone --text "…" --prompt-audio ref/ref_main.wav --prompt-text "…" --reference-audio ref/ref_main.wav --output out.wav
   ```

6. 長文的做法：**一定要切段**。
   - Usage Guide 的「Long text」一節說，長文容易越念越快、出現嗡嗡聲、KV cache 爆 OOM，甚至停不下來。官方建議切段後再用 `np.concatenate` 接起來。
   - 建議一句或兩句一段（每段約 30–80 字），段落之間插 0.2–0.4 秒靜音。
   - 長段如果出現雜音，把 `cfg_value` 降到 1.5–1.6。
   - 出處：https://voxcpm.readthedocs.io/en/latest/usage_guide.html

7. 繁體字的處理。
   - 官方沒說它吃不吃繁體輸入，要實測。
   - 如果發現某些繁體字念錯，先用 OpenCC 轉成簡體再送進模型。PyPI 上有 `opencc-python-reimplemented`（實查 200）。
   - 只轉送進 TTS 的那份文字；字幕仍然用繁體。

8. 還不穩時：用 5–10 分鐘的錄音做 LoRA 微調。
   - 指令：`python scripts/train_voxcpm_finetune.py --config_path conf/voxcpm_v2/voxcpm_finetune_lora.yaml`。
   - 要先 clone 原始碼（README 第 589–596 行）。

**備案：第二順位 GPT-SoVITS v5（未執行）**
1. 下載官方 Windows 整合包 `GPT-SoVITS-v5-20261005nvidia50x0.7z`（10.64 GB；解壓後估計約 20 GB）。
   - 下載頁：https://huggingface.co/lj1995/GPT-SoVITS-windows-package/tree/main
   - README 第 76–78 行的連結還指向舊版 v3lora 包。v5 的 nvidia50 版是從 HF 檔案清單實查到的。
   - **只從 `bilibili/GPT-SoVITS` 和 `lj1995` 這兩處下載。** 原本的 `RVC-Boss/GPT-SoVITS` 現在是 2026-11-23 才建立的 fork，只有 5 顆星。
2. 解壓 .7z：這台沒裝 7-Zip。Windows 11 檔案總管理論上能解 .7z（假設，沒實測）；不行再裝 7-Zip。
3. 雙擊 `go-webui.bat` 啟動（README 第 250–252 行，「Integrated Package Users」一節）。
4. 推論時參考音必須是 3–10 秒，程式會硬擋（`GPT_SoVITS/inference_webui.py` 第 950–952 行）。
5. 微調：WebUI 內建切音、ASR 和標註工具（README 第 38 行）。有人回報 Windows 單卡 sm_120 訓練時 DDP 會崩潰，修正 PR 還沒合併（issue #2774）。
6. 繁體字：作者說會「统一转简体处理」（issue #477）。

---

## D. 你要做的事（錄音）

**放哪裡**：`C:/Users/user/Desktop/dev/youtube generator/voice/ref/`
- `take_full.wav`：完整原始錄音，不要剪也不要降噪。
- `s01.wav` 到 `s08.wav`：每句單獨切出來，每段 3–10 秒，給 GPT-SoVITS 用。
- `ref_main.wav`：從整段挑 15–25 秒最自然的部分，例如第 2 到第 4 句連在一起，給 VoxCPM2 用。
- `transcripts.txt`：每個檔案對應的逐字稿，要和實際念出來的**一字不差**。念錯或加字就改稿，不要改音。可以用 `taiwanese-asr` skill（Breeze-ASR-25）轉寫來核對。

**錄音規格**
- 格式：WAV，48 kHz，16 或 24-bit，單聲道。用手機錄的話，之後用以下指令轉檔：`ffmpeg -i in.m4a -ac 1 -ar 48000 -c:a pcm_s24le out.wav`。
- 長度：
  - 先錄下面 8 句，約 50–60 秒。
  - 每句念完停 1 秒；整份稿念 2 遍，之後挑比較好的那遍。
  - 之後想做微調，再額外錄 5–10 分鐘：直接念一集完整講稿，給 VoxCPM2 LoRA 或 GPT-SoVITS 微調用。
- 環境：
  - 安靜的小房間，可以用衣櫃或棉被減少回音。
  - 關掉冷氣和風扇，不要放背景音樂。
  - 嘴巴離麥克風 15–20 公分，同一支麥克風用到底。
- 音量：峰值不要超過約 −3 dBFS，平均約 −23 到 −18 dB RMS（借用 ElevenLabs 的建議值）。
- 語氣：**用你想要的成片口吻念**，速度和情緒都照成片來。模型會連語氣一起學，VoxCPM2 的 Ultimate 模式尤其如此。
- 英文術語：照你平常講課的念法念，不要刻意念得很標準。這樣模型學到的才是「你的中英夾雜」。

**參考音稿**（照念；括號內是用途，不要念）

1. 哈囉大家好，歡迎回到頻道！今天我們要來聊一個超紅的東西，叫做 attention。（開場語氣、英文單字）
2. 你有沒有想過，模型到底是怎麼知道，一句話裡面哪幾個字比較重要？（問句語調）
3. 簡單來說，它會先幫每個字打一個分數，再丟進 softmax，變成加起來等於一的權重。（較長的解釋句、英文術語）
4. 現在的大型語言模型，參數動不動就是幾百億個，一張 16 GB 的顯示卡根本放不下。（數字、英文單位）
5. 所以才有 LoRA 這種方法，只訓練不到百分之一的參數，效果常常就差不多了。（英文縮寫、百分比）
6. 那 Gaussian Splatting 又是什麼？其實就是用幾百萬顆小小的高斯球，把場景拼出來。（英文長詞、問句加解釋）
7. 欸，這邊蠻多人會搞混的，我們用一張圖來看，應該就很清楚了。（台灣口語語氣詞）
8. 好，那今天就先講到這邊，覺得有幫助的話記得按讚訂閱，我們下一集見！（結尾語氣）

長度估算：每句 26–40 字，以約 4.5 字／秒計，每句約 6–9 秒，全部約 55 秒，符合 GPT-SoVITS 每段 3–10 秒的限制。VoxCPM2 用其中連續 2–3 句（15–25 秒），落在官方建議的 5–30 秒內。第 6 句如果念超過 10 秒，給 GPT-SoVITS 用時在問號處切開。

---

## E. 風險與未確認事項

1. **口音漂移**
   - VoxCPM2、Qwen3-TTS、CosyVoice3 的中文訓練資料看起來以中國大陸為主。VoxCPM2 列的方言是四川話、粵語、閩南話等，沒有台灣華語。
   - 我在 VoxCPM 的 issues 搜「台湾」「繁体」「Taiwan」，都是 0 筆。
   - 緩解方式：用 Ultimate cloning（續寫參考音，最貼近原本的節奏），或用自己 5–10 分鐘的錄音做 LoRA 微調。
   - 效果好不好要實測，沒有公開評測可以參考。
2. **台灣華語的專用模型**
   - MediaTek Research 在 HF 上只有 BreezyVoice 這一個 TTS 模型，其他是 Breeze-ASR-25、Breeze-ASR-26 這類語音辨識模型。
   - 2026 年 3 月發表的「BreezyVoice 26」是**台語（Taigi）**，不是華語。新聞說它屬於 Breeze 3 系列、基於 CosyVoice 2，但權重有沒有公開查不到；BreezyVoice repo 的 issue #14 正在詢問這件事。
   - 查不到第三方針對台灣腔的獨立評測。BreezyVoice 論文是作者自評，規模也小。
   - 來源：https://www.cio.com.tw/108084/ 、https://www.techbang.com/posts/128092-mediatek-mr-breeze-3-ai-taiwanese-fraud 、https://github.com/mtkresearch/BreezyVoice/issues/14
3. **英文術語的發音**
   - attention、softmax、LoRA、Gaussian Splatting 能不能念對要實測。
   - VoxCPM2 可以用 CMUDict 音素（例：`{HH AH0 L OW1}`）或拼音 `{ni3}` 強制指定念法，但要搭配 `normalize=False`。官方文件沒說明能不能和一般文字混用。
   - 縮寫（GPT、LoRA）可能被一個字母一個字母念出來，需要準備一份「念法對照表」，在送進 TTS 前先替換文字。
4. **長文穩定度**
   - 官方明說長文容易出問題，一定要切段。一集 2,000–3,500 字約切成 60–120 段。
   - 段與段之間的語氣能不能連貫要實測。可以固定 `seed`、重複使用同一段參考音。
   - `retry_badcase=True`（預設開啟）會在生成長度異常時自動重試。
5. **Windows 地雷（VoxCPM2）**
   - torch.compile 在 Windows 可能壞掉（#258、#419），所以先用 `optimize=False`，代價是速度變慢多少要實測。
   - torch 2.9 以上加上 static 版 FFmpeg，`torchaudio.load` 可能失敗，所以 C 節鎖在 2.8.0。torch 2.8 的 cu128 build 有沒有 sm_120，要等步驟 4 實查。
   - 官方 demo 會同時載入 SenseVoice（語音辨識）和 ZipEnhancer（降噪），有 5070 使用者回報 VRAM 不夠（#274）。用 Python API 加 `load_denoiser=False` 可以避開。
6. **授權**
   - VoxCPM2 是 Apache-2.0，明確允許商用。GPT-SoVITS 本體是 MIT，明確允許商用；整合包內的第三方子模型沒有逐一核對，標為模糊。
   - BreezyVoice 是 Apache-2.0，但訓練資料授權未記載，標為模糊。
   - IndexTTS-2.5 在規模門檻以下可商用，但授權可撤銷，也禁止拿它改進其他商用模型。
   - F5-TTS（CC-BY-NC）和 Fish S2（Research License）**不可直接商用**。
7. **YouTube 揭露規定**
   - 官方說明頁（https://support.google.com/youtube/answer/14328491 ，2026-11-24 用 curl 實查）在「不需要揭露」的清單裡**明確列出**「Cloning one’s own voice to create voice overs or dubs」。
   - 所以**用本人聲音複製做旁白，官方明講不需要勾選揭露**。
   - 需要揭露的是寫實內容，例如「Makes a real person appear to say or do something they didn’t do」。如果某一集讓旁白假裝成別人說話，就要勾。
   - VoxCPM 自己的 README 也「strongly recommend clearly marking any AI-generated content」。這是建議，不是 YouTube 的規定；要不要在說明欄註明「旁白為本人聲音的 AI 合成」由你決定。
8. **還沒實測的部分**（本輪禁止安裝，所以以下全部只能等實測）
   - 你的聲音相似度如何。
   - 台灣腔能保留多少。
   - 實際 RTF 和 VRAM 用量（5070 Ti RTF 0.16 是 issue #223 的第三方回報，不是官方數字）。
   - torch 2.8＋voxcpm 2.0.3 的相依能不能一次解出來。
   - 繁體字輸入會不會念錯。
   - GPT-SoVITS v5 整合包在這台能不能直接跑。

### 建議的實測順序
1. 你錄好 D 節的音稿。
2. 依 C 節建好 VoxCPM2 環境，用同一段約 150 字、中英夾雜的短稿，比較「clone」和「ultimate」兩種模式。
3. 你自己聽，判斷三件事：像不像你、台灣腔有沒有跑掉、英文術語念得對不對。
4. 如果口音跑掉，再試 GPT-SoVITS v5 做對照。
5. 兩個都不行，再考慮做微調，或改用雲端的 ElevenLabs。
