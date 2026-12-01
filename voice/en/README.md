# English narration TTS: install, one-line examples, measurements

Audition built on 2026-11-26 for the English re-voice of S4E01. Everything here runs locally on
Windows 11 + RTX 5070 Ti 16 GB (sm_120), torch 2.8.0+cu128, no accounts, no API keys.
Paths below are relative to `voice/` unless they start with `en/`.

## Files

| Path | What |
|------|------|
| `en/script_en.py` | Audition text, sentence split, shared respellings (`NeRF`->`nerf`, `3D`->`three D`) |
| `en/gen_kokoro.py` / `en/gen_voxcpm.py` / `en/gen_chatterbox.py` | One generator per engine, writes `en/raw/<dir>/sNN.wav` + `meta.json` (timing, VRAM, params) |
| `en/build_samples.py` | Per-sentence trim, 0.35 s gaps, 48 kHz mono, about -16 LUFS -> `en/samples/<label>.wav` (reuses `tts_batch.trim/finalize`) |
| `en/check_asr_en.py` | Breeze-ASR-25 round trip, `language="en"`, one call per sentence -> `en/asr_report.json` |
| `en/analyze_audio.py` | Duration, words/min, median F0, longest pause, clipping -> `en/audio_analysis.json` |
| `en/make_video.py` | Cards + audio -> `en/voice-samples-en.mp4` (H.264/AAC 1280x720, 1 s gap between voices) |
| `en/samples/labels.json` | Label -> engine, voice, params, seed |

Rebuild everything after generating raw audio:

```bash
cd voice/en
../.venv-voxcpm/Scripts/python build_samples.py
../.venv-voxcpm/Scripts/python check_asr_en.py
../.venv-voxcpm/Scripts/python analyze_audio.py kokoro_af_heart kokoro_am_michael kokoro_bm_george vox_m2 vox_f cb_turbo
../.venv-voxcpm/Scripts/python make_video.py
```

## Licences (checked 2026-11-26 against the official sources)

| Engine | Code | Weights / built-in voices | Source |
|--------|------|---------------------------|--------|
| Kokoro-82M | Apache-2.0 (`gh api repos/hexgrad/kokoro`) | Apache-2.0 (HF `cardData.license`). Card: "Apache-licensed weights ... can be deployed anywhere from production environments to personal projects"; training data is permissive / public-domain / synthetic. The card asks for Creative Commons attribution of two CC BY datasets (Koniwa, SIWIS) used in training; neither is English, but adding one line to the video description is cheap: "TTS: Kokoro-82M (Apache-2.0)". | https://huggingface.co/hexgrad/Kokoro-82M , https://github.com/hexgrad/kokoro |
| misaki (Kokoro G2P) | Apache-2.0 | - | https://github.com/hexgrad/misaki |
| espeak-ng (misaki fallback for unknown words, via `espeakng-loader`) | GPL-3.0 | - (affects redistributing the software, not the audio you make) | https://github.com/espeak-ng/espeak-ng |
| VoxCPM2 | Apache-2.0 | Apache-2.0, card: "free for commercial use" | https://huggingface.co/openbmb/VoxCPM2 , https://github.com/OpenBMB/VoxCPM |
| Chatterbox / Chatterbox-Turbo | MIT | MIT (HF `cardData.license` for both `ResembleAI/chatterbox` and `ResembleAI/chatterbox-turbo`; the built-in voice `conds.pt` is a file in that MIT repo). Every output carries Resemble's imperceptible PerTh watermark. The GitHub README now says the repo is an unsupported archive (no updates). | https://huggingface.co/ResembleAI/chatterbox-turbo , https://github.com/resemble-ai/chatterbox |

## 1. Kokoro-82M (recommended for the 71-line batch)

Install (about 3 minutes, no problems):

```bash
cd voice
uv venv .venv-kokoro --python 3.12
uv pip install --python .venv-kokoro/Scripts/python.exe torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-kokoro/Scripts/python.exe "kokoro>=0.9.4" soundfile "numpy<2.3"
# spaCy model that misaki needs; uv venvs have no pip, so spaCy's auto-download fails -> install the wheel directly
uv pip install --python .venv-kokoro/Scripts/python.exe "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

Installed: kokoro 0.9.4, misaki 0.9.4, torch 2.8.0+cu128, numpy 2.2.6, spacy 3.8.18. No system espeak-ng
needed (`espeakng-loader` ships the DLL). Weights (`kokoro-v1_0.pth`, 312 MB) and each voice (`voices/<name>.pt`, 511 KB)
download from Hugging Face on first use.

Minimal example (text -> wav, 24 kHz mono float32):

```python
import numpy as np, soundfile as sf
from kokoro import KPipeline

pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")   # "a" = US voices (af_*/am_*), "b" = UK (bf_*/bm_*)
text = "Next time, we take this table into three D, and see how nerf rebuilds a scene from a handful of photos."
chunks = [a.numpy() for _, _, a in pipe(text, voice="am_michael", speed=1.0, split_pattern=None)]
sf.write("line.wav", np.concatenate(chunks), 24000)
```

- Voice is fixed by the voice name; there is no sampling, so no seed is needed. Two runs of the same line give the
  same length and a near-identical waveform (only GPU float noise).
- `split_pattern=None` keeps one line as one chunk (the default splits on newlines). Lines of 10-20 tokens or fewer can
  sound weak (VOICES.md); keep each line at least a full sentence.
- `speed` changes pace (1.0 = default). Measured pace at 1.0: af_heart 179 wpm, am_michael 164, bm_george 158.
- To see what it will say: the second value yielded (`ps`) is the phoneme string; `en/raw/kokoro_*/meta.json` stores it
  for every audition line.
- Pronunciation fixes: misaki accepts inline IPA, e.g. `[Kokoro](/kˈOkəɹO/)` (example from the model card).
- Speed: RTF 0.02-0.03 after warm-up (about 1 s to generate 40 s of audio; the first voice of a process includes
  about 3 s of warm-up). Load 12 s the first time. Peak `torch.cuda.max_memory_allocated` 0.7 GB (1.3 GB with both
  US and UK pipelines loaded).
- Known misreads in the audition: none. Checked phonemes: 2022 = "twenty twenty-two", 36.9 = "thirty-six point nine",
  39.2 = "thirty-nine point two", eighteenth, nerf, three D all correct. Without the respelling, `NeRF` would go through
  misaki/espeak as letters, so keep `nerf`.
- Voice grades (from VOICES.md): af_heart A, af_bella A-, bf_emma B-, af_nicole B-, am_michael / am_fenrir / am_puck C+,
  bm_george C. US male voices are all C+ or lower.

## 2. VoxCPM2 (already installed in `.venv-voxcpm`)

No new install. `voxcpm` 2.0.3, torch 2.8.0+cu128 (see `voice/constraints.txt`). Output is 48 kHz.

Voice Design gives a new voice from a text description, but the voice changes from call to call (card: "results may
vary between runs"). For a consistent narrator across 71 lines: design one line, listen, then use that wav as
`reference_wav_path` for every other line. `en/gen_voxcpm.py` does exactly this.

```python
import random, numpy as np, torch, soundfile as sf
from voxcpm import VoxCPM

def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
sr = model.tts_model.sample_rate          # 48000

# step 1: design the voice once (description in parentheses, then the text)
seed(32)
wav = model.generate(text="(A deep, low-pitched adult male voice, calm and authoritative documentary narrator, "
                          "slow steady pace, clear American accent)In 2022, a paper from NVIDIA showed ...",
                     cfg_value=2.0, inference_timesteps=10, normalize=True)
sf.write("voice_ref.wav", wav, sr)

# step 2: every other line clones that voice
seed(33)
wav = model.generate(text="The earlier method it compares against trained for 36.9 hours.",
                     reference_wav_path="voice_ref.wav", cfg_value=2.0, inference_timesteps=10, normalize=True)
sf.write("line.wav", wav, sr)
```

- The audition voices: D = `en/raw/vox_m2/s01.wav` (seed 31), E = `en/raw/vox_f/s01.wav` (seed 21). To reuse one of
  them for the episode, pass that file as `reference_wav_path`; no need to redesign.
- Seeds: torch/numpy/random set to `seed + line_index` before each call. The GPU is not bit-exact, so the same seed
  gives the same voice and wording but not a bit-identical file.
- Speed: RTF 2.0-2.8 on the first runs, 4.3-4.4 on the final runs while another VoxCPM batch (`run_all.py`) and an RL
  training job shared the GPU (2026-11-26). Budget about 2-4 minutes of compute per minute of audio. Load 13-30 s.
  Peak allocated VRAM 5.6 GB.
- Known misreads: `multiresolution` came out as "multi-er solution" / "multi-air solution" (2 of 3 voices).
  Fix: write `multi-resolution` (`EXTRA_SAY` in `gen_voxcpm.py`). Numbers are fine with `normalize=True`.
- Pitch was less stable across lines than Kokoro: E's median F0 ranged 196-270 Hz across the six lines (Kokoro voices
  stay within about 20 Hz). The first male design (seed 11, "calm, warm middle-aged man") came out with a 150-225 Hz
  median, which suggests a light or unstable voice, so it was replaced by the "deep, low-pitched" description.

## 3. Chatterbox-Turbo (350M, English)

Install (about 5 minutes; two problems, both fixed):

```bash
cd voice
uv venv .venv-chatterbox --python 3.11
uv pip install --python .venv-chatterbox/Scripts/python.exe torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
# chatterbox-tts 0.1.7 pins torch==2.6.0 (no sm_120 kernels) -> override to 2.8.0+cu128
uv pip install --python .venv-chatterbox/Scripts/python.exe chatterbox-tts --override en/chatterbox-overrides.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
# resemble-perth imports pkg_resources; without it PerthImplicitWatermarker is None -> "'NoneType' object is not callable"
uv pip install --python .venv-chatterbox/Scripts/python.exe "setuptools<81"
```

`en/chatterbox-overrides.txt` contains `torch==2.8.0+cu128` and `torchaudio==2.8.0+cu128`. Installed: chatterbox-tts
0.1.7, transformers 5.2.0, resemble-perth 1.0.1. The torch override worked in this audition (Turbo and the original
500M model both ran), but it is outside what the project tested.

Minimal example (24 kHz):

```python
import random, numpy as np, torch, soundfile as sf
from chatterbox.tts_turbo import ChatterboxTurboTTS

model = ChatterboxTurboTTS.from_pretrained(device="cuda")    # loads the built-in voice conds.pt
random.seed(9); np.random.seed(9); torch.manual_seed(9); torch.cuda.manual_seed_all(9)   # audition: seed 7 + line index
wav = model.generate("The earlier method it compares against trained for 36.9 hours.", temperature=0.8)
sf.write("line.wav", wav.squeeze(0).cpu().numpy(), model.sr)
# other voice: model.generate(text, audio_prompt_path="ref.wav")  (reference must be > 5 s; it then stays loaded)
```

- Only one built-in voice per model (female for Turbo; a male voice for the original 500M `ChatterboxTTS`). Other
  voices need a reference recording that you have the rights to.
- Turbo ignores `cfg_weight` / `exaggeration` / `min_p` (prints a warning). Sampling is random, so set the seed per line.
- Speed: RTF 0.71-0.74 after warm-up; the very first run took about 30 s extra on its first call (a second run with
  seed 17 did not). Load 28-35 s. Peak allocated VRAM 2.8 GB.
- Known misreads: seed 7 (the one in the video): s02 "trained for" heard as "train for". Seed 17: s03 "hash encoding"
  heard as "hashing coding". Everything else, including 36.9 and 39.2 written as digits, was read correctly. The
  errors move with the seed, so: ASR-check every line and regenerate failures with another seed.
- Pace: 192 wpm, the fastest of the three engines.

## Speed and pace summary (audition paragraph, 6 lines)

Speech = trimmed speech only; sample = `samples/<label>.wav` incl. 0.35 s gaps. RTF = generation time / audio time
from `meta.json` (whole run incl. first-call warm-up). Timings were taken while other jobs shared the GPU, so treat
them as upper bounds.

| Label | Engine / voice | Sample (s) | Speech (s) | wpm | Median F0 (Hz) | F0 spread across lines (Hz) | RTF | Peak VRAM (GB) |
|-------|----------------|-----------:|-----------:|----:|---------------:|----------------------------:|----:|---------------:|
| A | Kokoro af_heart | 38.0 | 36.4 | 179 | 197 | 185-205 | 0.11 (warm-up), 0.02-0.03 after | 0.7 |
| B | Kokoro am_michael | 41.8 | 40.0 | 164 | 114 | 109-118 | 0.02 | 0.7 |
| C | Kokoro bm_george | 42.9 | 41.3 | 158 | 140 | 139-144 | 0.02 | 1.3 |
| D | VoxCPM2 designed male (seed 31) | 40.1 | 38.4 | 170 | 102 | 91-109 | 4.3 (heavy GPU sharing); 2.0 on an earlier run | 5.6 |
| E | VoxCPM2 designed female (seed 21) | 38.3 | 35.6 | 184 | 227 | 196-270 | 4.4 (heavy GPU sharing); 2.8 on an earlier run | 5.6 |
| F | Chatterbox-Turbo default (seed 7) | 35.8 | 34.1 | 192 | 226 | 218-235 | 1.45 incl. 30 s first-call warm-up; 0.71-0.74 steady | 2.8 |

## Not used

Extra candidates generated (raw audio kept in `en/raw/`; ASR-checked with the first version of `check_asr_en.py`,
no misreads except where noted; `vox_m3` was not ASR-checked): Kokoro `af_bella` (F US, 175 wpm), `am_fenrir` (M US, 177 wpm), `bf_emma` (F UK, 192 wpm); VoxCPM2
`vox_m` (first male design, high/unstable pitch, "multi-er solution") and `vox_m3` (same design as D, seed 41, 193 wpm);
Chatterbox-Turbo `cb_turbo_s17` (seed 17, "hashing coding").

- Chatterbox original (500M) built-in voice (`cb_original`): male, but 210 wpm and clipped peaks in the raw output; left out of the video.
- F5-TTS (CC-BY-NC-4.0) and Fish Audio S2 (research licence) are not licensed for commercial use
  (see `../research/voice-clone-options.md`).
