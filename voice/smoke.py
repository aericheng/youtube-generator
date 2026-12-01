"""VoxCPM2 smoke test: no reference voice, just checks that the GPU path works,
Traditional Chinese input is accepted and English terms are spoken.

Run from the voice/ folder:
  .venv-voxcpm/Scripts/python smoke.py
"""
import sys
import time

import soundfile as sf
import torch
from voxcpm import VoxCPM

sys.stdout.reconfigure(encoding="utf-8")

LINES = [
    "今天我們來看 attention 怎麼運作。它會先幫每個字打一個分數，再丟進 softmax，變成加起來等於一的權重。",
    "所以才有 LoRA 這種方法，只訓練不到百分之一的參數，一張 16 GB 的顯示卡就放得下。",
    "那 Gaussian Splatting 又是什麼？其實就是用幾百萬顆小小的高斯球，把場景拼出來。",
]

t0 = time.time()
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
sr = model.tts_model.sample_rate
print(f"load {time.time() - t0:.1f}s  sample_rate {sr}")

for i, text in enumerate(LINES, 1):
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    wav = model.generate(text=text, normalize=True)
    dt = time.time() - t
    dur = len(wav) / sr
    out = f"smoke_{i}.wav"
    sf.write(out, wav, sr)
    print(f"{out}  audio {dur:.1f}s  gen {dt:.1f}s  RTF {dt / dur:.2f}  "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
