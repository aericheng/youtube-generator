"""VoxCPM2 English audition: Voice Design for sentence 1, then every later sentence
clones that first output (reference_wav_path) so the voice stays the same.

  ../.venv-voxcpm/Scripts/python gen_voxcpm.py --label D --seed 11 --design "A calm middle-aged man ..."

Writes raw/<label>/s01.wav ... and raw/<label>/meta.json (48 kHz float, untrimmed).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from script_en import SENTENCES, spoken  # noqa: E402

# Without the hyphen VoxCPM2 said "multi-er/air solution" (Breeze-ASR round trip, 2 of 3 voices).
EXTRA_SAY = [(r"\bmultiresolution\b", "multi-resolution")]


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--design", required=True, help="voice description, no parentheses")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=10)
    a = ap.parse_args()

    from voxcpm import VoxCPM
    t0 = time.time()
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    sr = model.tts_model.sample_rate
    load_s = time.time() - t0

    out = HERE / "raw" / a.label
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    rows, gen_total, audio_total = [], 0.0, 0.0
    ref = None
    for i, sent in enumerate(SENTENCES, 1):
        text = spoken(sent, EXTRA_SAY)
        set_seed(a.seed + i)
        t = time.time()
        if ref is None:
            wav = model.generate(text=f"({a.design}){text}", cfg_value=a.cfg,
                                 inference_timesteps=a.steps, normalize=True)
        else:
            wav = model.generate(text=text, reference_wav_path=str(ref), cfg_value=a.cfg,
                                 inference_timesteps=a.steps, normalize=True)
        dt = time.time() - t
        p = out / f"s{i:02d}.wav"
        sf.write(p, wav, sr)
        if ref is None:
            ref = p
        dur = len(wav) / sr
        gen_total += dt
        audio_total += dur
        rows.append({"i": i, "text": text, "audio_s": round(dur, 2), "gen_s": round(dt, 2)})
        print(f"{a.label} s{i:02d} audio {dur:.1f}s gen {dt:.1f}s", flush=True)
    meta = {"engine": "VoxCPM2", "sr": sr, "design": a.design, "seed": a.seed, "cfg": a.cfg,
            "steps": a.steps, "load_s": round(load_s, 1), "gen_s": round(gen_total, 1),
            "audio_s": round(audio_total, 1), "rtf": round(gen_total / audio_total, 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "sentences": rows}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "sentences"}))


if __name__ == "__main__":
    main()
