"""Chatterbox English audition using the built-in default voice (conds.pt shipped with
the weights; no reference audio).

  ../.venv-chatterbox/Scripts/python gen_chatterbox.py --model turbo    --seed 7
  ../.venv-chatterbox/Scripts/python gen_chatterbox.py --model original --seed 7 --exaggeration 0.4 --cfg 0.5

Writes raw/cb_<model>/s01.wav ... and meta.json. Every output carries Resemble's
imperceptible PerTh watermark (added by the library).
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

# Chatterbox has no text normaliser; digits are left to the model. Add respellings here if ASR shows misreads.
EXTRA_SAY = []


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["turbo", "original"], default="turbo")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--exaggeration", type=float, default=0.5, help="original model only")
    ap.add_argument("--cfg", type=float, default=0.5, help="original model only")
    ap.add_argument("--label", default=None)
    a = ap.parse_args()

    t0 = time.time()
    if a.model == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        model = ChatterboxTurboTTS.from_pretrained(device="cuda")
        kw = dict(temperature=a.temperature)
    else:
        from chatterbox.tts import ChatterboxTTS
        model = ChatterboxTTS.from_pretrained(device="cuda")
        kw = dict(temperature=a.temperature, exaggeration=a.exaggeration, cfg_weight=a.cfg)
    load_s = time.time() - t0
    sr = model.sr

    out = HERE / "raw" / (a.label or f"cb_{a.model}")
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    rows, gen_total, audio_total = [], 0.0, 0.0
    for i, sent in enumerate(SENTENCES, 1):
        text = spoken(sent, EXTRA_SAY)
        set_seed(a.seed + i)
        t = time.time()
        wav = model.generate(text, **kw)
        torch.cuda.synchronize()
        dt = time.time() - t
        wav = wav.squeeze(0).detach().cpu().numpy()
        sf.write(out / f"s{i:02d}.wav", wav, sr)
        dur = len(wav) / sr
        gen_total += dt
        audio_total += dur
        rows.append({"i": i, "text": text, "audio_s": round(dur, 2), "gen_s": round(dt, 2)})
        print(f"{a.model} s{i:02d} audio {dur:.1f}s gen {dt:.1f}s", flush=True)
    meta = {"engine": f"Chatterbox-{a.model}", "sr": sr, "voice": "built-in default (conds.pt)",
            "seed": a.seed, "params": kw, "load_s": round(load_s, 1), "gen_s": round(gen_total, 1),
            "audio_s": round(audio_total, 1), "rtf": round(gen_total / audio_total, 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "sentences": rows}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "sentences"}))


if __name__ == "__main__":
    main()
