"""Kokoro-82M English audition (built-in voices, 24 kHz).

  ../.venv-kokoro/Scripts/python gen_kokoro.py --voices af_heart am_michael bm_george --speed 1.0

Writes raw/kokoro_<voice>/s01.wav ... and meta.json. lang_code is taken from the
voice prefix: a* = American English, b* = British English.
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

SR = 24000
EXTRA_SAY = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", nargs="+", required=True)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from kokoro import KPipeline
    pipes = {}
    for v in a.voices:
        lang = v[0]
        if lang not in pipes:
            t0 = time.time()
            pipes[lang] = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", device="cuda")
            print(f"pipeline {lang} load {time.time() - t0:.1f}s", flush=True)
        pipe = pipes[lang]
        pipe.load_voice(v)  # download once so it is not counted as generation time
        out = HERE / "raw" / f"kokoro_{v}"
        out.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        rows, gen_total, audio_total = [], 0.0, 0.0
        for i, sent in enumerate(SENTENCES, 1):
            text = spoken(sent, EXTRA_SAY)
            random.seed(a.seed + i); np.random.seed(a.seed + i); torch.manual_seed(a.seed + i)
            t = time.time()
            chunks, phon = [], []
            for gs, ps, audio in pipe(text, voice=v, speed=a.speed, split_pattern=None):
                chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
                phon.append(ps)
            wav = np.concatenate(chunks)
            torch.cuda.synchronize()
            dt = time.time() - t
            sf.write(out / f"s{i:02d}.wav", wav, SR)
            dur = len(wav) / SR
            gen_total += dt
            audio_total += dur
            rows.append({"i": i, "text": text, "phonemes": " | ".join(phon),
                         "audio_s": round(dur, 2), "gen_s": round(dt, 3)})
            print(f"{v} s{i:02d} audio {dur:.1f}s gen {dt:.2f}s", flush=True)
        meta = {"engine": "Kokoro-82M", "sr": SR, "voice": v, "lang_code": v[0], "speed": a.speed,
                "seed": a.seed, "gen_s": round(gen_total, 2), "audio_s": round(audio_total, 1),
                "rtf": round(gen_total / audio_total, 4),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "sentences": rows}
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v2 for k, v2 in meta.items() if k != "sentences"}), flush=True)


if __name__ == "__main__":
    main()
