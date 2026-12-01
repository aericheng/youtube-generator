"""Build voice-samples-en.mp4: one 1280x720 card per voice (big "Voice X", engine/gender/accent),
sample audio, then 1 s of silence before the next voice. H.264 + AAC, yuv420p, faststart.

  ../.venv-voxcpm/Scripts/python make_video.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"
BUILD = HERE / "build"
GAP = 1.0
FPS = 30


def card(path, title, sub, detail, idx, total):
    img = Image.new("RGB", (1280, 720), "#101418")
    d = ImageDraw.Draw(img)
    f_big = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 132)
    f_mid = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 54)
    f_small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 34)
    d.text((640, 250), title, font=f_big, fill="#ffd23f", anchor="mm")
    d.text((640, 400), sub, font=f_mid, fill="#f0f0f0", anchor="mm")
    d.text((640, 480), detail, font=f_small, fill="#9aa4ad", anchor="mm")
    d.text((640, 660), f"{idx} / {total}   English narration audition", font=f_small, fill="#5f6b75", anchor="mm")
    img.save(path)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        print(r.stderr[-2000:])
        raise SystemExit(r.returncode)


def main():
    labels = json.loads((SAMPLES / "labels.json").read_text(encoding="utf-8"))
    BUILD.mkdir(exist_ok=True)
    segs, total_audio = [], 0.0
    keys = list(labels)
    for n, lab in enumerate(keys, 1):
        info = labels[lab]
        wav, sr = sf.read(SAMPLES / f"{lab}.wav", dtype="float32")
        total_audio += len(wav) / sr
        if n < len(keys):
            wav = np.concatenate([wav, np.zeros(int(GAP * sr), dtype=np.float32)])
        seg_wav = BUILD / f"seg_{lab}.wav"
        sf.write(seg_wav, wav, sr, subtype="PCM_16")
        dur = len(wav) / sr
        png = BUILD / f"card_{lab}.png"
        card(png, f"Voice {lab}", info["card"], info["card_detail"], n, len(keys))
        mp4 = BUILD / f"seg_{lab}.mp4"
        run(["ffmpeg", "-y", "-hide_banner", "-loop", "1", "-framerate", str(FPS), "-i", str(png),
             "-i", str(seg_wav), "-t", f"{dur:.3f}", "-c:v", "libx264", "-tune", "stillimage",
             "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
             "-ac", "2", str(mp4)])
        segs.append(mp4)
        print(f"{lab}: {dur:.2f}s  {info['card']}")
    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in segs), encoding="utf-8")
    out = HERE / "voice-samples-en.mp4"
    run(["ffmpeg", "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", "-movflags", "+faststart", str(out)])
    print(f"samples total {total_audio:.2f}s + gaps {GAP * (len(keys) - 1):.1f}s = "
          f"{total_audio + GAP * (len(keys) - 1):.2f}s -> {out}")


if __name__ == "__main__":
    main()
