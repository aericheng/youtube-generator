"""Join raw/<src>/sNN.wav into samples/<label>.wav: per-sentence trim (-45 dB, 50 ms pad),
0.35 s gap between sentences, 48 kHz mono, ~-16 LUFS with peak <= -1 dBFS.
Reuses trim()/finalize() from ../tts_batch.py. Run with the voxcpm venv:

  ../.venv-voxcpm/Scripts/python build_samples.py            # uses labels.json
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tts_batch import SR, finalize, trim  # noqa: E402

GAP = 0.35


def main():
    labels = json.loads((HERE / "samples" / "labels.json").read_text(encoding="utf-8"))
    for lab, info in labels.items():
        src = HERE / "raw" / info["raw_dir"]
        parts = []
        for p in sorted(src.glob("s[0-9][0-9].wav")):
            w, sr = sf.read(p, dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = librosa.resample(w, orig_sr=sr, target_sr=SR)
            parts.append(trim(w, SR))
            parts.append(np.zeros(int(GAP * SR), dtype=np.float32))
        wav = np.concatenate(parts[:-1])
        dur, lufs, gain = finalize(wav, SR, HERE / "samples" / f"{lab}.wav")
        print(f"{lab}: {info['raw_dir']}  {dur:.1f}s  in {lufs:.1f} LUFS  gain {gain:+.1f} dB")


if __name__ == "__main__":
    main()
