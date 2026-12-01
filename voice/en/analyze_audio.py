"""Objective checks per candidate (raw/<dir>/sNN.wav): duration, words/min, median F0 (gender proxy),
F0 spread across sentences (voice consistency), longest internal pause, clipping, sentence
duration vs. expected (repeat/truncation proxy).

  ../.venv-voxcpm/Scripts/python analyze_audio.py [dir ...]     # default: every raw/ dir
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from script_en import SENTENCES  # noqa: E402

TEXT_WORDS = [len(s.split()) for s in SENTENCES]


def longest_pause(y, sr, thr_db=-40):
    hop = int(0.01 * sr)
    rms = librosa.feature.rms(y=y, frame_length=2 * hop, hop_length=hop)[0]
    db = 20 * np.log10(rms / (np.max(rms) + 1e-9) + 1e-9)
    voiced = np.where(db > thr_db)[0]
    if len(voiced) < 2:
        return 0.0
    inner = db[voiced[0]:voiced[-1]] <= thr_db
    best = cur = 0
    for v in inner:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * 0.01


def main():
    dirs = sys.argv[1:] or sorted(p.name for p in (HERE / "raw").iterdir() if p.is_dir())
    res = {}
    for d in dirs:
        rows = []
        for i in range(1, len(SENTENCES) + 1):
            y, sr = librosa.load(HERE / "raw" / d / f"s{i:02d}.wav", sr=16000, mono=True)
            yt, _ = librosa.effects.trim(y, top_db=40)
            f0, vflag, _ = librosa.pyin(yt, fmin=60, fmax=400, sr=sr, frame_length=1024)
            f0 = f0[~np.isnan(f0)]
            rows.append({"dur": len(yt) / sr, "f0": float(np.median(f0)) if len(f0) else 0.0,
                         "pause": longest_pause(yt, sr), "peak": float(np.max(np.abs(y)))})
        dur = sum(r["dur"] for r in rows)
        f0s = [r["f0"] for r in rows]
        wpm = sum(TEXT_WORDS) / dur * 60
        sec_per_word = [r["dur"] / w for r, w in zip(rows, TEXT_WORDS)]
        res[d] = {"speech_s": round(dur, 1), "wpm": round(wpm), "f0_median_hz": round(float(np.median(f0s))),
                  "f0_range_across_sentences_hz": [round(min(f0s)), round(max(f0s))],
                  "longest_pause_s": round(max(r["pause"] for r in rows), 2),
                  "sec_per_word_min_max": [round(min(sec_per_word), 3), round(max(sec_per_word), 3)],
                  "clipped": any(r["peak"] >= 0.999 for r in rows)}
        print(d, json.dumps(res[d]))
    (HERE / "audio_analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
