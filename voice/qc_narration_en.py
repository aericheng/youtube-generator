"""Per-line voice-consistency / quality numbers for an English narration folder (report only).

  .venv-voxcpm/Scripts/python qc_narration_en.py --script ../s4/ep01/script.json \
      --audio ../s4/ep01/audio_voxD --out ../s4/ep01/audio_voxD/qc_report.json [--ref ref/en_voice_D.wav]

Per line: median F0 (librosa.pyin on voiced frames), pace (spoken words/min and chars/s, words counted
after the ASR normaliser expands numbers), clipped samples, pauses inside the line (20 ms RMS < -40 dBFS),
integrated loudness (ffmpeg loudnorm), and seconds per character.
Flags: F0 outside +-15 % of the episode median; pace or s/char outside +-30 % of the median;
any clipped sample; a pause > 0.6 s when the line has no internal sentence break left to explain it;
loudness outside -16 +-1.5 LUFS.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_narration_en import norm  # noqa: E402
from tts_batch_en import measure_lufs  # noqa: E402
from tts_batch_en_vox import spoken  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def f0_median(wav, sr):
    import librosa
    y = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    f0, vf, _ = librosa.pyin(y, fmin=55, fmax=320, sr=16000, frame_length=1024, hop_length=160)
    v = f0[vf & ~np.isnan(f0)]
    return float(np.median(v)) if len(v) else float("nan"), float(len(v) / max(len(f0), 1))


def pauses(wav, sr, thr_db=-40.0, frame=0.02):
    n = int(frame * sr)
    k = len(wav) // n
    rms = np.sqrt(np.mean(wav[: k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    loud = 20 * np.log10(rms) > thr_db
    idx = np.where(loud)[0]
    if len(idx) == 0:
        return []
    out, run = [], 0
    for x in loud[idx[0]: idx[-1] + 1]:
        if not x:
            run += 1
        else:
            if run:
                out.append(run * frame)
            run = 0
    return sorted(out, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    items = json.loads(Path(a.script).read_text(encoding="utf-8"))
    only = {x for x in a.only.split(",") if x}
    if only:
        items = [it for it in items if it["id"] in only]
    rows = []
    for it in items:
        p = Path(a.audio) / f"{it['id']}.wav"
        w, sr = sf.read(p, dtype="float32")
        dur = len(w) / sr
        f0, vfrac = f0_median(w, sr)
        text = spoken(it)
        words = norm(text)
        chars = len("".join(words))
        ps = pauses(w, sr)
        breaks = len(re.findall(r"[.!?;:](?=\s)", text.strip()))   # internal sentence/clause breaks
        long_p = [x for x in ps if x > 0.6]
        rows.append({"id": it["id"], "dur": round(dur, 3), "f0": round(f0, 1), "voiced_frac": round(vfrac, 2),
                     "wpm": round(len(words) / dur * 60, 1), "cps": round(chars / dur, 2),
                     "s_per_char": round(dur / max(chars, 1), 4), "clipped": int(np.sum(np.abs(w) >= 0.999)),
                     "peak": round(float(np.max(np.abs(w))), 3), "max_pause": round(ps[0], 2) if ps else 0.0,
                     "n_pause_gt_0.6": len(long_p), "internal_breaks": breaks,
                     "lufs": round(measure_lufs(p), 2)})
        r = rows[-1]
        print(f"{r['id']} {r['dur']:6.2f}s F0 {r['f0']:6.1f} wpm {r['wpm']:5.1f} pause {r['max_pause']:.2f} "
              f"({r['n_pause_gt_0.6']}>{0.6}/{breaks} br) LUFS {r['lufs']:.1f} peak {r['peak']}", flush=True)

    f0s = np.array([r["f0"] for r in rows])
    med_f0 = float(np.nanmedian(f0s))
    med_wpm = float(np.median([r["wpm"] for r in rows]))
    med_spc = float(np.median([r["s_per_char"] for r in rows]))
    for r in rows:
        fl = []
        if not (0.85 * med_f0 <= r["f0"] <= 1.15 * med_f0):
            fl.append(f"F0 {r['f0']} vs median {med_f0:.1f}")
        if not (0.7 * med_wpm <= r["wpm"] <= 1.3 * med_wpm):
            fl.append(f"wpm {r['wpm']} vs median {med_wpm:.1f}")
        if not (0.7 * med_spc <= r["s_per_char"] <= 1.3 * med_spc):
            fl.append(f"s/char {r['s_per_char']} vs median {med_spc:.4f}")
        if r["clipped"]:
            fl.append(f"{r['clipped']} clipped samples")
        if r["n_pause_gt_0.6"] > r["internal_breaks"]:
            fl.append(f"{r['n_pause_gt_0.6']} pauses > 0.6 s (max {r['max_pause']}) but {r['internal_breaks']} breaks")
        if abs(r["lufs"] + 16) > 1.5:
            fl.append(f"LUFS {r['lufs']}")
        r["flags"] = fl
    by_wpm = sorted(rows, key=lambda r: r["wpm"])
    rep = {"n": len(rows), "f0_median": round(med_f0, 1), "f0_min": float(np.nanmin(f0s)), "f0_max": float(np.nanmax(f0s)),
           "f0_band": [round(0.85 * med_f0, 1), round(1.15 * med_f0, 1)], "wpm_median": round(med_wpm, 1),
           "slowest3": [(r["id"], r["wpm"]) for r in by_wpm[:3]], "fastest3": [(r["id"], r["wpm"]) for r in by_wpm[-3:]],
           "lufs_range": [min(r["lufs"] for r in rows), max(r["lufs"] for r in rows)],
           "flagged": {r["id"]: r["flags"] for r in rows if r["flags"]}, "lines": rows}
    if a.ref:
        w, sr = sf.read(a.ref, dtype="float32")
        rep["ref_f0"] = round(f0_median(w if w.ndim == 1 else w.mean(1), sr)[0], 1)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nF0 median {med_f0:.1f} Hz (band {rep['f0_band']}), min {rep['f0_min']:.1f}, max {rep['f0_max']:.1f}"
          + (f"; reference {rep['ref_f0']} Hz" if a.ref else ""))
    print(f"wpm median {med_wpm:.1f}; slowest {rep['slowest3']}; fastest {rep['fastest3']}")
    print(f"LUFS range {rep['lufs_range']}")
    print(f"flagged {len(rep['flagged'])}:")
    for k, v in rep["flagged"].items():
        print(f"  {k}: {'; '.join(v)}")


if __name__ == "__main__":
    main()
