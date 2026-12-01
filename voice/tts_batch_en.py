"""Batch English narration with Kokoro-82M.

  .venv-kokoro/Scripts/python tts_batch_en.py --script ../s4/ep01/script.json --out en/test_ep01 \
      [--voice af_heart] [--speed 1.0] [--gap 0.35] [--only id1,id2] [--force]

Script json: [{"id": "s1_01", "seg": 1, "en": "...", "say_en": "optional TTS-only spelling"}]
Outputs in --out (same contract as tts_batch.py):
  <id>.wav        48 kHz mono, trimmed, ~-16 LUFS
  manifest.json   per-line spoken text, hash, voice, speed, dur
  timings.json    [{"id","seg","start","end","dur","en"}] absolute seconds on narration.wav
  narration.wav   whole track (lines joined by --gap seconds of silence, no tail silence)
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")

SR = 48000
SRC_SR = 24000        # Kokoro native
TARGET_LUFS = -16.0
PAD = 0.05            # keep 50 ms of silence at each end after trimming

# Tiny fixed replacement table (regex -> spoken form), applied in order. Extend as needed.
# Everything else (numbers, symbols) is the script's say_en job.
REPLACE = {
    r"\bNeRF\b": "nerf",
    r"\b3D\b": "three D",
}


def spoken(it: dict) -> str:
    s = it.get("say_en") or it["en"]
    for pat, rep in REPLACE.items():
        s = re.sub(pat, rep, s)
    return s


def trim(wav: np.ndarray, sr: int) -> np.ndarray:
    thr = 10 ** (-45 / 20)
    idx = np.where(np.abs(wav) > thr)[0]
    if len(idx) == 0:
        return wav
    pad = int(PAD * sr)
    return wav[max(0, idx[0] - pad): min(len(wav), idx[-1] + 1 + pad)]


def measure_lufs(path: Path) -> float:
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
         "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    return float(json.loads(m.group())["input_i"])


def finalize(raw: np.ndarray, src_sr: int, out_path: Path):
    """trim -> resample 48k mono -> gain to -16 LUFS (peak <= -1 dBFS) -> write."""
    wav = raw.astype(np.float32)
    if src_sr != SR:  # no librosa/scipy in the kokoro venv: resample with ffmpeg (swr)
        t_in, t_out = out_path.with_suffix(".rs_in.wav"), out_path.with_suffix(".rs_out.wav")
        sf.write(t_in, wav, src_sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(t_in),
                        "-ar", str(SR), "-ac", "1", "-c:a", "pcm_f32le", str(t_out)], check=True)
        wav, sr2 = sf.read(t_out, dtype="float32")
        assert sr2 == SR
        t_in.unlink()
        t_out.unlink()
    wav = trim(wav, SR)
    tmp = out_path.with_suffix(".tmp.wav")
    sf.write(tmp, wav, SR, subtype="FLOAT")
    lufs = measure_lufs(tmp)
    # TTS speech is peaky, so a plain peak-capped gain undershoots -16 LUFS: apply the full gain,
    # then catch peaks with a limiter (-1 dBFS), then trim any residual with one more pass.
    gain_db = TARGET_LUFS - lufs
    lim = out_path.with_suffix(".lim.wav")
    for _ in range(2):
        sf.write(tmp, (wav * 10 ** (gain_db / 20)).astype(np.float32), SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(tmp), "-af",
                        "alimiter=limit=0.891:attack=2:release=50:level=disabled", "-c:a", "pcm_f32le", str(lim)],
                       check=True)
        out_w, _sr = sf.read(lim, dtype="float32")
        got = measure_lufs(lim)
        if abs(got - TARGET_LUFS) < 0.3:
            break
        gain_db += TARGET_LUFS - got
    tmp.unlink()
    lim.unlink()
    wav = np.clip(out_w, -1.0, 1.0)
    sf.write(out_path, wav, SR, subtype="PCM_16")
    return len(wav) / SR, lufs, gain_db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=0.35)
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    items = json.loads(Path(a.script).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    only = {x for x in a.only.split(",") if x}

    def key(it):
        return hashlib.sha1(f"{spoken(it)}|{a.voice}|{a.speed}".encode("utf-8")).hexdigest()[:16]

    todo = []
    for it in items:
        m = manifest.get(it["id"])
        fresh = bool(m) and m.get("hash") == key(it) and (out / f"{it['id']}.wav").exists()
        if a.force or it["id"] in only or not fresh:
            todo.append(it)
    done = {it["id"] for it in todo}
    skipped = [it["id"] for it in items if it["id"] not in done]
    print(f"skipped {len(skipped)} unchanged lines; regenerating {len(todo)}")

    if todo:
        import torch
        from kokoro import KPipeline
        t0 = time.time()
        pipe = KPipeline(lang_code=a.voice[0], repo_id="hexgrad/Kokoro-82M", device="cuda")
        pipe.load_voice(a.voice)
        print(f"pipeline loaded {time.time() - t0:.1f}s")
        gen_t = aud_t = 0.0
        for it in todo:
            text = spoken(it)
            t = time.time()
            chunks = []
            for _gs, _ps, audio in pipe(text, voice=a.voice, speed=a.speed, split_pattern=None):
                chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
            raw = np.concatenate(chunks)
            gen_t += time.time() - t
            aud_t += len(raw) / SRC_SR
            dur, lufs, gain = finalize(raw, SRC_SR, out / f"{it['id']}.wav")
            manifest[it["id"]] = {"hash": key(it), "spoken": text, "voice": a.voice, "speed": a.speed,
                                  "dur": round(dur, 3), "lufs_in": round(lufs, 2), "gain_db": round(float(gain), 2)}
            mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {it['id']} {dur:.2f}s  {text[:70]}")
        print(f"RTF {gen_t / max(aud_t, 1e-9):.3f}  gen {gen_t:.1f}s audio {aud_t:.1f}s")

    # ---- merge + timings (lengths from real sample counts)
    parts, timings, pos = [], [], 0
    gap_n = int(round(a.gap * SR))
    for i, it in enumerate(items):
        w, sr = sf.read(out / f"{it['id']}.wav", dtype="float32")
        assert sr == SR and w.ndim == 1
        timings.append({"id": it["id"], "seg": it.get("seg"), "start": round(pos / SR, 4),
                        "end": round((pos + len(w)) / SR, 4), "dur": round(len(w) / SR, 4), "en": it["en"]})
        parts.append(w)
        pos += len(w)
        if i < len(items) - 1:
            parts.append(np.zeros(gap_n, dtype=np.float32))
            pos += gap_n
    sf.write(out / "narration.wav", np.concatenate(parts), SR, subtype="PCM_16")
    (out / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- summary
    durs = [t["dur"] for t in timings]
    words = sum(len(re.findall(r"[A-Za-z0-9']+", spoken(it))) for it in items)
    print(f"\nTOTAL {pos / SR:.2f}s (last end {timings[-1]['end']:.3f}s); regenerated {len(todo)} lines")
    seen = {}
    for t in timings:
        seen.setdefault(t["seg"], t["start"])
    print("seg starts: " + ", ".join(f"seg{k}={v:.2f}s" for k, v in seen.items()))
    lo = min(timings, key=lambda t: t["dur"])
    hi = max(timings, key=lambda t: t["dur"])
    print(f"line dur min {lo['dur']:.2f}s ({lo['id']}), max {hi['dur']:.2f}s ({hi['id']})")
    print(f"speech-only {words / (sum(durs) / 60):.0f} wpm; incl. gaps {words / (pos / SR / 60):.0f} wpm ({words} words)")


if __name__ == "__main__":
    main()
