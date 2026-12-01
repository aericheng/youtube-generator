"""Batch narration with VoxCPM2 (fixed reference voice) + Breeze-ASR-25 round-trip check.

  .venv-voxcpm/Scripts/python tts_batch.py --script ep01.json --out ep01_audio [--only id1,id2] [--gap 0.35]

Script json: [{"id": "s01_01", "zh": "...", "say": "optional TTS-only spelling", "en": "..."}]
Outputs in --out: <id>.wav (48 kHz mono, ~-16 LUFS, trimmed), manifest.json, timings.json, narration.wav
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.stdout.reconfigure(encoding="utf-8")

SR = 48000
TARGET_LUFS = -16.0
PAD = 0.05            # keep 50 ms of silence at each end after trimming
CER_THRESHOLD = 0.12
MAX_TRIES = 3
BASE_SEED = 1000
HERE = Path(__file__).resolve().parent

DIG = "零一二三四五六七八九"


# ---------------------------------------------------------------- text metrics
def int_to_zh(n: int) -> str:
    if n < 10:
        return DIG[n]
    if n < 100:
        t, o = divmod(n, 10)
        return ("" if t == 1 else DIG[t]) + "十" + (DIG[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        s = DIG[h] + "百"
        if r == 0:
            return s
        if r < 10:
            return s + "零" + DIG[r]
        return s + int_to_zh(r)
    return "".join(DIG[int(c)] for c in str(n))


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in "LN")


def digit_variants(s: str):
    """Variants of an ASR transcript with arabic numbers spelled as Chinese."""
    s = unicodedata.normalize("NFKC", s)
    a = re.sub(r"\d+", lambda m: "".join(DIG[int(c)] for c in m.group()), s)
    b = re.sub(r"\d+", lambda m: int_to_zh(int(m.group())), s)
    return [s, a, b]


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r = norm_text(ref)
    if not r:
        return 0.0
    best = min(edit_distance(r, norm_text(v)) for v in digit_variants(hyp))
    return best / len(r)


def english_terms(text: str):
    return re.findall(r"[A-Za-z][A-Za-z\-]*", text)


def term_report(ref: str, hyp: str):
    h = norm_text(hyp)
    out = {}
    for t in english_terms(ref):
        out[t] = norm_text(t) in h
    return out


# ---------------------------------------------------------------- audio utils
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
    """trim -> resample 48k mono -> gain to -16 LUFS (peak-limited) -> write."""
    import librosa
    wav = raw.astype(np.float32)
    if src_sr != SR:
        wav = librosa.resample(wav, orig_sr=src_sr, target_sr=SR)
    wav = trim(wav, SR)
    tmp = out_path.with_suffix(".tmp.wav")
    sf.write(tmp, wav, SR, subtype="PCM_24")
    lufs = measure_lufs(tmp)
    tmp.unlink()
    gain_db = TARGET_LUFS - lufs
    peak = float(np.max(np.abs(wav)) + 1e-9)
    max_gain_db = -1.0 - 20 * np.log10(peak)  # keep peak <= -1 dBFS
    gain_db = min(gain_db, max_gain_db)
    wav = np.clip(wav * 10 ** (gain_db / 20), -1.0, 1.0)
    sf.write(out_path, wav, SR, subtype="PCM_16")
    return len(wav) / SR, lufs, gain_db


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=str(HERE / "ref" / "default.wav"))
    ap.add_argument("--only", default="")
    ap.add_argument("--gap", type=float, default=0.35)
    ap.add_argument("--cer-threshold", type=float, default=CER_THRESHOLD)
    ap.add_argument("--no-asr", action="store_true")
    a = ap.parse_args()

    items = json.loads(Path(a.script).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = Path(a.ref)
    ref_txt = ref.with_suffix(".txt")
    prompt_text = ref_txt.read_text(encoding="utf-8").strip()
    ref_hash = hashlib.sha1(ref.read_bytes() + prompt_text.encode("utf-8")).hexdigest()[:12]

    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    only = {x for x in a.only.split(",") if x}

    def spoken(it):
        return it.get("say") or it["zh"]

    def key(it):
        return hashlib.sha1((spoken(it) + "|" + ref_hash).encode("utf-8")).hexdigest()[:16]

    todo = []
    for it in items:
        m = manifest.get(it["id"])
        fresh = m and m.get("hash") == key(it) and (out / f"{it['id']}.wav").exists()
        if only:
            if it["id"] in only:
                todo.append(it)
            elif not fresh:
                todo.append(it)  # missing/changed lines are always (re)made
        elif not fresh:
            todo.append(it)
    for it in items:
        if it not in todo:
            print(f"skip {it['id']} (unchanged)")

    if todo:
        from voxcpm import VoxCPM
        t0 = time.time()
        tts = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
        tts_sr = tts.tts_model.sample_rate
        asr = None
        if not a.no_asr:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
            mid = "MediaTek-Research/Breeze-ASR-25"
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            proc = AutoProcessor.from_pretrained(mid)
            am = AutoModelForSpeechSeq2Seq.from_pretrained(mid, torch_dtype=dt, low_cpu_mem_usage=True).to("cuda")
            asr = pipeline("automatic-speech-recognition", model=am, tokenizer=proc.tokenizer,
                           feature_extractor=proc.feature_extractor, torch_dtype=dt, device="cuda")
        print(f"models loaded {time.time() - t0:.1f}s")
        import librosa

        torch.cuda.reset_peak_memory_stats()
        gen_time = audio_time = 0.0
        for it in todo:
            text = spoken(it)
            best = None
            for attempt in range(MAX_TRIES):
                seed = BASE_SEED + attempt
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                t = time.time()
                # same reference voice for every line: prompt (continuation) + reference cloning
                raw = tts.generate(text=text, prompt_wav_path=str(ref), prompt_text=prompt_text,
                                   reference_wav_path=str(ref), normalize=False)
                gen_time += time.time() - t
                audio_time += len(raw) / tts_sr
                hyp, err = "", 0.0
                if asr is not None:
                    a16 = librosa.resample(raw.astype(np.float32), orig_sr=tts_sr, target_sr=16000)
                    hyp = asr({"raw": a16, "sampling_rate": 16000},
                              generate_kwargs={"language": "zh", "task": "transcribe"})["text"].strip()
                    err = cer(it["zh"] if not it.get("say") else it["zh"], hyp)
                print(f"  {it['id']} try{attempt + 1} seed{seed} cer={err:.3f} asr={hyp}")
                if best is None or err < best["cer"]:
                    best = {"cer": err, "asr": hyp, "seed": seed, "raw": raw}
                if err <= a.cer_threshold:
                    break
            dur, lufs, gain = finalize(best["raw"], tts_sr, out / f"{it['id']}.wav")
            manifest[it["id"]] = {
                "hash": key(it), "zh": it["zh"], "say": it.get("say"), "seed": best["seed"],
                "cer": round(best["cer"], 4), "asr": best["asr"], "tries": attempt + 1,
                "terms": term_report(it["zh"], best["asr"]) if asr is not None else {},
                "dur": round(dur, 3), "lufs_in": round(lufs, 2), "gain_db": round(float(gain), 2),
            }
            mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"RTF {gen_time / max(audio_time, 1e-9):.2f}  gen {gen_time:.1f}s audio {audio_time:.1f}s  "
              f"peak VRAM (torch alloc) {peak:.1f} GB")

    # ---- merge + timings (lengths from real sample counts)
    parts, timings, pos = [], [], 0
    gap_n = int(round(a.gap * SR))
    for i, it in enumerate(items):
        w, sr = sf.read(out / f"{it['id']}.wav", dtype="float32")
        assert sr == SR and w.ndim == 1
        timings.append({"id": it["id"], "start": round(pos / SR, 4), "end": round((pos + len(w)) / SR, 4),
                        "dur": round(len(w) / SR, 4), "zh": it["zh"]})
        parts.append(w)
        pos += len(w)
        if i < len(items) - 1:
            parts.append(np.zeros(gap_n, dtype=np.float32))
            pos += gap_n
    sf.write(out / "narration.wav", np.concatenate(parts), SR, subtype="PCM_16")
    (out / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"narration.wav {pos / SR:.3f}s, last end {timings[-1]['end']:.3f}s")


if __name__ == "__main__":
    main()
