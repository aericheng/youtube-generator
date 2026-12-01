"""Batch English narration with VoxCPM2, every line cloned from ONE fixed reference recording.

  .venv-voxcpm/Scripts/python tts_batch_en_vox.py --script ../s4/ep01/script.json --out ../s4/ep01/audio_voxD \
      [--ref ref/en_voice_D.wav] [--ref-text ref/en_voice_D.txt] [--clone ref|ref+prompt] \
      [--seed 31] [--gap 0.35] [--only id1,id2] [--set-seed id=seed,...] [--force]

Voice: label D of the English audition (en/samples/labels.json): VoxCPM2 Voice Design, seed 31,
"A deep, low-pitched adult male voice, ...". Its first audition sentence (en/raw/vox_m2/s01.wav,
7.68 s) is frozen as ref/en_voice_D.wav + ref/en_voice_D.txt and used for every line of every episode.
No line is ever used as the reference of the next one (that drifts).

--clone ref+prompt  (default) reference_wav_path + the same file as prompt_wav_path with prompt_text = its
                    transcript (continuation mode). Whole-episode A/B on S4E01 (2026-11-26, seeds 32-102):
                    median F0 86.8-118.9 Hz across 71 lines, 5 outside +-15 %, ASR 3 lines WER > 0.
--clone ref         reference_wav_path only (what the audition sentences 2-6 of D used):
                    F0 81.9-128.6 Hz, 13 lines outside +-15 %, ASR 4 lines WER > 0.

Seeds: line i (1-based, script order) uses --seed + i, unless <out>/seed_overrides.json maps its id
to another seed. --set-seed id=seed writes that file (and so regenerates the line).

Outputs in --out (same contract as tts_batch_en.py):
  <id>.wav            48 kHz mono, trimmed, ~-16 LUFS
  manifest.json       per line: spoken text + hash, seed, ref sha256, clone mode, dur, loudness
  timings.json        [{"id","seg","start","end","dur","en"}] absolute seconds on narration.wav
  narration.wav       whole track (lines joined by --gap seconds of silence, no tail silence)
  seed_overrides.json optional {id: seed}
  _cache/             every finalized take, keyed by its hash, so switching back to an earlier seed is free
"""
import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tts_batch_en import SR, finalize  # noqa: E402  (trim -> 48k mono -> -16 LUFS, limiter at -1 dBFS)

sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_REF = HERE / "ref" / "en_voice_D.wav"
DEFAULT_REF_TEXT = HERE / "ref" / "en_voice_D.txt"
CFG, STEPS = 2.0, 10   # same as the D audition

# VoxCPM2-only respellings (regex -> spoken form), applied in order on top of say_en/en.
# Only to get the pronunciation right, never to change the content. Extend as needed.
REPLACE = [
    (r"\bmultiresolution\b", "multi-resolution"),   # audition: "multi-er/air solution" without the hyphen
    (r"\bNeRF\b", "nerf"),                          # one word, not letters
    (r"\b3D\b", "three D"),
    (r"\b2D\b", "two D"),
    (r"(\d)\s*×", r"\1 times"),                     # normalizer leaves "eight×"
]


def spoken(it: dict) -> str:
    s = it.get("say_en") or it["en"]
    for pat, rep in REPLACE:
        s = re.sub(pat, rep, s)
    return s


def set_seed(s: int):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument("--ref-text", default=str(DEFAULT_REF_TEXT), help="transcript of --ref: a .txt path or the text itself")
    ap.add_argument("--clone", choices=["ref", "ref+prompt"], default="ref+prompt")
    ap.add_argument("--seed", type=int, default=31, help="base seed; line i uses seed + i")
    ap.add_argument("--gap", type=float, default=0.35)
    ap.add_argument("--only", default="")
    ap.add_argument("--set-seed", default="", help="id=seed,id=seed -> stored in <out>/seed_overrides.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    items = json.loads(Path(a.script).read_text(encoding="utf-8"))
    ids = [it["id"] for it in items]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache"
    cache.mkdir(exist_ok=True)
    ref = Path(a.ref).resolve()
    rt = Path(a.ref_text) if len(a.ref_text) < 260 and Path(a.ref_text).is_file() else None
    ref_text = (rt.read_text(encoding="utf-8") if rt else a.ref_text).strip()
    ref_hash = sha256(ref)

    opath = out / "seed_overrides.json"
    overrides = json.loads(opath.read_text(encoding="utf-8")) if opath.exists() else {}
    for kv in [x for x in a.set_seed.split(",") if x]:
        k, v = kv.split("=")
        assert k in ids, f"unknown id {k}"
        overrides[k] = int(v)
    if a.set_seed:
        opath.write_text(json.dumps(overrides, indent=1), encoding="utf-8")

    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    only = {x for x in a.only.split(",") if x}
    assert only <= set(ids), f"unknown ids in --only: {only - set(ids)}"

    def seed_of(i, it):
        return int(overrides.get(it["id"], a.seed + i))

    def key(i, it):
        prompt = ref_text if a.clone == "ref+prompt" else ""
        s = f"{spoken(it)}|{seed_of(i, it)}|{ref_hash}|{a.clone}|{prompt}|cfg{CFG}|steps{STEPS}"
        return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]

    todo = []
    for i, it in enumerate(items, 1):
        m = manifest.get(it["id"])
        fresh = bool(m) and m.get("hash") == key(i, it) and (out / f"{it['id']}.wav").exists()
        if a.force or it["id"] in only or not fresh:
            todo.append((i, it))
    print(f"skipped {len(items) - len(todo)} unchanged lines; regenerating {len(todo)}", flush=True)

    model = None
    gen_t = aud_t = 0.0
    for i, it in todo:
        k, seed, text = key(i, it), seed_of(i, it), spoken(it)
        dst, cached = out / f"{it['id']}.wav", cache / f"{it['id']}__{k}.wav"
        cmeta = cached.with_suffix(".json")
        # cache only serves stale lines (e.g. a seed switched back); --only / --force always make a new take
        if cached.exists() and cmeta.exists() and not a.force and it["id"] not in only:
            shutil.copyfile(cached, dst)
            info = json.loads(cmeta.read_text(encoding="utf-8"))
            src = "cache"
        else:
            if model is None:
                import torch
                from voxcpm import VoxCPM
                t0 = time.time()
                model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
                assert model.tts_model.sample_rate == SR
                torch.cuda.reset_peak_memory_stats()
                print(f"model loaded {time.time() - t0:.1f}s; ref {ref.name} sha256 {ref_hash[:12]}; clone={a.clone}",
                      flush=True)
            kw = {"reference_wav_path": str(ref)}
            if a.clone == "ref+prompt":
                kw.update(prompt_wav_path=str(ref), prompt_text=ref_text)
            set_seed(seed)
            t = time.time()
            raw = model.generate(text=text, cfg_value=CFG, inference_timesteps=STEPS, normalize=True, **kw)
            dt = time.time() - t
            gen_t += dt
            aud_t += len(raw) / SR
            dur, lufs, gain = finalize(np.asarray(raw, dtype=np.float32), SR, dst)
            info = {"raw_s": round(len(raw) / SR, 3), "gen_s": round(dt, 1), "lufs_in": round(lufs, 2),
                    "gain_db": round(float(gain), 2)}
            shutil.copyfile(dst, cached)
            cmeta.write_text(json.dumps(info), encoding="utf-8")
            src = f"gen {dt:.1f}s"
        dur = sf.info(dst).frames / SR
        manifest[it["id"]] = {"hash": k, "spoken": text,
                              "spoken_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest()[:16],
                              "seed": seed, "ref": ref.name, "ref_sha256": ref_hash, "clone": a.clone,
                              "cfg": CFG, "steps": STEPS, "dur": round(dur, 3), **info}
        mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {it['id']} seed {seed} {dur:.2f}s ({src})  {text[:70]}", flush=True)
    if aud_t:
        import torch
        print(f"RTF {gen_t / aud_t:.3f}  gen {gen_t:.1f}s audio {aud_t:.1f}s  "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)

    # drop manifest rows for ids no longer in the script
    for k in [k for k in manifest if k not in ids]:
        del manifest[k]
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- merge + timings (lengths from real sample counts)
    missing = [i for i in ids if not (out / f"{i}.wav").exists()]
    if missing:
        print(f"\n{len(missing)} lines not generated yet ({missing[0]} ...): narration.wav / timings.json not written")
        return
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
