"""Round-trip check for the English audition: Breeze-ASR-25 (Whisper-large-v2 fine-tune) with
language="en", one call per sentence (raw/<src>/sNN.wav), compared against script_en.SENTENCES.

  ../.venv-voxcpm/Scripts/python check_asr_en.py            # all labels in samples/labels.json
Writes asr_report.json: per label WER, per-sentence hypothesis, key-term pass/fail.
"""
import json
import re
import sys
from pathlib import Path

import librosa
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from script_en import SENTENCES  # noqa: E402

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def n2w(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if 2000 <= n < 2100:  # years: 2022 -> twenty twenty two
        return "twenty " + (n2w(n - 2000) if n - 2000 >= 10 else "oh " + ONES[n - 2000])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + n2w(n % 100))
    return str(n)


def norm(s: str) -> list:
    s = s.lower().replace("-", " ")
    s = re.sub(r"(\d+)\.(\d+)", lambda m: n2w(int(m[1])) + " point " + " ".join(ONES[int(c)] for c in m[2]), s)
    s = re.sub(r"\b18th\b", "eighteenth", s)
    s = re.sub(r"\b(\d+)\b", lambda m: n2w(int(m[1])), s)
    s = s.replace("2.5", "two point five")
    s = re.sub(r"\bthree d\b|\b3d\b", "threed", s)
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    s = re.sub(r"\bmulti resolution\b", "multiresolution", s)  # spelling variant, not a misread
    return s.split()


def wer(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


# key terms: regex that must match the normalised (joined) hypothesis
TERMS = {
    "2022": r"twenty twenty two",
    "NVIDIA": r"nvidia|n video|envidia",
    "two and a half minutes": r"two and a half minutes",
    "36.9 hours": r"thirty six point nine hours",
    "multiresolution hash encoding": r"multiresolution hash encoding",
    "sixteen grids": r"sixteen grids",
    "two to the eighteenth": r"two to the eighteenth",
    "39.2 decibels": r"thirty nine point two decibels",
    "crisp": r"crisp",
    "3D": r"threed",
    "NeRF": r"\bnerf\b|\bnerve\b",  # nerve = audible near-miss, reported separately below
}


def main():
    labels = json.loads((HERE / "samples" / "labels.json").read_text(encoding="utf-8"))
    only = set(sys.argv[1:])
    mid = "MediaTek-Research/Breeze-ASR-25"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, torch_dtype=dtype, low_cpu_mem_usage=True).to("cuda")
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                   feature_extractor=proc.feature_extractor, torch_dtype=dtype, device="cuda")
    rp = HERE / "asr_report.json"
    report = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    for lab, info in labels.items():
        if only and lab not in only:
            continue
        src = HERE / "raw" / info["raw_dir"]
        hyps = []
        for i, _ in enumerate(SENTENCES, 1):
            audio, _ = librosa.load(src / f"s{i:02d}.wav", sr=16000, mono=True)
            out = asr({"raw": audio, "sampling_rate": 16000},
                      generate_kwargs={"language": "en", "task": "transcribe"})
            hyps.append(out["text"].strip())
        ref_w = norm(" ".join(SENTENCES))
        hyp_w = norm(" ".join(hyps))
        joined = " ".join(hyp_w)
        terms = {k: bool(re.search(v, joined)) for k, v in TERMS.items()}
        report[lab] = {"raw_dir": info["raw_dir"], "wer": round(wer(ref_w, hyp_w), 4),
                       "terms": terms, "nerf_heard_as_nerve": "nerve" in joined, "hyp": hyps}
        bad = [k for k, ok in terms.items() if not ok]
        print(f"{lab} ({info['raw_dir']}): WER {report[lab]['wer']:.3f}  missed terms: {bad or '-'}")
        for i, h in enumerate(hyps, 1):
            print(f"   s{i:02d}: {h}")
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
