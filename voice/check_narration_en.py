"""ASR round-trip check for the English narration (report only, never regenerates audio).

  .venv-voxcpm/Scripts/python check_narration_en.py --script ../s4/ep01/script.json \
      --audio en/test_ep01 --out en/test_ep01/asr_report.json [--only id1,id2]

Transcribes <audio>/<id>.wav with Breeze-ASR-25 (language="en") and compares against the
display text `en` (not say_en) after normalising both sides (numbers, units, acronyms...).
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORD_IRR = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
           "nine": "ninth", "twelve": "twelfth"}


def n2w(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + n2w(n % 100))
    if n < 1_000_000:
        return n2w(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + n2w(n % 1000))
    if n < 1_000_000_000:
        return n2w(n // 1_000_000) + " million" + ("" if n % 1_000_000 == 0 else " " + n2w(n % 1_000_000))
    return " ".join(ONES[int(c)] for c in str(n))


def ordinal(n: int) -> str:
    w = n2w(n).split(" ")
    last = w[-1]
    if last in ORD_IRR:
        last = ORD_IRR[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    elif last.endswith("t") and last not in ("eight",):
        last += "h"
    else:
        last += "th"
    return " ".join(w[:-1] + [last])


def digits(s: str) -> str:
    return " ".join(ONES[int(c)] for c in s)


# Ordered, extendable rules applied on the lower-cased string BEFORE number expansion.
# (pattern, replacement) pairs; replacement may be a callable.
PRE_RULES = [
    (r"(\d),(\d{3})", r"\1\2"),                                            # 1,024 -> 1024
    (r"\b(\d{1,2}):(\d{2})\b", lambda m: f"{n2w(int(m[1]))} {n2w(int(m[2])) if m[2] != '00' else ''}"),  # 12:45
    (r"(\d+(?:\.\d+)?)\s*%", r"\1 percent"),
    (r"(\d)\.0(?!\d)", r"\1"),                                             # 31.0 ~ 31 (ASR drops the .0)
    (r"(\d+(?:\.\d+)?)\s*[x×](?![a-z0-9])", r"\1 times"),             # 8x / 8×
    (r"\s[x×]\s", " times "),
    (r"\bdb\b", "decibels"),
    (r"\bdecibel\b", "decibels"),
    (r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: ordinal(int(m[1]))),
    (r"\b2d\b", "two d"),
    (r"\b3d\b", "three d"),
]
# Rules applied AFTER number expansion (spoken forms).
POST_RULES = [
    (r"\bm l p\b", "mlp"),
    (r"\bp s n r\b", "psnr"),
    (r"\bx o r\b", "xor"),
    (r"\bn g p\b", "ngp"),
    (r"\b(two|three) d\b", r"\1d"),          # canonical: twod / threed
    (r"\bmulti resolution\b", "multiresolution"),
    (r"\bmegabytes?\b", "megabytes"),
    (r"\bper cent\b", "percent"),
    (r"\bone half\b", "a half"),
    (r"\binstant ngp(?=s?\b)", "instantngp"),
    (r"\bspeed ups\b", "speedups"),
    (r"\bcourse\b", "coarse"),            # homophone
]


def norm(s: str) -> list:
    s = s.lower().replace("–", " ").replace("—", " ")
    s = re.sub(r"(?<=\d)-(?=\d)", " ", s)
    s = re.sub(r"\b([a-z])-(?=[a-z]\b)", r"\1 ", s)                        # 3-D handled below
    s = s.replace("-", " ")
    for pat, rep in PRE_RULES:
        s = re.sub(pat, rep, s)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: n2w(int(m[1])) + " point " + digits(m[2]), s)
    s = re.sub(r"\d+", lambda m: n2w(int(m[0])), s)
    s = s.replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pat, rep in POST_RULES:
        s = re.sub(pat, rep, s)
    return s.split()


def wer(ref, hyp):
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


def diff_words(ref, hyp):
    sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            out.append({"op": tag, "ref": " ".join(ref[i1:i2]), "hyp": " ".join(hyp[j1:j2])})
    return out


# term -> (regex on the ORIGINAL ref text, normalised target word(s) searched in the space-stripped hyp)
TERMS = {
    "Instant-NGP": (r"instant-ngp", "instantngp"),
    "NeRF": (r"\bnerf\b", "nerf"),
    "MLP": (r"\bmlp\b", "mlp"),
    "PSNR": (r"\bpsnr\b", "psnr"),
    "XOR": (r"\bxor\b", "xor"),
    "ACORN": (r"\bacorn\b", "acorn"),
    "hash": (r"\bhash", "hash"),
    "bilinear": (r"\bbilinear", "bilinear"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    import librosa
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    items = json.loads(Path(a.script).read_text(encoding="utf-8"))
    only = {x for x in a.only.split(",") if x}
    if only:
        items = [it for it in items if it["id"] in only]
    audio_dir = Path(a.audio)

    mid = "MediaTek-Research/Breeze-ASR-25"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, torch_dtype=dtype, low_cpu_mem_usage=True).to("cuda")
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                   feature_extractor=proc.feature_extractor, torch_dtype=dtype, device="cuda")

    rows, terms_all = [], {k: [] for k in TERMS}
    for it in items:
        wav, _ = librosa.load(audio_dir / f"{it['id']}.wav", sr=16000, mono=True)
        hyp = asr({"raw": wav, "sampling_rate": 16000},
                  generate_kwargs={"language": "en", "task": "transcribe"})["text"].strip()
        rw, hw = norm(it["en"]), norm(hyp)
        w = wer(rw, hw)
        hj = "".join(hw)
        terms = {}
        for name, (pat, target) in TERMS.items():
            if re.search(pat, it["en"], re.I):
                ok = target in hj
                terms[name] = ok
                terms_all[name].append({"id": it["id"], "heard": ok})
        rows.append({"id": it["id"], "ref": it["en"], "say_en": it.get("say_en"), "hyp": hyp,
                     "wer": round(w, 4), "diff": diff_words(rw, hw), "terms": terms})
        print(f"{it['id']} WER {w:.3f}  {hyp[:90]}", flush=True)

    total_ref = sum(len(norm(it["en"])) for it in items)
    total_err = sum(r["wer"] * len(norm(r["ref"])) for r in rows)
    bad = [r for r in rows if r["wer"] > 0]
    report = {"overall_wer": round(total_err / max(total_ref, 1), 4), "n": len(rows), "n_nonzero": len(bad),
              "nonzero": [{"id": r["id"], "wer": r["wer"], "diff": r["diff"]} for r in bad],
              "terms": terms_all, "lines": rows}
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\nOverall WER {report['overall_wer']:.4f}; {len(bad)}/{len(rows)} lines with WER > 0")
    for r in bad:
        d = "; ".join(f"[{x['ref']}] -> [{x['hyp']}]" for x in r["diff"])
        print(f"  {r['id']} WER {r['wer']:.3f}: {d}")
    print("Terms:")
    for k, v in terms_all.items():
        if v:
            miss = [x["id"] for x in v if not x["heard"]]
            print(f"  {k}: {len(v) - len(miss)}/{len(v)} heard; missed in {miss or '-'}")


if __name__ == "__main__":
    main()
