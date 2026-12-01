"""Build an *estimated* narration timeline from script.json.

    python est_timings.py            -> writes ../audio/timings.est.json

Rules (until the real voice-over replaces it with ../audio/timings.json):
  * spoken text = "say" if present, else "zh"
  * length = spoken chars / 4.8 chars per second
      - each CJK character / digit counts 1
      - each English word (run of Latin letters) counts 2
      - punctuation and spaces count 0
  * any sentence that still contains a __PLACEHOLDER__ gets 6 s
  * 0.35 s gap between sentences, LEAD_IN s of silence before the first one
Output format (absolute seconds on the whole-episode track):
  [{"id", "seg", "start", "end", "dur", "zh"}, ...]
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "script.json"
OUT = HERE.parent / "audio" / "timings.est.json"

CHARS_PER_SEC = 4.8
GAP = 0.35
LEAD_IN = 0.5
PLACEHOLDER_SEC = 6.0

_PLACEHOLDER = re.compile(r"__[A-Z0-9_]+__")
_WORD = re.compile(r"[A-Za-z]+")
_CJK_OR_DIGIT = re.compile(r"[㐀-鿿豈-﫿0-9]")


def spoken_units(text: str) -> int:
    words = _WORD.findall(text)
    rest = _WORD.sub(" ", text)
    return 2 * len(words) + len(_CJK_OR_DIGIT.findall(rest))


def build(script):
    out, t = [], LEAD_IN
    for row in script:
        spoken = row.get("say") or row["zh"]
        if _PLACEHOLDER.search(spoken):
            dur = PLACEHOLDER_SEC
        else:
            dur = spoken_units(spoken) / CHARS_PER_SEC
        dur = round(dur, 3)
        out.append({
            "id": row["id"],
            "seg": row["seg"],
            "start": round(t, 3),
            "end": round(t + dur, 3),
            "dur": dur,
            "zh": row["zh"],
        })
        t += dur + GAP
    return out


def main():
    script = json.loads(SCRIPT.read_text(encoding="utf-8"))
    rows = build(script)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"wrote {OUT} : {len(rows)} sentences, track ends at {rows[-1]['end']:.2f} s")
    for seg in sorted({r["seg"] for r in rows}):
        rs = [r for r in rows if r["seg"] == seg]
        print(f"  seg {seg}: {rs[0]['start']:7.2f} .. {rs[-1]['end']:7.2f}  ({len(rs)} sentences)")


if __name__ == "__main__":
    main()
