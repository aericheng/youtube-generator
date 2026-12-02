"""Estimated timeline from the DRAFT script (until script.json and the real audio/timings.json exist).

  python est_timings_draft.py   ->  ../audio/timings.est.json
Uses say_en when present, else en; each {{placeholder}} counts as 15 characters.
Rate: ~15 characters of English per second, 0.35 s between lines (same gap as tts_batch).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPS, GAP, MIN_DUR = 15.0, 0.35, 1.2

src = ROOT / "script.json"
if not src.exists():
    src = ROOT / "script.draft.json"
script = json.loads(src.read_text(encoding="utf-8"))
t, out = 0.0, []
for s in script:
    text = re.sub(r"\{\{.*?\}\}", "x" * 15, s.get("say_en") or s["en"])
    dur = round(max(MIN_DUR, len(text) / CPS), 3)
    out.append({"id": s["id"], "seg": s["seg"], "start": round(t, 3), "end": round(t + dur, 3), "dur": dur,
                "en": s["en"]})
    t += dur + GAP
p = ROOT / "audio" / "timings.est.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
print("source", src.name, "wrote", p, "lines", len(out), "total", round(t, 1), "s")
