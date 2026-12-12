"""Estimated timeline for the English narration (until the real audio/timings.json exists).

  python est_timings_en.py   ->  ../audio/timings.est.json
Text spoken = say_en when present, else en (say_en is the TTS reading); each {{placeholder}} counts as 15 characters.
Rate: ~15 characters of English per second, 0.35 s between lines (same gap as tts_batch), 1.2 s minimum per line.
Calibration: in ep02 the real narration was ~1.024x the estimate (sum of line durations 604.47 s vs 590.53 s est).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CPS, GAP, MIN_DUR = 15.0, 0.35, 1.2

script = json.loads((ROOT / "script.json").read_text(encoding="utf-8"))
t, out = 0.0, []
for s in script:
    text = re.sub(r"\{\{.*?\}\}", "x" * 15, s.get("say_en") or s["en"])
    dur = round(max(MIN_DUR, len(text) / CPS), 3)
    out.append({"id": s["id"], "seg": s["seg"], "start": round(t, 3), "end": round(t + dur, 3), "dur": dur,
                "en": s["en"]})
    t += dur + GAP
p = ROOT / "audio" / "timings.est.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
print("wrote", p, "lines", len(out), "total", round(t, 1), "s")
