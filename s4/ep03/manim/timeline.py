"""Narration timeline (no Manim dependency, so render.py can use it from any Python).

Segment N covers absolute track time [seg_start(N), seg_end(N)):
  seg_start(first segment) = 0
  seg_start(N)             = start of the first sentence of N
  seg_end(N)               = seg_start(N+1); last segment: last sentence end + SEG_TAIL
Boundaries are rounded to whole frames on the absolute track, so segment
videos concatenate without drift.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE.parent / "audio"
SEG_TAIL = 12.0      # seconds kept after the very last sentence of the episode (source card holds here; 2026-12-02: 6 -> 12 so a <= 40-word card is readable)


def load_timings(path: str | os.PathLike | None = None):
    """Return the narration timeline as a list of dicts (absolute seconds).

    Order of precedence: explicit ``path`` -> env SEG_TIMINGS -> ../audio/timings.json
    (real voice-over) -> ../audio/timings.est.json (estimate from est_timings_en.py).
    Rows lacking "seg" get it from the id prefix ("s4_03" -> 4).
    """
    candidates = [path, os.environ.get("SEG_TIMINGS"),
                  AUDIO_DIR / "timings.json", AUDIO_DIR / "timings.est.json"]
    for c in candidates:
        if c and Path(c).is_file():
            rows = json.loads(Path(c).read_text(encoding="utf-8"))
            for r in rows:
                r.setdefault("seg", int(r["id"][1:].split("_")[0]))
                r.setdefault("dur", r["end"] - r["start"])
            rows.sort(key=lambda r: r["start"])
            load_timings.source = str(c)
            return rows
    raise FileNotFoundError("no timings.json / timings.est.json; run est_timings_en.py first")


class Timeline:
    def __init__(self, rows, fps):
        self.rows, self.fps = rows, fps
        self.by_id = {r["id"]: r for r in rows}
        self.segs = sorted({r["seg"] for r in rows})

    def seg_rows(self, seg):
        return [r for r in self.rows if r["seg"] == seg]

    def seg_start(self, seg):
        return 0.0 if seg == self.segs[0] else self.seg_rows(seg)[0]["start"]

    def seg_end(self, seg):
        later = [s for s in self.segs if s > seg]
        if later:
            return self.seg_rows(later[0])[0]["start"]
        return self.seg_rows(seg)[-1]["end"] + SEG_TAIL

    def frame(self, t_abs):
        return int(round(t_abs * self.fps))

    def seg_frames(self, seg):
        return self.frame(self.seg_end(seg)) - self.frame(self.seg_start(seg))

    def next_start(self, sid):
        """Absolute start of the sentence after ``sid`` (or the segment end)."""
        r = self.by_id[sid]
        i = self.rows.index(r)
        if i + 1 < len(self.rows) and self.rows[i + 1]["seg"] == r["seg"]:
            return self.rows[i + 1]["start"]
        return self.seg_end(r["seg"])
