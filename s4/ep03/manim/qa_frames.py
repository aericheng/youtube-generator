"""Extract QA frames for one segment (shared tool; do not copy it into scratch).

    python qa_frames.py 4                     # from ../out/seg4_draft.mp4 if present, else ../out/seg4.mp4
    python qa_frames.py 4 --video ../out/seg4.mp4 --prefix hd_
    python qa_frames.py 4 --mid 3             # plus 3 evenly spaced frames inside every sentence
    python qa_frames.py 4 --clean             # delete this prefix's old frames in ../qa/seg4/ first

For every sentence of the segment it writes two frames into ../qa/seg<N>/:
    <prefix><id>_a.png   1.5 s after the sentence starts
    <prefix><id>_b.png   0.5 s before the next sentence starts (or the segment end)
Times come from the same timeline the render used (SEG_TIMINGS / --timings ->
../audio/timings.json -> ../audio/timings.est.json), so re-run it after re-rendering.
No Manim dependency: any Python works.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from timeline import Timeline, load_timings

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "out"
QA = HERE.parent / "qa"
FPS = 30


def grab(video: Path, t: float, dst: Path) -> bool:
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t, 0):.3f}", "-i", str(video),
           "-frames:v", "1", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not dst.is_file():
        print(f"FAILED {dst.name} at {t:.2f}s: {r.stderr.strip()[:200]}")
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("seg", type=int)
    ap.add_argument("--video")
    ap.add_argument("--timings")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--mid", type=int, default=0, help="extra evenly spaced frames per sentence")
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()

    tl = Timeline(load_timings(a.timings), FPS)
    if a.video:
        video = Path(a.video)
    else:
        video = OUT / f"seg{a.seg}_draft.mp4"
        if not video.is_file():
            video = OUT / f"seg{a.seg}.mp4"
    if not video.is_file():
        print(f"no video: {video}")
        return 1
    dst_dir = QA / f"seg{a.seg}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if a.clean:
        for p in dst_dir.glob(f"{a.prefix}s{a.seg:02d}_*.png"):
            p.unlink()

    t0 = tl.frame(tl.seg_start(a.seg)) / FPS
    seg_len = tl.seg_frames(a.seg) / FPS
    print(f"video {video}  timings {load_timings.source}  segment length {seg_len:.3f} s")
    ok = True
    for r in tl.seg_rows(a.seg):
        start = r["start"] - t0
        end = tl.next_start(r["id"]) - t0
        shots = [("a", min(start + 1.5, end - 0.1)), ("b", end - 0.5)]
        for k in range(a.mid):
            shots.append((f"m{k + 1}", start + (end - start) * (k + 1) / (a.mid + 1)))
        for tag, t in shots:
            t = min(max(t, 0.0), seg_len - 1.0 / FPS)
            name = f"{a.prefix}{r['id']}_{tag}.png"
            ok &= grab(video, t, dst_dir / name)
            print(f"{name}  t={t:7.2f}s  (sentence {start:.2f}-{end:.2f})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
