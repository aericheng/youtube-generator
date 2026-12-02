"""Render one segment and copy it to ../out/.

    python render.py 4                 # 1920x1080 @ 30 fps -> ../out/seg4.mp4
    python render.py 4 --draft         # 854x480 @ 30 fps   -> ../out/seg4_draft.mp4
    python render.py 4 --timings X.json --draft   # use another timeline (env SEG_TIMINGS)

After rendering it prints the ffprobe size / fps / duration, the expected
segment length from the timeline, and the overrun log status.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "out"
MEDIA = Path("C:/Users/user/Videos/manim/s4e02")   # per-episode folder: seg*.py names repeat across episodes
FPS = 30


def expected_length(seg, fps=FPS):
    sys.path.insert(0, str(HERE))
    from timeline import Timeline, load_timings  # noqa: E402  (no Manim needed)
    tl = Timeline(load_timings(), fps)
    return tl.seg_frames(seg) / fps, tl.seg_end(seg) - tl.seg_start(seg)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg", type=int)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--timings", help="alternative timeline json (sets SEG_TIMINGS)")
    a = ap.parse_args()

    if a.timings:
        os.environ["SEG_TIMINGS"] = str(Path(a.timings).resolve())
    src = HERE / f"seg{a.seg}.py"
    scene = f"Seg{a.seg}"
    res = ["-r", "854,480"] if a.draft else ["-r", "1920,1080"]
    cmd = ["manim", "render", *res, "--fps", str(FPS), "--disable_caching",
           "--media_dir", str(MEDIA), str(src), scene]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)

    folder = "480p30" if a.draft else "1080p30"
    built = MEDIA / "videos" / src.stem / folder / f"{scene}.mp4"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / (f"seg{a.seg}_draft.mp4" if a.draft else f"seg{a.seg}.mp4")
    shutil.copy2(built, dst)

    info = probe(dst)
    st = info["streams"][0]
    dur = float(info["format"]["duration"])
    exp_frames, exp_exact = expected_length(a.seg)
    log = MEDIA / f"overrun_seg{a.seg}.log"
    log_state = "absent" if not log.exists() else (
        "EMPTY" if log.stat().st_size == 0 else "HAS OVERRUNS:\n" + log.read_text(encoding="utf-8"))
    print(f"\n-> {dst}")
    print(f"   {st['width']}x{st['height']}  r_frame_rate={st['r_frame_rate']}  "
          f"frames={st.get('nb_read_frames')}  duration={dur:.4f} s")
    print(f"   expected {exp_frames:.4f} s (frame-aligned), {exp_exact:.4f} s (exact)  "
          f"diff={dur - exp_exact:+.4f} s")
    print(f"   overrun log {log}: {log_state}")


if __name__ == "__main__":
    main()
