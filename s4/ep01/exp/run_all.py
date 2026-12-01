"""Re-run everything:  hash unit test -> (poster) -> lr search -> A -> B -> C1 -> C2 -> C3 -> levels
-> summary.md.

    python run_all.py                       # default poster, 10 000 steps, batch 2^16, seeds 0 1 2
    python run_all.py --image my_photo.png  # any RGB image; N_max = width / 2 is derived from it
    python run_all.py --fresh               # delete the run cache first (full re-run from scratch)

Training runs are cached in <out>/_cache/runs/<config-hash>/ ; a re-run with identical settings
re-uses them (delete with --fresh).  Changing the image changes its sha256 and therefore every key.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import experiments  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    experiments.add_common_args(ap)
    ap.add_argument("--fresh", action="store_true", help="delete <out>/_cache before running")
    ap.add_argument("--stages", nargs="+", default=["lrsearch", "A", "B", "C1", "C2", "C3", "levels"])
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.fresh and os.path.isdir(os.path.join(out, "_cache")):
        shutil.rmtree(os.path.join(out, "_cache"))
    default_poster = os.path.join(HERE, "input", "poster.png")
    if os.path.abspath(a.image) == default_poster:
        subprocess.run([sys.executable, os.path.join(HERE, "make_poster.py"), "--out", default_poster], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "test_hash.py")], check=True, cwd=HERE)
    ctx = experiments.Ctx(a)
    ctx.log(f"=== run_all start {time.strftime('%Y-%m-%d %H:%M:%S')} image={ctx.image} steps={a.steps} "
            f"batch=2^{a.batch_log2} seeds={a.seeds} seeds_bc={a.seeds_bc}")
    t_all = time.time()
    for st in a.stages:
        t0 = time.time()
        experiments.STAGES[st](ctx)
        ctx.log(f"stage {st} took {time.time() - t0:.1f} s")
    ctx.log(f"=== run_all total {time.time() - t_all:.1f} s")
    # image provenance
    with open(os.path.join(out, "image_source.md"), "w", encoding="utf-8") as f:
        f.write("# 實驗影像來源\n\n")
        f.write(f"- 檔案：`{ctx.image}`\n- 尺寸：{ctx.W} × {ctx.H}\n- sha256：`{ctx.image_sha}`\n")
        if os.path.abspath(a.image) == default_poster:
            f.write("- 來源：由 `make_poster.py` 用程式自行產生（固定種子），內容為自算的 Mandelbrot 碎形、"
                    "自寫的英文字（字型：Windows 內建微軟正黑體 `msjh.ttc` 的拉丁字形；2026-11-26 前的中英混排版存於 "
                    "`../zh_version/exp/`）、zone plate 同心圓與條紋、"
                    "平滑漸層與幾何色塊；不含任何商標、人像或他人作品。\n")
        else:
            f.write("- 來源：（請填寫拍攝者／授權）\n")
    subprocess.run([sys.executable, os.path.join(HERE, "summarize.py"), "--out", out], check=True)


if __name__ == "__main__":
    main()
