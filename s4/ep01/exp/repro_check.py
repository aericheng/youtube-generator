"""Reproducibility check: train hash T=2^14, seed 0, 500 steps twice from scratch (cache bypassed)
and compare the final full-image PSNR.  Writes repro_check.json next to this file (or --out).

    python repro_check.py [--image ...] [--steps 500]
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiments  # noqa: E402
import ngp  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    experiments.add_common_args(ap)
    ap.set_defaults(steps=500)
    a = ap.parse_args()
    ctx = experiments.Ctx(a)
    cache = os.path.join(ctx.out, "_cache", "repro")
    cfg = dict(name="hash_T14", kind="hash", log2T=14, F=2, depth=2, width=64, Ns=ctx.Ns)
    res = []
    for i in range(2):
        shutil.rmtree(cache, ignore_errors=True)
        r = ngp.train_run(cfg, ctx.train_spec(0, experiments.HASH_LR), ctx.img, ctx.Ns, cache, force=True,
                          log=ctx.log)
        res.append(r["final_psnr_db"])
    shutil.rmtree(cache, ignore_errors=True)
    out = dict(config="hash T=2^14, seed 0, %d steps, batch 2^%d" % (a.steps, a.batch_log2),
               run1_psnr_db=res[0], run2_psnr_db=res[1], abs_diff_db=abs(res[0] - res[1]),
               pass_lt_0_05_db=abs(res[0] - res[1]) < 0.05, env=ngp.env_info())
    experiments.write_json(os.path.join(ctx.out, "repro_check.json"), out)
    print(out)
