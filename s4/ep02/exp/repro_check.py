"""Re-train hash_T19 seed 0 for the first 2000 steps and compare with experiment A's record (A/curves.csv).

Determinism is off (atomic index_add_ in the hash-table backward), so two runs with the same seed differ a
little; this measures by how much.  Output: repro_check.json (and the run in repro/runs/).

    python repro_check.py [--fresh]
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiments as E  # noqa: E402
import nerf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    ctx = E.Ctx(a.out, fresh=a.fresh)
    steps = 2000
    tr = dict(E.TR_HASH, seed=0, steps=steps, final_eval_s512=False)
    res = ctx.run("repro", "hash_T19_s0_2000", E.HASH, tr, range(500, steps + 1, 500))
    with open(os.path.join(ctx.out, "A", "curves.csv"), encoding="utf-8") as f:
        orig = {int(r["step"]): r for r in csv.DictReader(f) if r["method"] == "hash_T19" and r["seed"] == "0"}
    a_meta = json.load(open(os.path.join(ctx.out, "A", "meta.json"), encoding="utf-8"))
    rows = []
    for ev in res["evals"]:
        o = orig[ev["step"]]
        rows.append(dict(step=ev["step"], psnr_orig=float(o["psnr_db"]), psnr_rerun=ev["psnr_mean"],
                         psnr_diff_db=ev["psnr_mean"] - float(o["psnr_db"]),
                         exp_signed_orig=float(o["exp_signed_med"]), exp_signed_rerun=ev["exp_signed_med"],
                         med_signed_orig=float(o["med_signed_med"]), med_signed_rerun=ev["med_signed_med"],
                         med_abs_med_orig=float(o["med_abs_med"]), med_abs_med_rerun=ev["med_abs_med"]))
    d = [abs(r["psnr_diff_db"]) for r in rows]
    out = dict(config=f"hash_T19, seed 0, first {steps} steps, 4096 rays x 128 samples, bf16, evaluation every 500 steps",
               original_run="A/runs/hash_T19_s0", original_code_sha256=a_meta["runs"]["hash_T19_s0"]["code_sha256"],
               rerun="repro/runs/hash_T19_s0_2000", rerun_code_sha256=res.get("code_sha256"),
               deterministic_algorithms=False, rows=rows, max_abs_psnr_diff_db=max(d), mean_abs_psnr_diff_db=sum(d) / len(d),
               max_abs_exp_signed_diff=max(abs(r["exp_signed_rerun"] - r["exp_signed_orig"]) for r in rows),
               max_abs_med_signed_diff=max(abs(r["med_signed_rerun"] - r["med_signed_orig"]) for r in rows),
               env=nerf.env_info())
    with open(os.path.join(ctx.out, "repro_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "env")}, indent=1))


if __name__ == "__main__":
    main()
