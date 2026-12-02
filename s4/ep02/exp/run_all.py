"""Run the formal s4/ep02 experiments (SPEC.md) and rebuild summary.md.

    PY=../../../voice/.venv-voxcpm/Scripts/python.exe
    $PY run_all.py                          # everything; finished runs are re-used (cache = full run spec,
                                            # including the sha256 of nerf.py and scene.py)
    $PY run_all.py --only A                 # one experiment (comma separated: data,test,A,repro,C,B,D,hero,E,F,cshell,contact,summary)
    $PY run_all.py --only B --fresh         # re-run every run of B from scratch
    $PY run_all.py --only A --runs hash_T19_s0,freq_8x256_s1   # re-run just these runs, then rebuild A's CSVs

Stage order (when several are selected): data, test, A, repro, C, B, D, hero, E, F, cshell, contact, summary.
cshell = SPEC item 16 post-processing of the C2 slice (CPU; summarize.py also runs it).  C, D and F read
experiment A's runs (checkpoints / final evaluations), so A must have run first.
Every stage appends one line to PROGRESS.md; the log is run_log.txt.
"""
import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ORDER = ["data", "test", "A", "repro", "C", "B", "D", "hero", "E", "F", "cshell", "contact", "summary"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(ORDER))
    ap.add_argument("--fresh", action="store_true", help="ignore the cache of every run in the selected experiments")
    ap.add_argument("--runs", default="", help="comma-separated run names to re-run even if cached")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--smoke", action="store_true", help="tiny step counts, 2 seeds, 2 test views (code check only)")
    ap.add_argument("--data-from", default="", help="(smoke) folder holding data/ and data800/ to link instead of "
                                                    "rendering them again")
    a = ap.parse_args()
    import experiments as E  # noqa: E402
    only = [s for s in a.only.split(",") if s]
    bad = [s for s in only if s not in ORDER]
    assert not bad, f"unknown stage(s) {bad}; choose from {ORDER}"
    ctx = E.Ctx(a.out, smoke=a.smoke, fresh=a.fresh, force_runs=[r for r in a.runs.split(",") if r])
    if a.data_from:
        ctx.data = os.path.join(os.path.abspath(a.data_from), "data")
        ctx.data800 = os.path.join(os.path.abspath(a.data_from), "data800")
    ctx.log(f"=== run_all {' '.join(sys.argv[1:])}  code {E.nerf.code_hashes()}")
    prog = os.path.join(ctx.out, "PROGRESS.md")
    if not os.path.exists(prog):
        with open(prog, "w", encoding="utf-8") as f:
            f.write("# s4/ep02 正式實驗進度（run_all.py 自動追加；每行一個完成的 stage）\n\n"
                    "| stage | 完成時間 | 耗時 (s) | 關鍵數字 | 輸出 |\n|---|---|---|---|---|\n")
    failed = []
    for st in ORDER:
        if st not in only:
            continue
        t0 = time.time()
        ctx.log(f"--- stage {st} start")
        try:
            if st == "data":
                E.ensure_data(ctx)
                key, outp = "data/ + data800/ check passed", "data/, data800/"
            elif st == "test":
                import test_nerf
                r = test_nerf.main(os.path.join(ctx.out, "selftest.json"))
                key, outp = f"{r['n_passed']}/{r['n_checks']} checks passed", "selftest.json"
                assert r["all_passed"], "self tests failed"
            elif st == "repro":
                import subprocess
                subprocess.run([sys.executable, os.path.join(HERE, "repro_check.py"), "--out", ctx.out]
                               + (["--fresh"] if a.fresh else []), check=True)
                r = E.rjson(os.path.join(ctx.out, "repro_check.json"))
                key, outp = f"max |PSNR diff| {r['max_abs_psnr_diff_db']:.3f} dB", "repro_check.json"
            elif st == "cshell":
                import cshell
                rows, info = cshell.run(ctx.out)
                key = (f"step {rows[-1]['step']} shell_recall {rows[-1]['shell_recall']:.3f} interior_recall "
                       f"{rows[-1]['interior_recall']:.3f} precision {rows[-1]['precision']:.3f}")
                outp = "C/slice_shell_metrics.csv"
            elif st == "contact":
                import subprocess
                subprocess.run([sys.executable, os.path.join(HERE, "contact.py"), "--out", ctx.out], check=True)
                key, outp = "contact sheets", "C/contact.jpg, B/contact.jpg, hero/contact.jpg"
            elif st == "summary":
                import subprocess
                subprocess.run([sys.executable, os.path.join(HERE, "summarize.py"), "--out", ctx.out], check=True)
                key, outp = "summary.md rebuilt", "summary.md"
            else:
                key = E.STAGES[st](ctx)
                outp = f"{st}/"
        except Exception:
            ctx.log(f"!!! stage {st} failed:\n{traceback.format_exc()}")
            failed.append(st)
            continue
        dt = time.time() - t0
        ctx.log(f"--- stage {st} done in {dt:.0f} s: {key}")
        with open(prog, "a", encoding="utf-8") as f:
            f.write(f"| {st}{' (smoke)' if a.smoke else ''} | {time.strftime('%Y-%m-%d %H:%M:%S')} | {dt:.0f} | "
                    f"{str(key).replace('|', '/')} | {outp} |\n")
    if failed:
        ctx.log(f"=== failed stages: {failed}")
        sys.exit(1)
    ctx.log("=== run_all finished")


if __name__ == "__main__":
    main()
