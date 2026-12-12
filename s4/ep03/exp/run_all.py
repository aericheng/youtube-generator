"""Run the s4/ep03 experiments (SPEC.md) and rebuild summary.md / judgement.json.

    PY=../../../voice/.venv-voxcpm/Scripts/python.exe
    $PY run_all.py --stage A            # one stage (comma separated: data,test,D,A,B,C,hero,E,summary; "--only" is an alias)
    $PY run_all.py                      # all formal stages in SPEC order: data, test, D, A, B, C, hero, summary (E is optional: --stage E)
    $PY run_all.py --stage B --fresh    # ignore the run cache of the selected stages
    $PY run_all.py --stage A --runs a_single_S64_s0   # re-train just these runs, then rebuild A's CSVs
    $PY run_all.py --background --stage A,B,C,hero    # detached long run; stdout -> run_stdout.txt, progress -> PROGRESS.md
    $PY run_all.py --proto --steps 2500 # prototype (1 seed per variant, outputs in proto/, not used by the formal stages)
    $PY run_all.py --smoke --out smoke  # tiny code check (200 steps, 2 seeds, strided probes) in smoke/
    $PY run_all.py --stage amend --list # dry run, no GPU: every run of the SPEC-11 amendment with its cache key and cached / train
    $PY capped_run.py --stage amend     # SPEC 11 re-run (= B_amend,C_amend,summary), one process, GPU memory capped at 55 %

Every finished stage appends one line to PROGRESS.md (in --out); the log with every run's evaluations is run_log.txt.
Finished runs are re-used (cache key = full run spec + sha256 of scene.py, field.py, render3.py), so a crashed long run can be
restarted with the same command.  One GPU job at a time (timings are only comparable then).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ORDER = ["data", "test", "D", "A", "B", "C", "hero", "E", "B_amend", "C_amend", "summary"]
NOT_DEFAULT = ("E", "B_amend", "C_amend")      # optional / amendment stages: only when asked for
ALIASES = {"amend": ["B_amend", "C_amend", "summary"]}   # SPEC 11


def expand(stage_arg):
    out = []
    for s in stage_arg.split(","):
        out.extend(ALIASES.get(s, [s]) if s else [])
    return out


def preserve_originals(out):
    """SPEC 11.4: before the amended runs start, copy summary.md / judgement.json byte for byte to *.orig.* (never overwrite)."""
    for src, dst in (("summary.md", "summary.orig.md"), ("judgement.json", "judgement.orig.json")):
        s_, d_ = os.path.join(out, src), os.path.join(out, dst)
        if os.path.exists(d_):
            continue
        if not os.path.exists(s_):
            raise SystemExit(f"cannot start the amendment: {s_} is missing, so {dst} cannot be made")
        shutil.copyfile(s_, d_)
        h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert h(s_) == h(d_), f"copy {dst} differs from {src}"
        print(f"preserved {src} -> {dst} (sha256 {h(d_)[:16]}...)")


def list_runs(E, ctx, stages):
    """--list: no training, no GPU.  One line per run: stage, label, run name, cache key digest, cached / TRAIN."""
    groups = E.spec_groups(ctx)
    seen, n_train, n_cached = {}, 0, 0
    for st in stages:
        if st not in groups:
            print(f"[{st}] (not listed: no run specs / not a training stage)")
            continue
        for label, lst in groups[st].items():
            for sp in lst:
                key = hashlib.sha256(json.dumps(E.run_key(sp), sort_keys=True).encode()).hexdigest()[:12]
                status = E.cache_status(ctx, sp)
                dup = sp["name"] in seen
                tag = f"shared with {seen[sp['name']]}, trained once" if dup else status
                if not dup:
                    seen[sp["name"]] = st
                    n_train += status == "train"
                    n_cached += status == "cached"
                print(f"[{st}] {label:<12} {sp['name']:<34} key {key}  {tag if dup else ('cached' if status == 'cached' else 'TRAIN')}")
    print(f"unique runs: {len(seen)}; cached {n_cached}; to train {n_train}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", "--only", dest="stage", default="", help="comma-separated stages (default: all formal stages)")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--runs", default="")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--steps", type=int, default=0, help="override steps per run (formal = 10000; hero 20000)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--proto", action="store_true", help="prototype stage: 1 seed per variant, short runs")
    ap.add_argument("--background", action="store_true")
    ap.add_argument("--list", action="store_true", help="dry run: list the runs of the selected stages with cache key and status; no training")
    a = ap.parse_args()
    if a.background:
        argv = [x for x in sys.argv[1:] if x != "--background"]
        log = open(os.path.join(os.path.abspath(a.out), "run_stdout.txt"), "ab")
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__)] + argv, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=flags, close_fds=True)
        print(f"started pid {p.pid}; log {os.path.join(os.path.abspath(a.out), 'run_stdout.txt')}")
        return
    import experiments as E  # noqa: E402
    if a.proto:
        stages = ["proto"]
    else:
        stages = expand(a.stage) or [s for s in ORDER if s not in NOT_DEFAULT]  # E is optional (SPEC 6); amend stages only on request
        bad = [s for s in stages if s not in ORDER]
        assert not bad, f"unknown stage(s) {bad}; choose from {ORDER} or {list(ALIASES)}"
    out = os.path.abspath(a.out if not (a.proto and a.out == HERE) else os.path.join(HERE, "proto"))
    steps = a.steps or (200 if a.smoke else (2500 if a.proto else 10000))
    ctx = E.Ctx(out, smoke=a.smoke, fresh=a.fresh, force_runs=[r for r in a.runs.split(",") if r], steps=steps, proto=a.proto)
    if a.list:
        list_runs(E, ctx, [s for s in ORDER if s in stages])
        return
    amend_run = any(s in stages for s in ("B_amend", "C_amend"))
    if amend_run:
        assert not a.fresh, "--fresh would retrain the ORIGINAL (i)/(ii) runs the amendment re-uses; not allowed with the amend stages"
        assert all("_an" in r for r in ctx.force_runs), "--runs may only name amended runs (name contains _an<steps>) with the amend stages"
        preserve_originals(ctx.out)
    prog = os.path.join(ctx.out, "PROGRESS.md")
    if not os.path.exists(prog):
        with open(prog, "w", encoding="utf-8", newline="\n") as f:
            f.write("# s4/ep03 正式實驗進度（run_all.py 自動追加；每行一個完成的 stage）\n\n"
                    "| stage | 完成時間 | 耗時 (s) | 關鍵數字 | 輸出 |\n|---|---|---|---|---|\n")
    ctx.log(f"=== run_all {' '.join(sys.argv[1:])}  code {E.code_hashes()}")
    failed = []
    for st in (stages if a.proto else [s for s in ORDER if s in stages]):
        t0 = time.time()
        ctx.log(f"--- stage {st} start")
        try:
            if st == "data":
                key, outp = E.ensure_data(ctx), "data/"
            elif st == "test":
                import test_ep03
                r = test_ep03.main(os.path.join(ctx.out, "selftest.json"))
                key, outp = f"{r['n_passed']}/{r['n_checks']} checks passed", "selftest.json"
                assert r["all_passed"], "self tests failed"
            elif st == "summary":
                import summarize
                J = summarize.run(ctx.out)
                key, outp = f"complete={J['complete']}", "summary.md, judgement.json"
            else:
                key, outp = E.STAGES[st](ctx), f"{st}/"
        except Exception:
            ctx.log(f"!!! stage {st} failed:\n{traceback.format_exc()}")
            failed.append(st)
            continue
        dt = time.time() - t0
        ctx.log(f"--- stage {st} done in {dt:.0f} s: {key}")
        with open(prog, "a", encoding="utf-8", newline="\n") as f:
            f.write(f"| {st}{' (smoke)' if a.smoke else ''}{' (proto)' if a.proto else ''} | {time.strftime('%Y-%m-%d %H:%M:%S')} | {dt:.0f} | "
                    f"{str(key).replace('|', '/')} | {outp} |\n")
    if failed:
        ctx.log(f"=== failed stages: {failed}")
        sys.exit(1)
    ctx.log("=== run_all finished")


if __name__ == "__main__":
    main()
