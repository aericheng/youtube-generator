"""Re-train B(iii) seed 0 (c_prop16_lam0_N120_s0) for the first 1000 steps and compare with the formal run's curve.

Same settings as the formal run (experiments.make_spec / train_run loop).  The annealing exponent gamma depends on the
TOTAL step count of the formal run (10000), so the spec keeps steps=10000 and the loop simply stops at step 1000.
Determinism is off (atomic index_add_ in the hash-table backward), so two runs with the same seed differ a little;
this measures by how much.  No pass/fail threshold is pre-registered.

Reads runs/<name>/result.json only; writes nothing but repro_check.json (no run cache, no model, no run_log).

    python repro_check.py            # original B(iii) seed 0 -> repro_check.json
    python repro_check.py --amend    # SPEC 11.4: amended B(iii) seed 0 (anneal_steps = 2500; gamma uses experiments.step_gamma)
                                     #   -> repro_check_amend.json; needs runs/c_prop16_lam0_N120_s0_an2500 from the amended re-run
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import experiments as E  # noqa: E402
import render3 as R  # noqa: E402
import scene as SC  # noqa: E402

FORMAL_STEPS = 10000          # total steps of the formal run (sets gamma schedule and eval_every)
CAP_STEPS = 1000              # step cap of this check
EVAL_AT = (500, 1000)         # formal curve evaluates every 500 steps


def main(amend=False):
    ctx = E.Ctx(HERE, steps=FORMAL_STEPS)               # same Ctx as run_all.py formal (smoke/proto off)
    spec = (E.specs_B_amend(ctx) if amend else E.specs_B(ctx))["iii"][0]   # B(iii) seed 0
    name = spec["name"]
    assert spec["seed"] == 0 and spec["steps"] == FORMAL_STEPS and spec["cfg"]["kind"] == "prop", spec
    res_path = os.path.join(HERE, "runs", name, "result.json")
    if not os.path.exists(res_path):
        sys.exit(f"refusing to start: formal result missing: {res_path}")
    formal = E.rjson(res_path)
    if formal["spec"] != json.loads(json.dumps(spec)):
        sys.exit("refusing to start: spec of formal result.json differs from specs_B(...)['iii'][0]")
    orig = {int(e["step"]): float(e["psnr_all"]) for e in formal["curve"]}
    missing = [s for s in EVAL_AT if s not in orig]
    if missing:
        sys.exit(f"refusing to start: formal curve lacks steps {missing}")
    assert CAP_STEPS == max(EVAL_AT) and spec["eval_every"] == 500
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")

    # ---- the same set-up as experiments.train_run (no cache, no directories, no probes) ----
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    root = ctx.data
    train = R.Data(root, "train", dev, E.train_indices(ctx, spec["n_views"]))
    test_full = E.get_test(ctx, spec["res"])
    cids = E.curve_view_ids(test_full.inward)
    assert cids == formal["curve_view_ids"], "curve views differ from formal run"
    test_curve = R.Data(root, "test", dev, cids)
    model = R.Model(spec["cfg"]).to(dev)
    model.rdot = 1.0 / (math.sqrt(math.pi) * SC.focal_of(spec["res"]))
    opt = E.make_optimizer(model, spec)
    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + spec["seed"])
    B, lam, total = spec["batch_rays"], spec["lam"], spec["steps"]
    # (train_run also draws vo/vd from a separate generator and records violation/hist; those use no RNG of `gen` or the
    #  global stream in training mode, so they are omitted without changing the training trajectory.)
    rerun, wall = {}, 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    peak = 0
    t_all = time.perf_counter()
    for step in range(1, CAP_STEPS + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o, dr, tgt = train.sample(B, gen)
        bg = torch.rand(B, 3, device=dev, generator=gen)
        # original: total = 10000 of the formal run, NOT the 1000 cap; amended: min(step-1, 2500)/2500 (same function as train_run)
        gamma = E.step_gamma(spec, step)
        out = model(o, dr, gen, True, gamma)
        loss, parts, _, _ = R.compute_loss(out, tgt, bg, lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        wall += time.perf_counter() - t0
        if step in EVAL_AT:
            peak = max(peak, torch.cuda.max_memory_allocated())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at step {step}")
            rerun[step] = float(R.evaluate(model, test_curve)["psnr_all"])
            print(f"step {step}: PSNR {rerun[step]:.4f} (formal {orig[step]:.4f})", flush=True)
            torch.cuda.reset_peak_memory_stats()
    total_wall = time.perf_counter() - t_all
    peak = max(peak, torch.cuda.max_memory_allocated())

    diffs = {s: rerun[s] - orig[s] for s in EVAL_AT}
    out = dict(config=f"B(iii) seed 0{' AMENDED (SPEC 11, anneal_steps=' + str(spec['anneal_steps']) + ')' if amend else ''}, first {CAP_STEPS} "
                      f"steps of the {FORMAL_STEPS}-step formal run (gamma schedule uses "
                      f"{'anneal_steps=' + str(spec['anneal_steps']) if amend else 'total=' + str(FORMAL_STEPS)}), 4096 rays, bf16, curve views {cids}, evaluation at steps {list(EVAL_AT)}",
               run_name=name, formal_result=f"runs/{name}/result.json",
               code_sha256_now=E.code_hashes(), code_sha256_formal=formal.get("code_sha256"),
               code_unchanged=E.code_hashes() == formal.get("code_sha256"),
               steps_cap=CAP_STEPS, gamma_total_steps=total, **({"anneal_steps": spec["anneal_steps"]} if amend else {}), deterministic_algorithms=False,
               psnr_all_formal={str(s): orig[s] for s in EVAL_AT}, psnr_all_rerun={str(s): rerun[s] for s in EVAL_AT},
               diff_rerun_minus_formal_db={str(s): diffs[s] for s in EVAL_AT},
               abs_diff_db={str(s): abs(diffs[s]) for s in EVAL_AT},
               max_abs_diff_db=max(abs(v) for v in diffs.values()),
               train_wall_s=wall, total_wall_s=total_wall, peak_mem_mb=peak / 2 ** 20,
               env=E.env_info())
    with open(os.path.join(HERE, "repro_check_amend.json" if amend else "repro_check.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "env"}, indent=1, ensure_ascii=False))
    print(f"peak GPU memory {peak / 2 ** 20:.0f} MiB")


if __name__ == "__main__":
    main(amend="--amend" in sys.argv[1:])
