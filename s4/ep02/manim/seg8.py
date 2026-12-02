"""Segment 8: results -- our encoding comparison (experiment A), the paper's Table 2, the "20-60x" check.

    python render.py 8 [--draft]

s8_01  side-by-side renders after the same training time (seed 0, one test view) + synchronized zoom
s8_02  PSNR vs training time (mean of 3 seeds + min-max band), equal-time marker, per-step / parameter table
s8_03  card: our numbers are not comparable to the paper's
s8_04  Instant-NGP Table 2 average column redrawn as 10 bars
s8_05  "a 20-60x improvement": time axis, 300 / 15 and 300 / 5 (computed)
s8_06  per-scene check (8 squares per time point, green / red computed from Table 2), conclusion card

Every paper number on screen is a named constant below with its facts.md line; every experiment number is
computed in load_data() from exp/A (curves.csv, summary.csv, meta.json, runs/*/result.json) and printed.
Importing this module reads nothing and prints nothing; the data is loaded when the scene is constructed.
No evaluative words on screen for experiment A (outline: no threshold was set before the numbers were known).
"""
import csv
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal

from common import *  # noqa: F401,F403
from common import _PILImage

# ====================================================================== paper numbers (facts.md)
# Instant-NGP (arXiv:2201.05989) Table 2, p.10 -- facts.md §9.5, header line 295, rows lines 297-306.
SCENES = ("Mic", "Ficus", "Chair", "Hotdog", "Materials", "Drums", "Ship", "Lego")          # line 295
T2_ROWS = {  # key -> (per-scene PSNR in SCENES order, avg. column, facts.md line)
    "hash_1s": (("26.09", "21.30", "21.55", "21.63", "22.07", "17.76", "20.38", "18.83"), "21.202", 297),
    "hash_5s": (("32.60", "30.35", "30.77", "33.42", "26.60", "23.84", "26.38", "30.13"), "29.261", 298),
    "hash_15s": (("34.76", "32.26", "32.95", "35.56", "28.25", "25.23", "28.56", "33.68"), "31.407", 299),
    "hash_1min": (("35.92", "33.05", "34.34", "36.78", "29.33", "25.82", "30.20", "35.63"), "32.635", 300),
    "hash_5min": (("36.22", "33.51", "35.00", "37.40", "29.78", "26.02", "31.10", "36.39"), "33.176", 301),
    "mipnerf": (("36.51", "33.29", "35.14", "37.48", "30.71", "25.48", "30.41", "35.70"), "33.090", 302),
    "nsvf": (("34.27", "31.23", "33.19", "37.14", "32.68", "25.18", "27.93", "32.29"), "31.739", 303),
    "nerf": (("32.91", "30.13", "33.00", "36.18", "29.62", "25.01", "28.65", "32.54"), "31.005", 304),
    "freq_5min": (("31.89", "28.74", "31.02", "34.86", "28.93", "24.18", "28.06", "32.77"), "30.056", 305),
    "freq_1min": (("26.62", "24.72", "28.51", "32.61", "26.36", "21.33", "24.32", "28.88"), "26.669", 306),
}
# bar order and on-screen names (outline §8 "畫面" 8:30); paper row labels "Ours: Hash (1 s)" etc. -- "Ours"
# is dropped on screen so it is not confused with our own experiment
BAR_ORDER = [("hash_1s", "Hash (1 s)", "hash"), ("hash_5s", "Hash (5 s)", "hash"),
             ("hash_15s", "Hash (15 s)", "hash"), ("hash_1min", "Hash (1 min)", "hash"),
             ("hash_5min", "Hash (5 min)", "hash"), ("nerf", "NeRF (∼hours)", "ext"),
             ("nsvf", "NSVF (∼hours)", "ext"), ("mipnerf", "mip-NeRF (∼hours)", "ext"),
             ("freq_1min", "Frequency (1 min)", "freq"), ("freq_5min", "Frequency (5 min)", "freq")]
# "20-60x": caption "...outperformed by our full method after training for 5 s-15 s, amounting to a 20-60x
# improvement..." (facts.md line 309); Frequency reference = 5 min (line 309, §14.11 line 418)
QUOTE = "a 20–60× improvement"            # contiguous fragment of the caption (facts.md line 309, NGP p.10)
FREQ_REF_S = 5 * 60                        # "∼5 min" (line 309)
HASH_TIMES_S = (15, 5)                     # "5 s–15 s" (line 309)
CHECK_ROWS = {15: "hash_15s", 5: "hash_5s"}
FREQ_REF_ROW = "freq_5min"
# facts.md §14.11 (line 419) states the expected outcome; asserted against the computed comparison below
EXPECT_HIGHER = {15: 7, 5: 2}
EXPECT_LOWER_NAMES = {15: ("Materials",)}
EXPECT_HIGHER_NAMES = {5: ("Mic", "Ficus")}
# NeRF training time (facts.md line 146, NeRF p.9) vs "∼hours" (line 308 / §14.3 line 409, NGP p.10)
FOOT_1 = "NeRF's own paper: about 1–2 days on one V100 (NeRF p.9);"
FOOT_2 = 'this table lists NeRF as "∼hours" (NGP p.10)'

# ====================================================================== experiment A (our runs)
A_HASH, A_FREQ = "hash_T19", "freq_8x256"      # hash_T15 is not shown (outline §8 point 1)
HASH_STEPS = 10000
PREF_VIEW = 8          # test view whose box face (poster) and pillars are visible; used unless C/meta.json says
ZOOM_OBJECT = "box"    # data/transforms.json id_names: the zoom box follows the poster-covered box
COL_HASH, COL_FREQ = YELLOW, BLUE_C     # README fixed colours: hash model / frequency model
OK_COL, NO_COL = GREEN_C, RED_C


def _dec_round(x, q="0.1"):
    return Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP)


def f1(x):
    """1 decimal, half-up on the decimal representation (placeholder format "1 位小數")."""
    return str(_dec_round(x, "0.1"))


def round_hundreds(x):
    return int((Decimal(repr(float(x))) / 100).quantize(Decimal(1), rounding=ROUND_HALF_UP)) * 100


def human(n):
    n = int(n)
    if n == 0:
        return "0"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f} M"
    if n >= 10_000:
        return f"{n / 1e3:.0f} k"
    if n >= 1_000:
        return f"{n / 1e3:.1f} k"
    return str(n)


# ====================================================================== data loading (called from construct)
def load_paper():
    """Table 2 checks: avg vs mean of the 8 scenes (facts.md line 411), 20-60x ratios, per-scene comparison."""
    out = {}
    for key, (cells, avg, line) in T2_ROWS.items():
        assert len(cells) == len(SCENES)
        m = sum(Decimal(c) for c in cells) / len(cells)
        print(f"[seg8] Table 2 {key:10s} avg {avg} (facts.md:{line}); mean of 8 scenes {m}")
    out["ratio"] = {t: Decimal(FREQ_REF_S) / Decimal(t) for t in HASH_TIMES_S}
    ref_cells, ref_avg, ref_line = T2_ROWS[FREQ_REF_ROW]
    out["cmp"] = {}
    for t in HASH_TIMES_S:
        cells, avg, line = T2_ROWS[CHECK_ROWS[t]]
        higher = [Decimal(a) > Decimal(b) for a, b in zip(cells, ref_cells)]
        ties = [Decimal(a) == Decimal(b) for a, b in zip(cells, ref_cells)]
        assert not any(ties), "a tie would need a third colour"
        out["cmp"][t] = dict(avg=avg, ref=ref_avg, avg_higher=Decimal(avg) > Decimal(ref_avg), higher=higher,
                             n=sum(higher), lines=(line, ref_line))
        print(f"[seg8] {FREQ_REF_S} / {t} = {out['ratio'][t]}  (Computed); Hash ({t} s) avg {avg} "
              f"{'>' if Decimal(avg) > Decimal(ref_avg) else '<'} Frequency (5 min) {ref_avg}; per scene higher: "
              + ", ".join(f"{s} {a}{'>' if h else '<'}{b}" for s, a, b, h in zip(SCENES, cells, ref_cells, higher))
              + f"  -> {sum(higher)} of {len(SCENES)} (facts.md lines {line} vs {ref_line})")
        assert sum(higher) == EXPECT_HIGHER[t], "comparison disagrees with facts.md §14.11"
        if t in EXPECT_LOWER_NAMES:
            assert tuple(s for s, h in zip(SCENES, higher) if not h) == EXPECT_LOWER_NAMES[t]
        if t in EXPECT_HIGHER_NAMES:
            assert tuple(s for s, h in zip(SCENES, higher) if h) == EXPECT_HIGHER_NAMES[t]
    return out


def _read_curves(path):
    d = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d.setdefault(r["method"], {}).setdefault(int(r["step"]), {})[int(r["seed"])] = (
                float(r["train_wall_s"]), float(r["psnr_db"]))
    return d


def _seed_curve(rows):
    """Per step: mean wall-clock, mean / min / max PSNR over the seeds (all steps must have the same seeds)."""
    steps = sorted(rows)
    seeds = sorted(rows[steps[0]])
    assert all(sorted(rows[s]) == seeds for s in steps), "missing seeds at some step"
    W = np.array([np.mean([rows[s][k][0] for k in seeds]) for s in steps])
    P = np.array([np.mean([rows[s][k][1] for k in seeds]) for s in steps])
    lo = np.array([min(rows[s][k][1] for k in seeds) for s in steps])
    hi = np.array([max(rows[s][k][1] for k in seeds) for s in steps])
    return dict(steps=np.array(steps, float), W=W, P=P, lo=lo, hi=hi, n_seeds=len(seeds))


def load_data():
    """Everything experiment A puts on screen; prints every number with its source."""
    D = {}
    cp, sp, mp = need("A/curves.csv"), need("A/summary.csv"), need("A/meta.json")
    if cp is None or sp is None or mp is None:
        raise SystemExit("MISSING-DATA experiment A (curves.csv / summary.csv / meta.json)")
    curves = _read_curves(cp)
    hc, fc = _seed_curve(curves[A_HASH]), _seed_curve(curves[A_FREQ])
    D["hc"], D["fc"] = hc, fc
    i10 = list(hc["steps"]).index(HASH_STEPS)
    D["hash_wall"], D["hash_psnr"] = float(hc["W"][i10]), float(hc["P"][i10])
    assert np.all(np.diff(fc["W"]) > 0), "frequency mean wall-clock must increase with the step"
    D["freq_psnr_eq"] = float(np.interp(D["hash_wall"], fc["W"], fc["P"]))
    D["freq_step_eq_raw"] = float(np.interp(D["hash_wall"], fc["W"], fc["steps"]))
    D["freq_step_eq"] = round_hundreds(D["freq_step_eq_raw"])
    j10 = list(fc["steps"]).index(HASH_STEPS)
    D["freq_psnr_10k"] = float(fc["P"][j10])
    D["freq_wall_10k"] = float(fc["W"][j10])
    print(f"[seg8] A {A_HASH} step {HASH_STEPS}: train_wall_s mean of {hc['n_seeds']} seeds {D['hash_wall']:.4f} s "
          f"-> '{D['hash_wall']:.0f}'; psnr_db mean {D['hash_psnr']:.4f} dB -> '{f1(D['hash_psnr'])}' "
          f"(A/curves.csv | train_wall_s, psnr_db | method={A_HASH}, step={HASH_STEPS})")
    print(f"[seg8] A {A_FREQ} at t = {D['hash_wall']:.4f} s (seed-mean curve, linear in train_wall_s): "
          f"psnr {D['freq_psnr_eq']:.4f} dB -> '{f1(D['freq_psnr_eq'])}'; step {D['freq_step_eq_raw']:.1f} -> "
          f"'{D['freq_step_eq']:,}' (A/curves.csv | train_wall_s, psnr_db, step | method={A_FREQ}, seeds averaged per step)")
    print(f"[seg8] A step {HASH_STEPS} (mean of 3 seeds): {A_HASH} {D['hash_psnr']:.4f} -> '{f1(D['hash_psnr'])}', "
          f"{A_FREQ} {D['freq_psnr_10k']:.4f} -> '{f1(D['freq_psnr_10k'])}' (at {D['freq_wall_10k']:.1f} s) "
          f"(A/curves.csv | psnr_db | step={HASH_STEPS})")
    summ = {}
    with open(sp, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            summ[r["method"]] = r
    D["summ"] = {m: dict(ms=float(summ[m]["ms_per_step_mean"]), enc=int(summ[m]["enc_params"]),
                         mlp=int(summ[m]["mlp_params"]), steps=int(summ[m]["steps"]),
                         wall=float(summ[m]["train_wall_s_mean"]), final=float(summ[m]["final_psnr_mean"]))
                 for m in (A_HASH, A_FREQ)}
    for m in (A_HASH, A_FREQ):
        s = D["summ"][m]
        print(f"[seg8] A/summary.csv {m}: ms_per_step_mean {s['ms']:.4f} -> '{s['ms']:.1f}'; enc_params {s['enc']} "
              f"-> '{human(s['enc'])}'; mlp_params {s['mlp']} -> '{human(s['mlp'])}'")
    s = D["summ"][A_HASH]
    print(f"[seg8] cross-check summary.csv {A_HASH}: train_wall_s_mean {s['wall']:.4f} vs curves {D['hash_wall']:.4f}; "
          f"final_psnr_mean {s['final']:.4f} vs curves {D['hash_psnr']:.4f}: "
          f"{'ok' if abs(s['wall'] - D['hash_wall']) < 1e-3 and abs(s['final'] - D['hash_psnr']) < 1e-4 else 'MISMATCH'}")

    meta = json.loads(mp.read_text(encoding="utf-8"))
    D["gpu"] = meta["gpu"].replace("NVIDIA ", "").replace("GeForce ", "")
    runs = meta["runs"]
    D["opt"] = {m: runs[f"{m}_s0"]["train"] for m in (A_HASH, A_FREQ)}
    D["cfg"] = {m: runs[f"{m}_s0"]["cfg"] for m in (A_HASH, A_FREQ)}
    for m in (A_HASH, A_FREQ):
        for k in (1, 2):
            o = runs[f"{m}_s{k}"]["train"]
            assert (o["lr"], o["betas"], o["eps"], o["n_samples"]) == (
                D["opt"][m]["lr"], D["opt"][m]["betas"], D["opt"][m]["eps"], D["opt"][m]["n_samples"])
    assert D["opt"][A_HASH]["n_samples"] == D["opt"][A_FREQ]["n_samples"]
    D["n_samples"] = D["opt"][A_HASH]["n_samples"]
    print(f"[seg8] meta: gpu '{D['gpu']}'; samples per ray {D['n_samples']}; optimizer {A_HASH} lr {D['opt'][A_HASH]['lr']} "
          f"betas {D['opt'][A_HASH]['betas']} eps {D['opt'][A_HASH]['eps']}; {A_FREQ} lr {D['opt'][A_FREQ]['lr']} "
          f"betas {D['opt'][A_FREQ]['betas']} eps {D['opt'][A_FREQ]['eps']}; freq cfg depth {D['cfg'][A_FREQ]['depth']} "
          f"width {D['cfg'][A_FREQ]['width']}; hash log2T {D['cfg'][A_HASH]['log2T']}")
    eq = meta["equal_time"]
    D["eq"] = eq
    assert eq["hash_T19_step"] == HASH_STEPS

    # ---- test view: same as experiment C1 when C/meta.json exists
    a_views = [int(v) for v in meta["fixed_test_views"]]
    cmeta = need("C/meta.json")
    view, why = None, ""
    if cmeta is not None:
        cm = json.loads(cmeta.read_text(encoding="utf-8"))
        c_views = next((cm[k] for k in ("test_view_ids", "fixed_test_views", "views") if k in cm), None)
        if c_views:
            c_views = [int(v) for v in c_views]
            view = PREF_VIEW if PREF_VIEW in c_views else c_views[0]
            why = f"C/meta.json views {c_views}"
        else:
            print("MISSING-DATA C/meta.json: no fixed view list")
    if view is None:
        view = PREF_VIEW if PREF_VIEW in a_views else a_views[0]
        why = f"FALLBACK: C/meta.json missing -> A/meta.json fixed_test_views {a_views}, preferred {PREF_VIEW}"
    if view not in a_views:
        raise SystemExit(f"view {view} has no equal-time render in A/recon (A views {a_views})")
    D["view"] = view
    print(f"[seg8] side-by-side view {view} ({why})")

    # ---- seed-0 numbers for this view (A/runs/<run>_s0/result.json: evals[step].psnr_per_view)
    tf = json.loads(need("data/transforms.json").read_text(encoding="utf-8"))
    test_frames = tf["frames"]["test"]
    k = next(i for i, fr in enumerate(test_frames) if int(fr["index"]) == view)
    D["res"] = (int(tf["W"]), int(tf["H"]))
    D["one"] = {}
    for m, step, wall in ((A_HASH, HASH_STEPS, eq["hash_T19_train_wall_s"]),
                          (A_FREQ, eq["freq_8x256_step"], eq["freq_8x256_train_wall_s"])):
        rp = need(f"A/runs/{m}_s0/result.json")
        ev = next(e for e in json.loads(rp.read_text(encoding="utf-8"))["evals"] if e["step"] == step)
        meta_psnr = eq["hash_T19_psnr_db"] if m == A_HASH else eq["freq_8x256_psnr_db"]
        assert abs(ev["psnr_mean"] - meta_psnr) < 1e-9 and abs(ev["wall_s"] - wall) < 1e-6, "result.json vs meta.json"
        D["one"][m] = dict(step=int(step), wall=float(wall), psnr=float(ev["psnr_per_view"][k]),
                           img=f"A/recon/equaltime_{m}_view{view}_step{step}.png")
        # independent check from the PNGs (8-bit, so within a few hundredths of a dB)
        gt = np.asarray(_PILImage.open(EXP_DIR / "data" / test_frames[k]["rgb"]).convert("RGB"), float) / 255
        pr = np.asarray(_PILImage.open(EXP_DIR / D["one"][m]["img"]).convert("RGB"), float) / 255
        png_psnr = -10 * math.log10(float(np.mean((gt - pr) ** 2)))
        print(f"[seg8] seed 0, view {view}, {m} step {step}: train_wall_s {wall:.4f} -> '{wall:.0f} s'; "
              f"PSNR this view {D['one'][m]['psnr']:.4f} -> '{f1(D['one'][m]['psnr'])}' "
              f"(A/runs/{m}_s0/result.json | evals[step={step}].psnr_per_view[{k}]; seed-0 all-view mean "
              f"{ev['psnr_mean']:.4f} = A/meta.json equal_time); PNG-vs-GT check {png_psnr:.3f} dB")
    print(f"[seg8] equal-time render pair: {D['one'][A_HASH]['img']}  |  {D['one'][A_FREQ]['img']} "
          f"(A/meta.json equal_time rule: {eq['rule']})")

    # ---- crops from the GT object ids of this view
    ids = np.asarray(_PILImage.open(EXP_DIR / "data" / test_frames[k]["ids"]))
    zid = next(int(i) for i, n in tf["id_names"].items() if n == ZOOM_OBJECT)
    ys, xs = np.nonzero(ids != 0)
    mg = 8
    D["crop"] = (max(int(xs.min()) - mg, 0), max(int(ys.min()) - mg, 0),
                 min(int(xs.max()) + mg + 1, ids.shape[1]), min(int(ys.max()) + mg + 1, ids.shape[0]))
    ys, xs = np.nonzero(ids == zid)
    side = int(round(0.6 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2 + 0.12 * (ys.max() - ys.min())
    zx0, zy0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    D["zoom"] = (zx0, zy0, zx0 + side, zy0 + side)
    print(f"[seg8] crop {D['crop']} (all non-background GT ids + {mg} px); zoom {D['zoom']} "
          f"(on '{ZOOM_OBJECT}', {side} px square)")
    return D


# ====================================================================== drawing helpers
def crop_image(path, box, height, nearest_scale=1):
    arr = np.asarray(_PILImage.open(EXP_DIR / path).convert("RGB"))
    x0, y0, x1, y1 = box
    im = _PILImage.fromarray(np.ascontiguousarray(arr[y0:y1, x0:x1]))
    if nearest_scale > 1:
        im = im.resize((im.width * nearest_scale, im.height * nearest_scale), _PILImage.NEAREST)
    m = image_mob(np.asarray(im.convert("RGBA")))
    m.scale_to_fit_height(height)
    return m


def left_at(m, x, y):
    return m.move_to([x + m.width / 2, y, 0])


def right_at(m, x, y):
    return m.move_to([x - m.width / 2, y, 0])


def mark(ok, size, width=4):
    """Vector check (ok) or cross, same stroke width so both read alike at any resolution."""
    if ok:
        m = VMobject().set_points_as_corners([[-0.5, 0.0, 0], [-0.15, -0.38, 0], [0.5, 0.42, 0]])
        m.set_stroke(OK_COL, width)
    else:
        m = VGroup(Line([-0.4, -0.4, 0], [0.4, 0.4, 0]), Line([-0.4, 0.4, 0], [0.4, -0.4, 0])).set_stroke(NO_COL, width)
    m.scale_to_fit_height(size)
    return m


def broken_axis_mark(x, y):
    """Two short slanted strokes on a background patch: the axis does not start at 0."""
    bg = Rectangle(width=0.1, height=0.08).set_stroke(width=0).set_fill(BG, 1).move_to([x, y, 0])
    s = VGroup(*[Line([x - 0.06 + dx, y - 0.13, 0], [x + 0.06 + dx, y + 0.13, 0], color=DIM, stroke_width=2)
                 for dx in (-0.05, 0.05)])
    return VGroup(bg, s)


class Seg8(SegScene):
    SEG = 8

    def construct(self):
        P = load_paper()
        D = load_data()
        self.s1_side_by_side(D)
        self.s2_curves(D)
        self.s3_card(D)
        self.s4_table2()
        self.s5_s6_check(P)
        self.finish()

    # ================================================================ s8_01  side by side (seed 0, one view)
    def s1_side_by_side(self, D):
        self.cue("s8_01")
        W, H = D["res"]
        title = en("Our comparison", FS_BODY, WHITE, weight=BOLD)
        left_at(title, SAFE_LEFT, 3.28)
        tag = kind_tag("Our experiment", f"{D['gpu']} · pure PyTorch · {W}×{H} · our scene")
        assert title.get_right()[0] < tag.get_left()[0] - 0.3
        shared = en(f"same code · same scene · same sampling: {D['n_samples']} samples per ray, one pass, "
                    f"no occupancy grid", FS_SMALL, TXT)
        left_at(shared, SAFE_LEFT, 2.78)

        IMG_H, GAP, ZOOM_X = 2.55, 0.15, 3       # inset magnification relative to the displayed image
        img_top = 1.3
        groups = []
        for m, cx in ((A_HASH, -3.25), (A_FREQ, 3.25)):
            one = D["one"][m]
            img = crop_image(one["img"], D["crop"], IMG_H)
            zx0, zy0, zx1, zy1 = D["zoom"]
            sc = IMG_H / (D["crop"][3] - D["crop"][1])          # screen units per image pixel
            Z_H = ZOOM_X * (zy1 - zy0) * sc
            zoom = crop_image(one["img"], D["zoom"], Z_H, nearest_scale=4)
            gw = img.width + GAP + zoom.width
            x0 = cx - gw / 2
            img.move_to([x0 + img.width / 2, img_top - IMG_H / 2, 0])
            zoom.move_to([x0 + img.width + GAP + zoom.width / 2, img_top - Z_H / 2, 0])
            frame = Rectangle(width=img.width, height=img.height).move_to(img).set_stroke(GREY_B, 1.2)
            # zoom box on the image, in displayed coordinates
            c0, c1 = D["crop"][0], D["crop"][1]
            zr = Rectangle(width=(zx1 - zx0) * sc, height=(zy1 - zy0) * sc).set_stroke(WHITE, 2.5)
            zr.move_to([img.get_left()[0] + ((zx0 + zx1) / 2 - c0) * sc,
                        img.get_top()[1] - ((zy0 + zy1) / 2 - c1) * sc, 0])
            zframe = Rectangle(width=zoom.width, height=zoom.height).move_to(zoom).set_stroke(WHITE, 2.5)
            mag = zoom.height / zr.height
            assert abs(mag - ZOOM_X) < 1e-6 and abs(zoom.width / zr.width - ZOOM_X) < 1e-6, mag
            print(f"[seg8] zoom magnification {m}: {mag:.6f} (inset {zoom.height:.4f} / box {zr.height:.4f} units)")
            zl = en(f"zoom ×{ZOOM_X}", FS_SMALL, DIM).next_to(zframe, DOWN, buff=0.08)
            groups.append(dict(img=img, frame=frame, zoom=zoom, zr=zr, zframe=zframe, zl=zl, cx=cx,
                               gl=x0, gr=x0 + gw))
        g_h, g_f = groups
        cf = D["cfg"][A_FREQ]
        lab_h = VGroup(en("hash + small MLPs", FS_LABEL, COL_HASH, weight=BOLD),
                       en_markup(f"T = 2<sup>{D['cfg'][A_HASH]['log2T']}</sup> · {HASH_STEPS:,} steps", FS_SMALL,
                                 TXT)).arrange(DOWN, buff=0.07)
        lab_f = VGroup(en("NeRF-style encoding, our code", FS_LABEL, COL_FREQ, weight=BOLD),
                       en(f"{cf['depth']} × {cf['width']} MLP · same training time", FS_SMALL, TXT)
                       ).arrange(DOWN, buff=0.07)
        oh, of = D["opt"][A_HASH], D["opt"][A_FREQ]

        def adam(o):     # full betas / eps / weight decay go to the video description (coordinator, 2026-12-02)
            return f"Adam · lr {o['lr']:.0e}".replace("e-0", "e-")

        opt_h = en(adam(oh), FS_SMALL, DIM)
        opt_f = en(adam(of), FS_SMALL, DIM)
        for g, lab, opt in ((g_h, lab_h, opt_h), (g_f, lab_f, opt_f)):
            lab.move_to([g["cx"], 2.15, 0])
            opt.move_to([g["cx"], img_top + 0.2, 0])
        lab_f.align_to(lab_h, UP)

        def one_line(m):
            o = D["one"][m]
            return en(f"seed 0, this view: {f1(o['psnr'])} dB  ({o['step']:,} steps, {o['wall']:.0f} s)",
                      FS_SMALL, WHITE)

        line_h, line_f = one_line(A_HASH), one_line(A_FREQ)
        line_h.move_to([g_h["cx"], -1.62, 0])
        line_f.move_to([g_f["cx"], -1.62, 0])
        note = VGroup(en("Not the original NeRF: one sampling pass, constant learning rate", FS_SMALL, COL_FREQ),
                      en("(NeRF: coarse + fine, decaying)", FS_SMALL, TXT)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        left_at(note, SAFE_LEFT, -2.25)
        src = source_tag("NeRF arXiv:2003.08934 · p.8–9")
        named = [("title", title), ("tag", tag), ("shared", shared), ("lab_h", lab_h), ("lab_f", lab_f),
                 ("opt_h", opt_h), ("opt_f", opt_f), ("img_h", g_h["img"]), ("zoom_h", g_h["zoom"]),
                 ("img_f", g_f["img"]), ("zoom_f", g_f["zoom"]), ("zl_h", g_h["zl"]), ("zl_f", g_f["zl"]),
                 ("line_h", line_h), ("line_f", line_f), ("note0", note[0]), ("note1", note[1]), ("src", src)]
        overlaps("s8_01", named)

        r = self.fit("s8_01", 1.2, 1.5, 1.4, 1.4, 1.6, 3.2, 1.3)   # slow last fade-in: shorter still tail
        self.play(FadeIn(title), FadeIn(tag), FadeIn(shared), FadeIn(g_h["img"]), FadeIn(g_h["frame"]),
                  FadeIn(g_f["img"]), FadeIn(g_f["frame"]), run_time=r[0])
        self.play(FadeIn(lab_h, shift=DOWN * 0.1), FadeIn(lab_f, shift=DOWN * 0.1), FadeIn(note), FadeIn(src),
                  run_time=r[1])
        self.play(Create(g_h["zr"]), Create(g_f["zr"]), run_time=r[2])
        self.play(*[FadeIn(g[k]) for g in groups for k in ("zoom", "zframe", "zl")], run_time=r[3])
        self.play(FadeIn(line_h), FadeIn(line_f), run_time=r[4])
        self.play(FadeIn(opt_h), FadeIn(opt_f), run_time=r[5])
        self.wait(r[6])
        self.check_safe("s8_01")
        self.s1_all = Group(title, shared, lab_h, lab_f, opt_h, opt_f, line_h, line_f, note,
                            *[Group(g["img"], g["frame"], g["zoom"], g["zr"], g["zframe"], g["zl"]) for g in groups])
        self.s1_tag, self.s1_src = tag, src

    # ================================================================ s8_02  curves
    def s2_curves(self, D):
        self.cue("s8_02")
        hc, fc = D["hc"], D["fc"]
        X0, X1, Y0, Y1 = -5.45, 0.45, -1.95, 2.05        # plot area
        T_MAX, P_MIN, P_MAX = 1200, 20, 36
        assert fc["W"].max() < T_MAX and min(hc["lo"].min(), fc["lo"].min()) > P_MIN and hc["hi"].max() < P_MAX

        def X(t):
            return X0 + (t / T_MAX) * (X1 - X0)

        def Y(p):
            return Y0 + (p - P_MIN) / (P_MAX - P_MIN) * (Y1 - Y0)

        title = en("PSNR on new views vs training time", FS_BODY, WHITE, weight=BOLD)
        left_at(title, SAFE_LEFT, 3.28)
        tag = kind_tag("Our experiment", f"{hc['n_seeds']} seeds")
        sub = en(f"line = mean of {hc['n_seeds']} seeds · band = min–max over seeds", FS_SMALL, DIM)
        left_at(sub, SAFE_LEFT, 2.75)
        xa = Line([X0, Y0, 0], [X1 + 0.1, Y0, 0], color=DIM, stroke_width=2)
        ya = Line([X0, Y0, 0], [X0, Y1 + 0.1, 0], color=DIM, stroke_width=2)
        xt = VGroup(*[VGroup(Line([X(t), Y0, 0], [X(t), Y0 - 0.08, 0], color=DIM, stroke_width=2),
                             en(str(t), FS_SMALL, DIM).move_to([X(t), Y0 - 0.25, 0]))
                      for t in range(0, T_MAX + 1, 300)])
        yt = VGroup(*[VGroup(Line([X0, Y(p), 0], [X0 - 0.08, Y(p), 0], color=DIM, stroke_width=2),
                             right_at(en(str(p), FS_SMALL, DIM), X0 - 0.14, Y(p)))
                      for p in range(P_MIN, P_MAX + 1, 4)])
        xlab = en("training time (s)", FS_SMALL, DIM).move_to([(X0 + X1) / 2, Y0 - 0.6, 0])
        ylab = en("PSNR on new views (dB)", FS_SMALL, DIM)
        left_at(ylab, SAFE_LEFT, Y1 + 0.3)
        brk = broken_axis_mark(X0, Y0 + 0.22)
        axes = VGroup(xa, ya, xt, yt, xlab, ylab, brk)

        def curve(c, col):
            pts = [[X(w), Y(p), 0] for w, p in zip(c["W"], c["P"])]
            line = VMobject().set_points_as_corners(pts).set_stroke(col, 3.5)
            poly = [[X(w), Y(p), 0] for w, p in zip(c["W"], c["hi"])] + \
                   [[X(w), Y(p), 0] for w, p in zip(c["W"][::-1], c["lo"][::-1])]
            band = Polygon(*poly).set_stroke(width=0).set_fill(col, 0.28)
            return line, band

        lh, bh = curve(hc, COL_HASH)
        lf, bf = curve(fc, COL_FREQ)
        leg = VGroup()
        for col, txt in ((COL_HASH, "hash, T = 2<sup>19</sup>"), (COL_FREQ, "NeRF-style encoding, our code")):
            row = VGroup(Line(ORIGIN, RIGHT * 0.45).set_stroke(col, 3.5), en_markup(txt, FS_SMALL, col))
            row.arrange(RIGHT, buff=0.15)
            leg.add(row)
        leg.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        assert D["cfg"][A_HASH]["log2T"] == 19

        tw = D["hash_wall"]
        left_at(leg, X(tw) + 0.3, Y0 + 0.06 + leg.height / 2)      # bottom-right, clear of the line and table
        vline = DashedLine([X(tw), Y0, 0], [X(tw), Y1, 0], dash_length=0.08).set_stroke(GREY_A, 2)
        vlab = right_at(en(f"{tw:.0f} s", FS_SMALL, GREY_A), X(tw) - 0.1, Y0 + 0.22)
        dot_h = Dot([X(tw), Y(D["hash_psnr"]), 0], radius=0.075, color=COL_HASH).set_z_index(5)
        dot_f = Dot([X(tw), Y(D["freq_psnr_eq"]), 0], radius=0.075, color=COL_FREQ).set_z_index(5)
        val_h = en(f"mean {f1(D['hash_psnr'])} dB", FS_SMALL, COL_HASH).next_to(dot_h, RIGHT, buff=0.12)
        val_f = en(f"mean {f1(D['freq_psnr_eq'])} dB", FS_SMALL, COL_FREQ).next_to(dot_f, DR, buff=0.08)

        # table (mean of 3 seeds; summary.csv)
        sh, sf = D["summ"][A_HASH], D["summ"][A_FREQ]
        rows = [(f"steps in {tw:.0f} s", f"{HASH_STEPS:,}", f"≈{D['freq_step_eq']:,}"),
                (f"PSNR in {tw:.0f} s", f1(D["hash_psnr"]), f1(D["freq_psnr_eq"])),
                (f"PSNR at {HASH_STEPS:,} steps", f1(D["hash_psnr"]), f1(D["freq_psnr_10k"])),
                ("ms per step", f"{sh['ms']:.1f}", f"{sf['ms']:.1f}"),
                ("encoding params", human(sh["enc"]), human(sf["enc"])),
                ("MLP params", human(sh["mlp"]), human(sf["mlp"]))]
        TX0, C1, C2, RY0, RDY = 1.05, 4.45, 5.6, 1.45, 0.47
        head = VGroup(en("hash", FS_SMALL, COL_HASH, weight=BOLD).move_to([C1, RY0 + 0.5, 0]),
                      en("NeRF-style", FS_SMALL, COL_FREQ, weight=BOLD).move_to([C2, RY0 + 0.5, 0]))
        cap = en(f"mean of {hc['n_seeds']} seeds · PSNR in dB", FS_SMALL, DIM)
        left_at(cap, TX0, RY0 + 1.0)
        trows = []
        for i, (a, b, c) in enumerate(rows):
            y = RY0 - i * RDY
            trows.append(VGroup(left_at(en(a, FS_SMALL, TXT), TX0, y), en(b, FS_SMALL, WHITE).move_to([C1, y, 0]),
                                en(c, FS_SMALL, WHITE).move_to([C2, y, 0])))
        rule = Line([TX0, RY0 + 0.25, 0], [SAFE_RIGHT, RY0 + 0.25, 0], color=GREY_B, stroke_width=1.2)
        rule2 = Line([TX0, RY0 - 1.5 * RDY - 0.0, 0], [SAFE_RIGHT, RY0 - 1.5 * RDY, 0], color=GREY_B, stroke_width=1)
        hl = SurroundingRectangle(VGroup(trows[0], trows[1]), color=GREY_A, buff=0.08, stroke_width=1.5)

        named = [("title", title), ("tag", tag), ("sub", sub), ("ylab", ylab), ("vlab", vlab), ("val_h", val_h),
                 ("val_f", val_f), ("leg", leg), ("cap", cap), ("head", head), ("xlab", xlab)] + \
                [(f"row{i}", t) for i, t in enumerate(trows)]
        overlaps("s8_02", named)
        for nm, m in (("val_h", val_h), ("val_f", val_f), ("leg", leg)):
            assert m.get_right()[0] < TX0 - 0.1, f"{nm} runs into the table"
        assert leg.get_top()[1] < trows[-1].get_bottom()[1], "legend shares a row band with the table"

        r = self.fit("s8_02", 0.35, 1.4, 0.65, 1.0, 1.2, 1.2, 2.2, 2.2)   # table complete by ~50 % of the sentence; then two pulses (no static > 5 s)
        self.play(FadeOut(self.s1_all), FadeOut(self.s1_src), FadeOut(self.s1_tag), run_time=r[0])
        self.play(FadeIn(title), FadeIn(sub), FadeIn(tag), FadeIn(axes), FadeIn(bh), FadeIn(bf),
                  Create(lh), Create(lf), FadeIn(leg), run_time=r[1])
        self.play(Create(vline), FadeIn(vlab), run_time=r[2])
        self.play(FadeIn(dot_h, scale=1.5), FadeIn(val_h), FadeIn(cap), FadeIn(head), FadeIn(rule),
                  FadeIn(trows[0][0]), FadeIn(trows[0][1]), FadeIn(trows[1][0]), FadeIn(trows[1][1]), run_time=r[3])
        self.play(FadeIn(dot_f, scale=1.5), FadeIn(val_f), FadeIn(trows[0][2]), FadeIn(trows[1][2]), Create(hl),
                  run_time=r[4])
        self.play(FadeIn(rule2), *[FadeIn(t) for t in trows[2:]], run_time=r[5])
        # gentle white pulses on the numbers as the narration reaches them (hash first, then the frequency model)
        self.play(ShowPassingFlash(lh.copy().set_stroke(WHITE, 7).set_z_index(6), time_width=0.7),
                  *[Indicate(m, scale_factor=1.0, color=WHITE) for m in (val_h, trows[0][1], trows[1][1])], run_time=r[6])
        self.play(ShowPassingFlash(lf.copy().set_stroke(WHITE, 7).set_z_index(6), time_width=0.7),
                  *[Indicate(m, scale_factor=1.0, color=WHITE) for m in (val_f, trows[0][2], trows[1][2])], run_time=r[7])
        self.check_safe("s8_02")
        self.s2_all = VGroup(title, sub, axes, bh, bf, lh, lf, leg, vline, vlab, dot_h, dot_f, val_h, val_f,
                             head, cap, *trows, rule, rule2, hl)
        self.s2_tag = tag

    # ================================================================ s8_03  not comparable
    def s3_card(self, D):
        self.cue("s8_03")
        W, H = D["res"]
        veil = dim_veil(0.86).set_z_index(15)
        l1 = VGroup(en("Our numbers are not comparable", FS_TITLE, WHITE, weight=BOLD),
                    en("to the paper's", FS_TITLE, WHITE, weight=BOLD)).arrange(DOWN, buff=0.12)
        l2 = en("(different hardware, code, scene)", FS_BODY, TXT)
        ngp_line = VGroup(en("NGP's frequency baseline isn't NeRF's original network either (NGP p.14)", FS_SMALL,
                             TXT), inline_tag("Paper")).arrange(RIGHT, buff=0.2)
        small = VGroup(en(f"Ours: {D['gpu']} · pure PyTorch · our own {W}×{H} scene · one sampling pass", FS_SMALL,
                          TXT), ngp_line).arrange(DOWN, buff=0.14)
        card = VGroup(l1, l2, small).arrange(DOWN, buff=0.35).move_to([0, 0.35, 0])
        panel = SurroundingRectangle(card, buff=0.35, corner_radius=0.1).set_stroke(GREY_B, 1.5).set_fill(BG, 1)
        card = VGroup(panel, card)
        for m in card.family_members_with_points():
            m.set_z_index(16)
        for m in ngp_line[1].family_members_with_points():
            m.set_z_index(17)
        src = source_tag("Instant-NGP arXiv:2201.05989 · App. D, p.14")
        overlaps("s8_03", [("l1", l1), ("l2", l2), ("small", small), ("src", src), ("tag", self.s2_tag)])
        # white underline when the narration lists the reasons (no frame static for > ~5 s)
        u_ours = Underline(small[0], color=WHITE, stroke_width=2.5, buff=0.05).set_z_index(17)
        r = self.fit("s8_03", 0.9, 0.9, 1.2, 0.8, 2.62)
        self.play(FadeIn(veil), FadeIn(panel), FadeIn(l1), run_time=r[0])
        self.play(FadeIn(l2, shift=UP * 0.1), FadeIn(small), FadeIn(src), run_time=r[1])
        self.wait(r[2])
        self.play(Create(u_ours), run_time=r[3])
        self.wait(r[4])
        self.check_safe("s8_03")
        self.s3_all = VGroup(veil, card, u_ours)
        self.s3_src = src

    # ================================================================ s8_04  Table 2 redrawn
    def s4_table2(self):
        self.cue("s8_04")
        title = en("Instant-NGP's Table 2", FS_BODY, WHITE, weight=BOLD)
        left_at(title, SAFE_LEFT, 3.28)
        sub = en("average PSNR (dB) over 8 synthetic scenes", FS_SMALL, DIM)
        left_at(sub, title.get_right()[0] + 0.3, 3.26)
        tag = kind_tag("Paper")
        src = source_tag("Redrawn from arXiv:2201.05989 · Table 2, p.10 · NeRF, NSVF, mip-NeRF values from their papers")
        A0, A1, STEP = 20, 34, 2
        BX0, BX1 = -3.3, 4.45
        ROW0, DY, BH = 2.62, 0.385, 0.27
        AX_Y = ROW0 - 9 * DY - 0.3

        def xv(v):
            return BX0 + (float(v) - A0) / (A1 - A0) * (BX1 - BX0)

        cols = {"hash": COL_HASH, "ext": GREY_B, "freq": COL_FREQ}
        axis = Line([BX0 - 0.45, AX_Y, 0], [BX1 + 0.1, AX_Y, 0], color=DIM, stroke_width=2)
        ticks = VGroup(*[VGroup(Line([xv(v), AX_Y, 0], [xv(v), AX_Y - 0.08, 0], color=DIM, stroke_width=2),
                                en(str(v), FS_SMALL, DIM).move_to([xv(v), AX_Y - 0.25, 0]))
                         for v in range(A0, A1 + 1, STEP)])
        brk = broken_axis_mark(BX0 - 0.25, AX_Y)
        ax_lab = en("PSNR (dB)", FS_SMALL, DIM)
        left_at(ax_lab, xv(A1) + 0.3, AX_Y - 0.25)
        bars = {}
        for i, (key, name, kind) in enumerate(BAR_ORDER):
            y = ROW0 - i * DY
            avg = T2_ROWS[key][1]
            b = Rectangle(width=xv(avg) - BX0, height=BH).set_stroke(width=0).set_fill(cols[kind], 0.8)
            b.move_to([BX0 + b.width / 2, y, 0])
            lab = right_at(en(name, FS_SMALL, cols[kind] if kind != "ext" else TXT), BX0 - 0.5, y)
            num = en(avg, FS_SMALL, WHITE).next_to(b, RIGHT, buff=0.12)
            bars[key] = (b, lab, num)
        foot = VGroup(en(FOOT_1, FS_SMALL, DIM), en(FOOT_2, FS_SMALL, DIM)).arrange(DOWN, buff=0.05,
                                                                                    aligned_edge=LEFT)
        left_at(foot, SAFE_LEFT, AX_Y - 0.82)
        ref_x = xv(T2_ROWS["nerf"][1])
        i15 = [k for k, _, _ in BAR_ORDER].index("hash_15s")
        inerf = [k for k, _, _ in BAR_ORDER].index("nerf")
        ref = DashedLine([ref_x, ROW0 - i15 * DY, 0], [ref_x, ROW0 - inerf * DY - BH / 2 - 0.1, 0],
                         dash_length=0.07).set_stroke(GREY_A, 1.8)
        for k, (b, l, n) in bars.items():      # the reference line must not cut through a value label
            assert not (n.get_left()[0] - 0.03 < ref_x < n.get_right()[0] + 0.03
                        and ref.get_bottom()[1] < n.get_y() < ref.get_top()[1]), f"reference line crosses {k}"
        named = [("title", title), ("sub", sub), ("tag", tag), ("src", src), ("foot", foot), ("ax_lab", ax_lab)] + \
                [(f"lab_{k}", v[1]) for k, v in bars.items()] + [(f"num_{k}", v[2]) for k, v in bars.items()]
        overlaps("s8_04", named)

        def ul(key):        # README: brief emphasis = white underline / box, never a series colour
            return Underline(bars[key][2], color=WHITE, stroke_width=3.5, buff=0.04)

        u15, unerf = ul("hash_15s"), ul("nerf")
        u5m, umip = ul("hash_5min"), ul("mipnerf")
        ufreq = ul("freq_5min")
        r = self.fit("s8_04", 0.4, 1.3, 2.8, 3.0, 2.6, 1.5, 0.8, 1.6)
        self.play(FadeOut(self.s2_all), FadeOut(self.s3_all), FadeOut(self.s3_src), FadeOut(self.s2_tag),
                  run_time=r[0])
        self.play(FadeIn(title), FadeIn(sub), FadeIn(tag), FadeIn(src), Create(axis), FadeIn(ticks),
                  FadeIn(brk), FadeIn(ax_lab), FadeIn(foot),
                  LaggedStart(*[AnimationGroup(GrowFromEdge(b, LEFT), FadeIn(l), FadeIn(n))
                                for b, l, n in bars.values()], lag_ratio=0.08), run_time=r[1])
        self.play(Create(ref), Create(u15), Create(unerf), run_time=r[2])
        self.play(FadeOut(u15), FadeOut(unerf), Create(u5m), Create(umip), run_time=r[3])
        self.play(FadeOut(u5m), FadeOut(umip), Create(ufreq), run_time=r[4])
        self.wait(r[5])
        self.play(FadeOut(ufreq), run_time=r[6])
        self.wait(r[7])
        self.check_safe("s8_04")
        self.s4_all = VGroup(title, sub, axis, ticks, brk, ax_lab, foot, ref,
                             *[m for v in bars.values() for m in v])
        self.s4_tag, self.s4_src = tag, src

    # ================================================================ s8_05 / s8_06  the 20-60x check
    def s5_s6_check(self, P):
        self.cue("s8_05")
        q = en(f"“{QUOTE}”", FS_BODY, WHITE)
        q_src = en("Instant-NGP, Table 2 caption, p.10", FS_SMALL, DIM)
        left_at(q, SAFE_LEFT, 3.28)
        left_at(q_src, q.get_right()[0] + 0.3, 3.26)
        tag = kind_tag("Computed")
        src = source_tag("Instant-NGP arXiv:2201.05989 · Table 2 caption, §5.4, p.10")
        TL0, TL1 = 3.2, 500.0
        AXL, AXR, AY = -5.75, 6.0, 0.62

        def xt(t):
            return AXL + (math.log(t) - math.log(TL0)) / (math.log(TL1) - math.log(TL0)) * (AXR - AXL)

        axis = Arrow([AXL - 0.2, AY, 0], [AXR + 0.25, AY, 0], buff=0, stroke_width=2.5, color=DIM,
                     max_tip_length_to_length_ratio=0.02)
        tick_def = [(5, "Hash (5 s)", COL_HASH), (15, "Hash (15 s)", COL_HASH), (FREQ_REF_S, "Frequency (5 min)", COL_FREQ)]
        ticks = VGroup()
        for t, name, col in tick_def:
            ticks.add(VGroup(Line([xt(t), AY - 0.1, 0], [xt(t), AY + 0.1, 0], color=GREY_A, stroke_width=2.5),
                             en(name, FS_SMALL, col).move_to([xt(t), AY - 0.3, 0])))
        log_lab = en("training time (log scale)", FS_SMALL, DIM).move_to([(xt(15) + xt(FREQ_REF_S)) / 2, AY - 0.3, 0])
        arcs, arc_labs = {}, {}
        for t, h in ((15, 0.75), (5, 1.6)):
            p0, p1 = np.array([xt(FREQ_REF_S), AY + 0.12, 0]), np.array([xt(t), AY + 0.12, 0])
            d = np.linalg.norm(p1 - p0)
            ang = 4 * math.atan(2 * h / d)
            a = CurvedArrow(p0, p1, angle=ang, color=GREY_A, stroke_width=3, tip_length=0.18)
            arcs[t] = a
            ratio = P["ratio"][t]
            assert ratio == ratio.to_integral_value()
            lab = en(f"{FREQ_REF_S} / {t} = {int(ratio)}", FS_LABEL, WHITE)
            apex = (p0 + p1) / 2 + UP * h
            lab.move_to(apex + UP * 0.25)
            arc_labs[t] = lab
        attrib = en("credited to: caption, the hash encoding · main text, hash encoding and smaller MLP (NGP p.10)",
                    FS_SMALL, TXT)
        left_at(attrib, SAFE_LEFT, -2.42)
        named5 = [("q", q), ("q_src", q_src), ("tag", tag), ("log", log_lab), ("lab15", arc_labs[15]),
                  ("lab5", arc_labs[5]), ("attrib", attrib), ("src", src)] + [(f"tick{i}", t[1]) for i, t in enumerate(ticks)]
        overlaps("s8_05", named5)
        assert arc_labs[5].get_bottom()[1] > arc_labs[15].get_top()[1] + 0.15
        l15 = arc_labs[15]
        above = [arcs[5].point_from_proportion(u) for u in np.linspace(0, 0.97, 200)]
        above = [p[1] for p in above if l15.get_left()[0] - 0.1 <= p[0] <= l15.get_right()[0] + 0.1]
        assert min(above) > l15.get_top()[1] + 0.08, f"the 5 s arc touches '300 / 15' ({min(above):.2f})"
        r = self.fit("s8_05", 0.4, 1.0, 1.6, 1.6, 1.2)
        self.play(FadeOut(self.s4_all), FadeOut(self.s4_src), FadeOut(self.s4_tag), run_time=r[0])
        self.play(FadeIn(q), FadeIn(q_src), FadeIn(tag), FadeIn(src), GrowArrow(axis),
                  FadeIn(ticks), FadeIn(log_lab), FadeIn(attrib), run_time=r[1])
        self.play(Create(arcs[15]), FadeIn(arc_labs[15]), run_time=r[2])
        self.play(Create(arcs[5]), FadeIn(arc_labs[5]), run_time=r[3])
        self.wait(r[4])
        self.check_safe("s8_05")

        # ------------------------------------------------------------ s8_06
        self.cue("s8_06")
        PITCH, SQ = 1.25, 0.42
        GX0 = SAFE_RIGHT - 8 * PITCH            # left edge of the square grid
        HDR_Y, ROW_Y = -0.42, {15: -1.0, 5: -1.72}
        hdr = VGroup(*[en(s, FS_SMALL, DIM).move_to([GX0 + (i + 0.5) * PITCH, HDR_Y, 0]) for i, s in enumerate(SCENES)])
        for h in hdr:                       # all names start with a capital: same top = same baseline
            h.align_to(hdr[0], UP)
        rows = {}
        for t in HASH_TIMES_S:
            c = P["cmp"][t]
            rel = "&gt;" if c["avg_higher"] else "&lt;"     # Pango markup escapes
            lab1 = en_markup(f"Hash ({t} s): <span foreground='{WHITE.to_hex()}'>{c['n']} of {len(SCENES)}</span>", FS_SMALL,
                             COL_HASH)
            lab2t = en_markup(f"{c['avg']} {rel} {c['ref']}", FS_SMALL, WHITE)
            mk = mark(c["avg_higher"], lab2t.height * 0.95)
            lab2 = VGroup(lab2t, mk.next_to(lab2t, RIGHT, buff=0.18))
            lab = VGroup(lab1, lab2).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
            left_at(lab, SAFE_LEFT, ROW_Y[t])
            sqs = VGroup()
            for i, hi in enumerate(c["higher"]):
                s = Square(SQ).set_stroke(OK_COL if hi else NO_COL, 2).set_fill(OK_COL if hi else NO_COL, 0.75)
                sqs.add(s.move_to([GX0 + (i + 0.5) * PITCH, ROW_Y[t], 0]))
            rows[t] = (lab, sqs)
        legend = en_markup(f"each square: one scene, Hash vs Frequency (5 min) · <span foreground='{OK_COL.to_hex()}'>"
                           f"green = Hash higher</span> · <span foreground='{NO_COL.to_hex()}'>red = lower</span>",
                           FS_SMALL, DIM)
        left_at(legend, SAFE_LEFT, -2.42)
        src6 = source_tag("Redrawn from arXiv:2201.05989 · Table 2, p.10")
        odd15 = VGroup(*[hdr[i] for i, h in enumerate(P["cmp"][15]["higher"]) if not h])
        odd5 = VGroup(*[hdr[i] for i, h in enumerate(P["cmp"][5]["higher"]) if h])
        assert rows[15][0].get_right()[0] < GX0 - 0.1 and rows[5][0].get_right()[0] < GX0 - 0.1
        named6 = [("tick0", ticks[0][1]), ("tick1", ticks[1][1]), ("tick2", ticks[2][1]), ("legend", legend),
                  ("src6", src6), ("lab15", rows[15][0]), ("lab5", rows[5][0]), ("tag", tag)] + \
                 [(f"hdr{i}", h) for i, h in enumerate(hdr)]
        overlaps("s8_06", named6)
        assert hdr.get_top()[1] < ticks.get_bottom()[1] - 0.1

        concl = VGroup(en("The conclusion stands —", FS_TITLE, WHITE, weight=BOLD),
                       en("but check the raw numbers", FS_TITLE, WHITE, weight=BOLD)).arrange(DOWN, buff=0.15)
        concl_bg = SurroundingRectangle(concl, buff=0.35, corner_radius=0.1).set_stroke(GREY_B, 1.5).set_fill(BG, 0.96)
        veil = dim_veil(0.7).set_z_index(30)
        concl_g = VGroup(concl_bg, concl).move_to([0, 0.6, 0])
        for m in concl_g.family_members_with_points():
            m.set_z_index(31)

        # "(by average PSNR)" next to each ratio: the colour judges only the average-PSNR reading
        by15 = en("(by average PSNR)", FS_SMALL, OK_COL)
        right_at(by15, arc_labs[15].get_left()[0] - 0.2, arc_labs[15].get_y())
        by5 = en("(by average PSNR)", FS_SMALL, NO_COL)
        left_at(by5, arc_labs[5].get_right()[0] + 0.2, arc_labs[5].get_y())
        overlaps("s8_06 notes", [("by15", by15), ("by5", by5), ("lab15", arc_labs[15]), ("lab5", arc_labs[5]),
                                 ("q", q), ("q_src", q_src), ("tag", tag)])
        for nm, note in (("by15", by15), ("by5", by5)):
            for arc in (arcs[5], arcs[15]):
                ys = [pt[1] for pt in (arc.point_from_proportion(u) for u in np.linspace(0, 0.97, 300))
                      if note.get_left()[0] - 0.05 <= pt[0] <= note.get_right()[0] + 0.05]
                assert all(y > note.get_top()[1] + 0.06 or y < note.get_bottom()[1] - 0.06 for y in ys), nm

        r = self.fit("s8_06", 2.2, 0.3, 1.6, 1.3, 2.0, 1.8, 1.2, 2.2, 2.4)
        lab15, sq15 = rows[15]
        lab5, sq5 = rows[5]
        self.play(FadeIn(hdr), FadeIn(lab15), LaggedStart(*[FadeIn(s, scale=0.6) for s in sq15], lag_ratio=0.15),
                  run_time=r[0])
        self.play(FadeOut(attrib), FadeOut(src), run_time=r[1])
        self.play(FadeIn(src6), odd15.animate.set_color(NO_COL), arcs[15].animate.set_color(OK_COL),
                  arc_labs[15].animate.set_color(OK_COL), FadeIn(by15), FadeIn(legend), run_time=r[2])
        self.wait(r[3])
        self.play(odd15.animate.set_color(DIM), FadeIn(lab5),
                  LaggedStart(*[FadeIn(s, scale=0.6) for s in sq5], lag_ratio=0.15), run_time=r[4])
        self.play(odd5.animate.set_color(OK_COL), run_time=r[5])
        self.play(arcs[5].animate.set_color(NO_COL), arc_labs[5].animate.set_color(NO_COL), FadeIn(by5),
                  run_time=r[6])
        self.wait(r[7])
        self.play(FadeIn(veil), FadeIn(concl_g), run_time=r[8])
        self.check_safe("s8_06")
