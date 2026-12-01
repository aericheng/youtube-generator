"""Segment 7: results -- our own experiments (A, B), then the paper's Table 2 (s7_01 .. s7_11).

    python render.py 7 [--draft]

Every number from our experiments is read from ../exp/A and ../exp/B at render time
(nothing typed).  Table 2 numbers are the paper's, re-drawn from arXiv:2201.05989 p.10
(avg. column, checked against the PDF page).
"""
import csv
import json
import sys
from collections import defaultdict

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ our data (read, not typed)
EXP = EP_DIR / "exp"
A_DIR, B_DIR = EXP / "A", EXP / "B"


def read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


META_A = json.loads((A_DIR / "meta.json").read_text(encoding="utf-8"))
META_B = json.loads((B_DIR / "meta.json").read_text(encoding="utf-8"))
CROP_BOX = json.loads((A_DIR / "crop.json").read_text(encoding="utf-8"))["boxes"]["crop"]
SUMMARY = {r["method"]: r for r in read_csv(A_DIR / "summary.csv")}

_curve = defaultdict(lambda: defaultdict(dict))          # method -> step -> seed -> psnr
for r in read_csv(A_DIR / "curves.csv"):
    _curve[r["method"]][int(r["step"])][int(r["seed"])] = float(r["psnr_db"])


def curve(method):
    """steps, mean, min, max over seeds (every step must have all seeds)."""
    d = _curve[method]
    steps = sorted(d)
    n_seed = len(META_A["seeds"])
    assert all(len(d[s]) == n_seed for s in steps), method
    vals = [list(d[s].values()) for s in steps]
    return (np.array(steps, float), np.array([np.mean(v) for v in vals]),
            np.array([min(v) for v in vals]), np.array([max(v) for v in vals]))


SHOWN = ["none_8x256", "freq_8x256", "hash_T18", "dense_multi"]
CURVES = {m: curve(m) for m in SHOWN}
FINAL = {m: float(SUMMARY[m]["final_psnr_mean"]) for m in SUMMARY}
for m in SHOWN:   # the curve's last point (mean over seeds) must be the summary's final PSNR
    assert abs(CURVES[m][1][-1] - FINAL[m]) < 1e-3, (m, CURVES[m][1][-1], FINAL[m])
    assert int(SUMMARY[m]["steps"]) == META_A["training"]["steps"]

STEPS = int(META_A["training"]["steps"])
N_SEEDS = len(META_A["seeds"])
IMG_W, IMG_H = META_A["image"]["W"], META_A["image"]["H"]
GPU = META_A["env"]["gpu"].replace("NVIDIA ", "").replace("GeForce ", "")
RECON_SEED = META_A["recon_seed"]
assert "torch" in META_A["env"]                         # pure PyTorch implementation

MS_FREQ = float(SUMMARY["freq_8x256"]["ms_per_step_mean"])
MS_HASH14 = float(SUMMARY["hash_T14"]["ms_per_step_mean"])
MS_RATIO = MS_FREQ / MS_HASH14
MS_HASH18 = float(SUMMARY["hash_T18"]["ms_per_step_mean"])      # same setting as the main hash curve
MS_RATIO18 = MS_FREQ / MS_HASH18

ENC_DENSE = int(SUMMARY["dense_multi"]["enc_params"])
ENC_T18 = int(SUMMARY["hash_T18"]["enc_params"])

_sw = defaultdict(list)
for r in read_csv(B_DIR / "sweep.csv"):
    _sw[int(r["log2T"])].append(r)
SWEEP_T = sorted(_sw)
assert SWEEP_T == META_B["log2T"]
SWEEP = {}
for t in SWEEP_T:
    rows = _sw[t]
    ps = [float(r["final_psnr_db"]) for r in rows]
    enc = {int(r["enc_params"]) for r in rows}
    nd = {int(r["num_dense_levels"]) for r in rows}
    assert len(enc) == 1 and len(nd) == 1 and len(rows) == len(META_B["seeds"])
    SWEEP[t] = dict(mean=float(np.mean(ps)), lo=min(ps), hi=max(ps), enc=enc.pop(), dense=nd.pop())
T_FOCUS = 14
ENC_T14 = SWEEP[T_FOCUS]["enc"]
assert ENC_T14 == int(SUMMARY["hash_T14"]["enc_params"])
assert SWEEP[20]["enc"] == ENC_DENSE                     # T = 2^20 is the full grid (B/meta t20_note)
PCT_T14 = 100.0 * ENC_T14 / ENC_DENSE
N_LEVELS = META_A["encoding"]["L"]

# ------------------------------------------------------------------ paper, Table 2 avg. column (p.10)
# Values as printed in arXiv:2201.05989 Table 2, avg. column, read off p.10 of paper.pdf.
# Row order kept exactly as in the table.
# The paper labels its own rows 'Ours: ...'; on screen they are renamed so they are not confused with
# this channel's "Our experiment" (hash rows -> "Instant-NGP", frequency rows = the same code with
# frequency encoding -> "Instant-NGP code"); a note under the chart maps them back to the paper.
TABLE2 = [
    ("Instant-NGP: Hash (1 s)", 21.202, "hash"),
    ("Instant-NGP: Hash (5 s)", 29.261, "hash"),
    ("Instant-NGP: Hash (15 s)", 31.407, "hash"),
    ("Instant-NGP: Hash (1 min)", 32.635, "hash"),
    ("Instant-NGP: Hash (5 min)", 33.176, "hash"),
    ("mip-NeRF (~hours)", 33.090, "other"),
    ("NSVF (~hours)", 31.739, "other"),
    ("NeRF (~hours)", 31.005, "nerf"),
    ("Instant-NGP code: Frequency (5 min)", 30.056, "freq"),
    ("Instant-NGP code: Frequency (1 min)", 26.669, "freq"),
]
T2 = {name: v for name, v, _ in TABLE2}
GROUP_BREAKS = [5, 8]                      # separator lines before these rows (as in the table)

print(f"[seg7] A: steps={STEPS} seeds={N_SEEDS} image={IMG_W}x{IMG_H} gpu={GPU} recon_seed={RECON_SEED}")
for m in SHOWN:
    print(f"[seg7] A final PSNR {m}: summary={FINAL[m]:.4f}  curve-last-mean={CURVES[m][1][-1]:.4f}  "
          f"shown={FINAL[m]:.1f}")
print(f"[seg7] A freq seed range at final step: {CURVES['freq_8x256'][2][-1]:.2f} .. {CURVES['freq_8x256'][3][-1]:.2f}")
print(f"[seg7] ms/step freq={MS_FREQ:.4f} hash_T14={MS_HASH14:.4f} ratio={MS_RATIO:.4f} shown "
      f"{MS_FREQ:.2f} / {MS_HASH14:.2f} / {MS_RATIO:.1f}; hash_T18={MS_HASH18:.4f} ratio18={MS_RATIO18:.4f}")
print(f"[seg7] enc params dense_multi={ENC_DENSE} hash_T18={ENC_T18} hash_T14={ENC_T14} "
      f"T14/dense={PCT_T14:.3f}%")
for t in SWEEP_T:
    s = SWEEP[t]
    print(f"[seg7] B T=2^{t}: mean={s['mean']:.4f} (shown {s['mean']:.1f}) min={s['lo']:.4f} max={s['hi']:.4f} "
          f"enc={s['enc']} dense_levels={s['dense']}")
for name, v, _ in TABLE2:
    print(f"[seg7] Table2 avg {name}: {v:.3f}")

# ------------------------------------------------------------------ style
COL = {"none_8x256": GREY_B, "freq_8x256": PURPLE_B, "hash_T18": HASHED, "dense_multi": BLUE_C}
T2_COL = {"hash": HASHED, "nerf": WHITE, "freq": PURPLE_B, "other": GREY_B}
DIM_BAR = GREY_D


def img_mob(path, height):
    m = ImageMobject(str(path))
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.scale_to_fit_height(height)
    return m


def card(lines, width, color=GREY_B, buff=0.16):
    """Rounded card around a left-aligned VGroup of lines."""
    body = VGroup(*lines).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
    if body.width > width - 2 * buff:
        print(f"[seg7] card body scaled {body.width:.2f} -> {width - 2 * buff:.2f}")
        body.scale_to_fit_width(width - 2 * buff)
    box = RoundedRectangle(width=width, height=body.height + 2 * buff, corner_radius=0.1,
                           stroke_color=color, stroke_width=1.5, fill_color="#161616", fill_opacity=1)
    body.move_to(box).align_to(box, LEFT).shift(RIGHT * buff)
    return VGroup(box, body)


class Seg7(SegScene):
    SEG = 7

    # -------- layout checks (printed at render time)
    def check_safe(self, where):
        for m in self.mobjects:
            if m.width < 1e-6 and m.height < 1e-6:
                continue
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
                print(f"[seg7] SAFE-AREA {where}: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    @staticmethod
    def check_overlap(where, named):
        """named: list of (name, mobject); print every pair whose bounding boxes intersect."""
        for i in range(len(named)):
            for j in range(i + 1, len(named)):
                (na, a), (nb, b) = named[i], named[j]
                if (a.get_left()[0] < b.get_right()[0] - 0.01 and b.get_left()[0] < a.get_right()[0] - 0.01 and
                        a.get_bottom()[1] < b.get_top()[1] - 0.01 and b.get_bottom()[1] < a.get_top()[1] - 0.01):
                    print(f"[seg7] OVERLAP {where}: {na} x {nb}")

    def construct(self):
        # ============================================================ s7_01
        self.cue("s7_01")
        title = zh("Experiment A", FS_TITLE, WHITE, weight=BOLD)
        title.move_to([SAFE_LEFT + title.width / 2, SAFE_TOP - title.height / 2, 0])
        tag = kind_tag("Our experiment")
        detail = zh(f"{IMG_W}×{IMG_H} test image | {fmt_int(STEPS)} steps | mean of {N_SEEDS} seeds | {GPU}, pure PyTorch",
                    FS_SMALL - 2, DIM)
        detail.move_to([SAFE_RIGHT - detail.width / 2, tag.get_bottom()[1] - 0.12 - detail.height / 2, 0])
        head = Group(title, tag, detail)

        ax = Axes(x_range=[0, STEPS, 2000], y_range=[5, 45, 5], x_length=7.75, y_length=4.9, tips=False,
                  axis_config=dict(color=DIM, stroke_width=2, tick_size=0.05))
        ax.move_to(ORIGIN)
        ax.shift(np.array([SAFE_LEFT + 0.72, -2.45, 0]) - ax.c2p(0, 5))
        xlabs = VGroup(*[zh(fmt_int(s), FS_SMALL - 2, DIM).next_to(ax.c2p(s, 5), DOWN, buff=0.12)
                         for s in range(0, STEPS + 1, 2000)])
        ylabs = VGroup(*[zh(str(v), FS_SMALL - 2, DIM).next_to(ax.c2p(0, v), LEFT, buff=0.12)
                         for v in (10, 20, 30, 40)])
        grid = VGroup(*[Line(ax.c2p(0, v), ax.c2p(STEPS, v), color=DIM, stroke_width=1).set_opacity(0.18)
                        for v in (10, 20, 30, 40)])
        x_title = zh("training steps", FS_SMALL, DIM).next_to(xlabs[-1], RIGHT, buff=0.25)
        y_title = zh("PSNR (dB)", FS_SMALL, DIM)
        y_title.move_to([ax.c2p(0, 45)[0] + 0.12 + y_title.width / 2, ax.c2p(0, 45)[1] + 0.05, 0])
        chart = VGroup(ax, xlabs, ylabs, grid, x_title, y_title)

        (r1,) = self.fit("s7_01", 1.0)
        self.play(FadeIn(title), FadeIn(tag), FadeIn(detail), Create(ax), FadeIn(xlabs), FadeIn(ylabs),
                  FadeIn(grid), FadeIn(x_title), FadeIn(y_title), run_time=min(1.2, r1))
        self.check_safe("s7_01")
        self.check_overlap("s7_01", [("title", title), ("tag", tag), ("detail", detail), ("y_title", y_title)])

        # -------- curves, end labels, inline names (built once; positions fixed)
        def line_for(m):
            s, mu, _, _ = CURVES[m]
            ln = VMobject().set_points_as_corners([ax.c2p(a, b) for a, b in zip(s, mu)])
            return ln.set_stroke(COL[m], 3.5)

        lines = {m: line_for(m) for m in SHOWN}
        s_f, _, lo_f, hi_f = CURVES["freq_8x256"]
        band = Polygon(*[ax.c2p(a, b) for a, b in zip(s_f, hi_f)],
                       *[ax.c2p(a, b) for a, b in zip(s_f[::-1], lo_f[::-1])])
        band.set_stroke(width=0).set_fill(PURPLE_B, 0.28)

        # end values: de-overlap vertically (keep order), short leader from the curve end
        x_end = ax.c2p(STEPS, 0)[0]
        ends = sorted(SHOWN, key=lambda m: FINAL[m])
        ys = [ax.c2p(STEPS, FINAL[m])[1] for m in ends]
        gap = 0.34
        pos = list(ys)
        for _ in range(20):
            for k in range(1, len(pos)):
                if pos[k] - pos[k - 1] < gap:
                    mid = (pos[k] + pos[k - 1]) / 2
                    pos[k - 1], pos[k] = mid - gap / 2, mid + gap / 2
        end_lab, leader = {}, {}
        for m, y_c, y_l in zip(ends, ys, pos):
            t = zh(f"{FINAL[m]:.1f}", FS_LABEL + 2, COL[m], weight=BOLD)
            t.move_to([x_end + 0.32 + t.width / 2, y_l, 0])
            end_lab[m] = t
            leader[m] = Line([x_end + 0.04, y_c, 0], [x_end + 0.26, y_l, 0], color=COL[m], stroke_width=1.5)

        def name_at(text, m, step_right, y_db, size=FS_SMALL):
            t = zh_markup(text, size, COL[m])
            p = ax.c2p(step_right, y_db)
            t.move_to([p[0] - t.width / 2, p[1], 0])
            return t

        mlp_a = lambda m: f"{META_A['methods'][m]['depth']}×{META_A['methods'][m]['width']}"
        names = {
            "none_8x256": name_at(f"no encoding (MLP {mlp_a('none_8x256')})", "none_8x256", 9800, 20.6),
            "freq_8x256": name_at(f"frequency (MLP {mlp_a('freq_8x256')})", "freq_8x256", 9800, 24.2),
            "hash_T18": name_at(f"hash T = 2<sup>{META_A['methods']['hash_T18']['log2T']}</sup>"
                                f" (MLP {mlp_a('hash_T18')})", "hash_T18", 9800, 35.4),
            "dense_multi": name_at(f"full grids, no hashing (MLP {mlp_a('dense_multi')})", "dense_multi",
                                   9800, 43.3),
        }
        # purple key in the empty area under the curves (not on the band): swatch + text
        band_note = zh(f"shaded: range over {N_SEEDS} seeds", FS_SMALL - 4, PURPLE_B)
        band_sw = Rectangle(width=0.3, height=0.18, stroke_width=0, fill_color=PURPLE_B, fill_opacity=0.5)
        band_key = VGroup(band_sw, band_note).arrange(RIGHT, buff=0.12)
        _kp = ax.c2p(5000, 10.5)
        band_key.move_to([_kp[0], _kp[1], 0])

        # right-hand panel
        PX = 3.3                                   # left edge of the right panel
        PW = SAFE_RIGHT - PX
        CARD_TOP = 0.05
        t_lines = [
            zh("ms per step", FS_SMALL - 2, DIM),
            zh_markup(f"frequency  <b>{MS_FREQ:.2f}</b> ms", FS_SMALL - 2, PURPLE_B),
            zh_markup(f"hash, T = 2<sup>{META_A['methods']['hash_T18']['log2T']}</sup>  <b>{MS_HASH18:.2f}</b> ms",
                      FS_SMALL - 2, HASHED),
            zh_markup(f"hash, T = 2<sup>{T_FOCUS}</sup>  <b>{MS_HASH14:.2f}</b> ms", FS_SMALL - 2, HASHED),
            zh_markup(f"frequency ≈ <b>{MS_RATIO18:.1f}×</b> hash", FS_SMALL - 2, WHITE),
            zh_markup(f"(<b>{MS_RATIO:.1f}×</b> vs. T = 2<sup>{T_FOCUS}</sup>)", FS_SMALL - 4, DIM),
        ]
        tcard = card(t_lines, PW)
        tcard.move_to([PX + PW / 2, CARD_TOP - tcard.height / 2, 0])

        # ============================================================ s7_02
        self.cue("s7_02")
        r1, r2, r3 = self.fit("s7_02", 2.2, 1.0, 1.2)
        # names fade in fast while the curves draw (AnimationGroup keeps the inner ratios)
        self.play(AnimationGroup(FadeIn(names["none_8x256"], run_time=0.2),
                                 FadeIn(names["freq_8x256"], run_time=0.2),
                                 Create(lines["none_8x256"], run_time=1.0),
                                 Create(lines["freq_8x256"], run_time=1.0),
                                 FadeIn(band, run_time=1.0)), run_time=r1)
        self.play(*[FadeIn(VGroup(leader[m], end_lab[m])) for m in ("none_8x256", "freq_8x256")],
                  FadeIn(band_key), run_time=r2)
        self.play(FadeIn(tcard, shift=LEFT * 0.2), run_time=r3)
        self.check_safe("s7_02")

        # ============================================================ s7_03
        self.cue("s7_03")
        crop_h = 1.8
        crop = img_mob(A_DIR / "recon" / "hash_T18_stepfinal_crop.png", crop_h)
        crop.move_to([PX + PW / 2, 2.3 - crop_h / 2, 0])
        crop_fr = SurroundingRectangle(crop, buff=0, color=HASHED, stroke_width=2)
        crop_t = zh_markup(f"hash T = 2<sup>{META_A['methods']['hash_T18']['log2T']}</sup>: small text",
                           FS_SMALL, HASHED).next_to(crop_fr, UP, buff=0.1)
        crop_s = zh(f"final | seed {RECON_SEED} | {CROP_BOX['w']}×{CROP_BOX['h']} px, enlarged",
                    FS_SMALL - 4, DIM)
        if crop_s.width > PW:
            crop_s.scale_to_fit_width(PW)
        crop_s.next_to(crop_fr, DOWN, buff=0.1)
        r1, r2 = self.fit("s7_03", 1.0, 1.0)
        self.play(AnimationGroup(Create(lines["hash_T18"], run_time=1.0), FadeIn(names["hash_T18"], run_time=0.3),
                                 FadeIn(crop, run_time=0.3), Create(crop_fr, run_time=0.3),
                                 FadeIn(crop_t, run_time=0.3), FadeIn(crop_s, run_time=0.3)), run_time=r1)
        self.play(FadeIn(VGroup(leader["hash_T18"], end_lab["hash_T18"])), run_time=r2)
        self.check_safe("s7_03")

        # ============================================================ s7_04
        self.cue("s7_04")
        best = max(SHOWN, key=lambda m: FINAL[m])
        assert best == "dense_multi"
        # narration (s7_04): "does just as well ... a gap smaller than the spread between repeated runs"
        top_t = zh("no worse", FS_SMALL, WHITE, weight=BOLD)
        top_box = SurroundingRectangle(top_t, buff=0.07, corner_radius=0.06, color=BLUE_C, stroke_width=2)
        # above the curve's name label (right-aligned): the spot above the end label collides with the crop title
        top_pill = VGroup(top_box, top_t).next_to(names[best], LEFT, buff=0.15)
        (r2,) = self.fit("s7_04", 1.0)
        self.play(AnimationGroup(FadeIn(names["dense_multi"], run_time=0.15),
                                 Create(lines["dense_multi"], run_time=1.0)), run_time=min(2.5, r2))
        (r3,) = self.fit("s7_04", 1.0, fill=0.3)
        self.play(FadeIn(VGroup(leader[best], end_lab[best])), FadeIn(top_pill, shift=DOWN * 0.1),
                  lines[best].animate.set_stroke(width=5), run_time=r3)
        self.check_safe("s7_04")
        lab_list = ([("name_" + m, names[m]) for m in SHOWN] + [("end_" + m, end_lab[m]) for m in SHOWN] +
                    [("top", top_pill), ("band_key", band_key), ("tcard", tcard), ("crop_t", crop_t),
                     ("crop_s", crop_s), ("crop", crop_fr), ("x_title", x_title), ("y_title", y_title),
                     ("detail", detail)])
        self.check_overlap("s7_04", lab_list)

        # ============================================================ s7_05
        self.cue("s7_05")
        p_lines = [
            zh("encoding parameters", FS_SMALL - 2, DIM),
            zh_markup(f"full grids  <b>{fmt_int(ENC_DENSE)}</b>", FS_SMALL - 2, BLUE_C),
            zh_markup(f"hash T = 2<sup>{META_A['methods']['hash_T18']['log2T']}</sup>  <b>{fmt_int(ENC_T18)}</b>",
                      FS_SMALL - 2, HASHED),
            zh(f"Image: only {IMG_W}×{IMG_H},", FS_SMALL - 2, WHITE),
            zh("so full grids fit", FS_SMALL - 2, WHITE),
        ]
        pcard = card(p_lines, PW, color=BLUE_C)
        pcard.move_to([PX + PW / 2, CARD_TOP - pcard.height / 2, 0])
        (r1,) = self.fit("s7_05", 1.0)
        self.play(FadeOut(tcard), FadeIn(pcard, shift=LEFT * 0.2), run_time=min(1.0, r1))
        self.check_safe("s7_05")
        self.check_overlap("s7_05", [("pcard", pcard), ("crop_t", crop_t), ("crop", crop_fr), ("detail", detail)])
        # narration: "image only 1024 by 1024 ... full grids fit anyway ... hashing pays off only when the
        # grids do not fit": light the image line, then the two parameter counts, then the two curves
        # that end almost on top of each other
        r_img, r_full, r_hash, r_end = self.fit("s7_05", 1.0, 1.0, 1.0, 1.3)
        # card lines: colour change, barely any scaling (they nearly fill the card's width)
        self.play(Indicate(VGroup(p_lines[3], p_lines[4]), color=HL, scale_factor=1.02), run_time=r_img)
        self.play(Indicate(p_lines[1], color=HL, scale_factor=1.03), run_time=r_full)
        self.play(Indicate(p_lines[2], color=WHITE, scale_factor=1.03), run_time=r_hash)
        self.play(*[lines[m].animate(rate_func=there_and_back).set_stroke(width=9) for m in ("dense_multi", "hash_T18")],
                  Indicate(VGroup(end_lab["dense_multi"], end_lab["hash_T18"]), color=WHITE, scale_factor=1.3),
                  run_time=r_end)

        # ============================================================ s7_06
        self.cue("s7_06")
        title6 = zh("Hash table size T vs. quality", FS_TITLE, WHITE, weight=BOLD)
        title6.move_to([SAFE_LEFT + title6.width / 2, SAFE_TOP - title6.height / 2, 0])
        detail6 = zh(f"Experiment B: only T changes | mean of {len(META_B['seeds'])} seeds (thin line = min to max)",
                     FS_SMALL - 2, DIM)
        detail6.move_to([SAFE_LEFT + detail6.width / 2, title6.get_bottom()[1] - 0.1 - detail6.height / 2, 0])

        PITCH, X0, CS = 1.75, -4.95, 1.38
        xs = {t: X0 + k * PITCH for k, t in enumerate(SWEEP_T)}
        Y_LO, Y_HI, YB, YT = 15, 45, -2.5, 0.72
        yv = lambda v: YB + (v - Y_LO) / (Y_HI - Y_LO) * (YT - YB)
        crops6 = Group()
        frames6 = VGroup()
        for t in SWEEP_T:
            im = img_mob(B_DIR / "recon" / f"T{t}_crop.png", CS).move_to([xs[t], 1.76, 0])
            fr = SurroundingRectangle(im, buff=0, color=HL if t == T_FOCUS else GREY_B,
                                      stroke_width=3 if t == T_FOCUS else 1.5)
            crops6.add(im)
            frames6.add(fr)
        y_axis6 = Line([X0 - 0.75, YB, 0], [X0 - 0.75, YT, 0], color=DIM, stroke_width=2)
        x_axis6 = Line([X0 - 0.75, YB, 0], [xs[SWEEP_T[-1]] + 0.6, YB, 0], color=DIM, stroke_width=2)
        yt6 = VGroup()
        for v in (20, 30, 40):
            yt6.add(Line([X0 - 0.8, yv(v), 0], [X0 - 0.75, yv(v), 0], color=DIM, stroke_width=2))
            yt6.add(zh(str(v), FS_SMALL - 2, DIM).next_to([X0 - 0.8, yv(v), 0], LEFT, buff=0.08))
            yt6.add(Line([X0 - 0.75, yv(v), 0], [xs[SWEEP_T[-1]] + 0.6, yv(v), 0], color=DIM,
                         stroke_width=1).set_opacity(0.18))
        xt6 = VGroup(*[MathTex(f"2^{{{t}}}", font_size=30, color=HL if t == T_FOCUS else DIM)
                       .move_to([xs[t], YB - 0.28, 0]) for t in SWEEP_T])
        ylab6 = zh("final PSNR (dB)", FS_SMALL, DIM)
        ylab6.move_to([X0 - 0.75 + 0.1 + ylab6.width / 2, YT + 0.2, 0])
        xlab6 = zh("T (max slots per level, log scale)", FS_SMALL - 2, DIM)
        xlab6.move_to([SAFE_RIGHT - xlab6.width / 2, YB + 0.25, 0])
        poly = VMobject().set_points_as_corners([[xs[t], yv(SWEEP[t]["mean"]), 0] for t in SWEEP_T])
        poly.set_stroke(WHITE, 3)
        dots6 = VGroup(*[Dot([xs[t], yv(SWEEP[t]["mean"]), 0], radius=0.07,
                             color=HL if t == T_FOCUS else WHITE) for t in SWEEP_T])
        bars6 = VGroup(*[Line([xs[t], yv(SWEEP[t]["lo"]), 0], [xs[t], yv(SWEEP[t]["hi"]), 0],
                              color=GREY_B, stroke_width=2) for t in SWEEP_T])
        vals6 = VGroup(*[zh(f"{SWEEP[t]['mean']:.1f}", FS_SMALL, HL if t == T_FOCUS else TXT)
                         .next_to([xs[t], yv(SWEEP[t]["hi"]), 0], UP, buff=0.1) for t in SWEEP_T])
        # T = 2^14 annotation: parameters relative to the full grid
        ann = VGroup(zh_markup(f"T = 2<sup>{T_FOCUS}</sup>: <b>{PCT_T14:.0f}%</b> of the parameters", FS_LABEL, HL),
                     zh(f"{fmt_int(ENC_T14)} ÷ {fmt_int(ENC_DENSE)} (full grids)", FS_SMALL - 2, DIM))
        ann.arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        ann.move_to([xs[T_FOCUS] + 0.35 + ann.width / 2, yv(SWEEP[T_FOCUS]["mean"]) - 0.95, 0])
        ann_arrow = Arrow(ann.get_left() + LEFT * 0.05 + UP * 0.12, dots6[SWEEP_T.index(T_FOCUS)].get_center(),
                          buff=0.1, color=HL, stroke_width=2.5, max_tip_length_to_length_ratio=0.25)
        t_full = SWEEP_T[-1]
        full_note = zh(f"all {SWEEP[t_full]['dense']} levels 1:1 = full grids", FS_SMALL - 2, BLUE_C)
        full_note.move_to([SAFE_RIGHT - full_note.width / 2, yv(SWEEP[t_full]["lo"]) - 0.45, 0])

        tag6 = kind_tag("Our experiment")
        old = Group(*self.mobjects)
        self.play(FadeOut(old), run_time=min(0.4, 0.1 * self.left("s7_06")))
        w = self.fit("s7_06", 0.0, 0.5, 1.5, 1.0)
        # frame + crops fade in fast; the line starts drawing at once and finishes at ~2.4 s
        self.play(AnimationGroup(
            *[FadeIn(m, run_time=0.35) for m in (title6, tag6, detail6, crops6, frames6, yt6, xt6, ylab6, xlab6)],
            Create(y_axis6, run_time=0.35), Create(x_axis6, run_time=0.35),
            Create(poly, run_time=1.0), FadeIn(bars6, run_time=1.0),
            LaggedStart(*[FadeIn(d, scale=0.5) for d in dots6], lag_ratio=0.15, run_time=1.0),
            LaggedStart(*[FadeIn(v) for v in vals6], lag_ratio=0.15, run_time=1.0)),
            run_time=min(2.4, w[1] + w[2]))
        (r_ann,) = self.fit("s7_06", 1.0, fill=0.4)
        self.play(FadeIn(ann, shift=UP * 0.1), GrowArrow(ann_arrow), FadeIn(full_note), run_time=r_ann)
        self.check_safe("s7_06")
        self.check_overlap("s7_06", [("title6", title6), ("tag", tag6), ("detail6", detail6), ("ann", ann),
                                     ("full_note", full_note), ("xlab6", xlab6), ("ylab6", ylab6)] +
                           [(f"val{t}", v) for t, v in zip(SWEEP_T, vals6)] +
                           [(f"crop{t}", f) for t, f in zip(SWEEP_T, frames6)])

        # ============================================================ s7_07
        self.cue("s7_07")
        title7 = zh("The paper's results", FS_TITLE, WHITE, weight=BOLD)
        title7.move_to([SAFE_LEFT + title7.width / 2, SAFE_TOP - title7.height / 2, 0])
        sub7 = zh("NeRF: 3D from photos | Table 2 avg. column: mean PSNR over 8 synthetic scenes (dB)", FS_SMALL, DIM)
        sub7.move_to([SAFE_LEFT + sub7.width / 2, title7.get_bottom()[1] - 0.2 - sub7.height / 2, 0])
        src7 = source_tag("Redrawn from arXiv:2201.05989 Table 2, p.10")
        from_note = zh("NeRF, mip-NeRF, NSVF: numbers from their own papers", FS_SMALL - 2, DIM)
        from_note.move_to([SAFE_LEFT + from_note.width / 2, SAFE_BOTTOM + from_note.height / 2, 0])
        # where the renamed rows are in the paper (it calls them 'Ours')
        ours_note = zh("Instant-NGP rows = 'Ours' in the paper", FS_SMALL - 2, DIM)
        ours_note.move_to([SAFE_LEFT + ours_note.width / 2,
                           from_note.get_top()[1] + 0.08 + ours_note.height / 2, 0])
        notes7 = VGroup(ours_note, from_note)

        V0, V1 = 20.0, 34.0
        LAB_FS = FS_SMALL                          # row names (longer since the rename): one step smaller
        LAB_GAP = 0.2                              # row name -> bar start
        lab_w = max(zh(name, LAB_FS).width for name, _, _ in TABLE2)
        # bar start: as before (-1.95) unless the widest row name needs more room inside the safe area;
        # bar end pulled in a little (was 2.75) so the s7_10 gap bracket fits left of the purple note
        BX0, BX1 = max(-1.95, SAFE_LEFT + lab_w + LAB_GAP + 0.02), 2.6
        print(f"[seg7] Table2 widest row name {lab_w:.3f} -> bar start BX0 = {BX0:.3f}")
        bx = lambda v: BX0 + (v - V0) / (V1 - V0) * (BX1 - BX0)
        ROW0, RP, BH = 2.25, 0.44, 0.3
        row_y = [ROW0 - k * RP for k in range(len(TABLE2))]
        AX_Y = row_y[-1] - 0.38
        bars7, labs7, vals7 = VGroup(), VGroup(), VGroup()
        for k, (name, v, kind) in enumerate(TABLE2):
            b = Rectangle(width=bx(v) - BX0, height=BH, stroke_width=0, fill_color=DIM_BAR, fill_opacity=0.9)
            b.move_to([BX0 + b.width / 2, row_y[k], 0])
            lab = zh(name, LAB_FS, GREY_B)
            lab.move_to([BX0 - LAB_GAP - lab.width / 2, row_y[k], 0])
            val = zh(f"{v:.3f}", FS_SMALL + 1, GREY_B)
            val.move_to([bx(v) + 0.1 + val.width / 2, row_y[k], 0])
            bars7.add(b)
            labs7.add(lab)
            vals7.add(val)
        seps = VGroup(*[Line([labs7.get_left()[0], (row_y[k - 1] + row_y[k]) / 2, 0],
                             [BX1 + 0.4, (row_y[k - 1] + row_y[k]) / 2, 0], color=DIM, stroke_width=1)
                        .set_opacity(0.5) for k in GROUP_BREAKS])
        axis7 = Line([BX0, AX_Y, 0], [BX1 + 0.1, AX_Y, 0], color=DIM, stroke_width=2)
        ticks7 = VGroup()
        for v in range(int(V0), int(V1) + 1, 2):
            ticks7.add(Line([bx(v), AX_Y, 0], [bx(v), AX_Y - 0.07, 0], color=DIM, stroke_width=2))
            ticks7.add(zh(str(v), FS_SMALL - 4, DIM).next_to([bx(v), AX_Y - 0.07, 0], DOWN, buff=0.05))
        brk = VGroup(*[Line([-0.05, -0.1, 0], [0.05, 0.1, 0], color=WHITE, stroke_width=2).shift(RIGHT * dx)
                       for dx in (-0.045, 0.045)])
        brk_bg = Rectangle(width=0.1, height=0.12, stroke_width=0, fill_color=BG, fill_opacity=1)
        brk_g = VGroup(brk_bg, brk).move_to([BX0 + 0.12, AX_Y, 0])
        brk_t = zh("broken axis: starts at 20 dB", FS_SMALL - 4, DIM)
        brk_t.move_to([BX0 - 0.2 - brk_t.width / 2, AX_Y - 0.1, 0])
        chart7 = VGroup(bars7, labs7, vals7, seps, axis7, ticks7, brk_g, brk_t)

        old = Group(*self.mobjects)
        self.play(FadeOut(old), run_time=min(0.4, 0.1 * self.left("s7_07")))
        r1, r2 = self.fit("s7_07", 0.6, 1.0)
        self.play(FadeIn(title7), FadeIn(src7), FadeIn(sub7), run_time=r1)
        self.play(FadeIn(chart7), FadeIn(notes7), run_time=r2)
        self.check_safe("s7_07")
        self.check_overlap("s7_07", [("ours_note", ours_note), ("from_note", from_note), ("brk_t", brk_t),
                                     ("ticks7", ticks7), ("src7", src7)] +
                           [(f"lab{k}", l) for k, l in enumerate(labs7)])

        def light(i, extra=()):
            name, v, kind = TABLE2[i]
            c = T2_COL[kind]
            return [bars7[i].animate.set_fill(c, 0.95), labs7[i].animate.set_color(WHITE),
                    vals7[i].animate.set_color(c).set_opacity(1), *extra]

        idx = {name: k for k, (name, _, _) in enumerate(TABLE2)}

        # ============================================================ s7_08
        self.cue("s7_08")
        i_nerf = idx["NeRF (~hours)"]
        # NeRF reference line, drawn only across rows whose bars extend past it (never over a value label)
        x_ref = bx(T2["NeRF (~hours)"])
        i_15s = idx["Instant-NGP: Hash (15 s)"]
        assert all(TABLE2[k][1] > T2["NeRF (~hours)"] for k in range(i_15s, i_nerf))
        ref = DashedLine([x_ref, row_y[i_15s] + BH / 2, 0], [x_ref, row_y[i_nerf] - BH / 2, 0],
                         color=WHITE, stroke_width=2, dash_length=0.07).set_opacity(0.8).set_z_index(3)
        r1, r2 = self.fit("s7_08", 1.0, 1.0)
        self.play(*light(i_nerf), run_time=min(1.0, r1))
        self.play(Create(ref), run_time=r2)

        # ============================================================ s7_09
        self.cue("s7_09")
        r1, r2 = self.fit("s7_09", 1.0, 1.0)
        self.play(*light(idx["Instant-NGP: Hash (15 s)"]), run_time=min(1.0, r1))
        self.play(*light(idx["Instant-NGP: Hash (5 min)"]), run_time=r2)

        # ============================================================ s7_10
        self.cue("s7_10")
        i_f5 = idx["Instant-NGP code: Frequency (5 min)"]
        i_h5 = idx["Instant-NGP: Hash (5 min)"]
        note10 = VGroup(zh("Same implementation,", FS_SMALL - 2, PURPLE_B),
                        zh("frequency encoding,", FS_SMALL - 2, PURPLE_B),
                        zh("MLP enlarged to match", FS_SMALL - 2, PURPLE_B),
                        zh("(the original NeRF's MLP)", FS_SMALL - 4, DIM)).arrange(DOWN, buff=0.07, aligned_edge=LEFT)
        # gap between the two 5-minute rows, computed from the two numbers already on screen
        gap10 = T2[TABLE2[i_h5][0]] - T2[TABLE2[i_f5][0]]
        print(f"[seg7] Table2 gap hash 5 min - frequency 5 min = {gap10:.6f} (shown {gap10:.3f} dB)")
        y_h5, y_f5 = row_y[i_h5], row_y[i_f5]
        x_br = max(vals7[k].get_right()[0] for k in range(i_h5, i_f5 + 1)) + 0.15
        x_h5, x_f5 = vals7[i_h5].get_right()[0] + 0.06, vals7[i_f5].get_right()[0] + 0.06
        gap_br = VMobject().set_points_as_corners([[x_h5, y_h5, 0], [x_br, y_h5, 0],
                                                   [x_br, y_f5, 0], [x_f5, y_f5, 0]])
        gap_br.set_stroke(WHITE, 2, opacity=0.85).set_fill(opacity=0)
        # purple note: as before (BX1 + 1.0, kept inside the safe area), but its bar stays right of the bracket
        note_min_l = x_br + 0.27
        if note10.width > SAFE_RIGHT - note_min_l:
            print(f"[seg7] note10 scaled {note10.width:.2f} -> {SAFE_RIGHT - note_min_l:.2f}")
            note10.scale_to_fit_width(SAFE_RIGHT - note_min_l)
        note_l = max(note_min_l, min(BX1 + 1.0, SAFE_RIGHT - note10.width))
        note10.move_to([note_l + note10.width / 2, (row_y[i_f5] + row_y[-1]) / 2 + 0.1, 0])
        brace10 = Line(note10.get_corner(UL) + LEFT * 0.12, note10.get_corner(DL) + LEFT * 0.12,
                       color=PURPLE_B, stroke_width=2)
        gap_lab = zh(f"{gap10:.3f} dB gap", FS_SMALL - 2, WHITE)
        gap_lab.move_to([x_br + 0.12 + gap_lab.width / 2, (y_h5 + y_f5) / 2, 0])
        # bounding boxes of the bracket's three strokes, for the overlap check only
        gap_parts = [("gap_top", Line([x_h5, y_h5, 0], [x_br, y_h5, 0])),
                     ("gap_v", Line([x_br, y_h5, 0], [x_br, y_f5, 0])),
                     ("gap_bot", Line([x_br, y_f5, 0], [x_f5, y_f5, 0]))]

        def pulse(i):
            """the bar swells and brightens, then returns to its lit state."""
            return [bars7[i].animate(rate_func=there_and_back).stretch(1.35, 1).set_fill(WHITE, 1),
                    Indicate(vals7[i], color=HL, scale_factor=1.0)]   # colour only: scaling made the value touch its bar

        (r1,) = self.fit("s7_10", 1.0)
        self.play(*light(i_f5), FadeIn(note10, shift=LEFT * 0.15), Create(brace10), run_time=min(1.0, r1))
        # rest of the sentence: hash 5 min vs. frequency 5 min pulse in turn, then the gap is drawn,
        # then "reaches only 30.1" lands on the frequency value
        r_p1, r_p2, r_gap, r_end = self.fit("s7_10", 1.0, 1.0, 1.5, 1.3)
        self.play(*pulse(i_h5), run_time=r_p1)
        self.play(*pulse(i_f5), run_time=r_p2)
        self.play(AnimationGroup(Create(gap_br, run_time=1.0), FadeIn(gap_lab, shift=LEFT * 0.1, run_time=0.6),
                                 lag_ratio=0.5), run_time=r_gap)
        self.play(Indicate(vals7[i_f5], color=PURPLE_B, scale_factor=1.0),
                  Indicate(gap_lab, color=PURPLE_B, scale_factor=1.0), run_time=r_end)
        self.check_safe("s7_10")
        self.check_overlap("s7_10", [("note10", note10), ("brace10", brace10), ("src7", src7),
                                     ("from_note", from_note), ("ours_note", ours_note),
                                     ("brk_t", brk_t), ("sub7", sub7), ("gap_lab", gap_lab)] + gap_parts +
                           [(f"val{k}", v) for k, v in enumerate(vals7)] +
                           [(f"lab{k}", l) for k, l in enumerate(labs7)])

        # ============================================================ s7_11
        self.cue("s7_11")
        c1 = zh("Fast, and not just good engineering:", FS_TITLE, WHITE)
        c2 = zh("hash encoding + small MLP", FS_TITLE + 12, HL, weight=BOLD)
        card11 = VGroup(c1, c2).arrange(DOWN, buff=0.45).move_to([0, 0.35, 0])
        src11 = source_tag("arXiv:2201.05989 §5.4, p.10")
        old = Group(*self.mobjects)
        self.play(FadeOut(old), run_time=min(0.4, 0.1 * self.left("s7_11")))
        r2, r3 = self.fit("s7_11", 1.0, 1.0)
        self.play(AnimationGroup(FadeIn(c1, run_time=0.5), FadeIn(src11, run_time=0.5),
                                 FadeIn(c2, shift=UP * 0.15, run_time=1.0)), run_time=min(1.1, r2))
        self.play(Indicate(c2, color=HL, scale_factor=1.05), run_time=min(1.0, r3))
        self.check_safe("s7_11")

        self.finish()
