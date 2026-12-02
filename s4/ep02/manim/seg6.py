"""Segment 6: the table goes 3D -- 8 corners, two small MLPs, does direction matter? (s6_01 .. s6_06)

    python render.py 6 [--draft]

Every paper number on screen is a named constant below with its facts.md line; every number we
derive (trilinear weights, 16 x 8 = 128, 16 x 2 = 32, the ablation gaps) is computed here and printed.
s6_06 (experiment F) is decided by the experiment output, see load_f_decision() / load_f_data().
Layout tests of the F branches: env EP02_EXP_DIR=<scratch folder> (common.py); never fake files in exp/.
"""
import csv
import json
import math
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ====================================================================== paper numbers (facts.md)
# NeRF Fig. 7, p.18 (facts.md §3.2, lines 93-97; text version p.5 §3, line 86)
NERF_PE_X_DIM = 60          # gamma(x) input width (line 93)
NERF_TRUNK_LAYERS = 8       # fully-connected ReLU layers (line 93)
NERF_WIDTH = 256            # channels per trunk layer (line 93)
NERF_SKIP_AT = 5            # gamma(x) concatenated at the fifth layer (line 94)
NERF_FEAT_DIM = 256         # extra layer: sigma + 256-d feature vector (line 95)
NERF_PE_D_DIM = 24          # gamma(d) (line 96)
NERF_HEAD_WIDTH = 128       # one 128-channel ReLU layer (line 96)
# Instant-NGP §3 p.4 (facts.md §9.1)
NGP_D = 3                                   # x in R^d, d = 3 -> 2^d corners (line 247)
NGP_PRIMES = (1, 2654435761, 805459861)     # pi_1 := 1, pi_2, pi_3 (line 250)
NGP_L, NGP_F = 16, 2                        # Table 1, p.4 (facts.md §9.2 lines 256-257)
# Instant-NGP §5.4 p.9 (facts.md §9.3)
NGP_DENSITY_OUT = 16        # density MLP outputs 16 values, first = log-space density (line 265)
NGP_SH_COEFFS = 16          # first 16 SH coefficients of the view direction (line 266)
NGP_DENSITY_HIDDEN = 1      # 1-hidden-layer density MLP (line 268)
NGP_COLOR_HIDDEN = 2        # 2-hidden-layer color MLP (line 268)
NGP_MLP_WIDTH = 64          # both 64 neurons wide (line 268)
# NeRF Table 2, p.14 (facts.md §8.4 lines 219, 218, 225) -- PSNR, mean of 8 synthetic scenes
ABLATION = [("Complete model", "31.01"),            # row 9 (line 225)
            ("No positional encoding", "28.77"),    # row 2 (line 218)
            ("No view dependence", "27.66")]        # row 3 (line 219)

# ====================================================================== computed numbers
CORNERS_PER_LEVEL = 2 ** NGP_D                      # 8
LOOKUPS = NGP_L * CORNERS_PER_LEVEL                 # 128 (facts.md line 252, Computed)
ENC_DIM = NGP_L * NGP_F                             # 32  (facts.md line 252, Computed)
assert (CORNERS_PER_LEVEL, LOOKUPS, ENC_DIM) == (8, 128, 32)

# NeRF p.13 §6.4, full sentence: "In rows 2-4 we remove these three components one at a time from the full
# model, observing that positional encoding (row 2) and view-dependence (row 3) provide the largest
# quantitative benefit followed by hierarchical sampling (row 4)." (pdftotext -layout -f 13 -l 13; facts.md 227)
NERF_64_QUOTE = ("“positional encoding (row 2) and view-dependence (row 3) "
                 "provide the largest quantitative benefit”")
ABL_FULL = Decimal(ABLATION[0][1])
ABL_GAP = [Decimal(v) - ABL_FULL for _, v in ABLATION]   # 0, -2.24, -3.35 (exact decimal)

# query point inside one cell (fractions of the cell), 2D recall uses (fx, fy)
Q3 = (0.62, 0.38, 0.30)
CORNERS3 = [(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]


def trilinear_weights(f):
    fx, fy, fz = f
    return {(i, j, k): (fx if i else 1 - fx) * (fy if j else 1 - fy) * (fz if k else 1 - fz)
            for (i, j, k) in CORNERS3}


def bilinear_weights(fx, fy):
    return {(i, j): (fx if i else 1 - fx) * (fy if j else 1 - fy) for j in (0, 1) for i in (0, 1)}


W3 = trilinear_weights(Q3)
W2 = bilinear_weights(Q3[0], Q3[1])
assert abs(sum(W3.values()) - 1) < 1e-12 and abs(sum(W2.values()) - 1) < 1e-12

# three illustrative levels: the coarse cell and the finer cells (2x, 4x) that contain the same point
LEVEL_RES = [1, 2, 4]
LEVEL_NAMES = ["coarse", "mid", "fine"]
# one hue, three lightnesses (not in the episode palette; LV_COLS' BLUE_C/TEAL_C mean sigma/T here)
LV_COLS = [PURPLE_D, PURPLE_B, "#EBD9F7"]                # coarse (dark) -> fine (light), clear steps at 480p


def level_cell(res):
    idx = tuple(math.floor(q * res) for q in Q3)
    frac = tuple(q * res - i for q, i in zip(Q3, idx))
    return tuple(i / res for i in idx), 1 / res, frac


LEVELS = [level_cell(r) for r in LEVEL_RES]
LEVEL_W = [trilinear_weights(fr) for _, _, fr in LEVELS]
for w in LEVEL_W:
    assert abs(sum(w.values()) - 1) < 1e-12

print(f"[seg6] NeRF Fig.7: gamma(x) {NERF_PE_X_DIM}, {NERF_TRUNK_LAYERS} x {NERF_WIDTH}, skip at {NERF_SKIP_AT}, "
      f"feature {NERF_FEAT_DIM}, gamma(d) {NERF_PE_D_DIM}, head {NERF_HEAD_WIDTH}")
print(f"[seg6] NGP primes {NGP_PRIMES}; L={NGP_L} F={NGP_F}: {NGP_L} x {CORNERS_PER_LEVEL} = {LOOKUPS} lookups, "
      f"{NGP_L} x {NGP_F} = {ENC_DIM} numbers")
print(f"[seg6] NGP MLPs: density {NGP_DENSITY_HIDDEN}x{NGP_MLP_WIDTH} -> {NGP_DENSITY_OUT}; "
      f"color {NGP_COLOR_HIDDEN}x{NGP_MLP_WIDTH}, + SH {NGP_SH_COEFFS}")
print(f"[seg6] bilinear (fx,fy)=({Q3[0]},{Q3[1]}) weights {{{', '.join(f'{c}: {w:.4f}' for c, w in W2.items())}}} "
      f"sum={sum(W2.values()):.12f}")
print(f"[seg6] trilinear q={Q3} weights {{{', '.join(f'{c}: {w:.4f}' for c, w in W3.items())}}} "
      f"sum={sum(W3.values()):.12f}")
for (lo, s, fr), w, nm in zip(LEVELS, LEVEL_W, LEVEL_NAMES):
    print(f"[seg6] level {nm}: cell min {lo} size {s} frac {tuple(round(v, 4) for v in fr)} "
          f"sum w={sum(w.values()):.12f}")
print(f"[seg6] Table 2 PSNR {[(n, v) for n, v in ABLATION]}; gaps (Computed) {[str(g) for g in ABL_GAP]}")

# ====================================================================== experiment F (pending data)
# Verdict file written by exp/summarize.py: {"F_show": true|false|null, "F_sphere_diff_db": ..., two stds}.
#   F_show is True  -> SPEC threshold 2 met: load the recon images and numbers, show the comparison
#   F_show is False -> SPEC threshold 11: no F picture or card (hold on the ablation chart)
#   anything else (file missing, null, not a bool) -> undecided: show-branch layout, every slot a
#   pending_box, NOTHING from F/ is loaded (showing real images before the verdict would pre-empt it)
# Layout tests: set EP02_EXP_DIR (common.py) to a scratch folder; never put stand-in files in exp/.
F_JUDGEMENT_REL = "judgement.json"     # path under exp/
F_JUDGEMENT_KEY = "F_show"
F_SPHERE_NAME = "sphere"               # data/transforms.json id_names value of the sphere
F_HIGHLIGHT_MIN_RGB = 0.6              # same rule as F/meta.json "highlight_rule" (min(R,G,B) > 0.6 on the sphere)
F_VERDICT_RAW = {}


def load_f_decision():
    """Return "show" (F_show is True), "hold" (F_show is False) or "undecided" (anything else)."""
    p = need(F_JUDGEMENT_REL)
    v = None
    if p is not None:
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            v = j.get(F_JUDGEMENT_KEY)
            F_VERDICT_RAW.update(j)
            print(f"[seg6] verdict {F_JUDGEMENT_REL}: "
                  + ", ".join(f"{k}={j[k]!r}" for k in j if str(k).startswith("F_")))
        except (OSError, ValueError, AttributeError) as e:
            print(f"[seg6] verdict {F_JUDGEMENT_REL} unreadable: {e}")
    if v is True:
        return "show"
    if v is False:
        return "hold"
    print("=" * 72)
    print(f"MISSING-DATA {F_JUDGEMENT_REL}:{F_JUDGEMENT_KEY} (undecided; got {v!r}) -> pending boxes only")
    print("=" * 72)
    return "undecided"


def _sphere_crop(view):
    """Square crop (x0, y0, x1, y1) around the GT sphere of test view ``view``, from data/transforms.json."""
    tp = need("data/transforms.json")
    if tp is None:
        return None, None
    tf = json.loads(tp.read_text(encoding="utf-8"))
    sid = next((int(k) for k, v in tf["id_names"].items() if v == F_SPHERE_NAME), None)
    frame = next((f for f in tf["frames"]["test"] if f["index"] == view), None)
    if sid is None or frame is None:
        print(f"MISSING-DATA data/transforms.json (sphere id or test view {view})")
        return None, None
    ip = need("data/" + frame["ids"])
    if ip is None:
        return None, None
    ids = np.asarray(PILImage.open(ip))
    ys, xs = np.nonzero(ids == sid)
    if xs.size == 0:
        print(f"[seg6] view {view}: no sphere pixels, showing the full image")
        return None, ids == sid
    h, w = ids.shape
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.5 * 1.35 + 4
    half = min(half, min(h, w) / 2)
    x0 = int(round(min(max(cx - half, 0), w - 2 * half)))
    y0 = int(round(min(max(cy - half, 0), h - 2 * half)))
    s = int(round(2 * half))
    return (x0, y0, x0 + s, y0 + s), ids == sid


def load_f_data():
    """Everything s6_06 (show branch) needs; None for whatever does not exist yet."""
    out = dict(view=None, img={}, crop=None, hl=None, mean=None, sd=None, drop=None)
    mp = need("F/meta.json")
    if mp is not None:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        views = meta.get("recon_views") or []
        if views:
            out["view"] = int(views[-1])        # recon_rule: 2 fixed C1 views + the highlight view (last)
            sc = meta.get("highlight_scores") or {}
            best = max((int(k) for k in sc if int(k) not in views[:-1]), key=lambda k: sc[str(k)], default=None)
            print(f"[seg6] F highlight view {out['view']} (meta recon_views {views}; best highlight score "
                  f"outside the fixed views: {best}; rule: {meta.get('highlight_rule')})")
            if best is not None and best != out["view"]:
                print("[seg6] WARNING F highlight view disagrees with highlight_scores")
        else:
            print("MISSING-DATA F/meta.json:recon_views")
    if out["view"] is not None:
        for key, stem in (("gt", "gt"), ("with", "with_dir"), ("no", "no_dir")):
            out["img"][key] = need(f"F/recon/{stem}_view{out['view']}.png")
        out["crop"], sphere_mask = _sphere_crop(out["view"])
        if out["img"].get("gt") is not None and sphere_mask is not None:
            gt = np.asarray(PILImage.open(out["img"]["gt"]).convert("RGB")) / 255.0
            m = sphere_mask & (gt.min(-1) > F_HIGHLIGHT_MIN_RGB)
            if m.any():
                ys, xs = np.nonzero(m)
                out["hl"] = (float(xs.mean()), float(ys.mean()), int(m.sum()))
                print(f"[seg6] F GT highlight centroid (px) {out['hl']}")
    else:
        print("MISSING-DATA F/recon/{gt,with_dir,no_dir}_view{id}.png (view id unknown)")
    vp = need("F/viewdep.csv")
    if vp is not None:
        g = {}
        with open(vp, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                g.setdefault((r["variant"], r["region"]), []).append(float(r["psnr_db"]))
        a, b = g.get(("with_dir", "sphere"), []), g.get(("no_dir", "sphere"), [])
        if len(a) > 1 and len(b) > 1:
            a, b = np.array(a), np.array(b)
            out["mean"] = {"with": float(a.mean()), "no": float(b.mean())}
            out["sd"] = {"with": float(a.std(ddof=1)), "no": float(b.std(ddof=1))}
            out["drop"] = out["mean"]["with"] - out["mean"]["no"]
            print(f"[seg6] F sphere PSNR with_dir {a.tolist()} mean {a.mean():.4f} sd {a.std(ddof=1):.4f}; "
                  f"no_dir {b.tolist()} mean {b.mean():.4f} sd {b.std(ddof=1):.4f}; drop {out['drop']:.4f} "
                  f"(threshold 2 x max sd = {2 * max(a.std(ddof=1), b.std(ddof=1)):.4f})")
            jd = F_VERDICT_RAW.get("F_sphere_diff_db")
            if isinstance(jd, (int, float)):
                print(f"[seg6] F cross-check vs {F_JUDGEMENT_REL} F_sphere_diff_db={jd}: "
                      f"{'ok' if abs(jd - out['drop']) < 6e-4 else 'MISMATCH (csv ' + format(out['drop'], '.4f') + ')'}")
            for reg in ("all", "rest"):
                for v in ("with_dir", "no_dir"):
                    if g.get((v, reg)):
                        print(f"[seg6] F {v} {reg} PSNR mean {np.mean(g[(v, reg)]):.4f}")
            sp = need("summary.md")
            if sp is not None:
                mt = re.search(r"球區域 PSNR 差 ([-\d.]+) dB（with_dir ([\d.]+) − no_dir ([\d.]+)）",
                               sp.read_text(encoding="utf-8"))
                if mt:
                    ok = (abs(float(mt[1]) - out["drop"]) < 6e-4 and abs(float(mt[2]) - a.mean()) < 6e-4
                          and abs(float(mt[3]) - b.mean()) < 6e-4)
                    print(f"[seg6] F cross-check vs summary.md: {'ok' if ok else 'MISMATCH ' + str(mt.groups())}")
                else:
                    print("[seg6] F cross-check: summary.md has no F verdict line")
        else:
            print("MISSING-DATA F/viewdep.csv (sphere rows for both variants, >= 2 seeds)")
    return out


F_STATE = load_f_decision()
F_SHOW = F_STATE != "hold"                       # undecided keeps the show layout, with pending boxes
F_DATA = load_f_data() if F_STATE == "show" else None
print(f"[seg6] F branch: {dict(show='SHOW comparison (verdict True)', hold='NO F visuals (verdict False, SPEC 11)', undecided='SHOW layout, all DATA PENDING (verdict undecided)')[F_STATE]}")


# ====================================================================== helpers
def tex_int(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


def layer_box(label, w, h, color, fill=0.28, fs=FS_SMALL):
    r = Rectangle(width=w, height=h).set_stroke(color, 2.5).set_fill(color, fill)
    t = en(label, fs, WHITE)
    return VGroup(r, t.move_to(r))


def flow(a, b, color=GREY_B, sw=2.5):
    length = max(1e-3, float(np.linalg.norm(np.asarray(b) - np.asarray(a))))
    return Arrow(a, b, buff=0.04, stroke_width=sw, color=color,
                 max_tip_length_to_length_ratio=min(0.4, 0.17 / length), max_stroke_width_to_length_ratio=30)


def plus_node(r=0.14, color=GREY_A):
    c = Circle(radius=r).set_stroke(color, 2).set_fill(BG, 1)
    return VGroup(c, MathTex("+", font_size=26, color=color).move_to(c))


DEPTH_K, DEPTH_ANG = 0.5, 38 * DEGREES       # oblique (cabinet) projection of the z axis


def proj(origin, size, p, t=1.0):
    x, y, z = p
    dz = t * DEPTH_K * z
    return np.asarray(origin) + size * np.array([x + dz * np.cos(DEPTH_ANG), y + dz * np.sin(DEPTH_ANG), 0.0])


def cube_edges(origin, size, t, color, sw):
    """12 edges; the three meeting at the hidden back-bottom-left corner (0,0,1) are faint."""
    g = VGroup()
    for a in CORNERS3:
        for b in CORNERS3:
            if a < b and sum(abs(u - v) for u, v in zip(a, b)) == 1:
                hidden = (0, 0, 1) in (a, b)
                ln = Line(proj(origin, size, a, t), proj(origin, size, b, t))
                ln.set_stroke(color, sw * (0.6 if hidden else 1), opacity=0.3 if hidden else 0.9)
                g.add(ln)
    return g


def weight_lines(origin, size, q, w, t, color, base=1.0, gain=14.0, opacity=1.0):
    qp = proj(origin, size, q, t)
    return VGroup(*[Line(qp, proj(origin, size, c, t)).set_stroke(color, base + gain * w[c], opacity=opacity)
                    for c in CORNERS3])


def corner_dots(origin, size, t, color, r=0.06):
    return VGroup(*[Dot(proj(origin, size, c, t), radius=r, color=color) for c in CORNERS3])


def fit_image(path, box_w, box_h, crop=None):
    arr = np.asarray(PILImage.open(path).convert("RGBA"))
    if crop is not None:
        x0, y0, x1, y1 = crop
        arr = arr[y0:y1, x0:x1]
    m = image_mob(np.ascontiguousarray(arr))
    m.scale_to_fit_height(box_h)
    if m.width > box_w:
        m.scale_to_fit_width(box_w)
    return m


# ====================================================================== layout constants
CUBE_O = np.array([-5.15, -0.75, 0.0])   # screen point of the coarse cell's front-bottom-left corner
CUBE_S = 2.2                             # coarse cell side (screen units)
GRID2_N, GRID2_S = 3, 2.4                # 2D recall grid
MX = 0.55                                # left edge of the hash machine rows


class Seg6(SegScene):
    SEG = 6

    def construct(self):
        # ============================================================ s6_01  NeRF's big MLP (Fig. 7 redraw)
        self.cue("s6_01")
        title1 = en("Original NeRF: one large MLP", FS_TITLE, WHITE, weight=BOLD)
        title1.move_to([SAFE_LEFT + title1.width / 2, 3.2, 0])
        tag1 = kind_tag("Paper", "simplified redraw")
        src1 = source_tag("Redrawn from arXiv:2003.08934 · Fig. 7, p.18")

        HW, HH = 0.7, 1.7                                      # box width (keeps "256" off the edges), 256-layer height
        GREEN, HID, RED_O = GREEN_C, GREY_B, RED_C             # input / hidden (neutral, not in the palette) / output
        x_in = MathTex(r"\mathbf{x}", font_size=40, color=WHITE)
        gx = layer_box(str(NERF_PE_X_DIM), HW, 0.45, GREEN)
        trunk = [layer_box(str(NERF_WIDTH), HW, HH, HID) for _ in range(NERF_TRUNK_LAYERS)]
        feat = layer_box(str(NERF_FEAT_DIM), HW, HH, HID)
        head = layer_box(str(NERF_HEAD_WIDTH), HW, HH * NERF_HEAD_WIDTH / NERF_WIDTH, HID)
        rgb = layer_box("RGB", 0.8, 0.45, RED_O)
        join_d = plus_node()
        chain = [x_in, gx, *trunk, feat, join_d, head, rgb]
        gaps = [0.28, 0.22] + [0.22] * NERF_TRUNK_LAYERS + [0.28, 0.28, 0.22]
        x = -5.95
        for m, gp in zip(chain, gaps + [0]):
            m.move_to([x + m.width / 2, 0, 0])
            x += m.width + gp
        arrows1 = VGroup(*[flow(a.get_right(), b.get_left()) for a, b in zip(chain[:-1], chain[1:])])
        # skip connection: gamma(x) concatenated at the fifth layer (Fig. 7)
        h5 = trunk[NERF_SKIP_AT - 1]
        skip_plus = plus_node().move_to(h5.get_top() + UP * 0.42)
        skip_box = layer_box(str(NERF_PE_X_DIM), HW, 0.45, GREEN).next_to(skip_plus, UP, buff=0.3)
        skip_lab = MathTex(r"\gamma(\mathbf{x})", font_size=30, color=GREEN).next_to(skip_box, LEFT, buff=0.15)
        skip_arrows = VGroup(flow(skip_box.get_bottom(), skip_plus.get_top()),
                             flow(skip_plus.get_bottom(), h5.get_top()))
        skip_g = VGroup(skip_box, skip_lab, skip_plus, skip_arrows)
        # sigma out of the feature layer, gamma(d) joining before the 128 layer
        sig = MathTex(r"\sigma", font_size=40, color=BLUE_C).move_to(feat.get_top() + UP * 0.75)
        sig_arrow = flow(feat.get_top(), sig.get_bottom(), color=BLUE_C)
        sig_lab = en("density", FS_SMALL, BLUE_C).next_to(sig, LEFT, buff=0.15)
        d_box = layer_box(str(NERF_PE_D_DIM), HW, 0.45, GREEN).move_to(join_d.get_center() + UP * 1.15)
        d_arrow = flow(d_box.get_bottom(), join_d.get_top())
        d_lab = MathTex(r"\gamma(\mathbf{d})", font_size=30, color=GREEN).next_to(d_box, UP, buff=0.12)
        d_lab2 = en("view direction", FS_SMALL, DIM).next_to(d_lab, RIGHT, buff=0.15)
        heads_g = VGroup(sig, sig_arrow, sig_lab, d_box, d_arrow, d_lab, d_lab2)
        # labels below
        gx_lab = MathTex(r"\gamma(\mathbf{x})", font_size=30, color=GREEN).next_to(gx, DOWN, buff=0.18)
        x_lab = en("position", FS_SMALL, DIM).next_to(x_in, UP, buff=0.2)
        pe_lab = VGroup(en("positional encoding", FS_SMALL, GREEN),
                        en("(like last episode's", FS_SMALL, DIM),
                        en("frequency encoding)", FS_SMALL, DIM)).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        pe_lab.move_to([SAFE_LEFT + pe_lab.width / 2, -2.05, 0])
        pe_lead = Line(gx_lab.get_bottom() + DOWN * 0.05, pe_lab[0].get_top() + UP * 0.05,
                       color=GREEN, stroke_width=1.5)
        trunk_g = VGroup(*trunk)
        br_trunk = Brace(trunk_g, DOWN, buff=0.12, color=TXT)
        br_trunk_t = en(f"{NERF_TRUNK_LAYERS} layers × {NERF_WIDTH}", FS_LABEL, WHITE).next_to(br_trunk, DOWN, 0.1)
        rest_g = VGroup(feat, head, rgb)
        br_rest = Brace(rest_g, DOWN, buff=0.12, color=DIM)
        br_rest.align_to(br_trunk, UP)
        br_rest_t = en("then a few more", FS_LABEL, DIM).next_to(br_rest, DOWN, 0.1)
        rgb_lab = en("color", FS_SMALL, RED_O).next_to(rgb, DOWN, buff=0.15)

        # "per sample, every ray": a ray with samples, one lights up per pass
        ray_l, ray_r = np.array([-1.2, 2.6, 0]), np.array([1.6, 2.6, 0])
        ray = Line(ray_l, ray_r, color=GREY_A, stroke_width=2.5)
        n_samp = 6
        samp = VGroup(*[Dot(ray_l + (ray_r - ray_l) * (k + 0.75) / (n_samp + 0.5), radius=0.065, color=GREY_B)
                        for k in range(n_samp)])
        ray_t = en("per sample, every ray", FS_LABEL, TXT).next_to(ray, RIGHT, buff=0.3)
        ray_g = VGroup(ray, samp, ray_t)

        net_core = VGroup(*chain, arrows1)
        r = self.fit("s6_01", 1.1, 3.2, 1.5, 1.6, 1.6, 4.4)
        self.play(FadeIn(title1), FadeIn(tag1), FadeIn(src1), FadeIn(x_in), FadeIn(x_lab),
                  GrowArrow(arrows1[0]), FadeIn(gx), FadeIn(gx_lab), run_time=r[0])
        self.play(Create(pe_lead), FadeIn(pe_lab, shift=UP * 0.15), run_time=r[1])
        self.play(LaggedStart(*[AnimationGroup(GrowArrow(arrows1[k + 1]), FadeIn(trunk[k]))
                                for k in range(NERF_TRUNK_LAYERS)], lag_ratio=0.25),
                  FadeIn(skip_g), run_time=r[2])
        self.play(GrowFromCenter(br_trunk), FadeIn(br_trunk_t), run_time=r[3])
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows1[NERF_TRUNK_LAYERS + 1:]], lag_ratio=0.2),
                  FadeIn(feat), FadeIn(join_d), FadeIn(head), FadeIn(rgb), FadeIn(heads_g),
                  FadeIn(rgb_lab), GrowFromCenter(br_rest), FadeIn(br_rest_t), run_time=r[4])
        # three passes: each lights one sample on the ray and flashes every layer in order
        boxes = [gx, *trunk, feat, head, rgb]
        passes = 3
        self.play(FadeIn(ray_g), run_time=r[5] * 0.12)
        for p in range(passes):
            self.play(samp[p].animate.set_color(HL).scale(1.0),
                      LaggedStart(*[b[0].animate(rate_func=there_and_back).set_fill(HL, 0.85) for b in boxes],
                                  lag_ratio=0.35),
                      run_time=r[5] * 0.88 / passes)
        self.check_safe("s6_01")

        # ============================================================ s6_02  table goes 3D
        self.cue("s6_02", lead=0.2)
        net_all = VGroup(net_core, skip_g, heads_g, gx_lab, x_lab, pe_lab, pe_lead, br_trunk, br_trunk_t,
                         br_rest, br_rest_t, rgb_lab, ray_g)
        # 2D recall (last episode): grid, query, 4 lines (width = bilinear weight)
        grid2 = vertex_grid(GRID2_N, GRID2_S, GREY_A, dot_r=0.05)
        grid2.move_to(proj(CUBE_O, CUBE_S, (0.5, 0.5, 0)) + RIGHT * 0.0)
        ci, cj = 1, 1
        h2 = GRID2_S / GRID2_N
        o2 = grid2.vertex(ci, cj)
        cell2 = Square(h2).move_to(o2 + np.array([h2 / 2, h2 / 2, 0])).set_stroke(HL, 3)
        q2 = o2 + h2 * np.array([Q3[0], Q3[1], 0])
        q2_dot = Dot(q2, radius=0.07, color=HL).set_z_index(6)
        lines2 = VGroup(*[Line(q2, o2 + h2 * np.array([i, j, 0])).set_stroke(HL, 1.5 + 16 * W2[(i, j)])
                          for (i, j) in W2]).set_z_index(4)
        last_ep = VGroup(en("Last episode", FS_LABEL, DIM),
                         en("square: 4 corners, bilinear", FS_LABEL, TXT)).arrange(DOWN, buff=0.1)
        last_ep.next_to(grid2, UP, buff=0.25)
        tag2 = kind_tag("Illustration")
        src2 = source_tag("Instant-NGP arXiv:2201.05989 · p.4")

        r = self.fit("s6_02", 0.35, 1.45, 0.9, 2.3, 0.9, 0.55, 1.6, 0.75, 1.6, 2.1)
        self.play(FadeOut(net_all, shift=LEFT * 2.5, scale=0.5), FadeOut(title1), FadeOut(tag1), FadeOut(src1),
                  run_time=r[0])
        self.play(Create(grid2[0]), FadeIn(grid2[1]), Create(cell2), FadeIn(q2_dot, scale=2),
                  LaggedStart(*[Create(l) for l in lines2], lag_ratio=0.15), FadeIn(last_ep), FadeIn(tag2),
                  FadeIn(src2), run_time=r[1])
        # the square becomes the front face of the coarse cell
        front0 = Square(CUBE_S).move_to(proj(CUBE_O, CUBE_S, (0.5, 0.5, 0))).set_stroke(GREY_A, SW_MAIN - 1)
        q_front = proj(CUBE_O, CUBE_S, Q3, 0.0)
        self.play(FadeOut(VGroup(grid2, lines2)), FadeOut(last_ep), Transform(cell2, front0),
                  q2_dot.animate.move_to(q_front), run_time=r[2])
        tr = ValueTracker(0.001)
        live = always_redraw(lambda: VGroup(
            cube_edges(CUBE_O, CUBE_S, tr.get_value(), GREY_A, SW_MAIN - 1),
            weight_lines(CUBE_O, CUBE_S, Q3, W3, tr.get_value(), HL, opacity=min(1.0, 1.2 * tr.get_value())),
            corner_dots(CUBE_O, CUBE_S, tr.get_value(), GREY_A),
            Dot(proj(CUBE_O, CUBE_S, Q3, tr.get_value()), radius=0.08, color=HL).set_z_index(6)))
        self.remove(cell2, q2_dot)
        self.add(live)
        tri_t = en_markup(f"bilinear → trilinear:  4 → <span foreground='{HL.to_hex()}'>"
                          f"{CORNERS_PER_LEVEL}</span> corners", FS_LABEL, WHITE)
        tri_t.move_to([CUBE_O[0] + 1.6, -1.45, 0])
        legend = en(f"line width = weight w  ·  the {CORNERS_PER_LEVEL} weights sum to "
                    f"{sum(W3.values()):.0f}", FS_SMALL, DIM)
        legend.move_to([SAFE_LEFT + legend.width / 2, -1.95, 0])
        tri_t.align_to(legend, LEFT)
        self.play(tr.animate.set_value(1.0), FadeIn(tri_t), run_time=r[3])
        live.clear_updaters()
        self.remove(live)
        coarse_edges = cube_edges(CUBE_O, CUBE_S, 1.0, GREY_A, SW_MAIN - 1)
        coarse_lines = weight_lines(CUBE_O, CUBE_S, Q3, W3, 1.0, HL)
        coarse_dots = corner_dots(CUBE_O, CUBE_S, 1.0, GREY_A)
        q_dot = Dot(proj(CUBE_O, CUBE_S, Q3), radius=0.08, color=HL).set_z_index(6)
        self.add(coarse_edges, coarse_lines, coarse_dots, q_dot)
        self.play(FadeIn(legend), run_time=r[4])

        # hash with a third prime
        PI1, PI2, PI3 = NGP_PRIMES
        PI3_COL = PINK
        m_head = en("hash function", FS_LABEL + 2, WHITE, weight=BOLD)
        rows = VGroup(MathTex("x", r"\times", tex_int(PI1), font_size=36),
                      MathTex("y", r"\times", tex_int(PI2), font_size=36),
                      MathTex("z", r"\times", tex_int(PI3), font_size=36))
        rows[1][2].set_color(HL)
        rows[2].set_color(PI3_COL)
        for k, rw in enumerate(rows):
            rw.move_to([MX + rw.width / 2, 2.15 - 0.62 * k, 0])
        m_head.move_to([MX + m_head.width / 2, 2.85, 0])
        new_t = en("new", FS_SMALL, PI3_COL, weight=BOLD).next_to(rows[2], LEFT, buff=0.15)
        xor_c = Circle(radius=0.24).set_stroke(WHITE, 2.5).set_fill(BG, 1).move_to([4.7, rows[1].get_y(), 0])
        xor_s = MathTex(r"\oplus", font_size=44, color=WHITE).move_to(xor_c)
        xor_lab = en("XOR", FS_SMALL, DIM).next_to(xor_c, UP, buff=0.12)
        to_xor = VGroup(*[Line(rw.get_right() + RIGHT * 0.12, xor_c.get_center()
                               + 0.26 * normalize(rw.get_right() + RIGHT * 0.12 - xor_c.get_center()))
                          .set_stroke(rw[2].get_color() if k else GREY_A, 2) for k, rw in enumerate(rows)])
        mod_t = MathTex(r"\mathrm{mod}\ T", font_size=36, color=WHITE).move_to([4.7, rows[2].get_y() - 0.55, 0])
        to_mod = flow(xor_c.get_bottom(), mod_t.get_top(), color=WHITE)
        slot_t = en("→ slot", FS_LABEL, WHITE).next_to(mod_t, RIGHT, buff=0.15)
        eq4 = MathTex(r"h(\mathbf{x}) = \Big(\bigoplus_{i=1}^{3} x_i\,\pi_i\Big) \bmod T", font_size=36)
        eq4.move_to([MX + eq4.width / 2, -0.5, 0])
        corner_pt = proj(CUBE_O, CUBE_S, (1, 1, 1))
        to_hash = Arrow(corner_pt + RIGHT * 0.12, [MX - 0.2, rows[1].get_y() + 0.1, 0], buff=0.05,
                        stroke_width=2, color=GREY_B, max_tip_length_to_length_ratio=0.08)
        corner_lab = MathTex(r"(x,\,y,\,z)", font_size=28, color=GREY_A)
        corner_lab.move_to(to_hash.point_from_proportion(0.5) + UP * 0.28)
        hash_tag = inline_tag("Paper").next_to(m_head, RIGHT, buff=0.35)
        hash_g = VGroup(m_head, hash_tag, rows, new_t, xor_c, xor_s, xor_lab, to_xor, mod_t, to_mod, slot_t, eq4,
                        to_hash, corner_lab)
        src2b = source_tag("Instant-NGP arXiv:2201.05989 · Eq. 4, p.4")
        self.play(GrowArrow(to_hash), FadeIn(corner_lab), FadeIn(m_head), FadeIn(hash_tag), FadeIn(rows[0]),
                  FadeIn(rows[1]),
                  Transform(src2, src2b), run_time=r[5])
        self.play(FadeIn(rows[2], shift=UP * 0.2), FadeIn(new_t), run_time=r[6])
        self.play(Create(to_xor), FadeIn(xor_c), FadeIn(xor_s), FadeIn(xor_lab), GrowArrow(to_mod),
                  FadeIn(mod_t), FadeIn(slot_t), FadeIn(eq4), run_time=r[7])

        # several levels: coarse / mid / fine cells around the same point, 16 x 8 = 128 lookups
        lv_edges, lv_lines, lv_dots = VGroup(), VGroup(), VGroup()
        for k in (1, 2):
            lo, s, fr = LEVELS[k]
            org = proj(CUBE_O, CUBE_S, lo)
            col = LV_COLS[k]
            lv_edges.add(cube_edges(org, CUBE_S * s, 1.0, col, SW_GRID))
            lv_lines.add(weight_lines(org, CUBE_S * s, fr, LEVEL_W[k], 1.0, col, base=0.8, gain=6.0))
            lv_dots.add(corner_dots(org, CUBE_S * s, 1.0, col, r=0.045))
        lv_legend = VGroup(*[en(nm, FS_SMALL, c, weight=BOLD) for nm, c in zip(LEVEL_NAMES, LV_COLS)])
        lv_legend.arrange(RIGHT, buff=0.3)
        lv_note = en(f"3 of {NGP_L} levels shown, not to scale", FS_SMALL, DIM)
        lv_head = VGroup(lv_legend, lv_note).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        lv_head.move_to([SAFE_LEFT + lv_head.width / 2, 2.8, 0])
        cnt1 = en_markup(f"{NGP_L} levels × {CORNERS_PER_LEVEL} corners = "
                         f"<span foreground='{HL.to_hex()}'>{LOOKUPS}</span> lookups", FS_LABEL, WHITE)
        cnt2 = en_markup(f"→ {NGP_L} × {NGP_F} = "
                         f"<span foreground='{HL.to_hex()}'>{ENC_DIM}</span> numbers", FS_LABEL, WHITE)
        cnt1.move_to([MX + cnt1.width / 2, -1.5, 0])
        cnt2.move_to([MX + cnt2.width / 2, -2.08, 0])
        cnt_tag = inline_tag("Computed").next_to(cnt2, RIGHT, buff=0.35)
        self.play(coarse_edges.animate.set_stroke(LV_COLS[0]), coarse_dots.animate.set_color(LV_COLS[0]),
                  FadeIn(lv_head),
                  LaggedStart(Create(lv_edges[0]), FadeIn(lv_dots[0]), Create(lv_lines[0]),
                              Create(lv_edges[1]), FadeIn(lv_dots[1]), Create(lv_lines[1]), lag_ratio=0.25),
                  run_time=r[8])
        self.play(FadeIn(cnt1), FadeIn(cnt2), FadeIn(cnt_tag), run_time=r[9])
        cube_all = VGroup(coarse_edges, coarse_lines, coarse_dots, q_dot, lv_edges, lv_lines, lv_dots, lv_head,
                          tri_t, legend)
        self.check_safe("s6_02")

        # ============================================================ s6_03  two small MLPs (NGP p.9)
        self.cue("s6_03")
        title3 = en("Instant-NGP's NeRF model: two small MLPs", FS_TITLE, WHITE, weight=BOLD)
        title3.move_to([SAFE_LEFT + title3.width / 2, 3.2, 0])
        tag3 = kind_tag("Paper")
        src3 = source_tag("Instant-NGP arXiv:2201.05989 · §5.4, p.9")
        BH, BW = 1.6, 0.72
        v32 = layer_box(str(ENC_DIM), BW, BH, HASHED, fill=0.3, fs=FS_LABEL)
        d_hid = [layer_box(str(NGP_MLP_WIDTH), BW, BH, HID, fs=FS_LABEL) for _ in range(NGP_DENSITY_HIDDEN)]
        cell_h = BH / NGP_DENSITY_OUT
        v16 = VGroup(*[Rectangle(width=0.5, height=cell_h).set_stroke(GREY_A, 1.2).set_fill(GREY_A, 0.15)
                       .move_to([0, -k * cell_h, 0]) for k in range(NGP_DENSITY_OUT)])
        v16[0].set_fill(BLUE_C, 0.95).set_stroke(BLUE_C, 1.6)
        join3 = plus_node(r=0.17)
        c_hid = [layer_box(str(NGP_MLP_WIDTH), BW, BH, HID, fs=FS_LABEL) for _ in range(NGP_COLOR_HIDDEN)]
        rgb3 = layer_box("RGB", 0.95, 0.55, RED_O, fs=FS_LABEL)
        chain3 = [v32, *d_hid, v16, join3, *c_hid, rgb3]
        gaps3 = [0.85] * len(d_hid) + [0.65, 1.1, 0.6] + [0.55] * (len(c_hid) - 1) + [0.55]
        x = 0.0
        for m, gp in zip(chain3, gaps3 + [0]):
            m.move_to([x + m.width / 2, 0, 0])
            x += m.width + gp
        net3 = VGroup(*chain3)
        net3.move_to([-0.3, 0.3, 0])
        arrows3 = VGroup(*[flow(a.get_right(), b.get_left()) for a, b in zip(chain3[:-1], chain3[1:])])
        v32_lab = VGroup(en("hash", FS_SMALL, HASHED), en("features", FS_SMALL, HASHED)).arrange(DOWN, buff=0.06)
        v32_lab.next_to(v32, UP, buff=0.15)
        v16_lab = en(str(NGP_DENSITY_OUT), FS_SMALL, WHITE).next_to(v16, RIGHT, buff=0.1, aligned_edge=DOWN)
        logsig = MathTex(r"\log\sigma \to \sigma", font_size=32, color=BLUE_C)
        logsig.move_to(v16[0].get_center() + np.array([-0.95, 1.05, 0]))
        logsig_lead = Line(logsig.get_bottom() + DOWN * 0.04 + RIGHT * 0.35, v16[0].get_left() + LEFT * 0.02,
                           color=BLUE_C, stroke_width=1.5)
        sh_box = layer_box(str(NGP_SH_COEFFS), HW, 0.45, GREEN).move_to(join3.get_center() + UP * 1.35)
        sh_arrow = flow(sh_box.get_bottom(), join3.get_top(), color=GREEN)
        sh_lab = MathTex(r"\mathrm{SH}(\mathbf{d})", font_size=32, color=GREEN).next_to(sh_box, RIGHT, buff=0.15)
        sh_lab2 = en("view direction", FS_SMALL, DIM).next_to(sh_lab, RIGHT, buff=0.15)
        no_d = MathTex(r"\text{no }\mathbf{d}", font_size=34, color=RED_B)
        no_d.next_to(d_hid[0], UP, buff=0.2)

        def bracket(mobs, l1, l2):
            b = Brace(VGroup(*mobs), DOWN, buff=0.12, color=TXT)
            return VGroup(b, en(l1, FS_LABEL, WHITE, weight=BOLD), en(l2, FS_SMALL, DIM))

        def nlayers(n):
            return f"{n} hidden layer{'s' if n > 1 else ''} · {NGP_MLP_WIDTH} wide"

        br_d = bracket(d_hid, "density MLP", nlayers(NGP_DENSITY_HIDDEN))
        br_c = bracket(c_hid, "color MLP", nlayers(NGP_COLOR_HIDDEN))
        # same cap line for both titles and both detail lines (tops align: every line has ascenders)
        y_t = min(br_d[0].get_bottom()[1], br_c[0].get_bottom()[1]) - 0.08
        y_s = y_t - max(br_d[1].height, br_c[1].height) - 0.08
        for br in (br_d, br_c):
            br[1].move_to([br[0].get_x(), y_t - br[1].height / 2, 0])
            br[2].move_to([br[0].get_x(), y_s - br[2].height / 2, 0])
        ours = en("Our implementation uses the same layout.", FS_SMALL, DIM)
        ours.move_to([SAFE_LEFT + ours.width / 2, -2.2, 0])
        ours_tag = inline_tag("Our experiment").next_to(ours, RIGHT, buff=0.3)
        ours = VGroup(ours, ours_tag)
        overlaps("s6_03", [("ours", ours), ("source", src3), ("density label", br_d[2]), ("color label", br_c[2])],
                 pad=0.05)

        r = self.fit("s6_03", 0.3, 1.5, 2.6, 2.8, 1.6)
        self.play(FadeOut(VGroup(cube_all, hash_g, cnt1, cnt2, cnt_tag)), FadeOut(tag2), FadeOut(src2),
                  run_time=r[0])
        self.play(FadeIn(title3), FadeIn(tag3), FadeIn(src3), FadeIn(net3), FadeIn(br_d), FadeIn(br_c),
                  FadeIn(v32_lab), FadeIn(v16_lab), FadeIn(ours), run_time=r[1])
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows3[:len(d_hid) + 1]], lag_ratio=0.5),
                  Indicate(v16[0], color=BLUE_C, scale_factor=1.0), FadeIn(logsig), Create(logsig_lead),
                  run_time=r[2])
        self.play(GrowFromEdge(sh_box, UP), FadeIn(sh_lab), FadeIn(sh_lab2), GrowArrow(sh_arrow),
                  LaggedStart(*[GrowArrow(a) for a in arrows3[len(d_hid) + 1:]], lag_ratio=0.3),
                  FadeIn(no_d), run_time=r[3])
        self.play(*[b[0].animate(rate_func=there_and_back).set_fill(HL, 0.7) for b in c_hid],
                  rgb3[0].animate(rate_func=there_and_back).set_fill(HL, 0.7), run_time=r[4])
        mlp_all = VGroup(net3, arrows3, v32_lab, v16_lab, logsig, logsig_lead, sh_box, sh_arrow, sh_lab, sh_lab2,
                         no_d, br_d, br_c, ours)
        self.check_safe("s6_03")

        # ============================================================ s6_04  ablation (NeRF Table 2)
        self.cue("s6_04")
        title4 = en("How much does direction matter?", FS_TITLE, WHITE, weight=BOLD)
        title4.move_to([SAFE_LEFT + title4.width / 2, 3.2, 0])
        sub4 = en("NeRF's ablation: remove one part at a time (PSNR, higher is better)", FS_LABEL, DIM)
        sub4.move_to([SAFE_LEFT + sub4.width / 2, 2.6, 0])
        tag4 = kind_tag("Paper", "Table 2")
        src4 = source_tag("Redrawn from arXiv:2003.08934 · Table 2, p.14 · avg. of 8 synthetic scenes")
        AX0, AX1, AX_STEP = 26, 32, 2                     # axis range in dB (does not start at 0)
        BX0, BX1 = -1.2, 3.6
        ROW_Y = [1.55, 0.6, -0.35]
        BAR_H = 0.55
        AX_Y = ROW_Y[-1] - BAR_H / 2 - 0.3

        def xv(v):
            return BX0 + (float(v) - AX0) / (AX1 - AX0) * (BX1 - BX0)

        AX_L = BX0 - 0.5                                   # axis stub left of 26, broken (not from 0)
        axis = Line([AX_L, AX_Y, 0], [BX1 + 0.15, AX_Y, 0], color=DIM, stroke_width=2)
        ticks = VGroup()
        for v in range(AX0, AX1 + 1, AX_STEP):
            tk = Line([xv(v), AX_Y, 0], [xv(v), AX_Y - 0.1, 0], color=DIM, stroke_width=2)
            ticks.add(VGroup(tk, en(str(v), FS_SMALL, DIM).next_to(tk, DOWN, buff=0.08)))
        BRK_X = AX_L + 0.22
        brk = VGroup(*[Line([BRK_X - 0.06 + dx, AX_Y - 0.13, 0], [BRK_X + 0.06 + dx, AX_Y + 0.13, 0],
                            color=DIM, stroke_width=2) for dx in (-0.05, 0.05)])
        brk_bg = Rectangle(width=0.1, height=0.08).set_stroke(width=0).set_fill(BG, 1).move_to([BRK_X, AX_Y, 0])
        ax_lab = en("PSNR (dB) · axis starts at 26", FS_SMALL, DIM)
        ax_lab.next_to(ticks, DOWN, buff=0.12).align_to(axis, RIGHT)
        axis_g = VGroup(axis, ticks, brk_bg, brk, ax_lab)

        bar_rows = []
        for k, ((name, val), gap) in enumerate(zip(ABLATION, ABL_GAP)):
            y = ROW_Y[k]
            bar = Rectangle(width=xv(val) - BX0, height=BAR_H).set_stroke(width=0)
            bar.set_fill(GREY_A if k == 0 else GREY_B, 0.85 if k == 0 else 0.6)
            bar.move_to([BX0 + bar.width / 2, y, 0])
            lab = en(name, FS_LABEL, WHITE if k == 0 else TXT)
            lab.move_to([BX0 - 0.25 - lab.width / 2, y, 0])
            num = en(val, FS_LABEL, WHITE).next_to(bar, RIGHT, buff=0.15)
            gap_t = None
            if k:
                gap_t = en(f"{gap:+.2f}".replace("-", "−"), FS_LABEL, TEAL_B)
                gap_t.move_to([BX1 + 1.75, y, 0])
            bar_rows.append((bar, lab, num, gap_t))
        gap_tag = inline_tag("Computed").move_to([BX1 + 1.75, ROW_Y[0], 0])
        gap_head = en("gap", FS_SMALL, DIM).next_to(gap_tag, UP, buff=0.1)

        def row_in(k):
            bar, lab, num, gap_t = bar_rows[k]
            # the value (and gap) appear only once the bar has reached its end
            tail = [FadeIn(num)] + ([FadeIn(gap_t)] if gap_t is not None else [])
            return [FadeIn(lab), LaggedStart(GrowFromEdge(bar, LEFT), AnimationGroup(*tail), lag_ratio=1.0)]

        r = self.fit("s6_04", 0.35, 1.0, 0.8, 3.0, 2.9)
        self.play(FadeOut(mlp_all), FadeOut(title3), FadeOut(tag3), FadeOut(src3), run_time=r[0])
        self.play(FadeIn(title4), FadeIn(tag4), FadeIn(src4), Create(axis), FadeIn(ticks), FadeIn(brk_bg),
                  FadeIn(brk), FadeIn(ax_lab), run_time=r[1])
        self.play(FadeIn(sub4, shift=UP * 0.1), run_time=r[2])
        self.play(*row_in(0), run_time=r[3])
        self.play(*row_in(1), FadeIn(gap_tag), FadeIn(gap_head), run_time=r[4])
        self.check_safe("s6_04")

        # ============================================================ s6_05  view dependence: -3.35
        self.cue("s6_05")
        g_pe, g_vd = bar_rows[1][3], bar_rows[2][3]
        ul_vd = Underline(g_vd, color=HL, stroke_width=3, buff=0.06)
        ul_pe = Underline(g_pe, color=GREY_B, stroke_width=2, buff=0.06)
        worse = en("larger drop", FS_SMALL, HL).next_to(g_vd, DOWN, buff=0.2)
        both_box = SurroundingRectangle(VGroup(bar_rows[1][1], bar_rows[2][1]), color=BLUE_B, buff=0.12,
                                        stroke_width=2)
        # verbatim, contiguous fragment of NeRF p.13 §6.4 (subject = exactly the two boxed rows)
        q_a, q_b = NERF_64_QUOTE.split(" provide ")            # two lines, same words, same order
        both_q2 = en("provide " + q_b, FS_SMALL, BLUE_B)
        both_c = en("NeRF arXiv:2003.08934 · §6.4, p.13", FS_SMALL, DIM).next_to(both_q2, RIGHT, buff=0.35)
        both_t = VGroup(en(q_a, FS_SMALL, BLUE_B), VGroup(both_q2, both_c)).arrange(DOWN, buff=0.1,
                                                                                    aligned_edge=LEFT)
        both_t.move_to([both_box.get_left()[0] + both_t.width / 2, ax_lab.get_bottom()[1] - 0.14 - both_t.height / 2, 0])
        assert both_t.get_right()[0] < SAFE_RIGHT and both_t.get_bottom()[1] > src4.get_top()[1] + 0.08,             (f"s6_05 quote does not fit: right {both_t.get_right()[0]:.2f}, bottom {both_t.get_bottom()[1]:.2f}, "
             f"source top {src4.get_top()[1]:.2f}, axis label bottom {ax_lab.get_bottom()[1]:.2f}")
        overlaps("s6_05", [("quote", both_t), ("axis label", ax_lab), ("source", src4), ("box", both_box)])
        r = self.fit("s6_05", 2.3, 3.0, 2.8)
        self.play(*row_in(2), run_time=r[0])
        self.play(g_vd.animate.set_color(HL), Create(ul_vd), Create(ul_pe), FadeIn(worse), run_time=r[1])
        self.play(Create(both_box), FadeIn(both_t), run_time=r[2])
        self.check_safe("s6_05")

        # ============================================================ s6_06  our experiment F (pending)
        self.cue("s6_06")
        chart_all = VGroup(title4, sub4, axis_g, *[m for row in bar_rows for m in row if m is not None],
                           gap_tag, gap_head, ul_vd, ul_pe, worse, both_box, both_t)
        if F_SHOW:
            self.f_show_branch(chart_all, tag4, src4)
        else:
            self.f_hold_branch(chart_all, ul_vd, ul_pe, worse, g_vd, tag4, src4)
        self.check_safe("s6_06")
        self.finish()

    # ---------------------------------------------------------------- s6_06 branches
    def f_show_branch(self, chart_all, tag4, src4):
        """SPEC threshold 2 met (or verdict missing): GT / with direction / without direction, sphere zoom."""
        d = F_DATA or dict(view=None, img={}, crop=None, hl=None, mean=None, sd=None, drop=None)
        PW = PH = 3.2
        xs = [-4.1, 0.0, 4.1]
        y_img = 0.15
        tag = kind_tag("Our experiment", "3 seeds")
        title = en("Our scene: one test view, sphere zoomed in", FS_LABEL + 4, WHITE, weight=BOLD)
        title.move_to([SAFE_LEFT + title.width / 2, 3.2, 0])
        assert title.get_right()[0] < tag.get_left()[0] - 0.3, "s6_06 title runs into the kind tag"
        keys = ["gt", "with", "no"]
        names = ["ground truth", "with direction", "without direction"]
        panels, frames, labels = Group(), VGroup(), VGroup()
        for x, key, nm in zip(xs, keys, names):
            p = d["img"].get(key)
            if p is not None:
                m = fit_image(p, PW, PH, d["crop"]).move_to([x, y_img, 0])
            else:
                m = pending_box(PW, PH)
                m.move_to([x, y_img, 0])
            panels.add(m)
            frames.add(Rectangle(width=PW, height=PH).move_to([x, y_img, 0]).set_stroke(GREY_B, 1.5))
            labels.add(en(nm, FS_LABEL, WHITE if key == "gt" else TXT).next_to(frames[-1], UP, buff=0.15))
        for lab in labels:                      # same cap line for all three ("g" has a descender)
            lab.align_to(labels[1], UP)
        # highlight ring (computed from the GT image: sphere pixels with min(R,G,B) > 0.6)
        rings = VGroup()
        if d["hl"] is not None and d["img"].get("gt") is not None:
            hx, hy, _ = d["hl"]
            if d["crop"] is not None:
                x0, y0, x1, y1 = d["crop"]
                u, v = (hx - x0) / (x1 - x0), (hy - y0) / (y1 - y0)
            else:
                w, h = PILImage.open(d["img"]["gt"]).size
                u, v = hx / w, hy / h
            if 0 <= u <= 1 and 0 <= v <= 1:
                for x in xs:
                    c = [x - PW / 2 + u * PW, y_img + PH / 2 - v * PH, 0]
                    rings.add(Circle(radius=0.32, color=HL, stroke_width=3).move_to(c))
        # numbers: sphere PSNR, mean of 3 seeds (F/viewdep.csv)
        nums = VGroup()
        for x, key in zip(xs[1:], ["with", "no"]):
            if d["mean"] is not None:
                t = en(f"sphere PSNR {d['mean'][key]:.2f} dB", FS_LABEL, WHITE)
            else:
                t = pending_box(2.9, 0.42)
            nums.add(t.move_to([x, y_img - PH / 2 - 0.35, 0]))
        if d["drop"] is not None:
            drop = en_markup(f"without direction: <span foreground='{HL.to_hex()}'>"
                             f"{-d['drop']:+.1f} dB</span> on the sphere".replace("-", "−"), FS_LABEL, WHITE)
        else:
            drop = pending_box(6.0, 0.42)
        drop.move_to([2.05, y_img - PH / 2 - 0.9, 0])
        hl_t = en("highlight", FS_SMALL, HL)
        if len(rings):
            hl_t.next_to(rings[0], DOWN, buff=0.08)

        r = self.fit("s6_06", 0.3, 1.0, 2.2, 2.6)
        self.play(FadeOut(chart_all), FadeOut(tag4), FadeOut(src4), run_time=r[0])
        seed_note = en("reconstructions: seed 0 · PSNR: mean of 3 seeds", FS_SMALL, DIM)
        seed_note.move_to([SAFE_LEFT + seed_note.width / 2, 2.68, 0])
        self.play(FadeIn(title), FadeIn(tag), FadeIn(panels), FadeIn(frames), FadeIn(labels), FadeIn(seed_note),
                  run_time=r[1])
        self.play(FadeIn(nums), FadeIn(drop), run_time=r[2])
        if len(rings):
            self.play(Create(rings), FadeIn(hl_t), run_time=r[3])
        else:
            self.play(Indicate(labels[2], color=HL, scale_factor=1.0), run_time=r[3])

    def f_hold_branch(self, chart_all, ul_vd, ul_pe, worse, g_vd, tag4, src4):
        """SPEC threshold 11: no F picture or card.  Stay on the ablation chart; wrap-up without new info."""
        dimmer = dim_veil(0.6).set_z_index(30)     # set_opacity would also fill the outline-only boxes
        # 2026-12-02 main session: the narration reports our F numbers, so put them on screen as a numbers-only
        # card (no F picture, per SPEC threshold 11).  All values come from judgement.json (summarize.py).
        j = F_VERDICT_RAW
        reg = (j.get("F_region_means") or {}).get(F_SPHERE_NAME) or {}
        w_dir, n_dir = reg.get("with_dir"), reg.get("no_dir")
        sd_w, sd_n = j.get("F_std_with_dir"), j.get("F_std_no_dir")
        thr = j.get("F_threshold_db")
        card = None
        if None not in (w_dir, n_dir, sd_w, sd_n, thr):
            mm = lambda s: s.replace("-", "−")
            lines = VGroup(
                en("Sphere PSNR (mean of 3 seeds)", FS_LABEL, WHITE, weight=BOLD),
                en(f"with direction {w_dir:.2f} dB · without {n_dir:.2f} dB", FS_LABEL, WHITE),
                en(mm(f"change {n_dir - w_dir:+.1f} dB · std {sd_w:.1f} / {sd_n:.1f} dB"), FS_LABEL, WHITE),
                en(f"below our pre-set bar (2 × larger std = {thr:.1f} dB): no picture shown", FS_SMALL, DIM),
            ).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
            ctag = kind_tag("Our experiment", "our scene")
            ctag.next_to(lines, UP, buff=0.3, aligned_edge=LEFT)
            card = VGroup(ctag, lines).move_to([0, -0.2, 0]).set_z_index(40)
            assert card.get_left()[0] > SAFE_LEFT and card.get_right()[0] < SAFE_RIGHT, "s6_06 card too wide"
            print(f"[seg6] F hold card: with {w_dir:.4f} no {n_dir:.4f} change {n_dir - w_dir:+.4f} "
                  f"sd {sd_w:.4f}/{sd_n:.4f} thr {thr:.4f}")
        else:
            print("MISSING-DATA judgement.json:F_region_means/F_std_*/F_threshold_db (hold card)")
        r = self.fit("s6_06", 1.0, 1.2, 2.0)
        self.play(FadeOut(ul_vd), FadeOut(ul_pe), FadeOut(worse), g_vd.animate.set_color(TEAL_B), run_time=r[0])
        if card is not None:
            # the paper chart leaves completely: a card over a dimmed chart was unreadable (16:2x check)
            extra = [] if g_vd in chart_all.get_family() else [FadeOut(g_vd)]
            self.play(FadeOut(chart_all), *extra, FadeOut(tag4), FadeOut(src4), run_time=r[1] * 0.45)
            self.play(FadeIn(card), run_time=r[1] * 0.55)
            self.wait(r[2])
        else:
            self.play(FadeIn(dimmer), run_time=r[1] + r[2])
