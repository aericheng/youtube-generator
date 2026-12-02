"""Segment 7: answering last episode's question -- does the surface really dominate a collision? (s7_01 .. s7_05)

Sentences (script.json): s7_01 recap + Paper quote · s7_02 our reading + computed bound · s7_03 initial density
first, then E1 · s7_04 E2 chart, step-100 panel then step-5,000 panel · s7_05 numbers only (r_v, r_s).

Three kinds of source, kept apart on screen (README "版面與標籤"):
  * Paper       -- the Instant-NGP p.5 quote card (contiguous original text, see NGP_QUOTE*), source tag bottom right
  * Our reading -- "visibility? <-> T_k", "density? <-> alpha_k" (facts.md §15 item 1: our assumed mapping)
  * Computed    -- "|update to sample k| <= w_k" (SPEC 判定門檻第 13 條; only an upper bound, never a share)
  * Our experiment -- E1 / E2 / E3 numbers, all read from exp/E/* and exp/judgement.json at render time

Experiment E inputs (exp/SPEC.md 實驗 E; nothing is read at import time -- ``import seg7`` has no side effects):
  E/vertex_classes.csv  E1: frac_others_{empty,inside,surface}; log2T=19, hashed levels (is_dense=0),
                        level=all = n_surface-weighted mean (SPEC 判定門檻第 8 條)
  E/grad_share.csv      E2: vertex_frac, visit_frac, grad_frac; log2T=19, level=all, class in {surface, empty, inside},
                        steps 100 / 1000 / 5000; mean over seeds, error bar = +-1 sample std (SPEC 共同設定)
  E/slot_duel.csv       E3: surface_grad_frac; finest level in the file, step 5000, seeds pooled, blanks dropped
  E/meta.json           sigma_init_min / sigma_init_max / sigma_init_mean (SPEC 判定門檻第 14 條)
  judgement.json        E2_promote_step_contrast (layout), E3_show (inset), E2_rv / E2_rs / E1 / E3_q* / uniform_fog
                        (cross-checks only; every number on screen is recomputed from the CSV here)
Missing input -> ``need()`` prints MISSING-DATA and the frame shows a ``pending_box``.
Layout tests: EP02_EXP_DIR (common.py) pointing at a scratch folder; never put stand-in files in exp/.

Episode-1 recap number: s4/ep01/exp/C/weighted_psnr.csv (psnr_db, region=important_right_half,
left_half_w0.01 minus uniform, mean of the seeds) and s4/ep01/exp/C/meta.json (log2T); the collision-free
control is C/weighted_psnr_control_T20_dense.csv (same columns; T from meta.json "control"); both cross-checked
against s4/ep01/exp/summary.md (lines 77 and 79).
"""
from __future__ import annotations

import csv
import json
import math
import re
import subprocess

from common import *  # noqa: F401,F403

# ====================================================================== paper text
# Instant-NGP arXiv:2201.05989, §3 "Implicit hash collision resolution", p.5 (facts.md §15 item 1;
# checked against `pdftotext -f 5 -l 5 s4/ep01/paper.pdf -` at render time, see quote_check()).
NGP_QUOTE = ("For example, a point on a visible surface of a radiance field will contribute strongly to the "
             "reconstructed image (having high visibility and high density, both multiplicatively affecting the "
             "magnitude of gradients) causing large changes to its table entries, while a point in empty space "
             "that happens to refer to the same entry will have a much smaller weight.")
NGP_QUOTE_2 = "the gradients of the more important samples dominate the collision average"   # next sentence, p.5
NGP_SRC = "Instant-NGP arXiv:2201.05989 · §3, p.5"
NGP_PDF = EP_DIR.parent / "ep01" / "paper.pdf"
QUOTE_MARKS = ("a point on a visible surface", "high visibility and high density",
               "both multiplicatively affecting the magnitude of gradients")   # read in this order by s7_01

# ====================================================================== episode 1 recap
EP1_EXP = EP_DIR.parent / "ep01" / "exp"
EP1_CSV = EP1_EXP / "C" / "weighted_psnr.csv"
EP1_CTRL_CSV = EP1_EXP / "C" / "weighted_psnr_control_T20_dense.csv"   # collision-free control (every level 1:1)
EP1_META = EP1_EXP / "C" / "meta.json"
EP1_SUMMARY = EP1_EXP / "summary.md"
EP1_REGION = "important_right_half"
EP1_VARIANTS = ("left_half_w0.01", "uniform")       # gain = first - second

# ====================================================================== experiment E (exp/SPEC.md)
E_LOG2T = "19"                 # main model (SPEC 判定門檻第 3 條)
E2_STEPS = (100, 1000, 5000)   # SPEC 實驗 E2
E2_MAIN, E2_EARLY = 5000, 100  # SPEC 判定門檻第 4、7 條
E2_PROMOTE_THR = 0.5           # SPEC 判定門檻第 4 條: empty r_v at step 100 / 5000 on both sides of 0.5
E3_STEP, E3_SIDE = 5000, 0.5   # SPEC 判定門檻第 1 條
E3_WHISKERS = (5, 95)          # our choice (SPEC defines only Q1 / median / Q3); written on the inset
UNIFORM_FOG_RATIO = 1.1        # SPEC 判定門檻第 15(a) 條 (cross-check of judgement.json only)
SPEC_SEEDS = 3                 # SPEC 共同設定 (used in the legend only while E2 data is pending)
CLASSES = ("surface", "empty", "inside")
CLASS_COL = {"surface": ORANGE, "empty": GREY_B, "inside": BLUE_D}   # README fixed palette
CLASS_NAME = {"surface": "surface", "empty": "empty space", "inside": "inside"}
TAG_E = ("Our experiment", "T = 2^19 · all hashed levels")
TAG_E3 = "T = 2^15 · finest level"
LEADER_MIN = 0.06   # a label lifted more than LAB_GAP + this above its bar gets a leader line (N2)
LAB_GAP, LAB_PADX, LAB_SLIDE = 0.16, 0.12, 0.3   # value labels: clearance above obstacles, side clearance, max slide


# ====================================================================== small helpers
def _rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _jget(d, *keys):
    """Nested dict lookup that accepts int or str keys (json.dump turns int keys into str)."""
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k, d.get(str(k)))
    return d


def _close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def pct_rule(values):
    """Script rule (script.draft.json placeholders): integers if every value used is >= 10 %, else 1 decimal."""
    vals = [v for v in values if v is not None]
    return "int" if vals and all(v >= 0.10 for v in vals) else "1dp"


def fmt_pct(v, rule):
    if v is None:
        return "—"
    if rule == "int":
        return f"{v * 100:.0f}%"
    return "<0.1%" if v * 100 < 0.05 else f"{v * 100:.1f}%"


def text_range(s, sub, start=0):
    """Glyph index range of ``sub`` inside tx(s).  With ligatures disabled Manim keeps one submobject per
    character, spaces included (zero-width), so glyph index == character index (checked in tx())."""
    i = s.index(sub, start)
    return i, i + len(sub)


def tx(s, size=FS_LABEL, color=TXT, **kw):
    """en() with one glyph per character (spaces included), so text_range() indices are exact."""
    t = en(s, size, color, disable_ligatures=True, **kw)
    assert len(t) == len(s), f"glyph count {len(t)} != {len(s)} characters: {s!r}"
    return t


def left_at(m, x, y):
    m.move_to([x + m.width / 2, y, 0])
    return m


def wrap(text, size, max_w):
    """Greedy word wrap measured with the real font."""
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        cand = w if not cur else cur + " " + w
        if cur and tx(cand, size).width > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    lines.append(cur)
    return lines


class QuoteLines(VGroup):
    """Left-aligned quote lines (one Text per line) with per-line underlines for any phrase."""

    def __init__(self, text, size, max_w, color=TXT, buff=0.13):
        self.strs = wrap(text, size, max_w)
        super().__init__(*[tx(s, size, color) for s in self.strs])
        self.arrange(DOWN, buff=buff, aligned_edge=LEFT)
        self.full = " ".join(self.strs)
        assert self.full == text, "wrap() changed the quote text"

    def parts(self, phrase):
        """VGroups of the glyphs covering ``phrase`` (one per line it touches; edge spaces trimmed)."""
        a = self.full.index(phrase)
        b = a + len(phrase)
        out, off = [], 0
        for s, m in zip(self.strs, self):
            lo, hi = max(a, off), min(b, off + len(s))
            if lo < hi:
                seg = s[lo - off:hi - off]
                ga = lo - off + (len(seg) - len(seg.lstrip()))
                gb = hi - off - (len(seg) - len(seg.rstrip()))
                if gb > ga:
                    out.append(VGroup(*m[ga:gb]))
            off += len(s) + 1
        return out


def mark_anims(parts, stroke=2.5):
    """White underline + white glyphs (README: brief emphasis never borrows a palette colour)."""
    uls = VGroup(*[Underline(p, color=WHITE, buff=0.05, stroke_width=stroke) for p in parts])
    return uls, [Create(u) for u in uls] + [p.animate.set_color(WHITE) for p in parts]


def hatched_bar(w, h, color, spacing=0.13):
    """Outline + light fill + 45-degree hatch, bottom-left at the origin (the 'share of gradient' bar)."""
    rect = Rectangle(width=w, height=max(h, 1e-3)).set_stroke(color, 2.5).set_fill(color, 0.18)
    rect.move_to([w / 2, max(h, 1e-3) / 2, 0])
    lines = VGroup()
    c = -w
    while c < h:
        x0, x1 = max(0.0, -c), min(w, h - c)
        if x1 - x0 > 0.02:
            lines.add(Line([x0, x0 + c, 0], [x1, x1 + c, 0], stroke_width=2, color=color))
        c += spacing * math.sqrt(2)
    return VGroup(rect, lines)


def solid_bar(w, h, color):
    r = Rectangle(width=w, height=max(h, 1e-3)).set_stroke(color, 2).set_fill(color, 0.85)
    r.move_to([w / 2, max(h, 1e-3) / 2, 0])
    return r


def err_bar(x, y_lo, y_hi, cap=0.09, color=WHITE):
    return VGroup(Line([x, y_lo, 0], [x, y_hi, 0], stroke_width=2.2, color=color),
                  Line([x - cap, y_lo, 0], [x + cap, y_lo, 0], stroke_width=2.2, color=color),
                  Line([x - cap, y_hi, 0], [x + cap, y_hi, 0], stroke_width=2.2, color=color))


# ====================================================================== data (called from construct only)
def quote_check():
    """The two quote strings must be contiguous text of NGP p.5 (whitespace and line-break hyphens normalised)."""
    try:
        raw = subprocess.run(["pdftotext", "-enc", "UTF-8", "-f", "5", "-l", "5", str(NGP_PDF), "-"], capture_output=True,
                             check=True).stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"[seg7] quote check skipped (pdftotext: {e})")
        return
    page = re.sub(r"\s+", " ", raw)
    for q in (NGP_QUOTE, NGP_QUOTE_2):
        print(f"[seg7] quote check vs {NGP_PDF.name} p.5: {'ok' if q in page else 'MISMATCH quote not found'}"
              f" ({q[:40]}...)")


def _ep1_gain(path):
    """(gain dB, n seeds, (mean a, mean b)) of left_half_w0.01 - uniform on the important right half."""
    if not path.exists():
        print(f"MISSING-DATA {path}")
        return None, 0, None
    g = {}
    for r in _rows(path):
        if r["region"] == EP1_REGION:
            g.setdefault(r["variant"], []).append(float(r["psnr_db"]))
    a, b = g.get(EP1_VARIANTS[0], []), g.get(EP1_VARIANTS[1], [])
    if not (a and b):
        print(f"MISSING-DATA {path} ({EP1_REGION}: {EP1_VARIANTS})")
        return None, 0, None
    return float(np.mean(a) - np.mean(b)), min(len(a), len(b)), (float(np.mean(a)), float(np.mean(b)))


def load_ep1():
    out = dict(log2T=None, ctrl_log2T=None)
    out["gain"], out["n"], out["means"] = _ep1_gain(EP1_CSV)
    out["ctrl"], out["ctrl_n"], out["ctrl_means"] = _ep1_gain(EP1_CTRL_CSV)
    if EP1_META.exists():
        meta = json.loads(EP1_META.read_text(encoding="utf-8"))
        out["log2T"] = meta.get("log2T")
        m = re.search(r"T=2\^(\d+) where all 16 levels are 1:1", str(meta.get("control", "")))
        out["ctrl_log2T"] = int(m.group(1)) if m else None
        if m is None:
            print("MISSING-DATA ep01/exp/C/meta.json:control (T of the collision-free control)")
    print(f"[seg7] ep1 recap: {EP1_REGION} PSNR {EP1_VARIANTS[0]}, {EP1_VARIANTS[1]} = {out['means']} -> gain "
          f"{out['gain']} dB ({out['n']} seeds), log2T={out['log2T']}  [ep01/exp/C/weighted_psnr.csv, C/meta.json]")
    print(f"[seg7] ep1 control (collision-free, log2T={out['ctrl_log2T']}, every level 1:1): {out['ctrl_means']} -> gain "
          f"{out['ctrl']} dB ({out['ctrl_n']} seeds)  [ep01/exp/C/weighted_psnr_control_T20_dense.csv]")
    if EP1_SUMMARY.exists():
        s = EP1_SUMMARY.read_text(encoding="utf-8")
        m = re.search(r"left_half_w0\.01 − uniform = \+([\d.]+) dB", s)
        ok = m is not None and out["gain"] is not None and f"{out['gain']:.2f}" == m.group(1)
        print(f"[seg7] ep1 cross-check vs ep01/exp/summary.md: {'ok' if ok else 'MISMATCH ' + str(m and m.group(1))}")
        m = re.search(r"對照[^\n]*?右半 ([\d.]+) → ([\d.]+) dB（\+([\d.]+)）", s)
        ok = (m is not None and out["ctrl"] is not None and f"{out['ctrl']:.2f}" == m.group(3)
              and f"{out['ctrl_means'][1]:.2f}" == m.group(1) and f"{out['ctrl_means'][0]:.2f}" == m.group(2))
        print(f"[seg7] ep1 control cross-check vs ep01/exp/summary.md: {'ok' if ok else 'MISMATCH ' + str(m and m.groups())}")
    return out


def load_judgement():
    p = need("judgement.json")
    if p is None:
        return {}
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"MISSING-DATA judgement.json (unreadable: {e})")
        return {}
    if not isinstance(j, dict):
        print("MISSING-DATA judgement.json (not an object)")
        return {}
    print("[seg7] judgement.json: " + ", ".join(f"{k}={j.get(k)!r}" for k in
                                                ("E2_promote_step_contrast", "E3_show", "uniform_fog", "E_paper_holds")))
    return j


def load_e1(J):
    p = need("E/vertex_classes.csv")
    if p is None:
        return None
    rows = [r for r in _rows(p) if r["log2T"] == E_LOG2T]
    keys = ("frac_others_empty", "frac_others_inside", "frac_others_surface")
    lv = [r for r in rows if r["level"] != "all" and r.get("is_dense") == "0"
          and (_num(r["n_surface"]) or 0) > 0 and all(_num(r[k]) is not None for k in keys)]
    if not lv:
        print("MISSING-DATA E/vertex_classes.csv (no hashed-level rows with surface vertices, log2T=19)")
        return None
    ns = np.array([float(r["n_surface"]) for r in lv])
    out = {k: float((ns * np.array([float(r[k]) for r in lv])).sum() / ns.sum()) for k in keys}
    out["n_levels"] = len(lv)
    print(f"[seg7] E1 log2T=19 level=all (n_surface-weighted over {len(lv)} hashed levels): "
          + ", ".join(f"{k}={out[k]:.6f}" for k in keys))
    allrow = [r for r in rows if r["level"] == "all"]
    if allrow:
        ok = all(_close(_num(allrow[0][k]), out[k], 1e-4) for k in keys)
        print(f"[seg7] E1 cross-check vs the CSV's level=all row: {'ok' if ok else 'MISMATCH ' + str(allrow[0])}")
    jv = _jget(J, "E1_level_all_n_surface_weighted", "T2^19")
    if isinstance(jv, dict):
        ok = all(_close(jv.get(k), out[k]) for k in keys)
        print(f"[seg7] E1 cross-check vs judgement.json: {'ok' if ok else 'MISMATCH ' + str(jv)}")
    return out


def load_init(J):
    p = need("E/meta.json")
    if p is None:
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    vals = {k: _num(m.get(k)) for k in ("sigma_init_min", "sigma_init_max", "sigma_init_mean")}
    if any(v is None for v in vals.values()):
        print("MISSING-DATA E/meta.json:sigma_init_min/max/mean")
        return None
    ratio = vals["sigma_init_max"] / vals["sigma_init_min"] if vals["sigma_init_min"] > 0 else float("inf")
    print(f"[seg7] E init sigma min {vals['sigma_init_min']:.6f} max {vals['sigma_init_max']:.6f} "
          f"mean {vals['sigma_init_mean']:.6f}; max/min = {ratio:.5f} (uniform-fog wording if <= {UNIFORM_FOG_RATIO})")
    jf = J.get("uniform_fog")
    if isinstance(jf, bool):
        print(f"[seg7] uniform_fog cross-check: judgement {jf}, recomputed {ratio <= UNIFORM_FOG_RATIO}: "
              f"{'ok' if jf == (ratio <= UNIFORM_FOG_RATIO) else 'MISMATCH'}")
    else:
        print(f"MISSING-DATA judgement.json:uniform_fog (undecided; got {jf!r}; screen shows only the numbers)")
    return vals


def load_e2(J):
    """{(step, class): {col: (mean, sd or None, n)}} for log2T=19, level=all; plus ratios and the promotion check."""
    p = need("E/grad_share.csv")
    if p is None:
        return None
    rows = [r for r in _rows(p) if r["log2T"] == E_LOG2T and r["level"] == "all"]
    cols = ("vertex_frac", "visit_frac", "grad_frac")
    S = {}
    for st in E2_STEPS:
        for c in CLASSES:
            rs = [r for r in rows if int(float(r["step"])) == st and r["class"] == c]
            if not rs:
                continue
            S[(st, c)] = {}
            for col in cols:
                v = np.array([_num(r[col]) for r in rs if _num(r[col]) is not None])
                S[(st, c)][col] = (float(v.mean()) if v.size else None,
                                   float(v.std(ddof=1)) if v.size > 1 else None, int(v.size))
    have = sorted({k[0] for k in S})
    if E2_MAIN not in have:
        print("MISSING-DATA E/grad_share.csv (no log2T=19 level=all rows at step 5000)")
        return None
    extra = sorted({int(float(r["step"])) for r in rows} - set(E2_STEPS))
    if extra or have != list(E2_STEPS):
        print(f"MISMATCH E/grad_share.csv steps {have} (+{extra}) vs SPEC {list(E2_STEPS)}")
    seeds = sorted({r["seed"] for r in rows})

    def m(st, c, col):
        return S.get((st, c), {}).get(col, (None, None, 0))[0]

    def ratio(st, col):
        g, d = m(st, "empty", "grad_frac"), m(st, "empty", col)
        return g / d if g is not None and d else None

    E = dict(S=S, m=m, seeds=seeds, rv={st: ratio(st, "vertex_frac") for st in E2_STEPS},
             rs={st: ratio(st, "visit_frac") for st in E2_STEPS})
    for st in E2_STEPS:
        print(f"[seg7] E2 step {st} (mean of {len(seeds)} seeds): " + "; ".join(
            f"{c} v={m(st, c, 'vertex_frac')} s={m(st, c, 'visit_frac')} g={m(st, c, 'grad_frac')}" for c in CLASSES)
              + f" | empty r_v={E['rv'][st]} r_s={E['rs'][st]}")
    r1, r2 = E["rv"][E2_EARLY], E["rv"][E2_MAIN]
    E["promote_csv"] = (r1 - E2_PROMOTE_THR) * (r2 - E2_PROMOTE_THR) < 0 if r1 is not None and r2 is not None else None
    print(f"[seg7] E2 promotion recomputed (SPEC 4: empty r_v step 100 = {r1}, step 5000 = {r2}, threshold "
          f"{E2_PROMOTE_THR}): {E['promote_csv']}")
    # cross-checks against summarize.py's judgement.json
    for key, mine in (("E2_rv", E["rv"]), ("E2_rs", E["rs"])):
        for st in E2_STEPS:
            jv = _jget(J, key, st, "empty")
            if jv is None:
                if J:
                    print(f"[seg7] {key}[{st}].empty not in judgement.json")
                continue
            print(f"[seg7] {key}[{st}].empty judgement {jv} vs csv {mine[st]}: "
                  f"{'ok' if _close(jv, mine[st]) else 'MISMATCH'}")
    jm = J.get("E2_merged_step5000_T19")
    if isinstance(jm, dict):
        bad = [(c, col) for c in CLASSES for col in ("vertex_frac", "visit_frac", "grad_frac")
               if not _close(_jget(jm, c, col), m(E2_MAIN, c, col))]
        print(f"[seg7] E2 step-5000 shares vs judgement.json: {'ok' if not bad else 'MISMATCH ' + str(bad)}")
    return E


def load_e3(J):
    p = need("E/slot_duel.csv")
    if p is None:
        return None
    rows = _rows(p)
    if not rows:
        print("MISSING-DATA E/slot_duel.csv (empty)")
        return None
    lv = max(int(r["level"]) for r in rows)
    v = np.array([float(r["surface_grad_frac"]) for r in rows if int(float(r["step"])) == E3_STEP
                  and int(r["level"]) == lv and _num(r["surface_grad_frac"]) is not None])
    if not v.size:
        print("MISSING-DATA E/slot_duel.csv (no step-5000 rows on the finest level)")
        return None
    q1, q2, q3 = (float(x) for x in np.quantile(v, [0.25, 0.5, 0.75]))
    lo, hi = (float(x) for x in np.percentile(v, E3_WHISKERS))
    seeds = sorted({r["seed"] for r in rows})
    print(f"[seg7] E3 level {lv} step {E3_STEP} ({v.size} slots, seeds {seeds} pooled): Q1 {q1:.4f} median {q2:.4f} "
          f"Q3 {q3:.4f}; whiskers p{E3_WHISKERS[0]} {lo:.4f} p{E3_WHISKERS[1]} {hi:.4f}")
    side = q1 > E3_SIDE or q3 < E3_SIDE
    for k, mine in (("E3_q1", q1), ("E3_median", q2), ("E3_q3", q3)):
        if k in J:
            print(f"[seg7] {k} judgement {J[k]} vs csv {mine}: {'ok' if _close(J[k], mine) else 'MISMATCH'}")
    if isinstance(J.get("E3_show"), bool) and J["E3_show"] != side:
        print(f"MISMATCH E3_show {J['E3_show']} but Q1-Q3 [{q1:.4f}, {q3:.4f}] one side of 0.5 = {side}")
    return dict(q1=q1, q2=q2, q3=q3, lo=lo, hi=hi, n=int(v.size), level=lv, seeds=seeds)


def load_all():
    quote_check()
    J = load_judgement()
    D = dict(J=J, ep1=load_ep1(), e1=load_e1(J), init=load_init(J), e2=load_e2(J))
    pv = J.get("E2_promote_step_contrast")
    if isinstance(pv, bool):
        D["promote"] = pv
        pc = D["e2"]["promote_csv"] if D["e2"] else None
        if pc is not None and pc != pv:
            print(f"MISMATCH E2_promote_step_contrast: judgement {pv}, recomputed from E/grad_share.csv {pc}")
    else:
        D["promote"] = False
        print(f"MISSING-DATA judgement.json:E2_promote_step_contrast (undecided; got {pv!r}) -> step-5000 layout")
    ev = J.get("E3_show")
    if ev is True:
        D["e3_state"] = "show"
        D["e3"] = load_e3(J)
    elif ev is False:
        D["e3_state"], D["e3"] = "hide", None
        if (EXP_DIR / "E" / "slot_duel.csv").exists():
            load_e3(J)      # cross-check only (nothing is drawn)
    else:
        D["e3_state"], D["e3"] = "undecided", None
        print(f"MISSING-DATA judgement.json:E3_show (undecided; got {ev!r}) -> no E3 inset")
    print(f"[seg7] layout: E2 {'step 100 vs 5000 (promoted)' if D['promote'] else 'step 5000 only'}; "
          f"E3 inset {D['e3_state']}")
    return D


# ====================================================================== the scene
class Seg7(SegScene):
    SEG = 7

    def construct(self):
        D = load_all()
        self.chart = None
        self.s1_recap_quote(D)
        self.s2_reading(D)
        self.s3_e1(D)
        self.s4_e2(D)
        self.s5_numbers(D)
        self.finish()

    # ------------------------------------------------------------ s7_01  recap + quote card
    def s1_recap_quote(self, D):
        self.cue("s7_01")
        head = en("Last episode: does the surface really dominate?", FS_BODY, WHITE, weight=BOLD)
        left_at(head, SAFE_LEFT, SAFE_TOP - 0.25)
        # thumbnail: Manim redraw of episode 1's "two gradients hit one slot" frame
        frame = RoundedRectangle(width=4.0, height=2.15, corner_radius=0.12).set_stroke(GREY_B, 2)
        frame.move_to([SAFE_LEFT + 2.0, head.get_bottom()[1] - 0.25 - 1.075, 0])
        fx, fy = frame.get_center()[:2]
        obj = Ellipse(width=1.6, height=0.8).set_stroke(ORANGE, 3).set_fill(BLUE_D, 0.3).move_to([fx - 1.05, fy - 0.6, 0])
        d_s = Dot(obj.get_top(), 0.08, color=ORANGE).set_z_index(3)
        d_e = Dot([fx - 1.5, fy + 0.75, 0], 0.08, color=GREY_B).set_z_index(3)
        tab = hash_table(5, 2, cell_w=0.26, cell_h=0.2, color=GREY_B, index_labels=False).move_to([fx + 0.1, fy + 0.05, 0])
        R = 2
        l_s = Line(d_s.get_center(), tab.row(R).get_left(), color=ORANGE, stroke_width=2.5)
        l_e = Line(d_e.get_center(), tab.row(R).get_left(), color=GREY_B, stroke_width=2)
        tip = tab.row(R).get_right() + RIGHT * 0.05
        a_s = Arrow(tip + RIGHT * 1.0 + DOWN * 0.6, tip, buff=0, color=ORANGE, stroke_width=7,
                    max_tip_length_to_length_ratio=0.3)
        a_e = Arrow(tip + RIGHT * 0.7 + UP * 0.5, tip, buff=0, color=GREY_B, stroke_width=3,
                    max_tip_length_to_length_ratio=0.25)
        qm = en("?", FS_BODY, WHITE, weight=BOLD).move_to(tip + RIGHT * 1.2 + UP * 0.25)
        thumb = VGroup(frame, obj, l_s, l_e, d_s, d_e, tab, a_s, a_e, qm)
        thumb_tag = inline_tag("Illustration", "episode 1, redrawn")
        left_at(thumb_tag, frame.get_left()[0], frame.get_bottom()[1] - 0.27)
        # recap text (episode-1 numbers from its CSV)
        e1 = D["ep1"]
        gain = f"{e1['gain']:+.2f} dB" if e1["gain"] is not None else "—"
        ctrl = f"{e1['ctrl']:+.2f} dB" if e1["ctrl"] is not None else "—"
        x0 = frame.get_right()[0] + 0.3
        # N4: two result lines + one note line (was four lines, ~25 words fewer; the T = 2^20 table is "collision-free",
        # so "every level 1:1" was a repeat)
        s2_ = f"{gain} only after faking unequal importance"
        r2b_ = tx(s2_, FS_LABEL, TXT)
        VGroup(*r2b_[slice(*text_range(s2_, gain))]).set_color(WHITE)
        r2 = VGroup(tx("2D image, no empty space:", FS_LABEL, TXT), r2b_).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        s2b = f"collision-free table: {ctrl}"           # M1: ep01 control, T = 2^20, every level 1:1
        r2b = tx(s2b, FS_LABEL, TXT)
        VGroup(*r2b[slice(*text_range(s2b, ctrl))]).set_color(WHITE)
        r3 = VGroup(tx(f"right-half PSNR gain, mean of {e1['n']} seeds", FS_SMALL, DIM),
                    tx(f"T = 2^{e1['log2T']} (collision-free: 2^{e1['ctrl_log2T']})", FS_SMALL, DIM)
                    ).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        recap = VGroup(r2, r2b, r3).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        if recap.width > SAFE_RIGHT - x0:
            print(f"[seg7] s7_01 recap scaled by {(SAFE_RIGHT - x0) / recap.width:.3f}")
            recap.scale_to_fit_width(SAFE_RIGHT - x0)
        ep_tag = inline_tag("Our experiment", "episode 1")
        ep_tag.next_to(r2b, RIGHT, buff=0.35)                        # beside the (short) control line
        rc = VGroup(recap, ep_tag)
        left_at(rc, x0, frame.get_center()[1])
        rc.shift((frame.get_top()[1] - rc.get_top()[1]) * UP)      # top-aligned with the thumbnail
        self.recap_all = VGroup(head, thumb, thumb_tag, recap, ep_tag)

        # quote card (bottom half for now; moves to the top in s7_02)
        QW = SAFE_RIGHT - SAFE_LEFT - 0.45
        q_main = QuoteLines(f"“{NGP_QUOTE}”", FS_SMALL + 2, QW, TXT, buff=0.12)
        q_more = tx(f"“… {NGP_QUOTE_2} …”", FS_SMALL, DIM)
        p_tag = inline_tag("Paper")
        card = VGroup(q_main, q_more).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        p_tag.next_to(q_more, RIGHT, buff=0.4)
        bar = Line(UP, DOWN, color=GREY_B, stroke_width=3)
        bar.put_start_and_end_on(q_main.get_corner(UL) + LEFT * 0.2, q_more.get_corner(DL) + LEFT * 0.2)
        card.add(p_tag, bar)
        left_at(card, SAFE_LEFT + 0.05, 0)
        card.shift((min(thumb_tag.get_bottom()[1], rc.get_bottom()[1]) - 0.25 - card.get_top()[1]) * UP)
        src = source_tag(NGP_SRC)
        self.q_main, self.card, self.src1 = q_main, card, src
        print(f"[seg7] quote card {len(q_main)} lines, bottom y {card.get_bottom()[1]:.2f}, source top {src.get_top()[1]:.2f}")
        overlaps("s7_01", [("head", head), ("thumb", thumb), ("thumb_tag", thumb_tag), ("r2", r2),
                           ("r2b", r2b), ("r3a", r3[0]), ("r3b", r3[1]), ("ep_tag", ep_tag), ("card", card), ("src", src)])

        w = self.fit("s7_01", 1.0, 1.1, 1.3, 0.9, 1.0, 1.1, 0.5)
        self.play(FadeIn(head), FadeIn(VGroup(frame, obj, tab, d_s, d_e)), FadeIn(thumb_tag), run_time=w[0])
        self.play(Create(l_s), Create(l_e), GrowArrow(a_s), GrowArrow(a_e), FadeIn(qm), FadeIn(recap), FadeIn(ep_tag),
                  run_time=w[1])
        self.play(FadeIn(card), FadeIn(src), run_time=w[2])
        self.quote_marks, self.quote_lit = [], []
        for k, ph in enumerate(QUOTE_MARKS):
            parts = q_main.parts(ph)
            self.quote_lit += [g for p in parts for g in p]
            uls, anims = mark_anims(parts)
            self.quote_marks.append(uls)
            self.play(*anims, run_time=w[3 + k])
        self.wait(w[6])
        self.check_safe("s7_01")

    # ------------------------------------------------------------ s7_02  our reading + computed bound
    def s2_reading(self, D):
        self.cue("s7_02")
        card = VGroup(self.card, *self.quote_marks)
        dy = (SAFE_TOP - 0.05) - self.card.get_top()[1]
        top_card_bottom = self.card.get_bottom()[1] + dy
        # w_k = T_k alpha_k  +  the two mapping rows (Our reading)
        eq = MathTex("w_k", "=", "T_k", r"\cdot", r"\alpha_k", font_size=50)
        eq[0].set_color(YELLOW)
        eq[2].set_color(TEAL_C)
        eq[4].set_color(BLUE_C)
        y_eq = top_card_bottom - 0.72
        left_at(eq, SAFE_LEFT + 0.1, y_eq)

        def map_row(word, col, sym, gloss):
            w_ = tx(word, FS_LABEL, col)
            arr = MathTex(r"\leftrightarrow", font_size=36, color=TXT)
            s_ = MathTex(sym, font_size=40, color=col)
            g_ = tx(gloss, FS_SMALL, DIM)
            return w_, arr, s_, g_

        rows = [map_row("visibility?", TEAL_C, "T_k", "transmittance: light not yet blocked"),
                map_row("density?", BLUE_C, r"\alpha_k", "this sample's own opacity")]
        xw = eq.get_right()[0] + 0.4             # left edge of the "?" word column
        wmax = max(r[0].width for r in rows)
        for k, (w_, arr, s_, g_) in enumerate(rows):
            y = y_eq + 0.3 - k * 0.62
            w_.move_to([xw + wmax - w_.width / 2, y, 0])
            arr.move_to([xw + wmax + 0.45, y, 0])
            s_.move_to([xw + wmax + 0.95, y, 0])
            left_at(g_, xw + wmax + 1.4, y)
        map_g = VGroup(*[m for r in rows for m in r])
        read_tag = inline_tag("Our reading")
        left_at(read_tag, map_g.get_right()[0] + 0.3, (rows[0][0].get_y() + rows[1][0].get_y()) / 2)
        # |update| <= w_k (Computed)
        y_b = y_eq - 1.1
        bound = MathTex(r"|\text{update to sample } k|", r"\le", "w_k", font_size=40, color=TXT)
        bound[2].set_color(YELLOW)
        left_at(bound, SAFE_LEFT + 0.1, y_b)
        paren = en_markup("(color path = w<sub>k</sub>,  log-density path ≤ w<sub>k</sub>)", FS_SMALL + 2, DIM)
        left_at(paren, bound.get_right()[0] + 0.35, y_b)
        # NGP §5.4, p.9: "the first of which we treat as log-space density" (pdftotext -f 9 -l 9 ep01/paper.pdf)
        comp_tag = inline_tag("Computed", "for a log-density model like NGP's and ours · §5.4, p.9")
        left_at(comp_tag, SAFE_LEFT + 0.1, y_b - 0.5)
        cap_box = SurroundingRectangle(VGroup(bound[1], bound[2]), color=WHITE, buff=0.08, stroke_width=2.5)
        # the take-away card
        cs = "a cap is not a share · each slot is shared → we measure"
        ct = tx(cs, FS_LABEL, WHITE)
        cframe = SurroundingRectangle(ct, buff=0.18, corner_radius=0.1).set_stroke(GREY_B, 2)
        ccard = VGroup(cframe, ct)
        left_at(ccard, SAFE_LEFT + 0.05, comp_tag.get_bottom()[1] - 0.2 - ccard.height / 2)
        print(f"[seg7] s7_02 card bottom {ccard.get_bottom()[1]:.2f} (source tag top {self.src1.get_top()[1]:.2f})")
        uls_c = VGroup(*[Underline(VGroup(*ct[slice(*text_range(cs, p))]), color=WHITE, buff=0.05, stroke_width=2.5)
                         for p in ("a cap is not a share", "each slot is shared")])
        overlaps("s7_02", [("card", self.card.copy().shift(dy * UP)), ("eq", eq), ("map", map_g),
                           ("read_tag", read_tag), ("bound", bound), ("paren", paren), ("comp_tag", comp_tag),
                           ("ccard", ccard), ("src", self.src1)])
        self.s2_all = VGroup(card, eq, map_g, read_tag, bound, paren, comp_tag, cap_box, ccard, uls_c)

        # M3: the quote steps back -- every glyph except the three underlined phrases dims (the Paper pill stays)
        lit = {id(g) for g in self.quote_lit}
        q_more, bar = self.card[1], self.card[3]          # card = (q_main, q_more, Paper pill, bar)
        dim = VGroup(*[g for line in self.q_main for g in line if id(g) not in lit], q_more, bar)
        w = self.fit("s7_02", 0.3, 0.8, 0.85, 0.85, 1.5, 1.5, 1.4, 1.6, 1.9)
        # dimmed text must still read on a phone (>= 4.5:1 on the 12/255 background): TXT x 0.55 ~ 130/255,
        # DIM (q_more, bar) x 0.75; the highlighted phrases stay white at full strength
        dim_a = VGroup(*[g for line in self.q_main for g in line if id(g) not in lit])
        self.play(FadeOut(self.recap_all), dim_a.animate.set_opacity(0.55), VGroup(q_more, bar).animate.set_opacity(0.75),
                  run_time=w[0])
        # the quote finishes sliding up before w_k and the "Our reading" tag start (they sit where the quote was)
        self.play(card.animate.shift(dy * UP), run_time=w[1] * 0.55)
        self.play(Write(eq), FadeIn(read_tag), run_time=w[1] * 0.45)
        self.play(FadeIn(VGroup(*rows[0])), run_time=w[2])
        self.play(FadeIn(VGroup(*rows[1])), run_time=w[3])
        self.play(Write(bound), run_time=w[4])
        self.play(FadeIn(paren), FadeIn(comp_tag), run_time=w[5])
        self.play(Create(cap_box), run_time=w[6])
        self.play(FadeIn(ccard), run_time=w[7])
        self.play(*[Create(u) for u in uls_c], run_time=w[8])
        self.check_safe("s7_02")

    # ------------------------------------------------------------ s7_03  E1 (on screen only) + initial density
    def s3_e1(self, D):
        self.cue("s7_03")
        tag = kind_tag(*TAG_E)
        # illustration: one table slot shared by vertices of every class (no proportions implied)
        obj = Circle(radius=1.1).set_stroke(ORANGE, 3.5).set_fill(BLUE_D, 0.3).move_to([-4.85, 0.25, 0])
        c = obj.get_center()
        pts = {"focal": c + 1.1 * np.array([math.cos(0.7), math.sin(0.7), 0]),
               "surface": c + 1.1 * np.array([math.cos(-0.6), math.sin(-0.6), 0]),
               "inside": c + np.array([-0.1, -0.55, 0]),
               "empty": np.array([-5.75, 2.35, 0])}
        cls_of = {"focal": "surface", "surface": "surface", "inside": "inside", "empty": "empty"}
        slot = Rectangle(width=0.95, height=0.42).set_stroke(WHITE, 2.5).set_fill(GREY_E, 0.6).move_to([-1.75, 1.0, 0])
        slot_l = tx("one table slot", FS_SMALL, DIM).next_to(slot, DOWN, buff=0.15)
        dots = VGroup(*[Dot(p, 0.12 if k == "focal" else 0.09, color=CLASS_COL[cls_of[k]]).set_z_index(3)
                        for k, p in pts.items()])
        ring = Circle(radius=0.2).set_stroke(WHITE, 2.5).move_to(pts["focal"]).set_z_index(3)
        links = VGroup(*[Line(p, slot.get_left(), color=CLASS_COL[cls_of[k]], stroke_width=4 if k == "focal" else 2.5)
                         for k, p in pts.items()])
        leg = VGroup()
        for cl in CLASSES:
            leg.add(VGroup(Dot(radius=0.09, color=CLASS_COL[cl]), tx(CLASS_NAME[cl], FS_SMALL, CLASS_COL[cl]))
                    .arrange(RIGHT, buff=0.12))
        leg.arrange(RIGHT, buff=0.35)
        left_at(leg, SAFE_LEFT + 0.1, -1.55)
        ill_tag = inline_tag("Illustration")
        left_at(ill_tag, SAFE_LEFT + 0.1, -2.15)
        sketch = VGroup(obj, links, dots, ring, slot, slot_l)

        # M2: initial density first (top of the right column; the sentence opens with "uniform fog"), E1 below
        X0 = -0.5
        h2 = tx("Before training:", FS_LABEL, TXT)
        left_at(h2, X0, 2.25)
        ini = D["init"]
        if ini is not None:
            # 2 decimals when the narration quotes the range (fallback sentence, uniform_fog False), else the
            # 4 decimals of summary.md (2 decimals would print "1.00 to 1.00")
            nd = 2 if D["J"].get("uniform_fog") is False else 4
            sig = en_markup(f'density <span foreground="{BLUE_C.to_hex()}">σ</span> from '
                            f"{ini['sigma_init_min']:.{nd}f} to {ini['sigma_init_max']:.{nd}f}", FS_LABEL, TXT)
            sub = en_markup(f"mean {ini['sigma_init_mean']:.{nd}f} · seed 0 · 10<sup>5</sup> random points in "
                            "[−1, 1]<sup>3</sup>", FS_SMALL, DIM)
            ig = VGroup(sig, sub).arrange(DOWN, buff=0.2, aligned_edge=LEFT)      # room for the underline
        else:
            ig = pending_box(6.2, 0.6, "DATA PENDING · E/meta.json")
        left_at(ig, X0, h2.get_bottom()[1] - 0.2 - ig.height / 2)
        emph = (Underline(ig[0], color=WHITE, buff=0.06, stroke_width=3) if ini is not None
                else SurroundingRectangle(ig, color=WHITE, buff=0.05, stroke_width=2.5))
        # E1 numbers (Our experiment; on screen only)
        h1 = tx("Slots holding a surface corner:", FS_LABEL, TXT)
        left_at(h1, X0, ig.get_bottom()[1] - 0.7)
        e1 = D["e1"]
        if e1 is not None:
            big = tx(fmt_pct(e1["frac_others_empty"], "1dp"), FS_TITLE, WHITE, weight=BOLD)
            rest = VGroup(tx("of their other corners", FS_LABEL, TXT), tx("are empty space", FS_LABEL, GREY_B))
            rest.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
            line2 = VGroup(big, rest).arrange(RIGHT, buff=0.25)
            s_in, s_su = fmt_pct(e1["frac_others_inside"], "1dp"), fmt_pct(e1["frac_others_surface"], "1dp")
            line3 = VGroup(tx(f"inside {s_in}", FS_SMALL, BLUE_D), tx("·", FS_SMALL, DIM),
                           tx(f"surface {s_su}", FS_SMALL, ORANGE)).arrange(RIGHT, buff=0.15)
            e1g = VGroup(line2, line3).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        else:
            e1g = pending_box(6.2, 1.2, "DATA PENDING · E/vertex_classes.csv")
        left_at(e1g, X0, h1.get_bottom()[1] - 0.25 - e1g.height / 2)
        overlaps("s7_03", [("tag", tag), ("sketch", sketch), ("leg", leg), ("ill_tag", ill_tag), ("h1", h1),
                           ("e1", e1g), ("h2", h2)]
                 + ([("sig", ig[0]), ("sub", ig[1]), ("emph", emph)] if ini is not None else [("init", ig)]))
        self.s3_all = VGroup(sketch, leg, ill_tag, h1, e1g, h2, ig, emph)
        self.e_tag = tag

        w = self.fit("s7_03", 0.4, 0.9, 0.8, 1.0, 1.0, 1.0, 1.4)
        self.play(FadeOut(self.s2_all), FadeOut(self.src1), run_time=w[0])
        self.play(FadeIn(tag), FadeIn(h2), FadeIn(ig), run_time=w[1])
        t_init = self.now()
        self.play(Create(emph), run_time=w[2])
        self.play(FadeIn(VGroup(obj, dots, ring, slot, slot_l)), FadeIn(ill_tag), run_time=w[3])
        self.play(LaggedStart(*[Create(l) for l in links], lag_ratio=0.25), FadeIn(leg), FadeIn(h1), run_time=w[4])
        self.play(FadeIn(e1g), run_time=w[5])
        self.wait(w[6])
        print(f"[seg7] s7_03 initial-density block fully visible {self.left('s7_03') + self.now() - t_init:.2f} s "
              f"before s7_04 (E1 appears {w[2] + w[3] + w[4]:.2f} s after it)")
        self.check_safe("s7_03")

    # ------------------------------------------------------------ E2 chart (built at s7_04)
    def build_chart(self, D):
        E, promote = D["e2"], D["promote"]
        steps = [E2_EARLY, E2_MAIN] if promote else [E2_MAIN]
        AX_X, BASE_Y, BAR_H = -5.55, -1.95, 2.2             # 100 % = BAR_H (room above for labels, titles, r lines)
        if promote:
            centers = {E2_EARLY: [-4.65, -3.1, -1.55], E2_MAIN: [0.05, 1.6, 3.15]}
            BW, OFF = 0.5, 0.29
        else:
            centers = {E2_MAIN: [-4.45, -2.45, -0.45]}
            BW, OFF = 0.62, 0.36
        ch = dict(steps=steps, centers=centers, BASE_Y=BASE_Y, BAR_H=BAR_H)
        sk = VGroup()
        yv = lambda f: BASE_Y + f * BAR_H  # noqa: E731
        sk.add(Line([AX_X, BASE_Y, 0], [AX_X, yv(1.0) + 0.1, 0], color=DIM, stroke_width=2))
        for f, lab in ((0, "0%"), (0.5, "50%"), (1.0, "100%")):
            sk.add(Line([AX_X - 0.08, yv(f), 0], [AX_X, yv(f), 0], color=DIM, stroke_width=2))
            t = tx(lab, FS_SMALL, DIM)
            sk.add(t.move_to([AX_X - 0.14 - t.width / 2, yv(f), 0]))
        titles, glabels = VGroup(), VGroup()
        gsize = FS_LABEL if not promote else FS_SMALL
        for st in steps:
            cs = centers[st]
            x_lo, x_hi = (AX_X if st == steps[0] else cs[0] - 0.75), cs[-1] + 0.75
            sk.add(Line([x_lo, BASE_Y, 0], [x_hi, BASE_Y, 0], color=DIM, stroke_width=2))
            for f in (0.5, 1.0):
                sk.add(DashedLine([max(x_lo, AX_X) + 0.05, yv(f), 0], [x_hi, yv(f), 0], dash_length=0.06,
                                  stroke_width=1.2, color=GREY_D))
            titles.add(tx(f"step {st:,}", FS_LABEL, WHITE).move_to([(cs[0] + cs[-1]) / 2, yv(1.0) + 0.85, 0]))
            for x, cl in zip(cs, CLASSES):
                gl = tx(CLASS_NAME[cl], gsize, CLASS_COL[cl])
                if promote and " " in CLASS_NAME[cl]:      # narrow groups: "empty / space" on two lines
                    gl = VGroup(*[tx(wd, gsize, CLASS_COL[cl]) for wd in CLASS_NAME[cl].split(" ")])
                    gl.arrange(DOWN, buff=0.04)
                glabels.add(gl.move_to([x, BASE_Y - 0.1 - gl.height / 2, 0]))
        sk.add(titles, glabels)
        ch["titles"], ch["glabels"] = titles, glabels
        # legend
        sw_v = solid_bar(0.3, 0.26, GREY_A)
        sw_g = hatched_bar(0.3, 0.26, GREY_A, spacing=0.09)
        n_seeds = len(E["seeds"]) if E else SPEC_SEEDS
        eb = err_bar(0, -0.13, 0.13, cap=0.07, color=WHITE)
        leg1 = VGroup(VGroup(sw_v, tx("share of corners", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12),
                      VGroup(sw_g, tx("share of gradient", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12),
                      VGroup(eb, tx(f"±1 sample std, {n_seeds} seeds", FS_SMALL, TXT)).arrange(RIGHT, buff=0.12))
        leg1.arrange(RIGHT, buff=0.4)
        left_at(leg1, SAFE_LEFT + 0.05, 2.95)
        leg2 = tx("visits = share of corner look-ups", FS_SMALL, DIM)
        left_at(leg2, SAFE_LEFT + 0.05, 2.55)
        ch["legend"] = VGroup(leg1, leg2)
        ch["skeleton"] = sk
        # bars (or one pending box for the whole plot area)
        ch["bars"], ch["pending"] = {}, None
        if E is None:
            x_l, x_r = AX_X + 0.15, max(c[-1] for c in centers.values()) + 0.7
            pb = pending_box(x_r - x_l, BAR_H * 0.9, "DATA PENDING · E/grad_share.csv")
            pb.move_to([(x_l + x_r) / 2, BASE_Y + BAR_H * 0.45 + 0.04, 0])
            ch["pending"] = pb
            return ch
        rules = {}
        for cl in CLASSES:
            for col, sts in (("vertex_frac", steps), ("visit_frac", steps),
                             ("grad_frac", E2_STEPS if not promote else steps)):
                rules[(cl, col)] = pct_rule([E["m"](s, cl, col) for s in sts])
        ch["rules"] = rules
        for st in steps:
            for x, cl in zip(centers[st], CLASSES):
                S = E["S"].get((st, cl))
                if S is None:
                    pb = pending_box(1.3 * BW * 2, BAR_H * 0.4, "PENDING").move_to([x, BASE_Y + BAR_H * 0.2, 0])
                    ch["bars"][(st, cl)] = dict(pending=pb)
                    print(f"MISSING-DATA E/grad_share.csv (step {st}, class {cl})")
                    continue
                item = {}
                for key, col, dx, maker in (("v", "vertex_frac", -OFF, solid_bar), ("g", "grad_frac", OFF, hatched_bar)):
                    mean, sd, n = S[col]
                    bar = maker(BW, (mean or 0) * BAR_H, CLASS_COL[cl])
                    bar.shift([x + dx - BW / 2, BASE_Y, 0])
                    top = yv(mean or 0)
                    errs = None
                    if sd is not None:
                        errs = err_bar(x + dx, yv(max(0.0, mean - sd)), yv(min(1.0, mean + sd)))
                        top = max(top, yv(min(1.0, mean + sd)))
                    lab = tx(fmt_pct(mean, rules[(cl, col)]), FS_SMALL, WHITE)
                    lab.move_to([x + dx, top + LAB_GAP + lab.height / 2, 0])
                    item[key], item["e" + key], item["l" + key] = bar, errs, lab
                vm = S["visit_frac"][0]
                item["visit"] = tx(f"visits {fmt_pct(vm, rules[(cl, 'visit_frac')])}", FS_SMALL, DIM)
                y_vis = min(g.get_bottom()[1] for g in glabels) - 0.2
                item["visit"].move_to([x, y_vis - item["visit"].height / 2, 0])
                ch["bars"][(st, cl)] = item
        self.place_labels(ch, [yv(0.5), yv(1.0)])
        return ch

    @staticmethod
    def place_labels(ch, grid):
        """L3: every value label (and the underline later drawn LAB_GAP/3 below it) stays clear of bar tops, error
        bars, the dashed 50 % / 100 % lines and the other bars of its panel (sideways slide first, else lift)."""
        def hit(a, b, px, py):
            return (a.get_left()[0] - px < b.get_right()[0] and b.get_left()[0] - px < a.get_right()[0]
                    and a.get_bottom()[1] - py < b.get_top()[1] and b.get_bottom()[1] - py < a.get_top()[1])

        def clear_grid(lab):
            for yg in grid:
                if lab.get_bottom()[1] - LAB_GAP < yg < lab.get_top()[1] + 0.06:
                    lab.shift(UP * (yg + LAB_GAP - lab.get_bottom()[1]))

        for st in ch["steps"]:
            its = [ch["bars"][(st, cl)] for cl in CLASSES if "v" in ch["bars"].get((st, cl), {})]
            obst = [it[k] for it in its for k in ("v", "g", "ev", "eg") if it.get(k) is not None]
            for it in its:
                for k in ("v", "g"):
                    lab, own = it["l" + k], (it[k], it.get("e" + k))
                    for _ in range(4):
                        bad = [m for m in obst if m is not own[0] and m is not own[1] and hit(lab, m, LAB_PADX, LAB_GAP)]
                        if not bad:
                            break
                        m = bad[0]
                        dx = ((m.get_left()[0] - LAB_PADX) - lab.get_right()[0] if m.get_x() > lab.get_x()
                              else (m.get_right()[0] + LAB_PADX) - lab.get_left()[0])
                        trial = lab.copy().shift(RIGHT * dx)
                        if abs(dx) <= LAB_SLIDE and not any(hit(trial, o, LAB_PADX, LAB_GAP) for o in obst
                                                            if o is not m and o is not own[0] and o is not own[1]):
                            lab.shift(RIGHT * dx)
                        else:
                            lab.shift(UP * (m.get_top()[1] + LAB_GAP - lab.get_bottom()[1]))
                    clear_grid(lab)
                lv, lg = it["lv"], it["lg"]
                if hit(lv, lg, 0.1, LAB_GAP):              # the two labels of one group: stack the higher one
                    hi_, lo_ = (lv, lg) if lv.get_y() >= lg.get_y() else (lg, lv)
                    hi_.shift(UP * (lo_.get_top()[1] + LAB_GAP - hi_.get_bottom()[1]))
                    clear_grid(hi_)
                # N2: a label lifted clear of its bar gets a thin leader line down to the bar (or its error bar)
                for k in ("v", "g"):
                    lab = it["l" + k]
                    tops = [m.get_top() for m in (it[k], it.get("e" + k)) if m is not None]
                    top = max(tops, key=lambda p_: p_[1])
                    if lab.get_bottom()[1] - top[1] > LAB_GAP + LEADER_MIN:
                        x_ = min(max(top[0], lab.get_left()[0] + 0.05), lab.get_right()[0] - 0.05)
                        it["k" + k] = Line([top[0], top[1] + 0.03, 0], [x_, lab.get_bottom()[1] - 0.09, 0]
                                           ).set_stroke(DIM, 1.5)

    def chart_mobs(self, ch, st):
        """All mobjects of one panel's bars (for fades / boxes)."""
        out = VGroup()
        for cl in CLASSES:
            it = ch["bars"].get((st, cl), {})
            for k in ("v", "g", "ev", "eg", "lv", "lg", "kv", "kg", "visit", "pending"):
                if it.get(k) is not None:
                    out.add(it[k])
        return out

    def build_side(self, D):
        """Single layout only: empty space's share of gradient at steps 100 / 1,000 / 5,000 (right of the chart)."""
        E = D["e2"]
        X0 = 1.45
        head = VGroup(tx("empty space", FS_LABEL, GREY_B), tx("· share of gradient", FS_LABEL, TXT)).arrange(RIGHT, buff=0.15)
        left_at(head, X0, 1.0)
        rows = {}
        rule = self.chart["rules"][("empty", "grad_frac")] if E else None
        for k, st in enumerate(E2_STEPS):
            y = 0.35 - k * 0.58
            lab = tx(f"step {st:,}", FS_LABEL, TXT)
            left_at(lab, X0 + 0.2, y)
            v = E["m"](st, "empty", "grad_frac") if E else None
            if v is not None:
                val = tx(fmt_pct(v, rule), FS_LABEL, WHITE)
            else:
                val = pending_box(1.4, 0.4, "PENDING")
                if E is not None:
                    print(f"MISSING-DATA E/grad_share.csv (empty, step {st})")
            left_at(val, X0 + 2.3, y)
            rows[st] = VGroup(lab, val)
        return head, rows

    # ------------------------------------------------------------ bar animations of one panel
    def grow(self, st, key):
        ch = self.chart
        return [GrowFromEdge(ch["bars"][(st, cl)][key], DOWN) for cl in CLASSES
                if ch["bars"].get((st, cl), {}).get(key) is not None]

    def deco(self, st):
        out = []
        for cl in CLASSES:
            it = self.chart["bars"].get((st, cl), {})
            out += [FadeIn(it[k]) for k in ("ev", "eg", "lv", "lg", "kv", "kg", "visit", "pending") if it.get(k) is not None]
        return out

    def empty_marks(self, st):
        it = self.chart["bars"].get((st, "empty"), {})
        return VGroup(*[Underline(it[k], color=WHITE, buff=0.05, stroke_width=3) for k in ("lv", "lg")
                        if it.get(k) is not None])

    # ------------------------------------------------------------ s7_04  E2 chart (step 100 panel, then step 5,000)
    def s4_e2(self, D):
        """Promoted layout: the step-100 bars start growing within the first second (the sentence opens with
        "At step 100"), then the step-5,000 panel.  Step-5,000-only layout (judgement undecided / not promoted):
        side rows for steps 100 / 1,000 first, then the step-5,000 bars."""
        self.cue("s7_04")
        t0 = self.now()
        promote = D["promote"]
        self.chart = self.build_chart(D)
        ch = self.chart
        self.side = None
        skel_in = [FadeOut(self.s3_all), FadeIn(ch["skeleton"]), FadeIn(ch["legend"])]
        if ch["pending"] is not None:
            w = self.fit("s7_04", 0.6, 1.0, 1.0, 1.0)
            self.play(*skel_in, run_time=w[0])
            anims = [FadeIn(ch["pending"])]
            if not promote:
                head, rows = self.build_side(D)
                self.side = (head, rows)
                anims += [FadeIn(head), *[FadeIn(r) for r in rows.values()]]
            self.play(*anims, run_time=w[1])
            mark = SurroundingRectangle(ch["pending"], color=WHITE, buff=0.05, stroke_width=2.5)
            self.play(Create(mark), run_time=w[2])
            self.wait(w[3])
        elif promote:
            w = self.fit("s7_04", 0.6, 0.8, 1.1, 2.4, 1.1, 0.8, 0.9, 1.2)
            self.play(*skel_in, run_time=w[0])
            t_bars = self.now()
            self.play(*self.grow(E2_EARLY, "v"), *self.grow(E2_EARLY, "g"), run_time=w[1])
            m1 = self.empty_marks(E2_EARLY)
            self.play(*self.deco(E2_EARLY), *[Create(m) for m in m1], run_time=w[2])
            self.wait(w[3])
            self.play(*self.grow(E2_MAIN, "v"), *self.grow(E2_MAIN, "g"), FadeOut(m1), run_time=w[4])
            mark = self.empty_marks(E2_MAIN)
            self.play(*self.deco(E2_MAIN), run_time=w[5])
            self.play(*[Create(m) for m in mark], run_time=w[6])
            self.wait(w[7])
            print(f"[seg7] s7_04 step-100 bars start growing {t_bars - t0:.2f} s into the sentence")
        else:
            head, rows = self.build_side(D)
            self.side = (head, rows)
            w = self.fit("s7_04", 0.6, 1.0, 1.3, 1.3, 1.0, 1.0)
            self.play(*skel_in, FadeIn(head), FadeIn(rows[E2_STEPS[0]]), FadeIn(rows[E2_STEPS[1]]), run_time=w[0])
            self.play(*self.grow(E2_MAIN, "v"), run_time=w[1])
            self.play(*self.grow(E2_MAIN, "g"), run_time=w[2])
            self.play(*self.deco(E2_MAIN), FadeIn(rows[E2_MAIN]), run_time=w[3])
            mark = self.empty_marks(E2_MAIN)
            self.play(*[Create(m) for m in mark], run_time=w[4])
            self.wait(w[5])
        self.s5_mark = mark
        named = [("tag", self.e_tag), ("legend", ch["legend"]), ("titles", ch["titles"]), ("glabels", ch["glabels"])]
        if self.side:
            named.append(("side", VGroup(self.side[0], *self.side[1].values())))
        if ch["pending"] is not None:
            named.append(("pending", ch["pending"]))
        labs = []
        for (st, cl), it in ch["bars"].items():
            for k in ("lv", "lg", "visit"):
                if it.get(k) is not None:
                    named.append((f"{k}_{st}_{cl}", it[k]))
                    if k != "visit":
                        labs.append((f"{k}_{st}_{cl}", it[k]))
        overlaps("s7_04", named)
        # value labels vs the titles and each other, with clearance for the underlines (L3)
        overlaps("s7_04 label clearance", labs + [("titles", ch["titles"])], pad=0.1)
        self.check_safe("s7_04")

    # ------------------------------------------------------------ s7_05  numbers only (no verdict on screen)
    def s5_numbers(self, D):
        self.cue("s7_05")
        ch, E = self.chart, D["e2"]
        # box around the empty group(s)
        boxes = VGroup()
        for st in ch["steps"]:
            x = ch["centers"][st][1]
            grp = VGroup()
            it = ch["bars"].get((st, "empty"), {})
            for k in ("v", "g", "ev", "eg", "lv", "lg"):
                if it.get(k) is not None:
                    grp.add(it[k])
            grp.add(ch["glabels"][len(boxes) * 3 + 1])
            if ch["pending"] is not None:
                grp = VGroup(ch["glabels"][len(boxes) * 3 + 1], Line([x - 0.75, ch["BASE_Y"] + 0.4, 0],
                                                                       [x + 0.75, ch["BASE_Y"] + 0.4, 0]))
            bx_ = SurroundingRectangle(grp, color=WHITE, buff=0.1, stroke_width=3)
            bx_.stretch_to_fit_height(bx_.height - 0.04, about_edge=UP)      # keep clear of the visits label
            boxes.add(bx_)
        # r_v, r_s (2 decimals; step 5,000 first, step 100 in brackets)
        lines = VGroup()
        num_refs = []           # (Text, string) of each data line, for the emphasis below
        for lab, key in (("share of corners", "rv"), ("share of visits", "rs")):
            if E is not None and E[key][E2_MAIN] is not None:
                early = E[key][E2_EARLY]
                s = (f"share of gradient ÷ {lab} = {E[key][E2_MAIN]:.2f}"
                     + (f"   (step 100: {early:.2f})" if early is not None else ""))
                t = VGroup(tx("empty space:", FS_LABEL, GREY_B), tx(s, FS_LABEL, WHITE)).arrange(RIGHT, buff=0.15)
                num_refs.append((t[1], s, f"{E[key][E2_MAIN]:.2f}", f"step 100: {early:.2f}" if early is not None else None))
            else:
                t = VGroup(tx("empty space:", FS_LABEL, GREY_B), tx(f"share of gradient ÷ {lab} =", FS_LABEL, WHITE),
                           pending_box(1.5, 0.38, "PENDING")).arrange(RIGHT, buff=0.15)
            lines.add(t)
        lines.arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        if lines.width > 10.1:
            k = 10.1 / lines.width
            print(f"[seg7] r lines scaled by {k:.3f} (font {FS_LABEL * k:.1f})")
            lines.scale(k)
        # L2: centred in the gap between the step titles and the legend's second line
        y_lo, y_hi = ch["titles"].get_top()[1], ch["legend"][1].get_bottom()[1]
        if lines.height > y_hi - y_lo - 0.3:            # e.g. taller pending boxes while E2 data is missing
            k = (y_hi - y_lo - 0.3) / lines.height
            print(f"[seg7] r lines scaled by {k:.3f} to fit between titles and legend")
            lines.scale(k)
        left_at(lines, SAFE_LEFT + 0.05, (y_lo + y_hi) / 2)
        print(f"[seg7] s7_05 r lines: gap to step titles {lines.get_bottom()[1] - y_lo:.2f}, "
              f"to legend {y_hi - lines.get_top()[1]:.2f}; box tops {max(b.get_top()[1] for b in boxes):.2f} vs "
              f"title bottom {ch['titles'].get_bottom()[1]:.2f}")
        if E is not None:
            print(f"[seg7] s7_05 on screen: empty r_v step5000 {E['rv'][E2_MAIN]:.4f} (step100 {E['rv'][E2_EARLY]}), "
                  f"r_s step5000 {E['rs'][E2_MAIN]:.4f} (step100 {E['rs'][E2_EARLY]})")
        inset = self.build_e3(D)
        named = [("tag", self.e_tag), ("legend", ch["legend"]), ("titles", ch["titles"]), ("rlines", lines)]
        if self.side and inset is None:
            named.append(("side", VGroup(self.side[0], *self.side[1].values())))
        if inset is not None:
            named.append(("inset", inset))
            for (st, cl), it in ch["bars"].items():
                for k in ("lv", "lg", "visit", "v", "g"):
                    if it.get(k) is not None:
                        named.append((f"{k}_{st}_{cl}", it[k]))
        overlaps("s7_05", named)
        overlaps("s7_05 clearance", [("rlines", lines), ("titles", ch["titles"]), ("legend", ch["legend"])], pad=0.12)
        overlaps("s7_05 boxes", [("boxes", boxes), ("titles", ch["titles"])], pad=0.04)

        w = self.fit("s7_05", 0.3, 0.8, 0.9, 0.9, 2.0, 1.5, 2.5)
        fade = [FadeOut(getattr(self, "s5_mark", VGroup()))]
        if self.side and inset is not None:      # the side rows make room for the E3 inset only
            fade.append(FadeOut(VGroup(self.side[0], *self.side[1].values())))
        self.play(*fade, run_time=w[0])
        self.play(*[Create(b) for b in boxes], run_time=w[1])
        self.play(FadeIn(lines[0]), run_time=w[2])
        self.play(FadeIn(lines[1]), run_time=w[3])
        if inset is not None:
            self.play(FadeIn(inset), run_time=w[4])
            self.wait(w[5] + w[6])
        elif num_refs:
            # no inset: white underlines walk the numbers (step 100, then step 5,000) instead of a still frame
            def uls(idx):
                out = VGroup()
                for t, s_, main, early in num_refs:
                    sub = early if idx == 0 else main
                    if sub is None:
                        continue
                    a, b = text_range(s_, sub, s_.index("=")) if idx else text_range(s_, sub)
                    out.add(Underline(VGroup(*t[a:b]), color=WHITE, buff=0.04, stroke_width=2.5))
                return out
            u_early, u_main = uls(0), uls(1)
            self.play(*[Create(u) for u in u_early], run_time=w[4])
            self.play(FadeOut(u_early), *[Create(u) for u in u_main], run_time=w[5])
            # gentle white pulses (boxes, then the two lines) instead of a ~4 s still frame at the end
            self.play(Indicate(boxes, scale_factor=1.0, color=GREY_B), run_time=w[6] * 0.4)
            self.play(Indicate(lines, scale_factor=1.0, color=GREY_B), run_time=w[6] * 0.4)
            self.wait(w[6] * 0.2)
        else:
            self.wait(w[4] + w[5] + w[6])
        self.check_safe("s7_05")

    def build_e3(self, D):
        """E3 box plot inset (right edge), only when judgement['E3_show'] is True."""
        if D["e3_state"] != "show":
            return None
        # narrow right column (the r lines end left of X0; overlaps() checks it)
        X0, X1, TOP, BOT = 4.1, SAFE_RIGHT - 0.05, 2.4, SAFE_BOTTOM + 0.08

        def col(lines, color):
            g = VGroup(*[tx(s, FS_SMALL, color) for s in lines]).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
            return g

        tag = inline_tag("Our experiment")
        left_at(tag, X0, TOP - tag.height / 2)
        sub = col(["T = 2^15", "finest level", f"step {E3_STEP:,}, seeds pooled"
                   if tx(f"step {E3_STEP:,}, seeds pooled", FS_SMALL).width < X1 - X0 else f"step {E3_STEP:,}"], DIM)
        left_at(sub, X0, tag.get_bottom()[1] - 0.1 - sub.height / 2)
        title = col(["surface share of", "gradient in a", "shared slot"], TXT)
        left_at(title, X0, sub.get_bottom()[1] - 0.15 - title.height / 2)
        foot = col(["box: Q1–Q3", "line: median", f"whiskers: p{E3_WHISKERS[0]}–p{E3_WHISKERS[1]}"], DIM)
        left_at(foot, X0, BOT + foot.height / 2)
        y0, y1 = foot.get_top()[1] + 0.3, title.get_bottom()[1] - 0.25
        ax_x = X0 + 0.55
        Y = lambda f: y0 + f * (y1 - y0)  # noqa: E731
        ax = VGroup(Line([ax_x, y0, 0], [ax_x, y1, 0], color=DIM, stroke_width=2))
        for f in (0, 0.5, 1):
            ax.add(Line([ax_x - 0.07, Y(f), 0], [ax_x, Y(f), 0], color=DIM, stroke_width=2))
            t = tx(f"{f:g}", FS_SMALL, DIM)
            ax.add(t.move_to([ax_x - 0.14 - t.width / 2, Y(f), 0]))
        half = DashedLine([ax_x, Y(E3_SIDE), 0], [X1, Y(E3_SIDE), 0], dash_length=0.08, stroke_width=2, color=WHITE)
        bx = ax_x + 0.65
        e3 = D["e3"]
        if e3 is None:
            body = pending_box(1.0, (y1 - y0) * 0.8, "PENDING").move_to([bx, (y0 + y1) / 2, 0])
        else:
            box = Rectangle(width=0.55, height=max(Y(e3["q3"]) - Y(e3["q1"]), 0.01)).set_stroke(ORANGE, 2.5)
            box.set_fill(ORANGE, 0.3).move_to([bx, (Y(e3["q1"]) + Y(e3["q3"])) / 2, 0])
            med = Line([bx - 0.275, Y(e3["q2"]), 0], [bx + 0.275, Y(e3["q2"]), 0], color=WHITE, stroke_width=3.5)
            wh = VGroup(Line([bx, Y(e3["lo"]), 0], [bx, Y(e3["q1"]), 0]), Line([bx, Y(e3["q3"]), 0], [bx, Y(e3["hi"]), 0]),
                        Line([bx - 0.14, Y(e3["lo"]), 0], [bx + 0.14, Y(e3["lo"]), 0]),
                        Line([bx - 0.14, Y(e3["hi"]), 0], [bx + 0.14, Y(e3["hi"]), 0])).set_stroke(ORANGE, 2.5)
            body = VGroup(wh, box, med)
        eq_l = VGroup(tx("equal", FS_SMALL, WHITE), tx("split", FS_SMALL, WHITE)).arrange(DOWN, buff=0.04,
                                                                                          aligned_edge=LEFT)
        eq_l.move_to([min(bx + 0.42 + eq_l.width / 2, X1 - eq_l.width / 2), Y(E3_SIDE) + 0.1 + eq_l.height / 2, 0])
        g = VGroup(tag, sub, title, ax, half, body, eq_l, foot)
        overlaps("s7_05 inset", [("tag", tag), ("sub", sub), ("title", title), ("foot", foot), ("eq_l", eq_l),
                                 ("box", body)])
        return g
