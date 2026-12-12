"""Segment 10 (closing): what the paper does not say -> our scoreboard -> our limits -> our reading -> next episode + source card
(s10_01 .. s10_08, then the SEG_TAIL hold of the source card).

    python render.py 10 [--draft]

  s10_01  "Not in the paper" list (4 lines) + "and no mention of Instant-NGP"                         [Paper, full text]
  s10_02  scoreboard: three empty rows (names only) + the disclaimer text bottom right (stays to s10_06) [Our experiment]
  s10_03  row 1  Contraction + disparity spacing : verdict, +5.84 dB, x 1.26                           [Our experiment]
  s10_04  row 2  Proposal network : verdict, +3.94 dB, per seed; paper Table 2 line (own Paper pill)   [Our experiment / Paper]
  s10_05  row 3  Distortion loss : verdict, 10 photos / 120 photos lines                               [Our experiment]
  s10_06  "our limits" card (4 lines, one per spoken item, each entering with its words)                [Illustration]
  s10_07  the three cards shrink back into the opening's three budget questions (seg1 constants)       [Our reading]
  s10_08  "Next: 3D Gaussian Splatting", then the source card until the end of the segment             [Illustration; card untagged]

Data read at run time (nothing typed in by hand; every number on screen is recomputed and cross-checked, "MISMATCH" if not equal):
  exp/A/final.csv, exp/B_amend/final.csv, exp/C_amend/final.csv, exp/*/meta.json, exp/hero/meta.json, exp/judgement.json, exp/SPEC.md (bar),
  facts.md (paper: Table 2 rows D / Complete, 64/64/32, 8x1024, Instant-NGP, not-in-paper items, arXiv ids), ../ep02/description.md (arXiv ids).
Times come from cue / at / at_word (shares of the sentence); no bare seconds.  Layout checks come from common.py.
"""
import csv
import json
import re
import sys

from common import *  # noqa: F401,F403
from common import _dwell_list  # noqa: F401  (underscore names are not exported by import *)

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- layout
ROW_L, ROW_R = -6.3, 6.3
TOP = 2.98                     # first row's top edge (kind_tag bottom is about 3.16)
ROW_GAP = 0.125
NAME_X = -6.05
VERD_X = -3.3
EVID_X = -0.1
CALL_FS = 28
DISC_Y = -2.80                 # disclaimer: bottom right, above the bottom 12 % (SAFE_BOTTOM = -3.04)
# copied from seg1.py (the opening's three cards and budget questions)
CARD_X = (-4.4, 0.0, 4.4)
CARD_W, CARD_H, CARD_Y = 3.9, 0.9, 1.6
CARD_NAMES = ["contraction", "proposal network", "distortion loss"]
QUESTIONS = [("Where does space go?", SPACE_C), ("Where do samples go?", SAMPLE_C), ("How is weight spread?", WEIGHT_C)]

DISCLAIMER = "ours: scaled-down, hash grid, synthetic scene, 3 seeds — not a replacement for the paper's results"
NOT_IN_PAPER = ["rendering speed", "variance across runs", "sensitivity of λ, a, b", "values of t_n, t_f, L"]
NIP_LINE = "and no mention of Instant-NGP"
# facts.md section 13 (items 10, 13, 15, 1/2) and section 9.3: the strings that back the list
NIP_FACTS = ["本論文完全沒有提到 Instant-NGP", "推論（rendering）時間", "隨機種子、重複實驗、變異數", "沒有敏感度分析",
             "L（positional encoding 頻率數）", "t_n、t_f（near／far）"]
SRC_ARXIV = {"mip360": "2111.12077", "nerf": "2003.08934", "ngp": "2201.05989"}


# ---------------------------------------------------------------- data helpers
def _rows(rel):
    p = need(rel)
    if p is None:
        return None
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _json(rel):
    p = need(rel)
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"MISSING-DATA {rel} (unreadable: {e})")
        return None


def _text(path, label):
    try:
        return path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"MISSING-DATA {label} ({e})")
        return None


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def xcheck(name, mine, ref, tol=1e-9):
    if ref is None or mine is None:
        print(f"[seg10] check {name}: no reference (mine={mine!r}, ref={ref!r})")
        return
    ok = abs(mine - ref) <= tol * max(1.0, abs(ref))
    print(f"[seg10] check {name}: {'ok' if ok else 'MISMATCH'} (csv {mine!r} vs judgement/meta {ref!r})")


def xeq(name, mine, ref):
    ok = mine == ref
    print(f"[seg10] check {name}: {'ok' if ok else 'MISMATCH'} (here {mine!r} vs judgement/meta/facts {ref!r})")


def sg(x, nd=2):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{nd}f}"


def pct_text(frac, bar):
    """Percent, integer (SPEC section 8 rule 2); one decimal when the rounded value would touch the bar."""
    p = abs(frac) * 100
    s = f"{round(p)}"
    if round(p) >= bar:
        s = f"{p:.1f}"
    return ("−" if frac < 0 else "+") + s + "%"


def load_data():
    P = "DATA PENDING"
    D = dict(P=P)
    J = _json("judgement.json") or {}
    D["J"] = J
    # ---------------- A  (row 1)
    fa = _rows("A/final.csv")
    ma = _json("A/meta.json")
    D["a_bg"] = D["a_ratio"] = None
    if fa and J.get("A"):
        seeds = sorted({int(r["seed"]) for r in fa})
        by = {(r["variant"], int(r["seed"])): r for r in fa}
        gains = [float(by["c", s]["psnr_bg"]) - max(float(by["a", s]["psnr_bg"]), float(by["b", s]["psnr_bg"])) for s in seeds]
        m = {v: mean(float(by[v, s]["fg_depth_rel_med"]) for s in seeds) for v in "abc"}
        D["a_bg"] = mean(gains)
        D["a_ratio"] = m["c"] / min(m["a"], m["b"])
        xcheck("A bg gain mean (c minus best box, psnr_bg) = judgement A.bg_gain_db_mean", D["a_bg"], J["A"]["bg_gain_db_mean"])
        xcheck("A fg depth ratio = judgement A.fg_depth_ratio", D["a_ratio"], J["A"]["fg_depth_ratio"])
        xeq("A.fg_depth_ok is False (the 1.26 is above the 1.25 bar)", J["A"].get("fg_depth_ok"), False)
        if ma:
            xeq("A/meta steps == judgement A.steps", ma.get("steps"), J["A"].get("steps"))
            xeq("A/meta resolution == judgement common.resolution", ma.get("resolution"), (J.get("common") or {}).get("resolution"))
        D["a_verdict"] = J["A"].get("verdict")
        print(f"[seg10] A: bg gain {D['a_bg']:.4f} dB -> {sg(D['a_bg'])} dB; fg depth ratio {D['a_ratio']:.4f} -> {D['a_ratio']:.2f}; "
              f"A.verdict={D['a_verdict']!r}")
    else:
        D["a_verdict"] = None
    # ---------------- B  (row 2)
    fb = _rows("B_amend/final.csv")
    mb = _json("B_amend/meta.json")
    D["b_gap"], D["b_seed"] = None, None
    if fb and J.get("B"):
        by = {(r["variant"], int(r["seed"])): float(r["psnr_all"]) for r in fb}
        seeds = sorted({s for (_, s) in by})
        gaps = [by["iii", s] - by["ii", s] for s in seeds]
        D["b_gap"], D["b_seed"] = mean(gaps), gaps
        xcheck("B gap (iii minus ii, psnr_all, mean) = judgement B.final_gap_db", D["b_gap"], J["B"]["final_gap_db"])
        for i, (g, r) in enumerate(zip(gaps, J["B"]["final_gap_db_per_seed"])):
            xcheck(f"B gap seed {i} = judgement B.final_gap_db_per_seed[{i}]", g, r)
        D["b_n"] = len(seeds)
        D["b_speed"] = J["B"].get("speed_verdict")
        D["b_reason"] = J["B"].get("speed_verdict_reason")
        D["b_quality"] = J["B"].get("quality")
        xeq("B.quality == iii_better (so the +3.94 is a lead over the baseline)", D["b_quality"], "iii_better")
        if mb:
            D["prop"], D["nerf"] = mb["n_samples"]["prop"], mb["n_samples"]["nerf"]
            xeq("B_amend/meta n_samples.prop == judgement B.n_samples.prop", D["prop"], J["B"]["n_samples"]["prop"])
            xeq("B_amend/meta n_samples.nerf == judgement B.n_samples.nerf", D["nerf"], J["B"]["n_samples"]["nerf"])
        print(f"[seg10] B: gap {D['b_gap']:.4f} -> {sg(D['b_gap'])} dB; per seed {[sg(g) for g in gaps]}; "
              f"speed_verdict={D['b_speed']!r} reason={D['b_reason']!r}")
    # original (pre-fix) run of variant (iii), 24-view final PSNR, mean of the seeds: the disclosure under the +3.94
    D["b_orig"] = None
    fb0 = _rows("B/final.csv")
    if fb0:
        v0 = [float(r["psnr_all"]) for r in fb0 if r["variant"] == "iii"]
        if v0 and len(v0) == D.get("b_n", len(v0)):
            D["b_orig"] = mean(v0)
            print(f"[seg10] B original run (iii, psnr_all, {len(v0)} seeds): {[round(x, 4) for x in v0]} -> mean {D['b_orig']:.4f} -> {D['b_orig']:.2f} dB")
        else:
            print(f"MISSING-DATA B/final.csv (variant iii rows: {len(v0)}, expected {D.get('b_n')})")
    # ---------------- C  (row 3)
    fc = _rows("C_amend/final.csv")
    mc = _json("C_amend/meta.json")
    D["c"] = None
    if fc and J.get("C"):
        g = {}
        for r in fc:
            g[(int(r["n_views"]), round(float(r["lam"]), 6), int(r["seed"]))] = (float(r["floater_front_mean"]), float(r["psnr_all"]))
        seeds = sorted({k[2] for k in g})
        C = {}
        for n in (10, 120):
            C[n] = dict(F0=mean(g[n, 0.0, s][0] for s in seeds), F1=mean(g[n, 0.01, s][0] for s in seeds),
                        rel1=[(g[n, 0.01, s][0] - g[n, 0.0, s][0]) / g[n, 0.0, s][0] for s in seeds],
                        psnr={lam: mean(g[n, lam, s][1] for s in seeds) for lam in (0.0, 0.01, 0.1)})
            C[n]["rel1_mean"] = mean(C[n]["rel1"])
        xcheck("C N10 F0 mean (lam 0, floater_front_mean) = judgement C.N10.F0_mean", C[10]["F0"], J["C"]["N10"]["F0_mean"])
        xcheck("C N10 F1 mean (lam 0.01) = judgement C.N10.F1_mean", C[10]["F1"], J["C"]["N10"]["F1_mean"])
        xcheck("C N120 rel1 mean = judgement C.N120.rel1_mean", C[120]["rel1_mean"], J["C"]["N120"]["rel1_mean"])
        for i, (a, b) in enumerate(zip(C[120]["rel1"], J["C"]["N120"]["rel1_per_seed"])):
            xcheck(f"C N120 rel1 seed {i} = judgement C.N120.rel1_per_seed[{i}]", a, b)
        xcheck("C N10 rel1 mean = judgement C.N10.rel1_mean", mean(C[10]["rel1"]), J["C"]["N10"]["rel1_mean"], tol=1e-6)
        if mc:
            xeq("C_amend/meta steps == judgement C.N10.steps", mc.get("steps"), J["C"]["N10"].get("steps"))
            xeq("C_amend/meta resolution == judgement common.resolution", mc.get("resolution"), (J.get("common") or {}).get("resolution"))
            D["res"], D["steps"] = mc.get("resolution"), mc.get("steps")
        D["c"] = C
        D["c_primary"] = J["C"].get("primary")
        D["c_secondary"] = J["C"].get("secondary")
        sp = _text(EXP_DIR / "SPEC.md", "SPEC.md")
        m = re.search(r"partly：平均 ≤ −(\d+)%", sp or "")
        D["bar"] = int(m.group(1)) if m else None
        if D["bar"] is None:
            print("MISSING-DATA SPEC.md (partly bar '≤ −N%')")
        print(f"[seg10] C: N10 F0={C[10]['F0']:.4f} F1={C[10]['F1']:.4f} psnr by lam {C[10]['psnr']}; N120 rel1 mean {C[120]['rel1_mean']:.4f}; "
              f"bar {D['bar']}%; primary={D['c_primary']!r} secondary={D['c_secondary']!r}")
    # ---------------- hero / settings (limits card)
    mh = _json("hero/meta.json")
    D["hero_steps"] = mh.get("steps") if mh else None
    fld = _text(EXP_DIR / "field.py", "field.py")
    D["hash"] = bool(fld and "HashGrid" in fld)
    xeq("exp/field.py is a hash-grid field (HashGrid in the code)", D["hash"], True)
    # ---------------- paper facts (facts.md)
    fx = _text(EP_DIR / "facts.md", "facts.md") or ""
    D["facts"] = fx
    m1, m2 = re.search(r"每階段 \*\*(\d+) samples\*\*", fx), re.search(r"\*\*(\d+) samples\*\*，產生 \(s, w\)", fx)
    D["paper_s"] = (int(m1.group(1)), int(m2.group(1))) if (m1 and m2) else None
    m3 = re.search(r"NeRF MLP：(\d+) 層、(\d+) hidden units", fx)
    D["paper_mlp"] = (int(m3.group(1)), int(m3.group(2))) if m3 else None
    mD = re.search(r"\| D \| No Proposal MLP \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", fx)
    mK = re.search(r"\| — \| Our Complete Model \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", fx)
    D["t2"] = (mD.group(1), mD.group(2), mK.group(1), mK.group(2)) if (mD and mK) else None
    for k in ("paper_s", "paper_mlp", "t2"):
        if D[k] is None:
            print(f"MISSING-DATA facts.md ({k} pattern not found)")
    print(f"[seg10] facts.md: paper samples {D['paper_s']} (proposal per stage, NeRF), NeRF MLP {D['paper_mlp']}, Table 2 (D psnr, D h, complete psnr, complete h) {D['t2']}")
    if D["paper_s"] and D.get("prop") is not None:
        ok = D["prop"] < D["paper_s"][0] and D["nerf"] < D["paper_s"][1]
        print(f"[seg10] check our samples {D['prop']}/{D['prop']}/{D['nerf']} are fewer than the paper's {D['paper_s'][0]}/{D['paper_s'][0]}/{D['paper_s'][1]}: "
              f"{'ok' if ok else 'MISMATCH'}")
    for s in NIP_FACTS:
        print(f"[seg10] check facts.md has {s!r}: {'ok' if s in fx else 'MISMATCH'}")
    d2 = _text(EP_DIR.parent / "ep02" / "description.md", "ep02/description.md") or ""
    for k, v in SRC_ARXIV.items():
        src = fx if k == "mip360" else d2
        print(f"[seg10] check arXiv:{v} ({k}) in {'facts.md' if k == 'mip360' else 'ep02/description.md'}: {'ok' if v in src else 'MISMATCH'}")
    print(f"[seg10] check facts.md has v3 date '2022-03-25': {'ok' if '2022-03-25' in fx else 'MISMATCH'}")
    return D


# ---------------------------------------------------------------- shape / text helpers
def tx(s, size, color=TXT, **kw):
    """en() with ligatures off so glyph index follows character index (used for underlines under words)."""
    return en(s, size, color, disable_ligatures=True, **kw)


def word_glyphs(t, s, word):
    k = s.index(word)
    if len(t) == len(s):
        a, b = k, k + len(word)
    elif len(t) == len(s.replace(" ", "")):
        a = len(s[:k].replace(" ", ""))
        b = a + len(word.replace(" ", ""))
    else:
        print(f"MISMATCH glyph count {len(t)} vs {len(s)} for {s!r}")
        return t
    return VGroup(*t[a:b])


def underline_of(mob, color=WHITE, sw=2.5, buff=0.07):
    return Line(mob.get_corner(DL) + DOWN * buff, mob.get_corner(DR) + DOWN * buff, color=color, stroke_width=sw)


def callout(cap_lines, big_lines, bigsize=CALL_FS):
    """Same call-out style for every verdict and every result number (good or bad): caption, bold white big text, white underline."""
    if isinstance(big_lines, str):
        big_lines = [big_lines]
    bigs = VGroup(*[en(b, bigsize, WHITE, weight=BOLD) for b in big_lines]).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
    parts = []
    if cap_lines:
        caps = VGroup(*[en(c, FS_SMALL, TXT) for c in cap_lines]).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        parts.append(caps)
    parts.append(bigs)
    body = VGroup(*parts).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
    ul = Underline(bigs, color=WHITE, buff=0.05, stroke_width=3)
    out = VGroup(body, ul)
    out.body, out.big, out.ul = body, bigs, ul
    return out


def put_bl(m, x, y_bottom):
    """Left edge at x, bottom edge at y_bottom."""
    m.move_to([x + m.width / 2, y_bottom + m.height / 2, 0])
    return m


def lines_block(strings, size=22, color=TXT, buff=0.14):
    return VGroup(*[en(s, size, color) for s in strings]).arrange(DOWN, buff=buff, aligned_edge=LEFT)


# ---------------------------------------------------------------- the scene
class Seg10(SegScene):
    SEG = 10

    # ---- bookkeeping
    def reg(self, *mobs, label=None, card=False, words=None):
        for m in mobs:
            dwell_on(self, m, label=label, card=card, words=words)

    def unreg(self, *mobs):
        for m in mobs:
            dwell_off(self, m, _warn=False)

    # ---- timing helpers (all derived from the timeline)
    def at(self, sid, t):
        tgt = self.rel(sid) + t
        late = self.now() - tgt
        if late > 0.2:
            print(f"[seg10] note: {sid}+{t:.2f}s reached {late:.2f}s late")
        self._wait_frames(int(round(tgt * self.fps)) - self.cur_frame())

    def word_t(self, sid, phrase):
        punct = ".,;:!?“”\"'()"
        words = [w.strip(punct).lower() for w in self.tl.by_id[sid]["en"].split()]
        target = [w.strip(punct).lower() for w in phrase.split()]
        for i in range(len(words)):
            if words[i:i + len(target)] == target:
                return self.dur(sid) * i / len(words)
        print(f"[seg10] note: phrase {phrase!r} not in {sid} text; using the sentence start")
        return 0.0

    def char_t(self, sid, phrase):
        """Time of a phrase by character share of the sentence (same estimate as the est. timings)."""
        txt = self.tl.by_id[sid]["en"]
        k = txt.lower().find(phrase.lower())
        if k < 0:
            print(f"[seg10] note: phrase {phrase!r} not in {sid} text; using the sentence start")
            return 0.0
        return self.dur(sid) * k / len(txt)

    def at_char(self, sid, phrase, lead=0.0, floor=0.0):
        self.at(sid, max(floor, self.char_t(sid, phrase) - lead))

    def at_word(self, sid, phrase, lead=0.0, floor=0.0):
        self.at(sid, max(floor, self.word_t(sid, phrase) - lead))

    # ---- construct
    def construct(self):
        D = load_data()
        J, P = D["J"], D["P"]
        C = D["c"]

        # ================================================================ texts that depend on data (verdicts gated by judgement)
        def verdict_lines(kind):
            if kind == "A":
                if D.get("a_verdict") == "helps":
                    return ["held up in", "our setup"]
            elif kind == "B":
                if D.get("b_speed") is None and D.get("b_reason") == "baseline_not_trained":
                    return ["speed-up", "not measurable"]
            elif kind == "C":
                if D.get("c_primary") == "no_effect" and D.get("c_secondary") == "no_effect":
                    return ["no effect", "past our bar"]
            print(f"MISMATCH verdict {kind}: judgement.json does not support the fixed phrase")
            return [P]

        bg_txt = sg(D["a_bg"]) + " dB" if D["a_bg"] is not None else P
        ratio_txt = f"× {D['a_ratio']:.2f}" if D["a_ratio"] is not None else P
        gap_txt = sg(D["b_gap"]) + " dB" if D["b_gap"] is not None else P
        seed_txt = " / ".join(sg(g) for g in D["b_seed"]) if D["b_seed"] else P
        n_seeds = D.get("b_n", 3)
        if C and D["bar"]:
            f0, f1 = C[10]["F0"], C[10]["F1"]
            ps = [round(C[10]["psnr"][lam]) for lam in (0.0, 0.01, 0.1)]
            sat = abs(f0 - 1) < 0.005 and abs(f1 - 1) < 0.005
            same13 = len(set(ps)) == 1
            if not (sat and same13):
                print(f"MISMATCH row 3: N=10 floater means {f0:.4f}/{f1:.4f} or PSNR means {ps} do not support '≈ 1.0 / ≈ 13 dB'")
            l3a = f"10 photos: floater mass ≈ {1.0:.1f} either way (saturated)" if sat else f"10 photos: floater mass {f0:.2f} / {f1:.2f}"
            l3b = f"PSNR ≈ {ps[0]} dB" if same13 else f"PSNR {ps} dB"
            l3c_cap = "120 photos: floater mass"
            l3c = f"{pct_text(C[120]['rel1_mean'], D['bar'])} (bar: −{D['bar']}%)"
        else:
            l3a = l3b = l3c = P
            l3c_cap = P
        if D["t2"]:
            tp_d, th_d, tp_c, th_c = D["t2"]
            paper_line = f"paper, Table 2 (bicycle): without it {th_d} h vs {th_c} h, {tp_d} vs {tp_c} dB"
        else:
            paper_line = P
        orig_txt = f"after our post hoc fix · original run: {D['b_orig']:.2f} dB" if D.get("b_orig") is not None else P
        # s10_06 limits card (four lines, one per spoken item; the last is the scaled-down setup, read from the data)
        line_tog = "contraction + spacing: changed together"
        line_fix = "fix chosen after a failed run (post hoc)"
        line_clip = (f"opening clip: {D['hero_steps']:,} steps, original annealing" if D["hero_steps"] else f"opening clip: {P}")
        line_set = (f"hash grid · 1 synthetic scene · {n_seeds} seeds" if D["hash"] else f"setup: {P}")

        # ================================================================ s10_01 mobjects
        tag1 = kind_tag("Paper", "full text")
        hdr1 = en("Not in the paper:", FS_LABEL, TXT, weight=BOLD)
        items1 = [en_markup("values of t<sub>n</sub>, t<sub>f</sub>, L", FS_BODY, TXT) if "t_n" in s else en(s, FS_BODY, TXT)
                  for s in NOT_IN_PAPER]
        grp1 = VGroup(hdr1, *items1).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        grp1.move_to([-0.5, 1.15, 0])
        nip = tx(NIP_LINE, FS_LABEL, WHITE, weight=BOLD)
        nip.move_to([grp1.get_left()[0] + nip.width / 2, grp1.get_bottom()[1] - 0.6 - nip.height / 2, 0])
        u_nip = underline_of(word_glyphs(nip, NIP_LINE, "Instant-NGP"))

        # ================================================================ scoreboard mobjects
        tag2 = kind_tag("Our experiment")
        name1 = VGroup(en("Contraction +", FS_LABEL, TXT), en("disparity spacing", FS_LABEL, TXT)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        name2 = VGroup(en("Proposal", FS_LABEL, TXT), en("network", FS_LABEL, TXT)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        name3 = en("Distortion loss", FS_LABEL, TXT)
        v1, v2, v3 = callout([], verdict_lines("A")), callout([], verdict_lines("B")), callout([], verdict_lines("C"))
        c1a = callout(["background PSNR"], [bg_txt])
        c1b = callout(["foreground depth error", "vs best box"], [ratio_txt])
        c2a = callout(["vs coarse+fine,", f"mean of {n_seeds} seeds"], [gap_txt])
        c2b = callout(["per seed"], [seed_txt])
        pill_p = pill("Paper", "p.7–8")
        paper_txt = en(paper_line, FS_SMALL, TXT)
        post = en(orig_txt, FS_SMALL, TXT)
        l3a_m, l3b_m = en(l3a, FS_SMALL, TXT), en(l3b, FS_SMALL, TXT)
        l3c_cap_m = en(l3c_cap, FS_SMALL, TXT)
        c3 = callout([], [l3c])                      # same call-out style as the numbers of rows 1 and 2
        PADR, SEPG = 0.15, 0.15
        ch1 = max(v1.height, c1a.height, c1b.height)
        ch2m = max(v2.height, c2a.height, c2b.height)
        ch2 = ch2m + 0.15 + post.height
        c3_h = max(c3.height, l3c_cap_m.height)
        ev3_h = l3a_m.height + 0.15 + l3b_m.height + 0.15 + c3_h
        ch3 = max(v3.height, ev3_h)
        strip_h = max(pill_p.height, paper_txt.height)
        h1 = PADR + ch1 + PADR
        h2 = PADR + ch2 + SEPG + strip_h + PADR      # no divider line: the Paper pill separates the paper strip
        h3 = PADR + ch3 + PADR
        print(f"[seg10] scoreboard heights {h1:.2f} / {h2:.2f} / {h3:.2f}; bottom edge y = {TOP - (h1 + h2 + h3 + 2 * ROW_GAP):.2f} (disclaimer top about {DISC_Y + 0.15:.2f})")
        tops, ys = [], TOP
        for h in (h1, h2, h3):
            tops.append(ys)
            ys -= h + ROW_GAP
        frames = []
        for t0, h in zip(tops, (h1, h2, h3)):
            fr = RoundedRectangle(corner_radius=0.12, width=ROW_R - ROW_L, height=h, stroke_color=DIM, stroke_width=2)
            fr.move_to([(ROW_L + ROW_R) / 2, t0 - h / 2, 0])
            frames.append(fr)
        # row 1
        b1 = tops[0] - PADR - ch1
        put_bl(v1, VERD_X, b1)
        put_bl(c1a, EVID_X, b1)
        put_bl(c1b, EVID_X + c1a.width + 0.4, b1)
        name1.move_to([NAME_X + name1.width / 2, b1 + ch1 / 2, 0])
        # row 2: main band, then the post-hoc note under +3.94, then the paper strip
        b2 = tops[1] - PADR - ch2
        m2 = b2 + post.height + 0.15
        put_bl(v2, VERD_X, m2)
        put_bl(c2a, EVID_X, m2)
        put_bl(c2b, EVID_X + c2a.width + 0.25, m2)
        put_bl(post, EVID_X, b2)
        name2.move_to([NAME_X + name2.width / 2, m2 + ch2m / 2, 0])
        strip_y = b2 - SEPG - strip_h / 2
        pill_p.move_to([NAME_X + pill_p.width / 2, strip_y, 0])
        paper_txt.move_to([pill_p.get_right()[0] + 0.2 + paper_txt.width / 2, strip_y, 0])
        # row 3: three stacked lines (10-photo floater line, PSNR line, the 120-photo call-out with its caption on its left)
        b3 = tops[2] - PADR - ch3
        put_bl(v3, VERD_X, b3 + (ch3 - v3.height) / 2)
        E3_X = -0.6
        yb = b3 + (ch3 - ev3_h) / 2
        put_bl(c3, E3_X + l3c_cap_m.width + 0.25, yb)
        l3c_cap_m.move_to([E3_X + l3c_cap_m.width / 2, c3.big.get_center()[1], 0])
        y2 = yb + c3_h + 0.15
        put_bl(l3b_m, E3_X, y2)
        put_bl(l3a_m, E3_X, y2 + l3b_m.height + 0.15)
        name3.move_to([NAME_X + name3.width / 2, b3 + ch3 / 2, 0])
        disc = tx(DISCLAIMER, FS_SMALL, TXT)
        disc.move_to([SAFE_RIGHT - disc.width / 2, DISC_Y, 0])
        u_hash = underline_of(word_glyphs(disc, DISCLAIMER, "hash grid"))
        u_synth = underline_of(word_glyphs(disc, DISCLAIMER, "synthetic scene"))
        u_seeds = underline_of(word_glyphs(disc, DISCLAIMER, "3 seeds"))

        # ================================================================ s10_06 mobjects
        tag6 = kind_tag("Illustration")
        card6 = RoundedRectangle(corner_radius=0.14, width=10.8, height=3.9, stroke_color=DIM, stroke_width=2).move_to([0, 0.6, 0])
        title6 = en("our limits", FS_BODY, WHITE, weight=BOLD)
        lines6 = [en(s, FS_LABEL, TXT) for s in (line_tog, line_fix, line_clip, line_set)]
        blk6 = VGroup(title6, *lines6).arrange(DOWN, buff=0.42, aligned_edge=LEFT)
        blk6.move_to(card6.get_center())
        for ln in lines6:
            ln.align_to(title6, LEFT)
        print(f"[seg10] limits card: line words {[len(s.split()) for s in (line_tog, line_fix, line_clip, line_set)]} total "
              f"{sum(len(s.split()) for s in (line_tog, line_fix, line_clip, line_set))}; title {len(title6.original_text.split()) if hasattr(title6, 'original_text') else 2}")

        # ================================================================ s10_07 mobjects (seg1's cards, arrows, questions)
        tag7 = kind_tag("Our reading")
        card_frames, card_titles, card_groups = [], [], []
        for x, name in zip(CARD_X, CARD_NAMES):
            fr = RoundedRectangle(corner_radius=0.12, width=CARD_W, height=CARD_H, stroke_color=DIM, stroke_width=2).move_to([x, CARD_Y, 0])
            tt = en(name, FS_LABEL, WHITE, weight=BOLD).move_to([x, CARD_Y, 0])
            card_frames.append(fr)
            card_titles.append(tt)
            card_groups.append(VGroup(fr, tt))
        arrows, q_lines = [], []
        card_bottom = CARD_Y - CARD_H / 2
        for x, (txt, col) in zip(CARD_X, QUESTIONS):
            arrows.append(Arrow([x, card_bottom - 0.18, 0], [x, card_bottom - 0.65, 0], buff=0, color=col, stroke_width=5,
                                tip_length=0.2, max_tip_length_to_length_ratio=0.6, max_stroke_width_to_length_ratio=20))
            q_lines.append(en(txt, FS_LABEL, WHITE).move_to([x, 0.2, 0]))

        # ================================================================ s10_08 mobjects
        tag8 = kind_tag("Illustration")
        next_t = en("Next: 3D Gaussian Splatting", FS_TITLE, WHITE, weight=BOLD).move_to([0, 0.35, 0])
        src_head = en("Sources", FS_TITLE, WHITE, weight=BOLD)
        srcA_l = en("This episode", FS_SMALL, DIM)
        srcA = en("Barron et al. · Mip-NeRF 360 · arXiv:2111.12077 v3 (2022-03-25)", FS_LABEL, WHITE)
        srcB_l = en("Earlier episodes", FS_SMALL, DIM)
        srcB = en("Mildenhall et al. · NeRF · arXiv:2003.08934", FS_LABEL, WHITE)
        srcC = en("Müller et al. · Instant-NGP · arXiv:2201.05989", FS_LABEL, WHITE)
        note1 = en("Paper figures and tables: all redrawn", FS_LABEL, TXT)
        note2 = en("No code, weights, data or images from the authors", FS_LABEL, TXT)
        blkA = VGroup(srcA_l, srcA).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        blkB = VGroup(srcB_l, srcB, srcC).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        card8 = VGroup(src_head, blkA, blkB, note1, note2).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        card8.move_to([0, 0.45, 0])
        n_words = sum(len(s.split()) for s in ("Sources This episode Barron et al. Mip-NeRF 360 arXiv:2111.12077 v3 (2022-03-25) Earlier episodes "
                                                "Mildenhall et al. NeRF arXiv:2003.08934 Müller et al. Instant-NGP arXiv:2201.05989 "
                                                "Paper figures and tables: all redrawn No code, weights, data or images from the authors").split("\n"))
        print(f"[seg10] source card: {n_words} words; box x {card8.get_left()[0]:.2f}..{card8.get_right()[0]:.2f} y {card8.get_bottom()[1]:.2f}..{card8.get_top()[1]:.2f}")

        def hl(i):
            return [frames[k].animate.set_stroke(WHITE if k == i else DIM, 3 if k == i else 2) for k in range(3)]

        # ============================================================ s10_01  not in the paper
        s = "s10_01"
        self.cue(s)
        self.play(FadeIn(tag1), FadeIn(hdr1), run_time=0.25)
        self.reg(hdr1)
        for k, it in enumerate(items1):
            self.at(s, 0.35 + 0.3 * k)
            self.play(FadeIn(it), run_time=0.25)
            self.reg(it)
        self.at(s, 1.55)
        self.play(FadeIn(nip), run_time=0.3)
        self.reg(nip)
        self.at_word(s, "Instant-NGP", floor=2.45)
        self.play(Create(u_nip), run_time=0.4)
        self.check_safe(s)
        chk("s10_01 list", [("hdr", hdr1)] + [(f"item{i}", m) for i, m in enumerate(items1)] + [("nip", nip), ("tag", tag1)])
        chk("s10_01 underline vs list", [("u nip", u_nip), ("last item", items1[-1]), ("tag", tag1)])
        chk("s10_01 underline own word", [("u nip", u_nip), ("nip", nip)], m=0.06, allow="an underline sits 0.07 below its own word by design")

        # ============================================================ s10_02  scoreboard (empty rows)
        s = "s10_02"
        self.cue(s)
        self.unreg(hdr1, *items1, nip)
        self.play(FadeOut(VGroup(hdr1, *items1, nip, u_nip)), FadeOut(tag1), run_time=0.35)
        self.play(FadeIn(tag2), FadeIn(frames[0]), FadeIn(name1), run_time=0.4)
        self.reg(name1)
        self.at(s, 0.95)
        self.play(FadeIn(frames[1]), FadeIn(name2), run_time=0.4)
        self.reg(name2)
        self.at(s, 1.3)
        self.play(FadeIn(frames[2]), FadeIn(name3), run_time=0.4)
        self.reg(name3)
        self.at(s, 1.75)
        self.play(FadeIn(disc), run_time=0.4)
        self.reg(disc, label="disclaimer (stays through the scoreboard)")
        self.at_word(s, "hash grid", lead=0.3, floor=2.4)
        self.play(Create(u_hash), run_time=0.35)
        self.at_word(s, "synthetic scene", lead=0.3, floor=3.3)
        self.play(Create(u_synth), run_time=0.35)
        self.at_word(s, "three seeds", lead=0.3, floor=4.2)
        self.play(Create(u_seeds), run_time=0.35)
        self.check_safe(s)
        chk("s10_02 frames", [("row1", frames[0]), ("row2", frames[1]), ("row3", frames[2]), ("tag", tag2), ("disclaimer", disc)])
        chk("s10_02 names", [("name1", name1), ("name2", name2), ("name3", name3), ("row1", frames[0]), ("row2", frames[1]), ("row3", frames[2])])
        chk("s10_02 disclaimer underlines", [("u hash", u_hash), ("u synth", u_synth), ("u seeds", u_seeds), ("row3", frames[2])])
        chk("s10_02 underline own word", [("u hash", u_hash), ("u synth", u_synth), ("u seeds", u_seeds), ("disc", disc)], m=0.06,
            allow="an underline sits 0.07 below its own words by design")

        # ============================================================ s10_03  row 1
        s = "s10_03"
        self.cue(s)
        self.play(*hl(0), run_time=0.3)
        self.at(s, 1.2)
        self.play(FadeIn(v1), run_time=0.4)
        self.reg(v1, label="VERDICT row1: " + " ".join(verdict_lines("A")))
        self.at_word(s, "background", lead=0.35, floor=2.6)
        self.play(FadeIn(c1a.body), FadeIn(c1b.body), run_time=0.4)
        self.reg(c1a, label=f"GOOD row1: {bg_txt} background PSNR")
        self.reg(c1b, label=f"BAD row1: {ratio_txt} foreground depth error")
        self.at_word(s, "5.84", lead=0.1, floor=3.5)
        self.play(Create(c1a.ul), run_time=0.35)
        self.at_word(s, "1.26", lead=0.1, floor=4.5)
        self.play(Create(c1b.ul), run_time=0.35)
        self.check_safe(s)
        chk("s10_03 row1", [("frame", frames[0]), ("name1", name1), ("v1", v1), ("c1a", c1a), ("c1b", c1b), ("tag", tag2)], m=MIN_GAP + 0.03)
        chk("s10_03 row1 callouts", [("v1", v1), ("c1a", c1a), ("c1b", c1b), ("name1", name1)])

        # ============================================================ s10_04  row 2
        s = "s10_04"
        self.cue(s)
        self.play(*hl(1), run_time=0.3)
        self.at(s, 0.7)
        self.play(FadeIn(v2), run_time=0.4)
        self.reg(v2, label="VERDICT row2: " + " ".join(verdict_lines("B")))
        self.at_word(s, "3.94", lead=0.55, floor=1.4)
        self.play(FadeIn(c2a.body), FadeIn(c2b.body), FadeIn(post), run_time=0.4)
        self.reg(c2a, label=f"GOOD row2: {gap_txt} vs coarse+fine")
        self.reg(c2b, label=f"BAD row2: per seed {seed_txt}")
        self.reg(post, label="POST-HOC note row2: " + orig_txt)
        self.at_word(s, "3.94", lead=0.0, floor=2.2)
        self.play(Create(c2a.ul), run_time=0.35)
        self.at_word(s, "varied", lead=0.1, floor=3.5)
        self.play(Create(c2b.ul), run_time=0.35)
        self.at(s, 6.0)
        self.play(FadeIn(pill_p), FadeIn(paper_txt), run_time=0.4)
        self.reg(paper_txt, label="paper line (Table 2)")
        self.check_safe(s)
        chk("s10_04 row2", [("frame", frames[1]), ("name2", name2), ("v2", v2), ("c2a", c2a), ("c2b", c2b), ("post", post),
                            ("pill", pill_p), ("paper", paper_txt)], m=MIN_GAP + 0.03)
        chk("s10_04 row2 callouts", [("v2", v2), ("c2a", c2a), ("c2b", c2b), ("post", post), ("name2", name2)])
        chk("s10_04 frames", [("row1", frames[0]), ("row2", frames[1]), ("row3", frames[2])])
        chk("s10_04 post vs strip", [("pill", pill_p), ("paper", paper_txt), ("c2a", c2a), ("c2b", c2b), ("post", post)])
        chk("s10_04 paper line vs frame edge", [("pill", pill_p), ("frame", frames[1])], m=MIN_GAP + 0.03)
        # paper line must not be larger than our small text: same FS_SMALL as the captions
        print(f"[layout] paper line font {FS_SMALL} <= our small text font {FS_SMALL} (captions); callout numbers {CALL_FS}")

        # ============================================================ s10_05  row 3
        s = "s10_05"
        self.cue(s)
        self.play(*hl(2), run_time=0.3)
        self.at(s, 0.5)
        self.play(FadeIn(v3), run_time=0.4)
        self.reg(v3, label="VERDICT row3: " + " ".join(verdict_lines("C")))
        self.at_word(s, "with 10", lead=0.4, floor=1.6)
        self.play(FadeIn(l3a_m), run_time=0.4)
        self.reg(l3a_m, label="BAD row3: " + l3a)
        self.at_word(s, "our measure", lead=0.3, floor=3.0)
        self.play(FadeIn(l3b_m), run_time=0.4)
        self.reg(l3b_m, label="BAD row3: " + l3b)
        # the -9% call-out comes early (before "with 120" is spoken) so it stays >= 4 s even though the scoreboard clears 0.4 s into s10_06
        self.at_word(s, "with 120", lead=0.9, floor=4.5)
        self.play(FadeIn(l3c_cap_m), FadeIn(c3.body), run_time=0.4)
        self.reg(l3c_cap_m, label="GOOD row3: " + l3c_cap)
        self.reg(c3, label=f"GOOD row3: {l3c} (120 photos)")
        self.at_word(s, "about", lead=0.0, floor=5.5)
        self.play(Create(c3.ul), run_time=0.35)
        self.check_safe(s)
        chk("s10_05 row3", [("frame", frames[2]), ("name3", name3), ("v3", v3), ("l3a", l3a_m), ("l3b", l3b_m), ("l3c cap", l3c_cap_m),
                            ("c3", c3), ("disclaimer", disc)], m=MIN_GAP + 0.03)
        chk("s10_05 row3 inner", [("v3", v3), ("l3a", l3a_m), ("l3b", l3b_m), ("l3c cap", l3c_cap_m), ("c3", c3), ("name3", name3)])

        # ============================================================ s10_06  our limits
        s = "s10_06"
        self.cue(s)
        self.at(s, 0.4)                       # the scoreboard stays 0.4 s into s10_06 so the -9% call-out is fully shown >= 4 s
        sb_texts = [name1, name2, name3, disc, v1, c1a, c1b, v2, c2a, c2b, post, paper_txt, v3, l3a_m, l3b_m, l3c_cap_m, c3]
        self.unreg(*sb_texts)
        self.play(FadeOut(VGroup(*frames, *sb_texts, pill_p, u_hash, u_synth, u_seeds)), FadeOut(tag2), run_time=0.35)
        self.at(s, 0.8)
        self.play(FadeIn(tag6), FadeIn(card6), FadeIn(title6), run_time=0.35)
        self.reg(title6, card=True)
        self.at_char(s, "contraction", floor=1.2)
        self.play(FadeIn(lines6[0]), run_time=0.35)
        self.reg(lines6[0])
        self.at_char(s, "our fix")
        self.play(FadeIn(lines6[1]), run_time=0.35)
        self.reg(lines6[1])
        self.at_char(s, "opening clip", lead=0.9)
        t_clip = self.now() - self.rel(s)
        self.play(FadeIn(lines6[2]), run_time=0.35)
        self.reg(lines6[2], label="opening clip line (disclosure)")
        self.at(s, t_clip + 0.5)
        self.play(FadeIn(lines6[3]), run_time=0.35)
        self.reg(lines6[3], label="setup line (last, after the three spoken items)")
        self.check_safe(s)
        chk("s10_06 card", [("card", card6), ("title", title6)] + [(f"line{i}", m) for i, m in enumerate(lines6)] + [("tag", tag6)], m=MIN_GAP + 0.03)
        chk("s10_06 lines", [("title", title6)] + [(f"line{i}", m) for i, m in enumerate(lines6)])

        # ============================================================ s10_07  our reading: the three budget questions
        s = "s10_07"
        self.cue(s)
        self.unreg(title6, *lines6)
        self.play(FadeOut(VGroup(card6, title6, *lines6)), FadeOut(tag6), run_time=0.35)
        # real timings: the third question must stay >= 2.8 s before s10_08 clears the screen, so cards and questions come ~0.8 s earlier
        self.at(s, 0.4)
        self.play(FadeIn(tag7), FadeIn(card_groups[0]), run_time=0.3)
        self.reg(card_titles[0])
        for k in (1, 2):
            self.at(s, 0.4 + 0.35 * k)
            self.play(FadeIn(card_groups[k]), run_time=0.3)
            self.reg(card_titles[k])
        for k in range(3):
            self.at(s, 1.5 + 0.35 * k)
            self.play(GrowArrow(arrows[k]), FadeIn(q_lines[k]), run_time=0.3)
            self.reg(q_lines[k])
        self.check_safe(s)
        for i in range(3):
            chk(f"s10_07 col{i}", [("card", card_frames[i]), ("arrow", arrows[i]), ("line", q_lines[i])])
        chk("s10_07 cards", [("card0", card_frames[0]), ("card1", card_frames[1]), ("card2", card_frames[2]), ("tag", tag7)])
        chk("s10_07 lines", [(f"line{i}", q_lines[i]) for i in range(3)])
        chk("s10_07 titles in cards", [(f"title{i}", card_titles[i]) for i in range(3)] + [(f"card{i}", card_frames[i]) for i in range(3)])

        # ============================================================ s10_08  next + sources
        s = "s10_08"
        self.cue(s)
        self.unreg(*card_titles, *q_lines)
        self.play(FadeOut(VGroup(*card_groups, *arrows, *q_lines)), FadeOut(tag7), run_time=0.3)
        self.play(FadeIn(next_t), FadeIn(tag8), run_time=0.3)
        self.reg(next_t, card=True)
        self.check_safe(s + " next")
        chk("s10_08 next", [("next", next_t), ("tag", tag8)])
        self.at(s, 4.95)              # "Next" card >= 4.3 s (real timings)
        self.unreg(next_t)
        self.play(FadeOut(next_t), FadeOut(tag8), run_time=0.3)
        self.at(s, 5.3)
        self.play(FadeIn(src_head), FadeIn(blkA), run_time=0.4)
        self.reg(src_head, blkA, card=True)
        self.at(s, 7.0)
        self.play(FadeIn(blkB[0]), FadeIn(blkB[1]), run_time=0.4)
        self.reg(blkB[0], blkB[1], card=True)
        self.at(s, 9.0)
        self.play(FadeIn(blkB[2]), run_time=0.4)
        self.reg(blkB[2], card=True)
        self.at(s, 11.0)
        self.play(FadeIn(note1), run_time=0.4)
        self.reg(note1, card=True)
        self.at(s, 12.4)              # the last card line must stay >= 4.3 s before the video ends (real timings)
        self.play(FadeIn(note2), run_time=0.4)
        self.reg(note2, card=True)
        self.check_safe(s + " sources")
        chk("s10_08 sources", [("head", src_head), ("A label", srcA_l), ("A", srcA), ("B label", srcB_l), ("B", srcB), ("C", srcC),
                               ("note1", note1), ("note2", note2)])

        self.finish()
        dwell_report(self)
        # good / bad parity table
        end_t = self.renderer.time
        print("[seg10] parity (verdict / good / bad items): seconds fully shown")
        for e in _dwell_list(self):
            if e["label"].startswith(("VERDICT", "GOOD", "BAD", "POST-HOC")):
                t1 = e["off"] if e["off"] is not None else end_t
                print(f"[seg10]   {e['label']}: {t1 - e['on']:.2f} s (words={e['words']})")
