"""Segment 9: the paper's own results (Table 1), cost, the 57% anatomy, the LPIPS loss to SVS (s09_01 .. s09_08).

    python render.py 9 [--draft]

Everything on screen is a paper number or a value computed here from paper numbers; no experiment data.
Paper numbers are READ from ../facts.md at render time (Table 1 = section 8.2, Table 5 = section 8.6, the
"per scene" list = section 8.3) and cross-checked against script.json / facts.md text (MISMATCH on any difference).
Nothing is typed in except display names and layout.

Method colours (neutral, not budget colours, not tag colours): MIP_C (mip-NeRF baseline), OURS_C (Our Model).
"""
import json
import re
import sys

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

FACTS = EP_DIR / "facts.md"
SCRIPT = EP_DIR / "script.json"

MIP_C = "#8c8c8c"      # mip-NeRF bar / baseline (neutral grey)
OURS_C = "#c4c4c4"     # Our Model bar (neutral light grey; white stays reserved for emphasis)
DOT_C = "#b4b4b4"      # per-scene dots

SRC_T1 = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · Table 1, p.7"
SRC_57 = "Barron et al., Mip-NeRF 360 · numbers from pp.1, 7, 17 (Tables 1, 5)"
SRC_LP = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · pp.7, 17 (Tables 1, 5)"

# display name -> regex of the facts.md row name (Table 1, section 8.2)
ROWS = [
    ("NeRF (this paper's setup)", r"NeRF \[13,33\]"),
    ("mip-NeRF", r"mip-NeRF \[3\]"),
    ("NeRF++", r"NeRF\+\+ \[51\]"),
    ("Stable View Synthesis", r"Stable View Synthesis \[41\]"),
    ("mip-NeRF w/bigger MLP", r"mip-NeRF \[3\] w/bigger MLP"),
    ("NeRF++ w/bigger MLPs", r"NeRF\+\+ \[51\] w/bigger MLPs"),
    ("Our Model", r"Our Model"),
]


# ------------------------------------------------------------------ facts.md parsing
def facts_lines():
    return FACTS.read_text(encoding="utf-8").splitlines()


def md_cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_table1(L):
    i = next(k for k, s in enumerate(L) if s.startswith("### 8.2"))
    rows = []
    for s in L[i + 1:]:
        if s.startswith("- Caption"):
            break
        if s.startswith("|") and not s.startswith("| Method") and not s.startswith("|---"):
            rows.append(md_cells(s))
    return rows


def parse_table5(L):
    i = next(k for k, s in enumerate(L) if s.startswith("### 8.6"))
    metric, scenes, data = None, None, {}
    for s in L[i + 1:]:
        if s.startswith("- Caption"):
            break
        m = re.match(r"\*\*(PSNR|SSIM|LPIPS)\*\*", s)
        if m:
            metric = m.group(1)
            continue
        if s.startswith("| 方法"):
            sc = md_cells(s)[1:]
            scenes = sc
            continue
        if s.startswith("|") and not s.startswith("|---") and metric:
            c = md_cells(s)
            data[(metric, c[0])] = [float(x) for x in c[1:]]
    return scenes, data


def find_row(rows, pat):
    hit = [r for r in rows if re.fullmatch(pat, r[0])]
    if len(hit) != 1:
        print(f"MISSING-DATA facts.md Table 1 row {pat}: {len(hit)} hits")
        raise RuntimeError("Table 1 row")
    return hit[0]


# ------------------------------------------------------------------ scene
class Seg9(SegScene):
    SEG = 9

    def reg(self, *mobs, words=None, card=False):
        for m in mobs:
            dwell_on(self, m, words=words, card=card)

    def unreg(self, *mobs):
        for m in mobs:
            dwell_off(self, m)

    def goto(self, t):
        """Wait until t seconds after the segment start (never backwards)."""
        n = int(round(t * self.fps)) - self.cur_frame()
        late = self.now() - t
        if late > OVERRUN_TOL:
            self._log_overrun(f"t={t:.2f}", late)
            print(f"[seg9] LATE t={t:.2f}: {late:.2f} s")
        self._wait_frames(n)

    def go(self, sid, t):
        self.goto(self.rel(sid) + t)

    def construct(self):
        L = facts_lines()
        ftext = "\n".join(L)
        script = json.loads(SCRIPT.read_text(encoding="utf-8"))
        sc = {s["id"]: s for s in script}

        # ============================================================ data
        t1 = parse_table1(L)
        print(f"[seg9] Table 1 rows parsed from facts.md section 8.2: {len(t1)}")
        shown = []
        for disp, pat in ROWS:
            r = find_row(t1, pat)
            shown.append({"name": disp, "psnr": r[1], "lpips": r[3], "time": r[4], "params": r[5]})
        by = {d["name"]: d for d in shown}
        for d in shown:
            print(f"[seg9] row {d['name']!r}: PSNR {d['psnr']}, LPIPS {d['lpips']}, Time {d['time']}, Params {d['params']}")
        mip, ours, svs = by["mip-NeRF"], by["Our Model"], by["Stable View Synthesis"]
        # existence checks against the facts.md text (each shown number must be in its own row's line)
        for d, (_, pat) in zip(shown, ROWS):
            line = next(s for s in L if s.startswith("| ") and re.match(r"\| " + pat + r" \|", s))
            for k in ("psnr", "lpips", "time"):
                if d[k] not in md_cells(line):
                    print(f"MISMATCH Table 1 {d['name']} {k} {d[k]} not in facts row")
        if f"{len(t1)}" != "11":
            print(f"MISMATCH Table 1 has {len(t1)} rows in facts.md, expected 11")
        if "TPU v2 with 32 cores" not in ftext:
            print("MISMATCH facts.md has no 'TPU v2 with 32 cores'")
        if "9 scenes (5 outdoors and 4 indoors)" not in ftext:
            print("MISMATCH facts.md has no '9 scenes (5 outdoors and 4 indoors)'")
        if "This may be due to SVS being supervised to directly minimize an LPIPS-like perceptual loss" not in ftext:
            print("MISMATCH facts.md quote about SVS / LPIPS-like loss not found")
        if "a 57% reduction in mean squared error relative to mip-NeRF with a 2.17× increase in train time" not in ftext:
            print("MISMATCH facts.md 57% sentence not found")

        # computed values -------------------------------------------------------------------------------------
        p_o, p_m = float(ours["psnr"]), float(mip["psnr"])
        gap_db = round(p_o - p_m, 2)
        ratio = 10 ** (-gap_db / 10)
        red = 100.0 * (1.0 - ratio)
        h_m, h_o = float(mip["time"]), float(ours["time"])
        x_time = h_o / h_m
        print(f"[seg9] computed: {p_o} - {p_m} = {gap_db:.2f} dB; ratio 10^(-{gap_db / 10:.3f}) = {ratio:.4f}; reduction {red:.2f}% -> {round(red)}%; "
              f"time {h_o} / {h_m} = {x_time:.4f}")
        s5 = " ".join(sc["s09_05"]["src"])
        s3 = " ".join(sc["s09_03"]["src"])
        for want in ("3.65", f"{ratio:.4f}", f"{red:.2f}%"):
            if want not in s5.replace("−", "-") and want not in s5:
                print(f"MISMATCH script.json s09_05 src lacks computed value {want}")
            if want not in ftext:
                print(f"MISMATCH facts.md lacks computed value {want}")
        if f"{x_time:.4f}" not in s3 or f"{x_time:.4f}" not in ftext:
            print(f"MISMATCH time ratio {x_time:.4f} not in script.json s09_03 src / facts.md")
        if f"{x_time:.2f}×" not in ftext:
            print(f"MISMATCH facts.md lacks {x_time:.2f}x")

        scenes, T5 = parse_table5(L)
        pm, po = T5[("PSNR", "mip-NeRF [3]")], T5[("PSNR", "Our Model")]
        if len(scenes) != 9 or len(pm) != 9 or len(po) != 9:
            print(f"MISMATCH Table 5 parse: {len(scenes)} scenes")
        per = [100.0 * (1.0 - 10 ** (-(a - b) / 10)) for a, b in zip(po, pm)]
        print("[seg9] per-scene MSE cut (computed from Table 5 PSNR): " + ", ".join(f"{s} {v:.2f}%" for s, v in zip(scenes, per)))
        fl = next(s for s in L if "逐場景（【自算】" in s)
        fv = {m.group(1): m.group(2) for m in re.finditer(r"([a-z]+) (\d+\.\d+)%", fl)}
        for s_, v in zip(scenes, per):
            if fv.get(s_) != f"{v:.2f}":
                print(f"MISMATCH per-scene {s_}: computed {v:.2f} vs facts {fv.get(s_)}")
        sum_m = sum(10 ** (-a / 10) for a in pm)
        sum_o = sum(10 ** (-a / 10) for a in po)
        r2 = sum_o / sum_m
        red2 = 100.0 * (1.0 - r2)
        print(f"[seg9] per-scene MSE summed: ratio {r2:.4f} -> {red2:.2f}%")
        if f"{r2:.4f}" not in ftext or f"{red2:.2f}%" not in ftext:
            print(f"MISMATCH summed-MSE ratio {r2:.4f} / {red2:.2f}% not in facts.md")
        i_min, i_max = int(np.argmin(per)), int(np.argmax(per))
        print(f"[seg9] min {scenes[i_min]} {per[i_min]:.2f}%, max {scenes[i_max]} {per[i_max]:.2f}%")
        if (scenes[i_min], scenes[i_max]) != ("treehill", "bonsai"):
            print("MISMATCH extremes are not treehill / bonsai")
        lp_s, lp_o = T5[("LPIPS", "Stable View Synthesis [41]")], T5[("LPIPS", "Our Model")]
        svs_lower = [s_ for s_, a, b in zip(scenes, lp_s, lp_o) if a < b]
        print(f"[seg9] SVS has lower LPIPS in {len(svs_lower)} of {len(scenes)} scenes; ours lower in {[s_ for s_, a, b in zip(scenes, lp_s, lp_o) if b < a]}")
        if len(svs_lower) != 8 or "只在 **stump** 較低" not in ftext:
            print("MISMATCH SVS-lower-in-8-scenes vs facts.md")

        # ============================================================ s09_01-02 : the table
        NX = -6.3
        COLR = {"psnr": -0.9, "lpips": 0.9, "time": 2.8}
        HY, RULEY = 2.7, 2.18
        ROW0, PITCH = 1.62, 0.5

        def hdr(txt, x_right, y):
            return put_right(en(txt, FS_LABEL, TXT), x_right, y)
        h_name = put_left(en("Method", FS_LABEL, TXT), NX, HY)
        h_psnr = hdr("PSNR ↑", COLR["psnr"], HY)
        h_lp = hdr("LPIPS ↓", COLR["lpips"], HY)
        h_t = hdr("Time (hrs)", COLR["time"], HY)
        rule = Line([NX, RULEY, 0], [COLR["time"] + 0.1, RULEY, 0], color=DIM, stroke_width=1.5)
        head = VGroup(h_name, h_psnr, h_lp, h_t, rule)

        def cell(txt, kind, y, bold=False, color=TXT):
            m = en(txt, FS_LABEL, WHITE if bold else color, weight=BOLD if bold else NORMAL)
            return put_left(m, NX, y) if kind == "name" else put_right(m, COLR[kind], y)

        rows, cells_all = [], VGroup()
        for i, d in enumerate(shown):
            y = ROW0 - PITCH * i
            disp = {"psnr": d["psnr"], "lpips": d["lpips"], "time": "–" if d["time"] == "-" else d["time"]}
            r = {"name": cell(d["name"], "name", y)}
            for k in ("psnr", "lpips", "time"):
                r[k] = cell(disp[k], k, y)
            r["y"] = y
            r["disp"] = {"name": d["name"], **disp}
            rows.append(r)
            cells_all.add(*[r[k] for k in ("name", "psnr", "lpips", "time")])

        def bold_row(r):
            return [Transform(r[k], cell(r["disp"][k], k, r["y"], bold=True)) for k in ("name", "psnr", "lpips", "time")]

        def dim_row(r):
            return [r[k].animate.set_color(DIM) for k in ("name", "psnr", "lpips", "time")]

        i_ours, i_mip = len(rows) - 1, 1
        t_title = put_left(en(f"9 scenes: 5 outdoor, 4 indoor · {len(rows)} of {len(t1)} rows shown", FS_LABEL, TXT), NX, 3.2)
        tagR = kind_tag("Redrawn from", "Table 1, p.7")
        src1 = source_tag(SRC_T1)

        call_p = VGroup(en("PSNR  ", FS_BODY, TXT), en(f"{mip['psnr']} → {ours['psnr']} dB", FS_BODY, WHITE, weight=BOLD)).arrange(RIGHT, buff=0.12)
        put_left(call_p, NX, -2.0)
        call_l = VGroup(en("LPIPS  ", FS_BODY, TXT), en(f"{mip['lpips']} → {ours['lpips']}", FS_BODY, WHITE, weight=BOLD)).arrange(RIGHT, buff=0.12)
        put_left(call_l, 0.2, -2.0)
        print(f"[seg9] table x[{cells_all.get_left()[0]:.2f},{cells_all.get_right()[0]:.2f}] y[{cells_all.get_bottom()[1]:.2f},{cells_all.get_top()[1]:.2f}]; "
              f"callouts x[{call_p.get_left()[0]:.2f},{call_p.get_right()[0]:.2f}] [{call_l.get_left()[0]:.2f},{call_l.get_right()[0]:.2f}]")

        # ============================================================ s09_03 : bars
        BX0, BS, BH = -4.3, 0.55, 0.5
        BY = [1.55, 0.6]
        b_title = put_left(en("training time (hours)", FS_LABEL, TXT), NX, 2.62)
        n_mip = put_left(en("mip-NeRF", FS_LABEL, TXT), NX, BY[0])
        n_our = put_left(en("Our Model", FS_LABEL, TXT), NX, BY[1])
        bar_m = Rectangle(width=h_m * BS, height=BH, stroke_width=0, fill_color=MIP_C, fill_opacity=1)
        bar_m.move_to([BX0 + h_m * BS / 2, BY[0], 0])
        bar_o = Rectangle(width=h_o * BS, height=BH, stroke_width=0, fill_color=OURS_C, fill_opacity=1)
        bar_o.move_to([BX0 + h_o * BS / 2, BY[1], 0])
        v_mip = put_left(en(f"{mip['time']} h", FS_BODY, WHITE, weight=BOLD), BX0 + h_m * BS + 0.18, BY[0])
        v_our = put_left(en(f"{ours['time']} h", FS_BODY, WHITE, weight=BOLD), BX0 + h_o * BS + 0.18, BY[1])
        PX = 1.9
        p_head = put_left(en("parameters", FS_SMALL, DIM), PX, 2.62)
        p_mip = put_left(en(mip["params"], FS_LABEL, TXT), PX, BY[0])
        p_our = put_left(en(ours["params"], FS_LABEL, TXT), PX, BY[1])
        pc = np.array([-4.4, -1.0, 0.0])
        pn_f = RoundedRectangle(corner_radius=0.12, width=3.6, height=1.7, stroke_color=DIM, stroke_width=2).move_to(pc)
        pn_x = en(f"× {x_time:.2f}", FS_TITLE, WHITE, weight=BOLD).move_to(pc + UP * 0.25)
        pn_s = en(f"{ours['time']} ÷ {mip['time']}", FS_LABEL, TXT).move_to(pc + DOWN * 0.42)
        pn_p = pill_on_frame(pill("Computed"), pn_f, UP, LEFT, inset=0.3)
        panel = VGroup(pn_f, pn_x, pn_s, pn_p)
        tpu = put_left(en("TPU v2, 32 cores (paper's setup)", FS_LABEL, DIM), NX, -2.3)
        print(f"[seg9] bars: mip end x {BX0 + h_m * BS:.2f}, our end x {BX0 + h_o * BS:.2f}, v_our right {v_our.get_right()[0]:.2f}; panel x[{panel.get_left()[0]:.2f},{panel.get_right()[0]:.2f}]")

        # ============================================================ s09_04-06 : the 57% anatomy
        tagC = kind_tag("Computed")
        src57 = source_tag(SRC_57)
        hd = put_left(en("The paper does not say how 57% is computed", FS_BODY, TXT), NX, 2.7)
        ul_hd = Line([hd.get_left()[0], hd.get_bottom()[1] - 0.16, 0], [hd.get_right()[0], hd.get_bottom()[1] - 0.16, 0], color=WHITE, stroke_width=3)
        f1 = MathTex(rf"{p_o:.2f} - {p_m:.2f} = {gap_db:.2f}\ \text{{dB}}", font_size=38)
        f2 = MathTex(rf"\text{{MSE ratio}}\ 10^{{-{gap_db / 10:.3f}}} = {ratio:.4f}", font_size=38)
        f3 = MathTex(rf"{red:.2f}\% \approx {round(red)}\%", font_size=38)
        for f_, y_ in ((f1, 1.75), (f2, 1.05), (f3, 0.35)):
            put_left(f_, NX, y_)
        ul3 = Line([f3.get_left()[0], f3.get_bottom()[1] - 0.2, 0], [f3.get_right()[0], f3.get_bottom()[1] - 0.2, 0], color=WHITE, stroke_width=4)
        print(f"[seg9] formulas: '{p_o:.2f} - {p_m:.2f} = {gap_db:.2f} dB' / 'MSE ratio 10^(-{gap_db / 10:.3f}) = {ratio:.4f}' / '{red:.2f}% ~ {round(red)}%'; "
              f"f2 right {f2.get_right()[0]:.2f}")

        AX0, AXS, AXY = -4.3, 0.09, -2.0           # axis: 0 % at AX0, 0.09 units per percent
        def px(v):
            return AX0 + AXS * v
        axis = Line([px(0), AXY, 0], [px(100), AXY, 0], color=DIM, stroke_width=2.5)
        pl_title = put_left(en("per-scene MSE cut, 9 scenes", FS_SMALL, TXT), NX, -0.55)
        order = sorted(range(9), key=lambda k: per[k])
        dots, dot_of = VGroup(), {}
        for rank, k in enumerate(order):
            yy = AXY + (0.3 if rank % 2 == 0 else 0.65)
            d_ = Dot([px(per[k]), yy, 0], radius=0.065, color=DOT_C)
            dots.add(d_)
            dot_of[k] = d_
        lab_lo = en(f"{scenes[i_min]} {per[i_min]:.2f}%", FS_LABEL, WHITE, weight=BOLD)
        lab_hi = en(f"{scenes[i_max]} {per[i_max]:.2f}%", FS_LABEL, WHITE, weight=BOLD)
        LY = -0.95
        lab_lo.move_to([px(per[i_min]), LY, 0])
        lab_hi.move_to([px(per[i_max]), LY, 0])
        ld_lo = Line(dot_of[i_min].get_top() + UP * 0.05, [px(per[i_min]), LY - 0.2, 0], color=DIM, stroke_width=1.5)
        ld_hi = Line(dot_of[i_max].get_top() + UP * 0.05, [px(per[i_max]), LY - 0.2, 0], color=DIM, stroke_width=1.5)
        tk57 = Line([px(red), AXY - 0.1, 0], [px(red), AXY + 0.1, 0], color=WHITE, stroke_width=4)
        tk48 = Line([px(red2), AXY - 0.1, 0], [px(red2), AXY + 0.1, 0], color=WHITE, stroke_width=4)
        l57 = put_left(en(f"{round(red)}%", FS_LABEL, WHITE, weight=BOLD), px(red) + 0.15, AXY - 0.38)
        l48 = VGroup(en("mean of the 9 MSEs: ", FS_LABEL, TXT), en(f"{red2:.2f}%", FS_LABEL, WHITE, weight=BOLD), en("lower", FS_LABEL, TXT)).arrange(RIGHT, buff=0.14)
        put_right(l48, px(red2) - 0.15, AXY - 0.38)
        print(f"[seg9] plot x[{px(0):.2f},{px(100):.2f}]; l48 x[{l48.get_left()[0]:.2f},{l48.get_right()[0]:.2f}]; l57 x[{l57.get_left()[0]:.2f},{l57.get_right()[0]:.2f}]; "
              f"lab_lo x[{lab_lo.get_left()[0]:.2f},{lab_lo.get_right()[0]:.2f}] lab_hi x[{lab_hi.get_left()[0]:.2f},{lab_hi.get_right()[0]:.2f}]")

        # ============================================================ s09_07-08 : LPIPS
        tagP = kind_tag("Paper", "Table 1 and text, p.7")
        srcL = source_tag(SRC_LP)
        lp_head = en("LPIPS ↓  lower is better", FS_BODY, TXT).move_to([0, 2.5, 0])
        XL, XR = -2.8, 2.8
        nm_s = en("Stable View Synthesis", FS_LABEL, TXT).move_to([XL, 1.4, 0])
        nu_s = en(svs["lpips"], FS_TITLE, WHITE, weight=BOLD).move_to([XL, 0.5, 0])
        nm_o = en("Our Model", FS_LABEL, TXT).move_to([XR, 1.4, 0])
        # baseline-align the two method names: the median glyph bottom is the baseline (the "y" descender is an outlier)
        def base_y(m):
            return float(np.median([g.get_bottom()[1] for g in m.family_members_with_points()]))
        nm_s.shift(UP * (base_y(nm_o) - base_y(nm_s)))
        print(f"[seg9] baselines: SVS {base_y(nm_s):.4f} / Our Model {base_y(nm_o):.4f}")
        nu_o = en(ours["lpips"], FS_TITLE, WHITE, weight=BOLD).move_to([XR, 0.5, 0])
        c8 = en(f"SVS is lower in {len(svs_lower)} of {len(scenes)} scenes (Table 5, p.17)", FS_LABEL, TXT)
        pc8 = pill("Computed")
        g8 = VGroup(pc8, c8).arrange(RIGHT, buff=0.25).move_to([0, -0.7, 0])
        q1 = en("“This may be due to SVS being supervised to directly", FS_LABEL, TXT)
        q2 = en("minimize an LPIPS-like perceptual loss …”", FS_LABEL, TXT)
        quote = VGroup(q1, q2).arrange(DOWN, buff=0.14).move_to([0, -1.75, 0])
        w_pre = en("minimize an LPIPS-like", FS_LABEL, TXT).width
        w_word = en("LPIPS-like", FS_LABEL, TXT).width
        ux0 = q2.get_left()[0] + w_pre - w_word
        part = VGroup(Dot([ux0, 0, 0], radius=0.001), Dot([ux0 + w_word, 0, 0], radius=0.001))
        ul_q = Line([ux0, q2.get_bottom()[1] - 0.09, 0], [ux0 + w_word, q2.get_bottom()[1] - 0.09, 0], color=WHITE, stroke_width=3)
        print(f"[seg9] LPIPS screen: g8 x[{g8.get_left()[0]:.2f},{g8.get_right()[0]:.2f}] quote x[{quote.get_left()[0]:.2f},{quote.get_right()[0]:.2f}] "
              f"y[{quote.get_bottom()[1]:.2f},{quote.get_top()[1]:.2f}]; part x[{part.get_left()[0]:.2f},{part.get_right()[0]:.2f}]")

        # ============================================================ s09_01
        self.cue("s09_01")
        self.play(FadeIn(tagR), FadeIn(src1), FadeIn(head), run_time=0.4)
        self.reg(tagR, src1, h_psnr, h_lp, h_t, h_name)
        self.play(LaggedStart(*[FadeIn(VGroup(r["name"], r["psnr"], r["lpips"], r["time"])) for r in rows], lag_ratio=0.25), run_time=1.1)
        self.reg(cells_all, words=40)
        self.go("s09_01", 1.7)
        self.play(FadeIn(t_title), run_time=0.4)
        self.reg(t_title)
        self.go("s09_01", 3.6)
        self.play(*bold_row(rows[i_ours]), *[a for i in range(len(rows) - 1) for a in dim_row(rows[i])], run_time=0.6)
        self.check_safe("s09_01")
        chk("s09_01 table", [("head", head), ("cells", cells_all), ("title", t_title), ("tag", tagR), ("src", src1)])
        chk("s09_01 rule/header", [("rule", rule), ("h_name", h_name), ("row0", VGroup(rows[0]["name"], rows[0]["psnr"], rows[0]["lpips"], rows[0]["time"]))])
        chk("s09_01 header cells", [("h_psnr", h_psnr), ("h_lp", h_lp), ("h_t", h_t), ("h_name", h_name), ("title", t_title)])
        # rows pairwise (adjacent rows) and columns
        for i in range(len(rows) - 1):
            ra = VGroup(rows[i]["name"], rows[i]["psnr"], rows[i]["lpips"], rows[i]["time"])
            rb = VGroup(rows[i + 1]["name"], rows[i + 1]["psnr"], rows[i + 1]["lpips"], rows[i + 1]["time"])
            chk(f"s09_01 row{i}/row{i + 1}", [("a", ra), ("b", rb)])
        for k in ("name", "psnr", "lpips", "time"):
            pass
        chk("s09_01 cols", [("name col", VGroup(*[r["name"] for r in rows])), ("psnr col", VGroup(*[r["psnr"] for r in rows])),
                            ("lpips col", VGroup(*[r["lpips"] for r in rows])), ("time col", VGroup(*[r["time"] for r in rows]))])

        # ============================================================ s09_02
        self.cue("s09_02")
        self.go("s09_02", 0.3)
        self.play(*bold_row(rows[i_mip]), run_time=0.5)
        self.go("s09_02", 1.8)
        self.play(FadeIn(call_p, shift=UP * 0.1), run_time=0.45)
        self.reg(call_p, words=5)
        self.go("s09_02", 3.6)
        self.play(FadeIn(call_l, shift=UP * 0.1), run_time=0.45)
        self.reg(call_l, words=4)
        self.check_safe("s09_02")
        chk("s09_02 callouts", [("call_p", call_p), ("call_l", call_l), ("cells", cells_all), ("src", src1)])
        chk("s09_02 mip/ours bold rows", [("mip row", VGroup(*[rows[i_mip][k] for k in ("name", "psnr", "lpips", "time")])),
                                          ("ours row", VGroup(*[rows[i_ours][k] for k in ("name", "psnr", "lpips", "time")]))])

        # ============================================================ s09_03
        self.cue("s09_03")
        outs = [head, cells_all, t_title, call_p, call_l]
        self.unreg(cells_all, t_title, call_p, call_l, h_psnr, h_lp, h_t, h_name)
        self.play(*[FadeOut(m) for m in outs], run_time=0.3)
        # bars compressed so the "x 2.17" panel is complete ~1.45 s into the sentence ("two point one seven" is spoken at +1.0..2.27 s)
        self.play(FadeIn(b_title), AnimationGroup(GrowFromEdge(bar_m, LEFT), FadeIn(n_mip), GrowFromEdge(bar_o, LEFT), FadeIn(n_our), lag_ratio=0.25), run_time=0.4)
        self.reg(b_title)
        self.reg(n_mip, words=1)
        self.reg(n_our, words=2)
        self.play(FadeIn(v_mip), FadeIn(v_our), run_time=0.2)
        self.reg(v_mip, words=2)
        self.reg(v_our, words=2)
        self.go("s09_03", 1.0)
        self.play(FadeIn(panel), run_time=0.45)
        self.reg(pn_x, pn_s, words=4)
        self.reg(pn_p)
        self.go("s09_03", 4.6)
        self.play(FadeIn(p_head), FadeIn(p_mip), FadeIn(p_our), run_time=0.4)
        self.reg(p_head, words=1)
        self.reg(p_mip, p_our, words=1)
        self.go("s09_03", 5.4)        # earlier: the TPU line must stay >= 2.8 s before s09_04 clears the screen (real timings)
        self.play(FadeIn(tpu), run_time=0.4)
        self.reg(tpu, words=6)
        self.check_safe("s09_03")
        chk("s09_03 bars", [("title", b_title), ("n_mip", n_mip), ("n_our", n_our), ("bar_m", bar_m), ("bar_o", bar_o), ("v_mip", v_mip), ("v_our", v_our),
                            ("p_head", p_head), ("p_mip", p_mip), ("p_our", p_our), ("tag", tagR), ("src", src1)])
        chk("s09_03 panel", [("panel", panel), ("tpu", tpu), ("bar_o", bar_o), ("n_our", n_our), ("src", src1)])
        chk("s09_03 panel pill/text", [("pill", pn_p), ("x", pn_x), ("sub", pn_s)])

        # ============================================================ s09_04
        self.cue("s09_04")
        self.go("s09_04", 0.3)        # clear 0.3 s into the sentence: keeps the "TPU v2" line on screen long enough (real timings)
        old3 = [b_title, n_mip, n_our, bar_m, bar_o, v_mip, v_our, p_head, p_mip, p_our, panel, tpu, tagR, src1]
        self.unreg(b_title, n_mip, n_our, v_mip, v_our, p_head, p_mip, p_our, pn_x, pn_s, pn_p, tpu, tagR, src1)
        self.play(*[FadeOut(m) for m in old3], run_time=0.35)
        self.play(FadeIn(tagC), FadeIn(src57), FadeIn(hd), run_time=0.4)
        self.reg(tagC, src57)
        self.reg(hd)
        self.go("s09_04", 3.9)
        self.play(Create(ul_hd), run_time=0.5)
        chk("s09_04 header", [("hd", hd), ("underline", ul_hd), ("tag", tagC), ("src", src57)], m=MIN_GAP + 0.03)

        # ============================================================ s09_05
        self.cue("s09_05")
        self.go("s09_05", 0.8)
        self.play(FadeIn(f1, shift=RIGHT * 0.1), run_time=0.4)
        self.reg(f1, words=5)
        self.go("s09_05", 4.4)
        self.play(FadeIn(f2, shift=RIGHT * 0.1), run_time=0.4)
        self.reg(f2, words=5)
        self.go("s09_05", 5.3)
        self.play(FadeIn(f3, shift=RIGHT * 0.1), run_time=0.4)
        self.reg(f3, words=3)
        chk("s09_05 formulas", [("f1", f1), ("f2", f2), ("f3", f3), ("hd", hd), ("underline", ul_hd)])
        # the nine-point plot enters ~2.5 s before s09_06
        T6 = self.rel("s09_06")
        self.goto(T6 - 2.5)
        self.play(FadeIn(axis), FadeIn(pl_title), run_time=0.4)
        self.reg(pl_title)
        self.goto(T6 - 2.0)
        self.play(LaggedStart(*[FadeIn(dots[i], scale=0.5) for i in range(9)], lag_ratio=0.2), run_time=0.9)
        chk("s09_05 plot", [("axis", axis), ("title", pl_title), ("f3", f3), ("src", src57)])
        chk("s09_05 dots", [(f"d{i}", dots[i]) for i in range(9)])
        chk("s09_05 dots/axis", [("dots", dots), ("axis", axis)])
        self.goto(T6 - 1.0)
        self.play(FadeIn(lab_lo), FadeIn(ld_lo), FadeIn(lab_hi), FadeIn(ld_hi), run_time=0.4)
        self.reg(lab_lo, lab_hi, words=2)
        chk("s09_05 labels", [("lab_lo", lab_lo), ("lab_hi", lab_hi), ("title", pl_title), ("dots", dots), ("ld_lo", ld_lo), ("ld_hi", ld_hi)],
            allow="leaders start 0.05 above their own dot and end 0.0 below their own label by design")
        chk("s09_05 labels/title", [("lab_lo", lab_lo), ("lab_hi", lab_hi), ("title", pl_title), ("f3", f3)])
        chk("s09_05 leader vs other dots", [("ld_lo", ld_lo), ("ld_hi", ld_hi), ("others", VGroup(*[dots[i] for i in range(9)
                                            if dots[i] is not dot_of[i_min] and dots[i] is not dot_of[i_max]]))])
        self.goto(T6 - 0.6)
        self.play(FadeIn(tk57), FadeIn(l57), FadeIn(tk48), FadeIn(l48), run_time=0.3)
        self.reg(l57, words=1)
        self.reg(l48, words=7)

        # ============================================================ s09_06
        self.cue("s09_06")
        self.go("s09_06", 0.1)
        self.play(Create(ul3), run_time=0.4)
        self.check_safe("s09_06")
        chk("s09_06 formulas", [("f3", f3), ("underline", ul3), ("f2", f2)], m=MIN_GAP + 0.03)
        chk("s09_06 underline/plot", [("underline", ul3), ("title", pl_title), ("lab_lo", lab_lo), ("lab_hi", lab_hi)], m=MIN_GAP + 0.03)
        chk("s09_06 l48", [("text", l48[0]), ("num", l48[1]), ("tk48", tk48), ("tk57", tk57), ("l57", l57)])
        chk("s09_06 axis labels", [("l57", l57), ("l48", l48), ("tk57", tk57), ("tk48", tk48), ("src", src57), ("dots", dots)])
        chk("s09_06 ticks/axis", [("tk57", tk57), ("tk48", tk48), ("axis", axis)], allow="the ticks cross their own axis by design")
        chk("s09_06 ticks/dots", [("tk57", tk57), ("tk48", tk48), ("dots", dots)])
        chk("s09_06 ticks", [("tk57", tk57), ("tk48", tk48)])

        # ============================================================ s09_07
        self.cue("s09_07")
        self.go("s09_07", 1.4)
        old6 = [hd, ul_hd, f1, f2, f3, ul3, axis, pl_title, dots, lab_lo, lab_hi, ld_lo, ld_hi, tk57, tk48, l57, l48, tagC, src57]
        self.unreg(hd, f1, f2, f3, pl_title, lab_lo, lab_hi, l57, l48, tagC, src57)
        self.play(*[FadeOut(m) for m in old6], run_time=0.4)
        self.play(FadeIn(tagP), FadeIn(srcL), FadeIn(lp_head), run_time=0.4)
        self.reg(tagP, srcL)
        self.reg(lp_head, words=4)
        self.go("s09_07", 5.1)
        self.play(FadeIn(nm_s), FadeIn(nu_s), run_time=0.5)
        self.reg(nm_s, nu_s, words=3)
        self.go("s09_07", 7.9)
        self.play(FadeIn(nm_o), FadeIn(nu_o), run_time=0.5)
        self.reg(nm_o, nu_o, words=3)
        self.go("s09_07", 10.2)
        self.play(FadeIn(g8), run_time=0.45)
        self.reg(g8, words=10)
        chk("s09_07 numbers", [("lp_head", lp_head), ("nm_s", nm_s), ("nu_s", nu_s), ("nm_o", nm_o), ("nu_o", nu_o), ("g8", g8), ("tag", tagP), ("src", srcL)])
        chk("s09_07 g8 pill", [("pill", pc8), ("text", c8)])

        # ============================================================ s09_08
        self.cue("s09_08")
        self.go("s09_08", 0.3)
        self.play(FadeIn(quote), run_time=0.5)
        self.reg(quote, words=15)
        self.go("s09_08", 3.0)
        self.play(Create(ul_q), run_time=0.5)
        self.check_safe("s09_08")
        chk("s09_08 quote", [("quote", quote), ("g8", g8), ("nu_s", nu_s), ("nu_o", nu_o), ("src", srcL), ("tag", tagP)])
        chk("s09_08 underline", [("underline", ul_q), ("q2", q2), ("q1", q1)])

        self.finish()
        dwell_report(self)
