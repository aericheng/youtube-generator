"""Segment 4: contraction (Eq. 10), Gaussians through it (Eq. 8-9, Kalman-like), our Monte-Carlo test (s04_01 .. s04_09).

    python render.py 4 [--draft]

Data (all read at render time, never typed in):
  exp/D/contract_grid.csv      s04_01/02  the 29 x 29 grid, x,y in [-6,6] and its contracted image (cx,cy)
  exp/D/contract_profile.csv   s04_03     r (log axis) vs ||contract|| and the points r = 1, 2, 100
  exp/D/contract_checks.json   s04_03     max_disparity_err_r_gt_1 ("max error 4.1e-16"), D.contract_ok
  exp/D/kalman.csv             s04_07/08  cov_rel_err per (r_mu, eps, dir); a table cell shows the worse of the two directions
  exp/judgement.json  D.*      s04_07/08  kalman_cov_err_small_max / _large_max / kalman_worst (cross-checked against the csv)
  s04_04..06 panels: one 2-D slice of our own Gaussian (r_mu = 2, eps = 0.3, sigma_ax = 2 sigma_r: a row of the D3 grid), computed here
  from Eq. 10 / Eq. 8-9 (analytic Jacobian, checked against finite differences) and 10^6 Monte-Carlo samples (seeded).

Deviations from script.json visual (see the report): the linearised ellipse and the Monte-Carlo dots are not red / yellow, because
red = ray samples is reserved for sample points and yellow = weights in this episode: the linearised ellipse is TXT (light grey),
the Monte-Carlo dots are SAMPLE_C (they are samples).

Run times are explicit per play and anchored with go(sentence, seconds-after-sentence-start); nothing depends on a bare second count
of the whole track.  Layout checks (gap / dwell / xfade) come from common.py.
"""
import csv
import json
import sys

from common import *  # noqa: F401,F403

sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ layout (units; frame 14.22 x 8, safe x +-6.4, y -3.04 .. 3.6)
GC = np.array([-3.6, 0.2, 0.0])          # centre of the grid plot (s04_01-02)
A_S = 0.45                               # units per data unit before the squeeze: x, y in [-6, 6] -> +-2.7
B_S = 1.125                              # units per data unit after the squeeze (zoomed): radius 2 -> 2.25
Z_S = B_S / A_S
RC = 0.3                                 # left edge of the right column (s04_01-03)
PS = 0.95                                # units per data unit in the two panels (s04_04-06)
O_L = np.array([-5.1, 0.75, 0.0])         # origin of the input-space panel
O_R = np.array([2.1, 0.75, 0.0])          # origin of the contracted-space panel
SRC_1 = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · Eq. 10 p.3, Fig. 2 p.4"
SRC_2 = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · Eq. 8–9, p.3"
R_MU, EPS = 2.0, 0.3                     # our own Gaussian of s04_04-06: a row of the D3 grid
SIG_R = EPS * R_MU
SIG_AX = 2.0 * SIG_R
N_MC = 10 ** 6
N_DOTS = 1500
N_ELL = 96


# ------------------------------------------------------------------ data helpers
def read_rows(rel):
    p = need(rel)
    if p is None:
        raise RuntimeError(f"MISSING-DATA {rel}")
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(rel):
    p = need(rel)
    if p is None:
        raise RuntimeError(f"MISSING-DATA {rel}")
    return json.loads(p.read_text(encoding="utf-8"))


def contract(p):
    """Eq. 10 (L2 norm, our reading)."""
    p = np.asarray(p, float)
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    rs = np.maximum(r, 1e-12)
    return np.where(r <= 1.0, p, (2.0 - 1.0 / rs) * p / rs)


def jac(mu, h=1e-6):
    """Jacobian of contract at mu by central differences (2-D)."""
    J = np.zeros((2, 2))
    for k in range(2):
        d = np.zeros(2)
        d[k] = h
        J[:, k] = (contract(mu + d) - contract(mu - d)) / (2 * h)
    return J


def pct(x):
    """Integer percent (SPEC section 8). Display convention (not in SPEC): rounds-to-zero shown as <1%."""
    n = int(round(100.0 * x))
    return "<1%" if n == 0 else f"{n}%"


def poly(pts2, origin, scale, color, fill=0.15, sw=3):
    pts = [origin + scale * np.array([p[0], p[1], 0.0]) for p in pts2]
    m = VMobject(stroke_color=color, stroke_width=sw, fill_color=color, fill_opacity=fill)
    m.set_points_as_corners(pts + [pts[0]])
    return m


# ------------------------------------------------------------------ the scene
class Seg4(SegScene):
    SEG = 4

    def reg(self, *mobs, words=None, card=False):
        for m in mobs:
            dwell_on(self, m, words=words, card=card)

    def unreg(self, *mobs):
        for m in mobs:
            dwell_off(self, m)

    def go(self, sid, t):
        """Wait until ``t`` seconds after sentence ``sid`` starts (never moves the clock backwards)."""
        target = self.rel(sid) + t
        n = int(round(target * self.fps)) - self.cur_frame()
        late = self.now() - target
        if late > OVERRUN_TOL:
            self._log_overrun(f"{sid}+{t:.2f}", late)
            print(f"[seg4] LATE {sid}+{t:.2f}: {late:.2f} s")
        self._wait_frames(n)

    def construct(self):
        # ============================================================ data
        grows = read_rows("D/contract_grid.csv")
        G = {(int(r["ix"]), int(r["iy"])): (float(r["x"]), float(r["y"]), float(r["cx"]), float(r["cy"])) for r in grows}
        n_g = max(k[0] for k in G) + 1
        err = max(float(np.abs(contract([v[0], v[1]]) - np.array([v[2], v[3]])).max()) for v in G.values())
        print(f"[seg4] grid {n_g} x {n_g}, x range {min(v[0] for v in G.values()):.1f} .. {max(v[0] for v in G.values()):.1f}; "
              f"max |Eq.10(x,y) - (cx,cy)| = {err:.2e}")
        if err > 1e-9:
            print(f"MISMATCH contract_grid.csv vs Eq. 10: {err:.3e}")

        prof = sorted(read_rows("D/contract_profile.csv"), key=lambda r: float(r["r"]))
        pr = np.array([float(r["r"]) for r in prof])
        pc = np.array([float(r["contract_r"]) for r in prof])
        checks = read_json("D/contract_checks.json")
        jd = read_json("judgement.json")["D"]
        if not (checks.get("D.contract_ok") and jd.get("contract_ok")):
            print("MISMATCH D.contract_ok is not true")
        max_err = float(checks["max_disparity_err_r_gt_1"])
        print(f"[seg4] profile rows {len(prof)}, r {pr[0]:g} .. {pr[-1]:g}; max_disparity_err_r_gt_1 = {max_err:.3e}")

        def prof_at(r0):
            i = int(np.argmin(np.abs(pr - r0)))
            if abs(pr[i] - r0) > 1e-9:
                print(f"MISMATCH contract_profile.csv has no row r = {r0}")
            return float(pr[i]), float(pc[i])

        krows = read_rows("D/kalman.csv")
        cell = {}
        for r in krows:
            key = (float(r["r_mu"]), float(r["eps"]))
            cell[key] = max(cell.get(key, 0.0), float(r["cov_rel_err"]))
        r_list = sorted({k[0] for k in cell})
        e_list = sorted({k[1] for k in cell})
        key_small = max((k for k in cell if k[1] <= 0.1 + 1e-9), key=lambda k: cell[k])
        key_large = max((k for k in cell if abs(k[1] - 1.0) < 1e-9), key=lambda k: cell[k])
        print(f"[seg4] kalman table {len(r_list)} x {len(e_list)}; small-eps max {cell[key_small]:.4f} at {key_small}; "
              f"eps=1 max {cell[key_large]:.4f} at {key_large}")
        if abs(cell[key_small] - jd["kalman_cov_err_small_max"]) > 1e-9:
            print(f"MISMATCH kalman small max csv {cell[key_small]} vs judgement {jd['kalman_cov_err_small_max']}")
        if abs(cell[key_large] - jd["kalman_cov_err_large_max"]) > 1e-9:
            print(f"MISMATCH kalman large max csv {cell[key_large]} vs judgement {jd['kalman_cov_err_large_max']}")
        w = jd["kalman_worst"]
        if (abs(w["r_mu"] - key_large[0]) > 1e-9) or (abs(w["eps"] - key_large[1]) > 1e-9):
            print(f"MISMATCH kalman_worst {w} vs table max cell {key_large}")
        if (jd["kalman_accurate_small"] is not False) or (jd["kalman_visible_error_large"] is not True):
            print("MISMATCH judgement kalman branch is not (small inaccurate, large visible)")

        # our Gaussian of s04_04-06 (2-D slice of a D3 row) ----------------------------------------------------------
        mu = np.array([R_MU, 0.0])
        J = jac(mu)
        r0 = R_MU
        J_an = np.diag([1.0 / r0 ** 2, (2.0 - 1.0 / r0) / r0])
        if np.abs(J - J_an).max() > 1e-6:
            print(f"MISMATCH Jacobian numeric {J.tolist()} vs analytic {J_an.tolist()}")
        th = np.linspace(0, 2 * np.pi, N_ELL, endpoint=False)
        off = np.stack([SIG_AX * np.cos(th), SIG_R * np.sin(th)], axis=1)            # 1-sigma contour offsets
        ell_in = mu + off
        ell_true = contract(ell_in)
        ell_lin = contract(mu) + off @ J.T                                           # Eq. 8-9: J Sigma J^T has these 1-sigma points
        rng = np.random.default_rng(20261211)
        X = mu + rng.normal(size=(N_MC, 2)) * np.array([SIG_AX, SIG_R])
        Y = contract(X)
        m_mc, C_mc = Y.mean(axis=0), np.cov(Y.T)
        C_lin = J @ np.diag([SIG_AX ** 2, SIG_R ** 2]) @ J.T
        print(f"[seg4] panel Gaussian r_mu={R_MU}, eps={EPS}: sigma_r {SIG_R:.2f}, sigma_ax {SIG_AX:.2f}; J = diag({J[0, 0]:.4f}, {J[1, 1]:.4f}); "
              f"lin mean {contract(mu).tolist()}; MC({N_MC}) mean {m_mc.round(4).tolist()}; "
              f"2-D cov rel err {np.linalg.norm(C_lin - C_mc) / np.linalg.norm(C_mc):.3f}")
        print(f"[seg4] true image radial span {np.linalg.norm(ell_true, axis=1).min():.3f} .. {np.linalg.norm(ell_true, axis=1).max():.3f}; "
              f"max ||contract|| of samples {np.linalg.norm(Y, axis=1).max():.4f} (< 2)")

        # ============================================================ s04_01 / s04_02 mobjects
        def P0(x, y):
            return GC + A_S * np.array([x, y, 0.0])

        def P1(x, y):
            return GC + B_S * np.array([x, y, 0.0])

        l0, l1 = [], []
        for k in range(0, n_g, 2):
            for horiz in (True, False):
                pts = [G[(i, k)] if horiz else G[(k, i)] for i in range(n_g)]
                a = VMobject(stroke_color=GREY_C, stroke_width=1.8)
                a.set_points_as_corners([P0(p[0], p[1]) for p in pts])
                b = VMobject(stroke_color=GREY_C, stroke_width=1.8)
                b.set_points_as_corners([P1(p[2], p[3]) for p in pts])
                l0.append(a)
                l1.append(b)
        grid0, grid1 = VGroup(*l0), VGroup(*l1)
        c1 = Circle(radius=A_S, color=TXT, stroke_width=3).move_to(GC)
        c2 = Circle(radius=2 * B_S, color=SPACE_C, stroke_width=3.5).move_to(GC)
        c1.set_z_index(3)
        c2.set_z_index(3)

        tagC1 = kind_tag("Computed")
        tagR = kind_tag("Computed", "after Fig. 2, p.4")
        tagC3 = kind_tag("Computed")
        src_a = source_tag(SRC_1)

        heading = en("contraction", FS_BODY, WHITE, weight=BOLD)
        put_left(heading, RC, 2.55)
        lab_unch = MathTex(r"\text{unchanged: }\|x\|\le 1", font_size=38, color=TXT)
        put_left(lab_unch, RC, GC[1])
        leader = Line(GC + RIGHT * A_S, lab_unch.get_left() + LEFT * 0.16, color=DIM, stroke_width=1.5)
        rng_note = en("grid: x, y ∈ [−6, 6]", FS_SMALL, DIM)
        put_left(rng_note, RC, GC[1] - 0.65)

        # Eq. 10
        eq_lab = MathTex(r"\mathrm{contract}(x)=", font_size=36)
        put_left(eq_lab, RC, 1.85)
        row1_e = MathTex(r"x", font_size=36)
        row1_c = MathTex(r"\text{if }\|x\|\le 1", font_size=34)
        row2_e = MathTex(r"\left(2-\frac{1}{\|x\|}\right)\frac{x}{\|x\|}", font_size=36)
        row2_c = MathTex(r"\text{if }\|x\|> 1", font_size=34)
        EX = RC + 0.65
        put_left(row1_e, EX, 1.1)
        put_left(row2_e, EX, 0.05)
        cx_left = EX + row2_e.width + 0.55
        put_left(row1_c, cx_left, row1_e.get_center()[1])
        put_left(row2_c, cx_left, row2_e.get_center()[1])
        brace = Brace(VGroup(row1_e, row2_e), LEFT, buff=0.18, color=TXT)
        pill_eq = pill("Paper", "Eq. 10, p.3")
        put_left(pill_eq, eq_lab.get_right()[0] + 0.5, eq_lab.get_center()[1])
        row1 = VGroup(row1_e, row1_c)
        row2 = VGroup(row2_e, row2_c)
        print(f"[seg4] Eq10 x[{brace.get_left()[0]:.2f},{row2_c.get_right()[0]:.2f}] y[{row2.get_bottom()[1]:.2f},{eq_lab.get_top()[1]:.2f}] "
              f"pill x[{pill_eq.get_left()[0]:.2f},{pill_eq.get_right()[0]:.2f}]")

        # "norm not stated" card
        card_t = VGroup(en("norm not stated in paper:", FS_LABEL, TXT), en("we read it as L2", FS_LABEL, TXT)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.1)
        card_f = RoundedRectangle(corner_radius=0.12, width=card_t.width + 0.7, height=card_t.height + 0.7, stroke_color=DIM, stroke_width=2)
        card_f.move_to([3.5, -1.55, 0])
        card_t.move_to(card_f.get_center() + DOWN * 0.1)
        card_p = pill_on_frame(pill("Our reading"), card_f, UP, LEFT, inset=0.3)
        card = VGroup(card_f, card_t, card_p)

        zoom_note = en(f"zoomed ×{Z_S:.1f}", FS_SMALL, DIM)
        zoom_note.move_to([GC[0], GC[1] - 2 * B_S - 0.14 - zoom_note.height / 2 - 0.05, 0])
        lab_r2 = en("radius 2", FS_LABEL, SPACE_C)
        put_left(lab_r2, GC[0] + 2 * B_S + 0.2, GC[1])

        # ============================================================ s04_03 mobjects (profile plot)
        GX0, GX1 = -5.4, -1.0
        GY0, YH = -1.5, 1.7                       # y = 0 at GY0, YH units per unit of ||contract||
        dec = (GX1 - GX0) / 4.0

        def gx(r):
            return GX0 + dec * (np.log10(r) + 1.0)

        def gy(v):
            return GY0 + YH * v
        ax_x = Line([GX0, GY0, 0], [GX1 + 0.1, GY0, 0], color=DIM, stroke_width=2.5)
        ax_y = Line([GX0, GY0, 0], [GX0, gy(2.0) + 0.1, 0], color=DIM, stroke_width=2.5)
        asym = DashedLine([GX0, gy(2.0), 0], [GX1 + 0.1, gy(2.0), 0], color=DIM, stroke_width=2, dash_length=0.12)
        xt = VGroup()
        for r in (0.1, 1, 10, 100, 1000):
            tk = Line([gx(r), GY0 - 0.06, 0], [gx(r), GY0 + 0.06, 0], color=DIM, stroke_width=2.5)
            tx = en(f"{r:g}", FS_SMALL, DIM).next_to(tk, DOWN, buff=0.1)
            xt.add(tk, tx)
        yt = VGroup()
        for v in (1, 2):
            yt.add(en(str(v), FS_SMALL, DIM).move_to([GX0 - 0.25, gy(v), 0]))
        p_title = MathTex(r"\|\mathrm{contract}(x)\|\ \text{vs}\ r=\|x\|\ \text{(log axis)}", font_size=34, color=TXT)
        put_left(p_title, -6.3, 2.95)
        curve = VMobject(stroke_color=SPACE_C, stroke_width=4.5)
        curve.set_points_as_corners([[gx(r), gy(c), 0] for r, c in zip(pr, pc)])
        marks = {}
        mk_dots, mk_labs = VGroup(), VGroup()
        for r_ in (1.0, 2.0, 100.0):
            rr, cc = prof_at(r_)
            marks[r_] = (rr, cc)
            d = Dot([gx(rr), gy(cc), 0], radius=0.07, color=TXT)
            lb = MathTex(rf"r={rr:g}", font_size=28, color=TXT).move_to([gx(rr) + 0.45, gy(cc) - 0.38, 0])
            mk_dots.add(d)
            mk_labs.add(lb)
        print("[seg4] marked points (r, ||contract||): " + ", ".join(f"({a:g}, {b:.4f})" for a, b in marks.values()))
        r2, c2v = marks[2.0]
        gap_seg = Line([gx(r2), gy(c2v), 0], [gx(r2), gy(2.0), 0], color=WHITE, stroke_width=4)
        gap_lab = MathTex(rf"2-{c2v:g}={2.0 - c2v:g}=1/{r2:g}", font_size=30, color=WHITE)
        put_left(gap_lab, gx(r2) + 0.18, gy(2.0) + 0.18 + gap_lab.height / 2 + 0.1)
        eq3 = MathTex(r"2-\|\mathrm{contract}(x)\|=\frac{1}{r}", font_size=42)
        put_left(eq3, RC, 1.3)
        disp = en("1/r = inverse distance = disparity", FS_LABEL, TXT)
        put_left(disp, RC, 0.45)
        ndc_pill = pill("Paper", "p.3")
        ndc_txt = en("same motivation as NDC", FS_SMALL, TXT)
        put_left(ndc_pill, RC, -0.55)
        put_left(ndc_txt, ndc_pill.get_right()[0] + 0.2, -0.55)
        max_txt = en(f"max error {max_err:.1e}", FS_SMALL, DIM)
        put_left(max_txt, GX0, GY0 - 0.95)
        print(f"[seg4] max error text: {max_txt.original_text}")

        # ============================================================ s04_04-06 mobjects (two panels)
        tag4 = kind_tag("Illustration")
        tag6 = kind_tag("Computed")
        src_b = source_tag(SRC_2)
        L_unit = Circle(radius=PS, color=TXT, stroke_width=2).move_to(O_L)
        R_unit = Circle(radius=PS, color=TXT, stroke_width=2).move_to(O_R)
        R_ball = Circle(radius=2 * PS, color=SPACE_C, stroke_width=3).move_to(O_R)
        title_L = en("input space", FS_LABEL, TXT)
        title_L.move_to([O_L[0], 2.95, 0])
        title_R = en("contracted space", FS_LABEL, TXT)
        title_R.move_to([O_R[0], 2.95, 0])
        dot_mu = Dot(O_L + PS * np.array([R_MU, 0, 0]), radius=0.07, color=TXT)
        ell_L = poly(ell_in, O_L, PS, DIM)
        lab_g = en("Gaussian", FS_SMALL, TXT)
        lab_g.move_to([O_L[0] + PS * R_MU, O_L[1] + PS * SIG_R + 0.36, 0])
        arrow = Arrow([-1.7, O_L[1], 0], [0.05, O_L[1], 0], buff=0, color=DIM, stroke_width=3, tip_length=0.2,
                      max_tip_length_to_length_ratio=0.5)
        lab_c = en("contract", FS_SMALL, TXT)
        lab_c.move_to([-0.82, O_L[1] + 0.38, 0])
        shape_true = poly(ell_true, O_R, PS, TXT)
        ell_lin_m = poly(ell_lin, O_R, PS, TXT, fill=0.08, sw=4.5)
        ell_lin_m.set_z_index(5)
        lab_lin = en("linearised", FS_SMALL, TXT)
        put_left(lab_lin, O_R[0] + 2 * PS + 0.75, O_R[1] + 0.95)     # in the empty space right of the radius-2 ball
        _p45 = O_R + PS * np.array([ell_lin[N_ELL // 8][0], ell_lin[N_ELL // 8][1], 0.0])   # ellipse point at 45 deg
        _dir = np.array([lab_lin.get_left()[0] - 0.1, lab_lin.get_center()[1], 0.0]) - _p45
        lin_lead = Line(_p45 + 0.06 * _dir / np.linalg.norm(_dir), _p45 + _dir, color=DIM, stroke_width=1.5)
        print(f"[seg4] lin leader length {lin_lead.get_length():.2f}, end {np.linalg.norm(lin_lead.get_end() - O_R) - 2 * PS:.2f} outside the radius-2 ball")
        pill_89 = pill("Paper", "Eq. 8–9, p.3")
        put_left(pill_89, -6.3, -0.8)
        eq8 = MathTex(r"f(x)\approx f(\mu)+J_f(\mu)\,(x-\mu)", font_size=36)
        put_left(eq8, -6.3, -1.4)
        eq9 = MathTex(r"f(\mu,\Sigma)=\left(f(\mu),\,J_f(\mu)\,\Sigma\,J_f(\mu)^{\top}\right)", font_size=36)
        put_left(eq9, -6.3, -2.1)
        kal_pill = pill("Paper", "p.3")
        put_left(kal_pill, 0.5, -1.8)
        kal_txt = VGroup(en("functionally equivalent to the", FS_SMALL, TXT), en("classic Extended Kalman filter", FS_SMALL, TXT)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.06)
        put_left(kal_txt, kal_pill.get_right()[0] + 0.25, -1.8)
        print(f"[seg4] eq8 x[{eq8.get_left()[0]:.2f},{eq8.get_right()[0]:.2f}] eq9 x[{eq9.get_left()[0]:.2f},{eq9.get_right()[0]:.2f}] "
              f"y[{eq9.get_bottom()[1]:.2f},{eq9.get_top()[1]:.2f}]  kal x[{kal_pill.get_left()[0]:.2f},{kal_txt.get_right()[0]:.2f}]  "
              f"src x[{src_b.get_left()[0]:.2f},{src_b.get_right()[0]:.2f}] y[{src_b.get_bottom()[1]:.2f},{src_b.get_top()[1]:.2f}]")
        # s04_06
        dots = VGroup(*[Dot(O_R + PS * np.array([p[0], p[1], 0.0]), radius=0.022, color=SAMPLE_C, fill_opacity=0.6, stroke_width=0)
                        for p in Y[:N_DOTS]])
        LGX, LGY = 0.9, -1.75
        lg_line = Line([LGX, LGY, 0], [LGX + 0.55, LGY, 0], color=TXT, stroke_width=5)
        lg_t1 = en("linearised (Eq. 8–9)", FS_LABEL, TXT)
        put_left(lg_t1, LGX + 0.55 + 0.2, LGY)
        lg_dot = Dot([LGX + 0.275, LGY - 0.5, 0], radius=0.09, color=SAMPLE_C)
        lg_t2 = en("Monte-Carlo", FS_LABEL, TXT)
        put_left(lg_t2, LGX + 0.55 + 0.2, LGY - 0.5)
        legend = VGroup(lg_line, lg_t1, lg_dot, lg_t2)
        note1 = en("our own Gaussians, not mip-NeRF's frustum formula", FS_SMALL, TXT)
        put_left(note1, -6.3, -1.8)
        note2 = en_markup(f"{N_DOTS:,} of 10<sup>6</sup> samples drawn · r<sub>μ</sub> = {R_MU:g}, ε = {EPS:g} (2-D slice)", FS_SMALL, TXT)
        put_left(note2, -6.3, -2.3)
        print(f"[seg4] cloud x[{dots.get_left()[0]:.2f},{dots.get_right()[0]:.2f}] y[{dots.get_bottom()[1]:.2f},{dots.get_top()[1]:.2f}]; "
              f"note2 x[{note2.get_left()[0]:.2f},{note2.get_right()[0]:.2f}]")

        # ============================================================ s04_07-09 mobjects (table)
        TX0 = -6.3
        COLX = [-4.175 + 1.25 * k for k in range(len(e_list))]
        HDR_Y = 2.2
        ROWY = [1.6 - 0.5 * i for i in range(len(r_list))]
        t_title = en("covariance error: linearised vs Monte-Carlo", FS_LABEL, TXT)
        put_left(t_title, TX0, 3.2)
        t_col = en("ε = width ÷ distance", FS_SMALL, DIM)
        t_col.move_to([sum(COLX) / len(COLX), 2.72, 0])
        hdr = VGroup(*[MathTex(rf"\varepsilon={e:g}", font_size=28, color=TXT).move_to([COLX[j], HDR_Y, 0]) for j, e in enumerate(e_list)])
        rlab = VGroup(*[MathTex(rf"r_\mu={r:g}", font_size=28, color=TXT).move_to([-5.6, ROWY[i], 0]) for i, r in enumerate(r_list)])
        rule_h = Line([TX0, 1.9, 0], [COLX[-1] + 0.625, 1.9, 0], color=DIM, stroke_width=1.5)
        rule_v = Line([-4.75, 1.9, 0], [-4.75, ROWY[-1] - 0.3, 0], color=DIM, stroke_width=1.5)
        cells = {}
        for i, r in enumerate(r_list):
            for j, e in enumerate(e_list):
                cells[(r, e)] = en(pct(cell[(r, e)]), FS_LABEL, TXT).move_to([COLX[j], ROWY[i], 0])
        cells_g = VGroup(*cells.values())
        t_note = en_markup("r<sub>μ</sub> = distance · cell = worse of 2 directions", FS_SMALL, DIM)
        put_left(t_note, TX0, ROWY[-1] - 0.7)
        table_fixed = VGroup(t_title, t_col, hdr, rlab, rule_h, rule_v, t_note)
        table_all = VGroup(table_fixed, cells_g)

        def bold_cell(key):
            """Same text, white + bold, same centre: the emphasis for 26% and 244% (identical style)."""
            return en(pct(cell[key]), FS_LABEL, WHITE, weight=BOLD).move_to(cells[key].get_center())
        bold1, bold2 = bold_cell(key_small), bold_cell(key_large)
        co1 = VGroup(en("small Gaussians (ε ≤ 0.1):", FS_LABEL, TXT),
                     en(f"up to {pct(cell[key_small])}", FS_BODY, WHITE, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        put_left(co1, 0.9, 1.5)
        co2 = VGroup(en("equal width (ε = 1):", FS_LABEL, TXT),
                     en(f"up to {pct(cell[key_large])}", FS_BODY, WHITE, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        put_left(co2, 0.9, 0.15)
        print(f"[seg4] callouts: '{pct(cell[key_small])}' (csv {cell[key_small]:.4f}), '{pct(cell[key_large])}' (csv {cell[key_large]:.4f}); "
              f"table x[{table_all.get_left()[0]:.2f},{table_all.get_right()[0]:.2f}] y[{table_all.get_bottom()[1]:.2f},{table_all.get_top()[1]:.2f}]")
        # final card
        cd_t = VGroup(en("cause unknown:", 28, WHITE, weight=BOLD), en("our Gaussians or the method", 28, WHITE)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.12)
        cd_f = RoundedRectangle(corner_radius=0.14, width=cd_t.width + 0.7, height=cd_t.height + 0.8, stroke_color=WHITE, stroke_width=2.5)
        cd_f.move_to([3.3, -1.6, 0])
        cd_t.move_to(cd_f.get_center() + DOWN * 0.1)
        cd_p = pill_on_frame(pill("Our reading"), cd_f, UP, LEFT, inset=0.3)
        card9 = VGroup(cd_f, cd_t, cd_p)
        print(f"[seg4] final card x[{card9.get_left()[0]:.2f},{card9.get_right()[0]:.2f}] y[{card9.get_bottom()[1]:.2f},{card9.get_top()[1]:.2f}]")

        # ============================================================ s04_01
        self.cue("s04_01")
        self.play(LaggedStart(*[Create(a) for a in grid0], lag_ratio=0.04), FadeIn(tagC1), FadeIn(src_a), run_time=1.0)
        self.reg(tagC1, src_a)
        self.go("s04_01", 1.3)
        self.play(Create(c1), run_time=0.5)
        self.go("s04_01", 2.3)
        self.play(Create(leader), FadeIn(lab_unch, shift=RIGHT * 0.15), FadeIn(rng_note), run_time=0.5)
        self.reg(lab_unch, words=3)
        self.reg(rng_note, words=4)
        self.go("s04_01", 4.5)
        self.play(FadeIn(heading, shift=RIGHT * 0.15), run_time=0.5)
        self.reg(heading)
        self.check_safe("s04_01")
        chk("s04_01", [("label", lab_unch), ("note", rng_note), ("heading", heading), ("tag", tagC1), ("src", src_a),
                       ("unit circle", c1)])
        chk("s04_01 leader", [("leader", leader), ("label", lab_unch), ("note", rng_note)])
        chk("s04_01 leader/circle", [("leader", leader), ("unit circle", c1)], allow="the leader starts ON the circle by design")
        chk("s04_01 grid", [("grid", grid0), ("label", lab_unch), ("note", rng_note), ("heading", heading), ("src", src_a)])

        # ============================================================ s04_02
        self.cue("s04_02")
        self.unreg(lab_unch, rng_note, tagC1)
        self.play(FadeOut(lab_unch), FadeOut(leader), FadeOut(rng_note), FadeOut(tagC1), run_time=0.3)
        self.play(FadeIn(tagR), FadeIn(eq_lab), FadeIn(brace), run_time=0.4)
        self.reg(tagR, eq_lab, words=6)
        self.go("s04_02", 0.8)
        self.play(FadeIn(row1), FadeIn(pill_eq), run_time=0.4)
        self.reg(row1, words=6)
        self.reg(pill_eq)
        self.go("s04_02", 1.4)
        self.play(FadeIn(card), run_time=0.5)
        self.reg(card_t, card=True)
        self.reg(card_p)
        self.go("s04_02", 2.2)
        self.play(FadeIn(row2, shift=RIGHT * 0.15), run_time=0.5)
        self.reg(row2, words=6)
        self.go("s04_02", 2.8)
        self.play(ReplacementTransform(grid0, grid1), c1.animate.scale(Z_S), run_time=1.7)
        self.go("s04_02", 4.6)
        self.play(Create(c2), FadeIn(zoom_note), run_time=0.4)
        self.reg(zoom_note)
        self.go("s04_02", 5.1)
        self.play(FadeIn(lab_r2, shift=RIGHT * 0.15), run_time=0.35)
        self.reg(lab_r2)
        self.check_safe("s04_02")
        chk("s04_02 eq", [("eq_lab", eq_lab), ("pill", pill_eq), ("brace", brace), ("row1_e", row1_e), ("row1_c", row1_c),
                          ("row2_e", row2_e), ("row2_c", row2_c), ("heading", heading), ("tag", tagR), ("lab_r2", lab_r2)])
        chk("s04_02 card", [("card", card), ("row2", row2), ("brace", brace), ("src", src_a), ("zoom", zoom_note), ("lab_r2", lab_r2),
                            ("tag", tagR)])
        chk("s04_02 disc", [("ball", c2), ("unit", c1), ("lab_r2", lab_r2), ("zoom", zoom_note), ("brace", brace), ("tag", tagR),
                            ("src", src_a)])

        # ============================================================ s04_03
        self.cue("s04_03")
        old3 = [heading, eq_lab, row1, row2, pill_eq, card, zoom_note, lab_r2, tagR]
        self.unreg(heading, eq_lab, row1, row2, pill_eq, card_t, card_p, zoom_note, lab_r2, tagR)
        self.play(*[FadeOut(m) for m in old3], FadeOut(brace), FadeOut(grid1), FadeOut(c1), FadeOut(c2), run_time=0.3)
        pl_axes = VGroup(ax_x, ax_y, asym, xt, yt)
        self.play(FadeIn(tagC3), FadeIn(pl_axes), FadeIn(p_title), run_time=0.3)
        self.reg(tagC3, p_title, xt, yt)
        self.go("s04_03", 0.6)
        self.play(Create(curve), FadeIn(max_txt), run_time=0.45)       # S7 r2: the right-hand sequence runs ~0.5 s earlier (disp/NDC text was shown only ~3.6 s)
        self.reg(max_txt)
        self.go("s04_03", 1.05)
        self.play(FadeIn(mk_dots), FadeIn(mk_labs), run_time=0.25)
        self.reg(mk_labs, words=2)
        self.go("s04_03", 1.3)
        self.play(FadeIn(eq3), run_time=0.25)
        self.reg(eq3)
        self.go("s04_03", 1.55)
        self.play(Create(gap_seg), FadeIn(gap_lab), run_time=0.25)
        self.reg(gap_lab, words=3)
        self.go("s04_03", 1.85)
        self.play(FadeIn(disp), FadeIn(ndc_pill), FadeIn(ndc_txt), run_time=0.3)
        self.reg(disp, ndc_pill, ndc_txt)
        self.check_safe("s04_03")
        chk("s04_03 plot", [("title", p_title), ("gap_lab", gap_lab), ("yt", yt), ("xt", xt), ("max_txt", max_txt), ("mk_labs", mk_labs),
                            ("asym", asym), ("tag", tagC3), ("src", src_a)])
        chk("s04_03 curve labels", [("curve", curve), ("mk_labs", mk_labs), ("gap_lab", gap_lab), ("title", p_title), ("max_txt", max_txt)])
        chk("s04_03 right", [("eq3", eq3), ("disp", disp), ("ndc_pill", ndc_pill), ("ndc_txt", ndc_txt), ("tag", tagC3), ("src", src_a),
                             ("axes", pl_axes)])
        chk("s04_03 seg vs labels", [("seg", gap_seg), ("gap_lab", gap_lab), ("labels", mk_labs)])

        # ============================================================ s04_04
        self.cue("s04_04")
        old4 = [pl_axes, p_title, eq3, disp, curve, max_txt, ndc_pill, ndc_txt, mk_dots, mk_labs, gap_seg, gap_lab, tagC3, src_a]
        self.unreg(tagC3, p_title, xt, yt, eq3, disp, max_txt, ndc_pill, ndc_txt, mk_labs, gap_lab, src_a)
        self.play(*[FadeOut(m) for m in old4], run_time=0.3)
        self.play(FadeIn(tag4), FadeIn(src_b), FadeIn(L_unit), FadeIn(R_unit), FadeIn(R_ball), FadeIn(title_L), FadeIn(title_R), run_time=0.4)
        self.reg(tag4, src_b, title_L, title_R)
        self.go("s04_04", 0.8)
        self.play(FadeIn(dot_mu, scale=0.4), run_time=0.3)
        self.go("s04_04", 1.15)
        self.play(GrowFromCenter(ell_L), FadeIn(lab_g, shift=DOWN * 0.1), run_time=0.6)
        self.reg(lab_g)
        self.go("s04_04", 1.85)
        self.play(ReplacementTransform(ell_L.copy(), shape_true), run_time=0.7)
        self.go("s04_04", 2.6)
        self.play(GrowArrow(arrow), FadeIn(lab_c), run_time=0.5)
        self.reg(lab_c)
        self.check_safe("s04_04")
        chk("s04_04", [("title_L", title_L), ("title_R", title_R), ("lab_g", lab_g), ("lab_c", lab_c), ("arrow", arrow), ("tag", tag4),
                       ("ell_L", ell_L), ("dot", dot_mu), ("src", src_b)])
        chk("s04_04 ellipse/unit circle", [("ell_L", ell_L), ("L_unit", L_unit)], allow="the Gaussian straddles the unit circle by design (r_mu 2, sigma_ax 1.2)")
        chk("s04_04 R pairs", [("ball", R_ball), ("title_R", title_R), ("arrow", arrow), ("lab_c", lab_c), ("shape", shape_true)])

        # ============================================================ s04_05
        self.cue("s04_05")
        self.play(FadeIn(eq8), FadeIn(pill_89), run_time=0.4)
        self.reg(eq8, pill_89)
        self.go("s04_05", 1.6)
        self.play(ReplacementTransform(shape_true, ell_lin_m), run_time=0.8)
        self.play(FadeIn(lab_lin), FadeIn(lin_lead), run_time=0.3)
        self.reg(lab_lin)
        self.go("s04_05", 3.0)
        self.play(FadeIn(eq9, shift=UP * 0.1), run_time=0.5)
        self.reg(eq9)
        self.go("s04_05", 4.4)
        self.play(FadeIn(kal_pill), FadeIn(kal_txt), run_time=0.5)
        self.reg(kal_pill, kal_txt)
        self.check_safe("s04_05")
        chk("s04_05 eq", [("eq8", eq8), ("eq9", eq9), ("kal_pill", kal_pill), ("kal_txt", kal_txt), ("lab_lin", lab_lin), ("src", src_b),
                          ("tag", tag4), ("pill_89", pill_89), ("title_L", title_L), ("title_R", title_R)])
        chk("s04_05 leader", [("lead", lin_lead), ("lab", lab_lin), ("ell", ell_lin_m)], allow="the leader starts 0.06 from the ellipse and ends 0.1 before the label by design")
        chk("s04_05 leader/ball", [("lead", lin_lead), ("ball", R_ball)], allow="the sloped leader deliberately crosses the radius-2 outline (long, ~0.7 outside it) to reach the label in the empty space right of the ball; too long to read as a tick")
        chk("s04_05 panel", [("lab_lin", lab_lin), ("ball", R_ball), ("ell_lin", ell_lin_m), ("kal_pill", kal_pill), ("pill_89", pill_89),
                             ("title_L", title_L), ("title_R", title_R)])

        # ============================================================ s04_06
        self.cue("s04_06")
        old6 = [eq8, eq9, kal_pill, kal_txt, tag4, pill_89]
        self.unreg(*old6, lab_lin)
        self.play(*[FadeOut(m) for m in old6], run_time=0.35)
        chk_xfade([lab_lin, lin_lead], [legend], "s04_06 legend")
        self.play(FadeIn(tag6), FadeIn(legend), FadeOut(lab_lin), FadeOut(lin_lead), run_time=0.4)
        self.reg(tag6)
        self.reg(legend, words=4)
        self.go("s04_06", 0.9)
        self.play(FadeIn(dots), run_time=0.8)
        self.go("s04_06", 1.7)
        self.play(FadeIn(note2, shift=UP * 0.1), run_time=0.4)
        self.reg(note2, words=12)
        self.go("s04_06", 2.3)
        self.play(FadeIn(note1, shift=UP * 0.1), run_time=0.4)
        self.reg(note1)
        self.check_safe("s04_06")
        chk("s04_06 dots/ball", [("ball", R_ball), ("dots", dots)], m=0.05, allow="samples map to ||y|| < 2, so they can approach the radius-2 ball; 0.05 only guards against touching")
        chk("s04_06", [("legend", legend), ("note1", note1), ("note2", note2), ("dots", dots), ("src", src_b), ("tag", tag6),
                       ("arrow", arrow), ("lab_c", lab_c), ("title_R", title_R)])

        # ============================================================ s04_07
        self.cue("s04_07")
        panel = VGroup(L_unit, R_unit, R_ball, title_L, title_R, dot_mu, ell_L, lab_g, arrow, lab_c, ell_lin_m, dots, legend, note1, note2)
        self.unreg(title_L, title_R, lab_g, lab_c, legend, note1, note2)
        self.play(FadeOut(panel), run_time=0.4)
        self.play(FadeIn(table_all), run_time=0.5)
        self.reg(table_fixed, words=30)
        self.reg(cells_g, words=30)
        self.go("s04_07", 3.0)
        self.play(Transform(cells[key_small], bold1), run_time=0.5)
        self.go("s04_07", 3.6)
        self.play(FadeIn(co1, shift=RIGHT * 0.15), run_time=0.5)
        self.reg(co1)
        self.check_safe("s04_07")
        chk("s04_07 table", [("title", t_title), ("col", t_col), ("hdr", hdr), ("rlab", rlab), ("rule_h", rule_h),
                             ("cells", cells_g), ("note", t_note), ("tag", tag6), ("src", src_b)])
        chk("s04_07 rules", [("rule_h", rule_h), ("rule_v", rule_v)], allow="the two rules meet in a T by design")
        chk("s04_07 emphasis", [("26%", cells[key_small]), ("cells", VGroup(*[c for k, c in cells.items() if k != key_small])), ("rule_v", rule_v),
                            ("hdr", hdr), ("co1", co1)], m=MIN_GAP + 0.03)
        chk("s04_07 co1", [("co1", co1), ("table", table_all), ("tag", tag6), ("src", src_b)])

        # ============================================================ s04_08
        self.cue("s04_08")
        self.go("s04_08", 0.15)
        self.play(Transform(cells[key_large], bold2), run_time=0.5)
        self.go("s04_08", 0.8)
        self.play(FadeIn(co2, shift=RIGHT * 0.15), run_time=0.5)
        self.reg(co2)
        chk("s04_08 emphasis", [("244%", cells[key_large]), ("cells", VGroup(*[c for k, c in cells.items() if k != key_large])), ("rule_h", rule_h),
                            ("hdr", hdr), ("co2", co2), ("tag", tag6)], m=MIN_GAP + 0.03)
        chk("s04_08 emphasis pair", [("26%", cells[key_small]), ("244%", cells[key_large])])
        chk("s04_08 co", [("co1", co1), ("co2", co2), ("table", table_all), ("tag", tag6), ("src", src_b)])

        # ============================================================ s04_09
        self.cue("s04_09", lead=0.34)       # S7 r2: the card fades in after the s04_08 narration has ended (it ends 0.35 s before s04_09; 0.34 + 0.25 s fade keeps the card >= 4.0 s before the segment ends)
        self.play(FadeIn(card9), run_time=0.25)
        self.reg(cd_t, card=True)
        self.reg(cd_p)
        self.check_safe("s04_09")
        chk("s04_09", [("card", card9), ("co2", co2), ("co1", co1), ("table", table_all), ("tag", tag6), ("src", src_b)])

        self.finish()
        dwell_report(self)
