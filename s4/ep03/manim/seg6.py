"""Segment 6: the proposal network and online distillation (s06_01 .. s06_08).

    python render.py 6 [--draft]

Sources: facts.md 1.4 (Fig. 3, p.4), 4.1 (architecture, quotes p.5), 4.2 (Eq. 12-13, p.5), 3.4 (Eq. 18, p.11),
6.1 (4x256 / 8x1024, 64+64 / 32, p.6), 9.1 (NeRF 64 + 192 = 256, NeRF p.17).  Our numbers are read at run time:
  exp/D/prop_toy.json            (s06_05: max loss with identical points, share of trials with loss > 0, n trials)
  exp/judgement.json             (s06_05 cross-check, s06_07 B.n_samples, s06_08 B.viol_mass_1_early / _final / _steps)
  exp/B_amend/hist_ray.csv       (s06_08: the three histogram snapshots of one ray, seed 0)
  exp/B_amend/meta.json          (n_samples cross-check)
  exp/SPEC.md                    (the "> 50%" requirement of D5 and the 0.02 bar of B.bound_ok)
Computed here (not data): the 128 / 160 / 256 queries (s06_02), the toy histograms of s06_04 (our toy: 20 random points,
8 bins each, Eq. 12-13), the exponent curve of Eq. 18 (s06_06).  A missing input prints MISSING-DATA and draws a pending_box.

Layout conventions: every time is an offset inside its sentence (self.at(sid, offset)); no bare absolute seconds.  Every
on-screen text is registered with dwell_on / dwell_off (self.off_all() before a clear-out) and dwell_report runs at the very end.
"""
import csv
import json
import re
import sys

from common import *  # noqa: F401,F403
from common import _dwell_list  # noqa: F401  (underscore names are not exported by import *)

sys.stdout.reconfigure(encoding="utf-8")

PAPER = "Barron et al., Mip-NeRF 360 · arXiv:2111.12077 · "

# ---- numbers from the paper (facts.md 6.1, p.6) and from NeRF (facts.md 6.1 / 9.1, NeRF p.9 / p.17)
PAPER_PROP_LAYERS, PAPER_PROP_UNITS = 4, 256        # facts 6.1: proposal MLP 4 layers, 256 hidden units
PAPER_NERF_LAYERS, PAPER_NERF_UNITS = 8, 1024       # facts 6.1: NeRF MLP 8 layers, 1024 hidden units
PAPER_PROP_STAGES, PAPER_PROP_N, PAPER_NERF_N = 2, 64, 32   # facts 6.1: two stages of 64, then one stage of 32
NERF_COARSE, NERF_FINE = 64, 192                    # facts 6.1 (NeRF p.17): 64 + 192 = 256 queries per ray
B_EXPONENT = 10                                     # facts 3.4 (Eq. 18): b = 10

TOY_SEED = 57       # found by a seed search: exactly one NeRF bin sticks out above its Eq. 12 bound, by 0.10
TOY_BINS, TOY_POINTS, TOY_SHARED = 8, 20, 16

# ---- layout (frame 14.22 x 8; safe x +-6.4, y -3.04 .. 3.6)
FLOW_Y = 1.9
BOT_Y0, BOT_Y1 = -2.45, -0.5          # the bottom region of s06_01 .. s06_03 (panel, cards, quote card)
BOT_CY = (BOT_Y0 + BOT_Y1) / 2


# ------------------------------------------------------------------ data helpers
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


def xcheck(name, mine, ref, tol=1e-9):
    if mine is None or ref is None:
        print(f"[seg6] check {name}: no reference")
        return
    ok = abs(mine - ref) <= tol * max(1.0, abs(ref))
    print(f"[seg6] check {name}: {'ok' if ok else 'MISMATCH'} (recomputed {mine!r} vs judgement/summary {ref!r})")


def pct0(x):
    return int(np.floor(100.0 * x + 0.5))


def load_data():
    D = {}
    J = _json("judgement.json")
    D["J"] = J
    toy = _json("D/prop_toy.json")
    D["toy"] = toy
    D["meta"] = _json("B_amend/meta.json")
    D["hist"] = _rows("B_amend/hist_ray.csv")
    # ---- D5 numbers (s06_05)
    if toy is not None:
        same, mix = toy["loss_same_points"], toy["loss_16_of_20"]
        D["n_trials"] = int(toy["n_trials"])
        assert len(same) == len(mix) == D["n_trials"], "prop_toy: n_trials != list lengths"
        D["max_same"] = float(max(same))
        D["frac_pos"] = sum(1 for v in mix if v > 0) / len(mix)
        print(f"[seg6] D5: n_trials {D['n_trials']}, max loss (same points) {D['max_same']!r}, "
              f"share loss>0 (16 of 20) {D['frac_pos']!r}")
        if J is not None:
            xcheck("D.prop_toy_same_max_loss", D["max_same"], J["D"]["prop_toy_same_max_loss"], 1e-12)
            xcheck("D.prop_toy_frac_positive_16of20", D["frac_pos"], J["D"]["prop_toy_frac_positive_16of20"])
            # SPEC section 5 D5: "> 50% of trials with L_prop > 0" is the requirement; the judgement says it was missed
            spec = need("SPEC.md")
            req = None
            if spec is not None:
                m = re.search(r"只共用 16/20 點時有 > (\d+)% 的次數", spec.read_text(encoding="utf-8"))
                if m:
                    req = int(m.group(1)) / 100.0
                else:
                    print("MISSING-DATA SPEC.md (D5 requirement '> 50%' not found)")
            D["req"] = req
            if req is not None:
                ok = D["frac_pos"] > req
                print(f"[seg6] D5 requirement {req:.0%}: share {D['frac_pos']:.2%} -> ok={ok} (judgement D.prop_toy_ok={J['D']['prop_toy_ok']})")
                if ok != bool(J["D"]["prop_toy_ok"]):
                    print("MISMATCH prop_toy_ok: recomputed from prop_toy.json and SPEC differs from judgement.json")
                if ok:
                    print("MISMATCH s06_05 narration says the 50% requirement was missed, but the recomputed share passes it")
    # ---- sample counts (s06_07)
    if J is not None:
        ns = J["B"]["n_samples"]
        D["ours_prop"], D["ours_nerf"] = int(ns["prop"]), int(ns["nerf"])
        D["ours_cheap"] = int(ns["iii"]["cheap"])
        print(f"[seg6] ours: proposal {D['ours_prop']} per stage, NeRF {D['ours_nerf']}, iii cheap {D['ours_cheap']}")
        if D["ours_cheap"] != 2 * D["ours_prop"]:
            print(f"MISMATCH n_samples: iii.cheap {D['ours_cheap']} != 2 x prop {D['ours_prop']} (two proposal stages)")
        if D["meta"] is not None:
            m2 = D["meta"]["n_samples"]
            if (m2["prop"], m2["nerf"]) != (D["ours_prop"], D["ours_nerf"]):
                print(f"MISMATCH n_samples: B_amend/meta.json {m2['prop']}/{m2['nerf']} vs judgement {D['ours_prop']}/{D['ours_nerf']}")
        # ---- violation shares (s06_08)
        B = J["B"]
        D["v_early"], D["v_final"] = float(B["viol_mass_1_early"]), float(B["viol_mass_1_final"])
        D["v_steps"] = (int(B["viol_mass_1_steps"]["early"]), int(B["viol_mass_1_steps"]["final"]))
        D["bound_ok"], D["bound_ok_early"] = bool(B["bound_ok"]), bool(B["bound_ok_early"])
        spec = need("SPEC.md")
        bar = None
        if spec is not None:
            m = re.search(r"`B\.bound_ok`\*\*：.*?≤ (0\.\d+)", spec.read_text(encoding="utf-8"))
            if m:
                bar = float(m.group(1))
            else:
                print("MISSING-DATA SPEC.md (B.bound_ok bar '≤ 0.02' not found)")
        D["bar"] = bar
        if bar is not None:
            print(f"[seg6] bar {bar}: early {D['v_early']:.4f} (ok {D['v_early'] <= bar}), final {D['v_final']:.4f} (ok {D['v_final'] <= bar})")
            if (D["v_final"] <= bar) != D["bound_ok"] or (D["v_early"] <= bar) != D["bound_ok_early"]:
                print("MISMATCH bound_ok: recomputed from viol_mass_1 and the bar differs from judgement.json")
            if D["v_final"] <= bar or D["v_early"] <= bar:
                print("MISMATCH s06_08 narration says both shares missed the bar, but one of them passes")
        # ---- how the shares were measured (s06_08 header): rays and seeds are read, never typed
        D["n_rays"] = D["n_seeds"] = None
        mm = D["meta"]
        if mm is not None:
            mr = re.match(r"\s*(\d+)", str(mm.get("viol_rays", "")))
            if mr and isinstance(mm.get("seeds"), list) and mm["seeds"]:
                D["n_rays"], D["n_seeds"] = int(mr.group(1)), len(mm["seeds"])
                print(f"[seg6] viol measurement: {D['n_rays']} rays (B_amend/meta.json viol_rays {mm['viol_rays']!r}), "
                      f"{D['n_seeds']} seeds (B_amend/meta.json seeds {mm['seeds']})")
            else:
                print("MISSING-DATA B_amend/meta.json (viol_rays / seeds not readable): the rays / seeds count stays off the screen")
            spec_t = need("SPEC.md")
            if spec_t is not None and D["n_rays"] is not None:
                ms = re.search(r"在 (\d[\d ]*\d) 條訓練光線", spec_t.read_text(encoding="utf-8"))
                if not ms or int(ms.group(1).replace(" ", "")) != D["n_rays"]:
                    print(f"MISMATCH viol_rays: SPEC says {ms.group(1) if ms else None}, meta.json says {D['n_rays']}")
                else:
                    print(f"[seg6] check viol_rays: ok (SPEC section 3 {ms.group(1)!r} == meta.json {D['n_rays']})")
        vrows = _rows("B_amend/violation.csv")
        if vrows is not None and D["n_seeds"] is not None:
            for key, st_, ref in (("early", D["v_steps"][0], D["v_early"]), ("final", D["v_steps"][1], D["v_final"])):
                vs = [float(r["viol_mass"]) for r in vrows if r["variant"] == "iii" and r["stage_k"] == "1" and int(r["step"]) == st_]
                if len(vs) != D["n_seeds"]:
                    print(f"MISMATCH viol seeds: violation.csv has {len(vs)} rows at step {st_} (iii, stage 1), meta.json has {D['n_seeds']} seeds")
                xcheck(f"viol_mass_1_{key} = 3-seed mean of violation.csv (iii, stage_k 1, step {st_})", sum(vs) / len(vs) if vs else None, ref, 1e-9)
        print(f"[seg6] viol shares: early {D['v_early']!r} -> {pct0(D['v_early'])}% @ step {D['v_steps'][0]}; "
              f"final {D['v_final']!r} -> {pct0(D['v_final'])}% @ step {D['v_steps'][1]}")
    # ---- hist_ray.csv sanity (s06_08)
    if D["hist"] is not None:
        steps = sorted({int(r["step"]) for r in D["hist"]})
        D["steps"] = steps
        for st in steps:
            for wh in ("nerf", "prop0", "prop1"):
                rs = [r for r in D["hist"] if int(r["step"]) == st and r["which"] == wh]
                tot = sum(float(r["w"]) for r in rs)
                print(f"[seg6] hist_ray step {st} {wh}: {len(rs)} bins, sum w = {tot:.6f}")
                if abs(tot - 1.0) > 1e-3:
                    print(f"MISMATCH hist_ray step {st} {wh}: weights sum to {tot}")
        if D.get("v_steps") and not set(D["v_steps"]) <= set(steps):
            print(f"MISMATCH hist_ray steps {steps} do not contain the violation steps {D['v_steps']}")
    return D


# ------------------------------------------------------------------ toy histograms (Eq. 12-13), s06_04
def toy_hist():
    """Our toy: picked toy example (seed searched); NOT the D5 recipe.  20 random points, two histograms of 8 bins with
    random edges, masses = counts / 20; the proposal histogram is built from 16 shared + 4 fresh points."""
    rng = np.random.default_rng(TOY_SEED)
    x = np.clip(rng.normal(0.5, 0.17, TOY_POINTS), 0.02, 0.98)
    fresh = np.clip(rng.normal(0.5, 0.17, TOY_POINTS - TOY_SHARED), 0.02, 0.98)

    def edges():
        while True:
            e = np.sort(rng.uniform(0.06, 0.94, TOY_BINS - 1))
            full = np.concatenate([[0.0], e, [1.0]])
            if np.diff(full).min() >= 0.075:
                return full

    en_, ep_ = edges(), edges()
    xp = np.concatenate([x[:TOY_SHARED], fresh])

    def hist(p, e):
        return np.histogram(p, bins=e)[0] / len(p)

    def bound(e_n, e_p, wp):                       # Eq. 12: sum of proposal masses of the bins that overlap T_i
        return np.array([sum(wp[j] for j in range(TOY_BINS) if e_p[j] < e_n[i + 1] and e_n[i] < e_p[j + 1])
                         for i in range(TOY_BINS)])

    def loss(w, b):                                # Eq. 13
        return float(sum(max(0.0, wi - bi) ** 2 / wi for wi, bi in zip(w, b) if wi > 0))

    w = hist(x, en_)
    wp_same, wp_mix = hist(x, ep_), hist(xp, ep_)
    b_same, b_mix = bound(en_, ep_, wp_same), bound(en_, ep_, wp_mix)
    assert (w <= b_same + 1e-12).all(), "toy: with identical points the bound must be >= the NeRF mass in every bin"
    l_same, l_mix = loss(w, b_same), loss(w, b_mix)
    short = np.maximum(0.0, w - b_mix)
    print(f"[seg6] toy seed {TOY_SEED}: NeRF w {np.round(w, 3).tolist()}; proposal (identical points) bound >= w in all bins, loss {l_same:.3g}")
    print(f"[seg6] toy: proposal (16 of 20 shared) masses {np.round(wp_mix, 3).tolist()}; bound {np.round(b_mix, 3).tolist()}; "
          f"shortfall {np.round(short, 3).tolist()}; loss {l_mix:.4f}")
    if l_same > 1e-9:
        print(f"MISMATCH toy: loss with identical points is {l_same}, expected 0")
    if not (short > 1e-12).any() or l_mix <= 0:
        print("MISMATCH toy: the 16-of-20 toy has no bin above its bound")
    return dict(en=en_, ep=ep_, w=w, wp=wp_mix, bound=b_mix, short=short, loss=l_mix)


def decay_exponent(x, b=B_EXPONENT):
    """Exponent of Eq. 18 (facts 3.4): b x / ((b - 1) x + 1), x = n / N."""
    return b * x / ((b - 1.0) * x + 1.0)


# ------------------------------------------------------------------ small scene helpers
def tx(s, size=FS_LABEL, color=TXT, **kw):
    return en(s, size, color, **kw)


def cell(s_, x, yb, size=FS_LABEL, color=TXT, bold=False, **kw):
    """Text whose left edge is at ``x`` and whose BASELINE is at ``yb``. The baseline of a string is the bottom of its flat-bottomed
    glyphs: the highest glyph bottom among letters / digits that are not g j p q y (round glyphs overshoot
    the baseline by ~1 px and descenders go far below it, so neither is used). Falls back to the bounding-box bottom when the glyph
    count does not match the string."""
    t = tx(s_, size, color, **(dict(weight=BOLD) if bold else {}), **kw)
    chars = [c for c in s_ if not c.isspace()]
    base = None
    if len(chars) == len(t.submobjects):
        bots = [m.get_bottom()[1] for c, m in zip(chars, t.submobjects) if c.isalnum() and c not in "gjpqy"]
        if bots:
            base = max(bots)
    if base is None:
        base = t.get_bottom()[1]
    t.shift(RIGHT * (x - t.get_left()[0]) + UP * (yb - base))
    return t


def inside(where, named, frame, m=MIN_GAP, extra=0.0):
    """Margin of each item to the inner edge of ``frame`` (bounding boxes); prints OVERLAP gap: when below ``m``."""
    for n, mob in named:
        d = min(mob.get_left()[0] - frame.get_left()[0], frame.get_right()[0] - mob.get_right()[0],
                mob.get_bottom()[1] - frame.get_bottom()[1], frame.get_top()[1] - mob.get_top()[1]) - extra
        if d < m - 1e-6:
            print(f"OVERLAP gap: {where}: {n} within {d:.3f} of frame < {m:.2f}")
        else:
            print(f"[layout] margin ok {where}: {n} {d:.3f}")


def card_frame(x0, x1, y0, y1, color=DIM, sw=2):
    r = RoundedRectangle(corner_radius=0.12, width=x1 - x0, height=y1 - y0, stroke_color=color, stroke_width=sw)
    return r.move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])


def mlp_box(cx, cy, w, h, title, sub):
    rect = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=DIM, stroke_width=3).move_to([cx, cy, 0])
    t = tx(title, FS_LABEL, WHITE, weight=BOLD)
    s = tx(sub, FS_SMALL, TXT)
    txt = VGroup(t, s).arrange(DOWN, buff=0.1).move_to([cx, cy, 0])
    return rect, txt


def step_pts(edges_, vals, X, Y):
    pts = []
    for i, v in enumerate(vals):
        pts.append([X(edges_[i]), Y(v), 0])
        pts.append([X(edges_[i + 1]), Y(v), 0])
    return pts


# ------------------------------------------------------------------ the scene
class Seg6(SegScene):
    SEG = 6

    # ---- clock / bookkeeping
    def at(self, sid, off):
        """Wait until ``off`` seconds after sentence ``sid`` started (no wait when already past; says so in the log)."""
        n = int(round((self.rel(sid) + off) * self.fps)) - self.cur_frame()
        if n < -int(0.15 * self.fps):
            print(f"[seg6] behind schedule at {sid}+{off:.2f}: {-n / self.fps:.2f} s")
        self._wait_frames(n)

    def off_all(self):
        """dwell_off every text that is still on (right before a clear-out)."""
        t = self.renderer.time
        for e in _dwell_list(self):
            if e["off"] is None:
                e["off"] = t

    def clear(self, t=0.4):
        self.off_all()
        if self.cur:
            self.play(*[FadeOut(m) for m in self.cur], run_time=t)
        self.cur = []

    def put(self, *mobs):
        for m in mobs:
            self.cur.append(m)

    def construct(self):
        D = load_data()
        self.D = D
        self.cur = []
        self.build_flow()
        self.s1()
        self.s2()
        self.s3()
        self.s4(D)
        self.s5(D)
        self.s6()
        self.s7(D)
        self.s8(D)
        self.finish()
        dwell_report(self)

    # ================================================================== s06_01 .. s06_03: the flow diagram
    def build_flow(self):
        # facts 1.4 / Fig. 3 (p.4): proposal MLP -> w-hat -> resample -> NeRF MLP; L_prop with stop-gradient from the NeRF side
        self.prop_rect, prop_txt = mlp_box(-4.85, FLOW_Y, 2.8, 1.15, "Proposal MLP", "density only")
        self.prop = VGroup(self.prop_rect, prop_txt)
        self.nerf_rect, nerf_txt = mlp_box(4.55, FLOW_Y, 3.5, 1.9, "NeRF MLP", "colour + density")
        self.nerf = VGroup(self.nerf_rect, nerf_txt)
        self.rs_rect = RoundedRectangle(corner_radius=0.1, width=1.9, height=0.62, stroke_color=DIM, stroke_width=2.5).move_to([-0.35, FLOW_Y, 0])
        rs_t = tx("resample", FS_SMALL, TXT).move_to(self.rs_rect)
        self.rs = VGroup(self.rs_rect, rs_t)
        kw = dict(buff=0, color=DIM, stroke_width=4, tip_length=0.2, max_tip_length_to_length_ratio=0.5)
        self.arrow1 = Arrow([self.prop_rect.get_right()[0], FLOW_Y, 0], [self.rs_rect.get_left()[0], FLOW_Y, 0], **kw)
        self.arrow2 = Arrow([self.rs_rect.get_right()[0], FLOW_Y, 0], [self.nerf_rect.get_left()[0], FLOW_Y, 0], **kw)
        self.what = MathTex(r"\hat{w}", font_size=40, color=TXT).move_to([(self.arrow1.get_left()[0] + self.arrow1.get_right()[0]) / 2, FLOW_Y + 0.5, 0])
        # the dashed supervision path: NeRF box bottom -> down -> left -> up into the proposal box (stop-gradient: NeRF leads)
        ylow = 0.62
        px_n, px_p = self.nerf_rect.get_center()[0], self.prop_rect.get_center()[0]
        yb_n, yb_p = self.nerf_rect.get_bottom()[1], self.prop_rect.get_bottom()[1]
        tipc = [px_p, yb_p - 0.14, 0]
        dk = dict(color=DIM, stroke_width=3, dash_length=0.12)
        self.loss_path = VGroup(DashedLine([px_n, yb_n, 0], [px_n, ylow, 0], **dk),
                                DashedLine([px_n, ylow, 0], [px_p, ylow, 0], **dk),
                                DashedLine([px_p, ylow, 0], [px_p, tipc[1] - 0.07, 0], **dk))
        self.loss_tip = Triangle(fill_color=DIM, fill_opacity=1, stroke_width=0).scale(0.13).move_to(tipc)
        self.loss_lab = VGroup(MathTex(r"\mathcal{L}_{\mathrm{prop}}", font_size=34), tx("· stop-gradient", FS_SMALL, TXT)).arrange(RIGHT, buff=0.2)
        self.loss_lab.move_to([(px_n + px_p) / 2, ylow - 0.45, 0])
        self.loss_all = VGroup(self.loss_path, self.loss_tip, self.loss_lab)
        # layers panel (own tag, Paper p.6): s06_01
        self.pan_frame = card_frame(-4.5, 4.5, BOT_Y0, BOT_Y1)
        n1 = tx("Proposal MLP", FS_LABEL, WHITE, weight=BOLD)
        v1 = tx(f"{PAPER_PROP_LAYERS} layers × {PAPER_PROP_UNITS} units", FS_LABEL, TXT)
        n2 = tx("NeRF MLP", FS_LABEL, WHITE, weight=BOLD)
        v2 = tx(f"{PAPER_NERF_LAYERS} layers × {PAPER_NERF_UNITS} units", FS_LABEL, TXT)
        put_left(n1, -4.15, -1.1)
        put_left(v1, -1.2, -1.1)
        put_left(n2, -4.15, -1.85)
        put_left(v2, -1.2, -1.85)
        self.pan_txt = VGroup(n1, v1, n2, v2)
        self.pan_tag = pill_on_frame(pill("Paper", "p.6"), self.pan_frame, UP, LEFT, inset=0.25)
        self.panel = VGroup(self.pan_frame, self.pan_txt, self.pan_tag)
        self.tagA = kind_tag("Redrawn from", "Fig. 3, p.4")
        self.src1 = source_tag(PAPER + "p.4–6")
        # s06_02 cards
        qs = PAPER_PROP_STAGES * PAPER_PROP_N
        qt = qs + PAPER_NERF_N
        qn = NERF_COARSE + NERF_FINE
        for name, got, want in (("128 small", qs, 128), ("160 total", qt, 160), ("256 NeRF", qn, 256)):
            if got != want:
                print(f"MISMATCH {name}: computed {got} != facts {want}")
        print(f"[seg6] queries: {PAPER_PROP_STAGES} x {PAPER_PROP_N} = {qs} small, + {PAPER_NERF_N} big = {qt}; NeRF {NERF_COARSE} + {NERF_FINE} = {qn}")
        self.cardL = card_frame(-6.3, -0.15, BOT_Y0, BOT_Y1)
        cl_title = tx("Mip-NeRF 360: queries / ray", FS_LABEL, WHITE, weight=BOLD)
        a_s, b_s, c_s = f"{qs} small", f"+ {PAPER_NERF_N} big", f"= {qt}"
        full = f"{a_s} {b_s} {c_s}"
        cl_main = tx(full, FS_LABEL, TXT, disable_ligatures=True)
        assert len(cl_main) == len(full), "glyph count != character count in the 128 + 32 = 160 line"
        i2 = len(a_s) + 1 + len(b_s) + 1
        self.pa, self.pb, self.pc = cl_main[:len(a_s)], cl_main[len(a_s) + 1:len(a_s) + 1 + len(b_s)], cl_main[i2:]
        cl_sub = tx(f"{PAPER_PROP_STAGES} × {PAPER_PROP_N} + {PAPER_NERF_N} (p.6)", FS_SMALL, DIM)
        for m, y in ((cl_title, -1.05), (cl_main, -1.55), (cl_sub, -2.05)):
            put_left(m, -5.95, y)
        self.cl_tag = pill_on_frame(pill("Computed"), self.cardL, UP, RIGHT, inset=0.2)
        self.cl_txt = VGroup(cl_title, cl_main, cl_sub)
        self.cardL_all = VGroup(self.cardL, self.cl_txt, self.cl_tag)
        self.cardR = card_frame(0.15, 6.3, BOT_Y0, BOT_Y1)
        cr_title = tx("NeRF (ep02)", FS_LABEL, WHITE, weight=BOLD)
        cr_main = tx(f"{NERF_COARSE} + {NERF_FINE} = {qn} big", FS_LABEL, TXT)
        cr_sub = tx("NeRF p.9, p.17", FS_SMALL, DIM)
        for m, y in ((cr_title, -1.05), (cr_main, -1.55), (cr_sub, -2.05)):
            put_left(m, 0.5, y)
        self.cr_tag = pill_on_frame(pill("Computed"), self.cardR, UP, RIGHT, inset=0.2)
        self.cr_txt = VGroup(cr_title, cr_main, cr_sub)
        self.cardR_all = VGroup(self.cardR, self.cr_txt, self.cr_tag)
        # s06_03: "no photo loss" marker + quote card
        cam = camera_icon(0.5, TXT)
        ncross = VGroup(Line(cam.get_corner(UL) + [-0.06, 0.06, 0], cam.get_corner(DR) + [0.06, -0.06, 0], color=WHITE, stroke_width=4),
                        Line(cam.get_corner(DL) + [-0.06, -0.06, 0], cam.get_corner(UR) + [0.06, 0.06, 0], color=WHITE, stroke_width=4))
        cam_g = VGroup(cam, ncross)
        nop = tx("no photo loss", FS_LABEL, WHITE, weight=BOLD)
        self.marker = VGroup(cam_g, nop).arrange(RIGHT, buff=0.3)
        put_left(self.marker, SAFE_LEFT, 3.05)
        self.qframe = card_frame(-4.4, 4.4, BOT_Y0, BOT_Y1)
        ql = [tx('"Both MLPs are initialized randomly', FS_LABEL, TXT), tx('and trained jointly, ... a kind of', FS_LABEL, TXT),
              tx("'online distillation'\"", FS_LABEL, DIM)]
        self.q = VGroup(*ql).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        put_left(self.q, -3.9, BOT_CY - 0.05)
        self.q_tag = pill_on_frame(pill("Paper", "p.5"), self.qframe, UP, LEFT, inset=0.25)
        self.qcard = VGroup(self.qframe, self.q, self.q_tag)

        # ---- layout checks of the flow (nothing is drawn yet)
        inside("flow prop", [("prop txt", prop_txt)], self.prop_rect)
        inside("flow nerf", [("nerf txt", nerf_txt)], self.nerf_rect)
        inside("flow rs", [("resample", rs_t)], self.rs_rect)
        chk("flow what", [("what", self.what), ("arrow1", self.arrow1)])
        chk("flow what boxes", [("what", self.what), ("prop", self.prop), ("rs", self.rs)])
        chk("flow loss", [("label", self.loss_lab), ("path", self.loss_path)])
        chk("flow loss boxes", [("label", self.loss_lab), ("nerf", self.nerf), ("prop", self.prop), ("rs", self.rs)])
        chk("flow path vs rs", [("rs", self.rs), ("path", self.loss_path)])
        chk("flow tag", [("tagA", self.tagA), ("nerf", self.nerf), ("marker", self.marker), ("src", self.src1)])
        inside("panel", [("txt", self.pan_txt)], self.pan_frame)
        chk("panel", [("tag", self.pan_tag), ("txt", self.pan_txt), ("loss label", self.loss_lab), ("src", self.src1)])
        inside("cardL", [("txt", self.cl_txt)], self.cardL)
        inside("cardR", [("txt", self.cr_txt)], self.cardR)
        chk("cards", [("L tag", self.cl_tag), ("L txt", self.cl_txt), ("R tag", self.cr_tag), ("R txt", self.cr_txt),
                      ("loss label", self.loss_lab), ("src", self.src1)])
        chk("cards frames", [("L frame", self.cardL), ("R frame", self.cardR)])
        inside("quote", [("quote", self.q)], self.qframe)
        chk("quote", [("quote", self.q), ("tag", self.q_tag), ("loss label", self.loss_lab), ("src", self.src1)])
        chk("marker", [("marker", self.marker), ("prop", self.prop), ("tagA", self.tagA)])

    def s1(self):
        sid = "s06_01"
        self.cue(sid)
        self.play(FadeIn(self.prop), FadeIn(self.tagA), FadeIn(self.src1), run_time=0.6)
        dwell_on(self, self.prop)
        self.put(self.prop, self.tagA, self.src1)
        self.at(sid, 1.0)
        flow = [GrowArrow(self.arrow1), FadeIn(self.what), FadeIn(self.rs), GrowArrow(self.arrow2), FadeIn(self.nerf)]
        self.play(LaggedStart(*flow, lag_ratio=0.3), run_time=1.4)
        for m in (self.what, self.rs, self.nerf):
            dwell_on(self, m)
        self.put(self.arrow1, self.what, self.rs, self.arrow2, self.nerf)
        self.at(sid, 2.5)
        self.play(FadeIn(self.loss_path), FadeIn(self.loss_tip), FadeIn(self.loss_lab), run_time=0.7)
        dwell_on(self, self.loss_lab)
        self.put(self.loss_all)
        self.at(sid, 3.2)       # the layers panel needs >= 4 s (card) before s06_02 clears it
        self.play(FadeIn(self.panel), run_time=0.6)
        dwell_on(self, self.pan_txt)
        self.put(self.panel)
        self.at(sid, 6.4)
        self.play(self.prop_rect.animate.set_stroke(WHITE, 4), run_time=0.4)

    def s2(self):
        sid = "s06_02"
        self.cue(sid)
        dwell_off(self, self.pan_txt)
        self.cur = [m for m in self.cur if m is not self.panel]
        self.play(FadeOut(self.panel), self.prop_rect.animate.set_stroke(DIM, 3), run_time=0.4)
        self.at(sid, 0.5)
        self.play(FadeIn(self.cardL_all), run_time=0.6)
        dwell_on(self, self.cl_txt, card=True)
        self.put(self.cardL_all)
        self.at(sid, 1.5)
        self.pa.set_color(WHITE)      # (not an animation: the part is highlighted while the narration says "twice with 64")
        self.play(FadeIn(self.cardR_all), run_time=0.6)
        dwell_on(self, self.cr_txt, card=True)
        self.put(self.cardR_all)
        self.at(sid, 3.6)
        self.play(self.pa.animate.set_color(TXT), self.pb.animate.set_color(WHITE), run_time=0.4)
        self.at(sid, 5.6)
        self.play(self.pb.animate.set_color(TXT), self.pc.animate.set_color(WHITE), run_time=0.4)

    def s3(self):
        sid = "s06_03"
        self.cue(sid)
        dwell_off(self, self.cl_txt)
        dwell_off(self, self.cr_txt)
        self.cur = [m for m in self.cur if m not in (self.cardL_all, self.cardR_all)]
        self.play(FadeOut(self.cardL_all), FadeOut(self.cardR_all), run_time=0.4)
        self.at(sid, 0.5)
        self.play(FadeIn(self.marker), run_time=0.5)
        dwell_on(self, self.marker)
        self.put(self.marker)
        self.at(sid, 2.2)
        self.play(self.loss_path.animate.set_color(WHITE), self.loss_tip.animate.set_color(WHITE), run_time=0.5)
        self.at(sid, 2.7)
        self.play(FadeIn(self.qcard), run_time=0.6)
        dwell_on(self, self.q, card=True)
        self.put(self.qcard)
        self.at(sid, 6.0)
        self.play(self.q[2].animate.set_color(WHITE), run_time=0.4)
        self.at(sid, self.span(sid) - 0.35)  # clear so that it ends right before s06_04 starts (the quote card keeps >= 4 s)
        self.clear(0.3)

    # ================================================================== s06_04: toy histograms + Eq. 12-13
    def s4(self, D):
        sid = "s06_04"
        self.cue(sid)
        T = toy_hist()
        self.toy = T
        PX0, PX1 = -5.7, -1.0
        X = lambda t: PX0 + (PX1 - PX0) * t
        top = max(T["wp"].max(), T["w"].max(), T["bound"].max())
        SC = 1.15 / top
        base_t, base_b = 1.15, -0.95
        frame = card_frame(-6.3, -0.1, -2.5, 3.2)
        ftag = pill_on_frame(pill("Illustration", "after Eq. 12–13, p.5"), frame, UP, RIGHT, inset=0.25)
        ax_t = Line([PX0 - 0.1, base_t, 0], [PX1 + 0.1, base_t, 0], color=DIM, stroke_width=2.5)
        ax_b = Line([PX0 - 0.1, base_b, 0], [PX1 + 0.1, base_b, 0], color=DIM, stroke_width=2.5)

        def bars(edges_, vals, base, col, op):
            g = VGroup()
            for i, v in enumerate(vals):
                if v <= 0:
                    continue
                r = Rectangle(width=X(edges_[i + 1]) - X(edges_[i]), height=v * SC)
                r.set_stroke(col, 2).set_fill(col, op).move_to([(X(edges_[i]) + X(edges_[i + 1])) / 2, base + v * SC / 2, 0])
                g.add(r)
            return g

        pbars = bars(T["ep"], T["wp"], base_t, GREY_B, 0.35)
        wbars = bars(T["en"], T["w"], base_b, WEIGHT_C, 0.55)
        ceil_pts = step_pts(T["en"], T["bound"], X, lambda b: base_b + b * SC)
        ceiling = VMobject(stroke_color=GREY_B, stroke_width=3).set_points_as_corners(ceil_pts)
        k = int(np.argmax(T["short"]))
        sx0, sx1 = X(T["en"][k]), X(T["en"][k + 1])
        sy0, sy1 = base_b + T["bound"][k] * SC, base_b + T["w"][k] * SC
        sh = Rectangle(width=sx1 - sx0, height=sy1 - sy0, stroke_color=WHITE, stroke_width=3, fill_color=WHITE, fill_opacity=0.3)
        sh.move_to([(sx0 + sx1) / 2, (sy0 + sy1) / 2, 0])
        sh.set_z_index(5)
        t1 = VGroup(tx("proposal", FS_LABEL, TXT), MathTex(r"\hat w", font_size=34, color=TXT)).arrange(RIGHT, buff=0.15)
        t2 = VGroup(tx("NeRF", FS_LABEL, TXT), MathTex(r"w", font_size=34, color=WEIGHT_C)).arrange(RIGHT, buff=0.15)
        put_left(t1, PX0 - 0.1, 2.65)
        put_left(t2, PX0 - 0.1, 0.6)
        # "bound" is written on the stair line itself (above its highest step); Eq. 12 is the paper card on the right
        kb = int(np.argmax(T["bound"]))
        blabel = tx("bound", FS_SMALL, TXT)
        blabel.move_to([(X(T["en"][kb]) + X(T["en"][kb + 1])) / 2, base_b + T["bound"][kb] * SC + 0.13 + blabel.height / 2, 0])
        # legend swatch: the white "w above the bound" block over the same yellow bar it sits on in the plot
        sw_bar = Rectangle(width=0.45, height=0.22, stroke_color=WEIGHT_C, stroke_width=2, fill_color=WEIGHT_C, fill_opacity=0.55)
        sw_top = Rectangle(width=0.45, height=0.22, stroke_color=WHITE, stroke_width=3, fill_color=WHITE, fill_opacity=0.3)
        sw_top.set_z_index(5)
        sw = VGroup(sw_bar, sw_top)
        lg2 = VGroup(sw, tx("w above bound", FS_SMALL, TXT)).arrange(RIGHT, buff=0.2)
        put_left(lg2, PX0 - 0.1, -1.5)
        note = tx("picked toy example · 8 bins: our choice", FS_SMALL, DIM)
        put_left(note, PX0 - 0.1, -2.05)
        src = source_tag(PAPER + "p.5")
        # right: Eq. 12 and Eq. 13 (Paper, p.5)
        eframe = card_frame(0.2, 6.3, -1.1, 3.2)
        etag = pill_on_frame(pill("Paper", "Eq. 12–13, p.5"), eframe, UP, LEFT, inset=0.25)
        eq12 = MathTex(r"\mathrm{bound}(\hat t,\hat w,T)=\sum_{j:\,T\cap\hat T_j\neq\emptyset}\hat w_j", font_size=32)
        eq13a = MathTex(r"\mathcal{L}_{\mathrm{prop}}=\sum_i\frac{1}{w_i}", font_size=32)
        eq13b = MathTex(r"\max\!\big(0,\;w_i-\mathrm{bound}(\hat t,\hat w,T_i)\big)^{2}", font_size=32)
        eqs = VGroup(eq12, eq13a, eq13b)
        for e in eqs:
            if e.width > 5.5:
                e.scale_to_fit_width(5.5)
        cx = 3.25
        eq12.move_to([cx, 2.0, 0])
        eq13a.move_to([cx, 1.05, 0])
        eq13a.shift(LEFT * (eq13a.get_left()[0] - (0.55)))
        eq13b.move_to([0.55 + eq13b.width / 2 + 0.6, 0.2, 0])
        brace = Brace(eq13b, DOWN, buff=0.17, color=TXT)
        blab = tx("only penalises under-estimates", FS_SMALL, TXT).next_to(brace, DOWN, buff=0.18)
        print(f"[seg6] eq widths: eq12 {eq12.width:.2f}, eq13a {eq13a.width:.2f}, eq13b {eq13b.width:.2f}; blab x[{blab.get_left()[0]:.2f},{blab.get_right()[0]:.2f}]")
        # ---- layout checks
        inside("s4 plot frame", [("t1", t1), ("t2", t2), ("blabel", blabel), ("lg2", lg2), ("note", note), ("pbars", pbars), ("wbars", wbars),
                                 ("ax_t", ax_t), ("ax_b", ax_b)], frame)
        inside("s4 eq frame", [("eq12", eq12), ("eq13a", eq13a), ("eq13b", eq13b), ("blab", blab), ("brace", brace)], eframe)
        chk("s4 titles", [("t1", t1), ("pbars", pbars), ("ftag", ftag), ("t2", t2), ("wbars", wbars)])
        chk("s4 ceiling", [("t2", t2), ("ceiling", ceiling)])
        chk("s4 bound label", [("blabel", blabel), ("t2", t2), ("ceiling", ceiling), ("ax_t", ax_t)])
        chk("s4 ceiling axis", [("ceiling", ceiling), ("ax_b", ax_b)], m=0.0,
            allow="the bound is 0 in the two empty left bins, so the step line lies on the axis there by definition")
        chk("s4 titles-axes", [("t1", t1), ("t2", t2), ("ax_t", ax_t), ("ax_b", ax_b)])
        chk("s4 bars-bars", [("pbars", pbars), ("t2", t2), ("ax_b", ax_b)])
        chk("s4 legend", [("lg2", lg2), ("note", note), ("src", src), ("wbars", wbars)])
        chk("s4 legend axis", [("lg2", lg2), ("ax_b", ax_b)])
        chk("s4 eq", [("eq12", eq12), ("eq13a", eq13a), ("eq13b", eq13b), ("brace", brace), ("blab", blab), ("etag", etag)])
        chk("s4 tags", [("etag", etag), ("ftag", ftag), ("t1", t1)])
        # ---- timeline (the equations come in early: they must stay >= 4 s)
        self.at(sid, 0.1)
        self.play(FadeIn(frame), FadeIn(ftag), FadeIn(ax_t), FadeIn(ax_b), FadeIn(pbars), FadeIn(wbars), FadeIn(src), run_time=0.4)
        self.put(frame, ftag, ax_t, ax_b, pbars, wbars, src)
        self.at(sid, 0.5)        # the equations are cards (>= 4 s) and s06_05 clears them: they come in first
        # S7 round 2: the whole s06_04 build is ~0.3 s tighter so "only penalises under-estimates" is fully in by 2.15 s
        # (narration says "underestimates" at ~1.2 s in; was complete at 2.9 s)
        self.play(FadeIn(eframe), FadeIn(etag), FadeIn(eq12), FadeIn(eq13a), FadeIn(eq13b), run_time=0.4)
        for m in (eq12, eq13a, eq13b):
            dwell_on(self, m, card=True)
        self.put(eframe, etag, eq12, eq13a, eq13b)
        self.at(sid, 0.95)
        self.play(FadeIn(t1), FadeIn(t2), FadeIn(note), run_time=0.4)
        for m in (t1, t2, note):
            dwell_on(self, m)
        self.put(t1, t2, note)
        self.at(sid, 1.35)
        self.play(Create(ceiling), FadeIn(blabel), run_time=0.4)
        dwell_on(self, blabel)
        self.put(ceiling, blabel)
        self.at(sid, 1.8)        # "only penalises under-estimates": full at 2.15 s = 26.08 s (narration "underestimates" 25.15 s)
        self.play(FadeIn(brace), FadeIn(blab), run_time=0.35)
        dwell_on(self, blab, words=4)       # the shown time is the check: >= 3 s asked for this phrase
        self.put(brace, blab)
        self.at(sid, 2.25)
        self.play(FadeIn(sh), FadeIn(lg2), run_time=0.4)
        dwell_on(self, lg2)
        self.put(sh, lg2)

    # ================================================================== s06_05: D5 result card
    def s5(self, D):
        sid = "s06_05"
        self.cue(sid)
        self.clear(0.4)
        frame = card_frame(-5.8, 5.8, -2.5, 2.6)
        ftag = pill_on_frame(pill("Computed"), frame, UP, LEFT, inset=0.3)
        src = source_tag(PAPER + "p.5, p.13")
        if D.get("max_same") is None or D.get("frac_pos") is None:
            pb = pending_box(10.0, 3.0, "DATA PENDING: D/prop_toy.json")
            self.at(sid, 0.5)
            self.play(FadeIn(pb), FadeIn(src), run_time=0.5)
            self.put(pb, src)
            return
        n = D["n_trials"]
        mx = f"{D['max_same']:.1e}"
        fp = f"{pct0(D['frac_pos'])}%"
        rowA = tx(f"same points → max loss {mx} over {n} trials", FS_LABEL, TXT, t2c={mx: WHITE})
        rowB = tx(f"16 of 20 shared → loss > 0 in {fp} of trials", FS_LABEL, TXT, t2c={fp: WHITE})
        put_left(rowA, -5.2, 1.55)
        zero = tx("≈ 0 (rounding)", FS_SMALL, DIM)
        put_left(zero, rowA.get_right()[0] + 0.35, 1.55)
        put_left(rowB, -5.2, 0.45)
        TW, TH, TY = 8.4, 0.62, -0.7
        track = Rectangle(width=TW, height=TH, stroke_color=DIM, stroke_width=2).move_to([0, TY, 0])
        fw = TW * D["frac_pos"]
        fill = Rectangle(width=fw, height=TH - 0.0, stroke_width=0, fill_color=GREY_B, fill_opacity=0.8)
        fill.move_to([-TW / 2 + fw / 2, TY, 0])
        lab26 = tx(fp, FS_LABEL, WHITE, weight=BOLD)
        put_left(lab26, -TW / 2 + fw + 0.25, TY)
        req = D.get("req", 0.5)
        xr = -TW / 2 + TW * req
        thr = DashedLine([xr, TY + TH / 2 + 0.2, 0], [xr, TY - TH / 2 - 0.2, 0], color=WHITE, stroke_width=3, dash_length=0.1)
        thr_lab = tx(f"our requirement: > {pct0(req)}%", FS_LABEL, TXT)
        thr_lab.move_to([xr, TY - TH / 2 - 0.2 - 0.15 - thr_lab.height / 2 - 0.0, 0])
        e0 = tx("0%", FS_SMALL, DIM).move_to([-TW / 2, TY - TH / 2 - 0.16 - 0.1, 0])
        e1 = tx("100%", FS_SMALL, DIM).move_to([TW / 2, TY - TH / 2 - 0.16 - 0.1, 0])
        ends = VGroup(e0, e1)
        note = tx("8 bins per histogram: our choice", FS_SMALL, DIM)
        put_left(note, -5.2, -2.1)
        # ---- layout checks
        inside("s5 frame", [("zero", zero), ("rowA", rowA), ("rowB", rowB), ("track", track), ("thr_lab", thr_lab), ("ends", ends), ("note", note)], frame)
        chk("s5 rows", [("zero", zero), ("rowA", rowA), ("rowB", rowB), ("ftag", ftag), ("track", track), ("note", note)])
        chk("s5 label", [("lab26", lab26), ("thr", thr), ("rowB", rowB)])
        chk("s5 label track", [("lab26", lab26), ("track", track)])
        chk("s5 axis", [("thr_lab", thr_lab), ("ends", ends), ("track", track), ("note", note), ("src", src)])
        chk("s5 axis thr", [("thr_lab", thr_lab), ("thr", thr), ("ends", ends), ("note", note)])
        chk("s5 frame-src", [("frame", frame), ("src", src)])
        # ---- timeline
        self.at(sid, 0.5)
        self.play(FadeIn(frame), FadeIn(ftag), FadeIn(src), FadeIn(rowA, shift=RIGHT * 0.2), run_time=0.6)
        dwell_on(self, rowA)
        self.put(frame, ftag, src, rowA)
        self.at(sid, 1.5)
        self.play(FadeIn(note), run_time=0.4)
        dwell_on(self, note)
        self.put(note)
        self.at(sid, 3.3)                     # the narration says "zero" at about +3.8 s
        self.play(FadeIn(zero), run_time=0.4)
        dwell_on(self, zero)
        self.put(zero)
        self.at(sid, 4.0)
        self.play(FadeIn(rowB, shift=RIGHT * 0.2), run_time=0.5)
        dwell_on(self, rowB)
        self.put(rowB)
        self.at(sid, 5.5)
        self.play(FadeIn(track), FadeIn(ends), run_time=0.5)
        dwell_on(self, ends)
        self.put(track, ends)
        self.at(sid, 6.3)
        self.play(GrowFromEdge(fill, LEFT), run_time=0.7)
        self.play(FadeIn(lab26), run_time=0.3)
        dwell_on(self, lab26)
        self.put(fill, lab26)
        self.at(sid, 7.4)
        self.play(FadeIn(thr), FadeIn(thr_lab), run_time=0.5)
        dwell_on(self, thr_lab)
        self.put(thr, thr_lab)
        self.at(sid, 9.4)
        self.play(thr_lab.animate.set_color(WHITE), run_time=0.4)

    # ================================================================== s06_06: annealing card
    def s6(self):
        sid = "s06_06"
        self.cue(sid)
        self.clear(0.4)
        # left: the Paper card (Eq. 18, p.11)
        lf = card_frame(-6.3, -0.1, -0.6, 2.5)
        ltag = pill_on_frame(pill("Paper", "p.11"), lf, UP, LEFT, inset=0.25)
        head = tx("annealing", FS_LABEL, WHITE, weight=BOLD)
        eq18 = MathTex(r"\hat{w}_n\propto\hat{w}^{\frac{b\,n/N}{(b-1)\,n/N+1}}", font_size=56)
        l2 = tx(f"(Eq. 18, b = {B_EXPONENT})", FS_LABEL, TXT)
        put_left(head, -5.9, 1.95)
        eq18.move_to([-3.2, 0.95, 0])
        put_left(l2, -5.9, -0.1)
        # right: the exponent curve (Computed from Eq. 18)
        rf = card_frame(0.3, 6.3, -2.0, 2.5)
        rtag = pill_on_frame(pill("Computed", "from Eq. 18"), rf, UP, RIGHT, inset=0.25)
        PX0, PX1, PY0, PY1 = 1.5, 5.6, -0.95, 1.25
        gx = lambda x: PX0 + (PX1 - PX0) * x
        gy = lambda v: PY0 + (PY1 - PY0) * v
        ax_x = Line([PX0, PY0, 0], [PX1 + 0.1, PY0, 0], color=DIM, stroke_width=2.5)
        ax_y = Line([PX0, PY0, 0], [PX0, PY1 + 0.1, 0], color=DIM, stroke_width=2.5)
        ytit = tx("exponent", FS_SMALL, TXT)
        put_left(ytit, PX0 - 0.05, PY1 + 0.45)
        ticks = VGroup(tx("0", FS_SMALL, DIM).move_to([PX0, PY0 - 0.3, 0]), tx("1", FS_SMALL, DIM).move_to([PX1, PY0 - 0.3, 0]))
        xl = tx("training (n/N)", FS_SMALL, DIM).move_to([(PX0 + PX1) / 2 + 0.2, PY0 - 0.62, 0])
        xs = np.linspace(0, 1, 61)
        pts = [[gx(x), gy(decay_exponent(x)), 0] for x in xs]
        curve = VMobject(stroke_color=GREY_B, stroke_width=4).set_points_as_corners(pts)
        # facts 3.4 (own calculation, 6 decimals): e(0.01) = 0.091743, e(0.1) = 0.526316, e(0.5) = 0.909091, e(1) = 1
        for x, want in ((0.01, 0.091743), (0.1, 0.526316), (0.5, 0.909091), (1.0, 1.0)):
            got = decay_exponent(x)
            if abs(round(got, 6) - want) > 1e-9:
                print(f"MISMATCH Eq. 18 exponent at {x}: computed {got:.6f} != facts {want}")
            else:
                print(f"[seg6] Eq. 18 exponent at n/N = {x}: {got:.6f} (facts 3.4: {want})")

        def wlabel(first, last):      # "exponent 0: w-hat flattened" (facts 3.4: exponent 0 -> flat, exponent 1 -> w-hat as is)
            return VGroup(tx(first, FS_SMALL, TXT), MathTex(r"\hat w", font_size=28, color=TXT), tx(last, FS_SMALL, TXT)).arrange(RIGHT, buff=0.12)
        flat = wlabel("exponent 0:", "flattened")
        flat.move_to([2.05 + flat.width / 2, -0.52, 0])
        sharp = wlabel("exponent 1:", "as is")
        sharp.move_to([PX1 + 0.1 - sharp.width / 2, 0.45, 0])
        src = source_tag(PAPER + "p.11")
        # ---- layout checks
        inside("s6 left", [("head", head), ("eq18", eq18), ("l2", l2)], lf)
        inside("s6 right", [("ytit", ytit), ("ticks", ticks), ("xl", xl), ("axes", VGroup(ax_x, ax_y)), ("curve", curve), ("flat", flat), ("sharp", sharp)], rf)
        chk("s6 left", [("head", head), ("eq18", eq18), ("l2", l2), ("ltag", ltag)])
        chk("s6 labels", [("ytit", ytit), ("ticks", ticks), ("xl", xl), ("flat", flat), ("sharp", sharp), ("rtag", rtag)])
        chk("s6 curve", [("curve", curve), ("flat", flat), ("sharp", sharp), ("ytit", ytit), ("rtag", rtag)])
        chk("s6 curve-ticks", [("curve", curve), ("ticks", ticks), ("xl", xl)])
        chk("s6 axes", [("flat", flat), ("sharp", sharp), ("axes", VGroup(ax_x, ax_y))])
        chk("s6 src", [("rf", rf), ("src", src), ("lf", lf)])
        # ---- timeline
        self.at(sid, 0.4)
        self.play(FadeIn(lf), FadeIn(ltag), FadeIn(head), FadeIn(eq18), FadeIn(l2), FadeIn(src), run_time=0.5)
        for m in (head, eq18, l2):
            dwell_on(self, m)
        self.put(lf, ltag, head, eq18, l2, src)
        self.at(sid, 0.8)
        self.play(FadeIn(rf), FadeIn(rtag), FadeIn(ax_x), FadeIn(ax_y), FadeIn(ticks), FadeIn(ytit), FadeIn(xl), run_time=0.4)
        for m in (ticks, ytit, xl):
            dwell_on(self, m)
        self.put(rf, rtag, ax_x, ax_y, ticks, ytit, xl)
        self.at(sid, 1.15)
        # the curve starts right after the axes; the "exponent 0" label joins 0.2 s later, once the curve's start is on screen
        self.play(Create(curve, run_time=0.9), Succession(Wait(0.2), FadeIn(flat, run_time=0.3)))
        dwell_on(self, flat)
        self.put(curve, flat)
        self.at(sid, 3.0)        # S7 round 2: full at ~44.18 s, after "early in training" (43.10-43.66 s)
        self.play(FadeIn(sharp), run_time=0.4)
        dwell_on(self, sharp)
        self.put(sharp)

    # ================================================================== s06_07: our scaled-down version
    def s7(self, D):
        sid = "s06_07"
        self.cue(sid)
        self.clear(0.4)
        fr = card_frame(-6.0, 6.0, -2.3, 2.4)
        ftag = pill_on_frame(pill("Our experiment"), fr, UP, RIGHT, inset=0.3)
        src = source_tag(PAPER + "p.6")
        if D.get("ours_prop") is None:
            pb = pending_box(10.0, 3.0, "DATA PENDING: judgement.json B.n_samples")
            self.at(sid, 0.5)
            self.play(FadeIn(pb), FadeIn(src), run_time=0.5)
            self.put(pb, src)
            return
        op, on = D["ours_prop"], D["ours_nerf"]
        XL, XP, XO = -5.7, -2.3, 2.6
        Y = [1.7, 1.0, 0.3, -1.25]          # baselines (the sample-count note sits between rows 2 and 3)
        h_p = cell("Paper (p.6)", XP, Y[0], bold=True, color=WHITE)
        h_o = cell("Ours", XO, Y[0], bold=True, color=WHITE)
        hdr = VGroup(h_p, h_o)
        r1 = [cell("proposal samples", XL, Y[1]), cell(f"{PAPER_PROP_N} + {PAPER_PROP_N}", XP, Y[1]), cell(f"{op} + {op}", XO, Y[1], bold=True, color=WHITE)]
        r2 = [cell("NeRF samples", XL, Y[2]), cell(f"{PAPER_NERF_N}", XP, Y[2]), cell(f"{on}", XO, Y[2], bold=True, color=WHITE)]
        r3 = [cell("proposal field", XL, Y[3]), cell('"the proposal MLP" (p.6)', XP, Y[3]),
              VGroup(cell("one, shared", XO, Y[3], bold=True, color=WHITE), cell("by both stages", XO, Y[3] - 0.5, bold=True, color=WHITE))]
        rows = [VGroup(*r) for r in (r1, r2, r3)]
        choice = cell("sample counts: our choice, not the paper's", XL, -0.4, size=FS_SMALL, bold=True, color=WHITE)
        # ---- layout checks
        inside("s7", [("hdr", hdr), ("r1", rows[0]), ("r2", rows[1]), ("r3", rows[2]), ("choice", choice)], fr)
        chk("s7", [("hdr", hdr), ("r1", rows[0]), ("r2", rows[1]), ("r3", rows[2]), ("choice", choice), ("ftag", ftag)])
        chk("s7 cols", [("r1 paper", r1[1]), ("r1 ours", r1[2]), ("r1 label", r1[0]), ("r3 label", r3[0]), ("r3 paper", r3[1]), ("r3 ours", r3[2]),
                        ("r2 label", r2[0]), ("r2 paper", r2[1]), ("r2 ours", r2[2])])
        chk("s7 src", [("frame", fr), ("src", src)])
        # ---- timeline (the proposal-field row comes in with the sample rows: it must stay >= 4 s)
        self.at(sid, 0.5)
        self.play(FadeIn(fr), FadeIn(ftag), FadeIn(src), FadeIn(hdr), run_time=0.6)
        dwell_on(self, hdr, card=True)
        self.put(fr, ftag, src, hdr)
        self.at(sid, 1.2)
        self.play(FadeIn(rows[0], shift=RIGHT * 0.2), run_time=0.5)
        dwell_on(self, rows[0], card=True)
        self.put(rows[0])
        self.at(sid, 2.2)
        self.play(FadeIn(choice), run_time=0.4)
        dwell_on(self, choice, card=True)
        self.put(choice)
        self.at(sid, 3.2)
        self.play(FadeIn(rows[1], shift=RIGHT * 0.2), run_time=0.5)
        dwell_on(self, rows[1], card=True)
        self.put(rows[1])
        self.at(sid, 3.7)
        self.play(FadeIn(rows[2], shift=RIGHT * 0.2), run_time=0.5)
        dwell_on(self, rows[2], card=True)
        self.put(rows[2])

    # ================================================================== s06_08: our Fig.-4-style plot of one ray
    def s8(self, D):
        sid = "s06_08"
        self.cue(sid)
        self.clear(0.4)
        tag = kind_tag("Our experiment", "seed 0, one ray")
        src = source_tag(PAPER + "Fig. 4, p.5")
        if D.get("hist") is None or D.get("v_early") is None:
            pb = pending_box(11.0, 3.5, "DATA PENDING: B_amend/hist_ray.csv")
            self.at(sid, 0.5)
            self.play(FadeIn(pb), FadeIn(tag), FadeIn(src), run_time=0.5)
            self.put(pb, tag, src)
            return
        rows = D["hist"]
        WLO, WHI = 0.70, 0.82        # zoom window on s (our choice; stated on screen)
        steps = D["steps"]
        cxs = [-4.25, 0.0, 4.25]
        PW, PHH = 3.9, 2.45
        FB, FT = -0.15, 2.3
        BASE, HEIGHT = 0.0, 2.05
        cols = {"nerf": WEIGHT_C, "prop0": GREY_C, "prop1": GREY_B}
        sws = {"nerf": 3.5, "prop0": 2.5, "prop1": 3}
        frames, titles, curves = [], [], []
        for cx, st in zip(cxs, steps):
            fr = Rectangle(width=PW, height=PHH, stroke_color=DIM, stroke_width=2).move_to([cx, (FB + FT) / 2, 0])
            frames.append(fr)
            ttl = tx(f"step {st:,}", FS_LABEL, TXT)
            ttl.move_to([cx, FT + 0.4, 0])
            titles.append(ttl)
            ser = {}
            ymax = 0.0
            for wh in ("prop0", "prop1", "nerf"):
                pts = []
                for r in rows:
                    if int(r["step"]) != st or r["which"] != wh:
                        continue
                    lo, hi = max(float(r["s_lo"]), WLO), min(float(r["s_hi"]), WHI)
                    if hi <= lo:
                        continue
                    d = float(r["w_density"])
                    pts.append((lo, d))
                    pts.append((hi, d))
                if not pts:
                    print(f"MISSING-DATA B_amend/hist_ray.csv step {st} {wh} (no bins inside s = {WLO}..{WHI})")
                    continue
                ser[wh] = pts
                ymax = max(ymax, max(p[1] for p in pts))
            sc = HEIGHT / ymax if ymax > 0 else 1.0
            print(f"[seg6] panel step {st}: y max (density) {ymax:.3f}; NeRF peak {max(p[1] for p in ser['nerf']):.3f}, "
                  f"proposal-2 peak {max(p[1] for p in ser['prop1']):.3f}")
            g = VGroup()
            for wh in ("prop0", "prop1", "nerf"):
                if wh not in ser:
                    continue
                P = [[cx - 1.75 + 3.5 * (s - WLO) / (WHI - WLO), BASE + d * sc, 0] for s, d in ser[wh]]
                vm = VMobject(stroke_color=cols[wh], stroke_width=sws[wh]).set_points_as_corners(P)
                g.add(DashedVMobject(vm, num_dashes=70, dashed_ratio=0.55) if wh == "prop0" else vm)    # 1st-stage proposal: dashed
            curves.append(g)
        legend = VGroup()
        items = [("nerf", "NeRF"), ("prop0", "1st-stage proposal"), ("prop1", "2nd-stage proposal")]
        lx = -6.2
        for key, name in items:
            if key == "prop0":
                sw_ = DashedLine([0, 0, 0], [0.45, 0, 0], color=cols[key], stroke_width=4, dash_length=0.09)
            else:
                sw_ = Line([0, 0, 0], [0.45, 0, 0], color=cols[key], stroke_width=4)
            t_ = tx(name, FS_SMALL, TXT)
            it = VGroup(sw_, t_).arrange(RIGHT, buff=0.18)
            put_left(it, lx, -1.0)
            lx = it.get_right()[0] + 0.55
            legend.add(it)
        foot = tx(f"y: density, own scale per panel · x: s, {WLO:.2f}–{WHI:.2f}", FS_SMALL, DIM)
        put_left(foot, -6.2, -0.55)
        e_pct, f_pct = pct0(D["v_early"]), pct0(D["v_final"])
        s_e, s_f = D["v_steps"]
        bar_pct = pct0(D["bar"]) if D.get("bar") is not None else None
        n_rays, n_seeds = D.get("n_rays"), D.get("n_seeds")
        how = (f"mass; {n_rays:,} rays, {n_seeds}-seed mean" if n_rays is not None and n_seeds is not None else "mass")
        head = tx(f"NeRF weight above 2nd-stage proposal ({how}):", FS_LABEL, TXT)
        if head.width > 12.3:
            head = tx(f"NeRF weight above 2nd-stage proposal ({how}):", FS_SMALL, TXT)
        print(f"[seg6] s8 head: {head.width:.2f} wide, text {how!r}")
        put_left(head, -6.2, -1.6)
        it1 = cell(f"{e_pct}% at step {s_e}", -6.2, -2.25, bold=True, color=WHITE)
        it2 = cell(f"{f_pct}% at step {s_f:,}", -2.9, -2.25, bold=True, color=WHITE)
        # the bar is a baseline on a par with the two measured values (bold white, same row); "both above" comes from the data
        it3 = cell(f"our bar: {bar_pct}%" if bar_pct is not None else "our bar: ?", 1.0, -2.25, bold=True, color=WHITE)
        both_above = D.get("bar") is not None and D["v_early"] > D["bar"] and D["v_final"] > D["bar"]
        print(f"[seg6] s8 both above the bar ({D.get('bar')}): {both_above} (early {D['v_early']:.4f}, final {D['v_final']:.4f})")
        it4 = cell("both above", it3.get_right()[0] + 0.45, -2.25, color=TXT) if both_above else None
        # ---- layout checks
        for i, (fr, g, ttl) in enumerate(zip(frames, curves, titles)):
            inside(f"s8 panel {i}", [("curves", g)], fr, m=0.12, extra=0.03)
            chk(f"s8 title {i}", [("title", ttl), ("frame", fr), ("tag", tag)])
        chk("s8 below", [("foot", foot), ("legend", legend), ("head", head), ("it1", it1), ("it2", it2), ("it3", it3), ("src", src),
                         ("frame0", frames[0]), ("frame1", frames[1]), ("frame2", frames[2])] + ([("it4", it4)] if it4 is not None else []))
        chk("s8 frames", [("f0", frames[0]), ("f1", frames[1]), ("f2", frames[2])])
        inside("s8 safe", [("head", head), ("foot", foot), ("it3", it3)] + ([("it4", it4)] if it4 is not None else []),
               Rectangle(width=SAFE_RIGHT - SAFE_LEFT, height=SAFE_TOP - SAFE_BOTTOM).move_to([(SAFE_LEFT + SAFE_RIGHT) / 2, (SAFE_TOP + SAFE_BOTTOM) / 2, 0]))
        # ---- timeline
        self.at(sid, 0.4)
        # panel titles come 0.3 s after the frames / tags (run_time 0.3 each: the play lasts 0.6 s)
        self.play(FadeIn(tag, run_time=0.4), FadeIn(src, run_time=0.4), *[FadeIn(f, run_time=0.4) for f in frames],
                  *[Succession(Wait(0.3), FadeIn(t, run_time=0.3)) for t in titles])
        for t in titles:
            dwell_on(self, t)
        self.put(tag, src, *frames, *titles)
        self.at(sid, 1.0)
        self.play(LaggedStart(*[Create(g) for g in curves], lag_ratio=0.25), run_time=0.7)
        self.put(*curves)
        self.at(sid, 1.7)                     # curves are drawn: legend and axis note first
        self.play(FadeIn(legend), FadeIn(foot), run_time=0.4)
        for m in (legend, foot):
            dwell_on(self, m)
        self.put(legend, foot)
        self.at(sid, 2.1)                     # the narration says "six percent" at about +2.4 s
        self.play(FadeIn(head), FadeIn(it1), frames[1].animate.set_stroke(WHITE, 4), run_time=0.4)
        for m in (head, it1):
            dwell_on(self, m)
        self.put(head, it1)
        self.at(sid, 6.0)
        self.play(FadeIn(it2), frames[1].animate.set_stroke(DIM, 2), frames[2].animate.set_stroke(WHITE, 4), run_time=0.5)
        dwell_on(self, it2)
        self.put(it2)
        self.at(sid, 7.2)
        self.play(FadeIn(it3), *([FadeIn(it4)] if it4 is not None else []), run_time=0.5)
        dwell_on(self, it3)
        self.put(it3)
        if it4 is not None:
            dwell_on(self, it4)
            self.put(it4)
