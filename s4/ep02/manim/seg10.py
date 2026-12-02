"""Segment 10: closing, the scope of NeRF's scenes, next-episode teaser, source card (s10_01 .. s10_03 + tail).

    python render.py 10 [--draft]

s10_01  hero turntable (our experiment): the last TT_TAKE of the TT_FRAMES turntable frames of exp/SPEC.md "hero"
        (rgb large in the middle, depth small beside it), turning through the whole sentence; the playback rate
        comes from the sentence length (cross-fade between neighbouring frames, so it turns smoothly).
        Summary card = the first sentence of the timeline row's `en` (script.json decides between the final
        sentence and the neutral alternative; nothing evaluative is typed here).  Without `en` the card shows
        the neutral NEUTRAL_SUMMARY.  The Instant-NGP line appears where the narration reaches "Instant-NGP".
s10_02  two illustrations: synthetic scenes inside a cube of side 2 (NeRF p.17), real scenes forward-facing
        (NeRF p.10, p.21).  No question mark, no verdict.
s10_03  "Next:" card (facts.md §15 item 4), then the source card until the segment end (timeline SEG_TAIL);
        the switch happens where the narration reaches "Sources" (position read from the row's `en`).

Every on-screen fact below is a named constant with its source.  Hero frames go through need(); a missing
frame set is drawn as a pending_box (render log: MISSING-DATA).  Layout test with stand-in frames:
env EP02_EXP_DIR=<scratch folder> (common.py); never put stand-in files into exp/.
Importing this module reads nothing and prints nothing; everything happens in construct().
"""
import math
import re
import sys

from common import *  # noqa: F401,F403

# ====================================================================== hero turntable (exp/SPEC.md "hero", line 82)
TT_FRAMES = 150            # rgb_/depth_{000..149}.png, one full turn (SPEC line 82)
TT_TAKE = 60               # last 60 frames -> 90..149 (144 deg).  Outline said 30; at 30 frames over ~14 s the
                           # cross-fade ghosted thin pillars (coordinator 2026-12-02: try 60)
TT_IDS = tuple(range(TT_FRAMES - TT_TAKE, TT_FRAMES))
RGB_H, DEPTH_H, PAIR_GAP = 3.0, 1.75, 0.4
IMG_TOP = 1.85

# ====================================================================== s10_01 texts
# used only when the timeline row has no `en` (task brief: facts only, no evaluation)
NEUTRAL_SUMMARY = "100 training photos + camera poses → new views + depth"
# narration s10_01, second sentence; Instant-NGP Table 2 reports 1 s .. 5 min training (NGP p.10; facts.md §9.5)
NGP_LINE = "Instant-NGP: seconds to minutes (as reported, its own setup)"
SRC_01A = "NeRF arXiv:2003.08934 · Eq. 6, p.9"                           # loss = pixel colours only (facts.md §5)
SRC_01B = SRC_01A + " · Instant-NGP arXiv:2201.05989 · Table 2, p.10"
RGB_LABEL = "new view"
# med definition (SPEC common settings; README term table "half-blocked point"); depth_*.png use matplotlib's
# turbo map from depth_vmin (blue, near) to depth_vmax (red, far): exp/experiments.py depth_rgb(), lines 136-147
DEPTH_LABEL = ("depth: half-blocked point", "blue near · red far")

# ====================================================================== s10_02 (NeRF App. A p.17; §6.1 p.10; App. C p.21)
# p.17 "Volume Bounds": "we scale the scene so that it lies within a cube of side length 2 centered at the origin"
# (pdftotext -layout -f 17 -l 17, lines 39-42; facts.md line 41).  Outline wording "box of side 2" -> "cube" (paper).
CUBE_SIDE = 2
TITLE_SYN = f"Synthetic scenes: inside a cube of side {CUBE_SIDE}"
# p.10 §6.1 "handheld forward-facing captures" / "Real Forward-Facing"; p.21 App. C "our real forward facing
# captures ... far scene bound is infinity" (facts.md lines 43, 175, 360)
TITLE_REAL = "Real scenes: forward-facing only"
SRC_02 = "NeRF arXiv:2003.08934 · App. A, p.17 · §6.1, p.10 · App. C, p.21"
S2_W = (0.3, 0.6, 3.7)   # s10_02 fit weights: clear s10_01, draw both panels, hold
PANEL_W = 5.6              # max title width per panel (two panels side by side in the safe area)

# ====================================================================== s10_03 (facts.md §15 item 4, line 443)
NEXT_LINES = ("Next: Mip-NeRF 360:", "Unbounded Anti-Aliased Neural Radiance Fields")
NEXT_SMALL = "Barron et al., arXiv:2111.12077"
assert " ".join(NEXT_LINES) == "Next: Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields"

# Source card (coordinator 2026-12-02: <= 40 words; everything else goes to the video description).
# NeRF: first author, arXiv:2003.08934 (PDF p.1 header and watermark); 2020 = ECCV 2020 / arXiv v1 2020-03-19
# (facts.md lines 8, 11).  Instant-NGP: first author, arXiv:2201.05989 (NGP PDF p.1); 2022 = ACM Trans. Graph.
# 41(4) July 2022 (NGP PDF p.1).  Mip-NeRF 360: facts.md line 443 only (no PDF in the project).
CARD_HEAD = "Sources"
CARD_PAPERS = [("NeRF", "Mildenhall et al. 2020", "arXiv:2003.08934"),
               ("Instant-NGP", "Müller et al. 2022", "arXiv:2201.05989"),
               ("Next: Mip-NeRF 360", "Barron et al. 2021", "arXiv:2111.12077")]
CARD_NOTES = ["Paper figures redrawn · all experiments run with our own code",
              "Full sources, licenses and settings in the description"]
CARD_MAX_WORDS = 40
CARD_MAX_WPS = 3.0         # words per second while fully visible
CARD_MIN_SHOWN = 12.0      # acceptance check only (coordinator): card fully visible at least this long


def count_words(texts):
    """English words on screen: tokens with a letter or digit ("·" separators do not count)."""
    return sum(1 for t in texts for w in t.split() if any(ch.isalnum() for ch in w))


# ====================================================================== helpers
def first_sentence(text):
    """Split narration text into (first sentence, rest) at a sentence end followed by a capital letter."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip(), maxsplit=1)
    return parts[0], (parts[1] if len(parts) > 1 else "")


def wrap_text(text, size, max_w, color=WHITE, weight=NORMAL, prefer=";"):
    """Lines of ``en`` text no wider than max_w: split after ``prefer`` if both halves fit, else greedy."""
    def fits(s):
        return en(s, size, color, weight=weight).width <= max_w
    if fits(text):
        return [text]
    if prefer and prefer in text:
        a, b = text.split(prefer, 1)
        a, b = a + prefer, b.strip()
        if fits(a) and fits(b):
            return [a, b]
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if cur and not fits(t):
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    return lines


def text_block(lines, size, color=WHITE, weight=NORMAL, buff=0.12, align=None):
    g = VGroup(*[en(s, size, color, weight=weight) for s in lines])
    if align is None:
        g.arrange(DOWN, buff=buff)
    else:
        g.arrange(DOWN, buff=buff, aligned_edge=align)
    return g


def camera_icon(pos, target, size=0.3):
    """2-D camera: a frustum triangle opening towards ``target``, centre dot at ``pos`` (seg3: centre o = PINK)."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    u = target - pos
    u /= np.linalg.norm(u)
    n = np.array([-u[1], u[0], 0.0])
    tri = Polygon(pos, pos + u * size + n * size * 0.55, pos + u * size - n * size * 0.55)
    tri.set_stroke(GREY_A, 2).set_fill(GREY_A, 0.18)
    return VGroup(tri, Dot(pos, radius=0.045, color=PINK))


def left_at(m, x, y):
    return m.move_to([x + m.width / 2, y, 0])


def top_at(m, y):
    return m.shift([0, y - m.get_top()[1], 0])


class _Turntable:
    """Image sequence shown by cross-fading frame k and k+1 (k = playback position), alpha from a ValueTracker."""

    def __init__(self, scene, paths, height):
        px = max(64, int(round(height / FRAME_H * config.pixel_height * 1.25)))
        self.arrs = []
        for p in paths:
            im = PILImage.open(p).convert("RGB")
            im = im.resize((max(1, round(px * im.width / im.height)), px), PILImage.LANCZOS)
            self.arrs.append(np.asarray(im, dtype=np.float32))
        assert all(a.shape == self.arrs[0].shape for a in self.arrs), "turntable frames differ in size"
        self.scene = scene
        self.alpha = ValueTracker(0.0)
        self.t0, self.rate = 0.0, 0.0
        self.mob = ImageMobject(self._rgba(0.0, 0.0))
        self.mob.scale_to_fit_height(height)

    def _rgba(self, u, a):
        n = len(self.arrs)
        u = min(max(u, 0.0), n - 1.0)
        i = int(math.floor(u))
        j, f = min(i + 1, n - 1), u - i
        rgb = self.arrs[i] * (1 - f) + self.arrs[j] * f
        al = np.full(rgb.shape[:2] + (1,), 255.0 * min(max(a, 0.0), 1.0), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate([rgb, al], -1).round().astype(np.uint8))

    def start(self, t0, rate):
        self.t0, self.rate = t0, rate

        def upd(m, dt):        # dt makes this a time-based updater, so waits keep rendering new frames
            m.pixel_array = self._rgba((self.scene.renderer.time - self.t0) * self.rate, self.alpha.get_value())

        self.mob.add_updater(upd)


# ====================================================================== scene
class Seg10(SegScene):
    SEG = 10

    def construct(self):
        sys.stdout.reconfigure(encoding="utf-8")
        self.s1_summary()
        self.s2_scope()
        self.s3_next_and_sources()
        self.finish()

    # ------------------------------------------------------------ timing helpers (all from the timeline)
    def en_of(self, sid):
        return (self.tl.by_id[sid].get("en") or "").strip()

    def text_frac(self, sid, needle, fallback):
        """Position of ``needle`` in the row's `en`, as a fraction of the text (speech assumed uniform)."""
        t = self.en_of(sid)
        if t and needle in t:
            return t.index(needle) / len(t), "timeline en"
        return fallback, "fallback (no `en` or needle missing)"

    def wait_until(self, t_rel):
        self._wait_frames(int(round(t_rel * self.fps)) - self.cur_frame())

    # ================================================================ s10_01  summary + hero turntable
    def s1_summary(self):
        sid = "s10_01"
        self.cue(sid)
        D = self.dur(sid)
        row_en = self.en_of(sid)
        if row_en:
            summary, rest = first_sentence(row_en)
            assert summary in row_en
            print(f"[seg10] summary card from the timeline row's en ({load_timings.source}): {summary!r}")
        else:
            summary = NEUTRAL_SUMMARY
            print(f"[seg10] timeline row {sid} has no `en`: neutral summary card {summary!r}")
        card = text_block(wrap_text(summary, FS_BODY, SAFE_RIGHT - SAFE_LEFT - 1.0, WHITE, BOLD),
                          FS_BODY, WHITE, BOLD, buff=0.14)
        top_at(card.move_to([0, 0, 0]), 3.05)
        tag = kind_tag("Our experiment")

        # ---- hero frames (need() for every frame; any gap -> placeholder for that stream)
        rgb_p = [need(f"hero/turntable/rgb_{i:03d}.png") for i in TT_IDS]
        dep_p = [need(f"hero/turntable/depth_{i:03d}.png") for i in TT_IDS]
        rgb_ok, dep_ok = all(rgb_p), all(dep_p)
        print(f"[seg10] hero turntable frames {TT_IDS[0]}..{TT_IDS[-1]} of {TT_FRAMES}: "
              f"rgb {'ok' if rgb_ok else 'MISSING'}, depth {'ok' if dep_ok else 'MISSING'}")
        pair_w = RGB_H + PAIR_GAP + DEPTH_H
        x0 = -pair_w / 2
        tts = []
        if rgb_ok:
            tt_rgb = _Turntable(self, rgb_p, RGB_H)
            rgb_m = tt_rgb.mob
            tts.append(tt_rgb)
        else:
            rgb_m = pending_box(RGB_H, RGB_H, "HERO RGB PENDING")
        if dep_ok:
            tt_dep = _Turntable(self, dep_p, DEPTH_H)
            dep_m = tt_dep.mob
            tts.append(tt_dep)
        else:
            dep_m = pending_box(DEPTH_H, DEPTH_H, "DEPTH PENDING")
        rgb_m.move_to([x0 + rgb_m.width / 2, IMG_TOP - rgb_m.height / 2, 0])
        dep_m.move_to([rgb_m.get_right()[0] + PAIR_GAP + dep_m.width / 2, IMG_TOP - dep_m.height / 2, 0])
        rgb_lab = en(RGB_LABEL, FS_SMALL, TXT).next_to(rgb_m, DOWN, buff=0.12)
        dep_lab = text_block(DEPTH_LABEL, FS_SMALL, TXT, buff=0.06, align=LEFT).next_to(dep_m, DOWN, buff=0.12)
        dep_lab.align_to(dep_m, LEFT)

        ngp_txt = en(NGP_LINE, FS_LABEL, TXT)
        ngp = VGroup(ngp_txt, inline_tag("Paper")).arrange(RIGHT, buff=0.25).move_to([0, -2.1, 0])
        src_a, src_b = source_tag(SRC_01A), source_tag(SRC_01B)
        overlaps(sid, [("card", card), ("tag", tag), ("rgb", rgb_m), ("depth", dep_m), ("rgb_lab", rgb_lab),                       ("dep_lab", dep_lab), ("ngp", ngp), ("src_b", src_b)])
        overlaps(sid + " src_a", [("ngp", ngp), ("src_a", src_a), ("rgb_lab", rgb_lab), ("dep_lab", dep_lab)])

        # ---- playback: the TT_TAKE frames span this sentence plus the fade-out at the start of s10_02
        out_dur = self.span("s10_02") * 0.9 * S2_W[0] / sum(S2_W)
        play_len = self.left(sid) + out_dur
        rate = (TT_TAKE - 1) / play_len
        print(f"[seg10] turntable: {TT_TAKE} frames over {play_len:.2f} s -> {rate:.3f} frames/s "
              f"({360 * TT_TAKE / TT_FRAMES:.0f} deg of the turn)")
        for tt in tts:
            tt.start(self.renderer.time, rate)
            self.add(tt.mob)

        f_ngp, why = self.text_frac(sid, "Instant-NGP", 0.5)
        print(f"[seg10] Instant-NGP line at {f_ngp:.3f} of {sid} ({why})")
        a_in = 0.07 * self.left(sid)
        fade_in = [FadeIn(card), FadeIn(tag), FadeIn(src_a), FadeIn(rgb_lab), FadeIn(dep_lab)]
        fade_in += [tt.alpha.animate.set_value(1.0) for tt in tts]
        fade_in += [FadeIn(m) for m, ok in ((rgb_m, rgb_ok), (dep_m, dep_ok)) if not ok]
        self.play(*fade_in, run_time=a_in)
        self.check_safe(sid)
        # Instant-NGP line where the narration gets to it (lead = its own fade time)
        b_in = 0.05 * D
        self.wait_until(max(self.now(), self.rel(sid) + f_ngp * D - b_in))
        self.play(FadeOut(src_a), run_time=b_in / 2)
        self.play(FadeIn(ngp, shift=UP * 0.1), FadeIn(src_b), run_time=b_in / 2)
        self.check_safe(sid + " ngp")
        self.s1 = dict(static=Group(card, rgb_lab, dep_lab, ngp, src_b,
                                    *[m for m, ok in ((rgb_m, rgb_ok), (dep_m, dep_ok)) if not ok]),
                       tts=tts, tag=tag)

    # ================================================================ s10_02  scope of NeRF's scenes
    def build_synthetic(self, c):
        c = np.asarray(c, float)
        s, off = 1.3, np.array([0.42, 0.30, 0.0])
        h = s / 2

        def sq(center):
            return [center + [-h, -h, 0], center + [h, -h, 0], center + [h, h, 0], center + [-h, h, 0]]

        front, back = sq(c - off / 2), sq(c + off / 2)
        back_g = VGroup(*[Line(back[i], back[(i + 1) % 4]) for i in range(4)]).set_stroke(GREY_A, 2, 0.45)
        conn = VGroup(*[Line(front[i], back[i]) for i in range(4)]).set_stroke(GREY_A, 2, 0.7)
        front_g = VGroup(*[Line(front[i], front[(i + 1) % 4]) for i in range(4)]).set_stroke(GREY_A, 3)
        ball = Circle(radius=0.22).set_stroke(GREY_A, 2).set_fill("#5a5a5a", 0.9).move_to(c + [-0.2, -0.17, 0])
        block = Square(0.34).rotate(0.3).set_stroke(GREY_A, 2).set_fill("#5a5a5a", 0.9).move_to(c + [0.27, -0.02, 0])
        # side length on the left front edge (NeRF p.17: side length 2)
        x_dim = front[0][0] - 0.22
        dim = VGroup(Line([x_dim, front[0][1], 0], [x_dim, front[3][1], 0]),
                     Line([x_dim - 0.07, front[0][1], 0], [x_dim + 0.07, front[0][1], 0]),
                     Line([x_dim - 0.07, front[3][1], 0], [x_dim + 0.07, front[3][1], 0])).set_stroke(TXT, 2)
        dim_lab = en(str(CUBE_SIDE), FS_LABEL, WHITE).next_to(dim, LEFT, buff=0.1)
        rx, ry = 2.05, 1.45
        orbit = DashedVMobject(Ellipse(width=2 * rx, height=2 * ry), num_dashes=40).set_stroke(DIM, 1.5, 0.6)
        orbit.move_to(c)
        cams = VGroup(*[camera_icon(c + [rx * math.cos(a), ry * math.sin(a), 0], c)
                        for a in np.radians(np.arange(22.5, 360, 45))])
        return VGroup(orbit, back_g, conn, ball, block, front_g, dim, dim_lab, cams)

    def build_forward(self, c):
        c = np.asarray(c, float)
        near_y, far_y, half_w = c[1] - 0.45, c[1] + 1.05, 2.0
        vp = np.array([c[0], c[1] + 1.4, 0.0])          # vanishing point (far bound at infinity, p.21)

        def along(x_near, y):
            p0 = np.array([x_near, near_y, 0.0])
            k = (y - near_y) / (vp[1] - near_y)
            return p0 + (vp - p0) * k

        rails = VGroup(*[Line([x, near_y, 0], along(x, far_y)) for x in np.linspace(c[0] - half_w, c[0] + half_w, 7)])
        rungs = VGroup()
        for z in (1.0, 1.4, 2.0, 3.0, 5.0):                 # equal ground steps -> 1/z spacing on screen
            y = vp[1] - (vp[1] - near_y) / z
            rungs.add(Line(along(c[0] - half_w, y), along(c[0] + half_w, y)))
        grid = VGroup(rails, rungs).set_stroke(DIM, 1.8, 0.85)
        inf = en("∞", FS_LABEL, TXT).move_to(vp + [0, 0.12, 0])
        cam_y = c[1] - 1.2
        cams = VGroup(*[camera_icon([c[0] + dx, cam_y, 0], [c[0] + dx, cam_y + 1, 0])
                        for dx in np.linspace(-1.6, 1.6, 5)])
        return VGroup(grid, inf, cams)

    def s2_scope(self):
        sid = "s10_02"
        self.cue(sid)
        CL, CR = (-3.3, 0.3, 0), (3.3, 0.3, 0)
        syn, fwd = self.build_synthetic(CL), self.build_forward(CR)
        def title(text):        # "Kind: what" on two lines, so both panels have the same title height
            a, b = text.split(": ", 1)
            t = text_block([a + ":", b], FS_LABEL, WHITE, BOLD, buff=0.08)
            assert t.width <= PANEL_W, text
            return t

        t_syn, t_real = title(TITLE_SYN), title(TITLE_REAL)
        for t, c in ((t_syn, CL), (t_real, CR)):
            t.move_to([c[0], 0, 0])
            top_at(t, 3.0)
        tag = kind_tag("Illustration")
        src = source_tag(SRC_02)
        overlaps(sid, [("t_syn", t_syn), ("t_real", t_real), ("syn", syn), ("fwd", fwd),
                       ("tag", tag), ("src", src)], pad=0.12)
        r = self.fit(sid, *S2_W)
        s1 = self.s1
        self.play(FadeOut(s1["static"]), FadeOut(s1["tag"]), *[tt.alpha.animate.set_value(0.0) for tt in s1["tts"]],
                  run_time=r[0])
        for tt in s1["tts"]:
            tt.mob.clear_updaters()
            self.remove(tt.mob)
        self.play(FadeIn(tag), FadeIn(src), FadeIn(t_syn), FadeIn(t_real),
                  LaggedStart(FadeIn(syn), FadeIn(fwd), lag_ratio=0.25), run_time=r[1])
        self.check_safe(sid)
        self.wait(r[2])
        self.s2 = Group(syn, fwd, t_syn, t_real, tag, src)

    # ================================================================ s10_03  next episode + source card
    def build_card(self):
        head = en(CARD_HEAD, FS_TITLE, WHITE, weight=BOLD)
        rows = VGroup(*[en_markup(f"<b>{name}</b>  ·  {who}  ·  {arx}", FS_BODY, WHITE)
                        for name, who, arx in CARD_PAPERS]).arrange(DOWN, buff=0.32, aligned_edge=LEFT)
        rule = Line(ORIGIN, RIGHT * max(rows.width, 1.0)).set_stroke(GREY_B, 1.2)
        notes = VGroup(*[en(t, FS_BODY, TXT) for t in CARD_NOTES]).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        card = VGroup(head, rows, rule, notes).arrange(DOWN, buff=0.42, aligned_edge=LEFT)
        card.move_to([0, (SAFE_TOP + SAFE_BOTTOM) / 2, 0])
        if card.width > SAFE_RIGHT - SAFE_LEFT - 0.2 or card.height > SAFE_TOP - SAFE_BOTTOM - 0.2:
            raise ValueError(f"source card too big: {card.width:.2f} x {card.height:.2f}")
        overlaps("s10_03 card", [("head", head), ("rule", rule)] + [(f"paper{i}", r) for i, r in enumerate(rows)]
                 + [(f"note{i}", n) for i, n in enumerate(notes)])
        words = count_words([CARD_HEAD] + [" ".join(p) for p in CARD_PAPERS] + CARD_NOTES)
        if words > CARD_MAX_WORDS:
            raise ValueError(f"source card has {words} words (max {CARD_MAX_WORDS})")
        print(f"[seg10] source card: {words} words; box x {card.get_left()[0]:.2f}..{card.get_right()[0]:.2f} "
              f"y {card.get_bottom()[1]:.2f}..{card.get_top()[1]:.2f}")
        return card, words

    def s3_next_and_sources(self):
        sid = "s10_03"
        D = self.dur(sid)
        pause = self.span("s10_02") - self.dur("s10_02")       # silence between s10_02 and s10_03
        self.lead = min(0.06 * D, max(0.0, pause))
        if self.lead < 1 / self.fps:
            self.lead = 0.0
        self.cue(sid, lead=self.lead)
        nxt = VGroup(en(NEXT_LINES[0], FS_TITLE, WHITE, weight=BOLD), en(NEXT_LINES[1], FS_TITLE, WHITE, weight=BOLD),
                     en(NEXT_SMALL, FS_LABEL, TXT)).arrange(DOWN, buff=0.2).move_to([0, 0.4, 0])
        nxt[2].shift(DOWN * 0.15)
        room = SAFE_RIGHT - SAFE_LEFT - 0.3
        for ln in nxt:                       # line 2 of the card was 2 px outside the safe area: keep every line inside
            if ln.width > room:
                print(f"[seg10] next card line {ln.width:.2f} wide > {room:.2f}: scaled to fit the safe area")
                ln.scale_to_fit_width(room)
        nxt.arrange(DOWN, buff=0.2).move_to([0, 0.4, 0])
        nxt[2].shift(DOWN * 0.15)
        overlaps(sid + " next", [(f"next{i}", m) for i, m in enumerate(nxt)])
        card, words = self.build_card()
        f_src, why = self.text_frac(sid, "Sources", 0.6)
        print(f"[seg10] source card at {f_src:.3f} of {sid} ({why})")

        # clear s10_02 in the pause before this sentence (pause length from the timeline), so the next card is
        # up right after the voice starts; it gives way exactly where the narration says "Sources"
        out0 = 0.06 * D
        if self.lead > 0:
            self.play(FadeOut(self.s2), run_time=self.lead)
        else:
            self.play(FadeOut(self.s2), run_time=out0)
        self.play(FadeIn(nxt, shift=UP * 0.1), run_time=0.08 * D)
        self.check_safe(sid + " next")
        t_next_on = self.now()
        out_t, in_t = 0.05 * D, 0.08 * D
        self.wait_until(max(self.now(), self.rel(sid) + f_src * D))
        t_next_off = self.now()
        self.play(FadeOut(nxt), run_time=out_t)
        self.play(FadeIn(card, shift=UP * 0.1), run_time=in_t)
        self.check_safe(sid + " card")
        seg_end = self.total_frames / self.fps
        shown = seg_end - self.now()
        wps = words / shown
        print(f"[seg10] source card fully visible {shown:.2f} s ({words} words, {wps:.2f} words/s; "
              f"from 'Sources' to the end {seg_end - (self.rel(sid) + f_src * D):.2f} s)")
        if shown < CARD_MIN_SHOWN - 1e-6 or wps > CARD_MAX_WPS:
            print(f"[seg10] READING-TIME source card {shown:.2f} s / {wps:.2f} words/s")
        print(f"[seg10] reading time: next card {sum(len(s.split()) for s in NEXT_LINES + (NEXT_SMALL,))} words, "
              f"{t_next_off - t_next_on:.2f} s fully shown; source card {words} words, "
              f"{seg_end - self.now():.2f} s fully shown (to the segment end)")
