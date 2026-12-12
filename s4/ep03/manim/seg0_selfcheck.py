"""Self-test of the layout helpers in common.py (not a real segment; borrows SEG = 1 for the clock).

    manim render -r 854,480 --fps 30 --disable_caching --media_dir C:/Users/user/Videos/manim/s4e03 seg0_selfcheck.py Seg0

Commits each violation exactly once and shows one passing counterpart of each:
  gap      bad: label 0.05 from a dot              ok: label 0.25 from a dot
  dwell    bad: 1-word text visible 1.5 s (needs 2.5 s)          ok: 6-word text visible >= 3 s; card visible >= 4 s
  xfade    bad: FadeOut + FadeIn at the same place ok: swap() (two plays) and a far-apart pair
Expected log: exactly one "OVERLAP gap:", one "MISMATCH dwell:", one "OVERLAP xfade:".
Also demonstrates pill_on_frame (top-left) and pill_inside (bottom-right) and measures the scene clock.
"""
from common import *  # noqa: F401,F403


class Seg0(SegScene):
    SEG = 1

    def construct(self):
        fr = Rectangle(width=9.0, height=4.4, stroke_color=GREY_B, stroke_width=3).move_to([0, 0.3, 0])
        p_on = pill_on_frame(pill("Our experiment"), fr, UP, LEFT, inset=0.4)
        p_in = pill_inside(pill("Computed"), fr, DOWN, RIGHT, inset=0.3)

        # gap pairs: label 0.05 vs 0.25 from the dot
        d_bad = Dot(radius=0.07, color=WHITE).move_to([-3.6, -1.1, 0])
        l_bad = en("too close", FS_SMALL, TXT)
        l_bad.move_to([d_bad.get_right()[0] + 0.05 + l_bad.width / 2, -1.1, 0])
        d_ok = Dot(radius=0.07, color=WHITE).move_to([-0.6, -1.1, 0])
        l_ok = en("spaced", FS_SMALL, TXT)
        l_ok.move_to([d_ok.get_right()[0] + 0.25 + l_ok.width / 2, -1.1, 0])

        # clock proof: renderer.time versus the number of frames actually written
        t0 = self.renderer.time
        self.play(FadeIn(fr), FadeIn(p_on), FadeIn(p_in), FadeIn(d_bad), FadeIn(l_bad), FadeIn(d_ok), FadeIn(l_ok),
                  run_time=0.5)
        self.wait(0.5)
        print(f"[clock] renderer.time {t0:.4f} -> {self.renderer.time:.4f} after play 0.5 + wait 0.5; scene.time={self.time:.4f}")
        chk("gap-bad", [("dot_bad", d_bad), ("label_bad", l_bad)])
        chk("gap-ok", [("dot_ok", d_ok), ("label_ok", l_ok)])
        chk("pill-on-frame (waived on purpose: the pill sits on the line)", [("frame", fr), ("pill", p_on)],
            allow="pill_on_frame puts the pill on the frame line by design")
        chk("pill-inside", [("frame", fr), ("pill_inside", p_in)])

        short = en("Brief", FS_BODY, WHITE).move_to([-2.4, 1.5, 0])
        good = en("This sentence stays on screen long enough", FS_BODY, WHITE).move_to([0.5, 0.3, 0])   # 6 words
        fade_in_text(self, short)
        fade_in_text(self, good)
        self.wait(1.0)
        fade_out_text(self, short, 0.4)              # shown 1.0 s  -> the one MISMATCH dwell
        self.wait(1.7)

        new = en("Replacement text arrives here", FS_BODY, WHITE).move_to([0.9, 0.3, 0])
        chk_xfade([good], [new], "same-play fade (bad)")                  # overlapping places -> the one xfade
        dwell_off(self, good)
        self.play(FadeOut(good), FadeIn(new), run_time=0.6)               # the very thing the check warns about
        dwell_on(self, new)
        far = en("far", FS_SMALL, TXT).move_to([-3.8, 1.5, 0])
        chk_xfade([new], [far], "far apart (ok)")
        self.wait(2.6)

        card = en("Card text stays four seconds", FS_BODY, WHITE).move_to([0.0, 0.3, 0])
        swap(self, [new], [card], 0.4, 0.4, "new -> card", card=True)    # safe: two plays, no overlap check needed
        self.wait(4.1)
        n_short = dwell_report(self)
        print(f"[clock] final renderer.time {self.renderer.time:.4f}, short dwell items {n_short}")
