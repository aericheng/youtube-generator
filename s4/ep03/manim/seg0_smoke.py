"""Smoke test for the ep03 manim skeleton (not a real segment).

    manim render -ql --disable_caching --media_dir media seg0_smoke.py Seg0

One scene: a title, one source tag (Illustration), and a bar whose length is the spoken
length of the first sentence of the timeline (reads audio/timings.est.json).  It borrows
SEG = 1 only so the SegScene clock can load; it does not call finish(), so the video is
short instead of padded to the whole segment.
"""
from common import *  # noqa: F401,F403


class Seg0(SegScene):
    SEG = 1

    def construct(self):
        first = self.tl.seg_rows(1)[0]["id"]
        title = en("Mip-NeRF 360 skeleton smoke test", FS_TITLE, WHITE).move_to(UP * 1.2)
        sub = en(f"first sentence {first}: {self.dur(first):.2f} s", FS_BODY, TXT).next_to(title, DOWN, buff=0.4)
        tag = kind_tag("Illustration", "smoke test")
        src = source_tag("Barron et al. · arXiv:2111.12077")
        self.cue(first)
        a, b = self.fit(first, 1, 1)
        self.play(FadeIn(title), run_time=min(a, 1.0))
        self.play(FadeIn(sub), FadeIn(tag), FadeIn(src), run_time=min(b, 1.0))
        self.check_safe(first)
        bar = Rectangle(width=4.0, height=0.25, stroke_width=0, fill_color=HL, fill_opacity=1)
        bar.next_to(sub, DOWN, buff=0.6)
        self.play(GrowFromEdge(bar, LEFT), run_time=1.0)
        self.wait(0.5)
        print(f"smoke: first sentence {first} dur={self.dur(first):.3f} s, seg1 frames={self.total_frames}")
