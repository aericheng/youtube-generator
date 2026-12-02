"""Channel art for "Redrawn Papers": 3 profile-picture options and 2 banner options (stills, own code).

  PY=C:/Users/user/AppData/Roaming/uv/tools/manim/Scripts/python.exe
  $PY -m manim -s -r 800,800  --format png publish/branding/branding.py AvatarGrid AvatarRay AvatarMono
  $PY -m manim -s -r 2560,1440 --format png publish/branding/branding.py BannerMotifs BannerRay

Specs (YouTube "Manage your channel branding", support.google.com/youtube/answer/10456525, read 2026-12-03):
banner min 2048x1152, recommended 2560x1440, <= 6 MB, text/logo safe area 1235x338 at the minimum size
(= 1544x423 px centred at 2560x1440); profile picture renders at 98x98, <= 15 MB.
The profile picture is shown as a circle, so avatar content stays inside a centred circle.
Fonts: Noto Sans TC (SIL Open Font License). Colours follow the episodes' palette (s4/ep02/manim/common.py).
"""
import sys

import numpy as np
from manim import (BLUE_C, BOLD, DOWN, GREY_B, LEFT, ORANGE, RED_C, RIGHT, TEAL_C, UP, WHITE, YELLOW, Arc,
                   Circle, DashedVMobject, Dot, Line, Scene, Square, Text, VGroup, VMobject, config)

SQUARE = any(a.startswith("Avatar") for a in sys.argv)
config.frame_height = 8.0
config.frame_width = 8.0 if SQUARE else 8.0 * 16 / 9
BG = "#0d0d0d"
DIM = "#8a8a8a"
FONT = "Noto Sans TC"
U_PER_PX = config.frame_width / (800 if SQUARE else 2560)
SAFE_W, SAFE_H = 1544 * U_PER_PX, 423 * U_PER_PX     # banner text/logo safe area


def multires_grid(size=4.8, levels=((2, BLUE_C), (4, TEAL_C), (8, RED_C)), query=(0.37, 0.62), width=3.0):
    """Nested grids of one square region (coarse to fine) and a query point linked to its 4 corners per level."""
    g = VGroup()
    half = size / 2
    q = np.array([-half + query[0] * size, -half + query[1] * size, 0])
    for k, (n, col) in enumerate(levels):
        cell = size / n
        lines = VGroup()
        for i in range(n + 1):
            x = -half + i * cell
            lines.add(Line([x, -half, 0], [x, half, 0]), Line([-half, x, 0], [half, x, 0]))
        lines.set_stroke(col, width=width * (1.0 - 0.22 * k), opacity=0.9 - 0.15 * k)
        g.add(lines)
        i0 = int((q[0] + half) // cell)
        j0 = int((q[1] + half) // cell)
        for di in (0, 1):
            for dj in (0, 1):
                c = np.array([-half + (i0 + di) * cell, -half + (j0 + dj) * cell, 0])
                g.add(Line(q, c).set_stroke(col, width=width * 0.8, opacity=0.85))
                g.add(Dot(c, radius=0.07 - 0.015 * k, color=col))
    g.add(Dot(q, radius=0.16, color=YELLOW))
    return g


def ray_motif(length=6.0, n=13, peak=0.72, height=1.6, stroke=4.0):
    """A ray with sample dots and a weight bump that peaks where the ray meets an orange surface."""
    x0, x1 = -length / 2, length / 2
    xs = np.linspace(x0 + 0.5, x1 - 0.3, n)
    xp = x0 + peak * length
    ray = Line([x0, 0, 0], [x1, 0, 0]).set_stroke(WHITE, width=stroke)
    s = length / 6.0 * (stroke / 4.0) ** 0.5      # dot sizes follow the motif size
    cam = Dot([x0, 0, 0], radius=0.12 * s, color=WHITE)
    surf = Arc(radius=1.4, start_angle=np.pi * 0.78, angle=np.pi * 0.44,
               arc_center=[xp + 1.4, 0, 0]).set_stroke(ORANGE, width=stroke * 1.6)
    w = lambda x: height * np.exp(-((x - xp) / (0.06 * length)) ** 2)  # noqa: E731
    curve = VMobject().set_points_smoothly([[x, w(x) + 0.12, 0] for x in np.linspace(x0 + 0.3, x1 - 0.2, 120)])
    curve.set_stroke(YELLOW, width=stroke)
    dots = VGroup(*[Dot([x, 0, 0], radius=(0.075 + 0.06 * (w(x) / height)) * s, color=YELLOW if w(x) > 0.15 * height
                        else GREY_B) for x in xs])
    return VGroup(surf, ray, curve, dots, cam)


class _Still(Scene):
    def setup(self):
        self.camera.background_color = BG


class AvatarGrid(_Still):
    def construct(self):
        self.add(multires_grid(size=5.0, width=6.0).move_to([0, 0, 0]))


class AvatarRay(_Still):
    def construct(self):
        self.add(ray_motif(length=6.6, n=9, height=2.6, stroke=12).move_to([0, 0.2, 0]))


class AvatarMono(_Still):
    def construct(self):
        rp = Text("RP", font=FONT, weight=BOLD, font_size=230, color=WHITE)
        ghost = VGroup(*[DashedVMobject(ch.copy().set_fill(opacity=0).set_stroke(DIM, width=3), num_dashes=60)
                         for ch in rp if len(ch.points)])
        ghost.shift(0.22 * LEFT + 0.22 * UP)
        dot = Dot(radius=0.2, color=YELLOW).next_to(rp, RIGHT, buff=0.12).align_to(rp, DOWN)
        g = VGroup(ghost, rp, dot).move_to([0, 0, 0])
        if g.width > 5.4:
            g.scale_to_fit_width(5.4)
        self.add(g)


def title_block():
    title = Text("Redrawn Papers", font=FONT, weight=BOLD, font_size=120, color=WHITE)
    tag = Text("Computer science papers, redrawn and rerun with our own code",
               font=FONT, font_size=44, color=DIM)
    blk = VGroup(title, tag).arrange(DOWN, buff=0.28)
    if blk.width > SAFE_W * 0.94:
        blk.scale_to_fit_width(SAFE_W * 0.94)
    if blk.height > SAFE_H * 0.9:
        blk.scale_to_fit_height(SAFE_H * 0.9)
    return blk


class BannerMotifs(_Still):
    def construct(self):
        self.add(title_block())
        # Motifs go in the side margins, inside the horizontal strip desktop browsers show (safe-area height),
        # and fully inside the frame.
        side = (config.frame_width - SAFE_W) / 2           # room on each side of the safe area
        cx = SAFE_W / 2 + side / 2
        left = multires_grid(size=min(SAFE_H * 0.85, side * 0.7), width=2.2).move_to([-cx, 0, 0])
        right = ray_motif(length=side * 0.8, height=SAFE_H * 0.45, stroke=3.2)
        right.move_to([cx, 0, 0])
        self.add(left, right)


class BannerRay(_Still):
    def construct(self):
        blk = title_block().shift(0.18 * UP)
        self.add(blk)
        y = -SAFE_H / 2 + 0.08
        xs = np.linspace(-config.frame_width / 2 + 0.6, config.frame_width / 2 - 0.4, 41)
        xp = SAFE_W / 2 + 1.6
        w = lambda x: 0.9 * np.exp(-((x - xp) / 0.35) ** 2)  # noqa: E731
        self.add(Line([xs[0], y, 0], [xs[-1], y, 0]).set_stroke(WHITE, width=2.5, opacity=0.8))
        self.add(Dot([xs[0], y, 0], radius=0.09, color=WHITE))
        for x in xs[1:]:
            self.add(Dot([x, y, 0], radius=0.035 + 0.05 * w(x) / 0.9,
                         color=YELLOW if w(x) > 0.1 else GREY_B).set_opacity(0.9))
        self.add(VMobject().set_points_smoothly([[x, y + 0.08 + w(x), 0] for x in np.linspace(xp - 1.4, xp + 1.4, 80)])
                 .set_stroke(YELLOW, width=3))
        self.add(Arc(radius=0.7, start_angle=np.pi * 0.75, angle=np.pi * 0.5, arc_center=[xp + 0.7, y, 0])
                 .set_stroke(ORANGE, width=5))
