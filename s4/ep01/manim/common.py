"""Shared look + narration clock for every segment scene of S4 EP01 (Instant-NGP).

Style is carried over from StyleA in the pilot's manim/samples.py (repo root, not tracked):
near-black background, BLUE_C / TEAL_C / RED_C level colours, YELLOW highlight,
GREY_A body text, Microsoft JhengHei for Chinese, MathTex (no Chinese inside!) for formulas.

Narration clock
---------------
Each segment N is one scene ``class SegN(SegScene)`` with ``SEG = N``.
Its video covers absolute track time [seg_start(N), seg_start(N+1)) where
seg_start(N) = start of the first sentence of segment N (segment 1 starts at 0)
and the last segment ends at last_sentence.end + 2 s.  Boundaries are rounded to
whole frames on the *absolute* track, so the nine mp4 files concatenate with no drift.

    self.cue("s4_03")            # wait until sentence s4_03 starts (relative to this segment)
    self.cue("s4_03", lead=0.3)  # ... start 0.3 s before the voice
    self.span("s4_03")           # seconds from s4_03 start to the next sentence start
    self.left("s4_03")           # seconds still available before the sentence after s4_03 starts
    self.finish()                # pad to the exact segment length

A cue that is reached more than 0.15 s late is appended to
C:/Users/user/Videos/manim/overrun_seg<N>.log (rendering continues).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from manim import *  # noqa: F401,F403

# ---- Pillow 13 x Manim 0.22 ImageMobject fix (moved here from seg3.py so every segment gets it) ----
# manim/camera/camera.py display_image_mobject() calls Image.fromarray(np.zeros((h, w)), mode="RGBA")
# with a 2-D float64 array, which recent Pillow rejects ("Invalid mode for data type").  Patch only the
# name `Image` inside manim.camera.camera so that call receives a uint8 (h, w, 4) array instead.
import manim.camera.camera as _mcam  # noqa: E402
from PIL import Image as _PILImage  # noqa: E402


class _PILImageProxy:
    def __getattr__(self, name):
        return getattr(_PILImage, name)

    @staticmethod
    def fromarray(arr, mode=None):
        if mode == "RGBA":
            a = np.asarray(arr)
            if a.ndim == 2:
                a = np.repeat(a[..., None], 4, axis=2)
            return _PILImage.fromarray(np.ascontiguousarray(a.astype(np.uint8)))
        return _PILImage.fromarray(arr) if mode is None else _PILImage.fromarray(arr, mode)


_mcam.Image = _PILImageProxy()

# Cached partial movies make Manim advance its clock by the *unquantised* run time,
# which would shift every later cue.  Cue maths below assumes uncached rendering.
config.disable_caching = True

HERE = Path(__file__).resolve().parent
EP_DIR = HERE.parent
LOG_DIR = Path("C:/Users/user/Videos/manim")
OVERRUN_TOL = 0.15   # seconds a cue may be late before it is logged

# ------------------------------------------------------------------ style (from StyleA)
BG = "#0d0d0d"
ZH = "Microsoft JhengHei"          # Chinese text font (StyleA); "Noto Sans TC" also installed
TXT = GREY_A                         # body text
DIM = GREY_B                         # secondary text / axes
HL = YELLOW                          # highlight / query colour in StyleA
LEVEL_COLORS = [BLUE_C, TEAL_C, RED_C]   # coarse, mid, fine
ONE2ONE = BLUE_C                      # "1 : 1" levels
HASHED = YELLOW                       # hashed levels

FS_TITLE = 40
FS_BODY = 30
FS_LABEL = 24
FS_SMALL = 20
FS_TAG = 20

SW_THIN = 1.5
SW_GRID = 2.5
SW_MAIN = 4

# ------------------------------------------------------------------ safe area
# 1920x1080 frame = 14.22 x 8 units.  5 % margin on every side, bottom 12 % kept
# free for YouTube captions.
FRAME_W, FRAME_H = config.frame_width, config.frame_height
SAFE_LEFT = -FRAME_W / 2 + 0.05 * FRAME_W
SAFE_RIGHT = FRAME_W / 2 - 0.05 * FRAME_W
SAFE_TOP = FRAME_H / 2 - 0.05 * FRAME_H
SAFE_BOTTOM = -FRAME_H / 2 + 0.12 * FRAME_H


def zh(text, size=FS_BODY, color=TXT, **kw):
    """Chinese/mixed text in the house font."""
    return Text(text, font=ZH, font_size=size, color=color, **kw)


def zh_markup(markup, size=FS_BODY, color=TXT, **kw):
    """Pango markup text; use <sub>/<sup> for N<sub>min</sub>, 2<sup>14</sup> next to Chinese."""
    return MarkupText(markup, font=ZH, font_size=size, color=color, **kw)


def fmt_int(n: int) -> str:
    """2654435761 -> '2 654 435 761' (thin groups, like the paper)."""
    return f"{n:,}".replace(",", " ")


# ------------------------------------------------------------------ components
def vertex_grid(n_cells: int, size: float, color, dot_r=None, stroke=SW_GRID):
    """Square grid of n_cells x n_cells cells, (n_cells+1)^2 vertex dots.

    Returns VGroup(lines, dots).  ``grid.dot_at(i, j)`` is the Dot of integer vertex
    (i, j) (i = x to the right, j = y upwards, origin bottom-left) and
    ``grid.vertex(i, j)`` its current centre, so both survive move/scale.
    """
    h = size / n_cells
    lines = VGroup()
    for k in range(n_cells + 1):
        lines.add(Line([k * h, 0, 0], [k * h, size, 0]))
        lines.add(Line([0, k * h, 0], [size, k * h, 0]))
    lines.set_stroke(color, stroke, opacity=0.75)
    r = dot_r if dot_r is not None else min(0.06, 0.28 * h)
    dot_group = VGroup(*[Dot([i * h, j * h, 0], radius=r, color=color)
                         for j in range(n_cells + 1) for i in range(n_cells + 1)])
    g = VGroup(lines, dot_group)
    g.n_cells = n_cells
    g.dot_at = lambda i, j, _g=g: _g[1][j * (_g.n_cells + 1) + i]
    g.vertex = lambda i, j, _g=g: _g.dot_at(i, j).get_center()
    g.vertices = [(i, j) for j in range(n_cells + 1) for i in range(n_cells + 1)]
    g.move_to(ORIGIN)
    return g


def hash_table(rows: int, cols: int, cell_w=0.42, cell_h=0.3, color=GREY_B,
               fill=None, index_labels=True, label_size=FS_SMALL):
    """Vertical table of ``rows`` rows x ``cols`` feature cells (the hash table).

    Row 0 is on top.  ``tab.row(r)`` returns the VGroup of cells in row r,
    ``tab.row_left(r)`` the point left of its index label (where lines attach).
    """
    cells = VGroup()
    for r in range(rows):
        for c in range(cols):
            sq = Rectangle(width=cell_w, height=cell_h)
            sq.set_stroke(color, SW_THIN + 0.5).set_fill(fill or color, 0.12 if fill is None else 0.35)
            sq.move_to([c * cell_w, -r * cell_h, 0])
            cells.add(sq)
    labels = VGroup()
    if index_labels:
        for r in range(rows):
            t = Text(str(r), font=ZH, font_size=label_size, color=DIM)
            t.next_to(cells[r * cols], LEFT, buff=0.1)
            labels.add(t)
    tab = VGroup(cells, labels)
    tab.rows, tab.cols = rows, cols
    tab.row = lambda r, _t=tab: VGroup(*_t[0][r * cols:(r + 1) * cols])

    def row_left(r, _t=tab):
        """Attach point for row r: left of the index-label column (so lines never cross a digit)."""
        p = _t[0][r * cols].get_left()
        if len(_t[1]):
            p[0] = _t[1].get_left()[0] - 0.06
        return p

    tab.row_left = row_left
    tab.move_to(ORIGIN)
    return tab


def source_tag(text: str):
    """Paper citation, small, pinned to the bottom-right of the safe area."""
    t = Text(text, font=ZH, font_size=FS_TAG, color=DIM)
    t.move_to([SAFE_RIGHT - t.width / 2, SAFE_BOTTOM + t.height / 2 + 0.03, 0])   # +0.03: descenders clear y = 951 px
    t.set_z_index(20)
    return t


_KIND_COLORS = {"自算": TEAL_B, "自製實驗": ORANGE, "示意": GREY_B,
                "Computed": TEAL_B, "Our experiment": ORANGE, "Illustration": GREY_B}


def kind_tag(kind: str, extra: str = ""):
    """Provenance pill: 自算 / 自製實驗 / 示意 (+ optional detail), pinned top-right."""
    col = _KIND_COLORS.get(kind, GREY_B)
    word = Text(kind, font=ZH, font_size=FS_TAG, color=col, weight=BOLD)
    box = SurroundingRectangle(word, buff=0.08, corner_radius=0.08, color=col, stroke_width=1.5)
    g = VGroup(box, word)
    if extra:
        g.add(Text(extra, font=ZH, font_size=FS_TAG, color=DIM).next_to(box, RIGHT, buff=0.15))
    g.move_to([SAFE_RIGHT - g.width / 2, SAFE_TOP - g.height / 2, 0])
    g.set_z_index(20)
    return g


# ------------------------------------------------------------------ timeline
from timeline import SEG_TAIL, Timeline, load_timings  # noqa: E402,F401


class SegScene(Scene):
    """Base class: one scene per narration segment.  Subclasses set ``SEG``."""

    SEG: int = 0

    def setup(self):
        super().setup()
        self.camera.background_color = BG
        self.fps = config.frame_rate
        self.tl = Timeline(load_timings(), self.fps)
        if self.SEG not in self.tl.segs:
            raise ValueError(f"segment {self.SEG} not in timeline")
        self.f0 = self.tl.frame(self.tl.seg_start(self.SEG))
        self.total_frames = self.tl.seg_frames(self.SEG)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.overrun_log = LOG_DIR / f"overrun_seg{self.SEG}.log"
        if self.overrun_log.exists():
            self.overrun_log.unlink()
        print(f"[SegScene] seg {self.SEG}: timings={load_timings.source} "
              f"frames={self.total_frames} ({self.total_frames / self.fps:.3f} s)")

    # -------- clock
    def now(self) -> float:
        """Seconds since the start of this segment (frame-exact)."""
        return self.cur_frame() / self.fps

    def cur_frame(self) -> int:
        return int(round(self.renderer.time * self.fps))

    def rel(self, sid) -> float:
        """Start of sentence ``sid`` relative to this segment."""
        return self.tl.by_id[sid]["start"] - self.f0 / self.fps

    def span(self, sid) -> float:
        """Seconds from the start of ``sid`` to the start of the next sentence (or segment end)."""
        return self.tl.next_start(sid) - self.tl.by_id[sid]["start"]

    def dur(self, sid) -> float:
        """Spoken length of ``sid`` only."""
        return self.tl.by_id[sid]["dur"]

    def left(self, sid) -> float:
        """Seconds from *now* until the sentence after ``sid`` starts (>= 0)."""
        return max(0.0, self.tl.next_start(sid) - self.f0 / self.fps - self.now())

    def fit(self, sid, *weights, fill: float = 0.9):
        """Split ``fill`` x (time left in sentence ``sid``) into run times ∝ ``weights``.

        Call it right after ``self.cue(sid)``.  Example:
            a, b, c = self.fit("s4_03", 2, 1, 1)   # three plays filling 90 % of the sentence
        """
        avail = self.left(sid) * fill
        s = float(sum(weights))
        return [max(1 / self.fps, avail * w / s) for w in weights]

    def _wait_frames(self, n: int):
        if n <= 0:
            return
        dynamic = bool(self.always_update_mobjects or self.updaters or any(
            m.has_time_based_updater() for m in self.get_mobject_family_members()))
        # Manim: static waits write int(d*fps) frames, animated waits ceil(d*fps).
        if dynamic:
            self.wait(n / self.fps - 1e-4, frozen_frame=False)
        else:
            self.wait(n / self.fps + 1e-4, frozen_frame=True)

    def _log_overrun(self, what, late):
        with open(self.overrun_log, "a", encoding="utf-8") as f:
            f.write(f"seg{self.SEG}\t{what}\tlate {late:.3f} s\tat {self.now():.3f} s\n")
        print(f"[SegScene] OVERRUN {what}: late {late:.3f} s")

    def cue(self, sid, lead: float = 0.0):
        """Block until sentence ``sid`` starts (minus ``lead`` seconds)."""
        if sid not in self.tl.by_id:
            raise KeyError(sid)
        target = self.rel(sid) - lead
        target_frame = int(round(target * self.fps))
        late = self.now() - target
        if late > OVERRUN_TOL:
            self._log_overrun(sid, late)
        self._wait_frames(target_frame - self.cur_frame())

    def finish(self):
        """Pad the scene to exactly the segment length."""
        n = self.total_frames - self.cur_frame()
        if n < 0:
            self._log_overrun("END", -n / self.fps)
        self._wait_frames(n)
