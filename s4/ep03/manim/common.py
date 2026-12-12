"""Shared look + narration clock for every segment scene of S4 EP03 (Mip-NeRF 360: the budget for unbounded scenes).

Style is carried over from StyleA in the pilot's manim/samples.py (repo root, not tracked):
near-black background, BLUE_C / TEAL_C / RED_C level colours, YELLOW highlight,
GREY_A body text, Microsoft JhengHei for Chinese, MathTex (no Chinese inside!) for formulas.

Narration clock
---------------
Each segment N is one scene ``class SegN(SegScene)`` with ``SEG = N``.
Its video covers absolute track time [seg_start(N), seg_start(N+1)) where
seg_start(N) = start of the first sentence of segment N (segment 1 starts at 0)
and the last segment ends at last_sentence.end + SEG_TAIL (see timeline.py).  Boundaries are rounded to
whole frames on the *absolute* track, so the segment mp4 files concatenate with no drift.

    self.cue("s4_03")            # wait until sentence s4_03 starts (relative to this segment)
    self.cue("s4_03", lead=0.3)  # ... start 0.3 s before the voice
    self.span("s4_03")           # seconds from s4_03 start to the next sentence start
    self.left("s4_03")           # seconds still available before the sentence after s4_03 starts
    self.finish()                # pad to the exact segment length

A cue that is reached more than 0.15 s late is appended to
C:/Users/user/Videos/manim/s4e03/overrun_seg<N>.log (rendering continues).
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
LOG_DIR = Path("C:/Users/user/Videos/manim/s4e03")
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


_TAG_STROKE_PAD = 0.02   # see kind_tag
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
    # the 1.5 pt box stroke is ~2 px wide at 1080p and sticks out ~1 px beyond the box outline: pull the pill in by
    # _TAG_STROKE_PAD (0.02 unit = 2.7 px) from the top, and from the right too when the box is the right-most item (no
    # detail text), so the stroke, not just the outline, stays inside the safe area
    g.move_to([SAFE_RIGHT - g.width / 2 - (0.0 if extra else _TAG_STROKE_PAD), SAFE_TOP - g.height / 2 - _TAG_STROKE_PAD, 0])
    g.set_z_index(20)
    return g


# ------------------------------------------------------------------ timeline
from timeline import SEG_TAIL, Timeline, load_timings  # noqa: E402,F401


_CUR_SCENE = None   # the scene being built (set in SegScene.setup); the layout helpers below read its clock


class SegScene(Scene):
    """Base class: one scene per narration segment.  Subclasses set ``SEG``."""

    SEG: int = 0

    def setup(self):
        super().setup()
        global _CUR_SCENE
        _CUR_SCENE = self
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


# ------------------------------------------------------------------ episode 3 additions (shared helpers)
EXP_DIR = EP_DIR / "exp"            # our own experiment outputs (see exp/SPEC.md)
en = zh                             # readability alias: on-screen text is English
en_markup = zh_markup

_KIND_COLORS.update({"Our reading": PURPLE_B, "Paper": BLUE_B, "Redrawn": BLUE_B, "Redrawn from": BLUE_B})


def image_mob(src, height=None, width=None):
    """ImageMobject from a numpy array or an image path (relative paths resolve against exp/)."""
    if not isinstance(src, np.ndarray):
        p = Path(src)
        if not p.is_absolute():
            p = EXP_DIR / p
        src = np.asarray(_PILImage.open(p).convert("RGBA"))
    m = ImageMobject(np.ascontiguousarray(src))
    if height is not None:
        m.scale_to_fit_height(height)
    elif width is not None:
        m.scale_to_fit_width(width)
    return m


def _check_safe(self, where):
    """Print every top-level mobject that leaves the safe area (render-time layout check)."""
    for m in self.mobjects:
        if m.width < 1e-6 and m.height < 1e-6:
            continue
        l, r = m.get_left()[0], m.get_right()[0]
        b, t = m.get_bottom()[1], m.get_top()[1]
        if l < SAFE_LEFT - 0.01 or r > SAFE_RIGHT + 0.01 or b < SAFE_BOTTOM - 0.01 or t > SAFE_TOP + 0.01:
            print(f"[seg{self.SEG}] SAFE-AREA {where}: {type(m).__name__} "
                  f"x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")


SegScene.check_safe = _check_safe


# ---- experiment data that may not exist yet (formal runs finish after scene work starts) ----
def need(rel):
    """Return exp/<rel> as a Path if it exists; otherwise print a loud marker and return None.

    Never substitute invented numbers or images: draw ``pending_box`` instead, so a missing
    input is visible in the frame and greppable in the render log ("MISSING-DATA").
    """
    p = EXP_DIR / rel
    if p.exists():
        return p
    print(f"MISSING-DATA {rel}")
    return None


def pending_box(width, height, label="DATA PENDING"):
    """Magenta placeholder for an experiment output that has not been produced yet."""
    r = Rectangle(width=width, height=height, color=PURE_RED, stroke_width=3)
    r.set_fill("#ff00ff", opacity=0.35)
    t = Text(label, font=ZH, font_size=FS_LABEL, color=WHITE, weight=BOLD)
    if t.width > width * 0.9:
        t.scale_to_fit_width(width * 0.9)
    return VGroup(r, t.move_to(r))


# ---- shared helpers requested by the segment authors (2026-12-02; additions only) ----
import os as _os  # noqa: E402

PILImage = _PILImage                # public aliases (underscore names are not exported by import *)
KIND_COLORS = _KIND_COLORS

if _os.environ.get("EP03_EXP_DIR"):
    # Layout tests with stand-in files OUTSIDE exp/.  Never set this for a deliverable render.
    EXP_DIR = Path(_os.environ["EP03_EXP_DIR"])
    print(f"TEST-OVERRIDE EXP_DIR = {EXP_DIR}  (stand-in data: this render is NOT deliverable)")


def need(rel, fallback=None):  # noqa: F811  (extends the version above)
    """exp/<rel> if it exists.  Otherwise print "MISSING-DATA <rel>" and return exp/<fallback>
    when that exists (also logged as "FALLBACK"), else None.  A fallback must be another output
    of our own experiments showing the same thing; never an invented file."""
    p = EXP_DIR / rel
    if p.exists():
        return p
    print(f"MISSING-DATA {rel}")
    if fallback is not None:
        q = EXP_DIR / fallback
        if q.exists():
            print(f"FALLBACK {rel} -> {fallback}")
            return q
        print(f"MISSING-DATA {fallback}")
    return None


def inline_tag(kind: str, extra: str = ""):
    """The kind_tag pill, but free to place (centred on the origin): use it when one frame mixes
    two kinds of source, next to the thing it labels.  The top-right corner keeps kind_tag."""
    g = kind_tag(kind, extra)
    g.move_to(ORIGIN)
    return g


def dim_veil(opacity=0.6):
    """Safe-area-sized background-coloured sheet to dim what is below it (set its z_index)."""
    r = Rectangle(width=SAFE_RIGHT - SAFE_LEFT, height=SAFE_TOP - SAFE_BOTTOM,
                  stroke_width=0, fill_color=BG, fill_opacity=opacity)
    r.move_to([(SAFE_LEFT + SAFE_RIGHT) / 2, (SAFE_TOP + SAFE_BOTTOM) / 2, 0])
    return r


def _swap_tag(self, old, new, run_time):
    """Replace one source/kind tag by another without a frame where both overlap."""
    if old is not None:
        self.play(FadeOut(old), run_time=run_time / 2)
        self.play(FadeIn(new), run_time=run_time / 2)
    else:
        self.play(FadeIn(new), run_time=run_time)


SegScene.swap_tag = _swap_tag


def overlaps(where, named, pad=0.0):
    """Pairwise bounding-box check for labels.  ``named`` = [(name, mobject), ...].
    Prints "OVERLAP <where>: a x b" for every intersecting pair and returns the list."""
    hits = []
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            (na, a), (nb, b) = named[i], named[j]
            if (a.get_left()[0] - pad < b.get_right()[0] and b.get_left()[0] - pad < a.get_right()[0]
                    and a.get_bottom()[1] - pad < b.get_top()[1] and b.get_bottom()[1] - pad < a.get_top()[1]):
                hits.append((na, nb))
                print(f"OVERLAP {where}: {na} x {nb}")
    return hits

# ---- ep03 palette (decided 2026-12-11 after the seg2 / seg5 pilot review; see README) ----
# Semantic colours, never reused for anything else in this episode:
SPACE_C = GREEN_C     # the space budget (contraction)
SAMPLE_C = RED_C      # the sample budget; every drawn ray sample point uses the red family
WEIGHT_C = YELLOW     # the weight budget; same colour as w on purpose
# Experiment variants use NON-semantic colours and always carry their letter (a)/(b)/(c):
VAR_A = GREY_B        # (a) small box
VAR_B = "#959595"     # (b) huge box
VAR_C = "#ff8fc7"     # (c) contraction + disparity spacing  (pink: not a budget colour, not a tag colour)
VAR_COLORS = {"a": VAR_A, "b": VAR_B, "c": VAR_C}


# =====================================================================================================
# Layout self-check helpers (S5 round 2 on).  Every violation prints one line that starts with a banned
# word (OVERLAP gap: / MISMATCH dwell: / OVERLAP xfade:), so a render log containing any of them is rejected.
# Informational lines start with "[layout]" and never contain a banned word.  See README, section
# "版面自檢 helper".
# =====================================================================================================
MIN_GAP = 0.12                      # manim units: smallest allowed distance between two visible outlines
DWELL_MIN, DWELL_MAX, DWELL_CARD = 2.5, 4.0, 4.0   # seconds; see required_dwell()


def _now_s(scene=None) -> float:
    """Exact scene time in seconds (renderer.time; the same clock SegScene.cue() uses), or -1 without a scene."""
    sc = scene if scene is not None else _CUR_SCENE
    return float(sc.renderer.time) if sc is not None else -1.0


# ---- naming / text extraction ------------------------------------------------------------------------
def _texts(m):
    """Raw strings of every Text / MarkupText / MathTex inside ``m`` (a text object is not descended into)."""
    import re
    if isinstance(m, (SingleStringMathTex, MathTex)):
        return [m.tex_string]
    if isinstance(m, (Text, MarkupText)):
        return [re.sub(r"<[^>]+>", "", getattr(m, "original_text", None) or m.text)]   # .text has its spaces stripped
    out = []
    for s in m.submobjects:
        out.extend(_texts(s))
    return out


def _label(m, limit=32):
    s = " ".join(t.strip() for t in _texts(m) if t.strip())
    s = (s[:limit] + "...") if len(s) > limit else s
    return f'"{s}"' if s else type(m).__name__


def _named(items):
    """Accept [mob, ...] or [(name, mob), ...] -> [(name, mob), ...]."""
    out = []
    for it in items:
        out.append(it if isinstance(it, tuple) else (_label(it), it))
    return out


# ---- gap: true distance between the visible outlines of two mobjects ----------------------------------
def _outline(x, step=0.04):
    """Points along every cubic Bezier piece of VMobject ``x``, about one point per ``step`` units."""
    n = len(x.points) // 4 * 4
    if n == 0:
        return np.zeros((0, 2))
    c = x.points[:n].reshape(-1, 4, 3)[:, :, :2]
    seg = np.linalg.norm(np.diff(c, axis=1), axis=2).sum(axis=1)
    out = []
    for cur, L in zip(c, seg):
        k = int(min(400, max(3, np.ceil(L / step) + 1)))
        t = np.linspace(0, 1, k)[:, None]
        out.append((1 - t) ** 3 * cur[0] + 3 * (1 - t) ** 2 * t * cur[1] + 3 * (1 - t) * t ** 2 * cur[2] + t ** 3 * cur[3])
    return np.vstack(out)


def _parts(m):
    """Leaf shapes of ``m``: glyph boxes (text, images) and sampled outline points (every other VMobject)."""
    boxes, pts = [], []
    for x in m.get_family():
        if x.get_num_points() == 0:   # pure groups only; a shape that has points AND children (Arrow shaft + tip) is measured too
            continue
        if isinstance(x, VMobjectFromSVGPath) or not isinstance(x, VMobject):
            boxes.append((x.get_left()[0], x.get_right()[0], x.get_bottom()[1], x.get_top()[1]))
        else:
            pts.append(_outline(x))
    return boxes, (np.vstack(pts) if pts else np.zeros((0, 2)))


def _box_pts(box, pts):
    l, r, b, t = box
    dx = np.maximum(np.maximum(l - pts[:, 0], pts[:, 0] - r), 0.0)
    dy = np.maximum(np.maximum(b - pts[:, 1], pts[:, 1] - t), 0.0)
    return float(np.hypot(dx, dy).min())


def gap(a, b):
    """Smallest distance between the visible parts of two mobjects: glyph boxes vs glyph boxes / outline points,
    outlines vs outlines (a line near text is measured to the glyph box, not to a group bounding box).
    (Same as seg3.py's gap; the outline sampling is denser now: ~1 point per 0.04 units instead of 48 per shape,
    so a long frame edge no longer hides a pill that is too close.)"""
    ba, pa = _parts(a)
    bb, pb = _parts(b)
    best = 1e9
    for (l1, r1, b1, t1) in ba:
        for (l2, r2, b2, t2) in bb:
            dx = max(l1 - r2, l2 - r1, 0.0)
            dy = max(b1 - t2, b2 - t1, 0.0)
            best = min(best, float(np.hypot(dx, dy)))
        if len(pb):
            best = min(best, _box_pts((l1, r1, b1, t1), pb))
    if len(pa):
        for bx in bb:
            best = min(best, _box_pts(bx, pa))
        if len(pb):
            step = max(1, int(4e6 // len(pb)))           # chunked so a big graph cannot exhaust memory
            for i in range(0, len(pa), step):
                p = pa[i:i + step]
                d = np.hypot(p[:, None, 0] - pb[None, :, 0], p[:, None, 1] - pb[None, :, 1])
                best = min(best, float(d.min()))
    return best


def chk(where, named, m=MIN_GAP, allow=False, scene=None):
    """Check every pairwise outline gap in ``named`` = [(name, mobject), ...] against ``m`` (default MIN_GAP = 0.12).

    A pair closer than ``m`` prints 'OVERLAP gap: <where>: a x b = d < m @ t=<scene time>s'.
    ``allow`` waives the check for this call: True, or a reason string (preferred).  A waived pair still prints an
    information line ('[layout] gap waived ...', no banned word).  A smaller threshold for one deliberate close pair
    is ``m=0.06, allow="why"``: the pair is then judged against 0.06 and the reason is logged.
    Returns the list of (name_a, name_b, distance) that were too close (empty when waived or fine)."""
    t = _now_s(scene)
    named = _named(named)
    bad = []
    for i in range(len(named)):
        for j in range(i + 1, len(named)):
            (na, a), (nb, b) = named[i], named[j]
            g = gap(a, b)
            if g >= m - 1e-6:
                print(f"[layout] gap ok {where}: {na} | {nb} = {g:.3f} (min {m:.2f}) @ t={t:.2f}s")
            elif allow:
                why = allow if isinstance(allow, str) else "no reason given"
                print(f"[layout] gap waived {where}: {na} | {nb} = {g:.3f} (min {m:.2f}) because: {why} @ t={t:.2f}s")
            else:
                print(f"OVERLAP gap: {where}: {na} x {nb} = {g:.3f} < {m:.2f} @ t={t:.2f}s")
                bad.append((na, nb, g))
    return bad


# ---- dwell: how long a piece of text is fully visible ------------------------------------------------
def required_dwell(words: int, card: bool = False) -> float:
    """min(4.0, max(2.5, words / 3)) seconds; a card (end-of-segment / comparison card) always 4.0."""
    return DWELL_CARD if card else min(DWELL_MAX, max(DWELL_MIN, words / 3.0))


def _dwell_list(scene):
    if not hasattr(scene, "_dwell"):
        scene._dwell = []
    return scene._dwell


def dwell_on(scene, mob, label=None, words=None, card=False):
    """Call right AFTER the play that fades ``mob`` in: records the scene time as 'fully visible from now'.
    ``words`` overrides the word count (default: whitespace-split words of every Text / MarkupText / MathTex in
    ``mob``).  ``card=True`` for end-of-segment cards and comparison cards (needs >= 4.0 s)."""
    w = words if words is not None else sum(len(s.split()) for s in _texts(mob))
    _dwell_list(scene).append({"mob": mob, "label": label or _label(mob), "words": w, "card": card,
                               "on": _now_s(scene), "off": None})
    return mob


def dwell_off(scene, mob, _warn=True):
    """Call right BEFORE the play that fades ``mob`` out, transforms it, or removes it."""
    for e in reversed(_dwell_list(scene)):
        if e["mob"] is mob and e["off"] is None:
            e["off"] = _now_s(scene)
            return True
    if _warn:
        print(f"[layout] dwell_off: {_label(mob)} was never registered with dwell_on")
    return False


def dwell_report(scene, end=None):
    """Call once at the very end of construct(), AFTER self.finish(): one line per registered text.
    Anything not yet dwell_off'd counts until ``end`` (default: the scene time now = the end of the video).
    A text shown for less than required prints 'MISMATCH dwell: <text> shown X s < required Y s'.
    Returns the number of short items."""
    t_end = _now_s(scene) if end is None else end
    short = 0
    for e in _dwell_list(scene):
        t1 = e["off"] if e["off"] is not None else t_end
        shown = t1 - e["on"]
        req = required_dwell(e["words"], e["card"])
        info = f'{e["label"]} shown {shown:.2f} s, required {req:.2f} s (words={e["words"]}, card={e["card"]}, from t={e["on"]:.2f}s)'
        if shown >= req - 1e-6:
            print(f"[layout] dwell ok: {info}")
        else:
            print(f"MISMATCH dwell: {info}")
            short += 1
    return short


def fade_in_text(scene, mob, run_time=0.5, label=None, words=None, card=False, **play_kw):
    """FadeIn ``mob`` for ``run_time`` s, then dwell_on.  Returns ``mob``."""
    scene.play(FadeIn(mob), run_time=run_time, **play_kw)
    return dwell_on(scene, mob, label=label, words=words, card=card)


def fade_out_text(scene, mob, run_time=0.4, **play_kw):
    """dwell_off, then FadeOut ``mob`` for ``run_time`` s."""
    dwell_off(scene, mob)
    scene.play(FadeOut(mob), run_time=run_time, **play_kw)
    return mob


# ---- cross-fade: things leaving and arriving in the SAME play must not share space --------------------
def _bbox(m):
    return m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]


def chk_xfade(outs, ins, label="", pad=MIN_GAP, scene=None):
    """``outs``: mobjects that fade out in one play; ``ins``: mobjects that fade in OR move to a place in that SAME
    play (pass them already at the TARGET position, e.g. ``m.copy().move_to(p)``).  If the bounding box of any out
    comes within ``pad`` (= MIN_GAP) of any in, print 'OVERLAP xfade: <label>: a x b'; the two would be on screen
    together and look like a double exposure.  Items may be mobjects or (name, mobject).  Returns the clashing pairs."""
    t = _now_s(scene)
    bad = []
    for na, a in _named(outs):
        for nb, b in _named(ins):
            l1, r1, b1, t1 = _bbox(a)
            l2, r2, b2, t2 = _bbox(b)
            if l1 - pad < r2 and l2 - pad < r1 and b1 - pad < t2 and b2 - pad < t1:
                print(f"OVERLAP xfade: {label}: {na} (out) x {nb} (in) within {pad:.2f} @ t={t:.2f}s")
                bad.append((na, nb))
    if not bad:
        print(f"[layout] xfade ok {label}: {len(_named(outs))} out / {len(_named(ins))} in @ t={t:.2f}s")
    return bad


def swap(scene, outs, ins, t_out=0.4, t_in=0.4, label="", card=False):
    """Safe replacement: first FadeOut ``outs`` (``t_out`` s), then FadeIn ``ins`` (``t_in`` s) in two consecutive
    plays, so the two sets are never on screen together.  Texts in ``outs`` that were dwell_on'd get their dwell_off
    here, texts in ``ins`` get dwell_on (``card=True`` marks them as cards: >= 4.0 s).
    Use swap() when the new content sits where the old one was (or near it); use SegScene.swap_tag for the single
    kind/source tag in the corners (same idea, half/half of one run time).  Either side may be empty."""
    outs, ins = list(outs), list(ins)
    for o in outs:
        dwell_off(scene, o, _warn=False)
    if outs:
        scene.play(*[FadeOut(o) for o in outs], run_time=t_out)
    if ins:
        scene.play(*[FadeIn(i) for i in ins], run_time=t_in)
    for i in ins:
        if _texts(i):
            dwell_on(scene, i, card=card)


# ---- pills --------------------------------------------------------------------------------------------
def pill(kind, extra=""):
    """Provenance pill (centred on origin) with an opaque background so it can sit on a border."""
    g = inline_tag(kind, extra)
    back = Rectangle(width=g.width + 0.08, height=g[0].height, stroke_width=0, fill_color=BG, fill_opacity=1)
    back.move_to(g.get_center())
    g = VGroup(back, *g)
    g.set_z_index(15)
    return g


def _on_edge(g, frame, side, align, inset, off):
    """Place ``g`` on ``frame``'s ``side`` edge: ``off=None`` centres it on the line, a number puts its near edge
    that far INSIDE the line.  ``inset`` is the distance of the pill's near end from the corner (along the edge)."""
    l, r, b, t = _bbox(frame)
    horiz = np.array_equal(side, UP) or np.array_equal(side, DOWN)
    if horiz:
        up = np.array_equal(side, UP)
        edge = t if up else b
        cy = edge if off is None else (edge - g.height / 2 - off if up else edge + g.height / 2 + off)
        if np.array_equal(align, LEFT):
            cx = l + inset + g.width / 2
        elif np.array_equal(align, RIGHT):
            cx = r - inset - g.width / 2
        else:
            cx = (l + r) / 2
    else:
        left = np.array_equal(side, LEFT)
        edge = l if left else r
        cx = edge if off is None else (edge + g.width / 2 + off if left else edge - g.width / 2 - off)
        if np.array_equal(align, UP):
            cy = t - inset - g.height / 2
        elif np.array_equal(align, DOWN):
            cy = b + inset + g.height / 2
        else:
            cy = (b + t) / 2
    g.move_to([cx, cy, 0])
    return g


def pill_on_frame(pill, frame, side=UP, align=LEFT, inset=0.25):
    """Put ``pill`` ON the frame line: its centre sits on the edge ``side`` of ``frame`` (UP/DOWN/LEFT/RIGHT), shifted
    ``inset`` units from the corner toward the ``align`` end (LEFT/RIGHT for a horizontal edge, UP/DOWN for a vertical
    one; ORIGIN centres it).  The pill's opaque back plate hides the line behind it, so the frame appears to pass
    THROUGH the pill instead of touching it.  The pill is raised above the frame (z_index) when needed.  Returns it."""
    _on_edge(pill, frame, side, align, inset, None)
    pill.set_z_index(max(pill.z_index, frame.z_index + 1))
    return pill


def pill_inside(pill, frame, side=UP, align=LEFT, inset=0.25, margin=MIN_GAP + 0.02):
    """Put ``pill`` INSIDE ``frame`` against edge ``side``: the pill's near edge is ``margin`` units (default
    MIN_GAP + 0.02 for the frame's stroke) away from the frame line, ``inset`` from the corner as in pill_on_frame.
    Returns it.  ``inset`` has a floor of ``margin``: the pill's near end must stay at least ``margin`` away from the
    frame's perpendicular edge too (a smaller inset would put the pill in the frame's corner, touching two lines);
    with the default margin that floor is MIN_GAP + 0.02 = 0.14."""
    return _on_edge(pill, frame, side, align, max(inset, margin), margin)


def put_right(g, x_right, y):
    g.move_to([x_right - g.width / 2, y, 0])
    return g


def put_left(g, x_left, y):
    g.move_to([x_left + g.width / 2, y, 0])
    return g


def camera_icon(w=0.5, color=TXT):
    body = Rectangle(width=w, height=w * 0.62, stroke_color=color, stroke_width=3, fill_color=color, fill_opacity=0.2)
    lens = Polygon([0, 0, 0], [w * 0.38, w * 0.26, 0], [w * 0.38, -w * 0.26, 0],
                   stroke_color=color, stroke_width=3, fill_color=color, fill_opacity=0.2)
    lens.next_to(body, RIGHT, buff=0)
    return VGroup(body, lens)
