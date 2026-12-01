"""Generate the synthetic 1024x1024 test poster used by all experiments.

Layout (each quadrant 512 x 512):
  top-left     : Mandelbrot set, smooth (continuous escape-time) colouring, 2x supersampled
  top-right    : text block, English only, font sizes from 64 px down to 8 px
                 (until 2026-11-26 it mixed Chinese and English; that version is in ../zh_version/exp/)
  bottom-left  : zone plate (concentric rings whose frequency rises with radius)
                 + a band of vertical stripes whose period shrinks from 32 px to 2 px
  bottom-right : smooth 2-D colour gradient with solid, non-antialiased geometric shapes

Everything is computed here; no external image, logo, person or third-party artwork.
Fixed seed (only used for the small random scatter of dots), so the output is byte-identical
across runs given the same Pillow / numpy / font versions.

Usage:  python make_poster.py [--out input/poster.png] [--size 1024]
"""
import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "C:/Windows/Fonts/msjh.ttc"  # Microsoft JhengHei (sans-serif; its Latin glyphs are used)
SEED = 0


def cosine_palette(t):
    """Smooth periodic palette, t in R -> RGB in [0,1] (our own choice of coefficients)."""
    a = np.array([0.50, 0.50, 0.50])
    b = np.array([0.50, 0.45, 0.40])
    c = np.array([1.00, 1.00, 1.00])
    d = np.array([0.00, 0.15, 0.30])
    return a + b * np.cos(2 * np.pi * (c * t[..., None] + d))


def mandelbrot(w, h, center=(-0.62, 0.0), span=2.7, max_iter=300, ss=2):
    W, H = w * ss, h * ss
    xs = center[0] + (np.arange(W) + 0.5) / W * span - span / 2
    ys = center[1] + (np.arange(H) + 0.5) / H * span - span / 2
    c = xs[None, :] + 1j * ys[:, None]
    z = np.zeros_like(c)
    nu = np.zeros(c.shape)
    alive = np.ones(c.shape, bool)
    for i in range(max_iter):
        z[alive] = z[alive] ** 2 + c[alive]
        esc = alive & (np.abs(z) > 4.0)
        # continuous escape count
        nu[esc] = i + 1 - np.log2(np.log(np.abs(z[esc])))
        alive &= ~esc
    rgb = cosine_palette(nu * 0.035)
    rgb[alive] = np.array([0.05, 0.04, 0.10])  # interior
    rgb = rgb.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    return rgb


def zone_plate_and_stripes(w, h):
    img = np.ones((h, w, 3)) * np.array([0.93, 0.92, 0.88])
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    # zone plate: cos(k r^2); local frequency = k r / pi cycles/px -> 0.45 at r = R
    cx, cy, R = w / 2, 200.0, 190.0
    r = np.hypot(xx - cx, yy - cy)
    k = 0.45 * math.pi / R
    v = 0.5 + 0.5 * np.cos(k * r ** 2)
    c0 = np.array([0.10, 0.20, 0.45])
    c1 = np.array([0.98, 0.85, 0.30])
    zp = c0 + (c1 - c0) * v[..., None]
    inside = r <= R
    img[inside] = zp[inside]
    # stripe band: period shrinks 32 -> 2 px in steps, each segment equal width
    y0, y1 = 410, 500
    periods = [32, 16, 8, 6, 4, 3, 2]
    seg = (w - 20) // len(periods)
    for i, p in enumerate(periods):
        xa = 10 + i * seg
        xb = xa + seg
        for x in range(xa, xb):
            on = ((x - xa) % p) < p / 2
            img[y0:y1, x] = np.array([0.75, 0.10, 0.15]) if on else np.array([0.98, 0.97, 0.95])
    return img


def gradient_and_shapes(w, h):
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h - 1, w - 1])[:, None, None]
    tl, tr = np.array([0.95, 0.55, 0.35]), np.array([0.40, 0.75, 0.90])
    bl, br = np.array([0.55, 0.85, 0.55]), np.array([0.30, 0.30, 0.65])
    u, v = xx[..., None], yy[..., None]
    g = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + (1 - u) * v * bl + u * v * br
    im = Image.fromarray((g * 255 + 0.5).astype(np.uint8))
    d = ImageDraw.Draw(im)  # ImageDraw polygons/ellipses are not antialiased -> sharp edges
    d.rectangle([40, 40, 200, 170], fill=(20, 30, 90))
    d.ellipse([260, 50, 450, 240], fill=(250, 245, 230))
    d.polygon([(60, 460), (190, 250), (300, 460)], fill=(200, 30, 60))
    # five-pointed star
    cx, cy, ro, ri = 390, 370, 100, 40
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = ro if i % 2 == 0 else ri
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=(255, 210, 0))
    # thin rotated bar
    d.polygon([(220, 300), (232, 296), (300, 480), (288, 484)], fill=(10, 10, 10))
    return np.asarray(im).astype(np.float64) / 255.0


def text_block(w, h):
    im = Image.new("RGB", (w, h), (250, 248, 240))
    d = ImageDraw.Draw(im)
    lines = [
        # English-only since 2026-11-26 (the video went all-English).  Each former Chinese line was
        # replaced by one English line of the same size and colour; line count / order unchanged, so
        # every line keeps its y position and the crop box in experiments.py still frames 12 -> 8 px.
        # The previous (Chinese + English) version is archived in ../zh_version/exp/.
        (64, "Multiresolution", (20, 20, 60)),
        (40, "Hash Encoding", (150, 30, 40)),
        (30, "Is the detail remembered?", (20, 90, 60)),
        (24, "Can a tiny MLP remember?", (20, 20, 20)),
        (20, "A hash table maps vertices to slots 20px", (60, 40, 120)),
        (16, "Sixteen levels, coarse to fine 16px", (20, 20, 20)),
        (14, "Coarse levels draw outlines, fine levels add detail 14px", (120, 50, 0)),
        (12, "Collisions are resolved by gradients 12px", (20, 20, 20)),
        (11, "Every level scales its resolution by the same growth factor b 11px", (0, 70, 120)),
        (10, "The quick brown fox jumps over the lazy dog 0123456789 10px", (20, 20, 20)),
        (9, "Small text test: if the network forgets details, this line blurs into a gray band 9px",
         (90, 20, 20)),
        (8, "Eight pixel text: if you can read this, the details survived. 8px", (20, 20, 20)),
        (8, "Grid vertices, hashing, interpolation and concatenation, all at eight pixels 8px",
         (20, 20, 20)),
        (8, "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ !?#&% 8px", (30, 30, 110)),
        (8, "Pack my box with five dozen liquor jugs, a test poster we drew ourselves 8px",
         (30, 30, 110)),
    ]
    assert all(ord(ch) < 128 for _, t, _ in lines for ch in t), "poster text must be ASCII-only"
    y = 8
    for size, txt, col in lines:
        f = ImageFont.truetype(FONT, size, index=0)
        d.text((10, y), txt, font=f, fill=col)
        y += int(round(size * 1.35)) + 2
    return np.asarray(im).astype(np.float64) / 255.0, y


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "input", "poster.png"))
    args = ap.parse_args()
    np.random.seed(SEED)
    S = 1024
    q = S // 2
    img = np.zeros((S, S, 3))
    img[:q, :q] = mandelbrot(q, q)
    tb, text_bottom = text_block(q, q)
    img[:q, q:] = tb
    img[q:, :q] = zone_plate_and_stripes(q, q)
    img[q:, q:] = gradient_and_shapes(q, q)
    # 1-px dark separators between quadrants
    img[q - 1:q + 1, :] = 0.15
    img[:, q - 1:q + 1] = 0.15
    out = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Image.fromarray(out).save(args.out)
    print(f"wrote {args.out}  size={out.shape}  text block ends at y={text_bottom}")


if __name__ == "__main__":
    main()
