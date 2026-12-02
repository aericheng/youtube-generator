"""Contact sheets for a visual check of the formal-experiment images (not used for any number):
    C/contact.jpg      GT + snapshots per step (2 views: rgb / med depth / acc) + density slice
    B/contact.jpg      per number of training views: 2 test views (rgb, med depth) + 1 training view
    hero/contact.jpg   every 15th turntable frame (rgb / med depth / GT / GT depth) + training progress

    python contact.py [--out DIR]
"""
import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TILE = 150


def font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile(path, size=TILE):
    if not os.path.exists(path):
        im = Image.new("RGB", (size, size), (255, 0, 255))
        ImageDraw.Draw(im).text((4, 4), "missing", fill=(0, 0, 0), font=font())
        return im
    return Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)


def sheet(rows, row_labels, col_labels, path, size=TILE):
    lw, th = 110, 18
    W = lw + size * max(len(r) for r in rows)
    H = th + size * len(rows)
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    f = font()
    for j, c in enumerate(col_labels):
        d.text((lw + j * size + 3, 2), c, fill=(0, 0, 0), font=f)
    for i, (r, lab) in enumerate(zip(rows, row_labels)):
        d.text((3, th + i * size + size // 2 - 7), lab, fill=(0, 0, 0), font=f)
        for j, p in enumerate(r):
            if p is not None:
                out.paste(tile(p, size), (lw + j * size, th + i * size))
    out.save(path, quality=90)
    print("wrote", path, out.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    out = os.path.abspath(ap.parse_args().out)
    # C
    cm = os.path.join(out, "C", "meta.json")
    if os.path.exists(cm):
        m = json.load(open(cm, encoding="utf-8"))
        v1, v2 = m["test_view_ids"]
        sn = os.path.join(out, "C", "snap")
        sl = os.path.join(out, "C", "slice")
        rows = [[os.path.join(sn, f"view{v1}_gt_rgb.png"), os.path.join(sn, f"view{v1}_gt_depth.png"), None,
                 os.path.join(sn, f"view{v2}_gt_rgb.png"), os.path.join(sn, f"view{v2}_gt_depth.png"), None,
                 os.path.join(sl, "gt.png")]]
        labels = ["GT"]
        for s in m["snapshot_steps"]:
            rows.append([os.path.join(sn, f"view{v}_step{s}_{k}.png") for v in (v1, v2) for k in ("rgb", "depth", "acc")]
                        + [os.path.join(sl, f"step{s}.png")])
            labels.append(f"step {s}")
        sheet(rows, labels, [f"v{v1} rgb", f"v{v1} depth(med)", f"v{v1} acc", f"v{v2} rgb", f"v{v2} depth(med)",
                             f"v{v2} acc", "slice alpha0"], os.path.join(out, "C", "contact.jpg"))
    # B
    bm = os.path.join(out, "B", "meta.json")
    if os.path.exists(bm):
        m = json.load(open(bm, encoding="utf-8"))
        v1, v2 = m["recon_views"]
        t = m["recon_train_view"]
        rc = os.path.join(out, "B", "recon")
        rows = [[os.path.join(rc, f"gt_view{v1}_rgb.png"), os.path.join(rc, f"gt_view{v1}_depth.png"),
                 os.path.join(rc, f"gt_view{v2}_rgb.png"), os.path.join(rc, f"gt_view{v2}_depth.png"),
                 os.path.join(rc, f"gt_train{t}_rgb.png")]]
        labels = ["GT"]
        for n in (3, 5, 8, 12, 16, 25, 50, 100):
            rows.append([os.path.join(rc, f"n{n}_view{v1}_rgb.png"), os.path.join(rc, f"n{n}_view{v1}_depth.png"),
                         os.path.join(rc, f"n{n}_view{v2}_rgb.png"), os.path.join(rc, f"n{n}_view{v2}_depth.png"),
                         os.path.join(rc, f"n{n}_train{t}_rgb.png")])
            labels.append(f"n = {n}")
        sheet(rows, labels, [f"test v{v1}", "depth(med)", f"test v{v2}", "depth(med)", f"train v{t}"],
              os.path.join(out, "B", "contact.jpg"))
    # hero
    hm = os.path.join(out, "hero", "meta.json")
    if os.path.exists(hm):
        m = json.load(open(hm, encoding="utf-8"))
        tt = os.path.join(out, "hero", "turntable")
        n = m["turntable"]["frames"]
        frames = list(range(0, n, max(1, n // 10)))
        rows = [[os.path.join(tt, f"{k}_{f:03d}.png") for f in frames] for k in ("rgb", "depth", "gt", "gtdepth")]
        pr = os.path.join(out, "hero", "progress")
        prog = [os.path.join(pr, f"step{s}.png") for s in m["progress_steps"][:-1]] + [os.path.join(pr, "final.png")]
        rows.append(prog)
        sheet(rows, ["rgb", "depth (med)", "GT", "GT depth", "progress"],
              [f"frame {f}" for f in frames], os.path.join(out, "hero", "contact.jpg"))
        print("progress columns:", m["progress_steps"])


if __name__ == "__main__":
    main()
