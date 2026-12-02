"""Consistency check of the ground-truth data written by scene.py.

Independent of the ray tracer: reads only transforms.json, depth .npy and ids .png from disk,
rebuilds each sampled pixel's centre ray from the stored c2w + focal, back-projects
p = o + depth * d and evaluates the analytic signed distance function (SDF) of the object
whose id is stored for that pixel (and of all objects).  A correct depth puts p on that
object's surface, i.e. |SDF| ~ 0.  Also checks that background pixels (depth = inf) have
id 0 and that no back-projected point leaves [-1, 1]^3.

    python check_data.py --data proto/data   ->  proto/data/check.json
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def sdf(ob, p):
    c = np.asarray(ob["center"], dtype=np.float64)
    q = p - c
    if ob["kind"] == "sphere":
        return np.linalg.norm(q, axis=-1) - ob["radius"]
    if ob["kind"] == "box":
        a = math.radians(ob["rot_z_deg"])
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        ql = np.abs(q @ R) - np.asarray(ob["half"])
        return np.linalg.norm(np.maximum(ql, 0), axis=-1) + np.minimum(ql.max(-1), 0)
    if ob["kind"] == "cylinder":
        ax = np.asarray(ob["axis"], dtype=np.float64)
        ax /= np.linalg.norm(ax)
        along = q @ ax
        radial = np.linalg.norm(q - along[:, None] * ax, axis=-1)
        d = np.stack([radial - ob["radius"], np.abs(along) - ob["half_len"]], -1)
        return np.minimum(d.max(-1), 0) + np.linalg.norm(np.maximum(d, 0), axis=-1)
    raise ValueError(ob["kind"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "proto", "data"))
    ap.add_argument("--per-view", type=int, default=200)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    with open(os.path.join(args.data, "transforms.json"), encoding="utf-8") as f:
        meta = json.load(f)
    W, H, focal = meta["W"], meta["H"], meta["focal"]
    objs = {o["id"]: o for o in meta["scene"]["objects"]}
    rng = np.random.default_rng(args.seed)
    own, any_min, per_obj = [], [], {}
    bg_bad = 0
    bg_total = 0
    out_of_box = 0
    n_views = 0
    for split in ("train", "test"):
        for fr in meta["frames"][split]:
            n_views += 1
            depth = np.load(os.path.join(args.data, fr["depth"])).astype(np.float64)
            ids = np.asarray(Image.open(os.path.join(args.data, fr["ids"])))
            mask = np.isfinite(depth)
            bg_total += int((~mask).sum())
            bg_bad += int(((~mask) & (ids != 0)).sum() + (mask & (ids == 0)).sum())
            ii, jj = np.nonzero(mask)
            pick = rng.choice(len(ii), size=min(args.per_view, len(ii)), replace=False)
            i, j = ii[pick], jj[pick]
            M = np.asarray(fr["c2w"], dtype=np.float64)
            dc = np.stack([(j + 0.5 - W / 2) / focal, -(i + 0.5 - H / 2) / focal, -np.ones(len(i))], -1)
            d = dc @ M[:3, :3].T
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            p = M[:3, 3] + depth[i, j][:, None] * d
            out_of_box += int((np.abs(p) > 1 + 1e-6).any(-1).sum())
            allsdf = np.stack([sdf(objs[k], p) for k in sorted(objs)], -1)
            any_min.append(np.abs(allsdf).min(-1))
            for k in sorted(objs):
                m = ids[i, j] == k
                if m.any():
                    e = np.abs(sdf(objs[k], p[m]))
                    own.append(e)
                    per_obj.setdefault(objs[k]["name"], []).append(e)
    own = np.concatenate(own)
    any_min = np.concatenate(any_min)
    res = dict(
        what="|SDF| of the back-projected point o + depth*d w.r.t. the object id stored at that pixel",
        views=n_views, points=int(own.size), samples_per_view=args.per_view, rng_seed=args.seed,
        own_object_abs_sdf=dict(mean=float(own.mean()), median=float(np.median(own)),
                                p99=float(np.quantile(own, 0.99)), max=float(own.max())),
        nearest_object_abs_sdf_max=float(any_min.max()),
        per_object_max={k: float(np.concatenate(v).max()) for k, v in per_obj.items()},
        per_object_points={k: int(np.concatenate(v).size) for k, v in per_obj.items()},
        background_pixels=bg_total, mask_id_mismatch_pixels=bg_bad,
        points_outside_unit_cube=out_of_box,
        passed=bool(own.max() < 1e-3 and bg_bad == 0 and out_of_box == 0),
        threshold="own-object |SDF| < 1e-3 scene units (float32 renderer), no mask/id mismatch",
    )
    with open(os.path.join(args.data, "check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
