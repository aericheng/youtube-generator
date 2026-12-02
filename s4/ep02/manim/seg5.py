"""Segment 5: no one teaches it 3D -- where does the geometry come from (s5_01 .. s5_09).

    python render.py 5 [--draft]

Content: ../outline.md segment 5; sentence ids / order: the timeline (script.draft.json seg == 5).
Every number on screen is computed here or read from exp/, and printed at render time:

  toy_grads()       gradients of NeRF Eq. 3 (p.6) WITHOUT the background term on the segment-4 toy ray
                    (seg4.toy_example): dC/dc_k = w_k and, for x_k = log sigma_k,
                    dC/dx_k = sigma_k delta_k [T_{k+1} c_k - sum_{i>k} w_i c_i]; asserts
                    |dC/dx_k| <= sigma_k delta_k T_{k+1} <= w_k per channel; cross-checked with central
                    finite differences in log sigma; compared with the outline's hand-worked values (stops on a
                    difference).  The toy ray is drawn without the white wall and its pixel shows C-hat of Eq. 3
                    (no background), so the picture and the numbers describe the same quantity.
  flat_geometry()   2D maths of the one-camera / two-camera argument on the segment-3 flatland (box only):
                    camera B placed 60 degrees from camera A around A's hit point, B's pixel ray solved to pass
                    through that point, three wall positions on A's ray, and what each camera's pixel would show
                    for each wall (ray / segment intersection in a world that contains only the guessed wall).
  load_cams16()     hero/trainviews/cameras.json (16 cameras); missing -> the same rule (greedy farthest-point
                    order from train view 0, 16 views) applied to exp/data/transforms.json (logged MISSING-DATA).
  load_c(), load_b() experiment C (slices, IoU, A/curves med_abs_med, SPEC-16 band / inside table, GT mask for
                    the outline) and B (summary.csv, recon images); every missing input is a magenta DATA PENDING
                    box and a "MISSING-DATA" log line.  judgement.json values are printed next to our own
                    computation ("MISMATCH" when they differ) and win on screen.
  s5_07             plays the "Behind an opaque surface ..." clause only when the timeline's s5_07 `en` starts with
                    "Behind"; the clause boundary = (words of the first sentence / all words) x dur.

Importing this module has no side effects (no file access, no prints).
"""
from __future__ import annotations

import csv
import json
import math
import sys

from common import *  # noqa: F401,F403
from seg3 import (ERR_COL, HIT_PIX, N_PIX, PIX_TRAIN, SURF_COL, Cam2D, Flatland, cam_a, cam_mob,
                  focal_for, objects_2d, ray_geometry, ray_line, scene_spec, train_cams_2d)
from seg4 import (BLOCK_S, BLOCK_Y, BOX_H, CAM_X, FAR_X, PIX_S, PIX_X, RAY_Y, ToyRay, check_toy, fmt_num, rgb_hex,
                  toy_example)

# ================================================================== fixed choices (not data)
TARGET_RGB = (0.5, 0.5, 0.0)       # Illustration: the photo's colour at the toy pixel (sets arrow directions only)
COL_CPATH = WHITE                   # colour-path arrows (README palette: gradient sketch, colour path = white)
COL_DPATH = BLUE_C                  # density-path arrows (README palette: density path = BLUE_C = sigma/alpha)
COL_ERR = ERR_COL                   # photo error (RED_C, as in segment 3)
COL_OK = GREEN_C
COL_IOU = GREEN_B                   # IoU curve (README palette: IoU = GREEN_B)
COL_DEPTH = GREY_A                  # depth-error curve (main session: white / GREY_A, no other palette colour)
COL_PSNR = YELLOW                   # experiment B PSNR curve: hash model colour (README palette)
COL_GT = WHITE                      # ground-truth outline: white dashed (README palette)
SHELL_W = 0.05                      # SPEC threshold 16: shell = -0.05 <= SDF < 0 (scene units)
C_SPAN = 2.0                        # the slice covers [-1, 1]^2 (checked against C/meta.json -> ranges_ok)

SNAP_STEPS_SPEC = (0, 10, 30, 100, 300, 1000, 3000, 10000)   # SPEC C1/C2 steps (only if C/meta.json is missing)
C_METHOD, C_COL = "hash_T19", "med_abs_med"
WITHIN_FRAC = 0.10                                           # SPEC threshold 10
J_FIRST_KEY, J_FIRST_SUB = "C_first_within_10pct_step", "A_hash_T19_med_abs_med"
B_THUMB_N = (3, 12, 100)                                     # outline: thumbnails at n = 3, 12, 100
B_DEFAULT_N, B_REF_N, B_MARGIN_DB = 3, 100, 3.0              # SPEC threshold 5
OVERFIT_STEP_MAX, OVERFIT_DROP_DB = 2500, 3.0                # SPEC threshold 9 (best - final on the curve subset)

B_ANGLE_DEG = 60.0                  # camera B: "about 60 degrees away" (outline)
WALL_HALF = 0.13                    # half length of the guessed wall (scene units)
PIX_FLAT = 0.08                     # pixel size of the camera icons A and B (segment 3 uses 0.12)
WALL_T = (-0.6, 0.35, 0.7)          # wall positions on A's ray: <0 fraction of [t_n, t_hit) before the hit,
                                    # >0 fraction of (t_hit, t_f] behind it

# outline segment 5, point 2 (3-decimal hand values).  Used only to check toy_grads(); never displayed.
_OUTLINE_GRAD = dict(dx=((0, 0, 0), (0.173, -0.087, 0), (0.173, -0.087, 0), (0, 0.087, 0)),
                     maxch=(0, 0.173, 0.173, 0.087), w=(0, 0.5, 0.25, 0.125))


# ================================================================== toy gradients (computed)
def _eq3(sigma, delta, cols):
    """C-hat of NeRF Eq. 3 (no background term)."""
    sd = np.asarray(sigma, dtype=np.float64) * delta
    T = np.exp(-np.concatenate([[0.0], np.cumsum(sd)]))
    w = T[:-1] * (1.0 - np.exp(-sd))
    return (w[:, None] * cols).sum(0)


def toy_grads(toy=None, h=1e-5):
    """Gradients of C-hat (Eq. 3, no background) on the toy ray; see the module docstring."""
    toy = toy if toy is not None else toy_example()
    sig, d, cols = toy["sigma"], float(toy["delta"]), toy["colors"]
    T, w, sd = toy["T"], toy["w"], toy["sd"]
    n = len(sig)
    dx = np.zeros((n, 3))
    for k in range(n):
        tail = (w[k + 1:, None] * cols[k + 1:]).sum(0)
        dx[k] = sd[k] * (T[k + 1] * cols[k] - tail)
    maxch = np.abs(dx).max(1)
    mid = sd * T[1:n + 1]                                   # sigma_k delta_k T_{k+1}
    for k in range(n):
        assert np.all(np.abs(dx[k]) <= mid[k] + 1e-12), (k, dx[k], mid[k])
        assert mid[k] <= w[k] + 1e-12, (k, mid[k], w[k])
    # central finite differences in x_k = log sigma_k (sigma_k * e^{+-h})
    fd = np.zeros((n, 3))
    for k in range(n):
        sp, sm = sig.copy(), sig.copy()
        sp[k] *= math.exp(h)
        sm[k] *= math.exp(-h)
        fd[k] = (_eq3(sp, d, cols) - _eq3(sm, d, cols)) / (2 * h)
    fd_err = float(np.abs(fd - dx).max())
    # colour path: dC/dc_k (each channel) = w_k, checked the same way
    fdc = np.zeros(n)
    for k in range(n):
        cp, cm = cols.copy(), cols.copy()
        cp[k, 0] += h
        cm[k, 0] -= h
        fdc[k] = (_eq3(sig, d, cp)[0] - _eq3(sig, d, cm)[0]) / (2 * h)
    fdc_err = float(np.abs(fdc - w).max())
    assert fd_err < 1e-6 and fdc_err < 1e-6, (fd_err, fdc_err)
    C = _eq3(sig, d, cols)
    assert np.allclose(C, toy["C"], atol=1e-12)
    return dict(dC_dc=w.copy(), dx=dx, maxch=maxch, mid=mid, w=w, fd=fd, fd_err=fd_err, fdc=fdc,
                fdc_err=fdc_err, C=C)


def check_grads(g, tol=6e-4):
    bad = []
    for key in ("dx", "maxch", "w"):
        ref = np.asarray(_OUTLINE_GRAD[key], dtype=np.float64)
        if not np.allclose(g[key], ref, atol=tol):
            bad.append(f"{key}: computed {np.round(g[key], 4).tolist()} vs outline {ref.tolist()}")
    if bad:
        raise ValueError("toy gradients differ from the outline: " + "; ".join(bad))


def fmt_sig2(x):
    """Two significant digits: 0.1733 -> '0.17', 0.0866 -> '0.087', 0 -> '0'."""
    return "0" if abs(x) < 1e-12 else f"{x:.2g}"


def update_dirs(g, target=TARGET_RGB):
    """+1 = gradient descent raises log sigma_k (more opaque), -1 = lowers it, 0 = no update.
    Delta x_k  ~  -dL/dx_k  =  2 (target - C) . dC/dx_k   for L = ||C - target||^2."""
    e = np.asarray(target, dtype=np.float64) - g["C"]
    dots = g["dx"] @ e
    return [0 if abs(v) < 1e-12 else (1 if v > 0 else -1) for v in dots], dots


# ================================================================== flatland geometry (computed)
def _u(a):
    return np.array([math.cos(a), math.sin(a)])


def seg_hit(o, d, a, b, eps=1e-12):
    """t >= 0 where o + t d crosses segment [a, b] (2D), else inf."""
    o, d, a, b = (np.asarray(v, dtype=np.float64) for v in (o, d, a, b))
    e = b - a
    den = d[0] * (-e[1]) - d[1] * (-e[0])
    if abs(den) < eps:
        return np.inf
    r = a - o
    t = (r[0] * (-e[1]) - r[1] * (-e[0])) / den
    s = (d[0] * r[1] - d[1] * r[0]) / den
    return t if (t >= 0 and -1e-12 <= s <= 1 + 1e-12) else np.inf


def flat_geometry():
    """Camera A (segment 3), camera B, the wall positions and what each camera's pixel shows."""
    spec = scene_spec()
    box_ob = next(o for o in spec["scene"]["objects"] if o["name"] == "box")
    surf_rgb = tuple(float(v) for v in box_ob["albedo"])     # the 'orange' of the toy photos = box colour
    bg_rgb = tuple(float(v) for v in spec["scene"]["background"])
    A0 = cam_a()
    # segment 3's camera A with smaller pixels (so the two camera icons do not overlap); the pixel ray direction
    # depends only on pix / focal, which focal_for keeps fixed, so the ray is identical (asserted)
    A = Cam2D(o=A0.o, fwd_deg=A0.fwd_deg, focal=focal_for(N_PIX, PIX_FLAT), n_pix=N_PIX, pix=PIX_FLAT)
    assert np.allclose(A.dir(HIT_PIX), A0.dir(HIT_PIX), atol=1e-12)
    gA = ray_geometry(A, HIT_PIX, names=("box",))
    assert gA["hit"] == "box"
    hit = gA["o"] + gA["t_hit"] * gA["d"]
    box = objects_2d()["box"]
    # outward normal of the face A's ray hits
    R = box.R()
    normals = [s * R[:, a] for a in range(2) for s in (1, -1)]
    nf = min(normals, key=lambda nv: abs(float((hit - np.array(box.c)) @ nv) - box.h[0]))
    # camera B: same distance from the hit point as A, rotated by +-60 degrees; keep the side that sees the face
    vA = np.array(A.o) - hit
    dist, thA = float(np.linalg.norm(vA)), math.atan2(vA[1], vA[0])
    cands = []
    for sgn in (1, -1):
        uB = _u(thA + sgn * math.radians(B_ANGLE_DEG))
        cands.append((float(uB @ nf), sgn, hit + dist * uB))
    vis, sgnB, oB = max(cands)
    assert vis > 0, cands
    phi = math.atan2(*(hit - oB)[::-1])                     # direction o_B -> hit
    s_off = (N_PIX - 1) / 2 - HIT_PIX
    fwd = phi - math.atan2(s_off * A.pix, A.focal)          # so that pixel HIT_PIX points exactly at the hit
    B = Cam2D(o=(float(oB[0]), float(oB[1])), fwd_deg=math.degrees(fwd), focal=A.focal, n_pix=N_PIX, pix=A.pix)
    gB = ray_geometry(B, HIT_PIX, names=("box",))
    hitB = gB["o"] + gB["t_hit"] * gB["d"]
    assert gB["hit"] == "box" and np.linalg.norm(hitB - hit) < 1e-9, (gB, hitB, hit)
    cross_deg = math.degrees(math.acos(float(np.clip(-gA["d"] @ -gB["d"], -1, 1))))
    # wall positions on A's ray
    tn, tf, th = gA["t_n"], gA["t_f"], gA["t_hit"]
    walls_t = [th + f * (th - tn) if f < 0 else th + f * (tf - th) for f in WALL_T]
    perpA = np.array([-gA["d"][1], gA["d"][0]])

    def wall_ends(t):
        c = gA["o"] + t * gA["d"]
        return c - WALL_HALF * perpA, c + WALL_HALF * perpA

    def guess(cam_g, t):
        """Colour the pixel shows when the only thing in the world is the wall at A's t (inf -> background)."""
        a, b = wall_ends(t)
        tt = seg_hit(cam_g["o"], cam_g["d"], a, b)
        return (surf_rgb if np.isfinite(tt) else bg_rgb), tt

    rows = []
    for t in walls_t + [th]:
        cA, tA = guess(gA, t)
        cB, tB = guess(gB, t)
        rows.append(dict(t=t, at_hit=abs(t - th) < 1e-12, A_rgb=cA, A_ok=cA == surf_rgb, B_rgb=cB, B_ok=cB == surf_rgb,
                         tA=tA, tB=tB, p=gA["o"] + t * gA["d"]))
    # the photos: in the true (box-only) world both pixels see the box face at the hit point
    photo_ok = gA["hit"] == "box" and gB["hit"] == "box"
    assert photo_ok
    assert all(r["A_ok"] for r in rows)
    assert [r["B_ok"] for r in rows] == [False, False, False, True], rows
    return dict(A=A, B=B, gA=gA, gB=gB, hit=hit, normal=nf, cross_deg=cross_deg, sgnB=sgnB, dist=dist,
                surf_rgb=surf_rgb, bg_rgb=bg_rgb, walls_t=walls_t, rows=rows, wall_ends=wall_ends)


def _fps_order(dirs, k, start=0):
    """Greedy farthest-point order on unit vectors (the rule of exp/experiments.py fps_order)."""
    chosen = [start]
    dmin = np.arccos(np.clip(dirs @ dirs[start], -1, 1))
    while len(chosen) < k:
        j = int(np.argmax(dmin))
        chosen.append(j)
        dmin = np.minimum(dmin, np.arccos(np.clip(dirs @ dirs[j], -1, 1)))
    return chosen


def load_cams16():
    """(list of Cam2D, source string)."""
    f = focal_for(N_PIX, PIX_TRAIN)
    p = need("hero/trainviews/cameras.json")
    if p is not None:
        cj = json.loads(p.read_text(encoding="utf-8"))
        cams = []
        for c in cj["cameras"][:16]:
            fw = c["forward"]
            cams.append(Cam2D(o=(float(c["position"][0]), float(c["position"][1])),
                              fwd_deg=math.degrees(math.atan2(fw[1], fw[0])), focal=f, n_pix=N_PIX, pix=PIX_TRAIN))
        return cams, "hero/trainviews/cameras.json", [c.get("train_view") for c in cj["cameras"][:16]]
    tf = scene_spec()
    P = np.array([np.array(fr["c2w"])[:3, 3] for fr in tf["frames"]["train"]])
    D = P / np.linalg.norm(P, axis=1, keepdims=True)
    ids = sorted(_fps_order(D, 16, 0))
    print(f"[seg5] cameras: hero/trainviews/cameras.json missing -> same rule (16 views, greedy farthest-point "
          f"order from train view 0) on data/transforms.json: {ids}")
    return train_cams_2d(ids), "data/transforms.json (fallback)", ids


# ================================================================== experiment data
def _read_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _judgement():
    p = need("judgement.json")
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"MISSING-DATA judgement.json (unreadable: {e})")
        return None


def first_within(steps_vals, frac=WITHIN_FRAC):
    """SPEC threshold 10 (same rule as summarize.py): first step whose value is within frac of the last value."""
    sv = sorted(steps_vals)
    fin = sv[-1][1]
    for st, v in sv:
        if abs(v - fin) <= frac * abs(fin):
            return st, fin
    return None, fin


def load_c():
    out = dict(steps=list(SNAP_STEPS_SPEC), z=None, gt=None, img={}, iou=None, depth=None, first=None, fin=None,
               ranges_ok=True, status={})
    mp = need("C/meta.json")
    out["status"]["C/meta.json"] = "present" if mp else "missing"
    if mp is not None:
        m = json.loads(mp.read_text(encoding="utf-8"))
        out["steps"] = [int(s) for s in m["snapshot_steps"]]
        out["z"] = float(m["slice"]["z"])
        xr, yr = m["slice"].get("x_range"), m["slice"].get("y_range")
        out["ranges_ok"] = list(xr) == [-1, 1] and list(yr) == [-1, 1]
        print(f"[seg5] C/meta.json: slice z = {out['z']}, steps {out['steps']}, x_range {xr}, y_range {yr}, "
              f"orientation {m['slice'].get('orientation')!r}")
    else:
        print(f"[seg5] C steps from SPEC (C/meta.json missing): {out['steps']}")
    out["gt"] = need("C/slice/gt.png")
    out["status"]["C/slice/gt.png"] = "present" if out["gt"] else "missing"
    for s in out["steps"]:
        out["img"][s] = need(f"C/slice/step{s}.png")
        out["status"][f"C/slice/step{s}.png"] = "present" if out["img"][s] else "missing"
    sp = need("C/slice_metrics.csv")
    out["status"]["C/slice_metrics.csv"] = "present" if sp else "missing"
    if sp is not None:
        out["iou"] = {int(r["step"]): float(r["iou"]) for r in _read_csv(sp)}
        print("[seg5] C/slice_metrics.csv iou: " + ", ".join(f"{s}: {v:.4f}" for s, v in sorted(out["iou"].items())))
        miss = [s for s in out["steps"] if s not in out["iou"]]
        if miss:
            print(f"[seg5] WARNING slice_metrics.csv lacks steps {miss}")
    ap = need("A/curves.csv")
    out["status"]["A/curves.csv"] = "present" if ap else "missing"
    if ap is not None:
        by = {}
        for r in _read_csv(ap):
            if r["method"] == C_METHOD:
                by.setdefault(int(r["step"]), []).append((int(r["seed"]), float(r[C_COL])))
        if by:
            out["depth"] = {s: dict(mean=float(np.mean([v for _, v in xs])), lo=min(v for _, v in xs),
                                    hi=max(v for _, v in xs), n=len(xs)) for s, xs in sorted(by.items())}
            ns = sorted({d["n"] for d in out["depth"].values()})
            st, fin = first_within([(s, d["mean"]) for s, d in out["depth"].items()])
            out["first_own"], out["fin"] = st, fin
            print(f"[seg5] A/curves.csv {C_METHOD} {C_COL}: steps {min(by)}..{max(by)} ({len(by)} points), seeds per "
                  f"step {ns}; final (mean) {fin:.5f}; step 500 mean {out['depth'].get(500, {}).get('mean')}")
            print(f"[seg5] first step within ±10% of final (own, SPEC 10): {st}")
        else:
            print(f"MISSING-DATA A/curves.csv rows method={C_METHOD}")
    j = _judgement()
    jv = _first_from_judgement(j)
    out["status"]["judgement.json"] = "present" if j is not None else "missing"
    out["first_j"] = jv
    if jv is not None:
        print(f"[seg5] judgement.json {J_FIRST_KEY} = {jv}")
        if out.get("first_own") is not None and int(jv) != int(out["first_own"]):
            print(f"[seg5] MISMATCH first-within-10% step: judgement {jv} vs own {out['first_own']}")
    out["first"] = int(jv) if jv is not None else out.get("first_own")
    # ---- SPEC threshold 16 (added after the first look at the slices): outline band / inside split
    out["sigma_thr"] = None
    if mp is not None:
        pod = m.get("pred_occupied_definition")
        if isinstance(pod, dict) and pod.get("sigma_threshold") is not None:
            out["sigma_thr"] = float(pod["sigma_threshold"])
            print(f"[seg5] C/meta.json pred_occupied_definition.sigma_threshold = {out['sigma_thr']:.4f} "
                  f"(rule: {pod.get('rule')})")
        else:
            print("[seg5] C/meta.json has no pred_occupied_definition.sigma_threshold: threshold not shown")
    gp = need("C/slice/gt.npy", fallback="C/slice/gt.png")
    out["status"]["C/slice/gt.npy"] = ("present" if gp is not None and gp.suffix == ".npy" else
                                       "missing (gt.png used)" if gp is not None else "missing")
    out["gt_mask"] = None
    if gp is not None:
        g = (np.load(gp) if gp.suffix == ".npy" else np.asarray(PILImage.open(gp).convert("L")) > 127)
        out["gt_mask"] = np.asarray(g) > 0.5
        print(f"[seg5] GT mask from {gp.name}: {out['gt_mask'].shape}, {int(out['gt_mask'].sum())} occupied pixels")
    shp = need("C/slice_shell_metrics.csv")
    out["status"]["C/slice_shell_metrics.csv"] = "present" if shp else "missing"
    out["shell"] = None
    last = out["steps"][-1]
    if shp is not None:
        rows = {int(r["step"]): r for r in _read_csv(shp)}
        if last in rows:
            r = rows[last]
            out["shell"] = {k: float(r[k]) for k in ("shell_recall", "interior_recall", "precision")}
            print(f"[seg5] C/slice_shell_metrics.csv step {last}: shell_recall {out['shell']['shell_recall']:.4f}, "
                  f"interior_recall {out['shell']['interior_recall']:.4f}, precision {out['shell']['precision']:.4f}, "
                  f"n_shell {r.get('n_shell')}, n_interior {r.get('n_interior')}")
        else:
            print(f"MISSING-DATA C/slice_shell_metrics.csv:step={last}")
    out["hollow_ok"] = None
    if j is not None:
        cs = j.get("C_shell")
        if not isinstance(cs, dict):
            print("MISSING-DATA judgement.json:C_shell")
        else:
            out["hollow_ok"] = cs.get("hollow_wording_ok")
            print(f"[seg5] judgement.json C_shell = {cs}")
            if out["shell"] is not None:
                for k in ("shell_recall", "interior_recall", "precision"):
                    jv_ = cs.get(f"{k}_final")
                    if jv_ is None:
                        print(f"MISSING-DATA judgement.json:C_shell.{k}_final")
                    elif abs(float(jv_) - out["shell"][k]) > 1e-6:
                        print(f"[seg5] MISMATCH C_shell {k}: judgement {jv_} vs csv {out['shell'][k]}")
                    elif round(100 * float(jv_)) != round(100 * out["shell"][k]):
                        print(f"[seg5] MISMATCH C_shell {k} (percent): judgement {jv_} vs csv {out['shell'][k]}")
    return out


def _first_from_judgement(j):
    """judgement.json C_first_within_10pct_step: an int (current format) or a dict keyed by curve (older draft)."""
    if j is None:
        return None
    v = j.get(J_FIRST_KEY)
    if v is None:
        print(f"MISSING-DATA judgement.json:{J_FIRST_KEY}")
        return None
    if isinstance(v, dict):
        hit = [val for key, val in v.items() if "hash_T19" in key and C_COL in key]
        if not hit and isinstance(v.get(C_METHOD), dict):
            hit = [v[C_METHOD].get(C_COL)]
        if not hit or hit[0] is None:
            print(f"MISSING-DATA judgement.json:{J_FIRST_KEY}[hash_T19 / {C_COL}] (keys {list(v)})")
            return None
        return int(hit[0])
    return int(v)


def mask_contours(mask, level=0.5):
    """Marching squares on a 2D array (pixel-centre grid, row 0 = top).  Returns closed / open polylines as
    lists of (col, row) points.  The array is padded with zeros so every contour of a mask is closed."""
    a = np.pad(np.asarray(mask, dtype=float), 1)
    H, W = a.shape
    segs = []
    tl, tr, br, bl = a[:-1, :-1] > level, a[:-1, 1:] > level, a[1:, 1:] > level, a[1:, :-1] > level
    code = tl * 8 + tr * 4 + br * 2 + bl * 1
    # edge midpoints (col, row) for cell (r, c): top, right, bottom, left
    E = dict(t=(0.5, 0.0), r=(1.0, 0.5), b=(0.5, 1.0), l=(0.0, 0.5))
    table = {1: [("l", "b")], 2: [("b", "r")], 3: [("l", "r")], 4: [("t", "r")], 5: [("l", "t"), ("b", "r")],
             6: [("t", "b")], 7: [("l", "t")], 8: [("l", "t")], 9: [("t", "b")], 10: [("t", "r"), ("l", "b")],
             11: [("t", "r")], 12: [("l", "r")], 13: [("b", "r")], 14: [("l", "b")]}
    rr, cc = np.nonzero((code > 0) & (code < 15))
    for r, c in zip(rr.tolist(), cc.tolist()):
        for e1, e2 in table[int(code[r, c])]:
            p1 = (c + E[e1][0] - 1, r + E[e1][1] - 1)       # -1: undo the padding
            p2 = (c + E[e2][0] - 1, r + E[e2][1] - 1)
            segs.append((p1, p2))
    nbr = {}
    for p1, p2 in segs:
        nbr.setdefault(p1, []).append(p2)
        nbr.setdefault(p2, []).append(p1)
    seen, lines = set(), []
    for start in list(nbr):
        if start in seen:
            continue
        line, cur, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = [q for q in nbr[cur] if q != prev and q not in seen]
            if not nxt:
                if len(line) > 2 and start in nbr[cur]:
                    line.append(start)
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            line.append(cur)
        lines.append(line)
    return lines


def slice_outline(mask, img_mob, color, sw, dashed=True, min_len=0.05, step=3):
    """Vector outline of a boolean slice mask, placed on the slice image ``img_mob`` (row 0 = top, same pixel
    grid as C/slice/*.png).  Dashed for the GT outline; solid for the interior highlight."""
    H, W = mask.shape
    x0, y1 = img_mob.get_left()[0], img_mob.get_top()[1]
    sx_, sy_ = img_mob.width / W, img_mob.height / H
    g = VGroup()
    for line in mask_contours(mask):
        pts = [np.array([x0 + (c + 0.5) * sx_, y1 - (r + 0.5) * sy_, 0.0]) for c, r in line[::step]]
        if line[-1] == line[0]:
            pts.append(pts[0])
        if len(pts) < 3:
            continue
        L = sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))
        if L < min_len:
            continue
        v = VMobject().set_points_as_corners(pts).set_stroke(color, sw)
        if dashed:
            d_ = DashedVMobject(v, num_dashes=max(4, int(L / 0.09)), dashed_ratio=0.55)
            # dark halo under each dash: the outline sits on the bright rim of the network slice
            v = VGroup(d_.copy().set_stroke(BG, sw + 3), d_.set_stroke(color, sw))
        g.add(v)
    return g


def interior_mask(gt):
    """SPEC threshold 16 'interior': GT pixels deeper than SHELL_W inside the surface (distance transform of
    the GT mask, pixel size C_SPAN / width).  Used only to outline the region on screen (s5_07)."""
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(gt) * (C_SPAN / gt.shape[1]) > SHELL_W


def load_b():
    out = dict(rows=None, view=None, train_view=None, n=None, over=None, thumbs={}, pair={}, status={},
               first_check=None)
    sp = need("B/summary.csv")
    out["status"]["B/summary.csv"] = "present" if sp else "missing"
    if sp is not None:
        out["rows"] = {int(r["n_views"]): {k: float(v) for k, v in r.items() if k != "n_views" and v != ""}
                       for r in _read_csv(sp)}
        for n, r in sorted(out["rows"].items()):
            print(f"[seg5] B n={n}: final {r['final_psnr_mean']:.3f} ± {r['final_psnr_std']:.3f}, train "
                  f"{r['train_psnr_mean']:.3f}, best {r['best_psnr_mean']:.3f} @ {r['best_step_mean']:.1f}, "
                  f"final_sub {r.get('final_psnr_sub_mean')}")
    mp = need("B/meta.json")
    out["status"]["B/meta.json"] = "present" if mp else "missing"
    if mp is not None:
        m = json.loads(mp.read_text(encoding="utf-8"))
        out["view"] = int(m["recon_views"][0])
        out["train_view"] = int(m["recon_train_view"])
        if m.get("curve_eval_every") is not None:     # the test curve is evaluated every N steps, first at N
            out["first_check"] = int(m["curve_eval_every"])
            print(f"[seg5] B/meta.json curve_eval_every = {out['first_check']} (first check at that step)")
        print(f"[seg5] B/meta.json recon_views {m['recon_views']} -> view {out['view']}; recon_train_view "
              f"{out['train_view']}")
    j = _judgement()
    out["status"]["judgement.json"] = "present" if j is not None else "missing"
    rows = out["rows"]
    own_n = None
    if rows is not None and B_DEFAULT_N in rows and B_REF_N in rows:
        t_ref = rows[B_REF_N]["train_psnr_mean"]
        if rows[B_DEFAULT_N]["train_psnr_mean"] >= t_ref - B_MARGIN_DB:
            own_n = B_DEFAULT_N
        else:
            ok = [n for n in sorted(rows) if rows[n]["train_psnr_mean"] >= t_ref - B_MARGIN_DB]
            own_n = ok[0] if ok else None
        print(f"[seg5] B compare n (own, SPEC 5): {own_n} (train PSNR n=3 {rows[B_DEFAULT_N]['train_psnr_mean']:.3f}, "
              f"n=100 {t_ref:.3f})")
    jn = j.get("B_compare_n") if j is not None else None
    if j is not None and "B_compare_n" not in j:
        print("MISSING-DATA judgement.json:B_compare_n")
    if jn is not None:
        print(f"[seg5] judgement.json B_compare_n = {jn}")
        if own_n is not None and int(jn) != int(own_n):
            print(f"[seg5] MISMATCH B compare n: judgement {jn} vs own {own_n}")
    out["n"] = int(jn) if jn is not None else own_n
    if out["n"] == B_REF_N:
        print(f"[seg5] WARNING compare n = {B_REF_N}: s5_08 does not hold (outline: ask the main session)")
    if rows is not None:
        over = []
        for n, r in sorted(rows.items()):
            if "final_psnr_sub_mean" not in r:
                print(f"MISSING-DATA B/summary.csv:final_psnr_sub_mean (n={n})")
                continue
            drop = r["best_psnr_mean"] - r["final_psnr_sub_mean"]
            if r["best_step_mean"] <= OVERFIT_STEP_MAX and drop > OVERFIT_DROP_DB:
                over.append(n)
            print(f"[seg5] B SPEC 9 n={n}: best_step_mean {r['best_step_mean']:.1f}, best - final_sub {drop:.3f} dB")
        out["over"] = over
        print(f"[seg5] B rises-then-falls (own, SPEC 9): {over}")
        jw = (j or {}).get("B_overfit_wording")
        if isinstance(jw, dict):
            jover = sorted(int(n) for n, v in jw.items() if v.get("rises_then_falls"))
            print(f"[seg5] judgement.json B_overfit_wording rises_then_falls: {jover}")
            if jover != over:
                print(f"[seg5] MISMATCH B rises-then-falls: judgement {jover} vs own {over}")
    # s5_09's n (judgement.json B_second_sentence_n: int or null; null = no such n)
    out["second_j"] = None
    if j is not None:
        if "B_second_sentence_n" not in j:
            print("MISSING-DATA judgement.json:B_second_sentence_n")
        else:
            sj = j["B_second_sentence_n"]
            out["second_j"] = "null" if sj is None else int(sj)
            print(f"[seg5] judgement.json B_second_sentence_n = {sj}")
            if out["over"] is not None:
                if sj is None and out["over"]:
                    print(f"[seg5] MISMATCH s5_09 n: judgement null vs own rises-then-falls {out['over']}")
                elif sj is not None and int(sj) not in out["over"]:
                    print(f"[seg5] MISMATCH s5_09 n: judgement {sj} not in own rises-then-falls {out['over']}")
            if out["over"] is not None:          # with summary.csv present the judgement decides the n shown
                out["over"] = [] if sj is None else [int(sj)]
    if out["view"] is not None:
        for n in B_THUMB_N:
            out["thumbs"][n] = need(f"B/recon/n{n}_view{out['view']}_rgb.png")
    else:
        print("MISSING-DATA B/recon/n{3,12,100}_view{id}_rgb.png (view id unknown: B/meta.json missing)")
    if out["n"] is not None and out["view"] is not None:
        out["pair"]["train"] = need(f"B/recon/n{out['n']}_train{out['train_view']}_rgb.png")
        out["pair"]["view"] = need(f"B/recon/n{out['n']}_view{out['view']}_rgb.png")
    return out


# ================================================================== small drawing helpers
def flat_arrow(start, end, shaft_w, tip_w, tip_len, color, opacity=1.0):
    """Filled arrow polygon whose shaft width and length are exact (no Manim tip scaling)."""
    s, e = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    v = e - s
    L = float(np.linalg.norm(v))
    u = v / L
    p = np.array([-u[1], u[0], 0.0])
    tl = min(tip_len, 0.6 * L)
    b = e - u * tl
    pts = [s + p * shaft_w / 2, b + p * shaft_w / 2, b + p * tip_w / 2, e, b - p * tip_w / 2, b - p * shaft_w / 2,
           s - p * shaft_w / 2]
    return Polygon(*pts).set_fill(color, opacity).set_stroke(width=0)


def check_mark(center, s=0.16, color=COL_OK, sw=5):
    c = np.asarray(center, dtype=float)
    m = VMobject().set_points_as_corners([c + np.array([-s, 0.0, 0]), c + np.array([-0.3 * s, -0.65 * s, 0]),
                                          c + np.array([s, 0.75 * s, 0])])
    return m.set_stroke(color, sw)


def cross_mark(center, s=0.14, color=COL_ERR, sw=5):
    c = np.asarray(center, dtype=float)
    return VGroup(Line(c + np.array([-s, -s, 0]), c + np.array([s, s, 0])),
                  Line(c + np.array([-s, s, 0]), c + np.array([s, -s, 0]))).set_stroke(color, sw)


def swatch(rgb, s=0.3):
    return Square(s).set_fill(rgb_hex(rgb), 1).set_stroke(GREY_A, 1.5)


def framed_image(path, h, label=None):
    """Our experiment image (or a DATA PENDING box) of height h with a thin frame."""
    if path is None:
        return pending_box(h, h)
    im = image_mob(path, height=h)
    fr = Rectangle(width=im.width, height=im.height).set_stroke(DIM, 1.5).move_to(im)
    return Group(im, fr)


def fit_view(points, region, margin=0.0):
    """(center, scale) mapping scene points into the screen box region=(x0, x1, y0, y1)."""
    P = np.asarray(points, dtype=float)
    lo, hi = P.min(0) - margin, P.max(0) + margin
    x0, x1, y0, y1 = region
    s = min((x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1]))
    mid = (lo + hi) / 2
    c = np.array([(x0 + x1) / 2 - s * mid[0], (y0 + y1) / 2 - s * mid[1], 0.0])
    return c, s


def cam_points(cam):
    e0, e1 = cam.plane_ends()
    return [np.array(cam.o), e0, e1]


def nice_ticks(lo, hi, n_min=3, n_max=6):
    span = hi - lo
    for k in range(-4, 4):
        for m in (1, 2, 2.5, 5):
            st = m * 10 ** k
            a, b = math.floor(lo / st + 1e-9) * st, math.ceil(hi / st - 1e-9) * st
            n = int(round((b - a) / st)) + 1
            if n_min <= n <= n_max:
                return a, b, st
    return lo, hi, span / 4


def fmt_tick(v, st):
    nd = max(0, -int(math.floor(math.log10(st) + 1e-9))) if st < 1 else 0
    if abs(st * 10 ** nd - round(st * 10 ** nd)) > 1e-9:
        nd += 1
    return f"{v:.{nd}f}"


def fmt_step(s):
    return f"{int(round(s)):,}"


TAG_FRAC = 0.1      # kind-tag swap: old pill out in the first 10 % of the play, new pill in over the next 10 %


def staged(outs, ins, frac=0.3, tag_in=None, tag_out=None, tag_frac=TAG_FRAC):
    """README rule 7: the previous sentence's objects fade out during the first ``frac`` of the play, the new
    animations run over the whole play.  ``tag_out`` / ``tag_in`` (old / new kind tag) swap within the first
    2 x ``tag_frac`` of the play, so the two pills never overlap and the corner is empty only briefly.

    NOTE on the numbers: every ``run_time`` set here (``frac``, ``1.0``, ``tag_frac``) is a RELATIVE length
    inside the returned AnimationGroup, not seconds.  The group's real length is the ``run_time=`` passed to
    ``self.play(...)``, which always comes from ``self.fit(...)``; Manim rescales the children to it."""
    anims = [FadeOut(m, run_time=frac) for m in outs]
    for a_ in ins:
        a_.run_time = 1.0                                   # relative: spans the whole group
    if tag_out is not None:
        anims.append(FadeOut(tag_out, run_time=tag_frac))   # relative
    if tag_in is not None:
        anims.append(FadeIn(tag_in, run_time=1.0,           # relative; visible from tag_frac to 2 tag_frac
                            rate_func=lambda t: smooth(float(np.clip((t - tag_frac) / tag_frac, 0.0, 1.0)))))
    return AnimationGroup(*anims, *ins)


def underline(m, color=WHITE, buff=0.06):
    return Line(m.get_corner(DL) + DOWN * buff, m.get_corner(DR) + DOWN * buff).set_stroke(color, 3)


# ================================================================== scene
class Seg5(SegScene):
    SEG = 5

    def fit_until(self, t_rel, *weights, fill=0.9):
        """Like fit(), but for the time left until ``t_rel`` (seconds from the segment start), e.g. a clause
        boundary inside a sentence derived from the timeline (word share x dur)."""
        avail = max(0.0, t_rel - self.now()) * fill
        s = float(sum(weights))
        return [max(1 / self.fps, avail * w / s) for w in weights]

    def cue_at(self, t_rel):
        """Hold the frame until ``t_rel`` seconds after the segment start (frame-exact, like cue())."""
        self._wait_frames(int(round(t_rel * self.fps)) - self.cur_frame())

    def construct(self):
        sys.stdout.reconfigure(encoding="utf-8")
        toy = toy_example()
        check_toy(toy)
        g = toy_grads(toy)
        check_grads(g)
        dirs, dots = update_dirs(g)
        n = len(toy["w"])
        dens_txt = [fmt_sig2(v) for v in g["maxch"]]
        w_txt = [fmt_num(v) for v in g["w"]]
        for k in range(n):
            assert float(dens_txt[k]) <= float(w_txt[k]) + 1e-12, (dens_txt[k], w_txt[k])
        print(f"[seg5] toy C-hat (Eq. 3, no background) = {np.round(g['C'], 6).tolist()}")
        for k in range(n):
            print(f"[seg5] sample {k + 1}: dC/dc = w = {g['w'][k]:.6f}; dC/dlog(sigma) = "
                  f"{np.round(g['dx'][k], 6).tolist()}; max channel {g['maxch'][k]:.6f} <= sigma*delta*T_next "
                  f"{g['mid'][k]:.6f} <= w {g['w'][k]:.6f}; finite diff {np.round(g['fd'][k], 6).tolist()}")
        print(f"[seg5] finite-difference max error: log-sigma path {g['fd_err']:.3e}, colour path {g['fdc_err']:.3e}")
        print(f"[seg5] illustrative photo colour {TARGET_RGB}; (target - C).dC/dx = {np.round(dots, 6).tolist()} "
              f"-> directions {dirs} (+1 more opaque, -1 more transparent)")
        print(f"[seg5] on-screen 'density update <= w': {list(zip(dens_txt, w_txt))}")

        fg = flat_geometry()
        A, B, gA, gB = fg["A"], fg["B"], fg["gA"], fg["gB"]
        print(f"[seg5] camera A o = {np.round(A.o, 4).tolist()}, pixel {HIT_PIX + 1} hits the box at "
              f"{np.round(fg['hit'], 4).tolist()} (t = {gA['t_hit']:.4f}); face normal {np.round(fg['normal'], 4).tolist()}")
        print(f"[seg5] camera B o = {np.round(B.o, 4).tolist()}, fwd {B.fwd_deg:.3f} deg; its pixel {HIT_PIX + 1} hits "
              f"the box at {np.round(gB['o'] + gB['t_hit'] * gB['d'], 6).tolist()}; angle between the rays "
              f"{fg['cross_deg']:.3f} deg")
        for r in fg["rows"]:
            print(f"[seg5] wall at t = {r['t']:.4f} ({np.round(r['p'], 4).tolist()}{', the crossing' if r['at_hit'] else ''}): "
                  f"A sees {rgb_hex(r['A_rgb'])} ({'ok' if r['A_ok'] else 'WRONG'}), B ray meets the wall at "
                  f"t = {r['tB']:.4f} -> B sees {rgb_hex(r['B_rgb'])} ({'ok' if r['B_ok'] else 'WRONG'})")
        cams16, cam_src, cam_ids = load_cams16()
        cdat = load_c()
        bdat = load_b()

        # ============================================================ s5_01  loss
        self.cue("s5_01")
        tag = kind_tag("Paper", "in words")
        loss = MathTex(r"\text{loss}", "=", r"\sum_{\text{rays}}",
                       r"\big\lVert\,\text{rendered pixel}-\text{photo pixel}\,\big\rVert^{2}", font_size=46)
        loss.move_to([0, 1.55, 0])
        note = en("NeRF adds one such term for its coarse and one for its fine pass; our code has one pass",
                  FS_SMALL, DIM)
        if note.width > SAFE_RIGHT - SAFE_LEFT:
            note.scale_to_fit_width(SAFE_RIGHT - SAFE_LEFT)
        note.next_to(loss, DOWN, buff=0.35)
        w_depth = en("depth", FS_TITLE, TXT)
        w_shape = en("shape", FS_TITLE, TXT)
        words = VGroup(w_depth, w_shape).arrange(RIGHT, buff=1.6).move_to([0, -0.85, 0])
        strikes = VGroup(*[Line(m.get_left() + LEFT * 0.08, m.get_right() + RIGHT * 0.08).set_stroke(COL_ERR, 5)
                           for m in words])
        not_in = en("not in the loss", FS_LABEL, COL_ERR).next_to(words, DOWN, buff=0.38)
        src1 = source_tag("NeRF arXiv:2003.08934 · Eq. 6, p.9")
        a, b, c, d = self.fit("s5_01", 0.9, 1.0, 1.0, 0.9)
        self.play(FadeIn(loss, shift=UP * 0.15), FadeIn(tag), FadeIn(src1), run_time=a)
        self.play(FadeIn(note), FadeIn(words, shift=UP * 0.15), run_time=b)
        self.play(Create(strikes), run_time=c)
        self.play(FadeIn(not_in), w_depth.animate.set_opacity(0.45), w_shape.animate.set_opacity(0.45), run_time=d)
        overlaps("s5_01", [("loss", loss), ("note", note), ("words", words), ("not_in", not_in), ("src", src1),
                           ("tag", tag)])
        self.check_safe("s5_01")

        # ============================================================ s5_02  toy ray + error
        tag2 = kind_tag("Computed", "toy example")
        self.cue("s5_02")
        ray = ToyRay(toy, pixel_rgb="C", wall=False)
        # camera label below the dot (the photo swatch and the error arrow use the space above)
        ray.cam_label.move_to([max(CAM_X, SAFE_LEFT + 0.03 + ray.cam_label.width / 2), RAY_Y - 0.42, 0])
        ray.pix_label.next_to(ray.pixel, DOWN, buff=0.36).align_to(ray.cam_label, DOWN).shift(
            RIGHT * max(0.0, ray.cam_label.get_right()[0] + 0.24 - (ray.pixel.get_center()[0] - ray.pix_label.width / 2)))
        loss_small = loss.copy().scale(0.62)
        loss_small.move_to([SAFE_LEFT + loss_small.width / 2, SAFE_TOP - loss_small.height / 2, 0])
        photo = swatch(TARGET_RGB, PIX_S).move_to([PIX_X, BLOCK_Y - 0.1, 0])
        photo_lab = en("photo", FS_SMALL, DIM).next_to(photo, UP, buff=0.1)
        err_arrow = flat_arrow(photo.get_bottom() + DOWN * 0.04, ray.pixel.get_top() + UP * 0.05, 0.06, 0.2, 0.16,
                               COL_ERR)
        err_lab = en("error", FS_SMALL, COL_ERR).next_to(err_arrow, LEFT, buff=0.1)
        eq3_note = en("Eq. 3 only: no background term", FS_SMALL, DIM)
        eq3_note.move_to([FAR_X + 0.2 + eq3_note.width / 2, RAY_Y, 0])
        src2 = source_tag("NeRF arXiv:2003.08934 · Eq. 3, p.6 · NGP arXiv:2201.05989 · p.9")
        flash_line = Line([PIX_X + PIX_S / 2, RAY_Y, 0], [FAR_X, RAY_Y, 0]).set_stroke(COL_ERR, 9)
        flash_line.set_z_index(8)
        a, b, c, d = self.fit("s5_02", 1.0, 1.1, 1.3, 0.8)
        self.play(staged([VGroup(note, words, strikes, not_in), src1],
                         [ReplacementTransform(loss, loss_small), FadeIn(ray)], tag_in=tag2, tag_out=tag), run_time=a)
        self.play(FadeIn(photo), FadeIn(photo_lab), FadeIn(eq3_note), FadeIn(src2), run_time=b)
        self.play(GrowFromEdge(err_arrow, UP), FadeIn(err_lab), run_time=c)
        self.play(ShowPassingFlash(flash_line, time_width=0.6),
                  *[ray.boxes[i][2].animate.set_stroke(COL_ERR, 3) for i in range(n)], run_time=d)
        overlaps("s5_02", [("loss", loss_small), ("photo", photo), ("photo_lab", photo_lab), ("err_lab", err_lab),
                           ("eq3", eq3_note), ("src", src2), ("tag", tag2), ("cam_lab", ray.cam_label),
                           ("pix_lab", ray.pix_label)])
        self.check_safe("s5_02")

        # ============================================================ s5_03  two paths, both capped by w
        self.cue("s5_03")
        sx = ray.sample_x
        c_top = 2.0
        c_bot = BLOCK_Y + BLOCK_S / 2 + 0.07
        CW = 0.36                                   # shaft width per unit weight (screen units)
        carrows = VGroup()
        for k in range(n):
            if g["w"][k] > 1e-12:
                sw_ = CW * g["w"][k]
                carrows.add(flat_arrow([sx[k], c_top, 0], [sx[k], c_bot, 0], sw_, 2.4 * sw_, 0.2, COL_CPATH))
        c_lab = en("color update ∝ w", FS_LABEL, COL_CPATH)
        c_lab.move_to([(sx[1] + sx[3]) / 2, c_top + 0.3, 0])
        # density arrows (length = max channel of dC/dlog sigma)
        DY, DL = -1.22, 5.0
        darrows = VGroup()
        for k in range(n):
            L = DL * g["maxch"][k]
            if dirs[k] == 0 or L < 1e-9:
                darrows.add(Dot([sx[k], DY, 0], radius=0.045, color=COL_DPATH))
            else:
                y0, y1 = (DY - L / 2, DY + L / 2) if dirs[k] > 0 else (DY + L / 2, DY - L / 2)
                darrows.add(flat_arrow([sx[k], y0, 0], [sx[k], y1, 0], 0.08, 0.22, 0.16, COL_DPATH))
        NUM_Y = -2.0
        dnums = VGroup()
        for k in range(n):
            t_ = VGroup(en(dens_txt[k], FS_SMALL, BLUE_B),
                        MarkupText(f'≤ <span foreground="{YELLOW}">{w_txt[k]}</span>', font=ZH, font_size=FS_SMALL,
                                   color=TXT)).arrange(DOWN, buff=0.05)
            dnums.add(t_.move_to([sx[k], NUM_Y, 0]))
        dhead = VGroup(en("density", FS_SMALL, BLUE_B), en("update per", FS_SMALL, BLUE_B),
                       en("unit color", FS_SMALL, BLUE_B),
                       MarkupText(f'<span foreground="{BLUE_B}">error</span> ≤ <span foreground="{YELLOW}">w</span>',
                                  font=ZH, font_size=FS_SMALL, color=TXT)
                       ).arrange(DOWN, buff=0.1, aligned_edge=LEFT)   # narrow: clear of the empty-air box (buff >= 0.08, N2)
        dhead.move_to([SAFE_LEFT + dhead.width / 2, NUM_Y, 0]).align_to(dnums[0], DOWN)
        logs = en("density as log σ (like NGP and our code)", FS_SMALL, DIM)
        logs.move_to([SAFE_LEFT + logs.width / 2, -2.5, 0])
        RX = FAR_X + 0.35                           # bottom-right block (right of the ray)
        ill = VGroup(inline_tag("Illustration"), en("arrow direction depends on the photo", FS_SMALL, DIM)
                     ).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        ill.move_to([RX + ill.width / 2, -1.4, 0])
        legend = en("↑ more opaque    ↓ more transparent", FS_SMALL, BLUE_B)
        legend.move_to([RX + legend.width / 2, -2.02, 0])
        # formulas (right column)
        X0 = FAR_X + 0.45
        colw = SAFE_RIGHT - X0
        f1h = en("color path", FS_SMALL, COL_CPATH)
        f1 = MathTex(r"\frac{\partial \hat C}{\partial \mathbf{c}_k}", "=", "w_k", font_size=28)
        f1[0].set_color(COL_CPATH)
        f1[2].set_color(YELLOW)
        f2h = en_markup("density path, x<sub>k</sub> = log σ<sub>k</sub>", FS_SMALL, COL_DPATH)
        f2 = MathTex(r"\frac{\partial \hat C}{\partial x_k}", "=",
                     r"\sigma_k\delta_k\Big[\,T_{k+1}\mathbf{c}_k-\sum_{i>k} w_i\,\mathbf{c}_i\Big]", font_size=28)
        f2[0].set_color(COL_DPATH)
        f3 = MathTex(r"\Big|\frac{\partial \hat C}{\partial x_k}\Big|", r"\le", r"\sigma_k\delta_k\,T_{k+1}", r"\le",
                     "w_k", font_size=28)
        f3[0].set_color(COL_DPATH)
        f3[4].set_color(YELLOW)
        f3n = en("each color channel", FS_SMALL, DIM)
        for m in (f2, f3):
            if m.width > colw:
                m.scale_to_fit_width(colw)
        f1h.move_to([X0 + f1h.width / 2, 3.05, 0])
        f1.next_to(f1h, DOWN, buff=0.1, aligned_edge=LEFT)
        f2h.next_to(f1, DOWN, buff=0.26, aligned_edge=LEFT)
        f2.next_to(f2h, DOWN, buff=0.1, aligned_edge=LEFT)
        f3.next_to(f2, DOWN, buff=0.22, aligned_edge=LEFT)
        f3n.next_to(f3, RIGHT, buff=0.2)
        if f3n.get_right()[0] > SAFE_RIGHT:
            f3n.next_to(f3, DOWN, buff=0.08, aligned_edge=LEFT)
        eq3_note_target = eq3_note.copy().move_to([RX + eq3_note.width / 2, -2.42, 0])
        # empty air (sample 1)
        air = VGroup(en("empty air:", FS_SMALL, DIM), en("almost no", FS_SMALL, TXT), en("update on", FS_SMALL, TXT),
                     en("either path", FS_SMALL, TXT)).arrange(DOWN, buff=0.04)
        air.move_to([sx[0], BLOCK_Y + BLOCK_S / 2 + 0.25 + air.height / 2, 0])
        air_box = SurroundingRectangle(VGroup(ray.blocks[0], ray.boxes[0], darrows[0]), buff=0.12,
                                       color=GREY_A, stroke_width=2, corner_radius=0.08)
        a, b, c, d, e_, f_, h_ = self.fit("s5_03", 1.0, 0.8, 0.9, 1.6, 1.4, 1.0, 1.4)
        self.play(*[ray.boxes[i][2].animate.set_stroke(GREY_A, 2) for i in range(n)],
                  *[GrowFromEdge(m, UP) for m in carrows], FadeIn(c_lab),
                  eq3_note.animate.move_to(eq3_note_target), run_time=a)
        self.play(FadeIn(f1h), Write(f1), run_time=b)
        self.play(FadeIn(logs), FadeIn(f2h), run_time=c)
        self.play(Write(f2), *[GrowFromEdge(m, DOWN if dirs[k] > 0 else UP) if isinstance(m, Polygon) else FadeIn(m)
                               for k, m in enumerate(darrows)], FadeIn(legend), run_time=d)
        self.play(Write(f3), FadeIn(f3n), FadeIn(dnums), FadeIn(dhead), run_time=e_)
        self.play(FadeIn(ill), *[Indicate(m, scale_factor=1.0, color=WHITE) for m in dnums[1:]], run_time=f_)
        self.play(Create(air_box), FadeIn(air), run_time=h_)
        overlaps("s5_03", [("loss", loss_small), ("c_lab", c_lab), ("air", air), ("photo_lab", photo_lab),
                           ("f1h", f1h), ("f1", f1), ("f2h", f2h), ("f2", f2), ("f3", f3), ("f3n", f3n),
                           ("eq3", eq3_note), ("ill", ill), ("legend", legend), ("dhead", dhead), ("logs", logs),
                           ("air_box", air_box),
                           ("src", src2), ("tag", tag2), ("pix_lab", ray.pix_label), ("cam_lab", ray.cam_label)]
                 + [(f"dnum{k}", m) for k, m in enumerate(dnums)])
        self.check_safe("s5_03")

        # ============================================================ s5_04  one photo / two photos (flatland)
        tag3 = kind_tag("Illustration", "toy setup")
        self.cue("s5_04")
        x_split = 1.35                                         # flatland left of this, cards right of it
        pts = [np.array([sx_, sy_]) for sx_ in (-1, 1) for sy_ in (-1, 1)] + cam_points(A) + cam_points(B)
        c4, s4 = fit_view(pts, (SAFE_LEFT + 0.25, x_split - 0.2, SAFE_BOTTOM + 0.35, SAFE_TOP - 0.75), margin=0.08)
        fl = Flatland(center=c4, scale=s4, objects=("box",), label=False)
        surf_hex = rgb_hex(fg["surf_rgb"])
        camA_m = cam_mob(fl, A, lit=(HIT_PIX,), lit_color=surf_hex)
        camB_m = cam_mob(fl, B, lit=(HIT_PIX,), lit_color=surf_hex)
        rayA = ray_line(fl, A, HIT_PIX, 0, gA["t_f"])
        rayB = ray_line(fl, B, HIT_PIX, 0, gB["t_f"])
        lab_A = en("A", FS_LABEL, TXT).next_to(camA_m.o_dot, DOWN, buff=0.15)
        lab_B = en("B", FS_LABEL, TXT).next_to(camB_m.o_dot, DOWN, buff=0.15)

        def wall_mob(t):
            a_, b_ = fg["wall_ends"](t)
            return Line(fl.P(a_), fl.P(b_)).set_stroke(surf_hex, 11).set_z_index(5)

        walls = [wall_mob(t) for t in fg["walls_t"]]
        wall_hit = wall_mob(gA["t_hit"])
        # photo / guess readouts next to each camera
        topA = fl.P(A.plane_ends()[0])
        pairA = VGroup(swatch(fg["surf_rgb"], 0.28), swatch(fg["surf_rgb"], 0.28)).arrange(RIGHT, buff=0.62)
        pairA.move_to([max(fl.P(A.o)[0] - 0.1, SAFE_LEFT + 0.3) + pairA.width / 2, topA[1] + 0.62, 0])
        headA = VGroup(en("photo", FS_SMALL, DIM).next_to(pairA[0], UP, buff=0.1),
                       en("guess", FS_SMALL, DIM).next_to(pairA[1], UP, buff=0.1))
        checksA = VGroup(*[check_mark(pairA.get_right() + RIGHT * (0.38 + 0.42 * i)) for i in range(3)])
        oBs = fl.P(B.o)
        pairB = VGroup(swatch(fg["surf_rgb"], 0.28), swatch(fg["rows"][2]["B_rgb"], 0.28)).arrange(RIGHT, buff=0.62)
        pairB.move_to([oBs[0] - 0.75 - pairB.width / 2, oBs[1] + 0.1, 0])
        if pairB.get_left()[0] < SAFE_LEFT + 0.05:
            pairB.shift(RIGHT * (SAFE_LEFT + 0.05 - pairB.get_left()[0]))
        markB_x = cross_mark(pairB.get_right() + RIGHT * 0.36)
        markB_ok = check_mark(pairB.get_right() + RIGHT * 0.36)
        guessB_ok = swatch(fg["surf_rgb"], 0.28).move_to(pairB[1])
        cross_glow = Circle(radius=0.16).set_stroke(WHITE, 4).move_to(fl.P(fg["hit"])).set_z_index(7)
        card1 = VGroup(en("One photo:", FS_BODY, WHITE), en("any depth explains", FS_BODY, TXT),
                       en("this pixel", FS_BODY, TXT)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        card2 = VGroup(en("Two photos:", FS_BODY, WHITE), en("in this toy setup,", FS_BODY, TXT),
                       en("only the crossing", FS_BODY, TXT), en("point works", FS_BODY, TXT)
                       ).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        card1.move_to([x_split + 0.35 + card1.width / 2, 2.2, 0])
        card2.move_to([x_split + 0.35 + card2.width / 2, -0.35, 0])
        for cd in (card1, card2):
            if cd.get_right()[0] > SAFE_RIGHT:
                cd.scale_to_fit_width(SAFE_RIGHT - cd.get_left()[0])
        old = VGroup(ray, carrows, c_lab, darrows, dnums, dhead, legend, logs, ill, f1h, f1, f2h, f2, f3, f3n,
                     eq3_note, air, air_box, photo, photo_lab, err_arrow, err_lab, loss_small)
        a, b, c, d, e_, f_, h_, i_, j_ = self.fit("s5_04", 1.0, 0.75, 0.8, 0.8, 0.95, 0.65, 0.95, 0.6, 0.7)
        self.play(staged([old, src2], [FadeIn(fl), FadeIn(camA_m), Create(rayA), FadeIn(lab_A)], tag_in=tag3, tag_out=tag2),
                  run_time=a)
        self.play(fl.obj["box"].animate.set_stroke(opacity=0.3).set_fill(opacity=0.12), FadeIn(walls[0]),
                  FadeIn(pairA), FadeIn(headA), Create(checksA[0]), FadeIn(card1), run_time=b)
        self.play(ReplacementTransform(walls[0], walls[1]), Create(checksA[1]), run_time=c)
        self.play(ReplacementTransform(walls[1], walls[2]), Create(checksA[2]), run_time=d)
        self.play(FadeIn(camB_m), Create(rayB), FadeIn(lab_B), card1.animate.set_opacity(0.45), FadeIn(card2),
                  run_time=e_)
        self.play(FadeIn(pairB), Create(markB_x), run_time=f_)
        self.play(ReplacementTransform(walls[2], wall_hit), run_time=h_)
        self.play(FadeIn(guessB_ok), ReplacementTransform(markB_x, markB_ok), FadeIn(cross_glow, scale=0.5),
                  run_time=i_)
        self.play(fl.obj["box"].animate.set_stroke(opacity=1).set_fill(opacity=0.35), run_time=j_)
        overlaps("s5_04", [("card1", card1), ("card2", card2), ("pairA", VGroup(pairA, checksA)),
                           ("pairB", VGroup(pairB, markB_ok)), ("lab_A", lab_A), ("lab_B", lab_B), ("tag", tag3),
                           ("camB_pixels", camB_m.pixels), ("camA_pixels", camA_m.pixels), ("head0", headA[0]),
                           ("head1", headA[1])])
        overlaps("s5_04b", [("pairB", VGroup(pairB, markB_ok)), ("camB", camB_m)])
        overlaps("s5_04c", [("pairA", VGroup(pairA, headA, checksA)), ("camA", camA_m)])
        self.check_safe("s5_04")

        # ============================================================ s5_05  many cameras
        self.cue("s5_05")
        pts16 = [np.array([sx_, sy_]) for sx_ in (-1, 1) for sy_ in (-1, 1)]
        for cm in cams16:
            pts16 += cam_points(cm)
        x_split5 = 0.35
        c5, s5 = fit_view(pts16, (SAFE_LEFT + 0.1, x_split5, SAFE_BOTTOM + 0.5, SAFE_TOP - 0.1), margin=0.06)
        # where the flatland goes (computed before animating so the new cameras can be built in place)
        fl_target = fl.copy()
        fl_target.scale(s5 / fl.S, about_point=fl.P((0, 0))).shift(c5 - fl.P((0, 0)))
        cams_m = Group()
        rays16 = VGroup()
        hits16 = VGroup()
        n_hit = 0
        for cm in cams16:
            cams_m.add(cam_mob(fl_target, cm, dot_r=0.05, pix_stroke=1.2))
            for k in range(cm.n_pix):
                gk = ray_geometry(cm, k, names=("box",))
                if gk["hit"] == "box":
                    n_hit += 1
                    p_hit = gk["o"] + gk["t_hit"] * gk["d"]
                    rays16.add(Line(fl_target.P(gk["o"]), fl_target.P(p_hit)).set_stroke(WHITE, 1.4, 0.55))
                    hits16.add(VGroup(Dot(fl_target.P(p_hit), radius=0.075, color=SURF_COL).set_opacity(0.35),
                                      Dot(fl_target.P(p_hit), radius=0.035, color=WHITE)))
        print(f"[seg5] {len(cams16)} cameras from {cam_src} (train views {cam_ids}); {n_hit} of "
              f"{sum(cm.n_pix for cm in cams16)} pixel rays hit the box first")
        rays16.set_z_index(2)
        hits16.set_z_index(6)
        cap16 = en("top view: cameras sit above the scene", FS_SMALL, DIM)   # the tag names the cameras
        quote = VGroup(en("“…the locations that contain", FS_LABEL, TXT),
                       en("the true underlying scene content”", FS_LABEL, TXT),
                       en("NeRF p.2, §1", FS_SMALL, DIM)).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        sig_l = VGroup(en("density σ depends on position only:", FS_LABEL, BLUE_B),
                       en("“to be multiview consistent”", FS_LABEL, TXT),
                       en("NeRF p.5, §3", FS_SMALL, DIM)).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        nof = VGroup(en("The paper gives no formal condition", FS_SMALL, DIM),
                     en("(e.g. how many views)", FS_SMALL, DIM)).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
        colx = x_split5 + 0.5
        for m in (quote, sig_l, nof):
            if m.width > SAFE_RIGHT - colx:
                m.scale_to_fit_width(SAFE_RIGHT - colx)
        sig_l.move_to([colx + sig_l.width / 2, 2.25, 0])            # spoken: shown first, on top
        quote.move_to([colx + quote.width / 2, 0.55, 0])
        nof.move_to([colx + nof.width / 2, -1.05, 0])
        cap16.next_to(nof, DOWN, buff=0.4, aligned_edge=LEFT)
        src5 = source_tag("NeRF arXiv:2003.08934 · §1, p.2 · §3, p.5")
        toy_old = VGroup(camA_m, camB_m, rayA, rayB, lab_A, lab_B, wall_hit, pairA, headA, checksA, pairB, guessB_ok,
                         markB_ok, cross_glow, card1, card2)
        # clause timing from the word share of the spoken sentence (checked against the audio pauses:
        # "photos," ~1.0 s, "constraints;" ~2.7 s, "density" ~4.5 s into the 8.06 s sentence)
        w5 = self.tl.by_id["s5_05"]["en"].split()
        t5 = self.rel("s5_05")

        def at5(word, start=True):
            i_ = next(i for i, w_ in enumerate(w5) if w_.startswith(word))
            return t5 + (i_ + (0 if start else 1)) / len(w5) * self.dur("s5_05")

        t_ph, t_con, t_den = at5("photos", False), at5("constraints", False), at5("density")
        print(f"[seg5] s5_05 cues: photos, {t_ph - t5:.2f} s, constraints; {t_con - t5:.2f} s, density {t_den - t5:.2f} s")
        n_train_all = len(scene_spec()["frames"]["train"])
        tag3b = kind_tag("Illustration", f"{len(cams16)} of our {n_train_all} training cameras, top view")
        self.play(staged([toy_old], [Transform(fl, fl_target),
                                     LaggedStart(*[FadeIn(m) for m in cams_m], lag_ratio=0.04), FadeIn(cap16)], tag_in=tag3b, tag_out=tag3),
                  run_time=t_ph - self.now())
        self.play(Create(rays16, lag_ratio=0.02), run_time=t_con - self.now())
        # quote (not spoken) goes in with the hit points: on screen from here to the end of the sentence (>= 4 s)
        self.play(FadeIn(hits16, scale=0.4), fl.obj["box"].animate.set_stroke(WHITE, 4), FadeIn(quote), FadeIn(src5),
                  run_time=0.8)
        self.cue_at(t_den - 0.25)                      # sig_l is up when "density" is spoken
        self.play(FadeIn(sig_l), FadeIn(nof), fl.obj["box"].animate.set_stroke(SURF_COL, 3), run_time=0.6)
        overlaps("s5_05", [("quote", quote), ("sig", sig_l), ("nof", nof), ("src", src5), ("tag", tag3b),
                           ("cap", cap16)] + [(f"cam{k}", m) for k, m in enumerate(cams_m)])   # per camera:
        # the bounding box of the whole camera ring is not what the eye sees next to the longer tag
        self.check_safe("s5_05")

        # ============================================================ s5_06  experiment C: slices + IoU
        tag4 = kind_tag("Our experiment", "slices + IoU: seed 0 · depth curve: 3 seeds")
        self.cue("s5_06")
        IMG_H = 2.3
        gt_lab = VGroup(en("Ground truth", FS_SMALL, WHITE), en("(never shown to the network)", FS_SMALL, DIM)
                        ).arrange(DOWN, buff=0.04)
        gl = max(IMG_H, gt_lab.width)
        gt_c = np.array([SAFE_LEFT + gl / 2 + 0.02, 1.72, 0])
        st_c = np.array([gt_c[0] + gl / 2 + 0.3 + IMG_H / 2, gt_c[1], 0])
        gt_m = framed_image(cdat["gt"], IMG_H).move_to(gt_c)
        gt_lab.next_to(gt_m, UP, buff=0.1)
        net_lab = en("network", FS_SMALL, WHITE).next_to(Square(IMG_H).move_to(st_c), UP, buff=0.1)
        net_lab.align_to(Square(IMG_H).move_to(st_c), LEFT).align_to(gt_lab, DOWN)
        k_tag = (SAFE_RIGHT - net_lab.get_right()[0] - 0.15) / tag4.width   # long corner tag: keep it clear of
        if k_tag < 1:                                                        # the "network" label
            tag4.scale(k_tag, about_edge=UR)
            print(f"[seg5] s5_06 corner tag scaled by {k_tag:.3f} to clear the 'network' label")
        steps = cdat["steps"]
        st_right, st_top = st_c[0] + IMG_H / 2, st_c[1] + IMG_H / 2
        cnt_w = max(en(f"step {fmt_step(s)}", FS_SMALL, WHITE).width for s in steps)

        def step_lab(s):
            t_ = en(f"step {fmt_step(s)}", FS_SMALL, WHITE)
            return t_.move_to([st_right + 0.15 + t_.width / 2, st_top - t_.height / 2, 0])

        px0 = st_right + 0.15 + cnt_w + 0.35
        col_w = SAFE_RIGHT - px0                   # right column: info, band / inside numbers, s5_07 notes
        z_txt = (f"Horizontal slice at height z = {cdat['z']:.2f}".replace("-", "−") if cdat["z"] is not None
                 else "Horizontal slice at height z = ")
        zl = en(z_txt, FS_SMALL, TXT)
        zrow = VGroup(zl) if cdat["z"] is not None else VGroup(zl, pending_box(1.2, 0.34).next_to(zl, RIGHT, 0.1))
        info = VGroup(zrow,
                      en("left: white = inside an object", FS_SMALL, DIM),
                      en("right: brighter = more opaque", FS_SMALL, DIM),
                      en("(opacity α over one sampling gap)", FS_SMALL, DIM)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        if info.width > col_w:
            info.scale_to_fit_width(col_w)
        info.move_to([px0 + info.width / 2, st_top - info.height / 2, 0])

        def col_block(rows, top, buff=0.1):
            g_ = VGroup(*rows).arrange(DOWN, buff=buff, aligned_edge=LEFT)
            if g_.width > col_w:
                g_.scale_to_fit_width(col_w)
            return g_.move_to([px0 + g_.width / 2, top - g_.height / 2, 0])

        # ---- s5_06 end: outline band / inside numbers (SPEC threshold 16, step = last slice step)
        sh = cdat["shell"]

        def pct_row(name, key):
            if sh is None:
                return VGroup(en(f"{name}:", FS_SMALL, TXT), pending_box(2.0, 0.32)).arrange(RIGHT, buff=0.1)
            pct = int(round(100 * sh[key]))
            print(f"[seg5] on-screen {name}: {pct}% filled ({key} {sh[key]:.4f})")
            return en_markup(f'{name}: <span foreground="{WHITE}">{pct}%</span> filled', FS_SMALL, TXT)

        band_row = VGroup(pct_row("outline band", "shell_recall"),
                          en(f"(within {SHELL_W:g} of the surface)", FS_SMALL, DIM)
                          ).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
        notes = []
        thr = cdat["sigma_thr"]
        if thr is not None:
            notes.append(en(f"filled: σ > {thr:.0f}  (α > 0.5)", FS_SMALL, DIM))
            print(f"[seg5] on-screen predicted-occupied threshold: sigma > {thr:.0f} ({thr:.4f})")
        notes += [en("band / inside split added", FS_SMALL, DIM), en("after seeing this result", FS_SMALL, DIM)]
        if sh is None:
            prec_row = VGroup(en("precision:", FS_SMALL, TXT), pending_box(2.0, 0.32)).arrange(RIGHT, buff=0.1)
        else:
            prec_row = VGroup(en_markup(f'precision: <span foreground="{WHITE}">{100 * sh["precision"]:.1f}%</span>',
                                        FS_SMALL, TXT),
                              en("of filled pixels are inside", FS_SMALL, DIM),
                              en("the true shape", FS_SMALL, DIM)
                              ).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
            print(f"[seg5] on-screen precision: {100 * sh['precision']:.1f}% (precision {sh['precision']:.5f})")
        shell_blk = col_block([band_row, pct_row("inside", "interior_recall"), prec_row,
                               VGroup(*notes).arrange(DOWN, buff=0.04, aligned_edge=LEFT)],
                              info.get_bottom()[1] - 0.2, buff=0.1)
        notes_top = shell_blk.get_bottom()[1] - 0.2          # s5_07: clause-1 note, then the depth legends
        # ---- two stacked panels sharing the x axis (step 0 left of a break, then log 10 .. 10,000)
        PX0, PX1 = SAFE_LEFT + 0.75, px0 - 0.8
        Y0i, Y1i = -0.72, 0.0            # IoU panel
        Y0d, Y1d = -2.3, -1.5            # depth-error panel (x title must stay above SAFE_BOTTOM)
        pos = [s for s in steps if s > 0]
        lo_s, hi_s = min(pos), max(pos + list((cdat["depth"] or {}).keys()))
        x_zero, xl = PX0 + 0.2, PX0 + 0.95

        def xs(s):
            if s <= 0:
                return x_zero
            return xl + (math.log10(s) - math.log10(lo_s)) / (math.log10(hi_s) - math.log10(lo_s)) * (PX1 - xl)

        def yi(v):
            return Y0i + v * (Y1i - Y0i)

        def panel_axes(y0, y1, ticks, labels=True):
            g_ = VGroup(Line([PX0, y0, 0], [x_zero + 0.3, y0, 0]), Line([x_zero + 0.48, y0, 0], [PX1, y0, 0]),
                        Line([PX0, y0, 0], [PX0, y1, 0])).set_stroke(DIM, 2)
            g_.add(*[Line([x + 0.05, y0 - 0.1, 0], [x - 0.05, y0 + 0.1, 0]).set_stroke(DIM, 2)
                     for x in (x_zero + 0.33, x_zero + 0.45)])
            for s in ticks:
                g_.add(Line([xs(s), y0, 0], [xs(s), y0 - 0.07, 0]).set_stroke(DIM, 2))
                if labels:
                    g_.add(en(fmt_step(s), FS_SMALL, DIM).move_to([xs(s), y0 - 0.24, 0]))
            return g_

        xticks = [0] + [10 ** k for k in range(1, 6) if lo_s <= 10 ** k <= hi_s]
        ax_i = panel_axes(Y0i, Y1i, xticks, labels=True)          # step labels from the start (main session)
        yl = VGroup(*[VGroup(Line([PX0, yi(v), 0], [PX0 - 0.07, yi(v), 0]).set_stroke(DIM, 2),
                             en(f"{v:g}", FS_SMALL, COL_IOU).next_to([PX0 - 0.07, yi(v), 0], LEFT, 0.08))
                      for v in (0, 0.5, 1)])
        ytitle_i = en("IoU with the true shape (slice)", FS_SMALL, COL_IOU)
        ytitle_i.move_to([PX0 + 0.1 + ytitle_i.width / 2, Y1i + 0.24, 0])
        xtitle = en("training step (log scale after the break)", FS_SMALL, DIM)
        xtitle.move_to([(xl + PX1) / 2, Y0i - 0.58, 0])           # under the IoU panel in s5_06
        xtitle_d = xtitle.copy().move_to([(xl + PX1) / 2, Y0d - 0.58, 0])  # s5_07: fades out here, in below
        plot_c = VGroup(ax_i, yl, ytitle_i)
        iou_pend = None
        if cdat["iou"] is None:
            iou_pend = pending_box(2.6, 0.42, "IoU: DATA PENDING").move_to([(xl + PX1) / 2, yi(0.5), 0])
        # depth panel (drawn in s5_07)
        ax_d = panel_axes(Y0d, Y1d, xticks, labels=True)
        ytitle_d = en("median depth error (scene units) · 3 seeds", FS_SMALL, COL_DEPTH)
        ytitle_d.move_to([PX0 + 0.1 + ytitle_d.width / 2, Y1d + 0.22, 0])
        dep = VGroup(ax_d, ytitle_d)
        dep_pend = None
        legs = VGroup()
        if cdat["depth"]:
            dmax = max(d_["hi"] for d_ in cdat["depth"].values())
            d_lo, d_hi, d_st = nice_ticks(0.0, dmax * 1.05, 2, 4)

            def yd(v):
                return Y0d + v / d_hi * (Y1d - Y0d)

            v = d_lo
            while v <= d_hi + 1e-12:
                dep.add(VGroup(Line([PX0, yd(v), 0], [PX0 - 0.07, yd(v), 0]).set_stroke(DIM, 2),
                               en(fmt_tick(v, d_st), FS_SMALL, COL_DEPTH).next_to([PX0 - 0.07, yd(v), 0], LEFT, 0.08)))
                v += d_st
            dsteps = sorted(cdat["depth"])
            band = Polygon(*([[xs(s), yd(cdat["depth"][s]["hi"]), 0] for s in dsteps]
                             + [[xs(s), yd(cdat["depth"][s]["lo"]), 0] for s in reversed(dsteps)]))
            band.set_fill(COL_DEPTH, 0.3).set_stroke(width=0)
            dline = VMobject().set_points_as_corners([[xs(s), yd(cdat["depth"][s]["mean"]), 0] for s in dsteps])
            dline.set_stroke(COL_DEPTH, 3)
            ddots = VGroup(*[Dot([xs(s), yd(cdat["depth"][s]["mean"]), 0], radius=0.03, color=COL_DEPTH)
                             for s in dsteps])
            fin = cdat["fin"]
            tol = Rectangle(width=PX1 - xs(dsteps[0]), height=yd(fin * (1 + WITHIN_FRAC)) - yd(fin * (1 - WITHIN_FRAC)))
            tol.set_fill(WHITE, 0.08).set_stroke(WHITE, 1.6, 1.0)
            tol.move_to([(xs(dsteps[0]) + PX1) / 2, yd(fin), 0])
            print(f"[seg5] depth panel: y 0..{d_hi} (tick {d_st}); final {fin:.5f}, band {fin * 0.9:.5f}..{fin * 1.1:.5f}")
            fs_ = cdat["first"]
            mark = VGroup()
            band_leg = VGroup(VGroup(Rectangle(width=0.4, height=0.16).set_fill(COL_DEPTH, 0.3).set_stroke(width=0),
                                     Line(LEFT * 0.2, RIGHT * 0.2).set_stroke(COL_DEPTH, 3)),
                              en("3-seed mean, min–max band", FS_SMALL, TXT)).arrange(RIGHT, buff=0.15)
            tol_leg = VGroup(band_leg,
                             VGroup(Rectangle(width=0.4, height=0.16).set_fill(WHITE, 0.08).set_stroke(WHITE, 1.6, 1.0),
                                    en("its final value ±10%", FS_SMALL, TXT)).arrange(RIGHT, buff=0.15)
                             ).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
            if fs_ is not None and fs_ in cdat["depth"]:
                xm, ym = xs(fs_), yd(cdat["depth"][fs_]["mean"])
                mark = VGroup(DashedLine([xm, Y0d, 0], [xm, ym, 0], dash_length=0.06).set_stroke(WHITE, 2),
                              Circle(radius=0.09).set_stroke(WHITE, 3).move_to([xm, ym, 0]))
                m_leg = VGroup(Circle(radius=0.09).set_stroke(WHITE, 3),
                               en(f"first within ±10%: step {fmt_step(fs_)}", FS_SMALL, WHITE)).arrange(RIGHT, buff=0.15)
                print(f"[seg5] on-screen first-within-10% step: {fs_}")
            else:
                m_leg = pending_box(3.6, 0.36, "first step within ±10%: DATA PENDING")
            legs = col_block([tol_leg, m_leg], notes_top, buff=0.08)
        else:
            dep_pend = pending_box(4.0, 0.5, "depth error: DATA PENDING").move_to([(xl + PX1) / 2, (Y0d + Y1d) / 2, 0])
        # IoU pieces
        iou_pts, iou_segs = {}, {}
        if cdat["iou"] is not None:
            prev = None
            for s in steps:
                if s in cdat["iou"]:
                    p_ = np.array([xs(s), yi(cdat["iou"][s]), 0])
                    iou_pts[s] = Dot(p_, radius=0.045, color=COL_IOU)
                    if prev is not None and s > 0 and prev[0] > 0:
                        iou_segs[s] = Line(prev[1], p_).set_stroke(COL_IOU, 3)
                    prev = (s, p_)
        iou_labs = VGroup()
        if cdat["iou"] is not None:
            for s in (steps[-1],):          # the spoken value; a step-0 label would sit on the 0.5 tick
                if s in cdat["iou"]:
                    t_ = en(f"{cdat['iou'][s]:.2f}", FS_SMALL, COL_IOU)
                    t_.next_to(iou_pts[s], UP if cdat["iou"][s] < 0.75 else DOWN, buff=0.1)
                    iou_labs.add(t_)
                    print(f"[seg5] on-screen IoU step {s}: {cdat['iou'][s]:.2f} ({cdat['iou'][s]:.4f})")
        # slices: start with the flatland morphing onto the GT square
        fl_gt = fl.copy()
        fl_gt.scale(IMG_H / 2 / fl.S, about_point=fl.P((0, 0))).shift(gt_c - fl.P((0, 0)))
        old5 = Group(cams_m, rays16, hits16, cap16, quote, sig_l, nof)
        first_img = framed_image(cdat["img"].get(steps[0]), IMG_H).move_to(st_c)
        cur_lab = step_lab(steps[0])
        n_st = len(steps)
        ws = [1.0, 0.9] + [0.7] * (n_st - 1) + [0.8]
        words6 = self.tl.by_id["s5_06"].get("en", "").split()
        iou_txt = f"{cdat['iou'][steps[-1]]:.2f}" if cdat["iou"] and steps[-1] in cdat["iou"] else None
        k6 = next((i for i, w_ in enumerate(words6) if iou_txt and w_.startswith(iou_txt)), None)
        if k6 is not None:
            t6 = self.rel("s5_06") + k6 / len(words6) * self.dur("s5_06")
            print(f"[seg5] s5_06 IoU value '{iou_txt}' is word {k6}/{len(words6)} -> label complete "
                  f"{t6 - self.rel('s5_06'):.3f} s into the sentence")
            times = self.fit_until(t6, *ws, fill=1.0)
        else:
            print(f"[seg5] s5_06 IoU value {iou_txt} not found in the timeline text: weight-only timing")
            times = self.fit("s5_06", *ws, 1.0)[:-1]
        gt_m.set_z_index(-1)
        self.play(staged([old5, src5], [Transform(fl, fl_gt), FadeIn(gt_m), FadeIn(gt_lab)], tag_in=tag4, tag_out=tag3b),
                  run_time=times[0])
        if cdat["ranges_ok"] is False:
            print("[seg5] WARNING C slice range is not [-1, 1]^2: flatland outline does not match the slice")
        self.play(FadeOut(fl), FadeIn(first_img), FadeIn(net_lab), FadeIn(cur_lab), FadeIn(info), FadeIn(plot_c),
                  FadeIn(xtitle),
                  *([FadeIn(iou_pts[steps[0]])] if steps[0] in iou_pts else []),
                  *([FadeIn(iou_pend)] if iou_pend is not None else []), run_time=times[1])
        cur_img = first_img
        for i, s in enumerate(steps[1:]):
            new_img = framed_image(cdat["img"].get(s), IMG_H).move_to(st_c)
            new_lab = step_lab(s)
            anims = [FadeIn(new_img), FadeOut(cur_img), FadeOut(cur_lab), FadeIn(new_lab)]
            if s in iou_pts:
                anims.append(FadeIn(iou_pts[s]))
            if s in iou_segs:
                anims.append(Create(iou_segs[s]))
            self.play(*anims, run_time=times[2 + i])
            cur_img, cur_lab = new_img, new_lab
        # last slice: GT outline on top (computed from the GT mask, white dashed), then the band / inside numbers
        gt_mask = cdat["gt_mask"]
        img_core = cur_img[0] if isinstance(cur_img, Group) and isinstance(cur_img[0], ImageMobject) else None
        if gt_mask is not None and img_core is not None:
            gt_outline = slice_outline(gt_mask, img_core, COL_GT, 2.4, dashed=True)
            print(f"[seg5] GT outline: {len(gt_outline)} contours from the GT mask")
        else:
            gt_outline = VGroup()
            print("[seg5] GT outline not drawn (GT mask or last slice image missing)")
        gt_outline.set_z_index(5)
        self.play(Create(gt_outline), FadeIn(iou_labs), run_time=times[-1])
        (t_shell,) = self.fit("s5_06", 1.0, fill=0.55)
        self.play(LaggedStart(*[FadeIn(r_, shift=RIGHT * 0.1) for r_ in shell_blk], lag_ratio=0.15),
                  run_time=t_shell)
        overlaps("s5_06", [("gt_lab", gt_lab), ("net_lab", net_lab), ("step", cur_lab), ("info", info),
                           ("shell", shell_blk), ("tag", tag4), ("ytitle_i", ytitle_i), ("xtitle", xtitle),
                           ("gt", gt_m), ("img", cur_img)]
                 + [(f"iou{k}", m) for k, m in enumerate(iou_labs)])
        self.check_safe("s5_06")

        # ============================================================ s5_07  (bound note) + depth error
        self.cue("s5_07")
        en7 = self.tl.by_id["s5_07"].get("en", "")
        has_c1 = en7.lstrip().startswith("Behind")
        hok = cdat["hollow_ok"]
        print(f"[seg5] s5_07 timeline text starts with 'Behind': {has_c1}; judgement hollow_wording_ok: {hok}")
        if hok is not None and bool(hok) != has_c1:
            print(f"[seg5] MISMATCH s5_07 wording: timeline clause 1 {has_c1} vs judgement hollow_wording_ok {hok}")
        c1_out = []
        if has_c1:
            words = en7.split()
            k1 = next((i + 1 for i, w_ in enumerate(words) if w_.endswith(".")), len(words))
            t_cut = self.rel("s5_07") + k1 / len(words) * self.dur("s5_07")
            print(f"[seg5] s5_07 clause 1 = {k1}/{len(words)} words -> second clause starts "
                  f"{t_cut - self.rel('s5_07'):.3f} s into the sentence")
            if gt_mask is not None and img_core is not None:
                int_box = slice_outline(interior_mask(gt_mask), img_core, WHITE, 3.5, dashed=False, min_len=0.3)
                print(f"[seg5] interior outline (SDF < -{SHELL_W:g} via distance transform): {len(int_box)} regions")
            else:
                int_box = pending_box(IMG_H * 0.6, 0.4, "inside: DATA PENDING").move_to(st_c)
            int_box.set_z_index(6)
            c1 = col_block([inline_tag("Computed", "bound from this segment"),
                            en_markup(f'behind the surface: <span foreground="{YELLOW}">w</span> ≈ 0', FS_SMALL, TXT),
                            en_markup(f'→ correction ≤ <span foreground="{YELLOW}">w</span> ≈ 0', FS_SMALL, TXT)],
                           notes_top, buff=0.12)
            ra, rb = self.fit_until(t_cut, 1.0, 1.0)
            self.play(Create(int_box), FadeIn(c1), run_time=ra)
            self.play(Indicate(c1[1:], scale_factor=1.0, color=WHITE), run_time=rb)
            overlaps("s5_07a", [("c1", c1), ("shell", shell_blk), ("info", info), ("tag", tag4)])
            self.cue_at(t_cut)
            c1_out = [int_box, c1]
        if cdat["depth"]:
            a, b, c, d = self.fit("s5_07", 1.0, 0.8, 1.0, 0.8)
            self.play(staged(c1_out + [xtitle], [FadeIn(dep), FadeIn(band), Create(dline), FadeIn(ddots),
                                                 FadeIn(xtitle_d)]), run_time=a)
            self.play(FadeIn(tol), FadeIn(legs[0]), run_time=b)
            self.play(Create(mark), FadeIn(legs[1]), run_time=c)
            self.play(Indicate(legs[1], scale_factor=1.0, color=WHITE), run_time=d)
            overlaps("s5_07", [("legs", legs), ("ytitle_d", ytitle_d), ("ytitle_i", ytitle_i), ("info", info),
                               ("shell", shell_blk), ("tag", tag4), ("xtitle", xtitle_d), ("step", cur_lab)]
                     + [(f"iou{k}", m) for k, m in enumerate(iou_labs)])
            c_extra = Group(dep, band, dline, ddots, tol, legs, mark)
        else:
            a, b = self.fit("s5_07", 1.0, 1.0)
            self.play(staged(c1_out + [xtitle], [FadeIn(dep), FadeIn(dep_pend), FadeIn(xtitle_d)]), run_time=a)
            self.play(Indicate(dep_pend, scale_factor=1.0), run_time=b)
            c_extra = Group(dep, dep_pend)
        c_extra.add(xtitle_d, shell_blk, gt_outline)
        self.check_safe("s5_07")

        # ============================================================ s5_08  experiment B
        tag5 = kind_tag("Our experiment", "curve: 3 seeds · images: seed 0")
        self.cue("s5_08")
        rows = bdat["rows"]
        ns = sorted(rows) if rows else [3, 5, 8, 12, 16, 25, 50, 100]    # SPEC B: N values (axis only)
        if rows:
            vals = [(r["final_psnr_mean"] - r["final_psnr_std"], r["final_psnr_mean"] + r["final_psnr_std"])
                    for r in rows.values()]
            p_lo, p_hi, p_st = nice_ticks(min(v[0] for v in vals) - 0.5, max(v[1] for v in vals) + 0.5)
            print(f"[seg5] B plot y range {p_lo}..{p_hi} dB (tick {p_st})")

        def b_plot(BX0, BX1, BY0, BY1):
            """Axes + curve (final_psnr_mean +- final_psnr_std) in the box; text keeps its size at any box size."""
            def bx(nv):
                return BX0 + (math.log10(nv) - math.log10(ns[0])) / (math.log10(ns[-1]) - math.log10(ns[0])) * (BX1 - BX0)

            ax0 = BX0 - 0.3
            g_ = VGroup(VGroup(Line([ax0, BY0, 0], [BX1 + 0.3, BY0, 0]), Line([ax0, BY0, 0], [ax0, BY1, 0])
                               ).set_stroke(DIM, 2))
            last_r = low_r = -1e9
            stag = False
            for v_ in ns:
                g_.add(Line([bx(v_), BY0, 0], [bx(v_), BY0 - 0.07, 0]).set_stroke(DIM, 2))
                lb = en(str(v_), FS_SMALL, DIM).move_to([bx(v_), BY0 - 0.25, 0])
                if lb.get_left()[0] > last_r + 0.12:
                    g_.add(lb)
                    last_r = lb.get_right()[0]
                elif lb.get_left()[0] > low_r + 0.12:        # crowded tick (e.g. 16 next to 12): label on a lower row
                    lb.shift(DOWN * 0.3)
                    g_.add(lb)
                    low_r = lb.get_right()[0]
                    stag = True
            g_.add(en("number of training photos (log scale)", FS_SMALL, DIM).move_to(
                [(BX0 + BX1) / 2, BY0 - (0.88 if stag else 0.58), 0]))
            yt = en("PSNR on new views (dB)", FS_SMALL, COL_PSNR).rotate(PI / 2)
            g_.add(yt.move_to([ax0 - 0.75 - yt.width / 2, (BY0 + BY1) / 2, 0]))
            pts_ = {}
            pend_ = None
            if rows:
                def by(v_):
                    return BY0 + (v_ - p_lo) / (p_hi - p_lo) * (BY1 - BY0)

                v_ = p_lo
                while v_ <= p_hi + 1e-9:
                    g_.add(Line([ax0, by(v_), 0], [ax0 - 0.07, by(v_), 0]).set_stroke(DIM, 2),
                           en(fmt_tick(v_, p_st), FS_SMALL, DIM).next_to([ax0 - 0.07, by(v_), 0], LEFT, 0.08))
                    v_ += p_st
                pb = [[bx(nv), by(rows[nv]["final_psnr_mean"]), 0] for nv in ns]
                g_.add(VMobject().set_points_as_corners(pb).set_stroke(COL_PSNR, 3))
                for nv, p_ in zip(ns, pb):
                    r_ = rows[nv]
                    g_.add(Line([p_[0], by(r_["final_psnr_mean"] - r_["final_psnr_std"]), 0],
                                [p_[0], by(r_["final_psnr_mean"] + r_["final_psnr_std"]), 0]).set_stroke(COL_PSNR, 2))
                    pts_[nv] = Dot(p_, radius=0.06, color=COL_PSNR)
                    g_.add(pts_[nv])
            else:
                pend_ = pending_box(min(6.0, BX1 - BX0), min(1.6, BY1 - BY0), "B/summary.csv: DATA PENDING")
                pend_.move_to([(BX0 + BX1) / 2, (BY0 + BY1) / 2, 0])
                g_.add(pend_)
            g_.bx = bx
            return g_, pts_

        big, pt_big = b_plot(-5.0, 5.2, -2.0, 1.25)
        small, pt_of = b_plot(SAFE_LEFT + 1.45, -0.75, -1.85, 0.95)
        # thumbnails at n = 3, 12, 100
        thumbs = Group()
        TH = 1.0
        for nv in B_THUMB_N:
            if rows and nv not in ns:
                print(f"MISSING-DATA B/summary.csv row n_views={nv}")
            im = framed_image(bdat["thumbs"].get(nv), TH)
            im.move_to([min(max(big.bx(nv), -5.3 + TH / 2), 5.5 - TH / 2), 2.55, 0])
            lab = en(f"{nv} photos" if nv == B_THUMB_N[-1] else str(nv), FS_SMALL, TXT).next_to(im, DOWN, buff=0.08)
            link = VGroup()
            if nv in pt_big:
                link = DashedLine(lab.get_bottom() + DOWN * 0.05, pt_big[nv].get_center() + UP * 0.1,
                                  dash_length=0.05).set_stroke(DIM, 1.5)
            thumbs.add(Group(im, lab, link))
        # the pair (train vs new view) for the compare n
        Nn = bdat["n"]
        rN = rows.get(Nn) if (rows and Nn is not None and Nn != B_REF_N) else None
        PH = 2.25
        p_train = framed_image(bdat["pair"].get("train"), PH)
        p_view = framed_image(bdat["pair"].get("view"), PH)
        pair = Group(p_train, p_view).arrange(RIGHT, buff=0.5).move_to([3.4, 0.55, 0])
        l_train = en("a photo it trained on", FS_SMALL, TXT).next_to(p_train, UP, buff=0.1)
        l_view = en("a new view", FS_SMALL, TXT).next_to(p_view, UP, buff=0.1)
        # same baseline as l_train ("p" in l_train hangs below it; "a new view" has no descender)
        desc = en("o", FS_SMALL, TXT).get_bottom()[1] - en("p", FS_SMALL, TXT).get_bottom()[1]
        l_view.shift(UP * (l_train.get_bottom()[1] + desc - l_view.get_bottom()[1]))
        if rN is not None:
            v_train = en(f"{rN['train_psnr_mean']:.1f} dB", FS_LABEL, WHITE).next_to(p_train, DOWN, buff=0.12)
            v_view = en(f"{rN['final_psnr_mean']:.1f} dB", FS_LABEL, WHITE).next_to(p_view, DOWN, buff=0.12)
            print(f"[seg5] on-screen B: n = {Nn}: training photos {rN['train_psnr_mean']:.1f} dB, new views "
                  f"{rN['final_psnr_mean']:.1f} dB; n = 100 new views {rows[B_REF_N]['final_psnr_mean']:.1f} dB "
                  f"(gap {rows[B_REF_N]['final_psnr_mean'] - rN['final_psnr_mean']:.3f} dB)")
            v_head = en(f"{Nn} training photos", FS_LABEL, WHITE)
        else:
            v_train = pending_box(1.6, 0.36).next_to(p_train, DOWN, buff=0.12)
            v_view = pending_box(1.6, 0.36).next_to(p_view, DOWN, buff=0.12)
            v_head = VGroup(en("n = ", FS_LABEL, WHITE), pending_box(1.3, 0.36)).arrange(RIGHT, buff=0.1)
        v_head.next_to(Group(l_train, l_view), UP, buff=0.18)
        sub_t = en("PSNR, training photos", FS_SMALL, DIM).next_to(v_train, DOWN, buff=0.2)
        sub_v = en("PSNR, new views", FS_SMALL, DIM).next_to(v_view, DOWN, buff=0.2)
        ref_lab = None
        cmp_ring = VGroup()
        if rows and B_REF_N in pt_of:
            ref_lab = en(f"{rows[B_REF_N]['final_psnr_mean']:.1f}", FS_SMALL, COL_PSNR).next_to(pt_of[B_REF_N], UP, 0.16)
        if rows and Nn in pt_of:
            cmp_ring = Circle(radius=0.13).set_stroke(WHITE, 3).move_to(pt_of[Nn])
        old6 = Group(gt_m, gt_lab, net_lab, cur_img, cur_lab, info, plot_c, c_extra, iou_labs,
                     *iou_pts.values(), *iou_segs.values(), *([iou_pend] if iou_pend is not None else []))
        # each value goes up when it is spoken: character share of the sentence text (it runs ~0.7 s late against
        # the pauses measured with silencedetect on audio/s5_08.wav, so the cue leads by that much)
        txt8 = self.tl.by_id["s5_08"]["en"]
        T8 = self.rel("s5_08")

        def at8(tok):
            return T8 + txt8.index(tok) / len(txt8) * self.dur("s5_08") - 0.7

        t_trn, t_new, t_ref = at8("44.7"), at8("10.4"), at8("34.6")
        print(f"[seg5] s5_08 cues: 44.7 at {t_trn - T8:.2f} s, 10.4 at {t_new - T8:.2f} s, 34.6 at {t_ref - T8:.2f} s")
        self.play(staged([old6], [FadeIn(big)], tag_in=tag5, tag_out=tag4), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(t_) for t_ in thumbs], lag_ratio=0.25), run_time=0.5)
        self.play(staged([thumbs, big], [FadeIn(small)], frac=0.4), run_time=max(0.3, t_trn - self.now()))
        u1, u2 = underline(v_train), underline(v_view)
        u3 = underline(ref_lab) if ref_lab is not None else VGroup()
        self.play(FadeIn(pair), FadeIn(l_train), FadeIn(l_view), FadeIn(v_head), FadeIn(cmp_ring), FadeIn(v_train),
                  FadeIn(sub_t), Create(u1), run_time=0.4)
        self.cue_at(t_new - 0.3)
        self.play(FadeIn(v_view), FadeIn(sub_v), Create(u2), FadeOut(u1), run_time=0.5)
        self.cue_at(t_ref - 0.3)
        self.play(*([FadeIn(ref_lab)] if ref_lab is not None else []), Create(u3), FadeOut(u2), run_time=0.5)
        overlaps("s5_08", [("plot", small), ("pair", pair), ("l_train", l_train), ("l_view", l_view),
                           ("v_head", v_head), ("v_train", v_train), ("v_view", v_view), ("sub_t", sub_t),
                           ("sub_v", sub_v), ("tag", tag5)])
        self.check_safe("s5_08")

        # ============================================================ s5_09  (optional sentence)
        if "s5_09" in self.tl.by_id:
            self.cue("s5_09")
            over = bdat["over"]
            if over and any(nv not in rows for nv in over):
                print(f"[seg5] WARNING s5_09 n {over} not all in B/summary.csv rows {sorted(rows)}: dropped")
                over = [nv for nv in over if nv in rows]
            if over is None:
                line9 = pending_box(4.8, 0.4, "rises, then falls: DATA PENDING")
                rings = VGroup()
            elif not over:
                print("[seg5] WARNING timeline has s5_09 but SPEC threshold 9 holds for no n: nothing new is shown")
                line9, rings = VGroup(), VGroup()
            else:
                fc = bdat["first_check"]

                def best_txt(nv):
                    bs = rows[nv]["best_step_mean"]
                    if fc is not None and abs(bs - fc) < 1e-6:
                        return (f"{nv} photos: best at the first check (step {fmt_step(fc)}),", "then lower")
                    return (f"{nv} photos: best at step ≈{fmt_step(bs)},", "then lower")

                line9 = VGroup(*[VGroup(*[en(t_, FS_SMALL, TXT) for t_ in best_txt(nv)]).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
                                 for nv in over]).arrange(DOWN, buff=0.1, aligned_edge=LEFT)   # two lines per n (N3)
                rings = VGroup(*[Circle(radius=0.13).set_stroke(TXT, 2).move_to(pt_of[nv]) for nv in over
                                 if nv in pt_of and nv != Nn])
                for nv in over:
                    print(f"[seg5] on-screen s5_09: n = {nv} best step mean {rows[nv]['best_step_mean']:.1f}")
            if len(line9):
                top_small = small.get_top()[1]
                line9.move_to([SAFE_LEFT + 0.1 + line9.width / 2, top_small + 0.25 + line9.height / 2, 0])
            a, b = self.fit("s5_09", 0.7, 1.3)
            if len(line9) or len(rings):
                self.play(FadeIn(line9), Create(rings), run_time=a)
                self.play(*[Indicate(m, scale_factor=1.0, color=WHITE) for m in line9], run_time=b)
                overlaps("s5_09", [("line9", line9), ("plot", small), ("pair", pair), ("v_head", v_head),
                                   ("l_train", l_train), ("tag", tag5)])
            self.check_safe("s5_09")
        else:
            print("[seg5] s5_09 not in the timeline: no rises-then-falls line")

        print("[seg5] input status: " + "; ".join(f"{k} {v}" for k, v in {**cdat["status"], **bdat["status"]}.items()))
        self.finish()
