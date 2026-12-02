"""SPEC judgement item 16 (added after the formal C2 slices were seen; descriptive only, not pre-registered):
shell / interior recall of the C2 slice.

    $PY cshell.py [--out .]      -> C/slice_shell_metrics.csv, C/slice_shell_meta.json (+ pred_occupied_definition
                                    in C/meta.json)

Pure post-processing of the arrays stage C saved (C/slice/gt.npy, C/slice/step{N}.npy = sigma on the slice grid);
no GPU, no training.  summarize.py runs it before building summary.md.

Definitions
- GT occupied: SDF < 0 (exactly the C/slice/gt.npy of stage C; checked here).
- shell: -SHELL_W <= SDF < 0;  interior: SDF < -SHELL_W  (SHELL_W = 0.05 scene units).  SDF = min over the scene.py
  objects of each object's exact SDF (attrib.scene_sdf, the same function stage C used for gt.npy); where two
  objects touch or overlap the inside distance of that union is only approximate (README item 8).
- predicted occupied: alpha0 = 1 - exp(-sigma * delta0) > 0.5, i.e. sigma > ln 2 / delta0, with delta0 from
  C/meta.json (mean (far - near)/128 of the training rays) -- identical to n_pred_occupied of C/slice_metrics.csv
  (checked here, step by step).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attrib  # noqa: E402
import scene  # noqa: E402

SHELL_W = 0.05
THRESH = dict(shell_recall_min=0.8, interior_recall_max=0.5, precision_min=0.9)


def slice_points(z, n):
    """Same grid as experiments.slice_points (pixel centres of [-1,1]^2, row 0 = +y, col 0 = -x)."""
    g = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(g, g[::-1])
    return np.stack([X, Y, np.full_like(X, z)], -1)


def run(out):
    C = os.path.join(out, "C")
    meta = json.load(open(os.path.join(C, "meta.json"), encoding="utf-8"))
    with open(os.path.join(C, "slice_metrics.csv"), encoding="utf-8") as f:
        sm = list(csv.DictReader(f))
    gt = np.load(os.path.join(C, "slice", "gt.npy")).astype(bool)
    n = gt.shape[0]
    z, d0 = float(meta["slice"]["z"]), float(meta["delta0"])
    pts = slice_points(z, n)
    sdf = attrib.scene_sdf(scene.SCENE["objects"], torch.tensor(pts.reshape(-1, 3), dtype=torch.float32)).numpy()
    sdf = sdf.reshape(n, n)
    assert np.array_equal(sdf < 0, gt), "SDF < 0 does not reproduce C/slice/gt.npy"
    shell = (sdf >= -SHELL_W) & (sdf < 0)
    interior = sdf < -SHELL_W
    sig_thr = math.log(2.0) / d0
    rows = []
    for r in sm:
        s = int(r["step"])
        sig = np.load(os.path.join(C, "slice", f"step{s}.npy"))
        pred = (1 - np.exp(-sig * d0)) > 0.5
        assert int(pred.sum()) == int(r["n_pred_occupied"]), (s, int(pred.sum()), r["n_pred_occupied"])
        rows.append(dict(step=s, shell_recall=float((pred & shell).sum() / shell.sum()),
                         interior_recall=float((pred & interior).sum() / interior.sum()),
                         precision=float((pred & gt).sum() / pred.sum()) if pred.sum() else float("nan"),
                         n_shell=int(shell.sum()), n_interior=int(interior.sum())))
    hdr = ["step", "shell_recall", "interior_recall", "precision", "n_shell", "n_interior"]
    with open(os.path.join(C, "slice_shell_metrics.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for r in rows:
            w.writerow(["" if isinstance(r[h], float) and not math.isfinite(r[h]) else
                        (repr(round(r[h], 8)) if isinstance(r[h], float) else r[h]) for h in hdr])
    pred_def = dict(rule="predicted occupied <=> alpha0 = 1 - exp(-sigma * delta0) > 0.5 <=> sigma > ln 2 / delta0",
                    delta0=d0, sigma_threshold=sig_thr,
                    why="alpha0 is the opacity of one average sample interval of the 128-sample training rays "
                        "(delta0 = mean (far - near)/128 over the training rays); > 0.5 = that interval alone "
                        "stops more than half of the light. Same definition as n_pred_occupied / iou / floater_frac "
                        "in C/slice_metrics.csv.")
    fin = rows[-1]
    ok = (fin["shell_recall"] >= THRESH["shell_recall_min"] and fin["interior_recall"] <= THRESH["interior_recall_max"]
          and fin["precision"] >= THRESH["precision_min"])
    info = dict(note="SPEC judgement item 16: added on 2026-12-02 after the formal C2 slices had been seen; descriptive "
                     "only, not pre-registered", shell_width=SHELL_W,
                shell="GT occupied pixels with -0.05 <= SDF < 0", interior="GT occupied pixels with SDF < -0.05",
                sdf="min over the scene.py objects of each exact object SDF (attrib.scene_sdf); approximate inside where "
                    "objects touch or overlap", recall="fraction of the class's pixels predicted occupied",
                precision="fraction of the predicted occupied pixels that are GT occupied (SDF < 0)",
                predicted_occupied=pred_def, slice_z=z, grid=n, final_step=fin["step"], thresholds=THRESH,
                hollow_wording_ok=bool(ok), checks="SDF < 0 reproduces C/slice/gt.npy; the predicted-occupied count "
                "equals n_pred_occupied of C/slice_metrics.csv at every step")
    with open(os.path.join(C, "slice_shell_meta.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    meta["pred_occupied_definition"] = pred_def
    with open(os.path.join(C, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    rows, info = run(os.path.abspath(ap.parse_args().out))
    f = rows[-1]
    print(f"step {f['step']}: shell_recall {f['shell_recall']:.3f} interior_recall {f['interior_recall']:.3f} "
          f"precision {f['precision']:.3f} -> hollow_wording_ok {info['hollow_wording_ok']}")


if __name__ == "__main__":
    main()
