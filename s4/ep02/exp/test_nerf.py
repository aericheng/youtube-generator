"""Self tests for nerf.py (written to proto/selftest.json):

1. 3-D hash (Eq. 4) on GPU == plain-Python uint32 reference, 2000 random vertices x 4 table sizes.
2. Dense (1:1) levels: the index x + y(N+1) + z(N+1)^2 is a bijection onto 0..(N+1)^3-1.
3. Trilinear interpolation reproduces a linear function of position exactly (dense level).
4. Corner weights are non-negative and sum to 1.
5. Real SH l=0..3: Gram matrix over the sphere (exact Gauss-Legendre x uniform-phi quadrature) = I.
6. Volume rendering: constant sigma gives acc = 1 - exp(-sigma (far - t_1)) (the deltas telescope).
7. Ray/AABB near-far against a brute-force check.

    python test_nerf.py
"""
import json
import math
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nerf  # noqa: E402


def main(out_path=os.path.join(HERE, "selftest.json")):
    dev = torch.device("cuda")
    res = {}
    # 1 hash vs reference
    rnd = random.Random(0)
    bad = 0
    n = 0
    for log2T in (15, 19, 22, 32):
        T = 2 ** log2T
        pts = [(rnd.randrange(0, 2049), rnd.randrange(0, 2049), rnd.randrange(0, 2049)) for _ in range(2000)]
        t = torch.tensor(pts, dtype=torch.int64, device=dev)
        got = nerf.spatial_hash3(t[:, 0], t[:, 1], t[:, 2], T).cpu().tolist()
        ref = [nerf.spatial_hash3_py(x, y, z, T) for x, y, z in pts]
        bad += sum(int(a != b) for a, b in zip(got, ref))
        n += len(pts)
    res["hash_vs_python_uint32"] = dict(checked=n, mismatches=bad, passed=bad == 0)

    # 2-4 grid
    _, Ns = nerf.level_resolutions(16, 512, 16)
    enc = nerf.HashGrid3D(Ns, F=1, log2T=19).to(dev)
    N = Ns[0]
    g = torch.arange(N + 1, device=dev)
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    vert = torch.stack([gx, gy, gz], -1).reshape(-1, 3)
    idx = vert[:, 0] + vert[:, 1] * (N + 1) + vert[:, 2] * (N + 1) ** 2
    bij = bool(torch.equal(torch.sort(idx).values, torch.arange((N + 1) ** 3, device=dev)))
    res["dense_level0_bijection"] = dict(N=N, vertices=(N + 1) ** 3, passed=bij)
    with torch.no_grad():
        # table of level 0 := a*x + b*y + c*z + e at its vertices (x = i/N)
        a, b, c, e = 0.3, -0.7, 1.1, 0.2
        v = (a * vert[:, 0] + b * vert[:, 1] + c * vert[:, 2]).float() / N + e
        enc.table[idx, 0] = v
        x = torch.rand(10000, 3, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
        out = enc(x)[:, 0]
        ref = a * x[:, 0] + b * x[:, 1] + c * x[:, 2] + e
        err = float((out - ref).abs().max())
        rows, wts = enc.corner_rows(x)
        wsum = float((wts.sum(-1) - 1).abs().max())
        wneg = float(wts.min())
        rmax = int(rows.max())
    res["trilinear_linear_exact"] = dict(max_abs_err=err, passed=err < 1e-5)
    res["corner_weights"] = dict(max_abs_sum_minus_1=wsum, min_weight=wneg, passed=wsum < 1e-5 and wneg >= 0)
    res["rows_in_table"] = dict(max_row=rmax, n_rows=enc.table.shape[0], passed=rmax < enc.table.shape[0])
    res["levels"] = dict(Ns=Ns, dense_levels_T19=enc.n_dense)

    # 1b. the encoder's own row computation (per-axis masked, int32) == Eq. 4 reference, every corner
    for log2T in (15, 19):
        e2 = nerf.HashGrid3D(Ns, F=2, log2T=log2T).to(dev)
        xs = torch.rand(300, 3, device=dev, generator=torch.Generator(device=dev).manual_seed(5))
        rows, _ = e2.corner_rows(xs)
        rows = rows.cpu().numpy()
        base = np.floor(xs.cpu().numpy()[:, None, :].astype(np.float32) *
                        np.asarray(Ns, dtype=np.float32)[None, :, None]).astype(np.int64)
        bad = 0
        for pi in range(xs.shape[0]):
            for l, N in enumerate(Ns):
                for ci in range(8):
                    cx, cy, cz = (base[pi, l, 0] + (ci >> 2 & 1), base[pi, l, 1] + (ci >> 1 & 1),
                                  base[pi, l, 2] + (ci & 1))
                    if e2.dense[l]:
                        ref = cx + cy * (N + 1) + cz * (N + 1) ** 2
                    else:
                        ref = nerf.spatial_hash3_py(int(cx), int(cy), int(cz), 2 ** log2T)
                    bad += int(rows[pi, l, ci] - e2.offsets[l] != ref)
        res[f"encoder_rows_vs_reference_T{log2T}"] = dict(checked=300 * 16 * 8, mismatches=bad,
                                                          dense_levels=e2.n_dense, passed=bad == 0)

    # 1c. atomic (index_add_) backward == sort-based embedding backward
    e3 = nerf.HashGrid3D(Ns, F=2, log2T=19).to(dev)
    xs = torch.rand(20000, 3, device=dev, generator=torch.Generator(device=dev).manual_seed(6))
    wout = torch.randn(20000, 32, device=dev, generator=torch.Generator(device=dev).manual_seed(7))
    grads = {}
    for mode in ("atomic", "sort"):
        e3.grad_mode = mode
        e3.table.grad = None
        (e3(xs) * wout).sum().backward()
        grads[mode] = e3.table.grad.clone()
    gd = float((grads["atomic"] - grads["sort"]).abs().max())
    res["atomic_vs_sort_backward"] = dict(max_abs_diff=gd, grad_max=float(grads["sort"].abs().max()),
                                          passed=gd < 1e-4)

    # 5 SH orthonormality with exact quadrature (degree <= 6 polynomials)
    zq, wq = np.polynomial.legendre.leggauss(16)
    nphi = 32
    phi = 2 * math.pi * np.arange(nphi) / nphi
    Z, PHI = np.meshgrid(zq, phi, indexing="ij")
    Wt = np.repeat(wq[:, None], nphi, 1) * (2 * math.pi / nphi)
    r = np.sqrt(1 - Z ** 2)
    d = np.stack([r * np.cos(PHI), r * np.sin(PHI), Z], -1).reshape(-1, 3)
    Y = nerf.sh_deg4(torch.tensor(d, dtype=torch.float64)).numpy()
    G = (Y * Wt.reshape(-1, 1)).T @ Y
    gerr = float(np.abs(G - np.eye(16)).max())
    res["sh_orthonormal"] = dict(max_abs_gram_minus_identity=gerr, passed=gerr < 1e-10)

    # 6 volume rendering vs closed form
    class Const(torch.nn.Module):
        def forward(self, pts, dirs):
            R, S, _ = pts.shape
            return torch.full((R, S), 0.8, device=pts.device), torch.full((R, S, 3), 0.25, device=pts.device)

    o = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]], device=dev)
    dd = torch.nn.functional.normalize(torch.tensor([[0.0, 0.0, -1.0], [0.1, 0.05, -1.0]], device=dev), dim=-1)
    col, dep, acc = nerf.render_rays(Const(), o, dd, 64, perturb=False)
    near, far, _ = nerf.aabb_near_far(o, dd)
    # deltas are t_{i+1} - t_i with t_{S+1} = far, so they cover [t_1, far]; t_1 = near + 0.5 (far-near)/S
    t1 = near + 0.5 * (far - near) / 64
    acc_ref = 1 - torch.exp(-0.8 * (far - t1))
    col_ref = 0.25 * acc_ref + (1 - acc_ref)
    e1 = float((acc - acc_ref).abs().max())
    e2 = float((col[:, 0] - col_ref).abs().max())
    res["volume_rendering_constant_sigma"] = dict(acc_err=e1, color_err=e2, passed=e1 < 1e-5 and e2 < 1e-5)

    # 7 AABB near/far vs brute force sampling
    gq = torch.Generator(device=dev).manual_seed(3)
    o = (torch.rand(2000, 3, device=dev, generator=gq) * 2 - 1) * 4
    dd = torch.nn.functional.normalize(torch.randn(2000, 3, device=dev, generator=gq), dim=-1)
    near, far, hit = nerf.aabb_near_far(o, dd)
    ts = torch.linspace(0, 12, 24001, device=dev)
    p = o[:, None] + ts[None, :, None] * dd[:, None]
    inside = (p.abs() <= 1).all(-1)
    any_in = inside.any(-1)
    first = torch.where(any_in, ts[inside.float().argmax(-1)], torch.zeros_like(near))
    last = torch.where(any_in, ts[(inside.float() * torch.arange(24001, device=dev)).argmax(-1)],
                       torch.zeros_like(near))
    m = hit & any_in
    e_n = float((near[m] - first[m]).abs().max())
    e_f = float((far[m] - last[m]).abs().max())
    agree = float((hit == any_in).float().mean())
    res["aabb_near_far"] = dict(rays=2000, hit_agreement=agree, near_err=e_n, far_err=e_f,
                                passed=agree > 0.995 and e_n < 1e-3 and e_f < 1e-3,
                                note="brute-force step 5e-4, so errors up to 5e-4 are expected")
    extra_tests(res, dev, Ns)
    res["all_passed"] = all(v.get("passed", True) for v in res.values() if isinstance(v, dict))
    res["n_checks"] = sum(1 for v in res.values() if isinstance(v, dict) and "passed" in v)
    res["n_passed"] = sum(1 for v in res.values() if isinstance(v, dict) and v.get("passed") is True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v.get("passed") for k, v in res.items() if isinstance(v, dict)}, indent=1))
    print(f"passed {res['n_passed']} / {res['n_checks']}   all_passed: {res['all_passed']}")
    return res


def extra_tests(res, dev, Ns):
    """Checks for the features added for the formal experiments (attrib.py, render extras, F, capture)."""
    import attrib
    import check_data
    import scene

    # 8. torch SDF (attrib.py) == numpy SDF of check_data.py (independent copy of the formulas)
    rng = np.random.default_rng(11)
    p = rng.uniform(-1, 1, (20000, 3))
    worst = 0.0
    for ob in scene.SCENE["objects"]:
        a = attrib.sdf_object(ob, torch.tensor(p, dtype=torch.float32, device=dev)).cpu().numpy()
        b = check_data.sdf(ob, p)
        worst = max(worst, float(np.abs(a - b).max()))
    res["sdf_torch_vs_check_data"] = dict(points=20000, max_abs_diff=worst, passed=worst < 1e-5)

    # 9. vertex classes of a level == brute force numpy on the same vertices
    N = 20
    cv = attrib.level_class_volume(scene.SCENE["objects"], N, dev).cpu().numpy()
    g = np.arange(N + 1)
    kk, jj, ii = np.meshgrid(g, g, g, indexing="ij")  # linear index i + j(N+1) + k(N+1)^2 -> C order (k, j, i)
    pts = np.stack([ii, jj, kk], -1).reshape(-1, 3) * (2.0 / N) - 1.0
    s = np.min([check_data.sdf(ob, pts) for ob in scene.SCENE["objects"]], 0)
    h = 2.0 / N
    ref = np.where(s > h, attrib.EMPTY, np.where(s < -h, attrib.INSIDE, attrib.SURFACE))
    far = np.abs(np.abs(s) - h) > 1e-5  # ignore vertices within float error of the threshold
    mism = int((cv[far] != ref[far]).sum())
    res["vertex_classes_vs_bruteforce"] = dict(N=N, vertices=int(cv.size), mismatches=mism,
                                               counts=[int((cv == c).sum()) for c in range(3)], passed=mism == 0)

    # 10. gradient attribution on a small hand-made example: brute force per point / corner / class
    enc = nerf.HashGrid3D([3, 6, 11], F=2, log2T=7).to(dev)  # (3+1)^3 = 64 <= 128 dense; 6, 11 hashed
    P = 300
    gq = torch.Generator(device=dev).manual_seed(21)
    x = torch.rand(P, 3, device=dev, generator=gq)
    fg = torch.randn(P, enc.out_dim, device=dev, generator=gq)
    vols = {l: torch.randint(0, 3, ((n + 1) ** 3,), device=dev, generator=gq).to(torch.uint8)
            for l, n in enumerate(enc.Ns)}
    levels = [l for l in range(enc.L) if not enc.dense[l]]
    slots = {2: torch.tensor([0, 5, 17, 99], device=dev)}
    ga = attrib.GradAttribution(enc, vols, levels, duel_slots=slots)
    ga.add(x, fg)
    rows, wts_ref = enc.corner_rows(x)
    xs, fgs, rws, wsn = x.cpu().numpy(), fg.cpu().numpy(), rows.cpu().numpy(), wts_ref.cpu().numpy()
    ok_sum, ok_cls, ok_vis, ok_slot, ok_duel = True, True, True, True, True
    for l in levels:
        N = enc.Ns[l]
        cv_l = vols[l].cpu().numpy()
        bg = np.zeros(3)
        bv = np.zeros(3, dtype=np.int64)
        duel = np.zeros((4, 3))
        sl = slots.get(l)
        for pi in range(P):
            gnorm = float(np.linalg.norm(fgs[pi, 2 * l:2 * l + 2].astype(np.float64)))
            base = np.floor(np.float32(xs[pi]) * np.float32(N)).astype(np.int64)
            for ci, (dx, dy, dz) in enumerate(attrib.CORNERS):
                cx, cy, cz = base[0] + dx, base[1] + dy, base[2] + dz
                c = cv_l[cx + cy * (N + 1) + cz * (N + 1) ** 2]
                bg[c] += wsn[pi, l, ci] * gnorm
                bv[c] += 1
                slot = nerf.spatial_hash3_py(int(cx), int(cy), int(cz), enc.T)
                ok_slot &= slot == rws[pi, l, ci] - enc.offsets[l]
                if sl is not None and slot in sl.tolist():
                    duel[sl.tolist().index(slot), c] += wsn[pi, l, ci] * gnorm
        got = ga.grad[l].cpu().numpy()
        ok_cls &= bool(np.allclose(got, bg, rtol=1e-4, atol=1e-6))
        ok_vis &= bool((ga.visits[l].cpu().numpy() == bv).all()) and int(bv.sum()) == 8 * P
        ok_sum &= abs(got.sum() - ga.total_norm[l]) <= 1e-4 * ga.total_norm[l]
        if sl is not None:
            ok_duel &= bool(np.allclose(ga.duel[l]["acc"].cpu().numpy(), duel, rtol=1e-4, atol=1e-6))
    res["grad_attribution_toy"] = dict(
        points=P, levels=levels, classes_sum_to_total=bool(ok_sum), per_class_vs_bruteforce=bool(ok_cls),
        visits_vs_bruteforce=bool(ok_vis), slots_vs_encoder_rows=bool(ok_slot), per_row_vs_bruteforce=bool(ok_duel),
        passed=bool(ok_sum and ok_cls and ok_vis and ok_slot and ok_duel))

    # 11. slot statistics on a hand-made count table (rows: surface, empty, inside)
    cnt = torch.tensor([[1, 2, 0, 1], [1, 0, 3, 0], [0, 1, 0, 0]])
    st = attrib.slot_stats(cnt)
    # vertices 9, rows with >1 vertex: row0 (2), row1 (3), row2 (3) -> 8/9 collide
    # surface vertices: row0 (1, others 1 empty), row1 (2, others 1 surface + 1 inside each), row3 (1, none)
    exp = dict(collision_rate=8 / 9, mean_others_per_surface_slot=5 / 4, frac_others_empty=1 / 5,
               frac_others_inside=2 / 5, frac_others_surface=2 / 5)
    okst = all(abs(st[k] - v) < 1e-12 for k, v in exp.items())
    res["slot_stats_toy"] = dict(got=st, expected=exp, passed=okst)

    # 12. HashField capture: the captured feature gradient == autograd.grad of the same loss
    cfg = dict(nerf.HASH_DEFAULT, log2T=12, n_max=64)
    torch.manual_seed(0)
    fld = nerf.build_field(cfg).to(dev)
    pts = torch.rand(64, 8, 3, device=dev) * 2 - 1
    dirs = torch.nn.functional.normalize(torch.randn(64, 3, device=dev), dim=-1)
    fld.capture = True
    sig, rgb = fld(pts, dirs)
    loss = (sig.sum() * 1e-3 + rgb.sum())
    x01, feat = fld.captured
    g_ref = torch.autograd.grad(loss, feat, retain_graph=True)[0]
    feat.grad = None  # autograd.grad also fires the retain_grad hook; clear it so .grad holds one backward
    loss.backward()
    cap_err = float((feat.grad - g_ref).abs().max())
    res["capture_feature_grad"] = dict(max_abs_diff=cap_err, passed=cap_err < 1e-6 and x01.shape == (512, 3))

    # 13. colour MLP without direction input: output independent of the view direction
    fld2 = nerf.build_field(dict(cfg, color_dir="none")).to(dev)
    with torch.no_grad():
        _, c1 = fld2(pts, dirs)
        _, c2 = fld2(pts, -dirs)
        _, c3 = fld(pts, dirs)
        _, c4 = fld(pts, -dirs)
    res["no_direction_colour"] = dict(nodir_max_diff=float((c1 - c2).abs().max()),
                                      sh_max_diff=float((c3 - c4).abs().max()),
                                      in_features=fld2.color_net[0].in_features,
                                      passed=float((c1 - c2).abs().max()) == 0.0 and
                                      float((c3 - c4).abs().max()) > 0 and fld2.color_net[0].in_features == 16)

    # 14. render_rays extras do not change the outputs; depth definitions on a ray with a known answer
    class Step(torch.nn.Module):  # sigma = 50 for z < 0, 0 above; colour constant
        def forward(self, pts, dirs):
            R, S, _ = pts.shape
            return torch.where(pts[..., 2] < 0, 50.0, 0.0), torch.full((R, S, 3), 0.25, device=pts.device)

    o = torch.tensor([[0.0, 0.0, 3.0]], device=dev)
    dd = torch.tensor([[0.0, 0.0, -1.0]], device=dev)
    a = nerf.render_rays(Step(), o, dd, 64, perturb=False)
    b = nerf.render_rays(Step(), o, dd, 64, perturb=False, extras=True)
    same = all(torch.equal(u, v) for u, v in zip(a, b[:3]))
    ex = b[3]
    # near = 2, far = 4, S = 64: t_i = 2 + (i + 0.5)/32, delta_i = 1/32 (last: far - t_63 = 0.5/32).
    # z < 0  <=>  t > 3: samples 32..63 have sigma 50.  Reference by explicit products in float64.
    ti = 2 + (np.arange(64) + 0.5) / 32
    de = np.append(np.diff(ti), 4 - ti[-1])
    sg = np.where(ti > 3, 50.0, 0.0)
    al = 1 - np.exp(-sg * de)
    Tr = np.concatenate([[1.0], np.cumprod(1 - al)[:-1]])
    wr = Tr * al
    ref = dict(exp_start=float((wr * ti).sum()), exp=float((wr * (ti + de / 2)).sum()),
               med=float(ti[32] + math.log(2) / 50),  # T = 1 at t_32, then exp(-50 (t - t_32)) = 0.5
               expn=float((wr * (ti + de / 2)).sum() / wr.sum()))
    got = dict(exp_start=float(b[1][0]), exp=float(ex["depth_exp"][0]), med=float(ex["depth_med"][0]),
               expn=float(ex["depth_expn"][0]))
    errs = {k_: abs(got[k_] - ref[k_]) for k_ in ref}
    res["depth_definitions_known_ray"] = dict(outputs_unchanged=same, got=got, ref=ref, max_err=max(errs.values()),
                                              passed=bool(same and max(errs.values()) < 1e-5))

    # 15. piecewise-constant sigma and colour (constant on [t_i, t_{i+1}], i.e. exactly what the quadrature
    #     assumes) against the closed form of Eq. 1: C = sum_k c_k T(a_k)(1 - exp(-sigma_k L_k)) + T(far) * white
    pieces = [(0, 20, 0.0, 0.0), (20, 30, 2.0, 0.9), (30, 40, 8.0, 0.2), (40, 64, 30.0, 0.6)]  # [i0, i1), sigma, c
    sig_t = np.zeros(64)
    col_t = np.zeros(64)
    for i0, i1, sv, cv_ in pieces:
        sig_t[i0:i1], col_t[i0:i1] = sv, cv_

    class Pieces(torch.nn.Module):
        def forward(self, pts, dirs):
            idx = torch.round((3 - pts[..., 2] - 2) * 32 - 0.5).long().clamp(0, 63)
            s_ = torch.tensor(sig_t, dtype=torch.float32, device=pts.device)[idx]
            c_ = torch.tensor(col_t, dtype=torch.float32, device=pts.device)[idx]
            return s_, c_[..., None].expand(*c_.shape, 3)

    c_q, d_q, a_q, e_q = nerf.render_rays(Pieces(), o, dd, 64, perturb=False, extras=True)
    T_a, C_ref, E_ref, med_ref = 1.0, 0.0, 0.0, None
    for i0, i1, sv, cv_ in pieces:
        a0 = ti[i0]
        b0 = ti[i1] if i1 < 64 else 4.0
        L = b0 - a0
        if sv > 0:
            C_ref += cv_ * T_a * (1 - math.exp(-sv * L))
            E_ref += T_a * (a0 - b0 * math.exp(-sv * L) + (1 - math.exp(-sv * L)) / sv)
            if med_ref is None and T_a * math.exp(-sv * L) <= 0.5:
                med_ref = a0 + math.log(2 * T_a) / sv
        T_a *= math.exp(-sv * L)
    C_ref += T_a * 1.0
    e_col = abs(float(c_q[0, 0]) - C_ref)
    e_acc = abs(float(a_q[0]) - (1 - T_a))
    e_med = abs(float(e_q["depth_med"][0]) - med_ref)
    # exp uses interval centres, so it differs from the exact E[t] = int t sigma T dt; bound: delta / 2
    e_exp = abs(float(e_q["depth_exp"][0]) - E_ref)  # both unnormalised (no division by acc)
    res["piecewise_sigma_vs_eq1"] = dict(color_err=float(e_col), acc_err=float(e_acc), med_err=float(e_med), exp_minus_exact_Et=float(e_exp),
                                         passed=bool(e_col < 1e-5 and e_acc < 1e-5 and e_med < 1e-4 and e_exp < 0.5 / 32))

    # 16. corner_rows guard: x = 1.0 stays inside each level's block of rows (and equals x = 1 - 1e-6)
    e4 = nerf.HashGrid3D(Ns, F=2, log2T=19).to(dev)
    xe = torch.tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 0.5], [1.0, 0.0, 0.0]], device=dev)
    r1, w1 = e4.corner_rows(xe)
    r2, w2 = e4.corner_rows(xe.clamp(0, 1 - 1e-6))
    inside = all(bool(((r1[:, l] >= e4.offsets[l]) & (r1[:, l] < e4.offsets[l] + e4.sizes[l])).all())
                 for l in range(e4.L))
    res["corner_rows_x_equals_1"] = dict(rows_inside_level=inside, same_as_clamped=bool(torch.equal(r1, r2)),
                                         passed=inside and bool(torch.equal(r1, r2)))


if __name__ == "__main__":
    main()
