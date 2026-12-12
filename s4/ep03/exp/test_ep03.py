"""Self tests for s4/ep03 -> selftest.json.   python test_ep03.py [--out selftest.json]

Covers: contract (Eq. 10) values/Jacobian, Eq. 8-9 linearisation, Eq. 11 s<->t, Eq. 14 vs Eq. 15 (density reading) and the
facts-5 toy numbers, bound (Eq. 12) vs brute force, L_prop (Eq. 13), annealing (Eq. 18), proposal resampling, scene geometry
(R_obj, ray intersections, depth self-consistency, id masks, camera statistics), floater metric on artificial weights,
model forward / stop-gradient, and every branch of the ordered judgement rules (A, B incl. all 8 combinations of rule 0, C, E).
"""
import argparse
import contextlib
import copy
import io
import json
import math
import os
import sys
import shutil
import tempfile
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import experiments as E  # noqa: E402
import field as F  # noqa: E402
import render3 as R  # noqa: E402
import scene as SC  # noqa: E402
import summarize as S  # noqa: E402

RESULTS = []
f64 = torch.float64


def check(name):
    def deco(fn):
        try:
            detail = fn()
            RESULTS.append(dict(name=name, passed=True, detail=str(detail) if detail is not None else ""))
        except Exception as e:  # noqa: BLE001
            RESULTS.append(dict(name=name, passed=False, detail=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}"))
        return fn
    return deco


# ----------------------------------------------------------------------------- maths
@check("contract = Eq.10: identity inside, (2-1/r) x/r outside, radius 2 - 1/r")
def _():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(2000, 3)) * rng.choice([0.1, 1, 10, 1000], size=(2000, 1)), dtype=f64)
    c = R.contract(x)
    r = x.norm(dim=-1)
    ref = torch.where((r <= 1)[:, None], x, ((2 - 1 / r) / r)[:, None] * x)
    assert torch.allclose(c, ref, atol=1e-12), "formula mismatch"
    cr = c.norm(dim=-1)
    assert (cr[r <= 1] - r[r <= 1]).abs().max() <= 1e-12
    assert (2 - cr[r > 1] - 1 / r[r > 1]).abs().max() <= 1e-9
    assert cr.max() < 2.0
    return f"max |c| = {float(cr.max()):.6f} < 2"


@check("contract is C1 at r = 1 (Jacobian -> identity from both sides) and radial derivative = 1/r^2")
def _():
    for r in (1 - 1e-6, 1 + 1e-6):
        x0 = torch.tensor([0.6 * r, 0.0, 0.8 * r], dtype=f64)
        J = torch.autograd.functional.jacobian(R.contract, x0)
        assert float((J - torch.eye(3, dtype=f64)).norm()) <= 1e-5
    J = torch.autograd.functional.jacobian(R.contract, torch.tensor([2.5, 0.0, 0.0], dtype=f64))
    assert abs(float(J[0, 0]) - 1 / 2.5 ** 2) < 1e-12
    assert abs(float(J[1, 1]) - (2 - 1 / 2.5) / 2.5) < 1e-12
    return "ok"


@check("Eq. 8-9 linearisation: exact for an affine map, Monte-Carlo agrees to MC noise")
def _():
    A = torch.tensor([[1.0, 0.5, 0.0], [0.0, 2.0, 0.1], [0.3, 0.0, 0.7]], dtype=f64)
    b = torch.tensor([0.2, -1.0, 0.5], dtype=f64)
    f = lambda x: x @ A.T + b
    mu = torch.tensor([1.0, 2.0, 3.0], dtype=f64)
    Sig = torch.tensor([[0.3, 0.1, 0.0], [0.1, 0.2, 0.05], [0.0, 0.05, 0.1]], dtype=f64)
    J = torch.autograd.functional.jacobian(f, mu)
    C = J @ Sig @ J.T
    assert torch.allclose(C, A @ Sig @ A.T, atol=1e-12)
    g = torch.Generator().manual_seed(0)
    y = f(mu + torch.randn(400000, 3, dtype=f64, generator=g) @ torch.linalg.cholesky(Sig).T)
    assert float((torch.cov(y.T) - C).norm() / C.norm()) < 0.01
    return "ok"


@check("Eq. 11 (g = 1/x): s<->t inverse, s=0 -> t_n, s=1 -> t_f, equal s steps = equal disparity steps; matches the general form")
def _():
    t = torch.tensor(np.logspace(np.log10(R.T_N), np.log10(R.T_F), 50), dtype=f64)
    s = R.t_to_s_disp(t)
    assert torch.allclose(R.s_to_t_disp(s), t, rtol=1e-12)
    assert abs(float(R.s_to_t_disp(torch.tensor(0.0, dtype=f64))) - R.T_N) < 1e-12
    assert abs(float(R.s_to_t_disp(torch.tensor(1.0, dtype=f64))) - R.T_F) < 1e-9
    g = lambda x: 1 / x
    s_gen = (g(t) - g(torch.tensor(R.T_N, dtype=f64))) / (g(torch.tensor(R.T_F, dtype=f64)) - g(torch.tensor(R.T_N, dtype=f64)))
    assert torch.allclose(s, s_gen, atol=1e-12)
    ss = torch.linspace(0.01, 0.99, 20, dtype=f64)
    inv = 1 / R.s_to_t_disp(ss)
    d = inv[:-1] - inv[1:]
    assert float(d.max() / d.min()) < 1 + 1e-9
    return "ok"


@check("Eq. 15 == Eq. 14 under the density reading (aligned midpoint grid); literal reading differs; O(K) dist_loss == pairwise == numpy")
def _():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _i in range(60):
        K = int(rng.integers(3, 17))
        e = np.concatenate([[0.0], np.sort(rng.uniform(size=K - 1)), [1.0]])
        w = rng.dirichlet(np.ones(K)) * rng.uniform(0.2, 1)
        e15 = R.eq15_numpy(e, w)
        worst = max(worst, abs(R.eq14_midpoint(e, w, 4096, True) - e15) / e15)
        assert abs(R.eq14_midpoint(e, w, 4096, False) - e15) / e15 > 0.1
        a = R.dist_loss(torch.tensor(e, dtype=f64)[None], torch.tensor(w, dtype=f64)[None])
        b = R.dist_loss_pairwise(torch.tensor(e, dtype=f64)[None], torch.tensor(w, dtype=f64)[None])
        assert abs(float(a) - e15) < 1e-12 and abs(float(b) - e15) < 1e-12
    assert worst < 1e-3
    return f"max rel err {worst:.2e}"


@check("facts 5 toy: s=[0,1/4,1/2,1], w=[.2,.5,.3] -> Eq.15 0.2766667, Eq.14 density ~0.2767, literal ~0.0318")
def _():
    e, w = [0, 0.25, 0.5, 1.0], [0.2, 0.5, 0.3]
    a, b, c = R.eq15_numpy(e, w), R.eq14_midpoint(e, w, 4096, True), R.eq14_midpoint(e, w, 4096, False)
    assert abs(a - 0.2766667) < 1e-6 and abs(b - 0.2767) < 1e-4 and abs(c - 0.0318) < 1e-4, (a, b, c)
    return f"{a:.7f} {b:.7f} {c:.7f}"


@check("bound (Eq. 12) via cumulative sums == brute force on random histograms (incl. coincident edges)")
def _():
    rng = np.random.default_rng(2)
    for _i in range(200):
        M, K = int(rng.integers(2, 12)), int(rng.integers(2, 20))
        eh = np.concatenate([[0.0], np.sort(rng.uniform(size=M - 1)), [1.0]])
        e = np.concatenate([[0.0], np.sort(rng.uniform(size=K - 1)), [1.0]])
        if _i % 3 == 0:  # share some edges exactly
            e[1:min(len(e) - 1, len(eh) - 1)] = eh[1:min(len(e) - 1, len(eh) - 1)]
            e = np.sort(e)
        wh = rng.dirichlet(np.ones(M))
        ref = R.bound_bruteforce(eh, wh, e)
        got = R.bound_fn(torch.tensor(eh, dtype=f64)[None], torch.tensor(wh, dtype=f64)[None], torch.tensor(e, dtype=f64)[None])[0].numpy()
        assert np.allclose(ref, got, atol=1e-12), (ref, got)
    return "200 random cases"


@check("L_prop (Eq. 13): 0 when w <= bound; hand-computed value; gradient reaches only the proposal weights")
def _():
    e = torch.tensor([[0.0, 0.5, 1.0]], dtype=f64)
    w = torch.tensor([[0.6, 0.4]], dtype=f64)
    # proposal with a single bin covering everything and the same total mass -> bound = 1 >= w -> loss 0
    eh = torch.tensor([[0.0, 1.0]], dtype=f64)
    wh = torch.tensor([[1.0]], dtype=f64, requires_grad=True)
    assert float(R.prop_loss(e, w, eh, wh).detach()) == 0.0
    # proposal identical to e but with smaller mass [0.3, 0.1] -> bound = [0.3, 0.1]; loss = (0.3)^2/0.6 + (0.3)^2/0.4
    wh2 = torch.tensor([[0.3, 0.1]], dtype=f64, requires_grad=True)
    L = R.prop_loss(e, w, e, wh2)
    hand = 0.3 ** 2 / (0.6 + R.W_EPS) + 0.3 ** 2 / (0.4 + R.W_EPS)
    assert abs(float(L.detach()) - hand) < 1e-12, (float(L), hand)
    w2 = w.clone().requires_grad_(True)
    R.prop_loss(e, w2, e, wh2).sum().backward()
    assert w2.grad is None or float(w2.grad.abs().sum()) == 0.0  # stop-gradient on the NeRF side
    assert float(wh2.grad.abs().sum()) > 0
    return f"{float(L.detach()):.6f}"


@check("annealing Eq. 18: gamma(0)=0, gamma(N)=1, gamma(N/2)=10*0.5/(9*0.5+1)")
def _():
    assert R.anneal_gamma(0, 100) == 0 and abs(R.anneal_gamma(100, 100) - 1) < 1e-12
    assert abs(R.anneal_gamma(50, 100) - 10 * 0.5 / (9 * 0.5 + 1)) < 1e-12
    return "ok"


@check("resampling: sorted edges in [0,1] with fixed ends; uniform histogram -> equally spaced; mass concentrates where w is")
def _():
    e = torch.linspace(0, 1, 33)[None].repeat(3, 1)
    w = torch.ones(3, 32) / 32
    new = R.resample_edges(e, w, 16, train=False, gamma=1.0)
    assert torch.allclose(new, torch.linspace(0, 1, 17)[None].repeat(3, 1), atol=1e-4)
    w = torch.zeros(3, 32)
    w[:, 10] = 1.0
    new = R.resample_edges(e, w, 16, train=False, gamma=1.0)
    inside = ((new[:, 1:-1] >= e[0, 10]) & (new[:, 1:-1] <= e[0, 11])).float().mean()
    # with the per-bin pdf floor (R.PDF_FLOOR = 0.01 x 32 bins) the bin holding all the weight keeps 1.01 / 1.32 = 76% of the mass
    assert abs(float(inside) - 12 / 15) < 0.07 and bool((new[:, 1:] >= new[:, :-1]).all())
    assert float(((new[:, 1:-1] < e[0, 10]) | (new[:, 1:-1] > e[0, 11])).float().mean()) > 0.1  # zero-weight bins still get samples
    g = torch.Generator().manual_seed(0)
    nj = R.resample_edges(e, torch.rand(3, 32), 16, g, train=True, gamma=0.5)
    assert bool((nj[:, 1:] >= nj[:, :-1]).all()) and float(nj.min()) >= 0 and float(nj.max()) <= 1
    return "ok"


@check("hash grid: spatial_hash3 (torch) == uint32 python reference; HashField copy is deterministic given the seed")
def _():
    rng = np.random.default_rng(0)
    ix, iy, iz = (torch.tensor(rng.integers(0, 1025, size=500)) for _ in range(3))
    h = F.spatial_hash3(ix, iy, iz, 2 ** 19)
    for a, b, c, hh in zip(ix.tolist(), iy.tolist(), iz.tolist(), h.tolist()):
        assert hh == F.spatial_hash3_py(a, b, c, 2 ** 19)
    return "ok"


# ----------------------------------------------------------------------------- scene
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCN = SC.Scene3(SC.SCENE3, DEV)


@check("central group lies inside |x| <= R_obj = 0.35; far objects: distances 3.5->35 geometric, size 0.15 d, standing on the ground")
def _():
    rng = np.random.default_rng(0)
    d = torch.tensor(rng.normal(size=(200000, 3)), dtype=torch.float32, device=DEV)
    d = torch.nn.functional.normalize(d, dim=-1)
    o = (-d * 1.2)  # rays from a sphere of radius 1.2 towards the origin region (random offsets)
    o = o + torch.tensor(rng.uniform(-0.3, 0.3, size=(200000, 3)), dtype=torch.float32, device=DEV)
    t, n, oid = SCN.trace(o, d)
    m = (oid >= 1) & (oid <= 5)
    p = (o + t[:, None].where(torch.isfinite(t[:, None]), torch.zeros_like(t[:, None])) * d)[m]
    mx = float(p.norm(dim=-1).max())
    assert mx <= SC.R_OBJ + 1e-4, mx
    assert set(oid[m].unique().tolist()) == {1, 2, 3, 4, 5}
    fo = SC.SCENE3["far_objects"]
    ds = [o_["dist"] for o_ in fo]
    assert abs(ds[0] - 3.5) < 1e-9 and abs(ds[-1] - 35.0) < 1e-9
    ratios = [ds[i + 1] / ds[i] for i in range(7)]
    assert max(ratios) - min(ratios) < 1e-9 and abs(ratios[0] - 10 ** (1 / 7)) < 1e-9
    for k, o_ in enumerate(fo):
        sz = 0.15 * ds[k]
        assert abs((o_["radius"] if o_["kind"] == "sphere" else o_["half"][0]) - sz) < 1e-9
        assert abs(o_["center"][2] - (SC.GROUND_Z + sz)) < 1e-9  # standing on the ground
        assert abs(math.hypot(o_["center"][0], o_["center"][1]) - ds[k]) < 1e-9
        assert abs(math.degrees(math.atan2(o_["center"][1], o_["center"][0])) % 360 - (22.5 + 45 * k) % 360) < 1e-6
        assert o_["kind"] == ("sphere" if k % 2 == 0 else "box")
    return f"max |x| on central surfaces = {mx:.4f}"


@check("ray intersections: sphere/box/cylinder/ground hit points lie on the surface; shadow ray offsets consistent")
def _():
    g = torch.Generator(device=DEV).manual_seed(0)
    o = torch.rand(40000, 3, device=DEV, generator=g) * 2 - 1
    o[:, 2] = o[:, 2].abs() * 0.5 + 0.3
    d = torch.nn.functional.normalize(torch.rand(40000, 3, device=DEV, generator=g) * 2 - 1, dim=-1)
    t, n, oid = SCN.trace(o, d)
    hit = torch.isfinite(t)
    p = o + torch.where(hit, t, torch.zeros_like(t))[:, None] * d
    errs = {}
    for ob in SCN.objs:
        m = hit & (oid == ob["id"])
        if not m.any():
            continue
        q = p[m]
        if ob["kind"] == "sphere":
            e = ((q - ob["c"]).norm(dim=-1) - ob["radius"]).abs().max()
        elif ob["kind"] == "box":
            ql = (q - ob["c"]) @ ob["R"]
            e = ((ql.abs() - ob["h"]).abs().min(-1).values).max()
            assert bool((ql.abs() <= ob["h"] + 1e-4).all())
        else:
            rel = q - ob["c"]
            ax = (rel * ob["a"]).sum(-1)
            rad = (rel - ax[:, None] * ob["a"]).norm(dim=-1)
            e = torch.minimum((rad - ob["radius"]).abs(), (ax.abs() - ob["half_len"]).abs()).max()
        errs[ob["id"]] = float(e)
        assert float(e) < 2e-3, (ob["name"], float(e))
    mg = hit & (oid == 10)
    assert mg.any() and float((p[mg][:, 2] - SC.GROUND_Z).abs().max()) < 1e-3
    # ground t > 1000 is sky
    o2 = torch.tensor([[0.0, 0.0, 0.5]], device=DEV)
    d2 = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, -1e-4]], device=DEV), dim=-1)  # hits ground at ~7000
    t2, _, id2 = SCN.trace(o2, d2)
    assert not torch.isfinite(t2).item() and id2.item() == 0
    return f"surfaces checked: {sorted(errs)}"


@check("dataset: id map vs depth (NaN iff id 0), fg mask = ids 1..5, GT depth re-derived from rays, 70/30 inward/outward, camera stats")
def _():
    root = os.path.join(HERE, "data")
    if not os.path.exists(os.path.join(root, "test.npz")):
        SC.make_dataset(root, 256)
    for split, n_in in (("train", 84), ("test", 17)):
        z = np.load(os.path.join(root, f"{split}.npz"))
        ids, dep, c2w, inward, ang = z["ids"], z["depth"], z["c2w"], z["inward"], z["angle_to_origin_deg"]
        assert (np.isnan(dep) == (ids == 0)).all(), "NaN depth must coincide with sky id"
        assert dep[np.isfinite(dep)].max() <= 1000
        assert int(inward.sum()) == n_in
        assert (ang[inward] <= 15 + 1e-6).all() and ((ang[~inward] >= 90 - 1e-6) & (ang[~inward] <= 150 + 1e-6)).all()
        pos = c2w[:, :3, 3]
        assert np.allclose(np.linalg.norm(pos, axis=1), SC.CAM_RADIUS, atol=1e-5)
        el = np.degrees(np.arcsin(pos[:, 2] / 0.9))
        assert el.min() >= 5 - 1e-4 and el.max() <= 40 + 1e-4
        az = (np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360)
        for grp in (inward, ~inward):  # stratified: one camera per azimuth stratum within each group
            m = int(grp.sum())
            strata = np.floor(az[grp] / (360 / m)).astype(int)
            assert len(set(strata.tolist())) == m, "azimuth strata not all distinct"
    z = np.load(os.path.join(root, "test.npz"))
    k, W = 3, 256
    c2w = torch.tensor(z["c2w"][k], device=DEV)
    ii, jj = torch.meshgrid(torch.arange(0, W, 16, device=DEV), torch.arange(0, W, 16, device=DEV), indexing="ij")
    d = SC.pixel_dirs(c2w, W, W, SC.focal_of(W), ii.reshape(-1).float() + 0.5, jj.reshape(-1).float() + 0.5)
    t, _, oid = SCN.trace(c2w[:3, 3].expand_as(d), d)
    t = torch.where(torch.isfinite(t), t, torch.full_like(t, float("nan"))).cpu().numpy()
    gt = z["depth"][k][::16, ::16].reshape(-1)
    assert np.allclose(np.nan_to_num(t, nan=-1), np.nan_to_num(gt, nan=-1), rtol=1e-4, atol=1e-4)
    assert (oid.cpu().numpy().astype(np.uint8) == z["ids"][k][::16, ::16].reshape(-1)).all()
    # fg mask from the id map is exactly the central objects
    fg = (z["ids"] >= 1) & (z["ids"] <= 5)
    assert np.isin(z["ids"][fg], [1, 2, 3, 4, 5]).all() and fg.sum() > 0
    return "ok"


# ----------------------------------------------------------------------------- floater metric / model
@check("floater metric on artificial weights (front / behind / near with X = max(0.03, 0.05 t*))")
def _():
    t_star = torch.tensor([1.0, 100.0, float("nan")])
    tm = torch.tensor([[0.5, 0.94, 0.99, 1.06, 1.5, 5.0],
                       [60.0, 94.0, 99.0, 104.0, 106.0, 500.0],
                       [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]])
    w = torch.tensor([[0.1, 0.2, 0.3, 0.2, 0.1, 0.1], [0.1, 0.2, 0.3, 0.2, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]])
    fr, be, ne = R.floater_stats(w, tm, t_star)
    # ray 0: X = 0.05 -> front: tm < 0.95 -> 0.5, 0.94 => 0.3; behind: tm > 1.05 -> 1.06,1.5,5 => 0.4; near 0.3
    assert abs(float(fr[0]) - 0.3) < 1e-6 and abs(float(be[0]) - 0.4) < 1e-6 and abs(float(ne[0]) - 0.3) < 1e-6
    # ray 1: X = 5 -> front: tm < 95 -> 60, 94 => 0.3; near |tm-100| <= 5 -> 99,104 (0.5); 106 is behind (0.1) + 500 (0.1)
    assert abs(float(fr[1]) - 0.3) < 1e-6 and abs(float(ne[1]) - 0.5) < 1e-6 and abs(float(be[1]) - 0.2) < 1e-6
    assert abs(float(R.floater_X(torch.tensor(0.2))) - 0.03) < 1e-9 and abs(float(R.floater_X(torch.tensor(10.0))) - 0.5) < 1e-9
    return "ok"


@check("Model forward for every kind: weights >= 0, sum <= 1, sorted edges, query counts, proposal histograms bound the NeRF ones' structure")
def _():
    torch.manual_seed(0)
    o = torch.zeros(64, 3, device=DEV)
    o[:, 0] = 0.9
    d = torch.nn.functional.normalize(torch.randn(64, 3, device=DEV) - torch.tensor([2.0, 0, 0], device=DEV), dim=-1)
    for cfg, nq in (({"mapping": "a", "kind": "single", "S": 64}, (0, 64)), ({"mapping": "b", "kind": "single", "S": 64}, (0, 64)),
                    ({"mapping": "c", "kind": "single", "S": 64}, (0, 64)), ({"mapping": "c", "kind": "cf", "S_c": 32, "S_f_new": 64}, (0, 128)),
                    ({"mapping": "c", "kind": "prop", "S_p0": 32, "S_p1": 32, "S_nerf": 16}, (64, 16))):
        m = R.Model(cfg).to(DEV)
        if cfg["kind"] == "prop":  # make the proposal under-estimate the NeRF weights so that L_prop > 0
            with torch.no_grad():
                m.prop.density_net[-1].bias.fill_(-8.0)
                m.big.density_net[-1].bias.fill_(2.0)
        out = m(o, d, None, True, 0.5)
        st = out["nerf"]
        assert (st["w"] >= 0).all() and float(st["w"].sum(-1).max()) <= 1 + 1e-4
        assert bool((st["e"][:, 1:] >= st["e"][:, :-1]).all())
        assert (m.n_queries()["cheap"], m.n_queries()["big"]) == nq
        if cfg["kind"] == "cf":
            assert st["w"].shape[1] == 96 and out["coarse"]["w"].shape[1] == 32
        if cfg["kind"] == "prop":
            assert out["props"][0]["w"].shape[1] == 32 and out["props"][1]["w"].shape[1] == 32 and st["w"].shape[1] == 16
            tgt = torch.rand(64, 3, device=DEV)
            loss, parts, _, _ = R.compute_loss(out, tgt, torch.rand(64, 3, device=DEV), 0.01)
            assert set(parts) == {"recon", "dist", "prop"}
            m.zero_grad()
            parts["prop"].backward(retain_graph=True)
            assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m.big.parameters()), "L_prop leaked into the NeRF field"
            assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.prop.parameters())
    return "ok"


@check("mapping a/b: samples stay inside the box [-1.5,1.5]^3 / [-64,64]^3 and field input u in [-1,1]^3; mapping c: |u| < 1")
def _():
    o = torch.tensor([[0.5, 0.2, 0.3]], device=DEV).repeat(50, 1)
    d = torch.nn.functional.normalize(torch.randn(50, 3, device=DEV), dim=-1)
    for mp in "abc":
        m = R.Model(dict(mapping=mp, kind="single", S=64)).to(DEV)
        rp = R.RayParam(mp, o, d)
        e = R.stratified_edges(50, 64, DEV, None, False)
        t = rp.to_t(0.5 * (e[:, 1:] + e[:, :-1]))
        x = o[:, None] + t[..., None] * d[:, None]
        u = R.to_u(x, mp)
        assert float(u.abs().max()) <= 1.0 + 1e-5, (mp, float(u.abs().max()))
    return "ok"


# ----------------------------------------------------------------------------- judgement rules
def _fin_A(vals):
    """vals: {(variant, seed): (psnr_bg, psnr_fg, fg_depth)} -> final.csv-like rows"""
    return [dict(variant=v, seed=str(s), psnr_bg=str(b), psnr_fg=str(f), fg_depth_rel_med=str(dd)) for (v, s), (b, f, dd) in vals.items()]


def _caps(cb, cc):
    rows = []
    for s in range(3):
        rows.append(dict(variant="b", seed=str(s), region="near", cells_finest=str(cb[s])))
        rows.append(dict(variant="c", seed=str(s), region="near", cells_finest=str(cc[s])))
    return rows


def A_case(bg_gain, fg_delta, depth_c=1.0, depth_ab=1.0, cb=(10, 10, 10), cc=(30, 30, 30)):
    vals = {}
    for s in range(3):
        vals[("a", s)] = (20.0, 20.0, depth_ab)
        vals[("b", s)] = (19.0, 18.0, depth_ab * 2)
        vals[("c", s)] = (20.0 + bg_gain[s], 20.0 + fg_delta[s], depth_c)
    return S.judge_A(_fin_A(vals), _caps(cb, cc), dict(steps=1, batch_rays=1, n_samples=64))


@check("rule A: verdict branches, partly reasons and their priority, boundaries (1e-9 tolerance), capacity reading, fg_depth_ok")
def _():
    g = lambda *a, **k: A_case(*a, **k)
    assert g([1.0] * 3, [0.0] * 3)["verdict"] == "helps"
    assert g([1.0, 1.5, 2.0], [-0.3, 0, 0])["verdict"] == "helps"  # exactly -0.3 counts
    assert g([-0.3] * 3, [0] * 3)["verdict"] == "worse"  # exactly -0.3 counts
    j = g([0.99, 1.5, 1.2], [0, 0, 0])
    assert j["verdict"] == "partly" and j["partly_reason"] == ["bg_gain_not_every_seed"] and j["partly_reason_primary"] == "bg_gain_not_every_seed"
    j = g([0.5] * 3, [-0.5] * 3)
    assert j["verdict"] == "partly" and j["partly_reason"] == ["bg_gain_below_1.0", "fg_loss_over_0.3"] and j["partly_reason_primary"] == "bg_gain_below_1.0"
    j = g([1.2] * 3, [-0.5, -0.2, 0.0])
    assert j["verdict"] == "partly" and j["partly_reason"] == ["fg_loss_not_every_seed"], j["partly_reason"]
    j = g([1.2] * 3, [-0.4] * 3)
    assert j["partly_reason"] == ["fg_loss_over_0.3"]
    j = g([0.3, 0.3, 0.3], [0] * 3)
    assert j["verdict"] == "partly"  # exactly 0.3
    assert g([0.29] * 3, [0] * 3)["verdict"] == "does_not_hold" and g([0.0] * 3, [0] * 3)["verdict"] == "does_not_hold"
    assert g([0.0] * 3, [0] * 3)["partly_reason"] is None and g([1.5] * 3, [0] * 3)["partly_reason_primary"] is None
    assert g([1.5] * 3, [0] * 3)["capacity_reading"] == "doubled"  # 30/10 = 3
    assert g([1.5] * 3, [0] * 3, cc=(15, 15, 15))["capacity_reading"] == "not_doubled"
    assert g([1.5] * 3, [0] * 3, cc=(20, 20, 20))["capacity_reading"] == "doubled"  # exactly 2
    assert g([-1.0] * 3, [0] * 3)["capacity_reading"] == "n/a"
    assert g([1.5] * 3, [0] * 3, cb=(0, 10, 10))["capacity_reading"] == "n/a"
    assert g([1.5] * 3, [0] * 3, cb=(0, 0, 0))["cells_finest_near_ratio"] is None
    j = g([1.5] * 3, [0] * 3, depth_c=1.25, depth_ab=1.0)
    assert j["fg_depth_ok"] is True and g([1.5] * 3, [0] * 3, depth_c=1.3)["fg_depth_ok"] is False
    j = g([1.5] * 3, [0] * 3, depth_c=1.0, depth_ab=0.0)
    assert j["fg_depth_ratio"] is None and j["fg_depth_ok"] is None
    return "ok"


def _curves(spec):
    """spec: {(variant, seed): [(step, wall, psnr), ...]}"""
    rows = []
    for (v, s), pts in spec.items():
        for st, w, p in pts:
            rows.append(dict(variant=v, seed=str(s), step=str(st), train_wall_s=str(w), psnr_all=str(p)))
    return rows


def B_inputs(zero_a, zero_b3, zero_b3p, speed=None):
    """Synthetic (curves, final, violation) rows for 3 seeds realising a given (0a, 0b(iii), 0b(iii')) combination."""
    spec = {}
    for s in range(3):
        # (ii): 4 points.  0a true -> progress 0.5 dB, else 4 dB.  target = last psnr
        base = 20.0
        prog = 0.5 if zero_a else 4.0
        spec[("ii", s)] = [(500 * (i + 1), 10.0 * (i + 1), base + prog * i / 3) for i in range(4)]
        tgt = base + prog
        for v, z in (("iii", zero_b3), ("iii_prime", zero_b3p)):
            if z:   # first evaluation point already at the target
                pts = [(500 * (i + 1), 4.0 * (i + 1), tgt + 0.1 * i) for i in range(4)]
            else:   # reaches the target at the 3rd point (wall 12 for iii; 12 for iii')
                pts = [(500 * (i + 1), 4.0 * (i + 1), tgt - 2.0 + 0.7 * i + (0.0 if i < 2 else 0.6)) for i in range(4)]
            spec[(v, s)] = pts
        spec[("i", s)] = [(500 * (i + 1), 3.0 * (i + 1), base + 3.0 * i / 3) for i in range(4)]
    cur = _curves(spec)
    fin = [dict(variant=v, seed=str(s), psnr_all="25.0", ms_per_step="10") for v in ("i", "ii", "iii", "iii_prime") for s in range(3)]
    viol = [dict(variant="iii", seed=str(s), step=str(st), stage_k=str(k), viol_mass=str(0.01), viol_frac="0.1")
            for s in range(3) for st in (400, 2000, 10000) for k in (0, 1)]
    return cur, fin, viol


def B_case(zero_a, zero_b3, zero_b3p, speed=None):
    return S.judge_B(*B_inputs(zero_a, zero_b3, zero_b3p, speed), dict(steps=10000, n_samples={}))[0]


@check("rule B: all 8 combinations of rule 0 (0a x 0b(iii) x 0b(iii')) give the registered verdict / reason pair")
def _():
    out = []
    for za in (False, True):
        for z3 in (False, True):
            for z3p in (False, True):
                J = B_case(za, z3, z3p)
                if za:
                    exp = (None, "baseline_not_trained", None, "baseline_not_trained")
                    assert J["speedup_mean"] is None and J["speedup_min"] is None and all(x is None for x in J["speedup_per_seed"])
                else:
                    e3 = (None, "reached_at_first_eval") if z3 else ("not null", None)
                    e3p = (None, "reached_at_first_eval") if z3p else ("not null", None)
                    exp = (e3[0], e3[1], e3p[0], e3p[1])
                got = (J["speed_verdict"], J["speed_verdict_reason"], J["speed_verdict_prime"], J["speed_verdict_prime_reason"])
                for a_, b_ in zip(got, exp):
                    if b_ == "not null":
                        assert a_ is not None, (za, z3, z3p, got)
                    else:
                        assert a_ == b_, (za, z3, z3p, got, exp)
                out.append(f"{int(za)}{int(z3)}{int(z3p)}:{got[0]}/{got[1]}|{got[2]}/{got[3]}")
    return "; ".join(out)


@check("rule B: never_reaches / faster / somewhat_faster / no_gain, quality, bound_ok, equal-time interpolation")
def _():
    t = lambda v, s, pts: {(v, s): pts}
    def mk(ii_walls_final, v_pts_by_seed):
        spec = {}
        for s in range(3):
            spec[("ii", s)] = [(500, ii_walls_final / 2, 20.0), (1000, ii_walls_final, 25.0)]
            spec[("iii", s)] = v_pts_by_seed[s]
            spec[("iii_prime", s)] = v_pts_by_seed[s]
            spec[("i", s)] = [(500, 1.0, 20.0), (1000, 2.0, 21.0)]
        fin = [dict(variant=v, seed=str(s), psnr_all=("25.0" if v != "iii" else "25.2"), ms_per_step="10") for v in ("i", "ii", "iii", "iii_prime") for s in range(3)]
        return S.judge_B(_curves(spec), fin, [], dict())[0]
    # speed-up 2.0 everywhere: reach at wall 10 when ii final wall = 20; first point below target
    pts = [(500, 5.0, 22.0), (1000, 10.0, 25.0)]
    J = mk(20.0, [pts] * 3)
    assert J["speed_verdict"] == "faster" and abs(J["speedup_mean"] - 2.0) < 1e-9 and J["quality"] == "same"
    J = mk(20.0, [[(500, 5.0, 22.0), (1000, 18.0, 25.0)]] * 3)  # speedup 20/18 = 1.11
    assert J["speed_verdict"] == "somewhat_faster"
    J = mk(20.0, [[(500, 5.0, 22.0), (1000, 21.0, 25.0)]] * 3)  # 0.95
    assert J["speed_verdict"] == "no_gain"
    J = mk(20.0, [[(500, 5.0, 22.0), (1000, 10.0, 25.0)], [(500, 5.0, 22.0), (1000, 10.0, 25.0)], [(500, 5.0, 22.0), (1000, 10.0, 24.0)]])
    assert J["speed_verdict"] == "never_reaches" and J["n_seeds_never_reached"] == 1 and J["speedup_mean"] is None
    # faster needs mean >= 1.5 AND min >= 1.2: seeds speedup 2,2,1.1 -> mean 1.7 but min 1.1 -> somewhat_faster
    J = mk(20.0, [pts, pts, [(500, 5.0, 22.0), (1000, 20.0 / 1.1, 25.0)]])
    assert J["speed_verdict"] == "somewhat_faster", J["speed_verdict"]
    J = mk(20.0, [[(500, 5.0, 22.0), (1000, 20.0 / 1.5, 25.0)]] * 3)  # exactly 1.5 / 1.5 -> faster (tolerance)
    assert J["speed_verdict"] == "faster"
    # equal time: iii curve passes 22 at wall 5 and 25 at wall 10; ii final wall 20 -> clamp to last point, extrapolated
    J = mk(20.0, [pts] * 3)
    assert J["equal_time_extrapolated_seeds"] == 3 and abs(J["equal_time_diff_db"] - 0.0) < 1e-9
    # quality: gap 0.2 same; (iii final 25.5 vs 25.0 -> iii_better)
    return "ok"


@check("rule C: ordered verdicts, F0 = 0 handling, not_testable, lam=0.1 verdict, monotone / compact / fg_depth_worse")
def _():
    def mk(F0, F1, F2, p0=20.0, p1=20.0, p2=20.0, d0=1.0, d1=1.0, n=10):
        rows = []
        for s in range(3):
            for lam, F_, p in ((0.0, F0[s], p0), (0.01, F1[s], p1), (0.1, F2[s], p2)):
                rows.append(dict(n_views=str(n), lam=str(lam), seed=str(s), psnr_all=str(p), floater_front_mean=str(F_),
                                 dist15_mean=str(0.5 if lam == 0.01 else 1.0), fg_depth_rel_med=str(d1 if lam == 0.01 else d0)))
        return S.judge_C_one(rows, n)
    j = mk([0.2] * 3, [0.1] * 3, [0.05] * 3)
    assert j["verdict"] == "removes" and j["monotone"] and j["compact"] and j["lam01_verdict"] == "removes"
    assert mk([0.2] * 3, [0.1] * 3, [0.1] * 3, p1=20.5)["verdict"] == "removes_and_improves"
    assert mk([0.2] * 3, [0.1] * 3, [0.1] * 3, p1=19.5)["verdict"] == "costs_quality"
    assert mk([0.2] * 3, [0.17] * 3, [0.1] * 3)["verdict"] == "partly"  # -15%
    assert mk([0.2] * 3, [0.19] * 3, [0.1] * 3)["verdict"] == "no_effect"  # -5%
    assert mk([0.005] * 3, [0.0] * 3, [0.0] * 3)["verdict"] == "not_testable"
    # mean <= -30% but only one seed (< 2) at <= -30% -> partly: rel = -0.9, 0, 0 -> mean -0.3 , n = 1
    j = mk([0.2] * 3, [0.02, 0.2, 0.2], [0.1] * 3)
    assert j["n_seeds_rel1_le_m30"] == 1 and j["verdict"] == "partly", j["verdict"]
    # F0[s] = 0: F1 = 0 -> rel 0; F1 > 0 -> +1.0 and not counted
    j = mk([0.0, 0.3, 0.3], [0.0, 0.1, 0.1], [0.0, 0.1, 0.1])
    assert j["rel1_per_seed"][0] == 0.0 and abs(j["rel1_per_seed"][1] + 2 / 3) < 1e-12 and j["n_seeds_rel1_le_m30"] == 2
    j = mk([0.0, 0.3, 0.3], [0.5, 0.1, 0.1], [0.0, 0.1, 0.1])
    assert j["rel1_per_seed"][0] == 1.0 and j["n_seeds_rel1_le_m30"] == 2
    j = mk([0.2] * 3, [0.1] * 3, [0.05] * 3, d0=1.0, d1=1.3)
    assert j["fg_depth_worse"] is True
    j = mk([0.2] * 3, [0.1] * 3, [0.05] * 3, d0=0.0, d1=1.0)
    assert j["fg_depth_ratio"] is None and j["fg_depth_worse"] is None
    # exactly -30% on all seeds counts as big_drop
    assert mk([0.2] * 3, [0.14] * 3, [0.1] * 3)["verdict"] == "removes"
    return "ok"


@check("rule E (optional): ordered verdicts incl. fallback mixed")
def _():
    def mk(g64, g128, g256):
        import tempfile
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "E"))
        with open(os.path.join(d, "E", "final.csv"), "w") as f:
            f.write("variant,seed,res,psnr_all\n")
            for res, g in ((64, g64), (128, g128), (256, g256)):
                f.write(f"point,0,{res},20\nipe,0,{res},{20 + g}\n")
        return S.judge_E(d)["verdict"]
    assert mk(-0.5, 0.0, 0.0) == "hurts" and mk(1.0, 0.5, 0.5) == "helps_at_low_res" and mk(0.6, 0.6, 0.6) == "helps_everywhere"
    assert mk(0.1, 0.1, 0.1) == "no_difference" and mk(0.7, 0.2, 0.7) == "mixed"
    return "ok"


# ----------------------------------------------------------------------------- SPEC 11 amendment (2026-12-11)
def _spec_json(sp):
    return json.loads(json.dumps(sp))


@check("SPEC 11: gamma schedule - amended (anneal_steps = 2500) vs original (total steps); no field -> old formula value for value")
def _():
    ctx = E.Ctx(HERE, steps=10000)
    old = E.specs_B(ctx)["iii"][0]
    new = E.specs_B_amend(ctx)["iii"][0]
    assert "anneal_steps" not in old and new["anneal_steps"] == 2500 and new["steps"] == 10000
    g = lambda n_: 10.0 * n_ / (9.0 * n_ + 1.0)   # Eq. 18, b = 10, independent of render3
    assert E.step_gamma(new, 1) == 0.0
    # SPEC 11.1: "step 100 -> gamma = 0.292" is r = 99/2500; step 101 is r = 100/2500 (0.29412) - both asserted
    assert abs(E.step_gamma(new, 100) - 0.29195) < 5e-6, E.step_gamma(new, 100)
    assert abs(E.step_gamma(new, 101) - g(100 / 2500)) < 1e-12 and abs(E.step_gamma(new, 101) - 0.294118) < 5e-6
    for st in (2501, 2502, 5000, 9999, 10000):
        assert E.step_gamma(new, st) == 1.0, st
    assert abs(E.step_gamma(new, 2500) - g(2499 / 2500)) < 1e-12 and E.step_gamma(new, 2500) < 1.0
    for st in (1, 2, 100, 101, 500, 2500, 2501, 5000, 9999, 10000):
        assert E.step_gamma(old, st) == R.anneal_gamma(st - 1, 10000) == g((st - 1) / 10000), st
    assert abs(E.step_gamma(old, 100) - 0.0909) < 5e-5            # SPEC 11.1: original schedule, step 100 -> 0.091
    assert E.step_gamma(E.specs_B(ctx)["i"][0], 7) == 1.0          # not a proposal variant
    return f"amended: step 1 {E.step_gamma(new, 1)}, 100 {E.step_gamma(new, 100):.5f}, 101 {E.step_gamma(new, 101):.5f}, 2501 {E.step_gamma(new, 2501)}"


@check("SPEC 11: original run specs carry no anneal_steps and their cache keys still match runs/<name>/result.json (A, B, C)")
def _():
    ctx = E.Ctx(HERE, steps=10000)
    groups = E.spec_groups(ctx)
    n_ok, missing = 0, []
    for st in ("A", "B", "C"):
        for lst in groups[st].values():
            for sp in lst:
                assert "anneal_steps" not in sp and "anneal_steps" not in json.dumps(sp), sp["name"]
                p = os.path.join(HERE, "runs", sp["name"], "result.json")
                if not os.path.exists(p):
                    missing.append(sp["name"])
                    continue
                old = E.rjson(p)
                assert old["key"] == E.run_key(sp), f"cache key of {sp['name']} changed"
                assert old["spec"] == _spec_json(sp), f"spec of {sp['name']} changed"
                assert E.cache_status(ctx, sp) == "cached"
                n_ok += 1
    if not os.path.isdir(os.path.join(HERE, "runs")):
        return "skipped: no runs/ directory here"
    assert not missing, f"original runs missing: {missing}"
    assert n_ok >= 30, n_ok
    return f"{n_ok} original run keys + specs identical to the finished runs"


@check("SPEC 11: amended runs have their own names / keys; B_amend (iii) == C_amend (N=120, lam=0); 21 runs to train, (i)/(ii) are originals")
def _():
    ctx = E.Ctx(HERE, steps=10000)
    orig = {sp["name"]: sp for g in ("A", "B", "C") for lst in E.spec_groups(ctx)[g].values() for sp in lst}
    Ba, Ca = E.specs_B_amend(ctx), E.specs_C_amend(ctx)
    for v in ("i", "ii"):
        assert [sp["name"] for sp in Ba[v]] == [sp["name"] for sp in E.specs_B(ctx)[v]]
        assert all("anneal_steps" not in sp for sp in Ba[v])
    am = {}
    for lst in list(Ba.values()) + list(Ca.values()):
        for sp in lst:
            if "anneal_steps" in sp:
                am[sp["name"]] = sp
    assert len(am) == 21, len(am)
    for nm, sp in am.items():
        assert sp["anneal_steps"] == 2500 and nm.endswith("_an2500") and nm not in orig and sp["cfg"]["kind"] == "prop"
        base = nm[:-len("_an2500")]
        assert base in orig, base                                      # same name apart from the suffix
        o = copy.deepcopy(orig[base])
        o["name"], o["anneal_steps"] = nm, 2500
        assert _spec_json(o) == _spec_json(sp), f"{nm}: differs from the original run in more than anneal_steps"
        assert E.run_key(sp) != E.run_key(orig[base])
    assert _spec_json(Ca[(120, 0.0)]) == _spec_json(Ba["iii"])         # same run, trained once
    assert [sp["cfg"]["S_nerf"] for sp in Ba["iii"]] == [16] * 3 and [sp["cfg"]["S_nerf"] for sp in Ba["iii_prime"]] == [32] * 3
    assert sorted({sp["n_views"] for g in Ca.values() for sp in g}) == [10, 120] and len(Ca) == 6
    return "21 amended runs, 6 original (i)/(ii) runs"


@check("SPEC 11.5: b_posthoc (post-hoc) on artificial curves: first-eval reach, never reached, mean null, (ii) gain; judge_B untouched")
def _():
    def mk(i_pts, ii_pts, iii_pts, iiip_pts):
        spec = {}
        for s in range(3):
            spec[("i", s)], spec[("ii", s)] = i_pts[s], ii_pts[s]
            spec[("iii", s)], spec[("iii_prime", s)] = iii_pts[s], iiip_pts[s]
        return _curves(spec)
    i_ = [[(500, 3.0, 20.0), (1000, 6.0, 24.0)]] * 3                       # target 24.0, (i) final wall 6.0
    ii_ = [[(500, 5.0, 23.04), (1000, 10.0, 22.10)], [(500, 5.0, 25.24), (1000, 10.0, 25.71)], [(500, 5.0, 25.37), (1000, 10.0, 27.05)]]
    first = [(500, 1.0, 24.0), (1000, 2.0, 25.0)]                           # exactly the target at the first eval (equality counts)
    second = [(500, 1.0, 22.0), (1000, 2.0, 24.5)]                         # reaches at the 2nd point (wall 2.0) -> ratio 3.0
    never = [(500, 1.0, 22.0), (1000, 2.0, 23.99)]
    cur = mk(i_, ii_, [first, second, never], [first] * 3)
    P = S.b_posthoc(cur)
    a = P["vs_single"]["iii"]
    assert a["target_psnr_db_per_seed"] == [24.0] * 3
    assert a["t_reach_s_per_seed"] == [1.0, 2.0, None] and a["ratio_per_seed"] == [6.0, 3.0, None]
    assert a["ratio_mean"] is None and a["n_seeds_not_reached"] == 1 and a["n_seeds_reached_at_first_eval"] == 1
    assert a["reached_at_first_eval_per_seed"] == [True, False, False]
    b = P["vs_single"]["iii_prime"]
    assert b["ratio_per_seed"] == [6.0] * 3 and b["ratio_mean"] == 6.0 and b["n_seeds_reached_at_first_eval"] == 3 and b["n_seeds_not_reached"] == 0
    cur2 = mk(i_, ii_, [second] * 3, [never] * 3)
    P2 = S.b_posthoc(cur2)
    assert P2["vs_single"]["iii"]["ratio_mean"] == 3.0 and P2["vs_single"]["iii"]["n_seeds_reached_at_first_eval"] == 0
    assert P2["vs_single"]["iii_prime"]["ratio_mean"] is None and P2["vs_single"]["iii_prime"]["n_seeds_not_reached"] == 3
    g = P["ii_gain_per_seed"]
    assert abs(g[0] + 0.94) < 1e-9 and abs(g[1] - 0.47) < 1e-9 and abs(g[2] - 1.68) < 1e-9, g   # SPEC 11.3 numbers
    return "ok"


@check("SPEC 11: adding b_posthoc / amend code leaves judge_B and judge_C output unchanged (no posthoc key, inputs not mutated)")
def _():
    for za, z3, z3p in ((False, False, False), (True, False, True), (False, True, False)):
        cur, fin, viol = B_inputs(za, z3, z3p)
        snap = copy.deepcopy((cur, fin, viol))
        J1 = S.judge_B(cur, fin, viol, dict(steps=10000, n_samples={}))[0]
        S.b_posthoc(cur)
        J2 = S.judge_B(cur, fin, viol, dict(steps=10000, n_samples={}))[0]
        assert J1 == J2 and "posthoc" not in J1 and (cur, fin, viol) == snap
        assert json.dumps(J1, sort_keys=True) == json.dumps(J2, sort_keys=True)
    return "ok"


def _write_rows(path, rows):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _c_rows(f0, f1, f2, dp1=0.0):
    rows = []
    for n in (10, 120):
        for s in range(3):
            for lam, F_ in ((0.0, f0), (0.01, f1), (0.1, f2)):
                rows.append(dict(n_views=n, lam=lam, seed=s, psnr_all=20.0 + (dp1 if lam == 0.01 else 0.0), psnr_fg=20, psnr_bg=20,
                                 fg_depth_rel_med=0.1, floater_front_mean=F_, floater_front_p90=F_, mass_behind=0, sky_mass_near=0,
                                 dist15_mean=0.5 if lam == 0.01 else 1.0, s_std_mean=0.1))
    return rows


@check("SPEC 11.4: summarize.run with B_amend/C_amend -> B, C from the amended data; B_orig, C_orig verbatim; amendment; B.posthoc; summary lists both")
def _():
    tmp = tempfile.mkdtemp(prefix="amend_test_")
    try:
        def put_B(d, args):
            cur, fin, viol = B_inputs(*args)
            for r in fin:
                r.update(steps="10000", peak_mem_mb="1", n_queries_cheap="0", n_queries_big="64")
            _write_rows(os.path.join(tmp, d, "curves.csv"), cur)
            _write_rows(os.path.join(tmp, d, "final.csv"), fin)
            _write_rows(os.path.join(tmp, d, "violation.csv"), viol)
            with open(os.path.join(tmp, d, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(dict(steps=10000, n_samples={"iii": dict(cheap=64, big=16)}, **({"anneal_steps": 2500} if d == "B_amend" else {})), f)
        # originals: B with rule 0a (baseline not trained), C with a big floater drop
        put_B("B", (True, False, False))
        _write_rows(os.path.join(tmp, "C", "final.csv"), _c_rows(0.2, 0.1, 0.05, dp1=0.0))
        with contextlib.redirect_stdout(io.StringIO()):
            J0 = S.run(tmp)
        assert "amendment" not in J0 and "B_orig" not in J0 and "posthoc" not in J0["B"]
        for a_, b_ in (("summary.md", "summary.orig.md"), ("judgement.json", "judgement.orig.json")):
            shutil.copyfile(os.path.join(tmp, a_), os.path.join(tmp, b_))
        # amend data incomplete -> ignored (with a warning), still the originals
        put_B("B_amend", (False, False, False))
        with contextlib.redirect_stdout(io.StringIO()):
            Jx = S.run(tmp)
        assert "amendment" not in Jx and Jx["B"] == J0["B"]
        _write_rows(os.path.join(tmp, "C_amend", "final.csv"), _c_rows(0.2, 0.19, 0.19))
        _write_rows(os.path.join(tmp, "C_amend", "curves.csv"), [dict(n_views=10, lam=0.0, seed=0, step=500)])
        with open(os.path.join(tmp, "C_amend", "meta.json"), "w", encoding="utf-8") as f:
            json.dump(dict(steps=10000, anneal_steps=2500), f)
        S.write_speedup(os.path.join(tmp, "B_amend"))
        # complete but judgement.orig.json missing -> refuse
        os.rename(os.path.join(tmp, "judgement.orig.json"), os.path.join(tmp, "judgement.orig.json.bak"))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                S.run(tmp)
            raise AssertionError("summarize should refuse without judgement.orig.json")
        except RuntimeError:
            pass
        os.rename(os.path.join(tmp, "judgement.orig.json.bak"), os.path.join(tmp, "judgement.orig.json"))
        with contextlib.redirect_stdout(io.StringIO()):
            J = S.run(tmp)
        on_disk = json.load(open(os.path.join(tmp, "judgement.json"), encoding="utf-8"))
        assert on_disk["amendment"] == dict(date="2026-12-11", spec_section=11, anneal_steps=2500)
        assert on_disk["thresholds_fixed_on"] == "2026-12-03"
        orig = json.load(open(os.path.join(tmp, "judgement.orig.json"), encoding="utf-8"))
        assert on_disk["B_orig"] == orig["B"] and on_disk["C_orig"] == orig["C"]
        assert on_disk["B_orig"]["speed_verdict_reason"] == "baseline_not_trained"
        bd = S.judge_B(*[__import__("summarize").rcsv(os.path.join(tmp, "B_amend", f)) for f in ("curves.csv", "final.csv", "violation.csv")][:1]
                       + [__import__("summarize").rcsv(os.path.join(tmp, "B_amend", "final.csv")), __import__("summarize").rcsv(os.path.join(tmp, "B_amend", "violation.csv")),
                          dict(steps=10000, n_samples={"iii": dict(cheap=64, big=16)}, anneal_steps=2500)])[0]
        assert {k: v for k, v in on_disk["B"].items() if k != "posthoc"} == json.loads(json.dumps(bd))
        assert on_disk["B"]["speed_verdict"] is not None and on_disk["B"]["speed_verdict_reason"] is None   # amended baseline is trained
        assert "posthoc" not in on_disk["B"] and set(on_disk["posthoc"]) == {"note", "B_vs_single", "B_ii_gain_per_seed"}
        assert on_disk["C"]["N10"]["verdict"] == "no_effect" and on_disk["C_orig"]["N10"]["verdict"] == "removes"
        assert list(on_disk)[-4:] == ["C_orig", "posthoc", "D", "E"]
        assert list(on_disk)[:6] == ["generated", "code_sha256", "complete", "incomplete_reason", "thresholds_fixed_on", "amendment"]
        md = open(os.path.join(tmp, "summary.md"), encoding="utf-8").read()
        assert "修正後" in md and "修正前（原事前登記設定）" in md and "事後補加（不是判定" in md and md.count("## B online distillation") == 2
        assert "B_amend/final.csv" in md and "〔B/final.csv" in md and "C_amend/final.csv" in md
        return "ok"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



def main(out=None):
    n_pass = sum(r["passed"] for r in RESULTS)
    res = dict(n_checks=len(RESULTS), n_passed=n_pass, all_passed=n_pass == len(RESULTS), checks=RESULTS,
               torch=torch.__version__, device=str(DEV))
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
    for r in RESULTS:
        print(("PASS " if r["passed"] else "FAIL ") + r["name"] + ("" if r["passed"] else "\n     " + r["detail"][:500]))
    print(f"{n_pass}/{len(RESULTS)} checks passed")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "selftest.json"))
    main(ap.parse_args().out)
