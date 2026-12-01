"""Unit tests for the integer hash (Eq. 4) and the level resolutions.

1. spatial_hash (int64 torch, masked to 32 bits) == pure-Python uint32 emulation for 1000
   random lattice points, for several T, on CPU and GPU.
2. Also checks against an explicit numpy uint32 implementation (wrap-around multiply).
3. The dense (1:1) / hashed split and N_l values for N_min=16, N_max=512, L=16.
Run:  python test_hash.py
"""
import random

import numpy as np
import torch

from ngp import PI2, level_resolutions, spatial_hash, spatial_hash_py, GridEncoding


def test_hash_matches_python():
    rng = random.Random(0)
    pts = [(rng.randrange(0, 2 ** 20), rng.randrange(0, 2 ** 20)) for _ in range(1000)]
    ix = torch.tensor([p[0] for p in pts], dtype=torch.int64)
    iy = torch.tensor([p[1] for p in pts], dtype=torch.int64)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    n_checked = 0
    for T in [2 ** 8, 2 ** 10, 2 ** 12, 2 ** 14, 2 ** 18, 2 ** 20, 2 ** 24]:
        ref = [spatial_hash_py(x, y, T) for x, y in pts]
        # numpy uint32 wrap-around arithmetic as a third, independent implementation
        with np.errstate(over="ignore"):
            npv = (np.array([p[0] for p in pts], np.uint32) * np.uint32(1)) ^ (
                np.array([p[1] for p in pts], np.uint32) * np.uint32(PI2))
        npv = (npv % np.uint32(T)).astype(np.int64).tolist()
        assert npv == ref, f"numpy uint32 mismatch at T={T}"
        for dev in devices:
            got = spatial_hash(ix.to(dev), iy.to(dev), T).cpu().tolist()
            bad = [(i, g, r) for i, (g, r) in enumerate(zip(got, ref)) if g != r]
            assert not bad, f"T={T} {dev}: {len(bad)} mismatches, first {bad[:3]}"
            n_checked += len(ref)
    print(f"PASS hash: {n_checked} (point, T, device) comparisons, 1000 random lattice points, "
          f"torch int64 == python uint32 == numpy uint32")


def test_resolutions():
    b, raw, naive, used = level_resolutions(16, 512, 16)
    assert used[0] == 16 and used[-1] == 512, used
    assert all(u2 > u1 for u1, u2 in zip(used, used[1:]))
    print(f"PASS resolutions: b={b:.6f}; naive floor last level = {naive[-1]}, used = {used[-1]}")
    print("     N_l =", used)
    dense_counts = {}
    for lt in [8, 10, 12, 14, 16, 18, 20]:
        enc = GridEncoding(used, 2, log2T=lt)
        dense_counts[lt] = (enc.num_dense_levels, enc.n_rows * 2)
    print("     (log2T: dense levels, enc params) =", dense_counts)
    assert dense_counts[14] == (9, 285310), dense_counts[14]  # matches facts.md self-computed value
    assert dense_counts[10][0] == 3 and dense_counts[12][0] == 6 and dense_counts[16][0] == 12
    assert dense_counts[18][0] == 15


def test_dense_index_is_bijective():
    _, _, _, Ns = level_resolutions(16, 512, 16)
    enc = GridEncoding(Ns, 2, log2T=14)
    for l, N in enumerate(Ns):
        if not enc.dense[l]:
            continue
        g = torch.arange(N + 1)
        cx, cy = torch.meshgrid(g, g, indexing="ij")
        idx = cx + cy * (N + 1)
        assert idx.unique().numel() == (N + 1) ** 2 and idx.max().item() < enc.sizes[l]
    print("PASS dense levels: 1:1 index is a bijection onto the level's table")


if __name__ == "__main__":
    test_hash_matches_python()
    test_resolutions()
    test_dense_index_is_bijective()
    print("ALL TESTS PASSED")
