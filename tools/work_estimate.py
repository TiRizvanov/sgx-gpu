"""Measure how much of step 3 is negligible, to guide the optimizations in
docs/optimization_ideas.md. Numbers are estimates from a random sample of
grid points; the real test of any shortcut is max |K - K_ref| in sgx_gpu.

Usage:
    python tools/work_estimate.py water16_631gs [--data data] [--samples 4000]

Reports:
  grid order   size of blocks of 128 consecutive grid points, in file order
               and shuffled
  prim pairs   primitive pairs whose bound |c_p c_q| (2 pi / p) exp(-mu R^2)
               is below 1e-14 (exact bound for s functions, estimate otherwise)
  far field    among the primitive pairs that remain, (grid point, pair)
               evaluations with T = p |P - C|^2 >= 45, where
               F_n(T) = (2n-1)!! / 2^(n+1) sqrt(pi / T^(2n+1)) to 2e-15 for
               n <= 4 (no exp, erf or series needed)
  screening    (grid point, shell pair) tasks whose largest contribution to
               G is below a threshold, and shell pairs below it at every
               sampled point
"""

import argparse
import os

import numpy as np

from export_system import export_shells
from systems import build_molecule

BLOCK = 128
FAR_FIELD_T = 45.0
THRESHOLDS = (1e-8, 1e-10, 1e-12)


def primitive_pairs(shells):
    """Exponent sum p, center P and bound for every primitive pair of every shell pair i >= j."""
    p_all, center_all, bound_all = [], [], []
    for i, si in enumerate(shells):
        for sj in shells[:i + 1]:
            a, b = np.meshgrid(si["exps"], sj["exps"], indexing="ij")
            ca, cb = np.meshgrid(si["coeffs"], sj["coeffs"], indexing="ij")
            p = a + b
            r2 = np.sum((si["center"] - sj["center"]) ** 2)
            center = (a[..., None] * si["center"] + b[..., None] * sj["center"]) / p[..., None]
            p_all.append(p.ravel())
            center_all.append(center.reshape(-1, 3))
            bound_all.append((np.abs(ca * cb) * 2 * np.pi / p * np.exp(-a * b / p * r2)).ravel())
    return np.concatenate(p_all), np.concatenate(center_all), np.concatenate(bound_all)


def block_diameters(points):
    nblocks = len(points) // BLOCK
    blocks = points[:nblocks * BLOCK].reshape(nblocks, BLOCK, 3)
    return np.linalg.norm(blocks.max(axis=1) - blocks.min(axis=1), axis=1)


def largest_contributions(mol, offsets, coords, f):
    """c[g, i, j] = largest |sum_{b in shell j} A_ab(r_g) F[g, b]| over functions a of shell i."""
    out = []
    for g0 in range(0, len(coords), 100):
        a = mol.intor("int1e_grids", grids=coords[g0:g0 + 100])
        per_shell_j = np.add.reduceat(a * f[g0:g0 + 100, None, :], offsets, axis=2)
        out.append(np.maximum.reduceat(np.abs(per_shell_j), offsets, axis=1))
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="system name, e.g. water16_631gs")
    parser.add_argument("--data", default="data", help="data directory (default: data)")
    parser.add_argument("--samples", type=int, default=4000, help="sampled grid points (default: 4000)")
    args = parser.parse_args()

    mol = build_molecule(args.name)
    shells = export_shells(mol)
    offsets = np.array([sh["ao_offset"] for sh in shells])
    assert offsets[0] == 0 and np.all(np.diff(offsets) > 0), "shells must be in basis-function order"
    path = os.path.join(args.data, args.name)
    grid = np.fromfile(os.path.join(path, "grid.bin"), dtype="<f8").reshape(-1, 4)
    dm = np.fromfile(os.path.join(path, "density.bin"), dtype="<f8").reshape(mol.nao, mol.nao)

    rng = np.random.default_rng(0)
    in_order = np.median(block_diameters(grid[:, :3]))
    shuffled = np.median(block_diameters(grid[rng.permutation(len(grid)), :3]))
    print(f"{args.name}: {len(grid)} grid points, {len(shells)} shells, {args.samples} sampled points")
    print(f"  grid order   median size of a {BLOCK}-point block: {in_order:.2f} bohr in file order, "
          f"{shuffled:.2f} bohr shuffled")

    p, centers, bound = primitive_pairs(shells)
    keep = bound >= 1e-14
    print(f"  prim pairs   {1 - np.mean(keep):.1%} of {len(p)} have bound < 1e-14")
    p, centers = p[keep], centers[keep]

    sample = np.sort(rng.choice(len(grid), args.samples, replace=False))
    coords, weights = grid[sample, :3], grid[sample, 3]
    far = 0
    for c in coords:
        far += np.count_nonzero(p * np.sum((centers - c) ** 2, axis=1) >= FAR_FIELD_T)
    print(f"  far field    {far / (len(p) * len(coords)):.1%} of evaluations have T >= {FAR_FIELD_T:g}")

    f = (mol.eval_gto("GTOval_cart", coords) * weights[:, None]) @ dm
    c = largest_contributions(mol, offsets, coords, f)
    # Pair (i, j) adds to the rows of both shells; A is symmetric, so c[g, j, i] covers shell j.
    i, j = np.tril_indices(len(shells))
    contribution = np.maximum(c[:, i, j], c[:, j, i])
    for tau in THRESHOLDS:
        tasks = np.mean(contribution < tau)
        pairs = np.mean(np.all(contribution < tau, axis=0))
        print(f"  screening    tau {tau:.0e}: {tasks:.1%} of tasks below tau, {pairs:.1%} of shell pairs "
              f"below tau at every sampled point")


if __name__ == "__main__":
    main()
