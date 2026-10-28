"""Export test systems from PySCF into data/<name>/ for the C++ code.

Usage:
    python tools/export_system.py water1_sto3g water16_631gs [--out data] [--grid-level 2]

For each system this runs a converged RHF calculation, builds the sgX grid the
same way pyscf.sgx does, and writes:

    system.txt   sizes and energies (key value lines)
    basis.txt    shells and primitives, normalization folded into the coefficients
    grid.bin     ngrid x 4 doubles: x, y, z, weight (bohr)
    density.bin  nao x nao density matrix P
    k_ref.bin    nao x nao sgX exchange matrix on this grid (the correctness target)
    k_exact.bin  nao x nao exact exchange matrix (for the accuracy report only)

All .bin files are raw little-endian float64 in row-major (C) order.
"""

import argparse
import os
import time

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.sgx import sgx, sgx_jk

from systems import build_molecule, parse_name

# libcint multiplies s and p functions by these angular factors (CINTcommon_fac_sp).
# Folding them into the coefficients leaves one formula for every shell.
SP_FACTOR = {0: 0.282094791773878143, 1: 0.488602511902919921}
GRID_BLOCK = 1000


def export_shells(mol):
    """Split PySCF shells into shells with one contraction each.

    With the returned coefficients a basis function is
        phi(r) = x^lx y^ly z^lz * sum_p c_p exp(-a_p |r - center|^2).
    """
    ao_loc = mol.ao_loc_nr()
    shells = []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l > 2:
            raise SystemExit(f"shell {ib} has l = {l}; the C++ code supports s, p and d shells only")
        nprim, nctr = mol.bas_nprim(ib), mol.bas_nctr(ib)
        ptr = mol._bas[ib, gto.PTR_COEFF]
        coeffs = mol._env[ptr:ptr + nprim * nctr].reshape(nctr, nprim) * SP_FACTOR.get(l, 1.0)
        ncart = (l + 1) * (l + 2) // 2
        for ic in range(nctr):
            shells.append({
                "l": l,
                "center": mol.bas_coord(ib),
                "ao_offset": ao_loc[ib] + ic * ncart,
                "exps": mol.bas_exp(ib),
                "coeffs": coeffs[ic],
            })
    return shells


def sgx_k_reference(mol, coords, weights, dm):
    """The four steps of docs/problem.md, with PySCF computing the integrals."""
    k = np.zeros_like(dm)
    for g0 in range(0, len(weights), GRID_BLOCK):
        g1 = min(g0 + GRID_BLOCK, len(weights))
        x = mol.eval_gto("GTOval_cart", coords[g0:g1])          # step 1: X[g, mu]
        f = (x * weights[g0:g1, None]) @ dm                       # step 2: F[g, sigma]
        a = mol.intor("int1e_grids", grids=coords[g0:g1])         # A[g, nu, sigma]
        g = np.einsum("gvs,gs->gv", a, f)                         # step 3: G[g, nu]
        k += x.T @ g                                              # step 4
    return 0.5 * (k + k.T)


def write_basis(path, shells):
    with open(path, "w") as out:
        out.write("# One block per shell:\n")
        out.write("#   shell <l> <nprim> <ao_offset> <x> <y> <z>\n")
        out.write("#   <exponent> <coefficient>   (nprim lines)\n")
        out.write("# phi(r) = x^lx y^ly z^lz * sum_p c_p exp(-a_p |r - center|^2), bohr\n")
        for sh in shells:
            x, y, z = sh["center"]
            out.write(f"shell {sh['l']} {len(sh['exps'])} {sh['ao_offset']} {x:.17g} {y:.17g} {z:.17g}\n")
            for e, c in zip(sh["exps"], sh["coeffs"]):
                out.write(f"  {e:.17g} {c:.17g}\n")


def write_bin(path, array):
    np.ascontiguousarray(array, dtype="<f8").tofile(path)


def export(name, out_dir, grid_level):
    t_start = time.perf_counter()
    mol = build_molecule(name)
    _, basis_name = parse_name(name)
    shells = export_shells(mol)

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    e_rhf = mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{name}: RHF did not converge")
    dm = mf.make_rdm1()
    k_exact = mf.get_k(mol, dm)

    # The grid pyscf.sgx would use. PySCF pads it with zero-weight points; drop them.
    pyscf_sgx = sgx.SGX(mol)
    pyscf_sgx.build(level=grid_level)
    keep = pyscf_sgx.grids.weights > 0
    coords = pyscf_sgx.grids.coords[keep]
    weights = pyscf_sgx.grids.weights[keep]
    t_setup = time.perf_counter()

    k_ref = sgx_k_reference(mol, coords, weights, dm)
    t_kref = time.perf_counter()

    # Cross-check against PySCF's own sgX code with overlap fitting off. It
    # screens small integrals, so the match is close but not exact (about
    # 1e-13 for the systems in data/).
    # (PySCF's screening-free debug path does not support Cartesian basis sets.)
    pyscf_sgx.fit_ovlp = False
    k_pyscf = sgx_jk.get_jk_favorj(pyscf_sgx, dm, hermi=1, with_j=False, with_k=True)[1]
    pyscf_check = np.abs(k_ref - k_pyscf).max()

    path = os.path.join(out_dir, name)
    os.makedirs(path, exist_ok=True)
    grid = np.column_stack([coords, weights])
    with open(os.path.join(path, "system.txt"), "w") as out:
        out.write("# Written by tools/export_system.py. Units: bohr and hartree.\n")
        out.write("# exchange_energy_* = -1/4 Tr(P K); pyscf_sgx_check = max |K_ref - K from pyscf.sgx|\n")
        out.write(f"name {name}\n")
        out.write(f"basis {basis_name}\n")
        out.write(f"natoms {mol.natm}\n")
        out.write(f"nao {mol.nao}\n")
        out.write(f"nshells {len(shells)}\n")
        out.write(f"nprims {sum(len(sh['exps']) for sh in shells)}\n")
        out.write(f"ngrid {len(weights)}\n")
        out.write(f"grid_level {grid_level}\n")
        out.write(f"e_rhf {e_rhf:.12f}\n")
        out.write(f"exchange_energy_exact {-0.25 * np.sum(dm * k_exact):.12f}\n")
        out.write(f"exchange_energy_sgx {-0.25 * np.sum(dm * k_ref):.12f}\n")
        out.write(f"pyscf_sgx_check {pyscf_check:.3e}\n")
        out.write(f"pyscf_version {pyscf.__version__}\n")
    write_basis(os.path.join(path, "basis.txt"), shells)
    write_bin(os.path.join(path, "grid.bin"), grid)
    write_bin(os.path.join(path, "density.bin"), dm)
    write_bin(os.path.join(path, "k_ref.bin"), k_ref)
    write_bin(os.path.join(path, "k_exact.bin"), k_exact)

    print(f"{name}: nao {mol.nao}, shells {len(shells)}, grid {len(weights)}, "
          f"pyscf check {pyscf_check:.1e}; "
          f"RHF + grid {t_setup - t_start:.1f} s, K_ref {t_kref - t_setup:.1f} s -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", help="systems such as water16_631gs (see tools/systems.py)")
    parser.add_argument("--out", default="data", help="output directory (default: data)")
    parser.add_argument("--grid-level", type=int, default=2, help="pyscf.sgx grid level (default: 2, PySCF's default)")
    args = parser.parse_args()
    for name in args.names:
        export(name, args.out, args.grid_level)


if __name__ == "__main__":
    main()
