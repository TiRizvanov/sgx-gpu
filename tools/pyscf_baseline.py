"""Time PySCF's CPU exchange-matrix builds for one exported system.

Usage:
    OMP_NUM_THREADS=<cores> python tools/pyscf_baseline.py water16_631gs [--repeat 3]

Uses the density matrix in data/<name>/density.bin and times three K builds:
    exact       analytic 4-index integrals (what GPU4PySCF also offers)
    sgx_plain   pyscf.sgx with overlap fitting off: the algorithm in src/,
                with PySCF's integral screening
    sgx_default pyscf.sgx with default settings (overlap fitting, density
                screening): what a PySCF user gets
"""

import argparse
import os
import time

import numpy as np
import pyscf
from pyscf import lib, scf
from pyscf.sgx import sgx

from systems import build_molecule


def best_time(build_k, repeat):
    times, k = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        k = build_k()
        times.append(time.perf_counter() - start)
    return min(times), k


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="system name, e.g. water16_631gs")
    parser.add_argument("--data", default="data", help="data directory (default: data)")
    parser.add_argument("--repeat", type=int, default=3, help="timed repetitions, best is reported (default: 3)")
    parser.add_argument("--grid-level", type=int, default=2)
    args = parser.parse_args()

    mol = build_molecule(args.name)
    dm = np.fromfile(os.path.join(args.data, args.name, "density.bin"), dtype="<f8").reshape(mol.nao, mol.nao)
    k_ref = np.fromfile(os.path.join(args.data, args.name, "k_ref.bin"), dtype="<f8").reshape(mol.nao, mol.nao)

    mf = scf.RHF(mol)
    plain = sgx.SGX(mol)
    plain.fit_ovlp = False
    plain.optk = False
    plain.build(level=args.grid_level)
    default = sgx.SGX(mol)
    default.build(level=args.grid_level)

    builds = {
        "exact": lambda: mf.get_k(mol, dm),
        "sgx_plain": lambda: plain.get_jk(dm, with_j=False)[1],
        "sgx_default": lambda: default.get_jk(dm, with_j=False)[1],
    }
    print(f"{args.name}: nao {mol.nao}, PySCF {pyscf.__version__}, {lib.num_threads()} threads, best of {args.repeat}")
    for label, build_k in builds.items():
        seconds, k = best_time(build_k, args.repeat)
        print(f"  {label:12s} {seconds * 1000:12.1f} ms   max |K - K_ref| {np.abs(k - k_ref).max():.1e}")


if __name__ == "__main__":
    main()
