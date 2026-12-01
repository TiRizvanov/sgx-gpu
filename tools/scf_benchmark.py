"""Time a full SCF with K from libsgx_gpu (python/sgx_gpu.py), for log.txt.

Usage (on a GPU node, after make libsgx_gpu.so):
    OMP_NUM_THREADS=<cores> python tools/scf_benchmark.py water16_631gs [--xc B3LYP] [--gpu4pyscf]
        [--rebuild-nsteps N] [--screening] [--reference | --cpu-only]

Runs one SCF of the system (RHF, or RKS with --xc) with sgx_gpu_fit and prints the
time of every K build and the largest element of the density matrix it got (the
change dm - dm_last between full rebuilds, idea 6). J and XC come from PySCF on the
CPU, or with --gpu4pyscf from GPU4PySCF on the GPU. With --reference it also runs
the same SCF with pyscf.sgx on the CPU (no overlap fitting, no P-junction screening,
exact J: the algorithm of src/ with PySCF's integral screening) and compares the
energies; --cpu-only runs that pyscf.sgx SCF alone, in a process of its own. The
last line is a RESULT_SCF line for log.txt, with the peak resident memory of the
process on the host (VmHWM, Linux) in GiB. GPU memory is not measured here: the
batch scripts sample it with nvidia-smi.

pyscf.sgx 2.15 stops on an assert (sgx_jk.get_jk_favorj, i0 % BLKSIZE) when its grid
needs more than one block of max_memory, that is when ngrid x nao x 32 bytes exceed it
(water56 does at the default 4000 MB). For --reference there, raise it, e.g.
PYSCF_MAX_MEMORY=200000 (MB).
"""

import argparse
import os
import sys
import time

import pyscf
from pyscf import dft, lib, scf
from pyscf.sgx import sgx

from systems import build_molecule

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "python"))
import sgx_gpu

ENERGY_TOL = 1e-8  # Ha, against pyscf.sgx (proposal, section 5)


def make_scf(mol, xc, gpu4pyscf=False):
    if gpu4pyscf:
        import gpu4pyscf.dft
        import gpu4pyscf.scf
        return gpu4pyscf.scf.RHF(mol) if xc == "HF" else gpu4pyscf.dft.RKS(mol, xc=xc)
    return scf.RHF(mol) if xc == "HF" else dft.RKS(mol, xc=xc)


def run_scf(mf, conv_tol):
    mf.conv_tol = conv_tol
    start = time.perf_counter()
    energy = mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{mf.__class__.__name__} did not converge")
    return energy, time.perf_counter() - start


def make_reference(mol, xc, grid_level):
    """pyscf.sgx with the settings of src/: no overlap fitting, no P-junction screening, exact J."""
    ref = sgx.sgx_fit(make_scf(mol, xc), pjs=False)
    ref.with_df.fit_ovlp = False
    ref.with_df.direct_j = True
    ref.with_df.grids_level_i = ref.with_df.grids_level_f = grid_level
    return ref


def peak_memory_gib():
    """Peak resident memory of this process so far (VmHWM, Linux), or nan elsewhere."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024**2  # kB
    except OSError:
        pass
    return float("nan")


def reset_peak_memory():
    """Restart VmHWM from the current resident memory (Linux 4.0 on); False if it cannot."""
    try:
        with open("/proc/self/clear_refs", "w") as clear_refs:
            clear_refs.write("5")
        return True
    except OSError:
        return False


def run_cpu_only(args, mol):
    ref = make_reference(mol, args.xc, args.grid_level)
    if args.rebuild_nsteps is not None:
        ref.rebuild_nsteps = args.rebuild_nsteps
    print(f"{args.name}: nao {mol.nao}, charge {mol.charge}, {args.xc} in pyscf.sgx, rebuild_nsteps "
          f"{ref.rebuild_nsteps}, max_memory {ref.max_memory:.0f} MB, PySCF {pyscf.__version__}, "
          f"{lib.num_threads()} CPU threads")
    e_ref, ref_s = run_scf(ref, args.conv_tol)
    peak = peak_memory_gib()
    print(f"pyscf.sgx on the CPU: SCF {ref_s:.2f} s, {ref.cycles} cycles, E = {e_ref:.10f} Ha, "
          f"peak host memory {peak:.2f} GiB")
    print(f"RESULT_SCF {args.name} {args.xc} pyscf.sgx rebuild={ref.rebuild_nsteps} conv_tol={args.conv_tol:g} "
          f"e_tot={e_ref:.10f} cycles={ref.cycles} scf_s={ref_s:.2f} host_peak_gib={peak:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="system name, e.g. water16_631gs (tools/systems.py)")
    parser.add_argument("--xc", default="HF", help="HF for RHF, or a global hybrid such as B3LYP (default: HF)")
    parser.add_argument("--grid-level", type=int, default=2, help="pyscf.sgx grid level (default: 2)")
    # parser.add_argument("--conv-tol", type=float, default=1e-10, ...)  # py1, py2: tighter than both frameworks
    parser.add_argument("--conv-tol", type=float, default=1e-9,
                        help="SCF energy convergence (default: 1e-9, PySCF's and GPU4PySCF's)")
    parser.add_argument("--gpu4pyscf", action="store_true", help="a GPU4PySCF SCF object instead of a PySCF one")
    parser.add_argument("--rebuild-nsteps", type=int,
                        help="SCF steps between K builds from the full density, 1 for every step "
                             "(default: sgx_gpu_fit's)")
    parser.add_argument("--screening", action="store_true",
                        help="after the timed SCF, the share of step 3 tasks each K build skipped")
    # parser.add_argument("--reference", action="store_true", help="also run the SCF with pyscf.sgx on the CPU")  # py2
    cpu = parser.add_mutually_exclusive_group()
    cpu.add_argument("--reference", action="store_true", help="also run the SCF with pyscf.sgx on the CPU")
    cpu.add_argument("--cpu-only", action="store_true",
                     help="only the pyscf.sgx SCF on the CPU (no GPU, no libsgx_gpu)")
    args = parser.parse_args()

    mol = build_molecule(args.name)
    if args.cpu_only:
        run_cpu_only(args, mol)
        return
    framework = "gpu4pyscf" if args.gpu4pyscf else "pyscf"
    mf = sgx_gpu.sgx_gpu_fit(make_scf(mol, args.xc, args.gpu4pyscf), grids_level=args.grid_level)
    if args.rebuild_nsteps is not None:
        mf.rebuild_nsteps = args.rebuild_nsteps
    mf.with_sgx.keep_densities = args.screening
    # print(f"{args.name}: nao {mol.nao}, {args.xc} in {framework}, rebuild_nsteps {mf.rebuild_nsteps}, "
    #       f"PySCF {pyscf.__version__}, {lib.num_threads()} CPU threads")  # py2
    print(f"{args.name}: nao {mol.nao}, charge {mol.charge}, {args.xc} in {framework}, rebuild_nsteps "
          f"{mf.rebuild_nsteps}, PySCF {pyscf.__version__}, {lib.num_threads()} CPU threads")
    start = time.perf_counter()
    mf.with_sgx.build()
    setup_ms = (time.perf_counter() - start) * 1000
    energy, scf_s = run_scf(mf, args.conv_tol)
    host_peak = peak_memory_gib()  # before --screening and --reference add to it

    builds = mf.with_sgx.k_builds
    print(f"sgx_gpu_fit: setup (grid, pair data, upload, X) {setup_ms:.1f} ms, SCF {scf_s:.2f} s, "
          f"{mf.cycles} cycles, {len(builds)} K builds, E = {energy:.10f} Ha")
    # The skipped shares come from building each K again after the timed SCF.
    skipped = [mf.with_sgx.skipped_fraction(build.density) for build in builds] if args.screening else None
    # print("  build   total_ms   step3_ms")  # py1
    # for i, times in enumerate(builds):
    #     print(f"  {i:5d} {times.total:10.1f} {times.contract_potential:10.1f}")
    # k_ms = sum(times.total for times in builds)
    # step3_ms = sum(times.contract_potential for times in builds)
    print("  build   total_ms   step3_ms    max|P|" + ("   skipped" if skipped else ""))
    for i, build in enumerate(builds):
        line = f"  {i:5d} {build.times.total:10.1f} {build.times.contract_potential:10.1f} {build.density_max:9.1e}"
        print(line + (f" {skipped[i]:9.4f}" if skipped else ""))
    k_ms = sum(build.times.total for build in builds)
    step3_ms = sum(build.times.contract_potential for build in builds)
    print(f"  sum   {k_ms:10.1f} {step3_ms:10.1f}")

    # py1:
    # result = (f"RESULT_SCF {args.name} {args.xc} {framework} e_tot={energy:.10f} cycles={mf.cycles} "
    #           f"k_builds={len(builds)} k_ms={k_ms:.1f} step3_ms={step3_ms:.1f} scf_s={scf_s:.2f}")
    # py2 (without conv_tol, which the py1 and py2 lines of log.txt ran at 1e-10 unless they say otherwise):
    # result = (f"RESULT_SCF {args.name} {args.xc} {framework} rebuild={mf.rebuild_nsteps} e_tot={energy:.10f} "
    #           f"cycles={mf.cycles} k_builds={len(builds)} k_ms={k_ms:.1f} step3_ms={step3_ms:.1f} "
    #           f"setup_ms={setup_ms:.1f} scf_s={scf_s:.2f}" + (" screening" if args.screening else ""))
    # --screening copies every density matrix inside the timed SCF, so its line says so.
    # py2 (before host_peak_gib):
    # result = (f"RESULT_SCF {args.name} {args.xc} {framework} rebuild={mf.rebuild_nsteps} conv_tol={args.conv_tol:g} "
    #           f"e_tot={energy:.10f} cycles={mf.cycles} k_builds={len(builds)} k_ms={k_ms:.1f} "
    #           f"step3_ms={step3_ms:.1f} setup_ms={setup_ms:.1f} scf_s={scf_s:.2f}"
    #           + (" screening" if args.screening else ""))
    result = (f"RESULT_SCF {args.name} {args.xc} {framework} rebuild={mf.rebuild_nsteps} conv_tol={args.conv_tol:g} "
              f"e_tot={energy:.10f} cycles={mf.cycles} k_builds={len(builds)} k_ms={k_ms:.1f} "
              f"step3_ms={step3_ms:.1f} setup_ms={setup_ms:.1f} scf_s={scf_s:.2f} host_peak_gib={host_peak:.2f}"
              + (" screening" if args.screening else ""))
    passed = True
    if args.reference:
        # py2:
        # ref = sgx.sgx_fit(make_scf(mol, args.xc), pjs=False)
        # ref.with_df.fit_ovlp = False
        # ref.with_df.direct_j = True
        # ref.with_df.grids_level_i = ref.with_df.grids_level_f = args.grid_level
        ref = make_reference(mol, args.xc, args.grid_level)
        ref.rebuild_nsteps = mf.rebuild_nsteps  # the same SCF steps from full density matrices
        # Without the reset the reference's peak would include the GPU run's.
        reset = reset_peak_memory()
        e_ref, ref_s = run_scf(ref, args.conv_tol)
        ref_peak = peak_memory_gib()
        diff = energy - e_ref
        passed = abs(diff) <= ENERGY_TOL
        print(f"pyscf.sgx on the CPU: SCF {ref_s:.2f} s, {ref.cycles} cycles, E = {e_ref:.10f} Ha, "
              f"difference {diff:.1e} Ha")
        # result += f" ref_scf_s={ref_s:.2f} de={diff:.1e} {'PASS' if passed else 'FAIL'}"  # py2
        result += (f" ref_scf_s={ref_s:.2f} ref_host_peak_gib={ref_peak:.2f}{'' if reset else '(with the GPU run)'}"
                   f" de={diff:.1e} {'PASS' if passed else 'FAIL'}")
    print(result)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
