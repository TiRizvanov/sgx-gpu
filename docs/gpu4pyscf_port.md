# sgX in GPU4PySCF: port report

The K build of this repository (src/, python/sgx_gpu.py at main 21b7ddd) ported
into GPU4PySCF as `gpu4pyscf.sgx`, on branch `sgx-k` of a GPU4PySCF clone based on
pyscf/gpu4pyscf master 9cb99738. Three commits, not pushed:

| Commit | Content |
|---|---|
| e5a2b998 | `gpu4pyscf/lib/sgx/`: libsgx, the kernels, and its line in `lib/CMakeLists.txt` |
| b255f9c4 | `gpu4pyscf/sgx/`: `sgx_fit`, `SGX`, the SCF mixin, and `tests/test_sgx.py` |
| 98e3099f | `examples/47-sgx.py` |

## What changed on the way

| Here (CS599) | In GPU4PySCF | Why |
|---|---|---|
| `libsgx_gpu.so` owns a context with every device array (sgx_lib.cu) | Stateless C entry points take CuPy device pointers and CuPy's current stream; Python owns the arrays | How the other GPU4PySCF libraries work |
| Steps 2 and 4 with cuBLAS, `symmetrize_kernel` | CuPy matrix products and `(K + K^T) / 2` | No BLAS link, so HIP and SYCL builds need nothing new |
| Compaction with `cub::DeviceSelect::If` (v2g) | `select_tasks_kernel`: an atomic counter per CUDA block, then one per class | GPU4PySCF uses no CUB, and its SYCL shim has none; the task set is the same, only their order varies |
| d_tasks for all pairs, sized once | A task buffer for the largest class, allocated from CuPy's pool per K build | Less GPU memory between builds |
| `d_Fmax` written as integer bits and read as double | A uint64 buffer, read through `memcpy` | No type punning through a pointer cast |
| `__ldg`, `__double_as_longlong`, `__launch_bounds__`, CUDA launch syntax | Plain loads, `memcpy`, `gpu_compat.h` macros and `LAUNCH_KERNEL` | The SYCL shim has none of the CUDA-only intrinsics |
| `_SGXGPUSCF`, `with_sgx`, `sgx_gpu_fit` | `_SGXHF`, `with_sgx`, `sgx_fit` | pyscf.sgx names, except that the SGX object cannot be `with_df`: J stays with the class, so a density-fitted J keeps its `with_df` |
| J from the class through `_class_j` | J from `super().get_jk(with_k=False)` | GPU4PySCF's density-fitting `get_j` calls `get_jk`; the mixin's `get_jk` would otherwise recurse |
| `_exchange_scale` | `gpu4pyscf.scf.jk._check_rsh_factors` | Existing code; omega = 0 makes lr_factor = sr_factor the K scale |
| Grid from `pyscf.sgx.SGX(mol).build(level)` | The same | Each PySCF version keeps its own grid (2.8 has no `use_opt_grids`) |
| Course comments (v1 to v2g, idea N, docs/problem.md) | None | Course history does not go upstream |

Unchanged: the integral code (Boys function, McMurchie-Davidson Hermite tables,
the ss and ps closed forms), the two thresholds (1e-14), the screening bound, 128
grid points per block, one kernel instance per pair class, and incremental K with
a full rebuild every `rebuild_nsteps` = 5 SCF steps. ptxas on sm_70: no stack
frame or spill in any kernel; dd 255, dp 162, ds 82, pp 96, ps 69, ss 47 registers
(log.txt, v2e: dd 254, dp 166, ds 82, pp 96, ps 72, ss 48).

## Validation (course V100 nodes, CUDA 12.9, PySCF 2.15.1, CuPy 14.2)

- K against k_ref.bin (pyscf.sgx on the same grid) for the four course systems,
  density.bin: max error 1.6e-14 (water1_sto3g), 1.5e-14 (water1_631gs), 1.5e-13
  (water4_631gs), 9.6e-13 (water16_631gs), all within the 1e-9 gate and the same
  as libsgx_gpu.so; port and libsgx_gpu.so differ by at most 5.3e-15.
- K against pyscf.sgx (fit_ovlp=False) from the initial guess: 2.3e-14 and 3.4e-14
  (one water, Cartesian and spherical 6-31G*), 4.9e-13 and 4.8e-13 (four waters).
- SCF energies against pyscf.sgx (pjs=False, fit_ovlp=False, direct J,
  conv_tol 1e-10), one water, 6-31G*: RHF 2.8e-12 Ha, UHF cation 1.3e-12 Ha,
  B3LYP 1.2e-12 Ha, the same number of cycles.
- One K build (best of 5, density.bin, CuPy input): water16_631gs 1267.0 ms
  against 1294.5 ms for libsgx_gpu.so (0.98x), water4_631gs 20.80 against
  19.74 ms (1.05x), water1_sto3g 0.79 against 0.70 ms and water1_631gs 1.15
  against 0.91 ms (probably the host sync per pair class that sizes each launch;
  not profiled).
- `gpu4pyscf/sgx/tests/test_sgx.py`: 7 tests pass (K Cartesian and spherical,
  stacked density matrices, RHF, UHF, B3LYP against pyscf.sgx, density-fitted J,
  the NotImplementedError cases). They skip on PySCF without `fit_ovlp` (before
  2.14), which always fits the overlap.
- compute-sanitizer: memcheck, racecheck and synccheck on the four sgx kernels,
  initcheck on every kernel of the run: 0 errors (water, 6-31G*, Cartesian K and
  a spherical RHF).
- ruff 0.15.0, both steps of `.github/workflows/lint.yml`: clean.
- CI selection (`pytest gpu4pyscf/scf gpu4pyscf/df -m 'not slow and not benchmark
  and not special' -k 'not _high_cost'`) on master and on sgx-k with the same
  libraries: 441 passed, 40 failed, 22 skipped on both, and no test has a
  different outcome. The 40 fail on master too, from the environment: 29 need
  pyscf-dispersion (not installed), 8 the solvent library (no Fortran compiler,
  built with BUILD_SOLVENT=OFF), 2 an unknown basis name (d-aug), and
  test_fermi_smearing.py::test_gradient an assertion.

## Not done (follow-ups)

- f and higher shells (NotImplementedError): the class kernels stop at dd.
- Range-separated exchange (omega != 0), the coarse-to-fine grid switch of
  pyscf.sgx (grids_level_i != grids_level_f), overlap fitting and P-junction
  screening.
- Gradients and Hessians (NotImplementedError; GPU4PySCF's own would use exact K).
- HIP and SYCL builds were not compiled or run: no such GPU or toolchain here.
- The grid is built on the CPU by pyscf.sgx.

## Before the PR (the owner's decisions)

- Consent of the other four authors of the CS599 repository to contribute code
  derived from it.
- License: this repository has no LICENSE file; GPU4PySCF is Apache-2.0, and the
  new files carry its header ("Copyright 2026 The PySCF Developers").
- The commits use the local git identity; check its e-mail before pushing.
