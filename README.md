# sgX exchange on the GPU (CS599 project)

A CUDA implementation of seminumerical exchange (sgX), the method
`pyscf.sgx` runs on the CPU, written as a standalone C++/CUDA program for
the course V100 cluster. Read [docs/problem.md](docs/problem.md) first: it
states the computation as a programming problem, with sizes and timings.
[docs/optimization_ideas.md](docs/optimization_ideas.md) explains how v1
works and lists what can be skipped or simplified, measured on our systems.

Status: reference data, a CPU reference, the GPU code with ideas 1 to 5 of
[docs/optimization_ideas.md](docs/optimization_ideas.md) (v1 to v2f in
`log.txt`), and a Python wrapper that runs it inside PySCF and GPU4PySCF SCF
calculations (py1) and reuses work between SCF iterations (idea 6, py2).

## Quick start

On the course cluster (compile on the head node, run on a GPU node):

```
make                                         # builds sgx_gpu for sm_70
srun --gres=gpu:1 ./sgx_gpu data/water4_631gs
sbatch scripts/run_gpu.sbatch                # every system, results in sgx_gpu_<job>.out
```

Anywhere with a C++ compiler and OpenMP (no GPU needed):

```
make test                                    # CPU reference on the three small systems
./sgx_cpu data/water16_631gs                 # 46 s on a 40-core GPU node, minutes on a laptop
```

On macOS install the OpenMP runtime first: `brew install libomp`.

Output of the GPU baseline on `water16_631gs`:

```
system water16_631gs: 304 basis functions, 160 shells, 12880 shell pairs, 140111 grid points
device Tesla V100-PCIE-32GB (sm_70)
setup (upload basis and grid, allocate, cuBLAS handle): 117.1 ms; X, F, G use 3 x 340.7 MB
time in ms, run with the median total of 3 runs
  upload P                           0.591
  1  X = basis values               17.698
  2  F = w X P                       5.421
  3  G = pair potential . F      20381.498
  4  K = X^T G                       5.605
  download K                         0.588
  total                          20411.400
check against k_ref.bin (PySCF sgX on the same grid)
  max |K - K_ref|                6.040e-14   (tolerance 1.0e-09)
  exchange energy                -143.2605391807 Ha   (reference -143.2605391807, diff -3.1e-13)
  sgX vs exact exchange            -0.0120 kcal/mol   (error of the method on this grid)
PASS
RESULT water16_631gs total_ms=20411.400 step3_ms=20381.498 max_err=6.04e-14 PASS
```

Both drivers take `--repeat N` (timed K builds; the run with the median
total is printed) and
`--tol X` (tolerance on `max |K - K_ref|`, default `1e-9`). Every build is
checked outside the timed region. Both drivers stop at the first FAIL and
return a non-zero exit code; the detailed check describes the last build.
The batch scripts also stop if a command fails.

`make test-regressions` checks repeated-build failures and batch-script exit
codes using a C++ compiler and Python 3, without CUDA or Slurm.

## In an SCF calculation (Python)

`make libsgx_gpu.so` builds the same GPU code as a shared library with a C
API (`src/sgx_lib.h`). `python/sgx_gpu.py` loads it with ctypes and plugs it
into an SCF object, as `pyscf.sgx.sgx_fit` does with PySCF's own sgX:

```python
import sys; sys.path.insert(0, "python")
from pyscf import gto, scf
import sgx_gpu

mol = gto.M(atom="...", basis="6-31g*", cart=True)
mf = sgx_gpu.sgx_gpu_fit(scf.RHF(mol))     # or dft.RKS(mol, xc="B3LYP"), scf.UHF(mol), ...
mf.kernel()
```

K comes from the GPU on the grid `pyscf.sgx` uses (level 2 by default); J
and the XC potential come from the SCF class. The same call takes a GPU4PySCF
object (`gpu4pyscf.scf.RHF(mol)`), whose density matrices then stay on the
GPU. s, p and d shells, Cartesian or spherical, Hartree-Fock and global
hybrids; no range-separated exchange.

Between SCF iterations (idea 6): the library evaluates the basis values X
once per molecule, and the SCF builds only K of the change in the density,
dm - dm_last, which density screening mostly skips near convergence. Every
`mf.rebuild_nsteps` steps (default 5, as in `pyscf.sgx`) K is built from the
full density again, so screening errors add up over at most that many steps;
`mf.rebuild_nsteps = 1` builds every K from the full density. With
density-fitted J (`mf.density_fit()`) the SCF class always passes the full
density, so only the first part applies. With GPU4PySCF, an incremental SCF
has energy noise of about 1e-10 Ha that does not come from K: its own
exact-K SCF shows the same. At `conv_tol = 1e-10` it then needs about twice
the cycles (`log.txt`, py2); keep GPU4PySCF's default `conv_tol` of 1e-9 or
set `rebuild_nsteps = 1`.

```
make libsgx_gpu.so
PYTHON=<python with PySCF> sbatch scripts/run_python.sbatch   # tests, then SCF benchmarks
srun --gres=gpu:1 <python> tools/scf_benchmark.py water16_631gs --reference
```

`tests/test_python.py` compares the wrapper's K with `k_ref.bin` on every
system and its SCF energies with `pyscf.sgx` (tolerance 1e-8 Ha). The
benchmark prints the time of every K build of one SCF and a `RESULT_SCF`
line, at `conv_tol` 1e-9 (the default of both frameworks) unless `--conv-tol`
says otherwise, with the peak host memory of the process (`host_peak_gib`);
`--cpu-only` runs only the `pyscf.sgx` reference, in a process of its own. Its
docstring says how to run the `pyscf.sgx` reference on larger systems. The Python needs PySCF (`tools/requirements.txt`); for GPU4PySCF add
`pip install gpu4pyscf-cuda12x`, which brings CuPy. Without them the CuPy
and GPU4PySCF tests are skipped.

## Layout

```
src/common.h              Shell and ShellPair structs, HOST_DEVICE macro, LMAX
src/basis.h               step 1: basis-function values at a point
src/boys.h                Boys function
src/pair_potential.h      step 3 math: pair potential of two shells at a point
src/system.h, .cpp        reads data/<system>/
src/harness.h, .cpp       options, timing table, check against K_ref
src/sgx_cpu.cpp           sgx_cpu: CPU reference, all four steps, OpenMP
src/sgx_gpu.h             what the GPU files share: CUDA_CHECK, DeviceData, the pipeline
src/sgx_gpu.cu            pipeline: memory, steps 1, 2, 4 (cuBLAS), CUDA-event timing
src/contract_potential.cu step 3 kernel: the one to optimize
src/sgx_gpu_main.cu       sgx_gpu: the driver (data/ files, repeated builds, checks)
src/sgx_lib.h, .cu        libsgx_gpu.so: C API of the pipeline for Python
python/sgx_gpu.py         ctypes wrapper: sgx_gpu_fit(mf) for PySCF and GPU4PySCF
tools/                    PySCF scripts: export systems, CPU timings, work estimate, SCF benchmark
tools/structures/         molecules read from xyz files (chignolin, PDB 1UAO)
scripts/                  Slurm jobs: run every system, profile one, Python tests and SCF benchmark
data/                     exported test systems
log.txt                   optimization log, one entry per version
```

The headers `basis.h`, `boys.h` and `pair_potential.h` compile for both the
CPU and the GPU, so the CPU reference and the GPU kernel share one copy of
the integral code. A faster GPU variant can replace them inside
`contract_potential.cu` freely; the `K_ref` check catches mistakes (an error
of 1e-8 in the Boys function already fails it).

Names follow the homeworks: a host variable that holds device memory starts
with `d_` (`gpu.d_X`), and the host copy of a device result starts with `h_`
(`h_K`). Kernel parameters have no prefix.

## Test systems

| system | nao | shells | shell pairs | grid points | adds |
|---|---:|---:|---:|---:|---|
| water1_sto3g | 7 | 5 | 15 | 9,434 | s and p functions only |
| water1_631gs | 19 | 10 | 55 | 9,508 | d functions |
| water4_631gs | 76 | 40 | 820 | 36,500 | small cluster, quick to profile |
| water16_631gs | 304 | 160 | 12,880 | 140,111 | main benchmark (the proposal's system) |

Files in `data/<system>/`, written by `tools/export_system.py`:

```
system.txt   sizes, energies, PySCF version ("key value" lines)
basis.txt    one block per shell: "shell l nprim ao_offset x y z", then "exponent coefficient" lines
grid.bin     ngrid x 4: x, y, z, weight
density.bin  nao x nao density matrix P
k_ref.bin    nao x nao reference K (PySCF, same grid): the correctness target
k_exact.bin  nao x nao exact K: only for the "sgX vs exact" line
```

`.bin` files are raw little-endian doubles, row-major. Coefficients in
`basis.txt` include all normalization factors, so the formula in
`docs/problem.md` evaluates the basis functions as they are.

### More systems

```
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/export_system.py water32_631gs water64_631gs
```

Names are `water<N>_<basis>`, basis one of `sto3g`, `631gs`, `ccpvdz`,
`def2svp` (`tools/systems.py`), or `<molecule>_<basis>` for a molecule of
`STRUCTURES` there: `chignolin_631gs` is the 10-residue protein chignolin
(PDB 1UAO, model 1, 138 atoms with hydrogens, charge -2), used for the SCF
benchmark. Exporting `water16_631gs` took 3.5 minutes on
one core, most of it for the reference `K`; that cost grows with grid points
times shell pairs. The v1 GPU driver keeps `X`, `F` and `G` for the whole
grid in GPU memory (the size is printed at startup).

## CPU baselines

- `OMP_NUM_THREADS=<n> ./sgx_cpu data/<system>`: our C++ reference. The
  numbers in `log.txt` come from a course GPU node (2 x Xeon Gold 6148, 80
  threads): `srun --gres=gpu:1 --cpus-per-task=80 ...`. Laptop timings vary
  too much with background load to compare against.
- `.venv/bin/python tools/pyscf_baseline.py <system>`: PySCF's exact `K` and
  PySCF's sgX on the same density. PySCF's Linux build is multithreaded; its
  macOS build runs on one thread, so report CPU numbers from a Linux node.
  Numbers from a BU SCC node are in `docs/problem.md`; PySCF's screened sgX
  (5.5 s on `water16_631gs`) is the target for the GPU code.

## Workflow

The optimization log works as in HW1 and HW2:

1. Branch from `main` for each optimization.
2. Keep every system at PASS: `make test` locally, `scripts/run_gpu.sbatch`
   on the cluster.
3. Commit the code. Then measure it and add an entry to `log.txt` in a
   separate commit, so the entry's commit id builds exactly the measured
   version.
4. Merge into `main` through a pull request with one approving review.

A `log.txt` entry:

```
commit <id that builds this version>
<what changed and why, one or two sentences>
references: <lecture, guide section, paper>
RESULT water4_631gs ...       (the RESULT lines printed by sgx_gpu)
RESULT water16_631gs ...
<what the numbers and the profile show, and whether the change is kept>
```

Rules for numbers that go into the log:

- Time the optimized build (`make`). `sgx_gpu_debug` is for cuda-gdb and
  compute-sanitizer only.
- Use the median of 3 runs (the default, `--repeat 3`) on a V100 node of
  the course cluster.
- Compare variants in the same job when you can; nodes differ.
- Profile with `sbatch scripts/profile_gpu.sbatch data/water4_631gs <tag>`;
  reports go to `reports/`, named by tag so they are never overwritten.

## Who starts where

The four tracks of the proposal and their entry points:

| track | start from |
|---|---|
| integral kernels: Boys function, s/p/d pair classes | `src/pair_potential.h`, `src/boys.h` |
| tiling, reductions, screening, scan compaction | `src/contract_potential.cu` |
| pipeline, streams, bindings, profiling, benchmarks | `src/sgx_gpu.cu`, `src/sgx_lib.cu`, `python/`, `scripts/` |
| chemistry, reference data, accuracy study | `tools/` |
