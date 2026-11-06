# The computation

This page describes what the kernels compute, for readers without a
chemistry background. The inputs are arrays, the output is one matrix, and
a reference answer comes with every test system.

## Context

A Hartree-Fock or hybrid-DFT calculation describes the electrons of a
molecule with a density matrix `P` over a set of basis functions. Every
iteration of the calculation builds an exchange matrix `K` from `P`, and this
is its most expensive step. We build `K` *seminumerically*: one of its two
integrals over space becomes a weighted sum over grid points. That turns one
expensive problem into many identical small tasks, which suits a GPU. PySCF
does this on the CPU (`pyscf.sgx`); GPU4PySCF, the GPU version of PySCF,
does not have it. This repository is the GPU version.

## Inputs

Basis functions `phi_mu`, `mu = 0 .. nao-1`. Each one is a polynomial
times a sum of Gaussians centered on an atom at `C`:

```
phi(r) = dx^lx * dy^ly * dz^lz * sum_p c_p * exp(-alpha_p * |r - C|^2),   (dx, dy, dz) = r - C
```

Functions are grouped into shells. A shell shares the center, the
exponents `alpha_p` and the coefficients `c_p`, and has a fixed
`l = lx + ly + lz`. A shell with angular momentum `l` holds `ncart(l)`
functions with consecutive indices starting at `ao_offset`:

| l | name | functions | polynomials, in this order |
|---|---|---|---|
| 0 | s | 1 | 1 |
| 1 | p | 3 | x, y, z |
| 2 | d | 6 | xx, xy, xz, yy, yz, zz |

A shell has 1 to 6 primitives (terms in the sum over `p`). See `struct Shell`
in `src/common.h` and `eval_shell` in `src/basis.h`.

Grid points `r_g` with weights `w_g`, `g = 0 .. ngrid-1`. The grid is a
quadrature rule: `sum_g w_g f(r_g)` approximates the integral of `f` over
space. Points cluster around the atoms.

The density matrix `P` is `nao x nao` and symmetric.

All coordinates are in bohr. Arrays are row-major.

## Output

`K`, `nao x nao`, symmetric.

## The four steps

```
for every grid point g:                             (independent of each other)
    1. X[g][mu]  = phi_mu(r_g)                         basis values
    2. F[g][s]   = w_g * sum_l X[g][l] * P[l][s]       a matrix product
    3. G[g][nu]  = sum_s A[nu][s](r_g) * F[g][s]       the hot spot
4. K = X^T G, then K = (K + K^T) / 2                   a matrix product
```

The only new ingredient is the pair potential in step 3:

```
A[nu][s](C) = integral of phi_nu(r) * phi_s(r) / |r - C|  over all r
```

It is the electrostatic potential at point `C` of the charge cloud
`phi_nu * phi_s`. Step 3 evaluates it for every grid point and every pair of
basis functions, much like an N-body sum between grid points and Gaussian
pairs. `A` is symmetric in `nu` and `s`, and functions come in shells, so the
work is organized by shell pair `(i, j)` with `i >= j`:

```
for every grid point g:
    for every shell pair (i, j), i >= j:
        A = shell_pair_potential(i, j, r_g)             ncart(l_i) x ncart(l_j) block
        G[g][block i] += A   * F[g][block j]
        if i != j:
            G[g][block j] += A^T * F[g][block i]
```

`src/sgx_cpu.cpp` is this page written as C++ loops, and it is the
reference implementation.

## Sizes

For `water16_631gs` (16 water molecules, the main benchmark):

| quantity | value |
|---|---|
| basis functions `nao` | 304 |
| shells | 160 |
| shell pairs | 12,880 |
| grid points | 140,111 |
| `X`, `F`, `G` | 341 MB each (doubles) |
| (grid point, shell pair) tasks | 1.8 x 10^9 |

## Where the time goes

Measured with the code in this repository on `water16_631gs`, in ms (run
with the median total of 3). Both columns ran on the same course GPU node:

| step | CPU reference, 2 x Xeon Gold 6148, 80 threads | GPU v1, one V100 |
|---|---:|---:|
| 1 `X` | 22 | 18 |
| 2 `F` | 139 | 5 |
| 3 `G` | 45,347 | 20,383 |
| 4 `K` | 217 | 6 |
| total | 45,725 | 20,413 |

Step 3 is more than 99% of the time on both. Steps 2 and 4 use cuBLAS on
the GPU. Step 3 is the kernel to optimize; it lives in
`src/contract_potential.cu`.

The numbers to beat come from PySCF, timed with `tools/pyscf_baseline.py`
on one BU SCC node (Xeon Gold 6132, 28 threads, PySCF 2.14, best of 3; its
sgX matches `k_ref.bin` to 7e-14, so it is the same algorithm on the same
grid). Our two programs are listed for comparison, each from its own machine:

| `water16_631gs`, one K build | ms |
|---|---:|
| PySCF exact exchange (4-index integrals) | 971 |
| PySCF sgX, overlap fitting off, its screening on | 5,546 |
| PySCF sgX, default settings | 5,570 |
| our CPU reference on the same SCC node, 28 threads | 58,893 |
| our GPU v1, one V100 | 20,413 |

PySCF's sgX is about 11x faster than our CPU reference on the same node because
it skips negligible work (ideas 1 and 2 in
[optimization_ideas.md](optimization_ideas.md)); v1 skips nothing. Exact
exchange is faster than sgX at this size, as in the proposal's single-core
measurement. sgX pays off for larger molecules: with screening its cost
grows more slowly with size, and unlike density fitting it stores no 3-index
tensor (proposal, section 1).

## What one pair potential costs

`shell_pair_potential` in `src/pair_potential.h` uses the McMurchie-Davidson
scheme. You do not need the derivation, only the cost structure. For every
pair of primitives (one from each shell) it does:

1. Gaussian product: `p = alpha + beta` and the center
   `P = (alpha A + beta B) / p`.
2. Hermite coefficients `E[i][j][t]` for x, y and z: small tables that
   depend on the two shells and exponents, not on the grid point.
3. Boys function `F_n(T)` for `n = 0 .. l_i + l_j`, with
   `T = p |P - C|^2` (`src/boys.h`). This is the only special function,
   about 45 loop iterations for small `T` and one `erf` for large `T`.
4. Hermite Coulomb integrals `R[t][u][v]` for `t + u + v <= L`, a
   recursion in `P - C`: 1, 4, 10, 20, 35 values for `L = 0 .. 4`.
5. Assembly: each of the `ncart(l_i) x ncart(l_j)` outputs is a short sum
   of `E * E * E * R` products.

The cost grows quickly with `L = l_i + l_j`, and the pair classes are very
uneven. Pair counts for `water16_631gs`:

| class | shell pairs | primitive pairs | share of primitive pairs |
|---|---:|---:|---:|
| ss | 6,328 | 42,000 | 61.5% |
| ps | 3,584 | 18,432 | 27.0% |
| pp | 528 | 2,128 | 3.1% |
| ds | 1,792 | 4,608 | 6.7% |
| dp | 512 | 1,024 | 1.5% |
| dd | 136 | 136 | 0.2% |

## Correctness

- `k_ref.bin` is `K` from PySCF on the same grid with the same density. Both
  drivers compare against it and print `max |K - K_ref|`. The default
  tolerance is `1e-9`. The CPU and the v1 GPU code reach about `1e-14`.
- Atomics and a different summation order change the last digits from run
  to run. That is expected; errors near `1e-9` are not.
- The line `sgX vs exact exchange` is the error of the method itself,
  caused by the grid. It is the same for every correct kernel; the
  chemistry side of the project studies it.
- If you change `src/pair_potential.h`, `src/boys.h` or `src/basis.h`, run
  `make test` (no GPU needed); the CPU reference shares those headers, so a
  mistake shows up as FAIL on the small systems.

## Facts about the v1 kernel

v1 is the mapping from the proposal: one thread per (grid point, shell pair),
`blockIdx.x` over tiles of 128 grid points, `blockIdx.y` over shell pairs,
`atomicAdd` into `G`. All threads in a block evaluate the same pair, so the
shell-dependent loops have the same bounds. The Boys-function branch and
series length still depend on the grid point and can cause divergence.
Measured so far:

- `ptxas` (`make`, then `make.out`): 96 registers per thread and a 3,456-byte
  stack frame. The per-thread arrays `E`, `R` and `A` live in local memory.
- Nsight Compute on `water4_631gs` (`scripts/profile_gpu.sbatch`): DRAM
  throughput 73% of peak (655 GB/s), SM throughput 5%, 0.20 instructions
  per cycle, achieved occupancy 30% (the 96 registers allow 31%).

Which change helps most is still open. The proposal's optimization plan
(v2 to v7: kernels templated per pair class, shared-memory tiling and block
reductions, screening with scan compaction, streams over grid batches,
occupancy tuning, mixed precision) is the starting list, and
[optimization_ideas.md](optimization_ideas.md) adds shortcuts that follow
from the chemistry, with measured sizes. Each step needs a measurement
before and after; see "Workflow" in the README.
