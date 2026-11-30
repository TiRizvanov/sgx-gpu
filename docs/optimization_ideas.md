# Optimization ideas from the chemistry

Each idea below is a physical fact turned into a rule a programmer can
implement without knowing the chemistry, with the measured size of the
opportunity and a way to check the result. Read [problem.md](problem.md)
first.

## How v1 works

v1 (`src/contract_potential.cu`) computes every task of step 3. The launch
is a 2D grid of blocks: `blockIdx.x` picks a tile of 128 consecutive grid
points and `blockIdx.y` picks one shell pair. For `water16_631gs` that is
1,095 x 12,880 blocks, one thread per (grid point, shell pair), 1.8 x 10^9
threads in total.

Each thread reads its grid point and its two shells, then loops over every
pair of primitives: Gaussian product, Hermite tables `E` for x, y and z,
Boys function, Hermite integrals `R`, and assembly into the pair potential
block `A` (up to 6 x 6 numbers). It then multiplies `A` by the `F` values of
its grid point and adds the results to the row of `G` for that point with
`atomicAdd` (up to 12 additions), because blocks for other pairs write the
same row.

All threads in a block work on the same pair, so the shell-dependent loops
have the same bounds. The Boys-function branch and series length can still
differ between grid points. Nothing is skipped: every task runs even when
its result is far below rounding, and every primitive pair is evaluated
even when its prefactor has underflowed to zero. Each thread also keeps
`E`, `R` and `A` in a 3.4 KB stack frame in local memory, and the profiler
shows the kernel limited by that memory traffic. The measurements are in
problem.md under "Facts about the v1 kernel".

## Rules for every shortcut

- Do not change the grid, the basis or the density. They define the answer
  in `k_ref.bin`, and changing them is a chemistry decision.
- A threshold on `G` is not the error in `K`: `K = X^T G` sums over all grid
  points. After every change, all systems must still print PASS
  (`max |K - K_ref| <= 1e-9`). Put the error next to the speedup in
  `log.txt`.
- The savings grow with system size: every number below is larger for 16
  waters than for 4, and larger molecules will skip more. Base decisions on
  `water16_631gs`.
- Try one idea per commit and log entry, so each gain is measured on its own.

## How much is negligible

From `tools/work_estimate.py` (4,000 sampled grid points; estimates, not
guarantees):

| measurement | water4_631gs | water16_631gs |
|---|---:|---:|
| primitive pairs with bound below 1e-14 (idea 1) | 38.7% | 65.3% |
| remaining Boys evaluations in the far field, T >= 45 (idea 4) | 77.7% | 87.1% |
| (grid point, shell pair) tasks adding less than 1e-10 to G (idea 2) | 36.6% | 79.1% |
| shell pairs below 1e-10 at every sampled point (idea 2) | 15.6% | 53.1% |
| size of a block of 128 consecutive grid points, in bohr (idea 3) | 3.7 | 3.4 |
| the same, after shuffling the grid | 31.5 | 38.1 |

## 1. Drop primitive pairs on distant atoms

The product of two Gaussians with exponents `alpha`, `beta` on centers `A`,
`B` carries the factor `exp(-mu |A - B|^2)`, with
`mu = alpha beta / (alpha + beta)`. For tight functions on different atoms
it is zero in double precision, so v1 spends time on exact zeros.

Once, before any kernel runs, keep for each shell pair only the primitive
pairs with `|c_p c_q| (2 pi / p) exp(-mu |A - B|^2) >= 1e-14`, and drop
shell pairs left with none. For two s functions this is a strict bound on
the pair potential (the Boys function is at most 1); for p and d functions
it is an estimate, so the K check decides. On `water16_631gs` this removes
65% of the primitive pairs.

`p`, `P`, the exponential and the `E` tables depend on the primitive pair
only, never on the grid point. Compute them once per pair on the host or in
a small kernel and store them, instead of recomputing them in each of the
140,111 threads that use them. The code to change is `make_shell_pairs` in
`src/system.cpp`, a new pair-data array in `DeviceData` (`src/sgx_gpu.h`),
and the loops in `src/pair_potential.h`.

## 2. Screen with the density (the main sgX screening)

`F[g][s]` is large only for shells `s` near grid point `g`: basis functions
decay exponentially, and in an insulator such as water the density matrix
decays with distance. A pair adds to `G[g]` only through `F[g]`, so most
(grid point, pair) tasks contribute nothing. On `water16_631gs`, 79% of the
tasks add less than 1e-10. That is an upper limit: a bound skips fewer tasks
than the exact values do.

The contribution of pair `(i, j)` at point `g` is at most
`B_ij * max(Fmax_g(i), Fmax_g(j))`, where `Fmax_g(s)` is the largest `|F|`
over the functions of shell `s` and `B_ij` bounds the sum of `|A|` along
any row or column of the block: `max(ncart(l_i), ncart(l_j))` times a bound
on its largest entry, for example the idea 1 bounds summed over its
primitive pairs (strict for s functions, an estimate otherwise). Skip the
task when this is below a threshold `tau`. Taking `Fmax` over a whole block
of grid points instead of one point makes the decision the same for every
thread in the block (see idea 3), so skipped work costs nothing and no warp
diverges. Collecting the surviving (block, pair) items with a prefix scan is
step v4 of the proposal. PySCF's CPU code screens the same way
(`sgx_tol_energy`, `bound_algo` in `pyscf/sgx/sgx.py`), and its bounds can
be copied.

## 3. Keep the grid in spatial batches

Grid points sit in spheres around the atoms, and `grid.bin` already stores
them in compact groups: 128 consecutive points span about 3.4 bohr, against
38 bohr for 128 random points. Keep this order and make screening decisions
per block of consecutive points. Do not sort the grid by anything else
without measuring.

## 4. Far field: a distant charge cloud looks like a point charge

When the grid point is far from a primitive pair compared with the pair's
width (`T = p |P - C|^2 >= 45`), the Boys function has a closed form, exact
to 2e-15 for `n <= 4`:

```
F_n(T) = (2n-1)!! / 2^(n+1) * sqrt(pi / T^(2n+1))
```

For `n = 0` this is the potential of a point charge, `1 / |P - C|` up to a
constant. On `water16_631gs`, 87% of the Boys evaluations that remain after
idea 1 fall in this range.

In `boys_function` (`src/boys.h`), add a branch for `T >= 45`:
`F_0 = 0.5 sqrt(pi / T)`, then `F_{n+1} = F_n (2n + 1) / (2T)`. That is the
existing upward recursion without the `exp(-T)` term, which is below 3e-20
there, so no `exp`, `erf` or series is needed. Neighboring grid points
usually fall on the same side of the branch, so warps rarely split.

A whole far-away shell pair can also be replaced by its charge, dipole and
higher moments (a multipole expansion). That is a larger project; check the
error carefully if you try it.

## 5. Write out the common classes by hand

For two s functions the McMurchie-Davidson machinery collapses to one line:

```
A = c_a c_b (2 pi / p) exp(-mu |A - B|^2) F_0(p |P - C|^2),   F_0(T) = 0.5 sqrt(pi / T) erf(sqrt(T))
```

A kernel (or template instance) for ss pairs needs no `E` or `R` arrays, so
nothing goes to local memory. With the prefactor precomputed (idea 1), what
is left is one `erf` and one `sqrt` per evaluation, or only a `sqrt` in the
far field (idea 4). ps pairs are almost as short. ss and ps together are
88.5% of the primitive pairs of `water16_631gs` (table in problem.md), so
write them out first. This is step v2 of the proposal.

## 6. Reuse work across SCF iterations (Python wrapper track)

A full calculation builds `K` once per SCF iteration with a new density.
`X` does not depend on the density, so compute it once. The standard
chemistry trick is to build only the change, `K(P_new) = K(P_old) + K(P_new - P_old)`:
the difference shrinks as the calculation converges, so density screening
(idea 2) skips more every iteration. This applies once the wrapper runs a
full SCF.

The wrapper does both (py2 in `log.txt`): `sgx_create` in `src/sgx_lib.cu`
evaluates X once, and `get_veff` in `python/sgx_gpu.py` passes the change of
the density to the SCF class's own incremental path, with a full rebuild
every `rebuild_nsteps` steps as in `pyscf.sgx`.

## Not recommended without discussion

- Lower precision. FP32 runs at twice the FP64 rate on the V100, but it
  changes the numbers. Use it only with an error bound (Luehr, Ufimtsev and
  Martinez 2011, doi:10.1021/ct100701w) and after the team agrees.
- A smaller grid or basis. It is faster but changes the answer; the
  chemistry side decides that.

## Suggested order

1 (host side, low risk), then 5, then 4: these change the arithmetic but not
the structure. Then 2 with 3, which change the structure of the kernel.
Re-run `tools/work_estimate.py` on larger systems
(`tools/export_system.py water32_631gs`) to see how the savings scale.
