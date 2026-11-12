// Step 3 on the GPU, the kernel to optimize:
//   G[g][nu] = sum_sigma A_{nu sigma}(r_g) F[g][sigma]
//
// Baseline mapping (v1 in docs/problem.md): one thread per (grid point,
// shell pair). blockIdx.x picks a tile of grid points and blockIdx.y a shell
// pair. Threads in a block share the pair class, but the Boys-function
// branch and series length can differ between grid points. Each thread
// computes its pair potential, contracts it with F and adds to G with
// atomicAdd, because threads working on other pairs write the same row.
//
// v2a (docs/optimization_ideas.md, idea 1): only shell pairs and primitive
// pairs that survive make_pair_data are launched, and p, P, the prefactor
// and the E tables come precomputed from d_prims and d_hermite_E instead of
// being rebuilt by every thread. All threads of a block read the same pair
// data, so the loads are broadcasts. The v1 lines are kept as comments.
//
// Idea 5 (docs/optimization_ideas.md): the pair list is ordered by class,
// ss pairs, then ps pairs, then the rest, and each class has its own kernel
// over its own range of pairs. contract_ss_kernel and contract_ps_kernel use
// the formulas written out in pair_potential.h, with no E or R arrays, so
// they need no local memory and fewer registers. contract_potential_kernel
// is unchanged and now runs only the pairs with a d shell or two p shells.
// The thread mapping of a class is the same as before.

#include <algorithm>

#include "pair_potential.h"
#include "sgx_gpu.h"

constexpr int GRID_POINTS_PER_BLOCK = 128;
constexpr int MAX_GRID_DIM_Y = 65535;  // CUDA limit on gridDim.y

// v1 signature:
// __global__ void contract_potential_kernel(const Shell *shells, const double *exponents,
//                                           const double *coefficients, const ShellPair *pairs,
//                                           int npairs, const double *grid, int ngrid, int nao,
//                                           const double *F, double *G)
__global__ void contract_potential_kernel(const Shell *shells, const ShellPair *pairs, int npairs,
                                          const PrimPair *prims, const double *hermite_E,
                                          const double *grid, int ngrid, int nao,
                                          const double *F, double *G)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngrid)
        return;

    const double r[3] = {grid[4 * (size_t)g], grid[4 * (size_t)g + 1], grid[4 * (size_t)g + 2]};
    const double *f = &F[(size_t)g * nao];
    double *row = &G[(size_t)g * nao];

    // Systems with more than 65535 pairs reuse each block for several pairs.
    for (int p = blockIdx.y; p < npairs; p += gridDim.y) {
        const ShellPair pair = pairs[p];
        const Shell si = shells[pair.i];
        const Shell sj = shells[pair.j];
        const int ni = ncart(si.l);
        const int nj = ncart(sj.l);

        double A[MAX_CART * MAX_CART];
        // shell_pair_potential(si, sj, exponents, coefficients, r, A);  // v1
        shell_pair_potential_precomputed(si, sj, prims + pair.prim_offset, pair.nprim, hermite_E, r, A);

        for (int a = 0; a < ni; ++a) {
            double sum = 0.0;
            for (int b = 0; b < nj; ++b)
                sum += A[a * nj + b] * f[sj.ao_offset + b];
            atomicAdd(&row[si.ao_offset + a], sum);
        }
        // A is symmetric: the same block also adds to the rows of shell j.
        if (pair.i != pair.j) {
            for (int b = 0; b < nj; ++b) {
                double sum = 0.0;
                for (int a = 0; a < ni; ++a)
                    sum += A[a * nj + b] * f[si.ao_offset + a];
                atomicAdd(&row[sj.ao_offset + b], sum);
            }
        }
    }
}

// Idea 5, ss pairs: the pair potential is one number, and the thread adds
// A f_j to G_i and, unless i = j, A f_i to G_j. pairs points at the first ss
// pair and npairs counts the ss pairs only.
__global__ void contract_ss_kernel(const Shell *shells, const ShellPair *pairs, int npairs,
                                   const PrimPair *prims, const double *grid, int ngrid, int nao,
                                   const double *F, double *G)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngrid)
        return;

    const double r[3] = {grid[4 * (size_t)g], grid[4 * (size_t)g + 1], grid[4 * (size_t)g + 2]};
    const double *f = &F[(size_t)g * nao];
    double *row = &G[(size_t)g * nao];

    for (int p = blockIdx.y; p < npairs; p += gridDim.y) {
        const ShellPair pair = pairs[p];
        const int ao_i = shells[pair.i].ao_offset;
        const int ao_j = shells[pair.j].ao_offset;

        const double A = ss_pair_potential(prims + pair.prim_offset, pair.nprim, r);

        atomicAdd(&row[ao_i], A * f[ao_j]);
        if (pair.i != pair.j)
            atomicAdd(&row[ao_j], A * f[ao_i]);
    }
}

// Idea 5, ps pairs: three numbers A[d], one per p function. Either shell of
// the pair can be the p shell (pairs are ordered by shell index, not by l),
// so the thread first finds which one it is. The two shells always differ.
__global__ void contract_ps_kernel(const Shell *shells, const ShellPair *pairs, int npairs,
                                   const PrimPair *prims, const double *grid, int ngrid, int nao,
                                   const double *F, double *G)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngrid)
        return;

    const double r[3] = {grid[4 * (size_t)g], grid[4 * (size_t)g + 1], grid[4 * (size_t)g + 2]};
    const double *f = &F[(size_t)g * nao];
    double *row = &G[(size_t)g * nao];

    for (int p = blockIdx.y; p < npairs; p += gridDim.y) {
        const ShellPair pair = pairs[p];
        const Shell si = shells[pair.i];
        const Shell sj = shells[pair.j];
        const bool i_is_p = (si.l == 1);
        const Shell &shell_p = i_is_p ? si : sj;
        const Shell &shell_s = i_is_p ? sj : si;

        double A[3];
        ps_pair_potential(shell_p.center, prims + pair.prim_offset, pair.nprim, r, A);

        const double f_s = f[shell_s.ao_offset];
        double sum = 0.0;
        for (int d = 0; d < 3; ++d) {
            atomicAdd(&row[shell_p.ao_offset + d], A[d] * f_s);
            sum += A[d] * f[shell_p.ao_offset + d];
        }
        atomicAdd(&row[shell_s.ao_offset], sum);
    }
}

void contract_potential(const DeviceData &gpu)
{
    // "grid" means the quadrature points here, so the launch shape is blocks x threads.
    const dim3 threads(GRID_POINTS_PER_BLOCK);
    // const dim3 blocks((gpu.ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK,
    //                  std::min(gpu.npairs, MAX_GRID_DIM_Y));  // v2a: one launch for all pairs
    // v1 launch:
    // contract_potential_kernel<<<blocks, threads>>>(gpu.d_shells, gpu.d_exponents, gpu.d_coefficients,
    //                                               gpu.d_pairs, gpu.npairs, gpu.d_grid, gpu.ngrid,
    //                                               gpu.nao, gpu.d_F, gpu.d_G);
    // v2a launch:
    // if (gpu.npairs == 0)
    //     return;
    // contract_potential_kernel<<<blocks, threads>>>(gpu.d_shells, gpu.d_pairs, gpu.npairs, gpu.d_prims,
    //                                               gpu.d_hermite_E, gpu.d_grid, gpu.ngrid, gpu.nao,
    //                                               gpu.d_F, gpu.d_G);

    // Idea 5: one launch per class, each over its own range of d_pairs. All
    // three add into the same G with atomicAdd, so their order does not matter.
    const int tiles = (gpu.ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK;
    const int n_ss = gpu.npairs_ss;
    const int n_ps = gpu.npairs_ps;
    const int n_general = gpu.npairs - n_ss - n_ps;
    const ShellPair *d_pairs_ss = gpu.d_pairs;
    const ShellPair *d_pairs_ps = gpu.d_pairs + n_ss;
    const ShellPair *d_pairs_general = gpu.d_pairs + n_ss + n_ps;
    const dim3 blocks_ss(tiles, std::min(n_ss, MAX_GRID_DIM_Y));
    const dim3 blocks_ps(tiles, std::min(n_ps, MAX_GRID_DIM_Y));
    const dim3 blocks_general(tiles, std::min(n_general, MAX_GRID_DIM_Y));

    // A launch with gridDim.y = 0 is an error, so an empty class is skipped;
    // with no surviving pairs at all G stays zero.
    if (n_ss > 0)
        contract_ss_kernel<<<blocks_ss, threads>>>(gpu.d_shells, d_pairs_ss, n_ss, gpu.d_prims, gpu.d_grid,
                                                   gpu.ngrid, gpu.nao, gpu.d_F, gpu.d_G);
    if (n_ps > 0)
        contract_ps_kernel<<<blocks_ps, threads>>>(gpu.d_shells, d_pairs_ps, n_ps, gpu.d_prims, gpu.d_grid,
                                                   gpu.ngrid, gpu.nao, gpu.d_F, gpu.d_G);
    if (n_general > 0)
        contract_potential_kernel<<<blocks_general, threads>>>(gpu.d_shells, d_pairs_general, n_general,
                                                               gpu.d_prims, gpu.d_hermite_E, gpu.d_grid,
                                                               gpu.ngrid, gpu.nao, gpu.d_F, gpu.d_G);
}
