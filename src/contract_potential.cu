// Step 3 on the GPU, the kernel to optimize:
//   G[g][nu] = sum_sigma A_{nu sigma}(r_g) F[g][sigma]
//
// Baseline mapping (v1 in docs/problem.md): one thread per (grid point,
// shell pair). blockIdx.x picks a tile of grid points and blockIdx.y a shell
// pair. Threads in a block share the pair class, but the Boys-function
// branch and series length can differ between grid points. Each thread
// computes its pair potential, contracts it with F and adds to G with
// atomicAdd, because threads working on other pairs write the same row.

#include <algorithm>

#include "pair_potential.h"
#include "sgx_gpu.h"

constexpr int GRID_POINTS_PER_BLOCK = 128;
constexpr int MAX_GRID_DIM_Y = 65535;  // CUDA limit on gridDim.y

__global__ void contract_potential_kernel(const Shell *shells, const double *exponents,
                                          const double *coefficients, const ShellPair *pairs,
                                          int npairs, const double *grid, int ngrid, int nao,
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
        shell_pair_potential(si, sj, exponents, coefficients, r, A);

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

void contract_potential(const DeviceData &gpu)
{
    // "grid" means the quadrature points here, so the launch shape is blocks x threads.
    const dim3 threads(GRID_POINTS_PER_BLOCK);
    const dim3 blocks((gpu.ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK,
                     std::min(gpu.npairs, MAX_GRID_DIM_Y));
    contract_potential_kernel<<<blocks, threads>>>(gpu.d_shells, gpu.d_exponents, gpu.d_coefficients,
                                                  gpu.d_pairs, gpu.npairs, gpu.d_grid, gpu.ngrid,
                                                  gpu.nao, gpu.d_F, gpu.d_G);
}
