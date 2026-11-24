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
// ss, ps, pp, ds, dp, dd, and contract_potential_kernel is a template with
// one instance per class over its own range of pairs. as1 had kernels for ss
// and ps only (contract_ss_kernel and contract_ps_kernel, now the <0, 0> and
// <1, 0> instances) and one general kernel for the rest. With l_i and l_j
// known at compile time the loops have fixed bounds, so the R and A arrays
// move from local memory to registers (ptxas figures per class in log.txt,
// v2b and v2c), and the F entries of a pair are read once. The thread mapping
// of a class is the same as before.

#include <algorithm>

#include "pair_potential.h"
#include "sgx_gpu.h"

// constexpr int GRID_POINTS_PER_BLOCK = 128;  // v2d: moved to sgx_gpu.h (shared with step 2's d_Fmax)
constexpr int MAX_GRID_DIM_Y = 65535;  // CUDA limit on gridDim.y

// Threshold tau for contribution to G[g] (docs/optimization_ideas.md, idea 2).
// Currently using 1e-13, as that's what PySCF uses.
constexpr double THRESHOLD = 1e-13; 


// v1 signature:
// __global__ void contract_potential_kernel(const Shell *shells, const double *exponents,
//                                           const double *coefficients, const ShellPair *pairs,
//                                           int npairs, const double *grid, int ngrid, int nao,
//                                           const double *F, double *G)
// Idea 5: one instance per pair class, LA = l_i >= LB = l_j.
template <int LA, int LB>
__global__ void contract_potential_kernel(const Shell *shells, int nshells, const ShellPair *pairs, int npairs,
                                          const PrimPair *prims, const double *hermite_E,
                                          const double *grid, int ngrid, int nao,
                                          const double *F, const double *F_max, double *G)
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
        // const int ni = ncart(si.l);  // as1
        // const int nj = ncart(sj.l);
        constexpr int ni = ncart(LA);
        constexpr int nj = ncart(LB);


        // Idea 2: density screening on far away shells.
        // For any pair (i, j) the maximum countribution is bounded by B_ij * max(F_max[i], F_max[j]),
        // where F_max[s] is the maximum over column[s].
        // Here each block is using their own local maximum, following how F_max is calculated in scale_rows_fmax_kernel.
        // If this contribution is less than some threshold tau, we can skip adding to G for this shell pair for all points in the block.
        const double fmax_i = F_max[(size_t)blockIdx.x * nshells + pair.i];
        const double fmax_j = F_max[(size_t)blockIdx.x * nshells + pair.j];

        const double bound = pair.bound * max(fmax_i, fmax_j);
        if(bound <= THRESHOLD) {
            continue;
        }

        // double A[MAX_CART * MAX_CART];  // as1
        double A[ni * nj];
        // shell_pair_potential(si, sj, exponents, coefficients, r, A);  // v1
        // shell_pair_potential_precomputed(si, sj, prims + pair.prim_offset, pair.nprim, hermite_E, r, A);  // as1
        pair_potential(LA, LB, si, prims + pair.prim_offset, pair.nprim, hermite_E, r, A);

        // Idea 5: F of both shells is read into registers before the first
        // atomicAdd. The compiler cannot tell that F and G do not overlap, so
        // reading f[] in the loops below reloads it after every atomicAdd.
        // __restrict__ on F and G recovers less of that (log.txt, v2b).
        double fi[ni];
        double fj[nj];
        for (int a = 0; a < ni; ++a)
            fi[a] = f[si.ao_offset + a];
        for (int b = 0; b < nj; ++b)
            fj[b] = f[sj.ao_offset + b];

        for (int a = 0; a < ni; ++a) {
            double sum = 0.0;
            for (int b = 0; b < nj; ++b)
                // sum += A[a * nj + b] * f[sj.ao_offset + b];  // as1
                sum += A[a * nj + b] * fj[b];
            atomicAdd(&row[si.ao_offset + a], sum);
        }
        // A is symmetric: the same block also adds to the rows of shell j.
        if (pair.i != pair.j) {
            for (int b = 0; b < nj; ++b) {
                double sum = 0.0;
                for (int a = 0; a < ni; ++a)
                    // sum += A[a * nj + b] * f[si.ao_offset + a];  // as1
                    sum += A[a * nj + b] * fi[a];
                atomicAdd(&row[sj.ao_offset + b], sum);
            }
        }
    }
}

// Launches the instance of class (LA, LB) over its range of d_pairs.
template <int LA, int LB>
static void launch_class(const DeviceData &gpu)
{
    const int first = gpu.class_offset[pair_class(LA, LB)];
    const int npairs = gpu.class_offset[pair_class(LA, LB) + 1] - first;
    // A launch with gridDim.y = 0 is an error; with no surviving pairs at all G stays zero.
    if (npairs == 0)
        return;
    // "grid" means the quadrature points here, so the launch shape is blocks x threads.
    const dim3 threads(GRID_POINTS_PER_BLOCK);
    const dim3 blocks((gpu.ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK,
                      std::min(npairs, MAX_GRID_DIM_Y));
    contract_potential_kernel<LA, LB><<<blocks, threads>>>(gpu.d_shells, gpu.nshells, gpu.d_pairs + first, npairs,
                                                           gpu.d_prims, gpu.d_hermite_E, gpu.d_grid,
                                                           gpu.ngrid, gpu.nao, gpu.d_F, gpu.d_Fmax, gpu.d_G);
    CUDA_CHECK(cudaGetLastError());
}

void contract_potential(const DeviceData &gpu)
{
    // const dim3 threads(GRID_POINTS_PER_BLOCK);  // as1, now in launch_class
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

    // as1 launch: contract_ss_kernel, contract_ps_kernel and the general
    // contract_potential_kernel over the ss, ps and remaining ranges of d_pairs.

    // Idea 5: one launch per class. All add into the same G with atomicAdd,
    // so their order does not matter.
    launch_class<0, 0>(gpu);
    launch_class<1, 0>(gpu);
    launch_class<1, 1>(gpu);
    launch_class<2, 0>(gpu);
    launch_class<2, 1>(gpu);
    launch_class<2, 2>(gpu);
}
