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
//
// v2g (proposal step v4, compaction): before the class launches, the
// (pair, grid block) tasks that pass the idea 2 test are collected per class
// with cub::DeviceSelect::If into d_tasks, and each class is launched over its
// surviving tasks only: one CUDA block per task instead of one per
// (grid block, pair) with an early exit. The test and the order of the tasks
// (grid block fastest, as blockIdx.x before) are those of v2f, so step 3
// computes the same tasks. The v2f lines are kept as comments.

#include <algorithm>
#include <climits>

#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include "pair_potential.h"
#include "sgx_gpu.h"

// constexpr int GRID_POINTS_PER_BLOCK = 128;  // v2d: moved to sgx_gpu.h (shared with step 2's d_Fmax)
// constexpr int MAX_GRID_DIM_Y = 65535;  // CUDA limit on gridDim.y; unused since v2g (1D launch over tasks)

// v1 signature:
// __global__ void contract_potential_kernel(const Shell *shells, const double *exponents,
//                                           const double *coefficients, const ShellPair *pairs,
//                                           int npairs, const double *grid, int ngrid, int nao,
//                                           const double *F, double *G)
// Idea 5: one instance per pair class, LA = l_i >= LB = l_j.
// v2f signature:
// template <int LA, int LB>
// __global__ void contract_potential_kernel(const Shell *shells, int nshells, const ShellPair *pairs, int npairs,
//                                           const PrimPair *prims, const double *hermite_E,
//                                           const double *grid, int ngrid, int nao,
//                                           const double *F, const double *F_max, double *G)
// v2g: block blockIdx.x runs task tasks[blockIdx.x] = p * nblocks + b, pair p
// of the class on grid block b; the idea 2 test was applied when the task
// list was built (KeepTask below).
template <int LA, int LB>
__global__ void contract_potential_kernel(const Shell *shells, const ShellPair *pairs,
                                          const PrimPair *prims, const double *hermite_E,
                                          const double *grid, int ngrid, int nao,
                                          const double *F, const int *tasks, int nblocks, double *G)
{
    // const int g = blockIdx.x * blockDim.x + threadIdx.x;  // v2f
    const int task = tasks[blockIdx.x];
    const int p = task / nblocks;
    const int block = task - p * nblocks;
    const int g = block * GRID_POINTS_PER_BLOCK + threadIdx.x;
    if (g >= ngrid)
        return;

    const double r[3] = {grid[4 * (size_t)g], grid[4 * (size_t)g + 1], grid[4 * (size_t)g + 2]};
    const double *f = &F[(size_t)g * nao];
    double *row = &G[(size_t)g * nao];

    // Systems with more than 65535 pairs reuse each block for several pairs.
    // for (int p = blockIdx.y; p < npairs; p += gridDim.y) {  // v2f: every pair, skipped ones exit below
    {
        const ShellPair pair = pairs[p];
        const Shell si = shells[pair.i];
        const Shell sj = shells[pair.j];
        // const int ni = ncart(si.l);  // as1
        // const int nj = ncart(sj.l);
        constexpr int ni = ncart(LA);
        constexpr int nj = ncart(LB);

        // Ideas 2 and 3: density screening on far away shells.
        // For any pair (i, j) the maximum contribution is bounded by B_ij * max(F_max[i], F_max[j]),
        // where F_max[s] is the maximum over column[s].
        // Here each block is using their own local maximum, following how F_max is calculated in scale_rows_fmax_kernel.
        // If this contribution is at most tau, we can skip adding to G for this shell pair for all points in the block.
        // v2g: this test moved to KeepTask, which drops the task before launch.
        // const double fmax_i = F_max[(size_t)blockIdx.x * nshells + pair.i];
        // const double fmax_j = F_max[(size_t)blockIdx.x * nshells + pair.j];
        //
        // const double bound = pair.bound * max(fmax_i, fmax_j);
        // // if (bound <= PRIM_PAIR_THRESHOLD)  // v2f, idea 1's threshold
        // if (bound <= DENSITY_SCREEN_TAU)
        //     continue;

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

// v2g: the idea 2 test of v2f for task t = p * nblocks + b (pair p of one
// class, grid block b), true when the task must run. Written as !(x <= tau)
// so it skips exactly what v2f skipped. A NaN bound keeps the task, but
// max() is fmax and passes over a NaN in one of the two Fmax values.
struct KeepTask {
    const ShellPair *pairs;  // the class's first pair
    const double *F_max;     // DeviceData::d_Fmax
    int nshells;
    int nblocks;
    __device__ bool operator()(const int &t) const
    {
        const int p = t / nblocks;
        const int block = t - p * nblocks;
        const ShellPair &pair = pairs[p];
        const double fmax_i = F_max[(size_t)block * nshells + pair.i];
        const double fmax_j = F_max[(size_t)block * nshells + pair.j];
        return !(pair.bound * max(fmax_i, fmax_j) <= DENSITY_SCREEN_TAU);
    }
};

// Tasks of class c: npairs_c * nblocks, at most INT_MAX (checked in setup_step3).
static int class_tasks(const DeviceData &gpu, int c)
{
    return (gpu.class_offset[c + 1] - gpu.class_offset[c]) * grid_blocks(gpu.ngrid);
}

// Writes the surviving tasks of class c to d_tasks + class_offset[c] * nblocks
// and their number to d_task_count[c]. With d_select_temp null it only sets
// temp_bytes (CUB's size query).
static void select_tasks(const DeviceData &gpu, int c, void *d_temp, size_t &temp_bytes)
{
    const int nblocks = grid_blocks(gpu.ngrid);
    const KeepTask keep{gpu.d_pairs + gpu.class_offset[c], gpu.d_Fmax, gpu.nshells, nblocks};
    CUDA_CHECK(cub::DeviceSelect::If(d_temp, temp_bytes, thrust::counting_iterator<int>(0),
                                     gpu.d_tasks + (size_t)gpu.class_offset[c] * nblocks, gpu.d_task_count + c,
                                     class_tasks(gpu, c), keep));
}

void setup_step3(DeviceData &gpu)
{
    const int nblocks = grid_blocks(gpu.ngrid);
    // v2g printed the message and called exit(EXIT_FAILURE); since py1 errors
    // throw, so that libsgx_gpu.so reports them to Python.
    for (int c = 0; c < NPAIR_CLASSES; ++c) {
        if ((long long)(gpu.class_offset[c + 1] - gpu.class_offset[c]) * nblocks > INT_MAX)
            throw std::runtime_error("pair class " + std::to_string(c) + " has more than " +
                                     std::to_string(INT_MAX) + " step 3 tasks; d_tasks uses int indices");
    }
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_tasks, (size_t)gpu.npairs * nblocks * sizeof(int) + sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_task_count, NPAIR_CLASSES * sizeof(int)));
    gpu.h_task_count = new int[NPAIR_CLASSES]();
    gpu.select_temp_bytes = 0;
    for (int c = 0; c < NPAIR_CLASSES; ++c) {
        if (class_tasks(gpu, c) == 0)
            continue;
        size_t bytes = 0;
        select_tasks(gpu, c, nullptr, bytes);
        gpu.select_temp_bytes = std::max(gpu.select_temp_bytes, bytes);
    }
    CUDA_CHECK(cudaMalloc(&gpu.d_select_temp, std::max(gpu.select_temp_bytes, (size_t)1)));
}

// v2g, folded into free_device (sgx_gpu.cu), which must not throw (py1):
// void free_step3(DeviceData &gpu)
// {
//     CUDA_CHECK(cudaFree(gpu.d_tasks));
//     CUDA_CHECK(cudaFree(gpu.d_task_count));
//     CUDA_CHECK(cudaFree(gpu.d_select_temp));
//     delete[] gpu.h_task_count;
// }

void print_step3_screening(const DeviceData &gpu)
{
    static const char *names[NPAIR_CLASSES] = {"ss", "ps", "pp", "ds", "dp", "dd"};
    long long all = 0, kept = 0;
    char per_class[256] = "";
    int len = 0;
    for (int c = 0; c < NPAIR_CLASSES; ++c) {
        const int n = class_tasks(gpu, c);
        all += n;
        kept += gpu.h_task_count[c];
        if (n > 0)
            len += snprintf(per_class + len, sizeof(per_class) - len, " %s %.1f%%", names[c],
                            100.0 * (n - gpu.h_task_count[c]) / n);
    }
    printf("step 3 screening (tau %.0e): kept %lld of %lld (pair, grid block) tasks, %.1f%% skipped;%s\n",
           DENSITY_SCREEN_TAU, kept, all, all ? 100.0 * (all - kept) / all : 0.0, per_class);
}

// Launches the instance of class (LA, LB) over its range of d_pairs.
// v2g: over the class's surviving tasks, one CUDA block each.
template <int LA, int LB>
static void launch_class(const DeviceData &gpu)
{
    const int c = pair_class(LA, LB);
    const int first = gpu.class_offset[c];
    // const int npairs = gpu.class_offset[pair_class(LA, LB) + 1] - first;  // v2f
    // // A launch with gridDim.y = 0 is an error; with no surviving pairs at all G stays zero.
    // if (npairs == 0)
    //     return;
    const int ntasks = gpu.h_task_count[c];
    // A launch with gridDim.x = 0 is an error; with no surviving tasks G stays zero.
    if (ntasks == 0)
        return;
    const int nblocks = grid_blocks(gpu.ngrid);
    // "grid" means the quadrature points here, so the launch shape is blocks x threads.
    const dim3 threads(GRID_POINTS_PER_BLOCK);
    // v2f: one block per (grid block, pair)
    // const dim3 blocks((gpu.ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK,
    //                   std::min(npairs, MAX_GRID_DIM_Y));
    // contract_potential_kernel<LA, LB><<<blocks, threads>>>(gpu.d_shells, gpu.nshells, gpu.d_pairs + first, npairs,
    //                                                        gpu.d_prims, gpu.d_hermite_E, gpu.d_grid,
    //                                                        gpu.ngrid, gpu.nao, gpu.d_F, gpu.d_Fmax, gpu.d_G);
    const dim3 blocks(ntasks);
    contract_potential_kernel<LA, LB><<<blocks, threads>>>(gpu.d_shells, gpu.d_pairs + first, gpu.d_prims,
                                                           gpu.d_hermite_E, gpu.d_grid, gpu.ngrid, gpu.nao,
                                                           gpu.d_F, gpu.d_tasks + (size_t)first * nblocks,
                                                           nblocks, gpu.d_G);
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

    // v2g: collect each class's surviving tasks, then bring the counts to the
    // host (one small copy) to size the launches.
    CUDA_CHECK(cudaMemset(gpu.d_task_count, 0, NPAIR_CLASSES * sizeof(int)));
    for (int c = 0; c < NPAIR_CLASSES; ++c) {
        if (class_tasks(gpu, c) == 0)
            continue;
        size_t temp_bytes = gpu.select_temp_bytes;
        select_tasks(gpu, c, gpu.d_select_temp, temp_bytes);
    }
    CUDA_CHECK(cudaMemcpy(gpu.h_task_count, gpu.d_task_count, NPAIR_CLASSES * sizeof(int), cudaMemcpyDeviceToHost));

    // Idea 5: one launch per class. All add into the same G with atomicAdd,
    // so their order does not matter.
    launch_class<0, 0>(gpu);
    launch_class<1, 0>(gpu);
    launch_class<1, 1>(gpu);
    launch_class<2, 0>(gpu);
    launch_class<2, 1>(gpu);
    launch_class<2, 2>(gpu);
}
