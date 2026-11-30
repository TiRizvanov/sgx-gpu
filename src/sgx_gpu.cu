// GPU pipeline and driver. Steps 1, 2 and 4 are here; step 3 is in
// contract_potential.cu.
// Usage: sgx_gpu <system dir> [--repeat N] [--tol X]
// Run it on a GPU node, e.g. srun --gres=gpu:1 ./sgx_gpu data/water16_631gs

#include "sgx_gpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include <cublas_v2.h>

#include "basis.h"
#include "harness.h"
#include "system.h"

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = (call); \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: status %d\n", __FILE__, __LINE__, \
                    (int)status); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

constexpr int THREADS_PER_BLOCK = 256;

// Step 1: X[g][mu] = phi_mu(r_g), one thread per grid point.
__global__ void eval_basis_kernel(const Shell *shells, int nshells, const double *exponents,
                                  const double *coefficients, const double *grid, int ngrid,
                                  int nao, double *X)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngrid)
        return;

    const double r[3] = {grid[4 * (size_t)g], grid[4 * (size_t)g + 1], grid[4 * (size_t)g + 2]};
    for (int s = 0; s < nshells; ++s)
        eval_shell(shells[s], exponents, coefficients, r, &X[(size_t)g * nao + shells[s].ao_offset]);
}

// Step 2, second half: F[g][sigma] *= w_g, one thread per element.
__global__ void scale_rows_kernel(double *F, const double *grid, int ngrid, int nao)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)ngrid * nao)
        return;
    F[idx] *= grid[4 * (idx / nao) + 3];
}

// Threads per block of scale_rows_fmax_kernel: one per column of F, rounded up
// to whole warps, at most this many (wider F is covered by a column loop).
// 512 keeps at least 4 blocks resident per SM; the kernel needs few registers.
constexpr int FMAX_MAX_THREADS = 512;

// Step 2, second half, fused with the screening input of ideas 2 and 3
// (docs/optimization_ideas.md): replaces scale_rows_kernel.
//   F[g][mu] *= w_g, then
//   Fmax[b][s] = max |F[g][mu]| over the points g of grid block b and the
//                functions mu of shell s (layout: DeviceData::d_Fmax).
// The scaling pass already reads and writes all of F, so taking the maximum
// on the way costs no extra memory traffic.
//
// One CUDA block per grid block (blockIdx.x = b, as in step 3); thread t owns
// columns t, t + blockDim.x, ... and walks down the block's rows:
// - neighboring threads touch neighboring doubles of the same row, so every
//   load and store of F is coalesced;
// - each thread reads F, multiplies and stores, then keeps the running
//   maximum in a register; no shared-memory reduction is needed per column;
// - w_g is the same address for the whole block in each row, so its load is a
//   broadcast through the read-only cache;
// - the row loop is unrolled so several independent loads are in flight per
//   thread (memory-level parallelism hides DRAM latency);
// - no integer division per element (scale_rows_kernel divides idx by nao).
// The per-shell maximum over a shell's 1 to 6 columns is one atomicMax per
// column on the block's own row of Fmax. |F| >= 0, and for non-negative
// doubles the IEEE bit pattern read as an unsigned integer orders exactly like
// the value, so a 64-bit integer max is an exact floating-point max (the
// hardware has no atomicMax for double). A NaN in F (bits above +inf) wins
// the maximum, so a broken F can never make step 3 skip work.
__global__ void __launch_bounds__(FMAX_MAX_THREADS)
    scale_rows_fmax_kernel(double *__restrict__ F, const double *__restrict__ grid, int ngrid, int nao,
                           const int *__restrict__ ao_shell, int nshells, double *__restrict__ Fmax)
{
    const int g_begin = blockIdx.x * GRID_POINTS_PER_BLOCK;
    const int g_end = min(g_begin + GRID_POINTS_PER_BLOCK, ngrid);
    unsigned long long *fmax_row = reinterpret_cast<unsigned long long *>(Fmax) + (size_t)blockIdx.x * nshells;

    // The block owns row b of Fmax: start it at +0.0 (all bits zero). The
    // barrier orders these stores before the block's atomics.
    for (int s = threadIdx.x; s < nshells; s += blockDim.x)
        fmax_row[s] = 0ull;
    __syncthreads();

    for (int mu = threadIdx.x; mu < nao; mu += blockDim.x) {
        double *f = F + (size_t)g_begin * nao + mu;
        unsigned long long m = 0ull;
#pragma unroll 8
        for (int g = g_begin; g < g_end; ++g) {
            const double v = *f * __ldg(&grid[4 * (size_t)g + 3]);
            *f = v;
            const unsigned long long bits = (unsigned long long)__double_as_longlong(fabs(v));
            m = bits > m ? bits : m;
            f += nao;
        }
        atomicMax(&fmax_row[ao_shell[mu]], m);
    }
}

template <typename T>
static T *to_device(const std::vector<T> &h_values)
{
    T *d_values = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_values, h_values.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d_values, h_values.data(), h_values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d_values;
}

// Copies basis, grid and shell pairs to the GPU and allocates the work
// arrays. Done once per system: in an SCF calculation only the density
// matrix changes between K builds.
// static DeviceData upload_system(const System &sys, const std::vector<ShellPair> &pairs)  // v1
static DeviceData upload_system(const System &sys, const PairData &pair_data)
{
    DeviceData gpu;
    gpu.nao = sys.nao;
    gpu.ngrid = sys.ngrid;
    gpu.nshells = (int)sys.shells.size();
    // gpu.npairs = (int)pairs.size();  // v1
    gpu.npairs = (int)pair_data.pairs.size();
    // gpu.npairs_ss = (int)pair_data.n_ss;  // as1
    // gpu.npairs_ps = (int)pair_data.n_ps;
    std::copy(pair_data.class_offset, pair_data.class_offset + NPAIR_CLASSES + 1, gpu.class_offset);
    gpu.d_shells = to_device(sys.shells);
    // Not read by the idea 1 kernel (it uses d_prims and d_hermite_E); kept so
    // the commented-out v1 kernel call in contract_potential.cu can be restored.
    gpu.d_exponents = to_device(sys.exponents);
    gpu.d_coefficients = to_device(sys.coefficients);
    // gpu.d_pairs = to_device(pairs);  // v1
    gpu.d_pairs = to_device(pair_data.pairs);
    gpu.d_prims = to_device(pair_data.prims);
    gpu.d_hermite_E = to_device(pair_data.hermite_E);
    gpu.d_grid = to_device(sys.grid);

    // Ideas 2 and 3: the shell of every basis function, for d_Fmax.
    std::vector<int> h_ao_shell(gpu.nao, -1);
    for (int s = 0; s < gpu.nshells; ++s)
        for (int k = 0; k < ncart(sys.shells[s].l); ++k)
            h_ao_shell[sys.shells[s].ao_offset + k] = s;
    if (std::find(h_ao_shell.begin(), h_ao_shell.end(), -1) != h_ao_shell.end()) {
        fprintf(stderr, "Error: the shells do not cover all %d basis functions\n", gpu.nao);
        exit(EXIT_FAILURE);
    }
    gpu.d_ao_shell = to_device(h_ao_shell);
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_Fmax, (size_t)grid_blocks(gpu.ngrid) * gpu.nshells * sizeof(double)));

    const size_t grid_bytes = (size_t)gpu.ngrid * gpu.nao * sizeof(double);
    const size_t k_bytes = (size_t)gpu.nao * gpu.nao * sizeof(double);
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_density, k_bytes));
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_X, grid_bytes));
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_F, grid_bytes));
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_G, grid_bytes));
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_K, k_bytes));
    setup_step3(gpu);  // proposal step v4: task list and CUB scratch
    return gpu;
}

static void free_device(DeviceData &gpu)
{
    CUDA_CHECK(cudaFree(gpu.d_shells));
    CUDA_CHECK(cudaFree(gpu.d_exponents));
    CUDA_CHECK(cudaFree(gpu.d_coefficients));
    CUDA_CHECK(cudaFree(gpu.d_pairs));
    CUDA_CHECK(cudaFree(gpu.d_prims));
    CUDA_CHECK(cudaFree(gpu.d_hermite_E));
    CUDA_CHECK(cudaFree(gpu.d_grid));
    CUDA_CHECK(cudaFree(gpu.d_density));
    CUDA_CHECK(cudaFree(gpu.d_X));
    CUDA_CHECK(cudaFree(gpu.d_F));
    CUDA_CHECK(cudaFree(gpu.d_G));
    CUDA_CHECK(cudaFree(gpu.d_K));
    CUDA_CHECK(cudaFree(gpu.d_ao_shell));
    CUDA_CHECK(cudaFree(gpu.d_Fmax));
    free_step3(gpu);
}

static double elapsed_ms(cudaEvent_t from, cudaEvent_t to)
{
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, from, to));
    return ms;
}

// One K build: upload P, steps 1 to 4, download K. Timed with CUDA events.
// K is symmetrized on the host after the timed region.
static StepTimes sgx_gpu(const System &sys, DeviceData &gpu, cublasHandle_t cublas, std::vector<double> &h_K)
{
    const int nao = gpu.nao;
    const int ngrid = gpu.ngrid;
    const size_t grid_elements = (size_t)ngrid * nao;
    const size_t k_bytes = (size_t)nao * nao * sizeof(double);
    const double one = 1.0;
    const double zero = 0.0;

    // start, after upload, after steps 1 to 4, after download
    cudaEvent_t events[7];
    for (cudaEvent_t &event : events)
        CUDA_CHECK(cudaEventCreate(&event));

    CUDA_CHECK(cudaEventRecord(events[0]));
    CUDA_CHECK(cudaMemcpy(gpu.d_density, sys.density.data(), k_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(events[1]));

    // Step 1
    eval_basis_kernel<<<(ngrid + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(
        gpu.d_shells, gpu.nshells, gpu.d_exponents, gpu.d_coefficients, gpu.d_grid, ngrid, nao, gpu.d_X);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(events[2]));

    // Step 2: F = X P, then row g times w_g (and d_Fmax, ideas 2 and 3).
    // cuBLAS is column-major, and a row-major m x n array read as column-major
    // is its n x m transpose. So the row-major product F = X P is computed as
    // the column-major product F^T = P^T X^T of the same buffers.
    CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, nao, ngrid, nao, &one, gpu.d_density, nao,
                            gpu.d_X, nao, &zero, gpu.d_F, nao));
    // v2d: scaling only, one thread per element:
    // scale_rows_kernel<<<(grid_elements + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(
    //     gpu.d_F, gpu.d_grid, ngrid, nao);
    // Ideas 2 and 3: the same scaling, plus d_Fmax for step 3's screening.
    const int fmax_threads = std::min((nao + 31) / 32 * 32, FMAX_MAX_THREADS);
    scale_rows_fmax_kernel<<<grid_blocks(ngrid), fmax_threads>>>(gpu.d_F, gpu.d_grid, ngrid, nao,
                                                                 gpu.d_ao_shell, gpu.nshells, gpu.d_Fmax);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(events[3]));

    // Step 3
    CUDA_CHECK(cudaMemset(gpu.d_G, 0, grid_elements * sizeof(double)));
    contract_potential(gpu);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(events[4]));

    // Step 4: row-major K = X^T G is the column-major product K^T = G^T X,
    // where G^T is the column-major view of the G buffer and X comes from the
    // X buffer with a transpose.
    CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, nao, nao, ngrid, &one, gpu.d_G, nao, gpu.d_X,
                            nao, &zero, gpu.d_K, nao));
    CUDA_CHECK(cudaEventRecord(events[5]));

    h_K.resize((size_t)nao * nao);
    CUDA_CHECK(cudaMemcpy(h_K.data(), gpu.d_K, k_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(events[6]));
    CUDA_CHECK(cudaEventSynchronize(events[6]));
    symmetrize(h_K, nao);

    StepTimes times;
    times.upload = elapsed_ms(events[0], events[1]);
    times.eval_basis = elapsed_ms(events[1], events[2]);
    times.apply_density = elapsed_ms(events[2], events[3]);
    times.contract_potential = elapsed_ms(events[3], events[4]);
    times.build_k = elapsed_ms(events[4], events[5]);
    times.download = elapsed_ms(events[5], events[6]);
    times.total = elapsed_ms(events[0], events[6]);

    for (cudaEvent_t &event : events)
        CUDA_CHECK(cudaEventDestroy(event));
    return times;
}

// Ideas 2 and 3: checks d_Fmax against max |F| recomputed on the host from
// d_F, which step 2 leaves in place (steps 3 and 4 only read it). The test is
// exact equality: a maximum involves no rounding, and the kernel takes it of
// the very values it stores in F. Outside the timed region.
static bool check_fmax(const System &sys, const DeviceData &gpu, bool print_details)
{
    const int nao = gpu.nao;
    const int nshells = gpu.nshells;
    const int nblocks = grid_blocks(gpu.ngrid);
    std::vector<double> h_F((size_t)gpu.ngrid * nao);
    std::vector<double> h_Fmax((size_t)nblocks * nshells);
    CUDA_CHECK(cudaMemcpy(h_F.data(), gpu.d_F, h_F.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Fmax.data(), gpu.d_Fmax, h_Fmax.size() * sizeof(double), cudaMemcpyDeviceToHost));

    size_t mismatches = 0;
    double largest = 0.0;
    for (int b = 0; b < nblocks; ++b) {
        const int g_end = std::min((b + 1) * GRID_POINTS_PER_BLOCK, gpu.ngrid);
        for (int s = 0; s < nshells; ++s) {
            const Shell &shell = sys.shells[s];
            double m = 0.0;
            for (int g = b * GRID_POINTS_PER_BLOCK; g < g_end; ++g)
                for (int k = 0; k < ncart(shell.l); ++k)
                    m = std::max(m, std::fabs(h_F[(size_t)g * nao + shell.ao_offset + k]));
            if (h_Fmax[(size_t)b * nshells + s] != m)
                ++mismatches;
            largest = std::max(largest, m);
        }
    }
    const bool pass = mismatches == 0;
    if (print_details || !pass)
        printf("check d_Fmax (ideas 2 and 3): %d grid blocks x %d shells, %zu differ from max |F| on the host, "
               "largest %.3e  %s\n",
               nblocks, nshells, mismatches, largest, pass ? "PASS" : "FAIL");
    return pass;
}

int main(int argc, char **argv)
{
    Options opt = parse_options(argc, argv, 3);

    System sys;
    load_system(opt.dir, sys);
    // v1:
    // std::vector<ShellPair> pairs = make_shell_pairs((int)sys.shells.size());
    // print_system(sys, (int)pairs.size());
    // Idea 1: the pair data is built once per system, outside the timed K
    // builds (in an SCF it is reused by every iteration), so it counts as setup.
    const auto setup_start = std::chrono::steady_clock::now();
    PairData pair_data = make_pair_data(sys);
    const double pair_data_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_start).count();
    print_system(sys, (int)pair_data.all_shell_pairs);
    print_pair_data(pair_data);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // const auto setup_start = std::chrono::steady_clock::now();  // v1: started here
    // DeviceData gpu = upload_system(sys, pairs);  // v1
    const auto upload_start = std::chrono::steady_clock::now();
    DeviceData gpu = upload_system(sys, pair_data);
    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));
    // const double setup_ms =
    //     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_start).count();
    // printf("setup (upload basis and grid, allocate, cuBLAS handle): %.1f ms; X, F, G use 3 x %.1f MB\n",
    //        setup_ms, (double)sys.ngrid * sys.nao * sizeof(double) / 1e6);
    const double setup_ms =
        pair_data_ms +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - upload_start).count();
    printf("setup (pair data %.1f ms, upload basis and grid, allocate, cuBLAS handle): %.1f ms; "
           "X, F, G use 3 x %.1f MB\n",
           pair_data_ms, setup_ms, (double)sys.ngrid * sys.nao * sizeof(double) / 1e6);

    std::vector<double> h_K;
    std::vector<StepTimes> runs;
    bool fmax_pass = true;  // ideas 2 and 3
    for (int run = 0; run < opt.repeats; ++run) {
        runs.push_back(sgx_gpu(sys, gpu, cublas, h_K));
        // Check outside the timed region, before the next build overwrites h_K.
        if (!check_result(sys, h_K, opt.tolerance, false).pass) {
            fprintf(stderr, "Correctness check failed on run %d of %d\n", run + 1, opt.repeats);
            break;
        }
        if (run == 0)
            print_step3_screening(gpu);  // proposal step v4
        if (!check_fmax(sys, gpu, run == 0)) {
            fprintf(stderr, "d_Fmax check failed on run %d of %d\n", run + 1, opt.repeats);
            fmax_pass = false;
            break;
        }
    }

    StepTimes median = median_run(runs);
    print_times(median, (int)runs.size());
    CheckResult check = check_result(sys, h_K, opt.tolerance);
    // A wrong d_Fmax fails the run even though K itself is still right.
    check.pass = check.pass && fmax_pass;
    print_result_line(sys, median, check);

    CUBLAS_CHECK(cublasDestroy(cublas));
    free_device(gpu);
    return check.pass ? 0 : 1;
}
