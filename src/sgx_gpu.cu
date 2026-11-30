// GPU pipeline: memory, steps 1, 2 and 4, and one timed K build. Step 3 is in
// contract_potential.cu. Until py1 this file also held the sgx_gpu driver
// (main and check_fmax, now in sgx_gpu_main.cu); without them, libsgx_gpu.so
// (sgx_lib.cu) links the same pipeline.

#include "sgx_gpu.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "basis.h"

// CUBLAS_CHECK moved to sgx_gpu.h (py1).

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
// the maximum of its shell. Step 3 then still computes the pairs (i, i) of
// that shell, but max(Fmax_i, Fmax_j) is fmax, which passes over a NaN, so a
// pair (i, j) with i != j can be skipped. (Up to py2 this comment said a broken
// F could never make step 3 skip work.)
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

// Threads per side of a symmetrize_kernel block: dim3 tiles of K, as for the
// matrices in the homeworks.
constexpr int SYMMETRIZE_TILE = 16;

// K = (K + K^T) / 2 in place, the same expression as symmetrize() in
// harness.cpp. The thread of element (i, j) below the diagonal writes both
// (i, j) and (j, i), so every element has one writer. py1 moved this from the
// host to the end of step 4, so that a K built for Python can stay on the GPU.
// The read of (j, i) is not coalesced, but K is only nao x nao.
__global__ void symmetrize_kernel(double *K, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= i)
        return;
    const double mean = 0.5 * (K[(size_t)i * n + j] + K[(size_t)j * n + i]);
    K[(size_t)i * n + j] = mean;
    K[(size_t)j * n + i] = mean;
}

// cudaMalloc of count elements. d_values is set only once the allocation has
// succeeded, so its owner never holds a pointer that cudaFree does not know.
template <typename T>
static void device_alloc(T *&d_values, size_t count)
{
    T *d_new = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_new, count * sizeof(T)));
    d_values = d_new;
}

// static T *to_device(const std::vector<T> &h_values)  // v2f: returned the pointer, lost on a failed copy
// Allocates d_values and copies h_values into it; d_values belongs to its
// owner before the copy starts, so a failed copy leaks nothing.
template <typename T>
static void to_device(const std::vector<T> &h_values, T *&d_values)
{
    device_alloc(d_values, h_values.size());
    CUDA_CHECK(cudaMemcpy(d_values, h_values.data(), h_values.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// Copies basis, grid and shell pairs to the GPU and allocates the work
// arrays. Done once per system: in an SCF calculation only the density
// matrix changes between K builds.
// static DeviceData upload_system(const System &sys, const std::vector<ShellPair> &pairs)  // v1
// static DeviceData upload_system(const System &sys, const PairData &pair_data)  // v2f
void upload_system(const System &sys, const PairData &pair_data, DeviceData &gpu)
{
    // DeviceData gpu;  // v2f: a local, returned when complete
    gpu.nao = sys.nao;
    gpu.ngrid = sys.ngrid;
    gpu.nshells = (int)sys.shells.size();
    // gpu.npairs = (int)pairs.size();  // v1
    gpu.npairs = (int)pair_data.pairs.size();
    // gpu.npairs_ss = (int)pair_data.n_ss;  // as1
    // gpu.npairs_ps = (int)pair_data.n_ps;
    std::copy(pair_data.class_offset, pair_data.class_offset + NPAIR_CLASSES + 1, gpu.class_offset);
    // gpu.d_shells = to_device(sys.shells);  // v2f, and likewise for every array below
    to_device(sys.shells, gpu.d_shells);
    // Not read by the idea 1 kernel (it uses d_prims and d_hermite_E); kept so
    // the commented-out v1 kernel call in contract_potential.cu can be restored.
    to_device(sys.exponents, gpu.d_exponents);
    to_device(sys.coefficients, gpu.d_coefficients);
    // gpu.d_pairs = to_device(pairs);  // v1
    to_device(pair_data.pairs, gpu.d_pairs);
    to_device(pair_data.prims, gpu.d_prims);
    to_device(pair_data.hermite_E, gpu.d_hermite_E);
    to_device(sys.grid, gpu.d_grid);

    // Ideas 2 and 3: the shell of every basis function, for d_Fmax.
    std::vector<int> h_ao_shell(gpu.nao, -1);
    for (int s = 0; s < gpu.nshells; ++s)
        for (int k = 0; k < ncart(sys.shells[s].l); ++k)
            h_ao_shell[sys.shells[s].ao_offset + k] = s;
    // if (std::find(h_ao_shell.begin(), h_ao_shell.end(), -1) != h_ao_shell.end()) {  // v2f
    //     fprintf(stderr, "Error: the shells do not cover all %d basis functions\n", gpu.nao);
    //     exit(EXIT_FAILURE);
    // }
    if (std::find(h_ao_shell.begin(), h_ao_shell.end(), -1) != h_ao_shell.end())
        throw std::runtime_error("the shells do not cover all " + std::to_string(gpu.nao) + " basis functions");
    // gpu.d_ao_shell = to_device(h_ao_shell);  // v2f
    // CUDA_CHECK(cudaMalloc((void **)&gpu.d_Fmax, (size_t)grid_blocks(gpu.ngrid) * gpu.nshells * sizeof(double)));
    to_device(h_ao_shell, gpu.d_ao_shell);
    device_alloc(gpu.d_Fmax, (size_t)grid_blocks(gpu.ngrid) * gpu.nshells);

    // v2f:
    // const size_t grid_bytes = (size_t)gpu.ngrid * gpu.nao * sizeof(double);
    // const size_t k_bytes = (size_t)gpu.nao * gpu.nao * sizeof(double);
    // CUDA_CHECK(cudaMalloc((void **)&gpu.d_density, k_bytes));
    // CUDA_CHECK(cudaMalloc((void **)&gpu.d_X, grid_bytes));
    // CUDA_CHECK(cudaMalloc((void **)&gpu.d_F, grid_bytes));
    // CUDA_CHECK(cudaMalloc((void **)&gpu.d_G, grid_bytes));
    // CUDA_CHECK(cudaMalloc((void **)&gpu.d_K, k_bytes));
    // return gpu;
    const size_t grid_elements = (size_t)gpu.ngrid * gpu.nao;
    const size_t k_elements = (size_t)gpu.nao * gpu.nao;
    device_alloc(gpu.d_density, k_elements);
    device_alloc(gpu.d_X, grid_elements);
    device_alloc(gpu.d_F, grid_elements);
    device_alloc(gpu.d_G, grid_elements);
    device_alloc(gpu.d_K, k_elements);
    setup_step3(gpu);  // proposal step v4: task list and CUB scratch
}

// v2f:
// static void free_device(DeviceData &gpu)
// {
//     CUDA_CHECK(cudaFree(gpu.d_shells));
//     ... and the same for each array in d_arrays below
// }
cudaError_t free_device(DeviceData &gpu) noexcept
{
    void *d_arrays[] = {gpu.d_shells, gpu.d_exponents, gpu.d_coefficients, gpu.d_pairs, gpu.d_prims,
                        gpu.d_hermite_E, gpu.d_grid, gpu.d_density, gpu.d_X, gpu.d_F,
                        gpu.d_G, gpu.d_K, gpu.d_ao_shell, gpu.d_Fmax,
                        gpu.d_tasks, gpu.d_task_count, gpu.d_select_temp};  // the last 3: v2g
    cudaError_t first_error = cudaSuccess;
    // cudaFree(nullptr) does nothing, so a part-filled DeviceData is freed the same way.
    for (void *d_array : d_arrays) {
        const cudaError_t err = cudaFree(d_array);
        if (first_error == cudaSuccess)
            first_error = err;
    }
    // v2g's free_step3, folded in here because free_device must not throw (py1).
    delete[] gpu.h_task_count;
    gpu = DeviceData();
    return first_error;
}

// A CUDA event that is destroyed on every way out of its scope (py1): a K
// build can now throw back into Python, and must not leak its events there.
class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { report_cleanup_error(cudaEventDestroy(event_), "cudaEventDestroy"); }
    CudaEvent(const CudaEvent &) = delete;
    CudaEvent &operator=(const CudaEvent &) = delete;
    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

// static double elapsed_ms(cudaEvent_t from, cudaEvent_t to)  // v2f
static double elapsed_ms(const CudaEvent &from, const CudaEvent &to)
{
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, from.get(), to.get()));
    return ms;
}

// Step 1 on its own since py2, so the Python library can run it once.
void eval_basis(const DeviceData &gpu)
{
    eval_basis_kernel<<<(gpu.ngrid + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(
        gpu.d_shells, gpu.nshells, gpu.d_exponents, gpu.d_coefficients, gpu.d_grid, gpu.ngrid, gpu.nao, gpu.d_X);
    CUDA_CHECK(cudaGetLastError());
}

// One K build: upload P, steps 1 to 4, download K. Timed with CUDA events.
// v2f symmetrized K on the host after the timed region; py1 does it on the
// GPU at the end of step 4 (symmetrize_kernel), as sgx_cpu does in its step 4.
// v2f:
// static StepTimes sgx_gpu(const System &sys, DeviceData &gpu, cublasHandle_t cublas, std::vector<double> &h_K)
// StepTimes build_k(const DeviceData &gpu, cublasHandle_t cublas, const double *density, double *k)  // py1
StepTimes build_k(const DeviceData &gpu, cublasHandle_t cublas, const double *density, double *k,
                  BasisValues basis)
{
    const int nao = gpu.nao;
    const int ngrid = gpu.ngrid;
    const size_t grid_elements = (size_t)ngrid * nao;
    const size_t k_bytes = (size_t)nao * nao * sizeof(double);
    const double one = 1.0;
    const double zero = 0.0;

    // start, after upload, after steps 1 to 4, after download
    // cudaEvent_t events[7];  // v2f: created and destroyed by hand
    CudaEvent events[7];

    CUDA_CHECK(cudaEventRecord(events[0].get()));
    // CUDA_CHECK(cudaMemcpy(gpu.d_density, sys.density.data(), k_bytes, cudaMemcpyHostToDevice));  // v2f
    CUDA_CHECK(cudaMemcpy(gpu.d_density, density, k_bytes, cudaMemcpyDefault));
    CUDA_CHECK(cudaEventRecord(events[1].get()));

    // Step 1
    // eval_basis_kernel<<<(ngrid + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(  // py1
    //     gpu.d_shells, gpu.nshells, gpu.d_exponents, gpu.d_coefficients, gpu.d_grid, ngrid, nao, gpu.d_X);
    // CUDA_CHECK(cudaGetLastError());
    if (basis == BasisValues::evaluate)
        eval_basis(gpu);
    CUDA_CHECK(cudaEventRecord(events[2].get()));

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
    CUDA_CHECK(cudaEventRecord(events[3].get()));

    // Step 3
    CUDA_CHECK(cudaMemset(gpu.d_G, 0, grid_elements * sizeof(double)));
    contract_potential(gpu);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(events[4].get()));

    // Step 4: row-major K = X^T G is the column-major product K^T = G^T X,
    // where G^T is the column-major view of the G buffer and X comes from the
    // X buffer with a transpose.
    CUBLAS_CHECK(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, nao, nao, ngrid, &one, gpu.d_G, nao, gpu.d_X,
                            nao, &zero, gpu.d_K, nao));
    const int ntiles = (nao + SYMMETRIZE_TILE - 1) / SYMMETRIZE_TILE;
    const dim3 tile(SYMMETRIZE_TILE, SYMMETRIZE_TILE);
    const dim3 tiles(ntiles, ntiles);
    symmetrize_kernel<<<tiles, tile>>>(gpu.d_K, nao);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(events[5].get()));

    // h_K.resize((size_t)nao * nao);  // v2f
    // CUDA_CHECK(cudaMemcpy(h_K.data(), gpu.d_K, k_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(k, gpu.d_K, k_bytes, cudaMemcpyDefault));
    CUDA_CHECK(cudaEventRecord(events[6].get()));
    // A copy into device memory does not block the host; this wait covers both kinds of k.
    CUDA_CHECK(cudaEventSynchronize(events[6].get()));
    // symmetrize(h_K, nao);  // v2f, now symmetrize_kernel in step 4

    StepTimes times;
    times.upload = elapsed_ms(events[0], events[1]);
    times.eval_basis = elapsed_ms(events[1], events[2]);
    times.apply_density = elapsed_ms(events[2], events[3]);
    times.contract_potential = elapsed_ms(events[3], events[4]);
    times.build_k = elapsed_ms(events[4], events[5]);
    times.download = elapsed_ms(events[5], events[6]);
    times.total = elapsed_ms(events[0], events[6]);
    // for (cudaEvent_t &event : events)  // v2f; CudaEvent destroys its event
    //     CUDA_CHECK(cudaEventDestroy(event));
    return times;
}
