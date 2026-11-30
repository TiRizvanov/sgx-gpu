// What the GPU files share: the error checks, the device data, the K build
// pipeline (sgx_gpu.cu) and the step 3 entry point (contract_potential.cu).
// Two programs run the pipeline: the sgx_gpu driver (sgx_gpu_main.cu) and the
// Python library libsgx_gpu.so (sgx_lib.cu).
#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

#include "common.h"
#include "harness.h"
#include "system.h"

// v1 to v2f printed the error and called exit(EXIT_FAILURE). py1 throws
// instead: inside Python (sgx_lib.cu) a failed call then becomes a Python
// exception rather than the end of the interpreter, and the sgx_gpu driver
// catches it in main, prints the same message and exits with status 1.
[[noreturn]] inline void throw_gpu_error(const char *api, const char *file, int line, const std::string &what)
{
    throw std::runtime_error(std::string(api) + " error at " + file + ":" + std::to_string(line) + ": " + what);
}

// v2f body of CUDA_CHECK, after cudaError_t err = (call);
//         if (err != cudaSuccess) {
//             fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,
//                     cudaGetErrorString(err));
//             exit(EXIT_FAILURE);
//         }
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) \
            throw_gpu_error("CUDA", __FILE__, __LINE__, cudaGetErrorString(err)); \
    } while (0)

// The check for cleanup paths (destructors, free_device), which must not
// throw: prints the error and goes on. cudaErrorCudartUnloading is left out,
// since it only says that the process is already ending.
inline void report_cleanup_error(cudaError_t err, const char *what) noexcept
{
    if (err != cudaSuccess && err != cudaErrorCudartUnloading)
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
}

// Moved here from sgx_gpu.cu (py1): sgx_lib.cu creates cuBLAS handles too.
// v2f body, after cublasStatus_t status = (call);
//         if (status != CUBLAS_STATUS_SUCCESS) {
//             fprintf(stderr, "cuBLAS error at %s:%d: status %d\n", __FILE__, __LINE__,
//                     (int)status);
//             exit(EXIT_FAILURE);
//         }
#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = (call); \
        if (status != CUBLAS_STATUS_SUCCESS) \
            throw_gpu_error("cuBLAS", __FILE__, __LINE__, "status " + std::to_string((int)status)); \
    } while (0)

// Grid points per block of step 3 (blockIdx.x picks GRID_POINTS_PER_BLOCK
// consecutive grid points). Step 2 computes d_Fmax over the same blocks, so
// the screening of ideas 2 and 3 tests exactly the points a step 3 block
// handles. Moved here from contract_potential.cu so the two cannot differ.
constexpr int GRID_POINTS_PER_BLOCK = 128;

// Number of grid blocks: rows of d_Fmax, and gridDim.x of step 3.
inline int grid_blocks(int ngrid) { return (ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK; }

// Device copies of the inputs and the work arrays (d_ = device memory, as in
// the homeworks); arrays are row-major like their host counterparts.
// Arrays start null (py1), so a DeviceData that upload_system filled only in
// part can still be released with free_device.
struct DeviceData {
    int nao = 0;
    int ngrid = 0;
    int nshells = 0;
    int npairs = 0;
    // int npairs_ss;  // as1
    // int npairs_ps;
    int class_offset[NPAIR_CLASSES + 1] = {};  // d_pairs is ordered by class (idea 5), as PairData::pairs
    Shell *d_shells = nullptr;
    double *d_exponents = nullptr;
    double *d_coefficients = nullptr;
    // ShellPair *d_pairs;  // v1: every shell pair
    ShellPair *d_pairs = nullptr;     // surviving shell pairs (make_pair_data)
    PrimPair *d_prims = nullptr;      // their primitive pairs
    double *d_hermite_E = nullptr;    // E tables of the primitive pairs
    double *d_grid = nullptr;     // ngrid x 4: x, y, z, weight
    double *d_density = nullptr;  // nao x nao
    double *d_X = nullptr;        // ngrid x nao
    double *d_F = nullptr;        // ngrid x nao
    double *d_G = nullptr;        // ngrid x nao
    double *d_K = nullptr;        // nao x nao
    // Ideas 2 and 3 (docs/optimization_ideas.md): screening input, written by
    // step 2 in every K build (scale_rows_fmax_kernel in sgx_gpu.cu).
    //   d_Fmax[b * nshells + s] = max |F[g][mu]| over the grid points g of grid
    //   block b (points b * GRID_POINTS_PER_BLOCK onward, the points that
    //   blockIdx.x = b handles in step 3) and the functions mu of shell s.
    // A step 3 block can skip pair (i, j) when
    //   bound_ij * max(d_Fmax[b * nshells + i], d_Fmax[b * nshells + j]) < tau;
    // the test gives the same answer for every thread of the block.
    int *d_ao_shell = nullptr;    // nao: the shell of each basis function
    double *d_Fmax = nullptr;     // grid_blocks(ngrid) x nshells
    // Proposal step v4 (compaction, contract_potential.cu): the step 3 tasks
    // that pass the idea 2 test, task = p * grid_blocks(ngrid) + b for pair p
    // of a class (counted from the class's first pair) on grid block b. Class
    // c's tasks start at d_tasks + class_offset[c] * grid_blocks(ngrid).
    int *d_tasks = nullptr;              // npairs * grid_blocks(ngrid)
    int *d_task_count = nullptr;         // NPAIR_CLASSES, surviving tasks per class
    int *h_task_count = nullptr;         // host copy, refreshed by every contract_potential call
    void *d_select_temp = nullptr;       // CUB scratch for cub::DeviceSelect::If
    size_t select_temp_bytes = 0;
};

// Copies basis, grid and pair data to the GPU and allocates the work arrays,
// into gpu, which must be empty. If a call fails part-way it throws, and gpu
// holds what was allocated so far for free_device to release.
void upload_system(const System &sys, const PairData &pair_data, DeviceData &gpu);

// Frees every array of gpu and empties it. Does not throw, so that it can run
// on cleanup paths: returns the first error, or cudaSuccess.
cudaError_t free_device(DeviceData &gpu) noexcept;

// Step 1: gpu.d_X[g][mu] = phi_mu(r_g).
void eval_basis(const DeviceData &gpu);

// Whether a K build runs step 1 or reuses gpu.d_X. X depends on the basis and
// the grid only (idea 6): the Python library evaluates it once per context
// (py2), while the sgx_gpu driver times it in every build, as up to py1, so
// that its RESULT lines stay comparable.
enum class BasisValues { evaluate, reuse };

// One K build, timed with CUDA events: upload the density, steps 1 (unless
// basis is reuse, after an eval_basis) to 4, K symmetrized, download K.
// density and k are nao x nao, row-major, in host or device memory: both
// copies use cudaMemcpyDefault, which tells the two apart by the pointer
// (unified virtual addressing).
// StepTimes build_k(const DeviceData &gpu, cublasHandle_t cublas, const double *density, double *k);  // py1
StepTimes build_k(const DeviceData &gpu, cublasHandle_t cublas, const double *density, double *k,
                  BasisValues basis);

// Step 3 (contract_potential.cu): G[g][nu] = sum_sigma A_{nu sigma}(r_g) F[g][sigma].
// gpu.d_G is zero on entry.
void contract_potential(const DeviceData &gpu);

// Proposal step v4 (contract_potential.cu): allocate d_tasks, the counts and
// CUB's scratch once per system (after class_offset and the sizes are set; on
// a failure part-way free_device releases what was allocated), and print the
// tasks kept by the last contract_potential call. free_device frees them.
void setup_step3(DeviceData &gpu);
// void free_step3(DeviceData &gpu);  // v2g, folded into free_device, which must not throw
void print_step3_screening(const DeviceData &gpu);
