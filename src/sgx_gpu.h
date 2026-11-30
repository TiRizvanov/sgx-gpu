// What sgx_gpu.cu and contract_potential.cu share: the error check, the
// device data and the step 3 entry point.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "common.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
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
struct DeviceData {
    int nao;
    int ngrid;
    int nshells;
    int npairs;
    // int npairs_ss;  // as1
    // int npairs_ps;
    int class_offset[NPAIR_CLASSES + 1];  // d_pairs is ordered by class (idea 5), as PairData::pairs
    Shell *d_shells;
    double *d_exponents;
    double *d_coefficients;
    // ShellPair *d_pairs;  // v1: every shell pair
    ShellPair *d_pairs;     // surviving shell pairs (make_pair_data)
    PrimPair *d_prims;      // their primitive pairs
    double *d_hermite_E;    // E tables of the primitive pairs
    double *d_grid;     // ngrid x 4: x, y, z, weight
    double *d_density;  // nao x nao
    double *d_X;        // ngrid x nao
    double *d_F;        // ngrid x nao
    double *d_G;        // ngrid x nao
    double *d_K;        // nao x nao
    // Ideas 2 and 3 (docs/optimization_ideas.md): screening input, written by
    // step 2 in every K build (scale_rows_fmax_kernel in sgx_gpu.cu).
    //   d_Fmax[b * nshells + s] = max |F[g][mu]| over the grid points g of grid
    //   block b (points b * GRID_POINTS_PER_BLOCK onward, the points that
    //   blockIdx.x = b handles in step 3) and the functions mu of shell s.
    // A step 3 block can skip pair (i, j) when
    //   bound_ij * max(d_Fmax[b * nshells + i], d_Fmax[b * nshells + j]) < tau;
    // the test gives the same answer for every thread of the block.
    int *d_ao_shell;    // nao: the shell of each basis function
    double *d_Fmax;     // grid_blocks(ngrid) x nshells
    // Proposal step v4 (compaction, contract_potential.cu): the step 3 tasks
    // that pass the idea 2 test, task = p * grid_blocks(ngrid) + b for pair p
    // of a class (counted from the class's first pair) on grid block b. Class
    // c's tasks start at d_tasks + class_offset[c] * grid_blocks(ngrid).
    int *d_tasks;              // npairs * grid_blocks(ngrid)
    int *d_task_count;         // NPAIR_CLASSES, surviving tasks per class
    int *h_task_count;         // host copy, refreshed by every contract_potential call
    void *d_select_temp;       // CUB scratch for cub::DeviceSelect::If
    size_t select_temp_bytes;
};

// Step 3 (contract_potential.cu): G[g][nu] = sum_sigma A_{nu sigma}(r_g) F[g][sigma].
// gpu.d_G is zero on entry.
void contract_potential(const DeviceData &gpu);

// Proposal step v4 (contract_potential.cu): allocate d_tasks, the counts and
// CUB's scratch once per system (after class_offset and the sizes are set),
// free them, and print the tasks kept by the last contract_potential call.
void setup_step3(DeviceData &gpu);
void free_step3(DeviceData &gpu);
void print_step3_screening(const DeviceData &gpu);
