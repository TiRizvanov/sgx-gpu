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

// Device copies of the inputs and the work arrays (d_ = device memory, as in
// the homeworks); arrays are row-major like their host counterparts.
struct DeviceData {
    int nao;
    int ngrid;
    int nshells;
    int npairs;
    int npairs_ss;  // d_pairs is ordered by class (idea 5): the first npairs_ss are ss,
    int npairs_ps;  // the next npairs_ps are ps, the rest use the general kernel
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
};

// Step 3 (contract_potential.cu): G[g][nu] = sum_sigma A_{nu sigma}(r_g) F[g][sigma].
// gpu.d_G is zero on entry.
void contract_potential(const DeviceData &gpu);
