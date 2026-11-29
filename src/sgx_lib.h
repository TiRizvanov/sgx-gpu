// C API of libsgx_gpu.so (make libsgx_gpu.so), for the ctypes wrapper
// python/sgx_gpu.py. A context holds one molecule's basis and grid on the GPU,
// with the work arrays of docs/problem.md (X, F and G: ngrid x nao doubles
// each), and builds K for one density matrix at a time.
//
// Every int function returns 0 on success and -1 on failure; sgx_last_error
// then tells why. A context may be used by one thread at a time.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SgxContext SgxContext;

// Milliseconds per step of one K build (StepTimes in harness.h).
typedef struct SgxTimes {
    double upload;              // density matrix to the GPU
    double eval_basis;          // step 1: X
    double apply_density;       // step 2: F
    double contract_potential;  // step 3: G
    double build_k;             // step 4: K, symmetrized
    double download;            // K back
    double total;
} SgxTimes;

// Creates a context on the current CUDA device and stores it in *context; the
// caller frees it with sgx_destroy. The basis is Cartesian, as in
// data/<system>/basis.txt (docs/problem.md):
//   shells        nshells x 3 ints, one row per shell: l (0, 1 or 2), nprim, ao_offset
//   centers       nshells x 3 doubles, bohr
//   exponents     nprim_total doubles: the primitives of shell 0, then shell 1, ...
//   coefficients  nprim_total doubles in the same order, normalization included
//   grid          ngrid x 4 doubles: x, y, z (bohr), weight
// The shells must cover each of the nao basis functions exactly once. All
// arrays are row-major host memory and are copied, so the caller may free
// them on return.
int sgx_create(int nao, int nshells, const int *shells, const double *centers, int nprim_total,
               const double *exponents, const double *coefficients, int ngrid, const double *grid,
               SgxContext **context);

// k = K of density, symmetrized. Both are nao x nao, row-major, and each may
// be host or device memory; nao must be the context's. times may be NULL.
// The basis values X are computed once, by sgx_create (py2, idea 6).
int sgx_build_k(SgxContext *context, int nao, const double *density, double *k, SgxTimes *times);

// *fraction = the share of (grid block, shell pair) tasks that step 3 of the
// last sgx_build_k skipped (density screening, docs/optimization_ideas.md
// ideas 2 and 3). A diagnostic, outside any timed region: it copies the
// screening input to the host and repeats the kernel's test there.
int sgx_skipped_fraction(const SgxContext *context, double *fraction);

// Frees the context and its GPU memory. NULL is allowed.
void sgx_destroy(SgxContext *context);

// Why the last failed call in this thread failed. The string stays valid
// until the next failure in this thread.
const char *sgx_last_error(void);

#ifdef __cplusplus
}
#endif
