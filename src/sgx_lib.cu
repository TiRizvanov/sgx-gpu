// libsgx_gpu.so: the C API of sgx_lib.h around the K build pipeline
// (sgx_gpu.cu, contract_potential.cu), for python/sgx_gpu.py (py1).
// No C++ exception leaves this file: each entry point catches it, keeps the
// message for sgx_last_error and returns -1.

#include "sgx_lib.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sgx_gpu.h"

// What an SgxContext owns: the System the drivers read from data/ (basis and
// grid only here, no density or reference K), its pair data, the device
// arrays and the cuBLAS handle, all on one CUDA device.
struct SgxContext {
    System sys;
    PairData pair_data;
    DeviceData gpu;
    cublasHandle_t cublas = nullptr;
    int device = 0;
    bool has_built_k = false;  // d_Fmax holds a K build's screening input

    SgxContext() = default;
    SgxContext(const SgxContext &) = delete;
    SgxContext &operator=(const SgxContext &) = delete;
    ~SgxContext()
    {
        if (cublas != nullptr && cublasDestroy(cublas) != CUBLAS_STATUS_SUCCESS)
            fprintf(stderr, "cuBLAS error in cublasDestroy\n");
        report_cleanup_error(free_device(gpu), "free_device");
    }
};

static thread_local std::string last_error;
static thread_local const char *last_error_text = "";

// Keeps the message for sgx_last_error. Copying it can fail for lack of
// memory, and nothing may throw on the way out of an extern "C" function.
static void set_last_error(const char *message) noexcept
{
    try {
        last_error = message;
        last_error_text = last_error.c_str();
    } catch (...) {
        last_error_text = "out of host memory while keeping the error message";
    }
}

// Runs body; turns an exception into -1 and its message.
template <typename Body>
static int guarded(Body body) noexcept
{
    try {
        body();
        return 0;
    } catch (const std::exception &e) {
        set_last_error(e.what());
    } catch (...) {
        set_last_error("unknown C++ exception");
    }
    return -1;
}

static void require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

// The basis arrays of sgx_create as the Shell list of a System, checked: the
// driver reads the same values from basis.txt (read_basis in system.cpp).
static void read_shells(int nao, int nshells, const int *shells, const double *centers, int nprim_total,
                        System &sys)
{
    std::vector<int> owner(nao, -1);
    int prim_offset = 0;
    for (int s = 0; s < nshells; ++s) {
        Shell sh;
        sh.l = shells[3 * s];
        sh.nprim = shells[3 * s + 1];
        sh.ao_offset = shells[3 * s + 2];
        const std::string name = "shell " + std::to_string(s);
        require(sh.l >= 0 && sh.l <= LMAX, name + ": l must be 0, 1 or 2");
        require(sh.nprim > 0 && sh.nprim <= nprim_total - prim_offset, name + ": nprim out of range");
        require(sh.ao_offset >= 0 && sh.ao_offset <= nao - ncart(sh.l), name + ": functions past nao");
        for (int k = 0; k < ncart(sh.l); ++k) {
            require(owner[sh.ao_offset + k] == -1,
                    "basis function " + std::to_string(sh.ao_offset + k) + " is in two shells");
            owner[sh.ao_offset + k] = s;
        }
        sh.prim_offset = prim_offset;
        prim_offset += sh.nprim;
        for (int d = 0; d < 3; ++d)
            sh.center[d] = centers[3 * s + d];
        sys.shells.push_back(sh);
    }
    require(prim_offset == nprim_total,
            "the shells have " + std::to_string(prim_offset) + " primitives, not nprim_total");
    require(std::find(owner.begin(), owner.end(), -1) == owner.end(), "the shells do not cover all nao functions");
}

extern "C" int sgx_create(int nao, int nshells, const int *shells, const double *centers, int nprim_total,
                          const double *exponents, const double *coefficients, int ngrid, const double *grid,
                          SgxContext **context)
{
    return guarded([&] {
        require(context != nullptr, "context is NULL");
        *context = nullptr;
        require(nao > 0 && nshells > 0 && nprim_total > 0 && ngrid > 0,
                "nao, nshells, nprim_total and ngrid must be positive");
        require(shells && centers && exponents && coefficients && grid, "an input array is NULL");

        auto owned = std::make_unique<SgxContext>();
        // sgx_build_k takes host and device pointers alike (cudaMemcpyDefault).
        int unified_addressing = 0;
        CUDA_CHECK(cudaGetDevice(&owned->device));
        CUDA_CHECK(cudaDeviceGetAttribute(&unified_addressing, cudaDevAttrUnifiedAddressing, owned->device));
        if (!unified_addressing)
            throw std::runtime_error("the GPU has no unified virtual addressing");

        System &sys = owned->sys;
        sys.nao = nao;
        sys.ngrid = ngrid;
        read_shells(nao, nshells, shells, centers, nprim_total, sys);
        sys.exponents.assign(exponents, exponents + nprim_total);
        sys.coefficients.assign(coefficients, coefficients + nprim_total);
        sys.grid.assign(grid, grid + (size_t)ngrid * 4);

        // As the driver: pair data once per system, then the upload.
        owned->pair_data = make_pair_data(sys);
        upload_system(sys, owned->pair_data, owned->gpu);
        CUBLAS_CHECK(cublasCreate(&owned->cublas));
        // Idea 6 (py2): X depends on the basis and the grid only, so every
        // sgx_build_k of the context reuses it. The wait reports a failed step 1 here.
        eval_basis(owned->gpu);
        CUDA_CHECK(cudaDeviceSynchronize());
        *context = owned.release();  // the caller owns it now, until sgx_destroy
    });
}

extern "C" int sgx_build_k(SgxContext *context, int nao, const double *density, double *k, SgxTimes *times)
{
    return guarded([&] {
        require(context != nullptr, "context is NULL");
        // Until this build is complete, d_Fmax belongs to no build sgx_skipped_fraction may report.
        context->has_built_k = false;
        require(nao == context->gpu.nao,
                "nao is " + std::to_string(nao) + ", the context has " + std::to_string(context->gpu.nao));
        require(density != nullptr && k != nullptr, "density or k is NULL");
        // Kernels on another device would read this context's arrays as foreign
        // addresses, an error that breaks CUDA for the whole process.
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        require(device == context->device, "the current CUDA device is " + std::to_string(device) +
                                               ", the context is on device " + std::to_string(context->device));
        // const StepTimes t = build_k(context->gpu, context->cublas, density, k);  // py1
        const StepTimes t = build_k(context->gpu, context->cublas, density, k, BasisValues::reuse);
        context->has_built_k = true;
        if (times != nullptr)
            *times = {t.upload, t.eval_basis, t.apply_density, t.contract_potential, t.build_k, t.download, t.total};
    });
}

// The test of contract_potential_kernel (ideas 2 and 3) for every grid block
// and shell pair, on the host, from the d_Fmax that the last build left.
// std::fmax, not std::max: the kernel's max(double, double) is fmax, which
// passes over a NaN.
static double skipped_fraction(const SgxContext &context)
{
    const DeviceData &gpu = context.gpu;
    const std::vector<ShellPair> &pairs = context.pair_data.pairs;
    const int nblocks = grid_blocks(gpu.ngrid);
    std::vector<double> h_Fmax((size_t)nblocks * gpu.nshells);
    CUDA_CHECK(cudaMemcpy(h_Fmax.data(), gpu.d_Fmax, h_Fmax.size() * sizeof(double), cudaMemcpyDeviceToHost));
    size_t skipped = 0;
    for (int b = 0; b < nblocks; ++b) {
        const double *block_fmax = &h_Fmax[(size_t)b * gpu.nshells];
        for (const ShellPair &pair : pairs)
            if (pair.bound * std::fmax(block_fmax[pair.i], block_fmax[pair.j]) <= DENSITY_SCREEN_TAU)
                ++skipped;
    }
    return pairs.empty() ? 0.0 : (double)skipped / ((double)nblocks * pairs.size());
}

extern "C" int sgx_skipped_fraction(const SgxContext *context, double *fraction)
{
    return guarded([&] {
        require(context != nullptr && fraction != nullptr, "context or fraction is NULL");
        require(context->has_built_k, "the context has not built a K yet");
        *fraction = skipped_fraction(*context);
    });
}

extern "C" void sgx_destroy(SgxContext *context)
{
    delete context;
}

extern "C" const char *sgx_last_error(void)
{
    return last_error_text;
}
