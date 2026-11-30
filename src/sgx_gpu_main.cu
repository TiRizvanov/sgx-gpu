// The sgx_gpu driver: reads a system from data/, runs timed K builds with the
// pipeline of sgx_gpu.cu and checks each against K_ref. Moved out of
// sgx_gpu.cu in py1, so that libsgx_gpu.so links the pipeline without a main.
// Usage: sgx_gpu <system dir> [--repeat N] [--tol X]
// Run it on a GPU node, e.g. srun --gres=gpu:1 ./sgx_gpu data/water16_631gs

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

#include "harness.h"
#include "sgx_gpu.h"
#include "system.h"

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

// Everything main did up to v2f, after the options are parsed.
static int run_builds(const Options &opt)
{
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
    // DeviceData gpu = upload_system(sys, pair_data);  // v2f
    DeviceData gpu;
    upload_system(sys, pair_data, gpu);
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

    // std::vector<double> h_K;  // v2f: sized by each build
    std::vector<double> h_K((size_t)sys.nao * sys.nao);
    std::vector<StepTimes> runs;
    bool fmax_pass = true;  // ideas 2 and 3
    for (int run = 0; run < opt.repeats; ++run) {
        // runs.push_back(sgx_gpu(sys, gpu, cublas, h_K));  // v2f
        // runs.push_back(build_k(gpu, cublas, sys.density.data(), h_K.data()));  // py1
        runs.push_back(build_k(gpu, cublas, sys.density.data(), h_K.data(), BasisValues::evaluate));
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
    // free_device(gpu);  // v2f
    CUDA_CHECK(free_device(gpu));
    return check.pass ? 0 : 1;
}

int main(int argc, char **argv)
{
    Options opt = parse_options(argc, argv, 3);
    // py1: CUDA_CHECK and CUBLAS_CHECK throw (sgx_gpu.h). Print the message and
    // exit with status 1, as they did themselves up to v2f.
    try {
        return run_builds(opt);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return EXIT_FAILURE;
    }
}
