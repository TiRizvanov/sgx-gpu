// Command-line options, timing table and correctness check shared by the
// CPU driver (sgx_cpu.cpp) and the GPU driver (sgx_gpu_main.cu; sgx_gpu.cu
// until py1).
#pragma once

#include <string>
#include <vector>

#include "system.h"

struct Options {
    std::string dir;   // data/<system>
    int repeats;       // number of timed K builds
    double tolerance;  // largest allowed max |K - K_ref|
};

// <program> <system dir> [--repeat N] [--tol X]
Options parse_options(int argc, char **argv, int default_repeats);

// Milliseconds spent in each part of one K build. The CPU driver leaves
// upload and download at zero.
struct StepTimes {
    double upload = 0;              // density matrix to the GPU
    double eval_basis = 0;          // step 1: X
    double apply_density = 0;       // step 2: F
    double contract_potential = 0;  // step 3: G
    double build_k = 0;             // step 4: K
    double download = 0;            // K back to the host
    double total = 0;
};

struct CheckResult {
    double max_error;
    bool pass;
};

void print_system(const System &sys, int npairs);

// The run with the median total time (the upper one for an even count), so
// the printed steps add up to the printed total.
StepTimes median_run(std::vector<StepTimes> runs);
void print_times(const StepTimes &median, int nruns);

// K = (K + K^T) / 2, as PySCF does.
void symmetrize(std::vector<double> &k, int n);

// Compares k with sys.k_ref. Repeated builds can skip the detailed report.
CheckResult check_result(const System &sys, const std::vector<double> &k, double tolerance,
                         bool print_details = true);

// One line to paste into log.txt.
void print_result_line(const System &sys, const StepTimes &median, const CheckResult &check);
