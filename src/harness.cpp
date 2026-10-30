#include "harness.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr double KCAL_PER_HARTREE = 627.509474;

static void usage(const char *program)
{
    fprintf(stderr, "Usage: %s <system dir> [--repeat N] [--tol X]\n", program);
    fprintf(stderr, "  e.g. %s data/water16_631gs --repeat 3\n", program);
    exit(EXIT_FAILURE);
}

Options parse_options(int argc, char **argv, int default_repeats)
{
    Options opt{"", default_repeats, 1e-9};
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            opt.repeats = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) {
            opt.tolerance = atof(argv[++i]);
        } else if (argv[i][0] != '-' && opt.dir.empty()) {
            opt.dir = argv[i];
        } else {
            usage(argv[0]);
        }
    }
    if (opt.dir.empty() || opt.repeats < 1 || opt.tolerance <= 0)
        usage(argv[0]);
    return opt;
}

void print_system(const System &sys, int npairs)
{
    printf("system %s: %d basis functions, %zu shells, %d shell pairs, %d grid points\n",
           sys.name.c_str(), sys.nao, sys.shells.size(), npairs, sys.ngrid);
}

StepTimes median_run(std::vector<StepTimes> runs)
{
    std::sort(runs.begin(), runs.end(),
              [](const StepTimes &a, const StepTimes &b) { return a.total < b.total; });
    return runs[runs.size() / 2];
}

void print_times(const StepTimes &m, int nruns)
{
    printf("time in ms, run with the median total of %d run%s\n", nruns, nruns == 1 ? "" : "s");
    printf("  upload P                    %12.3f\n", m.upload);
    printf("  1  X = basis values         %12.3f\n", m.eval_basis);
    printf("  2  F = w X P                %12.3f\n", m.apply_density);
    printf("  3  G = pair potential . F   %12.3f\n", m.contract_potential);
    printf("  4  K = X^T G                %12.3f\n", m.build_k);
    printf("  download K                  %12.3f\n", m.download);
    printf("  total                       %12.3f\n", m.total);
}

void symmetrize(std::vector<double> &k, int n)
{
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            double mean = 0.5 * (k[(size_t)i * n + j] + k[(size_t)j * n + i]);
            k[(size_t)i * n + j] = mean;
            k[(size_t)j * n + i] = mean;
        }
    }
}

// Closed-shell exchange energy -1/4 Tr(P K), with P holding both spins.
static double exchange_energy(const std::vector<double> &density, const std::vector<double> &k)
{
    double sum = 0.0;
    for (size_t i = 0; i < k.size(); ++i)
        sum += density[i] * k[i];
    return -0.25 * sum;
}

CheckResult check_result(const System &sys, const std::vector<double> &k, double tolerance,
                         bool print_details)
{
    double max_error = 0.0;
    bool finite = true;
    for (size_t i = 0; i < k.size(); ++i) {
        // std::max skips NaN, so non-finite values are caught separately.
        finite = finite && std::isfinite(k[i]);
        max_error = std::max(max_error, std::fabs(k[i] - sys.k_ref[i]));
    }
    const bool pass = finite && max_error <= tolerance;
    if (!print_details)
        return {max_error, pass};

    double e_ours = exchange_energy(sys.density, k);
    double e_ref = exchange_energy(sys.density, sys.k_ref);
    double e_exact = exchange_energy(sys.density, sys.k_exact);

    printf("check against k_ref.bin (PySCF sgX on the same grid)\n");
    printf("  max |K - K_ref|             %12.3e   (tolerance %.1e)\n", max_error, tolerance);
    printf("  exchange energy             %18.10f Ha   (reference %.10f, diff %.1e)\n",
           e_ours, e_ref, e_ours - e_ref);
    printf("  sgX vs exact exchange       %12.4f kcal/mol   (error of the method on this grid)\n",
           (e_ref - e_exact) * KCAL_PER_HARTREE);
    printf("%s\n", pass ? "PASS" : "FAIL");
    return {max_error, pass};
}

void print_result_line(const System &sys, const StepTimes &median, const CheckResult &check)
{
    printf("RESULT %s total_ms=%.3f step3_ms=%.3f max_err=%.2e %s\n", sys.name.c_str(), median.total,
           median.contract_potential, check.max_error, check.pass ? "PASS" : "FAIL");
}
