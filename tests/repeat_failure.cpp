// Exercise the real CPU driver with a bad result on a chosen repetition.
// Only the check is wrapped; the numerical calculation is unchanged.
#include <cstdlib>

#include "../src/harness.h"

static CheckResult test_check_result(const System &sys, const std::vector<double> &k,
                                     double tolerance, bool print_details = true);

#define check_result test_check_result
#include "../src/sgx_cpu.cpp"
#undef check_result

static CheckResult test_check_result(const System &sys, const std::vector<double> &k,
                                     double tolerance, bool print_details)
{
    static int run = 0;
    if (!print_details) {
        ++run;
        fprintf(stderr, "checked run %d\n", run);
    }

    const char *fail_run = std::getenv("TEST_FAIL_RUN");
    if (fail_run && run == std::atoi(fail_run)) {
        std::vector<double> bad_k = k;
        bad_k[0] += 1.0;
        return check_result(sys, bad_k, tolerance, print_details);
    }
    return check_result(sys, k, tolerance, print_details);
}
