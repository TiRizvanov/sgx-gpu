// CPU reference for the seminumerical exchange matrix: the four steps of
// docs/problem.md written as plain loops, parallel over grid points with
// OpenMP. It is the readable specification of what the GPU code computes
// and the CPU baseline for the speedup numbers.
// Usage: sgx_cpu <system dir> [--repeat N] [--tol X]
// Threads: set OMP_NUM_THREADS.
//
// Built with -DPRECOMPUTED_PAIRS (make sgx_cpu_pairs), step 3 uses the
// screened, precomputed pair data of the GPU code (make_pair_data and
// shell_pair_potential_precomputed, docs/optimization_ideas.md idea 1) and
// the class dispatch pair_potential (idea 5) instead of computing every
// primitive pair, so the GPU's integral path can be checked against K_ref
// without a GPU. The default build is unchanged.

#include <chrono>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "basis.h"
#include "harness.h"
#include "pair_potential.h"
#include "system.h"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Builds K (nao x nao, symmetrized) for sys.density and returns the time
// spent in each step.
// static StepTimes sgx_cpu(const System &sys, const std::vector<ShellPair> &pairs, std::vector<double> &k)  // v1
static StepTimes sgx_cpu(const System &sys, const PairData &pair_data, std::vector<double> &k)
{
    const int nao = sys.nao;
    const int ngrid = sys.ngrid;
    const Shell *shells = sys.shells.data();
    const double *exponents = sys.exponents.data();
    const double *coefficients = sys.coefficients.data();
    const double *P = sys.density.data();
    const std::vector<ShellPair> &pairs = pair_data.pairs;

    // Row g of X, F and G belongs to grid point g.
    const size_t grid_size = (size_t)ngrid * nao;
    std::vector<double> X(grid_size);
    std::vector<double> F(grid_size, 0.0);
    std::vector<double> G(grid_size, 0.0);
    k.assign((size_t)nao * nao, 0.0);

    StepTimes times;
    const Clock::time_point start = Clock::now();

    // Step 1: X[g][mu] = phi_mu(r_g)
    Clock::time_point t = Clock::now();
#pragma omp parallel for schedule(static)
    for (int g = 0; g < ngrid; ++g) {
        const double *r = &sys.grid[4 * (size_t)g];
        for (const Shell &sh : sys.shells)
            eval_shell(sh, exponents, coefficients, r, &X[(size_t)g * nao + sh.ao_offset]);
    }
    times.eval_basis = ms_since(t);

    // Step 2: F[g][sigma] = w_g sum_lambda X[g][lambda] P[lambda][sigma]
    t = Clock::now();
#pragma omp parallel for schedule(static)
    for (int g = 0; g < ngrid; ++g) {
        const double w = sys.grid[4 * (size_t)g + 3];
        const double *x = &X[(size_t)g * nao];
        double *f = &F[(size_t)g * nao];
        for (int lambda = 0; lambda < nao; ++lambda) {
            const double wx = w * x[lambda];
            const double *p = &P[(size_t)lambda * nao];
            for (int sigma = 0; sigma < nao; ++sigma)
                f[sigma] += wx * p[sigma];
        }
    }
    times.apply_density = ms_since(t);

    // Step 3: G[g][nu] = sum_sigma A_{nu sigma}(r_g) F[g][sigma]
    // A is symmetric, so pair (i, j) with i != j adds to the rows of both shells.
    t = Clock::now();
#pragma omp parallel for schedule(static)
    for (int g = 0; g < ngrid; ++g) {
        const double *r = &sys.grid[4 * (size_t)g];
        const double *f = &F[(size_t)g * nao];
        double *row = &G[(size_t)g * nao];
        double A[MAX_CART * MAX_CART];
        for (const ShellPair &pair : pairs) {
            const Shell &si = shells[pair.i];
            const Shell &sj = shells[pair.j];
#ifdef PRECOMPUTED_PAIRS
            // Idea 5: the same class dispatch as the GPU kernels.
            // shell_pair_potential_precomputed(si, sj, &pair_data.prims[pair.prim_offset], pair.nprim,
            //                                  pair_data.hermite_E.data(), r, A);  // v2a: every class
            // const PrimPair *prims = &pair_data.prims[pair.prim_offset];  // as1
            // const int cls = pair_class(si.l, sj.l);
            // if (cls == PAIR_SS)
            //     A[0] = ss_pair_potential(prims, pair.nprim, r);
            // else if (cls == PAIR_PS)
            //     ps_pair_potential(si.l == 1 ? si.center : sj.center, prims, pair.nprim, r, A);
            // else
            //     shell_pair_potential_precomputed(si, sj, prims, pair.nprim, pair_data.hermite_E.data(), r, A);
            pair_potential(si.l, sj.l, si, &pair_data.prims[pair.prim_offset], pair.nprim,
                           pair_data.hermite_E.data(), r, A);
#else
            shell_pair_potential(si, sj, exponents, coefficients, r, A);
#endif
            const int ni = ncart(si.l);
            const int nj = ncart(sj.l);
            for (int a = 0; a < ni; ++a) {
                for (int b = 0; b < nj; ++b) {
                    row[si.ao_offset + a] += A[a * nj + b] * f[sj.ao_offset + b];
                    if (pair.i != pair.j)
                        row[sj.ao_offset + b] += A[a * nj + b] * f[si.ao_offset + a];
                }
            }
        }
    }
    times.contract_potential = ms_since(t);

    // Step 4: K[mu][nu] = sum_g X[g][mu] G[g][nu]
    // Each thread sums its grid points into a private K; the partial sums are
    // then added, so the last digits can change from run to run.
    t = Clock::now();
#pragma omp parallel
    {
        std::vector<double> k_private((size_t)nao * nao, 0.0);
#pragma omp for schedule(static)
        for (int g = 0; g < ngrid; ++g) {
            const double *x = &X[(size_t)g * nao];
            const double *row = &G[(size_t)g * nao];
            for (int mu = 0; mu < nao; ++mu) {
                double *k_row = &k_private[(size_t)mu * nao];
                for (int nu = 0; nu < nao; ++nu)
                    k_row[nu] += x[mu] * row[nu];
            }
        }
#pragma omp critical
        for (size_t i = 0; i < k.size(); ++i)
            k[i] += k_private[i];
    }
    symmetrize(k, nao);
    times.build_k = ms_since(t);

    times.total = ms_since(start);
    return times;
}

int main(int argc, char **argv)
{
    Options opt = parse_options(argc, argv, 1);

    System sys;
    load_system(opt.dir, sys);
    // v1:
    // std::vector<ShellPair> pairs = make_shell_pairs((int)sys.shells.size());
    // print_system(sys, (int)pairs.size());
#ifdef PRECOMPUTED_PAIRS
    PairData pair_data = make_pair_data(sys);
    print_system(sys, (int)pair_data.all_shell_pairs);
    print_pair_data(pair_data);
#else
    PairData pair_data;
    pair_data.pairs = make_shell_pairs((int)sys.shells.size());
    print_system(sys, (int)pair_data.pairs.size());
#endif
#ifdef _OPENMP
    printf("device CPU, %d OpenMP threads\n", omp_get_max_threads());
#else
    printf("device CPU, 1 thread (built without OpenMP)\n");
#endif

    std::vector<double> k;
    std::vector<StepTimes> runs;
    for (int run = 0; run < opt.repeats; ++run) {
        // runs.push_back(sgx_cpu(sys, pairs, k));  // v1
        runs.push_back(sgx_cpu(sys, pair_data, k));
        // Check outside the timed region, before the next build overwrites k.
        if (!check_result(sys, k, opt.tolerance, false).pass) {
            fprintf(stderr, "Correctness check failed on run %d of %d\n", run + 1, opt.repeats);
            break;
        }
    }

    StepTimes median = median_run(runs);
    print_times(median, (int)runs.size());
    CheckResult check = check_result(sys, k, opt.tolerance);
    print_result_line(sys, median, check);
    return check.pass ? 0 : 1;
}
