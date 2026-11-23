// Boys function, the special function inside every Coulomb integral over
// Gaussians:
//   F_n(T) = integral_0^1 t^(2n) exp(-T t^2) dt
#pragma once

#include <cmath>

#include "common.h"

// At and above this T the far-field form is used (docs/optimization_ideas.md,
// idea 4): erf(sqrt(T)) = 1 and exp(-T) < 3e-20 in double precision, so
//   F_n(T) = (2n-1)!! / 2^(n+1) * sqrt(pi / T^(2n+1)),
// exact to about 2e-15 for n <= 4. Seen from this far, the charge cloud of a
// primitive pair is a point charge: F_0 is 1 / |P - C| up to a constant.
// Neighboring grid points usually fall on the same side, so warps rarely split.
constexpr double BOYS_FAR_FIELD = 45.0;

// F_0 alone, for ss pairs (docs/optimization_ideas.md, idea 5). The closed
// form F_0(T) = sqrt(pi / T) erf(sqrt(T)) / 2 holds for every T > 0, so there
// is no series and no branch on the size of T. It is 0 / 0 at T = 0 (grid
// point on the Gaussian center); there the Taylor series 1 - T / 3 is used,
// whose next term T^2 / 10 is below 1e-17 for T < 1e-8.
// Idea 4 adds one branch: for T >= 45, F_0 = sqrt(pi / T) / 2, without erf.
HOST_DEVICE inline double boys_f0(double T)
{
    if (T >= BOYS_FAR_FIELD)
        return 0.5 * sqrt(PI / T);
    if (T < 1e-8)
        return 1.0 - T / 3.0;
    const double s = sqrt(T);
    return 0.5 * sqrt(PI) * erf(s) / s;
}

// Below this T the series is used, above it the upward recursion.
constexpr double BOYS_SWITCH = 12.0;

// Writes F_0(T) .. F_nmax(T) into F[0..nmax].
//
// T < 12: series for F_nmax, then the downward recursion
//   F_{n-1} = (2T F_n + exp(-T)) / (2n - 1),
// which is stable for small T. The series needs up to about 45 terms.
// T >= 12: closed form F_0 = sqrt(pi / T) erf(sqrt(T)) / 2, then the upward
// recursion F_{n+1} = ((2n + 1) F_n - exp(-T)) / (2T), stable for large T.
// T >= 45 (idea 4): F_0 = sqrt(pi / T) / 2, then F_{n+1} = (2n + 1) F_n / (2T),
// the upward recursion without its exp(-T) term. No exp, erf or series.
//
// Relative error stays near 1e-15 for n <= 8 (checked against 40-digit
// mpmath values when this was written).
HOST_DEVICE inline void boys_function(int nmax, double T, double *F)
{
    // v2c: exp(-T) was computed first, for every T:
    // const double exp_minus_t = exp(-T);
    if (T >= BOYS_FAR_FIELD) {
        F[0] = 0.5 * sqrt(PI / T);
        for (int n = 0; n < nmax; ++n)
            F[n + 1] = (2 * n + 1) * F[n] / (2.0 * T);
        return;
    }
    const double exp_minus_t = exp(-T);
    if (T < BOYS_SWITCH) {
        // F_nmax(T) = exp(-T) sum_k (2T)^k / ((2 nmax + 1)(2 nmax + 3) ... (2 nmax + 2k + 1))
        double term = 1.0 / (2 * nmax + 1);
        double sum = term;
        for (int k = 1; term > 1e-17 * sum; ++k) {
            term *= 2.0 * T / (2 * nmax + 2 * k + 1);
            sum += term;
        }
        F[nmax] = exp_minus_t * sum;
        for (int n = nmax; n > 0; --n)
            F[n - 1] = (2.0 * T * F[n] + exp_minus_t) / (2 * n - 1);
    } else {
        F[0] = 0.5 * sqrt(PI / T) * erf(sqrt(T));
        for (int n = 0; n < nmax; ++n)
            F[n + 1] = ((2 * n + 1) * F[n] - exp_minus_t) / (2.0 * T);
    }
}
