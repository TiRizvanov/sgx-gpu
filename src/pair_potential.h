// The pair potential used in step 3: for every function a of shell sa and b
// of shell sb, the Coulomb potential of the product phi_a phi_b at point C,
//   A[a][b] = integral phi_a(r) phi_b(r) / |r - C| dr.
//
// Computed with the McMurchie-Davidson scheme (Helgaker, Jorgensen, Olsen,
// "Molecular Electronic-Structure Theory", sections 9.5 and 9.9). For one
// pair of primitive Gaussians with exponents alpha and beta:
//   1. p = alpha + beta and P = (alpha A + beta B) / p (Gaussian product rule).
//   2. Hermite coefficients E^x, E^y, E^z: the product of the two polynomial
//      prefactors written as a sum of Hermite Gaussians centered at P.
//   3. Hermite Coulomb integrals R_tuv(p, P - C), built from the Boys function.
//   4. A[a][b] += c_alpha c_beta (2 pi / p) sum_tuv E^x_t E^y_u E^z_v R_tuv.
#pragma once

#include <cmath>

#include "boys.h"
#include "common.h"

// Hermite index t runs over 0 .. la + lb <= 2 LMAX.
constexpr int HERMITE_DIM = 2 * LMAX + 1;

// Stored Hermite tables of one primitive pair (PrimPair, make_pair_data):
// E^x, then E^y, then E^z, each hermite_table_size(la, lb) doubles, entry
// (i, j, t) for i <= la, j <= lb, t <= la + lb at hermite_table_index.
HOST_DEVICE constexpr int hermite_table_size(int la, int lb) { return (la + 1) * (lb + 1) * (la + lb + 1); }

HOST_DEVICE constexpr int hermite_table_index(int la, int lb, int i, int j, int t)
{
    return (i * (lb + 1) + j) * (la + lb + 1) + t;
}

// Hermite coefficients for one Cartesian direction, i <= la, j <= lb,
// t <= i + j (Helgaker eqs. 9.5.6 and 9.5.7):
//   E[0][0][0]   = exp(-mu x_ab^2)
//   E[i+1][j][t] = E[i][j][t-1] / (2p) + x_pa E[i][j][t] + (t+1) E[i][j][t+1]
//   E[i][j+1][t] = E[i][j][t-1] / (2p) + x_pb E[i][j][t] + (t+1) E[i][j][t+1]
// with mu = alpha beta / p, x_ab = A - B, x_pa = P - A, x_pb = P - B.
HOST_DEVICE inline void hermite_coefficients(int la, int lb, double p, double mu,
                                             double x_ab, double x_pa, double x_pb,
                                             double E[LMAX + 1][LMAX + 1][HERMITE_DIM])
{
    for (int i = 0; i <= LMAX; ++i)
        for (int j = 0; j <= LMAX; ++j)
            for (int t = 0; t < HERMITE_DIM; ++t)
                E[i][j][t] = 0.0;

    E[0][0][0] = exp(-mu * x_ab * x_ab);
    const double one_over_2p = 0.5 / p;
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            if (i == 0 && j == 0)
                continue;
            // Build (i, j) from (i - 1, j) when i > 0, otherwise from (0, j - 1).
            const int pi = (i > 0) ? i - 1 : 0;
            const int pj = (i > 0) ? j : j - 1;
            const double x = (i > 0) ? x_pa : x_pb;
            const int tmax_prev = pi + pj;
            for (int t = 0; t <= i + j; ++t) {
                double e = 0.0;
                if (t > 0)
                    e += one_over_2p * E[pi][pj][t - 1];
                if (t <= tmax_prev)
                    e += x * E[pi][pj][t];
                if (t + 1 <= tmax_prev)
                    e += (t + 1) * E[pi][pj][t + 1];
                E[i][j][t] = e;
            }
        }
    }
}

// Hermite Coulomb integrals R[t][u][v] = R^0_tuv for t + u + v <= L
// (Helgaker eqs. 9.9.18 to 9.9.20):
//   R^n_000       = (-2p)^n F_n(p |PC|^2)
//   R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X_PC R^{n+1}_{t,u,v}
// and the same for u with Y_PC and for v with Z_PC. The levels run from
// n = L down to n = 0. Only two levels are alive at a time, so even levels
// are written to R and odd levels to a scratch array; level 0 ends in R.
HOST_DEVICE inline void hermite_coulomb(int L, double p, const double pc[3],
                                        double R[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM])
{
    double F[2 * LMAX + 1];
    boys_function(L, p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]), F);

    double minus_2p_pow[2 * LMAX + 1];
    minus_2p_pow[0] = 1.0;
    for (int n = 1; n <= L; ++n)
        minus_2p_pow[n] = -2.0 * p * minus_2p_pow[n - 1];

    double scratch[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM];
    UNROLL
    for (int n = L; n >= 0; --n) {
        double(*cur)[HERMITE_DIM][HERMITE_DIM] = (n % 2 == 0) ? R : scratch;
        double(*prev)[HERMITE_DIM][HERMITE_DIM] = (n % 2 == 0) ? scratch : R;  // level n + 1

        cur[0][0][0] = minus_2p_pow[n] * F[n];
        const int top = L - n;
        UNROLL
        for (int t = 0; t <= top; ++t) {
            for (int u = 0; u <= top - t; ++u) {
                for (int v = 0; v <= top - t - u; ++v) {
                    if (t > 0) {
                        cur[t][u][v] = pc[0] * prev[t - 1][u][v] + (t > 1 ? (t - 1) * prev[t - 2][u][v] : 0.0);
                    } else if (u > 0) {
                        cur[0][u][v] = pc[1] * prev[0][u - 1][v] + (u > 1 ? (u - 1) * prev[0][u - 2][v] : 0.0);
                    } else if (v > 0) {
                        cur[0][0][v] = pc[2] * prev[0][0][v - 1] + (v > 1 ? (v - 1) * prev[0][0][v - 2] : 0.0);
                    }
                }
            }
        }
    }
}

// Fills A[a * ncart(sb.l) + b] for all functions a of sa and b of sb, in the
// same function order as eval_shell. C is the point charge position.
HOST_DEVICE inline void shell_pair_potential(const Shell &sa, const Shell &sb,
                                             const double *exponents, const double *coefficients,
                                             const double C[3], double *A)
{
    const int la = sa.l;
    const int lb = sb.l;
    const int nb = ncart(lb);
    for (int k = 0; k < ncart(la) * nb; ++k)
        A[k] = 0.0;

    double ab[3];
    for (int d = 0; d < 3; ++d)
        ab[d] = sa.center[d] - sb.center[d];

    for (int ip = 0; ip < sa.nprim; ++ip) {
        const double alpha = exponents[sa.prim_offset + ip];
        const double ca = coefficients[sa.prim_offset + ip];
        for (int jp = 0; jp < sb.nprim; ++jp) {
            const double beta = exponents[sb.prim_offset + jp];
            const double cb = coefficients[sb.prim_offset + jp];
            const double p = alpha + beta;
            const double mu = alpha * beta / p;

            double E[3][LMAX + 1][LMAX + 1][HERMITE_DIM];
            double pc[3];
            for (int d = 0; d < 3; ++d) {
                const double P = (alpha * sa.center[d] + beta * sb.center[d]) / p;
                hermite_coefficients(la, lb, p, mu, ab[d], P - sa.center[d], P - sb.center[d], E[d]);
                pc[d] = P - C[d];
            }

            double R[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM];
            hermite_coulomb(la + lb, p, pc, R);

            const double prefactor = 2.0 * PI / p * ca * cb;
            int a = 0;
            for (int ax = la; ax >= 0; --ax) {
                for (int ay = la - ax; ay >= 0; --ay) {
                    const int az = la - ax - ay;
                    int b = 0;
                    for (int bx = lb; bx >= 0; --bx) {
                        for (int by = lb - bx; by >= 0; --by) {
                            const int bz = lb - bx - by;
                            double sum = 0.0;
                            for (int t = 0; t <= ax + bx; ++t)
                                for (int u = 0; u <= ay + by; ++u)
                                    for (int v = 0; v <= az + bz; ++v)
                                        sum += E[0][ax][bx][t] * E[1][ay][by][u] * E[2][az][bz][v] * R[t][u][v];
                            A[a * nb + b] += prefactor * sum;
                            ++b;
                        }
                    }
                    ++a;
                }
            }
        }
    }
}

// The two most common pair classes written out by hand
// (docs/optimization_ideas.md, idea 5). Both follow from the general scheme
// above with L = 0 and L = 1, and need no E or R arrays: the E tables reduce
// to PrimPair::prefactor_ab = prefactor E^x_000 E^y_000 E^z_000.

// Two s shells, one number:
//   A = sum_k prefactor_ab_k F_0(p_k |P_k - C|^2)
HOST_DEVICE inline double ss_pair_potential(const PrimPair *prims, int nprim, const double C[3])
{
    double A = 0.0;
    for (int k = 0; k < nprim; ++k) {
        const PrimPair &pp = prims[k];
        const double x = pp.P[0] - C[0];
        const double y = pp.P[1] - C[1];
        const double z = pp.P[2] - C[2];
        A += pp.prefactor_ab * boys_f0(pp.p * (x * x + y * y + z * z));
    }
    return A;
}

// One p and one s shell, three numbers, A[d] for the p function along d:
//   A[d] = sum_k prefactor_ab_k ((P_k - Q)_d F_0(T_k) - (P_k - C)_d F_1(T_k))
// with Q the center of the p shell (p_center) and T_k = p_k |P_k - C|^2.
// From the general scheme: E_0^{10} = (P - Q)_d E_0^{00}, E_1^{10} = E_0^{00} / (2p)
// and R_100 = -2p (P - C)_x F_1, so the factors 2p cancel. make_pair_data puts
// the p shell first, so the block is 3 x 1.
HOST_DEVICE inline void ps_pair_potential(const double p_center[3], const PrimPair *prims, int nprim,
                                          const double C[3], double A[3])
{
    A[0] = 0.0;
    A[1] = 0.0;
    A[2] = 0.0;
    for (int k = 0; k < nprim; ++k) {
        const PrimPair &pp = prims[k];
        const double pc[3] = {pp.P[0] - C[0], pp.P[1] - C[1], pp.P[2] - C[2]};
        double F[2];
        boys_function(1, pp.p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]), F);
        for (int d = 0; d < 3; ++d)
            A[d] += pp.prefactor_ab * ((pp.P[d] - p_center[d]) * F[0] - pc[d] * F[1]);
    }
}

// Same result as shell_pair_potential, from the precomputed primitive pairs
// of one shell pair (prims[0 .. nprim-1], tables in hermite_E). Only the
// Hermite Coulomb integrals depend on C; dropped primitive pairs are absent.
// (docs/optimization_ideas.md, idea 1). It takes la and lb instead of the two
// shells so that the class kernels can pass them as compile-time constants
// (idea 5); the UNROLL loops here and in hermite_coulomb then unroll fully,
// which pp and dd need to keep R and A out of local memory.
// HOST_DEVICE inline void shell_pair_potential_precomputed(const Shell &sa, const Shell &sb,  // as1
HOST_DEVICE inline void shell_pair_potential_precomputed(int la, int lb,
                                                         const PrimPair *prims, int nprim,
                                                         const double *hermite_E, const double C[3],
                                                         double *A)
{
    const int nb = ncart(lb);
    const int table_size = hermite_table_size(la, lb);
    for (int k = 0; k < ncart(la) * nb; ++k)
        A[k] = 0.0;

    for (int k = 0; k < nprim; ++k) {
        const PrimPair &pp = prims[k];
        const double *Ex = hermite_E + pp.e_offset;
        const double *Ey = Ex + table_size;
        const double *Ez = Ey + table_size;

        double pc[3];
        for (int d = 0; d < 3; ++d)
            pc[d] = pp.P[d] - C[d];

        double R[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM];
        hermite_coulomb(la + lb, pp.p, pc, R);

        int a = 0;
        UNROLL
        for (int ax = la; ax >= 0; --ax) {
            UNROLL
            for (int ay = la - ax; ay >= 0; --ay) {
                const int az = la - ax - ay;
                int b = 0;
                UNROLL
                for (int bx = lb; bx >= 0; --bx) {
                    UNROLL
                    for (int by = lb - bx; by >= 0; --by) {
                        const int bz = lb - bx - by;
                        const double *ex = Ex + hermite_table_index(la, lb, ax, bx, 0);
                        const double *ey = Ey + hermite_table_index(la, lb, ay, by, 0);
                        const double *ez = Ez + hermite_table_index(la, lb, az, bz, 0);
                        double sum = 0.0;
                        for (int t = 0; t <= ax + bx; ++t)
                            for (int u = 0; u <= ay + by; ++u)
                                for (int v = 0; v <= az + bz; ++v)
                                    sum += ex[t] * ey[u] * ez[v] * R[t][u][v];
                        A[a * nb + b] += pp.prefactor * sum;
                        ++b;
                    }
                }
                ++a;
            }
        }
    }
}

// The pair potential of a shell pair of make_pair_data (la >= lb, sa the
// first shell), by class (idea 5): the formulas written out for ss and ps,
// the general routine for the rest. The GPU kernels pass la and lb as
// template constants, so only one branch is compiled into each.
HOST_DEVICE inline void pair_potential(int la, int lb, const Shell &sa, const PrimPair *prims, int nprim,
                                       const double *hermite_E, const double C[3], double *A)
{
    if (la == 0)
        A[0] = ss_pair_potential(prims, nprim, C);
    else if (la == 1 && lb == 0)
        ps_pair_potential(sa.center, prims, nprim, C, A);
    else
        shell_pair_potential_precomputed(la, lb, prims, nprim, hermite_E, C, A);
}
