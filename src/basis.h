// Step 1: values of the basis functions at a point.
#pragma once

#include <cmath>

#include "common.h"

HOST_DEVICE inline double int_pow(double x, int n)
{
    double result = 1.0;
    for (int k = 0; k < n; ++k)
        result *= x;
    return result;
}

// Writes the ncart(sh.l) function values of one shell at point r:
//   phi(r) = dx^lx dy^ly dz^lz * sum_p c_p exp(-alpha_p |r - center|^2)
// with (dx, dy, dz) = r - center. Functions are in PySCF order: for d,
// xx, xy, xz, yy, yz, zz.
HOST_DEVICE inline void eval_shell(const Shell &sh, const double *exponents,
                                   const double *coefficients, const double r[3],
                                   double *values)
{
    const double dx = r[0] - sh.center[0];
    const double dy = r[1] - sh.center[1];
    const double dz = r[2] - sh.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;

    double radial = 0.0;
    for (int p = 0; p < sh.nprim; ++p)
        radial += coefficients[sh.prim_offset + p] * exp(-exponents[sh.prim_offset + p] * r2);

    int k = 0;
    for (int lx = sh.l; lx >= 0; --lx) {
        for (int ly = sh.l - lx; ly >= 0; --ly) {
            const int lz = sh.l - lx - ly;
            values[k++] = radial * int_pow(dx, lx) * int_pow(dy, ly) * int_pow(dz, lz);
        }
    }
}
