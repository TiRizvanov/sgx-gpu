// Definitions shared by the CPU and the GPU code. The headers that include
// this file compile with g++ (CPU build) and with nvcc (GPU build), so the
// integral code is written once and runs on both.
#pragma once

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// Full unrolling of a loop whose trip count is a compile-time constant in
// the class kernels (idea 5), so that the arrays it indexes stay in
// registers. Device code only: g++ warns about the pragma under -Wall.
#ifdef __CUDA_ARCH__
#define UNROLL _Pragma("unroll")
#else
#define UNROLL
#endif

constexpr double PI = 3.14159265358979323846;

// Highest angular momentum of a shell: 0 = s, 1 = p, 2 = d.
constexpr int LMAX = 2;

// Number of Cartesian functions in a shell: 1 for s, 3 for p, 6 for d.
HOST_DEVICE constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }

constexpr int MAX_CART = ncart(LMAX);

// A shell is a group of basis functions on one atom that share exponents
// and coefficients and differ only in the polynomial x^lx y^ly z^lz with
// lx + ly + lz = l. See docs/problem.md.
struct Shell {
    int l;             // angular momentum
    int nprim;         // number of primitive Gaussians
    int prim_offset;   // first primitive in the exponent/coefficient arrays
    int ao_offset;     // index of the first basis function of this shell
    double center[3];  // atom position, bohr
};

// Pair classes, one kernel each (docs/optimization_ideas.md, idea 5):
// ss, ps, pp, ds, dp, dd for la >= lb. make_pair_data orders the shell pairs
// by class, in this order.
// constexpr int PAIR_SS = 0;  // as1: ss, ps and one general class
// constexpr int PAIR_PS = 1;
// constexpr int PAIR_GENERAL = 2;
// HOST_DEVICE constexpr int pair_class(int la, int lb) { return (la + lb < 2) ? la + lb : PAIR_GENERAL; }
constexpr int NPAIR_CLASSES = (LMAX + 1) * (LMAX + 2) / 2;

HOST_DEVICE constexpr int pair_class(int la, int lb) { return la * (la + 1) / 2 + lb; }

// A pair of shells, i >= j (make_shell_pairs) or l_i >= l_j (make_pair_data,
// so that each class has one orientation). The pair potential is symmetric,
// so each unordered pair is computed once and contributes to both shells.
// prim_offset and nprim select the pair's surviving primitive pairs in the
// PrimPair array (make_pair_data in system.cpp); make_shell_pairs, which
// keeps every primitive pair, leaves them at -1 and 0.
struct ShellPair {
    int i;
    int j;
    int prim_offset;
    int nprim;
    double bound;  // B_ij of idea 2 (make_pair_data); 0 from make_shell_pairs
};

// Everything about one pair of primitive Gaussians (alpha on shell i, beta on
// shell j) that does not depend on the grid point, computed once on the host
// (docs/optimization_ideas.md, idea 1):
//   p = alpha + beta, P = (alpha A + beta B) / p,
//   prefactor = c_alpha c_beta 2 pi / p,
// and the Hermite tables E^x, E^y, E^z, stored at e_offset in a separate
// array (layout: hermite_table_index in pair_potential.h).
// Idea 5 adds prefactor_ab = prefactor exp(-mu |A - B|^2), the only part of
// the E tables that the ss and ps formulas need.
struct PrimPair {
    double P[3];
    double p;
    double prefactor;
    double prefactor_ab;
    int e_offset;
};

// make_pair_data keeps a primitive pair only when
//   |c_alpha c_beta| (2 pi / p) exp(-mu |A - B|^2) >= PRIM_PAIR_THRESHOLD,
// mu = alpha beta / p. For two s functions this bounds the pair potential
// (the Boys function is at most 1); for p and d it is an estimate, and the
// K_ref check decides.
constexpr double PRIM_PAIR_THRESHOLD = 1e-14;

// Idea 2 (docs/optimization_ideas.md): step 3 skips shell pair (i, j) on grid
// block b when B_ij * max(Fmax[b][i], Fmax[b][j]) <= DENSITY_SCREEN_TAU. It
// bounds the pair's contribution to G, not the error in K. Kept apart from
// PRIM_PAIR_THRESHOLD (idea 1) so the two can be tuned on their own.
constexpr double DENSITY_SCREEN_TAU = 1e-14;
