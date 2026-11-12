// One test system as written by tools/export_system.py: basis, grid,
// density matrix and the reference exchange matrices. Host memory only.
#pragma once

#include <string>
#include <vector>

#include "common.h"

struct System {
    std::string name;
    int nao = 0;    // number of basis functions
    int ngrid = 0;  // number of grid points

    std::vector<Shell> shells;
    std::vector<double> exponents;     // all primitives, indexed by Shell::prim_offset
    std::vector<double> coefficients;  // normalization included

    std::vector<double> grid;     // ngrid x 4: x, y, z, weight
    std::vector<double> density;  // nao x nao, P
    std::vector<double> k_ref;    // nao x nao, sgX exchange matrix from PySCF on this grid
    std::vector<double> k_exact;  // nao x nao, exact exchange matrix (accuracy report only)
};

// Reads data/<name>/ into sys. Prints an error and exits on any problem.
void load_system(const std::string &dir, System &sys);

// v1 comment, kept for reference:
// // All pairs (i, j) with i >= j.
// All pairs (i, j) with i >= j, every primitive pair kept (prim_offset -1).
// Used by the CPU reference with shell_pair_potential.
std::vector<ShellPair> make_shell_pairs(int nshells);

// Shell pairs with their precomputed primitive pairs (docs/optimization_ideas.md,
// idea 1). Primitive pairs below the threshold are dropped, and so are shell
// pairs left with none. Used with shell_pair_potential_precomputed.
// The pairs are ordered by class (idea 5): pairs[0 .. n_ss-1] are ss,
// the next n_ps are ps, and the rest use the general routine.
struct PairData {
    std::vector<ShellPair> pairs;   // surviving shell pairs, i >= j, ordered by class
    size_t n_ss = 0;                // how many of them are ss
    size_t n_ps = 0;                // how many are ps (p and s in either order)
    std::vector<PrimPair> prims;    // their primitive pairs, by ShellPair::prim_offset
    std::vector<double> hermite_E;  // E tables, by PrimPair::e_offset
    size_t all_shell_pairs = 0;     // before screening
    size_t all_prim_pairs = 0;
};

PairData make_pair_data(const System &sys, double threshold = PRIM_PAIR_THRESHOLD);

// Two lines: how many primitive and shell pairs survived with the table
// size, and the shell pairs per class.
void print_pair_data(const PairData &data);
