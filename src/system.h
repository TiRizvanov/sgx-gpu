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

// All pairs (i, j) with i >= j.
std::vector<ShellPair> make_shell_pairs(int nshells);
