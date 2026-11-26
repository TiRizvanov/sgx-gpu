#include "system.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "pair_potential.h"
#include "basis.h"

static void fail(const std::string &message)
{
    fprintf(stderr, "Error: %s\n", message.c_str());
    exit(EXIT_FAILURE);
}

// Reads exactly count float64 values; a size mismatch means a wrong or stale file.
static std::vector<double> read_doubles(const std::string &path, size_t count)
{
    FILE *file = fopen(path.c_str(), "rb");
    if (!file)
        fail("cannot open " + path);

    std::vector<double> values(count);
    size_t got = fread(values.data(), sizeof(double), count, file);
    bool at_end = (fgetc(file) == EOF);
    fclose(file);
    if (got != count || !at_end)
        fail(path + ": expected exactly " + std::to_string(count) + " doubles");
    return values;
}

// system.txt: one "key value..." pair per line, '#' starts a comment line.
static void read_header(const std::string &path, System &sys)
{
    std::ifstream in(path);
    if (!in)
        fail("cannot open " + path);

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream fields(line);
        std::string key;
        fields >> key;
        if (key == "name") {
            fields >> sys.name;
        } else if (key == "nao") {
            fields >> sys.nao;
        } else if (key == "ngrid") {
            fields >> sys.ngrid;
        }
    }
    if (sys.nao <= 0 || sys.ngrid <= 0)
        fail(path + ": missing nao or ngrid");
}

// basis.txt: "shell l nprim ao_offset x y z", then nprim lines "exponent coefficient".
static void read_basis(const std::string &path, System &sys)
{
    std::ifstream in(path);
    if (!in)
        fail("cannot open " + path);

    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string word;
        if (!(fields >> word) || word != "shell")
            continue;

        Shell sh;
        fields >> sh.l >> sh.nprim >> sh.ao_offset >> sh.center[0] >> sh.center[1] >> sh.center[2];
        if (!fields || sh.l < 0 || sh.l > LMAX || sh.nprim <= 0)
            fail(path + ": bad shell line: " + line);
        if (sh.ao_offset + ncart(sh.l) > sys.nao)
            fail(path + ": shell goes past nao: " + line);

        sh.prim_offset = (int)sys.exponents.size();
        for (int p = 0; p < sh.nprim; ++p) {
            double exponent, coefficient;
            if (!(in >> exponent >> coefficient))
                fail(path + ": missing primitives after: " + line);
            sys.exponents.push_back(exponent);
            sys.coefficients.push_back(coefficient);
        }
        sys.shells.push_back(sh);
    }
    if (sys.shells.empty())
        fail(path + ": no shells");
}

void load_system(const std::string &dir, System &sys)
{
    read_header(dir + "/system.txt", sys);
    read_basis(dir + "/basis.txt", sys);

    const size_t nao2 = (size_t)sys.nao * sys.nao;
    sys.grid = read_doubles(dir + "/grid.bin", (size_t)sys.ngrid * 4);
    sys.density = read_doubles(dir + "/density.bin", nao2);
    sys.k_ref = read_doubles(dir + "/k_ref.bin", nao2);
    sys.k_exact = read_doubles(dir + "/k_exact.bin", nao2);
}

std::vector<ShellPair> make_shell_pairs(int nshells)
{
    std::vector<ShellPair> pairs;
    pairs.reserve((size_t)nshells * (nshells + 1) / 2);
    for (int i = 0; i < nshells; ++i)
        for (int j = 0; j <= i; ++j)
            // pairs.push_back({i, j});  // v1, before ShellPair had prim_offset and nprim
            // pairs.push_back({i, j, -1, 0});  // v2e, before ShellPair had bound
            pairs.push_back({i, j, -1, 0, 0.0});
    return pairs;
}

PairData make_pair_data(const System &sys, double threshold)
{
    PairData data;
    const int nshells = (int)sys.shells.size();
    for (int i = 0; i < nshells; ++i) {
        for (int j = 0; j <= i; ++j) {
            // const Shell &sa = sys.shells[i];  // as1
            // const Shell &sb = sys.shells[j];
            // Idea 5: the shell with the higher l goes first, so the E tables
            // of a class always have the same (la, lb) layout.
            int ia = i;
            int ib = j;
            if (sys.shells[ia].l < sys.shells[ib].l)
                std::swap(ia, ib);
            const Shell &sa = sys.shells[ia];
            const Shell &sb = sys.shells[ib];
            const int la = sa.l;
            const int lb = sb.l;
            double ab[3];
            for (int d = 0; d < 3; ++d)
                ab[d] = sa.center[d] - sb.center[d];
            const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

            // ShellPair pair{i, j, (int)data.prims.size(), 0};  // as1
            ShellPair pair{ia, ib, (int)data.prims.size(), 0, 0.0};
            double bound = 0.0;
            for (int ip = 0; ip < sa.nprim; ++ip) {
                const double alpha = sys.exponents[sa.prim_offset + ip];
                const double ca = sys.coefficients[sa.prim_offset + ip];
                for (int jp = 0; jp < sb.nprim; ++jp) {
                    const double beta = sys.exponents[sb.prim_offset + jp];
                    const double cb = sys.coefficients[sb.prim_offset + jp];
                    ++data.all_prim_pairs;

                    // Same expressions as shell_pair_potential, so the kept
                    // terms are bit for bit the ones v1 computes (up to the
                    // order of the two shells, see above).
                    const double p = alpha + beta;
                    const double mu = alpha * beta / p;
                    const double prefactor = 2.0 * PI / p * ca * cb;

                    const double pb = std::fabs(prefactor) * std::exp(-mu * ab2);
                    if (pb < threshold)
                        continue;

                    PrimPair pp;
                    pp.p = p;
                    pp.prefactor = prefactor;
                    pp.e_offset = (int)data.hermite_E.size();
                    pp.prefactor_ab = prefactor;  // times E^x_000 E^y_000 E^z_000 below (idea 5)
                    for (int d = 0; d < 3; ++d) {
                        pp.P[d] = (alpha * sa.center[d] + beta * sb.center[d]) / p;
                        double E[LMAX + 1][LMAX + 1][HERMITE_DIM];
                        hermite_coefficients(la, lb, p, mu, ab[d], pp.P[d] - sa.center[d],
                                             pp.P[d] - sb.center[d], E);
                        pp.prefactor_ab *= E[0][0][0];
                        // Order must match hermite_table_index.
                        for (int a = 0; a <= la; ++a)
                            for (int b = 0; b <= lb; ++b)
                                for (int t = 0; t <= la + lb; ++t)
                                    data.hermite_E.push_back(E[a][b][t]);
                    }
                    data.prims.push_back(pp);
                    ++pair.nprim;

                    const double da = std::sqrt(
                        (pp.P[0] - sa.center[0]) * (pp.P[0] - sa.center[0]) +
                        (pp.P[1] - sa.center[1]) * (pp.P[1] - sa.center[1]) +
                        (pp.P[2] - sa.center[2]) * (pp.P[2] - sa.center[2])
                    );
                    const double db = std::sqrt(
                        (pp.P[0] - sb.center[0]) * (pp.P[0] - sb.center[0]) +
                        (pp.P[1] - sb.center[1]) * (pp.P[1] - sb.center[1]) +
                        (pp.P[2] - sb.center[2]) * (pp.P[2] - sb.center[2])
                    );
                    const double s = 1.2 / std::sqrt(p);

                    // Idea 2: |prefactor| * exp(-mu * |A-B|^2) * (|P-A| + s)^l_i * (|P-B| + s)^l_j,
                    // s about the width of the pair's charge cloud. Strict for two s shells
                    // (F_0 <= 1); for p and d an estimate, and the K_ref check decides.
                    bound += pb * (int_pow(da + s, sa.l) * int_pow(db + s, sb.l));
                }
            }
            // Bound on the largest |A| times the terms in a row or column of A.
            bound *= std::max(ncart(la), ncart(lb));
            pair.bound = bound;
            ++data.all_shell_pairs;
            if (pair.nprim > 0)
                data.pairs.push_back(pair);
        }
    }

    // Idea 5: order the shell pairs by class (ss, ps, pp, ds, dp, dd) so that
    // each class is one contiguous range with its own kernel. The sort is
    // stable, so pairs keep their (i, j) order inside a class. The primitive
    // pairs stay where they are; ShellPair::prim_offset still finds them.
    auto class_of = [&sys](const ShellPair &pair) {
        return pair_class(sys.shells[pair.i].l, sys.shells[pair.j].l);
    };
    std::stable_sort(data.pairs.begin(), data.pairs.end(),
                     [&class_of](const ShellPair &a, const ShellPair &b) { return class_of(a) < class_of(b); });
    // for (const ShellPair &pair : data.pairs) {  // as1
    //     if (class_of(pair) == PAIR_SS)
    //         ++data.n_ss;
    //     else if (class_of(pair) == PAIR_PS)
    //         ++data.n_ps;
    // }
    for (const ShellPair &pair : data.pairs)
        ++data.class_offset[class_of(pair) + 1];
    for (int c = 0; c < NPAIR_CLASSES; ++c)
        data.class_offset[c + 1] += data.class_offset[c];
    return data;
}

void print_pair_data(const PairData &data)
{
    const double bytes = data.prims.size() * sizeof(PrimPair) + data.hermite_E.size() * sizeof(double) +
                         data.pairs.size() * sizeof(ShellPair);
    printf("pair screening (threshold %.0e): %zu of %zu primitive pairs kept (%.1f%% dropped), "
           "%zu of %zu shell pairs kept; pair data %.2f MB\n",
           PRIM_PAIR_THRESHOLD, data.prims.size(), data.all_prim_pairs,
           100.0 * (1.0 - (double)data.prims.size() / data.all_prim_pairs), data.pairs.size(),
           data.all_shell_pairs, bytes / 1e6);
    // printf("pair classes: %zu ss, %zu ps, %zu other shell pairs\n", data.n_ss, data.n_ps,
    //        data.pairs.size() - data.n_ss - data.n_ps);  // as1
    const int *n = data.class_offset;
    printf("pair classes: %d ss, %d ps, %d pp, %d ds, %d dp, %d dd shell pairs\n", n[1] - n[0], n[2] - n[1],
           n[3] - n[2], n[4] - n[3], n[5] - n[4], n[6] - n[5]);
}
