#include "local_symmetry.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <numeric>
#include <stdexcept>

namespace glc::local_detail {
namespace {
using Labels = std::vector<int>;
using RealMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;
using Integer = boost::multiprecision::cpp_int;

Labels strides(const LocalSystem &s) {
    Labels stride;
    int d = 1;
    for (const auto &atom : s.spins) {
        int t = atom.twice_spin;
        if (t < 1 || t > 100 || d > s.dimension() / (t + 1) ||
            (atom.onsite.size() && (atom.onsite.rows() != t + 1 || atom.onsite.cols() != t + 1)))
            return {};
        stride.push_back(d);
        d *= t + 1;
    }
    return d == s.dimension() ? stride : Labels{};
}

// Test the actual construction, including any edits since Block::compile.
// Individual terms must be scalars under global spin rotations. This is a
// sufficient test. An unrecognised cancellation just loses the shortcut.
bool isotropic(const LocalSystem &s, const Labels &stride, RealMatrix &exchange) {
    if (!s.reference || stride.size() < 2)
        return false;
    const auto &ref = *s.reference;
    int n = int(stride.size());
    exchange = RealMatrix::Zero(n, n);
    for (const auto &b : ref.bonds) {
        if (b.a < 0 || b.a >= n || b.b < 0 || b.b >= n ||
            b.exchange != b.exchange(0, 0) * Tensor::Identity())
            return false;
        exchange(b.a, b.b) = exchange(b.b, b.a) = b.exchange(0, 0);
    }
    // Keep the existing disconnected-component basis for independent blocks.
    Labels reached(n);
    reached[0] = 1;
    for (int k = 1; k < n; ++k)
        for (int i = 0; i < n; ++i)
            if (reached[i])
                for (int j = 0; j < n; ++j)
                    reached[j] |= exchange(i, j) != 0;
    if (std::count(reached.begin(), reached.end(), 1) != n)
        return false;
    Model physical;
    physical.atoms = s.spins;
    physical.field = ref.field;
    physical.mu_b = ref.mu_b;
    for (int i = 0; i < n; ++i) {
        auto h = onsite_hamiltonian(physical, i);
        if (h != h(0, 0).real() * Matrix::Identity(h.rows(), h.cols()))
            return false;
    }
    return reference_matches(s);
}

std::vector<Integer> binomial(int n) {
    std::vector<Integer> c(n + 1, 1);
    for (int k = 1; k <= n; ++k)
        c[k] = c[k - 1] * (n - k + 1) / k;
    return c;
}

// Couple a/2 and b/2 to c/2. In the symmetric polynomial representation
// the highest weight contains (x1 y2 - y1 x2)^h. Lower with
// (y1 d/dx1 + y2 d/dx2)^k / k! in integers, then normalize once.
// A zero polynomial coefficient is exactly zero, even at high spin.
RealMatrix clebsch(int a, int b, int c) {
    int h = (a + b - c) / 2;
    auto ca = binomial(a), cb = binomial(b), v = binomial(h);
    v.resize(a + 1);
    for (int i = 1; i <= h; i += 2)
        v[i] = -v[i];
    RealMatrix cg = RealMatrix::Zero(a + 1, b + 1);
    for (int k = 0; k <= c; ++k) {
        Real norm = 0;
        std::vector<Integer> next(a + 1);
        int lo = std::max(0, h + k - b), hi = std::min(a, h + k);
        for (int i = lo; i <= hi; ++i) {
            int j = h + k - i;
            Real u = v[i].convert_to<Real>() / std::sqrt((ca[i] * cb[j]).convert_to<Real>());
            cg(i, j) = u;
            norm += u * u;
            if (i < a)
                next[i + 1] += (a - i) * v[i];
            if (j < b)
                next[i] += (b - j) * v[i];
        }
        for (int i = lo; i <= hi; ++i)
            cg(i, h + k - i) /= std::sqrt(norm);
        v = std::move(next);
        for (auto &x : v)
            x /= k + 1;
    }
    return cg;
}

struct Multiplet {
    int start;
    Labels path;
};
// Columns of a multiplet run from M=J to M=-J. The first physical
// constituent is the fastest product digit, as in Block::compile.
RealMatrix coupling_tree(const LocalSystem &s, std::vector<Multiplet> &multiplets) {
    RealMatrix u = RealMatrix::Ones(1, 1);
    multiplets.push_back({0, {}});
    for (const auto &atom : s.spins) {
        int b = atom.twice_spin, d = int(u.rows());
        RealMatrix next = RealMatrix::Zero(d * (b + 1), d * (b + 1));
        std::vector<Multiplet> paths;
        std::map<std::pair<int, int>, RealMatrix> cache;
        int col = 0;
        for (const auto &old : multiplets) {
            int a = old.path.empty() ? 0 : old.path.back();
            for (int c = std::abs(a - b); c <= a + b; c += 2) {
                auto &cg = cache[{a, c}];
                if (!cg.size())
                    cg = clebsch(a, b, c);
                paths.push_back({col, old.path});
                paths.back().path.push_back(c);
                for (int i = 0; i <= a; ++i)
                    for (int j = 0; j <= b; ++j)
                        if (cg(i, j) != 0)
                            next.col(col + i + j - (a + b - c) / 2).segment(j * d, d) =
                                cg(i, j) * u.col(old.start + i);
                col += c + 1;
            }
        }
        multiplets = std::move(paths);
        u = std::move(next);
    }
    return u;
}

void coupled_frame(const LocalSystem &s, const RealMatrix &exchange, LocalFrame &f) {
    int n = int(s.spins.size()), d = s.dimension();
    std::vector<Multiplet> paths;
    auto tree = coupling_tree(s, paths);
    // A prefix spin is good when each outside spin couples equally to
    // every member of the prefix. Unknown labels must be allowed to mix.
    Labels conserved(n, 1);
    for (int k = 1; k < n - 1; ++k)
        for (int j = k + 1; j < n; ++j)
            for (int i = 1; i <= k; ++i)
                if (exchange(i, j) != exchange(0, j))
                    conserved[k] = 0;
    std::map<Labels, Labels> sectors;
    for (auto &p : paths) {
        for (int k = 0; k < n; ++k)
            if (!conserved[k])
                p.path[k] = -1;
        sectors[p.path].push_back(p.start);
    }
    // Diagonalize only the highest weights and use the same mixing
    // coefficients at every M, including for repeated irreps.
    Eigen::SparseMatrix<Real> sparse = s.h0.real().sparseView(0, 0);
    struct Level {
        Real energy;
        int m, col;
        Labels path;
    };
    std::vector<Level> levels;
    for (const auto &[path, starts] : sectors) {
        int l = path.back(), copies = int(starts.size());
        RealMatrix top = tree(Eigen::placeholders::all, starts);
        RealMatrix reduced = top.transpose() * (sparse * top);
        Eigen::SelfAdjointEigenSolver<RealMatrix> es(reduced);
        if (es.info() != Eigen::Success)
            throw std::runtime_error("coupled spin eigensolver failed");
        for (int k = 0; k <= l; ++k) {
            Labels cols;
            for (int r = 0; r < copies; ++r) {
                int col = starts[r] + k;
                cols.push_back(col);
                levels.push_back({es.eigenvalues()[r], l - 2 * k, col, path});
            }
            if (copies > 1)
                tree(Eigen::placeholders::all, cols) =
                    (tree(Eigen::placeholders::all, cols) * es.eigenvectors()).eval();
        }
    }
    std::stable_sort(levels.begin(), levels.end(),
                     [](const auto &a, const auto &b) { return a.energy < b.energy; });
    f.rotation.resize(d, d);
    f.energies.resize(d);
    for (int i = 0; i < d; ++i) {
        const auto &level = levels.at(i);
        f.rotation.col(i) = tree.col(level.col);
        f.energies[i] = level.energy;
        f.coupled_spins.push_back(level.path);
        f.twice_m.push_back(level.m);
    }
}

bool conserved(const Matrix &h, const Labels &labels) {
    for (int j = 0; j < h.cols(); ++j)
        for (int i = 0; i < h.rows(); ++i)
            if (labels[i] != labels[j] && h(i, j) != Complex{})
                return false;
    return true;
}

// Work with a commuting subset. A missing generator can only make the
// resulting sectors larger. In particular a spin flip interchanging M
// and -M must not mix the definite-M basis.
void discover(const LocalSystem &s, const Labels &stride, LocalFrame &f) {
    int d = s.dimension(), n = int(stride.size());
    Labels charge(d), parity(d);
    for (int i = 0; i < d; ++i) {
        int down = n ? 0 : i;
        for (int a = 0; a < n; ++a) {
            int t = s.spins[a].twice_spin, digit = i / stride[a] % (t + 1);
            down += digit;
            charge[i] += t - 2 * digit;
        }
        parity[i] = down % 2 ? -1 : 1;
    }
    if (n && conserved(s.h0, charge))
        f.twice_m = charge;
    else if (n && tilted_frame(s, charge, f))
        return;
    else if (conserved(s.h0, parity))
        f.parity = parity;
    auto consider = [&](std::string name, Labels p) {
        for (int i = 0; i < d; ++i) {
            if ((!f.twice_m.empty() && charge[i] != charge[p[i]]) ||
                (!f.parity.empty() && parity[i] != parity[p[i]]))
                return;
            for (const auto &g : f.involutions)
                if (g.permutation[p[i]] != p[g.permutation[i]])
                    return;
        }
        if (permutation_character(s.h0, p) != 1)
            return;
        f.involutions.push_back({std::move(name), std::move(p), {}});
    };
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b) {
            int radix = s.spins[a].twice_spin + 1;
            if (s.spins[b].twice_spin + 1 != radix)
                continue;
            Labels p(d);
            for (int i = 0; i < d; ++i)
                p[i] =
                    i + (i / stride[a] % radix - i / stride[b] % radix) * (stride[b] - stride[a]);
            consider("swap_" + std::to_string(a) + "_" + std::to_string(b), std::move(p));
        }
    Labels reverse(d);
    std::iota(reverse.rbegin(), reverse.rend(), 0);
    consider(n ? "spin_flip" : "basis_reversal", std::move(reverse));
}

// Each orbit of commuting involutions is a binary cube. Adding an
// independent generator doubles its size. The characters of the cube
// give an orthonormal basis with a definite sign for every generator.
void discrete_frame(const Matrix &h, LocalFrame &f) {
    int d = int(h.rows());
    Eigen::SparseMatrix<Complex> basis(d, d);
    Labels index(d, -1);
    for (int seed = 0; seed < d; ++seed) {
        if (index[seed] >= 0)
            continue;
        Labels orbit{seed};
        index[seed] = 0;
        for (const auto &g : f.involutions) {
            if (index[g.permutation[seed]] >= 0)
                continue;
            int size = int(orbit.size());
            for (int i = 0; i < size; ++i) {
                int row = g.permutation[orbit[i]];
                index[row] = int(orbit.size());
                orbit.push_back(row);
            }
        }
        auto character = [](unsigned a, unsigned b) { return std::popcount(a & b) % 2 ? -1 : 1; };
        Real scale = 1 / std::sqrt(Real(orbit.size()));
        for (int col : orbit) {
            for (int row : orbit)
                basis.insert(row, col) = scale * character(index[row], index[col]);
            for (auto &g : f.involutions) {
                if (g.signs.empty())
                    g.signs.resize(d);
                g.signs[col] = character(index[g.permutation[seed]], index[col]);
            }
        }
    }
    basis.makeCompressed();
    Matrix reduced = basis.adjoint() * (h * basis);
    for (const auto &g : f.involutions)
        for (int j = 0; j < d; ++j)
            for (int i = 0; i < d; ++i)
                if (g.signs[i] != g.signs[j])
                    reduced(i, j) = 0;
    diagonalize(reduced, f);
    for (auto &g : f.involutions) {
        auto signs = g.signs;
        for (int c = 0; c < d; ++c) {
            Eigen::Index i;
            f.rotation.col(c).cwiseAbs().maxCoeff(&i);
            g.signs[c] = signs[i];
        }
    }
    f.rotation = (basis * f.rotation).eval();
}

// A constituent is a spectator outside the prefix and a rank-one
// tensor inside. At a coupling step with unchanged parent and child
// spins the projection onto the new total can vanish (Landé factor).
bool allowed(const Labels &p, const Labels &q, int a, int m, int z, int axis,
             const LocalSystem &s) {
    if (std::abs(m - z) != (axis == 2 ? 0 : 2))
        return false;
    if (axis == 2 && !m && p.back() == q.back())
        return false;
    auto square = [](int j) { return std::int64_t(j) * (j + 2); };
    for (int k = 0; k < int(p.size()); ++k) {
        if (p[k] < 0 || q[k] < 0)
            continue;
        if (a > k) {
            if (p[k] != q[k])
                return false;
            continue;
        }
        if (std::abs(p[k] - q[k]) > 2 || p[k] + q[k] < 2)
            return false;
        if (k && p[k] == q[k] && p[k - 1] >= 0 && p[k - 1] == q[k - 1]) {
            auto diff = square(p[k - 1]) - square(s.spins[k].twice_spin);
            if (square(p[k]) + (a == k ? -diff : diff) == 0)
                return false;
        }
    }
    return true;
}

// Never infer tensor rank from an operator name. Compare every entry,
// including zeros, against a freshly generated physical spin component.
bool spin_component(const Matrix &q, int stride, const Matrix &spin, Real sign) {
    int d = int(spin.rows());
    for (int j = 0; j < q.cols(); ++j)
        for (int i = 0; i < q.rows(); ++i) {
            Complex expected{};
            if (i % stride == j % stride && i / (stride * d) == j / (stride * d))
                expected = sign * spin(i / stride % d, j / stride % d);
            if (q(i, j) != expected)
                return false;
        }
    return true;
}
void select_vector(const LocalSystem &s, const LocalFrame &f, const Matrix &q, Matrix &result) {
    auto stride = strides(s);
    for (int a = 0; a < int(stride.size()); ++a) {
        auto spin = spin_matrices(s.spins[a].twice_spin);
        for (int k = 0; k < 3; ++k) {
            if (!spin_component(q, stride[a], spin[k], 1) &&
                !spin_component(q, stride[a], spin[k], -1))
                continue;
            for (int j = 0; j < q.cols(); ++j)
                for (int i = 0; i < q.rows(); ++i) {
                    int m = f.twice_m[i], z = f.twice_m[j];
                    // Longitudinal and transverse pieces can coexist
                    // when the common U(1) axis is tilted.
                    const auto &axis = f.quantization_axis;
                    bool parallel = !axis[(k + 1) % 3] && !axis[(k + 2) % 3];
                    if ((m == z ? axis[k] == 0 : parallel || std::abs(m - z) != 2) ||
                        (!f.coupled_spins.empty() &&
                         !allowed(f.coupled_spins[i], f.coupled_spins[j], a, m, z, k, s)))
                        result(i, j) = 0;
                }
            return;
        }
    }
}
} // namespace

void adapt_local_frame(const LocalSystem &s, LocalFrame &f) {
    auto stride = strides(s);
    RealMatrix exchange;
    if (isotropic(s, stride, exchange)) {
        coupled_frame(s, exchange, f);
        return;
    }
    discover(s, stride, f);
    if (f.rotation.size())
        return;
    if (f.involutions.empty())
        diagonalize(s.h0, f);
    else
        discrete_frame(s.h0, f);
    // The support eigensolver never mixes different exact charges.
    auto reorder = [&](Labels &values) {
        if (values.empty())
            return;
        auto original = values;
        for (int c = 0; c < s.dimension(); ++c) {
            Eigen::Index i;
            f.rotation.col(c).cwiseAbs().maxCoeff(&i);
            values[c] = original[i];
        }
    };
    reorder(f.twice_m);
    reorder(f.parity);
}

Matrix rotate_local(const LocalSystem &s, const LocalFrame &f, const Matrix &q) {
    Matrix result = f.rotation.adjoint() * q * f.rotation;
    if (!f.twice_m.empty())
        select_vector(s, f, q, result);
    for (const auto &g : f.involutions) {
        int sign = permutation_character(q, g.permutation);
        if (sign)
            for (int j = 0; j < q.cols(); ++j)
                for (int i = 0; i < q.rows(); ++i)
                    if (g.signs[i] * g.signs[j] != sign)
                        result(i, j) = 0;
    }
    return result;
}
} // namespace glc::local_detail
