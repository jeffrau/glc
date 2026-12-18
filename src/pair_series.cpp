#include "pair_series.hpp"
#include "pair_target.hpp"
#include "formal_subspace.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace glc {
namespace {
using pair_detail::Operators;
using Intervals = std::vector<PairSpectrum::Interval>;

Real separation(Real e, const Intervals &bands) {
    Real d = std::numeric_limits<Real>::infinity();
    for (auto [lo, hi] : bands)
        d = std::min(d, std::max({lo - e, e - hi, Real(0)}));
    return d;
}

// P projects onto one bare pair energy. Only P H_1 P determines its
// first-order splitting. The full sparse matrices enter the recursion.
struct ShellBasis {
    int size;
    std::vector<int> rows;
    Eigen::SelfAdjointEigenSolver<Matrix> eig;
    ShellBasis(const Operators &op, Real e, int d) : size(d) {
        std::vector<int> index(d, -1);
        for (int i = 0; i < d; ++i)
            if (op.diagonal[i] == e) {
                index[i] = rows.size();
                rows.push_back(i);
            }
        if (rows.empty())
            return;
        Matrix a = Matrix::Zero(rows.size(), rows.size());
        for (int col : rows)
            for (Sparse::InnerIterator t(op.h[0], col); t; ++t)
                if (t.row() < d && index[t.row()] >= 0)
                    a(index[t.row()], index[col]) = t.value();
        eig.compute(a);
        if (eig.info() != Eigen::Success)
            throw std::runtime_error("pair splitting eigensolver failed");
    }
    Vector state(int i, int d) const {
        Vector x = Vector::Zero(d);
        for (int k = 0; k < int(rows.size()); ++k)
            x[rows[k]] = eig.eigenvectors()(k, i);
        return x;
    }
    int count(int i, Real eps) const {
        const auto &w = eig.eigenvalues();
        int j = i + 1;
        while (j < w.size() && w[j] - w[i] <= eps)
            ++j;
        return j - i;
    }
    Real gap(int first, int count) const {
        const auto &w = eig.eigenvalues();
        Real g = std::numeric_limits<Real>::infinity();
        if (first)
            g = w[first] - w[first - 1];
        int end = first + count;
        if (end < w.size())
            g = std::min(g, w[end] - w[end - 1]);
        return g;
    }
    int match(const ShellBasis &large, int i, int m, Real eps) const {
        if (rows.empty() || rows.size() < std::size_t(m))
            return -1;
        // Require the *smallest* squared principal overlap to exceed 1/2.
        // A large trace can conceal a missing polarization.
        Matrix projections = eig.eigenvectors().adjoint() *
                             large.eig.eigenvectors().middleCols(i, m).topRows(rows.size());
        for (int j = 0; j < int(rows.size());) {
            int k = count(j, eps);
            if (k == m) {
                auto part = projections.middleRows(j, m);
                if (part.squaredNorm() > m * Real(.5)) {
                    Eigen::SelfAdjointEigenSolver<Matrix> gram(part.adjoint() * part,
                                                               Eigen::EigenvaluesOnly);
                    if (gram.info() == Eigen::Success && gram.eigenvalues()[0] > Real(.5))
                        return j;
                }
            }
            j += k;
        }
        return -1;
    }
};

using Polynomial = std::vector<Matrix>;
Polynomial multiply(const Polynomial &a, const Polynomial &b) {
    Polynomial result(a.size(), Matrix::Zero(a.front().rows(), b.front().cols()));
    for (std::size_t n = 0; n < a.size(); ++n)
        for (std::size_t k = 0; k <= n; ++k)
            result[n].noalias() += a[k] * b[n - k];
    return result;
}

// The frame is orthonormal as a series. Sum the outer products over the
// complete unresolved eigenspace. An exact zero prefix of the whole source
// can extend the known amplitude, unlike cancellation in one projection.
void residue(PairPole &pole, const Polynomial &f, const Polynomial &u) {
    pole.vector_order = int(u.size()) - 1;
    if (f.empty())
        return;
    int n = int(f.size()) - 1, m = pole.vector_order, first = 0;
    while (first <= n && f[first].isZero(0))
        ++first;
    const int K = pole.amplitude_order = std::min(n, m + first);
    int count = f[0].cols();
    Polynomial a(K + 1, Matrix::Zero(u[0].cols(), count));
    for (int k = first; k <= K; ++k)
        for (int j = 0; j <= std::min(k - first, m); ++j)
            a[k].noalias() += u[j].adjoint() * f[k - j];
    int start = first;
    while (start <= K && a[start].isZero(0))
        ++start;
    int top = K + start;
    pole.tensor.assign(top + 1, Matrix::Zero(count, count));
    for (int k = 2 * start; k <= top; ++k) {
        for (int j = start; j <= k - start; ++j)
            pole.tensor[k].noalias() += a[j].adjoint() * a[k - j];
        if (!pole.tensor[k].allFinite())
            throw std::runtime_error("nonfinite pole tensor");
    }
}

// U0^dagger U(lambda)=I is intermediate normalization of a complete group.
// Solve HU=UA, eliminating remote bare shells before the complement in the
// current shell. A need not be Hermitian until the Gram metric is included.
std::vector<PairPole> expand(const Operators &op, const ShellBasis &basis, Real bare, int first,
                             int m, bool check_exterior) {
    int d = int(op.diagonal.size()), last = int(op.h.size()) - 1;
    const auto &v = basis.eig.eigenvectors();
    const auto &e = basis.eig.eigenvalues();
    const auto &rows = basis.rows;
    Polynomial u(last + 1, Matrix::Zero(d, m)), a(last + 1, Matrix::Zero(m, m));
    for (int i = 0; i < m; ++i)
        u[0].col(i) = basis.state(first + i, d);
    const Real center = e.segment(first, m).mean();
    a[0].diagonal().setConstant(center);
    for (int n = 1; n <= last; ++n) {
        if (int(rows.size()) != basis.size) {
            Matrix rhs = Matrix::Zero(d, m);
            for (int k = 0; k < n; ++k)
                rhs.noalias() += op.h[k] * u[n - 1 - k] - u[n - 1 - k] * a[k];
            for (int j = 0; j < basis.size; ++j)
                if (op.diagonal[j] != bare)
                    u[n].row(j) = rhs.row(j) / (bare - op.diagonal[j]);
        }
        Matrix b = op.h[0] * u[n];
        for (int k = 1; k <= n; ++k) {
            b.noalias() += op.h[k] * u[n - k];
            if (k < n)
                b.noalias() -= u[n - k] * a[k];
        }
        Matrix projected(rows.size(), m);
        for (int j = 0; j < int(rows.size()); ++j)
            projected.row(j) = b.row(rows[j]);
        Matrix z = v.adjoint() * projected;
        a[n] = z.middleRows(first, m);
        for (int j = 0; j < z.rows(); ++j) {
            if (j >= first && j < first + m)
                z.row(j).setZero();
            else
                z.row(j) /= center - e[j];
        }
        projected.noalias() = v * z;
        for (int j = 0; j < int(rows.size()); ++j)
            u[n].row(rows[j]) = projected.row(j);
        if (!u[n].allFinite())
            throw std::runtime_error("nonfinite pole frame");
    }
    Polynomial root(last + 1, Matrix::Zero(m, m)), inv = root;
    root[0].setIdentity();
    inv[0].setIdentity();
    for (int n = 1; n <= last; ++n) {
        for (int k = 0; k <= n; ++k)
            root[n].noalias() += u[k].adjoint() * u[n - k];
        for (int k = 1; k < n; ++k)
            root[n].noalias() -= root[k] * root[n - k];
        root[n] *= Real(.5);
        for (int k = 1; k <= n; ++k)
            inv[n].noalias() -= root[k] * inv[n - k];
    }
    auto hermitian = multiply(multiply(root, a), inv);
    auto branches = formal::resolve(std::move(hermitian), multiply(u, inv));
    std::vector<PairPole> result;
    for (const auto &group : branches) {
        auto &p = result.emplace_back();
        p.multiplicity = group.branch.multiplicity;
        // With a bare interaction the leading matrix already carries
        // the physical constant term, including the isolated pair energy.
        p.splitting_order = (op.interacting_reference ? 0 : 1 + int(op.scalar.size())) +
                            std::max(0, group.branch.splitting_order);
        if (!op.interacting_reference) {
            p.energy = {bare};
            p.energy.insert(p.energy.end(), op.scalar.begin(), op.scalar.end());
        }
        auto &coeff = group.branch.energy.c;
        p.energy.insert(p.energy.end(), coeff.begin(), coeff.end());
        residue(p, op.sources, group.frame);
        if (check_exterior) {
            // Check the entire leading projector through the available order,
            // even if a later split limits individual vector coefficients.
            for (int n = 0; n <= last; ++n) {
                Matrix y = Matrix::Zero(op.exterior.front().rows(), m);
                for (int k = 0; k <= n; ++k)
                    y.noalias() += op.exterior[k] * u[n - k];
                if (!y.allFinite())
                    throw std::runtime_error("nonfinite exterior residual");
                p.leakage = std::max(p.leakage, y.norm() / (1 + a[n].norm()));
            }
        }
    }
    return result;
}

Real drift(const PairPole &x, const PairPole &y) {
    if (x.multiplicity != y.multiplicity || x.splitting_order != y.splitting_order ||
        x.tensor.size() != y.tensor.size() || x.energy.size() != y.energy.size())
        return std::numeric_limits<Real>::infinity();
    Real error = 0;
    for (std::size_t n = 0; n < x.energy.size(); ++n)
        error = std::max(error, std::abs(x.energy[n] - y.energy[n]) / (1 + std::abs(x.energy[n])));
    for (std::size_t n = 0; n < x.tensor.size(); ++n)
        error = std::max(error, (x.tensor[n] - y.tensor[n]).norm() / (1 + x.tensor[n].norm()));
    return error;
}
} // namespace

std::vector<PairPole> pair_detail::resolve_poles(Polynomial h, const Polynomial &sources) {
    const auto size = h.at(0).rows();
    Polynomial identity(h.size(), Matrix::Zero(size, size));
    identity[0].setIdentity();
    auto branches = formal::resolve(std::move(h), std::move(identity));
    std::vector<PairPole> poles;
    for (const auto &group : branches) {
        auto &p = poles.emplace_back();
        p.multiplicity = group.branch.multiplicity;
        p.splitting_order = group.branch.splitting_order;
        p.energy = group.branch.energy.c;
        residue(p, sources, group.frame);
    }
    return poles;
}

bool pair_detail::solve_series(const Operators &op, PairSeries &out) {
    bool retry = false;
    for (auto &shell : out.shells) {
        ShellBasis large(op, shell.bare_energy, op.diagonal.size());
        ShellBasis small(op, shell.bare_energy, op.small);
        const auto &w = large.eig.eigenvalues();
        const Real eps = 1e-11L * (1 + w.cwiseAbs().maxCoeff());
        for (int begin = 0; begin < w.size();) {
            const int i = begin, multiplicity = large.count(i, eps);
            begin += multiplicity;
            Real e = w.segment(i, multiplicity).mean();
            if (separation(e, shell.continuum) <= eps)
                continue;
            auto reject = [&](const char *why, bool radius_dependent) {
                shell.rejected.push_back({e, why});
                retry |= radius_dependent;
            };
            Real margin = separation(e, shell.enclosure);
            if (margin <= eps) {
                reject("continuum_enclosure", false);
                continue;
            }
            int j = small.match(large, i, multiplicity, eps);
            if (j < 0 || small.gap(j, multiplicity) <= eps) {
                reject("no_matching_cutoff_subspace", true);
                continue;
            }
            Real shift = std::abs(e - small.eig.eigenvalues().segment(j, multiplicity).mean());
            Real residual = 0;
            for (int k = 0; k < multiplicity; ++k)
                residual += (op.exterior[0] * large.state(i + k, op.diagonal.size())).squaredNorm();
            Real isolation = std::min(margin, large.gap(i, multiplicity) / 2);
            if (isolation <= eps + shift + std::sqrt(residual)) {
                reject("unresolved_splitting", isolation > eps);
                continue;
            }
            auto poles = expand(op, large, shell.bare_energy, i, multiplicity, true);
            auto comparison = expand(op, small, shell.bare_energy, j, multiplicity, false);
            if (poles.size() != comparison.size()) {
                reject("cutoff_multiplicity", true);
                continue;
            }
            for (std::size_t k = 0; k < poles.size(); ++k) {
                auto &pole = poles[k];
                pole.isolation = isolation;
                pole.cutoff_error = drift(pole, comparison[k]);
                if (pole.cutoff_error > out.tolerance || pole.leakage > out.tolerance) {
                    reject(pole.leakage > out.tolerance ? "exterior_residual" : "cutoff_drift", true);
                    continue;
                }
                bool below = &shell == &out.shells.front() && e < shell.continuum.front()[0];
                bool above = &shell == &out.shells.back() && e > shell.continuum.back()[1];
                pole.status = below ? "bound" : above ? "antibound" : "in_gap";
                shell.poles.push_back(std::move(pole));
            }
        }
    }
    return retry;
}
} // namespace glc
