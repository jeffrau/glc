#include "coupled.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace glc::experimental {
namespace {
using Poly = std::vector<Matrix>;

Poly multiply(const Poly &a, const Poly &b) {
    Poly c(a.size(), Matrix::Zero(a.front().rows(), b.front().cols()));
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!a[i].isZero(0))
            for (std::size_t j = 0; j + i < a.size(); ++j)
                if (!b[j].isZero(0))
                    c[i + j].noalias() += a[i] * b[j];
    return c;
}
Poly adjoint(Poly p) {
    for (auto &x : p)
        x.adjointInPlace();
    return p;
}

// Positive polar factor of F^dagger S. Do not assume that the linear
// term of the Gram matrix vanishes for general dressed trials.
Poly polar(const Poly &a) {
    auto root = multiply(adjoint(a), a);
    if (!a[0].isIdentity(1e-13L))
        throw std::logic_error("invalid coupled trial frame at order zero");
    Poly u = a;
    for (std::size_t n = 1; n < a.size(); ++n) {
        for (std::size_t k = 1; k < n; ++k)
            root[n].noalias() -= root[k] * root[n - k];
        root[n] *= Real(.5);
        for (std::size_t k = 1; k <= n; ++k)
            u[n].noalias() -= u[n - k] * root[k];
    }
    return u;
}

// S contains Xbar_i|Omega> and Xbar_i Xbar_j|Omega>, including unit-step
// doubles for higher spins. A block creation operator is |level><vacuum|.
void trials(Poly &s, const std::vector<Vector> &ground, const std::vector<Raise> &raise,
            const PairBasis &basis, int first = 0) {
    const int b = raise.size();
    const int d = ground.front().size();
    std::vector<std::vector<Complex>> mean(b, std::vector<Complex>(s.size()));
    for (int i = 0; i < b; ++i) {
        for (std::size_t n = 0; n < s.size(); ++n) {
            for (int r = 0; r < d; ++r)
                if (int dest = raise[i][r]; dest >= 0)
                    s[n](dest, first + i) += ground[n][r];
            for (std::size_t k = 0; k <= n; ++k)
                mean[i][n] += ground[k].dot(s[n - k].col(first + i));
        }
        for (std::size_t n = 0; n < s.size(); ++n)
            for (std::size_t k = 1; k <= n; ++k)
                s[n].col(first + i) -= mean[i][k] * ground[n - k];
    }
    int col = first + b;
    for (auto [i, j] : basis.pairs) {
        for (std::size_t n = 0; n < s.size(); ++n) {
            for (int r = 0; r < d; ++r)
                if (int dest = raise[i][r]; dest >= 0)
                    s[n](dest, col) += s[n](r, first + j);
            for (std::size_t k = 1; k <= n; ++k)
                s[n].col(col) -= mean[i][k] * s[n - k].col(first + j);
        }
        ++col;
    }
}

// Screen before forming either projector. Require separation across
// both cuts, even for apparent accidental zeros of the summed perturbation.
void certify(const PairBasis &basis, const std::vector<Real> &energy) {
    std::vector<int> label(energy.size(), 3);
    for (int s = 0; s < 3; ++s)
        for (int row : basis.states[s])
            label.at(row) = s;
    for (int s = 0; s < 3; ++s)
        for (int i : basis.states[s])
            for (int j = 0; j < int(energy.size()); ++j) {
                if (s == label[j])
                    continue;
                Real scale = std::max(std::abs(energy[i]), std::abs(energy[j]));
                if (std::abs(energy[i] - energy[j]) <= 1e-13L * scale) {
                    std::ostringstream msg;
                    msg << "coupled reference resonance between grade " << s << " state " << i
                        << " and " << (label[j] == 3 ? "excluded" : "other retained") << " state "
                        << j << " at energy " << energy[i];
                    throw std::runtime_error(msg.str());
                }
            }
}

Poly project(const std::vector<Real> &energy, const Sparse &v, const std::vector<int> &retained,
             std::size_t order, const Poly &sources, bool rotate, std::size_t probe_count,
             Poly &f) {
    auto frame = finite_sector_frame(energy, v, retained, {}, order, sources);
    Poly root;
    auto h =
        hermitian_sector(frame.effective, frame.metric_delta, sources.empty() ? nullptr : &root);
    if (!sources.empty()) {
        auto overlap = multiply(adjoint(std::move(root)), frame.transitions);
        if (probe_count)
            for (auto &x : overlap)
                f.emplace_back(x.rightCols(probe_count));
        if (rotate) {
            for (auto &x : overlap)
                x.conservativeResize(Eigen::NoChange, retained.size());
            auto u = polar(overlap);
            auto left = adjoint(u);
            h = multiply(left, multiply(h, u));
            if (!f.empty())
                f = multiply(left, f);
        }
    }
    return h;
}

std::vector<Raise> spin_steps(const Basis &basis) {
    std::vector<Raise> raise;
    for (int i = 0; i < int(basis.sites.size()); ++i) {
        auto &x = raise.emplace_back(basis.size, -1);
        for (int r = 0; r < basis.size; ++r)
            if (basis.digit(r, i) + 1 < basis.dims[i])
                x[r] = r + basis.strides[i];
    }
    return raise;
}
} // namespace

FinitePair finite_coupled(const PairBasis &basis, const std::vector<Real> &energy, const Sparse &v,
                          std::size_t order, const std::vector<Sparse> &probes,
                          const std::vector<Raise> &raise) {
    const int d = energy.size(), b = basis.states[1].size(), p = basis.pairs.size();
    if (!b || int(raise.size()) != b || !basis.distance.empty() ||
        basis.states[0] != std::vector<int>{0} || v.rows() != d || v.cols() != d ||
        int(basis.states[2].size()) != p)
        throw std::logic_error("coupled calculation needs the full product basis");
    certify(basis, energy);
    FinitePair result;
    result.pairs = basis.pairs;
    result.perturbation_norm = v.norm();
    result.vacuum = Series(order);
    bool exact = true;
    for (Sparse::InnerIterator it(v, 0); it; ++it)
        if (it.row() && it.value() != Complex{})
            exact = false;
    auto vacuum = finite_sector_frame(energy, v, {0}, {}, order);
    for (std::size_t n = 0; n <= order; ++n)
        result.vacuum.c[n] = checked_real(vacuum.effective[n](0, 0), "coupled vacuum");
    const int nt = exact ? 0 : b + p;
    Poly sources;
    if (nt || !probes.empty()) {
        auto omega = finite_vacuum_state(energy, v, order);
        sources.assign(order + 1, Matrix::Zero(d, nt + probes.size()));
        if (nt)
            trials(sources, omega, raise, basis);
        for (std::size_t n = 0; n <= order; ++n)
            for (std::size_t q = 0; q < probes.size(); ++q)
                sources[n].col(nt + q) = probes[q] * omega[n];
    }

    // Canonical Bloch isometry F, then T = F polar(F^dagger S).
    // The same right rotation acts on the Hamiltonian and every source.
    auto sector = [&](bool joint) {
        auto retained = basis.states[1];
        if (joint)
            retained.insert(retained.end(), basis.states[2].begin(), basis.states[2].end());
        Poly f;
        auto h =
            project(energy, v, retained, order, sources, nt != 0, joint ? probes.size() : 0, f);
        for (std::size_t n = 0; n <= order; ++n) {
            h[n].diagonal().array() -= result.vacuum.c[n];
            if (!h[n].allFinite() || (h[n] - h[n].adjoint()).norm() > 1e-9L * (1 + h[n].norm()))
                throw std::runtime_error("coupled Hamiltonian lost Hermiticity");
            h[n] = ((h[n] + h[n].adjoint()) * Real(.5)).eval();
            if (!f.empty()) {
                if (!f[n].allFinite())
                    throw std::runtime_error("nonfinite coupled source");
                result.single_transitions.emplace_back(f[n].topRows(b));
                result.pair_transitions.emplace_back(f[n].bottomRows(p));
            }
        }
        return h;
    };
    auto h = sector(true);
    result.hopping = p ? sector(false) : h;
    for (std::size_t n = 0; n <= order; ++n) {
        result.single_block.emplace_back(h[n].topLeftCorner(b, b));
        result.conversion.emplace_back(h[n].bottomLeftCorner(p, b));
        result.interaction.emplace_back(h[n].bottomRightCorner(p, p));
        subtract_lift(result.interaction.back(), result.hopping[n], basis.pairs);
    }
    return result;
}

FinitePair finite_coupled(const Basis &basis, const std::vector<Real> &energy, const Sparse &v,
                          std::size_t order, const std::vector<Sparse> &probes) {
    PairBasis full;
    full.states[0] = {0};
    full.states[1] = basis.strides;
    auto raise = spin_steps(basis);
    for (int i = 0; i < int(basis.sites.size()); ++i) {
        for (int j = i + (basis.dims[i] == 2); j < int(basis.sites.size()); ++j) {
            full.pairs.emplace_back(i, j);
            full.states[2].push_back(basis.strides[i] + basis.strides[j]);
        }
    }
    return finite_coupled(full, energy, v, order, probes, raise);
}

// The exterior spin f is never touched by V. Its bare single and the
// pairs (f,i) therefore form a separate part of the joint projection.
// Raise f on the *unconditional* dressed vacuum, exactly as in trials().
// Using the ground state with f already present would rotate away G.
Poly exterior_trials(const Basis &basis, const std::vector<Real> &energy, const Sparse &v,
                     std::size_t order) {
    auto ground = finite_vacuum_state(energy, v, order);
    Poly sources(order + 1, Matrix::Zero(basis.size, 1 + basis.sites.size()));
    for (std::size_t n = 0; n <= order; ++n)
        sources[n].col(0) = ground[n];
    trials(sources, ground, spin_steps(basis), PairBasis{}, 1);
    return sources;
}

FinitePair coupled_exterior(const Basis &basis, const std::vector<Real> &shifted, const Sparse &v,
                            std::size_t order, bool two, const Poly &sources) {
    PairBasis labels;
    labels.states[two ? 2 : 1] = {0};
    if (!two)
        labels.states[2] = basis.strides;
    certify(labels, shifted);
    if (two)
        return conditioned_pair(basis, shifted, v, order, 2);
    // The isolated f continuation contributes to h, whereas the joint
    // f diagonal contributes to B. They are generally different.
    const auto single = finite_sector_frame(shifted, v, {0}, {}, order);
    auto retained = basis.strides;
    retained.insert(retained.begin(), 0);
    Poly unused;
    auto joint = project(shifted, v, retained, order, sources, true, 0, unused);
    FinitePair out;
    out.vacuum = Series(order);
    const int b = basis.sites.size();
    for (std::size_t n = 0; n <= order; ++n) {
        auto &h = joint[n];
        if (!h.allFinite() || (h - h.adjoint()).norm() > 1e-9L * (1 + h.norm()))
            throw std::runtime_error("non-Hermitian coupled Ising boundary");
        h = ((h + h.adjoint()) * Real(.5)).eval();
        out.vacuum.c[n] = checked_real(single.effective[n](0, 0), "isolated exterior energy");
        out.single_block.emplace_back(h.topLeftCorner(1, 1));
        out.conversion.emplace_back(h.bottomLeftCorner(b, 1));
        out.hopping.emplace_back(h.bottomRightCorner(b, b));
        out.hopping.back().diagonal().array() -= out.vacuum.c[n];
    }
    return out;
}
} // namespace glc::experimental
