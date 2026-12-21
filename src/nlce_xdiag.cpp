#include "nlce_space.hpp"
#ifdef GLC_HAVE_XDIAG
#include <random>
#include <xdiag/linalg/lobpcg/lobpcg.hpp>
#endif

namespace glc::experimental {
bool has_xdiag() noexcept {
#ifdef GLC_HAVE_XDIAG
    return true;
#else
    return false;
#endif
}

namespace nlce_detail {
#ifndef GLC_HAVE_XDIAG
GroundPair xdiag_lowest(const Projection &, bool, int) {
    throw std::invalid_argument("NLCE: build with GLC_WITH_XDIAG=ON to enable solver=xdiag");
}
#else
namespace {
using Vector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;

// Sum of local induced 1-norms bounds the spectral norm, in physical units.
// LOBPCG tests an absolute residual, so iterate on H/scale.
Real scale_of(const Problem &h) {
    Real scale = 0;
    for (const auto &a : h.terms) {
        // Measure the summed columns, including on a cache miss. Adding
        // norms of cancelling factors would change the residual tolerance.
        Real norm = a.op->norm;
        if (a.op->source && a.op->offsets.empty())
            for (int x = 0; x < a.op->dimension; ++x) {
                Real sum = 0;
                a.op->column(x, [&](int, Complex z) { sum += std::abs(z); });
                norm = std::max(norm, sum);
            }
        scale += norm;
    }
    if (!(scale > 0 && std::isfinite(scale)))
        throw IterationFailure("invalid Hamiltonian scale");
    return scale;
}

// Check in the full product basis, independently of the orbit shortcut
// and double-precision arithmetic used in the multiply callback.
Real verify(const Projection &p, Vector &psi, Real scale, Real ritz, Real &level) {
    const Real norm = psi.norm();
    if (!(std::abs(norm - 1) < 1e-10L))
        throw IterationFailure("invalid Ritz vector norm");
    psi /= norm;
    Vector y = Vector::Zero(psi.size());
    for (auto &a : p.space.h.terms)
        for (int x : p.indices)
            if (psi[x] != Complex{})
                p.space.column(a, x, [&](int i, Complex z) { y[i] += (z / scale) * psi[x]; });
    Real mu = psi.dot(y).real();
    Real residual = (y - mu * psi).norm();
    if (!(residual <= 2e-12L && std::abs(mu - ritz) <= 2e-12L))
        throw IterationFailure("Ritz pair failed the product-basis residual check");
    level = scale * mu;
    return residual;
}

template <class T> GroundPair lowest(const Projection &p, int max_iterations, bool retry) {
    using Block = arma::Mat<T>;
    auto &s = p.space;
    const Real scale = scale_of(s.h);
    std::vector<int> reps(p.dimension, -1);
    for (int x : p.indices)
        if (p.label[x] >= 0)
            reps[p.label[x]] = x;
    check(std::find(reps.begin(), reps.end(), -1) == reps.end(), "incomplete projected basis");
    // In each orbit all columns make the same contribution after
    // projection. The orbit size is 1/amplitude[x]^2, so one exact
    // representative with the ratio of signed amplitudes suffices.
    auto apply = [&](const Block &v, Block &w) {
        w.zeros();
        for (const auto &a : s.h.terms)
            for (int i = 0; i < p.dimension; ++i) {
                int x = reps[i];
                s.column(a, x, [&](int y, Complex z) {
                    int j = p.label[y];
                    if (j < 0)
                        return;
                    const Real factor = (p.amplitude[y] / p.amplitude[x]) / scale;
                    T value;
                    if constexpr (std::is_same_v<T, double>)
                        value = double(z.real() * factor);
                    else
                        value = T(double(z.real() * factor), double(z.imag() * factor));
                    for (arma::uword c = 0; c < v.n_cols; ++c)
                        w(j, c) += value * v(i, c);
                });
            }
    };
    auto dot = [](const Block &x, const Block &y) -> Block { return x.t() * y; };
    // Two requested levels, two guard columns. Never use a single start
    // to infer multiplicity. Keep random state private to each solve.
    Block x(p.dimension, retry ? std::min(6, p.dimension / 5) : 4);
    std::mt19937_64 gen((retry ? 0x73706563ULL : 0x6e6c6365ULL) + p.dimension);
    std::normal_distribution<double> normal;
    for (auto &z : x) {
        if constexpr (std::is_same_v<T, double>)
            z = normal(gen);
        else
            z = T{normal(gen), normal(gen)};
    }
    // On a fresh start require all guard vectors to converge as well.
    // XDiag returns its best mean-residual block, which can differ from
    // the final block that passed the test on the first two columns.
    auto out = xdiag::linalg::lobpcg(apply, dot, x, retry ? x.n_cols : 2, retry ? 1e-13 : 2e-14,
                                     max_iterations - 1);
    if (out.criterion != "converged")
        throw IterationFailure("LOBPCG did not converge (" + out.criterion + ")");
    GroundPair pair;
    pair.iterations = Size(out.niterations);
    for (int k = 0; k < 2; ++k) {
        Vector psi = Vector::Zero(s.d);
        for (int i : p.indices)
            if (p.label[i] >= 0)
                psi[i] = p.amplitude[i] * Complex(x(p.label[i], k));
        auto residual = verify(p, psi, scale, out.eigenvalues[k], pair.levels[k]);
        pair.relative_residual = std::max(pair.relative_residual, residual);
        if (k == 0)
            pair.ground = std::move(psi);
        else if (!(std::abs(pair.ground.dot(psi)) < 1e-10L))
            throw IterationFailure("nonorthogonal Ritz vectors");
    }
    pair.uncertainty =
        scale * (8 * pair.relative_residual + 128 * std::numeric_limits<double>::epsilon());
    if (pair.levels[1] < pair.levels[0] - pair.uncertainty)
        throw IterationFailure("unordered Ritz values");
    return pair;
}
} // namespace
GroundPair xdiag_lowest(const Projection &p, bool real, int max_iterations) {
    auto run = [&](bool retry) {
        try {
            return real ? lowest<double>(p, max_iterations, retry)
                        : lowest<std::complex<double>>(p, max_iterations, retry);
        } catch (const xdiag::Error &e) {
            throw IterationFailure(e.what());
        }
    };
    try {
        return run(false);
    } catch (const IterationFailure &) {
        if (max_iterations < 2)
            throw;
        auto result = run(true);
        result.restarted = true;
        return result;
    }
}
#endif
} // namespace nlce_detail
} // namespace glc::experimental
