#include "glc/pade.hpp"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
namespace glc {
namespace {
// Each edge of the upper hull of (k, log |c_k|) balances its endpoints
// in y = scale*x. Changing x units shifts all slopes by the same amount.
struct Vertex {
    std::size_t k;
    Real height;
};
Real slope(Vertex a, Vertex b) {
    return (b.height - a.height) / Real(b.k - a.k);
}
std::vector<Vertex> upper_hull(const Series &s, std::size_t order) {
    std::vector<Vertex> hull;
    for (std::size_t k = 0; k <= order; ++k) {
        if (!std::isfinite(s.c[k]))
            throw std::invalid_argument("nonfinite approximant coefficient");
        if (s.c[k] == 0)
            continue;
        Vertex p{k, std::log(std::abs(s.c[k]))};
        while (hull.size() > 1 &&
               slope(hull.back(), p) >= slope(hull[hull.size() - 2], hull.back()))
            hull.pop_back();
        hull.push_back(p);
    }
    return hull;
}

// For an edge starting at i, F(x) = c_i * scale^(-i) * G(scale*x).
// Keep the amplitude factored so even a large scale need never be raised
// to the leading power. The first edge reproduces the original scaling.
struct FitSeries {
    std::vector<Real> c;
    Real scale = 1, amplitude = 1;
    std::ptrdiff_t anchor = 0;

    bool normalize(const Series &s, std::size_t order, std::size_t i, Real unit) {
        if (!std::isfinite(unit) || unit <= 0)
            return false;
        scale = unit;
        anchor = std::ptrdiff_t(i);
        amplitude = s.c[i] == 0 ? Real(1) : s.c[i];
        c.resize(order + 1);
        for (std::size_t k = 0; k <= order; ++k) {
            c[k] = s.c[k] / amplitude;
            for (auto j = i; j < k; ++j)
                c[k] /= scale;
            for (auto j = k; j < i; ++j)
                c[k] *= scale;
            if (!std::isfinite(c[k]) || (c[k] == 0 && s.c[k] != 0))
                return false;
        }
        return true;
    }

    // For a polynomial of y, restore coefficient k as a_k * factor * scale^(k+offset).
    void restore(std::vector<Real> &coefficients, std::ptrdiff_t offset = 0,
                 Real factor = 1) const {
        for (std::size_t k = 0; k < coefficients.size(); ++k) {
            auto &v = coefficients[k];
            if (v == 0)
                continue;
            v *= factor;
            const auto power = std::ptrdiff_t(k) + offset;
            for (auto j = power; j > 0; --j)
                v *= scale;
            for (auto j = power; j < 0; ++j)
                v /= scale;
            if (!std::isfinite(v) || v == 0)
                throw std::runtime_error("approximant coefficient out of range");
        }
    }

    void restore(std::vector<PoleValue> &positions) const {
        for (auto &z : positions) {
            PoleValue restored(double(z.real() / scale), double(z.imag() / scale));
            if (!std::isfinite(std::abs(restored)) || (restored == PoleValue{} && z != PoleValue{}))
                throw std::runtime_error("approximant root out of range");
            z = restored;
        }
    }
};

// The public coefficients and root diagnostics have double precision. A
// change of units can round a redundant row by a few ulps before the solve
// in Real. Use the same numerical rank criterion for both kinds of fits.
template <class Matrix> auto factor_fit(const Matrix &a) {
    Eigen::FullPivLU<Matrix> lu(a);
    lu.setThreshold(Real(a.rows()) * std::numeric_limits<double>::epsilon());
    return lu;
}

using Dense = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;
using State = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
struct ScaledFit {
    FitSeries series;
    State solution;
    Real condition = 1, cancellation_scale = 1;
};

template <class Build>
ScaledFit best_fit(const Series &input, std::size_t order, std::size_t size, Real tolerance,
                   const char *defective, const char *unstable, Build build) {
    const auto hull = upper_hull(input, order);
    std::optional<ScaledFit> best;
    bool usable = false, full_rank = false;
    auto scale_at = [&](std::size_t edge) {
        if (hull.size() < 2)
            return Real(1);
        const auto i = hull[edge].k, j = hull[edge + 1].k;
        return std::pow(std::abs(input.c[j] / input.c[i]), Real(1) / Real(j - i));
    };
    const Real first_scale = scale_at(0);
    // Prefer the last edge for scalar systems (condition always one).
    // This keeps the final coefficient visible to the root calculation.
    const auto count = hull.size() > 1 ? hull.size() - 1 : 1;
    for (std::size_t edge = count; edge-- > 0;) {
        const auto i = hull.empty() ? 0 : hull[edge].k;
        const Real scale = edge ? scale_at(edge) : first_scale;
        ScaledFit fit;
        if (!fit.series.normalize(input, order, i, scale))
            continue;
        // Express the original cancellation tolerance in the solve variable.
        fit.cancellation_scale = scale / first_scale;
        usable = true;
        if (!size)
            return fit;
        Dense a = Dense::Zero(size, size);
        State b(size);
        build(fit.series.c, a, b);
        auto lu = factor_fit(a);
        if (lu.rank() != a.rows())
            continue;
        // Searching several scales can turn a few ulps of input rounding
        // into a last pivot just above the rank cutoff. Require the solve
        // to resolve at least one significant bit of the public input.
        fit.condition = lu.rcond();
        if (!(fit.condition > std::numeric_limits<double>::epsilon()))
            continue;
        full_rank = true;
        if (best && fit.condition <= best->condition)
            continue;
        fit.solution = lu.solve(b);
        const Real residual = (a * fit.solution - b).norm();
        if (!std::isfinite(residual) || residual > tolerance * (1 + b.norm()))
            continue;
        if (size == 1)
            return fit;
        best = std::move(fit);
    }
    if (!usable)
        throw std::runtime_error("approximant coefficient ratio out of range");
    if (!best)
        throw std::runtime_error(full_rank ? unstable : defective);
    return std::move(*best);
}
} // namespace

static Real polynomial(const std::vector<Real> &c, Real x) {
    Real y = 0;
    for (auto i = c.rbegin(); i != c.rend(); ++i)
        y = y * x + *i;
    return y;
}
static std::vector<std::complex<double>> roots(std::vector<Real> c) {
    Real scale = 0;
    for (auto x : c)
        scale = std::max(scale, std::abs(x));
    while (c.size() > 1 && std::abs(c.back()) <= 1e-15L * scale)
        c.pop_back();
    int n = int(c.size()) - 1;
    if (n < 1)
        return {};
    Eigen::MatrixXd companion = Eigen::MatrixXd::Zero(n, n);
    for (int i = 1; i < n; ++i)
        companion(i, i - 1) = 1;
    for (int i = 0; i < n; ++i)
        companion(i, n - 1) = -double(c[i] / c[n]);
    Eigen::EigenSolver<Eigen::MatrixXd> es(companion, false);
    if (es.info() != Eigen::Success)
        throw std::runtime_error("polynomial root calculation failed");
    std::vector<std::complex<double>> out;
    for (int i = 0; i < n; ++i)
        out.push_back(es.eigenvalues()[i]);
    return out;
}
Real Pade::evaluate(Real x) const {
    Real den = polynomial(denominator, x), scale = 0;
    for (auto i = denominator.rbegin(); i != denominator.rend(); ++i)
        scale = scale * std::abs(x) + std::abs(*i);
    if (std::abs(den) <= 1e-13L * std::max(Real(1), scale))
        throw std::runtime_error("evaluation is on or too close to a Pade pole");
    if (is_dlog && origin_power && x == 0)
        throw std::runtime_error("Dlog has a pole at the origin");
    return polynomial(numerator, x) / den + (is_dlog && origin_power ? origin_power / x : 0);
}
Pade pade(const Series &input, std::size_t m, std::size_t n) {
    if (m >= input.c.size() || n >= input.c.size() - m)
        throw std::invalid_argument("Pade requires at least m+n+1 known coefficients");
    auto fit = best_fit(input, m + n, n, 1e-10L,
                        "defective or nonunique Pade approximant; choose different degrees",
                        "unstable Pade solve", [&](const auto &c, Dense &a, State &b) {
        for (std::size_t row = 0; row < n; ++row) {
            b[row] = -c[m + 1 + row];
            for (std::size_t col = 0; col <= m + row && col < n; ++col)
                a(row, col) = c[m + row - col];
        }
    });
    const auto &s = fit.series;
    Pade p;
    p.denominator.assign(n + 1, 0);
    p.denominator[0] = 1;
    p.reciprocal_condition = fit.condition;
    for (std::size_t j = 0; j < n; ++j)
        p.denominator[j + 1] = fit.solution[j];
    p.numerator.assign(m + 1, 0);
    for (std::size_t k = 0; k <= m; ++k)
        for (std::size_t j = 0; j <= std::min(k, n); ++j)
            p.numerator[k] += p.denominator[j] * s.c[k - j];
    p.poles = roots(p.denominator);
    p.zeros = roots(p.numerator);
    for (auto pole : p.poles)
        if (std::any_of(p.zeros.begin(), p.zeros.end(), [&](auto zero) {
                return std::abs(pole - zero) < 1e-6L * (fit.cancellation_scale + std::abs(pole));
            }))
            ++p.near_cancellations;
    s.restore(p.poles);
    s.restore(p.zeros);
    s.restore(p.denominator);
    if (n)
        s.restore(p.numerator, -s.anchor, s.amplitude);
    else
        std::copy_n(input.c.begin(), m + 1, p.numerator.begin());
    return p;
}
std::size_t dlog_origin(const Series &s, std::size_t total_degree) {
    std::size_t first = 0;
    while (first < s.c.size() && s.c[first] == 0)
        ++first;
    if (first == s.c.size())
        throw std::invalid_argument("Dlog of a zero series is undefined");

    // At the scale of the second edge, compare the leading term with the
    // later terms. The difference of slopes is independent of x units.
    // Require two further nonzero terms beyond the first edge: one tiny
    // final coefficient alone is indistinguishable from a tiny first one.
    const auto available = s.order() - first;
    const auto last = total_degree < available ? first + total_degree + 1 : s.order();
    const auto hull = upper_hull(s, last);
    if (hull.size() >= 3) {
        const auto a = hull[0], b = hull[1], c = hull[2];
        const Real log_ratio = Real(b.k - a.k) * (slope(b, c) - slope(a, b));
        if (log_ratio <= std::log(Real(std::numeric_limits<double>::epsilon())) &&
            std::count_if(s.c.begin() + b.k + 1, s.c.begin() + last + 1,
                          [](Real v) { return v != 0; }) >= 2)
            throw std::invalid_argument("Dlog leading coefficient at order " + std::to_string(first) +
                " is negligible on the scale of the later terms. Set it to exactly zero only if it is roundoff.");
    }
    return first;
}
Pade dlog_pade(const Series &s, std::size_t m, std::size_t n) {
    if (m >= s.c.size() || n >= s.c.size() - m)
        throw std::invalid_argument("Dlog Pade requires m+n+2 coefficients after leading zeros");
    const auto first = dlog_origin(s, m + n);
    const auto available = s.order() - first;
    if (m >= available || n >= available - m)
        throw std::invalid_argument("Dlog Pade requires m+n+2 coefficients after leading zeros");
    Series reduced(m + n + 1);
    std::copy_n(s.c.begin() + first, reduced.c.size(), reduced.c.begin());
    Pade p = pade(reduced.derivative() / reduced, m, n);
    p.origin_power = first;
    p.is_dlog = true;
    return p;
}
DifferentialApproximant differential_approximant(const Series &input, std::size_t m, std::size_t n,
                                                 std::size_t l) {
    if (input.c.size() < 3 || m > input.order() - 2 || n > input.order() - 2 - m ||
        l > input.order() - 2 - m - n)
        throw std::invalid_argument("differential approximant requires p+q+r+3 coefficients");
    const std::size_t equations = m + n + l + 2;
    auto fit = best_fit(input, equations, equations, 1e-12L,
                        "defective or nonunique differential approximant",
                        "unstable differential-approximant fit", [&](const auto &c, Dense &a, State &b) {
        for (std::size_t k = 0; k < equations; ++k) {
            b[k] = -Real(k + 1) * c[k + 1];
            for (std::size_t j = 1; j <= m && j <= k; ++j)
                a(k, j - 1) = Real(k - j + 1) * c[k - j + 1];
            for (std::size_t j = 0; j <= n && j <= k; ++j)
                a(k, m + j) = c[k - j];
            if (k <= l)
                a(k, m + n + 1 + k) = -1;
        }
    });
    const auto &s = fit.series;
    const auto &solution = fit.solution;
    DifferentialApproximant result;
    result.initial = input.c[0];
    result.reciprocal_condition = fit.condition;
    result.p = {1};
    for (std::size_t j = 0; j < m; ++j)
        result.p.push_back(solution[j]);
    for (std::size_t j = 0; j <= n; ++j)
        result.q.push_back(solution[m + j]);
    for (std::size_t j = 0; j <= l; ++j)
        result.r.push_back(solution[m + n + 1 + j]);
    result.singularities = roots(result.p);
    s.restore(result.singularities);
    s.restore(result.p);
    // The derivative d/dx = scale*d/dy contributes one extra power to Q and R.
    s.restore(result.q, 1);
    s.restore(result.r, 1 - s.anchor, s.amplitude);
    return result;
}
Real DifferentialApproximant::evaluate(Real target, Real relative, Real absolute) const {
    if (!std::isfinite(target) || relative <= 0 || absolute <= 0 || !std::isfinite(relative) ||
        !std::isfinite(absolute))
        throw std::invalid_argument("invalid differential-approximant evaluation/tolerance");
    if (target == 0)
        return initial;
    for (auto root : singularities)
        if (std::abs(root.imag()) <= 1e-9 * std::abs(root) && root.real() * target > 0 &&
            std::abs(root.real()) <= std::abs(target) * (1 + 1e-12L))
            throw std::runtime_error("differential singularity between origin and evaluation");
    auto rhs = [&](Real x, Real value) {
        Real denominator = polynomial(p, x), scale = 0;
        for (auto i = p.rbegin(); i != p.rend(); ++i)
            scale = scale * std::abs(x) + std::abs(*i);
        if (std::abs(denominator) <= 1e-14L * std::max(Real(1), scale))
            throw std::runtime_error("too close to a differential singularity");
        Real derivative = (polynomial(r, x) - polynomial(q, x) * value) / denominator;
        if (!std::isfinite(derivative))
            throw std::runtime_error("nonfinite differential-approximant solution");
        return derivative;
    };
    auto step = [&](Real x, Real value, Real h) {
        Real a = rhs(x, value);
        Real b = rhs(x + h / 2, value + h * a / 2);
        Real c = rhs(x + h / 2, value + h * b / 2);
        Real d = rhs(x + h, value + h * c);
        return value + h * (a + 2 * b + 2 * c + d) / 6;
    };
    Real x = 0, value = initial, h = target / 16;
    for (int iterations = 0; iterations < 100000; ++iterations) {
        if (std::abs(h) > std::abs(target - x))
            h = target - x;
        if (h == 0)
            return value;
        if (x + h == x)
            throw std::runtime_error("differential integration step underflow");
        Real coarse = step(x, value, h);
        Real fine = step(x + h / 2, step(x, value, h / 2), h / 2);
        Real error = std::abs(fine - coarse) / 15;
        Real tolerance = absolute + relative * std::max(std::abs(value), std::abs(fine));
        if (error <= tolerance) {
            value = fine + (fine - coarse) / 15;
            x += h;
            if (std::abs(target - x) <= 1e-15L * std::abs(target))
                return value;
        }
        Real factor = error == 0 ? Real(4) : (Real(9) / 10) * std::pow(tolerance / error, Real(1) / 5);
        h *= std::clamp(factor, Real(1) / 5, Real(4));
    }
    throw std::runtime_error("differential integration exceeded its step budget");
}
double DifferentialApproximant::evaluate_double(Real x, Real relative, Real absolute) const {
    const Real value = evaluate(x, relative, absolute);
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<double>::max())
        throw std::overflow_error("differential approximant outside finite double range");
    const double result = static_cast<double>(value);
    if (result == 0 && value != 0)
        throw std::underflow_error("differential approximant underflows double precision");
    return result;
}
} // namespace glc
