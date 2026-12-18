#include "glc/pade.hpp"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace glc {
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
Pade pade(const Series &s, std::size_t m, std::size_t n) {
    if (m + n > s.order())
        throw std::invalid_argument("Pade requires at least m+n+1 known coefficients");
    Pade p;
    p.denominator.assign(n + 1, 0);
    p.denominator[0] = 1;
    p.reciprocal_condition = 1;
    if (n) {
        using RMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;
        using RVector = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
        RMatrix a(n, n);
        RVector b(n);
        for (std::size_t row = 0; row < n; ++row) {
            std::size_t k = m + 1 + row;
            b[row] = -s.c[k];
            for (std::size_t col = 0; col < n; ++col) {
                long idx = long(k) - long(col) - 1;
                a(row, col) = idx >= 0 ? s.c[idx] : 0;
            }
        }
        Eigen::FullPivLU<RMatrix> lu(a);
        if (lu.rank() != int(n))
            throw std::runtime_error(
                "defective or nonunique Pade approximant; choose different degrees");
        p.reciprocal_condition = lu.rcond();
        RVector solution = lu.solve(b);
        if ((a * solution - b).norm() > 1e-10L * (1 + b.norm()))
            throw std::runtime_error("unstable Pade solve");
        for (std::size_t j = 0; j < n; ++j)
            p.denominator[j + 1] = solution[j];
    }
    p.numerator.assign(m + 1, 0);
    for (std::size_t k = 0; k <= m; ++k)
        for (std::size_t j = 0; j <= std::min(k, n); ++j)
            p.numerator[k] += p.denominator[j] * s.c[k - j];
    p.poles = roots(p.denominator);
    p.zeros = roots(p.numerator);
    for (auto pole : p.poles)
        if (std::any_of(p.zeros.begin(), p.zeros.end(), [&](auto zero) {
                return std::abs(pole - zero) < 1e-6 * (1 + std::abs(pole));
            }))
            ++p.near_cancellations;
    return p;
}
Pade dlog_pade(const Series &s, std::size_t m, std::size_t n) {
    std::size_t first = 0;
    while (first < s.c.size() && s.c[first] == 0)
        ++first;
    if (first == s.c.size())
        throw std::invalid_argument("Dlog of a zero series is undefined");
    Series reduced(s.order() - first);
    std::copy(s.c.begin() + first, s.c.end(), reduced.c.begin());
    Pade p = pade(reduced.derivative() / reduced, m, n);
    p.origin_power = first;
    p.is_dlog = true;
    return p;
}
DifferentialApproximant differential_approximant(const Series &s, std::size_t m, std::size_t n,
                                                 std::size_t l) {
    const std::size_t equations = m + n + l + 2;
    if (s.order() < equations)
        throw std::invalid_argument("differential approximant requires p+q+r+3 coefficients");
    for (Real coefficient : s.c)
        if (!std::isfinite(coefficient))
            throw std::invalid_argument("nonfinite differential-approximant coefficient");
    using Dense = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;
    using State = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
    Dense matrix = Dense::Zero(equations, equations);
    State rhs(equations);
    for (std::size_t k = 0; k < equations; ++k) {
        rhs[k] = -Real(k + 1) * s.c[k + 1];
        for (std::size_t j = 1; j <= m && j <= k; ++j)
            matrix(k, j - 1) = Real(k - j + 1) * s.c[k - j + 1];
        for (std::size_t j = 0; j <= n && j <= k; ++j)
            matrix(k, m + j) = s.c[k - j];
        if (k <= l)
            matrix(k, m + n + 1 + k) = -1;
    }
    Eigen::FullPivLU<Dense> lu(matrix);
    if (lu.rank() != int(equations))
        throw std::runtime_error("defective or nonunique differential approximant");
    State solution = lu.solve(rhs);
    if ((matrix * solution - rhs).norm() > 1e-12L * (1 + rhs.norm()))
        throw std::runtime_error("unstable differential-approximant fit");
    DifferentialApproximant result;
    result.initial = s.c[0];
    result.reciprocal_condition = lu.rcond();
    result.p = {1};
    for (std::size_t j = 0; j < m; ++j)
        result.p.push_back(solution[j]);
    for (std::size_t j = 0; j <= n; ++j)
        result.q.push_back(solution[m + j]);
    for (std::size_t j = 0; j <= l; ++j)
        result.r.push_back(solution[m + n + 1 + j]);
    result.singularities = roots(result.p);
    return result;
}
Real DifferentialApproximant::evaluate(Real target, Real relative, Real absolute) const {
    if (!std::isfinite(target) || relative <= 0 || absolute <= 0 || !std::isfinite(relative) ||
        !std::isfinite(absolute))
        throw std::invalid_argument("invalid differential-approximant evaluation/tolerance");
    if (target == 0)
        return initial;
    for (auto root : singularities)
        if (std::abs(root.imag()) < 1e-9 * (1 + std::abs(root.real())) &&
            root.real() * target > 0 && std::abs(root.real()) <= std::abs(target) * (1 + 1e-12L))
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
