#pragma once
#include "compensated_sum.hpp"
#include "glc/model.hpp"
#include <cmath>
#include <limits>
#include <vector>

namespace glc::thermal_detail {
using detail::add_compensated;

// A symmetry can cancel the trace, or even the entries sampled from a
// matrix power. The latter can retain roundoff from its other entries.
// Use the absolute term sum for contraction error and a much smaller
// machine-precision allowance for the Frobenius norms of the operands.
// Only form dense norms if the ordinary reality check needs a scale.
inline Real real_trace(Complex value, Real size, const char *context) {
    if (!std::isfinite(size))
        throw std::runtime_error(std::string(context) + ": nonfinite trace scale");
    checked_real(value / (1 + size), context);
    return value.real();
}

template <class A, class B>
Real real_contraction(Complex value, const A &a, const B &b, const char *context,
                      Real size = 0) {
    if (std::abs(value.imag()) > 1e-10L * (1 + size + std::abs(value.real()))) {
        const Real bound = a.norm() * b.norm();
        if (std::isfinite(bound) && std::isfinite(value.real()) &&
            std::abs(value.imag()) <= 128 * std::numeric_limits<Real>::epsilon() * bound)
            return value.real();
    }
    return real_trace(value, size, context);
}

// A correction belongs to a single coefficient row. Fold it in once before
// taking a logarithm, dividing series or subtracting disconnected products.
template <typename T = Real> class TraceCorrection {
    std::vector<T> error;

  public:
    TraceCorrection(std::size_t order, bool enabled) : error(enabled ? order + 1 : 0) {}

    void add(std::vector<T> &row, std::size_t n, T value) {
        if (error.empty())
            row[n] += value;
        else
            add_compensated(row[n], error[n], value);
    }

    void finish(std::vector<T> &row) const {
        for (std::size_t n = 0; n < error.size(); ++n)
            row[n] += error[n];
    }
};
} // namespace glc::thermal_detail
