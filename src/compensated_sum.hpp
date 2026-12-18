#pragma once
#include "glc/model.hpp"
#include <cmath>

namespace glc::detail {
// Neumaier summation for real and complex contractions. Keep both components
// of ordered equal-time products, even when their scales are very different.
inline void add_compensated(Real &sum, Real &error, Real x) {
    const Real next = sum + x;
    error += std::abs(sum) >= std::abs(x) ? (sum - next) + x : (x - next) + sum;
    sum = next;
}

inline void add_compensated(Complex &sum, Complex &error, Complex x) {
    Real re = sum.real(), im = sum.imag(), er = error.real(), ei = error.imag();
    add_compensated(re, er, x.real());
    add_compensated(im, ei, x.imag());
    sum = {re, im};
    error = {er, ei};
}

} // namespace glc::detail
