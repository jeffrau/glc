#pragma once
#include "glc/precision.hpp"
#include <cstddef>
#include <initializer_list>
#include <vector>
namespace glc {
// Coefficient n multiplies x^n. All stored coefficients, including trailing zeros,
// are known; arithmetic retains only the common known truncation order.
struct Series {
    std::vector<Real> c;
    explicit Series(std::size_t order = 0, Real constant = 0) : c(order + 1, 0) {
        c[0] = constant;
    }
    Series(std::initializer_list<Real> values) : c(values) {}
    std::size_t order() const {
        return c.size() - 1;
    }
    Real evaluate(Real x) const;
    Series derivative() const;
    Series integral(Real constant = 0) const;
    Series shifted(int powers) const;
};
Series operator+(const Series &, const Series &);
Series operator-(const Series &, const Series &);
Series operator*(const Series &, const Series &);
Series operator*(Real, const Series &);
Series reciprocal(const Series &);
Series operator/(const Series &, const Series &);
Series logarithm(const Series &);
Series power(const Series &, Real exponent);
Series compose(const Series &, const Series &);
Series reversion(const Series &);
} // namespace glc
