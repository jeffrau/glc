#pragma once
#include "glc/series.hpp"
#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace glc::detail {
// Exact value of a finite, stored binary number. No inference about the
// mathematical value of an input rounded before it arrived here.
struct ExactDyadic {
    boost::multiprecision::cpp_int mantissa;
    int exponent = 0;
    ExactDyadic() = default;
    explicit ExactDyadic(Real value) {
        static_assert(std::numeric_limits<Real>::radix == 2);
        if (value == 0)
            return;
        if (!std::isfinite(value))
            throw std::invalid_argument("nonfinite dyadic operand");
        Real fraction = std::frexp(value, &exponent);
        constexpr int digits = std::numeric_limits<Real>::digits;
        exponent -= digits;
        mantissa = boost::multiprecision::cpp_int(std::ldexp(fraction, digits));
    }
    ExactDyadic &operator+=(const ExactDyadic &b) {
        if (b.mantissa == 0)
            return *this;
        if (mantissa == 0)
            return *this = b;
        const int base = std::min(exponent, b.exponent);
        mantissa <<= exponent - base;
        mantissa += b.mantissa << (b.exponent - base);
        exponent = base;
        return *this;
    }
    friend ExactDyadic operator-(ExactDyadic a, ExactDyadic b) {
        b.mantissa = -b.mantissa;
        a += b;
        return a;
    }
    friend ExactDyadic operator*(const ExactDyadic &a, const ExactDyadic &b) {
        ExactDyadic out;
        out.exponent = a.exponent + b.exponent;
        out.mantissa = a.mantissa * b.mantissa;
        return out;
    }
    friend bool operator==(const ExactDyadic &a, const ExactDyadic &b) {
        const int base = std::min(a.exponent, b.exponent);
        return (a.mantissa << (a.exponent - base)) == (b.mantissa << (b.exponent - base));
    }
    // Round the integer once, to nearest with ties to even, before scaling.
    // Converting the whole mantissa first can overflow for widely separated
    // exponents even when the final answer is small.
    Real rounded() const {
        if (mantissa == 0)
            return 0;
        using Limits = std::numeric_limits<Real>;
        boost::multiprecision::cpp_int mag = abs(mantissa);
        const int bits = int(msb(mag)) + 1;
        const int drop =
            std::max(bits - Limits::digits, Limits::min_exponent - Limits::digits - exponent);
        int scale = exponent;
        if (drop > 0) {
            const bool up =
                bit_test(mag, drop - 1) && (int(lsb(mag)) < drop - 1 || bit_test(mag, drop));
            mag >>= drop;
            if (up)
                ++mag;
            scale += drop;
        }
        Real value = std::ldexp(mag.convert_to<Real>(), scale);
        if (!std::isfinite(value))
            throw std::overflow_error("local matrix element exceeds floating-point range");
        if (value == 0)
            throw std::underflow_error("nonzero local matrix element below floating-point range");
        return mantissa < 0 ? -value : value;
    }
};
// Resolve every sum of products from the original operands. Summing rounded
// products exactly would still lose the low bits of a nearly cancelling pair.
struct ExactElement {
    using Complex = std::complex<Real>;
    ExactDyadic re, im;
    explicit ExactElement(Complex z) : re(z.real()), im(z.imag()) {}
    void multiply(Complex z) {
        const ExactDyadic x(z.real()), y(z.imag());
        auto real = re * x - im * y;
        im = im * x;
        im += re * y;
        re = std::move(real);
    }
    void add(const ExactElement &z) {
        re += z.re;
        im += z.im;
    }
    Complex rounded() const {
        return {re.rounded(), im.rounded()};
    }
};
} // namespace glc::detail
