#include "formal.hpp"
#include "glc/series.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace glc {
Real Series::evaluate(Real x) const {
    Real y = 0;
    for (auto i = c.rbegin(); i != c.rend(); ++i)
        y = y * x + *i;
    return y;
}
Series Series::derivative() const {
    Series r(std::initializer_list<Real>{});
    r.c = formal::derivative(c);
    return r;
}
Series Series::integral(Real constant) const {
    Series r(std::initializer_list<Real>{});
    r.c = formal::integral(c, constant);
    return r;
}
Series Series::shifted(int p) const {
    if (p >= 0) {
        Series r(order() + p);
        std::copy(c.begin(), c.end(), r.c.begin() + p);
        return r;
    }
    auto k = static_cast<std::size_t>(-p);
    if (k > order())
        throw std::invalid_argument("not enough known orders to divide series by x");
    for (std::size_t i = 0; i < k; ++i)
        if (std::abs(c[i]) > 1e-12L)
            throw std::invalid_argument("division by x would produce a Laurent series");
    Series r(order() - k);
    std::copy(c.begin() + k, c.end(), r.c.begin());
    return r;
}
Series operator+(const Series &a, const Series &b) {
    Series r(std::min(a.order(), b.order()));
    for (std::size_t i = 0; i < r.c.size(); ++i)
        r.c[i] = a.c[i] + b.c[i];
    return r;
}
Series operator-(const Series &a, const Series &b) {
    return a + (-Real(1)) * b;
}
Series operator*(const Series &a, const Series &b) {
    Series r(std::initializer_list<Real>{});
    r.c = formal::product(a.c, b.c);
    return r;
}
Series operator*(Real a, const Series &b) {
    Series r = b;
    for (auto &x : r.c)
        x *= a;
    return r;
}
Series reciprocal(const Series &a) {
    Series r(std::initializer_list<Real>{});
    r.c = formal::reciprocal(a.c);
    return r;
}
Series operator/(const Series &a, const Series &b) {
    return a * reciprocal(b);
}
Series logarithm(const Series &a) {
    if (a.c[0] <= 0)
        throw std::invalid_argument("real series logarithm needs a positive constant");
    if (a.order() == 0)
        return Series(0, std::log(a.c[0]));
    return (a.derivative() / a).integral(std::log(a.c[0]));
}
static void require_finite(const Series &s) {
    if (s.c.empty() || std::any_of(s.c.begin(), s.c.end(), [](Real x) { return !std::isfinite(x); }))
        throw std::invalid_argument("formal series coefficients must be finite");
}
Series power(const Series &a, Real exponent) {
    require_finite(a);
    if (!(a.c[0] > 0) || !std::isfinite(exponent))
        throw std::invalid_argument("real series power needs a positive constant and finite exponent");
    Series out(a.order(), std::pow(a.c[0], exponent));
    for (std::size_t n = 1; n <= a.order(); ++n) {
        for (std::size_t k = 1; k <= n; ++k)
            out.c[n] += ((exponent + 1) * k - n) * a.c[k] * out.c[n - k];
        out.c[n] /= n * a.c[0];
    }
    require_finite(out);
    return out;
}
Series compose(const Series &a, const Series &b) {
    require_finite(a);
    require_finite(b);
    if (b.c[0] != 0)
        throw std::invalid_argument("formal composition requires a zero inner constant");
    const auto order = std::min(a.order(), b.order());
    Series inner = b;
    inner.c.resize(order + 1);
    Series out(order, a.c[order]);
    for (std::size_t n = order; n-- > 0;) {
        out = out * inner;
        out.c[0] += a.c[n];
    }
    require_finite(out);
    return out;
}
Series reversion(const Series &a) {
    require_finite(a);
    if (a.order() < 1 || a.c[0] != 0 || a.c[1] == 0)
        throw std::invalid_argument("series reversion requires zero constant and nonzero linear term");
    Series out(a.order());
    out.c[1] = 1 / a.c[1];
    for (std::size_t n = 2; n <= a.order(); ++n) {
        Series prefix_a = a, prefix_b = out;
        prefix_a.c.resize(n + 1);
        prefix_b.c.resize(n + 1);
        out.c[n] = -compose(prefix_a, prefix_b).c[n] / a.c[1];
    }
    require_finite(out);
    return out;
}
} // namespace glc
