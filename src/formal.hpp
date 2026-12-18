#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>
namespace glc::formal {
template <class S> std::vector<S> product(const std::vector<S> &a, const std::vector<S> &b) {
    std::vector<S> c(std::min(a.size(), b.size()));
    for (size_t i = 0; i < c.size(); ++i)
        for (size_t j = 0; j <= i; ++j)
            c[i] += a[j] * b[i - j];
    return c;
}
template <class S> std::vector<S> reciprocal(const std::vector<S> &a) {
    if (a.empty() || a[0] == 0)
        throw std::invalid_argument("series reciprocal needs a nonzero constant");
    std::vector<S> r(a.size());
    r[0] = 1 / a[0];
    for (size_t n = 1; n < a.size(); ++n) {
        for (size_t j = 1; j <= n; ++j)
            r[n] -= a[j] * r[n - j];
        r[n] /= a[0];
    }
    return r;
}
template <class S> std::vector<S> derivative(const std::vector<S> &a) {
    if (a.size() < 2)
        throw std::invalid_argument("derivative requires one known nonconstant order");
    std::vector<S> r(a.size() - 1);
    for (size_t n = 1; n < a.size(); ++n)
        r[n - 1] = n * a[n];
    return r;
}
template <class S> std::vector<S> integral(const std::vector<S> &a, const S &constant) {
    std::vector<S> r(a.size() + 1);
    r[0] = constant;
    for (size_t n = 0; n < a.size(); ++n)
        r[n + 1] = a[n] / (n + 1);
    return r;
}
template <class S> std::vector<S> unit_log(const std::vector<S> &a) {
    if (a.empty() || a[0] != 1)
        throw std::logic_error("normalized trace must start at one");
    if (a.size() == 1)
        return {S(0)};
    return integral(product(derivative(a), reciprocal(a)), S(0));
}
// log Z(beta,s) as a Taylor series in one source, including noncommuting
// insertions already ordered in the trace. Divide by Z(beta,0) only after
// summing all sectors. From Z' = Z (log Z)' the coefficient at degree k
// needs only earlier coefficients and products truncated in beta.
template <class S>
std::vector<std::vector<S>> field_log(std::vector<std::vector<S>> z) {
    const auto inverse = reciprocal(z.at(0));
    for (size_t j = 1; j < z.size(); ++j)
        z[j] = product(z[j], inverse);
    std::vector<std::vector<S>> result;
    result.reserve(z.size());
    result.push_back(unit_log(z[0]));
    for (size_t k = 1; k < z.size(); ++k) {
        auto row = z[k];
        for (size_t j = 1; j < k; ++j) {
            auto term = product(result[j], z[k - j]);
            for (size_t i = k; i < row.size(); ++i)
                row[i] -= (term[i] * j) / k;
        }
        result.push_back(std::move(row));
    }
    return result;
}
} // namespace glc::formal
