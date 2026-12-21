#include "nlce_detail.hpp"
#include <Eigen/SVD>

namespace glc::experimental::nlce_detail {
namespace {
// Mixed-radix product basis, site zero fastest. Keep the smaller side
// in the rows, and request singular values only. Forming rho first would
// square the condition number for small Schmidt coefficients.
std::vector<Real> probabilities(const Problem &h, const StateVector &psi, std::uint64_t mask) {
    Size rows = 1;
    for (Size i = 0; i < h.dims.size(); ++i)
        if ((mask >> i) & 1)
            rows *= h.dims[i];
    if (rows > h.size / rows) {
        rows = h.size / rows;
        mask = ~mask;
    }
    Matrix a(rows, h.size / rows);
    for (Size x = 0; x < h.size; ++x) {
        Size row = 0, col = 0, left = 1, right = 1, value = x;
        for (Size i = 0; i < h.dims.size(); ++i) {
            const Size d = h.dims[i];
            if ((mask >> i) & 1) {
                row += left * (value % d);
                left *= d;
            } else {
                col += right * (value % d);
                right *= d;
            }
            value /= d;
        }
        a(row, col) = psi[x];
    }
    Eigen::JacobiSVD<Matrix> svd(a);
    check(svd.info() == Eigen::Success, "Schmidt decomposition failed");
    auto &s = svd.singularValues();
    Real norm = s.squaredNorm();
    check(std::isfinite(norm) && norm > 0, "invalid Schmidt spectrum");
    std::vector<Real> p;
    for (Real v : s) {
        Real probability = v * v / norm;
        if (probability > 0)
            p.push_back(probability);
    }
    return p;
}

Real entropy(const std::vector<Real> &p, Real alpha) {
    Real sum = 0;
    if (alpha == 1) {
        for (Real x : p)
            sum -= x * std::log(x);
        return sum;
    }
    if (std::abs(alpha - 1) < Real(.125)) {
        for (Real x : p)
            sum += x * std::expm1((alpha - 1) * std::log(x));
        return std::log1p(sum) / (1 - alpha);
    }
    // The singular values are sorted. Factoring out p_max^alpha also
    // keeps the large-index limit finite.
    for (Real x : p)
        sum += std::pow(x / p.front(), alpha);
    return (alpha / (1 - alpha)) * std::log(p.front()) + std::log(sum) / (1 - alpha);
}
} // namespace

void entanglement(Job &job, const StateVector &psi) {
    const auto &indices = job.state->indices;
    check(psi.size() == Eigen::Index(job.h.size) || (!psi.size() && job.h.diagonal),
          "missing cluster ground vector");
    for (auto &m : job.measurements) {
        Values err;
        for (int i = 0; i < int(indices.size()); ++i)
            m.raw[{Quantity::entanglement, i}] = {0};
        // A unique ground state of a diagonal matrix is a product state.
        if (!psi.size())
            continue;
        for (auto [mask, multiplicity] : m.cuts) {
            if (!multiplicity)
                continue;
            const auto p = probabilities(job.h, psi, mask);
            Values one;
            for (int i = 0; i < int(indices.size()); ++i)
                one[{Quantity::entanglement, i}] = {entropy(p, indices[i])};
            accumulate(m.raw, err, one, multiplicity);
        }
        finish(m.raw, err);
    }
}
} // namespace glc::experimental::nlce_detail
