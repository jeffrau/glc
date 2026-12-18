#pragma once
#include <Eigen/SparseCore>

namespace glc::thermal_detail {
// Left multiplication in the half-power recurrence. Early powers have
// many structural zeros. Preserve column order and the order of additions
// within each entry, skipping only a scalar that is exactly zero.
template <typename Scalar, class Dense>
void advance_power(const Eigen::SparseMatrix<Scalar> &h, const Dense &power, Dense &next) {
    if (h.rows() < 16 || h.nonZeros() < 2 * h.rows()) {
        next.noalias() = h * power;
        return;
    }
    next.setZero(h.rows(), power.cols());
    for (Eigen::Index col = 0; col < power.cols(); ++col)
        for (Eigen::Index k = 0; k < h.outerSize(); ++k) {
            const Scalar x = power(k, col);
            if (x != Scalar{})
                for (typename Eigen::SparseMatrix<Scalar>::InnerIterator it(h, k); it; ++it)
                    next(it.row(), col) += it.value() * x;
        }
}
} // namespace glc::thermal_detail
