#pragma once
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <vector>
namespace glc {
// A norm can underflow even when every matrix coefficient is representable.
// Structural zero guards compare the coefficients themselves.
template<class Derived>
bool exact_zero(const Eigen::MatrixBase<Derived> &matrix) {
    for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        for (Eigen::Index row = 0; row < matrix.rows(); ++row)
            if (matrix.derived().coeff(row, col) != typename Derived::Scalar{})
                return false;
    return true;
}
template<class Derived>
Eigen::SparseMatrix<typename Derived::Scalar> exact_sparse(const Eigen::MatrixBase<Derived> &matrix) {
    using Scalar = typename Derived::Scalar;
    std::vector<Eigen::Triplet<Scalar>> entries;
    for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
            const Scalar value = matrix.derived().coeff(row, col);
            if (value != Scalar{}) entries.emplace_back(row, col, value);
        }
    Eigen::SparseMatrix<Scalar> result(matrix.rows(), matrix.cols());
    result.setFromTriplets(entries.begin(), entries.end());
    return result;
}
} // namespace glc
