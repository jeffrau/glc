#pragma once
#include "glc/model.hpp"
namespace glc {
// Hilbert-Schmidt orthonormal irreducible operators in descending Sz order.
// Store only the populated diagonal for q >= 0. The basis is reusable.
class SpinTensorBasis {
    using Column = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
    int d;
    std::vector<std::vector<Column>> weights;

  public:
    explicit SpinTensorBasis(int twice_spin, int max_rank = -1);
    Matrix tensor(int rank, int q) const;
    // Coefficients [rank][q + rank] = Tr(T_rank,q^dagger op).
    std::vector<std::vector<Complex>> decompose(const Matrix &op) const;
    // Symmetric traceless Cartesian rank two, up to a spin-dependent scale.
    Tensor quadrupole(const Matrix &hermitian) const;
};
} // namespace glc
