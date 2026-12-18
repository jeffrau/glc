#include "glc/spin_tensors.hpp"
#include <stdexcept>

namespace glc {
SpinTensorBasis::SpinTensorBasis(int twice_spin, int max_rank) {
    if (twice_spin < 1 || twice_spin > 100 || max_rank < -1 || max_rank > twice_spin)
        throw std::invalid_argument(
            "spin tensor needs twice_spin in 1..100 and rank <= twice_spin");
    d = twice_spin + 1;
    if (max_rank < 0)
        max_rank = twice_spin;
    const int keep = max_rank;
    if (max_rank > 2)
        max_rank = twice_spin;
    weights.resize(max_rank + 1);
    Column ladder(d - 1);
    for (int i = 0; i < d - 1; ++i)
        ladder[i] = std::sqrt(Real((i + 1) * (d - 1 - i)));
    // T_kk proportional to (S+)^k. Normalize after each multiplication.
    weights[0].push_back(Column::Constant(d, 1 / std::sqrt(Real(d))));
    for (int k = 1; k <= max_rank; ++k) {
        weights[k].resize(k + 1);
        weights[k][k] =
            weights[k - 1][k - 1].head(d - k).cwiseProduct(ladder.tail(d - k)).normalized();
    }
    // [S-, T_kq] lies on the (q-1)-th superdiagonal. Reorthogonalize
    // against higher ranks to control roundoff amplified by lowering.
    for (int k = max_rank; k > 0; --k)
        for (int q = k; q > 0; --q) {
            auto &t = weights[k][q], &v = weights[k][q - 1];
            v = Column::Zero(t.size() + 1);
            v.tail(d - q) += ladder.head(d - q).cwiseProduct(t);
            v.head(d - q) -= ladder.tail(d - q).cwiseProduct(t);
            for (int l = max_rank; l > k; --l) {
                auto &w = weights[l][q - 1];
                v -= w.dot(v) * w;
            }
            v.normalize();
        }
    weights.resize(keep + 1);
}
Matrix SpinTensorBasis::tensor(int k, int q) const {
    if (k < 0 || k >= int(weights.size()) || q < -k || q > k)
        throw std::invalid_argument("invalid spin tensor rank or component");
    Matrix t = Matrix::Zero(d, d);
    t.diagonal(q) = weights[k][std::abs(q)].cast<Complex>();
    if (q < 0 && q % 2)
        t = -t;
    return t;
}
std::vector<std::vector<Complex>> SpinTensorBasis::decompose(const Matrix &op) const {
    if (op.rows() != d || op.cols() != d || !op.allFinite())
        throw std::invalid_argument("expected a finite spin operator with dimension 2S+1");
    std::vector<std::vector<Complex>> result;
    for (int k = 0; k < int(weights.size()); ++k) {
        auto &row = result.emplace_back(2 * k + 1);
        for (int q = -k; q <= k; ++q) {
            auto z = weights[k][std::abs(q)].cast<Complex>().dot(op.diagonal(q));
            row[k + q] = q < 0 && q % 2 ? -z : z;
        }
    }
    return result;
}
Tensor SpinTensorBasis::quadrupole(const Matrix &h) const {
    if (weights.size() < 3)
        throw std::invalid_argument("quadrupole requires rank two");
    auto b = decompose(h)[2];
    Real zz = b[2].real() / std::sqrt(Real(6));
    Tensor q;
    q << b[4].real() - zz, -b[4].imag(), -b[3].real(), -b[4].imag(), -b[4].real() - zz, b[3].imag(),
        -b[3].real(), b[3].imag(), 2 * zz;
    return q / 2;
}
} // namespace glc
