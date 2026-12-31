#pragma once
#include "glc/model.hpp"
#include <span>
#include <type_traits>

namespace glc {
struct site_steps;
}
namespace glc::bloch_detail {
// Non-owning view of a principal block of the original perturbation.
// Both maps are empty for the full operator. A negative local index is
// outside the component. The power-dependent wave order is separate.
struct Operator {
    const Sparse &v;
    std::span<const int> states{}, local{};
    site_steps *steps = nullptr;

    template <class F> void column(int j, F visit) const {
        const int col = states.empty() ? j : states[j];
        for (Sparse::InnerIterator entry(v, col); entry; ++entry) {
            const int i = local.empty() ? int(entry.row()) : local[entry.row()];
            if (i >= 0 && entry.value() != Complex{})
                visit(i, entry.value());
        }
    }
};

template <class Scalar>
using Wave = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Use real arithmetic only after checking the Hamiltonian on this component.
// Probe coefficients do not participate in the choice of wave scalar.
template <class Scalar> inline Scalar coefficient(Complex z) {
    if constexpr (std::is_same_v<Scalar, Real>)
        return z.real();
    else
        return z;
}

// The destination can be the next wave itself. Every contributing source
// row is still visited in its original order.
template <class Scalar>
void scatter(const Operator &op, std::span<const int> input, std::span<const int> output_index,
             const Wave<Scalar> &x, Wave<Scalar> &y) {
    for (int j = 0; j < x.rows(); ++j) {
        const auto source = x.row(j);
        op.column(input[j], [&](int i, Complex z) {
            const int row = output_index[i];
            if (row < y.rows())
                y.row(row) += coefficient<Scalar>(z) * source;
        });
    }
}

// Apply V to a wave prefix without constructing the rectangular transition
// matrix. Input and output orderings may belong to different parity blocks.
// Each retained column sees contributions in increasing source-row order.
template <bool assemble = false, class Scalar>
Wave<Scalar> apply_wave(const Operator &op, std::span<const int> input,
                        std::span<const int> output_index, int rows, const Wave<Scalar> &x) {
    if constexpr (assemble) {
        // Internal comparison build only. Reproduce the per-order Eigen
        // product on exactly the same state lists as the direct scatter.
        std::vector<Eigen::Triplet<Scalar>> entries;
        for (int j = 0; j < x.rows(); ++j)
            op.column(input[j], [&](int i, Complex z) {
                const int row = output_index[i];
                if (row < rows)
                    entries.emplace_back(row, j, coefficient<Scalar>(z));
            });
        Eigen::SparseMatrix<Scalar> transition(rows, x.rows());
        transition.setFromTriplets(entries.begin(), entries.end());
        return transition * x;
    }
    Wave<Scalar> y = Wave<Scalar>::Zero(rows, x.cols());
    scatter(op, input, output_index, x, y);
    return y;
}
} // namespace glc::bloch_detail

namespace glc {
std::vector<Matrix> finite_bloch_block(const std::vector<Real> &, const bloch_detail::Operator &,
                                       const std::vector<int> &, std::size_t, bool, bool);
}
