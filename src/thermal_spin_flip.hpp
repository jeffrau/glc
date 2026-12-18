#pragma once
#include "glc/model.hpp"
#include <array>
#include <cmath>
#include <type_traits>

namespace glc {
// Reversing every local magnetic quantum number complements each mixed-radix
// digit. In the full tensor-product basis this is i -> dimension-1-i.
// Require exact commutation for BOTH H and Q, without a norm tolerance.
template<class Operator>
bool thermal_reversal_invariant(const Operator &op) {
    const int dimension = op.rows();
    if (op.cols() != dimension) return false;
    if constexpr (std::is_same_v<std::decay_t<Operator>, Sparse>) {
        for (int col = 0; col < op.outerSize(); ++col)
            for (Sparse::InnerIterator entry(op, col); entry; ++entry)
                if (entry.value() != op.coeff(dimension - 1 - entry.row(),
                                             dimension - 1 - entry.col())) return false;
    } else {
        for (int col = 0; col < dimension; ++col)
            for (int row = 0; row < dimension; ++row)
                if (op(row, col) != op(dimension - 1 - row, dimension - 1 - col))
                    return false;
    }
    return true;
}

// Preconditions: a sorted invariant component is mapped to itself by the
// global reversal, and op commutes with that reversal exactly. Its local
// indices are also reversed. Pair states are (|i> +/- |Pi>)/sqrt(2);
// a fixed state occurs only in the plus block. Pair/pair entries use the
// algebraically simplified expression, avoiding unnecessary square roots.
inline std::array<Sparse, 2> thermal_reversal_blocks(const Sparse &op) {
    const int size = op.rows();
    std::array<Sparse, 2> blocks;
    const Real sqrt_two = std::sqrt(2.L);
    for (int sign_index = 0; sign_index < 2; ++sign_index) {
        const Real sign = sign_index == 0 ? 1 : -1;
        const int reduced = (size + (sign_index == 0 ? 1 : 0)) / 2;
        std::vector<Eigen::Triplet<Complex>> entries;
        for (int col = 0; col < reduced; ++col) {
            const bool fixed_col = col == size - 1 - col;
            for (Sparse::InnerIterator entry(op, col); entry; ++entry) {
                const int row = entry.row();
                if (row >= reduced) continue;
                const bool fixed_row = row == size - 1 - row;
                const Real factor = fixed_row != fixed_col ? sqrt_two : 1;
                entries.emplace_back(row, col, factor * entry.value());
            }
            if (!fixed_col)
                for (Sparse::InnerIterator entry(op, size - 1 - col); entry; ++entry) {
                    const int row = entry.row();
                    if (row >= reduced || row == size - 1 - row) continue;
                    entries.emplace_back(row, col, sign * entry.value());
                }
        }
        blocks[sign_index].resize(reduced, reduced);
        blocks[sign_index].setFromTriplets(entries.begin(), entries.end());
        blocks[sign_index].prune([](int, int, Complex value) { return value != Complex{}; });
    }
    return blocks;
}
} // namespace glc
