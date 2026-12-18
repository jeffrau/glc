#pragma once
#include "glc/model.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace glc::detail {
// The estimates below are for one live allocation phase. Always compare
// by division so that even an unrepresentable request fails before allocation.
inline void check_support(std::size_t count, std::size_t bytes, std::size_t budget) {
    if (bytes && count > budget / bytes)
        throw std::length_error(
            "state support exceeds max_support_workspace_bytes per worker");
}

inline void check_sparse_size(std::size_t entries, std::size_t bytes, std::size_t budget) {
    if (entries > std::size_t(std::numeric_limits<int>::max()))
        throw std::length_error("sparse matrix exceeds the storage index range");
    check_support(entries, bytes, budget);
}

// Triplets grow geometrically. Eigen also constructs a transposed sparse
// temporary and the compressed operator during setFromTriplets.
inline constexpr std::size_t triplet_bytes =
    2 * sizeof(Eigen::Triplet<Complex>) + 2 * (sizeof(Complex) + sizeof(int));
inline void check_triplet_growth(const std::vector<Eigen::Triplet<Complex>> &items,
                                 std::size_t budget) {
    if (items.size() >= budget / triplet_bytes ||
        items.size() >= std::size_t(std::numeric_limits<int>::max()))
        check_sparse_size(items.size() + 1, triplet_bytes, budget);
}
} // namespace glc::detail
