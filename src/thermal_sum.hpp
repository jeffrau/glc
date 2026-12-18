#pragma once
#include "compensated_sum.hpp"
#include <vector>

namespace glc::thermal_detail {
using detail::add_compensated;

// A correction belongs to a single coefficient row. Fold it in once before
// taking a logarithm, dividing series or subtracting disconnected products.
template <typename T = Real> class TraceCorrection {
    std::vector<T> error;

  public:
    TraceCorrection(std::size_t order, bool enabled) : error(enabled ? order + 1 : 0) {}

    void add(std::vector<T> &row, std::size_t n, T value) {
        if (error.empty())
            row[n] += value;
        else
            add_compensated(row[n], error[n], value);
    }

    void finish(std::vector<T> &row) const {
        for (std::size_t n = 0; n < error.size(); ++n)
            row[n] += error[n];
    }
};
} // namespace glc::thermal_detail
