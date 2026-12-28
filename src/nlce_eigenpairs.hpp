#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <vector>

namespace glc::experimental::nlce_detail {

// Called only on an unordered eigensystem. Output, including scratch on
// the device, must be discarded on failure. The source H is never changed.
// The product callback forms HV and V*V from the same reordered basis.
template <class T, class Product>
bool verify_reorder(int n, double *levels, T *vectors, Product product) {
    if (!vectors || n < 2)
        return false;
    double scale = 0;
    for (int j = 0; j < n; ++j) {
        if (!std::isfinite(levels[j]))
            return false;
        scale = std::max(scale, std::abs(levels[j]));
    }
    if (!scale)
        return false;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return levels[a] == levels[b] ? a < b : levels[a] < levels[b]; });
    // Bound the total displacement, including runs of small inversions.
    std::vector<double> sorted(n);
    for (int j = 0; j < n; ++j) {
        sorted[j] = levels[order[j]];
        if (std::abs(sorted[j] - levels[j]) / scale > 1e-12)
            return false;
    }
    const std::size_t d = n;
    std::vector<T> tmp(d * d);
    for (int j = 0; j < n; ++j)
        std::copy_n(vectors + d * order[j], n, tmp.data() + d * j);
    std::copy(tmp.begin(), tmp.end(), vectors);
    std::copy(sorted.begin(), sorted.end(), levels);
    for (bool gram : {false, true}) {
        product(gram, vectors, tmp.data());
        for (int j = 0; j < n; ++j) {
            double squared = 0;
            for (int i = 0; i < n; ++i) {
                const auto p = i + d * j;
                // Scale before squaring so the check is independent of units.
                T error =
                    gram ? tmp[p] - T(i == j) : tmp[p] / scale - vectors[p] * (levels[j] / scale);
                squared += std::norm(error);
            }
            if (!(squared <= 1e-22))
                return false;
        }
    }
    return true;
}
} // namespace glc::experimental::nlce_detail
