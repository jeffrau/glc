#pragma once
#include "glc/clusters.hpp"
#include <stdexcept>
#include <type_traits>

namespace glc::detail {
// For catalogues whose records vary in size. Charge storage when a new
// record actually survives, rather than multiplying a guessed maximum
// number of clusters by the cost of the largest possible record.
struct inventory_budget {
    std::size_t remaining;
    void take(std::size_t n, std::size_t bytes) {
        if (bytes && n > remaining / bytes)
            throw std::length_error("cluster inventory exceeds max_support_workspace_bytes");
        remaining -= n * bytes;
    }

    // The ordered index owns a copy of each key. Include the link and
    // allocation overheads for the node and its key's instance array.
    template <class T> void key(const std::map<Cluster, T> &, const Cluster &c) {
        take(1, sizeof(typename std::map<Cluster, T>::value_type) + 8 * sizeof(void *));
        take(c.size(), sizeof(Instance));
    }

    // Charge only the dynamic payload here. The enclosing node or vector
    // already accounts for the value itself.
    void payload(const Series &s) { payload(s.c); }
    void payload(const Sparse &s) {
        take(s.outerSize() + 1, sizeof(Sparse::StorageIndex));
        take(s.data().allocatedSize(), sizeof(Complex) + sizeof(Sparse::StorageIndex));
        if (!s.isCompressed())
            take(s.outerSize(), sizeof(Sparse::StorageIndex));
    }
    template <class T> void payload(const std::vector<T> &rows) {
        if (!rows.capacity())
            return;
        take(1, 2 * sizeof(void *));
        take(rows.capacity(), sizeof(T));
        if constexpr (std::is_same_v<T, Series> || std::is_same_v<T, Sparse> ||
                      std::is_same_v<T, std::vector<Complex>>)
            for (const auto &row : rows)
                payload(row);
    }
    template <class K, class V> void payload(const std::map<K, V> &rows) {
        take(rows.size(), sizeof(typename std::map<K, V>::value_type) + 6 * sizeof(void *));
        for (const auto &[key, row] : rows)
            payload(row);
    }

    void clusters(const std::vector<Cluster> &items) {
        take(items.capacity(), sizeof(Cluster));
        for (auto &c : items) {
            take(1, 2 * sizeof(void *));
            take(c.capacity(), sizeof(Instance));
        }
    }
};
} // namespace glc::detail
