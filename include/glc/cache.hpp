#pragma once
#include "glc/model.hpp"
#include <array>
#include <bit>
#include <functional>
#include <cstdint>
#include <unordered_map>
namespace glc {
struct CacheStats {
    std::size_t hits = 0, misses = 0, entries = 0, bytes = 0;
};
// Exact value keys: hash collisions are resolved by full vector equality.
// Matrix coefficients are stored sparsely; floating point padding is never hashed.
using KernelKey = std::vector<Real>;
inline void append_matrix(KernelKey &key, const Matrix &m) {
    key.push_back(m.rows());
    key.push_back(m.cols());
    auto count_index = key.size();
    key.push_back(0);
    for (Eigen::Index i = 0; i < m.size(); ++i)
        if (m.data()[i] != Complex{}) {
            key.push_back(i);
            key.push_back(m.data()[i].real());
            key.push_back(m.data()[i].imag());
            key[count_index] += 1;
        }
}
inline void append_matrix(KernelKey &key, const Sparse &m) {
    key.push_back(m.rows());
    key.push_back(m.cols());
    key.push_back(m.nonZeros());
    for (int col = 0; col < m.outerSize(); ++col)
        for (Sparse::InnerIterator entry(m, col); entry; ++entry) {
            key.push_back(entry.row() + entry.col() * m.rows());
            key.push_back(entry.value().real());
            key.push_back(entry.value().imag());
        }
}
template <class Operator, class ObservableOperator = Matrix>
inline KernelKey kernel_key(const std::vector<Real> &diagonal, const Operator &v,
                            const ObservableOperator &q = {}, const std::vector<int> &dims = {}) {
    KernelKey key;
    key.reserve(diagonal.size() + 16);
    key.push_back(diagonal.size());
    key.insert(key.end(), diagonal.begin(), diagonal.end());
    key.push_back(dims.size());
    for (int d : dims)
        key.push_back(d);
    append_matrix(key, v);
    append_matrix(key, q);
    return key;
}
struct KernelHash {
    static std::size_t scalar(Real value) {
#ifdef GLC_QUAD
        // IEEE binary128 has no padding. Equal keys include both signed zeros.
        if (value == 0)
            return 0;
        auto [a, b] = std::bit_cast<std::array<std::uint64_t, 2>>(value);
        return std::hash<std::uint64_t>{}(a ^ std::rotl(b, 23));
#else
        return std::hash<Real>{}(value);
#endif
    }
    std::size_t operator()(const KernelKey &key) const {
        std::size_t hash = 0;
        for (Real value : key)
            hash ^= scalar(value) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        return hash;
    }
};
template <class Value> class KernelCache {
    std::unordered_map<KernelKey, Value, KernelHash> entries_;
    std::size_t budget_;

  public:
    CacheStats stats;
    explicit KernelCache(std::size_t budget) : budget_(budget) {}
    bool enabled() const {
        return budget_ != 0;
    }
    const Value *peek(const KernelKey &key) const {
        auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }
    const Value *find(const KernelKey &key) {
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            ++stats.misses;
            return nullptr;
        }
        ++stats.hits;
        return &it->second;
    }
    // Entries are never evicted. The returned address survives subsequent
    // insertions and rehashes, or is null when the entry did not fit.
    const Value *insert(KernelKey key, const Value &value, std::size_t value_bytes) {
        // Include conservative node/vector overhead in the memory accounting.
        std::size_t bytes = key.capacity() * sizeof(Real) + value_bytes + 256;
        if (bytes > budget_ || stats.bytes > budget_ - bytes)
            return nullptr;
        auto [it, added] = entries_.emplace(std::move(key), value);
        if (added) {
            stats.bytes += bytes;
            stats.entries = entries_.size();
        }
        return &it->second;
    }
};
inline CacheStats operator+(CacheStats a, CacheStats b) {
    return {a.hits + b.hits, a.misses + b.misses, a.entries + b.entries, a.bytes + b.bytes};
}
} // namespace glc
