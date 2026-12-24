#pragma once
#include "compensated_sum.hpp"
#include "local_space.hpp"
#include "renyi_cuts.hpp"
#include <numeric>
#include <unordered_map>

namespace glc::experimental::replica {
using local_detail::Space;
using Polynomial = std::vector<Matrix>;

// Each nonzero wavefunction entry is an edge between a partial product
// state on A and one on B. Connected components give orthogonal Schmidt
// blocks even when there are no explicit charge labels.
struct Entry {
    int row, a, b, first;
};
struct Block {
    std::vector<Entry> edges;
    int rows = 0, cols = 0;
};

inline std::vector<Block> blocks(const Space &s, Mask mask, const std::vector<int> &first, int n) {
    using Label = std::pair<int, int>; // compact id and first incident edge
    std::unordered_map<int, Label> ranks[2];
    std::map<std::vector<int>, Label> tuples[2];
    std::vector<Entry> edges;
    std::vector<int> parent;
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    auto label = [&](auto &index, const auto &key, int r) {
        auto [it, fresh] = index.try_emplace(key, int(index.size()), r);
        if (!fresh) {
            int a = root(it->second.second), b = root(r);
            parent[std::max(a, b)] = std::min(a, b);
        }
        return it->second.first;
    };
    for (int i = 0; i < int(s.size()); ++i) {
        int k = first.empty() ? 0 : first[i];
        if (k > n)
            continue;
        int r = int(edges.size());
        parent.push_back(r);
        if (s.ranked()) {
            int x = 0;
            for (Mask bits = mask; bits; bits &= bits - 1) {
                int j = std::countr_zero(bits);
                x += s.digit(s.ranks[i], j) * s.strides[j];
            }
            edges.push_back({i, label(ranks[0], x, r), label(ranks[1], s.ranks[i] - x, r), k});
        } else {
            std::vector<int> sides[2];
            for (std::size_t j = 0; j < s.dims.size(); ++j)
                sides[(mask >> j) & 1].push_back((*s.tuples[i])[j]);
            edges.push_back({i, label(tuples[0], sides[0], r), label(tuples[1], sides[1], r), k});
        }
    }
    std::vector<Block> out;
    std::vector<int> a(edges.size(), -1), b(edges.size(), -1), group(edges.size(), -1);
    for (int i = 0; i < int(edges.size()); ++i) {
        auto &id = group[root(i)];
        if (id < 0) {
            id = int(out.size());
            out.emplace_back();
        }
        auto &block = out[id];
        auto &e = edges[i];
        if (a[e.a] < 0)
            a[e.a] = block.rows++;
        if (b[e.b] < 0)
            b[e.b] = block.cols++;
        block.edges.push_back({e.row, a[e.a], b[e.b], e.first});
    }
    for (auto &block : out)
        if (block.cols < block.rows) {
            std::swap(block.rows, block.cols);
            for (auto &e : block.edges)
                std::swap(e.a, e.b);
        }
    return out;
}

// Bound the matrix area before acquiring the single batch workspace lease.
// Removing edges with zero amplitude can only split these components.
inline long double area_bound(const Space &s, Mask mask) {
    long double a = 1, b = 1;
    for (std::size_t j = 0; j < s.dims.size(); ++j)
        ((mask >> j) & 1 ? a : b) *= s.dims[j];
    long double d = std::min(a, b);
    if (d * d <= s.size())
        return d * d;
    int width = 0;
    for (const auto &block : blocks(s, mask, {}, 0))
        width = std::max(width, block.rows);
    return static_cast<long double>(width) * width;
}

// In a closed replica trace, an open segment of order k with endpoints
// i,j must leave at least v[i]+v[j] powers for the other segment. Here
// v is the first nonzero order incident on each row. This holds for every
// proper power of rho, including rho itself, since the index is >= 2.
inline Polynomial density(Block &block, const std::vector<Vector> &psi) {
    int n = int(psi.size()) - 1;
    std::vector<int> v(block.rows, n + 1), order(block.rows), rank(block.rows);
    for (auto e : block.edges)
        v[e.a] = std::min(v[e.a], e.first);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return v[i] < v[j]; });
    for (int i = 0; i < block.rows; ++i)
        rank[order[i]] = i;
    Polynomial rho;
    for (int k = 0; k <= n; ++k) {
        // Both the segment and its complement have to touch the row.
        auto d = std::partition_point(order.begin(), order.end(),
                                      [&](int i) { return v[i] <= std::min(k, n - k); }) -
                 order.begin();
        rho.emplace_back(Matrix::Zero(d, d));
    }
    // Sparse column outer products. Include both directions, also for
    // complex waves. There is no amplitude threshold.
    auto &edges = block.edges;
    auto cost = [&](Entry x) { return x.first + v[x.a]; };
    std::erase_if(edges, [&](Entry x) { return cost(x) > n; });
    std::sort(edges.begin(), edges.end(),
              [&](Entry x, Entry y) { return x.b != y.b ? x.b < y.b : cost(x) < cost(y); });
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto x = edges[i];
        for (std::size_t j = i; j < edges.size(); ++j) {
            const auto y = edges[j];
            if (x.b != y.b || cost(x) + cost(y) > n)
                break;
            int last = n - v[x.a] - v[y.a];
            for (int k = x.first + y.first; k <= last; ++k) {
                Complex z = 0;
                for (int l = x.first; l <= k - y.first; ++l)
                    z += psi[l][x.row] * std::conj(psi[k - l][y.row]);
                rho[k](rank[x.a], rank[y.a]) += z;
                if (i != j)
                    rho[k](rank[y.a], rank[x.a]) += std::conj(z);
            }
        }
    }
    return rho;
}

inline Polynomial product(const Polynomial &a, const Polynomial &b) {
    Polynomial out;
    for (std::size_t k = 0; k < a.size(); ++k) {
        auto d = a[k].rows();
        auto &c = out.emplace_back(Matrix::Zero(d, d));
        for (std::size_t l = 0; l <= k; ++l) {
            auto &u = a[l], &v = b[k - l];
            auto rows = std::min(d, u.rows()), cols = std::min(d, v.rows());
            auto inner = std::min(u.cols(), v.rows());
            if (rows && cols && inner)
                c.topLeftCorner(rows, cols).noalias() +=
                    u.topLeftCorner(rows, inner) * v.topLeftCorner(inner, cols);
        }
    }
    return out;
}

inline void trace_power(const Polynomial &rho, int index, Series &sum, Series &err) {
    Polynomial power;
    const Polynomial *left = &rho;
    unsigned m = unsigned(index - 1);
    for (unsigned bit = std::bit_floor(m) >> 1; bit; bit >>= 1) {
        power = product(*left, *left);
        if (bit & m)
            power = product(power, rho);
        left = &power;
    }
    for (std::size_t k = 0; k < rho.size(); ++k)
        for (std::size_t l = 0; l <= k; ++l) {
            auto &u = (*left)[l], &v = rho[k - l];
            int d = std::min(u.rows(), v.rows());
            for (int j = 0; j < d; ++j)
                for (int i = 0; i < d; ++i)
                    detail::add_compensated(sum.c[k], err.c[k],
                                            (std::conj(u(i, j)) * v(i, j)).real());
        }
}

inline std::vector<Series> contract(const Space &s, const std::vector<Vector> &psi,
                                    const std::vector<int> &first, Mask mask,
                                    const std::vector<int> &indices, std::size_t &largest) {
    int n = int(psi.size()) - 1;
    std::vector<Series> sums(indices.size(), Series(n)), errors = sums;
    for (auto &block : blocks(s, mask, first, n)) {
        // A block starting at p costs at least 2*q*p in Tr rho^q.
        int p = n + 1;
        for (auto e : block.edges)
            p = std::min(p, e.first);
        if (p > n / 2 / *std::min_element(indices.begin(), indices.end()))
            continue;
        auto rho = density(block, psi);
        largest = std::max(largest, std::size_t(rho[n / 2].rows()));
        for (std::size_t j = 0; j < indices.size(); ++j)
            if (p <= n / 2 / indices[j])
                trace_power(rho, indices[j], sums[j], errors[j]);
    }
    // Blocks are orthogonal, not independent product systems.
    for (std::size_t j = 0; j < indices.size(); ++j)
        sums[j] = (Real(1) / (1 - indices[j])) * logarithm(sums[j] + errors[j]);
    return sums;
}
} // namespace glc::experimental::replica
