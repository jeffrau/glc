#pragma once
#include "glc/model.hpp"
#include <map>
#include <numeric>

namespace glc::thermal_detail {
using Operators = std::vector<std::pair<std::size_t, Sparse>>;

// Kubo derivatives and adjacent equal-time insertions must both sum the
// sector traces before normalizing. Keep the original global probe indices.
template <class F>
std::size_t trace_blocks(const Sparse &h, const Operators &ops, bool split, F evaluate) {
    using Entries = std::vector<Eigen::Triplet<Complex>>;
    const int d = h.rows();
    // Exact invariant components of the union, including off-diagonal sources.
    std::vector<int> parent(d), index(d, -1);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    auto join = [&](const Sparse &a) {
        for (int j = 0; j < d; ++j)
            for (Sparse::InnerIterator it(a, j); it; ++it)
                if (it.row() != j && it.value() != Complex{})
                    parent[root(it.row())] = root(j);
    };
    if (split) {
        join(h);
        for (auto &[id, op] : ops)
            join(op);
    } else
        std::fill(parent.begin(), parent.end(), 0);
    std::map<int, std::vector<int>> blocks;
    for (int j = 0; j < d; ++j)
        blocks[root(j)].push_back(j);
    for (const auto &[label, ids] : blocks) {
        int size = int(ids.size());
        for (int i = 0; i < size; ++i)
            index[ids[i]] = i;
        auto restrict = [&](const Sparse &a) {
            Entries e;
            for (int j = 0; j < size; ++j)
                for (Sparse::InnerIterator it(a, ids[j]); it; ++it)
                    e.emplace_back(index[it.row()], j, it.value());
            Sparse b(size, size);
            b.setFromTriplets(e.begin(), e.end());
            return b;
        };
        Operators local;
        for (auto &[id, op] : ops) {
            auto q = restrict(op);
            if (q.nonZeros())
                local.emplace_back(id, std::move(q));
        }
        evaluate(restrict(h), local);
        for (int id : ids)
            index[id] = -1;
    }
    return blocks.size();
}
} // namespace glc::thermal_detail
