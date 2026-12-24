#pragma once
#include "abstract_graph.hpp"

namespace glc::abstract_ht {
// Fast scalar placement on a one-colour Bravais lattice. The displacement
// encoding is injective for every difference of two vertices of the walk.
// Larger neighbourhoods retain the coordinate-based placement routine.
class Walks {
    using Mask = std::uint32_t;
    Map pos{};
    std::vector<int> steps, orbit;
    std::vector<std::vector<Mask>> reachable;
    int radius = 0;

  public:
    Walks(const Neighbours &table, int n, std::size_t bytes) {
        if (table.size() != 1 || table[0].empty() || table[0].size() > 31)
            return;
        std::vector<Cell> dirs;
        Cell ext{}, stride{};
        for (auto &a : table[0]) {
            dirs.push_back(a.site.cell);
            for (int i = 0; i < 3; ++i)
                ext[i] = std::max(ext[i], std::abs(a.site.cell[i]));
        }
        int span = 1;
        for (int i = 0; i < 3; ++i) {
            stride[i] = span;
            auto side = 2LL * n * ext[i] + 1;
            if (side > 1000000 / span)
                return;
            span *= int(side);
        }
        if (sizeof(Mask) * span * (n + 5) + 2048 > bytes)
            return;
        radius = span / 2;
        for (auto &v : dirs)
            steps.push_back(std::inner_product(v.begin(), v.end(), stride.begin(), 0));
        // Only identify first steps under verified bijections. Signed axis
        // permutations are cheap to test even in a primitive, oblique basis.
        std::vector<int> reps(steps.size());
        std::iota(reps.begin(), reps.end(), 0);
        Cell axes{0, 1, 2};
        do {
            for (unsigned sign = 0; sign < 8; ++sign) {
                std::vector<int> images;
                for (auto &v : dirs) {
                    Cell w{};
                    for (int i = 0; i < 3; ++i)
                        w[i] = v[axes[i]] * (sign >> i & 1 ? -1 : 1);
                    auto it = std::find(dirs.begin(), dirs.end(), w);
                    if (it == dirs.end())
                        break;
                    images.push_back(int(it - dirs.begin()));
                }
                if (images.size() == steps.size())
                    for (int i = 0; i < int(steps.size()); ++i)
                        reps[i] = std::min(reps[i], images[i]);
            }
        } while (std::next_permutation(axes.begin(), axes.end()));
        orbit.resize(steps.size());
        for (int i : reps)
            ++orbit[i];
        // For a given target displacement and remaining graph distance d,
        // which first steps could possibly finish the walk within d edges?
        reachable.resize(n + 1, std::vector<Mask>(span));
        std::vector<int> frontier{radius};
        for (int d = 1; d <= n; ++d) {
            auto &row = reachable[d];
            row = reachable[d - 1];
            std::vector<int> next;
            for (int x : frontier)
                for (int j = 0; j < int(steps.size()); ++j) {
                    int y = x + steps[j];
                    if (!row[y])
                        next.push_back(y);
                    row[y] |= Mask(1) << j;
                }
            frontier = std::move(next);
        }
    }
    Count count(const Shape &s, const Neighbours &table) {
        if (steps.empty() || s.v >= int(reachable.size()))
            return placements(s, table, [](auto &) {});
        int d[capacity][capacity];
        for (int i = 0; i < s.v; ++i)
            for (int j = 0; j < s.v; ++j)
                d[i][j] = i == j ? 0 : (s.adj[i] >> j & 1) ? 1 : capacity;
        for (int k = 0; k < s.v; ++k)
            for (int i = 0; i < s.v; ++i)
                for (int j = 0; j < s.v; ++j)
                    d[i][j] = std::min(d[i][j], d[i][k] + d[k][j]);
        // Every introduced vertex has an earlier neighbour. Bound the next
        // step by the shortest route to each earlier vertex. An adjacent
        // vertex enforces its edge exactly. Exclude all occupied positions.
        Map parent{};
        for (int i = 1; i < s.v; ++i)
            parent[i] = std::countr_zero(s.adj[i]);
        auto dfs = [&](auto &&self, int i) -> Count {
            int x = pos[parent[i]];
            Mask choices = (Mask(1) << steps.size()) - 1;
            for (int j = 0; j < i; ++j) {
                int z = radius + pos[j] - x;
                if (j != parent[i])
                    choices &= reachable[d[i][j] + 1][z] & ~reachable[1][z];
                // A collision means that the proposed step itself is z.
                if (!choices)
                    return 0;
            }
            if (i + 1 == s.v)
                return std::popcount(choices);
            Count ans = 0;
            for (auto m = choices; m; m &= m - 1) {
                int k = std::countr_zero(m), mult = i == 1 ? orbit[k] : 1;
                if (!mult)
                    continue;
                pos[i] = x + steps[k];
                auto v = self(self, i + 1);
                if (v > (INT64_MAX - ans) / mult)
                    throw std::overflow_error("abstract walk count overflow");
                ans += mult * v;
            }
            return ans;
        };
        return dfs(dfs, 1);
    }
};
} // namespace glc::abstract_ht
