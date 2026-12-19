#pragma once
#include "classical_placements.hpp"
#include <numeric>

namespace glc::classical::blocks {

// A symmetric vertex tensor is indexed by a site and the multiplicities
// of its intrinsic Cartesian components. These are raw derivatives, not
// Taylor coefficients. The same indices label the attachment series.
struct Components {
    struct Split {
        int left, right, choose;
    };
    struct Vertex {
        int rank;
        bool odd_component, forbidden = false;
        Powers powers;
        std::vector<int> raise;
        std::vector<Split> splits;
    };
    struct Entry {
        int left, right, factor;
        auto operator<=>(const Entry &) const = default;
    };
    std::vector<int> roots, reversed;
    std::vector<Vertex> vertices;
    std::vector<std::vector<Entry>> matrices;

    // Number of weak compositions of ranks 0..p into n coordinates.
    static std::size_t size(std::size_t n, int p) {
        std::size_t count = 1;
        for (int i = 1; i <= p; ++i)
            count = checked_product(count, n + i) / i;
        return count;
    }

    void site(int n, int p, Space &space) {
        std::size_t count = size(n, p);
        require(count <= INT_MAX - vertices.size(), "too many Cartesian vertex indices");
        space.keep(count, 224 + 3 * sizeof(int) * std::size_t(n), "Cartesian vertices");
        // Every possible pair (left,right) of combined rank <= p occurs
        // just once, at its sum. Account for vector capacity as well.
        space.keep(size(2 * std::size_t(n), p) - count, 2 * sizeof(Split),
                   "Cartesian vertex partitions");
        std::map<Powers, int> index;
        int base = int(vertices.size());
        roots.push_back(base);
        auto append = [&](const Powers &a, int k) {
            auto [it, fresh] = index.try_emplace(a, int(vertices.size()));
            if (fresh) {
                bool odd = std::any_of(a.begin(), a.end(), [](unsigned j) { return j & 1; });
                vertices.push_back({k, odd, false, a, {}, {}});
            }
            return it->second;
        };
        append(Powers(n), 0);
        for (int id = base; id < int(vertices.size()); ++id) {
            int k = vertices[id].rank;
            if (k == p)
                break;
            Powers a = vertices[id].powers;
            std::vector<int> next(n);
            for (int j = 0; j < n; ++j) {
                ++a[j];
                next[j] = append(a, k + 1);
                --a[j];
            }
            vertices[id].raise = std::move(next);
        }
        for (int id = base + 1; id < int(vertices.size()); ++id) {
            auto &v = vertices[id];
            const auto &a = v.powers;
            // Enumerate only occupied coordinates. The binomial selects
            // a subtuple containing one distinguished leg of a.
            std::vector<int> active;
            for (int j = 0; j < n; ++j)
                if (a[j])
                    active.push_back(j);
            Powers b(n), c = a;
            auto split = [&](auto &&self, std::size_t i, Count choices) -> void {
                if (i == active.size()) {
                    if (nonzero(b))
                        v.splits.push_back({index.at(b), index.at(c), int(choices)});
                    return;
                }
                int j = active[i];
                Count binom = 1;
                for (unsigned x = 0; x <= a[j]; ++x) {
                    b[j] = x;
                    c[j] = a[j] - x;
                    Count ways = i == 0 ? binom * x / a[j] : binom;
                    self(self, i + 1, choices * ways);
                    binom = binom * (a[j] - x) / (x + 1);
                }
            };
            split(split, 0, 1);
        }
    }
};

template <class Scalar> struct VectorLayout : Components {
    std::vector<Row<Scalar>> factors;
    std::size_t reflected = 0;

    // Give each directed bond its projected matrix, including source
    // coefficients. A common walk count is legal only if both directions
    // of all bonds have the identical matrix in the local coordinates.
    VectorLayout(const PreparedSpins<Scalar> &m, Geometry &geo, int order, Space &space) {
        // Reflect intrinsic component i at every site that has it.
        // The measure is invariant. Certify the sign of EACH projected
        // term, including the sources, with no tolerance. An off-diagonal
        // matrix entry breaks both individual reflections.
        std::vector<bool> broken;
        for (int t = 0; t < int(m.sites.size()); ++t) {
            const auto &s = m.sites[t];
            site(s.n, geo.steps[t].empty() ? 0 : order, space);
            if (broken.size() < std::size_t(s.n))
                broken.resize(s.n);
            for (const auto &f : s.terms)
                for (const auto &[powers, value] : f)
                    for (int i = 0; i < s.n; ++i)
                        if (powers[i] & 1)
                            broken[i] = true;
        }
        auto colour = [&](std::vector<Entry> matrix) {
            std::sort(matrix.begin(), matrix.end());
            auto it = std::find(matrices.begin(), matrices.end(), matrix);
            if (it != matrices.end())
                return int(it - matrices.begin());
            space.keep(1, 96 + sizeof(Entry) * matrix.capacity(), "directed vertex matrices");
            matrices.push_back(std::move(matrix));
            return int(matrices.size()) - 1;
        };
        for (const auto &b : m.links) {
            std::map<std::pair<int, int>, Row<Scalar>> entries;
            int n = m.sites[b.a].n;
            for (int j = 0; j < m.channels; ++j)
                for (const auto &[p, value] : b.terms[j]) {
                    int x = int(std::find(p.begin(), p.begin() + n, 1) - p.begin());
                    int y = int(std::find(p.begin() + n, p.end(), 1) - p.begin()) - n;
                    require(x < n && y < m.sites[b.b].n, "expected bilinear exchange");
                    if (x != y)
                        broken[x] = broken[y] = true;
                    auto &f = entries.try_emplace({x, y}, m.channels).first->second;
                    f[j] += value;
                }
            std::vector<Entry> forward, reverse;
            for (const auto &[xy, row] : entries) {
                int id = int(std::find(factors.begin(), factors.end(), row) - factors.begin());
                if (id == int(factors.size())) {
                    space.keep(1, storage(row) + 64, "vertex bond factors");
                    factors.push_back(row);
                }
                forward.push_back({xy.first, xy.second, id});
                reverse.push_back({xy.second, xy.first, id});
            }
            int u = colour(std::move(forward)), v = colour(std::move(reverse));
            geo.steps[b.a].at({b.delta, b.b}) = u;
            geo.steps[b.b].at({Cell{} - b.delta, b.a}) = v;
            // Reversing a graph edge transposes every projected channel.
            reversed.resize(matrices.size());
            reversed[u] = v;
            reversed[v] = u;
        }
        geo.common = matrices.size() == 1;
        reflected = std::count(broken.begin(), broken.end(), false);
        // A rooted cumulant is zero if its external legs change sign
        // under any certified reflection. The derivative of the block
        // polynomial is safe too: each decorated line conserves parity,
        // so such a term always has a second forbidden vertex.
        for (auto &v : vertices)
            for (std::size_t i = 0; i < v.powers.size(); ++i)
                if (!broken[i] && (v.powers[i] & 1))
                    v.forbidden = true;
    }
};
} // namespace glc::classical::blocks
