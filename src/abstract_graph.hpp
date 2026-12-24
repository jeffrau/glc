#pragma once
#include "glc/clusters.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace glc::abstract_ht {
constexpr int capacity = 17;
using Map = std::array<int, capacity>;
using Count = std::int64_t;
struct Edge {
    int a, b, color;
};
struct Shape {
    int v = 1, e = 0;
    Edge edges[capacity]{};
    unsigned adj[capacity]{};
    unsigned char type[capacity][capacity]{};
    unsigned side = 0;
    void add(int i, int j, int c) {
        if (j == v) {
            if (!(side >> i & 1))
                side |= 1u << j;
            ++v;
        }
        edges[e++] = {i, j, c};
        adj[i] |= 1u << j;
        adj[j] |= 1u << i;
        type[i][j] = type[j][i] = c + 1;
    }
    unsigned reach(int i, int skip = -1) const {
        unsigned reached = 0, pending = 1u << i;
        while (pending) {
            int x = std::countr_zero(pending);
            unsigned y = adj[x];
            if (skip >= 0) {
                auto [a, b, c] = edges[skip];
                if (x == a)
                    y ^= 1u << b;
                if (x == b)
                    y ^= 1u << a;
            }
            reached |= 1u << x;
            pending = (pending | y) & ~reached;
        }
        return reached;
    }
    std::vector<unsigned> bridges() const {
        std::vector<unsigned> out;
        for (int k = 0; k < e; ++k) {
            auto u = reach(edges[k].a, k);
            if (u + 1 != (1u << v))
                out.push_back(u);
        }
        return out;
    }
    int leaves() const {
        int n = 0;
        for (int i = 0; i < v; ++i)
            n += std::has_single_bit(adj[i]);
        return n;
    }
    // Every vertex after the first has an earlier neighbour. This order is
    // also useful for the exact bijection test on nearly regular graphs.
    Shape component(unsigned keep, int skip, Map &back) const {
        Shape g;
        unsigned used = 0, next = keep & -keep;
        Map ids;
        int n = 0;
        while (next) {
            int i = std::countr_zero(next);
            ids[i] = n;
            back[n++] = i;
            used |= 1u << i;
            auto links = adj[i];
            if (skip >= 0) {
                auto [a, b, c] = edges[skip];
                if (i == a)
                    links ^= 1u << b;
                if (i == b)
                    links ^= 1u << a;
            }
            for (auto q = links & used; q; q &= q - 1) {
                int j = std::countr_zero(q);
                g.add(ids[j], ids[i], type[i][j] - 1);
            }
            next = (next | links) & keep & ~used;
        }
        if (n != std::popcount(keep))
            throw std::logic_error("disconnected abstract child");
        return g;
    }
};
struct Label {
    std::uint64_t tag = 0;
    std::array<unsigned, capacity> code{};
    explicit Label(const Shape &g) {
        for (int i = 0; i < g.v; ++i)
            code[i] = std::popcount(g.adj[i]);
        for (int r = 0; r < 4; ++r) {
            auto old = code;
            for (int i = 0; i < g.v; ++i) {
                unsigned h = 31 * old[i];
                for (unsigned k = g.adj[i]; k; k &= k - 1) {
                    int j = std::countr_zero(k);
                    unsigned x = old[j] + g.type[i][j] * 1009u;
                    h += x * (x + 17u);
                }
                code[i] = h ^ (h >> 15);
            }
        }
        tag = g.v * 100 + g.e;
        for (int i = 0; i < g.v; ++i)
            tag += std::uint64_t(code[i]) * (code[i] + 3u);
    }
};
struct Graph {
    Shape g;
    Label label;
    explicit Graph(const Shape &s) : g(s), label(s) {}
    // Refinement only selects a bucket. Match every edge and nonedge,
    // including its colour, under an actual vertex permutation.
    Count maps(const Shape &x, const Label &l, Map &image, bool all = false) const {
        if (x.v != g.v || x.e != g.e)
            return 0;
        auto visit = [&](auto &&self, int i, unsigned used) -> Count {
            if (i == g.v)
                return 1;
            unsigned a = x.adj[i] & ((1u << i) - 1);
            unsigned mask = 0;
            for (unsigned u = a; u; u &= u - 1)
                mask |= 1u << image[std::countr_zero(u)];
            unsigned candidates = a ? g.adj[image[std::countr_zero(a)]] : ((1u << g.v) - 1);
            Count ans = 0;
            for (unsigned u = candidates & ~used; u; u &= u - 1) {
                int j = std::countr_zero(u);
                if (l.code[i] != label.code[j] || (g.adj[j] & used) != mask)
                    continue;
                bool ok = true;
                for (unsigned w = a; w; w &= w - 1) {
                    int z = std::countr_zero(w);
                    if (x.type[i][z] != g.type[j][image[z]]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    continue;
                int mult = 1;
                if (all)
                    for (unsigned w = u & (u - 1); w; w &= w - 1) {
                        int z = std::countr_zero(w);
                        if (g.adj[j] == g.adj[z] &&
                            std::equal(g.type[j], g.type[j] + g.v, g.type[z])) {
                            u ^= 1u << z;
                            ++mult;
                        }
                    }
                image[i] = j;
                ans += mult * self(self, i + 1, used | (1u << j));
                if (ans && !all)
                    return ans;
            }
            return ans;
        };
        return visit(visit, 0, 0);
    }
    Count automorphisms() const {
        Map p;
        return maps(g, label, p, true);
    }
};
struct Catalogue {
    std::vector<Graph> graphs;
    std::unordered_map<std::uint64_t, std::vector<int>> bins;
    int locate(const Shape &x, const Label &l, Map &p) const {
        auto it = bins.find(l.tag);
        if (it != bins.end())
            for (int id : it->second)
                if (graphs[id].maps(x, l, p))
                    return id;
        return -1;
    }
    int insert(const Shape &x, std::size_t limit) {
        Label l(x);
        Map p;
        int h = locate(x, l, p);
        if (h >= 0)
            return h;
        if (graphs.size() >= limit || graphs.size() >= std::size_t(INT_MAX))
            throw std::length_error("abstract_graphs exceeds max_clusters");
        int id = graphs.size();
        bins[l.tag].push_back(id);
        graphs.emplace_back(x);
        return id;
    }
    void grow(int order, int marks, bool bipartite, const std::vector<int> &degree,
              std::size_t limit, std::size_t bytes, Progress progress) {
        if (bytes < sizeof(Graph) * 2 + 256)
            throw std::length_error("abstract graph catalogue exceeds max_support_workspace_bytes");
        insert(Shape{}, limit);
        int level = 0;
        for (std::size_t id = 0; id < graphs.size(); ++id) {
            Shape s = graphs[id].g;
            if (level != s.e) {
                if (progress)
                    progress(s.e, graphs.size());
                level = s.e;
            }
            if (s.e == order)
                break;
            for (int color = 0; color < int(degree.size()); ++color) {
                Map d{};
                for (int k = 0; k < s.e; ++k)
                    if (s.edges[k].color == color) {
                        ++d[s.edges[k].a];
                        ++d[s.edges[k].b];
                    }
                for (int i = 0; i < s.v; ++i)
                    if (d[i] < degree[color])
                        for (int j = i + 1; j <= s.v; ++j) {
                            if (d[j] >= degree[color] || s.type[i][j])
                                continue;
                            if (bipartite && j < s.v && !(((s.side >> i) ^ (s.side >> j)) & 1))
                                continue;
                            Shape t = s;
                            t.add(i, j, color);
                            // A future bond can remove at most two exposed tips.
                            if (t.e > 1 && t.leaves() > marks + 2 * (order - t.e))
                                continue;
                            if (graphs.size() >= bytes / (sizeof(Graph) * 2 + 192))
                                throw std::length_error(
                                    "abstract graph catalogue exceeds max_support_workspace_bytes");
                            insert(t, limit);
                        }
            }
        }
    }
};
struct Neighbour {
    Site site;
    int color;
};
using Neighbours = std::vector<std::vector<Neighbour>>;
// Labelled, non-induced placements with the first vertex fixed in the cell.
// Pick constrained vertices first. Test all additional incident edges.
template <class Visit>
Count placements(const Shape &g, const Neighbours &table, Visit visit, bool first_only = false) {
    Map order{}, base{};
    std::array<Site, capacity> pos;
    unsigned used = 0;
    for (int i = 0; i < g.v; ++i) {
        int best = -1, x = -1;
        for (int j = 0; j < g.v; ++j)
            if (!(used >> j & 1)) {
                int score = 32 * std::popcount(g.adj[j] & used) + std::popcount(g.adj[j]);
                if (score > best) {
                    x = j;
                    best = score;
                }
            }
        order[i] = x;
        if (i)
            base[i] = std::countr_zero(g.adj[x] & used);
        used |= 1u << x;
    }
    Count total = 0;
    auto walk = [&](auto &&self, int i, unsigned taken) -> void {
        if (i == g.v) {
            if (total == INT64_MAX)
                throw std::overflow_error("abstract embedding overflow");
            ++total;
            visit(pos);
            return;
        }
        const int a = base[i], b = order[i];
        for (auto &step : table[pos[a].basis]) {
            if (step.color + 1 != g.type[a][b])
                continue;
            Site next{pos[a].cell + step.site.cell, step.site.basis};
            bool ok = true;
            for (int j = 0; j < i; ++j)
                if (pos[order[j]] == next) {
                    ok = false;
                    break;
                }
            if (!ok)
                continue;
            for (unsigned z = (g.adj[b] & taken) ^ (1u << a); z; z &= z - 1) {
                int k = std::countr_zero(z);
                auto &links = table[pos[k].basis];
                if (std::none_of(links.begin(), links.end(), [&](auto &p) {
                        return p.color + 1 == g.type[k][b] && p.site.basis == next.basis &&
                               pos[k].cell + p.site.cell == next.cell;
                    })) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                pos[b] = next;
                self(self, i + 1, taken | (1u << b));
                if (first_only && total)
                    return;
            }
        }
    };
    for (int i = 0; i < int(table.size()); ++i) {
        pos[order[0]] = {{}, i};
        walk(walk, 1, 1u << order[0]);
        if (first_only && total)
            break;
    }
    return total;
}
} // namespace glc::abstract_ht
