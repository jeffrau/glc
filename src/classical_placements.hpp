#pragma once
#include "classical_blocks.hpp"
#include "classical_model.hpp"
#include <boost/multiprecision/cpp_int.hpp>

namespace glc::classical::blocks {

struct Geometry {
    using Steps = std::map<Site, int>;
    std::vector<Steps> steps;
    std::vector<int> edge_types;
    bool common = false;
    bool uniform() const {
        return steps.size() == 1 && common;
    }
    bool field = false;

    // A translation by one cell may exchange the colours. Try all eight
    // characters of Z^3 modulo 2. Failure merely disables the odd-cycle cut.
    bool bipartite() const {
        for (unsigned mask = 0; mask < 8; ++mask) {
            std::vector<int> parity(steps.size(), -1), queue;
            bool ok = true;
            for (int i = 0; ok && i < int(steps.size()); ++i) {
                if (parity[i] >= 0)
                    continue;
                parity[i] = 0;
                queue.push_back(i);
                while (ok && !queue.empty()) {
                    auto a = queue.back();
                    queue.pop_back();
                    for (auto &[step, colour] : steps[a]) {
                        int wanted = 1 - parity[a];
                        for (int j = 0; j < 3; ++j)
                            if (mask & bit(j))
                                wanted ^= step.cell[j] & 1;
                        int &b = parity[step.basis];
                        if (b < 0) {
                            b = wanted;
                            queue.push_back(step.basis);
                        } else if (b != wanted) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (ok)
                return true;
        }
        return false;
    }

    template <class T> Geometry(const PreparedSpins<T> &m, Space &space) {
        space.keep(m.sites.size() + m.links.size(), 320, "diagram geometry");
        steps.resize(m.sites.size());
        // Link colours include signed Hamiltonian and source factors.
        auto label = [](const auto &items, std::vector<int> &types, int i) {
            for (int k = 0; k < int(types.size()); ++k)
                if (items[types[k]].terms == items[i].terms)
                    return k;
            types.push_back(i);
            return int(types.size()) - 1;
        };
        for (int i = 0; i < int(m.sites.size()); ++i) {
            auto &s = m.sites[i];
            for (auto &[powers, value] : s.terms[0]) {
                unsigned parity = 0;
                for (auto x : powers)
                    parity ^= x;
                field |= (parity & 1) != 0;
            }
        }
        for (int i = 0; i < int(m.links.size()); ++i) {
            const auto &b = m.links[i];
            int e = label(m.links, edge_types, i);
            steps[b.a].emplace(Site{b.delta, b.b}, e);
            steps[b.b].emplace(Site{Cell{} - b.delta, b.a}, e);
        }
        common = edge_types.size() == 1;
    }
};

using Lines = std::vector<std::pair<int, int>>;
inline Lines lines(const Shape &g) {
    Lines out;
    for (int i = 0; i < g.n; ++i)
        for (Mask s = g.adj[i] & below(i); s; s &= s - 1)
            out.emplace_back(i, first(s));
    return out;
}

// No restrictions between nonadjacent vertices. Only test new incident
// bonds, keeping their colour until all parallel powers have been applied.
template <class Emit>
void weighted(const Geometry &geo, const Shape &g, const Lines &bonds, Emit emit) {
    std::array<int, capacity> order{}, site{}, edge{};
    std::array<Site, capacity> position{};
    Mask placed = 0;
    for (int i = 0; i < g.n; ++i) {
        int best = -1;
        for (Mask s = below(g.n) ^ placed; s; s &= s - 1) {
            int v = first(s);
            int score = capacity * std::popcount(g.adj[v] & placed) + std::popcount(g.adj[v]);
            if (score > best) {
                best = score;
                order[i] = v;
            }
        }
        placed |= bit(order[i]);
    }
    auto add = [&](auto &&self, int j, Mask done) -> void {
        if (j == g.n) {
            for (int i = 0; i < g.n; ++i)
                site[i] = position[i].basis;
            for (std::size_t k = 0; k < bonds.size(); ++k) {
                auto [a, b] = bonds[k];
                auto s = position[a], t = position[b];
                edge[k] = geo.steps[s.basis].at({t.cell - s.cell, t.basis});
            }
            emit(site, edge, Count(1));
            return;
        }
        int v = order[j];
        Mask earlier = g.adj[v] & done;
        auto from = position[first(earlier)];
        for (auto &[step, c] : geo.steps[from.basis]) {
            Site dest{from.cell + step.cell, step.basis};
            bool ok = true;
            for (Mask s = earlier & (earlier - 1); s; s &= s - 1) {
                auto other = position[first(s)];
                if (!geo.steps[other.basis].contains({dest.cell - other.cell, dest.basis})) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                position[v] = dest;
                self(self, j + 1, done | bit(v));
            }
        }
    };
    for (int i = 0; i < int(geo.steps.size()); ++i) {
        position[order[0]] = {{}, i};
        add(add, 1, bit(order[0]));
    }
}

// Certify a product of independent two-choice steps in any coordinates.
// If the set of steps is exactly {u + sum_i b_i v_i : b_i in {0,1}}
// with independent v_i and centre zero, a closed walk is equivalent to
// one closed +/-1 walk in each coordinate. The same holds for simultaneous
// cycle constraints. A pinned connected graph therefore has N^d placements,
// where N is the one-dimensional count. No primitive basis is required.
inline int product_dimension(const Geometry::Steps &steps) {
    int d = std::countr_zero(steps.size());
    if (d < 2 || d > 3 || !std::has_single_bit(steps.size()))
        return 1;
    using Point = std::array<std::int64_t, 3>;
    std::set<Point> points;
    for (auto &[s, type] : steps)
        points.insert({s.cell[0], s.cell[1], s.cell[2]});
    const Point u = *points.begin();
    std::array<Point, 3> v{};
    auto find = [&](auto &&self, auto it, int n) -> bool {
        if (n < d) {
            for (; it != points.end(); ++it) {
                for (int i = 0; i < 3; ++i)
                    v[n][i] = (*it)[i] - u[i];
                if (self(self, std::next(it), n + 1))
                    return true;
            }
            return false;
        }
        using Wide = boost::multiprecision::int128_t;
        Wide det = 0;
        bool independent = false;
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            Wide cofactor = Wide(v[0][j]) * v[1][k] - Wide(v[0][k]) * v[1][j];
            independent |= cofactor != 0;
            det += cofactor * v[2][i];
        }
        if (!independent || (d == 3 && !det))
            return false;
        for (int b = 0; b < (1 << d); ++b) {
            Point point = u;
            for (int j = 0; j < d; ++j)
                if (b & (1 << j))
                    for (int k = 0; k < 3; ++k)
                        point[k] += v[j][k];
            if (!points.contains(point))
                return false;
        }
        return true;
    };
    return find(find, std::next(points.begin()), 0) ? d : 1;
}

// With a common projected site and bond factor the same free placement
// count applies to every multiplicity assignment. Contract maximal paths
// to displacement tables. This includes arbitrary walks, not just paths
// avoiding already occupied sites.
struct Walks {
    using RowMap = std::map<Site, Count>;
    std::vector<RowMap> walk;
    int dimension = 1;
    Walks(const Geometry &geo, int p, Space &space) {
        if (!geo.uniform())
            return;
        dimension = product_dimension(geo.steps[0]);
        const Geometry::Steps signs = {{{{1, 0, 0}, 0}, 0}, {{{-1, 0, 0}, 0}, 0}};
        const auto &steps = dimension > 1 ? signs : geo.steps[0];
        space.keep(p + 1, sizeof(RowMap), "walk kernels");
        walk.resize(p + 1);
        space.keep(1, 96, "walk kernel");
        walk[0][{}] = 1;
        for (int n = 1; n <= p; ++n)
            for (auto &[u, m] : walk[n - 1])
                for (auto &[d, k] : steps) {
                    Site step{u.cell + d.cell, 0};
                    if (n == p && step != Site{})
                        continue;
                    auto [it, fresh] = walk[n].try_emplace(step);
                    if (fresh)
                        space.keep(1, 96, "walk kernel");
                    increment(it->second, m);
                }
    }
    Count count(const Shape &g) const {
        Count axis = count_walks(g), result = axis;
        for (int i = 1; i < dimension; ++i)
            result = product(result, axis);
        return result;
    }
    Count count_walks(const Shape &g) const {
        Mask core = 0;
        int anchor = 0;
        for (int i = 0; i < g.n; ++i) {
            int d = std::popcount(g.adj[i]);
            if (d != 2)
                core |= bit(i);
            if (d > std::popcount(g.adj[anchor]))
                anchor = i;
        }
        Count sum = 0;
        if (!core) {
            auto it = walk[g.n].find({});
            return it == walk[g.n].end() ? 0 : it->second;
        }
        struct Path {
            int from, n;
        };
        std::array<std::vector<Path>, capacity> incident;
        for (Mask vertices = core; vertices; vertices &= vertices - 1) {
            int i = first(vertices);
            for (Mask s = g.adj[i]; s; s &= s - 1) {
                int prev = i, v = first(s), n = 1;
                while (!(core & bit(v))) {
                    int next = first(g.adj[v] ^ bit(prev));
                    prev = v;
                    v = next;
                    ++n;
                }
                incident[v].push_back({i, n});
            }
        }
        // Place tightly constrained vertices early. Of parallel paths to
        // known endpoints, enumerate just the shortest and look up the rest.
        std::array<int, capacity> order{};
        std::array<std::vector<Path>, capacity> incoming;
        Mask seen = bit(anchor);
        const int size = std::popcount(core);
        for (int j = 1; j < size; ++j) {
            int best = -1;
            for (Mask s = core ^ seen; s; s &= s - 1) {
                int v = first(s), score = 0;
                for (auto [a, n] : incident[v])
                    if (seen & bit(a))
                        score += 1024 / n;
                if (score > best) {
                    best = score;
                    order[j] = v;
                }
            }
            auto &paths = incoming[j];
            for (auto path : incident[order[j]])
                if (seen & bit(path.from))
                    paths.push_back(path);
            std::sort(paths.begin(), paths.end(), [](Path a, Path b) { return a.n < b.n; });
            seen |= bit(order[j]);
        }
        std::array<Site, capacity> pos{};
        auto traverse = [&](auto &&self, int j, Count w) -> void {
            if (j == size) {
                increment(sum, w);
                return;
            }
            auto &paths = incoming[j];
            const auto &start = pos[paths[0].from];
            for (auto &[step, mult] : walk[paths[0].n]) {
                Site dest{start.cell + step.cell, step.basis};
                Count ways = product(w, mult);
                for (std::size_t k = 1; k < paths.size(); ++k) {
                    auto [a, n] = paths[k];
                    auto &tab = walk[n];
                    auto it = tab.find({dest.cell - pos[a].cell, dest.basis});
                    if (it == tab.end()) {
                        ways = 0;
                        break;
                    }
                    ways = product(ways, it->second);
                }
                if (ways) {
                    pos[order[j]] = dest;
                    self(self, j + 1, ways);
                }
            }
        };
        traverse(traverse, 1, 1);
        return sum;
    }
};
} // namespace glc::classical::blocks
