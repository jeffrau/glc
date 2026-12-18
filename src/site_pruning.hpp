#pragma once
#include "glc/expansions.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace glc {
// Each pure pair-creation step visits one site of each bipartite color.
// Vacuum contributions must visit every active site twice. A one-particle
// contribution can save two visits on its endpoint color. These necessary
// bounds remain monotone when sites are added to a support.
inline ClusterFilter pair_creation_filter(const Prepared &p, std::size_t order, bool excitations) {
    if (p.terms.empty())
        return {};
    for (const auto &q : p.q_bonds)
        if (q.squaredNorm() != 0)
            return {};
    for (const auto &q : p.q_onsite) {
        Matrix off = q;
        off.diagonal().setZero();
        if (off.squaredNorm() != 0)
            return {};
    }
    for (const auto &term : p.terms) {
        if (term.sites.size() != 2)
            return {};
        int da = p.model->atoms[term.sites[0].basis].twice_spin + 1;
        for (int row = 0; row < term.h.rows(); ++row)
            for (int col = 0; col < term.h.cols(); ++col)
                if (term.h(row, col) != Complex{}) {
                    int left = row % da - col % da;
                    int right = row / da - col / da;
                    if (std::abs(left) != 1 || right != left)
                        return {};
                }
    }
    const Model &model = *p.model;
    auto translation_color = [](Cell cell, int parity) {
        int color = 0;
        for (int d = 0; d < 3; ++d)
            if (parity & (1 << d))
                color ^= (cell[d] % 2 != 0);
        return color;
    };
    // The at most eight translation parities include one-site cells whose
    // bipartition alternates between neighboring translation cells.
    for (int parity = 0; parity < (1 << model.dimension); ++parity) {
        std::vector<int> colors(model.atoms.size(), -1);
        bool valid = true;
        for (std::size_t seed = 0; seed < colors.size() && valid; ++seed) {
            if (colors[seed] >= 0)
                continue;
            colors[seed] = 0;
            std::vector<int> queue{int(seed)};
            for (std::size_t head = 0; head < queue.size() && valid; ++head)
                for (const auto &bond : model.bonds) {
                    int other = bond.a == queue[head]   ? bond.b
                                : bond.b == queue[head] ? bond.a
                                                        : -1;
                    if (other < 0)
                        continue;
                    int expected =
                        colors[queue[head]] ^ 1 ^ translation_color(bond.displacement, parity);
                    if (colors[other] >= 0 && colors[other] != expected) {
                        valid = false;
                        break;
                    }
                    if (colors[other] < 0) {
                        colors[other] = expected;
                        queue.push_back(other);
                    }
                }
        }
        if (!valid)
            continue;
        std::vector<std::vector<Site>> neighbors(model.atoms.size());
        for (const auto &bond : model.bonds) {
            neighbors[bond.a].push_back({bond.displacement, bond.b});
            neighbors[bond.b].push_back({Cell{} - bond.displacement, bond.a});
        }
        return [colors = std::move(colors), neighbors = std::move(neighbors), parity, order,
                excitations, translation_color](const Cluster &support) {
            std::size_t counts[2] = {};
            for (const auto &site : support)
                ++counts[colors.at(site.term) ^ translation_color(site.origin, parity)];
            const std::size_t half = order / 2;
            if (!excitations) {
                if (counts[0] > half || counts[1] > half)
                    return false;
            } else if (!((counts[0] <= half + 1 && counts[1] <= half) ||
                         (counts[1] <= half + 1 && counts[0] <= half)))
                return false;
            // Every independent-set vertex needs two perturbation incidences;
            // a one-particle matrix element can save at most two incidences.
            // On a bipartite graph alpha = |V| - maximum_matching. Use all
            // physical bonds, including H0-only bonds, for a conservative bound.
            // Alpha cannot decrease when a vertex is added to an induced graph.
            const int n = support.size();
            std::vector<std::vector<int>> edges(n);
            std::vector<int> left;
            for (int i = 0; i < n; ++i) {
                const auto &site = support[i];
                if (colors[site.term] ^ translation_color(site.origin, parity))
                    continue;
                left.push_back(i);
                for (auto other : neighbors[site.term]) {
                    Instance wanted{other.basis, site.origin + other.cell};
                    auto at = std::find(support.begin(), support.end(), wanted);
                    if (at != support.end())
                        edges[i].push_back(at - support.begin());
                }
            }
            std::vector<int> matched(n, -1);
            int matching = 0;
            for (int v : left) {
                std::vector<bool> seen(n, false);
                auto augment = [&](auto &&self, int a) -> bool {
                    if (seen[a])
                        return false;
                    seen[a] = true;
                    for (int b : edges[a])
                        if (matched[b] < 0 || self(self, matched[b])) {
                            matched[b] = a;
                            return true;
                        }
                    return false;
                };
                matching += augment(augment, v);
            }
            return 2 * std::size_t(n - matching) <= order + (excitations ? 2 : 0);
        };
    }
    return {};
}
// General pair-step incidence bound. Each vertex in an independent set
// needs two visits in a vacuum/diagonal-observable matrix element. A single
// perturbing bond visits at most one such vertex. A one-particle matrix
// element can save at most two endpoint visits, including a stationary
// spectator. Fixed infinite-reference boundary energies are essential:
// deleting a vertex that never leaves its reference state changes no term.
inline ClusterFilter independent_set_filter(const Prepared &p, std::size_t order,
                                            bool excitations) {
    if (p.terms.empty())
        return {};
    for (const auto &q : p.q_bonds)
        if (q.squaredNorm() != 0)
            return {};
    for (const auto &q : p.q_onsite) {
        Matrix off = q;
        off.diagonal().setZero();
        if (off.squaredNorm() != 0)
            return {};
    }
    for (const auto &term : p.terms) {
        if (term.sites.size() != 2)
            return {};
        const int da = p.model->atoms[term.sites[0].basis].twice_spin + 1;
        for (int row = 0; row < term.h.rows(); ++row)
            for (int col = 0; col < term.h.cols(); ++col)
                if (term.h(row, col) != Complex{} &&
                    (std::abs(row % da - col % da) != 1 || std::abs(row / da - col / da) != 1))
                    return {};
    }
    std::vector<std::vector<Site>> neighbors(p.model->atoms.size());
    // Extra diagonal-only or zero-exchange physical bonds can only weaken
    // the independent-set bound, never exclude a contributing support.
    for (const auto &bond : p.model->bonds) {
        neighbors[bond.a].push_back({bond.displacement, bond.b});
        neighbors[bond.b].push_back({Cell{} - bond.displacement, bond.a});
    }
    for (auto &list : neighbors)
        std::sort(list.begin(), list.end());
    const unsigned allowed = (order + (excitations ? 2 : 0)) / 2;
    return [neighbors = std::move(neighbors), allowed](const Cluster &support) {
        const unsigned n = support.size();
        if (n <= allowed)
            return true;
        if (n > 31)
            throw std::logic_error("independent-set support exceeds bitmask capacity");
        std::array<unsigned, 31> adjacency{};
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = i + 1; j < n; ++j) {
                const Site other{support[j].origin - support[i].origin, support[j].term};
                const auto &list = neighbors[support[i].term];
                if (std::binary_search(list.begin(), list.end(), other)) {
                    adjacency[i] |= 1U << j;
                    adjacency[j] |= 1U << i;
                }
            }
        auto has_set = [&](auto &&self, unsigned candidates, unsigned needed) -> bool {
            if (!needed)
                return true;
            if (unsigned(std::popcount(candidates)) < needed)
                return false;
            unsigned vertex = std::countr_zero(candidates), degree = n;
            for (unsigned left = candidates; left; left &= left - 1) {
                const unsigned v = std::countr_zero(left);
                const unsigned d = std::popcount(adjacency[v] & candidates);
                if (d < degree) {
                    vertex = v;
                    degree = d;
                    if (!d)
                        break;
                }
            }
            const unsigned without = candidates & ~(1U << vertex);
            return self(self, without & ~adjacency[vertex], needed - 1) ||
                   self(self, without, needed);
        };
        // Alpha cannot decrease when vertices are added to an induced graph,
        // so rejection is valid during prefix enumeration as well as at the end.
        return !has_set(has_set, (1U << n) - 1, allowed + 1);
    };
}
} // namespace glc
