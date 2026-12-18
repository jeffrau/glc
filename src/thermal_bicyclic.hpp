#pragma once
#include "glc/clusters.hpp"
#include "exact_zero.hpp"
#include <optional>
#include <set>

namespace glc {
// Leading source-free weight on a simple connected bicyclic support with no
// leaves. Either two cubic vertices give a vanishing symmetrized trace, or
// two cycles meet at one quartic vertex and its fourth cumulant closes them.
inline std::optional<Series> thermal_bicyclic_series(const Prepared &p,
                                                   const Cluster &cluster,
                                                   std::size_t order) {
    if (order != cluster.size() || cluster.size() < 5) return {};
    const auto sites = cluster_sites(p, cluster);
    if (sites.size() + 1 != cluster.size()) return {};
    std::vector<std::vector<std::pair<int, int>>> edges(sites.size());
    std::set<std::pair<int, int>> unique;
    auto index = [&](Site site, Cell origin) {
        site.cell = site.cell + origin;
        return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
    };
    for (std::size_t t = 0; t < cluster.size(); ++t) {
        const auto &instance = cluster[t];
        const auto &term = p.terms[instance.term];
        if (term.model_bond < 0 || term.sites.size() != 2 || !exact_zero(term.q)) return {};
        const int a = index(term.sites[0], instance.origin), b = index(term.sites[1], instance.origin);
        if (a == b || !unique.emplace(std::min(a, b), std::max(a, b)).second) return {};
        edges[a].emplace_back(b, t); edges[b].emplace_back(a, t);
    }
    std::vector<bool> connected(sites.size(), false);
    std::vector<int> queue{0}; connected[0] = true;
    for (std::size_t at = 0; at < queue.size(); ++at)
        for (auto [neighbor, term] : edges[queue[at]])
            if (!connected[neighbor]) { connected[neighbor] = true; queue.push_back(neighbor); }
    if (queue.size() != sites.size()) return {};
    int cubic = 0, quartic = -1;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        if (edges[i].size() == 3) ++cubic;
        else if (edges[i].size() == 4 && quartic < 0) quartic = int(i);
        else if (edges[i].size() != 2) return {};
    }
    Series weight(order);
    if (cubic == 2 && quartic < 0) {
        // At each cubic vertex at least two incident edges end on degree-two
        // vertices. Exchanging their times flips only its Tr(Sa Sb Sc) sign.
        return weight;
    }
    if (cubic != 0 || quartic < 0) return {};
    auto casimir = [&](int site) {
        const Real spin = Real(p.model->atoms[sites[site].basis].twice_spin) / 2;
        return spin * (spin + 1);
    };
    auto oriented = [&](int term_index, int from) -> Tensor {
        const auto &instance = cluster[term_index]; const auto &term = p.terms[instance.term];
        const auto &j = p.model->bonds[term.model_bond].exchange;
        return index(term.sites[0], instance.origin) == from ? j : Tensor(j.transpose());
    };
    Real factor = cluster.size() % 2 ? -Real(1) : Real(1);
    for (std::size_t site = 0; site < sites.size(); ++site)
        if (int(site) != quartic) factor *= casimir(int(site)) / 3;
    std::array<Tensor, 2> loops{Tensor::Identity(), Tensor::Identity()};
    std::vector<bool> visited(cluster.size(), false), internal(sites.size(), false);
    for (auto &loop : loops) {
        int current = quartic, previous_edge = -1;
        std::size_t length = 0;
        do {
            if (current != quartic) {
                if (internal[current]) return {};
                internal[current] = true;
            }
            auto next = std::find_if(edges[current].begin(), edges[current].end(),
                                     [&](const auto &edge) {
                                         return edge.second != previous_edge && !visited[edge.second];
                                     });
            if (next == edges[current].end()) return {};
            loop = (loop * oriented(next->second, current)).eval();
            previous_edge = next->second; visited[previous_edge] = true;
            current = next->first; ++length;
        } while (current != quartic && length <= cluster.size());
        if (current != quartic || length < 3) return {};
    }
    if (std::any_of(visited.begin(), visited.end(), [](bool x) { return !x; })) return {};
    const Real c = casimir(quartic), r = c / 3, a = c * (3 * c - 1) / 45;
    const auto &x = loops[0], &y = loops[1];
    weight.c[order] = factor * ((a - r * r) * x.trace() * y.trace() +
                               a * ((x * y).trace() + (x * y.transpose()).trace()));
    return weight;
}
} // namespace glc
