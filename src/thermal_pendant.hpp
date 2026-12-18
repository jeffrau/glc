#pragma once
#include "exact_zero.hpp"
#include "glc/clusters.hpp"
#include <optional>

namespace glc {
// Leading reduced logZ weight for a simple cycle and exactly one pendant bond.
// The pendant edge must occur twice, all cycle edges once. At the attachment
// site use the normalized symmetrized four-spin trace, subtract the product
// of cycle and pendant-pair traces, and retain the repeated-edge factorial.
inline std::optional<Series> thermal_pendant_cycle_series(const Prepared &p,
                                                        const Cluster &cluster,
                                                        std::size_t order) {
    if (cluster.size() < 4 || order != cluster.size() + 1)
        return {};
    const auto sites = cluster_sites(p, cluster);
    if (sites.size() != cluster.size()) return {};
    std::vector<std::vector<std::pair<int, int>>> edges(sites.size());
    auto index = [&](Site site, Cell origin) {
        site.cell = site.cell + origin;
        return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
    };
    for (std::size_t t = 0; t < cluster.size(); ++t) {
        const auto &instance = cluster[t];
        const auto &term = p.terms[instance.term];
        if (term.model_bond < 0 || term.sites.size() != 2 || !exact_zero(term.q))
            return {};
        const int a = index(term.sites[0], instance.origin);
        const int b = index(term.sites[1], instance.origin);
        if (a == b) return {};
        edges[a].emplace_back(b, t);
        edges[b].emplace_back(a, t);
    }
    int leaf = -1, anchor = -1;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        if (edges[i].size() == 1 && leaf < 0) leaf = int(i);
        else if (edges[i].size() == 3 && anchor < 0) anchor = int(i);
        else if (edges[i].size() != 2) return {};
    }
    if (leaf < 0 || anchor < 0 || edges[leaf][0].first != anchor) return {};
    const int pendant = edges[leaf][0].second;
    auto oriented = [&](int term_index, int from) -> Tensor {
        const auto &instance = cluster[term_index];
        const auto &term = p.terms[instance.term];
        const auto &j = p.model->bonds[term.model_bond].exchange;
        return index(term.sites[0], instance.origin) == from ? j : Tensor(j.transpose());
    };
    const Tensor j = oriented(pendant, anchor);
    const Tensor k = (j * j.transpose()).eval();
    auto casimir = [&](int site) {
        const Real spin = Real(p.model->atoms[sites[site].basis].twice_spin) / 2;
        return spin * (spin + 1);
    };
    Tensor product = Tensor::Identity();
    Real factor = casimir(leaf) / 6; // leaf pair trace, and 1/2! repeated edge
    const std::size_t length = cluster.size() - 1;
    if (length % 2) factor = -factor;
    int current = anchor, previous = -1;
    std::size_t traversed = 0;
    std::vector<bool> visited(sites.size(), false);
    do {
        if (visited[current]) return {};
        visited[current] = true;
        auto next = std::find_if(edges[current].begin(), edges[current].end(),
                                [&](const auto &edge) {
                                    return edge.second != pendant && edge.first != previous;
                                });
        if (next == edges[current].end()) return {};
        if (current != anchor) factor *= casimir(current) / 3;
        product = (product * oriented(next->second, current)).eval();
        previous = current;
        current = next->first;
        ++traversed;
    } while (current != anchor && traversed < length);
    if (current != anchor || traversed != length) return {};
    const Real c = casimir(anchor), r = c / 3, a = c * (3 * c - 1) / 45;
    Series weight(order);
    weight.c[order] = factor * ((a - r * r) * k.trace() * product.trace() +
                               2 * a * (product * k).trace());
    return weight;
}
} // namespace glc
