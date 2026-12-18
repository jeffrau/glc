#pragma once
#include "glc/clusters.hpp"
#include <limits>

namespace glc {
// Each bridge in a zero-onsite bilinear model requires two occurrences,
// unless both sides can carry a source insertion. The caller certifies
// those hypotheses and supplies the structural zero predicate.
template <class SourceOnly>
std::size_t thermal_bridge_bound(const Prepared &p, const Cluster &c, std::size_t source_only,
                                 SourceOnly source_only_term, std::size_t field_order) {
    auto sites = cluster_sites(p, c);
    std::vector<std::pair<int, int>> edges;
    std::vector<bool> has_source(sites.size(), false), source_edge;
    for (auto instance : c) {
        const auto &term = p.terms[instance.term];
        std::vector<int> ids;
        for (auto site : term.sites) {
            site.cell = site.cell + instance.origin;
            ids.push_back(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
        }
        if (ids.size() == 1)
            has_source[ids[0]] = true;
        else {
            edges.emplace_back(ids[0], ids[1]);
            source_edge.push_back(source_only_term(instance.term));
        }
    }
    std::size_t required = c.size(), source_power = source_only;
    for (std::size_t cut = 0; cut < edges.size(); ++cut) {
        std::vector<bool> reached(sites.size(), false);
        std::vector<int> queue{edges[cut].first};
        reached[queue[0]] = true;
        for (std::size_t head = 0; head < queue.size(); ++head)
            for (std::size_t i = 0; i < edges.size(); ++i)
                if (i != cut) {
                    auto [a, b] = edges[i];
                    if (a == queue[head] && !reached[b]) {
                        reached[b] = true;
                        queue.push_back(b);
                    }
                    if (b == queue[head] && !reached[a]) {
                        reached[a] = true;
                        queue.push_back(a);
                    }
                }
        if (reached[edges[cut].second])
            continue;
        bool left = false, right = false;
        for (std::size_t i = 0; i < sites.size(); ++i)
            if (has_source[i]) {
                if (reached[i])
                    left = true;
                else
                    right = true;
            }
        if (!left || !right) {
            ++required;
            if (source_edge[cut])
                ++source_power;
        }
    }
    return source_power <= field_order ? required : std::numeric_limits<std::size_t>::max();
}
} // namespace glc
