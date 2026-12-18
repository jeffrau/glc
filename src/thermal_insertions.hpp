#pragma once
#include "colored_graph.hpp"
#include "glc/expansions.hpp"
#include <climits>

namespace glc::thermal_detail {
// Ordinary interaction terms come first, then the translated probe supports.
// During growth the appended candidate can still be out of order.
inline int marker_count(const Cluster &c, int first) {
    return int(std::count_if(c.begin(), c.end(), [&](auto x) { return x.term >= first; }));
}
inline bool allowed_markers(const Cluster &c, int first, std::size_t order) {
    auto count = marker_count(c, first);
    return count <= 2 && c.size() - count <= order;
}

inline Vec3 bond_center(Vec3 a, const Vec3 &b, Cell delta) {
    a += b;
    for (int k = 0; k < 3; ++k)
        a[k] += delta[k];
    return a / 2;
}

// After canonical translation the one or two markers are the last terms.
// A lone marker carries the mean and the product at coincident placement.
// Distinct placements also contribute the Hermitian reversed pair.
struct Placement {
    int left, right;
    Cell delta;
    bool coincident;
    Placement(const Cluster &c, int first, std::size_t count)
        : left(c[c.size() - count].term - first), right(c.back().term - first),
          delta(c.back().origin - c[c.size() - count].origin), coincident(count == 1) {}
    template <class Add> void pairs(int i, int j, Add add) const {
        add(HoppingKey{i, j, delta}, false);
        if (!coincident)
            add(HoppingKey{j, i, Cell{} - delta}, true);
    }
};

// The coefficient representation determines the colors. The geometry,
// placement order and endpoint labels have the same meaning in both solvers.
template <class Model>
GraphKey support_key(const Model &model, const Cluster &cluster, const std::vector<Site> &sites,
                     std::size_t markers, const std::vector<int> &bare,
                     const std::vector<int> &onsite, const std::vector<int> &forward,
                     const std::vector<int> &reverse) {
    const int n = sites.size() + markers;
    Graph graph{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), {}};
    for (const auto &site : sites)
        graph.vertices.push_back(bare[site.basis]);
    for (std::size_t k = 0; k < cluster.size(); ++k) {
        const auto &instance = cluster[k];
        const auto &term = model.terms[instance.term];
        auto index = [&](Site site) {
            site.cell = site.cell + instance.origin;
            return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
        };
        if (k >= cluster.size() - markers) {
            // Ordered operator insertions can coincide with H or each other.
            // Separate, uniquely colored vertices retain their identity and
            // leg order without overwriting any interaction edge.
            if (instance.term > (INT_MAX - 1) / 2)
                throw std::overflow_error("thermal marker color overflow");
            int v = int(graph.vertices.size());
            graph.vertices.push_back(-1 - 2 * instance.term - int(k + markers - cluster.size()));
            for (int i = 0; i < int(term.sites.size()); ++i) {
                int u = index(term.sites[i]);
                graph.edges[v][u] = graph.edges[u][v] = -1 - i;
            }
            continue;
        }
        int a = index(term.sites[0]);
        if (term.sites.size() == 1)
            graph.vertices[a] = onsite[instance.term];
        else {
            int b = index(term.sites[1]);
            graph.edges[a][b] = forward[instance.term];
            graph.edges[b][a] = reverse[instance.term];
        }
    }

    return canonical_graph(graph).key;
}
} // namespace glc::thermal_detail
