#pragma once
#include "glc/cache.hpp"
#include <algorithm>
#include <map>

namespace glc {
using GraphKey = std::vector<int>;
struct GraphHash {
    std::size_t operator()(const GraphKey &key) const {
        std::size_t h = 0;
        for (int x : key)
            h ^= std::hash<int>{}(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};
struct Graph {
    std::vector<int> vertices;
    std::vector<std::vector<int>> edges;
    std::vector<unsigned> adjacency;
};
struct CanonicalGraph {
    GraphKey key;
    std::vector<int> order;
};
inline CanonicalGraph canonical_graph(const Graph &g) {
    using Partition = std::vector<std::vector<int>>;
    std::map<int, std::vector<int>> initial;
    for (std::size_t i = 0; i < g.vertices.size(); ++i)
        initial[g.vertices[i]].push_back(i);
    Partition start;
    for (auto &[color, cell] : initial)
        start.push_back(cell);
    CanonicalGraph best;
    auto search = [&](auto &&self, Partition partition) -> void {
        bool changed = true;
        while (changed) {
            changed = false;
            Partition next;
            for (const auto &cell : partition) {
                std::map<GraphKey, std::vector<int>> split;
                for (int v : cell) {
                    GraphKey signature;
                    for (const auto &other : partition) {
                        std::vector<int> edges;
                        for (int u : other)
                            edges.push_back(g.edges[v][u]);
                        std::sort(edges.begin(), edges.end());
                        signature.insert(signature.end(), edges.begin(), edges.end());
                    }
                    split[signature].push_back(v);
                }
                changed |= split.size() != 1;
                for (auto &[signature, part] : split)
                    next.push_back(std::move(part));
            }
            partition = std::move(next);
        }
        auto at =
            std::find_if(partition.begin(), partition.end(), [](auto &c) { return c.size() > 1; });
        if (at == partition.end()) {
            std::vector<int> order;
            GraphKey key{int(g.vertices.size())};
            for (auto &c : partition) {
                order.push_back(c[0]);
                key.push_back(g.vertices[c[0]]);
            }
            for (std::size_t i = 0; i < order.size(); ++i)
                for (std::size_t j = i + 1; j < order.size(); ++j)
                    key.push_back(g.edges[order[i]][order[j]]);
            if (best.key.empty() || key < best.key)
                best = {std::move(key), std::move(order)};
            return;
        }
        int cell_index = at - partition.begin();
        std::vector<int> tried;
        for (int v : *at) {
            bool twin = false;
            for (int u : tried) {
                bool same = g.edges[v][u] == g.edges[u][v];
                for (std::size_t w = 0; w < g.vertices.size(); ++w)
                    if (int(w) != v && int(w) != u &&
                        (g.edges[v][w] != g.edges[u][w] || g.edges[w][v] != g.edges[w][u]))
                        same = false;
                twin |= same;
            }
            if (twin)
                continue;
            tried.push_back(v);
            Partition child = partition;
            auto &cell = child[cell_index];
            cell.erase(std::find(cell.begin(), cell.end(), v));
            child.insert(child.begin() + cell_index, {v});
            self(self, std::move(child));
        }
    };
    search(search, std::move(start));
    return best;
}
} // namespace glc
