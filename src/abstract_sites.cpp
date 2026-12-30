#include "abstract_sites.hpp"
#include <climits>
#include <numeric>
#include <unordered_set>

namespace glc::topology {
void Lattice::link(int a, int b, Cell d, int forward, int reverse) {
    if (!forward && !reverse)
        return;
    for (int n : d)
        if (n > INT_MAX / 64 || n < -INT_MAX / 64)
            throw std::invalid_argument("abstract_graphs: displacement outside safe range");
    auto add = [&](int i, Site t, int f, int r) {
        for (auto &e : links.at(i))
            if (e.step == t)
                throw std::invalid_argument("abstract_graphs needs distinct physical links");
        links[i].push_back({t, f, r});
    };
    add(a, {d, b}, forward, reverse);
    add(b, {Cell{} - d, a}, reverse, forward);
}
void Lattice::mark(const Sites &s) {
    if (s.size() == 1)
        return;
    if (s.size() != 2)
        throw std::invalid_argument("abstract_graphs needs one- or two-site insertions");
    auto [a, b] = std::pair{s[0].basis, s[1].basis};
    Cell d = s[1].cell - s[0].cell;
    int color = 1;
    for (auto &list : links)
        for (auto &e : list)
            color = std::max(color, e.color + 1);
    for (auto &e : links.at(a))
        if (e.step == Site{d, b}) {
            for (auto &r : links.at(b))
                if (r.step == Site{Cell{} - d, a}) {
                    e.color = r.reverse = color;
                    e.reverse = r.color = color + 1;
                    return;
                }
            throw std::logic_error("missing reverse marked edge");
        }
    link(a, b, d, color, color + 1);
}
Cluster internal(const Prepared &p, const Sites &sites) {
    Cluster c;
    for (int j = 0; j < int(p.terms.size()); ++j) {
        auto &v = p.terms[j].sites;
        for (auto a : sites)
            if (a.basis == v.front().basis) {
                Cell shift = a.cell - v.front().cell;
                if (std::all_of(v.begin() + 1, v.end(), [&](Site b) {
                        b.cell = b.cell + shift;
                        return std::find(sites.begin(), sites.end(), b) != sites.end();
                    }))
                    c.push_back({j, shift});
            }
    }
    return c;
}
std::vector<int> sorted_indices(const Sites &sites) {
    std::vector<int> order(sites.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return sites[i] < sites[j]; });
    return order;
}
namespace {
Graph restrict_graph(const Graph &g, const std::vector<int> &order) {
    int n = order.size();
    Graph h{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), std::vector<unsigned>(n)};
    for (int i = 0; i < n; ++i) {
        h.vertices.push_back(g.vertices[order[i]]);
        for (int j = 0; j < n; ++j)
            if ((h.edges[i][j] = g.edges[order[i]][order[j]]))
                h.adjacency[i] |= 1u << j;
    }
    return h;
}
// Fix a connected vertex sequence. At each step require its image to be
// the smallest physical site in its orbit under the pointwise stabilizer
// of the earlier vertices. This avoids division and factorial twin groups.
void prepare(Node &node) {
    Graph h = node.graph;
    int n = h.vertices.size();
    node.less.resize(n);
    unsigned assigned = 0;
    for (int k = 0; k < n; ++k) {
        int a = -1, score = -1;
        for (int i = 0; i < n; ++i)
            if (!(assigned >> i & 1)) {
                int x =
                    std::popcount(h.adjacency[i] & assigned) * 32 + std::popcount(h.adjacency[i]);
                if (x > score) {
                    a = i;
                    score = x;
                }
            }
        node.sequence.push_back(a);
        assigned |= 1u << a;
        int label = h.vertices[a];
        h.vertices[a] = -1 - k;
        GraphKey wanted;
        for (int i = 0; i < n; ++i)
            if (h.vertices[i] == label &&
                std::popcount(h.adjacency[i]) == std::popcount(h.adjacency[a]) &&
                (h.adjacency[i] & (assigned ^ (1u << a))) ==
                    (h.adjacency[a] & (assigned ^ (1u << a)))) {
                if (wanted.empty())
                    wanted = canonical_graph(h).key;
                std::swap(h.vertices[a], h.vertices[i]);
                if (canonical_graph(h).key == wanted)
                    node.less[i] |= 1u << a;
                std::swap(h.vertices[a], h.vertices[i]);
            }
    }
}
} // namespace
void Catalogue::visit(const Node &node, const std::function<void(const Sites &)> &take) const {
    auto &g = node.graph;
    int n = g.vertices.size();
    Sites s(n);
    auto descend = [&](auto &&self, int k, unsigned used) -> void {
        if (k == n) {
            take(s);
            return;
        }
        int b = node.sequence[k];
        int a = std::countr_zero(g.adjacency[b] & used);
        for (auto &e : lattice.links[s[a].basis]) {
            if (e.color != g.edges[a][b] || lattice.colors[e.step.basis] != g.vertices[b])
                continue;
            Site v{s[a].cell + e.step.cell, e.step.basis};
            bool valid = true;
            for (unsigned rest = used; rest && valid; rest &= rest - 1) {
                int i = std::countr_zero(rest);
                if (v == s[i] || ((node.less[b] >> i & 1) && v < s[i])) {
                    valid = false;
                    break;
                }
                if (i == a)
                    continue;
                int contact = 0;
                Site step{s[i].cell - v.cell, s[i].basis};
                for (auto &r : lattice.links[v.basis])
                    if (r.step == step) {
                        contact = r.color;
                        break;
                    }
                valid = contact == g.edges[b][i];
            }
            if (valid) {
                s[b] = v;
                self(self, k + 1, used | (1u << b));
            }
        }
    };
    int first = node.sequence.front();
    for (int a = 0; a < int(lattice.colors.size()); ++a)
        if (lattice.colors[a] == g.vertices[first]) {
            s[first] = {{}, a};
            descend(descend, 1, 1u << first);
        }
}
void Catalogue::charge(std::size_t bytes) {
    if (bytes > remaining)
        throw std::length_error("abstract_graphs exceeds max_support_workspace_bytes");
    remaining -= bytes;
}
Catalogue::Catalogue(Lattice l, int limit, const Limits &limits, Progress progress,
                     ClusterFilter filter)
    : lattice(std::move(l)), remaining(limits.max_support_workspace_bytes) {
    if (limit < 1 || limit > 23)
        throw std::invalid_argument("abstract_graphs requires 1 to 23 vertices");
    std::map<int, int> reversals;
    for (auto &a : lattice.links)
        for (auto &e : a)
            if (!e.color || !e.reverse ||
                reversals.try_emplace(e.color, e.reverse).first->second != e.reverse)
                throw std::logic_error("inconsistent directed graph colours");
    auto insert = [&](const Graph &g, const Sites &image) {
        ++candidates;
        auto c = canonical_graph(g);
        if (index.contains(c.key))
            return;
        if (filter) {
            Cluster support;
            for (auto a : image)
                support.push_back({a.basis, a.cell});
            std::sort(support.begin(), support.end());
            if (!filter(support))
                return;
        }
        if (nodes.size() >= limits.cluster_limit())
            throw std::length_error("abstract_graphs exceeds max_clusters");
        auto v = g.vertices.size();
        charge(512 + v * (128 + 16 * v));
        index.emplace(std::move(c.key), nodes.size());
        Node &node = nodes.emplace_back();
        node.graph = restrict_graph(g, c.order);
        for (auto i : c.order)
            node.sites.push_back(image[i]);
        prepare(node);
    };
    for (int a = 0; a < int(lattice.colors.size()); ++a)
        insert(Graph{{lattice.colors[a]}, {{0}}, {0}}, Sites{{{}, a}});
    // Augment one abstract parent at a time. Its placements constrain which
    // incident stars are realizable. Each star is tried only once on that
    // parent, including all closing edges, before embedding the next level.
    // A connected graph has a connected vertex deletion, so no shape is lost.
    std::size_t begin = 0;
    for (int k = 1; k <= limit && begin < nodes.size(); ++k) {
        auto end = nodes.size();
        if (progress)
            progress(k, end - begin);
        if (k == limit)
            break;
        for (auto id = begin; id < end; ++id) {
            const Node parent = nodes[id]; // insertion can reallocate nodes
            std::unordered_set<GraphKey, GraphHash> stars;
            GraphKey star(k + 1);
            auto extend = [&](const Sites &sites) {
                for (int a = 0; a < k; ++a)
                    for (auto &link : lattice.links[sites[a].basis]) {
                        Site b{sites[a].cell + link.step.cell, link.step.basis};
                        if (std::find(sites.begin(), sites.end(), b) != sites.end())
                            continue;
                        std::fill(star.begin(), star.end(), 0);
                        star[k] = lattice.colors[b.basis];
                        bool first = true;
                        for (auto &r : lattice.links[b.basis]) {
                            auto at = std::find(sites.begin(), sites.end(),
                                                Site{b.cell + r.step.cell, r.step.basis});
                            if (at != sites.end()) {
                                if (at - sites.begin() < a) {
                                    first = false;
                                    break;
                                }
                                star[at - sites.begin()] = r.reverse;
                            }
                        }
                        if (!first || !stars.insert(star).second)
                            continue;
                        if (stars.size() > remaining / (128 + 8 * k))
                            throw std::length_error(
                                "abstract_graphs stars exceed max_support_workspace_bytes");
                        auto g = parent.graph;
                        g.vertices.push_back(star[k]);
                        g.adjacency.push_back(0);
                        g.edges.emplace_back(k + 1, 0);
                        for (int j = 0; j < k; ++j) {
                            g.edges[j].push_back(star[j]);
                            if (star[j]) {
                                g.edges[k][j] = reversals.at(star[j]);
                                g.adjacency[j] |= 1u << k;
                                g.adjacency[k] |= 1u << j;
                            }
                        }
                        auto next = sites;
                        next.push_back(b);
                        insert(g, next);
                    }
            };
            visit(parent, extend);
        }
        begin = end;
    }
}
void Catalogue::children(const Node &node, const std::function<void(const Child &)> &take) const {
    auto &g = node.graph;
    unsigned last = (1u << g.vertices.size()) - 1;
    std::vector<int> v;
    for (unsigned mask = 1; mask < last; ++mask) {
        if (!connected(mask, g.adjacency))
            continue;
        v.clear();
        for (auto b = mask; b; b &= b - 1)
            v.push_back(std::countr_zero(b));
        auto can = canonical_graph(restrict_graph(g, v));
        auto it = index.find(can.key);
        if (it == index.end())
            throw std::logic_error("abstract_graphs missing connected child");
        for (int &i : can.order)
            i = v[i];
        take({it->second, std::move(can.order)});
    }
}
} // namespace glc::topology
