#include "abstract_sites.hpp"
#include <climits>
#include <numeric>
#include <unordered_set>
#include <utility>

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
void Catalogue::visit(const Node &node, const std::function<void(const Sites &)> &take,
                      bool extending, std::size_t *restored) const {
    auto &g = node.graph;
    int n = g.vertices.size();
    Sites s(n);
    // Partition placements by the image of the first directed edge. A
    // transporter maps its complete set of extensions bijectively to those
    // of another edge. Do not transport lexicographic automorphism tests.
    bool fold = n > 1 && !actions.empty() &&
                std::none_of(node.less.begin(), node.less.end(), [](unsigned x) { return x; });
    std::vector<Site> covered;
    std::vector<const PermutationSymmetry *> restore;
    Sites image;
    int first = node.sequence.front();
    auto descend = [&](auto &&self, int k, unsigned used) -> void {
        if (k == n) {
            take(s);
            for (auto op : restore) {
                image.resize(n);
                for (int i = 0; i < n; ++i) {
                    image[i] = transform_site(*op, s[i]);
                    image[i].cell = image[i].cell - op->basis_shift[s[first].basis];
                }
                take(image);
                if (restored)
                    ++*restored;
            }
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
                if (fold && k == 1) {
                    if (std::find(covered.begin(), covered.end(), v) != covered.end())
                        continue;
                    covered.push_back(v);
                    restore.clear();
                    int root = s[first].basis;
                    for (auto op : actions) {
                        if (op->basis_map[root] != root)
                            continue;
                        Site target = transform_site(*op, v);
                        target.cell = target.cell - op->basis_shift[root];
                        if (std::find(covered.begin(), covered.end(), target) == covered.end()) {
                            covered.push_back(target);
                            // All stars are already represented while augmenting.
                            if (!extending)
                                restore.push_back(op);
                        }
                    }
                }
                s[b] = v;
                self(self, k + 1, used | (1u << b));
            }
        }
    };
    for (int a = 0; a < int(lattice.colors.size()); ++a)
        if (lattice.colors[a] == g.vertices[first]) {
            covered.clear();
            s[first] = {{}, a};
            descend(descend, 1, 1u << first);
        }
}
weight_window Catalogue::weights(const Limits &limits) const {
    const auto cap = batch_capacity(limits);
    if (nodes.empty())
        return {};
    // Filtering or a finite model can end the catalogue before the order bound.
    const auto last = std::lower_bound(nodes.begin(), nodes.end(), nodes.back().sites.size(),
                                       [](const Node &node, std::size_t size) {
                                           return node.sites.size() < size;
                                       });
    const auto retained = std::size_t(last - nodes.begin());
    return {retained, std::min(cap, nodes.size() - retained)};
}
void Catalogue::charge(std::size_t bytes, std::size_t copies) {
    if (bytes && copies > remaining / bytes)
        throw std::length_error("abstract_graphs exceeds max_support_workspace_bytes");
    remaining -= copies * bytes;
}
Catalogue::Catalogue(Lattice l, int limit, const Limits &limits, Progress progress,
                     ClusterFilter filter, const SymmetryInfo *symmetry)
    : lattice(std::move(l)), remaining(limits.max_support_workspace_bytes) {
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("threads must be in [1,256]");
    if (limit < 1 || limit > 23)
        throw std::invalid_argument("abstract_graphs requires 1 to 23 vertices");
    // Spin-plan tolerance alone is insufficient. Verify the full directed
    // coloured lattice including any source labels exactly before folding.
    if (symmetry && limits.induced_optimizations && limits.site_orbits) {
        for (const auto &op : symmetry->operations) {
            bool exact = true;
            for (int a = 0; a < int(lattice.colors.size()) && exact; ++a) {
                const auto b = op.basis_map[a];
                const auto &links = lattice.links[b];
                exact = lattice.colors[a] == lattice.colors[b] &&
                        lattice.links[a].size() == links.size();
                for (auto &e : lattice.links[a]) {
                    auto target = transform_site(op, e.step);
                    target.cell = target.cell - op.basis_shift[a];
                    exact &= std::any_of(links.begin(), links.end(), [&](const auto &other) {
                        return other.step == target && e.color == other.color &&
                               e.reverse == other.reverse;
                    });
                }
            }
            if (exact)
                actions.push_back(&op);
        }
        if (actions.size() < 2)
            actions.clear();
    }
    std::map<int, int> reversals;
    for (auto &a : lattice.links)
        for (auto &e : a)
            if (!e.color || !e.reverse ||
                reversals.try_emplace(e.color, e.reverse).first->second != e.reverse)
                throw std::logic_error("inconsistent directed graph colours");
    auto insert = [&](const Graph &g, const Sites &image, CanonicalGraph c) {
        ++candidates;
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
    for (int a = 0; a < int(lattice.colors.size()); ++a) {
        Graph g{{lattice.colors[a]}, {{0}}, {0}};
        insert(g, Sites{{{}, a}}, canonical_graph(g));
    }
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
        // Collect candidates independently, but intern them in the original
        // parent/star order. Only the serial commit can grow nodes or index.
        struct candidate {
            Graph graph;
            Sites image;
            CanonicalGraph canonical;
        };
        struct parent_job {
            std::size_t id;
            std::vector<candidate> generated;
            std::exception_ptr error;
        };
        struct retry_serial {};
        auto generate = [&](const Node &parent, parent_job *job, std::size_t capacity) {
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
                        if (job && stars.size() > capacity)
                            throw retry_serial{};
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
                        auto canonical = canonical_graph(g);
                        if (job)
                            job->generated.push_back(
                                {std::move(g), std::move(next), std::move(canonical)});
                        else
                            insert(g, next, std::move(canonical));
                    }
            };
            visit(parent, extend, true);
        };
        for (auto id = begin; id < end;) {
            auto serial = [&](std::size_t i) {
                auto parent = nodes[i]; // can reallocate nodes during insertion
                generate(parent, nullptr, 0);
            };
            const auto count = std::min<std::size_t>(end - id, 16 * limits.threads);
            // Allow space for stars, canonical labelling, candidate buffers
            // and the retained nodes even if every candidate is new.
            const auto cost = 4096 + 512 * k + 96 * k * k;
            auto capacity = count ? std::min<std::size_t>(remaining / count, 8 << 20) / cost : 0;
            if (!limits.induced_optimizations || !limits.parallel_enumeration ||
                limits.threads < 2 || count < 2 || capacity < 8) {
                serial(id++);
                continue;
            }
            std::vector<parent_job> batch;
            for (std::size_t j = 0; j < count; ++j)
                batch.push_back({id + j, {}, {}});
            evaluate_jobs(batch, limits,
                          [&](parent_job &j) { generate(nodes[j.id], &j, capacity); });
            bool retry = false;
            for (auto &j : batch)
                if (j.error)
                    try {
                        std::rethrow_exception(j.error);
                    } catch (const retry_serial &) {
                        retry = true;
                    }
            if (retry) {
                batch.clear();
                for (std::size_t j = 0; j < count; ++j)
                    serial(id++);
                continue;
            }
            parallel_parents += count;
            for (auto &j : batch)
                for (auto &c : j.generated)
                    insert(c.graph, c.image, std::move(c.canonical));
            id += count;
        }
        begin = end;
    }
}
// Each connected proper subset can be reached by single connected deletions:
// grow a spanning tree outwards from the subset and peel the new leaves in
// reverse order. Different deletion sequences can differ by a coloured
// automorphism, but describe the same induced subset (including its marks).
void Catalogue::prepare_deletions(const Limits &limits) {
    if (nodes.empty() || nodes.back().sites.size() < 4 || deletion_maps)
        return;
    workers_for_maps = std::max(1, limits.threads);
    // The node budget includes 128 bytes per vertex besides its quadratic
    // graph and key storage. Use at most 32 of those for the deletion map.
    static_assert(sizeof(deletion) <= 32);
    struct task {
        Node *node;
        std::exception_ptr error;
    };
    for (std::size_t begin = 0; begin < nodes.size();) {
        std::vector<task> jobs;
        while (begin < nodes.size() && jobs.size() < 1024)
            jobs.push_back({&nodes[begin++], {}});
        evaluate_jobs(jobs, limits, [&](task &job) {
            auto &node = *job.node;
            auto &g = node.graph;
            int n = g.vertices.size();
            if (n < 2)
                return;
            node.deletions.reserve(n);
            std::vector<int> v;
            for (int drop = 0; drop < n; ++drop) {
                unsigned keep = ((1u << n) - 1) ^ (1u << drop);
                if (!connected(keep, g.adjacency))
                    continue;
                v.clear();
                for (unsigned b = keep; b; b &= b - 1)
                    v.push_back(std::countr_zero(b));
                auto can = canonical_graph(restrict_graph(g, v));
                auto it = std::as_const(index).find(can.key);
                if (it == index.end())
                    throw std::logic_error("abstract_graphs missing connected child");
                deletion d{};
                d.index = it->second;
                d.removed = drop;
                for (int k = 0; k < n - 1; ++k)
                    d.into[k] = v[can.order[k]];
                node.deletions.push_back(d);
            }
        });
        for (auto &j : jobs) {
            if (j.error)
                std::rethrow_exception(j.error);
            deletion_maps += j.node->deletions.size();
        }
    }
}
bool Catalogue::children(const Node &node, const std::function<void(const Child &)> &take) const {
    auto &g = node.graph;
    unsigned last = (1u << g.vertices.size()) - 1;
    // Retain ascending subset order for numerical reproducibility. Index by
    // parent mask, never by child type (multiple placements must survive).
    const auto slots = std::size_t(last) + 1;
    // Leave half the uncommitted budget for the placement buffers.
    // A large sparse graph can have few children and millions of masks.
    auto scratch = std::min<std::size_t>(32u << 20, available() / 2 / workers_for_maps);
    if (!node.deletions.empty() && slots <= scratch / sizeof(deletion)) {
        std::vector<deletion> table(slots);
        auto descend = [&](auto &&self, const Node &parent, unsigned mask,
                           const std::array<unsigned char, 23> &into) -> void {
            for (const auto &d : parent.deletions) {
                unsigned child = mask ^ (1u << into[d.removed]);
                auto &row = table[child];
                if (row.removed)
                    continue;
                row.removed = std::popcount(child); // nonzero also marks a visited subset
                row.index = d.index;
                for (int k = 0; k < row.removed; ++k)
                    row.into[k] = into[d.into[k]];
                self(self, nodes[row.index], child, row.into);
            }
        };
        std::array<unsigned char, 23> identity;
        std::iota(identity.begin(), identity.end(), 0);
        descend(descend, node, last, identity);
        Child child;
        child.into.reserve(g.vertices.size());
        for (unsigned mask = 1; mask < last; ++mask) {
            const auto &row = table[mask];
            if (row.removed) {
                child.index = row.index;
                child.into.assign(row.into.begin(), row.into.begin() + row.removed);
                take(child);
            }
        }
        return true;
    }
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
    return false;
}
} // namespace glc::topology
