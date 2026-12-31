#include "abstract_sites.hpp"
#include "abstract_words.hpp"
#include <iostream>
#include <set>
using namespace glc;
using namespace glc::abstract_ht;
void require(bool ok) {
    if (!ok)
        throw std::logic_error("abstract graph regression");
}
void embeddings() {
    Neighbours square(1), triangle(1);
    for (int sign : {-1, 1}) {
        for (Cell d : {Cell{sign, 0, 0}, Cell{0, sign, 0}})
            square[0].push_back({{d, 0}, 0});
    }
    triangle = square;
    for (int sign : {-1, 1})
        triangle[0].push_back({{{sign, -sign, 0}, 0}, 0});
    auto verify = [](Shape s, Count aut, const Neighbours &table, Count total) {
        require(abstract_ht::Graph(s).automorphisms() == aut);
        require(placements(s, table, [](auto &) {}) == total * aut);
    };
    Shape path;
    path.add(0, 1, 0);
    path.add(1, 2, 0);
    verify(path, 2, triangle, 15); // includes paths closing a triangle
    verify(path, 2, square, 6);
    Shape loop = path;
    loop.add(0, 2, 0);
    verify(loop, 6, triangle, 2);
    verify(loop, 6, square, 0);
    Shape star = path;
    star.add(1, 3, 0);
    verify(star, 6, square, 4);
    path.add(2, 3, 0);
    verify(path, 2, square, 18);
    path.add(0, 3, 0);
    verify(path, 8, square, 1);
    // Deliberately collapse the refinement filter, including the colours.
    Shape painted;
    painted.add(0, 1, 0);
    painted.add(1, 2, 1);
    painted.add(2, 3, 0);
    painted.add(0, 3, 1);
    abstract_ht::Graph plain(path);
    auto collision = plain.label;
    Map map{};
    require(!plain.maps(painted, collision, map));
    require(abstract_ht::Graph(painted).automorphisms() == 4);
}
// Distinct vertex colours, directed edges, twins, a loop and a marked link.
// Different transporters are allowed only if every directed colour survives.
void deletion_maps() {
    topology::Lattice lattice({1, 1, 2});
    lattice.link(0, 1, {}, 1, 1);
    lattice.link(0, 1, {1, 0, 0}, 1, 1);
    lattice.link(0, 2, {}, 2, 3);
    lattice.link(1, 2, {}, 2, 3);
    lattice.link(2, 2, {0, 1, 0}, 4, 4);
    lattice.mark({{{}, 1}, {{}, 2}});
    Limits limits;
#ifdef GLC_HAVE_OPENMP
    limits.threads = 3;
#endif
    topology::Catalogue cat(lattice, 6, limits, {});
    using rows = std::vector<std::pair<unsigned, std::size_t>>;
    auto scan = [&](const topology::Node &node, bool cached) {
        rows result;
        bool used = cat.children(node, [&](const topology::Child &child) {
            const auto &g = cat.nodes.at(child.index).graph;
            require(g.vertices.size() == child.into.size());
            unsigned mask = 0;
            for (int i = 0; i < int(child.into.size()); ++i) {
                const int a = child.into[i];
                require(g.vertices[i] == node.graph.vertices.at(a));
                require(!(mask & (1u << a)));
                mask |= 1u << a;
                for (int j = 0; j < int(child.into.size()); ++j)
                    require(g.edges[i][j] == node.graph.edges[a][child.into[j]]);
            }
            require(result.empty() || result.back().first < mask);
            result.emplace_back(mask, child.index);
        });
        require(used == (cached && node.sites.size() > 1));
        return result;
    };
    std::vector<rows> reference;
    std::size_t total = 0;
    for (auto &node : cat.nodes) {
        reference.push_back(scan(node, false));
        total += reference.back().size();
    }
    cat.prepare_deletions(limits);
    require(cat.deletion_maps && cat.deletion_maps < total);
    for (bool budget : {true, false}) {
        if (!budget)
            cat.charge(cat.available());
        for (std::size_t i = 0; i < cat.nodes.size(); ++i)
            require(scan(cat.nodes[i], budget) == reference[i]);
    }
}

void weight_lifetime() {
    // Five disconnected coloured dimers stop at size two, even when the
    // requested bound is larger. Every single vertex is a possible child.
    topology::Lattice lattice({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    for (int i = 0; i < 10; i += 2)
        lattice.link(i, i + 1, {}, 1, 1);
    Limits limits;
    topology::Catalogue cat(lattice, 6, limits, {});
    require(cat.nodes.size() == 15);
    for (unsigned cap : {0, 1, 2, 3, 5, 10, 65536}) {
        limits.worker_batch_size = cap;
        const auto plan = cat.weights(limits);
        require(plan.retained == 10);
        require(plan.final_batch == std::min(5u, cap ? cap : 2u));
        struct task {
            std::exception_ptr error;
        };
        std::size_t live = 0, peak = 0;
        topology::execute<task>(
            cat, limits,
            [&](std::size_t) {
                peak = std::max(peak, ++live);
                return task{};
            },
            [](task &) {},
            [&](task &, std::size_t i) {
                if (cat.nodes[i].sites.size() == 2)
                    --live;
            });
        require(live == plan.retained && peak == plan.retained + plan.final_batch);
    }
    limits.worker_batch_size = 65537;
    try {
        cat.weights(limits);
        require(false);
    } catch (const std::invalid_argument &) {
    }
    limits.worker_batch_size = 1;
    topology::Catalogue single(lattice, 1, limits, {});
    require(single.weights(limits).retained == 0 && single.weights(limits).final_batch == 1);
    topology::Catalogue empty(lattice, 3, limits, {}, [](const Cluster &) { return false; });
    require(empty.weights(limits).retained == 0 && empty.weights(limits).final_batch == 0);
    const auto left = cat.available();
    try {
        cat.charge(2, std::numeric_limits<std::size_t>::max() / 2 + 1);
        require(false);
    } catch (const std::length_error &) {
    }
    require(cat.available() == left);
    cat.charge(left);
    try {
        cat.charge(1);
        require(false);
    } catch (const std::length_error &) {
    }
}

int main() {
    weight_lifetime();
    deletion_maps();
    embeddings();
    for (int kind : {0, 1, 2})
        for (int spin : {1, 2, 3, 4}) {
            Request p;
            p.order = spin > 2 ? 4 : 5;
            p.equal = p.kubo = true;
            p.coincident = spin >= 2;
            p.field = spin > 2 && kind != 2 ? 2 : 0;
            p.exchange = {{2, 2, 2}, {-2, -2, -2}};
            if (kind == 1)
                p.exchange = {{2, 2, 0}, {-2, -2, 0}};
            if (kind == 2)
                p.exchange = {{2, -2, 4}, {-2, 4, 0}};
            Catalogue g;
            g.grow(4, 2, false, {3, 2}, 100000, 1ul << 30, {});
            auto &graphs = g.graphs;
            std::vector<Weight> weights(graphs.size());
            std::set<std::pair<int,int>> sampled;
            for (int id = 0; id < int(graphs.size()); ++id) {
                auto &s = graphs[id].g;
                auto &w = weights[id];
                if (s.v > 4 || !w.plan(s, p))
                    continue;
                // Force both kernels below the normal crossover. Sample one
                // representative per vertex/edge count for the larger bases.
                if (spin > 2 && !sampled.emplace(s.v, s.e).second)
                    continue;
                sector_trace(s, p, w, spin);
                if (id == 0)
                    continue;
                // Check the full finite graph by summing linked words over its subsets.
                Weight agg;
                agg.plan(s, p);
                for (unsigned m = 0; m < (1u << s.e); m++) {
                    Shape u;
                    int rem = 0;
                    for (int b = 0; b < s.e; ++b)
                        if (m >> b & 1) {
                            auto e = s.edges[b];
                            rem |= (1 << e.a) | (1 << e.b);
                            u.add(e.a, e.b, e.color);
                        }
                    u.v = s.v;
                    if (m && u.reach(std::countr_zero((unsigned)rem)) != unsigned(rem))
                        continue;
                    if (!m)
                        rem = 1;
                    Map back;
                    auto h = u.component(rem, -1, back);
                    Weight x;
                    if (!x.plan(h, p))
                        continue;
                    word_trace(h, p, x, spin);
                    for (int n = 0; n <= p.order; n++)
                        agg.uniform[0][n] += x.uniform[0][n];
                    if (p.field)
                        for (int n = 0; n <= p.order - 2; n++)
                            agg.uniform[2][n] += x.uniform[2][n] * (m ? 1 : s.v);
                    for (auto &pair : agg.pairs)
                        for (auto &q : x.pairs)
                            if ((!m && pair.i == pair.j) ||
                                (m && std::max(back[q.i], back[q.j]) == pair.i &&
                                 std::min(back[q.i], back[q.j]) == pair.j)) {
                                for (int n = 0;
                                     n < int(std::min(pair.equal.size(), q.equal.size())); n++)
                                    pair.equal[n] += q.equal[n];
                                for (int n = 0; n < int(std::min(pair.kubo.size(), q.kubo.size()));
                                     n++)
                                    pair.kubo[n] += q.kubo[n];
                            }
                }
                if (w.uniform != agg.uniform) {
                    std::cerr << "fail thermo " << spin << " " << id << "\n";
                    for (int k = 0; k <= p.order; k++)
                        std::cerr << w.uniform[0][k] << " " << agg.uniform[0][k] << "\n";
                    return 1;
                }
                for (int k = 0; k < int(w.pairs.size()); ++k)
                    for (int l = 0; l < 2; ++l) {
                        auto &a = l ? w.pairs[k].kubo : w.pairs[k].equal;
                        auto &b = l ? agg.pairs[k].kubo : agg.pairs[k].equal;
                        if (a != b) {
                            std::cerr << "fail " << spin << " " << id << " " << k << " " << l
                                      << "\n";
                            for (int j = 0; j < int(a.size()); j++)
                                std::cerr << a[j] << " " << b[j] << "\n";
                            return 1;
                        }
                    }
            }
        }
}
