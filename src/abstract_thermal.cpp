#include "abstract_walks.hpp"
#include "abstract_words.hpp"
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif
namespace glc::abstract_ht {
namespace {
struct Grid {
    Neighbours neighbours;
    std::vector<int> degree;
    bool bipartite = false;
    Grid(const Model &m, const Request &req) : neighbours(m.atoms.size()) {
        if (m.atoms.empty() || req.exchange.size() != m.bonds.size())
            throw std::invalid_argument("abstract_graphs requires spin sites and exchanges");
        int spin = m.atoms[0].twice_spin;
        for (auto &a : m.atoms)
            if (spin != a.twice_spin || spin < 1 || spin > 100)
                throw std::invalid_argument("abstract_graphs requires equal spins between 1/2 and 50");
        std::map<Exchange, int> palette;
        for (std::size_t i = 0; i < m.bonds.size(); ++i) {
            auto &b = m.bonds[i];
            auto j = req.exchange[i];
            if (j == Exchange{})
                continue;
            for (int k : b.displacement)
                if (k < -INT_MAX / 64 || k > INT_MAX / 64)
                    throw std::invalid_argument("abstract graph displacement outside safe range");
            int c = palette.try_emplace(j, int(palette.size())).first->second;
            if (c >= 32)
                throw std::invalid_argument("too many abstract exchange colours");
            auto add = [&](int a, Site t) {
                for (auto &s : neighbours[a])
                    if (s.site == t)
                        throw std::invalid_argument(
                            "abstract_graphs requires one exchange per physical edge");
                neighbours[a].push_back({t, c});
            };
            add(b.a, {b.displacement, b.b});
            add(b.b, {Cell{} - b.displacement, b.a});
        }
        degree.resize(palette.size());
        couplings.resize(palette.size());
        for (auto [j, c] : palette)
            couplings[c] = j;
        for (auto &row : neighbours) {
            std::vector<int> d(degree.size());
            for (auto &b : row)
                ++d[b.color];
            for (std::size_t i = 0; i < d.size(); ++i)
                degree[i] = std::max(d[i], degree[i]);
        }
        // A successful character is a proof. Failure merely keeps odd cycles.
        for (int mask = 0; mask < 8 && !bipartite; ++mask) {
            std::vector<int> c(neighbours.size(), -1);
            bool ok = true;
            for (int i = 0; i < int(c.size()); ++i)
                if (c[i] < 0) {
                    c[i] = 0;
                    std::vector<int> queue{i};
                    for (std::size_t k = 0; k < queue.size(); ++k) {
                        int a = queue[k];
                        for (auto &edge : neighbours[a]) {
                            int sign = c[a] ^ 1, b = edge.site.basis;
                            for (int j = 0; j < 3; ++j)
                                if (mask >> j & 1)
                                    sign ^= edge.site.cell[j] & 1;
                            if (c[b] < 0) {
                                c[b] = sign;
                                queue.push_back(b);
                            }
                            if (c[b] != sign)
                                ok = false;
                        }
                    }
                }
            bipartite = ok;
        }
    }
    std::vector<Exchange> couplings;
};

struct ScalarCounts {
    const Catalogue &catalog;
    const Neighbours &table;
    std::vector<Count> memo;
    bool bipartite;
    Walks walks;
    // For a single colour on a Bravais lattice, place a leaf freely and
    // exclude coincidences. A missing closing graph cannot be assumed zero
    // unless its actual geometry fails the placement test.
    Count count(int id) {
        Count &r = memo[id];
        if (r >= 0)
            return r;
        auto &g = catalog.graphs[id].g;
        if (g.e <= 1)
            return r = g.e ? Count(table[0].size()) : 1;
        auto get = [&](Shape &h) {
            Map m;
            int parent = catalog.locate(h, Label(h), m);
            if (parent >= 0)
                return count(parent);
            for (int i = 0; i < h.v; ++i) {
                if (std::size_t(std::popcount(h.adj[i])) > table[0].size())
                    return Count(0);
                if (bipartite && (h.adj[i] & ((h.side >> i & 1) ? h.side : ~h.side)))
                    return Count(0);
            }
            return placements(h, table, [](auto &) {});
        };
        for (int i = 0; i < g.v; ++i)
            if (std::has_single_bit(g.adj[i])) {
                Map back;
                auto h = g.component(((1u << g.v) - 1) ^ (1u << i), -1, back);
                int a =
                    int(std::find(back.begin(), back.begin() + h.v, std::countr_zero(g.adj[i])) -
                        back.begin());
                Count base = get(h);
                Wide total = Wide(base) * table[0].size();
                for (int j = 0; j < h.v; ++j)
                    if (j != a) {
                        if (h.type[a][j])
                            total -= base;
                        else {
                            auto closed = h;
                            closed.add(a, j, 0);
                            total -= get(closed);
                        }
                    }
                if (total < 0 || total > INT64_MAX)
                    throw std::overflow_error("abstract leaf count overflow");
                return r = Count(total);
            }
        return r = walks.count(g, table);
    }
};

template <class F> void parallel(int workers, const std::vector<int> &ids, F work) {
    std::vector<std::exception_ptr> errors(ids.size());
    std::atomic<bool> stop = false;
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) if (workers > 1)
#endif
    for (int j = 0; j < int(ids.size()); ++j) {
        if (stop.load())
            continue;
        try {
            work(ids[j]);
        } catch (...) {
            errors[j] = std::current_exception();
            stop = true;
        }
    }
    for (auto &x : errors)
        if (x)
            std::rethrow_exception(x);
}

using Pool = std::vector<std::unique_ptr<Weight>>;
void reduce(int id, const Catalogue &cat, Pool &pool, const Request &req) {
    const Shape &g = cat.graphs[id].g;
    Weight &w = *pool[id];
    if (!g.e)
        return;
    int pair[capacity][capacity]{};
    for (int t = 0; t < int(w.pairs.size()); ++t) {
        auto &p = w.pairs[t];
        pair[p.i][p.j] = pair[p.j][p.i] = t + 1;
    }
    auto take = [&](const Weight &child, const Map &image) {
        ++w.children;
        auto minus = [](Row &x, const Row &y, int n) {
            for (int k = n; k < int(std::min(x.size(), y.size())); ++k)
                x[k] -= y[k];
        };
        for (int k = 0; k <= req.field; k += 2)
            minus(w.uniform[k], child.uniform[k], g.e);
        for (auto &p : child.pairs) {
            int slot = pair[image[p.i]][image[p.j]];
            if (!slot)
                continue;
            auto &target = w.pairs[slot - 1];
            minus(target.equal, p.equal, target.minimum);
            minus(target.kubo, p.kubo, target.minimum);
            minus(target.qfi, p.qfi, target.minimum);
            for (auto &[k, x] : target.moments)
                if (auto it = p.moments.find(k); it != p.moments.end())
                    minus(x, it->second, std::max(0, target.minimum - k));
        }
    };
    // Every connected bond subset occurs once. Transport the pair via
    // the actual isomorphism; different embeddings need not have the same
    // endpoints. Powers below the support size vanish identically.
    if (req.field)
        for (int i = 0; i < g.v; ++i) {
            Map one{i};
            take(*pool[0], one);
        }
    const unsigned all = (1u << g.e) - 1;
    Map back{}, forward{}, image{};
    for (unsigned mask = 1; mask < all; ++mask) {
        Shape s;
        unsigned active = 0;
        for (unsigned q = mask; q; q &= q - 1) {
            auto [a, b, c] = g.edges[std::countr_zero(q)];
            s.add(a, b, c);
            active |= (1u << a) | (1u << b);
        }
        if (s.reach(std::countr_zero(active)) != active)
            continue;
        Shape h = s.component(active, -1, back);
        int child = cat.locate(h, Label(h), forward);
        if (child < 0) {
            Weight check;
            if (check.plan(h, req))
                throw std::logic_error("missing abstract subgraph");
            continue;
        }
        if (!pool[child])
            continue;
        for (int k = 0; k < h.v; ++k)
            image[forward[k]] = back[k];
        take(*pool[child], image);
    }
    for (int k = 0; k <= req.field; k += 2) {
        auto &x = w.uniform[k];
        int low = k ? g.e : w.minimum;
        std::fill_n(x.begin(), std::min<int>(low, x.size()), Integer{});
    }
    for (auto &p : w.pairs) {
        for (auto &[k, x] : p.moments)
            std::fill_n(x.begin(), std::max(0, p.minimum - k), Integer{});
        for (auto a : {&p.equal, &p.kubo, &p.qfi})
            std::fill_n(a->begin(), std::min<int>(p.minimum, a->size()), Integer{});
    }
}

constexpr int fisher_table = -2;
using Tables = std::map<int, Rows>; // -1 for Kubo, 0 for equal time
void project(const Shape &s, Weight &w, const Grid &grid, Tables &tables, const Request &req,
             std::size_t space) {
    // Accumulate marked, ordered pairs. Do not divide an individual pair
    // histogram by |Aut|, since automorphisms may move its endpoints.
    std::map<HoppingKey, std::vector<Count>> hist;
    auto record = [&](HoppingKey key, int t) {
        auto &v = hist[key];
        if (v.empty()) {
            if (hist.size() >= space / (256 + 256 * w.pairs.size()))
                throw std::length_error(
                    "abstract pair placements exceed max_support_workspace_bytes");
            v.resize(w.pairs.size());
        }
        if (v[t] == INT64_MAX)
            throw std::overflow_error("abstract displacement count overflow");
        ++v[t];
    };
    w.placements = placements(s, grid.neighbours, [&](auto &pos) {
        for (int t = 0; t < int(w.pairs.size()); ++t) {
            auto &q = w.pairs[t];
            auto a = pos[q.i], b = pos[q.j];
            record({a.basis, b.basis, b.cell - a.cell}, t);
            if (q.i != q.j)
                record({b.basis, a.basis, a.cell - b.cell}, t);
        }
    });
    for (auto &[key, v] : hist) {
        auto merge = [&](int k, int order) {
            Row sum(order + 1);
            for (int t = 0; t < int(v.size()); ++t)
                if (v[t]) {
                    auto &q = w.pairs[t];
                    if (k > 0 && !q.moments.contains(k))
                        continue;
                    auto &x = k == fisher_table ? q.qfi
                              : k < 0           ? q.kubo
                              : k               ? q.moments.at(k)
                                                : q.equal;
                    for (int n = std::max(0, q.minimum - std::max(k, 0)); n < int(x.size()); ++n)
                        sum[n] += v[t] * x[n];
                }
            if (s.e > order + std::max(k, 0))
                return;
            auto &z = tables[k].try_emplace(key, order + 1).first->second;
            // Include both worker-local maps and the final reduction.
            std::size_t count = 0;
            for (auto &[power, table] : tables)
                count += table.size();
            if (count > space / (512 + 192 * (req.order + 1)))
                throw std::length_error("abstract response exceeds max_support_workspace_bytes");
            for (int n = std::max(0, s.e - std::max(0, k)); n <= order; ++n) {
                if (sum[n] % w.aut != 0)
                    throw std::logic_error("nonintegral marked embedding");
                z[n] += sum[n] / w.aut;
            }
        };
        if (req.qfi)
            merge(fisher_table, req.order);
        if (req.equal)
            merge(0, req.order);
        if (req.kubo)
            merge(-1, req.order - 2);
        for (int k : req.powers)
            merge(k, req.order);
    }
}
struct Cache {
    std::map<std::vector<int>, Weight> data;
    std::size_t bytes = 0;
};
thread_local Cache cache;
std::vector<int> key(const Shape &s, const Request &p, int spin) {
    std::vector<int> k{
        spin, p.order, p.field, p.kubo, p.equal, p.qfi, p.coincident, s.v, int(p.powers.size())};
    k.insert(k.end(), p.powers.begin(), p.powers.end());
    for (int i = 0; i < s.e; ++i) {
        auto [a, b, t] = s.edges[i];
        auto [x, y, z] = p.exchange[t];
        k.insert(k.end(), {a, b, x, y, z});
    }
    return k;
}
std::size_t footprint(const Weight &w) {
    std::size_t bytes = 1536;
    for (auto &x : w.uniform)
        bytes += 64 + x.size() * 96;
    for (auto &p : w.pairs) {
        for (auto &[k, x] : p.moments)
            bytes += 128 + x.size() * 96;
        bytes += 144 + (p.equal.size() + p.kubo.size() + p.qfi.size()) * 96;
    }
    return bytes;
}
} // namespace

Summary solve(const Model &m, const Request &request, Progress progress) {
    auto p = request;
    int spin = m.atoms.at(0).twice_spin;
    Grid grid(m, p);
    p.exchange = grid.couplings;
    for (auto [x, y, z] : p.exchange) {
        if (p.field && x != y)
            throw std::invalid_argument(
                "abstract_graphs needs a conserved direction for field derivatives");
        if (spin == 2 && (x + y) % 2)
            throw std::logic_error("nonintegral spin-one exchange scale");
        p.coincident |= spin >= 2 && (x != y || y != z);
    }
    auto &limits = p.limits;
    const int cap = integer_order_limit(spin);
    if (p.order < 2 || (spin == 1 && p.order > cap - 2 * p.equal) || p.field > p.order ||
        p.field < 0)
        throw std::invalid_argument(
            "abstract_graphs requires thermal order 2..16 and equal-time order <=14");
    if (spin >= 2 && p.order > cap - 2 * p.equal)
        throw std::invalid_argument(
            "spin >= 1 abstract_graphs requires order <=12 and equal-time order <=10");
    if (p.total() > cap)
        throw std::invalid_argument("abstract_graphs frequency moments require order + power <=16 "
                                    "for spin half or <=12 for higher spins");
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("invalid abstract graph worker count");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads != 1)
        throw std::invalid_argument("parallel abstract graphs require OpenMP");
#endif
    Summary r;
    r.bipartite = grid.bipartite;
    r.threads = limits.threads;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto phase = [&](std::string label) {
        auto now = Clock::now();
        r.seconds[label] = std::chrono::duration<double>(now - start).count();
        start = now;
    };
    Catalogue cat;
    cat.grow(p.total(), p.equal || !p.powers.empty() ? 2 : 0, grid.bipartite, grid.degree,
             limits.cluster_limit(), limits.max_support_workspace_bytes, progress);
    r.graphs = cat.graphs.size();
    r.levels.resize(p.total() + 1);
    r.solved.resize(p.total() + 1);
    r.embeddings.resize(p.total() + 1);
    phase("generation");
    Pool pool(r.graphs);
    std::vector<int> active;
    for (int id = 0; id < int(r.graphs); ++id) {
        auto &g = cat.graphs[id].g;
        ++r.levels[g.e];
        Weight t;
        if (!t.plan(g, p))
            continue;
        active.push_back(id);
    }
    r.active = active.size();
    std::atomic<std::size_t> used = r.graphs * Catalogue::record_bytes;
    bool scalar = p.powers.empty() && !p.kubo && !p.equal && !p.qfi &&
                  grid.neighbours.size() == 1 && grid.degree.size() == 1;
    parallel(limits.threads, active, [&](int id) {
        auto &g = cat.graphs[id];
        if (!placements(g.g, grid.neighbours, [](auto &) {}, true))
            return;
        auto w = std::make_unique<Weight>();
        w->plan(g.g, p);
        if (used.fetch_add(footprint(*w)) + footprint(*w) > limits.max_support_workspace_bytes)
            throw std::length_error("abstract weights exceed max_support_workspace_bytes");
        w->aut = g.automorphisms();
        pool[id] = std::move(w);
    });
    phase("placement_filter");
    std::size_t space = (limits.max_support_workspace_bytes - used.load()) / limits.threads;
    if (cache.bytes > limits.kernel_cache_bytes)
        cache = {};
    std::vector<int> solve, fit;
    std::vector<std::vector<int>> levels(p.total() + 1);
    for (int id : active)
        if (pool[id]) {
            fit.push_back(id);
            auto &s = cat.graphs[id].g;
            ++r.solved[s.e];
            auto it = cache.data.find(key(s, p, spin));
            if (it != cache.data.end() && !limits.max_states &&
                it->second.workspace <= limits.dense_bytes_per_worker()) {
                *pool[id] = it->second;
                ++r.hits;
                continue;
            }
            solve.push_back(id);
            levels[s.e].push_back(id);
        }
    r.fits = fit.size();
    std::reverse(solve.begin(), solve.end());
    parallel(limits.threads, solve, [&](int id) {
        auto &w = *pool[id];
        auto &g = cat.graphs[id].g;
        // Low excess degree favours the word recurrence. Repeated
        // interactions on small supports favour the streamed ladder trace.
        const bool words = spin <= 2 ? !p.field && g.v >= (spin == 1 ? 13 : 9)
                                     : p.field <= 2 && g.v >= std::max(5, p.order - 3);
        if (words && !p.qfi && p.powers.empty())
            word_trace(g, p, w, spin);
        else
            sector_trace(g, p, w, spin);
    });
    phase("traces");
    for (auto &level : levels)
        parallel(limits.threads, level, [&](int id) {
            if (!pool[id]->words)
                reduce(id, cat, pool, p);
        });
    phase("subtraction");
    for (int id : solve) {
        auto &w = *pool[id];

        r.children += w.children;
        if (w.words)
            ++r.words;
        else
            ++r.traces;
        auto bytes = footprint(w);
        if (bytes <= limits.kernel_cache_bytes - cache.bytes) {
            auto [it, ok] = cache.data.try_emplace(key(cat.graphs[id].g, p, spin), w);
            if (ok)
                cache.bytes += bytes;
        }
    }
    r.cache_bytes = cache.bytes;

    std::vector<Tables> local(limits.threads);
    if (scalar) {
        ScalarCounts counts{
            cat, grid.neighbours, std::vector<Count>(r.graphs, -1), grid.bipartite,
            Walks(grid.neighbours, p.order, limits.max_support_workspace_bytes - used.load())};
        for (int id : fit)
            pool[id]->placements = counts.count(id);
    } else
        parallel(limits.threads, fit, [&](int id) {
            int worker = 0;
#ifdef GLC_HAVE_OPENMP
            worker = omp_get_thread_num();
#endif
            auto &g = cat.graphs[id].g;
            auto &w = *pool[id];
            if (w.pairs.empty())
                w.placements = placements(g, grid.neighbours, [](auto &) {});
            else
                project(g, w, grid, local[worker], p, space / 2);
        });
    for (int k : p.powers)
        r.moments.try_emplace(k);
    for (auto &batch : local)
        for (auto &[k, table] : batch)
            for (auto &[key, row] : table) {
                auto &to = (k == fisher_table ? r.qfi
                            : k < 0           ? r.kubo
                            : k               ? r.moments.at(k)
                                              : r.equal)
                               .try_emplace(key, row.size())
                               .first->second;
                for (int n = 0; n < int(row.size()); ++n)
                    to[n] += row[n];
            }
    r.uniform.resize(p.field + 1, Row(p.order + 1));
    for (int id : fit) {
        auto &w = *pool[id];
        r.states = std::max(w.states, r.states);
        r.workspace = std::max(r.workspace, w.workspace);
        if (w.placements % w.aut)
            throw std::logic_error("nonintegral abstract multiplicity");
        auto count = w.placements / w.aut;
        r.embeddings[cat.graphs[id].g.e] += count;
        for (int k = 0; k <= p.field; k += 2)
            for (std::size_t n = 0; n < w.uniform[k].size(); ++n)
                r.uniform[k][n] += count * w.uniform[k][n];
    }
    phase("embeddings");
    return r;
}
} // namespace glc::abstract_ht
