#include "exact.hpp"
#include "glc/timing.hpp"
#include "linked_graphs.hpp"
#include "site_pruning.hpp"
#include "thermal_bridge.hpp"
#include "thermal_bridge_response.hpp"
#include "thermal_leaf_bound.hpp"
#include <memory>
#include <numeric>
#include <unordered_map>

namespace glc::exact {
namespace {
template <class Range> bool nonzero(const Range &r) {
    return std::any_of(r.begin(), r.end(), [](const Q &x) { return x != 0; });
}

thermal_detail::BridgeResponses<Q> bridge_responses(const Plan &p, const Prepared &inv) {
    if (!p.thermal || !p.source || p.field_order != 2 || !p.limits.thermal_bridge_responses ||
        !p.limits.selection_rules)
        return {};
    std::vector<Q> scale;
    int axis = -1;
    for (const auto &v : p.vertices) {
        if (nonzero(v.h) || v.q[0] != -v.q[3] || v.q[1] != v.q[2] ||
            (v.q[0] == 0) == (v.q[1] == 0))
            return {};
        const int a = v.q[0] == 0 ? 0 : 2;
        if (axis != -1 && axis != a)
            return {};
        axis = a;
        scale.push_back(2 * v.q[a == 0 ? 1 : 0]);
    }
    std::vector<Q> factors;
    for (size_t i = 0; i < p.edges.size(); ++i) {
        const auto &e = p.edges[i];
        if (nonzero(e.q))
            return {};
        const auto &b = p.model.bonds[i];
        factors.push_back(-e.h[axis] / (scale[b.a] * scale[b.b]));
    }
    return {inv, std::move(factors)};
}

// Store only small interned IDs in the geometric symmetry engine. Its matrix
// equality test at tolerance zero is then exact even for nearly equal couplings.
// All allowed two-site tensors are symmetric under exchange of endpoints.
struct Topology {
    Prepared inventory;
    std::vector<int> vertices, edges;
    ClusterFilter filter;
    bool xx_chain = false, zero_onsite = true;
    std::vector<bool> source_only;
    std::vector<ThermalPrefixTerm> prefixes;
    explicit Topology(const Plan &p) {
        auto &inv = inventory;
        inv.model = &p.model;
        std::map<Poly, int> colors;
        auto color = [&](const Poly &q) {
            return colors.try_emplace(q, int(colors.size() + 1)).first->second;
        };
        Prepared masks;
        masks.model = &p.model;
        for (size_t i = 0; i < p.vertices.size(); ++i) {
            const auto &v = p.vertices[i];
            Poly key{v.sign};
            for (auto &q : v.g)
                key.push_back(q);
            for (auto &q : v.h)
                key.push_back(q);
            for (auto &q : v.q)
                key.push_back(q);
            int id = color(key);
            inv.onsite.push_back(Matrix::Identity(2, 2) * id);
            inv.spins.emplace_back();
            inv.q_onsite.push_back(Matrix::Zero(2, 2));
            vertices.push_back(p.thermal ? id : color({v.cost, v.probe}));
            if (!p.thermal || nonzero(v.h) || nonzero(v.q))
                inv.terms.push_back({-1, {{Cell{}, int(i)}}, {}, {}});
        }
        xx_chain = p.thermal && !p.source && inv.terms.empty() && p.model.atoms.size() == 1 &&
                   p.edges.size() == 1;
        for (size_t i = 0; i < p.edges.size(); ++i) {
            auto &e = p.edges[i];
            const auto &b = p.model.bonds[i];
            bool active = nonzero(e.h) || nonzero(e.q);
            int id = color({e.h[0], e.h[1], e.h[2], e.q[0], e.q[1], e.q[2]});
            inv.q_bonds.push_back(Matrix::Identity(4, 4) * id);
            inv.diagonal_links.push_back(!p.thermal && active);
            std::vector<Site> sites{{{}, b.a}, {b.displacement, b.b}};
            if (p.thermal) {
                xx_chain &= e.h[0] != 0 && e.h[0] == e.h[1] && e.h[2] == 0;
                if (active)
                    inv.terms.push_back({int(i), sites, Matrix::Zero(4, 4), Matrix::Zero(4, 4)});
                edges.push_back(id);
            } else {
                edges.push_back(active ? color({e.correction, e.probe, e.flip[0], e.flip[1],
                                                e.insert[0], e.insert[1]})
                                       : 0);
                if (nonzero(e.flip)) {
                    Matrix mask = Matrix::Zero(4, 4);
                    if (e.flip[0] != 0)
                        mask(0, 3) = mask(3, 0) = 1;
                    if (e.flip[1] != 0)
                        mask(1, 2) = mask(2, 1) = 1;
                    masks.terms.push_back({int(i), sites, mask, {}});
                }
            }
        }
        if (p.thermal) {
            for (auto &t : inv.terms) {
                bool only = t.model_bond >= 0 ? !nonzero(p.edges[t.model_bond].h)
                                              : !nonzero(p.vertices[t.sites[0].basis].h);
                source_only.push_back(only);
                // Every XYZ bond has zero partial trace at either endpoint.
                // Onsite identity terms may have nonzero trace even for zero field.
                bool traceless = true;
                if (t.model_bond < 0) {
                    auto &v = p.vertices[t.sites[0].basis];
                    traceless = v.h[0] + v.h[3] == 0 && v.q[0] + v.q[3] == 0;
                }
                prefixes.push_back({only, {traceless, traceless}});
                if (t.model_bond < 0 && !only)
                    zero_onsite = false;
            }
        }
        if (!p.limits.selection_rules)
            return;
        if (p.thermal) {
            filter = [&p, this, geometry = ThermalLeafGeometry(inv)](const Cluster &c) {
                if (xx_chain)
                    return 2 * c.size() <= p.order;
                return thermal_extendible(inventory, c, p.order, prefixes, &geometry, p.field_order);
            };
        } else if (!p.transverse && p.limits.site_charge_pruning) {
            filter = pair_creation_filter(masks, p.order, p.excitations);
            if (!filter && p.limits.site_independent_set_pruning)
                filter = independent_set_filter(masks, p.order, p.excitations);
        }
    }
    Graph graph(const Plan &p, const Cluster &c, const std::vector<Site> &sites) const {
        if (!p.thermal)
            return induced_graph(p.model, sites, vertices, edges, edges);
        size_t n = sites.size();
        Graph g{std::vector<int>(n), std::vector<std::vector<int>>(n, std::vector<int>(n)), {}};
        for (auto &inst : c) {
            const auto &t = inventory.terms[inst.term];
            auto index = [&](Site s) {
                s.cell = s.cell + inst.origin;
                return std::lower_bound(sites.begin(), sites.end(), s) - sites.begin();
            };
            int a = index(t.sites[0]);
            if (t.model_bond < 0)
                g.vertices[a] = vertices[t.sites[0].basis];
            else {
                int b = index(t.sites[1]);
                g.edges[a][b] = g.edges[b][a] = edges[t.model_bond];
            }
        }
        return g;
    }
};

// Check closure of the discrete action modulo a common lattice translation.
// A finite closed set of bijections containing identity includes all inverses.
bool closed(const SymmetryInfo &group, const Model &model) {
    auto n = model.atoms.size();
    auto action = [&](auto map) {
        auto zero = map(Site{});
        std::vector<Site> key;
        for (size_t i = 0; i < n; ++i) {
            Site s = map(Site{{}, int(i)});
            key.push_back({s.cell - zero.cell, s.basis});
        }
        for (int j = 0; j < model.dimension; ++j) {
            Site e{};
            e.cell[j] = 1;
            key.push_back({map(e).cell - zero.cell, 0});
        }
        return key;
    };
    std::set<std::vector<Site>> keys;
    for (auto &op : group.operations) {
        for (size_t i = 0; i < n; ++i) {
            Site site{{}, int(i)};
            if (inverse_transform_site(op, transform_site(op, site), {}) != site)
                return false;
        }
        keys.insert(action([&](Site s) { return transform_site(op, s); }));
    }
    for (auto &op : group.operations)
        for (auto &next : group.operations)
            if (!keys.contains(
                    action([&](Site s) { return transform_site(next, transform_site(op, s)); })))
                return false;
    return true;
}

// A connected term subset is a connected set in the line graph of supports.
template <class Visit> void term_subsets(const Prepared &p, const Cluster &c, Visit visit) {
    size_t n = c.size();
    std::vector<unsigned> links(n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < i; ++j)
            for (auto a : p.terms[c[i].term].sites)
                for (auto b : p.terms[c[j].term].sites)
                    if (a.basis == b.basis && a.cell + c[i].origin == b.cell + c[j].origin) {
                        links[i] |= 1u << j;
                        links[j] |= 1u << i;
                    }
    // Generate each connected set from its smallest vertex exactly once.
    auto extend = [&](auto &&self, unsigned set, unsigned allowed, unsigned frontier) -> void {
        if (size_t(std::popcount(set)) == n)
            return;
        Cluster sub;
        for (unsigned m = set; m; m &= m - 1)
            sub.push_back(c[std::countr_zero(m)]);
        visit(std::move(sub));
        while (frontier) {
            unsigned bit = frontier & -frontier;
            frontier ^= bit;
            allowed &= ~bit;
            self(self, set | bit, allowed, frontier | (links[std::countr_zero(bit)] & allowed));
        }
    };
    unsigned allowed = unsigned((uint64_t(1) << n) - 1);
    for (size_t i = 0; i < n; ++i) {
        allowed &= ~(1u << i);
        extend(extend, 1u << i, allowed, links[i] & allowed);
    }
}

struct Hop {
    size_t row, col, order;
    Q value;
};
struct Stored {
    std::vector<Hop> hopping;
    Weight value;
    size_t multiplicity = 0;
    size_t bytes() const {
        size_t n = sizeof(Stored) + 64 + value.c.capacity() * sizeof(Poly);
        for (auto &c : value.c) {
            n += c.capacity() * sizeof(Q);
            for (auto &q : c)
                n += sizeof(mp_limb_t) *
                     (q.get_num_mpz_t()->_mp_alloc + q.get_den_mpz_t()->_mp_alloc);
        }
        n += hopping.capacity() * sizeof(Hop);
        for (auto &hop : hopping)
            n += sizeof(mp_limb_t) *
                 (hop.value.get_num_mpz_t()->_mp_alloc + hop.value.get_den_mpz_t()->_mp_alloc);
        return n;
    }
};
using Ref = std::shared_ptr<Stored>;
struct Embedded {
    Ref weight;
    // The same graph can occur in different orientations even in a single batch.
    std::vector<unsigned char> canonical_to_local;
};
struct Job {
    size_t index;
    std::vector<Site> sites;
    Graph graph;
    GraphKey key;
    Ref weight = std::make_shared<Stored>();
    Stats stats{};
    std::exception_ptr error{};
    double solve = 0, subtract = 0;
    bool cached = false;
};
} // namespace

Result calculate(const Plan &p, Progress progress) {
    auto start = Clock::now();
    auto &l = p.limits;
    Topology topology(p);
    auto &inv = topology.inventory;
    const auto bridges = bridge_responses(p, inv);
    Result r;
    r.sum = Weight(p.order, p.field_order);
    r.sum.c[0][0] = p.energy;
    r.sum.c[1][0] = p.probe;
    SymmetryInfo sym;
    if (l.use_symmetry && spglib_available() && (p.thermal ? l.thermal_orbits : l.site_orbits)) {
        sym = infer_permutation_symmetries(inv, l.symmetry_geometry_tolerance, 0);
        if (!closed(sym, p.model))
            sym.operations.resize(1);
        r.operations = sym.operations.size();
        r.candidates = sym.candidates;
    }
    bool orbits = r.operations > 1;
    auto gen = l;
    gen.selection_rules = false;
    auto max_size = p.order + (p.transverse || p.excitations);
    if (p.excitations)
        for (size_t i = 0; i < p.vertices.size(); ++i) {
            auto &series = r.hopping[{int(i), int(i), {}}];
            series.resize(p.order + 1);
            series[0] = p.vertices[i].cost;
        }
    r.pruned = bool(topology.filter);
    auto clusters = enumerate_clusters(inv, max_size, gen, progress, !p.thermal, false,
                                       orbits ? &sym : nullptr, topology.filter,
                                       {.concurrent_filter = true,
                                        .thermal_source_only = p.thermal && l.selection_rules
                                                                   ? &topology.source_only
                                                                   : nullptr,
                                        .stats = &r.enumeration,
                                        .field_order = p.field_order});
    r.seconds["enumeration"] = seconds_since(start);
    r.orbits = clusters.size();
    std::map<Cluster, Embedded> done;
    std::unordered_map<GraphKey, Ref, GraphHash> cache;
    size_t batch = l.worker_batch_size ? l.worker_batch_size : std::max(16, l.threads * 64);
    bool caching = l.kernel_cache_bytes && (!p.thermal || l.thermal_graphs);
    auto add = [&](Stored &s) {
        if (!s.multiplicity)
            return;
        for (size_t j = 0; j <= p.field_order; ++j)
            for (size_t k = 0; k <= p.order; ++k)
                if (s.value.c[j][k] != 0)
                    r.sum.c[j][k] += s.multiplicity * s.value.c[j][k];
        s.multiplicity = 0;
    };
    std::vector<Embedded> pending;
    size_t first = 0;
    auto compute = [&](Job &job) {
        const auto &c = clusters[job.index];
        auto t = Clock::now();
        int sources = 0;
        if (p.thermal)
            for (auto &inst : c)
                sources += topology.source_only[inst.term];
        if (p.thermal && l.selection_rules && topology.zero_onsite &&
            thermal_bridge_bound(inv, c, sources,
                                 [&](int i) { return bool(topology.source_only[i]); },
                                 p.field_order) > p.order) {
            // This proves the *reduced* weight is zero. Publish a zero
            // certificate so later parents can use the ordinary lookup.
            job.weight->value = Weight(p.order, p.field_order);
            job.stats.proven_zero = true;
            return;
        }
        if (sources == 2 && p.field_order == 2) {
            auto lookup = [&](Cluster sub) -> Poly {
                auto key = canonicalize(inv, std::move(sub)).terms;
                if (orbits)
                    key = canonicalize_symmetry(inv, key, sym).cluster;
                auto it = std::as_const(done).find(key);
                if (it != done.end())
                    return it->second.weight->value.c[2];
                if (topology.filter && !topology.filter(key))
                    return Poly(p.order + 1);
                throw std::logic_error("missing exact response segment");
            };
            if (auto response = bridges.reduce(inv, c, p.order, lookup)) {
                job.weight->value = Weight(p.order, p.field_order);
                job.weight->value.c[2] = std::move(*response);
                job.stats.bridge_response = true;
                job.solve = seconds_since(t);
                return;
            }
        }
        Weight w = p.thermal ? thermal(p, inv, c, job.stats) : ground(p, job.sites, job.stats);
        Poly hopping;
        auto size = job.sites.size();
        if (p.excitations)
            hopping = one_particle(p, job.sites, w.c[0], job.stats);
        job.solve = seconds_since(t);
        t = Clock::now();
        std::map<const Stored *, unsigned long> counts;
        auto occurrence = [&](Cluster sub) {
            auto normalized = canonicalize(inv, std::move(sub));
            auto rep = orbits ? canonicalize_symmetry(inv, normalized.terms, sym)
                              : SymmetryCanonical{std::move(normalized.terms), 0, {}};
            auto it = std::as_const(done).find(rep.cluster);
            if (it == done.end()) {
                if (p.thermal && topology.filter && !topology.filter(rep.cluster))
                    return; // recheck the structural zero before omitting a child
                throw std::logic_error("missing connected subcluster weight");
            }
            const auto &embedded = it->second;
            auto child = embedded.weight.get();
            ++counts[child];
            if (child->hopping.empty())
                return;
            auto child_sites = cluster_sites(inv, rep.cluster);
            std::vector<size_t> mapping;
            for (auto local : embedded.canonical_to_local) {
                Site s = child_sites[local];
                if (orbits)
                    s = inverse_transform_site(sym.operations[rep.operation], s, rep.shift);
                s.cell = s.cell + normalized.shift;
                auto at = std::lower_bound(job.sites.begin(), job.sites.end(), s);
                if (at == job.sites.end() || *at != s)
                    throw std::logic_error("missing exact subcluster endpoint");
                mapping.push_back(at - job.sites.begin());
            }
            for (auto &h : child->hopping)
                hopping[(h.order * size + mapping[h.row]) * size + mapping[h.col]] -= h.value;
        };
        if (p.thermal)
            term_subsets(inv, c, occurrence);
        else
            each_site_subset(job.sites, job.graph,
                             [&](Cluster sub, const auto &) { occurrence(std::move(sub)); });
        for (auto [child, m] : counts)
            for (size_t j = 0; j <= p.field_order; ++j)
                for (size_t k = 0; k <= p.order; ++k)
                    if (child->value.c[j][k] != 0)
                        w.c[j][k] -= m * child->value.c[j][k];
        for (size_t j = 0; j <= p.field_order; ++j)
            for (size_t k = 0; k <= p.order; ++k)
                if ((k + (j == 1 && p.transverse) < c.size() ||
                     (p.thermal && (j > k || int(j) < sources))) &&
                    w.c[j][k] != 0)
                    throw std::logic_error("forbidden nonzero coefficient " + w.c[j][k].get_str() +
                                           " at power " + std::to_string(k) + " channel " +
                                           std::to_string(j) + " support " +
                                           std::to_string(c.size()));
        if (p.excitations) {
            const auto &perm = pending[job.index - first].canonical_to_local;
            for (size_t k = 1; k <= p.order; ++k)
                for (size_t i = 0; i < size; ++i)
                    for (size_t j = 0; j < size; ++j) {
                        auto &v = hopping[(k * size + perm[i]) * size + perm[j]];
                        if (v == 0)
                            continue;
                        if (k + 1 < size)
                            throw std::logic_error("forbidden nonzero exact hopping at order " +
                                                   std::to_string(k) + " on support " +
                                                   std::to_string(size));
                        job.weight->hopping.push_back({i, j, k, std::move(v)});
                    }
        }
        job.weight->value = std::move(w);
        job.subtract = seconds_since(t);
    };
    while (first < clusters.size()) {
        size_t end = first;
        std::vector<Job> jobs;
        pending.clear();
        std::unordered_map<GraphKey, Ref, GraphHash> local;
        auto t = Clock::now();
        for (; end < clusters.size() && end < first + batch &&
               clusters[first].size() == clusters[end].size();
             ++end) {
            auto &c = clusters[end];
            auto sites = cluster_sites(inv, c);
            auto graph = topology.graph(p, c, sites);
            GraphKey key;
            auto &entry = pending.emplace_back();
            if (caching) {
                auto canonical = canonical_graph(graph);
                key = std::move(canonical.key);
                if (p.excitations)
                    entry.canonical_to_local.assign(canonical.order.begin(), canonical.order.end());
                auto hit = cache.find(key);
                if (hit != cache.end()) {
                    entry.weight = hit->second;
                    ++r.hits;
                    continue;
                }
                auto same = local.find(key);
                if (same != local.end()) {
                    entry.weight = same->second;
                    ++r.hits;
                    continue;
                }
            }
            if (p.excitations && !caching) {
                entry.canonical_to_local.resize(sites.size());
                std::iota(entry.canonical_to_local.begin(), entry.canonical_to_local.end(), 0);
            }
            jobs.push_back({end, std::move(sites), std::move(graph), std::move(key)});
            if (caching)
                local.emplace(jobs.back().key, jobs.back().weight);
            entry.weight = jobs.back().weight;
        }
        r.seconds["graph_isomorphism"] += seconds_since(t);
        evaluate_jobs(jobs, l, compute);
        // The pool has joined. A large graph can use the whole workspace
        // if a parallel share was too small. All other failures propagate.
        for (auto &job : jobs)
            if (job.error) {
                try {
                    std::rethrow_exception(job.error);
                } catch (const WorkspaceExceeded &) {
                    if (l.threads == 1)
                        throw;
                    job.stats = {};
                    job.stats.serial_retry = true;
                    compute(job);
                    ++r.retries;
                }
            }
        ScopedTiming publish(r.seconds, "embedding_and_storage");
        bool keep = clusters[first].size() != clusters.back().size();
        for (auto &job : jobs) {
            auto &s = job.stats;
            r.stats.trace_bound_bits = std::max(s.trace_bound_bits, r.stats.trace_bound_bits);
            r.stats.states = std::max(s.states, r.stats.states);
            r.stats.block = std::max(s.block, r.stats.block);
            r.stats.workspace = std::max(s.workspace, r.stats.workspace);
            r.stats.integer_bits = std::max(s.integer_bits, r.stats.integer_bits);
            r.seconds["finite_kernels"] += job.solve;
            r.seconds["subcluster_subtraction"] += job.subtract;
            if (s.proven_zero)
                ++r.zero_proofs;
            else
                ++r.solves;
            r.bridge_response_kernels += s.bridge_response;
            r.path_kernels += s.xx_path;
            r.fixed_width += s.fixed_width;
            r.wide_sums += s.wide_sum;
            size_t bytes = job.weight->bytes(),
                   entry = bytes + 256 + job.key.capacity() * sizeof(int);
            if (caching && entry <= l.kernel_cache_bytes - r.cache_bytes) {
                cache.emplace(std::move(job.key), job.weight);
                job.cached = true;
                r.cache_bytes += entry;
            }
            if (keep)
                r.retained_bytes += bytes;
        }
        for (size_t i = first; i < end; ++i) {
            const auto &c = clusters[i];
            auto &embedded = pending[i - first];
            auto &w = embedded.weight;
            size_t multiplicity = 1;
            if (orbits) {
                std::set<Cluster> images;
                for (auto &op : sym.operations)
                    images.insert(canonicalize(inv, transform_cluster(op, c)).terms);
                multiplicity = images.size();
            }
            if (!w->hopping.empty()) {
                // Accumulate representatives first. Projection by the group
                // average below commutes with the sum over all support orbits.
                auto sites = cluster_sites(inv, c);
                for (auto &h : w->hopping) {
                    auto a = sites[embedded.canonical_to_local[h.row]];
                    auto b = sites[embedded.canonical_to_local[h.col]];
                    auto &coeff = r.hopping[{a.basis, b.basis, b.cell - a.cell}];
                    if (coeff.empty())
                        coeff.resize(p.order + 1);
                    coeff[h.order] += multiplicity * h.value;
                }
            }
            w->multiplicity += multiplicity;
            r.embeddings += multiplicity;
            if (keep) {
                r.retained_bytes +=
                    128 + c.size() * sizeof(Instance) + embedded.canonical_to_local.capacity();
                if (r.retained_bytes > p.retained_bytes)
                    throw std::runtime_error("exact_retained_bytes exceeded at support " +
                                             std::to_string(c.size()));
                done.emplace(c, std::move(embedded));
            }
        }
        // Cached keys are accumulated only once, including reuse across batches.
        for (auto &job : jobs)
            if (!job.cached)
                add(*job.weight);
        first = end;
    }
    for (auto &item : cache)
        add(*item.second);
    if (orbits && p.excitations) {
        // Each distinct image occurs |Stab(C)| times in the group sum.
        // Reduced weights are invariant under this stabilizer, hence
        // |orbit(C)| times the average gives one copy per embedding.
        auto reps = std::move(r.hopping);
        r.hopping.clear();
        for (const auto &[key, coeff] : reps)
            for (const auto &op : sym.operations) {
                auto a = transform_site(op, {{}, key.a});
                auto b = transform_site(op, {key.displacement, key.b});
                auto &target = r.hopping[{a.basis, b.basis, b.cell - a.cell}];
                if (target.empty())
                    target.resize(p.order + 1);
                for (size_t k = 0; k <= p.order; ++k)
                    target[k] += coeff[k] / r.operations;
            }
    }
    for (auto &[key, coeff] : r.hopping) {
        auto reverse = r.hopping.find({key.b, key.a, Cell{} - key.displacement});
        if (reverse == r.hopping.end() || reverse->second != coeff)
            throw std::logic_error("nonreciprocal exact lattice hopping");
    }
    r.seconds["total"] = seconds_since(start);
    return r;
}
} // namespace glc::exact
