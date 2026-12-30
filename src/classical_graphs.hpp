#pragma once
#include "classical_grouping.hpp"
#include "classical_xy.hpp"
#include "json_values.hpp"
#include "local_subsets.hpp"
#include "thermal_insertions.hpp"
#include <atomic>
#include <chrono>
#include <numeric>
#include <sstream>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc::classical {
using Clock = std::chrono::steady_clock;
inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
// The reference expands the entire finite Hamiltonian in one exponent and
// integrates every final monomial. No elimination, parity or vertex dressing.
template <class T> struct Evaluator {
    const PreparedSpins<T> &m;
    const SeriesRing<T> &r;
    std::vector<SiteMoments<T>> local;
    std::vector<Table<T>> bonds;
    std::vector<Row<T>> scalar_logs;
    bool reference, currents;
    Evaluator(const PreparedSpins<T> &model, const SeriesRing<T> &ring, Space &space, bool test,
              bool angular = false)
        : m(model), r(ring), reference(test), currents(angular) {
        if (currents) {
            for (const auto &b : m.links)
                bonds.push_back(xy_factor(b.terms, true, r, space, scalar_logs));
            for (const auto &s : m.sites)
                bonds.push_back(xy_factor(s.terms, false, r, space, scalar_logs));
            return;
        }
        for (auto &s : m.sites)
            local.emplace_back(s.n, s.terms, r, space);
        if (!reference)
            for (auto &b : m.links) {
                auto n = m.sites[b.a].n, k = m.sites[b.b].n;
                Powers signs(n + k);
                if (n == 1)
                    signs[0] = 1;
                if (k == 1)
                    signs[n] = 1;
                bonds.push_back(exponential(b.terms, signs, r, space));
                if (r.order > 0 && n == 1 && k == 1) {
                    // The odd sector first appears at order one.
                    // The even sector is independent of both signs. Account
                    // for log(cosh) once per lattice link, so linked subtraction
                    // never has to cancel it between large trees. The remaining
                    // odd coefficient is a signed tanh, including all sources.
                    auto &edge = bonds.back();
                    auto &even = edge.at(Powers{0, 0});
                    auto &odd = edge.at(Powers{1, 1});
                    auto log = r.function(even, true);
                    space.keep(1, storage(log), "Ising bond normalization");
                    scalar_logs.push_back(std::move(log));
                    auto ratio = r.multiply(odd, r.function(even, false));
                    if (storage(ratio) > storage(odd))
                        space.keep(1, storage(ratio) - storage(odd), "Ising bond ratio");
                    even = r.one();
                    odd = std::move(ratio);
                }
            }
    }

    struct Support {
        std::vector<Site> sites;
        std::vector<int> offset{0};
        struct Edge {
            int id, a, b;
        };
        std::vector<Edge> edges;
        Support(const PreparedSpins<T> &m, const Cluster &c) : sites(cluster_sites(m.geo, c)) {
            for (auto s : sites) {
                int n = m.sites[s.basis].n;
                require(offset.back() <= INT_MAX - n, "cluster dimension overflow");
                offset.push_back(offset.back() + n);
            }
            for (auto &i : c) {
                auto &t = m.geo.terms[i.term];
                auto index = [&](Site v) {
                    v.cell = v.cell + i.origin;
                    return int(std::lower_bound(sites.begin(), sites.end(), v) - sites.begin());
                };
                edges.push_back(
                    {i.term, index(t.sites[0]), t.sites.size() == 1 ? -1 : index(t.sites[1])});
            }
        }
    };

    Table<T> direct_powers(const Support &c, Space &space) const {
        Channels<T> h(m.channels);
        auto add = [&](const Channels<T> &f, int a, int b = -1) {
            int n = c.offset[a + 1] - c.offset[a];
            for (int k = 0; k < m.channels; ++k)
                for (auto &[p, t] : f[k]) {
                    Powers x(c.offset.back());
                    std::copy_n(p.begin(), n, x.begin() + c.offset[a]);
                    if (b >= 0)
                        std::copy(p.begin() + n, p.end(), x.begin() + c.offset[b]);
                    // As in the factored calculation, omit the onsite constant.
                    if (b >= 0 || nonzero(p))
                        h[k][x] += t;
                }
        };
        for (int i = 0; i < int(c.sites.size()); ++i)
            add(m.sites[c.sites[i].basis].terms, i);
        for (auto e : c.edges)
            add(m.links[e.id].terms, e.a, e.b);
        return exponential(h, Powers(c.offset.back()), r, space);
    }

    Row<T> direct(const Support &c, Space &space) const {
        auto table = direct_powers(c, space);
        auto z = r.zero(), err = r.zero();
        for (const auto &[a, row] : table) {
            T v = 1;
            for (std::size_t j = 0; j < c.sites.size(); ++j)
                v *= bare<T>(Powers(a.begin() + c.offset[j], a.begin() + c.offset[j + 1]));
            for (std::size_t t = 0; t < r.length; ++t)
                accumulate<T>(z[t], err[t], v * row[t]);
        }
        for (std::size_t t = 0; t < r.length; ++t)
            z[t] += err[t];
        auto log = r.function(z, true);
        for (auto s : c.sites) {
            const auto &l = local[s.basis];
            auto unshifted = r.function(l.integral(Powers(l.n), r), true);
            for (std::size_t t = 0; t < r.length; ++t)
                log[t] -= unshifted[t];
        }
        return log;
    }

    Row<T> finite(const Cluster &cluster, Space &space) const {
        Support c(m, cluster);
        if (reference)
            return direct(c, space);
        if (currents) {
            // A local field or a linear source can absorb current. Insert its
            // normalized Fourier series once, omitting trivial unit factors.
            for (int i = 0; i < int(c.sites.size()); ++i) {
                int id = int(m.links.size()) + c.sites[i].basis;
                if (bonds[id].size() > 1)
                    c.edges.push_back({id, i, -1});
            }
            return r.function(contract<true>(std::move(c), space), true);
        }
        return r.function(contract(std::move(c), space), true);
    }

    // Contract ordinary Boltzmann factors and, optionally, one or two
    // explicitly inserted polynomials. A singleton factor has no second leg.
    template <bool angular = false> Row<T> contract(Support c, Space &space) const {
        // Keep component powers or net currents at still-open vertices.
        // The angular representation uses one extra bit for the factor i.
        // Close each vertex at its last incident edge.
        std::vector<int> degree(c.sites.size()), left;
        for (auto e : c.edges) {
            ++degree[e.a];
            if (e.b >= 0)
                ++degree[e.b];
        }
        left = degree;
        std::vector<Table<T>> cache(c.sites.size());
        Table<T> table;
        const Powers zero(angular ? c.sites.size() + 1 : c.offset.back());
        const auto fixed = space.used;
        entry(table, zero, r, space, "initial contraction")[0] = 1;
        std::size_t cache_bytes = 0;
        while (!c.edges.empty()) {
            auto cost = [&](auto e) {
                auto change = [&](int j) {
                    return (int(degree[j] == left[j]) - int(left[j] == 1)) *
                           (c.offset[j + 1] - c.offset[j]);
                };
                return change(e.a) + (e.b >= 0 ? change(e.b) : 0);
            };
            auto pos = std::min_element(c.edges.begin(), c.edges.end(),
                                        [&](auto x, auto y) { return cost(x) < cost(y); });
            auto e = *pos;
            c.edges.erase(pos);
            --left[e.a];
            if (e.b >= 0)
                --left[e.b];
            Table<T> next, errors;
            std::size_t before = space.used, old_cache = cache_bytes;
            for (auto &[state, p] : table)
                for (auto &[powers, q] : bonds[e.id]) {
                    if constexpr (angular) {
                        // Integrating a closed vertex keeps only net current
                        // zero. Test this before the more expensive convolution.
                        if ((!left[e.a] && state[e.a] + powers[0] != 0) ||
                            (e.b >= 0 && !left[e.b] && state[e.b] != powers[0]))
                            continue;
                    }
                    auto v = r.multiply(p, q);
                    if (!nonzero(v))
                        continue;
                    auto key = state;
                    if constexpr (angular) {
                        key[e.a] += powers[0];
                        if (e.b >= 0)
                            key[e.b] -= powers[0];
                        if (key.back() && powers[1])
                            for (auto &x : v)
                                x = -x;
                        key.back() ^= powers[1];
                    } else {
                        int k = 0;
                        for (int i : {e.a, e.b}) {
                            if (i < 0)
                                continue;
                            const auto &l = local[c.sites[i].basis];
                            for (int j = c.offset[i]; j < c.offset[i + 1]; ++j) {
                                key[j] = add_power(key[j], powers[k++]);
                                if (l.n == 1)
                                    key[j] &= 1;
                            }
                            if (!left[i]) {
                                Powers a(key.begin() + c.offset[i], key.begin() + c.offset[i + 1]);
                                auto it = cache[i].find(a);
                                if (it == cache[i].end()) {
                                    auto moment = l.normalized(a, r);
                                    auto bytes =
                                        128 + sizeof(unsigned) * a.size() + storage(moment);
                                    space.keep(1, bytes, "normalized moments");
                                    cache_bytes += bytes;
                                    it = cache[i].emplace(std::move(a), std::move(moment)).first;
                                }
                                v = r.multiply(v, it->second);
                                std::fill(key.begin() + c.offset[i], key.begin() + c.offset[i + 1],
                                          0);
                            }
                        }
                        if (!nonzero(v))
                            continue;
                    }
                    auto &z = entry(next, key, r, space, "open powers");
                    if constexpr (std::is_same_v<T, Real>) {
                        auto &err = entry(errors, key, r, space, "contraction compensation");
                        for (std::size_t t = 0; t < r.length; ++t)
                            accumulate<T>(z[t], err[t], v[t]);
                    } else
                        for (std::size_t t = 0; t < r.length; ++t)
                            z[t] += v[t];
                }
            if constexpr (std::is_same_v<T, Real>) {
                for (auto &[k, v] : errors) {
                    auto &z = next.at(k);
                    for (std::size_t t = 0; t < r.length; ++t)
                        z[t] += v[t];
                }
            } else
                for (auto &[k, v] : next)
                    space.keep(1, storage(v) - sizeof(v) - sizeof(T) * v.size(),
                               "rational contractions");
            space.used = fixed + old_cache + (space.used - before);
            table = std::move(next);
        }
        return table.empty() ? r.zero() : std::move(table.at(zero));
    }
};

// A support with k distinct bilinear bonds starts at degree k. Every
// odd-valence site needs at least one additional factor on it, even when
// onsite fields and odd probes are present. Each new factor fixes at most
// two sites. This bound is monotone under connected extensions.
inline int minimum(const SupportGeometry &g, const Cluster &c) {
    std::set<Site> odd;
    for (auto &x : c)
        for (auto s : g.terms[x.term].sites) {
            s.cell = s.cell + x.origin;
            if (!odd.insert(s).second)
                odd.erase(s);
        }
    return int(c.size() + odd.size() / 2);
}

template <class T> struct Colors {
    const PreparedSpins<T> &m;
    std::vector<int> vertices, forward, reverse;
    explicit Colors(const PreparedSpins<T> &model) : m(model) {
        // Including the transposed color in each pair makes the opposite
        // direction determined by the stored upper triangle of the graph.
        std::map<std::tuple<int, int, Channels<T>>, int> ids;
        auto id = [&](int a, int b, const Channels<T> &f) {
            return ids.try_emplace(std::make_tuple(a, b, f), int(ids.size() + 1)).first->second;
        };
        for (auto &s : m.sites)
            vertices.push_back(id(s.n, 0, s.terms));
        for (auto &e : m.links) {
            auto a = m.sites[e.a].n, b = m.sites[e.b].n;
            Channels<T> rev(m.channels);
            for (int k = 0; k < m.channels; ++k)
                for (auto &[p, c] : e.terms[k]) {
                    Powers q = p;
                    std::rotate(q.begin(), q.begin() + a, q.end());
                    rev[k][q] = c;
                }
            forward.push_back(id(a, b, e.terms));
            reverse.push_back(id(b, a, rev));
        }
    }
    GraphKey key(const Cluster &cluster) const {
        int count = thermal_detail::marker_count(cluster, int(m.links.size()));
        return thermal_detail::support_key(m.geo, cluster, cluster_sites(m.geo, cluster), count,
                                           vertices, {}, forward, reverse);
    }
};

// Inversion parity on each leg of a static operator. A bilinear is odd
// on both endpoints. A mixed onsite polynomial has no definite parity.
struct Insertions {
    int legs = 0;
    std::vector<int> parity;
    int minimum(const SupportGeometry &g, const Cluster &c, int first) const {
        std::set<Site> odd, unknown;
        int marks = 0;
        for (const auto &x : c) {
            int sign = 1;
            if (x.term >= first) {
                ++marks;
                sign = parity.at(x.term - first);
            }
            for (auto site : g.terms[x.term].sites) {
                site.cell = site.cell + x.origin;
                if (sign < 0)
                    unknown.insert(site);
                else if (sign && !odd.insert(site).second)
                    odd.erase(site);
            }
        }
        for (auto s : unknown)
            odd.erase(s);
        // A second insertion may still be placed anywhere, including on
        // the first support. Every extra Hamiltonian power can repair at
        // most two remaining odd sites. This also covers odd onsite fields.
        int missing = std::max(0, int(odd.size()) - (2 - marks) * legs);
        return int(c.size()) - marks + (missing + 1) / 2;
    }
};

struct LinkedStats {
    EnumerationStats enumeration;
    std::size_t clusters;
    Real residual;
    json phases;
};

template <class T, class Evaluate, class Assemble>
LinkedStats linked(const Settings &cfg, PreparedSpins<T> &m, const SeriesRing<T> &ring,
                   Space &shared, Progress progress, const Insertions &markers, Evaluate evaluate,
                   Assemble assemble) {
    auto limits = cfg.limits;
    auto start = Clock::now();
    const int marker_start = int(m.links.size());
    const int depth = cfg.order + (markers.legs ? 2 : 0);
    const int width = markers.legs ? 2 : ring.width;
    const std::size_t length = (cfg.order + 1) * width;
    Colors<T> colors(m);
    auto prep = seconds(start);
    start = Clock::now();
    // The live support includes the sorted cluster, reverse lookup and the
    // level queue. Account independently for the graph cache and weights.
    Space support{limits.max_support_workspace_bytes};
    EnumerationStats stats;
    auto allowed = [&](const Cluster &c) {
        if (!markers.legs)
            return !limits.selection_rules || minimum(m.geo, c) <= cfg.order;
        return thermal_detail::allowed_markers(c, marker_start, cfg.order) &&
               (!limits.selection_rules || markers.minimum(m.geo, c, marker_start) <= cfg.order);
    };
    const SymmetryInfo *orbits = m.orbits ? &m.group : nullptr;
    // An orbit must respect every growth filter. The verified site and
    // support maps preserve incidence and marker channels. Also check the
    // parity used by the marked lower bound, including mixed polynomials.
    if (orbits && markers.legs && limits.selection_rules) {
        for (const auto &op : m.group.operations)
            for (int j = 0; j < int(markers.parity.size()); ++j)
                if (markers.parity[j] !=
                    markers.parity.at(op.term_map[marker_start + j] - marker_start))
                    orbits = nullptr;
    }
    std::vector<Cluster> clusters;
    try {
        clusters = enumerate_supports(m.geo, depth, limits, progress, allowed, stats,
                                      markers.legs != 0, orbits);
    } catch (const std::length_error &e) {
        // Keep the classical workspace error type for Python callers.
        throw std::runtime_error(e.what());
    }
    if (markers.legs)
        std::erase_if(clusters, [&](const Cluster &c) { return c.back().term < marker_start; });
    // The packed vector can retain slots removed by the marker filter.
    // Reverse lookup keys use the actual support lengths at each level.
    support.keep(clusters.capacity(), sizeof(Cluster), "support inventory");
    support.keep(clusters.size(), 384 - sizeof(Cluster), "support inventory");
    for (const auto &c : clusters)
        support.keep(c.size(), 3 * sizeof(Instance), "support inventory");
    auto enumeration = seconds(start);
    start = Clock::now();
    const Groups groups(clusters, depth, colors, limits, support, markers.legs != 0, orbits);
    const auto &reps = groups.reps;
    auto grouping = seconds(start);
    start = Clock::now();
    support.keep(reps.size(), sizeof(Row<T>) + length * sizeof(T), "linked weights");
    std::vector<Row<T>> weights(reps.size());
    std::vector<std::size_t> peaks(reps.size()), table_sizes(reps.size());
    std::vector<double> finite_seconds(reps.size()), subtract_seconds(reps.size());
    std::vector<Real> forbidden(reps.size());
    const auto scratch = (shared.limit - shared.used) / limits.threads;
    std::exception_ptr failure;
    std::atomic<bool> failed = false;
    for (std::size_t first = 0; first < reps.size();) {
        std::size_t end = first + 1;
        while (end < reps.size() && clusters[reps[end]].size() == clusters[reps[first]].size())
            ++end;
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic)                                                         \
    num_threads(limits.threads) if (limits.threads > 1 && end - first > 1)
#endif
        for (std::size_t job = first; job < end; ++job) {
            if (failed.load())
                continue;
            try {
                auto &c = clusters[reps[job]];
                Space space{scratch};
                space.keep(length, 16 * sizeof(T), "per-worker series");
                space.keep(c.size() * c.size(), 256, "cluster topology");
                auto tick = Clock::now();
                const auto base = space.used;
                auto z = evaluate(c, space);
                finite_seconds[job] = seconds(tick);
                tick = Clock::now();
                // The elimination tables have been released. Include both the
                // sorted masks and the expanded occurrences in the next peak.
                space.used = base;
                auto per_child = 32 + sizeof(Cluster) + sizeof(Instance) * c.size();
                auto children =
                    local_detail::local_children(m.geo, c, (space.limit - base) / per_child);
                space.keep(children.size(), per_child, "connected subsets");
                int marks = markers.legs ? thermal_detail::marker_count(c, marker_start) : 0;
                auto low =
                    markers.legs ? markers.minimum(m.geo, c, marker_start) : minimum(m.geo, c);
                if (marks && !limits.selection_rules)
                    low = int(c.size()) - marks;
                Row<T> correction(length);
                std::vector<Real> scale(z.size(), 1);
                if constexpr (std::is_same_v<T, Real>)
                    for (std::size_t j = 0; j < z.size(); ++j)
                        scale[j] += std::abs(z[j]);
                for (auto &child : children) {
                    if (marks && thermal_detail::marker_count(child, marker_start) != marks)
                        continue;
                    auto key = support_representative(m.geo, std::move(child), orbits);
                    const auto &w = weights[groups.owner[groups.locate(key)]];
                    for (std::size_t j = 0; j < z.size(); ++j) {
                        accumulate<T>(z[j], correction[j], -w[j]);
                        if constexpr (std::is_same_v<T, Real>)
                            scale[j] += std::abs(w[j]);
                    }
                }
                for (std::size_t j = 0; j < z.size(); ++j) {
                    z[j] += correction[j];
                    if (int(j) / width < low) {
                        if constexpr (std::is_same_v<T, Real>) {
                            auto rel = std::abs(z[j]) / scale[j];
                            forbidden[job] = std::max(forbidden[job], rel);
                            if (!std::isfinite(rel) || rel > 1e-9L) {
                                std::ostringstream msg;
                                msg << "classical linked-cluster cancellation failed at beta power "
                                    << j / width << ", column " << j % width << ", residual "
                                    << z[j] << ", scale " << scale[j];
                                throw std::runtime_error(msg.str());
                            }
                        } else if (z[j] != 0)
                            throw std::logic_error(
                                "nonzero exact classical coefficient below support bound");
                        z[j] = 0;
                    }
                }
                weights[job] = std::move(z);
                peaks[job] = space.peak;
                table_sizes[job] = space.largest_table;
                subtract_seconds[job] = seconds(tick);
            } catch (const std::runtime_error &e) {
                if (!failed.exchange(true))
                    failure = std::make_exception_ptr(std::runtime_error(
                        "classical order " + std::to_string(cfg.order) + ", graph " +
                        std::to_string(job) + " (" + std::to_string(clusters[reps[job]].size()) +
                        " links): " + e.what()));
            } catch (...) {
                if (!failed.exchange(true))
                    failure = std::current_exception();
            }
        }
        if (failure)
            std::rethrow_exception(failure);
        if constexpr (!std::is_same_v<T, Real>)
            for (auto i = first; i < end; ++i)
                support.keep(1, storage(weights[i]) - sizeof(Row<T>) - length * sizeof(T),
                             "rational weights");
        first = end;
    }
    auto contraction = seconds(start);
    start = Clock::now();
    std::vector<std::size_t> counts(depth);
    for (std::size_t i = 0; i < clusters.size(); ++i) {
        const auto &c = clusters[i];
        const auto &w = weights[groups.owner[i]];
        if (orbits && markers.legs) {
            // The weight is invariant, but each translated placement has its
            // own endpoints and displacement. Deduplicate full supports, not
            // just marker pairs: distinct embeddings can share a placement.
            std::set<Cluster> images;
            std::size_t temporary = 0;
            for (const auto &op : orbits->operations) {
                auto image = canonicalize(m.geo, transform_cluster(op, c)).terms;
                if (images.contains(image))
                    continue;
                const auto bytes = 128 + image.size() * sizeof(Instance);
                support.keep(1, bytes, "static orbit images");
                temporary += bytes;
                images.insert(std::move(image));
            }
            for (const auto &image : images)
                assemble(image, w, support, 1);
            counts[c.size() - 1] += images.size();
            support.used -= temporary;
        } else {
            auto copies = orbits ? groups.multiplicity[i] : 1;
            assemble(c, w, support, copies);
            counts[c.size() - 1] += copies;
        }
    }
    const auto assembly = seconds(start);
    auto expanded = std::accumulate(counts.begin(), counts.end(), std::size_t{});
    m.info["supports_by_size"] = counts;
    m.info["stored_supports"] = clusters.size();
    m.info["orbit_enumeration"] = bool(orbits);
    m.info["grouping_workers"] = groups.workers;
    m.info["max_prepared_table_rows"] = shared.largest_table;
    m.info["max_worker_table_rows"] =
        table_sizes.empty() ? 0 : *std::max_element(table_sizes.begin(), table_sizes.end());
    // These sum elapsed time across workers, so need not add up to wall time.
    m.info["worker_seconds"] = {
        {"contraction", std::accumulate(finite_seconds.begin(), finite_seconds.end(), 0.)},
        {"subtraction", std::accumulate(subtract_seconds.begin(), subtract_seconds.end(), 0.)}};
    if (m.info.contains("symmetry"))
        m.info["symmetry"]["clusters_reused"] = groups.reused + expanded - clusters.size();
    m.info["cache_hits"] = groups.hits;
    m.info["cache_bytes"] = groups.cache_bytes;
    m.info["evaluated_weights"] = reps.size();
    m.info["shared_bytes_estimate"] = shared.peak;
    m.info["support_bytes_estimate"] = support.peak;
    m.info["worker_bytes_estimate"] =
        peaks.empty() ? 0 : *std::max_element(peaks.begin(), peaks.end());
    return {stats,
            expanded,
            forbidden.empty() ? 0 : *std::max_element(forbidden.begin(), forbidden.end()),
            {{"coloring", prep},
             {"enumeration", enumeration},
             {"grouping", grouping},
             {"contraction_and_subtraction", contraction},
             {"assembly", assembly}}};
}
} // namespace glc::classical
