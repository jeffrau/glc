#include "cluster_geometry.hpp"
#include "support_workspace.hpp"
#include "site_order.hpp"
#include "thermal_bridge.hpp"
#include "glc/clusters.hpp"
#include "exact_zero.hpp"
#include "glc/symmetry.hpp"
#include "thermal_leaf_bound.hpp"
#include <optional>
#include <atomic>
#ifdef GLC_HAVE_OPENMP
#include <exception>
#include <mutex>
#include <omp.h>
#endif
#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <limits>
namespace glc {
template <class Support> static std::vector<Site> sites_of(const Support &p, const Cluster &c) {
    std::vector<Site> sites;
    sites.reserve(2 * c.size());
    for (const auto &i : c)
        for (auto s : p.terms[i.term].sites) {
            s.cell = s.cell + i.origin;
            sites.push_back(s);
        }
    std::sort(sites.begin(), sites.end());
    sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
    return sites;
}
template <class Support> static Canonical translated(const Support &p, Cluster c) {
    if (c.empty())
        return {c, {}};
    // Only the lexicographically smallest cell is needed for translation
    // normalization; avoid allocating a complete sorted support here.
    Cell shift = c.front().origin + p.terms[c.front().term].sites.front().cell;
    for (const auto &instance : c)
        for (const auto &site : p.terms[instance.term].sites)
            shift = std::min(shift, instance.origin + site.cell);
    for (auto &i : c)
        i.origin = i.origin - shift;
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    return {std::move(c), shift};
}
std::vector<Site> cluster_sites(const Prepared &p, const Cluster &c) {
    return sites_of(p, c);
}
Canonical canonicalize(const Prepared &p, Cluster c) {
    return translated(p, std::move(c));
}
std::vector<Site> cluster_sites(const SupportGeometry &p, const Cluster &c) {
    return sites_of(p, c);
}
Canonical canonicalize(const SupportGeometry &p, Cluster c) {
    return translated(p, std::move(c));
}
namespace {
template <class Visit>
void diagonal_neighbours(const Prepared &p, Site s, Visit visit) {
    for (std::size_t j = 0; j < p.model->bonds.size(); ++j)
        if (p.diagonal_links[j]) {
            const auto &b = p.model->bonds[j];
            if (s.basis == b.a)
                visit(Site{s.cell + b.displacement, b.b});
            if (s.basis == b.b)
                visit(Site{s.cell - b.displacement, b.a});
        }
}

// The joint Ising block can mix (f,i) with (f,j) across otherwise independent
// components through the retained single f. Its support is connected after
// adding at most one exterior site f. Grow via such a site only when it touches
// EVERY component, so a chain of unrelated two-hop links is never introduced.
template <class Add>
void extend_shared_exterior(const Prepared &p, const Cluster &c, Add add) {
    // One bit per perturbing instance (the enumerator allows at most 34).
    using Mask = std::uint64_t;
    std::map<Site, Mask> incident, touch;
    for (std::size_t i = 0; i < c.size(); ++i)
        for (auto site : p.terms[c[i].term].sites)
            incident[{site.cell + c[i].origin, site.basis}] |= Mask{1} << i;

    for (auto [site, bits] : incident) {
        touch[site] |= bits;
        diagonal_neighbours(p, site, [&](Site f) { touch[f] |= bits; });
    }
    std::vector<Mask> reachable(c.size());
    for (auto [site, bits] : incident)
        for (; bits; bits &= bits - 1)
            reachable[std::countr_zero(bits)] |= touch.at(site);
    for (std::size_t i = 0; i < c.size(); ++i)
        for (auto &row : reachable)
            if (row & (Mask{1} << i))
                row |= reachable[i];

    const Mask all = (Mask{1} << c.size()) - 1;
    for (auto [f, bits] : touch) {
        if (incident.contains(f))
            continue;
        Mask components = 0;
        for (; bits; bits &= bits - 1)
            components |= reachable[std::countr_zero(bits)];
        if (components == all)
            diagonal_neighbours(p, f, add);
    }
}
} // namespace

static bool extendible(const Prepared &p, const Cluster &c, std::size_t order,
                       bool zero_temperature, bool excitations,
                       const std::vector<ThermalPrefixTerm> &metadata,
                       const ThermalLeafGeometry *leaf_geometry, std::size_t field_order) {
    if (!zero_temperature)
        return thermal_extendible(p, c, order, metadata, leaf_geometry, field_order);
    if (std::all_of(c.begin(), c.end(), [&](const Instance &i) {
            return p.terms[i.term].h.diagonal().squaredNorm() != 0;
        }))
        return true;
    auto sites = cluster_sites(p, c);
    if (sites.size() > 63)
        return true;
    for (auto site : sites)
        if (p.model->atoms[site.basis].twice_spin != 1)
            return true;
    int endpoints = excitations ? 2 : 0;
    if (p.has_observable)
        for (const auto *list : {&p.q_onsite, &p.q_bonds})
            for (const auto &q : *list)
                for (int col = 0; col < q.cols(); ++col)
                    for (int row = 0; row < q.rows(); ++row)
                        if (row != col && q(row, col) != Complex{})
                            endpoints = 2;
    std::set<std::uint64_t> masks{0};
    for (auto instance : c) {
        const auto &term = p.terms[instance.term];
        std::vector<int> indices;
        for (auto site : term.sites) {
            site.cell = site.cell + instance.origin;
            indices.push_back(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
        }
        std::set<std::uint64_t> local, next;
        for (int row = 0; row < term.h.rows(); ++row)
            for (int col = 0; col < term.h.cols(); ++col)
                if (term.h(row, col) != Complex{}) {
                    std::uint64_t mask = 0;
                    for (std::size_t i = 0; i < indices.size(); ++i)
                        if ((row ^ col) & (1 << i))
                            mask |= std::uint64_t{1} << indices[i];
                    local.insert(mask);
                }
        for (auto mask : masks)
            for (auto change : local)
                next.insert(mask ^ change);
        masks = std::move(next);
    }
    // Every extra local/bond insertion can change at most two currently exposed
    // spin bits. Allow arbitrary future insertions, so this also bounds extensions.
    for (auto mask : masks)
        if (std::size_t(std::popcount(mask)) <= endpoints + 2 * (order - c.size()))
            return true;
    return false;
}
namespace {
// The previous levels stay packed. During growth each fresh key owns its
// instances and a tree node. During publication we move the instances and
// reserve the exact output length once, while the old descriptors still
// exist. Allow four pointer widths for the tree and two for each allocation.
// Only unique keys are charged, after symmetry and prefix filtering.
struct inventory_level {
    using size = std::size_t;
    static constexpr size allocation = 2 * sizeof(void *);
    static constexpr size node = 4 * sizeof(void *) + allocation;
    const size limit, budget, width, packed, live, fixed, workers;
    std::atomic<size> count{0}, scratch{0};

    [[noreturn]] static void exhausted() {
        throw std::length_error("cluster inventory exceeds max_support_workspace_bytes");
    }
    // All additions and products on potentially large counts are checked
    // against remaining bytes before use.
    static size charge(size bytes, size n, size unit) {
        if (unit && n > bytes / unit)
            exhausted();
        return bytes - n * unit;
    }
    inventory_level(const Limits &l, size previous, size retained, size length,
                    size threads = 1, size shards = 0)
        : limit(l.cluster_limit() - previous), budget(l.max_support_workspace_bytes),
          width(length), packed(sizeof(Cluster) + allocation + length * sizeof(Instance)),
          live(packed + node + sizeof(Cluster)),
          fixed(charge(charge(budget - retained, previous, sizeof(Cluster)), 1, shards)), workers(threads) {}

    void workspace(size adjacent, size candidates, size sites) {
        auto left = charge(fixed, adjacent, node + sizeof(Site));
        left = charge(left, candidates, node + sizeof(Instance));
        left = charge(left, sites, sizeof(Site));
        const size bytes = fixed - charge(fixed, workers, fixed - left);
        size old = scratch.load(std::memory_order_relaxed);
        while (old < bytes && !scratch.compare_exchange_weak(old, bytes, std::memory_order_relaxed)) {}
        if (count.load() > (fixed - bytes) / live)
            exhausted();
    }
    void insert(std::set<Cluster> &items, Cluster key) {
        auto pos = items.lower_bound(key);
        if (pos != items.end() && *pos == key)
            return;
        if (key.size() != width)
            throw std::logic_error("unexpected cluster size during growth");
        const auto n = count.fetch_add(1);
        if (n >= limit)
            throw std::runtime_error("cluster count exceeds max_clusters");
        if (n >= (fixed - scratch.load()) / live)
            exhausted();
        if (key.capacity() != width)
            key = Cluster(key.begin(), key.end());
        items.emplace_hint(pos, std::move(key));
    }
    void publish(std::vector<Cluster> &result, size &retained, EnumerationStats &stats) {
        const auto n = count.load();
        const auto left = charge(fixed - scratch.load(), n, live);
        stats.inventory_peak_bytes = std::max(stats.inventory_peak_bytes, budget - left);
        retained += n * packed;
        result.reserve(result.size() + n);
    }
};
#ifdef GLC_HAVE_OPENMP
// Distribute equivalent representatives to the same lock. The ordered set
// itself compares complete clusters, so hash collisions never affect reuse.
struct alignas(64) Shard {
    std::mutex lock;
    std::set<Cluster> unique;
};
std::size_t shard_key(const Cluster &c) {
    std::size_t h = 0;
    auto mix = [&](int x) {
        h ^= std::size_t(std::uint32_t(x)) + 0x9e3779b9u + (h << 6) + (h >> 2);
    };
    for (const auto &i : c) {
        mix(i.term);
        for (int x : i.origin)
            mix(x);
    }
    return h;
}

template <class Grow>
void parallel_level(std::vector<Cluster> &result, std::size_t begin, const Limits &limits,
                    EnumerationStats &stats, std::size_t &retained, Grow grow) {
    const auto end = result.size();
    const int threads = int(std::min<std::size_t>(limits.threads, (end - begin + 31) / 32));
    inventory_level level(limits, end, retained, result.back().size() + 1, threads,
                          8 * threads * sizeof(Shard));
    std::vector<Shard> shards(8 * threads);
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    auto insert = [&](Cluster key) {
        auto &shard = shards[shard_key(key) % shards.size()];
        std::lock_guard guard(shard.lock);
        level.insert(shard.unique, std::move(key));
    };
    std::size_t candidates = 0, accepted = 0;
#pragma omp parallel num_threads(threads) reduction(+ : candidates, accepted)
    {
#pragma omp single
        { stats.workers = std::max(stats.workers, omp_get_num_threads()); }
#pragma omp for schedule(dynamic, 16)
        for (std::size_t i = begin; i < end; ++i) {
            if (failed.load(std::memory_order_relaxed))
                continue;
            try {
                grow(result[i], level, insert, candidates, accepted);
            } catch (...) {
                if (!failed.exchange(true))
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    stats.candidates += candidates;
    stats.accepted += accepted;
    // Publication and all callbacks stay on the initiating thread. Restore
    // the serial order before exposing the next level to any consumer.
    level.publish(result, retained, stats);
    for (auto &shard : shards)
        while (!shard.unique.empty())
            result.push_back(std::move(shard.unique.extract(shard.unique.begin()).value()));
    std::sort(result.begin() + end, result.end());
}
#endif
} // namespace

// Both matrix and continuous-spin models grow exactly the same translated
// supports. The caller owns all physics-dependent filters and symmetries.
template <class Support, class Accept, class Representative>
static std::vector<Cluster>
grow_levels(const Support &p, std::size_t order, const Limits &limits, Progress progress,
            EnumerationOptions options,
            const std::vector<bool> &deferred, Accept accept, Representative representative) {
    EnumerationStats stats;
    stats.deferred_sources = !deferred.empty();
    auto grow = [&](const Cluster &c, inventory_level &level, auto &insert, std::size_t &attempts,
                    std::size_t &accepted) {
        std::size_t markers = 0;
        if (!deferred.empty()) {
            for (auto i : c)
                markers += deferred[i.term];
            if (markers >= options.field_order || (markers && c.size() == 1))
                return;
        }
        auto support = cluster_sites(p, c);
        std::set<Site> adjacent(support.begin(), support.end());
        // Recheck high-coordination neighbourhoods during construction. The
        // final check below also includes the tail of each group of nodes.
        auto add = [&](Site f) {
            if (adjacent.insert(f).second && adjacent.size() % 64 == 0)
                level.workspace(adjacent.size(), 0, support.capacity());
        };
        if constexpr (std::is_same_v<Support, Prepared>) {
            for (const auto &s : support)
                diagonal_neighbours(p, s, add);
            if (options.shared_exterior)
                extend_shared_exterior(p, c, add);
        }
        std::set<Instance> candidates;
        for (auto s : adjacent)
            for (std::size_t t = 0; t < p.terms.size(); ++t) {
                if (markers && !deferred[t])
                    continue;
                for (auto anchor : p.terms[t].sites)
                    if (s.basis == anchor.basis &&
                        candidates.insert({int(t), s.cell - anchor.cell}).second &&
                        candidates.size() % 64 == 0)
                        level.workspace(adjacent.size(), candidates.size(), support.capacity());
            }
        level.workspace(adjacent.size(), candidates.size(), support.capacity());
        for (auto i : candidates)
            if (!std::binary_search(c.begin(), c.end(), i)) {
                ++attempts;
                Cluster extended;
                extended.reserve(c.size() + 1);
                extended.insert(extended.end(), c.begin(), c.end());
                extended.push_back(i);
                if (accept(extended)) {
                    ++accepted;
                    insert(representative(std::move(extended)));
                }
            }
    };
    std::vector<Cluster> result;
    auto append = [&](std::set<Cluster> &items) {
        while (!items.empty())
            result.push_back(std::move(items.extract(items.begin()).value()));
    };
    std::size_t retained = 0;
    std::set<Cluster> current;
    inventory_level first(limits, 0, 0, 1);
    for (std::size_t i = 0; i < p.terms.size(); ++i) {
        auto c = representative({{int(i), {}}});
        if (accept(c))
            first.insert(current, std::move(c));
    }
    first.publish(result, retained, stats);
    append(current);
    std::size_t begin = 0;
    for (std::size_t n = 1; n <= order && begin < result.size(); ++n) {
        const auto end = result.size();
        if (progress)
            progress(n, end - begin);
        if (n == order)
            break;
#ifdef GLC_HAVE_OPENMP
        if (limits.parallel_enumeration && limits.threads > 1 && end - begin >= 128 &&
            options.concurrent_filter) {
            parallel_level(result, begin, limits, stats, retained, grow);
            begin = end;
            continue;
        }
#endif
        inventory_level level(limits, end, retained, n + 1);
        auto insert = [&](Cluster key) { level.insert(current, std::move(key)); };
        for (std::size_t i = begin; i < end; ++i)
            grow(result[i], level, insert, stats.candidates, stats.accepted);
        level.publish(result, retained, stats);
        append(current);
        begin = end;
    }
    if (options.stats)
        *options.stats = stats;
    return result;
}
std::vector<Cluster> enumerate_clusters(const Prepared &p, std::size_t order, const Limits &limits,
                                        Progress progress, bool zero_temperature, bool excitations,
                                        const SymmetryInfo *orbits, ClusterFilter filter,
                                        EnumerationOptions options) {
    // Thermal subsets use uint64_t masks; raising their explicit cap does not
    // change the separate spin-half site-mask and zero-temperature limits.
    // Hilbert-space and cluster inventory limits still apply before kernels.
    const std::size_t maximum_order = !zero_temperature ? (options.thermal_markers ? 34 : 32)
                                                       : limits.site_clusters ? max_induced_sites : 20;
    if (order > maximum_order) {
        if (zero_temperature && limits.site_clusters)
            throw std::invalid_argument("induced-site expansion requires screening " +
                                        std::to_string(order) + " sites, exceeding the limit of " +
                                        std::to_string(max_induced_sites));
        throw std::invalid_argument("cluster enumerator order limit: thermal32, "
                                    "zero-temperature interaction20; "
                                    "computational limits usually intervene earlier");
    }
    // Local trace tests depend only on the prepared term, not its embedding.
    // Compute them once instead of rebuilding tiny partial-trace matrices for
    // every candidate support and every endpoint.
    std::vector<ThermalPrefixTerm> metadata;
    if (limits.selection_rules && !zero_temperature)
        metadata = thermal_metadata(p);
    std::optional<ThermalLeafGeometry> leaf_geometry;
    if (!zero_temperature && limits.selection_rules && limits.thermal_leaf_components)
        leaf_geometry.emplace(p);
    auto representative = [&](Cluster c) {
        c = canonicalize(p, std::move(c)).terms;
        return orbits ? canonicalize_symmetry(p, c, *orbits).cluster : c;
    };
    auto accept = [&](const Cluster &c) {
        return (!filter || filter(c)) &&
               (!limits.selection_rules ||
                extendible(p, c, order, zero_temperature, excitations, metadata,
                           leaf_geometry ? &*leaf_geometry : nullptr, options.field_order));
    };
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("threads must be in [1,256]");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    if (options.stats)
        *options.stats = {};
    if (!order)
        return {};
    std::vector<bool> deferred;
    if (!zero_temperature && limits.thermal_defer_sources &&
        ((limits.selection_rules && !filter) || options.thermal_source_only))
        deferred = deferred_onsite(p, metadata, options.thermal_source_only);
    if (!deferred.empty() && orbits) {
        auto preserves_markers = [&](const auto &op) {
            for (std::size_t t = 0; t < deferred.size(); ++t)
                if (deferred[t] != deferred.at(op.term_map.at(t)))
                    return false;
            return true;
        };
        if (!std::all_of(orbits->operations.begin(), orbits->operations.end(), preserves_markers))
            deferred.clear();
    }
    options.concurrent_filter |= !filter;
    return grow_levels(p, order, limits, std::move(progress), options,
                       deferred, accept, representative);
}

std::vector<Cluster> enumerate_supports(const SupportGeometry &p, std::size_t order,
                                        const Limits &limits, Progress progress,
                                        ClusterFilter accept, EnumerationStats &stats, bool marked,
                                        const SymmetryInfo *orbits) {
    if (!order || order > (marked ? 34u : 32u) || limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("invalid classical enumeration order or thread count");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads > 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    auto representative = [&](Cluster c) {
        return support_representative(p, std::move(c), orbits);
    };
    return grow_levels(p, order, limits, std::move(progress),
                       {.concurrent_filter = true, .stats = &stats}, {}, accept,
                       representative);
}
std::vector<Cluster> enumerate_connected_supports(const SupportGeometry &p,std::size_t order,
    const Limits &limits,Progress progress,EnumerationStats &stats,const SymmetryInfo *orbits) {
    auto representative=[&](Cluster c){return support_representative(p,std::move(c),orbits);};
    return grow_levels(p,order,limits,std::move(progress),
                       {.concurrent_filter=true,.stats=&stats},{},
                       [](const Cluster &){return true;},representative);
}
std::vector<Cluster> proper_subsets(const Cluster &c) {
    std::vector<Cluster> out;
    std::uint64_t end = std::uint64_t{1} << c.size();
    for (std::uint64_t mask = 1; mask + 1 < end; ++mask) {
        Cluster sub;
        for (std::size_t j = 0; j < c.size(); ++j)
            if (mask & (std::uint64_t{1} << j))
                sub.push_back(c[j]);
        out.push_back(std::move(sub));
    }
    return out;
}
bool can_contribute(const Prepared &p, const Cluster &c, std::size_t order, bool excitations) {
    if (std::all_of(c.begin(), c.end(), [&](const Instance &i) {
            return p.terms[i.term].h.diagonal().squaredNorm() != 0;
        }))
        return true;
    const auto sites = cluster_sites(p, c);
    if (sites.size() > 63)
        return true;
    for (auto site : sites)
        if (p.model->atoms[site.basis].twice_spin != 1)
            return true;
    // Reduced weights contain every active term at least once. XOR transition
    // masks give a necessary, deliberately permissive condition for a word to
    // close on the vacuum or a one-particle/one-operator matrix element.
    bool two_endpoints = excitations;
    if (p.has_observable)
        for (const auto *list : {&p.q_onsite, &p.q_bonds})
            for (const auto &q : *list)
                for (int col = 0; col < q.cols(); ++col)
                    for (int row = 0; row < q.rows(); ++row)
                        if (row != col && q(row, col) != Complex{})
                            two_endpoints = true;
    using Masks = std::set<std::uint64_t>;
    std::vector<Masks> reachable(order + 1);
    reachable[0].insert(0);
    for (std::size_t t = 0; t < c.size(); ++t) {
        const auto &instance = c[t];
        const auto &term = p.terms[instance.term];
        std::vector<int> ids;
        for (auto site : term.sites) {
            site.cell = site.cell + instance.origin;
            ids.push_back(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
        }
        Masks one;
        for (int col = 0; col < term.h.cols(); ++col)
            for (int row = 0; row < term.h.rows(); ++row)
                if (term.h(row, col) != Complex{}) {
                    unsigned changed = unsigned(row ^ col);
                    std::uint64_t mask = 0;
                    for (std::size_t i = 0; i < ids.size(); ++i)
                        if (changed & (1U << i))
                            mask |= std::uint64_t{1} << ids[i];
                    one.insert(mask);
                }
        std::vector<Masks> repeated(order + 1);
        repeated[0].insert(0);
        for (std::size_t n = 1; n <= order; ++n)
            for (auto previous : repeated[n - 1])
                for (auto mask : one)
                    repeated[n].insert(previous ^ mask);
        std::vector<Masks> next(order + 1);
        for (std::size_t n = 0; n <= order; ++n)
            if (!reachable[n].empty())
                for (std::size_t count = 1; n + count + c.size() - t - 1 <= order; ++count)
                    for (auto previous : reachable[n])
                        for (auto mask : repeated[count])
                            next[n + count].insert(previous ^ mask);
        reachable = std::move(next);
    }
    for (const auto &masks : reachable)
        for (auto mask : masks)
            if (mask == 0 || (two_endpoints && std::popcount(mask) <= 2))
                return true;
    return false;
}
std::size_t thermal_minimum_order(const Prepared &p, const Cluster &c, std::size_t field_order) {
    std::size_t source_only = 0;
    for (auto instance : c)
        if (exact_zero(p.terms[instance.term].h))
            ++source_only;
    if (source_only > field_order)
        return std::numeric_limits<std::size_t>::max();
    // A zero-onsite bilinear Hamiltonian is time-reversal even for every spin.
    // A Hamiltonian bridge used once factorizes into spin one-point traces.
    // Each side therefore needs a source insertion; otherwise that bridge
    // must occur at least twice. This remains a necessary (not sufficient)
    // condition with arbitrary onsite probes.
    for (const auto &h : p.onsite)
        if (!exact_zero(h))
            return c.size();
    for (std::size_t i = 0; i < p.q_bonds.size(); ++i) {
        const auto &q = p.q_bonds[i];
        if (exact_zero(q))
            continue;
        const auto &bond = p.model->bonds[i];
        const int da = p.model->atoms[bond.a].twice_spin + 1;
        const int db = p.model->atoms[bond.b].twice_spin + 1;
        // For spin half, vanishing partial traces imply a bilinear source.
        // Higher-spin bond operators can contain even-rank local tensors;
        // retain the unpruned path for those general sources.
        if (da != 2 || db != 2 || !thermal_traceless(q, 1, da) || !thermal_traceless(q, da, db))
            return c.size();
    }
    return thermal_bridge_bound(p, c, source_only, [&](int i) { return exact_zero(p.terms[i].h); },
                                field_order);
}
bool thermal_can_contribute(const Prepared &p, const Cluster &c, std::size_t order) {
    return thermal_minimum_order(p, c) <= order;
}

Matrix cluster_operator(const Prepared &p, const Cluster &c, const Basis &basis, bool observable) {
    Matrix out = Matrix::Zero(basis.size, basis.size);
    for (const auto &i : c) {
        const auto &t = p.terms[i.term];
        auto sites = t.sites;
        for (auto &s : sites)
            s.cell = s.cell + i.origin;
        add_embedded(out, basis, sites, observable ? t.q : t.h);
    }
    return out;
}
Sparse sparse_cluster_operator(const Prepared &p, const Cluster &c, const Basis &basis,
                               bool observable) {
    detail::check_support(basis.size, sizeof(int), basis.support_bytes);
    std::vector<Eigen::Triplet<Complex>> entries;
    for (const auto &instance : c) {
        const auto &term = p.terms[instance.term];
        auto sites = term.sites;
        for (auto &site : sites)
            site.cell = site.cell + instance.origin;
        add_embedded(entries, basis, sites, observable ? term.q : term.h);
    }
    Sparse out(basis.size, basis.size);
    out.setFromTriplets(entries.begin(), entries.end());
    out.prune([](int, int, Complex value) { return value != Complex{}; });
    return out;
}
} // namespace glc
